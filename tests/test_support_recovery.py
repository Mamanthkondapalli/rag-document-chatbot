"""Exercise the real workflow with a local SQLite synthetic ticket backend."""

import json
import sqlite3
import subprocess
import sys
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

from src.retriever import GroundedChain
from src.support_demo import Document
from src.support_workflow import Actor, SupportWorkflow, Ticket

ACTOR = Actor("a", "requester", frozenset({"support:read", "support:write"}))
APPROVER = Actor("a", "reviewer", frozenset({"support:read", "support:approve"}))
OTHER = Actor("b", "requester", ACTOR.scopes)
READONLY = Actor("a", "requester", frozenset({"support:read"}))
TICKETS = [Ticket("a", "T1", "reset A", revision=1), Ticket("b", "T1", "reset B", revision=1)]


def chain_for(_ticket):
    return GroundedChain(
        retrieve=lambda _: [Document("Reset sample token.", {"source": "policy"})],
        generate=lambda _: json.dumps({"answer": "Reset sample token.", "citations": [
            {"id": "S1", "quote": "Reset sample token."}]}))


class SupportRecoveryTests(unittest.TestCase):
    def setUp(self):
        self.directory = TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.path = Path(self.directory.name) / "support.sqlite"
        self.flow = self.reopen()

    def reopen(self):
        return SupportWorkflow(TICKETS, chain_for, db_path=self.path)

    def make_call(self, actor=ACTOR, approver=APPROVER):
        draft = self.flow.prepare(actor, "T1")
        self.assertEqual(draft.code, "draft_ready")
        grant = self.flow.approve(approver, draft.draft_id)
        self.assertEqual(grant.code, "approved")
        return dict(tool="attach_draft", ticket_id="T1", draft_id=draft.draft_id,
                    approval_id=grant.approval_id, idempotency_key="idem")

    def test_rollback_after_insert_leaves_no_attachment_or_receipt(self):
        call = self.make_call()
        self.assertEqual(self.flow.execute(ACTOR, call, fail_before_commit=True).code,
                         "connector_unavailable")
        self.flow = self.reopen()
        self.assertEqual(self.flow.write_count, 0)
        self.assertEqual(self.flow.execute(ACTOR, call).code, "attached")
        self.assertEqual(self.flow.execute(ACTOR, call).code, "replayed")
        self.assertEqual(self.flow.write_count, 1)

    def test_lost_ack_reconciles_in_separate_process(self):
        call = self.make_call()
        self.assertEqual(self.flow.execute(ACTOR, call, fail_after_commit=True).code,
                         "write_outcome_unknown")
        # Fresh interpreter, no access to the original process's memory. Any
        # attempt to use retrieval/generation in reconciliation fails this test.
        child = """
import json, sys
from src.support_workflow import Actor, SupportWorkflow, Ticket
def no_query(_ticket):
    raise AssertionError("replayed call must not retrieve")
data = json.load(sys.stdin)
flow = SupportWorkflow([Ticket("a", "T1", "reset A", revision=1)], no_query, db_path=data["path"])
actor = Actor("a", "requester", frozenset({"support:read", "support:write"}))
print(json.dumps({"code": flow.execute(actor, data["call"]).code, "writes": flow.write_count}))
"""
        result = subprocess.run(
            [sys.executable, "-c", child],
            input=json.dumps({"path": str(self.path), "call": call}),
            text=True, capture_output=True, check=True,
        )
        self.assertEqual(json.loads(result.stdout), {"code": "replayed", "writes": 1})
        self.assertNotIn("Reset sample token.", result.stdout)
        self.assertEqual(self.reopen().write_count, 1)

    def test_persisted_review_and_approval_binding(self):
        draft = self.flow.prepare(ACTOR, "T1")
        self.flow = self.reopen()
        self.assertIsNone(self.flow.review_draft(OTHER, draft.draft_id))
        saved = self.flow.review_draft(APPROVER, draft.draft_id)
        self.assertEqual(saved.answer, "Reset sample token.")
        self.assertEqual(saved.citations[0].quote, "Reset sample token.")
        grant = self.flow.approve(APPROVER, draft.draft_id)
        self.flow = self.reopen()
        call = dict(tool="attach_draft", ticket_id="T1", draft_id=draft.draft_id,
                    approval_id=grant.approval_id, idempotency_key="idem")
        self.assertEqual(self.flow.execute(ACTOR, {**call, "approval_id": "missing"}).code,
                         "approval_required")
        self.assertEqual(self.flow.execute(ACTOR, call).code, "attached")

    def test_reopen_conflict_alternate_key_and_scope_checks(self):
        first = self.make_call()
        second = self.make_call()
        self.assertEqual(self.flow.execute(ACTOR, first, fail_after_commit=True).code,
                         "write_outcome_unknown")
        self.flow = self.reopen()
        for actor in (READONLY, OTHER, Actor("a", "different", ACTOR.scopes)):
            self.assertEqual(self.flow.execute(actor, first).code, "not_authorized")
        self.assertEqual(self.flow.execute(ACTOR, {**first, "approval_id": second["approval_id"]}).code,
                         "approval_required")
        self.assertEqual(self.flow.execute(ACTOR, second).code, "idempotency_conflict")
        self.assertEqual(self.flow.execute(ACTOR, {**first, "idempotency_key": "new"}).code,
                         "already_attached")
        self.assertEqual(self.flow.execute(ACTOR, first, fail_after_commit=True).code, "replayed")
        self.assertEqual(self.flow.write_count, 1)

    def test_concurrent_distinct_instances_and_tenant_namespaces(self):
        first = self.make_call()
        second = self.make_call(OTHER, Actor("b", "reviewer", APPROVER.scopes))
        flows = [self.reopen() for _ in range(8)]
        def execute(i):
            actor, call = (ACTOR, first) if i % 2 == 0 else (OTHER, second)
            return flows[i % len(flows)].execute(actor, call).code
        with ThreadPoolExecutor(max_workers=8) as pool:
            codes = list(pool.map(execute, range(64)))
        self.assertEqual(codes.count("attached"), 2)
        self.assertEqual(codes.count("replayed"), 62)
        self.assertEqual(self.reopen().write_count, 2)

    def test_busy_storage_never_reports_success_and_can_be_retried(self):
        call = self.make_call()
        db = sqlite3.connect(self.path, isolation_level=None)
        try:
            db.execute("BEGIN IMMEDIATE")
            self.assertEqual(self.flow.execute(ACTOR, call).code, "write_outcome_unknown")
        finally:
            db.close()
        self.assertEqual(self.flow.write_count, 0)
        self.assertEqual(self.flow.execute(ACTOR, call).code, "attached")

    def test_missing_ticket_blocks_review_approval_and_replay(self):
        call = self.make_call()
        self.assertEqual(self.flow.execute(ACTOR, call).code, "attached")
        flow = SupportWorkflow([], chain_for, db_path=self.path)
        self.assertIsNone(flow.review_draft(APPROVER, call["draft_id"]))
        self.assertEqual(flow.approve(APPROVER, call["draft_id"]).code, "not_authorized")
        self.assertEqual(flow.execute(ACTOR, call).code, "not_authorized")
        self.assertEqual(flow.write_count, 1)

    def test_abrupt_process_exit_after_insert_before_commit_rolls_back(self):
        call = self.make_call()
        child = """
import json, os, sys
from src.support_workflow import Actor, SupportWorkflow, Ticket, _SQLiteTransaction
data = json.load(sys.stdin)
flow = SupportWorkflow([Ticket("a", "T1", "reset A", revision=1)], lambda _: None, db_path=data["path"])
actor = Actor("a", "requester", frozenset({"support:read", "support:write"}))
original = _SQLiteTransaction.record_attachment
def crash_after_insert(self, key, fingerprint):
    original(self, key, fingerprint)
    os._exit(23)
_SQLiteTransaction.record_attachment = crash_after_insert
flow.execute(actor, data["call"])
"""
        result = subprocess.run(
            [sys.executable, "-c", child],
            input=json.dumps({"path": str(self.path), "call": call}),
            text=True, capture_output=True,
        )
        self.assertEqual(result.returncode, 23, result.stderr)
        self.flow = self.reopen()
        self.assertEqual(self.flow.write_count, 0)
        self.assertEqual(self.flow.execute(ACTOR, call).code, "attached")
        self.assertEqual(self.flow.write_count, 1)

    def test_durable_fault_flags_require_filesystem_store(self):
        flow = SupportWorkflow(TICKETS, chain_for)
        with self.assertRaises(ValueError):
            flow.execute(ACTOR, {}, fail_after_commit=True)
        with self.assertRaises(ValueError):
            SupportWorkflow(TICKETS, chain_for, db_path=":memory:")


if __name__ == "__main__":
    unittest.main()
