"""Trusted local ticket revisions and exact historical receipt recovery."""

import json
import sqlite3
import subprocess
import sys
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
from unittest.mock import patch

from src.support_workflow import Actor, SupportWorkflow, Ticket, _SQLiteTransaction
from test_support_recovery import ACTOR, APPROVER, OTHER, READONLY, TICKETS, chain_for

UPDATED = Ticket("a", "T1", "changed question", revision=2)


class TicketRevisionTests(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)

    def open(self, durable=False, *, tickets=TICKETS, chain=chain_for):
        return SupportWorkflow(tickets, chain, db_path=self.root / "flow.sqlite" if durable else None)

    def propose(self, flow, actor=ACTOR, approver=APPROVER, key="idem", ticket_id="T1"):
        draft = flow.prepare(actor, ticket_id)
        self.assertEqual(draft.code, "draft_ready")
        grant = flow.approve(approver, draft.draft_id)
        self.assertEqual(grant.code, "approved")
        return dict(tool="attach_draft", ticket_id=ticket_id, draft_id=draft.draft_id,
                    approval_id=grant.approval_id, idempotency_key=key)

    def test_stale_draft_pre_and_post_approval_requires_retrieval_and_review(self):
        for durable in (False, True):
            with self.subTest(durable=durable):
                flow = self.open(durable)
                pending = flow.prepare(ACTOR, "T1")
                self.assertEqual(pending.code, "draft_ready")
                approved = self.propose(flow)
                self.assertEqual(flow.execute(ACTOR, approved, fail_before_write=True).code,
                                 "connector_unavailable")
                self.assertEqual(flow.advance_ticket(UPDATED, expected_revision=1).code,
                                 "ticket_revision_updated")
                if durable:
                    flow = self.open(True, tickets=[UPDATED, TICKETS[1]])
                self.assertEqual(flow.review_draft(APPROVER, pending.draft_id).ticket_revision, 1)
                for draft_id in (pending.draft_id, approved["draft_id"]):
                    self.assertEqual(flow.approve(APPROVER, draft_id).code, "ticket_revision_changed")
                self.assertEqual(flow.execute(ACTOR, approved).code, "ticket_revision_changed")
                self.assertEqual(flow.write_count, 0)
                fresh = self.propose(flow)
                self.assertEqual(flow.review_draft(APPROVER, fresh["draft_id"]).ticket_revision, 2)
                self.assertEqual(flow.execute(ACTOR, fresh).code, "attached")
                self.assertEqual(flow.execute(ACTOR, approved).code, "idempotency_conflict")
                self.assertEqual(flow.write_count, 1)

    def test_unknown_or_malformed_host_revision_never_retrieves(self):
        def no_retrieve(_):
            raise AssertionError("invalid ticket metadata must precede retrieval")
        for version in (None, 0, -1, True, 1.0, "1", 2**63):
            flow = self.open(tickets=[Ticket("a", "T1", "reset", version)], chain=no_retrieve)
            self.assertEqual(flow.prepare(ACTOR, "T1").code, "ticket_revision_unavailable")
        for question in ("", " ", "\ud800"):
            flow = self.open(tickets=[Ticket("a", "T1", question, 1)], chain=no_retrieve)
            self.assertEqual(flow.prepare(ACTOR, "T1").code, "ticket_revision_unavailable")
        with self.assertRaises(ValueError):
            self.open(tickets=[TICKETS[0], UPDATED])

    def test_durable_stale_reopen_and_same_version_changed_content(self):
        first = self.open(True)
        approved = self.propose(first)
        other = self.open(True)
        self.assertEqual(first.advance_ticket(UPDATED, expected_revision=1).code, "ticket_revision_updated")
        for stale in (other, self.open(True),
                      self.open(True, tickets=[Ticket("a", "T1", "different question", 2)])):
            self.assertEqual(stale.prepare(ACTOR, "T1").code, "ticket_revision_changed")
            self.assertEqual(stale.execute(ACTOR, approved).code, "ticket_revision_changed")
        fresh_worker = self.open(True, tickets=[UPDATED, TICKETS[1]])
        fresh = self.propose(fresh_worker)
        # Worker missing the local revision may reconcile only an exact historical receipt.
        invalid = self.open(True, tickets=[Ticket("a", "T1", UPDATED.question)])
        self.assertEqual(invalid.execute(ACTOR, fresh).code, "ticket_revision_unavailable")
        self.assertEqual(invalid.approve(APPROVER, fresh["draft_id"]).code, "ticket_revision_unavailable")
        self.assertEqual(other.execute(ACTOR, fresh).code, "ticket_revision_changed")
        self.assertEqual(fresh_worker.execute(ACTOR, fresh).code, "attached")
        self.assertEqual(invalid.execute(ACTOR, fresh).code, "replayed")

    def test_updates_are_monotonic_idempotent_and_tenant_scoped(self):
        for durable in (False, True):
            flow = self.open(durable, tickets=[*TICKETS, Ticket("a", "T2", "other ticket", 1)])
            foreign = self.propose(flow, OTHER, Actor("b", "reviewer", APPROVER.scopes))
            unrelated = self.propose(flow, key="separate", ticket_id="T2")
            for version in (None, 0, 1, True, "2"):
                self.assertEqual(flow.advance_ticket(Ticket("a", "T1", "new", version),
                                                     expected_revision=1).code, "ticket_revision_unavailable")
            self.assertEqual(flow.advance_ticket(Ticket("a", "missing", "new", 2),
                                                 expected_revision=1).code, "not_authorized")
            self.assertEqual(flow.advance_ticket(UPDATED, expected_revision=1).code, "ticket_revision_updated")
            self.assertEqual(flow.advance_ticket(UPDATED, expected_revision=1).code, "ticket_revision_updated")
            self.assertEqual(flow.advance_ticket(Ticket("a", "T1", "different", 2),
                                                 expected_revision=1).code, "ticket_revision_changed")
            self.assertEqual(flow.advance_ticket(Ticket("a", "T1", "future", 3),
                                                 expected_revision=1).code, "ticket_revision_changed")
            self.assertEqual(flow.execute(OTHER, foreign).code, "attached")
            self.assertEqual(flow.execute(ACTOR, unrelated).code, "attached")
            if durable:
                with sqlite3.connect(self.root / "flow.sqlite") as db:
                    stamp = db.execute("SELECT revision,fingerprint FROM ticket_versions "
                                       "WHERE tenant='a' AND ticket_id='T1'").fetchone()
                self.assertEqual(stamp[0], 2)
                self.assertNotIn(UPDATED.question, stamp)
                self.assertEqual(len(stamp[1]), 64)

    def test_change_while_query_is_running_discards_stale_result(self):
        for durable in (False, True):
            flow = None
            def chain(ticket):
                self.assertEqual(ticket.revision, 1)
                self.assertEqual(flow.advance_ticket(UPDATED, expected_revision=1).code,
                                 "ticket_revision_updated")
                return chain_for(ticket)
            flow = self.open(durable, chain=chain)
            result = flow.prepare(ACTOR, "T1")
            self.assertEqual(result.code, "ticket_revision_changed")
            self.assertIsNone(result.draft_id)
            self.assertEqual(flow.write_count, 0)

    def test_lost_ack_and_rollback_after_change_in_separate_process(self):
        flow = self.open(True)
        committed = self.propose(flow, key="committed")
        pending = self.propose(flow, key="pending")
        self.assertEqual(flow.execute(ACTOR, committed, fail_after_commit=True).code,
                         "write_outcome_unknown")
        self.assertEqual(flow.execute(ACTOR, pending, fail_before_commit=True).code,
                         "connector_unavailable")
        self.assertEqual(flow.advance_ticket(UPDATED, expected_revision=1).code, "ticket_revision_updated")
        child = """
import json, sys
from src.support_workflow import Actor, SupportWorkflow, Ticket
data = json.load(sys.stdin)
def no_query(_):
    raise AssertionError("receipt recovery must not retrieve")
flow = SupportWorkflow([Ticket("a", "T1", "changed question", 2)], no_query, db_path=data["path"])
actor = Actor("a", "requester", frozenset({"support:read", "support:write"}))
readonly = Actor("a", "requester", frozenset({"support:read"}))
committed, pending = data["calls"]
print(json.dumps({"codes": [flow.execute(actor, pending).code,
                              flow.execute(readonly, committed).code,
                              flow.execute(actor, committed).code,
                              flow.execute(actor, {**committed, "idempotency_key": "new"}).code],
                  "writes": flow.write_count}))
"""
        result = subprocess.run([sys.executable, "-c", child], text=True, capture_output=True, check=True,
                                input=json.dumps({"path": str(self.root / "flow.sqlite"),
                                                  "calls": [committed, pending]}))
        self.assertEqual(json.loads(result.stdout),
                         {"codes": ["ticket_revision_changed", "not_authorized", "replayed", "already_attached"],
                          "writes": 1})

    def test_legacy_draft_without_revision_cannot_be_reapproved_but_receipt_survives(self):
        flow = self.open(True)
        committed = self.propose(flow, key="committed")
        pending = self.propose(flow, key="pending")
        self.assertEqual(flow.execute(ACTOR, committed).code, "attached")
        with sqlite3.connect(self.root / "flow.sqlite") as db:
            for call in (committed, pending):
                payload = json.loads(db.execute("SELECT payload FROM drafts WHERE id=?",
                                                (call["draft_id"],)).fetchone()[0])
                del payload["ticket_revision"]
                del payload["ticket_fingerprint"]
                db.execute("UPDATE drafts SET payload=? WHERE id=?", (json.dumps(payload), call["draft_id"]))
            db.execute("DROP TABLE ticket_versions")
        flow = self.open(True)
        self.assertEqual(flow.execute(ACTOR, pending).code, "ticket_revision_unavailable")
        self.assertEqual(flow.approve(APPROVER, pending["draft_id"]).code, "ticket_revision_unavailable")
        self.assertEqual(flow.execute(ACTOR, committed).code, "replayed")
        self.assertEqual(flow.write_count, 1)

    def test_revision_advance_and_first_write_share_transaction(self):
        flow = self.open(True)
        other = self.open(True)
        call = self.propose(flow)
        entered, release = Event(), Event()
        original = _SQLiteTransaction.set_ticket_stamp
        def hold_update(txn, tenant, ticket_id, stamp):
            original(txn, tenant, ticket_id, stamp)
            entered.set()
            if not release.wait(1):
                raise AssertionError("test did not release update")
        with patch.object(_SQLiteTransaction, "set_ticket_stamp", hold_update):
            with ThreadPoolExecutor(max_workers=2) as pool:
                update = pool.submit(flow.advance_ticket, UPDATED, expected_revision=1)
                try:
                    self.assertTrue(entered.wait(1))
                    write = pool.submit(other.execute, ACTOR, call)
                finally:
                    release.set()
                self.assertEqual(update.result().code, "ticket_revision_updated")
                self.assertEqual(write.result().code, "ticket_revision_changed")
        self.assertEqual(flow.write_count, 0)
        call = self.propose(flow)
        entered.clear()
        release.clear()
        newer = Ticket("a", "T1", "third version", 3)
        original_attach = _SQLiteTransaction.record_attachment
        def hold_write(txn, key, fingerprint):
            original_attach(txn, key, fingerprint)
            entered.set()
            if not release.wait(1):
                raise AssertionError("test did not release write")
        with patch.object(_SQLiteTransaction, "record_attachment", hold_write):
            with ThreadPoolExecutor(max_workers=2) as pool:
                write = pool.submit(flow.execute, ACTOR, call, fail_after_commit=True)
                try:
                    self.assertTrue(entered.wait(1))
                    update = pool.submit(other.advance_ticket, newer, expected_revision=2)
                finally:
                    release.set()
                self.assertEqual(write.result().code, "write_outcome_unknown")
                self.assertEqual(update.result().code, "ticket_revision_updated")
        self.assertEqual(other.execute(ACTOR, call).code, "replayed")
        self.assertEqual(other.write_count, 1)

    def test_busy_update_is_unknown_and_can_retry(self):
        flow = self.open(True)
        call = self.propose(flow)
        db = sqlite3.connect(self.root / "flow.sqlite", isolation_level=None)
        try:
            db.execute("BEGIN IMMEDIATE")
            self.assertEqual(flow.advance_ticket(UPDATED, expected_revision=1).code,
                             "ticket_revision_outcome_unknown")
        finally:
            db.close()
        self.assertEqual(flow.advance_ticket(UPDATED, expected_revision=1).code, "ticket_revision_updated")
        self.assertEqual(flow.execute(ACTOR, call).code, "ticket_revision_changed")
        self.assertEqual(flow.write_count, 0)


if __name__ == "__main__":
    unittest.main()
