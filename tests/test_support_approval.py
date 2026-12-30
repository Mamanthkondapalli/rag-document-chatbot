"""Approval lifecycle tests against the shared memory/SQLite mock contract."""

import json
import sqlite3
import subprocess
import sys
import unittest
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
from unittest.mock import patch

from src.support_workflow import Actor, SupportWorkflow, _SQLiteTransaction
from test_support_recovery import ACTOR, APPROVER, OTHER, READONLY, TICKETS, chain_for


SECOND = 1_000_000_000


class ApprovalLifecycleTests(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.now = 100 * SECOND

    def make_flow(self, durable=False, *, ttl=5, tickets=TICKETS):
        return SupportWorkflow(tickets, chain_for, db_path=self.root / "flow.sqlite" if durable else None,
                               approval_ttl_seconds=ttl, clock_ns=lambda: self.now)

    def make_call(self, flow, key="idem"):
        draft = flow.prepare(ACTOR, "T1")
        grant = flow.approve(APPROVER, draft.draft_id)
        self.assertEqual(grant.code, "approved")
        return dict(tool="attach_draft", ticket_id="T1", draft_id=draft.draft_id,
                    approval_id=grant.approval_id, idempotency_key=key)

    def test_deadline_exclusive_and_receipt_replay_after_expiry(self):
        for durable in (False, True):
            with self.subTest(durable=durable):
                self.now = 100 * SECOND
                flow = self.make_flow(durable)
                before = self.make_call(flow, "before")
                at = self.make_call(flow, "at")
                self.now += 5 * SECOND - 1
                self.assertEqual(flow.execute(ACTOR, before).code, "attached")
                self.now += 1
                if durable:
                    flow = self.make_flow(True, ttl=86400)  # does not extend old grant
                self.assertEqual(flow.execute(ACTOR, at).code, "approval_expired")
                self.assertEqual(flow.execute(READONLY, before).code, "not_authorized")
                self.assertEqual(flow.execute(ACTOR, before).code, "replayed")
                self.assertEqual(flow.execute(ACTOR, {**before, "idempotency_key": "new"}).code,
                                 "already_attached")
                self.assertEqual(flow.write_count, 1)

    def test_expired_retry_needs_a_new_explicit_grant(self):
        for durable in (False, True):
            with self.subTest(durable=durable):
                self.now = 100 * SECOND
                flow = self.make_flow(durable)
                call = self.make_call(flow)
                self.assertEqual(flow.execute(ACTOR, call, fail_before_write=True).code,
                                 "connector_unavailable")
                self.now += 5 * SECOND
                self.assertEqual(flow.execute(ACTOR, call).code, "approval_expired")
                self.assertEqual(flow.write_count, 0)
                new = flow.approve(APPROVER, call["draft_id"])
                self.assertNotEqual(new.approval_id, call["approval_id"])
                fresh = {**call, "approval_id": new.approval_id}
                self.assertEqual(flow.execute(ACTOR, fresh).code, "attached")
                self.assertEqual(flow.execute(ACTOR, call).code, "idempotency_conflict")
                self.assertEqual(flow.write_count, 1)

    def test_only_original_scoped_reviewer_can_revoke_and_retry_is_idempotent(self):
        for durable in (False, True):
            with self.subTest(durable=durable):
                flow = self.make_flow(durable)
                call = self.make_call(flow)
                for actor in (ACTOR, READONLY, OTHER, Actor("b", "reviewer", APPROVER.scopes),
                              Actor("a", "other-reviewer", APPROVER.scopes),
                              Actor("a", "reviewer", frozenset({"support:approve"}))):
                    self.assertEqual(flow.revoke(actor, call["approval_id"]).code, "not_authorized")
                self.assertEqual(flow.revoke(APPROVER, "missing").code, "not_authorized")
                if durable:
                    missing = self.make_flow(True, tickets=[])
                    self.assertEqual(missing.revoke(APPROVER, call["approval_id"]).code, "not_authorized")
                self.assertEqual(flow.execute(ACTOR, call, fail_before_write=True).code,
                                 "connector_unavailable")
                self.assertEqual(flow.revoke(APPROVER, call["approval_id"]).code, "approval_revoked")
                if durable:
                    flow = self.make_flow(True)
                self.assertEqual(flow.revoke(APPROVER, call["approval_id"]).code, "approval_revoked")
                self.assertEqual(flow.execute(ACTOR, call).code, "approval_revoked")
                self.assertEqual(flow.write_count, 0)

    def test_grant_revocation_does_not_reactivate_old_grant_or_undo_attachment(self):
        for durable in (False, True):
            with self.subTest(durable=durable):
                self.now = 100 * SECOND
                flow = self.make_flow(durable)
                call = self.make_call(flow)
                self.assertEqual(flow.revoke(APPROVER, call["approval_id"]).code, "approval_revoked")
                new = flow.approve(APPROVER, call["draft_id"])
                self.assertEqual(flow.execute(ACTOR, call).code, "approval_revoked")
                fresh = {**call, "approval_id": new.approval_id}
                result = flow.execute(ACTOR, fresh, fail_after_commit=durable)
                self.assertEqual(result.code, "write_outcome_unknown" if durable else "attached")
                self.assertEqual(flow.revoke(APPROVER, new.approval_id).code, "approval_revoked")
                if durable:
                    flow = self.make_flow(True)
                for actor in (READONLY, OTHER, Actor("a", "different", ACTOR.scopes)):
                    self.assertEqual(flow.execute(actor, fresh).code, "not_authorized")
                self.now = None  # historical receipt lookup needs no new approval clock
                self.assertEqual(flow.execute(ACTOR, fresh).code, "replayed")
                self.assertEqual(flow.execute(ACTOR, {**fresh, "idempotency_key": "new"}).code,
                                 "already_attached")
                self.assertEqual(flow.write_count, 1)

    def test_clock_failure_rollback_and_bad_configuration_fail_closed(self):
        for durable in (False, True):
            with self.subTest(durable=durable):
                self.now = 100 * SECOND
                flow = self.make_flow(durable)
                call = self.make_call(flow)
                for value in (99 * SECOND, True, -1, float("nan"), None):
                    self.now = value
                    self.assertEqual(flow.execute(ACTOR, call).code, "approval_unavailable")
                self.assertEqual(flow.approve(APPROVER, call["draft_id"]).code, "approval_unavailable")
                def broken():
                    raise OSError("clock unavailable")
                flow._clock_ns = broken
                self.assertEqual(flow.execute(ACTOR, call).code, "approval_unavailable")
                self.assertEqual(flow.write_count, 0)
        for ttl in (0, -1, 86401, 1.5, True, None):
            with self.assertRaises(ValueError):
                self.make_flow(ttl=ttl)

    def test_legacy_payloads_preserve_exact_receipts_but_fail_closed_without_receipt(self):
        flow = self.make_flow(True)
        first = self.make_call(flow, "first")
        second = self.make_call(flow, "second")
        self.assertEqual(flow.execute(ACTOR, first).code, "attached")
        with sqlite3.connect(self.root / "flow.sqlite") as db:
            for call in (first, second):
                payload = json.loads(db.execute("SELECT payload FROM approvals WHERE id=?",
                                                (call["approval_id"],)).fetchone()[0])
                del payload["issued_at_ns"]
                del payload["expires_at_ns"]
                db.execute("UPDATE approvals SET payload=? WHERE id=?",
                           (json.dumps(payload), call["approval_id"]))
            db.execute("DROP TABLE revocations")  # simulate pre-lifecycle schema
        flow = self.make_flow(True)
        self.assertEqual(flow.execute(ACTOR, first).code, "replayed")
        self.assertEqual(flow.execute(ACTOR, second).code, "approval_required")
        self.assertEqual(flow.write_count, 1)
        new = flow.approve(APPROVER, second["draft_id"])
        self.assertEqual(flow.execute(ACTOR, {**second, "approval_id": new.approval_id}).code, "attached")
        self.assertEqual(flow.write_count, 2)

    def test_invalid_persisted_lifecycle_fields_cannot_authorize_write(self):
        flow = self.make_flow(True)
        call = self.make_call(flow)
        with sqlite3.connect(self.root / "flow.sqlite") as db:
            payload = json.loads(db.execute("SELECT payload FROM approvals WHERE id=?",
                                            (call["approval_id"],)).fetchone()[0])
            payload["expires_at_ns"] = "999999999999"
            db.execute("UPDATE approvals SET payload=? WHERE id=?", (json.dumps(payload), call["approval_id"]))
        self.assertEqual(flow.execute(ACTOR, call).code, "approval_required")
        self.assertEqual(flow.write_count, 0)

    def test_revocation_and_expiry_survive_separate_interpreter(self):
        flow = self.make_flow(True)
        revoked = self.make_call(flow, "revoked")
        expires = self.make_call(flow, "expires")
        committed = self.make_call(flow, "committed")
        self.assertEqual(flow.execute(ACTOR, committed, fail_after_commit=True).code, "write_outcome_unknown")
        self.assertEqual(flow.revoke(APPROVER, revoked["approval_id"]).code, "approval_revoked")
        self.assertEqual(flow.revoke(APPROVER, committed["approval_id"]).code, "approval_revoked")
        child = """
import json, sys
from src.support_workflow import Actor, SupportWorkflow, Ticket
data = json.load(sys.stdin)
flow = SupportWorkflow([Ticket("a", "T1", "reset A", revision=1)], lambda _: None, db_path=data["path"],
                       clock_ns=lambda: 105_000_000_000)
actor = Actor("a", "requester", frozenset({"support:read", "support:write"}))
print(json.dumps({"codes": [flow.execute(actor, call).code for call in data["calls"]],
                  "writes": flow.write_count}))
"""
        result = subprocess.run([sys.executable, "-c", child],
                                input=json.dumps({"path": str(self.root / "flow.sqlite"),
                                                  "calls": [revoked, expires, committed]}),
                                capture_output=True, text=True, check=True)
        self.assertEqual(json.loads(result.stdout),
                         {"codes": ["approval_revoked", "approval_expired", "replayed"], "writes": 1})

    def test_serialized_revocation_before_write_and_after_commit(self):
        flow = self.make_flow(True)
        other = self.make_flow(True)
        call = self.make_call(flow)
        entered = Event()
        release = Event()
        original = _SQLiteTransaction.revoke_approval

        def hold_revocation(transaction, approval_id):
            original(transaction, approval_id)
            entered.set()
            if not release.wait(1):
                raise AssertionError("test did not release revocation")

        with patch.object(_SQLiteTransaction, "revoke_approval", hold_revocation):
            with ThreadPoolExecutor(max_workers=2) as pool:
                revocation = pool.submit(flow.revoke, APPROVER, call["approval_id"])
                try:
                    self.assertTrue(entered.wait(1))
                    write = pool.submit(other.execute, ACTOR, call)
                finally:
                    release.set()
                self.assertEqual(revocation.result().code, "approval_revoked")
                self.assertEqual(write.result().code, "approval_revoked")
        self.assertEqual(flow.write_count, 0)

        call = self.make_call(flow, "second")
        entered.clear()
        release.clear()
        original_attach = _SQLiteTransaction.record_attachment

        def hold_attachment(transaction, key, fingerprint):
            original_attach(transaction, key, fingerprint)
            entered.set()
            if not release.wait(1):
                raise AssertionError("test did not release attachment")

        with patch.object(_SQLiteTransaction, "record_attachment", hold_attachment):
            with ThreadPoolExecutor(max_workers=2) as pool:
                write = pool.submit(flow.execute, ACTOR, call, fail_after_commit=True)
                try:
                    self.assertTrue(entered.wait(1))
                    revocation = pool.submit(other.revoke, APPROVER, call["approval_id"])
                finally:
                    release.set()
                self.assertEqual(write.result().code, "write_outcome_unknown")
                self.assertEqual(revocation.result().code, "approval_revoked")
        self.assertEqual(other.execute(ACTOR, call).code, "replayed")
        self.assertEqual(other.write_count, 1)

    def test_expiry_is_checked_after_waiting_for_the_write_lock(self):
        flow = self.make_flow(True)
        call = self.make_call(flow)
        entered = Event()
        original = flow._store.transaction

        @contextmanager
        def signal_transaction():
            entered.set()
            with original() as transaction:
                yield transaction

        db = sqlite3.connect(self.root / "flow.sqlite", isolation_level=None)
        with patch.object(flow._store, "transaction", signal_transaction):
            with ThreadPoolExecutor(max_workers=1) as pool:
                try:
                    db.execute("BEGIN IMMEDIATE")
                    write = pool.submit(flow.execute, ACTOR, call)
                    self.assertTrue(entered.wait(1))
                    self.now += 5 * SECOND
                finally:
                    db.close()
                self.assertEqual(write.result().code, "approval_expired")
        self.assertEqual(flow.write_count, 0)

    def test_busy_revocation_never_reports_success_and_can_retry(self):
        flow = self.make_flow(True)
        call = self.make_call(flow)
        db = sqlite3.connect(self.root / "flow.sqlite", isolation_level=None)
        try:
            db.execute("BEGIN IMMEDIATE")
            self.assertEqual(flow.revoke(APPROVER, call["approval_id"]).code, "approval_outcome_unknown")
        finally:
            db.close()
        self.assertEqual(flow.revoke(APPROVER, call["approval_id"]).code, "approval_revoked")
        self.assertEqual(flow.execute(ACTOR, call).code, "approval_revoked")
        self.assertEqual(flow.write_count, 0)


if __name__ == "__main__":
    unittest.main()
