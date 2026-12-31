"""Bounded retries at the read-only support adapter boundary."""
import json
import sqlite3
import subprocess
import sys
import unittest
from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock

from src.retriever import GroundedChain
from src.support_demo import Document, READ_RETRY_SCENARIOS, run_demo
from src.support_workflow import Actor, SupportWorkflow, Ticket, TransientReadError

ACTOR = Actor("tenant-a", "requester", frozenset({"support:read", "support:write"}))
REVIEWER = Actor("tenant-a", "reviewer", frozenset({"support:read", "support:approve"}))
TICKET = Ticket("tenant-a", "T1", "synthetic reset", 1)
UPDATED = Ticket("tenant-a", "T1", "revised synthetic reset", 2)
DOC = Document("Reset a sample token.", {"source": "fixture"})
RAW = json.dumps({"answer": DOC.page_content, "citations": [{"id": "S1", "quote": DOC.page_content}]})


class ReadRetryTests(unittest.TestCase):
    def make_flow(self, retrieve, generate=None, **kwargs):
        generate = Mock(return_value=RAW) if generate is None else generate
        factory = Mock(return_value=GroundedChain(retrieve=retrieve, generate=generate))
        flow = SupportWorkflow([TICKET], factory, **kwargs)
        return flow, factory, generate

    def test_recovers_only_read_then_requires_approval(self):
        retrieve = Mock(side_effect=[TransientReadError("secret"), [DOC]])
        flow, factory, generate = self.make_flow(retrieve, max_read_attempts=3)
        proposal = flow.prepare(ACTOR, "T1")
        self.assertEqual((proposal.code, proposal.read_attempts), ("draft_ready", 2))
        self.assertEqual(retrieve.call_count, 2)
        self.assertEqual(factory.call_count, 1)
        self.assertEqual(generate.call_count, 1)
        self.assertEqual(flow.write_count, 0)
        call = dict(tool="attach_draft", ticket_id="T1", draft_id=proposal.draft_id,
                    approval_id="missing", idempotency_key="key")
        self.assertEqual(flow.execute(ACTOR, call).code, "approval_required")
        self.assertEqual(flow.execute(ACTOR, call).read_attempts, None)
        self.assertEqual(flow.write_count, 0)

    def test_exhaustion_no_partial_draft_or_generation(self):
        retrieve = Mock(side_effect=TransientReadError("tenant-a / T1 / provider-secret"))
        flow, factory, generate = self.make_flow(retrieve, max_read_attempts=3)
        result = flow.prepare(ACTOR, "T1")
        self.assertEqual(asdict(result), dict(code="read_retry_exhausted", draft_id=None,
                                              approval_id=None, read_attempts=3))
        self.assertEqual((retrieve.call_count, factory.call_count, generate.call_count), (3, 1, 0))
        self.assertEqual(flow.write_count, 0)
        self.assertEqual(flow.approve(REVIEWER, "missing").code, "not_authorized")

    def test_partial_iterator_discarded_before_query(self):
        leaked = Document("Do not use this partial hit.", {"source": "partial"})
        def incomplete():
            yield leaked
            raise TransientReadError("raw connector payload")
        retrieve = Mock(side_effect=[incomplete(), [DOC]])
        flow, _, generate = self.make_flow(retrieve, max_read_attempts=2)
        result = flow.prepare(ACTOR, "T1")
        self.assertEqual((result.code, result.read_attempts), ("draft_ready", 2))
        payload = json.loads(generate.call_args.args[0][1][1])
        self.assertEqual(payload["evidence"], [{"id": "S1", "text": DOC.page_content}])
        draft = flow.review_draft(REVIEWER, result.draft_id)
        self.assertEqual(draft.citations[0].source, "fixture")
        self.assertEqual(flow.write_count, 0)

    def test_non_transient_and_generation_and_factory_are_not_retried(self):
        for error in (TimeoutError("raw timeout"), PermissionError("raw denied"), RuntimeError("raw unclassified")):
            with self.subTest(error=type(error)):
                retrieve = Mock(side_effect=error)
                flow, factory, generate = self.make_flow(retrieve, max_read_attempts=3)
                result = flow.prepare(ACTOR, "T1")
                self.assertEqual(asdict(result), dict(code="query_unavailable", draft_id=None,
                                                      approval_id=None, read_attempts=1))
                self.assertEqual((retrieve.call_count, factory.call_count, generate.call_count), (1, 1, 0))
                self.assertEqual(flow.write_count, 0)
        retrieve = Mock(return_value=[DOC])
        generate = Mock(side_effect=TransientReadError("not a read failure"))
        flow, factory, _ = self.make_flow(retrieve, generate, max_read_attempts=3)
        result = flow.prepare(ACTOR, "T1")
        self.assertEqual((result.code, result.read_attempts, result.draft_id), ("query_unavailable", 1, None))
        self.assertEqual((retrieve.call_count, factory.call_count, generate.call_count), (1, 1, 1))
        self.assertEqual(flow.write_count, 0)
        factory.side_effect = TransientReadError("construction failure")
        result = flow.prepare(ACTOR, "T1")
        self.assertEqual((result.code, result.read_attempts, result.draft_id), ("query_unavailable", 0, None))
        self.assertEqual((retrieve.call_count, factory.call_count, generate.call_count), (1, 2, 1))

    def test_terminal_after_transient_uses_no_remaining_budget(self):
        retrieve = Mock(side_effect=[TransientReadError("raw transient"), PermissionError("raw denied"), [DOC]])
        flow, _, generate = self.make_flow(retrieve, max_read_attempts=3)
        result = flow.prepare(ACTOR, "T1")
        self.assertEqual((result.code, result.read_attempts, result.draft_id), ("query_unavailable", 2, None))
        self.assertEqual((retrieve.call_count, generate.call_count, flow.write_count), (2, 0, 0))

    def test_default_does_not_retry_even_explicit_transient(self):
        retrieve = Mock(side_effect=TransientReadError("raw"))
        flow, _, generate = self.make_flow(retrieve)
        result = flow.prepare(ACTOR, "T1")
        self.assertEqual((result.code, result.read_attempts, result.draft_id), ("query_unavailable", None, None))
        self.assertEqual((retrieve.call_count, generate.call_count), (1, 0))

    def test_denied_and_stale_before_retrieval_have_zero_attempts(self):
        retrieve = Mock(return_value=[DOC])
        flow, factory, generate = self.make_flow(retrieve, max_read_attempts=3)
        for denied in (Actor("tenant-b", "same", ACTOR.scopes), Actor("tenant-a", "same", frozenset())):
            result = flow.prepare(denied, "T1")
            self.assertEqual((result.code, result.read_attempts), ("not_authorized", 0))
        self.assertEqual((retrieve.call_count, factory.call_count, generate.call_count), (0, 0, 0))
        with TemporaryDirectory() as directory:
            path = Path(directory) / "state.sqlite"
            first, _, _ = self.make_flow(retrieve, max_read_attempts=3, db_path=path)
            stale, stale_factory, _ = self.make_flow(retrieve, max_read_attempts=3, db_path=path)
            self.assertEqual(first.advance_ticket(UPDATED, expected_revision=1).code, "ticket_revision_updated")
            result = stale.prepare(ACTOR, "T1")
            self.assertEqual((result.code, result.read_attempts), ("ticket_revision_changed", 0))
            self.assertEqual(stale_factory.call_count, 0)
            self.assertEqual(stale.write_count, 0)

    def test_revision_change_during_transient_read_blocks_retry(self):
        for durable in (False, True):
            with self.subTest(durable=durable), TemporaryDirectory() as directory:
                config = {"db_path": Path(directory) / "state.sqlite"} if durable else {}
                def failed(_):
                    self.assertEqual(host.advance_ticket(UPDATED, expected_revision=1).code,
                                     "ticket_revision_updated")
                    raise TransientReadError("raw")
                retrieve = Mock(side_effect=failed)
                flow, _, generate = self.make_flow(retrieve, max_read_attempts=3, **config)
                host = self.make_flow(retrieve, max_read_attempts=3, **config)[0] if durable else flow
                result = flow.prepare(ACTOR, "T1")
                self.assertEqual((result.code, result.read_attempts, result.draft_id),
                                 ("ticket_revision_changed", 1, None))
                self.assertEqual((retrieve.call_count, generate.call_count, flow.write_count), (1, 0, 0))

    def test_revision_change_during_successful_read_precedes_generation(self):
        def read(_):
            self.assertEqual(flow.advance_ticket(UPDATED, expected_revision=1).code, "ticket_revision_updated")
            return [DOC]
        retrieve = Mock(side_effect=read)
        flow, _, generate = self.make_flow(retrieve, max_read_attempts=2)
        result = flow.prepare(ACTOR, "T1")
        self.assertEqual((result.code, result.read_attempts, result.draft_id),
                         ("ticket_revision_changed", 1, None))
        self.assertEqual(generate.call_count, 0)

    def test_lost_write_ack_reconciles_without_retrieval_generation_or_second_write(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "state.sqlite"
            retrieve = Mock(side_effect=[TransientReadError("raw"), [DOC]])
            flow, _, generate = self.make_flow(retrieve, max_read_attempts=3, db_path=path)
            proposal = flow.prepare(ACTOR, "T1")
            grant = flow.approve(REVIEWER, proposal.draft_id)
            call = dict(tool="attach_draft", ticket_id="T1", draft_id=proposal.draft_id,
                        approval_id=grant.approval_id, idempotency_key="key")
            self.assertEqual(flow.execute(ACTOR, call, fail_before_write=True).code, "connector_unavailable")
            self.assertEqual(flow.write_count, 0)
            self.assertEqual(flow.execute(ACTOR, call, fail_after_commit=True).code, "write_outcome_unknown")
            self.assertEqual(flow.write_count, 1)
            restarted, factory2, generate2 = self.make_flow(retrieve, max_read_attempts=3, db_path=path)
            self.assertEqual(restarted.execute(ACTOR, call).code, "replayed")
            self.assertEqual(restarted.execute(ACTOR, {**call, "idempotency_key": "other"}).code, "already_attached")
            self.assertEqual(restarted.write_count, 1)
            self.assertEqual((retrieve.call_count, generate.call_count, factory2.call_count, generate2.call_count),
                             (2, 1, 0, 0))

    def test_revision_change_on_last_attempt_precedes_exhaustion(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "state.sqlite"
            def failed(_):
                if retrieve.call_count == 2:
                    self.assertEqual(flow.advance_ticket(UPDATED, expected_revision=1).code,
                                     "ticket_revision_updated")
                raise TransientReadError("raw")
            retrieve = Mock(side_effect=failed)
            flow, _, generate = self.make_flow(retrieve, max_read_attempts=2, db_path=path)
            result = flow.prepare(ACTOR, "T1")
            self.assertEqual((result.code, result.read_attempts, result.draft_id),
                             ("ticket_revision_changed", 2, None))
            self.assertEqual((retrieve.call_count, generate.call_count), (2, 0))
            with sqlite3.connect(path) as db:
                self.assertEqual([db.execute(f"SELECT count(*) FROM {table}").fetchone()[0]
                                  for table in ("drafts", "approvals", "attachments")], [0, 0, 0])

    def test_budget_validation(self):
        for value in (None, 0, -1, 4, True, 2.0, "3"):
            with self.subTest(value=value), self.assertRaises(ValueError):
                self.make_flow(Mock(), max_read_attempts=value)

    def test_actual_cli(self):
        cases = {
            "read-retry-recovered": (["draft_ready", "approved", "attached"], 2, 1, 1),
            "read-retry-exhausted": (["read_retry_exhausted"], 3, 0, 0),
            "read-retry-terminal": (["query_unavailable"], 1, 0, 0),
            "read-retry-stale": (["ticket_revision_changed"], 1, 0, 0),
            "read-retry-generation": (["query_unavailable"], 2, 1, 0),
        }
        self.assertEqual(set(cases), set(READ_RETRY_SCENARIOS))
        for scenario, (codes, reads, generations, writes) in cases.items():
            with self.subTest(scenario=scenario):
                expected = dict(scenario=scenario, outcomes=codes, retrieval_calls=reads,
                                read_attempts=reads, generation_calls=generations, writes=writes, fixture="synthetic")
                cli = subprocess.run([sys.executable, "-m", "src.support_demo", scenario],
                                     capture_output=True, text=True, check=True)
                self.assertEqual(json.loads(cli.stdout), expected)
                self.assertEqual(cli.stderr, "")
                self.assertEqual(run_demo(scenario), expected)


if __name__ == "__main__":
    unittest.main()
