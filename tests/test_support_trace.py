"""Content-free action observation on the real synthetic support workflow."""
import json
import subprocess
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock

from src.retriever import GroundedChain
from src.support_demo import Document, SCENARIOS, run_demo
from src.support_workflow import Actor, SupportWorkflow, Ticket, TransientReadError


TENANT = "customer-private-123"
TICKET = Ticket(TENANT, "ticket-secret-456", "private-question-789", 1)
REVISED = Ticket(TENANT, TICKET.ticket_id, "private-revised-question-012", 2)
ACTOR = Actor(TENANT, "private-requester-345", frozenset({"support:read", "support:write"}))
REVIEWER = Actor(TENANT, "private-reviewer-678", frozenset({"support:read", "support:approve"}))
FOREIGN = Actor("private-foreign-901", ACTOR.actor_id, ACTOR.scopes)
DOC = Document("private-document-234", {"source": "private-source-567"})
ANSWER = "private-answer-890"
RAW = json.dumps({"answer": ANSWER, "citations": [{"id": "S1", "quote": DOC.page_content}]})
PRIVATE_ERROR = "private-provider-error-123"
IDEM = "private-idempotency-456"


class ActionTraceTests(unittest.TestCase):
    def make_flow(self, *, retrieve=None, generate=None, **kwargs):
        return SupportWorkflow([TICKET], lambda _: GroundedChain(
            Mock(return_value=[DOC]) if retrieve is None else retrieve,
            Mock(return_value=RAW) if generate is None else generate), **kwargs)

    def assert_event(self, event, action, outcome, attempts=None, elapsed=1.5):
        self.assertEqual(event, dict(event="support.action.v1", action=action,
                                     outcome=outcome, read_attempts=attempts, elapsed_ms=elapsed))
        payload = json.dumps(event)
        for secret in (TENANT, TICKET.ticket_id, TICKET.question, REVISED.question,
                       ACTOR.actor_id, REVIEWER.actor_id, FOREIGN.tenant, DOC.page_content,
                       DOC.metadata["source"], ANSWER, PRIVATE_ERROR, IDEM, "S1"):
            self.assertNotIn(secret, payload)

    def approve_call(self, flow):
        draft = flow.prepare(ACTOR, TICKET.ticket_id)
        self.assertEqual(draft.code, "draft_ready")
        grant = flow.approve(REVIEWER, draft.draft_id)
        self.assertEqual(grant.code, "approved")
        return dict(tool="attach_draft", ticket_id=TICKET.ticket_id, draft_id=draft.draft_id,
                    approval_id=grant.approval_id, idempotency_key=IDEM)

    def test_default_no_clock_or_sink_calls(self):
        trace_clock = Mock(side_effect=AssertionError("no trace clock when disabled"))
        flow = self.make_flow(trace_clock_ns=trace_clock)
        call = self.approve_call(flow)
        self.assertEqual(flow.execute(ACTOR, call).code, "attached")
        self.assertEqual(flow.write_count, 1)
        trace_clock.assert_not_called()

    def test_complete_lifecycle_trace_one_event_per_action_without_ids(self):
        clock = iter(i * 1_500_000 for i in range(18))
        events = []
        flow = self.make_flow(trace_sink=events.append, trace_clock_ns=lambda: next(clock))
        self.assertEqual(flow.prepare(FOREIGN, TICKET.ticket_id).code, "not_authorized")
        draft = flow.prepare(ACTOR, TICKET.ticket_id)
        self.assertIsNone(flow.review_draft(FOREIGN, draft.draft_id))
        self.assertEqual(flow.review_draft(REVIEWER, draft.draft_id).answer, ANSWER)
        grant = flow.approve(REVIEWER, draft.draft_id)
        call = dict(tool="attach_draft", ticket_id=TICKET.ticket_id, draft_id=draft.draft_id,
                    approval_id=grant.approval_id, idempotency_key=IDEM)
        self.assertEqual(flow.execute(ACTOR, {**call, "private-extra": True}).code, "invalid_tool_call")
        self.assertEqual(flow.revoke(REVIEWER, grant.approval_id).code, "approval_revoked")
        self.assertEqual(flow.execute(ACTOR, call).code, "approval_revoked")
        self.assertEqual(flow.advance_ticket(REVISED, expected_revision=1).code, "ticket_revision_updated")
        self.assertEqual(flow.write_count, 0)
        expected = [
            ("prepare", "not_authorized"), ("prepare", "draft_ready"),
            ("review_draft", "not_authorized"), ("review_draft", "reviewed"),
            ("approve", "approved"), ("execute", "invalid_tool_call"),
            ("revoke", "approval_revoked"), ("execute", "approval_revoked"),
            ("advance_ticket", "ticket_revision_updated"),
        ]
        self.assertEqual(len(events), len(expected))
        for event, (action, outcome) in zip(events, expected):
            self.assert_event(event, action, outcome)
            self.assertNotIn(draft.draft_id, json.dumps(event))
            self.assertNotIn(grant.approval_id, json.dumps(event))

    def test_read_attempts_distinguish_denial_success_exhaustion_and_abstention(self):
        cases = [
            (FOREIGN, [], RAW, "not_authorized", 0, 0),
            (ACTOR, [TransientReadError(PRIVATE_ERROR), [DOC]], RAW, "draft_ready", 2, 1),
            (ACTOR, [TransientReadError(PRIVATE_ERROR)] * 3, RAW, "read_retry_exhausted", 3, 0),
            (ACTOR, [PermissionError(PRIVATE_ERROR)], RAW, "query_unavailable", 1, 0),
            (ACTOR, [[]], RAW, "grounding_abstained", 1, 0),
            (ACTOR, [[DOC]], TransientReadError(PRIVATE_ERROR), "query_unavailable", 1, 1),
        ]
        for actor, reads, raw, outcome, attempts, generations in cases:
            with self.subTest(outcome=outcome, attempts=attempts):
                retrieve = Mock(side_effect=reads)
                generate = Mock(side_effect=[raw])
                events = []
                clock = iter((0, 1_500_000))
                flow = self.make_flow(retrieve=retrieve, generate=generate, max_read_attempts=3,
                                      trace_sink=events.append, trace_clock_ns=lambda: next(clock))
                result = flow.prepare(actor, TICKET.ticket_id)
                self.assertEqual(result.code, outcome)
                self.assertEqual((result.read_attempts, retrieve.call_count, generate.call_count),
                                 (attempts, attempts, generations))
                self.assertEqual(len(events), 1)
                self.assert_event(events[0], "prepare", outcome, attempts)
                self.assertEqual(flow.write_count, 0)

    def test_nested_ticket_revision_emits_separate_completed_actions(self):
        events = []
        clock = iter((0, 500_000, 2_000_000, 4_000_000))
        def retrieve(_):
            self.assertEqual(flow.advance_ticket(REVISED, expected_revision=1).code,
                             "ticket_revision_updated")
            raise TransientReadError(PRIVATE_ERROR)
        generate = Mock()
        flow = self.make_flow(retrieve=retrieve, generate=generate, max_read_attempts=3,
                              trace_sink=events.append, trace_clock_ns=lambda: next(clock))
        self.assertEqual(flow.prepare(ACTOR, TICKET.ticket_id).code, "ticket_revision_changed")
        generate.assert_not_called()
        self.assert_event(events[0], "advance_ticket", "ticket_revision_updated")
        self.assert_event(events[1], "prepare", "ticket_revision_changed", 1, 4.0)
        self.assertEqual(len(events), 2)

    def test_durable_unknown_write_and_replay_are_not_two_writes(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "mock.sqlite"
            events = []
            # Observe actual committed state from the sink: if emitted inside the
            # SQLite transaction this would wait/fail instead of seeing the receipt.
            snapshots = []
            clock = iter(i * 1_500_000 for i in range(12))
            def sink(event):
                snapshots.append(active.write_count)
                events.append(event)
            active = self.make_flow(db_path=path, trace_sink=sink, trace_clock_ns=lambda: next(clock))
            call = self.approve_call(active)
            self.assertEqual(active.execute(ACTOR, call, fail_before_commit=True).code,
                             "connector_unavailable")
            self.assertEqual(active.execute(ACTOR, call, fail_after_commit=True).code,
                             "write_outcome_unknown")
            active = self.make_flow(db_path=path, trace_sink=sink, trace_clock_ns=lambda: next(clock))
            self.assertEqual(active.execute(ACTOR, call).code, "replayed")
            self.assertEqual(active.execute(ACTOR, {**call, "idempotency_key": "different"}).code,
                             "already_attached")
            self.assertEqual(snapshots, [0, 0, 0, 1, 1, 1])
            self.assertEqual(active.write_count, 1)
            for event, outcome in zip(events[2:], ("connector_unavailable", "write_outcome_unknown",
                                                   "replayed", "already_attached")):
                self.assert_event(event, "execute", outcome)
                for secret in call["draft_id"], call["approval_id"]:
                    self.assertNotIn(secret, json.dumps(event))

    def test_bad_trace_clock_degrades_to_null_and_does_not_affect_grant_clock(self):
        for samples in ((OSError(PRIVATE_ERROR), 20), (5, 3), (True, 20), (5, "20"),
                        (5, 2**80), (5, None)):
            with self.subTest(samples=samples):
                events = []
                flow = self.make_flow(trace_sink=events.append, trace_clock_ns=Mock(side_effect=samples))
                self.assertEqual(flow.prepare(ACTOR, TICKET.ticket_id).code, "draft_ready")
                self.assertEqual(len(events), 1)
                self.assert_event(events[0], "prepare", "draft_ready", elapsed=None)
        now = [5_000_000_000]
        flow = self.make_flow(trace_sink=lambda _: None, trace_clock_ns=lambda: -1,
                              clock_ns=lambda: now[0], approval_ttl_seconds=1)
        call = self.approve_call(flow)
        now[0] += 1_000_000_000
        self.assertEqual(flow.execute(ACTOR, call).code, "approval_expired")
        self.assertEqual(flow.write_count, 0)

    def test_sink_exception_preserves_outcome_including_write_and_unexpected_exception(self):
        broken_sink = Mock(side_effect=OSError(PRIVATE_ERROR))
        flow = self.make_flow(trace_sink=broken_sink)
        call = self.approve_call(flow)
        self.assertEqual(flow.execute(ACTOR, call).code, "attached")
        self.assertEqual(flow.write_count, 1)
        self.assertEqual(flow.execute(ACTOR, call).code, "replayed")
        # Invalid trusted fault flag must still raise instead of a trace failure.
        with self.assertRaisesRegex(ValueError, "requires SQLite"):
            flow.execute(ACTOR, call, fail_after_commit=True)
        self.assertEqual(broken_sink.call_count, 5)
        event = broken_sink.call_args.args[0]
        self.assert_event(event, "execute", "operation_error", elapsed=event["elapsed_ms"])

    def test_cli_trace_is_opt_in_stderr_jsonl_and_legacy_stdout_unchanged(self):
        for scenario in SCENARIOS:
            with self.subTest(scenario=scenario):
                baseline = run_demo(scenario)
                traced = subprocess.run([sys.executable, "-m", "src.support_demo", scenario, "--trace"],
                                        capture_output=True, text=True, check=True)
                self.assertEqual(json.loads(traced.stdout), baseline)
                events = [json.loads(line) for line in traced.stderr.splitlines()]
                self.assertTrue(events)
                # Demo summary records Outcomes only; review_draft has a separate
                # content-free event, as does the nested stale-read host update.
                recorded = [e["outcome"] for e in events if e["action"] != "review_draft"]
                if scenario == "read-retry-stale":
                    recorded.remove("ticket_revision_updated")
                self.assertEqual(recorded, baseline["outcomes"])
                for event in events:
                    self.assertIsInstance(event["elapsed_ms"], (int, float))
                    self.assertGreaterEqual(event["elapsed_ms"], 0)
                    self.assert_event(event, event["action"], event["outcome"],
                                      event["read_attempts"], elapsed=event["elapsed_ms"])
                self.assertNotIn("synthetic raw connector", traced.stderr)
                self.assertNotIn("How do I reset my token", traced.stderr)
                self.assertNotIn("tenant-a", traced.stderr)
                self.assertNotIn("T1", traced.stderr)
        plain = subprocess.run([sys.executable, "-m", "src.support_demo", "durable-retry"],
                               capture_output=True, text=True, check=True)
        self.assertEqual(plain.stderr, "")


if __name__ == "__main__":
    unittest.main()
