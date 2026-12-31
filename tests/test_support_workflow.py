import json
import subprocess
import sys
import unittest
from concurrent.futures import ThreadPoolExecutor
from dataclasses import FrozenInstanceError

from src.retriever import GroundedChain
from src.support_demo import Document, SCENARIOS, READ_RETRY_SCENARIOS, run_demo
from src.support_workflow import Actor, SupportWorkflow, Ticket


ACTOR = Actor("a", "requester", frozenset({"support:read", "support:write"}))
APPROVER = Actor("a", "reviewer", frozenset({"support:read", "support:approve"}))
OTHER = Actor("b", "requester", ACTOR.scopes)
FOREIGN_APPROVER = Actor("b", "reviewer", APPROVER.scopes)
READONLY = Actor("a", "requester", frozenset({"support:read"}))


class SupportWorkflowTests(unittest.TestCase):
    def setUp(self):
        self.retrieved = []
        self.generated = 0
        def chain_for(ticket):
            def retrieve(question):
                self.retrieved.append((ticket.tenant, question))
                return [Document("Reset your sample token.", {"source": "policy"})]
            def generate(_messages):
                self.generated += 1
                return json.dumps({"answer": "Reset your sample token.", "citations": [
                    {"id": "S1", "quote": "Reset your sample token."}]})
            return GroundedChain(retrieve=retrieve, generate=generate)
        self.flow = SupportWorkflow([Ticket("a", "T1", "reset A", revision=1), Ticket("b", "T1", "reset B", revision=1)], chain_for)

    def make_call(self, key="idem"):
        proposal = self.flow.prepare(ACTOR, "T1")
        self.assertEqual(proposal.code, "draft_ready")
        self.assertEqual(self.flow.write_count, 0)
        draft = self.flow.review_draft(APPROVER, proposal.draft_id)
        self.assertEqual(draft.answer, "Reset your sample token.")
        self.assertEqual(draft.citations[0].quote, "Reset your sample token.")
        approval = self.flow.approve(APPROVER, proposal.draft_id)
        return dict(tool="attach_draft", ticket_id="T1", draft_id=proposal.draft_id,
                    approval_id=approval.approval_id, idempotency_key=key)

    def test_tenant_scope_precedes_retrieval(self):
        self.assertEqual(self.flow.prepare(Actor("a", "anon", frozenset()), "T1").code, "not_authorized")
        self.assertEqual(self.flow.prepare(OTHER, "missing").code, "not_authorized")
        self.assertEqual(self.retrieved, [])
        self.assertEqual(self.flow.prepare(OTHER, "T1").code, "draft_ready")
        self.assertEqual(self.retrieved, [("b", "reset B")])

    def test_reviewer_separation_and_immutable_draft(self):
        draft_id = self.flow.prepare(ACTOR, "T1").draft_id
        self.assertIsNone(self.flow.review_draft(FOREIGN_APPROVER, draft_id))
        self.assertIsNotNone(self.flow.review_draft(READONLY, draft_id))
        self.assertIsNone(self.flow.review_draft(Actor("a", "different", READONLY.scopes), draft_id))
        self.assertIsNone(self.flow.review_draft(Actor("a", "requester", frozenset()), draft_id))
        self_approver = Actor("a", "requester", ACTOR.scopes | {"support:approve"})
        self.assertEqual(self.flow.approve(self_approver, draft_id).code, "not_authorized")
        self.assertEqual(self.flow.approve(FOREIGN_APPROVER, draft_id).code, "not_authorized")
        draft = self.flow.review_draft(APPROVER, draft_id)
        with self.assertRaises(FrozenInstanceError):
            draft.answer = "changed"
        with self.assertRaises(FrozenInstanceError):
            draft.citations[0].quote = "changed"
        self.assertEqual(self.flow.write_count, 0)

    def test_schema_rejects_spoofed_and_coerced_fields(self):
        call = self.make_call()
        for bad in (None, [], {**call, "tenant": "a"}, {**call, "approved": True}, {**call, "ticket_revision": 2},
                    {**call, "tool": "delete_ticket"}, {**call, "ticket_id": 1},
                    {**call, "idempotency_key": ""}, {**call, "idempotency_key": "a"*65},
                    {**call, "ticket_id": "T1\n"}):
            self.assertEqual(self.flow.execute(ACTOR, bad).code, "invalid_tool_call", bad)
        self.assertEqual(self.flow.write_count, 0)

    def test_scope_tenant_requester_and_ticket_checks(self):
        call = self.make_call()
        for actor in (OTHER, READONLY, Actor("a", "different", ACTOR.scopes)):
            self.assertEqual(self.flow.execute(actor, call).code, "not_authorized")
        self.assertEqual(self.flow.execute(ACTOR, {**call, "ticket_id": "T9"}).code, "not_authorized")
        self.assertEqual(self.flow.write_count, 0)

    def test_exact_approval(self):
        first = self.make_call()
        second = self.make_call()
        self.assertEqual(self.flow.execute(ACTOR, {**first, "approval_id": "missing"}).code, "approval_required")
        self.assertEqual(self.flow.execute(ACTOR, {**first, "approval_id": second["approval_id"]}).code, "approval_required")
        self.assertEqual(self.flow.write_count, 0)

    def test_replay_conflict_and_alternate_key(self):
        first = self.make_call()
        second = self.make_call()
        self.assertEqual(self.flow.execute(ACTOR, first).code, "attached")
        self.assertEqual(self.flow.execute(ACTOR, first).code, "replayed")
        self.assertEqual(self.flow.execute(READONLY, first).code, "not_authorized")
        self.assertEqual(self.flow.execute(ACTOR, second).code, "idempotency_conflict")
        self.assertEqual(self.flow.execute(ACTOR, {**first, "idempotency_key": "new"}).code, "already_attached")
        self.assertEqual(self.flow.write_count, 1)

    def test_connector_failure_before_commit_retry(self):
        call = self.make_call()
        self.assertEqual(self.flow.execute(ACTOR, call, fail_before_write=True).code, "connector_unavailable")
        self.assertEqual(self.flow.write_count, 0)
        self.assertEqual(self.flow.execute(ACTOR, call).code, "attached")
        self.assertEqual(self.flow.execute(ACTOR, call, fail_before_write=True).code, "replayed")
        self.assertEqual(self.flow.write_count, 1)

    def test_concurrent_replays_have_one_write(self):
        call = self.make_call()
        with ThreadPoolExecutor(max_workers=8) as pool:
            outcomes = list(pool.map(lambda _: self.flow.execute(ACTOR, call).code, range(64)))
        self.assertEqual(outcomes.count("attached"), 1)
        self.assertEqual(outcomes.count("replayed"), 63)
        self.assertEqual(self.flow.write_count, 1)

    def test_invalid_citation_never_creates_draft(self):
        def chain(_ticket):
            return GroundedChain(
                retrieve=lambda _: [Document("Real passage.", {"source": "policy"})],
                generate=lambda _: json.dumps({"answer":"Fake", "citations":[{"id":"S1","quote":"Fake"}]}))
        flow = SupportWorkflow([Ticket("a", "T1", "reset", revision=1)], chain)
        self.assertEqual(flow.prepare(ACTOR, "T1").code, "grounding_abstained")
        self.assertEqual(flow.approve(APPROVER, "missing").code, "not_authorized")
        self.assertEqual(flow.write_count, 0)

    def test_actual_cli_scenarios(self):
        cases = {
            "approved-replay": (["draft_ready", "approved", "attached", "replayed", "already_attached"], 1, 1),
            "cross-tenant": (["not_authorized"], 0, 0),
            "no-approval": (["draft_ready", "approval_required"], 1, 0),
            "self-approval": (["draft_ready", "not_authorized", "approval_required"], 1, 0),
            "revoked-scope": (["draft_ready", "approved", "not_authorized"], 1, 0),
            "invalid-schema": (["draft_ready", "approved", "invalid_tool_call"], 1, 0),
            "abstain": (["grounding_abstained"], 1, 0),
            "provider-failure": (["query_unavailable"], 1, 0),
            "generation-failure": (["query_unavailable"], 1, 0),
            "connector-retry": (["draft_ready", "approved", "connector_unavailable", "attached", "replayed"], 1, 1),
            "durable-retry": (["draft_ready", "approved", "connector_unavailable", "write_outcome_unknown", "not_authorized", "replayed", "already_attached"], 1, 1),
            "approval-expiry": (["draft_ready", "approved", "connector_unavailable", "approval_expired",
                                 "approved", "attached", "replayed"], 1, 1),
            "approval-revocation": (["draft_ready", "approved", "approval_revoked", "approval_revoked",
                                     "approved", "write_outcome_unknown", "approval_revoked",
                                     "not_authorized", "replayed", "already_attached"], 1, 1),
            "ticket-revision": (["draft_ready", "approved", "connector_unavailable", "ticket_revision_updated",
                                 "ticket_revision_changed", "ticket_revision_changed", "draft_ready", "approved",
                                 "attached", "replayed"], 2, 1),
            "ticket-revision-replay": (["draft_ready", "approved", "write_outcome_unknown",
                                        "ticket_revision_updated", "not_authorized", "replayed",
                                        "already_attached"], 1, 1),
            "conflict": (["draft_ready", "approved", "attached", "draft_ready", "approved", "idempotency_conflict"], 2, 1),
        }
        self.assertEqual(set(cases), set(SCENARIOS) - set(READ_RETRY_SCENARIOS))
        for scenario, (codes, reads, writes) in cases.items():
            with self.subTest(scenario=scenario):
                result = subprocess.run([sys.executable, "-m", "src.support_demo", scenario],
                                        capture_output=True, text=True, check=True)
                expected = dict(scenario=scenario, outcomes=codes, retrieval_calls=reads,
                                writes=writes, fixture="synthetic")
                self.assertEqual(json.loads(result.stdout), expected)
                self.assertEqual(run_demo(scenario), expected)


if __name__ == "__main__":
    unittest.main()
