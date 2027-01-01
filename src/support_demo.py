"""Run an offline, synthetic support-tool contract through the real query path."""

import argparse
import json
import sys
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory

from .retriever import GroundedChain
from .support_workflow import Actor, SupportWorkflow, Ticket, TransientReadError


@dataclass
class Document:
    page_content: str
    metadata: dict


def run_demo(scenario: str, *, trace_sink=None) -> dict:
    if scenario in ("durable-retry", "approval-expiry", "approval-revocation", "ticket-revision", "ticket-revision-replay"):
        with TemporaryDirectory() as directory:
            return _run_demo(scenario, Path(directory) / "support.sqlite", trace_sink=trace_sink)
    return _run_demo(scenario, trace_sink=trace_sink)


def _run_demo(scenario: str, db_path: Path | None = None, *, trace_sink=None) -> dict:
    requester = Actor("tenant-a", "agent", frozenset({"support:read", "support:write"}))
    approver = Actor("tenant-a", "reviewer", frozenset({"support:read", "support:approve"}))
    foreign = Actor("tenant-b", "agent", requester.scopes)
    readonly = Actor("tenant-a", "agent", frozenset({"support:read"}))
    self_approver = Actor("tenant-a", "agent", requester.scopes | {"support:approve"})
    reads = []
    generations = []

    def chain_for(ticket):
        text = ("Follow the revised synthetic reset procedure." if ticket.revision == 2
                else "Reset the sample token in the account settings.")
        def retrieve(_question):
            reads.append(ticket.ticket_id)
            if scenario == "read-retry-stale" and len(reads) == 1:
                updated = Ticket(ticket.tenant, ticket.ticket_id, "Revised synthetic request", revision=2)
                assert workflow.advance_ticket(updated, expected_revision=1).code == "ticket_revision_updated"
                raise TransientReadError("synthetic raw connector payload")
            if scenario == "read-retry-exhausted" or (
                    scenario in ("read-retry-recovered", "read-retry-generation") and len(reads) == 1):
                raise TransientReadError("synthetic raw connector payload")
            if scenario == "read-retry-terminal":
                raise PermissionError("synthetic raw connector payload")
            if scenario == "provider-failure":
                raise RuntimeError("synthetic provider failure")
            return [] if scenario == "abstain" else [Document(text, {"source": "synthetic-policy"})]
        def generate(_messages):
            generations.append(1)
            if scenario == "read-retry-generation":
                raise TransientReadError("synthetic generation error")
            if scenario == "generation-failure":
                raise RuntimeError("synthetic generation failure")
            return json.dumps({"answer": text, "citations": [{"id": "S1", "quote": text}]})
        return GroundedChain(retrieve=retrieve, generate=generate)

    tickets = [Ticket("tenant-a", "T1", "How do I reset my token?", revision=1)]
    # Deterministic trusted clock for the synthetic approval lifecycle.
    now = 10_000_000_000
    def open_workflow():
        return SupportWorkflow(tickets, chain_for, db_path=db_path,
                               approval_ttl_seconds=5, clock_ns=lambda: now, trace_sink=trace_sink,
                               max_read_attempts=3 if scenario in READ_RETRY_SCENARIOS else 1)

    workflow = open_workflow()
    codes = []
    def record(outcome):
        codes.append(outcome.code)
        return outcome

    if scenario == "cross-tenant":
        record(workflow.prepare(foreign, "T1"))
    else:
        draft = record(workflow.prepare(requester, "T1"))
        if draft.code == "draft_ready":
            if scenario == "self-approval":
                record(workflow.approve(self_approver, draft.draft_id))
            if scenario in ("no-approval", "self-approval"):
                grant = None
            else:
                # Synthetic reviewer decision after inspecting the exact stored draft.
                assert workflow.review_draft(approver, draft.draft_id) is not None
                grant = record(workflow.approve(approver, draft.draft_id))
            call = {"tool": "attach_draft", "ticket_id": "T1", "draft_id": draft.draft_id,
                    "approval_id": grant.approval_id if grant else "missing", "idempotency_key": "key-1"}
            if scenario == "invalid-schema":
                record(workflow.execute(requester, {**call, "tenant": "tenant-a"}))
            elif scenario == "revoked-scope":
                record(workflow.execute(readonly, call))
            elif scenario == "connector-retry":
                record(workflow.execute(requester, call, fail_before_write=True))
                record(workflow.execute(requester, call))
                record(workflow.execute(requester, call))
            elif scenario == "durable-retry":
                record(workflow.execute(requester, call, fail_before_commit=True))
                assert workflow.write_count == 0
                record(workflow.execute(requester, call, fail_after_commit=True))
                # Reopen using a fresh instance and the original tool call, no re-query.
                workflow = open_workflow()
                record(workflow.execute(readonly, call))
                record(workflow.execute(requester, call))
                record(workflow.execute(requester, {**call, "idempotency_key": "new-key"}))
            elif scenario == "approval-expiry":
                record(workflow.execute(requester, call, fail_before_write=True))
                now += 5_000_000_000  # deadline is exclusive; no sleeping
                workflow = open_workflow()
                record(workflow.execute(requester, call))
                assert workflow.write_count == 0
                replacement = record(workflow.approve(approver, draft.draft_id))
                fresh_call = {**call, "approval_id": replacement.approval_id}
                record(workflow.execute(requester, fresh_call))
                now += 5_000_000_000
                record(workflow.execute(requester, fresh_call))
            elif scenario == "approval-revocation":
                record(workflow.revoke(approver, grant.approval_id))
                workflow = open_workflow()
                record(workflow.execute(requester, call))
                assert workflow.write_count == 0
                replacement = record(workflow.approve(approver, draft.draft_id))
                fresh_call = {**call, "approval_id": replacement.approval_id}
                record(workflow.execute(requester, fresh_call, fail_after_commit=True))
                record(workflow.revoke(approver, replacement.approval_id))
                workflow = open_workflow()
                record(workflow.execute(readonly, fresh_call))
                record(workflow.execute(requester, fresh_call))
                record(workflow.execute(requester, {**fresh_call, "idempotency_key": "new-key"}))
            elif scenario in ("ticket-revision", "ticket-revision-replay"):
                lost = scenario == "ticket-revision-replay"
                record(workflow.execute(requester, call, fail_before_write=not lost,
                                        fail_after_commit=lost))
                updated = Ticket("tenant-a", "T1", "How do I reset my token after an account change?",
                                 revision=2)
                record(workflow.advance_ticket(updated, expected_revision=1))
                tickets[0] = updated
                workflow = open_workflow()
                if lost:
                    record(workflow.execute(readonly, call))
                    record(workflow.execute(requester, call))
                    record(workflow.execute(requester, {**call, "idempotency_key": "new-key"}))
                else:
                    record(workflow.execute(requester, call))
                    record(workflow.approve(approver, draft.draft_id))
                    assert workflow.write_count == 0
                    fresh = record(workflow.prepare(requester, "T1"))
                    assert workflow.review_draft(approver, fresh.draft_id).ticket_revision == 2
                    fresh_grant = record(workflow.approve(approver, fresh.draft_id))
                    fresh_call = {**call, "draft_id": fresh.draft_id, "approval_id": fresh_grant.approval_id}
                    record(workflow.execute(requester, fresh_call))
                    record(workflow.execute(requester, fresh_call))
            elif scenario == "conflict":
                record(workflow.execute(requester, call))
                second = record(workflow.prepare(requester, "T1"))
                second_grant = record(workflow.approve(approver, second.draft_id))
                record(workflow.execute(requester, {**call, "draft_id": second.draft_id,
                                                   "approval_id": second_grant.approval_id}))
            else:
                record(workflow.execute(requester, call))
                if scenario == "approved-replay":
                    record(workflow.execute(requester, call))
                    record(workflow.execute(requester, {**call, "idempotency_key": "key-2"}))

    summary = {"scenario": scenario, "outcomes": codes, "retrieval_calls": len(reads),
               "writes": workflow.write_count, "fixture": "synthetic"}
    if scenario in READ_RETRY_SCENARIOS:
        summary.update(read_attempts=draft.read_attempts, generation_calls=len(generations))
    return summary


READ_RETRY_SCENARIOS = ("read-retry-recovered", "read-retry-exhausted", "read-retry-terminal",
                        "read-retry-stale", "read-retry-generation")

SCENARIOS = ("approved-replay", "cross-tenant", "no-approval", "self-approval",
             "revoked-scope", "invalid-schema", "abstain", "provider-failure", "generation-failure",
             "connector-retry", "conflict", "durable-retry", "approval-expiry", "approval-revocation",
             "ticket-revision", "ticket-revision-replay") + READ_RETRY_SCENARIOS


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scenario", choices=SCENARIOS)
    parser.add_argument("--trace", action="store_true", help="Emit content-free support action JSONL to stderr")
    args = parser.parse_args()
    sink = (lambda event: print(json.dumps(event, sort_keys=True), file=sys.stderr)) if args.trace else None
    print(json.dumps(run_demo(args.scenario, trace_sink=sink), sort_keys=True))


if __name__ == "__main__":
    main()
