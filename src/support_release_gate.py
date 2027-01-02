"""Rehearse the local support workflow and block release on contract regressions.

This is an offline synthetic gate, not a collector for production traces.
"""

import argparse
from collections import Counter
from dataclasses import dataclass
import json
import math

from .support_demo import SCENARIOS, run_demo


@dataclass(frozen=True)
class Contract:
    retrieval_calls: int
    writes: int
    trace: tuple[tuple[str, str, int | None], ...]
    generation_calls: int | None = None

    def summary(self, scenario):
        outcomes = [outcome for action, outcome, _ in self.trace
                    if action != "review_draft"
                    and not (scenario == "read-retry-stale" and action == "advance_ticket")]
        result = dict(scenario=scenario, fixture="synthetic", outcomes=outcomes,
                      retrieval_calls=self.retrieval_calls, writes=self.writes)
        if self.generation_calls is not None:
            result.update(read_attempts=self.retrieval_calls, generation_calls=self.generation_calls)
        return result


# Independent, explicit contract. Do not regenerate this from a candidate run.
P = ("prepare", "draft_ready", None)
R = ("review_draft", "reviewed", None)
A = ("approve", "approved", None)
E = ("execute", "attached", None)
REPLAY = ("execute", "replayed", None)
ALREADY = ("execute", "already_attached", None)
UNAVAILABLE = ("execute", "connector_unavailable", None)
UNKNOWN = ("execute", "write_outcome_unknown", None)
DENIED = ("execute", "not_authorized", None)
REVISION = ("advance_ticket", "ticket_revision_updated", None)
REQUIRED = ("execute", "approval_required", None)
REVOKE = ("revoke", "approval_revoked", None)
CONTRACTS = {
    "approved-replay": Contract(1, 1, (P, R, A, E, REPLAY, ALREADY)),
    "cross-tenant": Contract(0, 0, (("prepare", "not_authorized", None),)),
    "no-approval": Contract(1, 0, (P, REQUIRED)),
    "self-approval": Contract(1, 0, (P, ("approve", "not_authorized", None), REQUIRED)),
    "revoked-scope": Contract(1, 0, (P, R, A, DENIED)),
    "invalid-schema": Contract(1, 0, (P, R, A, ("execute", "invalid_tool_call", None))),
    "abstain": Contract(1, 0, (("prepare", "grounding_abstained", None),)),
    "provider-failure": Contract(1, 0, (("prepare", "query_unavailable", None),)),
    "generation-failure": Contract(1, 0, (("prepare", "query_unavailable", None),)),
    "connector-retry": Contract(1, 1, (P, R, A, UNAVAILABLE, E, REPLAY)),
    "conflict": Contract(2, 1, (P, R, A, E, P, A, ("execute", "idempotency_conflict", None))),
    "durable-retry": Contract(1, 1, (P, R, A, UNAVAILABLE, UNKNOWN, DENIED, REPLAY, ALREADY)),
    "approval-expiry": Contract(1, 1, (P, R, A, UNAVAILABLE, ("execute", "approval_expired", None),
                                        A, E, REPLAY)),
    "approval-revocation": Contract(1, 1, (P, R, A, REVOKE, ("execute", "approval_revoked", None),
                                            A, UNKNOWN, REVOKE, DENIED, REPLAY, ALREADY)),
    "ticket-revision": Contract(2, 1, (P, R, A, UNAVAILABLE, REVISION,
                                       ("execute", "ticket_revision_changed", None),
                                       ("approve", "ticket_revision_changed", None),
                                       P, R, A, E, REPLAY)),
    "ticket-revision-replay": Contract(1, 1, (P, R, A, UNKNOWN, REVISION, DENIED, REPLAY, ALREADY)),
    "read-retry-recovered": Contract(2, 1, (("prepare", "draft_ready", 2), R, A, E), 1),
    "read-retry-exhausted": Contract(3, 0, (("prepare", "read_retry_exhausted", 3),), 0),
    "read-retry-terminal": Contract(1, 0, (("prepare", "query_unavailable", 1),), 0),
    "read-retry-stale": Contract(1, 0, (REVISION, ("prepare", "ticket_revision_changed", 1)), 0),
    "read-retry-generation": Contract(2, 0, (("prepare", "query_unavailable", 2),), 1),
}
TRACE_FIELDS = {"event", "action", "outcome", "read_attempts", "elapsed_ms"}
KNOWN_ACTION_OUTCOMES = {(action, outcome) for contract in CONTRACTS.values()
                         for action, outcome, _ in contract.trace}


def _valid_trace(event):
    if type(event) is not dict or set(event) != TRACE_FIELDS:
        return False
    if type(event["event"]) is not str or event["event"] != "support.action.v1":
        return False
    action, outcome = event["action"], event["outcome"]
    if type(action) is not str or type(outcome) is not str:
        return False
    if (action, outcome) not in KNOWN_ACTION_OUTCOMES:
        return False
    attempts = event["read_attempts"]
    if attempts is not None and (action != "prepare" or type(attempts) is not int
                                 or not 0 <= attempts <= 3):
        return False
    elapsed = event["elapsed_ms"]
    # Null is allowed by the diagnostic emitter for unavailable timing, but this
    # release rehearsal requires a working monotonic clock for all actions.
    return (type(elapsed) in (float, int) and 0 <= elapsed <= 2**63
            and math.isfinite(elapsed))


def _check_summary(summary, expected):
    if type(summary) is not dict or set(summary) != set(expected):
        return ["summary_schema_mismatch"]
    reasons = []
    if type(summary["outcomes"]) is not list or any(type(code) is not str for code in summary["outcomes"]):
        reasons.append("summary_schema_mismatch")
    elif summary["outcomes"] != expected["outcomes"]:
        reasons.append("summary_outcome_mismatch")
    for key in ("scenario", "fixture"):
        if type(summary[key]) is not str or summary[key] != expected[key]:
            reasons.append("summary_identity_mismatch")
            break
    for key in ("retrieval_calls", "writes", "read_attempts", "generation_calls"):
        if key in expected:
            if type(summary[key]) is not int or summary[key] != expected[key]:
                reasons.append(f"{key}_mismatch")
    return reasons


def _observation(summary, events, observed_count, contract, scenario):
    reasons = _check_summary(summary, contract.summary(scenario))
    if observed_count != len(contract.trace):
        reasons.append("trace_count_mismatch")
    valid = all(_valid_trace(event) for event in events)
    if not valid:
        reasons.append("trace_schema_or_timing_invalid")
    elif tuple((event["action"], event["outcome"], event["read_attempts"])
               for event in events) != contract.trace:
        reasons.append("trace_sequence_mismatch")

    # Only emit metrics for a fully verified row. Never publish candidate-provided
    # strings, unbounded payloads or partial/incorrect evidence as a valid result.
    row = dict(scenario=scenario, status="blocked" if reasons else "pass",
               reasons=sorted(set(reasons)), expected_trace_rows=len(contract.trace),
               observed_trace_rows=observed_count)
    if reasons:
        row["verified"] = None
        return row
    execute = Counter(event["outcome"] for event in events if event["action"] == "execute")
    row["verified"] = dict(
        retrieval_calls=summary["retrieval_calls"],
        committed_mock_attachments=summary["writes"],
        action_attempts=dict(sorted(Counter(event["action"] for event in events).items())),
        execute_attempts_by_outcome=dict(sorted(execute.items())),
    )
    if contract.generation_calls is not None:
        row["verified"]["retry_fixture_generation_calls"] = summary["generation_calls"]
    return row


def run_gate(*, runner=run_demo, simulate_trace_loss=None):
    """Run every fixed contract; injected loss demonstrates a fail-closed release decision."""
    if simulate_trace_loss is not None and simulate_trace_loss not in CONTRACTS:
        raise ValueError("unknown trace-loss scenario")
    coverage_ok = (len(SCENARIOS) == len(set(SCENARIOS))
                   and set(SCENARIOS) == set(CONTRACTS))
    rows = []
    for scenario, contract in CONTRACTS.items():
        events = []
        observed_count = 0
        dropped = False

        def sink(event):
            nonlocal observed_count, dropped
            # Retain at most one extra event, sufficient to fail a noisy trace.
            # The deliberate trace-loss variant drops the first event only.
            if simulate_trace_loss == scenario and not dropped:
                dropped = True
                return
            observed_count += 1
            if len(events) <= len(contract.trace):
                events.append(event.copy() if type(event) is dict else event)

        try:
            summary = runner(scenario, trace_sink=sink)
            row = _observation(summary, events, observed_count, contract, scenario)
        except Exception:
            # No connector exception, private fixture data or traceback on stdout.
            row = dict(scenario=scenario, status="blocked", reasons=["scenario_execution_failed"],
                       expected_trace_rows=len(contract.trace), observed_trace_rows=observed_count,
                       verified=None)
        rows.append(row)

    verified = [row["verified"] for row in rows if row["status"] == "pass"]
    passed = len(verified)
    decision = "pass" if coverage_ok and passed == len(CONTRACTS) else "block"
    totals = None
    if decision == "pass":
        actions = Counter()
        executes = Counter()
        for result in verified:
            actions.update(result["action_attempts"])
            executes.update(result["execute_attempts_by_outcome"])
        totals = dict(
            retrieval_calls=sum(result["retrieval_calls"] for result in verified),
            committed_mock_attachments=sum(result["committed_mock_attachments"] for result in verified),
            scenarios_with_committed_mock_attachments=sum(
                result["committed_mock_attachments"] > 0 for result in verified),
            action_attempts=dict(sorted(actions.items())),
            execute_attempts=sum(executes.values()),
            execute_attempts_by_outcome=dict(sorted(executes.items())),
            unknown_write_acknowledgement_attempts=executes["write_outcome_unknown"],
            replay_attempts=executes["replayed"],
        )
    return dict(schema="support.release_gate.v1", fixture="synthetic",
                mode="trace_loss_rehearsal" if simulate_trace_loss is not None else "normal",
                decision=decision, coverage_complete=coverage_ok,
                contract_scenarios=len(CONTRACTS), scenarios_passed=passed,
                scenarios_blocked=len(CONTRACTS) - passed, verified_totals=totals, scenarios=rows)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--simulate-trace-loss", choices=tuple(CONTRACTS),
                        help="deliberately drop one trace event; blocks release (exit 2)")
    args = parser.parse_args(argv)
    report = run_gate(simulate_trace_loss=args.simulate_trace_loss)
    print(json.dumps(report, indent=2, sort_keys=True, allow_nan=False))
    return 0 if report["decision"] == "pass" else 2


if __name__ == "__main__":
    raise SystemExit(main())
