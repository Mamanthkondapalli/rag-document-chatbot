"""Release gate regression tests use the real local synthetic workflow."""
import json
import subprocess
import sys
import unittest
from unittest.mock import patch

from src.support_demo import run_demo
from src.support_release_gate import CONTRACTS, run_gate


class SupportReleaseGateTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.expected = run_gate()

    def assert_blocked(self, report, scenario, reason):
        self.assertEqual(report["decision"], "block")
        self.assertIsNone(report["verified_totals"])
        self.assertEqual(report["scenarios_passed"], 20)
        self.assertEqual(report["scenarios_blocked"], 1)
        row = next(row for row in report["scenarios"] if row["scenario"] == scenario)
        self.assertEqual(row["status"], "blocked")
        self.assertIn(reason, row["reasons"])
        self.assertIsNone(row["verified"])
        return row

    def test_full_rehearsal_is_deterministic_and_counts_write_evidence_separately(self):
        report = self.expected
        self.assertEqual(report, run_gate())
        self.assertEqual(report["decision"], "pass")
        self.assertTrue(report["coverage_complete"])
        self.assertEqual(report["contract_scenarios"], 21)
        self.assertEqual(report["scenarios_passed"], 21)
        self.assertEqual(report["scenarios_blocked"], 0)
        self.assertEqual(set(row["scenario"] for row in report["scenarios"]), set(CONTRACTS))
        totals = report["verified_totals"]
        self.assertEqual(totals["retrieval_calls"], 26)
        self.assertEqual(totals["committed_mock_attachments"], 9)
        self.assertEqual(totals["scenarios_with_committed_mock_attachments"], 9)
        self.assertEqual(totals["execute_attempts"], 35)
        self.assertEqual(totals["unknown_write_acknowledgement_attempts"], 3)
        self.assertEqual(totals["replay_attempts"], 7)
        self.assertEqual(totals["execute_attempts_by_outcome"]["attached"], 6)
        self.assertEqual(sum(totals["action_attempts"].values()), 92)
        rows = {row["scenario"]: row["verified"] for row in report["scenarios"]}
        self.assertEqual(rows["cross-tenant"]["retrieval_calls"], 0)
        self.assertEqual(rows["cross-tenant"]["committed_mock_attachments"], 0)
        self.assertEqual(rows["durable-retry"]["committed_mock_attachments"], 1)
        self.assertEqual(rows["durable-retry"]["execute_attempts_by_outcome"]["write_outcome_unknown"], 1)
        self.assertEqual(rows["durable-retry"]["execute_attempts_by_outcome"]["replayed"], 1)
        self.assertNotIn("attached", rows["durable-retry"]["execute_attempts_by_outcome"])
        self.assertEqual(rows["read-retry-exhausted"]["retry_fixture_generation_calls"], 0)
        self.assertEqual(rows["read-retry-generation"]["retry_fixture_generation_calls"], 1)

    def altered_runner(self, scenario, *, transform_summary=lambda row: row, transform_events=lambda rows: rows):
        def runner(case, *, trace_sink):
            events = []
            summary = run_demo(case, trace_sink=events.append)
            if case == scenario:
                events = transform_events(events)
                summary = transform_summary(summary)
            for event in events:
                trace_sink(event)
            return summary
        return runner

    def test_real_trace_loss_blocks_even_though_mock_receipt_was_committed(self):
        row = self.assert_blocked(run_gate(simulate_trace_loss="durable-retry"), "durable-retry",
                                  "trace_count_mismatch")
        self.assertEqual(row["expected_trace_rows"], 8)
        self.assertEqual(row["observed_trace_rows"], 7)

    def test_original_business_summary_must_match_independent_contract(self):
        for key, value, reason in (
            ("writes", 2, "writes_mismatch"),
            ("writes", True, "writes_mismatch"),
            ("retrieval_calls", False, "retrieval_calls_mismatch"),
            ("outcomes", ["private raw exception"], "summary_outcome_mismatch"),
            ("fixture", "private raw exception", "summary_identity_mismatch"),
            ("unexpected", "private raw exception", "summary_schema_mismatch"),
        ):
            with self.subTest(key=key, value=value):
                result = run_gate(runner=self.altered_runner("durable-retry",
                                  transform_summary=lambda row: {**row, key: value}))
                self.assert_blocked(result, "durable-retry", reason)
                self.assertNotIn("private raw exception", json.dumps(result))

    def test_valid_but_reordered_or_changed_events_block(self):
        case = "durable-retry"
        for transform in (
            lambda rows: rows[:3] + [rows[4], rows[3]] + rows[5:],
            lambda rows: rows[:4] + [{**rows[4], "outcome": "attached"}] + rows[5:],
        ):
            result = run_gate(runner=self.altered_runner(case, transform_events=transform))
            self.assert_blocked(result, case, "trace_sequence_mismatch")

    def test_bad_schema_private_payload_or_unavailable_timing_blocks(self):
        case = "read-retry-recovered"
        for update in (
            {"event": "private raw exception"},
            {"action": ["prepare"]},
            {"outcome": "private raw exception"},
            {"read_attempts": True},
            {"read_attempts": 4},
            {"elapsed_ms": float("nan")},
            {"elapsed_ms": float("inf")},
            {"elapsed_ms": -1},
            {"elapsed_ms": True},
            {"elapsed_ms": None},
            {"elapsed_ms": 2**100},
            {"payload": "private raw exception"},
        ):
            with self.subTest(update=update):
                result = run_gate(runner=self.altered_runner(case, transform_events=lambda rows:
                                  [{**rows[0], **update}, *rows[1:]]))
                self.assert_blocked(result, case, "trace_schema_or_timing_invalid")
                self.assertNotIn("private raw exception", json.dumps(result, allow_nan=False))

    def test_extra_events_do_not_create_unbounded_report_or_false_write_counts(self):
        case = "cross-tenant"
        result = run_gate(runner=self.altered_runner(case, transform_events=lambda rows: rows * 500))
        row = self.assert_blocked(result, case, "trace_count_mismatch")
        self.assertEqual(row["observed_trace_rows"], 500)

    def test_exception_never_prints_raw_payload_and_other_cases_still_run(self):
        def runner(scenario, *, trace_sink):
            if scenario == "no-approval":
                raise RuntimeError("private raw exception")
            return run_demo(scenario, trace_sink=trace_sink)
        report = run_gate(runner=runner)
        self.assert_blocked(report, "no-approval", "scenario_execution_failed")
        self.assertNotIn("private raw exception", json.dumps(report))

    def test_demo_catalog_drift_requires_explicit_contract_update(self):
        for altered in (("new-case", *CONTRACTS), tuple(CONTRACTS)[:-1], (*CONTRACTS, "cross-tenant")):
            with self.subTest(altered=altered), patch("src.support_release_gate.SCENARIOS", altered):
                report = run_gate()
                self.assertEqual(report["decision"], "block")
                self.assertFalse(report["coverage_complete"])
                self.assertEqual(report["scenarios_passed"], 21)
                self.assertIsNone(report["verified_totals"])

    def test_cli_normal_and_trace_loss_exit_codes_and_pure_json(self):
        command = [sys.executable, "-m", "src.support_release_gate"]
        normal = subprocess.run(command, capture_output=True, text=True)
        self.assertEqual(normal.returncode, 0, normal.stderr)
        self.assertEqual(normal.stderr, "")
        self.assertEqual(json.loads(normal.stdout), self.expected)
        loss = subprocess.run(command + ["--simulate-trace-loss", "durable-retry"],
                              capture_output=True, text=True)
        self.assertEqual(loss.returncode, 2, loss.stderr)
        self.assertEqual(loss.stderr, "")
        report = json.loads(loss.stdout)
        self.assertEqual(report["mode"], "trace_loss_rehearsal")
        self.assert_blocked(report, "durable-retry", "trace_count_mismatch")


if __name__ == "__main__":
    unittest.main()
