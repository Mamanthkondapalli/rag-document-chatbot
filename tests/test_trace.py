import contextlib
import io
import json
import re
import unittest
from dataclasses import dataclass
from unittest.mock import Mock, patch

from fastapi.testclient import TestClient

from src.api import app
from src.retriever import ABSTENTION, GroundedChain, query, query_for_release_gate
from src.trace_demo import main as demo_main


@dataclass
class Doc:
    page_content: str
    metadata: dict


QUESTION = "private-question@example.invalid"
TEXT = "private-document-text-394"
SOURCE = "/private/account/path-secret-185.pdf"
DOCUMENT_ID = "private-corpus-id-283"
ANSWER = "private-model-answer-018"
RAW_ERROR = "private-provider-secret-038"
DOCS = [Doc(" ", {"source": SOURCE, "document_id": DOCUMENT_ID}),
        Doc(TEXT, {"source": SOURCE, "document_id": DOCUMENT_ID})]
VALID = json.dumps({"answer": ANSWER, "citations": [{"id": "S1", "quote": TEXT},
                                                    {"id": "S1", "quote": TEXT}]})


class QueryTraceTests(unittest.TestCase):
    def assert_event(self, event, outcome, reason, counts, phases):
        self.assertEqual(set(event), {
            "event", "request_id", "outcome", "reason", "retrieved_chunks", "usable_chunks",
            "validated_citations", "retrieval_ms", "generation_ms", "validation_ms", "total_ms",
        })
        self.assertEqual(event["event"], "rag.query.v1")
        self.assertRegex(event["request_id"], r"^[a-f0-9]{32}$")
        self.assertEqual((event["outcome"], event["reason"]), (outcome, reason))
        self.assertEqual(tuple(event[k] for k in ("retrieved_chunks", "usable_chunks", "validated_citations")), counts)
        for name in ("retrieval_ms", "generation_ms", "validation_ms"):
            if name in phases:
                self.assertIsInstance(event[name], (float, int))
                self.assertGreaterEqual(event[name], 0)
                self.assertLessEqual(event[name], event["total_ms"] + 0.001)
            else:
                self.assertIsNone(event[name])
        self.assertGreaterEqual(event["total_ms"], 0)
        encoded = json.dumps(event)
        for private in (QUESTION, TEXT, SOURCE, DOCUMENT_ID, ANSWER, RAW_ERROR, "SYSTEM_PROMPT", "S1"):
            self.assertNotIn(private, encoded)

    def test_trace_is_opt_in_and_legacy_result_unchanged(self):
        chain = GroundedChain(Mock(return_value=DOCS), Mock(return_value=VALID))
        with patch.dict("os.environ", {"RAG_TRACE": "0"}), patch("src.retriever._stderr_trace") as sink:
            baseline = query(chain, QUESTION)
            self.assertEqual(query_for_release_gate(chain, QUESTION), {"ranked": [DOCUMENT_ID], "citations": [DOCUMENT_ID]})
            sink.assert_not_called()
        traces = []
        result = query(chain, QUESTION, trace_sink=traces.append)
        self.assertEqual(result, baseline)
        self.assertEqual(result["citations"], [{"id": "S1", "source": SOURCE, "quote": TEXT}])
        self.assert_event(traces[0], "answered", "validated_citations", (2, 1, 1),
                          ("retrieval_ms", "generation_ms", "validation_ms"))
        self.assertEqual(len(traces), 1)
        chain.retrieve.assert_called_with(QUESTION)
        self.assertEqual(chain.retrieve.call_count, 3)
        self.assertEqual(chain.generate.call_count, 3)

    def test_no_evidence_skips_generation_and_trace_captures_blank_chunks(self):
        events = []
        generate = Mock(side_effect=AssertionError("Must not call the model"))
        result = query(GroundedChain(lambda _: DOCS[:1], generate), QUESTION, trace_sink=events.append)
        self.assertEqual(result["answer"], ABSTENTION)
        generate.assert_not_called()
        self.assert_event(events[0], "abstained", "no_evidence", (1, 0, 0), ("retrieval_ms",))

    def test_model_abstention_malformed_and_invalid_citation_are_separate(self):
        cases = (
            ('{"answer":null,"citations":[]}', "model_abstained"),
            (RAW_ERROR, "malformed_response"),
            (VALID.replace(TEXT, RAW_ERROR, 1), "invalid_citation"),
            (json.dumps({"answer": ANSWER, "citations": [{"id": RAW_ERROR, "quote": TEXT}]}), "invalid_citation"),
            ('{"answer":"duplicate","answer":"ambiguous","citations":[]}', "malformed_response"),
        )
        events = []
        for raw, reason in cases:
            with self.subTest(reason=reason):
                result = query(GroundedChain(lambda _: DOCS, lambda _: raw), QUESTION, trace_sink=events.append)
                self.assertEqual(result, {"answer": ABSTENTION, "citations": [], "sources": [], "abstained": True})
                self.assert_event(events[-1], "abstained", reason, (2, 1, 0),
                                  ("retrieval_ms", "generation_ms", "validation_ms"))
        self.assertEqual(len({event["request_id"] for event in events}), len(cases))

    def test_retrieval_and_generation_errors_propagate_and_leave_distinct_events(self):
        events = []
        broken = Mock(side_effect=RuntimeError(RAW_ERROR))
        def partially_retrieve(_):
            yield DOCS[1]
            raise RuntimeError(RAW_ERROR)
        cases = (
            (GroundedChain(broken, Mock()), "retrieval_error", (0, 0, 0), ("retrieval_ms",)),
            (GroundedChain(partially_retrieve, Mock()), "retrieval_error", (1, 1, 0), ("retrieval_ms",)),
            (GroundedChain(lambda _: DOCS, broken), "generation_error", (2, 1, 0),
             ("retrieval_ms", "generation_ms")),
        )
        for chain, reason, counts, phases in cases:
            with self.assertRaisesRegex(RuntimeError, re.escape(RAW_ERROR)):
                query(chain, QUESTION, trace_sink=events.append)
            self.assert_event(events[-1], "error", reason, counts, phases)
        self.assertEqual(len(events), 3)

    def test_invalid_input_and_sink_failure_do_not_change_query_contract(self):
        events = []
        chain = GroundedChain(Mock(return_value=DOCS), Mock(return_value=VALID))
        with self.assertRaisesRegex(ValueError, "Question cannot be empty"):
            query(chain, " ", trace_sink=events.append)
        self.assert_event(events[0], "error", "invalid_request", (0, 0, 0), ())
        chain.retrieve.assert_not_called()
        broken_sink = Mock(side_effect=OSError(RAW_ERROR))
        self.assertFalse(query(chain, QUESTION, trace_sink=broken_sink)["abstained"])
        self.assertTrue(query(GroundedChain(lambda _: [], Mock()), QUESTION, trace_sink=broken_sink)["abstained"])
        with self.assertRaisesRegex(RuntimeError, re.escape(RAW_ERROR)):
            query(GroundedChain(Mock(side_effect=RuntimeError(RAW_ERROR)), Mock()), QUESTION, trace_sink=broken_sink)
        self.assertEqual(broken_sink.call_count, 3)

    def test_real_ask_endpoint_traces_sanitized_events_and_preserves_http_contract(self):
        stream = io.StringIO()
        def retrieve(q):
            if q == "break retrieval":
                raise RuntimeError(RAW_ERROR)
            return DOCS if q == QUESTION else []
        with patch.dict("os.environ", {"RAG_TRACE": "1"}), contextlib.redirect_stderr(stream), \
                patch("src.api.build_chain", return_value=GroundedChain(retrieve, lambda _: VALID)):
            with TestClient(app) as client:
                self.assertEqual(client.get("/health").status_code, 200)
                success = client.post("/ask", json={"question": QUESTION})
                self.assertEqual(success.status_code, 200)
                self.assertEqual(set(success.json()), {"answer", "sources", "citations", "abstained"})
                self.assertEqual(success.json()["answer"], ANSWER)
                self.assertTrue(client.post("/ask", json={"question": "unknown"}).json()["abstained"])
                unavailable = client.post("/ask", json={"question": "break retrieval"})
                self.assertEqual(unavailable.status_code, 503)
                self.assertEqual(unavailable.json(), {"detail": "Retrieval service unavailable"})
                self.assertEqual(client.post("/ask", json={"question": " "}).status_code, 400)
                self.assertEqual(client.post("/ask", json={}).status_code, 422)
                with patch("src.api.chain", None):
                    self.assertEqual(client.post("/ask", json={"question": QUESTION}).status_code, 503)
        events = [json.loads(line) for line in stream.getvalue().splitlines()]
        self.assertEqual(len(events), 5)
        self.assert_event(events[0], "answered", "validated_citations", (2, 1, 1),
                          ("retrieval_ms", "generation_ms", "validation_ms"))
        self.assert_event(events[1], "abstained", "no_evidence", (0, 0, 0), ("retrieval_ms",))
        self.assert_event(events[2], "error", "retrieval_error", (0, 0, 0), ("retrieval_ms",))
        self.assert_event(events[3], "error", "invalid_request", (0, 0, 0), ())
        self.assert_event(events[4], "error", "service_unavailable", (0, 0, 0), ())
        self.assertEqual(len({event["request_id"] for event in events}), 5)

    def test_api_sink_failure_still_returns_success_and_sanitized_503(self):
        def retrieve(q):
            if q != QUESTION:
                raise RuntimeError(RAW_ERROR)
            return DOCS
        with patch.dict("os.environ", {"RAG_TRACE": "1"}), \
                patch("src.retriever._stderr_trace", side_effect=OSError(RAW_ERROR)) as sink, \
                patch("src.api.build_chain", return_value=GroundedChain(retrieve, lambda _: VALID)):
            with TestClient(app) as client:
                self.assertEqual(client.post("/ask", json={"question": QUESTION}).status_code, 200)
                failure = client.post("/ask", json={"question": "break"})
                self.assertEqual(failure.status_code, 503)
                self.assertEqual(failure.json(), {"detail": "Retrieval service unavailable"})
        self.assertEqual(sink.call_count, 2)

    def test_demo_produces_seven_query_events_and_does_not_leak_fixture_values(self):
        stream = io.StringIO()
        with contextlib.redirect_stdout(stream):
            self.assertEqual(demo_main(), 0)
        events = [json.loads(line) for line in stream.getvalue().splitlines()]
        self.assertEqual([event["reason"] for event in events], [
            "validated_citations", "no_evidence", "model_abstained", "malformed_response",
            "invalid_citation", "retrieval_error", "generation_error",
        ])
        self.assertEqual(len({event["request_id"] for event in events}), 7)
        for value in ("Private", "CSV", "example.txt", "Fabricated quote"):
            self.assertNotIn(value, stream.getvalue())

    def test_evaluation_exports_remain_deterministic_and_untraced_when_env_enabled(self):
        with patch.dict("os.environ", {"RAG_TRACE": "1"}), patch("src.retriever._stderr_trace") as sink:
            result = query_for_release_gate(GroundedChain(lambda _: DOCS, lambda _: VALID), QUESTION)
            self.assertEqual(result, {"ranked": [DOCUMENT_ID], "citations": [DOCUMENT_ID]})
            sink.assert_not_called()


if __name__ == "__main__":
    unittest.main()
