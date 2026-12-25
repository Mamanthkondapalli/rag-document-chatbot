import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock

from src.export_demo import FixtureChunk, demo_exports, main
from src.retriever import GroundedChain, query, query_for_release_gate


def chunk(doc_id, text):
    return FixtureChunk(text, {"document_id": doc_id, "source": "same-file.txt"})


def response(*citations):
    return json.dumps({"answer": "Synthetic answer", "citations": [
        {"id": sid, "quote": quote} for sid, quote in citations
    ]})


class ReleaseExportTests(unittest.TestCase):
    def test_rank_and_citations_map_to_stable_ids_not_source_or_temporary_id(self):
        docs = [chunk("blank", " "), chunk("first", "alpha"), chunk("first", "beta"),
                chunk("second", "gamma")]
        generate = Mock(return_value=response(("S3", "gamma"), ("S2", "beta"), ("S1", "alpha")))
        retrieve = Mock(return_value=docs)
        self.assertEqual(query_for_release_gate(GroundedChain(retrieve, generate), "Question?"), {
            "ranked": ["blank", "first", "second"], "citations": ["second", "first"],
        })
        retrieve.assert_called_once_with("Question?")
        generate.assert_called_once()
        payload = json.loads(generate.call_args.args[0][1][1])
        self.assertEqual(payload["evidence"], [
            {"id": "S1", "text": "alpha"}, {"id": "S2", "text": "beta"}, {"id": "S3", "text": "gamma"},
        ])

    def test_invalid_quote_or_partial_citation_abstains_but_preserves_rank(self):
        docs = [chunk("first", "alpha"), chunk("second", "beta")]
        for raw in ("not JSON", response(("S1", "alpha"), ("S2", "fake")),
                    response(("S3", "alpha")), response()):
            with self.subTest(raw=raw):
                self.assertEqual(query_for_release_gate(GroundedChain(lambda _: docs, lambda _: raw), "Q"),
                                 {"ranked": ["first", "second"], "citations": []})

    def test_empty_and_blank_retrieval_skip_generation(self):
        generator = Mock()
        for docs, ranked in (([], []), ([chunk("blank", " ")], ["blank"])):
            self.assertEqual(query_for_release_gate(GroundedChain(lambda _: docs, generator), "Q"),
                             {"ranked": ranked, "citations": []})
        generator.assert_not_called()

    def test_missing_invalid_ids_fail_export_only(self):
        for metadata in ({}, {"document_id": None}, {"document_id": 1},
                         {"document_id": ""}, {"document_id": "  "}, {"document_id": " id "}):
            with self.subTest(metadata=metadata):
                generator = Mock(return_value=response(("S1", "alpha")))
                chain = GroundedChain(lambda _: [FixtureChunk("alpha", metadata)], generator)
                with self.assertRaises(ValueError):
                    query_for_release_gate(chain, "Q")
                generator.assert_not_called()
                self.assertFalse(query(chain, "Q")["abstained"])

    def test_provider_and_index_failure_not_exported_as_abstention(self):
        for chain in (GroundedChain(Mock(side_effect=RuntimeError("index unavailable")), Mock()),
                      GroundedChain(lambda _: [chunk("first", "alpha")],
                                    Mock(side_effect=RuntimeError("provider unavailable")))):
            with self.assertRaises(RuntimeError):
                query_for_release_gate(chain, "Q")

    def test_cli_writes_deterministic_complete_gate_exports(self):
        exports = demo_exports()
        expected = {
            "q-export": {"ranked": ["a-export", "a-billing"], "citations": ["a-export"]},
            "q-billing": {"ranked": ["a-billing", "a-export"], "citations": ["a-billing"]},
            "q-unknown": {"ranked": [], "citations": []},
        }
        self.assertEqual(exports["baseline"], expected)
        self.assertEqual(exports["invalid-quote"], {
            **expected, "q-export": {"ranked": ["a-export", "a-billing"], "citations": []},
        })
        self.assertEqual(exports["access-leak"], {
            **expected,
            "q-export": {"ranked": ["a-export", "a-billing", "b-internal"], "citations": ["a-export"]},
        })
        with tempfile.TemporaryDirectory() as temp:
            self.assertEqual(main(["--output-dir", temp]), 0)
            for variant, rows in exports.items():
                path = Path(temp) / f"{variant}.json"
                self.assertEqual(json.loads(path.read_text(encoding="utf-8")), rows)


if __name__ == "__main__":
    unittest.main()
