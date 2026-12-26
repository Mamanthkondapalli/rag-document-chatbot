"""Offline integration: actual PDF/TXT ingestion, Chroma and release export."""
import importlib.util
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from src import ingest
from src.retriever import GroundedChain, query_for_release_gate

HAS_INDEX_DEPS = all(importlib.util.find_spec(name) for name in (
    "langchain", "langchain_community", "chromadb", "pypdf",
))


class StableIdentityTests(unittest.TestCase):
    def test_ids_are_deterministic_distinct_and_not_raw_paths(self):
        first = ingest.document_id("alpha/manual.txt")
        self.assertEqual(first, ingest.document_id("alpha/manual.txt"))
        self.assertRegex(first, r"^doc_[0-9a-f]{64}$")
        self.assertNotEqual(first, ingest.document_id("beta/manual.txt"))
        self.assertNotIn("manual.txt", first)

    def test_invalid_logical_paths_rejected(self):
        for path in ("", ".", "../outside.txt", "/tmp/manual.txt", "a//b.txt",
                     "a/./b.txt", "a/../b.txt", "C:/manual.txt", "a\\b.txt"):
            with self.subTest(path=path), self.assertRaises(ValueError):
                ingest.document_id(path)


class LocalEmbeddings:
    """Deterministic synthetic vectors; no model download or provider call."""

    def __init__(self):
        self.embedded = []

    def embed_documents(self, texts):
        self.embedded.extend(texts)
        return [self.embed_query(text) for text in texts]

    def embed_query(self, text):
        words = text.lower()
        return [1.0, float("export" in words), float("billing" in words),
                float("secret" in words)]


@unittest.skipUnless(HAS_INDEX_DEPS, "Install offline ingestion dependencies")
class IngestionTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name) / "docs"
        self.root.mkdir()
        self.index = Path(self.temp.name) / "chroma"
        self.embeddings = LocalEmbeddings()
        patcher = patch.dict(os.environ, {"ANONYMIZED_TELEMETRY": "False"})
        patcher.start()
        self.addCleanup(patcher.stop)

    def write(self, source, text):
        path = self.root / source
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
        return path

    def run_ingest(self, root=None):
        return ingest.ingest(
            str(self.root if root is None else root),
            embeddings=self.embeddings,
            persist_directory=self.index,
        )

    def index_rows(self, db):
        rows = db.get(include=["metadatas", "documents"])
        return {cid: (metadata, text) for cid, metadata, text in
                zip(rows["ids"], rows["metadatas"], rows["documents"])}

    def test_same_input_reingest_stable_ids_does_not_reembed_or_duplicate(self):
        self.write("a/manual.txt", "Export CSV reports. " * 60)
        self.write("b/manual.txt", "Billing renews monthly.")
        first = self.index_rows(self.run_ingest())
        self.assertGreater(len(first), 2)
        self.assertEqual({metadata["source"] for metadata, _ in first.values()},
                         {"a/manual.txt", "b/manual.txt"})
        self.assertEqual(len({metadata["document_id"] for metadata, _ in first.values()}), 2)
        self.assertEqual(len({metadata["document_id"] for metadata, _ in first.values()
                              if metadata["source"] == "a/manual.txt"}), 1)
        self.assertEqual(first, self.index_rows(self.run_ingest()))
        self.assertEqual(len(self.embeddings.embedded), len(first))
        self.assertTrue(all(cid == metadata["chunk_id"] for cid, (metadata, _) in first.items()))

        # A different machine/root with the same relative source paths yields
        # exactly the same IDs without exposing machine-specific paths.
        other = self.root.with_name("relocated")
        for name in ("a/manual.txt", "b/manual.txt"):
            path = other / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes((self.root / name).read_bytes())
        self.assertEqual(first, self.index_rows(self.run_ingest(other)))
        self.assertEqual(len(self.embeddings.embedded), len(first))

    def test_edit_source_prunes_stale_chunks_but_retains_absent_source(self):
        self.write("a/manual.txt", "Old export CSV. " * 100)
        absent = self.write("b/manual.txt", "Billing renews monthly.")
        first = self.index_rows(self.run_ingest())
        old_a = {cid for cid, (metadata, _) in first.items()
                 if metadata["source"] == "a/manual.txt"}
        old_b = {cid for cid, (metadata, _) in first.items()
                 if metadata["source"] == "b/manual.txt"}
        absent.unlink()
        self.write("a/manual.txt", "Export XLSX now.")
        current = self.index_rows(self.run_ingest())
        new_a = set(current) - old_b
        self.assertEqual(len(new_a), 1)
        self.assertFalse(old_a & new_a)
        self.assertTrue(old_b <= set(current))
        self.assertEqual(current[next(iter(new_a))][0]["document_id"],
                         first[next(iter(old_a))][0]["document_id"])
        self.assertEqual(current[next(iter(new_a))][1], "Export XLSX now.")
        self.assertEqual(len(self.embeddings.embedded), len(first) + 1)

    def test_load_failure_or_blank_document_leaves_persisted_index_unchanged(self):
        self.write("a.txt", "Export CSV.")
        db = self.run_ingest()
        first = self.index_rows(db)
        self.write("a.txt", "New text that should not replace the indexed source.")
        broken = self.root / "z.txt"
        broken.write_bytes(b"\xff\xfe\xf0")
        with self.assertRaises(Exception):
            self.run_ingest()
        self.assertEqual(first, self.index_rows(db))
        broken.write_text("  \n", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "No extractable text"):
            self.run_ingest()
        self.assertEqual(first, self.index_rows(db))
        self.assertEqual(len(self.embeddings.embedded), len(first))

    def test_partial_upsert_failure_does_not_delete_previous_chunks(self):
        self.write("a.txt", "Original export text.")
        db = self.run_ingest()
        first = self.index_rows(db)
        self.write("a.txt", "Changed export text.")
        with patch("langchain_community.vectorstores.Chroma.add_documents",
                   side_effect=RuntimeError("simulated upsert failure")), \
                patch("langchain_community.vectorstores.Chroma.delete") as delete:
            with self.assertRaisesRegex(RuntimeError, "upsert failure"):
                self.run_ingest()
            delete.assert_not_called()
        self.assertEqual(first, self.index_rows(db))

    def test_old_random_id_collection_refused_before_writes_or_deletes(self):
        from langchain_community.vectorstores import Chroma

        db = Chroma(persist_directory=str(self.index), embedding_function=self.embeddings)
        db.add_texts(["legacy text"], metadatas=[{"source": "a.txt"}], ids=["old-id"])
        original = self.index_rows(db)
        self.write("a.txt", "new text")
        with self.assertRaisesRegex(ValueError, "fresh CHROMA_PATH"):
            self.run_ingest()
        self.assertEqual(original, self.index_rows(db))
        self.assertEqual(len(self.embeddings.embedded), 1)

    def test_pdf_pages_share_document_identity_not_chunk_identity(self):
        from pypdf import PdfWriter
        from pypdf.generic import (
            DecodedStreamObject, DictionaryObject, NameObject,
        )

        writer = PdfWriter()
        for content in ("First PDF export page", "Second PDF billing page"):
            page = writer.add_blank_page(width=612, height=792)
            font = DictionaryObject({
                NameObject("/Type"): NameObject("/Font"),
                NameObject("/Subtype"): NameObject("/Type1"),
                NameObject("/BaseFont"): NameObject("/Helvetica"),
            })
            page[NameObject("/Resources")] = DictionaryObject({
                NameObject("/Font"): DictionaryObject({NameObject("/F1"): font})
            })
            stream = DecodedStreamObject()
            stream.set_data(f"BT /F1 12 Tf 72 720 Td ({content}) Tj ET".encode("ascii"))
            page[NameObject("/Contents")] = writer._add_object(stream)
        writer.write(self.root / "manual.pdf")

        rows = self.index_rows(self.run_ingest())
        self.assertEqual(len(rows), 2)
        self.assertEqual({metadata["source"] for metadata, _ in rows.values()}, {"manual.pdf"})
        self.assertEqual({metadata["page"] for metadata, _ in rows.values()}, {0, 1})
        self.assertEqual(len({metadata["document_id"] for metadata, _ in rows.values()}), 1)
        self.assertEqual(len({metadata["chunk_id"] for metadata, _ in rows.values()}), 2)

    def test_actual_mmr_retrieval_exports_ingestion_document_id(self):
        self.write("tenant/export.txt", "Export CSV reports.")
        self.write("tenant/billing.txt", "Billing renews monthly.")
        db = self.run_ingest()
        retriever = db.as_retriever(search_type="mmr", search_kwargs={"k": 1, "fetch_k": 2})

        def fake_generate(messages):
            evidence = json.loads(messages[1][1])["evidence"]
            self.assertEqual(len(evidence), 1)
            self.assertIn("Export CSV", evidence[0]["text"])
            return json.dumps({
                "answer": "Reports can be exported.",
                "citations": [{"id": evidence[0]["id"], "quote": "Export CSV"}],
            })

        doc_id = ingest.document_id("tenant/export.txt")
        result = query_for_release_gate(
            GroundedChain(retriever.invoke, fake_generate), "Export CSV?"
        )
        self.assertEqual(result, {"ranked": [doc_id], "citations": [doc_id]})
        self.assertNotIn("export.txt", json.dumps(result))


if __name__ == "__main__":
    unittest.main()
