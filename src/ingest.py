"""Local ingestion with stable evaluation IDs and source-scoped reindexing."""
import hashlib
import json
import os
from collections import defaultdict
from pathlib import Path, PurePosixPath

from dotenv import load_dotenv

load_dotenv()

CHROMA_PATH = os.getenv("CHROMA_PATH", "./chroma_db")
CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", 512))
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", 64))
EMBED_MODEL = os.getenv("EMBED_MODEL", "all-MiniLM-L6-v2")
INGEST_SCHEMA = "rag-chatbot-v1"


def _stable_id(prefix: str, *parts) -> str:
    payload = json.dumps(parts, ensure_ascii=False, separators=(",", ":"))
    return f"{prefix}_{hashlib.sha256(payload.encode('utf-8')).hexdigest()}"


def document_id(relative_path: str) -> str:
    """Stable source-level identity within one logical corpus.

    Pass the root-relative POSIX path used in loaded document metadata.
    Renames change the ID; changing document text does not.
    """
    if not isinstance(relative_path, str) or not relative_path:
        raise ValueError("Document source must be a root-relative POSIX path")
    path = PurePosixPath(relative_path)
    if (
        path.is_absolute()
        or path.as_posix() != relative_path
        or not path.parts
        or ".." in path.parts
        or "\\" in relative_path
        or ":" in path.parts[0]
    ):
        raise ValueError("Document source must be a root-relative POSIX path")
    return _stable_id("doc", relative_path)


def load_documents(docs_dir: str = "./docs") -> list:
    from langchain_community.document_loaders import PyPDFLoader, TextLoader

    root = Path(docs_dir).resolve(strict=True)
    if not root.is_dir():
        raise ValueError("Document root must be a directory")

    docs = []
    for path in sorted(root.rglob("*")):
        relative = path.relative_to(root)
        if (
            any((root / ancestor).is_symlink() for ancestor in (relative, *relative.parents))
            or not path.is_file()
            or path.suffix not in (".pdf", ".txt")
            or any(part.startswith(".") for part in relative.parts)
        ):
            continue
        source = relative.as_posix()
        # Refuse an unexpectedly escaped path before loading it.
        if not path.resolve(strict=True).is_relative_to(root):
            raise ValueError("Document path resolves outside the corpus root")
        loader = PyPDFLoader(str(path)) if path.suffix == ".pdf" else TextLoader(str(path), encoding="utf-8")
        loaded = loader.load()  # Never treat a failed source as an empty successful load.
        nonempty = [doc for doc in loaded if doc.page_content.strip()]
        if not nonempty:
            raise ValueError(f"No extractable text in source: {source}")
        for doc in nonempty:
            # Keep stable logical source paths rather than machine-specific paths.
            metadata = {"source": source, "document_id": document_id(source)}
            if "page" in doc.metadata:
                metadata["page"] = doc.metadata["page"]
            doc.metadata = metadata
            docs.append(doc)
    if not docs:
        raise ValueError("No nonempty PDF/TXT documents found")
    return docs


def split_documents(docs: list) -> list:
    from langchain.text_splitter import RecursiveCharacterTextSplitter

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    chunks = splitter.split_documents(docs)
    positions = defaultdict(int)
    for chunk in chunks:
        doc_id = chunk.metadata["document_id"]
        page = chunk.metadata.get("page")
        key = (doc_id, page)
        position = positions[key]
        positions[key] += 1
        chunk.metadata.update({
            "chunk_id": _stable_id("chunk", doc_id, page, position, chunk.page_content),
            "chunk_index": position,
            "ingest_schema": INGEST_SCHEMA,
        })
    if not chunks:
        raise ValueError("No chunks produced from loaded documents")
    return chunks


def build_vectorstore(chunks: list, *, embeddings=None, persist_directory=None):
    """Upsert changed chunks, then remove old managed chunks of reloaded sources.

    The caller supplies a complete set of chunks for each reloaded source.
    A collection belongs to one logical corpus. Absent sources are retained.
    """
    from langchain_community.vectorstores import Chroma

    if not chunks:
        raise ValueError("Cannot index an empty chunk set")
    incoming = {}
    for chunk in chunks:
        metadata = chunk.metadata
        cid = metadata.get("chunk_id")
        if (
            not isinstance(metadata.get("source"), str)
            or metadata.get("document_id") != document_id(metadata["source"])
            or metadata.get("ingest_schema") != INGEST_SCHEMA
            or not isinstance(cid, str)
            or type(metadata.get("chunk_index")) is not int
            or metadata["chunk_index"] < 0
            or cid != _stable_id(
                "chunk", metadata["document_id"], metadata.get("page"),
                metadata["chunk_index"], chunk.page_content,
            )
            or cid in incoming
        ):
            raise ValueError("Chunks must have unique managed ingestion IDs")
        incoming[cid] = chunk
    doc_ids = {chunk.metadata["document_id"] for chunk in chunks}

    if embeddings is None:
        from langchain_community.embeddings import HuggingFaceEmbeddings

        embeddings = HuggingFaceEmbeddings(model_name=EMBED_MODEL)
    db = Chroma(
        persist_directory=CHROMA_PATH if persist_directory is None else str(persist_directory),
        embedding_function=embeddings,
    )
    # Read metadata before any chunk write. Never delete records from an
    # older/random-ID index or mix those rows with the managed schema.
    existing = db.get(include=["metadatas"])
    existing_metadata = {}
    for cid, metadata in zip(existing["ids"], existing["metadatas"]):
        if (
            not isinstance(metadata, dict)
            or metadata.get("ingest_schema") != INGEST_SCHEMA
            or metadata.get("chunk_id") != cid
            or not isinstance(metadata.get("source"), str)
            or metadata.get("document_id") != document_id(metadata["source"])
        ):
            raise ValueError("Unmanaged/legacy records detected; use a fresh CHROMA_PATH")
        existing_metadata[cid] = metadata

    changed_ids = [
        cid for cid, chunk in incoming.items()
        if existing_metadata.get(cid) != chunk.metadata
    ]
    if changed_ids:
        db.add_documents([incoming[cid] for cid in changed_ids], ids=changed_ids)

    # Prune only successfully reloaded sources, and only after the upsert.
    stale_ids = [
        cid for cid, metadata in existing_metadata.items()
        if metadata["document_id"] in doc_ids and cid not in incoming
    ]
    if stale_ids:
        db.delete(ids=stale_ids)
    return db


def ingest(docs_dir: str = "./docs", *, embeddings=None, persist_directory=None):
    print(f"Loading documents from {docs_dir}...")
    docs = load_documents(docs_dir)
    print(f"  Loaded {len(docs)} nonempty document page(s)")
    chunks = split_documents(docs)
    print(f"  Split into {len(chunks)} chunks")
    db = build_vectorstore(chunks, embeddings=embeddings, persist_directory=persist_directory)
    print(f"  Vectorstore persisted → {CHROMA_PATH if persist_directory is None else persist_directory}")
    return db


if __name__ == "__main__":
    ingest()
