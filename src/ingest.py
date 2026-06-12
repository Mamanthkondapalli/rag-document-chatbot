import os
from pathlib import Path
from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFLoader, DirectoryLoader, TextLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import Chroma
from langchain_community.embeddings import HuggingFaceEmbeddings

load_dotenv()

CHROMA_PATH = os.getenv("CHROMA_PATH", "./chroma_db")
CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", 512))
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", 64))
EMBED_MODEL = os.getenv("EMBED_MODEL", "all-MiniLM-L6-v2")


def load_documents(docs_dir: str = "./docs") -> list:
    loaders = [
        DirectoryLoader(docs_dir, glob="**/*.pdf", loader_cls=PyPDFLoader, show_progress=True),
        DirectoryLoader(docs_dir, glob="**/*.txt", loader_cls=TextLoader, show_progress=True),
    ]
    docs = []
    for loader in loaders:
        try:
            docs.extend(loader.load())
        except Exception:
            pass
    return docs


def split_documents(docs: list) -> list:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    return splitter.split_documents(docs)


def build_vectorstore(chunks: list) -> Chroma:
    embeddings = HuggingFaceEmbeddings(model_name=EMBED_MODEL)
    db = Chroma.from_documents(chunks, embeddings, persist_directory=CHROMA_PATH)
    return db


def ingest(docs_dir: str = "./docs"):
    print(f"Loading documents from {docs_dir}...")
    docs = load_documents(docs_dir)
    print(f"  Loaded {len(docs)} document(s)")
    chunks = split_documents(docs)
    print(f"  Split into {len(chunks)} chunks")
    db = build_vectorstore(chunks)
    print(f"  Vectorstore persisted → {CHROMA_PATH}")
    return db


if __name__ == "__main__":
    ingest()
