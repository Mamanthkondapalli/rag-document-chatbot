# RAG Document Chatbot

Retrieval-Augmented Generation (RAG) pipeline that lets you chat with your own PDF/text documents. Uses local sentence-transformer embeddings (no API cost for retrieval) and GPT-4o-mini for generation.

## Architecture

```
Documents (PDF/TXT)
      ↓
  PyPDF + LangChain loaders
      ↓
  RecursiveCharacterTextSplitter (512 tokens, 64 overlap)
      ↓
  HuggingFace all-MiniLM-L6-v2 embeddings
      ↓
  ChromaDB vector store (local, persistent)
      ↓
  MMR retrieval (top-5, diversity-optimized)
      ↓
  GPT-4o-mini generation (context-grounded)
      ↓
  FastAPI REST endpoint / CLI
```

## Setup

```bash
pip install -r requirements.txt
cp .env.example .env          # add your OPENAI_API_KEY
mkdir docs && cp your_files.pdf docs/
```

## Usage

**Ingest documents:**
```bash
python src/ingest.py
```

**CLI chat:**
```bash
python src/retriever.py
```

**REST API:**
```bash
uvicorn src.api:app --reload
# POST /ask  {"question": "What does the document say about X?"}
```

## Stack
LangChain · ChromaDB · HuggingFace Sentence Transformers · OpenAI GPT-4o-mini · FastAPI
