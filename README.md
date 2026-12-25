# RAG Document Chatbot

Retrieval-Augmented Generation (RAG) pipeline that lets you chat with your own PDF/text documents. Uses local sentence-transformer embeddings (no API cost for retrieval) and GPT-4o-mini for generation.

## Architecture

```
Documents (PDF/TXT)
      ↓
  PyPDF + LangChain loaders
      ↓
  RecursiveCharacterTextSplitter (512 characters, 64 overlap)
      ↓
  HuggingFace all-MiniLM-L6-v2 embeddings
      ↓
  ChromaDB vector store (local, persistent)
      ↓
  MMR retrieval (top-5, diversity-optimized)
      ↓
  GPT-4o-mini generation (evidence IDs + verbatim quotes)
      ↓
  Citation validation / abstention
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

## Evidence-first response contract

The retrieval adapter assigns temporary IDs (`S1`, `S2`, …) to nonempty
retrieved passages. Generation receives the question and passage text as
data, then returns an answer and exact quotes keyed by those IDs. The server
validates every quote against its cited retrieved passage. It fails closed
on missing, malformed, unknown or mismatched evidence and avoids a generation
call entirely when no passages are returned.

The existing `answer` and `sources` response fields are preserved; sources now
list only validated citations. The API also returns `citations` and `abstained`.
Example (synthetic fixture):

```json
{
  "answer": "CSV is supported.",
  "sources": ["exports.txt"],
  "citations": [
    {"id": "S1", "source": "exports.txt", "quote": "CSV files"}
  ],
  "abstained": false
}
```

A missing/invalid citation returns a consistent abstention with empty sources
and citations. Retrieval/provider failures return HTTP 503, not an abstention.

Run the offline contract tests (no API key, index or embedding model needed):

```bash
pip install fastapi==0.111.1 pydantic==2.8.2 httpx==0.27.2 python-dotenv==1.0.1
python -m unittest discover -s tests -v
```

The suite tests successful evidence matching, nonexistent IDs, fabricated
quotes, empty retrieval, malformed output and HTTP endpoint behavior. It uses
synthetic documents and fake adapters, not actual GPT calls. Exact quotation
matching proves the citation exists in retrieved text, **not** that its meaning
entails the entire answer. This project does not claim production-grade prompt
injection defense or tenant authorization; deploy only after adding appropriate
authentication, isolation and semantic evaluation.

## Export real query results to the RAG Release Gate (offline)

The evaluation adapter `query_for_release_gate(chain, question)` runs the same
retrieval, generation and citation validation as `query()`. It emits only
stable document IDs in the gate's `ranked` and `citations` schema, not passage
text, file paths, prompts, answers or temporary S IDs. Evaluation chunks must
provide a nonblank `metadata["document_id"]` matching the labeled fixture;
ordinary API/CLI queries do not require this metadata. Repeated chunks from
one document collapse to its first ranking position; all retrieved IDs are
included, even blank or uncited chunks. Missing IDs and provider errors fail
the export rather than counting as abstentions. There is no latency metric
because the demo uses fake adapters.

Reproduce the integration without an API key, embedding model or index:

```bash
pip install python-dotenv==1.0.1
python -m src.export_demo --output-dir /tmp/chatbot-exports
git clone https://github.com/Mamanthkondapalli/rag-release-gate.git
git -C rag-release-gate checkout 84d4955a078141ea7ea64cc300218edc5daf2f55
python rag-release-gate/release_gate.py --k 2 --fixture examples/release-fixture.json \
  --baseline /tmp/chatbot-exports/baseline.json --candidate /tmp/chatbot-exports/baseline.json
python rag-release-gate/release_gate.py --k 2 --fixture examples/release-fixture.json \
  --baseline /tmp/chatbot-exports/baseline.json --candidate /tmp/chatbot-exports/invalid-quote.json
python rag-release-gate/release_gate.py --k 2 --fixture examples/release-fixture.json \
  --baseline /tmp/chatbot-exports/baseline.json --candidate /tmp/chatbot-exports/access-leak.json
```

The first comparison passes. The second intentionally exits 1: invalid quote
validation causes a previously answerable question to abstain, reducing
citation coverage. The third intentionally exits 1: an uncited unauthorized
document below top-2 leaves quality metrics unchanged but violates the
fixture's access policy. These are synthetic support questions and scripted
retrieval/generation, **not** a live model evaluation or real authorization.
To use the adapter with a real index, provision stable document IDs at
ingestion and create independently labeled evaluation fixtures; the current
ingestion pipeline does not assign these IDs automatically.

## Stack
LangChain · ChromaDB · HuggingFace Sentence Transformers · OpenAI GPT-4o-mini · FastAPI
