from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from .retriever import build_chain, query, trace_rejected_request

chain = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    global chain
    chain = build_chain()
    try:
        yield
    finally:
        chain = None


app = FastAPI(title="RAG Document Chatbot", version="1.1.0", lifespan=lifespan)


class QuestionRequest(BaseModel):
    question: str


class Citation(BaseModel):
    id: str
    source: str
    quote: str


class AnswerResponse(BaseModel):
    answer: str
    sources: list[str]
    citations: list[Citation]
    abstained: bool


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/ask", response_model=AnswerResponse)
def ask(req: QuestionRequest):
    if not req.question.strip():
        trace_rejected_request(invalid_question=True)
        raise HTTPException(status_code=400, detail="Question cannot be empty")
    if chain is None:
        trace_rejected_request(invalid_question=False)
        raise HTTPException(status_code=503, detail="Retrieval service unavailable")
    try:
        result = query(chain, req.question)
    except Exception:
        # Provider/index failures are not an evidence-based abstention.
        raise HTTPException(status_code=503, detail="Retrieval service unavailable") from None
    return AnswerResponse(**result)
