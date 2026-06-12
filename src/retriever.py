import os
from dotenv import load_dotenv
from langchain_community.vectorstores import Chroma
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain.chains import RetrievalQA
from langchain_openai import ChatOpenAI
from langchain.prompts import PromptTemplate

load_dotenv()

CHROMA_PATH = os.getenv("CHROMA_PATH", "./chroma_db")
EMBED_MODEL = os.getenv("EMBED_MODEL", "all-MiniLM-L6-v2")
OPENAI_MODEL = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
TOP_K = int(os.getenv("TOP_K", 5))

PROMPT_TEMPLATE = """You are a helpful assistant that answers questions strictly based on the provided context.
If the context doesn't contain enough information to answer, say so clearly.

Context:
{context}

Question: {question}

Answer:"""


def load_vectorstore() -> Chroma:
    embeddings = HuggingFaceEmbeddings(model_name=EMBED_MODEL)
    return Chroma(persist_directory=CHROMA_PATH, embedding_function=embeddings)


def build_chain() -> RetrievalQA:
    db = load_vectorstore()
    retriever = db.as_retriever(search_type="mmr", search_kwargs={"k": TOP_K, "fetch_k": TOP_K * 3})
    llm = ChatOpenAI(model=OPENAI_MODEL, temperature=0)
    prompt = PromptTemplate(input_variables=["context", "question"], template=PROMPT_TEMPLATE)
    return RetrievalQA.from_chain_type(
        llm=llm,
        chain_type="stuff",
        retriever=retriever,
        return_source_documents=True,
        chain_type_kwargs={"prompt": prompt},
    )


def query(chain: RetrievalQA, question: str) -> dict:
    result = chain.invoke({"query": question})
    sources = list({doc.metadata.get("source", "unknown") for doc in result["source_documents"]})
    return {"answer": result["result"], "sources": sources}


if __name__ == "__main__":
    chain = build_chain()
    while True:
        q = input("\nQuestion (q to quit): ").strip()
        if q.lower() == "q":
            break
        r = query(chain, q)
        print(f"\nAnswer: {r['answer']}")
        print(f"Sources: {', '.join(r['sources'])}")
