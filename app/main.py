"""
FastAPI service wrapping the RAG pipeline.

Run locally:
  uvicorn app.main:app --reload --port 8000

Then visit http://localhost:8000/docs for interactive API documentation.
"""

import logging
from typing import List, Optional

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from app.rag_pipeline import RAGPipeline

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("main")

app = FastAPI(title="Customer Support RAG Service", version="1.0.0")

# Loaded once at startup, reused across all requests
pipeline: Optional[RAGPipeline] = None


@app.on_event("startup")
def load_pipeline():
    global pipeline
    logger.info("Initializing RAG pipeline...")
    pipeline = RAGPipeline()
    logger.info("RAG pipeline ready.")


# ---- Request/response schemas ----

class IngestRequest(BaseModel):
    questions: List[str]
    answers: List[str]
    metadatas: Optional[List[dict]] = None
    reset: bool = False


class IngestResponse(BaseModel):
    chunks_added: int


class QueryRequest(BaseModel):
    question: str
    k: int = 3


class QueryResponse(BaseModel):
    question: str
    answer: str
    sources: list
    retrieval_latency_ms: float
    generation_latency_ms: float


# ---- Endpoints ----

@app.get("/health")
def health():
    return {"status": "ok", "pipeline_loaded": pipeline is not None}


@app.post("/ingest", response_model=IngestResponse)
def ingest(req: IngestRequest):
    if pipeline is None:
        raise HTTPException(status_code=503, detail="Pipeline not initialized")
    if not req.questions or not req.answers:
        raise HTTPException(status_code=400, detail="questions and answers cannot be empty")
    if len(req.questions) != len(req.answers):
        raise HTTPException(status_code=400, detail="questions and answers must be the same length")

    try:
        count = pipeline.ingest_qa_pairs(req.questions, req.answers, req.metadatas, reset=req.reset)
    except Exception as e:
        logger.exception("Ingest failed")
        raise HTTPException(status_code=500, detail=str(e))

    return IngestResponse(chunks_added=count)


@app.post("/query", response_model=QueryResponse)
def query(req: QueryRequest):
    if pipeline is None:
        raise HTTPException(status_code=503, detail="Pipeline not initialized")
    if not req.question.strip():
        raise HTTPException(status_code=400, detail="question cannot be empty")

    try:
        result = pipeline.query_with_generation(req.question, k=req.k)
    except Exception as e:
        logger.exception("Query failed")
        raise HTTPException(status_code=500, detail=str(e))

    return QueryResponse(**result)