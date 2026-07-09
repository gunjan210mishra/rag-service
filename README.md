# Customer Support RAG Service

A containerized Retrieval-Augmented Generation (RAG) service that answers customer support questions by retrieving relevant past interactions and generating a synthesized response using Claude (Anthropic API).

Built as an end-to-end example of taking an ML pipeline from a notebook-style script to a deployable, containerized microservice — covering embeddings, vector search, LLM generation, API design, and Docker packaging.

## Architecture

```
Client
  │  POST /query {"question": "..."}
  ▼
FastAPI (app/main.py)
  │  - validates request (Pydantic)
  │  - loads RAGPipeline once at startup (not per-request)
  ▼
RAGPipeline (app/rag_pipeline.py)
  │
  ├─ 1. Embed the question (HuggingFace sentence-transformers)
  ├─ 2. Similarity search against ChromaDB → top-k past Q&A pairs
  └─ 3. Retrieved context + question → Claude (Anthropic API) → synthesized answer
  ▼
Response: { answer, sources, retrieval_latency_ms, generation_latency_ms }
```

Retrieval typically runs in 10–30ms; generation (the LLM call) takes 2–3 seconds — a ~100x gap that reflects the real bottleneck in any RAG system.

## Dataset

[Bitext Customer Support LLM Chatbot Training Dataset](https://huggingface.co/datasets/bitext/Bitext-customer-support-llm-chatbot-training-dataset) — a public dataset of ~27,000 realistic customer support Q&A pairs across 27 intents (refunds, order tracking, account management, etc.). A 500-row sample is ingested by default.

## Key design decisions

- **Embed the question, retrieve the answer.** Each row's `instruction` (customer question) is embedded and indexed; the corresponding `response` is stored as the retrievable content. This mirrors how the system is actually queried — future user questions are compared against past questions, not past answers.
- **Retrieval and generation are separate, measured steps.** The API returns `retrieval_latency_ms` and `generation_latency_ms` independently. In testing, retrieval consistently runs in the 10–30ms range while generation (the LLM call) takes 2–3 seconds — a ~100x gap that reflects a real bottleneck in any RAG system, and is useful to know when reasoning about where to optimize.
- **Pipeline loaded once at startup**, not per-request (`@app.on_event("startup")`), avoiding the cost of reloading the embedding model on every API call.
- **Idempotent ingestion.** The `/ingest` endpoint supports a `reset` flag to clear the existing collection before loading new data, making local testing and re-ingestion repeatable rather than accumulating duplicate entries.
- **Containerized with a persisted volume.** The Chroma vector store is mounted as a Docker volume (`chroma_store/`) so ingested embeddings survive container restarts instead of being rebuilt from scratch every time.

## Project structure

```
rag-service/
├── app/
│   ├── main.py           # FastAPI app: /health, /ingest, /query endpoints
│   └── rag_pipeline.py   # RAGPipeline class: embedding, retrieval, generation
├── requirements.txt
├── Dockerfile
├── .dockerignore
├── .gitignore
└── README.md
```

## Running locally (no Docker)

```bash
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

Create a `.env` file in the project root:
ANTHROPIC_API_KEY=your-key-here

Start the API:
```bash
uvicorn app.main:app --reload --port 8000
```

Visit `http://localhost:8000/docs` for interactive API documentation (Swagger UI).

## Running with Docker

Build the image:
```bash
docker build -t rag-service .
```

Run the container (mounting a local volume so the vector store persists, and passing in your API key):
```bash
docker run -p 8000:8000 --env-file .env -v ${PWD}/chroma_store:/code/chroma_store rag-service
```

## API Usage

**Health check**
```bash
curl http://localhost:8000/health
```

**Ingest data**
```bash
curl -X POST http://localhost:8000/ingest \
  -H "Content-Type: application/json" \
  -d '{
    "questions": ["How do I get a refund?"],
    "answers": ["Contact support with your order number to start a refund request."],
    "metadatas": [{"category": "REFUND", "intent": "get_refund"}],
    "reset": true
  }'
```

**Query**
```bash
curl -X POST http://localhost:8000/query \
  -H "Content-Type: application/json" \
  -d '{"question": "how do I get a refund?", "k": 3}'
```

Example response:
```json
{
  "question": "how do I get a refund?",
  "answer": "To request a refund, please contact our support team with your order number and reason for the refund request...",
  "sources": [
    {"matched_question": "I want help to get refunds", "score": 0.38, "metadata": {"category": "REFUND", "intent": "get_refund"}}
  ],
  "retrieval_latency_ms": 15.2,
  "generation_latency_ms": 1955.6
}
```

## What I'd build next

- Swap the embedding-question / stored-answer retrieval for a hybrid approach that also indexes answer content, to compare recall quality
- Add authentication (API key header) before any public exposure
- Deploy to AWS ECS Fargate behind an ALB, with the vector store on EFS for persistence across container restarts
- Add request-level monitoring (latency percentiles, query volume) and basic drift detection on retrieval scores over time
- Swap ChromaDB for a managed vector database (e.g., Pinecone or Postgres + pgvector) for a production comparison of tradeoffs

## Tech stack

Python · FastAPI · LangChain · ChromaDB · sentence-transformers (HuggingFace) · Anthropic API (Claude) · Docker