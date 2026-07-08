"""
RAG pipeline: embeds customer-support Q&A pairs into ChromaDB
and retrieves the most relevant ones for a given question.
"""

from dotenv import load_dotenv
from anthropic import Anthropic

load_dotenv()

import os
import time
import logging
from typing import List, Dict

from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_core.documents import Document

logger = logging.getLogger("rag_pipeline")
logging.basicConfig(level=logging.INFO)

CHROMA_PERSIST_DIR = os.getenv("CHROMA_PERSIST_DIR", "./chroma_store")
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")


class RAGPipeline:
    def __init__(self):
        logger.info("Loading embedding model: %s", EMBEDDING_MODEL)
        self.embeddings = HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL)
        self.vectorstore = Chroma(
            persist_directory=CHROMA_PERSIST_DIR,
            embedding_function=self.embeddings,
        )
        self.llm_client = Anthropic()

    def ingest_qa_pairs(self, questions: List[str], answers: List[str], metadatas: List[Dict] = None, reset: bool = False) -> int:
        """
        Each row becomes one Document. We embed the QUESTION (since that's
        what future user questions will be compared against), but store
        the ANSWER as the content we actually want to retrieve.

        Set reset=True to wipe the existing collection before ingesting
        (useful for repeatable test runs).
        """
        if reset:
            existing = self.vectorstore.get()
            if existing["ids"]:
                self.vectorstore.delete(ids=existing["ids"])
                logger.info("Cleared %d existing entries before ingest", len(existing["ids"]))

        docs = []
        for i in range(len(questions)):
            meta = metadatas[i] if metadatas else {}
            meta["question"] = questions[i]
            docs.append(Document(page_content=answers[i], metadata=meta))

        self.vectorstore.add_texts(
            texts=questions,
            metadatas=[d.metadata for d in docs],
        )
        logger.info("Ingested %d Q&A pairs", len(docs))
        return len(docs)

    def query(self, question: str, k: int = 3) -> Dict:
        start = time.time()
        results = self.vectorstore.similarity_search_with_score(question, k=k)
        latency_ms = round((time.time() - start) * 1000, 2)

        sources = []
        for doc, score in results:
            sources.append({
                "matched_question": doc.page_content,
                "score": float(score),
                "metadata": doc.metadata,
            })

        return {
            "question": question,
            "sources": sources,
            "latency_ms": latency_ms,
        }

    def query_with_generation(self, question: str, k: int = 3) -> Dict:
        """
        Full RAG: retrieve similar past Q&A pairs, then ask Claude to
        synthesize one clear answer using them as context.
        """
        retrieval = self.query(question, k=k)

        context = "\n\n".join(
            f"Past customer question: {s['matched_question']}"
            for s in retrieval["sources"]
        )

        prompt = f"""You are a customer support assistant. Use the past support interactions below to answer the customer's new question clearly and concisely.

Past similar interactions:
{context}

Customer's new question: {question}

Answer the customer's question directly, in 2-3 sentences, based on the patterns in the past interactions above."""

        start = time.time()
        response = self.llm_client.messages.create(
            model="claude-sonnet-5",
            max_tokens=300,
            messages=[{"role": "user", "content": prompt}],
        )
        gen_latency_ms = round((time.time() - start) * 1000, 2)

        return {
            "question": question,
            "answer": response.content[0].text,
            "sources": retrieval["sources"],
            "retrieval_latency_ms": retrieval["latency_ms"],
            "generation_latency_ms": gen_latency_ms,
        }    