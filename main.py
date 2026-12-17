import os
import time
import logging
from pathlib import Path
from datetime import datetime

import numpy as np
import psycopg

from fastapi import FastAPI, HTTPException, Request
from pydantic import BaseModel, Field, field_validator
from sentence_transformers import SentenceTransformer


# ==========================================================
# 1. LOGGING CONFIGURATION
# ==========================================================

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s"
)

logger = logging.getLogger(__name__)


# ==========================================================
# 2. FASTAPI APPLICATION
# ==========================================================

app = FastAPI(
    title="AI-Powered Intelligent Document Search API",
    description=(
        "A RAG-based document search API using "
        "Sentence Transformers, FastAPI and PostgreSQL."
    ),
    version="3.0.0"
)


# ==========================================================
# 3. PERFORMANCE METRICS
# ==========================================================

request_metrics = {
    "total_requests": 0,
    "total_response_time": 0.0,
    "successful_requests": 0,
    "failed_requests": 0
}


@app.middleware("http")
async def monitor_requests(request: Request, call_next):

    start_time = time.perf_counter()

    try:
        response = await call_next(request)

        duration = time.perf_counter() - start_time

        request_metrics["total_requests"] += 1
        request_metrics["total_response_time"] += duration

        if response.status_code < 400:
            request_metrics["successful_requests"] += 1
        else:
            request_metrics["failed_requests"] += 1

        response.headers["X-Response-Time"] = f"{duration:.4f}"

        logger.info(
            "%s %s | Status: %s | Response time: %.4f seconds",
            request.method,
            request.url.path,
            response.status_code,
            duration
        )

        return response

    except Exception:
        duration = time.perf_counter() - start_time

        request_metrics["total_requests"] += 1
        request_metrics["total_response_time"] += duration
        request_metrics["failed_requests"] += 1

        logger.exception(
            "Request failed: %s %s",
            request.method,
            request.url.path
        )

        raise


# ==========================================================
# 4. POSTGRESQL DATABASE CONFIGURATION
# ==========================================================

DB_CONFIG = {
    "host": os.getenv("DB_HOST", "127.0.0.1"),
    "port": int(os.getenv("DB_PORT", "5432")),
    "dbname": os.getenv("DB_NAME", "ragdb"),
    "user": os.getenv("DB_USER", "raguser"),
    "password": os.getenv("DB_PASSWORD", "")
}


def get_connection():

    return psycopg.connect(**DB_CONFIG)


def initialize_database():

    logger.info("Initializing PostgreSQL database...")

    with get_connection() as conn:

        with conn.cursor() as cursor:

            cursor.execute("""
                CREATE TABLE IF NOT EXISTS query_history (
                    id SERIAL PRIMARY KEY,
                    question TEXT NOT NULL,
                    answer TEXT NOT NULL,
                    similarity FLOAT,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                );
            """)

    logger.info("Database initialized successfully")


# ==========================================================
# 5. LOAD SENTENCE TRANSFORMER MODEL
# ==========================================================

logger.info("Loading Sentence Transformer model...")

try:

    model = SentenceTransformer(
        "sentence-transformers/all-MiniLM-L6-v2"
    )

    logger.info("AI model loaded successfully")

except Exception:

    logger.exception("Failed to load AI model")
    raise


# ==========================================================
# 6. LOAD DOCUMENTS
# ==========================================================

BASE_DIR = Path(__file__).resolve().parent

DOCUMENT_PATH = BASE_DIR / "documents" / "notes.txt"

if not DOCUMENT_PATH.exists():

    raise FileNotFoundError(
        f"Document file not found: {DOCUMENT_PATH}"
    )


document_text = DOCUMENT_PATH.read_text(encoding="utf-8")

documents = [
    chunk.strip()
    for chunk in document_text.split("\n\n")
    if chunk.strip()
]

if not documents:

    raise ValueError("No documents found in notes.txt")


logger.info("Loaded %s document chunks", len(documents))


# ==========================================================
# 7. GENERATE DOCUMENT EMBEDDINGS
# ==========================================================

document_embeddings = model.encode(
    documents,
    convert_to_numpy=True,
    normalize_embeddings=True
)

logger.info("Document embeddings generated successfully")


# ==========================================================
# 7.1 TOP-K SEMANTIC DOCUMENT RETRIEVAL
# ==========================================================

def retrieve_documents(query: str, top_k: int = 3):

    if top_k <= 0:
        raise ValueError("top_k must be greater than zero")

    # Generate query embedding
    query_embedding = model.encode(
        [query],
        convert_to_numpy=True,
        normalize_embeddings=True
    )[0]

    # Calculate cosine similarity
    similarities = np.dot(
        document_embeddings,
        query_embedding
    )

    # Get top-K document indices
    ranked_indices = np.argsort(similarities)[::-1][:top_k]

    # Prepare ranked results
    results = []

    for index in ranked_indices:

        results.append({
            "document_id": int(index),
            "content": documents[index],
            "similarity": round(float(similarities[index]), 4)
        })

    return results


# ==========================================================
# 8. PYDANTIC REQUEST VALIDATION
# ==========================================================

class QuestionRequest(BaseModel):

    question: str = Field(
        min_length=3,
        max_length=500,
        description="Enter your question"
    )

    @field_validator("question")
    @classmethod
    def validate_question(cls, value):

        value = value.strip()

        if not value:
            raise ValueError("Question cannot be empty")

        return value


# ==========================================================
# 9. APPLICATION STARTUP
# ==========================================================

@app.on_event("startup")
def startup():

    logger.info("Starting Intelligent Document Search API")

    initialize_database()

    logger.info("Application startup completed")


# ==========================================================
# 10. ROOT ENDPOINT
# ==========================================================

@app.get("/")
def root():

    return {
        "message": "RAG API is running",
        "project": "AI-Powered Intelligent Document Search",
        "version": "3.0.0"
    }


# ==========================================================
# 11. HEALTH CHECK
# ==========================================================

@app.get("/health")
def health_check():

    return {
        "status": "healthy",
        "message": "API is running"
    }


# ==========================================================
# 12. READINESS CHECK
# ==========================================================

@app.get("/ready")
def readiness_check():

    try:

        with get_connection() as conn:

            with conn.cursor() as cursor:

                cursor.execute("SELECT 1")

        return {
            "status": "ready",
            "model_loaded": model is not None,
            "database_connected": True
        }

    except psycopg.Error:

        logger.exception("Readiness check failed")

        raise HTTPException(
            status_code=503,
            detail="Database is not available"
        )


# ==========================================================
# 13. DATABASE STATUS
# ==========================================================

@app.get("/db-status")
def database_status():

    try:

        with get_connection() as conn:

            with conn.cursor() as cursor:

                cursor.execute("SELECT version()")

                version = cursor.fetchone()[0]

        return {
            "status": "connected",
            "database": DB_CONFIG["dbname"],
            "user": DB_CONFIG["user"],
            "postgresql_version": version
        }

    except psycopg.Error:

        logger.exception("Database connection failed")

        raise HTTPException(
            status_code=503,
            detail="Database connection failed"
        )


# ==========================================================
# 14. VIEW DOCUMENTS
# ==========================================================

@app.get("/documents")
def get_documents():

    return {
        "total_documents": len(documents),
        "documents": documents
    }

# ==========================================================
# 14.1 TOP-K SEMANTIC SEARCH
# ==========================================================

@app.get("/search")
def search_documents(
    query: str,
    top_k: int = 3
):

    if not query.strip():
        raise HTTPException(
            status_code=400,
            detail="Query cannot be empty"
        )

    if top_k < 1 or top_k > len(documents):
        raise HTTPException(
            status_code=400,
            detail=f"top_k must be between 1 and {len(documents)}"
        )

    results = retrieve_documents(query, top_k)

    return {
        "query": query,
        "total_results": len(results),
        "results": results
    }

# ==========================================================
# 15. AI SEMANTIC SEARCH
# ==========================================================

@app.post("/ask")
def ask_question(request: QuestionRequest):

    try:

        question = request.question

        logger.info("Processing question: %s", question)

        # Generate question embedding

        question_embedding = model.encode(
            [question],
            convert_to_numpy=True,
            normalize_embeddings=True
        )[0]

        # Calculate cosine similarity

        similarities = np.dot(
            document_embeddings,
            question_embedding
        )

        # Find best matching document

        best_index = int(np.argmax(similarities))

        best_answer = documents[best_index]

        similarity_score = float(similarities[best_index])

        # Save query history

        with get_connection() as conn:

            with conn.cursor() as cursor:

                cursor.execute(
                    """
                    INSERT INTO query_history
                    (question, answer, similarity)
                    VALUES (%s, %s, %s)
                    RETURNING id, created_at
                    """,
                    (
                        question,
                        best_answer,
                        similarity_score
                    )
                )

                history_record = cursor.fetchone()

        history_id = history_record[0]
        created_at = history_record[1]

        logger.info(
            "Question processed successfully. History ID: %s",
            history_id
        )

        return {
            "history_id": history_id,
            "question": question,
            "answer": best_answer,
            "similarity": round(similarity_score, 4),
            "created_at": created_at
        }

    except psycopg.Error:

        logger.exception("Database error while processing question")

        raise HTTPException(
            status_code=503,
            detail="Database operation failed"
        )

    except Exception:

        logger.exception("Question processing failed")

        raise HTTPException(
            status_code=500,
            detail="Internal server error"
        )


# ==========================================================
# 16. QUERY HISTORY
# ==========================================================

@app.get("/history")
def get_history():

    try:

        with get_connection() as conn:

            with conn.cursor() as cursor:

                cursor.execute("""
                    SELECT
                        id,
                        question,
                        answer,
                        similarity,
                        created_at
                    FROM query_history
                    ORDER BY created_at DESC
                """)

                rows = cursor.fetchall()

        history = []

        for row in rows:

            history.append({
                "id": row[0],
                "question": row[1],
                "answer": row[2],
                "similarity": row[3],
                "created_at": row[4]
            })

        return {
            "total_records": len(history),
            "history": history
        }

    except psycopg.Error:

        logger.exception("Failed to retrieve query history")

        raise HTTPException(
            status_code=503,
            detail="Unable to retrieve query history"
        )


# ==========================================================
# 17. PERFORMANCE METRICS
# ==========================================================

@app.get("/metrics")
def get_metrics():

    total = request_metrics["total_requests"]

    average_time = (
        request_metrics["total_response_time"] / total
        if total > 0 else 0
    )

    return {
        "total_requests": total,
        "successful_requests": request_metrics[
            "successful_requests"
        ],
        "failed_requests": request_metrics[
            "failed_requests"
        ],
        "average_response_time_seconds": round(
            average_time, 4
        )
    }


# ==========================================================
# 18. APPLICATION INFORMATION
# ==========================================================

@app.get("/info")
def application_info():

    return {
        "project": "AI-Powered Intelligent Document Search",
        "version": app.version,
        "framework": "FastAPI",
        "database": "PostgreSQL",
        "ai_model": "all-MiniLM-L6-v2",
        "total_document_chunks": len(documents),
        "features": [
            "Semantic Search",
            "Sentence Embeddings",
            "PostgreSQL Query History",
            "Request Validation",
            "Health Monitoring",
            "Performance Metrics",
            "Structured Logging"
        ]
    }