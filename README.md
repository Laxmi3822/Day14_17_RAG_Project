# AI-Powered Intelligent Document Search API

A Retrieval-Augmented Generation (RAG)-based document search API built using Python, FastAPI, Sentence Transformers, NumPy, and PostgreSQL.

## Project Overview

This project provides intelligent document retrieval using natural-language queries and semantic similarity.

It generates text embeddings, ranks documents based on cosine similarity, and returns the most relevant results.

The application also stores user queries and responses in PostgreSQL and provides retrieval evaluation metrics to measure search quality.

## Technologies Used

- Python
- FastAPI
- Sentence Transformers
- PostgreSQL
- Psycopg
- NumPy
- Pytest
- Uvicorn

## Features

- Semantic document search
- Text embedding generation
- Top-K document retrieval
- Cosine similarity ranking
- PostgreSQL query history
- REST API endpoints
- Swagger API documentation
- Health and readiness checks
- Database connectivity monitoring
- Request logging
- Response-time metrics
- Retrieval evaluation
- Precision@K, Recall@K, and Mean Reciprocal Rank (MRR)
- JSON evaluation report generation
- Automated API and unit testing

## API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| GET | `/` | Root endpoint |
| GET | `/health` | Health check |
| GET | `/ready` | Readiness check |
| GET | `/db-status` | Database connectivity |
| GET | `/documents` | Retrieve documents |
| GET | `/search` | Top-K semantic document search |
| POST | `/ask` | Ask a question |
| GET | `/history` | Retrieve query history |
| GET | `/metrics` | API performance metrics |
| GET | `/info` | Application information |

## Example Semantic Search

**Request:**

```text
GET /search?query=What%20is%20PostgreSQL?&top_k=3
```

**Example response:**

```json
{
    "query": "What is PostgreSQL?",
    "total_results": 3,
    "results": [
        {
            "document_id": 2,
            "content": "Database Management...",
            "similarity": 0.8556
        }
    ]
}
```

## Retrieval Evaluation

The project evaluates actual semantic retrieval results using three metrics:

- **Precision@K:** Measures the proportion of retrieved documents that are relevant.
- **Recall@K:** Measures how many relevant documents are retrieved.
- **MRR:** Measures how highly the first relevant document is ranked.

Run the evaluation:

```powershell
python evaluate_rag.py
```

The evaluation report is automatically saved as:

```text
rag_evaluation_report.json
```

The current evaluation uses four manually labeled test queries.

## Installation and Execution

### 1. Clone the repository

```powershell
git clone https://github.com/Laxmi3822/Day14_17_RAG_Project.git
cd Day14_17_RAG_Project
```

### 2. Configure environment variables

Configure your PostgreSQL connection:

- DB_HOST
- DB_PORT
- DB_NAME
- DB_USER
- DB_PASSWORD

Never upload database passwords or `.env` files to GitHub.

### 3. Start the API

Use a Python environment containing the required dependencies:

```powershell
python -m uvicorn main:app --reload
```

### 4. Open Swagger documentation

```text
http://127.0.0.1:8000/docs
```

## Run Automated Tests

```powershell
python -m pytest -v
```

## Test Results

Latest test execution:

- Total test cases: 19
- Passed: 19
- Failed: 0

## Learning Outcomes

- Building REST APIs using FastAPI
- Implementing Retrieval-Augmented Generation concepts
- Generating semantic text embeddings
- Implementing Top-K document retrieval
- Calculating cosine similarity
- Connecting Python applications to PostgreSQL
- Managing query history
- Evaluating retrieval performance
- Generating JSON evaluation reports
- Writing automated tests using Pytest

## Author

AI & Data Science Student

GitHub: Laxmi3822