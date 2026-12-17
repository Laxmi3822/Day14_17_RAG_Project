# AI-Powered Intelligent Document Search API

A Retrieval-Augmented Generation (RAG)-based document search API built using Python, FastAPI, Sentence Transformers, and PostgreSQL.

## Project Overview

This project allows users to search documents using natural-language questions. It generates semantic embeddings, identifies relevant document content, and returns the most relevant answer.

It also stores user queries and responses in PostgreSQL.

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
- Similarity-based document retrieval
- PostgreSQL query history
- REST API endpoints
- Swagger API documentation
- Health and readiness checks
- Database connectivity monitoring
- Request logging
- Response-time metrics
- Automated API testing

## API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| GET | `/` | Root endpoint |
| GET | `/health` | Health check |
| GET | `/ready` | Readiness check |
| GET | `/db-status` | Database connectivity |
| GET | `/documents` | Retrieve documents |
| POST | `/ask` | Ask a question |
| GET | `/history` | Retrieve query history |
| GET | `/metrics` | API performance metrics |
| GET | `/info` | Application information |

## Installation and Execution

### 1. Clone the repository

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
cd Day14_17_RAG_Project
```

### 2. Configure environment variables

Set your PostgreSQL configuration:

- DB_HOST
- DB_PORT
- DB_NAME
- DB_USER
- DB_PASSWORD

Never upload database passwords or `.env` files to GitHub.

### 3. Start the API

Use the Python environment containing the required project dependencies:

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

- Total test cases: 7
- Passed: 7
- Failed: 0

## Learning Outcomes

- Building REST APIs using FastAPI
- Implementing semantic search
- Generating text embeddings
- Connecting Python applications to PostgreSQL
- Managing query history
- Implementing API monitoring
- Writing automated tests using Pytest

## Author

AI & Data Science Student

GitHub: Laxmi3822