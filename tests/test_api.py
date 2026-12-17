from fastapi.testclient import TestClient
from main import app

client = TestClient(app)


def test_root():
    response = client.get("/")
    assert response.status_code == 200


def test_health():
    response = client.get("/health")
    assert response.status_code == 200


def test_ready():
    response = client.get("/ready")
    assert response.status_code == 200


def test_db_status():
    response = client.get("/db-status")
    assert response.status_code == 200


def test_documents():
    response = client.get("/documents")
    assert response.status_code == 200


def test_ask():
    response = client.post(
        "/ask",
        json={"question": "What is Python programming?"}
    )
    assert response.status_code == 200
    assert "answer" in response.json()
    assert "similarity" in response.json()


def test_history():
    response = client.get("/history")
    assert response.status_code == 200

# ==========================================================
# DAY 20: TOP-K SEMANTIC SEARCH TESTS
# ==========================================================

def test_search():
    response = client.get(
        "/search",
        params={
            "query": "What is PostgreSQL?",
            "top_k": 3
        }
    )

    assert response.status_code == 200

    data = response.json()

    assert data["query"] == "What is PostgreSQL?"
    assert data["total_results"] == 3
    assert len(data["results"]) == 3

    assert "document_id" in data["results"][0]
    assert "content" in data["results"][0]
    assert "similarity" in data["results"][0]


def test_search_top_1():
    response = client.get(
        "/search",
        params={
            "query": "What is Python?",
            "top_k": 1
        }
    )

    assert response.status_code == 200
    assert response.json()["total_results"] == 1


def test_search_invalid_top_k():
    response = client.get(
        "/search",
        params={
            "query": "What is Python?",
            "top_k": 0
        }
    )

    assert response.status_code == 400


def test_search_empty_query():
    response = client.get(
        "/search",
        params={
            "query": "   ",
            "top_k": 3
        }
    )

    assert response.status_code == 400