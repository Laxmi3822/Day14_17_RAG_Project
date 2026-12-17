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