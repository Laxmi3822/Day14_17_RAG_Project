from reliability import check_database


def test_missing_database_url(monkeypatch):

    monkeypatch.delenv(
        "DATABASE_URL",
        raising=False
    )

    result = check_database()

    assert result["status"] == "unavailable"


def test_invalid_database_url(monkeypatch):

    monkeypatch.setenv(
        "DATABASE_URL",
        "postgresql://invalid:invalid@localhost:9999/missing"
    )

    result = check_database()

    assert result["status"] == "unavailable"