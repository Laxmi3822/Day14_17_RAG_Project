import pytest

from evaluation import (
    precision_at_k,
    recall_at_k,
    reciprocal_rank,
    evaluate_queries
)


def test_precision_at_k():
    retrieved = ["A", "B", "C"]
    relevant = {"A", "C"}

    assert precision_at_k(retrieved, relevant, 3) == pytest.approx(2 / 3)


def test_recall_at_k():
    retrieved = ["A", "B", "C"]
    relevant = {"A", "C", "D"}

    assert recall_at_k(retrieved, relevant, 3) == pytest.approx(2 / 3)


def test_reciprocal_rank():
    retrieved = ["A", "B", "C"]
    relevant = {"B", "C"}

    assert reciprocal_rank(retrieved, relevant) == 0.5


def test_no_relevant_document():
    assert reciprocal_rank(["A", "B"], {"C"}) == 0.0


def test_invalid_k():
    with pytest.raises(ValueError):
        precision_at_k(["A"], {"A"}, 0)


def test_evaluate_queries():
    queries = [
        {
            "retrieved": ["A", "B", "C"],
            "relevant": ["A", "C"]
        }
    ]

    result = evaluate_queries(queries, k=3)

    assert result["Precision@K"] == pytest.approx(2 / 3)
    assert result["Recall@K"] == pytest.approx(1.0)
    assert result["MRR"] == pytest.approx(1.0)