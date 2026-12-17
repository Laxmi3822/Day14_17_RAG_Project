import json
from datetime import datetime
from pathlib import Path

from evaluation import evaluate_queries
from main import retrieve_documents


# ==========================================================
# 1. REAL RAG EVALUATION QUERIES
# ==========================================================

queries = [
    {
        "query": "What is Python?",
        "relevant": [0]
    },
    {
        "query": "What is machine learning?",
        "relevant": [1]
    },
    {
        "query": "What is PostgreSQL?",
        "relevant": [2]
    },
    {
        "query": "What is FastAPI?",
        "relevant": [3]
    }
]


# ==========================================================
# 2. RETRIEVE ACTUAL DOCUMENTS
# ==========================================================

evaluation_data = []

for item in queries:

    retrieved_results = retrieve_documents(
        item["query"],
        top_k=3
    )

    retrieved_ids = [
        result["document_id"]
        for result in retrieved_results
    ]

    evaluation_data.append({
        "query": item["query"],
        "retrieved": retrieved_ids,
        "relevant": item["relevant"]
    })


# ==========================================================
# 3. CALCULATE EVALUATION METRICS
# ==========================================================

results = evaluate_queries(
    evaluation_data,
    k=3
)


# ==========================================================
# 4. DISPLAY RESULTS
# ==========================================================

print("\nREAL RAG RETRIEVAL EVALUATION")
print("=" * 40)

for metric, score in results.items():
    print(f"{metric}: {score:.4f}")


# ==========================================================
# 5. SAVE JSON REPORT
# ==========================================================

report = {
    "evaluation_date": datetime.now().isoformat(),
    "evaluation_type": "Real RAG Retrieval",
    "total_queries": len(evaluation_data),
    "metrics": results,
    "query_results": evaluation_data
}

output_path = Path(__file__).resolve().parent / "rag_evaluation_report.json"

with open(output_path, "w", encoding="utf-8") as file:
    json.dump(report, file, indent=4)

print("\nEvaluation report saved successfully!")
print(output_path)