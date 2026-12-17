from evaluation import evaluate_queries

queries = [

    {
        "query": "What is Python?",
        "retrieved": ["doc1", "doc2", "doc3"],
        "relevant": ["doc1", "doc3"]
    },

    {
        "query": "What is machine learning?",
        "retrieved": ["doc4", "doc5", "doc6"],
        "relevant": ["doc5"]
    },

    {
        "query": "What is deep learning?",
        "retrieved": ["doc8", "doc7", "doc9"],
        "relevant": ["doc7", "doc9"]
    }

]

results = evaluate_queries(queries, k=3)

print("\nRAG RETRIEVAL EVALUATION")
print("-" * 35)

for metric, score in results.items():
    print(f"{metric}: {score:.4f}")