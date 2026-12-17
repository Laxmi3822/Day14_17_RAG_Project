def precision_at_k(retrieved, relevant, k):
    if k <= 0:
        raise ValueError("k must be greater than zero")

    top_k = retrieved[:k]

    relevant_count = sum(
        1 for document in top_k
        if document in relevant
    )

    return relevant_count / k


def recall_at_k(retrieved, relevant, k):
    if k <= 0:
        raise ValueError("k must be greater than zero")

    if not relevant:
        return 0.0

    top_k = retrieved[:k]

    relevant_count = sum(
        1 for document in top_k
        if document in relevant
    )

    return relevant_count / len(relevant)


def reciprocal_rank(retrieved, relevant):
    for rank, document in enumerate(retrieved, start=1):
        if document in relevant:
            return 1 / rank

    return 0.0


def evaluate_queries(queries, k=3):

    precision_scores = []
    recall_scores = []
    reciprocal_scores = []

    for query in queries:

        retrieved = query["retrieved"]
        relevant = set(query["relevant"])

        precision_scores.append(
            precision_at_k(retrieved, relevant, k)
        )

        recall_scores.append(
            recall_at_k(retrieved, relevant, k)
        )

        reciprocal_scores.append(
            reciprocal_rank(retrieved, relevant)
        )

    total = len(queries)

    if total == 0:
        raise ValueError("At least one query is required")

    return {
        "Precision@K": sum(precision_scores) / total,
        "Recall@K": sum(recall_scores) / total,
        "MRR": sum(reciprocal_scores) / total
    }