import numpy as np

from rag.embedder import embed


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    """Compute cosine similarity for two L2-normalized vectors."""
    return float(np.dot(a, b))


def retrieve(
    query: str,
    chunks: list[str],
    vectors: list[np.ndarray],
    vocab: dict[str, int],
    top_k: int = 2,
) -> list[tuple[float, str]]:
    """Embed query and return top-k most similar chunks with scores."""
    query_vec = embed(query, vocab)
    scored = [
        (cosine_similarity(query_vec, vec), chunk)
        for chunk, vec in zip(chunks, vectors)
    ]
    scored.sort(key=lambda item: item[0], reverse=True)
    return scored[:top_k]
