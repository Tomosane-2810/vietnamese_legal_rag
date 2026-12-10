import re
import numpy as np


def tokenize(text: str) -> list[str]:
    """Lowercase text and extract alphanumeric tokens."""
    return re.findall(r"\w+", text.lower())


def build_vocab(chunks: list[str]) -> dict[str, int]:
    """Build a token-to-index vocabulary from document chunks."""
    vocab: dict[str, int] = {}
    for chunk in chunks:
        for token in tokenize(chunk):
            if token not in vocab:
                vocab[token] = len(vocab)
    return vocab


def embed(text: str, vocab: dict[str, int]) -> np.ndarray:
    """Convert text into an L2-normalized Bag-of-Words vector."""
    vec = np.zeros(len(vocab), dtype=np.float32)
    for token in tokenize(text):
        if token in vocab:
            vec[vocab[token]] += 1.0
    norm = np.linalg.norm(vec)
    return vec / norm if norm > 0 else vec
