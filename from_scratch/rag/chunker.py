def chunk_text(text: str, chunk_size: int = 35, overlap: int = 8) -> list[str]:
    """Split text into overlapping word-based chunks."""
    words = text.split()
    step = max(1, chunk_size - overlap)
    chunks = []
    for i in range(0, len(words), step):
        chunk = " ".join(words[i : i + chunk_size])
        chunks.append(chunk)
        if i + chunk_size >= len(words):
            break
    return chunks
