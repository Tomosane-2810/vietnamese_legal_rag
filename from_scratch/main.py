import sys
from pathlib import Path

# Support both `python from_scratch/main.py` and `python -m from_scratch.main`
if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from rag.embedder import build_vocab, embed
    from rag.generator import build_prompt, mock_llm
    from rag.legal_chunker import LegalChunk, chunk_legal_document
    from rag.loader import load_jsonl_corpus
    from rag.retriever import retrieve
else:
    from .rag.embedder import build_vocab, embed
    from .rag.generator import build_prompt, mock_llm
    from .rag.legal_chunker import LegalChunk, chunk_legal_document
    from .rag.loader import load_jsonl_corpus
    from .rag.retriever import retrieve


def main() -> None:
    """Run the P0 from-scratch BoW RAG pipeline over the first 3 documents in `data/doanh_nghiep_corpus.jsonl`."""
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    repo_root = Path(__file__).resolve().parent.parent
    corpus_path = repo_root / "data" / "doanh_nghiep_corpus.jsonl"
    records = load_jsonl_corpus(corpus_path)[:3]

    # 1. Indexing phase: split each document's `content` into structured LegalChunks
    legal_chunks: list[LegalChunk] = []
    for doc in records:
        legal_chunks.extend(
            chunk_legal_document(
                text=doc["content"],
                doc_id=doc["id"],
                document_number=doc.get("document_number", ""),
                title=doc.get("title", ""),
                max_words_per_chunk=100,
            )
        )

    chunk_texts = [c.text_with_context for c in legal_chunks]
    vocab = build_vocab(chunk_texts)
    vector_store = [embed(text, vocab) for text in chunk_texts]

    # 2. Query phase
    query = "Thủ tục tuyên bố doanh nghiệp phá sản được quy định như thế nào?"
    top_chunks = retrieve(query, chunk_texts, vector_store, vocab, top_k=2)
    prompt = build_prompt(query, top_chunks)
    answer = mock_llm(prompt, top_chunks)

    print(f"=== [P0 FROM SCRATCH] ĐÃ INDEX {len(legal_chunks)} CHUNK TỪ {len(records)} VĂN BẢN LUẬT ===")
    for idx, text in enumerate(chunk_texts[:10]):
        first_line = text.splitlines()[0]
        print(f"  [{idx}] {first_line}")
    if len(chunk_texts) > 10:
        print(f"  ... ({len(chunk_texts) - 10} chunk khác)")
    print("\n=== PROMPT GỬI CHO LLM ===")
    print(prompt[:1000] + ("..." if len(prompt) > 1000 else ""))
    print("\n=== KẾT QUẢ ===")
    print(answer)


if __name__ == "__main__":
    main()
