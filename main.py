from pathlib import Path

from rag.embedder import build_vocab, embed
from rag.generator import build_prompt, mock_llm
from rag.legal_chunker import LegalChunk, chunk_legal_document
from rag.loader import load_jsonl_corpus
from rag.retriever import retrieve


def main() -> None:
    """Run the end-to-end legal RAG pipeline over `data/legal_corpus.jsonl`."""
    corpus_path = Path(__file__).parent / "data" / "legal_corpus.jsonl"
    records = load_jsonl_corpus(corpus_path)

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
    query = "Lương thử việc tối thiểu bằng bao nhiêu phần trăm lương chính thức?"
    top_chunks = retrieve(query, chunk_texts, vector_store, vocab, top_k=2)
    prompt = build_prompt(query, top_chunks)
    answer = mock_llm(prompt, top_chunks)

    print(f"=== ĐÃ INDEX {len(legal_chunks)} CHUNK TỪ {len(records)} VĂN BẢN LUẬT ===")
    for idx, text in enumerate(chunk_texts):
        first_line = text.splitlines()[0]
        print(f"  [{idx}] {first_line}")
    print("\n=== PROMPT GỬI CHO LLM ===")
    print(prompt)
    print("\n=== KẾT QUẢ ===")
    print(answer)


if __name__ == "__main__":
    main()

