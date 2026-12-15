import argparse
import sys
import time
from pathlib import Path

from rich.console import Console
from rich.table import Table

from legal_rag.config import load_settings
from legal_rag.embedding import BGEEmbedder
from legal_rag.ingestion import LegalChunk, chunk_legal_document, load_jsonl_corpus
from legal_rag.retrieval import QdrantVectorStore


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Index Vietnamese legal corpus into Qdrant using BGE-M3 embeddings."
    )
    parser.add_argument(
        "--config",
        default=None,
        help="Đường dẫn tới file config YAML (mặc định: CONFIG_PATH hoặc config.yaml)",
    )
    parser.add_argument(
        "--corpus",
        default=None,
        help="Ghi đè đường dẫn file JSONL corpus",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Giới hạn số văn bản đầu tiên để test nhanh",
    )
    parser.add_argument(
        "--recreate",
        action="store_true",
        help="Xóa và tạo lại collection Qdrant trước khi index",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=None,
        help="Ghi đè batch_size khi encode embedding",
    )
    return parser.parse_args()


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    args = parse_args()
    console = Console()
    settings = load_settings(args.config)

    corpus_path = Path(args.corpus) if args.corpus else settings.data.corpus_path
    batch_size = args.batch_size if args.batch_size is not None else settings.embedding.batch_size
    if batch_size <= 0:
        raise ValueError(f"--batch-size phải > 0 (nhận được {batch_size})")

    t0 = time.perf_counter()
    console.print(f"[bold cyan]1. Đang đọc corpus từ:[/bold cyan] {corpus_path}")
    docs = load_jsonl_corpus(corpus_path, limit=args.limit)
    if not docs:
        console.print("[red]Không có văn bản nào để index.[/red]")
        return

    console.print(f"[bold cyan]2. Đang chunk {len(docs)} văn bản theo cấu trúc Điều/Khoản...[/bold cyan]")
    all_chunks: list[LegalChunk] = []
    for doc in docs:
        all_chunks.extend(
            chunk_legal_document(
                doc,
                max_words_per_chunk=settings.chunking.max_words_per_chunk,
                fallback_chunk_size=settings.chunking.fallback_chunk_size,
                fallback_chunk_overlap=settings.chunking.fallback_chunk_overlap,
            )
        )

    console.print(
        f"   Đã tạo [bold]{len(all_chunks)}[/bold] chunk từ {len(docs)} văn bản "
        f"(trung bình {len(all_chunks) / len(docs):.1f} chunk/văn bản)."
    )

    console.print(
        f"[bold cyan]3. Đang tải model embedding:[/bold cyan] {settings.embedding.model_name} "
        f"(device={settings.embedding.device})"
    )
    embedder = BGEEmbedder(
        model_name=settings.embedding.model_name,
        device=settings.embedding.device,
        normalize=settings.embedding.normalize,
    )
    texts = [chunk.text_with_context for chunk in all_chunks]
    embeddings = embedder.embed_documents(texts, batch_size=batch_size, show_progress=True)

    console.print(
        f"[bold cyan]4. Đang lưu vào Qdrant ({settings.qdrant.mode}):[/bold cyan] "
        f"collection='{settings.qdrant.collection_name}'"
    )
    store = QdrantVectorStore(
        collection_name=settings.qdrant.collection_name,
        mode=settings.qdrant.mode,
        path=settings.qdrant.path,
        url=settings.qdrant.url,
        api_key=settings.qdrant_api_key,
    )
    try:
        store.ensure_collection(vector_size=embedder.dimension, recreate=args.recreate)
        store.upsert_chunks(all_chunks, embeddings)
        total_points = store.count()
    finally:
        store.close()

    elapsed = time.perf_counter() - t0
    table = Table(title="Tóm tắt quá trình Ingest")
    table.add_column("Thông số", style="cyan")
    table.add_column("Giá trị", style="green")
    table.add_row("Số văn bản đã đọc", str(len(docs)))
    table.add_row("Tổng số chunk", str(len(all_chunks)))
    table.add_row("Embedding model", f"{settings.embedding.model_name} ({embedder.device})")
    table.add_row("Vector dimension", str(embedder.dimension))
    table.add_row("Collection Qdrant", settings.qdrant.collection_name)
    table.add_row("Tổng số point trong Qdrant", str(total_points))
    table.add_row("Thời gian thực hiện", f"{elapsed:.2f}s")
    console.print(table)


if __name__ == "__main__":
    main()
