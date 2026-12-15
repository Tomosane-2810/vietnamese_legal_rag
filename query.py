import argparse
import sys

from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from legal_rag.config import load_settings
from legal_rag.embedding import BGEEmbedder
from legal_rag.generation import LLMClient
from legal_rag.retrieval import QdrantVectorStore, RetrievedChunk


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Query Vietnamese legal RAG pipeline with citations."
    )
    parser.add_argument(
        "question",
        nargs="?",
        default=None,
        help="Câu hỏi pháp luật (bỏ trống để mở chế độ hỏi đáp tương tác)",
    )
    parser.add_argument(
        "--config",
        default=None,
        help="Đường dẫn tới file config YAML (mặc định: CONFIG_PATH hoặc config.yaml)",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=None,
        help="Số lượng chunk truy xuất (mặc định lấy từ config.yaml)",
    )
    parser.add_argument(
        "--provider",
        choices=["gemini", "openai", "ollama", "none"],
        default=None,
        help="Ghi đè LLM provider (gemini/openai/ollama/none)",
    )
    parser.add_argument(
        "--legal-type",
        default=None,
        help="Lọc theo loại văn bản (vd: 'Luật', 'Nghị định', 'Thông tư')",
    )
    parser.add_argument(
        "--year",
        default=None,
        help="Lọc theo năm ban hành (vd: '2026')",
    )
    parser.add_argument(
        "--show-context",
        action="store_true",
        help="Hiển thị nội dung các chunk được truy xuất kèm điểm số",
    )
    return parser.parse_args()


def _display_results(
    console: Console,
    query: str,
    answer: str,
    chunks: list[RetrievedChunk],
    show_context: bool,
) -> None:
    console.print(Panel(answer, title=f"Trả lời: {query}", border_style="green"))

    table = Table(title="Nguồn trích dẫn được truy xuất")
    table.add_column("#", style="dim", width=3)
    table.add_column("Trích dẫn", style="cyan")
    table.add_column("Điểm", style="magenta", justify="right", width=8)
    table.add_column("Loại / Năm", style="yellow", width=16)
    table.add_column("Tên văn bản")

    for idx, chunk in enumerate(chunks, start=1):
        legal_type = str(chunk.metadata.get("legal_type", ""))
        year = str(chunk.metadata.get("year", ""))
        title = str(chunk.metadata.get("title", ""))
        table.add_row(
            str(idx),
            chunk.citation,
            f"{chunk.score:.4f}",
            f"{legal_type} ({year})".strip(),
            title,
        )
    console.print(table)

    if show_context:
        for idx, chunk in enumerate(chunks, start=1):
            snippet = chunk.text if len(chunk.text) <= 800 else chunk.text[:800] + "\n..."
            console.print(
                Panel(
                    snippet,
                    title=f"Chunk #{idx} | {chunk.citation} | score={chunk.score:.4f}",
                    border_style="blue",
                )
            )


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    args = parse_args()
    console = Console()
    settings = load_settings(args.config)
    top_k = args.top_k if args.top_k is not None else settings.retrieval.top_k
    if top_k <= 0:
        raise ValueError(f"--top-k phải > 0 (nhận được {top_k})")

    embedder = BGEEmbedder(
        model_name=settings.embedding.model_name,
        device=settings.embedding.device,
        normalize=settings.embedding.normalize,
    )
    llm_client = LLMClient(settings, provider_override=args.provider)
    store = QdrantVectorStore(
        collection_name=settings.qdrant.collection_name,
        mode=settings.qdrant.mode,
        path=settings.qdrant.path,
        url=settings.qdrant.url,
        api_key=settings.qdrant_api_key,
    )

    def handle_query(question: str) -> None:
        query_vec = embedder.embed_query(question)
        chunks = store.search(
            query_vec,
            top_k=top_k,
            legal_type=args.legal_type,
            year=args.year,
            score_threshold=settings.retrieval.score_threshold,
        )
        answer = llm_client.generate(question, chunks)
        _display_results(console, question, answer, chunks, args.show_context)

    try:
        if args.question:
            handle_query(args.question)
        else:
            console.print(
                "[bold cyan]Chế độ hỏi đáp tương tác[/bold cyan] "
                f"(provider={llm_client.provider}, top_k={top_k}). Gõ `exit` hoặc `quit` để thoát."
            )
            while True:
                try:
                    question = console.input("\n[bold yellow]Câu hỏi > [/bold yellow]").strip()
                except (EOFError, KeyboardInterrupt):
                    break
                if not question:
                    continue
                if question.lower() in {"exit", "quit", "q"}:
                    break
                handle_query(question)
    finally:
        store.close()


if __name__ == "__main__":
    main()
