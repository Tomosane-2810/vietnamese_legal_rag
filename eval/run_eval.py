import argparse
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from rich.console import Console
from rich.table import Table

from eval.judge import judge_sample
from eval.metrics import (
    citation_in_context_rate,
    evaluate_retrieval,
    is_refusal,
    percentile,
)
from legal_rag.config import load_settings
from legal_rag.embedding import BGEEmbedder
from legal_rag.generation import LLMClient
from legal_rag.retrieval import QdrantVectorStore

DEFAULT_JUDGE_MODELS = {
    "gemini": "gemini-3.5-flash-lite",
    "ollama": "qwen2.5:7b",
    "openai": "gpt-4o-mini",
}


def _mean(values: list[float]) -> float | None:
    return (sum(values) / len(values)) if values else None


def _fmt(val: float | None) -> str:
    return f"{val:.4f}" if val is not None else "N/A"


def _load_dataset(path: Path, verified_only: bool, limit: int | None) -> list[dict]:
    if not path.exists():
        raise FileNotFoundError(f"Golden dataset not found: {path}")
    items = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if verified_only:
        items = [x for x in items if x.get("verified")]
    if limit is not None:
        if limit <= 0:
            return []
        items = items[:limit]
    return items


def _aggregate(records: list[dict], top_k: int) -> dict:
    ks = tuple(sorted({1, 3, top_k}))
    ans = [r for r in records if r.get("answerable", True)]
    unans = [r for r in records if not r.get("answerable", True)]

    summary: dict[str, object] = {
        "total_samples": len(records),
        "answerable_samples": len(ans),
        "unanswerable_samples": len(unans),
    }
    for k in ks:
        summary[f"recall@{k}"] = _mean([r["retrieval"][f"recall@{k}"] for r in ans])
    summary[f"mrr@{top_k}"] = _mean([r["retrieval"][f"mrr@{top_k}"] for r in ans])
    summary[f"ndcg@{top_k}"] = _mean([r["retrieval"][f"ndcg@{top_k}"] for r in ans])

    summary["retrieval_p50_ms"] = percentile([r["retrieval_ms"] for r in records], 50)
    summary["retrieval_p95_ms"] = percentile([r["retrieval_ms"] for r in records], 95)

    e2e_times = [r["e2e_ms"] for r in records if "e2e_ms" in r]
    if e2e_times:
        summary["e2e_p50_ms"] = percentile(e2e_times, 50)
        summary["e2e_p95_ms"] = percentile(e2e_times, 95)

    cite_vals = [r["citation_in_context"] for r in ans if r.get("citation_in_context") is not None]
    if cite_vals:
        summary["citation_in_context_rate"] = _mean(cite_vals)

    refusal_vals = [1.0 if r["refused"] else 0.0 for r in unans if "refused" in r]
    if refusal_vals:
        summary["unanswerable_refusal_rate"] = _mean(refusal_vals)

    for metric in ("faithfulness", "answer_relevancy", "context_precision"):
        vals = [r["judge"][metric] for r in ans if metric in r.get("judge", {})]
        if vals:
            summary[metric] = _mean(vals)
    return summary


def _render_markdown(
    tag: str,
    summary: dict,
    by_cat: dict[str, dict],
    top_k: int,
    generator: str | None = None,
    judge: str | None = None,
) -> str:
    lines = [
        f"# Evaluation Report: `{tag}`",
        "",
    ]
    if generator or judge:
        lines.append(
            f"- **Generator:** `{generator or 'N/A'}` | **Judge:** `{judge or 'N/A'}` | **Top-k:** `{top_k}`"
        )
        lines.append("")
    lines.extend(["| Metric | Value |", "|---|---|"])
    lines.append(f"| Samples (answerable / unanswerable) | {summary['answerable_samples']} / {summary['unanswerable_samples']} |")
    for key in (
        "recall@1",
        "recall@3",
        f"recall@{top_k}",
        f"mrr@{top_k}",
        f"ndcg@{top_k}",
        "faithfulness",
        "answer_relevancy",
        "context_precision",
        "citation_in_context_rate",
        "unanswerable_refusal_rate",
    ):
        if key in summary:
            lines.append(f"| {key} | {_fmt(summary[key])} |")
    lines.append(f"| retrieval_p50 / p95 (ms) | {summary['retrieval_p50_ms']:.1f} / {summary['retrieval_p95_ms']:.1f} |")
    if "e2e_p95_ms" in summary:
        lines.append(f"| e2e_p50 / p95 (ms) | {summary['e2e_p50_ms']:.1f} / {summary['e2e_p95_ms']:.1f} |")

    lines.extend(["", "## Breakdown by Category", "", f"| Category | N | Recall@{top_k} | MRR@{top_k} | Faithfulness |", "|---|---|---|---|---|"])
    for cat, stats in by_cat.items():
        lines.append(
            f"| {cat} | {stats['total_samples']} | {_fmt(stats.get(f'recall@{top_k}'))} | "
            f"{_fmt(stats.get(f'mrr@{top_k}'))} | {_fmt(stats.get('faithfulness'))} |"
        )
    return "\n".join(lines) + "\n"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run retrieval & generation evaluation.")
    parser.add_argument("--dataset", default="eval/golden_dataset.jsonl", help="Path to golden dataset JSONL")
    parser.add_argument("--tag", default="baseline-p1", help="Tag name for report output files")
    parser.add_argument("--top-k", type=int, default=5, help="Number of chunks to retrieve per query")
    parser.add_argument("--retrieval-only", action="store_true", help="Evaluate retrieval only (skip LLM & judge)")
    parser.add_argument("--verified-only", action="store_true", help="Evaluate only samples with verified=true")
    parser.add_argument("--limit", type=int, default=None, help="Limit evaluation to the first N samples")
    parser.add_argument("--provider", choices=["gemini", "openai", "ollama", "none"], default=None)
    parser.add_argument("--model", default=None, help="Override generation model name")
    parser.add_argument("--judge-provider", choices=["gemini", "openai", "ollama"], default="gemini")
    parser.add_argument("--judge-model", default=None, help="Override judge model name")
    parser.add_argument("--out-dir", default="eval/reports", help="Output directory for reports")
    parser.add_argument("--config", default=None, help="Path to YAML config file")
    return parser.parse_args()


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    args = parse_args()
    if args.top_k <= 0:
        raise ValueError("--top-k must be > 0")

    console = Console()
    settings = load_settings(args.config)
    items = _load_dataset(Path(args.dataset), args.verified_only, args.limit)
    if not items:
        console.print("[red]No samples to evaluate.[/red]")
        return

    ks = tuple(sorted({1, 3, args.top_k}))
    embedder = BGEEmbedder(
        model_name=settings.embedding.model_name,
        device=settings.embedding.device,
        normalize=settings.embedding.normalize,
    )
    store = QdrantVectorStore(
        collection_name=settings.qdrant.collection_name,
        mode=settings.qdrant.mode,
        path=settings.qdrant.path,
        url=settings.qdrant.url,
        api_key=settings.qdrant_api_key,
    )

    gen_client = None
    judge_client = None
    if not args.retrieval_only:
        gen_client = LLMClient(settings, provider_override=args.provider, model_override=args.model)
        j_model = args.judge_model or DEFAULT_JUDGE_MODELS[args.judge_provider]
        judge_client = LLMClient(settings, provider_override=args.judge_provider, model_override=j_model)

    records: list[dict] = []
    try:
        for idx, item in enumerate(items, start=1):
            t_start = time.perf_counter()
            q_vec = embedder.embed_query(item["question"])
            chunks = store.search(q_vec, top_k=args.top_k, score_threshold=settings.retrieval.score_threshold)
            retrieval_ms = (time.perf_counter() - t_start) * 1000.0

            answerable = bool(item.get("answerable", True))
            rec: dict = {
                "id": item.get("id", f"row_{idx}"),
                "category": item.get("category", "factoid"),
                "answerable": answerable,
                "question": item["question"],
                "retrieval_ms": round(retrieval_ms, 2),
                "retrieved": [
                    {"chunk_id": c.chunk_id, "citation": c.citation, "score": round(c.score, 4)}
                    for c in chunks
                ],
            }
            if answerable:
                rec["retrieval"] = evaluate_retrieval(
                    chunks,
                    item.get("relevant_refs", []),
                    item.get("relevant_chunk_ids", []),
                    ks=ks,
                )

            if gen_client is not None and judge_client is not None:
                answer = gen_client.generate(item["question"], chunks)
                rec["e2e_ms"] = round((time.perf_counter() - t_start) * 1000.0, 2)
                rec["answer"] = answer
                if answerable:
                    rec["citation_in_context"] = citation_in_context_rate(answer, chunks)
                    rec["judge"] = judge_sample(
                        judge_client,
                        item["question"],
                        answer,
                        item.get("ground_truth", ""),
                        chunks,
                    )
                else:
                    rec["refused"] = is_refusal(answer)

            records.append(rec)
            console.print(f"[{idx}/{len(items)}] {rec['id']} ({rec['category']}) - {rec['retrieval_ms']}ms")
    finally:
        store.close()

    summary = _aggregate(records, args.top_k)
    grouped: dict[str, list[dict]] = defaultdict(list)
    for r in records:
        grouped[r["category"]].append(r)
    by_cat = {cat: _aggregate(rows, args.top_k) for cat, rows in grouped.items()}

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / f"{args.tag}.json"
    md_path = out_dir / f"{args.tag}.md"

    gen_label = f"{gen_client.provider}/{gen_client.model}" if gen_client else None
    judge_label = f"{judge_client.provider}/{judge_client.model}" if judge_client else None
    report = {
        "tag": args.tag,
        "dataset": args.dataset,
        "top_k": args.top_k,
        "retrieval_only": args.retrieval_only,
        "generator": gen_label,
        "judge": judge_label,
        "summary": summary,
        "by_category": by_cat,
        "results": records,
    }
    json_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    md_path.write_text(
        _render_markdown(args.tag, summary, by_cat, args.top_k, generator=gen_label, judge=judge_label),
        encoding="utf-8",
    )

    table = Table(title=f"Evaluation Summary: {args.tag}")
    table.add_column("Metric", style="cyan")
    table.add_column("Value", style="green")
    for k, v in summary.items():
        table.add_row(k, f"{v:.4f}" if isinstance(v, float) else str(v))
    console.print(table)
    console.print(f"Saved reports: {json_path} and {md_path}")


if __name__ == "__main__":
    main()
