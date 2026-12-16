import argparse
import json
import random
import re
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from rich.console import Console

from legal_rag.config import load_settings
from legal_rag.generation.llm import LLMClient
from legal_rag.ingestion import LegalChunk, chunk_legal_document, load_jsonl_corpus

DEFAULT_MODELS = {
    "gemini": "gemini-3.5-flash-lite",
    "ollama": "qwen2.5:7b",
    "openai": "gpt-4o-mini",
}

OUT_OF_DOMAIN_QUESTIONS = [
    (
        "Người điều khiển xe mô tô vượt đèn đỏ bị xử phạt vi phạm hành chính bao nhiêu tiền?",
        "Câu hỏi thuộc lĩnh vực giao thông đường bộ, không có trong kho văn bản pháp luật Doanh nghiệp.",
    ),
    (
        "Điều kiện kết hôn theo Luật Hôn nhân và Gia đình quy định độ tuổi tối thiểu đối với nam và nữ là bao nhiêu?",
        "Câu hỏi thuộc lĩnh vực hôn nhân và gia đình, không có trong kho văn bản pháp luật Doanh nghiệp.",
    ),
    (
        "Thời hạn thực hiện nghĩa vụ quân sự tại ngũ trong thời bình đối với công dân là bao nhiêu tháng?",
        "Câu hỏi thuộc lĩnh vực nghĩa vụ quân sự, không có trong kho văn bản pháp luật Doanh nghiệp.",
    ),
    (
        "Mức hình phạt tối đa đối với tội trộm cắp tài sản theo Bộ luật Hình sự là bao nhiêu năm tù?",
        "Câu hỏi thuộc lĩnh vực pháp luật hình sự, không có trong kho văn bản pháp luật Doanh nghiệp.",
    ),
    (
        "Thời hạn bảo hộ quyền tác giả đối với tác phẩm văn học nghệ thuật kéo dài bao lâu sau khi tác giả qua đời?",
        "Câu hỏi thuộc lĩnh vực sở hữu trí tuệ về quyền tác giả, không có trong kho văn bản pháp luật Doanh nghiệp.",
    ),
    (
        "Thủ tục cấp sổ đỏ lần đầu cho đất ở nông thôn cần nộp hồ sơ tại cơ quan nào?",
        "Câu hỏi thuộc lĩnh vực đất đai hộ gia đình, không có trong kho văn bản pháp luật Doanh nghiệp.",
    ),
]

DRAFT_SYSTEM_PROMPT = """Bạn là chuyên gia pháp lý Việt Nam đang xây dựng bộ câu hỏi kiểm thử RAG.
Dựa CHỈ vào đoạn văn bản pháp luật được cung cấp, hãy tạo 1 câu hỏi tiếng Việt rõ ràng và câu trả lời chuẩn ngắn gọn, chính xác.
Chỉ trả về JSON hợp lệ đúng định dạng:
{"question": "...", "ground_truth": "..."}"""

_JSON_OBJ_RE = re.compile(r"\{.*\}", re.DOTALL)


def _category_instruction(category: str) -> str:
    if category == "paraphrase":
        return (
            "Đặt câu hỏi bằng ngôn ngữ đời thường của chủ doanh nghiệp/người dân, "
            "KHÔNG chép nguyên văn tiêu đề Điều hay cụm từ khóa đặc trưng."
        )
    if category == "multi_clause":
        return "Đặt 1 câu hỏi tổng hợp yêu cầu kết hợp thông tin từ cả 2 đoạn/khoản được cung cấp."
    return "Đặt câu hỏi cụ thể về thời hạn, tỷ lệ, điều kiện hoặc thẩm quyền trong đoạn trích."


def _parse_draft_json(raw: str) -> tuple[str, str]:
    cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", (raw or "").strip(), flags=re.IGNORECASE).strip()
    match = _JSON_OBJ_RE.search(cleaned)
    if not match:
        raise ValueError(f"Failed to parse draft JSON: {raw[:200]}")
    data = json.loads(match.group(0))
    question = str(data.get("question") or "").strip()
    ground_truth = str(data.get("ground_truth") or "").strip()
    if not question or not ground_truth:
        raise ValueError("Draft JSON missing `question` or `ground_truth`")
    return question, ground_truth


def _chunk_ref(chunk: LegalChunk) -> dict:
    ref: dict[str, str] = {
        "document_number": chunk.document_number,
        "article": chunk.article,
    }
    if chunk.clause:
        ref["clause"] = chunk.clause
    return ref


def _load_existing_ids(path: Path) -> set[str]:
    if not path.exists():
        return set()
    ids: set[str] = set()
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            ids.add(str(json.loads(line).get("id", "")))
    return ids


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate stratified golden dataset draft.")
    parser.add_argument("--count", type=int, default=60, help="Total questions to generate (default: 60)")
    parser.add_argument("--seed", type=int, default=42, help="Random seed (default: 42)")
    parser.add_argument("--corpus", default=None, help="Override corpus JSONL path")
    parser.add_argument("--out", default="eval/golden_dataset.jsonl", help="Output JSONL path")
    parser.add_argument(
        "--provider",
        choices=["gemini", "ollama", "openai"],
        default="gemini",
        help="Draft generation LLM provider (default: gemini)",
    )
    parser.add_argument("--model", default=None, help="Override draft generation model name")
    parser.add_argument("--config", default=None, help="Path to YAML config file")
    return parser.parse_args()


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    args = parse_args()
    if args.count <= 0:
        raise ValueError("--count must be > 0")

    console = Console()
    settings = load_settings(args.config)
    model = args.model or DEFAULT_MODELS[args.provider]
    client = LLMClient(settings, provider_override=args.provider, model_override=model)

    corpus_path = Path(args.corpus) if args.corpus else settings.data.corpus_path
    docs = load_jsonl_corpus(corpus_path)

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

    candidates = [
        c
        for c in all_chunks
        if c.document_number
        and c.article != "Toàn văn"
        and 40 <= len(c.raw_text.split()) <= 260
    ]
    by_type: dict[str, list[LegalChunk]] = defaultdict(list)
    by_article_clauses: dict[tuple[str, str], list[LegalChunk]] = defaultdict(list)
    for c in candidates:
        by_type[c.legal_type].append(c)
        if c.clause:
            by_article_clauses[(c.doc_id, c.article)].append(c)

    rng = random.Random(args.seed)
    for lst in by_type.values():
        rng.shuffle(lst)
    multi_pairs: list[list[LegalChunk]] = []
    for lst in by_article_clauses.values():
        distinct = list({c.clause: c for c in lst}.values())
        if len(distinct) >= 2:
            multi_pairs.append(distinct[:2])
    rng.shuffle(multi_pairs)

    n_unans = min(len(OUT_OF_DOMAIN_QUESTIONS), round(args.count * 0.10))
    n_ans = args.count - n_unans

    # Stratified counts: 40% Luật, 30% Nghị định, 20% Thông tư, 10% Nghị quyết
    type_quotas = [
        ("Luật", round(n_ans * 0.40)),
        ("Nghị định", round(n_ans * 0.30)),
        ("Thông tư", round(n_ans * 0.20)),
        ("Nghị quyết", n_ans - round(n_ans * 0.40) - round(n_ans * 0.30) - round(n_ans * 0.20)),
    ]

    picked_chunks: list[LegalChunk] = []
    used_ids: set[str] = set()
    for ltype, quota in type_quotas:
        pool = [c for c in by_type.get(ltype, []) if c.chunk_id not in used_ids]
        take = pool[:quota]
        picked_chunks.extend(take)
        used_ids.update(c.chunk_id for c in take)

    if len(picked_chunks) < n_ans:
        fallback_pool = [c for c in candidates if c.chunk_id not in used_ids]
        rng.shuffle(fallback_pool)
        picked_chunks.extend(fallback_pool[: n_ans - len(picked_chunks)])

    n_multi = min(len(multi_pairs), round(n_ans * 0.17))
    n_para = round(n_ans * 0.28)

    plan_items: list[tuple[str, list[LegalChunk]]] = []
    for idx, ch in enumerate(picked_chunks):
        if idx < n_multi and multi_pairs:
            plan_items.append(("multi_clause", multi_pairs[idx]))
        elif idx < n_multi + n_para:
            plan_items.append(("paraphrase", [ch]))
        else:
            plan_items.append(("factoid", [ch]))

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    done_ids = _load_existing_ids(out_path)
    console.print(
        f"[cyan]Generating {args.count} draft questions ({n_ans} answerable, {n_unans} unanswerable) "
        f"using {args.provider}/{model} -> {out_path}[/cyan]"
    )

    written = 0
    with out_path.open("a", encoding="utf-8") as f:
        for i, (category, chunks_for_q) in enumerate(plan_items, start=1):
            qid = f"q{i:03d}"
            if qid in done_ids:
                continue
            excerpt = "\n\n".join(c.text_with_context for c in chunks_for_q)
            user_prompt = f"Yêu cầu: {_category_instruction(category)}\n\nĐoạn trích:\n{excerpt}"
            question, ground_truth = _parse_draft_json(
                client.complete(DRAFT_SYSTEM_PROMPT, user_prompt, json_mode=True)
            )
            record = {
                "id": qid,
                "question": question,
                "ground_truth": ground_truth,
                "relevant_refs": [_chunk_ref(c) for c in chunks_for_q],
                "relevant_chunk_ids": [c.chunk_id for c in chunks_for_q],
                "category": category,
                "answerable": True,
                "verified": False,
            }
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
            f.flush()
            written += 1
            console.print(f"  [{qid}] ({category}) {question[:80]}")

        for j in range(n_unans):
            qid = f"q{n_ans + j + 1:03d}"
            if qid in done_ids:
                continue
            q_text, gt_text = OUT_OF_DOMAIN_QUESTIONS[j]
            record = {
                "id": qid,
                "question": q_text,
                "ground_truth": gt_text,
                "relevant_refs": [],
                "relevant_chunk_ids": [],
                "category": "unanswerable",
                "answerable": False,
                "verified": False,
            }
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
            f.flush()
            written += 1

    console.print(f"[green]Done: appended {written} questions to {out_path}.[/green]")


if __name__ == "__main__":
    main()
