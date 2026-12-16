import json
import re

from legal_rag.generation.llm import LLMClient
from legal_rag.retrieval.qdrant_store import RetrievedChunk

JUDGE_SYSTEM_PROMPT = """Bạn là giám khảo đánh giá hệ thống RAG pháp luật tiếng Việt.
Chấm điểm từ 0.0 đến 1.0 cho 3 tiêu chí sau dựa trên Câu hỏi, Đáp án chuẩn, Câu trả lời của hệ thống và Các đoạn ngữ cảnh được truy xuất:
- faithfulness: Tỷ lệ thông tin trong câu trả lời có căn cứ rõ ràng từ các đoạn ngữ cảnh (1.0 = hoàn toàn trung thực, không bịa đặt).
- answer_relevancy: Mức độ câu trả lời giải quyết đúng trọng tâm và đầy đủ câu hỏi so với đáp án chuẩn.
- context_precision: Mức độ các đoạn ngữ cảnh liên quan nằm ở những vị trí đầu danh sách truy xuất.

Chỉ trả về JSON hợp lệ đúng định dạng sau, không giải thích thêm:
{"faithfulness": 0.0, "answer_relevancy": 0.0, "context_precision": 0.0, "reason": "1 short sentence in English"}"""

_FENCE_RE = re.compile(r"^```(?:json)?\s*|\s*```$", re.IGNORECASE)
_JSON_OBJ_RE = re.compile(r"\{.*\}", re.DOTALL)


def _clamp01(value: object) -> float:
    num = float(value)  # type: ignore[arg-type]
    return max(0.0, min(1.0, num))


def parse_judge_json(raw: str) -> dict:
    """Parse strict judge JSON scores clamped to [0.0, 1.0]."""
    cleaned = _FENCE_RE.sub("", (raw or "").strip()).strip()
    match = _JSON_OBJ_RE.search(cleaned)
    if not match:
        raise ValueError(f"No valid JSON found in judge response: {raw[:200]}")

    data = json.loads(match.group(0))
    return {
        "faithfulness": _clamp01(data["faithfulness"]),
        "answer_relevancy": _clamp01(data["answer_relevancy"]),
        "context_precision": _clamp01(data["context_precision"]),
        "reason": str(data.get("reason") or "").strip(),
    }


def judge_sample(
    client: LLMClient,
    question: str,
    answer: str,
    ground_truth: str,
    chunks: list[RetrievedChunk],
) -> dict:
    """Evaluate faithfulness, answer_relevancy, and context_precision for one sample."""
    ctx_blocks: list[str] = []
    for idx, chunk in enumerate(chunks, start=1):
        snippet = chunk.text[:900] + ("..." if len(chunk.text) > 900 else "")
        ctx_blocks.append(f"[{idx}] {chunk.citation} (score={chunk.score:.4f}):\n{snippet}")
    contexts_text = "\n\n".join(ctx_blocks) if ctx_blocks else "(Không có ngữ cảnh)"

    user_prompt = (
        f"Câu hỏi: {question}\n\n"
        f"Đáp án chuẩn tham khảo: {ground_truth}\n\n"
        f"Câu trả lời của hệ thống:\n{answer}\n\n"
        f"Các đoạn ngữ cảnh được truy xuất (theo thứ tự hạng):\n{contexts_text}"
    )
    try:
        raw = client.complete(JUDGE_SYSTEM_PROMPT, user_prompt, json_mode=True)
        return parse_judge_json(raw)
    except Exception as exc:
        return {"error": str(exc)}
