import math
import re

from legal_rag.retrieval.qdrant_store import RetrievedChunk

_ARTICLE_NUM_RE = re.compile(r"(?:Điều|ĐIỀU)\s+(\d+[a-zA-Z]?)", re.IGNORECASE)
_BRACKET_CITATION_RE = re.compile(r"\[([^\[\]]+)\]")
_REFUSAL_PHRASES = (
    "không tìm thấy",
    "không đủ căn cứ",
    "không có thông tin",
    "không đề cập",
)


def normalize_article_num(article: str) -> str:
    """Extract normalized article identifier (e.g. 'Điều 65. ...' -> '65')."""
    match = _ARTICLE_NUM_RE.search(article or "")
    if match:
        return match.group(1).lower()
    return (article or "").strip().lower()


def matched_ref_keys(
    chunk: RetrievedChunk,
    refs: list[dict],
    chunk_ids: list[str],
) -> set[str]:
    """Return deduplicated reference keys satisfied by a retrieved chunk."""
    if not refs:
        return {f"id:{chunk.chunk_id}"} if chunk.chunk_id in chunk_ids else set()

    chunk_doc = str(chunk.metadata.get("document_number") or "").strip().lower()
    chunk_art = normalize_article_num(str(chunk.metadata.get("article") or ""))
    chunk_clause = str(chunk.metadata.get("clause") or "").strip()

    matched: set[str] = set()
    for idx, ref in enumerate(refs):
        ref_doc = str(ref.get("document_number") or "").strip().lower()
        ref_art = normalize_article_num(str(ref.get("article") or ""))
        if not ref_doc or chunk_doc != ref_doc or chunk_art != ref_art:
            continue

        ref_clause = str(ref.get("clause") or "").strip()
        if ref_clause and chunk_clause and chunk_clause != ref_clause:
            continue
        matched.add(f"ref:{idx}")
    return matched


def evaluate_retrieval(
    chunks: list[RetrievedChunk],
    refs: list[dict],
    chunk_ids: list[str],
    ks: tuple[int, ...] = (1, 3, 5),
) -> dict[str, float]:
    """Compute Recall@k, MRR@max_k, and nDCG@max_k with per-reference deduplication."""
    total_rel = len(refs) if refs else len(set(chunk_ids))
    max_k = max(ks)
    if total_rel == 0:
        out = {f"recall@{k}": 0.0 for k in ks}
        out[f"mrr@{max_k}"] = 0.0
        out[f"ndcg@{max_k}"] = 0.0
        return out

    seen_refs: set[str] = set()
    first_hit_rank: int | None = None
    dcg = 0.0
    hits_at_rank: list[bool] = []

    for rank, chunk in enumerate(chunks[:max_k], start=1):
        keys = matched_ref_keys(chunk, refs, chunk_ids)
        new_keys = keys - seen_refs
        if keys and first_hit_rank is None:
            first_hit_rank = rank
        if new_keys:
            seen_refs.update(new_keys)
            # Cap binary gain per rank so multiple refs in one chunk never push DCG > IDCG
            dcg += 1.0 / math.log2(rank + 1)
        hits_at_rank.append(bool(new_keys))

    metrics: dict[str, float] = {}
    for k in ks:
        seen_k: set[str] = set()
        for chunk in chunks[:k]:
            seen_k.update(matched_ref_keys(chunk, refs, chunk_ids))
        metrics[f"recall@{k}"] = min(1.0, len(seen_k) / total_rel)

    metrics[f"mrr@{max_k}"] = (1.0 / first_hit_rank) if first_hit_rank is not None else 0.0
    ideal_hits = min(total_rel, max_k)
    idcg = sum(1.0 / math.log2(r + 1) for r in range(1, ideal_hits + 1))
    metrics[f"ndcg@{max_k}"] = (dcg / idcg) if idcg > 0 else 0.0
    return metrics


def citation_in_context_rate(answer: str, chunks: list[RetrievedChunk]) -> float | None:
    """Measure the fraction of inline `[Số hiệu, ...]` citations present in retrieved chunks."""
    if not answer or not answer.strip():
        return None

    raw_cites = _BRACKET_CITATION_RE.findall(answer)
    legal_cites = [
        c.strip()
        for c in raw_cites
        if any(ch.isdigit() for ch in c) and ("/" in c or "điều" in c.lower())
    ]
    if not legal_cites:
        return 0.0 if chunks else None

    ctx_docs = [str(c.metadata.get("document_number") or "").strip().lower() for c in chunks]
    ctx_cites = [str(c.citation or "").strip().lower() for c in chunks]

    valid = 0
    for cite in legal_cites:
        head = cite.split(",")[0].strip().lower()
        if any(head and (head == doc or head in full) for doc, full in zip(ctx_docs, ctx_cites)):
            valid += 1
    return valid / len(legal_cites)


def is_refusal(answer: str) -> bool:
    """Return True if the answer explicitly refuses due to insufficient context."""
    lower = (answer or "").lower()
    return any(phrase in lower for phrase in _REFUSAL_PHRASES)


def percentile(values: list[float], p: float) -> float:
    """Compute linear-interpolated percentile `p` in [0, 100]."""
    if not values:
        return 0.0
    ordered = sorted(values)
    if len(ordered) == 1:
        return float(ordered[0])
    pos = (len(ordered) - 1) * (p / 100.0)
    lo = math.floor(pos)
    hi = math.ceil(pos)
    if lo == hi:
        return float(ordered[lo])
    return float(ordered[lo] + (ordered[hi] - ordered[lo]) * (pos - lo))
