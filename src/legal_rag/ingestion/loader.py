from dataclasses import dataclass
import json
from pathlib import Path


@dataclass
class LegalDocument:
    """Normalized representation of a legal document from the JSONL corpus."""

    id: str
    document_number: str
    title: str
    url: str
    legal_type: str
    legal_sectors: str
    issuing_authority: str
    issuance_date: str
    year: str
    content: str


def load_jsonl_corpus(path: str | Path, limit: int | None = None) -> list[LegalDocument]:
    """Load Vietnamese legal documents from a JSONL file."""
    corpus_path = Path(path)
    if not corpus_path.exists():
        raise FileNotFoundError(f"Không tìm thấy file corpus: {corpus_path}")
    if limit is not None and limit <= 0:
        return []

    docs: list[LegalDocument] = []
    with corpus_path.open("r", encoding="utf-8") as f:
        for line in f:
            stripped = line.strip()
            if not stripped:
                continue
            raw = json.loads(stripped)
            content = str(raw.get("content") or "").strip()
            if not content:
                continue
            docs.append(
                LegalDocument(
                    id=str(raw.get("id", "")),
                    document_number=str(raw.get("document_number") or ""),
                    title=str(raw.get("title") or "Văn bản pháp luật"),
                    url=str(raw.get("url") or ""),
                    legal_type=str(raw.get("legal_type") or ""),
                    legal_sectors=str(raw.get("legal_sectors") or ""),
                    issuing_authority=str(raw.get("issuing_authority") or ""),
                    issuance_date=str(raw.get("issuance_date") or ""),
                    year=str(raw.get("year") or ""),
                    content=content,
                )
            )
            if limit is not None and len(docs) >= limit:
                break
    return docs
