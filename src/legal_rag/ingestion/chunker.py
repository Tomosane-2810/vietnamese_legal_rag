from dataclasses import asdict, dataclass
import re
import unicodedata
import uuid

from langchain_text_splitters import RecursiveCharacterTextSplitter

from .loader import LegalDocument

CHAPTER_RE = re.compile(
    r"^\s*(#{1,4}\s*)?(CHƯƠNG|Chương)\s+([IVXLCDM]+|\d+)\b[^\n]*",
    re.MULTILINE,
)
SECTION_RE = re.compile(
    r"^\s*(#{1,4}\s*)?(MỤC|Mục)\s+([IVXLCDM]+|\d+)\b[^\n]*",
    re.MULTILINE,
)
ARTICLE_RE = re.compile(
    r"^\s*(#{1,4}\s*)?(?:\*\*)?(ĐIỀU|Điều)\s+(\d+[a-zA-Z]?)[\.\:\s][^\n]*",
    re.MULTILINE,
)
CLAUSE_RE = re.compile(r"^\s*(\d+)\.\s+", re.MULTILINE)
FOOTER_RE = re.compile(
    r"(?:^|\n)[ \t]*(?:\*\*)?Nơi nhận\s*:\s*(?:\*\*)?[^\n]*(?:\n[ \t]*(?:[-•*]|Lưu\b)[^\n]*)*",
    re.IGNORECASE,
)

CHUNK_NAMESPACE = uuid.UUID("7f1e6b3c-9d2a-4c31-9e1a-1234567890ab")


@dataclass
class LegalChunk:
    """A single retrieval unit enriched with hierarchical legal metadata."""

    chunk_id: str
    doc_id: str
    document_number: str
    title: str
    legal_type: str
    legal_sectors: str
    issuing_authority: str
    issuance_date: str
    year: str
    url: str
    chapter: str | None
    section: str | None
    article: str
    clause: str | None
    raw_text: str
    text_with_context: str

    def format_citation(self) -> str:
        """Return a standardized citation label such as `[64/2026/NĐ-CP, Điều 5, Khoản 1]`."""
        doc_label = self.document_number or self.title
        parts = [doc_label, self.article]
        if self.clause:
            parts.append(f"Khoản {self.clause}")
        return f"[{', '.join(parts)}]"

    def to_payload(self) -> dict:
        """Return JSON-serializable metadata dictionary for Qdrant payload."""
        payload = asdict(self)
        payload.pop("raw_text", None)
        payload["citation"] = self.format_citation()
        return payload


def clean_legal_text(text: str) -> str:
    """Normalize Unicode to NFC, strip trailing recipient footer, and collapse blank lines."""
    normalized = unicodedata.normalize("NFC", text).replace("\r\n", "\n")
    without_footer = FOOTER_RE.sub("", normalized)
    return re.sub(r"\n{3,}", "\n\n", without_footer).strip()


def _clean_heading(line: str) -> str:
    return re.sub(r"^[#\*\s]+|[#\*\s]+$", "", line).strip()


def _make_chunk_id(doc_id: str, index: int) -> str:
    return str(uuid.uuid5(CHUNK_NAMESPACE, f"{doc_id}:{index}"))


def _build_breadcrumb(
    title: str,
    document_number: str,
    chapter: str | None,
    section: str | None,
    article: str,
    clause: str | None = None,
) -> str:
    parts = [f"{title} ({document_number})" if document_number else title]
    if chapter:
        parts.append(chapter)
    if section:
        parts.append(section)
    parts.append(article)
    if clause:
        parts.append(f"Khoản {clause}")
    return " > ".join(parts)


def _split_long_article_by_clauses(
    article_body: str,
    max_words: int,
) -> list[tuple[str | None, str]]:
    """Split a long article body into (clause_number, clause_text) pairs if it exceeds max_words."""
    if len(article_body.split()) <= max_words:
        return [(None, article_body.strip())]

    matches = list(CLAUSE_RE.finditer(article_body))
    if not matches:
        return [(None, article_body.strip())]

    clauses: list[tuple[str | None, str]] = []
    intro = article_body[: matches[0].start()].strip()
    if intro:
        clauses.append((None, intro))
    for idx, match in enumerate(matches):
        clause_num = match.group(1)
        start = match.start()
        end = matches[idx + 1].start() if idx + 1 < len(matches) else len(article_body)
        clause_text = article_body[start:end].strip()
        if clause_text:
            clauses.append((clause_num, clause_text))
    return clauses or [(None, article_body.strip())]


def _apply_fallback_split(
    raw_text: str,
    breadcrumb: str,
    splitter: RecursiveCharacterTextSplitter,
    fallback_chunk_size: int,
) -> list[tuple[str, str]]:
    """Split oversized segments with RecursiveCharacterTextSplitter and keep the breadcrumb header."""
    if len(raw_text) <= fallback_chunk_size:
        return [(raw_text, f"[{breadcrumb}]\n{raw_text}")]

    sub_chunks = splitter.split_text(raw_text)
    if not sub_chunks:
        return [(raw_text, f"[{breadcrumb}]\n{raw_text}")]

    return [(sub, f"[{breadcrumb}]\n{sub}") for sub in sub_chunks]


def chunk_legal_document(
    doc: LegalDocument,
    max_words_per_chunk: int = 180,
    fallback_chunk_size: int = 1000,
    fallback_chunk_overlap: int = 150,
) -> list[LegalChunk]:
    """
    Split a Vietnamese legal document by Chương -> Mục -> Điều (-> Khoản if long),
    falling back to RecursiveCharacterTextSplitter for oversized clauses or unstructured docs.
    """
    cleaned = clean_legal_text(doc.content)
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=fallback_chunk_size,
        chunk_overlap=fallback_chunk_overlap,
        separators=["\n\n", "\n", ". ", "; ", " ", ""],
    )

    def build_chunk(
        idx: int,
        chapter: str | None,
        section: str | None,
        article: str,
        clause: str | None,
        raw_text: str,
        text_with_context: str,
    ) -> LegalChunk:
        return LegalChunk(
            chunk_id=_make_chunk_id(doc.id, idx),
            doc_id=doc.id,
            document_number=doc.document_number,
            title=doc.title,
            legal_type=doc.legal_type,
            legal_sectors=doc.legal_sectors,
            issuing_authority=doc.issuing_authority,
            issuance_date=doc.issuance_date,
            year=doc.year,
            url=doc.url,
            chapter=chapter,
            section=section,
            article=article,
            clause=clause,
            raw_text=raw_text,
            text_with_context=text_with_context,
        )

    article_matches = list(ARTICLE_RE.finditer(cleaned))
    if not article_matches:
        breadcrumb = _build_breadcrumb(doc.title, doc.document_number, None, None, "Toàn văn")
        segments = _apply_fallback_split(cleaned, breadcrumb, splitter, fallback_chunk_size)
        return [
            build_chunk(i, None, None, "Toàn văn", None, raw_part, ctx_part)
            for i, (raw_part, ctx_part) in enumerate(segments)
        ]

    chapters = [(m.start(), _clean_heading(m.group(0))) for m in CHAPTER_RE.finditer(cleaned)]
    sections = [(m.start(), _clean_heading(m.group(0))) for m in SECTION_RE.finditer(cleaned)]

    chunks: list[LegalChunk] = []
    for idx, art_match in enumerate(article_matches):
        art_start = art_match.start()
        art_end = (
            article_matches[idx + 1].start()
            if idx + 1 < len(article_matches)
            else len(cleaned)
        )
        article_heading = _clean_heading(art_match.group(0))
        article_body = cleaned[art_match.end() : art_end].strip()

        next_struct_positions = [
            pos
            for pos, _ in (chapters + sections)
            if art_match.end() <= pos < art_end
        ]
        if next_struct_positions:
            cutoff = min(next_struct_positions)
            article_body = cleaned[art_match.end() : cutoff].strip()

        current_chapter = next(
            (h for pos, h in reversed(chapters) if pos < art_start),
            None,
        )
        current_section = next(
            (
                h
                for pos, h in reversed(sections)
                if pos < art_start
                and (
                    current_chapter is None
                    or pos >= max(p for p, _ in chapters if p < art_start)
                )
            ),
            None,
        )

        clause_splits = _split_long_article_by_clauses(article_body, max_words_per_chunk)
        for clause_num, clause_text in clause_splits:
            full_raw = f"{article_heading}\n{clause_text}".strip()
            breadcrumb = _build_breadcrumb(
                title=doc.title,
                document_number=doc.document_number,
                chapter=current_chapter,
                section=current_section,
                article=article_heading,
                clause=clause_num,
            )
            segments = _apply_fallback_split(full_raw, breadcrumb, splitter, fallback_chunk_size)
            for raw_part, ctx_part in segments:
                chunks.append(
                    build_chunk(
                        len(chunks),
                        current_chapter,
                        current_section,
                        article_heading,
                        clause_num,
                        raw_part,
                        ctx_part,
                    )
                )

    return chunks
