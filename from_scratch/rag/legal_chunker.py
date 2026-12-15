from dataclasses import asdict, dataclass
import re
import unicodedata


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


@dataclass
class LegalChunk:
    doc_id: int | str
    document_number: str
    title: str
    chapter: str | None
    section: str | None
    article: str
    clause: str | None
    raw_text: str
    text_with_context: str

    def to_dict(self) -> dict:
        return asdict(self)


def clean_legal_text(text: str) -> str:
    """Normalize Unicode to NFC, strip trailing recipient footer and extra blank lines."""
    normalized = unicodedata.normalize("NFC", text).replace("\r\n", "\n")
    without_footer = FOOTER_RE.sub("", normalized)
    return re.sub(r"\n{3,}", "\n\n", without_footer).strip()


def _clean_heading(line: str) -> str:
    return re.sub(r"^[#\*\s]+|[#\*\s]+$", "", line).strip()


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


def chunk_legal_document(
    text: str,
    doc_id: int | str = 0,
    document_number: str = "",
    title: str = "Văn bản pháp luật",
    max_words_per_chunk: int = 180,
) -> list[LegalChunk]:
    """
    Split a Vietnamese legal document by Chương -> Mục -> Điều (-> Khoản if too long).
    Each chunk includes a hierarchical breadcrumb header for accurate RAG retrieval & citation.
    """
    cleaned = clean_legal_text(text)
    article_matches = list(ARTICLE_RE.finditer(cleaned))
    if not article_matches:
        breadcrumb = _build_breadcrumb(title, document_number, None, None, "Toàn văn")
        return [
            LegalChunk(
                doc_id=doc_id,
                document_number=document_number,
                title=title,
                chapter=None,
                section=None,
                article="Toàn văn",
                clause=None,
                raw_text=cleaned,
                text_with_context=f"[{breadcrumb}]\n{cleaned}",
            )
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

        # Stop article body before any next Chapter/Section header that appears inside [art_start, art_end)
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
                title=title,
                document_number=document_number,
                chapter=current_chapter,
                section=current_section,
                article=article_heading,
                clause=clause_num,
            )
            chunks.append(
                LegalChunk(
                    doc_id=doc_id,
                    document_number=document_number,
                    title=title,
                    chapter=current_chapter,
                    section=current_section,
                    article=article_heading,
                    clause=clause_num,
                    raw_text=full_raw,
                    text_with_context=f"[{breadcrumb}]\n{full_raw}",
                )
            )

    return chunks


if __name__ == "__main__":
    sample_law = """
Chương VII
THỜI GIỜ LÀM VIỆC, THỜI GIỜ NGHỈ NGƠI

Mục 1. THỜI GIỜ LÀM VIỆC

Điều 105. Thời giờ làm việc bình thường
1. Thời giờ làm việc bình thường không quá 08 giờ trong 01 ngày và không quá 48 giờ trong 01 tuần.
2. Người sử dụng lao động có quyền quy định thời giờ làm việc theo ngày hoặc tuần nhưng phải thông báo cho người lao động biết; trường hợp theo tuần thì thời giờ làm việc bình thường không quá 10 giờ trong 01 ngày và không quá 48 giờ trong 01 tuần.
Nhà nước khuyến khích người sử dụng lao động thực hiện tuần làm việc 40 giờ đối với người lao động.

Điều 107. Làm thêm giờ
1. Thời gian làm thêm giờ là khoảng thời gian làm việc ngoài thời giờ làm việc bình thường theo quy định của pháp luật, thỏa ước lao động tập thể hoặc nội quy lao động.
2. Người sử dụng lao động được sử dụng người lao động làm thêm giờ khi đáp ứng đầy đủ các yêu cầu sau đây:
a) Phải được sự đồng ý của người lao động;
b) Bảo đảm số giờ làm thêm của người lao động không quá 50% số giờ làm việc bình thường trong 01 ngày; trường hợp áp dụng quy định thời giờ làm việc bình thường theo tuần thì tổng số giờ làm việc bình thường và số giờ làm thêm không quá 12 giờ trong 01 ngày; không quá 40 giờ trong 01 tháng;
c) Bảo đảm số giờ làm thêm của người lao động không quá 200 giờ trong 01 năm, trừ trường hợp quy định tại khoản 3 Điều này.

Nơi nhận:
- Ủy ban Thường vụ Quốc hội;
- Lưu: VT.
"""
    result = chunk_legal_document(
        sample_law,
        doc_id=452019,
        document_number="45/2019/QH14",
        title="Bộ luật Lao động 2019",
        max_words_per_chunk=100,
    )
    print(f"Tổng số chunk tạo ra: {len(result)}\n")
    for i, c in enumerate(result):
        print(f"--- CHUNK #{i} (Điều: {c.article} | Khoản: {c.clause}) ---")
        print(c.text_with_context)
        print()
