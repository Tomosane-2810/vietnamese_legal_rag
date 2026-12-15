from legal_rag.retrieval.qdrant_store import RetrievedChunk

SYSTEM_PROMPT = """Bạn là trợ lý pháp lý tiếng Việt chuyên về lĩnh vực Doanh nghiệp.
Quy tắc bắt buộc:
1. Chỉ trả lời dựa trên các đoạn trích văn bản pháp luật được cung cấp trong phần Ngữ cảnh. Không tự suy diễn hoặc bịa đặt thông tin ngoài ngữ cảnh.
2. Mỗi luận điểm quan trọng phải trích dẫn chính xác nhãn nguồn ngay trong câu hoặc cuối ý, ví dụ: [64/2026/NĐ-CP, Điều 5, Khoản 1].
3. Nếu ngữ cảnh không đủ thông tin để trả lời câu hỏi, hãy trả lời rõ: "Không tìm thấy đủ căn cứ trong các văn bản pháp luật được truy xuất." và nêu ngắn gọn những gì tài liệu có đề cập (nếu có).
4. Trình bày rõ ràng, súc tích bằng tiếng Việt."""


def build_user_prompt(query: str, chunks: list[RetrievedChunk]) -> str:
    """Format retrieved legal chunks with standardized citation labels and the user query."""
    if not chunks:
        context_block = "(Không có đoạn trích nào được truy xuất.)"
    else:
        sections: list[str] = []
        for idx, chunk in enumerate(chunks, start=1):
            title = chunk.metadata.get("title", "")
            issuance_date = chunk.metadata.get("issuance_date", "")
            header = f"--- Đoạn {idx} | Nguồn: {chunk.citation}"
            if title:
                header += f" | {title}"
            if issuance_date:
                header += f" ({issuance_date})"
            header += f" | Độ tương đồng: {chunk.score:.4f} ---"
            sections.append(f"{header}\n{chunk.text}")
        context_block = "\n\n".join(sections)

    return (
        f"Ngữ cảnh pháp luật:\n{context_block}\n\n"
        f"Câu hỏi: {query}\n\n"
        "Hãy trả lời câu hỏi trên dựa hoàn toàn vào Ngữ cảnh pháp luật và trích dẫn nguồn theo đúng định dạng [Số hiệu, Điều, Khoản]."
    )
