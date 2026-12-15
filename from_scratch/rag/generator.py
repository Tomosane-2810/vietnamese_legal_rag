def build_prompt(query: str, retrieved: list[tuple[float, str]]) -> str:
    """Combine retrieved chunks and user query into an augmented prompt."""
    context = "\n".join(f"- {chunk}" for _, chunk in retrieved)
    return (
        "Chỉ dựa vào ngữ cảnh sau để trả lời câu hỏi.\n\n"
        f"Ngữ cảnh:\n{context}\n\n"
        f"Câu hỏi: {query}\n"
        "Trả lời:"
    )


def mock_llm(prompt: str, retrieved: list[tuple[float, str]]) -> str:
    """Simulate an LLM response grounded on the top retrieved chunk."""
    best_score, best_chunk = retrieved[0]
    if best_score == 0:
        return "Không tìm thấy thông tin liên quan trong tài liệu."
    return f"[Câu trả lời dựa trên đoạn có score={best_score:.3f}]: {best_chunk}"
