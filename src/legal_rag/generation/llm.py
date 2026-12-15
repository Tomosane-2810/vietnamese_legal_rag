import httpx

from legal_rag.config import Settings
from legal_rag.retrieval.qdrant_store import RetrievedChunk

from .prompts import SYSTEM_PROMPT, build_user_prompt


class LLMClient:
    """Unified generation client supporting Gemini, OpenAI, Ollama, and retrieval-only (`none`)."""

    def __init__(self, settings: Settings, provider_override: str | None = None) -> None:
        self.settings = settings
        self.provider = (provider_override or settings.llm.provider).lower()
        self.model = settings.llm.model
        self.temperature = settings.llm.temperature
        self.max_tokens = settings.llm.max_tokens
        self.timeout = settings.llm.timeout

    def generate(self, query: str, chunks: list[RetrievedChunk]) -> str:
        """Generate a grounded answer with citations from retrieved chunks."""
        if self.provider == "none":
            return self._format_retrieval_only(chunks)

        if not chunks:
            return "Không tìm thấy đoạn văn bản pháp luật nào phù hợp trong cơ sở dữ liệu."

        user_prompt = build_user_prompt(query, chunks)

        if self.provider == "gemini":
            return self._call_gemini(user_prompt)
        if self.provider == "openai":
            return self._call_openai(user_prompt)
        if self.provider == "ollama":
            return self._call_ollama(user_prompt)
        raise ValueError(f"Unsupported LLM provider: {self.provider}")

    def _format_retrieval_only(self, chunks: list[RetrievedChunk]) -> str:
        if not chunks:
            return "[Chế độ chỉ truy xuất] Không tìm thấy đoạn văn bản nào phù hợp."
        lines = ["[Chế độ chỉ truy xuất - không gọi LLM] Top nguồn liên quan nhất:"]
        for idx, chunk in enumerate(chunks, start=1):
            title = chunk.metadata.get("title", "")
            lines.append(f"  {idx}. {chunk.citation} (score={chunk.score:.4f}) - {title}")
        return "\n".join(lines)

    def _call_gemini(self, user_prompt: str) -> str:
        api_key = self.settings.gemini_api_key
        if not api_key:
            raise RuntimeError(
                "Thiếu GEMINI_API_KEY. Hãy tạo file `.env` từ `.env.example` và điền GEMINI_API_KEY, "
                "hoặc chạy thử với `--provider none` / `--provider ollama`."
            )

        url = f"https://generativelanguage.googleapis.com/v1beta/models/{self.model}:generateContent"
        payload = {
            "systemInstruction": {"parts": [{"text": SYSTEM_PROMPT}]},
            "contents": [{"role": "user", "parts": [{"text": user_prompt}]}],
            "generationConfig": {
                "temperature": self.temperature,
                "maxOutputTokens": self.max_tokens,
            },
        }
        with httpx.Client(timeout=self.timeout) as client:
            resp = client.post(url, headers={"x-goog-api-key": api_key}, json=payload)
            resp.raise_for_status()
            data = resp.json()

        candidates = data.get("candidates") or []
        if not candidates:
            raise RuntimeError(f"Gemini không trả về kết quả: {data}")
        parts = candidates[0].get("content", {}).get("parts", [])
        return "".join(str(p.get("text", "")) for p in parts).strip()

    def _call_openai(self, user_prompt: str) -> str:
        api_key = self.settings.openai_api_key
        if not api_key:
            raise RuntimeError(
                "Thiếu OPENAI_API_KEY. Hãy điền OPENAI_API_KEY trong `.env`, "
                "hoặc chạy thử với `--provider none` / `--provider ollama`."
            )

        base_url = self.settings.llm.openai_base_url.rstrip("/")
        url = f"{base_url}/chat/completions"
        headers = {"Authorization": f"Bearer {api_key}"}
        payload = {
            "model": self.model,
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt},
            ],
        }
        with httpx.Client(timeout=self.timeout) as client:
            resp = client.post(url, headers=headers, json=payload)
            resp.raise_for_status()
            data = resp.json()

        choices = data.get("choices") or []
        if not choices:
            raise RuntimeError(f"OpenAI không trả về kết quả: {data}")
        return (choices[0].get("message", {}).get("content") or "").strip()

    def _call_ollama(self, user_prompt: str) -> str:
        base_url = self.settings.llm.ollama_base_url.rstrip("/")
        url = f"{base_url}/api/chat"
        payload = {
            "model": self.model,
            "stream": False,
            "options": {"temperature": self.temperature, "num_predict": self.max_tokens},
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt},
            ],
        }
        with httpx.Client(timeout=self.timeout) as client:
            resp = client.post(url, json=payload)
            resp.raise_for_status()
            data = resp.json()
        return str(data.get("message", {}).get("content", "")).strip()
