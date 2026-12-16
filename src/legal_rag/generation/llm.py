import time

import httpx

from legal_rag.config import Settings
from legal_rag.retrieval.qdrant_store import RetrievedChunk

from .prompts import SYSTEM_PROMPT, build_user_prompt

_RETRYABLE_STATUS_CODES = {429, 500, 502, 503, 504}


class LLMClient:
    """Unified generation client supporting Gemini, OpenAI, Ollama, and retrieval-only (`none`)."""

    def __init__(
        self,
        settings: Settings,
        provider_override: str | None = None,
        model_override: str | None = None,
    ) -> None:
        self.settings = settings
        self.provider = (provider_override or settings.llm.provider).lower()
        self.model = model_override or settings.llm.model
        self.temperature = settings.llm.temperature
        self.max_tokens = settings.llm.max_tokens
        self.timeout = settings.llm.timeout

    def complete(self, system_prompt: str, user_prompt: str, json_mode: bool = False) -> str:
        """Send a raw system+user prompt to the configured LLM provider."""
        if self.provider == "gemini":
            return self._call_gemini(user_prompt, system_prompt=system_prompt, json_mode=json_mode)
        if self.provider == "openai":
            return self._call_openai(user_prompt, system_prompt=system_prompt, json_mode=json_mode)
        if self.provider == "ollama":
            return self._call_ollama(user_prompt, system_prompt=system_prompt, json_mode=json_mode)
        raise ValueError(f"Unsupported LLM provider: {self.provider}")

    def generate(self, query: str, chunks: list[RetrievedChunk]) -> str:
        """Generate a grounded answer with citations from retrieved chunks."""
        if self.provider == "none":
            return self._format_retrieval_only(chunks)

        if not chunks:
            return "Không tìm thấy đoạn văn bản pháp luật nào phù hợp trong cơ sở dữ liệu."

        return self.complete(SYSTEM_PROMPT, build_user_prompt(query, chunks))

    def _post_json(
        self,
        url: str,
        *,
        headers: dict | None = None,
        payload: dict,
        max_retries: int = 3,
        base_delay: float = 2.0,
    ) -> dict:
        """POST JSON with exponential backoff on transient HTTP/network failures."""
        for attempt in range(max_retries + 1):
            try:
                with httpx.Client(timeout=self.timeout) as client:
                    resp = client.post(url, headers=headers, json=payload)
                status = getattr(resp, "status_code", 200)
                if status in _RETRYABLE_STATUS_CODES and attempt < max_retries:
                    retry_after = (getattr(resp, "headers", None) or {}).get("Retry-After")
                    delay = float(retry_after) if retry_after and str(retry_after).isdigit() else base_delay * (2**attempt)
                    time.sleep(delay)
                    continue
                resp.raise_for_status()
                return resp.json()
            except (httpx.TimeoutException, httpx.ConnectError, httpx.RemoteProtocolError):
                if attempt >= max_retries:
                    raise
                time.sleep(base_delay * (2**attempt))
        raise RuntimeError("Unreachable retry loop exit")

    def _format_retrieval_only(self, chunks: list[RetrievedChunk]) -> str:
        if not chunks:
            return "[Retrieval-only mode] No matching legal chunks found."
        lines = ["[Retrieval-only mode - LLM skipped] Top retrieved sources:"]
        for idx, chunk in enumerate(chunks, start=1):
            title = chunk.metadata.get("title", "")
            lines.append(f"  {idx}. {chunk.citation} (score={chunk.score:.4f}) - {title}")
        return "\n".join(lines)

    def _call_gemini(
        self,
        user_prompt: str,
        system_prompt: str = SYSTEM_PROMPT,
        json_mode: bool = False,
    ) -> str:
        api_key = self.settings.gemini_api_key
        if not api_key:
            raise RuntimeError(
                "Missing GEMINI_API_KEY. Create `.env` from `.env.example` and set GEMINI_API_KEY, "
                "or run with `--provider none` / `--provider ollama`."
            )

        url = f"https://generativelanguage.googleapis.com/v1beta/models/{self.model}:generateContent"
        gen_cfg: dict = {
            "temperature": self.temperature,
            "maxOutputTokens": self.max_tokens,
        }
        if json_mode:
            gen_cfg["responseMimeType"] = "application/json"
        payload = {
            "systemInstruction": {"parts": [{"text": system_prompt}]},
            "contents": [{"role": "user", "parts": [{"text": user_prompt}]}],
            "generationConfig": gen_cfg,
        }
        data = self._post_json(url, headers={"x-goog-api-key": api_key}, payload=payload)

        candidates = data.get("candidates") or []
        if not candidates:
            raise RuntimeError(f"Gemini returned no candidates: {data}")
        parts = candidates[0].get("content", {}).get("parts", [])
        return "".join(str(p.get("text", "")) for p in parts).strip()

    def _call_openai(
        self,
        user_prompt: str,
        system_prompt: str = SYSTEM_PROMPT,
        json_mode: bool = False,
    ) -> str:
        api_key = self.settings.openai_api_key
        if not api_key:
            raise RuntimeError(
                "Missing OPENAI_API_KEY. Set OPENAI_API_KEY in `.env`, "
                "or run with `--provider none` / `--provider ollama`."
            )

        base_url = self.settings.llm.openai_base_url.rstrip("/")
        url = f"{base_url}/chat/completions"
        headers = {"Authorization": f"Bearer {api_key}"}
        payload: dict = {
            "model": self.model,
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        }
        if json_mode:
            payload["response_format"] = {"type": "json_object"}
        data = self._post_json(url, headers=headers, payload=payload)

        choices = data.get("choices") or []
        if not choices:
            raise RuntimeError(f"OpenAI returned no choices: {data}")
        return (choices[0].get("message", {}).get("content") or "").strip()

    def _call_ollama(
        self,
        user_prompt: str,
        system_prompt: str = SYSTEM_PROMPT,
        json_mode: bool = False,
    ) -> str:
        base_url = self.settings.llm.ollama_base_url.rstrip("/")
        url = f"{base_url}/api/chat"
        payload: dict = {
            "model": self.model,
            "stream": False,
            "options": {"temperature": self.temperature, "num_predict": self.max_tokens},
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        }
        if json_mode:
            payload["format"] = "json"
        data = self._post_json(url, payload=payload)
        return str(data.get("message", {}).get("content", "")).strip()
