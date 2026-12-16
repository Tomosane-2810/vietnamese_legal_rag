import math

import httpx
import pytest

from eval.judge import parse_judge_json
from eval.metrics import (
    citation_in_context_rate,
    evaluate_retrieval,
    is_refusal,
    normalize_article_num,
    percentile,
)
from legal_rag.config import Settings
from legal_rag.generation.llm import LLMClient
from legal_rag.retrieval.qdrant_store import RetrievedChunk


def _chunk(doc_num: str, article: str, clause: str | None = None, chunk_id: str = "c1") -> RetrievedChunk:
    return RetrievedChunk(
        score=0.8,
        chunk_id=chunk_id,
        text="Nội dung văn bản",
        citation=f"[{doc_num}, {article}]",
        metadata={"document_number": doc_num, "article": article, "clause": clause},
    )


def test_normalize_article_num() -> None:
    assert normalize_article_num("Điều 65. Quyết định tuyên bố phá sản") == "65"
    assert normalize_article_num("ĐIỀU 10a:") == "10a"
    assert normalize_article_num("Toàn văn") == "toàn văn"


def test_evaluate_retrieval_deduplicates_duplicate_subchunks() -> None:
    refs = [{"document_number": "142/2025/QH15", "article": "Điều 65", "clause": "1"}]
    chunks = [
        _chunk("99/2025/NĐ-CP", "Điều 1", "1", "c0"),
        _chunk("142/2025/QH15", "Điều 65. Quyết định", "1", "c1"),
        _chunk("142/2025/QH15", "Điều 65. Quyết định", "1", "c2"),
    ]
    res = evaluate_retrieval(chunks, refs, [], ks=(1, 3))
    assert res["recall@1"] == 0.0
    assert res["recall@3"] == 1.0
    assert res["mrr@3"] == pytest.approx(0.5)
    assert res["ndcg@3"] == pytest.approx(1.0 / math.log2(3))


def test_citation_in_context_rate_and_refusal() -> None:
    chunks = [_chunk("142/2025/QH15", "Điều 65", "1")]
    ans = "Theo [142/2025/QH15, Điều 65, Khoản 1] và [99/2099/NĐ-CP, Điều 2], quy định nêu rõ."
    assert citation_in_context_rate(ans, chunks) == pytest.approx(0.5)
    assert citation_in_context_rate("Trả lời không trích dẫn.", chunks) == 0.0
    assert is_refusal("Không tìm thấy đủ căn cứ trong các văn bản pháp luật được truy xuất.")


def test_percentile() -> None:
    assert percentile([], 95) == 0.0
    assert percentile([10.0, 20.0, 30.0, 40.0], 50) == pytest.approx(25.0)
    assert percentile([10.0, 20.0, 30.0, 40.0], 100) == pytest.approx(40.0)


def test_parse_judge_json_clamps_and_strips_fences() -> None:
    raw = '```json\n{"faithfulness": 1.4, "answer_relevancy": -0.2, "context_precision": 0.75, "reason": "Tốt"}\n```'
    parsed = parse_judge_json(raw)
    assert parsed == {
        "faithfulness": 1.0,
        "answer_relevancy": 0.0,
        "context_precision": 0.75,
        "reason": "Tốt",
    }
    with pytest.raises(ValueError):
        parse_judge_json("không có json")


def test_llm_client_complete_json_mode_and_model_override(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[dict] = []

    class DummyResp:
        def __init__(self, payload: dict) -> None:
            self._payload = payload

        def raise_for_status(self) -> None:
            return None

        def json(self) -> dict:
            return self._payload

    class DummyClient:
        def __init__(self, timeout: float) -> None:
            pass

        def __enter__(self):
            return self

        def __exit__(self, *args) -> None:
            return None

        def post(self, url: str, headers=None, json=None):
            calls.append({"url": url, "headers": headers, "json": json})
            if "generativelanguage" in url:
                return DummyResp({"candidates": [{"content": {"parts": [{"text": "{}"}]}}]})
            return DummyResp({"message": {"content": "{}"}})

    monkeypatch.setattr("legal_rag.generation.llm.httpx.Client", DummyClient)
    settings = Settings(GEMINI_API_KEY="k")

    gem = LLMClient(settings, provider_override="gemini", model_override="gemini-3.5-flash-lite")
    assert gem.complete("sys", "usr", json_mode=True) == "{}"
    assert calls[-1]["json"]["generationConfig"]["responseMimeType"] == "application/json"

    oll = LLMClient(settings, provider_override="ollama", model_override="qwen2.5:7b")
    assert oll.complete("sys", "usr", json_mode=True) == "{}"
    assert calls[-1]["json"]["format"] == "json"
    assert calls[-1]["json"]["model"] == "qwen2.5:7b"


def test_llm_client_retries_transient_503_and_does_not_retry_400(monkeypatch: pytest.MonkeyPatch) -> None:
    sleeps: list[float] = []
    monkeypatch.setattr("legal_rag.generation.llm.time.sleep", sleeps.append)

    def _make_response(status: int, data: dict) -> httpx.Response:
        req = httpx.Request("POST", "https://generativelanguage.googleapis.com/test")
        return httpx.Response(status, json=data, request=req)

    # Case 1: two 503s followed by 200 -> succeeds with backoff [2.0, 4.0]
    outcomes = [
        _make_response(503, {"error": "unavailable"}),
        _make_response(503, {"error": "unavailable"}),
        _make_response(200, {"candidates": [{"content": {"parts": [{"text": "Recovered"}]}}]}),
    ]

    class SeqClient:
        def __init__(self, timeout: float) -> None:
            pass

        def __enter__(self):
            return self

        def __exit__(self, *args) -> None:
            return None

        def post(self, url: str, headers=None, json=None):
            return outcomes.pop(0)

    monkeypatch.setattr("legal_rag.generation.llm.httpx.Client", SeqClient)
    client = LLMClient(Settings(GEMINI_API_KEY="k"), provider_override="gemini", model_override="gemini-3.5-flash-lite")
    assert client.complete("sys", "usr") == "Recovered"
    assert sleeps == [2.0, 4.0]

    # Case 2: 400 Bad Request -> fails immediately without retry
    sleeps.clear()
    attempts = 0

    class BadReqClient:
        def __init__(self, timeout: float) -> None:
            pass

        def __enter__(self):
            return self

        def __exit__(self, *args) -> None:
            return None

        def post(self, url: str, headers=None, json=None):
            nonlocal attempts
            attempts += 1
            return _make_response(400, {"error": "bad request"})

    monkeypatch.setattr("legal_rag.generation.llm.httpx.Client", BadReqClient)
    with pytest.raises(httpx.HTTPStatusError):
        client.complete("sys", "usr")
    assert attempts == 1
    assert sleeps == []
