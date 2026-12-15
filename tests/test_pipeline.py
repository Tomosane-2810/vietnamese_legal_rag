import json
from pathlib import Path

import pytest

from legal_rag.config import Settings, load_settings
from legal_rag.generation.llm import LLMClient
from legal_rag.ingestion import LegalDocument, chunk_legal_document, load_jsonl_corpus
from legal_rag.ingestion.chunker import clean_legal_text


def _make_doc(content: str, doc_id: str = "1", document_number: str = "01/2026/NĐ-CP") -> LegalDocument:
    return LegalDocument(
        id=doc_id,
        document_number=document_number,
        title="Văn bản thử nghiệm",
        url="",
        legal_type="Nghị định",
        legal_sectors="Doanh nghiệp",
        issuing_authority="Chính phủ",
        issuance_date="01/01/2026",
        year="2026",
        content=content,
    )


def test_clean_legal_text_preserves_appendix_after_recipient_block() -> None:
    text = (
        "Điều 1. Quy định chung\nNội dung điều 1.\n\n"
        "Nơi nhận:\n- Văn phòng Chính phủ;\n- Lưu: VT.\n\n"
        "PHỤ LỤC 01\nBiểu mẫu kèm theo"
    )
    cleaned = clean_legal_text(text)
    assert "Nơi nhận:" not in cleaned
    assert "Lưu: VT." not in cleaned
    assert "PHỤ LỤC 01" in cleaned
    assert "Biểu mẫu kèm theo" in cleaned


def test_chunk_legal_document_preserves_intro_fallback_and_no_raw_text_in_payload() -> None:
    intro = "Trường hợp doanh nghiệp thực hiện chuyển tiếp nghĩa vụ tài chính như sau:"
    clause1 = "1. " + ("Nội dung khoản một rất dài để vượt ngưỡng từ. " * 25)
    clause2 = "2. Nội dung khoản hai."
    doc = _make_doc(f"Điều 3. Quy định chuyển tiếp\n{intro}\n{clause1}\n{clause2}")

    chunks = chunk_legal_document(doc, max_words_per_chunk=50, fallback_chunk_size=1000)
    assert any(intro in c.text_with_context for c in chunks)
    assert any(c.clause == "1" for c in chunks)
    assert any(c.clause == "2" for c in chunks)
    assert all("raw_text" not in c.to_payload() for c in chunks)

    unstructured = _make_doc(" ".join(["Từ"] * 80), doc_id="2")
    fallback_chunks = chunk_legal_document(unstructured, fallback_chunk_size=100, fallback_chunk_overlap=20)
    assert len(fallback_chunks) > 1
    assert all(c.article == "Toàn văn" for c in fallback_chunks)


def test_load_jsonl_corpus_limit_zero(tmp_path: Path) -> None:
    corpus = tmp_path / "corpus.jsonl"
    corpus.write_text(json.dumps({"id": "1", "content": "Điều 1. Thử\nNội dung"}) + "\n", encoding="utf-8")

    assert load_jsonl_corpus(corpus, limit=0) == []
    assert len(load_jsonl_corpus(corpus, limit=1)) == 1


def test_load_settings_missing_and_env_config_path(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    with pytest.raises(FileNotFoundError):
        load_settings(tmp_path / "missing.yaml")

    custom_cfg = tmp_path / "custom.yaml"
    custom_cfg.write_text("retrieval:\n  top_k: 9\n", encoding="utf-8")
    monkeypatch.setenv("CONFIG_PATH", str(custom_cfg))

    settings = load_settings()
    assert settings.retrieval.top_k == 9


def test_llm_client_gemini_header_openai_null_and_ollama_num_predict(monkeypatch: pytest.MonkeyPatch) -> None:
    captured: list[dict] = []

    class DummyResponse:
        def __init__(self, data: dict) -> None:
            self._data = data

        def raise_for_status(self) -> None:
            return None

        def json(self) -> dict:
            return self._data

    class DummyClient:
        def __init__(self, timeout: float) -> None:
            self.timeout = timeout

        def __enter__(self):
            return self

        def __exit__(self, *args) -> None:
            return None

        def post(self, url: str, headers=None, params=None, json=None):
            captured.append({"url": url, "headers": headers, "params": params, "json": json})
            if "generativelanguage" in url:
                return DummyResponse({"candidates": [{"content": {"parts": [{"text": "OK [1]"}]}}]})
            if "chat/completions" in url:
                return DummyResponse({"choices": [{"message": {"content": None}}]})
            return DummyResponse({"message": {"content": "Ollama OK"}})

    monkeypatch.setattr("legal_rag.generation.llm.httpx.Client", DummyClient)

    settings = Settings(GEMINI_API_KEY="secret-gem", OPENAI_API_KEY="secret-oa")
    assert LLMClient(settings, provider_override="gemini")._call_gemini("hi") == "OK [1]"
    assert captured[-1]["params"] is None
    assert captured[-1]["headers"] == {"x-goog-api-key": "secret-gem"}

    assert LLMClient(settings, provider_override="openai")._call_openai("hi") == ""
    assert LLMClient(settings, provider_override="ollama")._call_ollama("hi") == "Ollama OK"
    assert captured[-1]["json"]["options"]["num_predict"] == settings.llm.max_tokens
