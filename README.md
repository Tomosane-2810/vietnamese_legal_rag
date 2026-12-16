# Vietnamese Legal RAG Assistant

A **Retrieval-Augmented Generation (RAG)** system for Vietnamese Enterprise Law Q&A with fine-grained citations down to the document number, Article (*Điều*), and Clause (*Khoản*).

Built following the engineering roadmap in [`rag_cv_roadmap.md`](rag_cv_roadmap.md): preserving the **P0 from-scratch NumPy/BoW implementation** alongside a **P1 production-library pipeline** (`BAAI/bge-m3`, `Qdrant`, `pydantic-settings`, `langchain-text-splitters`, and local/API LLMs) and a **P2 evaluation harness** with measured baseline metrics.

---

## 1. Dataset Scope

- **Source:** Vietnamese Legal Documents dataset (`vohuutridung/vietnamese-legal-documents`), filtered for the **Enterprise (`Doanh nghiệp`)** sector via `scripts/`.
- **Scale:** **469 legal documents** (Laws, Decrees, Circulars, Resolutions) stored in `data/doanh_nghiep_corpus.jsonl`, yielding **27,437 chunks**.
- **Metadata per document:** `id`, `document_number`, `title`, `url`, `legal_type`, `legal_sectors`, `issuing_authority`, `issuance_date`, `year`, and full Markdown `content`.

---

## 2. System Architecture (P1 Baseline)

```mermaid
flowchart LR
    A["data/doanh_nghiep_corpus.jsonl\n(469 legal documents)"] --> B["Legal Chunker\nChapter -> Section -> Article -> Clause\n+ RecursiveCharacterTextSplitter"]
    B --> C["Embedding Model\nBAAI/bge-m3 (1024-dim, FP16 CUDA)\nsentence-transformers"]
    C --> D["Qdrant Vector Store\n(Local disk: qdrant_storage/)\nCosine + Metadata Filter"]
    Q["User Question"] --> C
    C --> D
    D -->|"Top-k chunks + citation"| E["Grounded Prompt\n+ LLM (Ollama / Gemini / OpenAI)"]
    E --> F["Answer with Inline Citations\n[Document No., Article, Clause]"]
```

---

## 3. What Has Been Implemented

### 3.1. P0 From-Scratch Archive (`from_scratch/`)
The original zero-vector-DB prototype is preserved under `from_scratch/` to demonstrate first-principles understanding of every RAG stage:
- `from_scratch/rag/loader.py`: JSONL and plain-text corpus loader.
- `from_scratch/rag/chunker.py` & `from_scratch/rag/legal_chunker.py`: word-window and Vietnamese legal structure chunkers.
- `from_scratch/rag/embedder.py`: L2-normalized Bag-of-Words vectorizer in `numpy`.
- `from_scratch/rag/retriever.py`: brute-force cosine similarity ranking.
- `from_scratch/rag/generator.py`: prompt builder and `mock_llm`.
- `from_scratch/main.py`: standalone runnable pipeline over the first 3 documents in `data/doanh_nghiep_corpus.jsonl`.

### 3.2. P1 Pipeline (`src/legal_rag/`)

| Component | Implementation | Role & Design Rationale |
|---|---|---|
| **Configuration** | `src/legal_rag/config.py`, `config.yaml`, `.env.example` | Uses `pydantic-settings` + `PyYAML` to separate non-secret defaults (`config.yaml`) from API keys (`.env`) with `CONFIG_PATH` support. |
| **Loader** | `src/legal_rag/ingestion/loader.py` | Parses JSONL records into typed `LegalDocument` objects with full legal metadata. |
| **Legal Chunker** | `src/legal_rag/ingestion/chunker.py` | Splits by Vietnamese legal hierarchy (`Chương -> Mục -> Điều -> Khoản` with a contextual breadcrumb header) and falls back to `RecursiveCharacterTextSplitter` for oversized clauses or unstructured documents. Assigns deterministic UUID5 `chunk_id`s and standardized `[Document No., Article, Clause]` citations. |
| **Embedder** | `src/legal_rag/embedding/bge.py` | Wraps `BAAI/bge-m3` via `sentence-transformers` with automatic CUDA detection and FP16 precision (`model.half()`) to fit comfortably alongside local LLMs on an 8 GB GPU. |
| **Vector Store** | `src/legal_rag/retrieval/qdrant_store.py` | Persists 1024-dim vectors and metadata payloads in **Qdrant** (local disk or remote URL), supporting metadata filtering on `--legal-type` and `--year`. |
| **Prompts & LLM** | `src/legal_rag/generation/prompts.py`, `src/legal_rag/generation/llm.py` | Enforces strict context grounding, inline citations, and refusal on insufficient evidence. Unified `LLMClient` supports `ollama`, `gemini` (via `x-goog-api-key` header), `openai`, and `none` (retrieval-only). |
| **CLI Entrypoints** | `ingest.py`, `query.py` | Separate CLIs for offline indexing (`ingest.py`) and single-shot or interactive REPL Q&A (`query.py`). |

### 3.3. P2 Evaluation Harness (`eval/`)
- `eval/generate_draft.py`: Stratified draft generator sampling across `Luật` (40%), `Nghị định` (30%), `Thông tư` (20%), and `Nghị quyết` (10%), covering `factoid`, `paraphrase`, `multi_clause`, and out-of-domain `unanswerable` questions.
- `eval/metrics.py`: Chunk-size-invariant IR metrics (`Recall@k`, `MRR@k`, `nDCG@k` matched and deduplicated by `(document_number, article, clause)`), automated `citation_in_context_rate`, `is_refusal`, and `p50`/`p95` latency.
- `eval/judge.py`: Lightweight RAGAS-aligned LLM-as-judge scoring `faithfulness`, `answer_relevancy`, and `context_precision` via `LLMClient` JSON mode.
- `eval/run_eval.py`: Runs retrieval-only or full end-to-end evaluations and exports `eval/reports/<tag>.json` and `eval/reports/<tag>.md`.

---

## 4. Repository Structure

```text
vietnamese_legal_rag/
├── config.yaml                 # Non-secret model, chunking, Qdrant, and LLM settings
├── .env.example                # Environment variable template for API keys
├── pyproject.toml              # Package metadata & dependencies
├── ingest.py                   # CLI to chunk, embed, and index corpus into Qdrant
├── query.py                    # CLI for cited legal Q&A (single query or REPL)
├── rag_cv_roadmap.md           # Project roadmap (P0 -> P6)
├── README.md
├── from_scratch/               # P0: Pure NumPy & Bag-of-Words RAG
│   ├── main.py
│   └── rag/
├── src/legal_rag/              # P1: Library-backed RAG package
│   ├── config.py
│   ├── ingestion/              # loader.py, chunker.py
│   ├── embedding/              # bge.py (BAAI/bge-m3)
│   ├── retrieval/              # qdrant_store.py
│   └── generation/             # prompts.py, llm.py
├── eval/                       # P2: Golden dataset, metrics, judge, and reports
│   ├── generate_draft.py
│   ├── metrics.py
│   ├── judge.py
│   ├── run_eval.py
│   ├── golden_dataset.jsonl    # 60 manually verified evaluation samples
│   └── reports/                # baseline-p1.json & baseline-p1.md
├── tests/                      # Automated unit tests (pytest)
│   ├── test_pipeline.py
│   └── test_eval_metrics.py
├── scripts/                    # Hugging Face dataset filtering & fetching scripts
│   ├── explore_metadata.py
│   └── fetch_content.py
└── data/                       # JSONL & Parquet corpus files (gitignored)
```

---

## 5. Setup & Usage

### Step 1: Create a virtual environment & install dependencies
```powershell
# Create and activate an isolated virtual environment
python -m venv .venv
.venv\Scripts\Activate.ps1

# Install CUDA-enabled PyTorch (recommended for NVIDIA GPUs)
pip install torch --index-url https://download.pytorch.org/whl/cu124

# Install package and dependencies in editable mode
pip install -e .
```
*(On CPU-only machines, skip the `torch --index-url ...` line and run `pip install -e .` directly.)*

### Step 2: Configure LLM provider (defaults to local Ollama)
`config.yaml` defaults to **local Ollama** with `qwen2.5:7b` (no API key required):
```bash
ollama pull qwen2.5:7b
```
To use cloud APIs (`gemini` or `openai`) or the Gemini judge in P2, copy `.env.example` to `.env`, set `GEMINI_API_KEY` / `OPENAI_API_KEY`, and optionally update `llm.provider` in `config.yaml` (or pass `--provider none` for retrieval-only checks).

### Step 3: Run the P0 from-scratch demo (optional)
```bash
python from_scratch/main.py
```

### Step 4: Index the corpus into Qdrant (`ingest.py`)
Quick smoke test on the first 5 documents:
```bash
python ingest.py --limit 5 --recreate
```
Index all 469 documents (27,437 chunks):
```bash
python ingest.py --recreate
```

### Step 5: Ask legal questions (`query.py`)
Ask a question and inspect retrieved chunks + cosine scores:
```bash
python query.py "Thủ tục tuyên bố doanh nghiệp phá sản được quy định như thế nào?" --show-context
```
Retrieval-only mode (no LLM call):
```bash
python query.py "Thủ tục tuyên bố doanh nghiệp phá sản được quy định như thế nào?" --provider none --top-k 3 --show-context
```
Filter by document type or year:
```bash
python query.py "Quyền và nghĩa vụ của quản tài viên là gì?" --legal-type "Nghị định" --year 2026
```
Launch interactive REPL mode:
```bash
python query.py
```

### Step 6: Run evaluation & unit tests (`eval/` & `tests/`)
Run unit tests:
```bash
pytest -q
```
Run fast retrieval-only evaluation:
```bash
python eval/run_eval.py --tag baseline-p1-retrieval --retrieval-only
```
Run full end-to-end evaluation (local Ollama `qwen2.5:7b` generator + Gemini judge):
```bash
python eval/run_eval.py --tag baseline-p1 --verified-only --judge-provider gemini
```

---

## 6. Baseline P1 Evaluation Results (`eval/reports/baseline-p1.md`)

Evaluated on **60 manually verified questions** (**54** answerable across `factoid`, `paraphrase`, `multi_clause`, and **6** out-of-domain `unanswerable` questions) using `ollama/qwen2.5:7b` as the generator and `gemini/gemini-3.5-flash-lite` as the judge (`top_k=5`):

| Metric | Score |
|---|---|
| `Recall@1` / `Recall@3` / `Recall@5` | `0.6111` / `0.9167` / `0.9630` |
| `MRR@5` | `0.7923` |
| `nDCG@5` | `0.8340` |
| `Faithfulness` (52/54 valid judge calls) | `0.9577` |
| `Answer Relevancy` | `0.9698` |
| `Context Precision` | `0.8731` |
| `Citation-in-Context Rate` | `0.9259` |
| `Unanswerable Refusal Rate` (6/6) | `1.0000` |
| Retrieval Latency `p50` / `p95` | `159.0 ms` / `592.9 ms` |
| End-to-End Latency `p50` / `p95` | `12.15 s` / `30.76 s` |

---

## 7. Roadmap Progress (`rag_cv_roadmap.md`)

| Phase | Status | Notes |
|---|---|---|
| **P0 — RAG from scratch** | ✅ Done | Archived in `from_scratch/` (Bag-of-Words + cosine + legal chunker) |
| **P1 — Library-backed baseline** | ✅ Done | Indexed **469 documents (27,437 chunks)** in Qdrant (`BAAI/bge-m3` FP16 CUDA), grounded answers via **Ollama `qwen2.5:7b`**, 11/11 `pytest` passing |
| **P2 — Evaluation & metrics** | ✅ Done | Built `eval/` harness + **60 verified questions** (`eval/golden_dataset.jsonl`) + `baseline-p1` report (`Recall@5=0.9630`, `MRR@5=0.7923`, `Faithfulness=0.9577`) |
| **P3 — Advanced retrieval & ablation** | ⏳ Next | Hybrid search (BM25 + Dense + RRF), `bge-reranker-v2-m3`, query rewriting, ablation table |
| **P4 — Productionization** | ⬜ Planned | FastAPI + SSE streaming, Docker Compose, Langfuse/Phoenix tracing, guardrails, GitHub Actions CI |
| **P5 — UI & deployment** | ⬜ Planned | Streamlit/Gradio UI with source scores & feedback, public demo, 2-minute walkthrough video |
| **P6 — Bonus** | ⬜ Optional | Agentic RAG (`LangGraph`), Vietnamese legal embedding fine-tuning |
