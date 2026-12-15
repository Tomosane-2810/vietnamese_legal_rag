# Vietnamese Legal RAG Assistant

Hệ thống **Retrieval-Augmented Generation (RAG)** hỏi đáp văn bản pháp luật tiếng Việt thuộc lĩnh vực **Doanh nghiệp**, có trích dẫn nguồn chi tiết đến từng số hiệu văn bản, Điều và Khoản.

Dự án được xây dựng theo lộ trình tại [`rag_cv_roadmap.md`](rag_cv_roadmap.md): giữ lại phiên bản **P0 tự viết từ đầu** để chứng minh nền tảng, đồng thời phát triển phiên bản **P1 Baseline** sử dụng các thư viện thực tế (`BAAI/bge-m3`, `Qdrant`, `pydantic-settings`, `langchain-text-splitters`, và LLM qua API/local).

---

## 1. Phạm vi dữ liệu

- **Nguồn:** Bộ dữ liệu văn bản pháp luật tiếng Việt (`vohuutridung/vietnamese-legal-documents`), được lọc riêng theo lĩnh vực **Doanh nghiệp** bằng các script trong `scripts/`.
- **Quy mô:** **469 văn bản pháp luật** (Luật, Nghị định, Thông tư, Quyết định...) lưu tại `data/doanh_nghiep_corpus.jsonl`.
- **Metadata đi kèm mỗi văn bản:** `id`, `document_number` (số hiệu), `title`, `url`, `legal_type` (loại văn bản), `legal_sectors`, `issuing_authority` (cơ quan ban hành), `issuance_date` (ngày ban hành), `year` (năm), `content` (nội dung Markdown).

---

## 2. Kiến trúc hệ thống (P1 Baseline)

```mermaid
flowchart LR
    A["data/doanh_nghiep_corpus.jsonl\n(469 văn bản luật)"] --> B["Legal Chunker\nChương -> Mục -> Điều -> Khoản\n+ RecursiveCharacterTextSplitter"]
    B --> C["Embedding Model\nBAAI/bge-m3 (1024-dim)\nsentence-transformers"]
    C --> D["Qdrant Vector Store\n(Local disk: qdrant_storage/)\nCosine + Metadata Filter"]
    Q["Câu hỏi người dùng"] --> C
    C --> D
    D -->|"Top-k chunks + citation"| E["Prompt Grounding\n+ LLM (Gemini / OpenAI / Ollama)"]
    E --> F["Câu trả lời kèm trích dẫn\n[Số hiệu, Điều, Khoản]"]
```

---

## 3. Những gì đã được triển khai

### 3.1. Lưu trữ bản P0 tự viết (`from_scratch/`)
Toàn bộ code tự viết ban đầu (không dùng vector DB hay embedding model pretrained) được tách riêng vào thư mục `from_scratch/` để đối chiếu và làm bằng chứng hiểu bản chất từng bước của RAG:
- `from_scratch/rag/loader.py`: đọc file JSONL/text.
- `from_scratch/rag/chunker.py` & `from_scratch/rag/legal_chunker.py`: chunk theo từ và chunk theo cấu trúc văn bản luật.
- `from_scratch/rag/embedder.py`: tokenize + vector hóa Bag-of-Words chuẩn hóa L2 bằng `numpy`.
- `from_scratch/rag/retriever.py`: tính cosine similarity và xếp hạng top-k.
- `from_scratch/rag/generator.py`: tạo prompt và `mock_llm`.
- `from_scratch/main.py`: pipeline chạy thử trên 3 văn bản đầu tiên trong `data/doanh_nghiep_corpus.jsonl`.

### 3.2. Pipeline P1 với thư viện thật (`src/legal_rag/`)

| Thành phần | File triển khai | Vai trò & Lý do lựa chọn |
|---|---|---|
| **Configuration** | `src/legal_rag/config.py`, `config.yaml`, `.env.example` | Dùng `pydantic-settings` + `PyYAML` tách bạch cấu hình không nhạy cảm (`config.yaml`) và API key bí mật (`.env`), không hard-code tham số. |
| **Loader** | `src/legal_rag/ingestion/loader.py` | Chuẩn hóa dữ liệu JSONL thành dataclass `LegalDocument` với đầy đủ metadata pháp lý. |
| **Legal Chunker** | `src/legal_rag/ingestion/chunker.py` | Kết hợp **tách theo cấu trúc luật Việt Nam** (`Chương -> Mục -> Điều -> Khoản` kèm breadcrumb ngữ cảnh ở đầu chunk) và **`RecursiveCharacterTextSplitter`** (khi một khoản hoặc văn bản không chia Điều vượt quá `fallback_chunk_size`), giúp giữ nguyên ngữ nghĩa điều luật thay vì cắt ngang câu. Mỗi chunk có `chunk_id` xác định (UUID5) và nhãn trích dẫn chuẩn `[Số hiệu, Điều, Khoản]`. |
| **Embedder** | `src/legal_rag/embedding/bge.py` | Dùng `BAAI/bge-m3` qua `sentence-transformers` (hỗ trợ đa ngôn ngữ và tiếng Việt rất tốt, tự động dùng GPU CUDA nếu có hoặc fallback CPU). |
| **Vector Store** | `src/legal_rag/retrieval/qdrant_store.py` | Lưu vector và metadata payload vào **Qdrant** (mặc định chạy local lưu xuống `qdrant_storage/`, có thể chuyển sang remote Qdrant Cloud qua `config.yaml`). Hỗ trợ lọc metadata theo `--legal-type` và `--year` ngay ở bước truy xuất. |
| **Prompts & LLM** | `src/legal_rag/generation/prompts.py`, `src/legal_rag/generation/llm.py` | Ép LLM chỉ trả lời dựa trên ngữ cảnh được truy xuất, trích dẫn đúng `[Số hiệu, Điều, Khoản]`, và từ chối nếu thiếu căn cứ. Hỗ trợ 4 chế độ provider: `gemini`, `openai`, `ollama` (local) và `none` (chỉ kiểm tra retrieval, không cần API key). |
| **CLI Entrypoints** | `ingest.py`, `query.py` | Hai lệnh tách biệt cho pha **Indexing** (`ingest.py`) và pha **Query/Hỏi đáp** (`query.py` hỗ trợ hỏi 1 câu hoặc chế độ tương tác REPL). |

---

## 4. Cấu trúc thư mục dự án

```text
vietnamese_legal_rag/
├── config.yaml                 # Cấu hình model, chunking, Qdrant, LLM
├── .env.example                # Mẫu biến môi trường cho API keys
├── pyproject.toml              # Khai báo package & dependencies
├── ingest.py                   # CLI index văn bản vào Qdrant
├── query.py                    # CLI truy vấn & sinh câu trả lời có trích dẫn
├── rag_cv_roadmap.md           # Lộ trình xây dựng dự án P0 -> P6
├── README.md
├── from_scratch/               # P0: Bản RAG tự viết bằng NumPy & Bag-of-Words
│   ├── main.py
│   └── rag/
├── src/legal_rag/              # P1: Package RAG dùng thư viện thật
│   ├── config.py
│   ├── ingestion/              # loader.py, chunker.py
│   ├── embedding/              # bge.py (BAAI/bge-m3)
│   ├── retrieval/              # qdrant_store.py
│   └── generation/             # prompts.py, llm.py
├── scripts/                    # Script tải và lọc dữ liệu từ Hugging Face
│   ├── explore_metadata.py
│   └── fetch_content.py
└── data/                       # Dữ liệu JSONL & Parquet (ignored trong git)
```

---

## 5. Hướng dẫn cài đặt và sử dụng

### Bước 1: Tạo môi trường ảo & cài đặt dependencies
```powershell
# Tạo & kích hoạt môi trường ảo tách biệt hoàn toàn với Python global
python -m venv .venv
.venv\Scripts\Activate.ps1

# Cài PyTorch hỗ trợ CUDA (khuyến nghị nếu máy có GPU NVIDIA)
pip install torch --index-url https://download.pytorch.org/whl/cu124

# Cài đặt toàn bộ dependencies và package ở chế độ editable
pip install -e .
```
*(Nếu máy chỉ chạy CPU, có thể bỏ qua bước cài `torch --index-url ...` và chạy thẳng `pip install -e .`.)*

### Bước 2: Cấu hình LLM (mặc định dùng Ollama local)
Mặc định `config.yaml` đang cấu hình chạy **Ollama local** với model `qwen2.5:7b` (không cần API key):
```bash
ollama pull qwen2.5:7b
```
Nếu muốn chuyển sang API cloud (`gemini` hoặc `openai`), sao chép `.env.example` thành `.env`, điền `GEMINI_API_KEY` / `OPENAI_API_KEY` và chỉnh `llm.provider` trong `config.yaml` (hoặc truyền `--provider none` để chỉ kiểm tra retrieval).

### Bước 3: Chạy thử bản P0 tự viết (tùy chọn)
```bash
python from_scratch/main.py
```

### Bước 4: Index dữ liệu vào Qdrant (`ingest.py`)
Thử nghiệm nhanh trên 5 văn bản đầu tiên trước khi index toàn bộ 469 văn bản:
```bash
python ingest.py --limit 5 --recreate
```
Khi đã kiểm tra ổn, chạy index toàn bộ 469 văn bản:
```bash
python ingest.py --recreate
```
*(Lần chạy đầu sẽ tự tải trọng số `BAAI/bge-m3` từ Hugging Face về cache máy của bạn.)*

### Bước 5: Đặt câu hỏi (`query.py`)
Hỏi một câu cụ thể (kèm hiển thị các chunk ngữ cảnh và điểm cosine):
```bash
python query.py "Thủ tục tuyên bố doanh nghiệp phá sản được quy định như thế nào?" --show-context
```

Chạy ở chế độ chỉ kiểm tra retrieval (không cần API key LLM):
```bash
python query.py "Thủ tục tuyên bố doanh nghiệp phá sản được quy định như thế nào?" --provider none --top-k 3 --show-context
```

Lọc theo loại văn bản hoặc năm ban hành:
```bash
python query.py "Quyền và nghĩa vụ của quản tài viên là gì?" --legal-type "Nghị định" --year 2026
```

Mở chế độ hỏi đáp tương tác (nhập từng câu hỏi trong terminal):
```bash
python query.py
```

---

## 6. Tiến độ theo lộ trình (`rag_cv_roadmap.md`)

| Giai đoạn | Trạng thái | Ghi chú |
|---|---|---|
| **P0 — RAG từ đầu** | ✅ Hoàn thành | Lưu tại `from_scratch/` (Bag-of-Words + cosine + legal chunker) |
| **P1 — Baseline thư viện thật** | ✅ Hoàn thành | Đã index đủ **469 văn bản (27.437 chunk)** vào Qdrant (`BAAI/bge-m3` FP16 CUDA), sinh câu trả lời qua **Ollama `qwen2.5:7b`**, 5/5 `pytest` passed |
| **P2 — Đánh giá & Metric** | ⏳ Tiếp theo | Tạo golden dataset 50–100 câu hỏi + `eval/run_eval.py` (`Recall@k`, `MRR`, `nDCG@k`, `RAGAS`) |
| **P3 — Retrieval nâng cao + Ablation** | ⬜ Chưa làm | Hybrid search (BM25 + Dense + RRF), `bge-reranker-v2-m3`, query rewriting |
| **P4 — Production hóa** | ⬜ Chưa làm | FastAPI + SSE streaming, Docker Compose, Langfuse/Phoenix, `pytest`, GitHub Actions CI |
| **P5 — UI + Deploy** | ⬜ Chưa làm | Streamlit/Gradio UI, deploy demo, video 2 phút |
| **P6 — Điểm cộng** | ⬜ Tùy chọn | Agentic RAG (`LangGraph`), fine-tune embedding tiếng Việt |
