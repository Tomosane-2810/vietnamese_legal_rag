# Lộ trình build dự án RAG cho CV AI Engineer

> [!NOTE]
> Trên CV, đừng viết là "RAG model". RAG là một **hệ thống** (retrieval + LLM), không phải một model. Hãy ghi là *"RAG system"* hoặc *"RAG pipeline"*. Người phỏng vấn sẽ để ý chi tiết này.

## Nhà tuyển dụng thực sự muốn thấy gì

Hầu như ai cũng có một demo "chat với PDF" dựng bằng LangChain. Thứ làm bạn nổi bật là bằng chứng bạn làm được những việc sau:

| Năng lực | Bằng chứng trong repo |
|---|---|
| Hiểu bản chất, không chỉ gọi thư viện | Bản RAG tự viết từ đầu (bạn đã có `ez_rag`) |
| **Đo lường** chất lượng | Bộ dữ liệu đánh giá + bảng metric |
| Cải tiến dựa trên số liệu | Bảng ablation: baseline → hybrid → rerank |
| Kỹ năng engineering | API, Docker, test, CI, logging |
| Đưa sản phẩm ra chạy thật | Link demo đang chạy + video |

**Gợi ý chọn domain:** chọn dữ liệu **tiếng Việt** thuộc một lĩnh vực cụ thể, ví dụ hỏi đáp văn bản pháp luật (Luật Lao động, Luật Giao thông), quy chế đào tạo của trường bạn, hoặc tài liệu kỹ thuật/sản phẩm. Domain cụ thể + tiếng Việt sẽ khác biệt hơn nhiều so với một bản "chat với PDF" chung chung.

---

## Tổng quan các giai đoạn (~8–10 tuần nếu làm bán thời gian)

```mermaid
flowchart LR
    P0["P0: RAG từ đầu (xong)"] --> P1["P1: Baseline với thư viện thật"]
    P1 --> P2["P2: Đánh giá và metric"]
    P2 --> P3["P3: Retrieval nâng cao"]
    P3 --> P4["P4: Production hóa"]
    P4 --> P5["P5: UI và deploy"]
    P5 --> P6["P6: Điểm cộng (tùy chọn)"]
```

---

## P0 — RAG từ đầu ✅ (đã xong)
Bạn đã có: loader → chunker → embedder (Bag-of-Words) → retriever (cosine) → generator.
**Giữ lại** trong repo, đặt tên `from_scratch/`. Đây là bằng chứng bạn hiểu từng bước bên dưới thư viện.

---

## P1 — Baseline với thư viện thật (tuần 1–2)

**Mục tiêu:** một pipeline chạy end-to-end trên dữ liệu thật, có trích dẫn nguồn.

| Module | Thay bằng |
|---|---|
| `loader.py` | `pymupdf4llm` hoặc `docling` (PDF → Markdown), lưu metadata: `source`, `page` |
| `chunker.py` | `RecursiveCharacterTextSplitter` (có tính theo token) |
| `embedder.py` | `sentence-transformers` + `BAAI/bge-m3` (tốt cho tiếng Việt) |
| `retriever.py` | `Qdrant` (chạy local) hoặc `Chroma` |
| `generator.py` | Gemini / OpenAI qua API, hoặc `Ollama` chạy local; prompt bắt buộc **trích dẫn** `[source, page]` |

**Đầu ra:**
- [ ] Script `ingest.py` để index tài liệu, `query.py` để đặt câu hỏi
- [ ] Câu trả lời có kèm nguồn trích dẫn
- [ ] Cấu hình nằm trong `config.yaml` / `.env` (dùng `pydantic-settings`), không hard-code

---

## P2 — Đánh giá trước khi tối ưu (tuần 3) ⭐ quan trọng nhất

> [!IMPORTANT]
> Đây là phần **phân biệt AI Engineer với người làm theo tutorial**. Không có metric thì mọi câu như "đã cải thiện độ chính xác" trên CV đều không có cơ sở.

**Việc cần làm:**
1. Tạo **golden dataset** gồm 50–100 cặp `(câu hỏi, câu trả lời chuẩn, chunk/trang liên quan)`. Có thể cho LLM sinh nháp, nhưng **phải tự kiểm tra lại bằng tay**.
2. Đánh giá **retrieval**: `Recall@k`, `MRR`, `nDCG@k` (tự viết, chỉ khoảng 30 dòng code).
3. Đánh giá **generation**: dùng `ragas` hoặc `deepeval` để đo `faithfulness`, `answer_relevancy`, `context_precision`.
4. Script `eval/run_eval.py` xuất báo cáo ra `eval/reports/*.json` và bảng Markdown.

**Đầu ra:** số liệu **baseline** của P1, ví dụ `Recall@5 = 0.62`, `Faithfulness = 0.78`.

---

## P3 — Retrieval nâng cao + ablation (tuần 4–5)

Mỗi kỹ thuật là **một thí nghiệm**, chạy lại `run_eval.py` sau mỗi thay đổi:

| # | Kỹ thuật | Thư viện |
|---|---|---|
| 1 | So sánh chunking (kích thước 256/512/1024, chia theo heading Markdown) | `langchain-text-splitters`, `chonkie` |
| 2 | **Hybrid search**: BM25 + dense, gộp kết quả bằng Reciprocal Rank Fusion | `rank-bm25` / sparse vector của Qdrant |
| 3 | **Reranker**: lấy top-20 rồi rerank xuống top-5 | `bge-reranker-v2-m3` (`FlagEmbedding` / `rerankers`) |
| 4 | Biến đổi câu hỏi: query rewriting / HyDE / multi-query | gọi LLM |
| 5 | Lọc theo metadata (văn bản luật, chương, năm…) | Qdrant filter |

**Đầu ra — bảng ablation trong README** (đây là "vũ khí" khi phỏng vấn):

| Cấu hình | Recall@5 | MRR | Faithfulness | Độ trễ p95 |
|---|---|---|---|---|
| Baseline dense | … | … | … | … |
| + Hybrid BM25 | … | … | … | … |
| + Reranker | … | … | … | … |
| + Query rewrite | … | … | … | … |

---

## P4 — Production hóa (tuần 6–7)

- [ ] **FastAPI**: `POST /ingest`, `POST /query` (stream bằng SSE), `GET /health`
- [ ] **Docker Compose**: `api` + `qdrant` (+ `ollama` nếu chạy local)
- [ ] **Observability**: tracing bằng `Langfuse` hoặc `Arize Phoenix` (ghi lại latency, token, chi phí cho từng request)
- [ ] **Cache**: cache embedding + cache câu trả lời theo câu hỏi
- [ ] **Guardrails**: từ chối khi không đủ ngữ cảnh ("không tìm thấy trong tài liệu"), chống prompt injection cơ bản
- [ ] **Test**: `pytest` cho chunker/retriever + một bài test eval chạy trên tập dữ liệu nhỏ
- [ ] **CI**: GitHub Actions chạy `ruff` + `pytest` (+ eval tập nhỏ, fail nếu metric giảm)

**Cấu trúc repo mục tiêu:**
```text
ez_rag/
├── from_scratch/            # P0: bản tự viết để học
├── src/ez_rag/
│   ├── ingestion/           # loaders, chunkers
│   ├── embedding/
│   ├── retrieval/           # dense, bm25, hybrid, reranker
│   ├── generation/          # prompts, llm client
│   ├── api/                 # FastAPI
│   └── config.py
├── eval/                    # golden dataset, run_eval.py, reports/
├── tests/
├── ui/
├── docker-compose.yml
├── pyproject.toml
└── README.md
```

---

## P5 — UI + deploy (tuần 8)

- [ ] UI bằng `Streamlit` hoặc `Gradio`: khung chat, hiển thị **chunk nguồn kèm điểm số**, nút 👍/👎 lưu feedback
- [ ] Deploy: Hugging Face Spaces (miễn phí) hoặc Google Cloud Run / Render
- [ ] **README chất lượng cao**: sơ đồ kiến trúc, GIF demo, bảng ablation, hướng dẫn chạy bằng 1 lệnh, phần "Bài học rút ra"
- [ ] Video demo 2 phút (Loom/YouTube), gắn link vào CV

---

## P6 — Điểm cộng để nổi bật (chọn 1–2)

| Hướng | Thể hiện được gì |
|---|---|
| **Agentic RAG** với `LangGraph` (tự quyết định có cần truy xuất thêm, tự kiểm tra câu trả lời) | Kỹ năng thiết kế agent, đang rất được tuyển |
| **Fine-tune embedding** cho domain tiếng Việt (`sentence-transformers` + hard negatives) | Kỹ năng ML thực thụ, chứ không chỉ gọi API |
| **GraphRAG / LightRAG** | Hiểu các kiến trúc mới |
| **Multimodal RAG** (bảng biểu, hình ảnh trong PDF) | Xử lý được dữ liệu phức tạp |
| So sánh **chi phí/độ trễ** giữa LLM local và LLM qua API | Tư duy production, cân nhắc trade-off |

---

## Mẫu bullet cho CV

> [!WARNING]
> Chỉ điền **số liệu bạn thực sự đo được** ở P2/P3. Người phỏng vấn sẽ hỏi bạn đo bằng cách nào.

**Vietnamese Legal RAG Assistant** — *Python, Qdrant, bge-m3, FastAPI, Docker, LangGraph* · [GitHub] · [Demo]
- Xây dựng hệ thống RAG end-to-end hỏi đáp văn bản pháp luật tiếng Việt trên **[N] tài liệu / [M] chunk**, câu trả lời có trích dẫn nguồn đến từng điều luật.
- Thiết kế bộ đánh giá gồm **[100] câu hỏi** được gán nhãn tay; đo `Recall@k`, `MRR` và `faithfulness` (RAGAS) để mọi thay đổi đều dựa trên số liệu.
- Tăng **Recall@5 từ [0.62] lên [0.85]** nhờ hybrid search (BM25 + dense, RRF) và cross-encoder reranker; giảm tỉ lệ hallucination **[X]%**.
- Đóng gói thành dịch vụ FastAPI có streaming, chạy bằng Docker Compose, tracing bằng Langfuse; CI với GitHub Actions tự chạy test + eval hồi quy; độ trễ p95 **[Y]s**.

---

## Chuẩn bị phỏng vấn (bạn phải trả lời được)

1. Vì sao chọn chunk size đó? Overlap dùng để làm gì?
2. Dense, sparse và hybrid search khác nhau thế nào? RRF hoạt động ra sao?
3. Bi-encoder khác cross-encoder (reranker) như thế nào? Vì sao không dùng reranker cho toàn bộ kho?
4. Bạn tạo golden dataset thế nào? Làm sao tránh bias khi để LLM tự sinh câu hỏi?
5. Faithfulness và answer relevancy khác nhau ra sao? LLM-as-judge có những hạn chế gì?
6. Xử lý thế nào khi câu trả lời không có trong tài liệu? Còn prompt injection nằm trong tài liệu?
7. Nếu mở rộng lên 10 triệu chunk thì sẽ thay đổi những gì (HNSW, quantization, sharding)?
8. Khi nào nên fine-tune thay vì dùng RAG?

> [!TIP]
> Commit thường xuyên và đều đặn, mỗi giai đoạn một PR/tag (`v0.1-baseline`, `v0.2-eval`, `v0.3-hybrid`…). Lịch sử commit rõ ràng cũng là một bằng chứng năng lực.
