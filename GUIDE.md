# Complete Walkthrough & Interview Guide — LensRAG

This guide walks you through **how the entire project works**, file by file, why every design decision matches the brainstorming session, and how to explain it confidently in AI/ML interviews.

---

## 1. Mental Model: Why Not Standard "Chat with PDF"?

Standard RAG breaks on real-world documents in three ways:
1. **Text-only chunking destroys tables** (columns scatter across chunk boundaries).
2. **Charts, diagrams, and photos are completely ignored** by text parsers.
3. **Rigid linear chains** (`retrieve -> generate`) return hallucinated answers whenever the first retrieval misses an exact metric or jargon term.

LensRAG solves all three using:
- **Summary-Indexed Multi-Vector Retrieval** (index searchable text *summaries*, retrieve *raw* tables and image pixels).
- **Hybrid Search** (dense semantic vectors + BM25 exact keywords fused with Reciprocal Rank Fusion).
- **Cyclic Corrective RAG (CRAG)** built in **LangGraph** (grade → rewrite → retry → cite → audit groundedness).

---

## 2. Project Map (Every File Explained)

### Backend (`backend/app/`)
| File | What It Does | Key Concept to Mention in Interviews |
| --- | --- | --- |
| `config.py` | Loads all settings from `.env` via Pydantic Settings (`GEMINI_MODEL`, `EMBEDDING_MODEL`, `QDRANT_PATH`/`URL`, `LANGSMITH_TRACING`, etc.). | Single-source 12-factor config; zero hardcoded secrets; swap local ↔ cloud with env vars. |
| `schemas.py` | Defines strict API schemas AND flat Pydantic schemas (`ContextGrade`, `RewrittenQuery`, `GroundednessGrade`, `EvalJudgeScore`) for structured LLM outputs. | Prevents brittle regex parsing of LLM grader decisions. |
| `llm.py` | Wraps the current `google-genai` SDK (`client.interactions.create` + `client.models.embed_content`) with retry/backoff, L2 normalization for `gemini-embedding-001` at 768d, optional `gemini-embedding-2` support, and optional Groq JSON offloading. | Modern SDK usage, MRL dimension normalization rule, rate-limit resilience. |
| `ingestion/parsers.py` | CPU-only parser using **PyMuPDF** + **Pillow**. Splits PDFs into narrative text (excluding table bboxes so text isn't duplicated), Markdown tables, deduplicated embedded images, and rendered vector-chart pages! | Layout-aware parsing without heavy GPU OCR models (slim Docker image). |
| `ingestion/summarizer.py` | Calls the Vision LLM (`gemini-helium`) to generate dense searchable descriptions of images/charts, and `gemini-3.5-flash-lite` to summarize Markdown tables. Also captions user-uploaded query images. | Summary-indexed pattern: rich keywords + semantic semantics for visuals. |
| `ingestion/pipeline.py` | Computes SHA-256 hash for idempotent deduplication, runs parse → summarize → embed → save to SQLite DocStore + Qdrant Vector DB. | Safe re-uploads without burning embedding quota or duplicating chunks. |
| `storage/docstore.py` | Thread-safe SQLite store (WAL mode, FK cascade) holding raw text, Markdown tables, and base64 images keyed by `asset_id`. | Decouples searchable index from raw multimodal payloads (swappable to Supabase Postgres). |
| `storage/vectorstore.py` | Wraps Qdrant (local embedded folder OR Qdrant Cloud URL) + `BM25Okapi` index synced from DocStore, fused via **Reciprocal Rank Fusion (RRF)**. | Exact metrics (`rrf_k=60`, `74.5%`, `p95`) survive alongside semantic matches. |
| `storage/postgres.py` | Unified **Neon/Supabase Postgres + `pgvector`** backend (`PostgresDocStore` + `PgVectorStore` with HNSW cosine index + BM25 RRF + `min_size=0` pool for scale-to-zero). Automatically active whenever `DATABASE_URL` is set! | Replaces Qdrant + SQLite with ONE free serverless Postgres DB (no credit card). |
| `storage/checkpointer.py` | Persists LangGraph thread state in Neon/Supabase Postgres (`PostgresSaver`) when `DATABASE_URL` is set, or local SQLite (`checkpoints.db`) otherwise. | Multi-turn memory survives container restarts. |
| `graph/state.py` | Explicit `MultimodalRAGState` TypedDict passed between nodes. | Clean, inspectable LangSmith traces & interview explanations. |
| `graph/nodes.py` | Implements `prepare_query`, `retrieve`, `grade_context`, `rewrite_query`, `web_search`, `generate`, and `check_groundedness`. | Every node logs timing & decisions into `trace` for the UI and LangSmith. |
| `graph/workflow.py` | Wires the cyclic `StateGraph` with conditional edges (`route_after_grade`, `route_after_groundedness`). | Moves from a fixed DAG chain to a self-correcting cyclic agent. |
| `main.py` | FastAPI app with lifespan resource cleanup, CORS, `/health`, `/stats`, `/documents`, `/ingest`, `/query`, `/threads/{id}`, and static serving of `frontend/dist`. | Single-container simplicity OR decoupled API + Vercel UI. |

### Frontend (`frontend/src/`)
- `Sidebar.tsx`: Drag-and-drop multi-file uploader, corpus cards with modality badge counts, delete action, live telemetry footer.
- `ChatPanel.tsx`: Mode switch (**Agentic Multimodal** vs **Naive Text**), Top-K slider, query image attach/paste, Markdown answer viewer, inline execution metrics.
- `TraceBar.tsx`: Renders exact LangGraph node path (green=ok, amber=retry/rewrite, violet=web fallback, gray=skipped) with millisecond timings.
- `EvidenceDrawer.tsx`: Visual Proof drawer rendering raw retrieved base64 images (click to zoom), formatted Markdown tables, raw text chunks, web hits, and RRF/dense/BM25 ranks.

### Evaluation & Tooling
- `scripts/create_sample_docs.py`: Generates a realistic 2-page PDF (prose + table + embedded bar chart), a standalone architecture PNG, and a Markdown engineering notes file.
- `eval/golden_dataset.json`: 12 multimodal evaluation questions covering text lookup, BM25 exact keywords, table reading, chart reading, diagram reasoning, cross-modal synthesis, and rewrite/policy checks.
- `eval/run_eval.py`: Runs the exact same questions against **Naive Text-Only RAG** vs **Multimodal Hybrid + CRAG**, saves `eval/results/latest_report.md` and raw JSON.
- `tests/`: Fully offline pytest suite using `FakeLLMService` (runs in seconds without API keys!).

---

## 3. Recommended First Run (Step-by-Step)

1. Get a free API key at **https://aistudio.google.com/apikey**.
2. Copy `.env.example` → `.env` and paste `GEMINI_API_KEY=...`.
3. Generate sample docs (`python scripts/create_sample_docs.py` — already done if you ran the setup!).
4. Start the backend:
   ```bash
   .\.venv\Scripts\uvicorn.exe app.main:app --app-dir backend --reload --port 8000
   ```
5. Start the frontend in another terminal:
   ```bash
   cd frontend
   npm run dev
   ```
6. Open **http://localhost:5173**, drag all 3 files from `data/sample_docs/` into the left panel.
7. Ask the starter prompt **"Which quarter had the highest revenue in the chart, and how does it compare with Q1?"**:
   - First in **Naive Text** mode → watch it miss the bar chart pixels!
   - Then in **Agentic Multimodal** mode → watch it retrieve the raw PNG bar chart, display it in the **Visual Proof** drawer on the right, and cite `[q4_cloud_report.pdf, p.1, Fig 1]` with `$84M` vs `$42M` (+100%)!
8. Try **uploading `data/sample_docs/lensrag_architecture.png` as a query image** with the question *"Explain the feedback loops shown in this diagram"* — you'll watch `prepare_query` caption it and `generate` inspect the pixels directly!
9. Turn on **LangSmith tracing** (optional, free 5,000 traces/month):
   - Sign up at https://smith.langchain.com, create an API key.
   - Set `LANGSMITH_TRACING=true` and `LANGSMITH_API_KEY=lsv2_...` in `.env`, restart backend, and watch every LangGraph node + latency appear in LangSmith!
10. Run `python eval/run_eval.py` to generate your real side-by-side resume metrics!

---

## 4. Strong Resume Bullet Points (Template)

Fill in the real numbers from your `eval/results/latest_report.md`:
- *Engineered a Multimodal Agentic RAG system (**FastAPI, LangGraph, Qdrant, PyMuPDF, Gemini API**) using the Summary-Indexed Multi-Vector Retriever pattern to parse, summarize, and retrieve across PDF text, Markdown tables, charts, and standalone images.*
- *Implemented hybrid **dense + BM25 search with Reciprocal Rank Fusion (RRF)** and a cyclic **CRAG self-correction graph** (structured JSON grading, query rewriting, optional web fallback, and groundedness auditing) with persistent checkpointing.*
- *Built a reproducible evaluation harness measuring **Recall@6**, **Faithfulness**, and **Answer Relevance**, improving multimodal chart/table QA accuracy from **XX%** (naive text RAG) to **YY%** (hybrid CRAG), traced end-to-end in **LangSmith**.*
- *Containerized with a multi-stage CPU-only **Docker** image, **GitHub Actions CI** (`pytest` + Vite build + Docker build), and a **React/TypeScript Visual Proof UI** deployed on $0/month free tiers.*

---

## 5. High-Probability Interview Questions & Answers

1. **Why Summary-Indexed Multi-Vector Retriever instead of embedding raw images only?**
   - Summarizing charts/tables with a Vision LLM puts dense semantic text *and* exact numbers/labels into the same index so both **Qdrant dense search** AND **BM25 keyword search** work seamlessly—and debugging in LangSmith is readable text instead of opaque vectors. Meanwhile, the raw pixels stay in DocStore so the Vision LLM sees the actual chart at generation time. (And the codebase also includes an optional `EMBEDDING_MODEL=gemini-embedding-2` toggle if you want native multimodal embeddings.)
2. **Why Hybrid Search (Dense + BM25 + RRF)?**
   - Dense embeddings capture paraphrases and concepts, while BM25 nails exact identifiers (`rrf_k=60`, `99.98%`, model names, error codes). RRF combines rank positions robustly without needing fragile score normalization across cosine similarity and unbounded BM25 scores.
3. **Why did you manually L2-normalize `gemini-embedding-001` at 768 dims?**
   - Per Gemini API docs, `gemini-embedding-001` vectors below 3,072 dimensions (Matryoshka truncation) are not auto-normalized, whereas cosine/dot-product search quality expects unit vectors. `gemini-embedding-2` auto-normalizes smaller dimensions.
4. **How do you prevent infinite loops in your cyclic LangGraph?**
   - Explicit retry counters in `MultimodalRAGState`: `MAX_RETRIEVAL_RETRIES=1` and `MAX_GROUNDED_RETRIES=1`. Conditional edges deterministically exit to `web_search` or `generate` / `END` once capped.
5. **How would you scale this from SQLite to production?**
   - Swap `QDRANT_PATH` → `QDRANT_URL` (Qdrant Cloud or clustered Qdrant), swap SQLite DocStore & `SqliteSaver` → Supabase/RDS Postgres (`DATABASE_URL`), store raw image binaries in S3/R2 object storage (keeping presigned URLs in Postgres instead of base64 blobs), and run ingestion asynchronously via a queue worker (Celery/SQS) so large PDFs don't block HTTP requests.
