<div align="center">
  <img src="logo/logo-without-name.png" alt="LensRAG logo" width="130" />

  <h1>LensRAG — Multimodal Agentic RAG Workbench</h1>

  <p>
    <a href="https://github.com/abhishukla0204/LensRAG/actions"><img src="https://img.shields.io/badge/CI-pytest%20%2B%20vite%20%2B%20docker-22d3ee?style=flat-square" alt="CI" /></a>
    <img src="https://img.shields.io/badge/Orchestration-LangGraph%20CRAG-34d399?style=flat-square" alt="LangGraph CRAG" />
    <img src="https://img.shields.io/badge/LLM%20%26%20Embeddings-Gemini%20API%20(Free%20Tier)-a78bfa?style=flat-square" alt="Gemini API" />
    <img src="https://img.shields.io/badge/Vector%20DB-Neon%20pgvector%20%2F%20Qdrant%20%2B%20BM25-fbbf24?style=flat-square" alt="Neon pgvector / Qdrant" />
  </p>
</div>

A production-structured **Multimodal Corrective RAG (CRAG)** system over **PDFs (text + tables + charts/figures), plain text/Markdown, CSVs, and standalone images**. Built around the **Summary-Indexed Multi-Vector Retriever** pattern, **Hybrid Dense + BM25 RRF retrieval**, a **cyclic LangGraph self-correction graph**, persistent SQLite/Postgres checkpointing, optional **LangSmith tracing**, and a polished **React + TypeScript Visual Proof UI**—all runnable locally or on **$0/month free tiers**.

> Looking for a beginner-friendly walkthrough of every component and interview talking points? Read **[GUIDE.md](GUIDE.md)**.  
> Ready to ship? Follow **[DEPLOYMENT.md](DEPLOYMENT.md)** (Docker, Hugging Face Spaces, Render, Vercel + Qdrant Cloud + Supabase, and AWS Free Tier).

---

## Architecture

```mermaid
flowchart TD
    subgraph Ingest["Ingestion Pipeline (CPU-Only + Vision API)"]
        F["Uploaded Files\n(.pdf, .txt, .md, .csv, .png, .jpg, .webp)"] --> P["Layout-Aware Parser\nPyMuPDF + Pillow"]
        P --> T["Text Chunks\n(RecursiveCharacterTextSplitter)"]
        P --> TB["Structured Markdown Tables\n(PDF find_tables / CSV)"]
        P --> IM["Images, Charts & Vector Pages\n(resized <= 1024px, base64)"]
        TB --> S["Vision / Table Summarizer\n(gemini-helium / gemini-3.5-flash-lite)"]
        IM --> S
        T --> E["Embed Summaries\n(gemini-embedding-001, 768d L2-norm)"]
        S --> E
        E --> Q[("Qdrant Vector DB\n(Dense Cosine)")]
        T --> D[("DocStore\n(SQLite / Postgres)\nRaw Text, Tables, b64 Images")]
        TB --> D
        IM --> D
        S --> BM["BM25Okapi Sparse Index"]
    end

    subgraph Agent["Cyclic LangGraph CRAG Workflow"]
        UQ["User Question\n(+ Optional Query Image)"] --> PQ["prepare_query\n(Caption Query Image if present)"]
        PQ --> R["retrieve\n(Qdrant Dense + BM25 -> RRF k=60\n+ Hydrate Raw Assets from DocStore)"]
        R --> G{"grade_context\n(Structured JSON Relevance)"}
        G -->|"relevant (score >= 0.45)"| GEN["generate\n(gemini-helium Vision LLM:\nRaw Images + Tables + Text + Citations)"]
        G -->|"irrelevant & retries < 1"| RW["rewrite_query\n(Keyword-Optimized Query)"]
        RW --> R
        G -->|"irrelevant & web fallback ON"| WS["web_search\n(Tavily / DuckDuckGo)"]
        WS --> GEN
        GEN --> CG{"check_groundedness\n(Audit Claims & Numbers)"}
        CG -->|"grounded (score >= 0.65)"| OUT["Answer + Inline Citations\n+ Visual Proof + Agent Trace"]
        CG -->|"unsupported & retries <= 1"| GEN
    end

    Q -.-> R
    BM -.-> R
    D -.-> R
```

---

## Key Features

- **Summary-Indexed Multi-Vector Retrieval:** Embeds concise Vision LLM descriptions of charts/diagrams/tables (`gemini-embedding-001`, 768-dim, manually L2-normalized), while keeping the **raw Markdown tables and raw base64 images** in the DocStore so the Vision LLM inspects actual pixels at answer time.
- **Unified Neon / Supabase Postgres + `pgvector` (Zero-Card Cloud Persistence):** Set `DATABASE_URL` (e.g., via `neon init`) to store documents, raw tables/images, HNSW `pgvector` embeddings (`vector_cosine_ops`), and LangGraph checkpoints in **one** serverless Postgres DB—replacing Qdrant Cloud + SQLite automatically. Leave `DATABASE_URL` blank to run locally on SQLite + embedded Qdrant (`QDRANT_PATH=./data/qdrant`).
- **Optional Native Multimodal Mode:** Switch `EMBEDDING_MODEL=gemini-embedding-2` and `EMBEDDING_MODE=native` to embed images and text directly into a unified multimodal vector space.
- **Hybrid Search (Dense + BM25 + RRF):** Combines Qdrant cosine similarity (`0.65`) with BM25Okapi keyword search (`0.35`, `rrf_k=60`) so exact metrics, hyperparameter names, and figure numbers aren't missed.
- **Cyclic Self-Correction (LangGraph):** Includes query-image augmentation, structured-JSON CRAG grading, automatic query rewriting (max 1 retry), optional Tavily/DuckDuckGo web fallback, and a post-generation groundedness/hallucination audit loop.
- **Persistent Multi-Turn Memory:** SQLite-backed LangGraph checkpointer (`checkpoints.db`) preserves conversation threads across container restarts (swappable to Postgres via `DATABASE_URL`).
- **Live Visual Proof Workbench:** React + Vite UI renders exact retrieved figures (click-to-zoom lightbox), Markdown tables, RRF/dense/BM25 ranks, the LangGraph execution trace, and a live **Agentic Multimodal vs Naive Text** toggle for side-by-side demos.
- **Reproducible Evaluation Harness:** `eval/run_eval.py` runs `eval/golden_dataset.json` against both `naive_text` and `agentic_multimodal` pipelines and prints Recall@K, keyword hit rate, LLM-judged Faithfulness, and Answer Relevance.

---

## Quick Start (Local — Zero Docker Needed)

### 1. Configure Environment
```bash
cp .env.example .env
```
Add your free-tier Google AI Studio API key (`GEMINI_API_KEY`) from [Google AI Studio](https://aistudio.google.com/apikey).

### 2. Run Backend + Sample Docs
```bash
python -m venv .venv
# Windows PowerShell:
.\.venv\Scripts\Activate.ps1
# macOS / Linux:
source .venv/bin/activate

pip install -r backend/requirements.txt
python scripts/create_sample_docs.py   # generates data/sample_docs/

uvicorn app.main:app --app-dir backend --reload --port 8000
```

### 3. Run Frontend (Separate Terminal)
```bash
cd frontend
npm install
npm run dev
```
Open **http://localhost:5173** and upload the 3 files inside `data/sample_docs/` (`q4_cloud_report.pdf`, `lensrag_architecture.png`, `retrieval_notes.md`).

### 4. Or Run One-Command Docker Stack (App + Qdrant Server)
```bash
docker compose up --build
```
Open **http://localhost:8000** (FastAPI serves both the API and the built React UI).

---

## Evaluation & Tests

Run the **offline** automated test suite (parsers, SQLite docstore, Qdrant + BM25 RRF, LangGraph retry loops, FastAPI lifecycle):
```bash
pytest
```

Run the **live** head-to-head multimodal evaluation (requires `GEMINI_API_KEY` in `.env`):
```bash
python scripts/create_sample_docs.py
python eval/run_eval.py
```
This writes a side-by-side Markdown comparison table to `eval/results/latest_report.md` and raw JSON logs to `eval/results/`. Paste your measured numbers into this README for recruiters!

---

## API Reference

| Endpoint | Method | Description |
| --- | --- | --- |
| `/health` | `GET` | Liveness check + configured model/Qdrant mode |
| `/stats` | `GET` | Corpus modality counts, vector count, active flags |
| `/documents` | `GET` | List indexed documents with text/table/image chunk counts |
| `/documents/{document_id}` | `DELETE` | Remove document + raw assets from DocStore and Qdrant |
| `/ingest` | `POST` | Multipart upload (`.pdf`, `.txt`, `.md`, `.csv`, `.png`, `.jpg`, `.webp`) |
| `/query` | `POST` | Form query (`question`, optional `thread_id`, `mode`, `top_k`, optional query `image`) |
| `/threads/{thread_id}` | `GET` | Fetch persistent multi-turn chat history from checkpointer |

Interactive Swagger docs: **http://localhost:8000/docs**.
