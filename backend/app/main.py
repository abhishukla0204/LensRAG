"""FastAPI application exposing Multimodal Agentic RAG endpoints and built React UI."""

from __future__ import annotations

import logging
import time
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from app.config import PROJECT_ROOT, Settings, get_settings
from app.graph.workflow import build_rag_graph
from app.ingestion.parsers import SUPPORTED_EXTENSIONS, resize_and_encode_image
from app.ingestion.pipeline import IngestionPipeline
from app.llm import GeminiLLMService, LLMServiceProtocol
from app.schemas import (
    DocumentRecord,
    IngestFileResult,
    IngestResponse,
    PipelineMode,
    QueryResponse,
    RetrievedEvidence,
    StatsResponse,
    ThreadHistoryResponse,
    ThreadMessage,
    TraceStep,
    WebResult,
)
from app.storage.checkpointer import build_checkpointer
from app.storage.docstore import SQLiteDocStore
from app.storage.vectorstore import HybridVectorStore

logger = logging.getLogger(__name__)
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
)


def create_app(
    *,
    settings: Settings | None = None,
    llm_service: LLMServiceProtocol | None = None,
) -> FastAPI:
    """Application factory supporting dependency overrides for clean automated testing."""
    cfg = settings or get_settings()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        pg_pool = None
        if cfg.database_url.strip():
            from app.storage.postgres import (
                PgVectorStore,
                PostgresDocStore,
                create_postgres_pool,
            )

            pg_pool = create_postgres_pool(cfg.database_url, enable_vector=True)
            docstore = PostgresDocStore(pg_pool, dimensions=cfg.embedding_dimensions)
            vectorstore = PgVectorStore(cfg, pg_pool, docstore)
            checkpointer, ckpt_conn = build_checkpointer(cfg, pg_pool=pg_pool)
        else:
            docstore = SQLiteDocStore(cfg.sqlite_path)
            vectorstore = HybridVectorStore(cfg, docstore)
            checkpointer, ckpt_conn = build_checkpointer(cfg)

        llm = llm_service or GeminiLLMService(cfg)
        pipeline = IngestionPipeline(cfg, llm, docstore, vectorstore)
        graph = build_rag_graph(cfg, llm, docstore, vectorstore, checkpointer=checkpointer)

        app.state.settings = cfg
        app.state.docstore = docstore
        app.state.vectorstore = vectorstore
        app.state.checkpointer = checkpointer
        app.state.llm = llm
        app.state.pipeline = pipeline
        app.state.graph = graph

        logger.info(
            "Multimodal Agentic RAG ready | store=%s | model=%s | embed=%s (%dd)",
            vectorstore.mode,
            cfg.gemini_model,
            cfg.embedding_model,
            cfg.embedding_dimensions,
        )
        try:
            yield
        finally:
            vectorstore.close()
            docstore.close()
            if ckpt_conn is not None:
                ckpt_conn.close()
            if pg_pool is not None:
                pg_pool.close()

    app = FastAPI(
        title="LensRAG — Multimodal Agentic RAG API",
        description=(
            "Summary-Indexed Multi-Vector Retriever (Qdrant + BM25 RRF + SQLite DocStore) "
            "orchestrated with a cyclic LangGraph Corrective RAG workflow."
        ),
        version="1.0.0",
        lifespan=lifespan,
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=cfg.cors_origin_list,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @app.get("/health")
    def health() -> dict[str, Any]:
        return {
            "status": "ok",
            "api_key_configured": cfg.has_gemini_key,
            "qdrant_mode": app.state.vectorstore.mode,
            "embedding_model": cfg.embedding_model,
            "generation_model": cfg.gemini_model,
        }

    @app.get("/stats", response_model=StatsResponse)
    def stats() -> StatsResponse:
        counts = app.state.docstore.get_modality_counts()
        return StatsResponse(
            document_count=counts["documents"],
            asset_count=counts["total_assets"],
            text_chunks=counts["text"],
            table_chunks=counts["table"],
            image_chunks=counts["image"],
            vector_count=app.state.vectorstore.count(),
            embedding_mode=cfg.embedding_mode,
            embedding_model=cfg.embedding_model,
            embedding_dimensions=cfg.embedding_dimensions,
            generation_model=cfg.gemini_model,
            fast_model=cfg.gemini_fast_model,
            qdrant_mode=app.state.vectorstore.mode,
            hybrid_search_enabled=cfg.enable_hybrid_search,
            groundedness_check_enabled=cfg.enable_groundedness_check,
            web_fallback_enabled=cfg.enable_web_fallback,
            langsmith_enabled=bool(cfg.langsmith_tracing and cfg.langsmith_api_key.strip()),
            api_key_configured=cfg.has_gemini_key,
        )

    @app.get("/documents", response_model=list[DocumentRecord])
    def list_documents() -> list[DocumentRecord]:
        return app.state.docstore.list_documents()

    @app.delete("/documents/{document_id}")
    def delete_document(document_id: str) -> dict[str, Any]:
        deleted = app.state.pipeline.delete_document(document_id)
        if not deleted:
            raise HTTPException(status_code=404, detail="Document not found.")
        return {"deleted": True, "document_id": document_id}

    @app.post("/ingest", response_model=IngestResponse)
    async def ingest(
        files: list[UploadFile] = File(...),
        overwrite: bool = Form(False),
    ) -> IngestResponse:
        if not files:
            raise HTTPException(status_code=400, detail="Upload at least one file.")

        max_bytes = cfg.max_upload_size_mb * 1024 * 1024
        results: list[IngestFileResult] = []
        total_chunks = 0

        for upload in files:
            filename = upload.filename or "uploaded_file"
            ext = Path(filename).suffix.lower()
            if ext not in SUPPORTED_EXTENSIONS:
                results.append(
                    IngestFileResult(
                        filename=filename,
                        status="error",
                        message=f"Unsupported file type '{ext}'. Allowed: {', '.join(sorted(SUPPORTED_EXTENSIONS))}",
                    )
                )
                continue

            data = await upload.read()
            if len(data) > max_bytes:
                results.append(
                    IngestFileResult(
                        filename=filename,
                        status="error",
                        message=f"File exceeds {cfg.max_upload_size_mb} MB limit.",
                    )
                )
                continue

            try:
                res = app.state.pipeline.ingest_file(filename, data, overwrite=overwrite)
                if res.status == "ingested":
                    total_chunks += res.total_chunks
                results.append(res)
            except Exception as exc:
                logger.exception("Ingestion failed for %s", filename)
                results.append(
                    IngestFileResult(
                        filename=filename,
                        status="error",
                        message=str(exc),
                    )
                )

        return IngestResponse(results=results, total_ingested_chunks=total_chunks)

    @app.post("/query", response_model=QueryResponse)
    async def query(
        question: str = Form(...),
        thread_id: str | None = Form(None),
        mode: PipelineMode = Form("agentic_multimodal"),
        top_k: int | None = Form(None),
        image: UploadFile | None = File(None),
    ) -> QueryResponse:
        clean_q = question.strip()
        if not clean_q:
            raise HTTPException(status_code=400, detail="Question cannot be empty.")

        tid = (thread_id or "").strip() or str(uuid.uuid4())
        query_image_b64: str | None = None
        query_image_mime: str | None = None

        if image is not None and image.filename:
            img_bytes = await image.read()
            if img_bytes:
                try:
                    query_image_b64, query_image_mime, _, _ = resize_and_encode_image(
                        img_bytes, max_width=cfg.max_image_width
                    )
                except Exception as exc:
                    raise HTTPException(
                        status_code=400, detail=f"Invalid query image: {exc}"
                    ) from exc

        t0 = time.perf_counter()
        input_state: dict[str, Any] = {
            "question": clean_q,
            "query_image_b64": query_image_b64,
            "query_image_mime": query_image_mime,
            "query_image_caption": None,
            "mode": mode,
            "top_k": top_k or cfg.top_k,
            "trace": [],
        }

        try:
            result = app.state.graph.invoke(
                input_state,
                config={"configurable": {"thread_id": tid}},
            )
        except RuntimeError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc
        except Exception as exc:
            logger.exception("Query pipeline failed")
            raise HTTPException(status_code=500, detail=f"Query failed: {exc}") from exc

        latency_ms = int((time.perf_counter() - t0) * 1000)
        return QueryResponse(
            answer=result.get("answer", ""),
            thread_id=tid,
            mode=mode,
            search_query=result.get("search_query", clean_q),
            query_image_caption=result.get("query_image_caption"),
            context_relevant=bool(result.get("context_relevant", True)),
            context_score=float(result.get("context_score", 0.0)),
            grounded=bool(result.get("grounded", True)),
            grounded_score=float(result.get("grounded_score", 1.0)),
            retrieval_retries=int(result.get("retries", 0)),
            grounded_retries=max(
                0,
                int(result.get("grounded_retries", 0))
                - (1 if not result.get("grounded", True) else 0),
            ),
            used_web_fallback=bool(result.get("used_web_fallback", False)),
            retrieved_texts=[
                RetrievedEvidence(**item) for item in (result.get("retrieved_texts") or [])
            ],
            retrieved_images_b64=[
                RetrievedEvidence(**item)
                for item in (result.get("retrieved_images_b64") or [])
            ],
            web_results=[WebResult(**w) for w in (result.get("web_results") or [])],
            trace=[TraceStep(**t) for t in (result.get("trace") or [])],
            latency_ms=latency_ms,
        )

    @app.get("/threads/{thread_id}", response_model=ThreadHistoryResponse)
    def get_thread(thread_id: str) -> ThreadHistoryResponse:
        try:
            snapshot = app.state.graph.get_state(
                {"configurable": {"thread_id": thread_id}}
            )
            values = snapshot.values if snapshot else {}
        except Exception:
            values = {}

        raw_history = values.get("chat_history") or []
        messages = [
            ThreadMessage(role=m["role"], content=m["content"])
            for m in raw_history
            if m.get("role") in {"user", "assistant"}
        ]
        return ThreadHistoryResponse(thread_id=thread_id, messages=messages)

    # Serve built React SPA when present (single-container Docker / HF Spaces / Render)
    frontend_dist = PROJECT_ROOT / "frontend" / "dist"
    if frontend_dist.exists():
        assets_dir = frontend_dist / "assets"
        if assets_dir.exists():
            app.mount("/assets", StaticFiles(directory=str(assets_dir)), name="assets")

        @app.get("/{full_path:path}")
        def serve_spa(full_path: str):
            requested = (frontend_dist / full_path).resolve()
            if full_path and requested.is_file() and str(requested).startswith(str(frontend_dist.resolve())):
                return FileResponse(str(requested))
            return FileResponse(str(frontend_dist / "index.html"))

    return app


app = create_app()
