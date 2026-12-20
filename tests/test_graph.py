"""Unit tests for the cyclic LangGraph CRAG workflow (rewrite + groundedness loops)."""

from __future__ import annotations

from app.graph.workflow import build_rag_graph
from app.ingestion.pipeline import IngestionPipeline
from app.storage.checkpointer import build_checkpointer
from app.storage.docstore import SQLiteDocStore
from app.storage.vectorstore import HybridVectorStore
from tests.conftest import FakeLLMService


def _seed(tmp_settings, llm: FakeLLMService, sample_pdf_bytes: bytes):
    docstore = SQLiteDocStore(tmp_settings.sqlite_path)
    vectorstore = HybridVectorStore(tmp_settings, docstore)
    pipeline = IngestionPipeline(tmp_settings, llm, docstore, vectorstore)
    res = pipeline.ingest_file("report.pdf", sample_pdf_bytes)
    assert res.status == "ingested"
    return docstore, vectorstore


def test_crag_triggers_rewrite_and_groundedness_retry(tmp_settings, sample_pdf_bytes: bytes):
    llm = FakeLLMService(dims=128, fail_first_grade=True, fail_first_grounded=True)
    docstore, vectorstore = _seed(tmp_settings, llm, sample_pdf_bytes)
    checkpointer, ckpt_conn = build_checkpointer(tmp_settings)
    try:
        graph = build_rag_graph(tmp_settings, llm, docstore, vectorstore, checkpointer=checkpointer)
        result = graph.invoke(
            {
                "question": "What was Q4 revenue in the chart?",
                "mode": "agentic_multimodal",
                "top_k": 5,
                "trace": [],
            },
            config={"configurable": {"thread_id": "t-crag"}},
        )
        assert result["retries"] == 1
        assert llm.rewrite_calls == 1
        assert llm.grade_calls == 2
        assert llm.grounded_calls == 2
        assert llm.generate_calls == 2
        assert result["grounded"] is True
        assert result["retrieved_images_b64"]
        assert llm.last_images_count >= 1

        node_names = [step["node"] for step in result["trace"]]
        assert "rewrite_query" in node_names
        assert node_names.count("retrieve") == 2
        assert node_names.count("generate") == 2
    finally:
        vectorstore.close()
        docstore.close()
        if ckpt_conn is not None:
            ckpt_conn.close()


def test_query_image_is_captioned_and_forwarded_to_vlm(tmp_settings, sample_pdf_bytes: bytes, sample_png_bytes: bytes):
    import base64

    llm = FakeLLMService(dims=128)
    docstore, vectorstore = _seed(tmp_settings, llm, sample_pdf_bytes)
    try:
        graph = build_rag_graph(tmp_settings, llm, docstore, vectorstore, checkpointer=None)
        result = graph.invoke(
            {
                "question": "Where is this diagram explained?",
                "query_image_b64": base64.b64encode(sample_png_bytes).decode("utf-8"),
                "query_image_mime": "image/png",
                "mode": "agentic_multimodal",
                "top_k": 4,
                "trace": [],
            }
        )
        assert llm.caption_calls == 1
        assert result["query_image_caption"]
        assert llm.last_images_count >= 2  # query image + retrieved image
    finally:
        vectorstore.close()
        docstore.close()
