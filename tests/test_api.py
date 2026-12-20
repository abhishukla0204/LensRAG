"""Integration tests for FastAPI endpoints using TestClient and FakeLLMService."""

from __future__ import annotations

from fastapi.testclient import TestClient

from app.main import create_app
from tests.conftest import FakeLLMService


def test_full_api_lifecycle(tmp_settings, sample_pdf_bytes: bytes, sample_png_bytes: bytes):
    fake_llm = FakeLLMService(dims=128)
    app = create_app(settings=tmp_settings, llm_service=fake_llm)

    with TestClient(app) as client:
        # 1. Health & Stats
        assert client.get("/health").status_code == 200
        st = client.get("/stats").json()
        assert st["document_count"] == 0

        # 2. Ingest PDF + standalone PNG
        resp = client.post(
            "/ingest",
            files=[
                ("files", ("report.pdf", sample_pdf_bytes, "application/pdf")),
                ("files", ("diagram.png", sample_png_bytes, "image/png")),
            ],
        )
        assert resp.status_code == 200
        body = resp.json()
        assert len(body["results"]) == 2
        assert all(r["status"] == "ingested" for r in body["results"])
        pdf_doc_id = body["results"][0]["document_id"]

        # 3. Duplicate upload skipped by SHA-256 hash
        dup = client.post(
            "/ingest",
            files=[("files", ("report_copy.pdf", sample_pdf_bytes, "application/pdf"))],
        )
        assert dup.json()["results"][0]["status"] == "skipped_duplicate"

        # 4. Query with optional image attachment
        q = client.post(
            "/query",
            data={
                "question": "What was Q4 revenue in the chart?",
                "thread_id": "api-thread-1",
                "mode": "agentic_multimodal",
                "top_k": "5",
            },
            files={"image": ("q.png", sample_png_bytes, "image/png")},
        )
        assert q.status_code == 200
        q_body = q.json()
        assert q_body["thread_id"] == "api-thread-1"
        assert "$84M" in q_body["answer"]
        assert len(q_body["retrieved_images_b64"]) >= 1
        assert len(q_body["trace"]) >= 4

        # 5. Thread history persists in SQLite checkpointer
        hist = client.get("/threads/api-thread-1")
        assert hist.status_code == 200
        assert len(hist.json()["messages"]) == 2

        # 6. List and delete document
        docs = client.get("/documents").json()
        assert len(docs) == 2
        assert client.delete(f"/documents/{pdf_doc_id}").status_code == 200
        assert len(client.get("/documents").json()) == 1
