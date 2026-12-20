"""Unit tests for SQLite DocStore, embedded Qdrant vectorstore, and BM25 + RRF fusion."""

from __future__ import annotations

from app.llm import l2_normalize
from app.schemas import RawAsset
from app.storage.docstore import SQLiteDocStore
from app.storage.vectorstore import HybridVectorStore


def test_l2_normalize_unit_length():
    normed = l2_normalize([3.0, 4.0, 0.0])
    assert round(sum(x * x for x in normed), 6) == 1.0
    assert round(normed[0], 3) == 0.6


def test_docstore_and_hybrid_search_rrf(tmp_settings):
    docstore = SQLiteDocStore(tmp_settings.sqlite_path)
    vectorstore = HybridVectorStore(tmp_settings, docstore)
    try:
        a1 = RawAsset(
            asset_id="00000000-0000-5000-8000-000000000001",
            document_id="doc-1",
            filename="notes.md",
            file_type="md",
            modality="text",
            page_number=1,
            element_index=0,
            raw_content="Exact hyperparameter rrf_k=60 controls rank smoothing.",
            summary="Exact hyperparameter rrf_k=60 controls rank smoothing.",
        )
        a2 = RawAsset(
            asset_id="00000000-0000-5000-8000-000000000002",
            document_id="doc-1",
            filename="report.pdf",
            file_type="pdf",
            modality="image",
            page_number=1,
            element_index=0,
            raw_content="ZmFrZS1iNjQ=",
            mime_type="image/png",
            summary="Quarterly cloud revenue bar chart peaking at $84M in Q4.",
        )
        docstore.save_document_with_assets(
            document_id="doc-1",
            filename="bundle",
            file_type="pdf",
            file_hash="hash-123",
            file_size_bytes=200,
            page_count=1,
            assets=[a1, a2],
        )

        # Orthogonal unit vectors matching 128 dims
        v1 = [1.0] + [0.0] * 127
        v2 = [0.0, 1.0] + [0.0] * 126
        vectorstore.upsert_assets([a1, a2], [v1, v2])
        assert vectorstore.count() == 2

        # Keyword match on rrf_k=60 boosts a1 via BM25 even when dense vector points toward v2
        hits = vectorstore.hybrid_search(
            query_text="what is rrf_k=60 hyperparameter?",
            query_vector=v2,
            top_k=2,
            use_hybrid=True,
        )
        assert len(hits) == 2
        a1_hit = next(h for h in hits if h.asset_id == a1.asset_id)
        assert a1_hit.sparse_rank == 1

        # Naive text filter excludes image modality
        text_only = vectorstore.hybrid_search(
            query_text="revenue chart Q4",
            query_vector=v2,
            top_k=2,
            use_hybrid=False,
            modalities=["text"],
        )
        assert [h.asset_id for h in text_only] == [a1.asset_id]

        # Delete cleans both SQLite and Qdrant
        vectorstore.delete_document("doc-1")
        assert docstore.delete_document("doc-1") is True
        assert vectorstore.count() == 0
    finally:
        vectorstore.close()
        docstore.close()
