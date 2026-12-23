"""Unified Neon / Supabase Postgres + `pgvector` backend (DocStore + Hybrid Vector Store).

When `DATABASE_URL` is configured (e.g., via `neon init`), this single serverless Postgres
database replaces BOTH Qdrant AND local SQLite (`docstore.db` + `checkpoints.db`):
- `documents`: ingested file metadata & SHA-256 hash for idempotent deduplication
- `assets`: raw text, Markdown tables, base64 images, summary text, and `embedding vector(N)`
  with an HNSW cosine index (`vector_cosine_ops`)
- Dense cosine similarity (`<=>`) fused with `BM25Okapi` sparse keyword search via RRF

Uses `psycopg_pool.ConnectionPool(min_size=0, ...)` so Neon can cleanly scale to zero when idle
and reconnect transparently on the next query.
"""

from __future__ import annotations

import json
import logging
import math
import threading
from datetime import datetime, timezone
from typing import Any

from pgvector import Vector
from pgvector.psycopg import register_vector
from psycopg.rows import dict_row
from psycopg_pool import ConnectionPool
from rank_bm25 import BM25Okapi

from app.config import Settings
from app.schemas import DocumentRecord, RawAsset
from app.storage.vectorstore import SearchHit, tokenize

logger = logging.getLogger(__name__)


def _configure_conn(conn) -> None:
    """Register pgvector type adapters on every pooled connection."""
    conn.autocommit = True
    register_vector(conn)


def create_postgres_pool(database_url: str, *, enable_vector: bool = True) -> ConnectionPool:
    """Create a serverless-friendly Postgres connection pool (scales to zero when idle)."""
    import time

    url = database_url.strip()
    if enable_vector:
        # Ensure the vector extension exists before pooled connections call register_vector().
        import psycopg

        last_err: Exception | None = None
        for attempt in range(1, 4):
            try:
                with psycopg.connect(url, autocommit=True) as bootstrap_conn:
                    bootstrap_conn.execute("CREATE EXTENSION IF NOT EXISTS vector;")
                last_err = None
                break
            except Exception as exc:
                last_err = exc
                logger.warning(
                    "Postgres bootstrap attempt %d/3 failed (%s); retrying...",
                    attempt,
                    exc,
                )
                time.sleep(1.5 * attempt)
        if last_err is not None:
            raise last_err

    return ConnectionPool(
        conninfo=url,
        min_size=0,
        max_size=6,
        open=True,
        timeout=30.0,
        max_idle=120.0,
        reconnect_timeout=30.0,
        configure=_configure_conn if enable_vector else None,
        # `prepare_threshold=None` ensures full compatibility with Neon's PgBouncer pooler.
        kwargs={
            "autocommit": True,
            "row_factory": dict_row,
            "prepare_threshold": None,
        },
    )


class PostgresDocStore:
    """Postgres DocStore matching `SQLiteDocStore`'s public interface."""

    def __init__(self, pool: ConnectionPool, dimensions: int = 768) -> None:
        self.pool = pool
        self.dimensions = dimensions
        self._init_schema()

    def _init_schema(self) -> None:
        with self.pool.connection() as conn:
            conn.execute("CREATE EXTENSION IF NOT EXISTS vector;")
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS documents (
                    document_id TEXT PRIMARY KEY,
                    filename TEXT NOT NULL,
                    file_type TEXT NOT NULL,
                    file_hash TEXT NOT NULL UNIQUE,
                    file_size_bytes INTEGER NOT NULL,
                    page_count INTEGER,
                    text_chunks INTEGER NOT NULL DEFAULT 0,
                    table_chunks INTEGER NOT NULL DEFAULT 0,
                    image_chunks INTEGER NOT NULL DEFAULT 0,
                    total_chunks INTEGER NOT NULL DEFAULT 0,
                    created_at TEXT NOT NULL
                );
                """
            )
            conn.execute(
                f"""
                CREATE TABLE IF NOT EXISTS assets (
                    asset_id TEXT PRIMARY KEY,
                    document_id TEXT NOT NULL REFERENCES documents(document_id) ON DELETE CASCADE,
                    filename TEXT NOT NULL,
                    file_type TEXT NOT NULL,
                    modality TEXT NOT NULL,
                    page_number INTEGER,
                    element_index INTEGER NOT NULL DEFAULT 0,
                    raw_content TEXT NOT NULL,
                    mime_type TEXT NOT NULL,
                    summary TEXT NOT NULL,
                    metadata_json TEXT NOT NULL DEFAULT '{{}}',
                    embedding vector({self.dimensions})
                );
                """
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_assets_doc_id ON assets(document_id);"
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_assets_modality ON assets(modality);"
            )
            if self.dimensions <= 2000:
                conn.execute(
                    """
                    CREATE INDEX IF NOT EXISTS idx_assets_embedding_hnsw
                    ON assets USING hnsw (embedding vector_cosine_ops);
                    """
                )

    def close(self) -> None:
        # Pool lifecycle is owned by the FastAPI lifespan / caller.
        pass

    def find_by_hash(self, file_hash: str) -> DocumentRecord | None:
        with self.pool.connection() as conn:
            row = conn.execute(
                "SELECT * FROM documents WHERE file_hash = %s", (file_hash,)
            ).fetchone()
        return self._row_to_doc(row) if row else None

    def save_document_with_assets(
        self,
        *,
        document_id: str,
        filename: str,
        file_type: str,
        file_hash: str,
        file_size_bytes: int,
        page_count: int | None,
        assets: list[RawAsset],
    ) -> DocumentRecord:
        text_count = sum(1 for a in assets if a.modality == "text")
        table_count = sum(1 for a in assets if a.modality == "table")
        image_count = sum(1 for a in assets if a.modality == "image")
        total = len(assets)
        created_at = datetime.now(timezone.utc).isoformat()

        with self.pool.connection() as conn:
            with conn.transaction():
                conn.execute(
                    """
                    INSERT INTO documents (
                        document_id, filename, file_type, file_hash, file_size_bytes,
                        page_count, text_chunks, table_chunks, image_chunks, total_chunks, created_at
                    ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
                    ON CONFLICT (document_id) DO UPDATE SET
                        filename = EXCLUDED.filename,
                        file_type = EXCLUDED.file_type,
                        file_hash = EXCLUDED.file_hash,
                        file_size_bytes = EXCLUDED.file_size_bytes,
                        page_count = EXCLUDED.page_count,
                        text_chunks = EXCLUDED.text_chunks,
                        table_chunks = EXCLUDED.table_chunks,
                        image_chunks = EXCLUDED.image_chunks,
                        total_chunks = EXCLUDED.total_chunks,
                        created_at = EXCLUDED.created_at;
                    """,
                    (
                        document_id,
                        filename,
                        file_type,
                        file_hash,
                        file_size_bytes,
                        page_count,
                        text_count,
                        table_count,
                        image_count,
                        total,
                        created_at,
                    ),
                )
                conn.execute("DELETE FROM assets WHERE document_id = %s", (document_id,))
                with conn.cursor() as cur:
                    cur.executemany(
                        """
                        INSERT INTO assets (
                            asset_id, document_id, filename, file_type, modality,
                            page_number, element_index, raw_content, mime_type, summary, metadata_json
                        ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s);
                        """,
                        [
                            (
                                a.asset_id,
                                a.document_id,
                                a.filename,
                                a.file_type,
                                a.modality,
                                a.page_number,
                                a.element_index,
                                a.raw_content,
                                a.mime_type,
                                a.summary,
                                json.dumps(a.metadata),
                            )
                            for a in assets
                        ],
                    )

        return DocumentRecord(
            document_id=document_id,
            filename=filename,
            file_type=file_type,
            file_hash=file_hash,
            file_size_bytes=file_size_bytes,
            page_count=page_count,
            text_chunks=text_count,
            table_chunks=table_count,
            image_chunks=image_count,
            total_chunks=total,
            created_at=created_at,
        )

    def list_documents(self) -> list[DocumentRecord]:
        with self.pool.connection() as conn:
            rows = conn.execute(
                "SELECT * FROM documents ORDER BY created_at DESC"
            ).fetchall()
        return [self._row_to_doc(r) for r in rows]

    def get_document(self, document_id: str) -> DocumentRecord | None:
        with self.pool.connection() as conn:
            row = conn.execute(
                "SELECT * FROM documents WHERE document_id = %s", (document_id,)
            ).fetchone()
        return self._row_to_doc(row) if row else None

    def delete_document(self, document_id: str) -> bool:
        with self.pool.connection() as conn:
            cur = conn.execute(
                "DELETE FROM documents WHERE document_id = %s", (document_id,)
            )
            return cur.rowcount > 0

    def get_assets_by_ids(self, asset_ids: list[str]) -> dict[str, RawAsset]:
        if not asset_ids:
            return {}
        with self.pool.connection() as conn:
            rows = conn.execute(
                """
                SELECT asset_id, document_id, filename, file_type, modality,
                       page_number, element_index, raw_content, mime_type, summary, metadata_json
                FROM assets WHERE asset_id = ANY(%s)
                """,
                (asset_ids,),
            ).fetchall()
        return {r["asset_id"]: self._row_to_asset(r) for r in rows}

    def get_searchable_corpus(
        self, modalities: list[str] | None = None
    ) -> list[dict[str, Any]]:
        with self.pool.connection() as conn:
            if modalities:
                rows = conn.execute(
                    """
                    SELECT asset_id, document_id, filename, modality, page_number, summary
                    FROM assets WHERE modality = ANY(%s)
                    """,
                    (modalities,),
                ).fetchall()
            else:
                rows = conn.execute(
                    """
                    SELECT asset_id, document_id, filename, modality, page_number, summary
                    FROM assets
                    """
                ).fetchall()
        return [dict(r) for r in rows]

    def get_modality_counts(self) -> dict[str, int]:
        with self.pool.connection() as conn:
            doc_count = conn.execute("SELECT COUNT(*) AS cnt FROM documents").fetchone()["cnt"]
            rows = conn.execute(
                "SELECT modality, COUNT(*) AS cnt FROM assets GROUP BY modality"
            ).fetchall()
        counts = {"documents": int(doc_count), "text": 0, "table": 0, "image": 0}
        for r in rows:
            if r["modality"] in counts:
                counts[r["modality"]] = int(r["cnt"])
        counts["total_assets"] = counts["text"] + counts["table"] + counts["image"]
        return counts

    @staticmethod
    def _row_to_doc(row: dict[str, Any]) -> DocumentRecord:
        return DocumentRecord(
            document_id=row["document_id"],
            filename=row["filename"],
            file_type=row["file_type"],
            file_hash=row["file_hash"],
            file_size_bytes=int(row["file_size_bytes"]),
            page_count=row["page_count"],
            text_chunks=int(row["text_chunks"]),
            table_chunks=int(row["table_chunks"]),
            image_chunks=int(row["image_chunks"]),
            total_chunks=int(row["total_chunks"]),
            created_at=row["created_at"],
        )

    @staticmethod
    def _row_to_asset(row: dict[str, Any]) -> RawAsset:
        return RawAsset(
            asset_id=row["asset_id"],
            document_id=row["document_id"],
            filename=row["filename"],
            file_type=row["file_type"],
            modality=row["modality"],
            page_number=row["page_number"],
            element_index=int(row["element_index"]),
            raw_content=row["raw_content"],
            mime_type=row["mime_type"],
            summary=row["summary"],
            metadata=json.loads(row["metadata_json"] or "{}"),
        )


class PgVectorStore:
    """Postgres `pgvector` + BM25 hybrid retriever matching `HybridVectorStore`'s interface."""

    def __init__(
        self,
        settings: Settings,
        pool: ConnectionPool,
        docstore: PostgresDocStore,
    ) -> None:
        self.settings = settings
        self.pool = pool
        self.docstore = docstore
        self.dimensions = settings.embedding_dimensions
        self.mode = "neon-pgvector" if "neon.tech" in settings.database_url else "pgvector"
        self._lock = threading.RLock()
        self._bm25_dirty = True
        self._bm25_docs: list[dict[str, Any]] = []
        self._bm25: BM25Okapi | None = None

    def close(self) -> None:
        pass

    def mark_bm25_dirty(self) -> None:
        with self._lock:
            self._bm25_dirty = True

    def _rebuild_bm25_if_needed(self) -> None:
        with self._lock:
            if not self._bm25_dirty:
                return
            corpus = self.docstore.get_searchable_corpus()
            self._bm25_docs = corpus
            if corpus:
                tokenized = [
                    tokenize(f"{d['filename']} {d['summary']}") or ["_empty_"]
                    for d in corpus
                ]
                bm25 = BM25Okapi(tokenized)
                num_docs = len(tokenized)
                doc_freqs: dict[str, int] = {}
                for toks in tokenized:
                    for word in set(toks):
                        doc_freqs[word] = doc_freqs.get(word, 0) + 1
                bm25.idf = {
                    word: math.log(1.0 + (num_docs - freq + 0.5) / (freq + 0.5))
                    for word, freq in doc_freqs.items()
                }
                self._bm25 = bm25
            else:
                self._bm25 = None
            self._bm25_dirty = False

    def upsert_assets(self, assets: list[RawAsset], vectors: list[list[float]]) -> None:
        if not assets:
            return
        if len(assets) != len(vectors):
            raise ValueError("assets and vectors length mismatch")

        with self.pool.connection() as conn:
            with conn.cursor() as cur:
                cur.executemany(
                    "UPDATE assets SET embedding = %s WHERE asset_id = %s",
                    [(Vector(vec), asset.asset_id) for asset, vec in zip(assets, vectors)],
                )
        self.mark_bm25_dirty()

    def delete_document(self, document_id: str) -> None:
        # Rows cascade cleanly on `DELETE FROM documents`, so just invalidate BM25.
        self.mark_bm25_dirty()

    def count(self) -> int:
        try:
            with self.pool.connection() as conn:
                row = conn.execute(
                    "SELECT COUNT(*) AS cnt FROM assets WHERE embedding IS NOT NULL"
                ).fetchone()
            return int(row["cnt"]) if row else 0
        except Exception:
            return 0

    def _dense_search(
        self,
        query_vector: list[float],
        limit: int,
        modalities: list[str] | None = None,
    ) -> list[str]:
        qv = Vector(query_vector)
        with self.pool.connection() as conn:
            if modalities:
                rows = conn.execute(
                    """
                    SELECT asset_id
                    FROM assets
                    WHERE embedding IS NOT NULL AND modality = ANY(%s)
                    ORDER BY embedding <=> %s
                    LIMIT %s
                    """,
                    (modalities, qv, limit),
                ).fetchall()
            else:
                rows = conn.execute(
                    """
                    SELECT asset_id
                    FROM assets
                    WHERE embedding IS NOT NULL
                    ORDER BY embedding <=> %s
                    LIMIT %s
                    """,
                    (qv, limit),
                ).fetchall()
        return [str(r["asset_id"]) for r in rows]

    def _sparse_search(
        self,
        query_text: str,
        limit: int,
        modalities: list[str] | None = None,
    ) -> list[str]:
        self._rebuild_bm25_if_needed()
        with self._lock:
            if not self._bm25 or not self._bm25_docs:
                return []
            tokens = tokenize(query_text)
            if not tokens:
                return []
            scores = self._bm25.get_scores(tokens)
            allowed = set(modalities) if modalities else None
            ranked = sorted(
                (
                    (idx, float(sc))
                    for idx, sc in enumerate(scores)
                    if sc > 0.0 and (allowed is None or self._bm25_docs[idx]["modality"] in allowed)
                ),
                key=lambda item: item[1],
                reverse=True,
            )
            return [str(self._bm25_docs[idx]["asset_id"]) for idx, _ in ranked[:limit]]

    def hybrid_search(
        self,
        *,
        query_text: str,
        query_vector: list[float],
        top_k: int = 6,
        use_hybrid: bool = True,
        modalities: list[str] | None = None,
        rrf_k: int = 60,
        dense_weight: float = 0.65,
        sparse_weight: float = 0.35,
    ) -> list[SearchHit]:
        candidate_k = max(top_k * 3, 15)
        dense_ids = self._dense_search(query_vector, limit=candidate_k, modalities=modalities)
        sparse_ids = (
            self._sparse_search(query_text, limit=candidate_k, modalities=modalities)
            if use_hybrid
            else []
        )

        scores: dict[str, float] = {}
        dense_ranks: dict[str, int] = {}
        sparse_ranks: dict[str, int] = {}

        for rank, aid in enumerate(dense_ids, start=1):
            dense_ranks[aid] = rank
            scores[aid] = scores.get(aid, 0.0) + dense_weight / (rrf_k + rank)

        for rank, aid in enumerate(sparse_ids, start=1):
            sparse_ranks[aid] = rank
            scores[aid] = scores.get(aid, 0.0) + sparse_weight / (rrf_k + rank)

        ordered = sorted(scores.items(), key=lambda kv: kv[1], reverse=True)[:top_k]
        return [
            SearchHit(
                asset_id=aid,
                score=round(score, 5),
                dense_rank=dense_ranks.get(aid),
                sparse_rank=sparse_ranks.get(aid),
            )
            for aid, score in ordered
        ]
