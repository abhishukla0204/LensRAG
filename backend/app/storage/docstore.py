"""SQLite Document Store keeping raw text, Markdown tables, and base64 images keyed by `asset_id`.

Mirrors the Multi-Vector Retriever pattern:
- Qdrant holds dense embeddings of concise *summaries*.
- This SQLite docstore holds the *raw* text, Markdown tables, and base64 images so
  the Vision LLM inspects actual pixels and uncorrupted tables at generation time.

For cloud deployments (e.g., Supabase Postgres), swap in a class matching the same
methods using `DATABASE_URL` and `psycopg`.
"""

from __future__ import annotations

import json
import sqlite3
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from app.schemas import DocumentRecord, RawAsset


class SQLiteDocStore:
    """Thread-safe local SQLite docstore with WAL journaling."""

    def __init__(self, db_path: Path | str) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._init_schema()

    def _init_schema(self) -> None:
        with self._lock:
            self._conn.execute("PRAGMA journal_mode=WAL;")
            self._conn.execute("PRAGMA foreign_keys=ON;")
            self._conn.executescript(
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

                CREATE TABLE IF NOT EXISTS assets (
                    asset_id TEXT PRIMARY KEY,
                    document_id TEXT NOT NULL,
                    filename TEXT NOT NULL,
                    file_type TEXT NOT NULL,
                    modality TEXT NOT NULL,
                    page_number INTEGER,
                    element_index INTEGER NOT NULL DEFAULT 0,
                    raw_content TEXT NOT NULL,
                    mime_type TEXT NOT NULL,
                    summary TEXT NOT NULL,
                    metadata_json TEXT NOT NULL DEFAULT '{}',
                    FOREIGN KEY (document_id) REFERENCES documents(document_id) ON DELETE CASCADE
                );

                CREATE INDEX IF NOT EXISTS idx_assets_doc_id ON assets(document_id);
                CREATE INDEX IF NOT EXISTS idx_assets_modality ON assets(modality);
                """
            )
            self._conn.commit()

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    def find_by_hash(self, file_hash: str) -> DocumentRecord | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM documents WHERE file_hash = ?", (file_hash,)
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

        with self._lock:
            with self._conn:
                self._conn.execute(
                    """
                    INSERT OR REPLACE INTO documents (
                        document_id, filename, file_type, file_hash, file_size_bytes,
                        page_count, text_chunks, table_chunks, image_chunks, total_chunks, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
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
                self._conn.execute(
                    "DELETE FROM assets WHERE document_id = ?", (document_id,)
                )
                self._conn.executemany(
                    """
                    INSERT INTO assets (
                        asset_id, document_id, filename, file_type, modality,
                        page_number, element_index, raw_content, mime_type, summary, metadata_json
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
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
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM documents ORDER BY created_at DESC"
            ).fetchall()
        return [self._row_to_doc(r) for r in rows]

    def get_document(self, document_id: str) -> DocumentRecord | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM documents WHERE document_id = ?", (document_id,)
            ).fetchone()
        return self._row_to_doc(row) if row else None

    def delete_document(self, document_id: str) -> bool:
        with self._lock:
            with self._conn:
                cur = self._conn.execute(
                    "DELETE FROM documents WHERE document_id = ?", (document_id,)
                )
            return cur.rowcount > 0

    def get_assets_by_ids(self, asset_ids: list[str]) -> dict[str, RawAsset]:
        if not asset_ids:
            return {}
        placeholders = ",".join("?" for _ in asset_ids)
        with self._lock:
            rows = self._conn.execute(
                f"SELECT * FROM assets WHERE asset_id IN ({placeholders})",
                asset_ids,
            ).fetchall()
        return {r["asset_id"]: self._row_to_asset(r) for r in rows}

    def get_searchable_corpus(
        self, modalities: list[str] | None = None
    ) -> list[dict[str, Any]]:
        """Return lightweight summary records used to build the BM25 keyword index."""
        with self._lock:
            if modalities:
                placeholders = ",".join("?" for _ in modalities)
                rows = self._conn.execute(
                    f"""
                    SELECT asset_id, document_id, filename, modality, page_number, summary
                    FROM assets WHERE modality IN ({placeholders})
                    """,
                    modalities,
                ).fetchall()
            else:
                rows = self._conn.execute(
                    """
                    SELECT asset_id, document_id, filename, modality, page_number, summary
                    FROM assets
                    """
                ).fetchall()
        return [dict(r) for r in rows]

    def get_modality_counts(self) -> dict[str, int]:
        with self._lock:
            doc_count = self._conn.execute("SELECT COUNT(*) FROM documents").fetchone()[0]
            rows = self._conn.execute(
                "SELECT modality, COUNT(*) AS cnt FROM assets GROUP BY modality"
            ).fetchall()
        counts = {"documents": int(doc_count), "text": 0, "table": 0, "image": 0}
        for r in rows:
            if r["modality"] in counts:
                counts[r["modality"]] = int(r["cnt"])
        counts["total_assets"] = counts["text"] + counts["table"] + counts["image"]
        return counts

    @staticmethod
    def _row_to_doc(row: sqlite3.Row) -> DocumentRecord:
        return DocumentRecord(
            document_id=row["document_id"],
            filename=row["filename"],
            file_type=row["file_type"],
            file_hash=row["file_hash"],
            file_size_bytes=row["file_size_bytes"],
            page_count=row["page_count"],
            text_chunks=row["text_chunks"],
            table_chunks=row["table_chunks"],
            image_chunks=row["image_chunks"],
            total_chunks=row["total_chunks"],
            created_at=row["created_at"],
        )

    @staticmethod
    def _row_to_asset(row: sqlite3.Row) -> RawAsset:
        return RawAsset(
            asset_id=row["asset_id"],
            document_id=row["document_id"],
            filename=row["filename"],
            file_type=row["file_type"],
            modality=row["modality"],
            page_number=row["page_number"],
            element_index=row["element_index"],
            raw_content=row["raw_content"],
            mime_type=row["mime_type"],
            summary=row["summary"],
            metadata=json.loads(row["metadata_json"] or "{}"),
        )
