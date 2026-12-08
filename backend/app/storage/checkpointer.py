"""Persistent LangGraph checkpointer (Neon/Supabase Postgres when `DATABASE_URL` set, else SQLite)."""

from __future__ import annotations

import logging
import sqlite3
from pathlib import Path
from typing import Any

from langgraph.checkpoint.sqlite import SqliteSaver

from app.config import Settings

logger = logging.getLogger(__name__)


def build_checkpointer(
    settings: Settings,
    pg_pool: Any | None = None,
) -> tuple[Any, sqlite3.Connection | None]:
    """Create a persistent checkpointer so multi-turn threads survive restarts.

    When `DATABASE_URL` is configured (e.g., Neon Postgres), uses `PostgresSaver`
    sharing the app's connection pool (so Neon can scale to zero when idle).
    Otherwise uses local SQLite (`checkpoints.db`).
    """
    # Check keys in Postgres checkpointer too: prefer unpooled URL for DDL/migrations if present
    raw_url = settings.database_url.strip()
    if raw_url:
        try:
            from langgraph.checkpoint.postgres import PostgresSaver

            if pg_pool is not None:
                saver = PostgresSaver(pg_pool)
                saver.setup()
                logger.info("Using PostgresSaver checkpointer (shared pool).")
                return saver, None

            import psycopg

            conn = psycopg.connect(raw_url, autocommit=True, prepare_threshold=None)
            saver = PostgresSaver(conn)
            saver.setup()
            logger.info("Using PostgresSaver checkpointer.")
            return saver, conn  # type: ignore[return-value]
        except Exception as exc:
            logger.warning(
                "PostgresSaver initialization failed (%s); falling back to SQLiteSaver.",
                exc,
            )

    ckpt_path: Path = settings.checkpoint_path
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(ckpt_path), check_same_thread=False)
    saver = SqliteSaver(conn)
    saver.setup()
    return saver, conn
