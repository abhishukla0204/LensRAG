"""Hybrid Retriever combining Qdrant dense cosine vectors + BM25 sparse search via RRF.

Supports:
- Local embedded Qdrant (`QDRANT_PATH=./data/qdrant`) — zero Docker/cloud needed locally.
- Remote Qdrant Cloud / Docker (`QDRANT_URL=...`, optional `QDRANT_API_KEY`).
"""

from __future__ import annotations

import logging
import math
import re
import threading
from dataclasses import dataclass
from typing import Any

from qdrant_client import QdrantClient
from qdrant_client.models import (
    Distance,
    FieldCondition,
    Filter,
    MatchAny,
    MatchValue,
    PointStruct,
    VectorParams,
)
from rank_bm25 import BM25Okapi

from app.config import Settings
from app.schemas import RawAsset
from app.storage.docstore import SQLiteDocStore

logger = logging.getLogger(__name__)

_TOKEN_RE = re.compile(r"[a-z0-9][a-z0-9._%+-]*")


def tokenize(text: str) -> list[str]:
    """Lowercase tokenizer preserving metrics, model names, versions, and percentages."""
    return _TOKEN_RE.findall((text or "").lower())


@dataclass
class SearchHit:
    asset_id: str
    score: float
    dense_rank: int | None = None
    sparse_rank: int | None = None


class HybridVectorStore:
    """Qdrant vector store paired with an auto-synced BM25 index and RRF fusion."""

    def __init__(self, settings: Settings, docstore: SQLiteDocStore) -> None:
        self.settings = settings
        self.docstore = docstore
        self.collection_name = settings.qdrant_collection
        self.dimensions = settings.embedding_dimensions
        self._lock = threading.RLock()

        if settings.qdrant_url.strip():
            self.mode = "cloud" if "cloud.qdrant.io" in settings.qdrant_url else "server"
            self.client = QdrantClient(
                url=settings.qdrant_url.strip(),
                api_key=settings.qdrant_api_key.strip() or None,
                timeout=30,
            )
        else:
            self.mode = "local"
            qdrant_dir = settings.qdrant_dir
            qdrant_dir.mkdir(parents=True, exist_ok=True)
            self.client = QdrantClient(path=str(qdrant_dir))

        self._ensure_collection()
        self._bm25_dirty = True
        self._bm25_docs: list[dict[str, Any]] = []
        self._bm25: BM25Okapi | None = None

    def _ensure_collection(self) -> None:
        if self.client.collection_exists(self.collection_name):
            info = self.client.get_collection(self.collection_name)
            vec_cfg = info.config.params.vectors
            existing_size = getattr(vec_cfg, "size", None)
            if existing_size is not None and existing_size != self.dimensions:
                raise RuntimeError(
                    f"Qdrant collection '{self.collection_name}' has dimension {existing_size}, "
                    f"but EMBEDDING_DIMENSIONS={self.dimensions}. Reset the collection or match the dimension."
                )
            return
        self.client.create_collection(
            collection_name=self.collection_name,
            vectors_config=VectorParams(size=self.dimensions, distance=Distance.COSINE),
        )

    def close(self) -> None:
        try:
            self.client.close()
        except Exception:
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
                # Standard Lucene non-negative IDF prevents log(1)=0 when N=2 and df=1
                # (so exact keyword matches still work cleanly on small 1-2 doc corpora).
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

        points = [
            PointStruct(
                id=asset.asset_id,
                vector=vec,
                payload={
                    "asset_id": asset.asset_id,
                    "document_id": asset.document_id,
                    "filename": asset.filename,
                    "modality": asset.modality,
                    "page_number": asset.page_number,
                    "element_index": asset.element_index,
                    "summary_preview": asset.summary[:300],
                },
            )
            for asset, vec in zip(assets, vectors)
        ]
        self.client.upsert(collection_name=self.collection_name, points=points, wait=True)
        self.mark_bm25_dirty()

    def delete_document(self, document_id: str) -> None:
        self.client.delete(
            collection_name=self.collection_name,
            points_selector=Filter(
                must=[FieldCondition(key="document_id", match=MatchValue(value=document_id))]
            ),
            wait=True,
        )
        self.mark_bm25_dirty()

    def count(self) -> int:
        try:
            return int(self.client.count(collection_name=self.collection_name, exact=True).count)
        except Exception:
            return 0

    def _dense_search(
        self,
        query_vector: list[float],
        limit: int,
        modalities: list[str] | None = None,
    ) -> list[str]:
        query_filter = None
        if modalities:
            query_filter = Filter(
                must=[FieldCondition(key="modality", match=MatchAny(any=modalities))]
            )

        # qdrant-client >= 1.12 exposes `query_points`; fallback kept for clarity.
        result = self.client.query_points(
            collection_name=self.collection_name,
            query=query_vector,
            query_filter=query_filter,
            limit=limit,
            with_payload=True,
        )
        return [str(pt.id) for pt in result.points]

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
        """Fuse Qdrant dense search and BM25 sparse search using Reciprocal Rank Fusion."""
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
