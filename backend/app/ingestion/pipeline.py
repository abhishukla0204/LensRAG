"""End-to-end idempotent ingestion pipeline orchestrating parse -> summarize -> embed -> store."""

from __future__ import annotations

import logging

from langsmith import traceable

from app.config import Settings
from app.ingestion.parsers import compute_file_hash, parse_file
from app.ingestion.summarizer import summarize_assets
from app.llm import LLMServiceProtocol
from app.schemas import IngestFileResult, RawAsset
from app.storage.docstore import SQLiteDocStore
from app.storage.vectorstore import HybridVectorStore

logger = logging.getLogger(__name__)


class IngestionPipeline:
    """Coordinates parsing, Vision LLM summarization, embedding, and dual storage."""

    def __init__(
        self,
        settings: Settings,
        llm: LLMServiceProtocol,
        docstore: SQLiteDocStore,
        vectorstore: HybridVectorStore,
    ) -> None:
        self.settings = settings
        self.llm = llm
        self.docstore = docstore
        self.vectorstore = vectorstore

    @traceable(name="ingest_file")
    def ingest_file(
        self,
        filename: str,
        file_bytes: bytes,
        *,
        overwrite: bool = False,
    ) -> IngestFileResult:
        file_hash = compute_file_hash(file_bytes)
        existing = self.docstore.find_by_hash(file_hash)
        if existing and not overwrite:
            return IngestFileResult(
                filename=filename,
                status="skipped_duplicate",
                document_id=existing.document_id,
                text_chunks=existing.text_chunks,
                table_chunks=existing.table_chunks,
                image_chunks=existing.image_chunks,
                total_chunks=existing.total_chunks,
                message="Identical file already indexed (SHA-256 hash match).",
            )

        doc_id, file_type, page_count, assets = parse_file(
            filename,
            file_bytes,
            chunk_size=self.settings.chunk_size,
            chunk_overlap=self.settings.chunk_overlap,
            max_image_width=self.settings.max_image_width,
            min_extracted_image_px=self.settings.min_extracted_image_px,
        )

        if not assets:
            return IngestFileResult(
                filename=filename,
                status="error",
                document_id=doc_id,
                message="No readable text, tables, or images were found in this file.",
            )

        # Summarize tables and images (Option 3: Summary-Indexed Multi-Vector Retriever)
        assets = summarize_assets(self.llm, assets)

        # Compute embeddings: native multimodal (gemini-embedding-2) or summary text (gemini-embedding-001)
        vectors = self._embed_assets(assets)

        # Save raw content to DocStore and summary vectors to Qdrant
        record = self.docstore.save_document_with_assets(
            document_id=doc_id,
            filename=filename,
            file_type=file_type,
            file_hash=file_hash,
            file_size_bytes=len(file_bytes),
            page_count=page_count,
            assets=assets,
        )
        self.vectorstore.upsert_assets(assets, vectors)

        return IngestFileResult(
            filename=filename,
            status="ingested",
            document_id=record.document_id,
            text_chunks=record.text_chunks,
            table_chunks=record.table_chunks,
            image_chunks=record.image_chunks,
            total_chunks=record.total_chunks,
            message=f"Indexed {record.total_chunks} assets ({record.text_chunks} text, {record.table_chunks} table, {record.image_chunks} image).",
        )

    def _embed_assets(self, assets: list[RawAsset]) -> list[list[float]]:
        if self.settings.embedding_model == "gemini-embedding-2":
            import base64

            vectors: list[list[float]] = []
            for asset in assets:
                if asset.modality == "image":
                    vectors.append(
                        self.llm.embed_image(
                            base64.b64decode(asset.raw_content),
                            asset.mime_type,
                            caption_hint=asset.summary[:400],
                        )
                    )
                else:
                    vectors.append(
                        self.llm.embed_documents(
                            [asset.summary], titles=[f"{asset.filename} p.{asset.page_number or 1}"]
                        )[0]
                    )
            return vectors

        # Summary-indexed mode (Option 3): embed all text chunks + table/image summaries together
        texts = [a.summary for a in assets]
        titles = [f"{a.filename} p.{a.page_number or 1}" for a in assets]
        return self.llm.embed_documents(texts, titles=titles)

    def delete_document(self, document_id: str) -> bool:
        self.vectorstore.delete_document(document_id)
        return self.docstore.delete_document(document_id)
