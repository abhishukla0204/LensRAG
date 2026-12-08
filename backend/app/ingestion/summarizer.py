"""Vision LLM summarization for tables, images, and user-uploaded query images."""

from __future__ import annotations

import logging

from langsmith import traceable

from app.llm import LLMServiceProtocol
from app.schemas import RawAsset

logger = logging.getLogger(__name__)

IMAGE_SUMMARY_SYSTEM = (
    "You are an indexing assistant for a Multimodal RAG search engine. "
    "Produce dense, factual descriptions optimized for both semantic vector search and exact keyword search."
)

IMAGE_SUMMARY_PROMPT = (
    "Describe this image, chart, diagram, or screenshot in detail for retrieval indexing. "
    "Include:\n"
    "1. Type of visual (bar chart, line chart, architecture diagram, table screenshot, photo, etc.).\n"
    "2. Exact title, axis labels, legend entries, labels, entities, and visible numbers/values.\n"
    "3. Key relationships, trends, comparisons, or takeaways.\n"
    "4. Any distinctive text/code/model names visible.\n"
    "Source file: {filename} (page {page})."
)

TABLE_SUMMARY_PROMPT = (
    "Summarize this Markdown table for retrieval indexing. "
    "Include column names, row entities, units, time periods, standout highs/lows/comparisons, "
    "and exact key numbers so keyword and semantic queries both match it reliably.\n"
    "Source file: {filename} (page {page}).\n\n"
    "{table_md}"
)

QUERY_IMAGE_PROMPT = (
    "Briefly describe what this user-uploaded query image shows (diagram labels, chart titles, "
    "axes, numbers, error messages, architecture blocks, or key objects) so we can search a "
    "document knowledge base for matching content."
)


@traceable(name="summarize_image_asset")
def summarize_image_asset(llm: LLMServiceProtocol, asset: RawAsset) -> str:
    prompt = IMAGE_SUMMARY_PROMPT.format(
        filename=asset.filename, page=asset.page_number or 1
    )
    summary = llm.generate_text(
        prompt,
        system_instruction=IMAGE_SUMMARY_SYSTEM,
        images=[(asset.raw_content, asset.mime_type)],
        fast=False,
        temperature=0.1,
    )
    prefix = f"[IMAGE: {asset.filename}, page {asset.page_number or 1}] "
    return prefix + summary


@traceable(name="summarize_table_asset")
def summarize_table_asset(llm: LLMServiceProtocol, asset: RawAsset) -> str:
    prompt = TABLE_SUMMARY_PROMPT.format(
        filename=asset.filename,
        page=asset.page_number or 1,
        table_md=asset.raw_content,
    )
    summary = llm.generate_text(
        prompt,
        system_instruction=IMAGE_SUMMARY_SYSTEM,
        fast=True,
        temperature=0.1,
    )
    prefix = f"[TABLE: {asset.filename}, page {asset.page_number or 1}] "
    return prefix + summary + "\n" + asset.raw_content[:1200]


@traceable(name="caption_query_image")
def caption_query_image(
    llm: LLMServiceProtocol, image_b64: str, mime_type: str = "image/png"
) -> str:
    return llm.generate_text(
        QUERY_IMAGE_PROMPT,
        images=[(image_b64, mime_type)],
        fast=False,
        temperature=0.1,
    )


def summarize_assets(llm: LLMServiceProtocol, assets: list[RawAsset]) -> list[RawAsset]:
    """Populate `.summary` on every non-text asset (tables & images)."""
    for asset in assets:
        if asset.modality == "text":
            if not asset.summary:
                asset.summary = asset.raw_content
            continue
        if asset.summary:
            continue
        try:
            if asset.modality == "table":
                asset.summary = summarize_table_asset(llm, asset)
            elif asset.modality == "image":
                asset.summary = summarize_image_asset(llm, asset)
        except Exception as exc:
            logger.exception("Summarization failed for %s (%s): %s", asset.asset_id, asset.modality, exc)
            if asset.modality == "table":
                asset.summary = f"[TABLE: {asset.filename}, p.{asset.page_number or 1}] {asset.raw_content[:1500]}"
            else:
                asset.summary = (
                    f"[IMAGE: {asset.filename}, p.{asset.page_number or 1}] "
                    "Visual asset (summary unavailable due to transient API error)."
                )
    return assets
