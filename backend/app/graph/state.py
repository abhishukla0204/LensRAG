"""Explicit LangGraph state schema for the Multimodal Agentic RAG pipeline."""

from __future__ import annotations

from typing import Any, Literal, TypedDict


class MultimodalRAGState(TypedDict, total=False):
    """State passed between every LangGraph node and persisted by the checkpointer.

    Matches the brainstormed Summary-Indexed Multi-Vector CRAG design with
    traceability metadata for UI rendering and LangSmith debugging.
    """

    # User input
    question: str
    query_image_b64: str | None
    query_image_mime: str | None
    query_image_caption: str | None
    mode: Literal["agentic_multimodal", "naive_text"]
    top_k: int

    # Prior multi-turn dialogue (text-only for compact checkpoints)
    chat_history: list[dict[str, str]]

    # Retrieval state
    search_query: str
    retrieved_texts: list[dict[str, Any]]      # Raw text & Markdown tables + citation metadata
    retrieved_images_b64: list[dict[str, Any]] # Raw base64 images + page/filename metadata

    # CRAG grading & self-correction state
    context_relevant: bool
    context_score: float
    grade_reason: str
    retries: int

    # Optional web search fallback
    used_web_fallback: bool
    web_results: list[dict[str, str]]

    # Generation & groundedness check
    answer: str
    grounded: bool
    grounded_score: float
    grounded_issues: str
    grounded_retries: int

    # Observability trace (one entry per node execution in this turn)
    trace: list[dict[str, Any]]
