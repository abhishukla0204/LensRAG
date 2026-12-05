"""Pydantic models for API requests/responses and structured LLM outputs."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field

Modality = Literal["text", "table", "image"]
PipelineMode = Literal["agentic_multimodal", "naive_text"]


# ---------- Structured LLM outputs (flat schemas for strict JSON Schema output) ----------


class ContextGrade(BaseModel):
    """Structured output returned by the CRAG context grader node."""

    relevant: bool = Field(
        description="True if the retrieved evidence is sufficient and relevant to answer the question."
    )
    score: float = Field(
        ge=0.0,
        le=1.0,
        description="Relevance score between 0.0 (completely irrelevant) and 1.0 (fully answers question).",
    )
    reason: str = Field(
        description="Brief one-sentence explanation of why the context passed or failed grading."
    )


class RewrittenQuery(BaseModel):
    """Structured output returned by the query rewriter node."""

    query: str = Field(
        description="Improved, keyword-rich search query optimized for hybrid vector + BM25 retrieval."
    )
    rationale: str = Field(
        description="Brief explanation of what changed from the original query."
    )


class GroundednessGrade(BaseModel):
    """Structured output returned by the hallucination/groundedness checker."""

    grounded: bool = Field(
        description="True if every factual claim and number in the answer is supported by retrieved context or web results."
    )
    score: float = Field(
        ge=0.0,
        le=1.0,
        description="Groundedness score from 0.0 (unsupported/hallucinated) to 1.0 (fully grounded).",
    )
    issues: str = Field(
        description="Empty string if grounded; otherwise list the specific unsupported claims to remove or correct."
    )


class EvalJudgeScore(BaseModel):
    """Structured output for automated LLM-as-judge evaluation."""

    faithfulness: float = Field(
        ge=0.0,
        le=1.0,
        description="Fraction of factual claims in the answer strictly supported by the retrieved context.",
    )
    answer_relevance: float = Field(
        ge=0.0,
        le=1.0,
        description="How accurately and completely the answer addresses the question vs expected answer.",
    )
    explanation: str = Field(description="Short justification for both scores.")


# ---------- Ingestion & Document API Models ----------


class RawAsset(BaseModel):
    """An extracted chunk (text, table, or image) produced by a document parser."""

    asset_id: str
    document_id: str
    filename: str
    file_type: str
    modality: Modality
    page_number: int | None = None
    element_index: int = 0
    raw_content: str = Field(
        description="Raw text, Markdown table, or base64-encoded image string."
    )
    mime_type: str = Field(default="text/plain")
    summary: str = Field(default="")
    metadata: dict[str, Any] = Field(default_factory=dict)


class DocumentRecord(BaseModel):
    """Metadata record for an ingested file."""

    document_id: str
    filename: str
    file_type: str
    file_hash: str
    file_size_bytes: int
    page_count: int | None = None
    text_chunks: int = 0
    table_chunks: int = 0
    image_chunks: int = 0
    total_chunks: int = 0
    created_at: str


class IngestFileResult(BaseModel):
    filename: str
    status: Literal["ingested", "skipped_duplicate", "error"]
    document_id: str | None = None
    text_chunks: int = 0
    table_chunks: int = 0
    image_chunks: int = 0
    total_chunks: int = 0
    message: str = ""


class IngestResponse(BaseModel):
    results: list[IngestFileResult]
    total_ingested_chunks: int


# ---------- Query & Evidence API Models ----------


class RetrievedEvidence(BaseModel):
    """Hydrated raw item returned to both the Vision LLM and the frontend Visual Proof panel."""

    asset_id: str
    document_id: str
    filename: str
    modality: Modality
    page_number: int | None = None
    element_index: int = 0
    raw_content: str
    mime_type: str = "text/plain"
    summary: str = ""
    score: float = 0.0
    dense_rank: int | None = None
    sparse_rank: int | None = None
    citation_label: str = ""


class WebResult(BaseModel):
    title: str
    url: str
    snippet: str


class TraceStep(BaseModel):
    node: str
    status: Literal["ok", "retry", "fallback", "skip"] = "ok"
    duration_ms: int = 0
    detail: str = ""


class QueryResponse(BaseModel):
    answer: str
    thread_id: str
    mode: PipelineMode
    search_query: str
    query_image_caption: str | None = None
    context_relevant: bool
    context_score: float = 0.0
    grounded: bool = True
    grounded_score: float = 1.0
    retrieval_retries: int = 0
    grounded_retries: int = 0
    used_web_fallback: bool = False
    retrieved_texts: list[RetrievedEvidence] = Field(default_factory=list)
    retrieved_images_b64: list[RetrievedEvidence] = Field(default_factory=list)
    web_results: list[WebResult] = Field(default_factory=list)
    trace: list[TraceStep] = Field(default_factory=list)
    latency_ms: int = 0


class StatsResponse(BaseModel):
    document_count: int
    asset_count: int
    text_chunks: int
    table_chunks: int
    image_chunks: int
    vector_count: int
    embedding_mode: str
    embedding_model: str
    embedding_dimensions: int
    generation_model: str
    fast_model: str
    qdrant_mode: str
    hybrid_search_enabled: bool
    groundedness_check_enabled: bool
    web_fallback_enabled: bool
    langsmith_enabled: bool
    api_key_configured: bool


class ThreadMessage(BaseModel):
    role: Literal["user", "assistant"]
    content: str
    search_query: str | None = None
    has_query_image: bool = False
    trace: list[TraceStep] = Field(default_factory=list)
    sources: list[str] = Field(default_factory=list)


class ThreadHistoryResponse(BaseModel):
    thread_id: str
    messages: list[ThreadMessage]
