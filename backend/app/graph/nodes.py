"""LangGraph nodes implementing Multimodal Retrieval, CRAG grading, rewriting, web fallback, synthesis, and groundedness verification."""

from __future__ import annotations

import logging
import time
from typing import Any

import httpx
from langsmith import traceable

from app.config import Settings
from app.graph.state import MultimodalRAGState
from app.ingestion.summarizer import caption_query_image
from app.llm import LLMServiceProtocol
from app.schemas import ContextGrade, GroundednessGrade, RewrittenQuery
from app.storage.docstore import SQLiteDocStore
from app.storage.vectorstore import HybridVectorStore

logger = logging.getLogger(__name__)

GRADER_SYSTEM = (
    "You are a strict retrieval relevance grader for a Multimodal RAG system. "
    "Evaluate whether the retrieved text chunks, Markdown tables, and image summaries contain "
    "enough relevant information to answer the user's question accurately."
)

REWRITER_SYSTEM = (
    "You are a search query optimizer for hybrid dense-vector + BM25 retrieval. "
    "Rewrite the user's question into a sharper, keyword-rich query preserving key metrics, "
    "entities, model names, years, table/figure terms, and exact phrasing that matches documents."
)

SYNTHESIS_SYSTEM = (
    "You are a precise multimodal research assistant. Answer the user's question using ONLY "
    "the provided document excerpts, Markdown tables, attached visual figures/images, and any "
    "optional web fallback snippets.\n"
    "Rules:\n"
    "1. Cite every factual claim inline using the exact bracketed labels provided, e.g. "
    "[report.pdf, p.2], [report.pdf, p.3, Table], [report.pdf, p.4, Fig], or [Web: Source Title].\n"
    "2. Inspect attached images and Markdown tables directly—read exact numbers, labels, and trends.\n"
    "3. If a user uploaded a query image, explicitly compare or link it to the retrieved visuals/text.\n"
    "4. Never fabricate numbers or facts. If the evidence is insufficient, say clearly what is missing."
)

GROUNDEDNESS_SYSTEM = (
    "You are a strict fact-checking auditor. Compare the draft answer against the retrieved "
    "evidence (text excerpts, Markdown tables, image summaries, and web snippets). "
    "Flag any number, claim, or citation in the draft answer that is unsupported or contradicted."
)


def _format_citation(asset_filename: str, modality: str, page: int | None, elem_idx: int) -> str:
    page_part = f"p.{page}" if page else "p.1"
    if modality == "table":
        return f"{asset_filename}, {page_part}, Table {elem_idx + 1}"
    if modality == "image":
        return f"{asset_filename}, {page_part}, Fig {elem_idx + 1}"
    return f"{asset_filename}, {page_part}"


def _append_trace(
    state: MultimodalRAGState,
    node: str,
    status: str,
    start_ts: float,
    detail: str,
) -> list[dict[str, Any]]:
    duration_ms = int((time.perf_counter() - start_ts) * 1000)
    current = list(state.get("trace") or [])
    current.append(
        {"node": node, "status": status, "duration_ms": duration_ms, "detail": detail}
    )
    return current


def _run_web_search(query: str, tavily_api_key: str, max_results: int = 4) -> list[dict[str, str]]:
    """Optional free-tier web fallback via Tavily (if key set) or DuckDuckGo (`ddgs`)."""
    if tavily_api_key.strip():
        try:
            with httpx.Client(timeout=15.0) as http:
                resp = http.post(
                    "https://api.tavily.com/search",
                    json={
                        "api_key": tavily_api_key.strip(),
                        "query": query,
                        "max_results": max_results,
                        "search_depth": "basic",
                    },
                )
                resp.raise_for_status()
                items = resp.json().get("results", [])
                return [
                    {
                        "title": str(it.get("title", "Web Result")),
                        "url": str(it.get("url", "")),
                        "snippet": str(it.get("content", ""))[:600],
                    }
                    for it in items
                ]
        except Exception as exc:
            logger.warning("Tavily web search failed (%s); trying DuckDuckGo.", exc)

    try:
        from ddgs import DDGS

        with DDGS() as ddgs:
            hits = list(ddgs.text(query, max_results=max_results))
        return [
            {
                "title": str(h.get("title", "Web Result")),
                "url": str(h.get("href", "")),
                "snippet": str(h.get("body", ""))[:600],
            }
            for h in hits
        ]
    except Exception as exc:
        logger.warning("DuckDuckGo fallback unavailable: %s", exc)
        return []


class RAGNodes:
    """Container binding runtime dependencies to each LangGraph node."""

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

    @traceable(name="node_prepare_query")
    def prepare_query(self, state: MultimodalRAGState) -> dict[str, Any]:
        t0 = time.perf_counter()
        question = state["question"].strip()
        mode = state.get("mode", "agentic_multimodal")
        query_img = state.get("query_image_b64")
        query_mime = state.get("query_image_mime") or "image/png"

        caption: str | None = None
        search_query = question

        if query_img and mode == "agentic_multimodal":
            try:
                caption = caption_query_image(self.llm, query_img, query_mime)
                search_query = f"{question}\nVisual query context: {caption}"
                detail = f"Captioned query image ({len(caption)} chars) to augment search."
            except Exception as exc:
                logger.warning("Query image captioning failed: %s", exc)
                detail = "Query image caption failed; proceeding with text query."
        else:
            detail = "Using text query directly."

        # Build concise history text snapshot (exclude giant prior image blobs)
        return {
            "search_query": search_query,
            "query_image_caption": caption,
            "retries": 0,
            "grounded_retries": 0,
            "used_web_fallback": False,
            "web_results": [],
            "grounded": True,
            "grounded_score": 1.0,
            "grounded_issues": "",
            "trace": _append_trace(state, "prepare_query", "ok", t0, detail),
        }

    @traceable(name="node_retrieve")
    def retrieve(self, state: MultimodalRAGState) -> dict[str, Any]:
        t0 = time.perf_counter()
        mode = state.get("mode", "agentic_multimodal")
        search_query = state.get("search_query") or state["question"]
        top_k = int(state.get("top_k") or self.settings.top_k)

        modalities = ["text"] if mode == "naive_text" else None
        use_hybrid = self.settings.enable_hybrid_search if mode != "naive_text" else False

        query_vec = self.llm.embed_query(search_query)
        hits = self.vectorstore.hybrid_search(
            query_text=search_query,
            query_vector=query_vec,
            top_k=top_k,
            use_hybrid=use_hybrid,
            modalities=modalities,
        )

        raw_map = self.docstore.get_assets_by_ids([h.asset_id for h in hits])
        retrieved_texts: list[dict[str, Any]] = []
        retrieved_images: list[dict[str, Any]] = []

        for h in hits:
            asset = raw_map.get(h.asset_id)
            if not asset:
                continue
            item = {
                "asset_id": asset.asset_id,
                "document_id": asset.document_id,
                "filename": asset.filename,
                "modality": asset.modality,
                "page_number": asset.page_number,
                "element_index": asset.element_index,
                "raw_content": asset.raw_content,
                "mime_type": asset.mime_type,
                "summary": asset.summary,
                "score": h.score,
                "dense_rank": h.dense_rank,
                "sparse_rank": h.sparse_rank,
                "citation_label": _format_citation(
                    asset.filename, asset.modality, asset.page_number, asset.element_index
                ),
            }
            if asset.modality == "image":
                retrieved_images.append(item)
            else:
                retrieved_texts.append(item)

        strategy = "hybrid (Qdrant + BM25 RRF)" if use_hybrid else "dense text-only"
        detail = (
            f"Fetched {len(retrieved_texts)} text/table + {len(retrieved_images)} image assets "
            f"via {strategy}."
        )
        return {
            "retrieved_texts": retrieved_texts,
            "retrieved_images_b64": retrieved_images,
            "trace": _append_trace(state, "retrieve", "ok", t0, detail),
        }

    @traceable(name="node_grade_context")
    def grade_context(self, state: MultimodalRAGState) -> dict[str, Any]:
        t0 = time.perf_counter()
        mode = state.get("mode", "agentic_multimodal")
        texts = state.get("retrieved_texts") or []
        images = state.get("retrieved_images_b64") or []

        if mode == "naive_text":
            return {
                "context_relevant": True,
                "context_score": 1.0,
                "grade_reason": "Skipped in naive_text baseline mode.",
                "trace": _append_trace(
                    state, "grade_context", "skip", t0, "Skipped (naive baseline)."
                ),
            }

        if not texts and not images:
            return {
                "context_relevant": False,
                "context_score": 0.0,
                "grade_reason": "No documents matched the query.",
                "trace": _append_trace(
                    state, "grade_context", "retry", t0, "Empty retrieval — failed grade."
                ),
            }

        evidence_lines: list[str] = []
        for item in texts:
            snippet = item["raw_content"][:800]
            evidence_lines.append(
                f"[{item['citation_label']} | {item['modality']}]\n{snippet}"
            )
        for img in images:
            evidence_lines.append(
                f"[{img['citation_label']} | image summary]\n{img['summary'][:800]}"
            )

        prompt = (
            f"User question: {state['question']}\n\n"
            f"Retrieved evidence ({len(evidence_lines)} items):\n"
            + "\n\n---\n\n".join(evidence_lines)
        )
        try:
            grade = self.llm.generate_structured(
                prompt, ContextGrade, system_instruction=GRADER_SYSTEM, fast=True
            )
            relevant = bool(grade.relevant and grade.score >= 0.45)
            status = "ok" if relevant else "retry"
            detail = f"relevant={relevant} score={grade.score:.2f} — {grade.reason}"
            return {
                "context_relevant": relevant,
                "context_score": float(grade.score),
                "grade_reason": grade.reason,
                "trace": _append_trace(state, "grade_context", status, t0, detail),
            }
        except Exception as exc:
            logger.warning("Context grading failed (%s); continuing to generate.", exc)
            return {
                "context_relevant": True,
                "context_score": 0.5,
                "grade_reason": f"Grader fallback due to error: {exc}",
                "trace": _append_trace(
                    state, "grade_context", "skip", t0, "Grader error; proceeding to generate."
                ),
            }

    @traceable(name="node_rewrite_query")
    def rewrite_query(self, state: MultimodalRAGState) -> dict[str, Any]:
        t0 = time.perf_counter()
        retries = int(state.get("retries") or 0) + 1
        current_query = state.get("search_query") or state["question"]
        reason = state.get("grade_reason") or "Initial retrieval did not answer the question."

        prompt = (
            f"Original user question: {state['question']}\n"
            f"Previous search query: {current_query}\n"
            f"Why retrieval fell short: {reason}\n\n"
            "Produce a better search query for vector + BM25 retrieval."
        )
        try:
            rewritten = self.llm.generate_structured(
                prompt, RewrittenQuery, system_instruction=REWRITER_SYSTEM, fast=True
            )
            new_q = rewritten.query.strip() or current_query
            detail = f"Retry #{retries}: '{new_q}' ({rewritten.rationale})"
        except Exception as exc:
            logger.warning("Query rewrite failed: %s", exc)
            new_q = state["question"]
            detail = f"Retry #{retries}: kept original query due to rewrite error."

        return {
            "search_query": new_q,
            "retries": retries,
            "trace": _append_trace(state, "rewrite_query", "retry", t0, detail),
        }

    @traceable(name="node_web_search")
    def web_search(self, state: MultimodalRAGState) -> dict[str, Any]:
        t0 = time.perf_counter()
        query = state.get("search_query") or state["question"]
        results = _run_web_search(query, self.settings.tavily_api_key, max_results=4)
        status = "fallback" if results else "skip"
        detail = (
            f"Web fallback returned {len(results)} results."
            if results
            else "Web fallback returned no results."
        )
        return {
            "used_web_fallback": bool(results),
            "web_results": results,
            "trace": _append_trace(state, "web_search", status, t0, detail),
        }

    @traceable(name="node_generate")
    def generate(self, state: MultimodalRAGState) -> dict[str, Any]:
        t0 = time.perf_counter()
        mode = state.get("mode", "agentic_multimodal")
        texts = state.get("retrieved_texts") or []
        images = state.get("retrieved_images_b64") or []
        web_results = state.get("web_results") or []
        query_img = state.get("query_image_b64")
        query_mime = state.get("query_image_mime") or "image/png"
        grounded_issues = (state.get("grounded_issues") or "").strip()
        history = (state.get("chat_history") or [])[-6:]

        # Build textual prompt sections
        sections: list[str] = []
        if history:
            hist_lines = [
                f"{m['role'].capitalize()}: {m['content'][:500]}" for m in history
            ]
            sections.append("### Recent Conversation History\n" + "\n".join(hist_lines))

        if texts:
            ctx_blocks = []
            for item in texts:
                tag = "MARKDOWN TABLE" if item["modality"] == "table" else "TEXT EXCERPT"
                ctx_blocks.append(
                    f"--- [{item['citation_label']}] ({tag}) ---\n{item['raw_content']}"
                )
            sections.append("### Retrieved Document Context\n" + "\n\n".join(ctx_blocks))

        # Pass raw images to the Vision LLM (order matches attached image payload below)
        attached_images: list[tuple[str, str]] = []
        image_manifest: list[str] = []

        if query_img and mode != "naive_text":
            attached_images.append((query_img, query_mime))
            image_manifest.append(
                f"Attached Image {len(attached_images)}: USER-UPLOADED QUERY IMAGE"
            )

        if mode != "naive_text":
            for img in images:
                attached_images.append((img["raw_content"], img.get("mime_type") or "image/png"))
                image_manifest.append(
                    f"Attached Image {len(attached_images)}: [{img['citation_label']}] "
                    f"(summary hint: {img['summary'][:240]})"
                )

        if image_manifest:
            sections.append("### Attached Visual Evidence\n" + "\n".join(image_manifest))

        if web_results:
            web_blocks = [
                f"--- [Web: {w['title']}] ({w['url']}) ---\n{w['snippet']}"
                for w in web_results
            ]
            sections.append("### Web Search Fallback Results\n" + "\n\n".join(web_blocks))

        if not texts and not attached_images and not web_results:
            sections.append(
                "### Retrieved Evidence\nNo matching documents or images are indexed yet."
            )

        if grounded_issues:
            sections.append(
                "### Self-Correction Notice (Fix Previous Draft)\n"
                "Your previous draft had unsupported claims. Revise it to strictly stay within "
                f"the provided evidence and fix:\n{grounded_issues}"
            )

        sections.append(f"### User Question\n{state['question']}")
        full_prompt = "\n\n".join(sections)

        answer = self.llm.generate_text(
            full_prompt,
            system_instruction=SYNTHESIS_SYSTEM,
            images=attached_images or None,
            fast=False,
            temperature=0.15,
        )

        # Update compact text-only chat history for multi-turn follow-ups
        new_history = list(state.get("chat_history") or [])
        if not grounded_issues:
            new_history.append({"role": "user", "content": state["question"]})
        if new_history and new_history[-1]["role"] == "assistant":
            new_history[-1] = {"role": "assistant", "content": answer}
        else:
            new_history.append({"role": "assistant", "content": answer})
        # Cap history length so checkpoints stay small
        new_history = new_history[-20:]

        detail = (
            f"Synthesized answer ({len(answer)} chars) with "
            f"{len(texts)} text/table + {len(attached_images)} image inputs."
        )
        return {
            "answer": answer,
            "chat_history": new_history,
            "trace": _append_trace(
                state,
                "generate",
                "retry" if grounded_issues else "ok",
                t0,
                detail,
            ),
        }

    @traceable(name="node_check_groundedness")
    def check_groundedness(self, state: MultimodalRAGState) -> dict[str, Any]:
        t0 = time.perf_counter()
        mode = state.get("mode", "agentic_multimodal")
        if mode == "naive_text" or not self.settings.enable_groundedness_check:
            return {
                "grounded": True,
                "grounded_score": 1.0,
                "grounded_issues": "",
                "trace": _append_trace(
                    state, "check_groundedness", "skip", t0, "Groundedness check skipped."
                ),
            }

        texts = state.get("retrieved_texts") or []
        images = state.get("retrieved_images_b64") or []
        web = state.get("web_results") or []
        if not texts and not images and not web:
            return {
                "grounded": True,
                "grounded_score": 1.0,
                "grounded_issues": "",
                "trace": _append_trace(
                    state, "check_groundedness", "skip", t0, "No retrieved context to audit."
                ),
            }

        evidence_parts = [
            f"[{t['citation_label']}] {t['raw_content'][:700]}" for t in texts
        ]
        evidence_parts += [
            f"[{im['citation_label']} image summary] {im['summary'][:700]}" for im in images
        ]
        evidence_parts += [f"[Web: {w['title']}] {w['snippet'][:500]}" for w in web]

        prompt = (
            "Evidence:\n"
            + "\n\n".join(evidence_parts)
            + f"\n\nDraft Answer:\n{state.get('answer', '')}"
        )
        try:
            grade = self.llm.generate_structured(
                prompt, GroundednessGrade, system_instruction=GROUNDEDNESS_SYSTEM, fast=True
            )
            grounded = bool(grade.grounded and grade.score >= 0.65)
            retries = int(state.get("grounded_retries") or 0)
            if not grounded:
                retries += 1
            status = "ok" if grounded else "retry"
            detail = f"grounded={grounded} score={grade.score:.2f}" + (
                f" — {grade.issues}" if grade.issues else ""
            )
            return {
                "grounded": grounded,
                "grounded_score": float(grade.score),
                "grounded_issues": "" if grounded else grade.issues,
                "grounded_retries": retries,
                "trace": _append_trace(state, "check_groundedness", status, t0, detail),
            }
        except Exception as exc:
            logger.warning("Groundedness check failed (%s); accepting draft.", exc)
            return {
                "grounded": True,
                "grounded_score": 0.7,
                "grounded_issues": "",
                "trace": _append_trace(
                    state, "check_groundedness", "skip", t0, "Audit error; accepted draft."
                ),
            }
