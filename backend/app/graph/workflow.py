"""Compiled cyclic LangGraph StateGraph wiring Multimodal Corrective RAG."""

from __future__ import annotations

from typing import Any, Literal

from langgraph.graph import END, START, StateGraph

from app.config import Settings
from app.graph.nodes import RAGNodes
from app.graph.state import MultimodalRAGState
from app.llm import LLMServiceProtocol
from app.storage.docstore import SQLiteDocStore
from app.storage.vectorstore import HybridVectorStore


def build_rag_graph(
    settings: Settings,
    llm: LLMServiceProtocol,
    docstore: SQLiteDocStore,
    vectorstore: HybridVectorStore,
    checkpointer: Any | None = None,
):
    """Build and compile the cyclic Multimodal Corrective RAG LangGraph."""
    nodes = RAGNodes(settings=settings, llm=llm, docstore=docstore, vectorstore=vectorstore)

    def route_after_grade(
        state: MultimodalRAGState,
    ) -> Literal["generate", "rewrite_query", "web_search"]:
        if state.get("context_relevant", True):
            return "generate"
        if int(state.get("retries") or 0) < settings.max_retrieval_retries:
            return "rewrite_query"
        if settings.enable_web_fallback and state.get("mode") != "naive_text":
            return "web_search"
        return "generate"

    def route_after_groundedness(
        state: MultimodalRAGState,
    ) -> Literal["generate", "__end__"]:
        if state.get("mode") == "naive_text" or not settings.enable_groundedness_check:
            return END
        if state.get("grounded", True):
            return END
        # Note: `check_groundedness` incremented `grounded_retries` on failure.
        if int(state.get("grounded_retries") or 0) <= settings.max_grounded_retries:
            return "generate"
        return END

    graph = StateGraph(MultimodalRAGState)
    graph.add_node("prepare_query", nodes.prepare_query)
    graph.add_node("retrieve", nodes.retrieve)
    graph.add_node("grade_context", nodes.grade_context)
    graph.add_node("rewrite_query", nodes.rewrite_query)
    graph.add_node("web_search", nodes.web_search)
    graph.add_node("generate", nodes.generate)
    graph.add_node("check_groundedness", nodes.check_groundedness)

    graph.add_edge(START, "prepare_query")
    graph.add_edge("prepare_query", "retrieve")
    graph.add_edge("retrieve", "grade_context")
    graph.add_conditional_edges(
        "grade_context",
        route_after_grade,
        {
            "generate": "generate",
            "rewrite_query": "rewrite_query",
            "web_search": "web_search",
        },
    )
    graph.add_edge("rewrite_query", "retrieve")
    graph.add_edge("web_search", "generate")
    graph.add_edge("generate", "check_groundedness")
    graph.add_conditional_edges(
        "check_groundedness",
        route_after_groundedness,
        {
            "generate": "generate",
            END: END,
        },
    )

    return graph.compile(checkpointer=checkpointer)
