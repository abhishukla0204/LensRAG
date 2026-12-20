"""Reproducible evaluation runner comparing Naive Text-Only RAG vs Multimodal Hybrid CRAG.

Usage:
    python scripts/create_sample_docs.py
    python eval/run_eval.py

Requires `GEMINI_API_KEY` set in `.env`. Automatically ingests `data/sample_docs/`
into a temporary isolated eval store so your main corpus stays untouched!
"""

from __future__ import annotations

import json
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "backend"))

from app.config import Settings
from app.graph.workflow import build_rag_graph
from app.ingestion.pipeline import IngestionPipeline
from app.llm import GeminiLLMService
from app.schemas import EvalJudgeScore
from app.storage.docstore import SQLiteDocStore
from app.storage.vectorstore import HybridVectorStore

SAMPLE_DIR = PROJECT_ROOT / "data" / "sample_docs"
GOLDEN_PATH = PROJECT_ROOT / "eval" / "golden_dataset.json"
RESULTS_DIR = PROJECT_ROOT / "eval" / "results"


def _compute_recall_at_k(
    expected_sources: list[str],
    expected_modalities: list[str],
    retrieved_items: list[dict[str, Any]],
) -> float:
    if not expected_sources:
        return 1.0
    retrieved_sources = {it["filename"] for it in retrieved_items}
    source_hits = sum(1 for src in expected_sources if src in retrieved_sources)
    src_recall = source_hits / len(expected_sources)

    if expected_modalities:
        retrieved_mods = {it["modality"] for it in retrieved_items}
        mod_hit = 1.0 if any(m in retrieved_mods for m in expected_modalities) else 0.0
        return round(0.6 * src_recall + 0.4 * mod_hit, 4)
    return round(src_recall, 4)


def _keyword_hit_rate(answer: str, required_keywords: list[str]) -> float:
    if not required_keywords:
        return 1.0
    low = answer.lower()
    hits = sum(1 for kw in required_keywords if kw.lower() in low)
    return round(hits / len(required_keywords), 4)


def _judge_answer(
    llm: GeminiLLMService,
    question: str,
    expected: str,
    answer: str,
    context_text: str,
) -> EvalJudgeScore:
    prompt = (
        f"Question: {question}\n"
        f"Expected Reference Answer: {expected}\n\n"
        f"Retrieved Context:\n{context_text[:4000]}\n\n"
        f"System Answer:\n{answer}"
    )
    return llm.generate_structured(
        prompt,
        EvalJudgeScore,
        system_instruction=(
            "You are a strict RAG evaluator. Score faithfulness (0-1, whether answer claims "
            "are supported by retrieved context) and answer_relevance (0-1, accuracy vs expected answer)."
        ),
        fast=True,
    )


def run_mode(
    mode: str,
    graph,
    llm: GeminiLLMService,
    dataset: list[dict[str, Any]],
) -> dict[str, Any]:
    rows: list[dict[str, Any]] = []
    for item in dataset:
        t0 = time.perf_counter()
        res = graph.invoke(
            {
                "question": item["question"],
                "mode": mode,
                "top_k": 6,
                "trace": [],
            }
        )
        latency_ms = int((time.perf_counter() - t0) * 1000)
        all_retrieved = (res.get("retrieved_texts") or []) + (
            res.get("retrieved_images_b64") or []
        )
        recall = _compute_recall_at_k(
            item.get("expected_sources", []),
            item.get("expected_modalities", []),
            all_retrieved,
        )
        kw_hit = _keyword_hit_rate(res.get("answer", ""), item.get("required_keywords", []))

        context_text = "\n\n".join(
            [f"[{t['citation_label']}] {t['raw_content'][:600]}" for t in res.get("retrieved_texts") or []]
            + [f"[{im['citation_label']}] {im['summary'][:600]}" for im in res.get("retrieved_images_b64") or []]
        )
        try:
            judge = _judge_answer(
                llm, item["question"], item["expected_answer"], res.get("answer", ""), context_text
            )
            faith, rel, explanation = judge.faithfulness, judge.answer_relevance, judge.explanation
        except Exception as exc:
            faith, rel, explanation = 0.0, 0.0, f"Judge error: {exc}"

        rows.append(
            {
                "id": item["id"],
                "category": item["category"],
                "recall_at_k": recall,
                "keyword_hit": kw_hit,
                "faithfulness": faith,
                "answer_relevance": rel,
                "latency_ms": latency_ms,
                "retrieval_retries": int(res.get("retries", 0)),
                "judge_note": explanation,
                "answer": res.get("answer", ""),
            }
        )
        print(
            f"  [{mode}] {item['id']:14s} | recall={recall:.2f} kw={kw_hit:.2f} "
            f"faith={faith:.2f} rel={rel:.2f} ({latency_ms}ms)"
        )

    def avg(key: str) -> float:
        return round(sum(r[key] for r in rows) / max(1, len(rows)), 4)

    return {
        "mode": mode,
        "summary": {
            "avg_recall_at_k": avg("recall_at_k"),
            "avg_keyword_hit": avg("keyword_hit"),
            "avg_faithfulness": avg("faithfulness"),
            "avg_answer_relevance": avg("answer_relevance"),
            "avg_latency_ms": round(avg("latency_ms"), 1),
            "total_rewrites": sum(r["retrieval_retries"] for r in rows),
        },
        "items": rows,
    }


def write_markdown_report(naive: dict[str, Any], agentic: dict[str, Any], out_md: Path) -> None:
    ns, ag = naive["summary"], agentic["summary"]

    def pct(v: float) -> str:
        return f"{v * 100:.1f}%"

    def delta(a: float, b: float) -> str:
        diff = (b - a) * 100
        sign = "+" if diff >= 0 else ""
        return f"{sign}{diff:.1f} pp"

    lines = [
        "# Multimodal Agentic RAG — Evaluation Report",
        "",
        f"Generated: `{datetime.now(timezone.utc).isoformat()}`",
        "",
        "## Aggregate Comparison (Side-by-Side)",
        "",
        "| Metric | Naive Text-Only RAG | Multimodal Hybrid + CRAG | Delta |",
        "| --- | ---: | ---: | ---: |",
        f"| **Recall@6 (Source + Modality)** | {pct(ns['avg_recall_at_k'])} | {pct(ag['avg_recall_at_k'])} | {delta(ns['avg_recall_at_k'], ag['avg_recall_at_k'])} |",
        f"| **Required Fact / Keyword Hit** | {pct(ns['avg_keyword_hit'])} | {pct(ag['avg_keyword_hit'])} | {delta(ns['avg_keyword_hit'], ag['avg_keyword_hit'])} |",
        f"| **Faithfulness (LLM Judge)** | {pct(ns['avg_faithfulness'])} | {pct(ag['avg_faithfulness'])} | {delta(ns['avg_faithfulness'], ag['avg_faithfulness'])} |",
        f"| **Answer Relevance (LLM Judge)** | {pct(ns['avg_answer_relevance'])} | {pct(ag['avg_answer_relevance'])} | {delta(ns['avg_answer_relevance'], ag['avg_answer_relevance'])} |",
        f"| **Avg Latency** | {ns['avg_latency_ms']} ms | {ag['avg_latency_ms']} ms | — |",
        f"| **CRAG Query Rewrites** | {ns['total_rewrites']} | {ag['total_rewrites']} | — |",
        "",
        "## Per-Question Breakdown",
        "",
        "| ID | Category | Naive Recall | Agentic Recall | Naive KW | Agentic KW | Naive Faith | Agentic Faith |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for n_row, a_row in zip(naive["items"], agentic["items"]):
        lines.append(
            f"| `{n_row['id']}` | {n_row['category']} | {pct(n_row['recall_at_k'])} | "
            f"{pct(a_row['recall_at_k'])} | {pct(n_row['keyword_hit'])} | {pct(a_row['keyword_hit'])} | "
            f"{pct(n_row['faithfulness'])} | {pct(a_row['faithfulness'])} |"
        )
    out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    base_settings = Settings()
    if not base_settings.has_gemini_key:
        raise SystemExit(
            "GEMINI_API_KEY is required to run eval/run_eval.py. Set it in `.env` first."
        )
    if not SAMPLE_DIR.exists() or not any(SAMPLE_DIR.iterdir()):
        print("Sample docs missing — run `python scripts/create_sample_docs.py` first.")
        raise SystemExit(1)

    dataset = json.loads(GOLDEN_PATH.read_text(encoding="utf-8"))
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory(prefix="lensrag_eval_") as tmp:
        tmp_path = Path(tmp)
        eval_settings = base_settings.model_copy(
            update={
                "sqlite_db_path": str(tmp_path / "docstore.db"),
                "qdrant_path": str(tmp_path / "qdrant"),
                "qdrant_url": "",
                "enable_web_fallback": False,
            }
        )
        docstore = SQLiteDocStore(eval_settings.sqlite_path)
        vectorstore = HybridVectorStore(eval_settings, docstore)
        llm = GeminiLLMService(eval_settings)
        pipeline = IngestionPipeline(eval_settings, llm, docstore, vectorstore)
        graph = build_rag_graph(eval_settings, llm, docstore, vectorstore, checkpointer=None)

        try:
            print("Ingesting sample multimodal corpus into isolated eval store...")
            for file_path in sorted(SAMPLE_DIR.iterdir()):
                if file_path.is_file():
                    res = pipeline.ingest_file(file_path.name, file_path.read_bytes())
                    print(f"  - {file_path.name}: {res.status} ({res.message})")

            print("\nRunning Baseline (naive_text)...")
            naive_res = run_mode("naive_text", graph, llm, dataset)

            print("\nRunning Full Pipeline (agentic_multimodal)...")
            agentic_res = run_mode("agentic_multimodal", graph, llm, dataset)

            stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
            json_out = RESULTS_DIR / f"eval_{stamp}.json"
            md_out = RESULTS_DIR / f"report_{stamp}.md"
            latest_md = RESULTS_DIR / "latest_report.md"

            payload = {"naive_text": naive_res, "agentic_multimodal": agentic_res}
            json_out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
            write_markdown_report(naive_res, agentic_res, md_out)
            write_markdown_report(naive_res, agentic_res, latest_md)

            print(f"\nSaved report: {latest_md}")
            print(f"Saved raw JSON: {json_out}")
        finally:
            vectorstore.close()
            docstore.close()


if __name__ == "__main__":
    main()
