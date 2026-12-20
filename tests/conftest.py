"""Shared deterministic mocks and temp settings for offline pytest suite."""

from __future__ import annotations

import hashlib
import io
import math
import os
from pathlib import Path
from typing import TypeVar

# Keep offline unit/integration tests isolated from real `.env` LangSmith tracing & Neon DB
os.environ["LANGSMITH_TRACING"] = "false"
os.environ.pop("LANGCHAIN_TRACING_V2", None)
os.environ["LANGSMITH_API_KEY"] = ""
os.environ["DATABASE_URL"] = ""

import pytest
from PIL import Image, ImageDraw
from pydantic import BaseModel

from app.config import Settings
from app.schemas import ContextGrade, GroundednessGrade, RewrittenQuery

T = TypeVar("T", bound=BaseModel)


class FakeLLMService:
    """Deterministic offline LLM + Embedding stub for unit/integration tests."""

    def __init__(
        self,
        *,
        dims: int = 128,
        fail_first_grade: bool = False,
        fail_first_grounded: bool = False,
    ) -> None:
        self.dims = dims
        self.fail_first_grade = fail_first_grade
        self.fail_first_grounded = fail_first_grounded
        self.grade_calls = 0
        self.rewrite_calls = 0
        self.grounded_calls = 0
        self.generate_calls = 0
        self.caption_calls = 0
        self.last_images_count = 0

    def _hash_embed(self, text: str) -> list[float]:
        # Bag-of-words hashed vector so related keywords get high cosine similarity.
        vec = [0.0] * self.dims
        for tok in text.lower().split():
            digest = hashlib.sha256(tok.encode("utf-8")).digest()
            idx = digest[0] % self.dims
            sign = 1.0 if digest[1] % 2 == 0 else -1.0
            vec[idx] += sign
        norm = math.sqrt(sum(v * v for v in vec)) or 1.0
        return [v / norm for v in vec]

    def embed_documents(self, texts: list[str], titles: list[str] | None = None) -> list[list[float]]:
        return [self._hash_embed(t) for t in texts]

    def embed_query(self, query: str) -> list[float]:
        return self._hash_embed(query)

    def embed_image(self, image_bytes: bytes, mime_type: str, caption_hint: str = "") -> list[float]:
        return self._hash_embed(caption_hint or "image asset")

    def generate_text(
        self,
        prompt: str,
        *,
        system_instruction: str | None = None,
        images: list[tuple[str, str]] | None = None,
        fast: bool = False,
        temperature: float | None = None,
    ) -> str:
        if "Describe this image, chart" in prompt:
            return "Bar chart showing Q4 2026 revenue peak at $84M vs Q1 $42M."
        if "Summarize this Markdown table" in prompt:
            return "Benchmark table with Enterprise AI Cloud margin 74.5% and p95 latency 168ms."
        if "Briefly describe what this user-uploaded query image shows" in prompt:
            self.caption_calls += 1
            return "Architecture diagram showing Hybrid Retrieve and CRAG Grader"

        self.generate_calls += 1
        self.last_images_count = len(images or [])
        return "Based on the evidence, Q4 revenue reached $84M [report.pdf, p.1, Fig 1]."

    def generate_structured(
        self,
        prompt: str,
        schema: type[T],
        *,
        system_instruction: str | None = None,
        fast: bool = True,
    ) -> T:
        if schema is ContextGrade:
            self.grade_calls += 1
            if self.fail_first_grade and self.grade_calls == 1:
                return ContextGrade(relevant=False, score=0.2, reason="Missing exact metric.")  # type: ignore[return-value]
            return ContextGrade(relevant=True, score=0.92, reason="Contains exact evidence.")  # type: ignore[return-value]
        if schema is RewrittenQuery:
            self.rewrite_calls += 1
            return RewrittenQuery(query="Q4 2026 revenue chart table $84M", rationale="Added exact terms.")  # type: ignore[return-value]
        if schema is GroundednessGrade:
            self.grounded_calls += 1
            if self.fail_first_grounded and self.grounded_calls == 1:
                return GroundednessGrade(
                    grounded=False,
                    score=0.4,
                    issues="Unsupported claim about Q5 forecast.",
                )  # type: ignore[return-value]
            return GroundednessGrade(grounded=True, score=0.95, issues="")  # type: ignore[return-value]
        raise ValueError(f"Unexpected schema: {schema}")


@pytest.fixture
def tmp_settings(tmp_path: Path) -> Settings:
    return Settings(
        gemini_api_key="test-key",
        embedding_dimensions=128,
        sqlite_db_path=str(tmp_path / "docstore.db"),
        checkpoint_db_path=str(tmp_path / "checkpoints.db"),
        qdrant_path=str(tmp_path / "qdrant"),
        qdrant_url="",
        database_url="",
        max_retrieval_retries=1,
        max_grounded_retries=1,
        enable_hybrid_search=True,
        enable_groundedness_check=True,
        enable_web_fallback=False,
        langsmith_tracing=False,
    )


@pytest.fixture
def sample_png_bytes() -> bytes:
    img = Image.new("RGB", (400, 260), (20, 30, 48))
    draw = ImageDraw.Draw(img)
    draw.rectangle([40, 120, 120, 230], fill=(34, 211, 238))
    draw.rectangle([160, 60, 240, 230], fill=(52, 211, 153))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


@pytest.fixture
def sample_pdf_bytes(sample_png_bytes: bytes) -> bytes:
    from reportlab.lib import colors
    from reportlab.lib.pagesizes import letter
    from reportlab.platypus import Image as RLImage
    from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle
    from reportlab.lib.styles import getSampleStyleSheet

    buf = io.BytesIO()
    styles = getSampleStyleSheet()
    doc = SimpleDocTemplate(buf, pagesize=letter)
    tbl = Table([["Segment", "Revenue", "Margin"], ["Cloud AI", "$88M", "74.5%"], ["Core", "$98M", "61.2%"]])
    tbl.setStyle(TableStyle([("GRID", (0, 0), (-1, -1), 1, colors.black)]))
    doc.build(
        [
            Paragraph("Quarterly cloud revenue grew 48 percent year over year.", styles["BodyText"]),
            Spacer(1, 12),
            tbl,
            Spacer(1, 12),
            RLImage(io.BytesIO(sample_png_bytes), width=260, height=169),
        ]
    )
    return buf.getvalue()
