"""Generate realistic multimodal sample files for testing and portfolio demos.

Creates inside `data/sample_docs/`:
1. `q4_cloud_report.pdf`: 2-page PDF containing:
   - Narrative prose (executive summary + reliability notes)
   - Structured financial & benchmark table (extracted cleanly as Markdown table)
   - Embedded high-res PNG bar chart (Quarterly Cloud Revenue & Margin)
2. `lensrag_architecture.png`: Clean standalone architecture diagram PNG
3. `retrieval_notes.md`: Markdown notes with exact hyperparameter names (great for BM25!)
"""

from __future__ import annotations

import io
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont
from reportlab.lib import colors
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import Image as RLImage
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

PROJECT_ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = PROJECT_ROOT / "data" / "sample_docs"


def _load_font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for candidate in (
        "DejaVuSans-Bold.ttf",
        "DejaVuSans.ttf",
        "arial.ttf",
        "C:/Windows/Fonts/arial.ttf",
        "C:/Windows/Fonts/segoeui.ttf",
    ):
        try:
            return ImageFont.truetype(candidate, size=size)
        except OSError:
            continue
    return ImageFont.load_default()


def build_revenue_chart_png() -> bytes:
    """Draw a crisp bar chart PNG showing FY2026 quarterly cloud revenue ($M)."""
    w, h = 960, 520
    img = Image.new("RGB", (w, h), (15, 22, 35))
    draw = ImageDraw.Draw(img)

    title_font = _load_font(26)
    label_font = _load_font(18)
    small_font = _load_font(15)

    draw.text((60, 28), "Helios Cloud FY2026 Quarterly Revenue ($M)", fill=(238, 242, 247), font=title_font)
    draw.text((60, 62), "Figure 1: Revenue accelerated strongly in Q4 driven by Enterprise AI tier", fill=(148, 163, 184), font=small_font)

    data = [("Q1 2026", 42), ("Q2 2026", 51), ("Q3 2026", 63), ("Q4 2026", 84)]
    max_val = 100
    x_left, x_right, y_top, y_bottom = 110, 880, 170, 445

    # Grid lines
    for tick in (0, 25, 50, 75, 100):
        y = y_bottom - int((tick / max_val) * (y_bottom - y_top))
        draw.line([(x_left, y), (x_right, y)], fill=(51, 65, 85), width=1)
        draw.text((58, y - 9), f"${tick}M", fill=(148, 163, 184), font=small_font)

    # Bars
    bar_colors = [(56, 189, 248), (34, 211, 238), (52, 211, 153), (129, 140, 248)]
    slot = (x_right - x_left) // len(data)
    bar_w = 110
    for idx, (label, val) in enumerate(data):
        cx = x_left + slot * idx + slot // 2
        bx0 = cx - bar_w // 2
        bx1 = cx + bar_w // 2
        by0 = y_bottom - int((val / max_val) * (y_bottom - y_top))
        draw.rounded_rectangle([bx0, by0, bx1, y_bottom], radius=8, fill=bar_colors[idx])
        draw.text((cx - 26, by0 - 28), f"${val}M", fill=(248, 250, 252), font=label_font)
        draw.text((cx - 38, y_bottom + 14), label, fill=(203, 213, 225), font=label_font)

    # Annotation badge placed cleanly in open band above gridlines (zero overlap)
    draw.rounded_rectangle([602, 92, 880, 148], radius=8, fill=(24, 34, 52), outline=(129, 140, 248), width=2)
    draw.text((618, 102), "Q4 Peak: $84M (+100% vs Q1)", fill=(199, 210, 254), font=small_font)
    draw.text((618, 123), "Gross Margin: 74.5%", fill=(110, 231, 183), font=small_font)

    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def build_architecture_diagram_png() -> bytes:
    """Draw a standalone architecture diagram PNG showing LensRAG dataflow."""
    w, h = 1120, 560
    img = Image.new("RGB", (w, h), (10, 14, 22))
    draw = ImageDraw.Draw(img)

    title_font = _load_font(26)
    head_font = _load_font(17)
    body_font = _load_font(13)

    draw.text((48, 26), "LensRAG — Multi-Vector Hybrid CRAG Architecture", fill=(238, 242, 247), font=title_font)

    def box(xy, title, lines, outline_rgb):
        x0, y0, x1, y1 = xy
        draw.rounded_rectangle(xy, radius=10, fill=(20, 28, 42), outline=outline_rgb, width=2)
        draw.text((x0 + 14, y0 + 12), title, fill=outline_rgb, font=head_font)
        for i, line in enumerate(lines):
            draw.text((x0 + 14, y0 + 42 + i * 19), line, fill=(203, 213, 225), font=body_font)

    def arrow(p1, p2):
        draw.line([p1, p2], fill=(148, 163, 184), width=3)
        x2, y2 = p2
        draw.polygon([(x2, y2), (x2 - 10, y2 - 6), (x2 - 10, y2 + 6)], fill=(148, 163, 184))

    # Row 1: Ingestion
    draw.text((48, 86), "INGESTION PIPELINE", fill=(100, 116, 139), font=body_font)
    box((48, 110, 255, 232), "1. Parse (CPU)", ["PyMuPDF + Pillow", "Text / Tables / Images"], (34, 211, 238))
    box((295, 110, 520, 232), "2. Vision Summarize", ["gemini-helium captions", "charts & Markdown tables"], (167, 139, 250))
    box((560, 110, 795, 232), "3. Summary Index", ["gemini-embedding-001", "768d L2-norm -> Qdrant"], (52, 211, 153))
    box((835, 110, 1072, 232), "4. Raw DocStore", ["SQLite / Postgres", "raw text, tables & b64"], (251, 191, 36))
    arrow((255, 171), (295, 171))
    arrow((520, 171), (560, 171))
    arrow((795, 171), (835, 171))

    # Row 2: LangGraph Agent
    draw.text((48, 286), "LANGGRAPH CORRECTIVE RAG AGENT", fill=(100, 116, 139), font=body_font)
    box((48, 312, 240, 444), "Hybrid Retrieve", ["Qdrant Dense (0.65)", "+ BM25 Sparse (0.35)", "RRF k=60 fusion"], (34, 211, 238))
    box((280, 312, 472, 444), "CRAG Grader", ["gemini-3.5-flash-lite", "Structured JSON grade", "Retry max=1 rewrite"], (251, 191, 36))
    box((512, 312, 748, 444), "Multimodal Generate", ["gemini-helium Vision", "Raw imgs + tables + text", "Inline [file, p.X] cites"], (167, 139, 250))
    box((788, 312, 1072, 444), "Groundedness Audit", ["Checks numeric claims", "Loops back once if", "unsupported claim found"], (52, 211, 153))
    arrow((240, 378), (280, 378))
    arrow((472, 378), (512, 378))
    arrow((748, 378), (788, 378))

    # Rewrite loop indicator
    draw.line([(376, 444), (376, 488), (144, 488), (144, 444)], fill=(251, 191, 36), width=2)
    draw.text((178, 495), "Query Rewrite Loop (if relevance score < 0.45)", fill=(253, 224, 71), font=body_font)

    # Groundedness loop indicator
    draw.line([(930, 444), (930, 488), (630, 488), (630, 444)], fill=(52, 211, 153), width=2)
    draw.text((690, 495), "Self-Correction Loop (if grounded < 0.65)", fill=(110, 231, 183), font=body_font)

    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def build_sample_pdf(chart_png: bytes, out_path: Path) -> None:
    styles = getSampleStyleSheet()
    doc = SimpleDocTemplate(str(out_path), pagesize=letter, topMargin=0.7 * inch, bottomMargin=0.7 * inch)

    story = [
        Paragraph("Helios Cloud Systems — FY2026 Annual Performance Report", styles["Title"]),
        Spacer(1, 12),
        Paragraph("1. Executive Summary", styles["Heading2"]),
        Paragraph(
            "Helios Cloud Systems closed FY2026 with total annual revenue of $240 million, "
            "representing 48% year-over-year growth. Enterprise AI workloads accounted for 62% "
            "of net-new annual recurring revenue (ARR). Our zero-downtime migration to regional "
            "vector replicas reduced median global query latency from 410ms in Q1 to 168ms in Q4.",
            styles["BodyText"],
        ),
        Spacer(1, 12),
        Paragraph("2. Segment Margin & Latency Benchmarks", styles["Heading2"]),
        Spacer(1, 6),
    ]

    table_data = [
        ["Segment", "FY2026 Revenue", "Gross Margin", "p95 Latency", "SLA Uptime"],
        ["Core Compute", "$98M", "61.2%", "142ms", "99.95%"],
        ["Managed Postgres", "$54M", "68.4%", "89ms", "99.98%"],
        ["Enterprise AI Cloud", "$88M", "74.5%", "168ms", "99.99%"],
        ["Total / Blended", "$240M", "67.7%", "141ms", "99.97%"],
    ]
    tbl = Table(table_data, colWidths=[1.7 * inch, 1.2 * inch, 1.1 * inch, 1.1 * inch, 1.1 * inch])
    tbl.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1e293b")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("GRID", (0, 0), (-1, -1), 0.75, colors.HexColor("#64748b")),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f1f5f9")]),
                ("PADDING", (0, 0), (-1, -1), 6),
                ("ALIGN", (1, 1), (-1, -1), "RIGHT"),
            ]
        )
    )
    story.append(tbl)
    story.append(Spacer(1, 16))
    story.append(Paragraph("3. Quarterly Revenue Trajectory (Visual Figure)", styles["Heading2"]))
    story.append(Spacer(1, 8))
    story.append(RLImage(io.BytesIO(chart_png), width=6.4 * inch, height=3.47 * inch))
    story.append(Spacer(1, 8))
    story.append(
        Paragraph(
            "Note: The chart above illustrates the quarterly revenue ramp across FY2026. "
            "See Section 4 on page 2 for infrastructure policy and compliance targets.",
            styles["Italic"],
        )
    )

    # Page 2 prose
    from reportlab.platypus import PageBreak

    story.append(PageBreak())
    story.append(Paragraph("4. Reliability & Cost-Control Policy", styles["Heading2"]))
    story.append(
        Paragraph(
            "To avoid runaway cloud bills, every staging environment runs on CPU-only "
            "containers capped at 16 GB RAM with an ECR lifecycle policy retaining only the "
            "latest 1 container image. Monthly AWS budget alerts trigger at $1.00 USD before "
            "any paid resource scales beyond free-tier allowances.",
            styles["BodyText"],
        )
    )
    story.append(Spacer(1, 10))
    story.append(Paragraph("5. Retrieval Retention & Security", styles["Heading2"]))
    story.append(
        Paragraph(
            "All ingested document hashes use SHA-256 for idempotent deduplication. "
            "Uploaded images are resized to a maximum width of 1024 pixels before base64 "
            "storage in the Document Store. Access keys are rotated every 90 days.",
            styles["BodyText"],
        )
    )

    doc.build(story)


def build_notes_md(out_path: Path) -> None:
    content = """# LensRAG Engineering Notes & Hyperparameters

## Hybrid Search Configuration
We combine dense semantic search from Qdrant (`gemini-embedding-001`, 768 dimensions, manually L2-normalized) with sparse keyword retrieval via BM25Okapi using Reciprocal Rank Fusion (RRF).

- `rrf_k`: **60** (smoothing constant for rank fusion)
- `dense_weight`: **0.65**
- `sparse_weight`: **0.35**
- `chunk_size`: **800** characters with `chunk_overlap`: **120** characters

## Agentic Self-Correction Policy
1. **CRAG Context Grader**: Evaluates retrieved evidence using `gemini-3.5-flash-lite` structured JSON output. Context passes when `relevant == true` AND `score >= 0.45`.
2. **Query Rewrite Retry**: Triggered at most **1 time** (`MAX_RETRIEVAL_RETRIES=1`) when retrieval fails grading.
3. **Groundedness Audit**: Verifies every numeric claim and citation against retrieved context; triggers at most **1 regeneration pass** if `score < 0.65`.
4. **Credential Rotation Policy**: Rotate production API keys and Qdrant tokens every **90 days**.
"""
    out_path.write_text(content, encoding="utf-8")


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    chart_png = build_revenue_chart_png()
    diag_png = build_architecture_diagram_png()

    pdf_path = OUT_DIR / "q4_cloud_report.pdf"
    diag_path = OUT_DIR / "lensrag_architecture.png"
    md_path = OUT_DIR / "retrieval_notes.md"

    build_sample_pdf(chart_png, pdf_path)
    diag_path.write_bytes(diag_png)
    build_notes_md(md_path)

    print("Generated sample multimodal corpus:")
    for p in (pdf_path, diag_path, md_path):
        print(f"  - {p} ({p.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
