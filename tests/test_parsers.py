"""Unit tests for CPU-only multimodal parsers."""

from __future__ import annotations

import pytest

from app.ingestion.parsers import parse_file


def test_parse_markdown_text():
    doc_id, file_type, page_count, assets = parse_file(
        "notes.md",
        b"# Title\n\nHybrid search uses rrf_k = 60 and dense_weight = 0.65.\n" * 4,
        chunk_size=120,
        chunk_overlap=20,
    )
    assert doc_id
    assert file_type == "md"
    assert page_count == 1
    assert len(assets) >= 2
    assert all(a.modality == "text" for a in assets)
    assert all(a.summary for a in assets)


def test_parse_csv_as_markdown_table():
    csv_bytes = b"Segment,Revenue,Margin\nEnterprise AI,$88M,74.5%\nCore,$98M,61.2%\n"
    _, file_type, _, assets = parse_file("metrics.csv", csv_bytes)
    assert file_type == "csv"
    assert len(assets) == 1
    assert assets[0].modality == "table"
    assert "| Segment | Revenue | Margin |" in assets[0].raw_content


def test_parse_standalone_image(sample_png_bytes: bytes):
    _, file_type, page_count, assets = parse_file(
        "diagram.png", sample_png_bytes, max_image_width=200
    )
    assert file_type == "png"
    assert page_count == 1
    assert len(assets) == 1
    assert assets[0].modality == "image"
    assert assets[0].mime_type == "image/png"
    assert assets[0].metadata["width"] == 200


def test_parse_multimodal_pdf_splits_text_table_and_image(sample_pdf_bytes: bytes):
    _, file_type, page_count, assets = parse_file(
        "report.pdf", sample_pdf_bytes, min_extracted_image_px=80
    )
    assert file_type == "pdf"
    assert page_count == 1
    modalities = {a.modality for a in assets}
    assert "text" in modalities
    assert "table" in modalities
    assert "image" in modalities


def test_reject_unsupported_extension():
    with pytest.raises(ValueError, match="Unsupported file type"):
        parse_file("archive.zip", b"PK\x03\x04")
