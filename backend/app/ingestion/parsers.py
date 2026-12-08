"""CPU-only layout-aware parsers for plain text, Markdown, PDFs, and standalone images.

Every uploaded file is split into typed `RawAsset` buckets:
- `text`: narrative chunks split with `RecursiveCharacterTextSplitter`
- `table`: structured Markdown tables (from PDF `find_tables()` or `.csv` files)
- `image`: base64-encoded images, charts, figures, or vector-chart PDF pages
"""

from __future__ import annotations

import base64
import csv
import hashlib
import io
import logging
import uuid
from pathlib import Path

import pymupdf
from langchain_text_splitters import RecursiveCharacterTextSplitter
from PIL import Image

from app.schemas import RawAsset

logger = logging.getLogger(__name__)

SUPPORTED_TEXT_EXTS = {".txt", ".md", ".markdown"}
SUPPORTED_CSV_EXTS = {".csv"}
SUPPORTED_PDF_EXTS = {".pdf"}
SUPPORTED_IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".webp"}
SUPPORTED_EXTENSIONS = (
    SUPPORTED_TEXT_EXTS | SUPPORTED_CSV_EXTS | SUPPORTED_PDF_EXTS | SUPPORTED_IMAGE_EXTS
)


def compute_file_hash(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def make_document_id(file_hash: str) -> str:
    return str(uuid.uuid5(uuid.NAMESPACE_URL, f"lensrag-doc:{file_hash}"))


def make_asset_id(document_id: str, modality: str, page: int | None, idx: int) -> str:
    return str(
        uuid.uuid5(
            uuid.NAMESPACE_URL,
            f"lensrag-asset:{document_id}:{modality}:{page or 0}:{idx}",
        )
    )


def resize_and_encode_image(
    image_bytes: bytes, max_width: int = 1024
) -> tuple[str, str, int, int]:
    """Resize an image preserving aspect ratio and encode to base64.

    Uses PNG when alpha is present or when small/diagram-like (keeps chart text crisp),
    and JPEG for large opaque photos to stay lean inside SQLite and API payloads.
    """
    with Image.open(io.BytesIO(image_bytes)) as img:
        orig_format = (img.format or "").upper()
        has_alpha = img.mode in {"RGBA", "LA"} or (
            img.mode == "P" and "transparency" in img.info
        )

        if img.width > max_width:
            ratio = max_width / float(img.width)
            new_height = max(1, int(round(img.height * ratio)))
            img = img.resize((max_width, new_height), Image.Resampling.LANCZOS)

        buf = io.BytesIO()
        if orig_format in {"JPEG", "JPG"} and not has_alpha:
            img = img.convert("RGB")
            img.save(buf, format="JPEG", quality=86, optimize=True)
            mime_type = "image/jpeg"
        elif orig_format == "WEBP" and not has_alpha:
            img = img.convert("RGB")
            img.save(buf, format="WEBP", quality=86)
            mime_type = "image/webp"
        else:
            img = img.convert("RGBA" if has_alpha else "RGB")
            img.save(buf, format="PNG", optimize=True)
            mime_type = "image/png"

        b64 = base64.b64encode(buf.getvalue()).decode("utf-8")
        return b64, mime_type, img.width, img.height


def _bbox_overlaps(
    block: tuple[float, float, float, float],
    table_bbox: tuple[float, float, float, float],
    threshold: float = 0.5,
) -> bool:
    """Return True if a text block mostly lies inside a detected table bounding box."""
    x0 = max(block[0], table_bbox[0])
    y0 = max(block[1], table_bbox[1])
    x1 = min(block[2], table_bbox[2])
    y1 = min(block[3], table_bbox[3])
    if x1 <= x0 or y1 <= y0:
        return False
    inter_area = (x1 - x0) * (y1 - y0)
    block_area = max(1.0, (block[2] - block[0]) * (block[3] - block[1]))
    return (inter_area / block_area) >= threshold


def _csv_to_markdown(csv_text: str, max_rows_per_chunk: int = 40) -> list[str]:
    """Convert CSV rows into Markdown table chunks preserving header rows."""
    reader = list(csv.reader(io.StringIO(csv_text)))
    if not reader:
        return []
    header = [cell.strip() for cell in reader[0]]
    body = [row for row in reader[1:] if any(cell.strip() for cell in row)]
    if not body:
        return ["| " + " | ".join(header) + " |"]

    tables: list[str] = []
    sep = "| " + " | ".join("---" for _ in header) + " |"
    head = "| " + " | ".join(header) + " |"
    for start in range(0, len(body), max_rows_per_chunk):
        chunk_rows = body[start : start + max_rows_per_chunk]
        lines = [head, sep]
        for row in chunk_rows:
            padded = row + [""] * max(0, len(header) - len(row))
            lines.append("| " + " | ".join(c.strip().replace("\n", " ") for c in padded[: len(header)]) + " |")
        tables.append("\n".join(lines))
    return tables


def parse_file(
    filename: str,
    file_bytes: bytes,
    *,
    chunk_size: int = 800,
    chunk_overlap: int = 120,
    max_image_width: int = 1024,
    min_extracted_image_px: int = 100,
) -> tuple[str, str, int | None, list[RawAsset]]:
    """Parse an uploaded file into `(document_id, file_type, page_count, assets)`."""
    ext = Path(filename).suffix.lower()
    if ext not in SUPPORTED_EXTENSIONS:
        raise ValueError(
            f"Unsupported file type '{ext}'. Supported types: {sorted(SUPPORTED_EXTENSIONS)}"
        )

    file_hash = compute_file_hash(file_bytes)
    doc_id = make_document_id(file_hash)
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
    )

    if ext in SUPPORTED_TEXT_EXTS:
        text = file_bytes.decode("utf-8", errors="replace").strip()
        if not text:
            return doc_id, ext.lstrip("."), 1, []
        chunks = splitter.split_text(text)
        assets = [
            RawAsset(
                asset_id=make_asset_id(doc_id, "text", 1, idx),
                document_id=doc_id,
                filename=filename,
                file_type=ext.lstrip("."),
                modality="text",
                page_number=1,
                element_index=idx,
                raw_content=chunk,
                mime_type="text/markdown" if ext in {".md", ".markdown"} else "text/plain",
                summary=chunk,
                metadata={"char_length": len(chunk)},
            )
            for idx, chunk in enumerate(chunks)
            if chunk.strip()
        ]
        return doc_id, ext.lstrip("."), 1, assets

    if ext in SUPPORTED_CSV_EXTS:
        csv_text = file_bytes.decode("utf-8", errors="replace").strip()
        md_tables = _csv_to_markdown(csv_text)
        assets = [
            RawAsset(
                asset_id=make_asset_id(doc_id, "table", 1, idx),
                document_id=doc_id,
                filename=filename,
                file_type="csv",
                modality="table",
                page_number=1,
                element_index=idx,
                raw_content=md,
                mime_type="text/markdown",
                metadata={"table_part": idx + 1, "total_parts": len(md_tables)},
            )
            for idx, md in enumerate(md_tables)
        ]
        return doc_id, "csv", 1, assets

    if ext in SUPPORTED_IMAGE_EXTS:
        b64, mime_type, w, h = resize_and_encode_image(file_bytes, max_width=max_image_width)
        asset = RawAsset(
            asset_id=make_asset_id(doc_id, "image", 1, 0),
            document_id=doc_id,
            filename=filename,
            file_type=ext.lstrip("."),
            modality="image",
            page_number=1,
            element_index=0,
            raw_content=b64,
            mime_type=mime_type,
            metadata={"width": w, "height": h, "kind": "standalone_image"},
        )
        return doc_id, ext.lstrip("."), 1, [asset]

    # PDF layout-aware parsing with PyMuPDF (CPU-only)
    return _parse_pdf(
        doc_id=doc_id,
        filename=filename,
        file_bytes=file_bytes,
        splitter=splitter,
        max_image_width=max_image_width,
        min_extracted_image_px=min_extracted_image_px,
    )


def _parse_pdf(
    *,
    doc_id: str,
    filename: str,
    file_bytes: bytes,
    splitter: RecursiveCharacterTextSplitter,
    max_image_width: int,
    min_extracted_image_px: int,
) -> tuple[str, str, int, list[RawAsset]]:
    assets: list[RawAsset] = []
    seen_xrefs: set[int] = set()
    text_idx = 0
    table_idx = 0
    image_idx = 0

    with pymupdf.open(stream=file_bytes, filetype="pdf") as pdf:
        page_count = len(pdf)
        for page_i in range(page_count):
            page = pdf[page_i]
            page_num = page_i + 1
            table_bboxes: list[tuple[float, float, float, float]] = []

            # 1) Extract structured tables as Markdown
            try:
                tables_finder = page.find_tables()
                detected_tables = tables_finder.tables if tables_finder else []
            except Exception as exc:
                logger.warning("Table detection failed on %s p.%d: %s", filename, page_num, exc)
                detected_tables = []

            for tbl in detected_tables:
                try:
                    md = (tbl.to_markdown() or "").strip()
                except Exception:
                    md = ""
                if not md or len(md) < 15:
                    continue
                if tbl.bbox:
                    table_bboxes.append(tuple(tbl.bbox))
                assets.append(
                    RawAsset(
                        asset_id=make_asset_id(doc_id, "table", page_num, table_idx),
                        document_id=doc_id,
                        filename=filename,
                        file_type="pdf",
                        modality="table",
                        page_number=page_num,
                        element_index=table_idx,
                        raw_content=md,
                        mime_type="text/markdown",
                        metadata={"rows": getattr(tbl, "row_count", None)},
                    )
                )
                table_idx += 1

            # 2) Extract narrative text blocks excluding areas already captured as tables
            raw_blocks = page.get_text("blocks") or []
            narrative_parts: list[str] = []
            for blk in raw_blocks:
                # block tuple: (x0, y0, x1, y1, text, block_no, block_type)
                if len(blk) >= 7 and blk[6] != 0:
                    continue
                blk_bbox = (blk[0], blk[1], blk[2], blk[3])
                if any(_bbox_overlaps(blk_bbox, tb) for tb in table_bboxes):
                    continue
                blk_text = (blk[4] or "").strip()
                if blk_text:
                    narrative_parts.append(blk_text)

            page_text = "\n\n".join(narrative_parts).strip()
            if page_text:
                for chunk in splitter.split_text(page_text):
                    chunk = chunk.strip()
                    if not chunk:
                        continue
                    assets.append(
                        RawAsset(
                            asset_id=make_asset_id(doc_id, "text", page_num, text_idx),
                            document_id=doc_id,
                            filename=filename,
                            file_type="pdf",
                            modality="text",
                            page_number=page_num,
                            element_index=text_idx,
                            raw_content=chunk,
                            mime_type="text/plain",
                            summary=chunk,
                            metadata={"char_length": len(chunk)},
                        )
                    )
                    text_idx += 1

            # 3) Extract embedded raster images / charts (deduplicated & filtered)
            page_images_added = 0
            for img_info in page.get_images(full=True):
                xref = img_info[0]
                if xref in seen_xrefs:
                    continue
                seen_xrefs.add(xref)
                try:
                    extracted = pdf.extract_image(xref)
                    img_bytes = extracted.get("image")
                    width = extracted.get("width", 0)
                    height = extracted.get("height", 0)
                    if not img_bytes or width < min_extracted_image_px or height < min_extracted_image_px:
                        continue
                    b64, mime_type, rw, rh = resize_and_encode_image(
                        img_bytes, max_width=max_image_width
                    )
                    assets.append(
                        RawAsset(
                            asset_id=make_asset_id(doc_id, "image", page_num, image_idx),
                            document_id=doc_id,
                            filename=filename,
                            file_type="pdf",
                            modality="image",
                            page_number=page_num,
                            element_index=image_idx,
                            raw_content=b64,
                            mime_type=mime_type,
                            metadata={
                                "width": rw,
                                "height": rh,
                                "xref": xref,
                                "kind": "embedded_pdf_image",
                            },
                        )
                    )
                    image_idx += 1
                    page_images_added += 1
                except Exception as exc:
                    logger.warning("Image extract failed on %s p.%d xref=%s: %s", filename, page_num, xref, exc)

            # 4) Capture vector-drawn charts/diagrams if page has many drawings and no raster image
            if page_images_added == 0:
                try:
                    drawings = page.get_drawings() or []
                except Exception:
                    drawings = []
                # Exclude simple table borders: require substantial vector primitives beyond tables
                min_drawings = 12 if not detected_tables else 25
                if len(drawings) >= min_drawings:
                    pix = page.get_pixmap(matrix=pymupdf.Matrix(1.5, 1.5), alpha=False)
                    png_bytes = pix.tobytes("png")
                    b64, mime_type, rw, rh = resize_and_encode_image(
                        png_bytes, max_width=max_image_width
                    )
                    assets.append(
                        RawAsset(
                            asset_id=make_asset_id(doc_id, "image", page_num, image_idx),
                            document_id=doc_id,
                            filename=filename,
                            file_type="pdf",
                            modality="image",
                            page_number=page_num,
                            element_index=image_idx,
                            raw_content=b64,
                            mime_type=mime_type,
                            metadata={
                                "width": rw,
                                "height": rh,
                                "kind": "rendered_vector_page",
                                "drawing_count": len(drawings),
                            },
                        )
                    )
                    image_idx += 1

    return doc_id, "pdf", page_count, assets
