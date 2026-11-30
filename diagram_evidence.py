"""Page-linked evidence from authored captions and embedded images."""

import json
from collections import Counter
from dataclasses import dataclass, replace
from pathlib import Path

import pypdfium2 as pdfium
import pypdfium2.raw as pdfium_raw

from chunking import ChunkingConfig, LengthFn, chunk_page
from pdf_processing import PipelineConfig, ocr_image, tesseract_version

MIN_DIAGRAM_AREA = 0.10


@dataclass(frozen=True)
class DiagramText:
    page_number: int
    text: str
    source_type: str
    flags: tuple[str, ...] = ()


def load_captions(path: Path, page_count: int) -> list[DiagramText]:
    """Read a JSON object keyed by the input PDF's 1-based page numbers."""
    with path.open(encoding="utf-8-sig") as source:
        captions = json.load(source)
    if not isinstance(captions, dict):
        raise ValueError("Captions must be a JSON object keyed by PDF page number.")

    results = []
    for key, text in captions.items():
        if not key.isascii() or not key.isdecimal() or not 1 <= int(key) <= page_count:
            raise ValueError(f"Caption page {key!r} is outside this PDF's page range.")
        page = int(key)
        if key != str(page):
            raise ValueError(f"Use {str(page)!r} as the caption page key.")
        if not isinstance(text, str) or not text.strip():
            raise ValueError(f"Caption for page {page} must contain text.")
        results.append(DiagramText(page, text.strip(), "diagram_caption"))
    return sorted(results, key=lambda item: item.page_number)


def extract_image_labels(
    pdf_path: Path, pages: list[dict], config: PipelineConfig,
) -> tuple[list[DiagramText], list[str]]:
    """OCR large embedded images on pages already using their selectable text."""
    if tesseract_version() is None:
        return [], ["Diagram OCR was requested, but Tesseract is unavailable."]

    # Diagram labels are often sparse and lack a continuous reading order.
    ocr_config = replace(config, ocr_psm=11)
    results = []
    warnings = []
    with pdfium.PdfDocument(str(pdf_path)) as document:
        for extracted in pages:
            if extracted["quality"]["route"] != "text_layer":
                continue
            page_number = extracted["pdf_page_index"]
            page = document[page_number - 1]
            try:
                page_left, page_bottom, page_right, page_top = page.get_bbox()
                page_area = (page_right - page_left) * (page_top - page_bottom)
                if page_area <= 0:
                    continue
                for image in page.get_objects(filter=[pdfium_raw.FPDF_PAGEOBJ_IMAGE]):
                    left, bottom, right, top = image.get_bounds()
                    visible_width = max(0, min(right, page_right) - max(left, page_left))
                    visible_height = max(0, min(top, page_top) - max(bottom, page_bottom))
                    if visible_width * visible_height < MIN_DIAGRAM_AREA * page_area:
                        continue
                    try:
                        bitmap = image.get_bitmap(render=True)
                        with bitmap.to_pil() as raster, raster.convert("RGB") as rendered:
                            ocr_result = ocr_image(rendered, ocr_config)
                    except (pdfium.PdfiumError, OSError, RuntimeError) as exc:
                        warnings.append(f"Page {page_number} diagram OCR failed: {exc}")
                        continue
                    text = ocr_result["text"].strip()
                    if text:
                        confidence = ocr_result["mean_confidence"]
                        flags = ()
                        if confidence is not None and confidence < config.low_ocr_confidence:
                            flags = ("low_ocr_confidence",)
                        results.append(DiagramText(page_number, text, "diagram_ocr", flags))
            except pdfium.PdfiumError as exc:
                warnings.append(f"Page {page_number} diagram images could not be read: {exc}")
            finally:
                page.close()
    return results, warnings


def add_diagram_chunks(
    result: dict, evidence: list[DiagramText], config: ChunkingConfig, count_tokens: LengthFn,
) -> None:
    """Append page-linked evidence with IDs independent of the PDF text chunks."""
    chunks = result["chunks"]
    page_counts = Counter(chunk["pdf_page_index"] for chunk in chunks)
    source_counts: Counter[tuple[int, str]] = Counter()
    for item in evidence:
        key = (item.page_number, item.source_type)
        page = {
            "pdf_page_index": item.page_number,
            "text": item.text,
            "source": {"type": item.source_type},
            "quality": {"flags": item.flags},
        }
        for chunk in chunk_page(page, config, count_tokens, doc_id=result["doc_id"]):
            part = source_counts[key]
            chunk["chunk_id"] = f"{result['doc_id']}_p{item.page_number}_{item.source_type}_{part}"
            chunk["chunk_index"] = len(chunks)
            chunk["page_chunk_index"] = page_counts[item.page_number]
            # Captions and OCR labels have no offsets into the PDF's selectable text.
            chunk["char_start"] = None
            chunk["char_end"] = None
            page_counts[item.page_number] += 1
            source_counts[key] += 1
            chunks.append(chunk)
