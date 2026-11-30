from __future__ import annotations

import argparse
from hashlib import file_digest
from pathlib import Path

from tokenizers import Tokenizer

from chunking import ChunkingConfig, chunk_document, save_chunks_json
from diagram_evidence import add_diagram_chunks, extract_image_labels, load_captions
from pdf_processing import CleaningConfig, PDFValidationError, PipelineConfig, process_pdf

TOKENIZER_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
CHUNK_SIZE = 200
CHUNK_OVERLAP = 40


def prepare_chunks(
    pdf_path: Path, *, captions_path: Path | None = None, ocr_images: bool = False,
) -> dict:
    """Return page-linked chunks ready for MiniLM embedding."""
    with pdf_path.open("rb") as source:
        doc_id = file_digest(source, "sha256").hexdigest()

    # Bare numbers can be evidence, so keep them in the text.
    pdf_config = PipelineConfig(cleaning=CleaningConfig(extract_page_numbers=False))
    pages = process_pdf(str(pdf_path), doc_id=doc_id, config=pdf_config)
    evidence = load_captions(captions_path, pages["page_count"]) if captions_path else []

    tokenizer = Tokenizer.from_pretrained(TOKENIZER_MODEL)
    tokenizer.no_truncation()
    tokenizer.no_padding()

    def count_tokens(text: str) -> int:
        return len(tokenizer.encode(text, add_special_tokens=False).ids)

    config = ChunkingConfig(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        length_unit="tokens",
    )
    result = chunk_document(pages, config=config, length_function=count_tokens)
    result["config"]["tokenizer"] = TOKENIZER_MODEL
    result["warnings"] = pages["warnings"] + result["warnings"]
    if ocr_images:
        labels, warnings = extract_image_labels(pdf_path, pages["pages"], pdf_config)
        evidence.extend(labels)
        result["warnings"].extend(warnings)
    if evidence:
        add_diagram_chunks(result, evidence, config, count_tokens)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare page-linked chunks from a PDF.")
    parser.add_argument("pdf", type=Path, help="Source PDF.")
    parser.add_argument("--output", required=True, type=Path, help="Destination JSON file.")
    parser.add_argument("--captions", type=Path, help="Page-numbered diagram captions in JSON.")
    parser.add_argument("--ocr-images", action="store_true", help="OCR large embedded images.")
    args = parser.parse_args()
    if args.output.resolve() == args.pdf.resolve():
        parser.error("--output must be different from the input PDF")
    if args.captions and args.output.resolve() == args.captions.resolve():
        parser.error("--output must be different from the captions file")
    try:
        result = prepare_chunks(args.pdf, captions_path=args.captions, ocr_images=args.ocr_images)
        save_chunks_json(result, str(args.output))
    except (OSError, ValueError, PDFValidationError) as exc:
        parser.exit(1, f"{exc}\n")


if __name__ == "__main__":
    main()
