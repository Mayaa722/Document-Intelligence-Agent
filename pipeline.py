"""Connect the team's modules: PDF bytes in, cited answer out.

ingest(): validate_pdf -> prepare_chunks -> Retriever.index_document
ask():    ChatAgent.ask
"""

from __future__ import annotations

import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from tempfile import TemporaryDirectory

from agent import AgentResult, ChatAgent, Turn
from config import AppConfig
from llm import LLM, FakeLLM, OllamaLLM
from pdf_processing import PDFValidationError, validate_pdf

# Codes not listed here (file too large, too many pages) already have a clear message.
UPLOAD_MESSAGES = {
    "EMPTY_FILE": "This file is empty.",
    "NOT_A_PDF": "This file is not a PDF.",
    "ENCRYPTED": "This PDF is password-protected. Remove the password and try again.",
    "CORRUPT": "This PDF is damaged and could not be opened.",
    "ZERO_PAGES": "This PDF has no pages.",
}
NO_TEXT_MESSAGE = "No readable text was found. If this is a scanned PDF, Tesseract must be installed."

ERROR_MESSAGES = {
    "llm_unavailable": "Cannot use Ollama. Check that it is running and the model is downloaded.",
    "llm_timeout": "The model took too long to answer. Try again or raise timeout_s in config.yaml.",
    "llm_truncated": "The model ran out of tokens before answering.",
    "retrieval_error": "Searching the document failed. Try uploading it again.",
}
DEFAULT_ERROR_MESSAGE = "The model could not answer right now. Please try again."


class UploadError(Exception):
    """The PDF cannot be used. The message is safe to show to the user."""


@dataclass(frozen=True)
class Document:
    doc_id: str
    index_id: str
    page_count: int
    warnings: list = field(default_factory=list)


def ingest(pdf_bytes: bytes, retriever, config: AppConfig,
           prepare: Callable[[Path], dict] | None = None) -> Document:
    """Check, chunk and index an uploaded PDF. Raises UploadError if it cannot be used."""
    with TemporaryDirectory() as folder:
        path = Path(folder) / "upload.pdf"
        path.write_bytes(pdf_bytes)

        check = validate_pdf(str(path), config.upload)
        if not check.ok:
            raise UploadError(UPLOAD_MESSAGES.get(check.error_code, check.message))

        if prepare is None:
            # Imported here because it needs tokenizers, which CI does not have.
            from prepare_chunks import prepare_chunks as prepare
        try:
            prepared = prepare(path)
        except PDFValidationError as exc:
            raise UploadError(UPLOAD_MESSAGES.get(exc.code, exc.message)) from exc

    if not any(c["text"].strip() for c in prepared["chunks"]):
        raise UploadError(NO_TEXT_MESSAGE)
    return Document(
        doc_id=prepared["doc_id"],
        index_id=retriever.index_document(prepared),
        page_count=check.page_count,
        warnings=prepared.get("warnings", []),
    )


def ask(question: str, document: Document, retriever, llm: LLM, config: AppConfig,
        history: Sequence[Turn] = ()) -> AgentResult:
    """Answer one question about an ingested document."""
    agent = ChatAgent(llm, retriever, doc_id=document.doc_id, index_id=document.index_id,
                      config=config.agent)
    return agent.ask(question, history)


def error_message(result: AgentResult) -> str | None:
    """Friendly text for the last error, or None. An answer can exist despite an error."""
    if not result.errors:
        return None
    return ERROR_MESSAGES.get(result.errors[-1], DEFAULT_ERROR_MESSAGE)


def ollama_llm(config: AppConfig) -> OllamaLLM:
    return OllamaLLM(config.model, host=config.ollama_url, timeout_s=config.timeout_s)


def demo_llm() -> FakeLLM:
    """No AI: quotes the best excerpt with its real page, so the app runs without Ollama."""
    return FakeLLM(_demo_reply, model="demo")


def _demo_reply(prompt: str) -> str:
    _, is_answer, rest = prompt.partition("\nExcerpts:\n")
    if not is_answer:  # follow-up or query rewrite: return the question unchanged
        return prompt.rpartition("uestion: ")[2].splitlines()[0]
    excerpts = rest.rpartition("\n\nQuestion: ")[0]
    label, _, text = excerpts.split("\n\n---\n\n")[0].partition("\n")
    page = re.search(r"\d+", label).group()
    return f"Demo mode, not a real AI answer. Closest text: {' '.join(text.split())[:300]} [p. {page}]"
