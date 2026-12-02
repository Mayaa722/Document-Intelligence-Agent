from pathlib import Path

import pytest
from conftest import FakeRetriever, chunk

import pipeline
from agent import Turn
from config import load_config
from llm import FakeLLM, LLMTimeoutError, LLMUnavailableError

PDF = (Path(__file__).parent / "sample_mixed_digital_scanned.pdf").read_bytes()
DOC = pipeline.Document(doc_id="doc", index_id="idx", page_count=3)


class FakeIndex(FakeRetriever):
    def index_document(self, prepared):
        self.indexed = prepared
        return "idx"


@pytest.fixture
def config(monkeypatch):
    for name in ("QWEN_MODEL", "OLLAMA_URL", "LLM_TIMEOUT_S"):
        monkeypatch.delenv(name, raising=False)
    return load_config()


def prepared(text="Threads share memory."):
    return {"doc_id": "doc", "chunks": [chunk(1, 0, text)], "warnings": ["w"]}


def test_ingest_indexes_pdf_and_deletes_temp_file(config):
    seen = []

    def prepare(path):
        assert path.read_bytes() == PDF
        seen.append(path)
        return prepared()

    retriever = FakeIndex()
    doc = pipeline.ingest(PDF, retriever, config, prepare)
    assert (doc.doc_id, doc.index_id, doc.warnings) == ("doc", "idx", ["w"])
    assert doc.page_count > 0
    assert retriever.indexed == prepared()
    assert not seen[0].exists()


@pytest.mark.parametrize(("data", "message"), [
    (b"", "empty"), (b"hello", "not a PDF"), (b"%PDF-1.4 broken", "damaged"),
])
def test_bad_file_is_rejected_before_chunking(config, data, message):
    def prepare(path):
        raise AssertionError("must not be called")

    with pytest.raises(pipeline.UploadError, match=message):
        pipeline.ingest(data, FakeIndex(), config, prepare)


def test_pdf_without_text_is_rejected(config):
    with pytest.raises(pipeline.UploadError, match="No readable text"):
        pipeline.ingest(PDF, FakeIndex(), config, lambda path: prepared("  "))


def test_answer_with_citation(config):
    retriever = FakeIndex(default=[chunk(2, 0.8)])
    result = pipeline.ask("What?", DOC, retriever, FakeLLM(["Shared memory [p. 2]."]), config)
    assert result.citations == [2]
    assert pipeline.error_message(result) is None


def test_not_found_gives_closest_pages(config):
    retriever = FakeIndex(default=[chunk(3, 0.05)])
    result = pipeline.ask("What?", DOC, retriever, FakeLLM(["other words"]), config)
    assert result.not_found
    assert result.closest_pages == [3]


@pytest.mark.parametrize(("error", "message"), [
    (LLMUnavailableError("down"), "Ollama"), (LLMTimeoutError("slow"), "too long"),
])
def test_llm_errors_have_friendly_messages(config, error, message):
    retriever = FakeIndex(default=[chunk(1, 0.8)])
    result = pipeline.ask("What?", DOC, retriever, FakeLLM([error]), config)
    assert message in pipeline.error_message(result)


def test_demo_llm_quotes_best_chunk_and_handles_history(config):
    retriever = FakeIndex(default=[chunk(4, 0.8, "Best text"), chunk(2, 0.5, "Other")])
    result = pipeline.ask("And registers?", DOC, retriever, pipeline.demo_llm(), config,
                          [Turn("What is a thread?", "A unit of work.")])
    assert result.standalone_question == "And registers?"
    assert result.citations == [4]
    assert "Best text" in result.answer
    assert "Other" not in result.answer


def test_demo_llm_not_found(config):
    retriever = FakeIndex(default=[chunk(1, 0.1)])
    result = pipeline.ask("What?", DOC, retriever, pipeline.demo_llm(), config)
    assert result.not_found


def test_environment_overrides_yaml(config, monkeypatch):
    assert config.model == "qwen3:4b-instruct"
    monkeypatch.setenv("OLLAMA_URL", "http://ollama:11434")
    monkeypatch.setenv("LLM_TIMEOUT_S", "300")
    llm = pipeline.ollama_llm(load_config())
    assert (llm.host, llm.timeout_s) == ("http://ollama:11434", 300)
