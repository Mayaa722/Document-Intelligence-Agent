import io
import json
import urllib.error

import pytest

import llm as llm_module
from llm import (
    FakeLLM,
    LLMTimeoutError,
    LLMTruncatedError,
    LLMUnavailableError,
    OllamaLLM,
    clean_output,
)
from prompts import render_prompt


def test_fake_llm_returns_in_order_and_records_calls():
    fake = FakeLLM(["one", "two"])
    assert fake.generate("a").text == "one"
    assert fake.generate("b").text == "two"
    assert fake.calls == ["a", "b"]
    with pytest.raises(AssertionError):
        fake.generate("c")


def test_fake_llm_accepts_function():
    fake = FakeLLM(lambda p: p.upper())
    assert fake.generate("hi").text == "HI"


def test_clean_output_strips_think_block():
    assert clean_output("<think>hmm\nlong</think>\n Answer [p. 1]") == "Answer [p. 1]"


class _Response(io.BytesIO):
    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


def test_ollama_parses_response_and_stats(monkeypatch):
    sent = {}

    def fake_urlopen(request, timeout):
        sent["body"] = json.loads(request.data)
        sent["timeout"] = timeout
        return _Response(json.dumps({
            "response": "Answer [p. 2]", "prompt_eval_count": 50,
            "eval_count": 20, "eval_duration": 2_000_000_000,
        }).encode())

    monkeypatch.setattr(llm_module.urllib.request, "urlopen", fake_urlopen)
    out = OllamaLLM("qwen3:4b", timeout_s=7, reasoning_tokens=0).generate("prompt", max_tokens=99)
    assert out.text == "Answer [p. 2]"
    assert out.completion_tokens == 20 and out.tokens_per_sec == 10.0
    assert sent["timeout"] == 7
    assert sent["body"]["model"] == "qwen3:4b"
    assert sent["body"]["options"]["num_predict"] == 99
    assert sent["body"]["stream"] is False


@pytest.mark.parametrize("exc", [TimeoutError("t"), urllib.error.URLError(TimeoutError("t"))])
def test_ollama_timeout_maps_to_llm_timeout(monkeypatch, exc):
    def boom(request, timeout):
        raise exc
    monkeypatch.setattr(llm_module.urllib.request, "urlopen", boom)
    with pytest.raises(LLMTimeoutError) as info:
        OllamaLLM().generate("p")
    assert info.value.kind == "llm_timeout"


def test_ollama_down_maps_to_unavailable(monkeypatch):
    def boom(request, timeout):
        raise urllib.error.URLError(ConnectionRefusedError("refused"))
    monkeypatch.setattr(llm_module.urllib.request, "urlopen", boom)
    with pytest.raises(LLMUnavailableError):
        OllamaLLM().generate("p")


def test_prompts_render_and_contain_rules():
    text = render_prompt("qa_v1", context="[p. 1]\nabc $5", question="Q?")
    assert "NOT_FOUND" in text and "[p. 4]" in text and "abc $5" in text and "Q?" in text
    with pytest.raises(KeyError):
        render_prompt("qa_v1", question="missing context")
    with pytest.raises(FileNotFoundError):
        render_prompt("qa_v999")


def test_clean_output_strips_dangling_think_close():
    assert clean_output("Hmm, the user wants...\n</think>\n\nNOT_FOUND") == "NOT_FOUND"


def test_ollama_adds_reasoning_allowance_and_detects_truncation(monkeypatch):
    sent = {}

    def fake_urlopen(request, timeout):
        sent["body"] = json.loads(request.data)
        return _Response(json.dumps({"response": "", "thinking": "long...",
                                     "done_reason": "length", "eval_count": 300}).encode())

    monkeypatch.setattr(llm_module.urllib.request, "urlopen", fake_urlopen)
    with pytest.raises(LLMTruncatedError) as info:
        OllamaLLM(reasoning_tokens=256).generate("p", max_tokens=64)
    assert sent["body"]["options"]["num_predict"] == 320
    assert "think" not in sent["body"]
    assert info.value.kind == "llm_truncated"


def test_qa_v2_tells_model_to_ignore_numbers_in_text():
    text = render_prompt("qa_v2", context="[p. 2]\nSlide 4.4 Spell checking", question="Q?")
    assert "ONLY the number in its [p. N] label" in text and "NOT_FOUND" in text


def test_followup_v2_keeps_the_question_topic():
    text = render_prompt("followup_v2", history="User: Q1\nAssistant: A1", question="What else?")
    assert "TOPIC of the earlier question, not to the answer" in text
    assert "copy it EXACTLY" in text
    assert text.rstrip().endswith("Last question: What else?\n\nStandalone question:")
