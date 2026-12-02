"""Small LLM client: Ollama (Qwen3-4B) for real runs, FakeLLM for tests and CI.

Both classes have the same interface: ``generate(prompt, ...) -> LLMResult``.
CI must never talk to Ollama, so tests only use ``FakeLLM``.
"""

from __future__ import annotations

import json
import os
import re
import time
import urllib.error
import urllib.request
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Protocol

# Pinned model. Change it here (and in the MLflow params) when upgrading.
# qwen3:4b-instruct = Qwen3-4B without "thinking" (Ollama ID 0edcdef34593, Q4_K_M).
# Plain qwen3:4b always thinks first: ~4 s per answer and 40 s+ per rewrite.
DEFAULT_MODEL = os.environ.get("QWEN_MODEL", "qwen3:4b-instruct")
# 127.0.0.1, not "localhost": on Windows "localhost" tries IPv6 first and adds ~2 s
# to every call. In docker-compose set OLLAMA_URL=http://ollama:11434.
# (Not OLLAMA_HOST: the Ollama server itself reads that one, in a different format.)
DEFAULT_HOST = os.environ.get("OLLAMA_URL", "http://127.0.0.1:11434")
DEFAULT_TIMEOUT_S = float(os.environ.get("LLM_TIMEOUT_S", "120"))
# Extra tokens allowed for hidden thinking. 0 for the instruct model;
# set LLM_REASONING_TOKENS=2048 or so if you switch to a thinking model.
DEFAULT_REASONING_TOKENS = int(os.environ.get("LLM_REASONING_TOKENS", "0"))

# A full <think>...</think> block, or a dangling "...</think>" with no opening tag.
_THINK_BLOCK = re.compile(r"<think>.*?</think>|\A.*</think>", re.DOTALL)


class LLMError(RuntimeError):
    """Base error. ``kind`` is a short label used for monitoring (errors by type)."""

    kind = "llm_error"


class LLMTimeoutError(LLMError):
    kind = "llm_timeout"


class LLMUnavailableError(LLMError):
    kind = "llm_unavailable"


class LLMTruncatedError(LLMError):
    kind = "llm_truncated"


@dataclass(frozen=True)
class LLMResult:
    text: str
    model: str
    prompt_tokens: int = 0
    completion_tokens: int = 0
    latency_s: float = 0.0

    @property
    def tokens_per_sec(self) -> float:
        return self.completion_tokens / self.latency_s if self.latency_s > 0 else 0.0


class LLM(Protocol):
    model: str

    def generate(
        self, prompt: str, *, system: str | None = None,
        temperature: float = 0.0, max_tokens: int = 512,
    ) -> LLMResult: ...


class OllamaLLM:
    """Calls a local Ollama server. No extra dependencies (uses urllib)."""

    def __init__(self, model: str = DEFAULT_MODEL, *, host: str = DEFAULT_HOST,
                 timeout_s: float = DEFAULT_TIMEOUT_S,
                 reasoning_tokens: int = DEFAULT_REASONING_TOKENS) -> None:
        self.model = model
        self.host = host.rstrip("/")
        self.timeout_s = timeout_s
        self.reasoning_tokens = reasoning_tokens

    def generate(self, prompt: str, *, system: str | None = None,
                 temperature: float = 0.0, max_tokens: int = 512) -> LLMResult:
        # Note: "think": false does NOT stop qwen3:4b from thinking; it only makes the
        # thinking leak into the answer. So we let Ollama return it in a separate
        # field and give it its own token allowance on top of max_tokens.
        payload = {
            "model": self.model,
            "prompt": prompt,
            "stream": False,
            "options": {"temperature": temperature,
                        "num_predict": max_tokens + self.reasoning_tokens},
        }
        if system:
            payload["system"] = system
        request = urllib.request.Request(
            f"{self.host}/api/generate",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        start = time.perf_counter()
        try:
            with urllib.request.urlopen(request, timeout=self.timeout_s) as response:
                body = json.loads(response.read().decode("utf-8"))
        except TimeoutError as exc:
            raise LLMTimeoutError(f"Ollama did not answer within {self.timeout_s}s") from exc
        except urllib.error.URLError as exc:
            if isinstance(exc.reason, TimeoutError):
                raise LLMTimeoutError(f"Ollama did not answer within {self.timeout_s}s") from exc
            raise LLMUnavailableError(f"Cannot reach Ollama at {self.host}: {exc.reason}") from exc
        latency = time.perf_counter() - start

        if "error" in body:
            raise LLMError(f"Ollama error: {body['error']}")
        text = clean_output(body.get("response", ""))
        if not text and body.get("done_reason") == "length":
            raise LLMTruncatedError("Ran out of tokens while thinking; raise reasoning_tokens")
        # Prefer Ollama's own generation time for tokens/sec; fall back to wall time.
        eval_s = body.get("eval_duration", 0) / 1e9
        return LLMResult(
            text=text,
            model=self.model,
            prompt_tokens=int(body.get("prompt_eval_count", 0)),
            completion_tokens=int(body.get("eval_count", 0)),
            latency_s=eval_s if eval_s > 0 else latency,
        )


class FakeLLM:
    """Deterministic stand-in for tests and CI.

    ``responses`` is either a list of strings (returned in order) or a function
    ``(prompt) -> str``. A response that is an exception instance is raised instead.
    Every prompt is recorded in ``calls`` so tests can check what was sent.
    """

    def __init__(self, responses: Sequence[str | Exception] | Callable[[str], str] = (),
                 *, model: str = "fake-llm") -> None:
        self.model = model
        self._responses = responses if callable(responses) else list(responses)
        self.calls: list[str] = []

    def generate(self, prompt: str, *, system: str | None = None,
                 temperature: float = 0.0, max_tokens: int = 512) -> LLMResult:
        self.calls.append(prompt)
        if callable(self._responses):
            reply = self._responses(prompt)
        elif self._responses:
            reply = self._responses.pop(0)
        else:
            raise AssertionError("FakeLLM ran out of responses")
        if isinstance(reply, Exception):
            raise reply
        return LLMResult(text=clean_output(reply), model=self.model,
                         prompt_tokens=len(prompt.split()),
                         completion_tokens=len(reply.split()), latency_s=0.01)


def clean_output(text: str) -> str:
    """Drop any <think>...</think> block Qwen3 may still emit and trim spaces."""
    return _THINK_BLOCK.sub("", text).strip()
