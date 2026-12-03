"""Chat agent: answer questions from one document with [p. N] citations.

Flow (at most ``max_llm_calls`` LLM calls, default 3):
  1. If there is chat history, rewrite the follow-up into a standalone question.
  2. retrieve(query) -> top-k chunks.
  3. If top-1 score < threshold: rewrite the query and retrieve again (up to
     ``max_attempts`` retrievals). If still too low: "not found" with the
     closest pages, WITHOUT calling the LLM.
  4. Answer from the chunks only, with [p. N] citations.
  5. Self-check: remove citations to pages that were not retrieved and flag it.

The retriever is anything with Manar's ``Retriever.search`` signature, so tests
can pass a fake one and this module never imports chromadb.
"""

from __future__ import annotations

import json
import logging
import re
import time
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field
from typing import Protocol

from llm import LLM, LLMError
from prompts import render_prompt

NOT_FOUND_TOKEN = "NOT_FOUND"
NOT_FOUND_MESSAGE = "I couldn't find this in the document."
ERROR_MESSAGE = "Sorry, the model could not answer right now. Please try again."

metrics_log = logging.getLogger("doc_agent.metrics")

# Matches [p. 4], [p.4], [pp. 3-5], [p. 2, 7]
_CITATION = re.compile(r"\[\s*pp?\.\s*(\d+(?:\s*(?:,|-|–)\s*\d+)*)\s*\]", re.IGNORECASE)


class Retriever(Protocol):
    def search(self, question: str, *, doc_id: str, index_id: str, top_k: int = 5) -> list[dict]: ...


@dataclass(frozen=True)
class AgentConfig:
    top_k: int = 5
    threshold: float = 0.20          # tuned: evaluate_answers.py sweep (MLflow "pdf-answers")
    max_attempts: int = 2            # retrievals per question (1 retry)
    max_llm_calls: int = 3           # each Qwen call is slow on a laptop
    history_turns: int = 5
    qa_prompt: str = "qa_v2"          # v2 fixes slide numbers read as pages (MLflow "pdf-answers")
    followup_prompt: str = "followup_v2"
    query_rewrite_prompt: str = "query_rewrite_v1"
    max_answer_tokens: int = 512


@dataclass
class Turn:
    question: str
    answer: str


@dataclass
class AgentResult:
    answer: str
    citations: list[int] = field(default_factory=list)
    retrieved: list[dict] = field(default_factory=list)
    top_score: float | None = None
    not_found: bool = False
    closest_pages: list[int] = field(default_factory=list)
    citation_check_failed: bool = False
    invalid_citations: list[int] = field(default_factory=list)
    standalone_question: str = ""
    queries: list[str] = field(default_factory=list)
    steps: int = 0                   # LLM calls made
    retries: int = 0                 # extra retrievals after the first
    latency: dict[str, float] = field(default_factory=dict)
    tokens_per_sec: float | None = None
    errors: list[str] = field(default_factory=list)

    def to_log_record(self) -> dict:
        """Metadata for monitoring. Never includes document or question text."""
        return {
            "top_score": self.top_score,
            "not_found": self.not_found,
            "citation_check_failed": self.citation_check_failed,
            "n_citations": len(self.citations),
            "n_invalid_citations": len(self.invalid_citations),
            "n_retrieved": len(self.retrieved),
            "steps": self.steps,
            "retries": self.retries,
            "latency": dict(self.latency),
            "tokens_per_sec": self.tokens_per_sec,
            "errors": list(self.errors),
        }

    def to_dict(self) -> dict:
        return asdict(self)


class ChatAgent:
    def __init__(self, llm: LLM, retriever: Retriever, *, doc_id: str, index_id: str,
                 config: AgentConfig | None = None) -> None:
        self.llm = llm
        self.retriever = retriever
        self.doc_id = doc_id
        self.index_id = index_id
        self.config = config or AgentConfig()

    def ask(self, question: str, history: Sequence[Turn] = ()) -> AgentResult:
        cfg = self.config
        start = time.perf_counter()
        result = AgentResult(answer="")
        latency = {"rewrite_s": 0.0, "retrieval_s": 0.0, "generation_s": 0.0}
        gen_tokens, gen_time = 0, 0.0

        def call_llm(prompt_name: str, stage: str, max_tokens: int, **values: str) -> str | None:
            nonlocal gen_tokens, gen_time
            if result.steps >= cfg.max_llm_calls:
                return None
            result.steps += 1
            t0 = time.perf_counter()
            try:
                out = self.llm.generate(render_prompt(prompt_name, **values), max_tokens=max_tokens)
            except LLMError as exc:
                result.errors.append(exc.kind)
                return None
            finally:
                latency[stage] += time.perf_counter() - t0
            gen_tokens += out.completion_tokens
            gen_time += out.latency_s
            return out.text

        # 1. Follow-up rewrite (only when there is history). Keep one call for the answer.
        standalone = question.strip()
        recent = list(history)[-cfg.history_turns:]
        if recent and cfg.max_llm_calls >= 2:
            rewritten = call_llm(cfg.followup_prompt, "rewrite_s", 128,
                                 history=_format_history(recent), question=standalone)
            if rewritten:
                standalone = _first_line(rewritten)
        result.standalone_question = standalone

        # 2-3. Retrieve, retry with a rewritten query if the best chunk is too weak.
        best: list[dict] = []
        query = standalone
        for attempt in range(cfg.max_attempts):
            if attempt > 0:
                # Only rewrite if a call is still left for the answer afterwards.
                if cfg.max_llm_calls - result.steps < 2:
                    break
                rewritten = call_llm(cfg.query_rewrite_prompt, "rewrite_s", 64, question=standalone)
                if not rewritten or _first_line(rewritten) in result.queries:
                    break
                query = _first_line(rewritten)
                result.retries += 1
            result.queries.append(query)
            t0 = time.perf_counter()
            try:
                chunks = self.retriever.search(query, doc_id=self.doc_id, index_id=self.index_id,
                                               top_k=cfg.top_k)
            except Exception:  # noqa: BLE001 - any retrieval failure is reported, not raised
                result.errors.append("retrieval_error")
                latency["retrieval_s"] += time.perf_counter() - t0
                break
            latency["retrieval_s"] += time.perf_counter() - t0
            if _top(chunks) > _top(best) or not best:
                best = chunks
            if _top(best) >= cfg.threshold:
                break

        result.retrieved = best
        result.top_score = _top(best) if best else None
        result.closest_pages = _unique_pages(best)

        if "retrieval_error" in result.errors and not best:
            result.answer = ERROR_MESSAGE
        elif not best or _top(best) < cfg.threshold:
            result.not_found = True
            result.answer = NOT_FOUND_MESSAGE
        else:
            # 4. Answer from the chunks only.
            raw = call_llm(cfg.qa_prompt, "generation_s", cfg.max_answer_tokens,
                           context=_format_context(best), question=standalone)
            if raw is None:
                result.answer = ERROR_MESSAGE
                if not result.errors:
                    result.errors.append("step_limit")
            elif raw.strip().upper().replace(" ", "_").startswith(NOT_FOUND_TOKEN):
                result.not_found = True
                result.answer = NOT_FOUND_MESSAGE
            else:
                # 5. Citation self-check.
                allowed = {int(c["pdf_page_index"]) for c in best}
                answer, cited, invalid = check_citations(raw, allowed)
                result.answer = answer
                result.citations = cited
                result.invalid_citations = invalid
                result.citation_check_failed = bool(invalid) or not cited

        latency["total_s"] = time.perf_counter() - start
        result.latency = {k: round(v, 4) for k, v in latency.items()}
        result.tokens_per_sec = round(gen_tokens / gen_time, 2) if gen_time > 0 else None
        metrics_log.info(json.dumps(result.to_log_record()))
        return result


def parse_citations(text: str) -> list[int]:
    """All page numbers cited in ``text`` (ranges expanded), in order, unique."""
    pages: list[int] = []
    for match in _CITATION.finditer(text):
        for page in _expand(match.group(1)):
            if page not in pages:
                pages.append(page)
    return pages


def check_citations(text: str, allowed_pages: set[int]) -> tuple[str, list[int], list[int]]:
    """Drop citations to pages that were not retrieved.

    Returns (fixed_text, valid_pages_cited, invalid_pages_removed).
    """
    invalid: list[int] = []

    def fix(match: re.Match) -> str:
        pages = _expand(match.group(1))
        good = [p for p in pages if p in allowed_pages]
        invalid.extend(p for p in pages if p not in allowed_pages and p not in invalid)
        if not good:
            return ""
        return "[p. " + ", ".join(str(p) for p in good) + "]"

    fixed = _CITATION.sub(fix, text)
    fixed = re.sub(r"[ \t]+([.,;:])", r"\1", fixed)
    fixed = re.sub(r"[ \t]{2,}", " ", fixed).strip()
    return fixed, parse_citations(fixed), invalid


def _expand(spec: str) -> list[int]:
    pages: list[int] = []
    for part in re.split(r"\s*,\s*", spec.strip()):
        bounds = re.split(r"\s*[-–]\s*", part)
        if len(bounds) == 2:
            lo, hi = int(bounds[0]), int(bounds[1])
            if lo <= hi and hi - lo <= 20:
                pages.extend(range(lo, hi + 1))
                continue
        pages.extend(int(b) for b in bounds)
    return pages


def _top(chunks: Sequence[dict]) -> float:
    return max((float(c["score"]) for c in chunks), default=float("-inf"))


def _unique_pages(chunks: Sequence[dict]) -> list[int]:
    ranked = sorted(chunks, key=lambda c: c["score"], reverse=True)
    pages: list[int] = []
    for c in ranked:
        page = int(c["pdf_page_index"])
        if page not in pages:
            pages.append(page)
    return pages


def _format_context(chunks: Sequence[dict]) -> str:
    parts = []
    for c in chunks:
        label = f"[p. {c['pdf_page_index']}]"
        if c.get("source_type") == "diagram_caption":
            label += " (diagram description)"
        parts.append(f"{label}\n{c['text'].strip()}")
    return "\n\n---\n\n".join(parts)


def _format_history(turns: Sequence[Turn]) -> str:
    return "\n".join(f"User: {t.question}\nAssistant: {t.answer}" for t in turns)


def _first_line(text: str) -> str:
    line = text.strip().splitlines()[0] if text.strip() else ""
    return line.strip().strip('"').strip()
