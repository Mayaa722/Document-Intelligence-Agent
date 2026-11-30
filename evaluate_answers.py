"""Evaluate the chat agent's answers and log them to local MLflow.

Runs the real agent (retrieval + Qwen) on the question set once per similarity
threshold, logs one MLflow run per threshold (nested under one "sweep" run),
and reports which threshold works best.

Usage:
    python evaluate_answers.py --run-dir runs/answers
    python evaluate_answers.py --run-dir runs/answers --thresholds 0.25,0.3,0.35

Metrics (per threshold):
    answer_correct_rate      answerable questions whose answer contains the reference answer
    answer_token_recall      mean share of reference-answer words found in the answer
    not_found_accuracy       unanswerable questions correctly answered "not found"
    false_not_found_rate     answerable questions wrongly answered "not found"
    citation_precision       cited pages that were actually retrieved (before the self-check fix)
    citation_page_accuracy   answered questions that cite the expected evidence page
    citation_check_fail_rate answers flagged by the citation self-check
    latency_*_p50/p95        seconds per stage
"""

from __future__ import annotations

import argparse
import json
import re
from collections.abc import Callable, Sequence
from hashlib import sha256
from pathlib import Path
from statistics import mean

from agent import AgentConfig, AgentResult, ChatAgent

EXPERIMENT_NAME = "pdf-answers"
DEFAULT_THRESHOLDS = (0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50)
CORRECT_RECALL = 0.5  # an answer is "correct" if it has >= half the reference words

_STOPWORDS = {
    "a", "an", "the", "and", "or", "of", "to", "in", "on", "for", "is", "are", "it",
    "its", "this", "that", "with", "by", "be", "as", "at", "from", "each", "has", "have",
}
_CITATION = re.compile(r"\[\s*pp?\.[^\]]*\]", re.IGNORECASE)


# ---------- scoring (pure functions, tested with FakeLLM) ----------

def _words(text: str) -> set[str]:
    words = re.findall(r"[a-z0-9]+", _CITATION.sub(" ", text).casefold())
    return {w[:-1] if len(w) > 3 and w.endswith("s") else w for w in words if w not in _STOPWORDS}


def answer_token_recall(answer: str, reference: str) -> float:
    """Share of the reference's content words that appear in the answer.

    "Mean reciprocal rank (MRR)" accepts either the long form or "MRR".
    """
    alternatives = [reference]
    paren = re.fullmatch(r"\s*(.+?)\s*\((.+?)\)\s*\.?\s*", reference)
    if paren:
        alternatives += [paren.group(1), paren.group(2)]
    got = _words(answer)
    scores = []
    for alt in alternatives:
        ref = _words(alt)
        if ref:
            scores.append(len(ref & got) / len(ref))
    return max(scores, default=0.0)


def score_case(case: dict, result: AgentResult) -> dict:
    """One row of results for one question. Includes answer text (eval set only)."""
    evidence = case.get("evidence")
    answerable = evidence is not None
    retrieved_pages = {int(c["pdf_page_index"]) for c in result.retrieved}
    raw_cited = len(result.citations) + len(result.invalid_citations)
    row = {
        "id": case["id"],
        "answerable": answerable,
        "question": case["question"],
        "answer": result.answer,
        "not_found": result.not_found,
        "top_score": result.top_score,
        "retrieved_pages": sorted(retrieved_pages),
        "citations": result.citations,
        "invalid_citations": result.invalid_citations,
        "n_cited_raw": raw_cited,
        "citation_check_failed": result.citation_check_failed,
        "steps": result.steps,
        "retries": result.retries,
        "latency": result.latency,
        "tokens_per_sec": result.tokens_per_sec,
        "errors": result.errors,
    }
    if answerable:
        expected_page = int(evidence["pdf_page_index"])
        recall = 0.0 if result.not_found else answer_token_recall(result.answer, case["reference_answer"])
        row.update({
            "expected_page": expected_page,
            "expected_page_retrieved": expected_page in retrieved_pages,
            "token_recall": round(recall, 3),
            "correct": recall >= CORRECT_RECALL,
            "cites_expected_page": expected_page in result.citations,
        })
    return row


def _pct(values: Sequence[float], q: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    k = (len(ordered) - 1) * q
    lo, hi = int(k), min(int(k) + 1, len(ordered) - 1)
    return ordered[lo] + (ordered[hi] - ordered[lo]) * (k - lo)


def _rate(rows: Sequence[dict], key: str) -> float:
    return sum(bool(r[key]) for r in rows) / len(rows) if rows else 0.0


def summarize(rows: Sequence[dict]) -> dict[str, float]:
    answerable = [r for r in rows if r["answerable"]]
    unanswerable = [r for r in rows if not r["answerable"]]
    answered = [r for r in answerable if not r["not_found"] and not r["errors"]]
    valid = sum(len(r["citations"]) for r in rows)
    raw = sum(r["n_cited_raw"] for r in rows)
    metrics = {
        "n_answerable": len(answerable),
        "n_unanswerable": len(unanswerable),
        "answer_correct_rate": _rate(answerable, "correct"),
        "answer_token_recall": mean(r["token_recall"] for r in answerable) if answerable else 0.0,
        "not_found_accuracy": _rate(unanswerable, "not_found"),
        "false_not_found_rate": _rate(answerable, "not_found"),
        "citation_precision": valid / raw if raw else 1.0,
        "citation_page_accuracy": _rate(answered, "cites_expected_page"),
        "citation_check_fail_rate": _rate(answered, "citation_check_failed"),
        "error_rate": sum(bool(r["errors"]) for r in rows) / len(rows) if rows else 0.0,
        "mean_steps": mean(r["steps"] for r in rows) if rows else 0.0,
        "mean_retries": mean(r["retries"] for r in rows) if rows else 0.0,
    }
    # Balanced score used to pick the threshold: answer well AND say "not found" when right.
    metrics["balanced_score"] = (metrics["answer_correct_rate"] + metrics["not_found_accuracy"]) / 2
    for stage in ("retrieval_s", "generation_s", "total_s"):
        values = [r["latency"].get(stage, 0.0) for r in rows]
        name = stage.removesuffix("_s")
        metrics[f"latency_{name}_p50"] = round(_pct(values, 0.50), 4)
        metrics[f"latency_{name}_p95"] = round(_pct(values, 0.95), 4)
    tps = [r["tokens_per_sec"] for r in rows if r["tokens_per_sec"]]
    metrics["tokens_per_sec_mean"] = round(mean(tps), 2) if tps else 0.0
    return metrics


def run_cases(cases: Sequence[dict], make_agent: Callable[[dict], ChatAgent]) -> list[dict]:
    """Ask every question with a fresh agent for its document (no chat history)."""
    rows = []
    for case in cases:
        result = make_agent(case).ask(case["question"])
        rows.append(score_case(case, result))
    return rows


def pick_best(sweep: dict[float, dict]) -> float:
    """Highest balanced score, then fewest wrong "not found".

    If several thresholds tie, take the middle one: it has the most margin on
    both sides, so it is less likely to break on new documents.
    """
    def key(t: float) -> tuple[float, float]:
        return (sweep[t]["balanced_score"], -sweep[t]["false_not_found_rate"])

    best = max(key(t) for t in sweep)
    tied = sorted(t for t in sweep if key(t) == best)
    return tied[(len(tied) - 1) // 2]


# ---------- real run: index PDFs, run Qwen, log to MLflow ----------

def evaluate(question_file: Path, run_dir: Path, thresholds: Sequence[float],
             model: str | None, qa_prompt: str) -> None:
    import mlflow

    from llm import DEFAULT_MODEL, OllamaLLM
    from prepare_chunks import CHUNK_OVERLAP, CHUNK_SIZE, prepare_chunks
    from prompts import PROMPTS_DIR
    from retrieval import EMBEDDING_MODEL, MODEL_REVISION, Retriever

    question_bytes = question_file.read_bytes()
    cases = json.loads(question_bytes)
    missing = sorted({c["pdf"] for c in cases if not Path(c["pdf"]).is_file()})
    if missing:
        raise FileNotFoundError("Missing sample PDFs (ask Manar / pull with DVC): " + ", ".join(missing))

    run_dir = run_dir.resolve()
    run_dir.mkdir(parents=True, exist_ok=True)
    retriever = Retriever(run_dir / "chroma")
    llm = OllamaLLM(model or DEFAULT_MODEL)

    documents: dict[str, tuple[str, str]] = {}
    for pdf in sorted({c["pdf"] for c in cases}):
        captions = Path(pdf).with_suffix(".captions.json")
        prepared = prepare_chunks(Path(pdf), captions_path=captions if captions.is_file() else None)
        documents[pdf] = (prepared["doc_id"], retriever.index_document(prepared))

    base = AgentConfig(qa_prompt=qa_prompt)
    prompt_hash = sha256((PROMPTS_DIR / f"{qa_prompt}.txt").read_bytes()).hexdigest()[:12]

    tracking_uri = f"sqlite:///{(run_dir / 'mlflow.db').as_posix()}"
    mlflow.set_tracking_uri(tracking_uri)
    if mlflow.get_experiment_by_name(EXPERIMENT_NAME) is None:
        mlflow.create_experiment(EXPERIMENT_NAME, artifact_location=(run_dir / "artifacts").as_uri())
    mlflow.set_experiment(EXPERIMENT_NAME)

    common_params = {
        "llm_model": llm.model,
        "qa_prompt": qa_prompt,
        "qa_prompt_sha256_12": prompt_hash,
        "embedding_model": EMBEDDING_MODEL,
        "embedding_revision": MODEL_REVISION,
        "chunk_size_tokens": CHUNK_SIZE,
        "chunk_overlap_tokens": CHUNK_OVERLAP,
        "top_k": base.top_k,
        "max_attempts": base.max_attempts,
        "max_llm_calls": base.max_llm_calls,
        "questions_sha256": sha256(question_bytes).hexdigest(),
    }

    sweep: dict[float, dict] = {}
    with mlflow.start_run(run_name=f"threshold-sweep-{llm.model}") as parent:
        mlflow.log_params({**common_params, "thresholds": ",".join(map(str, thresholds))})
        for threshold in thresholds:
            config = AgentConfig(**{**base.__dict__, "threshold": threshold})

            def make_agent(case: dict, config: AgentConfig = config) -> ChatAgent:
                doc_id, index_id = documents[case["pdf"]]
                return ChatAgent(llm, retriever, doc_id=doc_id, index_id=index_id, config=config)

            rows = run_cases(cases, make_agent)
            metrics = summarize(rows)
            sweep[threshold] = metrics
            with mlflow.start_run(run_name=f"threshold={threshold}", nested=True):
                mlflow.log_params({**common_params, "threshold": threshold})
                mlflow.log_metrics(metrics)
                mlflow.log_dict({"metrics": metrics, "questions": rows}, "answer_results.json")
            print(f"threshold={threshold:.2f}  correct={metrics['answer_correct_rate']:.2f}  "
                  f"not_found_acc={metrics['not_found_accuracy']:.2f}  "
                  f"false_nf={metrics['false_not_found_rate']:.2f}  "
                  f"cit_prec={metrics['citation_precision']:.2f}  "
                  f"p95={metrics['latency_total_p95']:.2f}s")

        best = pick_best(sweep)
        mlflow.log_param("best_threshold", best)
        mlflow.log_metrics({f"best_{k}": v for k, v in sweep[best].items()})
        mlflow.log_dict({str(t): m for t, m in sweep.items()}, "sweep.json")
        print(json.dumps({"run_id": parent.info.run_id, "tracking_uri": tracking_uri,
                          "best_threshold": best, **sweep[best]}, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate agent answers and tune the not-found threshold.")
    parser.add_argument("--questions", type=Path, default=Path("samples/retrieval_questions.json"))
    parser.add_argument("--run-dir", required=True, type=Path, help="Folder for Chroma and MLflow data.")
    parser.add_argument("--thresholds", default=",".join(map(str, DEFAULT_THRESHOLDS)),
                        help="Comma-separated similarity thresholds to try.")
    parser.add_argument("--model", default=None, help="Ollama model tag (default: llm.DEFAULT_MODEL).")
    parser.add_argument("--qa-prompt", default="qa_v2", help="Prompt version in prompts/.")
    args = parser.parse_args()
    thresholds = [float(t) for t in args.thresholds.split(",") if t.strip()]
    try:
        evaluate(args.questions, args.run_dir, thresholds, args.model, args.qa_prompt)
    except (OSError, KeyError, ValueError) as exc:
        parser.exit(1, f"{exc}\n")


if __name__ == "__main__":
    main()
