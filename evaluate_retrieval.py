"""Evaluate the PDF retriever and log a local MLflow baseline."""

import argparse
import json
from hashlib import sha256
from pathlib import Path
from time import perf_counter

TOP_K = 5
EXPERIMENT_NAME = "pdf-retrieval"
RUN_NAME = "minilm-chroma-baseline"


def evidence_ranks(hits: list[dict], expected: dict) -> tuple[int | None, int | None]:
    """Find the expected page and the exact evidence separately."""
    expected_page = expected["pdf_page_index"]
    expected_text = " ".join(expected["text"].casefold().split())
    page_rank = None

    for rank, hit in enumerate(hits, start=1):
        if hit["pdf_page_index"] != expected_page:
            continue
        if page_rank is None:
            page_rank = rank
        hit_text = " ".join(hit["text"].casefold().split())
        if hit["source_type"] == expected["source_type"] and expected_text in hit_text:
            return page_rank, rank

    return page_rank, None


def summarize(results: list[dict]) -> dict:
    count = len(results)
    page_hits = sum(row["page_rank"] is not None for row in results)
    evidence_hits = sum(row["evidence_rank"] is not None for row in results)
    reciprocal_ranks = [1 / row["evidence_rank"] for row in results if row["evidence_rank"] is not None]
    return {
        "answerable_questions": count,
        "evidence_hits_at_5": evidence_hits,
        "page_recall_at_5": page_hits / count,
        "evidence_recall_at_5": evidence_hits / count,
        "evidence_mrr_at_5": sum(reciprocal_ranks) / count,
    }


def evaluate(question_file: Path, run_dir: Path) -> None:
    import mlflow

    from prepare_chunks import CHUNK_OVERLAP, CHUNK_SIZE, prepare_chunks
    from retrieval import EMBEDDING_MODEL, MODEL_REVISION, Retriever

    question_bytes = question_file.read_bytes()
    questions = json.loads(question_bytes)
    answerable = [case for case in questions if case["evidence"] is not None]
    if not answerable:
        raise ValueError("The question file has no answerable questions to evaluate.")

    run_dir = run_dir.resolve()
    run_dir.mkdir(parents=True, exist_ok=True)
    retriever = Retriever(run_dir / "chroma")

    documents: dict[Path, tuple[str, str]] = {}
    results = []
    for case in answerable:
        pdf = Path(case["pdf"])
        if pdf not in documents:
            captions = pdf.with_suffix(".captions.json")
            prepared = prepare_chunks(pdf, captions_path=captions if captions.is_file() else None)
            documents[pdf] = (prepared["doc_id"], retriever.index_document(prepared))

        doc_id, index_id = documents[pdf]
        started = perf_counter()
        hits = retriever.search(case["question"], doc_id=doc_id, index_id=index_id, top_k=TOP_K)
        search_ms = (perf_counter() - started) * 1_000
        page_rank, evidence_rank = evidence_ranks(hits, case["evidence"])
        results.append({
            "id": case["id"],
            "pdf": case["pdf"],
            "question": case["question"],
            "doc_id": doc_id,
            "index_id": index_id,
            "expected": case["evidence"],
            "page_rank": page_rank,
            "evidence_rank": evidence_rank,
            "search_ms": round(search_ms, 3),
            "hits": [{
                "pdf_page_index": hit["pdf_page_index"],
                "chunk_id": hit["chunk_id"],
                "source_type": hit["source_type"],
                "score": hit["score"],
            } for hit in hits],
        })

    metrics = summarize(results)
    tracking_uri = f"sqlite:///{(run_dir / 'mlflow.db').as_posix()}"
    mlflow.set_tracking_uri(tracking_uri)
    experiment = mlflow.get_experiment_by_name(EXPERIMENT_NAME)
    if experiment is None:
        experiment_id = mlflow.create_experiment(
            EXPERIMENT_NAME, artifact_location=(run_dir / "artifacts").as_uri(),
        )
    else:
        experiment_id = experiment.experiment_id

    with mlflow.start_run(experiment_id=experiment_id, run_name=RUN_NAME) as run:
        mlflow.log_params({
            "embedding_model": EMBEDDING_MODEL,
            "model_revision": MODEL_REVISION,
            "vector_store": "ChromaDB",
            "distance": "cosine",
            "chunk_size_tokens": CHUNK_SIZE,
            "target_overlap_tokens": CHUNK_OVERLAP,
            "top_k": TOP_K,
            "questions_sha256": sha256(question_bytes).hexdigest(),
        })
        mlflow.log_metrics(metrics)
        mlflow.log_dict({"metrics": metrics, "questions": results}, "retrieval_results.json")
        print(json.dumps({"run_id": run.info.run_id, "tracking_uri": tracking_uri, **metrics}, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(description="Log a retrieval baseline in local MLflow.")
    parser.add_argument("--questions", type=Path, default=Path("samples/retrieval_questions.json"))
    parser.add_argument("--run-dir", required=True, type=Path, help="Folder for Chroma and MLflow data.")
    args = parser.parse_args()
    try:
        evaluate(args.questions, args.run_dir)
    except (OSError, KeyError, ValueError) as exc:
        parser.exit(1, f"{exc}\n")


if __name__ == "__main__":
    main()
