# Qwen + answers (chat agent)

Answers questions about one uploaded PDF using only that PDF, with `[p. N]` citations.
It runs on a local LLM (Qwen3-4B through Ollama), so there are no API keys and no document text leaves the machine.
Retrieval comes from Manar's `retrieval.Retriever`, which is imported here, not copied.

| File | What it does |
|---|---|
| `llm.py` | `OllamaLLM` (real model) and `FakeLLM` (tests/CI). Same `generate()` interface. Timeout, token counts, tokens/sec, errors by type. |
| `prompts/` | Versioned prompts. Defaults: `qa_v2` (answer) and `followup_v2` (follow-up rewrite). The `v1` files are kept for comparison. |
| `prompts.py` | Loads a prompt by name: `render_prompt("qa_v2", context=..., question=...)`. |
| `agent.py` | `ChatAgent`: the chat agent (see below). |
| `evaluate_answers.py` | Runs the agent on the question set and logs to MLflow. Also tunes the threshold. |
| `tests/` | pytest with FakeLLM. No Ollama or GPU needed. |

## How the agent answers

```
question (+ last 5 turns)
  -> 1. rewrite follow-up into a standalone question   (LLM, only if there is history)
  -> 2. retrieve top-5 chunks                            (Manar's Retriever.search)
  -> 3. top-1 score < threshold?  rewrite query, retrieve once more (LLM)
        still too low?            "not found" + closest pages, NO answer LLM call
  -> 4. answer from the chunks only, with [p. N]         (LLM)
        model says NOT_FOUND?     "not found" + closest pages
  -> 5. citation check: drop citations to pages that were not retrieved, set a flag
```

At most 3 LLM calls per question, and one call is always kept for the answer.

## Setup (once, on the GPU laptop)

1. Install [Ollama](https://ollama.com) (tested with 0.40.19). On Windows: `winget install Ollama.Ollama`.
2. Pull the model:
   ```bash
   ollama pull qwen3:4b-instruct      # ID 0edcdef34593, Q4_K_M, 2.5 GB
   ```
   Use `qwen3:4b-instruct`, **not** `qwen3:4b`. The plain tag always "thinks" first. That cannot be turned off, and it took 40 s+ per call in our tests.
3. Python packages:
   ```bash
   python -m venv .venv
   .venv\Scripts\activate             # Windows   (Linux/macOS: source .venv/bin/activate)
   pip install -r requirements.txt -r requirements-dev.txt
   ```
4. Tesseract (for OCR of scanned pages): see Areej's README. On Windows, add `C:\Program Files\Tesseract-OCR` to `PATH`.

## Run Ollama in Docker (demo setup, GPU)

`docker-compose.yml` has the LLM part of the stack. The app, Prometheus and Grafana services get added to the same file later.

```bash
cp .env.example .env            # optional: set OLLAMA_MODELS_DIR to reuse a host download
docker compose up -d            # starts ollama; ollama-pull downloads the model once, then exits
docker compose exec ollama ollama ps     # PROCESSOR should say "100% GPU"
```

- Image pinned to `ollama/ollama:0.40.19`. Model: `QWEN_MODEL` (default `qwen3:4b-instruct`).
- **GPU:** uses an NVIDIA `deploy.resources` reservation. Needs Docker Desktop with WSL2 (Windows) or the NVIDIA Container Toolkit (Linux). Check with `docker run --rm --gpus all ubuntu:24.04 nvidia-smi`.
- **Model weights:** kept in a volume, so they survive restarts. With `OLLAMA_MODELS_DIR`, the container reuses the host's models folder and nothing is downloaded again. The first load from a Windows folder is slow (~1 min), then the model stays loaded for 24 h (`OLLAMA_KEEP_ALIVE`).
- **Connecting:** containers reach Ollama at `http://ollama:11434`. From the host it is `http://127.0.0.1:11435` (11435, so it does not clash with a host Ollama on 11434).
- **GPU memory:** do not run the host Ollama and the container at the same time with a model loaded. Each needs ~3.2 GB, and a 6 GB GPU cannot hold both.
- Tested on an RTX 3060 Laptop (6 GB): same eval results as native, p50 0.59 s per question.

## Use it from code (for the Streamlit app)

```python
from agent import ChatAgent, Turn
from llm import OllamaLLM
from retrieval import Retriever
from prepare_chunks import prepare_chunks

retriever = Retriever("chroma_db")
prepared = prepare_chunks(pdf_path)
index_id = retriever.index_document(prepared)

agent = ChatAgent(OllamaLLM(), retriever, doc_id=prepared["doc_id"], index_id=index_id)
result = agent.ask("What does each thread have of its own?", history=[Turn(q, a), ...])
```

`result` is an `AgentResult`:

| Field | Meaning |
|---|---|
| `answer` | Text to show. Citations look like `[p. 3]`. |
| `citations` | Cited pages (all checked against the retrieved pages). |
| `retrieved` | The chunks used: `text`, `pdf_page_index`, `score`, ... (for evidence highlighting). |
| `not_found`, `closest_pages` | Set when the document has no answer. Show the closest pages instead. |
| `citation_check_failed` | The model cited a page that was not retrieved, or cited nothing. |
| `errors` | For example `["llm_timeout"]`. When it is not empty, `answer` is a friendly error message. |
| `latency`, `steps`, `retries`, `top_score`, `tokens_per_sec` | For monitoring. |

### Monitoring

Every `ask()` logs one JSON line on the logger `doc_agent.metrics`, with **metadata only** (no question or document text):
`top_score, not_found, citation_check_failed, n_citations, n_invalid_citations, n_retrieved, steps, retries, latency{rewrite_s, retrieval_s, generation_s, total_s}, tokens_per_sec, errors`.
The same dict is available as `result.to_log_record()`, for Prometheus counters and histograms.

Error types: `llm_timeout`, `llm_unavailable` (Ollama not running), `llm_truncated`, `llm_error`, `retrieval_error`, `step_limit`.

## Settings

| Env variable | Default | Notes |
|---|---|---|
| `QWEN_MODEL` | `qwen3:4b-instruct` | Ollama model tag |
| `OLLAMA_URL` | `http://127.0.0.1:11434` | In docker-compose: `http://ollama:11434`. Use `127.0.0.1`, not `localhost`: on Windows `localhost` added ~2 s per call. |
| `LLM_TIMEOUT_S` | `120` | Per LLM call |
| `LLM_REASONING_TOKENS` | `0` | Extra token budget, only needed for a "thinking" model |

Agent settings are in `AgentConfig` (`agent.py`): `threshold=0.20`, `top_k=5`, `max_attempts=2`, `max_llm_calls=3`, `history_turns=5`, `qa_prompt="qa_v2"`, `followup_prompt="followup_v2"`.

## Tests (CI)

```bash
pip install -r requirements-dev.txt     # pytest + ruff only, no torch/chromadb needed
ruff check llm.py agent.py prompts.py evaluate_answers.py tests
pytest -q tests
```

The tests never call Ollama. They cover agent control flow, the not-found path, retries, the step cap, follow-up rewrite, the citation check, timeouts, metadata-only logging, the Ollama client (with a mocked HTTP call) and the eval metrics.

## Evaluation and threshold tuning (MLflow)

Needs Ollama running and the sample PDFs in `samples/` (`threads_pages_3-7.pdf`, `proposal_pages_7-11.pdf`; to be versioned with DVC).

```bash
python evaluate_answers.py --run-dir runs/answers                     # sweep thresholds 0.15 to 0.50
python evaluate_answers.py --run-dir runs/answers --qa-prompt qa_v1   # compare prompts
mlflow ui --backend-store-uri sqlite:///runs/answers/mlflow.db
```

MLflow experiment `pdf-answers`: one parent run per sweep, plus one child run per threshold.
Logged params: model, prompt version and hash, threshold, top_k, chunk size/overlap, embedding model, questions file hash.
Logged metrics:
- `answer_correct_rate`: answer contains at least half of the reference answer's words
- `not_found_accuracy`, `false_not_found_rate`
- `citation_precision`: cited pages that were retrieved, measured before the self-check fix
- `citation_page_accuracy`: answer cites the expected evidence page
- latency p50/p95 per stage, tokens/sec

### Results so far (8 questions: 6 answerable, 2 unanswerable; RTX 3060 Laptop 6 GB)

| Prompt, threshold 0.20 | Correct | Not found | Citation precision | Right page cited | Latency p50 / p95 |
|---|---|---|---|---|---|
| `qa_v1` | 6/6 | 2/2 | 0.83 | 5/6 | 0.28 s / 0.40 s |
| **`qa_v2`** | 6/6 | 2/2 | **1.00** | **6/6** | 0.30 s / 0.42 s |

- **Threshold 0.20:** above 0.25, answerable questions start getting "not found" (the "spell checking" question only scores 0.26). In this set, the unanswerable questions are caught by the prompt's NOT_FOUND rule, not by the threshold: one of them scores 0.45. So the threshold mainly skips the LLM call for clearly unrelated questions.
- **`qa_v2`:** slide footers such as "4.4" made `qa_v1` cite page 4 instead of page 2. `qa_v2` tells the model to take page numbers only from the `[p. N]` labels.
- **`followup_v2`:** `followup_v1` turned "What are the other benefits?" (after an answer about responsiveness) into "other benefits *of responsiveness*", which returned "not found". `followup_v2` keeps the topic of the earlier question, not words from the answer, and copies a question that is already complete word for word. On 6 follow-up cases with real Qwen, v2 rewrote all 6 correctly. v1 got the "other benefits" case wrong.
- **Caveat:** 8 questions is very small. Re-tune when the bigger eval set is ready.
