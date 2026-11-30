import pytest
from conftest import FakeRetriever, chunk

from agent import AgentConfig, ChatAgent
from evaluate_answers import answer_token_recall, pick_best, run_cases, summarize
from llm import FakeLLM

CASES = [
    {"id": "a1", "pdf": "x.pdf", "question": "What checks spelling?",
     "reference_answer": "Spell checking.",
     "evidence": {"pdf_page_index": 2, "source_type": "text_layer", "text": "spell checking"}},
    {"id": "a2", "pdf": "x.pdf", "question": "Which ranking metric?",
     "reference_answer": "Mean reciprocal rank (MRR).",
     "evidence": {"pdf_page_index": 4, "source_type": "text_layer", "text": "MRR"}},
    {"id": "u1", "pdf": "x.pdf", "question": "What port?", "reference_answer": None, "evidence": None},
]


@pytest.mark.parametrize("answer, reference, expected", [
    ("Spell checking is an example [p. 2].", "Spell checking.", 1.0),
    ("It uses MRR [p. 4].", "Mean reciprocal rank (MRR).", 1.0),
    ("Each thread has its own registers and stack [p. 3].",
     "Its own registers, program counter, and stack.", 0.6),
    ("384 dimensions [p. 2].", "384 dimensions.", 1.0),
    ("Something else entirely.", "Responsiveness.", 0.0),
])
def test_answer_token_recall(answer, reference, expected):
    assert answer_token_recall(answer, reference) == pytest.approx(expected)


def test_citation_numbers_do_not_count_as_answer_words():
    assert answer_token_recall("Not this [p. 384].", "384 dimensions.") == 0.0


def run(llm_replies, scores, threshold=0.35):
    llm = FakeLLM(llm_replies)
    retriever = FakeRetriever({
        "What checks spelling?": [chunk(2, scores[0])],
        "Which ranking metric?": [chunk(4, scores[1]), chunk(5, 0.2)],
        "What port?": [chunk(3, scores[2])],
    }, default=[chunk(9, 0.01)])

    def make_agent(case):
        return ChatAgent(llm, retriever, doc_id="d", index_id="i",
                         config=AgentConfig(threshold=threshold, max_attempts=1))

    return run_cases(CASES, make_agent)


def test_summary_metrics_on_a_mixed_run():
    rows = run(["Spell checking [p. 2].", "It uses MRR [p. 4] and NDCG [p. 7]."],
               scores=(0.7, 0.6, 0.1))
    m = summarize(rows)
    assert m["n_answerable"] == 2 and m["n_unanswerable"] == 1
    assert m["answer_correct_rate"] == 1.0
    assert m["not_found_accuracy"] == 1.0          # low score -> not found, no LLM call
    assert m["false_not_found_rate"] == 0.0
    assert m["citation_precision"] == pytest.approx(2 / 3)  # [p. 7] was not retrieved
    assert m["citation_page_accuracy"] == 1.0
    assert m["citation_check_fail_rate"] == 0.5
    assert m["balanced_score"] == 1.0
    assert rows[2]["answer"] and "expected_page" not in rows[2]


def test_too_high_threshold_gives_false_not_found():
    rows = run([], scores=(0.7, 0.6, 0.1), threshold=0.9)
    m = summarize(rows)
    assert m["false_not_found_rate"] == 1.0 and m["answer_correct_rate"] == 0.0
    assert m["not_found_accuracy"] == 1.0 and m["balanced_score"] == 0.5


def test_pick_best_takes_middle_of_tied_best_range():
    sweep = {
        0.1: {"balanced_score": 0.75, "false_not_found_rate": 0.0},
        0.2: {"balanced_score": 1.0, "false_not_found_rate": 0.0},
        0.3: {"balanced_score": 1.0, "false_not_found_rate": 0.0},
        0.4: {"balanced_score": 1.0, "false_not_found_rate": 0.0},
        0.5: {"balanced_score": 1.0, "false_not_found_rate": 0.5},
    }
    assert pick_best(sweep) == 0.3
    assert pick_best({0.2: sweep[0.2], 0.3: sweep[0.3]}) == 0.2
