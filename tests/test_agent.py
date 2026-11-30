import json
import logging

from conftest import FakeRetriever, chunk

from agent import (
    ERROR_MESSAGE,
    NOT_FOUND_MESSAGE,
    AgentConfig,
    ChatAgent,
    Turn,
    check_citations,
    parse_citations,
)
from llm import FakeLLM, LLMTimeoutError

GOOD = [chunk(3, 0.72, "Threads share the address space."), chunk(5, 0.55)]
WEAK = [chunk(2, 0.10), chunk(6, 0.08)]


def make_agent(llm, retriever, **cfg):
    cfg.setdefault("threshold", 0.35)
    return ChatAgent(llm, retriever, doc_id="doc", index_id="idx", config=AgentConfig(**cfg))


def test_answers_with_valid_citations_in_one_step():
    llm = FakeLLM(["Threads share memory [p. 3]."])
    retriever = FakeRetriever(default=GOOD)
    result = make_agent(llm, retriever).ask("What do threads share?")

    assert result.answer == "Threads share memory [p. 3]."
    assert result.citations == [3]
    assert not result.not_found and not result.citation_check_failed
    assert result.steps == 1 and result.retries == 0
    assert result.top_score == 0.72
    assert retriever.queries == ["What do threads share?"]
    assert "[p. 3]\nThreads share the address space." in llm.calls[0]
    assert "What do threads share?" in llm.calls[0]


def test_low_score_retries_with_rewritten_query():
    llm = FakeLLM(["thread shared address space", "They share memory [p. 3]."])
    retriever = FakeRetriever({"what is common?": WEAK, "thread shared address space": GOOD})
    result = make_agent(llm, retriever).ask("what is common?")

    assert retriever.queries == ["what is common?", "thread shared address space"]
    assert result.retries == 1 and result.steps == 2
    assert result.citations == [3] and not result.not_found


def test_not_found_skips_the_answer_llm_call():
    llm = FakeLLM(["another query"])  # only the query rewrite is allowed
    retriever = FakeRetriever(default=WEAK)
    result = make_agent(llm, retriever).ask("Who won the 1998 World Cup?")

    assert result.not_found
    assert result.answer == NOT_FOUND_MESSAGE
    assert result.closest_pages == [2, 6]
    assert len(llm.calls) == 1  # rewrite only, no answer generation
    assert result.retries == 1


def test_max_attempts_one_means_no_retry():
    llm = FakeLLM([])
    result = make_agent(llm, FakeRetriever(default=WEAK), max_attempts=1).ask("q")
    assert result.not_found and llm.calls == [] and result.retries == 0


def test_llm_saying_not_found_is_respected():
    llm = FakeLLM(["NOT_FOUND"])
    result = make_agent(llm, FakeRetriever(default=GOOD)).ask("q")
    assert result.not_found and result.answer == NOT_FOUND_MESSAGE
    assert result.closest_pages == [3, 5]


def test_answer_mentioning_not_found_is_not_a_not_found():
    llm = FakeLLM(["The error file not found is raised [p. 3]."])
    result = make_agent(llm, FakeRetriever(default=GOOD)).ask("q")
    assert not result.not_found and result.citations == [3]


def test_citation_to_unretrieved_page_is_removed_and_flagged():
    llm = FakeLLM(["Threads share memory [p. 3]. They are fast [p. 9]."])
    result = make_agent(llm, FakeRetriever(default=GOOD)).ask("q")

    assert result.citation_check_failed
    assert result.invalid_citations == [9]
    assert result.citations == [3]
    assert result.answer == "Threads share memory [p. 3]. They are fast."


def test_answer_without_citations_is_flagged():
    llm = FakeLLM(["Threads share memory."])
    result = make_agent(llm, FakeRetriever(default=GOOD)).ask("q")
    assert result.citation_check_failed and result.citations == []


def test_followup_is_rewritten_using_recent_history():
    llm = FakeLLM(["What do threads share?", "Memory [p. 3]."])
    retriever = FakeRetriever(default=GOOD)
    history = [Turn(f"old q{i}", f"old a{i}") for i in range(7)]
    history.append(Turn("What are threads?", "Units [p. 3]."))
    result = make_agent(llm, retriever).ask("What do they share?", history)

    assert retriever.queries == ["What do threads share?"]
    assert result.standalone_question == "What do threads share?"
    rewrite_prompt = llm.calls[0]
    assert "What are threads?" in rewrite_prompt
    assert "old q2" not in rewrite_prompt  # only the last 5 turns
    assert "old q3" in rewrite_prompt
    assert "What do threads share?" in llm.calls[1]  # answer uses standalone question


def test_no_history_means_no_rewrite_call():
    llm = FakeLLM(["Memory [p. 3]."])
    make_agent(llm, FakeRetriever(default=GOOD)).ask("q")
    assert len(llm.calls) == 1


def test_step_cap_is_never_exceeded():
    # history rewrite + query rewrite + answer = 3 calls max
    llm = FakeLLM(["standalone", "better query", "Answer [p. 3]."])
    retriever = FakeRetriever({"standalone": WEAK, "better query": GOOD})
    result = make_agent(llm, retriever).ask("it?", [Turn("a", "b")])
    assert result.steps == 3 and result.retries == 1 and result.citations == [3]


def test_step_cap_reserves_a_call_for_the_answer():
    llm = FakeLLM(["standalone", "Answer [p. 2]."])
    retriever = FakeRetriever(default=[chunk(2, 0.30)])
    result = make_agent(llm, retriever, max_llm_calls=2, threshold=0.2).ask("it?", [Turn("a", "b")])
    assert result.steps == 2 and result.citations == [2]


def test_llm_timeout_is_reported_not_raised():
    llm = FakeLLM([LLMTimeoutError("slow")])
    result = make_agent(llm, FakeRetriever(default=GOOD)).ask("q")
    assert result.answer == ERROR_MESSAGE
    assert result.errors == ["llm_timeout"]
    assert not result.not_found


def test_rewrite_timeout_falls_back_to_original_question():
    llm = FakeLLM([LLMTimeoutError("slow"), "Memory [p. 3]."])
    retriever = FakeRetriever(default=GOOD)
    result = make_agent(llm, retriever).ask("What do they share?", [Turn("a", "b")])
    assert retriever.queries == ["What do they share?"]
    assert result.errors == ["llm_timeout"] and result.citations == [3]


def test_retrieval_error_is_reported():
    llm = FakeLLM([])
    retriever = FakeRetriever(default=RuntimeError("chroma down"))
    result = make_agent(llm, retriever).ask("q")
    assert result.errors == ["retrieval_error"]
    assert result.answer == ERROR_MESSAGE and llm.calls == []
    assert retriever.queries == ["q"]  # no retry after a retrieval error


def test_log_record_has_no_text(caplog):
    llm = FakeLLM(["Secret content here [p. 3]."])
    with caplog.at_level(logging.INFO, logger="doc_agent.metrics"):
        result = make_agent(llm, FakeRetriever(default=GOOD)).ask("private question")
    record = json.loads(caplog.records[-1].getMessage())
    dumped = json.dumps(record)
    assert "Secret" not in dumped and "private" not in dumped and "Threads" not in dumped
    assert record["top_score"] == 0.72 and record["steps"] == 1
    assert set(record["latency"]) == {"rewrite_s", "retrieval_s", "generation_s", "total_s"}
    assert record == result.to_log_record()


def test_parse_citations_formats():
    text = "A [p. 4]. B [p.7]. C [pp. 2-3]. D [p. 4, 9]. E [P. 1]."
    assert parse_citations(text) == [4, 7, 2, 3, 9, 1]


def test_check_citations_keeps_valid_pages_in_mixed_bracket():
    fixed, cited, invalid = check_citations("X [p. 2, 8].", {2})
    assert fixed == "X [p. 2]." and cited == [2] and invalid == [8]
