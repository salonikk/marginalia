import json

import pytest

from agent_helpers import decision, tokens
from fakes import FakeEmbedder, FakeLLM
from marginalia.agent import harness, steps
from marginalia.agent.harness import run_agent
from marginalia.db import DatabaseError
from marginalia.index import index_folder
from marginalia.llm import LLMError
from marginalia.retrieval.filters import SearchFilters

LEASH = "Stop when the leash goes tight."
NO_FILTERS = SearchFilters()
NOTHING = SearchFilters(source_prefix="papers/")
ANSWER = json.dumps(
    {
        "status": "answered",
        "answer": "Stop walking.",
        "citations": [{"chunk_id": "walks.md#0", "quote": LEASH}],
    }
)


@pytest.fixture
def notes(db, tmp_path):
    (tmp_path / "walks.md").write_text(f"# Walks\n\n{LEASH}\n")
    (tmp_path / "vet.md").write_text("# Vet\n\nRabies shot booked for March.\n")
    index_folder(db, tmp_path, FakeEmbedder())
    return db


def run(conn, llm, filters=NO_FILTERS):
    return run_agent(conn, FakeEmbedder(), llm, "why does he pull?", filters)


def names(result) -> list[str]:
    return [step.name for step in result.steps]


def test_answers_after_one_search(notes):
    result = run(notes, FakeLLM(decision("answer"), ANSWER))

    assert result.status == "answered"
    assert names(result) == ["search", "route", "answer"]
    assert result.ask.answer.citations[0].quote == LEASH
    assert result.fallback_sources == []


def test_rewrite_searches_again_with_the_new_query(notes):
    llm = FakeLLM(decision("rewrite", new_query="leash pulling"), decision("answer"), ANSWER)

    result = run(notes, llm)

    assert names(result) == ["search", "route", "search", "route", "answer"]
    assert [s.input["query"] for s in result.steps if s.name == "search"] == [
        "why does he pull?",
        "leash pulling",
    ]
    # The second router call sees both queries.
    assert "- leash pulling" in llm.calls[1]["messages"][0].content


def test_rewrite_after_three_searches_answers_instead(notes):
    llm = FakeLLM(
        decision("rewrite", new_query="a"),
        decision("rewrite", new_query="b"),
        decision("rewrite", new_query="c"),
        ANSWER,
    )

    result = run(notes, llm)

    assert names(result) == ["search", "route"] * 3 + ["answer"]
    assert result.status == "answered"
    assert llm.replies == []


def test_refuse_ends_the_run_without_answering(notes):
    result = run(notes, FakeLLM(decision("refuse")))

    assert result.status == "refused"
    assert names(result) == ["search", "route", "refuse"]
    assert result.ask is None


def test_answer_with_no_chunks_refuses_without_calling_the_answer_step(notes):
    llm = FakeLLM(decision("answer"), ANSWER)

    result = run(notes, llm, filters=NOTHING)

    assert result.status == "refused"
    assert names(result) == ["search", "route", "refuse"]
    assert len(llm.replies) == 1


def test_rewrites_that_never_find_anything_end_in_a_refusal(notes):
    llm = FakeLLM(*(decision("rewrite", new_query=q) for q in ("a", "b", "c")))

    result = run(notes, llm, filters=NOTHING)

    assert names(result) == ["search", "route"] * 3 + ["refuse"]
    assert result.status == "refused"


def test_invalid_router_output_answers_from_the_chunks_found(notes):
    result = run(notes, FakeLLM("not json", "not json", ANSWER))

    assert result.status == "answered"
    assert names(result) == ["search", "route", "answer"]
    assert result.steps[1].error


def test_invalid_router_output_with_no_chunks_refuses(notes):
    result = run(notes, FakeLLM("not json", "not json"), filters=NOTHING)

    assert result.status == "refused"
    assert names(result) == ["search", "route", "refuse"]


def fail_search(monkeypatch, on_calls: set[int]) -> None:
    """Makes the search step's database call fail on the given call numbers, counted from 1."""
    real = steps.hybrid_search
    calls = []

    def flaky(*args):
        calls.append(args)
        if len(calls) in on_calls:
            raise DatabaseError("connection lost")
        return real(*args)

    monkeypatch.setattr(steps, "hybrid_search", flaky)


def test_failed_search_is_recorded_and_a_rewrite_answers_from_what_was_found(notes, monkeypatch):
    fail_search(monkeypatch, {2})
    llm = FakeLLM(
        decision("rewrite", new_query="leash"), decision("rewrite", new_query="walks"), ANSWER
    )

    result = run(notes, llm)

    assert result.steps[2].error == "connection lost"
    assert names(result) == ["search", "route", "search", "route", "answer"]
    assert result.status == "answered"


def test_failed_search_with_nothing_found_is_an_error_not_a_refusal(notes, monkeypatch):
    # "Your notes don't cover this" would be wrong when the database was down.
    fail_search(monkeypatch, {1})
    llm = FakeLLM(decision("rewrite", new_query="leash"), ANSWER)

    result = run(notes, llm)

    assert names(result) == ["search", "route"]
    assert result.status == "error"


def test_failed_router_call_answers_from_the_chunks_found(notes):
    llm = FakeLLM(LLMError("overloaded"), ANSWER)

    result = run(notes, llm)

    assert result.steps[1].error == "overloaded"
    assert names(result) == ["search", "route", "answer"]
    assert result.status == "answered"


def test_second_failed_step_stops_the_run_with_an_error(notes, monkeypatch):
    fail_search(monkeypatch, {1})
    llm = FakeLLM(LLMError("overloaded"), ANSWER)

    result = run(notes, llm)

    assert names(result) == ["search", "route"]
    assert result.status == "error"
    assert len(llm.replies) == 1


def test_failed_answer_call_stops_with_the_sources_found(notes):
    llm = FakeLLM(decision("answer"), LLMError("overloaded"))

    result = run(notes, llm)

    assert names(result) == ["search", "route", "answer"]
    assert result.status == "error"
    assert result.ask is None
    assert result.fallback_sources


def test_token_budget_stops_the_run_before_the_next_call(notes):
    # 12,000 used + 12,000 estimated for the next call > 20,000.
    llm = FakeLLM(tokens(decision("rewrite", new_query="leash"), 12_000), ANSWER)

    result = run(notes, llm)

    assert result.status == "budget"
    assert names(result) == ["search", "route", "search"]
    assert result.ask is None
    assert result.fallback_sources
    assert len(llm.replies) == 1


def test_budget_is_checked_before_the_answer_step(notes):
    llm = FakeLLM(tokens(decision("answer"), 12_000), ANSWER)

    result = run(notes, llm)

    assert result.status == "budget"
    assert names(result) == ["search", "route"]


def test_answer_repairs_stop_at_the_token_budget(notes):
    bad = ANSWER.replace(LEASH, "Stop if the leash gets tight.")
    llm = FakeLLM(tokens(decision("answer"), 4_000), tokens(bad, 9_000), ANSWER)

    result = run(notes, llm)

    # 4,000 + 9,000 used, and a 9,000 repair would pass 20,000.
    assert result.status == "budget"
    assert names(result) == ["search", "route", "answer"]
    assert result.input_tokens == 13_000
    assert len(llm.replies) == 1


def test_step_limit_stops_the_run(notes, monkeypatch):
    monkeypatch.setattr(harness, "MAX_STEPS", 3)
    llm = FakeLLM(decision("rewrite", new_query="leash"), decision("answer"), ANSWER)

    result = run(notes, llm)

    assert result.status == "step_limit"
    assert names(result) == ["search", "route", "search"]
    assert result.fallback_sources


def test_tokens_add_up_across_steps(notes):
    llm = FakeLLM(tokens(decision("answer"), 900), tokens(ANSWER, 1_500))

    result = run(notes, llm)

    assert result.input_tokens == 2_400
    assert [s.input_tokens for s in result.steps] == [0, 900, 1_500]
