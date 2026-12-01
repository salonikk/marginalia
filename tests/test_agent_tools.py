import json

import pytest

from agent_helpers import call, tool_call, tool_calls
from fakes import FakeEmbedder, FakeLLM
from marginalia.agent import steps, tools
from marginalia.agent.state import MAX_SEARCHES
from marginalia.agent.tools import NO_TOOL_CALL, SEARCH_LIMIT, TOOLS, run_tool_agent
from marginalia.db import DatabaseError
from marginalia.index import index_folder
from marginalia.llm import LLMError, LLMResponse, ToolCall
from marginalia.retrieval.filters import SearchFilters

LEASH = "Stop when the leash goes tight."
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


NO_FILTERS = SearchFilters()


def run(conn, llm, filters=NO_FILTERS):
    return run_tool_agent(conn, FakeEmbedder(), llm, "why does he pull?", filters)


def names(result) -> list[str]:
    return [step.name for step in result.steps]


def tool_results(llm, call: int) -> list[dict]:
    """The tool_result blocks sent in the given model call (0-based)."""
    return llm.calls[call]["messages"][-1].content


def test_search_then_answer(notes):
    llm = FakeLLM(tool_call("search", query="leash pulling"), tool_call("answer"), ANSWER)

    result = run(notes, llm)

    assert result.status == "answered"
    assert names(result) == ["decide", "search", "decide", "answer"]
    assert result.ask.answer.citations[0].quote == LEASH
    assert llm.calls[0]["tools"] == TOOLS


def test_search_results_go_back_as_tool_results_with_the_call_id(notes):
    llm = FakeLLM(tool_call("search", query="leash"), tool_call("answer"), ANSWER)

    run(notes, llm)

    second = llm.calls[1]["messages"]
    assert second[0].content == "Question: why does he pull?"
    assert second[1].role == "assistant"
    assert second[1].content[0]["type"] == "tool_use"
    [result] = second[2].content
    assert result["tool_use_id"] == second[1].content[0]["id"]
    assert result["is_error"] is False
    assert '<chunk id="walks.md#0"' in result["content"]


def test_refuse_ends_the_run(notes):
    result = run(
        notes, FakeLLM(tool_call("search", query="france"), tool_call("refuse", reason="no"))
    )

    assert result.status == "refused"
    assert names(result) == ["decide", "search", "decide", "refuse"]


def test_answer_with_nothing_found_refuses(notes):
    llm = FakeLLM(tool_call("search", query="x"), tool_call("answer"), ANSWER)

    result = run(notes, llm, filters=NOTHING)

    assert result.status == "refused"
    assert len(llm.replies) == 1


def test_fourth_search_is_told_the_limit_and_the_model_answers(notes):
    llm = FakeLLM(
        *(tool_call("search", query=q) for q in ("a", "b", "c", "d")),
        tool_call("answer"),
        ANSWER,
    )

    result = run(notes, llm)

    assert result.status == "answered"
    assert [s.name for s in result.steps].count("search") == MAX_SEARCHES
    [limit] = tool_results(llm, 4)
    assert (limit["content"], limit["is_error"]) == (SEARCH_LIMIT, True)


def test_reply_without_a_tool_call_is_asked_again(notes):
    plain = LLMResponse(
        text="He pulls because...",
        model="fake",
        input_tokens=100,
        output_tokens=10,
        stop_reason="end_turn",
    )
    llm = FakeLLM(plain, tool_call("search", query="leash"), tool_call("answer"), ANSWER)

    result = run(notes, llm)

    assert result.status == "answered"
    assert result.steps[0].error == "replied without a tool call"
    assert llm.calls[1]["messages"][-1].content == NO_TOOL_CALL


def test_two_replies_without_tool_calls_stop_with_an_error(notes):
    llm = FakeLLM("He pulls because...", "Still no tool.", tool_call("answer"))

    result = run(notes, llm)

    assert result.status == "error"
    assert names(result) == ["decide", "decide"]


def test_failed_search_is_sent_back_as_an_error_result(notes, monkeypatch):
    def broken(*args):
        raise DatabaseError("connection lost")

    monkeypatch.setattr(steps, "hybrid_search", broken)
    llm = FakeLLM(tool_call("search", query="leash"), tool_call("refuse", reason="search failed"))

    result = run(notes, llm)

    [error] = tool_results(llm, 1)
    assert error["is_error"] is True
    assert "connection lost" in error["content"]
    # Nothing found because the database failed, so this is an error, not "not in your notes".
    assert result.status == "error"


def test_failed_model_call_is_retried_once(notes):
    llm = FakeLLM(
        LLMError("overloaded"), tool_call("search", query="leash"), tool_call("answer"), ANSWER
    )

    result = run(notes, llm)

    assert result.status == "answered"
    assert result.steps[0].error == "overloaded"


def test_unknown_tool_gets_an_error_result(notes):
    bogus = LLMResponse(
        text="",
        model="fake",
        input_tokens=100,
        output_tokens=10,
        stop_reason="tool_use",
        tool_calls=[ToolCall(id="toolu_x", name="delete_notes", input={})],
    )
    llm = FakeLLM(bogus, tool_call("search", query="leash"), tool_call("answer"), ANSWER)

    result = run(notes, llm)

    [error] = tool_results(llm, 1)
    assert error["is_error"] is True
    assert "Unknown tool delete_notes" in error["content"]
    assert result.status == "answered"


def test_token_budget_stops_before_the_next_model_call(notes):
    llm = FakeLLM(tool_call("search", input_tokens=12_000, query="leash"), tool_call("answer"))

    result = run(notes, llm)

    assert result.status == "budget"
    assert names(result) == ["decide", "search"]


def test_step_limit_stops_the_run(notes, monkeypatch):
    monkeypatch.setattr(tools, "MAX_STEPS", 3)
    llm = FakeLLM(
        tool_call("search", query="a"), tool_call("search", query="b"), tool_call("answer")
    )

    result = run(notes, llm)

    assert result.status == "step_limit"
    assert names(result) == ["decide", "search", "decide"]


def test_conversation_grows_with_every_turn(notes):
    llm = FakeLLM(
        tool_call("search", query="a"), tool_call("search", query="b"), tool_call("answer"), ANSWER
    )

    run(notes, llm)

    assert [len(call["messages"]) for call in llm.calls[:3]] == [1, 3, 5]


def test_answer_called_with_a_search_in_one_turn_runs_the_search_first(notes):
    llm = FakeLLM(tool_calls(call("answer"), call("search", query="leash")), ANSWER)

    result = run(notes, llm)

    assert names(result) == ["decide", "search", "answer"]
    assert result.status == "answered"


def test_searches_in_one_turn_past_the_limit_get_the_limit_result(notes):
    four = tool_calls(*(call("search", query=q) for q in ("a", "b", "c", "d")))
    llm = FakeLLM(four, tool_call("answer"), ANSWER)

    result = run(notes, llm)

    assert names(result) == ["decide", "search", "search", "search", "decide", "answer"]
    assert [r["is_error"] for r in tool_results(llm, 1)] == [False, False, False, True]


def test_repeated_query_is_rejected_without_searching(notes):
    llm = FakeLLM(
        tool_call("search", query="leash"),
        tool_call("search", query=" LEASH "),
        tool_call("answer"),
        ANSWER,
    )

    result = run(notes, llm)

    assert [s.name for s in result.steps].count("search") == 1
    [repeat] = tool_results(llm, 2)
    assert repeat["is_error"] is True
    assert "already searched" in repeat["content"]


def test_empty_query_is_rejected_without_searching(notes):
    llm = FakeLLM(
        tool_call("search", query="  "),
        tool_call("search", query="leash"),
        tool_call("answer"),
        ANSWER,
    )

    result = run(notes, llm)

    [empty] = tool_results(llm, 1)
    assert (empty["is_error"], empty["content"]) == (True, "Give a non-empty query.")
    assert result.status == "answered"


def test_empty_reply_is_not_sent_back_as_an_empty_turn(notes):
    empty = LLMResponse(
        text="", model="fake", input_tokens=100, output_tokens=0, stop_reason="end_turn"
    )
    llm = FakeLLM(empty, tool_call("search", query="leash"), tool_call("answer"), ANSWER)

    run(notes, llm)

    roles = [m.role for m in llm.calls[1]["messages"]]
    assert roles == ["user", "user"]
    assert all(m.content for m in llm.calls[1]["messages"])


def test_budget_estimate_follows_the_growing_conversation(notes):
    # Decide calls of 2,000, 4,000, then 7,000 use 13,000. The last grew by 3,000, so the next
    # is estimated at 10,000: 23,000 > 20,000. The largest-so-far estimate (7,000) would allow it.
    llm = FakeLLM(
        tool_call("search", input_tokens=2_000, query="a"),
        tool_call("search", input_tokens=4_000, query="b"),
        tool_call("search", input_tokens=7_000, query="c"),
        tool_call("answer"),
    )

    result = run(notes, llm)

    assert result.status == "budget"
    assert len(llm.replies) == 1


def test_longest_normal_run_fits_the_step_limit(notes):
    llm = FakeLLM(
        *(tool_call("search", query=q) for q in ("a", "b", "c", "d")),
        tool_call("answer"),
        ANSWER,
    )

    result = run(notes, llm)

    assert len(result.steps) == 9
    assert result.status == "answered"
