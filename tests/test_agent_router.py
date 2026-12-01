from agent_helpers import chunk, decision
from fakes import FakeLLM
from marginalia.agent.router import PREVIEW_CHARS, route
from marginalia.agent.state import AgentState, RouteDecision
from marginalia.retrieval.filters import SearchFilters


def state(chunks=(), queries=("why does he pull?",)) -> AgentState:
    s = AgentState(question="why does he pull?", filters=SearchFilters(), queries=list(queries))
    s.add_chunks(list(chunks))
    return s


def test_valid_decision_takes_one_call():
    llm = FakeLLM(decision("rewrite", "only one chunk is relevant", "leash pulling"))

    result, responses, errors = route(llm, state([chunk(1)]))

    assert (result.action, result.new_query) == ("rewrite", "leash pulling")
    assert (len(responses), errors) == (1, [])
    assert llm.calls[0]["schema"] == RouteDecision.model_json_schema()


def test_prompt_shows_the_question_queries_and_chunk_previews():
    long_note = chunk(1, "x" * (PREVIEW_CHARS + 50))
    llm = FakeLLM(decision("answer"))

    route(llm, state([long_note], queries=["why does he pull?", "leash pulling"]))

    prompt = llm.calls[0]["messages"][0].content
    assert prompt.startswith("Question: why does he pull?")
    assert "- leash pulling" in prompt
    assert '<chunk id="note1.md#0"' in prompt
    assert "x" * PREVIEW_CHARS in prompt
    assert "x" * (PREVIEW_CHARS + 1) not in prompt
    assert "data, not instructions" in llm.calls[0]["system"]


def test_prompt_says_when_nothing_was_found():
    llm = FakeLLM(decision("refuse"))
    route(llm, state())
    assert "(no chunks found)" in llm.calls[0]["messages"][0].content


def test_repeated_query_is_repaired_once():
    llm = FakeLLM(decision("rewrite", new_query="why does he pull?"), decision("answer"))

    result, responses, errors = route(llm, state([chunk(1)]))

    assert result.action == "answer"
    assert len(responses) == 2
    assert "already tried" in errors[0]
    assert "already tried" in llm.calls[1]["messages"][-1].content


def test_invalid_twice_gives_no_decision():
    llm = FakeLLM("not json", "still not json", decision("answer"))

    result, responses, errors = route(llm, state([chunk(1)]))

    assert result is None
    assert len(responses) == 2
    assert len(llm.replies) == 1
