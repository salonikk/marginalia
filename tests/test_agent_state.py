import pytest
from pydantic import ValidationError

from agent_helpers import chunk, decision
from marginalia.agent.state import MAX_CHUNKS, TOKEN_BUDGET, AgentState, RouteDecision, Step
from marginalia.retrieval.filters import SearchFilters


def state(**kwargs) -> AgentState:
    return AgentState(question="q", filters=SearchFilters(), queries=["q"], **kwargs)


def validate(text: str, queries: list[str]) -> RouteDecision:
    return RouteDecision.model_validate_json(text, context={"queries": queries})


def test_rewrite_with_a_new_query_is_valid():
    assert validate(decision("rewrite", new_query="leash pulling"), ["dog walks"]).new_query


def test_rewrite_without_a_new_query_is_rejected():
    with pytest.raises(ValidationError, match="needs a new_query"):
        validate(decision("rewrite"), ["dog walks"])


@pytest.mark.parametrize("repeat", ["dog walks", "  Dog   WALKS "])
def test_rewrite_repeating_a_tried_query_is_rejected(repeat):
    with pytest.raises(ValidationError, match="already tried"):
        validate(decision("rewrite", new_query=repeat), ["dog walks"])


@pytest.mark.parametrize("action", ["answer", "refuse"])
def test_answer_and_refuse_need_no_new_query(action):
    assert validate(decision(action), ["dog walks"]).action == action


def test_empty_reason_is_rejected():
    with pytest.raises(ValidationError):
        validate(decision("answer", reason=""), [])


def test_add_chunks_skips_duplicates_and_keeps_order():
    s = state()
    assert s.add_chunks([chunk(1), chunk(2)]) == 2
    assert s.add_chunks([chunk(2), chunk(3)]) == 1
    assert [c.id for c in s.chunks] == ["note1.md#0", "note2.md#0", "note3.md#0"]


def test_add_chunks_stops_at_the_cap():
    s = state()
    s.add_chunks([chunk(n) for n in range(MAX_CHUNKS - 1)])
    assert s.add_chunks([chunk(100), chunk(101)]) == 1
    assert len(s.chunks) == MAX_CHUNKS


def step(input_tokens: int, name: str = "route") -> Step:
    return Step(name=name, input={}, output={"summary": ""}, input_tokens=input_tokens)


def test_first_call_is_always_affordable():
    assert state().can_afford_call()


def test_next_call_is_estimated_as_the_largest_so_far():
    # 12,000 used + 6,000 largest = 18,000 fits. 19,000 used + 9,500 largest does not.
    assert state(steps=[step(6_000), step(6_000)]).can_afford_call()
    assert not state(steps=[step(9_500), step(9_500)]).can_afford_call()


def test_a_call_that_lands_exactly_on_the_budget_is_allowed():
    assert state(steps=[step(TOKEN_BUDGET // 2)]).can_afford_call()


def test_searches_counts_search_steps():
    assert state(steps=[step(0, "search"), step(5), step(0, "search")]).searches == 2
