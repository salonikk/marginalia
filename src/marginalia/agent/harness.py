import psycopg

from marginalia.agent.state import (
    MAX_SEARCHES,
    MAX_STEPS,
    AgentResult,
    AgentState,
    Status,
)
from marginalia.agent.steps import answer_step, refuse_step, route_step, search_step
from marginalia.answer.generate import FALLBACK_SOURCES, AskResult
from marginalia.embed import Embedder
from marginalia.llm import LLMClient
from marginalia.retrieval.filters import SearchFilters


def finish(state: AgentState, status: Status, ask: AskResult | None = None) -> AgentResult:
    """The run's result. A run stopped by a limit or error lists the sources found so far."""
    stopped = status in ("step_limit", "budget", "error")
    return AgentResult(
        question=state.question,
        status=status,
        ask=ask,
        fallback_sources=state.chunks[:FALLBACK_SOURCES] if stopped else [],
        steps=state.steps,
    )


def run_agent(
    conn: psycopg.Connection,
    embedder: Embedder,
    llm: LLMClient,
    question: str,
    filters: SearchFilters,
) -> AgentResult:
    """Searches, routes, and rewrites until it can answer or refuse, within the limits."""
    state = AgentState(question=question, filters=filters, queries=[question])
    while True:
        # The longest normal run is 7 steps, so this limit is a backstop against bugs.
        if len(state.steps) >= MAX_STEPS:
            return finish(state, "step_limit")
        state.steps.append(search_step(conn, embedder, state))
        # After a failed search the router gets one chance to answer or refuse, not search again.
        search_failed = state.steps[-1].error is not None
        if len(state.steps) >= MAX_STEPS:
            return finish(state, "step_limit")
        if not state.can_afford_call():
            return finish(state, "budget")
        step, decision = route_step(llm, state)
        state.steps.append(step)
        if sum(1 for s in state.steps if s.error) >= 2:
            return finish(state, "error")
        rewrite = decision is not None and decision.action == "rewrite"
        if rewrite and not search_failed and state.searches < MAX_SEARCHES:
            state.queries.append(decision.new_query)
            continue
        # Nothing found because a search failed: don't refuse with "not in your notes".
        if not state.chunks and any(s.name == "search" and s.error for s in state.steps):
            return finish(state, "error")
        if (decision is not None and decision.action == "refuse") or not state.chunks:
            state.steps.append(refuse_step(state))
            return finish(state, "refused")
        else:
            if len(state.steps) >= MAX_STEPS:
                return finish(state, "step_limit")
            if not state.can_afford_call():
                return finish(state, "budget")
            step, ask = answer_step(llm, state)
            state.steps.append(step)
            if ask is None:
                return finish(state, "error")
            if ask.out_of_budget:
                return finish(state, "budget")
            return finish(state, "answered", ask)
