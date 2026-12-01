import time

import psycopg

from marginalia.agent.router import route
from marginalia.agent.state import TOKEN_BUDGET, AgentState, RouteDecision, Step
from marginalia.answer.generate import AskResult, answer_question
from marginalia.db import DatabaseError
from marginalia.embed import Embedder, EmbedderError
from marginalia.llm import LLMClient, LLMError
from marginalia.retrieval.hybrid import hybrid_search

SEARCH_K = 5


def _ms(start: float) -> int:
    return round((time.perf_counter() - start) * 1000)


def search_step(conn: psycopg.Connection, embedder: Embedder, state: AgentState) -> Step:
    """Searches with the latest query and adds new chunks to the state."""
    start = time.perf_counter()
    query = state.queries[-1]
    try:
        hits = hybrid_search(conn, embedder, query, state.filters, SEARCH_K)
    except (psycopg.Error, DatabaseError, EmbedderError) as e:
        return Step(
            name="search",
            input={"query": query},
            output={"summary": f'"{query}" failed'},
            duration_ms=_ms(start),
            error=str(e),
        )
    found = [hit.chunk for hit in hits]
    added = state.add_chunks(found)
    return Step(
        name="search",
        input={"query": query},
        output={
            "found": [c.id for c in found],
            "summary": f'"{query}" -> {len(found)} chunks ({added} new)',
        },
        duration_ms=_ms(start),
    )


def route_step(llm: LLMClient, state: AgentState) -> tuple[Step, RouteDecision | None]:
    """Asks the router for the next action. The decision is None if its output stayed invalid."""
    start = time.perf_counter()
    step_input = {"queries": state.queries, "chunks": [c.id for c in state.chunks]}
    try:
        decision, responses, errors = route(llm, state)
    except LLMError as e:
        failed = Step(
            name="route",
            input=step_input,
            output={"summary": "router call failed"},
            duration_ms=_ms(start),
            error=str(e),
        )
        return failed, None
    if decision is None:
        output = {"summary": "invalid router output twice", "errors": errors}
    else:
        summary = f"{decision.action}: {decision.reason}"
        if decision.action == "rewrite":
            summary += f' -> "{decision.new_query}"'
        output = {**decision.model_dump(), "summary": summary, "errors": errors}
    return (
        Step(
            name="route",
            input=step_input,
            output=output,
            input_tokens=sum(r.input_tokens for r in responses),
            output_tokens=sum(r.output_tokens for r in responses),
            duration_ms=_ms(start),
            error=None if decision else "; ".join(errors),
        ),
        decision,
    )


def answer_step(llm: LLMClient, state: AgentState) -> tuple[Step, AskResult | None]:
    """Answers from every chunk found, with the M3 validate-and-repair loop.

    The result is None when the model call failed, with the error on the step.
    """
    start = time.perf_counter()
    step_input = {"chunks": [c.id for c in state.chunks]}
    try:
        remaining = TOKEN_BUDGET - state.input_tokens
        ask = answer_question(llm, state.question, state.chunks, token_budget=remaining)
    except LLMError as e:
        failed = Step(
            name="answer",
            input=step_input,
            output={"summary": "answer call failed"},
            duration_ms=_ms(start),
            error=str(e),
        )
        return failed, None
    verified = ask.answer is not None
    return (
        Step(
            name="answer",
            input=step_input,
            output={
                "verified": verified,
                "attempts": len(ask.attempts),
                "summary": f"{'verified answer' if verified else 'no verified answer'}"
                f" after {len(ask.attempts)} attempts",
            },
            input_tokens=ask.input_tokens,
            output_tokens=ask.output_tokens,
            duration_ms=_ms(start),
        ),
        ask,
    )


def refuse_step(state: AgentState) -> Step:
    return Step(
        name="refuse",
        input={"chunks": [c.id for c in state.chunks]},
        output={"summary": "the notes don't cover this question"},
    )
