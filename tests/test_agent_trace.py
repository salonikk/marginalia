from datetime import UTC, datetime, timedelta

import pytest

from marginalia.agent.state import AgentResult, Step
from marginalia.agent.trace import save_run

START = datetime(2026, 11, 30, 12, 0, tzinfo=UTC)


def result() -> AgentResult:
    return AgentResult(
        question="why does he pull?",
        status="answered",
        ask=None,
        fallback_sources=[],
        steps=[
            Step(name="search", input={"query": "q"}, output={"summary": "s"}, duration_ms=12),
            Step(
                name="route",
                input={"queries": ["q"]},
                output={"action": "answer", "summary": "answer: ok"},
                input_tokens=900,
                output_tokens=30,
                duration_ms=700,
            ),
            Step(name="search", input={"query": "q2"}, output={"summary": "f"}, error="db down"),
        ],
    )


def test_run_and_steps_are_saved_in_order(db):
    run_id = save_run(db, result(), START, START + timedelta(seconds=2))

    run = db.execute(
        "SELECT question, engine, status, input_tokens, output_tokens, finished_at - started_at"
        " FROM runs WHERE id = %s",
        (run_id,),
    ).fetchone()
    assert run == ("why does he pull?", "graph", "answered", 900, 30, timedelta(seconds=2))

    steps = db.execute(
        "SELECT ordinal, name, input, output, input_tokens, duration_ms, error FROM run_steps"
        " WHERE run_id = %s ORDER BY ordinal",
        (run_id,),
    ).fetchall()
    assert [(s[0], s[1]) for s in steps] == [(1, "search"), (2, "route"), (3, "search")]
    assert steps[1][2:6] == (
        {"queries": ["q"]},
        {"action": "answer", "summary": "answer: ok"},
        900,
        700,
    )
    assert steps[2][6] == "db down"


def test_each_run_gets_its_own_id(db):
    first = save_run(db, result(), START, START)
    assert save_run(db, result(), START, START) == first + 1


def test_engine_is_recorded(db):
    run_id = save_run(db, result(), START, START, engine="tools")
    assert db.execute("SELECT engine FROM runs WHERE id = %s", (run_id,)).fetchone()[0] == "tools"


def test_a_failed_save_leaves_no_partial_run(db):
    bad = result()
    bad.steps[2].output["when"] = START  # not JSON serializable, so the third insert fails

    with pytest.raises(TypeError):
        save_run(db, bad, START, START)

    assert db.execute("SELECT count(*) FROM runs").fetchone()[0] == 0
    assert db.execute("SELECT count(*) FROM run_steps").fetchone()[0] == 0
