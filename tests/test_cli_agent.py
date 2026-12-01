import json

import psycopg
import pytest

from agent_helpers import decision
from fakes import FakeLLM
from marginalia import cli
from marginalia.llm import LLMError

LEASH = "Stop when the leash goes tight."
ANSWER = json.dumps(
    {
        "status": "answered",
        "answer": "Stop walking when the leash is tight.",
        "citations": [{"chunk_id": "walks.md#0", "quote": LEASH}],
    }
)


@pytest.fixture
def indexed(cli_db, tmp_path, capsys):
    (tmp_path / "walks.md").write_text(f"# Walks\n\n## Leash\n\n{LEASH}\n")
    (tmp_path / "vet.html").write_text("<title>Vet</title><p>Rabies shot booked.</p>")
    cli.main(["db", "init"])
    cli.main(["index", str(tmp_path)])
    capsys.readouterr()
    return cli_db


def use_llm(monkeypatch, *replies) -> FakeLLM:
    llm = FakeLLM(*replies)
    monkeypatch.setattr(cli, "make_llm", lambda: llm)
    return llm


def test_agent_prints_the_answer_sources_and_run_id(indexed, monkeypatch, capsys):
    use_llm(monkeypatch, decision("answer"), ANSWER)

    assert cli.main(["agent", "Why does he pull?"]) == 0

    out = capsys.readouterr().out.splitlines()
    assert out[:5] == [
        "Stop walking when the leash is tight.",
        "",
        "Sources:",
        "[1] walks.md > Walks > Leash",
        f'    "{LEASH}"',
    ]
    assert out[-1] == "run 1"
    assert indexed.execute("SELECT count(*) FROM run_steps WHERE run_id = 1").fetchone()[0] == 3


def test_trace_prints_each_step_with_its_decision(indexed, monkeypatch, capsys):
    use_llm(
        monkeypatch, decision("rewrite", "too vague", "leash pulling"), decision("answer"), ANSWER
    )

    assert cli.main(["agent", "Why does he pull?", "--trace"]) == 0

    out = capsys.readouterr().out
    assert '1. search: "Why does he pull?" -> 2 chunks (2 new)' in out
    assert '2. route: rewrite: too vague -> "leash pulling"  [100 in / 20 out' in out
    assert '3. search: "leash pulling" -> 2 chunks (0 new)' in out
    assert "5. answer: verified answer after 1 attempts" in out
    assert "total: 5 steps, 300 in / 60 out" in out


def test_tools_engine_runs_the_tool_loop_and_records_its_engine(indexed, monkeypatch, capsys):
    from agent_helpers import tool_call

    use_llm(monkeypatch, tool_call("search", query="leash"), tool_call("answer"), ANSWER)

    assert cli.main(["agent", "Why does he pull?", "--engine", "tools", "--trace"]) == 0

    out = capsys.readouterr().out
    assert out.startswith("Stop walking when the leash is tight.")
    assert '1. decide: search("leash")' in out
    assert "3. decide: answer()" in out
    engine = indexed.execute("SELECT engine FROM runs ORDER BY id DESC LIMIT 1").fetchone()[0]
    assert engine == "tools"


def test_graph_is_the_default_engine(indexed, monkeypatch, capsys):
    use_llm(monkeypatch, decision("answer"), ANSWER)
    assert cli.main(["agent", "Why does he pull?"]) == 0
    engine = indexed.execute("SELECT engine FROM runs ORDER BY id DESC LIMIT 1").fetchone()[0]
    assert engine == "graph"


def test_refusal_says_the_notes_do_not_cover_it(indexed, monkeypatch, capsys):
    use_llm(monkeypatch, decision("refuse"))

    assert cli.main(["agent", "What is the capital of France?"]) == 0
    assert capsys.readouterr().out.startswith("Your notes don't cover this question.\n")


def test_stopped_run_lists_the_sources_found(indexed, monkeypatch, capsys):
    monkeypatch.setattr("marginalia.agent.harness.MAX_STEPS", 1)
    use_llm(monkeypatch)

    assert cli.main(["agent", "Why does he pull?"]) == 0

    out = capsys.readouterr().out
    assert out.startswith("The agent stopped at its step limit. These sources may help:\n")
    assert "- walks.md > Walks > Leash" in out


def test_run_stopped_by_an_error_lists_the_sources_found(indexed, monkeypatch, capsys):
    use_llm(monkeypatch, decision("answer"), LLMError("overloaded"))

    assert cli.main(["agent", "Why does he pull?", "--trace"]) == 0

    out = capsys.readouterr().out
    assert out.startswith("The agent stopped after an error. These sources may help:\n")
    assert "   error: overloaded" in out


def test_database_without_run_tables_says_to_run_db_init(indexed, monkeypatch, capsys):
    indexed.execute("DROP TABLE run_steps, runs")
    use_llm(monkeypatch)

    assert cli.main(["agent", "Why?"]) == 1
    assert "Run `marginalia db init` to add it." in capsys.readouterr().err


def test_trace_of_a_budget_stop_shows_the_steps_taken(indexed, monkeypatch, capsys):
    from agent_helpers import tokens

    use_llm(monkeypatch, tokens(decision("rewrite", "vague", "leash"), 12_000))

    assert cli.main(["agent", "Why does he pull?", "--trace"]) == 0

    out = capsys.readouterr().out
    assert out.startswith("The agent stopped at its token budget.")
    assert "2. route: rewrite: vague" in out
    assert "total: 3 steps, 12000 in / 10 out" in out


def test_failed_save_still_prints_the_answer_with_a_warning(indexed, monkeypatch, capsys):
    def broken(*args, **kwargs):
        raise psycopg.OperationalError("disk full")

    monkeypatch.setattr(cli, "save_run", broken)
    use_llm(monkeypatch, decision("answer"), ANSWER)

    assert cli.main(["agent", "Why does he pull?"]) == 0

    captured = capsys.readouterr()
    assert captured.out.startswith("Stop walking when the leash is tight.")
    assert "run " not in captured.out
    assert "warning: the run was not saved: disk full" in captured.err


def test_missing_api_key_exits_with_instructions(indexed, monkeypatch, capsys):
    def no_key():
        raise LLMError("ANTHROPIC_API_KEY is not set. Export your Anthropic API key first.")

    monkeypatch.setattr(cli, "make_llm", no_key)

    assert cli.main(["agent", "Why?"]) == 1
    assert "ANTHROPIC_API_KEY is not set" in capsys.readouterr().err


def test_agent_before_init_exits_with_instructions(cli_db, monkeypatch, capsys):
    use_llm(monkeypatch)
    assert cli.main(["agent", "Why?"]) == 1
    assert "marginalia db init" in capsys.readouterr().err
