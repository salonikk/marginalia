import json

import pytest

from fakes import FakeLLM
from marginalia import cli
from marginalia.llm import LLMError

LEASH_QUOTE = "Stop when the leash goes tight."


@pytest.fixture
def indexed(cli_db, tmp_path, capsys):
    (tmp_path / "walks.md").write_text(f"# Walks\n\n## Leash\n\n{LEASH_QUOTE}\n")
    (tmp_path / "vet.html").write_text("<title>Vet</title><p>Rabies shot booked.</p>")
    cli.main(["db", "init"])
    cli.main(["index", str(tmp_path)])
    capsys.readouterr()
    return cli_db


def use_llm(monkeypatch, *replies) -> FakeLLM:
    llm = FakeLLM(*replies)
    monkeypatch.setattr(cli, "make_llm", lambda: llm)
    return llm


def answer(quote: str) -> str:
    return json.dumps(
        {
            "status": "answered",
            "answer": "Stop walking when the leash is tight.",
            "citations": [{"chunk_id": "walks.md#0", "quote": quote}],
        }
    )


def test_ask_prints_the_answer_and_its_quoted_sources(indexed, monkeypatch, capsys):
    use_llm(monkeypatch, answer(LEASH_QUOTE))

    assert cli.main(["ask", "What do I do when he pulls?"]) == 0

    assert capsys.readouterr().out.splitlines() == [
        "Stop walking when the leash is tight.",
        "",
        "Sources:",
        "[1] walks.md > Walks > Leash",
        f'    "{LEASH_QUOTE}"',
    ]


def test_each_citation_is_listed_with_its_source(indexed, monkeypatch, capsys):
    two = json.dumps(
        {
            "status": "answered",
            "answer": "Stop walking, and keep his rabies shot booked.",
            "citations": [
                {"chunk_id": "walks.md#0", "quote": LEASH_QUOTE},
                {"chunk_id": "vet.html#0", "quote": "Rabies shot booked."},
            ],
        }
    )
    use_llm(monkeypatch, two)

    assert cli.main(["ask", "What do I do?"]) == 0

    lines = capsys.readouterr().out.splitlines()
    assert lines[3:] == [
        "[1] walks.md > Walks > Leash",
        f'    "{LEASH_QUOTE}"',
        "[2] vet.html",
        '    "Rabies shot booked."',
    ]


def test_model_not_found_prints_the_answer_without_sources(indexed, monkeypatch, capsys):
    not_found = json.dumps(
        {"status": "not_found", "answer": "The notes don't say.", "citations": []}
    )
    use_llm(monkeypatch, not_found)

    assert cli.main(["ask", "What is the capital of France?"]) == 0
    assert capsys.readouterr().out.strip() == "The notes don't say."


def test_no_matching_notes_answers_not_found_without_a_model(indexed, monkeypatch, capsys):
    def no_llm():
        raise AssertionError("LLM created")

    monkeypatch.setattr(cli, "make_llm", no_llm)

    assert cli.main(["ask", "leash", "--prefix", "papers/"]) == 0
    assert capsys.readouterr().out.strip() == "No notes match this question."


def test_verbose_shows_each_attempt_with_its_errors_and_tokens(indexed, monkeypatch, capsys):
    use_llm(monkeypatch, answer("Stop if the leash gets tight."), answer(LEASH_QUOTE))

    assert cli.main(["ask", "What do I do?", "--verbose"]) == 0

    out = capsys.readouterr().out.splitlines()
    i = out.index("attempt 1: 100 in / 20 out")
    assert out[i + 1].startswith("  citations.0.quote: ")
    assert out[i + 2 :] == ["attempt 2: 100 in / 20 out, valid", "total: 2 calls, 200 in / 40 out"]


def test_answer_that_is_never_fixed_shows_the_fallback(indexed, monkeypatch, capsys):
    bad = answer("Stop if the leash gets tight.")
    use_llm(monkeypatch, bad, bad, bad)

    assert cli.main(["ask", "What do I do?"]) == 0

    out = capsys.readouterr().out
    assert out.startswith("I couldn't produce a verified answer. These sources may help:\n")
    assert "- walks.md > Walks > Leash" in out
    assert "Stop walking" not in out


def test_missing_api_key_exits_with_instructions(indexed, monkeypatch, capsys):
    def no_key():
        raise LLMError("ANTHROPIC_API_KEY is not set. Export your Anthropic API key first.")

    monkeypatch.setattr(cli, "make_llm", no_key)

    assert cli.main(["ask", "What do I do?"]) == 1
    assert "ANTHROPIC_API_KEY is not set" in capsys.readouterr().err


def test_ask_before_init_exits_with_instructions(cli_db, monkeypatch, capsys):
    use_llm(monkeypatch)
    assert cli.main(["ask", "What do I do?"]) == 1
    assert "marginalia db init" in capsys.readouterr().err


def test_ask_prefix_outside_notes_folder_is_a_usage_error(indexed, capsys):
    with pytest.raises(SystemExit) as exc:
        cli.main(["ask", "x", "--prefix", "../secrets/"])
    assert exc.value.code == 2
