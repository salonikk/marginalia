import json

import pytest
from pydantic import ValidationError

from marginalia.answer.schema import Answer
from marginalia.models import Chunk

VACCINES = Chunk(
    id="vet.md#1",
    source="vet.md",
    doc_type="markdown",
    title="Vet Visits",
    heading_path=("Vet Visits", "Vaccines"),
    text="Core vaccines for dogs are rabies and DHPP.\nHis next one is due in March 2027.",
    ordinal=1,
)
CONTEXT = {"chunks": {VACCINES.id: VACCINES}}


def reply(*citations: tuple[str, str], status: str = "answered") -> str:
    return json.dumps(
        {
            "status": status,
            "answer": "The booster is due in March 2027.",
            "citations": [{"chunk_id": c, "quote": q} for c, q in citations],
        }
    )


def errors(text: str) -> list[tuple[str, str]]:
    with pytest.raises(ValidationError) as exc:
        Answer.model_validate_json(text, context=CONTEXT)
    return [(".".join(str(p) for p in e["loc"]), e["msg"]) for e in exc.value.errors()]


def test_exact_quote_from_a_retrieved_chunk_is_valid():
    answer = Answer.model_validate_json(
        reply(("vet.md#1", "His next one is due in March 2027.")), context=CONTEXT
    )
    assert answer.citations[0].chunk_id == "vet.md#1"


def test_quote_across_a_line_break_matches_after_collapsing_whitespace():
    text = reply(("vet.md#1", "rabies and DHPP.   His next one"))
    assert Answer.model_validate_json(text, context=CONTEXT).status == "answered"


def test_paraphrased_quote_is_rejected_naming_the_chunk():
    [(loc, msg)] = errors(reply(("vet.md#1", "his booster is due in March 2027")))
    assert loc == "citations.0.quote"
    assert "vet.md#1" in msg


def test_quote_with_different_capitalization_is_rejected():
    [(loc, _)] = errors(reply(("vet.md#1", "core vaccines for dogs")))
    assert loc == "citations.0.quote"


def test_chunk_that_was_not_retrieved_is_rejected_with_one_error():
    # The quote can't be checked against an unknown chunk, so only the id is reported.
    [(loc, msg)] = errors(reply(("beagle.md#0", "His next one is due in March 2027.")))
    assert loc == "citations.0.chunk_id"
    assert "beagle.md#0" in msg


def test_each_citation_is_checked():
    text = reply(
        ("vet.md#1", "His next one is due in March 2027."),
        ("vet.md#1", "rabies shots every single year"),
    )
    assert [loc for loc, _ in errors(text)] == ["citations.1.quote"]


def test_quote_shorter_than_ten_characters_is_rejected():
    [(loc, _)] = errors(reply(("vet.md#1", "DHPP")))
    assert loc == "citations.0.quote"


@pytest.mark.parametrize("quote", [" " * 12, "   DHPP     "])
def test_quote_under_ten_characters_after_collapsing_whitespace_is_rejected(quote):
    [(loc, _)] = errors(reply(("vet.md#1", quote)))
    assert loc == "citations.0.quote"


def test_validating_without_retrieved_chunks_is_a_validation_error():
    with pytest.raises(ValidationError):
        Answer.model_validate_json(reply(("vet.md#1", "His next one is due in March 2027.")))


def test_answered_without_citations_is_rejected():
    [(_, msg)] = errors(reply())
    assert "citation" in msg


def test_not_found_with_citations_is_rejected():
    [(_, msg)] = errors(
        reply(("vet.md#1", "His next one is due in March 2027."), status="not_found")
    )
    assert "citation" in msg


def test_not_found_without_citations_is_valid():
    answer = Answer.model_validate_json(reply(status="not_found"), context=CONTEXT)
    assert answer.status == "not_found"


def test_invalid_json_is_rejected():
    assert errors('{"status": "answered", ')
