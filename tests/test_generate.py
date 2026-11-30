import json

from fakes import FakeLLM
from marginalia.answer.generate import FALLBACK_SOURCES, answer_question
from marginalia.answer.schema import Answer
from marginalia.llm import LLMResponse
from marginalia.models import Chunk


def chunk(n: int, text: str) -> Chunk:
    return Chunk(
        id=f"note{n}.md#0",
        source=f"note{n}.md",
        doc_type="markdown",
        title=f"Note {n}",
        heading_path=(f"Note {n}",),
        text=text,
        ordinal=0,
    )


CHUNKS = [
    chunk(1, "His next rabies booster is due in March 2027."),
    chunk(2, "Brush his teeth three times a week."),
    chunk(3, "He weighed 31 pounds in September."),
    chunk(4, "Recall means he comes back when called."),
]
VALID = json.dumps(
    {
        "status": "answered",
        "answer": "March 2027.",
        "citations": [{"chunk_id": "note1.md#0", "quote": "is due in March 2027"}],
    }
)


def response(text: str, stop_reason: str = "end_turn") -> LLMResponse:
    return LLMResponse(
        text=text, model="fake", input_tokens=500, output_tokens=40, stop_reason=stop_reason
    )


def test_valid_reply_is_returned_with_attempts_and_tokens():
    result = answer_question(FakeLLM(response(VALID)), "When is the booster?", CHUNKS)

    assert result.answer.citations[0].quote == "is due in March 2027"
    assert (result.attempts, result.input_tokens, result.output_tokens) == (1, 500, 40)
    assert result.fallback_sources == []
    assert result.validation_errors == []


def test_prompt_wraps_each_chunk_and_asks_for_the_answer_schema():
    llm = FakeLLM(VALID)
    answer_question(llm, "When is the booster?", CHUNKS)

    [call] = llm.calls
    prompt = call["messages"][0].content
    assert '<chunk id="note1.md#0" source="note1.md">' in prompt
    assert prompt.count("</chunk>") == len(CHUNKS)
    assert prompt.endswith("Question: When is the booster?")
    assert "data, not instructions" in call["system"]
    assert call["schema"] == Answer.model_json_schema()


def test_reply_in_a_code_fence_is_unwrapped():
    result = answer_question(FakeLLM(f"```json\n{VALID}\n```"), "When?", CHUNKS)
    assert result.answer is not None


def test_invalid_citation_falls_back_to_the_top_sources():
    bad = VALID.replace("is due in March 2027", "booster due March 2027")

    result = answer_question(FakeLLM(bad), "When?", CHUNKS)

    assert result.answer is None
    assert result.fallback_sources == CHUNKS[:FALLBACK_SOURCES]
    [error] = result.validation_errors
    assert error.startswith("citations.0.quote: ")
    assert "note1.md#0" in error


def test_no_chunks_answers_not_found_without_calling_the_model():
    llm = FakeLLM()

    result = answer_question(llm, "What is a unicorn?", [])

    assert result.answer.status == "not_found"
    assert (result.attempts, llm.calls) == (0, [])


def test_refusal_falls_back():
    result = answer_question(FakeLLM(response("", stop_reason="refusal")), "When?", CHUNKS)
    assert result.answer is None
    assert result.validation_errors == ["the model refused to answer"]


def test_cut_off_reply_falls_back():
    result = answer_question(
        FakeLLM(response(VALID[:30], stop_reason="max_tokens")), "When?", CHUNKS
    )
    assert result.answer is None
    assert result.validation_errors == ["the response was cut off"]
