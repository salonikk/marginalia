import re

from pydantic import BaseModel, ValidationError

from marginalia.answer.prompt import SYSTEM, build_messages
from marginalia.answer.schema import Answer
from marginalia.llm import LLMClient
from marginalia.models import Chunk

FALLBACK_SOURCES = 3
_FENCE = re.compile(r"^\s*```(?:json)?\s*\n(.*)\n\s*```\s*$", re.DOTALL)


class AskResult(BaseModel):
    question: str
    chunks: list[Chunk]  # the retrieved chunks the answer was built from
    answer: Answer | None  # None when the fallback was used
    fallback_sources: list[Chunk]
    attempts: int
    validation_errors: list[str]
    input_tokens: int
    output_tokens: int


def strip_fence(text: str) -> str:
    """The text inside one surrounding Markdown code fence, or the text unchanged."""
    match = _FENCE.match(text)
    return match.group(1) if match else text


def _errors(e: ValidationError) -> list[str]:
    return [
        f"{'.'.join(str(p) for p in err['loc']) or 'answer'}: {err['msg']}" for err in e.errors()
    ]


def answer_question(llm: LLMClient | None, question: str, chunks: list[Chunk]) -> AskResult:
    """Answers from the retrieved chunks, or falls back to listing them if the reply is invalid.

    With no chunks the answer is "not found" and the model is never called, so llm may be None.
    """
    if not chunks:
        not_found = Answer(status="not_found", answer="No notes match this question.", citations=[])
        return AskResult(
            question=question,
            chunks=[],
            answer=not_found,
            fallback_sources=[],
            attempts=0,
            validation_errors=[],
            input_tokens=0,
            output_tokens=0,
        )

    response = llm.complete(SYSTEM, build_messages(question, chunks), Answer.model_json_schema())
    answer = None
    if response.stop_reason == "refusal":
        errors = ["the model refused to answer"]
    elif response.stop_reason in ("max_tokens", "model_context_window_exceeded"):
        errors = ["the response was cut off"]
    else:
        try:
            answer = Answer.model_validate_json(
                strip_fence(response.text), context={"chunks": {c.id: c for c in chunks}}
            )
            errors = []
        except ValidationError as e:
            errors = _errors(e)
    return AskResult(
        question=question,
        chunks=chunks,
        answer=answer,
        fallback_sources=[] if answer else chunks[:FALLBACK_SOURCES],
        attempts=1,
        validation_errors=errors,
        input_tokens=response.input_tokens,
        output_tokens=response.output_tokens,
    )
