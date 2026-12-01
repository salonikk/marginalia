import re

from pydantic import BaseModel, ValidationError, computed_field

from marginalia.answer.prompt import SYSTEM, build_messages
from marginalia.answer.schema import Answer
from marginalia.llm import LLMClient, LLMResponse, Message
from marginalia.models import Chunk

MAX_REPAIRS = 2
FALLBACK_SOURCES = 3
REFUSED = "the model refused to answer"
CUT_OFF = "the response was cut off; answer more briefly"
TOO_LONG = "the reply ran out of context window"
GAVE_UP = "switched to not_found during a repair instead of fixing the citations"
_FENCE = re.compile(r"^\s*```(?:json)?\s*\n(.*)\n\s*```\s*$", re.DOTALL)


class Attempt(BaseModel):
    errors: list[str]  # empty when the reply was valid
    input_tokens: int
    output_tokens: int


class AskResult(BaseModel):
    question: str
    chunks: list[Chunk]  # the retrieved chunks the answer was built from
    answer: Answer | None  # None when the fallback was used
    fallback_sources: list[Chunk]
    attempts: list[Attempt]  # one per model call
    out_of_budget: bool = False  # True when the token budget stopped the repairs

    @computed_field
    @property
    def input_tokens(self) -> int:
        return sum(a.input_tokens for a in self.attempts)

    @computed_field
    @property
    def output_tokens(self) -> int:
        return sum(a.output_tokens for a in self.attempts)


def strip_fence(text: str) -> str:
    """The text inside one surrounding Markdown code fence, or the text unchanged."""
    match = _FENCE.match(text)
    return match.group(1) if match else text


def format_errors(e: ValidationError) -> list[str]:
    # Model validator errors have no field path, so they are reported at the root.
    return [
        f"{'.'.join(str(p) for p in err['loc']) or '(root)'}: {err['msg']}" for err in e.errors()
    ]


def check_reply(response: LLMResponse, chunks: list[Chunk]) -> tuple[Answer | None, list[str]]:
    """The validated answer and no errors, or None and the errors to repair."""
    if response.stop_reason == "refusal":
        return None, [REFUSED]
    if response.stop_reason == "model_context_window_exceeded":
        return None, [TOO_LONG]
    if response.stop_reason == "max_tokens":
        return None, [CUT_OFF]
    try:
        answer = Answer.model_validate_json(
            strip_fence(response.text), context={"chunks": {c.id: c for c in chunks}}
        )
    except ValidationError as e:
        return None, format_errors(e)
    return answer, []


def can_repair(errors: list[str]) -> bool:
    """A refusal would repeat, a repair only makes a full context window fuller, and a model
    that gave up on a repair would likely give up again."""
    return not {REFUSED, TOO_LONG, GAVE_UP} & set(errors)


ANSWER_REPAIR = "Keep the same status and copy quotes exactly from the chunk text."


def repair_messages(
    messages: list[Message], reply: str, errors: list[str], instruction: str = ANSWER_REPAIR
) -> list[Message]:
    """The conversation so far, the invalid reply, and a request to fix the listed errors."""
    problems = "\n".join(f"- {error}" for error in errors)
    return [
        *messages,
        # The API rejects empty turns, and a cut-off reply can be empty.
        Message(role="assistant", content=reply or "(empty reply)"),
        Message(
            role="user",
            content=(
                f"Your reply failed validation:\n{problems}\n"
                f"{instruction} Reply with corrected JSON only."
            ),
        ),
    ]


def _result(
    question: str, chunks: list[Chunk], answer: Answer | None, attempts: list[Attempt]
) -> AskResult:
    return AskResult(
        question=question,
        chunks=chunks,
        answer=answer,
        fallback_sources=[] if answer else chunks[:FALLBACK_SOURCES],
        attempts=attempts,
    )


def answer_question(
    llm: LLMClient | None, question: str, chunks: list[Chunk], token_budget: int | None = None
) -> AskResult:
    """Answers from the retrieved chunks, repairing invalid replies up to MAX_REPAIRS times,
    then falls back to listing the top sources.

    With no chunks the answer is "not found" and the model is never called, so llm may be None.
    With a token_budget, a repair is skipped when it would push input tokens past it,
    estimating each repair as at least as large as the biggest call so far.
    """
    if not chunks:
        not_found = Answer(status="not_found", answer="No notes match this question.", citations=[])
        return _result(question, [], not_found, [])

    messages = build_messages(question, chunks)
    attempts: list[Attempt] = []
    while len(attempts) < 1 + MAX_REPAIRS:
        if token_budget is not None and attempts:
            used = sum(a.input_tokens for a in attempts)
            if used + max(a.input_tokens for a in attempts) > token_budget:
                result = _result(question, chunks, None, attempts)
                return result.model_copy(update={"out_of_budget": True})
        model_response = llm.complete(SYSTEM, messages, Answer.model_json_schema())
        result, errors = check_reply(model_response, chunks)
        # A repair that answers not_found escapes the citation check, so it counts as a failure.
        if result is not None and result.status == "not_found" and attempts:
            result, errors = None, [GAVE_UP]
        attempts.append(
            Attempt(
                errors=errors,
                input_tokens=model_response.input_tokens,
                output_tokens=model_response.output_tokens,
            )
        )
        if result is not None:
            return _result(question, chunks, result, attempts)
        if not can_repair(errors):
            return _result(question, chunks, None, attempts)
        messages = repair_messages(messages, model_response.text, errors)
    return _result(question, chunks, None, attempts)
