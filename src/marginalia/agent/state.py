from typing import Literal

from pydantic import BaseModel, Field, ValidationInfo, model_validator

from marginalia.answer.generate import AskResult
from marginalia.models import Chunk
from marginalia.retrieval.filters import SearchFilters

MAX_SEARCHES = 3
MAX_STEPS = 8
TOKEN_BUDGET = 20_000  # input tokens per run
MAX_CHUNKS = 10

Status = Literal["answered", "refused", "step_limit", "budget", "error"]


def same_query(a: str, b: str) -> bool:
    return " ".join(a.lower().split()) == " ".join(b.lower().split())


class RouteDecision(BaseModel):
    """The next step: answer from the chunks found, search again with a new query, or refuse."""

    action: Literal["answer", "rewrite", "refuse"]
    reason: str = Field(min_length=1)
    new_query: str | None = None

    # Validated with context={"queries": [queries tried so far]}.
    @model_validator(mode="after")
    def _new_query_for_rewrite(self, info: ValidationInfo) -> "RouteDecision":
        if self.action == "rewrite":
            if not self.new_query or not self.new_query.strip():
                raise ValueError("rewrite needs a new_query")
            tried = (info.context or {}).get("queries", [])
            if any(same_query(self.new_query, q) for q in tried):
                raise ValueError(f"new_query {self.new_query!r} was already tried")
        return self


class Step(BaseModel):
    name: Literal["search", "route", "decide", "answer", "refuse"]  # decide: a tool-use model call
    input: dict
    output: dict  # always has a one-line "summary" for the trace
    input_tokens: int = 0
    output_tokens: int = 0
    duration_ms: int = 0
    error: str | None = None


class AgentState(BaseModel):
    question: str
    filters: SearchFilters
    queries: list[str]  # starts with the question
    chunks: list[Chunk] = []  # deduplicated, at most MAX_CHUNKS, in the order found
    steps: list[Step] = []

    @property
    def searches(self) -> int:
        return sum(1 for step in self.steps if step.name == "search")

    @property
    def input_tokens(self) -> int:
        return sum(step.input_tokens for step in self.steps)

    @property
    def output_tokens(self) -> int:
        return sum(step.output_tokens for step in self.steps)

    def add_chunks(self, found: list[Chunk]) -> int:
        """Adds chunks not seen before, up to MAX_CHUNKS, and returns how many were added."""
        seen = {chunk.id for chunk in self.chunks}
        new = [chunk for chunk in found if chunk.id not in seen]
        new = new[: MAX_CHUNKS - len(self.chunks)]
        self.chunks.extend(new)
        return len(new)

    def can_afford_call(self, estimate: int | None = None) -> bool:
        """Whether one more model call fits the token budget. Without an estimate, the next
        call is assumed to cost as much as the largest so far."""
        if estimate is None:
            estimate = max((step.input_tokens for step in self.steps), default=0)
        return self.input_tokens + estimate <= TOKEN_BUDGET


class AgentResult(BaseModel):
    question: str
    status: Status
    ask: AskResult | None  # the answer step's result, None if the run never answered
    fallback_sources: list[Chunk]  # set when a limit or error stopped the run
    steps: list[Step]
    run_id: int | None = None

    @property
    def input_tokens(self) -> int:
        return sum(step.input_tokens for step in self.steps)

    @property
    def output_tokens(self) -> int:
        return sum(step.output_tokens for step in self.steps)
