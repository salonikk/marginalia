import json

from marginalia.llm import LLMResponse
from marginalia.models import Chunk


def chunk(n: int, text: str = "Some note text that is long enough.") -> Chunk:
    return Chunk(
        id=f"note{n}.md#0",
        source=f"note{n}.md",
        doc_type="markdown",
        title=f"Note {n}",
        heading_path=(f"Note {n}",),
        text=text,
        ordinal=0,
    )


def decision(action: str, reason: str = "because", new_query: str | None = None) -> str:
    return json.dumps({"action": action, "reason": reason, "new_query": new_query})


def tokens(text: str, input_tokens: int) -> LLMResponse:
    return LLMResponse(
        text=text, model="fake", input_tokens=input_tokens, output_tokens=10, stop_reason="end_turn"
    )
