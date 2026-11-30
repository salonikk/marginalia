from typing import Literal, Protocol

from pydantic import BaseModel


class LLMError(Exception):
    """The model could not be called, with a message that says what to do."""


class Message(BaseModel):
    role: Literal["user", "assistant"]
    content: str


class LLMResponse(BaseModel):
    text: str
    model: str
    input_tokens: int
    output_tokens: int
    stop_reason: str


class LLMClient(Protocol):
    def complete(
        self,
        system: str,
        messages: list[Message],
        schema: dict | None = None,
        max_tokens: int = 2000,
    ) -> LLMResponse:
        """One model reply. With a JSON schema, the reply is constrained to match it."""
        ...
