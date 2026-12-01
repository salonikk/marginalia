from typing import Literal, Protocol

from pydantic import BaseModel


class LLMError(Exception):
    """The model could not be called, with a message that says what to do."""


class Message(BaseModel):
    role: Literal["user", "assistant"]
    content: str | list[dict]  # a list holds content blocks such as tool_use and tool_result


class ToolCall(BaseModel):
    id: str
    name: str
    input: dict


class LLMResponse(BaseModel):
    text: str
    model: str
    input_tokens: int
    output_tokens: int
    stop_reason: str
    tool_calls: list[ToolCall] = []
    # The reply's content blocks as the API sent them, including any thinking blocks, which
    # must go back unchanged with their tool calls.
    raw_content: list[dict] = []

    def as_assistant_message(self) -> Message | None:
        """The reply as an assistant turn to send back, or None if it has no content."""
        blocks = self.raw_content
        if not blocks:
            blocks = [{"type": "text", "text": self.text}] if self.text else []
            blocks += [
                {"type": "tool_use", "id": c.id, "name": c.name, "input": c.input}
                for c in self.tool_calls
            ]
        # The API rejects an empty assistant turn.
        return Message(role="assistant", content=blocks) if blocks else None


class LLMClient(Protocol):
    def complete(
        self,
        system: str,
        messages: list[Message],
        schema: dict | None = None,
        max_tokens: int = 2000,
        tools: list[dict] | None = None,
    ) -> LLMResponse:
        """One model reply. With a JSON schema, the reply is constrained to match it.
        With tools, the reply may ask to call them."""
        ...
