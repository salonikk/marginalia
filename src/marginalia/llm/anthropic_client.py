import os

import anthropic

from marginalia import config
from marginalia.llm import LLMError, LLMResponse, Message, ToolCall


class AnthropicClient:
    def __init__(self, model: str = config.LLM_MODEL, client: anthropic.Anthropic | None = None):
        if client is None and not os.environ.get("ANTHROPIC_API_KEY"):
            raise LLMError("ANTHROPIC_API_KEY is not set. Export your Anthropic API key first.")
        self.model = model
        # The SDK retries rate limits, server errors and dropped connections twice with backoff.
        self.client = client or anthropic.Anthropic(max_retries=2)

    def complete(
        self,
        system: str,
        messages: list[Message],
        schema: dict | None = None,
        max_tokens: int = 2000,
        tools: list[dict] | None = None,
    ) -> LLMResponse:
        output_config: dict = {"effort": "low"}
        if schema is not None:
            # Constrained decoding: the API only generates JSON that matches the schema.
            output_config["format"] = {
                "type": "json_schema",
                "schema": anthropic.transform_schema(schema),
            }
        params: dict = {
            "model": self.model,
            "max_tokens": max_tokens,
            "system": system,
            "messages": [m.model_dump() for m in messages],
            "output_config": output_config,
        }
        if tools:
            params["tools"] = tools
        try:
            response = self.client.messages.create(**params)
        except anthropic.AuthenticationError as e:
            raise LLMError("The Anthropic API rejected ANTHROPIC_API_KEY. Check the key.") from e
        except anthropic.APIStatusError as e:
            error = e.body.get("error") if isinstance(e.body, dict) else None
            detail = error.get("message") if isinstance(error, dict) else None
            raise LLMError(
                f"The Anthropic API returned {e.status_code}: {detail or e.message}"
                f" (request id {e.request_id})."
            ) from e
        except anthropic.APIConnectionError as e:
            raise LLMError("Could not reach the Anthropic API. Check your connection.") from e
        return LLMResponse(
            text="".join(block.text for block in response.content if block.type == "text"),
            model=response.model,
            input_tokens=response.usage.input_tokens,
            output_tokens=response.usage.output_tokens,
            stop_reason=response.stop_reason,
            tool_calls=[
                ToolCall(id=block.id, name=block.name, input=block.input)
                for block in response.content
                if block.type == "tool_use"
            ],
            raw_content=[block.model_dump(exclude_none=True) for block in response.content]
            if tools
            else [],
        )
