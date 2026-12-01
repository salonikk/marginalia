from types import SimpleNamespace

import anthropic
import httpx2 as httpx
import pytest

from marginalia.llm import LLMError, Message
from marginalia.llm.anthropic_client import AnthropicClient

SCHEMA = {"type": "object", "properties": {"answer": {"type": "string"}}, "required": ["answer"]}


class FakeMessages:
    def __init__(self, result):
        self.result = result
        self.params = None

    def create(self, **params):
        self.params = params
        if isinstance(self.result, Exception):
            raise self.result
        return self.result


def client(result) -> tuple[AnthropicClient, FakeMessages]:
    messages = FakeMessages(result)
    return AnthropicClient(
        model="claude-haiku-5-5", client=SimpleNamespace(messages=messages)
    ), messages


def api_response(status: int) -> httpx.Response:
    return httpx.Response(
        status,
        request=httpx.Request("POST", "https://api.anthropic.com/v1/messages"),
        headers={"request-id": "req_123"},
    )


REPLY = SimpleNamespace(
    content=[SimpleNamespace(type="text", text='{"answer": "yes"}')],
    model="claude-haiku-5-5",
    usage=SimpleNamespace(input_tokens=812, output_tokens=37),
    stop_reason="end_turn",
)


def test_reply_text_tokens_and_stop_reason_are_returned():
    llm, _ = client(REPLY)

    response = llm.complete("system", [Message(role="user", content="hi")])

    assert (response.text, response.input_tokens, response.output_tokens) == (
        '{"answer": "yes"}',
        812,
        37,
    )
    assert (response.model, response.stop_reason) == ("claude-haiku-5-5", "end_turn")


def test_request_sends_model_system_messages_and_low_effort():
    llm, messages = client(REPLY)

    llm.complete("rules", [Message(role="user", content="hi")], max_tokens=500)

    assert messages.params["model"] == "claude-haiku-5-5"
    assert messages.params["system"] == "rules"
    assert messages.params["messages"] == [{"role": "user", "content": "hi"}]
    assert messages.params["max_tokens"] == 500
    assert messages.params["output_config"] == {"effort": "low"}


def test_schema_turns_on_constrained_decoding():
    llm, messages = client(REPLY)

    llm.complete("rules", [Message(role="user", content="hi")], schema=SCHEMA)

    output_format = messages.params["output_config"]["format"]
    assert output_format["type"] == "json_schema"
    assert output_format["schema"]["properties"] == SCHEMA["properties"]


def test_answer_schema_is_sent_in_the_form_the_api_accepts():
    from marginalia.answer.schema import Answer

    llm, messages = client(REPLY)

    llm.complete("rules", [Message(role="user", content="hi")], schema=Answer.model_json_schema())

    schema = messages.params["output_config"]["format"]["schema"]
    # The API rejects minLength, so the SDK moves it into the description.
    assert "minLength" not in schema["$defs"]["Citation"]["properties"]["quote"]


def test_tools_are_sent_and_tool_calls_are_returned():
    tool_reply = SimpleNamespace(
        content=[
            anthropic.types.TextBlock(type="text", text="Searching."),
            anthropic.types.ToolUseBlock(
                type="tool_use", id="toolu_1", name="search", input={"query": "leash"}
            ),
        ],
        model="claude-haiku-5-5",
        usage=SimpleNamespace(input_tokens=500, output_tokens=20),
        stop_reason="tool_use",
    )
    llm, messages = client(tool_reply)
    tools = [{"name": "search", "input_schema": {"type": "object"}}]

    response = llm.complete("rules", [Message(role="user", content="hi")], tools=tools)

    assert messages.params["tools"] == tools
    assert response.stop_reason == "tool_use"
    assert [(c.id, c.name, c.input) for c in response.tool_calls] == [
        ("toolu_1", "search", {"query": "leash"})
    ]
    # The blocks go back as the API sent them, so thinking blocks would survive too.
    assert response.as_assistant_message().content == [
        {"type": "text", "text": "Searching."},
        {"type": "tool_use", "id": "toolu_1", "name": "search", "input": {"query": "leash"}},
    ]


def test_no_tools_key_without_tools():
    llm, messages = client(REPLY)
    llm.complete("rules", [Message(role="user", content="hi")])
    assert "tools" not in messages.params


def test_missing_api_key_says_how_to_set_it(monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    with pytest.raises(LLMError, match="ANTHROPIC_API_KEY is not set"):
        AnthropicClient()


def test_rejected_api_key_says_to_check_it():
    error = anthropic.AuthenticationError(
        "invalid x-api-key", response=api_response(401), body=None
    )
    llm, _ = client(error)
    with pytest.raises(LLMError, match="rejected ANTHROPIC_API_KEY"):
        llm.complete("rules", [Message(role="user", content="hi")])


def test_api_error_after_retries_reports_status_and_request_id():
    body = {"type": "error", "error": {"type": "overloaded_error", "message": "Overloaded"}}
    error = anthropic.InternalServerError("overloaded", response=api_response(529), body=body)
    llm, _ = client(error)
    with pytest.raises(LLMError, match=r"529: Overloaded \(request id req_123\)"):
        llm.complete("rules", [Message(role="user", content="hi")])


def test_error_body_without_a_message_still_reports_the_status():
    error = anthropic.BadRequestError("bad", response=api_response(400), body={"error": "bad"})
    llm, _ = client(error)
    with pytest.raises(LLMError, match="returned 400"):
        llm.complete("rules", [Message(role="user", content="hi")])


def test_connection_error_says_the_api_is_unreachable():
    error = anthropic.APIConnectionError(request=httpx.Request("POST", "https://api.anthropic.com"))
    llm, _ = client(error)
    with pytest.raises(LLMError, match="Could not reach"):
        llm.complete("rules", [Message(role="user", content="hi")])
