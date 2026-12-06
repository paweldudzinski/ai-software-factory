import asyncio

import pytest
from pydantic import ValidationError

from software_factory.application.agent.runtime import AgentRuntime
from software_factory.application.agent.tool_registry import ToolRegistry
from software_factory.application.ports.llm_provider import LLMProviderError
from software_factory.domain.llm.blocks import TextBlock
from software_factory.domain.llm.message import LLMMessage, MessageRole
from software_factory.domain.llm.request import LLMRequest
from software_factory.domain.llm.response import LLMResponse
from software_factory.domain.llm.tool_definition import ToolDefinition
from tests.test_ask_llm import RESPONSE, FakeProvider
from tests.test_tool_registry import FakeTool

REQUEST = LLMRequest(
    model="claude-sonnet-5-5",
    system_prompt="You are a software engineer.",
    messages=[
        LLMMessage(role=MessageRole.USER, content=[TextBlock(text="Hi")]),
        LLMMessage(role=MessageRole.ASSISTANT, content=[TextBlock(text="Hello!")]),
        LLMMessage(role=MessageRole.USER, content=[TextBlock(text="Run the tests.")]),
    ],
    max_tokens=1024,
)


@pytest.fixture
def provider() -> FakeProvider:
    return FakeProvider(RESPONSE)


@pytest.fixture
def registry() -> ToolRegistry:
    return ToolRegistry()


def run(
    provider: FakeProvider,
    registry: ToolRegistry,
    request: LLMRequest = REQUEST,
) -> LLMResponse:
    runtime = AgentRuntime(provider, registry, max_iterations=10)
    return asyncio.run(runtime.execute(request))


def sent_request(provider: FakeProvider) -> LLMRequest:
    [request] = provider.requests
    return request


# --- request sent to the provider -------------------------------------------


def test_sends_registered_tools_as_definitions(
    provider: FakeProvider, registry: ToolRegistry
) -> None:
    search = FakeTool("search", description="Searches the docs.")
    search.input_schema = {
        "type": "object",
        "properties": {"query": {"type": "string"}},
        "required": ["query"],
    }
    registry.register(search)
    registry.register(FakeTool("run_tests", description="Runs the test suite."))

    run(provider, registry)

    assert sent_request(provider).tools == [
        ToolDefinition(
            name="search",
            description="Searches the docs.",
            input_schema=search.input_schema,
        ),
        ToolDefinition(
            name="run_tests",
            description="Runs the test suite.",
            input_schema={"type": "object", "properties": {}},
        ),
    ]


def test_sends_no_tools_when_registry_is_empty(
    provider: FakeProvider, registry: ToolRegistry
) -> None:
    run(provider, registry)

    assert sent_request(provider).tools == []


def test_keeps_the_rest_of_the_request(
    provider: FakeProvider, registry: ToolRegistry
) -> None:
    registry.register(FakeTool("search"))

    run(provider, registry)

    sent = sent_request(provider)
    assert sent.model == REQUEST.model
    assert sent.system_prompt == REQUEST.system_prompt
    assert sent.messages == REQUEST.messages
    assert sent.max_tokens == REQUEST.max_tokens


def test_does_not_change_the_callers_request(
    provider: FakeProvider, registry: ToolRegistry
) -> None:
    registry.register(FakeTool("search"))

    run(provider, registry)

    assert REQUEST.tools == []


# --- conversation history ----------------------------------------------------


def test_sends_history_with_the_original_messages(
    provider: FakeProvider, registry: ToolRegistry
) -> None:
    run(provider, registry)

    assert sent_request(provider).messages == REQUEST.messages


def test_changing_the_history_does_not_change_the_original_request(
    provider: FakeProvider, registry: ToolRegistry
) -> None:
    # A fresh copy, so a failing test cannot corrupt the shared REQUEST.
    request = REQUEST.model_copy(deep=True)
    original_messages = list(request.messages)

    run(provider, registry, request)
    history = sent_request(provider).messages
    history.append(
        LLMMessage(role=MessageRole.ASSISTANT, content=[TextBlock(text="Done.")])
    )

    assert history is not request.messages
    assert request.messages == original_messages


@pytest.mark.xfail(
    reason=(
        "LLMRequest copies the messages list on validation, so the provider never "
        "sees the runtime's local history. Rewrite this as a two-call tool loop "
        "test once the loop exists."
    ),
    strict=True,
)
def test_appends_assistant_response_to_history(
    provider: FakeProvider, registry: ToolRegistry
) -> None:
    # A fresh copy, so a failing test cannot corrupt the shared REQUEST.
    request = REQUEST.model_copy(deep=True)
    original_messages = list(request.messages)

    run(provider, registry, request)

    history = sent_request(provider).messages
    assert len(history) == len(original_messages) + 1
    assert history[-1].role is MessageRole.ASSISTANT
    assert history[-1].content == RESPONSE.content
    assert request.messages == original_messages


# --- response ----------------------------------------------------------------


def test_returns_final_response_when_no_tool_is_requested(
    provider: FakeProvider, registry: ToolRegistry
) -> None:
    response = run(provider, registry)

    assert response is RESPONSE
    assert len(provider.requests) == 1


# --- errors ------------------------------------------------------------------


def test_propagates_provider_error(registry: ToolRegistry) -> None:
    provider = FakeProvider(error=LLMProviderError("Overloaded", request_id="req_1"))

    with pytest.raises(LLMProviderError, match="Overloaded"):
        run(provider, registry)


def test_rejects_invalid_tool_before_calling_provider(
    provider: FakeProvider, registry: ToolRegistry
) -> None:
    registry.register(FakeTool("search tool"))  # spaces are not allowed in names

    with pytest.raises(ValidationError, match="name"):
        run(provider, registry)

    assert provider.requests == []
