import asyncio
from typing import Any, cast

import pytest
from pydantic import ValidationError

from software_factory.application.agent.runtime import (
    AgentRuntime,
    ContextWindowExceededError,
    InvalidLLMResponseError,
    MaxIterationsExceededError,
    UnsupportedStopReasonError,
)
from software_factory.application.agent.tool import ToolExecutionError
from software_factory.application.agent.tool_registry import ToolRegistry
from software_factory.application.ports.llm_provider import LLMProviderError
from software_factory.domain.llm.blocks import (
    ContentBlock,
    MessageBlock,
    TextBlock,
    ToolResultBlock,
    ToolUseBlock,
)
from software_factory.domain.llm.message import LLMMessage, MessageRole
from software_factory.domain.llm.request import LLMRequest
from software_factory.domain.llm.response import LLMResponse, LLMUsage, StopReason
from software_factory.domain.llm.tool_definition import ToolDefinition
from software_factory.domain.types import JSONValue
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


# --- helpers for the tool loop -----------------------------------------------


class ScriptedProvider:
    """Returns the given responses in order and records every request."""

    def __init__(self, *responses: LLMResponse) -> None:
        self._responses = list(responses)
        self.requests: list[LLMRequest] = []

    async def generate(self, request: LLMRequest) -> LLMResponse:
        self.requests.append(request)
        return self._responses.pop(0)


class RecordingTool:
    """Tool that records its calls and returns `result` or raises `error`."""

    def __init__(
        self,
        name: str,
        result: str = "ok",
        error: Exception | None = None,
        input_schema: dict[str, JSONValue] | None = None,
        call_log: list[str] | None = None,
    ) -> None:
        self.name = name
        self.description = f"The {name} tool."
        self.input_schema: dict[str, JSONValue] = input_schema or {
            "type": "object",
            "properties": {},
        }
        self.result = result
        self.error = error
        self.calls: list[dict[str, JSONValue]] = []
        # Shared between tools, so a test can check the order across tools.
        self.call_log = call_log if call_log is not None else []

    async def execute(self, args: dict[str, JSONValue]) -> str:
        self.calls.append(args)
        self.call_log.append(self.name)
        if self.error is not None:
            raise self.error
        return self.result


def make_response(stop_reason: StopReason, *blocks: ContentBlock) -> LLMResponse:
    return LLMResponse(
        content=list(blocks) or [TextBlock(text="Done.")],
        model="claude-sonnet-5-5",
        stop_reason=stop_reason,
        usage=LLMUsage(input_tokens=10, output_tokens=5),
    )


def tool_use(name: str, tool_use_id: str, **args: Any) -> ToolUseBlock:
    return ToolUseBlock(tool_name=name, args=args, tool_use_id=tool_use_id)


FINAL = make_response(StopReason.END_TURN, TextBlock(text="All tests pass."))


def run_loop(
    provider: ScriptedProvider,
    registry: ToolRegistry,
    request: LLMRequest = REQUEST,
    max_iterations: int = 10,
) -> LLMResponse:
    runtime = AgentRuntime(provider, registry, max_iterations=max_iterations)
    return asyncio.run(runtime.execute(request))


# --- construction ------------------------------------------------------------


@pytest.mark.parametrize("max_iterations", [0, -1])
def test_rejects_max_iterations_below_one(max_iterations: int) -> None:
    with pytest.raises(ValueError, match="max_iterations"):
        AgentRuntime(FakeProvider(), ToolRegistry(), max_iterations=max_iterations)


# --- stop reasons ------------------------------------------------------------

FINAL_STOP_REASONS = [
    StopReason.END_TURN,
    StopReason.MAX_TOKENS,
    StopReason.REFUSAL,
    StopReason.STOP_SEQUENCE,
]


@pytest.mark.parametrize("stop_reason", FINAL_STOP_REASONS)
def test_returns_response_on_final_stop_reason(
    registry: ToolRegistry, stop_reason: StopReason
) -> None:
    response = make_response(stop_reason)
    provider = ScriptedProvider(response)

    assert run_loop(provider, registry) is response
    assert len(provider.requests) == 1


@pytest.mark.parametrize("stop_reason", FINAL_STOP_REASONS)
def test_rejects_tool_use_block_with_final_stop_reason(
    registry: ToolRegistry, stop_reason: StopReason
) -> None:
    tool = RecordingTool("run_tests")
    registry.register(tool)
    # A final stop reason says the turn is over, yet the model asks for a tool:
    # the response contradicts itself, so neither half can be trusted.
    response = make_response(
        stop_reason,
        TextBlock(text="Running the tests."),
        tool_use("run_tests", "toolu_1"),
    )
    provider = ScriptedProvider(response, FINAL)

    with pytest.raises(InvalidLLMResponseError, match=stop_reason.value):
        run_loop(provider, registry)

    # Rejected as a whole: the tool never runs and nothing more is sent.
    assert tool.calls == []
    assert len(provider.requests) == 1


def test_returns_empty_refusal_response(registry: ToolRegistry) -> None:
    response = FINAL.model_copy(
        update={"content": [], "stop_reason": StopReason.REFUSAL}
    )

    assert run_loop(ScriptedProvider(response), registry) is response


def test_raises_on_pause_turn(registry: ToolRegistry) -> None:
    provider = ScriptedProvider(make_response(StopReason.PAUSE_TURN))

    with pytest.raises(UnsupportedStopReasonError, match="PAUSE_TURN"):
        run_loop(provider, registry)


def test_raises_when_context_window_is_exceeded(registry: ToolRegistry) -> None:
    provider = ScriptedProvider(make_response(StopReason.MODEL_CONTEXT_WINDOW_EXCEEDED))

    with pytest.raises(ContextWindowExceededError, match="context window"):
        run_loop(provider, registry)


@pytest.mark.parametrize(
    "content",
    [
        pytest.param([], id="empty"),
        pytest.param([TextBlock(text="I will run the tests.")], id="text-only"),
    ],
)
def test_rejects_tool_use_stop_reason_without_tool_use_block(
    registry: ToolRegistry, content: list[ContentBlock]
) -> None:
    tool = RecordingTool("run_tests")
    registry.register(tool)
    response = make_response(StopReason.TOOL_USE).model_copy(
        update={"content": content}
    )
    provider = ScriptedProvider(response, FINAL)

    with pytest.raises(InvalidLLMResponseError, match=StopReason.TOOL_USE.value):
        run_loop(provider, registry)

    # Rejected as a whole: no tool runs and nothing more is sent.
    assert tool.calls == []
    assert len(provider.requests) == 1


# A stop reason the runtime does not know (e.g. a value added to the API later)
# must stop the loop instead of being ignored or treated as a known one.
@pytest.mark.parametrize(
    "content",
    [
        pytest.param([TextBlock(text="Partial answer.")], id="text-only"),
        pytest.param(
            [TextBlock(text="Running."), tool_use("run_tests", "toolu_1")],
            id="with-tool-use",
        ),
    ],
)
def test_rejects_unsupported_stop_reason(
    registry: ToolRegistry, content: list[ContentBlock]
) -> None:
    tool = RecordingTool("run_tests")
    registry.register(tool)
    # StopReason validation would reject this value, so bypass it with
    # model_copy, like a provider that does not map stop reasons strictly.
    response = make_response(StopReason.END_TURN).model_copy(
        update={"content": content, "stop_reason": "future_reason"}
    )
    provider = ScriptedProvider(response, FINAL)

    with pytest.raises(InvalidLLMResponseError, match="future_reason"):
        run_loop(provider, registry)

    # Rejected as a whole: no tool runs and the provider is not asked again.
    assert tool.calls == []
    assert len(provider.requests) == 1


# Expected contract: a provider that returns None breaks the LLMProvider port.
# That is a bug in the adapter, not a bad model response, so the runtime should
# say so with a TypeError (like a tool returning a non-str result). Today it
# fails later with an accidental AttributeError on `response.stop_reason`.
@pytest.mark.xfail(
    raises=AttributeError,
    strict=True,
    reason="runtime does not check the provider result yet",
)
def test_rejects_none_from_provider(registry: ToolRegistry) -> None:
    tool = RecordingTool("run_tests")
    registry.register(tool)
    # The port promises LLMResponse, so mypy would not allow None without cast.
    provider = ScriptedProvider(cast(LLMResponse, None), FINAL)

    with pytest.raises(TypeError) as exc_info:
        run_loop(provider, registry)

    message = str(exc_info.value)
    assert "LLMResponse" in message
    assert "None" in message
    # Nothing runs after the broken result and the provider is not asked again.
    assert tool.calls == []
    assert len(provider.requests) == 1


# --- tool loop ---------------------------------------------------------------


def test_executes_requested_tool_and_returns_final_response(
    registry: ToolRegistry,
) -> None:
    pytest_tool = RecordingTool("run_tests", result="5 passed")
    registry.register(pytest_tool)
    provider = ScriptedProvider(
        make_response(
            StopReason.TOOL_USE, tool_use("run_tests", "toolu_1", path="tests")
        ),
        FINAL,
    )

    response = run_loop(provider, registry)

    assert response is FINAL
    assert pytest_tool.calls == [{"path": "tests"}]
    assert len(provider.requests) == 2


def test_sends_assistant_reply_and_tool_result_in_next_request(
    registry: ToolRegistry,
) -> None:
    registry.register(RecordingTool("run_tests", result="5 passed"))
    first = make_response(
        StopReason.TOOL_USE,
        TextBlock(text="Running the tests."),
        tool_use("run_tests", "toolu_1"),
    )
    provider = ScriptedProvider(first, FINAL)

    run_loop(provider, registry)

    first_request, second_request = provider.requests
    assert first_request.messages == REQUEST.messages
    assert second_request.messages == [
        *REQUEST.messages,
        LLMMessage(role=MessageRole.ASSISTANT, content=list(first.content)),
        LLMMessage(
            role=MessageRole.USER,
            content=[ToolResultBlock(tool_use_id="toolu_1", content="5 passed")],
        ),
    ]


def test_loop_does_not_change_the_original_request(registry: ToolRegistry) -> None:
    registry.register(RecordingTool("run_tests"))
    request = REQUEST.model_copy(deep=True)
    original_messages = list(request.messages)
    provider = ScriptedProvider(
        make_response(StopReason.TOOL_USE, tool_use("run_tests", "toolu_1")),
        FINAL,
    )

    run_loop(provider, registry, request)

    assert request.messages == original_messages


def test_sends_tool_definitions_in_every_request(registry: ToolRegistry) -> None:
    registry.register(RecordingTool("run_tests"))
    provider = ScriptedProvider(
        make_response(StopReason.TOOL_USE, tool_use("run_tests", "toolu_1")),
        FINAL,
    )

    run_loop(provider, registry)

    first_request, second_request = provider.requests
    assert [tool.name for tool in first_request.tools] == ["run_tests"]
    assert second_request.tools == first_request.tools


def test_executes_all_tools_from_one_response_in_order(
    registry: ToolRegistry,
) -> None:
    search = RecordingTool("search", result="3 results")
    read_file = RecordingTool("read_file", result="file contents")
    registry.register(search)
    registry.register(read_file)
    provider = ScriptedProvider(
        make_response(
            StopReason.TOOL_USE,
            tool_use("read_file", "toolu_1", path="a.py"),
            tool_use("search", "toolu_2", query="runtime"),
        ),
        FINAL,
    )

    run_loop(provider, registry)

    assert read_file.calls == [{"path": "a.py"}]
    assert search.calls == [{"query": "runtime"}]
    tool_results = provider.requests[1].messages[-1]
    assert tool_results.role is MessageRole.USER
    assert tool_results.content == [
        ToolResultBlock(tool_use_id="toolu_1", content="file contents"),
        ToolResultBlock(tool_use_id="toolu_2", content="3 results"),
    ]


def test_runs_several_tool_rounds(registry: ToolRegistry) -> None:
    tool = RecordingTool("run_tests")
    registry.register(tool)
    provider = ScriptedProvider(
        make_response(StopReason.TOOL_USE, tool_use("run_tests", "toolu_1")),
        make_response(StopReason.TOOL_USE, tool_use("run_tests", "toolu_2")),
        FINAL,
    )

    assert run_loop(provider, registry) is FINAL
    assert len(tool.calls) == 2
    assert len(provider.requests) == 3
    assert len(provider.requests[2].messages) == len(REQUEST.messages) + 4


# --- tool errors -------------------------------------------------------------


def last_tool_result(provider: ScriptedProvider) -> MessageBlock:
    return provider.requests[-1].messages[-1].content[0]


def test_reports_unknown_tool_to_the_model(registry: ToolRegistry) -> None:
    provider = ScriptedProvider(
        make_response(StopReason.TOOL_USE, tool_use("missing", "toolu_1")),
        FINAL,
    )

    assert run_loop(provider, registry) is FINAL
    assert last_tool_result(provider) == ToolResultBlock(
        tool_use_id="toolu_1",
        content="Tool missing is not registered.",
        is_error=True,
    )


def test_reports_tool_execution_error_to_the_model(registry: ToolRegistry) -> None:
    tool = RecordingTool(
        "get_python_version",
        error=ToolExecutionError("Could not determine Python version."),
    )
    registry.register(tool)
    provider = ScriptedProvider(
        make_response(StopReason.TOOL_USE, tool_use("get_python_version", "toolu_1")),
        FINAL,
    )

    assert run_loop(provider, registry) is FINAL
    assert len(tool.calls) == 1
    assert last_tool_result(provider) == ToolResultBlock(
        tool_use_id="toolu_1",
        content="Could not determine Python version.",
        is_error=True,
    )


def test_propagates_tool_value_error(registry: ToolRegistry) -> None:
    # Only ToolExecutionError is reported to the model; a ValueError signals a
    # bug, so it must not be swallowed as an ordinary tool failure.
    registry.register(
        RecordingTool(
            "run_tests", error=ValueError("This tool does not accept arguments.")
        )
    )
    provider = ScriptedProvider(
        make_response(StopReason.TOOL_USE, tool_use("run_tests", "toolu_1", x=1)),
        FINAL,
    )

    with pytest.raises(ValueError, match="does not accept arguments"):
        run_loop(provider, registry)

    assert len(provider.requests) == 1


def test_propagates_unexpected_tool_error(registry: ToolRegistry) -> None:
    registry.register(RecordingTool("run_tests", error=RuntimeError("disk full")))
    provider = ScriptedProvider(
        make_response(StopReason.TOOL_USE, tool_use("run_tests", "toolu_1")),
        FINAL,
    )

    with pytest.raises(RuntimeError, match="disk full"):
        run_loop(provider, registry)

    assert len(provider.requests) == 1


@pytest.mark.parametrize(
    ("result", "type_name"),
    [
        pytest.param(42, "int", id="int"),
        pytest.param(None, "NoneType", id="none"),
        pytest.param(b"3.13.2", "bytes", id="bytes"),
        pytest.param(["3 passed"], "list", id="list"),
        pytest.param({"passed": 3}, "dict", id="dict"),
    ],
)
def test_raises_on_non_string_tool_result(
    registry: ToolRegistry, result: object, type_name: str
) -> None:
    # The Tool protocol promises str, but a tool can still break it at runtime.
    # That is a bug in the tool, so it must stop the runtime, not reach the model.
    registry.register(RecordingTool("run_tests", result=cast(str, result)))
    provider = ScriptedProvider(
        make_response(StopReason.TOOL_USE, tool_use("run_tests", "toolu_1")),
        FINAL,
    )

    with pytest.raises(
        TypeError, match=f"^Tool run_tests returned {type_name}, expected str.$"
    ):
        run_loop(provider, registry)

    assert len(provider.requests) == 1


@pytest.mark.parametrize("result", ["", "3 passed"], ids=["empty", "text"])
def test_accepts_any_string_tool_result(registry: ToolRegistry, result: str) -> None:
    registry.register(RecordingTool("run_tests", result=result))
    provider = ScriptedProvider(
        make_response(StopReason.TOOL_USE, tool_use("run_tests", "toolu_1")),
        FINAL,
    )

    assert run_loop(provider, registry) is FINAL
    assert last_tool_result(provider) == ToolResultBlock(
        tool_use_id="toolu_1", content=result
    )


# --- errors in a sequence of tools ------------------------------------------


def three_tool_calls() -> LLMResponse:
    return make_response(
        StopReason.TOOL_USE,
        tool_use("tool_A", "toolu_A"),
        tool_use("tool_B", "toolu_B"),
        tool_use("tool_C", "toolu_C"),
    )


def register_tools(
    registry: ToolRegistry,
    call_log: list[str],
    a_error: Exception | None = None,
    b_error: Exception | None = None,
) -> None:
    registry.register(
        RecordingTool("tool_A", result="A ok", error=a_error, call_log=call_log)
    )
    registry.register(
        RecordingTool("tool_B", result="B ok", error=b_error, call_log=call_log)
    )
    registry.register(RecordingTool("tool_C", result="C ok", call_log=call_log))


def test_expected_tool_error_does_not_stop_the_sequence(
    registry: ToolRegistry,
) -> None:
    call_log: list[str] = []
    register_tools(
        registry, call_log, b_error=ToolExecutionError("tool_B could not run.")
    )
    provider = ScriptedProvider(three_tool_calls(), FINAL)

    assert run_loop(provider, registry) is FINAL

    assert call_log == ["tool_A", "tool_B", "tool_C"]
    assert len(provider.requests) == 2
    tool_results = provider.requests[1].messages[-1]
    assert tool_results == LLMMessage(
        role=MessageRole.USER,
        content=[
            ToolResultBlock(tool_use_id="toolu_A", content="A ok"),
            ToolResultBlock(
                tool_use_id="toolu_B",
                content="tool_B could not run.",
                is_error=True,
            ),
            ToolResultBlock(tool_use_id="toolu_C", content="C ok"),
        ],
    )


def test_unexpected_tool_error_stops_the_sequence(registry: ToolRegistry) -> None:
    call_log: list[str] = []
    register_tools(registry, call_log, b_error=RuntimeError("tool_B crashed"))
    provider = ScriptedProvider(three_tool_calls(), FINAL)

    with pytest.raises(RuntimeError, match="tool_B crashed"):
        run_loop(provider, registry)

    assert call_log == ["tool_A", "tool_B"]
    # Only the first request: the result of tool_A never reaches the model.
    assert len(provider.requests) == 1
    assert provider.requests[0].messages == REQUEST.messages


def test_unexpected_error_after_expected_error_stops_the_sequence(
    registry: ToolRegistry,
) -> None:
    call_log: list[str] = []
    register_tools(
        registry,
        call_log,
        a_error=ToolExecutionError("tool_A could not run."),
        b_error=RuntimeError("tool_B crashed"),
    )
    provider = ScriptedProvider(three_tool_calls(), FINAL)

    with pytest.raises(RuntimeError, match="tool_B crashed"):
        run_loop(provider, registry)

    assert call_log == ["tool_A", "tool_B"]
    # The error result of tool_A is not sent as a partial message either.
    assert len(provider.requests) == 1
    assert provider.requests[0].messages == REQUEST.messages


# --- cancellation ------------------------------------------------------------


class BlockingTool:
    """Tool that blocks until cancelled and records what happened to it."""

    def __init__(self, name: str, call_log: list[str]) -> None:
        self.name = name
        self.description = f"The {name} tool."
        self.input_schema: dict[str, JSONValue] = {"type": "object", "properties": {}}
        self.call_log = call_log
        self.started = asyncio.Event()
        self.cancelled = False
        self.cleaned_up = False

    async def execute(self, args: dict[str, JSONValue]) -> str:
        self.call_log.append(self.name)
        self.started.set()
        try:
            await asyncio.Event().wait()  # never set: only cancellation ends it
        except asyncio.CancelledError:
            self.cancelled = True
            raise
        finally:
            self.cleaned_up = True
        return "never returned"


class BlockingProvider:
    """
    Provider that answers from a script, but blocks on call number `block_on`
    until cancelled, like a slow API call. Records what happened to it.
    """

    def __init__(self, *responses: LLMResponse, block_on: int) -> None:
        self._responses = list(responses)
        self.block_on = block_on
        self.requests: list[LLMRequest] = []
        self.started = asyncio.Event()
        self.cancelled = False

    async def generate(self, request: LLMRequest) -> LLMResponse:
        self.requests.append(request)
        if len(self.requests) == self.block_on:
            self.started.set()
            try:
                await asyncio.Event().wait()  # never set: only cancellation ends it
            except asyncio.CancelledError:
                self.cancelled = True
                raise
        return self._responses.pop(0)


def cancel_during(
    runtime: AgentRuntime, started: asyncio.Event
) -> "asyncio.Task[LLMResponse]":
    """Start the runtime, cancel it once `started` is set, return the task."""

    async def scenario() -> "asyncio.Task[LLMResponse]":
        task = asyncio.create_task(runtime.execute(REQUEST))
        await started.wait()
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        return task

    return asyncio.run(scenario())


def test_cancellation_during_second_tool_stops_the_sequence(
    registry: ToolRegistry,
) -> None:
    call_log: list[str] = []
    registry.register(RecordingTool("tool_A", result="A ok", call_log=call_log))
    tool_b = BlockingTool("tool_B", call_log)
    registry.register(tool_b)
    registry.register(RecordingTool("tool_C", result="C ok", call_log=call_log))
    provider = ScriptedProvider(three_tool_calls(), FINAL)
    original_messages = list(REQUEST.messages)

    task = cancel_during(
        AgentRuntime(provider, registry, max_iterations=10), tool_b.started
    )

    # CancelledError propagates: the task ends as cancelled, not with an error.
    assert task.cancelled()
    # The sequence stops at tool_B: tool_C never starts.
    assert call_log == ["tool_A", "tool_B"]
    # No partial results: the provider got only the first request.
    assert len(provider.requests) == 1
    assert provider.requests[0].messages == original_messages
    # The caller's request is untouched.
    assert REQUEST.messages == original_messages


def test_cancellation_reaches_the_running_tool(registry: ToolRegistry) -> None:
    # The tool sees CancelledError, so it can clean up (close files, kill
    # processes) before the cancellation goes on to the caller.
    call_log: list[str] = []
    registry.register(RecordingTool("tool_A", result="A ok", call_log=call_log))
    tool_b = BlockingTool("tool_B", call_log)
    registry.register(tool_b)
    registry.register(RecordingTool("tool_C", result="C ok", call_log=call_log))
    provider = ScriptedProvider(three_tool_calls(), FINAL)

    cancel_during(AgentRuntime(provider, registry, max_iterations=10), tool_b.started)

    assert tool_b.cancelled
    assert tool_b.cleaned_up


def test_cancellation_during_first_provider_call(registry: ToolRegistry) -> None:
    tool = RecordingTool("run_tests")
    registry.register(tool)
    provider = BlockingProvider(
        make_response(StopReason.TOOL_USE, tool_use("run_tests", "toolu_1")),
        block_on=1,
    )

    task = cancel_during(
        AgentRuntime(provider, registry, max_iterations=10), provider.started
    )

    # CancelledError propagates and the pending API call sees it.
    assert task.cancelled()
    assert provider.cancelled
    # Nothing happens after the cancelled call: no tools, no more requests.
    assert tool.calls == []
    assert len(provider.requests) == 1


def test_cancellation_during_provider_call_after_tool_round(
    registry: ToolRegistry,
) -> None:
    tool = RecordingTool("run_tests", result="3 passed")
    registry.register(tool)
    provider = BlockingProvider(
        make_response(StopReason.TOOL_USE, tool_use("run_tests", "toolu_1")),
        make_response(StopReason.TOOL_USE, tool_use("run_tests", "toolu_2")),
        block_on=2,
    )

    task = cancel_during(
        AgentRuntime(provider, registry, max_iterations=10), provider.started
    )

    assert task.cancelled()
    assert provider.cancelled
    # The first round completed: the tool ran once and its result was already
    # sent in the request that got cancelled.
    assert tool.calls == [{}]
    assert len(provider.requests) == 2
    assert provider.requests[1].messages[-1].content == [
        ToolResultBlock(tool_use_id="toolu_1", content="3 passed")
    ]


def test_runtime_can_be_reused_after_cancellation(registry: ToolRegistry) -> None:
    # Call 1 is cancelled; call 2 (a fresh execute) gets FINAL.
    provider = BlockingProvider(FINAL, block_on=1)
    runtime = AgentRuntime(provider, registry, max_iterations=10)

    cancel_during(runtime, provider.started)

    assert asyncio.run(runtime.execute(REQUEST)) is FINAL
    # The second run starts from the caller's messages, with nothing left over.
    assert provider.requests[1].messages == REQUEST.messages


# --- concurrency -------------------------------------------------------------


class LookupTool:
    """Shared tool whose result depends on its arguments, not on shared state."""

    name = "lookup"
    description = "Looks up a conversation."
    input_schema: dict[str, JSONValue] = {
        "type": "object",
        "properties": {"conversation": {"type": "string"}},
        "required": ["conversation"],
    }

    def __init__(self) -> None:
        self.calls: list[dict[str, JSONValue]] = []

    async def execute(self, args: dict[str, JSONValue]) -> str:
        self.calls.append(args)
        await asyncio.sleep(0)  # let the other execution run in between
        return f"lookup result for {args['conversation']}"


class ConversationProvider:
    """
    Answers each conversation based on its own history: the first call asks for
    the lookup tool, the call with the tool result ends the turn.

    Every call waits at a barrier for a call from the other execution, so both
    executions are guaranteed to be in flight at the same time. If the runtime
    ran them one after another, the barrier would time out instead of hanging.
    """

    def __init__(self, parties: int) -> None:
        self.requests: list[LLMRequest] = []
        self._barrier = asyncio.Barrier(parties)

    async def generate(self, request: LLMRequest) -> LLMResponse:
        self.requests.append(request)
        async with asyncio.timeout(1):
            await self._barrier.wait()

        conversation = conversation_of(request)
        last_block = request.messages[-1].content[-1]
        if isinstance(last_block, ToolResultBlock):
            return make_response(
                StopReason.END_TURN, TextBlock(text=f"Done: {last_block.content}")
            )
        return make_response(
            StopReason.TOOL_USE,
            tool_use("lookup", f"toolu_{conversation}", conversation=conversation),
        )


def conversation_of(request: LLMRequest) -> str:
    first_block = request.messages[0].content[0]
    assert isinstance(first_block, TextBlock)
    return first_block.text


def request_for(conversation: str) -> LLMRequest:
    return REQUEST.model_copy(
        update={
            "messages": [
                LLMMessage(
                    role=MessageRole.USER, content=[TextBlock(text=conversation)]
                )
            ]
        }
    )


def test_concurrent_execute_calls_keep_histories_separate(
    registry: ToolRegistry,
) -> None:
    tool = LookupTool()
    registry.register(tool)
    provider = ConversationProvider(parties=2)
    runtime = AgentRuntime(provider, registry, max_iterations=10)
    alpha, beta = request_for("alpha"), request_for("beta")

    async def run_both() -> tuple[LLMResponse, LLMResponse]:
        return await asyncio.gather(runtime.execute(alpha), runtime.execute(beta))

    alpha_response, beta_response = asyncio.run(run_both())

    # Each execution ends with its own response.
    assert alpha_response.content == [TextBlock(text="Done: lookup result for alpha")]
    assert beta_response.content == [TextBlock(text="Done: lookup result for beta")]

    # The shared tool ran once per execution, with that execution's arguments.
    assert sorted(str(call["conversation"]) for call in tool.calls) == [
        "alpha",
        "beta",
    ]

    # The executions really interleaved: both first calls came before any
    # second call.
    assert [len(request.messages) for request in provider.requests] == [1, 1, 3, 3]

    # Each follow-up request carries only its own conversation, in order.
    follow_ups = {
        conversation_of(request): request.messages for request in provider.requests[2:]
    }
    for conversation, original in (("alpha", alpha), ("beta", beta)):
        assert follow_ups[conversation] == [
            *original.messages,
            LLMMessage(
                role=MessageRole.ASSISTANT,
                content=[
                    tool_use(
                        "lookup",
                        f"toolu_{conversation}",
                        conversation=conversation,
                    )
                ],
            ),
            LLMMessage(
                role=MessageRole.USER,
                content=[
                    ToolResultBlock(
                        tool_use_id=f"toolu_{conversation}",
                        content=f"lookup result for {conversation}",
                    )
                ],
            ),
        ]

    # The callers' requests are untouched.
    assert alpha.messages == request_for("alpha").messages
    assert beta.messages == request_for("beta").messages


# --- argument validation -----------------------------------------------------

RUN_TESTS_SCHEMA: dict[str, JSONValue] = {
    "type": "object",
    "properties": {
        "path": {"type": "string"},
        "options": {
            "type": "object",
            "properties": {"verbose": {"type": "boolean"}},
        },
    },
    "required": ["path"],
    "additionalProperties": False,
}


def run_tests_tool() -> RecordingTool:
    return RecordingTool("run_tests", result="3 passed", input_schema=RUN_TESTS_SCHEMA)


def test_executes_tool_with_valid_arguments(registry: ToolRegistry) -> None:
    tool = run_tests_tool()
    registry.register(tool)
    provider = ScriptedProvider(
        make_response(
            StopReason.TOOL_USE,
            tool_use("run_tests", "toolu_1", path="tests", options={"verbose": True}),
        ),
        FINAL,
    )

    assert run_loop(provider, registry) is FINAL
    assert tool.calls == [{"path": "tests", "options": {"verbose": True}}]
    assert last_tool_result(provider) == ToolResultBlock(
        tool_use_id="toolu_1", content="3 passed"
    )


@pytest.mark.parametrize(
    ("args", "error"),
    [
        pytest.param(
            {"path": 1},
            "at $.path: 1 is not of type 'string'",
            id="wrong-type",
        ),
        pytest.param(
            {},
            "at $: 'path' is a required property",
            id="missing-required",
        ),
        pytest.param(
            {"path": "tests", "x": 1},
            "at $: Additional properties are not allowed ('x' was unexpected)",
            id="unexpected-property",
        ),
        pytest.param(
            {"path": "tests", "options": {"verbose": "yes"}},
            "at $.options.verbose: 'yes' is not of type 'boolean'",
            id="nested-wrong-type",
        ),
    ],
)
def test_reports_invalid_arguments_to_the_model_without_executing_the_tool(
    registry: ToolRegistry, args: dict[str, JSONValue], error: str
) -> None:
    tool = run_tests_tool()
    registry.register(tool)
    provider = ScriptedProvider(
        make_response(StopReason.TOOL_USE, tool_use("run_tests", "toolu_1", **args)),
        FINAL,
    )

    assert run_loop(provider, registry) is FINAL
    assert tool.calls == []
    assert last_tool_result(provider) == ToolResultBlock(
        tool_use_id="toolu_1",
        content=f"Invalid arguments for tool run_tests {error}",
        is_error=True,
    )


def test_model_can_retry_with_fixed_arguments(registry: ToolRegistry) -> None:
    tool = run_tests_tool()
    registry.register(tool)
    provider = ScriptedProvider(
        make_response(StopReason.TOOL_USE, tool_use("run_tests", "toolu_1", path=1)),
        make_response(
            StopReason.TOOL_USE, tool_use("run_tests", "toolu_2", path="tests")
        ),
        FINAL,
    )

    assert run_loop(provider, registry) is FINAL
    assert tool.calls == [{"path": "tests"}]
    assert len(provider.requests) == 3
    assert provider.requests[1].messages[-1].content[0] == ToolResultBlock(
        tool_use_id="toolu_1",
        content="Invalid arguments for tool run_tests at $.path: "
        "1 is not of type 'string'",
        is_error=True,
    )
    assert last_tool_result(provider) == ToolResultBlock(
        tool_use_id="toolu_2", content="3 passed"
    )


def test_validates_each_tool_call_separately(registry: ToolRegistry) -> None:
    tool = run_tests_tool()
    registry.register(tool)
    provider = ScriptedProvider(
        make_response(
            StopReason.TOOL_USE,
            tool_use("run_tests", "toolu_1", path=1),
            tool_use("run_tests", "toolu_2", path="tests"),
        ),
        FINAL,
    )

    assert run_loop(provider, registry) is FINAL
    assert tool.calls == [{"path": "tests"}]
    results = provider.requests[-1].messages[-1].content
    assert [
        (r.tool_use_id, r.is_error) for r in results if isinstance(r, ToolResultBlock)
    ] == [
        ("toolu_1", True),
        ("toolu_2", False),
    ]


# --- max iterations ----------------------------------------------------------


def test_stops_after_max_iterations(registry: ToolRegistry) -> None:
    tool = RecordingTool("run_tests")
    registry.register(tool)
    provider = ScriptedProvider(
        *(
            make_response(StopReason.TOOL_USE, tool_use("run_tests", f"toolu_{i}"))
            for i in range(3)
        )
    )

    with pytest.raises(MaxIterationsExceededError, match="3 iterations"):
        run_loop(provider, registry, max_iterations=3)

    assert len(provider.requests) == 3
    assert len(tool.calls) == 2


def test_single_iteration_is_enough_without_tools(registry: ToolRegistry) -> None:
    provider = ScriptedProvider(FINAL)

    assert run_loop(provider, registry, max_iterations=1) is FINAL
