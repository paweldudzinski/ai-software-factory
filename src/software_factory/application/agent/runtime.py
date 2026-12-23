from jsonschema import ValidationError as SchemaValidationError
from jsonschema import validate

from software_factory.application.agent.tool import ToolExecutionError
from software_factory.application.agent.tool_registry import (
    ToolNotFoundError,
    ToolRegistry,
)
from software_factory.application.ports.llm_provider import LLMProvider
from software_factory.domain.llm.blocks import (
    MessageBlock,
    ToolResultBlock,
    ToolUseBlock,
)
from software_factory.domain.llm.message import LLMMessage, MessageRole
from software_factory.domain.llm.request import LLMRequest
from software_factory.domain.llm.response import LLMResponse, StopReason
from software_factory.domain.llm.tool_definition import ToolDefinition


class MaxIterationsExceededError(Exception):
    pass


class UnsupportedStopReasonError(Exception):
    pass


class ContextWindowExceededError(Exception):
    pass


class InvalidLLMResponseError(Exception):
    pass


class AgentRuntime:
    def __init__(
        self,
        provider: LLMProvider,
        tool_registry: ToolRegistry,
        max_iterations: int,
    ) -> None:
        if max_iterations < 1:
            raise ValueError("max_iterations must be at least 1.")

        self._provider = provider
        self._tool_registry = tool_registry
        self._max_iterations = max_iterations

    async def execute(self, request: LLMRequest) -> LLMResponse:
        messages = list(request.messages)
        tool_definitions = self._build_tool_definitions()
        iterations = 0

        while iterations < self._max_iterations:
            iterations += 1

            runtime_request = LLMRequest(
                model=request.model,
                system_prompt=request.system_prompt,
                messages=messages,
                max_tokens=request.max_tokens,
                tools=tool_definitions,
            )

            response = await self._provider.generate(runtime_request)

            if not isinstance(response, LLMResponse):
                # A broken provider is a bug in the adapter, not a bad model reply.
                raise TypeError(
                    f"Provider returned {type(response).__name__}, "
                    f"expected LLMResponse."
                )

            if response.stop_reason in [
                StopReason.END_TURN,
                StopReason.MAX_TOKENS,
                StopReason.REFUSAL,
                StopReason.STOP_SEQUENCE,
            ]:
                # A final stop reason ends the turn, so a tool call would never
                # run. The response contradicts itself, so reject it as a whole.
                if self._extract_tool_use_blocks(response):
                    raise InvalidLLMResponseError(
                        f"LLM returned tool use blocks with final stop reason "
                        f"{response.stop_reason.value}."
                    )
                return response

            if response.stop_reason == StopReason.PAUSE_TURN:
                raise UnsupportedStopReasonError(
                    "Agent Runtime does not support PAUSE_TURN."
                )

            if response.stop_reason == StopReason.MODEL_CONTEXT_WINDOW_EXCEEDED:
                raise ContextWindowExceededError("LLM context window limit exceeded.")

            if response.stop_reason == StopReason.TOOL_USE:
                if iterations >= self._max_iterations:
                    raise MaxIterationsExceededError(
                        f"Agent exceeded {self._max_iterations} iterations."
                    )

                tool_use_blocks = self._extract_tool_use_blocks(response)
                if not tool_use_blocks:
                    raise InvalidLLMResponseError(
                        f"LLM returned {StopReason.TOOL_USE.value} without any tool use blocks."
                    )

                messages.append(
                    LLMMessage(
                        role=MessageRole.ASSISTANT,
                        content=list(response.content),
                    )
                )

                tool_result_blocks: list[MessageBlock] = []
                for tool_use_block in tool_use_blocks:
                    result = await self._execute_tool(tool_use_block)
                    tool_result_blocks.append(result)

                messages.append(
                    LLMMessage(
                        role=MessageRole.USER,
                        content=tool_result_blocks,
                    )
                )

                continue

            # A stop reason none of the branches above handles (e.g. a value
            # added to the API later). Never guess its meaning or loop again:
            # reject the response before any of its tool calls can run.
            raise InvalidLLMResponseError(
                f"LLM returned unsupported stop reason {response.stop_reason!r}."
            )

        raise MaxIterationsExceededError(
            f"Agent exceeded {self._max_iterations} iterations."
        )

    def _build_tool_definitions(self) -> list[ToolDefinition]:
        tool_definitions: list[ToolDefinition] = []
        for tool in self._tool_registry.list_tools():
            tool_definition = ToolDefinition(
                name=tool.name,
                description=tool.description,
                input_schema=tool.input_schema,
            )
            tool_definitions.append(tool_definition)
        return tool_definitions

    def _extract_tool_use_blocks(
        self,
        response: LLMResponse,
    ) -> list[ToolUseBlock]:
        return [block for block in response.content if isinstance(block, ToolUseBlock)]

    async def _execute_tool(self, tool_use_block: ToolUseBlock) -> ToolResultBlock:
        try:
            tool = self._tool_registry.get(tool_use_block.tool_name)
            validate(instance=tool_use_block.args, schema=tool.input_schema)
            result = await tool.execute(tool_use_block.args)

            if not isinstance(result, str):
                # A wrong result type is a bug in the tool; the model cannot fix it.
                raise TypeError(
                    f"Tool {tool.name} returned {type(result).__name__}, expected str."
                )

            return ToolResultBlock(
                tool_use_id=tool_use_block.tool_use_id,
                content=result,
            )
        except SchemaValidationError as exc:
            # Tell the model what is wrong so it can retry with fixed arguments.
            return ToolResultBlock(
                tool_use_id=tool_use_block.tool_use_id,
                content=(
                    f"Invalid arguments for tool {tool_use_block.tool_name} "
                    f"at {exc.json_path}: {exc.message}"
                ),
                is_error=True,
            )
        except (ToolNotFoundError, ToolExecutionError) as exc:
            return ToolResultBlock(
                tool_use_id=tool_use_block.tool_use_id,
                content=str(exc),
                is_error=True,
            )
