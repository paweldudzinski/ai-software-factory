# zarządza historią, komunikacją z LLM i pętlą wykonywania narzędzi
from software_factory.application.agent.tool_registry import ToolRegistry
from software_factory.application.ports.llm_provider import LLMProvider
from software_factory.domain.llm.request import LLMRequest
from software_factory.domain.llm.response import LLMResponse
from software_factory.domain.llm.tool_definition import ToolDefinition
from software_factory.domain.llm.message import LLMMessage, MessageRole


class AgentRuntime:
    def __init__(
        self,
        provider: LLMProvider,
        tool_registry: ToolRegistry,
        max_iterations: int,
    ) -> None:
        self._provider = provider
        self._tool_registry = tool_registry
        self._max_iterations = max_iterations

    async def execute(self, request: LLMRequest) -> LLMResponse:
        messages = list(request.messages)
        runtime_request = LLMRequest(
            model=request.model,
            system_prompt=request.system_prompt,
            messages=messages,
            max_tokens=request.max_tokens,
            tools=self._build_tool_definitions(),
        )

        response = await self._provider.generate(runtime_request)

        messages.append(
            LLMMessage(
                role=MessageRole.ASSISTANT,
                content=list(response.content),
            )
        )

        return response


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
