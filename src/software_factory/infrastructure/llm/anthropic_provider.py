from typing import cast

import anthropic
from anthropic import AsyncAnthropic, omit
from anthropic.types import (
    AssistantMessageParam,
    Message,
    MessageParam,
    RedactedThinkingBlock,
)
from anthropic.types import TextBlock as AnthropicTextBlock
from anthropic.types import (
    TextBlockParam,
    ThinkingBlock,
    ToolParam,
    ToolResultBlockParam,
)
from anthropic.types import ToolUseBlock as AnthropicToolUseBlock
from anthropic.types import ToolUseBlockParam, UserMessageParam
from anthropic.types.tool_param import InputSchema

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

_MISSING_CREDENTIALS = (
    "No Anthropic credentials found. Set the ANTHROPIC_API_KEY environment "
    "variable or log in with `ant auth login`."
)

type AnthropicContentBlock = (TextBlockParam | ToolUseBlockParam | ToolResultBlockParam)


class AnthropicProviderError(LLMProviderError):
    """
    Raised when a call to Claude fails or its response cannot be mapped.
    """


class AnthropicProvider:
    """
    LLMProvider adapter for the Claude Messages API.

    Translates LLMRequest into a Messages API call made through the official
    async SDK, and the returned Message back into LLMResponse.
    """

    def __init__(self) -> None:
        # Credentials are resolved by the SDK
        # (ANTHROPIC_API_KEY, ANTHROPIC_AUTH_TOKEN or an `ant auth login` profile).
        self._client = AsyncAnthropic()

    async def generate(self, request: LLMRequest) -> LLMResponse:
        try:
            message = await self._client.messages.create(
                model=request.model,
                max_tokens=request.max_tokens,
                messages=self._to_api_messages(request),
                system=(
                    request.system_prompt if request.system_prompt is not None else omit
                ),
                tools=self._to_api_tools(request) if request.tools else omit,
            )
        except anthropic.APIStatusError as exc:
            raise AnthropicProviderError(
                f"Anthropic API error {exc.status_code}: {exc.api_message or exc}",
                request_id=exc.request_id,
            ) from exc
        except anthropic.APIConnectionError as exc:
            raise AnthropicProviderError(
                f"Cannot connect to Anthropic API: {exc}"
            ) from exc
        except anthropic.AnthropicError as exc:
            raise AnthropicProviderError(f"Anthropic request failed: {exc}") from exc
        except TypeError as exc:
            # The SDK only checks credentials when sending, and reports missing
            # ones as a plain TypeError. Any other TypeError is a bug: re-raise.
            if "authentication method" not in str(exc):
                raise
            raise AnthropicProviderError(_MISSING_CREDENTIALS) from exc
        return self._to_response(message)

    def _to_api_messages(self, request: LLMRequest) -> list[MessageParam]:
        return [self._to_api_message(message) for message in request.messages]

    @classmethod
    def _to_api_tools(cls, request: LLMRequest) -> list[ToolParam]:
        return [cls._to_api_tool(tool) for tool in request.tools]

    @staticmethod
    def _to_api_tool(tool: ToolDefinition) -> ToolParam:
        return ToolParam(
            name=tool.name,
            description=tool.description,
            # ToolDefinition guarantees a JSON Schema with "type": "object",
            # which is what the SDK's InputSchema describes.
            input_schema=cast(InputSchema, tool.input_schema),
        )

    @staticmethod
    def _to_api_content_block(block: MessageBlock) -> AnthropicContentBlock:
        match block:
            case TextBlock():
                return TextBlockParam(type="text", text=block.text)
            case ToolUseBlock():
                return ToolUseBlockParam(
                    type="tool_use",
                    id=block.tool_use_id,
                    name=block.tool_name,
                    input=dict(block.args),
                )
            case ToolResultBlock():
                return ToolResultBlockParam(
                    type="tool_result",
                    tool_use_id=block.tool_use_id,
                    content=block.content,
                    is_error=block.is_error,
                )
            case _:
                raise TypeError(f"Unsupported message block: {type(block).__name__}")

    def _to_api_message(self, message: LLMMessage) -> MessageParam:
        content_with_blocks = [
            self._to_api_content_block(block) for block in message.content
        ]

        match message.role:
            case MessageRole.USER:
                return UserMessageParam(role="user", content=content_with_blocks)
            case MessageRole.ASSISTANT:
                return AssistantMessageParam(
                    role="assistant", content=content_with_blocks
                )
            case _:
                raise TypeError(f"Unsupported message role: {message.role!r}")

    @classmethod
    def _to_response(cls, message: Message) -> LLMResponse:
        request_id = message._request_id
        return LLMResponse(
            content=cls._to_content_blocks(message, request_id),
            model=message.model,
            stop_reason=cls._to_stop_reason(message, request_id),
            usage=LLMUsage(
                input_tokens=message.usage.input_tokens,
                output_tokens=message.usage.output_tokens,
            ),
            request_id=request_id,
        )

    @staticmethod
    def _to_content_blocks(
        message: Message, request_id: str | None
    ) -> list[ContentBlock]:
        blocks: list[ContentBlock] = []
        for block in message.content:
            match block:
                case AnthropicTextBlock():
                    blocks.append(TextBlock(text=block.text))
                case AnthropicToolUseBlock():
                    blocks.append(
                        ToolUseBlock(
                            tool_name=block.name,
                            # The SDK types `input` loosely as dict[str, object];
                            # pydantic validates it against JSONValue at runtime.
                            args=cast(dict[str, JSONValue], block.input),
                            tool_use_id=block.id,
                        )
                    )
                case ThinkingBlock() | RedactedThinkingBlock():
                    # Deliberately ignored: the model's reasoning is not part
                    # of the domain contract yet.
                    continue
                case _:
                    # Any other block may carry information we would silently
                    # lose, so fail loudly until the domain supports it.
                    raise AnthropicProviderError(
                        f"Unsupported content block type {block.type!r}",
                        request_id=request_id,
                    )
        return blocks

    @staticmethod
    def _to_stop_reason(message: Message, request_id: str | None) -> StopReason:
        try:
            return StopReason(message.stop_reason)
        except ValueError:
            raise AnthropicProviderError(
                f"Unsupported stop_reason {message.stop_reason!r}",
                request_id=request_id,
            ) from None
