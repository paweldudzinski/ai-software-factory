from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field, StrictInt, field_validator

from ..types import Model, NonEmptyStr
from .message import LLMMessage
from .tool_definition import ToolDefinition


class LLMRequest(BaseModel):
    """
    A single, immutable request sent to an LLM.

    `tools` lists the tools the model may call; when empty, the model gets none.
    """

    model_config = ConfigDict(frozen=True)

    model: Model
    system_prompt: NonEmptyStr | None = None
    messages: Annotated[list[LLMMessage], Field(min_length=1)]
    max_tokens: Annotated[StrictInt, Field(gt=0)]
    tools: list[ToolDefinition] = Field(default_factory=list)

    @field_validator("tools")
    @classmethod
    def _require_unique_tool_names(
        cls, tools: list[ToolDefinition]
    ) -> list[ToolDefinition]:
        # The model calls tools by name, so a name must point to one tool.
        names = [tool.name for tool in tools]
        duplicates = sorted({name for name in names if names.count(name) > 1})
        if duplicates:
            raise ValueError(f"duplicate tool names: {', '.join(duplicates)}")
        return tools
