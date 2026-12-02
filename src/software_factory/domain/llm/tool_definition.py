from typing import Annotated

from pydantic import BaseModel, ConfigDict, StringConstraints, field_validator

from ..types import JSONValue, NonEmptyStr

# Tool names are matched by the model and the API: letters, digits, "_" and "-".
ToolName = Annotated[str, StringConstraints(pattern=r"^[a-zA-Z0-9_-]{1,64}$")]


class ToolDefinition(BaseModel):
    """
    Describes a tool the model may call: what it does and which arguments it takes.

    Pure data: executing the tool is not part of the domain.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    name: ToolName
    description: NonEmptyStr
    input_schema: dict[str, JSONValue]

    @field_validator("input_schema")
    @classmethod
    def _require_object_schema(
        cls, schema: dict[str, JSONValue]
    ) -> dict[str, JSONValue]:
        # Tool arguments are always a JSON object.
        if schema.get("type") != "object":
            raise ValueError('must be a JSON Schema with "type": "object"')
        return schema
