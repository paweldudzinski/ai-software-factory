from jsonschema.validators import validator_for

from .tool import Tool


class ToolNotFoundError(Exception):
    pass


class ToolRegistry:
    def __init__(self) -> None:
        self._tools: dict[str, Tool] = {}

    def register(self, tool: Tool) -> None:
        if tool.name in self._tools:
            raise ValueError(f"Tool {tool.name} already registered.")
        # A broken schema is a bug in the tool: reject it before the model sees it.
        # validator_for() honours "$schema", so each draft is checked by its rules.
        validator_class = validator_for(tool.input_schema)
        validator_class.check_schema(tool.input_schema)
        self._tools[tool.name] = tool

    def get(self, tool_name: str) -> Tool:
        if tool_name not in self._tools:
            raise ToolNotFoundError(f"Tool {tool_name} is not registered.")
        return self._tools[tool_name]

    def list_tools(self) -> list[Tool]:
        return list(self._tools.values())
