# kontrakt pojedynczego narzędzia
import platform
from typing import Protocol

from software_factory.domain.types import JSONValue


class ToolExecutionError(Exception):
    pass


class Tool(Protocol):
    name: str
    description: str
    input_schema: dict[str, JSONValue]

    async def execute(self, args: dict[str, JSONValue]) -> str: ...


class GetPythonVersion:
    name = "get_python_version"
    description = "Returns the installed Python version."
    input_schema: dict[str, JSONValue] = {
        "type": "object",
        "properties": {},
        "additionalProperties": False,
    }

    async def execute(self, args: dict[str, JSONValue]) -> str:
        if args:
            raise ValueError("This tool does not accept arguments.")
        try:
            return platform.python_version()
        except OSError as exc:
            raise ToolExecutionError("Could not determine Python version.") from exc
