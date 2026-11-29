# kontrakt pojedynczego narzędzia
import platform
from typing import Protocol

from software_factory.domain.types import JSONValue


class Tool(Protocol):
    name: str
    description: str

    async def execute(self, args: dict[str, JSONValue]) -> str: ...


class GetPythonVersion:
    name = "get_python_version"
    description = "Returns the installed Python version."

    async def execute(self, args: dict[str, JSONValue]) -> str:
        if args:
            raise ValueError("This tool does not accept arguments.")
        return platform.python_version()
