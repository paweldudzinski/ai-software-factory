import pytest

from software_factory.application.agent.tool_registry import (
    ToolNotFoundError,
    ToolRegistry,
)
from software_factory.domain.types import JSONValue


class FakeTool:
    """
    Minimal Tool implementation.

    It does not inherit from Tool: the registry accepts it only because it has
    the right shape (structural typing), which mypy checks on every register().
    """

    def __init__(self, name: str, description: str = "A fake tool.") -> None:
        self.name = name
        self.description = description
        self.input_schema: dict[str, JSONValue] = {
            "type": "object",
            "properties": {},
        }

    async def execute(self, args: dict[str, JSONValue]) -> str:
        return f"{self.name} executed"


@pytest.fixture
def registry() -> ToolRegistry:
    return ToolRegistry()


def test_registered_tool_can_be_retrieved_by_name(registry: ToolRegistry) -> None:
    tool = FakeTool("search")

    registry.register(tool)

    assert registry.get("search") is tool


def test_rejects_duplicate_tool_name(registry: ToolRegistry) -> None:
    original = FakeTool("search")
    registry.register(original)

    with pytest.raises(ValueError, match="search"):
        registry.register(FakeTool("search", description="Another search."))

    assert registry.get("search") is original


def test_raises_tool_not_found_for_unknown_name(registry: ToolRegistry) -> None:
    registry.register(FakeTool("search"))

    with pytest.raises(ToolNotFoundError, match="missing"):
        registry.get("missing")


def test_lists_all_registered_tools(registry: ToolRegistry) -> None:
    tools = [FakeTool("search"), FakeTool("read_file"), FakeTool("run_tests")]
    for tool in tools:
        registry.register(tool)

    assert registry.list_tools() == tools


def test_empty_registry_lists_no_tools(registry: ToolRegistry) -> None:
    assert registry.list_tools() == []
