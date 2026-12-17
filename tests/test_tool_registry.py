import pytest
from jsonschema import SchemaError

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

    def __init__(
        self,
        name: str,
        description: str = "A fake tool.",
        input_schema: dict[str, JSONValue] | None = None,
    ) -> None:
        self.name = name
        self.description = description
        self.input_schema: dict[str, JSONValue] = input_schema or {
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


@pytest.mark.parametrize(
    "input_schema",
    [
        pytest.param(
            {"type": "object", "properties": {"path": {"type": "strng"}}},
            id="unknown-type",
        ),
        pytest.param(
            {"type": "object", "required": "path"},
            id="required-not-a-list",
        ),
        pytest.param(
            {"type": "object", "properties": {"path": "string"}},
            id="property-not-a-schema",
        ),
    ],
)
def test_rejects_tool_with_invalid_input_schema(
    registry: ToolRegistry, input_schema: dict[str, JSONValue]
) -> None:
    with pytest.raises(SchemaError):
        registry.register(FakeTool("search", input_schema=input_schema))

    assert registry.list_tools() == []


def test_accepts_tool_with_valid_input_schema(registry: ToolRegistry) -> None:
    tool = FakeTool(
        "search",
        input_schema={
            "type": "object",
            "properties": {"query": {"type": "string", "minLength": 1}},
            "required": ["query"],
            "additionalProperties": False,
        },
    )

    registry.register(tool)

    assert registry.get("search") is tool


def test_checks_schema_against_its_declared_draft(registry: ToolRegistry) -> None:
    # A boolean "exclusiveMinimum" is valid in draft-04 but not in later drafts,
    # so the check must follow "$schema" instead of assuming the newest draft.
    properties: dict[str, JSONValue] = {
        "limit": {"type": "number", "minimum": 0, "exclusiveMinimum": True}
    }
    draft4 = FakeTool(
        "draft4",
        input_schema={
            "$schema": "http://json-schema.org/draft-04/schema#",
            "type": "object",
            "properties": properties,
        },
    )
    latest = FakeTool(
        "latest", input_schema={"type": "object", "properties": properties}
    )

    registry.register(draft4)
    with pytest.raises(SchemaError):
        registry.register(latest)

    assert registry.list_tools() == [draft4]
