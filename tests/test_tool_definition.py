from typing import Any

import pytest
from pydantic import ValidationError

from software_factory.domain.llm.tool_definition import ToolDefinition

SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {"query": {"type": "string", "description": "Search phrase"}},
    "required": ["query"],
}


def make_definition(**overrides: Any) -> ToolDefinition:
    data: dict[str, Any] = {
        "name": "search",
        "description": "Searches the documentation.",
        "input_schema": SCHEMA,
    }
    data.update(overrides)
    return ToolDefinition(**data)


def test_creates_valid_definition() -> None:
    definition = make_definition()

    assert definition.name == "search"
    assert definition.description == "Searches the documentation."
    assert definition.input_schema == SCHEMA


def test_accepts_schema_without_arguments() -> None:
    schema = {"type": "object", "properties": {}}

    definition = make_definition(name="get_python_version", input_schema=schema)

    assert definition.input_schema == schema


@pytest.mark.parametrize(
    "name", ["search", "read_file", "run-tests", "Tool2", "a" * 64]
)
def test_accepts_valid_name(name: str) -> None:
    assert make_definition(name=name).name == name


@pytest.mark.parametrize(
    "name", ["", "   ", "read file", "read.file", "zażółć", "a" * 65, " search"]
)
def test_rejects_invalid_name(name: str) -> None:
    with pytest.raises(ValidationError, match="name"):
        make_definition(name=name)


@pytest.mark.parametrize("description", ["", "   "])
def test_rejects_empty_description(description: str) -> None:
    with pytest.raises(ValidationError, match="description"):
        make_definition(description=description)


@pytest.mark.parametrize(
    "schema",
    [
        {},
        {"properties": {}},
        {"type": "string"},
        {"type": "array", "items": {"type": "string"}},
    ],
)
def test_rejects_schema_that_is_not_an_object(schema: dict[str, Any]) -> None:
    with pytest.raises(
        ValidationError, match=r"input_schema[\s\S]*\"type\": \"object\""
    ):
        make_definition(input_schema=schema)


@pytest.mark.parametrize("schema", [None, [], "object", {"type": "object", 1: "x"}])
def test_rejects_schema_that_is_not_a_json_object(schema: Any) -> None:
    with pytest.raises(ValidationError, match="input_schema"):
        make_definition(input_schema=schema)


@pytest.mark.parametrize("field", ["name", "description", "input_schema"])
def test_rejects_missing_field(field: str) -> None:
    data: dict[str, Any] = {
        "name": "search",
        "description": "Searches.",
        "input_schema": SCHEMA,
    }
    del data[field]

    with pytest.raises(ValidationError, match=rf"{field}\s+Field required"):
        ToolDefinition(**data)


def test_rejects_extra_fields() -> None:
    with pytest.raises(ValidationError, match="strict"):
        ToolDefinition.model_validate(
            {
                "name": "search",
                "description": "Searches.",
                "input_schema": SCHEMA,
                "strict": True,
            }
        )


def test_is_immutable() -> None:
    definition = make_definition()

    with pytest.raises(ValidationError):
        definition.name = "other"
