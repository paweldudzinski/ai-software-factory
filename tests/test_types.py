from software_factory.domain.types import JSONValue


def test_json_value_is_unchanged() -> None:
    value: JSONValue = {"paths": ["tests"], "options": {"verbose": True}}

    assert value == {"paths": ["tests"], "options": {"verbose": True}}
