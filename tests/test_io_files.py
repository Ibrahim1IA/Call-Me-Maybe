"""Tests of input validation and output writing."""

import json
from pathlib import Path

import pytest

from src.errors import InputFileError
from src.io_files import load_function_definitions, load_prompts
from src.io_files import read_json_file, write_results
from src.models import FunctionCallResult

ADD_NUMBERS = {
    "name": "fn_add_numbers",
    "description": "Add two numbers together and return their sum.",
    "parameters": {"a": {"type": "number"}, "b": {"type": "number"}},
    "returns": {"type": "number"},
}


def write_json(path: Path, value: object) -> Path:
    """Write value as JSON to path and return path."""
    path.write_text(json.dumps(value), encoding="utf-8")
    return path


def test_missing_file_raises_input_file_error(tmp_path: Path) -> None:
    """The message names the missing path."""
    missing = tmp_path / "missing.json"
    with pytest.raises(InputFileError, match="missing.json"):
        read_json_file(missing)


def test_invalid_json_reports_line_and_column(tmp_path: Path) -> None:
    """A syntax error gives line and column in the message."""
    broken = tmp_path / "broken.json"
    broken.write_text('[\n  {"prompt": "hi",}\n]', encoding="utf-8")
    with pytest.raises(InputFileError, match=r"broken\.json:2:\d+"):
        read_json_file(broken)


def test_invalid_utf8_reports_byte_offset(tmp_path: Path) -> None:
    """Invalid UTF-8 gives the offset of the first bad byte."""
    binary = tmp_path / "binary.json"
    binary.write_bytes(b'["ab\xff"]')
    with pytest.raises(InputFileError, match="byte 4"):
        read_json_file(binary)


def test_bom_is_accepted(tmp_path: Path) -> None:
    """A leading UTF-8 byte order mark is ignored."""
    with_bom = tmp_path / "bom.json"
    with_bom.write_bytes(b'\xef\xbb\xbf[{"prompt": "hi"}]')
    assert load_prompts(with_bom)[0].prompt == "hi"


def test_wrong_structure_is_rejected_readably(tmp_path: Path) -> None:
    """Not a list, missing key, malformed type: readable messages."""
    not_a_list = write_json(tmp_path / "object.json", {"prompt": "hi"})
    with pytest.raises(InputFileError, match="expected a JSON list"):
        load_prompts(not_a_list)

    missing_key = write_json(tmp_path / "missing.json", [{"text": "hi"}])
    with pytest.raises(InputFileError, match="index 0: prompt"):
        load_prompts(missing_key)

    bad_type = dict(
        ADD_NUMBERS, name="fn_other", parameters={"a": {"type": 42}}
    )
    malformed = write_json(tmp_path / "bad.json", [ADD_NUMBERS, bad_type])
    with pytest.raises(InputFileError, match="index 1: parameters.a.type"):
        load_function_definitions(malformed)


def test_empty_function_list_is_rejected(tmp_path: Path) -> None:
    """Without any function, no prompt can be processed."""
    empty = write_json(tmp_path / "functions.json", [])
    with pytest.raises(InputFileError, match="no usable function"):
        load_function_definitions(empty)


def test_unsupported_type_skips_only_that_function(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A function with an "array" parameter is skipped with a warning."""
    with_array = {
        "name": "fn_sum_list",
        "description": "Sum a list.",
        "parameters": {"values": {"type": "array"}},
        "returns": {"type": "number"},
    }
    path = write_json(tmp_path / "functions.json", [with_array, ADD_NUMBERS])
    functions = load_function_definitions(path)
    assert [function.name for function in functions] == ["fn_add_numbers"]
    assert "fn_sum_list" in capsys.readouterr().err


def test_only_unsupported_functions_is_rejected(tmp_path: Path) -> None:
    """Without any usable function, the file is rejected."""
    only_array = {
        "name": "fn_sum_list",
        "description": "Sum a list.",
        "parameters": {"values": {"type": "array"}},
    }
    path = write_json(tmp_path / "functions.json", [only_array])
    with pytest.raises(InputFileError, match="no usable function"):
        load_function_definitions(path)


def test_optional_description_and_returns(tmp_path: Path) -> None:
    """description and returns may be missing; extra keys are ignored."""
    minimal = {
        "name": "fn_ping",
        "parameters": {"host": {"type": "string", "description": "x"}},
    }
    path = write_json(tmp_path / "functions.json", [minimal])
    (function,) = load_function_definitions(path)
    assert function.description == ""
    assert function.returns is None


def test_duplicate_function_names_rejected(tmp_path: Path) -> None:
    """Two functions with the same name raise InputFileError."""
    twice = write_json(tmp_path / "functions.json", [ADD_NUMBERS] * 2)
    with pytest.raises(InputFileError, match="duplicate.*fn_add_numbers"):
        load_function_definitions(twice)


def test_empty_prompt_list_is_valid(tmp_path: Path) -> None:
    """An empty list loads and produces an empty output."""
    prompts = load_prompts(write_json(tmp_path / "prompts.json", []))
    assert prompts == []
    output = tmp_path / "out.json"
    write_results(output, [])
    assert json.loads(output.read_text(encoding="utf-8")) == []


def test_write_results_is_atomic(tmp_path: Path) -> None:
    """The output directory is created; no temp file is left behind."""
    output = tmp_path / "nested" / "dir" / "results.json"
    result = FunctionCallResult(
        prompt="Add 2 and 3", name="fn_add_numbers",
        parameters={"a": 2.0, "b": 3.0},
    )
    write_results(output, [result])
    assert json.loads(output.read_text(encoding="utf-8")) == [
        result.model_dump(mode="json")
    ]
    assert [path.name for path in output.parent.iterdir()] == [
        "results.json"
    ]
