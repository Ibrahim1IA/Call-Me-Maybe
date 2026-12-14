"""Read, validate, and write JSON input and output files."""

import json
import sys
from collections.abc import Sequence
from pathlib import Path
from pydantic import ValidationError

from .errors import InputFileError, OutputWriteError
from .models import FunctionCallResult, FunctionDefinition, PromptItem


def my_hook(pairs: list[tuple[str, str]]) -> dict[str, str]:
    """Build a dictionary while detecting duplicate keys.

    Args:
        pairs: Key-value pairs parsed from a JSON object.

    Returns:
        A dictionary containing the parsed key-value pairs.

    Raises:
        ValueError: If duplicate keys are found.
    """

    result: dict[str, str] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Dublicate keys '{key}'")
        result[key] = value

    return result


def read_json_file(path: Path) -> object:
    """Read and parse a UTF-8 JSON file."""
    try:
        with path.open("r", encoding="utf-8-sig") as file:
            data: object = json.load(file, object_pairs_hook=my_hook)
    except FileNotFoundError as error:
        raise InputFileError(f"{path}: file not found") from error
    except PermissionError as error:
        raise InputFileError(f"{path}: permission denied") from error
    except OSError as error:
        raise InputFileError(
            f"{path}: cannot read file: {error.strerror or error}"
        ) from error
    except UnicodeDecodeError as error:
        raise InputFileError(
            f"{path}: invalid UTF-8 at byte {error.start}"
        ) from error
    except json.JSONDecodeError as error:
        raise InputFileError(
            f"{path}:{error.lineno}:{error.colno}: invalid JSON: {error.msg}"
        ) from error
    return data


def _format_error(error: ValidationError) -> str:
    """Format a Pydantic ValidationError into a single readable line."""
    return "; ".join(
        f"{'.'.join(str(part) for part in detail['loc']) or 'entry'}: "
        f"{detail['msg']}"
        for detail in error.errors()
    )


def _read_json_list(path: Path) -> list[object]:
    """Read a JSON file and ensure its top-level value is a list."""
    data = read_json_file(path)
    if not isinstance(data, list):
        raise InputFileError(
            f"{path}: expected a JSON list, got {type(data).__name__}"
        )
    return data


def load_function_definitions(path: Path) -> list[FunctionDefinition]:
    """Load, validate, and filter function definitions."""
    entries = _read_json_list(path)
    definitions: list[FunctionDefinition] = []
    seen_names: set[str] = set()

    for index, entry in enumerate(entries):
        try:
            func = FunctionDefinition.model_validate(entry)
        except ValidationError as error:
            raise InputFileError(
                f"{path}: invalid function at index {index}: "
                f"{_format_error(error)}"
            ) from error
        if func.name in seen_names:
            raise InputFileError(
                f"{path}: duplicate function name '{func.name}'"
            )
        seen_names.add(func.name)
        definitions.append(func)

    usable: list[FunctionDefinition] = []
    for func in definitions:
        unsupported = func.unsupported_parameters()
        if unsupported:
            details = ", ".join(
                f"{name}: {func.parameters[name].type}"
                for name in unsupported
            )
            print(
                f"Warning: {path}: skipping function '{func.name}', "
                f"unsupported parameter type ({details})",
                file=sys.stderr,
            )
            continue
        usable.append(func)

    if not usable:
        raise InputFileError(f"{path}: no usable function defined")
    return usable


def load_prompts(path: Path) -> list[PromptItem]:
    """Load and validate the list of natural-language prompts."""
    entries = _read_json_list(path)
    prompts: list[PromptItem] = []
    for index, entry in enumerate(entries):
        try:
            prompts.append(PromptItem.model_validate(entry))
        except ValidationError as error:
            raise InputFileError(
                f"{path}: invalid prompt at index {index}: "
                f"{_format_error(error)}"
            ) from error
    return prompts


def write_results(
    path: Path, results: Sequence[FunctionCallResult]
) -> None:
    """Write function call results as formatted JSON."""
    payload = [result.model_dump(mode="json") for result in results]
    try:
        serialized = json.dumps(
            payload,
            ensure_ascii=False,
            indent=2,
            allow_nan=False,
        )
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8") as file:
            file.write(serialized + "\n")
    except (OSError, ValueError) as error:
        raise OutputWriteError(
            f"{path}: cannot write results: {error}"
        ) from error
