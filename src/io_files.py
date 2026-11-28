"""Reading validated input files and writing the output file."""

import contextlib
import json
import os
import sys
from collections.abc import Sequence
from pathlib import Path

from pydantic import ValidationError

from .errors import InputFileError, OutputWriteError
from .models import FunctionCallResult, FunctionDefinition, PromptItem


def read_json_file(path: Path) -> object:
    """Read and parse one JSON file.

    The file is decoded as UTF-8; a leading byte order mark (BOM), added
    by some editors, is accepted and ignored.

    Args:
        path: File to read.

    Returns:
        The parsed value, still untyped: validate it immediately.

    Raises:
        InputFileError: Missing or unreadable file, invalid UTF-8, or
            invalid JSON. The message starts with the path, gives the
            byte offset of an invalid UTF-8 sequence, and the line and
            column of a JSON syntax error.
    """
    try:
        with path.open("r", encoding="utf-8-sig") as file:
            data: object = json.load(file)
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
            f"{path}:{error.lineno}:{error.colno}: invalid JSON: "
            f"{error.msg}"
        ) from error
    return data


def _format_validation_error(error: ValidationError) -> str:
    """Summarize a pydantic error on one line.

    Args:
        error: The validation error of one entry.

    Returns:
        One "field: message" part per problem, joined by "; ".
    """
    return "; ".join(
        f"{'.'.join(str(part) for part in detail['loc']) or 'entry'}: "
        f"{detail['msg']}"
        for detail in error.errors()
    )


def _read_json_list(path: Path) -> list[object]:
    """Read a JSON file whose top-level value must be a list.

    Args:
        path: File to read.

    Returns:
        The entries of the list, still untyped.

    Raises:
        InputFileError: Unreadable file, invalid JSON, or not a list.
    """
    data = read_json_file(path)
    if not isinstance(data, list):
        raise InputFileError(
            f"{path}: expected a JSON list, got {type(data).__name__}"
        )
    return data


def load_function_definitions(path: Path) -> list[FunctionDefinition]:
    """Load and validate the function definitions file.

    Each entry is validated on its own, so that an error names its
    index. The whole file is rejected on a malformed entry or on
    duplicate names. A well-formed function that uses a parameter type
    the grammar cannot generate (e.g. "array") is skipped with a warning
    on stderr: the other functions stay usable. The file is rejected
    when no usable function remains.

    Args:
        path: Path of the definitions file.

    Returns:
        The usable definitions, in file order.

    Raises:
        InputFileError: Unreadable file, invalid JSON, not a JSON list,
            an invalid entry, a duplicate name, or no usable function.
    """
    entries = _read_json_list(path)
    definitions: list[FunctionDefinition] = []
    for index, entry in enumerate(entries):
        try:
            definitions.append(FunctionDefinition.model_validate(entry))
        except ValidationError as error:
            raise InputFileError(
                f"{path}: invalid function at index {index}: "
                f"{_format_validation_error(error)}"
            ) from error
    check_unique_names(definitions, path)
    usable: list[FunctionDefinition] = []
    for function in definitions:
        unsupported = function.unsupported_parameters()
        if unsupported:
            details = ", ".join(
                f"{name}: {function.parameters[name].type}"
                for name in unsupported
            )
            print(
                f"Warning: {path}: skipping function '{function.name}', "
                f"unsupported parameter type ({details})",
                file=sys.stderr,
            )
            continue
        usable.append(function)
    if not usable:
        raise InputFileError(f"{path}: no usable function defined")
    return usable


def check_unique_names(
    functions: Sequence[FunctionDefinition], source: Path
) -> None:
    """Reject duplicate function names.

    Args:
        functions: The validated definitions.
        source: File the definitions come from, for the message.

    Raises:
        InputFileError: At least one name appears twice.
    """
    seen: set[str] = set()
    for function in functions:
        if function.name in seen:
            raise InputFileError(
                f"{source}: duplicate function name '{function.name}'"
            )
        seen.add(function.name)


def load_prompts(path: Path) -> list[PromptItem]:
    """Load and validate the prompts file.

    The whole file is rejected on the first invalid entry: a partially
    loaded prompt set would silently produce an incomplete output file.

    Args:
        path: Path of the prompts file.

    Returns:
        The prompts, in file order. An empty list is valid.

    Raises:
        InputFileError: Unreadable file, invalid JSON, not a JSON list,
            or an entry that does not match PromptItem. The message
            names the path and the index of the invalid entry.
    """
    entries = _read_json_list(path)
    prompts: list[PromptItem] = []
    for index, entry in enumerate(entries):
        try:
            prompts.append(PromptItem.model_validate(entry))
        except ValidationError as error:
            raise InputFileError(
                f"{path}: invalid prompt at index {index}: "
                f"{_format_validation_error(error)}"
            ) from error
    return prompts


def write_results(
    path: Path, results: Sequence[FunctionCallResult]
) -> None:
    """Write the results file atomically.

    The JSON is written to a temporary file in the same directory,
    flushed to disk, then renamed over the target: the target is either
    left untouched or fully replaced, never partially written. The
    temporary file is removed if anything fails. Non-finite numbers
    (inf, nan) are refused, because JSON cannot represent them.

    Args:
        path: Destination of the results. Missing parent directories
            are created.
        results: One entry per successfully processed prompt.

    Raises:
        OutputWriteError: The directory or the file cannot be written,
            or a result contains a non-finite number.
    """
    payload = [result.model_dump(mode="json") for result in results]
    temp_path = path.with_name(path.name + ".tmp")
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        with temp_path.open("w", encoding="utf-8") as file:
            json.dump(
                payload, file, ensure_ascii=False, indent=2,
                allow_nan=False,
            )
            file.write("\n")
            file.flush()
            os.fsync(file.fileno())
        temp_path.replace(path)
    except OSError as error:
        raise OutputWriteError(
            f"{path}: cannot write results: {error.strerror or error}"
        ) from error
    except ValueError as error:
        raise OutputWriteError(
            f"{path}: cannot write results: {error}"
        ) from error
    finally:
        with contextlib.suppress(OSError):
            temp_path.unlink(missing_ok=True)
