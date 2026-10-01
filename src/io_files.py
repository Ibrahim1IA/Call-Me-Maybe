"""Reading validated input files and writing the output file."""

from collections.abc import Sequence
from pathlib import Path

from .models import FunctionCallResult, FunctionDefinition, PromptItem


def read_json_file(path: Path) -> object:
    """Read and parse one JSON file.

    Args:
        path: File to read, as UTF-8.

    Returns:
        The parsed value, still untyped: validate it immediately.

    Raises:
        InputFileError: Missing or unreadable file, invalid UTF-8, or
            invalid JSON. The message names the path, and gives the line
            and column of a JSON syntax error.
    """
    raise NotImplementedError


def load_function_definitions(path: Path) -> list[FunctionDefinition]:
    """Load and validate the function definitions file.

    Validate the whole list at once (a pydantic TypeAdapter does that),
    then call check_unique_names.

    Args:
        path: Path of the definitions file.

    Returns:
        The definitions, in file order.

    Raises:
        InputFileError: Unreadable file or content that does not match
            the models. Keep the message readable (which entry, which
            field), never a raw validation dump.
    """
    raise NotImplementedError


def check_unique_names(functions: Sequence[FunctionDefinition]) -> None:
    """Reject duplicate function names.

    Args:
        functions: The validated definitions.

    Raises:
        InputFileError: At least one name appears twice.
    """
    raise NotImplementedError


def load_prompts(path: Path) -> list[PromptItem]:
    """Load and validate the prompts file.

    Decide, then document: reject the whole file on the first invalid
    entry, or skip invalid entries with a warning.

    Args:
        path: Path of the prompts file.

    Returns:
        The prompts, in file order. An empty list is valid.

    Raises:
        InputFileError: Unreadable file or invalid content.
    """
    raise NotImplementedError


def write_results(
    path: Path, results: Sequence[FunctionCallResult]
) -> None:
    """Write the results file atomically.

    Create the parent directory, serialize from the models (never by
    string concatenation) into a temporary file in the same directory,
    then replace the target with it: an interruption never leaves a
    half-written file.

    Args:
        path: Destination of the results.
        results: One entry per successfully processed prompt.

    Raises:
        OutputWriteError: The directory or the file cannot be written.
    """
    raise NotImplementedError
