"""Tests of input validation and output writing."""


def test_missing_file_raises_input_file_error() -> None:
    """The message names the missing path."""
    raise NotImplementedError


def test_invalid_json_reports_line_and_column() -> None:
    """A syntax error gives line and column in the message."""
    raise NotImplementedError


def test_wrong_structure_is_rejected_readably() -> None:
    """Not a list, missing key, unknown type: readable messages."""
    raise NotImplementedError


def test_duplicate_function_names_rejected() -> None:
    """Two functions with the same name raise InputFileError."""
    raise NotImplementedError


def test_empty_prompt_list_is_valid() -> None:
    """An empty list loads and produces an empty output."""
    raise NotImplementedError


def test_write_results_is_atomic() -> None:
    """The output directory is created; no temp file is left behind."""
    raise NotImplementedError
