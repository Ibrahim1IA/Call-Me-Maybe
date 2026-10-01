"""Step 8: compare a results file with expected calls.

Run with: uv run python -m scripts.measure_accuracy EXPECTED RESULTS

Write your own expected calls, inspired by the kinds of cases in the
subject, never copied from the test prompts.
"""

from collections.abc import Sequence
from pathlib import Path

from pydantic import BaseModel

from src.models import FunctionCallResult


class AccuracyReport(BaseModel):
    """Accuracy figures for the README.

    Attributes:
        total: Number of expected calls.
        correct_function: Calls with the right function name.
        correct_call: Calls with the right name and every value right.
        mismatches: One readable line per wrong call.
    """

    total: int
    correct_function: int
    correct_call: int
    mismatches: list[str]


def load_calls(path: Path) -> list[FunctionCallResult]:
    """Load a list of calls (expected or actual) from a JSON file."""
    raise NotImplementedError


def compare(
    expected: Sequence[FunctionCallResult],
    actual: Sequence[FunctionCallResult],
    float_tolerance: float = 1e-9,
) -> AccuracyReport:
    """Match calls by prompt and compare names and values.

    Floats are equal within float_tolerance; a missing prompt counts as
    wrong.
    """
    raise NotImplementedError


def main(argv: Sequence[str] | None = None) -> int:
    """Print the report; return 0."""
    raise NotImplementedError


if __name__ == "__main__":
    raise SystemExit(main())
