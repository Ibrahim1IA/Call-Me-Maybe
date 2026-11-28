"""Step 8: compare a results file with expected calls.

Run with: uv run python -m scripts.measure_accuracy EXPECTED RESULTS

The expected file is a temporary validation file. It is not versioned
and must not be copied into the prompting code.
"""

import argparse
from collections.abc import Sequence
from pathlib import Path

from pydantic import BaseModel, ConfigDict

from src.errors import InputFileError
from src.io_files import read_json_file
from src.models import FunctionCallResult


class AccuracyReport(BaseModel):
    """Accuracy figures for the README.

    Attributes:
        total: Number of expected calls.
        correct_function: Calls with the right function name.
        correct_call: Calls with the right name and every value right.
        mismatches: One readable line per wrong call.
    """

    model_config = ConfigDict(frozen=True)

    total: int
    correct_function: int
    correct_call: int
    mismatches: list[str]


def load_calls(path: Path) -> list[FunctionCallResult]:
    """Load a list of calls (expected or actual) from a JSON file."""
    data = read_json_file(path)
    if not isinstance(data, list):
        raise InputFileError(
            f"{path}: expected a JSON list, got {type(data).__name__}"
        )
    calls: list[FunctionCallResult] = []
    for index, entry in enumerate(data):
        try:
            calls.append(FunctionCallResult.model_validate(entry))
        except Exception as error:
            raise InputFileError(
                f"{path}: invalid call at index {index}: {error}"
            ) from error
    return calls


def _values_equal(
    expected: object, actual: object, float_tolerance: float
) -> bool:
    """Return True if two parameter values match, floats within tolerance."""
    if isinstance(expected, bool) or isinstance(actual, bool):
        return expected is actual
    if isinstance(expected, (int, float)) and isinstance(
        actual, (int, float)
    ):
        return abs(float(expected) - float(actual)) <= float_tolerance
    return expected == actual


def compare(
    expected: Sequence[FunctionCallResult],
    actual: Sequence[FunctionCallResult],
    float_tolerance: float = 1e-9,
) -> AccuracyReport:
    """Match calls by prompt and compare names and values.

    Floats are equal within float_tolerance; a missing prompt counts as
    wrong.
    """
    actual_by_prompt: dict[str, FunctionCallResult] = {
        call.prompt: call for call in actual
    }
    total = len(expected)
    correct_function = 0
    correct_call = 0
    mismatches: list[str] = []
    for exp in expected:
        act = actual_by_prompt.get(exp.prompt)
        if act is None:
            mismatches.append(f"{exp.prompt!r}: missing from results")
            continue
        if act.name != exp.name:
            mismatches.append(
                f"{exp.prompt!r}: expected function {exp.name!r}, "
                f"got {act.name!r}"
            )
            continue
        correct_function += 1
        if set(act.parameters) != set(exp.parameters):
            mismatches.append(
                f"{exp.prompt!r}: expected keys "
                f"{sorted(exp.parameters)}, got {sorted(act.parameters)}"
            )
            continue
        all_right = True
        for key, exp_value in exp.parameters.items():
            act_value = act.parameters[key]
            if not _values_equal(exp_value, act_value, float_tolerance):
                all_right = False
                mismatches.append(
                    f"{exp.prompt!r}: parameter {key!r} expected "
                    f"{exp_value!r}, got {act_value!r}"
                )
                break
        if all_right:
            correct_call += 1
    return AccuracyReport(
        total=total,
        correct_function=correct_function,
        correct_call=correct_call,
        mismatches=mismatches,
    )


def main(argv: Sequence[str] | None = None) -> int:
    """Print the report; return 0."""
    parser = argparse.ArgumentParser(
        description="Compare expected calls with actual results."
    )
    parser.add_argument(
        "expected", type=Path, help="Expected calls JSON file"
    )
    parser.add_argument(
        "results", type=Path, help="Actual results JSON file"
    )
    args = parser.parse_args(argv)

    expected = load_calls(args.expected)
    actual = load_calls(args.results)
    report = compare(expected, actual)

    total = report.total
    pct_func = (
        report.correct_function / total * 100 if total else 0.0
    )
    pct_call = report.correct_call / total * 100 if total else 0.0
    print(f"Total: {total}")
    print(
        f"Correct function: {report.correct_function} ({pct_func:.1f}%)"
    )
    print(f"Correct call: {report.correct_call} ({pct_call:.1f}%)")
    if report.mismatches:
        print("Mismatches:")
        for line in report.mismatches:
            print(f"  - {line}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
