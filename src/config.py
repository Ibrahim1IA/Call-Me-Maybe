"""Runtime configuration and command-line parsing."""

import argparse
from collections.abc import Sequence
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field

DEFAULT_FUNCTIONS_PATH = Path("data/input/functions_definition.json")
DEFAULT_INPUT_PATH = Path("data/input/function_calling_tests.json")
DEFAULT_OUTPUT_PATH = Path("data/output/function_calls.json")
DEFAULT_MODEL_NAME = "Qwen/Qwen3-0.6B"


class Limits(BaseModel):
    """Upper bounds that keep every generation finite.

    The per-piece bounds make every grammar finite, so generation always
    ends on its own, within SequenceGrammar.max_length() characters. No
    token budget is needed. 256 characters is far above any argument
    seen in practice; 32 characters hold any float64 literal.

    Attributes:
        max_string_chars: Longest string value, quotes excluded, escapes
            counted as written.
        max_number_chars: Longest number literal, sign included.
    """

    model_config = ConfigDict(frozen=True)

    max_string_chars: int = Field(default=256, gt=0)
    max_number_chars: int = Field(default=32, gt=0)


class Config(BaseModel):
    """Everything the program needs to run.

    Attributes:
        functions_path: Path of the function definitions file.
        input_path: Path of the prompts file.
        output_path: Path of the results file to write.
        model_name: Model identifier passed to the SDK.
        limits: Generation bounds.
        debug: Print each generation step and full tracebacks.
    """

    model_config = ConfigDict(frozen=True)

    functions_path: Path = DEFAULT_FUNCTIONS_PATH
    input_path: Path = DEFAULT_INPUT_PATH
    output_path: Path = DEFAULT_OUTPUT_PATH
    model_name: str = DEFAULT_MODEL_NAME
    limits: Limits = Field(default_factory=Limits)
    debug: bool = False


def build_parser() -> argparse.ArgumentParser:
    """Build the argument parser.

    Options, with the exact names required by the subject:
    --functions_definition, --input and --output, each defaulting to the
    matching DEFAULT_* constant above, plus --debug.

    Returns:
        The configured parser.
    """
    parser = argparse.ArgumentParser(
        prog="python -m src",
        description="Turn natural-language prompts into function calls.",
    )
    parser.add_argument(
        "--functions_definition",
        type=Path,
        default=DEFAULT_FUNCTIONS_PATH,
        help=f"function definitions file (default: {DEFAULT_FUNCTIONS_PATH})",
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=DEFAULT_INPUT_PATH,
        help=f"prompts file (default: {DEFAULT_INPUT_PATH})",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT_PATH,
        help=f"results file (default: {DEFAULT_OUTPUT_PATH})",
    )
    parser.add_argument(
        "--debug",
        action="store_true",
        help="print each generation step and full tracebacks",
    )
    return parser


def parse_config(argv: Sequence[str] | None = None) -> Config:
    """Parse command-line arguments into a Config.

    argparse exits by itself (SystemExit) after printing the usage when
    arguments are invalid. That is a clean exit, not a crash: do not
    swallow it in a broad except.

    Args:
        argv: Arguments without the program name; None means sys.argv.

    Returns:
        The frozen configuration.
    """
    parser = build_parser()
    args = parser.parse_args(argv)
    return Config(
        functions_path=args.functions_definition,
        input_path=args.input,
        output_path=args.output,
        debug=args.debug,
    )
