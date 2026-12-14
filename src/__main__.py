"""CLI entry point for call-me-maybe.

Usage:
    uv run python -m src [--functions_definition FILE] [--input FILE]
                         [--output FILE] [--debug]
"""

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path

from .errors import CallMeMaybeError
from .models import (
    Config,
    DEFAULT_FUNCTIONS_PATH,
    DEFAULT_INPUT_PATH,
    DEFAULT_OUTPUT_PATH,
)


def build_parser() -> argparse.ArgumentParser:
    """Create the CLI argument parser."""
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
    """Parse CLI arguments into a validated Config object."""
    args = build_parser().parse_args(argv)
    return Config(
        functions_path=args.functions_definition,
        input_path=args.input,
        output_path=args.output,
        debug=args.debug,
    )


def main(argv: list[str] | None = None) -> int:
    """Run the pipeline and return the process exit code."""
    debug = False
    try:
        from .io_files import (
            load_function_definitions,
            load_prompts,
            write_results,
        )
        from .pipeline import FunctionCallingPipeline

        config = parse_config(argv)
        debug = config.debug
        functions = load_function_definitions(config.functions_path)
        prompts = load_prompts(config.input_path)

        pipeline = FunctionCallingPipeline.build(config, functions)
        report = pipeline.run(prompts)
        write_results(config.output_path, report.results)

        print(
            f"Loaded {len(functions)} function(s) and {len(prompts)} "
            f"prompt(s); wrote {len(report.results)} result(s) to "
            f"{config.output_path}"
        )
        if report.failures:
            print(
                f"  {len(report.failures)} prompt(s) failed.",
                file=sys.stderr,
            )
        print(
            f"  Model calls: {report.model_calls}, "
            f"elapsed: {report.elapsed_seconds:.2f}s"
        )
    except CallMeMaybeError as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("\nInterrupted by user.", file=sys.stderr)
        return 130
    except Exception as error:
        print(
            f"Unexpected error: {type(error).__name__}: {error}",
            file=sys.stderr,
        )
        if debug:
            import traceback

            traceback.print_exc()
        else:
            print("Run again with --debug for details.", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
