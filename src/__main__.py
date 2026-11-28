"""Entry point.

Usage:
    uv run python -m src [--functions_definition FILE] [--input FILE]
                         [--output FILE] [--debug]
"""

import sys

from src.errors import CallMeMaybeError


def main(argv: list[str] | None = None) -> int:
    """Run the whole program and return the process exit code.

    Order: parse the configuration, load both input files, build the
    pipeline (loads the model once), run it, write the results, print a
    summary (succeeded / failed prompts).

    This function is the single global safety net of the program:
    - CallMeMaybeError: print its message, return 1;
    - KeyboardInterrupt: print a short message, return 130;
    - any other Exception: generic message, full traceback only in debug
      mode, return 1.
    No traceback may reach the user otherwise.

    Args:
        argv: Command-line arguments without the program name; None means
            sys.argv[1:].

    Returns:
        The exit code: 0 on success.
    """
    debug = False
    try:
        # Imported here, inside the safety net: importing pydantic (and
        # torch, once the pipeline exists) takes long enough for a Ctrl+C
        # to land in it, and that must not print a raw traceback. Only
        # src.errors, which imports nothing, stays at module level: the
        # except clauses below need it.
        from src.config import parse_config
        from src.io_files import load_function_definitions, load_prompts
        from src.io_files import write_results
        from src.pipeline import FunctionCallingPipeline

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
    sys.exit(main())
