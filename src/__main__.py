"""Entry point.

Usage:
    uv run python -m src [--functions_definition FILE] [--input FILE]
                         [--output FILE]
"""

import sys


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
    raise NotImplementedError


if __name__ == "__main__":
    sys.exit(main())
