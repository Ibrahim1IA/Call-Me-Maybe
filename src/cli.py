"""Command-line interface."""

import argparse
from collections.abc import Sequence

from .config import Config


def build_parser() -> argparse.ArgumentParser:
    """Build the argument parser.

    Options, with the exact names required by the subject:
    --functions_definition, --input and --output, each defaulting to the
    matching DEFAULT_* constant of src.config. A --debug flag is a useful
    extra.

    Returns:
        The configured parser.
    """
    raise NotImplementedError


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
    raise NotImplementedError
