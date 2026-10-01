"""Exception hierarchy of the project.

Exceptions must inherit from Exception: they are the only classes of the
project that are not pydantic models.
"""


class CallMeMaybeError(Exception):
    """Base class of every error raised on purpose by this project."""


class InputFileError(CallMeMaybeError):
    """An input file is missing, unreadable, invalid JSON or off-schema."""


class ModelLoadError(CallMeMaybeError):
    """The model or its vocabulary could not be loaded."""


class GrammarError(CallMeMaybeError):
    """A grammar cannot be built (unsupported type, invalid key, ...)."""


class GenerationError(CallMeMaybeError):
    """Constrained generation failed for one prompt."""


class OutputWriteError(CallMeMaybeError):
    """The output file could not be written."""
