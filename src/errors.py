"""Project exception hierarchy."""


class CallMeMaybeError(Exception):
    """Base exception for all expected errors in this project."""


class InputFileError(CallMeMaybeError):
    """Raised when an input file is missing, unreadable, or invalid."""


class ModelLoadError(CallMeMaybeError):
    """Raised when the model or its vocabulary cannot be loaded."""


class GenerationError(CallMeMaybeError):
    """Raised when constrained generation fails for a prompt."""


class OutputWriteError(CallMeMaybeError):
    """Raised when the output JSON file cannot be written."""
