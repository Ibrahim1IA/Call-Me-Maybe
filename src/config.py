"""Runtime configuration: paths, model name and generation bounds."""

from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field

DEFAULT_FUNCTIONS_PATH = Path("data/input/functions_definition.json")
DEFAULT_INPUT_PATH = Path("data/input/function_calling_tests.json")
DEFAULT_OUTPUT_PATH = Path("data/output/function_calling_results.json")
DEFAULT_MODEL_NAME = "Qwen/Qwen3-0.6B"


class Limits(BaseModel):
    """Upper bounds that keep every generation finite.

    The default values are placeholders: tune them with measurements.

    Attributes:
        max_string_chars: Longest string value, quotes excluded.
        max_number_chars: Longest number literal, sign included.
        max_new_tokens: Token budget of one generation, forced tokens
            included. When it is reached, the generator switches to
            forced closing.
    """

    model_config = ConfigDict(frozen=True)

    max_string_chars: int = Field(default=256, gt=0)
    max_number_chars: int = Field(default=32, gt=0)
    max_new_tokens: int = Field(default=160, gt=0)


class Config(BaseModel):
    """Everything the program needs to run, built by src.cli.

    Attributes:
        functions_path: Path of the function definitions file.
        input_path: Path of the prompts file.
        output_path: Path of the results file to write.
        model_name: Model identifier passed to the SDK.
        limits: Generation bounds.
        debug: Print generation traces and full tracebacks.
    """

    model_config = ConfigDict(frozen=True)

    functions_path: Path = DEFAULT_FUNCTIONS_PATH
    input_path: Path = DEFAULT_INPUT_PATH
    output_path: Path = DEFAULT_OUTPUT_PATH
    model_name: str = DEFAULT_MODEL_NAME
    limits: Limits = Field(default_factory=Limits)
    debug: bool = False
