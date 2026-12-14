"""Pydantic models for configuration, input files, and output results."""

from pathlib import Path
from typing import TypeAlias
from pydantic import BaseModel, ConfigDict, Field, field_validator
import keyword

DEFAULT_FUNCTIONS_PATH = Path("data/input/functions_definition.json")
DEFAULT_INPUT_PATH = Path("data/input/function_calling_tests.json")
DEFAULT_OUTPUT_PATH = Path("data/output/function_calls.json")
DEFAULT_MODEL_NAME = "Qwen/Qwen3-0.6B"

SUPPORTED_TYPES: frozenset[str] = frozenset(
    {"number", "integer", "string", "boolean"}
)
ArgValue: TypeAlias = bool | int | float | str


class Config(BaseModel):
    """Runtime CLI configuration."""

    model_config = ConfigDict(frozen=True)

    functions_path: Path = DEFAULT_FUNCTIONS_PATH
    input_path: Path = DEFAULT_INPUT_PATH
    output_path: Path = DEFAULT_OUTPUT_PATH
    model_name: str = DEFAULT_MODEL_NAME
    debug: bool = False


class ParameterSpec(BaseModel):
    """Type declaration of one function parameter."""

    model_config = ConfigDict(frozen=True)

    type: str


class FunctionDefinition(BaseModel):
    """One callable function from functions_definition.json."""

    model_config = ConfigDict(frozen=True)

    name: str
    description: str = ""
    parameters: dict[str, ParameterSpec] = Field(default_factory=dict)
    returns: ParameterSpec | None = None

    @field_validator("name")
    @classmethod
    def _validate_name(cls, value: str) -> str:
        """Ensure the function name is not blank."""
        if not value.isidentifier() or keyword.iskeyword(value):
            raise ValueError(f"Invalid function name ({value})")
        if not value.strip():
            raise ValueError("function name cannot be empty or whitespace")
        return value

    @field_validator("description")
    @classmethod
    def _validate_description(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("description must not be empty or whitespace")
        return value

    @field_validator("parameters")
    @classmethod
    def _validate_parameter_names(
        cls, value: dict[str, ParameterSpec]
    ) -> dict[str, ParameterSpec]:
        """Ensure every parameter key is a non-empty string."""
        for key in value:
            if not key.isidentifier() or keyword.iskeyword(key):
                raise ValueError(f"Invalid parameter name ({key})")
            if not key or not key.strip():
                raise ValueError("parameter name cannot be empty")
        return value

    def unsupported_parameters(self) -> list[str]:
        """Return parameter names whose type is not supported."""
        return [
            name
            for name, spec in self.parameters.items()
            if spec.type not in SUPPORTED_TYPES
        ]


class PromptItem(BaseModel):
    """One prompt entry from function_calling_tests.json."""

    model_config = ConfigDict(frozen=True)

    prompt: str


class FunctionCallResult(BaseModel):
    """One output entry written to function_calls.json."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    prompt: str
    name: str
    parameters: dict[str, ArgValue]
