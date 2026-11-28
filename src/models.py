"""Pydantic models of the input and output files."""

from typing import Literal, TypeAlias

from pydantic import BaseModel, ConfigDict

ParamType: TypeAlias = Literal["number", "integer", "string", "boolean"]
"""Parameter types the grammar can generate (see constraints/grammar.py)."""

SUPPORTED_TYPES: frozenset[str] = frozenset(
    {"number", "integer", "string", "boolean"}
)
"""Runtime twin of ParamType, used to filter the definitions file."""

ArgValue: TypeAlias = bool | int | float | str
"""Python value of one generated argument."""


class ParameterSpec(BaseModel):
    """Type declaration of one parameter, or of a return value.

    Unknown extra keys (for instance a per-parameter "description") are
    tolerated and ignored. The type is kept as written: a parameter with
    a type outside SUPPORTED_TYPES makes its function unusable, and the
    loader skips that function with a warning instead of rejecting the
    whole file.

    Attributes:
        type: Declared JSON type, e.g. "number".
    """

    model_config = ConfigDict(frozen=True)

    type: str


class FunctionDefinition(BaseModel):
    """One callable function, as declared in the definitions file.

    Attributes:
        name: Unique function name, e.g. "fn_add_numbers".
        description: Natural-language description shown to the model.
        parameters: Parameters in file order. This order is the order in
            which the arguments grammar emits the keys.
        returns: Declared return type, informative only.
    """

    model_config = ConfigDict(frozen=True)

    name: str
    description: str = ""
    parameters: dict[str, ParameterSpec]
    returns: ParameterSpec | None = None

    def unsupported_parameters(self) -> list[str]:
        """Return the parameters whose type the grammar cannot generate."""
        return [
            name
            for name, spec in self.parameters.items()
            if spec.type not in SUPPORTED_TYPES
        ]


class PromptItem(BaseModel):
    """One entry of the prompts file.

    Attributes:
        prompt: The natural-language request, copied verbatim to the
            output.
    """

    model_config = ConfigDict(frozen=True)

    prompt: str


class FunctionCallResult(BaseModel):
    """One entry of the output file: exactly these three keys.

    Attributes:
        prompt: The original request, unchanged.
        name: Name of the chosen function.
        parameters: One typed value per declared parameter.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    prompt: str
    name: str
    parameters: dict[str, ArgValue]
