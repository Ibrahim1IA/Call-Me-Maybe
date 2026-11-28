"""Pydantic models of the input and output files."""

from typing import Literal, TypeAlias

from pydantic import BaseModel, ConfigDict

ParamType: TypeAlias = Literal["number", "integer", "string", "boolean"]
"""Closed set of supported types; extend it in constraints/grammar.py."""

ArgValue: TypeAlias = bool | int | float | str
"""Python value of one generated argument."""


class ParameterSpec(BaseModel):
    """Type declaration of one parameter, or of a return value.

    Decide, then document: tolerate unknown extra keys (for instance a
    "description") or forbid them.

    Attributes:
        type: One of the supported types; anything else fails validation.
    """

    model_config = ConfigDict(frozen=True)

    type: ParamType


class FunctionDefinition(BaseModel):
    """One callable function, as declared in the definitions file.

    Attributes:
        name: Unique function name, e.g. "fn_add_numbers".
        description: Natural-language description shown to the model.
        parameters: Parameters in file order. This order is the order in
            which the arguments grammar emits the keys.
        returns: Declared return type.
    """

    model_config = ConfigDict(frozen=True)

    name: str
    description: str
    parameters: dict[str, ParameterSpec]
    returns: ParameterSpec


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
