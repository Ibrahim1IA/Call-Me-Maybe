"""Mapping from schema types to grammar pieces and Python values.

Adding a type during the defense = one new piece class, plus one branch
in each function of this module.
"""

from ..config import Limits
from ..models import ArgValue, ParamType
from .base import Piece


def build_value_piece(param_type: ParamType, limits: Limits) -> Piece:
    """Return the initial piece for one value of this type.

    Args:
        param_type: Declared type of the parameter.
        limits: Length bounds.

    Returns:
        A fresh piece.

    Raises:
        GrammarError: The type is not supported.
    """
    raise NotImplementedError


def parse_value(raw: str, param_type: ParamType) -> ArgValue:
    """Turn the generated JSON text of one value into its Python value.

    Parse with the json module; it cannot fail if the grammar is right,
    so a failure is a bug: raise GenerationError. Then convert: number
    to float, integer to int, boolean to bool, string to str.

    Args:
        raw: JSON text of the value, e.g. '2' or '"hello"'.
        param_type: Declared type of the parameter.

    Returns:
        The typed value.

    Raises:
        GenerationError: raw is not a valid value of this type.
    """
    raise NotImplementedError
