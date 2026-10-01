"""The two grammars of the pipeline: selection, then arguments."""

from collections.abc import Sequence

from ..config import Limits
from ..models import ArgValue, FunctionDefinition
from .sequence import SequenceGrammar


def build_selection_grammar(
    functions: Sequence[FunctionDefinition],
) -> SequenceGrammar:
    """Grammar of generation 1: one function name, then a closing quote.

    The selection context ends with the opening quote of the name.

    Args:
        functions: All available functions.

    Returns:
        NameChoice over every name, followed by FixedText('"').

    Raises:
        GrammarError: No function to choose from.
    """
    raise NotImplementedError


def build_arguments_grammar(
    function: FunctionDefinition, limits: Limits
) -> SequenceGrammar:
    """Grammar of generation 2: the arguments object of one function.

    Keys in schema order, JSON-escaped, with canonical spacing:
    '{"a": ', value, ', "b": ', value, '}'. No parameter gives '{}'.
    Merge consecutive fixed segments into one FixedText.

    Args:
        function: The chosen function.
        limits: Length bounds of the values.

    Returns:
        The grammar, in its initial state.
    """
    raise NotImplementedError


def parse_arguments(
    text: str, function: FunctionDefinition
) -> dict[str, ArgValue]:
    """Parse a generated arguments object into typed values.

    Args:
        text: The complete generated object.
        function: The function whose schema drove the generation.

    Returns:
        One value per parameter, converted with registry.parse_value.

    Raises:
        GenerationError: text does not parse (this would be a bug).
    """
    raise NotImplementedError
