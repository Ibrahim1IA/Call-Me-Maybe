"""Sequence grammar, type registry, and the two pipeline grammars.

Adding a type = one new piece in pieces.py, one branch in
build_value_piece and in convert_value, and its name in
models.SUPPORTED_TYPES.
"""

import json
import math
from collections.abc import Sequence

from pydantic import BaseModel, ConfigDict

from ..config import Limits
from ..errors import GenerationError, GrammarError
from ..models import ArgValue, FunctionDefinition
from .pieces import (
    BooleanPiece,
    FixedText,
    NameChoice,
    NumberPiece,
    Piece,
    StringPiece,
)


class SequenceGrammar(BaseModel):
    """Pieces consumed in order; the grammar of one whole generation.

    Example, arguments of fn_add_numbers: FixedText('{"a":'),
    FixedText(' ', unforced), NumberPiece, FixedText(', "b":'),
    FixedText(' ', unforced), NumberPiece, FixedText('}').
    Since every piece is bounded, the whole grammar is finite: any
    generation that follows it ends on its own.

    Attributes:
        pieces: The pieces in order; pieces[index] holds the current
            state, the pieces after it are still in their initial state.
        index: Position of the current piece.
    """

    model_config = ConfigDict(frozen=True)

    pieces: tuple[Piece, ...]
    index: int = 0

    def advance_char(self, char: str) -> "SequenceGrammar | None":
        """Consume one character.

        Try the current piece first. If it refuses char and is complete,
        move to the next piece and try there. This is what lets a single
        token close a value and start the next segment, as in '4,'.

        Args:
            char: A single character.

        Returns:
            The new grammar, or None if char is refused.
        """
        if len(char) != 1:
            return None
        index = self.index
        pieces = list(self.pieces)
        while index < len(pieces):
            next_piece = pieces[index].advance(char)
            if next_piece is not None:
                pieces[index] = next_piece
                return self.model_copy(
                    update={"pieces": tuple(pieces), "index": index}
                )
            if not pieces[index].is_complete():
                return None
            index += 1
        return None

    def advance_text(self, text: str) -> "SequenceGrammar | None":
        """Consume a whole token's text, character by character.

        Args:
            text: The text of one token (or of a forced segment).

        Returns:
            The new grammar, or None as soon as a character is refused.
        """
        current = self
        for char in text:
            next_grammar = current.advance_char(char)
            if next_grammar is None:
                return None
            current = next_grammar
        return current

    def is_complete(self) -> bool:
        """Return True when the last piece is complete."""
        return (
            bool(self.pieces)
            and self.index == len(self.pieces) - 1
            and self.pieces[-1].is_complete()
        )

    def forced_text(self) -> str | None:
        """Return the next forced text, skipping finished pieces.

        A completed FixedText must hand over to the next piece: after
        '{"s":', the next segment decides what is forced. A completed
        NumberPiece must not: '1' can still become '16', so the model
        keeps that choice until the piece can no longer be extended
        (max_length() == 0).
        """
        index = self.index
        while index < len(self.pieces):
            piece = self.pieces[index]
            if piece.is_complete() and piece.max_length() == 0:
                index += 1
                continue
            return piece.forced_text()
        return None

    def max_length(self) -> int:
        """Return the longest text the grammar can still accept.

        The sum of max_length over the current piece and the ones after
        it. Every token adds at least one character, so this also bounds
        the number of generation steps.
        """
        return sum(
            piece.max_length() for piece in self.pieces[self.index:]
        )


def build_value_piece(param_type: str, limits: Limits) -> Piece:
    """Return the initial piece for one value of this type.

    Args:
        param_type: Declared type of the parameter.
        limits: Length bounds.

    Returns:
        A fresh piece.

    Raises:
        GrammarError: The type is not supported.
    """
    if param_type == "number":
        return NumberPiece(max_chars=limits.max_number_chars)
    if param_type == "integer":
        return NumberPiece(
            integer_only=True, max_chars=limits.max_number_chars
        )
    if param_type == "string":
        return StringPiece(max_chars=limits.max_string_chars)
    if param_type == "boolean":
        return BooleanPiece()
    raise GrammarError(f"unsupported parameter type: {param_type}")


def convert_value(value: object, param_type: str) -> ArgValue:
    """Convert one parsed JSON value to the Python type of its schema.

    number gives a float (a JSON 2 becomes 2.0), integer an int, boolean
    a bool, string a str. Careful: bool is a subclass of int in Python.
    A mismatch cannot happen if the grammar is right, so it is a bug.
    A non-finite number (inf) is refused too: JSON cannot represent it.
    NumberPiece bounds the exponent so that it cannot occur either.

    Args:
        value: One value from the parsed arguments object.
        param_type: Declared type of the parameter.

    Returns:
        The typed value.

    Raises:
        GenerationError: value does not match param_type.
    """
    if param_type == "number":
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise GenerationError(
                f"expected number, got {type(value).__name__}"
            )
        number = float(value)
        if not math.isfinite(number):
            raise GenerationError(f"number out of range: {value!r}")
        return number
    if param_type == "integer":
        if isinstance(value, bool) or not isinstance(value, int):
            raise GenerationError(
                f"expected integer, got {type(value).__name__}"
            )
        return value
    if param_type == "boolean":
        if not isinstance(value, bool):
            raise GenerationError(
                f"expected boolean, got {type(value).__name__}"
            )
        return value
    if param_type == "string":
        if not isinstance(value, str):
            raise GenerationError(
                f"expected string, got {type(value).__name__}"
            )
        return value
    raise GenerationError(
        f"unsupported parameter type: {param_type}"
    )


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
    names = tuple(sorted(function.name for function in functions))
    if not names:
        raise GrammarError(
            "cannot build a selection grammar without functions"
        )
    return SequenceGrammar(
        pieces=(NameChoice(names=names), FixedText(text='"'))
    )


def build_arguments_grammar(
    function: FunctionDefinition, limits: Limits
) -> SequenceGrammar:
    """Grammar of generation 2: the arguments object of one function.

    Keys in schema order, JSON-escaped, with canonical spacing:
    '{"a":', ' ', value, ', "b":', ' ', value, '}'. No parameter gives
    '{}'. Keys are forced. The space after a colon is mandatory but
    written by the model, so that it can merge with the start of the
    value (' -', ' "', ' "*') as in naturally tokenized JSON.

    Args:
        function: The chosen function.
        limits: Length bounds of the values.

    Returns:
        The grammar, in its initial state.
    """
    if not function.parameters:
        return SequenceGrammar(pieces=(FixedText(text="{}"),))
    pieces: list[Piece] = []
    for index, (name, spec) in enumerate(function.parameters.items()):
        separator = ", " if index else "{"
        key = separator + json.dumps(name, ensure_ascii=False) + ":"
        pieces.append(FixedText(text=key))
        # The space is left to the model: the tokenizer merges it with
        # what follows (': -3' is ':', ' -', '3'; ': "*"' is ':', ' "*',
        # '"'). Forcing it alone leaves the model after an isolated ' '
        # token, where it drops a minus sign or spells "asterisk".
        pieces.append(FixedText(text=" ", forced=False))
        pieces.append(build_value_piece(spec.type, limits))
    pieces.append(FixedText(text="}"))
    return SequenceGrammar(pieces=tuple(pieces))


def parse_arguments(
    text: str, function: FunctionDefinition
) -> dict[str, ArgValue]:
    """Parse a generated arguments object into typed values.

    Parse the whole object once with the json module, then convert each
    value with convert_value, following the schema types.

    Args:
        text: The complete generated object.
        function: The function whose schema drove the generation.

    Returns:
        One value per parameter, in schema order.

    Raises:
        GenerationError: text does not parse (this would be a bug).
    """
    try:
        value = json.loads(text)
    except json.JSONDecodeError as error:
        raise GenerationError(
            f"generated arguments are not valid JSON: {error}"
        ) from error
    if not isinstance(value, dict):
        raise GenerationError(
            "generated arguments are not a JSON object"
        )
    if set(value) != set(function.parameters):
        raise GenerationError(
            "generated argument keys do not match the function schema"
        )
    return {
        name: convert_value(value[name], spec.type)
        for name, spec in function.parameters.items()
    }
