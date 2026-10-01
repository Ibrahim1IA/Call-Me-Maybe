"""A grammar made of pieces consumed one after the other."""

from collections.abc import Hashable

from pydantic import BaseModel, ConfigDict

from .base import Piece


class SequenceGrammar(BaseModel):
    """Pieces consumed in order; the grammar of one whole generation.

    Example, arguments of fn_add_numbers: FixedText('{"a": '),
    NumberPiece, FixedText(', "b": '), NumberPiece, FixedText('}').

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
        raise NotImplementedError

    def advance_text(self, text: str) -> "SequenceGrammar | None":
        """Consume a whole token's text, character by character.

        Args:
            text: The text of one token (or of a forced segment).

        Returns:
            The new grammar, or None as soon as a character is refused.
        """
        raise NotImplementedError

    def is_complete(self) -> bool:
        """Return True when the last piece is complete."""
        raise NotImplementedError

    def forced_text(self) -> str | None:
        """Return the current piece's forced text, if any."""
        raise NotImplementedError

    def closing_text(self) -> str:
        """Return the shortest text that completes every piece left."""
        raise NotImplementedError

    def cache_key(self) -> Hashable:
        """Return the index and the current piece's cache key."""
        raise NotImplementedError
