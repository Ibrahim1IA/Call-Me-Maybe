"""JSON booleans."""

from collections.abc import Hashable

from .base import Piece


class BooleanPiece(Piece):
    """The literal true or false.

    Attributes:
        typed: Characters consumed so far; a prefix of "true" or "false".
    """

    typed: str = ""

    def advance(self, char: str) -> "Piece | None":
        """Accept char if typed + char prefixes "true" or "false"."""
        raise NotImplementedError

    def is_complete(self) -> bool:
        """Return True once a whole literal is typed."""
        raise NotImplementedError

    def forced_text(self) -> str | None:
        """Return the rest of the literal once the first letter is set."""
        raise NotImplementedError

    def closing_text(self) -> str:
        """Return the rest of the literal (pick one if nothing typed)."""
        raise NotImplementedError

    def cache_key(self) -> Hashable:
        """Return typed."""
        raise NotImplementedError
