"""Pieces with a closed set of possible texts."""

from collections.abc import Hashable

from .base import Piece


class FixedText(Piece):
    """A segment the model has no choice about, e.g. '{"a": ' or '}'.

    Attributes:
        text: The whole segment, never empty.
        position: Number of characters of text already consumed.
    """

    text: str
    position: int = 0

    def advance(self, char: str) -> "Piece | None":
        """Accept char only if it is the next character of text."""
        raise NotImplementedError

    def is_complete(self) -> bool:
        """Return True once the whole segment is consumed."""
        raise NotImplementedError

    def forced_text(self) -> str | None:
        """Return the rest of the segment (None when complete)."""
        raise NotImplementedError

    def closing_text(self) -> str:
        """Return the rest of the segment."""
        raise NotImplementedError

    def cache_key(self) -> Hashable:
        """Return the remaining text: that is all the mask depends on."""
        raise NotImplementedError


class NameChoice(Piece):
    """Exactly one name among a closed set: the function names.

    Works on characters, not tokens: names are not split by meaning.

    Attributes:
        names: Candidate names, sorted for determinism.
        typed: Characters consumed so far; always a prefix of at least
            one candidate.
    """

    names: tuple[str, ...]
    typed: str = ""

    def advance(self, char: str) -> "Piece | None":
        """Accept char if typed + char is a prefix of some candidate."""
        raise NotImplementedError

    def is_complete(self) -> bool:
        """Return True if typed is a whole candidate.

        A complete name may still be extended when it is a prefix of
        another candidate: the next piece (the closing quote) decides.
        """
        raise NotImplementedError

    def forced_text(self) -> str | None:
        """Return the rest of the name if one candidate only remains."""
        raise NotImplementedError

    def closing_text(self) -> str:
        """Return the shortest completion towards a candidate."""
        raise NotImplementedError

    def cache_key(self) -> Hashable:
        """Return typed (with the candidate set, if pieces are shared)."""
        raise NotImplementedError
