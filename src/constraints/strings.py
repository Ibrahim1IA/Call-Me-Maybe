"""JSON strings, with escapes."""

from collections.abc import Hashable
from typing import Literal, TypeAlias

from .base import Piece

StringPhase: TypeAlias = Literal[
    "before_open",
    "inside",
    "after_backslash",
    "unicode_escape",
    "closed",
]
"""Suggested states of the string automaton: adapt them to your design."""


class StringPiece(Piece):
    """A JSON string value, opening and closing quotes included.

    Rules to encode: opening quote; any character except an unescaped
    quote, an unescaped backslash or a control character (raw newline
    included); the escapes defined by RFC 8259, including four hex
    digits after "u"; closing quote. An escape may be cut between two
    tokens: the phase must remember it.

    Attributes:
        max_chars: Length bound on the content, from Limits.
        phase: Current state of the automaton.
        length: Content characters consumed so far.
        hex_digits: Hex digits read in the current unicode escape.
    """

    max_chars: int
    phase: StringPhase = "before_open"
    length: int = 0
    hex_digits: int = 0

    def advance(self, char: str) -> "Piece | None":
        """Apply one transition; at max_chars, only allow closing."""
        raise NotImplementedError

    def is_complete(self) -> bool:
        """Return True once the closing quote is consumed."""
        raise NotImplementedError

    def forced_text(self) -> str | None:
        """Return the opening quote before it, else None."""
        raise NotImplementedError

    def closing_text(self) -> str:
        """Finish any pending escape, then close the quote."""
        raise NotImplementedError

    def cache_key(self) -> Hashable:
        """Return the phase, plus length only when close to max_chars."""
        raise NotImplementedError
