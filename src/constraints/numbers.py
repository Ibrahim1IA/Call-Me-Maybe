"""JSON numbers (RFC 8259), and integers."""

from collections.abc import Hashable
from typing import Literal, TypeAlias

from .base import Piece

NumberPhase: TypeAlias = Literal[
    "start",
    "minus",
    "zero",
    "int_digits",
    "dot",
    "frac_digits",
    "exp",
    "exp_sign",
    "exp_digits",
]
"""Suggested states of the number automaton: adapt them to your design.
Draw the json.org diagram for numbers before writing any transition."""


class NumberPiece(Piece):
    """A JSON number, or an integer when integer_only is True.

    Rules to encode: optional minus; "0" alone or a non-zero digit
    followed by digits (no leading zeros); optional fraction; optional
    exponent. A number has no closing delimiter: the next piece's first
    character ends it.

    Attributes:
        integer_only: True for the "integer" type: no fraction, no
            exponent.
        max_chars: Length bound, from Limits.
        phase: Current state of the automaton.
        length: Characters consumed so far.
    """

    integer_only: bool = False
    max_chars: int
    phase: NumberPhase = "start"
    length: int = 0

    def advance(self, char: str) -> "Piece | None":
        """Apply one transition; refuse anything beyond max_chars."""
        raise NotImplementedError

    def is_complete(self) -> bool:
        """Return True in phases that end on a digit."""
        raise NotImplementedError

    def forced_text(self) -> str | None:
        """Return None: a number always leaves a choice."""
        raise NotImplementedError

    def closing_text(self) -> str:
        """Return "" if complete, else the shortest fix (e.g. "0")."""
        raise NotImplementedError

    def cache_key(self) -> Hashable:
        """Return the phase, plus length only when close to max_chars."""
        raise NotImplementedError
