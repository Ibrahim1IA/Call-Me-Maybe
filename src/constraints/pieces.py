"""Grammar pieces: one immutable automaton per kind of text."""

from typing import Literal, TypeAlias

from pydantic import BaseModel, ConfigDict

BOOLEAN_LITERALS: tuple[str, ...] = ("true", "false")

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
"""States of the number automaton, after the json.org number diagram."""


class Piece(BaseModel):
    """One immutable grammar piece, together with its current state.

    A piece is both the rule ("a JSON number of at most N characters")
    and the position inside it ("after '-4.'"). Every transition returns
    a new piece and nothing is ever mutated, so a rejected trial can
    never corrupt the current state.

    Pieces read text one character at a time, never whole tokens: a
    token boundary is not a grammar boundary.
    """

    model_config = ConfigDict(frozen=True)

    def advance(self, char: str) -> "Piece | None":
        """Consume one character.

        Args:
            char: A single character.

        Returns:
            The new piece, or None if char cannot extend a valid prefix.
        """
        raise NotImplementedError

    def is_complete(self) -> bool:
        """Return True if the text consumed so far is a whole value.

        Example for a number: True after "4", False after "4." or "-".
        """
        raise NotImplementedError

    def forced_text(self) -> str | None:
        """Return the text that must come next, when there is no choice.

        Returns:
            The rest of a fixed segment, or the rest of the only
            remaining candidate name; None as soon as a choice exists.
        """
        raise NotImplementedError

    def max_length(self) -> int:
        """Return the longest text this piece can still accept.

        Derived from the bounds alone, never from advance: it is what
        lets the generator detect a piece that ignores its bound.
        """
        raise NotImplementedError


class FixedText(Piece):
    """A segment the model has no choice about, e.g. '{"a":' or '}'.

    A forced segment is appended without calling the model. An unforced
    one is still mandatory, but the model writes it: this lets the
    space after a key merge with the start of the value in a single
    token, as the tokenizer does in natural text (': -3' is ':', ' -',
    '3'; forcing the space alone leaves the model after an isolated ' '
    token, where it drops the minus sign).

    Attributes:
        text: The whole segment, never empty.
        forced: False to let the model write the segment.
        position: Number of characters of text already consumed.
    """

    text: str
    forced: bool = True
    position: int = 0

    def advance(self, char: str) -> "Piece | None":
        """Accept char only if it is the next character of text."""
        if self.is_complete() or self.text[self.position] != char:
            return None
        return self.model_copy(update={"position": self.position + 1})

    def is_complete(self) -> bool:
        """Return True once the whole segment is consumed."""
        return self.position == len(self.text)

    def forced_text(self) -> str | None:
        """Return the rest of the segment; None when complete or unforced."""
        if not self.forced:
            return None
        return self.text[self.position:] or None

    def max_length(self) -> int:
        """Return len(text) - position."""
        return len(self.text) - self.position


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

    def candidates(self) -> list[str]:
        """Return the names that start with typed."""
        return [name for name in self.names if name.startswith(self.typed)]

    def advance(self, char: str) -> "Piece | None":
        """Accept char if typed + char is a prefix of some candidate."""
        if len(char) != 1:
            return None
        candidate = self.typed + char
        if not any(name.startswith(candidate) for name in self.names):
            return None
        return self.model_copy(update={"typed": candidate})

    def is_complete(self) -> bool:
        """Return True if typed is a whole candidate

        A complete name may still be extended when it is a prefix of
        another candidate: the next piece (the closing quote) decides.
        """
        return self.typed in self.names

    def forced_text(self) -> str | None:
        """Return the rest of the name if one candidate only remains.

        Forcing the common prefix of several candidates would skip a
        real choice and change the tokenization seen by the model.
        """
        candidates = self.candidates()
        if len(candidates) != 1:
            return None
        return candidates[0][len(self.typed):] or None

    def max_length(self) -> int:
        """Return the longest candidate's length minus len(typed)."""
        longest = max((len(name) for name in self.candidates()), default=0)
        return longest - len(self.typed)


class BooleanPiece(Piece):
    """The literal true or false.

    Attributes:
        typed: Characters consumed so far; a prefix of "true" or "false".
    """

    typed: str = ""

    def advance(self, char: str) -> "Piece | None":
        """Accept char if typed + char prefixes "true" or "false"."""
        if len(char) != 1:
            return None
        candidate = self.typed + char
        if not any(
            literal.startswith(candidate) for literal in BOOLEAN_LITERALS
        ):
            return None
        return self.model_copy(update={"typed": candidate})

    def is_complete(self) -> bool:
        """Return True once a whole literal is typed."""
        return self.typed in BOOLEAN_LITERALS

    def forced_text(self) -> str | None:
        """Return the rest of the literal once the first letter is set."""
        if self.is_complete():
            return None
        matches = [
            literal
            for literal in BOOLEAN_LITERALS
            if literal.startswith(self.typed)
        ]
        if len(matches) != 1:
            return None
        return matches[0][len(self.typed):]

    def max_length(self) -> int:
        """Return 5 - len(typed)."""
        if self.is_complete():
            return 0
        return max(map(len, BOOLEAN_LITERALS)) - len(self.typed)


NONZERO_DIGITS = frozenset("123456789")

NUMBER_TRANSITIONS: dict[tuple[NumberPhase, str], NumberPhase] = {
    ("start", "-"): "minus",
    ("start", "0"): "zero",
    ("start", "1-9"): "int_digits",
    ("minus", "0"): "zero",
    ("minus", "1-9"): "int_digits",
    ("zero", "."): "dot",
    ("zero", "e"): "exp",
    ("int_digits", "0"): "int_digits",
    ("int_digits", "1-9"): "int_digits",
    ("int_digits", "."): "dot",
    ("int_digits", "e"): "exp",
    ("dot", "0"): "frac_digits",
    ("dot", "1-9"): "frac_digits",
    ("frac_digits", "0"): "frac_digits",
    ("frac_digits", "1-9"): "frac_digits",
    ("frac_digits", "e"): "exp",
    ("exp", "+"): "exp_sign",
    ("exp", "-"): "exp_sign",
    ("exp", "0"): "exp_digits",
    ("exp", "1-9"): "exp_digits",
    ("exp_sign", "0"): "exp_digits",
    ("exp_sign", "1-9"): "exp_digits",
    ("exp_digits", "0"): "exp_digits",
    ("exp_digits", "1-9"): "exp_digits",
}
"""The json.org number diagram, one line per arrow. Characters are
grouped into classes (see number_char_class); a missing pair means the
character is refused."""

COMPLETE_NUMBER_PHASES: frozenset[NumberPhase] = frozenset(
    {"zero", "int_digits", "frac_digits", "exp_digits"}
)
"""Phases that end on a digit: the number may stop there."""

INTEGER_ONLY_REFUSED = frozenset({".", "e"})
"""Character classes refused by the integer type."""

MAX_EXPONENT_DIGITS = 2
"""Longest exponent. With at most 32 characters of mantissa, an exponent
below 100 keeps every number far from the float64 limit (about 1.8e308),
so a generated number can never become inf."""


def number_char_class(char: str) -> str | None:
    """Return the class of char in NUMBER_TRANSITIONS, or None.

    Args:
        char: A single character.

    Returns:
        "0", "1-9", "e" (for e and E), "-", "+", "." or None.
    """
    if char == "0":
        return "0"
    if char in NONZERO_DIGITS:
        return "1-9"
    if char in ("e", "E"):
        return "e"
    if char in ("-", "+", "."):
        return char
    return None


class NumberPiece(Piece):
    """A JSON number (RFC 8259), or an integer when integer_only is True.

    Optional minus; "0" alone or a non-zero digit followed by digits (no
    leading zeros); optional fraction; optional exponent of at most
    MAX_EXPONENT_DIGITS digits. A number has no closing delimiter: the
    next piece's first character ends it.

    The bound makes the piece finite: any character after which the
    number could no longer be completed within max_chars is refused, so
    the piece can never get stuck in an incomplete state such as "4.".

    Attributes:
        integer_only: True for the "integer" type: no fraction, no
            exponent.
        max_chars: Length bound, from Limits.
        phase: Current state of the automaton.
        length: Characters consumed so far.
        exponent_digits: Digits consumed in the exponent.
    """

    integer_only: bool = False
    max_chars: int
    phase: NumberPhase = "start"
    length: int = 0
    exponent_digits: int = 0

    def advance(self, char: str) -> "Piece | None":
        """Apply one transition, within the length bound."""
        char_class = number_char_class(char)
        if char_class is None:
            return None
        if self.integer_only and char_class in INTEGER_ONLY_REFUSED:
            return None
        phase = NUMBER_TRANSITIONS.get((self.phase, char_class))
        if phase is None:
            return None
        exponent_digits = self.exponent_digits
        if phase == "exp_digits":
            exponent_digits += 1
            if exponent_digits > MAX_EXPONENT_DIGITS:
                return None

        still_needed = 0 if phase in COMPLETE_NUMBER_PHASES else 1
        if self.length + 1 + still_needed > self.max_chars:
            return None
        return self.model_copy(
            update={
                "phase": phase,
                "length": self.length + 1,
                "exponent_digits": exponent_digits,
            }
        )

    def is_complete(self) -> bool:
        """Return True in phases that end on a digit."""
        return self.phase in COMPLETE_NUMBER_PHASES

    def forced_text(self) -> str | None:
        """Return None: a number always leaves a choice."""
        return None

    def max_length(self) -> int:
        """Return max_chars - length, or 0 once nothing can follow."""
        if (
            self.phase == "exp_digits"
            and self.exponent_digits >= MAX_EXPONENT_DIGITS
        ):
            return 0
        return self.max_chars - self.length


SIMPLE_ESCAPES = frozenset('"\\/bfnrt')
"""Characters allowed right after a backslash, "u" aside."""

HEX_DIGITS = frozenset("0123456789abcdefABCDEF")

UNICODE_ESCAPE_LENGTH = 6
"""Written length of a unicode escape: backslash, "u", four hex digits."""

StringPhase: TypeAlias = Literal[
    "before_open",
    "inside",
    "after_backslash",
    "unicode_escape",
    "closed",
]
"""States of the string automaton (RFC 8259 strings)."""


class StringPiece(Piece):
    """A JSON string value, opening and closing quotes included.

    Opening quote; any character except an unescaped quote, an
    unescaped backslash or a control character (raw newline included);
    the escapes defined by RFC 8259, including four hex digits after
    "u"; closing quote. An escape may be cut between two tokens: the
    phase remembers it.

    The bound makes the piece finite: once max_chars content characters
    are written (and no escape is pending), only the closing quote is
    accepted. Characters are counted as written, escapes included
    ("\\n" is two), and an escape that cannot finish within the bound
    is never started.

    Attributes:
        max_chars: Length bound on the content, from Limits.
        phase: Current state of the automaton.
        length: Content characters consumed so far, as written.
        hex_digits: Hex digits read in the current unicode escape.
    """

    max_chars: int
    phase: StringPhase = "before_open"
    length: int = 0
    hex_digits: int = 0

    def advance(self, char: str) -> "Piece | None":
        """Apply one transition, within the length bound."""
        if self.is_complete():
            return None
        if len(char) != 1:
            return None
        if self.phase == "before_open":
            if char != '"':
                return None
            return self.model_copy(update={"phase": "inside"})
        if self.phase == "inside":
            return self._advance_inside(char)
        if self.phase == "after_backslash":
            return self._advance_after_backslash(char)
        if self.phase == "unicode_escape":
            return self._advance_unicode_escape(char)
        return None

    def _advance_inside(self, char: str) -> "Piece | None":
        """Content character, start of an escape, or closing quote."""
        if char == '"':
            return self.model_copy(update={"phase": "closed"})
        if self.length >= self.max_chars or ord(char) < 0x20:
            return None
        if char == '\\':
            if self.length + 2 > self.max_chars:
                return None
            return self.model_copy(
                update={"phase": "after_backslash", "length": self.length + 1}
            )
        return self.model_copy(update={"length": self.length + 1})

    def _advance_after_backslash(self, char: str) -> "Piece | None":
        """Second character of an escape."""
        if char == 'u':
            # length already counts the backslash.
            if self.length - 1 + UNICODE_ESCAPE_LENGTH > self.max_chars:
                return None
            return self.model_copy(
                update={
                    "phase": "unicode_escape",
                    "length": self.length + 1,
                    "hex_digits": 0
                }
            )
        if char not in SIMPLE_ESCAPES:
            return None
        return self.model_copy(
            update={"phase": "inside", "length": self.length + 1}
        )

    def _advance_unicode_escape(self, char: str) -> "Piece | None":
        """One of the four hex digits after "\\u"."""
        if char not in HEX_DIGITS:
            return None
        if self.hex_digits == 3:
            return self.model_copy(
                update={
                    "phase": "inside",
                    "length": self.length + 1,
                    "hex_digits": 0
                }
            )
        return self.model_copy(
            update={
                "length": self.length + 1,
                "hex_digits": self.hex_digits + 1
            }
        )

    def is_complete(self) -> bool:
        """Return True once the closing quote is consumed."""
        return self.phase == "closed"

    def forced_text(self) -> str | None:
        """Return the opening quote before it, or the closing quote at
        the bound; None otherwise."""
        if self.phase == "before_open":
            return '"'
        if self.phase == "inside" and self.length >= self.max_chars:
            return '"'
        return None

    def max_length(self) -> int:
        """Return what is left of max_chars, plus the quotes."""
        if self.phase == "before_open":
            return self.max_chars + 2
        if self.phase == "closed":
            return 0
        return self.max_chars - self.length + 1
