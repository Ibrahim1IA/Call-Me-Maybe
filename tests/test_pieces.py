"""Unit tests of each grammar piece, without any model."""

from collections import deque

from src.constraints.pieces import (
    BooleanPiece,
    FixedText,
    NameChoice,
    NumberPiece,
    Piece,
    StringPiece,
)


def advance_text(piece: Piece, text: str) -> Piece | None:
    """Feed every character of text to piece, in order."""
    current: Piece | None = piece
    for char in text:
        if current is None:
            return None
        current = current.advance(char)
    return current


def reachable_states(start: Piece, alphabet: str) -> set[Piece]:
    """Return every state reachable from start using alphabet."""
    seen: set[Piece] = {start}
    queue: deque[Piece] = deque([start])
    while queue:
        piece = queue.popleft()
        for char in alphabet:
            next_piece = piece.advance(char)
            if next_piece is not None and next_piece not in seen:
                seen.add(next_piece)
                queue.append(next_piece)
    return seen


def test_number_accepts_valid_prefixes() -> None:
    """'-', '-4', '-4.', '-4.5e', '-4.5e+1' are accepted in turn."""
    for text in ("-", "-4", "-4.", "-4.5e", "-4.5e+1"):
        piece = advance_text(NumberPiece(max_chars=32), text)
        assert piece is not None, f"refused {text!r}"


def test_number_rejects_leading_zero() -> None:
    """'01' is refused at the second character."""
    piece = advance_text(NumberPiece(max_chars=32), "0")
    assert piece is not None
    assert piece.advance("1") is None


def test_number_complete_only_after_a_digit() -> None:
    """'4' is complete; '-', '4.' and '4e5' are not."""
    expectations = (("4", True), ("-", False), ("4.", False), ("4e", False))
    for text, complete in expectations:
        piece = advance_text(NumberPiece(max_chars=32), text)
        assert piece is not None, f"refused {text!r}"
        assert piece.is_complete() is complete, text


def test_integer_refuses_fraction_and_exponent() -> None:
    """With integer_only, '.' and 'e' are refused."""
    piece = advance_text(
        NumberPiece(max_chars=32, integer_only=True), "4"
    )
    assert piece is not None
    assert piece.is_complete()
    assert piece.advance(".") is None
    assert piece.advance("e") is None
    assert piece.advance("E") is None


def test_string_escapes_including_unicode() -> None:
    """Backslash escapes and four-hex-digit unicode escapes work."""
    texts = (r'"a\nb"', r'"a\"b"', r'"a\\b"', r'"\u0041"')
    for text in texts:
        piece = advance_text(StringPiece(max_chars=32), text)
        assert piece is not None, f"refused {text!r}"
        print(f"{text!r} complete? {piece.is_complete()}")
        assert piece.is_complete(), text


def test_string_refuses_raw_newline() -> None:
    """A raw newline inside the string is refused."""
    piece = advance_text(StringPiece(max_chars=32), '"a')
    assert piece is not None
    assert piece.advance("\n") is None


def test_string_stops_at_max_chars() -> None:
    """At max_chars, only the closing quote is accepted."""
    piece = advance_text(StringPiece(max_chars=3), '"abc')
    assert piece is not None
    assert piece.forced_text() == '"'

    for char in ("d", "\\", "\n"):
        assert piece.advance(char) is None
    closed = piece.advance('"')
    assert closed is not None
    assert closed.is_complete()

    escaped = advance_text(StringPiece(max_chars=2), r'"\n')
    assert escaped is not None
    assert escaped.advance("x") is None
    assert escaped.advance('"') is not None


def test_boolean_prefixes() -> None:
    """'t', 'tr', 'fal' accepted; 'tx' refused."""
    for text in ("t", "tr", "fal"):
        piece = advance_text(BooleanPiece(), text)
        assert piece is not None, f"refused {text!r}"
        assert not piece.is_complete()
    assert advance_text(BooleanPiece(), "tx") is None

    piece = advance_text(BooleanPiece(), "t")
    assert piece is not None
    assert piece.forced_text() == "rue"
    piece = advance_text(BooleanPiece(), "fal")
    assert piece is not None
    assert piece.forced_text() == "se"
    assert BooleanPiece().forced_text() is None
    complete = advance_text(BooleanPiece(), "true")
    assert complete is not None
    assert complete.is_complete()
    assert complete.forced_text() is None


def test_name_choice_does_not_force_a_shared_prefix() -> None:
    """Several candidates sharing a prefix leave the choice to the model."""
    choice = NameChoice(names=("fn_add", "fn_greet"))
    assert choice.forced_text() is None

    partial = advance_text(choice, "fn_a")
    assert partial is not None
    assert partial.forced_text() == "dd"


def test_name_that_prefixes_another_name() -> None:
    """With 'fn_add' and 'fn_add_numbers', both stay reachable."""
    names = ("fn_add", "fn_add_numbers")
    choice = NameChoice(names=names)
    short = advance_text(choice, "fn_add")
    assert short is not None
    assert short.advance("x") is None
    extended = short.advance("_")
    assert extended is not None
    print(extended.forced_text())
    full = advance_text(extended, "numbers")
    assert full is not None
    assert full.is_complete()


def test_bounds_never_trap_a_piece() -> None:
    """At any length, a bounded piece can still reach completion."""
    names = ("fn_add", "fn_add_numbers")
    cases: list[tuple[Piece, str]] = [
        (FixedText(text='{"a": '), '{"a": x'),
        (BooleanPiece(), "truefalsx"),
        (NameChoice(names=names), "".join(names) + "x"),
    ]
    cases.extend(
        (NumberPiece(max_chars=length), "-+.eE0123456789")
        for length in range(1, 6)
    )
    cases.extend(
        (
            StringPiece(max_chars=length),
            '"\\/bfnrtu0123456789abcdefABCDEFx \n',
        )
        for length in range(1, 6)
    )
    for start, alphabet in cases:
        for piece in reachable_states(start, alphabet):
            if not piece.is_complete():
                assert piece.max_length() > 0, (
                    f"{type(piece).__name__} trapped: {piece!r}"
                )
            print(f"{type(piece).__name__} {piece!r} can reach completion")


def test_number_exponent_is_bounded() -> None:
    """At most two exponent digits: a number can never overflow to inf."""
    piece = NumberPiece(max_chars=32)
    two_digits = advance_text(piece, "1e99")
    assert two_digits is not None and two_digits.is_complete()
    assert two_digits.max_length() == 0
    assert advance_text(piece, "1e999") is None
    assert advance_text(piece, "-9.5E-12") is not None
