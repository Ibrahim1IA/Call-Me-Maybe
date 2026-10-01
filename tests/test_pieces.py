"""Unit tests of each grammar piece, without any model."""


def test_number_accepts_valid_prefixes() -> None:
    """'-', '-4', '-4.', '-4.5e', '-4.5e+1' are accepted in turn."""
    raise NotImplementedError


def test_number_rejects_leading_zero() -> None:
    """'01' is refused at the second character."""
    raise NotImplementedError


def test_number_complete_only_after_a_digit() -> None:
    """'4' is complete; '-', '4.' and '4e' are not."""
    raise NotImplementedError


def test_integer_refuses_fraction_and_exponent() -> None:
    """With integer_only, '.' and 'e' are refused."""
    raise NotImplementedError


def test_string_escapes_including_unicode() -> None:
    """Backslash escapes and four-hex-digit unicode escapes work."""
    raise NotImplementedError


def test_string_refuses_raw_newline() -> None:
    """A raw newline inside the string is refused."""
    raise NotImplementedError


def test_string_stops_at_max_chars() -> None:
    """At max_chars, only the closing quote is accepted."""
    raise NotImplementedError


def test_boolean_prefixes() -> None:
    """'t', 'tr', 'fal' accepted; 'tx' refused."""
    raise NotImplementedError


def test_name_that_prefixes_another_name() -> None:
    """With 'fn_add' and 'fn_add_numbers', both stay reachable."""
    raise NotImplementedError


def test_closing_text_completes_every_piece() -> None:
    """For many states, advancing by closing_text() gives completion."""
    raise NotImplementedError
