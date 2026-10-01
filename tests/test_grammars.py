"""Tests of the sequence grammar and of the two pipeline grammars."""


def test_arguments_grammar_accepts_expected_json() -> None:
    """The canonical object for each example function is accepted."""
    raise NotImplementedError


def test_arguments_grammar_refuses_at_first_wrong_char() -> None:
    """A wrong key or type is refused exactly where it diverges."""
    raise NotImplementedError


def test_token_spanning_two_pieces() -> None:
    """'4,' and '"}' cross from a value into the next fixed segment."""
    raise NotImplementedError


def test_function_without_parameters() -> None:
    """The grammar of a function with no parameter only accepts '{}'."""
    raise NotImplementedError


def test_selection_grammar_only_accepts_known_names() -> None:
    """Unknown names are refused; known names end with a quote."""
    raise NotImplementedError


def test_parse_arguments_types() -> None:
    """number gives float, integer int, boolean bool, string str."""
    raise NotImplementedError
