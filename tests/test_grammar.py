"""Tests of the sequence grammar and of the two pipeline grammars."""

import pytest

from src.config import Limits
from src.constraints.grammar import (
    SequenceGrammar,
    build_arguments_grammar,
    build_selection_grammar,
    convert_value,
    parse_arguments,
)
from src.errors import GenerationError
from src.models import FunctionDefinition, ParameterSpec

ADD_NUMBERS = FunctionDefinition(
    name="fn_add_numbers",
    description="Add two numbers.",
    parameters={
        "a": ParameterSpec(type="number"),
        "b": ParameterSpec(type="number"),
    },
    returns=ParameterSpec(type="number"),
)

GREET = FunctionDefinition(
    name="fn_greet",
    description="Greet someone.",
    parameters={"name": ParameterSpec(type="string")},
    returns=ParameterSpec(type="string"),
)

NO_PARAMETER = FunctionDefinition(
    name="fn_ping",
    description="Ping.",
    parameters={},
    returns=ParameterSpec(type="string"),
)

ALL_TYPES = FunctionDefinition(
    name="fn_all_types",
    description="Use every type.",
    parameters={
        "n": ParameterSpec(type="number"),
        "i": ParameterSpec(type="integer"),
        "s": ParameterSpec(type="string"),
        "b": ParameterSpec(type="boolean"),
    },
    returns=ParameterSpec(type="string"),
)

LIMITS = Limits(max_string_chars=16, max_number_chars=8)


def assert_refused_at(
    grammar: SequenceGrammar, text: str, index: int
) -> None:
    """Assert text is accepted until index, where it is refused."""
    accepted = grammar.advance_text(text[:index])
    assert accepted is not None
    assert accepted.advance_char(text[index]) is None


def test_arguments_grammar_accepts_expected_json() -> None:
    """The canonical object for each example function is accepted."""
    examples = (
        (ADD_NUMBERS, '{"a": 2, "b": 3}'),
        (GREET, '{"name": "Shrek"}'),
        (ALL_TYPES, '{"n": 2, "i": 3, "s": "x", "b": true}'),
    )
    for function, text in examples:
        grammar = build_arguments_grammar(function, LIMITS)
        result = grammar.advance_text(text)
        assert result is not None, f"refused {text!r}"
        assert result.is_complete(), text


def test_arguments_grammar_refuses_at_first_wrong_char() -> None:
    """A wrong key or type is refused exactly where it diverges."""
    grammar = build_arguments_grammar(ADD_NUMBERS, LIMITS)
    wrong_key = '{"a": 2, "c": 3}'
    assert_refused_at(grammar, wrong_key, wrong_key.index("c"))
    wrong_type = '{"a": "2", "b": 3}'
    assert_refused_at(grammar, wrong_type, wrong_type.index('"2"'))


def test_forced_text_skips_a_completed_fixed_segment() -> None:
    """The key is forced, the space is left to the model (it may write
    ' "' in one token), then the opening quote is forced."""
    grammar = build_arguments_grammar(GREET, LIMITS)
    assert grammar.forced_text() == '{"name":'
    after_key = grammar.advance_text('{"name":')
    assert after_key is not None
    assert after_key.forced_text() is None
    assert after_key.advance_text(' "x') is not None
    after_space = after_key.advance_text(" ")
    assert after_space is not None
    assert after_space.forced_text() == '"'


def test_space_before_a_number_is_left_to_the_model() -> None:
    """' -' must stay possible as one token: the space is not forced."""
    grammar = build_arguments_grammar(ADD_NUMBERS, LIMITS)
    after_key = grammar.advance_text('{"a":')
    assert after_key is not None
    assert after_key.forced_text() is None
    assert after_key.advance_char("-") is None
    assert after_key.advance_text(" -3") is not None


def test_forced_text_does_not_close_a_number_too_early() -> None:
    """After '1', the model must still be able to choose '6'."""
    grammar = build_arguments_grammar(ADD_NUMBERS, LIMITS)
    after_digit = grammar.advance_text('{"a": 1')
    assert after_digit is not None
    assert after_digit.forced_text() is None


def test_forced_text_closes_a_finished_string() -> None:
    """Once the string is closed, the final brace is forced."""
    grammar = build_arguments_grammar(GREET, LIMITS)
    after_string = grammar.advance_text('{"name": "x"')
    assert after_string is not None
    assert after_string.forced_text() == "}"


def test_token_spanning_two_pieces() -> None:
    """'4,' and '"}' cross from a value into the next fixed segment."""
    grammar = build_arguments_grammar(ADD_NUMBERS, LIMITS)
    after_comma = grammar.advance_text('{"a": 4,')
    assert after_comma is not None
    assert after_comma.index == 3  # the ", \"b\":" segment

    greet = build_arguments_grammar(GREET, LIMITS)
    after_value = greet.advance_text('{"name": "x')
    assert after_value is not None
    closed = after_value.advance_text('"}')
    assert closed is not None
    assert closed.is_complete()


def test_function_without_parameters() -> None:
    """The grammar of a function with no parameter only accepts '{}'."""
    grammar = build_arguments_grammar(NO_PARAMETER, LIMITS)
    accepted = grammar.advance_text("{}")
    assert accepted is not None
    assert accepted.is_complete()
    assert grammar.advance_text('{"a": 1}') is None


def test_selection_grammar_only_accepts_known_names() -> None:
    """Unknown names are refused; known names end with a quote."""
    grammar = build_selection_grammar((ADD_NUMBERS, GREET))
    for name in (ADD_NUMBERS.name, GREET.name):
        incomplete = grammar.advance_text(name)
        assert incomplete is not None, f"refused {name!r}"
        assert not incomplete.is_complete()
        result = grammar.advance_text(name + '"')
        assert result is not None, f"refused {name!r}"
        assert result.is_complete()
    assert grammar.advance_text('fn_unknown"') is None


def test_parse_arguments_types() -> None:
    """number gives float, integer int, boolean bool, string str."""
    text = '{"n": 2, "i": 3, "s": "x", "b": true}'
    values = parse_arguments(text, ALL_TYPES)
    assert list(values) == ["n", "i", "s", "b"]
    assert values == {"n": 2.0, "i": 3, "s": "x", "b": True}
    assert type(values["n"]) is float
    assert type(values["i"]) is int
    assert type(values["s"]) is str
    assert type(values["b"]) is bool


def test_convert_value_refuses_non_finite_numbers() -> None:
    """inf cannot be written as JSON: refused for this prompt only."""
    with pytest.raises(GenerationError, match="out of range"):
        convert_value(float("inf"), "number")
    assert convert_value(2, "number") == 2.0
