"""Tests of the constrained loop with a fake model."""

import json
from pathlib import Path

import numpy as np
import pytest

from src.config import Limits
from src.constraints.grammar import (
    build_arguments_grammar,
    parse_arguments,
)
from src.decoding import ConstrainedGenerator, MaskComputer, apply_mask
from src.errors import GenerationError
from src.llm.vocabulary import Vocabulary, byte_to_unicode
from src.models import FunctionDefinition, ParameterSpec
from tests.fake_backend import RandomBackend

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

ADD_NUMBERS = FunctionDefinition(
    name="fn_add_numbers",
    description="Add two numbers.",
    parameters={
        "a": ParameterSpec(type="number"),
        "b": ParameterSpec(type="number"),
    },
    returns=ParameterSpec(type="number"),
)

NO_PARAMETER = FunctionDefinition(
    name="fn_ping",
    description="Ping.",
    parameters={},
    returns=ParameterSpec(type="string"),
)

GREET = FunctionDefinition(
    name="fn_greet",
    description="Greet someone.",
    parameters={"name": ParameterSpec(type="string")},
    returns=ParameterSpec(type="string"),
)

SHORT_LIMITS = Limits(max_string_chars=3, max_number_chars=3)
LONG_STRING_LIMITS = Limits(max_string_chars=8, max_number_chars=8)


def write_ascii_vocab(path: Path) -> int:
    """Write one token per printable ASCII character, return vocab size."""
    table = byte_to_unicode()
    vocab = {
        table[byte]: token_id
        for token_id, byte in enumerate(range(32, 127))
    }
    path.write_text(
        json.dumps(vocab, ensure_ascii=False), encoding="utf-8"
    )
    return len(vocab)


def make_generator(tmp_path: Path, seed: int = 0) -> ConstrainedGenerator:
    """Build a constrained generator over a synthetic ASCII vocabulary."""
    vocab_path = tmp_path / "vocab.json"
    vocab_size = write_ascii_vocab(vocab_path)
    backend = RandomBackend(
        vocab_file=str(vocab_path), vocab_size=vocab_size, seed=seed
    )
    vocab = Vocabulary.build(vocab_path, vocab_size)
    return ConstrainedGenerator(
        backend=backend,
        vocab=vocab,
        masker=MaskComputer(vocab=vocab),
    )


def test_random_backend_output_always_valid(tmp_path: Path) -> None:
    """1000 random generations: all parse and match the schema."""
    generator = make_generator(tmp_path)
    grammar = build_arguments_grammar(ALL_TYPES, SHORT_LIMITS)
    max_length = grammar.max_length()

    for _ in range(1000):
        result = generator.generate([0], grammar)
        accepted = grammar.advance_text(result.text)
        assert accepted is not None, result.text
        assert accepted.is_complete(), result.text
        assert len(result.text) <= max_length

        values = parse_arguments(result.text, ALL_TYPES)
        assert list(values) == ["n", "i", "s", "b"]
        assert type(values["n"]) is float
        assert type(values["i"]) is int
        assert type(values["s"]) is str
        assert type(values["b"]) is bool


def test_generation_stays_within_max_length(tmp_path: Path) -> None:
    """Even random long strings stop at their bound: the text never
    exceeds the grammar's initial max_length()."""
    generator = make_generator(tmp_path, seed=42)
    grammar = build_arguments_grammar(GREET, LONG_STRING_LIMITS)
    max_length = grammar.max_length()

    for _ in range(200):
        result = generator.generate([0], grammar)
        assert len(result.text) <= max_length
        values = parse_arguments(result.text, GREET)
        name = values["name"]
        assert isinstance(name, str)
        assert len(name) <= LONG_STRING_LIMITS.max_string_chars


def test_forced_segments_do_not_call_the_model(tmp_path: Path) -> None:
    """model_calls stays below the number of generated tokens."""
    generator = make_generator(tmp_path, seed=7)

    no_parameter = generator.generate(
        [0], build_arguments_grammar(NO_PARAMETER, SHORT_LIMITS)
    )
    assert no_parameter.text == "{}"
    assert no_parameter.model_calls == 0
    assert no_parameter.token_ids

    result = generator.generate(
        [0], build_arguments_grammar(ADD_NUMBERS, SHORT_LIMITS)
    )
    assert result.model_calls < len(result.token_ids)


def test_no_allowed_token_raises_generation_error(tmp_path: Path) -> None:
    """An empty mask raises GenerationError, never picks id 0."""
    generator = make_generator(tmp_path)
    logits = np.zeros(generator.vocab.size, dtype=np.float64)
    logits[0] = 1_000.0
    mask = np.zeros(generator.vocab.size, dtype=np.bool_)

    with pytest.raises(GenerationError, match="no token"):
        generator.pick_token(logits, mask)


def test_apply_mask_copies_and_keeps_allowed_scores() -> None:
    """Refused scores become -inf; the raw logits are not modified."""
    logits = np.array([1.0, 2.0, 3.0], dtype=np.float64)
    mask = np.array([True, False, True], dtype=np.bool_)
    masked = apply_mask(logits, mask)

    assert masked is not logits
    assert masked[0] == 1.0
    assert np.isneginf(masked[1])
    assert masked[2] == 3.0
    assert logits[1] == 2.0


def test_consecutive_forced_segments_are_encoded_together(
    tmp_path: Path,
) -> None:
    """A closed string, the next key: one forced run, up to a choice."""
    generator = make_generator(tmp_path)
    grammar = build_arguments_grammar(ALL_TYPES, SHORT_LIMITS)
    assert generator.collect_forced(grammar) == '{"n":'
    after_value = grammar.advance_text('{"n": 1, "i": 2, "s": "abc')
    assert after_value is not None
    # The string is full: closing quote and next key are forced at once.
    assert generator.collect_forced(after_value) == '", "b":'
