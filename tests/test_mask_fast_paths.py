"""Optimized masks must agree with the reference definition."""

import json
from pathlib import Path

import numpy as np

from src.config import Limits
from src.constraints.grammar import SequenceGrammar, build_arguments_grammar
from src.constraints.pieces import NameChoice, StringPiece
from src.decoding import MaskComputer, Mask
from src.llm.vocabulary import Vocabulary, byte_to_unicode
from src.models import FunctionDefinition, ParameterSpec

TOKENS = (
    "a",
    "b",
    "c",
    "[",
    "]",
    '"',
    "\\",
    "abc",
    "aeiou",
    "fn_",
    "greet",
    "fn_greet",
    "fn_g",
    "1",
    "12",
    ",",
    " ",
    '",',
    '"}',
    "1,",
    "2}",
    "e",
    "-",
    ".5",
    "tr",
    "true",
    "}",
    ', "',
)


def make_masker(tmp_path: Path) -> MaskComputer:
    """Build a small vocabulary covering the interesting token shapes."""
    table = byte_to_unicode()
    encoded = {
        "".join(table[byte] for byte in token.encode("utf-8")): index
        for index, token in enumerate(TOKENS)
    }
    path = tmp_path / "vocab.json"
    path.write_text(json.dumps(encoded, ensure_ascii=False), encoding="utf-8")
    vocab = Vocabulary.build(path, len(TOKENS))
    return MaskComputer(vocab=vocab)


def generic_mask(masker: MaskComputer, grammar: SequenceGrammar) -> Mask:
    """Reference implementation: every token through advance_text."""
    mask = np.zeros(masker.vocab.size, dtype=np.bool_)
    for token_id, text in enumerate(masker.vocab.token_text):
        if not text:
            continue
        mask[token_id] = grammar.advance_text(text) is not None
    return mask


def test_inside_string_fast_mask_matches_generic(tmp_path: Path) -> None:
    masker = make_masker(tmp_path)
    for length in range(6):
        grammar = SequenceGrammar(
            pieces=(StringPiece(max_chars=5),)
        ).advance_text('"' + "a" * length)
        assert grammar is not None
        assert np.array_equal(
            masker.allowed_mask(grammar), generic_mask(masker, grammar)
        )


def test_name_choice_fast_mask_matches_generic(tmp_path: Path) -> None:
    masker = make_masker(tmp_path)
    names = ("fn_greet", "fn_get_square_root")
    for typed in ("", "fn_", "fn_g", "fn_greet"):
        grammar = SequenceGrammar(
            pieces=(NameChoice(names=names),)
        ).advance_text(typed)
        assert grammar is not None
        assert np.array_equal(
            masker.allowed_mask(grammar), generic_mask(masker, grammar)
        )


def test_cached_masks_match_generic_on_a_whole_grammar(tmp_path: Path) -> None:
    """Every state of an arguments grammar, cached or not, agrees."""
    masker = make_masker(tmp_path)
    function = FunctionDefinition(
        name="fn_mix",
        description="Mixed types.",
        parameters={
            "n": ParameterSpec(type="number"),
            "s": ParameterSpec(type="string"),
            "b": ParameterSpec(type="boolean"),
        },
    )
    grammar = build_arguments_grammar(function, Limits(max_string_chars=4))
    text = '{"n": -12.5e1, "s": "ab", "b": true}'
    for _ in range(2):  # the second pass is served by the cache
        current: SequenceGrammar | None = grammar
        for char in text:
            assert current is not None
            assert np.array_equal(
                masker.allowed_mask(current), generic_mask(masker, current)
            )
            current = current.advance_char(char)
