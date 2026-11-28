"""Fast mask paths must agree with the generic grammar transition."""

import json
from pathlib import Path

import numpy as np

from src.constraints.grammar import SequenceGrammar
from src.constraints.pieces import NameChoice, StringPiece
from src.decoding import MaskComputer, Mask
from src.llm.vocabulary import Vocabulary, byte_to_unicode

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
