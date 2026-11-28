"""A fake model: it proves that validity does not depend on the model."""

from pathlib import Path

import numpy as np
from pydantic import PrivateAttr

from src.errors import GenerationError
from src.llm.backend import Logits, LogitsBackend
from src.llm.vocabulary import (
    decode_token,
    read_vocab_file,
    unicode_to_byte,
)


class RandomBackend(LogitsBackend):
    """Return random logits: any output must still be valid.

    Use the real vocabulary file if it is available locally, or a small
    synthetic one written by the test.

    Attributes:
        vocab_file: Path of the vocabulary JSON file to use.
        vocab_size: Length of the logits vectors.
        seed: Seed of the random generator, for reproducible failures.
    """

    vocab_file: str
    vocab_size: int
    seed: int = 0
    _rng: np.random.Generator | None = PrivateAttr(default=None)
    _text_to_id: dict[str, int] | None = PrivateAttr(default=None)
    _max_token_length: int = PrivateAttr(default=0)

    def encode(self, text: str) -> list[int]:
        """Tokenize well enough for tests (e.g. greedy longest match)."""
        text_to_id = self._load_vocab()
        token_ids: list[int] = []
        position = 0
        while position < len(text):
            remaining = len(text) - position
            longest = min(self._max_token_length, remaining)
            for length in range(longest, 0, -1):
                candidate = text[position:position + length]
                token_id = text_to_id.get(candidate)
                if token_id is not None:
                    token_ids.append(token_id)
                    position += length
                    break
            else:
                raise GenerationError(
                    f"cannot encode {text[position:]!r} with "
                    f"vocabulary '{self.vocab_file}'"
                )
        return token_ids

    def next_logits(self, input_ids: list[int]) -> Logits:
        """Return one random vector of length vocab_size."""
        rng = self._rng
        if rng is None:
            rng = np.random.default_rng(self.seed)
            self._rng = rng
        return np.asarray(
            rng.standard_normal(self.vocab_size), dtype=np.float64
        )

    def vocab_path(self) -> str:
        """Return vocab_file."""
        return self.vocab_file

    def _load_vocab(self) -> dict[str, int]:
        """Decode the vocabulary file once, ignoring unusable tokens."""
        if self._text_to_id is not None:
            return self._text_to_id
        vocab = read_vocab_file(Path(self.vocab_file))
        table = unicode_to_byte()
        text_to_id: dict[str, int] = {}
        for token, token_id in vocab.items():
            if token_id < 0 or token_id >= self.vocab_size:
                continue
            text = decode_token(token, table)
            if not text:
                continue
            text_to_id.setdefault(text, token_id)
        self._text_to_id = text_to_id
        self._max_token_length = max(
            (len(text) for text in text_to_id), default=0
        )
        return text_to_id
