"""Fake models: they prove that validity does not depend on the model."""

import numpy as np
from pydantic import PrivateAttr

from src.llm.backend import Logits, LogitsBackend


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

    def encode(self, text: str) -> list[int]:
        """Tokenize well enough for tests (e.g. greedy longest match)."""
        raise NotImplementedError

    def next_logits(self, input_ids: list[int]) -> Logits:
        """Return one random vector of length vocab_size."""
        raise NotImplementedError

    def vocab_path(self) -> str:
        """Return vocab_file."""
        raise NotImplementedError


class HostileBackend(LogitsBackend):
    """Always push the worst tokens: whitespace, quotes, end markers.

    Attributes:
        vocab_file: Path of the vocabulary JSON file to use.
        vocab_size: Length of the logits vectors.
        preferred_ids: Ids that always get the highest logits.
    """

    vocab_file: str
    vocab_size: int
    preferred_ids: tuple[int, ...]

    def encode(self, text: str) -> list[int]:
        """Same tokenization as RandomBackend."""
        raise NotImplementedError

    def next_logits(self, input_ids: list[int]) -> Logits:
        """High logits on preferred_ids, low everywhere else."""
        raise NotImplementedError

    def vocab_path(self) -> str:
        """Return vocab_file."""
        raise NotImplementedError
