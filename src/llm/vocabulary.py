"""Byte-level BPE vocabulary: the exact text each token id adds."""

from collections.abc import Iterable
from pathlib import Path

from pydantic import BaseModel, ConfigDict

from .backend import LogitsBackend


def byte_to_unicode() -> dict[int, str]:
    """Rebuild the GPT-2 table from bytes to printable characters.

    Each byte 0..255 maps to one printable character: printable bytes map
    to themselves, the others are shifted above 255 (hence "Ġ" for the
    space). Understand the rule from GPT-2's encoder.py, then write it.

    Returns:
        A table with exactly 256 entries.
    """
    raise NotImplementedError


def unicode_to_byte() -> dict[str, int]:
    """Return the inverse of byte_to_unicode."""
    raise NotImplementedError


def read_vocab_file(path: Path) -> dict[str, int]:
    """Read the vocabulary JSON file (token string to id).

    Args:
        path: Path given by the backend.

    Returns:
        The mapping, validated as str keys and int values.

    Raises:
        ModelLoadError: Missing, unreadable or malformed file.
    """
    raise NotImplementedError


def token_string_to_bytes(
    token: str, table: dict[str, int]
) -> bytes | None:
    """Convert one token string of the vocabulary file into raw bytes.

    Args:
        token: Token as written in the file, e.g. "Ġsum".
        table: Result of unicode_to_byte.

    Returns:
        The raw bytes, or None if a character is not in the table.
    """
    raise NotImplementedError


def find_special_ids(
    backend: LogitsBackend, markers: Iterable[str]
) -> frozenset[int]:
    """Find the ids of special markers (chat markers, thinking tags).

    Each marker should encode to exactly one id: check it, it proves
    that encode recognises special tokens.

    Args:
        backend: The model backend.
        markers: Marker strings, taken from the tokenizer configuration.

    Returns:
        The ids to exclude from any generated JSON.
    """
    raise NotImplementedError


class Vocabulary(BaseModel):
    """Precomputed facts about every token id, built once at startup.

    Attributes:
        size: Length of the logits vector; may exceed the vocab file.
        token_bytes: Raw bytes of each id; empty for ids without text.
        token_text: Decoded text of each id, or None when it has no text,
            or when its bytes are not valid UTF-8 on their own (fragment
            of a multi-byte character).
        excluded_ids: Ids never allowed inside generated JSON: special
            tokens, ids without text and, if you decide so, UTF-8
            fragments.
    """

    model_config = ConfigDict(frozen=True)

    size: int
    token_bytes: tuple[bytes, ...]
    token_text: tuple[str | None, ...]
    excluded_ids: frozenset[int]

    @classmethod
    def build(
        cls,
        vocab_path: Path,
        logits_size: int,
        special_ids: Iterable[int],
    ) -> "Vocabulary":
        """Build the tables for ids 0 to logits_size - 1.

        Args:
            vocab_path: Path of the vocabulary JSON file.
            logits_size: Length of one logits vector, measured once.
            special_ids: Ids returned by find_special_ids.

        Returns:
            The frozen vocabulary.

        Raises:
            ModelLoadError: The vocabulary file cannot be used.
        """
        raise NotImplementedError

    def text_of(self, token_id: int) -> str | None:
        """Return the text of token_id, or None if it has none."""
        raise NotImplementedError

    def is_excluded(self, token_id: int) -> bool:
        """Return True if token_id may never appear inside JSON."""
        raise NotImplementedError
