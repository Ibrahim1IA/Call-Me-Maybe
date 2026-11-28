"""Byte-level BPE vocabulary: the exact text each token id adds."""

import json
from pathlib import Path

from pydantic import BaseModel, ConfigDict

from ..errors import ModelLoadError


def byte_to_unicode() -> dict[int, str]:
    """Rebuild the GPT-2 table from bytes to printable characters.

    Each byte 0..255 maps to one printable character: printable bytes map
    to themselves, the others are shifted above 255 (hence "Ġ" for the
    space). Understand the rule from GPT-2's encoder.py, then write it.

    Returns:
        A table with exactly 256 entries.
    """
    # Printable bytes: "!".."~", "¡".."¬" and "®".."ÿ" keep their own
    # character. The 68 others (controls, space, DEL, NBSP, soft hyphen)
    # take chr(256), chr(257), ... in byte order: space (32) gives
    # chr(256 + 32) = "Ġ", newline (10) gives chr(256 + 10) = "Ċ".
    printable = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("¡"), ord("¬") + 1))
        + list(range(ord("®"), ord("ÿ") + 1))
    )
    table = {byte: chr(byte) for byte in printable}
    shift = 0
    for byte in range(256):
        if byte not in table:
            table[byte] = chr(256 + shift)
            shift += 1
    return table


def unicode_to_byte() -> dict[str, int]:
    """Return the inverse of byte_to_unicode."""
    return {v: k for k, v in byte_to_unicode().items()}


def read_vocab_file(path: Path) -> dict[str, int]:
    """Read the vocabulary JSON file (token string to id).

    Args:
        path: Path given by the backend.

    Returns:
        The mapping, validated as str keys and int values.

    Raises:
        ModelLoadError: Missing, unreadable or malformed file.
    """
    try:
        with open(path, "r", encoding="utf-8") as f:
            vocab = json.load(f)
    except Exception as error:
        raise ModelLoadError(
            f"cannot read vocabulary file '{path}': {error}"
        ) from error
    if not isinstance(vocab, dict):
        raise ModelLoadError(
            f"vocabulary file '{path}' is not a JSON object"
        )
    for key, value in vocab.items():
        if not isinstance(key, str):
            raise ModelLoadError(
                f"vocabulary file '{path}' has a non-string key: {key}"
            )
        if not isinstance(value, int):
            raise ModelLoadError(
                f"vocabulary file '{path}' has a non-integer value: {value}"
            )
    return vocab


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
    try:
        return bytes(table[c] for c in token)
    except KeyError:
        return None


def decode_token(token: str, table: dict[str, int]) -> str | None:
    """Return the text one token adds, or None if it has none alone.

    Args:
        token: Token as written in the vocabulary file.
        table: Result of unicode_to_byte.

    Returns:
        The decoded text, or None when a character is outside the table
        or when the bytes are a fragment of a multi-byte character.
    """
    raw_bytes = token_string_to_bytes(token, table)
    if raw_bytes is None:
        return None
    try:
        return raw_bytes.decode("utf-8")
    except UnicodeDecodeError:
        return None


def is_special_token(text: str) -> bool:
    """Return True if the decoded text is a Qwen3 special control token.

    Special tokens are wrapped in ``<|`` and ``|>`` markers (for instance
    ``<|endoftext|>``). They must never be generated inside JSON values.
    """
    return text.startswith("<|") and text.endswith("|>")


class Vocabulary(BaseModel):
    """Precomputed facts about every token id, built once at startup.

    One exclusion rule covers special tokens and phantom ids alike: an
    id absent from vocab.json is never allowed inside JSON. For Qwen3,
    that excludes the 26 added tokens and the 267 ids without any text.

    Attributes:
        size: Length of the logits vector; exceeds the vocab file.
        token_text: Decoded text of each id, or None when the id is
            absent from vocab.json, or when its bytes are not valid
            UTF-8 on their own (fragment of a multi-byte character).
        excluded_ids: Ids whose token_text is None. Excluding UTF-8
            fragments means a rare character that exists only as byte
            pieces cannot be generated (README, "Challenges faced").
    """

    model_config = ConfigDict(frozen=True)

    size: int
    token_text: tuple[str | None, ...]
    excluded_ids: frozenset[int]

    @classmethod
    def build(cls, vocab_path: Path, logits_size: int) -> "Vocabulary":
        """Build the tables for ids 0 to logits_size - 1.

        Args:
            vocab_path: Path of the vocabulary JSON file.
            logits_size: Length of one logits vector, measured with one
                call on a short input at startup (it also warms the
                model up).

        Returns:
            The frozen vocabulary.

        Raises:
            ModelLoadError: The vocabulary file cannot be used.
        """
        vocab = read_vocab_file(vocab_path)
        table = unicode_to_byte()
        # Invert once: looking each id up in vocab.items() would cost
        # one full scan per id, about 151 936 x 151 643 comparisons.
        token_of_id = {token_id: token for token, token_id in vocab.items()}
        token_text: list[str | None] = []
        for token_id in range(logits_size):
            token = token_of_id.get(token_id)
            text = None if token is None else decode_token(token, table)
            # Special control tokens (e.g. "<|endoftext|>") decode to valid
            # text but must never be generated inside JSON values.
            if text is not None and is_special_token(text):
                text = None
            token_text.append(text)
        excluded_ids = frozenset(
            token_id
            for token_id, text in enumerate(token_text)
            if text is None
        )
        return cls(
            size=logits_size,
            token_text=tuple(token_text),
            excluded_ids=excluded_ids,
        )

    def text_of(self, token_id: int) -> str | None:
        """Return the text of token_id, or None if it has none."""
        if token_id < 0 or token_id >= self.size:
            raise ValueError(
                f"token id {token_id} out of range [0, {self.size})"
            )
        return self.token_text[token_id]
