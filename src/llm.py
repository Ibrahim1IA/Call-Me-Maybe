"""Byte-level BPE vocabulary decoding and wrapper around llm_sdk."""

import json
from pathlib import Path
from typing import TypeAlias

import numpy as np
from numpy.typing import NDArray
from pydantic import BaseModel, ConfigDict

from llm_sdk import Small_LLM_Model

from .errors import GenerationError, ModelLoadError

Logits: TypeAlias = NDArray[np.float64]


def byte_to_unicode() -> dict[int, str]:
    """Build the GPT-2 byte-to-printable-unicode mapping table."""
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


def decode_token(token: str, table: dict[str, int]) -> str | None:
    """Decode one BPE token string to UTF-8, or None if invalid/special."""
    try:
        raw_bytes = bytes(table[char] for char in token)
        text = raw_bytes.decode("utf-8")
    except (KeyError, UnicodeDecodeError):
        return None
    if text.startswith("<|") and text.endswith("|>"):
        return None
    return text


class Vocabulary(BaseModel):
    """Mapping from token ID to decoded UTF-8 text."""

    model_config = ConfigDict(frozen=True)

    size: int
    token_text: tuple[str | None, ...]

    @classmethod
    def build(cls, vocab_path: Path, logits_size: int) -> "Vocabulary":
        """Load vocab.json and decode all token IDs up to logits_size."""
        try:
            with vocab_path.open("r", encoding="utf-8") as file:
                raw_vocab = json.load(file)
        except Exception as error:
            raise ModelLoadError(
                f"cannot read vocabulary file '{vocab_path}': {error}"
            ) from error

        if not isinstance(raw_vocab, dict):
            raise ModelLoadError(
                f"vocabulary file '{vocab_path}' is not a JSON object"
            )

        id_to_token: dict[int, str] = {}
        for token, token_id in raw_vocab.items():
            if not isinstance(token, str) or not isinstance(token_id, int):
                raise ModelLoadError(
                    f"invalid entry in vocabulary '{vocab_path}'"
                )
            id_to_token[token_id] = token

        inverse_table = {
            char: byte for byte, char in byte_to_unicode().items()
        }
        decoded = [
            None
            if (tok := id_to_token.get(token_id)) is None
            else decode_token(tok, inverse_table)
            for token_id in range(logits_size)
        ]
        return cls(size=logits_size, token_text=tuple(decoded))


class LLMModel(BaseModel):
    """Pydantic wrapper around llm_sdk.Small_LLM_Model."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    model: Small_LLM_Model

    @classmethod
    def load(cls, model_name: str) -> "LLMModel":
        """Instantiate the SDK model once."""
        try:
            return cls(model=Small_LLM_Model(model_name))
        except Exception as error:
            raise ModelLoadError(
                f"cannot load model '{model_name}': {error}"
            ) from error

    def encode(self, text: str) -> list[int]:
        """Encode text into a flat list of token IDs."""
        try:
            rows = self.model.encode(text).tolist()
        except Exception as error:
            raise GenerationError(f"cannot encode text: {error}") from error
        return [int(token_id) for token_id in rows[0]]

    def next_logits(self, input_ids: list[int]) -> Logits:
        """Return next-token logits as a 1-D float64 numpy array."""
        if not input_ids:
            raise GenerationError("cannot compute logits of an empty input")
        try:
            scores = self.model.get_logits_from_input_ids(input_ids)
        except Exception as error:
            raise GenerationError(f"model call failed: {error}") from error
        return np.asarray(scores, dtype=np.float64)

    def vocab_path(self) -> str:
        """Return the path to the model's vocab.json file."""
        try:
            return str(self.model.get_path_to_vocab_file())
        except Exception as error:
            raise ModelLoadError(
                f"cannot locate vocabulary file: {error}"
            ) from error
