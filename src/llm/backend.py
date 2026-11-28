"""Interface to next-token logits, independent of any real model.

This module never imports the SDK: src.decoding and the tests depend on
it, and must work without torch installed. The real adapter lives in
src/llm/sdk_backend.py.
"""

from typing import TypeAlias

import numpy as np
from numpy.typing import NDArray
from pydantic import BaseModel, ConfigDict

Logits: TypeAlias = NDArray[np.float64]
"""One score per token id for the next position (1-D array)."""


class LogitsBackend(BaseModel):
    """Minimal interface of a language model, as the decoder sees it.

    Implemented by SdkBackend (the real model) and by the fake models of
    tests/fake_backend.py. Code outside src/llm/ must never know which
    one it is talking to.
    """

    model_config = ConfigDict(arbitrary_types_allowed=True)

    def encode(self, text: str) -> list[int]:
        """Tokenize text with the model's canonical tokenization.

        Args:
            text: Any text, special markers included.

        Returns:
            A flat list of token ids.
        """
        raise NotImplementedError

    def next_logits(self, input_ids: list[int]) -> Logits:
        """Score every possible next token after input_ids.

        Args:
            input_ids: The whole sequence: context plus generated ids.

        Returns:
            A 1-D array. Its length may exceed the vocabulary size.
        """
        raise NotImplementedError

    def vocab_path(self) -> str:
        """Return the path of the vocabulary JSON file."""
        raise NotImplementedError
