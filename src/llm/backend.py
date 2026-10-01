"""Access to next-token logits, behind an interface tests can replace."""

from typing import TypeAlias

import numpy as np
from numpy.typing import NDArray
from pydantic import BaseModel, ConfigDict

from llm_sdk import Small_LLM_Model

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


class SdkBackend(LogitsBackend):
    """Adapter around the SDK model.

    Its only job is to turn SDK values (tensors, plain lists) into
    explicitly annotated Python and numpy values, so that no untyped
    value leaks into the rest of the code (mypy --warn-return-any).

    Attributes:
        model: The SDK model, loaded once for the whole run.
    """

    model: Small_LLM_Model

    @classmethod
    def load(cls, model_name: str) -> "SdkBackend":
        """Load the model through the public SDK API.

        Check the SDK constructor to see how the model name is passed.
        The first run downloads the weights: turn any failure (network,
        disk, memory) into ModelLoadError.

        Args:
            model_name: Model identifier, e.g. "Qwen/Qwen3-0.6B".

        Returns:
            A ready-to-use backend.

        Raises:
            ModelLoadError: The model cannot be loaded.
        """
        raise NotImplementedError

    def encode(self, text: str) -> list[int]:
        """Call the SDK encode and flatten its tensor into a list.

        The tensor probably has a batch dimension of 1: check its shape
        during step 1.
        """
        raise NotImplementedError

    def next_logits(self, input_ids: list[int]) -> Logits:
        """Call the SDK and convert its list of floats to an array."""
        raise NotImplementedError

    def vocab_path(self) -> str:
        """Return the path given by the SDK."""
        raise NotImplementedError
