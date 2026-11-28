"""Adapter around the SDK: the only module that imports llm_sdk."""

import numpy as np

from llm_sdk import Small_LLM_Model

from ..errors import GenerationError, ModelLoadError
from .backend import Logits, LogitsBackend


class SdkBackend(LogitsBackend):
    """Adapter around llm_sdk.Small_LLM_Model.

    Its only job is to turn SDK values (tensors, plain lists) into
    explicitly annotated Python and numpy values, so that no untyped
    value leaks into the rest of the code (mypy --warn-return-any).
    Only public SDK methods may be used, never its private attributes.

    The SDK raises exceptions from libraries this project may not import
    (torch, transformers), so each SDK call is wrapped in a broad except
    that converts any failure into one of the project's own errors.

    Attributes:
        model: The SDK model, loaded once for the whole run.
    """

    model: Small_LLM_Model

    @classmethod
    def load(cls, model_name: str) -> "SdkBackend":
        """Load the model through the public SDK constructor.

        The constructor takes the model name first; device and dtype are
        keyword-only and chosen automatically when omitted. The first
        run downloads the weights.

        Args:
            model_name: Model identifier, e.g. "Qwen/Qwen3-0.6B".

        Returns:
            A ready-to-use backend.

        Raises:
            ModelLoadError: The model cannot be loaded (network, disk,
                memory, unknown model name...).
        """
        try:
            model = Small_LLM_Model(model_name)
        except Exception as error:
            raise ModelLoadError(
                f"cannot load model '{model_name}': {error}"
            ) from error
        return cls(model=model)

    def encode(self, text: str) -> list[int]:
        """Call the SDK encode and flatten its tensor into a list.

        The SDK returns a 2-D tensor of shape (1, n): keep its first row,
        converting each id to a plain int.

        Raises:
            GenerationError: The tokenizer fails.
        """
        try:
            rows = self.model.encode(text).tolist()
        except Exception as error:
            raise GenerationError(f"cannot encode text: {error}") from error
        return [int(token_id) for token_id in rows[0]]

    def next_logits(self, input_ids: list[int]) -> Logits:
        """Convert the SDK's list of floats into a 1-D float64 array.

        The SDK runs a full forward pass over input_ids at every call,
        without cache: the cost grows with the sequence length.

        Raises:
            GenerationError: input_ids is empty, or the model call fails.
        """
        if not input_ids:
            raise GenerationError("cannot compute logits of an empty input")
        try:
            scores = self.model.get_logits_from_input_ids(input_ids)
        except Exception as error:
            raise GenerationError(f"model call failed: {error}") from error
        return np.asarray(scores, dtype=np.float64)

    def vocab_path(self) -> str:
        """Return the path of the vocabulary file given by the SDK.

        The SDK resolves it through the Hugging Face cache at every call:
        call this once at startup and keep the result.

        Raises:
            ModelLoadError: The vocabulary file cannot be located.
        """
        try:
            path = self.model.get_path_to_vocab_file()
        except Exception as error:
            raise ModelLoadError(
                f"cannot locate the vocabulary file: {error}"
            ) from error
        return str(path)
