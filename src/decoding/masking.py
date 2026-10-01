"""Which tokens keep the output a valid prefix."""

from collections.abc import Hashable
from typing import TypeAlias

import numpy as np
from numpy.typing import NDArray
from pydantic import BaseModel, ConfigDict, PrivateAttr

from ..constraints.sequence import SequenceGrammar
from ..llm.backend import Logits
from ..llm.vocabulary import Vocabulary

Mask: TypeAlias = NDArray[np.bool_]
"""True for every token id allowed at this step."""


class CacheStats(BaseModel):
    """Mask cache counters, for the performance section of the README.

    Attributes:
        hits: Masks served from the cache.
        misses: Masks computed from scratch.
    """

    hits: int = 0
    misses: int = 0


class MaskComputer(BaseModel):
    """Compute, for a grammar state, the mask of allowed tokens.

    Attributes:
        vocab: The precomputed vocabulary.
    """

    model_config = ConfigDict(arbitrary_types_allowed=True)

    vocab: Vocabulary
    _cache: dict[Hashable, Mask] = PrivateAttr(default_factory=dict)
    _ids_by_first_char: dict[str, list[int]] = PrivateAttr(
        default_factory=dict
    )
    _stats: CacheStats = PrivateAttr(default_factory=CacheStats)

    def index_first_chars(self) -> None:
        """Group allowed ids by the first character of their text.

        Call once at startup: a state that only accepts digits then
        tests only the tokens that start with a digit.
        """
        raise NotImplementedError

    def allowed_mask(self, grammar: SequenceGrammar) -> Mask:
        """Return the mask of tokens whose whole text the grammar accepts.

        Look grammar.cache_key() up first. On a miss, test only the ids
        whose first character the grammar accepts, then store the mask.

        Args:
            grammar: Current grammar state.

        Returns:
            A boolean array of length vocab.size.
        """
        raise NotImplementedError

    def is_allowed(self, grammar: SequenceGrammar, token_id: int) -> bool:
        """Test one token: feed its whole text to the grammar."""
        raise NotImplementedError

    def stats(self) -> CacheStats:
        """Return a copy of the cache counters."""
        raise NotImplementedError


def apply_mask(logits: Logits, mask: Mask) -> Logits:
    """Return a copy of logits with -inf wherever mask is False.

    Args:
        logits: Raw scores from the backend.
        mask: Allowed tokens, same length as logits.

    Returns:
        The masked scores; the input array is left untouched.
    """
    raise NotImplementedError
