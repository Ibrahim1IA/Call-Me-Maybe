"""Constrained decoding: masking, then the generation loop."""

from collections import OrderedDict
from typing import Any, TypeAlias, cast

import numpy as np
from numpy.typing import NDArray
from pydantic import BaseModel, ConfigDict, PrivateAttr

from .constraints.grammar import SequenceGrammar
from .constraints.pieces import StringPiece
from .errors import GenerationError
from .llm.backend import Logits, LogitsBackend
from .llm.vocabulary import Vocabulary

Mask: TypeAlias = NDArray[np.bool_]
"""True for every token id allowed at this step."""


def apply_mask(logits: Logits, mask: Mask) -> Logits:
    """Return a copy of logits with -inf wherever mask is False.

    Args:
        logits: Raw scores from the backend.
        mask: Allowed tokens, same length as logits.

    Returns:
        The masked scores; the input array is left untouched.

    Raises:
        ValueError: logits and mask are not two 1-D arrays of the same
            length.
    """
    scores = np.asarray(logits, dtype=np.float64)
    allowed = np.asarray(mask, dtype=np.bool_)
    if scores.ndim != 1:
        raise ValueError("logits must be one-dimensional")
    if allowed.ndim != 1:
        raise ValueError("mask must be one-dimensional")
    if scores.shape != allowed.shape:
        raise ValueError(
            "logits and mask lengths differ: "
            f"{scores.size} != {allowed.size}"
        )
    masked = scores.copy()
    masked[~allowed] = -np.inf
    return cast(Logits, masked)


class MaskComputer(BaseModel):
    """Compute, for a grammar state, the mask of allowed tokens.

    Three optimizations keep masking far below the cost of a model call
    on a 152k-token vocabulary; each one gives exactly the mask of the
    reference definition (every usable token whose whole text the
    grammar accepts):

    - inside a JSON string, a token without quote, backslash or control
      character is accepted iff it fits in the remaining length: that
      test is one vectorized numpy expression. Only the few tokens that
      contain a quote or a backslash go through the grammar;
    - elsewhere, tokens are grouped by first character: a group whose
      first character the grammar refuses is skipped as a whole;
    - those masks are cached per grammar state (LRU). The selection
      grammar and the arguments grammar of a function go through the
      same states for every prompt, so most of them are computed once.

    Attributes:
        vocab: The precomputed vocabulary.
        cache_size: Maximum number of cached masks (one mask is
            vocab.size bytes).
    """

    model_config = ConfigDict(arbitrary_types_allowed=True)

    vocab: Vocabulary
    cache_size: int = 256

    _lengths: NDArray[np.int64] = PrivateAttr()
    _plain: Mask = PrivateAttr()
    _delimiter_ids: tuple[int, ...] = PrivateAttr()
    _groups: dict[str, tuple[int, ...]] = PrivateAttr()
    _cache: "OrderedDict[SequenceGrammar, Mask]" = PrivateAttr()

    def model_post_init(self, context: Any, /) -> None:
        """Precompute the per-token tables used by every mask."""
        size = self.vocab.size
        lengths = np.zeros(size, dtype=np.int64)
        plain = np.zeros(size, dtype=np.bool_)
        delimiter_ids: list[int] = []
        groups: dict[str, list[int]] = {}
        for token_id, text in enumerate(self.vocab.token_text):
            if not text:
                continue
            lengths[token_id] = len(text)
            groups.setdefault(text[0], []).append(token_id)
            if '"' in text or "\\" in text:
                delimiter_ids.append(token_id)
            elif min(text) >= " ":
                plain[token_id] = True
        self._lengths = lengths
        self._plain = plain
        self._delimiter_ids = tuple(delimiter_ids)
        self._groups = {
            char: tuple(ids) for char, ids in groups.items()
        }
        self._cache = OrderedDict()

    def allowed_mask(self, grammar: SequenceGrammar) -> Mask:
        """Return the mask of tokens whose whole text the grammar accepts.

        Args:
            grammar: Current grammar state.

        Returns:
            A read-only boolean array of length vocab.size.
        """
        piece = grammar.pieces[grammar.index]
        if isinstance(piece, StringPiece) and piece.phase == "inside":
            return self._inside_string_mask(grammar, piece)
        cached = self._cache.get(grammar)
        if cached is not None:
            self._cache.move_to_end(grammar)
            return cached
        mask = self._grouped_mask(grammar)
        mask.flags.writeable = False
        self._cache[grammar] = mask
        if len(self._cache) > self.cache_size:
            self._cache.popitem(last=False)
        return mask

    def _inside_string_mask(
        self, grammar: SequenceGrammar, piece: StringPiece
    ) -> Mask:
        """Mask tokens that continue (or close) the current JSON string."""
        remaining = piece.max_chars - piece.length
        mask = self._plain & (self._lengths <= remaining)
        for token_id in self._delimiter_ids:
            text = self.vocab.token_text[token_id]
            if text is not None and grammar.advance_text(text) is not None:
                mask[token_id] = True
        return mask

    def _grouped_mask(self, grammar: SequenceGrammar) -> Mask:
        """Test the tokens of every first character the grammar accepts."""
        mask = np.zeros(self.vocab.size, dtype=np.bool_)
        for first_char, token_ids in self._groups.items():
            after_first = grammar.advance_char(first_char)
            if after_first is None:
                continue
            for token_id in token_ids:
                text = self.vocab.token_text[token_id]
                if text is None:
                    continue
                if len(text) == 1:
                    mask[token_id] = True
                elif after_first.advance_text(text[1:]) is not None:
                    mask[token_id] = True
        return mask


class GenerationResult(BaseModel):
    """Output of one constrained generation.

    Attributes:
        text: The generated text, complete for the grammar.
        token_ids: Ids appended after the context, forced ones included.
        model_calls: Number of calls to the backend.
    """

    text: str
    token_ids: list[int]
    model_calls: int


class ConstrainedGenerator(BaseModel):
    """Run the loop: forced text, or logits, mask, choice, advance.

    Attributes:
        backend: Source of logits and canonical tokenization.
        vocab: Text of every token id.
        masker: Mask computer, shared across generations.
        debug: Print each step: forced or chosen text, and the best
            tokens before masking (what the model wanted).
    """

    model_config = ConfigDict(arbitrary_types_allowed=True)

    backend: LogitsBackend
    vocab: Vocabulary
    masker: MaskComputer
    debug: bool = False

    def generate(
        self, prompt_ids: list[int], grammar: SequenceGrammar
    ) -> GenerationResult:
        """Generate until the grammar is complete.

        At each step: if the grammar has forced text, append its
        canonical encoding without calling the model; otherwise get the
        logits, mask them, pick a token, advance the grammar with its
        text.

        Args:
            prompt_ids: Encoded context.
            grammar: Grammar in its initial state.

        Returns:
            The generation result.

        Raises:
            GenerationError: No token is allowed at some step, or the
                text grows beyond grammar.max_length() as measured at the
                start (both would be bugs in a piece).
        """
        max_length = grammar.max_length()
        current = grammar
        token_ids: list[int] = []
        parts: list[str] = []
        text_length = 0
        model_calls = 0

        while not current.is_complete():
            forced = self.collect_forced(current)
            if forced is not None:
                forced_ids, current = self.append_forced(forced, current)
                token_ids.extend(forced_ids)
                parts.append(forced)
                text_length += len(forced)
                if self.debug:
                    print(f"forced {forced!r}")
            else:
                raw_logits = self.backend.next_logits(
                    prompt_ids + token_ids
                )
                model_calls += 1
                logits = np.asarray(
                    raw_logits, dtype=np.float64
                )[: self.vocab.size]
                mask = self.masker.allowed_mask(current)
                token_id = self.pick_token(logits, mask)
                token_text = self.vocab.text_of(token_id)
                if not token_text:
                    raise GenerationError(
                        f"chosen token {token_id} has no text"
                    )
                next_grammar = current.advance_text(token_text)
                if next_grammar is None:
                    raise GenerationError(
                        f"grammar refused allowed token {token_id}: "
                        f"{token_text!r}"
                    )
                token_ids.append(token_id)
                parts.append(token_text)
                text_length += len(token_text)
                if self.debug:
                    self._debug_choice(logits, token_text)
                current = next_grammar

            if text_length > max_length:
                raise GenerationError(
                    "generation exceeded grammar.max_length(): "
                    f"{text_length} > {max_length}"
                )

        return GenerationResult(
            text="".join(parts),
            token_ids=token_ids,
            model_calls=model_calls,
        )

    def collect_forced(self, grammar: SequenceGrammar) -> str | None:
        """Join every forced segment that follows, up to the next choice.

        '{"name":', ' ' and the opening quote are three forced pieces;
        encoded together they give the tokenizer's natural split
        ('":', ' "'), the one the model saw during training, at no
        model call.

        Args:
            grammar: Current grammar state.

        Returns:
            The joined forced text, or None when the model must choose.

        Raises:
            GenerationError: The grammar refuses its own forced text.
        """
        parts: list[str] = []
        current = grammar
        forced = current.forced_text()
        while forced is not None:
            next_grammar = current.advance_text(forced)
            if next_grammar is None:
                raise GenerationError(
                    f"grammar refused forced text {forced!r}"
                )
            parts.append(forced)
            current = next_grammar
            if current.is_complete():
                break
            forced = current.forced_text()
        return "".join(parts) or None

    def append_forced(
        self, text: str, grammar: SequenceGrammar
    ) -> tuple[list[int], SequenceGrammar]:
        """Encode forced text canonically and advance the grammar by it.

        Args:
            text: Text the grammar imposes.
            grammar: Current grammar state.

        Returns:
            The ids to append and the new grammar state.

        Raises:
            GenerationError: The grammar refuses the encoded text.
        """
        next_grammar = grammar.advance_text(text)
        if next_grammar is None:
            raise GenerationError(
                f"grammar refused forced text {text!r}"
            )
        return self.backend.encode(text), next_grammar

    def pick_token(self, logits: Logits, mask: Mask) -> int:
        """Greedy choice among allowed tokens.

        Never argmax an all -inf vector: numpy would silently return 0.

        Args:
            logits: Raw scores.
            mask: Allowed tokens.

        Returns:
            The chosen token id.

        Raises:
            GenerationError: The mask allows nothing.
        """
        if not np.any(mask):
            raise GenerationError("no token is allowed by the grammar")
        return int(np.argmax(apply_mask(logits, mask)))

    def _debug_choice(self, logits: Logits, token_text: str) -> None:
        """Print the chosen token and the model's best unmasked tokens."""
        count = min(5, logits.size)
        best = np.argsort(logits)[-count:][::-1]
        descriptions = [
            repr(self.vocab.text_of(int(token_id)))
            for token_id in best
            if 0 <= int(token_id) < self.vocab.size
        ]
        print(
            f"chose {token_text!r}; best before mask: "
            f"{', '.join(descriptions)}"
        )
