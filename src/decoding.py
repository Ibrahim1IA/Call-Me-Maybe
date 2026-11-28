"""Constrained decoding: masking, then the generation loop."""

from typing import TypeAlias, cast

import numpy as np
from numpy.typing import NDArray
from pydantic import BaseModel, ConfigDict

from .constraints.grammar import SequenceGrammar
from .constraints.pieces import NameChoice, StringPiece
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

    Start without any cache: test every non-excluded id. Measure the
    time of allowed_mask against the time of one model call (step 1);
    add a cache keyed on the grammar state only if the mask weighs
    (guide, phase 6).

    Attributes:
        vocab: The precomputed vocabulary.
    """

    model_config = ConfigDict(arbitrary_types_allowed=True)

    vocab: Vocabulary

    def allowed_mask(self, grammar: SequenceGrammar) -> Mask:
        """Return the mask of tokens whose whole text the grammar accepts.

        Most generation steps happen inside a JSON string or while typing
        a function name. For those two pieces, a direct check avoids
        constructing one pydantic model per character and per token,
        which dominates the masking time on a 152k-token vocabulary.
        Tokens that may cross a piece boundary (a quote or a backslash)
        still go through the generic grammar transition.

        Args:
            grammar: Current grammar state.

        Returns:
            A boolean array of length vocab.size.
        """
        piece = grammar.pieces[grammar.index]
        if isinstance(piece, StringPiece) and piece.phase == "inside":
            return self._inside_string_mask(grammar, piece)
        if isinstance(piece, NameChoice):
            return self._name_choice_mask(grammar, piece)
        return self._generic_mask(grammar)

    def _inside_string_mask(
        self, grammar: SequenceGrammar, piece: StringPiece
    ) -> Mask:
        """Mask tokens that continue a JSON string without closing it."""
        mask = np.zeros(self.vocab.size, dtype=np.bool_)
        remaining = piece.max_chars - piece.length
        for token_id, text in enumerate(self.vocab.token_text):
            if not text:
                continue
            if '"' in text or "\\" in text:
                mask[token_id] = grammar.advance_text(text) is not None
            elif len(text) <= remaining and min(text) >= " ":
                mask[token_id] = True
        return mask

    def _name_choice_mask(
        self, grammar: SequenceGrammar, piece: NameChoice
    ) -> Mask:
        """Mask tokens whose text extends a candidate function name."""
        prefixes = {
            name[:length]
            for name in piece.names
            for length in range(len(name) + 1)
        }
        mask = np.zeros(self.vocab.size, dtype=np.bool_)
        for token_id, text in enumerate(self.vocab.token_text):
            if not text:
                continue
            if '"' in text or "\\" in text:
                mask[token_id] = grammar.advance_text(text) is not None
            elif piece.typed + text in prefixes:
                mask[token_id] = True
        return mask

    def _generic_mask(self, grammar: SequenceGrammar) -> Mask:
        """Test every token with the full grammar transition."""
        mask = np.zeros(self.vocab.size, dtype=np.bool_)
        for token_id, text in enumerate(self.vocab.token_text):
            if not text:
                continue
            mask[token_id] = grammar.advance_text(text) is not None
        return mask

    def is_allowed(self, grammar: SequenceGrammar, token_id: int) -> bool:
        """Test one token: feed its whole text to the grammar."""
        text = self.vocab.text_of(token_id)
        if not text:
            return False
        return grammar.advance_text(text) is not None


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
            forced = current.forced_text()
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
