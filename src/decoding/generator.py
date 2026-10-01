"""The constrained generation loop."""

from pydantic import BaseModel, ConfigDict, Field

from ..constraints.sequence import SequenceGrammar
from ..llm.backend import Logits, LogitsBackend
from ..llm.vocabulary import Vocabulary
from .masking import Mask, MaskComputer


class StepTrace(BaseModel):
    """What happened at one generation step (debug mode only).

    Attributes:
        step: Step number, from 0.
        forced: True if text was appended without calling the model.
        chosen: Text appended at this step.
        wanted: Best tokens before masking, with their logits.
        allowed: Best tokens after masking, with their logits.
    """

    step: int
    forced: bool
    chosen: str
    wanted: list[tuple[str, float]] = Field(default_factory=list)
    allowed: list[tuple[str, float]] = Field(default_factory=list)


class GenerationResult(BaseModel):
    """Output of one constrained generation.

    Attributes:
        text: The generated text, complete for the grammar.
        token_ids: Ids appended after the context, forced ones included.
        model_calls: Number of calls to the backend.
        forced_closing: True if the token budget ran out.
        trace: Step traces, empty unless tracing is enabled.
    """

    text: str
    token_ids: list[int]
    model_calls: int
    forced_closing: bool
    trace: list[StepTrace] = Field(default_factory=list)


class ConstrainedGenerator(BaseModel):
    """Run the loop: forced text, or logits, mask, choice, advance.

    Attributes:
        backend: Source of logits and canonical tokenization.
        vocab: Text of every token id.
        masker: Mask computer, shared across generations for its cache.
        max_new_tokens: Token budget of one generation.
        trace_enabled: Record a StepTrace at every step.
    """

    model_config = ConfigDict(arbitrary_types_allowed=True)

    backend: LogitsBackend
    vocab: Vocabulary
    masker: MaskComputer
    max_new_tokens: int
    trace_enabled: bool = False

    def generate(
        self, prompt_ids: list[int], grammar: SequenceGrammar
    ) -> GenerationResult:
        """Generate until the grammar is complete.

        At each step: if the grammar has forced text, append its
        canonical encoding without calling the model; otherwise get the
        logits, mask them, pick a token, advance the grammar with its
        text. When the budget runs out, close forcefully.

        Args:
            prompt_ids: Encoded context.
            grammar: Grammar in its initial state.

        Returns:
            The generation result.

        Raises:
            GenerationError: No token is allowed at some step.
        """
        raise NotImplementedError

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
        raise NotImplementedError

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
        raise NotImplementedError

    def top_tokens(
        self, logits: Logits, k: int
    ) -> list[tuple[str, float]]:
        """Return the k best tokens as (text, logit), for traces."""
        raise NotImplementedError
