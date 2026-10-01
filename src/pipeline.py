"""Orchestration: two separate generations per prompt."""

from collections.abc import Sequence

from pydantic import BaseModel, ConfigDict

from .config import Config, Limits
from .decoding.generator import ConstrainedGenerator
from .llm.backend import LogitsBackend
from .models import ArgValue, FunctionCallResult, FunctionDefinition
from .models import PromptItem


class PromptFailure(BaseModel):
    """A prompt that could not be processed.

    Attributes:
        prompt: The original request.
        reason: Readable cause, printed in the final summary.
    """

    prompt: str
    reason: str


class RunReport(BaseModel):
    """Outcome of a whole run.

    Attributes:
        results: One entry per successful prompt, in input order.
        failures: Prompts left out of the output, with their cause.
        model_calls: Total calls to the backend.
        elapsed_seconds: Wall-clock time of the run.
    """

    results: list[FunctionCallResult]
    failures: list[PromptFailure]
    model_calls: int
    elapsed_seconds: float


class FunctionCallingPipeline(BaseModel):
    """Select a function, then extract its arguments, for each prompt.

    Attributes:
        functions: Available functions, in file order.
        backend: Model backend, loaded once.
        generator: Constrained generator shared by both generations.
        limits: Generation bounds.
    """

    model_config = ConfigDict(arbitrary_types_allowed=True)

    functions: tuple[FunctionDefinition, ...]
    backend: LogitsBackend
    generator: ConstrainedGenerator
    limits: Limits

    @classmethod
    def build(
        cls, config: Config, functions: Sequence[FunctionDefinition]
    ) -> "FunctionCallingPipeline":
        """Load the model once, then build vocabulary, masker, generator.

        Args:
            config: Runtime configuration.
            functions: Validated function definitions.

        Returns:
            A ready pipeline.

        Raises:
            ModelLoadError: The model or its vocabulary cannot be loaded.
        """
        raise NotImplementedError

    def select_function(self, request: str) -> FunctionDefinition:
        """Generation 1: the model picks a name among the known ones.

        Args:
            request: The user's request.

        Returns:
            The chosen definition.

        Raises:
            GenerationError: Generation failed.
        """
        raise NotImplementedError

    def extract_arguments(
        self, request: str, function: FunctionDefinition
    ) -> dict[str, ArgValue]:
        """Generation 2: the arguments of the chosen function only.

        Args:
            request: The user's request.
            function: The function chosen by generation 1.

        Returns:
            One typed value per parameter.

        Raises:
            GenerationError: Generation failed.
        """
        raise NotImplementedError

    def process(self, item: PromptItem) -> FunctionCallResult:
        """Select, extract, assemble; the prompt is copied verbatim."""
        raise NotImplementedError

    def run(self, items: Sequence[PromptItem]) -> RunReport:
        """Process every prompt; one failure never stops the others.

        Args:
            items: Validated prompts.

        Returns:
            Results, failures and counters.
        """
        raise NotImplementedError
