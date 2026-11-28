"""Orchestration: two separate generations per prompt."""

import sys
import time
from collections.abc import Sequence

from pydantic import BaseModel, ConfigDict

from .config import Config, Limits
from .constraints.grammar import (
    build_arguments_grammar,
    build_selection_grammar,
    parse_arguments,
)
from .decoding import ConstrainedGenerator, MaskComputer
from .errors import GenerationError
from .llm.backend import LogitsBackend
from .llm.sdk_backend import SdkBackend
from .llm.vocabulary import Vocabulary
from .models import ArgValue, FunctionCallResult, FunctionDefinition
from .models import PromptItem
from .normalization import normalize_arguments
from .prompting import build_extraction_prompt, build_selection_prompt
from pathlib import Path


class PromptFailure(BaseModel):
    """A prompt that could not be processed.

    Attributes:
        prompt: The original request.
        reason: Readable cause, printed in the final summary.
    """

    model_config = ConfigDict(frozen=True)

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

    model_config = ConfigDict(frozen=True)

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

        Measure the logits size with one call on a short input: it also
        warms the model up before the first prompt.

        Args:
            config: Runtime configuration.
            functions: Validated function definitions.

        Returns:
            A ready pipeline.

        Raises:
            ModelLoadError: The model or its vocabulary cannot be loaded.
        """
        backend = SdkBackend.load(config.model_name)
        print("Modèle chargé.", file=sys.stderr)
        warmup_ids = backend.encode("warmup")
        logits = backend.next_logits(warmup_ids)
        logits_size = len(logits)
        print(
            f"Échauffement terminé. Taille des logits : {logits_size}.",
            file=sys.stderr,
        )

        vocab_path = Path(backend.vocab_path())
        vocab = Vocabulary.build(vocab_path, logits_size)
        print(
            "Vocabulaire construit : "
            f"{len(vocab.excluded_ids)} ids exclus sur {vocab.size}.",
            file=sys.stderr,
        )
        masker = MaskComputer(vocab=vocab)
        generator = ConstrainedGenerator(
            backend=backend,
            vocab=vocab,
            masker=masker,
            debug=config.debug,
        )
        return cls(
            functions=tuple(functions),
            backend=backend,
            generator=generator,
            limits=config.limits,
        )

    def select_function(self, request: str) -> tuple[FunctionDefinition, int]:
        """Generation 1: the model picks a name among the known ones.

        Args:
            request: The user's request.

        Returns:
            The chosen definition and the number of model calls.

        Raises:
            GenerationError: Generation failed.
        """
        prompt = build_selection_prompt(self.functions, request)
        prompt_ids = self.backend.encode(prompt.render())
        grammar = build_selection_grammar(self.functions)
        result = self.generator.generate(prompt_ids, grammar)
        name = result.text.rstrip('"')
        for function in self.functions:
            if function.name == name:
                return function, result.model_calls
        raise GenerationError(
            f"selected unknown function {name!r}"
        )

    def extract_arguments(
        self, request: str, function: FunctionDefinition
    ) -> tuple[dict[str, ArgValue], int]:
        """Generation 2: the arguments of the chosen function only.

        Args:
            request: The user's request.
            function: The function chosen by generation 1.

        Returns:
            One typed value per parameter, and the number of model calls.

        Raises:
            GenerationError: Generation failed.
        """
        prompt = build_extraction_prompt(function, request)
        prompt_ids = self.backend.encode(prompt.render())
        grammar = build_arguments_grammar(function, self.limits)
        result = self.generator.generate(prompt_ids, grammar)
        parameters = parse_arguments(result.text, function)
        normalized = normalize_arguments(request, parameters)
        return normalized, result.model_calls

    def process(self, item: PromptItem) -> FunctionCallResult:
        """Select, extract, assemble; the prompt is copied verbatim."""
        function, _ = self.select_function(item.prompt)
        parameters, _ = self.extract_arguments(item.prompt, function)
        return FunctionCallResult(
            prompt=item.prompt,
            name=function.name,
            parameters=parameters,
        )

    def run(self, items: Sequence[PromptItem]) -> RunReport:
        """Process every prompt; one failure never stops the others.

        Args:
            items: Validated prompts.

        Returns:
            Results, failures and counters.
        """
        results: list[FunctionCallResult] = []
        failures: list[PromptFailure] = []
        model_calls = 0
        start = time.perf_counter()
        total = len(items)
        for index, item in enumerate(items, 1):
            try:
                function, calls1 = self.select_function(item.prompt)
                parameters, calls2 = self.extract_arguments(
                    item.prompt, function
                )
                model_calls += calls1 + calls2
                results.append(
                    FunctionCallResult(
                        prompt=item.prompt,
                        name=function.name,
                        parameters=parameters,
                    )
                )
                params_str = ", ".join(
                    f"{k}={v!r}" for k, v in parameters.items()
                )
                print(
                    f"[{index}/{total}] {item.prompt!r} -> "
                    f"{function.name}({params_str})"
                )
            except GenerationError as error:
                failures.append(
                    PromptFailure(prompt=item.prompt, reason=str(error))
                )
                print(
                    f"[{index}/{total}] {item.prompt!r} -> ÉCHEC: {error}",
                    file=sys.stderr,
                )
        elapsed = time.perf_counter() - start
        return RunReport(
            results=results,
            failures=failures,
            model_calls=model_calls,
            elapsed_seconds=elapsed,
        )
