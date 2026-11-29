"""Orchestration: two separate generations per prompt."""

import sys
import time
from collections.abc import Sequence
from pathlib import Path

from pydantic import BaseModel, ConfigDict

from .config import Config, Limits
from .constraints.grammar import (
    build_arguments_grammar,
    build_selection_grammar,
    parse_arguments,
)
from .decoding import ConstrainedGenerator, MaskComputer
from .errors import CallMeMaybeError, GenerationError
from .llm.backend import LogitsBackend
from .llm.sdk_backend import SdkBackend
from .llm.vocabulary import Vocabulary
from .models import ArgValue, FunctionCallResult, FunctionDefinition
from .models import PromptItem
from .prompting import (
    ChatPrompt,
    build_extraction_prompt,
    build_selection_prompt,
    split_special_markers,
)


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

        The logits size is measured with one call on a short input: it
        also warms the model up before the first prompt.

        Args:
            config: Runtime configuration.
            functions: Validated function definitions.

        Returns:
            A ready pipeline.

        Raises:
            ModelLoadError: The model or its vocabulary cannot be loaded.
        """
        print(f"Loading model {config.model_name}...", file=sys.stderr)
        backend = SdkBackend.load(config.model_name)
        logits_size = len(backend.next_logits(backend.encode("warmup")))
        vocab = Vocabulary.build(Path(backend.vocab_path()), logits_size)
        print(
            f"Vocabulary ready: {vocab.size} ids, "
            f"{len(vocab.excluded_ids)} excluded.",
            file=sys.stderr,
        )
        return cls.from_backend(backend, vocab, functions, config)

    @classmethod
    def from_backend(
        cls,
        backend: LogitsBackend,
        vocab: Vocabulary,
        functions: Sequence[FunctionDefinition],
        config: Config,
    ) -> "FunctionCallingPipeline":
        """Assemble a pipeline around an already loaded backend.

        Args:
            backend: Any logits backend (the real model, or a fake one).
            vocab: Vocabulary matching the backend.
            functions: Validated function definitions.
            config: Runtime configuration.

        Returns:
            A ready pipeline.
        """
        generator = ConstrainedGenerator(
            backend=backend,
            vocab=vocab,
            masker=MaskComputer(vocab=vocab),
            debug=config.debug,
        )
        return cls(
            functions=tuple(functions),
            backend=backend,
            generator=generator,
            limits=config.limits,
        )

    def encode_prompt(self, prompt: ChatPrompt) -> list[int]:
        """Encode a chat prompt, never parsing markers inside content.

        Chat markup is encoded as is, so that "<|im_start|>" becomes its
        control token. Content from the input files is cut by
        split_special_markers first: a request that contains a literal
        "<|im_end|>" stays plain text for the model.

        Args:
            prompt: The conversation to encode.

        Returns:
            The token ids of the whole context.
        """
        token_ids: list[int] = []
        for text, is_markup in prompt.segments():
            parts = [text] if is_markup else split_special_markers(text)
            for part in parts:
                token_ids.extend(self.backend.encode(part))
        return token_ids

    def shared_name_prefix(self) -> tuple[list[int], str]:
        """Return the tokens every function name starts with, and their text.

        Each name is encoded on its own; the longest common prefix of
        those token lists is the same whatever function the model picks,
        so it is appended without a model call. It is cut on token
        boundaries, never inside a token: "fn_add_numbers" and
        "fn_greet" are 'fn' + '_add'... and 'fn' + '_g'..., so only 'fn'
        is shared, and the model still writes '_add' as one natural
        token. With a single function, the whole name is shared.

        Returns:
            The shared token ids and the text they spell.
        """
        encodings = [
            self.backend.encode(function.name) for function in self.functions
        ]
        shared: list[int] = []
        for column in zip(*encodings):
            if any(token_id != column[0] for token_id in column):
                break
            shared.append(column[0])
        texts = [self.generator.vocab.text_of(token_id) for token_id in shared]
        if any(text is None for text in texts):
            return [], ""
        return shared, "".join(text for text in texts if text is not None)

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
        grammar = build_selection_grammar(self.functions)
        prefix_ids, prefix_text = self.shared_name_prefix()
        after_prefix = grammar.advance_text(prefix_text)
        if after_prefix is None:
            raise GenerationError(f"shared prefix {prefix_text!r} refused")
        result = self.generator.generate(
            self.encode_prompt(prompt) + prefix_ids, after_prefix
        )
        # The grammar ends with the closing quote: drop exactly that one.
        name = prefix_text + result.text[:-1]
        for function in self.functions:
            if function.name == name:
                return function, result.model_calls
        raise GenerationError(f"selected unknown function {name!r}")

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
        grammar = build_arguments_grammar(function, self.limits)
        result = self.generator.generate(self.encode_prompt(prompt), grammar)
        return parse_arguments(result.text, function), result.model_calls

    def process(self, item: PromptItem) -> tuple[FunctionCallResult, int]:
        """Select, extract, assemble; the prompt is copied verbatim.

        Args:
            item: One validated prompt.

        Returns:
            The result and the number of model calls it took.

        Raises:
            GenerationError: One of the two generations failed.
        """
        function, selection_calls = self.select_function(item.prompt)
        parameters, extraction_calls = self.extract_arguments(
            item.prompt, function
        )
        result = FunctionCallResult(
            prompt=item.prompt, name=function.name, parameters=parameters
        )
        return result, selection_calls + extraction_calls

    def run(self, items: Sequence[PromptItem]) -> RunReport:
        """Process every prompt; one failure never stops the others.

        Failure policy: decoding is greedy, so retrying would give the
        same text. A prompt that fails is left out of the output file
        and reported, with its cause, on stderr and in the report.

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
                result, calls = self.process(item)
            except CallMeMaybeError as error:
                reason = str(error)
            except Exception as error:
                reason = f"unexpected {type(error).__name__}: {error}"
            else:
                model_calls += calls
                results.append(result)
                params = ", ".join(
                    f"{key}={value!r}"
                    for key, value in result.parameters.items()
                )
                print(
                    f"[{index}/{total}] {item.prompt!r} -> "
                    f"{result.name}({params})"
                )
                continue
            failures.append(PromptFailure(prompt=item.prompt, reason=reason))
            print(
                f"[{index}/{total}] {item.prompt!r} -> FAILED: {reason}",
                file=sys.stderr,
            )
        return RunReport(
            results=results,
            failures=failures,
            model_calls=model_calls,
            elapsed_seconds=time.perf_counter() - start,
        )
