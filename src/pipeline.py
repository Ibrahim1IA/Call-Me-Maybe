"""Prompt construction and two-step constrained decoding pipeline."""

import json
import sys
import time
from collections.abc import Callable, Sequence
from pathlib import Path

import numpy as np
from pydantic import BaseModel, ConfigDict

from .constraints import check_field, parse_arguments
from .errors import CallMeMaybeError, GenerationError
from .llm import LLMModel, Vocabulary
from .models import (
    ArgValue,
    Config,
    FunctionCallResult,
    FunctionDefinition,
    PromptItem,
)

SELECTION_SYSTEM = (
    "You are a function-calling assistant. Read the user request and "
    "choose the one function of the catalogue that performs it. Answer "
    "with the function name only, between double quotes."
)

EXTRACTION_SYSTEM = (
    "Write the arguments of the function as one JSON object. Copy "
    "strings exactly, without their quotes. A regex argument is a "
    "pattern that matches anywhere. A symbol described in words is "
    "written as the symbol itself."
)

_REPLACE_SIG = (
    "Function: fn_replace(text: string, pattern: string, "
    "replacement: string)\n"
)

EXTRACTION_EXAMPLES: tuple[tuple[str, str], ...] = (
    (
        _REPLACE_SIG + "Request: Replace the letters x, y and z with dashes "
        "in 'lazy fox'",
        '{"text": "lazy fox", "pattern": "[xyz]", "replacement": "-"}',
    ),
    (
        _REPLACE_SIG + "Request: Delete the numbers from 'a 12 b 345'",
        '{"text": "a 12 b 345", "pattern": "\\\\d+", "replacement": ""}',
    ),
)


def _signature(function: FunctionDefinition) -> str:
    """Format 'name(param: type, ...)' for prompts."""
    params = ", ".join(
        f"{name}: {spec.type}" for name, spec in function.parameters.items()
    )
    return f"{function.name}({params})"


def _encode_safe(backend: LLMModel, text: str) -> list[int]:
    """Split after every '<' so user text cannot forge special tokens."""
    ids: list[int] = []
    start = 0
    for idx, char in enumerate(text):
        if char == "<":
            ids.extend(backend.encode(text[start:idx + 1]))
            start = idx + 1
    if start < len(text):
        ids.extend(backend.encode(text[start:]))
    return ids


def build_chat_ids(
    backend: LLMModel,
    system: str,
    user: str,
    examples: Sequence[tuple[str, str]] = (),
    assistant_prefix: str = "",
) -> list[int]:
    """Encode a Qwen3 non-thinking ChatML conversation into token IDs."""
    ids = backend.encode("<|im_start|>system\n")
    ids.extend(_encode_safe(backend, system))
    ids.extend(backend.encode("<|im_end|>\n"))
    for ex_user, ex_assistant in examples:
        ids.extend(backend.encode("<|im_start|>user\n"))
        ids.extend(_encode_safe(backend, ex_user))
        ids.extend(backend.encode("<|im_end|>\n<|im_start|>assistant\n"))
        ids.extend(_encode_safe(backend, ex_assistant))
        ids.extend(backend.encode("<|im_end|>\n"))
    ids.extend(backend.encode("<|im_start|>user\n"))
    ids.extend(_encode_safe(backend, user))
    ids.extend(backend.encode("<|im_end|>\n"))
    ids.extend(
        backend.encode("<|im_start|>assistant\n<think>\n\n</think>\n\n")
    )
    if assistant_prefix:
        ids.extend(backend.encode(assistant_prefix))
    return ids


class PromptFailure(BaseModel):
    """Record of a prompt that failed during processing."""

    model_config = ConfigDict(frozen=True)

    prompt: str
    reason: str


class RunReport(BaseModel):
    """Summary of a full pipeline execution."""

    model_config = ConfigDict(frozen=True)

    results: list[FunctionCallResult]
    failures: list[PromptFailure]
    model_calls: int
    elapsed_seconds: float


class FunctionCallingPipeline(BaseModel):
    """Two-step pipeline: select function name, then extract arguments."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    functions: tuple[FunctionDefinition, ...]
    backend: LLMModel
    vocab: Vocabulary
    debug: bool = False

    @classmethod
    def build(
        cls, config: Config, functions: Sequence[FunctionDefinition]
    ) -> "FunctionCallingPipeline":
        """Load the model and vocabulary once and assemble the pipeline."""
        print(f"Loading model {config.model_name}...", file=sys.stderr)
        backend = LLMModel.load(config.model_name)
        logits_size = len(backend.next_logits(backend.encode("warmup")))
        vocab = Vocabulary.build(Path(backend.vocab_path()), logits_size)
        return cls(
            functions=tuple(functions),
            backend=backend,
            vocab=vocab,
            debug=config.debug,
        )

    def _pick_next_token(
        self, context_ids: list[int], is_allowed: Callable[[str], bool]
    ) -> tuple[int, str]:
        """Compute logits, mask invalid tokens, and return greedy best."""
        raw_logits = self.backend.next_logits(context_ids)
        logits = raw_logits[: self.vocab.size].copy()
        mask = np.array(
            [
                text is not None and is_allowed(text)
                for text in self.vocab.token_text
            ],
            dtype=np.bool_,
        )
        if not np.any(mask):
            raise GenerationError("no token is allowed by the grammar")
        logits[~mask] = -np.inf
        token_id = int(np.argmax(logits))
        token_text = self.vocab.token_text[token_id]
        if not token_text:
            raise GenerationError(f"chosen token {token_id} has no text")
        if self.debug:
            print(f"chose {token_text!r}")
        return token_id, token_text

    def select_function(self, request: str) -> tuple[FunctionDefinition, int]:
        """Step 1: constrain generation to pick one function name."""
        catalogue = "\n".join(
            f"- {_signature(fn)}: {fn.description}" for fn in self.functions
        )
        user = f"Catalogue:\n{catalogue}\n\nRequest: {request}"
        context_ids = build_chat_ids(
            self.backend, SELECTION_SYSTEM, user, assistant_prefix='"'
        )
        targets = [f'"{fn.name}"' for fn in self.functions]
        generated = '"'
        calls = 0

        while generated not in targets:
            token_id, token_text = self._pick_next_token(
                context_ids,
                lambda tok: any(
                    target.startswith(generated + tok) for target in targets
                ),
            )
            calls += 1
            context_ids.append(token_id)
            generated += token_text

        chosen_name = generated[1:-1]
        for function in self.functions:
            if function.name == chosen_name:
                return function, calls
        raise GenerationError(f"selected unknown function {chosen_name!r}")

    def extract_arguments(
        self, request: str, function: FunctionDefinition
    ) -> tuple[dict[str, ArgValue], int]:
        """Step 2: constrain generation to fill the chosen schema."""
        if not function.parameters:
            return {}, 0

        user = (
            f"Function: {_signature(function)}\n"
            f"Description: {function.description}\n"
            f"Request: {request}"
        )
        context_ids = build_chat_ids(
            self.backend,
            EXTRACTION_SYSTEM,
            user,
            examples=EXTRACTION_EXAMPLES,
        )
        params = list(function.parameters.items())
        first_sep = "{" + json.dumps(params[0][0], ensure_ascii=False) + ":"
        context_ids.extend(self.backend.encode(first_sep))
        full_json = first_sep
        carry = ""
        calls = 0

        for idx, (_, spec) in enumerate(params):
            next_sep = (
                ", " + json.dumps(params[idx + 1][0], ensure_ascii=False) + ":"
                if idx + 1 < len(params)
                else "}"
            )
            field_text = carry
            while True:
                valid, done_carry = check_field(
                    field_text, spec.type, next_sep
                )
                if valid and done_carry is not None:
                    consumed = (
                        field_text[: -len(done_carry)]
                        if done_carry
                        else field_text
                    )
                    full_json += consumed
                    carry = done_carry
                    break
                token_id, token_text = self._pick_next_token(
                    context_ids,
                    lambda tok: check_field(
                        field_text + tok, spec.type, next_sep
                    )[0],
                )
                calls += 1
                context_ids.append(token_id)
                field_text += token_text

        return parse_arguments(full_json, function), calls

    def process(self, item: PromptItem) -> tuple[FunctionCallResult, int]:
        """Process one prompt end-to-end."""
        function, selection_calls = self.select_function(item.prompt)
        parameters, extraction_calls = self.extract_arguments(
            item.prompt, function
        )
        result = FunctionCallResult(
            prompt=item.prompt, name=function.name, parameters=parameters
        )
        return result, selection_calls + extraction_calls

    def run(self, items: Sequence[PromptItem]) -> RunReport:
        """Process all prompts, isolating individual failures."""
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
