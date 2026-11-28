"""Contexts of the two generations, in Qwen3's chat format.

Nothing here depends on the functions of the provided input files: the
catalogue, the parameter list and the request are inserted as data, and
the few-shot examples use fictitious functions that never appear in the
definitions file.
"""

from collections.abc import Sequence

from pydantic import BaseModel, ConfigDict

from .models import FunctionDefinition

PromptSegment = tuple[str, bool]
"""A piece of rendered prompt and whether it is chat markup (True) or
content coming from the input files (False)."""

SELECTION_SYSTEM = (
    "You are a function-calling assistant. Read the user request and "
    "choose the one function of the catalogue that performs it. Answer "
    "with the function name only, between double quotes."
)

EXTRACTION_SYSTEM = (
    "Extract the arguments of the given function from the request. "
    "Answer with one JSON object with exactly the listed parameters. "
    "Copy strings exactly as written, without their quotes. A regex "
    "parameter gets a pattern that matches anywhere, never a "
    "description."
)

_REPLACE = (
    "Function: fn_replace_all(text: string, pattern: string, "
    "replacement: string)\n"
    "Description: Replace every match of a regex pattern.\n"
)

EXTRACTION_EXAMPLES: tuple[tuple[str, str], ...] = (
    (
        _REPLACE + "Request: Replace the letters x, y and z with dashes "
        "in 'lazy fox'",
        '{"text": "lazy fox", "pattern": "[xyz]", "replacement": "-"}',
    ),
    (
        _REPLACE + "Request: Delete the numbers from 'a 12 b 345'",
        '{"text": "a 12 b 345", "pattern": "\\\\d+", "replacement": ""}',
    ),
    (
        "Function: fn_power(base: number, exponent: number)\n"
        "Description: Raise a number to a power.\n"
        "Request: What is -2.5 raised to the power of 3?",
        '{"base": -2.5, "exponent": 3}',
    ),
)
"""Few-shot turns (user, assistant) on fictitious functions only."""


def split_special_markers(text: str) -> list[str]:
    """Cut text right after every "<", keeping every character.

    The tokenizer turns a literal "<|im_end|>" (or "<think>") found
    anywhere in the text into the matching control token, which would
    let a request close its own chat turn. Encoding the parts separately
    prevents that: no part contains a whole marker, and the model still
    sees exactly the same characters.

    Args:
        text: Content coming from an input file.

    Returns:
        Non-empty parts whose concatenation is text.
    """
    parts: list[str] = []
    start = 0
    for index, char in enumerate(text):
        if char == "<":
            parts.append(text[start:index + 1])
            start = index + 1
    if start < len(text):
        parts.append(text[start:])
    return parts


class ChatPrompt(BaseModel):
    """One conversation, rendered in Qwen3's chat format.

    Attributes:
        system: Instructions for the task.
        user: The user turn.
        examples: Few-shot (user, assistant) turns placed before the
            real request; they are fixed text of this module.
        assistant_prefix: Text the assistant has already "written"; the
            constrained generation continues right after it.
    """

    model_config = ConfigDict(frozen=True)

    system: str
    user: str
    examples: tuple[tuple[str, str], ...] = ()
    assistant_prefix: str = ""

    def segments(self) -> list[PromptSegment]:
        """Return the prompt as chat markup and content segments.

        Qwen3's non-thinking ChatML format: each turn is wrapped in
        ``<|im_start|>role\\n...<|im_end|>\\n``; the assistant turn
        starts with the empty ``<think>\\n\\n</think>\\n\\n`` block that
        disables thinking, then the assistant prefix.

        Returns:
            Segments in order; their texts concatenated give render().
        """
        segments: list[PromptSegment] = []
        if self.system:
            segments += [
                ("<|im_start|>system\n", True),
                (self.system, False),
                ("<|im_end|>\n", True),
            ]
        for example_user, example_answer in self.examples:
            segments += [
                ("<|im_start|>user\n", True),
                (example_user, False),
                ("<|im_end|>\n<|im_start|>assistant\n", True),
                (example_answer, False),
                ("<|im_end|>\n", True),
            ]
        segments += [
            ("<|im_start|>user\n", True),
            (self.user, False),
            ("<|im_end|>\n", True),
            ("<|im_start|>assistant\n<think>\n\n</think>\n\n", True),
        ]
        if self.assistant_prefix:
            segments.append((self.assistant_prefix, True))
        return segments

    def render(self) -> str:
        """Return the whole conversation as one string."""
        return "".join(text for text, _ in self.segments())


def describe_function(function: FunctionDefinition) -> str:
    """Describe one function compactly: name, typed params, description.

    Args:
        function: The function to describe.

    Returns:
        One catalogue line.
    """
    return f"- {signature(function)}: {function.description}"


def signature(function: FunctionDefinition) -> str:
    """Return "name(param: type, ...)" for a function."""
    params = ", ".join(
        f"{name}: {spec.type}" for name, spec in function.parameters.items()
    )
    return f"{function.name}({params})"


def build_selection_prompt(
    functions: Sequence[FunctionDefinition], request: str
) -> ChatPrompt:
    """Context of generation 1: the whole catalogue and the request.

    The assistant prefix ends right where the function name starts,
    just after an opening quote, so the selection grammar takes over.

    Args:
        functions: All available functions.
        request: The user's natural-language request.

    Returns:
        The selection context.
    """
    catalogue = "\n".join(describe_function(f) for f in functions)
    user = f"Catalogue:\n{catalogue}\n\nRequest: {request}"
    return ChatPrompt(
        system=SELECTION_SYSTEM, user=user, assistant_prefix='"'
    )


def build_extraction_prompt(
    function: FunctionDefinition, request: str
) -> ChatPrompt:
    """Context of generation 2: the chosen function and the request only.

    The arguments grammar starts with '{', so the prefix is empty.

    Args:
        function: The function chosen by generation 1.
        request: The user's natural-language request.

    Returns:
        The extraction context.
    """
    user = (
        f"Function: {signature(function)}\n"
        f"Description: {function.description}\n"
        f"Request: {request}"
    )
    return ChatPrompt(
        system=EXTRACTION_SYSTEM, user=user, examples=EXTRACTION_EXAMPLES
    )
