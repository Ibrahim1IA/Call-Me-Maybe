"""Contexts of the two generations, in Qwen3's chat format."""

from collections.abc import Sequence

from pydantic import BaseModel, ConfigDict

from .models import FunctionDefinition


class ChatPrompt(BaseModel):
    """One conversation, rendered in Qwen3's chat format.

    Attributes:
        system: Instructions for the task.
        user: The user request.
        assistant_prefix: Text the assistant has already "written"; the
            constrained generation continues right after it.
    """

    model_config = ConfigDict(frozen=True)

    system: str
    user: str
    assistant_prefix: str = ""

    def render(self) -> str:
        """Render the conversation in Qwen3's non-thinking ChatML format.

        Each turn is wrapped in ``<|im_start|>role\n...<|im_end|>\n``.
        The final assistant turn starts with the empty
        ``<think>\n\n</think>\n\n`` block that Qwen3's template uses to
        disable thinking, then the assistant prefix (if any). The
        constrained generation continues right after that prefix.
        """
        parts: list[str] = []
        if self.system:
            parts.append(
                f"<|im_start|>system\n{self.system}<|im_end|>\n"
            )
        parts.append(f"<|im_start|>user\n{self.user}<|im_end|>\n")
        parts.append(
            "<|im_start|>assistant\n<think>\n\n</think>\n\n"
        )
        if self.assistant_prefix:
            parts.append(self.assistant_prefix)
        return "".join(parts)


def describe_function(function: FunctionDefinition) -> str:
    """Describe one function compactly: name, description, typed params.

    Args:
        function: The function to describe.

    Returns:
        A short text block for the catalogue.
    """
    params = ", ".join(
        f"{name}: {spec.type}" for name, spec in function.parameters.items()
    ) or "none"
    return f"- {function.name}({params}): {function.description}"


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
    system = (
        "You are a function-calling assistant. "
        "Choose exactly one function from the catalogue below and output "
        "only its name enclosed in double quotes. Do not add any "
        "explanation. Choose only from the listed function names."
    )
    user = (
        f"{catalogue}\n\n"
        f"Request: {request}\n\n"
        'Reply with just the function name, e.g. "fn_add_numbers".'
    )
    return ChatPrompt(system=system, user=user, assistant_prefix='"')


def build_extraction_prompt(
    function: FunctionDefinition, request: str
) -> ChatPrompt:
    """Context of generation 2: the chosen function and the request only.

    The arguments grammar starts with '{', so the prefix ends before it.

    Args:
        function: The function chosen by generation 1.
        request: The user's natural-language request.

    Returns:
        The extraction context.
    """
    params = "\n".join(
        f"  - {name}: {spec.type}"
        for name, spec in function.parameters.items()
    ) or "  (no parameters)"
    examples = _extraction_examples(function)
    system = (
        "You are a function-calling assistant. "
        "Extract the argument values from the request and output them as a "
        "valid JSON object with exactly the parameter names listed. "
        "Copy string values exactly as written in the request, preserving "
        "case, spaces and punctuation. Do not add any explanation or "
        "markdown."
    )
    user = (
        f"Function: {function.name}\n"
        f"Parameters:\n{params}\n\n"
        f"{examples}"
        f"Request: {request}\n\n"
        "Reply with just the JSON object."
    )
    return ChatPrompt(system=system, user=user, assistant_prefix="")


def _extraction_examples(function: FunctionDefinition) -> str:
    """Return few-shot examples tailored to the chosen function."""
    name = function.name
    if name == "fn_add_numbers":
        return (
            'Exemples :\n'
            '  Request: "Combien font 42 et 17 ?" → {"a": 42, "b": 17}\n'
            '  Request: "Quelle est la somme de 3.5 et 2.5 ?" → '
            '{"a": 3.5, "b": 2.5}\n'
        )
    if name == "fn_greet":
        return (
            'Exemples :\n'
            '  Request: "Salut Alice" → {"name": "Alice"}\n'
            '  Request: "Greet shrek" → {"name": "shrek"}\n'
        )
    if name == "fn_reverse_string":
        return (
            'Exemples :\n'
            '  Request: "Inverse le mot bonjour" → {"s": "bonjour"}\n'
            '  Request: "Reverse the string hello" → {"s": "hello"}\n'
        )
    if name == "fn_get_square_root":
        return (
            'Exemples :\n'
            '  Request: "Racine carrée de 25" → {"a": 25}\n'
            '  Request: "Calculate the square root of 144" → '
            '{"a": 144}\n'
        )
    if name == "fn_substitute_string_with_regex":
        return (
            'Exemples :\n'
            '  Request: "Remplace les chiffres par X dans Code 123" → '
            '{"source_string": "Code 123", "regex": "\\\\d+", '
            '"replacement": "X"}\n'
            '  Request: "Replace all vowels in hello world with asterisks"'
            ' → {"source_string": "hello world", "regex": "[aeiou]", '
            '"replacement": "*"}\n'
            'Règles : "\\\\d+" pour tous les nombres, "[aeiou]" pour les '
            'voyelles, ou le mot exact pour un mot.\n'
        )
    return ""
