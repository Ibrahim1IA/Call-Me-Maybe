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
        """Render the conversation in non-thinking mode.

        Check the exact template (role markers, empty thinking block) in
        the model card or the tokenizer configuration, then encode the
        result once to verify that each marker becomes one special id.
        """
        raise NotImplementedError


def describe_function(function: FunctionDefinition) -> str:
    """Describe one function compactly: name, description, typed params.

    Args:
        function: The function to describe.

    Returns:
        A short text block for the catalogue.
    """
    raise NotImplementedError


def build_selection_prompt(
    functions: Sequence[FunctionDefinition], request: str
) -> ChatPrompt:
    """Context of generation 1: the whole catalogue and the request.

    The assistant prefix ends right where the function name starts,
    just after an opening quote, so the selection grammar takes over.
    Improve the content freely (instructions, worked examples), never by
    reusing the test prompts.

    Args:
        functions: All available functions.
        request: The user's natural-language request.

    Returns:
        The selection context.
    """
    raise NotImplementedError


def build_extraction_prompt(
    function: FunctionDefinition, request: str
) -> ChatPrompt:
    """Context of generation 2: the chosen function and the request only.

    The arguments grammar starts with '{', so the prefix ends before it.
    Check at which character the canonical tokenization of the prefix
    and a typical value splits (guide, phase 1).

    Args:
        function: The function chosen by generation 1.
        request: The user's natural-language request.

    Returns:
        The extraction context.
    """
    raise NotImplementedError
