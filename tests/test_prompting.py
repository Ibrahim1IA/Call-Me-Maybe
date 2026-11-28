"""Tests of the chat prompt rendering."""

from src.models import FunctionDefinition, ParameterSpec
from src.prompting import (
    ChatPrompt,
    build_extraction_prompt,
    build_selection_prompt,
)


def test_render_uses_qwen3_chatml() -> None:
    """Turns use Qwen3's special role markers, not plain text tags."""
    prompt = ChatPrompt(
        system="system", user="user", assistant_prefix='"'
    )
    assert prompt.render() == (
        "<|im_start|>system\nsystem<|im_end|>\n"
        "<|im_start|>user\nuser<|im_end|>\n"
        "<|im_start|>assistant\n<think>\n\n</think>\n\n"
        '"'
    )


def test_render_without_system_omits_system_turn() -> None:
    """An empty system message produces only the user and assistant turns."""
    prompt = ChatPrompt(system="", user="user")
    assert prompt.render() == (
        "<|im_start|>user\nuser<|im_end|>\n"
        "<|im_start|>assistant\n<think>\n\n</think>\n\n"
    )


def test_selection_prompt_is_compact_and_contains_the_catalogue() -> None:
    """Selection relies on descriptions, without duplicated rules."""
    function = FunctionDefinition(
        name="fn_add_numbers",
        description="Add two numbers together.",
        parameters={
            "a": ParameterSpec(type="number"),
            "b": ParameterSpec(type="number"),
        },
        returns=ParameterSpec(type="number"),
    )
    prompt = build_selection_prompt([function], "What is 2 plus 3?")
    assert "fn_add_numbers" in prompt.user
    assert "Request: What is 2 plus 3?" in prompt.user
    assert "Exemples" not in prompt.user


def test_greet_prompt_preserves_lowercase_name() -> None:
    """The greet example teaches exact casing instead of capitalizing."""
    function = FunctionDefinition(
        name="fn_greet",
        description="Greet someone.",
        parameters={"name": ParameterSpec(type="string")},
        returns=ParameterSpec(type="string"),
    )
    prompt = build_extraction_prompt(function, "Greet shrek")
    assert "preserving case" in prompt.system
    assert 'Greet shrek" → {"name": "shrek"}' in prompt.user
    assert prompt.user.rfind("Request:") > prompt.user.find("Exemples")


def test_substitution_prompt_has_vowel_example_and_request_last() -> None:
    """The vowel example shows brackets and the symbol replacement."""
    function = FunctionDefinition(
        name="fn_substitute_string_with_regex",
        description="Replace a regex pattern.",
        parameters={
            "source_string": ParameterSpec(type="string"),
            "regex": ParameterSpec(type="string"),
            "replacement": ParameterSpec(type="string"),
        },
        returns=ParameterSpec(type="string"),
    )
    prompt = build_extraction_prompt(
        function, "Replace all vowels in 'Programming is fun' with asterisks"
    )
    assert '"[aeiou]"' in prompt.user
    assert '"replacement": "*"' in prompt.user
    assert prompt.user.rfind("Request:") > prompt.user.find("Exemples")
