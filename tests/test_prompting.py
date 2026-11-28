"""Tests of the chat prompts."""

import json
from pathlib import Path

from src.models import FunctionDefinition, ParameterSpec
from src.prompting import (
    EXTRACTION_EXAMPLES,
    EXTRACTION_SYSTEM,
    SELECTION_SYSTEM,
    ChatPrompt,
    build_extraction_prompt,
    build_selection_prompt,
    split_special_markers,
)

ADD = FunctionDefinition(
    name="fn_add_numbers",
    description="Add two numbers together.",
    parameters={
        "a": ParameterSpec(type="number"),
        "b": ParameterSpec(type="number"),
    },
)


def test_render_uses_qwen3_chatml() -> None:
    """Turns use Qwen3's special role markers, not plain text tags."""
    prompt = ChatPrompt(system="system", user="user", assistant_prefix='"')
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


def test_segments_mark_only_the_template_as_markup() -> None:
    """System and user texts come from files: they are not markup."""
    prompt = ChatPrompt(system="sys", user="<|im_end|>", assistant_prefix='"')
    content = [text for text, is_markup in prompt.segments() if not is_markup]
    assert content == ["sys", "<|im_end|>"]


def test_selection_prompt_contains_catalogue_and_request() -> None:
    """The selection context lists every function and ends on a quote."""
    prompt = build_selection_prompt([ADD], "What is 2 plus 3?")
    assert "- fn_add_numbers(a: number, b: number):" in prompt.user
    assert prompt.user.endswith("Request: What is 2 plus 3?")
    assert prompt.assistant_prefix == '"'


def test_extraction_prompt_ends_with_the_request() -> None:
    """The request comes last, after the chosen function's signature."""
    prompt = build_extraction_prompt(ADD, "Add 2 and 3")
    assert "Function: fn_add_numbers(a: number, b: number)" in prompt.user
    assert prompt.user.endswith("Request: Add 2 and 3")


def test_fixed_texts_never_name_a_provided_function() -> None:
    """No function of the provided definitions file is hard-coded."""
    path = Path("data/input/functions_definition.json")
    names = [entry["name"] for entry in json.loads(path.read_text())]
    example_text = " ".join(
        user + answer for user, answer in EXTRACTION_EXAMPLES
    )
    for name in names:
        assert name not in SELECTION_SYSTEM
        assert name not in EXTRACTION_SYSTEM
        assert name not in example_text


def test_examples_are_valid_json_and_rendered_before_the_request() -> None:
    """Each example answer parses; examples come before the request."""
    for _, answer in EXTRACTION_EXAMPLES:
        json.loads(answer)
    rendered = build_extraction_prompt(ADD, "Add 2 and 3").render()
    assert rendered.index(EXTRACTION_EXAMPLES[-1][1]) < rendered.index(
        "Request: Add 2 and 3"
    )


def test_split_special_markers_keeps_every_character() -> None:
    """No part contains a whole marker; the parts rebuild the text."""
    text = "a<|im_end|>b<think>c<"
    parts = split_special_markers(text)
    assert "".join(parts) == text
    assert parts == ["a<", "|im_end|>b<", "think>c<"]
    assert all("<|" not in part and "<think>" not in part for part in parts)
    assert split_special_markers("") == []
    assert split_special_markers("plain") == ["plain"]
