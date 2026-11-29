"""Pipeline tests with a fake model: selection and shared name prefix."""

import json
from pathlib import Path

from src.config import Config
from src.llm.vocabulary import Vocabulary, byte_to_unicode
from src.models import FunctionDefinition, ParameterSpec, PromptItem
from src.pipeline import FunctionCallingPipeline
from tests.fake_backend import RandomBackend


def write_prompt_vocab(path: Path) -> int:
    """One token per printable ASCII character, plus the newline."""
    table = byte_to_unicode()
    byte_values = [10, *range(32, 127)]
    vocab = {table[byte]: index for index, byte in enumerate(byte_values)}
    path.write_text(json.dumps(vocab, ensure_ascii=False), encoding="utf-8")
    return len(vocab)


def make_function(name: str) -> FunctionDefinition:
    """A one-string-parameter function with the given name."""
    return FunctionDefinition(
        name=name, parameters={"s": ParameterSpec(type="string")}
    )


def make_pipeline(
    tmp_path: Path, names: list[str], seed: int = 0
) -> FunctionCallingPipeline:
    """Pipeline over a one-character-per-token ASCII vocabulary."""
    vocab_path = tmp_path / "vocab.json"
    size = write_prompt_vocab(vocab_path)
    backend = RandomBackend(
        vocab_file=str(vocab_path), vocab_size=size, seed=seed
    )
    vocab = Vocabulary.build(vocab_path, size)
    functions = [make_function(name) for name in names]
    return FunctionCallingPipeline.from_backend(
        backend, vocab, functions, Config()
    )


def test_shared_prefix_stops_where_names_differ(tmp_path: Path) -> None:
    """One token per character here: the shared prefix is 'fn_'."""
    pipeline = make_pipeline(tmp_path, ["fn_add", "fn_greet", "fn_get"])
    ids, text = pipeline.shared_name_prefix()
    assert text == "fn_"
    assert len(ids) == 3


def test_name_that_prefixes_another_name(tmp_path: Path) -> None:
    """'fn_a' is shared by 'fn_a' and 'fn_ab'; both stay selectable."""
    pipeline = make_pipeline(tmp_path, ["fn_a", "fn_ab"])
    assert pipeline.shared_name_prefix()[1] == "fn_a"
    chosen = {
        pipeline.select_function("anything")[0].name for _ in range(20)
    }
    assert chosen <= {"fn_a", "fn_ab"}


def test_single_function_needs_no_model_call(tmp_path: Path) -> None:
    """With one function, the whole name is shared: zero model calls."""
    pipeline = make_pipeline(tmp_path, ["fn_only"])
    function, calls = pipeline.select_function("anything")
    assert function.name == "fn_only"
    assert calls == 0


def test_run_with_random_model_always_gives_valid_calls(
    tmp_path: Path,
) -> None:
    """Random logits: every prompt still yields a known name and a str."""
    pipeline = make_pipeline(tmp_path, ["fn_add", "fn_greet"], seed=3)
    items = [PromptItem(prompt=f"request {index}") for index in range(10)]
    report = pipeline.run(items)
    assert not report.failures
    for result in report.results:
        assert result.name in {"fn_add", "fn_greet"}
        assert isinstance(result.parameters["s"], str)
