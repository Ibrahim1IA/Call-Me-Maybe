"""Tests of the constrained loop with fake models."""


def test_random_backend_output_always_valid() -> None:
    """1000 random generations: all parse and match the schema."""
    raise NotImplementedError


def test_hostile_backend_output_always_valid() -> None:
    """A model pushing the worst tokens still yields valid output."""
    raise NotImplementedError


def test_budget_exhausted_triggers_forced_closing() -> None:
    """A tiny budget still yields complete, valid output."""
    raise NotImplementedError


def test_forced_segments_do_not_call_the_model() -> None:
    """model_calls stays below the number of generated tokens."""
    raise NotImplementedError


def test_no_allowed_token_raises_generation_error() -> None:
    """An empty mask raises GenerationError, never picks id 0."""
    raise NotImplementedError
