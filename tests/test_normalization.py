"""Tests of the natural-language regex normalization."""

from src.normalization import normalize_arguments


def test_vowel_regex_and_asterisk_replacement() -> None:
    request = "Replace all vowels in 'Programming is fun' with asterisks"
    parameters = {
        "source_string": "Programming is fun",
        "regex": "aeiou",
        "replacement": "asterisks",
    }
    assert normalize_arguments(request, parameters) == {
        "source_string": "Programming is fun",
        "regex": "[aeiou]",
        "replacement": "*",
    }


def test_parenthesized_vowel_regex_is_normalized() -> None:
    request = "Replace all vowels with asterisks"
    parameters = {"regex": "([aeiou])", "replacement": "asterisks"}
    assert normalize_arguments(request, parameters) == {
        "regex": "[aeiou]",
        "replacement": "*",
    }


def test_other_values_are_untouched() -> None:
    request = "Substitute the word 'cat' with 'dog'"
    parameters = {
        "source_string": "The cat sat",
        "regex": "cat",
        "replacement": "dog",
    }
    assert normalize_arguments(request, parameters) == parameters


def test_vowel_word_without_aeiou_is_untouched() -> None:
    request = "Replace all vowels with dots"
    parameters = {"regex": "vowel", "replacement": "."}
    assert normalize_arguments(request, parameters) == parameters
