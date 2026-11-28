"""Normalize a few argument values written as English descriptions."""

from collections.abc import Mapping

from .models import ArgValue

_ASTERISK_FORMS = frozenset(
    {"*", "asterisk", "asterisks", "an asterisk"}
)


def normalize_arguments(
    request: str, parameters: Mapping[str, ArgValue]
) -> dict[str, ArgValue]:
    """Turn common natural-language regex/replacement values into symbols.

    The model sometimes copies "vowels" as ``aeiou`` or "asterisks" as
    ``asterisks`` instead of the requested regex and replacement. Only
    apply a conversion when the request explicitly names the concept and
    the generated value is one of its known spellings: every other value
    is left untouched.

    Args:
        request: The original user request.
        parameters: The values parsed from the generated JSON.

    Returns:
        A new dictionary with the normalized values.
    """
    normalized = dict(parameters)
    lower_request = request.lower()
    regex = normalized.get("regex")
    replacement = normalized.get("replacement")

    if isinstance(regex, str) and "vowel" in lower_request:
        compact = regex.lower().strip().strip("[](){} ")
        compact = (
            compact.replace(" ", "")
            .replace(",", "")
            .replace("|", "")
        )
        if compact == "aeiou":
            normalized["regex"] = "[aeiou]"

    if (
        isinstance(replacement, str)
        and "asterisk" in lower_request
        and replacement.strip().lower() in _ASTERISK_FORMS
    ):
        normalized["replacement"] = "*"

    return normalized
