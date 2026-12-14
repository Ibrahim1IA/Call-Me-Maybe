"""JSON prefix validation and schema-typed argument parsing."""

import json
import math

from .errors import GenerationError
from .models import ArgValue, FunctionDefinition


def _parse_strict(text: str) -> object:
    """Parse JSON without tolerating leading or trailing whitespace.

    Args:
        text: Raw JSON snippet to parse.

    Returns:
        The parsed Python value.

    Raises:
        ValueError: If text is empty or has surrounding whitespace.
    """
    if not text or text != text.strip():
        raise ValueError("Invalid whitespace")
    parsed: object = json.loads(text)
    return parsed


def valid_value(raw: str, param_type: str, complete: bool) -> bool:
    """Check whether raw is a valid prefix or full value for param_type.

    Args:
        raw: The candidate JSON value text (without leading space).
        param_type: Expected schema type ("boolean", "integer", "number",
            or "string").
        complete: True when the full value has been delimited, False while
            still mid-generation.

    Returns:
        True if raw conforms to param_type, False otherwise.
    """
    if not raw:
        return not complete

    if param_type == "boolean":
        if complete:
            return raw in ("true", "false")
        return "true".startswith(raw) or "false".startswith(raw)

    if param_type == "integer":
        if len(raw) > (32 if complete else 30):
            return False
        if raw == "-":
            return not complete
        try:
            return type(_parse_strict(raw)) is int
        except (ValueError, json.JSONDecodeError):
            return False

    if param_type == "number":
        if len(raw) > (32 if complete else 30):
            return False
        if raw == "-":
            return not complete
        # Si complete=False, raw peut finir par '.', 'e', 'e+' ou 'e-' :
        # ajouter '0' le rend valide
        candidates = (raw,) if complete else (raw, raw + "0")
        for cand in candidates:
            try:
                val = _parse_strict(cand)
                if (
                    isinstance(val, (int, float))
                    and not isinstance(val, bool)
                    and math.isfinite(val)
                ):
                    return True
            except (ValueError, json.JSONDecodeError):
                pass
        return False

    if param_type == "string":
        if len(raw) > (2050 if complete else 2048) or not raw.startswith('"'):
            return False
        # Si complete=False, la chaîne est ouverte et peut s'arrêter sur
        # '\' ou '\u...'
        suffixes = (
            ("",) if complete else ('"', 'n"', '0000"', '000"', '00"', '0"')
        )
        for suffix in suffixes:
            try:
                if type(_parse_strict(raw + suffix)) is str:
                    return True
            except (ValueError, json.JSONDecodeError):
                pass
        return False

    return False


def _value_end(text: str, param_type: str, next_sep: str) -> int | None:
    """Return the index right after a complete value, or None if incomplete.

    Args:
        text: Generated field text after the mandatory leading space.
        param_type: Expected schema type of the current parameter.
        next_sep: Expected delimiter following the value.

    Returns:
        End index of the value within text, or None if still open.
    """
    if param_type == "string":
        i = 1
        while i < len(text):
            if text[i] == "\\":
                i += 2
            elif text[i] == '"':
                return i + 1
            else:
                i += 1
        return None

    idx = text.find(next_sep[0])
    return None if idx == -1 else idx


def check_field(
    field_text: str, param_type: str, next_sep: str
) -> tuple[bool, str | None]:
    """Validate a generated field prefix and its trailing delimiter.

    Args:
        field_text: Accumulated text starting with the space after ':'.
        param_type: Expected schema type of the parameter.
        next_sep: Expected delimiter after the value (', "key":' or '}').

    Returns:
        A (is_valid, carry_over) tuple where carry_over is non-None once
        next_sep has been completely matched.
    """
    # 1. Espace obligatoire avant la valeur
    if field_text in ("", " "):
        return True, None
    if not field_text.startswith(" "):
        return False, None

    rest = field_text[1:]
    end = _value_end(rest, param_type, next_sep)

    # 2. Valeur encore en cours de génération (pas de guillemet ni séparateur)
    if end is None:
        return valid_value(rest, param_type, complete=False), None

    # 3. Valeur terminée : on valide la valeur puis le séparateur qui suit
    value, after = rest[:end], rest[end:]
    if not valid_value(value, param_type, complete=True):
        return False, None

    if len(after) < len(next_sep):
        return next_sep.startswith(after), None
    if after == next_sep:
        return True, ""
    if next_sep.endswith(":") and after == next_sep + " ":
        return True, " "
    return False, None


def parse_arguments(
    text: str, function: FunctionDefinition
) -> dict[str, ArgValue]:
    """Parse generated JSON arguments and convert values to schema types.

    Args:
        text: Complete generated JSON object string.
        function: Function definition specifying expected keys and types.

    Returns:
        Dictionary mapping parameter names to typed Python values.

    Raises:
        GenerationError: If JSON is invalid, keys mismatch, or types fail.
    """
    try:
        parsed: object = json.loads(text)
    except json.JSONDecodeError as error:
        raise GenerationError(
            f"generated arguments are not valid JSON: {error}"
        ) from error
    if not isinstance(parsed, dict):
        raise GenerationError("generated arguments are not a JSON object")
    if set(parsed) != set(function.parameters):
        raise GenerationError(
            "generated argument keys do not match the function schema"
        )

    result: dict[str, ArgValue] = {}
    for name, spec in function.parameters.items():
        val: object = parsed[name]
        if spec.type == "number":
            if isinstance(val, bool) or not isinstance(val, (int, float)):
                raise GenerationError(f"parameter '{name}' must be a number")
            num = float(val)
            if not math.isfinite(num):
                raise GenerationError(f"parameter '{name}' is out of range")
            result[name] = num
        elif spec.type == "integer":
            if isinstance(val, bool) or not isinstance(val, int):
                raise GenerationError(f"parameter '{name}' must be an integer")
            result[name] = val
        elif spec.type == "boolean":
            if not isinstance(val, bool):
                raise GenerationError(f"parameter '{name}' must be a boolean")
            result[name] = val
        elif spec.type == "string":
            if not isinstance(val, str):
                raise GenerationError(f"parameter '{name}' must be a string")
            result[name] = val
        else:
            raise GenerationError(f"unsupported type: {spec.type}")
    return result
