from __future__ import annotations

import math
import re
from typing import Any

NUMBER = re.compile(r"(?<![\w.])[-+]?\d[\d,]*(?:\.\d+)?(?:[eE][-+]?\d+)?")
ALLOWED_CONSTANTS = (0.001, 0.01, 0.05, 0.1)
# A sign counts only where it cannot be a dash: at the start, or after a space, a bracket or "=".
# In "0.06% -0.18%" and "0.06-0.18" the dash joins a range.
SIGN = re.compile(r"(?:^|(?<=[\s(\[=:~≈]))[-+−]$")
RANGE_BEFORE = re.compile(r"\d\s*(?:%|pp)?\s+$")


def _flatten(value: Any, out: list[float]) -> None:
    if isinstance(value, bool):
        return
    if isinstance(value, str):
        for match in NUMBER.finditer(value):
            try:
                out.append(float(match.group().replace(",", "")))
            except ValueError:
                continue
    elif isinstance(value, int | float):
        out.append(float(value))
    elif isinstance(value, dict):
        for item in value.values():
            _flatten(item, out)
    elif isinstance(value, list | tuple):
        for item in value:
            _flatten(item, out)


def _significance_levels(value: Any, out: list[float]) -> None:
    if isinstance(value, dict):
        level = value.get("confidence_level")
        if isinstance(level, int | float) and not isinstance(level, bool) and 0 < level < 1:
            out.append(1 - level)
        for item in value.values():
            _significance_levels(item, out)
    elif isinstance(value, list | tuple):
        for item in value:
            _significance_levels(item, out)


def known_values(*sources: Any) -> list[float]:
    values: list[float] = []
    for source in sources:
        _flatten(source, values)
        _significance_levels(source, values)
    forms: list[float] = []
    for v in values:
        forms.extend((v, v * 100, abs(v), abs(v) * 100))
    return forms


def _signed_values(*sources: Any) -> list[float]:
    values: list[float] = []
    for source in sources:
        _flatten(source, values)
        _significance_levels(source, values)
    return [form for v in values for form in (v, v * 100)]


def _decimals(token: str) -> int:
    mantissa = re.split(r"[eE]", token)[0]
    return len(mantissa.split(".")[1]) if "." in mantissa else 0


def _matches(number: float, token: str, forms: list[float]) -> bool:
    if "e" in token.lower():
        mantissa = abs(float(re.split(r"[eE]", token)[0]))
        relative = max(0.01, 0.5 * 10 ** -_decimals(token) / mantissa) if mantissa else 0.01
        return any(f != 0 and abs(number - f) <= relative * abs(f) for f in forms)
    tolerance = 0.5 * 10 ** -_decimals(token) + 1e-9
    return any(abs(number - f) <= tolerance for f in forms)


def _is_bound(number: float, text: str, start: int, forms: list[float]) -> bool:
    if "<" not in text[max(0, start - 3) : start] or number <= 0:
        return False
    exponent = math.log10(number)
    if abs(exponent - round(exponent)) > 1e-9 or not -8 <= round(exponent) <= 0:
        return False
    return any(0 < f < number for f in forms)


def _written_sign(text: str, token: str, start: int) -> int:
    """-1 or 1 when the text states a sign, 0 when it does not."""
    if token[0] in "+-":
        before, sign = text[:start], token[0]
    elif text[start - 1 : start] == "−":
        before, sign = text[: start - 1], "−"
    else:
        return 0
    if not SIGN.search(before[-1:] + sign) or RANGE_BEFORE.search(before):
        return 0
    return 1 if sign == "+" else -1


def ungrounded_numbers(text: str, *sources: Any) -> list[str]:
    """Numbers that no source holds, or that the sources hold only with the opposite sign.

    A number without a sign matches either way, because the direction is then in the words
    ("fell by 0.12"). Those words are not checked.
    """
    forms = known_values(*sources)
    signed = _signed_values(*sources)
    flagged: list[str] = []
    for match in NUMBER.finditer(text):
        token = match.group().rstrip(",")
        try:
            number = float(token.replace(",", ""))
        except ValueError:
            continue
        if number in ALLOWED_CONSTANTS or abs(number) in ALLOWED_CONSTANTS:
            continue
        if _is_bound(abs(number), text, match.start(), forms):
            continue
        sign = _written_sign(text, token, match.start())
        magnitude = token.lstrip("+-")
        grounded = _matches(abs(number), magnitude, forms)
        if grounded and sign and number:
            grounded = _matches(abs(number), magnitude, [f * sign for f in signed if f * sign > 0])
            token = token if token[0] in "+-" else f"-{token}"
        if not grounded and token not in flagged:
            flagged.append(token)
    return flagged
