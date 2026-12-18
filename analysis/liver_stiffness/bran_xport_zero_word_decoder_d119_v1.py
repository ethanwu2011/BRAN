"""Helpers for the D119 XPORT zero-word diagnostic."""

from __future__ import annotations

from fractions import Fraction
import math
from numbers import Real


ERROR = "bran_xport_zero_word_decoder_d119_invalid"


def _require(condition: bool) -> None:
    if not condition:
        raise ValueError(ERROR) from None


def padded_numeric_word(raw: bytes) -> bytes:
    """Return a 2-to-8 byte XPORT numeric word padded on the right to 8 bytes."""
    _require(type(raw) is bytes and 2 <= len(raw) <= 8)
    return raw.ljust(8, b"\x00")


def is_xport_missing_word(word8: bytes) -> bool:
    """Recognize XPORT period, underscore and A-through-Z missing words."""
    _require(type(word8) is bytes and len(word8) == 8)
    first = word8[0]
    return (first in (ord("."), ord("_")) or ord("A") <= first <= ord("Z")) \
        and word8[1:] == b"\x00" * 7


def is_literal_zero_word(raw: bytes) -> bool:
    """Return whether the source numeric word is all zero after XPORT padding."""
    return padded_numeric_word(raw) == b"\x00" * 8


def exact_ibm_value(raw: bytes) -> Fraction | None:
    """Decode an IBM hexadecimal floating word exactly as a rational value."""
    word = padded_numeric_word(raw)
    if is_xport_missing_word(word):
        return None

    sign = -1 if word[0] & 0x80 else 1
    exponent = word[0] & 0x7F
    mantissa = int.from_bytes(word[1:], byteorder="big", signed=False)
    if mantissa == 0:
        return Fraction(0, 1)

    power = 4 * (exponent - 64) - 56
    value = Fraction(mantissa, 1)
    if power >= 0:
        value *= 1 << power
    else:
        value /= 1 << (-power)
    return sign * value


def correct_zero_word_only(raw: bytes, pandas_value: float) -> float:
    """Restore literal zero without changing any nonzero parser result."""
    _require(isinstance(pandas_value, Real) and not isinstance(pandas_value, bool))
    if is_literal_zero_word(raw):
        return 0.0
    return pandas_value


def gate_exact_integer(raw: bytes, pandas_value: float) -> tuple[bool, int | None]:
    """Compare an exact IBM value with how the pandas integer check reads it."""
    exact = exact_ibm_value(raw)
    if exact is None:
        _require(math.isnan(float(pandas_value)))
        return False, None
    _require(math.isfinite(float(pandas_value)))
    if exact.denominator != 1:
        return False, None
    exact_integer = exact.numerator
    parsed = float(pandas_value)
    _require(parsed.is_integer() and int(parsed) == exact_integer)
    return True, exact_integer

