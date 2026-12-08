"""Exact rounding and typed arithmetic for the CPU reference model."""

from dataclasses import dataclass
from fractions import Fraction


@dataclass(frozen=True)
class FloatFormat:
    name: str
    exponent_bits: int
    fraction_bits: int
    has_infinity: bool = True

    @property
    def sign_mask(self) -> int:
        return 1 << (self.exponent_bits + self.fraction_bits)

    @property
    def bias(self) -> int:
        return (1 << (self.exponent_bits - 1)) - 1

    @property
    def last_finite(self) -> int:
        if self.has_infinity:
            return self.sign_mask - (1 << self.fraction_bits) - 1
        # E4M3FN uses the last magnitude encoding for NaN.
        return self.sign_mask - 2


FP16 = FloatFormat("FP16", 5, 10)
FP32 = FloatFormat("FP32", 8, 23)
FP64 = FloatFormat("FP64", 11, 52)
E4M3FN = FloatFormat("FP8_E4M3FN", 4, 3, has_infinity=False)
FORMATS = {fmt.name: fmt for fmt in (FP16, FP32, FP64, E4M3FN)}


class NumericPolicyError(ValueError):
    def __init__(self, status: str, reason: str):
        super().__init__(reason)
        self.status = status


@dataclass(frozen=True)
class FloatBits:
    fmt: FloatFormat
    bits: int

    def __post_init__(self) -> None:
        if type(self.bits) is not int or not 0 <= self.bits < 2 * self.fmt.sign_mask:
            raise ValueError(f"Invalid {self.fmt.name} bit pattern: {self.bits!r}")

    @property
    def negative(self) -> bool:
        return bool(self.bits & self.fmt.sign_mask)

    @property
    def magnitude(self) -> int:
        return self.bits & (self.fmt.sign_mask - 1)

    @property
    def kind(self) -> str:
        if self.magnitude <= self.fmt.last_finite:
            return "finite"
        if self.fmt.has_infinity and self.magnitude == self.fmt.last_finite + 1:
            return "infinity"
        return "nan"

    def to_fraction(self) -> Fraction:
        if self.kind != "finite":
            raise NumericPolicyError("outside_domain", f"{self.fmt.name} operand must be finite")
        exponent_field = self.magnitude >> self.fmt.fraction_bits
        significand = self.magnitude & ((1 << self.fmt.fraction_bits) - 1)
        exponent = max(exponent_field, 1) - self.fmt.bias
        if exponent_field:
            significand += 1 << self.fmt.fraction_bits
        value = _scale_pow2(Fraction(significand), exponent - self.fmt.fraction_bits)
        return -value if self.negative else value

    def hex(self) -> str:
        width = (self.fmt.sign_mask.bit_length() + 3) // 4
        return f"0x{self.bits:0{width}x}"


Number = FloatBits | Fraction | int


def _scale_pow2(value: Fraction, exponent: int) -> Fraction:
    if exponent >= 0:
        return value * (1 << exponent)
    return value / (1 << -exponent)


def _exact(value: Number) -> Fraction:
    if isinstance(value, FloatBits):
        return value.to_fraction()
    if isinstance(value, Fraction) or type(value) is int:
        return Fraction(value)
    raise TypeError("Use FloatBits, Fraction, or an exact integer")


def _negative(value: Number) -> bool:
    return value.negative if isinstance(value, FloatBits) else _exact(value) < 0


def round_fraction(value: Fraction | int, fmt: FloatFormat, *, negative_zero: bool = False) -> FloatBits:
    """Round an exact rational once to the requested binary encoding."""
    if not isinstance(value, Fraction) and type(value) is not int:
        raise TypeError("round_fraction expects an exact rational or integer")
    sign = fmt.sign_mask if value < 0 or (value == 0 and negative_zero) else 0
    magnitude = abs(Fraction(value))
    if not fmt.has_infinity and magnitude > 448:
        raise NumericPolicyError("unknown_cast_policy", "E4M3FN input is outside [-448, 448]")
    if not magnitude:
        return FloatBits(fmt, sign)

    exponent = magnitude.numerator.bit_length() - magnitude.denominator.bit_length()
    if magnitude < _scale_pow2(Fraction(1), exponent):
        exponent -= 1
    exponent = max(exponent, 1 - fmt.bias)

    scaled = _scale_pow2(magnitude, fmt.fraction_bits - exponent)
    significand, remainder = divmod(scaled.numerator, scaled.denominator)
    if 2 * remainder > scaled.denominator or (
        2 * remainder == scaled.denominator and significand & 1
    ):
        significand += 1

    leading_one = 1 << fmt.fraction_bits
    if significand < leading_one:
        return FloatBits(fmt, sign | significand)
    if significand == 2 * leading_one:
        significand >>= 1
        exponent += 1
    encoding = ((exponent + fmt.bias) << fmt.fraction_bits) | (significand - leading_one)
    if encoding > fmt.last_finite:
        # The E4M3FN coverage check above bounds its rounded encoding.
        encoding = fmt.last_finite + 1
    return FloatBits(fmt, sign | encoding)


def rn(value: Number, fmt: FloatFormat) -> FloatBits:
    if not fmt.has_infinity:
        raise NumericPolicyError("unsupported_execution_context", "Use the explicit E4M3FN conversion")
    if isinstance(value, FloatBits) and value.kind == "infinity":
        sign = fmt.sign_mask if value.negative else 0
        return FloatBits(fmt, sign | (fmt.last_finite + 1))
    return round_fraction(_exact(value), fmt, negative_zero=_negative(value))


def widen_exact(value: FloatBits, fmt: FloatFormat) -> FloatBits:
    if value.fmt == fmt:
        return value
    if fmt.fraction_bits < value.fmt.fraction_bits or fmt.exponent_bits < value.fmt.exponent_bits:
        raise NumericPolicyError("unsupported_execution_context", "widen_exact requires a wider format")
    return rn(value, fmt)


def mul_rn(left: Number, right: Number, fmt: FloatFormat) -> FloatBits:
    value = _exact(left) * _exact(right)
    return round_fraction(value, fmt, negative_zero=_negative(left) != _negative(right))


def div_rn(numerator: Number, denominator: Number, fmt: FloatFormat) -> FloatBits:
    divisor = _exact(denominator)
    if divisor <= 0:
        raise NumericPolicyError("outside_domain", "div_rn requires a positive finite denominator")
    return round_fraction(_exact(numerator) / divisor, fmt, negative_zero=_negative(numerator))


def clamp(value: FloatBits, lower: Number, upper: Number) -> FloatBits:
    low, high = _exact(lower), _exact(upper)
    if low > high:
        raise ValueError("Clamp lower bound must be at most its upper bound")
    if value.kind == "nan":
        raise NumericPolicyError("unknown_binding", "Clamp NaN behavior is unspecified")
    if value.kind == "infinity":
        bound = low if value.negative else high
    else:
        exact = value.to_fraction()
        if low <= exact <= high:
            return value
        bound = low if exact < low else high
    result = round_fraction(bound, value.fmt)
    if result.kind != "finite" or result.to_fraction() != bound:
        raise NumericPolicyError("unsupported_execution_context", "Clamp bounds must be representable")
    return result


def convert_e4m3fn_rne(value: Number) -> FloatBits:
    if isinstance(value, FloatBits) and value.kind != "finite":
        raise NumericPolicyError("unknown_cast_policy", "E4M3FN nonfinite cast policy is unspecified")
    return round_fraction(_exact(value), E4M3FN, negative_zero=_negative(value))
