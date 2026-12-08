"""Conservative consumer-cell guard; no GST execution, Q35 truncation or FP32 RZ.

Support: two dependent GST64 calls, G16/F35, initial +0, normal UE4M3,
then alpha=RN32(gX*gW), RN32(alpha*D), RN16. Accepted outputs are normal FP16.
"""
from dataclasses import dataclass
from fractions import Fraction
from functools import lru_cache
from pathlib import Path
import sys

from numeric import FP32, FP16, FloatBits, round_fraction, mul_rn, rn

VERSION = "consumer-cell-guard-0.1.0"
CONTRACT = "GST64x2:G16:F35:RZ:C0:+alphaRN32:mulRN32:FP16RN:no_bias"
Q2 = (0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12)


class OutsideGuard(ValueError):
    pass


def pow2(e):
    return Fraction(1 << e) if e >= 0 else Fraction(1, 1 << -e)


def floor_log2(x):
    if x <= 0:
        raise ValueError("positive exact rational required")
    e = x.numerator.bit_length() - x.denominator.bit_length()
    return e - 1 if x < pow2(e) else e


def valuation_units(units):
    """v2(units * 2^-20), with zero imposing no lattice restriction."""
    n = abs(units)
    return None if not n else (n & -n).bit_length() - 1 - 20


def scale_parts(code):
    if type(code) is not int or not 0x08 <= code <= 0x7e:
        raise OutsideGuard("scale must be positive normal UE4M3")
    return 8 + (code & 7), (code >> 3) - 7


def scale_units(code):
    mantissa, exponent = scale_parts(code)
    return mantissa << (exponent + 6)  # Exact value * 2^9.


SCALE_BY_UNITS = {scale_units(code): code for code in range(8, 0x7f)}


@lru_cache(maxsize=64)
def scale_lut(ratio):
    result = {}
    for old in range(8, 0x7f):
        numerator = scale_units(old) * ratio.numerator
        target, remainder = divmod(numerator, ratio.denominator)
        if not remainder and target in SCALE_BY_UNITS:
            result[old] = SCALE_BY_UNITS[target]
    return result


def fp32_positive(bits):
    try:
        x = FloatBits(FP32, bits)
    except (ValueError, TypeError) as exc:
        raise OutsideGuard("invalid FP32 bits") from exc
    if x.kind != "finite" or x.to_fraction() <= 0:
        raise OutsideGuard("global scales must be positive finite")
    return x


@dataclass(frozen=True)
class Stage:
    terms: tuple[Fraction, ...]
    exponents: tuple[int, ...]
    valuations: tuple[int | None, ...]
    total: Fraction


@dataclass(frozen=True)
class Prepared:
    name: str
    ratio: Fraction
    old: tuple[Stage, ...]
    new: tuple[Stage, ...]
    new_scale_codes: tuple[tuple[int, ...], ...]
    alpha_old: FloatBits
    alpha_new: FloatBits
    alpha_compensates: bool
    contract: str = CONTRACT


def prepare(fixture, *, contract=CONTRACT):
    """One 128-term integer dot pass, shared by guard and fair strong baseline."""
    if contract != CONTRACT or len(fixture.old_chunks) != 2:
        raise OutsideGuard("only the declared two-call K128 consumer contract is supported")
    gx = fp32_positive(fixture.gx_bits)
    gi = fp32_positive(fixture.gi_bits)
    global_scale = fp32_positive(fixture.global_bits)
    ratio = gi.to_fraction() / global_scale.to_fraction()
    if ratio > 1 or ratio != fixture.ratio:
        raise OutsideGuard("require exact r=g_i/G in (0,1]")
    lut = scale_lut(ratio)
    old_stages, new_stages, all_new_codes = [], [], []
    for chunk in fixture.old_chunks:
        if chunk.c_bits != 0 or len(chunk.a) != 64 or len(chunk.b) != 64:
            raise OutsideGuard("chunks must have 64 terms and +0 placeholder C; carry is implicit")
        if len(chunk.scale_a) != 4 or len(chunk.scale_b) != 4:
            raise OutsideGuard("four scales per chunk required")
        if any(type(q) is not int or not 0 <= q <= 15 or q == 8 for q in (*chunk.a, *chunk.b)):
            raise OutsideGuard("E2M1 input code invalid or negative zero")
        old_terms, new_terms, old_exp, new_exp = [], [], [], []
        old_val, new_val, new_codes = [], [], []
        for group in range(4):
            ma, ea = scale_parts(chunk.scale_a[group])
            mb, eb = scale_parts(chunk.scale_b[group])
            code = lut.get(chunk.scale_b[group])
            if code is None:
                raise OutsideGuard("an actual block (including zero payload) has no exact normal scale map")
            _, eb_new = scale_parts(code)
            dot4 = sum(Q2[chunk.a[k]] * Q2[chunk.b[k]]
                       for k in range(16 * group, 16 * (group + 1)))
            old_units = (dot4 * ma * mb) << (ea + eb + 12)
            new_units, remainder = divmod(old_units * ratio.numerator, ratio.denominator)
            if remainder:
                raise AssertionError("exact normal scale migration must preserve the 2^-20 lattice")
            old_terms.append(Fraction(old_units, 1 << 20))
            new_terms.append(Fraction(new_units, 1 << 20))
            old_exp.append(ea + eb)
            new_exp.append(ea + eb_new)
            old_val.append(valuation_units(old_units))
            new_val.append(valuation_units(new_units))
            new_codes.append(code)
        old_stages.append(Stage(tuple(old_terms), tuple(old_exp), tuple(old_val), sum(old_terms, Fraction())))
        new_stages.append(Stage(tuple(new_terms), tuple(new_exp), tuple(new_val), sum(new_terms, Fraction())))
        all_new_codes.append(tuple(new_codes))
    alpha_old, alpha_new = mul_rn(gx, gi, FP32), mul_rn(gx, global_scale, FP32)
    for alpha in (alpha_old, alpha_new):
        if alpha.kind != "finite" or alpha.to_fraction() <= 0:
            raise OutsideGuard("rounded alpha must be positive finite")
    return Prepared(fixture.name, ratio, tuple(old_stages), tuple(new_stages), tuple(all_new_codes),
                    alpha_old, alpha_new, alpha_old.to_fraction() == ratio * alpha_new.to_fraction())


@dataclass(frozen=True)
class Bound:
    center: Fraction
    error: Fraction
    exponent_upper: int
    grid_exponent: int
    risky_groups: int
    risky_carry: int
    rz_error_bound: Fraction
    prefix_lattice_exponent: int | None

    @property
    def lower(self):
        return self.center - self.error

    @property
    def upper(self):
        return self.center + self.error


def enclose(stages):
    """Propagate error bounds about exact prefixes, never actual C/Δ/V/D."""
    center, error, lattice = Fraction(), Fraction(), None
    records = []
    for stage in stages:
        carry_magnitude_upper = abs(center) + error
        ec_upper = floor_log2(carry_magnitude_upper) if carry_magnitude_upper else -143
        exponent_upper = max(*stage.exponents, ec_upper)
        grid_exponent = exponent_upper - 35
        grid_upper = pow2(grid_exponent)
        risky_groups = sum(v is not None and v < grid_exponent for v in stage.valuations)
        risky_carry = int(bool(carry_magnitude_upper) and lattice is not None and lattice < grid_exponent)
        q_error = (risky_groups + risky_carry) * grid_upper
        previous_error = error
        center += stage.total
        candidates = [v for v in (*stage.valuations, lattice) if v is not None]
        lattice = min(candidates) if candidates else None
        pre_round_magnitude_upper = abs(center) + previous_error + q_error
        if pre_round_magnitude_upper:
            ulp_exponent = max(-149, floor_log2(pre_round_magnitude_upper) - 23)
            rz_error = pow2(ulp_exponent) if lattice is None or ulp_exponent > lattice else Fraction()
        else:
            rz_error = Fraction()
        error = previous_error + q_error + rz_error
        records.append(Bound(center, error, exponent_upper, grid_exponent, risky_groups,
                             risky_carry, rz_error, lattice))
    return tuple(records)


def consumer_round(exact_product):
    return rn(round_fraction(exact_product, FP32), FP16)


@dataclass(frozen=True)
class Verdict:
    decision: str
    reason: str
    certified_fp16: int | None
    old_bounds: tuple[Bound, ...]
    new_bounds: tuple[Bound, ...]
    product_lower: Fraction
    product_upper: Fraction
    endpoint_fp16: tuple[int, int]


def assess(prepared):
    old, new = enclose(prepared.old), enclose(prepared.new)
    ao, an = prepared.alpha_old.to_fraction(), prepared.alpha_new.to_fraction()
    # A single hull covers both pre-RN32 consumer products; two endpoint casts suffice.
    lower = min(ao * old[-1].lower, an * new[-1].lower)
    upper = max(ao * old[-1].upper, an * new[-1].upper)
    left, right = consumer_round(lower), consumer_round(upper)
    if left.bits != right.bits:
        decision, reason, code = "unknown", "consumer interval crosses an FP16 rounding boundary", None
    elif not 0x0400 <= left.magnitude <= 0x7bff:
        decision, reason, code = "unknown", "normal nonzero FP16 output required by this guard", None
    else:
        decision, reason, code = "accept", "entire consumer interval maps to one normal FP16 bit pattern", left.bits
    return Verdict(decision, reason, code, old, new, lower, upper, (left.bits, right.bits))


def check(fixture, *, contract=CONTRACT):
    """Public conservative API. Unsupported input/contract returns unknown."""
    try:
        return assess(prepare(fixture, contract=contract))
    except OutsideGuard as exc:
        return {"decision": "unknown", "reason": str(exc)}
