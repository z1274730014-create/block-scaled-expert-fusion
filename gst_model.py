"""Exact, bounded GST-FDPA reference. No GPU, torch, NumPy or host-float arithmetic."""
from __future__ import annotations
from dataclasses import dataclass, asdict
from fractions import Fraction
from pathlib import Path
import sys

from numeric import FloatBits, FP32, round_fraction

MODEL_VERSION = "gst-cpu-0.1.0"
SOURCE = "MMA-Sim v3 Algorithm 9, IV-B, Table III; LIT-GAP-001 reviewed notes"
E2M1_MAGNITUDES = (Fraction(0), Fraction(1, 2), Fraction(1), Fraction(3, 2),
                    Fraction(2), Fraction(3), Fraction(4), Fraction(6))

class OutsideScope(ValueError):
    pass

def pow2(e: int) -> Fraction:
    return Fraction(1 << e) if e >= 0 else Fraction(1, 1 << -e)

def trunc_zero(x: Fraction) -> int:
    """Signed integer truncation; Python // alone would be wrong for negatives."""
    return (1 if x >= 0 else -1) * (abs(x.numerator) // x.denominator)

def q_units(x: Fraction, f: int) -> int:
    return trunc_zero(x * (1 << f))

def floor_log2(x: Fraction) -> int:
    if x <= 0:
        raise ValueError("floor_log2 needs a positive rational")
    e = x.numerator.bit_length() - x.denominator.bit_length()
    return e - 1 if x < pow2(e) else e

def fraction_text(x: Fraction) -> str:
    x = Fraction(x)
    if x.denominator == 1:
        return str(x.numerator)
    d = x.denominator
    if d & (d - 1) == 0:
        return f"{x.numerator} * 2^-{d.bit_length() - 1}"
    return f"{x.numerator}/{d}"

def exact_record(x: Fraction) -> dict:
    x = Fraction(x)
    return {"numerator": str(x.numerator), "denominator": str(x.denominator),
            "binary": fraction_text(x)}

def e2m1(code: int) -> Fraction:
    if type(code) is not int or not 0 <= code <= 15:
        raise OutsideScope("E2M1 must be one nibble")
    if code == 8:
        raise OutsideScope("negative E2M1 zero: sign policy not established here")
    return (-1 if code & 8 else 1) * E2M1_MAGNITUDES[code & 7]

def normal_ue4m3(code: int) -> tuple[Fraction, int]:
    """Positive, normal E4M3FN scale only; do not normalize group dot products."""
    if type(code) is not int or not 0x08 <= code <= 0x7e:
        raise OutsideScope("scale must be a positive normal UE4M3 byte 0x08..0x7e")
    return Fraction(8 + (code & 7), 8), (code >> 3) - 7

def c_decomposition(bits: int, f: int) -> tuple[Fraction, int, Fraction]:
    if type(bits) is not int or not 0 <= bits <= 0xffffffff:
        raise OutsideScope("C must be uint32")
    number = FloatBits(FP32, bits)
    if number.kind != "finite":
        raise OutsideScope("nonfinite C is outside this bounded model")
    if bits == 0x80000000:
        raise OutsideScope("negative C zero is a separate unresolved sign contract")
    if bits == 0:
        return Fraction(0), -108 - f, Fraction(0)
    if number.magnitude < 0x00800000:
        raise OutsideScope("nonzero subnormal C is outside the current C contract")
    value = number.to_fraction()
    exponent = floor_log2(abs(value))
    return value / pow2(exponent), exponent, value

def round_f32_rz(value: Fraction, *, negative_zero: bool = False) -> int:
    """Exact IEEE binary32 toward-zero rounding, including signed underflow."""
    value = Fraction(value)
    sign = 0x80000000 if value < 0 or (not value and negative_zero) else 0
    magnitude = abs(value)
    if not magnitude:
        return sign
    exponent = floor_log2(magnitude)
    if exponent > 127:
        return sign | 0x7f7fffff
    exponent = max(exponent, -126)
    scaled = magnitude * pow2(23 - exponent)
    significand = scaled.numerator // scaled.denominator
    if significand < (1 << 23):
        return sign | significand
    bits = ((exponent + 127) << 23) | (significand - (1 << 23))
    return sign | min(bits, 0x7f7fffff)

@dataclass(frozen=True)
class Parameters:
    group_size: int = 16
    k: int = 64
    fraction_bits: int = 35
    zero_group_policy: str = "include_scale_exponent"
    final_rounding: str = "FP32_RZ"
    exact_zero_result: str = "canonical_positive_model_convention"

    def __post_init__(self):
        if self.group_size != 16 or self.k != 64 or self.fraction_bits <= 0:
            raise OutsideScope("this implementation fixes G=16, K=64, with positive F")
        if self.zero_group_policy not in ("include_scale_exponent", "omit_zero_groups"):
            raise OutsideScope("unknown zero-group policy")
        if self.final_rounding != "FP32_RZ":
            raise OutsideScope("only FP32 RZ is implemented")

@dataclass(frozen=True)
class Case:
    case_id: str
    a: tuple[int, ...]
    b: tuple[int, ...]
    scale_a: tuple[int, ...]
    scale_b: tuple[int, ...]
    c_bits: int = 0

    def to_json(self) -> dict:
        return {"case_id": self.case_id, "a": list(self.a), "b": list(self.b),
                "scale_a": list(self.scale_a), "scale_b": list(self.scale_b),
                "c_bits": f"0x{self.c_bits:08x}"}

    @classmethod
    def from_json(cls, data: dict) -> "Case":
        parse = lambda v: int(v, 0) if isinstance(v, str) else int(v)
        return cls(str(data["case_id"]), tuple(map(parse, data["a"])),
                   tuple(map(parse, data["b"])), tuple(map(parse, data["scale_a"])),
                   tuple(map(parse, data["scale_b"])), parse(data.get("c_bits", 0)))

@dataclass
class Result:
    bits: int
    exponent: int
    terms: tuple[Fraction, ...]
    c_value: Fraction
    pre_round: Fraction
    trace: dict

def predict(case: Case, parameters: Parameters = Parameters()) -> Result:
    p = parameters
    if len(case.a) != p.k or len(case.b) != p.k:
        raise OutsideScope("exactly 64 A and B codes are required")
    if len(case.scale_a) != 4 or len(case.scale_b) != 4:
        raise OutsideScope("exactly four scales per operand are required")
    a = tuple(e2m1(x) for x in case.a)
    b = tuple(e2m1(x) for x in case.b)
    groups = []
    exponents = []
    terms = []
    for g in range(4):
        ma, ea = normal_ue4m3(case.scale_a[g])
        mb, eb = normal_ue4m3(case.scale_b[g])
        dot = sum((a[i] * b[i] for i in range(g * 16, (g + 1) * 16)), Fraction())
        scaled_mantissa = dot * ma * mb
        eg = ea + eb
        physical = scaled_mantissa * pow2(eg)
        # Public Algorithm 9 as written: e_g comes from scales, even for a zero dot.
        if p.zero_group_policy == "include_scale_exponent" or dot:
            exponents.append(eg)
        groups.append((dot, ma, ea, mb, eb, scaled_mantissa, eg, physical))
        terms.append(physical)
    mc, ec, cv = c_decomposition(case.c_bits, p.fraction_bits)
    maximum = max(exponents + [ec])
    group_traces = []
    total_units = 0
    for g, (dot, ma, ea, mb, eb, sg, eg, physical) in enumerate(groups):
        aligned = sg * pow2(eg - maximum)
        units = q_units(aligned, p.fraction_bits)
        truncated = Fraction(units, 1 << p.fraction_bits)
        restored = truncated * pow2(maximum)
        total_units += units
        group_traces.append({
            "group": g, "scale_a_bits": f"0x{case.scale_a[g]:02x}",
            "scale_b_bits": f"0x{case.scale_b[g]:02x}",
            "scale_a_mantissa": exact_record(ma), "scale_a_exponent": ea,
            "scale_b_mantissa": exact_record(mb), "scale_b_exponent": eb,
            "exact_dot_p": exact_record(dot), "scaled_mantissa_s": exact_record(sg),
            "scale_exponent_e_g": eg, "physical_group_value": exact_record(physical),
            "alignment_shift": eg - maximum, "aligned_before_Q": exact_record(aligned),
            "Q_integer_units": str(units), "aligned_after_Q": exact_record(truncated),
            "restored_after_Q": exact_record(restored),
            "physical_discarded": exact_record(physical - restored),
        })
    c_aligned = mc * pow2(ec - maximum)
    c_units = q_units(c_aligned, p.fraction_bits)
    total_units += c_units
    before = Fraction(total_units) * pow2(maximum - p.fraction_bits)
    bits = round_f32_rz(before)
    rounded = FloatBits(FP32, bits).to_fraction()
    trace = {
        "model_version": MODEL_VERSION, "case_id": case.case_id, "parameters": asdict(p),
        "source": SOURCE, "scope": "finite E2M1 except negative zero; positive normal UE4M3; FP32 normal or +0 C",
        "group_dot_normalized": False, "common_exponent": maximum,
        "physical_quantization_grid": exact_record(pow2(maximum - p.fraction_bits)),
        "groups": group_traces,
        "C": {"bits": f"0x{case.c_bits:08x}", "mantissa": exact_record(mc),
              "exponent": ec, "zero_rule": "-108-F" if not case.c_bits else None,
              "aligned_before_Q": exact_record(c_aligned), "Q_integer_units": str(c_units),
              "aligned_after_Q": exact_record(Fraction(c_units, 1 << p.fraction_bits))},
        "sum_integer_units": str(total_units),
        "before_final_round": exact_record(before),
        "exact_real_sum": exact_record(sum(terms, cv)),
        "final_rounding": {"mode": "FP32_RZ", "bits": f"0x{bits:08x}",
                           "value": exact_record(rounded),
                           "discarded": exact_record(before - rounded)},
        "unresolved_hardware_rules": [
            "zero-group exponent participation is the public model convention, not identified uniquely by these pilots",
            "negative input zero is rejected; exact cancellation uses +0 as a declared model convention",
        ],
    }
    return Result(bits, maximum, tuple(terms), cv, before, trace)

def predict_paths(case: Case, parameters: Parameters = Parameters()) -> dict:
    f = predict(case, parameters)
    zero = Case(case.case_id + ":P", case.a, case.b, case.scale_a, case.scale_b, 0)
    p = predict(zero, parameters) if case.c_bits else f
    exact_add = FloatBits(FP32, p.bits).to_fraction() + f.c_value
    e = round_fraction(exact_add, FP32).bits  # Existing reviewed exact RNE primitive.
    return {"case_id": case.case_id, "bits": {"F": f"0x{f.bits:08x}", "P": f"0x{p.bits:08x}", "E": f"0x{e:08x}"},
            "F_trace": f.trace, "P_trace": p.trace,
            "E_trace": {"operation": "independent exact FP32 add.rn", "P_bits": f"0x{p.bits:08x}",
                        "C_bits": f"0x{case.c_bits:08x}", "exact_sum": exact_record(exact_add), "bits": f"0x{e:08x}"},
            "final_only_F_bits": f"0x{round_f32_rz(sum(f.terms, f.c_value)):08x}"}

def decoded_operands(case: Case) -> tuple[tuple[Fraction, ...], tuple[Fraction, ...]]:
    out_a, out_b = [], []
    for i in range(64):
        ma, ea = normal_ue4m3(case.scale_a[i // 16])
        mb, eb = normal_ue4m3(case.scale_b[i // 16])
        out_a.append(e2m1(case.a[i]) * ma * pow2(ea))
        out_b.append(e2m1(case.b[i]) * mb * pow2(eb))
    return tuple(out_a), tuple(out_b)

def reencoding_conditions(old: Case, new: Case, parameters: Parameters = Parameters()) -> dict:
    old_result, new_result = predict(old, parameters), predict(new, parameters)
    equal_inputs = decoded_operands(old) == decoded_operands(new) and old.c_bits == new.c_bits
    same_exponent = old_result.exponent == new_result.exponent
    coarse = pow2(max(old_result.exponent, new_result.exponent) - parameters.fraction_bits)
    values = (*old_result.terms, old_result.c_value)
    exact_grid = all((v / coarse).denominator == 1 for v in values)
    return {"scope": "sufficient conditions inside this declared model, not a hardware-wide theorem",
            "same_decoded_A_B_and_C_bits": equal_inputs,
            "same_group_partition": True,
            "condition_1_same_common_exponent": equal_inputs and same_exponent,
            "condition_2_all_terms_on_coarser_grid": equal_inputs and exact_grid,
            "coarser_grid": exact_record(coarse),
            "sufficient_condition_holds": equal_inputs and (same_exponent or exact_grid),
            "old_exponent": old_result.exponent, "new_exponent": new_result.exponent,
            "old_bits": f"0x{old_result.bits:08x}", "new_bits": f"0x{new_result.bits:08x}",
            "model_outputs_equal": old_result.bits == new_result.bits}

