"""GST v0.2 normal-domain zero-product participation policy.

The historical gst_model.py is unchanged. Only group participation differs;
all codecs and exact Q/RZ/RNE primitives are reused from that frozen baseline.
"""
from dataclasses import dataclass, asdict
from fractions import Fraction
from pathlib import Path
import sys

from gst_model import (Case, Result, OutsideScope, e2m1, normal_ue4m3,
                       c_decomposition, pow2, q_units, round_f32_rz, exact_record)
from numeric import FP32, FloatBits, round_fraction

MODEL_VERSION = "gst-cpu-0.2.0-zero-products"
POLICIES = ("include_all_groups", "omit_all_zero_products", "omit_zero_dot_diagnostic")


@dataclass(frozen=True)
class Parameters:
    group_size: int = 16
    k: int = 64
    fraction_bits: int = 35
    zero_group_policy: str = "omit_all_zero_products"
    final_rounding: str = "FP32_RZ"

    def __post_init__(self):
        if (self.group_size, self.k, self.fraction_bits, self.final_rounding) != (16, 64, 35, "FP32_RZ"):
            raise OutsideScope("v0.2 fixes G16/K64/F35/RZ; this update changes only zero participation")
        if self.zero_group_policy not in POLICIES:
            raise OutsideScope("unknown zero participation policy")


def analyze(case: Case, parameters: Parameters = Parameters()):
    if len(case.a) != 64 or len(case.b) != 64 or len(case.scale_a) != 4 or len(case.scale_b) != 4:
        raise OutsideScope("64 A/B codes and four A/B scales required")
    a, b = tuple(map(e2m1, case.a)), tuple(map(e2m1, case.b))
    groups = []
    for g in range(4):
        ma, ea = normal_ue4m3(case.scale_a[g])
        mb, eb = normal_ue4m3(case.scale_b[g])
        products = tuple(a[i] * b[i] for i in range(16 * g, 16 * (g + 1)))
        nonzero_count = sum(x != 0 for x in products)
        dot = sum(products, Fraction())
        if parameters.zero_group_policy == "include_all_groups":
            participates = True
        elif parameters.zero_group_policy == "omit_all_zero_products":
            participates = nonzero_count > 0
        else:
            participates = dot != 0  # Explicitly diagnostic, contradicted by the cancellation probe.
        groups.append({"group": g, "dot": dot, "ma": ma, "ea": ea, "mb": mb, "eb": eb,
                       "s": dot * ma * mb, "eg": ea + eb,
                       "physical": dot * ma * mb * pow2(ea + eb),
                       "nonzero_product_count": nonzero_count,
                       "all_products_zero": nonzero_count == 0,
                       "all_A_zero": all(a[i] == 0 for i in range(16 * g, 16 * (g + 1))),
                       "all_B_zero": all(b[i] == 0 for i in range(16 * g, 16 * (g + 1))),
                       "participates": participates})
    mc, ec, cv = c_decomposition(case.c_bits, parameters.fraction_bits)
    maximum = max([g["eg"] for g in groups if g["participates"]] + [ec])
    include_all_maximum = max([g["eg"] for g in groups] + [ec])
    return groups, (mc, ec, cv), maximum, include_all_maximum


def predict(case: Case, parameters: Parameters = Parameters()) -> Result:
    groups, (mc, ec, cv), maximum, include_all_maximum = analyze(case, parameters)
    total_units = 0
    traces = []
    terms = []
    for g in groups:
        aligned = g["s"] * pow2(g["eg"] - maximum)
        units = q_units(aligned, 35)
        after = Fraction(units, 1 << 35)
        restored = after * pow2(maximum)
        total_units += units
        terms.append(g["physical"])
        index = g["group"]
        traces.append({"group": index, "scale_a_bits": f"0x{case.scale_a[index]:02x}",
                       "scale_b_bits": f"0x{case.scale_b[index]:02x}",
                       "scale_a_mantissa": exact_record(g["ma"]), "scale_a_exponent": g["ea"],
                       "scale_b_mantissa": exact_record(g["mb"]), "scale_b_exponent": g["eb"],
                       "exact_dot_p": exact_record(g["dot"]), "scaled_mantissa_s": exact_record(g["s"]),
                       "scale_exponent_e_g": g["eg"], "physical_group_value": exact_record(g["physical"]),
                       "nonzero_product_count": g["nonzero_product_count"],
                       "all_products_zero": g["all_products_zero"], "all_A_zero": g["all_A_zero"],
                       "all_B_zero": g["all_B_zero"], "participates_in_Emax": g["participates"],
                       "alignment_shift": g["eg"] - maximum,
                       "aligned_before_Q": exact_record(aligned), "Q_integer_units": str(units),
                       "aligned_after_Q": exact_record(after), "restored_after_Q": exact_record(restored),
                       "physical_discarded": exact_record(g["physical"] - restored)})
    c_aligned = mc * pow2(ec - maximum)
    c_units = q_units(c_aligned, 35)
    total_units += c_units
    pre_round = Fraction(total_units) * pow2(maximum - 35)
    bits = round_f32_rz(pre_round)
    trace = {"model_version": MODEL_VERSION, "case_id": case.case_id, "parameters": asdict(parameters),
             "group_dot_normalized": False, "common_exponent": maximum,
             "historical_include_all_exponent": include_all_maximum,
             "physical_quantization_grid": exact_record(pow2(maximum - 35)), "groups": traces,
             "C": {"bits": f"0x{case.c_bits:08x}", "mantissa": exact_record(mc), "exponent": ec,
                   "zero_rule": "-108-F retained model convention; not identified by EXP-PILOT-006" if case.c_bits == 0 else None,
                   "aligned_before_Q": exact_record(c_aligned), "Q_integer_units": str(c_units),
                   "aligned_after_Q": exact_record(Fraction(c_units, 1 << 35))},
             "sum_integer_units": str(total_units), "before_final_round": exact_record(pre_round),
             "exact_real_sum": exact_record(sum(terms, cv)),
             "final_rounding": {"mode": "FP32_RZ", "bits": f"0x{bits:08x}",
                                "value": exact_record(FloatBits(FP32, bits).to_fraction())},
             "zero_tag_contract": {"inactive_groups": "excluded; no fixed hardware tag inferred",
                                   "empty_active_set": "use C exponent as a model convention",
                                   "exact_zero_sign": "+0 model convention"},
             "evidence_scope": "006 supports both-operands-+0 exclusion versus nonzero cancellation retention on the saved native path",
             "unverified_extensions": ["other all-zero-product formations are implemented by the stated policy, not measured by the three probes",
                                       "fixed zero tags, negative zero, nonnormal scales, subnormal/nonfinite C remain unidentified or excluded"]}
    return Result(bits, maximum, tuple(terms), cv, pre_round, trace)


def predict_paths(case: Case, parameters: Parameters = Parameters()):
    f = predict(case, parameters)
    if case.c_bits == 0:
        p = f
    else:
        p = predict(Case(case.case_id + ":P", case.a, case.b, case.scale_a, case.scale_b, 0), parameters)
    e = round_fraction(FloatBits(FP32, p.bits).to_fraction() + f.c_value, FP32)
    return {"model_version": MODEL_VERSION, "case_id": case.case_id,
            "bits": {"F": f"0x{f.bits:08x}", "P": f"0x{p.bits:08x}", "E": e.hex()},
            "F_trace": f.trace, "P_trace": p.trace}


