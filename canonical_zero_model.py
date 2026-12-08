"""Finite arithmetic under an explicitly selected canonical-zero contract."""
from dataclasses import replace
from pathlib import Path
import sys
from model_policy import ZERO_POLICY, Unsupported, supported_policy

from zero_policy_model import Case, Result, Parameters, OutsideScope, predict as _legacy_predict
from numeric import FP32, FloatBits, round_fraction

MODEL_VERSION = "gst-cpu-0.4.0-canonical-native-zero"


class CanonicalZeroModel:
    def __init__(self, evidence):
        if not supported_policy(evidence) or evidence.policy != ZERO_POLICY:
            raise Unsupported("The modeled arithmetic requires the canonical-zero policy")
        self.evidence = evidence
        self.reference_calls = 0

    def predict(self, case):
        if len(case.a) != 64 or len(case.b) != 64:
            raise OutsideScope("exactly 64 A and B codes required")
        for q in (*case.a, *case.b):
            if type(q) is not int or not 0 <= q <= 15:
                raise OutsideScope("E2M1 must be one nibble")
        if case.c_bits == 0x80000000 and any((a & 7) and (b & 7) for a, b in zip(case.a, case.b)):
            raise OutsideScope("C=-0 with active products has an unidentified zero-exponent-tag interaction; the initial-+0 canonical-output chain never needs it")
        projected = Case(case.case_id, tuple(0 if q == 8 else q for q in case.a),
                         tuple(0 if q == 8 else q for q in case.b),
                         case.scale_a, case.scale_b, 0 if case.c_bits == 0x80000000 else case.c_bits)
        self.reference_calls += 1
        result = _legacy_predict(projected)
        # The legacy integer sum already uses canonical +0, now an explicit
        # observed candidate contract rather than an unresolved sign guess.
        trace = dict(result.trace)
        trace.update({"model_version": MODEL_VERSION, "raw_input": case.to_json(),
                      "raw_C_bits": f"0x{case.c_bits:08x}",
                      "negative_zero_positions": {"A": [i for i, q in enumerate(case.a) if q == 8],
                                                  "B": [i for i, q in enumerate(case.b) if q == 8]},
                      "zero_result_contract": {"policy": ZERO_POLICY, "evidence": "assumed in CPU model",
                                               "observed_case_ids": (),
                                               "scope": "Declared normal-scale native model, supported by three saved boundary observations on the bound device; not exhaustive proof of all hardware inputs."},
                      "C_negative_zero_scope": "Supported for empty active set only; other C=-0 inputs remain outside scope.",
                      "zero_tag_contract": {"inactive_groups": "excluded from active exponent maximum",
                                            "empty_active_set": "canonical +0 if C is either zero; otherwise retain C under the declared arithmetic",
                                            "exact_zero_sign": "canonical +0 under the activated, observed candidate contract",
                                            "fixed_zero_exponent": "-143 remains a computational convention, not a newly identified hardware tag"},
                      "evidence_scope": "EXP-RANGE-009 supports canonical +0 for the three frozen empty/loss/carry boundaries; earlier negative-zero participation observations are reused.",
                      "unverified_extensions": ["Fixed zero exponent tag remains a model convention; C=-0 with active products is excluded.",
                                                "Nonnormal scales and nonzero subnormal/nonfinite C remain excluded."]})
        return Result(result.bits, result.exponent, result.terms, result.c_value, result.pre_round, trace)

    def predict_paths(self, case):
        f = self.predict(case)
        # For the only admitted C=-0 case all products are zero, so P's +0
        # result follows directly from the same canonical-empty contract.
        reused = case.c_bits in (0, 0x80000000)
        p = f if reused else self.predict(replace(case, case_id=case.case_id + ":P", c_bits=0))
        e = round_fraction(FloatBits(FP32, p.bits).to_fraction() + f.c_value, FP32)
        return {"model_version": MODEL_VERSION, "case_id": case.case_id,
                "bits": {"F": f"0x{f.bits:08x}", "P": f"0x{p.bits:08x}", "E": e.hex()},
                "F_trace": f.trace, "P_trace": None if reused else p.trace,
                "P_reused_by_same_C_or_empty_canonical_zero_contract": reused}
