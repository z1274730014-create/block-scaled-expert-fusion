"""Unified local equal-value B rules. No native numerical model is imported.

Cold preparation authenticates finite raw inputs and B equality once. Hot rules
use trusted immutable profiles. The optional cell rule computes group dots and
abstract bounds, never actual native C, Q35 truncations or FP32 RZ results.
"""
from dataclasses import dataclass, asdict, is_dataclass
from fractions import Fraction
import hashlib
import importlib.util
import json
from pathlib import Path
import sys

from model_policy import ZeroPolicy, supported_policy

import guard as _cell
from numeric import FloatBits, FP32

VERSION = "local-equal-value-rules-1.0.0"
MODEL_VERSION = "gst-cpu-0.4.0-canonical-native-zero"
CONTRACTS = {
    128: "GST64x2:F35:RZ:omit_all_zero_products:C0:fixed_alpha:mulRN32:zeroFMA:FP16RN",
    4096: "GST64x64:K4096:G16:F35:RZ:canonical_zero:C0:fixed_alpha:mulRN32:zeroFMA:FP16RN",
}
Q2 = _cell.Q2
_trusted_a, _trusted_b = {}, {}


class Unsupported(ValueError):
    pass


@dataclass(frozen=True)
class Operand:
    q: tuple[int, ...]
    scales: tuple[int, ...]


@dataclass(frozen=True)
class Context:
    k: int
    gx_bits: int
    old_global_bits: int
    new_global_bits: int
    old_alpha_bits: int
    new_alpha_bits: int
    contract: str
    initial_c_bits: int = 0
    model_version: str = MODEL_VERSION


@dataclass(frozen=True)
class AProfile:
    k: int
    rows: tuple[Operand, ...]
    exponents: tuple[tuple[int, ...], ...]
    ranges: tuple[tuple[int, int], ...]
    masks: tuple[tuple[int, ...], ...]
    whole: tuple[int, int]
    identity: str
    cost: tuple[tuple[str, int], ...]


@dataclass(frozen=True)
class BCertificate:
    k: int
    old: tuple[Operand, ...]
    new: tuple[Operand, ...]
    old_exponents: tuple[tuple[int, ...], ...]
    new_exponents: tuple[tuple[int, ...], ...]
    ranges: tuple[tuple[int, int], ...]
    masks: tuple[tuple[int, ...], ...]
    changed_groups: tuple[tuple[int, ...], ...]
    whole: tuple[int, int]
    identity: str
    cost: tuple[tuple[str, int], ...]








@dataclass(frozen=True)
class ModelAssumptions:
    k: int
    contract: str
    zero_contract: ZeroPolicy

def assume_execution_model(k):
    """Select a mathematical contract without making a hardware-registration claim."""
    if k not in CONTRACTS:
        raise Unsupported("The supported reduction lengths are 128 and 4096")
    return ModelAssumptions(k, CONTRACTS[k], ZeroPolicy())

def _operand(value, k):
    if k not in CONTRACTS:
        raise Unsupported("Only K128/K4096 are supported")
    row = Operand(tuple(value.q), tuple(value.scales))
    if len(row.q) != k or len(row.scales) != k // 16:
        raise Unsupported("The complete q and G16 scale lengths must match K")
    if any(type(q) is not int or not 0 <= q <= 15 for q in row.q):
        raise Unsupported("Finite raw E2M1 nibbles required")
    if any(type(s) is not int or not 8 <= s <= 126 for s in row.scales):
        raise Unsupported("All raw scales must be positive normal UE4M3; no normalization/filtering")
    return row


def _exponents(row):
    return tuple((s >> 3) - 7 for s in row.scales)


def _masks(row):
    masks = [0] * len(row.scales)
    for k, q in enumerate(row.q):
        if q & 7:
            masks[k // 16] |= 1 << (k % 16)
    return tuple(masks)


def _whole(ranges):
    return min(x[0] for x in ranges), max(x[1] for x in ranges)


def _identity(label, k, rows):
    digest = hashlib.sha256(f"{label}:{k}:{len(rows)}:".encode("ascii"))
    for row in rows:
        digest.update(bytes(row.q))
        digest.update(bytes(row.scales))
    return digest.hexdigest()


def prepare_a(rows, *, k):
    rows = tuple(_operand(x, k) for x in rows)
    if not rows:
        raise Unsupported("Nonempty A block required")
    exps = tuple(map(_exponents, rows))
    ranges = tuple((min(x), max(x)) for x in exps)
    cost = (("A_q_validations", k * len(rows)), ("A_mask_q_positions", k * len(rows)),
            ("A_scale_reductions", k // 16 * len(rows)), ("identity_payload_bytes", (k + k // 16) * len(rows)))
    out = AProfile(k, rows, exps, ranges, tuple(map(_masks, rows)), _whole(ranges), _identity("A", k, rows), cost)
    _trusted_a[id(out)] = out
    return out


def certify_b(old_columns, new_columns, *, k):
    old, new = tuple(_operand(x, k) for x in old_columns), tuple(_operand(x, k) for x in new_columns)
    if not old or len(old) != len(new):
        raise Unsupported("Matching nonempty B column blocks required")
    changes = []
    for bo, bn in zip(old, new):
        ou, nu = tuple(map(_cell.scale_units, bo.scales)), tuple(map(_cell.scale_units, bn.scales))
        changed = set(g for g, (so, sn) in enumerate(zip(bo.scales, bn.scales)) if so != sn)
        for pos, (qo, qn) in enumerate(zip(bo.q, bn.q)):
            if Q2[qo] * ou[pos // 16] != Q2[qn] * nu[pos // 16]:
                raise Unsupported(f"B decoded values differ at K={pos}")
            if (qo & 7) == 0 or (qn & 7) == 0:
                if qo != qn:
                    raise Unsupported(f"B raw zero code differs at K={pos}")
            if qo != qn:
                changed.add(pos // 16)
        changes.append(tuple(sorted(changed)))
    oe, ne = tuple(map(_exponents, old)), tuple(map(_exponents, new))
    ranges = tuple((min(x + y), max(x + y)) for x, y in zip(oe, ne))
    cost = (("B_q_validations", 2 * k * len(old)), ("B_q_scale_equality_products", 2 * k * len(old)),
            ("B_equality_positions", k * len(old)), ("B_scale_reductions", 2 * k // 16 * len(old)),
            ("B_mask_q_positions", k * len(old)), ("identity_payload_bytes", 2 * (k + k // 16) * len(old)))
    out = BCertificate(k, old, new, oe, ne, ranges, tuple(map(_masks, old)), tuple(changes),
                       _whole(ranges), _identity("B-old-new", k, old + new), cost)
    _trusted_b[id(out)] = out
    return out


def _validate_context(ctx, k):
    if (not isinstance(ctx, Context) or ctx.k != k or ctx.contract != CONTRACTS[k]
            or ctx.model_version != MODEL_VERSION or type(ctx.initial_c_bits) is not int or ctx.initial_c_bits != 0):
        raise Unsupported("Matching K, canonical model, accepted consumer contract and initial +0 required")
    if ctx.old_global_bits != ctx.new_global_bits or ctx.old_alpha_bits != ctx.new_alpha_bits:
        raise Unsupported("B global and actual alpha must have identical bits on both paths")
    for bits in (ctx.gx_bits, ctx.old_global_bits, ctx.old_alpha_bits):
        if type(bits) is not int or not 0 < bits < 0x7f800000:
            raise Unsupported("Positive finite FP32 global and actual-alpha inputs required")


def _conditions(evidence, k):
    if (not isinstance(evidence, ModelAssumptions) or evidence.k != k
            or evidence.contract != CONTRACTS[k] or not supported_policy(evidence.zero_contract)):
        raise Unsupported("Select a model contract with the matching reduction length")
    return []


def _verdict(rule, passed, quantifier, guarantee, ctx, evidence, details, cost):
    missing = _conditions(evidence, ctx.k)
    return {"decision": ("conditional" if missing else "accept") if passed else "unknown",
            "relation_condition_passed": passed, "rule": rule, "A_quantifier": quantifier,
            "guarantee": guarantee if passed else None,
            "required_conditions": missing if passed else [],
            "certified_FP16": details.get("certified_FP16") if passed else None,
            "details": details, "decision_cost": cost,
            "contract": ctx.contract, "model_version": MODEL_VERSION,
            "context": asdict(ctx), "evidence": None if evidence is None else {
                "kind": "arithmetic_model", "zero_policy": evidence.zero_contract.policy},
            "scope": "Declared bound model/consumer; future execution must honor this contract. Not an unconditional hardware-wide theorem."}


def _range(arange, brange):
    lo, hi = arange[0] + brange[0], arange[1] + brange[1]
    return {"exponent_bounds": [lo, hi], "span": hi - lo, "threshold": 27, "lattice_exponent": lo - 8}


def _range_verdict(arange, brange, ctx, evidence, *, universal):
    details = _range(arange, brange)
    return _verdict("B_only_span27" if universal else "actual_A_span27", details["span"] <= 27,
                    "all_admissible_A" if universal else "this_actual_A", "all_native_prefixes_and_final_FP16_equal",
                    ctx, evidence, details, {"range_predicates": 1, "q_products": 0, "native_reference_calls": 0})


def assess_all_normal_a(b, context, evidence=None):
    """B-only universal theorem: no A profile/data needed; no dynamic fallback."""
    try:
        if _trusted_b.get(id(b)) is not b:
            raise Unsupported("Load B using certify_b; caller-made profiles are not trusted")
        _validate_context(context, b.k)
        whole = _range_verdict((-6, 8), b.whole, context, evidence, universal=True)
        reuse_whole = whole["relation_condition_passed"] or len(b.ranges) == 1
        columns = [whole] * len(b.ranges) if reuse_whole else [_range_verdict((-6, 8), r, context, evidence, universal=True) for r in b.ranges]
        passed = all(x["relation_condition_passed"] for x in columns)
        decision = "unknown" if not passed else "conditional" if any(x["decision"] == "conditional" for x in columns) else "accept"
        return {"decision": decision, "A_quantifier": "all_admissible_A", "B_identity": b.identity,
                "whole_block_attempt": whole, "columns": columns,
                "future_A_domain_obligation": "Unchanged A, finite E2M1 including both zeros, all positive normal UE4M3 scales, complete K.",
                "cold_B_preparation_cost": dict(b.cost), "decision_range_predicates": 1 if reuse_whole else 1 + len(columns)}
    except (Unsupported, AttributeError, KeyError) as exc:
        return {"decision": "unknown", "reason": str(exc), "A_quantifier": "all_admissible_A"}


def _active(a, ai, b, bi, ctx, evidence):
    steps = []
    active_groups = 0
    for step in range(ctx.k // 64):
        active, masks = [], []
        for g in range(4 * step, 4 * step + 4):
            mask = a.masks[ai][g] & b.masks[bi][g]
            masks.append(mask)
            if mask:
                active.append(g)
        active_groups += len(active)
        old_max = max((a.exponents[ai][g] + b.old_exponents[bi][g] for g in active), default=None)
        new_max = max((a.exponents[ai][g] + b.new_exponents[bi][g] for g in active), default=None)
        steps.append({"step": step, "masks": masks, "active_groups": active, "old_max": old_max, "new_max": new_max})
    passed = all(x["old_max"] == x["new_max"] for x in steps)
    return _verdict("active_scale_max", passed, "this_actual_A", "all_native_prefixes_and_final_FP16_equal", ctx, evidence,
                    {"steps": steps}, {"mask_intersections": ctx.k // 16, "active_exponent_additions": 2 * active_groups,
                                       "q_products": 0, "native_reference_calls": 0})


def _consumer_cell(a, ai, b, bi, ctx, evidence):
    # New local-equality adapter: one physical dot sequence, TWO exponent tracks.
    # The old migration prepare/check APIs are deliberately not used.
    ar, bo = a.rows[ai], b.old[bi]
    old_stages, new_stages = [], []
    for step in range(ctx.k // 64):
        terms, valuations, oe, ne = [], [], [], []
        for g in range(4 * step, 4 * step + 4):
            ma, ea = _cell.scale_parts(ar.scales[g])
            mb, eb = _cell.scale_parts(bo.scales[g])
            dot4 = sum(Q2[ar.q[k]] * Q2[bo.q[k]] for k in range(16*g, 16*g+16))
            units = (dot4 * ma * mb) << (ea + eb + 12)
            terms.append(Fraction(units, 1 << 20))
            valuations.append(_cell.valuation_units(units))
            oe.append(a.exponents[ai][g] + b.old_exponents[bi][g])
            ne.append(a.exponents[ai][g] + b.new_exponents[bi][g])
        shared = (tuple(terms), tuple(valuations), sum(terms, Fraction()))
        old_stages.append(_cell.Stage(shared[0], tuple(oe), shared[1], shared[2]))
        new_stages.append(_cell.Stage(shared[0], tuple(ne), shared[1], shared[2]))
    old, new = _cell.enclose(old_stages), _cell.enclose(new_stages)
    alpha = FloatBits(FP32, ctx.old_alpha_bits).to_fraction()
    lower = alpha * min(old[-1].lower, new[-1].lower)
    upper = alpha * max(old[-1].upper, new[-1].upper)
    left, right = _cell.consumer_round(lower), _cell.consumer_round(upper)
    passed = left.bits == right.bits and 0x0400 <= left.magnitude <= 0x7bff
    details = {"certified_FP16": left.hex() if passed else None,
               "product_lower": lower, "product_upper": upper, "endpoint_FP16": [left.hex(), right.hex()],
               "old_bounds": old, "new_bounds": new,
               "physical_group_contributions": [stage.terms for stage in old_stages],
               "old_scale_exponents": [stage.exponents for stage in old_stages],
               "new_scale_exponents": [stage.exponents for stage in new_stages],
               "shared_physical_terms_basis": "Certified pointwise equal B with unchanged A; no new-path dot pass",
               "reason": "One normal FP16 consumer cell contains both abstract intervals" if passed else "Interval crosses a cell or its endpoint result is outside the normal nonzero FP16 subset"}
    return _verdict("local_consumer_cell", passed, "this_actual_A", "final_FP16_equal_only", ctx, evidence, details,
                    {"q_products": ctx.k, "group_dot_sums": ctx.k // 16, "abstract_stage_updates": 2 * ctx.k // 64,
                     "endpoint_RN32_RN16_compositions": 2, "native_reference_calls": 0})


def route(a, b, context, evidence=None, *, use_consumer_cell=True, requested_quantifier="actual_A"):
    """Per-column universal -> actual whole range -> necessary per-cell rules.

    all_A requests are sent only to assess_all_normal_a. A mixed result never
    promotes actual-A rules to a universal quantifier.
    """
    if requested_quantifier == "all_A":
        return assess_all_normal_a(b, context, evidence)
    if requested_quantifier != "actual_A":
        return {"decision": "unknown", "reason": "Unknown requested quantifier"}
    try:
        if _trusted_a.get(id(a)) is not a or _trusted_b.get(id(b)) is not b or a.k != b.k:
            raise Unsupported("Prepared immutable A and certified B with matching K required")
        _validate_context(context, a.k)
        _conditions(evidence, a.k)
        static = assess_all_normal_a(b, context, evidence)
        whole = None if all(x["relation_condition_passed"] for x in static["columns"]) else _range_verdict(a.whole, b.whole, context, evidence, universal=False)
        cells = []
        for ai in range(len(a.rows)):
            line = []
            for bi in range(len(b.old)):
                attempts = [static["columns"][bi]]
                chosen = attempts[-1]
                if not chosen["relation_condition_passed"]:
                    chosen = whole if whole["relation_condition_passed"] or (len(a.rows) == len(b.old) == 1) else _range_verdict(a.ranges[ai], b.ranges[bi], context, evidence, universal=False)
                    attempts.append(chosen)
                if not chosen["relation_condition_passed"]:
                    chosen = _active(a, ai, b, bi, context, evidence)
                    attempts.append(chosen)
                if not chosen["relation_condition_passed"] and use_consumer_cell:
                    chosen = _consumer_cell(a, ai, b, bi, context, evidence)
                    attempts.append(chosen)
                line.append({"A_row": ai, "B_column": bi, "result": chosen, "attempts": attempts})
            cells.append(line)
        results = [x["result"] for row in cells for x in row]
        decision = "unknown" if any(x["decision"] == "unknown" for x in results) else "conditional" if any(x["decision"] == "conditional" for x in results) else "accept"
        return {"version": VERSION, "decision": decision,
                "A_quantifier": "all_admissible_A" if all(x["A_quantifier"] == "all_admissible_A" for x in results) else "this_actual_A",
                "A_identity": a.identity, "B_identity": b.identity, "context": asdict(context),
                "counts": {s: sum(x["decision"] == s for x in results) for s in ("accept", "conditional", "unknown")},
                "cold_preparation_cost": {"A": dict(a.cost), "B": dict(b.cost)},
                "shared_range_attempts": {"B": static, "actual_whole_block": whole}, "cells": cells,
                "cost_note": "Preparation is separate and reusable. B-column/whole-range results are shared; per-cell attempts name exact dynamic work. No speedup claim; no native reference execution."}
    except (Unsupported, AttributeError, KeyError) as exc:
        return {"decision": "unknown", "reason": str(exc), "A_quantifier": "this_actual_A"}


def json_default(value):
    if is_dataclass(value):
        return asdict(value)
    if isinstance(value, Fraction):
        return {"numerator": str(value.numerator), "denominator": str(value.denominator)}
    raise TypeError(type(value).__name__)


def check_payload(payload, evidence=None, *, use_consumer_cell=True, requested_quantifier="actual_A"):
    """Convenience cold path; JSON q/scale/FP32 bits are integers, never floats."""
    try:
        k = payload["K"]
        ctx = Context(k=k, **payload["context"])
        b = certify_b((Operand(tuple(x["q"]), tuple(x["scales"])) for x in payload["B_old"]),
                      (Operand(tuple(x["q"]), tuple(x["scales"])) for x in payload["B_new"]), k=k)
        if requested_quantifier == "all_A":
            return assess_all_normal_a(b, ctx, evidence)
        a = prepare_a((Operand(tuple(x["q"]), tuple(x["scales"])) for x in payload["A"]), k=k)
        return route(a, b, ctx, evidence, use_consumer_cell=use_consumer_cell, requested_quantifier=requested_quantifier)
    except (Unsupported, ValueError, TypeError, KeyError) as exc:
        return {"decision": "unknown", "reason": str(exc)}
