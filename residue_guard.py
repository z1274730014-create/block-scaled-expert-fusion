"""Sufficient cross-group residue/carry proof for the bound dense NVFP4 native chain."""

from dataclasses import dataclass
import sys

from domain import admit, assume_execution_model, read, unpack
from rules_api import Q2

HIGH_CARRY = 1 << 36       # |c| >= 2^16 in units of 2^-20
EXACT_INTEGER = 1 << 24    # FP32 represents every smaller integer in those units


@dataclass
class Hull:
    lo: int
    hi: int
    example: tuple


def join(states, key, lo, hi, example):
    if lo > hi:
        return
    if key in states:
        state = states[key]
        state.lo = min(state.lo, lo)
        state.hi = max(state.hi, hi)
    else:
        states[key] = Hull(lo, hi, example)


def local(choice, old, new):
    aq, sa = unpack(choice)
    bq, so = old
    _, sn = new
    ea, eo, en = (v // 8 - 7 for v in (sa, so, sn))
    pairs = [Q2[a] * Q2[b] for a,b in zip(aq, bq, strict=True)]
    active = any(pairs)
    u = sum(pairs) * (8 + sa % 8) * (8 + so % 8) * (1 << (ea + eo + 12))
    residue = ((u > 0) - (u < 0)) if abs(u) % 2 else 0
    return (active and ea+eo == 16, active and ea+en == 16, residue), u


def stage_summary(groups, old, new, step):
    states = {(False, False, 0): Hull(0, 0, ())}
    absolute_bound = 0
    count = 0
    for g in range(4*step, 4*step+4):
        options = [local(x, old[g], new[g]) for x in groups[g]]
        absolute_bound += max(abs(u) for _,u in options)
        combined = {}
        for (oh, nh, total), h in states.items():
            for j, ((o, n, r), u) in enumerate(options):
                join(combined, (oh or o, nh or n, total+r), h.lo+u, h.hi+u, h.example+(j,))
                count += 1
        states = combined
    return states, absolute_bound, count


def rz_units(i):
    magnitude = abs(i)
    shift = max(0, magnitude.bit_length() - 24)
    magnitude = (magnitude >> shift) << shift
    return -magnitude if i < 0 else magnitude


def add_carry(states, lo, hi, odd, example):
    # Before RZ the parity is known. A surviving odd result has fewer than
    # 25 significant bits and retains both sign and value. Coarser RZ is even.
    lo += (lo & 1) != odd
    hi -= (hi & 1) != odd
    if lo > hi:
        return
    if not odd:
        join(states, 0, rz_units(lo), rz_units(hi), example)
        return
    for sign, left, right in ((-1, -EXACT_INTEGER+1, -1), (1, 1, EXACT_INTEGER-1)):
        join(states, sign, max(lo,left), min(hi,right), example)
    if lo <= -EXACT_INTEGER:
        join(states, 0, rz_units(lo), rz_units(min(hi,-EXACT_INTEGER)), example)
    if hi >= EXACT_INTEGER:
        join(states, 0, rz_units(max(lo,EXACT_INTEGER)), rz_units(hi), example)


def prove(item, evidence):
    ctx, cert, _ = admit(item, evidence)
    old, new = ([unpack(x) for x in item[k]] for k in ("old","new"))
    audit = []
    costs = {"local_G16_options": 0, "DP_extensions": 0, "carry_signature_checks": 0,
             "enumerated_complete_A": 0, "native_reference_calls": 0}
    for m, mode in enumerate(item["modes"]):
        groups = mode["groups"]
        carry = {0: Hull(0,0,())}
        for step in range(ctx.k // 64):
            states, absolute_bound, count = stage_summary(groups, old, new, step)
            costs["local_G16_options"] += sum(len(x) for x in groups[4*step:4*step+4])
            costs["DP_extensions"] += count
            following = {}
            events = []
            for rc,ch in carry.items():
                for (oh,nh,rs),h in states.items():
                    costs["carry_signature_checks"] += 1
                    sample = ch.example + h.example
                    low, high = max(ch.lo, -HIGH_CARRY+1), min(ch.hi, HIGH_CARRY-1)
                    if low <= high:
                        balance = rc + rs
                        if oh != nh:
                            events.append([rc,rs,balance])
                            if balance:
                                return {"decision": "unknown", "B_identity": cert.identity, "cost": costs,
                                        "completed_stages": audit, "obstruction": {"mode": m, "step": step,
                                        "coarse_old_new": [oh,nh], "carry_residue": rc,
                                        "group_residue_sum": rs, "balance": balance,
                                        "carry_hull_units": [low,high],
                                        "hint": [m,*sample,*([0]*(len(groups)-len(sample)))]}}
                        # If either encoding has grid 2U, that encoding gives
                        # an even common result after the balance test above.
                        correction = balance if oh or nh else 0
                        odd = False if oh or nh else bool(balance & 1)
                        add_carry(following, low+h.lo-correction, high+h.hi-correction, odd, sample)
                    if ch.lo <= -HIGH_CARRY or ch.hi >= HIGH_CARRY:
                        # Carry dominates every possible scale exponent. Its
                        # common grid is >=2U. A sign-independent triangle
                        # bound keeps a sound range through cancellation/RZ.
                        bound = max(abs(ch.lo),abs(ch.hi)) + absolute_bound
                        join(following, 0, -bound, bound, sample)
            if not following:
                raise ValueError("Empty abstract image of a nonempty valid mode")
            audit.append({"mode": m, "step": step, "group_signatures": len(states),
                          "opposite_grid_carry_group_total": sorted(set(tuple(e) for e in events)),
                          "outgoing_signed_residue_hulls_U": {str(r):[h.lo,h.hi] for r,h in following.items()}})
            carry = following
    return {"decision": "accept", "guarantee": "all native FP32 prefixes and final FP16 equal for all A in the declared union of products",
            "B_identity": cert.identity, "cost": costs, "completed_stages": audit, "obstruction": None}


