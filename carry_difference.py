"""Prove equality of the terminal native accumulator even after prefixes diverge."""
from domain import Context, assume_execution_model, unpack
from domain import admit
from residue_guard import EXACT_INTEGER, Hull, join, stage_summary
from classify import capture
from canonical_zero_model import CanonicalZeroModel


def signed_odd(value):
    return ((value > 0) - (value < 0)) if value & 1 else 0


def sign_segments(hull, delta, parity):
    """Partition integer C_old so sign(C_old) and sign(C_old+delta) are fixed."""
    cuts = sorted({hull.lo, hull.hi + 1, *(x for x in (0,1,-delta,1-delta) if hull.lo < x <= hull.hi)})
    for left, stop in zip(cuts, cuts[1:]):
        lo = left + ((left & 1) != parity)
        hi = stop - 1 - (((stop-1) & 1) != parity)
        if lo <= hi:
            yield lo, hi, signed_odd(lo), signed_odd(lo+delta)


def prove_terminal(item, evidence):
    ctx, cert, _ = admit(item,evidence)
    old, new = ([unpack(g) for g in item[s]] for s in ("old","new"))
    steps, counters = [], {"local_G16_options":0, "group_DP_extensions":0, "carry_transitions":0,
                           "complete_A_enumerations":0, "native_calls":0}

    def verdict(decision, obstruction=None):
        return {"decision":decision,"guarantee":"identical terminal native FP32 and final FP16 throughout all modes"
                if decision=="accept" else None,"B_identity":cert.identity,"steps":steps,"cost":counters,
                "obstruction":obstruction}

    for mode_index,mode in enumerate(item["modes"]):
        groups = mode["groups"]
        states = {(0,0):Hull(0,0,())}
        for stage in range(ctx.k//64):
            signatures, _, count = stage_summary(groups,old,new,stage)
            counters["local_G16_options"] += sum(map(len,groups[4*stage:4*stage+4]))
            counters["group_DP_extensions"] += count
            following = {}
            for (delta, parity), h in states.items():
                for left,right,r_old,r_new in sign_segments(h,delta,parity):
                    for (high_old,high_new,rs), terms in signatures.items():
                        counters["carry_transitions"] += 1
                        # The small integer invariant makes the carry input grid <= U.
                        old_trim = (r_old+rs) if high_old else 0
                        new_trim = (r_new+rs) if high_new else 0
                        next_delta = delta + old_trim - new_trim
                        lo = left + terms.lo - old_trim
                        hi = right + terms.hi - old_trim
                        example = h.example + terms.example
                        if max(abs(lo),abs(hi),abs(lo+next_delta),abs(hi+next_delta)) > EXACT_INTEGER:
                            return verdict("unknown",{"kind":"outside_exact_FP32_integer_envelope",
                                "mode":mode_index,"stage":stage,"old_enclosure_U":[lo,hi],"delta_U":next_delta,
                                "hint":[mode_index,*example,*([0]*(len(groups)-len(example)))]})
                        next_parity = (parity+rs-old_trim) & 1
                        join(following,(next_delta,next_parity),lo,hi,example)
            if not following:
                raise ValueError("Empty relational image of a nonempty mode")
            if len(following)>512:
                return verdict("unknown",{"kind":"state_limit","mode":mode_index,"stage":stage,"hint":None})
            steps.append({"mode":mode_index,"stage":stage,"group_signatures":len(signatures),
                          "states":[{"delta_U":d,"old_parity":p,"old_bounds_U":[v.lo,v.hi]}
                                    for (d,p),v in sorted(following.items())]})
            states = following
        for (delta,_), h in states.items():
            if delta:
                return verdict("unknown",{"kind":"nonzero_terminal_difference_possible","mode":mode_index,
                                          "delta_U":delta,"hint":[mode_index,*h.example]})
    return verdict("accept")


def terminal_with_replay(item, evidence):
    proof = prove_terminal(item,evidence)
    obs = proof["obstruction"]
    hint = obs.get("hint") if obs else None
    replay = None
    if hint is not None:
        replay = capture(item,hint,CanonicalZeroModel(evidence.zero_contract),Context(**item["context"]))
    decision = "counterexample" if replay and replay["final_differs"] else proof["decision"]
    return {"decision":decision,"proof":proof,"replay":replay}


