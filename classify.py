"""Prove all inputs or replay one suggested legal input using the existing exact numeric model."""

from fractions import Fraction
import json
import sys

from domain import Context, activation, assume_execution_model, payload, read
from residue_guard import prove
from canonical_zero_model import CanonicalZeroModel, Case
from numeric import FP16, FP32, FloatBits, mul_rn, rn


def reference_path(model,a,b,ctx,name):
    carry, prefix = 0,[]
    for step in range(ctx.k//64):
        pos,g = 64*step,4*step
        carry = model.predict(Case(f"{name}-{step}",a.q[pos:pos+64],b.q[pos:pos+64],
                                   a.scales[g:g+4],b.scales[g:g+4],carry)).bits
        prefix.append(carry)
    p = mul_rn(FloatBits(FP32,ctx.old_alpha_bits),FloatBits(FP32,carry),FP32)
    z = rn(Fraction(0)+p.to_fraction(),FP32) if p.kind=="finite" else p
    return [*prefix,rn(z,FP16).bits]


def words(path):
    return [f"0x{x:08x}" for x in path[:-1]]+[f"0x{path[-1]:04x}"]


def capture(item,point,model,ctx):
    a = activation(item,point)
    result = {s:reference_path(model,a,payload(item[s]),ctx,item["id"]) for s in ("old","new")}
    return {"point":list(point),"raw_A":{"q":a.q,"scales":a.scales},**{s:words(p) for s,p in result.items()},
            "final_differs":result["old"][-1]!=result["new"][-1]}


def classify(item):
    ctx = Context(**item["context"])
    evidence = assume_execution_model(ctx.k)
    proof = prove(item,evidence)
    witness = None
    decision = proof["decision"]
    if decision=="unknown":
        witness = capture(item,proof["obstruction"]["hint"],CanonicalZeroModel(evidence.zero_contract),ctx)
        if witness["final_differs"]:
            decision = "counterexample"
    return {"decision":decision,"guarantee":proof.get("guarantee"),"proof":proof,"one_exact_replay":witness}


