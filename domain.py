"""Fixed B encodings and a finite union of products of raw G16 activation choices."""

from datetime import datetime, timedelta, timezone
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
import sys


from rules_api import Context, Operand, certify_b, assume_execution_model, assess_all_normal_a






def read(path):
    return json.loads(path.read_bytes())




def pack(q, s):
    return {"q": "".join(format(x, "x") for x in q), "s": s}


def unpack(group):
    raw, scale = group["q"], group["s"]
    if len(raw) != 16 or any(ch not in "0123456789abcdef" for ch in raw):
        raise ValueError("Expected exactly 16 raw E2M1 nibbles")
    if type(scale) is not int or not 8 <= scale <= 126:
        raise ValueError("Expected a positive normal block scale")
    return tuple(int(ch, 16) for ch in raw), scale


def payload(groups):
    parts = [unpack(g) for g in groups]
    return Operand(tuple(x for q, _ in parts for x in q), tuple(s for _, s in parts))




def point_iter(item):
    for m, mode in enumerate(item["modes"]):
        for choices in product(*(range(len(g)) for g in mode["groups"])):
            yield (m, *choices)


def activation(item, point):
    groups = item["modes"][point[0]]["groups"]
    return payload([options[j] for options,j in zip(groups, point[1:], strict=True)])


def admit(item, evidence):
    ctx = Context(**item["context"])
    if evidence is None:
        raise ValueError("The execution and canonical-zero binding must be loaded")
    groups = ctx.k // 16
    if not item["modes"] or any(len(m["groups"]) != groups for m in item["modes"]):
        raise ValueError("Each mode must supply every G16 group")
    for mode in item["modes"]:
        for options in mode["groups"]:
            if not options or len({unpack(choice) for choice in options}) != len(options):
                raise ValueError("Expected a nonempty set of distinct legal local choices")
    bo, bn = payload(item["old"]), payload(item["new"])
    cert = certify_b([bo], [bn], k=ctx.k)
    static = assess_all_normal_a(cert, ctx, evidence)
    if not static.get("columns") or any(x["required_conditions"] for x in static["columns"]):
        raise ValueError("A bound original-weight, initial-+0, fixed-alpha consumer is required")
    return ctx, cert, static
