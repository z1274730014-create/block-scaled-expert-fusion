"""Check a fixed encoding, optionally comparing each changed G16 against the same original."""
import argparse
import json
from pathlib import Path

from domain import read, Context, activation, admit, assume_execution_model, point_iter
from carry_difference import prove_terminal
from residue_guard import prove as prove_prefix
from classify import capture
from canonical_zero_model import CanonicalZeroModel
from rules_api import prepare_a, route


def decide(item):
    if "id" not in item:
        item={**item,"id":"candidate"}
    ctx=Context(**item["context"])
    evidence=assume_execution_model(ctx.k)
    _,certificate,static=admit(item,evidence)
    result={"verification_scope":"arithmetic_model","id":item.get("id","candidate"),"changed_G16":list(certificate.changed_groups[0]),
            "B_identity":certificate.identity,"domain_modes":len(item["modes"])}
    if static["decision"]=="accept":
        col=static["columns"][0]
        return {**result,"decision":"accept","rule":col["rule"],"guarantee":col["guarantee"],
                "domain":"all admissible A with positive normal scales under the stated arithmetic model",
                "certificate":col["details"]}
    incomplete=[]
    for name,method in (("signed_residue_equal_prefixes",prove_prefix),("terminal_carry_difference",prove_terminal)):
        proof=method(item,evidence)
        if proof["decision"]=="accept":
            return {**result,"decision":"accept","rule":name,"domain":"all declared modes and local choices",
                    "guarantee":proof["guarantee"],"certificate":proof}
        if proof["obstruction"].get("hint") is not None:
            incomplete.append((name,tuple(proof["obstruction"]["hint"])))
    model=CanonicalZeroModel(evidence.zero_contract)
    tried=set()
    for name,p in incomplete:
        if p not in tried:
            tried.add(p)
            observed=capture(item,p,model,ctx)
            if observed["final_differs"]:
                return {**result,"decision":"counterexample","rule":name+"_with_exact_replay",
                        "domain":"one legal input in the declared domain","witness":observed}
    # A finite union may also be discharged by the original per-A consumer rule.
    # Stream points and stop on a missing proof after the two cheap relational tests.
    count=0
    for p in point_iter(item):
        profile=prepare_a([activation(item,p)],k=ctx.k)
        old=route(profile,certificate,ctx,evidence)
        count+=1
        if old["decision"]!="accept":
            return {**result,"decision":"unknown","first_unproved_old_rule_point":p,
                    "tested_legal_witness_hints":len(tried),"old_rule_points_visited":count}
    return {**result,"decision":"accept","rule":"RULES010_per_A","old_rule_points_visited":count,
            "domain":"all declared modes and local choices","guarantee":"identical final FP16"}


def ablations(item):
    if "id" not in item:
        item={**item,"id":"candidate"}
    result={"joint":decide(item),"singletons":[]}
    if len(result["joint"]["changed_G16"])>=2:
        for g in result["joint"]["changed_G16"]:
            new=list(item["old"])
            new[g]=item["new"][g]
            result["singletons"].append(decide({**item,"id":f"{item['id']}_only_g{g}","new":new}))
    return result




def demonstration():
    """Generate fresh uniform operands for a minimal interface check."""
    from rules_api import CONTRACTS
    one = 0x3f800000
    old = {"q": "2" * 16, "s": 56}
    new = {"q": "4" * 16, "s": 48}
    return {"id": "interface-check", "context": {"k": 128, "contract": CONTRACTS[128],
            "gx_bits": one, "old_global_bits": one, "new_global_bits": one,
            "old_alpha_bits": one, "new_alpha_bits": one},
            "old": [old] * 8, "new": [new] * 8, "modes": [{"groups": [[old] for _ in range(8)]}]}

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--input", type=Path, help="a local JSON candidate")
    mode.add_argument("--demo", action="store_true", help="generate a small synthetic example in memory")
    parser.add_argument("--ablations", action="store_true", help="also check each edit by itself")
    args = parser.parse_args()
    candidate = demonstration() if args.demo else read(args.input)
    print(json.dumps(ablations(candidate) if args.ablations else decide(candidate), indent=2))
