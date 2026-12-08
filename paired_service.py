"""Measure two warmed service paths on identical requests and validate generated token IDs."""
import argparse
import importlib
import json
from pathlib import Path
from statistics import median
from time import perf_counter


def generated_ids(outputs):
    return [tuple(response.outputs[0].token_ids) for response in outputs]


def measure_pairwise(generate, select, synchronize, prompts, pairs):
    """Select a path before timing. generate(prompts) returns one sequence of IDs per prompt."""
    if pairs < 1 or not prompts:
        raise ValueError("Provide at least one pair and one request")
    for arm in ("split", "fusion"):
        select(arm)
        generate(prompts)
        synchronize()
    measurements = []
    for i in range(pairs):
        order = ("split", "fusion") if i % 2 == 0 else ("fusion", "split")
        outputs, seconds = {}, {}
        for arm in order:
            select(arm)
            synchronize()
            start = perf_counter()
            reply = generate(prompts)
            synchronize()
            seconds[arm] = perf_counter() - start
            outputs[arm] = [tuple(ids) for ids in reply]
        if len(outputs["split"]) != len(prompts) or outputs["split"] != outputs["fusion"]:
            raise ValueError(f"Pair {i + 1} differs at the generated-token endpoint")
        saved = 100 * (seconds["split"] - seconds["fusion"]) / seconds["split"]
        measurements.append({"pair": i + 1, "order": list(order), "seconds": seconds,
                             "requests": len(prompts), "saved_percent": saved})
    return {"pairs": measurements,
            "median_paired_saved_percent": median(r["saved_percent"] for r in measurements)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("adapter", help="importable module exposing generate, select and synchronize")
    parser.add_argument("requests", type=Path, help="your local JSON request array")
    parser.add_argument("--pairs", type=int, default=6)
    args = parser.parse_args()
    adapter = importlib.import_module(args.adapter)
    report = measure_pairwise(adapter.generate, adapter.select, adapter.synchronize,
                              json.loads(args.requests.read_bytes()), args.pairs)
    print(json.dumps(report, indent=2))
