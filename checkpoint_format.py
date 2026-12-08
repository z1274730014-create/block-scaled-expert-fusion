"""Verify the MoESQ on-disk format and measure the effect of the author's common-scale fold."""

from argparse import ArgumentParser
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import struct

import numpy as np

REV = "20273e7fd73f4c563a53bc824df742f4cee3b3b6"


class TensorBank:
    def __init__(self, root):
        self.root = Path(root)
        self.index = json.loads((self.root / "model.safetensors.index.json").read_bytes())["weight_map"]
        self.headers = {}

    def raw(self, key):
        name = self.index[key]
        if name not in self.headers:
            with (self.root / name).open("rb") as f:
                length = struct.unpack("<Q", f.read(8))[0]
                self.headers[name] = 8 + length, json.loads(f.read(length))
        header, fields = self.headers[name]
        meta = fields[key]
        lo, hi = meta["data_offsets"]
        with (self.root / name).open("rb") as f:
            f.seek(header + lo)
            data = f.read(hi - lo)
        assert len(data) == hi - lo
        return meta["dtype"], meta["shape"], data

    def scalar(self, key):
        dtype, _, data = self.raw(key)
        assert dtype == "F32" and len(data) == 4
        return struct.unpack("<f", data)[0]


def e4table():
    c = np.arange(127)
    return np.where((c // 8) > 0, (1 + (c % 8) / 8) * 2. ** ((c // 8) - 7), (c % 8) * 2. ** -9)


def folded_codes(table, ratio):
    x = (table.astype(np.float32) * np.float32(ratio)).astype(np.float64)
    hi = np.searchsorted(table, x).clip(0, 126)
    lo = (hi - 1).clip(0, 126)
    left, right = x - table[lo], table[hi] - x
    return np.where((left < right) | ((left == right) & (lo % 2 == 0)), lo, hi)


def qualification(bank, n_layers):
    table = e4table()
    by_layer = []
    for layer in range(n_layers):
        counts = Counter()
        max_relative = 0.0
        exact_examples = []
        for e in range(128):
            stem = f"model.layers.{layer}.mlp.experts.{e}."
            gs = np.asarray([bank.scalar(stem + p + "_proj.weight_global_scale") for p in ("gate", "up")], dtype=np.float32)
            shared = gs.min()
            counts["experts"] += 1
            counts["different_branch_global_scales"] += int(gs[0] != gs[1])
            for branch, g in zip(("gate", "up"), gs, strict=True):
                p = stem + branch + "_proj."
                dt, shape, raw = bank.raw(p + "weight_scale")
                assert dt == "F8_E4M3" and shape == [768, 64]
                sf = np.frombuffer(raw, np.uint8)
                _, _, coded = bank.raw(p + "weight_sparse_packed")
                values = np.frombuffer(coded, np.uint8).reshape(len(sf), 8)
                active = np.any(values & 0x77, axis=1)
                if np.any(sf > 126):
                    raise ValueError("The per-block scales were expected to be positive finite E4M3")
                hist = np.bincount(sf[active], minlength=127)
                c = folded_codes(table, np.float32(shared / g))
                # E4 table and both float32 global scales are exactly representable in float64.
                # Cross-products fit its significand, so this checks exact rational equality.
                equal = table[c] * np.float64(g) == table * np.float64(shared)
                nonzero = table > 0
                err = np.zeros_like(table)
                err[nonzero] = np.abs(table[c[nonzero]] * np.float64(g) / (table[nonzero] * np.float64(shared)) - 1)
                present = hist > 0
                counts["blocks"] += len(sf)
                counts["blocks_with_nonzero_weight_code"] += int(hist.sum())
                counts["active_blocks_with_changed_decoded_weight"] += int(hist[~equal].sum())
                max_relative = max(max_relative, float(np.max(err[present], initial=0.)))
                if not exact_examples and np.any(present & ~equal):
                    block = int(np.flatnonzero(active & ~equal[sf])[0])
                    exact_examples.append(dict(expert=e, branch=branch, row=block // 64, group=block % 64,
                        original_code=int(sf[block]), folded_code=int(c[sf[block]]),
                        original_g=float(g), shared=float(shared), relative_error=float(err[sf[block]])))
        by_layer.append(dict(layer=layer, counts=dict(counts), max_relative=max_relative, first=exact_examples))
        print("format", layer, counts["active_blocks_with_changed_decoded_weight"], flush=True)
    return by_layer


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--layers", type=int, default=48)
    a = parser.parse_args()
    bank = TensorBank(a.checkpoint)
    by_layer = qualification(bank, a.layers)
    total = Counter()
    for row in by_layer:
        total.update(row["counts"])
    a.output.write_text(json.dumps(dict(revision=REV, source_sha256=sha256(Path(__file__).read_bytes()).hexdigest(),
                           counts=dict(total), by_layer=by_layer), indent=2) + "\n", encoding="utf-8")
