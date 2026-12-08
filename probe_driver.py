"""Launch the two-instruction SM120a PTX probe on user-supplied lane fragments."""
import argparse
import json
from pathlib import Path
import struct

RECORD_BYTES = 2056
FORM = struct.Struct("<IIIIH")
FIELDS = ("mma1_f32", "mma2_f32", "coefficient_f32", "scaled_f32", "output_f16")


def run_probe(module_path, fragments):
    import cupy as cp
    import numpy as np
    if not fragments or len(fragments) % RECORD_BYTES:
        raise ValueError("Input length must be a positive multiple of 2056 bytes")
    module = cp.RawModule(path=str(module_path.resolve()))
    kernel = module.get_function("nvfp4_scale_chain")
    for offset in range(0, len(fragments), RECORD_BYTES):
        raw = np.frombuffer(fragments, dtype=np.uint8, count=RECORD_BYTES, offset=offset)
        device_input = cp.asarray(raw)
        device_output = cp.zeros(FORM.size, dtype=cp.uint8)
        kernel((1,), (32,), (device_input, device_output))
        values = FORM.unpack(device_output.get().tobytes())
        yield {name: hex(word) for name, word in zip(FIELDS, values)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("module", type=Path, help="a cubin assembled from nvfp4_scale_chain.ptx")
    parser.add_argument("input", type=Path, help="binary records in the PTX operand layout")
    args = parser.parse_args()
    for row in run_probe(args.module, args.input.read_bytes()):
        print(json.dumps(row))
