"""Derive the dual coefficient epilogue from the pinned author release."""
from hashlib import sha256
from pathlib import Path
import sys


UPSTREAM_SHA256 = "1849180daa645f8ac41b991cef96726d3760ae4c77752ce3aee086d4e2036fb6"


def exactly_once(source, original, replacement):
    if source.count(original) != 1:
        raise ValueError(f"Upstream epilogue anchor changed: {original!r}")
    return source.replace(original, replacement)


def main(upstream, target):
    data = upstream.read_bytes()
    if sha256(data).hexdigest() != UPSTREAM_SHA256:
        raise ValueError(f"Unexpected author epilogue: {upstream}")
    source = data.decode("utf-8")
    source = source.replace('"../quant.cuh"', '"quant.cuh"')
    source = source.replace('"../group_mm.cuh"', '"group_mm.cuh"')
    source = source.replace("SwigluFp4Epilogue", "DualSwigluFp4Epilogue")
    source = source.replace("SwigluFp4Args", "DualSwigluFp4Args")
    source = source.replace("run_group_mm_swiglu_variant", "run_group_mm_dual_swiglu_variant")
    source = exactly_once(
        source,
        "template <class Base>\nclass DualSwigluFp4Epilogue",
        "struct DualSwigluFp4Args : SwigluFp4Args {\n"
        "  cutlass::bfloat16_t* bf16_trace = nullptr;\n"
        "};\n\n"
        "template <class Base, bool Capture = false>\nclass DualSwigluFp4Epilogue",
    )
    source = exactly_once(
        source, "    float const alpha = fused_.alphas[e];",
        "    float const alpha_gate = fused_.alphas[2 * e];\n"
        "    float const alpha_up = fused_.alphas[2 * e + 1];",
    )
    source = exactly_once(
        source,
        """            if (c < valid)
              xbuf[xidx(r / 32, c, r % 32)] =
                  cutlass::bfloat16_t(alpha * float(accumulators(v, mi, ni)));""",
        """            if (c < valid) {
              // Every CTA starts on a 64-row boundary. Row bit 5 selects gate or up.
              float const alpha = r & 32 ? alpha_up : alpha_gate;
              cutlass::bfloat16_t const rounded(__fmul_rn(alpha, float(accumulators(v, mi, ni))));
              xbuf[xidx(r / 32, c, r % 32)] = rounded;
              if constexpr (Capture) {
                if (r < blocks * 64) {
                  int const m = int(get<0>(problem_shape_mnkl));
                  int const row = int(m_coord) * kTileM + r;
                  int64_t const token = int64_t(e) * fused_.sfb_rows + n_sub0 + c;
                  fused_.bf16_trace[token * m + row] = rounded;
                }
              }
            }""",
    )
    source = exactly_once(
        source,
        """template <int TileM_, int TileN_>
using SwigluGemmVariant = PairedGemmVariant<TileM_, TileN_, ProblemShape, DualSwigluFp4Epilogue>;""",
        """template <class Base>
using DualSwigluFast = DualSwigluFp4Epilogue<Base, false>;
template <class Base>
using DualSwigluTrace = DualSwigluFp4Epilogue<Base, true>;

template <int TileM_, int TileN_, bool Capture>
using DualSwigluGemmVariant = cute::conditional_t<Capture,
    PairedGemmVariant<TileM_, TileN_, ProblemShape, DualSwigluTrace>,
    PairedGemmVariant<TileM_, TileN_, ProblemShape, DualSwigluFast>>;""",
    )
    source = source.replace("bf16(alpha[e] * acc)", "bf16(alpha[e, branch] * acc)")
    target.write_bytes(source.encode("utf-8"))


if __name__ == "__main__":
    main(*(Path(name) for name in sys.argv[1:]))
