#include <array>
#include <limits>
#include <mutex>
#include <torch/library.h>

#include "dual_swiglu_epilogue.cuh"

namespace sparse_gate_quant {
using namespace paired_nvfp4;

int sm_count(int device) {
  static std::array<std::once_flag, 64> queried;
  static std::array<cudaDeviceProp, 64> properties{};
  TORCH_CHECK(device >= 0 && device < int(properties.size()), "unavailable CUDA device");
  std::call_once(queried[device], [device] {
    TORCH_CHECK(cudaGetDeviceProperties(&properties[device], device) == cudaSuccess,
                "cannot query CUDA properties");
  });
  auto const& property = properties[device];
  TORCH_CHECK(property.major == 12 && property.minor == 0, "expected an SM120 device");
  return property.multiProcessorCount;
}

std::tuple<torch::Tensor, torch::Tensor> run(
    torch::Tensor ac, torch::Tensor emeta, torch::Tensor sfa,
    torch::Tensor act, torch::Tensor sfb, torch::Tensor alpha,
    torch::Tensor counts, torch::Tensor gscale, int64_t features, int64_t k,
    int64_t config, std::string activation, double beta, double linear_beta,
    c10::optional<torch::Tensor> trace) {
  TORCH_CHECK(act.is_cuda() && act.dim() == 3 && ac.dim() == 3 && emeta.dim() == 3,
              "expected CUDA grouped weight and activation operands");
  for (const auto* tensor : {&ac, &emeta, &sfa, &act, &sfb, &alpha, &counts, &gscale}) {
    TORCH_CHECK(tensor->device() == act.device() && tensor->is_contiguous(),
                "all operands must be contiguous on the same CUDA device");
  }
  for (const auto* tensor : {&ac, &emeta, &sfa, &act, &sfb}) {
    TORCH_CHECK(tensor->scalar_type() == torch::kUInt8, "expected uint8 encoded operands");
  }
  int const e = int(ac.size(0)), cap = int(act.size(1));
  TORCH_CHECK(e > 0 && cap > 0 && features > 0 && k > 0 && features <= INT_MAX && k <= INT_MAX &&
                features % 128 == 0 && k % 32 == 0 && (config == 0 || config == 1),
              "unsupported SM120 fused SwiGLU geometry or tactic");
  int const m = int(features), n = m / 2;
  TORCH_CHECK(act.size(0) == e && act.size(2) == k / 2 && emeta.size(0) == e,
              "invalid grouped activation or metadata geometry");
  TORCH_CHECK(alpha.scalar_type() == torch::kFloat32 && alpha.dim() == 2 &&
                  alpha.size(0) == e && alpha.size(1) == 2,
              "expected original FP32 coefficients [experts,2] in gate/up order");
  TORCH_CHECK(counts.scalar_type() == torch::kInt32 && counts.dim() == 1 && counts.size(0) == e,
              "expected int32 token counts [experts]");
  TORCH_CHECK(gscale.scalar_type() == torch::kFloat32 &&
                  (gscale.numel() == 1 || gscale.numel() == e),
              "expected a scalar or per-expert FP32 downstream activation scale");
  auto const pd = physical_dims(m, int(k), e);
  TORCH_CHECK(ac.size(1) == pd.MAlignedAC && ac.size(2) == pd.KAlignedAC / 2 &&
                  emeta.size(1) == pd.MAlignedE && emeta.size(2) == pd.KAlignedE &&
                  sfa.numel() >= sfa_numel(m, cap, int(k), e) &&
                  sfb.numel() >= sfb_numel(m, cap, int(k), e),
              "compressed tensors disagree with the stated geometry");
  TORCH_CHECK(activation == "silu" || (activation == "situ" && beta > 0),
              "expected the author's SiLU or SiTU gated activation");

  auto out = torch::empty({e, cap, n / 2}, act.options());
  auto scales = torch::empty({sfb_numel(kPlaceholderExtent, cap, n, e)}, act.options());
  DualSwigluFp4Args fused;
  fused.b_act = reinterpret_cast<ElementB*>(out.data_ptr<uint8_t>());
  fused.sfb = reinterpret_cast<ElementSF*>(scales.data_ptr<uint8_t>());
  fused.layout_SFB =
      Sm1xxBlkScaledConfig::tile_atom_to_shape_SFB(make_sparse_shape(kPlaceholderExtent, cap, n, e));
  fused.stride_B = cutlass::make_cute_packed_stride(StrideB{}, {cap, n, e});
  fused.alphas = alpha.data_ptr<float>();
  fused.gscale = gscale.data_ptr<float>();
  fused.gscale_per_expert = int(gscale.numel()) == e;
  fused.expert_num_tokens = counts.data_ptr<int32_t>();
  fused.sfb_rows = cap;
  fused.sfb_kblocks = n / SFVecSize;
  fused.experts = e;
  fused.act = {activation == "silu" ? GatedAct::kSilu : GatedAct::kSitu, float(beta), float(linear_beta)};

  GroupMmParams p{out, ac, emeta, sfa, act, sfb, alpha, counts,
                  m, int(k), 1, 1, sm_count(act.get_device()), 1};
  if (trace.has_value()) {
    auto const& t = *trace;
    TORCH_CHECK(t.device() == act.device() && t.is_contiguous() && t.scalar_type() == torch::kBFloat16 &&
                    t.sizes() == c10::IntArrayRef({e, cap, m}),
                "expected a contiguous BF16 trace buffer [experts,capacity,features]");
    fused.bf16_trace = reinterpret_cast<cutlass::bfloat16_t*>(t.data_ptr());
    if (config == 0) run_group_mm_dual_swiglu_variant<DualSwigluGemmVariant<128, 64, true>>(p, fused);
    else run_group_mm_dual_swiglu_variant<DualSwigluGemmVariant<256, 128, true>>(p, fused);
  } else {
    if (config == 0) run_group_mm_dual_swiglu_variant<DualSwigluGemmVariant<128, 64, false>>(p, fused);
    else run_group_mm_dual_swiglu_variant<DualSwigluGemmVariant<256, 128, false>>(p, fused);
  }
  return {out, scales};
}

torch::Tensor active_scale_offsets(int64_t cap, int64_t width, std::vector<int64_t> counts) {
  TORCH_CHECK(cap > 0 && cap <= INT_MAX && width > 0 && width <= INT_MAX && width % 32 == 0 &&
                  !counts.empty(),
              "invalid scale layout");
  int64_t rows = 0;
  for (auto count : counts) {
    TORCH_CHECK(0 <= count && count <= cap, "token count outside capacity");
    rows += count;
  }
  int const e = int(counts.size()), n = int(width);
  auto const layout = Sm1xxBlkScaledConfig::tile_atom_to_shape_SFB(
      make_sparse_shape(kPlaceholderExtent, int(cap), n, e));
  auto indices = torch::empty({rows, n / SFVecSize}, torch::TensorOptions().dtype(torch::kInt64));
  auto* dst = indices.data_ptr<int64_t>();
  for (int expert = 0; expert < e; ++expert)
    for (int token = 0; token < counts[expert]; ++token)
      for (int feature = 0; feature < n; feature += SFVecSize)
        *dst++ = int64_t(layout(token, feature, expert));
  return indices;
}
}  // namespace sparse_gate_quant

TORCH_LIBRARY(sparse_gate_quant, m) {
  m.def("run(Tensor a_comp, Tensor e_meta, Tensor sfa, Tensor b_act, Tensor sfb, Tensor alpha, "
        "Tensor counts, Tensor gscale, int features, int k, int config=0, str activation=\"silu\", "
        "float beta=1.0, float linear_beta=-1.0, Tensor(a!)? trace=None) -> (Tensor, Tensor)");
  m.def("active_scale_offsets(int cap, int width, int[] counts) -> Tensor",
        &sparse_gate_quant::active_scale_offsets);
}

TORCH_LIBRARY_IMPL(sparse_gate_quant, CUDA, m) {
  m.impl("run", &sparse_gate_quant::run);
}
