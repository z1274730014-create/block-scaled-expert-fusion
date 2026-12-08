// Applies the original pair of FP32 projection multipliers in the native sparse SM120 epilogue.
// The sparse MMA, accumulator, remaining epilogue operations, TMA stores and grouped scheduler
// use the same implementations as the released MoESQ group_mm.
#include <array>
#include <mutex>
#include <torch/library.h>
#include "group_mm.cuh"

namespace sparse_w13 {
using namespace paired_nvfp4;
namespace fusion = cutlass::epilogue::fusion;
using Scalar = fusion::Sm90ScalarBroadcast<float, cute::Stride<cute::_0, cute::_0, int64_t>>;

struct BranchScale : Scalar {
  using Scalar::Scalar;

  template <bool Ref, class... Args>
  CUTLASS_DEVICE auto get_consumer_store_callbacks(fusion::ConsumerStoreArgs<Args...> const& args) {
    const int expert = int(cute::get<3>(args.tile_coord_mnkl));
    const int first_row = int(cute::get<0>(args.tile_coord_mnkl)) * int(cute::size<0>(args.tile_shape_mnk));
    const int branch = first_row >= int(cute::get<0>(args.problem_shape_mnkl)) / 2;
    // Every column of this output-feature tile belongs to one branch (checked at launch).
    return Scalar::ConsumerStoreCallbacks(this->params_ptr->scalar_ptrs[0][2 * expert + branch]);
  }
};

constexpr auto rn = cutlass::FloatRoundStyle::round_to_nearest;
using Multiply = fusion::Sm90EVT<fusion::Sm90Compute<cutlass::multiplies, float, float, rn>,
                                BranchScale, fusion::Sm90AccFetch>;
using SparseW13Tree = fusion::Sm90EVT<
    fusion::Sm90Compute<cutlass::homogeneous_multiply_add, ElementD, float, rn>,
    Scalar, fusion::Sm90SrcFetch<ElementC>, Multiply>;
using SparseW13TreeArguments = typename SparseW13Tree::Arguments;

struct SparseW13Callbacks : SparseW13Tree {
  using SparseW13Tree::SparseW13Tree;
  static constexpr int SFVecSize = fusion::FusionOperation::SFVecSize;
  // Keep the interface expected by the original launcher. Its alpha_ptr points to E pairs.
  struct Arguments {
    float alpha = 1, beta = 0;
    float const* alpha_ptr = nullptr;
    float const* beta_ptr = nullptr;
    using Stride = cute::Stride<cute::_0, cute::_0, int64_t>;
    Stride dAlpha = {cute::_0{}, cute::_0{}, 0};
    Stride dBeta  = {cute::_0{}, cute::_0{}, 0};
    operator ::sparse_w13::SparseW13TreeArguments() const {
      return {{{beta}, {beta_ptr}, {dBeta}}, {}, {{{alpha}, {alpha_ptr}, {dAlpha}}, {}, {}}, {}};
    }
  };
};

template <int TileM, int TileN>
struct SparseDualVariant : PairedGemmVariant<TileM, TileN, ProblemShape> {
  using Stock = PairedGemmVariant<TileM, TileN, ProblemShape>;
  using Shape = typename Stock::MmaTileShape;
  using CollectiveEpilogue = typename cutlass::epilogue::collective::CollectiveBuilder<
      ArchTag, OperatorClass, Shape, ClusterShape, cutlass::epilogue::collective::EpilogueTileAuto,
      ElementAccumulator, ElementAccumulator, ElementC, LayoutTagC, AlignmentC, ElementD, LayoutTagD,
      AlignmentD, EpilogueSchedule, SparseW13Callbacks>::CollectiveOp;
  static_assert(sizeof(typename CollectiveEpilogue::SharedStorage) == sizeof(typename Stock::CollectiveEpilogue::SharedStorage));
  using GemmKernel = cutlass::gemm::kernel::GemmUniversal<ProblemShape, typename Stock::CollectiveMainloop, CollectiveEpilogue, void>;
  using Gemm = cutlass::gemm::device::GemmUniversalAdapter<GemmKernel>;
};

void group_mm(torch::Tensor& out, torch::Tensor ac, torch::Tensor emeta, torch::Tensor sfa,
              torch::Tensor act, torch::Tensor sfb, torch::Tensor alpha, torch::Tensor counts,
              int64_t features, int64_t k, int64_t config) {
  TORCH_CHECK(out.is_cuda() && out.dim()==3 && ac.dim()==3 && emeta.dim()==3 && act.dim()==3,
              "expected CUDA grouped weights, activations and output");
  for (const auto* a : {&out,&ac,&emeta,&sfa,&act,&sfb,&alpha,&counts}) {
    TORCH_CHECK(a->device() == out.device() && a->is_contiguous(), "all operands must be contiguous on the same device");
  }
  const int e = ac.size(0), cap = act.size(1);
  TORCH_CHECK((config == 2 || config == 0 || config == 3) && e>0 && cap>0 && features>0 && k>0 &&
              k%32==0, "unsupported SM120 grouped shape or tactic");
  const int tile_m = config == 3 ? 256 : 128;
  TORCH_CHECK(features % (2*tile_m) == 0, "each branch must contain a whole number of output-feature tiles");
  TORCH_CHECK(out.size(0)==e && out.size(1)==cap && out.size(2)==features && out.scalar_type()==torch::kBFloat16 &&
              act.size(0)==e && act.size(2)==k/2 && emeta.size(0)==e, "invalid activation or BF16 output geometry");
  TORCH_CHECK(alpha.dim()==2 && alpha.size(0)==e && alpha.size(1)==2 && alpha.scalar_type()==torch::kFloat32,
              "alpha must have shape [experts,2] with FP32 gate and up multipliers");
  TORCH_CHECK(counts.dim()==1 && counts.size(0)==e && counts.scalar_type()==torch::kInt32, "counts must be int32 [experts]");
  TORCH_CHECK(ac.scalar_type()==torch::kUInt8 && emeta.scalar_type()==torch::kUInt8 && act.scalar_type()==torch::kUInt8 &&
              sfa.scalar_type()==torch::kUInt8 && sfb.scalar_type()==torch::kUInt8, "expected encoded uint8 operands and block scales");
  const auto pd = physical_dims(features,k,e);
  TORCH_CHECK(ac.size(1)==pd.MAlignedAC && ac.size(2)==pd.KAlignedAC/2 &&
              emeta.size(1)==pd.MAlignedE && emeta.size(2)==pd.KAlignedE &&
              sfa.numel()>=sfa_numel(features,cap,k,e) && sfb.numel()>=sfb_numel(features,cap,k,e),
              "compressed weight or scale layout differs from the declared shape");
  static std::array<std::once_flag, 64> queried;
  static std::array<cudaDeviceProp, 64> devices{};
  const int device_id = out.get_device();
  TORCH_CHECK(device_id >= 0 && device_id < int(devices.size()), "unavailable CUDA device");
  std::call_once(queried[device_id], [device_id] {
    TORCH_CHECK(cudaGetDeviceProperties(&devices[device_id], device_id)==cudaSuccess, "cannot query CUDA properties");
  });
  auto const& device = devices[device_id];
  TORCH_CHECK(device.major==12 && device.minor==0, "sparse_w13_dual was built for SM120");
  GroupMmParams p{out,ac,emeta,sfa,act,sfb,alpha,counts,
                  int(features),int(k),1,1,device.multiProcessorCount,1};
  switch (config) {
    case 2: return run_group_mm_variant<SparseDualVariant<128,64>>(p);
    case 0: return run_group_mm_variant<SparseDualVariant<128,128>>(p);
    default: return run_group_mm_variant<SparseDualVariant<256,128>>(p);
  }
}
} // namespace sparse_w13

TORCH_LIBRARY(sparse_w13_dual, m) {
  m.def("group_mm(Tensor(a!) out, Tensor a_comp, Tensor e_meta, Tensor sfa, Tensor b_act, "
        "Tensor sfb, Tensor alpha, Tensor counts, int features, int k, int config_id=2) -> ()");
}
TORCH_LIBRARY_IMPL(sparse_w13_dual, CUDA, m) {
  m.impl("group_mm", &sparse_w13::group_mm);
}
