// One default GEMM configuration per GPU architecture.  THE source of truth:
// nothing else in the tree spells one of these tiles.
//
// Two readers, one file:
//
//   C++     include/oasr/gemm/default_config.h turns each line into a
//           specialization of oasr::gemm::DefaultGemmConfig<SM> (and
//           include/oasr/conv/default_config.h, DefaultConv2dConfig<SM>).  The
//           dispatching headers -- gemm.cuh, group_gemm.cuh,
//           gemm_log_softmax.cuh, conv2d.cuh -- name those and no tile.
//   Python  oasr/jit/default_configs.py parses the same lines;
//           oasr.jit.gemm.GEMM_DEFAULT and oasr.jit.conv.CONV2D_DEFAULT are
//           built from them.
//
// So the kernel a shape without a tuning entry runs, the kernel a portable
// module runs for every shape, and the fused CTC head's GEMM are one kernel.
//
// A line is one macro call, on one line, with integer literals only:
//
//   OASR_GEMM_DEFAULT_MMA(sm, block_m, block_n, block_k, warp_m, warp_n, warp_k, stages)
//       a CUTLASS 2.x mma.sync kernel: CutlassGemmConfig<...>.  Every such
//       default must stay in the batch-invariant class
//       (oasr.jit.gemm.is_batch_invariant): one 64-wide K tile, not sliced.
//   OASR_GEMM_DEFAULT_WGMMA(sm, tile_m, tile_n, tile_k, cluster_m, cluster_n, sms, stages, pingpong)
//       a CUTLASS 3.x kernel (wgmma on sm_90, tcgen05 on sm_100):
//       CutlassGemmConfigSm90<...>.  sms is the tcgen05 atom's SM count.
//
// How each was chosen.  scripts/gemm_default_config.py ranks every candidate
// of an architecture's tuning space by its geometric-mean slowdown against the
// best kernel of each cell of the ASR shape census (a cell a candidate was not
// measured in counts as that cell's slowest); candidates within 2 % of the best
// are told apart by their total time over the cells all of them were measured
// in.  The measurements are the tuner's, taken on that architecture:
//
//   sm_80   NVIDIA A100         recorded tuner runs
//   sm_89   NVIDIA L40S         recorded tuner runs
//   sm_90   NVIDIA H100         recorded tuner runs
//   sm_100  NVIDIA B200         recorded tuner runs
//   sm_120  NVIDIA RTX 5090     recorded tuner runs to pick the finalists, then
//                               every finalist measured on every cell
//   sm_75, sm_86                not measured: sm_80's tile (two pipeline stages
//                               on Turing, the only depth its DefaultGemm has)
//
// Re-run the script before changing a line; a test fails on a default the
// architecture's generator does not emit (tests/kernels/test_default_configs.py).

OASR_GEMM_DEFAULT_MMA(75, 64, 128, 64, 32, 64, 64, 2)
OASR_GEMM_DEFAULT_MMA(80, 64, 128, 64, 32, 64, 64, 3)
OASR_GEMM_DEFAULT_MMA(86, 64, 128, 64, 32, 64, 64, 3)
OASR_GEMM_DEFAULT_MMA(89, 64, 64, 64, 32, 32, 64, 3)
OASR_GEMM_DEFAULT_WGMMA(90, 128, 64, 64, 1, 1, 1, 3, 0)
OASR_GEMM_DEFAULT_WGMMA(100, 128, 128, 128, 2, 1, 2, 3, 0)
OASR_GEMM_DEFAULT_MMA(120, 64, 64, 64, 32, 32, 64, 3)

// Conv2D's implicit GEMM.  Not re-measured here: these are the tiles the
// generated (pinned) Conv2D variants already ran as their default, which the
// dispatching header now runs too.  One exception: sm_75 was written with
// three pipeline stages, a variant its generator does not emit at this tile
// (it emits the two-stage one), so an untuned Conv2D on Turing asked its
// module for a function that was not in it.
//
//   OASR_CONV2D_DEFAULT_MMA(sm, block_m, block_n, block_k, warp_m, warp_n, warp_k, stages)
//   OASR_CONV2D_DEFAULT_WGMMA(sm, tile_m, tile_n, tile_k, cluster_m, cluster_n, stages)

OASR_CONV2D_DEFAULT_MMA(75, 128, 128, 64, 64, 64, 64, 2)
OASR_CONV2D_DEFAULT_MMA(80, 128, 128, 64, 64, 64, 64, 3)
OASR_CONV2D_DEFAULT_MMA(86, 128, 128, 64, 64, 64, 64, 3)
OASR_CONV2D_DEFAULT_MMA(89, 128, 128, 64, 64, 64, 64, 3)
OASR_CONV2D_DEFAULT_WGMMA(90, 128, 128, 128, 1, 1, 3)
OASR_CONV2D_DEFAULT_WGMMA(100, 128, 128, 64, 1, 1, 3)
OASR_CONV2D_DEFAULT_MMA(120, 128, 128, 64, 64, 64, 64, 3)
