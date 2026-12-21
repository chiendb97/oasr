// Copyright 2024 OASR Authors
// SPDX-License-Identifier: Apache-2.0
//
// The Hopper FMHA mainloop: TMA loads by one producer warp into a K ring and
// a V ring, `wgmma` for both gemms on one or two consumer warpgroups, and
// OASR's bias, mask and online softmax between them.
//
// Structurally modelled on FlashAttention-3's `hopper/mainloop_fwd_sm90_
// tma_gmma_ws.hpp` -- warp specialisation, the intra-warpgroup overlap of tile
// n's QK gemm with tile n+1's PV gemm, the ping-pong between two consumer
// warpgroups, the V tile loaded one step behind K -- and departing from it in
// exactly the places the Ampere-class collective does, for the same reasons:
//
//  * **Numerics.**  The online softmax is OASR's (`fmha_softmax.h`, its eight
//    numbered points), not FA3's, so this lane is bit-comparable in structure
//    with the CuTeDSL and `mma.sync` ones: subtract-first `exp2`, a carried max
//    that may be `-inf`, an explicit empty-previous select, a fully masked row
//    that comes back exactly zero, `Check_inf` on every tile.
//  * **Top-left causal** and the per-stream key window `[seqstart_k,
//    seqlen_k)` (`fmha_block.h`, `fmha_mask.h`), split four ways exactly as in
//    `fmha_mainloop_sm80.h`: the first tile, the causal/local right edge, an
//    unmasked interior, and the left edge where a window or `seqstart_k`
//    applies.
//  * **An additive bias**, which FA3 does not have: read straight from global
//    memory into the score accumulator's register layout, issued *before* the
//    QK gemm is waited on so its latency hides behind the tensor cores
//    (`load_bias_regs` below).
//  * **Paged KV through TMA at any page size that is a multiple of 16.**  FA3
//    takes TMA only when a page holds a whole K tile and otherwise falls back
//    to `cp.async` from a full producer warpgroup.  OASR's pools use 16-row
//    pages, so here a K/V tile is `kBlockN / 16` TMA boxes of 16 rows, one per
//    lane of the producer warp, each addressing its own page.  The producer
//    stays a single warp at 24-56 registers either way.
//
// ---------------------------------------------------------------------------
// V rows past the length
// ---------------------------------------------------------------------------
//
// The Ampere-class collective zero-fills K and V rows past `seqlen_k` in the
// copy itself.  TMA zero-fills only past the *tensor's* extent, so rows in
// `[seqlen_k, T_k)` of a dense buffer, and every row past the length of a
// paged one, arrive holding whatever the buffer held.  For K that is harmless
// -- those scores are *assigned* `-inf` -- but for V it is not: `P` is zero
// there and `0 * NaN` is NaN.  So the consumers zero those rows of the one V
// stage that has them (`clear_v_tail`), with a proxy fence before the PV gemm
// reads them.  It is one tile per Q tile and only when a length bounds it.

#pragma once

#include <cute/tensor.hpp>
#include <cutlass/arch/barrier.h>
#include <cutlass/arch/reg_reconfig.h>
#include <cutlass/cutlass.h>
#include <cutlass/gemm/collective/builders/sm90_common.inl>

#include "cutlass_fmha_configs.h"
#include "fmha_block.h"
#include "fmha_mask.h"
#include "fmha_params.h"
#include "fmha_pipeline_sm90.h"
#include "fmha_seqlen.h"
#include "fmha_softmax.h"
#include "fmha_utils.h"

namespace oasr {
namespace attention {

using namespace cute;

/*! \brief Issue one warpgroup-wide `wgmma` batch over the k-mode of `tCrA`.
 *
 * \tparam zero_init the first k-block overwrites the accumulator
 * \tparam wg_wait   `wgmma.wait_group` depth after the commit; -1 to not wait
 *
 * The fences keep the register operands (RS: `A`; always: `C`) from being
 * moved across the asynchronous region by the compiler.
 */
template <bool zero_init, int wg_wait, class TiledMma, class TensorA, class TensorB,
          class TensorC>
CUTLASS_DEVICE void fmha_wgmma(TiledMma& tiled_mma, TensorA const& tCrA, TensorB const& tCrB,
                               TensorC& tCrC) {
    constexpr bool Is_RS =
        !cute::is_base_of<cute::GMMA::DescriptorIterator, typename TiledMma::FrgTypeA>::value;
    if constexpr (Is_RS) {
        warpgroup_fence_operand(const_cast<TensorA&>(tCrA));
    }
    warpgroup_fence_operand(tCrC);
    warpgroup_arrive();
    if constexpr (zero_init) {
        tiled_mma.accumulate_ = GMMA::ScaleOut::Zero;
    }
    CUTLASS_PRAGMA_UNROLL
    for (int k_block = 0; k_block < size<2>(tCrA); ++k_block) {
        cute::gemm(tiled_mma, tCrA(_, _, k_block), tCrB(_, _, k_block), tCrC);
        tiled_mma.accumulate_ = GMMA::ScaleOut::One;
    }
    warpgroup_commit_batch();
    if constexpr (wg_wait >= 0) {
        warpgroup_wait<wg_wait>();
    }
    warpgroup_fence_operand(tCrC);
    if constexpr (Is_RS) {
        warpgroup_fence_operand(const_cast<TensorA&>(tCrA));
    }
}

/*! \brief The wgmma C fragment, as the A operand of the next (RS) wgmma.
 *
 * `((2, 2, N / 8), MMA_M, MMA_N)` -> `((2, 2, 2), MMA_M, (N / 16, MMA_N))`: for a
 * 16-bit A the k16 operand spans two C column groups.  A pure re-view, no data
 * movement -- the register order already matches.
 */
template <class Layout>
CUTLASS_DEVICE auto fmha_acc_as_aregs_sm90(Layout acc_layout) {
    static_assert(decltype(rank<0>(acc_layout))::value == 3);
    auto l = logical_divide(get<0, 2>(acc_layout), Tile<_2>{});
    return make_layout(make_layout(get<0, 0>(acc_layout), get<0, 1>(acc_layout), get<0, 0>(l)),
                       get<1>(acc_layout), coalesce(make_layout(get<0, 1>(l), get<2>(acc_layout))));
}

/*! \brief Round-to-nearest convert one register fragment into another.
 *
 * `cute_sm80::convert_type` returns a new tensor; the mainloop converts `P`
 * into the *same* registers every tile, which is what lets them stay put
 * across the loop.  Both fragments are compact and share an element order (the
 * destination is `make_tensor_like` of a re-view of the source), so the packed
 * array conversion -- `cvt.rn.bf16x2.f32`, two elements per instruction --
 * maps element `i` to element `i`.
 */
template <class EngineS, class LayoutS, class EngineD, class LayoutD>
CUTLASS_DEVICE void fmha_convert_into(Tensor<EngineS, LayoutS> const& src,
                                      Tensor<EngineD, LayoutD>& dst) {
    using From = typename EngineS::value_type;
    using To = typename EngineD::value_type;
    constexpr int numel = decltype(size(src))::value;
    static_assert(numel == decltype(size(dst))::value);
    cutlass::NumericArrayConverter<To, From, numel> convert_op;
    *reinterpret_cast<cutlass::Array<To, numel>*>(dst.data()) =
        convert_op(*reinterpret_cast<cutlass::Array<From, numel> const*>(src.data()));
}

template <int kBlockM_, int kBlockN_, int kHeadDim_, int kStages_, class Element_,
          bool Is_causal_, bool Is_local_, bool Has_bias_, bool PagedKV_, bool Split_>
struct CollectiveFmhaMainloopSm90 {
    using Element = Element_;
    using ElementAccum = float;

    static constexpr int kBlockM = kBlockM_;
    static constexpr int kBlockN = kBlockN_;
    static constexpr int kHeadDim = kHeadDim_;
    static constexpr int kStages = kStages_;
    static constexpr bool Is_causal = Is_causal_;
    static constexpr bool Is_local = Is_local_;
    static constexpr bool Has_bias = Has_bias_;
    static constexpr bool PagedKV = PagedKV_;
    static constexpr bool Split = Split_;
    static_assert(!(Is_causal && Is_local), "causal and local are exclusive");
    static_assert(kBlockM % 64 == 0 && kBlockM <= 192, "one to three consumer warpgroups");
    static_assert(kHeadDim % 64 == 0, "the 128-byte swizzle atom spans 64 16-bit columns");

    static constexpr int NumMmaWarpGroups = kBlockM / 64;
    static constexpr int NumMmaThreads = NumMmaWarpGroups * cutlass::NumThreadsPerWarpGroup;
    //! Round-robin the consumer warpgroups' gemm issue: while one runs its
    //! softmax another has the tensor cores.  Meaningless with one.
    static constexpr bool UseSchedulerBarrier = NumMmaWarpGroups >= 2;

    //! Rows per TMA box of a paged load: one box never crosses a page.
    static constexpr int kPageBoxRows = 16;
    static constexpr int kPageBoxesPerTile = kBlockN / kPageBoxRows;
    static_assert(!PagedKV || kPageBoxesPerTile <= 32, "one producer lane per box");

    using TileShape_MNK = Shape<Int<kBlockM>, Int<kBlockN>, Int<kHeadDim>>;
    using TileShape_MNK_PV = Shape<Int<kBlockM>, Int<kHeadDim>, Int<kBlockN>>;

    using SeqlenInfo_t = SeqlenInfoQK;
    using BlockMN_t = BlockMN<kBlockM, kBlockN, Is_causal, Is_local>;

    // --- MMAs --------------------------------------------------------------
    using AtomLayoutMNK = Layout<Shape<Int<NumMmaWarpGroups>, _1, _1>>;
    using TiledMmaQK = decltype(cute::make_tiled_mma(
        cute::GMMA::ss_op_selector<Element, Element, ElementAccum, TileShape_MNK>(),
        AtomLayoutMNK{}));
    //! P from registers (RS), V MN-major: V's rows are contiguous in the head
    //! dim, which is the PV gemm's N, so no transpose is ever materialised.
    using TiledMmaPV = decltype(cute::make_tiled_mma(
        cute::GMMA::rs_op_selector<Element, Element, ElementAccum, TileShape_MNK_PV,
                                   GMMA::Major::K, GMMA::Major::MN>(),
        AtomLayoutMNK{}));
    static_assert(int(size(TiledMmaQK{})) == NumMmaThreads);
    static_assert(int(size(TiledMmaPV{})) == NumMmaThreads);

    // --- shared memory -----------------------------------------------------
    using SmemLayoutAtomQ = decltype(cutlass::gemm::collective::detail::ss_smem_selector<
                                     GMMA::Major::K, Element, Int<kBlockM>, Int<kHeadDim>>());
    using SmemLayoutQ = decltype(tile_to_shape(SmemLayoutAtomQ{}, select<0, 2>(TileShape_MNK{})));
    using SmemLayoutAtomK = decltype(cutlass::gemm::collective::detail::ss_smem_selector<
                                     GMMA::Major::K, Element, Int<kBlockN>, Int<kHeadDim>>());
    using SmemLayoutK = decltype(tile_to_shape(
        SmemLayoutAtomK{}, make_shape(Int<kBlockN>{}, Int<kHeadDim>{}, Int<kStages>{})));
    //! V is stored row by row exactly like K -- same atom, same order -- so one
    //! TMA (and one paged box) shape serves both, and `SmemLayoutK` is also the
    //! row view `clear_v_tail` writes through.  `SmemLayoutVt` is the PV gemm's
    //! MN-major view of the same bytes: the MN-major SW128 atom is 64 head-dim
    //! columns by 8 rows, and `Step<_2, _1, _3>` orders the atoms rows-first,
    //! which is the order `tile_to_shape` gives `SmemLayoutK`.
    using SmemLayoutAtomVt = decltype(cutlass::gemm::collective::detail::ss_smem_selector<
                                      GMMA::Major::MN, Element, Int<kHeadDim>, Int<kBlockN>>());
    using SmemLayoutVt = decltype(tile_to_shape(
        SmemLayoutAtomVt{}, make_shape(Int<kHeadDim>{}, Int<kBlockN>{}, Int<kStages>{}),
        Step<_2, _1, _3>{}));
    //! One 16-row box of a K/V stage, as it sits inside the stage.
    using SmemLayoutKBox = decltype(composition(
        take<0, 2>(SmemLayoutK{}),
        Layout<Shape<Int<kPageBoxRows>, Int<kHeadDim>>, Stride<_1, Int<kBlockN>>>{}));

    //! The bias tile, one per K stage, as TMA lands it: K-major like a gemm
    //! operand, so `ldmatrix` reads it into the score accumulator's layout
    //! without bank conflicts (`load_bias_smem`).
    using SmemLayoutAtomBias = decltype(cutlass::gemm::collective::detail::ss_smem_selector<
                                        GMMA::Major::K, Element, Int<kBlockM>, Int<kBlockN>>());
    using SmemLayoutBias = decltype(tile_to_shape(
        SmemLayoutAtomBias{}, make_shape(Int<kBlockM>{}, Int<kBlockN>{}, Int<kStages>{})));
    static constexpr int kSmemBiasElems = Has_bias ? int(cute::cosize_v<SmemLayoutBias>) : 64;

    struct TensorStorage : cute::aligned_struct<1024> {
        cute::array_aligned<Element, cute::cosize_v<SmemLayoutQ>, 1024> smem_q;
        cute::array_aligned<Element, cute::cosize_v<SmemLayoutK>, 1024> smem_k;
        cute::array_aligned<Element, cute::cosize_v<SmemLayoutK>, 1024> smem_v;
        cute::array_aligned<Element, kSmemBiasElems, 1024> smem_bias;
    };

    // --- TMA ---------------------------------------------------------------
    using ClusterShape = Shape<_1, _1, _1>;
    using GmemTensorQKV = decltype(make_tensor(make_gmem_ptr(static_cast<Element const*>(nullptr)),
                                               ShapeQKV{}, StrideQKV{}));
    using TMA_Q = decltype(make_tma_copy_A_sm90(SM90_TMA_LOAD{}, GmemTensorQKV{}, SmemLayoutQ{},
                                                TileShape_MNK{}, ClusterShape{}));
    using TMA_KV = decltype(make_tma_copy_B_sm90(SM90_TMA_LOAD{}, GmemTensorQKV{},
                                                 take<0, 2>(SmemLayoutK{}), TileShape_MNK{},
                                                 ClusterShape{}));
    using TMA_KVBox = decltype(make_tma_copy(SM90_TMA_LOAD{}, GmemTensorQKV{}, SmemLayoutKBox{},
                                             Shape<Int<kPageBoxRows>, Int<kHeadDim>>{}, _1{}));
    using TMA_KV_t = std::conditional_t<PagedKV, TMA_KVBox, TMA_KV>;
    using GmemTensorBias = decltype(make_tensor(
        make_gmem_ptr(static_cast<Element const*>(nullptr)), ShapeBias{}, StrideBias{}));
    using TMA_Bias = decltype(make_tma_copy(SM90_TMA_LOAD{}, GmemTensorBias{},
                                            take<0, 2>(SmemLayoutBias{}),
                                            Shape<Int<kBlockM>, Int<kBlockN>>{}, _1{}));

    static constexpr uint32_t TmaTransactionBytesQ =
        static_cast<uint32_t>(size(SmemLayoutQ{}) * sizeof(Element));
    static constexpr uint32_t TmaTransactionBytesKV =
        static_cast<uint32_t>(size(take<0, 2>(SmemLayoutK{})) * sizeof(Element));
    static constexpr uint32_t TmaTransactionBytesBias =
        static_cast<uint32_t>(kBlockM * kBlockN * sizeof(Element));

    using Pipeline = FmhaTmaPipeline<kStages>;
    using PipelineState = typename Pipeline::PipelineState;

    struct Params : FmhaParams<Element> {
        TMA_Q tma_load_q;
        TMA_KV_t tma_load_k;
        TMA_KV_t tma_load_v;
        //! The bias through TMA, alongside K: when its base and strides are
        //! 16-byte aligned (`fmhaSm90BiasTma`).  Otherwise each consumer
        //! thread reads its own elements from global memory (`load_bias_regs`).
        TMA_Bias tma_load_bias;
        bool bias_tma = false;
        ShapeBias shape_bias_tma;  //!< a broadcast (stride-0) head or batch as extent 1
    };

    /*! \brief Can TMA address this bias?  16-byte base and strides; a stride-0
     *  (broadcast) head or batch mode is addressed as an extent of one. */
    static bool bias_tma_ok(FmhaParams<Element> const& p) {
        if constexpr (!Has_bias) {
            return false;
        } else {
            auto aligned = [](int64_t elems) { return (elems * int64_t(sizeof(Element))) % 16 == 0; };
            return p.ptr_bias != nullptr && p.bias_offsets == nullptr &&
                   reinterpret_cast<uintptr_t>(p.ptr_bias) % 16 == 0 &&
                   aligned(get<0>(p.stride_bias)) && aligned(get<2>(p.stride_bias)) &&
                   aligned(get<3>(p.stride_bias)) && get<0>(p.stride_bias) > 0;
        }
    }

    /*! \brief Fold the host arguments and encode the three tensor maps.
     *
     * The caller (`run_fmha_sm90`) has checked what TMA requires of the
     * pointers and strides -- 16-byte alignment -- and refuses otherwise.
     */
    static Params to_underlying_arguments(FmhaParams<Element> const& p) {
        Tensor mQ = make_tensor(make_gmem_ptr(p.ptr_q), p.shape_q, p.stride_q);
        Tensor mK = make_tensor(make_gmem_ptr(p.ptr_k), p.shape_k, p.stride_k);
        Tensor mV = make_tensor(make_gmem_ptr(p.ptr_v), p.shape_k, p.stride_v);
        TMA_Q tma_q = make_tma_copy_A_sm90(SM90_TMA_LOAD{}, mQ, SmemLayoutQ{}, TileShape_MNK{},
                                           ClusterShape{});
        auto make_kv = [&](auto const& m) {
            if constexpr (PagedKV) {
                return make_tma_copy(SM90_TMA_LOAD{}, m, SmemLayoutKBox{},
                                     Shape<Int<kPageBoxRows>, Int<kHeadDim>>{}, _1{});
            } else {
                return make_tma_copy_B_sm90(SM90_TMA_LOAD{}, m, take<0, 2>(SmemLayoutK{}),
                                            TileShape_MNK{}, ClusterShape{});
            }
        };
        Params out;
        static_cast<FmhaParams<Element>&>(out) = p;
        out.tma_load_q = tma_q;
        out.tma_load_k = make_kv(mK);
        out.tma_load_v = make_kv(mV);
        out.bias_tma = bias_tma_ok(p);
        if (out.bias_tma) {
            // A broadcast mode becomes an extent of one -- TMA wants a stride
            // it can encode, and the coordinate is then always 0.
            int64_t const plane = int64_t(get<0>(p.shape_bias)) * get<0>(p.stride_bias);
            bool const bh = get<2>(p.stride_bias) == 0, bb = get<3>(p.stride_bias) == 0;
            out.shape_bias_tma = make_shape(get<0>(p.shape_bias), get<1>(p.shape_bias),
                                            bh ? 1 : get<2>(p.shape_bias),
                                            bb ? 1 : get<3>(p.shape_bias));
            StrideBias const stride = make_stride(get<0>(p.stride_bias), _1{},
                                                  bh ? plane : get<2>(p.stride_bias),
                                                  bb ? plane : get<3>(p.stride_bias));
            Tensor mB = make_tensor(make_gmem_ptr(p.ptr_bias), out.shape_bias_tma, stride);
            out.tma_load_bias = make_tma_copy(SM90_TMA_LOAD{}, mB, take<0, 2>(SmemLayoutBias{}),
                                              Shape<Int<kBlockM>, Int<kBlockN>>{}, _1{});
        } else {
            // Never used; any encodable map of the right type.
            out.shape_bias_tma = make_shape(kBlockM, kBlockN, 1, 1);
            Tensor mB = make_tensor(make_gmem_ptr(p.ptr_q), out.shape_bias_tma,
                                    make_stride(int64_t(kBlockN), _1{}, int64_t(kBlockM * kBlockN),
                                                int64_t(kBlockM * kBlockN)));
            out.tma_load_bias = make_tma_copy(SM90_TMA_LOAD{}, mB, take<0, 2>(SmemLayoutBias{}),
                                              Shape<Int<kBlockM>, Int<kBlockN>>{}, _1{});
        }
        return out;
    }

    CUTLASS_DEVICE static void prefetch_tma_descriptors(Params const& params) {
        cute::prefetch_tma_descriptor(params.tma_load_q.get_tma_descriptor());
        cute::prefetch_tma_descriptor(params.tma_load_k.get_tma_descriptor());
        cute::prefetch_tma_descriptor(params.tma_load_v.get_tma_descriptor());
        if (params.bias_tma) {
            cute::prefetch_tma_descriptor(params.tma_load_bias.get_tma_descriptor());
        }
    }

    /*! \brief This Q tile's K-tile range, narrowed to one split. */
    CUTLASS_DEVICE static cute::tuple<int, int> n_block_range(Params const& params,
                                                             SeqlenInfo_t const& info,
                                                             int const m_block,
                                                             int const split_idx) {
        auto const mm = BlockMN_t::get_n_block_min_max(info, m_block, params.window_size_left,
                                                       params.window_size_right);
        int lo = get<0>(mm);
        int hi = get<1>(mm);
        if constexpr (Split) {
            FmhaBlockRange const r = fmhaSplitRange(lo, hi, split_idx, params.num_splits);
            lo = r.lo;
            hi = r.hi;
        }
        return {lo, hi};
    }

    // =======================================================================
    // Producer
    // =======================================================================

    /*! \brief Load Q, then K and V in consumption order, for one Q tile.
     *
     * Called by the whole producer warp.  Order: K of the first (highest) tile,
     * Q, then for each further tile its K and the *previous* tile's V -- the
     * consumers' intra-warpgroup overlap reads V one step behind K -- and
     * finally the last V.
     */
    template <class SharedStorage>
    CUTLASS_DEVICE void load(Params const& params, Pipeline& pipeline_k, Pipeline& pipeline_v,
                             PipelineState& smem_pipe_write, SharedStorage& shared_storage,
                             SeqlenInfo_t const& info,
                             cute::tuple<int32_t, int32_t, int32_t> const& block_coord,
                             int const split_idx, int& work_idx) {
        int const m_block = get<0>(block_coord);
        int const bidh = get<1>(block_coord);
        int const bidb = get<2>(block_coord);
        auto const range = n_block_range(params, info, m_block, split_idx);
        int const n_block_min = get<0>(range);
        int const n_block_max = get<1>(range);
        if (n_block_max <= n_block_min) {
            return;  // the consumers return without touching a barrier either
        }
        int const lane = cutlass::canonical_lane_idx();
        bool const is_leader = lane == 0;
        int const bidh_kv = params.qhead_per_khead_divmod.divide(bidh);
        int const seqlen_k = info.seqlen_k;

        auto& smem = shared_storage.tensors.mainloop;
        Tensor sQ = make_tensor(make_smem_ptr(smem.smem_q.data()), SmemLayoutQ{});

        Tensor mQ = params.tma_load_q.get_tma_tensor(params.shape_q)(_, _, bidh, bidb);
        Tensor gQ = local_tile(mQ, select<0, 2>(TileShape_MNK{}), make_coord(m_block, _0{}));
        auto block_tma_q = params.tma_load_q.get_slice(_0{});
        Tensor tQgQ = group_modes<0, 3>(block_tma_q.partition_S(gQ));
        Tensor tQsQ = group_modes<0, 3>(block_tma_q.partition_D(sQ));

        // --- K/V tile loads -------------------------------------------------
        // Dense: one TMA per tile, issued by lane 0.  Paged: one 16-row box per
        // lane, each lane resolving its own page.  A box that starts at or past
        // the length is pointed at the box holding the last valid row instead:
        // the table is only guaranteed to cover the length, and the rows it
        // brings are either masked (K) or zeroed (V, `clear_v_tail`).
        int page_cur = 0;  // the page of this lane's box of the tile about to be loaded
        int row_cur = 0;   // and the box's first row within that page
        auto resolve_box = [&](int const n_blk, int& page, int& row) {
            if constexpr (PagedKV) {
                if (lane < kPageBoxesPerTile) {
                    int r = n_blk * kBlockN + lane * kPageBoxRows;
                    if (r >= seqlen_k) {
                        r = (seqlen_k - 1) / kPageBoxRows * kPageBoxRows;
                    }
                    int page_idx, r_in_page;
                    page_idx = params.page_size_divmod.divmod(r_in_page, r);
                    page = params.ptr_pagetable[int64_t(bidb) * get<0>(params.stride_pagetable) +
                                                page_idx];
                    row = r_in_page;
                }
            }
        };
        // Dense: the stage index is sliced *after* partitioning (the CUTLASS
        // collectives' pattern), so CuTe folds the stage offset of the swizzled
        // layout into the address it hands the TMA unit.
        auto load_tile = [&](auto const& tma, Element* smem_base, Pipeline& pipeline,
                             PipelineState const& state, int const n_blk, int const page,
                             int const row) {
            pipeline.producer_acquire(state, is_leader);
            auto block_tma = tma.get_slice(_0{});
            if constexpr (PagedKV) {
                // The leader's expect-tx must precede every box's completion.
                __syncwarp();
                if (lane < kPageBoxesPerTile) {
                    Tensor mPool = tma.get_tma_tensor(params.shape_k)(_, _, bidh_kv, page);
                    Tensor gBox = local_tile(mPool, Shape<Int<kPageBoxRows>, Int<kHeadDim>>{},
                                             make_coord(row / kPageBoxRows, _0{}));
                    // A box starts a whole number of swizzle atoms into the
                    // stage, where the swizzle is the identity: plain address
                    // arithmetic, which the TMA unit then swizzles from.
                    Tensor sBox = make_tensor(
                        make_smem_ptr(smem_base +
                                      SmemLayoutK{}(lane * kPageBoxRows, 0, state.index())),
                        SmemLayoutKBox{});
                    copy(tma.with(*pipeline.producer_get_barrier(state), 0,
                                  TMA::CacheHintSm90::EVICT_LAST),
                         group_modes<0, 3>(block_tma.partition_S(gBox)),
                         group_modes<0, 3>(block_tma.partition_D(sBox)));
                }
            } else {
                if (is_leader) {
                    Tensor mKV = tma.get_tma_tensor(params.shape_k)(_, _, bidh_kv, bidb);
                    Tensor gKV = local_tile(mKV, select<1, 2>(TileShape_MNK{}),
                                            make_coord(_, _0{}));  // (N, D, n_blocks)
                    Tensor sKV = make_tensor(make_smem_ptr(smem_base), SmemLayoutK{});
                    Tensor tKVgKV = group_modes<0, 3>(block_tma.partition_S(gKV));
                    Tensor tKVsKV = group_modes<0, 3>(block_tma.partition_D(sKV));
                    copy(tma.with(*pipeline.producer_get_barrier(state), 0,
                                  TMA::CacheHintSm90::EVICT_LAST),
                         tKVgKV(_, n_blk), tKVsKV(_, state.index()));
                }
            }
        };

        // The bias tile rides on K's stage and barrier (its bytes are part of
        // the stage's expect-tx), so the consumers' one wait covers both.
        int const bidh_b = get<2>(params.stride_bias) == 0 ? 0 : bidh;
        int const bidb_b = get<3>(params.stride_bias) == 0 ? 0 : bidb;
        auto load_bias_tile = [&](PipelineState const& state, int const n_blk) {
            if constexpr (Has_bias) {
                if (params.bias_tma && is_leader) {
                    Tensor mB = params.tma_load_bias.get_tma_tensor(params.shape_bias_tma)(
                        _, _, bidh_b, bidb_b);
                    Tensor gB = local_tile(mB, Shape<Int<kBlockM>, Int<kBlockN>>{},
                                           make_coord(m_block, n_blk));
                    Tensor sB = make_tensor(make_smem_ptr(smem.smem_bias.data()), SmemLayoutBias{});
                    auto block_tma = params.tma_load_bias.get_slice(_0{});
                    copy(params.tma_load_bias.with(*pipeline_k.producer_get_barrier(state), 0,
                                                   TMA::CacheHintSm90::EVICT_FIRST),
                         group_modes<0, 3>(block_tma.partition_S(gB)),
                         group_modes<0, 3>(block_tma.partition_D(sB))(_, state.index()));
                }
            }
        };

        int n_block = n_block_max - 1;
        resolve_box(n_block, page_cur, row_cur);
        load_tile(params.tma_load_k, smem.smem_k.data(), pipeline_k, smem_pipe_write, n_block, page_cur, row_cur);
        load_bias_tile(smem_pipe_write, n_block);

        // Q, once the consumers are done with the previous tile's.
        fmha_named_sync(NumMmaThreads + cutlass::NumThreadsPerWarp, FmhaSm90Barrier::QueryEmpty);
        if (is_leader) {
            auto& barrier_q = shared_storage.pipelines.barrier_q;
            barrier_q.arrive_and_expect_tx(TmaTransactionBytesQ);
            copy(params.tma_load_q.with(
                     reinterpret_cast<cutlass::arch::ClusterTransactionBarrier::ValueType&>(
                         barrier_q),
                     0, TMA::CacheHintSm90::EVICT_FIRST),
                 tQgQ, tQsQ);
        }

        int page_prev = page_cur;
        int row_prev = row_cur;
        int n_block_prev = n_block;
        --n_block;
        CUTLASS_PRAGMA_NO_UNROLL
        for (; n_block >= n_block_min; --n_block) {
            PipelineState smem_pipe_write_v = smem_pipe_write;
            ++smem_pipe_write;
            resolve_box(n_block, page_cur, row_cur);
            load_tile(params.tma_load_k, smem.smem_k.data(), pipeline_k, smem_pipe_write, n_block, page_cur,
                      row_cur);
            load_bias_tile(smem_pipe_write, n_block);
            load_tile(params.tma_load_v, smem.smem_v.data(), pipeline_v, smem_pipe_write_v, n_block_prev,
                      page_prev, row_prev);
            page_prev = page_cur;
            row_prev = row_cur;
            n_block_prev = n_block;
        }
        load_tile(params.tma_load_v, smem.smem_v.data(), pipeline_v, smem_pipe_write, n_block_prev, page_prev,
                  row_prev);
        ++smem_pipe_write;
        ++work_idx;
    }

    CUTLASS_DEVICE void load_tail(Pipeline& pipeline_k, Pipeline& pipeline_v,
                                  PipelineState const& smem_pipe_write) {
        if (cute::elect_one_sync()) {
            pipeline_k.producer_tail(smem_pipe_write);
            pipeline_v.producer_tail(smem_pipe_write);
        }
    }

    // =======================================================================
    // Consumers
    // =======================================================================

    CUTLASS_DEVICE static void warp_scheduler_barrier_sync(int const warp_group_idx) {
        if constexpr (UseSchedulerBarrier) {
            fmha_named_sync(2 * cutlass::NumThreadsPerWarpGroup,
                            uint32_t(FmhaSm90Barrier::WarpSchedulerWG1) + warp_group_idx);
        }
    }

    //! Hand the tensor cores to the next warpgroup in the ring.
    CUTLASS_DEVICE static void warp_scheduler_barrier_arrive(int const warp_group_idx) {
        if constexpr (UseSchedulerBarrier) {
            int const next = warp_group_idx + 1 < NumMmaWarpGroups ? warp_group_idx + 1 : 0;
            fmha_named_arrive(2 * cutlass::NumThreadsPerWarpGroup,
                              uint32_t(FmhaSm90Barrier::WarpSchedulerWG1) + next);
        }
    }

    /*! \brief Once per consumer thread, before the first tile. */
    CUTLASS_DEVICE static void mma_init(int const warp_group_idx) {
        // The first Q tile may be loaded at once.
        fmha_named_arrive(NumMmaThreads + cutlass::NumThreadsPerWarp, FmhaSm90Barrier::QueryEmpty);
        if constexpr (UseSchedulerBarrier) {
            // Warpgroup 0 goes first: it gives its own barrier the other half.
            if (warp_group_idx == 0) {
                fmha_named_arrive(2 * cutlass::NumThreadsPerWarpGroup,
                                  uint32_t(FmhaSm90Barrier::WarpSchedulerWG1));
            }
        }
    }

    /*! \brief Zero the rows of a V stage at and past `row_limit`.
     *
     * All consumer threads take part; the fence makes the generic-proxy stores
     * visible to the PV gemm's async-proxy reads, and the barrier orders every
     * thread's zeros before any warpgroup's gemm.
     */
    template <class SharedStorage>
    CUTLASS_DEVICE static void clear_v_tail(SharedStorage& shared_storage, int const stage,
                                            int const row_limit, int const thread_idx) {
        constexpr int kVec = int(sizeof(cute::uint128_t) / sizeof(Element));
        constexpr int kChunksPerRow = kHeadDim / kVec;
        Tensor sV = make_tensor(make_smem_ptr(shared_storage.tensors.mainloop.smem_v.data()),
                                SmemLayoutK{})(_, _, stage);
        int const first = row_limit * kChunksPerRow;
        CUTLASS_PRAGMA_NO_UNROLL
        for (int c = first + thread_idx; c < kBlockN * kChunksPerRow; c += NumMmaThreads) {
            int const r = c / kChunksPerRow;
            int const col = (c % kChunksPerRow) * kVec;
            // The swizzle permutes 16-byte chunks, never splits one.
            *reinterpret_cast<cute::uint128_t*>(&sV(r, col)) = cute::uint128_t{0, 0};
        }
        cutlass::arch::fence_view_async_shared();
        fmha_named_sync(NumMmaThreads, FmhaSm90Barrier::VTail);
    }

    /*! \brief Run the K loop for one Q tile.
     *
     * \return false when the tile has no keys to attend to (no barrier was
     *   touched, the producer skipped it too); the caller writes zeros.
     */
    template <class FrgTensorO, class SoftmaxT, class SharedStorage>
    CUTLASS_DEVICE bool mma(Params const& params, Pipeline& pipeline_k, Pipeline& pipeline_v,
                            PipelineState& smem_pipe_read, FrgTensorO& tOrO, SoftmaxT& softmax,
                            int const thread_idx, int& work_idx, SeqlenInfo_t const& info,
                            cute::tuple<int32_t, int32_t, int32_t> const& block_coord,
                            int const split_idx, SharedStorage& shared_storage) {
        static_assert(is_rmem<FrgTensorO>::value, "O accumulates in registers");
        int const m_block = get<0>(block_coord);
        int const bidh = get<1>(block_coord);
        int const bidb = get<2>(block_coord);
        auto const range = n_block_range(params, info, m_block, split_idx);
        int const n_block_min = get<0>(range);
        int const n_block_max = get<1>(range);
        if (n_block_max <= n_block_min) {
            return false;
        }

        auto& smem = shared_storage.tensors.mainloop;
        Tensor sQ = make_tensor(make_smem_ptr(smem.smem_q.data()), SmemLayoutQ{});
        Tensor sK = make_tensor(make_smem_ptr(smem.smem_k.data()), SmemLayoutK{});
        Tensor sVt = make_tensor(make_smem_ptr(smem.smem_v.data()), SmemLayoutVt{});

        int const warp_group_idx =
            __shfl_sync(0xffffffff, thread_idx / cutlass::NumThreadsPerWarpGroup, 0);
        TiledMmaQK tiled_mma_qk;
        TiledMmaPV tiled_mma_pv;
        auto wg_mma_qk = tiled_mma_qk.get_slice(warp_group_idx * cutlass::NumThreadsPerWarpGroup);
        auto wg_mma_pv = tiled_mma_pv.get_slice(warp_group_idx * cutlass::NumThreadsPerWarpGroup);
        Tensor tSrQ = wg_mma_qk.partition_fragment_A(sQ);
        Tensor tSrK = wg_mma_qk.partition_fragment_B(sK);
        Tensor tOrV = wg_mma_pv.partition_fragment_B(sVt);

        int const seqlen_k = info.seqlen_k;
        Mask<kBlockM, kBlockN, TiledMmaQK> mask(thread_idx, seqlen_k, info.seqstart_k,
                                                params.window_size_left,
                                                params.window_size_right);

        // --- bias ------------------------------------------------------------
        auto bias_plane = [&] {
            if constexpr (Has_bias) {
                Element const* base = params.ptr_bias + int64_t(bidh) * get<2>(params.stride_bias) +
                                      int64_t(bidb) * get<3>(params.stride_bias);
                return make_tensor(make_gmem_ptr(base),
                                   make_shape(int(get<0>(params.shape_bias)),
                                              int(get<1>(params.shape_bias))),
                                   make_stride(get<0>(params.stride_bias), _1{}));
            } else {
                return make_tensor(make_gmem_ptr(static_cast<Element const*>(nullptr)),
                                   make_shape(0, 0), make_stride(int64_t(0), _1{}));
            }
        }();
        auto thr_mma_qk = tiled_mma_qk.get_thread_slice(thread_idx);
        using FrgS = decltype(partition_fragment_C(tiled_mma_qk, select<0, 1>(TileShape_MNK{})));
        auto rBias = make_tensor<Element>(shape(FrgS{}));
        // The global-memory fallback issues its loads before the QK gemm, to
        // hide their latency behind it.
        auto load_bias = [&](int const n_blk) {
            if constexpr (Has_bias) {
                if (!params.bias_tma) {
                    load_bias_regs(rBias, bias_plane, thr_mma_qk, m_block, n_blk,
                                   params.bias_vectorizable);
                }
            }
        };
        // The TMA'd tile: `ldmatrix` straight into the accumulator layout --
        // the epilogue's `stmatrix`, run backwards -- before K's stage is
        // released, which is what lets the bias share it.
        // The TMA'd tile: `ldmatrix` straight into the accumulator layout --
        // the epilogue's `stmatrix`, run backwards -- read where it is added,
        // before K's stage is released, which is what lets the bias share it.
        auto load_bias_smem = [&](int const stage) {
            if constexpr (Has_bias) {
                Tensor sB = make_tensor(
                    make_smem_ptr(shared_storage.tensors.mainloop.smem_bias.data()),
                    SmemLayoutBias{});
                auto s2r = make_tiled_copy_C(Copy_Atom<SM75_U32x4_LDSM_N, Element>{},
                                             tiled_mma_qk);
                auto thr_s2r = s2r.get_thread_slice(thread_idx);
                cute::copy(s2r, thr_s2r.partition_S(sB)(_, _, _, stage),
                           thr_s2r.retile_D(rBias));
            }
        };
        // With the bias in K's stage every warpgroup reads that stage itself,
        // so each waits on it (the round-robin's "only the head polls" saving
        // is for stages only `wgmma` reads).
        bool const wait_k_all = Has_bias && params.bias_tma;
        // TMA'd: read from K's stage here, where it is added -- staged in
        // registers across the gemm instead, it spills the 192-row tile.
        // A row-broadcast bias (a per-key one) is never TMA'd -- a zero row
        // stride is not a tensor map -- and `load_bias_regs` reads it as one row.
        bool const bias_row_bcast = Has_bias && !params.bias_tma && stride<0>(bias_plane) == 0;
        auto apply_bias = [&](auto& tSrS, int const stage) {
            if constexpr (Has_bias) {
                if (params.bias_tma) {
                    load_bias_smem(stage);
                } else if (bias_row_bcast) {
                    // Row 0 down to this thread's other rows: register moves,
                    // after the gemm, where the loads have landed.  The add
                    // below stays the one loop every bias takes -- an add that
                    // reads row 0 for every row instead shares its products
                    // with this loop's, and the compiler then hoists them out
                    // of the FFMA and rounds the general path twice.
                    Tensor b_rc = make_tensor(rBias.data(), acc_rowcol(rBias.layout()));
                    CUTLASS_PRAGMA_UNROLL
                    for (int m = 1; m < size<0>(b_rc); ++m) {
                        CUTLASS_PRAGMA_UNROLL
                        for (int n = 0; n < size<1>(b_rc); ++n) {
                            b_rc(m, n) = b_rc(_0{}, n);
                        }
                    }
                }
                CUTLASS_PRAGMA_UNROLL
                for (int i = 0; i < size(tSrS); ++i) {
                    tSrS(i) += float(rBias(i)) * params.inv_softmax_scale;
                }
            }
        };

        auto& barrier_q = shared_storage.pipelines.barrier_q;
        int n_block = n_block_max - 1;

        // --- (a) the first (highest) tile ------------------------------------
        Tensor tSrS = partition_fragment_C(tiled_mma_qk, select<0, 1>(TileShape_MNK{}));
        load_bias(n_block);
        barrier_q.wait(work_idx % 2);
        pipeline_k.consumer_wait(smem_pipe_read);
        fmha_wgmma</*zero_init=*/true, /*wg_wait=*/0>(tiled_mma_qk, tSrQ,
                                                       tSrK(_, _, _, smem_pipe_read.index()), tSrS);
        apply_bias(tSrS, smem_pipe_read.index());
        pipeline_k.consumer_release(smem_pipe_read);
        mask.template apply</*Seqlenk_mask=*/true, Is_causal, Is_local, /*Seqstart_mask=*/true>(
            tSrS, m_block, n_block);
        {
            auto scores_scale =
                softmax.template max_get_scale</*Is_first=*/true, /*Check_inf=*/true>(tSrS);
            softmax.template online_softmax</*Is_first=*/true>(tSrS, scores_scale);
        }
        Tensor tOrP_acc = make_tensor(tSrS.data(), fmha_acc_as_aregs_sm90(tSrS.layout()));
        Tensor tOrP = make_tensor_like<Element>(tOrP_acc);
        fmha_convert_into(tOrP_acc, tOrP);

        // V rows past the length, in the one stage that can hold them.
        {
            int const row_limit = seqlen_k - n_block * kBlockN;
            bool const dense_full = !PagedKV && seqlen_k >= int(get<0>(params.shape_k));
            if (row_limit < kBlockN && !dense_full) {
                pipeline_v.consumer_wait(smem_pipe_read);
                clear_v_tail(shared_storage, smem_pipe_read.index(), row_limit, thread_idx);
            }
        }
        --n_block;
        cute::clear(tOrO);

        // Each step: tile n's QK gemm, tile n+1's PV gemm, tile n's softmax.
        auto fwd_step = [&](int const n_blk, auto mask_fn) {
            PipelineState smem_pipe_read_v = smem_pipe_read;
            ++smem_pipe_read;
            Tensor tSrS = partition_fragment_C(tiled_mma_qk, select<0, 1>(TileShape_MNK{}));
            load_bias(n_blk);
            // Only the warpgroup at the head of the round-robin polls the
            // mbarriers; the others are ordered behind it by the scheduler
            // barrier, so the stage is already full when they pass it (FA3's
            // arrangement; measured ~2% at head dim 64).
            if (!UseSchedulerBarrier || warp_group_idx == 0 || wait_k_all) {
                pipeline_k.consumer_wait(smem_pipe_read);
            }
            warp_scheduler_barrier_sync(warp_group_idx);
            fmha_wgmma</*zero_init=*/true, /*wg_wait=*/-1>(
                tiled_mma_qk, tSrQ, tSrK(_, _, _, smem_pipe_read.index()), tSrS);
            if (!UseSchedulerBarrier || warp_group_idx == 0) {
                pipeline_v.consumer_wait(smem_pipe_read_v);
            }
            fmha_wgmma</*zero_init=*/false, /*wg_wait=*/-1>(
                tiled_mma_pv, tOrP, tOrV(_, _, _, smem_pipe_read_v.index()), tOrO);
            warp_scheduler_barrier_arrive(warp_group_idx);
            warpgroup_wait<1>();
            apply_bias(tSrS, smem_pipe_read.index());
            pipeline_k.consumer_release(smem_pipe_read);
            // Bias first, then mask: the mask *assigns* -inf (fmha_mask.h).
            mask_fn(tSrS, n_blk);
            auto scores_scale =
                softmax.template max_get_scale</*Is_first=*/false, /*Check_inf=*/true>(tSrS);
            softmax.template online_softmax</*Is_first=*/false>(tSrS, scores_scale);
            warpgroup_wait<0>();
            pipeline_v.consumer_release(smem_pipe_read_v);
            fmha_convert_into(make_tensor(tSrS.data(), tOrP.layout()), tOrP);
            softmax.rescale_o(tOrO, scores_scale);
        };

        // --- (b) the causal / local right edge -------------------------------
        // Same bounds, and the same treatment of the tile straddling
        // `seqstart_k`, as `fmha_mainloop_sm80.h` -- see the reasoning there.
        int const n_block_right_masked = BlockMN_t::get_n_block_min_right_masked(
            m_block, n_block_min, params.window_size_right);
        if constexpr (Is_causal || Is_local) {
            auto mask_fn = [&](auto& s, int nb) {
                mask.template apply</*Seqlenk_mask=*/false, Is_causal, Is_local,
                                    /*Seqstart_mask=*/false>(s, m_block, nb);
            };
            int const n_block_seqstart = BlockMN_t::get_n_block_seqstart(info);
            int const n_block_right_unstarted =
                std::max(n_block_right_masked, n_block_seqstart + 1);
            CUTLASS_PRAGMA_NO_UNROLL
            for (; n_block >= n_block_right_unstarted; --n_block) {
                fwd_step(n_block, mask_fn);
            }
            if (n_block >= n_block_right_masked && n_block >= n_block_min) {
                auto mask_start_fn = [&](auto& s, int nb) {
                    mask.template apply</*Seqlenk_mask=*/false, Is_causal, Is_local,
                                        /*Seqstart_mask=*/true>(s, m_block, nb);
                };
                fwd_step(n_block, mask_start_fn);
                --n_block;
            }
        }

        // --- (c) the interior: no predicate ----------------------------------
        int const n_block_left_unmasked = BlockMN_t::get_n_block_min_left_unmasked(
            info, m_block, n_block_min, params.window_size_left);
        {
            auto mask_fn = [](auto&, int) {};
            CUTLASS_PRAGMA_NO_UNROLL
            for (; n_block >= n_block_left_unmasked; --n_block) {
                fwd_step(n_block, mask_fn);
            }
        }

        // --- (d) the left edge: window and/or seqstart_k ---------------------
        {
            auto mask_fn = [&](auto& s, int nb) {
                mask.template apply</*Seqlenk_mask=*/false, /*Causal_mask=*/false, Is_local,
                                    /*Seqstart_mask=*/true>(s, m_block, nb);
            };
            CUTLASS_PRAGMA_NO_UNROLL
            for (; n_block >= n_block_min; --n_block) {
                fwd_step(n_block, mask_fn);
            }
        }

        // --- tail: the last PV gemm ------------------------------------------
        // Q is no longer read: the producer may load the next tile's.
        fmha_named_arrive(NumMmaThreads + cutlass::NumThreadsPerWarp, FmhaSm90Barrier::QueryEmpty);
        pipeline_v.consumer_wait(smem_pipe_read);
        fmha_wgmma</*zero_init=*/false, /*wg_wait=*/-1>(
            tiled_mma_pv, tOrP, tOrV(_, _, _, smem_pipe_read.index()), tOrO);
        auto const final_scale = softmax.finalize();
        warpgroup_wait<0>();
        pipeline_v.consumer_release(smem_pipe_read);
        softmax.rescale_o(tOrO, final_scale);
        ++smem_pipe_read;
        ++work_idx;
        return true;
    }

    /*! \brief Read one tile of the bias into the score accumulator's layout.
     *
     * The bias is partitioned through the score gemm's own C partition, so
     * element `i` of `rBias` is element `i` of the scores.  A thread owns
     * column *pairs*; where the plane is interior to the tile and every row
     * start is 4-byte aligned (`vectorizable`) a pair is one 32-bit load,
     * otherwise each column is predicated on the plane's extent and rows past
     * it are skipped outright -- the allocation, not the sequence, is what
     * faults (`fmha_bias.h`).  Out-of-range entries are zero.
     *
     * Only issues loads; the first use is after the QK gemm is waited on.
     */
    template <class FrgB, class TensorB, class ThrMma>
    CUTLASS_DEVICE static void load_bias_regs(FrgB& rBias, TensorB const& mBias,
                                              ThrMma const& thr_mma, int const m_block,
                                              int const n_block, bool const vectorizable) {
        Tensor gBias = local_tile(mBias, Shape<Int<kBlockM>, Int<kBlockN>>{},
                                  make_coord(m_block, n_block));
        Tensor tBias = thr_mma.partition_C(gBias);
        Tensor cS = cute::make_identity_tensor(Shape<Int<kBlockM>, Int<kBlockN>>{});
        Tensor tScS = thr_mma.partition_C(cS);
        Tensor tBias_rc = make_tensor(tBias.data(), acc_rowcol(tBias.layout()));
        Tensor tScS_rc = make_tensor(tScS.data(), acc_rowcol(tScS.layout()));
        Tensor rBias_rc = make_tensor(rBias.data(), acc_rowcol(rBias.layout()));
        static_assert(decltype(size<1>(rBias_rc))::value % 2 == 0);

        int const rows = int(size<0>(mBias));
        int const cols = int(size<1>(mBias));
        int const row0 = m_block * kBlockM;
        int const col0 = n_block * kBlockN;
        if (stride<0>(mBias) == 0) {
            // A row-broadcast plane -- a per-key bias -- is one row: this
            // thread's columns, read once into its first row, with no row
            // predicate (every row's address is row 0's).  The other rows are
            // left alone: `mma`'s add reads row 0 for them, after the QK gemm,
            // so nothing here waits on these loads (copying them down would).
            bool const full = vectorizable && col0 + kBlockN <= cols;
            CUTLASS_PRAGMA_UNROLL
            for (int n = 0; n < size<1>(rBias_rc); n += 2) {
                Element const* src = &tBias_rc(_0{}, n);
                int const col = int(get<1>(tScS_rc(_0{}, n))) + col0;
                if (full || (vectorizable && col + 1 < cols)) {
                    uint32_t const pair = *reinterpret_cast<uint32_t const*>(src);
                    *reinterpret_cast<uint32_t*>(&rBias_rc(_0{}, n)) = pair;
                } else {
                    rBias_rc(_0{}, n) = col < cols ? src[0] : Element(0);
                    rBias_rc(_0{}, n + 1) = col + 1 < cols ? src[1] : Element(0);
                }
            }
            return;
        }
        bool const interior = vectorizable && row0 + kBlockM <= rows && col0 + kBlockN <= cols;
        CUTLASS_PRAGMA_UNROLL
        for (int m = 0; m < size<0>(rBias_rc); ++m) {
            int const row = int(get<0>(tScS_rc(m, _0{}))) + row0;
            if (!interior && row >= rows) {
                CUTLASS_PRAGMA_UNROLL
                for (int n = 0; n < size<1>(rBias_rc); ++n) {
                    rBias_rc(m, n) = Element(0);
                }
                continue;
            }
            CUTLASS_PRAGMA_UNROLL
            for (int n = 0; n < size<1>(rBias_rc); n += 2) {
                Element const* src = &tBias_rc(m, n);
                if (interior) {
                    uint32_t const pair = *reinterpret_cast<uint32_t const*>(src);
                    *reinterpret_cast<uint32_t*>(&rBias_rc(m, n)) = pair;
                } else {
                    int const col = int(get<1>(tScS_rc(m, n))) + col0;
                    if (vectorizable && col + 1 < cols) {
                        uint32_t const pair = *reinterpret_cast<uint32_t const*>(src);
                        *reinterpret_cast<uint32_t*>(&rBias_rc(m, n)) = pair;
                    } else {
                        rBias_rc(m, n) = col < cols ? src[0] : Element(0);
                        rBias_rc(m, n + 1) = col + 1 < cols ? src[1] : Element(0);
                    }
                }
            }
        }
    }
};

}  // namespace attention
}  // namespace oasr
