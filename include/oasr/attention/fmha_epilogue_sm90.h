// Copyright 2024 OASR Authors
// SPDX-License-Identifier: Apache-2.0
//
// The Hopper lane's epilogue: O from the PV gemm's registers to global memory.
//
// The same three entry points as `fmha_epilogue.h` -- `store`, `store_partial`
// for split-KV, `store_zero` for a tile with no keys -- with the store made
// asynchronous.  A synchronous shared-memory round trip cost 7-9% of a long
// head-dim-64 call (measured by compiling the store out); this recovers about
// half of it:
//
//  * **Each consumer warpgroup stores its own 64 rows, alone.**  It stages its
//    slab of `O` through `stmatrix`, syncs its own 128 threads on a named
//    barrier of its own, and one elected thread hands the slab to a TMA store
//    and goes straight on to the next tile.  No barrier spans the warpgroups:
//    their ping-pong has them a softmax apart, and a CTA-wide epilogue barrier
//    (FlashAttention-3's) makes the leader wait for the follower once per
//    tile.
//  * The slab is reused only after that thread has waited for the bulk store's
//    *reads* to finish (`cp.async.bulk.wait_group.read`), which is the first
//    thing the next tile's epilogue does -- usually long since true.
//  * `sO` has shared memory of its own instead of overlaying the K/V ring: the
//    ring is live across tiles here (the producer fills it for the next tile
//    while this one is stored).
//
// TMA clips the store to the tensor: rows past `T_q` and columns past the real
// head dim are never written, whatever `stride_o` is -- a head-split view of a
// packed projection included.  `store_partial` (fp32, split-KV) and
// `store_zero` stay plain predicated stores.

#pragma once

#include <cute/tensor.hpp>
#include <cutlass/cutlass.h>
#include <cutlass/gemm/collective/builders/sm90_common.inl>

#include "fmha_params.h"
#include "fmha_pipeline_sm90.h"
#include "fmha_seqlen.h"
#include "fmha_utils.h"

namespace oasr {
namespace attention {

using namespace cute;

template <int kBlockM_, int kHeadDimV_, class Element_, int NumEpilogueThreads_>
struct CollectiveFmhaEpilogueSm90 {
    using Element = Element_;
    static constexpr int kBlockM = kBlockM_;
    static constexpr int kHeadDimV = kHeadDimV_;
    static constexpr int NumEpilogueThreads = NumEpilogueThreads_;
    using TileShape_MN = Shape<Int<kBlockM>, Int<kHeadDimV>>;

    using SmemLayoutAtomO = decltype(cutlass::gemm::collective::detail::ss_smem_selector<
                                     GMMA::Major::K, Element, Int<kBlockM>, Int<kHeadDimV>>());
    using SmemLayoutO = decltype(tile_to_shape(SmemLayoutAtomO{}, TileShape_MN{}));
    //! One warpgroup's 64-row slab, as it sits inside `SmemLayoutO`: a slab
    //! starts a whole number of swizzle atoms in, where the swizzle is the
    //! identity, so its address is plain arithmetic.
    using SmemLayoutOSlab = decltype(composition(
        SmemLayoutO{}, Layout<Shape<_64, Int<kHeadDimV>>, Stride<_1, Int<kBlockM>>>{}));
    using SmemCopyAtomO = Copy_Atom<SM90_U32x4_STSM_N, Element>;

    struct TensorStorage : cute::aligned_struct<1024> {
        cute::array_aligned<Element, cute::cosize_v<SmemLayoutO>, 1024> smem_o;
    };

    using GmemTensorO = decltype(make_tensor(make_gmem_ptr(static_cast<Element*>(nullptr)),
                                             ShapeQKV{}, StrideQKV{}));
    using TMA_O = decltype(make_tma_copy(SM90_TMA_STORE{}, GmemTensorO{}, SmemLayoutOSlab{},
                                         Shape<_64, Int<kHeadDimV>>{}, _1{}));

    static constexpr int kGmemElemsPerStore = sizeof(cute::uint128_t) / sizeof(Element);
    static_assert(kHeadDimV % kGmemElemsPerStore == 0);
    static constexpr int kBlockKGmem = kHeadDimV % 64 == 0 ? 64 : 32;
    static constexpr int kGmemThreadsPerRow = kBlockKGmem / kGmemElemsPerStore;
    static_assert(NumEpilogueThreads % kGmemThreadsPerRow == 0);
    using GmemLayoutAtomO =
        Layout<Shape<Int<NumEpilogueThreads / kGmemThreadsPerRow>, Int<kGmemThreadsPerRow>>,
               Stride<Int<kGmemThreadsPerRow>, _1>>;
    using GmemTiledCopyO = decltype(make_tiled_copy(
        Copy_Atom<AutoVectorizingCopyWithAssumedAlignment<128>, Element>{}, GmemLayoutAtomO{},
        Layout<Shape<_1, Int<kGmemElemsPerStore>>>{}));

    struct Params {
        Element* ptr_o;
        ShapeQKV shape_o;  //!< (T_q, D_v, H, B)
        StrideQKV stride_o;
        float* ptr_o_partial = nullptr;    //!< (num_splits, B, H, T_q, D) fp32
        float* ptr_lse_partial = nullptr;  //!< (num_splits, B, H, T_q) fp32
        TMA_O tma_store_o;
    };

    static Params to_underlying_arguments(Element* ptr_o, ShapeQKV const& shape_o,
                                          StrideQKV const& stride_o, float* ptr_o_partial,
                                          float* ptr_lse_partial) {
        Tensor mO = make_tensor(make_gmem_ptr(ptr_o), shape_o, stride_o);
        return Params{ptr_o,
                      shape_o,
                      stride_o,
                      ptr_o_partial,
                      ptr_lse_partial,
                      make_tma_copy(SM90_TMA_STORE{}, mO, SmemLayoutOSlab{},
                                    Shape<_64, Int<kHeadDimV>>{}, _1{})};
    }

    CUTLASS_DEVICE static void prefetch_tma_descriptors(Params const& params) {
        cute::prefetch_tma_descriptor(params.tma_store_o.get_tma_descriptor());
    }

    template <class FrgTensorO, class TiledMma, class SharedStorage>
    CUTLASS_DEVICE void store(Params const& params, FrgTensorO const& tOrO,
                              SharedStorage& shared_storage, TiledMma tiled_mma,
                              int const thread_idx, SeqlenInfoQK const& info,
                              cute::tuple<int32_t, int32_t, int32_t> const& block_coord) {
        int const m_block = get<0>(block_coord);
        int const bidh = get<1>(block_coord);
        int const bidb = get<2>(block_coord);
        int const warp_group_idx =
            __shfl_sync(0xffffffff, thread_idx / cutlass::NumThreadsPerWarpGroup, 0);
        bool const is_store_thread = (thread_idx % cutlass::NumThreadsPerWarpGroup) == 0;
        uint32_t const barrier_id = uint32_t(FmhaSm90Barrier::EpilogueWG1) + warp_group_idx;

        Element* const smem_o = shared_storage.tensors.epilogue.smem_o.data();
        Tensor sO = make_tensor(make_smem_ptr(smem_o), SmemLayoutO{});
        Tensor tOrO_out = cute_sm80::convert_type<Element>(tOrO);

        auto smem_tiled_copy_O = make_tiled_copy_C(SmemCopyAtomO{}, tiled_mma);
        auto smem_thr_copy_O = smem_tiled_copy_O.get_thread_slice(thread_idx);
        Tensor taccOrO = smem_thr_copy_O.retile_S(tOrO_out);
        Tensor taccOsO = smem_thr_copy_O.partition_D(sO);

        // This warpgroup's previous bulk store must have finished *reading*
        // the slab before anyone overwrites it.
        if (is_store_thread) {
            tma_store_wait<0>();
        }
        fmha_named_sync(cutlass::NumThreadsPerWarpGroup, barrier_id);
        cute::copy(smem_tiled_copy_O, taccOrO, taccOsO);
        // Generic-proxy writes, async-proxy reader.
        cutlass::arch::fence_view_async_shared();
        fmha_named_sync(cutlass::NumThreadsPerWarpGroup, barrier_id);

        if (is_store_thread) {
            Tensor sSlab = make_tensor(
                make_smem_ptr(smem_o + SmemLayoutO{}(warp_group_idx * 64, 0)), SmemLayoutOSlab{});
            Tensor mO = params.tma_store_o.get_tma_tensor(params.shape_o)(_, _, bidh, bidb);
            Tensor gSlab = local_tile(mO, Shape<_64, Int<kHeadDimV>>{},
                                      make_coord(m_block * (kBlockM / 64) + warp_group_idx, _0{}));
            auto block_tma = params.tma_store_o.get_slice(_0{});
            cute::copy(params.tma_store_o, block_tma.partition_S(sSlab),
                       block_tma.partition_D(gSlab));
            tma_store_arrive();
        }
        (void)info;
    }

    /*! \brief Before the consumers exit: every bulk store has finished reading. */
    CUTLASS_DEVICE void store_tail(int const thread_idx) {
        if ((thread_idx % cutlass::NumThreadsPerWarpGroup) == 0) {
            tma_store_wait<0>();
        }
    }

    /*! \brief One split's rescaled `O` and its base-2 LSE, fp32, from registers. */
    template <class FrgTensorO, class TiledMma, class LseT>
    CUTLASS_DEVICE void store_partial(
        Params const& params, FrgTensorO const& tOrO, LseT const& lse, TiledMma tiled_mma,
        int const thread_idx, SeqlenInfoQK const& info,
        cute::tuple<int32_t, int32_t, int32_t> const& block_coord, int const split_idx) {
        int const m_block = get<0>(block_coord);
        int const bidh = get<1>(block_coord);
        int const bidb = get<2>(block_coord);
        int const T_q = int(get<0>(params.shape_o));
        int const D = int(get<1>(params.shape_o));
        int const H = int(get<2>(params.shape_o));
        int const B = int(get<3>(params.shape_o));

        auto thr_mma = tiled_mma.get_thread_slice(thread_idx);
        Tensor cO = cute::make_identity_tensor(TileShape_MN{});
        Tensor tOcO = thr_mma.partition_C(cO);
        Tensor tOcO_rc = make_tensor(tOcO.data(), acc_rowcol(tOcO.layout()));
        Tensor tOrO_rc = make_tensor(tOrO.data(), acc_rowcol(tOrO.layout()));

        int64_t const plane = int64_t(T_q) * D;
        float* o_base =
            params.ptr_o_partial + ((int64_t(split_idx) * B + bidb) * H + bidh) * plane;
        float* lse_base =
            params.ptr_lse_partial + ((int64_t(split_idx) * B + bidb) * H + bidh) * T_q;

        CUTLASS_PRAGMA_UNROLL
        for (int m = 0; m < size<0>(tOrO_rc); ++m) {
            int const row = int(get<0>(tOcO_rc(m, _0{}))) + m_block * kBlockM;
            if (row >= info.seqlen_q) {
                continue;
            }
            CUTLASS_PRAGMA_UNROLL
            for (int n = 0; n < size<1>(tOrO_rc); n += 2) {
                int const col = int(get<1>(tOcO_rc(m, n)));
                // A thread owns column pairs; D is a multiple of 8.
                if (col < D) {
                    *reinterpret_cast<float2*>(&o_base[int64_t(row) * D + col]) =
                        make_float2(tOrO_rc(m, n), tOrO_rc(m, n + 1));
                }
            }
            if (int(get<1>(tOcO_rc(m, _0{}))) == 0) {
                lse_base[row] = lse(m);
            }
        }
    }

    /*! \brief Zeros for a Q tile with no keys (a fully masked row is zero, not NaN). */
    CUTLASS_DEVICE void store_zero(Params const& params, int const thread_idx,
                                   SeqlenInfoQK const& info,
                                   cute::tuple<int32_t, int32_t, int32_t> const& block_coord) {
        int const m_block = get<0>(block_coord);
        int const bidh = get<1>(block_coord);
        int const bidb = get<2>(block_coord);
        Tensor mO = make_tensor(make_gmem_ptr(params.ptr_o), params.shape_o,
                                params.stride_o)(_, _, bidh, bidb);
        Tensor gO = local_tile(mO, TileShape_MN{}, make_coord(m_block, _0{}));

        GmemTiledCopyO gmem_tiled_copy_O;
        auto gmem_thr_copy_O = gmem_tiled_copy_O.get_thread_slice(thread_idx);
        Tensor tOgO = gmem_thr_copy_O.partition_D(gO);
        Tensor tOrO = make_fragment_like(tOgO);
        cute::clear(tOrO);

        Tensor cO = cute::make_identity_tensor(TileShape_MN{});
        Tensor tOcO = gmem_thr_copy_O.partition_S(cO);
        Tensor tOpO = make_tensor<bool>(make_shape(size<2>(tOgO)));
        CUTLASS_PRAGMA_UNROLL
        for (int k = 0; k < size(tOpO); ++k) {
            tOpO(k) = get<1>(tOcO(_0{}, _0{}, k)) < get<1>(params.shape_o);
        }
        int const row_limit = info.seqlen_q - m_block * kBlockM;
        cute_sm80::copy_if(
            gmem_tiled_copy_O, tOrO, tOgO,
            [&](int m) { return int(get<0>(tOcO(_0{}, m, _0{}))) < row_limit; },
            [&](int k) { return bool(tOpO(k)); });
    }
};

}  // namespace attention
}  // namespace oasr
