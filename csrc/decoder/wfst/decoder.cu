// Batched GPU WFST beam-search decoder: host orchestration only -- workspace allocation,
// per-frame kernel launches, whole-batch CUDA-graph capture/replay, streaming, and host
// backtrack. The device kernels live in framework-agnostic headers under
// include/oasr/wfst/ and are #included below into this single translation unit
// (CUDA_SEPARABLE_COMPILATION stays OFF), so device codegen is identical to the pre-split
// monolith. Semantics contract: identical to csrc/tests/wfst/cpu_reference.cc (k2
// intersect_dense_pruned forward pass); see docs/wfst_decoder_gpu.md and the add-cuda-kernel skill.

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <climits>
#include <cmath>
#include <cstring>
#include <functional>
#include <iterator>
#include <map>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <vector>

#include "decoder/wfst/decoder.h"
#include "decoder/wfst/lazy_region.h"

#include "oasr/wfst/backtrack.cuh"
#include "oasr/wfst/common.cuh"
#include "oasr/wfst/epsilon.cuh"
#include "oasr/wfst/frame.cuh"
#include "oasr/wfst/gc.cuh"
#include "oasr/wfst/init.cuh"
#include "oasr/wfst/lattice.cuh"

#define WFST_CUDA_CHECK(expr)                                                       \
  do {                                                                              \
    cudaError_t err__ = (expr);                                                     \
    if (err__ != cudaSuccess) {                                                     \
      throw std::runtime_error(std::string("CUDA error: ") +                        \
                               cudaGetErrorString(err__) + " at " __FILE__ ":" +    \
                               std::to_string(__LINE__));                           \
    }                                                                               \
  } while (0)

namespace oasr::wfst {

using namespace kernels;

// Segment length of a long offline batch without winners-log GC (even: parity).
constexpr int32_t kLongSegmentSteps = 256;

// 1-D grid for the flattened K2 kernels: enough blocks to fill the device even when a
// single lane holds all the work, and to keep multi-lane aggregate steps as deeply
// pipelined as the old (160, lanes) grid; excess blocks read one int and exit.
inline int32_t ExpandBlocksFor(int32_t lanes) {
  return std::min(8192, std::max(1024, 160 * lanes));
}

// ---------------------------------------------------------------------------
// The graph's device arrays, uploaded once per (graph, device) and shared by every
// decoder built from that graph on that device.  They are read-only (`DeviceGraph`
// holds const pointers and kernels take it by value), and for a LibriSpeech HLG they
// are ~0.9 GiB: a private copy per decoder was most of each decoder's footprint, paid
// twice by an engine with an offline and a streaming decoder and again per engine
// worker.  The store lives while any decoder holds it; the cache keeps only a weak
// reference, so an entry for a freed graph expires instead of pinning device memory.
struct DeviceGraphStore {
  DeviceGraph dg{};
  int64_t bytes = 0;
  std::vector<void*> allocs;

  template <typename T>
  T* Alloc(int64_t count) {
    void* p = nullptr;
    WFST_CUDA_CHECK(cudaMalloc(&p, count * sizeof(T)));
    allocs.push_back(p);
    bytes += count * sizeof(T);
    return static_cast<T*>(p);
  }

  ~DeviceGraphStore() {
    for (void* p : allocs) cudaFree(p);
  }
};

static std::shared_ptr<const DeviceGraphStore> UploadDeviceGraph(const GraphImage& g) {
  auto store = std::make_shared<DeviceGraphStore>();
  DeviceGraph& dg = store->dg;
  dg.num_states = static_cast<int32_t>(g.num_states);
  dg.vocab_size = g.vocab_size;
  dg.start_state = g.start_state;
  dg.finals_at_end = g.finals_at_end;
  dg.eps_first = g.eps_first;
  dg.eps_count = nullptr;
  if (g.has_eps) {
    auto* ec = store->Alloc<int32_t>(g.num_states);
    WFST_CUDA_CHECK(cudaMemcpy(ec, g.eps_count.data(), g.num_states * 4, cudaMemcpyHostToDevice));
    dg.eps_count = ec;
  }
  auto* rs = store->Alloc<int32_t>(g.num_states + 1);
  auto* fc = store->Alloc<int32_t>(g.num_states);
  auto* w = store->Alloc<float>(g.num_arcs);
  WFST_CUDA_CHECK(
      cudaMemcpy(rs, g.row_splits.data(), (g.num_states + 1) * 4, cudaMemcpyHostToDevice));
  WFST_CUDA_CHECK(cudaMemcpy(fc, g.final_count.data(), g.num_states * 4, cudaMemcpyHostToDevice));
  WFST_CUDA_CHECK(cudaMemcpy(w, g.arc_weight.data(), g.num_arcs * 4, cudaMemcpyHostToDevice));
  // De-interleave arc columns (SoA): dest as i32, ilabel as u16 (-1 -> 0xFFFF). The
  // kernels then stream only what each pass needs. Per-state max EMIT weight feeds the
  // K2 upper-bound skip tests.
  {
    std::vector<int32_t> dest(g.num_arcs);
    std::vector<uint16_t> il(g.num_arcs);
    for (int64_t a = 0; a < g.num_arcs; ++a) {
      dest[a] = g.arc_dest_ilabel[2 * a];
      const int32_t l = g.arc_dest_ilabel[2 * a + 1];
      if (l < -1 || l >= 0xFFFF)
        throw std::runtime_error("arc ilabel out of the u16 range [-1, 65534]");
      il[a] = static_cast<uint16_t>(l);
    }
    std::vector<float> maxw(g.num_states, -INFINITY);
    for (int32_t s = 0; s < static_cast<int32_t>(g.num_states); ++s) {
      for (int32_t a = g.EmitBegin(s); a < g.EmitEnd(s); ++a)
        maxw[s] = std::max(maxw[s], g.arc_weight[a]);
    }
    auto* dd = store->Alloc<int32_t>(g.num_arcs);
    auto* dl = store->Alloc<uint16_t>(g.num_arcs);
    auto* mw = store->Alloc<float>(g.num_states);
    WFST_CUDA_CHECK(cudaMemcpy(dd, dest.data(), g.num_arcs * 4, cudaMemcpyHostToDevice));
    WFST_CUDA_CHECK(cudaMemcpy(dl, il.data(), g.num_arcs * 2, cudaMemcpyHostToDevice));
    WFST_CUDA_CHECK(cudaMemcpy(mw, maxw.data(), g.num_states * 4, cudaMemcpyHostToDevice));
    dg.arc_dest = dd;
    dg.arc_ilabel = dl;
    dg.emit_maxw = mw;
  }
  dg.row_splits = rs;
  dg.final_count = fc;
  dg.weight = w;
  return store;
}

// The caller has already made `device` current.  Keyed by the graph's address: a
// decoder borrows its graph, so the graph outlives every store built from it, and an
// address reused by a later graph finds only an expired entry.
static std::shared_ptr<const DeviceGraphStore> AcquireDeviceGraph(const GraphImage& g, int device) {
  static std::mutex mu;
  static std::map<std::pair<const GraphImage*, int>, std::weak_ptr<const DeviceGraphStore>> cache;
  std::lock_guard<std::mutex> lock(mu);
  std::weak_ptr<const DeviceGraphStore>& slot = cache[{&g, device}];
  if (std::shared_ptr<const DeviceGraphStore> live = slot.lock()) return live;
  std::shared_ptr<const DeviceGraphStore> store = UploadDeviceGraph(g);
  slot = store;
  return store;
}

// ---------------------------------------------------------------------------
struct GpuDecoder::Impl {
  // Held for the whole of every public call.  One instance owns a single stream, a
  // single log-prob staging buffer and descriptor (read in place by its captured
  // graphs), lane lengths staged through `d_T`, and host-side scratch; two callers
  // inside it at once decode against each other's inputs.  TVM-FFI releases the GIL
  // around every call, so two engine workers in one process can do exactly that.
  mutable std::mutex mu;
  Options opts;
  const GraphImage* host_graph;  // borrowed; aux lookups for word emission
  std::shared_ptr<const DeviceGraphStore> dev_graph;  // shared; outlives every use of dg
  DeviceGraph dg{};
  Workspace ws{};
  Sizes sz{};
  cudaStream_t stream = nullptr;
  std::vector<void*> allocs;
  int32_t* d_batch = nullptr;
  void* d_lp_staging = nullptr;  // [lanes, max_frames, lp_stride] fixed for graph capture
  int64_t lp_stride = 0;         // set on first DecodeBatch
  size_t lp_elem() const { return sz.lp_half ? sizeof(uint16_t) : sizeof(float); }
  std::vector<std::pair<int32_t, cudaGraphExec_t>> graph_execs;  // bucket -> exec
  std::vector<std::pair<int32_t, cudaGraphExec_t>> chunk_execs;  // streaming
  std::vector<std::pair<int32_t, cudaGraphExec_t>> steps_execs;  // interval segments
  std::vector<bool> channel_used;  // streaming lane occupancy
  int32_t lat_out_cap = 0;
  std::vector<int32_t> lat_records;  // host copy of the last batch's lattice records

  // Lazily-committed regions + host mirrors of the device-resident capacity limits.
  static constexpr int64_t kInitArenaEntries = 8LL << 20;   // 64 MiB of winners
  static constexpr int64_t kInitLatEntries = 4LL << 20;     // 64 MiB of lattice records
  static constexpr int64_t kInitLatOutRecords = 1LL << 20;  // 32 MiB of emitted arcs
  static constexpr int32_t kMaxGrowAttempts = 12;
  LazyRegion winners_mem, tok_fwd_mem, tok_bwd_mem, lat_mem, lat2_mem, lat_out_mem;
  LazyRegion staging_mem;
  int32_t arena_limit_host = 0;
  int32_t lat_limit_host = 0;
  int32_t lat_out_limit_host = 0;
  int64_t fixed_bytes = 0;           // eager cudaMalloc workspace + graph image
  int32_t arena_high_water = 0;      // max end-of-batch arena cursor observed

  // Winners-log GC (cfg.gc_interval > 0): the committed winners window is
  // [gc_lo_bytes, arena_limit_host * 8) — released behind the finalized watermark,
  // topped up `gc_headroom` entries ahead of the cursor after each segment. The host
  // accumulates each lane's finalized golden-prefix arcs (oldest -> newest) here and
  // prepends them to the device backtrack at the end of the batch.
  int64_t gc_headroom = kInitArenaEntries;
  size_t gc_lo_bytes = 0;
  std::vector<std::vector<int32_t>> gc_prefix;
  std::vector<int32_t> gc_conv_h, gc_flen_h, gc_fin_h;  // host readback scratch
  // Streaming GC: per-channel finalized prefix (arcs + the words they map to),
  // drained once per AdvanceChunk round; prepended to every partial/final backtrack.
  std::vector<std::vector<int32_t>> stream_arcs, stream_words;

  template <typename T>
  T* Alloc(int64_t count) {
    void* p = nullptr;
    WFST_CUDA_CHECK(cudaMalloc(&p, count * sizeof(T)));
    allocs.push_back(p);
    fixed_bytes += count * sizeof(T);
    return static_cast<T*>(p);
  }

  template <typename T>
  void Free(T* p, int64_t count) {
    auto it = std::find(allocs.begin(), allocs.end(), static_cast<void*>(p));
    if (it == allocs.end()) return;
    allocs.erase(it);
    cudaFree(p);
    fixed_bytes -= count * sizeof(T);
  }

  // Every size that scales with the frame count, written into `out`. Offline `frames` is
  // a capacity that GrowFrames raises; streaming it is the longest chunk. Throws before
  // writing anything.
  void FrameSizes(int32_t frames, Sizes& out) const {
    const DecoderConfig& cfg = opts.cfg;
    // One emitting arc per step plus one hop per epsilon-closure pass: on an
    // epsilon-heavy (TLG) graph a best path runs up to (1 + eps_iterations) arcs a frame,
    // and a cap of frames + 2 dropped the start of every long enough transcript.
    const int64_t hops = 1 + (host_graph->has_eps ? std::max(0, cfg.eps_iterations) : 0);
    const int64_t path = (static_cast<int64_t>(frames) + 2) * hops;
    if (frames <= 0 || path > (1LL << 30))
      throw std::runtime_error("max_frames out of the supported range");
    out.path_cap = static_cast<int32_t>(path);
    out.seg_cap = frames + 2;
    out.fin_cap = 0;
    if (cfg.gc_interval > 0) {
      // Streaming: fin_cap bounds the per-round host drain AND the device backtrack
      // tail (path_cap) — the tail spans the live window (conv lag + chunk), not one
      // chunk. Offline keeps path_cap; its GC segments always fit it.
      out.fin_cap = cfg.streaming ? std::max(out.path_cap, 4096) : out.path_cap;
      if (cfg.streaming) out.path_cap = out.fin_cap;
    }
    out.snap_frames = opts.debug_snapshots ? frames + 2 : 0;
  }

  void DropGraphs() {
    for (auto& [b, e] : graph_execs) cudaGraphExecDestroy(e);
    for (auto& [b, e] : steps_execs) cudaGraphExecDestroy(e);
    graph_execs.clear();
    steps_execs.clear();
  }

  // Offline, max_frames is where the frame-scaled buffers start, not a limit on the
  // input (it was one: a longer utterance raised "T > max_frames" at decode, after its
  // whole encoder forward). A longer batch doubles the capacity until it fits, replaces
  // those buffers, and drops every captured graph, whose kernels bake the old pointers
  // and sizes in. Whole-batch graphs stay capped at graph_frames: a batch beyond them
  // runs the segmented loop, which replays one graph per segment length.
  //
  // Every new buffer exists before anything is freed or resized, so an allocation that
  // fails leaves the decoder as it was (what it did allocate stays owned by `allocs`).
  void GrowFrames(int64_t frames) {
    int64_t cap = opts.cfg.max_frames;
    while (cap < frames) cap *= 2;
    Sizes grown = sz;
    FrameSizes(static_cast<int32_t>(std::min<int64_t>(cap, INT32_MAX)), grown);
    const int64_t L = sz.lanes;
    const int64_t q = sz.main_q;
    Workspace next = ws;
    next.arc_out = Alloc<int32_t>(L * grown.path_cap);
    if (sz.lat_cap > 0) next.lat_seg = Alloc<int2>(L * grown.seg_cap);
    if (sz.fin_cap > 0) next.fin_arcs = Alloc<int32_t>(L * grown.fin_cap);
    if (sz.snap_frames > 0) {
      next.snap = Alloc<int2>(L * grown.snap_frames * q);
      next.snap_len = Alloc<int32_t>(L * grown.snap_frames);
    }
    if (sz.fin_cap > 0) gc_fin_h.resize(L * grown.fin_cap);
    DropGraphs();
    Free(ws.arc_out, L * sz.path_cap);
    if (sz.lat_cap > 0) Free(ws.lat_seg, L * sz.seg_cap);
    if (sz.fin_cap > 0) Free(ws.fin_arcs, L * sz.fin_cap);
    if (sz.snap_frames > 0) {
      Free(ws.snap, L * sz.snap_frames * q);
      Free(ws.snap_len, L * sz.snap_frames);
    }
    ws = next;
    sz = grown;
    opts.cfg.max_frames = static_cast<int32_t>(cap);
  }

  // Commits the winners arena (and the parallel per-token score arrays in lattice mode)
  // up to `entries` and publishes the committed capacity to the device-side limit.
  void SetArenaCommit(int64_t entries) {
    winners_mem.EnsurePrefix(static_cast<size_t>(entries) * sizeof(int2));
    int64_t lim = std::min<int64_t>(
        sz.arena_cap, static_cast<int64_t>(winners_mem.committed() / sizeof(int2)));
    if (sz.lat_cap > 0) {
      tok_fwd_mem.EnsurePrefix(static_cast<size_t>(entries) * 4);
      tok_bwd_mem.EnsurePrefix(static_cast<size_t>(entries) * 4);
      lim = std::min<int64_t>(lim, static_cast<int64_t>(tok_fwd_mem.committed() / 4));
      lim = std::min<int64_t>(lim, static_cast<int64_t>(tok_bwd_mem.committed() / 4));
    }
    arena_limit_host = static_cast<int32_t>(lim);
    WFST_CUDA_CHECK(
        cudaMemcpy(ws.arena_limit, &arena_limit_host, 4, cudaMemcpyHostToDevice));
  }

  void SetLatCommit(int64_t entries) {
    lat_mem.EnsurePrefix(static_cast<size_t>(entries) * sizeof(int4));
    int64_t lim = std::min<int64_t>(
        sz.lat_cap, static_cast<int64_t>(lat_mem.committed() / sizeof(int4)));
    if (opts.cfg.lat_prune_interval > 0) {
      lat2_mem.EnsurePrefix(static_cast<size_t>(entries) * sizeof(int4));
      lim = std::min<int64_t>(lim, static_cast<int64_t>(lat2_mem.committed() / sizeof(int4)));
    }
    lat_limit_host = static_cast<int32_t>(lim);
    WFST_CUDA_CHECK(cudaMemcpy(ws.lat_limit, &lat_limit_host, 4, cudaMemcpyHostToDevice));
  }

  void SetLatOutCommit(int64_t records) {
    lat_out_mem.EnsurePrefix(static_cast<size_t>(records) * 8 * sizeof(int32_t));
    lat_out_limit_host = static_cast<int32_t>(std::min<int64_t>(
        lat_out_cap, static_cast<int64_t>(lat_out_mem.committed() / (8 * sizeof(int32_t)))));
  }

  // Doubles a region's commitment toward its full capacity; false when already there.
  bool GrowArena() {
    if (arena_limit_host >= sz.arena_cap) return false;
    SetArenaCommit(std::max<int64_t>(kInitArenaEntries,
                                     static_cast<int64_t>(arena_limit_host) * 2));
    return true;
  }
  bool GrowLat() {
    if (sz.lat_cap == 0 || lat_limit_host >= sz.lat_cap) return false;
    SetLatCommit(std::max<int64_t>(kInitLatEntries, static_cast<int64_t>(lat_limit_host) * 2));
    return true;
  }
  bool GrowLatOut(int64_t needed) {
    if (sz.lat_cap == 0 || lat_out_limit_host >= lat_out_cap) return false;
    SetLatOutCommit(std::max<int64_t>(needed, static_cast<int64_t>(lat_out_limit_host) * 2));
    return true;
  }

  // ---- Winners-log GC (cfg.gc_interval > 0, offline) -------------------------------

  // Commits the winners window [gc_lo_bytes, hi_entries * 8) and publishes hi_entries
  // as the device append limit. Lattice mode also extends the PREFIX commitment of the
  // per-token score arrays: surviving lattice records reference arbitrarily old token
  // ids, so tok_fwd/tok_bwd cannot be released below the watermark (token renumbering
  // would be required); only the winners log itself is windowed.
  void GcCommitWindow(int64_t hi_entries) {
    if (winners_mem.lazy()) {
      winners_mem.EnsureRange(gc_lo_bytes,
                              static_cast<size_t>(hi_entries) * sizeof(int2) - gc_lo_bytes);
      if (sz.lat_cap > 0) {
        tok_fwd_mem.EnsurePrefix(static_cast<size_t>(hi_entries) * 4);
        tok_bwd_mem.EnsurePrefix(static_cast<size_t>(hi_entries) * 4);
      }
      arena_limit_host = static_cast<int32_t>(hi_entries);
      WFST_CUDA_CHECK(
          cudaMemcpy(ws.arena_limit, &arena_limit_host, 4, cudaMemcpyHostToDevice));
    }
    // Eager fallback: everything is committed and arena_limit == arena_cap already.
  }

  // Start-of-attempt window reset: InitKernel rewrites the start tokens at the arena
  // base, so the window snaps back to a [0, headroom) prefix; anything mapped above it
  // from the previous batch's window is released (exact-window invariant).
  void GcAttemptBegin() {
    for (auto& p : gc_prefix) p.clear();
    gc_lo_bytes = 0;
    WFST_CUDA_CHECK(cudaMemsetAsync(ws.gc_floor, 0, sizeof(int32_t), stream));
    if (!winners_mem.lazy()) return;
    const int64_t win = std::min<int64_t>(sz.arena_cap, gc_headroom);
    winners_mem.ReleaseRange(static_cast<size_t>(win) * sizeof(int2),
                             winners_mem.reserved() - static_cast<size_t>(win) * sizeof(int2));
    GcCommitWindow(win);
  }

  // One GC round, called between segment graphs with the frontier buffers in their
  // canonical (even-parity) order: convergence find + prefix finalization on device,
  // then host-side prefix drain, chunk release below the watermark, and window top-up
  // ahead of the cursor.
  void RunWinnersGc() {
    GcStampKernel<<<(sz.lanes + 63) / 64, 64, 0, stream>>>(ws, sz);
    GcConvergeKernel<<<static_cast<unsigned>(sz.lanes), 256, 0, stream>>>(ws, sz);
    GcFinalizeKernel<<<(sz.lanes + 63) / 64, 64, 0, stream>>>(ws, sz);
    int32_t cursor = 0;
    WFST_CUDA_CHECK(cudaMemcpyAsync(gc_conv_h.data(), ws.gc_conv, sz.lanes * 4,
                                    cudaMemcpyDeviceToHost, stream));
    WFST_CUDA_CHECK(cudaMemcpyAsync(gc_flen_h.data(), ws.fin_len, sz.lanes * 4,
                                    cudaMemcpyDeviceToHost, stream));
    WFST_CUDA_CHECK(cudaMemcpyAsync(gc_fin_h.data(), ws.fin_arcs,
                                    static_cast<int64_t>(sz.lanes) * sz.fin_cap * 4,
                                    cudaMemcpyDeviceToHost, stream));
    WFST_CUDA_CHECK(cudaMemcpyAsync(&cursor, ws.arena_cursor, 4, cudaMemcpyDeviceToHost,
                                    stream));
    WFST_CUDA_CHECK(cudaStreamSynchronize(stream));

    bool abort_release = false;
    int64_t watermark = INT32_MAX;
    for (int32_t lane = 0; lane < sz.lanes; ++lane) {
      if (gc_conv_h[lane] < 0) abort_release = true;  // defensive converge abort
      else watermark = std::min<int64_t>(watermark, gc_conv_h[lane]);
      const int32_t n = std::min(gc_flen_h[lane], sz.fin_cap);
      if (n > 0) {
        const int32_t* fin = gc_fin_h.data() + static_cast<int64_t>(lane) * sz.fin_cap;
        auto& pre = gc_prefix[lane];
        pre.insert(pre.end(), std::reverse_iterator<const int32_t*>(fin + n),
                   std::reverse_iterator<const int32_t*>(fin));
      }
    }
    if (!winners_mem.lazy()) return;
    if (!abort_release) {
      if (watermark == INT32_MAX) watermark = cursor;  // every lane dead: all garbage
      const size_t chunk = winners_mem.chunk();
      const size_t wm_bytes =
          static_cast<size_t>(watermark) * sizeof(int2) / chunk * chunk;
      if (wm_bytes > gc_lo_bytes) {
        // Publish the fault-shield floor BEFORE unmapping (the stream is idle here;
        // any later walk of a stale degraded-lane pointer stops at the floor).
        const int32_t floor = static_cast<int32_t>(wm_bytes / sizeof(int2));
        WFST_CUDA_CHECK(cudaMemcpy(ws.gc_floor, &floor, 4, cudaMemcpyHostToDevice));
        winners_mem.ReleaseRange(gc_lo_bytes, wm_bytes - gc_lo_bytes);
        gc_lo_bytes = wm_bytes;
      }
    }
    const int64_t target_hi =
        std::min<int64_t>(sz.arena_cap, static_cast<int64_t>(cursor) + gc_headroom);
    if (target_hi > arena_limit_host) GcCommitWindow(target_hi);
  }

  // ---- Streaming GC (per-lane rings; one round per AdvanceChunk) --------------------

  // Kernel half: advance each live channel's ring root and stage its finalized arcs.
  // The caller folds the fin_len/fin_arcs readback into its own async batch + sync.
  void LaunchStreamGc() {
    StreamGcStampKernel<<<(sz.lanes + 63) / 64, 64, 0, stream>>>(ws, sz);
    StreamGcConvergeKernel<<<static_cast<unsigned>(sz.lanes), 256, 0, stream>>>(ws, sz);
    StreamGcFinalizeKernel<<<(sz.lanes + 63) / 64, 64, 0, stream>>>(ws, sz);
    StreamGcRebaseKernel<<<static_cast<unsigned>(sz.lanes), 256, 0, stream>>>(ws, sz);
  }

  // Host half (after the sync): unscramble each channel's phase ring — fin_len reports
  // TOTAL emits, the buffer retains the OLDEST min(total, fin_cap) — and append arcs +
  // their words to the channel's prefix (oldest -> newest).
  void DrainStreamGc() {
    const GraphImage& g = *host_graph;
    for (int32_t lane = 0; lane < sz.lanes; ++lane) {
      if (!channel_used[lane]) continue;
      const int32_t total = gc_flen_h[lane];
      if (total <= 0) continue;
      const int32_t take = std::min(total, sz.fin_cap);
      const int32_t* fin = gc_fin_h.data() + static_cast<int64_t>(lane) * sz.fin_cap;
      auto& arcs = stream_arcs[lane];
      auto& words = stream_words[lane];
      for (int32_t k = total - 1; k >= total - take; --k) {
        const int32_t a = fin[k % sz.fin_cap];
        arcs.push_back(a);
        for (int32_t j = g.aux_row_splits[a]; j < g.aux_row_splits[a + 1]; ++j)
          if (g.aux_pool[j] > 0) words.push_back(g.aux_pool[j]);
      }
    }
  }

  // n_steps frame-steps (no init). Shared by offline decode, chunk advance, and graph
  // capture; all launch configurations are capacity-sized (capture-stable). Even n_steps
  // preserves the global frontier-buffer parity (required across streaming chunks).
  // Log-prob location comes from the device-resident descriptor (SetLpDesc).
  void LaunchFrameSteps(cudaStream_t s, int32_t n_steps) {
    const DecoderConfig& cfg = opts.cfg;
    const unsigned xb = static_cast<unsigned>(ExpandBlocksFor(sz.lanes));
    Workspace w = ws;
    for (int32_t step = 0; step < n_steps; ++step) {
      ScanKernel<<<static_cast<unsigned>(sz.lanes), 1024, 0, s>>>(w, sz, dg, cfg, 0);
      LaneScanKernel<<<1, 32, 0, s>>>(w, sz);
      MaxKernel<<<xb, 256, 0, s>>>(w, sz, dg);
      ExpandKernel<<<xb, 256, 0, s>>>(w, sz, dg);
      FinalizeKernel<<<static_cast<unsigned>(sz.lanes), 1024, 0, s>>>(w, sz, dg, cfg);
      std::swap(w.tok_state[0], w.tok_state[1]);
      std::swap(w.tok_score[0], w.tok_score[1]);
      std::swap(w.tok_winner[0], w.tok_winner[1]);
      LaunchStepTail(s, w);
    }
  }

  // Post-swap step tail: epsilon-closure passes, canonical lattice persistence, and the
  // end-of-step claim cleanup (claims stay live through K3 in eps/lattice modes).
  void LaunchStepTail(cudaStream_t s, const Workspace& w) {
    const DecoderConfig& cfg = opts.cfg;
    const bool eps = dg.eps_count != nullptr;
    if (eps) {
      const unsigned xb = static_cast<unsigned>(ExpandBlocksFor(sz.lanes));
      for (int32_t it = 0; it < cfg.eps_iterations; ++it) {
        ScanKernel<<<static_cast<unsigned>(sz.lanes), 1024, 0, s>>>(w, sz, dg, cfg, 1);
        LaneScanKernel<<<1, 32, 0, s>>>(w, sz);
        MaxKernel<<<xb, 256, 0, s>>>(w, sz, dg);
        ExpandKernel<<<xb, 256, 0, s>>>(w, sz, dg);
        EpsResolveKernel<<<static_cast<unsigned>(sz.lanes), 256, 0, s>>>(w, sz, dg);
      }
    }
    if (sz.lat_cap > 0)
      LatPersistKernel<<<static_cast<unsigned>(sz.lanes), 1024, 0, s>>>(w, sz, dg);
    if (eps || sz.lat_cap > 0)
      ClearClaimsKernel<<<static_cast<unsigned>(sz.lanes), 1024, 0, s>>>(w, sz);
  }

  // Offline pass: init (+ initial epsilon closure of the start frontier, persisted as
  // lattice segment 0) + steps.
  void LaunchSteps(cudaStream_t s, int32_t last_step) {
    InitKernel<<<(sz.lanes + 255) / 256, 256, 0, s>>>(ws, sz, dg, d_T, d_batch,
                                                      opts.cfg.search_beam);
    if (dg.eps_count != nullptr || sz.lat_cap > 0) LaunchStepTail(s, ws);
    LaunchFrameSteps(s, last_step + 1);
  }

  // Points the decode kernels at a [lanes, frames, vocab] log-prob block (strides in
  // elements). One tiny H2D per decode; captured graphs read the descriptor at replay,
  // so offline batches decode the caller's tensor in place.
  LpDesc lp_desc_host{};
  void SetLpDesc(const void* base, int64_t lane_stride, int64_t frame_stride,
                 cudaStream_t s) {
    lp_desc_host = LpDesc{reinterpret_cast<unsigned long long>(base),
                          static_cast<long long>(lane_stride),
                          static_cast<long long>(frame_stride)};
    WFST_CUDA_CHECK(cudaMemcpyAsync(ws.lp_desc, &lp_desc_host, sizeof(LpDesc),
                                    cudaMemcpyHostToDevice, s));
  }

  // Streaming only: the per-channel chunk slots AdvanceChunk scatters into (offline
  // decodes read the caller's tensor in place through the descriptor).
  void EnsureStaging(int64_t vocab_stride) {
    if (d_lp_staging == nullptr) {
      lp_stride = vocab_stride;
      const size_t bytes = static_cast<size_t>(sz.lanes) * opts.cfg.max_frames *
                           vocab_stride * lp_elem();
      staging_mem.Reserve(bytes, opts.device, 1);
      staging_mem.EnsurePrefix(bytes);  // small, rewritten constantly: commit all
      d_lp_staging = staging_mem.ptr();
      SetLpDesc(d_lp_staging, static_cast<int64_t>(opts.cfg.max_frames) * lp_stride,
                lp_stride, stream);
    }
    if (vocab_stride != lp_stride)
      throw std::runtime_error("log_probs vocab stride changed between calls");
  }

  int32_t BucketFor(int32_t T_max) const {
    int32_t need = T_max + 1;  // steps 0..T_max inclusive
    int32_t b = (need <= 256) ? (need + 31) / 32 * 32 : (need + 63) / 64 * 64;
    return std::min<int32_t>(b, graph_frames + 1);
  }

  cudaGraphExec_t CaptureGraph(const std::function<void(cudaStream_t)>& body) {
    // Non-blocking: a capturing *blocking* stream makes any legacy-stream work in the
    // process an error ("would make the legacy stream depend on a capturing blocking
    // stream") -- another engine worker's encoder, a torch op, another decoder's
    // synchronous cudaMemcpy.  Nothing here needs that ordering: the body only records,
    // and the graph replays on `stream`, which is blocking.
    cudaStream_t cs = nullptr;
    WFST_CUDA_CHECK(cudaStreamCreateWithFlags(&cs, cudaStreamNonBlocking));
    WFST_CUDA_CHECK(cudaStreamBeginCapture(cs, cudaStreamCaptureModeThreadLocal));
    body(cs);
    cudaGraph_t graph = nullptr;
    WFST_CUDA_CHECK(cudaStreamEndCapture(cs, &graph));
    cudaGraphExec_t exec = nullptr;
    WFST_CUDA_CHECK(cudaGraphInstantiate(&exec, graph, 0));
    WFST_CUDA_CHECK(cudaGraphDestroy(graph));
    WFST_CUDA_CHECK(cudaStreamDestroy(cs));
    return exec;
  }

  cudaGraphExec_t GraphExecForBucket(int32_t T_max) {
    const int32_t bucket = BucketFor(T_max);
    for (auto& [b, e] : graph_execs) {
      if (b == bucket) return e;
    }
    cudaGraphExec_t exec = CaptureGraph([&](cudaStream_t cs) {
      LaunchSteps(cs, bucket - 1);
      BacktrackKernel<<<(sz.lanes + 63) / 64, 64, 0, cs>>>(ws, sz);
      HashSanitizeKernel<<<dim3(64, static_cast<unsigned>(sz.lanes)), 256, 0, cs>>>(ws, sz);
    });
    graph_execs.emplace_back(bucket, exec);
    return exec;
  }

  // Bare frame-step graphs (no init/backtrack), for the interval-pruned segment loop.
  cudaGraphExec_t StepsExec(int32_t n_steps) {
    for (auto& [b, e] : steps_execs) {
      if (b == n_steps) return e;
    }
    cudaGraphExec_t exec = CaptureGraph([&](cudaStream_t cs) {
      LaunchFrameSteps(cs, n_steps);
    });
    steps_execs.emplace_back(n_steps, exec);
    return exec;
  }

  // Streaming chunk graphs: even step counts keep the frontier-buffer parity invariant.
  cudaGraphExec_t ChunkExecForSteps(int32_t max_len) {
    const int32_t bucket =
        std::min<int32_t>((max_len + 7) / 8 * 8, opts.cfg.max_frames + (opts.cfg.max_frames & 1));
    for (auto& [b, e] : chunk_execs) {
      if (b == bucket) return e;
    }
    cudaGraphExec_t exec = CaptureGraph([&](cudaStream_t cs) {
      ChunkBeginKernel<<<(sz.lanes + 63) / 64, 64, 0, cs>>>(ws, sz, d_T);
      LaunchFrameSteps(cs, bucket);
      HashSanitizeKernel<<<dim3(64, static_cast<unsigned>(sz.lanes)), 256, 0, cs>>>(ws, sz);
    });
    chunk_execs.emplace_back(bucket, exec);
    return exec;
  }

  int32_t* d_T = nullptr;
  int32_t graph_frames = 0;  // longest batch a whole-batch graph covers (constructed
                             // max_frames; offline growth leaves it alone)

  // Construction allocates as it goes, so a throw part-way (an out-of-memory reservation,
  // a bad option found after the first cudaMalloc) must free what exists by then: the
  // destructor of an object whose constructor threw never runs.
  Impl(const GraphImage& g, const Options& o) : opts(o), host_graph(&g) {
    try {
      Init(g, o);
    } catch (...) {
      Release();
      // A failed cudaMalloc also leaves itself as the runtime's last error. The
      // exception reports it; left there, the next launch check elsewhere in the
      // process would report it as its own.
      cudaGetLastError();
      throw;
    }
  }

  void Release() {
    DropGraphs();
    for (auto& [b, e] : chunk_execs) cudaGraphExecDestroy(e);
    chunk_execs.clear();
    for (void* p : allocs) cudaFree(p);
    allocs.clear();
    if (stream != nullptr) cudaStreamDestroy(stream);
    stream = nullptr;
  }

  void Init(const GraphImage& g, const Options& o) {
    WFST_CUDA_CHECK(cudaSetDevice(o.device));
    WFST_CUDA_CHECK(cudaStreamCreate(&stream));

    const DecoderConfig& cfg = o.cfg;
    if (cfg.max_active_states <= 0 || cfg.max_active_states > (1 << 23))
      throw std::runtime_error("max_active_states out of supported range [1, 8M]");
    // Per-lane tables are int32-indexed: the hash holds >= 4 x main_q slots and the
    // candidate buffer cand_factor x main_q. Overflowing them sized a negative buffer.
    const int64_t main_q = static_cast<int64_t>(cfg.main_q_factor) * cfg.max_active_states;
    if (cfg.main_q_factor < 1 || cfg.cand_factor < 1 || main_q > (1LL << 28) ||
        main_q * cfg.cand_factor > (1LL << 30))
      throw std::runtime_error(
          "main_q_factor x max_active_states must be in [1, 2^28] and its cand_factor "
          "multiple at most 2^30");
    if (cfg.max_lanes < 1 || cfg.eps_iterations < 0 || cfg.min_active_states < 0)
      throw std::runtime_error("max_lanes must be >= 1, eps_iterations and "
                               "min_active_states >= 0");
    sz.lanes = cfg.max_lanes;
    sz.main_q = cfg.main_q_capacity();
    sz.claims_cap = 2 * sz.main_q;
    sz.cand_cap = cfg.cand_capacity();
    int32_t hc = 1;
    while (hc < 2 * sz.claims_cap) hc <<= 1;
    sz.hash_cap = hc;
    // Shared winners arena: statistical sizing (per-lane worst case is unaffordable);
    // typical usage is ~1-2M entries/lane, hard utterances borrow from the pool.
    // Pools scale with lane count so small rescue instances stay cheap.
    const int64_t want =
        static_cast<int64_t>(sz.lanes) * (cfg.max_frames + 2) * sz.main_q;
    if (cfg.arena_budget_entries < 0 || cfg.stream_log_entries < 0)
      throw std::runtime_error("arena_budget_entries / stream_log_entries must be >= 0");
    // Entry indices are int32 device-side; leave headroom for the streaming per-chunk
    // rounding below (< one chunk per lane).
    constexpr int64_t kMaxArenaEntries = 1LL << 30;
    const int64_t arena_budget =
        cfg.arena_budget_entries > 0
            ? std::min<int64_t>(cfg.arena_budget_entries, kMaxArenaEntries)
            : std::min<int64_t>(512LL << 20,
                                std::max<int64_t>(64LL << 20, (16LL << 20) * sz.lanes));
    sz.arena_cap = static_cast<int32_t>(std::min<int64_t>(want, arena_budget));
    if (cfg.lat_prune_interval < 0 || (cfg.lat_prune_interval & 1))
      throw std::runtime_error("lat_prune_interval must be even (buffer-parity invariant)");
    if (cfg.gc_interval < 0 || (cfg.gc_interval & 1))
      throw std::runtime_error("gc_interval must be even (buffer-parity invariant)");
    if (cfg.gc_interval > 0) {
      if (cfg.lattice && cfg.lat_prune_interval == 0)
        throw std::runtime_error(
            "winners-log GC in lattice mode requires lat_prune_interval > 0 (pure "
            "lattice keeps every token reachable; nothing is collectible)");
      if (g.num_arcs >= (1LL << 30))
        throw std::runtime_error("winners-log GC requires graph arc ids < 2^30");
    }
    FrameSizes(cfg.max_frames, sz);
    graph_frames = cfg.max_frames;
    // Interval mode holds only ~one window of candidates — a much smaller arena works.
    sz.lat_cap = !cfg.lattice ? 0
                 : cfg.lat_prune_interval > 0
                     ? static_cast<int32_t>(std::min<int64_t>(
                           64LL << 20, std::max<int64_t>(16LL << 20, (1LL << 20) * sz.lanes)))
                     : static_cast<int32_t>(std::min<int64_t>(
                           128LL << 20, std::max<int64_t>(32LL << 20, (4LL << 20) * sz.lanes)));
    sz.lp_half = cfg.fp16_logprobs ? 1 : 0;
    sz.stream_log_cap = 0;
    if (cfg.streaming) {
      // Per-channel slices commit at CreateStream and unmap at ReleaseStream, so each
      // slice is rounded up to whole physical mapping chunks (no chunk straddles two
      // channels; the reservation grows by < one chunk per lane).
      int64_t cap = cfg.stream_log_entries > 0
                        ? std::min<int64_t>(cfg.stream_log_entries,
                                            (1LL << 30) / sz.lanes)
                        : sz.arena_cap / sz.lanes;
      // Ids stay below two ring laps plus one round's appends (StreamGcRebaseKernel), so
      // a ring of at most 2^28 entries (2 GiB a channel) keeps them inside int32.
      cap = std::min<int64_t>(cap, 1LL << 28);
      const size_t chunk = LazyRegion::ChunkBytesFor(o.device);
      if (chunk > 0) {
        const int64_t per_chunk = static_cast<int64_t>(chunk / sizeof(int2));
        cap = (cap + per_chunk - 1) / per_chunk * per_chunk;
      }
      sz.stream_log_cap = static_cast<int32_t>(cap);
      sz.arena_cap = static_cast<int32_t>(cap * sz.lanes);
    }
    if (cfg.streaming && cfg.lattice)
      throw std::runtime_error("lattice mode is not supported with streaming (v1)");
    channel_used.assign(sz.lanes, false);

    // Graph to device: shared with every other decoder built from it on this device.
    dev_graph = AcquireDeviceGraph(g, o.device);
    dg = dev_graph->dg;
    fixed_bytes += dev_graph->bytes;

    const int64_t L = sz.lanes;
    for (int b = 0; b < 2; ++b) {
      ws.tok_state[b] = Alloc<int32_t>(L * sz.main_q);
      ws.tok_score[b] = Alloc<float>(L * sz.main_q);
      ws.tok_winner[b] = Alloc<int32_t>(L * sz.main_q);
    }
    ws.tok_emit_begin = Alloc<int32_t>(L * sz.main_q);
    ws.tok_ub = Alloc<float>(L * sz.main_q);
    ws.arc_offsets = Alloc<int32_t>(L * (sz.main_q + 1));
    ws.lane_arc_offsets = Alloc<int32_t>(L + 1);
    ws.next_claims = Alloc<int2>(L * sz.claims_cap);
    ws.cand = Alloc<int2>(L * sz.cand_cap);
    ws.hash_key = Alloc<uint32_t>(L * sz.hash_cap);
    ws.hash_payload = Alloc<unsigned long long>(L * sz.hash_cap);
    if (g.has_eps || cfg.lattice) {
      ws.hash_pos = Alloc<int32_t>(L * sz.hash_cap);
      WFST_CUDA_CHECK(cudaMemset(ws.hash_pos, 0xFF, L * sz.hash_cap * sizeof(int32_t)));
    }
    // Winners / lattice arenas are lazily-committed regions: the full capacity is
    // reserved as stable virtual addresses (captured graphs stay valid) but physical
    // memory is mapped on demand, growing between idempotent decode attempts.
    winners_mem.Reserve(static_cast<size_t>(sz.arena_cap) * sizeof(int2), o.device);
    ws.winners = static_cast<int2*>(winners_mem.ptr());
    ws.arena_cursor = Alloc<int32_t>(1);
    ws.arena_limit = Alloc<int32_t>(1);
    ws.arc_out = Alloc<int32_t>(L * sz.path_cap);
    ws.arc_out_len = Alloc<int32_t>(L);
    ws.lanes = Alloc<LaneCounters>(L);
    d_T = Alloc<int32_t>(L);
    d_batch = Alloc<int32_t>(1);
    // Always present (backtrack kernels read it unconditionally); non-zero only while
    // GC has a released prefix.
    ws.gc_floor = Alloc<int32_t>(1);
    WFST_CUDA_CHECK(cudaMemset(ws.gc_floor, 0, sizeof(int32_t)));
    ws.lp_desc = Alloc<LpDesc>(1);
    WFST_CUDA_CHECK(cudaMemset(ws.lp_desc, 0, sizeof(LpDesc)));
    if (cfg.gc_interval > 0) {
      ws.gc_conv = Alloc<int32_t>(L);
      ws.fin_arcs = Alloc<int32_t>(L * sz.fin_cap);
      ws.fin_len = Alloc<int32_t>(L);
      gc_prefix.resize(sz.lanes);
      gc_conv_h.resize(sz.lanes);
      gc_flen_h.resize(sz.lanes);
      gc_fin_h.resize(static_cast<int64_t>(sz.lanes) * sz.fin_cap);
      if (cfg.streaming) {
        stream_arcs.resize(sz.lanes);
        stream_words.resize(sz.lanes);
      }
    }
    ws.lat_limit = ws.arena_limit;  // aliased when lattice mode is off (never read)
    if (sz.lat_cap > 0) {
      ws.cand_end = Alloc<float>(L * sz.cand_cap);
      tok_fwd_mem.Reserve(static_cast<size_t>(sz.arena_cap) * 4, o.device);
      tok_bwd_mem.Reserve(static_cast<size_t>(sz.arena_cap) * 4, o.device);
      ws.tok_fwd = static_cast<float*>(tok_fwd_mem.ptr());
      ws.tok_bwd = static_cast<uint32_t*>(tok_bwd_mem.ptr());
      lat_mem.Reserve(static_cast<size_t>(sz.lat_cap) * sizeof(int4), o.device);
      ws.lat = static_cast<int4*>(lat_mem.ptr());
      ws.lat_cursor = Alloc<int32_t>(1);
      ws.lat_limit = Alloc<int32_t>(1);
      ws.lat_seg = Alloc<int2>(L * sz.path_cap);
      if (cfg.lat_prune_interval > 0) {
        lat2_mem.Reserve(static_cast<size_t>(sz.lat_cap) * sizeof(int4), o.device);
        ws.lat2 = static_cast<int4*>(lat2_mem.ptr());
        ws.lat2_cursor = Alloc<int32_t>(1);
      }
      lat_out_cap = static_cast<int32_t>(
          std::min<int64_t>(32LL << 20, std::max<int64_t>(8LL << 20, (1LL << 20) * L)));
      lat_out_mem.Reserve(static_cast<size_t>(lat_out_cap) * 8 * sizeof(int32_t), o.device);
      ws.lat_out = static_cast<int32_t*>(lat_out_mem.ptr());
      ws.lat_out_cursor = Alloc<int32_t>(1);
      ws.lat_out_len = Alloc<int32_t>(L);
    }
    // Initial physical commitment. Streaming commits nothing here: each channel's slice
    // is mapped at CreateStream and unmapped at ReleaseStream, so the footprint tracks
    // ACTIVE channels. Batch mode starts small and grows on demand. Streaming lane
    // counters must be explicitly deadened — no InitKernel runs in streaming mode, and
    // a never-created lane would otherwise carry recycled-allocation garbage into the
    // shared per-step kernels (BacktrackKernel walks any lane with status == 1).
    if (cfg.streaming) {
      arena_limit_host = sz.arena_cap;  // streaming appends bound against stream_log_cap
      WFST_CUDA_CHECK(
          cudaMemcpy(ws.arena_limit, &arena_limit_host, 4, cudaMemcpyHostToDevice));
      StreamResetKernel<<<(sz.lanes + 63) / 64, 64, 0, stream>>>(ws, sz, -1);
      WFST_CUDA_CHECK(cudaStreamSynchronize(stream));
    } else {
      SetArenaCommit(std::min<int64_t>(sz.arena_cap, kInitArenaEntries));
    }
    if (sz.lat_cap > 0) {
      SetLatCommit(std::min<int64_t>(sz.lat_cap, kInitLatEntries));
      SetLatOutCommit(std::min<int64_t>(lat_out_cap, kInitLatOutRecords));
    }
    if (sz.snap_frames > 0) {
      ws.snap = Alloc<int2>(L * sz.snap_frames * static_cast<int64_t>(sz.main_q));
      ws.snap_len = Alloc<int32_t>(L * sz.snap_frames);
    }
    WFST_CUDA_CHECK(cudaMemset(ws.hash_key, 0xFF,
                               L * sz.hash_cap * sizeof(uint32_t)));
    WFST_CUDA_CHECK(
        cudaMemset(ws.hash_payload, 0, L * sz.hash_cap * sizeof(unsigned long long)));
  }

  size_t StreamSliceBytes() const {
    return static_cast<size_t>(sz.stream_log_cap) * sizeof(int2);
  }

  ~Impl() { Release(); }
};

GpuDecoder::GpuDecoder(const GraphImage& graph, const Options& opts)
    : impl_(new Impl(graph, opts)) {}
GpuDecoder::~GpuDecoder() = default;

const std::vector<int32_t>& GpuDecoder::LastLatticeRecords() const {
  return impl_->lat_records;
}

GpuDecoder::MemStats GpuDecoder::GetMemStats() const {
  std::lock_guard<std::mutex> lock(impl_->mu);
  const Impl& im = *impl_;
  MemStats s;
  for (const LazyRegion* r : {&im.winners_mem, &im.tok_fwd_mem, &im.tok_bwd_mem,
                              &im.lat_mem, &im.lat2_mem, &im.lat_out_mem, &im.staging_mem}) {
    s.reserved_bytes += static_cast<int64_t>(r->reserved());
    s.committed_bytes += static_cast<int64_t>(r->committed());
  }
  s.fixed_bytes = im.fixed_bytes;
  s.arena_high_water = im.arena_high_water;
  return s;
}

// ---------------------------------------------------------------------------
// Streaming.

int32_t GpuDecoder::CreateStream() {
  std::lock_guard<std::mutex> lock(impl_->mu);
  Impl& im = *impl_;
  if (!im.opts.cfg.streaming) throw std::runtime_error("decoder not in streaming mode");
  WFST_CUDA_CHECK(cudaSetDevice(im.opts.device));
  for (int32_t lane = 0; lane < im.sz.lanes; ++lane) {
    if (im.channel_used[lane]) continue;
    im.channel_used[lane] = true;
    if (im.opts.cfg.gc_interval > 0) {
      im.stream_arcs[lane].clear();
      im.stream_words[lane].clear();
    }
    // Map this channel's winners slice (unmapped while the channel was closed).
    im.winners_mem.EnsureRange(static_cast<size_t>(lane) * im.StreamSliceBytes(),
                               im.StreamSliceBytes());
    StreamCreateKernel<<<(im.sz.lanes + 63) / 64, 64, 0, im.stream>>>(
        im.ws, im.sz, im.dg, lane, im.opts.cfg.search_beam);
    if (im.dg.eps_count != nullptr) {
      // Initial closure of the start frontier. Touches only this lane's state (the
      // create kernel parked every other lane), and launches no buffer swap — parity is
      // preserved. The eps phase never reads log-probs, so the descriptor is irrelevant.
      im.LaunchStepTail(im.stream, im.ws);
    }
    return lane;
  }
  return -1;
}

void GpuDecoder::ReleaseStream(int32_t channel) {
  std::lock_guard<std::mutex> lock(impl_->mu);
  Impl& im = *impl_;
  if (channel < 0 || channel >= im.sz.lanes || !im.channel_used[channel]) return;
  WFST_CUDA_CHECK(cudaSetDevice(im.opts.device));
  // Deaden the lane BEFORE unmapping its winners slice, and drain the stream so no
  // in-flight kernel still reads the slice: the shared per-step kernels gate on
  // status / frontier_size, so nothing walks the released chain afterwards.
  StreamResetKernel<<<(im.sz.lanes + 63) / 64, 64, 0, im.stream>>>(im.ws, im.sz, channel);
  WFST_CUDA_CHECK(cudaStreamSynchronize(im.stream));
  im.winners_mem.ReleaseRange(static_cast<size_t>(channel) * im.StreamSliceBytes(),
                              im.StreamSliceBytes());
  im.channel_used[channel] = false;
  if (im.opts.cfg.gc_interval > 0) {
    im.stream_arcs[channel].clear();
    im.stream_words[channel].clear();
  }
}

std::vector<GpuDecoder::StreamPartial> GpuDecoder::AdvanceChunk(
    const std::vector<int32_t>& channels, const void* d_log_probs, int64_t chunk_frames,
    int64_t vocab_stride, const std::vector<int32_t>& lens, bool want_partial) {
  std::lock_guard<std::mutex> lock(impl_->mu);
  Impl& im = *impl_;
  const Sizes& sz = im.sz;
  const DecoderConfig& cfg = im.opts.cfg;
  if (!cfg.streaming) throw std::runtime_error("decoder not in streaming mode");
  if (channels.size() != lens.size()) throw std::runtime_error("channels/lens mismatch");
  if (chunk_frames > cfg.max_frames)
    throw std::runtime_error("chunk_frames > max_frames (max chunk length)");
  if (vocab_stride < im.host_graph->vocab_size)
    throw std::runtime_error("log_probs have fewer columns than the graph's vocab_size");
  WFST_CUDA_CHECK(cudaSetDevice(im.opts.device));
  im.EnsureStaging(vocab_stride);
  const size_t elem = im.lp_elem();

  std::vector<int32_t> h_len(sz.lanes, 0);
  int32_t max_len = 0;
  for (size_t i = 0; i < channels.size(); ++i) {
    const int32_t lane = channels[i];
    if (lane < 0 || lane >= sz.lanes || !im.channel_used[lane])
      throw std::runtime_error("invalid channel");
    if (h_len[lane] != 0) throw std::runtime_error("channel listed twice");
    if (lens[i] < 0 || lens[i] > chunk_frames) throw std::runtime_error("bad chunk len");
    h_len[lane] = lens[i];
    max_len = std::max(max_len, lens[i]);
    // Stage this channel's rows into its lane slot.
    if (lens[i] > 0) {
      WFST_CUDA_CHECK(cudaMemcpyAsync(
          static_cast<char*>(im.d_lp_staging) +
              static_cast<int64_t>(lane) * cfg.max_frames * im.lp_stride * elem,
          static_cast<const char*>(d_log_probs) +
              static_cast<int64_t>(i) * chunk_frames * vocab_stride * elem,
          static_cast<int64_t>(lens[i]) * vocab_stride * elem, cudaMemcpyDeviceToDevice,
          im.stream));
    }
  }
  WFST_CUDA_CHECK(cudaMemcpyAsync(im.d_T, h_len.data(), sz.lanes * sizeof(int32_t),
                                  cudaMemcpyHostToDevice, im.stream));

  const bool gc_on = cfg.gc_interval > 0;
  if (max_len > 0) {
    if (im.opts.use_cuda_graphs && !im.opts.debug_snapshots) {
      WFST_CUDA_CHECK(cudaGraphLaunch(im.ChunkExecForSteps(max_len), im.stream));
    } else {
      const int32_t steps = (max_len + 7) / 8 * 8;  // even: parity invariant
      ChunkBeginKernel<<<(sz.lanes + 63) / 64, 64, 0, im.stream>>>(im.ws, sz, im.d_T);
      im.LaunchFrameSteps(im.stream, steps);
      HashSanitizeKernel<<<dim3(64, static_cast<unsigned>(sz.lanes)), 256, 0, im.stream>>>(
          im.ws, sz);
    }
    if (gc_on) im.LaunchStreamGc();  // outside the captured chunk graph
  }

  std::vector<StreamPartial> out(channels.size());
  if (want_partial) {
    PartialBacktrackKernel<<<static_cast<unsigned>(sz.lanes), 256, 0, im.stream>>>(
        im.ws, sz, im.d_T);
  }
  std::vector<LaneCounters> lanes(sz.lanes);
  std::vector<int32_t> arc_out(want_partial ? sz.lanes * sz.path_cap : 0);
  std::vector<int32_t> arc_len(want_partial ? sz.lanes : 0);
  WFST_CUDA_CHECK(cudaMemcpyAsync(lanes.data(), im.ws.lanes,
                                  sz.lanes * sizeof(LaneCounters), cudaMemcpyDeviceToHost,
                                  im.stream));
  if (want_partial) {
    WFST_CUDA_CHECK(cudaMemcpyAsync(arc_out.data(), im.ws.arc_out,
                                    arc_out.size() * sizeof(int32_t),
                                    cudaMemcpyDeviceToHost, im.stream));
    WFST_CUDA_CHECK(cudaMemcpyAsync(arc_len.data(), im.ws.arc_out_len,
                                    arc_len.size() * sizeof(int32_t),
                                    cudaMemcpyDeviceToHost, im.stream));
  }
  if (gc_on && max_len > 0) {
    WFST_CUDA_CHECK(cudaMemcpyAsync(im.gc_flen_h.data(), im.ws.fin_len, sz.lanes * 4,
                                    cudaMemcpyDeviceToHost, im.stream));
    WFST_CUDA_CHECK(cudaMemcpyAsync(im.gc_fin_h.data(), im.ws.fin_arcs,
                                    static_cast<int64_t>(sz.lanes) * sz.fin_cap * 4,
                                    cudaMemcpyDeviceToHost, im.stream));
  }
  WFST_CUDA_CHECK(cudaStreamSynchronize(im.stream));
  if (gc_on && max_len > 0) im.DrainStreamGc();

  const GraphImage& g = *im.host_graph;
  for (size_t i = 0; i < channels.size(); ++i) {
    const int32_t lane = channels[i];
    out[i].channel = lane;
    out[i].overflow = lanes[lane].overflow;
    if (want_partial) {
      // Full hypothesis = the GC-drained prefix words + the device tail (the tail walk
      // stops at the ring's finalized sentinel).
      if (gc_on) out[i].words = im.stream_words[lane];
      if (arc_len[lane] > 0) {
        const int32_t* path = arc_out.data() + static_cast<int64_t>(lane) * sz.path_cap;
        for (int32_t k = arc_len[lane] - 1; k >= 0; --k) {
          const int32_t a = path[k];
          for (int32_t j = g.aux_row_splits[a]; j < g.aux_row_splits[a + 1]; ++j) {
            if (g.aux_pool[j] > 0) out[i].words.push_back(g.aux_pool[j]);
          }
        }
      }
    }
  }
  return out;
}

DecodeResult GpuDecoder::FinalizeStream(int32_t channel) {
  std::lock_guard<std::mutex> lock(impl_->mu);
  Impl& im = *impl_;
  const Sizes& sz = im.sz;
  if (!im.opts.cfg.streaming) throw std::runtime_error("decoder not in streaming mode");
  if (channel < 0 || channel >= sz.lanes || !im.channel_used[channel])
    throw std::runtime_error("invalid channel");
  WFST_CUDA_CHECK(cudaSetDevice(im.opts.device));
  im.EnsureStaging(im.lp_stride == 0 ? im.host_graph->vocab_size : im.lp_stride);

  FinalizePrepKernel<<<1, 1, 0, im.stream>>>(im.ws, channel);
  // Two steps (even, parity invariant): step 1 = the final step for this channel; step 2
  // idles every lane. Other channels sit outside their chunk_end and just carry over.
  im.LaunchFrameSteps(im.stream, 2);
  BacktrackKernel<<<(sz.lanes + 63) / 64, 64, 0, im.stream>>>(im.ws, sz);

  LaneCounters lc{};
  std::vector<int32_t> path(sz.path_cap);
  int32_t plen = 0;
  WFST_CUDA_CHECK(cudaMemcpyAsync(&lc, im.ws.lanes + channel, sizeof(LaneCounters),
                                  cudaMemcpyDeviceToHost, im.stream));
  WFST_CUDA_CHECK(cudaMemcpyAsync(path.data(),
                                  im.ws.arc_out + static_cast<int64_t>(channel) * sz.path_cap,
                                  sz.path_cap * sizeof(int32_t), cudaMemcpyDeviceToHost,
                                  im.stream));
  WFST_CUDA_CHECK(cudaMemcpyAsync(&plen, im.ws.arc_out_len + channel, sizeof(int32_t),
                                  cudaMemcpyDeviceToHost, im.stream));
  WFST_CUDA_CHECK(cudaStreamSynchronize(im.stream));

  DecodeResult r;
  r.overflow = lc.overflow;
  r.ok = (lc.status == 1);
  r.reached_final = lc.reached_final != 0;
  r.score = lc.final_score;
  if (r.ok) {
    // Full path = the GC-drained golden prefix (empty without GC) + the device tail.
    if (im.opts.cfg.gc_interval > 0) r.arc_path = im.stream_arcs[channel];
    for (int32_t k = plen - 1; k >= 0; --k) r.arc_path.push_back(path[k]);
    const GraphImage& g = *im.host_graph;
    for (int32_t a : r.arc_path) {
      for (int32_t j = g.aux_row_splits[a]; j < g.aux_row_splits[a + 1]; ++j) {
        if (g.aux_pool[j] > 0) r.words.push_back(g.aux_pool[j]);
      }
    }
  }
  return r;
}

std::vector<DecodeResult> GpuDecoder::DecodeBatch(const void* d_log_probs, int64_t batch,
                                                  int64_t max_frames, int64_t vocab_stride,
                                                  const std::vector<int32_t>& frames) {
  std::lock_guard<std::mutex> lock(impl_->mu);
  Impl& im = *impl_;
  const Sizes& sz = im.sz;
  const DecoderConfig& cfg = im.opts.cfg;
  if (cfg.streaming) throw std::runtime_error("use AdvanceChunk/FinalizeStream in streaming mode");
  if (batch < 0 || batch > sz.lanes) throw std::runtime_error("batch > max_lanes");
  if (static_cast<int64_t>(frames.size()) != batch)
    throw std::runtime_error("one frame count per batch row expected");
  for (int32_t t : frames) {
    if (t < 0 || t > max_frames) throw std::runtime_error("a row's frame count is outside [0, T]");
  }
  if (vocab_stride < im.host_graph->vocab_size)
    throw std::runtime_error("log_probs have fewer columns than the graph's vocab_size");
  WFST_CUDA_CHECK(cudaSetDevice(im.opts.device));
  int32_t T_max = 0;
  for (int32_t t : frames) T_max = std::max(T_max, t);
  if (T_max > cfg.max_frames) im.GrowFrames(T_max);

  // Lane lengths + batch size to device (zero-pad unused lanes).
  std::vector<int32_t> t_host(sz.lanes, 0);
  std::copy(frames.begin(), frames.end(), t_host.begin());
  WFST_CUDA_CHECK(cudaMemcpyAsync(im.d_T, t_host.data(), sz.lanes * sizeof(int32_t),
                                  cudaMemcpyHostToDevice, im.stream));
  const int32_t batch32 = static_cast<int32_t>(batch);
  WFST_CUDA_CHECK(cudaMemcpyAsync(im.d_batch, &batch32, sizeof(int32_t),
                                  cudaMemcpyHostToDevice, im.stream));

  const bool use_graphs = im.opts.use_cuda_graphs && !im.opts.debug_snapshots;
  const bool interval_mode = cfg.lattice && cfg.lat_prune_interval > 0;
  const bool gc_on = cfg.gc_interval > 0;
  // Beyond the whole-batch graphs' range: the segmented loop, without collection.
  const bool segmented = gc_on || T_max > im.graph_frames;
  std::vector<LaneCounters> lanes(batch);
  std::vector<int32_t> arc_out(batch * sz.path_cap);
  std::vector<int32_t> arc_len(batch);
  int32_t n_lat_records = 0;
  bool lat_truncated = false;

  // Decode is idempotent (InitKernel resets all state), so an arena overflow against the
  // lazily-committed capacity is handled by growing the physical backing and re-running.
  // The device pointers never change, so captured graphs stay valid across attempts.
  for (int32_t attempt = 0;; ++attempt) {
    if (interval_mode) {
      // Segmented loop with periodic lattice-arena pruning (long-form audio).
      im.SetLpDesc(d_log_probs, max_frames * vocab_stride, vocab_stride, im.stream);
      if (gc_on) im.GcAttemptBegin();  // InitKernel rewrites the arena base
      InitKernel<<<(sz.lanes + 255) / 256, 256, 0, im.stream>>>(im.ws, sz, im.dg, im.d_T,
                                                                im.d_batch, cfg.search_beam);
      const int32_t total_steps = T_max + 1;
      const dim3 bwd_grid(64, static_cast<unsigned>(batch));
      int32_t done = 0;
      while (done < total_steps) {
        int32_t n = std::min(cfg.lat_prune_interval, ((total_steps - done) + 1) / 2 * 2);
        if (use_graphs) {
          WFST_CUDA_CHECK(cudaGraphLaunch(im.StepsExec(n), im.stream));
        } else {
          im.LaunchFrameSteps(im.stream, n);
        }
        done += n;
        if (done < total_steps) {
          WFST_CUDA_CHECK(cudaMemsetAsync(im.ws.lat2_cursor, 0, sizeof(int32_t), im.stream));
          LatInitBwdKernel<<<512, 256, 0, im.stream>>>(im.ws);
          LatSeedFrontierKernel<<<static_cast<unsigned>(batch), 1024, 0, im.stream>>>(im.ws,
                                                                                      sz);
          // Segments [0, done]: seg 0 = initial closure, seg d = frame d-1. Epsilon arcs
          // chain within a segment, so repeat each step to propagate through the chains.
          const int32_t reps = 1 + (im.dg.eps_count != nullptr ? cfg.eps_iterations : 0);
          for (int32_t seg = done; seg >= 0; --seg)
            for (int32_t r = 0; r < reps; ++r)
              LatBackwardStepKernel<<<bwd_grid, 256, 0, im.stream>>>(im.ws, sz, seg);
          LatIntervalCompactKernel<<<static_cast<unsigned>(batch), 1024, 0, im.stream>>>(
              im.ws, sz, cfg.output_beam, done + 1);
          WFST_CUDA_CHECK(cudaMemcpyAsync(
              im.ws.lat, im.ws.lat2, static_cast<int64_t>(im.lat_limit_host) * sizeof(int4),
              cudaMemcpyDeviceToDevice, im.stream));
          LatSwapBackKernel<<<1, 1, 0, im.stream>>>(im.ws);
          if (gc_on) im.RunWinnersGc();
        }
      }
      BacktrackKernel<<<(sz.lanes + 63) / 64, 64, 0, im.stream>>>(im.ws, sz);
      HashSanitizeKernel<<<dim3(64, static_cast<unsigned>(sz.lanes)), 256, 0, im.stream>>>(
          im.ws, sz);
    } else if (segmented) {
      // 1-best segmented loop: same kernels and order as the whole-batch graph, split
      // into even-step segment graphs so the winners-log GC can run from the host in
      // between (never inside a captured graph). A long batch without GC runs it too,
      // in segments rounded up to 32 steps: steps past a lane's end idle it, as a
      // whole-batch graph's bucket padding does, and the segment graphs stay few.
      im.SetLpDesc(d_log_probs, max_frames * vocab_stride, vocab_stride, im.stream);
      if (gc_on) im.GcAttemptBegin();
      InitKernel<<<(sz.lanes + 255) / 256, 256, 0, im.stream>>>(im.ws, sz, im.dg, im.d_T,
                                                                im.d_batch, cfg.search_beam);
      if (im.dg.eps_count != nullptr) im.LaunchStepTail(im.stream, im.ws);
      const int32_t total_steps = T_max + 1;
      int32_t done = 0;
      while (done < total_steps) {
        const int32_t left = total_steps - done;
        const int32_t n = gc_on ? std::min(cfg.gc_interval, (left + 1) / 2 * 2)
                                : std::min(kLongSegmentSteps, (left + 31) / 32 * 32);
        if (use_graphs) {
          WFST_CUDA_CHECK(cudaGraphLaunch(im.StepsExec(n), im.stream));
        } else {
          im.LaunchFrameSteps(im.stream, n);
        }
        done += n;
        if (gc_on && done < total_steps) im.RunWinnersGc();
      }
      BacktrackKernel<<<(sz.lanes + 63) / 64, 64, 0, im.stream>>>(im.ws, sz);
      HashSanitizeKernel<<<dim3(64, static_cast<unsigned>(sz.lanes)), 256, 0, im.stream>>>(
          im.ws, sz);
    } else if (use_graphs) {
      // The captured graph reads the caller's tensor in place via the descriptor —
      // one 24 B H2D replaces the old staging reservation + per-lane copies.
      im.SetLpDesc(d_log_probs, max_frames * vocab_stride, vocab_stride, im.stream);
      WFST_CUDA_CHECK(cudaGraphLaunch(im.GraphExecForBucket(T_max), im.stream));
    } else {
      im.SetLpDesc(d_log_probs, max_frames * vocab_stride, vocab_stride, im.stream);
      im.LaunchSteps(im.stream, T_max);
      BacktrackKernel<<<(sz.lanes + 63) / 64, 64, 0, im.stream>>>(im.ws, sz);
      HashSanitizeKernel<<<dim3(64, static_cast<unsigned>(sz.lanes)), 256, 0, im.stream>>>(
          im.ws, sz);
    }

    if (cfg.lattice) {
      // Backward output-beam prune + arc emission (eager; not latency-critical).
      LatInitBwdKernel<<<512, 256, 0, im.stream>>>(im.ws);
      LatSeedKernel<<<(sz.lanes + 63) / 64, 64, 0, im.stream>>>(im.ws, sz);
      const dim3 bwd_grid(64, static_cast<unsigned>(batch));
      const int32_t reps = 1 + (im.dg.eps_count != nullptr ? cfg.eps_iterations : 0);
      for (int32_t seg = T_max + 1; seg >= 0; --seg)
        for (int32_t r = 0; r < reps; ++r)
          LatBackwardStepKernel<<<bwd_grid, 256, 0, im.stream>>>(im.ws, sz, seg);
      LatEmitKernel<<<static_cast<unsigned>(batch), 1024, 0, im.stream>>>(
          im.ws, sz, im.dg, cfg.output_beam, im.lat_out_limit_host);
    }
    int32_t cursor_end = 0;
    WFST_CUDA_CHECK(cudaMemcpyAsync(lanes.data(), im.ws.lanes, batch * sizeof(LaneCounters),
                                    cudaMemcpyDeviceToHost, im.stream));
    WFST_CUDA_CHECK(cudaMemcpyAsync(arc_out.data(), im.ws.arc_out,
                                    batch * sz.path_cap * sizeof(int32_t),
                                    cudaMemcpyDeviceToHost, im.stream));
    WFST_CUDA_CHECK(cudaMemcpyAsync(arc_len.data(), im.ws.arc_out_len,
                                    batch * sizeof(int32_t), cudaMemcpyDeviceToHost,
                                    im.stream));
    WFST_CUDA_CHECK(cudaMemcpyAsync(&cursor_end, im.ws.arena_cursor, sizeof(int32_t),
                                    cudaMemcpyDeviceToHost, im.stream));
    n_lat_records = 0;
    if (cfg.lattice) {
      WFST_CUDA_CHECK(cudaMemcpyAsync(&n_lat_records, im.ws.lat_out_cursor, sizeof(int32_t),
                                      cudaMemcpyDeviceToHost, im.stream));
    }
    WFST_CUDA_CHECK(cudaStreamSynchronize(im.stream));
    im.arena_high_water = std::max(im.arena_high_water, cursor_end);

    bool arena_ovf = false;
    for (int64_t b = 0; b < batch; ++b) arena_ovf |= (lanes[b].overflow & kOverflowArena) != 0;
    lat_truncated = cfg.lattice && n_lat_records > im.lat_out_limit_host;
    if ((!arena_ovf && !lat_truncated) || attempt >= Impl::kMaxGrowAttempts) break;
    bool grew = false;
    if (arena_ovf) {
      if (gc_on) {
        // A segment outran the committed window: widen the headroom and re-run (the
        // whole decode is idempotent; GcAttemptBegin resets the window and prefixes).
        if (im.winners_mem.lazy() && im.gc_headroom < sz.arena_cap) {
          im.gc_headroom = std::min<int64_t>(sz.arena_cap, im.gc_headroom * 2);
          grew = true;
        }
      } else {
        grew |= im.GrowArena();
      }
      grew |= im.GrowLat();
    }
    if (lat_truncated) grew |= im.GrowLatOut(n_lat_records);
    if (!grew) break;  // at full reserved capacity: report overflow as before
  }

  if (cfg.lattice) {
    lat_truncated = n_lat_records > im.lat_out_limit_host;
    n_lat_records = std::min(n_lat_records, im.lat_out_limit_host);
    im.lat_records.resize(static_cast<int64_t>(n_lat_records) * 8);
    if (n_lat_records > 0) {
      WFST_CUDA_CHECK(cudaMemcpy(im.lat_records.data(), im.ws.lat_out,
                                 static_cast<int64_t>(n_lat_records) * 8 * sizeof(int32_t),
                                 cudaMemcpyDeviceToHost));
    }
  }

  std::vector<DecodeResult> results(batch);
  const GraphImage& g = *im.host_graph;
  for (int64_t b = 0; b < batch; ++b) {
    DecodeResult& r = results[b];
    const LaneCounters& lc = lanes[b];
    r.overflow = lc.overflow | (lat_truncated ? kOverflowArena : 0u);
    r.ok = (lc.status == 1);
    r.reached_final = lc.reached_final != 0;
    r.score = lc.final_score;
    if (!r.ok) continue;
    // Full path = the GC-finalized golden prefix (host-side, oldest -> newest; empty
    // without GC) + the device backtrack tail (reversed newest -> oldest).
    const int32_t* path = arc_out.data() + b * sz.path_cap;
    if (gc_on) r.arc_path = im.gc_prefix[b];
    r.arc_path.insert(r.arc_path.end(),
                      std::reverse_iterator<const int32_t*>(path + arc_len[b]),
                      std::reverse_iterator<const int32_t*>(path));
    for (int32_t a : r.arc_path) {
      for (int32_t j = g.aux_row_splits[a]; j < g.aux_row_splits[a + 1]; ++j) {
        if (g.aux_pool[j] > 0) r.words.push_back(g.aux_pool[j]);
      }
    }
  }

  if (im.opts.debug_snapshots) {
    std::vector<int32_t> snap_len(sz.snap_frames);
    std::vector<int2> snap_row(sz.main_q);
    for (int64_t b = 0; b < batch; ++b) {
      const int32_t T = frames[b];
      results[b].snapshots.resize(T + 2);
      WFST_CUDA_CHECK(cudaMemcpy(snap_len.data(), im.ws.snap_len + b * sz.snap_frames,
                                 sz.snap_frames * 4, cudaMemcpyDeviceToHost));
      for (int32_t f = 0; f <= T + 1 && f < sz.snap_frames; ++f) {
        const int32_t n = std::min(snap_len[f], sz.main_q);
        WFST_CUDA_CHECK(cudaMemcpy(
            snap_row.data(),
            im.ws.snap + (b * static_cast<int64_t>(sz.snap_frames) + f) * sz.main_q,
            static_cast<int64_t>(n) * sizeof(int2), cudaMemcpyDeviceToHost));
        auto& frame = results[b].snapshots[f];
        frame.reserve(n);
        for (int32_t i = 0; i < n; ++i) {
          float s;
          std::memcpy(&s, &snap_row[i].y, 4);
          frame.push_back({snap_row[i].x, s});
        }
        std::sort(frame.begin(), frame.end());
      }
    }
  }

  return results;
}

}  // namespace oasr::wfst
