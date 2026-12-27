// SPDX-License-Identifier: Apache-2.0
// Dedicated SM120 (RTX 5090, 170 SMs, 1,792 GB/s HBM, 96 MiB L2, sm_120a)
// Wave B7.1 Hybrid Per-Row Top-K (Decode & Prefill) for Sparse MLA Indexer
// (Mistral 5 NemoChonk-Nano-95B-A7B).
//
// Two specialized zero-spill SM120 engines:
//   1. FP16-Bin11 Radix + Adaptive Single-Kernel Split-K (`24.1 KiB` SMEM,
//      decode + small/medium/small-M prefill + arbitrary topk > 2048):
//       * Monotone hardware `cvt.rn.f16x2.f32` (`F2FP`) 11-bit coarse binning
//         (2048 bins: 1 sign + 5 exp + 5 mantissa bits = 8x finer resolution
//         than FP32 top-11 bits; cuts pivot-bin tie count 8x so eq1 << 2000
//         up to L=524K!).
//       * Fast path (L <= topk): vectorized fill [0..L-1, -1..topk-1].
//       * Register-cached 1-Pass path (topk < L <= 4096): loads <= 8 floats per
//         thread ONCE into registers, 1-way 2048-bin FP16 histogram, filters
//         straight from registers -> ZERO Pass-2 GMEM reads!
//       * Medium L (4096 < L < 81920): 1 CTA/row, 2-pass FP16-bin11 (L2-hit
//         Pass 2 + SMEM finish with constant-digit skip), ZERO scratch!
//       * Long L (L >= 81920, decode & small-M prefill): single-kernel
//         deadlock-free Adaptive Split-K (`grid = (num_rows, max_chunks)`).
//         Runtime per-row `active_chunks` (zero host sync, CUDA-graph & 24-SM
//         GreenCtx safe): L < 81920 exits extra CTAs in 1 instruction with zero
//         scratch traffic; L >= 81920 splits [0, L) across active_chunks CTAs
//         (each running 2-pass FP16-bin11 on its L2-hot 16K..65K chunk),
//         publishes via PTX `atom.add.acq_rel.gpu.s32`, and the last CTA merges
//         `active_chunks * topk` L2-hot candidates via coherent `__ldcg` loads!
//   2. 4x-Unrolled 1-Pass Threshold-Pruned Streaming (`45.2 KiB` SMEM, ZERO
//      global workspace, large-M long prefill num_cols >= 65536 && M >= 128 &&
//      topk <= 2048):
//       * Bootstraps s_top[0..topk-1] from [0, topk/2) U [L - rem_k, L)
//         (captures both attention sinks & recency tokens).
//       * Streams middle backward in 4x-unrolled float4 (8,192 floats/step,
//         4x HBM MLP!) with zero-overflow rollback -> 1.0x HBM pass!
//       * Fast FP16-bin10 (`1024`-bin, 1-pass) + 32-bit tie-exact SMEM merger
//         with in-place `s_free_slot` compaction (zero extra buffer).
//
// Safety invariants:
//   - 100% IEEE-754 bit-exact total order:
//       NaN (0u) < -inf (0x007FFFFFu) < finite neg < -0.0 == +0.0 (0x80000000u)
//       < finite pos < +inf (0xFF800000u).
//   - Zero `__restrict__` on any `__shared__` pointer; `volatile` on all
//     cross-thread SMEM communication scalars to prevent NVVM load hoisting
//     across bar.sync.
//   - 0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads on sm_120a.
//   - 100% CUDA-graph capture & replay safe, 24-SM GreenCtx safe, Level-2
//     sleep/wake safe.
//
// Pybind exports (TORCH_EXTENSION_NAME, compiled as _flan_topk_per_row_C):
//   1. top_k_per_row_decode_sm120(logits, seq_lens, next_n, indices, topk) -> None
//   2. top_k_per_row_prefill_sm120(logits, row_starts, row_ends, indices, topk) -> None

#include <cuda_runtime.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <torch/extension.h>

#include <algorithm>
#include <climits>
#include <cstdint>
#include <mutex>

namespace flan_topk_per_row {

static constexpr int kThreads = 512;
static constexpr int kWarps = kThreads / 32;  // 16

// Engine 1 (FP16-bin11 radix + Adaptive Split-K) constants
static constexpr int kBins11 = 2048;
static constexpr int kBins10 = 1024;
static constexpr int kCandCap = 2000;
static constexpr int kRegFastMaxL = 8 * kThreads;  // 4096 floats (8/thread)

static constexpr int kSplitMinL = 81920;         // single-CTA for L < 80K
static constexpr int kSplitTargetChunk = 16384;  // target chunk size for Split-K (halves Stage-2 merge)

// Engine 2 (1-pass streaming large-M long prefill) constants
static constexpr int kStreamMaxTopK = 2048;
static constexpr int kStreamStageCap = 3072;
static constexpr int kStreamSubStep = 4 * kThreads;       // 2048 floats
static constexpr int kStreamFlushThresh =
    kStreamStageCap - kStreamSubStep;                     // 1024

// ============================================================================
// Common Device Primitives
// ============================================================================

__device__ __forceinline__ uint32_t get_lanemask_lt() {
  uint32_t m;
  asm("mov.u32 %0, %%lanemask_lt;" : "=r"(m));
  return m;
}

__device__ __forceinline__ int atomic_add_acq_rel_gpu(int* addr, int val) {
  int old;
  asm volatile("atom.add.acq_rel.gpu.s32 %0, [%1], %2;"
               : "=r"(old)
               : "l"(addr), "r"(val)
               : "memory");
  return old;
}

__device__ __forceinline__ void store_release_gpu_s32(int* addr, int val) {
  asm volatile("st.release.gpu.s32 [%0], %1;" :: "l"(addr), "r"(val) : "memory");
}

// Monotone order-preserving mapping of all 2^32 IEEE-754 float32 bit patterns:
//   NaN        -> 0x00000000u  (strictly below -inf)
//   -inf       -> 0x007FFFFFu
//   -FLT_MAX   -> 0x00800000u
//   -0.0 / +0.0-> 0x80000000u  (identical key)
//   +FLT_MAX   -> 0xFF7FFFFFu
//   +inf       -> 0xFF800000u
__device__ __forceinline__ uint32_t float_to_ordered_u32(float f) {
  uint32_t u = __float_as_uint(f);
  const bool is_nan = (u & 0x7FFFFFFFu) > 0x7F800000u;
  u = (u == 0x80000000u) ? 0u : u;
  const uint32_t mask =
      static_cast<uint32_t>(static_cast<int32_t>(u) >> 31) | 0x80000000u;
  return is_nan ? 0u : (u ^ mask);
}

// Inverse mapping for non-NaN ordered_u32 (ord != 0u).
__device__ __forceinline__ float ordered_u32_to_float(uint32_t ord) {
  const uint32_t mask = (ord & 0x80000000u) ? 0x80000000u : 0xFFFFFFFFu;
  return __uint_as_float(ord ^ mask);
}

// Inverse mapping preserving NaN (ord == 0u -> canonical qNaN 0x7FC00000u).
__device__ __forceinline__ float ordered_u32_to_float_nan_safe(uint32_t ord) {
  if (ord == 0u) return __uint_as_float(0x7FC00000u);
  return ordered_u32_to_float(ord);
}

// Monotone 16-bit FP16 ordered key in [0, 0xFC00]:
//   NaN -> 0, [-inf,-65520] -> 0x03FF, -0/+0 -> 0x8000, [+65520,+inf] -> 0xFC00.
__device__ __forceinline__ uint32_t half_bits_to_ordered_u16(uint32_t h) {
  const bool is_nan = (h & 0x7FFFu) > 0x7C00u;
  h = (h == 0x8000u) ? 0u : h;
  const uint32_t mask = (h & 0x8000u) ? 0xFFFFu : 0x8000u;
  return is_nan ? 0u : (h ^ mask);
}

__device__ __forceinline__ uint32_t float_to_bin11(float f) {
  uint16_t h;
  asm("cvt.rn.f16.f32 %0, %1;" : "=h"(h) : "f"(f));
  return half_bits_to_ordered_u16(static_cast<uint32_t>(h)) >> 5;
}

// Vectorized 2x float32 -> 2x FP16 bin11 via single hardware F2FP instruction!
__device__ __forceinline__ void float2_to_bin11(
    float f0, float f1, uint32_t& b0, uint32_t& b1) {
  uint32_t packed;
  asm("cvt.rn.f16x2.f32 %0, %2, %1;" : "=r"(packed) : "f"(f0), "f"(f1));
  b0 = half_bits_to_ordered_u16(packed & 0xFFFFu) >> 5;
  b1 = half_bits_to_ordered_u16(packed >> 16) >> 5;
}

// Ordered u32 -> 10-bit FP16 bin [0, 1023] (for fast 1-pass SMEM merger).
__device__ __forceinline__ uint32_t ordered_u32_to_bin10(uint32_t ord) {
  if (ord == 0u) return 0u;
  const float f = ordered_u32_to_float(ord);
  uint16_t h;
  asm("cvt.rn.f16.f32 %0, %1;" : "=h"(h) : "f"(f));
  return half_bits_to_ordered_u16(static_cast<uint32_t>(h)) >> 6;
}

// Conservative exact lower-bound float32 for FP16 bin11 `pivot1` (pivot1 >= 32):
// Guaranteed: for EVERY float f, float_to_bin11(f) >= pivot1  ==>  f > lo_f!
// (NaN fails `f > lo_f` cleanly; when pivot1 < 32, caller disables fast reject.)
__device__ __forceinline__ float bin11_safe_lower_f32(uint32_t pivot1) {
  // Largest ordered_u16 strictly below bin `pivot1`:
  // Special case pivot1 == 1024 (±0.0 bin): 0x7FFF is -0.0 (which maps to 1024),
  // so the largest ordered_u16 in bin 1023 is 0x7FFE (-half_min_subnormal).
  const uint32_t ord16_below =
      (pivot1 == 1024u) ? 0x7FFEu : ((pivot1 << 5) - 1u);
  const uint32_t mask = (ord16_below & 0x8000u) ? 0x8000u : 0xFFFFu;
  const uint16_t h = static_cast<uint16_t>(ord16_below ^ mask);
  float f;
  asm("cvt.f32.f16 %0, %1;" : "=f"(f) : "h"(h));
  return f;
}

template <bool kCoherent>
__device__ __forceinline__ float load_f32(const float* ptr) {
  if constexpr (kCoherent) {
    // Coherent normal global load (L1 invalidated by atom.add.acq_rel.gpu,
    // so Pass 1 reads coherent L2 and Pass 2 hits L1!).
    return *ptr;
  } else {
    return __ldg(ptr);
  }
}

template <bool kCoherent>
__device__ __forceinline__ float4 load_f32x4(const float4* ptr) {
  if constexpr (kCoherent) {
    return *ptr;
  } else {
    return __ldg(ptr);
  }
}

__device__ __forceinline__ uint32_t warp_read_volatile(const uint32_t* ptr) {
  uint32_t val = *reinterpret_cast<const volatile uint32_t*>(ptr);
  return __shfl_sync(0xFFFFFFFFu, val, 0);
}

__device__ __forceinline__ void fill_short_row(
    int32_t* __restrict__ out_row, int L, int topk, int tid) {
  for (int i = tid; i < topk; i += kThreads) {
    out_row[i] = (i < L) ? i : -1;
  }
}

template <int kCount>
__device__ __forceinline__ void zero_smem_u32(uint32_t* dst, int tid) {
  static_assert(kCount % kThreads == 0);
#pragma unroll
  for (int i = 0; i < kCount; i += kThreads) {
    dst[i + tid] = 0u;
  }
}

// Block-wide reductions via volatile SMEM (trailing __syncthreads() makes
// back-to-back calls reusing s_warp_buf 100% race-free!).
__device__ __forceinline__ uint32_t block_reduce_min_u32(
    uint32_t val,
    volatile uint32_t* s_warp_buf,
    int lane,
    int warp_id) {
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    val = min(val, __shfl_down_sync(0xFFFFFFFFu, val, off));
  }
  if (lane == 0) s_warp_buf[warp_id] = val;
  __syncthreads();
  if (warp_id == 0) {
    uint32_t v = (lane < kWarps) ? s_warp_buf[lane] : 0xFFFFFFFFu;
#pragma unroll
    for (int off = kWarps / 2; off > 0; off >>= 1) {
      v = min(v, __shfl_down_sync(0xFFFFFFFFu, v, off));
    }
    if (lane == 0) s_warp_buf[0] = v;
  }
  __syncthreads();
  const uint32_t res = s_warp_buf[0];
  __syncthreads();
  return res;
}

__device__ __forceinline__ uint32_t block_reduce_or_u32(
    uint32_t val,
    volatile uint32_t* s_warp_buf,
    int lane,
    int warp_id) {
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    val |= __shfl_down_sync(0xFFFFFFFFu, val, off);
  }
  if (lane == 0) s_warp_buf[warp_id] = val;
  __syncthreads();
  if (warp_id == 0) {
    uint32_t v = (lane < kWarps) ? s_warp_buf[lane] : 0u;
#pragma unroll
    for (int off = kWarps / 2; off > 0; off >>= 1) {
      v |= __shfl_down_sync(0xFFFFFFFFu, v, off);
    }
    if (lane == 0) s_warp_buf[0] = v;
  }
  __syncthreads();
  const uint32_t res = s_warp_buf[0];
  __syncthreads();
  return res;
}

// ============================================================================
// Output Sink Abstraction (supports Direct out_row, Stage-1 Split-K (val+idx),
// and Stage-2 Split-K indirect orig_idx lookup!)
// ============================================================================
struct DirectOutSink {
  int32_t* __restrict__ out_row;
  __device__ __forceinline__ void write(
      uint32_t pos, float /*val*/, int32_t col) const {
    out_row[pos] = col;
  }
};

struct SplitKStage1Sink {
  float* __restrict__ ws_vals;
  int32_t* __restrict__ ws_idxs;
  int32_t col_offset;
  __device__ __forceinline__ void write(
      uint32_t pos, float val, int32_t local_col) const {
    ws_vals[pos] = val;
    ws_idxs[pos] = col_offset + local_col;
  }
};

struct SplitKStage2Sink {
  int32_t* __restrict__ out_row;
  const int32_t* __restrict__ ws_idxs;
  __device__ __forceinline__ void write(
      uint32_t pos, float /*val*/, int32_t local_col) const {
    out_row[pos] = ws_idxs[local_col];
  }
};

// Coalesced warp-ballot emission to any Sink.
template <typename Sink>
__device__ __forceinline__ void emit_mask_warp(
    const Sink& sink,
    uint32_t* s_out_cnt,
    float val,
    int32_t col,
    bool pred,
    uint32_t mask,
    int lane,
    uint32_t lane_lt_mask) {
  const int leader = __ffs(mask) - 1;
  uint32_t base = 0u;
  if (lane == leader) {
    base = atomicAdd(s_out_cnt, static_cast<uint32_t>(__popc(mask)));
  }
  base = __shfl_sync(0xFFFFFFFFu, base, leader);
  if (pred) {
    const uint32_t rank = static_cast<uint32_t>(__popc(mask & lane_lt_mask));
    sink.write(base + rank, val, col);
  }
}

template <typename Sink>
__device__ __forceinline__ void emit_pred_warp(
    const Sink& sink,
    uint32_t* s_out_cnt,
    float val,
    int32_t col,
    bool pred,
    int lane,
    uint32_t lane_lt_mask) {
  const uint32_t mask = __ballot_sync(0xFFFFFFFFu, pred);
  if (mask != 0u) {
    emit_mask_warp(sink, s_out_cnt, val, col, pred, mask, lane, lane_lt_mask);
  }
}

template <typename Sink>
__device__ __forceinline__ void emit_eq_warp(
    const Sink& sink,
    uint32_t* s_out_cnt,
    uint32_t* s_eq_taken,
    uint32_t rem_eq,
    float val,
    int32_t col,
    bool pred,
    int lane,
    uint32_t lane_lt_mask) {
  const uint32_t mask = __ballot_sync(0xFFFFFFFFu, pred);
  if (mask == 0u) return;
  const uint32_t cnt = static_cast<uint32_t>(__popc(mask));
  const int leader = __ffs(mask) - 1;
  uint32_t base_ticket = 0u;
  if (lane == leader) {
    base_ticket = atomicAdd(s_eq_taken, cnt);
  }
  base_ticket = __shfl_sync(0xFFFFFFFFu, base_ticket, leader);
  if (base_ticket >= rem_eq) return;
  const uint32_t take = min(cnt, rem_eq - base_ticket);
  uint32_t base_out = 0u;
  if (lane == leader) {
    base_out = atomicAdd(s_out_cnt, take);
  }
  base_out = __shfl_sync(0xFFFFFFFFu, base_out, leader);
  if (pred) {
    const uint32_t rank = static_cast<uint32_t>(__popc(mask & lane_lt_mask));
    if (rank < take) {
      sink.write(base_out + rank, val, col);
    }
  }
}

// ============================================================================
// Descending suffix-sum pivot finder (2048-bin 1-way/3-way, 1024-bin 1-way)
// ============================================================================
template <int kBins, int kReps = 1>
__device__ __forceinline__ void find_pivot_bin(
    const uint32_t* s_hist,
    volatile uint32_t* s_warp_sums,
    uint32_t rem,
    int tid,
    int lane,
    int warp_id,
    volatile uint32_t* s_pivot_bin,
    volatile uint32_t* s_gt_count,
    volatile uint32_t* s_eq_count,
    uint32_t& out_pivot,
    uint32_t& out_gt,
    uint32_t& out_eq) {
  static_assert(kBins == kBins11 || kBins == kBins10);
  static_assert(
      kReps == 1 || ((kReps == 2 || kReps == 3) && kBins == kBins11));

  if constexpr (kBins == kBins11) {
    const int d0 = tid << 2;
    const uint32_t b0 = static_cast<uint32_t>((kBins - 1) - (d0 + 0));
    const uint32_t b1 = static_cast<uint32_t>((kBins - 1) - (d0 + 1));
    const uint32_t b2 = static_cast<uint32_t>((kBins - 1) - (d0 + 2));
    const uint32_t b3 = static_cast<uint32_t>((kBins - 1) - (d0 + 3));

    uint32_t c0, c1, c2, c3;
    if constexpr (kReps == 3) {
      c0 = s_hist[b0] + s_hist[kBins11 + (b0 ^ 11u)] +
           s_hist[2 * kBins11 + (b0 ^ 22u)];
      c1 = s_hist[b1] + s_hist[kBins11 + (b1 ^ 11u)] +
           s_hist[2 * kBins11 + (b1 ^ 22u)];
      c2 = s_hist[b2] + s_hist[kBins11 + (b2 ^ 11u)] +
           s_hist[2 * kBins11 + (b2 ^ 22u)];
      c3 = s_hist[b3] + s_hist[kBins11 + (b3 ^ 11u)] +
           s_hist[2 * kBins11 + (b3 ^ 22u)];
    } else if constexpr (kReps == 2) {
      c0 = s_hist[b0] + s_hist[kBins11 + (b0 ^ 11u)];
      c1 = s_hist[b1] + s_hist[kBins11 + (b1 ^ 11u)];
      c2 = s_hist[b2] + s_hist[kBins11 + (b2 ^ 11u)];
      c3 = s_hist[b3] + s_hist[kBins11 + (b3 ^ 11u)];
    } else {
      c0 = s_hist[b0];
      c1 = s_hist[b1];
      c2 = s_hist[b2];
      c3 = s_hist[b3];
    }

    const uint32_t p0 = c0;
    const uint32_t p1 = p0 + c1;
    const uint32_t p2 = p1 + c2;
    const uint32_t p3 = p2 + c3;

    uint32_t winc = p3;
#pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
      const uint32_t n = __shfl_up_sync(0xFFFFFFFFu, winc, off);
      if (lane >= off) winc += n;
    }
    const uint32_t wexc = winc - p3;
    if (lane == 31) s_warp_sums[warp_id] = winc;
    if (tid == 0) {
      *s_pivot_bin = 0u;
      *s_gt_count = 0u;
      *s_eq_count = 0u;
    }
    __syncthreads();

    if (warp_id == 0) {
      uint32_t v = (lane < kWarps) ? s_warp_sums[lane] : 0u;
      const uint32_t orig = v;
#pragma unroll
      for (int off = 1; off < kWarps; off <<= 1) {
        const uint32_t n = __shfl_up_sync(0xFFFFFFFFu, v, off);
        if (lane >= off) v += n;
      }
      if (lane < kWarps) s_warp_sums[lane] = v - orig;
    }
    __syncthreads();

    const uint32_t base = s_warp_sums[warp_id] + wexc;
    const uint32_t g0 = base;
    const uint32_t g1 = base + p0;
    const uint32_t g2 = base + p1;
    const uint32_t g3 = base + p2;
    const uint32_t g4 = base + p3;

    if (g0 < rem && rem <= g1) {
      *s_pivot_bin = b0;
      *s_gt_count = g0;
      *s_eq_count = c0;
    } else if (g1 < rem && rem <= g2) {
      *s_pivot_bin = b1;
      *s_gt_count = g1;
      *s_eq_count = c1;
    } else if (g2 < rem && rem <= g3) {
      *s_pivot_bin = b2;
      *s_gt_count = g2;
      *s_eq_count = c2;
    } else if (g3 < rem && rem <= g4) {
      *s_pivot_bin = b3;
      *s_gt_count = g3;
      *s_eq_count = c3;
    }
    __syncthreads();
  } else {
    const int d0 = tid << 1;
    const uint32_t b0 = static_cast<uint32_t>((kBins - 1) - (d0 + 0));
    const uint32_t b1 = static_cast<uint32_t>((kBins - 1) - (d0 + 1));

    const uint32_t c0 = s_hist[b0];
    const uint32_t c1 = s_hist[b1];

    const uint32_t p0 = c0;
    const uint32_t p1 = p0 + c1;

    uint32_t winc = p1;
#pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
      const uint32_t n = __shfl_up_sync(0xFFFFFFFFu, winc, off);
      if (lane >= off) winc += n;
    }
    const uint32_t wexc = winc - p1;
    if (lane == 31) s_warp_sums[warp_id] = winc;
    if (tid == 0) {
      *s_pivot_bin = 0u;
      *s_gt_count = 0u;
      *s_eq_count = 0u;
    }
    __syncthreads();

    if (warp_id == 0) {
      uint32_t v = (lane < kWarps) ? s_warp_sums[lane] : 0u;
      const uint32_t orig = v;
#pragma unroll
      for (int off = 1; off < kWarps; off <<= 1) {
        const uint32_t n = __shfl_up_sync(0xFFFFFFFFu, v, off);
        if (lane >= off) v += n;
      }
      if (lane < kWarps) s_warp_sums[lane] = v - orig;
    }
    __syncthreads();

    const uint32_t base = s_warp_sums[warp_id] + wexc;
    const uint32_t g0 = base;
    const uint32_t g1 = base + p0;
    const uint32_t g2 = base + p1;

    if (g0 < rem && rem <= g1) {
      *s_pivot_bin = b0;
      *s_gt_count = g0;
      *s_eq_count = c0;
    } else if (g1 < rem && rem <= g2) {
      *s_pivot_bin = b1;
      *s_gt_count = g1;
      *s_eq_count = c1;
    }
    __syncthreads();
  }

  out_pivot = *s_pivot_bin;
  out_gt = *s_gt_count;
  out_eq = *s_eq_count;
  __syncthreads();
}

// ============================================================================
// Engine 1: FP16-Bin11 2-Pass Radix (with 1-Pass Register-Cached Fast Path for
// L <= 4096) + Adaptive Single-Kernel Split-K (`24.1 KiB` SMEM)
// ============================================================================
struct RadixSmem {
  union {
    uint32_t hist_rep[3][kBins11];  // 24,576 B (Pass 1 3-way FP16-bin11 hist)
    struct {
      uint32_t hist[kBins11];       // 8,192 B (Pass 2/3 & SMEM refine hist)
      uint32_t cand_key[kCandCap];  // 8,000 B (exact 32-bit ordered_u32)
      int32_t cand_idx[kCandCap];   // 8,000 B (local col idx)
    } p2;
  } u;
  volatile uint32_t warp_sums[kWarps];
  uint32_t out_cnt;
  uint32_t cand_cnt;
  volatile uint32_t pivot_bin;
  volatile uint32_t gt_count;
  volatile uint32_t eq_count;
  uint32_t eq_taken;
  uint32_t min_key;
  uint32_t max_key;
  volatile int is_last;
};

// Resolve exact `rem` largest from SMEM candidates `s_cand_key[0..n_cand-1]`
// (full 32-bit ordered_u32 keys!) and emit winners to `sink`.
// Skips constant 11-bit/10-bit digits via block OR-diff so normal FP16 bins
// resolve in 1 pass (< 0.7 us)!
template <typename Sink>
__device__ __forceinline__ void resolve_smem_candidates_u32(
    RadixSmem& s,
    const Sink& sink,
    int n_cand,
    uint32_t rem,
    int tid,
    int lane,
    int warp_id,
    uint32_t lane_lt_mask) {
  uint32_t* s_hist = s.u.p2.hist;
  uint32_t* s_cand_key = s.u.p2.cand_key;
  int32_t* s_cand_idx = s.u.p2.cand_idx;

  const uint32_t key0 = s_cand_key[0];
  const int n_iters = (n_cand + kThreads - 1) / kThreads;
  uint32_t local_or = 0u;
  for (int it = 0; it < n_iters; ++it) {
    const int i = it * kThreads + tid;
    if (i < n_cand) {
      local_or |= (s_cand_key[i] ^ key0);
    }
  }
  const uint32_t xor_or = block_reduce_or_u32(local_or, s.warp_sums, lane, warp_id);

  // Instant path: all n_cand candidates are 32-bit bit-identical!
  if (xor_or == 0u) {
    const float fv = ordered_u32_to_float_nan_safe(key0);
    for (int it = 0; it < n_iters; ++it) {
      const int i = it * kThreads + tid;
      const bool take = (i < static_cast<int>(rem));
      const int32_t col = take ? s_cand_idx[i] : 0;
      emit_pred_warp(sink, &s.out_cnt, fv, col, take, lane, lane_lt_mask);
    }
    return;
  }

  uint32_t prefix = 0u;
  uint32_t prefix_mask = 0u;

  // --- Level A: bits [31:21] (11 bits) ---
  if ((xor_or >> 21) == 0u) {
    prefix = key0 & 0xFFE00000u;
    prefix_mask = 0xFFE00000u;
  } else {
    zero_smem_u32<kBins11>(s_hist, tid);
    __syncthreads();
    for (int it = 0; it < n_iters; ++it) {
      const int i = it * kThreads + tid;
      if (i < n_cand) {
        atomicAdd(&s_hist[s_cand_key[i] >> 21], 1u);
      }
    }
    __syncthreads();
    uint32_t pivA = 0u, gtA = 0u, eqA = 0u;
    find_pivot_bin<kBins11>(
        s_hist, s.warp_sums, rem, tid, lane, warp_id,
        &s.pivot_bin, &s.gt_count, &s.eq_count, pivA, gtA, eqA);
    rem -= gtA;
    const uint32_t pA_min = pivA << 21;
    const uint32_t pA_max = pA_min | 0x1FFFFFu;
    if (rem == eqA) {
      for (int it = 0; it < n_iters; ++it) {
        const int i = it * kThreads + tid;
        const bool valid = (i < n_cand);
        const uint32_t k = valid ? s_cand_key[i] : 0u;
        const bool hit = valid && (k >= pA_min);
        const float fv = hit ? ordered_u32_to_float_nan_safe(k) : 0.0f;
        emit_pred_warp(
            sink, &s.out_cnt, fv, valid ? s_cand_idx[i] : 0, hit, lane,
            lane_lt_mask);
      }
      return;
    }
    // Emit strictly > pA_max
    for (int it = 0; it < n_iters; ++it) {
      const int i = it * kThreads + tid;
      const bool valid = (i < n_cand);
      const uint32_t k = valid ? s_cand_key[i] : 0u;
      const bool hit = valid && (k > pA_max);
      const float fv = hit ? ordered_u32_to_float_nan_safe(k) : 0.0f;
      emit_pred_warp(
          sink, &s.out_cnt, fv, valid ? s_cand_idx[i] : 0, hit, lane,
          lane_lt_mask);
    }
    prefix = pA_min;
    prefix_mask = 0xFFE00000u;
  }

  // --- Level B: bits [20:10] (11 bits) ---
  if (((xor_or >> 10) & 0x7FFu) == 0u) {
    prefix |= (key0 & 0x001FFC00u);
    prefix_mask |= 0x001FFC00u;
  } else {
    zero_smem_u32<kBins11>(s_hist, tid);
    __syncthreads();
    for (int it = 0; it < n_iters; ++it) {
      const int i = it * kThreads + tid;
      if (i < n_cand) {
        const uint32_t k = s_cand_key[i];
        if ((k & prefix_mask) == prefix) {
          atomicAdd(&s_hist[(k >> 10) & 0x7FFu], 1u);
        }
      }
    }
    __syncthreads();
    uint32_t pivB = 0u, gtB = 0u, eqB = 0u;
    find_pivot_bin<kBins11>(
        s_hist, s.warp_sums, rem, tid, lane, warp_id,
        &s.pivot_bin, &s.gt_count, &s.eq_count, pivB, gtB, eqB);
    rem -= gtB;
    const uint32_t pB_min = prefix | (pivB << 10);
    const uint32_t pB_max = pB_min | 0x3FFu;
    if (rem == eqB) {
      for (int it = 0; it < n_iters; ++it) {
        const int i = it * kThreads + tid;
        const bool valid = (i < n_cand);
        const uint32_t k = valid ? s_cand_key[i] : 0u;
        const bool hit =
            valid && ((k & prefix_mask) == prefix) && (k >= pB_min);
        const float fv = hit ? ordered_u32_to_float_nan_safe(k) : 0.0f;
        emit_pred_warp(
            sink, &s.out_cnt, fv, valid ? s_cand_idx[i] : 0, hit, lane,
            lane_lt_mask);
      }
      return;
    }
    for (int it = 0; it < n_iters; ++it) {
      const int i = it * kThreads + tid;
      const bool valid = (i < n_cand);
      const uint32_t k = valid ? s_cand_key[i] : 0u;
      const bool hit =
          valid && ((k & prefix_mask) == prefix) && (k > pB_max);
      const float fv = hit ? ordered_u32_to_float_nan_safe(k) : 0.0f;
      emit_pred_warp(
          sink, &s.out_cnt, fv, valid ? s_cand_idx[i] : 0, hit, lane,
          lane_lt_mask);
    }
    prefix = pB_min;
    prefix_mask |= 0x001FFC00u;
  }

  // --- Level C: bits [9:0] (10 bits) ---
  if ((xor_or & 0x3FFu) == 0u) {
    if (tid == 0) s.eq_taken = 0u;
    __syncthreads();
    for (int it = 0; it < n_iters; ++it) {
      const int i = it * kThreads + tid;
      const bool valid = (i < n_cand);
      const uint32_t k = valid ? s_cand_key[i] : 0u;
      const bool hit = valid && ((k & prefix_mask) == prefix);
      const float fv = hit ? ordered_u32_to_float_nan_safe(k) : 0.0f;
      emit_eq_warp(
          sink, &s.out_cnt, &s.eq_taken, rem, fv, valid ? s_cand_idx[i] : 0,
          hit, lane, lane_lt_mask);
    }
    return;
  }

  zero_smem_u32<kBins10>(s_hist, tid);
  __syncthreads();
  for (int it = 0; it < n_iters; ++it) {
    const int i = it * kThreads + tid;
    if (i < n_cand) {
      const uint32_t k = s_cand_key[i];
      if ((k & prefix_mask) == prefix) {
        atomicAdd(&s_hist[k & 0x3FFu], 1u);
      }
    }
  }
  __syncthreads();
  uint32_t pivC = 0u, gtC = 0u, eqC = 0u;
  find_pivot_bin<kBins10>(
      s_hist, s.warp_sums, rem, tid, lane, warp_id,
      &s.pivot_bin, &s.gt_count, &s.eq_count, pivC, gtC, eqC);
  const uint32_t remC = rem - gtC;
  const uint32_t pC_key = prefix | pivC;
  if (tid == 0) s.eq_taken = 0u;
  __syncthreads();

  for (int it = 0; it < n_iters; ++it) {
    const int i = it * kThreads + tid;
    const bool valid = (i < n_cand);
    const uint32_t k = valid ? s_cand_key[i] : 0u;
    const bool in_p = valid && ((k & prefix_mask) == prefix);
    const int32_t col = valid ? s_cand_idx[i] : 0;
    if (remC == eqC) {
      const bool hit = in_p && (k >= pC_key);
      const float fv = hit ? ordered_u32_to_float_nan_safe(k) : 0.0f;
      emit_pred_warp(sink, &s.out_cnt, fv, col, hit, lane, lane_lt_mask);
    } else {
      const bool is_gt = in_p && (k > pC_key);
      const bool is_eq = in_p && (k == pC_key);
      const float fv = (is_gt || is_eq) ? ordered_u32_to_float_nan_safe(k) : 0.0f;
      emit_pred_warp(sink, &s.out_cnt, fv, col, is_gt, lane, lane_lt_mask);
      emit_eq_warp(
          sink, &s.out_cnt, &s.eq_taken, remC, fv, col, is_eq, lane,
          lane_lt_mask);
    }
  }
}

// Warp-uniform aligned float4 row scanner passing BOTH raw `float` and `bin11`
// (computed via 1-instruction `cvt.rn.f16x2.f32`!).
template <bool kCoherent, int kUnroll, typename Fn, typename StopFn>
__device__ __forceinline__ void scan_row_fp16_bin11(
    const float* __restrict__ row_ptr,
    int L,
    int head,
    int vec_count,
    int tail_start,
    int tid,
    const Fn& fn,
    const StopFn& stop_fn) {
  static_assert(kUnroll == 1 || kUnroll == 2);
  const float4* __restrict__ vec_ptr =
      reinterpret_cast<const float4*>(row_ptr + head);

  // 1. Head (0..3) + Tail (0..3) scalars packed into warp 0
  const int tail_len = L - tail_start;
  const int edge_len = head + tail_len;
  if (edge_len > 0 && tid < 32) {
    if (stop_fn()) return;
    const bool valid = (tid < edge_len);
    const int col = (tid < head) ? tid : (tail_start + (tid - head));
    const float fv = valid ? load_f32<kCoherent>(row_ptr + col) : 0.0f;
    const uint32_t b = valid ? float_to_bin11(fv) : 0u;
    fn.pred(fv, b, col, valid);
  }

  // 2. Main aligned float4 loop (2x unrolled for HBM MLP, F2FP x2 per float4)
  int base = 0;
  if constexpr (kUnroll == 2) {
    const int step2 = 2 * kThreads;
    const int full_vec2 = (vec_count / step2) * step2;
    for (; base < full_vec2; base += step2) {
      if (stop_fn()) return;
      const int idx0 = base + tid;
      const int idx1 = base + kThreads + tid;
      const float4 v0 = load_f32x4<kCoherent>(vec_ptr + idx0);
      const float4 v1 = load_f32x4<kCoherent>(vec_ptr + idx1);
      uint32_t b00, b01, b02, b03, b10, b11, b12, b13;
      float2_to_bin11(v0.x, v0.y, b00, b01);
      float2_to_bin11(v0.z, v0.w, b02, b03);
      float2_to_bin11(v1.x, v1.y, b10, b11);
      float2_to_bin11(v1.z, v1.w, b12, b13);
      const int c0 = head + (idx0 << 2);
      const int c1 = head + (idx1 << 2);
      fn.full(v0.x, b00, c0 + 0);
      fn.full(v0.y, b01, c0 + 1);
      fn.full(v0.z, b02, c0 + 2);
      fn.full(v0.w, b03, c0 + 3);
      fn.full(v1.x, b10, c1 + 0);
      fn.full(v1.y, b11, c1 + 1);
      fn.full(v1.z, b12, c1 + 2);
      fn.full(v1.w, b13, c1 + 3);
    }
  }

  for (; base + kThreads <= vec_count; base += kThreads) {
    if (stop_fn()) return;
    const int idx = base + tid;
    const float4 v = load_f32x4<kCoherent>(vec_ptr + idx);
    uint32_t b0, b1, b2, b3;
    float2_to_bin11(v.x, v.y, b0, b1);
    float2_to_bin11(v.z, v.w, b2, b3);
    const int c = head + (idx << 2);
    fn.full(v.x, b0, c + 0);
    fn.full(v.y, b1, c + 1);
    fn.full(v.z, b2, c + 2);
    fn.full(v.w, b3, c + 3);
  }

  if (base < vec_count) {
    if (stop_fn()) return;
    const int idx = base + tid;
    const bool valid = (idx < vec_count);
    const float4 v = valid ? load_f32x4<kCoherent>(vec_ptr + idx)
                           : make_float4(0.f, 0.f, 0.f, 0.f);
    uint32_t b0 = 0u, b1 = 0u, b2 = 0u, b3 = 0u;
    if (valid) {
      float2_to_bin11(v.x, v.y, b0, b1);
      float2_to_bin11(v.z, v.w, b2, b3);
    }
    const int c = head + (idx << 2);
    fn.pred(v.x, b0, c + 0, valid);
    fn.pred(v.y, b1, c + 1, valid);
    fn.pred(v.z, b2, c + 2, valid);
    fn.pred(v.w, b3, c + 3, valid);
  }
}

// Fast-reject warp-uniform aligned float4 scanner for Pass 2/3/4:
// When `use_fast_reject` is true (pivot1 >= 32), rejects >95% of warps using
// ONLY 4x `FSETP.GT.F32` + 1x `VOTE.ANY`, skipping F2FP + bin11 + ballots!
template <bool kCoherent, int kUnroll, typename Fn, typename StopFn>
__device__ __forceinline__ void scan_row_fp16_pruned(
    const float* __restrict__ row_ptr,
    int L,
    int head,
    int vec_count,
    int tail_start,
    int tid,
    bool use_fast_reject,
    float lo_f,
    const Fn& fn,
    const StopFn& stop_fn) {
  static_assert(kUnroll == 1 || kUnroll == 2);
  const float4* __restrict__ vec_ptr =
      reinterpret_cast<const float4*>(row_ptr + head);

  // 1. Head (0..3) + Tail (0..3) scalars packed into warp 0
  const int tail_len = L - tail_start;
  const int edge_len = head + tail_len;
  if (edge_len > 0 && tid < 32) {
    if (stop_fn()) return;
    const bool valid = (tid < edge_len);
    const int col = (tid < head) ? tid : (tail_start + (tid - head));
    const float fv = valid ? load_f32<kCoherent>(row_ptr + col) : 0.0f;
    const uint32_t b = valid ? float_to_bin11(fv) : 0u;
    fn.pred(fv, b, col, valid);
  }

  // 2. Main aligned float4 loop with 1-instruction warp-level fast reject!
  int base = 0;
  if constexpr (kUnroll == 2) {
    const int step2 = 2 * kThreads;
    const int full_vec2 = (vec_count / step2) * step2;
    for (; base < full_vec2; base += step2) {
      if (stop_fn()) return;
      const int idx0 = base + tid;
      const int idx1 = base + kThreads + tid;
      const float4 v0 = load_f32x4<kCoherent>(vec_ptr + idx0);
      const float4 v1 = load_f32x4<kCoherent>(vec_ptr + idx1);
      if (!use_fast_reject ||
          __any_sync(
              0xFFFFFFFFu,
              (v0.x > lo_f) | (v0.y > lo_f) | (v0.z > lo_f) | (v0.w > lo_f))) {
        uint32_t b00, b01, b02, b03;
        float2_to_bin11(v0.x, v0.y, b00, b01);
        float2_to_bin11(v0.z, v0.w, b02, b03);
        const int c0 = head + (idx0 << 2);
        fn.full(v0.x, b00, c0 + 0);
        fn.full(v0.y, b01, c0 + 1);
        fn.full(v0.z, b02, c0 + 2);
        fn.full(v0.w, b03, c0 + 3);
      }
      if (!use_fast_reject ||
          __any_sync(
              0xFFFFFFFFu,
              (v1.x > lo_f) | (v1.y > lo_f) | (v1.z > lo_f) | (v1.w > lo_f))) {
        uint32_t b10, b11, b12, b13;
        float2_to_bin11(v1.x, v1.y, b10, b11);
        float2_to_bin11(v1.z, v1.w, b12, b13);
        const int c1 = head + (idx1 << 2);
        fn.full(v1.x, b10, c1 + 0);
        fn.full(v1.y, b11, c1 + 1);
        fn.full(v1.z, b12, c1 + 2);
        fn.full(v1.w, b13, c1 + 3);
      }
    }
  }

  for (; base + kThreads <= vec_count; base += kThreads) {
    if (stop_fn()) return;
    const int idx = base + tid;
    const float4 v = load_f32x4<kCoherent>(vec_ptr + idx);
    if (!use_fast_reject ||
        __any_sync(
            0xFFFFFFFFu,
            (v.x > lo_f) | (v.y > lo_f) | (v.z > lo_f) | (v.w > lo_f))) {
      uint32_t b0, b1, b2, b3;
      float2_to_bin11(v.x, v.y, b0, b1);
      float2_to_bin11(v.z, v.w, b2, b3);
      const int c = head + (idx << 2);
      fn.full(v.x, b0, c + 0);
      fn.full(v.y, b1, c + 1);
      fn.full(v.z, b2, c + 2);
      fn.full(v.w, b3, c + 3);
    }
  }

  if (base < vec_count) {
    if (stop_fn()) return;
    const int idx = base + tid;
    const bool valid = (idx < vec_count);
    const float4 v = valid ? load_f32x4<kCoherent>(vec_ptr + idx)
                           : make_float4(0.f, 0.f, 0.f, 0.f);
    const bool hit =
        !use_fast_reject ||
        (valid && ((v.x > lo_f) | (v.y > lo_f) | (v.z > lo_f) | (v.w > lo_f)));
    if (__any_sync(0xFFFFFFFFu, hit)) {
      uint32_t b0 = 0u, b1 = 0u, b2 = 0u, b3 = 0u;
      if (valid) {
        float2_to_bin11(v.x, v.y, b0, b1);
        float2_to_bin11(v.z, v.w, b2, b3);
      }
      const int c = head + (idx << 2);
      fn.pred(v.x, b0, c + 0, valid);
      fn.pred(v.y, b1, c + 1, valid);
      fn.pred(v.z, b2, c + 2, valid);
      fn.pred(v.w, b3, c + 3, valid);
    }
  }
}

struct NeverStop {
  __device__ __forceinline__ bool operator()() const { return false; }
};

struct StopEqDone {
  uint32_t gt_cnt;
  const uint32_t* s_eq_taken;
  uint32_t rem_eq;
  __device__ __forceinline__ bool operator()() const {
    return (gt_cnt == 0u) && (warp_read_volatile(s_eq_taken) >= rem_eq);
  }
};

struct Fp16Pass1HistFn {
  uint32_t* my_hist;
  uint32_t rep_xor;
  __device__ __forceinline__ void full(
      float /*fv*/, uint32_t b, int32_t /*col*/) const {
    atomicAdd(&my_hist[b ^ rep_xor], 1u);
  }
  __device__ __forceinline__ void pred(
      float /*fv*/, uint32_t b, int32_t /*col*/, bool valid) const {
    if (valid) atomicAdd(&my_hist[b ^ rep_xor], 1u);
  }
};

template <typename Sink>
struct Fp16Case1AEmitFn {
  Sink sink;
  uint32_t* s_out_cnt;
  uint32_t pivot1;
  int lane;
  uint32_t lane_lt_mask;
  __device__ __forceinline__ void full(
      float fv, uint32_t b, int32_t col) const {
    emit_pred_warp(sink, s_out_cnt, fv, col, b >= pivot1, lane, lane_lt_mask);
  }
  __device__ __forceinline__ void pred(
      float fv, uint32_t b, int32_t col, bool valid) const {
    emit_pred_warp(
        sink, s_out_cnt, fv, col, valid && (b >= pivot1), lane, lane_lt_mask);
  }
};

template <typename Sink>
struct Fp16Pass2FastFn {
  Sink sink;
  uint32_t* s_out_cnt;
  uint32_t* s_cand_cnt;
  uint32_t* s_cand_key;
  int32_t* s_cand_idx;
  uint32_t pivot1;
  int lane;
  uint32_t lane_lt_mask;

  __device__ __forceinline__ void pred(
      float fv, uint32_t b, int32_t col, bool valid) const {
    const bool is_ge = valid && (b >= pivot1);
    const uint32_t ge_mask = __ballot_sync(0xFFFFFFFFu, is_ge);
    if (ge_mask == 0u) return;

    const bool is_gt = is_ge && (b > pivot1);
    const uint32_t gt_mask = __ballot_sync(0xFFFFFFFFu, is_gt);
    if (gt_mask != 0u) {
      emit_mask_warp(
          sink, s_out_cnt, fv, col, is_gt, gt_mask, lane, lane_lt_mask);
    }

    const uint32_t eq_mask = ge_mask ^ gt_mask;
    if (eq_mask != 0u) {
      const bool is_eq = is_ge && !is_gt;
      const int leader = __ffs(eq_mask) - 1;
      uint32_t base = 0u;
      if (lane == leader) {
        base = atomicAdd(s_cand_cnt, static_cast<uint32_t>(__popc(eq_mask)));
      }
      base = __shfl_sync(0xFFFFFFFFu, base, leader);
      if (is_eq) {
        const uint32_t rank =
            static_cast<uint32_t>(__popc(eq_mask & lane_lt_mask));
        s_cand_key[base + rank] = float_to_ordered_u32(fv);
        s_cand_idx[base + rank] = col;
      }
    }
  }
  __device__ __forceinline__ void full(
      float fv, uint32_t b, int32_t col) const {
    pred(fv, b, col, true);
  }
};

template <typename Sink>
struct Fp16Pass2FallbackFn {
  Sink sink;
  uint32_t* s_out_cnt;
  uint32_t* s_hist;
  uint32_t* s_min_key;
  uint32_t* s_max_key;
  uint32_t pivot1;
  int lane;
  uint32_t lane_lt_mask;

  __device__ __forceinline__ void pred(
      float fv, uint32_t b, int32_t col, bool valid) const {
    const bool is_ge = valid && (b >= pivot1);
    const uint32_t ge_mask = __ballot_sync(0xFFFFFFFFu, is_ge);
    if (ge_mask == 0u) return;

    const bool is_gt = is_ge && (b > pivot1);
    const uint32_t gt_mask = __ballot_sync(0xFFFFFFFFu, is_gt);
    if (gt_mask != 0u) {
      emit_mask_warp(
          sink, s_out_cnt, fv, col, is_gt, gt_mask, lane, lane_lt_mask);
    }

    const uint32_t eq_mask = ge_mask ^ gt_mask;
    if (eq_mask != 0u) {
      const bool is_eq = is_ge && !is_gt;
      const uint32_t k = is_eq ? float_to_ordered_u32(fv) : 0u;
      if (is_eq) {
        atomicAdd(&s_hist[k >> 21], 1u);
      }
      // Warp-reduced min/max to detect pure ties or constant top bits!
      uint32_t wmin = is_eq ? k : 0xFFFFFFFFu;
      uint32_t wmax = is_eq ? k : 0u;
#pragma unroll
      for (int off = 16; off > 0; off >>= 1) {
        wmin = min(wmin, __shfl_down_sync(0xFFFFFFFFu, wmin, off));
        wmax = max(wmax, __shfl_down_sync(0xFFFFFFFFu, wmax, off));
      }
      if (lane == 0) {
        atomicMin(s_min_key, wmin);
        atomicMax(s_max_key, wmax);
      }
    }
  }
  __device__ __forceinline__ void full(
      float fv, uint32_t b, int32_t col) const {
    pred(fv, b, col, true);
  }
};

template <typename Sink>
struct Fp16PureTieEmitFn {
  Sink sink;
  uint32_t* s_out_cnt;
  uint32_t* s_eq_taken;
  uint32_t pivot1;
  uint32_t rem1;
  int lane;
  uint32_t lane_lt_mask;
  __device__ __forceinline__ void pred(
      float fv, uint32_t b, int32_t col, bool valid) const {
    emit_eq_warp(
        sink, s_out_cnt, s_eq_taken, rem1, fv, col, valid && (b == pivot1),
        lane, lane_lt_mask);
  }
  __device__ __forceinline__ void full(
      float fv, uint32_t b, int32_t col) const {
    pred(fv, b, col, true);
  }
};

// Generic Case 1C exact pass scoped strictly to {x : bin11(x) == pivot1 &&
// (key(x) & prefix_mask) == prefix}.
template <typename Sink, int kMode>
struct Fp16FallbackRefineFn {
  // kMode == 0: emit >= p_min (exact boundary)
  // kMode == 1: emit > p_max and buffer == p into SMEM candidates
  // kMode == 2: emit > p_max and histogram next digit (`shift`, `mask_bits`)
  // kMode == 3: final level emit (> p_key) + rem_eq ties (== p_key)
  Sink sink;
  uint32_t* s_out_cnt;
  uint32_t* s_cand_cnt;
  uint32_t* s_cand_key;
  int32_t* s_cand_idx;
  uint32_t* s_hist;
  uint32_t* s_eq_taken;
  uint32_t pivot1;
  uint32_t prefix;
  uint32_t prefix_mask;
  uint32_t p_min;
  uint32_t p_max;
  uint32_t rem_eq;
  uint32_t eq_cnt;
  int hist_shift;
  uint32_t hist_mask;
  int lane;
  uint32_t lane_lt_mask;

  __device__ __forceinline__ void pred(
      float fv, uint32_t b, int32_t col, bool valid) const {
    const bool in_b1 = valid && (b == pivot1);
    const uint32_t b1_mask = __ballot_sync(0xFFFFFFFFu, in_b1);
    if (b1_mask == 0u) return;

    const uint32_t k = in_b1 ? float_to_ordered_u32(fv) : 0u;
    const bool in_ge =
        in_b1 && ((k & prefix_mask) == prefix) && (k >= p_min);
    const uint32_t ge_mask = __ballot_sync(0xFFFFFFFFu, in_ge);
    if (ge_mask == 0u) return;

    if constexpr (kMode == 0) {
      emit_mask_warp(
          sink, s_out_cnt, fv, col, in_ge, ge_mask, lane, lane_lt_mask);
    } else if constexpr (kMode == 1) {
      const bool is_gt = in_ge && (k > p_max);
      const uint32_t gt_mask = __ballot_sync(0xFFFFFFFFu, is_gt);
      if (gt_mask != 0u) {
        emit_mask_warp(
            sink, s_out_cnt, fv, col, is_gt, gt_mask, lane, lane_lt_mask);
      }
      const uint32_t eq_mask = ge_mask ^ gt_mask;
      if (eq_mask != 0u) {
        const bool is_eq = in_ge && !is_gt;
        const int leader = __ffs(eq_mask) - 1;
        uint32_t base = 0u;
        if (lane == leader) {
          base = atomicAdd(s_cand_cnt, static_cast<uint32_t>(__popc(eq_mask)));
        }
        base = __shfl_sync(0xFFFFFFFFu, base, leader);
        if (is_eq) {
          const uint32_t rank =
              static_cast<uint32_t>(__popc(eq_mask & lane_lt_mask));
          s_cand_key[base + rank] = k;
          s_cand_idx[base + rank] = col;
        }
      }
    } else if constexpr (kMode == 2) {
      const bool is_gt = in_ge && (k > p_max);
      const uint32_t gt_mask = __ballot_sync(0xFFFFFFFFu, is_gt);
      if (gt_mask != 0u) {
        emit_mask_warp(
            sink, s_out_cnt, fv, col, is_gt, gt_mask, lane, lane_lt_mask);
      }
      if (in_ge && !is_gt) {
        atomicAdd(&s_hist[(k >> hist_shift) & hist_mask], 1u);
      }
    } else {
      if (rem_eq == eq_cnt) {
        emit_mask_warp(
            sink, s_out_cnt, fv, col, in_ge, ge_mask, lane, lane_lt_mask);
      } else {
        const bool is_gt = in_ge && (k > p_min);
        const uint32_t gt_mask = __ballot_sync(0xFFFFFFFFu, is_gt);
        if (gt_mask != 0u) {
          emit_mask_warp(
              sink, s_out_cnt, fv, col, is_gt, gt_mask, lane, lane_lt_mask);
        }
        const bool is_eq = in_ge && (k == p_min);
        if ((ge_mask ^ gt_mask) != 0u) {
          emit_eq_warp(
              sink, s_out_cnt, s_eq_taken, rem_eq, fv, col, is_eq, lane,
              lane_lt_mask);
        }
      }
    }
  }
  __device__ __forceinline__ void full(
      float fv, uint32_t b, int32_t col) const {
    pred(fv, b, col, true);
  }
};

// Core FP16-bin11 radix engine for ANY L > topk and ANY topk >= 1.
// Features 1-Pass Register-Cached fast path for L <= 4096 (ZERO Pass-2 GMEM!).
template <bool kCoherent, typename Sink>
__device__ __forceinline__ void topk_fp16_radix_slice(
    RadixSmem& s,
    const float* __restrict__ row_ptr,
    int L,
    const Sink& sink,
    int topk,
    int tid,
    int lane,
    int warp_id,
    uint32_t lane_lt_mask) {
  const NeverStop never_stop{};
  uint32_t* s_hist = s.u.p2.hist;
  uint32_t* s_cand_key = s.u.p2.cand_key;
  int32_t* s_cand_idx = s.u.p2.cand_idx;

  // --------------------------------------------------------------------------
  // FAST PATH: L <= 4096 -> 1-PASS REGISTER-CACHED FP16-BIN11 (ZERO Pass-2 GMEM!)
  // --------------------------------------------------------------------------
  if (L <= kRegFastMaxL) {
    // Load up to 8 floats/thread ONCE via 100% coalesced transactions.
    // Aligned float4 when 16B aligned & L%4==0; coalesced striped otherwise.
    const uintptr_t addr = reinterpret_cast<uintptr_t>(row_ptr);
    const bool use_f4 = ((addr & 15u) == 0u) && ((L & 3) == 0);

    float r0 = 0.f, r1 = 0.f, r2 = 0.f, r3 = 0.f;
    float r4 = 0.f, r5 = 0.f, r6 = 0.f, r7 = 0.f;
    int c0, c1, c2, c3, c4, c5, c6, c7;
    if (use_f4) {
      const float4* __restrict__ vp = reinterpret_cast<const float4*>(row_ptr);
      const int nvec = L >> 2;
      c0 = (tid << 2) + 0;
      c1 = (tid << 2) + 1;
      c2 = (tid << 2) + 2;
      c3 = (tid << 2) + 3;
      c4 = ((tid + kThreads) << 2) + 0;
      c5 = ((tid + kThreads) << 2) + 1;
      c6 = ((tid + kThreads) << 2) + 2;
      c7 = ((tid + kThreads) << 2) + 3;
      if (tid < nvec) {
        const float4 v0 = load_f32x4<kCoherent>(vp + tid);
        r0 = v0.x;
        r1 = v0.y;
        r2 = v0.z;
        r3 = v0.w;
      }
      if (tid + kThreads < nvec) {
        const float4 v1 = load_f32x4<kCoherent>(vp + tid + kThreads);
        r4 = v1.x;
        r5 = v1.y;
        r6 = v1.z;
        r7 = v1.w;
      }
    } else {
      c0 = 0 * kThreads + tid;
      c1 = 1 * kThreads + tid;
      c2 = 2 * kThreads + tid;
      c3 = 3 * kThreads + tid;
      c4 = 4 * kThreads + tid;
      c5 = 5 * kThreads + tid;
      c6 = 6 * kThreads + tid;
      c7 = 7 * kThreads + tid;
      if (c0 < L) r0 = load_f32<kCoherent>(row_ptr + c0);
      if (c1 < L) r1 = load_f32<kCoherent>(row_ptr + c1);
      if (c2 < L) r2 = load_f32<kCoherent>(row_ptr + c2);
      if (c3 < L) r3 = load_f32<kCoherent>(row_ptr + c3);
      if (c4 < L) r4 = load_f32<kCoherent>(row_ptr + c4);
      if (c5 < L) r5 = load_f32<kCoherent>(row_ptr + c5);
      if (c6 < L) r6 = load_f32<kCoherent>(row_ptr + c6);
      if (c7 < L) r7 = load_f32<kCoherent>(row_ptr + c7);
    }

    // Zero ONLY 1 single 2048-bin histogram (4 stores/thread)!
    zero_smem_u32<kBins11>(s_hist, tid);
    if (tid == 0) {
      s.out_cnt = 0u;
      s.cand_cnt = 0u;
    }
    __syncthreads();

    uint32_t b0, b1, b2, b3, b4, b5, b6, b7;
    float2_to_bin11(r0, r1, b0, b1);
    float2_to_bin11(r2, r3, b2, b3);
    float2_to_bin11(r4, r5, b4, b5);
    float2_to_bin11(r6, r7, b6, b7);

    if (c0 < L) atomicAdd(&s_hist[b0], 1u);
    if (c1 < L) atomicAdd(&s_hist[b1], 1u);
    if (c2 < L) atomicAdd(&s_hist[b2], 1u);
    if (c3 < L) atomicAdd(&s_hist[b3], 1u);
    if (c4 < L) atomicAdd(&s_hist[b4], 1u);
    if (c5 < L) atomicAdd(&s_hist[b5], 1u);
    if (c6 < L) atomicAdd(&s_hist[b6], 1u);
    if (c7 < L) atomicAdd(&s_hist[b7], 1u);
    __syncthreads();

    uint32_t pivot1 = 0u, gt1 = 0u, eq1 = 0u;
    find_pivot_bin<kBins11, 1>(
        s_hist, s.warp_sums, static_cast<uint32_t>(topk), tid, lane, warp_id,
        &s.pivot_bin, &s.gt_count, &s.eq_count, pivot1, gt1, eq1);
    const uint32_t rem1 = static_cast<uint32_t>(topk) - gt1;

    if (rem1 == eq1) {
      emit_pred_warp(sink, &s.out_cnt, r0, c0, (c0 < L) && (b0 >= pivot1), lane, lane_lt_mask);
      emit_pred_warp(sink, &s.out_cnt, r1, c1, (c1 < L) && (b1 >= pivot1), lane, lane_lt_mask);
      emit_pred_warp(sink, &s.out_cnt, r2, c2, (c2 < L) && (b2 >= pivot1), lane, lane_lt_mask);
      emit_pred_warp(sink, &s.out_cnt, r3, c3, (c3 < L) && (b3 >= pivot1), lane, lane_lt_mask);
      emit_pred_warp(sink, &s.out_cnt, r4, c4, (c4 < L) && (b4 >= pivot1), lane, lane_lt_mask);
      emit_pred_warp(sink, &s.out_cnt, r5, c5, (c5 < L) && (b5 >= pivot1), lane, lane_lt_mask);
      emit_pred_warp(sink, &s.out_cnt, r6, c6, (c6 < L) && (b6 >= pivot1), lane, lane_lt_mask);
      emit_pred_warp(sink, &s.out_cnt, r7, c7, (c7 < L) && (b7 >= pivot1), lane, lane_lt_mask);
      return;
    }

    if (eq1 <= static_cast<uint32_t>(kCandCap)) {
      Fp16Pass2FastFn<Sink> fn{
          sink, &s.out_cnt, &s.cand_cnt, s_cand_key, s_cand_idx, pivot1, lane,
          lane_lt_mask};
      fn.pred(r0, b0, c0, c0 < L);
      fn.pred(r1, b1, c1, c1 < L);
      fn.pred(r2, b2, c2, c2 < L);
      fn.pred(r3, b3, c3, c3 < L);
      fn.pred(r4, b4, c4, c4 < L);
      fn.pred(r5, b5, c5, c5 < L);
      fn.pred(r6, b6, c6, c6 < L);
      fn.pred(r7, b7, c7, c7 < L);
      __syncthreads();
      resolve_smem_candidates_u32(
          s, sink, static_cast<int>(eq1), rem1, tid, lane, warp_id,
          lane_lt_mask);
      return;
    }
    // Rare: eq1 > kCandCap on L <= 4096 (e.g. all-zeros / low10_S3000) ->
    // fall through directly to the exact general path below.
  }

  // --------------------------------------------------------------------------
  // GENERAL PATH (L > 4096, or rare L <= 4096 fallback)
  // --------------------------------------------------------------------------
  const uintptr_t addr = reinterpret_cast<uintptr_t>(row_ptr);
  const int align_rem = static_cast<int>((addr >> 2) & 3u);
  const int head = (align_rem == 0) ? 0 : min(4 - align_rem, L);
  const int vec_count = (L - head) >> 2;
  const int tail_start = head + (vec_count << 2);

  // Pass 1: 1-way (8 KiB) for L <= 32768 (minimal zero/reduce overhead on
  // Split-K chunks & Stage-2 merges!) or 2-way XOR-swizzled (16 KiB) for L > 32768.
  uint32_t pivot1 = 0u, gt1 = 0u, eq1 = 0u;
  if (L <= 32768) {
    zero_smem_u32<kBins11>(&s.u.hist_rep[0][0], tid);
    if (tid == 0) {
      s.out_cnt = 0u;
      s.cand_cnt = 0u;
    }
    __syncthreads();

    scan_row_fp16_bin11<kCoherent, 2>(
        row_ptr, L, head, vec_count, tail_start, tid,
        Fp16Pass1HistFn{s.u.hist_rep[0], 0u}, never_stop);
    __syncthreads();

    find_pivot_bin<kBins11, 1>(
        &s.u.hist_rep[0][0], s.warp_sums, static_cast<uint32_t>(topk), tid,
        lane, warp_id, &s.pivot_bin, &s.gt_count, &s.eq_count, pivot1, gt1,
        eq1);
  } else {
    zero_smem_u32<2 * kBins11>(&s.u.hist_rep[0][0], tid);
    if (tid == 0) {
      s.out_cnt = 0u;
      s.cand_cnt = 0u;
    }
    __syncthreads();

    const int rep = (warp_id >= 8) ? 1 : 0;
    const uint32_t rep_xor = static_cast<uint32_t>(rep) * 11u;
    scan_row_fp16_bin11<kCoherent, 2>(
        row_ptr, L, head, vec_count, tail_start, tid,
        Fp16Pass1HistFn{s.u.hist_rep[rep], rep_xor}, never_stop);
    __syncthreads();

    find_pivot_bin<kBins11, 2>(
        &s.u.hist_rep[0][0], s.warp_sums, static_cast<uint32_t>(topk), tid,
        lane, warp_id, &s.pivot_bin, &s.gt_count, &s.eq_count, pivot1, gt1,
        eq1);
  }
  const uint32_t rem1 = static_cast<uint32_t>(topk) - gt1;
  const bool use_fast_reject = (pivot1 >= 32u);
  const float lo_f = use_fast_reject ? bin11_safe_lower_f32(pivot1) : 0.0f;

  // Case 1A: exact boundary at FP16-bin11
  if (rem1 == eq1) {
    scan_row_fp16_pruned<kCoherent, 2>(
        row_ptr, L, head, vec_count, tail_start, tid, use_fast_reject, lo_f,
        Fp16Case1AEmitFn<Sink>{sink, &s.out_cnt, pivot1, lane, lane_lt_mask},
        never_stop);
    return;
  }

  // Case 1B (99.99% of inputs!): eq1 <= kCandCap -> Pass 2 (L2) + SMEM finish!
  if (eq1 <= static_cast<uint32_t>(kCandCap)) {
    scan_row_fp16_pruned<kCoherent, 2>(
        row_ptr, L, head, vec_count, tail_start, tid, use_fast_reject, lo_f,
        Fp16Pass2FastFn<Sink>{
            sink, &s.out_cnt, &s.cand_cnt, s_cand_key, s_cand_idx, pivot1, lane,
            lane_lt_mask},
        never_stop);
    __syncthreads();
    resolve_smem_candidates_u32(
        s, sink, static_cast<int>(eq1), rem1, tid, lane, warp_id, lane_lt_mask);
    return;
  }

  // Case 1C: Overflow-free exact 32-bit fallback (eq1 > 2000)
  zero_smem_u32<kBins11>(s_hist, tid);
  if (tid == 0) {
    s.min_key = 0xFFFFFFFFu;
    s.max_key = 0u;
  }
  __syncthreads();

  scan_row_fp16_pruned<kCoherent, 2>(
      row_ptr, L, head, vec_count, tail_start, tid, use_fast_reject, lo_f,
      Fp16Pass2FallbackFn<Sink>{
          sink, &s.out_cnt, s_hist, &s.min_key, &s.max_key, pivot1, lane,
          lane_lt_mask},
      never_stop);
  __syncthreads();

  const uint32_t min_k =
      *reinterpret_cast<const volatile uint32_t*>(&s.min_key);
  const uint32_t max_k =
      *reinterpret_cast<const volatile uint32_t*>(&s.max_key);

  // Pure 32-bit tie early exit (all-zeros, all-NaN, all-inf):
  if (min_k == max_k) {
    if (tid == 0) s.eq_taken = 0u;
    __syncthreads();
    scan_row_fp16_bin11<kCoherent, 1>(
        row_ptr, L, head, vec_count, tail_start, tid,
        Fp16PureTieEmitFn<Sink>{
            sink, &s.out_cnt, &s.eq_taken, pivot1, rem1, lane, lane_lt_mask},
        StopEqDone{0u, &s.eq_taken, rem1});
    return;
  }

  // Level A: bits [31:21] (hist already built in Pass 2!)
  uint32_t pivA = 0u, gtA = 0u, eqA = 0u;
  find_pivot_bin<kBins11>(
      s_hist, s.warp_sums, rem1, tid, lane, warp_id,
      &s.pivot_bin, &s.gt_count, &s.eq_count, pivA, gtA, eqA);
  const uint32_t remA = rem1 - gtA;
  const uint32_t pA_min = pivA << 21;
  const uint32_t pA_max = pA_min | 0x1FFFFFu;

  if (remA == eqA) {
    scan_row_fp16_bin11<kCoherent, 1>(
        row_ptr, L, head, vec_count, tail_start, tid,
        Fp16FallbackRefineFn<Sink, 0>{
            sink, &s.out_cnt, nullptr, nullptr, nullptr, nullptr, nullptr,
            pivot1, 0u, 0u, pA_min, pA_max, 0u, 0u, 0, 0u, lane, lane_lt_mask},
        never_stop);
    return;
  }

  if (eqA <= static_cast<uint32_t>(kCandCap)) {
    if (tid == 0) s.cand_cnt = 0u;
    __syncthreads();
    scan_row_fp16_bin11<kCoherent, 1>(
        row_ptr, L, head, vec_count, tail_start, tid,
        Fp16FallbackRefineFn<Sink, 1>{
            sink, &s.out_cnt, &s.cand_cnt, s_cand_key, s_cand_idx, nullptr,
            nullptr, pivot1, 0u, 0u, pA_min, pA_max, 0u, 0u, 0, 0u, lane,
            lane_lt_mask},
        never_stop);
    __syncthreads();
    resolve_smem_candidates_u32(
        s, sink, static_cast<int>(eqA), remA, tid, lane, warp_id, lane_lt_mask);
    return;
  }

  // Emit > pA_max and build Level B (bits [20:10]) hist over == pA
  zero_smem_u32<kBins11>(s_hist, tid);
  __syncthreads();
  scan_row_fp16_bin11<kCoherent, 1>(
      row_ptr, L, head, vec_count, tail_start, tid,
      Fp16FallbackRefineFn<Sink, 2>{
          sink, &s.out_cnt, nullptr, nullptr, nullptr, s_hist, nullptr, pivot1,
          0u, 0u, pA_min, pA_max, 0u, 0u, 10, 0x7FFu, lane, lane_lt_mask},
      never_stop);
  __syncthreads();

  uint32_t pivB = 0u, gtB = 0u, eqB = 0u;
  find_pivot_bin<kBins11>(
      s_hist, s.warp_sums, remA, tid, lane, warp_id,
      &s.pivot_bin, &s.gt_count, &s.eq_count, pivB, gtB, eqB);
  const uint32_t remB = remA - gtB;
  const uint32_t pAB_min = pA_min | (pivB << 10);
  const uint32_t pAB_max = pAB_min | 0x3FFu;

  if (remB == eqB) {
    scan_row_fp16_bin11<kCoherent, 1>(
        row_ptr, L, head, vec_count, tail_start, tid,
        Fp16FallbackRefineFn<Sink, 0>{
            sink, &s.out_cnt, nullptr, nullptr, nullptr, nullptr, nullptr,
            pivot1, pA_min, 0xFFE00000u, pAB_min, pAB_max, 0u, 0u, 0, 0u, lane,
            lane_lt_mask},
        never_stop);
    return;
  }

  if (eqB <= static_cast<uint32_t>(kCandCap)) {
    if (tid == 0) s.cand_cnt = 0u;
    __syncthreads();
    scan_row_fp16_bin11<kCoherent, 1>(
        row_ptr, L, head, vec_count, tail_start, tid,
        Fp16FallbackRefineFn<Sink, 1>{
            sink, &s.out_cnt, &s.cand_cnt, s_cand_key, s_cand_idx, nullptr,
            nullptr, pivot1, pA_min, 0xFFE00000u, pAB_min, pAB_max, 0u, 0u, 0,
            0u, lane, lane_lt_mask},
        never_stop);
    __syncthreads();
    resolve_smem_candidates_u32(
        s, sink, static_cast<int>(eqB), remB, tid, lane, warp_id, lane_lt_mask);
    return;
  }

  // Emit > pAB_max within pA and build Level C (bits [9:0]) hist over == pAB
  zero_smem_u32<kBins10>(s_hist, tid);
  __syncthreads();
  scan_row_fp16_bin11<kCoherent, 1>(
      row_ptr, L, head, vec_count, tail_start, tid,
      Fp16FallbackRefineFn<Sink, 2>{
          sink, &s.out_cnt, nullptr, nullptr, nullptr, s_hist, nullptr, pivot1,
          pA_min, 0xFFE00000u, pAB_min, pAB_max, 0u, 0u, 0, 0x3FFu, lane,
          lane_lt_mask},
      never_stop);
  __syncthreads();

  uint32_t pivC = 0u, gtC = 0u, eqC = 0u;
  find_pivot_bin<kBins10>(
      s_hist, s.warp_sums, remB, tid, lane, warp_id,
      &s.pivot_bin, &s.gt_count, &s.eq_count, pivC, gtC, eqC);
  const uint32_t remC = remB - gtC;
  const uint32_t pABC_key = pAB_min | pivC;
  if (tid == 0) s.eq_taken = 0u;
  __syncthreads();

  scan_row_fp16_bin11<kCoherent, 1>(
      row_ptr, L, head, vec_count, tail_start, tid,
      Fp16FallbackRefineFn<Sink, 3>{
          sink, &s.out_cnt, nullptr, nullptr, nullptr, nullptr, &s.eq_taken,
          pivot1, pAB_min, 0xFFFFFC00u, pABC_key, pABC_key, remC, eqC, 0, 0u,
          lane, lane_lt_mask},
      StopEqDone{gtC, &s.eq_taken, remC});
}

// Unified FP16-bin11 + Adaptive Split-K Row Driver
__device__ __forceinline__ void topk_fp16_splitk_driver(
    const float* __restrict__ row_ptr,
    int L,
    int32_t* __restrict__ out_row,
    int topk,
    int row_id,
    int chunk_id,
    int max_chunks,
    float* __restrict__ ws_vals_base,
    int32_t* __restrict__ ws_idxs_base,
    int32_t* __restrict__ arrived) {
  const int tid = static_cast<int>(threadIdx.x);

  if (L <= topk) {
    if (chunk_id == 0) {
      fill_short_row(out_row, L, topk, tid);
    }
    return;
  }

  int active_chunks = 1;
  if (max_chunks > 1 && L >= kSplitMinL) {
    const int min_chunk = max(topk * 2, kSplitTargetChunk);
    const int by_len = L / min_chunk;
    active_chunks = min(max_chunks, max(1, by_len));
  }
  if (chunk_id >= active_chunks) {
    return;
  }

  __shared__ RadixSmem s;
  const int lane = tid & 31;
  const int warp_id = tid >> 5;
  const uint32_t lane_lt_mask = get_lanemask_lt();

  if (active_chunks == 1) {
    topk_fp16_radix_slice</*kCoherent=*/false>(
        s, row_ptr, L, DirectOutSink{out_row}, topk, tid, lane, warp_id,
        lane_lt_mask);
    return;
  }

  // Multi-CTA Split-K: each chunk scans L/active_chunks (L2-resident!)
  const int base_len = L / active_chunks;
  const int extra = L - base_len * active_chunks;
  const int c_start = chunk_id * base_len + min(chunk_id, extra);
  const int c_len = base_len + ((chunk_id < extra) ? 1 : 0);

  const int64_t row_ws_off =
      static_cast<int64_t>(row_id) * static_cast<int64_t>(max_chunks) *
      static_cast<int64_t>(topk);
  float* row_ws_vals = ws_vals_base + row_ws_off;
  int32_t* row_ws_idxs = ws_idxs_base + row_ws_off;
  const int64_t chunk_off = static_cast<int64_t>(chunk_id) * topk;

  topk_fp16_radix_slice</*kCoherent=*/false>(
      s, row_ptr + c_start, c_len,
      SplitKStage1Sink{
          row_ws_vals + chunk_off, row_ws_idxs + chunk_off, c_start},
      topk, tid, lane, warp_id, lane_lt_mask);

  __syncthreads();
  if (tid == 0) {
    const int prev = atomic_add_acq_rel_gpu(&arrived[row_id], 1);
    if (prev == active_chunks - 1) {
      // Self-reset arrived[row_id] so Split-K requires ZERO cudaMemsetAsync
      // (100% CUDA-graph & Green-Context capture safe!). All active_chunks - 1
      // peer CTAs have already completed their atomic_add and never touch
      // arrived[row_id] again.
      store_release_gpu_s32(&arrived[row_id], 0);
      s.is_last = 1;
    } else {
      s.is_last = 0;
    }
  }
  __syncthreads();
  if (!s.is_last) {
    return;
  }

  // Last CTA merges active_chunks * topk L2-hot floats via coherent __ldcg!
  topk_fp16_radix_slice</*kCoherent=*/true>(
      s, row_ws_vals, active_chunks * topk,
      SplitKStage2Sink{out_row, row_ws_idxs}, topk, tid, lane, warp_id,
      lane_lt_mask);
}

__global__ __launch_bounds__(kThreads, 2) void topk_fp16_decode_kernel(
    const float* __restrict__ logits,
    int64_t row_stride,
    int num_cols,
    const int32_t* __restrict__ seq_lens,
    int next_n,
    int per_row_seq_lens,
    int32_t* __restrict__ indices,
    int64_t out_stride,
    int topk,
    int max_chunks,
    float* __restrict__ ws_vals,
    int32_t* __restrict__ ws_idxs,
    int32_t* __restrict__ arrived) {
  const int r = static_cast<int>(blockIdx.x);
  const int c = static_cast<int>(blockIdx.y);
  int L;
  if (per_row_seq_lens) {
    L = seq_lens[r];
  } else {
    const int b = r / next_n;
    const int j = r - b * next_n;
    L = seq_lens[b] - next_n + 1 + j;
  }
  if (L < 0) L = 0;
  if (L > num_cols) L = num_cols;

  const float* row_ptr = logits + static_cast<int64_t>(r) * row_stride;
  int32_t* out_row = indices + static_cast<int64_t>(r) * out_stride;
  topk_fp16_splitk_driver(
      row_ptr, L, out_row, topk, r, c, max_chunks, ws_vals, ws_idxs, arrived);
}

__global__ __launch_bounds__(kThreads, 2) void topk_fp16_prefill_kernel(
    const float* __restrict__ logits,
    int64_t row_stride,
    int num_cols,
    const int32_t* __restrict__ row_starts,
    const int32_t* __restrict__ row_ends,
    int32_t* __restrict__ indices,
    int64_t out_stride,
    int topk,
    int max_chunks,
    float* __restrict__ ws_vals,
    int32_t* __restrict__ ws_idxs,
    int32_t* __restrict__ arrived) {
  const int r = static_cast<int>(blockIdx.x);
  const int c = static_cast<int>(blockIdx.y);
  int s_col = (row_starts != nullptr) ? row_starts[r] : 0;
  int e_col = row_ends[r];
  if (s_col < 0) s_col = 0;
  if (s_col > num_cols) s_col = num_cols;
  if (e_col < 0) e_col = 0;
  if (e_col > num_cols) e_col = num_cols;
  const int L = (e_col > s_col) ? (e_col - s_col) : 0;

  const float* row_ptr =
      logits + static_cast<int64_t>(r) * row_stride + static_cast<int64_t>(s_col);
  int32_t* out_row = indices + static_cast<int64_t>(r) * out_stride;
  topk_fp16_splitk_driver(
      row_ptr, L, out_row, topk, r, c, max_chunks, ws_vals, ws_idxs, arrived);
}

// ============================================================================
// Engine 2: 4x-Unrolled 1-Pass Threshold-Pruned Streaming Prefill
// (`45.2 KiB` SMEM, ZERO global workspace, used for large-M long prefill
//  M >= 128 && num_cols >= 65536 && topk <= 2048!)
// ============================================================================
struct StreamSmem {
  uint32_t top_key[kStreamMaxTopK];      // 8,192 B
  int32_t top_idx[kStreamMaxTopK];       // 8,192 B
  uint32_t stage_key[kStreamStageCap];   // 12,288 B
  int32_t stage_idx[kStreamStageCap];    // 12,288 B
  union {
    uint32_t hist10[kBins10];            // 4,096 B (10-bit FP16 / 10-bit u32)
    uint32_t hist256[4][256];            // 4,096 B (4-way 8-bit tie refine)
    uint16_t free_slot[kStreamMaxTopK];  // 4,096 B (in-place compact)
  } aux;
  volatile uint32_t warp_buf[kWarps];    // 64 B
  uint32_t cand_cnt;                     // 4 B
  uint32_t drop_cnt;                     // 4 B
  uint32_t prom_cnt;                     // 4 B
  uint32_t eq_taken;                     // 4 B
  volatile uint32_t pivot_bin;           // 4 B
  volatile uint32_t gt_count;            // 4 B
  volatile uint32_t eq_count;            // 4 B
};

// Bounded warp-ballot append (never writes OOB past kStreamStageCap even if
// cand_cnt > kStreamStageCap on adversarial 4x-unrolled steps!).
__device__ __forceinline__ void stage_append_bounded_warp(
    uint32_t* s_stage_key,
    int32_t* s_stage_idx,
    uint32_t* s_cand_cnt,
    uint32_t key,
    int32_t col,
    bool pred,
    int lane,
    uint32_t lane_lt_mask) {
  const uint32_t mask = __ballot_sync(0xFFFFFFFFu, pred);
  if (mask == 0u) return;
  const int leader = __ffs(mask) - 1;
  uint32_t base = 0u;
  if (lane == leader) {
    base = atomicAdd(s_cand_cnt, static_cast<uint32_t>(__popc(mask)));
  }
  base = __shfl_sync(0xFFFFFFFFu, base, leader);
  if (pred) {
    const uint32_t pos =
        base + static_cast<uint32_t>(__popc(mask & lane_lt_mask));
    if (pos < static_cast<uint32_t>(kStreamStageCap)) {
      s_stage_key[pos] = key;
      s_stage_idx[pos] = col;
    }
  }
}

__device__ __forceinline__ void find_pivot_bin_256_4way(
    const uint32_t (*s_hist)[256],
    volatile uint32_t* s_warp_sums,
    uint32_t rem,
    int tid,
    int lane,
    int warp_id,
    volatile uint32_t* s_pivot_bin,
    volatile uint32_t* s_gt_count,
    volatile uint32_t* s_eq_count,
    uint32_t& out_pivot,
    uint32_t& out_gt,
    uint32_t& out_eq) {
  if (tid == 0) {
    *s_pivot_bin = 0u;
    *s_gt_count = 0u;
    *s_eq_count = 0u;
  }
  uint32_t b = 0u, c = 0u, wexc = 0u;
  if (tid < 256) {
    b = static_cast<uint32_t>(255 - tid);
    c = s_hist[0][b] + s_hist[1][b] + s_hist[2][b] + s_hist[3][b];
    uint32_t winc = c;
#pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
      const uint32_t n = __shfl_up_sync(0xFFFFFFFFu, winc, off);
      if (lane >= off) winc += n;
    }
    wexc = winc - c;
    if (lane == 31) s_warp_sums[warp_id] = winc;
  }
  __syncthreads();

  if (warp_id == 0) {
    uint32_t v = (lane < 8) ? s_warp_sums[lane] : 0u;
    const uint32_t orig = v;
#pragma unroll
    for (int off = 1; off < 8; off <<= 1) {
      const uint32_t n = __shfl_up_sync(0xFFFFFFFFu, v, off);
      if (lane >= off) v += n;
    }
    if (lane < 8) s_warp_sums[lane] = v - orig;
  }
  __syncthreads();

  if (tid < 256) {
    const uint32_t g0 = s_warp_sums[warp_id] + wexc;
    const uint32_t g1 = g0 + c;
    if (g0 < rem && rem <= g1) {
      *s_pivot_bin = b;
      *s_gt_count = g0;
      *s_eq_count = c;
    }
  }
  __syncthreads();

  out_pivot = *s_pivot_bin;
  out_gt = *s_gt_count;
  out_eq = *s_eq_count;
  __syncthreads();
}

// Fast SMEM merger: 1-pass FP16-bin10 (`1024` bins -> narrows 5K elements down
// to ~100 elements in 1 contention-free pass!), then 8-bit exact tie refinement
// ONLY over elements in `bin10 == piv10` + in-place `s_free_slot` compaction!
__device__ __noinline__ uint32_t merge_smem_topk_fp10(
    StreamSmem& s,
    int topk,
    int n_stage,
    int tid,
    int lane,
    int warp_id,
    uint32_t lane_lt_mask) {
  // Step 1: 1-pass 10-bit FP16 histogram (`1024` bins = 2 stores/thread zero)
  zero_smem_u32<kBins10>(s.aux.hist10, tid);
  __syncthreads();

  for (int i = tid; i < topk; i += kThreads) {
    atomicAdd(&s.aux.hist10[ordered_u32_to_bin10(s.top_key[i])], 1u);
  }
  for (int i = tid; i < n_stage; i += kThreads) {
    atomicAdd(&s.aux.hist10[ordered_u32_to_bin10(s.stage_key[i])], 1u);
  }
  __syncthreads();

  uint32_t piv10 = 0u, gt10 = 0u, eq10 = 0u;
  find_pivot_bin<kBins10>(
      s.aux.hist10, s.warp_buf, static_cast<uint32_t>(topk), tid, lane, warp_id,
      &s.pivot_bin, &s.gt_count, &s.eq_count, piv10, gt10, eq10);
  uint32_t rem = static_cast<uint32_t>(topk) - gt10;

  bool exact_bin10 = (rem == eq10);
  bool exact_u32 = false;
  uint32_t cutoff_u32 = 0u;

  if (!exact_bin10) {
    // Refine ONLY the ~100 elements with ordered_u32_to_bin10(k) == piv10!
    // Compute OR-diff across matching elements to skip constant bytes!
    uint32_t local_min_k = 0xFFFFFFFFu;
    uint32_t local_max_k = 0u;
    for (int i = tid; i < topk; i += kThreads) {
      const uint32_t k = s.top_key[i];
      if (ordered_u32_to_bin10(k) == piv10) {
        local_min_k = min(local_min_k, k);
        local_max_k = max(local_max_k, k);
      }
    }
    for (int i = tid; i < n_stage; i += kThreads) {
      const uint32_t k = s.stage_key[i];
      if (ordered_u32_to_bin10(k) == piv10) {
        local_min_k = min(local_min_k, k);
        local_max_k = max(local_max_k, k);
      }
    }
    const uint32_t bmin =
        block_reduce_min_u32(local_min_k, s.warp_buf, lane, warp_id);
    // Max via ~min(~x) to avoid extra helper!
    const uint32_t bmax =
        ~block_reduce_min_u32(~local_max_k, s.warp_buf, lane, warp_id);
    const uint32_t diff_bits = bmin ^ bmax;

    uint32_t prefix = 0u;
    uint32_t prefix_mask = 0u;
    const int rep = warp_id & 3;
    uint32_t* my_hist = &s.aux.hist256[rep][0];

#pragma unroll 1
    for (int shift = 24; shift >= 0; shift -= 8) {
      if ((diff_bits >> shift) == 0u) {
        // Every remaining active bit from `shift` upward is identical across ALL
        // elements in piv10!
        prefix |= (bmin & (0xFFu << shift));
        prefix_mask |= (0xFFu << shift);
        continue;
      }

      zero_smem_u32<1024>(&s.aux.hist256[0][0], tid);
      __syncthreads();

      for (int i = tid; i < topk; i += kThreads) {
        const uint32_t k = s.top_key[i];
        if (ordered_u32_to_bin10(k) == piv10 && (k & prefix_mask) == prefix) {
          atomicAdd(&my_hist[(k >> shift) & 0xFFu], 1u);
        }
      }
      for (int i = tid; i < n_stage; i += kThreads) {
        const uint32_t k = s.stage_key[i];
        if (ordered_u32_to_bin10(k) == piv10 && (k & prefix_mask) == prefix) {
          atomicAdd(&my_hist[(k >> shift) & 0xFFu], 1u);
        }
      }
      __syncthreads();

      uint32_t piv = 0u, gt = 0u, eq = 0u;
      find_pivot_bin_256_4way(
          s.aux.hist256, s.warp_buf, rem, tid, lane, warp_id,
          &s.pivot_bin, &s.gt_count, &s.eq_count, piv, gt, eq);
      rem -= gt;
      prefix |= (piv << shift);
      prefix_mask |= (0xFFu << shift);
      if (rem == eq) {
        exact_u32 = true;
        cutoff_u32 = prefix;
        break;
      }
    }
    if (!exact_u32) {
      cutoff_u32 = prefix;
    }
  }

  // Compaction phase: s.aux.hist* is dead; s.aux.free_slot is safe after sync.
  if (tid == 0) {
    s.drop_cnt = 0u;
    s.prom_cnt = 0u;
    s.eq_taken = 0u;
    s.cand_cnt = 0u;
  }
  __syncthreads();

  if (exact_bin10 || exact_u32) {
    uint32_t local_min = 0xFFFFFFFFu;
    const int n_top_iters = (topk + kThreads - 1) / kThreads;
    for (int it = 0; it < n_top_iters; ++it) {
      const int i = it * kThreads + tid;
      const bool valid = (i < topk);
      const uint32_t k = valid ? s.top_key[i] : 0u;
      bool keep = false;
      if (valid) {
        const uint32_t b10 = ordered_u32_to_bin10(k);
        keep = exact_bin10 ? (b10 >= piv10)
                           : ((b10 > piv10) || (b10 == piv10 && k >= cutoff_u32));
        if (keep) local_min = min(local_min, k);
      }
      const bool drop = valid && !keep;
      const uint32_t dmask = __ballot_sync(0xFFFFFFFFu, drop);
      if (dmask != 0u) {
        const int leader = __ffs(dmask) - 1;
        uint32_t base = 0u;
        if (lane == leader) {
          base = atomicAdd(&s.drop_cnt, static_cast<uint32_t>(__popc(dmask)));
        }
        base = __shfl_sync(0xFFFFFFFFu, base, leader);
        if (drop) {
          const uint32_t rank =
              static_cast<uint32_t>(__popc(dmask & lane_lt_mask));
          s.aux.free_slot[base + rank] = static_cast<uint16_t>(i);
        }
      }
    }
    __syncthreads();

    const int n_stg_iters = (n_stage + kThreads - 1) / kThreads;
    for (int it = 0; it < n_stg_iters; ++it) {
      const int i = it * kThreads + tid;
      const bool valid = (i < n_stage);
      const uint32_t k = valid ? s.stage_key[i] : 0u;
      bool prom = false;
      if (valid) {
        const uint32_t b10 = ordered_u32_to_bin10(k);
        prom = exact_bin10 ? (b10 >= piv10)
                           : ((b10 > piv10) || (b10 == piv10 && k >= cutoff_u32));
        if (prom) local_min = min(local_min, k);
      }
      const uint32_t pmask = __ballot_sync(0xFFFFFFFFu, prom);
      if (pmask != 0u) {
        const int leader = __ffs(pmask) - 1;
        uint32_t base = 0u;
        if (lane == leader) {
          base = atomicAdd(&s.prom_cnt, static_cast<uint32_t>(__popc(pmask)));
        }
        base = __shfl_sync(0xFFFFFFFFu, base, leader);
        if (prom) {
          const uint32_t rank =
              static_cast<uint32_t>(__popc(pmask & lane_lt_mask));
          const uint16_t slot = s.aux.free_slot[base + rank];
          s.top_key[slot] = k;
          s.top_idx[slot] = s.stage_idx[i];
        }
      }
    }
    __syncthreads();
    return block_reduce_min_u32(local_min, s.warp_buf, lane, warp_id);
  }

  // Exact 32-bit tie boundary at `kth_key = cutoff_u32` (within `piv10`)!
  const uint32_t kth_key = cutoff_u32;
  const int n_top_iters = (topk + kThreads - 1) / kThreads;
  for (int it = 0; it < n_top_iters; ++it) {
    const int i = it * kThreads + tid;
    const bool valid = (i < topk);
    const uint32_t k = valid ? s.top_key[i] : 0u;
    bool keep = valid && (k > kth_key);
    const bool is_eq = valid && (k == kth_key);
    const uint32_t eq_mask = __ballot_sync(0xFFFFFFFFu, is_eq);
    if (eq_mask != 0u) {
      const int leader = __ffs(eq_mask) - 1;
      uint32_t base_tkt = 0u;
      if (lane == leader) {
        base_tkt = atomicAdd(&s.eq_taken, static_cast<uint32_t>(__popc(eq_mask)));
      }
      base_tkt = __shfl_sync(0xFFFFFFFFu, base_tkt, leader);
      if (is_eq) {
        const uint32_t rank =
            static_cast<uint32_t>(__popc(eq_mask & lane_lt_mask));
        if (base_tkt + rank < rem) keep = true;
      }
    }
    const bool drop = valid && !keep;
    const uint32_t dmask = __ballot_sync(0xFFFFFFFFu, drop);
    if (dmask != 0u) {
      const int leader = __ffs(dmask) - 1;
      uint32_t base = 0u;
      if (lane == leader) {
        base = atomicAdd(&s.drop_cnt, static_cast<uint32_t>(__popc(dmask)));
      }
      base = __shfl_sync(0xFFFFFFFFu, base, leader);
      if (drop) {
        const uint32_t rank =
            static_cast<uint32_t>(__popc(dmask & lane_lt_mask));
        s.aux.free_slot[base + rank] = static_cast<uint16_t>(i);
      }
    }
  }
  __syncthreads();

  const int n_stg_iters = (n_stage + kThreads - 1) / kThreads;
  for (int it = 0; it < n_stg_iters; ++it) {
    const int i = it * kThreads + tid;
    const bool valid = (i < n_stage);
    const uint32_t k = valid ? s.stage_key[i] : 0u;
    bool prom = valid && (k > kth_key);
    const bool is_eq = valid && (k == kth_key);
    const uint32_t eq_mask = __ballot_sync(0xFFFFFFFFu, is_eq);
    if (eq_mask != 0u) {
      const int leader = __ffs(eq_mask) - 1;
      uint32_t base_tkt = 0u;
      if (lane == leader) {
        base_tkt = atomicAdd(&s.eq_taken, static_cast<uint32_t>(__popc(eq_mask)));
      }
      base_tkt = __shfl_sync(0xFFFFFFFFu, base_tkt, leader);
      if (is_eq) {
        const uint32_t rank =
            static_cast<uint32_t>(__popc(eq_mask & lane_lt_mask));
        if (base_tkt + rank < rem) prom = true;
      }
    }
    const uint32_t pmask = __ballot_sync(0xFFFFFFFFu, prom);
    if (pmask != 0u) {
      const int leader = __ffs(pmask) - 1;
      uint32_t base = 0u;
      if (lane == leader) {
        base = atomicAdd(&s.prom_cnt, static_cast<uint32_t>(__popc(pmask)));
      }
      base = __shfl_sync(0xFFFFFFFFu, base, leader);
      if (prom) {
        const uint32_t rank =
            static_cast<uint32_t>(__popc(pmask & lane_lt_mask));
        const uint16_t slot = s.aux.free_slot[base + rank];
        s.top_key[slot] = k;
        s.top_idx[slot] = s.stage_idx[i];
      }
    }
  }
  __syncthreads();
  return kth_key;
}

// Helper: filter one float4 vector and append passing elements into s_stage.
__device__ __forceinline__ void filter_f4_to_stage(
    StreamSmem& s,
    const float4& v,
    int col_base,
    bool thresh_is_nan,
    float thresh_f,
    int lane,
    uint32_t lane_lt_mask) {
  bool p0, p1, p2, p3;
  if (!thresh_is_nan) {
    p0 = (v.x > thresh_f);
    p1 = (v.y > thresh_f);
    p2 = (v.z > thresh_f);
    p3 = (v.w > thresh_f);
  } else {
    p0 = (v.x == v.x);
    p1 = (v.y == v.y);
    p2 = (v.z == v.z);
    p3 = (v.w == v.w);
  }
  if (__any_sync(0xFFFFFFFFu, p0 | p1 | p2 | p3)) {
    stage_append_bounded_warp(
        s.stage_key, s.stage_idx, &s.cand_cnt,
        p0 ? float_to_ordered_u32(v.x) : 0u, col_base + 0, p0, lane,
        lane_lt_mask);
    stage_append_bounded_warp(
        s.stage_key, s.stage_idx, &s.cand_cnt,
        p1 ? float_to_ordered_u32(v.y) : 0u, col_base + 1, p1, lane,
        lane_lt_mask);
    stage_append_bounded_warp(
        s.stage_key, s.stage_idx, &s.cand_cnt,
        p2 ? float_to_ordered_u32(v.z) : 0u, col_base + 2, p2, lane,
        lane_lt_mask);
    stage_append_bounded_warp(
        s.stage_key, s.stage_idx, &s.cand_cnt,
        p3 ? float_to_ordered_u32(v.w) : 0u, col_base + 3, p3, lane,
        lane_lt_mask);
  }
}

__global__ __launch_bounds__(kThreads, 2) void topk_stream_prefill_kernel(
    const float* __restrict__ logits,
    int64_t row_stride,
    int num_cols,
    const int32_t* __restrict__ row_starts,
    const int32_t* __restrict__ row_ends,
    int32_t* __restrict__ indices,
    int64_t out_stride,
    int topk) {
  const int r = static_cast<int>(blockIdx.x);
  const int tid = static_cast<int>(threadIdx.x);
  int s_col = (row_starts != nullptr) ? row_starts[r] : 0;
  int e_col = row_ends[r];
  if (s_col < 0) s_col = 0;
  if (s_col > num_cols) s_col = num_cols;
  if (e_col < 0) e_col = 0;
  if (e_col > num_cols) e_col = num_cols;
  const int L = (e_col > s_col) ? (e_col - s_col) : 0;

  int32_t* out_row = indices + static_cast<int64_t>(r) * out_stride;
  if (L <= topk) {
    fill_short_row(out_row, L, topk, tid);
    return;
  }

  const float* slice_ptr =
      logits + static_cast<int64_t>(r) * row_stride + static_cast<int64_t>(s_col);
  __shared__ StreamSmem s;
  const int lane = tid & 31;
  const int warp_id = tid >> 5;
  const uint32_t lane_lt_mask = get_lanemask_lt();

  const int half_k = topk >> 1;
  const int rem_k = topk - half_k;
  const int mid_start = half_k;
  const int mid_end = L - rem_k;

  // 1. Bootstrap s.top[0..topk-1] from [0, half_k) U [mid_end, L)
  uint32_t local_min = 0xFFFFFFFFu;
  for (int i = tid; i < topk; i += kThreads) {
    const int local_col = (i < half_k) ? i : (mid_end + (i - half_k));
    const uint32_t k = float_to_ordered_u32(__ldg(slice_ptr + local_col));
    s.top_key[i] = k;
    s.top_idx[i] = local_col;
    local_min = min(local_min, k);
  }
  if (tid == 0) s.cand_cnt = 0u;
  uint32_t thresh_u32 =
      block_reduce_min_u32(local_min, s.warp_buf, lane, warp_id);
  bool thresh_is_nan = (thresh_u32 == 0u);
  float thresh_f = thresh_is_nan ? 0.0f : ordered_u32_to_float(thresh_u32);

  // 2. Align middle range [mid_start, mid_end)
  const float* mid_ptr = slice_ptr + mid_start;
  const int mid_len = mid_end - mid_start;
  const uintptr_t addr = reinterpret_cast<uintptr_t>(mid_ptr);
  const int align_rem = static_cast<int>((addr >> 2) & 3u);
  const int head = (align_rem == 0) ? 0 : min(4 - align_rem, mid_len);
  const int vec_count = (mid_len - head) >> 2;
  const int tail_start = head + (vec_count << 2);
  const float4* __restrict__ vec_ptr =
      reinterpret_cast<const float4*>(mid_ptr + head);

  // 2a. Head + Tail edge scalars (warp 0)
  const int tail_len = mid_len - tail_start;
  const int edge_len = head + tail_len;
  if (edge_len > 0) {
    if (tid < 32) {
      const bool valid = (tid < edge_len);
      const int rel_col = (tid < head) ? tid : (tail_start + (tid - head));
      const float fv = valid ? __ldg(mid_ptr + rel_col) : 0.0f;
      const bool pass =
          valid && (thresh_is_nan ? (fv == fv) : (fv > thresh_f));
      const uint32_t k = pass ? float_to_ordered_u32(fv) : 0u;
      stage_append_bounded_warp(
          s.stage_key, s.stage_idx, &s.cand_cnt, k, mid_start + rel_col, pass,
          lane, lane_lt_mask);
    }
    __syncthreads();
  }

  // 2b. Leading remainder (< 4 * kThreads vectors) processed in safe 2048 steps
  int vec_rem = vec_count;
  const int rem_vecs = vec_rem & (kThreads - 1);
  if (rem_vecs > 0) {
    vec_rem -= rem_vecs;
    const int idx = vec_rem + tid;
    const bool valid = (tid < rem_vecs);
    const float4 v =
        valid ? __ldg(vec_ptr + idx) : make_float4(0.f, 0.f, 0.f, 0.f);
    const bool p0 = valid && (thresh_is_nan ? (v.x == v.x) : (v.x > thresh_f));
    const bool p1 = valid && (thresh_is_nan ? (v.y == v.y) : (v.y > thresh_f));
    const bool p2 = valid && (thresh_is_nan ? (v.z == v.z) : (v.z > thresh_f));
    const bool p3 = valid && (thresh_is_nan ? (v.w == v.w) : (v.w > thresh_f));
    if (__any_sync(0xFFFFFFFFu, p0 | p1 | p2 | p3)) {
      const int c = mid_start + head + (idx << 2);
      stage_append_bounded_warp(
          s.stage_key, s.stage_idx, &s.cand_cnt,
          p0 ? float_to_ordered_u32(v.x) : 0u, c + 0, p0, lane, lane_lt_mask);
      stage_append_bounded_warp(
          s.stage_key, s.stage_idx, &s.cand_cnt,
          p1 ? float_to_ordered_u32(v.y) : 0u, c + 1, p1, lane, lane_lt_mask);
      stage_append_bounded_warp(
          s.stage_key, s.stage_idx, &s.cand_cnt,
          p2 ? float_to_ordered_u32(v.z) : 0u, c + 2, p2, lane, lane_lt_mask);
      stage_append_bounded_warp(
          s.stage_key, s.stage_idx, &s.cand_cnt,
          p3 ? float_to_ordered_u32(v.w) : 0u, c + 3, p3, lane, lane_lt_mask);
    }
    __syncthreads();
    const uint32_t cur_cnt =
        *reinterpret_cast<const volatile uint32_t*>(&s.cand_cnt);
    __syncthreads();
    if (cur_cnt > static_cast<uint32_t>(kStreamFlushThresh)) {
      thresh_u32 = merge_smem_topk_fp10(
          s, topk, static_cast<int>(cur_cnt), tid, lane, warp_id, lane_lt_mask);
      thresh_is_nan = (thresh_u32 == 0u);
      thresh_f = thresh_is_nan ? 0.0f : ordered_u32_to_float(thresh_u32);
    }
  }

  // Catch-up single kThreads steps so vec_rem is a multiple of 4 * kThreads.
  while ((vec_rem & (4 * kThreads - 1)) != 0) {
    vec_rem -= kThreads;
    const int idx = vec_rem + tid;
    const float4 v = __ldg(vec_ptr + idx);
    filter_f4_to_stage(
        s, v, mid_start + head + (idx << 2), thresh_is_nan, thresh_f, lane,
        lane_lt_mask);
    __syncthreads();
    const uint32_t cur_cnt =
        *reinterpret_cast<const volatile uint32_t*>(&s.cand_cnt);
    __syncthreads();
    if (cur_cnt > static_cast<uint32_t>(kStreamFlushThresh)) {
      thresh_u32 = merge_smem_topk_fp10(
          s, topk, static_cast<int>(cur_cnt), tid, lane, warp_id, lane_lt_mask);
      thresh_is_nan = (thresh_u32 == 0u);
      thresh_f = thresh_is_nan ? 0.0f : ordered_u32_to_float(thresh_u32);
    }
  }

  // 2c. Main 4x-unrolled float4 backward streaming loop (8,192 floats/step,
  //     4x HBM MLP, zero-overflow rollback on adversarial ascending chunks!)
  const int step4 = 4 * kThreads;
  for (int base = vec_rem - step4; base >= 0; base -= step4) {
    const uint32_t prev_cnt =
        *reinterpret_cast<const volatile uint32_t*>(&s.cand_cnt);
    __syncthreads();
    const int idx3 = base + 3 * kThreads + tid;
    const int idx2 = base + 2 * kThreads + tid;
    const int idx1 = base + 1 * kThreads + tid;
    const int idx0 = base + 0 * kThreads + tid;
    // Issue all four 128-bit loads back-to-back for maximum HBM MLP!
    const float4 v3 = __ldg(vec_ptr + idx3);
    const float4 v2 = __ldg(vec_ptr + idx2);
    const float4 v1 = __ldg(vec_ptr + idx1);
    const float4 v0 = __ldg(vec_ptr + idx0);
    filter_f4_to_stage(
        s, v3, mid_start + head + (idx3 << 2), thresh_is_nan, thresh_f, lane,
        lane_lt_mask);
    filter_f4_to_stage(
        s, v2, mid_start + head + (idx2 << 2), thresh_is_nan, thresh_f, lane,
        lane_lt_mask);
    filter_f4_to_stage(
        s, v1, mid_start + head + (idx1 << 2), thresh_is_nan, thresh_f, lane,
        lane_lt_mask);
    filter_f4_to_stage(
        s, v0, mid_start + head + (idx0 << 2), thresh_is_nan, thresh_f, lane,
        lane_lt_mask);
    __syncthreads();

    const uint32_t cur_cnt =
        *reinterpret_cast<const volatile uint32_t*>(&s.cand_cnt);
    __syncthreads();
    if (cur_cnt <= static_cast<uint32_t>(kStreamStageCap)) {
      if (cur_cnt > static_cast<uint32_t>(kStreamFlushThresh)) {
        thresh_u32 = merge_smem_topk_fp10(
            s, topk, static_cast<int>(cur_cnt), tid, lane, warp_id,
            lane_lt_mask);
        thresh_is_nan = (thresh_u32 == 0u);
        thresh_f = thresh_is_nan ? 0.0f : ordered_u32_to_float(thresh_u32);
      }
    } else {
      // Zero-duplicate rollback: s.stage[0..prev_cnt-1] is intact!
      if (prev_cnt > 0u) {
        thresh_u32 = merge_smem_topk_fp10(
            s, topk, static_cast<int>(prev_cnt), tid, lane, warp_id,
            lane_lt_mask);
        thresh_is_nan = (thresh_u32 == 0u);
        thresh_f = thresh_is_nan ? 0.0f : ordered_u32_to_float(thresh_u32);
      } else {
        if (tid == 0) s.cand_cnt = 0u;
        __syncthreads();
      }
      // Replay the 4 sub-steps safely from L1/L2 (frees 16 regs -> 0 spills!)
#pragma unroll 1
      for (int sub = 3; sub >= 0; --sub) {
        const int sidx = base + sub * kThreads + tid;
        const float4 vs = __ldg(vec_ptr + sidx);
        filter_f4_to_stage(
            s, vs, mid_start + head + (sidx << 2), thresh_is_nan, thresh_f,
            lane, lane_lt_mask);
        __syncthreads();
        const uint32_t c_sub =
            *reinterpret_cast<const volatile uint32_t*>(&s.cand_cnt);
        __syncthreads();
        if (c_sub > static_cast<uint32_t>(kStreamFlushThresh)) {
          thresh_u32 = merge_smem_topk_fp10(
              s, topk, static_cast<int>(c_sub), tid, lane, warp_id,
              lane_lt_mask);
          thresh_is_nan = (thresh_u32 == 0u);
          thresh_f = thresh_is_nan ? 0.0f : ordered_u32_to_float(thresh_u32);
        }
      }
    }
  }

  // 3. Final merge & coalesced output write
  __syncthreads();
  const uint32_t final_cnt =
      *reinterpret_cast<const volatile uint32_t*>(&s.cand_cnt);
  if (final_cnt > 0u) {
    merge_smem_topk_fp10(
        s, topk, static_cast<int>(final_cnt), tid, lane, warp_id, lane_lt_mask);
  }
  for (int i = tid; i < topk; i += kThreads) {
    out_row[i] = s.top_idx[i];
  }
}

// ============================================================================
// Persistent per-device raw cudaMalloc Split-K workspace (zero torch::empty,
// zero cudaMemsetAsync inside CUDA graph / Green-Context capture, and 100%
// immune to Level-2 CuMemAllocator sleep/wake unmapping!).
// ============================================================================
struct SplitKWorkspace {
  float* vals = nullptr;
  int32_t* idxs = nullptr;
  int32_t* arrived = nullptr;
  int64_t cap_elems = 0;
  int64_t cap_rows = 0;
};

static constexpr int kMaxSplitKDevices = 16;
static std::mutex g_splitk_ws_mu;
static SplitKWorkspace g_splitk_ws[kMaxSplitKDevices];

static inline bool acquire_splitk_workspace(
    int dev,
    int64_t need_elems,
    int64_t need_rows,
    cudaStream_t stream,
    float*& out_vals,
    int32_t*& out_idxs,
    int32_t*& out_arrived) {
  out_vals = nullptr;
  out_idxs = nullptr;
  out_arrived = nullptr;
  if (dev < 0 || dev >= kMaxSplitKDevices) {
    return false;
  }
  std::lock_guard<std::mutex> lock(g_splitk_ws_mu);
  SplitKWorkspace& ws = g_splitk_ws[dev];
  if (ws.vals != nullptr && ws.cap_elems >= need_elems &&
      ws.cap_rows >= need_rows) {
    out_vals = ws.vals;
    out_idxs = ws.idxs;
    out_arrived = ws.arrived;
    return true;
  }

  cudaStreamCaptureStatus cap_status = cudaStreamCaptureStatusNone;
  if (cudaStreamIsCapturing(stream, &cap_status) == cudaSuccess &&
      cap_status != cudaStreamCaptureStatusNone) {
    // Never call cudaMalloc/cudaMemset during CUDA graph capture.
    return false;
  }

  // Pre-size generously on first non-capturing call (512 * 2048 = 1,048,576
  // elems = 8.4 MiB total, covers every M<=64 decode & small-M prefill graph).
  const int64_t alloc_elems = std::max<int64_t>(need_elems, int64_t{512} * 2048);
  const int64_t alloc_rows = std::max<int64_t>(need_rows, int64_t{4096});
  const int64_t seg_elems = (alloc_elems + 3) & ~int64_t{3};
  const int64_t arr_elems = (alloc_rows + 3) & ~int64_t{3};
  const size_t total_bytes =
      static_cast<size_t>(2 * seg_elems + arr_elems) * sizeof(int32_t);

  int32_t* new_base = nullptr;
  if (cudaMalloc(&new_base, total_bytes) != cudaSuccess) {
    return false;
  }
  int32_t* new_arr = new_base + 2 * seg_elems;
  if (cudaMemset(new_arr, 0, static_cast<size_t>(arr_elems) * sizeof(int32_t)) !=
      cudaSuccess) {
    cudaFree(new_base);
    return false;
  }
  // Keep old pointer alive if ever grown (rare, avoids invalidating an already
  // captured graph that still references the previous workspace!).
  ws.vals = reinterpret_cast<float*>(new_base);
  ws.idxs = new_base + seg_elems;
  ws.arrived = new_arr;
  ws.cap_elems = alloc_elems;
  ws.cap_rows = alloc_rows;

  out_vals = ws.vals;
  out_idxs = ws.idxs;
  out_arrived = ws.arrived;
  return true;
}

// ============================================================================
// Host Split-K sizing helper (100% CUDA-graph & L2-sleep safe)
// ============================================================================
static inline int choose_max_chunks(
    int64_t num_rows, int64_t num_cols, int64_t topk) {
  if (num_cols < kSplitMinL) {
    return 1;
  }
  const int64_t min_chunk = std::max<int64_t>(topk * 2, kSplitTargetChunk);
  const int64_t by_cols = std::max<int64_t>(1, num_cols / min_chunk);
  int64_t target;
  if (num_rows <= 4) {
    target = 12;  // 4 rows * 12 = 48 CTAs (exact 1.0 wave on 24-SM GreenCtx, 24K Stage-2)
  } else if (num_rows <= 8) {
    target = 8;
  } else if (num_rows <= 16) {
    target = 6;
  } else if (num_rows <= 64) {
    target = 6;  // 4 long rows * 6 = 24 CTAs (exact 24-SM GreenCtx match!)
  } else {
    target = std::max<int64_t>(1, 384 / num_rows);
  }
  return static_cast<int>(std::min<int64_t>(target, by_cols));
}

// ============================================================================
// Host C++ wrappers (100% CUDA-graph capture & replay safe)
// ============================================================================
void top_k_per_row_decode_sm120(
    const torch::Tensor& logits,
    const torch::Tensor& seq_lens,
    int64_t next_n,
    torch::Tensor& indices,
    int64_t topk) {
  TORCH_CHECK(logits.is_cuda(), "logits must be a CUDA tensor");
  TORCH_CHECK(logits.dim() == 2, "logits must be 2D [num_rows, stride0]");
  TORCH_CHECK(
      logits.scalar_type() == torch::kFloat32, "logits must be float32");
  TORCH_CHECK(
      logits.size(1) <= 1 || logits.stride(1) == 1,
      "logits must be row-major with stride(1) == 1");
  TORCH_CHECK(
      logits.size(1) <= INT32_MAX, "logits width exceeds int32 limit");

  TORCH_CHECK(seq_lens.is_cuda(), "seq_lens must be a CUDA tensor");
  TORCH_CHECK(
      seq_lens.device() == logits.device(),
      "seq_lens must be on the same device as logits");
  TORCH_CHECK(
      seq_lens.scalar_type() == torch::kInt32, "seq_lens must be int32");
  TORCH_CHECK(seq_lens.is_contiguous(), "seq_lens must be contiguous");
  TORCH_CHECK(
      seq_lens.dim() == 1 || seq_lens.dim() == 2,
      "seq_lens must be 1D [num_rows] or 2D [B, next_n]");

  TORCH_CHECK(next_n >= 1, "next_n must be >= 1, got ", next_n);
  TORCH_CHECK(topk >= 1, "topk must be >= 1, got ", topk);

  const int64_t num_rows = logits.size(0);
  const int64_t num_cols = logits.size(1);

  TORCH_CHECK(indices.is_cuda(), "indices must be a CUDA tensor");
  TORCH_CHECK(
      indices.device() == logits.device(),
      "indices must be on the same device as logits");
  TORCH_CHECK(indices.dim() == 2, "indices must be 2D [num_rows, topk]");
  TORCH_CHECK(
      indices.scalar_type() == torch::kInt32, "indices must be int32");
  TORCH_CHECK(
      indices.size(1) <= 1 || indices.stride(1) == 1,
      "indices must be row-major with stride(1) == 1");
  TORCH_CHECK(
      indices.size(0) == num_rows && indices.size(1) >= topk,
      "indices shape mismatch: expected [", num_rows, ", >=", topk, "], got [",
      indices.size(0), ", ", indices.size(1), "]");

  const int64_t sl_numel = seq_lens.numel();
  int per_row_seq_lens = 1;
  if (sl_numel == num_rows) {
    per_row_seq_lens = 1;
  } else if (
      next_n > 1 && sl_numel * next_n == num_rows &&
      (seq_lens.dim() == 1 || seq_lens.size(1) == 1)) {
    per_row_seq_lens = 0;
  } else {
    TORCH_CHECK(
        false, "seq_lens numel (", sl_numel, ") incompatible with num_rows (",
        num_rows, ") and next_n (", next_n, ")");
  }

  if (num_rows == 0) return;

  const c10::cuda::CUDAGuard device_guard(logits.device());
  const int dev = logits.get_device();
  cudaStream_t stream = c10::cuda::getCurrentCUDAStream(dev).stream();

  int max_chunks = choose_max_chunks(num_rows, num_cols, topk);
  float* ws_vals_ptr = nullptr;
  int32_t* ws_idxs_ptr = nullptr;
  int32_t* arrived_ptr = nullptr;
  if (max_chunks > 1) {
    const int64_t elems_per_buf = num_rows * max_chunks * topk;
    if (!acquire_splitk_workspace(
            dev, elems_per_buf, num_rows, stream, ws_vals_ptr, ws_idxs_ptr,
            arrived_ptr)) {
      max_chunks = 1;
    }
  } else {
    // Eagerly warm the static workspace before any CUDA graph capture begins.
    float* dummy_v = nullptr;
    int32_t* dummy_i = nullptr;
    int32_t* dummy_a = nullptr;
    acquire_splitk_workspace(dev, 1, 1, stream, dummy_v, dummy_i, dummy_a);
  }

  const dim3 grid(
      static_cast<unsigned int>(num_rows),
      static_cast<unsigned int>(max_chunks),
      1u);
  topk_fp16_decode_kernel<<<grid, kThreads, 0, stream>>>(
      logits.data_ptr<float>(),
      logits.stride(0),
      static_cast<int>(num_cols),
      seq_lens.data_ptr<int32_t>(),
      static_cast<int>(next_n),
      per_row_seq_lens,
      indices.data_ptr<int32_t>(),
      indices.stride(0),
      static_cast<int>(topk),
      max_chunks,
      ws_vals_ptr,
      ws_idxs_ptr,
      arrived_ptr);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void top_k_per_row_prefill_sm120(
    const torch::Tensor& logits,
    const c10::optional<torch::Tensor>& row_starts,
    const torch::Tensor& row_ends,
    torch::Tensor& indices,
    int64_t topk) {
  TORCH_CHECK(logits.is_cuda(), "logits must be a CUDA tensor");
  TORCH_CHECK(logits.dim() == 2, "logits must be 2D [num_rows, stride0]");
  TORCH_CHECK(
      logits.scalar_type() == torch::kFloat32, "logits must be float32");
  TORCH_CHECK(
      logits.size(1) <= 1 || logits.stride(1) == 1,
      "logits must be row-major with stride(1) == 1");
  TORCH_CHECK(
      logits.size(1) <= INT32_MAX, "logits width exceeds int32 limit");

  const int64_t num_rows = logits.size(0);
  const int64_t num_cols = logits.size(1);

  const int32_t* row_starts_ptr = nullptr;
  if (row_starts.has_value()) {
    const torch::Tensor& rs = *row_starts;
    TORCH_CHECK(rs.is_cuda(), "row_starts must be a CUDA tensor");
    TORCH_CHECK(
        rs.device() == logits.device(),
        "row_starts must be on the same device as logits");
    TORCH_CHECK(rs.dim() == 1, "row_starts must be 1D [num_rows]");
    TORCH_CHECK(rs.scalar_type() == torch::kInt32, "row_starts must be int32");
    TORCH_CHECK(rs.is_contiguous(), "row_starts must be contiguous");
    TORCH_CHECK(
        rs.size(0) == num_rows, "row_starts length (", rs.size(0),
        ") != num_rows (", num_rows, ")");
    row_starts_ptr = rs.data_ptr<int32_t>();
  }

  TORCH_CHECK(row_ends.is_cuda(), "row_ends must be a CUDA tensor");
  TORCH_CHECK(
      row_ends.device() == logits.device(),
      "row_ends must be on the same device as logits");
  TORCH_CHECK(row_ends.dim() == 1, "row_ends must be 1D [num_rows]");
  TORCH_CHECK(row_ends.scalar_type() == torch::kInt32, "row_ends must be int32");
  TORCH_CHECK(row_ends.is_contiguous(), "row_ends must be contiguous");
  TORCH_CHECK(
      row_ends.size(0) == num_rows, "row_ends length (", row_ends.size(0),
      ") != num_rows (", num_rows, ")");

  TORCH_CHECK(topk >= 1, "topk must be >= 1, got ", topk);

  TORCH_CHECK(indices.is_cuda(), "indices must be a CUDA tensor");
  TORCH_CHECK(
      indices.device() == logits.device(),
      "indices must be on the same device as logits");
  TORCH_CHECK(indices.dim() == 2, "indices must be 2D [num_rows, topk]");
  TORCH_CHECK(
      indices.scalar_type() == torch::kInt32, "indices must be int32");
  TORCH_CHECK(
      indices.size(1) <= 1 || indices.stride(1) == 1,
      "indices must be row-major with stride(1) == 1");
  TORCH_CHECK(
      indices.size(0) == num_rows && indices.size(1) >= topk,
      "indices shape mismatch: expected [", num_rows, ", >=", topk, "], got [",
      indices.size(0), ", ", indices.size(1), "]");

  if (num_rows == 0) return;

  const c10::cuda::CUDAGuard device_guard(logits.device());
  cudaStream_t stream =
      c10::cuda::getCurrentCUDAStream(logits.get_device()).stream();

  // Large-M long prefill: 1-Pass 4x-unrolled Threshold-Pruned Streaming
  // (ZERO global workspace, 1.0x HBM pass at ~1,500+ GB/s!).
  if (num_rows >= 128 && num_cols >= 65536 && topk <= kStreamMaxTopK) {
    topk_stream_prefill_kernel<<<
        static_cast<unsigned int>(num_rows), kThreads, 0, stream>>>(
        logits.data_ptr<float>(),
        logits.stride(0),
        static_cast<int>(num_cols),
        row_starts_ptr,
        row_ends.data_ptr<int32_t>(),
        indices.data_ptr<int32_t>(),
        indices.stride(0),
        static_cast<int>(topk));
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return;
  }

  // Short/medium prefill (incl. 1-pass reg-cached L <= 4096) & small-M long prefill
  const int dev = logits.get_device();
  int max_chunks = choose_max_chunks(num_rows, num_cols, topk);
  float* ws_vals_ptr = nullptr;
  int32_t* ws_idxs_ptr = nullptr;
  int32_t* arrived_ptr = nullptr;
  if (max_chunks > 1) {
    const int64_t elems_per_buf = num_rows * max_chunks * topk;
    if (!acquire_splitk_workspace(
            dev, elems_per_buf, num_rows, stream, ws_vals_ptr, ws_idxs_ptr,
            arrived_ptr)) {
      max_chunks = 1;
    }
  }

  const dim3 grid(
      static_cast<unsigned int>(num_rows),
      static_cast<unsigned int>(max_chunks),
      1u);
  topk_fp16_prefill_kernel<<<grid, kThreads, 0, stream>>>(
      logits.data_ptr<float>(),
      logits.stride(0),
      static_cast<int>(num_cols),
      row_starts_ptr,
      row_ends.data_ptr<int32_t>(),
      indices.data_ptr<int32_t>(),
      indices.stride(0),
      static_cast<int>(topk),
      max_chunks,
      ws_vals_ptr,
      ws_idxs_ptr,
      arrived_ptr);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

}  // namespace flan_topk_per_row

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def(
      "top_k_per_row_decode_sm120",
      &flan_topk_per_row::top_k_per_row_decode_sm120,
      "SM120 Wave B7.1 hybrid FP16-bin11 Split-K + 1-pass streaming per-row top-k (decode)",
      py::arg("logits"),
      py::arg("seq_lens"),
      py::arg("next_n"),
      py::arg("indices"),
      py::arg("topk"));
  m.def(
      "top_k_per_row_prefill_sm120",
      &flan_topk_per_row::top_k_per_row_prefill_sm120,
      "SM120 Wave B7.1 hybrid FP16-bin11 Split-K + 1-pass streaming per-row top-k (prefill)",
      py::arg("logits"),
      py::arg("row_starts"),
      py::arg("row_ends"),
      py::arg("indices"),
      py::arg("topk"));
}
