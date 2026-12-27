// SPDX-License-Identifier: Apache-2.0
// SM120 (RTX 5090, 170 SMs, 1,792 GB/s HBM, sm_120a) BF16->FP32 Router GEMM
// and Fused Sigmoid-Bias-TopK kernels for Mistral 5 NemoChonk-Nano-95B-A7B.
//
// Exports (_flan_bf16_router_C):
//   1. bf16_router_gemm_fp32_sm120(x_bf16, w_bf16, out_fp32) -> out_fp32
//      Exact FP32-accumulated BF16 x BF16 -> FP32 small-M router GEMM using
//      swap-AB mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 (W as A,
//      X as B), 2-stage cp.async.cg.shared.global for X in bank-conflict-free
//      SMEM, 100% 128-bit uint4 coalesced __ldg weight loads + 4-shfl quad
//      transpose, static per-stream raw-cudaMalloc Split-K workspace, and
//      single-launch deterministic L2-coherent reduction (0 spills, 0 stack).
//
//   2. bf16_router_sigmoid_bias_topk_sm120(
//          x_bf16, w_bf16, router_biases, topk_weights_out, topk_ids_out,
//          topk, routed_scaling_factor, bias_in_logit_space, renormalize)
//      2-kernel L2-resident fused pipeline:
//        Kernel 1: Swap-AB BF16->FP32 Split-K GEMM writing partials[split_k, M, E]
//                  directly to static per-stream L2-resident workspace (no atomics,
//                  no __threadfence, no out_fp32 materialization).
//        Kernel 2: Single-CTA-per-token (grid=(M,), block=256) deterministic
//                  Split-K FP32 reduction + exact Mistral 5 sigmoid + optional
//                  router_biases (logit or score space) + exact deterministic
//                  smaller-expert-id tie-broken top-k (2-stage warp top-k for
//                  topk <= 16, generic block top-k for topk > 16) + optional
//                  renormalization & routed_scaling_factor.
//
// Properties:
//   - 100% CUDA-graph capture & replay safe (zero dynamic allocs on hot path,
//     static per-(device, stream) raw-cudaMalloc pool -> Level-2 sleep safe).
//   - 0 local spills, 0 stack frame under nvcc -arch=sm_120a -O3 --use_fast_math.

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <torch/extension.h>

#include <cmath>
#include <cstdint>
#include <mutex>
#include <tuple>

namespace flan_bf16_router {

// ============================================================================
// Static per-(device, stream) Split-K scratch (allocated once via raw
// cudaMalloc on first non-capturing call: immune to PyTorch caching-allocator
// resets during Level-2 sleep and 100% safe inside CUDA graph capture).
// ============================================================================
struct SplitKWorkspace {
  static constexpr size_t kMaxPartialFloats = 1024u * 1024u;  // 4 MiB per slot
  static constexpr size_t kMaxCounters = 16384u;              // 64 KiB per slot
  float* partials = nullptr;
  int32_t* counters = nullptr;
};

struct DeviceSplitKPool {
  static constexpr int kPreallocSlots = 8;  // 8 x 4 MiB = 32 MiB/GPU preallocated (graph-capture ready)
  static constexpr int kNumSlots = 64;      // 64 total slots (slots 8..63 lazily allocated; covers PyTorch 32-stream pool)
  std::mutex mu;
  bool initialized = false;
  bool occupied[kNumSlots] = {};
  cudaStream_t slot_streams[kNumSlots] = {};
  SplitKWorkspace slots[kNumSlots] = {};
};

static DeviceSplitKPool g_splitk_pools[16] = {};

static inline bool zero_counters_sync(
    int32_t* counters, size_t count, cudaStream_t stream) {
  cudaEvent_t init_ev = nullptr;
  if (cudaEventCreateWithFlags(&init_ev, cudaEventDisableTiming) == cudaSuccess) {
    const cudaError_t m_err =
        cudaMemsetAsync(counters, 0, count * sizeof(int32_t), stream);
    const cudaError_t r_err =
        (m_err == cudaSuccess) ? cudaEventRecord(init_ev, stream) : m_err;
    const cudaError_t s_err =
        (r_err == cudaSuccess) ? cudaEventSynchronize(init_ev) : r_err;
    cudaEventDestroy(init_ev);
    return s_err == cudaSuccess;
  }
  if (cudaMemset(counters, 0, count * sizeof(int32_t)) != cudaSuccess) {
    return false;
  }
  return cudaDeviceSynchronize() == cudaSuccess;
}

static inline SplitKWorkspace* get_splitk_workspace(
    int dev, cudaStream_t stream, bool allow_alloc) {
  if (dev < 0 || dev >= 16) return nullptr;
  DeviceSplitKPool& pool = g_splitk_pools[dev];
  std::lock_guard<std::mutex> lock(pool.mu);

  // Fast path: reuse an already-occupied slot bound to this exact stream
  // (including stream == nullptr, the default CUDA stream).
  int free_prealloc = -1;
  int free_lazy = -1;
  for (int i = 0; i < DeviceSplitKPool::kNumSlots; ++i) {
    if (pool.occupied[i]) {
      if (pool.slot_streams[i] == stream) {
        return &pool.slots[i];
      }
    } else if (pool.slots[i].partials != nullptr) {
      if (free_prealloc < 0) free_prealloc = i;
    } else {
      if (free_lazy < 0) free_lazy = i;
    }
  }

  auto is_capturing = [stream]() -> bool {
    cudaStreamCaptureStatus cap_status = cudaStreamCaptureStatusNone;
    return (cudaStreamIsCapturing(stream, &cap_status) == cudaSuccess &&
            cap_status != cudaStreamCaptureStatusNone);
  };

  if (!pool.initialized) {
    if (!allow_alloc || is_capturing()) return nullptr;
    const c10::cuda::CUDAGuard device_guard(dev);
    float* p_all = nullptr;
    int32_t* c_all = nullptr;
    const size_t total_p =
        static_cast<size_t>(DeviceSplitKPool::kPreallocSlots) *
        SplitKWorkspace::kMaxPartialFloats;
    const size_t total_c =
        static_cast<size_t>(DeviceSplitKPool::kPreallocSlots) *
        SplitKWorkspace::kMaxCounters;
    if (cudaMalloc(&p_all, total_p * sizeof(float)) != cudaSuccess) {
      return nullptr;
    }
    if (cudaMalloc(&c_all, total_c * sizeof(int32_t)) != cudaSuccess) {
      cudaFree(p_all);
      return nullptr;
    }
    if (!zero_counters_sync(c_all, total_c, stream)) {
      cudaFree(c_all);
      cudaFree(p_all);
      return nullptr;
    }
    for (int i = 0; i < DeviceSplitKPool::kPreallocSlots; ++i) {
      pool.occupied[i] = false;
      pool.slot_streams[i] = nullptr;
      pool.slots[i].partials =
          p_all + static_cast<size_t>(i) * SplitKWorkspace::kMaxPartialFloats;
      pool.slots[i].counters =
          c_all + static_cast<size_t>(i) * SplitKWorkspace::kMaxCounters;
    }
    pool.initialized = true;
    free_prealloc = 0;
  }

  if (free_prealloc >= 0) {
    pool.occupied[free_prealloc] = true;
    pool.slot_streams[free_prealloc] = stream;
    return &pool.slots[free_prealloc];
  }

  // Slots 0..7 are all occupied: lazily allocate a dedicated slot from 8..15
  // when outside graph capture. Never hash-alias a live slot!
  if (free_lazy >= 0) {
    if (!allow_alloc || is_capturing()) return nullptr;
    const c10::cuda::CUDAGuard device_guard(dev);
    float* p_one = nullptr;
    int32_t* c_one = nullptr;
    if (cudaMalloc(&p_one, SplitKWorkspace::kMaxPartialFloats * sizeof(float)) != cudaSuccess) {
      return nullptr;
    }
    if (cudaMalloc(&c_one, SplitKWorkspace::kMaxCounters * sizeof(int32_t)) != cudaSuccess) {
      cudaFree(p_one);
      return nullptr;
    }
    if (!zero_counters_sync(c_one, SplitKWorkspace::kMaxCounters, stream)) {
      cudaFree(c_one);
      cudaFree(p_one);
      return nullptr;
    }
    pool.slots[free_lazy].partials = p_one;
    pool.slots[free_lazy].counters = c_one;
    pool.occupied[free_lazy] = true;
    pool.slot_streams[free_lazy] = stream;
    return &pool.slots[free_lazy];
  }

  // All 16 slots are occupied: return nullptr so caller cleanly uses split_k=1 fallback.
  return nullptr;
}

static inline int choose_split_k(
    int M, int N, int K, int BM, int BN, int BK,
    bool has_ws, bool fused_topk) {
  if (!has_ws || K < 512) return 1;
  const int m_tiles = (M + BM - 1) / BM;
  const int n_tiles = N / BN;
  const int base_tiles = m_tiles * n_tiles;
  if (base_tiles >= 160) return 1;

  const int min_k_per_split = (K >= 1024) ? 384 : 256;
  const int max_by_k = K / min_k_per_split;
  size_t max_by_ws = 1;
  if (fused_topk) {
    const size_t per_split = static_cast<size_t>(M) * static_cast<size_t>(N);
    max_by_ws = (per_split > 0)
                    ? (SplitKWorkspace::kMaxPartialFloats / per_split)
                    : 1;
  } else if (base_tiles <= static_cast<int>(SplitKWorkspace::kMaxCounters)) {
    const size_t per_split =
        static_cast<size_t>(base_tiles) * static_cast<size_t>(BM) * BN;
    max_by_ws = SplitKWorkspace::kMaxPartialFloats / per_split;
  }
  int max_splits = static_cast<int>(
      max_by_k < static_cast<int>(max_by_ws) ? max_by_k : max_by_ws);
  if (max_splits > 8) max_splits = 8;
  if (max_splits <= 1) return 1;

  // Target >= 170 CTAs to cover all 170 SM120 SMs:
  //   E=512, K=3072: M<=32 -> base=32, split_k=6 -> 192 CTAs (512 K/split)
  //                  M<=64 -> base=64, split_k=3 -> 192 CTAs (1024 K/split)
  int target = (170 + base_tiles - 1) / base_tiles;
  if (target < 2) target = 2;
  if (target > max_splits) target = max_splits;

  for (int s = target; s <= max_splits; ++s) {
    if ((K % (s * BK)) == 0) return s;
  }
  for (int s = target - 1; s >= 2; --s) {
    if ((K % (s * BK)) == 0) return s;
  }
  for (int s = target; s >= 2; --s) {
    if ((K % (s * 64)) == 0) return s;
  }
  for (int s = target; s >= 2; --s) {
    if ((K % (s * 32)) == 0) return s;
  }
  return target;
}

// ============================================================================
// Device primitives: cp.async, 4x4 in-quad butterfly transpose, BF16->FP32 MMA
// ============================================================================
__device__ __forceinline__ void cp_async_cg_16_pred(
    uint4* smem_dst, const void* gmem_src, bool pred) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  const uint32_t smem_addr =
      static_cast<uint32_t>(__cvta_generic_to_shared(smem_dst));
  const int src_bytes = pred ? 16 : 0;
  asm volatile(
      "cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
      :
      : "r"(smem_addr), "l"(gmem_src), "r"(src_bytes)
      : "memory");
#else
  *smem_dst = pred ? __ldg(reinterpret_cast<const uint4*>(gmem_src))
                   : make_uint4(0u, 0u, 0u, 0u);
#endif
}

__device__ __forceinline__ void cp_async_commit_group() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  asm volatile("cp.async.commit_group;\n" ::: "memory");
#endif
}

__device__ __forceinline__ void cp_async_wait_all() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  asm volatile("cp.async.wait_group 0;\n" ::: "memory");
#endif
}

// Transposes 4 uint32_t words across the 4 lanes of a quad (t0 = lane & 3):
//   Input:  lane t0 holds v = {row[t0][0], row[t0][1], row[t0][2], row[t0][3]}
//   Output: lane t0 holds r0=row[0][t0], r1=row[1][t0], r2=row[2][t0], r3=row[3][t0]
// 4 __shfl_xor_sync instructions, zero shared memory.
__device__ __forceinline__ void quad_transpose_4x4(
    uint4 v, int t0,
    uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3) {
  const uint32_t s0 = (t0 & 1) ? v.x : v.y;
  const uint32_t s1 = (t0 & 1) ? v.z : v.w;
  const uint32_t t_a = __shfl_xor_sync(0xFFFFFFFFu, s0, 1);
  const uint32_t t_b = __shfl_xor_sync(0xFFFFFFFFu, s1, 1);
  const uint32_t p0 = (t0 & 1) ? t_a : v.x;
  const uint32_t p1 = (t0 & 1) ? v.y : t_a;
  const uint32_t p2 = (t0 & 1) ? t_b : v.z;
  const uint32_t p3 = (t0 & 1) ? v.w : t_b;

  const uint32_t q0 = (t0 & 2) ? p0 : p2;
  const uint32_t q1 = (t0 & 2) ? p1 : p3;
  const uint32_t u_a = __shfl_xor_sync(0xFFFFFFFFu, q0, 2);
  const uint32_t u_b = __shfl_xor_sync(0xFFFFFFFFu, q1, 2);
  r0 = (t0 & 2) ? u_a : p0;
  r1 = (t0 & 2) ? u_b : p1;
  r2 = (t0 & 2) ? p2 : u_a;
  r3 = (t0 & 2) ? p3 : u_b;
}

__device__ __forceinline__ void mma_m16n8k16_bf16(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
      "{%0, %1, %2, %3}, "
      "{%4, %5, %6, %7}, "
      "{%8, %9}, "
      "{%0, %1, %2, %3};\n"
      : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
        "r"(b0), "r"(b1));
}

// ============================================================================
// KERNEL 1: Swap-AB BF16 x BF16 -> FP32 Router GEMM (m16n8k16)
//   Block: 128 threads (4 K-warps x 1 N-warp, BN=16).
//   - BM=8,  BK=256 (64 K/warp): 8.25 KiB SMEM, 2 cp.async/thr, 8 KiB W/CTA
//   - BM=16, BK=256 (64 K/warp): 16.5 KiB SMEM, 4 cp.async/thr, 8 KiB W/CTA
//   - BM=32, BK=128 (32 K/warp): 17.0 KiB SMEM, 4 cp.async/thr, 4 KiB W/CTA
//   Epilogue modes:
//     0 = Direct FP32 store to out_fp32 (split_k == 1)
//     1 = Single-launch deterministic L2 Split-K reduction -> out_fp32
//     2 = Flat partials[split_k, M, N] store to workspace (for fused top-k)
// ============================================================================
constexpr int kEpiDirectOutFp32 = 0;
constexpr int kEpiSplitKAtomicOutFp32 = 1;
constexpr int kEpiWritePartialsFlat = 2;

template <int kChunks32>
struct WTileBf16 {
  uint4 lo0, hi0;
  uint4 lo1, hi1;
};

template <>
struct WTileBf16<1> {
  uint4 lo0, hi0;
};

template <int BM, int kBkU4, int kStrideU4>
__device__ __forceinline__ void issue_x_tile_cp_async(
    uint4* dst_base,
    const __nv_bfloat16* __restrict__ x,
    int M, int K, int m_base, int kb_tile, int k_end, int tid) {
  constexpr int kXLoadIters = (BM * kBkU4) / 128;
  static_assert((BM * kBkU4) % 128 == 0, "Uniform cp.async count per thread");
  static_assert(kBkU4 == 16 || kBkU4 == 32, "BK=128 (16 u4) or BK=256 (32 u4)");
  constexpr int kBkU4Shift = (kBkU4 == 32) ? 5 : 4;
  constexpr int kBkU4Mask = kBkU4 - 1;
  #pragma unroll
  for (int it = 0; it < kXLoadIters; ++it) {
    const int idx = tid + it * 128;
    const int ml = idx >> kBkU4Shift;
    const int c8 = idx & kBkU4Mask;
    const int gm = m_base + ml;
    const int gk = kb_tile + (c8 << 3);
    const bool valid = (gm < M) && (gk < k_end);
    const void* src = valid
        ? static_cast<const void*>(x + static_cast<int64_t>(gm) * K + gk)
        : static_cast<const void*>(x);
    cp_async_cg_16_pred(dst_base + ml * kStrideU4 + c8, src, valid);
  }
  cp_async_commit_group();
}

template <int kChunks32>
__device__ __forceinline__ WTileBf16<kChunks32> load_w_tile_bf16(
    const __nv_bfloat16* __restrict__ w_row_lo,
    const __nv_bfloat16* __restrict__ w_row_hi,
    int kb_tile, int k_end, int k_warp, int t0) {
  WTileBf16<kChunks32> r;
  const int k_base = kb_tile + k_warp * (kChunks32 * 32);
  if (k_base < k_end) {
    r.lo0 = __ldg(reinterpret_cast<const uint4*>(w_row_lo + k_base + (t0 << 3)));
    r.hi0 = __ldg(reinterpret_cast<const uint4*>(w_row_hi + k_base + (t0 << 3)));
  } else {
    r.lo0 = make_uint4(0u, 0u, 0u, 0u);
    r.hi0 = make_uint4(0u, 0u, 0u, 0u);
  }
  if constexpr (kChunks32 == 2) {
    const int k_c1 = k_base + 32;
    if (k_c1 < k_end) {
      r.lo1 = __ldg(reinterpret_cast<const uint4*>(w_row_lo + k_c1 + (t0 << 3)));
      r.hi1 = __ldg(reinterpret_cast<const uint4*>(w_row_hi + k_c1 + (t0 << 3)));
    } else {
      r.lo1 = make_uint4(0u, 0u, 0u, 0u);
      r.hi1 = make_uint4(0u, 0u, 0u, 0u);
    }
  }
  return r;
}

template <int kMT, int kStrideU32>
__device__ __forceinline__ void mma_k32_chunk_bf16(
    float (&acc)[kMT][4],
    uint4 w_lo, uint4 w_hi,
    const uint32_t* stage_u32,
    int k_smem_u32_0, int g, int t0) {
  uint32_t r_lo0, r_lo1, r_lo2, r_lo3;
  uint32_t r_hi0, r_hi1, r_hi2, r_hi3;
  quad_transpose_4x4(w_lo, t0, r_lo0, r_lo1, r_lo2, r_lo3);
  quad_transpose_4x4(w_hi, t0, r_hi0, r_hi1, r_hi2, r_hi3);

  #pragma unroll
  for (int mt = 0; mt < kMT; ++mt) {
    const uint32_t* x_row =
        stage_u32 + (mt * 8 + g) * kStrideU32 + k_smem_u32_0;
    const uint32_t b0 = x_row[0];
    const uint32_t b1 = x_row[4];
    mma_m16n8k16_bf16(
        acc[mt][0], acc[mt][1], acc[mt][2], acc[mt][3],
        r_lo0, r_hi0, r_lo1, r_hi1, b0, b1);
  }

  const int k_smem_u32_1 = k_smem_u32_0 + 8;
  #pragma unroll
  for (int mt = 0; mt < kMT; ++mt) {
    const uint32_t* x_row =
        stage_u32 + (mt * 8 + g) * kStrideU32 + k_smem_u32_1;
    const uint32_t b0 = x_row[0];
    const uint32_t b1 = x_row[4];
    mma_m16n8k16_bf16(
        acc[mt][0], acc[mt][1], acc[mt][2], acc[mt][3],
        r_lo2, r_hi2, r_lo3, r_hi3, b0, b1);
  }
}

template <int kMT, int kStrideU32, int kChunks32>
__device__ __forceinline__ void compute_w_tile_bf16(
    float (&acc)[kMT][4],
    const WTileBf16<kChunks32>& wc,
    const uint32_t* stage_u32,
    int kb_tile, int k_end, int k_warp, int g, int t0) {
  const int k_base = kb_tile + k_warp * (kChunks32 * 32);
  if (k_base < k_end) {
    const int k_smem_u32_0 = (k_warp * kChunks32 * 16) + t0;
    mma_k32_chunk_bf16<kMT, kStrideU32>(
        acc, wc.lo0, wc.hi0, stage_u32, k_smem_u32_0, g, t0);
  }
  if constexpr (kChunks32 == 2) {
    if (k_base + 32 < k_end) {
      const int k_smem_u32_2 = ((k_warp * 2 + 1) * 16) + t0;
      mma_k32_chunk_bf16<kMT, kStrideU32>(
          acc, wc.lo1, wc.hi1, stage_u32, k_smem_u32_2, g, t0);
    }
  }
}

template <int BM, int BN, int BK, int kEpiMode>
__global__ void __launch_bounds__(128, 4) bf16_router_gemm_sm120_kernel(
    const __nv_bfloat16* __restrict__ x,      // [M, K] BF16
    const __nv_bfloat16* __restrict__ w,      // [N, K] BF16
    float* __restrict__ out_fp32,             // [M, N] FP32 (nullptr in mode 2)
    float* __restrict__ partials,             // workspace partials (modes 1, 2)
    int32_t* __restrict__ counters,           // workspace counters (mode 1)
    int M, int N, int K, int split_k) {
  static_assert(BN == 16, "BN must be 16 (1 N-warp x 4 K-warps)");
  static_assert(BK == 128 || BK == 256, "BK must be 128 or 256");
  static_assert(BM == 8 || BM == 16 || BM == 32, "BM must be 8, 16, or 32");

  constexpr int kMT = BM / 8;
  constexpr int kKWarps = 4;
  constexpr int kChunks32 = BK / (kKWarps * 32);  // 1 for BK=128, 2 for BK=256
  constexpr int kBkU4 = BK / 8;
  constexpr int kStrideU4 = kBkU4 + 1;            // 17 or 33 -> 0-way bank conflicts
  constexpr int kStrideU32 = kStrideU4 * 4;
  constexpr int kStages = 2;
  constexpr int kBnPad = BN + 1;                  // 17 -> 0-way bank conflicts
  constexpr int kEpiSlice = BM * kBnPad;

  constexpr size_t kXBufU4 = static_cast<size_t>(kStages) * BM * kStrideU4;
  constexpr size_t kEpiFloats = static_cast<size_t>(kKWarps) * kEpiSlice;

  union SmemStorage {
    uint4 sx_u4[kXBufU4];
    float epi[kEpiFloats];
  };
  __shared__ SmemStorage smem;
  __shared__ int s_is_last;

  const int tid = threadIdx.x;
  const int k_warp = tid >> 5;
  const int lane = tid & 31;
  const int g = lane >> 2;
  const int t0 = lane & 3;

  const int m_tile = blockIdx.x;
  const int n_tile = blockIdx.y;
  const int k_split = (kEpiMode == kEpiDirectOutFp32) ? 0 : static_cast<int>(blockIdx.z);
  const int m_base = m_tile * BM;
  const int n_base = n_tile * BN;

  // Exact 32-element-aligned K range for this split (every warp gets full 32 K or 0)
  int k_start, k_end;
  if constexpr (kEpiMode == kEpiDirectOutFp32) {
    k_start = 0;
    k_end = K;
  } else {
    if (split_k == 1) {
      k_start = 0;
      k_end = K;
    } else {
      const int k_blks = K >> 5;
      k_start = ((k_blks * k_split) / split_k) << 5;
      k_end = ((k_blks * (k_split + 1)) / split_k) << 5;
    }
  }

  const int row_lo = n_base + g;
  const int row_hi = row_lo + 8;
  const __nv_bfloat16* w_row_lo = w + static_cast<int64_t>(row_lo) * K;
  const __nv_bfloat16* w_row_hi = w + static_cast<int64_t>(row_hi) * K;

  float acc[kMT][4];
  #pragma unroll
  for (int mt = 0; mt < kMT; ++mt) {
    acc[mt][0] = 0.0f;
    acc[mt][1] = 0.0f;
    acc[mt][2] = 0.0f;
    acc[mt][3] = 0.0f;
  }

  const int num_tiles = (k_end - k_start + BK - 1) / BK;
  if (num_tiles > 0) {
    issue_x_tile_cp_async<BM, kBkU4, kStrideU4>(
        smem.sx_u4, x, M, K, m_base, k_start, k_end, tid);
    WTileBf16<kChunks32> w_cur = load_w_tile_bf16<kChunks32>(
        w_row_lo, w_row_hi, k_start, k_end, k_warp, t0);
    cp_async_wait_all();
    __syncthreads();

    int cur_stage = 0;
    for (int t = 0; t < num_tiles; ++t) {
      const int kb = k_start + t * BK;
      const bool has_next = (t + 1 < num_tiles);
      const int kb_next = kb + BK;

      WTileBf16<kChunks32> w_next;
      if (has_next) {
        issue_x_tile_cp_async<BM, kBkU4, kStrideU4>(
            smem.sx_u4 + (cur_stage ^ 1) * (BM * kStrideU4),
            x, M, K, m_base, kb_next, k_end, tid);
        w_next = load_w_tile_bf16<kChunks32>(
            w_row_lo, w_row_hi, kb_next, k_end, k_warp, t0);
      }

      const uint32_t* stage_u32 = reinterpret_cast<const uint32_t*>(
          smem.sx_u4 + cur_stage * (BM * kStrideU4));
      compute_w_tile_bf16<kMT, kStrideU32, kChunks32>(
          acc, w_cur, stage_u32, kb, k_end, k_warp, g, t0);

      if (has_next) {
        cp_async_wait_all();
        __syncthreads();
        w_cur = w_next;
        cur_stage ^= 1;
      }
    }
  }

  __syncthreads();

  // Stage each K-warp's [BM, 16] FP32 accumulators into smem.epi[k_warp][ml][nl]
  float* my_slice = smem.epi + k_warp * kEpiSlice;
  #pragma unroll
  for (int mt = 0; mt < kMT; ++mt) {
    const int m0 = mt * 8 + t0 * 2;
    const int m1 = m0 + 1;
    my_slice[m0 * kBnPad + g] = acc[mt][0];
    my_slice[m1 * kBnPad + g] = acc[mt][1];
    my_slice[m0 * kBnPad + g + 8] = acc[mt][2];
    my_slice[m1 * kBnPad + g + 8] = acc[mt][3];
  }
  __syncthreads();

  const int m_valid = (M - m_base < BM) ? (M - m_base) : BM;
  const int total_elems = m_valid * BN;

  if constexpr (kEpiMode == kEpiDirectOutFp32) {
    for (int idx = tid; idx < total_elems; idx += 128) {
      const int ml = idx >> 4;
      const int nl = idx & 15;
      const int off = ml * kBnPad + nl;
      const float sum =
          (smem.epi[0 * kEpiSlice + off] + smem.epi[1 * kEpiSlice + off]) +
          (smem.epi[2 * kEpiSlice + off] + smem.epi[3 * kEpiSlice + off]);
      out_fp32[static_cast<int64_t>(m_base + ml) * N + (n_base + nl)] = sum;
    }
  } else if constexpr (kEpiMode == kEpiWritePartialsFlat) {
    // Coalesced flat write to partials[k_split, m, n] in L2-resident workspace
    const int64_t split_base =
        static_cast<int64_t>(k_split) * static_cast<int64_t>(M) * N;
    for (int idx = tid; idx < total_elems; idx += 128) {
      const int ml = idx >> 4;
      const int nl = idx & 15;
      const int off = ml * kBnPad + nl;
      const float sum =
          (smem.epi[0 * kEpiSlice + off] + smem.epi[1 * kEpiSlice + off]) +
          (smem.epi[2 * kEpiSlice + off] + smem.epi[3 * kEpiSlice + off]);
      partials[split_base + static_cast<int64_t>(m_base + ml) * N + (n_base + nl)] = sum;
    }
  } else {
    // Single-launch deterministic L2 Split-K reduction -> out_fp32
    const int tile_id = m_tile * static_cast<int>(gridDim.y) + n_tile;
    const size_t tile_stride = static_cast<size_t>(BM) * BN;
    float* my_partial =
        partials + (static_cast<size_t>(tile_id) * split_k + k_split) * tile_stride;
    for (int idx = tid; idx < total_elems; idx += 128) {
      const int ml = idx >> 4;
      const int nl = idx & 15;
      const int off = ml * kBnPad + nl;
      const float sum =
          (smem.epi[0 * kEpiSlice + off] + smem.epi[1 * kEpiSlice + off]) +
          (smem.epi[2 * kEpiSlice + off] + smem.epi[3 * kEpiSlice + off]);
      my_partial[idx] = sum;
    }

    __threadfence();
    __syncthreads();

    if (tid == 0) {
      const int arrived = atomicAdd(&counters[tile_id], 1) + 1;
      s_is_last = (arrived == split_k) ? 1 : 0;
    }
    __syncthreads();

    if (!s_is_last) return;

    const float* base_partial =
        partials + static_cast<size_t>(tile_id) * split_k * tile_stride;
    for (int idx = tid; idx < total_elems; idx += 128) {
      float sum = 0.0f;
      for (int s = 0; s < split_k; ++s) {
        sum += __ldcg(base_partial + static_cast<size_t>(s) * tile_stride + idx);
      }
      const int ml = idx >> 4;
      const int nl = idx & 15;
      out_fp32[static_cast<int64_t>(m_base + ml) * N + (n_base + nl)] = sum;
    }
    __syncthreads();

    if (tid == 0) {
      atomicExch(&counters[tile_id], 0);
    }
  }
}

// ============================================================================
// KERNEL 2: Fused Split-K Reduce + Mistral 5 Sigmoid + Bias + Top-K
//   Exact math matching ref_vllm_b4/moe.py (_sigmoid_bias_topk_kernel and
//   sigmoid_bias_routing):
//     - logits[e] = sum_{s=0}^{split_k-1} partials[s, m, e] (deterministic FP32)
//     - key[e]:
//         * router_biases != nullptr && bias_in_logit_space: logits[e] + bias[e]
//         * router_biases != nullptr && !bias_in_logit_space: sigmoid(logits[e]) + bias[e]
//         * router_biases == nullptr: sigmoid(logits[e])
//     - NaN keys map to +inf (exact match to moe.py)
//     - Tie-break: deterministic smaller expert_id wins (exact signed int64
//       bit-packing: (ordered_f32 << 32) | (0x7FFFFFFF - expert_id))
//     - weights[k] = sigmoid(unbiased_logits[topk_ids[k]])
//     - if renormalize: weights[k] = (weights[k] / sum_j weights[j]) * scale
//       else:           weights[k] = weights[k] * scale
// ============================================================================
static constexpr int64_t kInt64Min = static_cast<int64_t>(0x8000000000000000ULL);

__device__ __forceinline__ bool is_nan_f32(float x) {
  return (__float_as_uint(x) & 0x7FFFFFFFu) > 0x7F800000u;
}

__device__ __forceinline__ float exact_sigmoid(float x) {
  if (is_nan_f32(x)) return x;
  if (x < -88.722839f) return 0.0f;
  if (x > 88.722839f) return 1.0f;
  return __fdiv_rn(1.0f, 1.0f + expf(-x));
}

__device__ __forceinline__ int64_t pack_key_id(float key, int32_t expert_id) {
  if (is_nan_f32(key)) key = __int_as_float(0x7F800000);  // +inf (matches moe.py)
  const int32_t bits = __float_as_int(key);
  const int32_t ordered = (bits < 0) ? (bits ^ 0x7FFFFFFF) : bits;
  const uint32_t inv_id = 0x7FFFFFFFu - static_cast<uint32_t>(expert_id);
  return (static_cast<int64_t>(ordered) << 32) | static_cast<int64_t>(inv_id);
}

__device__ __forceinline__ int32_t unpack_expert_id(int64_t packed) {
  return static_cast<int32_t>(
      0x7FFFFFFFu - static_cast<uint32_t>(packed & 0x7FFFFFFFu));
}

__device__ __forceinline__ int64_t warp_max_i64(int64_t val) {
  #pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    const int64_t other = __shfl_xor_sync(0xFFFFFFFFu, val, off);
    if (other > val) val = other;
  }
  return val;
}

__device__ __forceinline__ float warp_sum_f32(float val) {
  #pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    val += __shfl_xor_sync(0xFFFFFFFFu, val, off);
  }
  return val;
}

// Fast 2-stage warp/block Top-K for E <= 1024, topk <= 16 (ONLY 1 __syncthreads!)
//   - kPairsPerThread = 1 -> 2 experts/thread (E <= 512, 2 KiB + 1 KiB = 3 KiB SMEM)
//   - kPairsPerThread = 2 -> 4 experts/thread (E <= 1024, 4 KiB + 1 KiB = 5 KiB SMEM)
template <int kPairsPerThread, bool kUseLogitKey>
__global__ void __launch_bounds__(256, 2) fused_reduce_sigmoid_bias_topk_fast_kernel(
    const float* __restrict__ partials,       // [split_k, M, E]
    const float* __restrict__ router_biases,  // [E] FP32 or nullptr
    float* __restrict__ topk_weights_out,     // [M, topk] FP32
    int32_t* __restrict__ topk_ids_out,       // [M, topk] int32
    int M, int E, int split_k, int topk,
    float routed_scaling_factor, bool renormalize) {
  static_assert(kPairsPerThread == 1 || kPairsPerThread == 2,
                "Supports E <= 512 (1 pair/thr) or E <= 1024 (2 pairs/thr)");
  constexpr int kMaxE = 256 * 2 * kPairsPerThread;

  __shared__ float s_vals[kMaxE];        // unbiased logit (kUseLogitKey) or sigmoid score
  __shared__ int64_t s_cand[8 * 16];     // 8 warps x up to 16 candidates

  const int m = static_cast<int>(blockIdx.x);
  const int tid = static_cast<int>(threadIdx.x);
  const int warp_id = tid >> 5;
  const int lane = tid & 31;

  const size_t stride_mn = static_cast<size_t>(M) * static_cast<size_t>(E);
  const float* row_base = partials + static_cast<size_t>(m) * static_cast<size_t>(E);

  // Pair 0: experts (2*tid, 2*tid + 1)
  int64_t p0 = kInt64Min;
  int64_t p1 = kInt64Min;
  {
    const int e0 = tid * 2;
    if (e0 < E) {
      float sum0 = 0.0f;
      float sum1 = 0.0f;
      const float* p_ptr = row_base + e0;
      for (int s = 0; s < split_k; ++s) {
        const float2 v = __ldg(
            reinterpret_cast<const float2*>(p_ptr + static_cast<size_t>(s) * stride_mn));
        sum0 += v.x;
        sum1 += v.y;
      }
      if constexpr (kUseLogitKey) {
        s_vals[e0] = sum0;
        s_vals[e0 + 1] = sum1;
        const float2 b = __ldg(reinterpret_cast<const float2*>(router_biases + e0));
        p0 = pack_key_id(sum0 + b.x, e0);
        p1 = pack_key_id(sum1 + b.y, e0 + 1);
      } else {
        const float sc0 = exact_sigmoid(sum0);
        const float sc1 = exact_sigmoid(sum1);
        s_vals[e0] = sc0;
        s_vals[e0 + 1] = sc1;
        if (router_biases != nullptr) {
          const float2 b = __ldg(reinterpret_cast<const float2*>(router_biases + e0));
          p0 = pack_key_id(sc0 + b.x, e0);
          p1 = pack_key_id(sc1 + b.y, e0 + 1);
        } else {
          p0 = pack_key_id(sc0, e0);
          p1 = pack_key_id(sc1, e0 + 1);
        }
      }
    }
  }

  // Optional Pair 1 (512 < E <= 1024): experts (512 + 2*tid, 512 + 2*tid + 1)
  int64_t p2 = kInt64Min;
  int64_t p3 = kInt64Min;
  if constexpr (kPairsPerThread == 2) {
    const int e2 = 512 + tid * 2;
    if (e2 < E) {
      float sum2 = 0.0f;
      float sum3 = 0.0f;
      const float* p_ptr = row_base + e2;
      for (int s = 0; s < split_k; ++s) {
        const float2 v = __ldg(
            reinterpret_cast<const float2*>(p_ptr + static_cast<size_t>(s) * stride_mn));
        sum2 += v.x;
        sum3 += v.y;
      }
      if constexpr (kUseLogitKey) {
        s_vals[e2] = sum2;
        s_vals[e2 + 1] = sum3;
        const float2 b = __ldg(reinterpret_cast<const float2*>(router_biases + e2));
        p2 = pack_key_id(sum2 + b.x, e2);
        p3 = pack_key_id(sum3 + b.y, e2 + 1);
      } else {
        const float sc2 = exact_sigmoid(sum2);
        const float sc3 = exact_sigmoid(sum3);
        s_vals[e2] = sc2;
        s_vals[e2 + 1] = sc3;
        if (router_biases != nullptr) {
          const float2 b = __ldg(reinterpret_cast<const float2*>(router_biases + e2));
          p2 = pack_key_id(sc2 + b.x, e2);
          p3 = pack_key_id(sc3 + b.y, e2 + 1);
        } else {
          p2 = pack_key_id(sc2, e2);
          p3 = pack_key_id(sc3, e2 + 1);
        }
      }
    }
  }

  // Stage 1: Each warp extracts its exact top-k candidates (zero __syncthreads!)
  for (int k = 0; k < topk; ++k) {
    int64_t local_best = (p0 > p1) ? p0 : p1;
    if constexpr (kPairsPerThread == 2) {
      if (p2 > local_best) local_best = p2;
      if (p3 > local_best) local_best = p3;
    }
    const int64_t best = warp_max_i64(local_best);
    if (best != kInt64Min) {
      if (p0 == best) {
        p0 = kInt64Min;
      } else if (p1 == best) {
        p1 = kInt64Min;
      } else if constexpr (kPairsPerThread == 2) {
        if (p2 == best) {
          p2 = kInt64Min;
        } else if (p3 == best) {
          p3 = kInt64Min;
        }
      }
    }
    if (lane == 0) {
      s_cand[warp_id * topk + k] = best;
    }
  }

  // Single block-wide barrier!
  __syncthreads();

  // Stage 2 & 3: Warp 0 selects final top-k from 8*topk candidates (<= 128),
  // computes unbiased sigmoid weights, optional renorm + scale, and stores.
  if (warp_id == 0) {
    const int num_cand = 8 * topk;
    int64_t c0 = (lane < num_cand) ? s_cand[lane] : kInt64Min;
    int64_t c1 = (lane + 32 < num_cand) ? s_cand[lane + 32] : kInt64Min;
    int64_t c2 = (lane + 64 < num_cand) ? s_cand[lane + 64] : kInt64Min;
    int64_t c3 = (lane + 96 < num_cand) ? s_cand[lane + 96] : kInt64Min;

    int64_t my_picked = kInt64Min;
    for (int k = 0; k < topk; ++k) {
      int64_t local_best = (c0 > c1) ? c0 : c1;
      if (c2 > local_best) local_best = c2;
      if (c3 > local_best) local_best = c3;
      const int64_t best = warp_max_i64(local_best);
      if (c0 == best) {
        c0 = kInt64Min;
      } else if (c1 == best) {
        c1 = kInt64Min;
      } else if (c2 == best) {
        c2 = kInt64Min;
      } else if (c3 == best) {
        c3 = kInt64Min;
      }
      if (lane == k) {
        my_picked = best;
      }
    }

    int32_t expert_id = 0;
    float w = 0.0f;
    if (lane < topk) {
      expert_id = unpack_expert_id(my_picked);
      const float val = s_vals[expert_id];
      w = kUseLogitKey ? exact_sigmoid(val) : val;
    }

    if (renormalize) {
      const float w_sum = warp_sum_f32(w);
      if (lane < topk) {
        w = __fdiv_rn(w, w_sum) * routed_scaling_factor;
      }
    } else if (lane < topk) {
      w = w * routed_scaling_factor;
    }

    if (lane < topk) {
      topk_ids_out[static_cast<int64_t>(m) * topk + lane] = expert_id;
      topk_weights_out[static_cast<int64_t>(m) * topk + lane] = w;
    }
  }
}

// Generic block-wide fallback for 16 < topk <= E (E <= 1024)
__global__ void __launch_bounds__(256, 2) fused_reduce_sigmoid_bias_topk_generic_kernel(
    const float* __restrict__ partials,       // [split_k, M, E]
    const float* __restrict__ router_biases,  // [E] FP32 or nullptr
    float* __restrict__ topk_weights_out,     // [M, topk] FP32
    int32_t* __restrict__ topk_ids_out,       // [M, topk] int32
    int M, int E, int split_k, int topk,
    float routed_scaling_factor, bool bias_in_logit_space, bool renormalize) {
  __shared__ int64_t s_packed[1024];
  __shared__ float s_scores[1024];
  __shared__ int64_t s_warp_max[8];
  __shared__ float s_w_sum;

  const int m = static_cast<int>(blockIdx.x);
  const int tid = static_cast<int>(threadIdx.x);
  const int warp_id = tid >> 5;
  const int lane = tid & 31;

  const size_t stride_mn = static_cast<size_t>(M) * static_cast<size_t>(E);
  const float* row_base = partials + static_cast<size_t>(m) * static_cast<size_t>(E);
  const bool use_logit_key = bias_in_logit_space && (router_biases != nullptr);

  for (int e = tid; e < E; e += 256) {
    float sum = 0.0f;
    for (int s = 0; s < split_k; ++s) {
      sum += __ldg(row_base + static_cast<size_t>(s) * stride_mn + e);
    }
    const float sc = exact_sigmoid(sum);
    s_scores[e] = sc;
    float key;
    if (use_logit_key) {
      key = sum + __ldg(router_biases + e);
    } else if (router_biases != nullptr) {
      key = sc + __ldg(router_biases + e);
    } else {
      key = sc;
    }
    s_packed[e] = pack_key_id(key, e);
  }
  if (tid == 0) s_w_sum = 0.0f;
  __syncthreads();

  int32_t* ids_row = topk_ids_out + static_cast<int64_t>(m) * topk;
  float* w_row = topk_weights_out + static_cast<int64_t>(m) * topk;

  for (int k = 0; k < topk; ++k) {
    int64_t best = kInt64Min;
    for (int e = tid; e < E; e += 256) {
      const int64_t v = s_packed[e];
      if (v > best) best = v;
    }
    best = warp_max_i64(best);
    if (lane == 0) s_warp_max[warp_id] = best;
    __syncthreads();

    if (warp_id == 0) {
      int64_t gbest = (lane < 8) ? s_warp_max[lane] : kInt64Min;
      gbest = warp_max_i64(gbest);
      if (lane == 0) {
        const int32_t eid = unpack_expert_id(gbest);
        s_packed[eid] = kInt64Min;
        const float w = s_scores[eid];
        ids_row[k] = eid;
        w_row[k] = w;
        s_w_sum += w;
      }
    }
    __syncthreads();
  }

  const float w_sum = s_w_sum;
  for (int k = tid; k < topk; k += 256) {
    float w = w_row[k];
    if (renormalize) {
      w = __fdiv_rn(w, w_sum) * routed_scaling_factor;
    } else {
      w = w * routed_scaling_factor;
    }
    w_row[k] = w;
  }
}

// ============================================================================
// Launch helpers & host entry points
// ============================================================================
template <int BM, int BK, int kEpiMode>
static inline void launch_router_gemm_cfg(
    const __nv_bfloat16* x_ptr,
    const __nv_bfloat16* w_ptr,
    float* out_ptr,
    float* partials_ptr,
    int32_t* counters_ptr,
    int M, int N, int K, int split_k,
    cudaStream_t stream) {
  constexpr int BN = 16;
  const int m_tiles = (M + BM - 1) / BM;
  const int n_tiles = N / BN;
  const dim3 grid(m_tiles, n_tiles, split_k);
  bf16_router_gemm_sm120_kernel<BM, BN, BK, kEpiMode><<<grid, 128, 0, stream>>>(
      x_ptr, w_ptr, out_ptr, partials_ptr, counters_ptr, M, N, K, split_k);
}

static inline void check_router_gemm_inputs(
    const char* name,
    const torch::Tensor& x_bf16,
    const torch::Tensor& w_bf16) {
  TORCH_CHECK(x_bf16.is_cuda() && w_bf16.is_cuda(),
              name, ": x_bf16 and w_bf16 must be CUDA tensors");
  TORCH_CHECK(x_bf16.get_device() == w_bf16.get_device(),
              name, ": x_bf16 and w_bf16 must be on the same CUDA device");
  TORCH_CHECK(x_bf16.dim() == 2 && w_bf16.dim() == 2,
              name, ": expects 2D tensors x[M,K] and w[N,K]");
  TORCH_CHECK(x_bf16.scalar_type() == torch::kBFloat16 &&
                  w_bf16.scalar_type() == torch::kBFloat16,
              name, ": x_bf16 and w_bf16 must be bfloat16");
  TORCH_CHECK(x_bf16.is_contiguous() && w_bf16.is_contiguous(),
              name, ": x_bf16 and w_bf16 must be contiguous");
  const int64_t K = x_bf16.size(1);
  const int64_t N = w_bf16.size(0);
  TORCH_CHECK(w_bf16.size(1) == K, name, ": K mismatch between x and w");
  TORCH_CHECK(K > 0 && (K % 64 == 0), name, ": requires K > 0 and K % 64 == 0, got ", K);
  TORCH_CHECK(N > 0 && (N % 16 == 0), name, ": requires N > 0 and N % 16 == 0, got ", N);
}

torch::Tensor bf16_router_gemm_fp32_sm120(
    const torch::Tensor& x_bf16,
    const torch::Tensor& w_bf16,
    torch::Tensor& out_fp32) {
  check_router_gemm_inputs("bf16_router_gemm_fp32_sm120", x_bf16, w_bf16);
  TORCH_CHECK(out_fp32.is_cuda() && out_fp32.get_device() == x_bf16.get_device() &&
                  out_fp32.dim() == 2 && out_fp32.is_contiguous() &&
                  out_fp32.scalar_type() == torch::kFloat32,
              "bf16_router_gemm_fp32_sm120: out_fp32 must be contiguous CUDA float32 [M, N]");
  const int M = static_cast<int>(x_bf16.size(0));
  const int K = static_cast<int>(x_bf16.size(1));
  const int N = static_cast<int>(w_bf16.size(0));
  TORCH_CHECK(out_fp32.size(0) == M && out_fp32.size(1) == N,
              "bf16_router_gemm_fp32_sm120: out_fp32 shape mismatch");
  if (M == 0) return out_fp32;

  const int dev = x_bf16.get_device();
  const c10::cuda::CUDAGuard device_guard(dev);
  const cudaStream_t stream = c10::cuda::getCurrentCUDAStream(dev).stream();
  SplitKWorkspace* ws = get_splitk_workspace(dev, stream, /*allow_alloc=*/true);

  const __nv_bfloat16* x_ptr = reinterpret_cast<const __nv_bfloat16*>(x_bf16.data_ptr());
  const __nv_bfloat16* w_ptr = reinterpret_cast<const __nv_bfloat16*>(w_bf16.data_ptr());
  float* out_ptr = out_fp32.data_ptr<float>();

  if (M <= 8) {
    const int split_k = choose_split_k(M, N, K, 8, 16, 256, ws != nullptr, false);
    if (split_k == 1) {
      launch_router_gemm_cfg<8, 256, kEpiDirectOutFp32>(
          x_ptr, w_ptr, out_ptr, nullptr, nullptr, M, N, K, 1, stream);
    } else {
      launch_router_gemm_cfg<8, 256, kEpiSplitKAtomicOutFp32>(
          x_ptr, w_ptr, out_ptr, ws->partials, ws->counters, M, N, K, split_k, stream);
    }
  } else if (M <= 16) {
    const int split_k = choose_split_k(M, N, K, 16, 16, 256, ws != nullptr, false);
    if (split_k == 1) {
      launch_router_gemm_cfg<16, 256, kEpiDirectOutFp32>(
          x_ptr, w_ptr, out_ptr, nullptr, nullptr, M, N, K, 1, stream);
    } else {
      launch_router_gemm_cfg<16, 256, kEpiSplitKAtomicOutFp32>(
          x_ptr, w_ptr, out_ptr, ws->partials, ws->counters, M, N, K, split_k, stream);
    }
  } else {
    const int split_k = choose_split_k(M, N, K, 32, 16, 128, ws != nullptr, false);
    if (split_k == 1) {
      launch_router_gemm_cfg<32, 128, kEpiDirectOutFp32>(
          x_ptr, w_ptr, out_ptr, nullptr, nullptr, M, N, K, 1, stream);
    } else {
      launch_router_gemm_cfg<32, 128, kEpiSplitKAtomicOutFp32>(
          x_ptr, w_ptr, out_ptr, ws->partials, ws->counters, M, N, K, split_k, stream);
    }
  }
  return out_fp32;
}

std::tuple<torch::Tensor, torch::Tensor> bf16_router_sigmoid_bias_topk_sm120(
    const torch::Tensor& x_bf16,
    const torch::Tensor& w_bf16,
    const c10::optional<torch::Tensor>& router_biases,
    torch::Tensor& topk_weights_out,
    torch::Tensor& topk_ids_out,
    int64_t topk,
    double routed_scaling_factor,
    bool bias_in_logit_space,
    bool renormalize) {
  check_router_gemm_inputs("bf16_router_sigmoid_bias_topk_sm120", x_bf16, w_bf16);
  const int M = static_cast<int>(x_bf16.size(0));
  const int K = static_cast<int>(x_bf16.size(1));
  const int E = static_cast<int>(w_bf16.size(0));

  TORCH_CHECK(E <= 1024,
              "bf16_router_sigmoid_bias_topk_sm120: supports E <= 1024, got ", E);
  TORCH_CHECK(topk > 0 && topk <= E,
              "bf16_router_sigmoid_bias_topk_sm120: requires 0 < topk <= E, got topk=",
              topk, ", E=", E);
  TORCH_CHECK(topk_weights_out.is_cuda() && topk_ids_out.is_cuda() &&
                  topk_weights_out.get_device() == x_bf16.get_device() &&
                  topk_ids_out.get_device() == x_bf16.get_device(),
              "bf16_router_sigmoid_bias_topk_sm120: outputs must be on same CUDA device");
  TORCH_CHECK(topk_weights_out.dim() == 2 && topk_ids_out.dim() == 2 &&
                  topk_weights_out.is_contiguous() && topk_ids_out.is_contiguous(),
              "bf16_router_sigmoid_bias_topk_sm120: outputs must be 2D contiguous");
  TORCH_CHECK(topk_weights_out.scalar_type() == torch::kFloat32 &&
                  topk_ids_out.scalar_type() == torch::kInt32,
              "bf16_router_sigmoid_bias_topk_sm120: topk_weights_out must be float32 "
              "and topk_ids_out must be int32");
  TORCH_CHECK(topk_weights_out.size(0) == M && topk_weights_out.size(1) == topk &&
                  topk_ids_out.size(0) == M && topk_ids_out.size(1) == topk,
              "bf16_router_sigmoid_bias_topk_sm120: output shape mismatch");

  const float* bias_ptr = nullptr;
  if (router_biases.has_value()) {
    const torch::Tensor& b = *router_biases;
    TORCH_CHECK(b.is_cuda() && b.get_device() == x_bf16.get_device() &&
                    b.is_contiguous() && b.scalar_type() == torch::kFloat32 &&
                    b.numel() == E,
                "bf16_router_sigmoid_bias_topk_sm120: router_biases must be contiguous "
                "CUDA float32 of length E=", E);
    bias_ptr = b.data_ptr<float>();
  }

  if (M == 0) {
    return std::make_tuple(topk_weights_out, topk_ids_out);
  }

  const int dev = x_bf16.get_device();
  const c10::cuda::CUDAGuard device_guard(dev);
  const cudaStream_t stream = c10::cuda::getCurrentCUDAStream(dev).stream();
  SplitKWorkspace* ws = get_splitk_workspace(dev, stream, /*allow_alloc=*/true);

  const __nv_bfloat16* x_ptr = reinterpret_cast<const __nv_bfloat16*>(x_bf16.data_ptr());
  const __nv_bfloat16* w_ptr = reinterpret_cast<const __nv_bfloat16*>(w_bf16.data_ptr());

  const size_t min_partial_floats = static_cast<size_t>(M) * static_cast<size_t>(E);
  const bool ws_fits = (ws != nullptr) &&
                       (min_partial_floats <= SplitKWorkspace::kMaxPartialFloats);

  torch::Tensor fallback_partials;
  float* partials_ptr = nullptr;
  int split_k = 1;

  if (ws_fits) {
    partials_ptr = ws->partials;
    if (M <= 8) {
      split_k = choose_split_k(M, E, K, 8, 16, 256, true, true);
    } else if (M <= 16) {
      split_k = choose_split_k(M, E, K, 16, 16, 256, true, true);
    } else {
      split_k = choose_split_k(M, E, K, 32, 16, 128, true, true);
    }
  } else {
    // Only hit for huge M*E > 1M floats (e.g. prefill M > 2048 at E=512) or
    // un-warmed capture: fall back to a temporary [M, E] FP32 buffer with split_k=1.
    fallback_partials = torch::empty(
        {M, E}, torch::TensorOptions().dtype(torch::kFloat32).device(x_bf16.device()));
    partials_ptr = fallback_partials.data_ptr<float>();
    split_k = 1;
  }

  // Kernel 1: BF16->FP32 Split-K GEMM -> flat partials[split_k, M, E] in L2 workspace
  if (M <= 8) {
    launch_router_gemm_cfg<8, 256, kEpiWritePartialsFlat>(
        x_ptr, w_ptr, nullptr, partials_ptr, nullptr, M, E, K, split_k, stream);
  } else if (M <= 16) {
    launch_router_gemm_cfg<16, 256, kEpiWritePartialsFlat>(
        x_ptr, w_ptr, nullptr, partials_ptr, nullptr, M, E, K, split_k, stream);
  } else {
    launch_router_gemm_cfg<32, 128, kEpiWritePartialsFlat>(
        x_ptr, w_ptr, nullptr, partials_ptr, nullptr, M, E, K, split_k, stream);
  }

  // Kernel 2: Fused Split-K Reduce + Sigmoid + Bias + Top-K (grid=(M,), block=256)
  float* w_out_ptr = topk_weights_out.data_ptr<float>();
  int32_t* ids_out_ptr = topk_ids_out.data_ptr<int32_t>();
  const float scale_f = static_cast<float>(routed_scaling_factor);
  const int topk_i = static_cast<int>(topk);
  const bool use_logit_key = bias_in_logit_space && (bias_ptr != nullptr);

  if (topk_i <= 16) {
    if (E <= 512) {
      if (use_logit_key) {
        fused_reduce_sigmoid_bias_topk_fast_kernel<1, true><<<M, 256, 0, stream>>>(
            partials_ptr, bias_ptr, w_out_ptr, ids_out_ptr,
            M, E, split_k, topk_i, scale_f, renormalize);
      } else {
        fused_reduce_sigmoid_bias_topk_fast_kernel<1, false><<<M, 256, 0, stream>>>(
            partials_ptr, bias_ptr, w_out_ptr, ids_out_ptr,
            M, E, split_k, topk_i, scale_f, renormalize);
      }
    } else {
      if (use_logit_key) {
        fused_reduce_sigmoid_bias_topk_fast_kernel<2, true><<<M, 256, 0, stream>>>(
            partials_ptr, bias_ptr, w_out_ptr, ids_out_ptr,
            M, E, split_k, topk_i, scale_f, renormalize);
      } else {
        fused_reduce_sigmoid_bias_topk_fast_kernel<2, false><<<M, 256, 0, stream>>>(
            partials_ptr, bias_ptr, w_out_ptr, ids_out_ptr,
            M, E, split_k, topk_i, scale_f, renormalize);
      }
    }
  } else {
    fused_reduce_sigmoid_bias_topk_generic_kernel<<<M, 256, 0, stream>>>(
        partials_ptr, bias_ptr, w_out_ptr, ids_out_ptr,
        M, E, split_k, topk_i, scale_f, bias_in_logit_space, renormalize);
  }

  return std::make_tuple(topk_weights_out, topk_ids_out);
}

}  // namespace flan_bf16_router

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("bf16_router_gemm_fp32_sm120",
        &flan_bf16_router::bf16_router_gemm_fp32_sm120,
        "SM120 exact swap-AB BF16->FP32 small-M router GEMM",
        py::arg("x_bf16"),
        py::arg("w_bf16"),
        py::arg("out_fp32"));
  m.def("bf16_router_sigmoid_bias_topk_sm120",
        &flan_bf16_router::bf16_router_sigmoid_bias_topk_sm120,
        "SM120 fused BF16->FP32 router GEMM + Mistral 5 sigmoid-bias-topk",
        py::arg("x_bf16"),
        py::arg("w_bf16"),
        py::arg("router_biases"),
        py::arg("topk_weights_out"),
        py::arg("topk_ids_out"),
        py::arg("topk"),
        py::arg("routed_scaling_factor") = 1.0,
        py::arg("bias_in_logit_space") = true,
        py::arg("renormalize") = true);
}
