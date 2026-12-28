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
//      Wave B11 dual-path fused router pipeline:
//      - M <= 64, E <= 512, K % 256 == 0, topk <= 16, 32B-aligned x/w:
//        Single-launch fused GEMM + Split-K reduce + sigmoid + bias + top-k
//        (ZERO second kernel launch!). Uses Blackwell 256-bit weight loads
//        (ld.global.nc.L1::no_allocate[.L2::evict_first].v8.b32), register-
//        direct L1-cached X (0 SMEM X, 0 cp.async), static raw-cudaMalloc L2
//        workspace, self-resetting per-m_tile L2-coherent atom.acq_rel.gpu
//        last-CTA election (parallel Top-K across 8-row m_tiles, deadlock-free
//        on any SM count including 42-SM GreenCtx), and 2-CTA/SM 64-reg tiling:
//          * M <= 32 (or E % 128 != 0): 1D BM=8, BN=16 (kKWarps in {16,8,4})
//            with Hybrid Bitonic / 4x4 block-sorted warp Top-K.
//          * M in 33..64, E % 128 == 0: 2D BM=8, BN=128, BK=128 (1M x 8N x 2K,
//            8x L1 X reuse across N-warps) with 2-warp/tok Bitonic Top-K.
//      - M > 64 (or fallback shapes): 2-kernel L2-resident fused pipeline
//        (Split-K GEMM -> flat partials[split_k, M, E] + single-CTA-per-token
//        hardware redux.sync.max.s32 fused reduce + sigmoid + bias + top-k).
//
// Properties:
//   - 100% CUDA-graph capture & replay safe, including cold capture without
//     prior warmup (ScopedRelaxedCaptureMode + disjoint capture/eager slots in
//     static raw-cudaMalloc pool -> Level-2 sleep safe, never falls back to
//     split_k=1 under capture).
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
// Lazy per-(device, stream, capture_mode) Split-K scratch pool (zero hang):
// - Allocated lazily via raw cudaMalloc (immune to PyTorch caching-allocator
//   resets during Level-2 sleep and never touches CuMemAllocator inside
//   Green-Context CUDA graphs).
// - Uses ScopedRelaxedCaptureMode + dedicated non-blocking init stream so even
//   a first-time call inside CUDA graph capture gets a dedicated capture-owned
//   slot (NEVER falling back to split_k=1!).
// - Capture-owned slots (is_capture_slot == true) and eager-stream slots
//   (is_capture_slot == false) are strictly disjoint so replay never collides
//   with eager execution on the same or any other stream.
// ============================================================================
struct SplitKWorkspace {
  static constexpr size_t kMaxPartialFloats = 1024u * 1024u;  // 4 MiB per slot
  static constexpr size_t kMaxCounters = 16384u;              // 64 KiB per slot
  float* partials = nullptr;
  int32_t* counters = nullptr;
};

struct SplitKSlot {
  bool occupied = false;
  bool is_capture_slot = false;
  cudaStream_t stream = nullptr;
  SplitKWorkspace ws = {};
};

struct DeviceSplitKPool {
  static constexpr int kMaxSlots = 128;
  std::mutex mu;
  SplitKSlot slots[kMaxSlots] = {};
};

static DeviceSplitKPool g_splitk_pools[16] = {};

struct ScopedRelaxedCaptureMode {
  cudaStreamCaptureMode saved = cudaStreamCaptureModeRelaxed;
  bool active = false;

  explicit ScopedRelaxedCaptureMode(bool enable) {
    if (enable) {
      cudaStreamCaptureMode mode = cudaStreamCaptureModeRelaxed;
      if (cudaThreadExchangeStreamCaptureMode(&mode) == cudaSuccess) {
        saved = mode;
        active = true;
      } else {
        (void)cudaGetLastError();
      }
    }
  }

  ~ScopedRelaxedCaptureMode() {
    if (active) {
      cudaStreamCaptureMode mode = saved;
      (void)cudaThreadExchangeStreamCaptureMode(&mode);
    }
  }
};

static inline bool zero_counters_sync(
    int32_t* counters, size_t count, cudaStream_t stream, bool is_capturing) {
  const size_t bytes = count * sizeof(int32_t);
  if (is_capturing) {
    cudaStream_t init_stream = nullptr;
    if (cudaStreamCreateWithFlags(&init_stream, cudaStreamNonBlocking) != cudaSuccess) {
      return false;
    }
    const cudaError_t m_err = cudaMemsetAsync(counters, 0, bytes, init_stream);
    const cudaError_t s_err =
        (m_err == cudaSuccess) ? cudaStreamSynchronize(init_stream) : m_err;
    (void)cudaStreamDestroy(init_stream);
    return s_err == cudaSuccess;
  }
  cudaEvent_t init_ev = nullptr;
  if (cudaEventCreateWithFlags(&init_ev, cudaEventDisableTiming) == cudaSuccess) {
    const cudaError_t m_err = cudaMemsetAsync(counters, 0, bytes, stream);
    const cudaError_t r_err =
        (m_err == cudaSuccess) ? cudaEventRecord(init_ev, stream) : m_err;
    const cudaError_t s_err =
        (r_err == cudaSuccess) ? cudaEventSynchronize(init_ev) : r_err;
    (void)cudaEventDestroy(init_ev);
    return s_err == cudaSuccess;
  }
  if (cudaMemset(counters, 0, bytes) != cudaSuccess) {
    return false;
  }
  return cudaDeviceSynchronize() == cudaSuccess;
}

static inline SplitKWorkspace* get_splitk_workspace(
    int dev, cudaStream_t stream, bool allow_alloc) {
  if (dev < 0 || dev >= 16) return nullptr;
  cudaStreamCaptureStatus cap_status = cudaStreamCaptureStatusNone;
  if (cudaStreamIsCapturing(stream, &cap_status) != cudaSuccess) {
    (void)cudaGetLastError();
    return nullptr;
  }
  if (cap_status == cudaStreamCaptureStatusInvalidated) {
    return nullptr;
  }
  const bool capturing = (cap_status != cudaStreamCaptureStatusNone);

  DeviceSplitKPool& pool = g_splitk_pools[dev];
  std::lock_guard<std::mutex> lock(pool.mu);

  int free_idx = -1;
  for (int i = 0; i < DeviceSplitKPool::kMaxSlots; ++i) {
    const SplitKSlot& slot = pool.slots[i];
    if (slot.occupied) {
      if (slot.stream == stream && slot.is_capture_slot == capturing) {
        return &pool.slots[i].ws;
      }
    } else if (free_idx < 0) {
      free_idx = i;
    }
  }

  if (free_idx < 0 || !allow_alloc) {
    return nullptr;
  }

  const c10::cuda::CUDAGuard device_guard(dev);
  ScopedRelaxedCaptureMode relaxed_mode(/*enable=*/capturing);

  float* p_one = nullptr;
  int32_t* c_one = nullptr;
  if (cudaMalloc(&p_one, SplitKWorkspace::kMaxPartialFloats * sizeof(float)) != cudaSuccess) {
    (void)cudaGetLastError();
    return nullptr;
  }
  if (cudaMalloc(&c_one, SplitKWorkspace::kMaxCounters * sizeof(int32_t)) != cudaSuccess) {
    (void)cudaFree(p_one);
    (void)cudaGetLastError();
    return nullptr;
  }
  if (!zero_counters_sync(c_one, SplitKWorkspace::kMaxCounters, stream, capturing)) {
    (void)cudaFree(c_one);
    (void)cudaFree(p_one);
    (void)cudaGetLastError();
    return nullptr;
  }

  SplitKSlot& slot = pool.slots[free_idx];
  slot.ws.partials = p_one;
  slot.ws.counters = c_one;
  slot.stream = stream;
  slot.is_capture_slot = capturing;
  slot.occupied = true;
  return &slot.ws;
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

struct alignas(32) u32x8 {
  uint32_t r0, r1, r2, r3, r4, r5, r6, r7;
};

// 256-bit weight load: never pollutes SM L1 cache (preserving L1 for X reuse
// across N-warps). When kEvictL2 is true (single m_tile), also hints L2::evict_first;
// when false (multi m_tile), caches W in L2 for simultaneous broadcast across m_tiles.
template <bool kEvictL2>
__device__ __forceinline__ u32x8 ld_w_v8(const void* gmem_src) {
  u32x8 v;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200)
  if constexpr (kEvictL2) {
    asm("ld.global.nc.L1::no_allocate.L2::evict_first.v8.b32 "
        "{%0, %1, %2, %3, %4, %5, %6, %7}, [%8];\n"
        : "=r"(v.r0), "=r"(v.r1), "=r"(v.r2), "=r"(v.r3),
          "=r"(v.r4), "=r"(v.r5), "=r"(v.r6), "=r"(v.r7)
        : "l"(gmem_src));
  } else {
    asm("ld.global.nc.L1::no_allocate.v8.b32 "
        "{%0, %1, %2, %3, %4, %5, %6, %7}, [%8];\n"
        : "=r"(v.r0), "=r"(v.r1), "=r"(v.r2), "=r"(v.r3),
          "=r"(v.r4), "=r"(v.r5), "=r"(v.r6), "=r"(v.r7)
        : "l"(gmem_src));
  }
#else
  const uint4* p4 = reinterpret_cast<const uint4*>(gmem_src);
  const uint4 a = __ldg(p4);
  const uint4 b = __ldg(p4 + 1);
  v.r0 = a.x; v.r1 = a.y; v.r2 = a.z; v.r3 = a.w;
  v.r4 = b.x; v.r5 = b.y; v.r6 = b.z; v.r7 = b.w;
#endif
  return v;
}

// 256-bit L1+L2 cached activation load for X (reused across N-warps on the same SM).
__device__ __forceinline__ u32x8 ld_x_v8(const void* gmem_src) {
  u32x8 v;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200)
  asm("ld.global.nc.v8.b32 "
      "{%0, %1, %2, %3, %4, %5, %6, %7}, [%8];\n"
      : "=r"(v.r0), "=r"(v.r1), "=r"(v.r2), "=r"(v.r3),
        "=r"(v.r4), "=r"(v.r5), "=r"(v.r6), "=r"(v.r7)
      : "l"(gmem_src));
#else
  const uint4* p4 = reinterpret_cast<const uint4*>(gmem_src);
  const uint4 a = __ldg(p4);
  const uint4 b = __ldg(p4 + 1);
  v.r0 = a.x; v.r1 = a.y; v.r2 = a.z; v.r3 = a.w;
  v.r4 = b.x; v.r5 = b.y; v.r6 = b.z; v.r7 = b.w;
#endif
  return v;
}

// Non-volatile L2-coherent loads (used strictly AFTER atom.acq_rel.gpu + __syncthreads()
// + compiler barrier so ptxas freely pipelines multiple splits in parallel!).
__device__ __forceinline__ float ld_cg_f1(const float* ptr) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
  float v;
  asm("ld.global.cg.f32 %0, [%1];\n" : "=f"(v) : "l"(ptr));
  return v;
#else
  return __ldcg(ptr);
#endif
}

__device__ __forceinline__ float2 ld_cg_f2(const float* ptr) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
  float2 v;
  asm("ld.global.cg.v2.f32 {%0, %1}, [%2];\n"
      : "=f"(v.x), "=f"(v.y)
      : "l"(ptr));
  return v;
#else
  return make_float2(__ldcg(ptr), __ldcg(ptr + 1));
#endif
}

__device__ __forceinline__ float4 ld_cg_f4(const float* ptr) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
  float4 v;
  asm("ld.global.cg.v4.f32 {%0, %1, %2, %3}, [%4];\n"
      : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w)
      : "l"(ptr));
  return v;
#else
  return make_float4(__ldcg(ptr), __ldcg(ptr + 1), __ldcg(ptr + 2), __ldcg(ptr + 3));
#endif
}

__device__ __forceinline__ int32_t atomic_add_acq_rel_gpu(
    int32_t* addr, int32_t val) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
  int32_t old;
  asm volatile(
      "atom.acq_rel.gpu.global.add.s32 %0, [%1], %2;\n"
      : "=r"(old)
      : "l"(addr), "r"(val)
      : "memory");
  return old;
#else
  return atomicAdd(addr, val);
#endif
}

__device__ __forceinline__ void st_release_gpu_s32(int32_t* addr, int32_t val) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
  asm volatile(
      "st.release.gpu.global.s32 [%0], %1;\n"
      :
      : "l"(addr), "r"(val)
      : "memory");
#else
  atomicExch(addr, val);
#endif
}

// ============================================================================
// Device primitives: cp.async, 4x4 in-quad butterfly transposes, BF16->FP32 MMA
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
      const int arrived = atomic_add_acq_rel_gpu(&counters[tile_id], 1) + 1;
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
      st_release_gpu_s32(&counters[tile_id], 0);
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
static constexpr int32_t kInt32Min = static_cast<int32_t>(0x80000000u);

__device__ __forceinline__ bool is_nan_f32(float x) {
  return (__float_as_uint(x) & 0x7FFFFFFFu) > 0x7F800000u;
}

__device__ __forceinline__ float exact_sigmoid(float x) {
  if (is_nan_f32(x)) return x;
  if (x < -88.722839f) return 0.0f;
  if (x > 88.722839f) return 1.0f;
  return __fdiv_rn(1.0f, 1.0f + expf(-x));
}

// Strictly monotone signed int32 ordering over all IEEE float bit patterns with
// NaN -> +inf (exact match to moe.py) and kInt32Min strictly below -inf (-2139095041).
__device__ __forceinline__ int32_t float_to_ordered_i32(float key) {
  if (is_nan_f32(key)) key = __int_as_float(0x7F800000);  // +inf (matches moe.py)
  uint32_t u = __float_as_uint(key);
  if (u == 0x80000000u) u = 0u;  // normalize -0.0f -> +0.0f for IEEE tie-break
  const int32_t bits = static_cast<int32_t>(u);
  return (bits < 0) ? (bits ^ 0x7FFFFFFF) : bits;
}

__device__ __forceinline__ int32_t warp_reduce_max_s32(int32_t val) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  int32_t out;
  asm("redux.sync.max.s32 %0, %1, 0xffffffff;\n" : "=r"(out) : "r"(val));
  return out;
#else
  #pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    const int32_t other = __shfl_xor_sync(0xFFFFFFFFu, val, off);
    if (other > val) val = other;
  }
  return val;
#endif
}

__device__ __forceinline__ int32_t warp_reduce_min_s32(int32_t val) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  int32_t out;
  asm("redux.sync.min.s32 %0, %1, 0xffffffff;\n" : "=r"(out) : "r"(val));
  return out;
#else
  #pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    const int32_t other = __shfl_xor_sync(0xFFFFFFFFu, val, off);
    if (other < val) val = other;
  }
  return val;
#endif
}

__device__ __forceinline__ int64_t pack_key_id(float key, int32_t expert_id) {
  const int32_t ordered = float_to_ordered_i32(key);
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

// ============================================================================
// Warp-level Batcher Bitonic Sort / Merge primitives on packed int64_t
//   (ordered_f32 << 32) | (0x7FFFFFFF - expert_id)
//   - 100% exact NaN->+inf & smaller-expert-id tie-break!
//   - warp_bitonic_merge32_i64(v, asc): 5 shfl_xor steps on any 32-elem bitonic seq.
//   - warp_bitonic_sort32_i64(v, asc):  15 shfl_xor steps full 32-elem sort.
// ============================================================================
__device__ __forceinline__ int64_t bitonic_cas_i64(int64_t v, int stride, bool asc) {
  const int64_t other = __shfl_xor_sync(0xFFFFFFFFu, v, stride);
  const bool is_hi = ((static_cast<int>(threadIdx.x) & stride) != 0);
  const bool keep_max = (is_hi == asc);
  return keep_max ? ((v > other) ? v : other) : ((v < other) ? v : other);
}

__device__ __forceinline__ int64_t warp_bitonic_merge32_i64(int64_t v, bool asc) {
  v = bitonic_cas_i64(v, 16, asc);
  v = bitonic_cas_i64(v, 8, asc);
  v = bitonic_cas_i64(v, 4, asc);
  v = bitonic_cas_i64(v, 2, asc);
  v = bitonic_cas_i64(v, 1, asc);
  return v;
}

__device__ __forceinline__ int64_t warp_bitonic_sort32_i64(int64_t v, bool asc) {
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const bool desc = !asc;
  // sz = 2
  v = bitonic_cas_i64(v, 1, ((lane & 2) == 0) ^ desc);
  // sz = 4
  {
    const bool d = ((lane & 4) == 0) ^ desc;
    v = bitonic_cas_i64(v, 2, d);
    v = bitonic_cas_i64(v, 1, d);
  }
  // sz = 8
  {
    const bool d = ((lane & 8) == 0) ^ desc;
    v = bitonic_cas_i64(v, 4, d);
    v = bitonic_cas_i64(v, 2, d);
    v = bitonic_cas_i64(v, 1, d);
  }
  // sz = 16
  {
    const bool d = ((lane & 16) == 0) ^ desc;
    v = bitonic_cas_i64(v, 8, d);
    v = bitonic_cas_i64(v, 4, d);
    v = bitonic_cas_i64(v, 2, d);
    v = bitonic_cas_i64(v, 1, d);
  }
  // sz = 32
  return warp_bitonic_merge32_i64(v, asc);
}

__device__ __forceinline__ float4 load_bias_f4(const float* ptr, bool aligned16) {
  if (aligned16) {
    return __ldg(reinterpret_cast<const float4*>(ptr));
  }
  return make_float4(__ldg(ptr), __ldg(ptr + 1), __ldg(ptr + 2), __ldg(ptr + 3));
}

// Fast 2-stage warp/block Top-K for E <= 1024, topk <= 16 (ONLY 1 __syncthreads!)
// Uses hardware redux.sync.max.s32 + __ballot_sync + __ffs for 1-instruction warp
// max with mathematically exact smaller-expert-id tie-breaking (lanes & warps hold
// experts in strictly increasing ID order, so lowest set bit in ballot is always the
// strictly smallest tied expert_id!).
//   - kPairsPerThread = 1 -> 2 experts/thread (E <= 512)
//   - kPairsPerThread = 2 -> 4 experts/thread (E <= 1024)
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
  constexpr int kElemsPerThr = 2 * kPairsPerThread;

  __shared__ int32_t s_cand_key[8 * 16];
  __shared__ int32_t s_cand_eid[8 * 16];
  __shared__ float s_cand_val[8 * 16];

  const int m = static_cast<int>(blockIdx.x);
  const int tid = static_cast<int>(threadIdx.x);
  const int warp_id = tid >> 5;
  const int lane = tid & 31;

  const size_t stride_mn = static_cast<size_t>(M) * static_cast<size_t>(E);
  const float* row_base = partials + static_cast<size_t>(m) * static_cast<size_t>(E);

  // Each thread owns kElemsPerThr contiguous experts so lane l1 < l2 => e(l1) < e(l2).
  const int e_base = tid * kElemsPerThr;
  int32_t keys[kElemsPerThr];
  float vals[kElemsPerThr];
  #pragma unroll
  for (int j = 0; j < kElemsPerThr; ++j) {
    keys[j] = kInt32Min;
    vals[j] = 0.0f;
  }

  if (e_base < E) {
    if constexpr (kPairsPerThread == 1) {
      float s0 = 0.0f, s1 = 0.0f;
      const float* p_ptr = row_base + e_base;
      for (int s = 0; s < split_k; ++s) {
        const float2 v = __ldg(
            reinterpret_cast<const float2*>(p_ptr + static_cast<size_t>(s) * stride_mn));
        s0 += v.x;
        s1 += v.y;
      }
      if constexpr (kUseLogitKey) {
        vals[0] = s0;
        vals[1] = s1;
        keys[0] = float_to_ordered_i32(s0 + __ldg(router_biases + e_base + 0));
        keys[1] = float_to_ordered_i32(s1 + __ldg(router_biases + e_base + 1));
      } else {
        const float sc0 = exact_sigmoid(s0);
        const float sc1 = exact_sigmoid(s1);
        vals[0] = sc0;
        vals[1] = sc1;
        if (router_biases != nullptr) {
          keys[0] = float_to_ordered_i32(sc0 + __ldg(router_biases + e_base + 0));
          keys[1] = float_to_ordered_i32(sc1 + __ldg(router_biases + e_base + 1));
        } else {
          keys[0] = float_to_ordered_i32(sc0);
          keys[1] = float_to_ordered_i32(sc1);
        }
      }
    } else {
      float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
      const float* p_ptr = row_base + e_base;
      for (int s = 0; s < split_k; ++s) {
        const float4 v = __ldg(
            reinterpret_cast<const float4*>(p_ptr + static_cast<size_t>(s) * stride_mn));
        s0 += v.x;
        s1 += v.y;
        s2 += v.z;
        s3 += v.w;
      }
      if constexpr (kUseLogitKey) {
        vals[0] = s0; vals[1] = s1; vals[2] = s2; vals[3] = s3;
        keys[0] = float_to_ordered_i32(s0 + __ldg(router_biases + e_base + 0));
        keys[1] = float_to_ordered_i32(s1 + __ldg(router_biases + e_base + 1));
        keys[2] = float_to_ordered_i32(s2 + __ldg(router_biases + e_base + 2));
        keys[3] = float_to_ordered_i32(s3 + __ldg(router_biases + e_base + 3));
      } else {
        const float sc0 = exact_sigmoid(s0);
        const float sc1 = exact_sigmoid(s1);
        const float sc2 = exact_sigmoid(s2);
        const float sc3 = exact_sigmoid(s3);
        vals[0] = sc0; vals[1] = sc1; vals[2] = sc2; vals[3] = sc3;
        if (router_biases != nullptr) {
          keys[0] = float_to_ordered_i32(sc0 + __ldg(router_biases + e_base + 0));
          keys[1] = float_to_ordered_i32(sc1 + __ldg(router_biases + e_base + 1));
          keys[2] = float_to_ordered_i32(sc2 + __ldg(router_biases + e_base + 2));
          keys[3] = float_to_ordered_i32(sc3 + __ldg(router_biases + e_base + 3));
        } else {
          keys[0] = float_to_ordered_i32(sc0);
          keys[1] = float_to_ordered_i32(sc1);
          keys[2] = float_to_ordered_i32(sc2);
          keys[3] = float_to_ordered_i32(sc3);
        }
      }
    }
  }

  // Stage 1: Each warp extracts its exact top-k candidates with redux.sync.max.s32!
  for (int k = 0; k < topk; ++k) {
    int32_t lb = (keys[0] > keys[1]) ? keys[0] : keys[1];
    if constexpr (kPairsPerThread == 2) {
      if (keys[2] > lb) lb = keys[2];
      if (keys[3] > lb) lb = keys[3];
    }
    const int32_t best_k = warp_reduce_max_s32(lb);
    const int win_lane = __ffs(__ballot_sync(0xFFFFFFFFu, lb == best_k)) - 1;
    if (lane == win_lane) {
      const int slot = warp_id * topk + k;
      if (best_k == kInt32Min) {
        s_cand_key[slot] = kInt32Min;
        s_cand_eid[slot] = 0;
        s_cand_val[slot] = 0.0f;
      } else {
        int32_t win_e = e_base;
        float win_v = vals[0];
        if (keys[0] == best_k) {
          keys[0] = kInt32Min;
        } else if (keys[1] == best_k) {
          win_e = e_base + 1;
          win_v = vals[1];
          keys[1] = kInt32Min;
        } else if constexpr (kPairsPerThread == 2) {
          if (keys[2] == best_k) {
            win_e = e_base + 2;
            win_v = vals[2];
            keys[2] = kInt32Min;
          } else {
            win_e = e_base + 3;
            win_v = vals[3];
            keys[3] = kInt32Min;
          }
        }
        s_cand_key[slot] = best_k;
        s_cand_eid[slot] = win_e;
        s_cand_val[slot] = win_v;
      }
    }
  }

  __syncthreads();

  // Stage 2 & 3: Warp 0 merges 8*topk <= 128 candidates in contiguous (w, k) order
  // (4 contiguous slots per lane so lowest lane & lowest j always break ties by smallest eid!).
  if (warp_id == 0) {
    const int num_cand = 8 * topk;
    const int c_base = lane * 4;
    int32_t ck[4];
    int32_t ce[4];
    float cv[4];
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
      const int idx = c_base + j;
      if (idx < num_cand) {
        ck[j] = s_cand_key[idx];
        ce[j] = s_cand_eid[idx];
        cv[j] = s_cand_val[idx];
      } else {
        ck[j] = kInt32Min;
        ce[j] = 0;
        cv[j] = 0.0f;
      }
    }

    int32_t my_eid = 0;
    float my_val = 0.0f;
    for (int k = 0; k < topk; ++k) {
      int32_t lb = (ck[0] > ck[1]) ? ck[0] : ck[1];
      if (ck[2] > lb) lb = ck[2];
      if (ck[3] > lb) lb = ck[3];
      const int32_t best_k = warp_reduce_max_s32(lb);
      const int win_lane = __ffs(__ballot_sync(0xFFFFFFFFu, lb == best_k)) - 1;
      int32_t win_e = 0;
      float win_v = 0.0f;
      if (lane == win_lane) {
        if (ck[0] == best_k) {
          win_e = ce[0]; win_v = cv[0]; ck[0] = kInt32Min;
        } else if (ck[1] == best_k) {
          win_e = ce[1]; win_v = cv[1]; ck[1] = kInt32Min;
        } else if (ck[2] == best_k) {
          win_e = ce[2]; win_v = cv[2]; ck[2] = kInt32Min;
        } else {
          win_e = ce[3]; win_v = cv[3]; ck[3] = kInt32Min;
        }
      }
      win_e = __shfl_sync(0xFFFFFFFFu, win_e, win_lane);
      win_v = __shfl_sync(0xFFFFFFFFu, win_v, win_lane);
      if (lane == k) {
        my_eid = win_e;
        my_val = win_v;
      }
    }

    float w = 0.0f;
    if (lane < topk) {
      w = kUseLogitKey ? exact_sigmoid(my_val) : my_val;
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
      topk_ids_out[static_cast<int64_t>(m) * topk + lane] = my_eid;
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
// KERNEL 3 (Wave B11): Single-Launch Fused BF16->FP32 Router GEMM +
//   Split-K Reduce + Sigmoid + Bias + Top-K (1D BM=8, BN=16, 2-4 CTAs/SM)
//
// Producer: 256-bit v8.b32 L1-bypassing weight loads (L2::evict_first when
//   kSingleM == true; L2-cached across m_tiles when kSingleM == false with
//   blockIdx.x == m_tile for simultaneous L2 broadcast) + register-direct
//   L1-cached X (0 SMEM X, 0 cp.async, 0 K-loop barriers). Single-buffered W
//   holds registers <= 64 -> 2 CTAs/SM for k16 (4 CTAs/SM for k8/k4), curing
//   wave serialization on 42-SM GreenCtx while maintaining full 170/128-SM speed.
// Consumer (strictly last arriving CTA per m_tile via L2-coherent
//   atom.acq_rel.gpu on counters[m_tile] -> deadlock-free on any SM count and
//   parallel Top-K across 8-row m_tiles):
//   - kTokMode == 0 (M == 1): 16w Bitonic (k16) or 8w/4w redux (k8/k4)
//   - kTokMode == 1 (M <= 4): 4w/tok Bitonic (k16) or 2w/tok coalesced redux (k8)
//   - kTokMode == 2 (M in 5..64, k16): 2w/tok coalesced float4 + 5-step Bitonic
//   - kTokMode == 3 (M in 5..64, k8/k4): 1w/tok coalesced float4 + 4x4 register
//     sorting network + SMEM per-warp FP32 vals (0 L2 re-reads, exact tie-break).
// ============================================================================
__device__ __forceinline__ void mma_v8_bm8_bf16(
    float& acc0, float& acc1, float& acc2, float& acc3,
    const u32x8& w_lo,
    const u32x8& w_hi,
    const __nv_bfloat16* __restrict__ x,
    int M, int K, int m_base, int kb, int k_lane_off, int g) {
  const int gm = m_base + g;
  const u32x8 xv = (gm < M)
      ? ld_x_v8(x + static_cast<int64_t>(gm) * K + k_lane_off + kb)
      : u32x8{0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u};
  mma_m16n8k16_bf16(acc0, acc1, acc2, acc3, w_lo.r0, w_hi.r0, w_lo.r1, w_hi.r1, xv.r0, xv.r1);
  mma_m16n8k16_bf16(acc0, acc1, acc2, acc3, w_lo.r2, w_hi.r2, w_lo.r3, w_hi.r3, xv.r2, xv.r3);
  mma_m16n8k16_bf16(acc0, acc1, acc2, acc3, w_lo.r4, w_hi.r4, w_lo.r5, w_hi.r5, xv.r4, xv.r5);
  mma_m16n8k16_bf16(acc0, acc1, acc2, acc3, w_lo.r6, w_hi.r6, w_lo.r7, w_hi.r7, xv.r6, xv.r7);
}

template <int kKWarps, int kTokMode, bool kUseLogitKey, bool kSingleM>
__global__ void __launch_bounds__(kKWarps * 32, (kKWarps == 16) ? 2 : 4)
bf16_router_fused_single_launch_kernel(
    const __nv_bfloat16* __restrict__ x,      // [M, K] BF16 (32B aligned)
    const __nv_bfloat16* __restrict__ w,      // [E, K] BF16 (32B aligned)
    const float* __restrict__ router_biases,  // [E] FP32 or nullptr
    float* __restrict__ partials,             // [split_k, M, E] in static L2 workspace
    int32_t* __restrict__ counters,           // [m_tiles] self-resetting semaphores
    float* __restrict__ topk_weights_out,     // [M, topk] FP32
    int32_t* __restrict__ topk_ids_out,       // [M, topk] int32
    int M, int E, int K, int split_k, int k_per_split, int topk,
    float routed_scaling_factor, bool renormalize) {
  static_assert(kKWarps == 4 || kKWarps == 8 || kKWarps == 16,
                "kKWarps must be 4 (BK=256), 8 (BK=512), or 16 (BK=1024)");
  static_assert(kTokMode >= 0 && kTokMode <= 3, "kTokMode must be 0, 1, 2, or 3");
  static_assert(kTokMode >= 2 || kSingleM, "kTokMode in {0,1} requires kSingleM");
  static_assert(kTokMode != 1 || (kKWarps == 8 || kKWarps == 16),
                "kTokMode == 1 requires kKWarps in {8, 16}");
  static_assert(kTokMode != 2 || kKWarps == 16,
                "kTokMode == 2 requires kKWarps == 16");
  static_assert(kTokMode != 3 || kKWarps < 16,
                "kTokMode == 3 is used for kKWarps in {4, 8}");

  constexpr int BM = 8;
  constexpr int BN = 16;
  constexpr int kThreads = kKWarps * 32;
  constexpr int BK = kKWarps * 64;
  constexpr int kBnPad = BN + 1;
  constexpr int kEpiSlice = BM * kBnPad;

  struct CandBuf {
    int32_t key[128];
    int32_t eid[128];
    float val[128];
  };
  struct BitonicSmem {
    float vals[(kTokMode == 0) ? 512 : ((kTokMode == 1) ? (4 * 512) : (8 * 512))];
    int64_t cand[256];
    int32_t stage_k[(kTokMode == 2) ? (8 * 512) : 1];  // <= 34 KiB total (2 CTAs/SM)
  };
  struct T3Smem {
    float vals[kKWarps * 512];  // 8..16 KiB: private per-warp FP32 value cache
  };
  using CandOrDummy = typename std::conditional<(kTokMode < 2 && kKWarps < 16), CandBuf, int>::type;
  using BitonicOrDummy = typename std::conditional<(kKWarps == 16), BitonicSmem, int>::type;
  using T3OrDummy = typename std::conditional<(kTokMode == 3), T3Smem, int>::type;
  union SmemUnion {
    float epi[kKWarps * kEpiSlice];
    CandOrDummy cand;
    BitonicOrDummy bitonic;
    T3OrDummy t3;
  };
  __shared__ SmemUnion smem;
  __shared__ int s_is_last;

  const int tid = static_cast<int>(threadIdx.x);
  const int k_warp = tid >> 5;
  const int lane = tid & 31;
  const int g = lane >> 2;
  const int t0 = lane & 3;

  const int m_tile = kSingleM ? 0 : static_cast<int>(blockIdx.x);
  const int n_tile = static_cast<int>(blockIdx.y);
  const int k_split = static_cast<int>(blockIdx.z);
  const int m_base = m_tile * BM;
  const int m_end = kSingleM ? M : ((m_base + BM < M) ? (m_base + BM) : M);
  const int n_base = n_tile * BN;

  int k_start, k_end;
  if (k_per_split > 0) {
    k_start = k_split * k_per_split;
    k_end = k_start + k_per_split;
  } else {
    const int k_blks64 = K >> 6;
    k_start = ((k_blks64 * k_split) / split_k) << 6;
    k_end = ((k_blks64 * (k_split + 1)) / split_k) << 6;
  }
  const int k_span = k_end - k_start;

  const int k_lane_off = (k_warp << 6) + (t0 << 4);  // 64 BF16/warp, 16 BF16/lane = 32B
  const __nv_bfloat16* w_row_lo = w + static_cast<int64_t>(n_base + g) * K + k_lane_off;
  const __nv_bfloat16* w_row_hi = w + static_cast<int64_t>(n_base + g + 8) * K + k_lane_off;

  float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;

  if (k_span == BK) {
    const u32x8 w_lo = ld_w_v8<kSingleM>(w_row_lo + k_start);
    const u32x8 w_hi = ld_w_v8<kSingleM>(w_row_hi + k_start);
    mma_v8_bm8_bf16(acc0, acc1, acc2, acc3, w_lo, w_hi, x, M, K, m_base, k_start, k_lane_off, g);
  } else if (k_span > 0) {
    const int k_warp_off = k_warp << 6;
    for (int kb = k_start; kb < k_end; kb += BK) {
      if (kb + k_warp_off < k_end) {
        const u32x8 w_lo = ld_w_v8<kSingleM>(w_row_lo + kb);
        const u32x8 w_hi = ld_w_v8<kSingleM>(w_row_hi + kb);
        mma_v8_bm8_bf16(acc0, acc1, acc2, acc3, w_lo, w_hi, x, M, K, m_base, kb, k_lane_off, g);
      }
    }
  }

  // Stage intra-CTA K-warp accumulators into SMEM and write flat partials[k_split, m, e]
  float* my_slice = smem.epi + k_warp * kEpiSlice;
  const int m0 = t0 * 2;
  const int m1 = m0 + 1;
  my_slice[m0 * kBnPad + g] = acc0;
  my_slice[m1 * kBnPad + g] = acc1;
  my_slice[m0 * kBnPad + g + 8] = acc2;
  my_slice[m1 * kBnPad + g + 8] = acc3;
  __syncthreads();

  const int m_valid = m_end - m_base;
  const int total_elems = m_valid * BN;
  const int64_t split_base =
      static_cast<int64_t>(k_split) * static_cast<int64_t>(M) * E;
  for (int idx = tid; idx < total_elems; idx += kThreads) {
    const int ml = idx >> 4;
    const int nl = idx & 15;
    const int off = ml * kBnPad + nl;
    float sum = 0.0f;
    #pragma unroll
    for (int kw = 0; kw < kKWarps; ++kw) {
      sum += smem.epi[kw * kEpiSlice + off];
    }
    partials[split_base + static_cast<int64_t>(m_base + ml) * E + (n_base + nl)] = sum;
  }

  // Flush partial writes to GPU-wide L2, then elect strictly last arriving CTA for this m_tile.
  __threadfence();
  __syncthreads();

  const int total_ctas_for_m = static_cast<int>(gridDim.y) * static_cast<int>(gridDim.z);
  if (tid == 0) {
    const int arrived = atomic_add_acq_rel_gpu(&counters[m_tile], 1) + 1;
    s_is_last = (arrived == total_ctas_for_m) ? 1 : 0;
  }
  __syncthreads();

  if (!s_is_last) return;

  // Single compiler fence after acquire+bar.sync so all subsequent non-volatile
  // ld.global.cg loads cannot hoist above the barrier yet freely pipeline!
  asm volatile("" ::: "memory");

  const int warp_id = tid >> 5;
  const size_t stride_mn = static_cast<size_t>(M) * static_cast<size_t>(E);

  if constexpr (kKWarps == 16 && kTokMode == 0) {
    // 512 threads, M == 1: EXACTLY 1 expert/thread + 15-step Warp Bitonic Sort ->
    // 4-warp 10-step Bitonic Merge -> Warp 0 10-step Bitonic Merge!
    const int e0 = tid;
    int64_t pk = kInt64Min;
    if (e0 < E) {
      float s0 = 0.0f;
      const float* p_ptr = partials + static_cast<size_t>(m_base) * static_cast<size_t>(E) + e0;
      #pragma unroll 4
      for (int s = 0; s < split_k; ++s) {
        s0 += ld_cg_f1(p_ptr + static_cast<size_t>(s) * stride_mn);
      }
      if constexpr (kUseLogitKey) {
        smem.bitonic.vals[e0] = s0;
        pk = pack_key_id(s0 + __ldg(router_biases + e0), e0);
      } else {
        const float sc0 = exact_sigmoid(s0);
        smem.bitonic.vals[e0] = sc0;
        pk = (router_biases != nullptr)
            ? pack_key_id(sc0 + __ldg(router_biases + e0), e0)
            : pack_key_id(sc0, e0);
      }
    }
    pk = warp_bitonic_sort32_i64(pk, /*asc=*/false);
    if (lane < 16) {
      smem.bitonic.cand[warp_id * 16 + lane] = pk;
    }
    __syncthreads();

    if (warp_id < 4) {
      const int gbase = warp_id * 64;
      int64_t p0 = (lane < 16) ? smem.bitonic.cand[gbase + lane]
                               : smem.bitonic.cand[gbase + 16 + (31 - lane)];
      int64_t p1 = (lane < 16) ? smem.bitonic.cand[gbase + 32 + lane]
                               : smem.bitonic.cand[gbase + 48 + (31 - lane)];
      #pragma unroll
      for (int st = 16; st >= 1; st >>= 1) {
        p0 = bitonic_cas_i64(p0, st, false);
        p1 = bitonic_cas_i64(p1, st, true);
      }
      int64_t top = warp_bitonic_merge32_i64((p0 > p1) ? p0 : p1, /*asc=*/false);
      if (lane < 16) {
        smem.bitonic.cand[warp_id * 16 + lane] = top;
      }
    }
    __syncthreads();

    if (warp_id == 0) {
      int64_t p0 = (lane < 16) ? smem.bitonic.cand[lane]
                               : smem.bitonic.cand[16 + (31 - lane)];
      int64_t p1 = (lane < 16) ? smem.bitonic.cand[32 + lane]
                               : smem.bitonic.cand[48 + (31 - lane)];
      #pragma unroll
      for (int st = 16; st >= 1; st >>= 1) {
        p0 = bitonic_cas_i64(p0, st, false);
        p1 = bitonic_cas_i64(p1, st, true);
      }
      const int64_t top = warp_bitonic_merge32_i64((p0 > p1) ? p0 : p1, /*asc=*/false);
      int32_t my_eid = 0;
      float w_val = 0.0f;
      if (lane < topk) {
        my_eid = unpack_expert_id(top);
        const float v = smem.bitonic.vals[my_eid];
        w_val = kUseLogitKey ? exact_sigmoid(v) : v;
      }
      if (renormalize) {
        const float w_sum = warp_sum_f32(w_val);
        if (lane < topk) w_val = __fdiv_rn(w_val, w_sum) * routed_scaling_factor;
      } else if (lane < topk) {
        w_val = w_val * routed_scaling_factor;
      }
      if (lane < topk) {
        topk_ids_out[static_cast<int64_t>(m_base) * topk + lane] = my_eid;
        topk_weights_out[static_cast<int64_t>(m_base) * topk + lane] = w_val;
      }
    }
  } else if constexpr (kKWarps == 16 && kTokMode == 1) {
    // 512 threads, m_valid <= 4: 4 warps/tok, 100% coalesced float4 loads + 5-swap local sort
    // + branchless redux Stage 1 + 10-step Bitonic Stage 2!
    const int tok = warp_id >> 2;    // 0..3
    const int sub_w = warp_id & 3;   // 0..3 -> 128 contiguous experts each
    const bool bias_a16 =
        (router_biases != nullptr) && ((reinterpret_cast<uintptr_t>(router_biases) & 15u) == 0u);
    if (tok < m_valid) {
      const int gm = m_base + tok;
      const float* row_base = partials + static_cast<size_t>(gm) * static_cast<size_t>(E);
      const int e_base = sub_w * 128 + lane * 4;
      int64_t p0 = kInt64Min, p1 = kInt64Min, p2 = kInt64Min, p3 = kInt64Min;
      if (e_base < E) {
        float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
        const float* p_ptr = row_base + e_base;
        #pragma unroll 4
        for (int s = 0; s < split_k; ++s) {
          const float4 v = ld_cg_f4(p_ptr + static_cast<size_t>(s) * stride_mn);
          s0 += v.x; s1 += v.y; s2 += v.z; s3 += v.w;
        }
        if constexpr (kUseLogitKey) {
          *reinterpret_cast<float4*>(smem.bitonic.vals + tok * 512 + e_base) =
              make_float4(s0, s1, s2, s3);
          const float4 bv = load_bias_f4(router_biases + e_base, bias_a16);
          p0 = pack_key_id(s0 + bv.x, e_base + 0);
          p1 = pack_key_id(s1 + bv.y, e_base + 1);
          p2 = pack_key_id(s2 + bv.z, e_base + 2);
          p3 = pack_key_id(s3 + bv.w, e_base + 3);
        } else {
          const float sc0 = exact_sigmoid(s0), sc1 = exact_sigmoid(s1);
          const float sc2 = exact_sigmoid(s2), sc3 = exact_sigmoid(s3);
          *reinterpret_cast<float4*>(smem.bitonic.vals + tok * 512 + e_base) =
              make_float4(sc0, sc1, sc2, sc3);
          if (router_biases != nullptr) {
            const float4 bv = load_bias_f4(router_biases + e_base, bias_a16);
            p0 = pack_key_id(sc0 + bv.x, e_base + 0);
            p1 = pack_key_id(sc1 + bv.y, e_base + 1);
            p2 = pack_key_id(sc2 + bv.z, e_base + 2);
            p3 = pack_key_id(sc3 + bv.w, e_base + 3);
          } else {
            p0 = pack_key_id(sc0, e_base + 0);
            p1 = pack_key_id(sc1, e_base + 1);
            p2 = pack_key_id(sc2, e_base + 2);
            p3 = pack_key_id(sc3, e_base + 3);
          }
        }
      }
      auto cswap = [](int64_t& a, int64_t& b) {
        if (b > a) { int64_t t = a; a = b; b = t; }
      };
      cswap(p0, p1); cswap(p2, p3);
      cswap(p0, p2); cswap(p1, p3);
      cswap(p1, p2);

      const int cand_base = tok * 64 + sub_w * 16;
      if (lane >= topk && lane < 16) {
        smem.bitonic.cand[cand_base + lane] = kInt64Min;
      }
      for (int k = 0; k < topk; ++k) {
        const int32_t k0 = static_cast<int32_t>(p0 >> 32);
        const int32_t best_k = warp_reduce_max_s32(k0);
        const int win_lane = __ffs(__ballot_sync(0xFFFFFFFFu, k0 == best_k)) - 1;
        if (lane == win_lane) {
          smem.bitonic.cand[cand_base + k] = p0;
          p0 = p1; p1 = p2; p2 = p3; p3 = kInt64Min;
        }
      }
    }
    __syncthreads();

    if (warp_id < m_valid) {
      const int gm = m_base + warp_id;
      const int tbase = warp_id * 64;
      int64_t q0 = (lane < 16) ? smem.bitonic.cand[tbase + lane]
                               : smem.bitonic.cand[tbase + 16 + (31 - lane)];
      int64_t q1 = (lane < 16) ? smem.bitonic.cand[tbase + 32 + lane]
                               : smem.bitonic.cand[tbase + 48 + (31 - lane)];
      #pragma unroll
      for (int st = 16; st >= 1; st >>= 1) {
        q0 = bitonic_cas_i64(q0, st, false);
        q1 = bitonic_cas_i64(q1, st, true);
      }
      const int64_t top = warp_bitonic_merge32_i64((q0 > q1) ? q0 : q1, /*asc=*/false);
      int32_t my_eid = 0;
      float w_val = 0.0f;
      if (lane < topk) {
        my_eid = unpack_expert_id(top);
        const float v = smem.bitonic.vals[warp_id * 512 + my_eid];
        w_val = kUseLogitKey ? exact_sigmoid(v) : v;
      }
      if (renormalize) {
        const float w_sum = warp_sum_f32(w_val);
        if (lane < topk) w_val = __fdiv_rn(w_val, w_sum) * routed_scaling_factor;
      } else if (lane < topk) {
        w_val = w_val * routed_scaling_factor;
      }
      if (lane < topk) {
        topk_ids_out[static_cast<int64_t>(gm) * topk + lane] = my_eid;
        topk_weights_out[static_cast<int64_t>(gm) * topk + lane] = w_val;
      }
    }
  } else if constexpr (kKWarps == 16 && kTokMode == 2) {
    // 512 threads, m_valid <= 8: 2 warps/tok coalesced float4 + 8-elem sort + 5-step Bitonic!
    const int tok = warp_id >> 1;    // 0..7
    const int sub_w = warp_id & 1;   // 0 -> [0..255], 1 -> [256..511]
    const bool bias_a16 =
        (router_biases != nullptr) && ((reinterpret_cast<uintptr_t>(router_biases) & 15u) == 0u);
    if (tok < m_valid) {
      const int gm = m_base + tok;
      const float* row_base = partials + static_cast<size_t>(gm) * static_cast<size_t>(E);
      int32_t* my_k = smem.bitonic.stage_k + tok * 512;
      #pragma unroll
      for (int blk = 0; blk < 2; ++blk) {
        const int eb = sub_w * 256 + blk * 128 + lane * 4;
        int32_t k0 = kInt32Min, k1 = kInt32Min, k2 = kInt32Min, k3 = kInt32Min;
        if (eb < E) {
          float s0, s1, s2, s3;
          const float* pp = row_base + eb;
          if (split_k == 1) {
            const float4 v = ld_cg_f4(pp);
            s0 = v.x; s1 = v.y; s2 = v.z; s3 = v.w;
          } else {
            s0 = 0.0f; s1 = 0.0f; s2 = 0.0f; s3 = 0.0f;
            #pragma unroll 4
            for (int s = 0; s < split_k; ++s) {
              const float4 v = ld_cg_f4(pp + static_cast<size_t>(s) * stride_mn);
              s0 += v.x; s1 += v.y; s2 += v.z; s3 += v.w;
            }
          }
          if constexpr (kUseLogitKey) {
            *reinterpret_cast<float4*>(smem.bitonic.vals + tok * 512 + eb) =
                make_float4(s0, s1, s2, s3);
            const float4 bv = load_bias_f4(router_biases + eb, bias_a16);
            k0 = float_to_ordered_i32(s0 + bv.x);
            k1 = float_to_ordered_i32(s1 + bv.y);
            k2 = float_to_ordered_i32(s2 + bv.z);
            k3 = float_to_ordered_i32(s3 + bv.w);
          } else {
            const float sc0 = exact_sigmoid(s0), sc1 = exact_sigmoid(s1);
            const float sc2 = exact_sigmoid(s2), sc3 = exact_sigmoid(s3);
            *reinterpret_cast<float4*>(smem.bitonic.vals + tok * 512 + eb) =
                make_float4(sc0, sc1, sc2, sc3);
            if (router_biases != nullptr) {
              const float4 bv = load_bias_f4(router_biases + eb, bias_a16);
              k0 = float_to_ordered_i32(sc0 + bv.x);
              k1 = float_to_ordered_i32(sc1 + bv.y);
              k2 = float_to_ordered_i32(sc2 + bv.z);
              k3 = float_to_ordered_i32(sc3 + bv.w);
            } else {
              k0 = float_to_ordered_i32(sc0);
              k1 = float_to_ordered_i32(sc1);
              k2 = float_to_ordered_i32(sc2);
              k3 = float_to_ordered_i32(sc3);
            }
          }
        }
        *reinterpret_cast<int4*>(my_k + eb) = make_int4(k0, k1, k2, k3);
      }
      __syncwarp();

      const int e_lane = sub_w * 256 + lane * 8;
      const int4 ka = *reinterpret_cast<const int4*>(my_k + e_lane);
      const int4 kb = *reinterpret_cast<const int4*>(my_k + e_lane + 4);
      auto pk_ord = [](int32_t ord, int32_t eid) -> int64_t {
        if (ord == kInt32Min) return kInt64Min;
        return (static_cast<int64_t>(ord) << 32) |
               static_cast<int64_t>(0x7FFFFFFFu - static_cast<uint32_t>(eid));
      };
      int64_t p0 = pk_ord(ka.x, e_lane + 0), p1 = pk_ord(ka.y, e_lane + 1);
      int64_t p2 = pk_ord(ka.z, e_lane + 2), p3 = pk_ord(ka.w, e_lane + 3);
      int64_t p4 = pk_ord(kb.x, e_lane + 4), p5 = pk_ord(kb.y, e_lane + 5);
      int64_t p6 = pk_ord(kb.z, e_lane + 6), p7 = pk_ord(kb.w, e_lane + 7);

      auto cswap = [](int64_t& a, int64_t& b) {
        if (b > a) { int64_t t = a; a = b; b = t; }
      };
      cswap(p0, p1); cswap(p2, p3); cswap(p4, p5); cswap(p6, p7);
      cswap(p0, p2); cswap(p1, p3); cswap(p4, p6); cswap(p5, p7);
      cswap(p1, p2); cswap(p5, p6);
      cswap(p0, p4); cswap(p1, p5); cswap(p2, p6); cswap(p3, p7);
      cswap(p2, p4); cswap(p3, p5);
      cswap(p1, p2); cswap(p3, p4); cswap(p5, p6);

      const int cand_base = tok * 32 + sub_w * 16;
      if (lane >= topk && lane < 16) {
        smem.bitonic.cand[cand_base + lane] = kInt64Min;
      }
      for (int k = 0; k < topk; ++k) {
        const int32_t k0 = static_cast<int32_t>(p0 >> 32);
        const int32_t best_k = warp_reduce_max_s32(k0);
        const int win_lane = __ffs(__ballot_sync(0xFFFFFFFFu, k0 == best_k)) - 1;
        if (lane == win_lane) {
          smem.bitonic.cand[cand_base + k] = p0;
          p0 = p1; p1 = p2; p2 = p3; p3 = p4;
          p4 = p5; p5 = p6; p6 = p7; p7 = kInt64Min;
        }
      }
    }
    __syncthreads();

    if (warp_id < m_valid) {
      const int gm = m_base + warp_id;
      const int tbase = warp_id * 32;
      const int64_t q = (lane < 16) ? smem.bitonic.cand[tbase + lane]
                                    : smem.bitonic.cand[tbase + 16 + (31 - lane)];
      const int64_t top = warp_bitonic_merge32_i64(q, /*asc=*/false);
      int32_t my_eid = 0;
      float w_val = 0.0f;
      if (lane < topk) {
        my_eid = unpack_expert_id(top);
        const float v = smem.bitonic.vals[warp_id * 512 + my_eid];
        w_val = kUseLogitKey ? exact_sigmoid(v) : v;
      }
      if (renormalize) {
        const float w_sum = warp_sum_f32(w_val);
        if (lane < topk) w_val = __fdiv_rn(w_val, w_sum) * routed_scaling_factor;
      } else if (lane < topk) {
        w_val = w_val * routed_scaling_factor;
      }
      if (lane < topk) {
        topk_ids_out[static_cast<int64_t>(gm) * topk + lane] = my_eid;
        topk_weights_out[static_cast<int64_t>(gm) * topk + lane] = w_val;
      }
    }
  } else if constexpr (kKWarps == 8 && kTokMode == 1) {
    // 2 warps (64 thr) per token, m_valid <= 4: 100%-coalesced 2x128 float4 loads
    // + exact redux.sync.max/min Stage 1 + 1-elem/lane Stage 2!
    const int tok = warp_id >> 1;   // 0..3
    const int sub_w = warp_id & 1;  // 0 -> [0..255], 1 -> [256..511]
    const bool bias_a16 =
        (router_biases != nullptr) && ((reinterpret_cast<uintptr_t>(router_biases) & 15u) == 0u);
    if (tok < m_valid) {
      const int gm = m_base + tok;
      const float* row_base = partials + static_cast<size_t>(gm) * static_cast<size_t>(E);
      int32_t keys[8];
      float vals[8];
      int32_t lb = kInt32Min;
      int32_t best_e = 0x7FFFFFFF;
      #pragma unroll
      for (int blk = 0; blk < 2; ++blk) {
        const int eb = sub_w * 256 + blk * 128 + lane * 4;
        int32_t k0 = kInt32Min, k1 = kInt32Min, k2 = kInt32Min, k3 = kInt32Min;
        float v0 = 0.0f, v1 = 0.0f, v2 = 0.0f, v3 = 0.0f;
        if (eb < E) {
          float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
          const float* pp = row_base + eb;
          #pragma unroll 4
          for (int s = 0; s < split_k; ++s) {
            const float4 v = ld_cg_f4(pp + static_cast<size_t>(s) * stride_mn);
            s0 += v.x; s1 += v.y; s2 += v.z; s3 += v.w;
          }
          if constexpr (kUseLogitKey) {
            v0 = s0; v1 = s1; v2 = s2; v3 = s3;
            const float4 bv = load_bias_f4(router_biases + eb, bias_a16);
            k0 = float_to_ordered_i32(s0 + bv.x);
            k1 = float_to_ordered_i32(s1 + bv.y);
            k2 = float_to_ordered_i32(s2 + bv.z);
            k3 = float_to_ordered_i32(s3 + bv.w);
          } else {
            const float sc0 = exact_sigmoid(s0), sc1 = exact_sigmoid(s1);
            const float sc2 = exact_sigmoid(s2), sc3 = exact_sigmoid(s3);
            v0 = sc0; v1 = sc1; v2 = sc2; v3 = sc3;
            if (router_biases != nullptr) {
              const float4 bv = load_bias_f4(router_biases + eb, bias_a16);
              k0 = float_to_ordered_i32(sc0 + bv.x);
              k1 = float_to_ordered_i32(sc1 + bv.y);
              k2 = float_to_ordered_i32(sc2 + bv.z);
              k3 = float_to_ordered_i32(sc3 + bv.w);
            } else {
              k0 = float_to_ordered_i32(sc0);
              k1 = float_to_ordered_i32(sc1);
              k2 = float_to_ordered_i32(sc2);
              k3 = float_to_ordered_i32(sc3);
            }
          }
        }
        keys[blk * 4 + 0] = k0; vals[blk * 4 + 0] = v0; if (k0 > lb) { lb = k0; best_e = eb + 0; }
        keys[blk * 4 + 1] = k1; vals[blk * 4 + 1] = v1; if (k1 > lb) { lb = k1; best_e = eb + 1; }
        keys[blk * 4 + 2] = k2; vals[blk * 4 + 2] = v2; if (k2 > lb) { lb = k2; best_e = eb + 2; }
        keys[blk * 4 + 3] = k3; vals[blk * 4 + 3] = v3; if (k3 > lb) { lb = k3; best_e = eb + 3; }
      }

      const int cand_base = tok * 32 + sub_w * topk;
      for (int k = 0; k < topk; ++k) {
        const int32_t best_k = warp_reduce_max_s32(lb);
        if (best_k == kInt32Min) {
          if (lane == 0) {
            smem.cand.key[cand_base + k] = kInt32Min;
            smem.cand.eid[cand_base + k] = 0;
            smem.cand.val[cand_base + k] = 0.0f;
          }
        } else {
          const int32_t cand_e = (lb == best_k) ? best_e : 0x7FFFFFFF;
          const int32_t win_e = warp_reduce_min_s32(cand_e);
          if (best_e == win_e) {
            float win_v = 0.0f;
            int32_t next_lb = kInt32Min;
            int32_t next_e = 0x7FFFFFFF;
            #pragma unroll
            for (int blk = 0; blk < 2; ++blk) {
              #pragma unroll
              for (int q = 0; q < 4; ++q) {
                const int idx = blk * 4 + q;
                const int32_t eid = sub_w * 256 + blk * 128 + (lane << 2) + q;
                if (eid == win_e) {
                  win_v = vals[idx];
                  keys[idx] = kInt32Min;
                } else if (keys[idx] > next_lb) {
                  next_lb = keys[idx];
                  next_e = eid;
                }
              }
            }
            lb = next_lb;
            best_e = next_e;
            smem.cand.key[cand_base + k] = best_k;
            smem.cand.eid[cand_base + k] = win_e;
            smem.cand.val[cand_base + k] = win_v;
          }
        }
      }
    }

    __syncthreads();

    if (warp_id < m_valid) {
      const int gm = m_base + warp_id;
      const int num_cand = 2 * topk;
      const int slot = warp_id * 32 + lane;
      int32_t ck = (lane < num_cand) ? smem.cand.key[slot] : kInt32Min;
      const int32_t ce = (lane < num_cand) ? smem.cand.eid[slot] : 0;
      const float cv = (lane < num_cand) ? smem.cand.val[slot] : 0.0f;

      int32_t my_eid = 0;
      float my_val = 0.0f;
      for (int k = 0; k < topk; ++k) {
        const int32_t best_k = warp_reduce_max_s32(ck);
        const int32_t cand_e = (ck == best_k) ? ce : 0x7FFFFFFF;
        const int32_t win_e = warp_reduce_min_s32(cand_e);
        const int win_lane = __ffs(__ballot_sync(0xFFFFFFFFu, cand_e == win_e)) - 1;
        const float win_v = __shfl_sync(0xFFFFFFFFu, cv, win_lane);
        if (lane == win_lane) ck = kInt32Min;
        if (lane == k) { my_eid = win_e; my_val = win_v; }
      }

      float w_val = (lane < topk) ? (kUseLogitKey ? exact_sigmoid(my_val) : my_val) : 0.0f;
      if (renormalize) {
        const float w_sum = warp_sum_f32(w_val);
        if (lane < topk) w_val = __fdiv_rn(w_val, w_sum) * routed_scaling_factor;
      } else if (lane < topk) {
        w_val = w_val * routed_scaling_factor;
      }
      if (lane < topk) {
        topk_ids_out[static_cast<int64_t>(gm) * topk + lane] = my_eid;
        topk_weights_out[static_cast<int64_t>(gm) * topk + lane] = w_val;
      }
    }
  } else if constexpr (kTokMode == 0) {
    // kKWarps in {4, 8}, M == 1: 8 warps (2 exp/thr) or 4 warps (4 exp/thr)
    constexpr int kR = 512 / (kKWarps * 32);  // 2 or 4
    const float* row_base = partials + static_cast<size_t>(m_base) * static_cast<size_t>(E);

    {
      const int e_base = tid * kR;
      int32_t keys[kR];
      float vals[kR];
      #pragma unroll
      for (int j = 0; j < kR; ++j) {
        keys[j] = kInt32Min;
        vals[j] = 0.0f;
      }
      if (e_base < E) {
        if constexpr (kR == 2) {
          float s0 = 0.0f, s1 = 0.0f;
          const float* p_ptr = row_base + e_base;
          #pragma unroll 4
          for (int s = 0; s < split_k; ++s) {
            const float2 v = ld_cg_f2(p_ptr + static_cast<size_t>(s) * stride_mn);
            s0 += v.x; s1 += v.y;
          }
          if constexpr (kUseLogitKey) {
            vals[0] = s0; vals[1] = s1;
            keys[0] = float_to_ordered_i32(s0 + __ldg(router_biases + e_base + 0));
            keys[1] = float_to_ordered_i32(s1 + __ldg(router_biases + e_base + 1));
          } else {
            const float sc0 = exact_sigmoid(s0), sc1 = exact_sigmoid(s1);
            vals[0] = sc0; vals[1] = sc1;
            if (router_biases != nullptr) {
              keys[0] = float_to_ordered_i32(sc0 + __ldg(router_biases + e_base + 0));
              keys[1] = float_to_ordered_i32(sc1 + __ldg(router_biases + e_base + 1));
            } else {
              keys[0] = float_to_ordered_i32(sc0);
              keys[1] = float_to_ordered_i32(sc1);
            }
          }
        } else {
          float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
          const float* p_ptr = row_base + e_base;
          #pragma unroll 4
          for (int s = 0; s < split_k; ++s) {
            const float4 v = ld_cg_f4(p_ptr + static_cast<size_t>(s) * stride_mn);
            s0 += v.x; s1 += v.y; s2 += v.z; s3 += v.w;
          }
          if constexpr (kUseLogitKey) {
            vals[0] = s0; vals[1] = s1; vals[2] = s2; vals[3] = s3;
            keys[0] = float_to_ordered_i32(s0 + __ldg(router_biases + e_base + 0));
            keys[1] = float_to_ordered_i32(s1 + __ldg(router_biases + e_base + 1));
            keys[2] = float_to_ordered_i32(s2 + __ldg(router_biases + e_base + 2));
            keys[3] = float_to_ordered_i32(s3 + __ldg(router_biases + e_base + 3));
          } else {
            const float sc0 = exact_sigmoid(s0), sc1 = exact_sigmoid(s1);
            const float sc2 = exact_sigmoid(s2), sc3 = exact_sigmoid(s3);
            vals[0] = sc0; vals[1] = sc1; vals[2] = sc2; vals[3] = sc3;
            if (router_biases != nullptr) {
              keys[0] = float_to_ordered_i32(sc0 + __ldg(router_biases + e_base + 0));
              keys[1] = float_to_ordered_i32(sc1 + __ldg(router_biases + e_base + 1));
              keys[2] = float_to_ordered_i32(sc2 + __ldg(router_biases + e_base + 2));
              keys[3] = float_to_ordered_i32(sc3 + __ldg(router_biases + e_base + 3));
            } else {
              keys[0] = float_to_ordered_i32(sc0);
              keys[1] = float_to_ordered_i32(sc1);
              keys[2] = float_to_ordered_i32(sc2);
              keys[3] = float_to_ordered_i32(sc3);
            }
          }
        }
      }

      for (int k = 0; k < topk; ++k) {
        int32_t lb = (keys[0] > keys[1]) ? keys[0] : keys[1];
        if constexpr (kR == 4) {
          if (keys[2] > lb) lb = keys[2];
          if (keys[3] > lb) lb = keys[3];
        }
        const int32_t best_k = warp_reduce_max_s32(lb);
        const int win_lane = __ffs(__ballot_sync(0xFFFFFFFFu, lb == best_k)) - 1;
        if (lane == win_lane) {
          const int slot = warp_id * topk + k;
          if (best_k == kInt32Min) {
            smem.cand.key[slot] = kInt32Min;
            smem.cand.eid[slot] = 0;
            smem.cand.val[slot] = 0.0f;
          } else {
            int32_t win_e = e_base;
            float win_v = vals[0];
            bool cleared = false;
            #pragma unroll
            for (int j = 0; j < kR; ++j) {
              if (!cleared && keys[j] == best_k) {
                win_e = e_base + j;
                win_v = vals[j];
                keys[j] = kInt32Min;
                cleared = true;
              }
            }
            smem.cand.key[slot] = best_k;
            smem.cand.eid[slot] = win_e;
            smem.cand.val[slot] = win_v;
          }
        }
      }
    }

    __syncthreads();

    if (warp_id == 0) {
      constexpr int kC = (kKWarps == 8) ? 4 : 2;
      const int num_cand = kKWarps * topk;
      const int c_base = lane * kC;
      int32_t ck[kC], ce[kC];
      float cv[kC];
      #pragma unroll
      for (int j = 0; j < kC; ++j) {
        const int idx = c_base + j;
        if (idx < num_cand) {
          ck[j] = smem.cand.key[idx];
          ce[j] = smem.cand.eid[idx];
          cv[j] = smem.cand.val[idx];
        } else {
          ck[j] = kInt32Min; ce[j] = 0; cv[j] = 0.0f;
        }
      }

      int32_t my_eid = 0;
      float my_val = 0.0f;
      for (int k = 0; k < topk; ++k) {
        int32_t lb = (ck[0] > ck[1]) ? ck[0] : ck[1];
        if constexpr (kC == 4) {
          if (ck[2] > lb) lb = ck[2];
          if (ck[3] > lb) lb = ck[3];
        }
        const int32_t best_k = warp_reduce_max_s32(lb);
        const int win_lane = __ffs(__ballot_sync(0xFFFFFFFFu, lb == best_k)) - 1;
        int32_t win_e = 0;
        float win_v = 0.0f;
        if (lane == win_lane) {
          bool cleared = false;
          #pragma unroll
          for (int j = 0; j < kC; ++j) {
            if (!cleared && ck[j] == best_k) {
              win_e = ce[j]; win_v = cv[j]; ck[j] = kInt32Min; cleared = true;
            }
          }
        }
        win_e = __shfl_sync(0xFFFFFFFFu, win_e, win_lane);
        win_v = __shfl_sync(0xFFFFFFFFu, win_v, win_lane);
        if (lane == k) { my_eid = win_e; my_val = win_v; }
      }

      float w_val = (lane < topk) ? (kUseLogitKey ? exact_sigmoid(my_val) : my_val) : 0.0f;
      if (renormalize) {
        const float w_sum = warp_sum_f32(w_val);
        if (lane < topk) w_val = __fdiv_rn(w_val, w_sum) * routed_scaling_factor;
      } else if (lane < topk) {
        w_val = w_val * routed_scaling_factor;
      }
      if (lane < topk) {
        topk_ids_out[static_cast<int64_t>(m_base) * topk + lane] = my_eid;
        topk_weights_out[static_cast<int64_t>(m_base) * topk + lane] = w_val;
      }
    }
  } else {
    // kTokMode == 3 (t4): 1 warp/token, 100%-coalesced 4x128 float4 loads ->
    // 4x4 register sorting network + SMEM per-warp FP32 vals (ZERO L2 re-reads,
    // ZERO __syncthreads() inside top-k, 3-cmp block-head pop, exact tie-break!).
    const bool bias_a16 =
        (router_biases != nullptr) && ((reinterpret_cast<uintptr_t>(router_biases) & 15u) == 0u);
    float* my_vals = smem.t3.vals + warp_id * 512;

    auto cswap4 = [](int32_t& ka, uint32_t& qa, int32_t& kb, uint32_t& qb) {
      if ((kb > ka) || (kb == ka && qb < qa)) {
        int32_t tk = ka; ka = kb; kb = tk;
        uint32_t tq = qa; qa = qb; qb = tq;
      }
    };

    for (int m = m_base + warp_id; m < m_end; m += kKWarps) {
      const float* row_base = partials + static_cast<size_t>(m) * static_cast<size_t>(E);
      int32_t b0_0, b0_1, b0_2, b0_3;
      int32_t b1_0, b1_1, b1_2, b1_3;
      int32_t b2_0, b2_1, b2_2, b2_3;
      int32_t b3_0, b3_1, b3_2, b3_3;
      uint32_t perm_all = 0u;

      float4 sv[4];
      #pragma unroll
      for (int blk = 0; blk < 4; ++blk) {
        const int eb = (blk << 7) + (lane << 2);
        if (eb < E) {
          const float* pp = row_base + eb;
          if (split_k == 1) {
            sv[blk] = ld_cg_f4(pp);
          } else {
            float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
            #pragma unroll 4
            for (int s = 0; s < split_k; ++s) {
              const float4 v = ld_cg_f4(pp + static_cast<size_t>(s) * stride_mn);
              s0 += v.x; s1 += v.y; s2 += v.z; s3 += v.w;
            }
            sv[blk] = make_float4(s0, s1, s2, s3);
          }
        } else {
          sv[blk] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        }
      }

      #pragma unroll
      for (int blk = 0; blk < 4; ++blk) {
        const int eb = (blk << 7) + (lane << 2);
        int32_t k0 = kInt32Min, k1 = kInt32Min, k2 = kInt32Min, k3 = kInt32Min;
        if (eb < E) {
          const float s0 = sv[blk].x, s1 = sv[blk].y, s2 = sv[blk].z, s3 = sv[blk].w;
          if constexpr (kUseLogitKey) {
            *reinterpret_cast<float4*>(my_vals + eb) = make_float4(s0, s1, s2, s3);
            const float4 bv = load_bias_f4(router_biases + eb, bias_a16);
            k0 = float_to_ordered_i32(s0 + bv.x);
            k1 = float_to_ordered_i32(s1 + bv.y);
            k2 = float_to_ordered_i32(s2 + bv.z);
            k3 = float_to_ordered_i32(s3 + bv.w);
          } else {
            const float sc0 = exact_sigmoid(s0), sc1 = exact_sigmoid(s1);
            const float sc2 = exact_sigmoid(s2), sc3 = exact_sigmoid(s3);
            *reinterpret_cast<float4*>(my_vals + eb) = make_float4(sc0, sc1, sc2, sc3);
            if (router_biases != nullptr) {
              const float4 bv = load_bias_f4(router_biases + eb, bias_a16);
              k0 = float_to_ordered_i32(sc0 + bv.x);
              k1 = float_to_ordered_i32(sc1 + bv.y);
              k2 = float_to_ordered_i32(sc2 + bv.z);
              k3 = float_to_ordered_i32(sc3 + bv.w);
            } else {
              k0 = float_to_ordered_i32(sc0);
              k1 = float_to_ordered_i32(sc1);
              k2 = float_to_ordered_i32(sc2);
              k3 = float_to_ordered_i32(sc3);
            }
          }
        }
        uint32_t q0 = 0u, q1 = 1u, q2 = 2u, q3 = 3u;
        cswap4(k0, q0, k1, q1);
        cswap4(k2, q2, k3, q3);
        cswap4(k0, q0, k2, q2);
        cswap4(k1, q1, k3, q3);
        cswap4(k1, q1, k2, q2);
        const uint32_t pm = q0 | (q1 << 2) | (q2 << 4) | (q3 << 6);
        perm_all |= (pm << (blk << 3));
        if (blk == 0) { b0_0 = k0; b0_1 = k1; b0_2 = k2; b0_3 = k3; }
        else if (blk == 1) { b1_0 = k0; b1_1 = k1; b1_2 = k2; b1_3 = k3; }
        else if (blk == 2) { b2_0 = k0; b2_1 = k1; b2_2 = k2; b2_3 = k3; }
        else { b3_0 = k0; b3_1 = k1; b3_2 = k2; b3_3 = k3; }
      }
      __syncwarp();

      int32_t my_eid = 0;
      for (int k = 0; k < topk; ++k) {
        int32_t lb = b0_0;
        int win_b = 0;
        if (b1_0 > lb) { lb = b1_0; win_b = 1; }
        if (b2_0 > lb) { lb = b2_0; win_b = 2; }
        if (b3_0 > lb) { lb = b3_0; win_b = 3; }
        const uint32_t q_w = (perm_all >> (win_b << 3)) & 3u;
        const int32_t best_e =
            (lb == kInt32Min) ? 0x7FFFFFFF
                              : ((win_b << 7) + (lane << 2) + static_cast<int32_t>(q_w));

        const int32_t best_k = warp_reduce_max_s32(lb);
        const int32_t cand_e = (lb == best_k) ? best_e : 0x7FFFFFFF;
        const int32_t win_e = warp_reduce_min_s32(cand_e);
        if (lane == k) my_eid = win_e;
        if (best_e == win_e && (k + 1 < topk)) {
          if (win_b == 0) {
            b0_0 = b0_1; b0_1 = b0_2; b0_2 = b0_3; b0_3 = kInt32Min;
            perm_all = (perm_all & 0xFFFFFF00u) | ((perm_all & 0x000000FCu) >> 2);
          } else if (win_b == 1) {
            b1_0 = b1_1; b1_1 = b1_2; b1_2 = b1_3; b1_3 = kInt32Min;
            perm_all = (perm_all & 0xFFFF00FFu) | ((perm_all & 0x0000FC00u) >> 2);
          } else if (win_b == 2) {
            b2_0 = b2_1; b2_1 = b2_2; b2_2 = b2_3; b2_3 = kInt32Min;
            perm_all = (perm_all & 0xFF00FFFFu) | ((perm_all & 0x00FC0000u) >> 2);
          } else {
            b3_0 = b3_1; b3_1 = b3_2; b3_2 = b3_3; b3_3 = kInt32Min;
            perm_all = (perm_all & 0x00FFFFFFu) | ((perm_all & 0xFC000000u) >> 2);
          }
        }
      }

      float w_val = 0.0f;
      if (lane < topk) {
        const float v = my_vals[my_eid];
        w_val = kUseLogitKey ? exact_sigmoid(v) : v;
      }
      if (renormalize) {
        const float w_sum = warp_sum_f32(w_val);
        if (lane < topk) w_val = __fdiv_rn(w_val, w_sum) * routed_scaling_factor;
      } else if (lane < topk) {
        w_val = w_val * routed_scaling_factor;
      }
      if (lane < topk) {
        topk_ids_out[static_cast<int64_t>(m) * topk + lane] = my_eid;
        topk_weights_out[static_cast<int64_t>(m) * topk + lane] = w_val;
      }
    }
  }

  __syncthreads();
  if (tid == 0) {
    st_release_gpu_s32(&counters[m_tile], 0);
  }
}

// ============================================================================
// KERNEL 4 (Wave B11): 2D Warp-Tiled Single-Launch Fused Router Kernel
//   (1M x 8N x 2K = 16 warps, BM=8, BN=128, BK=128, 64 regs -> 2 CTAs/SM)
//   - Used for M in 33..64 (E % 128 == 0, K % 128 == 0): only E/128 = 4 N-tiles
//     gives 8x L1 X reuse across the 8 N-warps on the same SM while W bypasses
//     L1 (caching in L2 across 5..8 m_tiles).
//   - At E=512, K=3072, sk=4 -> 80..128 CTAs (1 wave on 170-SM & 128-SM, 2
//     waves on 42-SM) with 5..8 parallel last CTAs running 2w/tok Bitonic Top-K!
// ============================================================================
template <bool kUseLogitKey>
__global__ void __launch_bounds__(512, 2)
bf16_router_fused_2d_8x128_kernel(
    const __nv_bfloat16* __restrict__ x,      // [M, K] BF16 (32B aligned)
    const __nv_bfloat16* __restrict__ w,      // [E, K] BF16 (32B aligned)
    const float* __restrict__ router_biases,  // [E] FP32 or nullptr
    float* __restrict__ partials,             // [split_k, M, E] in static L2 workspace
    int32_t* __restrict__ counters,           // [m_tiles] self-resetting semaphores
    float* __restrict__ topk_weights_out,     // [M, topk] FP32
    int32_t* __restrict__ topk_ids_out,       // [M, topk] int32
    int M, int E, int K, int split_k, int k_per_split, int topk,
    float routed_scaling_factor, bool renormalize) {
  constexpr int BM = 8;
  constexpr int BN = 128;
  constexpr int BK = 128;
  constexpr int kKWarps = 2;
  constexpr int kThreads = 512;
  constexpr int kBnPad = BN + 1;              // 129 -> 0-way bank conflicts
  constexpr int kEpiSlice = BM * kBnPad;      // 1,032 floats -> 8.06 KiB for 2 K-warps

  struct BitonicSmem2D {
    float vals[8 * 512];
    int64_t cand[256];
    int32_t stage_k[8 * 512];                 // 34 KiB total -> 2 CTAs/SM
  };
  union Smem2D {
    float epi[kKWarps * kEpiSlice];
    BitonicSmem2D topk;
  };
  __shared__ Smem2D smem;
  __shared__ int s_is_last;

  const int tid = static_cast<int>(threadIdx.x);
  const int wid = tid >> 5;
  const int lane = tid & 31;
  const int g = lane >> 2;
  const int t0 = lane & 3;

  const int k_w = wid & 1;                    // 0..1 (64 K/warp)
  const int n_w = wid >> 1;                   // 0..7 (16 N/warp -> 128 N/CTA)

  const int m_tile = static_cast<int>(blockIdx.x);
  const int n_tile = static_cast<int>(blockIdx.y);
  const int k_split = static_cast<int>(blockIdx.z);
  const int m_base = m_tile * BM;
  const int m_end = (m_base + BM < M) ? (m_base + BM) : M;
  const int n_base = n_tile * BN;
  const int n_warp_base = n_base + n_w * 16;

  int k_start, k_end;
  if (k_per_split > 0) {
    k_start = k_split * k_per_split;
    k_end = k_start + k_per_split;
  } else {
    const int k_blks64 = K >> 6;
    k_start = ((k_blks64 * k_split) / split_k) << 6;
    k_end = ((k_blks64 * (k_split + 1)) / split_k) << 6;
  }

  const int k_lane_off = (k_w << 6) + (t0 << 4);
  const __nv_bfloat16* w_row_lo = w + static_cast<int64_t>(n_warp_base + g) * K + k_lane_off;
  const __nv_bfloat16* w_row_hi = w + static_cast<int64_t>(n_warp_base + g + 8) * K + k_lane_off;

  float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;

  const int k_warp_off = k_w << 6;
  const int k_span = k_end - k_start;
  if (k_span == BK) {
    const u32x8 w_lo = ld_w_v8<false>(w_row_lo + k_start);
    const u32x8 w_hi = ld_w_v8<false>(w_row_hi + k_start);
    mma_v8_bm8_bf16(acc0, acc1, acc2, acc3, w_lo, w_hi, x, M, K, m_base, k_start, k_lane_off, g);
  } else if (k_span > 0) {
    for (int kb = k_start; kb < k_end; kb += BK) {
      if (kb + k_warp_off < k_end) {
        const u32x8 w_lo = ld_w_v8<false>(w_row_lo + kb);
        const u32x8 w_hi = ld_w_v8<false>(w_row_hi + kb);
        mma_v8_bm8_bf16(acc0, acc1, acc2, acc3, w_lo, w_hi, x, M, K, m_base, kb, k_lane_off, g);
      }
    }
  }

  float* my_slice = smem.epi + k_w * kEpiSlice;
  const int nl0 = n_w * 16 + g;
  const int nl1 = nl0 + 8;
  const int ml0 = t0 * 2;
  const int ml1 = ml0 + 1;
  my_slice[ml0 * kBnPad + nl0] = acc0;
  my_slice[ml1 * kBnPad + nl0] = acc1;
  my_slice[ml0 * kBnPad + nl1] = acc2;
  my_slice[ml1 * kBnPad + nl1] = acc3;
  __syncthreads();

  const int m_valid = m_end - m_base;
  const int total_elems = m_valid * BN;
  const int64_t split_base =
      static_cast<int64_t>(k_split) * static_cast<int64_t>(M) * E;
  for (int idx = tid; idx < total_elems; idx += kThreads) {
    const int ml = idx >> 7;
    const int nl = idx & 127;
    const int off = ml * kBnPad + nl;
    const float sum = smem.epi[off] + smem.epi[kEpiSlice + off];
    partials[split_base + static_cast<int64_t>(m_base + ml) * E + (n_base + nl)] = sum;
  }

  __threadfence();
  __syncthreads();

  const int total_ctas_for_m = static_cast<int>(gridDim.y) * static_cast<int>(gridDim.z);
  if (tid == 0) {
    const int arrived = atomic_add_acq_rel_gpu(&counters[m_tile], 1) + 1;
    s_is_last = (arrived == total_ctas_for_m) ? 1 : 0;
  }
  __syncthreads();

  if (!s_is_last) return;

  asm volatile("" ::: "memory");

  const size_t stride_mn = static_cast<size_t>(M) * static_cast<size_t>(E);
  const bool bias_a16 =
      (router_biases != nullptr) && ((reinterpret_cast<uintptr_t>(router_biases) & 15u) == 0u);

  const int tok = wid >> 1;
  const int sub_w = wid & 1;
  if (tok < m_valid) {
    const int gm = m_base + tok;
    const float* row_base = partials + static_cast<size_t>(gm) * static_cast<size_t>(E);
    int32_t* my_k = smem.topk.stage_k + tok * 512;
    #pragma unroll
    for (int blk = 0; blk < 2; ++blk) {
      const int eb = sub_w * 256 + blk * 128 + lane * 4;
      int32_t k0 = kInt32Min, k1 = kInt32Min, k2 = kInt32Min, k3 = kInt32Min;
      if (eb < E) {
        float s0, s1, s2, s3;
        const float* pp = row_base + eb;
        if (split_k == 1) {
          const float4 v = ld_cg_f4(pp);
          s0 = v.x; s1 = v.y; s2 = v.z; s3 = v.w;
        } else {
          s0 = 0.0f; s1 = 0.0f; s2 = 0.0f; s3 = 0.0f;
          #pragma unroll 4
          for (int s = 0; s < split_k; ++s) {
            const float4 v = ld_cg_f4(pp + static_cast<size_t>(s) * stride_mn);
            s0 += v.x; s1 += v.y; s2 += v.z; s3 += v.w;
          }
        }
        if constexpr (kUseLogitKey) {
          *reinterpret_cast<float4*>(smem.topk.vals + tok * 512 + eb) =
              make_float4(s0, s1, s2, s3);
          const float4 bv = load_bias_f4(router_biases + eb, bias_a16);
          k0 = float_to_ordered_i32(s0 + bv.x);
          k1 = float_to_ordered_i32(s1 + bv.y);
          k2 = float_to_ordered_i32(s2 + bv.z);
          k3 = float_to_ordered_i32(s3 + bv.w);
        } else {
          const float sc0 = exact_sigmoid(s0), sc1 = exact_sigmoid(s1);
          const float sc2 = exact_sigmoid(s2), sc3 = exact_sigmoid(s3);
          *reinterpret_cast<float4*>(smem.topk.vals + tok * 512 + eb) =
              make_float4(sc0, sc1, sc2, sc3);
          if (router_biases != nullptr) {
            const float4 bv = load_bias_f4(router_biases + eb, bias_a16);
            k0 = float_to_ordered_i32(sc0 + bv.x);
            k1 = float_to_ordered_i32(sc1 + bv.y);
            k2 = float_to_ordered_i32(sc2 + bv.z);
            k3 = float_to_ordered_i32(sc3 + bv.w);
          } else {
            k0 = float_to_ordered_i32(sc0);
            k1 = float_to_ordered_i32(sc1);
            k2 = float_to_ordered_i32(sc2);
            k3 = float_to_ordered_i32(sc3);
          }
        }
      }
      *reinterpret_cast<int4*>(my_k + eb) = make_int4(k0, k1, k2, k3);
    }
    __syncwarp();

    const int e_lane = sub_w * 256 + lane * 8;
    const int4 ka = *reinterpret_cast<const int4*>(my_k + e_lane);
    const int4 kb = *reinterpret_cast<const int4*>(my_k + e_lane + 4);
    auto pk_ord = [](int32_t ord, int32_t eid) -> int64_t {
      if (ord == kInt32Min) return kInt64Min;
      return (static_cast<int64_t>(ord) << 32) |
             static_cast<int64_t>(0x7FFFFFFFu - static_cast<uint32_t>(eid));
    };
    int64_t p0 = pk_ord(ka.x, e_lane + 0), p1 = pk_ord(ka.y, e_lane + 1);
    int64_t p2 = pk_ord(ka.z, e_lane + 2), p3 = pk_ord(ka.w, e_lane + 3);
    int64_t p4 = pk_ord(kb.x, e_lane + 4), p5 = pk_ord(kb.y, e_lane + 5);
    int64_t p6 = pk_ord(kb.z, e_lane + 6), p7 = pk_ord(kb.w, e_lane + 7);

    auto cswap = [](int64_t& a, int64_t& b) {
      if (b > a) { int64_t t = a; a = b; b = t; }
    };
    cswap(p0, p1); cswap(p2, p3); cswap(p4, p5); cswap(p6, p7);
    cswap(p0, p2); cswap(p1, p3); cswap(p4, p6); cswap(p5, p7);
    cswap(p1, p2); cswap(p5, p6);
    cswap(p0, p4); cswap(p1, p5); cswap(p2, p6); cswap(p3, p7);
    cswap(p2, p4); cswap(p3, p5);
    cswap(p1, p2); cswap(p3, p4); cswap(p5, p6);

    const int cand_base = tok * 32 + sub_w * 16;
    if (lane >= topk && lane < 16) {
      smem.topk.cand[cand_base + lane] = kInt64Min;
    }
    for (int k = 0; k < topk; ++k) {
      const int32_t k0 = static_cast<int32_t>(p0 >> 32);
      const int32_t best_k = warp_reduce_max_s32(k0);
      const int win_lane = __ffs(__ballot_sync(0xFFFFFFFFu, k0 == best_k)) - 1;
      if (lane == win_lane) {
        smem.topk.cand[cand_base + k] = p0;
        p0 = p1; p1 = p2; p2 = p3; p3 = p4;
        p4 = p5; p5 = p6; p6 = p7; p7 = kInt64Min;
      }
    }
  }
  __syncthreads();

  if (wid < m_valid) {
    const int gm = m_base + wid;
    const int tbase = wid * 32;
    const int64_t q = (lane < 16) ? smem.topk.cand[tbase + lane]
                                  : smem.topk.cand[tbase + 16 + (31 - lane)];
    const int64_t top = warp_bitonic_merge32_i64(q, /*asc=*/false);
    int32_t my_eid = 0;
    float w_val = 0.0f;
    if (lane < topk) {
      my_eid = unpack_expert_id(top);
      const float v = smem.topk.vals[wid * 512 + my_eid];
      w_val = kUseLogitKey ? exact_sigmoid(v) : v;
    }
    if (renormalize) {
      const float w_sum = warp_sum_f32(w_val);
      if (lane < topk) w_val = __fdiv_rn(w_val, w_sum) * routed_scaling_factor;
    } else if (lane < topk) {
      w_val = w_val * routed_scaling_factor;
    }
    if (lane < topk) {
      topk_ids_out[static_cast<int64_t>(gm) * topk + lane] = my_eid;
      topk_weights_out[static_cast<int64_t>(gm) * topk + lane] = w_val;
    }
  }

  __syncthreads();
  if (tid == 0) {
    st_release_gpu_s32(&counters[m_tile], 0);
  }
}

static inline void launch_fused_2d_8x128_router(
    const __nv_bfloat16* x_ptr,
    const __nv_bfloat16* w_ptr,
    const float* bias_ptr,
    float* partials_ptr,
    int32_t* counters_ptr,
    float* w_out_ptr,
    int32_t* ids_out_ptr,
    int M, int E, int K, int split_k, int topk_i,
    float scale_f, bool use_logit_key, bool renormalize,
    cudaStream_t stream) {
  const int m_tiles = (M + 7) / 8;
  const int k_per_split = ((K % (split_k * 64)) == 0) ? (K / split_k) : 0;
  const dim3 grid(
      static_cast<unsigned int>(m_tiles),
      static_cast<unsigned int>(E / 128),
      static_cast<unsigned int>(split_k));
  if (use_logit_key) {
    bf16_router_fused_2d_8x128_kernel<true><<<grid, 512, 0, stream>>>(
        x_ptr, w_ptr, bias_ptr, partials_ptr, counters_ptr,
        w_out_ptr, ids_out_ptr, M, E, K, split_k, k_per_split, topk_i, scale_f, renormalize);
  } else {
    bf16_router_fused_2d_8x128_kernel<false><<<grid, 512, 0, stream>>>(
        x_ptr, w_ptr, bias_ptr, partials_ptr, counters_ptr,
        w_out_ptr, ids_out_ptr, M, E, K, split_k, k_per_split, topk_i, scale_f, renormalize);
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

static inline int choose_single_launch_split_k(int M, int E, int K) {
  const int n_tiles = E / 16;
  const int max_by_k = K / 256;
  const size_t per_split = static_cast<size_t>(M) * static_cast<size_t>(E);
  const int max_by_ws = (per_split > 0)
      ? static_cast<int>(SplitKWorkspace::kMaxPartialFloats / per_split)
      : 1;
  int max_splits = (max_by_k < max_by_ws) ? max_by_k : max_by_ws;
  if (max_splits > 12) max_splits = 12;
  if (max_splits <= 1) return 1;

  // Prefer 1-wave saturation on SM120 (170 SMs): e.g. E=512 (32 tiles), K=3072 ->
  // split_k=4 gives 128 CTAs (0 wave-2 tail, 3 BK=256 tiles/CTA) or split_k=6 (192 CTAs).
  // Exact split_k is validated on silicon via bf16_router_b10_screen.
  int one_wave_max = 170 / n_tiles;
  if (one_wave_max > max_splits) one_wave_max = max_splits;
  if (one_wave_max >= 2) {
    for (int s = one_wave_max; s >= 2; --s) {
      if (n_tiles * s >= 112 && (K % (s * 256)) == 0) return s;
    }
  }
  int target = (170 + n_tiles - 1) / n_tiles;
  if (target < 2) target = 2;
  if (target > max_splits) target = max_splits;
  for (int s = target; s <= max_splits; ++s) {
    if ((K % (s * 256)) == 0) return s;
  }
  for (int s = target - 1; s >= 2; --s) {
    if ((K % (s * 256)) == 0) return s;
  }
  return 1;
}

template <int kKWarps, int kTokMode, bool kAllowMultiM = false>
static inline void launch_single_launch_fused_router(
    const __nv_bfloat16* x_ptr,
    const __nv_bfloat16* w_ptr,
    const float* bias_ptr,
    float* partials_ptr,
    int32_t* counters_ptr,
    float* w_out_ptr,
    int32_t* ids_out_ptr,
    int M, int E, int K, int split_k, int topk_i,
    float scale_f, bool use_logit_key, bool renormalize,
    cudaStream_t stream) {
  constexpr int kThreads = kKWarps * 32;
  const int m_tiles = (M + 7) / 8;
  const int k_per_split = ((K % (split_k * 64)) == 0) ? (K / split_k) : 0;
  const dim3 grid(
      static_cast<unsigned int>(m_tiles),
      static_cast<unsigned int>(E / 16),
      static_cast<unsigned int>(split_k));
  if constexpr (kAllowMultiM) {
    if (m_tiles > 1) {
      if (use_logit_key) {
        bf16_router_fused_single_launch_kernel<kKWarps, kTokMode, true, false>
            <<<grid, kThreads, 0, stream>>>(
                x_ptr, w_ptr, bias_ptr, partials_ptr, counters_ptr,
                w_out_ptr, ids_out_ptr, M, E, K, split_k, k_per_split, topk_i, scale_f, renormalize);
      } else {
        bf16_router_fused_single_launch_kernel<kKWarps, kTokMode, false, false>
            <<<grid, kThreads, 0, stream>>>(
                x_ptr, w_ptr, bias_ptr, partials_ptr, counters_ptr,
                w_out_ptr, ids_out_ptr, M, E, K, split_k, k_per_split, topk_i, scale_f, renormalize);
      }
      return;
    }
  }
  if (use_logit_key) {
    bf16_router_fused_single_launch_kernel<kKWarps, kTokMode, true, true>
        <<<grid, kThreads, 0, stream>>>(
            x_ptr, w_ptr, bias_ptr, partials_ptr, counters_ptr,
            w_out_ptr, ids_out_ptr, M, E, K, split_k, k_per_split, topk_i, scale_f, renormalize);
  } else {
    bf16_router_fused_single_launch_kernel<kKWarps, kTokMode, false, true>
        <<<grid, kThreads, 0, stream>>>(
            x_ptr, w_ptr, bias_ptr, partials_ptr, counters_ptr,
            w_out_ptr, ids_out_ptr, M, E, K, split_k, k_per_split, topk_i, scale_f, renormalize);
  }
}

std::tuple<torch::Tensor, torch::Tensor> bf16_router_sigmoid_bias_topk_impl(
    const torch::Tensor& x_bf16,
    const torch::Tensor& w_bf16,
    const c10::optional<torch::Tensor>& router_biases,
    torch::Tensor& topk_weights_out,
    torch::Tensor& topk_ids_out,
    int64_t topk,
    double routed_scaling_factor,
    bool bias_in_logit_space,
    bool renormalize,
    int single_launch_mode,  // 0=2-launch, 1=auto (Wave B11 single-launch M<=64)
    int split_k_override) {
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
  float* w_out_ptr = topk_weights_out.data_ptr<float>();
  int32_t* ids_out_ptr = topk_ids_out.data_ptr<int32_t>();
  const float scale_f = static_cast<float>(routed_scaling_factor);
  const int topk_i = static_cast<int>(topk);
  const bool use_logit_key = bias_in_logit_space && (bias_ptr != nullptr);

  // Wave B11 Single-Launch Fused Path:
  //   - M <= 8: 62-reg 2 CTA/SM 1D single-launch (wins across 170/128/42-SM)
  //   - M in 33..64 (E % 128 == 0): 62-reg 2D 8x128 sk=4 single-launch
  //   - M in 9..32 (auto, split_k_override == 0): falls through to 2-launch sk=6
  //     (beats 1D sk=1 by -0.23 ms @ c4 and -0.12 ms @ c16 under live GreenCtx overlap!)
  const bool aligned32 =
      ((reinterpret_cast<uintptr_t>(x_ptr) & 31u) == 0u) &&
      ((reinterpret_cast<uintptr_t>(w_ptr) & 31u) == 0u);
  const bool auto_sl_m = (M <= 8) || (M >= 33 && M <= 64 && (E % 128) == 0);
  if (single_launch_mode > 0 && ws != nullptr && aligned32 &&
      (auto_sl_m || (split_k_override > 0 && M <= 64)) &&
      E <= 512 && topk_i <= 16 && (K % 256) == 0) {
    // Tier 0 (M in 33..64, E % 128 == 0): 2D 8x128 (1M x 8N x 2K, 2 CTAs/SM, t2 Bitonic).
    // 8x L1 X reuse + 5..8 parallel last CTAs beats 2-launch across 170/128/42-SM.
    if (M >= 33 && (E % 128) == 0) {
      int sk = 0;
      if (split_k_override > 0) {
        sk = split_k_override;
      } else {
        for (int s = 4; s >= 1; --s) {
          if ((K % (s * 128)) == 0 &&
              static_cast<size_t>(s) * static_cast<size_t>(M) * static_cast<size_t>(E) <=
                  SplitKWorkspace::kMaxPartialFloats) {
            sk = s;
            break;
          }
        }
      }
      if (sk > 0 && sk <= (K / 64) &&
          static_cast<size_t>(sk) * static_cast<size_t>(M) * static_cast<size_t>(E) <=
              SplitKWorkspace::kMaxPartialFloats) {
        launch_fused_2d_8x128_router(
            x_ptr, w_ptr, bias_ptr, ws->partials, ws->counters,
            w_out_ptr, ids_out_ptr, M, E, K, sk, topk_i,
            scale_f, use_logit_key, renormalize, stream);
        return std::make_tuple(topk_weights_out, topk_ids_out);
      }
    }

    // Tier 1 (K % 1024 == 0): 1D BM=8, BN=16, kKWarps=16 (BK=1024, 2 CTAs/SM)
    if ((K % 1024) == 0) {
      int sk = (split_k_override > 0) ? split_k_override : ((M <= 8) ? (K / 1024) : 1);
      if (split_k_override <= 0 && sk > 6) {
        sk = 1;
        for (int s = 6; s >= 1; --s) {
          if ((K % (s * 1024)) == 0) { sk = s; break; }
        }
      }
      if (sk > 0 && sk <= (K / 64) &&
          static_cast<size_t>(sk) * static_cast<size_t>(M) * static_cast<size_t>(E) <=
              SplitKWorkspace::kMaxPartialFloats) {
        if (M == 1) {
          launch_single_launch_fused_router<16, 0, false>(
              x_ptr, w_ptr, bias_ptr, ws->partials, ws->counters,
              w_out_ptr, ids_out_ptr, M, E, K, sk, topk_i,
              scale_f, use_logit_key, renormalize, stream);
        } else if (M <= 4) {
          launch_single_launch_fused_router<16, 1, false>(
              x_ptr, w_ptr, bias_ptr, ws->partials, ws->counters,
              w_out_ptr, ids_out_ptr, M, E, K, sk, topk_i,
              scale_f, use_logit_key, renormalize, stream);
        } else {
          launch_single_launch_fused_router<16, 2, true>(
              x_ptr, w_ptr, bias_ptr, ws->partials, ws->counters,
              w_out_ptr, ids_out_ptr, M, E, K, sk, topk_i,
              scale_f, use_logit_key, renormalize, stream);
        }
        return std::make_tuple(topk_weights_out, topk_ids_out);
      }
    }

    // Tier 2 (K % 512 == 0): 1D BM=8, BN=16, kKWarps=8 (BK=512, 4 CTAs/SM)
    if ((K % 512) == 0) {
      int sk = (split_k_override > 0) ? split_k_override : 1;
      if (split_k_override <= 0 && M <= 8) {
        const int n_tiles = E / 16;
        int max_s = K / 512;
        if (max_s > 8) max_s = 8;
        int target = (170 + n_tiles - 1) / n_tiles;
        if (target > max_s) target = max_s;
        for (int s = target; s >= 1; --s) {
          if ((K % (s * 512)) == 0) { sk = s; break; }
        }
      }
      if (sk > 0 && sk <= (K / 64) &&
          static_cast<size_t>(sk) * static_cast<size_t>(M) * static_cast<size_t>(E) <=
              SplitKWorkspace::kMaxPartialFloats) {
        if (M == 1) {
          launch_single_launch_fused_router<8, 0, false>(
              x_ptr, w_ptr, bias_ptr, ws->partials, ws->counters,
              w_out_ptr, ids_out_ptr, M, E, K, sk, topk_i,
              scale_f, use_logit_key, renormalize, stream);
        } else if (M <= 4) {
          launch_single_launch_fused_router<8, 1, false>(
              x_ptr, w_ptr, bias_ptr, ws->partials, ws->counters,
              w_out_ptr, ids_out_ptr, M, E, K, sk, topk_i,
              scale_f, use_logit_key, renormalize, stream);
        } else {
          launch_single_launch_fused_router<8, 3, true>(
              x_ptr, w_ptr, bias_ptr, ws->partials, ws->counters,
              w_out_ptr, ids_out_ptr, M, E, K, sk, topk_i,
              scale_f, use_logit_key, renormalize, stream);
        }
        return std::make_tuple(topk_weights_out, topk_ids_out);
      }
    }

    // Tier 3 (K % 256 == 0): 1D BM=8, BN=16, kKWarps=4 (BK=256, 4 CTAs/SM)
    {
      int sk = (split_k_override > 0)
          ? split_k_override
          : ((M <= 8) ? choose_single_launch_split_k(M, E, K) : 1);
      if (sk > 0 && sk <= (K / 64) &&
          static_cast<size_t>(sk) * static_cast<size_t>(M) * static_cast<size_t>(E) <=
              SplitKWorkspace::kMaxPartialFloats) {
        if (M == 1) {
          launch_single_launch_fused_router<4, 0, false>(
              x_ptr, w_ptr, bias_ptr, ws->partials, ws->counters,
              w_out_ptr, ids_out_ptr, M, E, K, sk, topk_i,
              scale_f, use_logit_key, renormalize, stream);
        } else {
          launch_single_launch_fused_router<4, 3, true>(
              x_ptr, w_ptr, bias_ptr, ws->partials, ws->counters,
              w_out_ptr, ids_out_ptr, M, E, K, sk, topk_i,
              scale_f, use_logit_key, renormalize, stream);
        }
        return std::make_tuple(topk_weights_out, topk_ids_out);
      }
    }
  }

  const size_t min_partial_floats = static_cast<size_t>(M) * static_cast<size_t>(E);
  const bool ws_fits = (ws != nullptr) &&
                       (min_partial_floats <= SplitKWorkspace::kMaxPartialFloats);

  torch::Tensor fallback_partials;
  float* partials_ptr = nullptr;
  int split_k = 1;

  if (ws_fits) {
    partials_ptr = ws->partials;
    if (split_k_override > 0) {
      split_k = split_k_override;
      if (static_cast<size_t>(split_k) * min_partial_floats > SplitKWorkspace::kMaxPartialFloats) {
        split_k = 1;
      }
    } else if (M <= 8) {
      split_k = choose_split_k(M, E, K, 8, 16, 256, true, true);
    } else if (M <= 16) {
      split_k = choose_split_k(M, E, K, 16, 16, 256, true, true);
    } else {
      split_k = choose_split_k(M, E, K, 32, 16, 128, true, true);
    }
  } else {
    // Only hit for huge M*E > 1M floats (e.g. prefill M > 2048 at E=512) or
    // exhausted 128-slot pool: fall back to a temporary [M, E] FP32 buffer with split_k=1.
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
  return bf16_router_sigmoid_bias_topk_impl(
      x_bf16, w_bf16, router_biases, topk_weights_out, topk_ids_out,
      topk, routed_scaling_factor, bias_in_logit_space, renormalize,
      /*single_launch_mode=*/1, /*split_k_override=*/0);
}

// Benchmark A/B helper: single_launch_mode in {0=2-launch, 1=auto(Wave B11)} + split_k_override
std::tuple<torch::Tensor, torch::Tensor> bf16_router_sigmoid_bias_topk_ab(
    const torch::Tensor& x_bf16,
    const torch::Tensor& w_bf16,
    const c10::optional<torch::Tensor>& router_biases,
    torch::Tensor& topk_weights_out,
    torch::Tensor& topk_ids_out,
    int64_t topk,
    double routed_scaling_factor,
    bool bias_in_logit_space,
    bool renormalize,
    int64_t single_launch_mode,
    int64_t split_k_override) {
  return bf16_router_sigmoid_bias_topk_impl(
      x_bf16, w_bf16, router_biases, topk_weights_out, topk_ids_out,
      topk, routed_scaling_factor, bias_in_logit_space, renormalize,
      static_cast<int>(single_launch_mode), static_cast<int>(split_k_override));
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
        "SM120 fused BF16->FP32 router GEMM + Mistral 5 sigmoid-bias-topk "
        "(Wave B11 single-launch v8.b32 for M<=64 E<=512 K%256==0 topk<=16)",
        py::arg("x_bf16"),
        py::arg("w_bf16"),
        py::arg("router_biases"),
        py::arg("topk_weights_out"),
        py::arg("topk_ids_out"),
        py::arg("topk"),
        py::arg("routed_scaling_factor") = 1.0,
        py::arg("bias_in_logit_space") = true,
        py::arg("renormalize") = true);
  m.def("bf16_router_sigmoid_bias_topk_ab",
        &flan_bf16_router::bf16_router_sigmoid_bias_topk_ab,
        "Wave B11 A/B benchmark helper: single_launch_mode in {0=2L, 1=auto} + split_k_override",
        py::arg("x_bf16"),
        py::arg("w_bf16"),
        py::arg("router_biases"),
        py::arg("topk_weights_out"),
        py::arg("topk_ids_out"),
        py::arg("topk"),
        py::arg("routed_scaling_factor") = 1.0,
        py::arg("bias_in_logit_space") = true,
        py::arg("renormalize") = true,
        py::arg("single_launch_mode") = 1,
        py::arg("split_k_override") = 0);
}
