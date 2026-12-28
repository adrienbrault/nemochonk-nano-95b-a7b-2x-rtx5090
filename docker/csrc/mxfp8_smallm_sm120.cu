// SPDX-License-Identifier: Apache-2.0
// High-throughput SM120 (RTX 5090, 170 SMs, 1.792 TB/s HBM, sm_120a) small-M
// MXFP8 Tensor-Core linear kernels for Mistral 5 NemoChonk-Nano-95B-A7B:
//
//   1. mxfp8_w8a16_tc_sm120(x_bf16, w_e4m3_u8, w_scale_linear_u8, out_bf16,
//                           bias=None, safe_scales=False)
//      Exact BF16/FP32 W8A16 (bit-exact across kSafeScale=true/false; tile K-reduction
//      grouping differs from B7/v3.1 ref by <= 1 ULP BF16):
//      - M == 1: dedicated 2-warp/CTA 0-SMEM 0-barrier 512B-coalesced GEMV kernel.
//      - M >= 2 (Astra #1 transpose-free W8A16 path): swap-AB m16n8k16 feeds contiguous
//        E4M3 weight quartets directly into MMA operand A (zero quad-shuffles, zero weight
//        byte_perm, 2x fewer UE8M0 scale loads on WTileRegs64TF), paired with bank-conflict-
//        free 128-bit LDS.128 X loads matching exact original k and k/32 scale group across
//        BM=8 (M<=8), BM=16 (M<=16), BM=32 (M<=32 & M>32 mid-N, XOR-swizzled 16 KiB SMEM,
//        BN=32 uint4 sk=1/Split-K + BN=16 uint2 Split-K), and BM=64 (M>32 large-N BN=32
//        sk=1 + 256<=N<=512 BN=16 Split-K, XOR-swizzled exact 32 KiB SMEM).
//      - Wave B6/B7/Astra #1 kSafeScale=true specialization (opt-in via safe_scales=True
//        after certifying all E4M3 weights finite and UE8M0 bytes in [10, 142] via
//        check_mxfp8_weights_and_scales_safe): compiles out __all_sync, the FP32 fallback
//        branch, and K-tail predicates when K % (split_k * BK) == 0, while producing
//        0.0 max abs diff (bit-for-bit identical) output vs kSafeScale=false.
//
//   2. mxfp8_w8a8_tc_sm120(x_bf16, w_e4m3_u8, w_scale_linear_u8, out_bf16, bias=None)
//      Native SM120 Blackwell block-scaled FP8 Tensor Core via swap-AB
//      mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e4m3.f32.ue8m0
//      (matching CUTLASS SM120::BLOCKSCALED::SM120_16x8x32_TN_VS).
//      Fuses per-32-element OCP/FlashInfer UE8M0 MXFP8 quantization of X[M, K] directly
//      into the CTA shared-memory load prologue (zero separate quant kernel, zero extra
//      HBM round-trip, zero weight dequantization!).
//
//   Shared properties:
//   - 100% CUDA graph capture & replay safe (zero dynamic allocations, deterministic grid
//     from (M, N, K), wave-aware single-launch deterministic Split-K with self-resetting
//     L2-coherent counters and __ldcg partial reads).
//   - Supports any M >= 1, N % 16 == 0, and K % 32 == 0.

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <torch/extension.h>

#include <cstdint>
#include <limits>
#include <mutex>
#include <type_traits>

namespace flan_mxfp8_tc {

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200) && \
    (__CUDACC_VER_MAJOR__ > 12 ||                        \
     (__CUDACC_VER_MAJOR__ == 12 && __CUDACC_VER_MINOR__ >= 8))
#define FLAN_SM120_MXFP8_TC_ENABLED 1
#else
#define FLAN_SM120_MXFP8_TC_ENABLED 0
#endif

// ============================================================================
// Lazy per-(device, stream, capture_mode) Split-K scratch pool (zero hang, 8 MiB):
// - Allocated lazily on first Split-K demand (0 bytes when only split_k == 1 runs).
// - Capture-owned slots (is_capture_slot == true) and eager-stream slots
//   (is_capture_slot == false) are strictly disjoint so CUDA-graph replay can never
//   collide with eager execution on the same or any other stream, while allocating
//   only 1 capture slot per capturing stream (~4.0625 MiB, never exhausting slots
//   or leaking VRAM across vLLM piecewise+full graph captures, and never touching
//   PyTorch's caching/CuMemAllocator inside multi-stream Green-Context graphs).
// - Ownership contract: distinct graphs captured on the same stream must not be
//   replayed concurrently on different streams (matching vLLM's serialized replay).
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
  static constexpr int kMaxSlots = 64;  // Lazily allocated on Split-K demand
  std::mutex mu;
  SplitKSlot slots[kMaxSlots] = {};
};

static DeviceSplitKPool g_splitk_pools[16] = {};

static inline bool is_stream_capturing(cudaStream_t stream) {
  cudaStreamCaptureStatus cap_status = cudaStreamCaptureStatusNone;
  const cudaError_t err = cudaStreamIsCapturing(stream, &cap_status);
  if (err != cudaSuccess) {
    (void)cudaGetLastError();
    return true;
  }
  return cap_status != cudaStreamCaptureStatusNone;
}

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
    int M, int N, int K, int BM, int BN, int BK, bool has_ws,
    bool legacy_v31 = false) {
  if (!has_ws || K < 1024) return 1;
  const int64_t m_tiles = (static_cast<int64_t>(M) + BM - 1) / BM;
  const int64_t n_tiles = static_cast<int64_t>(N) / BN;
  const int64_t base_tiles_64 = m_tiles * n_tiles;
  // Wave B6: >= 160 CTAs already fills >= 94% of SM120's 170 SMs in 1 single wave
  // with >= 512 KiB of weight loads in flight; skip Split-K to eliminate partials
  // traffic, __threadfence(), atomicAdd, __ldcg, and wave-2 tail overhead!
  const int64_t min_no_split = 160;
  if (base_tiles_64 >= min_no_split) return 1;
  const int base_tiles = static_cast<int>(base_tiles_64);

  // Keep >= 512 K elements per split and fit within SplitKWorkspace.
  const int max_by_k = K / 512;
  const int max_by_ws_tiles =
      (base_tiles <= static_cast<int>(SplitKWorkspace::kMaxCounters))
          ? static_cast<int>(SplitKWorkspace::kMaxPartialFloats /
                             (static_cast<size_t>(base_tiles) * BM * BN))
          : 1;
  int max_splits = max_by_k < max_by_ws_tiles ? max_by_k : max_by_ws_tiles;
  if (max_splits > 8) max_splits = 8;
  if (max_splits <= 1) return 1;

  if (!legacy_v31) {
    // Wave-aware 1-wave target on SM120 (170 SMs): prefer the largest clean
    // split_k <= floor(170 / base_tiles) that reaches >= 112 CTAs without
    // spilling into a partial 2nd wave!
    int one_wave_max = 170 / base_tiles;
    if (one_wave_max > max_splits) one_wave_max = max_splits;
    if (one_wave_max >= 2) {
      for (int s = one_wave_max; s >= 2; --s) {
        if (base_tiles * s >= 112 && (K % (s * BK)) == 0) return s;
      }
      for (int s = one_wave_max; s >= 2; --s) {
        if (base_tiles * s >= 112 && (K % (s * 32)) == 0) return s;
      }
    }
  }

  int target = (170 + base_tiles - 1) / base_tiles;
  if (target < 2) target = 2;
  if (target > max_splits) target = max_splits;

  // Prefer a split_k that divides K cleanly into multiples of BK (best warp balance
  // and unlocks kSafeScale aligned-K specialization).
  for (int s = target; s <= max_splits; ++s) {
    if ((K % (s * BK)) == 0) return s;
  }
  for (int s = target - 1; s >= 2; --s) {
    if ((K % (s * BK)) == 0) return s;
  }
  // Fall back to clean multiple of 32.
  for (int s = target; s >= 2; --s) {
    if ((K % (s * 32)) == 0) return s;
  }
  return target;
}

// ============================================================================
// Device primitives: cp.async, in-quad butterfly transposes, MMA wrappers,
// exact 0-ULP E4M3x2 + UE8M0 -> BF16x2 conversions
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

// Blackwell 256-bit aligned vector type (32 bytes = 8 uint32 words)
struct alignas(32) u32x8 {
  uint32_t r0, r1, r2, r3, r4, r5, r6, r7;
};

// Blackwell 256-bit streaming/cached global load (requires 32-byte aligned address):
//   - kStreamW == true:  ld.global.nc.L1::no_allocate.L2::evict_first.v8.b32
//     (bypasses L1 completely so hot X stays in L1; evict-first in L2 so streaming
//     weights never evict hot activations/KV/FITQ2 tiles; 128B full cache line per quad!)
//   - kStreamW == false: ld.global.nc.v8.b32 (caches hot X or multi-m_tile W in L1/L2)
template <bool kStreamW>
__device__ __forceinline__ u32x8 ld_w_v8(const void* gmem_src) {
  u32x8 v;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200)
  if constexpr (kStreamW) {
    asm("ld.global.nc.L1::no_allocate.L2::evict_first.v8.b32 "
        "{%0, %1, %2, %3, %4, %5, %6, %7}, [%8];\n"
        : "=r"(v.r0), "=r"(v.r1), "=r"(v.r2), "=r"(v.r3),
          "=r"(v.r4), "=r"(v.r5), "=r"(v.r6), "=r"(v.r7)
        : "l"(gmem_src));
  } else {
    asm("ld.global.nc.v8.b32 "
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

// Streaming 128-bit & 64-bit weight load helpers (Wave B9 Pro #5 / Wave B11):
//   When kStreamW == true (m_tiles == 1, every weight tile is read exactly once),
//   ld.global.cs applies evict-first cache policy so streaming weights do not evict
//   hot activations (X) or concurrent FITQ2 tiles from L1/L2. (Note: Blackwell's
//   .L1::no_allocate.L2::evict_first modifier is exclusive to 256-bit .v8.b32!)
template <bool kStreamW>
__device__ __forceinline__ uint4 ld_w_u4(const void* gmem_src) {
  if constexpr (kStreamW) {
    uint4 v;
    asm("ld.global.cs.v4.u32 {%0, %1, %2, %3}, [%4];\n"
        : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
        : "l"(gmem_src));
    return v;
  } else {
    return __ldg(reinterpret_cast<const uint4*>(gmem_src));
  }
}

template <bool kStreamW>
__device__ __forceinline__ uint2 ld_w_u2(const void* gmem_src) {
  if constexpr (kStreamW) {
    uint2 v;
    asm("ld.global.cs.v2.u32 {%0, %1}, [%2];\n"
        : "=r"(v.x), "=r"(v.y)
        : "l"(gmem_src));
    return v;
  } else {
    return __ldg(reinterpret_cast<const uint2*>(gmem_src));
  }
}

// Transposes 4 uint32_t words across the 4 lanes of a quad (t0 = lane & 3):
//   Input:  lane t0 holds v = {row[t0][0], row[t0][1], row[t0][2], row[t0][3]}
//   Output: lane t0 holds r0=row[0][t0], r1=row[1][t0], r2=row[2][t0], r3=row[3][t0]
// Uses only 4 __shfl_xor_sync instructions and zero shared memory.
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

// Transposes 32 contiguous E4M3 bytes (loaded as uint2 per lane across 4 quad lanes t0=0..3)
// directly into two m16n8k16-ready uint32 registers:
//   r0 = K[0..15]  packed as {k=t0*2, k=t0*2+1, k=8+t0*2,  k=8+t0*2+1}
//   r1 = K[16..31] packed as {k=16+t0*2, k=17+t0*2, k=24+t0*2, k=25+t0*2}
// Uses only 3 __shfl_xor_sync + 2 __byte_perm instructions and zero shared memory.
__device__ __forceinline__ void quad_transpose_32_to_k16(
    uint2 v, int t0, uint32_t& r0, uint32_t& r1) {
  const uint32_t s1 = __shfl_xor_sync(0xFFFFFFFFu, (t0 & 1) ? v.x : v.y, 1);
  const uint32_t a = (t0 & 1) ? s1 : v.x;
  const uint32_t b = (t0 & 1) ? v.y : s1;
  const uint32_t p0 = __byte_perm(a, b, 0x5410u);
  const uint32_t p1 = __byte_perm(a, b, 0x7632u);

  const uint32_t u = __shfl_xor_sync(0xFFFFFFFFu, (t0 & 1) ? p0 : p1, 1);
  const uint32_t e0 = (t0 & 1) ? u : p0;
  const uint32_t e1 = (t0 & 1) ? p1 : u;

  const uint32_t w = __shfl_xor_sync(0xFFFFFFFFu, (t0 & 2) ? e0 : e1, 2);
  r0 = (t0 & 2) ? w : e0;
  r1 = (t0 & 2) ? e1 : w;
}

__device__ __forceinline__ __nv_bfloat162 u32_as_bf16x2(uint32_t u) {
  return *reinterpret_cast<const __nv_bfloat162*>(&u);
}

__device__ __forceinline__ float ue8m0_to_float(uint8_t s_u8) {
  if (s_u8 == 0xFFu) return 0.0f;
  if (s_u8 == 0u) return __uint_as_float(0x00400000u);  // exact OCP 2^-127 subnormal
  return __uint_as_float(static_cast<uint32_t>(s_u8) << 23);
}

// Build packed BF16x2 adjusted scale 2^(s_u8 + 112 - 127) = 2^(s_u8 - 15) for the
// register-only fast path (valid for 10 <= s_u8 <= 142, covering 2^-117 .. 32768.0).
__device__ __forceinline__ __nv_bfloat162 make_ue8m0_adj_bf16x2(uint8_t s_u8) {
  const uint32_t s_adj = static_cast<uint32_t>(s_u8) + 112u;
  const uint32_t packed = (s_adj << 23) | (s_adj << 7);
  return *reinterpret_cast<const __nv_bfloat162*>(&packed);
}

// Exact 0-ULP register-only E4M3x2 + UE8M0 -> BF16x2 fast path (10 <= s_u8 <= 142):
//   Every finite E4M3 value (incl. +-0.0 and all 14 E4M3 subnormals) converts via
//   cvt.rn.f16x2.e4m3x2 to FP16 [s|e5|m3|0000000] with e5 in [6, 23] (or 0 for +-0.0).
//   Bit-repacking ((h2 >> 3) & 0x0FFF0FFF) | (h2 & 0x80008000) yields exact normal
//   BF16x2 = val * 2^-112 (and exact +-0.0 for +-0.0). Multiplying by 2^(s_u8 - 15)
//   via native BF16x2 __hmul2 produces the exact 0-ULP scaled BF16x2 in 5 register-only
//   ALU instructions (zero constant-cache LDC warp serialization, zero SMEM bank conflicts,
//   zero FP32 conversions!).
__device__ __forceinline__ uint32_t e4m3x2_to_scaled_bf16x2_fast1(
    uint16_t fp8x2, __nv_bfloat162 scale_adj_b2) {
  const __half2 h2_val = __half2(__nv_cvt_fp8x2_to_halfraw2(
      static_cast<__nv_fp8x2_storage_t>(fp8x2), __NV_E4M3));
  const uint32_t h2 = *reinterpret_cast<const uint32_t*>(&h2_val);
  const uint32_t raw_u32 = ((h2 >> 3) & 0x0FFF0FFFu) | (h2 & 0x80008000u);
  const __nv_bfloat162 raw_b2 = *reinterpret_cast<const __nv_bfloat162*>(&raw_u32);
  const __nv_bfloat162 res = __hmul2(raw_b2, scale_adj_b2);
  return *reinterpret_cast<const uint32_t*>(&res);
}

// Exact FP32 fallback for extreme UE8M0 scales (s_u8 < 10 or s_u8 > 142, including
// s_u8 == 0 -> 2^-127 subnormal, s_u8 == 254 -> 2^+127, s_u8 == 255 -> 0.0).
__device__ __forceinline__ uint32_t e4m3x2_to_scaled_bf16x2_fp32(
    uint16_t fp8x2, float scale) {
  const __half2 h2 = __half2(__nv_cvt_fp8x2_to_halfraw2(
      static_cast<__nv_fp8x2_storage_t>(fp8x2), __NV_E4M3));
  const float2 f2 = __half22float2(h2);
  const __nv_bfloat162 b2 = __floats2bfloat162_rn(f2.x * scale, f2.y * scale);
  return *reinterpret_cast<const uint32_t*>(&b2);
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

// SM120 Blackwell block-scaled MXFP8 (E4M3 x E4M3, UE8M0 per-32) MMA:
//   D[16, 8] = (A[16, 32] * scale_A[16]) @ (B[8, 32] * scale_B[8])^T + C[16, 8]
// Exact CUTLASS SM120::BLOCKSCALED::SM120_16x8x32_TN_VS PTX emission:
//   - ALayout: (lane & 3) = t0, (lane >> 2) = g:
//       a0 = A[g,   t0*4 + 0..3],   a1 = A[g+8, t0*4 + 0..3],
//       a2 = A[g,   16+t0*4 + 0..3],a3 = A[g+8, 16+t0*4 + 0..3]
//   - BLayout:
//       b0 = B[g,   t0*4 + 0..3],   b1 = B[g,   16+t0*4 + 0..3]
//   - SFALayout (scale_vec::1X, tidA=0, bidA=0):
//       lane holds scale_A[row = g + ((lane & 1) << 3)] in byte 0 of sfa0
//   - SFBLayout (scale_vec::1X, tidB=0, bidB=0):
//       lane holds scale_B[col = g] in byte 0 of sfb0
__device__ __forceinline__ void mma_m16n8k32_mxfp8_sm120(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1,
    uint8_t sfa0, uint8_t sfb0) {
#if FLAN_SM120_MXFP8_TC_ENABLED
  static constexpr uint16_t tidA = 0;
  static constexpr uint16_t bidA = 0;
  static constexpr uint16_t tidB = 0;
  static constexpr uint16_t bidB = 0;
  const uint32_t sfa_r = static_cast<uint32_t>(sfa0);
  const uint32_t sfb_r = static_cast<uint32_t>(sfb0);
  const float c0 = d0, c1 = d1, c2 = d2, c3 = d3;
  asm volatile(
      "mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e4m3.f32.ue8m0 "
      "{%0,  %1,  %2,  %3},"
      "{%4,  %5,  %6,  %7},"
      "{%8,  %9},"
      "{%10, %11, %12, %13},"
      "{%14},"
      "{%15, %16},"
      "{%17},"
      "{%18, %19};\n"
      : "=f"(d0), "=f"(d1), "=f"(d2), "=f"(d3)
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
        "r"(b0), "r"(b1),
        "f"(c0), "f"(c1), "f"(c2), "f"(c3),
        "r"(sfa_r), "h"(bidA), "h"(tidA),
        "r"(sfb_r), "h"(bidB), "h"(tidB));
#else
  // Clean software fallback only when compiled for non-sm_120a architectures.
  const int lane = threadIdx.x & 31;
  const int g = lane >> 2;
  const int t0 = lane & 3;
  const uint8_t sa_lo = static_cast<uint8_t>(__shfl_sync(0xFFFFFFFFu, static_cast<int>(sfa0), g * 4 + 0));
  const uint8_t sa_hi = static_cast<uint8_t>(__shfl_sync(0xFFFFFFFFu, static_cast<int>(sfa0), g * 4 + 1));
  const float fa_lo = ue8m0_to_float(sa_lo);
  const float fa_hi = ue8m0_to_float(sa_hi);
  const float fb_g = ue8m0_to_float(sfb0);

  auto unpack_e4m3x4 = [](uint32_t w, float out[4]) {
    const __half2 h0 = __half2(__nv_cvt_fp8x2_to_halfraw2(static_cast<__nv_fp8x2_storage_t>(w & 0xFFFFu), __NV_E4M3));
    const __half2 h1 = __half2(__nv_cvt_fp8x2_to_halfraw2(static_cast<__nv_fp8x2_storage_t>(w >> 16), __NV_E4M3));
    const float2 f0 = __half22float2(h0);
    const float2 f1 = __half22float2(h1);
    out[0] = f0.x; out[1] = f0.y; out[2] = f1.x; out[3] = f1.y;
  };
  float A0[4], A1[4], A2[4], A3[4];
  unpack_e4m3x4(a0, A0); unpack_e4m3x4(a1, A1);
  unpack_e4m3x4(a2, A2); unpack_e4m3x4(a3, A3);

  #pragma unroll
  for (int col = 0; col < 8; ++col) {
    const uint32_t b0_c = __shfl_sync(0xFFFFFFFFu, b0, col * 4 + t0);
    const uint32_t b1_c = __shfl_sync(0xFFFFFFFFu, b1, col * 4 + t0);
    const float fb_c = __shfl_sync(0xFFFFFFFFu, fb_g, col * 4 + 0);
    float B0[4], B1[4];
    unpack_e4m3x4(b0_c, B0);
    unpack_e4m3x4(b1_c, B1);
    float s_lo = 0.0f, s_hi = 0.0f;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
      s_lo = fmaf(A0[i], B0[i], s_lo);
      s_lo = fmaf(A2[i], B1[i], s_lo);
      s_hi = fmaf(A1[i], B0[i], s_hi);
      s_hi = fmaf(A3[i], B1[i], s_hi);
    }
    s_lo += __shfl_xor_sync(0xFFFFFFFFu, s_lo, 1);
    s_lo += __shfl_xor_sync(0xFFFFFFFFu, s_lo, 2);
    s_hi += __shfl_xor_sync(0xFFFFFFFFu, s_hi, 1);
    s_hi += __shfl_xor_sync(0xFFFFFFFFu, s_hi, 2);
    if (t0 == (col >> 1)) {
      if ((col & 1) == 0) {
        d0 = fmaf(s_lo, fa_lo * fb_c, d0);
        d2 = fmaf(s_hi, fa_hi * fb_c, d2);
      } else {
        d1 = fmaf(s_lo, fa_lo * fb_c, d1);
        d3 = fmaf(s_hi, fa_hi * fb_c, d3);
      }
    }
  }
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
// Shared epilogue: intra-CTA K-warp reduction + optional deterministic Split-K
// Compile-time kSplitK specialization eliminates partials/counters/__threadfence()
// registers and instructions on the split_k == 1 fast path.
// ============================================================================
template <int BM, int BN, int kNWarps, int kKWarps, bool kSplitK>
__device__ __forceinline__ void epilogue_reduce_and_store(
    float (&acc)[BM / 8][4],
    float* smem_epi,              // [kKWarps][BM][BN + 1]
    const __nv_bfloat16* __restrict__ bias,
    __nv_bfloat16* __restrict__ out,
    float* __restrict__ partials,
    int32_t* __restrict__ counters,
    int M, int N,
    int m_base, int n_base,
    int n_warp, int k_warp, int lane,
    int tile_id, int k_split, int split_k) {
  constexpr int kMT = BM / 8;
  constexpr int kBnPad = BN + 1;  // +1 float pad eliminates bank conflicts
  constexpr int kEpiSlice = BM * kBnPad;
  constexpr int kBnLog2 = (BN == 64) ? 6 : ((BN == 32) ? 5 : 4);
  static_assert(BN == 16 || BN == 32 || BN == 64, "BN must be 16, 32, or 64");

  const int g = lane >> 2;
  const int t0 = lane & 3;
  const int n_local_0 = n_warp * 16 + g;
  const int n_local_1 = n_local_0 + 8;

  // Stage each warp's [16, BM] tile into smem_epi[k_warp][m_local][n_local]
  float* my_slice = smem_epi + k_warp * kEpiSlice;
  #pragma unroll
  for (int mt = 0; mt < kMT; ++mt) {
    const int m0 = mt * 8 + t0 * 2;
    const int m1 = m0 + 1;
    my_slice[m0 * kBnPad + n_local_0] = acc[mt][0];
    my_slice[m1 * kBnPad + n_local_0] = acc[mt][1];
    my_slice[m0 * kBnPad + n_local_1] = acc[mt][2];
    my_slice[m1 * kBnPad + n_local_1] = acc[mt][3];
  }
  __syncthreads();

  constexpr int kThreads = kNWarps * kKWarps * 32;
  const int tid = threadIdx.x;
  const int m_valid = (M - m_base < BM) ? (M - m_base) : BM;
  const int total_elems = m_valid * BN;

  if constexpr (!kSplitK) {
    for (int idx = tid; idx < total_elems; idx += kThreads) {
      const int ml = idx >> kBnLog2;
      const int nl = idx & (BN - 1);
      float sum = 0.0f;
      #pragma unroll
      for (int kw = 0; kw < kKWarps; ++kw) {
        sum += smem_epi[kw * kEpiSlice + ml * kBnPad + nl];
      }
      const int gn = n_base + nl;
      if (bias != nullptr) {
        sum += __bfloat162float(__ldg(bias + gn));
      }
      out[static_cast<int64_t>(m_base + ml) * N + gn] = __float2bfloat16(sum);
    }
  } else {
    // Deterministic single-launch Split-K reduction:
    // 1. Every CTA writes its coalesced partial tile to global L2-resident scratch.
    const size_t tile_stride = static_cast<size_t>(BM) * BN;
    float* my_partial =
        partials + (static_cast<size_t>(tile_id) * split_k + k_split) * tile_stride;
    for (int idx = tid; idx < total_elems; idx += kThreads) {
      const int ml = idx >> kBnLog2;
      const int nl = idx & (BN - 1);
      float sum = 0.0f;
      #pragma unroll
      for (int kw = 0; kw < kKWarps; ++kw) {
        sum += smem_epi[kw * kEpiSlice + ml * kBnPad + nl];
      }
      my_partial[idx] = sum;
    }

    // 2. Ensure all partial writes are globally visible in L2, then publish arrival with
    // explicit GPU-scope acquire-release ordering so the final CTA's partial reads
    // synchronize-with every preceding split's partial stores.
    __threadfence();
    __syncthreads();

    // Reuse smem_epi[0] (dead after __syncthreads above) so static SMEM stays exact
    // (32,768 B for BM=64 -> 3 CTAs/SM on SM120 with zero extra SMEM block rounding).
    if (tid == 0) {
      const int arrived = atomic_add_acq_rel_gpu(&counters[tile_id], 1) + 1;
      smem_epi[0] = (arrived == split_k) ? 1.0f : 0.0f;
    }
    __syncthreads();

    if (smem_epi[0] == 0.0f) return;

    // 3. Last arriving CTA sums all splits in deterministic order using __ldcg (bypass L1).
    const float* base_partial =
        partials + static_cast<size_t>(tile_id) * split_k * tile_stride;
    for (int idx = tid; idx < total_elems; idx += kThreads) {
      float sum = 0.0f;
      for (int s = 0; s < split_k; ++s) {
        sum += __ldcg(base_partial + static_cast<size_t>(s) * tile_stride + idx);
      }
      const int ml = idx >> kBnLog2;
      const int nl = idx & (BN - 1);
      const int gn = n_base + nl;
      if (bias != nullptr) {
        sum += __bfloat162float(__ldg(bias + gn));
      }
      out[static_cast<int64_t>(m_base + ml) * N + gn] = __float2bfloat16(sum);
    }
    __syncthreads();

    // 4. Self-reset semaphore directly in L2 with GPU-scope release ordering before CTA exits
    // (ready for next launch/graph replay).
    if (tid == 0) {
      st_release_gpu_s32(&counters[tile_id], 0);
    }
  }
}

// ============================================================================
// Wave B6 Helper: Fast GPU UE8M0 safe-scale certification ([10, 142])
//   Checks whether every UE8M0 scale byte satisfies 10 <= s_u8 <= 142
//   (scales 2^-117 .. 32768.0). Called once at model load / wake; callers
//   passing safe_scales=true to mxfp8_w8a16_tc_sm120 incur zero host sync.
// ============================================================================
__device__ __forceinline__ bool byte_scale_unsafe(uint8_t b) {
  return (static_cast<unsigned>(b) - 10u) > 132u;
}

__device__ __forceinline__ bool u32_scales_unsafe(uint32_t w) {
  return byte_scale_unsafe(static_cast<uint8_t>(w & 0xFFu)) ||
         byte_scale_unsafe(static_cast<uint8_t>((w >> 8) & 0xFFu)) ||
         byte_scale_unsafe(static_cast<uint8_t>((w >> 16) & 0xFFu)) ||
         byte_scale_unsafe(static_cast<uint8_t>(w >> 24));
}

__global__ void __launch_bounds__(256, 4) check_mxfp8_scales_safe_kernel(
    const uint8_t* __restrict__ scales,
    int64_t numel,
    int32_t* __restrict__ out_unsafe) {
  const int64_t tid = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
  bool bad = false;

  if ((reinterpret_cast<uintptr_t>(scales) & 15u) == 0u) {
    const int64_t n_vec = numel >> 4;
    const uint4* vec_ptr = reinterpret_cast<const uint4*>(scales);
    for (int64_t i = tid; i < n_vec; i += stride) {
      const uint4 v = __ldg(vec_ptr + i);
      if (u32_scales_unsafe(v.x) || u32_scales_unsafe(v.y) ||
          u32_scales_unsafe(v.z) || u32_scales_unsafe(v.w)) {
        bad = true;
        break;
      }
    }
    const int64_t tail_start = n_vec << 4;
    for (int64_t i = tail_start + tid; i < numel; i += stride) {
      if (byte_scale_unsafe(__ldg(scales + i))) {
        bad = true;
        break;
      }
    }
  } else {
    for (int64_t i = tid; i < numel; i += stride) {
      if (byte_scale_unsafe(__ldg(scales + i))) {
        bad = true;
        break;
      }
    }
  }

  if (__any_sync(0xFFFFFFFFu, bad)) {
    if ((threadIdx.x & 31) == 0) {
      atomicExch(out_unsafe, 1);
    }
  }
}

// ============================================================================
// Wave B6.1 Helper: Fast GPU E4M3FN finite weight certification (no 0x7f / 0xff NaN)
//   For any byte b, m = (b & 0x7f) is in [0x00, 0x7f]. Adding 0x01 sets bit 7 (0x80)
//   iff m == 0x7f (b == 0x7f or b == 0xff, the only two E4M3FN NaN encodings), and
//   never carries across bytes because bit 7 of m is 0.
// ============================================================================
__device__ __forceinline__ bool byte_e4m3_nan(uint8_t b) {
  return (b & 0x7Fu) == 0x7Fu;
}

__device__ __forceinline__ uint32_t u32_e4m3_nan_mask(uint32_t v) {
  return (((v & 0x7F7F7F7Fu) + 0x01010101u) & 0x80808080u);
}

__global__ void __launch_bounds__(256, 4) check_mxfp8_weights_finite_kernel(
    const uint8_t* __restrict__ weights,
    int64_t numel,
    int32_t* __restrict__ out_unsafe) {
  const int64_t tid = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
  bool bad = false;

  if ((reinterpret_cast<uintptr_t>(weights) & 15u) == 0u) {
    const int64_t n_vec = numel >> 4;
    const uint4* vec_ptr = reinterpret_cast<const uint4*>(weights);
    for (int64_t i = tid; i < n_vec; i += stride) {
      const uint4 v = __ldg(vec_ptr + i);
      if ((u32_e4m3_nan_mask(v.x) | u32_e4m3_nan_mask(v.y) |
           u32_e4m3_nan_mask(v.z) | u32_e4m3_nan_mask(v.w)) != 0u) {
        bad = true;
        break;
      }
    }
    const int64_t tail_start = n_vec << 4;
    for (int64_t i = tail_start + tid; i < numel; i += stride) {
      if (byte_e4m3_nan(__ldg(weights + i))) {
        bad = true;
        break;
      }
    }
  } else {
    for (int64_t i = tid; i < numel; i += stride) {
      if (byte_e4m3_nan(__ldg(weights + i))) {
        bad = true;
        break;
      }
    }
  }

  if (__any_sync(0xFFFFFFFFu, bad)) {
    if ((threadIdx.x & 31) == 0) {
      atomicExch(out_unsafe, 1);
    }
  }
}

// ============================================================================
// KERNEL 0: Dedicated M=1 Lossless W8A16 MXFP8 GEMV (0 SMEM, 0 barriers, 0 Split-K)
//   2 warps/CTA (64 threads), 1 output row/warp, 512B coalesced uint4 weight loads,
//   L1-resident broadcast X loads. Fills all 170 SMs even at N=512 (256 CTAs).
//   Scales weights before multiplying by X so finite inputs (e.g. x=2^127, w=2, s=126)
//   cannot spuriously overflow before scaling.
//   kSafeScale=true (when safe_scales && K % 512 == 0) eliminates col < K branch
//   and s_u8 == 0/255 checks with 0.0 max abs diff vs kSafeScale=false.
// ============================================================================
__device__ __forceinline__ float dot4_fp8_bf16_scaled(
    uint32_t w4, uint32_t x01, uint32_t x23, float scale, float acc) {
  const __half2 h0 = __half2(__nv_cvt_fp8x2_to_halfraw2(
      static_cast<__nv_fp8x2_storage_t>(w4 & 0xFFFFu), __NV_E4M3));
  const __half2 h1 = __half2(__nv_cvt_fp8x2_to_halfraw2(
      static_cast<__nv_fp8x2_storage_t>(w4 >> 16), __NV_E4M3));
  const float2 fw0 = __half22float2(h0);
  const float2 fw1 = __half22float2(h1);
  const float2 fx0 = __bfloat1622float2(u32_as_bf16x2(x01));
  const float2 fx1 = __bfloat1622float2(u32_as_bf16x2(x23));
  acc = fmaf(__fmul_rn(fw0.x, scale), fx0.x, acc);
  acc = fmaf(__fmul_rn(fw0.y, scale), fx0.y, acc);
  acc = fmaf(__fmul_rn(fw1.x, scale), fx1.x, acc);
  acc = fmaf(__fmul_rn(fw1.y, scale), fx1.y, acc);
  return acc;
}

template <bool kSafeScale, bool kStreamW = false>
__global__ void __launch_bounds__(64, 8) mxfp8_w8a16_m1_sm120_kernel(
    const __nv_bfloat16* __restrict__ x,     // [1, K]
    const uint8_t* __restrict__ w,           // [N, K] E4M3FN
    const uint8_t* __restrict__ ws,          // [N, K / 32] UE8M0
    const __nv_bfloat16* __restrict__ bias,  // [N] or nullptr
    __nv_bfloat16* __restrict__ out,         // [1, N]
    int N, int K) {
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int n = static_cast<int>(blockIdx.x) * 2 + warp;
  if (n >= N) return;

  const uint8_t* w_row = w + static_cast<int64_t>(n) * K;
  const uint8_t* ws_row = ws + static_cast<int64_t>(n) * (K >> 5);

  float acc = 0.0f;
  for (int k = 0; k < K; k += 512) {
    const int col = k + (lane << 4);
    if constexpr (kSafeScale) {
      const uint4 w_u4 = ld_w_u4<kStreamW>(w_row + col);
      const uint8_t s_u8 = __ldg(ws_row + (col >> 5));
      const float scale = __uint_as_float(static_cast<uint32_t>(s_u8) << 23);
      const uint4* xp = reinterpret_cast<const uint4*>(x + col);
      const uint4 x0 = __ldg(xp);
      const uint4 x1 = __ldg(xp + 1);
      acc = dot4_fp8_bf16_scaled(w_u4.x, x0.x, x0.y, scale, acc);
      acc = dot4_fp8_bf16_scaled(w_u4.y, x0.z, x0.w, scale, acc);
      acc = dot4_fp8_bf16_scaled(w_u4.z, x1.x, x1.y, scale, acc);
      acc = dot4_fp8_bf16_scaled(w_u4.w, x1.z, x1.w, scale, acc);
    } else {
      if (col < K) {
        const uint4 w_u4 = ld_w_u4<kStreamW>(w_row + col);
        const uint8_t s_u8 = __ldg(ws_row + (col >> 5));
        const float scale = ue8m0_to_float(s_u8);
        const uint4* xp = reinterpret_cast<const uint4*>(x + col);
        const uint4 x0 = __ldg(xp);
        const uint4 x1 = __ldg(xp + 1);
        acc = dot4_fp8_bf16_scaled(w_u4.x, x0.x, x0.y, scale, acc);
        acc = dot4_fp8_bf16_scaled(w_u4.y, x0.z, x0.w, scale, acc);
        acc = dot4_fp8_bf16_scaled(w_u4.z, x1.x, x1.y, scale, acc);
        acc = dot4_fp8_bf16_scaled(w_u4.w, x1.z, x1.w, scale, acc);
      }
    }
  }

  #pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    acc += __shfl_down_sync(0xFFFFFFFFu, acc, off);
  }
  if (lane == 0) {
    if (bias != nullptr) {
      acc += __bfloat162float(__ldg(bias + n));
    }
    out[n] = __float2bfloat16(acc);
  }
}

// Wave B10: Dedicated M=1 Lossless W8A16 MXFP8 GEMV with Blackwell 256-bit v8.b32
// streaming weight loads (ld.global.nc.L1::no_allocate.L2::evict_first.v8.b32):
//   - Each lane loads 32 contiguous E4M3 weights (1 exact UE8M0 scale block) = 1,024 B/warp/iter!
//   - 2x fewer scale loads, 2x higher HBM MLP (1-iter software-pipelined v8 prefetch on kSafeScale),
//     L1 completely reserved for X[1, K].
//   - Bit-exact (0.0 max abs diff) between kSafeScale=true and kSafeScale=false.
template <bool kSafeScale, bool kStreamW = true, bool kPrefetch = true>
__global__ void __launch_bounds__(64, 8) mxfp8_w8a16_m1_v8_sm120_kernel(
    const __nv_bfloat16* __restrict__ x,     // [1, K] (32B aligned)
    const uint8_t* __restrict__ w,           // [N, K] E4M3FN (32B aligned)
    const uint8_t* __restrict__ ws,          // [N, K / 32] UE8M0
    const __nv_bfloat16* __restrict__ bias,  // [N] or nullptr
    __nv_bfloat16* __restrict__ out,         // [1, N]
    int N, int K) {
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int n = static_cast<int>(blockIdx.x) * 2 + warp;
  if (n >= N) return;

  const uint8_t* w_row = w + static_cast<int64_t>(n) * K;
  const uint8_t* ws_row = ws + static_cast<int64_t>(n) * (K >> 5);

  float acc = 0.0f;
  if constexpr (kSafeScale && kPrefetch) {
    // Host guarantees safe_scales (10 <= s_u8 <= 142) and K % 1024 == 0 (K >= 1024).
    const int num_iters = K >> 10;
    int col = lane << 5;
    u32x8 w_cur = ld_w_v8<kStreamW>(w_row + col);
    uint8_t s_cur = __ldg(ws_row + (col >> 5));
    for (int it = 0; it < num_iters; ++it) {
      const bool has_next = (it + 1 < num_iters);
      u32x8 w_next;
      uint8_t s_next = 127u;
      if (has_next) {
        const int next_col = col + 1024;
        w_next = ld_w_v8<kStreamW>(w_row + next_col);
        s_next = __ldg(ws_row + (next_col >> 5));
      }
      const float scale = __uint_as_float(static_cast<uint32_t>(s_cur) << 23);
      const u32x8 x_lo = ld_w_v8<false>(x + col);
      acc = dot4_fp8_bf16_scaled(w_cur.r0, x_lo.r0, x_lo.r1, scale, acc);
      acc = dot4_fp8_bf16_scaled(w_cur.r1, x_lo.r2, x_lo.r3, scale, acc);
      acc = dot4_fp8_bf16_scaled(w_cur.r2, x_lo.r4, x_lo.r5, scale, acc);
      acc = dot4_fp8_bf16_scaled(w_cur.r3, x_lo.r6, x_lo.r7, scale, acc);
      const u32x8 x_hi = ld_w_v8<false>(x + col + 16);
      acc = dot4_fp8_bf16_scaled(w_cur.r4, x_hi.r0, x_hi.r1, scale, acc);
      acc = dot4_fp8_bf16_scaled(w_cur.r5, x_hi.r2, x_hi.r3, scale, acc);
      acc = dot4_fp8_bf16_scaled(w_cur.r6, x_hi.r4, x_hi.r5, scale, acc);
      acc = dot4_fp8_bf16_scaled(w_cur.r7, x_hi.r6, x_hi.r7, scale, acc);
      if (has_next) {
        w_cur = w_next;
        s_cur = s_next;
        col += 1024;
      }
    }
  } else if constexpr (kSafeScale && !kPrefetch) {
    for (int k = 0; k < K; k += 1024) {
      const int col = k + (lane << 5);
      const u32x8 w_v8 = ld_w_v8<kStreamW>(w_row + col);
      const uint8_t s_u8 = __ldg(ws_row + (col >> 5));
      const float scale = __uint_as_float(static_cast<uint32_t>(s_u8) << 23);
      const u32x8 x_lo = ld_w_v8<false>(x + col);
      acc = dot4_fp8_bf16_scaled(w_v8.r0, x_lo.r0, x_lo.r1, scale, acc);
      acc = dot4_fp8_bf16_scaled(w_v8.r1, x_lo.r2, x_lo.r3, scale, acc);
      acc = dot4_fp8_bf16_scaled(w_v8.r2, x_lo.r4, x_lo.r5, scale, acc);
      acc = dot4_fp8_bf16_scaled(w_v8.r3, x_lo.r6, x_lo.r7, scale, acc);
      const u32x8 x_hi = ld_w_v8<false>(x + col + 16);
      acc = dot4_fp8_bf16_scaled(w_v8.r4, x_hi.r0, x_hi.r1, scale, acc);
      acc = dot4_fp8_bf16_scaled(w_v8.r5, x_hi.r2, x_hi.r3, scale, acc);
      acc = dot4_fp8_bf16_scaled(w_v8.r6, x_hi.r4, x_hi.r5, scale, acc);
      acc = dot4_fp8_bf16_scaled(w_v8.r7, x_hi.r6, x_hi.r7, scale, acc);
    }
  } else {
    for (int k = 0; k < K; k += 1024) {
      const int col = k + (lane << 5);
      if (col < K) {
        const u32x8 w_v8 = ld_w_v8<kStreamW>(w_row + col);
        const uint8_t s_u8 = __ldg(ws_row + (col >> 5));
        const float scale = ue8m0_to_float(s_u8);
        const u32x8 x_lo = ld_w_v8<false>(x + col);
        acc = dot4_fp8_bf16_scaled(w_v8.r0, x_lo.r0, x_lo.r1, scale, acc);
        acc = dot4_fp8_bf16_scaled(w_v8.r1, x_lo.r2, x_lo.r3, scale, acc);
        acc = dot4_fp8_bf16_scaled(w_v8.r2, x_lo.r4, x_lo.r5, scale, acc);
        acc = dot4_fp8_bf16_scaled(w_v8.r3, x_lo.r6, x_lo.r7, scale, acc);
        const u32x8 x_hi = ld_w_v8<false>(x + col + 16);
        acc = dot4_fp8_bf16_scaled(w_v8.r4, x_hi.r0, x_hi.r1, scale, acc);
        acc = dot4_fp8_bf16_scaled(w_v8.r5, x_hi.r2, x_hi.r3, scale, acc);
        acc = dot4_fp8_bf16_scaled(w_v8.r6, x_hi.r4, x_hi.r5, scale, acc);
        acc = dot4_fp8_bf16_scaled(w_v8.r7, x_hi.r6, x_hi.r7, scale, acc);
      }
    }
  }

  #pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    acc += __shfl_down_sync(0xFFFFFFFFu, acc, off);
  }
  if (lane == 0) {
    if (bias != nullptr) {
      acc += __bfloat162float(__ldg(bias + n));
    }
    out[n] = __float2bfloat16(acc);
  }
}

// ============================================================================
// KERNEL 1: Exact BF16/FP32 W8A16 Swap-AB BF16 Tensor Core (m16n8k16)
//   Astra #1 (kTransposeFree=true, production) + Wave B7 ref (kTransposeFree=false):
//   Block: 128 threads (4 warps), 100% coalesced 32B/64B-per-row weight loads
//   - Astra #1 transpose-free weight path (kTransposeFree=true):
//       * Zero quad_transpose_4x4 / quad_transpose_32_to_k16 / __byte_perm on weights!
//       * For 64 K/warp (WTileRegs64TF): lane t0 in {0..3} loads contiguous 16 E4M3 bytes
//         at k_lane = k_w + 16*t0 -> ALL 16 bytes share ONE UE8M0 scale block k_lane >> 5
//         (t0 in {0,1} -> blk 0; t0 in {2,3} -> blk 1), halving scale loads & scale ops!
//         MMA #p (p=0..3) feeds w_word(p) directly into (a0, a2) & (a1, a3), pairing with
//         exact matching X[m, k_lane + 4*p + 0..3] via 0-bank-conflict LDS.128 (uint4) loads!
//       * For 32 K/warp (WTileRegs32): lane t0 loads contiguous 8 E4M3 bytes at k_32 + 8*t0
//         (all in scale block k_32 >> 5), feeding (wc.lo.x, wc.lo.y) directly into 2 MMAs
//         paired with ONE 0-bank-conflict LDS.128 X load at c8 = (k_warp*4 + t0) ^ ((g&1)<<2)!
//   - BM=8, 16: 128-bit uint4 double-buffered (64 K/warp, padded SMEM kStrideU4 = kBkU4+1)
//       * BN=32, kNWarps=2, kKWarps=2, BK=128 (BM=8: 4.25 KiB, BM=16: 8.5 KiB)
//       * BN=16, kNWarps=1, kKWarps=4, BK=256 (BM=8: 8.25 KiB, BM=16: 16.5 KiB)
//   - BM=32 (M=17..32 & M>32 mid-N): XOR-swizzled 16.0 KiB SMEM (0 bank conflicts)
//       * BN=32, kNWarps=2, kKWarps=2, BK=128: 128-bit uint4, sk=1 & Split-K
//       * BN=16, kNWarps=1, kKWarps=4, BK=128: 64-bit uint2, Split-K enabled
//   - BM=64 (M>32 large-N & N<=512): XOR-swizzled exact 32.0 KiB SMEM (0 bank conflicts,
//     3 CTAs/SM, 1x W load + 0x transpose + 1x 5-insn dequant across 8 m-tiles, 0 spills!)
//       * BN=32, kNWarps=2, kKWarps=2, BK=128: 128-bit uint4, sk=1 only
//       * BN=16, kNWarps=1, kKWarps=4, BK=128: 64-bit uint2, Split-K enabled
//   - kSafeScale=true specialization (certified [10, 142] scales + K % (split_k*BK) == 0):
//     compiles out __all_sync, FP32 fallback branch, and K-tail checks; bit-exact!
//   Grid: (ceil(M / BM), N / BN, split_k) so m_tiles share W[n_tile] hot in 96 MiB L2.
// ============================================================================
struct WTileRegs64 {
  uint4 lo;
  uint4 hi;
  uint32_t s_packed;  // byte0=s_lo0, byte1=s_lo1, byte2=s_hi0, byte3=s_hi1 (9 regs total!)
};

struct WTileRegs64TF {
  uint4 lo;
  uint4 hi;
  uint16_t s_lo_hi;  // lo byte = s_lo, hi byte = s_hi for k_lane >> 5 (9 regs, 2 scale loads!)
};

struct WTileRegs32 {
  uint2 lo;
  uint2 hi;
  uint16_t s_lo_hi;  // lo byte = s_lo, hi byte = s_hi (5 regs total!)
};

// kSwizzleMode:
//   0: none (BM=8/16 padded kStrideU4 = kBkU4 + 1)
//   1: c8 ^ (ml & 7)                             (Wave B7 ref, BM=32/64, 0-bank-conflict LDS.32)
//   2: c8 ^ (ml & 1)                             (Astra #1 BM=32/64 kKPerWarp=64, 0-bank-conflict LDS.128)
//   3: c8 ^ ((ml & 1) << 2)                      (Astra #1 BM=32/64 kKPerWarp=32, 0-bank-conflict LDS.128)
//   4: c8 ^ ((c8 >> 3) & 1) ^ ((ml & 1) << 1)    (Wave B11 BK=256 kKPerWarp=128, 0-bank-conflict LDS.128)
template <int BM, int kBkU4, int kStrideU4, bool kAlignedK, int kSwizzleMode, int kThreads = 128>
__device__ __forceinline__ void issue_x_tile_cp_async(
    uint4* dst_base,
    const __nv_bfloat16* __restrict__ x,
    int M, int K, int m_base, int kb_tile, int k_end, int tid) {
  constexpr int kXLoadIters = (BM * kBkU4) / kThreads;
  static_assert((BM * kBkU4) % kThreads == 0, "Exact uniform cp.async count per thread");
  static_assert(kBkU4 == 16 || kBkU4 == 32 || kBkU4 == 64, "BK=128 (16), 256 (32), or 512 (64 u4)");
  static_assert(kSwizzleMode >= 0 && kSwizzleMode <= 4, "Invalid kSwizzleMode");
  static_assert(kSwizzleMode == 0 ||
                    (kSwizzleMode <= 3 && kBkU4 == 16 && kStrideU4 == 16) ||
                    (kSwizzleMode == 4 && (kBkU4 == 32 || kBkU4 == 64) && kStrideU4 == kBkU4),
                "XOR swizzle requires BK=128/stride=16 (modes 1..3) or BK=256/512/stride=kBkU4 (mode 4)");
  constexpr int kBkU4Shift = (kBkU4 == 64) ? 6 : ((kBkU4 == 32) ? 5 : 4);
  constexpr int kBkU4Mask = kBkU4 - 1;
  #pragma unroll
  for (int it = 0; it < kXLoadIters; ++it) {
    const int idx = tid + it * kThreads;
    const int ml = idx >> kBkU4Shift;
    const int c8 = idx & kBkU4Mask;
    int c8_dst;
    if constexpr (kSwizzleMode == 1) {
      c8_dst = c8 ^ (ml & 7);
    } else if constexpr (kSwizzleMode == 2) {
      c8_dst = c8 ^ (ml & 1);
    } else if constexpr (kSwizzleMode == 3) {
      c8_dst = c8 ^ ((ml & 1) << 2);
    } else if constexpr (kSwizzleMode == 4) {
      c8_dst = c8 ^ ((c8 >> 3) & 1) ^ ((ml & 1) << 1);
    } else {
      c8_dst = c8;
    }
    const int gm = m_base + ml;
    const int gk = kb_tile + (c8 << 3);
    const bool valid = kAlignedK ? (gm < M) : ((gm < M) && (gk < k_end));
    const void* src = valid
        ? static_cast<const void*>(x + static_cast<int64_t>(gm) * K + gk)
        : static_cast<const void*>(x);
    cp_async_cg_16_pred(dst_base + ml * kStrideU4 + c8_dst, src, valid);
  }
  cp_async_commit_group();
}

template <bool kAlignedK, bool kStreamW = false>
__device__ __forceinline__ WTileRegs64TF load_w_tile_64_tf(
    const uint8_t* __restrict__ w_row_lo,
    const uint8_t* __restrict__ w_row_hi,
    const uint8_t* __restrict__ ws_row_lo,
    const uint8_t* __restrict__ ws_row_hi,
    int kb_tile, int k_end, int k_warp, int t0) {
  WTileRegs64TF r;
  const int k_lane = kb_tile + k_warp * 64 + (t0 << 4);
  if constexpr (kAlignedK) {
    r.lo = ld_w_u4<kStreamW>(w_row_lo + k_lane);
    r.hi = ld_w_u4<kStreamW>(w_row_hi + k_lane);
    const int s_idx = k_lane >> 5;
    const uint8_t s_lo = __ldg(ws_row_lo + s_idx);
    const uint8_t s_hi = __ldg(ws_row_hi + s_idx);
    r.s_lo_hi = static_cast<uint16_t>(s_lo) | (static_cast<uint16_t>(s_hi) << 8);
  } else {
    if (k_lane < k_end) {
      r.lo = ld_w_u4<kStreamW>(w_row_lo + k_lane);
      r.hi = ld_w_u4<kStreamW>(w_row_hi + k_lane);
      const int s_idx = k_lane >> 5;
      const uint8_t s_lo = __ldg(ws_row_lo + s_idx);
      const uint8_t s_hi = __ldg(ws_row_hi + s_idx);
      r.s_lo_hi = static_cast<uint16_t>(s_lo) | (static_cast<uint16_t>(s_hi) << 8);
    } else {
      r.lo = make_uint4(0u, 0u, 0u, 0u);
      r.hi = make_uint4(0u, 0u, 0u, 0u);
      r.s_lo_hi = static_cast<uint16_t>(127u | (127u << 8));
    }
  }
  return r;
}

template <bool kAlignedK>
__device__ __forceinline__ WTileRegs64 load_w_tile_64(
    const uint8_t* __restrict__ w_row_lo,
    const uint8_t* __restrict__ w_row_hi,
    const uint8_t* __restrict__ ws_row_lo,
    const uint8_t* __restrict__ ws_row_hi,
    int kb_tile, int k_end, int k_warp, int t0) {
  WTileRegs64 r;
  const int k_w = kb_tile + k_warp * 64;
  if constexpr (kAlignedK) {
    // Host guarantees (k_end - k_start) % BK == 0 and 2-byte aligned ws pointer:
    // k_w + 64 <= k_end and s_idx = k_w >> 5 is even, so uint16_t loads fetch both scales!
    r.lo = __ldg(reinterpret_cast<const uint4*>(w_row_lo + k_w + (t0 << 4)));
    r.hi = __ldg(reinterpret_cast<const uint4*>(w_row_hi + k_w + (t0 << 4)));
    const int s_idx = k_w >> 5;
    const uint16_t s_lo01 = __ldg(reinterpret_cast<const uint16_t*>(ws_row_lo + s_idx));
    const uint16_t s_hi01 = __ldg(reinterpret_cast<const uint16_t*>(ws_row_hi + s_idx));
    r.s_packed = static_cast<uint32_t>(s_lo01) | (static_cast<uint32_t>(s_hi01) << 16);
  } else {
    if (k_w < k_end) {
      const bool has_64 = (k_w + 64 <= k_end);
      const bool load_valid = has_64 || (t0 < 2);
      r.lo = load_valid
          ? __ldg(reinterpret_cast<const uint4*>(w_row_lo + k_w + (t0 << 4)))
          : make_uint4(0u, 0u, 0u, 0u);
      r.hi = load_valid
          ? __ldg(reinterpret_cast<const uint4*>(w_row_hi + k_w + (t0 << 4)))
          : make_uint4(0u, 0u, 0u, 0u);
      const int s_idx = k_w >> 5;
      const uint32_t s_lo0 = __ldg(ws_row_lo + s_idx);
      const uint32_t s_hi0 = __ldg(ws_row_hi + s_idx);
      const uint32_t s_lo1 = has_64 ? __ldg(ws_row_lo + s_idx + 1) : 127u;
      const uint32_t s_hi1 = has_64 ? __ldg(ws_row_hi + s_idx + 1) : 127u;
      r.s_packed = s_lo0 | (s_lo1 << 8) | (s_hi0 << 16) | (s_hi1 << 24);
    } else {
      r.lo = make_uint4(0u, 0u, 0u, 0u);
      r.hi = make_uint4(0u, 0u, 0u, 0u);
      r.s_packed = 0x7F7F7F7Fu;
    }
  }
  return r;
}

template <bool kAlignedK, bool kStreamW = false>
__device__ __forceinline__ WTileRegs32 load_w_tile_32(
    const uint8_t* __restrict__ w_row_lo,
    const uint8_t* __restrict__ w_row_hi,
    const uint8_t* __restrict__ ws_row_lo,
    const uint8_t* __restrict__ ws_row_hi,
    int k_32, int k_end, int t0) {
  WTileRegs32 r;
  if constexpr (kAlignedK) {
    // 4 lanes x 8B (uint2) = 32B contiguous per row (1 exact cache sector, 100% coalesced)
    r.lo = ld_w_u2<kStreamW>(w_row_lo + k_32 + (t0 << 3));
    r.hi = ld_w_u2<kStreamW>(w_row_hi + k_32 + (t0 << 3));
    const int s_idx = k_32 >> 5;
    const uint8_t s_lo = __ldg(ws_row_lo + s_idx);
    const uint8_t s_hi = __ldg(ws_row_hi + s_idx);
    r.s_lo_hi = static_cast<uint16_t>(s_lo) | (static_cast<uint16_t>(s_hi) << 8);
  } else {
    if (k_32 < k_end) {
      r.lo = ld_w_u2<kStreamW>(w_row_lo + k_32 + (t0 << 3));
      r.hi = ld_w_u2<kStreamW>(w_row_hi + k_32 + (t0 << 3));
      const int s_idx = k_32 >> 5;
      const uint8_t s_lo = __ldg(ws_row_lo + s_idx);
      const uint8_t s_hi = __ldg(ws_row_hi + s_idx);
      r.s_lo_hi = static_cast<uint16_t>(s_lo) | (static_cast<uint16_t>(s_hi) << 8);
    } else {
      r.lo = make_uint2(0u, 0u);
      r.hi = make_uint2(0u, 0u);
      r.s_lo_hi = static_cast<uint16_t>(127u | (127u << 8));
    }
  }
  return r;
}

template <int kMT, int kStrideU32, bool kSwizzleX>
__device__ __forceinline__ void mma_k16_w8a16_fast1(
    float (&acc)[kMT][4],
    uint32_t r_lo, uint32_t r_hi,
    __nv_bfloat162 sb_lo, __nv_bfloat162 sb_hi,
    const uint32_t* stage_u32,
    int k_smem_k16_u32, int g, int t0) {
  const uint32_t a0 = e4m3x2_to_scaled_bf16x2_fast1(static_cast<uint16_t>(r_lo & 0xFFFFu), sb_lo);
  const uint32_t a1 = e4m3x2_to_scaled_bf16x2_fast1(static_cast<uint16_t>(r_hi & 0xFFFFu), sb_hi);
  const uint32_t a2 = e4m3x2_to_scaled_bf16x2_fast1(static_cast<uint16_t>(r_lo >> 16), sb_lo);
  const uint32_t a3 = e4m3x2_to_scaled_bf16x2_fast1(static_cast<uint16_t>(r_hi >> 16), sb_hi);
  if constexpr (kSwizzleX) {
    static_assert(kStrideU32 == 64, "XOR swizzle requires BK=128 (kStrideU32=64)");
    const int c8_0 = k_smem_k16_u32 >> 2;
    const int c8_1 = c8_0 + 1;
    const uint32_t* p0 = stage_u32 + g * 64 + ((c8_0 ^ g) << 2) + t0;
    const uint32_t* p1 = stage_u32 + g * 64 + ((c8_1 ^ g) << 2) + t0;
    #pragma unroll
    for (int mt = 0; mt < kMT; ++mt) {
      const uint32_t b0 = p0[mt * 512];
      const uint32_t b1 = p1[mt * 512];
      mma_m16n8k16_bf16(
          acc[mt][0], acc[mt][1], acc[mt][2], acc[mt][3],
          a0, a1, a2, a3, b0, b1);
    }
  } else {
    const int col_u32 = k_smem_k16_u32 + t0;
    #pragma unroll
    for (int mt = 0; mt < kMT; ++mt) {
      const uint32_t* x_row = stage_u32 + (mt * 8 + g) * kStrideU32 + col_u32;
      const uint32_t b0 = x_row[0];
      const uint32_t b1 = x_row[4];
      mma_m16n8k16_bf16(
          acc[mt][0], acc[mt][1], acc[mt][2], acc[mt][3],
          a0, a1, a2, a3, b0, b1);
    }
  }
}

template <int kMT, int kStrideU32, bool kSwizzleX>
__device__ __forceinline__ void mma_k16_w8a16_fp32(
    float (&acc)[kMT][4],
    uint32_t r_lo, uint32_t r_hi,
    float f_lo, float f_hi,
    const uint32_t* stage_u32,
    int k_smem_k16_u32, int g, int t0) {
  const uint32_t a0 = e4m3x2_to_scaled_bf16x2_fp32(static_cast<uint16_t>(r_lo & 0xFFFFu), f_lo);
  const uint32_t a1 = e4m3x2_to_scaled_bf16x2_fp32(static_cast<uint16_t>(r_hi & 0xFFFFu), f_hi);
  const uint32_t a2 = e4m3x2_to_scaled_bf16x2_fp32(static_cast<uint16_t>(r_lo >> 16), f_lo);
  const uint32_t a3 = e4m3x2_to_scaled_bf16x2_fp32(static_cast<uint16_t>(r_hi >> 16), f_hi);
  if constexpr (kSwizzleX) {
    static_assert(kStrideU32 == 64, "XOR swizzle requires BK=128 (kStrideU32=64)");
    const int c8_0 = k_smem_k16_u32 >> 2;
    const int c8_1 = c8_0 + 1;
    const uint32_t* p0 = stage_u32 + g * 64 + ((c8_0 ^ g) << 2) + t0;
    const uint32_t* p1 = stage_u32 + g * 64 + ((c8_1 ^ g) << 2) + t0;
    #pragma unroll
    for (int mt = 0; mt < kMT; ++mt) {
      const uint32_t b0 = p0[mt * 512];
      const uint32_t b1 = p1[mt * 512];
      mma_m16n8k16_bf16(
          acc[mt][0], acc[mt][1], acc[mt][2], acc[mt][3],
          a0, a1, a2, a3, b0, b1);
    }
  } else {
    const int col_u32 = k_smem_k16_u32 + t0;
    #pragma unroll
    for (int mt = 0; mt < kMT; ++mt) {
      const uint32_t* x_row = stage_u32 + (mt * 8 + g) * kStrideU32 + col_u32;
      const uint32_t b0 = x_row[0];
      const uint32_t b1 = x_row[4];
      mma_m16n8k16_bf16(
          acc[mt][0], acc[mt][1], acc[mt][2], acc[mt][3],
          a0, a1, a2, a3, b0, b1);
    }
  }
}

template <int kMT, int kStrideU32, bool kSwizzleX>
__device__ __forceinline__ void mma_k16_w8a16_lowreg(
    float (&acc)[kMT][4],
    uint32_t r_lo, uint32_t r_hi,
    bool fast1,
    uint8_t s_lo, uint8_t s_hi,
    const uint32_t* stage_u32,
    int k_smem_k16_u32, int g, int t0) {
  uint32_t a0, a1, a2, a3;
  if (fast1) {
    const __nv_bfloat162 sb_lo = make_ue8m0_adj_bf16x2(s_lo);
    const __nv_bfloat162 sb_hi = make_ue8m0_adj_bf16x2(s_hi);
    a0 = e4m3x2_to_scaled_bf16x2_fast1(static_cast<uint16_t>(r_lo & 0xFFFFu), sb_lo);
    a1 = e4m3x2_to_scaled_bf16x2_fast1(static_cast<uint16_t>(r_hi & 0xFFFFu), sb_hi);
    a2 = e4m3x2_to_scaled_bf16x2_fast1(static_cast<uint16_t>(r_lo >> 16), sb_lo);
    a3 = e4m3x2_to_scaled_bf16x2_fast1(static_cast<uint16_t>(r_hi >> 16), sb_hi);
  } else {
    const float f_lo = ue8m0_to_float(s_lo);
    const float f_hi = ue8m0_to_float(s_hi);
    a0 = e4m3x2_to_scaled_bf16x2_fp32(static_cast<uint16_t>(r_lo & 0xFFFFu), f_lo);
    a1 = e4m3x2_to_scaled_bf16x2_fp32(static_cast<uint16_t>(r_hi & 0xFFFFu), f_hi);
    a2 = e4m3x2_to_scaled_bf16x2_fp32(static_cast<uint16_t>(r_lo >> 16), f_lo);
    a3 = e4m3x2_to_scaled_bf16x2_fp32(static_cast<uint16_t>(r_hi >> 16), f_hi);
  }
  if constexpr (kSwizzleX) {
    static_assert(kStrideU32 == 64, "XOR swizzle requires BK=128 (kStrideU32=64)");
    const int c8_0 = k_smem_k16_u32 >> 2;
    const int c8_1 = c8_0 + 1;
    const uint32_t* p0 = stage_u32 + g * 64 + ((c8_0 ^ g) << 2) + t0;
    const uint32_t* p1 = stage_u32 + g * 64 + ((c8_1 ^ g) << 2) + t0;
    #pragma unroll
    for (int mt = 0; mt < kMT; ++mt) {
      const uint32_t b0 = p0[mt * 512];
      const uint32_t b1 = p1[mt * 512];
      mma_m16n8k16_bf16(
          acc[mt][0], acc[mt][1], acc[mt][2], acc[mt][3],
          a0, a1, a2, a3, b0, b1);
    }
  } else {
    const int col_u32 = k_smem_k16_u32 + t0;
    #pragma unroll
    for (int mt = 0; mt < kMT; ++mt) {
      const uint32_t* x_row = stage_u32 + (mt * 8 + g) * kStrideU32 + col_u32;
      const uint32_t b0 = x_row[0];
      const uint32_t b1 = x_row[4];
      mma_m16n8k16_bf16(
          acc[mt][0], acc[mt][1], acc[mt][2], acc[mt][3],
          a0, a1, a2, a3, b0, b1);
    }
  }
}

template <int kMT, int kStrideU32, bool kLowReg, bool kSafeScale, bool kSwizzleX>
__device__ __forceinline__ void run_k32_group_w8a16(
    float (&acc)[kMT][4],
    uint32_t r_lo0, uint32_t r_lo1,
    uint32_t r_hi0, uint32_t r_hi1,
    uint8_t s_lo, uint8_t s_hi,
    const uint32_t* stage_u32,
    int k_smem_base_u32, int g, int t0) {
  if constexpr (kSafeScale) {
    // Certified safe scales (10 <= s_u8 <= 142): zero __all_sync, zero FP32 fallback!
    const __nv_bfloat162 sb_lo = make_ue8m0_adj_bf16x2(s_lo);
    const __nv_bfloat162 sb_hi = make_ue8m0_adj_bf16x2(s_hi);
    mma_k16_w8a16_fast1<kMT, kStrideU32, kSwizzleX>(
        acc, r_lo0, r_hi0, sb_lo, sb_hi, stage_u32, k_smem_base_u32, g, t0);
    mma_k16_w8a16_fast1<kMT, kStrideU32, kSwizzleX>(
        acc, r_lo1, r_hi1, sb_lo, sb_hi, stage_u32, k_smem_base_u32 + 8, g, t0);
  } else {
    // Warp-uniform check: 10 <= s_u8 <= 142 (scales 2^-117 .. 32768.0) AND zero E4M3 NaN
    // weight bytes (0x7f/0xff) hits the 5-insn register-only BF16x2 fast path; extreme
    // scales (<10 or >142) or E4M3 NaN weights take the exact FP32 fallback (100% IEEE NaN
    // preservation and bit-exact across all s_u8 in [0..255]!).
    const bool no_nan =
        ((u32_e4m3_nan_mask(r_lo0) | u32_e4m3_nan_mask(r_lo1) |
          u32_e4m3_nan_mask(r_hi0) | u32_e4m3_nan_mask(r_hi1)) == 0u);
    const bool fast1 = __all_sync(
        0xFFFFFFFFu,
        no_nan &&
        ((static_cast<unsigned>(s_lo) - 10u) <= 132u) &&
        ((static_cast<unsigned>(s_hi) - 10u) <= 132u));
    if constexpr (kLowReg) {
      mma_k16_w8a16_lowreg<kMT, kStrideU32, kSwizzleX>(
          acc, r_lo0, r_hi0, fast1, s_lo, s_hi, stage_u32, k_smem_base_u32, g, t0);
      mma_k16_w8a16_lowreg<kMT, kStrideU32, kSwizzleX>(
          acc, r_lo1, r_hi1, fast1, s_lo, s_hi, stage_u32, k_smem_base_u32 + 8, g, t0);
    } else {
      if (fast1) {
        const __nv_bfloat162 sb_lo = make_ue8m0_adj_bf16x2(s_lo);
        const __nv_bfloat162 sb_hi = make_ue8m0_adj_bf16x2(s_hi);
        mma_k16_w8a16_fast1<kMT, kStrideU32, kSwizzleX>(
            acc, r_lo0, r_hi0, sb_lo, sb_hi, stage_u32, k_smem_base_u32, g, t0);
        mma_k16_w8a16_fast1<kMT, kStrideU32, kSwizzleX>(
            acc, r_lo1, r_hi1, sb_lo, sb_hi, stage_u32, k_smem_base_u32 + 8, g, t0);
      } else {
        const float f_lo = ue8m0_to_float(s_lo);
        const float f_hi = ue8m0_to_float(s_hi);
        mma_k16_w8a16_fp32<kMT, kStrideU32, kSwizzleX>(
            acc, r_lo0, r_hi0, f_lo, f_hi, stage_u32, k_smem_base_u32, g, t0);
        mma_k16_w8a16_fp32<kMT, kStrideU32, kSwizzleX>(
            acc, r_lo1, r_hi1, f_lo, f_hi, stage_u32, k_smem_base_u32 + 8, g, t0);
      }
    }
  }
}

template <int kMT, int kStrideU32, bool kLowReg, bool kSafeScale, bool kSwizzleX>
__device__ __forceinline__ void compute_w_tile_64(
    float (&acc)[kMT][4],
    const WTileRegs64& wc,
    const uint32_t* stage_u32,
    int k_w, int k_end, int k_warp, int g, int t0) {
  if constexpr (!kSafeScale) {
    if (k_w >= k_end) return;
  }
  const uint4 perm_lo = make_uint4(
      __byte_perm(wc.lo.x, wc.lo.z, 0x5410u),
      __byte_perm(wc.lo.x, wc.lo.z, 0x7632u),
      __byte_perm(wc.lo.y, wc.lo.w, 0x5410u),
      __byte_perm(wc.lo.y, wc.lo.w, 0x7632u));
  const uint4 perm_hi = make_uint4(
      __byte_perm(wc.hi.x, wc.hi.z, 0x5410u),
      __byte_perm(wc.hi.x, wc.hi.z, 0x7632u),
      __byte_perm(wc.hi.y, wc.hi.w, 0x5410u),
      __byte_perm(wc.hi.y, wc.hi.w, 0x7632u));

  uint32_t r_lo[4], r_hi[4];
  quad_transpose_4x4(perm_lo, t0, r_lo[0], r_lo[1], r_lo[2], r_lo[3]);
  quad_transpose_4x4(perm_hi, t0, r_hi[0], r_hi[1], r_hi[2], r_hi[3]);

  const uint8_t s_lo0 = static_cast<uint8_t>(wc.s_packed & 0xFFu);
  const uint8_t s_lo1 = static_cast<uint8_t>((wc.s_packed >> 8) & 0xFFu);
  const uint8_t s_hi0 = static_cast<uint8_t>((wc.s_packed >> 16) & 0xFFu);
  const uint8_t s_hi1 = static_cast<uint8_t>(wc.s_packed >> 24);

  run_k32_group_w8a16<kMT, kStrideU32, kLowReg, kSafeScale, kSwizzleX>(
      acc, r_lo[0], r_lo[1], r_hi[0], r_hi[1],
      s_lo0, s_hi0,
      stage_u32, (k_warp * 64) >> 1, g, t0);
  if constexpr (kSafeScale) {
    run_k32_group_w8a16<kMT, kStrideU32, kLowReg, true, kSwizzleX>(
        acc, r_lo[2], r_lo[3], r_hi[2], r_hi[3],
        s_lo1, s_hi1,
        stage_u32, ((k_warp * 64) + 32) >> 1, g, t0);
  } else {
    if (k_w + 64 <= k_end) {
      run_k32_group_w8a16<kMT, kStrideU32, kLowReg, false, kSwizzleX>(
          acc, r_lo[2], r_lo[3], r_hi[2], r_hi[3],
          s_lo1, s_hi1,
          stage_u32, ((k_warp * 64) + 32) >> 1, g, t0);
    }
  }
}

template <int kMT, int kStrideU32, bool kLowReg, bool kSafeScale, bool kSwizzleX>
__device__ __forceinline__ void compute_w_tile_32(
    float (&acc)[kMT][4],
    const WTileRegs32& wc,
    const uint32_t* stage_u32,
    int k_32, int k_end, int k_smem_base_u32, int g, int t0) {
  if constexpr (!kSafeScale) {
    if (k_32 >= k_end) return;
  }
  uint32_t r_lo0, r_lo1, r_hi0, r_hi1;
  quad_transpose_32_to_k16(wc.lo, t0, r_lo0, r_lo1);
  quad_transpose_32_to_k16(wc.hi, t0, r_hi0, r_hi1);

  const uint8_t s_lo = static_cast<uint8_t>(wc.s_lo_hi & 0xFFu);
  const uint8_t s_hi = static_cast<uint8_t>(wc.s_lo_hi >> 8);
  run_k32_group_w8a16<kMT, kStrideU32, kLowReg, kSafeScale, kSwizzleX>(
      acc, r_lo0, r_lo1, r_hi0, r_hi1,
      s_lo, s_hi, stage_u32, k_smem_base_u32, g, t0);
}

// ============================================================================
// Astra #1 transpose-free W8A16 MMA compute helpers (0 SHFL, 0 PRMT, LDS.128)
// ============================================================================
__device__ __forceinline__ void mma_one_w8a16_fast1_m1(
    float (&acc0)[4],
    uint32_t w_lo, uint32_t w_hi,
    __nv_bfloat162 sb_lo, __nv_bfloat162 sb_hi,
    uint32_t b0, uint32_t b1) {
  const uint32_t a0 = e4m3x2_to_scaled_bf16x2_fast1(static_cast<uint16_t>(w_lo & 0xFFFFu), sb_lo);
  const uint32_t a1 = e4m3x2_to_scaled_bf16x2_fast1(static_cast<uint16_t>(w_hi & 0xFFFFu), sb_hi);
  const uint32_t a2 = e4m3x2_to_scaled_bf16x2_fast1(static_cast<uint16_t>(w_lo >> 16), sb_lo);
  const uint32_t a3 = e4m3x2_to_scaled_bf16x2_fast1(static_cast<uint16_t>(w_hi >> 16), sb_hi);
  mma_m16n8k16_bf16(acc0[0], acc0[1], acc0[2], acc0[3], a0, a1, a2, a3, b0, b1);
}

__device__ __forceinline__ void mma_one_w8a16_fp32_m1(
    float (&acc0)[4],
    uint32_t w_lo, uint32_t w_hi,
    float f_lo, float f_hi,
    uint32_t b0, uint32_t b1) {
  const uint32_t a0 = e4m3x2_to_scaled_bf16x2_fp32(static_cast<uint16_t>(w_lo & 0xFFFFu), f_lo);
  const uint32_t a1 = e4m3x2_to_scaled_bf16x2_fp32(static_cast<uint16_t>(w_hi & 0xFFFFu), f_hi);
  const uint32_t a2 = e4m3x2_to_scaled_bf16x2_fp32(static_cast<uint16_t>(w_lo >> 16), f_lo);
  const uint32_t a3 = e4m3x2_to_scaled_bf16x2_fp32(static_cast<uint16_t>(w_hi >> 16), f_hi);
  mma_m16n8k16_bf16(acc0[0], acc0[1], acc0[2], acc0[3], a0, a1, a2, a3, b0, b1);
}

template <int kMT, int kStrideU4>
__device__ __forceinline__ void mma_pair_w8a16_exec(
    float (&acc)[kMT][4],
    uint32_t a0_0, uint32_t a1_0, uint32_t a2_0, uint32_t a3_0,
    uint32_t a0_1, uint32_t a1_1, uint32_t a2_1, uint32_t a3_1,
    const uint4* x_ptr_u4) {
  static_assert(kMT >= 2 && (kMT % 2) == 0, "mma_pair_w8a16_exec requires even kMT >= 2");
  constexpr int kMtStrideU4 = 8 * kStrideU4;
  #pragma unroll
  for (int mt = 0; mt < kMT; mt += 2) {
    const uint4 xv0 = x_ptr_u4[mt * kMtStrideU4];
    const uint4 xv1 = x_ptr_u4[(mt + 1) * kMtStrideU4];
    mma_m16n8k16_bf16(
        acc[mt][0], acc[mt][1], acc[mt][2], acc[mt][3],
        a0_0, a1_0, a2_0, a3_0, xv0.x, xv0.y);
    mma_m16n8k16_bf16(
        acc[mt + 1][0], acc[mt + 1][1], acc[mt + 1][2], acc[mt + 1][3],
        a0_0, a1_0, a2_0, a3_0, xv1.x, xv1.y);
    mma_m16n8k16_bf16(
        acc[mt][0], acc[mt][1], acc[mt][2], acc[mt][3],
        a0_1, a1_1, a2_1, a3_1, xv0.z, xv0.w);
    mma_m16n8k16_bf16(
        acc[mt + 1][0], acc[mt + 1][1], acc[mt + 1][2], acc[mt + 1][3],
        a0_1, a1_1, a2_1, a3_1, xv1.z, xv1.w);
  }
}

template <int kMT, int kStrideU4>
__device__ __forceinline__ void mma_pair_w8a16_fast1(
    float (&acc)[kMT][4],
    uint32_t w_lo0, uint32_t w_hi0,
    uint32_t w_lo1, uint32_t w_hi1,
    __nv_bfloat162 sb_lo, __nv_bfloat162 sb_hi,
    const uint4* x_ptr_u4) {
  const uint32_t a0_0 = e4m3x2_to_scaled_bf16x2_fast1(static_cast<uint16_t>(w_lo0 & 0xFFFFu), sb_lo);
  const uint32_t a1_0 = e4m3x2_to_scaled_bf16x2_fast1(static_cast<uint16_t>(w_hi0 & 0xFFFFu), sb_hi);
  const uint32_t a2_0 = e4m3x2_to_scaled_bf16x2_fast1(static_cast<uint16_t>(w_lo0 >> 16), sb_lo);
  const uint32_t a3_0 = e4m3x2_to_scaled_bf16x2_fast1(static_cast<uint16_t>(w_hi0 >> 16), sb_hi);
  const uint32_t a0_1 = e4m3x2_to_scaled_bf16x2_fast1(static_cast<uint16_t>(w_lo1 & 0xFFFFu), sb_lo);
  const uint32_t a1_1 = e4m3x2_to_scaled_bf16x2_fast1(static_cast<uint16_t>(w_hi1 & 0xFFFFu), sb_hi);
  const uint32_t a2_1 = e4m3x2_to_scaled_bf16x2_fast1(static_cast<uint16_t>(w_lo1 >> 16), sb_lo);
  const uint32_t a3_1 = e4m3x2_to_scaled_bf16x2_fast1(static_cast<uint16_t>(w_hi1 >> 16), sb_hi);
  mma_pair_w8a16_exec<kMT, kStrideU4>(
      acc, a0_0, a1_0, a2_0, a3_0, a0_1, a1_1, a2_1, a3_1, x_ptr_u4);
}

template <int kMT, int kStrideU4>
__device__ __forceinline__ void mma_pair_w8a16_fp32(
    float (&acc)[kMT][4],
    uint32_t w_lo0, uint32_t w_hi0,
    uint32_t w_lo1, uint32_t w_hi1,
    float f_lo, float f_hi,
    const uint4* x_ptr_u4) {
  const uint32_t a0_0 = e4m3x2_to_scaled_bf16x2_fp32(static_cast<uint16_t>(w_lo0 & 0xFFFFu), f_lo);
  const uint32_t a1_0 = e4m3x2_to_scaled_bf16x2_fp32(static_cast<uint16_t>(w_hi0 & 0xFFFFu), f_hi);
  const uint32_t a2_0 = e4m3x2_to_scaled_bf16x2_fp32(static_cast<uint16_t>(w_lo0 >> 16), f_lo);
  const uint32_t a3_0 = e4m3x2_to_scaled_bf16x2_fp32(static_cast<uint16_t>(w_hi0 >> 16), f_hi);
  const uint32_t a0_1 = e4m3x2_to_scaled_bf16x2_fp32(static_cast<uint16_t>(w_lo1 & 0xFFFFu), f_lo);
  const uint32_t a1_1 = e4m3x2_to_scaled_bf16x2_fp32(static_cast<uint16_t>(w_hi1 & 0xFFFFu), f_hi);
  const uint32_t a2_1 = e4m3x2_to_scaled_bf16x2_fp32(static_cast<uint16_t>(w_lo1 >> 16), f_lo);
  const uint32_t a3_1 = e4m3x2_to_scaled_bf16x2_fp32(static_cast<uint16_t>(w_hi1 >> 16), f_hi);
  mma_pair_w8a16_exec<kMT, kStrideU4>(
      acc, a0_0, a1_0, a2_0, a3_0, a0_1, a1_1, a2_1, a3_1, x_ptr_u4);
}

template <int kMT, int kStrideU4>
__device__ __forceinline__ void mma_pair_w8a16_lowreg(
    float (&acc)[kMT][4],
    uint32_t w_lo0, uint32_t w_hi0,
    uint32_t w_lo1, uint32_t w_hi1,
    bool fast1,
    uint8_t s_lo, uint8_t s_hi,
    const uint4* x_ptr_u4) {
  uint32_t a0_0, a1_0, a2_0, a3_0;
  uint32_t a0_1, a1_1, a2_1, a3_1;
  if (fast1) {
    const __nv_bfloat162 sb_lo = make_ue8m0_adj_bf16x2(s_lo);
    const __nv_bfloat162 sb_hi = make_ue8m0_adj_bf16x2(s_hi);
    a0_0 = e4m3x2_to_scaled_bf16x2_fast1(static_cast<uint16_t>(w_lo0 & 0xFFFFu), sb_lo);
    a1_0 = e4m3x2_to_scaled_bf16x2_fast1(static_cast<uint16_t>(w_hi0 & 0xFFFFu), sb_hi);
    a2_0 = e4m3x2_to_scaled_bf16x2_fast1(static_cast<uint16_t>(w_lo0 >> 16), sb_lo);
    a3_0 = e4m3x2_to_scaled_bf16x2_fast1(static_cast<uint16_t>(w_hi0 >> 16), sb_hi);
    a0_1 = e4m3x2_to_scaled_bf16x2_fast1(static_cast<uint16_t>(w_lo1 & 0xFFFFu), sb_lo);
    a1_1 = e4m3x2_to_scaled_bf16x2_fast1(static_cast<uint16_t>(w_hi1 & 0xFFFFu), sb_hi);
    a2_1 = e4m3x2_to_scaled_bf16x2_fast1(static_cast<uint16_t>(w_lo1 >> 16), sb_lo);
    a3_1 = e4m3x2_to_scaled_bf16x2_fast1(static_cast<uint16_t>(w_hi1 >> 16), sb_hi);
  } else {
    const float f_lo = ue8m0_to_float(s_lo);
    const float f_hi = ue8m0_to_float(s_hi);
    a0_0 = e4m3x2_to_scaled_bf16x2_fp32(static_cast<uint16_t>(w_lo0 & 0xFFFFu), f_lo);
    a1_0 = e4m3x2_to_scaled_bf16x2_fp32(static_cast<uint16_t>(w_hi0 & 0xFFFFu), f_hi);
    a2_0 = e4m3x2_to_scaled_bf16x2_fp32(static_cast<uint16_t>(w_lo0 >> 16), f_lo);
    a3_0 = e4m3x2_to_scaled_bf16x2_fp32(static_cast<uint16_t>(w_hi0 >> 16), f_hi);
    a0_1 = e4m3x2_to_scaled_bf16x2_fp32(static_cast<uint16_t>(w_lo1 & 0xFFFFu), f_lo);
    a1_1 = e4m3x2_to_scaled_bf16x2_fp32(static_cast<uint16_t>(w_hi1 & 0xFFFFu), f_hi);
    a2_1 = e4m3x2_to_scaled_bf16x2_fp32(static_cast<uint16_t>(w_lo1 >> 16), f_lo);
    a3_1 = e4m3x2_to_scaled_bf16x2_fp32(static_cast<uint16_t>(w_hi1 >> 16), f_hi);
  }
  mma_pair_w8a16_exec<kMT, kStrideU4>(
      acc, a0_0, a1_0, a2_0, a3_0, a0_1, a1_1, a2_1, a3_1, x_ptr_u4);
}

template <int kMT, int kStrideU4, bool kLowReg, bool kSafeScale, bool kSwizzleX>
__device__ __forceinline__ void compute_w_tile_64_tf(
    float (&acc)[kMT][4],
    const WTileRegs64TF& wc,
    const uint4* stage_u4,
    int k_w, int k_end, int k_warp, int g, int t0) {
  if constexpr (!kSafeScale) {
    if (k_w >= k_end) return;
  }
  const int c8_0 = (k_warp << 3) + (t0 << 1);
  const int c8_1 = c8_0 + 1;
  const int c8_0_dst = kSwizzleX ? (c8_0 ^ (g & 1)) : c8_0;
  const int c8_1_dst = kSwizzleX ? (c8_1 ^ (g & 1)) : c8_1;
  const uint4* x_ptr_0 = stage_u4 + g * kStrideU4 + c8_0_dst;
  const uint4* x_ptr_1 = stage_u4 + g * kStrideU4 + c8_1_dst;

  const uint8_t s_lo = static_cast<uint8_t>(wc.s_lo_hi & 0xFFu);
  const uint8_t s_hi = static_cast<uint8_t>(wc.s_lo_hi >> 8);

  if constexpr (kSafeScale) {
    if constexpr (kMT == 1) {
      const uint4 xv0 = x_ptr_0[0];
      const uint4 xv1 = x_ptr_1[0];
      const __nv_bfloat162 sb_lo = make_ue8m0_adj_bf16x2(s_lo);
      const __nv_bfloat162 sb_hi = make_ue8m0_adj_bf16x2(s_hi);
      mma_one_w8a16_fast1_m1(acc[0], wc.lo.x, wc.hi.x, sb_lo, sb_hi, xv0.x, xv0.y);
      mma_one_w8a16_fast1_m1(acc[0], wc.lo.y, wc.hi.y, sb_lo, sb_hi, xv0.z, xv0.w);
      mma_one_w8a16_fast1_m1(acc[0], wc.lo.z, wc.hi.z, sb_lo, sb_hi, xv1.x, xv1.y);
      mma_one_w8a16_fast1_m1(acc[0], wc.lo.w, wc.hi.w, sb_lo, sb_hi, xv1.z, xv1.w);
    } else {
      const __nv_bfloat162 sb_lo = make_ue8m0_adj_bf16x2(s_lo);
      const __nv_bfloat162 sb_hi = make_ue8m0_adj_bf16x2(s_hi);
      mma_pair_w8a16_fast1<kMT, kStrideU4>(
          acc, wc.lo.x, wc.hi.x, wc.lo.y, wc.hi.y, sb_lo, sb_hi, x_ptr_0);
      mma_pair_w8a16_fast1<kMT, kStrideU4>(
          acc, wc.lo.z, wc.hi.z, wc.lo.w, wc.hi.w, sb_lo, sb_hi, x_ptr_1);
    }
  } else {
    const bool no_nan =
        ((u32_e4m3_nan_mask(wc.lo.x) | u32_e4m3_nan_mask(wc.lo.y) |
          u32_e4m3_nan_mask(wc.lo.z) | u32_e4m3_nan_mask(wc.lo.w) |
          u32_e4m3_nan_mask(wc.hi.x) | u32_e4m3_nan_mask(wc.hi.y) |
          u32_e4m3_nan_mask(wc.hi.z) | u32_e4m3_nan_mask(wc.hi.w)) == 0u);
    const bool fast1 = __all_sync(
        0xFFFFFFFFu,
        no_nan &&
        ((static_cast<unsigned>(s_lo) - 10u) <= 132u) &&
        ((static_cast<unsigned>(s_hi) - 10u) <= 132u));
    if constexpr (kMT == 1) {
      const uint4 xv0 = x_ptr_0[0];
      const uint4 xv1 = x_ptr_1[0];
      if (fast1) {
        const __nv_bfloat162 sb_lo = make_ue8m0_adj_bf16x2(s_lo);
        const __nv_bfloat162 sb_hi = make_ue8m0_adj_bf16x2(s_hi);
        mma_one_w8a16_fast1_m1(acc[0], wc.lo.x, wc.hi.x, sb_lo, sb_hi, xv0.x, xv0.y);
        mma_one_w8a16_fast1_m1(acc[0], wc.lo.y, wc.hi.y, sb_lo, sb_hi, xv0.z, xv0.w);
        mma_one_w8a16_fast1_m1(acc[0], wc.lo.z, wc.hi.z, sb_lo, sb_hi, xv1.x, xv1.y);
        mma_one_w8a16_fast1_m1(acc[0], wc.lo.w, wc.hi.w, sb_lo, sb_hi, xv1.z, xv1.w);
      } else {
        const float f_lo = ue8m0_to_float(s_lo);
        const float f_hi = ue8m0_to_float(s_hi);
        mma_one_w8a16_fp32_m1(acc[0], wc.lo.x, wc.hi.x, f_lo, f_hi, xv0.x, xv0.y);
        mma_one_w8a16_fp32_m1(acc[0], wc.lo.y, wc.hi.y, f_lo, f_hi, xv0.z, xv0.w);
        mma_one_w8a16_fp32_m1(acc[0], wc.lo.z, wc.hi.z, f_lo, f_hi, xv1.x, xv1.y);
        mma_one_w8a16_fp32_m1(acc[0], wc.lo.w, wc.hi.w, f_lo, f_hi, xv1.z, xv1.w);
      }
    } else if constexpr (kLowReg) {
      mma_pair_w8a16_lowreg<kMT, kStrideU4>(
          acc, wc.lo.x, wc.hi.x, wc.lo.y, wc.hi.y, fast1, s_lo, s_hi, x_ptr_0);
      mma_pair_w8a16_lowreg<kMT, kStrideU4>(
          acc, wc.lo.z, wc.hi.z, wc.lo.w, wc.hi.w, fast1, s_lo, s_hi, x_ptr_1);
    } else {
      if (fast1) {
        const __nv_bfloat162 sb_lo = make_ue8m0_adj_bf16x2(s_lo);
        const __nv_bfloat162 sb_hi = make_ue8m0_adj_bf16x2(s_hi);
        mma_pair_w8a16_fast1<kMT, kStrideU4>(
            acc, wc.lo.x, wc.hi.x, wc.lo.y, wc.hi.y, sb_lo, sb_hi, x_ptr_0);
        mma_pair_w8a16_fast1<kMT, kStrideU4>(
            acc, wc.lo.z, wc.hi.z, wc.lo.w, wc.hi.w, sb_lo, sb_hi, x_ptr_1);
      } else {
        const float f_lo = ue8m0_to_float(s_lo);
        const float f_hi = ue8m0_to_float(s_hi);
        mma_pair_w8a16_fp32<kMT, kStrideU4>(
            acc, wc.lo.x, wc.hi.x, wc.lo.y, wc.hi.y, f_lo, f_hi, x_ptr_0);
        mma_pair_w8a16_fp32<kMT, kStrideU4>(
            acc, wc.lo.z, wc.hi.z, wc.lo.w, wc.hi.w, f_lo, f_hi, x_ptr_1);
      }
    }
  }
}

template <int kMT, int kStrideU4, bool kLowReg, bool kSafeScale, bool kSwizzleX>
__device__ __forceinline__ void compute_w_tile_32_tf(
    float (&acc)[kMT][4],
    const WTileRegs32& wc,
    const uint4* stage_u4,
    int k_32, int k_end, int k_warp, int g, int t0) {
  if constexpr (!kSafeScale) {
    if (k_32 >= k_end) return;
  }
  const int c8 = (k_warp << 2) + t0;
  const int c8_dst = kSwizzleX ? (c8 ^ ((g & 1) << 2)) : c8;
  const uint4* x_ptr = stage_u4 + g * kStrideU4 + c8_dst;

  const uint8_t s_lo = static_cast<uint8_t>(wc.s_lo_hi & 0xFFu);
  const uint8_t s_hi = static_cast<uint8_t>(wc.s_lo_hi >> 8);

  if constexpr (kSafeScale) {
    const __nv_bfloat162 sb_lo = make_ue8m0_adj_bf16x2(s_lo);
    const __nv_bfloat162 sb_hi = make_ue8m0_adj_bf16x2(s_hi);
    mma_pair_w8a16_fast1<kMT, kStrideU4>(
        acc, wc.lo.x, wc.hi.x, wc.lo.y, wc.hi.y, sb_lo, sb_hi, x_ptr);
  } else {
    const bool no_nan =
        ((u32_e4m3_nan_mask(wc.lo.x) | u32_e4m3_nan_mask(wc.lo.y) |
          u32_e4m3_nan_mask(wc.hi.x) | u32_e4m3_nan_mask(wc.hi.y)) == 0u);
    const bool fast1 = __all_sync(
        0xFFFFFFFFu,
        no_nan &&
        ((static_cast<unsigned>(s_lo) - 10u) <= 132u) &&
        ((static_cast<unsigned>(s_hi) - 10u) <= 132u));
    if constexpr (kLowReg) {
      mma_pair_w8a16_lowreg<kMT, kStrideU4>(
          acc, wc.lo.x, wc.hi.x, wc.lo.y, wc.hi.y, fast1, s_lo, s_hi, x_ptr);
    } else {
      if (fast1) {
        const __nv_bfloat162 sb_lo = make_ue8m0_adj_bf16x2(s_lo);
        const __nv_bfloat162 sb_hi = make_ue8m0_adj_bf16x2(s_hi);
        mma_pair_w8a16_fast1<kMT, kStrideU4>(
            acc, wc.lo.x, wc.hi.x, wc.lo.y, wc.hi.y, sb_lo, sb_hi, x_ptr);
      } else {
        const float f_lo = ue8m0_to_float(s_lo);
        const float f_hi = ue8m0_to_float(s_hi);
        mma_pair_w8a16_fp32<kMT, kStrideU4>(
            acc, wc.lo.x, wc.hi.x, wc.lo.y, wc.hi.y, f_lo, f_hi, x_ptr);
      }
    }
  }
}

// Wave B10: 256-bit v8.b32 transpose-free weight tile (128 K/warp = 32B/lane = 1 exact
// UE8M0 scale block per lane -> 128B full L2 cache line per quad, 2x fewer scale loads!).
struct WTileRegs128TF {
  u32x8 lo;
  u32x8 hi;
  uint16_t s_lo_hi;  // lo byte = s_lo, hi byte = s_hi for k_lane >> 5 (17 regs total!)
};

template <bool kAlignedK, bool kStreamW = true>
__device__ __forceinline__ WTileRegs128TF load_w_tile_128_tf(
    const uint8_t* __restrict__ w_row_lo,
    const uint8_t* __restrict__ w_row_hi,
    const uint8_t* __restrict__ ws_row_lo,
    const uint8_t* __restrict__ ws_row_hi,
    int kb_tile, int k_end, int k_warp, int t0) {
  WTileRegs128TF r;
  const int k_lane = kb_tile + (k_warp << 7) + (t0 << 5);
  if constexpr (kAlignedK) {
    r.lo = ld_w_v8<kStreamW>(w_row_lo + k_lane);
    r.hi = ld_w_v8<kStreamW>(w_row_hi + k_lane);
    const int s_idx = k_lane >> 5;
    const uint8_t s_lo = __ldg(ws_row_lo + s_idx);
    const uint8_t s_hi = __ldg(ws_row_hi + s_idx);
    r.s_lo_hi = static_cast<uint16_t>(s_lo) | (static_cast<uint16_t>(s_hi) << 8);
  } else {
    if (k_lane < k_end) {
      r.lo = ld_w_v8<kStreamW>(w_row_lo + k_lane);
      r.hi = ld_w_v8<kStreamW>(w_row_hi + k_lane);
      const int s_idx = k_lane >> 5;
      const uint8_t s_lo = __ldg(ws_row_lo + s_idx);
      const uint8_t s_hi = __ldg(ws_row_hi + s_idx);
      r.s_lo_hi = static_cast<uint16_t>(s_lo) | (static_cast<uint16_t>(s_hi) << 8);
    } else {
      r.lo = {0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u};
      r.hi = {0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u};
      r.s_lo_hi = static_cast<uint16_t>(127u | (127u << 8));
    }
  }
  return r;
}

template <bool kSafeScale>
__device__ __forceinline__ void compute_w_tile_128_tf_reg(
    float (&acc0)[4],
    const WTileRegs128TF& wc,
    const __nv_bfloat16* __restrict__ x_row,
    bool x_valid, int kb_tile, int k_end, int k_warp, int t0) {
  const int k_w = kb_tile + (k_warp << 7);
  if constexpr (!kSafeScale) {
    if (k_w >= k_end) return;
  }
  const int k_lane = k_w + (t0 << 5);
  const bool load_x = kSafeScale ? x_valid : (x_valid && (k_lane < k_end));

  const uint8_t s_lo = static_cast<uint8_t>(wc.s_lo_hi & 0xFFu);
  const uint8_t s_hi = static_cast<uint8_t>(wc.s_lo_hi >> 8);

  if constexpr (kSafeScale) {
    const __nv_bfloat162 sb_lo = make_ue8m0_adj_bf16x2(s_lo);
    const __nv_bfloat162 sb_hi = make_ue8m0_adj_bf16x2(s_hi);
    const u32x8 x_lo = load_x ? ld_w_v8<false>(x_row + kb_tile)
                              : u32x8{0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u};
    mma_one_w8a16_fast1_m1(acc0, wc.lo.r0, wc.hi.r0, sb_lo, sb_hi, x_lo.r0, x_lo.r1);
    mma_one_w8a16_fast1_m1(acc0, wc.lo.r1, wc.hi.r1, sb_lo, sb_hi, x_lo.r2, x_lo.r3);
    const u32x8 x_hi = load_x ? ld_w_v8<false>(x_row + kb_tile + 16)
                              : u32x8{0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u};
    mma_one_w8a16_fast1_m1(acc0, wc.lo.r2, wc.hi.r2, sb_lo, sb_hi, x_lo.r4, x_lo.r5);
    mma_one_w8a16_fast1_m1(acc0, wc.lo.r3, wc.hi.r3, sb_lo, sb_hi, x_lo.r6, x_lo.r7);
    mma_one_w8a16_fast1_m1(acc0, wc.lo.r4, wc.hi.r4, sb_lo, sb_hi, x_hi.r0, x_hi.r1);
    mma_one_w8a16_fast1_m1(acc0, wc.lo.r5, wc.hi.r5, sb_lo, sb_hi, x_hi.r2, x_hi.r3);
    mma_one_w8a16_fast1_m1(acc0, wc.lo.r6, wc.hi.r6, sb_lo, sb_hi, x_hi.r4, x_hi.r5);
    mma_one_w8a16_fast1_m1(acc0, wc.lo.r7, wc.hi.r7, sb_lo, sb_hi, x_hi.r6, x_hi.r7);
  } else {
    const uint32_t nan_m =
        u32_e4m3_nan_mask(wc.lo.r0) | u32_e4m3_nan_mask(wc.lo.r1) |
        u32_e4m3_nan_mask(wc.lo.r2) | u32_e4m3_nan_mask(wc.lo.r3) |
        u32_e4m3_nan_mask(wc.lo.r4) | u32_e4m3_nan_mask(wc.lo.r5) |
        u32_e4m3_nan_mask(wc.lo.r6) | u32_e4m3_nan_mask(wc.lo.r7) |
        u32_e4m3_nan_mask(wc.hi.r0) | u32_e4m3_nan_mask(wc.hi.r1) |
        u32_e4m3_nan_mask(wc.hi.r2) | u32_e4m3_nan_mask(wc.hi.r3) |
        u32_e4m3_nan_mask(wc.hi.r4) | u32_e4m3_nan_mask(wc.hi.r5) |
        u32_e4m3_nan_mask(wc.hi.r6) | u32_e4m3_nan_mask(wc.hi.r7);
    const bool fast1 = __all_sync(
        0xFFFFFFFFu,
        (nan_m == 0u) &&
        ((static_cast<unsigned>(s_lo) - 10u) <= 132u) &&
        ((static_cast<unsigned>(s_hi) - 10u) <= 132u));
    const u32x8 x_lo = load_x ? ld_w_v8<false>(x_row + kb_tile)
                              : u32x8{0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u};
    const u32x8 x_hi = load_x ? ld_w_v8<false>(x_row + kb_tile + 16)
                              : u32x8{0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u};
    if (fast1) {
      const __nv_bfloat162 sb_lo = make_ue8m0_adj_bf16x2(s_lo);
      const __nv_bfloat162 sb_hi = make_ue8m0_adj_bf16x2(s_hi);
      mma_one_w8a16_fast1_m1(acc0, wc.lo.r0, wc.hi.r0, sb_lo, sb_hi, x_lo.r0, x_lo.r1);
      mma_one_w8a16_fast1_m1(acc0, wc.lo.r1, wc.hi.r1, sb_lo, sb_hi, x_lo.r2, x_lo.r3);
      mma_one_w8a16_fast1_m1(acc0, wc.lo.r2, wc.hi.r2, sb_lo, sb_hi, x_lo.r4, x_lo.r5);
      mma_one_w8a16_fast1_m1(acc0, wc.lo.r3, wc.hi.r3, sb_lo, sb_hi, x_lo.r6, x_lo.r7);
      mma_one_w8a16_fast1_m1(acc0, wc.lo.r4, wc.hi.r4, sb_lo, sb_hi, x_hi.r0, x_hi.r1);
      mma_one_w8a16_fast1_m1(acc0, wc.lo.r5, wc.hi.r5, sb_lo, sb_hi, x_hi.r2, x_hi.r3);
      mma_one_w8a16_fast1_m1(acc0, wc.lo.r6, wc.hi.r6, sb_lo, sb_hi, x_hi.r4, x_hi.r5);
      mma_one_w8a16_fast1_m1(acc0, wc.lo.r7, wc.hi.r7, sb_lo, sb_hi, x_hi.r6, x_hi.r7);
    } else {
      const float f_lo = ue8m0_to_float(s_lo);
      const float f_hi = ue8m0_to_float(s_hi);
      mma_one_w8a16_fp32_m1(acc0, wc.lo.r0, wc.hi.r0, f_lo, f_hi, x_lo.r0, x_lo.r1);
      mma_one_w8a16_fp32_m1(acc0, wc.lo.r1, wc.hi.r1, f_lo, f_hi, x_lo.r2, x_lo.r3);
      mma_one_w8a16_fp32_m1(acc0, wc.lo.r2, wc.hi.r2, f_lo, f_hi, x_lo.r4, x_lo.r5);
      mma_one_w8a16_fp32_m1(acc0, wc.lo.r3, wc.hi.r3, f_lo, f_hi, x_lo.r6, x_lo.r7);
      mma_one_w8a16_fp32_m1(acc0, wc.lo.r4, wc.hi.r4, f_lo, f_hi, x_hi.r0, x_hi.r1);
      mma_one_w8a16_fp32_m1(acc0, wc.lo.r5, wc.hi.r5, f_lo, f_hi, x_hi.r2, x_hi.r3);
      mma_one_w8a16_fp32_m1(acc0, wc.lo.r6, wc.hi.r6, f_lo, f_hi, x_hi.r4, x_hi.r5);
      mma_one_w8a16_fp32_m1(acc0, wc.lo.r7, wc.hi.r7, f_lo, f_hi, x_hi.r6, x_hi.r7);
    }
  }
}

// Wave B11: Multi-m_tile (BM=16/32/64) 256-bit v8.b32 register-direct X helpers
// Dequantizes each weight word ONCE and reuses across all kMT tiles (zero SMEM X,
// zero cp.async, zero K-loop __syncthreads(), 256-bit v8.b32 L1-cached X loads!).
__device__ __forceinline__ void mma_one_w8a16_fast1_m2(
    float (&acc)[2][4],
    uint32_t w_lo, uint32_t w_hi,
    __nv_bfloat162 sb_lo, __nv_bfloat162 sb_hi,
    uint32_t b0_0, uint32_t b1_0,
    uint32_t b0_1, uint32_t b1_1) {
  const uint32_t a0 = e4m3x2_to_scaled_bf16x2_fast1(static_cast<uint16_t>(w_lo & 0xFFFFu), sb_lo);
  const uint32_t a1 = e4m3x2_to_scaled_bf16x2_fast1(static_cast<uint16_t>(w_hi & 0xFFFFu), sb_hi);
  const uint32_t a2 = e4m3x2_to_scaled_bf16x2_fast1(static_cast<uint16_t>(w_lo >> 16), sb_lo);
  const uint32_t a3 = e4m3x2_to_scaled_bf16x2_fast1(static_cast<uint16_t>(w_hi >> 16), sb_hi);
  mma_m16n8k16_bf16(acc[0][0], acc[0][1], acc[0][2], acc[0][3], a0, a1, a2, a3, b0_0, b1_0);
  mma_m16n8k16_bf16(acc[1][0], acc[1][1], acc[1][2], acc[1][3], a0, a1, a2, a3, b0_1, b1_1);
}

__device__ __forceinline__ void mma_one_w8a16_lowreg_m2(
    float (&acc)[2][4],
    uint32_t w_lo, uint32_t w_hi,
    bool fast1, uint8_t s_lo, uint8_t s_hi,
    uint32_t b0_0, uint32_t b1_0,
    uint32_t b0_1, uint32_t b1_1) {
  uint32_t a0, a1, a2, a3;
  if (fast1) {
    const __nv_bfloat162 sb_lo = make_ue8m0_adj_bf16x2(s_lo);
    const __nv_bfloat162 sb_hi = make_ue8m0_adj_bf16x2(s_hi);
    a0 = e4m3x2_to_scaled_bf16x2_fast1(static_cast<uint16_t>(w_lo & 0xFFFFu), sb_lo);
    a1 = e4m3x2_to_scaled_bf16x2_fast1(static_cast<uint16_t>(w_hi & 0xFFFFu), sb_hi);
    a2 = e4m3x2_to_scaled_bf16x2_fast1(static_cast<uint16_t>(w_lo >> 16), sb_lo);
    a3 = e4m3x2_to_scaled_bf16x2_fast1(static_cast<uint16_t>(w_hi >> 16), sb_hi);
  } else {
    const float f_lo = ue8m0_to_float(s_lo);
    const float f_hi = ue8m0_to_float(s_hi);
    a0 = e4m3x2_to_scaled_bf16x2_fp32(static_cast<uint16_t>(w_lo & 0xFFFFu), f_lo);
    a1 = e4m3x2_to_scaled_bf16x2_fp32(static_cast<uint16_t>(w_hi & 0xFFFFu), f_hi);
    a2 = e4m3x2_to_scaled_bf16x2_fp32(static_cast<uint16_t>(w_lo >> 16), f_lo);
    a3 = e4m3x2_to_scaled_bf16x2_fp32(static_cast<uint16_t>(w_hi >> 16), f_hi);
  }
  mma_m16n8k16_bf16(acc[0][0], acc[0][1], acc[0][2], acc[0][3], a0, a1, a2, a3, b0_0, b1_0);
  mma_m16n8k16_bf16(acc[1][0], acc[1][1], acc[1][2], acc[1][3], a0, a1, a2, a3, b0_1, b1_1);
}

__device__ __forceinline__ void dequant4_w8a16_fast1(
    uint32_t (&a)[4][4],
    uint32_t lo0, uint32_t lo1, uint32_t lo2, uint32_t lo3,
    uint32_t hi0, uint32_t hi1, uint32_t hi2, uint32_t hi3,
    __nv_bfloat162 sb_lo, __nv_bfloat162 sb_hi) {
  a[0][0] = e4m3x2_to_scaled_bf16x2_fast1(static_cast<uint16_t>(lo0 & 0xFFFFu), sb_lo);
  a[0][1] = e4m3x2_to_scaled_bf16x2_fast1(static_cast<uint16_t>(hi0 & 0xFFFFu), sb_hi);
  a[0][2] = e4m3x2_to_scaled_bf16x2_fast1(static_cast<uint16_t>(lo0 >> 16), sb_lo);
  a[0][3] = e4m3x2_to_scaled_bf16x2_fast1(static_cast<uint16_t>(hi0 >> 16), sb_hi);
  a[1][0] = e4m3x2_to_scaled_bf16x2_fast1(static_cast<uint16_t>(lo1 & 0xFFFFu), sb_lo);
  a[1][1] = e4m3x2_to_scaled_bf16x2_fast1(static_cast<uint16_t>(hi1 & 0xFFFFu), sb_hi);
  a[1][2] = e4m3x2_to_scaled_bf16x2_fast1(static_cast<uint16_t>(lo1 >> 16), sb_lo);
  a[1][3] = e4m3x2_to_scaled_bf16x2_fast1(static_cast<uint16_t>(hi1 >> 16), sb_hi);
  a[2][0] = e4m3x2_to_scaled_bf16x2_fast1(static_cast<uint16_t>(lo2 & 0xFFFFu), sb_lo);
  a[2][1] = e4m3x2_to_scaled_bf16x2_fast1(static_cast<uint16_t>(hi2 & 0xFFFFu), sb_hi);
  a[2][2] = e4m3x2_to_scaled_bf16x2_fast1(static_cast<uint16_t>(lo2 >> 16), sb_lo);
  a[2][3] = e4m3x2_to_scaled_bf16x2_fast1(static_cast<uint16_t>(hi2 >> 16), sb_hi);
  a[3][0] = e4m3x2_to_scaled_bf16x2_fast1(static_cast<uint16_t>(lo3 & 0xFFFFu), sb_lo);
  a[3][1] = e4m3x2_to_scaled_bf16x2_fast1(static_cast<uint16_t>(hi3 & 0xFFFFu), sb_hi);
  a[3][2] = e4m3x2_to_scaled_bf16x2_fast1(static_cast<uint16_t>(lo3 >> 16), sb_lo);
  a[3][3] = e4m3x2_to_scaled_bf16x2_fast1(static_cast<uint16_t>(hi3 >> 16), sb_hi);
}

__device__ __forceinline__ void dequant4_w8a16_fp32(
    uint32_t (&a)[4][4],
    uint32_t lo0, uint32_t lo1, uint32_t lo2, uint32_t lo3,
    uint32_t hi0, uint32_t hi1, uint32_t hi2, uint32_t hi3,
    float f_lo, float f_hi) {
  a[0][0] = e4m3x2_to_scaled_bf16x2_fp32(static_cast<uint16_t>(lo0 & 0xFFFFu), f_lo);
  a[0][1] = e4m3x2_to_scaled_bf16x2_fp32(static_cast<uint16_t>(hi0 & 0xFFFFu), f_hi);
  a[0][2] = e4m3x2_to_scaled_bf16x2_fp32(static_cast<uint16_t>(lo0 >> 16), f_lo);
  a[0][3] = e4m3x2_to_scaled_bf16x2_fp32(static_cast<uint16_t>(hi0 >> 16), f_hi);
  a[1][0] = e4m3x2_to_scaled_bf16x2_fp32(static_cast<uint16_t>(lo1 & 0xFFFFu), f_lo);
  a[1][1] = e4m3x2_to_scaled_bf16x2_fp32(static_cast<uint16_t>(hi1 & 0xFFFFu), f_hi);
  a[1][2] = e4m3x2_to_scaled_bf16x2_fp32(static_cast<uint16_t>(lo1 >> 16), f_lo);
  a[1][3] = e4m3x2_to_scaled_bf16x2_fp32(static_cast<uint16_t>(hi1 >> 16), f_hi);
  a[2][0] = e4m3x2_to_scaled_bf16x2_fp32(static_cast<uint16_t>(lo2 & 0xFFFFu), f_lo);
  a[2][1] = e4m3x2_to_scaled_bf16x2_fp32(static_cast<uint16_t>(hi2 & 0xFFFFu), f_hi);
  a[2][2] = e4m3x2_to_scaled_bf16x2_fp32(static_cast<uint16_t>(lo2 >> 16), f_lo);
  a[2][3] = e4m3x2_to_scaled_bf16x2_fp32(static_cast<uint16_t>(hi2 >> 16), f_hi);
  a[3][0] = e4m3x2_to_scaled_bf16x2_fp32(static_cast<uint16_t>(lo3 & 0xFFFFu), f_lo);
  a[3][1] = e4m3x2_to_scaled_bf16x2_fp32(static_cast<uint16_t>(hi3 & 0xFFFFu), f_hi);
  a[3][2] = e4m3x2_to_scaled_bf16x2_fp32(static_cast<uint16_t>(lo3 >> 16), f_lo);
  a[3][3] = e4m3x2_to_scaled_bf16x2_fp32(static_cast<uint16_t>(hi3 >> 16), f_hi);
}

template <int kMT, bool kSafeScale>
__device__ __forceinline__ void mma_4words_kmt_reg(
    float (&acc)[kMT][4],
    const uint32_t (&a)[4][4],
    const __nv_bfloat16* __restrict__ x,
    int M, int K, int m_base, int k_col, bool k_in_bounds, int g) {
  if constexpr (kMT == 4) {
    #pragma unroll
    for (int mt = 0; mt < kMT; mt += 2) {
      if (m_base + mt * 8 >= M) break;
      const int gm0 = m_base + mt * 8 + g;
      const int gm1 = gm0 + 8;
      const bool v0 = kSafeScale ? (gm0 < M) : ((gm0 < M) && k_in_bounds);
      const bool v1 = kSafeScale ? (gm1 < M) : ((gm1 < M) && k_in_bounds);
      const u32x8 xv0 = v0 ? ld_w_v8<false>(x + static_cast<int64_t>(gm0) * K + k_col)
                           : u32x8{0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u};
      const u32x8 xv1 = v1 ? ld_w_v8<false>(x + static_cast<int64_t>(gm1) * K + k_col)
                           : u32x8{0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u};
      mma_m16n8k16_bf16(acc[mt][0], acc[mt][1], acc[mt][2], acc[mt][3],
                        a[0][0], a[0][1], a[0][2], a[0][3], xv0.r0, xv0.r1);
      mma_m16n8k16_bf16(acc[mt + 1][0], acc[mt + 1][1], acc[mt + 1][2], acc[mt + 1][3],
                        a[0][0], a[0][1], a[0][2], a[0][3], xv1.r0, xv1.r1);
      mma_m16n8k16_bf16(acc[mt][0], acc[mt][1], acc[mt][2], acc[mt][3],
                        a[1][0], a[1][1], a[1][2], a[1][3], xv0.r2, xv0.r3);
      mma_m16n8k16_bf16(acc[mt + 1][0], acc[mt + 1][1], acc[mt + 1][2], acc[mt + 1][3],
                        a[1][0], a[1][1], a[1][2], a[1][3], xv1.r2, xv1.r3);
      mma_m16n8k16_bf16(acc[mt][0], acc[mt][1], acc[mt][2], acc[mt][3],
                        a[2][0], a[2][1], a[2][2], a[2][3], xv0.r4, xv0.r5);
      mma_m16n8k16_bf16(acc[mt + 1][0], acc[mt + 1][1], acc[mt + 1][2], acc[mt + 1][3],
                        a[2][0], a[2][1], a[2][2], a[2][3], xv1.r4, xv1.r5);
      mma_m16n8k16_bf16(acc[mt][0], acc[mt][1], acc[mt][2], acc[mt][3],
                        a[3][0], a[3][1], a[3][2], a[3][3], xv0.r6, xv0.r7);
      mma_m16n8k16_bf16(acc[mt + 1][0], acc[mt + 1][1], acc[mt + 1][2], acc[mt + 1][3],
                        a[3][0], a[3][1], a[3][2], a[3][3], xv1.r6, xv1.r7);
    }
  } else {
    // kMT == 8 (BM=64): stream 1 u32x8 (8 regs) per mt to keep register count <= 128 (0 spills!)
    #pragma unroll
    for (int mt = 0; mt < kMT; ++mt) {
      if (m_base + mt * 8 >= M) break;
      const int gm = m_base + mt * 8 + g;
      const bool v = kSafeScale ? (gm < M) : ((gm < M) && k_in_bounds);
      const u32x8 xv = v ? ld_w_v8<false>(x + static_cast<int64_t>(gm) * K + k_col)
                         : u32x8{0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u};
      mma_m16n8k16_bf16(acc[mt][0], acc[mt][1], acc[mt][2], acc[mt][3],
                        a[0][0], a[0][1], a[0][2], a[0][3], xv.r0, xv.r1);
      mma_m16n8k16_bf16(acc[mt][0], acc[mt][1], acc[mt][2], acc[mt][3],
                        a[1][0], a[1][1], a[1][2], a[1][3], xv.r2, xv.r3);
      mma_m16n8k16_bf16(acc[mt][0], acc[mt][1], acc[mt][2], acc[mt][3],
                        a[2][0], a[2][1], a[2][2], a[2][3], xv.r4, xv.r5);
      mma_m16n8k16_bf16(acc[mt][0], acc[mt][1], acc[mt][2], acc[mt][3],
                        a[3][0], a[3][1], a[3][2], a[3][3], xv.r6, xv.r7);
    }
  }
}

template <int kMT, bool kSafeScale>
__device__ __forceinline__ void compute_w_tile_128_tf_reg_kmt(
    float (&acc)[kMT][4],
    const WTileRegs128TF& wc,
    const __nv_bfloat16* __restrict__ x,
    int M, int K, int m_base, int kb_tile, int k_end, int k_warp, int g, int t0) {
  static_assert(kMT == 2 || kMT == 4 || kMT == 8, "compute_w_tile_128_tf_reg_kmt expects kMT in {2,4,8}");
  const int k_w = kb_tile + (k_warp << 7);
  if constexpr (!kSafeScale) {
    if (k_w >= k_end) return;
  }
  const int k_lane = k_w + (t0 << 5);
  const bool k_in_bounds = kSafeScale ? true : (k_lane < k_end);
  const uint8_t s_lo = static_cast<uint8_t>(wc.s_lo_hi & 0xFFu);
  const uint8_t s_hi = static_cast<uint8_t>(wc.s_lo_hi >> 8);

  if constexpr (kMT == 2) {
    const int gm0 = m_base + g;
    const int gm1 = gm0 + 8;
    const bool v0 = kSafeScale ? (gm0 < M) : ((gm0 < M) && k_in_bounds);
    const bool v1 = kSafeScale ? (gm1 < M) : ((gm1 < M) && k_in_bounds);
    const u32x8 x0_lo = v0 ? ld_w_v8<false>(x + static_cast<int64_t>(gm0) * K + k_lane)
                           : u32x8{0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u};
    const u32x8 x1_lo = v1 ? ld_w_v8<false>(x + static_cast<int64_t>(gm1) * K + k_lane)
                           : u32x8{0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u};
    if constexpr (kSafeScale) {
      const __nv_bfloat162 sb_lo = make_ue8m0_adj_bf16x2(s_lo);
      const __nv_bfloat162 sb_hi = make_ue8m0_adj_bf16x2(s_hi);
      mma_one_w8a16_fast1_m2(acc, wc.lo.r0, wc.hi.r0, sb_lo, sb_hi, x0_lo.r0, x0_lo.r1, x1_lo.r0, x1_lo.r1);
      mma_one_w8a16_fast1_m2(acc, wc.lo.r1, wc.hi.r1, sb_lo, sb_hi, x0_lo.r2, x0_lo.r3, x1_lo.r2, x1_lo.r3);
      mma_one_w8a16_fast1_m2(acc, wc.lo.r2, wc.hi.r2, sb_lo, sb_hi, x0_lo.r4, x0_lo.r5, x1_lo.r4, x1_lo.r5);
      mma_one_w8a16_fast1_m2(acc, wc.lo.r3, wc.hi.r3, sb_lo, sb_hi, x0_lo.r6, x0_lo.r7, x1_lo.r6, x1_lo.r7);
      const u32x8 x0_hi = v0 ? ld_w_v8<false>(x + static_cast<int64_t>(gm0) * K + k_lane + 16)
                             : u32x8{0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u};
      const u32x8 x1_hi = v1 ? ld_w_v8<false>(x + static_cast<int64_t>(gm1) * K + k_lane + 16)
                             : u32x8{0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u};
      mma_one_w8a16_fast1_m2(acc, wc.lo.r4, wc.hi.r4, sb_lo, sb_hi, x0_hi.r0, x0_hi.r1, x1_hi.r0, x1_hi.r1);
      mma_one_w8a16_fast1_m2(acc, wc.lo.r5, wc.hi.r5, sb_lo, sb_hi, x0_hi.r2, x0_hi.r3, x1_hi.r2, x1_hi.r3);
      mma_one_w8a16_fast1_m2(acc, wc.lo.r6, wc.hi.r6, sb_lo, sb_hi, x0_hi.r4, x0_hi.r5, x1_hi.r4, x1_hi.r5);
      mma_one_w8a16_fast1_m2(acc, wc.lo.r7, wc.hi.r7, sb_lo, sb_hi, x0_hi.r6, x0_hi.r7, x1_hi.r6, x1_hi.r7);
    } else {
      const uint32_t nan_m =
          u32_e4m3_nan_mask(wc.lo.r0) | u32_e4m3_nan_mask(wc.lo.r1) |
          u32_e4m3_nan_mask(wc.lo.r2) | u32_e4m3_nan_mask(wc.lo.r3) |
          u32_e4m3_nan_mask(wc.lo.r4) | u32_e4m3_nan_mask(wc.lo.r5) |
          u32_e4m3_nan_mask(wc.lo.r6) | u32_e4m3_nan_mask(wc.lo.r7) |
          u32_e4m3_nan_mask(wc.hi.r0) | u32_e4m3_nan_mask(wc.hi.r1) |
          u32_e4m3_nan_mask(wc.hi.r2) | u32_e4m3_nan_mask(wc.hi.r3) |
          u32_e4m3_nan_mask(wc.hi.r4) | u32_e4m3_nan_mask(wc.hi.r5) |
          u32_e4m3_nan_mask(wc.hi.r6) | u32_e4m3_nan_mask(wc.hi.r7);
      const bool fast1 = __all_sync(
          0xFFFFFFFFu,
          (nan_m == 0u) &&
          ((static_cast<unsigned>(s_lo) - 10u) <= 132u) &&
          ((static_cast<unsigned>(s_hi) - 10u) <= 132u));
      mma_one_w8a16_lowreg_m2(acc, wc.lo.r0, wc.hi.r0, fast1, s_lo, s_hi, x0_lo.r0, x0_lo.r1, x1_lo.r0, x1_lo.r1);
      mma_one_w8a16_lowreg_m2(acc, wc.lo.r1, wc.hi.r1, fast1, s_lo, s_hi, x0_lo.r2, x0_lo.r3, x1_lo.r2, x1_lo.r3);
      mma_one_w8a16_lowreg_m2(acc, wc.lo.r2, wc.hi.r2, fast1, s_lo, s_hi, x0_lo.r4, x0_lo.r5, x1_lo.r4, x1_lo.r5);
      mma_one_w8a16_lowreg_m2(acc, wc.lo.r3, wc.hi.r3, fast1, s_lo, s_hi, x0_lo.r6, x0_lo.r7, x1_lo.r6, x1_lo.r7);
      const u32x8 x0_hi = v0 ? ld_w_v8<false>(x + static_cast<int64_t>(gm0) * K + k_lane + 16)
                             : u32x8{0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u};
      const u32x8 x1_hi = v1 ? ld_w_v8<false>(x + static_cast<int64_t>(gm1) * K + k_lane + 16)
                             : u32x8{0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u};
      mma_one_w8a16_lowreg_m2(acc, wc.lo.r4, wc.hi.r4, fast1, s_lo, s_hi, x0_hi.r0, x0_hi.r1, x1_hi.r0, x1_hi.r1);
      mma_one_w8a16_lowreg_m2(acc, wc.lo.r5, wc.hi.r5, fast1, s_lo, s_hi, x0_hi.r2, x0_hi.r3, x1_hi.r2, x1_hi.r3);
      mma_one_w8a16_lowreg_m2(acc, wc.lo.r6, wc.hi.r6, fast1, s_lo, s_hi, x0_hi.r4, x0_hi.r5, x1_hi.r4, x1_hi.r5);
      mma_one_w8a16_lowreg_m2(acc, wc.lo.r7, wc.hi.r7, fast1, s_lo, s_hi, x0_hi.r6, x0_hi.r7, x1_hi.r6, x1_hi.r7);
    }
  } else {
    uint32_t a[4][4];
    if constexpr (kSafeScale) {
      const __nv_bfloat162 sb_lo = make_ue8m0_adj_bf16x2(s_lo);
      const __nv_bfloat162 sb_hi = make_ue8m0_adj_bf16x2(s_hi);
      dequant4_w8a16_fast1(a, wc.lo.r0, wc.lo.r1, wc.lo.r2, wc.lo.r3,
                           wc.hi.r0, wc.hi.r1, wc.hi.r2, wc.hi.r3, sb_lo, sb_hi);
      mma_4words_kmt_reg<kMT, true>(acc, a, x, M, K, m_base, k_lane, true, g);
      dequant4_w8a16_fast1(a, wc.lo.r4, wc.lo.r5, wc.lo.r6, wc.lo.r7,
                           wc.hi.r4, wc.hi.r5, wc.hi.r6, wc.hi.r7, sb_lo, sb_hi);
      mma_4words_kmt_reg<kMT, true>(acc, a, x, M, K, m_base, k_lane + 16, true, g);
    } else {
      const uint32_t nan_m =
          u32_e4m3_nan_mask(wc.lo.r0) | u32_e4m3_nan_mask(wc.lo.r1) |
          u32_e4m3_nan_mask(wc.lo.r2) | u32_e4m3_nan_mask(wc.lo.r3) |
          u32_e4m3_nan_mask(wc.lo.r4) | u32_e4m3_nan_mask(wc.lo.r5) |
          u32_e4m3_nan_mask(wc.lo.r6) | u32_e4m3_nan_mask(wc.lo.r7) |
          u32_e4m3_nan_mask(wc.hi.r0) | u32_e4m3_nan_mask(wc.hi.r1) |
          u32_e4m3_nan_mask(wc.hi.r2) | u32_e4m3_nan_mask(wc.hi.r3) |
          u32_e4m3_nan_mask(wc.hi.r4) | u32_e4m3_nan_mask(wc.hi.r5) |
          u32_e4m3_nan_mask(wc.hi.r6) | u32_e4m3_nan_mask(wc.hi.r7);
      const bool fast1 = __all_sync(
          0xFFFFFFFFu,
          (nan_m == 0u) &&
          ((static_cast<unsigned>(s_lo) - 10u) <= 132u) &&
          ((static_cast<unsigned>(s_hi) - 10u) <= 132u));
      if (fast1) {
        const __nv_bfloat162 sb_lo = make_ue8m0_adj_bf16x2(s_lo);
        const __nv_bfloat162 sb_hi = make_ue8m0_adj_bf16x2(s_hi);
        dequant4_w8a16_fast1(a, wc.lo.r0, wc.lo.r1, wc.lo.r2, wc.lo.r3,
                             wc.hi.r0, wc.hi.r1, wc.hi.r2, wc.hi.r3, sb_lo, sb_hi);
      } else {
        const float f_lo = ue8m0_to_float(s_lo);
        const float f_hi = ue8m0_to_float(s_hi);
        dequant4_w8a16_fp32(a, wc.lo.r0, wc.lo.r1, wc.lo.r2, wc.lo.r3,
                            wc.hi.r0, wc.hi.r1, wc.hi.r2, wc.hi.r3, f_lo, f_hi);
      }
      mma_4words_kmt_reg<kMT, false>(acc, a, x, M, K, m_base, k_lane, k_in_bounds, g);
      if (fast1) {
        const __nv_bfloat162 sb_lo = make_ue8m0_adj_bf16x2(s_lo);
        const __nv_bfloat162 sb_hi = make_ue8m0_adj_bf16x2(s_hi);
        dequant4_w8a16_fast1(a, wc.lo.r4, wc.lo.r5, wc.lo.r6, wc.lo.r7,
                             wc.hi.r4, wc.hi.r5, wc.hi.r6, wc.hi.r7, sb_lo, sb_hi);
      } else {
        const float f_lo = ue8m0_to_float(s_lo);
        const float f_hi = ue8m0_to_float(s_hi);
        dequant4_w8a16_fp32(a, wc.lo.r4, wc.lo.r5, wc.lo.r6, wc.lo.r7,
                            wc.hi.r4, wc.hi.r5, wc.hi.r6, wc.hi.r7, f_lo, f_hi);
      }
      mma_4words_kmt_reg<kMT, false>(acc, a, x, M, K, m_base, k_lane + 16, k_in_bounds, g);
    }
  }
}

// Wave B11: SMEM X (XOR-swizzled kSwizzleMode=4, BK=256, kStrideU4=32) + v8.b32 weights
template <int kMT, int kStrideU4, bool kLowReg, bool kSafeScale>
__device__ __forceinline__ void compute_w_tile_128_tf_smem(
    float (&acc)[kMT][4],
    const WTileRegs128TF& wc,
    const uint4* stage_u4,
    int k_w, int k_end, int k_warp, int g, int t0) {
  if constexpr (!kSafeScale) {
    if (k_w >= k_end) return;
  }
  const int c8_base = (k_warp << 4) + (t0 << 2);
  const int sw_mask = ((c8_base >> 3) & 1) ^ ((g & 1) << 1);
  const uint4* row_base = stage_u4 + g * kStrideU4;
  const uint4* xp0 = row_base + ((c8_base + 0) ^ sw_mask);
  const uint4* xp1 = row_base + ((c8_base + 1) ^ sw_mask);
  const uint4* xp2 = row_base + ((c8_base + 2) ^ sw_mask);
  const uint4* xp3 = row_base + ((c8_base + 3) ^ sw_mask);

  const uint8_t s_lo = static_cast<uint8_t>(wc.s_lo_hi & 0xFFu);
  const uint8_t s_hi = static_cast<uint8_t>(wc.s_lo_hi >> 8);

  if constexpr (kSafeScale) {
    const __nv_bfloat162 sb_lo = make_ue8m0_adj_bf16x2(s_lo);
    const __nv_bfloat162 sb_hi = make_ue8m0_adj_bf16x2(s_hi);
    mma_pair_w8a16_fast1<kMT, kStrideU4>(acc, wc.lo.r0, wc.hi.r0, wc.lo.r1, wc.hi.r1, sb_lo, sb_hi, xp0);
    mma_pair_w8a16_fast1<kMT, kStrideU4>(acc, wc.lo.r2, wc.hi.r2, wc.lo.r3, wc.hi.r3, sb_lo, sb_hi, xp1);
    mma_pair_w8a16_fast1<kMT, kStrideU4>(acc, wc.lo.r4, wc.hi.r4, wc.lo.r5, wc.hi.r5, sb_lo, sb_hi, xp2);
    mma_pair_w8a16_fast1<kMT, kStrideU4>(acc, wc.lo.r6, wc.hi.r6, wc.lo.r7, wc.hi.r7, sb_lo, sb_hi, xp3);
  } else {
    const uint32_t nan_m =
        u32_e4m3_nan_mask(wc.lo.r0) | u32_e4m3_nan_mask(wc.lo.r1) |
        u32_e4m3_nan_mask(wc.lo.r2) | u32_e4m3_nan_mask(wc.lo.r3) |
        u32_e4m3_nan_mask(wc.lo.r4) | u32_e4m3_nan_mask(wc.lo.r5) |
        u32_e4m3_nan_mask(wc.lo.r6) | u32_e4m3_nan_mask(wc.lo.r7) |
        u32_e4m3_nan_mask(wc.hi.r0) | u32_e4m3_nan_mask(wc.hi.r1) |
        u32_e4m3_nan_mask(wc.hi.r2) | u32_e4m3_nan_mask(wc.hi.r3) |
        u32_e4m3_nan_mask(wc.hi.r4) | u32_e4m3_nan_mask(wc.hi.r5) |
        u32_e4m3_nan_mask(wc.hi.r6) | u32_e4m3_nan_mask(wc.hi.r7);
    const bool fast1 = __all_sync(
        0xFFFFFFFFu,
        (nan_m == 0u) &&
        ((static_cast<unsigned>(s_lo) - 10u) <= 132u) &&
        ((static_cast<unsigned>(s_hi) - 10u) <= 132u));
    if constexpr (kLowReg) {
      mma_pair_w8a16_lowreg<kMT, kStrideU4>(acc, wc.lo.r0, wc.hi.r0, wc.lo.r1, wc.hi.r1, fast1, s_lo, s_hi, xp0);
      mma_pair_w8a16_lowreg<kMT, kStrideU4>(acc, wc.lo.r2, wc.hi.r2, wc.lo.r3, wc.hi.r3, fast1, s_lo, s_hi, xp1);
      mma_pair_w8a16_lowreg<kMT, kStrideU4>(acc, wc.lo.r4, wc.hi.r4, wc.lo.r5, wc.hi.r5, fast1, s_lo, s_hi, xp2);
      mma_pair_w8a16_lowreg<kMT, kStrideU4>(acc, wc.lo.r6, wc.hi.r6, wc.lo.r7, wc.hi.r7, fast1, s_lo, s_hi, xp3);
    } else {
      if (fast1) {
        const __nv_bfloat162 sb_lo = make_ue8m0_adj_bf16x2(s_lo);
        const __nv_bfloat162 sb_hi = make_ue8m0_adj_bf16x2(s_hi);
        mma_pair_w8a16_fast1<kMT, kStrideU4>(acc, wc.lo.r0, wc.hi.r0, wc.lo.r1, wc.hi.r1, sb_lo, sb_hi, xp0);
        mma_pair_w8a16_fast1<kMT, kStrideU4>(acc, wc.lo.r2, wc.hi.r2, wc.lo.r3, wc.hi.r3, sb_lo, sb_hi, xp1);
        mma_pair_w8a16_fast1<kMT, kStrideU4>(acc, wc.lo.r4, wc.hi.r4, wc.lo.r5, wc.hi.r5, sb_lo, sb_hi, xp2);
        mma_pair_w8a16_fast1<kMT, kStrideU4>(acc, wc.lo.r6, wc.hi.r6, wc.lo.r7, wc.hi.r7, sb_lo, sb_hi, xp3);
      } else {
        const float f_lo = ue8m0_to_float(s_lo);
        const float f_hi = ue8m0_to_float(s_hi);
        mma_pair_w8a16_fp32<kMT, kStrideU4>(acc, wc.lo.r0, wc.hi.r0, wc.lo.r1, wc.hi.r1, f_lo, f_hi, xp0);
        mma_pair_w8a16_fp32<kMT, kStrideU4>(acc, wc.lo.r2, wc.hi.r2, wc.lo.r3, wc.hi.r3, f_lo, f_hi, xp1);
        mma_pair_w8a16_fp32<kMT, kStrideU4>(acc, wc.lo.r4, wc.hi.r4, wc.lo.r5, wc.hi.r5, f_lo, f_hi, xp2);
        mma_pair_w8a16_fp32<kMT, kStrideU4>(acc, wc.lo.r6, wc.hi.r6, wc.lo.r7, wc.hi.r7, f_lo, f_hi, xp3);
      }
    }
  }
}

// Wave B9 Astra #1: Register-direct M <= 4 activation loads & MMA (zero SMEM X,
// zero cp.async, zero K-loop __syncthreads()). Matches SMEM LDS.128 bit-for-bit.
__device__ __forceinline__ void load_x_pair_reg(
    const __nv_bfloat16* __restrict__ x_row, bool x_valid, int kb_tile,
    uint4& xv0, uint4& xv1) {
  if (x_valid) {
    const uint4* xp = reinterpret_cast<const uint4*>(x_row + kb_tile);
    xv0 = __ldg(xp);
    xv1 = __ldg(xp + 1);
  } else {
    xv0 = make_uint4(0u, 0u, 0u, 0u);
    xv1 = make_uint4(0u, 0u, 0u, 0u);
  }
}

__device__ __forceinline__ void compute_w_tile_64_tf_reg(
    float (&acc0)[4],
    const WTileRegs64TF& wc,
    uint4 xv0, uint4 xv1) {
  const uint8_t s_lo = static_cast<uint8_t>(wc.s_lo_hi & 0xFFu);
  const uint8_t s_hi = static_cast<uint8_t>(wc.s_lo_hi >> 8);
  const __nv_bfloat162 sb_lo = make_ue8m0_adj_bf16x2(s_lo);
  const __nv_bfloat162 sb_hi = make_ue8m0_adj_bf16x2(s_hi);
  mma_one_w8a16_fast1_m1(acc0, wc.lo.x, wc.hi.x, sb_lo, sb_hi, xv0.x, xv0.y);
  mma_one_w8a16_fast1_m1(acc0, wc.lo.y, wc.hi.y, sb_lo, sb_hi, xv0.z, xv0.w);
  mma_one_w8a16_fast1_m1(acc0, wc.lo.z, wc.hi.z, sb_lo, sb_hi, xv1.x, xv1.y);
  mma_one_w8a16_fast1_m1(acc0, wc.lo.w, wc.hi.w, sb_lo, sb_hi, xv1.z, xv1.w);
}

template <int BM, int BN, int kNWarps, int kKWarps, int BK, bool kSplitK, bool kSafeScale,
          bool kTransposeFree = true, bool kStreamW = false, bool kM4RegDirect = false>
__global__ void __launch_bounds__(
    kNWarps * kKWarps * 32,
    (kNWarps * kKWarps >= 6) ? 2 : ((BM == 64) ? 3 : 4))
mxfp8_w8a16_tc_sm120_kernel(
    const __nv_bfloat16* __restrict__ x,      // [M, K]
    const uint8_t* __restrict__ w,            // [N, K] E4M3FN
    const uint8_t* __restrict__ ws,           // [N, K / 32] UE8M0
    const __nv_bfloat16* __restrict__ bias,   // [N] or nullptr
    __nv_bfloat16* __restrict__ out,          // [M, N]
    float* __restrict__ partials,
    int32_t* __restrict__ counters,
    int M, int N, int K, int split_k) {
  static_assert(kNWarps * kKWarps == 4 ||
                    (kTransposeFree && (kKWarps * 128 == BK) &&
                     (kNWarps * kKWarps == 6 || kNWarps * kKWarps == 8)),
                "4 warps (128 thr) or v8.b32 6/8 warps (192/256 thr)");
  static_assert(BN == kNWarps * 16, "16 output rows per N-warp");
  constexpr int kKPerWarp = BK / kKWarps;
  static_assert(BK == kKWarps * kKPerWarp, "BK must be divisible by kKWarps");
  static_assert(kKPerWarp == 64 || (BM >= 32 && kKPerWarp == 32) || (kTransposeFree && kKPerWarp == 128),
                "128 K/warp (v8.b32), 64 K/warp (uint4), or 32 K/warp (BM=32/64 BN=16 BK=128)");
  static_assert(BK == 128 || BK == 256 ||
                    (kKPerWarp == 128 && (BK == 384 || BK == 512 || BK == 768 || BK == 1024)),
                "BK=128, 256, or 384/512/768/1024 (v8.b32)");
  static_assert(!(!kM4RegDirect && BM == 64 && BK >= 512),
                "BM=64 SMEM-X uses BK=128 (2-stage) or BK=256 (1-stage v8)");
  static_assert(!kM4RegDirect ||
                    (kTransposeFree &&
                     ((BM == 8 && kKPerWarp == 64 && kSafeScale) || kKPerWarp == 128)),
                "kM4RegDirect requires transpose-free (BM=8 kKPerWarp=64 safe or kKPerWarp=128)");
  static_assert(!(kKPerWarp == 128 && !kM4RegDirect) ||
                    (kTransposeFree && ((BK == 256 && (BM == 16 || BM == 32 || BM == 64)) ||
                                        (BK == 512 && (BM == 16 || BM == 32)))),
                "kKPerWarp=128 SMEM-X requires BK=256 (BM=16/32/64) or BK=512 (BM=16/32)");
  static_assert(!kStreamW || kTransposeFree,
                "kStreamW is only instantiated for transpose-free kernels");

  constexpr int kMT = BM / 8;
  constexpr int kThreads = kNWarps * kKWarps * 32;
  constexpr bool kV8SmemX = (kKPerWarp == 128 && !kM4RegDirect);
  constexpr bool kSwizzleX = (BM >= 32) || kV8SmemX;
  constexpr bool kLowReg = (BM >= 32);
  constexpr int kSwizzleMode = kV8SmemX
      ? 4
      : (!kSwizzleX ? 0 : (!kTransposeFree ? 1 : ((kKPerWarp == 64) ? 2 : 3)));
  // Bank-conflict-free SMEM layout for X[BM, BK] BF16:
  //   BM=8/16 v4:    padded stride (17 or 33 uint4s -> 0-way bank conflicts)
  //   BM=32/64 v4:   XOR swizzle stride 16 uint4s (16 KiB / 32 KiB SMEM)
  //   BM=16/32/64 v8: XOR swizzle mode 4 stride kBkU4 (16/32 KiB SMEM; 1-stage when 1-stage==32 KiB)
  //   Reg-direct:    0 SMEM X (kXBufU4 = 1 dummy slot)
  constexpr int kBkU4 = kM4RegDirect ? 16 : (BK / 8);
  constexpr int kStrideU4 = kSwizzleX ? kBkU4 : (kBkU4 + 1);
  constexpr int kStrideU32 = kStrideU4 * 4;
  constexpr int kStages = (kV8SmemX && (BM * BK * 2 >= 32768)) ? 1 : 2;

  constexpr int kBnPad = BN + 1;
  constexpr size_t kXBufU4 = kM4RegDirect
      ? 1u
      : (static_cast<size_t>(kStages) * BM * kStrideU4);
  constexpr size_t kEpiFloats = static_cast<size_t>(kKWarps) * BM * kBnPad;

  union SmemStorage {
    uint4 sx_u4[kXBufU4];
    float epi[kEpiFloats];
  };
  __shared__ SmemStorage smem;

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int g = lane >> 2;
  const int t0 = lane & 3;
  const int n_warp = warp / kKWarps;
  const int k_warp = warp % kKWarps;

  const int m_tile = blockIdx.x;
  const int n_tile = blockIdx.y;
  const int k_split = kSplitK ? static_cast<int>(blockIdx.z) : 0;
  const int n_base = n_tile * BN;
  const int m_base = m_tile * BM;
  const int n_warp_base = n_base + n_warp * 16;

  // Compute exact 32-element aligned K-range for this split
  const int k_blks = K >> 5;
  int k_start, k_end;
  if constexpr (!kSplitK) {
    k_start = 0;
    k_end = K;
  } else {
    const int blk_start =
        static_cast<int>((static_cast<int64_t>(k_blks) * k_split) / split_k);
    const int blk_end =
        static_cast<int>((static_cast<int64_t>(k_blks) * (k_split + 1)) / split_k);
    k_start = blk_start << 5;
    k_end = blk_end << 5;
  }

  const int row_lo = n_warp_base + g;
  const int row_hi = row_lo + 8;
  const uint8_t* w_row_lo = w + static_cast<int64_t>(row_lo) * K;
  const uint8_t* w_row_hi = w + static_cast<int64_t>(row_hi) * K;
  const uint8_t* ws_row_lo = ws + static_cast<int64_t>(row_lo) * k_blks;
  const uint8_t* ws_row_hi = ws + static_cast<int64_t>(row_hi) * k_blks;

  float acc[kMT][4];
  #pragma unroll
  for (int mt = 0; mt < kMT; ++mt) {
    acc[mt][0] = 0.0f;
    acc[mt][1] = 0.0f;
    acc[mt][2] = 0.0f;
    acc[mt][3] = 0.0f;
  }

  const int num_tiles = kSafeScale
      ? ((k_end - k_start) / BK)
      : ((k_end - k_start + BK - 1) / BK);
  if (num_tiles > 0) {
    if constexpr (kKPerWarp == 128 && kM4RegDirect) {
      // Wave B10/B11: Blackwell 256-bit v8.b32 streaming weight loads + register-direct X
      // (zero SMEM X, zero cp.async, zero K-loop __syncthreads(), 128B full cache line
      // per quad, 2x fewer UE8M0 scale loads, supports BM in {8,16,32,64} & kSafeScale=F/T!).
      if constexpr (kMT == 1) {
        const int gm = m_base + g;
        const bool x_valid = (gm < M);
        const __nv_bfloat16* __restrict__ x_row = x_valid
            ? (x + static_cast<int64_t>(gm) * K + ((k_warp << 7) + (t0 << 5)))
            : nullptr;

        WTileRegs128TF w_cur = load_w_tile_128_tf<kSafeScale, kStreamW>(
            w_row_lo, w_row_hi, ws_row_lo, ws_row_hi, k_start, k_end, k_warp, t0);

        for (int t = 0; t < num_tiles; ++t) {
          const int kb = k_start + t * BK;
          const bool has_next = (t + 1 < num_tiles);
          const int kb_next = kb + BK;

          WTileRegs128TF w_next;
          if (has_next) {
            w_next = load_w_tile_128_tf<kSafeScale, kStreamW>(
                w_row_lo, w_row_hi, ws_row_lo, ws_row_hi, kb_next, k_end, k_warp, t0);
          }

          compute_w_tile_128_tf_reg<kSafeScale>(
              acc[0], w_cur, x_row, x_valid, kb, k_end, k_warp, t0);

          if (has_next) {
            w_cur = w_next;
          }
        }
      } else {
        WTileRegs128TF w_cur = load_w_tile_128_tf<kSafeScale, kStreamW>(
            w_row_lo, w_row_hi, ws_row_lo, ws_row_hi, k_start, k_end, k_warp, t0);

        for (int t = 0; t < num_tiles; ++t) {
          const int kb = k_start + t * BK;
          const bool has_next = (t + 1 < num_tiles);
          const int kb_next = kb + BK;

          WTileRegs128TF w_next;
          if (has_next) {
            w_next = load_w_tile_128_tf<kSafeScale, kStreamW>(
                w_row_lo, w_row_hi, ws_row_lo, ws_row_hi, kb_next, k_end, k_warp, t0);
          }

          compute_w_tile_128_tf_reg_kmt<kMT, kSafeScale>(
              acc, w_cur, x, M, K, m_base, kb, k_end, k_warp, g, t0);

          if (has_next) {
            w_cur = w_next;
          }
        }
      }
    } else if constexpr (kKPerWarp == 128 && !kM4RegDirect) {
      // Wave B11: Blackwell 256-bit v8.b32 streaming weight loads + XOR-swizzled
      // cp.async SMEM X (kSwizzleMode=4, 0-bank-conflict LDS.128, 1- or 2-stage <=32 KiB).
      if constexpr (kStages == 1) {
        issue_x_tile_cp_async<BM, kBkU4, kStrideU4, kSafeScale, kSwizzleMode, kThreads>(
            smem.sx_u4, x, M, K, m_base, k_start, k_end, tid);
        WTileRegs128TF w_cur = load_w_tile_128_tf<kSafeScale, kStreamW>(
            w_row_lo, w_row_hi, ws_row_lo, ws_row_hi, k_start, k_end, k_warp, t0);
        cp_async_wait_all();
        __syncthreads();

        for (int t = 0; t < num_tiles; ++t) {
          const int kb = k_start + t * BK;
          const bool has_next = (t + 1 < num_tiles);
          const int kb_next = kb + BK;

          WTileRegs128TF w_next;
          if (has_next) {
            w_next = load_w_tile_128_tf<kSafeScale, kStreamW>(
                w_row_lo, w_row_hi, ws_row_lo, ws_row_hi, kb_next, k_end, k_warp, t0);
          }

          compute_w_tile_128_tf_smem<kMT, kStrideU4, kLowReg, kSafeScale>(
              acc, w_cur, smem.sx_u4, kb + (k_warp << 7), k_end, k_warp, g, t0);

          if (has_next) {
            __syncthreads();
            issue_x_tile_cp_async<BM, kBkU4, kStrideU4, kSafeScale, kSwizzleMode, kThreads>(
                smem.sx_u4, x, M, K, m_base, kb_next, k_end, tid);
            cp_async_wait_all();
            __syncthreads();
            w_cur = w_next;
          }
        }
      } else {
        issue_x_tile_cp_async<BM, kBkU4, kStrideU4, kSafeScale, kSwizzleMode, kThreads>(
            smem.sx_u4, x, M, K, m_base, k_start, k_end, tid);
        WTileRegs128TF w_cur = load_w_tile_128_tf<kSafeScale, kStreamW>(
            w_row_lo, w_row_hi, ws_row_lo, ws_row_hi, k_start, k_end, k_warp, t0);
        cp_async_wait_all();
        __syncthreads();

        int cur_stage = 0;
        for (int t = 0; t < num_tiles; ++t) {
          const int kb = k_start + t * BK;
          const bool has_next = (t + 1 < num_tiles);
          const int kb_next = kb + BK;

          WTileRegs128TF w_next;
          if (has_next) {
            issue_x_tile_cp_async<BM, kBkU4, kStrideU4, kSafeScale, kSwizzleMode, kThreads>(
                smem.sx_u4 + (cur_stage ^ 1) * (BM * kStrideU4),
                x, M, K, m_base, kb_next, k_end, tid);
            w_next = load_w_tile_128_tf<kSafeScale, kStreamW>(
                w_row_lo, w_row_hi, ws_row_lo, ws_row_hi, kb_next, k_end, k_warp, t0);
          }

          const uint4* stage_u4 = smem.sx_u4 + cur_stage * (BM * kStrideU4);
          compute_w_tile_128_tf_smem<kMT, kStrideU4, kLowReg, kSafeScale>(
              acc, w_cur, stage_u4, kb + (k_warp << 7), k_end, k_warp, g, t0);

          if (has_next) {
            cp_async_wait_all();
            __syncthreads();
            w_cur = w_next;
            cur_stage ^= 1;
          }
        }
      }
    } else if constexpr (kM4RegDirect) {
      // Astra #1 Wave B9: register-direct M <= 4 path (zero SMEM X, zero cp.async,
      // zero K-loop __syncthreads()!). Host guarantees m_tiles == 1 (m_base == 0),
      // M <= 4, K % (split_k * BK) == 0, and 16B-aligned x.
      const bool x_valid = (g < M);
      const __nv_bfloat16* __restrict__ x_row = x_valid
          ? (x + static_cast<int64_t>(g) * K + (k_warp * 64 + (t0 << 4)))
          : nullptr;

      WTileRegs64TF w_cur = load_w_tile_64_tf<true, kStreamW>(
          w_row_lo, w_row_hi, ws_row_lo, ws_row_hi, k_start, k_end, k_warp, t0);
      uint4 x_cur0, x_cur1;
      load_x_pair_reg(x_row, x_valid, k_start, x_cur0, x_cur1);

      for (int t = 0; t < num_tiles; ++t) {
        const int kb = k_start + t * BK;
        const bool has_next = (t + 1 < num_tiles);
        const int kb_next = kb + BK;

        WTileRegs64TF w_next;
        uint4 x_next0, x_next1;
        if (has_next) {
          w_next = load_w_tile_64_tf<true, kStreamW>(
              w_row_lo, w_row_hi, ws_row_lo, ws_row_hi, kb_next, k_end, k_warp, t0);
          load_x_pair_reg(x_row, x_valid, kb_next, x_next0, x_next1);
        }

        compute_w_tile_64_tf_reg(acc[0], w_cur, x_cur0, x_cur1);

        if (has_next) {
          w_cur = w_next;
          x_cur0 = x_next0;
          x_cur1 = x_next1;
        }
      }
    } else if constexpr (kKPerWarp == 64) {
      if constexpr (kTransposeFree) {
        // Astra #1: 128-bit uint4 double-buffered transpose-free weight pipeline
        // (0 SHFL, 0 PRMT, 2x fewer scale loads, 0-bank-conflict LDS.128 X loads!)
        issue_x_tile_cp_async<BM, kBkU4, kStrideU4, kSafeScale, kSwizzleMode>(
            smem.sx_u4, x, M, K, m_base, k_start, k_end, tid);
        WTileRegs64TF w_cur = load_w_tile_64_tf<kSafeScale, kStreamW>(
            w_row_lo, w_row_hi, ws_row_lo, ws_row_hi, k_start, k_end, k_warp, t0);
        cp_async_wait_all();
        __syncthreads();

        int cur_stage = 0;
        for (int t = 0; t < num_tiles; ++t) {
          const int kb = k_start + t * BK;
          const bool has_next = (t + 1 < num_tiles);
          const int kb_next = kb + BK;

          WTileRegs64TF w_next;
          if (has_next) {
            issue_x_tile_cp_async<BM, kBkU4, kStrideU4, kSafeScale, kSwizzleMode>(
                smem.sx_u4 + (cur_stage ^ 1) * (BM * kStrideU4),
                x, M, K, m_base, kb_next, k_end, tid);
            w_next = load_w_tile_64_tf<kSafeScale, kStreamW>(
                w_row_lo, w_row_hi, ws_row_lo, ws_row_hi, kb_next, k_end, k_warp, t0);
          }

          const uint4* stage_u4 = smem.sx_u4 + cur_stage * (BM * kStrideU4);
          compute_w_tile_64_tf<kMT, kStrideU4, kLowReg, kSafeScale, kSwizzleX>(
              acc, w_cur, stage_u4, kb + k_warp * 64, k_end, k_warp, g, t0);

          if (has_next) {
            cp_async_wait_all();
            __syncthreads();
            w_cur = w_next;
            cur_stage ^= 1;
          }
        }
      } else {
        // Wave B7 reference: 128-bit uint4 double-buffered weight pipeline with
        // quad_transpose_4x4 + byte_perm + LDS.32.
        issue_x_tile_cp_async<BM, kBkU4, kStrideU4, kSafeScale, kSwizzleMode>(
            smem.sx_u4, x, M, K, m_base, k_start, k_end, tid);
        WTileRegs64 w_cur = load_w_tile_64<kSafeScale>(
            w_row_lo, w_row_hi, ws_row_lo, ws_row_hi, k_start, k_end, k_warp, t0);
        cp_async_wait_all();
        __syncthreads();

        int cur_stage = 0;
        for (int t = 0; t < num_tiles; ++t) {
          const int kb = k_start + t * BK;
          const bool has_next = (t + 1 < num_tiles);
          const int kb_next = kb + BK;

          WTileRegs64 w_next;
          if (has_next) {
            issue_x_tile_cp_async<BM, kBkU4, kStrideU4, kSafeScale, kSwizzleMode>(
                smem.sx_u4 + (cur_stage ^ 1) * (BM * kStrideU4),
                x, M, K, m_base, kb_next, k_end, tid);
            w_next = load_w_tile_64<kSafeScale>(
                w_row_lo, w_row_hi, ws_row_lo, ws_row_hi, kb_next, k_end, k_warp, t0);
          }

          const uint32_t* stage_u32 = reinterpret_cast<const uint32_t*>(
              smem.sx_u4 + cur_stage * (BM * kStrideU4));
          compute_w_tile_64<kMT, kStrideU32, kLowReg, kSafeScale, kSwizzleX>(
              acc, w_cur, stage_u32, kb + k_warp * 64, k_end, k_warp, g, t0);

          if (has_next) {
            cp_async_wait_all();
            __syncthreads();
            w_cur = w_next;
            cur_stage ^= 1;
          }
        }
      }
    } else {
      // BM=32/64, BN=16, kKWarps=4, BK=128 (32 K/warp): double-buffered WTileRegs32 +
      // XOR-swizzled 2-stage cp.async X (16 KiB / 32 KiB SMEM, 0 spills, 1x W loads!)
      issue_x_tile_cp_async<BM, kBkU4, kStrideU4, kSafeScale, kSwizzleMode>(
          smem.sx_u4, x, M, K, m_base, k_start, k_end, tid);
      WTileRegs32 w_cur = load_w_tile_32<kSafeScale, kStreamW>(
          w_row_lo, w_row_hi, ws_row_lo, ws_row_hi,
          k_start + k_warp * 32, k_end, t0);
      cp_async_wait_all();
      __syncthreads();

      int cur_stage = 0;
      for (int t = 0; t < num_tiles; ++t) {
        const int kb = k_start + t * BK;
        const int k_w = kb + k_warp * 32;
        const bool has_next = (t + 1 < num_tiles);
        const int kb_next = kb + BK;

        WTileRegs32 w_next;
        if (has_next) {
          issue_x_tile_cp_async<BM, kBkU4, kStrideU4, kSafeScale, kSwizzleMode>(
              smem.sx_u4 + (cur_stage ^ 1) * (BM * kStrideU4),
              x, M, K, m_base, kb_next, k_end, tid);
          w_next = load_w_tile_32<kSafeScale, kStreamW>(
              w_row_lo, w_row_hi, ws_row_lo, ws_row_hi,
              kb_next + k_warp * 32, k_end, t0);
        }

        if constexpr (kTransposeFree) {
          const uint4* stage_u4 = smem.sx_u4 + cur_stage * (BM * kStrideU4);
          compute_w_tile_32_tf<kMT, kStrideU4, kLowReg, kSafeScale, kSwizzleX>(
              acc, w_cur, stage_u4, k_w, k_end, k_warp, g, t0);
        } else {
          const uint32_t* stage_u32 = reinterpret_cast<const uint32_t*>(
              smem.sx_u4 + cur_stage * (BM * kStrideU4));
          compute_w_tile_32<kMT, kStrideU32, kLowReg, kSafeScale, kSwizzleX>(
              acc, w_cur, stage_u32, k_w, k_end, (k_warp * 32) >> 1, g, t0);
        }

        if (has_next) {
          cp_async_wait_all();
          __syncthreads();
          w_cur = w_next;
          cur_stage ^= 1;
        }
      }
    }
  }

  if constexpr (!kM4RegDirect) {
    __syncthreads();
  }

  const int tile_id = kSplitK ? (m_tile * static_cast<int>(gridDim.y) + n_tile) : 0;
  epilogue_reduce_and_store<BM, BN, kNWarps, kKWarps, kSplitK>(
      acc, smem.epi, bias, out, partials, counters,
      M, N, m_base, n_base, n_warp, k_warp, lane,
      tile_id, k_split, split_k);
}

// ============================================================================
// KERNEL 2: Native SM120 Block-Scaled MXFP8 W8A8 Tensor Core (m16n8k32) v3
//   Fuses per-32-element OCP/FlashInfer UE8M0 quantization of X[BM, BK] directly
//   into 2-stage SMEM using native BF16x2 max reduction + double-buffered 128-bit
//   uint4 weight prefetch (w_next overlaps BOTH current MMAs AND next X quant!).
//   Supports BM=8, 16, 32, and BM=64 (BN=32 BK=128, 18.5 KiB SMEM, 1x W loads!).
// ============================================================================
struct W8A8TileRegs64 {
  uint4 raw_lo;
  uint4 raw_hi;
  uint16_t sfa01;  // lo byte = sfa0, hi byte = sfa1 (9 regs total!)
};

__device__ __forceinline__ W8A8TileRegs64 load_w8a8_tile_64(
    const uint8_t* __restrict__ w_row_lo,
    const uint8_t* __restrict__ w_row_hi,
    const uint8_t* __restrict__ ws_row_sfa,
    int kb_tile, int k_end, int k_warp, int t0) {
  W8A8TileRegs64 r;
  const int k_w = kb_tile + k_warp * 64;
  if (k_w < k_end) {
    const bool has_64 = (k_w + 64 <= k_end);
    const bool load_valid = has_64 || (t0 < 2);
    r.raw_lo = load_valid
        ? __ldg(reinterpret_cast<const uint4*>(w_row_lo + k_w + (t0 << 4)))
        : make_uint4(0u, 0u, 0u, 0u);
    r.raw_hi = load_valid
        ? __ldg(reinterpret_cast<const uint4*>(w_row_hi + k_w + (t0 << 4)))
        : make_uint4(0u, 0u, 0u, 0u);
    const int s_idx0 = k_w >> 5;
    const uint8_t raw_sfa0 = __ldg(ws_row_sfa + s_idx0);
    const uint8_t sfa0 = (raw_sfa0 == 0xFFu) ? 0u : raw_sfa0;
    const bool ff0 = (raw_sfa0 == 0xFFu);
    const bool ff0_p = __shfl_xor_sync(0xFFFFFFFFu, ff0, 1);
    if (t0 < 2) {
      if ((t0 & 1) ? ff0_p : ff0) r.raw_lo = make_uint4(0u, 0u, 0u, 0u);
      if ((t0 & 1) ? ff0 : ff0_p) r.raw_hi = make_uint4(0u, 0u, 0u, 0u);
    }
    uint8_t sfa1 = 127u;
    if (has_64) {
      const uint8_t raw_sfa1 = __ldg(ws_row_sfa + s_idx0 + 1);
      sfa1 = (raw_sfa1 == 0xFFu) ? 0u : raw_sfa1;
      const bool ff1 = (raw_sfa1 == 0xFFu);
      const bool ff1_p = __shfl_xor_sync(0xFFFFFFFFu, ff1, 1);
      if (t0 >= 2) {
        if ((t0 & 1) ? ff1_p : ff1) r.raw_lo = make_uint4(0u, 0u, 0u, 0u);
        if ((t0 & 1) ? ff1 : ff1_p) r.raw_hi = make_uint4(0u, 0u, 0u, 0u);
      }
    }
    r.sfa01 = static_cast<uint16_t>(sfa0) | (static_cast<uint16_t>(sfa1) << 8);
  } else {
    r.raw_lo = make_uint4(0u, 0u, 0u, 0u);
    r.raw_hi = make_uint4(0u, 0u, 0u, 0u);
    r.sfa01 = static_cast<uint16_t>(127u | (127u << 8));
  }
  return r;
}

template <int kBkBlks32, int kStrideU32>
__device__ __forceinline__ void quantize_x_blk32_to_smem(
    uint32_t* __restrict__ data_u32,
    uint8_t* __restrict__ scale_u8,
    const __nv_bfloat16* __restrict__ x,
    int M, int K, int m_base, int kb, int k_end,
    int blk, int q_lane) {
  static_assert(kBkBlks32 == 4 || kBkBlks32 == 8, "BK=128 (4 blks) or BK=256 (8 blks)");
  constexpr int kBkBlksShift = (kBkBlks32 == 8) ? 3 : 2;
  constexpr int kBkBlksMask = kBkBlks32 - 1;

  const int ml = blk >> kBkBlksShift;
  const int kb32 = blk & kBkBlksMask;
  const int gm = m_base + ml;
  const int gk32 = kb + (kb32 << 5);
  uint32_t* dst_u32 = data_u32 + ml * kStrideU32 + (kb32 << 3) + (q_lane << 1);

  uint4 raw = make_uint4(0u, 0u, 0u, 0u);
  float amax = 0.0f;
  if (gm < M && gk32 < k_end) {
    raw = __ldg(reinterpret_cast<const uint4*>(
        x + static_cast<int64_t>(gm) * K + gk32 + (q_lane << 3)));
    // Exact bit-identical BF16x2 abs-max (clears sign bits + native max.bf16x2):
    // 2.7x fewer ALU ops and 4 fewer regs than scalar FP32 unpack!
    const __nv_bfloat162 a0 = u32_as_bf16x2(raw.x & 0x7FFF7FFFu);
    const __nv_bfloat162 a1 = u32_as_bf16x2(raw.y & 0x7FFF7FFFu);
    const __nv_bfloat162 a2 = u32_as_bf16x2(raw.z & 0x7FFF7FFFu);
    const __nv_bfloat162 a3 = u32_as_bf16x2(raw.w & 0x7FFF7FFFu);
    const __nv_bfloat162 m = __hmax2(__hmax2(a0, a1), __hmax2(a2, a3));
    const float2 mf = __bfloat1622float2(m);
    amax = fmaxf(mf.x, mf.y);
  }
  // Unconditional 4-thread quad reduction across all 32 warp lanes (zero deadlock!)
  amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1));
  amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2));

  uint8_t s_u8;
  float inv_scale;
  if (amax == 0.0f) {
    s_u8 = 127u;  // 2^0 = 1.0 (all 32 elements are 0.0)
    inv_scale = 0.0f;
  } else {
    // Exact OCP/FlashInfer upward power-of-two UE8M0 scale:
    //   scale = 2^ceil(log2(amax / 448.0)) = 2^(exp - 127)
    const float raw_s = amax * (1.0f / 448.0f);
    uint32_t exp = (__float_as_uint(raw_s) + 0x007FFFFFu) >> 23;
    if (exp < 1u) exp = 1u;
    if (exp > 253u) exp = 253u;
    s_u8 = static_cast<uint8_t>(exp);
    inv_scale = __uint_as_float((254u - exp) << 23);
  }

  const float2 f0 = __bfloat1622float2(u32_as_bf16x2(raw.x));
  const float2 f1 = __bfloat1622float2(u32_as_bf16x2(raw.y));
  const float2 f2 = __bfloat1622float2(u32_as_bf16x2(raw.z));
  const float2 f3 = __bfloat1622float2(u32_as_bf16x2(raw.w));

  const __nv_fp8x2_storage_t q0 = __nv_cvt_float2_to_fp8x2(
      make_float2(f0.x * inv_scale, f0.y * inv_scale), __NV_SATFINITE, __NV_E4M3);
  const __nv_fp8x2_storage_t q1 = __nv_cvt_float2_to_fp8x2(
      make_float2(f1.x * inv_scale, f1.y * inv_scale), __NV_SATFINITE, __NV_E4M3);
  const __nv_fp8x2_storage_t q2 = __nv_cvt_float2_to_fp8x2(
      make_float2(f2.x * inv_scale, f2.y * inv_scale), __NV_SATFINITE, __NV_E4M3);
  const __nv_fp8x2_storage_t q3 = __nv_cvt_float2_to_fp8x2(
      make_float2(f3.x * inv_scale, f3.y * inv_scale), __NV_SATFINITE, __NV_E4M3);

  uint2 packed;
  packed.x = static_cast<uint32_t>(q0) | (static_cast<uint32_t>(q1) << 16);
  packed.y = static_cast<uint32_t>(q2) | (static_cast<uint32_t>(q3) << 16);
  *reinterpret_cast<uint2*>(dst_u32) = packed;
  if (q_lane == 0) {
    scale_u8[ml * kBkBlks32 + kb32] = s_u8;
  }
}

template <int BM, int kBkBlks32, int kStrideU32>
__device__ __forceinline__ void quantize_x_tile_to_smem(
    uint32_t* __restrict__ data_u32,
    uint8_t* __restrict__ scale_u8,
    const __nv_bfloat16* __restrict__ x,
    int M, int K, int m_base, int kb, int k_end,
    int quad_id, int q_lane) {
  constexpr int kTotalBlks32 = BM * kBkBlks32;
  static_assert(kTotalBlks32 % 32 == 0, "Uniform loop count required across all 32 warp lanes");
  constexpr int kBlksPerQuad = kTotalBlks32 / 32;
  if constexpr (kBlksPerQuad == 1) {
    quantize_x_blk32_to_smem<kBkBlks32, kStrideU32>(
        data_u32, scale_u8, x, M, K, m_base, kb, k_end, quad_id, q_lane);
  } else {
    #pragma unroll 1
    for (int it = 0; it < kBlksPerQuad; ++it) {
      quantize_x_blk32_to_smem<kBkBlks32, kStrideU32>(
          data_u32, scale_u8, x, M, K, m_base, kb, k_end, quad_id + it * 32, q_lane);
    }
  }
}

template <int kMT, int kBkBlks32, int kStrideU32>
__device__ __forceinline__ void compute_w8a8_tile_64(
    float (&acc)[kMT][4],
    const W8A8TileRegs64& wc,
    const uint32_t* __restrict__ data_u32,
    const uint8_t* __restrict__ scale_u8,
    int k_w, int k_end, int k_warp, int g, int t0) {
  if (k_w >= k_end) return;
  const bool has_64 = (k_w + 64 <= k_end);

  uint32_t r_lo[4], r_hi[4];
  quad_transpose_4x4(wc.raw_lo, t0, r_lo[0], r_lo[1], r_lo[2], r_lo[3]);
  quad_transpose_4x4(wc.raw_hi, t0, r_hi[0], r_hi[1], r_hi[2], r_hi[3]);

  const uint8_t sfa0 = static_cast<uint8_t>(wc.sfa01 & 0xFFu);
  const int k_smem_blk0 = k_warp * 2;
  const int k_smem_u32_0 = (k_warp * 16) + t0;

  // First K=32 MMA (k = [k_w, k_w + 32))
  #pragma unroll
  for (int mt = 0; mt < kMT; ++mt) {
    const int ml = mt * 8 + g;
    const uint32_t* x_row = data_u32 + ml * kStrideU32 + k_smem_u32_0;
    const uint32_t b0 = x_row[0];
    const uint32_t b1 = x_row[4];
    const uint8_t sfb0 = scale_u8[ml * kBkBlks32 + k_smem_blk0];
    mma_m16n8k32_mxfp8_sm120(
        acc[mt][0], acc[mt][1], acc[mt][2], acc[mt][3],
        r_lo[0], r_hi[0], r_lo[1], r_hi[1],
        b0, b1, sfa0, sfb0);
  }

  // Second K=32 MMA (k = [k_w + 32, k_w + 64))
  if (has_64) {
    const uint8_t sfa1 = static_cast<uint8_t>(wc.sfa01 >> 8);
    const int k_smem_blk1 = k_smem_blk0 + 1;
    const int k_smem_u32_1 = k_smem_u32_0 + 8;

    #pragma unroll
    for (int mt = 0; mt < kMT; ++mt) {
      const int ml = mt * 8 + g;
      const uint32_t* x_row = data_u32 + ml * kStrideU32 + k_smem_u32_1;
      const uint32_t b0 = x_row[0];
      const uint32_t b1 = x_row[4];
      const uint8_t sfb1 = scale_u8[ml * kBkBlks32 + k_smem_blk1];
      mma_m16n8k32_mxfp8_sm120(
          acc[mt][0], acc[mt][1], acc[mt][2], acc[mt][3],
          r_lo[2], r_hi[2], r_lo[3], r_hi[3],
          b0, b1, sfa1, sfb1);
    }
  }
}

template <int BM, int BN, int kNWarps, int kKWarps, int BK, bool kSplitK>
__global__ void __launch_bounds__(128, (BM == 64) ? 4 : 5) mxfp8_w8a8_tc_sm120_kernel(
    const __nv_bfloat16* __restrict__ x,      // [M, K]
    const uint8_t* __restrict__ w,            // [N, K] E4M3FN
    const uint8_t* __restrict__ ws,           // [N, K / 32] UE8M0
    const __nv_bfloat16* __restrict__ bias,   // [N] or nullptr
    __nv_bfloat16* __restrict__ out,          // [M, N]
    float* __restrict__ partials,
    int32_t* __restrict__ counters,
    int M, int N, int K, int split_k) {
  static_assert(kNWarps * kKWarps == 4, "Fixed 4 warps (128 threads) per CTA");
  static_assert(BN == kNWarps * 16, "16 output rows per N-warp");
  static_assert(BK == kKWarps * 64, "64 K-elements per K-warp per SMEM tile");

  constexpr int kMT = BM / 8;
  // Bank-conflict-free stride for quantized X[BM, BK] E4M3 (1 byte/elem):
  //   BK/4 uint32s + 4 uint32s pad -> stride_u32 % 32 == 4, 8-byte aligned for uint2 stores!
  //   bank(g, t0) = (g * 4 + k_u32 + t0) % 32 -> 0-way bank conflicts!
  constexpr int kBkU32 = BK / 4;
  constexpr int kStrideU32 = kBkU32 + 4;
  constexpr int kBkBlks32 = BK / 32;
  constexpr int kStages = 2;

  constexpr int kBnPad = BN + 1;
  constexpr size_t kEpiFloats = static_cast<size_t>(kKWarps) * BM * kBnPad;

  struct alignas(16) XStageBuf {
    uint32_t data_u32[BM * kStrideU32];
    uint8_t scale_u8[BM * kBkBlks32];
  };
  union SmemStorage {
    XStageBuf x_buf[kStages];
    float epi[kEpiFloats];
  };
  __shared__ SmemStorage smem;

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int g = lane >> 2;
  const int t0 = lane & 3;
  const int n_warp = warp / kKWarps;
  const int k_warp = warp % kKWarps;

  const int m_tile = blockIdx.x;
  const int n_tile = blockIdx.y;
  const int k_split = kSplitK ? static_cast<int>(blockIdx.z) : 0;
  const int n_base = n_tile * BN;
  const int m_base = m_tile * BM;
  const int n_warp_base = n_base + n_warp * 16;

  const int k_blks = K >> 5;
  int k_start, k_end;
  if constexpr (!kSplitK) {
    k_start = 0;
    k_end = K;
  } else {
    const int blk_start =
        static_cast<int>((static_cast<int64_t>(k_blks) * k_split) / split_k);
    const int blk_end =
        static_cast<int>((static_cast<int64_t>(k_blks) * (k_split + 1)) / split_k);
    k_start = blk_start << 5;
    k_end = blk_end << 5;
  }

  const int row_lo = n_warp_base + g;
  const int row_hi = row_lo + 8;
  const uint8_t* w_row_lo = w + static_cast<int64_t>(row_lo) * K;
  const uint8_t* w_row_hi = w + static_cast<int64_t>(row_hi) * K;
  // SFALayout for SM120_16x8x32_TN_VS: lane holds scale for row (g + (lane & 1) * 8)
  const int row_sfa = n_warp_base + g + ((lane & 1) << 3);
  const uint8_t* ws_row_sfa = ws + static_cast<int64_t>(row_sfa) * k_blks;

  float acc[kMT][4];
  #pragma unroll
  for (int mt = 0; mt < kMT; ++mt) {
    acc[mt][0] = 0.0f;
    acc[mt][1] = 0.0f;
    acc[mt][2] = 0.0f;
    acc[mt][3] = 0.0f;
  }

  const int quad_id = tid >> 2;
  const int q_lane = tid & 3;
  const int num_tiles = (k_end - k_start + BK - 1) / BK;

  if (num_tiles > 0) {
    // Issue tile-0 weights BEFORE quantizing tile-0 X so HBM fetch hides behind X quant!
    W8A8TileRegs64 w_cur = load_w8a8_tile_64(
        w_row_lo, w_row_hi, ws_row_sfa, k_start, k_end, k_warp, t0);
    quantize_x_tile_to_smem<BM, kBkBlks32, kStrideU32>(
        smem.x_buf[0].data_u32, smem.x_buf[0].scale_u8,
        x, M, K, m_base, k_start, k_end, quad_id, q_lane);
    __syncthreads();

    int cur_stage = 0;
    for (int t = 0; t < num_tiles; ++t) {
      const int kb = k_start + t * BK;
      const bool has_next = (t + 1 < num_tiles);
      const int kb_next = kb + BK;

      // Prefetch next tile's weights FIRST so HBM latency hides behind BOTH current MMAs
      // AND next tile's fused BF16->MXFP8 X quantization!
      W8A8TileRegs64 w_next;
      if (has_next) {
        w_next = load_w8a8_tile_64(
            w_row_lo, w_row_hi, ws_row_sfa, kb_next, k_end, k_warp, t0);
      }

      compute_w8a8_tile_64<kMT, kBkBlks32, kStrideU32>(
          acc, w_cur, smem.x_buf[cur_stage].data_u32, smem.x_buf[cur_stage].scale_u8,
          kb + k_warp * 64, k_end, k_warp, g, t0);

      if (has_next) {
        const int next_stage = cur_stage ^ 1;
        quantize_x_tile_to_smem<BM, kBkBlks32, kStrideU32>(
            smem.x_buf[next_stage].data_u32, smem.x_buf[next_stage].scale_u8,
            x, M, K, m_base, kb_next, k_end, quad_id, q_lane);
        __syncthreads();
        w_cur = w_next;
        cur_stage = next_stage;
      }
    }
  }

  __syncthreads();

  const int tile_id = kSplitK ? (m_tile * static_cast<int>(gridDim.y) + n_tile) : 0;
  epilogue_reduce_and_store<BM, BN, kNWarps, kKWarps, kSplitK>(
      acc, smem.epi, bias, out, partials, counters,
      M, N, m_base, n_base, n_warp, k_warp, lane,
      tile_id, k_split, split_k);
}

// ============================================================================
// Common validation & dispatch helpers
// ============================================================================
static inline bool ranges_overlap(
    const void* ptr_a, size_t bytes_a, const void* ptr_b, size_t bytes_b) {
  if (bytes_a == 0u || bytes_b == 0u) return false;
  const uintptr_t a0 = reinterpret_cast<uintptr_t>(ptr_a);
  const uintptr_t b0 = reinterpret_cast<uintptr_t>(ptr_b);
  if (a0 < b0) {
    return (b0 - a0) < bytes_a;
  }
  return (a0 - b0) < bytes_b;
}

static inline void check_mxfp8_args(
    const char* name,
    const torch::Tensor& x_bf16,
    const torch::Tensor& w_e4m3_u8,
    const torch::Tensor& w_scale_linear_u8,
    const torch::Tensor& out_bf16,
    const c10::optional<torch::Tensor>& bias) {
  TORCH_CHECK(x_bf16.is_cuda() && w_e4m3_u8.is_cuda() &&
                  w_scale_linear_u8.is_cuda() && out_bf16.is_cuda(),
              name, ": all tensors must be on CUDA");
  const int dev = x_bf16.get_device();
  TORCH_CHECK(w_e4m3_u8.get_device() == dev &&
                  w_scale_linear_u8.get_device() == dev &&
                  out_bf16.get_device() == dev,
              name, ": all tensors must be on the same CUDA device");
  TORCH_CHECK(x_bf16.dim() == 2 && w_e4m3_u8.dim() == 2 &&
                  w_scale_linear_u8.dim() == 2 && out_bf16.dim() == 2,
              name, ": expects 2D tensors x[M,K], w[N,K], ws[N,K/32], out[M,N]");
  TORCH_CHECK(x_bf16.scalar_type() == torch::kBFloat16 &&
                  out_bf16.scalar_type() == torch::kBFloat16,
              name, ": x and out must be bfloat16");
  TORCH_CHECK(w_e4m3_u8.element_size() == 1 && w_scale_linear_u8.element_size() == 1,
              name, ": w and w_scale must be 1-byte tensors (uint8 / fp8)");
  TORCH_CHECK(x_bf16.is_contiguous() && w_e4m3_u8.is_contiguous() &&
                  w_scale_linear_u8.is_contiguous() && out_bf16.is_contiguous(),
              name, ": all tensors must be contiguous");
  const int64_t M = x_bf16.size(0);
  const int64_t K = x_bf16.size(1);
  const int64_t N = w_e4m3_u8.size(0);
  constexpr int64_t kMaxDim = static_cast<int64_t>(std::numeric_limits<int>::max()) - 512;
  TORCH_CHECK(M >= 0 && M <= kMaxDim, name, ": M out of supported range, got ", M);
  TORCH_CHECK(N >= 0 && N <= kMaxDim, name, ": N out of supported range, got ", N);
  TORCH_CHECK(w_e4m3_u8.size(1) == K, name, ": K mismatch between x and w");
  TORCH_CHECK(K > 0 && K <= kMaxDim && K % 32 == 0,
              name, ": requires 0 < K <= ", kMaxDim, " and K % 32 == 0, got ", K);
  TORCH_CHECK(N % 16 == 0, name, ": requires N % 16 == 0, got ", N);
  TORCH_CHECK(w_scale_linear_u8.size(0) == N && w_scale_linear_u8.size(1) == K / 32,
              name, ": w_scale shape mismatch, expected [", N, ", ", K / 32, "]");
  TORCH_CHECK(out_bf16.size(0) == M && out_bf16.size(1) == N,
              name, ": out shape mismatch, expected [", M, ", ", N, "]");
  if (M > 0 && N > 0) {
    TORCH_CHECK(
        (reinterpret_cast<uintptr_t>(x_bf16.data_ptr()) & 15u) == 0u,
        name, ": x_bf16 data_ptr must be 16-byte aligned for uint4/cp.async loads");
    TORCH_CHECK(
        (reinterpret_cast<uintptr_t>(w_e4m3_u8.data_ptr()) & 15u) == 0u,
        name, ": w_e4m3_u8 data_ptr must be 16-byte aligned for uint4 loads");
  }
  if (bias.has_value()) {
    TORCH_CHECK(bias->is_cuda() && bias->get_device() == dev &&
                    bias->is_contiguous() &&
                    bias->scalar_type() == torch::kBFloat16 &&
                    bias->numel() == N,
                name, ": bias must be contiguous CUDA bfloat16 of size N on the same device");
  }
  // Reject full or partial overlap between out_bf16 and any input tensor (__restrict__).
  const size_t out_bytes =
      static_cast<size_t>(out_bf16.numel()) * static_cast<size_t>(out_bf16.element_size());
  if (out_bytes > 0u) {
    const void* out_ptr_v = out_bf16.data_ptr();
    TORCH_CHECK(
        !ranges_overlap(
            out_ptr_v, out_bytes, x_bf16.data_ptr(),
            static_cast<size_t>(x_bf16.numel()) * static_cast<size_t>(x_bf16.element_size())),
        name, ": out_bf16 must not alias or overlap x_bf16");
    TORCH_CHECK(
        !ranges_overlap(
            out_ptr_v, out_bytes, w_e4m3_u8.data_ptr(),
            static_cast<size_t>(w_e4m3_u8.numel()) * static_cast<size_t>(w_e4m3_u8.element_size())),
        name, ": out_bf16 must not alias or overlap w_e4m3_u8");
    TORCH_CHECK(
        !ranges_overlap(
            out_ptr_v, out_bytes, w_scale_linear_u8.data_ptr(),
            static_cast<size_t>(w_scale_linear_u8.numel()) *
                static_cast<size_t>(w_scale_linear_u8.element_size())),
        name, ": out_bf16 must not alias or overlap w_scale_linear_u8");
    if (bias.has_value()) {
      TORCH_CHECK(
          !ranges_overlap(
              out_ptr_v, out_bytes, bias->data_ptr(),
              static_cast<size_t>(bias->numel()) * static_cast<size_t>(bias->element_size())),
          name, ": out_bf16 must not alias or overlap bias");
    }
  }
}

template <int BM, int BN, int kNWarps, int kKWarps, int BK,
          bool kSplitK, bool kStreamW, bool kRegDirectX>
static inline void launch_w8a16_v8_direct(
    const __nv_bfloat16* x_ptr,
    const uint8_t* w_ptr,
    const uint8_t* ws_ptr,
    const __nv_bfloat16* b_ptr,
    __nv_bfloat16* out_ptr,
    int M, int N, int K,
    int dev, cudaStream_t stream,
    bool safe_scales,
    int split_k_req = 1) {
  const int64_t n_tiles_64 = static_cast<int64_t>(N) / BN;
  const int64_t m_tiles_64 = (static_cast<int64_t>(M) + BM - 1) / BM;
  TORCH_CHECK(
      m_tiles_64 > 0 && m_tiles_64 <= 65535 &&
      n_tiles_64 > 0 && n_tiles_64 <= 65535,
      "mxfp8_v8: grid tile dims out of range");
  int split_k = 1;
  float* partials_ptr = nullptr;
  int32_t* counters_ptr = nullptr;
  if constexpr (kSplitK) {
    split_k = split_k_req;
    if (split_k < 2 || K < split_k * 32) split_k = 1;
    if (split_k > 1) {
      const uint64_t base_tiles_u64 =
          static_cast<uint64_t>(m_tiles_64) * static_cast<uint64_t>(n_tiles_64);
      const uint64_t tile_floats = static_cast<uint64_t>(BM) * static_cast<uint64_t>(BN);
      if (base_tiles_u64 > SplitKWorkspace::kMaxCounters ||
          base_tiles_u64 * static_cast<uint64_t>(split_k) * tile_floats >
              SplitKWorkspace::kMaxPartialFloats) {
        split_k = 1;
      }
    }
    if (split_k > 1) {
      SplitKWorkspace* ws = get_splitk_workspace(dev, stream, /*allow_alloc=*/true);
      if (ws != nullptr) {
        partials_ptr = ws->partials;
        counters_ptr = ws->counters;
      } else {
        split_k = 1;
      }
    }
  }
  const dim3 grid(
      static_cast<unsigned int>(m_tiles_64),
      static_cast<unsigned int>(n_tiles_64),
      static_cast<unsigned int>(split_k));
  constexpr int kThreads = kNWarps * kKWarps * 32;
  const bool fast_safe = safe_scales && ((K % (split_k * BK)) == 0);
  if (split_k == 1) {
    if (fast_safe) {
      mxfp8_w8a16_tc_sm120_kernel<BM, BN, kNWarps, kKWarps, BK, false, true, true, kStreamW, kRegDirectX>
          <<<grid, kThreads, 0, stream>>>(
              x_ptr, w_ptr, ws_ptr, b_ptr, out_ptr, nullptr, nullptr, M, N, K, 1);
    } else {
      mxfp8_w8a16_tc_sm120_kernel<BM, BN, kNWarps, kKWarps, BK, false, false, true, kStreamW, kRegDirectX>
          <<<grid, kThreads, 0, stream>>>(
              x_ptr, w_ptr, ws_ptr, b_ptr, out_ptr, nullptr, nullptr, M, N, K, 1);
    }
  } else if constexpr (kSplitK) {
    if (fast_safe) {
      mxfp8_w8a16_tc_sm120_kernel<BM, BN, kNWarps, kKWarps, BK, true, true, true, kStreamW, kRegDirectX>
          <<<grid, kThreads, 0, stream>>>(
              x_ptr, w_ptr, ws_ptr, b_ptr, out_ptr, partials_ptr, counters_ptr, M, N, K, split_k);
    } else {
      mxfp8_w8a16_tc_sm120_kernel<BM, BN, kNWarps, kKWarps, BK, true, false, true, kStreamW, kRegDirectX>
          <<<grid, kThreads, 0, stream>>>(
              x_ptr, w_ptr, ws_ptr, b_ptr, out_ptr, partials_ptr, counters_ptr, M, N, K, split_k);
    }
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

template <int BN, int kNWarps, int kKWarps, int BK, bool kSplitK>
static inline void launch_w8a16_bm8_v8(
    dim3 grid, cudaStream_t stream,
    const __nv_bfloat16* x_ptr,
    const uint8_t* w_ptr,
    const uint8_t* ws_ptr,
    const __nv_bfloat16* b_ptr,
    __nv_bfloat16* out_ptr,
    float* partials_ptr,
    int32_t* counters_ptr,
    int M, int N, int K, int split_k,
    bool fast_safe) {
  constexpr int kThreads = kNWarps * kKWarps * 32;
  float* p_arg = kSplitK ? partials_ptr : nullptr;
  int32_t* c_arg = kSplitK ? counters_ptr : nullptr;
  const int sk_arg = kSplitK ? split_k : 1;
  if (fast_safe) {
    mxfp8_w8a16_tc_sm120_kernel<8, BN, kNWarps, kKWarps, BK, kSplitK, true, true, true, true>
        <<<grid, kThreads, 0, stream>>>(
            x_ptr, w_ptr, ws_ptr, b_ptr, out_ptr, p_arg, c_arg, M, N, K, sk_arg);
  } else {
    mxfp8_w8a16_tc_sm120_kernel<8, BN, kNWarps, kKWarps, BK, kSplitK, false, true, true, true>
        <<<grid, kThreads, 0, stream>>>(
            x_ptr, w_ptr, ws_ptr, b_ptr, out_ptr, p_arg, c_arg, M, N, K, sk_arg);
  }
}

template <int BN, int kNWarps, int kKWarps, int BK, bool kSplitK>
static inline void launch_w8a16_bm8_tf(
    dim3 grid, cudaStream_t stream,
    const __nv_bfloat16* x_ptr,
    const uint8_t* w_ptr,
    const uint8_t* ws_ptr,
    const __nv_bfloat16* b_ptr,
    __nv_bfloat16* out_ptr,
    float* partials_ptr,
    int32_t* counters_ptr,
    int M, int N, int K, int split_k,
    bool fast_safe, bool reg_direct, bool stream_w) {
  if constexpr (BK / kKWarps == 128) {
    launch_w8a16_bm8_v8<BN, kNWarps, kKWarps, BK, kSplitK>(
        grid, stream, x_ptr, w_ptr, ws_ptr, b_ptr, out_ptr,
        partials_ptr, counters_ptr, M, N, K, split_k, fast_safe);
    return;
  } else {
    float* p_arg = kSplitK ? partials_ptr : nullptr;
    int32_t* c_arg = kSplitK ? counters_ptr : nullptr;
    const int sk_arg = kSplitK ? split_k : 1;
    if (fast_safe) {
      if (reg_direct) {
        if (stream_w) {
          mxfp8_w8a16_tc_sm120_kernel<8, BN, kNWarps, kKWarps, BK, kSplitK, true, true, true, true>
              <<<grid, 128, 0, stream>>>(
                  x_ptr, w_ptr, ws_ptr, b_ptr, out_ptr, p_arg, c_arg, M, N, K, sk_arg);
        } else {
          mxfp8_w8a16_tc_sm120_kernel<8, BN, kNWarps, kKWarps, BK, kSplitK, true, true, false, true>
              <<<grid, 128, 0, stream>>>(
                  x_ptr, w_ptr, ws_ptr, b_ptr, out_ptr, p_arg, c_arg, M, N, K, sk_arg);
        }
      } else {
        if (stream_w) {
          mxfp8_w8a16_tc_sm120_kernel<8, BN, kNWarps, kKWarps, BK, kSplitK, true, true, true, false>
              <<<grid, 128, 0, stream>>>(
                  x_ptr, w_ptr, ws_ptr, b_ptr, out_ptr, p_arg, c_arg, M, N, K, sk_arg);
        } else {
          mxfp8_w8a16_tc_sm120_kernel<8, BN, kNWarps, kKWarps, BK, kSplitK, true, true, false, false>
              <<<grid, 128, 0, stream>>>(
                  x_ptr, w_ptr, ws_ptr, b_ptr, out_ptr, p_arg, c_arg, M, N, K, sk_arg);
        }
      }
    } else {
      if (stream_w) {
        mxfp8_w8a16_tc_sm120_kernel<8, BN, kNWarps, kKWarps, BK, kSplitK, false, true, true, false>
            <<<grid, 128, 0, stream>>>(
                x_ptr, w_ptr, ws_ptr, b_ptr, out_ptr, p_arg, c_arg, M, N, K, sk_arg);
      } else {
        mxfp8_w8a16_tc_sm120_kernel<8, BN, kNWarps, kKWarps, BK, kSplitK, false, true, false, false>
            <<<grid, 128, 0, stream>>>(
                x_ptr, w_ptr, ws_ptr, b_ptr, out_ptr, p_arg, c_arg, M, N, K, sk_arg);
      }
    }
  }
}

template <bool kIsW8A8, int BM, int BN, int kNWarps, int kKWarps, int BK,
          bool kAllowSplitK = (BN == 16), bool kTransposeFree = true>
static void launch_kernel_cfg(
    const __nv_bfloat16* x_ptr,
    const uint8_t* w_ptr,
    const uint8_t* ws_ptr,
    const __nv_bfloat16* b_ptr,
    __nv_bfloat16* out_ptr,
    int M, int N, int K,
    int dev, cudaStream_t stream,
    bool safe_scales = false,
    bool legacy_v31 = false,
    bool use_reg_direct = true,
    bool use_stream_w = true,
    int split_k_override = 0) {
  const int64_t n_tiles_64 = static_cast<int64_t>(N) / BN;
  const int64_t m_tiles_64 = (static_cast<int64_t>(M) + BM - 1) / BM;
  TORCH_CHECK(
      m_tiles_64 > 0 && m_tiles_64 <= 65535 &&
      n_tiles_64 > 0 && n_tiles_64 <= 65535,
      "mxfp8_tc_sm120: grid tile dims (", m_tiles_64, ", ", n_tiles_64,
      ") exceed supported limit 65535");

  // Compute split_k BEFORE requesting workspace so split_k == 1 shapes allocate 0 bytes
  // and eager warmup vs capture pick identical split counts.
  float* partials_ptr = nullptr;
  int32_t* counters_ptr = nullptr;
  int split_k = 1;
  if constexpr (kAllowSplitK) {
    if (split_k_override > 0) {
      TORCH_CHECK(split_k_override <= 8,
                  "mxfp8_tc_sm120: split_k_override (", split_k_override, ") must be in [1, 8]");
      split_k = split_k_override;
      if (split_k > 1 && K < split_k * 32) {
        split_k = 1;
      }
    } else {
      split_k = choose_split_k(M, N, K, BM, BN, BK, /*has_ws=*/true, legacy_v31);
    }
    if (split_k > 1) {
      const uint64_t base_tiles_u64 =
          static_cast<uint64_t>(m_tiles_64) * static_cast<uint64_t>(n_tiles_64);
      const uint64_t tile_floats =
          static_cast<uint64_t>(BM) * static_cast<uint64_t>(BN);
      if (base_tiles_u64 > SplitKWorkspace::kMaxCounters ||
          base_tiles_u64 * static_cast<uint64_t>(split_k) * tile_floats >
              SplitKWorkspace::kMaxPartialFloats) {
        split_k = 1;
      }
    }
    TORCH_CHECK(split_k > 0 && split_k <= 65535,
                "mxfp8_tc_sm120: split_k (", split_k, ") exceeds supported limit 65535");
    if (split_k > 1) {
      SplitKWorkspace* ws = get_splitk_workspace(dev, stream, /*allow_alloc=*/true);
      if (ws != nullptr) {
        partials_ptr = ws->partials;
        counters_ptr = ws->counters;
      } else {
        split_k = 1;
      }
    }
  }
  const int n_tiles = static_cast<int>(n_tiles_64);
  const int m_tiles = static_cast<int>(m_tiles_64);
  // X = m_tiles fastest so concurrent m_tiles share W[n_tile] hot in 96 MiB L2!
  const dim3 grid(
      static_cast<unsigned int>(m_tiles),
      static_cast<unsigned int>(n_tiles),
      static_cast<unsigned int>(split_k));

  if constexpr (kIsW8A8) {
    if (split_k == 1) {
      mxfp8_w8a8_tc_sm120_kernel<BM, BN, kNWarps, kKWarps, BK, false><<<grid, 128, 0, stream>>>(
          x_ptr, w_ptr, ws_ptr, b_ptr, out_ptr, nullptr, nullptr, M, N, K, 1);
    } else if constexpr (kAllowSplitK) {
      mxfp8_w8a8_tc_sm120_kernel<BM, BN, kNWarps, kKWarps, BK, true><<<grid, 128, 0, stream>>>(
          x_ptr, w_ptr, ws_ptr, b_ptr, out_ptr, partials_ptr, counters_ptr, M, N, K, split_k);
    }
  } else {
    // Enable kSafeScale=true specialization when caller certified scales in [10, 142] and
    // every split is BK-aligned (Wave B7 ref also needs 2-byte aligned ws for uint16_t loads;
    // Astra #1 uses 1-byte uint8_t scale loads so any ws alignment is safe).
    const bool ws_aligned =
        kTransposeFree || ((reinterpret_cast<uintptr_t>(ws_ptr) & 1u) == 0u);
    const bool fast_safe =
        safe_scales && ws_aligned && ((K % (split_k * BK)) == 0);
    if constexpr (BM == 8 && kTransposeFree) {
      const bool stream_w = use_stream_w && (m_tiles == 1);
      const bool x_aligned16 =
          ((reinterpret_cast<uintptr_t>(x_ptr) & 15u) == 0u) && ((K & 7) == 0);
      const bool reg_direct =
          use_reg_direct && fast_safe && (M <= 4) && (m_tiles == 1) && x_aligned16;
      if (split_k == 1) {
        launch_w8a16_bm8_tf<BN, kNWarps, kKWarps, BK, false>(
            grid, stream, x_ptr, w_ptr, ws_ptr, b_ptr, out_ptr,
            partials_ptr, counters_ptr, M, N, K, 1,
            fast_safe, reg_direct, stream_w);
      } else if constexpr (kAllowSplitK) {
        launch_w8a16_bm8_tf<BN, kNWarps, kKWarps, BK, true>(
            grid, stream, x_ptr, w_ptr, ws_ptr, b_ptr, out_ptr,
            partials_ptr, counters_ptr, M, N, K, split_k,
            fast_safe, reg_direct, stream_w);
      }
    } else if constexpr (kTransposeFree) {
      const bool stream_w = use_stream_w && (m_tiles == 1);
      if (split_k == 1) {
        if (fast_safe) {
          if (stream_w) {
            mxfp8_w8a16_tc_sm120_kernel<BM, BN, kNWarps, kKWarps, BK, false, true, true, true>
                <<<grid, 128, 0, stream>>>(
                    x_ptr, w_ptr, ws_ptr, b_ptr, out_ptr, nullptr, nullptr, M, N, K, 1);
          } else {
            mxfp8_w8a16_tc_sm120_kernel<BM, BN, kNWarps, kKWarps, BK, false, true, true, false>
                <<<grid, 128, 0, stream>>>(
                    x_ptr, w_ptr, ws_ptr, b_ptr, out_ptr, nullptr, nullptr, M, N, K, 1);
          }
        } else {
          if (stream_w) {
            mxfp8_w8a16_tc_sm120_kernel<BM, BN, kNWarps, kKWarps, BK, false, false, true, true>
                <<<grid, 128, 0, stream>>>(
                    x_ptr, w_ptr, ws_ptr, b_ptr, out_ptr, nullptr, nullptr, M, N, K, 1);
          } else {
            mxfp8_w8a16_tc_sm120_kernel<BM, BN, kNWarps, kKWarps, BK, false, false, true, false>
                <<<grid, 128, 0, stream>>>(
                    x_ptr, w_ptr, ws_ptr, b_ptr, out_ptr, nullptr, nullptr, M, N, K, 1);
          }
        }
      } else if constexpr (kAllowSplitK) {
        if (fast_safe) {
          if (stream_w) {
            mxfp8_w8a16_tc_sm120_kernel<BM, BN, kNWarps, kKWarps, BK, true, true, true, true>
                <<<grid, 128, 0, stream>>>(
                    x_ptr, w_ptr, ws_ptr, b_ptr, out_ptr, partials_ptr, counters_ptr, M, N, K, split_k);
          } else {
            mxfp8_w8a16_tc_sm120_kernel<BM, BN, kNWarps, kKWarps, BK, true, true, true, false>
                <<<grid, 128, 0, stream>>>(
                    x_ptr, w_ptr, ws_ptr, b_ptr, out_ptr, partials_ptr, counters_ptr, M, N, K, split_k);
          }
        } else {
          if (stream_w) {
            mxfp8_w8a16_tc_sm120_kernel<BM, BN, kNWarps, kKWarps, BK, true, false, true, true>
                <<<grid, 128, 0, stream>>>(
                    x_ptr, w_ptr, ws_ptr, b_ptr, out_ptr, partials_ptr, counters_ptr, M, N, K, split_k);
          } else {
            mxfp8_w8a16_tc_sm120_kernel<BM, BN, kNWarps, kKWarps, BK, true, false, true, false>
                <<<grid, 128, 0, stream>>>(
                    x_ptr, w_ptr, ws_ptr, b_ptr, out_ptr, partials_ptr, counters_ptr, M, N, K, split_k);
          }
        }
      }
    } else if (split_k == 1) {
      if (fast_safe) {
        mxfp8_w8a16_tc_sm120_kernel<BM, BN, kNWarps, kKWarps, BK, false, true, false>
            <<<grid, 128, 0, stream>>>(
                x_ptr, w_ptr, ws_ptr, b_ptr, out_ptr, nullptr, nullptr, M, N, K, 1);
      } else {
        mxfp8_w8a16_tc_sm120_kernel<BM, BN, kNWarps, kKWarps, BK, false, false, false>
            <<<grid, 128, 0, stream>>>(
                x_ptr, w_ptr, ws_ptr, b_ptr, out_ptr, nullptr, nullptr, M, N, K, 1);
      }
    } else if constexpr (kAllowSplitK) {
      if (fast_safe) {
        mxfp8_w8a16_tc_sm120_kernel<BM, BN, kNWarps, kKWarps, BK, true, true, false>
            <<<grid, 128, 0, stream>>>(
                x_ptr, w_ptr, ws_ptr, b_ptr, out_ptr, partials_ptr, counters_ptr, M, N, K, split_k);
      } else {
        mxfp8_w8a16_tc_sm120_kernel<BM, BN, kNWarps, kKWarps, BK, true, false, false>
            <<<grid, 128, 0, stream>>>(
                x_ptr, w_ptr, ws_ptr, b_ptr, out_ptr, partials_ptr, counters_ptr, M, N, K, split_k);
      }
    }
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

template <bool kIsW8A8, int BM, bool kTransposeFree = true>
static void dispatch_n_cfg(
    const __nv_bfloat16* x_ptr,
    const uint8_t* w_ptr,
    const uint8_t* ws_ptr,
    const __nv_bfloat16* b_ptr,
    __nv_bfloat16* out_ptr,
    int M, int N, int K,
    int dev, cudaStream_t stream,
    bool safe_scales = false,
    bool legacy_v31 = false,
    bool use_reg_direct = true,
    bool use_stream_w = true,
    bool use_v8 = true) {
  static_assert(BM == 8 || BM == 16 || BM == 32,
                "dispatch_n_cfg supports BM in {8, 16, 32}; BM=64 is dispatched directly");
  const int64_t m_tiles = (static_cast<int64_t>(M) + BM - 1) / BM;
  if constexpr (!kIsW8A8 && BM == 8 && kTransposeFree) {
    // Wave B10 Blackwell 256-bit v8.b32 streaming weight loads + register-direct X
    // (0 SMEM X, 0 cp.async, 0 K-loop barriers, 0 Split-K overhead, 2x fewer scale loads):
    //   - 16x8_v8 (BK=1024, 256 thr, sk=1): N<=2048 or (K>=6144 & N<=4096) with K%1024==0
    //     -> saturates HBM MLP on 512/768/2048x3072 & 3072x6144 without Split-K atomics!
    //   - 16x6_v8 (BK=768,  192 thr, sk=1): N<=3072 with K%768==0 (3072x768, 2560/3072x3072)
    //   - 16x4_v8 (BK=512,  128 thr, sk=1): large N (6144/9216/32768x3072) & 3072x2048
    // Falls back to Wave B9 v4 path when N < 384 (tiny CTA count needs Split-K), K < 512,
    // K not divisible by 512/768/1024, or 16B-only aligned x/w.
    const bool aligned32 =
        ((reinterpret_cast<uintptr_t>(x_ptr) & 31u) == 0u) &&
        ((reinterpret_cast<uintptr_t>(w_ptr) & 31u) == 0u);
    const int64_t n_tiles16 = static_cast<int64_t>(N) / 16;
    if (use_v8 && use_reg_direct && use_stream_w && !legacy_v31 &&
        (m_tiles == 1) && aligned32 && (n_tiles16 >= 24)) {
      if ((K % 1024 == 0) && (n_tiles16 <= 128 || (K >= 6144 && n_tiles16 <= 256))) {
        launch_kernel_cfg<false, 8, 16, 1, 8, 1024, false, true>(
            x_ptr, w_ptr, ws_ptr, b_ptr, out_ptr, M, N, K, dev, stream,
            safe_scales, false, true, true);
        return;
      }
      if ((K % 768 == 0) && (n_tiles16 <= 192)) {
        launch_kernel_cfg<false, 8, 16, 1, 6, 768, false, true>(
            x_ptr, w_ptr, ws_ptr, b_ptr, out_ptr, M, N, K, dev, stream,
            safe_scales, false, true, true);
        return;
      }
      if (K % 512 == 0) {
        launch_kernel_cfg<false, 8, 16, 1, 4, 512, false, true>(
            x_ptr, w_ptr, ws_ptr, b_ptr, out_ptr, M, N, K, dev, stream,
            safe_scales, false, true, true);
        return;
      }
    }
  }
  if constexpr (!kIsW8A8 && BM == 32) {
    // Wave B7 RTX 5090 hardware-tuned W8A16 BM=32 dispatch:
    //   - BN=32 sk=1 (128-bit uint4, 0 Split-K overhead):
    //       * base32 >= 160 (9216x3072, 6144x3072, shortlist, lm_head)
    //       * base32 >= 96 && K <= 2048 (3072x768 -> 4.55 us vs 5.36 us; 3072x2048 0 Split-K)
    //   - BN=32 Split-K (128-bit uint4, sk=2 fills 128..192 CTAs):
    //       * base32 >= 64 && K >= 3072 (2048x3072, 2560x3072, 3072x3072, 3072x6144)
    //   - BN=16 Split-K (64-bit uint2):
    //       * N <= 768 (768x3072, 512x3072), odd-16 N (N % 32 != 0), or K < 256.
    const int64_t base32 = m_tiles * (static_cast<int64_t>(N) / 32);
    if ((N % 32 == 0) && (K >= 256)) {
      if ((base32 >= 160) || (!legacy_v31 && base32 >= 96 && K <= 2048)) {
        launch_kernel_cfg<false, 32, 32, 2, 2, 128, false, kTransposeFree>(
            x_ptr, w_ptr, ws_ptr, b_ptr, out_ptr, M, N, K, dev, stream,
            safe_scales, legacy_v31, use_reg_direct, use_stream_w);
        return;
      }
      if (!legacy_v31 && base32 >= 64 && K >= 3072) {
        launch_kernel_cfg<false, 32, 32, 2, 2, 128, true, kTransposeFree>(
            x_ptr, w_ptr, ws_ptr, b_ptr, out_ptr, M, N, K, dev, stream,
            safe_scales, legacy_v31, use_reg_direct, use_stream_w);
        return;
      }
    }
    launch_kernel_cfg<false, 32, 16, 1, 4, 128, true, kTransposeFree>(
        x_ptr, w_ptr, ws_ptr, b_ptr, out_ptr, M, N, K, dev, stream,
        safe_scales, legacy_v31, use_reg_direct, use_stream_w);
  } else {
    // Prefer BN=32 (2 N-warps x 2 K-warps, BK=128, 2x X reuse, split_k=1) when CTA count
    // fills SMs (>= 170 CTAs; >= 128 CTAs for W8A8 BM=32). Otherwise use BN=16 BK=256
    // (128-bit uint4, 2x fewer barriers, Split-K enabled).
    constexpr int64_t kMinBn32Tiles = (kIsW8A8 && BM == 32) ? 128 : 170;
    const bool use_bn32 =
        (N % 32 == 0) && (m_tiles * (static_cast<int64_t>(N) / 32) >= kMinBn32Tiles) && (K >= 256);
    if (use_bn32) {
      launch_kernel_cfg<kIsW8A8, BM, 32, 2, 2, 128, false, kTransposeFree>(
          x_ptr, w_ptr, ws_ptr, b_ptr, out_ptr, M, N, K, dev, stream,
          safe_scales, legacy_v31, use_reg_direct, use_stream_w);
    } else {
      launch_kernel_cfg<kIsW8A8, BM, 16, 1, 4, 256, true, kTransposeFree>(
          x_ptr, w_ptr, ws_ptr, b_ptr, out_ptr, M, N, K, dev, stream,
          safe_scales, legacy_v31, use_reg_direct, use_stream_w);
    }
  }
}

template <bool kIsW8A8, bool kTransposeFree = true>
static torch::Tensor dispatch_mxfp8_tc(
    const char* name,
    const torch::Tensor& x_bf16,
    const torch::Tensor& w_e4m3_u8,
    const torch::Tensor& w_scale_linear_u8,
    torch::Tensor& out_bf16,
    const c10::optional<torch::Tensor>& bias,
    bool safe_scales = false,
    bool use_reg_direct = true,
    bool use_stream_w = true,
    bool use_v8 = true,
    bool use_b11 = true) {
  check_mxfp8_args(name, x_bf16, w_e4m3_u8, w_scale_linear_u8, out_bf16, bias);
  const int M = static_cast<int>(x_bf16.size(0));
  const int K = static_cast<int>(x_bf16.size(1));
  const int N = static_cast<int>(w_e4m3_u8.size(0));
  if (M == 0 || N == 0) return out_bf16;

  const int dev = x_bf16.get_device();
  const c10::cuda::CUDAGuard device_guard(dev);
  const cudaStream_t stream = c10::cuda::getCurrentCUDAStream(dev).stream();
  const __nv_bfloat16* x_ptr = reinterpret_cast<const __nv_bfloat16*>(x_bf16.data_ptr());
  const uint8_t* w_ptr = reinterpret_cast<const uint8_t*>(w_e4m3_u8.data_ptr());
  const uint8_t* ws_ptr = reinterpret_cast<const uint8_t*>(w_scale_linear_u8.data_ptr());
  const __nv_bfloat16* b_ptr = bias.has_value()
      ? reinterpret_cast<const __nv_bfloat16*>(bias->data_ptr())
      : nullptr;
  __nv_bfloat16* out_ptr = reinterpret_cast<__nv_bfloat16*>(out_bf16.data_ptr());

  if constexpr (!kIsW8A8) {
    // W8A16 Wave B10/B11 hardware-tuned SM120 dispatch:
    //   M == 1    -> dedicated 2-warp/CTA 0-SMEM 0-SplitK GEMV (Wave B10 256-bit v8.b32
    //                streaming W when 32B aligned & K%1024==0; v4 fallback otherwise)
    //   2..8      -> BM=8 (Wave B10 256-bit v8.b32 BN=16 1x4/1x6/1x8 reg-direct sk=1 when
    //                32B aligned & N>=384; Wave B9 v4 fallback for tiny N / unaligned K)
    //   9..16     -> Wave B11 256-bit v8.b32 reg-direct sk=1:
    //                * N > 4096: BM=16 BN=32 2x3/2x2 (kStreamW=true, 1.59 TB/s on 9216x3072)
    //                * K <= 1024 & K%768==0: BM=16 BN=16 1x6 (kStreamW=true, 1-tile 3072x768)
    //                * 384 <= N <= 4096: BM=8 m_tiles=2 1x8/1x6/1x4 (kStreamW=false, L2-shared W)
    //   17..32    -> Wave B11 256-bit v8.b32 reg-direct sk=1 (m_tiles=2/4 L2-shared W, 0 Split-K):
    //                * N <= 512:  BM=8  1x8 BK=1024
    //                * N <= 1024: BM=16 1x8 BK=1024
    //                * N <= 3072 & K >= 3072: BM=16 BN=32 2x3 BK=384
    //                * else (large N & K<=2048): BM=16 BN=32 2x2 BK=256 (wins both 170-SM & 42-SM)
    //   M > 32    -> Wave B11 256-bit v8.b32 sk=1 (0 Split-K, 0-bank-conflict SMEM-X + RegDirect):
    //                * huge N (N>=9216, M>48 & N>=6144, or M>64 & N>=2048): BM=32 BN=64 4x2 SMEM-X
    //                * M > 48 & N >= 1536 & K <= 2048: BM=16 BN=32 2x2 reg-direct
    //                * N >= 1536 (N%64==0): BM=16 BN=64 4x2 reg-direct
    //                * N <= 512: BM=16 BN=16 1x8; 512 < N < 1536: BM=16 BN=32 2x4 reg-direct
    //   Fallback (16B-only ptrs, N < 384, K not divisible, odd-16 N): v4 path with kStreamW=(m_tiles==1).
    const bool aligned32 =
        ((reinterpret_cast<uintptr_t>(x_ptr) & 31u) == 0u) &&
        ((reinterpret_cast<uintptr_t>(w_ptr) & 31u) == 0u);
    const bool b11_v8_ok =
        kTransposeFree && use_b11 && use_v8 && use_reg_direct && use_stream_w &&
        aligned32 && (N >= 384);
    const bool fallback_sw = kTransposeFree && use_b11 && use_stream_w;

    if (M == 1) {
      const int64_t m1_blocks = (static_cast<int64_t>(N) + 1) / 2;
      TORCH_CHECK(m1_blocks > 0 && m1_blocks <= std::numeric_limits<int>::max(),
                  name, ": M=1 GEMV grid.x (", m1_blocks, ") out of range");
      const dim3 grid(static_cast<unsigned int>(m1_blocks));
      const bool stream_w_m1 = kTransposeFree && use_stream_w;
      if (kTransposeFree && use_v8 && stream_w_m1 && aligned32 && (K >= 1024) && ((K % 1024) == 0)) {
        const bool fast_safe_m1_v8 = safe_scales;
        const bool use_nopf = (K == 2048);  // 40 regs -> 48 warps/SM on 3072x2048 (5.01 us!)
        if (fast_safe_m1_v8) {
          if (use_nopf) {
            mxfp8_w8a16_m1_v8_sm120_kernel<true, true, false><<<grid, 64, 0, stream>>>(
                x_ptr, w_ptr, ws_ptr, b_ptr, out_ptr, N, K);
          } else {
            mxfp8_w8a16_m1_v8_sm120_kernel<true, true, true><<<grid, 64, 0, stream>>>(
                x_ptr, w_ptr, ws_ptr, b_ptr, out_ptr, N, K);
          }
        } else {
          if (use_nopf) {
            mxfp8_w8a16_m1_v8_sm120_kernel<false, true, false><<<grid, 64, 0, stream>>>(
                x_ptr, w_ptr, ws_ptr, b_ptr, out_ptr, N, K);
          } else {
            mxfp8_w8a16_m1_v8_sm120_kernel<false, true, true><<<grid, 64, 0, stream>>>(
                x_ptr, w_ptr, ws_ptr, b_ptr, out_ptr, N, K);
          }
        }
      } else {
        const bool fast_safe_m1 = safe_scales && ((K % 512) == 0);
        if (fast_safe_m1) {
          if (stream_w_m1) {
            mxfp8_w8a16_m1_sm120_kernel<true, true><<<grid, 64, 0, stream>>>(
                x_ptr, w_ptr, ws_ptr, b_ptr, out_ptr, N, K);
          } else {
            mxfp8_w8a16_m1_sm120_kernel<true, false><<<grid, 64, 0, stream>>>(
                x_ptr, w_ptr, ws_ptr, b_ptr, out_ptr, N, K);
          }
        } else {
          if (stream_w_m1) {
            mxfp8_w8a16_m1_sm120_kernel<false, true><<<grid, 64, 0, stream>>>(
                x_ptr, w_ptr, ws_ptr, b_ptr, out_ptr, N, K);
          } else {
            mxfp8_w8a16_m1_sm120_kernel<false, false><<<grid, 64, 0, stream>>>(
                x_ptr, w_ptr, ws_ptr, b_ptr, out_ptr, N, K);
          }
        }
      }
      C10_CUDA_KERNEL_LAUNCH_CHECK();
    } else if (M <= 8) {
      dispatch_n_cfg<false, 8, kTransposeFree>(
          x_ptr, w_ptr, ws_ptr, b_ptr, out_ptr, M, N, K, dev, stream,
          safe_scales, /*legacy_v31=*/false, use_reg_direct, use_stream_w, use_v8);
    } else if (M <= 16) {
      if constexpr (kTransposeFree) {
        if (b11_v8_ok) {
          if (N > 4096) {
            if ((N % 32 == 0) && (K % 384 == 0) && (N <= 16384)) {
              launch_w8a16_v8_direct<16, 32, 2, 3, 384, false, true, true>(
                  x_ptr, w_ptr, ws_ptr, b_ptr, out_ptr, M, N, K, dev, stream, safe_scales);
              return out_bf16;
            }
            if ((N % 32 == 0) && (K % 256 == 0)) {
              launch_w8a16_v8_direct<16, 32, 2, 2, 256, false, true, true>(
                  x_ptr, w_ptr, ws_ptr, b_ptr, out_ptr, M, N, K, dev, stream, safe_scales);
              return out_bf16;
            }
            if (K % 512 == 0) {
              launch_w8a16_v8_direct<16, 16, 1, 4, 512, false, true, true>(
                  x_ptr, w_ptr, ws_ptr, b_ptr, out_ptr, M, N, K, dev, stream, safe_scales);
              return out_bf16;
            }
          } else if ((K <= 1024) && (K % 768 == 0)) {
            launch_w8a16_v8_direct<16, 16, 1, 6, 768, false, true, true>(
                x_ptr, w_ptr, ws_ptr, b_ptr, out_ptr, M, N, K, dev, stream, safe_scales);
            return out_bf16;
          } else {
            if ((K % 1024 == 0) && (N <= 2048)) {
              launch_w8a16_v8_direct<8, 16, 1, 8, 1024, false, false, true>(
                  x_ptr, w_ptr, ws_ptr, b_ptr, out_ptr, M, N, K, dev, stream, safe_scales);
              return out_bf16;
            }
            if ((K % 768 == 0) && (N <= 3072)) {
              launch_w8a16_v8_direct<8, 16, 1, 6, 768, false, false, true>(
                  x_ptr, w_ptr, ws_ptr, b_ptr, out_ptr, M, N, K, dev, stream, safe_scales);
              return out_bf16;
            }
            if (K % 512 == 0) {
              launch_w8a16_v8_direct<8, 16, 1, 4, 512, false, false, true>(
                  x_ptr, w_ptr, ws_ptr, b_ptr, out_ptr, M, N, K, dev, stream, safe_scales);
              return out_bf16;
            }
          }
        }
      }
      dispatch_n_cfg<false, 16, kTransposeFree>(
          x_ptr, w_ptr, ws_ptr, b_ptr, out_ptr, M, N, K, dev, stream,
          safe_scales, /*legacy_v31=*/false, false, fallback_sw, false);
    } else if (M <= 32) {
      if constexpr (kTransposeFree) {
        if (b11_v8_ok) {
          if ((N <= 512) && (K % 1024 == 0)) {
            launch_w8a16_v8_direct<8, 16, 1, 8, 1024, false, false, true>(
                x_ptr, w_ptr, ws_ptr, b_ptr, out_ptr, M, N, K, dev, stream, safe_scales);
            return out_bf16;
          }
          if ((N <= 1024) && (K % 1024 == 0)) {
            launch_w8a16_v8_direct<16, 16, 1, 8, 1024, false, false, true>(
                x_ptr, w_ptr, ws_ptr, b_ptr, out_ptr, M, N, K, dev, stream, safe_scales);
            return out_bf16;
          }
          if ((N <= 3072) && (K >= 3072) && (N % 32 == 0) && (K % 384 == 0)) {
            launch_w8a16_v8_direct<16, 32, 2, 3, 384, false, false, true>(
                x_ptr, w_ptr, ws_ptr, b_ptr, out_ptr, M, N, K, dev, stream, safe_scales);
            return out_bf16;
          }
          if ((N % 32 == 0) && (K % 256 == 0)) {
            launch_w8a16_v8_direct<16, 32, 2, 2, 256, false, false, true>(
                x_ptr, w_ptr, ws_ptr, b_ptr, out_ptr, M, N, K, dev, stream, safe_scales);
            return out_bf16;
          }
          if (K % 1024 == 0) {
            launch_w8a16_v8_direct<16, 16, 1, 8, 1024, false, false, true>(
                x_ptr, w_ptr, ws_ptr, b_ptr, out_ptr, M, N, K, dev, stream, safe_scales);
            return out_bf16;
          }
        }
      }
      dispatch_n_cfg<false, 32, kTransposeFree>(
          x_ptr, w_ptr, ws_ptr, b_ptr, out_ptr, M, N, K, dev, stream,
          safe_scales, /*legacy_v31=*/false, false, fallback_sw, false);
    } else {
      if constexpr (kTransposeFree) {
        if (b11_v8_ok) {
          if ((N % 64 == 0) && (K % 256 == 0) &&
              (((M <= 48) && (N >= 9216) && (N <= 16384)) ||
               ((M > 48) && (N >= 6144)) ||
               ((M > 64) && (N >= 2048)))) {
            launch_w8a16_v8_direct<32, 64, 4, 2, 256, false, false, false>(
                x_ptr, w_ptr, ws_ptr, b_ptr, out_ptr, M, N, K, dev, stream, safe_scales);
            return out_bf16;
          }
          if ((M > 48) && (N >= 1536) && (K <= 2048) && (N % 32 == 0) && (K % 256 == 0)) {
            launch_w8a16_v8_direct<16, 32, 2, 2, 256, false, false, true>(
                x_ptr, w_ptr, ws_ptr, b_ptr, out_ptr, M, N, K, dev, stream, safe_scales);
            return out_bf16;
          }
          if ((N >= 1536) && (N % 64 == 0) && (K % 256 == 0)) {
            launch_w8a16_v8_direct<16, 64, 4, 2, 256, false, false, true>(
                x_ptr, w_ptr, ws_ptr, b_ptr, out_ptr, M, N, K, dev, stream, safe_scales);
            return out_bf16;
          }
          if ((N <= 512) && (K % 1024 == 0)) {
            launch_w8a16_v8_direct<16, 16, 1, 8, 1024, false, false, true>(
                x_ptr, w_ptr, ws_ptr, b_ptr, out_ptr, M, N, K, dev, stream, safe_scales);
            return out_bf16;
          }
          if ((N % 32 == 0) && (K % 512 == 0)) {
            launch_w8a16_v8_direct<16, 32, 2, 4, 512, false, false, true>(
                x_ptr, w_ptr, ws_ptr, b_ptr, out_ptr, M, N, K, dev, stream, safe_scales);
            return out_bf16;
          }
          if (K % 1024 == 0) {
            launch_w8a16_v8_direct<16, 16, 1, 8, 1024, false, false, true>(
                x_ptr, w_ptr, ws_ptr, b_ptr, out_ptr, M, N, K, dev, stream, safe_scales);
            return out_bf16;
          }
        }
      }
      const int64_t m_tiles_64 = (static_cast<int64_t>(M) + 63) / 64;
      const int64_t m_tiles_32 = (static_cast<int64_t>(M) + 31) / 32;
      if ((N % 32 == 0) && (m_tiles_64 * (static_cast<int64_t>(N) / 32) >= 170) && (K >= 256)) {
        launch_kernel_cfg<false, 64, 32, 2, 2, 128, false, kTransposeFree>(
            x_ptr, w_ptr, ws_ptr, b_ptr, out_ptr, M, N, K, dev, stream,
            safe_scales, false, false, fallback_sw);
      } else if ((N % 32 == 0) && (m_tiles_32 * (static_cast<int64_t>(N) / 32) >= 128) && (K >= 256)) {
        launch_kernel_cfg<false, 32, 32, 2, 2, 128, false, kTransposeFree>(
            x_ptr, w_ptr, ws_ptr, b_ptr, out_ptr, M, N, K, dev, stream,
            safe_scales, false, false, fallback_sw);
      } else if (N >= 256 && N <= 512 && K >= 1024) {
        launch_kernel_cfg<false, 64, 16, 1, 4, 128, true, kTransposeFree>(
            x_ptr, w_ptr, ws_ptr, b_ptr, out_ptr, M, N, K, dev, stream,
            safe_scales, false, false, fallback_sw);
      } else {
        dispatch_n_cfg<false, 32, kTransposeFree>(
            x_ptr, w_ptr, ws_ptr, b_ptr, out_ptr, M, N, K, dev, stream,
            safe_scales, false, false, fallback_sw, false);
      }
    }
  } else {
    // W8A8 v3 dispatch (native SM120 block-scaled m16n8k32, pipelined W prefetch + BF16x2 amax):
    //   M <= 8  -> BM=8  (BN=32 BK=128 or BN=16 BK=256)
    //   M <= 16 -> BM=16 (BN=32 BK=128 or BN=16 BK=256)
    //   M <= 32 -> BM=32 (BN=32 BK=128 if >=128 CTAs, else BN=16 BK=256)
    //   M > 32  -> BM=64 BN=32 BK=128 (18.5 KiB, 1x W loads, split_k=1) when >=170 CTAs;
    //              else BM=32 (BN=32 BK=128 if >=128 CTAs, else BN=16 BK=256)
    if (M <= 8) {
      dispatch_n_cfg<true, 8>(x_ptr, w_ptr, ws_ptr, b_ptr, out_ptr, M, N, K, dev, stream);
    } else if (M <= 16) {
      dispatch_n_cfg<true, 16>(x_ptr, w_ptr, ws_ptr, b_ptr, out_ptr, M, N, K, dev, stream);
    } else if (M <= 32) {
      dispatch_n_cfg<true, 32>(x_ptr, w_ptr, ws_ptr, b_ptr, out_ptr, M, N, K, dev, stream);
    } else {
      const int64_t m_tiles_64 = (static_cast<int64_t>(M) + 63) / 64;
      const bool bm64_bn32_ok =
          (N % 32 == 0) && (m_tiles_64 * (static_cast<int64_t>(N) / 32) >= 170) && (K >= 256);
      if (bm64_bn32_ok) {
        launch_kernel_cfg<true, 64, 32, 2, 2, 128, false>(
            x_ptr, w_ptr, ws_ptr, b_ptr, out_ptr, M, N, K, dev, stream);
      } else {
        dispatch_n_cfg<true, 32>(x_ptr, w_ptr, ws_ptr, b_ptr, out_ptr, M, N, K, dev, stream);
      }
    }
  }
  return out_bf16;
}

torch::Tensor mxfp8_w8a16_tc_sm120(
    const torch::Tensor& x_bf16,
    const torch::Tensor& w_e4m3_u8,
    const torch::Tensor& w_scale_linear_u8,
    torch::Tensor& out_bf16,
    const c10::optional<torch::Tensor>& bias = c10::nullopt,
    bool safe_scales = false) {
  return dispatch_mxfp8_tc<false, true>(
      "mxfp8_w8a16_tc_sm120", x_bf16, w_e4m3_u8, w_scale_linear_u8, out_bf16, bias, safe_scales);
}

// Benchmark/exactness A/B reference replicating pre-Wave-B11 Wave B10 dispatch & kernels.
torch::Tensor mxfp8_w8a16_tc_sm120_b10_ref(
    const torch::Tensor& x_bf16,
    const torch::Tensor& w_e4m3_u8,
    const torch::Tensor& w_scale_linear_u8,
    torch::Tensor& out_bf16,
    const c10::optional<torch::Tensor>& bias = c10::nullopt,
    bool safe_scales = false) {
  return dispatch_mxfp8_tc<false, true>(
      "mxfp8_w8a16_tc_sm120_b10_ref", x_bf16, w_e4m3_u8, w_scale_linear_u8,
      out_bf16, bias, safe_scales, /*use_reg_direct=*/true, /*use_stream_w=*/true,
      /*use_v8=*/true, /*use_b11=*/false);
}

// Benchmark/exactness A/B reference replicating pre-Wave-B10 Wave B9 (128-bit v4 rd+sw).
torch::Tensor mxfp8_w8a16_tc_sm120_b9_ref(
    const torch::Tensor& x_bf16,
    const torch::Tensor& w_e4m3_u8,
    const torch::Tensor& w_scale_linear_u8,
    torch::Tensor& out_bf16,
    const c10::optional<torch::Tensor>& bias = c10::nullopt,
    bool safe_scales = false) {
  return dispatch_mxfp8_tc<false, true>(
      "mxfp8_w8a16_tc_sm120_b9_ref", x_bf16, w_e4m3_u8, w_scale_linear_u8,
      out_bf16, bias, safe_scales, /*use_reg_direct=*/true, /*use_stream_w=*/true,
      /*use_v8=*/false, /*use_b11=*/false);
}

// Benchmark/exactness A/B reference replicating pre-Wave-B9 Wave B8 (SMEM X + __ldg weights).
torch::Tensor mxfp8_w8a16_tc_sm120_b8_ref(
    const torch::Tensor& x_bf16,
    const torch::Tensor& w_e4m3_u8,
    const torch::Tensor& w_scale_linear_u8,
    torch::Tensor& out_bf16,
    const c10::optional<torch::Tensor>& bias = c10::nullopt,
    bool safe_scales = false) {
  return dispatch_mxfp8_tc<false, true>(
      "mxfp8_w8a16_tc_sm120_b8_ref", x_bf16, w_e4m3_u8, w_scale_linear_u8,
      out_bf16, bias, safe_scales, /*use_reg_direct=*/false, /*use_stream_w=*/false,
      /*use_v8=*/false, /*use_b11=*/false);
}

// Benchmark/exactness A/B helper to independently toggle Wave B9 Pillars:
//   - use_reg_direct: Astra #1 M<=4 register-direct X (no SMEM X, no cp.async, no K-loop barrier)
//   - use_stream_w:   Pro #5 ld.global.cs.v4.u32 streaming weight loads when m_tiles==1 (M<=8)
torch::Tensor mxfp8_w8a16_tc_sm120_b9_ab(
    const torch::Tensor& x_bf16,
    const torch::Tensor& w_e4m3_u8,
    const torch::Tensor& w_scale_linear_u8,
    torch::Tensor& out_bf16,
    const c10::optional<torch::Tensor>& bias = c10::nullopt,
    bool safe_scales = false,
    bool use_reg_direct = true,
    bool use_stream_w = true) {
  return dispatch_mxfp8_tc<false, true>(
      "mxfp8_w8a16_tc_sm120_b9_ab", x_bf16, w_e4m3_u8, w_scale_linear_u8,
      out_bf16, bias, safe_scales, use_reg_direct, use_stream_w,
      /*use_v8=*/false, /*use_b11=*/false);
}

// Benchmark/exactness A/B reference replicating pre-Astra-1 Wave B7 (identical dispatch,
// transposed weight path with quad_transpose_4x4 / quad_transpose_32_to_k16 + LDS.32).
torch::Tensor mxfp8_w8a16_tc_sm120_b7_ref(
    const torch::Tensor& x_bf16,
    const torch::Tensor& w_e4m3_u8,
    const torch::Tensor& w_scale_linear_u8,
    torch::Tensor& out_bf16,
    const c10::optional<torch::Tensor>& bias = c10::nullopt,
    bool safe_scales = false) {
  return dispatch_mxfp8_tc<false, false>(
      "mxfp8_w8a16_tc_sm120_b7_ref", x_bf16, w_e4m3_u8, w_scale_linear_u8,
      out_bf16, bias, safe_scales, /*use_reg_direct=*/false, /*use_stream_w=*/false,
      /*use_v8=*/false, /*use_b11=*/false);
}

// Benchmark-only A/B reference replicating pre-Wave-B6 v3.1 dispatch
// (M<=8 -> BM=8, M<=32 -> BM=16, M>32 -> BM=32/BM=16, split_k thresh=160, safe_scales=false)
// using b7_ref's pre-Astra-1 transposed kernel instantiations (zero extra cubin kernels).
torch::Tensor mxfp8_w8a16_tc_sm120_v31_ref(
    const torch::Tensor& x_bf16,
    const torch::Tensor& w_e4m3_u8,
    const torch::Tensor& w_scale_linear_u8,
    torch::Tensor& out_bf16,
    const c10::optional<torch::Tensor>& bias) {
  check_mxfp8_args(
      "mxfp8_w8a16_tc_sm120_v31_ref", x_bf16, w_e4m3_u8, w_scale_linear_u8, out_bf16, bias);
  const int M = static_cast<int>(x_bf16.size(0));
  const int K = static_cast<int>(x_bf16.size(1));
  const int N = static_cast<int>(w_e4m3_u8.size(0));
  if (M == 0 || N == 0) return out_bf16;

  const int dev = x_bf16.get_device();
  const c10::cuda::CUDAGuard device_guard(dev);
  const cudaStream_t stream = c10::cuda::getCurrentCUDAStream(dev).stream();
  const __nv_bfloat16* x_ptr = reinterpret_cast<const __nv_bfloat16*>(x_bf16.data_ptr());
  const uint8_t* w_ptr = reinterpret_cast<const uint8_t*>(w_e4m3_u8.data_ptr());
  const uint8_t* ws_ptr = reinterpret_cast<const uint8_t*>(w_scale_linear_u8.data_ptr());
  const __nv_bfloat16* b_ptr = bias.has_value()
      ? reinterpret_cast<const __nv_bfloat16*>(bias->data_ptr())
      : nullptr;
  __nv_bfloat16* out_ptr = reinterpret_cast<__nv_bfloat16*>(out_bf16.data_ptr());

  if (M <= 8) {
    dispatch_n_cfg<false, 8, false>(
        x_ptr, w_ptr, ws_ptr, b_ptr, out_ptr, M, N, K, dev, stream,
        /*safe_scales=*/false, /*legacy_v31=*/true);
  } else if (M <= 32) {
    dispatch_n_cfg<false, 16, false>(
        x_ptr, w_ptr, ws_ptr, b_ptr, out_ptr, M, N, K, dev, stream,
        /*safe_scales=*/false, /*legacy_v31=*/true);
  } else {
    const int64_t m_tiles_32 = (static_cast<int64_t>(M) + 31) / 32;
    const bool bm32_bn32_ok =
        (N % 32 == 0) && (m_tiles_32 * (static_cast<int64_t>(N) / 32) >= 170) && (K >= 256);
    if (bm32_bn32_ok) {
      launch_kernel_cfg<false, 32, 32, 2, 2, 128, false, false>(
          x_ptr, w_ptr, ws_ptr, b_ptr, out_ptr, M, N, K, dev, stream,
          /*safe_scales=*/false, /*legacy_v31=*/true);
    } else {
      dispatch_n_cfg<false, 16, false>(
          x_ptr, w_ptr, ws_ptr, b_ptr, out_ptr, M, N, K, dev, stream,
          /*safe_scales=*/false, /*legacy_v31=*/true);
    }
  }
  return out_bf16;
}

// Benchmark-only A/B reference replicating Wave B6 dispatch
// (M>32 only uses BM=64 BN=32 when >=170 CTAs, else falls back to BM=32; BN=32 has no Split-K)
// using b7_ref's pre-Astra-1 transposed kernel instantiations (zero extra cubin kernels).
torch::Tensor mxfp8_w8a16_tc_sm120_b6_ref(
    const torch::Tensor& x_bf16,
    const torch::Tensor& w_e4m3_u8,
    const torch::Tensor& w_scale_linear_u8,
    torch::Tensor& out_bf16,
    const c10::optional<torch::Tensor>& bias = c10::nullopt,
    bool safe_scales = false) {
  check_mxfp8_args(
      "mxfp8_w8a16_tc_sm120_b6_ref", x_bf16, w_e4m3_u8, w_scale_linear_u8, out_bf16, bias);
  const int M = static_cast<int>(x_bf16.size(0));
  const int K = static_cast<int>(x_bf16.size(1));
  const int N = static_cast<int>(w_e4m3_u8.size(0));
  if (M == 0 || N == 0) return out_bf16;

  const int dev = x_bf16.get_device();
  const c10::cuda::CUDAGuard device_guard(dev);
  const cudaStream_t stream = c10::cuda::getCurrentCUDAStream(dev).stream();
  const __nv_bfloat16* x_ptr = reinterpret_cast<const __nv_bfloat16*>(x_bf16.data_ptr());
  const uint8_t* w_ptr = reinterpret_cast<const uint8_t*>(w_e4m3_u8.data_ptr());
  const uint8_t* ws_ptr = reinterpret_cast<const uint8_t*>(w_scale_linear_u8.data_ptr());
  const __nv_bfloat16* b_ptr = bias.has_value()
      ? reinterpret_cast<const __nv_bfloat16*>(bias->data_ptr())
      : nullptr;
  __nv_bfloat16* out_ptr = reinterpret_cast<__nv_bfloat16*>(out_bf16.data_ptr());

  auto launch_b6_bm32 = [&]() {
    const int64_t m_tiles_32 = (static_cast<int64_t>(M) + 31) / 32;
    const bool use_bn32 =
        (N % 32 == 0) && (m_tiles_32 * (static_cast<int64_t>(N) / 32) >= 170) && (K >= 256);
    if (use_bn32) {
      launch_kernel_cfg<false, 32, 32, 2, 2, 128, false, false>(
          x_ptr, w_ptr, ws_ptr, b_ptr, out_ptr, M, N, K, dev, stream, safe_scales);
    } else {
      launch_kernel_cfg<false, 32, 16, 1, 4, 128, true, false>(
          x_ptr, w_ptr, ws_ptr, b_ptr, out_ptr, M, N, K, dev, stream, safe_scales);
    }
  };

  if (M == 1) {
    const int64_t m1_blocks = (static_cast<int64_t>(N) + 1) / 2;
    TORCH_CHECK(m1_blocks > 0 && m1_blocks <= std::numeric_limits<int>::max(),
                "mxfp8_w8a16_tc_sm120_b6_ref: M=1 GEMV grid.x (", m1_blocks, ") out of range");
    const dim3 grid(static_cast<unsigned int>(m1_blocks));
    const bool fast_safe_m1 = safe_scales && ((K % 512) == 0);
    if (fast_safe_m1) {
      mxfp8_w8a16_m1_sm120_kernel<true><<<grid, 64, 0, stream>>>(
          x_ptr, w_ptr, ws_ptr, b_ptr, out_ptr, N, K);
    } else {
      mxfp8_w8a16_m1_sm120_kernel<false><<<grid, 64, 0, stream>>>(
          x_ptr, w_ptr, ws_ptr, b_ptr, out_ptr, N, K);
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
  } else if (M <= 8) {
    dispatch_n_cfg<false, 8, false>(
        x_ptr, w_ptr, ws_ptr, b_ptr, out_ptr, M, N, K, dev, stream, safe_scales);
  } else if (M <= 16) {
    dispatch_n_cfg<false, 16, false>(
        x_ptr, w_ptr, ws_ptr, b_ptr, out_ptr, M, N, K, dev, stream, safe_scales);
  } else if (M <= 32) {
    launch_b6_bm32();
  } else {
    const int64_t m_tiles_64 = (static_cast<int64_t>(M) + 63) / 64;
    const bool bm64_bn32_ok =
        (N % 32 == 0) && (m_tiles_64 * (static_cast<int64_t>(N) / 32) >= 170) && (K >= 256);
    if (bm64_bn32_ok) {
      launch_kernel_cfg<false, 64, 32, 2, 2, 128, false, false>(
          x_ptr, w_ptr, ws_ptr, b_ptr, out_ptr, M, N, K, dev, stream, safe_scales);
    } else {
      launch_b6_bm32();
    }
  }
  return out_bf16;
}

// Benchmark/verification helper to directly invoke an already-instantiated W8A16
// (BM in {8, 32, 64}, BN in {16, 32}) kernel (zero extra cubin instantiations;
// note BM=8 BN=32 and BM=64 BN=32 only instantiate allow_split_k=false).
torch::Tensor mxfp8_w8a16_tc_sm120_ab_cfg(
    const torch::Tensor& x_bf16,
    const torch::Tensor& w_e4m3_u8,
    const torch::Tensor& w_scale_linear_u8,
    torch::Tensor& out_bf16,
    int bm,
    int bn,
    const c10::optional<torch::Tensor>& bias = c10::nullopt,
    bool safe_scales = false,
    bool allow_split_k = true,
    int split_k_override = 0,
    bool use_reg_direct = true,
    bool use_stream_w = true) {
  check_mxfp8_args(
      "mxfp8_w8a16_tc_sm120_ab_cfg", x_bf16, w_e4m3_u8, w_scale_linear_u8, out_bf16, bias);
  TORCH_CHECK(bm == 8 || bm == 32 || bm == 64,
              "mxfp8_w8a16_tc_sm120_ab_cfg: bm must be 8, 32, or 64, got ", bm);
  TORCH_CHECK(bn == 16 || bn == 32,
              "mxfp8_w8a16_tc_sm120_ab_cfg: bn must be 16 or 32, got ", bn);
  TORCH_CHECK(!(bm == 8 && bn == 32 && (allow_split_k || split_k_override > 1)),
              "mxfp8_w8a16_tc_sm120_ab_cfg: BM=8 BN=32 only instantiates allow_split_k=false");
  TORCH_CHECK(!(bm == 64 && bn == 32 && (allow_split_k || split_k_override > 1)),
              "mxfp8_w8a16_tc_sm120_ab_cfg: BM=64 BN=32 only instantiates allow_split_k=false");
  TORCH_CHECK(!allow_split_k ? (split_k_override <= 1) : (split_k_override >= 0 && split_k_override <= 8),
              "mxfp8_w8a16_tc_sm120_ab_cfg: invalid split_k_override=", split_k_override,
              " for allow_split_k=", allow_split_k);
  const int M = static_cast<int>(x_bf16.size(0));
  const int K = static_cast<int>(x_bf16.size(1));
  const int N = static_cast<int>(w_e4m3_u8.size(0));
  TORCH_CHECK(N % bn == 0,
              "mxfp8_w8a16_tc_sm120_ab_cfg: N (", N, ") must be divisible by bn (", bn, ")");
  if (M == 0 || N == 0) return out_bf16;

  const int dev = x_bf16.get_device();
  const c10::cuda::CUDAGuard device_guard(dev);
  const cudaStream_t stream = c10::cuda::getCurrentCUDAStream(dev).stream();
  const __nv_bfloat16* x_ptr = reinterpret_cast<const __nv_bfloat16*>(x_bf16.data_ptr());
  const uint8_t* w_ptr = reinterpret_cast<const uint8_t*>(w_e4m3_u8.data_ptr());
  const uint8_t* ws_ptr = reinterpret_cast<const uint8_t*>(w_scale_linear_u8.data_ptr());
  const __nv_bfloat16* b_ptr = bias.has_value()
      ? reinterpret_cast<const __nv_bfloat16*>(bias->data_ptr())
      : nullptr;
  __nv_bfloat16* out_ptr = reinterpret_cast<__nv_bfloat16*>(out_bf16.data_ptr());

  const int sk_eff = allow_split_k ? split_k_override : 1;
  if (bm == 8) {
    if (bn == 32) {
      launch_kernel_cfg<false, 8, 32, 2, 2, 128, false>(
          x_ptr, w_ptr, ws_ptr, b_ptr, out_ptr, M, N, K, dev, stream,
          safe_scales, /*legacy_v31=*/false, use_reg_direct, use_stream_w, 0);
    } else {
      launch_kernel_cfg<false, 8, 16, 1, 4, 256, true>(
          x_ptr, w_ptr, ws_ptr, b_ptr, out_ptr, M, N, K, dev, stream,
          safe_scales, /*legacy_v31=*/false, use_reg_direct, use_stream_w, sk_eff);
    }
  } else if (bm == 32) {
    if (bn == 32) {
      if (allow_split_k) {
        launch_kernel_cfg<false, 32, 32, 2, 2, 128, true>(
            x_ptr, w_ptr, ws_ptr, b_ptr, out_ptr, M, N, K, dev, stream,
            safe_scales, /*legacy_v31=*/false, true, true, sk_eff);
      } else {
        launch_kernel_cfg<false, 32, 32, 2, 2, 128, false>(
            x_ptr, w_ptr, ws_ptr, b_ptr, out_ptr, M, N, K, dev, stream, safe_scales);
      }
    } else {
      if (allow_split_k) {
        launch_kernel_cfg<false, 32, 16, 1, 4, 128, true>(
            x_ptr, w_ptr, ws_ptr, b_ptr, out_ptr, M, N, K, dev, stream,
            safe_scales, /*legacy_v31=*/false, true, true, sk_eff);
      } else {
        launch_kernel_cfg<false, 32, 16, 1, 4, 128, false>(
            x_ptr, w_ptr, ws_ptr, b_ptr, out_ptr, M, N, K, dev, stream, safe_scales);
      }
    }
  } else {
    if (bn == 32) {
      launch_kernel_cfg<false, 64, 32, 2, 2, 128, false>(
          x_ptr, w_ptr, ws_ptr, b_ptr, out_ptr, M, N, K, dev, stream, safe_scales);
    } else {
      if (allow_split_k) {
        launch_kernel_cfg<false, 64, 16, 1, 4, 128, true>(
            x_ptr, w_ptr, ws_ptr, b_ptr, out_ptr, M, N, K, dev, stream,
            safe_scales, /*legacy_v31=*/false, true, true, sk_eff);
      } else {
        launch_kernel_cfg<false, 64, 16, 1, 4, 128, false>(
            x_ptr, w_ptr, ws_ptr, b_ptr, out_ptr, M, N, K, dev, stream, safe_scales);
      }
    }
  }
  return out_bf16;
}

torch::Tensor mxfp8_w8a8_tc_sm120(
    const torch::Tensor& x_bf16,
    const torch::Tensor& w_e4m3_u8,
    const torch::Tensor& w_scale_linear_u8,
    torch::Tensor& out_bf16,
    const c10::optional<torch::Tensor>& bias) {
  return dispatch_mxfp8_tc<true>(
      "mxfp8_w8a8_tc_sm120", x_bf16, w_e4m3_u8, w_scale_linear_u8, out_bf16, bias);
}

static inline int calc_cert_blocks(int64_t numel) {
  const int64_t vec_work = (numel + 15) >> 4;
  int64_t blocks = (vec_work + 255) / 256;
  if (blocks < 1) blocks = 1;
  if (blocks > 1024) blocks = 1024;
  return static_cast<int>(blocks);
}

bool check_mxfp8_scales_safe(const torch::Tensor& w_scale_linear_u8) {
  TORCH_CHECK(w_scale_linear_u8.is_cuda(),
              "check_mxfp8_scales_safe: scales must be on CUDA");
  TORCH_CHECK(w_scale_linear_u8.element_size() == 1,
              "check_mxfp8_scales_safe: scales must be 1-byte tensor (uint8 / float8_e8m0fnu)");
  const int dev = w_scale_linear_u8.get_device();
  const c10::cuda::CUDAGuard device_guard(dev);
  const cudaStream_t stream = c10::cuda::getCurrentCUDAStream(dev).stream();
  TORCH_CHECK(!is_stream_capturing(stream),
              "check_mxfp8_scales_safe: cannot be called during CUDA graph capture");
  const int64_t numel = w_scale_linear_u8.numel();
  if (numel == 0) return true;
  const torch::Tensor scales_c = w_scale_linear_u8.is_contiguous()
      ? w_scale_linear_u8
      : w_scale_linear_u8.contiguous();
  auto flag = torch::zeros(
      {1}, torch::TensorOptions().dtype(torch::kInt32).device(scales_c.device()));
  const int blocks = calc_cert_blocks(numel);
  check_mxfp8_scales_safe_kernel<<<blocks, 256, 0, stream>>>(
      reinterpret_cast<const uint8_t*>(scales_c.data_ptr()),
      numel,
      flag.data_ptr<int32_t>());
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return flag.item<int32_t>() == 0;
}

bool check_mxfp8_weights_and_scales_safe(
    const torch::Tensor& w_e4m3_u8,
    const torch::Tensor& w_scale_linear_u8) {
  TORCH_CHECK(w_e4m3_u8.is_cuda() && w_scale_linear_u8.is_cuda(),
              "check_mxfp8_weights_and_scales_safe: tensors must be on CUDA");
  const int dev = w_e4m3_u8.get_device();
  TORCH_CHECK(w_scale_linear_u8.get_device() == dev,
              "check_mxfp8_weights_and_scales_safe: tensors must be on the same CUDA device");
  TORCH_CHECK(w_e4m3_u8.element_size() == 1 && w_scale_linear_u8.element_size() == 1,
              "check_mxfp8_weights_and_scales_safe: w and w_scale must be 1-byte tensors "
              "(uint8 / float8_e4m3fn / float8_e8m0fnu)");
  const c10::cuda::CUDAGuard device_guard(dev);
  const cudaStream_t stream = c10::cuda::getCurrentCUDAStream(dev).stream();
  TORCH_CHECK(!is_stream_capturing(stream),
              "check_mxfp8_weights_and_scales_safe: cannot be called during CUDA graph capture");
  const int64_t w_numel = w_e4m3_u8.numel();
  const int64_t s_numel = w_scale_linear_u8.numel();
  if (w_numel == 0 && s_numel == 0) return true;
  const torch::Tensor scales_c = (s_numel > 0 && !w_scale_linear_u8.is_contiguous())
      ? w_scale_linear_u8.contiguous()
      : w_scale_linear_u8;
  const torch::Tensor weights_c = (w_numel > 0 && !w_e4m3_u8.is_contiguous())
      ? w_e4m3_u8.contiguous()
      : w_e4m3_u8;
  auto flag = torch::zeros(
      {1}, torch::TensorOptions().dtype(torch::kInt32).device(w_e4m3_u8.device()));
  if (s_numel > 0) {
    const int s_blocks = calc_cert_blocks(s_numel);
    check_mxfp8_scales_safe_kernel<<<s_blocks, 256, 0, stream>>>(
        reinterpret_cast<const uint8_t*>(scales_c.data_ptr()),
        s_numel,
        flag.data_ptr<int32_t>());
    C10_CUDA_KERNEL_LAUNCH_CHECK();
  }
  if (w_numel > 0) {
    const int w_blocks = calc_cert_blocks(w_numel);
    check_mxfp8_weights_finite_kernel<<<w_blocks, 256, 0, stream>>>(
        reinterpret_cast<const uint8_t*>(weights_c.data_ptr()),
        w_numel,
        flag.data_ptr<int32_t>());
    C10_CUDA_KERNEL_LAUNCH_CHECK();
  }
  return flag.item<int32_t>() == 0;
}

__global__ void probe_sm120_mxfp8_tc_kernel(int* out_flag) {
  if (threadIdx.x == 0 && blockIdx.x == 0) {
    *out_flag = FLAN_SM120_MXFP8_TC_ENABLED;
  }
}

bool has_sm120_mxfp8_tc() {
  const cudaStream_t stream = c10::cuda::getCurrentCUDAStream().stream();
  TORCH_CHECK(!is_stream_capturing(stream),
              "has_sm120_mxfp8_tc: cannot be called during CUDA graph capture");
  static std::mutex probe_mu;
  static int cached[16] = {-1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1};
  int dev = 0;
  if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 16) {
    dev = 0;
  }
  {
    std::lock_guard<std::mutex> lock(probe_mu);
    if (cached[dev] >= 0) {
      return cached[dev] != 0;
    }
  }
  auto flag = torch::zeros({1}, torch::TensorOptions().dtype(torch::kInt32).device(torch::kCUDA));
  probe_sm120_mxfp8_tc_kernel<<<1, 1, 0, stream>>>(flag.data_ptr<int>());
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  const bool ok = flag.item<int>() != 0;
  {
    std::lock_guard<std::mutex> lock(probe_mu);
    cached[dev] = ok ? 1 : 0;
  }
  return ok;
}

}  // namespace flan_mxfp8_tc

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("mxfp8_w8a16_tc_sm120", &flan_mxfp8_tc::mxfp8_w8a16_tc_sm120,
        "SM120 lossless W8A16 MXFP8 swap-AB BF16 Tensor-Core small-M linear "
        "(Wave B11: 256-bit v8.b32 streaming W + reg-direct / XOR-swizzled SMEM-X across "
        "M=1..64+ with zero Split-K on served shapes, kSafeScale, BM=8/16/32/64)",
        py::arg("x_bf16"), py::arg("w_e4m3_u8"), py::arg("w_scale_linear_u8"),
        py::arg("out_bf16"), py::arg("bias") = c10::nullopt,
        py::arg("safe_scales") = false);
  m.def("mxfp8_w8a16_tc_sm120_b10_ref", &flan_mxfp8_tc::mxfp8_w8a16_tc_sm120_b10_ref,
        "Benchmark/exactness A/B reference: pre-Wave-B11 Wave B10 dispatch & kernels",
        py::arg("x_bf16"), py::arg("w_e4m3_u8"), py::arg("w_scale_linear_u8"),
        py::arg("out_bf16"), py::arg("bias") = c10::nullopt,
        py::arg("safe_scales") = false);
  m.def("mxfp8_w8a16_tc_sm120_b9_ref", &flan_mxfp8_tc::mxfp8_w8a16_tc_sm120_b9_ref,
        "Benchmark/exactness A/B reference: pre-Wave-B10 Wave B9 128-bit v4 rd+sw path",
        py::arg("x_bf16"), py::arg("w_e4m3_u8"), py::arg("w_scale_linear_u8"),
        py::arg("out_bf16"), py::arg("bias") = c10::nullopt,
        py::arg("safe_scales") = false);
  m.def("mxfp8_w8a16_tc_sm120_b8_ref", &flan_mxfp8_tc::mxfp8_w8a16_tc_sm120_b8_ref,
        "Benchmark/exactness A/B reference: pre-Wave-B9 Wave B8 SMEM X + __ldg weights path "
        "(identical dispatch to mxfp8_w8a16_tc_sm120)",
        py::arg("x_bf16"), py::arg("w_e4m3_u8"), py::arg("w_scale_linear_u8"),
        py::arg("out_bf16"), py::arg("bias") = c10::nullopt,
        py::arg("safe_scales") = false);
  m.def("mxfp8_w8a16_tc_sm120_b9_ab", &flan_mxfp8_tc::mxfp8_w8a16_tc_sm120_b9_ab,
        "Benchmark/exactness A/B helper: independently toggle Wave B9 use_reg_direct (M<=4) "
        "and use_stream_w (m_tiles==1, M<=8 & M==1 GEMV)",
        py::arg("x_bf16"), py::arg("w_e4m3_u8"), py::arg("w_scale_linear_u8"),
        py::arg("out_bf16"), py::arg("bias") = c10::nullopt,
        py::arg("safe_scales") = false,
        py::arg("use_reg_direct") = true,
        py::arg("use_stream_w") = true);
  m.def("mxfp8_w8a16_tc_sm120_b7_ref", &flan_mxfp8_tc::mxfp8_w8a16_tc_sm120_b7_ref,
        "Benchmark/exactness A/B reference: pre-Astra-1 Wave B7 transposed weight path "
        "(quad_transpose + byte_perm + LDS.32, identical dispatch to mxfp8_w8a16_tc_sm120)",
        py::arg("x_bf16"), py::arg("w_e4m3_u8"), py::arg("w_scale_linear_u8"),
        py::arg("out_bf16"), py::arg("bias") = c10::nullopt,
        py::arg("safe_scales") = false);
  m.def("mxfp8_w8a16_tc_sm120_v31_ref", &flan_mxfp8_tc::mxfp8_w8a16_tc_sm120_v31_ref,
        "Benchmark-only pre-Wave-B6 v3.1 dispatch reference (transposed B7 kernels)",
        py::arg("x_bf16"), py::arg("w_e4m3_u8"), py::arg("w_scale_linear_u8"),
        py::arg("out_bf16"), py::arg("bias") = c10::nullopt);
  m.def("mxfp8_w8a16_tc_sm120_b6_ref", &flan_mxfp8_tc::mxfp8_w8a16_tc_sm120_b6_ref,
        "Benchmark-only Wave B6 dispatch reference (transposed B7 kernels)",
        py::arg("x_bf16"), py::arg("w_e4m3_u8"), py::arg("w_scale_linear_u8"),
        py::arg("out_bf16"), py::arg("bias") = c10::nullopt,
        py::arg("safe_scales") = false);
  m.def("mxfp8_w8a16_tc_sm120_ab_cfg", &flan_mxfp8_tc::mxfp8_w8a16_tc_sm120_ab_cfg,
        "Benchmark/verification helper to directly select W8A16 (bm in {8,32,64}, bn in {16,32}), "
        "optional split_k_override, and Wave B9 toggles (same binary, zero extra kernels)",
        py::arg("x_bf16"), py::arg("w_e4m3_u8"), py::arg("w_scale_linear_u8"),
        py::arg("out_bf16"), py::arg("bm"), py::arg("bn"),
        py::arg("bias") = c10::nullopt, py::arg("safe_scales") = false,
        py::arg("allow_split_k") = true, py::arg("split_k_override") = 0,
        py::arg("use_reg_direct") = true, py::arg("use_stream_w") = true);
  m.def("mxfp8_w8a8_tc_sm120", &flan_mxfp8_tc::mxfp8_w8a8_tc_sm120,
        "SM120 native Blackwell block-scaled MXFP8 W8A8 Tensor-Core small-M linear "
        "with fused in-CTA UE8M0 activation quantization",
        py::arg("x_bf16"), py::arg("w_e4m3_u8"), py::arg("w_scale_linear_u8"),
        py::arg("out_bf16"), py::arg("bias") = c10::nullopt);
  m.def("check_mxfp8_scales_safe", &flan_mxfp8_tc::check_mxfp8_scales_safe,
        "Returns True iff every UE8M0 scale byte is in [10, 142] (safe for safe_scales=True)",
        py::arg("w_scale_linear_u8"));
  m.def("check_mxfp8_weights_and_scales_safe",
        &flan_mxfp8_tc::check_mxfp8_weights_and_scales_safe,
        "Returns True iff every E4M3 weight byte is finite (no 0x7f/0xff NaN) and every "
        "UE8M0 scale byte is in [10, 142] (safe for safe_scales=True)",
        py::arg("w_e4m3_u8"), py::arg("w_scale_linear_u8"));
  m.def("has_sm120_mxfp8_tc", &flan_mxfp8_tc::has_sm120_mxfp8_tc,
        "Returns True if compiled with native sm_120a block-scaled MXFP8 MMA PTX");
}
