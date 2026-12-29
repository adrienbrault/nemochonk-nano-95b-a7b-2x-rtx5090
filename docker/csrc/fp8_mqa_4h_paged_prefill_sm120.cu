// SPDX-License-Identifier: Apache-2.0
// Wave B13 Track 3: Direct Paged FP8 4-Head Indexer Prefill + Short-Context L<=2048 Bypass
// Target: SM120 (RTX 5090, 170 SMs, 1.792 TB/s HBM, 96 MiB L2, sm_120a)
//
// Standalone CUDA C++ extension providing:
//   1. fp8_mqa_logits_4h_paged_fused_topk_sm120(...)
//      - 1-pass streaming fused 4-head FP8 Tensor-Core MQA logits + exact FP32 per-row
//        Top-K reading FP8 keys [64, 128] and FP32 scales [64] DIRECTLY from physical
//        paged KV cache blocks [num_blocks, 64, 132] (contiguous or strided BLHNC)
//        indexed by block_table[req_idx, k_blk] (block_size=64, DCP=1, PCP=1).
//      - Eliminates cp_gather_indexer_k_quant_cache (~1.53 ms/ch @ 1M, ~0.89 ms/ch @ 512K)
//        AND its ~130 MiB transient contiguous K/scale workspace allocation!
//      - Uses silicon-verified BM_Q=32 (256 threads, <= 128 regs, exact 24,576 B SMEM ->
//        2 CTAs/SM = 16 warps/SM) + kPruneDeferMargin=64, normal L2-cached cp.async.cg
//        (NO blanket evict_first so all 24-48 Q-tiles reuse physical K pages via L2!),
//        and 1-iteration-ahead block_table prefetch ring (zero page-table indirection stall).
//      - Supports BOTH single-request long prefill (kMultiReq=false, zero overhead) AND
//        multi-request chunked prefill (kMultiReq=true, arbitrary GPU req_idx[M] with
//        zero host sync and zero extra SMEM!).
//      - Direct paged overflow fixup kernel (fp8_mqa_paged_slab_overflow_fixup_kernel)
//        with adaptive K-split (2..128) + BM_Q=4 3-stage paged cp.async (zero gather alloc!).
//      - 100% mathematically bit-exact FP32 top-K index sets, 0 DtoH syncs, CUDA-graph safe.
//
//   2. fp8_mqa_short_ctx_topk_sm120(...)
//      - Deterministic vectorized int4 GPU filler for decode (1D [B] w/ next_n or 2D
//        [B, next_n]) and short prefill (row_starts / row_ends / max_seqlen_k) when
//        L <= topk: emits [col0, col0+1, ..., col0+L-1, -1, ..., -1] directly on GPU.
//      - Optional GPU-predicated skip_if_long + out_any_long flag (100% CUDA-graph safe,
//        zero host sync).
//
//   - Astra #2 (Wave B13): Single-barrier 3-stage cp.async ring (wait_group<1> + ONE
//     __syncthreads() per 64-token page) + non-transposed ldmatrix.sync.aligned.m8n8.x4.shared.b16
//     K loads (4x fewer SMEM loads per ks), env-gated by FLAN_ML5_INDEXER_4H_PAGED_LDM
//     (default 1; 0 = verified Track 3 baseline) with pybind A/B toggles.
//
// Strict SM120 hygiene:
//   - Compiled with -O3 -std=c++20 -gencode=arch=compute_120a,code=sm_120a -Xptxas=-v
//     (NO --use_fast_math).
//   - 0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads across ALL kernels.

#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <torch/extension.h>

#include <algorithm>
#include <atomic>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <mutex>
#include <type_traits>

namespace flan_fp8_mqa_4h_paged {

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200)
#define FLAN_SM120_FP8_MQA_PAGED_TC_ENABLED 1
#else
#define FLAN_SM120_FP8_MQA_PAGED_TC_ENABLED 0
#endif

static constexpr int kHeads = 4;
static constexpr int kHeadDim = 128;
static constexpr int kCacheRowBytes = kHeadDim + 4;  // 128 B e4m3 K + 4 B fp32 scale
static constexpr int kBlockSize = 64;
static constexpr int64_t kScaleByteOffset =
    static_cast<int64_t>(kBlockSize) * kHeadDim;     // 8,192 B (16-byte aligned!)
static constexpr int kChunkTokens = 64;
static constexpr int kChunkWords = kChunkTokens * (kHeadDim / 4);  // 2048 u32 = 8,192 B
static constexpr int kStages = 3;  // 3 * 8,192 B = 24,576 B (24.00 KiB -> 2 CTAs/SM @ 256T)

static constexpr int kFusedMaxTopK = 2048;
static constexpr int kFusedMaxHeadroom = 2048;  // fits uint16_t free_slot[2048]
static constexpr int kPruneBins9 = 512;
static constexpr int kPruneDeferMargin = 64;    // silicon-verified optimal for BM_Q=32
static constexpr int kSlabPruneThreads = 128;   // 4 warps x 8.3 KiB SMEM -> 12 CTAs/SM = 1 wave!
static constexpr int kFixupThreads = 128;
static constexpr int kFixupMaxKSplits = 128;
static constexpr int kPruneSmemCandCap = 1536;
static constexpr uint32_t kZeroBin9 = 256u;

// ============================================================================
// Device primitives: L2-cached cp.async.cg (NO evict_first!) + SM120 FP8 MMA
// ============================================================================
__device__ __forceinline__ void cp_async_cg_16_pred(
    void* smem_dst, const void* gmem_src, bool pred) {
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
  uint4* dst = reinterpret_cast<uint4*>(smem_dst);
  *dst = pred ? __ldg(reinterpret_cast<const uint4*>(gmem_src))
              : make_uint4(0u, 0u, 0u, 0u);
#endif
}

__device__ __forceinline__ void cp_async_commit_group() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  asm volatile("cp.async.commit_group;\n" ::: "memory");
#endif
}

template <int kN>
__device__ __forceinline__ void cp_async_wait_group() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  asm volatile("cp.async.wait_group %0;\n" :: "n"(kN) : "memory");
#endif
}

__device__ __forceinline__ void cp_async_wait_all() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  asm volatile("cp.async.wait_group 0;\n" ::: "memory");
#endif
}

// SM120 FP8 E4M3 Tensor-Core MMA:
//   D[16, 8] = A[16, 32] @ B[8, 32]^T + C[16, 8]
__device__ __forceinline__ void mma_m16n8k32_fp8_e4m3(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1) {
#if FLAN_SM120_FP8_MQA_PAGED_TC_ENABLED
  asm volatile(
      "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
      "{%0, %1, %2, %3}, "
      "{%4, %5, %6, %7}, "
      "{%8, %9}, "
      "{%0, %1, %2, %3};\n"
      : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
        "r"(b0), "r"(b1));
#else
  const int lane = threadIdx.x & 31;
  const int t0 = lane & 3;

  auto unpack_e4m3x4 = [](uint32_t w, float out[4]) {
    const __half2 h0 = __half2(__nv_cvt_fp8x2_to_halfraw2(
        static_cast<__nv_fp8x2_storage_t>(w & 0xFFFFu), __NV_E4M3));
    const __half2 h1 = __half2(__nv_cvt_fp8x2_to_halfraw2(
        static_cast<__nv_fp8x2_storage_t>(w >> 16), __NV_E4M3));
    const float2 f0 = __half22float2(h0);
    const float2 f1 = __half22float2(h1);
    out[0] = f0.x;
    out[1] = f0.y;
    out[2] = f1.x;
    out[3] = f1.y;
  };

  float A0[4], A1[4], A2[4], A3[4];
  unpack_e4m3x4(a0, A0);
  unpack_e4m3x4(a1, A1);
  unpack_e4m3x4(a2, A2);
  unpack_e4m3x4(a3, A3);

  #pragma unroll
  for (int col = 0; col < 8; ++col) {
    const uint32_t b0_c = __shfl_sync(0xFFFFFFFFu, b0, col * 4 + t0);
    const uint32_t b1_c = __shfl_sync(0xFFFFFFFFu, b1, col * 4 + t0);
    float B0[4], B1[4];
    unpack_e4m3x4(b0_c, B0);
    unpack_e4m3x4(b1_c, B1);
    float s_lo = 0.0f;
    float s_hi = 0.0f;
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
        d0 += s_lo;
        d2 += s_hi;
      } else {
        d1 += s_lo;
        d3 += s_hi;
      }
    }
  }
#endif
}

// 256-thread cooperative 64-token (8,192 B) XOR-swizzled physical K-page load.
// Normal L2-cached cp.async.cg (NO evict_first!): 24-48 Q-tile CTAs reuse the
// exact same physical K pages through RTX 5090's 96 MiB L2!
__device__ __forceinline__ void issue_load_k64_paged_swizzled_256(
    uint32_t* smem_k_stage,
    const uint8_t* __restrict__ gmem_blk_base,
    bool valid_blk,
    int tid) {
  uint4* smem_v4 = reinterpret_cast<uint4*>(smem_k_stage);
  #pragma unroll
  for (int i = 0; i < 2; ++i) {
    const int vec_idx = (i << 8) | tid;  // 0..511
    const int r = vec_idx >> 3;          // 0..63
    const int c = vec_idx & 7;           // 0..7
    const int c_swiz = c ^ (r & 7);
    const void* src = valid_blk
                          ? static_cast<const void*>(
                                gmem_blk_base + (static_cast<int64_t>(vec_idx) << 4))
                          : static_cast<const void*>(gmem_blk_base);
    cp_async_cg_16_pred(&smem_v4[(r << 3) | c_swiz], src, valid_blk);
  }
}

// 128-thread cooperative 64-token (8,192 B) XOR-swizzled physical K-page load
// (used in BM_Q=4 overflow fixup kernel; also normal L2-cached, NO evict_first!).
__device__ __forceinline__ void issue_load_k64_paged_swizzled_128(
    uint32_t* smem_k_stage,
    const uint8_t* __restrict__ gmem_blk_base,
    bool valid_blk,
    int tid) {
  uint4* smem_v4 = reinterpret_cast<uint4*>(smem_k_stage);
  #pragma unroll
  for (int i = 0; i < 4; ++i) {
    const int vec_idx = (i << 7) | tid;  // 0..511
    const int r = vec_idx >> 3;          // 0..63
    const int c = vec_idx & 7;           // 0..7
    const int c_swiz = c ^ (r & 7);
    const void* src = valid_blk
                          ? static_cast<const void*>(
                                gmem_blk_base + (static_cast<int64_t>(vec_idx) << 4))
                          : static_cast<const void*>(gmem_blk_base);
    cp_async_cg_16_pred(&smem_v4[(r << 3) | c_swiz], src, valid_blk);
  }
}

// Non-transposed ldmatrix.x4 (treats FP8 pairs as raw b16 elements, 16B per 8x8 row).
// Each thread T in 0..31 supplies one 16B-aligned SMEM row address:
//   T in 0..7   -> Matrix 0 (b0_a), T in 8..15  -> Matrix 1 (b1_a),
//   T in 16..23 -> Matrix 2 (b0_b), T in 24..31 -> Matrix 3 (b1_b).
// Zero bank conflicts under XOR swizzle c_swiz = c ^ (r & 7).
__device__ __forceinline__ void ldmatrix_x4_b16_addr(
    uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3,
    uint32_t smem_addr) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
  asm volatile(
      "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
      : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
      : "r"(smem_addr));
#else
  (void)smem_addr;
  r0 = r1 = r2 = r3 = 0u;
#endif
}

// Vectorized 16B-aligned float2 k_scales + 6-shuffle bit-exact 4-head reduce-scatter
// MMA compute (100% IEEE-754 bit-for-bit identical to fp8_mqa_logits_4h_sm120.cu!).
// Every valid physical page has all 64 scales contiguous & 16B-aligned at blk_ptr+8192.
// Precondition when kUseLdm == true: smem_k_stage is 128-byte aligned and r_base is 16-aligned.
template <bool kUseLdm = false>
__device__ __forceinline__ void warp_compute_16k_4h_paged_f2(
    const uint32_t* smem_k_stage,
    int r_base,
    const float* __restrict__ scale_ptr,  // nullptr iff !valid_blk
    const uint32_t (&q_a0)[4],
    const uint32_t (&q_a1)[4],
    const uint32_t (&q_a2)[4],
    const uint32_t (&q_a3)[4],
    float w_lo,
    float w_hi,
    int g,
    int t0,
    float& out_v0,
    float& out_v1) {
  const int idx_a0 = r_base + (t0 << 1);
  const int idx_b0 = r_base + 8 + (t0 << 1);
  float2 sa = make_float2(0.0f, 0.0f);
  float2 sb = make_float2(0.0f, 0.0f);
  if (scale_ptr != nullptr) {
    sa = __ldg(reinterpret_cast<const float2*>(scale_ptr + idx_a0));
    sb = __ldg(reinterpret_cast<const float2*>(scale_ptr + idx_b0));
  }

  float d0_a = 0.0f, d1_a = 0.0f, d2_a = 0.0f, d3_a = 0.0f;
  float d0_b = 0.0f, d1_b = 0.0f, d2_b = 0.0f, d3_b = 0.0f;

  if constexpr (kUseLdm) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int m_id = lane >> 3;  // 0..3 -> {b0_a, b1_a, b0_b, b1_b}
    const int r_in = lane & 7;   // 0..7 -> row inside 8-token half (r & 7 == r_in)
    const uint32_t stage_base =
        static_cast<uint32_t>(__cvta_generic_to_shared(smem_k_stage));
    // smem_k is alignas(128) and each stage is 8192 B, so bits 6:0 of stage_base
    // are 0 and r_base << 7 has bits 10:0 == 0. XORing lane_base_addr with (ks << 5)
    // yields exact c_swiz = ((ks << 1) | (m_id & 1)) ^ r_in while letting ptxas fold
    // constant +r_base_bytes into LDSM [Reg + imm]!
    const uint32_t lane_base_addr =
        stage_base +
        static_cast<uint32_t>(((((m_id & 2) << 2) + r_in) << 7) |
                              (((m_id & 1) ^ r_in) << 4));
    const uint32_t r_base_bytes = static_cast<uint32_t>(r_base << 7);

    #pragma unroll
    for (int ks = 0; ks < 4; ++ks) {
      uint32_t b0_a, b1_a, b0_b, b1_b;
      ldmatrix_x4_b16_addr(
          b0_a, b1_a, b0_b, b1_b,
          (lane_base_addr ^ static_cast<uint32_t>(ks << 5)) + r_base_bytes);
      mma_m16n8k32_fp8_e4m3(d0_a, d1_a, d2_a, d3_a,
                            q_a0[ks], q_a1[ks], q_a2[ks], q_a3[ks],
                            b0_a, b1_a);
      mma_m16n8k32_fp8_e4m3(d0_b, d1_b, d2_b, d3_b,
                            q_a0[ks], q_a1[ks], q_a2[ks], q_a3[ks],
                            b0_b, b1_b);
    }
#else
    const int row_a_off = (r_base + g) << 5;
    const int row_b_off = (r_base + 8 + g) << 5;

    #pragma unroll
    for (int ks = 0; ks < 4; ++ks) {
      const int c0_swiz = ((ks << 1) ^ g) << 2;
      const int c1_swiz = (((ks << 1) | 1) ^ g) << 2;
      const uint32_t b0_a = smem_k_stage[row_a_off | c0_swiz | t0];
      const uint32_t b1_a = smem_k_stage[row_a_off | c1_swiz | t0];
      const uint32_t b0_b = smem_k_stage[row_b_off | c0_swiz | t0];
      const uint32_t b1_b = smem_k_stage[row_b_off | c1_swiz | t0];
      mma_m16n8k32_fp8_e4m3(d0_a, d1_a, d2_a, d3_a,
                            q_a0[ks], q_a1[ks], q_a2[ks], q_a3[ks],
                            b0_a, b1_a);
      mma_m16n8k32_fp8_e4m3(d0_b, d1_b, d2_b, d3_b,
                            q_a0[ks], q_a1[ks], q_a2[ks], q_a3[ks],
                            b0_b, b1_b);
    }
#endif
  } else {
    const int row_a_off = (r_base + g) << 5;
    const int row_b_off = (r_base + 8 + g) << 5;

    #pragma unroll
    for (int ks = 0; ks < 4; ++ks) {
      const int c0_swiz = ((ks << 1) ^ g) << 2;
      const int c1_swiz = (((ks << 1) | 1) ^ g) << 2;
      const uint32_t b0_a = smem_k_stage[row_a_off | c0_swiz | t0];
      const uint32_t b1_a = smem_k_stage[row_a_off | c1_swiz | t0];
      const uint32_t b0_b = smem_k_stage[row_b_off | c0_swiz | t0];
      const uint32_t b1_b = smem_k_stage[row_b_off | c1_swiz | t0];
      mma_m16n8k32_fp8_e4m3(d0_a, d1_a, d2_a, d3_a,
                            q_a0[ks], q_a1[ks], q_a2[ks], q_a3[ks],
                            b0_a, b1_a);
      mma_m16n8k32_fp8_e4m3(d0_b, d1_b, d2_b, d3_b,
                            q_a0[ks], q_a1[ks], q_a2[ks], q_a3[ks],
                            b0_b, b1_b);
    }
  }

  const float v0_a = w_lo * fmaxf(0.0f, d0_a * sa.x);
  const float v1_a = w_lo * fmaxf(0.0f, d1_a * sa.y);
  const float v0_b = w_lo * fmaxf(0.0f, d0_b * sb.x);
  const float v1_b = w_lo * fmaxf(0.0f, d1_b * sb.y);
  const float v2_a = w_hi * fmaxf(0.0f, d2_a * sa.x);
  const float v3_a = w_hi * fmaxf(0.0f, d3_a * sa.y);
  const float v2_b = w_hi * fmaxf(0.0f, d2_b * sb.x);
  const float v3_b = w_hi * fmaxf(0.0f, d3_b * sb.y);

  // 2-step bit-exact 4-head reduce-scatter: exact (h0+h1)+(h2+h3)
  const bool odd = (g & 1) != 0;
  float k0 = odd ? v0_b : v0_a;
  float k1 = odd ? v1_b : v1_a;
  float k2 = odd ? v2_b : v2_a;
  float k3 = odd ? v3_b : v3_a;
  const float s0 = odd ? v0_a : v0_b;
  const float s1 = odd ? v1_a : v1_b;
  const float s2 = odd ? v2_a : v2_b;
  const float s3 = odd ? v3_a : v3_b;

  k0 += __shfl_xor_sync(0xFFFFFFFFu, s0, 4);
  k1 += __shfl_xor_sync(0xFFFFFFFFu, s1, 4);
  k2 += __shfl_xor_sync(0xFFFFFFFFu, s2, 4);
  k3 += __shfl_xor_sync(0xFFFFFFFFu, s3, 4);

  const bool hi = (g & 2) != 0;
  const float m0 = hi ? k2 : k0;
  const float m1 = hi ? k3 : k1;
  const float t_s0 = hi ? k0 : k2;
  const float t_s1 = hi ? k1 : k3;

  out_v0 = m0 + __shfl_xor_sync(0xFFFFFFFFu, t_s0, 8);
  out_v1 = m1 + __shfl_xor_sync(0xFFFFFFFFu, t_s1, 8);
}

// ============================================================================
// Runtime A/B Mode Switch: FLAN_ML5_INDEXER_4H_PAGED_LDM
//   - 1 (default): Astra #2 single-barrier 3-stage cp.async ring + ldmatrix.x4 K loads
//   - 0          : Verified Track 3 baseline (2-barrier 3-stage ring + scalar LDS.32)
// Zero per-call std::getenv overhead on hot path; reloadable via pybind for A/B tests.
// ============================================================================
static constexpr int kDefaultPagedLdmMode = 1;
static std::atomic<int> g_paged_ldm_mode{-1};

static inline int parse_paged_ldm_env() {
  const char* env = std::getenv("FLAN_ML5_INDEXER_4H_PAGED_LDM");
  if (env == nullptr || env[0] == '\0') return kDefaultPagedLdmMode;
  char* endptr = nullptr;
  const long v = std::strtol(env, &endptr, 10);
  if (endptr == env || *endptr != '\0') return kDefaultPagedLdmMode;
  return (v == 0) ? 0 : 1;
}

static inline int get_paged_ldm_mode() {
  int m = g_paged_ldm_mode.load(std::memory_order_relaxed);
  if (m < 0) {
    const int parsed = parse_paged_ldm_env();
    int expected = -1;
    if (g_paged_ldm_mode.compare_exchange_strong(
            expected, parsed, std::memory_order_relaxed, std::memory_order_relaxed)) {
      return parsed;
    }
    return expected;
  }
  return m;
}

static inline void set_paged_ldm_mode(int mode) {
  TORCH_CHECK(
      mode == 0 || mode == 1,
      "set_paged_ldm_mode: mode must be 0 (Track 3 baseline) or 1 (Astra #2 1-barrier + ldmatrix.x4), got ",
      mode);
  g_paged_ldm_mode.store(mode, std::memory_order_relaxed);
}

static inline int reload_paged_indexer_env() {
  g_paged_ldm_mode.store(-1, std::memory_order_relaxed);
  return get_paged_ldm_mode();
}

// ============================================================================
// Exact FP32 Histogram + Bitonic + Dynamic-Shift Radix Prune Primitives
// ============================================================================
static int get_paged_indexer_prune_defer_margin() {
  const char* env = std::getenv("FLAN_ML5_INDEXER_PRUNE_DEFER_MARGIN");
  if (env != nullptr && env[0] != '\0') {
    char* endptr = nullptr;
    const long v = std::strtol(env, &endptr, 10);
    if (endptr != env && *endptr == '\0' && v >= 0) {
      return (v > kFusedMaxHeadroom) ? kFusedMaxHeadroom : static_cast<int>(v);
    }
  }
  return kPruneDeferMargin;
}

__host__ __device__ __forceinline__ int fused_clamp_defer_lim(
    int topk, int cap, int req_defer) {
  const int spare = cap - topk;
  if (spare < 256 || req_defer <= 0) return 0;
  const int max_by_half = spare >> 1;
  const int max_by_fixup = spare - 256;
  const int max_safe = (max_by_half < max_by_fixup) ? max_by_half : max_by_fixup;
  if (max_safe <= 0) return 0;
  return (req_defer < max_safe) ? req_defer : max_safe;
}

__host__ __device__ __forceinline__ int fused_tail_off(int topk, int defer_lim) {
  return (topk + defer_lim + 3) & ~3;
}

__device__ __forceinline__ uint32_t fused_lanemask_lt() {
  uint32_t m;
  asm("mov.u32 %0, %%lanemask_lt;" : "=r"(m));
  return m;
}

__device__ __forceinline__ uint32_t fused_float_to_ordered_u32(float f) {
  uint32_t u = __float_as_uint(f);
  const bool is_nan = (u & 0x7FFFFFFFu) > 0x7F800000u;
  u = (u == 0x80000000u) ? 0u : u;
  const uint32_t mask =
      static_cast<uint32_t>(static_cast<int32_t>(u) >> 31) | 0x80000000u;
  return is_nan ? 0u : (u ^ mask);
}

__device__ __forceinline__ float fused_ordered_u32_to_float(uint32_t ord) {
  const uint32_t mask = (ord & 0x80000000u) ? 0x80000000u : 0xFFFFFFFFu;
  return __uint_as_float(ord ^ mask);
}

__device__ __forceinline__ uint32_t fused_half_bits_to_ordered_u16(uint32_t h) {
  const bool is_nan = (h & 0x7FFFu) > 0x7C00u;
  h = (h == 0x8000u) ? 0u : h;
  const uint32_t mask = (h & 0x8000u) ? 0xFFFFu : 0x8000u;
  return is_nan ? 0u : (h ^ mask);
}

__device__ __forceinline__ uint32_t fused_float_to_bin9(float f) {
  uint16_t h;
  asm("cvt.rn.f16.f32 %0, %1;" : "=h"(h) : "f"(f));
  return fused_half_bits_to_ordered_u16(static_cast<uint32_t>(h)) >> 7;
}

__device__ __forceinline__ void fused_float2_to_bin9(
    float f0, float f1, uint32_t& b0, uint32_t& b1) {
  uint32_t packed;
  asm("cvt.rn.f16x2.f32 %0, %2, %1;" : "=r"(packed) : "f"(f0), "f"(f1));
  b0 = fused_half_bits_to_ordered_u16(packed & 0xFFFFu) >> 7;
  b1 = fused_half_bits_to_ordered_u16(packed >> 16) >> 7;
}

struct FusedPruneSmem9 {
  union {
    alignas(16) uint32_t hist9[4][kPruneBins9];  // 8,192 B (4-way private/warp)
    struct {
      alignas(16) uint32_t hist256[2][256];      // 2,048 B (2-way replicated 8-bit)
      uint32_t cand_u32[kPruneSmemCandCap];      // 6,144 B (piv9 exact u32 keys <= 1536)
    } ref;
    uint16_t free_slot[kFusedMaxHeadroom];       // 4,096 B (in-place compaction <= 2048)
  } u;
  volatile uint32_t warp_buf[16];                // 64 B
  uint32_t drop_cnt;
  uint32_t prom_cnt;
  uint32_t eq_taken;
  uint32_t cand_cnt;
  volatile uint32_t pivot_bin;
  volatile uint32_t gt_count;
  volatile uint32_t eq_count;
};

template <int kThreads>
__device__ __forceinline__ uint32_t fused_block_reduce_min_u32(
    uint32_t val,
    volatile uint32_t* warp_buf,
    int lane,
    int warp_id) {
  constexpr int kWarps = kThreads / 32;
  #pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    val = min(val, __shfl_down_sync(0xFFFFFFFFu, val, off));
  }
  if (lane == 0) warp_buf[warp_id] = val;
  __syncthreads();
  if (warp_id == 0) {
    uint32_t v = (lane < kWarps) ? warp_buf[lane] : 0xFFFFFFFFu;
    #pragma unroll
    for (int off = kWarps / 2; off > 0; off >>= 1) {
      v = min(v, __shfl_down_sync(0xFFFFFFFFu, v, off));
    }
    if (lane == 0) warp_buf[0] = v;
  }
  __syncthreads();
  const uint32_t res = warp_buf[0];
  __syncthreads();
  return res;
}

template <int kThreads>
__device__ __forceinline__ void fused_block_reduce_minmax_u32(
    uint32_t vmin,
    uint32_t vmax,
    volatile uint32_t* warp_buf,
    int lane,
    int warp_id,
    uint32_t& out_min,
    uint32_t& out_max) {
  constexpr int kWarps = kThreads / 32;
  #pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    vmin = min(vmin, __shfl_down_sync(0xFFFFFFFFu, vmin, off));
    vmax = max(vmax, __shfl_down_sync(0xFFFFFFFFu, vmax, off));
  }
  if (lane == 0) {
    warp_buf[warp_id] = vmin;
    warp_buf[8 + warp_id] = vmax;
  }
  __syncthreads();
  if (warp_id == 0) {
    uint32_t lo = (lane < kWarps) ? warp_buf[lane] : 0xFFFFFFFFu;
    uint32_t hi = (lane < kWarps) ? warp_buf[8 + lane] : 0u;
    #pragma unroll
    for (int off = kWarps / 2; off > 0; off >>= 1) {
      lo = min(lo, __shfl_down_sync(0xFFFFFFFFu, lo, off));
      hi = max(hi, __shfl_down_sync(0xFFFFFFFFu, hi, off));
    }
    if (lane == 0) {
      warp_buf[0] = lo;
      warp_buf[8] = hi;
    }
  }
  __syncthreads();
  out_min = warp_buf[0];
  out_max = warp_buf[8];
  __syncthreads();
}

__device__ __forceinline__ void fused_warp_bitonic_select_le32(
    const uint32_t* cand_u32,
    uint32_t eq_cnt,
    uint32_t rem,
    int lane,
    uint32_t& out_cutoff,
    uint32_t& out_new_rem,
    uint32_t& out_exact) {
  uint32_t v = (static_cast<uint32_t>(lane) < eq_cnt) ? cand_u32[lane] : 0u;
  #pragma unroll
  for (int k = 2; k <= 32; k <<= 1) {
    const bool dir = ((lane & k) == 0);
    #pragma unroll
    for (int j = k >> 1; j > 0; j >>= 1) {
      const uint32_t other = __shfl_xor_sync(0xFFFFFFFFu, v, j);
      const bool take_max = ((lane & j) == 0) ? dir : !dir;
      v = take_max ? max(v, other) : min(v, other);
    }
  }
  const uint32_t cutoff = __shfl_sync(0xFFFFFFFFu, v, static_cast<int>(rem - 1u));
  const bool valid = (static_cast<uint32_t>(lane) < eq_cnt);
  const uint32_t gt =
      static_cast<uint32_t>(__popc(__ballot_sync(0xFFFFFFFFu, valid && v > cutoff)));
  const uint32_t eq =
      static_cast<uint32_t>(__popc(__ballot_sync(0xFFFFFFFFu, valid && v == cutoff)));
  const uint32_t new_rem = rem - gt;
  out_cutoff = cutoff;
  out_new_rem = new_rem;
  out_exact = (new_rem == eq) ? 1u : 0u;
}

template <int kThreads>
__device__ __forceinline__ void fused_find_pivot_bin9(
    const uint32_t (*s_hist)[kPruneBins9],
    volatile uint32_t* s_warp_buf,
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
  constexpr int kWarps = kThreads / 32;
  constexpr int kPerThread = kPruneBins9 / kThreads;
  const int b_hi = (kPruneBins9 - 1) - tid * kPerThread;

  uint32_t tsum = 0u;
  #pragma unroll
  for (int k = 0; k < kPerThread; ++k) {
    const int b = b_hi - k;
    tsum += s_hist[0][b] + s_hist[1][b ^ 7] + s_hist[2][b ^ 13] + s_hist[3][b ^ 19];
  }
  uint32_t winc = tsum;
  #pragma unroll
  for (int off = 1; off < 32; off <<= 1) {
    const uint32_t n = __shfl_up_sync(0xFFFFFFFFu, winc, off);
    if (lane >= off) winc += n;
  }
  const uint32_t wexc = winc - tsum;
  if (lane == 31) s_warp_buf[warp_id] = winc;
  if (tid == 0) {
    *s_pivot_bin = 0u;
    *s_gt_count = 0u;
    *s_eq_count = 0u;
  }
  __syncthreads();

  if (warp_id == 0) {
    uint32_t v = (lane < kWarps) ? s_warp_buf[lane] : 0u;
    const uint32_t orig = v;
    #pragma unroll
    for (int off = 1; off < kWarps; off <<= 1) {
      const uint32_t n = __shfl_up_sync(0xFFFFFFFFu, v, off);
      if (lane >= off) v += n;
    }
    if (lane < kWarps) s_warp_buf[lane] = v - orig;
  }
  __syncthreads();

  const uint32_t base = s_warp_buf[warp_id] + wexc;
  if (base < rem && rem <= base + tsum) {
    uint32_t acc = base;
    #pragma unroll
    for (int k = 0; k < kPerThread; ++k) {
      const int b = b_hi - k;
      const uint32_t c =
          s_hist[0][b] + s_hist[1][b ^ 7] + s_hist[2][b ^ 13] + s_hist[3][b ^ 19];
      if (acc < rem && rem <= acc + c) {
        *s_pivot_bin = static_cast<uint32_t>(b);
        *s_gt_count = acc;
        *s_eq_count = c;
        break;
      }
      acc += c;
    }
  }
  __syncthreads();

  out_pivot = *s_pivot_bin;
  out_gt = *s_gt_count;
  out_eq = *s_eq_count;
  __syncthreads();
}

template <int kThreads>
__device__ __forceinline__ void fused_find_pivot_256_2way(
    const uint32_t (*s_hist)[256],
    volatile uint32_t* s_warp_buf,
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
  constexpr int kWarps = kThreads / 32;
  constexpr int kPerThread = 256 / kThreads;
  const int b_hi = 255 - tid * kPerThread;

  uint32_t tsum = 0u;
  #pragma unroll
  for (int k = 0; k < kPerThread; ++k) {
    const int b = b_hi - k;
    tsum += s_hist[0][b] + s_hist[1][b];
  }
  uint32_t winc = tsum;
  #pragma unroll
  for (int off = 1; off < 32; off <<= 1) {
    const uint32_t n = __shfl_up_sync(0xFFFFFFFFu, winc, off);
    if (lane >= off) winc += n;
  }
  const uint32_t wexc = winc - tsum;
  if (lane == 31) s_warp_buf[warp_id] = winc;
  if (tid == 0) {
    *s_pivot_bin = 0u;
    *s_gt_count = 0u;
    *s_eq_count = 0u;
  }
  __syncthreads();

  if (warp_id == 0) {
    uint32_t v = (lane < kWarps) ? s_warp_buf[lane] : 0u;
    const uint32_t orig = v;
    #pragma unroll
    for (int off = 1; off < kWarps; off <<= 1) {
      const uint32_t n = __shfl_up_sync(0xFFFFFFFFu, v, off);
      if (lane >= off) v += n;
    }
    if (lane < kWarps) s_warp_buf[lane] = v - orig;
  }
  __syncthreads();

  const uint32_t base = s_warp_buf[warp_id] + wexc;
  if (base < rem && rem <= base + tsum) {
    uint32_t acc = base;
    #pragma unroll
    for (int k = 0; k < kPerThread; ++k) {
      const int b = b_hi - k;
      const uint32_t c = s_hist[0][b] + s_hist[1][b];
      if (acc < rem && rem <= acc + c) {
        *s_pivot_bin = static_cast<uint32_t>(b);
        *s_gt_count = acc;
        *s_eq_count = c;
        break;
      }
      acc += c;
    }
  }
  __syncthreads();

  out_pivot = *s_pivot_bin;
  out_gt = *s_gt_count;
  out_eq = *s_eq_count;
  __syncthreads();
}

template <int kThreads>
__device__ __forceinline__ void fused_hist9_accumulate_seg(
    uint32_t* my_h,
    uint32_t xor_k,
    const float* __restrict__ ptr,
    int seg_n,
    int tid,
    int lane) {
  const int vec_n = seg_n >> 2;
  const float4* __restrict__ vp = reinterpret_cast<const float4*>(ptr);
  uint32_t zero_cnt = 0u;
  #pragma unroll 1
  for (int vi = tid; vi < vec_n; vi += kThreads) {
    const float4 v = vp[vi];
    const uint32_t any_nz =
        ((__float_as_uint(v.x) | __float_as_uint(v.y) |
          __float_as_uint(v.z) | __float_as_uint(v.w)) << 1);
    if (any_nz == 0u) {
      zero_cnt += 4u;
    } else {
      uint32_t b0, b1, b2, b3;
      fused_float2_to_bin9(v.x, v.y, b0, b1);
      fused_float2_to_bin9(v.z, v.w, b2, b3);
      atomicAdd(&my_h[b0 ^ xor_k], 1u);
      atomicAdd(&my_h[b1 ^ xor_k], 1u);
      atomicAdd(&my_h[b2 ^ xor_k], 1u);
      atomicAdd(&my_h[b3 ^ xor_k], 1u);
    }
  }
  const int tail_start = vec_n << 2;
  if (tid < (seg_n - tail_start)) {
    const float fv = ptr[tail_start + tid];
    if ((__float_as_uint(fv) << 1) == 0u) {
      zero_cnt += 1u;
    } else {
      atomicAdd(&my_h[fused_float_to_bin9(fv) ^ xor_k], 1u);
    }
  }
  #pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    zero_cnt += __shfl_down_sync(0xFFFFFFFFu, zero_cnt, off);
  }
  if (lane == 0 && zero_cnt > 0u) {
    atomicAdd(&my_h[kZeroBin9 ^ xor_k], zero_cnt);
  }
}

template <int kThreads>
__device__ __forceinline__ uint32_t block_prune_vbuf_inplace(
    FusedPruneSmem9& s,
    float* __restrict__ v0,
    int32_t* __restrict__ c0,
    float* __restrict__ v1,
    int32_t* __restrict__ c1,
    int len0,
    int n,
    int topk,
    int tid,
    int lane,
    int warp_id,
    uint32_t lane_lt_mask) {
  auto read_v = [&](int i) -> float {
    return (i < len0) ? v0[i] : v1[i - len0];
  };
  auto read_c = [&](int i) -> int32_t {
    return (i < len0) ? c0[i] : c1[i - len0];
  };
  auto write_vc = [&](int i, float fv, int32_t col) {
    if (i < len0) {
      v0[i] = fv;
      c0[i] = col;
    } else {
      v1[i - len0] = fv;
      c1[i - len0] = col;
    }
  };

  uint4* h4 = reinterpret_cast<uint4*>(&s.u.hist9[0][0]);
  #pragma unroll
  for (int b = tid; b < (4 * kPruneBins9) / 4; b += kThreads) {
    h4[b] = make_uint4(0u, 0u, 0u, 0u);
  }
  __syncthreads();

  const int rep = warp_id & 3;
  uint32_t* my_h = &s.u.hist9[rep][0];
  const uint32_t xor_k =
      (rep == 0) ? 0u : ((rep == 1) ? 7u : ((rep == 2) ? 13u : 19u));

  const int n_seg0 = (n < len0) ? n : len0;
  fused_hist9_accumulate_seg<kThreads>(my_h, xor_k, v0, n_seg0, tid, lane);
  if (n > len0) {
    fused_hist9_accumulate_seg<kThreads>(my_h, xor_k, v1, n - len0, tid, lane);
  }
  __syncthreads();

  uint32_t piv9 = 0u, gt9 = 0u, eq9 = 0u;
  fused_find_pivot_bin9<kThreads>(
      s.u.hist9, s.warp_buf, static_cast<uint32_t>(topk), tid, lane, warp_id,
      &s.pivot_bin, &s.gt_count, &s.eq_count, piv9, gt9, eq9);

  uint32_t rem = static_cast<uint32_t>(topk) - gt9;
  const bool exact_bin9 = (rem == eq9);
  bool exact_u32 = false;
  uint32_t cutoff_u32 = 0u;

  if (!exact_bin9) {
    uint32_t local_min = 0xFFFFFFFFu;
    uint32_t local_max = 0u;
    const bool use_smem_cand = (eq9 <= static_cast<uint32_t>(kPruneSmemCandCap));
    if (use_smem_cand) {
      if (tid == 0) s.cand_cnt = 0u;
      __syncthreads();
    }
    if (len0 >= n) {
      const int n4 = n >> 2;
      const float4* __restrict__ v0_4 = reinterpret_cast<const float4*>(v0);
      const int n4_iters = (n4 + kThreads - 1) / kThreads;
      #pragma unroll 1
      for (int it = 0; it < n4_iters; ++it) {
        const int vi = it * kThreads + tid;
        const bool valid = (vi < n4);
        float4 fv = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        uint32_t b0 = 0xFFFFFFFFu, b1 = 0xFFFFFFFFu, b2 = 0xFFFFFFFFu, b3 = 0xFFFFFFFFu;
        if (valid) {
          fv = v0_4[vi];
          fused_float2_to_bin9(fv.x, fv.y, b0, b1);
          fused_float2_to_bin9(fv.z, fv.w, b2, b3);
        }
        const bool h0 = valid && (b0 == piv9);
        const bool h1 = valid && (b1 == piv9);
        const bool h2 = valid && (b2 == piv9);
        const bool h3 = valid && (b3 == piv9);
        if (__any_sync(0xFFFFFFFFu, (h0 | h1) | (h2 | h3))) {
          uint32_t k0 = 0u, k1 = 0u, k2 = 0u, k3 = 0u;
          if (h0) {
            k0 = fused_float_to_ordered_u32(fv.x);
            local_min = min(local_min, k0);
            local_max = max(local_max, k0);
          }
          if (h1) {
            k1 = fused_float_to_ordered_u32(fv.y);
            local_min = min(local_min, k1);
            local_max = max(local_max, k1);
          }
          if (h2) {
            k2 = fused_float_to_ordered_u32(fv.z);
            local_min = min(local_min, k2);
            local_max = max(local_max, k2);
          }
          if (h3) {
            k3 = fused_float_to_ordered_u32(fv.w);
            local_min = min(local_min, k3);
            local_max = max(local_max, k3);
          }
          if (use_smem_cand) {
            const uint32_t m0 = __ballot_sync(0xFFFFFFFFu, h0);
            const uint32_t m1 = __ballot_sync(0xFFFFFFFFu, h1);
            const uint32_t m2 = __ballot_sync(0xFFFFFFFFu, h2);
            const uint32_t m3 = __ballot_sync(0xFFFFFFFFu, h3);
            const uint32_t pc0 = static_cast<uint32_t>(__popc(m0));
            const uint32_t pc1 = static_cast<uint32_t>(__popc(m1));
            const uint32_t pc2 = static_cast<uint32_t>(__popc(m2));
            const uint32_t tot = pc0 + pc1 + pc2 + static_cast<uint32_t>(__popc(m3));
            uint32_t base = 0u;
            if (lane == 0) base = atomicAdd(&s.cand_cnt, tot);
            base = __shfl_sync(0xFFFFFFFFu, base, 0);
            if (h0) s.u.ref.cand_u32[base + static_cast<uint32_t>(__popc(m0 & lane_lt_mask))] = k0;
            if (h1) s.u.ref.cand_u32[base + pc0 + static_cast<uint32_t>(__popc(m1 & lane_lt_mask))] = k1;
            if (h2) s.u.ref.cand_u32[base + pc0 + pc1 + static_cast<uint32_t>(__popc(m2 & lane_lt_mask))] = k2;
            if (h3) s.u.ref.cand_u32[base + pc0 + pc1 + pc2 + static_cast<uint32_t>(__popc(m3 & lane_lt_mask))] = k3;
          }
        }
      }
      const int tail0 = n4 << 2;
      const int ti = tail0 + tid;
      bool hit = false;
      uint32_t k = 0u;
      if (ti < n) {
        const float fv = v0[ti];
        if (fused_float_to_bin9(fv) == piv9) {
          hit = true;
          k = fused_float_to_ordered_u32(fv);
          local_min = min(local_min, k);
          local_max = max(local_max, k);
        }
      }
      if (use_smem_cand) {
        const uint32_t hmask = __ballot_sync(0xFFFFFFFFu, hit);
        if (hmask != 0u) {
          const int leader = __ffs(hmask) - 1;
          uint32_t base = 0u;
          if (lane == leader) {
            base = atomicAdd(&s.cand_cnt, static_cast<uint32_t>(__popc(hmask)));
          }
          base = __shfl_sync(0xFFFFFFFFu, base, leader);
          if (hit) {
            s.u.ref.cand_u32[base + static_cast<uint32_t>(__popc(hmask & lane_lt_mask))] = k;
          }
        }
      }
    } else {
      const int n_iters = (n + kThreads - 1) / kThreads;
      #pragma unroll 1
      for (int it = 0; it < n_iters; ++it) {
        const int i = it * kThreads + tid;
        const bool valid = (i < n);
        bool hit = false;
        uint32_t k = 0u;
        if (valid) {
          const float fv = read_v(i);
          if (fused_float_to_bin9(fv) == piv9) {
            hit = true;
            k = fused_float_to_ordered_u32(fv);
            local_min = min(local_min, k);
            local_max = max(local_max, k);
          }
        }
        if (use_smem_cand) {
          const uint32_t hmask = __ballot_sync(0xFFFFFFFFu, hit);
          if (hmask != 0u) {
            const int leader = __ffs(hmask) - 1;
            uint32_t base = 0u;
            if (lane == leader) {
              base = atomicAdd(&s.cand_cnt, static_cast<uint32_t>(__popc(hmask)));
            }
            base = __shfl_sync(0xFFFFFFFFu, base, leader);
            if (hit) {
              s.u.ref.cand_u32[base + static_cast<uint32_t>(__popc(hmask & lane_lt_mask))] = k;
            }
          }
        }
      }
    }

    uint32_t bmin = 0u, bmax = 0u;
    fused_block_reduce_minmax_u32<kThreads>(
        local_min, local_max, s.warp_buf, lane, warp_id, bmin, bmax);
    const uint32_t diff_bits = bmin ^ bmax;

    if (diff_bits == 0u) {
      cutoff_u32 = bmin;
    } else if (use_smem_cand && eq9 <= 32u) {
      if (warp_id == 0) {
        uint32_t c_u32 = 0u, n_rem = 0u, ex_f = 0u;
        fused_warp_bitonic_select_le32(
            s.u.ref.cand_u32, eq9, rem, lane, c_u32, n_rem, ex_f);
        if (lane == 0) {
          s.pivot_bin = c_u32;
          s.gt_count = n_rem;
          s.eq_count = ex_f;
        }
      }
      __syncthreads();
      cutoff_u32 = s.pivot_bin;
      rem = s.gt_count;
      exact_u32 = (s.eq_count != 0u);
      __syncthreads();
    } else {
      const int top_bit = 31 - __clz(diff_bits);
      uint32_t prefix_mask = (top_bit == 31) ? 0u : (~0u << (top_bit + 1));
      uint32_t prefix = bmin & prefix_mask;
      int shift = (top_bit >= 7) ? (top_bit - 7) : 0;
      uint32_t* my_h256 = &s.u.ref.hist256[warp_id & 1][0];

      #pragma unroll 1
      while (true) {
        uint4* h256_4 = reinterpret_cast<uint4*>(&s.u.ref.hist256[0][0]);
        #pragma unroll
        for (int b = tid; b < 128; b += kThreads) {
          h256_4[b] = make_uint4(0u, 0u, 0u, 0u);
        }
        __syncthreads();

        if (use_smem_cand) {
          const int n_c = static_cast<int>(eq9);
          #pragma unroll 1
          for (int i = tid; i < n_c; i += kThreads) {
            const uint32_t k = s.u.ref.cand_u32[i];
            if ((k & prefix_mask) == prefix) {
              atomicAdd(&my_h256[(k >> shift) & 0xFFu], 1u);
            }
          }
        } else {
          #pragma unroll 1
          for (int i = tid; i < n; i += kThreads) {
            const float fv = read_v(i);
            if (fused_float_to_bin9(fv) == piv9) {
              const uint32_t k = fused_float_to_ordered_u32(fv);
              if ((k & prefix_mask) == prefix) {
                atomicAdd(&my_h256[(k >> shift) & 0xFFu], 1u);
              }
            }
          }
        }
        __syncthreads();

        uint32_t piv = 0u, gt = 0u, eq = 0u;
        fused_find_pivot_256_2way<kThreads>(
            s.u.ref.hist256, s.warp_buf, rem, tid, lane, warp_id,
            &s.pivot_bin, &s.gt_count, &s.eq_count, piv, gt, eq);
        rem -= gt;
        const uint32_t byte_mask = 0xFFu << shift;
        prefix = (prefix & ~byte_mask) | ((piv << shift) & byte_mask);
        prefix_mask |= byte_mask;
        if (rem == eq) {
          exact_u32 = true;
          cutoff_u32 = prefix;
          break;
        }
        if (shift == 0) {
          cutoff_u32 = prefix;
          break;
        }
        shift = (shift >= 8) ? (shift - 8) : 0;
      }
    }
  }

  if (tid == 0) {
    s.drop_cnt = 0u;
    s.prom_cnt = 0u;
    s.eq_taken = 0u;
  }
  __syncthreads();

  const int n_lo_iters = (topk + kThreads - 1) / kThreads;
  const int n_hi = n - topk;
  const int n_hi_iters = (n_hi + kThreads - 1) / kThreads;

  if (exact_bin9 || exact_u32) {
    uint32_t kept_min_u32 = 0xFFFFFFFFu;
    if (len0 >= n && ((topk & 3) == 0)) {
      const int topk4 = topk >> 2;
      const float4* __restrict__ v0_4 = reinterpret_cast<const float4*>(v0);
      const int n_lo4_iters = (topk4 + kThreads - 1) / kThreads;
      #pragma unroll 1
      for (int it = 0; it < n_lo4_iters; ++it) {
        const int vi = it * kThreads + tid;
        const bool valid = (vi < topk4);
        bool d0 = false, d1 = false, d2 = false, d3 = false;
        if (valid) {
          const float4 fv = v0_4[vi];
          uint32_t b0, b1, b2, b3;
          fused_float2_to_bin9(fv.x, fv.y, b0, b1);
          fused_float2_to_bin9(fv.z, fv.w, b2, b3);
          auto chk = [&](float f, uint32_t b) -> bool {
            if (b > piv9) return true;
            if (b < piv9) return false;
            const uint32_t ord = fused_float_to_ordered_u32(f);
            const bool kp = exact_bin9 || (ord >= cutoff_u32);
            if (kp) kept_min_u32 = min(kept_min_u32, ord);
            return kp;
          };
          d0 = !chk(fv.x, b0);
          d1 = !chk(fv.y, b1);
          d2 = !chk(fv.z, b2);
          d3 = !chk(fv.w, b3);
        }
        if (__any_sync(0xFFFFFFFFu, (d0 | d1) | (d2 | d3))) {
          const uint32_t m0 = __ballot_sync(0xFFFFFFFFu, d0);
          const uint32_t m1 = __ballot_sync(0xFFFFFFFFu, d1);
          const uint32_t m2 = __ballot_sync(0xFFFFFFFFu, d2);
          const uint32_t m3 = __ballot_sync(0xFFFFFFFFu, d3);
          const uint32_t pc0 = static_cast<uint32_t>(__popc(m0));
          const uint32_t pc1 = static_cast<uint32_t>(__popc(m1));
          const uint32_t pc2 = static_cast<uint32_t>(__popc(m2));
          const uint32_t tot = pc0 + pc1 + pc2 + static_cast<uint32_t>(__popc(m3));
          uint32_t base = 0u;
          if (lane == 0) base = atomicAdd(&s.drop_cnt, tot);
          base = __shfl_sync(0xFFFFFFFFu, base, 0);
          const uint16_t i0 = static_cast<uint16_t>(vi << 2);
          if (d0) s.u.free_slot[base + static_cast<uint32_t>(__popc(m0 & lane_lt_mask))] = i0;
          if (d1) s.u.free_slot[base + pc0 + static_cast<uint32_t>(__popc(m1 & lane_lt_mask))] = i0 + 1u;
          if (d2) s.u.free_slot[base + pc0 + pc1 + static_cast<uint32_t>(__popc(m2 & lane_lt_mask))] = i0 + 2u;
          if (d3) s.u.free_slot[base + pc0 + pc1 + pc2 + static_cast<uint32_t>(__popc(m3 & lane_lt_mask))] = i0 + 3u;
        }
      }
      __syncthreads();

      const int hi4 = n_hi >> 2;
      const float4* __restrict__ vh_4 = reinterpret_cast<const float4*>(v0 + topk);
      const int n_hi4_iters = (hi4 + kThreads - 1) / kThreads;
      #pragma unroll 1
      for (int it = 0; it < n_hi4_iters; ++it) {
        const int vi = it * kThreads + tid;
        const bool valid = (vi < hi4);
        float4 fv = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        bool p0 = false, p1 = false, p2 = false, p3 = false;
        if (valid) {
          fv = vh_4[vi];
          uint32_t b0, b1, b2, b3;
          fused_float2_to_bin9(fv.x, fv.y, b0, b1);
          fused_float2_to_bin9(fv.z, fv.w, b2, b3);
          auto chk = [&](float f, uint32_t b) -> bool {
            if (b > piv9) return true;
            if (b < piv9) return false;
            const uint32_t ord = fused_float_to_ordered_u32(f);
            const bool kp = exact_bin9 || (ord >= cutoff_u32);
            if (kp) kept_min_u32 = min(kept_min_u32, ord);
            return kp;
          };
          p0 = chk(fv.x, b0);
          p1 = chk(fv.y, b1);
          p2 = chk(fv.z, b2);
          p3 = chk(fv.w, b3);
        }
        if (__any_sync(0xFFFFFFFFu, (p0 | p1) | (p2 | p3))) {
          const uint32_t m0 = __ballot_sync(0xFFFFFFFFu, p0);
          const uint32_t m1 = __ballot_sync(0xFFFFFFFFu, p1);
          const uint32_t m2 = __ballot_sync(0xFFFFFFFFu, p2);
          const uint32_t m3 = __ballot_sync(0xFFFFFFFFu, p3);
          const uint32_t pc0 = static_cast<uint32_t>(__popc(m0));
          const uint32_t pc1 = static_cast<uint32_t>(__popc(m1));
          const uint32_t pc2 = static_cast<uint32_t>(__popc(m2));
          const uint32_t tot = pc0 + pc1 + pc2 + static_cast<uint32_t>(__popc(m3));
          uint32_t base = 0u;
          if (lane == 0) base = atomicAdd(&s.prom_cnt, tot);
          base = __shfl_sync(0xFFFFFFFFu, base, 0);
          const int i0 = topk + (vi << 2);
          if (p0) {
            const int sl = static_cast<int>(s.u.free_slot[base + static_cast<uint32_t>(__popc(m0 & lane_lt_mask))]);
            v0[sl] = fv.x;
            c0[sl] = c0[i0];
          }
          if (p1) {
            const int sl = static_cast<int>(s.u.free_slot[base + pc0 + static_cast<uint32_t>(__popc(m1 & lane_lt_mask))]);
            v0[sl] = fv.y;
            c0[sl] = c0[i0 + 1];
          }
          if (p2) {
            const int sl = static_cast<int>(s.u.free_slot[base + pc0 + pc1 + static_cast<uint32_t>(__popc(m2 & lane_lt_mask))]);
            v0[sl] = fv.z;
            c0[sl] = c0[i0 + 2];
          }
          if (p3) {
            const int sl = static_cast<int>(s.u.free_slot[base + pc0 + pc1 + pc2 + static_cast<uint32_t>(__popc(m3 & lane_lt_mask))]);
            v0[sl] = fv.w;
            c0[sl] = c0[i0 + 3];
          }
        }
      }
      const int hi_tail0 = topk + (hi4 << 2);
      const int ti = hi_tail0 + tid;
      float fv = 0.0f;
      bool prom = false;
      if (ti < n) {
        fv = v0[ti];
        const uint32_t b9 = fused_float_to_bin9(fv);
        if (b9 > piv9) {
          prom = true;
        } else if (b9 == piv9) {
          const uint32_t ord = fused_float_to_ordered_u32(fv);
          prom = exact_bin9 || (ord >= cutoff_u32);
          if (prom) kept_min_u32 = min(kept_min_u32, ord);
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
          const int sl = static_cast<int>(
              s.u.free_slot[base + static_cast<uint32_t>(__popc(pmask & lane_lt_mask))]);
          v0[sl] = fv;
          c0[sl] = c0[ti];
        }
      }
      __syncthreads();
      return fused_block_reduce_min_u32<kThreads>(
          kept_min_u32, s.warp_buf, lane, warp_id);
    }

    #pragma unroll 1
    for (int it = 0; it < n_lo_iters; ++it) {
      const int i = it * kThreads + tid;
      const bool valid = (i < topk);
      bool keep = false;
      if (valid) {
        const float fv = read_v(i);
        const uint32_t b9 = fused_float_to_bin9(fv);
        if (b9 > piv9) {
          keep = true;
        } else if (b9 == piv9) {
          const uint32_t ord = fused_float_to_ordered_u32(fv);
          keep = exact_bin9 || (ord >= cutoff_u32);
          if (keep) kept_min_u32 = min(kept_min_u32, ord);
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
          s.u.free_slot[base + static_cast<uint32_t>(__popc(dmask & lane_lt_mask))] =
              static_cast<uint16_t>(i);
        }
      }
    }
    __syncthreads();

    #pragma unroll 1
    for (int it = 0; it < n_hi_iters; ++it) {
      const int idx_hi = it * kThreads + tid;
      const bool valid = (idx_hi < n_hi);
      const int i = topk + idx_hi;
      float fv = 0.0f;
      bool prom = false;
      if (valid) {
        fv = read_v(i);
        const uint32_t b9 = fused_float_to_bin9(fv);
        if (b9 > piv9) {
          prom = true;
        } else if (b9 == piv9) {
          const uint32_t ord = fused_float_to_ordered_u32(fv);
          prom = exact_bin9 || (ord >= cutoff_u32);
          if (prom) kept_min_u32 = min(kept_min_u32, ord);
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
          const uint16_t slot =
              s.u.free_slot[base + static_cast<uint32_t>(__popc(pmask & lane_lt_mask))];
          write_vc(static_cast<int>(slot), fv, read_c(i));
        }
      }
    }
    __syncthreads();
    return fused_block_reduce_min_u32<kThreads>(
        kept_min_u32, s.warp_buf, lane, warp_id);
  }

  #pragma unroll 1
  for (int it = 0; it < n_lo_iters; ++it) {
    const int i = it * kThreads + tid;
    const bool valid = (i < topk);
    const uint32_t k = valid ? fused_float_to_ordered_u32(read_v(i)) : 0u;
    bool keep = valid && (k > cutoff_u32);
    const bool is_eq = valid && (k == cutoff_u32);
    const uint32_t eq_mask = __ballot_sync(0xFFFFFFFFu, is_eq);
    if (eq_mask != 0u) {
      const int leader = __ffs(eq_mask) - 1;
      uint32_t base_tkt = 0u;
      if (lane == leader) {
        base_tkt = atomicAdd(&s.eq_taken, static_cast<uint32_t>(__popc(eq_mask)));
      }
      base_tkt = __shfl_sync(0xFFFFFFFFu, base_tkt, leader);
      if (is_eq && base_tkt + static_cast<uint32_t>(__popc(eq_mask & lane_lt_mask)) < rem) {
        keep = true;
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
        s.u.free_slot[base + static_cast<uint32_t>(__popc(dmask & lane_lt_mask))] =
            static_cast<uint16_t>(i);
      }
    }
  }
  __syncthreads();

  #pragma unroll 1
  for (int it = 0; it < n_hi_iters; ++it) {
    const int idx_hi = it * kThreads + tid;
    const bool valid = (idx_hi < n_hi);
    const int i = topk + idx_hi;
    float fv = 0.0f;
    uint32_t k = 0u;
    if (valid) {
      fv = read_v(i);
      k = fused_float_to_ordered_u32(fv);
    }
    bool prom = valid && (k > cutoff_u32);
    const bool is_eq = valid && (k == cutoff_u32);
    const uint32_t eq_mask = __ballot_sync(0xFFFFFFFFu, is_eq);
    if (eq_mask != 0u) {
      const int leader = __ffs(eq_mask) - 1;
      uint32_t base_tkt = 0u;
      if (lane == leader) {
        base_tkt = atomicAdd(&s.eq_taken, static_cast<uint32_t>(__popc(eq_mask)));
      }
      base_tkt = __shfl_sync(0xFFFFFFFFu, base_tkt, leader);
      if (is_eq && base_tkt + static_cast<uint32_t>(__popc(eq_mask & lane_lt_mask)) < rem) {
        prom = true;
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
        const uint16_t slot =
            s.u.free_slot[base + static_cast<uint32_t>(__popc(pmask & lane_lt_mask))];
        write_vc(static_cast<int>(slot), fv, read_c(i));
      }
    }
  }
  __syncthreads();
  return cutoff_u32;
}

// ============================================================================
// KERNEL 1: Short-Context L <= topk Fast Bypass Kernel
//   - Deterministic vectorized int4 fill of [col0, col0+1, ..., col0+L-1, -1, ...]
//   - Supports:
//       * Decode 2D seq_lens [B, next_n] (passed flattened [M], next_n_1d == 1)
//       * Decode 1D seq_lens [B] with next_n_1d > 1 (M = B * next_n_1d)
//       * Short prefill row_starts [M] (optional) + row_ends [M] + max_seqlen_k
//       * Optional req_idx [M] + num_reqs validity guard (used by paged prefill)
//       * Optional GPU-predicated skip_if_long + out_any_long flag (0 host sync!)
//   - 256 threads/CTA, 0 SMEM, <= 24 regs -> ~2-4 us @ M=64, ~10 us @ M=1536!
// ============================================================================
__global__ void __launch_bounds__(256, 4) fp8_mqa_short_ctx_topk_kernel(
    const int32_t* __restrict__ row_starts,  // nullable -> 0
    const int32_t* __restrict__ row_ends,    // [M] (or [B] if next_n_1d > 1)
    const int32_t* __restrict__ req_idx,     // nullable (when set, r<0||r>=num_reqs -> L=0)
    int32_t* __restrict__ topk_indices,      // [M, >=topk]
    int32_t* __restrict__ out_any_long,      // nullable GPU flag (set to 1 if any L > topk)
    int M,
    int next_n_1d,
    int max_seqlen_k,  // < 0 => unclamped
    int num_reqs,
    int topk,
    int64_t out_stride0,
    bool skip_if_long) {
  const int m = static_cast<int>(blockIdx.x);
  if (m >= M) return;
  const int tid = static_cast<int>(threadIdx.x);

  int ks = 0;
  int ke_raw = 0;
  if (next_n_1d > 1) {
    const int b = m / next_n_1d;
    const int j = m - b * next_n_1d;
    ke_raw = __ldg(row_ends + b) - next_n_1d + 1 + j;
  } else {
    ks = (row_starts != nullptr) ? __ldg(row_starts + m) : 0;
    ke_raw = __ldg(row_ends + m);
  }

  int L = 0;
  int col0 = 0;
  bool req_ok = true;
  if (req_idx != nullptr) {
    const int r = __ldg(req_idx + m);
    req_ok = (r >= 0 && r < num_reqs);
  }
  if (req_ok) {
    const int eff_ks = (ks > 0) ? ks : 0;
    const int eff_ke =
        (max_seqlen_k >= 0 && ke_raw > max_seqlen_k) ? max_seqlen_k : ke_raw;
    const bool ks_in_range = (max_seqlen_k < 0) || (eff_ks < max_seqlen_k);
    L = (eff_ke > eff_ks && ks_in_range) ? (eff_ke - eff_ks) : 0;
    col0 = eff_ks - ks;
  }

  if (L > topk) {
    if (out_any_long != nullptr && tid == 0) {
      atomicExch(out_any_long, 1);
    }
    if (skip_if_long) return;
  }

  int32_t* out_row = topk_indices + static_cast<int64_t>(m) * out_stride0;
  const bool aligned16 =
      ((reinterpret_cast<uintptr_t>(out_row) & 15u) == 0u) && ((topk & 3) == 0);
  if (aligned16) {
    int4* dst4 = reinterpret_cast<int4*>(out_row);
    const int n4 = topk >> 2;
    #pragma unroll 1
    for (int v = tid; v < n4; v += 256) {
      const int c0 = v << 2;
      int4 val;
      val.x = (c0 < L) ? (col0 + c0) : -1;
      val.y = (c0 + 1 < L) ? (col0 + c0 + 1) : -1;
      val.z = (c0 + 2 < L) ? (col0 + c0 + 2) : -1;
      val.w = (c0 + 3 < L) ? (col0 + c0 + 3) : -1;
      dst4[v] = val;
    }
  } else {
    #pragma unroll 1
    for (int c = tid; c < topk; c += 256) {
      out_row[c] = (c < L) ? (col0 + c) : -1;
    }
  }
}

// ============================================================================
// KERNEL 2: Direct Paged FP8 4H Streaming Slab Filter Kernel
//   - BM_Q = 32 (8 warps = 256 threads, <= 128 regs, exact 24,576 B SMEM ->
//     2 CTAs/SM = 16 warps/SM on RTX 5090!).
//   - Reads 64-token physical pages [64, 128] FP8 + [64] FP32 scales DIRECTLY
//     from kv_cache_u8 via block_table[req_idx, k_blk] (block_size == 64).
//   - Normal L2-cached cp.async.cg (NO blanket evict_first!): concurrent Q-tiles
//     on grid.x reuse the exact same physical K pages via 96 MiB L2!
//   - 1-iteration-ahead phys_blk prefetch ring (p0, p1, p2 + p3) hides page-table
//     indirection completely behind Tensor-Core MMA!
//   - kMultiReq == false: single-request fast path (0 multi-req regs/branches).
//   - kMultiReq == true: exact zero-extra-SMEM unique-req loop over arbitrary
//     GPU req_idx[M_cur] (handles mixed/straddling/shuffled multi-request batches!).
// ============================================================================
template <bool kIsSlab0, bool kMultiReq, bool kUseSingleBarrierLdm = false>
__global__ void __launch_bounds__(256, 2) fp8_mqa_logits_4h_paged_fused_topk_stream_kernel(
    const uint8_t* __restrict__ q_fp8,       // [M_cur, 4, 128]
    const uint8_t* __restrict__ kv_cache_u8, // [num_blocks, 64, 132] (possibly strided dim 0)
    const float* __restrict__ weights,       // [M_cur, 4]
    const int32_t* __restrict__ block_table, // [num_reqs, max_num_blocks]
    const int32_t* __restrict__ row_starts,  // nullable [M_cur] (request-local start, default 0)
    const int32_t* __restrict__ row_ends,    // [M_cur] (request-local end)
    const int32_t* __restrict__ req_idx,     // nullable [M_cur] (non-null iff kMultiReq)
    const float* __restrict__ row_tau_f,     // [M_cur]
    const int32_t* __restrict__ row_tau_st,  // [M_cur] (0=init, 1=NaN, 2=float)
    float* __restrict__ stage_vals,          // [M_cur, cap]
    int32_t* __restrict__ stage_cols,        // [M_cur, cap]
    int32_t* __restrict__ row_cnt,           // [M_cur]
    int M_cur,
    int S_k,
    int num_reqs,
    int num_blocks,
    int max_num_blocks,
    int64_t kv_block_byte_stride,
    int64_t bt_stride0,
    int topk,
    int cap,
    int slab_start,
    int slab_end,
    int k_chunk) {
  const int q_base = static_cast<int>(blockIdx.x) << 5;  // 32 q-tokens per CTA
  const int k_chunk_start = slab_start + static_cast<int>(blockIdx.y) * k_chunk;
  if (k_chunk_start >= slab_end) return;
  int k_chunk_end = k_chunk_start + k_chunk;
  if (k_chunk_end > slab_end) k_chunk_end = slab_end;

  const int tid = static_cast<int>(threadIdx.x);
  const int warp_id = tid >> 5;       // 0..7
  const int lane = tid & 31;
  const int g = lane >> 2;
  const int t0 = lane & 3;
  const int sub_id = lane >> 3;       // 0..3 (4 contiguous 8-lane subgroups)
  const int sub_lane = lane & 7;      // 0..7
  const int sub_shift = sub_id << 3;  // 0, 8, 16, 24
  const uint32_t sub_lt_mask = (1u << sub_lane) - 1u;

  const int my_j = (g >> 2) + (g & 2);
  const int my_col_off = ((g & 1) << 3) + (t0 << 1);
  const int warp_q_base = q_base + (warp_id << 2);
  const int my_m = warp_q_base + my_j;

  // Exact 24.00 KiB SMEM (24,576 B -> 2 CTAs/SM on SM120 + 80 KiB L1!).
  // alignas(128) guarantees bits 6:0 == 0 for ldmatrix XOR addressing (0 B overhead).
  __shared__ alignas(128) uint32_t smem_k[kStages][kChunkWords];

  // Gather per-row bounds (and req_id when kMultiReq).
  int warp_ks_min = S_k;
  int warp_ke_max = 0;
  int warp_ks_max = 0;
  int warp_ke_min = S_k;
  bool warp_all_active = true;
  int my_ks = 0;
  int my_eff_ks = 0;
  int my_eff_ke = 0;
  int my_tau_state = 3;  // 3 = short / OOB / invalid req -> accept nothing
  bool my_direct_slab0 = false;
  int my_req = -1;

  #pragma unroll
  for (int j = 0; j < 4; ++j) {
    const int m = warp_q_base + j;
    int ks_j = 0, eff_ks_j = 0, eff_ke_j = 0, st_j = 3, req_j = -1;
    bool dir0_j = false;
    if (m < M_cur) {
      int r_j = 0;
      bool r_ok = true;
      if constexpr (kMultiReq) {
        r_j = __ldg(req_idx + m);
        r_ok = (r_j >= 0 && r_j < num_reqs);
      }
      if (r_ok) {
        ks_j = (row_starts != nullptr) ? __ldg(row_starts + m) : 0;
        const int ke_raw = __ldg(row_ends + m);
        eff_ks_j = (ks_j > 0) ? ks_j : 0;
        eff_ke_j = (ke_raw < S_k) ? ke_raw : S_k;
        const int L_j =
            (eff_ke_j > eff_ks_j && eff_ks_j < S_k) ? (eff_ke_j - eff_ks_j) : 0;
        if (L_j > topk) {
          req_j = r_j;
          if constexpr (kIsSlab0) {
            st_j = 0;
            dir0_j = (slab_start == 0 && ks_j == 0 && eff_ke_j >= slab_end);
          } else {
            st_j = __ldg(row_tau_st + m);
          }
          if constexpr (!kMultiReq) {
            if (eff_ks_j < warp_ks_min) warp_ks_min = eff_ks_j;
            if (eff_ke_j > warp_ke_max) warp_ke_max = eff_ke_j;
            if (eff_ks_j > warp_ks_max) warp_ks_max = eff_ks_j;
            if (eff_ke_j < warp_ke_min) warp_ke_min = eff_ke_j;
          }
        } else {
          warp_all_active = false;
        }
      } else {
        warp_all_active = false;
      }
    } else {
      warp_all_active = false;
    }
    if (j == my_j) {
      my_ks = ks_j;
      my_eff_ks = eff_ks_j;
      my_eff_ke = eff_ke_j;
      my_tau_state = st_j;
      my_direct_slab0 = dir0_j;
      my_req = req_j;
    }
  }

  // Determine active request set (kMultiReq) or early-exit CTA bounds (!kMultiReq).
  int r_l = 0;
  uint32_t uniq_mask = 1u;
  int single_k_start = 0;
  int single_k_end = 0;
  if constexpr (kMultiReq) {
    int* s_row_req = reinterpret_cast<int*>(smem_k[0]);
    if (sub_lane == 0) {
      s_row_req[(warp_id << 2) | my_j] = my_req;
    }
    __syncthreads();
    r_l = s_row_req[lane];
    bool is_first = (r_l >= 0);
    if (is_first) {
      for (int prev = 0; prev < lane; ++prev) {
        if (s_row_req[prev] == r_l) {
          is_first = false;
          break;
        }
      }
    }
    uniq_mask = __ballot_sync(0xFFFFFFFFu, is_first);
    __syncthreads();
    if (uniq_mask == 0u) return;
  } else {
    int* s_warp_ks = reinterpret_cast<int*>(smem_k[0]);
    int* s_warp_ke = s_warp_ks + 8;
    if (lane == 0) {
      s_warp_ks[warp_id] = warp_ks_min;
      s_warp_ke[warp_id] = warp_ke_max;
    }
    __syncthreads();
    int tile_ks_min = s_warp_ks[0];
    int tile_ke_max = s_warp_ke[0];
    #pragma unroll
    for (int w = 1; w < 8; ++w) {
      if (s_warp_ks[w] < tile_ks_min) tile_ks_min = s_warp_ks[w];
      if (s_warp_ke[w] > tile_ke_max) tile_ke_max = s_warp_ke[w];
    }
    single_k_start =
        (k_chunk_start > tile_ks_min) ? k_chunk_start : (tile_ks_min & ~63);
    if (single_k_start < k_chunk_start) single_k_start = k_chunk_start;
    single_k_end = (k_chunk_end < tile_ke_max) ? k_chunk_end : tile_ke_max;
    if (single_k_start >= single_k_end) return;
    __syncthreads();
  }

  // Load this warp's 4 query tokens (16 rows x 128 B) ONCE into 16 registers.
  uint32_t q_a0[4], q_a1[4], q_a2[4], q_a3[4];
  const int j_lo = g >> 2;
  const int h_lo = g & 3;
  const int m_lo = warp_q_base + j_lo;
  const int m_hi = warp_q_base + j_lo + 2;

  float w_lo = 0.0f;
  if (m_lo < M_cur) {
    const int64_t q_row_idx = static_cast<int64_t>(m_lo) * kHeads + h_lo;
    const uint32_t* q_ptr =
        reinterpret_cast<const uint32_t*>(q_fp8 + q_row_idx * kHeadDim);
    #pragma unroll
    for (int ks = 0; ks < 4; ++ks) {
      q_a0[ks] = __ldg(q_ptr + (ks << 3) + t0);
      q_a2[ks] = __ldg(q_ptr + (ks << 3) + 4 + t0);
    }
    w_lo = __ldg(weights + q_row_idx);
  } else {
    #pragma unroll
    for (int ks = 0; ks < 4; ++ks) {
      q_a0[ks] = 0u;
      q_a2[ks] = 0u;
    }
  }

  float w_hi = 0.0f;
  if (m_hi < M_cur) {
    const int64_t q_row_idx = static_cast<int64_t>(m_hi) * kHeads + h_lo;
    const uint32_t* q_ptr =
        reinterpret_cast<const uint32_t*>(q_fp8 + q_row_idx * kHeadDim);
    #pragma unroll
    for (int ks = 0; ks < 4; ++ks) {
      q_a1[ks] = __ldg(q_ptr + (ks << 3) + t0);
      q_a3[ks] = __ldg(q_ptr + (ks << 3) + 4 + t0);
    }
    w_hi = __ldg(weights + q_row_idx);
  } else {
    #pragma unroll
    for (int ks = 0; ks < 4; ++ks) {
      q_a1[ks] = 0u;
      q_a3[ks] = 0u;
    }
  }

  const float my_tau_f =
      (!kIsSlab0 && my_tau_state == 2) ? __ldg(row_tau_f + my_m) : 0.0f;
  // M_batch * cap <= 47 MiB / 8 B (~6.16M) << INT_MAX -> 32-bit saves 2 vector regs!
  const int my_row_base = (my_m < M_cur) ? (my_m * cap) : 0;

  // Iterate over distinct requests in this CTA (compile-time 1 pass for !kMultiReq!).
  #pragma unroll 1
  while (uniq_mask != 0u) {
    int cur_req = 0;
    int k_start = single_k_start;
    int k_end = single_k_end;
    bool lane_in_req = true;
    int cur_warp_ks_min = warp_ks_min;
    int cur_warp_ke_max = warp_ke_max;
    int cur_warp_ks_max = warp_ks_max;
    int cur_warp_ke_min = warp_ke_min;
    bool cur_warp_all_active = warp_all_active;

    if constexpr (kMultiReq) {
      const int leader_lane = __ffs(uniq_mask) - 1;
      uniq_mask &= (uniq_mask - 1u);
      cur_req = __shfl_sync(0xFFFFFFFFu, r_l, leader_lane);
      lane_in_req = (my_req == cur_req) && (my_tau_state != 3);
      cur_warp_all_active = __all_sync(0xFFFFFFFFu, lane_in_req);

      cur_warp_ks_min = lane_in_req ? my_eff_ks : S_k;
      cur_warp_ke_max = lane_in_req ? my_eff_ke : 0;
      cur_warp_ks_max = lane_in_req ? my_eff_ks : 0;
      cur_warp_ke_min = lane_in_req ? my_eff_ke : S_k;
      #pragma unroll
      for (int off = 16; off > 0; off >>= 1) {
        cur_warp_ks_min =
            min(cur_warp_ks_min, __shfl_xor_sync(0xFFFFFFFFu, cur_warp_ks_min, off));
        cur_warp_ke_max =
            max(cur_warp_ke_max, __shfl_xor_sync(0xFFFFFFFFu, cur_warp_ke_max, off));
        cur_warp_ks_max =
            max(cur_warp_ks_max, __shfl_xor_sync(0xFFFFFFFFu, cur_warp_ks_max, off));
        cur_warp_ke_min =
            min(cur_warp_ke_min, __shfl_xor_sync(0xFFFFFFFFu, cur_warp_ke_min, off));
      }

      int* s_warp_ks = reinterpret_cast<int*>(smem_k[0]);
      int* s_warp_ke = s_warp_ks + 8;
      if (lane == 0) {
        s_warp_ks[warp_id] = cur_warp_ks_min;
        s_warp_ke[warp_id] = cur_warp_ke_max;
      }
      __syncthreads();
      int tile_ks_min = s_warp_ks[0];
      int tile_ke_max = s_warp_ke[0];
      #pragma unroll
      for (int w = 1; w < 8; ++w) {
        if (s_warp_ks[w] < tile_ks_min) tile_ks_min = s_warp_ks[w];
        if (s_warp_ke[w] > tile_ke_max) tile_ke_max = s_warp_ke[w];
      }
      __syncthreads();

      k_start = (k_chunk_start > tile_ks_min) ? k_chunk_start : (tile_ks_min & ~63);
      if (k_start < k_chunk_start) k_start = k_chunk_start;
      k_end = (k_chunk_end < tile_ke_max) ? k_chunk_end : tile_ke_max;
      if (k_start >= k_end) continue;
    } else {
      uniq_mask = 0u;
    }

    // On Slab 0, direct_slab0 rows write directly to [0 .. slab_end-1] with ZERO atomics!
    if constexpr (kIsSlab0) {
      if (blockIdx.y == 0 && sub_lane == 0 && lane_in_req && my_direct_slab0) {
        row_cnt[my_m] = slab_end;
      }
    }

    const bool warp_fast_tau =
        (!kIsSlab0) && cur_warp_all_active && __all_sync(0xFFFFFFFFu, my_tau_state == 2);
    const bool warp_all_direct0 =
        kIsSlab0 && cur_warp_all_active && __all_sync(0xFFFFFFFFu, my_direct_slab0);

    const int my_loop_ks = (my_eff_ks > k_start) ? my_eff_ks : k_start;
    const int my_loop_ke = (my_eff_ke < k_end) ? my_eff_ke : k_end;
    const int warp_in_ks = (cur_warp_ks_max > k_start) ? cur_warp_ks_max : k_start;
    const int warp_in_ke = (cur_warp_ke_min < k_end) ? cur_warp_ke_min : k_end;

    const int blk_start = k_start >> 6;  // k_start is always 64-aligned!
    const int n_iters = (k_end - k_start + kChunkTokens - 1) >> 6;
    const int32_t* bt_row =
        block_table + (kMultiReq ? (static_cast<int64_t>(cur_req) * bt_stride0) : 0);

    auto load_phys_blk = [&](int iter_idx) -> int {
      if (iter_idx >= n_iters) return -1;
      const int k_blk = blk_start + iter_idx;
      return (k_blk < max_num_blocks) ? __ldg(bt_row + k_blk) : -1;
    };

    // 1-iteration-ahead page-table prefetch ring: p0, p1, p2 are CTA-uniform (UR)!
    int p0 = load_phys_blk(0);
    int p1 = load_phys_blk(1);
    int p2 = load_phys_blk(2);

    // 3-stage pipeline prologue: pre-issue stages 0 and 1 (L2-cached cp.async.cg).
    {
      const bool valid0 = (p0 >= 0 && p0 < num_blocks);
      const uint8_t* blk0 =
          valid0 ? (kv_cache_u8 + static_cast<int64_t>(p0) * kv_block_byte_stride)
                 : kv_cache_u8;
      issue_load_k64_paged_swizzled_256(smem_k[0], blk0, valid0, tid);
      cp_async_commit_group();
    }
    {
      if (1 < n_iters) {
        const bool valid1 = (p1 >= 0 && p1 < num_blocks);
        const uint8_t* blk1 =
            valid1 ? (kv_cache_u8 + static_cast<int64_t>(p1) * kv_block_byte_stride)
                   : kv_cache_u8;
        issue_load_k64_paged_swizzled_256(smem_k[1], blk1, valid1, tid);
      }
      cp_async_commit_group();
    }

    int cur_stage = 0;
    int nxt_stage = kStages - 1;  // 2
    #pragma unroll 1
    for (int iter = 0; iter < n_iters; ++iter) {
      int cur_p0;
      int p3 = -1;
      if constexpr (kUseSingleBarrierLdm) {
        // Astra #2 single-barrier 3-stage cp.async ring:
        //   wait_group<1>() + ONE __syncthreads() establishes both current-stage
        //   (iter % 3) load completion AND previous-stage ((iter - 1) % 3 == nxt_stage)
        //   retirement. Immediately issue iter + 2 into nxt_stage (keeping empty
        //   commit during drain), rotate (p0, p1, p2) before MMA so p3 never occupies
        //   a live register across compute, then compute cur_stage!
        cp_async_wait_group<1>();
        __syncthreads();

        const int prefetch_iter = iter + (kStages - 1);
        if (prefetch_iter < n_iters) {
          // p2 was prefetched 1 full iteration ago -> ZERO page-table stall!
          const bool valid2 = (p2 >= 0 && p2 < num_blocks);
          const uint8_t* blk2 =
              valid2 ? (kv_cache_u8 + static_cast<int64_t>(p2) * kv_block_byte_stride)
                     : kv_cache_u8;
          issue_load_k64_paged_swizzled_256(smem_k[nxt_stage], blk2, valid2, tid);
        }
        cp_async_commit_group();

        cur_p0 = p0;
        p0 = p1;
        p1 = p2;
        p2 = load_phys_blk(iter + kStages);
      } else {
        const int prefetch_iter = iter + (kStages - 1);
        if (prefetch_iter < n_iters) {
          // p2 was prefetched 1 full iteration ago -> ZERO page-table stall!
          const bool valid2 = (p2 >= 0 && p2 < num_blocks);
          const uint8_t* blk2 =
              valid2 ? (kv_cache_u8 + static_cast<int64_t>(p2) * kv_block_byte_stride)
                     : kv_cache_u8;
          issue_load_k64_paged_swizzled_256(smem_k[nxt_stage], blk2, valid2, tid);
        }
        cp_async_commit_group();
        // Prefetch block_table entry for iter + 3 while cp.async + MMA run!
        p3 = load_phys_blk(iter + kStages);

        cp_async_wait_group<kStages - 1>();
        __syncthreads();
        cur_p0 = p0;
      }

      const int k_base = k_start + (iter << 6);
      if (k_base + kChunkTokens > cur_warp_ks_min && k_base < cur_warp_ke_max) {
        const bool cur_valid = (cur_p0 >= 0 && cur_p0 < num_blocks);
        const float* scale_ptr =
            cur_valid
                ? reinterpret_cast<const float*>(
                      kv_cache_u8 + static_cast<int64_t>(cur_p0) * kv_block_byte_stride +
                      kScaleByteOffset)
                : nullptr;

        if constexpr (kIsSlab0) {
          const bool cap_aligned2 = ((cap & 1) == 0);
          if (warp_all_direct0 && cap_aligned2 && k_base + kChunkTokens <= slab_end) {
            // Ultra-fast ZERO-atomic direct float2/int2 Slab 0 path!
            #pragma unroll
            for (int pair = 0; pair < 4; ++pair) {
              const int r_base = pair << 4;
              float out_v0, out_v1;
              warp_compute_16k_4h_paged_f2<kUseSingleBarrierLdm>(
                  smem_k[cur_stage], r_base, scale_ptr,
                  q_a0, q_a1, q_a2, q_a3, w_lo, w_hi, g, t0, out_v0, out_v1);
              const int k0 = k_base + r_base + my_col_off;
              *reinterpret_cast<float2*>(stage_vals + my_row_base + k0) =
                  make_float2(out_v0, out_v1);
              *reinterpret_cast<int2*>(stage_cols + my_row_base + k0) =
                  make_int2(k0, k0 + 1);
            }
          } else {
            #pragma unroll
            for (int pair = 0; pair < 4; ++pair) {
              const int r_base = pair << 4;
              const int k_pair_base = k_base + r_base;
              if (k_pair_base + 16 <= cur_warp_ks_min || k_pair_base >= cur_warp_ke_max) {
                continue;
              }
              float out_v0, out_v1;
              warp_compute_16k_4h_paged_f2<kUseSingleBarrierLdm>(
                  smem_k[cur_stage], r_base, scale_ptr,
                  q_a0, q_a1, q_a2, q_a3, w_lo, w_hi, g, t0, out_v0, out_v1);
              const int k0 = k_pair_base + my_col_off;
              const int k1 = k0 + 1;
              const bool cur_direct0 = lane_in_req && my_direct_slab0;
              if (cur_direct0) {
                if (k1 < slab_end) {
                  if (cap_aligned2) {
                    *reinterpret_cast<float2*>(stage_vals + my_row_base + k0) =
                        make_float2(out_v0, out_v1);
                    *reinterpret_cast<int2*>(stage_cols + my_row_base + k0) =
                        make_int2(k0, k1);
                  } else {
                    stage_vals[my_row_base + k0] = out_v0;
                    stage_vals[my_row_base + k1] = out_v1;
                    stage_cols[my_row_base + k0] = k0;
                    stage_cols[my_row_base + k1] = k1;
                  }
                } else if (k0 < slab_end) {
                  stage_vals[my_row_base + k0] = out_v0;
                  stage_cols[my_row_base + k0] = k0;
                }
              }
              const bool p_ok0 = lane_in_req && (!my_direct_slab0) && (my_tau_state == 0) &&
                                 (k0 >= my_loop_ks && k0 < my_loop_ke);
              const bool p_ok1 = lane_in_req && (!my_direct_slab0) && (my_tau_state == 0) &&
                                 (k1 >= my_loop_ks && k1 < my_loop_ke);
              if (__any_sync(0xFFFFFFFFu, p_ok0 | p_ok1)) {
                const uint32_t m0 = __ballot_sync(0xFFFFFFFFu, p_ok0);
                const uint32_t m1 = __ballot_sync(0xFFFFFFFFu, p_ok1);
                const uint32_t sm0 = (m0 >> sub_shift) & 0xFFu;
                const uint32_t sm1 = (m1 >> sub_shift) & 0xFFu;
                const int cnt0 = __popc(sm0);
                const int cnt1 = __popc(sm1);
                const int total_add = cnt0 + cnt1;
                int base = 0;
                if (sub_lane == 0 && total_add > 0) {
                  base = atomicAdd(row_cnt + my_m, total_add);
                }
                base = __shfl_sync(0xFFFFFFFFu, base, sub_shift);
                if (p_ok0) {
                  const int pos = base + __popc(sm0 & sub_lt_mask);
                  if (pos < cap) {
                    stage_vals[my_row_base + pos] = out_v0;
                    stage_cols[my_row_base + pos] = k0 - my_ks;
                  }
                }
                if (p_ok1) {
                  const int pos = base + cnt0 + __popc(sm1 & sub_lt_mask);
                  if (pos < cap) {
                    stage_vals[my_row_base + pos] = out_v1;
                    stage_cols[my_row_base + pos] = k1 - my_ks;
                  }
                }
              }
            }
          }
        } else {
          // Slabs 1..N: ultra-hot 2-pair (32-key) batched register fast-reject!
          const bool fast_in_tile =
              warp_fast_tau &&
              (k_base >= warp_in_ks) && (k_base + kChunkTokens <= warp_in_ke);

          if (fast_in_tile) {
            #pragma unroll
            for (int half = 0; half < 2; ++half) {
              const int r_a = half << 5;
              const int r_b = r_a + 16;
              float va0, va1, vb0, vb1;
              warp_compute_16k_4h_paged_f2<kUseSingleBarrierLdm>(
                  smem_k[cur_stage], r_a, scale_ptr,
                  q_a0, q_a1, q_a2, q_a3, w_lo, w_hi, g, t0, va0, va1);
              warp_compute_16k_4h_paged_f2<kUseSingleBarrierLdm>(
                  smem_k[cur_stage], r_b, scale_ptr,
                  q_a0, q_a1, q_a2, q_a3, w_lo, w_hi, g, t0, vb0, vb1);

              const bool pa0 = (va0 > my_tau_f);
              const bool pa1 = (va1 > my_tau_f);
              const bool pb0 = (vb0 > my_tau_f);
              const bool pb1 = (vb1 > my_tau_f);
              if (__any_sync(0xFFFFFFFFu, (pa0 | pa1) | (pb0 | pb1))) {
                const uint32_t sma0 =
                    (__ballot_sync(0xFFFFFFFFu, pa0) >> sub_shift) & 0xFFu;
                const uint32_t sma1 =
                    (__ballot_sync(0xFFFFFFFFu, pa1) >> sub_shift) & 0xFFu;
                const uint32_t smb0 =
                    (__ballot_sync(0xFFFFFFFFu, pb0) >> sub_shift) & 0xFFu;
                const uint32_t smb1 =
                    (__ballot_sync(0xFFFFFFFFu, pb1) >> sub_shift) & 0xFFu;
                const int ca0 = __popc(sma0);
                const int ca1 = __popc(sma1);
                const int cb0 = __popc(smb0);
                const int cb1 = __popc(smb1);
                const int total_add = ca0 + ca1 + cb0 + cb1;
                int base = 0;
                if (sub_lane == 0 && total_add > 0) {
                  base = atomicAdd(row_cnt + my_m, total_add);
                }
                base = __shfl_sync(0xFFFFFFFFu, base, sub_shift);
                const int ka0 = k_base + r_a + my_col_off;
                if (pa0) {
                  const int pos = base + __popc(sma0 & sub_lt_mask);
                  if (pos < cap) {
                    stage_vals[my_row_base + pos] = va0;
                    stage_cols[my_row_base + pos] = ka0 - my_ks;
                  }
                }
                if (pa1) {
                  const int pos = base + ca0 + __popc(sma1 & sub_lt_mask);
                  if (pos < cap) {
                    stage_vals[my_row_base + pos] = va1;
                    stage_cols[my_row_base + pos] = ka0 + 1 - my_ks;
                  }
                }
                if (pb0) {
                  const int pos = base + ca0 + ca1 + __popc(smb0 & sub_lt_mask);
                  if (pos < cap) {
                    stage_vals[my_row_base + pos] = vb0;
                    stage_cols[my_row_base + pos] = ka0 + 16 - my_ks;
                  }
                }
                if (pb1) {
                  const int pos =
                      base + ca0 + ca1 + cb0 + __popc(smb1 & sub_lt_mask);
                  if (pos < cap) {
                    stage_vals[my_row_base + pos] = vb1;
                    stage_cols[my_row_base + pos] = ka0 + 17 - my_ks;
                  }
                }
              }
            }
          } else {
            #pragma unroll
            for (int pair = 0; pair < 4; ++pair) {
              const int r_base = pair << 4;
              const int k_pair_base = k_base + r_base;
              if (k_pair_base + 16 <= cur_warp_ks_min || k_pair_base >= cur_warp_ke_max) {
                continue;
              }
              float out_v0, out_v1;
              warp_compute_16k_4h_paged_f2<kUseSingleBarrierLdm>(
                  smem_k[cur_stage], r_base, scale_ptr,
                  q_a0, q_a1, q_a2, q_a3, w_lo, w_hi, g, t0, out_v0, out_v1);

              const int k0 = k_pair_base + my_col_off;
              const int k1 = k0 + 1;
              const bool in0 = lane_in_req && (k0 >= my_loop_ks && k0 < my_loop_ke);
              const bool in1 = lane_in_req && (k1 >= my_loop_ks && k1 < my_loop_ke);
              bool p_ok0, p_ok1;
              if (my_tau_state == 2) {
                p_ok0 = in0 && (out_v0 > my_tau_f);
                p_ok1 = in1 && (out_v1 > my_tau_f);
              } else if (my_tau_state == 0) {
                p_ok0 = in0;
                p_ok1 = in1;
              } else if (my_tau_state == 1) {
                p_ok0 = in0 && (out_v0 == out_v0);
                p_ok1 = in1 && (out_v1 == out_v1);
              } else {
                p_ok0 = false;
                p_ok1 = false;
              }

              if (__any_sync(0xFFFFFFFFu, p_ok0 | p_ok1)) {
                const uint32_t m0 = __ballot_sync(0xFFFFFFFFu, p_ok0);
                const uint32_t m1 = __ballot_sync(0xFFFFFFFFu, p_ok1);
                const uint32_t sm0 = (m0 >> sub_shift) & 0xFFu;
                const uint32_t sm1 = (m1 >> sub_shift) & 0xFFu;
                const int cnt0 = __popc(sm0);
                const int cnt1 = __popc(sm1);
                const int total_add = cnt0 + cnt1;
                int base = 0;
                if (sub_lane == 0 && total_add > 0) {
                  base = atomicAdd(row_cnt + my_m, total_add);
                }
                base = __shfl_sync(0xFFFFFFFFu, base, sub_shift);
                if (p_ok0) {
                  const int pos = base + __popc(sm0 & sub_lt_mask);
                  if (pos < cap) {
                    stage_vals[my_row_base + pos] = out_v0;
                    stage_cols[my_row_base + pos] = k0 - my_ks;
                  }
                }
                if (p_ok1) {
                  const int pos = base + cnt0 + __popc(sm1 & sub_lt_mask);
                  if (pos < cap) {
                    stage_vals[my_row_base + pos] = out_v1;
                    stage_cols[my_row_base + pos] = k1 - my_ks;
                  }
                }
              }
            }
          }
        }
      }

      if constexpr (!kUseSingleBarrierLdm) {
        __syncthreads();
        p0 = p1;
        p1 = p2;
        p2 = p3;
      }
      cur_stage = (cur_stage + 1 == kStages) ? 0 : (cur_stage + 1);
      nxt_stage = (nxt_stage + 1 == kStages) ? 0 : (nxt_stage + 1);
    }

    cp_async_wait_all();
    if constexpr (kMultiReq) {
      if (uniq_mask != 0u) {
        __syncthreads();
      }
    }
  }
}

// ============================================================================
// KERNEL 3: Stage-B Slab Prune Kernel (128T/row, 8.3 KiB SMEM, 12 CTAs/SM = 1 wave)
// ============================================================================
template <bool kIsFinal, bool kMultiReq>
__global__ void __launch_bounds__(kSlabPruneThreads, 12) fp8_mqa_paged_slab_prune_kernel(
    const int32_t* __restrict__ row_starts,  // nullable -> 0
    const int32_t* __restrict__ row_ends,
    const int32_t* __restrict__ req_idx,     // non-null iff kMultiReq
    float* __restrict__ stage_vals,
    int32_t* __restrict__ stage_cols,
    int32_t* __restrict__ row_cnt,
    int32_t* __restrict__ row_prev_cnt,
    float* __restrict__ row_tau_f,
    int32_t* __restrict__ row_tau_st,
    int32_t* __restrict__ overflow_rows,
    int32_t* __restrict__ overflow_cnt,
    int32_t* __restrict__ topk_indices,
    int M_cur,
    int S_k,
    int num_reqs,
    int topk,
    int cap,
    int defer_lim,
    int64_t out_stride0) {
  const int m = static_cast<int>(blockIdx.x);
  if (m >= M_cur) return;

  if constexpr (!kIsFinal) {
    const int cnt0 = row_cnt[m];
    const int defer_max = topk + defer_lim;
    if (cnt0 <= defer_max && (cnt0 < topk || row_tau_st[m] != 0)) {
      if (cnt0 != row_prev_cnt[m] && threadIdx.x == 0) {
        row_prev_cnt[m] = cnt0;
      }
      return;
    }
  }

  const int tid = static_cast<int>(threadIdx.x);
  const int lane = tid & 31;
  const int warp_id = tid >> 5;
  const uint32_t lane_lt_mask = fused_lanemask_lt();

  bool req_ok = true;
  if constexpr (kMultiReq) {
    const int r = __ldg(req_idx + m);
    req_ok = (r >= 0 && r < num_reqs);
  }
  const int ks = (req_ok && row_starts != nullptr) ? __ldg(row_starts + m) : 0;
  const int ke_raw = req_ok ? __ldg(row_ends + m) : 0;
  const int eff_ks = (ks > 0) ? ks : 0;
  const int eff_ke = (ke_raw < S_k) ? ke_raw : S_k;
  const int L = (req_ok && eff_ke > eff_ks && eff_ks < S_k) ? (eff_ke - eff_ks) : 0;

  if (L <= topk) {
    if constexpr (kIsFinal) {
      int32_t* out_row = topk_indices + static_cast<int64_t>(m) * out_stride0;
      const int col0 = eff_ks - ks;
      for (int i = tid; i < topk; i += kSlabPruneThreads) {
        out_row[i] = (i < L) ? (col0 + i) : -1;
      }
    }
    return;
  }

  const int cnt = row_cnt[m];

  if (cnt > cap) {
    if (tid == 0) {
      const int slot = atomicAdd(overflow_cnt, 1);
      overflow_rows[slot] = m;
      row_cnt[m] = row_prev_cnt[m];
    }
    return;
  }

  const int64_t row_off = static_cast<int64_t>(m) * cap;
  float* vptr = stage_vals + row_off;
  int32_t* cptr = stage_cols + row_off;

  __shared__ FusedPruneSmem9 s;

  if (cnt <= topk) {
    if (cnt == topk && row_tau_st[m] == 0) {
      uint32_t local_min = 0xFFFFFFFFu;
      for (int i = tid; i < topk; i += kSlabPruneThreads) {
        local_min = min(local_min, fused_float_to_ordered_u32(vptr[i]));
      }
      const uint32_t tau_u32 = fused_block_reduce_min_u32<kSlabPruneThreads>(
          local_min, s.warp_buf, lane, warp_id);
      if (tid == 0) {
        if (tau_u32 == 0u) {
          row_tau_st[m] = 1;
          row_tau_f[m] = 0.0f;
        } else {
          row_tau_st[m] = 2;
          row_tau_f[m] = fused_ordered_u32_to_float(tau_u32);
        }
      }
    }
    if (tid == 0) {
      row_prev_cnt[m] = cnt;
    }
    if constexpr (kIsFinal) {
      int32_t* out_row = topk_indices + static_cast<int64_t>(m) * out_stride0;
      for (int i = tid; i < topk; i += kSlabPruneThreads) {
        out_row[i] = (i < cnt) ? cptr[i] : -1;
      }
    }
    return;
  }

  const uint32_t new_tau_u32 = block_prune_vbuf_inplace<kSlabPruneThreads>(
      s, vptr, cptr, vptr, cptr, cap, cnt, topk, tid, lane, warp_id, lane_lt_mask);

  if (tid == 0) {
    row_cnt[m] = topk;
    row_prev_cnt[m] = topk;
    if (new_tau_u32 == 0u) {
      row_tau_st[m] = 1;
      row_tau_f[m] = 0.0f;
    } else {
      row_tau_st[m] = 2;
      row_tau_f[m] = fused_ordered_u32_to_float(new_tau_u32);
    }
  }

  if constexpr (kIsFinal) {
    int32_t* out_row = topk_indices + static_cast<int64_t>(m) * out_stride0;
    const bool aligned16 =
        ((reinterpret_cast<uintptr_t>(out_row) & 15u) == 0u) && ((topk & 3) == 0);
    if (aligned16) {
      int4* dst4 = reinterpret_cast<int4*>(out_row);
      const int4* src4 = reinterpret_cast<const int4*>(cptr);
      const int n4 = topk >> 2;
      for (int i = tid; i < n4; i += kSlabPruneThreads) {
        dst4[i] = src4[i];
      }
    } else {
      for (int i = tid; i < topk; i += kSlabPruneThreads) {
        out_row[i] = cptr[i];
      }
    }
  }
}

// ============================================================================
// KERNEL 4: Direct Paged Adaptive K-Parallel + BM_Q=4 Overflow Fixup Kernel
//   - Reads physical pages directly from kv_cache_u8 + block_table (ZERO gather!).
//   - Adaptive K-splits [2..128] using zero-alloc 2-slice virtual buffers carved
//     from dead staging tails [*, tail_off..cap-1].
//   - Supports BOTH forward and right-to-left (scan_rtl) scans AND multi-request
//     overflow groups (kMultiReq=true).
// ============================================================================
__device__ __forceinline__ int choose_fixup_k_splits(
    int n_ovf, int M_cur, int s_len, int topk, int cap, int defer_lim) {
  if (n_ovf <= 0) return 0;
  const int tail_off = fused_tail_off(topk, defer_lim);
  const int tail_len = cap - tail_off;
  if (2 * tail_len < topk + 512) return 1;
  const int num_vbufs = M_cur >> 1;
  if (num_vbufs < 2 * n_ovf) return 1;
  const int max_by_mem = num_vbufs / n_ovf;
  const int max_by_len = s_len >> 10;  // >= 1024 keys per K-split
  int ks = (max_by_mem < max_by_len) ? max_by_mem : max_by_len;
  const int q_groups = (n_ovf + 3) >> 2;  // BM_Q = 4
  int max_by_sm = (170 + q_groups - 1) / q_groups;
  if (max_by_sm < 1) max_by_sm = 1;
  if (ks > max_by_sm) ks = max_by_sm;
  if (ks > kFixupMaxKSplits) ks = kFixupMaxKSplits;
  return (ks >= 2) ? ks : 1;
}

template <bool kMultiReq, bool kUseSingleBarrierLdm = false>
__global__ void __launch_bounds__(kFixupThreads, 3) fp8_mqa_paged_slab_overflow_fixup_kernel(
    const uint8_t* __restrict__ q_fp8,
    const uint8_t* __restrict__ kv_cache_u8,
    const float* __restrict__ weights,
    const int32_t* __restrict__ block_table,
    const int32_t* __restrict__ row_starts,  // nullable -> 0
    const int32_t* __restrict__ row_ends,
    const int32_t* __restrict__ req_idx,     // non-null iff kMultiReq
    float* __restrict__ stage_vals,
    int32_t* __restrict__ stage_cols,
    int32_t* __restrict__ row_cnt,
    float* __restrict__ row_tau_f,
    int32_t* __restrict__ row_tau_st,
    const int32_t* __restrict__ overflow_rows,
    const int32_t* __restrict__ overflow_cnt,
    int32_t* __restrict__ split_cnt,
    int M_cur,
    int S_k,
    int num_reqs,
    int num_blocks,
    int max_num_blocks,
    int64_t kv_block_byte_stride,
    int64_t bt_stride0,
    int topk,
    int cap,
    int defer_lim,
    int slab_start,
    int slab_end) {
  const int n_ovf = *overflow_cnt;
  if (n_ovf <= 0) return;

  const int s_len = slab_end - slab_start;
  const int k_splits =
      choose_fixup_k_splits(n_ovf, M_cur, s_len, topk, cap, defer_lim);
  const int q_groups = (n_ovf + 3) >> 2;  // BM_Q = 4
  const int total_tasks = q_groups * k_splits;

  const int tid = static_cast<int>(threadIdx.x);
  const int warp_id = tid >> 5;       // 0..3 -> r_base = warp_id * 16
  const int lane = tid & 31;          // 0..31
  const int g = lane >> 2;            // 0..7
  const int t0 = lane & 3;            // 0..3
  const int j_lo = g >> 2;            // 0..1
  const int h_lo = g & 3;             // 0..3
  const int sub_id = lane >> 3;       // 0..3
  const int sub_lane = lane & 7;      // 0..7
  const int sub_shift = sub_id << 3;  // 0, 8, 16, 24
  const uint32_t sub_lt_mask = (1u << sub_lane) - 1u;
  const uint32_t lane_lt_mask = fused_lanemask_lt();

  const int r_base = warp_id << 4;
  const int my_j = (g >> 2) + (g & 2);                // 0..3
  const int my_col_off = ((g & 1) << 3) + (t0 << 1);  // 0, 2, ..., 14

  union FixupSmemUnion {
    alignas(128) uint32_t smem_k[kStages][kChunkWords];  // 24,576 B (alignas(128) for ldmatrix XOR)
    FusedPruneSmem9 s_prune;                             //  8,288 B
  };
  __shared__ FixupSmemUnion u;
  __shared__ int s_m[4];
  __shared__ int s_req[4];
  __shared__ int s_ks[4];
  __shared__ int s_k_lo[4];
  __shared__ int s_k_hi[4];
  __shared__ int s_cur_cnt[4];
  __shared__ int s_tau_st[4];
  __shared__ float s_tau_f[4];
  __shared__ int s_r0[4];
  __shared__ int s_r1[4];

  const int tail_off = fused_tail_off(topk, defer_lim);
  const int tail_len = cap - tail_off;
  const int len0 = (k_splits == 1) ? cap : tail_len;
  const int buf_cap = (k_splits == 1) ? cap : (tail_len << 1);
  const int prune_trig = buf_cap - 256;
  const int coalesce_trig =
      (buf_cap - 512 > topk) ? (buf_cap - 512) : prune_trig;

  const int total_tiles_slab = (s_len + 63) >> 6;
  const int tiles_per_split = (total_tiles_slab + k_splits - 1) / k_splits;

  #pragma unroll 1
  for (int task = static_cast<int>(blockIdx.x); task < total_tasks;
       task += static_cast<int>(gridDim.x)) {
    const int q_grp = task % q_groups;
    const int split = task / q_groups;
    const int g_base = q_grp << 2;
    const int n_grp = (n_ovf - g_base < 4) ? (n_ovf - g_base) : 4;

    const int sp_start =
        (k_splits == 1) ? slab_start : (slab_start + ((split * tiles_per_split) << 6));
    int sp_end =
        (k_splits == 1) ? slab_end : (slab_start + (((split + 1) * tiles_per_split) << 6));
    if (sp_end > slab_end) sp_end = slab_end;

    if (tid < 4) {
      if (tid < n_grp) {
        const int ovf_idx = g_base + tid;
        const int m = overflow_rows[ovf_idx];
        int req_m = 0;
        bool req_ok = true;
        if constexpr (kMultiReq) {
          req_m = __ldg(req_idx + m);
          req_ok = (req_m >= 0 && req_m < num_reqs);
        }
        if (req_ok) {
          const int ks = (row_starts != nullptr) ? __ldg(row_starts + m) : 0;
          const int ke_raw = __ldg(row_ends + m);
          const int eff_ks = (ks > 0) ? ks : 0;
          const int eff_ke = (ke_raw < S_k) ? ke_raw : S_k;
          const int k_lo = (eff_ks > sp_start) ? eff_ks : sp_start;
          const int k_hi = (eff_ke < sp_end) ? eff_ke : sp_end;
          s_m[tid] = m;
          s_req[tid] = req_m;
          s_ks[tid] = ks;
          s_k_lo[tid] = k_lo;
          s_k_hi[tid] = k_hi;
          s_cur_cnt[tid] = (k_splits == 1) ? row_cnt[m] : 0;
          s_tau_st[tid] = row_tau_st[m];
          s_tau_f[tid] = row_tau_f[m];
          if (k_splits >= 2) {
            const int v = ovf_idx * k_splits + split;
            s_r0[tid] = v << 1;
            s_r1[tid] = (v << 1) | 1;
          } else {
            s_r0[tid] = m;
            s_r1[tid] = m;
          }
        } else {
          s_m[tid] = -1;
          s_req[tid] = -1;
          s_ks[tid] = 0;
          s_k_lo[tid] = sp_end;
          s_k_hi[tid] = sp_start;
          s_cur_cnt[tid] = 0;
          s_tau_st[tid] = 3;
          s_tau_f[tid] = 0.0f;
          s_r0[tid] = 0;
          s_r1[tid] = 0;
        }
      } else {
        s_m[tid] = -1;
        s_req[tid] = -1;
        s_ks[tid] = 0;
        s_k_lo[tid] = sp_end;
        s_k_hi[tid] = sp_start;
        s_cur_cnt[tid] = 0;
        s_tau_st[tid] = 3;
        s_tau_f[tid] = 0.0f;
        s_r0[tid] = 0;
        s_r1[tid] = 0;
      }
    }
    __syncthreads();

    // Load the 4 overflow query rows (16 M-slots x 128 B) ONCE into 16 registers.
    uint32_t q_a0[4], q_a1[4], q_a2[4], q_a3[4];
    const int m_lo = s_m[j_lo];
    const int m_hi = s_m[j_lo + 2];

    float w_lo = 0.0f;
    if (m_lo >= 0) {
      const int64_t q_row_idx = static_cast<int64_t>(m_lo) * kHeads + h_lo;
      const uint32_t* q_ptr =
          reinterpret_cast<const uint32_t*>(q_fp8 + q_row_idx * kHeadDim);
      #pragma unroll
      for (int ks_i = 0; ks_i < 4; ++ks_i) {
        q_a0[ks_i] = __ldg(q_ptr + (ks_i << 3) + t0);
        q_a2[ks_i] = __ldg(q_ptr + (ks_i << 3) + 4 + t0);
      }
      w_lo = __ldg(weights + q_row_idx);
    } else {
      #pragma unroll
      for (int ks_i = 0; ks_i < 4; ++ks_i) {
        q_a0[ks_i] = 0u;
        q_a2[ks_i] = 0u;
      }
    }

    float w_hi = 0.0f;
    if (m_hi >= 0) {
      const int64_t q_row_idx = static_cast<int64_t>(m_hi) * kHeads + h_lo;
      const uint32_t* q_ptr =
          reinterpret_cast<const uint32_t*>(q_fp8 + q_row_idx * kHeadDim);
      #pragma unroll
      for (int ks_i = 0; ks_i < 4; ++ks_i) {
        q_a1[ks_i] = __ldg(q_ptr + (ks_i << 3) + t0);
        q_a3[ks_i] = __ldg(q_ptr + (ks_i << 3) + 4 + t0);
      }
      w_hi = __ldg(weights + q_row_idx);
    } else {
      #pragma unroll
      for (int ks_i = 0; ks_i < 4; ++ks_i) {
        q_a1[ks_i] = 0u;
        q_a3[ks_i] = 0u;
      }
    }

    const int my_m = s_m[my_j];
    const int my_req = s_req[my_j];
    const int my_ks = s_ks[my_j];
    const int my_k_lo = s_k_lo[my_j];
    const int my_k_hi = s_k_hi[my_j];

    const int64_t my_base0 = (my_m >= 0)
        ? ((k_splits == 1)
               ? (static_cast<int64_t>(my_m) * cap)
               : (static_cast<int64_t>(s_r0[my_j]) * cap + tail_off))
        : 0;
    const int64_t my_base1 = (my_m >= 0 && k_splits >= 2)
        ? (static_cast<int64_t>(s_r1[my_j]) * cap + tail_off)
        : my_base0;

    // Loop over distinct req_ids among the <= 4 rows (compile-time 1 pass when !kMultiReq!).
    const int max_req_passes = kMultiReq ? n_grp : 1;
    #pragma unroll 1
    for (int r_lead = 0; r_lead < max_req_passes; ++r_lead) {
      int cur_req = 0;
      if constexpr (kMultiReq) {
        if (s_m[r_lead] < 0) continue;
        cur_req = s_req[r_lead];
        bool seen = false;
        for (int prev = 0; prev < r_lead; ++prev) {
          if (s_m[prev] >= 0 && s_req[prev] == cur_req) {
            seen = true;
            break;
          }
        }
        if (seen) continue;
      }

      int tile_k_lo = sp_end;
      int tile_k_hi = sp_start;
      int warp_in_lo = sp_start;
      int warp_in_hi = sp_end;
      bool warp_all_active = true;
      bool scan_rtl = false;
      #pragma unroll
      for (int r = 0; r < 4; ++r) {
        const bool match_r =
            (s_m[r] >= 0) && (!kMultiReq || s_req[r] == cur_req) && (s_k_lo[r] < s_k_hi[r]);
        if (match_r) {
          if (s_k_lo[r] < tile_k_lo) tile_k_lo = s_k_lo[r];
          if (s_k_hi[r] > tile_k_hi) tile_k_hi = s_k_hi[r];
          if (s_k_lo[r] > warp_in_lo) warp_in_lo = s_k_lo[r];
          if (s_k_hi[r] < warp_in_hi) warp_in_hi = s_k_hi[r];
          if (s_tau_st[r] == 0) scan_rtl = true;
        } else {
          warp_all_active = false;
        }
      }

      const bool lane_in_req = (my_m >= 0) && (!kMultiReq || my_req == cur_req);
      int my_tau_st = s_tau_st[my_j];
      float my_tau_f = s_tau_f[my_j];
      bool warp_fast_tau =
          warp_all_active && __all_sync(0xFFFFFFFFu, my_tau_st == 2);

      if (tile_k_lo < tile_k_hi && sp_start < sp_end) {
        const int k_first_tile = tile_k_lo & ~63;
        const int k_last_tile = (tile_k_hi - 1) & ~63;
        const int n_iters = ((k_last_tile - k_first_tile) >> 6) + 1;
        const int k_tile0 = scan_rtl ? k_last_tile : k_first_tile;
        const int k_tile_step = scan_rtl ? -kChunkTokens : kChunkTokens;
        const int blk0 = k_tile0 >> 6;
        const int blk_step = scan_rtl ? -1 : 1;
        const int32_t* bt_row =
            block_table + (kMultiReq ? (static_cast<int64_t>(cur_req) * bt_stride0) : 0);

        auto load_fixup_phys = [&](int tile_idx) -> int {
          if (tile_idx < 0 || tile_idx >= n_iters) return -1;
          const int k_blk = blk0 + tile_idx * blk_step;
          return (k_blk >= 0 && k_blk < max_num_blocks) ? __ldg(bt_row + k_blk) : -1;
        };

        auto issue_fixup_phys = [&](int stage_idx, int phys_blk) {
          const bool valid_blk = (phys_blk >= 0 && phys_blk < num_blocks);
          const uint8_t* blk_ptr =
              valid_blk
                  ? (kv_cache_u8 + static_cast<int64_t>(phys_blk) * kv_block_byte_stride)
                  : kv_cache_u8;
          issue_load_k64_paged_swizzled_128(
              u.smem_k[stage_idx], blk_ptr, valid_blk, tid);
        };

        int p0 = load_fixup_phys(0);
        int p1 = load_fixup_phys(1);
        int p2 = load_fixup_phys(2);

        // 3-stage cp.async prologue (stages 0 & 1)
        issue_fixup_phys(0, p0);
        cp_async_commit_group();
        if (1 < n_iters) issue_fixup_phys(1, p1);
        cp_async_commit_group();

        int cur_stage = 0;
        int nxt_stage = kStages - 1;
        #pragma unroll 1
        for (int iter = 0; iter < n_iters; ++iter) {
          int cur_p0;
          int p3 = -1;
          if constexpr (kUseSingleBarrierLdm) {
            cp_async_wait_group<1>();
            __syncthreads();

            const int prefetch_iter = iter + (kStages - 1);
            if (prefetch_iter < n_iters) {
              issue_fixup_phys(nxt_stage, p2);
            }
            cp_async_commit_group();

            cur_p0 = p0;
            p0 = p1;
            p1 = p2;
            p2 = load_fixup_phys(iter + kStages);
          } else {
            const int prefetch_iter = iter + (kStages - 1);
            if (prefetch_iter < n_iters) {
              issue_fixup_phys(nxt_stage, p2);
            }
            cp_async_commit_group();
            p3 = load_fixup_phys(iter + kStages);

            cp_async_wait_group<kStages - 1>();
            __syncthreads();
            cur_p0 = p0;
          }

          const int k_base = k_tile0 + iter * k_tile_step;
          const bool cur_valid = (cur_p0 >= 0 && cur_p0 < num_blocks);
          const float* scale_ptr =
              cur_valid
                  ? reinterpret_cast<const float*>(
                        kv_cache_u8 + static_cast<int64_t>(cur_p0) * kv_block_byte_stride +
                        kScaleByteOffset)
                  : nullptr;
          const bool fast_in_tile =
              warp_fast_tau &&
              (k_base >= warp_in_lo) && (k_base + kChunkTokens <= warp_in_hi);

          if (fast_in_tile) {
            float out_v0, out_v1;
            warp_compute_16k_4h_paged_f2<kUseSingleBarrierLdm>(
                u.smem_k[cur_stage], r_base, scale_ptr,
                q_a0, q_a1, q_a2, q_a3, w_lo, w_hi, g, t0, out_v0, out_v1);
            const bool p_ok0 = (out_v0 > my_tau_f);
            const bool p_ok1 = (out_v1 > my_tau_f);
            if (__any_sync(0xFFFFFFFFu, p_ok0 | p_ok1)) {
              const uint32_t m0 = __ballot_sync(0xFFFFFFFFu, p_ok0);
              const uint32_t m1 = __ballot_sync(0xFFFFFFFFu, p_ok1);
              const uint32_t sm0 = (m0 >> sub_shift) & 0xFFu;
              const uint32_t sm1 = (m1 >> sub_shift) & 0xFFu;
              const int cnt0 = __popc(sm0);
              const int cnt1 = __popc(sm1);
              const int total_add = cnt0 + cnt1;
              int base = 0;
              if (sub_lane == 0 && total_add > 0) {
                base = atomicAdd(&s_cur_cnt[my_j], total_add);
              }
              base = __shfl_sync(0xFFFFFFFFu, base, sub_shift);
              const int k0 = k_base + r_base + my_col_off;
              if (p_ok0) {
                const int pos = base + __popc(sm0 & sub_lt_mask);
                const int64_t off =
                    (pos < len0) ? (my_base0 + pos) : (my_base1 + (pos - len0));
                stage_vals[off] = out_v0;
                stage_cols[off] = k0 - my_ks;
              }
              if (p_ok1) {
                const int pos = base + cnt0 + __popc(sm1 & sub_lt_mask);
                const int64_t off =
                    (pos < len0) ? (my_base0 + pos) : (my_base1 + (pos - len0));
                stage_vals[off] = out_v1;
                stage_cols[off] = k0 + 1 - my_ks;
              }
            }
          } else {
            float out_v0, out_v1;
            warp_compute_16k_4h_paged_f2<kUseSingleBarrierLdm>(
                u.smem_k[cur_stage], r_base, scale_ptr,
                q_a0, q_a1, q_a2, q_a3, w_lo, w_hi, g, t0, out_v0, out_v1);
            const int k0 = k_base + r_base + my_col_off;
            const int k1 = k0 + 1;
            const bool in0 = lane_in_req && (k0 >= my_k_lo && k0 < my_k_hi);
            const bool in1 = lane_in_req && (k1 >= my_k_lo && k1 < my_k_hi);
            bool p_ok0, p_ok1;
            if (my_tau_st == 2) {
              p_ok0 = in0 && (out_v0 > my_tau_f);
              p_ok1 = in1 && (out_v1 > my_tau_f);
            } else if (my_tau_st == 0) {
              p_ok0 = in0;
              p_ok1 = in1;
            } else if (my_tau_st == 1) {
              p_ok0 = in0 && (out_v0 == out_v0);
              p_ok1 = in1 && (out_v1 == out_v1);
            } else {
              p_ok0 = false;
              p_ok1 = false;
            }
            if (__any_sync(0xFFFFFFFFu, p_ok0 | p_ok1)) {
              const uint32_t m0 = __ballot_sync(0xFFFFFFFFu, p_ok0);
              const uint32_t m1 = __ballot_sync(0xFFFFFFFFu, p_ok1);
              const uint32_t sm0 = (m0 >> sub_shift) & 0xFFu;
              const uint32_t sm1 = (m1 >> sub_shift) & 0xFFu;
              const int cnt0 = __popc(sm0);
              const int cnt1 = __popc(sm1);
              const int total_add = cnt0 + cnt1;
              int base = 0;
              if (sub_lane == 0 && total_add > 0) {
                base = atomicAdd(&s_cur_cnt[my_j], total_add);
              }
              base = __shfl_sync(0xFFFFFFFFu, base, sub_shift);
              if (p_ok0) {
                const int pos = base + __popc(sm0 & sub_lt_mask);
                const int64_t off =
                    (pos < len0) ? (my_base0 + pos) : (my_base1 + (pos - len0));
                stage_vals[off] = out_v0;
                stage_cols[off] = k0 - my_ks;
              }
              if (p_ok1) {
                const int pos = base + cnt0 + __popc(sm1 & sub_lt_mask);
                const int64_t off =
                    (pos < len0) ? (my_base0 + pos) : (my_base1 + (pos - len0));
                stage_vals[off] = out_v1;
                stage_cols[off] = k1 - my_ks;
              }
            }
          }
          if constexpr (!kUseSingleBarrierLdm) {
            __syncthreads();
          }

          bool did_prune = false;
          if (((iter & 3) == 3) && (iter + 1 < n_iters)) {
            if constexpr (kUseSingleBarrierLdm) {
              // Ensure all warps' atomicAdd(&s_cur_cnt[my_j], ...) are visible before
              // checking need_prune (only 1 extra barrier every 4th iteration!).
              __syncthreads();
            }
            const bool need_prune =
                (s_cur_cnt[0] > prune_trig) || (s_cur_cnt[1] > prune_trig) ||
                (s_cur_cnt[2] > prune_trig) || (s_cur_cnt[3] > prune_trig);
            if (need_prune) {
              did_prune = true;
              cp_async_wait_all();
              __syncthreads();
              #pragma unroll 1
              for (int r = 0; r < n_grp; ++r) {
                const int cnt_r = s_cur_cnt[r];
                if (cnt_r > coalesce_trig) {
                  const int64_t b0 = (k_splits == 1)
                      ? (static_cast<int64_t>(s_m[r]) * cap)
                      : (static_cast<int64_t>(s_r0[r]) * cap + tail_off);
                  const int64_t b1 = (k_splits == 1)
                      ? b0
                      : (static_cast<int64_t>(s_r1[r]) * cap + tail_off);
                  const uint32_t new_tau = block_prune_vbuf_inplace<kFixupThreads>(
                      u.s_prune, stage_vals + b0, stage_cols + b0,
                      stage_vals + b1, stage_cols + b1, len0,
                      cnt_r, topk, tid, lane, warp_id, lane_lt_mask);
                  if (tid == 0) {
                    s_cur_cnt[r] = topk;
                    if (new_tau == 0u) {
                      s_tau_st[r] = 1;
                      s_tau_f[r] = 0.0f;
                    } else {
                      s_tau_st[r] = 2;
                      s_tau_f[r] = fused_ordered_u32_to_float(new_tau);
                    }
                  }
                  __syncthreads();
                }
              }
              my_tau_st = s_tau_st[my_j];
              my_tau_f = s_tau_f[my_j];
              warp_fast_tau =
                  warp_all_active && __all_sync(0xFFFFFFFFu, my_tau_st == 2);
              // Re-prime 3-stage cp.async pipeline for iter + 1 and iter + 2.
              // When kUseSingleBarrierLdm==true, (p0, p1) already hold (iter+1, iter+2).
              const int re_p0 = kUseSingleBarrierLdm ? p0 : p1;
              const int re_p1 = kUseSingleBarrierLdm ? p1 : p2;
              issue_fixup_phys(0, re_p0);
              cp_async_commit_group();
              if (iter + 2 < n_iters) issue_fixup_phys(1, re_p1);
              cp_async_commit_group();
              cur_stage = 0;
              nxt_stage = kStages - 1;
            }
          }
          if constexpr (!kUseSingleBarrierLdm) {
            p0 = p1;
            p1 = p2;
            p2 = p3;
          }
          if (!did_prune) {
            cur_stage = (cur_stage + 1 == kStages) ? 0 : (cur_stage + 1);
            nxt_stage = (nxt_stage + 1 == kStages) ? 0 : (nxt_stage + 1);
          }
        }

        cp_async_wait_all();
        __syncthreads();
      }
    }

    if (k_splits >= 2) {
      if (tid < n_grp) {
        split_cnt[(g_base + tid) * k_splits + split] = s_cur_cnt[tid];
      }
    } else {
      if (tid < n_grp && s_m[tid] >= 0) {
        const int mr = s_m[tid];
        row_cnt[mr] = s_cur_cnt[tid];
        row_tau_st[mr] = s_tau_st[tid];
        row_tau_f[mr] = s_tau_f[tid];
      }
    }
    __syncthreads();
  }
}

// ============================================================================
// KERNEL 5: Stage-C2 Overflow Merge & Parallel Finalize Kernel (128T/row)
// ============================================================================
template <bool kIsFinal>
__global__ void __launch_bounds__(kSlabPruneThreads, 8) fp8_mqa_paged_slab_overflow_merge_kernel(
    float* __restrict__ stage_vals,
    int32_t* __restrict__ stage_cols,
    int32_t* __restrict__ row_cnt,
    int32_t* __restrict__ row_prev_cnt,
    float* __restrict__ row_tau_f,
    int32_t* __restrict__ row_tau_st,
    const int32_t* __restrict__ overflow_rows,
    const int32_t* __restrict__ overflow_cnt,
    const int32_t* __restrict__ split_cnt,
    int32_t* __restrict__ topk_indices,
    int M_cur,
    int topk,
    int cap,
    int defer_lim,
    int s_len,
    int64_t out_stride0) {
  const int n_ovf = *overflow_cnt;
  if (n_ovf <= 0) return;
  const int k_splits =
      choose_fixup_k_splits(n_ovf, M_cur, s_len, topk, cap, defer_lim);

  constexpr int kThreads = kSlabPruneThreads;
  const int tid = static_cast<int>(threadIdx.x);
  const int lane = tid & 31;
  const int warp_id = tid >> 5;
  const uint32_t lane_lt_mask = fused_lanemask_lt();

  const int tail_off = fused_tail_off(topk, defer_lim);
  const int tail_len = cap - tail_off;

  __shared__ FusedPruneSmem9 s;
  __shared__ int s_sp_cnt[kFixupMaxKSplits];
  __shared__ int s_total_new;

  #pragma unroll 1
  for (int idx = static_cast<int>(blockIdx.x); idx < n_ovf;
       idx += static_cast<int>(gridDim.x)) {
    const int m = overflow_rows[idx];
    const int prev_cnt = row_cnt[m];
    const int64_t m_off = static_cast<int64_t>(m) * cap;
    float* row_v = stage_vals + m_off;
    int32_t* row_c = stage_cols + m_off;

    if (k_splits == 1) {
      int final_cnt = prev_cnt;
      if (prev_cnt > topk) {
        const uint32_t new_tau = block_prune_vbuf_inplace<kThreads>(
            s, row_v, row_c, row_v, row_c, cap, prev_cnt, topk,
            tid, lane, warp_id, lane_lt_mask);
        final_cnt = topk;
        if (tid == 0) {
          row_cnt[m] = topk;
          row_prev_cnt[m] = topk;
          if (new_tau == 0u) {
            row_tau_st[m] = 1;
            row_tau_f[m] = 0.0f;
          } else {
            row_tau_st[m] = 2;
            row_tau_f[m] = fused_ordered_u32_to_float(new_tau);
          }
        }
      } else {
        if (prev_cnt == topk && row_tau_st[m] == 0) {
          uint32_t local_min = 0xFFFFFFFFu;
          for (int i = tid; i < topk; i += kThreads) {
            local_min = min(local_min, fused_float_to_ordered_u32(row_v[i]));
          }
          const uint32_t tau_u32 = fused_block_reduce_min_u32<kThreads>(
              local_min, s.warp_buf, lane, warp_id);
          if (tid == 0) {
            if (tau_u32 == 0u) {
              row_tau_st[m] = 1;
              row_tau_f[m] = 0.0f;
            } else {
              row_tau_st[m] = 2;
              row_tau_f[m] = fused_ordered_u32_to_float(tau_u32);
            }
          }
        }
        if (tid == 0) row_prev_cnt[m] = prev_cnt;
      }
      if constexpr (kIsFinal) {
        int32_t* out_row = topk_indices + static_cast<int64_t>(m) * out_stride0;
        const bool aligned16 = (final_cnt == topk) &&
            ((reinterpret_cast<uintptr_t>(out_row) & 15u) == 0u) && ((topk & 3) == 0);
        if (aligned16) {
          int4* dst4 = reinterpret_cast<int4*>(out_row);
          const int4* src4 = reinterpret_cast<const int4*>(row_c);
          const int n4 = topk >> 2;
          for (int i = tid; i < n4; i += kThreads) {
            dst4[i] = src4[i];
          }
        } else {
          for (int i = tid; i < topk; i += kThreads) {
            out_row[i] = (i < final_cnt) ? row_c[i] : -1;
          }
        }
      }
      __syncthreads();
      continue;
    }

    if (tid < k_splits) {
      s_sp_cnt[tid] = split_cnt[idx * k_splits + tid];
    }
    __syncthreads();
    if (tid == 0) {
      int sum = 0;
      for (int sp = 0; sp < k_splits; ++sp) sum += s_sp_cnt[sp];
      s_total_new = sum;
    }
    __syncthreads();

    const int total_new = s_total_new;
    const int total_cnt = prev_cnt + total_new;

    if (total_cnt <= topk) {
      int dst_off = prev_cnt;
      #pragma unroll 1
      for (int sp = 0; sp < k_splits; ++sp) {
        const int cs = s_sp_cnt[sp];
        if (cs <= 0) continue;
        const int v = idx * k_splits + sp;
        const int64_t b0 = static_cast<int64_t>(v << 1) * cap + tail_off;
        const int64_t b1 = static_cast<int64_t>((v << 1) | 1) * cap + tail_off;
        for (int i = tid; i < cs; i += kThreads) {
          const int64_t src = (i < tail_len) ? (b0 + i) : (b1 + (i - tail_len));
          row_v[dst_off + i] = stage_vals[src];
          row_c[dst_off + i] = stage_cols[src];
        }
        dst_off += cs;
      }
      __syncthreads();
      if (total_cnt == topk && row_tau_st[m] == 0) {
        uint32_t local_min = 0xFFFFFFFFu;
        for (int i = tid; i < topk; i += kThreads) {
          local_min = min(local_min, fused_float_to_ordered_u32(row_v[i]));
        }
        const uint32_t tau_u32 = fused_block_reduce_min_u32<kThreads>(
            local_min, s.warp_buf, lane, warp_id);
        if (tid == 0) {
          if (tau_u32 == 0u) {
            row_tau_st[m] = 1;
            row_tau_f[m] = 0.0f;
          } else {
            row_tau_st[m] = 2;
            row_tau_f[m] = fused_ordered_u32_to_float(tau_u32);
          }
        }
      }
      if (tid == 0) {
        row_cnt[m] = total_cnt;
        row_prev_cnt[m] = total_cnt;
      }
      if constexpr (kIsFinal) {
        int32_t* out_row = topk_indices + static_cast<int64_t>(m) * out_stride0;
        for (int i = tid; i < topk; i += kThreads) {
          out_row[i] = (i < total_cnt) ? row_c[i] : -1;
        }
      }
      __syncthreads();
      continue;
    }

    // total_cnt > topk: 3-pass exact read-only-vbuf in-place merge into [0..topk-1].
    uint4* h4 = reinterpret_cast<uint4*>(&s.u.hist9[0][0]);
    #pragma unroll
    for (int b = tid; b < (4 * kPruneBins9) / 4; b += kThreads) {
      h4[b] = make_uint4(0u, 0u, 0u, 0u);
    }
    __syncthreads();

    const int rep = warp_id & 3;
    uint32_t* my_h = &s.u.hist9[rep][0];
    const uint32_t xor_k =
        (rep == 0) ? 0u : ((rep == 1) ? 7u : ((rep == 2) ? 13u : 19u));

    if (prev_cnt > 0) {
      fused_hist9_accumulate_seg<kThreads>(my_h, xor_k, row_v, prev_cnt, tid, lane);
    }
    #pragma unroll 1
    for (int sp = 0; sp < k_splits; ++sp) {
      const int cs = s_sp_cnt[sp];
      if (cs <= 0) continue;
      const int v = idx * k_splits + sp;
      const int64_t b0 = static_cast<int64_t>(v << 1) * cap + tail_off;
      const int n0 = (cs < tail_len) ? cs : tail_len;
      fused_hist9_accumulate_seg<kThreads>(my_h, xor_k, stage_vals + b0, n0, tid, lane);
      if (cs > tail_len) {
        const int64_t b1 = static_cast<int64_t>((v << 1) | 1) * cap + tail_off;
        fused_hist9_accumulate_seg<kThreads>(
            my_h, xor_k, stage_vals + b1, cs - tail_len, tid, lane);
      }
    }
    __syncthreads();

    uint32_t piv9 = 0u, gt9 = 0u, eq9 = 0u;
    fused_find_pivot_bin9<kThreads>(
        s.u.hist9, s.warp_buf, static_cast<uint32_t>(topk), tid, lane, warp_id,
        &s.pivot_bin, &s.gt_count, &s.eq_count, piv9, gt9, eq9);

    uint32_t rem = static_cast<uint32_t>(topk) - gt9;
    const bool exact_bin9 = (rem == eq9);
    bool exact_u32 = false;
    uint32_t cutoff_u32 = 0u;

    if (!exact_bin9) {
      uint32_t local_min = 0xFFFFFFFFu;
      uint32_t local_max = 0u;
      const bool use_smem_cand = (eq9 <= static_cast<uint32_t>(kPruneSmemCandCap));
      if (use_smem_cand) {
        if (tid == 0) s.cand_cnt = 0u;
        __syncthreads();
      }
      auto scan_cand_seg = [&](const float* ptr, int seg_n) {
        const int n_iters = (seg_n + kThreads - 1) / kThreads;
        #pragma unroll 1
        for (int it = 0; it < n_iters; ++it) {
          const int i = it * kThreads + tid;
          const bool valid = (i < seg_n);
          bool hit = false;
          uint32_t k = 0u;
          if (valid) {
            const float fv = ptr[i];
            if (fused_float_to_bin9(fv) == piv9) {
              hit = true;
              k = fused_float_to_ordered_u32(fv);
              local_min = min(local_min, k);
              local_max = max(local_max, k);
            }
          }
          if (use_smem_cand) {
            const uint32_t hmask = __ballot_sync(0xFFFFFFFFu, hit);
            if (hmask != 0u) {
              const int leader = __ffs(hmask) - 1;
              uint32_t base = 0u;
              if (lane == leader) {
                base = atomicAdd(&s.cand_cnt, static_cast<uint32_t>(__popc(hmask)));
              }
              base = __shfl_sync(0xFFFFFFFFu, base, leader);
              if (hit) {
                s.u.ref.cand_u32[base + static_cast<uint32_t>(__popc(hmask & lane_lt_mask))] = k;
              }
            }
          }
        }
      };

      if (prev_cnt > 0) scan_cand_seg(row_v, prev_cnt);
      #pragma unroll 1
      for (int sp = 0; sp < k_splits; ++sp) {
        const int cs = s_sp_cnt[sp];
        if (cs <= 0) continue;
        const int v = idx * k_splits + sp;
        const int64_t b0 = static_cast<int64_t>(v << 1) * cap + tail_off;
        const int n0 = (cs < tail_len) ? cs : tail_len;
        scan_cand_seg(stage_vals + b0, n0);
        if (cs > tail_len) {
          const int64_t b1 = static_cast<int64_t>((v << 1) | 1) * cap + tail_off;
          scan_cand_seg(stage_vals + b1, cs - tail_len);
        }
      }

      uint32_t bmin = 0u, bmax = 0u;
      fused_block_reduce_minmax_u32<kThreads>(
          local_min, local_max, s.warp_buf, lane, warp_id, bmin, bmax);
      const uint32_t diff_bits = bmin ^ bmax;

      if (diff_bits == 0u) {
        cutoff_u32 = bmin;
      } else if (use_smem_cand && eq9 <= 32u) {
        if (warp_id == 0) {
          uint32_t c_u32 = 0u, n_rem = 0u, ex_f = 0u;
          fused_warp_bitonic_select_le32(
              s.u.ref.cand_u32, eq9, rem, lane, c_u32, n_rem, ex_f);
          if (lane == 0) {
            s.pivot_bin = c_u32;
            s.gt_count = n_rem;
            s.eq_count = ex_f;
          }
        }
        __syncthreads();
        cutoff_u32 = s.pivot_bin;
        rem = s.gt_count;
        exact_u32 = (s.eq_count != 0u);
        __syncthreads();
      } else {
        const int top_bit = 31 - __clz(diff_bits);
        uint32_t prefix_mask = (top_bit == 31) ? 0u : (~0u << (top_bit + 1));
        uint32_t prefix = bmin & prefix_mask;
        int shift = (top_bit >= 7) ? (top_bit - 7) : 0;
        uint32_t* my_h256 = &s.u.ref.hist256[warp_id & 1][0];

        #pragma unroll 1
        while (true) {
          uint4* h256_4 = reinterpret_cast<uint4*>(&s.u.ref.hist256[0][0]);
          #pragma unroll
          for (int b = tid; b < 128; b += kThreads) {
            h256_4[b] = make_uint4(0u, 0u, 0u, 0u);
          }
          __syncthreads();

          if (use_smem_cand) {
            const int n_c = static_cast<int>(eq9);
            #pragma unroll 1
            for (int i = tid; i < n_c; i += kThreads) {
              const uint32_t k = s.u.ref.cand_u32[i];
              if ((k & prefix_mask) == prefix) {
                atomicAdd(&my_h256[(k >> shift) & 0xFFu], 1u);
              }
            }
          } else {
            auto hist_ref_seg = [&](const float* ptr, int seg_n) {
              #pragma unroll 1
              for (int i = tid; i < seg_n; i += kThreads) {
                const float fv = ptr[i];
                if (fused_float_to_bin9(fv) == piv9) {
                  const uint32_t k = fused_float_to_ordered_u32(fv);
                  if ((k & prefix_mask) == prefix) {
                    atomicAdd(&my_h256[(k >> shift) & 0xFFu], 1u);
                  }
                }
              }
            };
            if (prev_cnt > 0) hist_ref_seg(row_v, prev_cnt);
            #pragma unroll 1
            for (int sp = 0; sp < k_splits; ++sp) {
              const int cs = s_sp_cnt[sp];
              if (cs <= 0) continue;
              const int v = idx * k_splits + sp;
              const int64_t b0 = static_cast<int64_t>(v << 1) * cap + tail_off;
              const int n0 = (cs < tail_len) ? cs : tail_len;
              hist_ref_seg(stage_vals + b0, n0);
              if (cs > tail_len) {
                const int64_t b1 = static_cast<int64_t>((v << 1) | 1) * cap + tail_off;
                hist_ref_seg(stage_vals + b1, cs - tail_len);
              }
            }
          }
          __syncthreads();

          uint32_t piv = 0u, gt = 0u, eq = 0u;
          fused_find_pivot_256_2way<kThreads>(
              s.u.ref.hist256, s.warp_buf, rem, tid, lane, warp_id,
              &s.pivot_bin, &s.gt_count, &s.eq_count, piv, gt, eq);
          rem -= gt;
          const uint32_t byte_mask = 0xFFu << shift;
          prefix = (prefix & ~byte_mask) | ((piv << shift) & byte_mask);
          prefix_mask |= byte_mask;
          if (rem == eq) {
            exact_u32 = true;
            cutoff_u32 = prefix;
            break;
          }
          if (shift == 0) {
            cutoff_u32 = prefix;
            break;
          }
          shift = (shift >= 8) ? (shift - 8) : 0;
        }
      }
    }

    if (tid == 0) {
      s.drop_cnt = 0u;
      s.prom_cnt = 0u;
      s.eq_taken = 0u;
    }
    __syncthreads();

    uint32_t new_tau_u32 = cutoff_u32;
    const int n_lo_iters = (topk + kThreads - 1) / kThreads;

    if (exact_bin9 || exact_u32) {
      uint32_t kept_min_u32 = 0xFFFFFFFFu;
      #pragma unroll 1
      for (int it = 0; it < n_lo_iters; ++it) {
        const int i = it * kThreads + tid;
        const bool in_topk = (i < topk);
        bool keep = false;
        if (i < prev_cnt) {
          const float fv = row_v[i];
          const uint32_t b9 = fused_float_to_bin9(fv);
          if (exact_bin9) {
            keep = (b9 >= piv9);
          } else {
            keep = (b9 > piv9) ||
                   (b9 == piv9 && fused_float_to_ordered_u32(fv) >= cutoff_u32);
          }
          if (keep) kept_min_u32 = min(kept_min_u32, fused_float_to_ordered_u32(fv));
        }
        const bool drop = in_topk && !keep;
        const uint32_t dmask = __ballot_sync(0xFFFFFFFFu, drop);
        if (dmask != 0u) {
          const int leader = __ffs(dmask) - 1;
          uint32_t base = 0u;
          if (lane == leader) {
            base = atomicAdd(&s.drop_cnt, static_cast<uint32_t>(__popc(dmask)));
          }
          base = __shfl_sync(0xFFFFFFFFu, base, leader);
          if (drop) {
            s.u.free_slot[base + static_cast<uint32_t>(__popc(dmask & lane_lt_mask))] =
                static_cast<uint16_t>(i);
          }
        }
      }
      __syncthreads();

      auto prom_seg = [&](const float* vp, const int32_t* cp, int seg_n) {
        const int n_iters = (seg_n + kThreads - 1) / kThreads;
        #pragma unroll 1
        for (int it = 0; it < n_iters; ++it) {
          const int i = it * kThreads + tid;
          const bool valid = (i < seg_n);
          float fv = 0.0f;
          bool prom = false;
          if (valid) {
            fv = vp[i];
            const uint32_t b9 = fused_float_to_bin9(fv);
            if (exact_bin9) {
              prom = (b9 >= piv9);
            } else {
              prom = (b9 > piv9) ||
                     (b9 == piv9 && fused_float_to_ordered_u32(fv) >= cutoff_u32);
            }
            if (prom) kept_min_u32 = min(kept_min_u32, fused_float_to_ordered_u32(fv));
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
              const uint16_t slot =
                  s.u.free_slot[base + static_cast<uint32_t>(__popc(pmask & lane_lt_mask))];
              row_v[slot] = fv;
              row_c[slot] = cp[i];
            }
          }
        }
      };

      if (prev_cnt > topk) {
        prom_seg(row_v + topk, row_c + topk, prev_cnt - topk);
      }
      #pragma unroll 1
      for (int sp = 0; sp < k_splits; ++sp) {
        const int cs = s_sp_cnt[sp];
        if (cs <= 0) continue;
        const int v = idx * k_splits + sp;
        const int64_t b0 = static_cast<int64_t>(v << 1) * cap + tail_off;
        const int n0 = (cs < tail_len) ? cs : tail_len;
        prom_seg(stage_vals + b0, stage_cols + b0, n0);
        if (cs > tail_len) {
          const int64_t b1 = static_cast<int64_t>((v << 1) | 1) * cap + tail_off;
          prom_seg(stage_vals + b1, stage_cols + b1, cs - tail_len);
        }
      }
      __syncthreads();
      new_tau_u32 = fused_block_reduce_min_u32<kThreads>(
          kept_min_u32, s.warp_buf, lane, warp_id);
    } else {
      #pragma unroll 1
      for (int it = 0; it < n_lo_iters; ++it) {
        const int i = it * kThreads + tid;
        const bool in_topk = (i < topk);
        const bool valid = (i < prev_cnt);
        const uint32_t k = valid ? fused_float_to_ordered_u32(row_v[i]) : 0u;
        bool keep = valid && (k > cutoff_u32);
        const bool is_eq = valid && (k == cutoff_u32);
        const uint32_t eq_mask = __ballot_sync(0xFFFFFFFFu, is_eq);
        if (eq_mask != 0u) {
          const int leader = __ffs(eq_mask) - 1;
          uint32_t base_tkt = 0u;
          if (lane == leader) {
            base_tkt = atomicAdd(&s.eq_taken, static_cast<uint32_t>(__popc(eq_mask)));
          }
          base_tkt = __shfl_sync(0xFFFFFFFFu, base_tkt, leader);
          if (is_eq && base_tkt + static_cast<uint32_t>(__popc(eq_mask & lane_lt_mask)) < rem) {
            keep = true;
          }
        }
        const bool drop = in_topk && !keep;
        const uint32_t dmask = __ballot_sync(0xFFFFFFFFu, drop);
        if (dmask != 0u) {
          const int leader = __ffs(dmask) - 1;
          uint32_t base = 0u;
          if (lane == leader) {
            base = atomicAdd(&s.drop_cnt, static_cast<uint32_t>(__popc(dmask)));
          }
          base = __shfl_sync(0xFFFFFFFFu, base, leader);
          if (drop) {
            s.u.free_slot[base + static_cast<uint32_t>(__popc(dmask & lane_lt_mask))] =
                static_cast<uint16_t>(i);
          }
        }
      }
      __syncthreads();

      auto prom_tie_seg = [&](const float* vp, const int32_t* cp, int seg_n) {
        const int n_iters = (seg_n + kThreads - 1) / kThreads;
        #pragma unroll 1
        for (int it = 0; it < n_iters; ++it) {
          const int i = it * kThreads + tid;
          const bool valid = (i < seg_n);
          float fv = 0.0f;
          uint32_t k = 0u;
          if (valid) {
            fv = vp[i];
            k = fused_float_to_ordered_u32(fv);
          }
          bool prom = valid && (k > cutoff_u32);
          const bool is_eq = valid && (k == cutoff_u32);
          const uint32_t eq_mask = __ballot_sync(0xFFFFFFFFu, is_eq);
          if (eq_mask != 0u) {
            const int leader = __ffs(eq_mask) - 1;
            uint32_t base_tkt = 0u;
            if (lane == leader) {
              base_tkt = atomicAdd(&s.eq_taken, static_cast<uint32_t>(__popc(eq_mask)));
            }
            base_tkt = __shfl_sync(0xFFFFFFFFu, base_tkt, leader);
            if (is_eq && base_tkt + static_cast<uint32_t>(__popc(eq_mask & lane_lt_mask)) < rem) {
              prom = true;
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
              const uint16_t slot =
                  s.u.free_slot[base + static_cast<uint32_t>(__popc(pmask & lane_lt_mask))];
              row_v[slot] = fv;
              row_c[slot] = cp[i];
            }
          }
        }
      };

      if (prev_cnt > topk) {
        prom_tie_seg(row_v + topk, row_c + topk, prev_cnt - topk);
      }
      #pragma unroll 1
      for (int sp = 0; sp < k_splits; ++sp) {
        const int cs = s_sp_cnt[sp];
        if (cs <= 0) continue;
        const int v = idx * k_splits + sp;
        const int64_t b0 = static_cast<int64_t>(v << 1) * cap + tail_off;
        const int n0 = (cs < tail_len) ? cs : tail_len;
        prom_tie_seg(stage_vals + b0, stage_cols + b0, n0);
        if (cs > tail_len) {
          const int64_t b1 = static_cast<int64_t>((v << 1) | 1) * cap + tail_off;
          prom_tie_seg(stage_vals + b1, stage_cols + b1, cs - tail_len);
        }
      }
      __syncthreads();
    }

    if (tid == 0) {
      row_cnt[m] = topk;
      row_prev_cnt[m] = topk;
      if (new_tau_u32 == 0u) {
        row_tau_st[m] = 1;
        row_tau_f[m] = 0.0f;
      } else {
        row_tau_st[m] = 2;
        row_tau_f[m] = fused_ordered_u32_to_float(new_tau_u32);
      }
    }
    if constexpr (kIsFinal) {
      int32_t* out_row = topk_indices + static_cast<int64_t>(m) * out_stride0;
      const bool aligned16 =
          ((reinterpret_cast<uintptr_t>(out_row) & 15u) == 0u) && ((topk & 3) == 0);
      if (aligned16) {
        int4* dst4 = reinterpret_cast<int4*>(out_row);
        const int4* src4 = reinterpret_cast<const int4*>(row_c);
        const int n4 = topk >> 2;
        for (int i = tid; i < n4; i += kThreads) {
          dst4[i] = src4[i];
        }
      } else {
        for (int i = tid; i < topk; i += kThreads) {
          out_row[i] = row_c[i];
        }
      }
    }
    __syncthreads();
  }
}

// ============================================================================
// Host C++ Entrypoint 1: Direct Paged FP8 4H Fused Top-K Prefill
// ============================================================================
void fp8_mqa_logits_4h_paged_fused_topk_sm120(
    const torch::Tensor& q_fp8,
    const torch::Tensor& kv_cache_u8,
    const torch::Tensor& weights,
    const torch::Tensor& block_table,
    const torch::Tensor& row_ends,
    torch::Tensor& topk_indices,
    int64_t max_seqlen_k,
    int64_t topk_arg = -1,
    c10::optional<torch::Tensor> row_starts = c10::nullopt,
    c10::optional<torch::Tensor> req_idx = c10::nullopt,
    c10::optional<torch::Tensor> out_overflow_cnt = c10::nullopt) {
  TORCH_CHECK(q_fp8.is_cuda() && kv_cache_u8.is_cuda() && weights.is_cuda() &&
                  block_table.is_cuda() && row_ends.is_cuda() &&
                  topk_indices.is_cuda(),
              "fp8_mqa_logits_4h_paged_fused_topk_sm120: all tensors must be on CUDA");
  const int dev = q_fp8.get_device();
  TORCH_CHECK(kv_cache_u8.get_device() == dev && weights.get_device() == dev &&
                  block_table.get_device() == dev && row_ends.get_device() == dev &&
                  topk_indices.get_device() == dev,
              "fp8_mqa_logits_4h_paged_fused_topk_sm120: all tensors must be on the same CUDA device");

  TORCH_CHECK(q_fp8.scalar_type() == torch::kFloat8_e4m3fn && q_fp8.is_contiguous() &&
                  q_fp8.dim() == 3 && q_fp8.size(1) == kHeads &&
                  q_fp8.size(2) == kHeadDim,
              "fp8_mqa_logits_4h_paged_fused_topk_sm120: q_fp8 must be contiguous [M, 4, 128] float8_e4m3fn");
  const int M = static_cast<int>(q_fp8.size(0));

  TORCH_CHECK(weights.scalar_type() == torch::kFloat32 && weights.is_contiguous() &&
                  weights.dim() == 2 && weights.size(0) == M &&
                  weights.size(1) == kHeads,
              "fp8_mqa_logits_4h_paged_fused_topk_sm120: weights must be contiguous [M, 4] float32");
  TORCH_CHECK(row_ends.scalar_type() == torch::kInt32 && row_ends.is_contiguous() &&
                  row_ends.dim() == 1 && row_ends.size(0) == M,
              "fp8_mqa_logits_4h_paged_fused_topk_sm120: row_ends must be contiguous [M] int32");

  const int32_t* ks_base_ptr = nullptr;
  if (row_starts.has_value()) {
    TORCH_CHECK(row_starts->is_cuda() && row_starts->get_device() == dev &&
                    row_starts->scalar_type() == torch::kInt32 &&
                    row_starts->is_contiguous() && row_starts->dim() == 1 &&
                    row_starts->size(0) == M,
                "fp8_mqa_logits_4h_paged_fused_topk_sm120: row_starts must be contiguous [M] int32 on same CUDA device");
    ks_base_ptr = row_starts->data_ptr<int32_t>();
  }

  TORCH_CHECK(block_table.scalar_type() == torch::kInt32 &&
                  (block_table.dim() == 1 || block_table.dim() == 2),
              "fp8_mqa_logits_4h_paged_fused_topk_sm120: block_table must be 1D [max_blocks] or 2D [num_reqs, max_blocks] int32");
  int num_reqs = 1;
  int max_num_blocks = 0;
  int64_t bt_stride0 = 0;
  if (block_table.dim() == 1) {
    TORCH_CHECK(block_table.size(0) <= 1 || block_table.stride(0) == 1,
                "fp8_mqa_logits_4h_paged_fused_topk_sm120: 1D block_table must be contiguous");
    num_reqs = 1;
    max_num_blocks = static_cast<int>(block_table.size(0));
    bt_stride0 = max_num_blocks;
  } else {
    TORCH_CHECK(block_table.size(1) <= 1 || block_table.stride(1) == 1,
                "fp8_mqa_logits_4h_paged_fused_topk_sm120: 2D block_table must have stride(-1) == 1");
    TORCH_CHECK(block_table.stride(0) >= 0 && block_table.size(0) <= static_cast<int64_t>(INT_MAX) &&
                    block_table.size(1) <= static_cast<int64_t>(INT_MAX),
                "fp8_mqa_logits_4h_paged_fused_topk_sm120: invalid 2D block_table dimensions/stride");
    num_reqs = static_cast<int>(block_table.size(0));
    max_num_blocks = static_cast<int>(block_table.size(1));
    bt_stride0 = block_table.stride(0);
  }

  const int32_t* req_base_ptr = nullptr;
  const bool multi_req = req_idx.has_value();
  if (multi_req) {
    TORCH_CHECK(req_idx->is_cuda() && req_idx->get_device() == dev &&
                    req_idx->scalar_type() == torch::kInt32 &&
                    req_idx->is_contiguous() && req_idx->dim() == 1 &&
                    req_idx->size(0) == M,
                "fp8_mqa_logits_4h_paged_fused_topk_sm120: req_idx must be contiguous [M] int32 on same CUDA device");
    req_base_ptr = req_idx->data_ptr<int32_t>();
  } else {
    TORCH_CHECK(num_reqs == 1,
                "fp8_mqa_logits_4h_paged_fused_topk_sm120: req_idx is required when block_table.size(0) != 1 (got ",
                num_reqs, ")");
  }

  TORCH_CHECK(kv_cache_u8.scalar_type() == torch::kUInt8 &&
                  (kv_cache_u8.dim() == 3 || kv_cache_u8.dim() == 4),
              "fp8_mqa_logits_4h_paged_fused_topk_sm120: kv_cache_u8 must be 3D [num_blocks, 64, 132] or 4D [num_blocks, 64, 1, 132] uint8");
  const int num_blocks = static_cast<int>(kv_cache_u8.size(0));
  const int block_size = static_cast<int>(kv_cache_u8.size(1));
  TORCH_CHECK(block_size == kBlockSize,
              "fp8_mqa_logits_4h_paged_fused_topk_sm120: requires block_size == 64, got ",
              block_size);
  if (kv_cache_u8.dim() == 3) {
    TORCH_CHECK(kv_cache_u8.size(2) == kCacheRowBytes &&
                    kv_cache_u8.stride(1) == kCacheRowBytes &&
                    kv_cache_u8.stride(2) == 1,
                "fp8_mqa_logits_4h_paged_fused_topk_sm120: 3D kv_cache_u8 must have shape [num_blocks, 64, 132] with stride(1)==132, stride(2)==1");
  } else {
    TORCH_CHECK(kv_cache_u8.size(2) == 1 && kv_cache_u8.size(3) == kCacheRowBytes &&
                    kv_cache_u8.stride(1) == kCacheRowBytes &&
                    kv_cache_u8.stride(3) == 1,
                "fp8_mqa_logits_4h_paged_fused_topk_sm120: 4D kv_cache_u8 must have shape [num_blocks, 64, 1, 132] with stride(1)==132, stride(3)==1");
  }
  const int64_t kv_block_byte_stride = kv_cache_u8.stride(0);
  const int64_t min_block_bytes =
      static_cast<int64_t>(kBlockSize) * kCacheRowBytes;  // 8,448 B
  if (num_blocks > 1) {
    TORCH_CHECK(kv_block_byte_stride >= min_block_bytes &&
                    (kv_block_byte_stride & 15) == 0,
                "fp8_mqa_logits_4h_paged_fused_topk_sm120: kv_cache_u8.stride(0) must be >= 8448 and 16-byte aligned, got ",
                kv_block_byte_stride);
  }

  TORCH_CHECK(topk_indices.scalar_type() == torch::kInt32 &&
                  topk_indices.dim() == 2 && topk_indices.size(0) == M &&
                  (topk_indices.size(1) <= 1 || topk_indices.stride(1) == 1),
              "fp8_mqa_logits_4h_paged_fused_topk_sm120: topk_indices must be 2D [M, >=topk] int32 with stride(-1) == 1");
  const int64_t topk64 = (topk_arg < 0) ? topk_indices.size(1) : topk_arg;
  TORCH_CHECK(topk64 >= 1 && topk64 <= kFusedMaxTopK,
              "fp8_mqa_logits_4h_paged_fused_topk_sm120: topk must be in [1, 2048], got ",
              topk64);
  TORCH_CHECK(topk_indices.size(1) >= topk64,
              "fp8_mqa_logits_4h_paged_fused_topk_sm120: topk_indices.size(1) (",
              topk_indices.size(1), ") < topk (", topk64, ")");
  const int topk = static_cast<int>(topk64);

  if (out_overflow_cnt.has_value()) {
    TORCH_CHECK(out_overflow_cnt->is_cuda() &&
                    out_overflow_cnt->get_device() == dev &&
                    out_overflow_cnt->scalar_type() == torch::kInt32 &&
                    out_overflow_cnt->is_contiguous() &&
                    out_overflow_cnt->numel() >= 1,
                "fp8_mqa_logits_4h_paged_fused_topk_sm120: out_overflow_cnt must be contiguous CUDA int32 with numel >= 1");
  }

  const c10::cuda::CUDAGuard device_guard(dev);
  const cudaStream_t stream = c10::cuda::getCurrentCUDAStream(dev).stream();
  if (out_overflow_cnt.has_value()) {
    C10_CUDA_CHECK(cudaMemsetAsync(
        out_overflow_cnt->data_ptr<int32_t>(), 0, sizeof(int32_t), stream));
  }

  if (M == 0) {
    return;
  }

  const int64_t max_table_tokens =
      static_cast<int64_t>(max_num_blocks) * kBlockSize;
  const int64_t raw_sk = (max_seqlen_k < 0) ? max_table_tokens : max_seqlen_k;
  const int64_t sk64 = std::min<int64_t>(raw_sk, max_table_tokens);
  TORCH_CHECK(sk64 >= 0 && sk64 <= static_cast<int64_t>(INT_MAX),
              "fp8_mqa_logits_4h_paged_fused_topk_sm120: invalid max_seqlen_k ",
              max_seqlen_k);
  const int S_k = static_cast<int>(sk64);
  const int64_t out_stride0 = topk_indices.stride(0);

  // Instant 0-scratch short-context bypass when S_k <= topk (or empty cache/reqs)!
  if (S_k <= topk || num_reqs == 0) {
    fp8_mqa_short_ctx_topk_kernel<<<
        static_cast<unsigned int>(M), 256u, 0, stream>>>(
        ks_base_ptr,
        row_ends.data_ptr<int32_t>(),
        req_base_ptr,
        topk_indices.data_ptr<int32_t>(),
        nullptr,
        M,
        /*next_n_1d=*/1,
        S_k,
        num_reqs,
        topk,
        out_stride0,
        /*skip_if_long=*/false);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return;
  }

  TORCH_CHECK(num_blocks > 0,
              "fp8_mqa_logits_4h_paged_fused_topk_sm120: num_blocks must be > 0 when max_seqlen_k > topk");
  TORCH_CHECK((reinterpret_cast<uintptr_t>(kv_cache_u8.data_ptr()) & 15u) == 0u,
              "fp8_mqa_logits_4h_paged_fused_topk_sm120: kv_cache_u8 must be 16-byte aligned");
  TORCH_CHECK((reinterpret_cast<uintptr_t>(q_fp8.data_ptr()) & 3u) == 0u,
              "fp8_mqa_logits_4h_paged_fused_topk_sm120: q_fp8 must be 4-byte aligned");

  // Ephemeral L2-resident staging <= 47.0 MiB (ZERO persistent VRAM, ZERO gather workspace!).
  const int max_cap = (topk + kFusedMaxHeadroom) & ~3;
  const int headroom = std::min<int>(
      kFusedMaxHeadroom, std::max<int>(1024, (topk * 15) / 16));
  int cap = ((topk + headroom + 63) / 64) * 64;
  if (cap > max_cap) cap = max_cap;
  if (S_k < cap) {
    const int min_cap = (topk + 64 + 3) & ~3;
    cap = std::max<int>(min_cap, ((S_k + 63) / 64) * 64);
    if (cap > max_cap) cap = max_cap;
  }

  const int req_defer = get_paged_indexer_prune_defer_margin();
  const int defer_lim_h = fused_clamp_defer_lim(topk, cap, req_defer);
  constexpr int q_tile_rows = 32;     // BM_Q = 32 (256T, 2 CTAs/SM -> hides DRAM latency!)
  constexpr int64_t wave_ctas = 340;  // 170 SMs * 2 CTAs/SM
  constexpr int64_t tail_thresh = 110;

  constexpr int64_t kMaxScratchBytes = 47LL * 1024LL * 1024LL;
  int max_rows_mem =
      static_cast<int>(kMaxScratchBytes / (static_cast<int64_t>(cap) * 8));
  max_rows_mem = (max_rows_mem / q_tile_rows) * q_tile_rows;
  if (max_rows_mem < q_tile_rows) max_rows_mem = q_tile_rows;
  const int M_batch = std::min<int>(M, max_rows_mem);

  // Sinks + Recency-First + Right-to-Left L2-Capped Geometric slab schedule (0 host syncs!).
  // Every slab_start is an exact multiple of 64 (aligns 1:1 with block_size=64 pages!).
  int slab_starts[64];
  int slab_ends[64];
  bool slab_can_ovf[64];
  int num_slabs = 0;
  int slab0_tail_start = S_k;

  if (S_k <= cap) {
    slab_starts[0] = 0;
    slab_ends[0] = S_k;
    slab_can_ovf[0] = false;
    num_slabs = 1;
  } else {
    const int sink_end = std::min<int>(512, (cap / 2) & ~63);
    const int tail_0 = std::max<int>(
        sink_end, ((S_k - (cap - sink_end) + 63) / 64) * 64);
    slab_starts[0] = 0;
    slab_ends[0] = sink_end;
    slab_can_ovf[0] = false;
    slab0_tail_start = tail_0;
    num_slabs = 1;

    int cur = tail_0;
    const int safe_headroom = cap - topk - defer_lim_h;
    const int guard_step = std::max<int>(64, safe_headroom & ~63);
    const int n_guard = (M > 2048) ? 3 : 2;
    for (int g_i = 0; g_i < n_guard && cur > sink_end && num_slabs < 64; ++g_i) {
      const int next_cur = std::max<int>(sink_end, cur - guard_step);
      slab_starts[num_slabs] = next_cur;
      slab_ends[num_slabs] = cur;
      slab_can_ovf[num_slabs] = false;
      ++num_slabs;
      cur = next_cur;
    }

    constexpr int64_t kMaxInteriorSlabLen = 130048;  // 127 * 1024 = 15.88 MiB L2-resident
    const int q_tiles_b = (M_batch + q_tile_rows - 1) / q_tile_rows;
    const int causal_lag = std::min<int>(4096, 2 * M);
    while (cur > sink_end && num_slabs < 64) {
      const int rem = cur - sink_end;
      const int seen_total = (S_k - cur) + sink_end;
      const int seen_eff = std::max<int>(cap, seen_total - causal_lag);
      int64_t merge_lim =
          static_cast<int64_t>(static_cast<double>(seen_eff) * 0.50);
      if (merge_lim > kMaxInteriorSlabLen) merge_lim = kMaxInteriorSlabLen;
      int next_cur;
      if (rem <= merge_lim || num_slabs == 63) {
        next_cur = sink_end;
      } else {
        int64_t step =
            static_cast<int64_t>(static_cast<double>(seen_eff) * 0.45);
        if (step > kMaxInteriorSlabLen) step = kMaxInteriorSlabLen;
        step = (step / 64) * 64;
        if (step >= 16384 && q_tiles_b > 0) {
          constexpr int64_t kc = 1024;
          const int64_t n_kc = step / kc;
          const int64_t ctas = static_cast<int64_t>(q_tiles_b) * n_kc;
          const int64_t tail_ctas = ctas % wave_ctas;
          if (tail_ctas > 0 && tail_ctas <= tail_thresh) {
            const int64_t drop_kc = (tail_ctas + q_tiles_b - 1) / q_tiles_b;
            if (n_kc - drop_kc >= 14) {
              step = (n_kc - drop_kc) * kc;
            }
          }
        }
        if (step < guard_step) step = guard_step;
        next_cur = cur - static_cast<int>(step);
        if (next_cur < sink_end) next_cur = sink_end;
      }
      slab_starts[num_slabs] = next_cur;
      slab_ends[num_slabs] = cur;
      slab_can_ovf[num_slabs] = ((cur - next_cur) > safe_headroom);
      ++num_slabs;
      cur = next_cur;
    }
  }

  auto opts_f32 =
      torch::TensorOptions().dtype(torch::kFloat32).device(torch::kCUDA, dev);
  auto opts_i32 =
      torch::TensorOptions().dtype(torch::kInt32).device(torch::kCUDA, dev);
  const int64_t total_stage_elems = static_cast<int64_t>(M_batch) * cap;
  torch::Tensor stage_vals = torch::empty({total_stage_elems}, opts_f32);
  torch::Tensor stage_cols = torch::empty({total_stage_elems}, opts_i32);
  torch::Tensor row_tau_f_t = torch::empty({M_batch}, opts_f32);
  torch::Tensor overflow_rows_t = torch::empty({M_batch}, opts_i32);
  const int64_t meta_zero_len = static_cast<int64_t>(3 * M_batch + num_slabs);
  const int64_t meta_i32_len = meta_zero_len + static_cast<int64_t>(M_batch >> 1);
  torch::Tensor meta_i32 = torch::empty({meta_i32_len}, opts_i32);

  float* stage_vals_ptr = stage_vals.data_ptr<float>();
  int32_t* stage_cols_ptr = stage_cols.data_ptr<int32_t>();
  float* row_tau_f_ptr = row_tau_f_t.data_ptr<float>();
  int32_t* overflow_rows_ptr = overflow_rows_t.data_ptr<int32_t>();
  int32_t* row_cnt_ptr = meta_i32.data_ptr<int32_t>();
  int32_t* row_prev_cnt_ptr = row_cnt_ptr + M_batch;
  int32_t* row_tau_st_ptr = row_prev_cnt_ptr + M_batch;
  int32_t* overflow_cnt_ptr = row_tau_st_ptr + M_batch;
  int32_t* split_cnt_ptr = overflow_cnt_ptr + num_slabs;

  const uint8_t* q_base_ptr = reinterpret_cast<const uint8_t*>(q_fp8.data_ptr());
  const uint8_t* kv_ptr = kv_cache_u8.data_ptr<uint8_t>();
  const float* w_base_ptr = weights.data_ptr<float>();
  const int32_t* bt_ptr = block_table.data_ptr<int32_t>();
  const int32_t* ke_base_ptr = row_ends.data_ptr<int32_t>();
  int32_t* out_base_ptr = topk_indices.data_ptr<int32_t>();

  auto pick_k_chunk = [](int num_q_tiles, int s_len) -> int {
    constexpr int64_t two_waves = wave_ctas << 1;  // 680 CTAs
    if (static_cast<int64_t>(num_q_tiles) * ((s_len + 1023) / 1024) >= two_waves) return 1024;
    if (static_cast<int64_t>(num_q_tiles) * ((s_len + 511) / 512) >= two_waves) return 512;
    if (static_cast<int64_t>(num_q_tiles) * ((s_len + 255) / 256) >= two_waves) return 256;
    if (static_cast<int64_t>(num_q_tiles) * ((s_len + 127) / 128) >= wave_ctas) return 128;
    return 64;
  };

  const bool use_ldm = (get_paged_ldm_mode() != 0);

  auto launch_stream = [&](bool is_slab0, dim3 grid,
                           const uint8_t* q_cur, const float* w_cur,
                           const int32_t* ks_cur, const int32_t* ke_cur,
                           const int32_t* req_cur, int M_cur,
                           int s_start, int s_end, int k_chunk) {
    auto dispatch_ldm = [&](auto tag_slab0, auto tag_mreq) {
      constexpr bool kS0 = decltype(tag_slab0)::value;
      constexpr bool kMR = decltype(tag_mreq)::value;
      const int32_t* req_arg = kMR ? req_cur : nullptr;
      if (use_ldm) {
        fp8_mqa_logits_4h_paged_fused_topk_stream_kernel<kS0, kMR, true><<<grid, 256u, 0, stream>>>(
            q_cur, kv_ptr, w_cur, bt_ptr, ks_cur, ke_cur, req_arg,
            row_tau_f_ptr, row_tau_st_ptr, stage_vals_ptr, stage_cols_ptr,
            row_cnt_ptr, M_cur, S_k, num_reqs, num_blocks, max_num_blocks,
            kv_block_byte_stride, bt_stride0, topk, cap, s_start, s_end, k_chunk);
      } else {
        fp8_mqa_logits_4h_paged_fused_topk_stream_kernel<kS0, kMR, false><<<grid, 256u, 0, stream>>>(
            q_cur, kv_ptr, w_cur, bt_ptr, ks_cur, ke_cur, req_arg,
            row_tau_f_ptr, row_tau_st_ptr, stage_vals_ptr, stage_cols_ptr,
            row_cnt_ptr, M_cur, S_k, num_reqs, num_blocks, max_num_blocks,
            kv_block_byte_stride, bt_stride0, topk, cap, s_start, s_end, k_chunk);
      }
    };
    if (is_slab0) {
      if (multi_req) {
        dispatch_ldm(std::true_type{}, std::true_type{});
      } else {
        dispatch_ldm(std::true_type{}, std::false_type{});
      }
    } else {
      if (multi_req) {
        dispatch_ldm(std::false_type{}, std::true_type{});
      } else {
        dispatch_ldm(std::false_type{}, std::false_type{});
      }
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
  };

  for (int q_off = 0; q_off < M; q_off += M_batch) {
    const int M_cur = std::min<int>(M_batch, M - q_off);
    const int num_q_tiles = (M_cur + q_tile_rows - 1) / q_tile_rows;

    C10_CUDA_CHECK(cudaMemsetAsync(
        row_cnt_ptr, 0, static_cast<size_t>(meta_zero_len) * sizeof(int32_t),
        stream));

    const uint8_t* q_cur =
        q_base_ptr + static_cast<int64_t>(q_off) * kHeads * kHeadDim;
    const float* w_cur = w_base_ptr + static_cast<int64_t>(q_off) * kHeads;
    const int32_t* ks_cur =
        (ks_base_ptr != nullptr) ? (ks_base_ptr + q_off) : nullptr;
    const int32_t* ke_cur = ke_base_ptr + q_off;
    const int32_t* req_cur =
        (req_base_ptr != nullptr) ? (req_base_ptr + q_off) : nullptr;
    int32_t* out_cur = out_base_ptr + static_cast<int64_t>(q_off) * out_stride0;

    for (int sl = 0; sl < num_slabs; ++sl) {
      const int s_start = slab_starts[sl];
      const int s_end = slab_ends[sl];
      const int s_len = s_end - s_start;
      const bool is_final = (sl == num_slabs - 1);

      // Stage A: Direct Paged BM_Q=32 (256T, 2 CTAs/SM) Streaming Filter
      const int k_chunk = pick_k_chunk(num_q_tiles, s_len);
      const int num_k_chunks = (s_len + k_chunk - 1) / k_chunk;
      const dim3 filter_grid(static_cast<unsigned int>(num_q_tiles),
                             static_cast<unsigned int>(num_k_chunks));
      if (sl == 0) {
        launch_stream(true, filter_grid, q_cur, w_cur, ks_cur, ke_cur, req_cur,
                      M_cur, s_start, s_end, k_chunk);
        if (slab0_tail_start < S_k) {
          const int t_len = S_k - slab0_tail_start;
          const int t_k_chunk = pick_k_chunk(num_q_tiles, t_len);
          const int t_num_k_chunks = (t_len + t_k_chunk - 1) / t_k_chunk;
          const dim3 tail_grid(static_cast<unsigned int>(num_q_tiles),
                               static_cast<unsigned int>(t_num_k_chunks));
          launch_stream(true, tail_grid, q_cur, w_cur, ks_cur, ke_cur, req_cur,
                        M_cur, slab0_tail_start, S_k, t_k_chunk);
        }
      } else {
        launch_stream(false, filter_grid, q_cur, w_cur, ks_cur, ke_cur, req_cur,
                      M_cur, s_start, s_end, k_chunk);
      }

      // Stage B: 1-Wave 128T/row Exact FP16-bin9 Prune
      int32_t* ovf_cnt_sl = overflow_cnt_ptr + sl;
      if (is_final) {
        if (multi_req) {
          fp8_mqa_paged_slab_prune_kernel<true, true><<<
              static_cast<unsigned int>(M_cur),
              static_cast<unsigned int>(kSlabPruneThreads), 0, stream>>>(
              ks_cur, ke_cur, req_cur, stage_vals_ptr, stage_cols_ptr, row_cnt_ptr,
              row_prev_cnt_ptr, row_tau_f_ptr, row_tau_st_ptr, overflow_rows_ptr,
              ovf_cnt_sl, out_cur, M_cur, S_k, num_reqs, topk, cap, defer_lim_h,
              out_stride0);
        } else {
          fp8_mqa_paged_slab_prune_kernel<true, false><<<
              static_cast<unsigned int>(M_cur),
              static_cast<unsigned int>(kSlabPruneThreads), 0, stream>>>(
              ks_cur, ke_cur, nullptr, stage_vals_ptr, stage_cols_ptr, row_cnt_ptr,
              row_prev_cnt_ptr, row_tau_f_ptr, row_tau_st_ptr, overflow_rows_ptr,
              ovf_cnt_sl, out_cur, M_cur, S_k, num_reqs, topk, cap, defer_lim_h,
              out_stride0);
        }
      } else {
        if (multi_req) {
          fp8_mqa_paged_slab_prune_kernel<false, true><<<
              static_cast<unsigned int>(M_cur),
              static_cast<unsigned int>(kSlabPruneThreads), 0, stream>>>(
              ks_cur, ke_cur, req_cur, stage_vals_ptr, stage_cols_ptr, row_cnt_ptr,
              row_prev_cnt_ptr, row_tau_f_ptr, row_tau_st_ptr, overflow_rows_ptr,
              ovf_cnt_sl, nullptr, M_cur, S_k, num_reqs, topk, cap, defer_lim_h,
              out_stride0);
        } else {
          fp8_mqa_paged_slab_prune_kernel<false, false><<<
              static_cast<unsigned int>(M_cur),
              static_cast<unsigned int>(kSlabPruneThreads), 0, stream>>>(
              ks_cur, ke_cur, nullptr, stage_vals_ptr, stage_cols_ptr, row_cnt_ptr,
              row_prev_cnt_ptr, row_tau_f_ptr, row_tau_st_ptr, overflow_rows_ptr,
              ovf_cnt_sl, nullptr, M_cur, S_k, num_reqs, topk, cap, defer_lim_h,
              out_stride0);
        }
      }
      C10_CUDA_KERNEL_LAUNCH_CHECK();

      // Stage C: Zero-Sync Direct Paged Overflow Fixup + 1-Wave Merge
      if (slab_can_ovf[sl]) {
        const unsigned int fixup_ctas = static_cast<unsigned int>(
            std::min<int>(std::max<int>((M_cur + 3) >> 2, 192), 510));
        if (multi_req) {
          if (use_ldm) {
            fp8_mqa_paged_slab_overflow_fixup_kernel<true, true><<<
                fixup_ctas, static_cast<unsigned int>(kFixupThreads), 0, stream>>>(
                q_cur, kv_ptr, w_cur, bt_ptr, ks_cur, ke_cur, req_cur,
                stage_vals_ptr, stage_cols_ptr, row_cnt_ptr,
                row_tau_f_ptr, row_tau_st_ptr, overflow_rows_ptr, ovf_cnt_sl,
                split_cnt_ptr, M_cur, S_k, num_reqs, num_blocks, max_num_blocks,
                kv_block_byte_stride, bt_stride0, topk, cap, defer_lim_h,
                s_start, s_end);
          } else {
            fp8_mqa_paged_slab_overflow_fixup_kernel<true, false><<<
                fixup_ctas, static_cast<unsigned int>(kFixupThreads), 0, stream>>>(
                q_cur, kv_ptr, w_cur, bt_ptr, ks_cur, ke_cur, req_cur,
                stage_vals_ptr, stage_cols_ptr, row_cnt_ptr,
                row_tau_f_ptr, row_tau_st_ptr, overflow_rows_ptr, ovf_cnt_sl,
                split_cnt_ptr, M_cur, S_k, num_reqs, num_blocks, max_num_blocks,
                kv_block_byte_stride, bt_stride0, topk, cap, defer_lim_h,
                s_start, s_end);
          }
        } else {
          if (use_ldm) {
            fp8_mqa_paged_slab_overflow_fixup_kernel<false, true><<<
                fixup_ctas, static_cast<unsigned int>(kFixupThreads), 0, stream>>>(
                q_cur, kv_ptr, w_cur, bt_ptr, ks_cur, ke_cur, nullptr,
                stage_vals_ptr, stage_cols_ptr, row_cnt_ptr,
                row_tau_f_ptr, row_tau_st_ptr, overflow_rows_ptr, ovf_cnt_sl,
                split_cnt_ptr, M_cur, S_k, num_reqs, num_blocks, max_num_blocks,
                kv_block_byte_stride, bt_stride0, topk, cap, defer_lim_h,
                s_start, s_end);
          } else {
            fp8_mqa_paged_slab_overflow_fixup_kernel<false, false><<<
                fixup_ctas, static_cast<unsigned int>(kFixupThreads), 0, stream>>>(
                q_cur, kv_ptr, w_cur, bt_ptr, ks_cur, ke_cur, nullptr,
                stage_vals_ptr, stage_cols_ptr, row_cnt_ptr,
                row_tau_f_ptr, row_tau_st_ptr, overflow_rows_ptr, ovf_cnt_sl,
                split_cnt_ptr, M_cur, S_k, num_reqs, num_blocks, max_num_blocks,
                kv_block_byte_stride, bt_stride0, topk, cap, defer_lim_h,
                s_start, s_end);
          }
        }
        C10_CUDA_KERNEL_LAUNCH_CHECK();

        const unsigned int merge_ctas =
            static_cast<unsigned int>(std::min<int>(M_cur, 1536));
        if (is_final) {
          fp8_mqa_paged_slab_overflow_merge_kernel<true><<<
              merge_ctas, static_cast<unsigned int>(kSlabPruneThreads), 0, stream>>>(
              stage_vals_ptr, stage_cols_ptr, row_cnt_ptr, row_prev_cnt_ptr,
              row_tau_f_ptr, row_tau_st_ptr, overflow_rows_ptr, ovf_cnt_sl,
              split_cnt_ptr, out_cur, M_cur, topk, cap, defer_lim_h, s_len,
              out_stride0);
        } else {
          fp8_mqa_paged_slab_overflow_merge_kernel<false><<<
              merge_ctas, static_cast<unsigned int>(kSlabPruneThreads), 0, stream>>>(
              stage_vals_ptr, stage_cols_ptr, row_cnt_ptr, row_prev_cnt_ptr,
              row_tau_f_ptr, row_tau_st_ptr, overflow_rows_ptr, ovf_cnt_sl,
              split_cnt_ptr, nullptr, M_cur, topk, cap, defer_lim_h, s_len,
              out_stride0);
        }
        C10_CUDA_KERNEL_LAUNCH_CHECK();
      }
    }

    if (out_overflow_cnt.has_value()) {
      out_overflow_cnt->view({-1}).narrow(0, 0, 1).add_(
          meta_i32.narrow(0, 3 * M_batch, num_slabs).sum(torch::kInt32));
    }
  }
}

// ============================================================================
// Host C++ Entrypoint 2: Short-Context L <= topk Fast Bypass
//   - 100% CUDA-graph safe, zero host sync, zero dynamic allocations.
// ============================================================================
void fp8_mqa_short_ctx_topk_sm120(
    const torch::Tensor& seq_lens_or_row_ends,
    torch::Tensor& topk_indices,
    int64_t next_n = 1,
    int64_t topk_arg = -1,
    c10::optional<torch::Tensor> row_starts = c10::nullopt,
    int64_t max_seqlen_k = -1,
    bool skip_if_long = false,
    c10::optional<torch::Tensor> out_any_long = c10::nullopt) {
  TORCH_CHECK(seq_lens_or_row_ends.is_cuda() && topk_indices.is_cuda(),
              "fp8_mqa_short_ctx_topk_sm120: tensors must be on CUDA");
  const int dev = topk_indices.get_device();
  TORCH_CHECK(seq_lens_or_row_ends.get_device() == dev,
              "fp8_mqa_short_ctx_topk_sm120: tensors must be on the same CUDA device");
  TORCH_CHECK(seq_lens_or_row_ends.scalar_type() == torch::kInt32 &&
                  seq_lens_or_row_ends.is_contiguous(),
              "fp8_mqa_short_ctx_topk_sm120: seq_lens_or_row_ends must be contiguous int32");
  TORCH_CHECK(topk_indices.scalar_type() == torch::kInt32 &&
                  topk_indices.dim() == 2 &&
                  (topk_indices.size(1) <= 1 || topk_indices.stride(1) == 1),
              "fp8_mqa_short_ctx_topk_sm120: topk_indices must be 2D [M, >=topk] int32 with stride(-1) == 1");

  const int M = static_cast<int>(topk_indices.size(0));
  const int64_t topk64 = (topk_arg < 0) ? topk_indices.size(1) : topk_arg;
  TORCH_CHECK(topk64 >= 1 && topk64 <= static_cast<int64_t>(INT_MAX),
              "fp8_mqa_short_ctx_topk_sm120: invalid topk ", topk64);
  TORCH_CHECK(topk_indices.size(1) >= topk64,
              "fp8_mqa_short_ctx_topk_sm120: topk_indices.size(1) < topk");
  const int topk = static_cast<int>(topk64);
  TORCH_CHECK(next_n >= 1 && next_n <= static_cast<int64_t>(INT_MAX),
              "fp8_mqa_short_ctx_topk_sm120: next_n must be >= 1, got ", next_n);
  TORCH_CHECK(max_seqlen_k <= static_cast<int64_t>(INT_MAX),
              "fp8_mqa_short_ctx_topk_sm120: max_seqlen_k out of int32 range");

  int next_n_1d = 1;
  if (seq_lens_or_row_ends.dim() == 2) {
    TORCH_CHECK(seq_lens_or_row_ends.size(0) * seq_lens_or_row_ends.size(1) == M,
                "fp8_mqa_short_ctx_topk_sm120: 2D seq_lens numel must equal M");
    TORCH_CHECK(next_n == 1 || seq_lens_or_row_ends.size(1) == next_n,
                "fp8_mqa_short_ctx_topk_sm120: 2D seq_lens.size(1) must match next_n when next_n > 1");
    TORCH_CHECK(!row_starts.has_value(),
                "fp8_mqa_short_ctx_topk_sm120: row_starts cannot be combined with 2D decode seq_lens");
    next_n_1d = 1;
  } else if (seq_lens_or_row_ends.dim() == 1) {
    if (next_n > 1) {
      TORCH_CHECK(seq_lens_or_row_ends.size(0) * next_n == M,
                  "fp8_mqa_short_ctx_topk_sm120: 1D seq_lens.size(0) * next_n must equal M");
      TORCH_CHECK(!row_starts.has_value(),
                  "fp8_mqa_short_ctx_topk_sm120: row_starts cannot be combined with next_n > 1");
      next_n_1d = static_cast<int>(next_n);
    } else {
      TORCH_CHECK(seq_lens_or_row_ends.size(0) == M,
                  "fp8_mqa_short_ctx_topk_sm120: 1D seq_lens/row_ends size must equal M");
      next_n_1d = 1;
    }
  } else {
    TORCH_CHECK(false,
                "fp8_mqa_short_ctx_topk_sm120: seq_lens_or_row_ends must be 1D or 2D int32");
  }

  const int32_t* ks_ptr = nullptr;
  if (row_starts.has_value()) {
    TORCH_CHECK(row_starts->is_cuda() && row_starts->get_device() == dev &&
                    row_starts->scalar_type() == torch::kInt32 &&
                    row_starts->is_contiguous() && row_starts->dim() == 1 &&
                    row_starts->size(0) == M,
                "fp8_mqa_short_ctx_topk_sm120: row_starts must be contiguous [M] int32 on same CUDA device");
    ks_ptr = row_starts->data_ptr<int32_t>();
  }

  int32_t* any_long_ptr = nullptr;
  if (out_any_long.has_value()) {
    TORCH_CHECK(out_any_long->is_cuda() && out_any_long->get_device() == dev &&
                    out_any_long->scalar_type() == torch::kInt32 &&
                    out_any_long->is_contiguous() &&
                    out_any_long->numel() >= 1,
                "fp8_mqa_short_ctx_topk_sm120: out_any_long must be contiguous CUDA int32 with numel >= 1");
    any_long_ptr = out_any_long->data_ptr<int32_t>();
  }

  const c10::cuda::CUDAGuard device_guard(dev);
  const cudaStream_t stream = c10::cuda::getCurrentCUDAStream(dev).stream();
  if (any_long_ptr != nullptr) {
    C10_CUDA_CHECK(cudaMemsetAsync(any_long_ptr, 0, sizeof(int32_t), stream));
  }

  if (M == 0) {
    return;
  }

  const int max_sk_i32 = (max_seqlen_k < 0) ? -1 : static_cast<int>(max_seqlen_k);
  fp8_mqa_short_ctx_topk_kernel<<<
      static_cast<unsigned int>(M), 256u, 0, stream>>>(
      ks_ptr,
      seq_lens_or_row_ends.data_ptr<int32_t>(),
      nullptr,
      topk_indices.data_ptr<int32_t>(),
      any_long_ptr,
      M,
      next_n_1d,
      max_sk_i32,
      /*num_reqs=*/0,
      topk,
      topk_indices.stride(0),
      skip_if_long);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

// ============================================================================
// KERNEL 6: Deterministic Zero-Atomic Direct Paged FP32 Scores Oracle Kernel
//   - Exercises the EXACT same 3-stage cp.async ring (1-barrier vs 2-barrier),
//     XOR-swizzled 24 KiB SMEM, multi-req uniq_mask sync, and
//     warp_compute_16k_4h_paged_f2<kUseSingleBarrierLdm> without any atomics,
//     enabling 0-ULP / 0-bit-diff FP32 logit verification of ldm=1 vs ldm=0!
// ============================================================================
template <bool kMultiReq, bool kUseSingleBarrierLdm>
__global__ void __launch_bounds__(256, 2) fp8_mqa_logits_4h_paged_scores_kernel(
    const uint8_t* __restrict__ q_fp8,       // [M, 4, 128]
    const uint8_t* __restrict__ kv_cache_u8, // [num_blocks, 64, 132]
    const float* __restrict__ weights,       // [M, 4]
    const int32_t* __restrict__ block_table, // [num_reqs, max_num_blocks]
    const int32_t* __restrict__ row_starts,  // nullable [M]
    const int32_t* __restrict__ row_ends,    // [M]
    const int32_t* __restrict__ req_idx,     // nullable [M] (non-null iff kMultiReq)
    float* __restrict__ out_scores,          // [M, out_cols]
    int M,
    int S_k,
    int num_reqs,
    int num_blocks,
    int max_num_blocks,
    int64_t kv_block_byte_stride,
    int64_t bt_stride0,
    int out_cols,
    int64_t out_stride0,
    int k_chunk) {
  const int q_base = static_cast<int>(blockIdx.x) << 5;
  const int k_chunk_start = static_cast<int>(blockIdx.y) * k_chunk;
  if (k_chunk_start >= S_k) return;
  int k_chunk_end = k_chunk_start + k_chunk;
  if (k_chunk_end > S_k) k_chunk_end = S_k;

  const int tid = static_cast<int>(threadIdx.x);
  const int warp_id = tid >> 5;
  const int lane = tid & 31;
  const int g = lane >> 2;
  const int t0 = lane & 3;
  const int sub_lane = lane & 7;

  const int my_j = (g >> 2) + (g & 2);
  const int my_col_off = ((g & 1) << 3) + (t0 << 1);
  const int warp_q_base = q_base + (warp_id << 2);
  const int my_m = warp_q_base + my_j;

  __shared__ alignas(128) uint32_t smem_k[kStages][kChunkWords];

  int warp_ks_min = S_k;
  int warp_ke_max = 0;
  int my_ks = 0;
  int my_eff_ks = 0;
  int my_eff_ke = 0;
  int my_req = -1;

  #pragma unroll
  for (int j = 0; j < 4; ++j) {
    const int m = warp_q_base + j;
    int ks_j = 0, eff_ks_j = 0, eff_ke_j = 0, req_j = -1;
    if (m < M) {
      int r_j = 0;
      bool r_ok = true;
      if constexpr (kMultiReq) {
        r_j = __ldg(req_idx + m);
        r_ok = (r_j >= 0 && r_j < num_reqs);
      }
      if (r_ok) {
        ks_j = (row_starts != nullptr) ? __ldg(row_starts + m) : 0;
        const int ke_raw = __ldg(row_ends + m);
        eff_ks_j = (ks_j > 0) ? ks_j : 0;
        eff_ke_j = (ke_raw < S_k) ? ke_raw : S_k;
        if (eff_ke_j > eff_ks_j && eff_ks_j < S_k) {
          req_j = r_j;
          if constexpr (!kMultiReq) {
            if (eff_ks_j < warp_ks_min) warp_ks_min = eff_ks_j;
            if (eff_ke_j > warp_ke_max) warp_ke_max = eff_ke_j;
          }
        }
      }
    }
    if (j == my_j) {
      my_ks = ks_j;
      my_eff_ks = eff_ks_j;
      my_eff_ke = eff_ke_j;
      my_req = req_j;
    }
  }

  int r_l = 0;
  uint32_t uniq_mask = 1u;
  int single_k_start = 0;
  int single_k_end = 0;
  if constexpr (kMultiReq) {
    int* s_row_req = reinterpret_cast<int*>(smem_k[0]);
    if (sub_lane == 0) {
      s_row_req[(warp_id << 2) | my_j] = my_req;
    }
    __syncthreads();
    r_l = s_row_req[lane];
    bool is_first = (r_l >= 0);
    if (is_first) {
      for (int prev = 0; prev < lane; ++prev) {
        if (s_row_req[prev] == r_l) {
          is_first = false;
          break;
        }
      }
    }
    uniq_mask = __ballot_sync(0xFFFFFFFFu, is_first);
    __syncthreads();
    if (uniq_mask == 0u) return;
  } else {
    int* s_warp_ks = reinterpret_cast<int*>(smem_k[0]);
    int* s_warp_ke = s_warp_ks + 8;
    if (lane == 0) {
      s_warp_ks[warp_id] = warp_ks_min;
      s_warp_ke[warp_id] = warp_ke_max;
    }
    __syncthreads();
    int tile_ks_min = s_warp_ks[0];
    int tile_ke_max = s_warp_ke[0];
    #pragma unroll
    for (int w = 1; w < 8; ++w) {
      if (s_warp_ks[w] < tile_ks_min) tile_ks_min = s_warp_ks[w];
      if (s_warp_ke[w] > tile_ke_max) tile_ke_max = s_warp_ke[w];
    }
    single_k_start =
        (k_chunk_start > tile_ks_min) ? k_chunk_start : (tile_ks_min & ~63);
    if (single_k_start < k_chunk_start) single_k_start = k_chunk_start;
    single_k_end = (k_chunk_end < tile_ke_max) ? k_chunk_end : tile_ke_max;
    if (single_k_start >= single_k_end) return;
    __syncthreads();
  }

  uint32_t q_a0[4], q_a1[4], q_a2[4], q_a3[4];
  const int j_lo = g >> 2;
  const int h_lo = g & 3;
  const int m_lo = warp_q_base + j_lo;
  const int m_hi = warp_q_base + j_lo + 2;

  float w_lo = 0.0f;
  if (m_lo < M) {
    const int64_t q_row_idx = static_cast<int64_t>(m_lo) * kHeads + h_lo;
    const uint32_t* q_ptr =
        reinterpret_cast<const uint32_t*>(q_fp8 + q_row_idx * kHeadDim);
    #pragma unroll
    for (int ks = 0; ks < 4; ++ks) {
      q_a0[ks] = __ldg(q_ptr + (ks << 3) + t0);
      q_a2[ks] = __ldg(q_ptr + (ks << 3) + 4 + t0);
    }
    w_lo = __ldg(weights + q_row_idx);
  } else {
    #pragma unroll
    for (int ks = 0; ks < 4; ++ks) {
      q_a0[ks] = 0u;
      q_a2[ks] = 0u;
    }
  }

  float w_hi = 0.0f;
  if (m_hi < M) {
    const int64_t q_row_idx = static_cast<int64_t>(m_hi) * kHeads + h_lo;
    const uint32_t* q_ptr =
        reinterpret_cast<const uint32_t*>(q_fp8 + q_row_idx * kHeadDim);
    #pragma unroll
    for (int ks = 0; ks < 4; ++ks) {
      q_a1[ks] = __ldg(q_ptr + (ks << 3) + t0);
      q_a3[ks] = __ldg(q_ptr + (ks << 3) + 4 + t0);
    }
    w_hi = __ldg(weights + q_row_idx);
  } else {
    #pragma unroll
    for (int ks = 0; ks < 4; ++ks) {
      q_a1[ks] = 0u;
      q_a3[ks] = 0u;
    }
  }

  float* my_out_row =
      (my_m < M) ? (out_scores + static_cast<int64_t>(my_m) * out_stride0) : nullptr;

  #pragma unroll 1
  while (uniq_mask != 0u) {
    int cur_req = 0;
    int k_start = single_k_start;
    int k_end = single_k_end;
    bool lane_in_req = (my_req >= 0);
    int cur_warp_ks_min = warp_ks_min;
    int cur_warp_ke_max = warp_ke_max;

    if constexpr (kMultiReq) {
      const int leader_lane = __ffs(uniq_mask) - 1;
      uniq_mask &= (uniq_mask - 1u);
      cur_req = __shfl_sync(0xFFFFFFFFu, r_l, leader_lane);
      lane_in_req = (my_req == cur_req);

      cur_warp_ks_min = lane_in_req ? my_eff_ks : S_k;
      cur_warp_ke_max = lane_in_req ? my_eff_ke : 0;
      #pragma unroll
      for (int off = 16; off > 0; off >>= 1) {
        cur_warp_ks_min =
            min(cur_warp_ks_min, __shfl_xor_sync(0xFFFFFFFFu, cur_warp_ks_min, off));
        cur_warp_ke_max =
            max(cur_warp_ke_max, __shfl_xor_sync(0xFFFFFFFFu, cur_warp_ke_max, off));
      }

      int* s_warp_ks = reinterpret_cast<int*>(smem_k[0]);
      int* s_warp_ke = s_warp_ks + 8;
      if (lane == 0) {
        s_warp_ks[warp_id] = cur_warp_ks_min;
        s_warp_ke[warp_id] = cur_warp_ke_max;
      }
      __syncthreads();
      int tile_ks_min = s_warp_ks[0];
      int tile_ke_max = s_warp_ke[0];
      #pragma unroll
      for (int w = 1; w < 8; ++w) {
        if (s_warp_ks[w] < tile_ks_min) tile_ks_min = s_warp_ks[w];
        if (s_warp_ke[w] > tile_ke_max) tile_ke_max = s_warp_ke[w];
      }
      __syncthreads();

      k_start = (k_chunk_start > tile_ks_min) ? k_chunk_start : (tile_ks_min & ~63);
      if (k_start < k_chunk_start) k_start = k_chunk_start;
      k_end = (k_chunk_end < tile_ke_max) ? k_chunk_end : tile_ke_max;
      if (k_start >= k_end) continue;
    } else {
      uniq_mask = 0u;
    }

    const int my_loop_ks = (my_eff_ks > k_start) ? my_eff_ks : k_start;
    const int my_loop_ke = (my_eff_ke < k_end) ? my_eff_ke : k_end;
    const int blk_start = k_start >> 6;
    const int n_iters = (k_end - k_start + kChunkTokens - 1) >> 6;
    const int32_t* bt_row =
        block_table + (kMultiReq ? (static_cast<int64_t>(cur_req) * bt_stride0) : 0);

    auto load_phys_blk = [&](int iter_idx) -> int {
      if (iter_idx >= n_iters) return -1;
      const int k_blk = blk_start + iter_idx;
      return (k_blk < max_num_blocks) ? __ldg(bt_row + k_blk) : -1;
    };

    int p0 = load_phys_blk(0);
    int p1 = load_phys_blk(1);
    int p2 = load_phys_blk(2);

    {
      const bool valid0 = (p0 >= 0 && p0 < num_blocks);
      const uint8_t* blk0 =
          valid0 ? (kv_cache_u8 + static_cast<int64_t>(p0) * kv_block_byte_stride)
                 : kv_cache_u8;
      issue_load_k64_paged_swizzled_256(smem_k[0], blk0, valid0, tid);
      cp_async_commit_group();
    }
    {
      if (1 < n_iters) {
        const bool valid1 = (p1 >= 0 && p1 < num_blocks);
        const uint8_t* blk1 =
            valid1 ? (kv_cache_u8 + static_cast<int64_t>(p1) * kv_block_byte_stride)
                   : kv_cache_u8;
        issue_load_k64_paged_swizzled_256(smem_k[1], blk1, valid1, tid);
      }
      cp_async_commit_group();
    }

    int cur_stage = 0;
    int nxt_stage = kStages - 1;
    #pragma unroll 1
    for (int iter = 0; iter < n_iters; ++iter) {
      int cur_p0;
      int p3 = -1;
      if constexpr (kUseSingleBarrierLdm) {
        cp_async_wait_group<1>();
        __syncthreads();
        const int prefetch_iter = iter + (kStages - 1);
        if (prefetch_iter < n_iters) {
          const bool valid2 = (p2 >= 0 && p2 < num_blocks);
          const uint8_t* blk2 =
              valid2 ? (kv_cache_u8 + static_cast<int64_t>(p2) * kv_block_byte_stride)
                     : kv_cache_u8;
          issue_load_k64_paged_swizzled_256(smem_k[nxt_stage], blk2, valid2, tid);
        }
        cp_async_commit_group();
        cur_p0 = p0;
        p0 = p1;
        p1 = p2;
        p2 = load_phys_blk(iter + kStages);
      } else {
        const int prefetch_iter = iter + (kStages - 1);
        if (prefetch_iter < n_iters) {
          const bool valid2 = (p2 >= 0 && p2 < num_blocks);
          const uint8_t* blk2 =
              valid2 ? (kv_cache_u8 + static_cast<int64_t>(p2) * kv_block_byte_stride)
                     : kv_cache_u8;
          issue_load_k64_paged_swizzled_256(smem_k[nxt_stage], blk2, valid2, tid);
        }
        cp_async_commit_group();
        p3 = load_phys_blk(iter + kStages);
        cp_async_wait_group<kStages - 1>();
        __syncthreads();
        cur_p0 = p0;
      }

      const int k_base = k_start + (iter << 6);
      if (k_base + kChunkTokens > cur_warp_ks_min && k_base < cur_warp_ke_max) {
        const bool cur_valid = (cur_p0 >= 0 && cur_p0 < num_blocks);
        const float* scale_ptr =
            cur_valid
                ? reinterpret_cast<const float*>(
                      kv_cache_u8 + static_cast<int64_t>(cur_p0) * kv_block_byte_stride +
                      kScaleByteOffset)
                : nullptr;
        #pragma unroll
        for (int pair = 0; pair < 4; ++pair) {
          const int r_base = pair << 4;
          const int k_pair_base = k_base + r_base;
          if (k_pair_base + 16 <= cur_warp_ks_min || k_pair_base >= cur_warp_ke_max) {
            continue;
          }
          float out_v0, out_v1;
          warp_compute_16k_4h_paged_f2<kUseSingleBarrierLdm>(
              smem_k[cur_stage], r_base, scale_ptr,
              q_a0, q_a1, q_a2, q_a3, w_lo, w_hi, g, t0, out_v0, out_v1);
          const int k0 = k_pair_base + my_col_off;
          const int k1 = k0 + 1;
          if (lane_in_req && my_out_row != nullptr) {
            if (k0 >= my_loop_ks && k0 < my_loop_ke) {
              const int c0 = k0 - my_ks;
              if (c0 >= 0 && c0 < out_cols) my_out_row[c0] = out_v0;
            }
            if (k1 >= my_loop_ks && k1 < my_loop_ke) {
              const int c1 = k1 - my_ks;
              if (c1 >= 0 && c1 < out_cols) my_out_row[c1] = out_v1;
            }
          }
        }
      }

      if constexpr (!kUseSingleBarrierLdm) {
        __syncthreads();
        p0 = p1;
        p1 = p2;
        p2 = p3;
      }
      cur_stage = (cur_stage + 1 == kStages) ? 0 : (cur_stage + 1);
      nxt_stage = (nxt_stage + 1 == kStages) ? 0 : (nxt_stage + 1);
    }

    cp_async_wait_all();
    if constexpr (kMultiReq) {
      if (uniq_mask != 0u) {
        __syncthreads();
      }
    }
  }
}

void fp8_mqa_logits_4h_paged_scores_sm120(
    const torch::Tensor& q_fp8,
    const torch::Tensor& kv_cache_u8,
    const torch::Tensor& weights,
    const torch::Tensor& block_table,
    const torch::Tensor& row_ends,
    torch::Tensor& out_scores,
    int64_t max_seqlen_k = -1,
    c10::optional<torch::Tensor> row_starts = c10::nullopt,
    c10::optional<torch::Tensor> req_idx = c10::nullopt,
    int64_t k_chunk_arg = 1024) {
  TORCH_CHECK(q_fp8.is_cuda() && kv_cache_u8.is_cuda() && weights.is_cuda() &&
                  block_table.is_cuda() && row_ends.is_cuda() && out_scores.is_cuda(),
              "fp8_mqa_logits_4h_paged_scores_sm120: all tensors must be on CUDA");
  const int dev = q_fp8.get_device();
  TORCH_CHECK(kv_cache_u8.get_device() == dev && weights.get_device() == dev &&
                  block_table.get_device() == dev && row_ends.get_device() == dev &&
                  out_scores.get_device() == dev,
              "fp8_mqa_logits_4h_paged_scores_sm120: all tensors must be on the same CUDA device");
  TORCH_CHECK(q_fp8.scalar_type() == torch::kFloat8_e4m3fn && q_fp8.is_contiguous() &&
                  q_fp8.dim() == 3 && q_fp8.size(1) == kHeads && q_fp8.size(2) == kHeadDim,
              "fp8_mqa_logits_4h_paged_scores_sm120: invalid q_fp8");
  const int M = static_cast<int>(q_fp8.size(0));
  TORCH_CHECK(weights.scalar_type() == torch::kFloat32 && weights.is_contiguous() &&
                  weights.dim() == 2 && weights.size(0) == M && weights.size(1) == kHeads,
              "fp8_mqa_logits_4h_paged_scores_sm120: invalid weights");
  TORCH_CHECK(row_ends.scalar_type() == torch::kInt32 && row_ends.is_contiguous() &&
                  row_ends.dim() == 1 && row_ends.size(0) == M,
              "fp8_mqa_logits_4h_paged_scores_sm120: invalid row_ends");
  TORCH_CHECK(out_scores.scalar_type() == torch::kFloat32 && out_scores.dim() == 2 &&
                  out_scores.size(0) == M &&
                  (out_scores.size(1) <= 1 || out_scores.stride(1) == 1),
              "fp8_mqa_logits_4h_paged_scores_sm120: invalid out_scores");

  const int32_t* ks_ptr = nullptr;
  if (row_starts.has_value()) {
    TORCH_CHECK(row_starts->is_cuda() && row_starts->get_device() == dev &&
                    row_starts->scalar_type() == torch::kInt32 &&
                    row_starts->is_contiguous() && row_starts->dim() == 1 &&
                    row_starts->size(0) == M,
                "fp8_mqa_logits_4h_paged_scores_sm120: invalid row_starts");
    ks_ptr = row_starts->data_ptr<int32_t>();
  }

  TORCH_CHECK(block_table.scalar_type() == torch::kInt32 &&
                  (block_table.dim() == 1 || block_table.dim() == 2),
              "fp8_mqa_logits_4h_paged_scores_sm120: invalid block_table");
  int num_reqs = 1;
  int max_num_blocks = 0;
  int64_t bt_stride0 = 0;
  if (block_table.dim() == 1) {
    TORCH_CHECK(block_table.size(0) <= 1 || block_table.stride(0) == 1,
                "fp8_mqa_logits_4h_paged_scores_sm120: 1D block_table must be contiguous");
    max_num_blocks = static_cast<int>(block_table.size(0));
    bt_stride0 = max_num_blocks;
  } else {
    TORCH_CHECK(block_table.size(1) <= 1 || block_table.stride(1) == 1,
                "fp8_mqa_logits_4h_paged_scores_sm120: 2D block_table must have stride(-1) == 1");
    num_reqs = static_cast<int>(block_table.size(0));
    max_num_blocks = static_cast<int>(block_table.size(1));
    bt_stride0 = block_table.stride(0);
  }

  const int32_t* req_ptr = nullptr;
  const bool multi_req = req_idx.has_value();
  if (multi_req) {
    TORCH_CHECK(req_idx->is_cuda() && req_idx->get_device() == dev &&
                    req_idx->scalar_type() == torch::kInt32 &&
                    req_idx->is_contiguous() && req_idx->dim() == 1 &&
                    req_idx->size(0) == M,
                "fp8_mqa_logits_4h_paged_scores_sm120: invalid req_idx");
    req_ptr = req_idx->data_ptr<int32_t>();
  } else {
    TORCH_CHECK(num_reqs == 1,
                "fp8_mqa_logits_4h_paged_scores_sm120: req_idx required when num_reqs != 1");
  }

  TORCH_CHECK(kv_cache_u8.scalar_type() == torch::kUInt8 &&
                  (kv_cache_u8.dim() == 3 || kv_cache_u8.dim() == 4) &&
                  kv_cache_u8.size(1) == kBlockSize,
              "fp8_mqa_logits_4h_paged_scores_sm120: invalid kv_cache_u8");
  const int num_blocks = static_cast<int>(kv_cache_u8.size(0));
  if (kv_cache_u8.dim() == 3) {
    TORCH_CHECK(kv_cache_u8.size(2) == kCacheRowBytes &&
                    kv_cache_u8.stride(1) == kCacheRowBytes &&
                    kv_cache_u8.stride(2) == 1,
                "fp8_mqa_logits_4h_paged_scores_sm120: invalid 3D kv_cache_u8");
  } else {
    TORCH_CHECK(kv_cache_u8.size(2) == 1 && kv_cache_u8.size(3) == kCacheRowBytes &&
                    kv_cache_u8.stride(1) == kCacheRowBytes &&
                    kv_cache_u8.stride(3) == 1,
                "fp8_mqa_logits_4h_paged_scores_sm120: invalid 4D kv_cache_u8");
  }
  const int64_t kv_block_byte_stride = kv_cache_u8.stride(0);
  if (num_blocks > 1) {
    TORCH_CHECK(kv_block_byte_stride >= static_cast<int64_t>(kBlockSize) * kCacheRowBytes &&
                    (kv_block_byte_stride & 15) == 0,
                "fp8_mqa_logits_4h_paged_scores_sm120: invalid kv_block_byte_stride");
  }

  const int64_t max_table_tokens =
      static_cast<int64_t>(max_num_blocks) * kBlockSize;
  const int64_t raw_sk = (max_seqlen_k < 0) ? max_table_tokens : max_seqlen_k;
  const int64_t sk64 = std::min<int64_t>(raw_sk, max_table_tokens);
  const int S_k = static_cast<int>(sk64);
  const int out_cols = static_cast<int>(out_scores.size(1));
  if (M == 0 || S_k <= 0 || out_cols <= 0 || num_reqs == 0 || num_blocks == 0) {
    return;
  }
  TORCH_CHECK((reinterpret_cast<uintptr_t>(kv_cache_u8.data_ptr()) & 15u) == 0u,
              "fp8_mqa_logits_4h_paged_scores_sm120: kv_cache_u8 must be 16-byte aligned");
  TORCH_CHECK((reinterpret_cast<uintptr_t>(q_fp8.data_ptr()) & 3u) == 0u,
              "fp8_mqa_logits_4h_paged_scores_sm120: q_fp8 must be 4-byte aligned");

  const c10::cuda::CUDAGuard device_guard(dev);
  const cudaStream_t stream = c10::cuda::getCurrentCUDAStream(dev).stream();
  const int k_chunk = static_cast<int>(
      std::max<int64_t>(64, ((k_chunk_arg + 63) / 64) * 64));
  const int num_q_tiles = (M + 31) >> 5;
  const int num_k_chunks = (S_k + k_chunk - 1) / k_chunk;
  const dim3 grid(static_cast<unsigned int>(num_q_tiles),
                  static_cast<unsigned int>(num_k_chunks));
  const bool use_ldm = (get_paged_ldm_mode() != 0);

  const uint8_t* q_ptr = reinterpret_cast<const uint8_t*>(q_fp8.data_ptr());
  const uint8_t* kv_ptr = kv_cache_u8.data_ptr<uint8_t>();
  const float* w_ptr = weights.data_ptr<float>();
  const int32_t* bt_ptr = block_table.data_ptr<int32_t>();
  const int32_t* ke_ptr = row_ends.data_ptr<int32_t>();
  float* out_ptr = out_scores.data_ptr<float>();
  const int64_t out_stride0 = out_scores.stride(0);

  if (multi_req) {
    if (use_ldm) {
      fp8_mqa_logits_4h_paged_scores_kernel<true, true><<<grid, 256u, 0, stream>>>(
          q_ptr, kv_ptr, w_ptr, bt_ptr, ks_ptr, ke_ptr, req_ptr, out_ptr,
          M, S_k, num_reqs, num_blocks, max_num_blocks, kv_block_byte_stride,
          bt_stride0, out_cols, out_stride0, k_chunk);
    } else {
      fp8_mqa_logits_4h_paged_scores_kernel<true, false><<<grid, 256u, 0, stream>>>(
          q_ptr, kv_ptr, w_ptr, bt_ptr, ks_ptr, ke_ptr, req_ptr, out_ptr,
          M, S_k, num_reqs, num_blocks, max_num_blocks, kv_block_byte_stride,
          bt_stride0, out_cols, out_stride0, k_chunk);
    }
  } else {
    if (use_ldm) {
      fp8_mqa_logits_4h_paged_scores_kernel<false, true><<<grid, 256u, 0, stream>>>(
          q_ptr, kv_ptr, w_ptr, bt_ptr, ks_ptr, ke_ptr, nullptr, out_ptr,
          M, S_k, num_reqs, num_blocks, max_num_blocks, kv_block_byte_stride,
          bt_stride0, out_cols, out_stride0, k_chunk);
    } else {
      fp8_mqa_logits_4h_paged_scores_kernel<false, false><<<grid, 256u, 0, stream>>>(
          q_ptr, kv_ptr, w_ptr, bt_ptr, ks_ptr, ke_ptr, nullptr, out_ptr,
          M, S_k, num_reqs, num_blocks, max_num_blocks, kv_block_byte_stride,
          bt_stride0, out_cols, out_stride0, k_chunk);
    }
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

__global__ void probe_sm120_fp8_mqa_paged_tc_kernel(int* out_flag) {
  if (threadIdx.x == 0 && blockIdx.x == 0) {
    *out_flag = FLAN_SM120_FP8_MQA_PAGED_TC_ENABLED;
  }
}

bool has_sm120_fp8_mqa_paged_tc() {
  static std::mutex probe_mu;
  static int cached[16] = {-1, -1, -1, -1, -1, -1, -1, -1,
                           -1, -1, -1, -1, -1, -1, -1, -1};
  int dev = 0;
  if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 16) {
    dev = 0;
  }
  {
    std::lock_guard<std::mutex> lock(probe_mu);
    if (cached[dev] >= 0) return cached[dev] != 0;
  }
  const cudaStream_t stream = c10::cuda::getCurrentCUDAStream(dev).stream();
  cudaStreamCaptureStatus cap_status = cudaStreamCaptureStatusNone;
  if (cudaStreamIsCapturing(stream, &cap_status) == cudaSuccess) {
    TORCH_CHECK(cap_status == cudaStreamCaptureStatusNone,
                "has_sm120_fp8_mqa_paged_tc: cannot be called during CUDA graph capture");
  }
  auto flag = torch::zeros(
      {1}, torch::TensorOptions().dtype(torch::kInt32).device(torch::kCUDA, dev));
  probe_sm120_fp8_mqa_paged_tc_kernel<<<1, 1, 0, stream>>>(flag.data_ptr<int>());
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  const bool ok = flag.item<int>() != 0;
  {
    std::lock_guard<std::mutex> lock(probe_mu);
    cached[dev] = ok ? 1 : 0;
  }
  return ok;
}

}  // namespace flan_fp8_mqa_4h_paged

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("fp8_mqa_logits_4h_paged_fused_topk_sm120",
        &flan_fp8_mqa_4h_paged::fp8_mqa_logits_4h_paged_fused_topk_sm120,
        "SM120 direct paged 4-head FP8 Tensor-Core MQA logits + exact per-row top-k (prefill, block_size=64, zero gather)",
        py::arg("q_fp8"),
        py::arg("kv_cache_u8"),
        py::arg("weights"),
        py::arg("block_table"),
        py::arg("row_ends"),
        py::arg("topk_indices"),
        py::arg("max_seqlen_k") = -1,
        py::arg("topk") = -1,
        py::arg("row_starts") = py::none(),
        py::arg("req_idx") = py::none(),
        py::arg("out_overflow_cnt") = py::none());
  m.def("fp8_mqa_short_ctx_topk_sm120",
        &flan_fp8_mqa_4h_paged::fp8_mqa_short_ctx_topk_sm120,
        "SM120 deterministic vectorized short-context (L <= topk) top-k index filler (decode & short prefill, CUDA-graph safe)",
        py::arg("seq_lens_or_row_ends"),
        py::arg("topk_indices"),
        py::arg("next_n") = 1,
        py::arg("topk") = -1,
        py::arg("row_starts") = py::none(),
        py::arg("max_seqlen_k") = -1,
        py::arg("skip_if_long") = false,
        py::arg("out_any_long") = py::none());
  m.def("fp8_mqa_logits_4h_paged_scores_sm120",
        &flan_fp8_mqa_4h_paged::fp8_mqa_logits_4h_paged_scores_sm120,
        "Deterministic zero-atomic direct paged 4-head FP8 MQA FP32 logits (for 0-ULP ldm=1 vs ldm=0 verification)",
        py::arg("q_fp8"),
        py::arg("kv_cache_u8"),
        py::arg("weights"),
        py::arg("block_table"),
        py::arg("row_ends"),
        py::arg("out_scores"),
        py::arg("max_seqlen_k") = -1,
        py::arg("row_starts") = py::none(),
        py::arg("req_idx") = py::none(),
        py::arg("k_chunk") = 1024);
  m.def("reload_paged_indexer_env",
        &flan_fp8_mqa_4h_paged::reload_paged_indexer_env,
        "Reload FLAN_ML5_INDEXER_4H_PAGED_LDM env var (returns active mode: 0 or 1)");
  m.def("set_paged_ldm_mode",
        &flan_fp8_mqa_4h_paged::set_paged_ldm_mode,
        "Set direct paged indexer mode: 0 = Track 3 baseline (2-barrier + LDS.32), 1 = Astra #2 (1-barrier + ldmatrix.x4)",
        py::arg("mode"));
  m.def("get_paged_ldm_mode",
        &flan_fp8_mqa_4h_paged::get_paged_ldm_mode,
        "Get active direct paged indexer mode (0 = Track 3 baseline, 1 = Astra #2)");
  m.def("has_sm120_fp8_mqa_paged_tc",
        &flan_fp8_mqa_4h_paged::has_sm120_fp8_mqa_paged_tc,
        "Returns True if compiled with native sm_120a FP8 m16n8k32 MMA PTX");
}
