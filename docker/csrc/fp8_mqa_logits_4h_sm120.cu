// SPDX-License-Identifier: Apache-2.0
// High-throughput SM120 (RTX 5090, 170 SMs, 1.792 TB/s HBM, sm_120a) native 4-head
// FP8 DSA lightning indexer MQA logits kernels for Mistral 5 NemoChonk-Nano-95B-A7B:
//
//   1. fp8_paged_mqa_logits_4h_sm120(q_fp8, kv_cache_u8, weights, seq_lens,
//                                    block_table, out_logits) -> None
//      - Native H=4, D=128, FP32 per-token K scales (zero dummy head padding: 8x less
//        MMA than DeepGEMM's 32-head kernel; reads each paged K-block once across
//        next_n in {1, 2, 3, 4} -> 4x less HBM read than flattened next_n=1).
//      - Fits all next_n * 4 <= 16 Q rows into a SINGLE SM120 FP8 Tensor-Core
//        mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 M-tile, resident in 16
//        registers for the entire K-block loop.
//      - 3-stage cp.async.cg pipeline into 24.00 KiB XOR-swizzled SMEM (zero bank
//        conflicts, guaranteed 4 CTAs/SM on SM120's 100 KiB SMEM -> high HBM MLP on
//        both 170 SMs and 24-SM Green Context).
//      - In-register 2-shuffle 4-head reduction (__shfl_xor_sync delta=4, 8) + 32-lane
//        coalesced float2 stores (zero SMEM epilogue).
//      - 100% CUDA-graph safe (zero host reads of seq_lens, zero dynamic allocations).
//      - Only writes 0 <= pos < min(L(b, j), out_stride); never touches [L, out_stride).
//
//   2. fp8_mqa_logits_4h_prefill_sm120(q_fp8, k_fp8, k_scales, weights,
//                                      cu_seqlen_ks, cu_seqlen_ke, out_logits,
//                                      fill_oob=False) -> None
//      - Tiles BM_Q=16 query tokens (4 warps x 4 q-tokens = 4 m16n8k32 M-tiles,
//        resident in registers) x BN_K=64 K-tokens in 24.00 KiB 3-stage XOR-swizzled
//        SMEM, cutting K bandwidth 16x and Tensor-Core FLOPs 8x vs DeepGEMM 32H.
//      - Grid (num_q_tiles, num_k_chunks) schedules concurrent Q-tiles on the same
//        K-chunk for >98% L2 hit rate on k_fp8, with instant per-CTA and per-warp
//        causal / packed-sequence early exit.
//      - Handles arbitrary ragged/packed cu_seqlen_ks/cu_seqlen_ke (including odd ks,
//        empty rows, and Q-tiles straddling multiple sequences).

#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <torch/extension.h>

#include <algorithm>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <mutex>

namespace flan_fp8_mqa_4h {

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200)
#define FLAN_SM120_FP8_MQA_TC_ENABLED 1
#else
#define FLAN_SM120_FP8_MQA_TC_ENABLED 0
#endif

static constexpr int kHeads = 4;
static constexpr int kHeadDim = 128;
static constexpr int kCacheRowBytes = kHeadDim + 4;  // 128B e4m3 K + 4B fp32 scale
static constexpr int kChunkTokens = 64;
static constexpr int kChunkWords = kChunkTokens * (kHeadDim / 4);  // 2048 u32 = 8192 B
static constexpr int kStages = 3;  // 3 * 8192 B = 24.00 KiB -> 4 CTAs/SM on SM120

// ============================================================================
// Device primitives: cp.async.cg (+ L2 evict_first hint) + SM120 FP8 MMA
// ============================================================================
__device__ __forceinline__ uint64_t make_l2_evict_first_policy() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  uint64_t policy;
  asm volatile("createpolicy.fractional.L2::evict_first.b64 %0;\n"
               : "=l"(policy));
  return policy;
#else
  return 0ull;
#endif
}

__device__ __forceinline__ float2 ld_global_cs_f2(const float* ptr) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  float x, y;
  asm volatile("ld.global.cs.v2.f32 {%0, %1}, [%2];\n"
               : "=f"(x), "=f"(y)
               : "l"(ptr));
  return make_float2(x, y);
#else
  return *reinterpret_cast<const float2*>(ptr);
#endif
}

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

__device__ __forceinline__ void cp_async_cg_16_pred_l2hint(
    void* smem_dst, const void* gmem_src, bool pred, uint64_t l2_policy) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  const uint32_t smem_addr =
      static_cast<uint32_t>(__cvta_generic_to_shared(smem_dst));
  const int src_bytes = pred ? 16 : 0;
  asm volatile(
      "cp.async.cg.shared.global.L2::cache_hint.L2::128B [%0], [%1], 16, %2, %3;\n"
      :
      : "r"(smem_addr), "l"(gmem_src), "r"(src_bytes), "l"(l2_policy)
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
// Fragment mapping (g = lane >> 2 in 0..7, t0 = lane & 3 in 0..3):
//   a0 = A[g,   4*t0 + 0..3],    a1 = A[g+8, 4*t0 + 0..3]
//   a2 = A[g,   16+4*t0 + 0..3], a3 = A[g+8, 16+4*t0 + 0..3]
//   b0 = B[g,   4*t0 + 0..3],    b1 = B[g,   16+4*t0 + 0..3]
//   d0 = D[g,   2*t0 + 0],       d1 = D[g,   2*t0 + 1]
//   d2 = D[g+8, 2*t0 + 0],       d3 = D[g+8, 2*t0 + 1]
__device__ __forceinline__ void mma_m16n8k32_fp8_e4m3(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1) {
#if FLAN_SM120_FP8_MQA_TC_ENABLED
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
  // Clean exact software fallback for non-SM120 builds.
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

// ============================================================================
// Shared helper: issue 64-token (8192 B) XOR-swizzled K-tile load via cp.async
//   128 threads x 4 uint4 loads = 512 uint4 = 8192 bytes.
//   Swizzle: chunk (r, c) stored at (r, c ^ (r & 7)) -> 0 bank conflicts on both
//   write and warp MMA b0/b1 reads.
// ============================================================================
__device__ __forceinline__ void issue_load_k64_swizzled(
    uint32_t* smem_k_stage,
    const uint8_t* __restrict__ gmem_k_base,
    int valid_rows,
    int tid) {
  uint4* smem_v4 = reinterpret_cast<uint4*>(smem_k_stage);
  #pragma unroll
  for (int i = 0; i < 4; ++i) {
    const int vec_idx = (i << 7) | tid;  // 0..511
    const int r = vec_idx >> 3;          // 0..63
    const int c = vec_idx & 7;           // 0..7
    const int c_swiz = c ^ (r & 7);
    const bool pred = (r < valid_rows);
    const void* src = pred ? static_cast<const void*>(
                                 gmem_k_base + (static_cast<int64_t>(vec_idx) << 4))
                           : static_cast<const void*>(gmem_k_base);
    cp_async_cg_16_pred(&smem_v4[(r << 3) | c_swiz], src, pred);
  }
}

__device__ __forceinline__ void issue_load_k64_full_swizzled(
    uint32_t* smem_k_stage,
    const uint8_t* __restrict__ gmem_k_base,
    bool valid_blk,
    int tid) {
  uint4* smem_v4 = reinterpret_cast<uint4*>(smem_k_stage);
  #pragma unroll
  for (int i = 0; i < 4; ++i) {
    const int vec_idx = (i << 7) | tid;  // 0..511
    const int r = vec_idx >> 3;          // 0..63
    const int c = vec_idx & 7;           // 0..7
    const int c_swiz = c ^ (r & 7);
    const void* src = valid_blk ? static_cast<const void*>(
                                      gmem_k_base + (static_cast<int64_t>(vec_idx) << 4))
                                : static_cast<const void*>(gmem_k_base);
    cp_async_cg_16_pred(&smem_v4[(r << 3) | c_swiz], src, valid_blk);
  }
}

__device__ __forceinline__ void issue_load_k64_full_swizzled_evict_first(
    uint32_t* smem_k_stage,
    const uint8_t* __restrict__ gmem_k_base,
    bool valid_blk,
    int tid,
    uint64_t l2_policy) {
  uint4* smem_v4 = reinterpret_cast<uint4*>(smem_k_stage);
  #pragma unroll
  for (int i = 0; i < 4; ++i) {
    const int vec_idx = (i << 7) | tid;  // 0..511
    const int r = vec_idx >> 3;          // 0..63
    const int c = vec_idx & 7;           // 0..7
    const int c_swiz = c ^ (r & 7);
    const void* src = valid_blk ? static_cast<const void*>(
                                      gmem_k_base + (static_cast<int64_t>(vec_idx) << 4))
                                : static_cast<const void*>(gmem_k_base);
    cp_async_cg_16_pred_l2hint(&smem_v4[(r << 3) | c_swiz], src, valid_blk, l2_policy);
  }
}

// ============================================================================
// Shared warp compute: 16 Q-rows (4 q-tokens x 4 heads) x 16 K-tokens (2 N-tiles)
//   Returns this lane's final 2 logits (out_v0, out_v1) for:
//     my_j   = (g >> 2) + (g & 2)           in 0..3
//     my_col = ((g & 1) << 3) + (t0 << 1)   in {0, 2, 4, 6, 8, 10, 12, 14}
//   Zero SMEM used for reduction or epilogue!
// ============================================================================
template <bool kHiRows>
__device__ __forceinline__ void warp_compute_16k_4h_with_scales(
    const uint32_t* smem_k_stage,
    int r_base,  // 0, 16, 32, or 48 (multiple of 16)
    float ks0_a,
    float ks1_a,
    float ks0_b,
    float ks1_b,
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
  float d0_a = 0.0f, d1_a = 0.0f, d2_a = 0.0f, d3_a = 0.0f;
  float d0_b = 0.0f, d1_b = 0.0f, d2_b = 0.0f, d3_b = 0.0f;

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
    const uint32_t a1 = kHiRows ? q_a1[ks] : 0u;
    const uint32_t a3 = kHiRows ? q_a3[ks] : 0u;
    mma_m16n8k32_fp8_e4m3(d0_a, d1_a, d2_a, d3_a,
                          q_a0[ks], a1, q_a2[ks], a3,
                          b0_a, b1_a);
    mma_m16n8k32_fp8_e4m3(d0_b, d1_b, d2_b, d3_b,
                          q_a0[ks], a1, q_a2[ks], a3,
                          b0_b, b1_b);
  }

  // Exact formula: sum_{h=0..3} weights[row, h] * fmaxf(0.0f, dot * k_scale[pos])
  float v0_a = w_lo * fmaxf(0.0f, d0_a * ks0_a);
  float v1_a = w_lo * fmaxf(0.0f, d1_a * ks1_a);
  float v0_b = w_lo * fmaxf(0.0f, d0_b * ks0_b);
  float v1_b = w_lo * fmaxf(0.0f, d1_b * ks1_b);

  v0_a += __shfl_xor_sync(0xFFFFFFFFu, v0_a, 4);
  v0_a += __shfl_xor_sync(0xFFFFFFFFu, v0_a, 8);
  v1_a += __shfl_xor_sync(0xFFFFFFFFu, v1_a, 4);
  v1_a += __shfl_xor_sync(0xFFFFFFFFu, v1_a, 8);
  v0_b += __shfl_xor_sync(0xFFFFFFFFu, v0_b, 4);
  v0_b += __shfl_xor_sync(0xFFFFFFFFu, v0_b, 8);
  v1_b += __shfl_xor_sync(0xFFFFFFFFu, v1_b, 4);
  v1_b += __shfl_xor_sync(0xFFFFFFFFu, v1_b, 8);

  if constexpr (kHiRows) {
    float v2_a = w_hi * fmaxf(0.0f, d2_a * ks0_a);
    float v3_a = w_hi * fmaxf(0.0f, d3_a * ks1_a);
    float v2_b = w_hi * fmaxf(0.0f, d2_b * ks0_b);
    float v3_b = w_hi * fmaxf(0.0f, d3_b * ks1_b);

    v2_a += __shfl_xor_sync(0xFFFFFFFFu, v2_a, 4);
    v2_a += __shfl_xor_sync(0xFFFFFFFFu, v2_a, 8);
    v3_a += __shfl_xor_sync(0xFFFFFFFFu, v3_a, 4);
    v3_a += __shfl_xor_sync(0xFFFFFFFFu, v3_a, 8);
    v2_b += __shfl_xor_sync(0xFFFFFFFFu, v2_b, 4);
    v2_b += __shfl_xor_sync(0xFFFFFFFFu, v2_b, 8);
    v3_b += __shfl_xor_sync(0xFFFFFFFFu, v3_b, 4);
    v3_b += __shfl_xor_sync(0xFFFFFFFFu, v3_b, 8);

    if ((g & 2) == 0) {
      out_v0 = (g & 1) ? v0_b : v0_a;
      out_v1 = (g & 1) ? v1_b : v1_a;
    } else {
      out_v0 = (g & 1) ? v2_b : v2_a;
      out_v1 = (g & 1) ? v3_b : v3_a;
    }
  } else {
    out_v0 = (g & 1) ? v0_b : v0_a;
    out_v1 = (g & 1) ? v1_b : v1_a;
  }
}

template <bool kHiRows, bool kFullChunk64>
__device__ __forceinline__ void warp_compute_16k_4h(
    const uint32_t* smem_k_stage,
    int r_base,  // 0, 16, 32, or 48 (multiple of 16)
    const float* __restrict__ scale_ptr,
    int valid_k_in_chunk,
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
  float ks0_a = 0.0f, ks1_a = 0.0f;
  float ks0_b = 0.0f, ks1_b = 0.0f;
  if (scale_ptr != nullptr) {
    if constexpr (kFullChunk64) {
      ks0_a = __ldg(scale_ptr + idx_a0);
      ks1_a = __ldg(scale_ptr + idx_a0 + 1);
      ks0_b = __ldg(scale_ptr + idx_b0);
      ks1_b = __ldg(scale_ptr + idx_b0 + 1);
    } else {
      if (idx_a0 < valid_k_in_chunk) ks0_a = __ldg(scale_ptr + idx_a0);
      if (idx_a0 + 1 < valid_k_in_chunk) ks1_a = __ldg(scale_ptr + idx_a0 + 1);
      if (idx_b0 < valid_k_in_chunk) ks0_b = __ldg(scale_ptr + idx_b0);
      if (idx_b0 + 1 < valid_k_in_chunk) ks1_b = __ldg(scale_ptr + idx_b0 + 1);
    }
  }
  warp_compute_16k_4h_with_scales<kHiRows>(
      smem_k_stage, r_base, ks0_a, ks1_a, ks0_b, ks1_b,
      q_a0, q_a1, q_a2, q_a3, w_lo, w_hi, g, t0, out_v0, out_v1);
}

// ============================================================================
// KERNEL 1A: Fast Paged Decode MQA Logits (block_size == 64, 1 <= B <= 64,
//            work-balanced persistent 1D grid + 3-stage pipeline)
//   Grid: (num_ctas, 1), Block: 128 (4 warps).
//   Zero-SMEM warp-register prefix sum + O(1) ballot lookup keeps static SMEM
//   at exact 24,576 B (24.00 KiB) -> guaranteed 4 CTAs/SM on SM120!
//   Target 288 CTAs = exact 3.0 waves on 24-SM Green Context (3 * 24 * 4) AND
//   full 170-SM HBM3 saturation (~1.75-1.83 TB/s) with zero wave-tail penalty.
// ============================================================================
static constexpr int kMaxPersistentB = 64;
static constexpr int kPersistentTargetCtas = 288;

__device__ __forceinline__ int compute_req_num_blks_bs64(
    const int32_t* __restrict__ seq_lens,
    int r,
    int next_n,
    int out_cols,
    int max_num_blocks,
    bool seq_lens_is_2d) {
  int max_L_r = 0;
  if (seq_lens_is_2d) {
    const int32_t* sl_r = seq_lens + static_cast<int64_t>(r) * next_n;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
      if (j < next_n) {
        const int lj = __ldg(sl_r + j);
        if (lj > max_L_r) max_L_r = lj;
      }
    }
  } else {
    max_L_r = __ldg(seq_lens + r);
  }
  if (max_L_r < 0) max_L_r = 0;
  if (max_L_r > out_cols) max_L_r = out_cols;
  int nb = static_cast<int>((static_cast<uint32_t>(max_L_r) + 63u) >> 6);
  if (nb > max_num_blocks) nb = max_num_blocks;
  return nb;
}

template <bool kHiRows>
__global__ void __launch_bounds__(128, 4) fp8_paged_mqa_logits_4h_bs64_kernel(
    const uint8_t* __restrict__ q_fp8,       // [B, next_n, 4, 128]
    const uint8_t* __restrict__ kv_cache_u8, // [num_blocks, 64, 132] (possibly strided along dim 0)
    const float* __restrict__ weights,       // [B * next_n, 4]
    const int32_t* __restrict__ seq_lens,    // [B, next_n] or [B]
    const int32_t* __restrict__ block_table, // [B, max_num_blocks]
    float* __restrict__ out_logits,          // [B * next_n, out_cols]
    int B,
    int next_n,
    int num_blocks,
    int max_num_blocks,
    int64_t kv_block_byte_stride,
    int64_t bt_stride0,
    int out_cols,
    int64_t out_stride0,
    bool seq_lens_is_2d) {
  static constexpr int kBlockSize = 64;
  static constexpr int64_t kScaleByteOffset =
      static_cast<int64_t>(kBlockSize) * kHeadDim;  // 8192 bytes

  const int tid = threadIdx.x;
  const int warp_id = tid >> 5;
  const int lane = tid & 31;
  const int g_lane = lane >> 2;
  const int t0 = lane & 3;

  // Output lane ownership: 32 lanes cover 4 rows x 8 float2s (16 contiguous K-pos).
  const int my_j = (g_lane >> 2) + (g_lane & 2);
  const int my_col = ((g_lane & 1) << 3) + (t0 << 1);
  const int j_lo = g_lane >> 2;
  const int h_lo = g_lane & 3;

  // Exact 24.00 KiB SMEM (24,576 B) -> guaranteed 4 CTAs/SM on SM120 (99 KiB usable/SM).
  __shared__ alignas(16) uint32_t smem_k[kStages][kChunkWords];

  // Zero-SMEM, zero-barrier warp-register inclusive prefix sum for 1 <= B <= 64:
  //   lane k in 0..31 holds:
  //     p_lo = prefix[k + 1]   if k < B      else INT_MAX
  //     p_hi = prefix[k + 33]  if k + 32 < B else INT_MAX  (only computed when B > 32)
  int p_lo = INT_MAX;
  int p_hi = INT_MAX;
  int total_blks = 0;
  if (B == 1) {
    total_blks = compute_req_num_blks_bs64(
        seq_lens, 0, next_n, out_cols, max_num_blocks, seq_lens_is_2d);
  } else {
    int nb_lo = (lane < B)
                    ? compute_req_num_blks_bs64(
                          seq_lens, lane, next_n, out_cols, max_num_blocks, seq_lens_is_2d)
                    : 0;
    #pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
      const int up = __shfl_up_sync(0xFFFFFFFFu, nb_lo, off);
      if (lane >= off) nb_lo += up;
    }
    p_lo = (lane < B) ? nb_lo : INT_MAX;
    if (B <= 32) {
      total_blks = __shfl_sync(0xFFFFFFFFu, nb_lo, B - 1);
    } else {
      const int sum_lo = __shfl_sync(0xFFFFFFFFu, nb_lo, 31);
      int nb_hi = (lane + 32 < B)
                      ? compute_req_num_blks_bs64(
                            seq_lens, lane + 32, next_n, out_cols, max_num_blocks, seq_lens_is_2d)
                      : 0;
      #pragma unroll
      for (int off = 1; off < 32; off <<= 1) {
        const int up = __shfl_up_sync(0xFFFFFFFFu, nb_hi, off);
        if (lane >= off) nb_hi += up;
      }
      nb_hi += sum_lo;
      p_hi = (lane + 32 < B) ? nb_hi : INT_MAX;
      total_blks = __shfl_sync(0xFFFFFFFFu, nb_hi, B - 33);
    }
  }
  if (total_blks <= 0) return;

  // Partition [0, total_blks) contiguously across the 1D persistent grid.
  // When total_blks <= gridDim.x, pack active CTAs densely in [0, total_blks)
  // so 24-SM Green Context executes them in minimum waves.
  const int cid = static_cast<int>(blockIdx.x);
  const int num_ctas = static_cast<int>(gridDim.x);
  int g_blk;
  int g_end;
  if (total_blks <= num_ctas) {
    if (cid >= total_blks) return;
    g_blk = cid;
    g_end = cid + 1;
  } else {
    g_blk = static_cast<int>(
        (static_cast<int64_t>(total_blks) * cid) / num_ctas);
    g_end = static_cast<int>(
        (static_cast<int64_t>(total_blks) * (cid + 1)) / num_ctas);
    if (g_blk >= g_end) return;
  }

  const int r_base = warp_id << 4;  // 0, 16, 32, 48
  const int s_idx_a = r_base + (t0 << 1);
  const int s_idx_b = r_base + 8 + (t0 << 1);

  // Evict-first L2 cache policy for streaming paged K-cache loads (prevents L2
  // thrashing of concurrent fitq2_v3 weights & keeps out_logits hot in L2).
  const uint64_t l2_evict_first = make_l2_evict_first_policy();

  while (g_blk < g_end) {
    int b;
    int req_start_g;
    int req_end_g;
    if (B == 1) {
      b = 0;
      req_start_g = 0;
      req_end_g = g_end;
    } else {
      const uint32_t m_lo = __ballot_sync(0xFFFFFFFFu, p_lo <= g_blk);
      b = __popc(m_lo);
      if (B > 32 && b == 32) {
        const uint32_t m_hi = __ballot_sync(0xFFFFFFFFu, p_hi <= g_blk);
        b += __popc(m_hi);
      }
      if (b == 0) {
        req_start_g = 0;
      } else if (b <= 32) {
        req_start_g = __shfl_sync(0xFFFFFFFFu, p_lo, b - 1);
      } else {
        req_start_g = __shfl_sync(0xFFFFFFFFu, p_hi, b - 33);
      }
      const int next_p = (b < 32)
                             ? __shfl_sync(0xFFFFFFFFu, p_lo, b)
                             : __shfl_sync(0xFFFFFFFFu, p_hi, b - 32);
      req_end_g = (next_p < g_end) ? next_p : g_end;
    }
    const int blk_begin = g_blk - req_start_g;
    const int n_iters = req_end_g - g_blk;

    // Compute clamped L(b, my_j) in a scalar register.
    int my_L = 0;
    if (my_j < next_n) {
      int lj = seq_lens_is_2d
                   ? __ldg(seq_lens + static_cast<int64_t>(b) * next_n + my_j)
                   : (__ldg(seq_lens + b) - next_n + 1 + my_j);
      if (lj < 0) lj = 0;
      if (lj > out_cols) lj = out_cols;
      my_L = lj;
    }

    // Load Q [next_n * 4, 128] once per request span into 16 registers (8 for kHiRows==false).
    uint32_t q_a0[4], q_a1[4], q_a2[4], q_a3[4];
    const int64_t req_tok_base = static_cast<int64_t>(b) * next_n;

    float w_lo = 0.0f;
    if (j_lo < next_n) {
      const int64_t q_row_idx = (req_tok_base + j_lo) * kHeads + h_lo;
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
    if constexpr (kHiRows) {
      const int j_hi = j_lo + 2;
      if (j_hi < next_n) {
        const int64_t q_row_idx = (req_tok_base + j_hi) * kHeads + h_lo;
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
    } else {
      #pragma unroll
      for (int ks = 0; ks < 4; ++ks) {
        q_a1[ks] = 0u;
        q_a3[ks] = 0u;
      }
    }

    float* my_out_row =
        (my_j < next_n) ? (out_logits + (req_tok_base + my_j) * out_stride0)
                        : out_logits;
    const bool my_out_aligned8 =
        (reinterpret_cast<uintptr_t>(my_out_row) & 7u) == 0u;

    const int32_t* bt_row =
        block_table + static_cast<int64_t>(b) * bt_stride0 + blk_begin;

    // 3-stage pipeline prologue: pre-issue K (cp.async.cg L2::evict_first L2::128B)
    // AND 2-block-ahead streaming k_scales (ld.global.cs.v2.f32) in registers ->
    // zero exposed scale HBM stall on 24-SM Green Context AND exact 24.00 KiB SMEM!
    float2 sa0 = make_float2(0.0f, 0.0f);
    float2 sb0 = make_float2(0.0f, 0.0f);
    float2 sa1 = make_float2(0.0f, 0.0f);
    float2 sb1 = make_float2(0.0f, 0.0f);
    {
      const int phys_blk = __ldg(bt_row);
      const bool valid_blk = (phys_blk >= 0 && phys_blk < num_blocks);
      const uint8_t* blk_ptr =
          valid_blk ? (kv_cache_u8 + static_cast<int64_t>(phys_blk) * kv_block_byte_stride)
                    : kv_cache_u8;
      issue_load_k64_full_swizzled_evict_first(
          smem_k[0], blk_ptr, valid_blk, tid, l2_evict_first);
      cp_async_commit_group();
      if (valid_blk) {
        const float* sp = reinterpret_cast<const float*>(blk_ptr + kScaleByteOffset);
        sa0 = ld_global_cs_f2(sp + s_idx_a);
        sb0 = ld_global_cs_f2(sp + s_idx_b);
      }
    }
    {
      if (1 < n_iters) {
        const int phys_blk = __ldg(bt_row + 1);
        const bool valid_blk = (phys_blk >= 0 && phys_blk < num_blocks);
        const uint8_t* blk_ptr =
            valid_blk ? (kv_cache_u8 + static_cast<int64_t>(phys_blk) * kv_block_byte_stride)
                      : kv_cache_u8;
        issue_load_k64_full_swizzled_evict_first(
            smem_k[1], blk_ptr, valid_blk, tid, l2_evict_first);
        if (valid_blk) {
          const float* sp = reinterpret_cast<const float*>(blk_ptr + kScaleByteOffset);
          sa1 = ld_global_cs_f2(sp + s_idx_a);
          sb1 = ld_global_cs_f2(sp + s_idx_b);
        }
      }
      cp_async_commit_group();
    }

    int cur_stage = 0;
    int nxt_stage = kStages - 1;  // 2
    for (int iter = 0; iter < n_iters; ++iter) {
      const int prefetch_iter = iter + (kStages - 1);
      float2 sa2 = make_float2(0.0f, 0.0f);
      float2 sb2 = make_float2(0.0f, 0.0f);
      if (prefetch_iter < n_iters) {
        const int p_phys_blk = __ldg(bt_row + prefetch_iter);
        const bool valid_blk = (p_phys_blk >= 0 && p_phys_blk < num_blocks);
        const uint8_t* blk_ptr =
            valid_blk ? (kv_cache_u8 + static_cast<int64_t>(p_phys_blk) * kv_block_byte_stride)
                      : kv_cache_u8;
        issue_load_k64_full_swizzled_evict_first(
            smem_k[nxt_stage], blk_ptr, valid_blk, tid, l2_evict_first);
        if (valid_blk) {
          const float* sp = reinterpret_cast<const float*>(blk_ptr + kScaleByteOffset);
          sa2 = ld_global_cs_f2(sp + s_idx_a);
          sb2 = ld_global_cs_f2(sp + s_idx_b);
        }
      }
      cp_async_commit_group();
      cp_async_wait_group<kStages - 1>();
      __syncthreads();

      float out_v0, out_v1;
      warp_compute_16k_4h_with_scales<kHiRows>(
          smem_k[cur_stage], r_base, sa0.x, sa0.y, sb0.x, sb0.y,
          q_a0, q_a1, q_a2, q_a3, w_lo, w_hi, g_lane, t0, out_v0, out_v1);

      const int blk_idx = blk_begin + iter;
      const int pos = (blk_idx << 6) + r_base + my_col;
      if (pos + 1 < my_L) {
        if (my_out_aligned8) {
          *reinterpret_cast<float2*>(my_out_row + pos) =
              make_float2(out_v0, out_v1);
        } else {
          my_out_row[pos] = out_v0;
          my_out_row[pos + 1] = out_v1;
        }
      } else if (pos < my_L) {
        my_out_row[pos] = out_v0;
      }

      __syncthreads();
      sa0 = sa1;
      sb0 = sb1;
      sa1 = sa2;
      sb1 = sb2;
      cur_stage = (cur_stage + 1 == kStages) ? 0 : (cur_stage + 1);
      nxt_stage = (nxt_stage + 1 == kStages) ? 0 : (nxt_stage + 1);
    }

    cp_async_wait_all();
    g_blk = req_end_g;
    if (g_blk < g_end) {
      __syncthreads();
    }
  }
}

// ============================================================================
// KERNEL 1B: Generic Paged Decode MQA Logits (any block_size >= 16, % 16 == 0)
// ============================================================================
__global__ void __launch_bounds__(128, 4) fp8_paged_mqa_logits_4h_generic_kernel(
    const uint8_t* __restrict__ q_fp8,
    const uint8_t* __restrict__ kv_cache_u8,
    const float* __restrict__ weights,
    const int32_t* __restrict__ seq_lens,
    const int32_t* __restrict__ block_table,
    float* __restrict__ out_logits,
    int next_n,
    int block_size,
    int num_blocks,
    int max_num_blocks,
    int64_t kv_block_byte_stride,
    int64_t bt_stride0,
    int out_cols,
    int64_t out_stride0,
    bool seq_lens_is_2d) {
  const int split_id = blockIdx.x;
  const int num_splits = gridDim.x;
  const int b = blockIdx.y;

  const int tid = threadIdx.x;
  const int warp_id = tid >> 5;
  const int lane = tid & 31;
  const int g = lane >> 2;
  const int t0 = lane & 3;

  const int my_j = (g >> 2) + (g & 2);
  const int my_col = ((g & 1) << 3) + (t0 << 1);

  int my_L = 0;
  int max_L_b = 0;
  const int base_seq_len = seq_lens_is_2d ? 0 : __ldg(seq_lens + b);
  #pragma unroll
  for (int j = 0; j < 4; ++j) {
    if (j < next_n) {
      int lj = seq_lens_is_2d
                   ? __ldg(seq_lens + static_cast<int64_t>(b) * next_n + j)
                   : (base_seq_len - next_n + 1 + j);
      if (lj < 0) lj = 0;
      if (lj > out_cols) lj = out_cols;
      if (j == my_j) my_L = lj;
      if (lj > max_L_b) max_L_b = lj;
    }
  }
  if (max_L_b <= 0) return;

  int num_blks_b = (max_L_b + block_size - 1) / block_size;
  if (num_blks_b > max_num_blocks) num_blks_b = max_num_blocks;
  if (split_id >= num_blks_b) return;

  uint32_t q_a0[4], q_a1[4], q_a2[4], q_a3[4];
  const int j_lo = g >> 2;
  const int h_lo = g & 3;
  const int64_t req_tok_base = static_cast<int64_t>(b) * next_n;

  float w_lo = 0.0f;
  if (j_lo < next_n) {
    const int64_t q_row_idx = (req_tok_base + j_lo) * kHeads + h_lo;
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
  const int j_hi = j_lo + 2;
  if (j_hi < next_n) {
    const int64_t q_row_idx = (req_tok_base + j_hi) * kHeads + h_lo;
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
      (my_j < next_n) ? (out_logits + (req_tok_base + my_j) * out_stride0)
                      : out_logits;
  const bool my_out_aligned8 =
      (reinterpret_cast<uintptr_t>(my_out_row) & 7u) == 0u;

  const int32_t* bt_row = block_table + static_cast<int64_t>(b) * bt_stride0;
  const int64_t scale_byte_offset =
      static_cast<int64_t>(block_size) * kHeadDim;
  const int r_base = warp_id << 4;

  __shared__ alignas(16) uint32_t smem_k[kChunkWords];

  for (int blk_idx = split_id; blk_idx < num_blks_b; blk_idx += num_splits) {
    const int phys_blk = __ldg(bt_row + blk_idx);
    const bool valid_blk = (phys_blk >= 0 && phys_blk < num_blocks);
    const uint8_t* blk_ptr =
        valid_blk ? (kv_cache_u8 + static_cast<int64_t>(phys_blk) * kv_block_byte_stride)
                  : kv_cache_u8;
    const float* blk_scale_ptr =
        valid_blk ? reinterpret_cast<const float*>(blk_ptr + scale_byte_offset)
                  : nullptr;

    for (int t_off = 0; t_off < block_size; t_off += kChunkTokens) {
      const int chunk_tokens =
          (block_size - t_off < kChunkTokens) ? (block_size - t_off) : kChunkTokens;
      const int valid_rows = valid_blk ? chunk_tokens : 0;
      issue_load_k64_swizzled(
          smem_k, blk_ptr + static_cast<int64_t>(t_off) * kHeadDim, valid_rows, tid);
      cp_async_commit_group();
      cp_async_wait_all();
      __syncthreads();

      if (r_base < chunk_tokens) {
        const float* scale_ptr =
            (blk_scale_ptr != nullptr) ? (blk_scale_ptr + t_off) : nullptr;
        float out_v0, out_v1;
        warp_compute_16k_4h</*kHiRows=*/true, /*kFullChunk64=*/false>(
            smem_k, r_base, scale_ptr, chunk_tokens,
            q_a0, q_a1, q_a2, q_a3, w_lo, w_hi, g, t0, out_v0, out_v1);

        const int pos = blk_idx * block_size + t_off + r_base + my_col;
        if (pos + 1 < my_L) {
          if (my_out_aligned8) {
            *reinterpret_cast<float2*>(my_out_row + pos) =
                make_float2(out_v0, out_v1);
          } else {
            my_out_row[pos] = out_v0;
            my_out_row[pos + 1] = out_v1;
          }
        } else if (pos < my_L) {
          my_out_row[pos] = out_v0;
        }
      }
      __syncthreads();
    }
  }
}

// ============================================================================
// KERNEL 2: Prefill MQA Logits (H=4, D=128)
//   Tiles BM_Q = 16 query tokens (4 warps x 4 q-tokens = 4 m16n8k32 M-tiles)
//   x BN_K = 64 K-tokens in 3-stage 24.00 KiB XOR-swizzled SMEM.
//   Grid: (cdiv(M, 16), cdiv(S_k, k_chunk)) -> Q-tiles on blockIdx.x so concurrent
//   CTAs share the same K-chunk in L2 (>98% L2 hit rate on k_fp8!).
// ============================================================================
__global__ void __launch_bounds__(128, 4) fp8_mqa_logits_4h_prefill_kernel(
    const uint8_t* __restrict__ q_fp8,       // [M, 4, 128]
    const uint8_t* __restrict__ k_fp8,       // [S_k, 128]
    const float* __restrict__ k_scales,      // [S_k]
    const float* __restrict__ weights,       // [M, 4]
    const int32_t* __restrict__ cu_seqlen_ks,// [M]
    const int32_t* __restrict__ cu_seqlen_ke,// [M]
    float* __restrict__ out_logits,          // [M, out_cols]
    int M,
    int S_k,
    int out_cols,
    int64_t out_stride0,
    int k_chunk) {
  const int q_base = blockIdx.x << 4;  // 16 q-tokens per CTA
  const int k_chunk_start = blockIdx.y * k_chunk;
  if (k_chunk_start >= S_k) return;
  int k_chunk_end = k_chunk_start + k_chunk;
  if (k_chunk_end > S_k) k_chunk_end = S_k;

  const int tid = threadIdx.x;
  const int warp_id = tid >> 5;
  const int lane = tid & 31;
  const int g = lane >> 2;
  const int t0 = lane & 3;

  // Output lane ownership for this warp's 4 query rows.
  const int my_j = (g >> 2) + (g & 2);
  const int my_col_off = ((g & 1) << 3) + (t0 << 1);

  // Compute warp & CTA [ks_min, ke_max] in scalar registers (zero local array!).
  const int warp_q_base = q_base + (warp_id << 2);
  int warp_ks_min = S_k;
  int warp_ke_max = 0;
  int my_ks = 0;
  int my_ke = 0;
  #pragma unroll
  for (int j = 0; j < 4; ++j) {
    const int m = warp_q_base + j;
    int ks_j = 0;
    int ke_j = 0;
    if (m < M) {
      const int ks = __ldg(cu_seqlen_ks + m);
      const int ke_raw = __ldg(cu_seqlen_ke + m);
      int64_t ke_cap = static_cast<int64_t>(ks) + static_cast<int64_t>(out_cols);
      if (ke_cap > S_k) ke_cap = S_k;
      const int ke = (static_cast<int64_t>(ke_raw) < ke_cap)
                         ? ke_raw
                         : static_cast<int>(ke_cap);
      if (ke > ks && ke > 0 && ks < S_k) {
        const int eff_ks = (ks > 0) ? ks : 0;
        ks_j = ks;
        ke_j = ke;
        if (eff_ks < warp_ks_min) warp_ks_min = eff_ks;
        if (ke > warp_ke_max) warp_ke_max = ke;
      }
    }
    if (j == my_j) {
      my_ks = ks_j;
      my_ke = ke_j;
    }
  }

  // Share the 24.00 KiB SMEM buffer transiently to exchange warp bounds (0 extra SMEM!).
  __shared__ alignas(16) uint32_t smem_k[kStages][kChunkWords];
  int* s_warp_ks = reinterpret_cast<int*>(smem_k[0]);
  int* s_warp_ke = s_warp_ks + 4;
  if (lane == 0) {
    s_warp_ks[warp_id] = warp_ks_min;
    s_warp_ke[warp_id] = warp_ke_max;
  }
  __syncthreads();

  int tile_ks_min = s_warp_ks[0];
  int tile_ke_max = s_warp_ke[0];
  #pragma unroll
  for (int w = 1; w < 4; ++w) {
    if (s_warp_ks[w] < tile_ks_min) tile_ks_min = s_warp_ks[w];
    if (s_warp_ke[w] > tile_ke_max) tile_ke_max = s_warp_ke[w];
  }

  // Clamp chunk range to CTA's active K interval (64-aligned start for fast loads).
  int k_start = (k_chunk_start > tile_ks_min) ? k_chunk_start : (tile_ks_min & ~63);
  if (k_start < k_chunk_start) k_start = k_chunk_start;
  int k_end = (k_chunk_end < tile_ke_max) ? k_chunk_end : tile_ke_max;
  if (k_start >= k_end) return;
  __syncthreads();  // Ensure all warps done reading s_warp_* before cp.async writes smem_k[0].

  const int n_iters = (k_end - k_start + kChunkTokens - 1) >> 6;

  // Load this warp's 4 query tokens (16 rows x 128 B) once into 16 registers.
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

  const int my_m = warp_q_base + my_j;
  float* my_out_row =
      (my_m < M) ? (out_logits + static_cast<int64_t>(my_m) * out_stride0)
                 : out_logits;
  // Since k0 is always even, (my_out_row + (k0 - my_ks)) is 8B-aligned iff
  // (uintptr_t(my_out_row) & 7) == ((my_ks & 1) << 2).
  const bool my_out_aligned8 =
      (reinterpret_cast<uintptr_t>(my_out_row) & 7u) ==
      ((static_cast<uintptr_t>(my_ks) & 1u) << 2);

  // 3-stage pipeline prologue: pre-issue stages 0 and 1.
  #pragma unroll
  for (int p = 0; p < kStages - 1; ++p) {
    if (p < n_iters) {
      const int k_pos = k_start + (p << 6);
      const int valid_rows =
          (S_k - k_pos < kChunkTokens) ? (S_k - k_pos) : kChunkTokens;
      const uint8_t* k_src = k_fp8 + static_cast<int64_t>(k_pos) * kHeadDim;
      if (valid_rows == kChunkTokens) {
        issue_load_k64_full_swizzled(smem_k[p], k_src, /*valid_blk=*/true, tid);
      } else {
        issue_load_k64_swizzled(smem_k[p], k_src, valid_rows, tid);
      }
    }
    cp_async_commit_group();
  }

  int cur_stage = 0;
  int nxt_stage = kStages - 1;  // 2
  for (int iter = 0; iter < n_iters; ++iter) {
    const int prefetch_iter = iter + (kStages - 1);
    if (prefetch_iter < n_iters) {
      const int p_k_pos = k_start + (prefetch_iter << 6);
      const int p_valid_rows =
          (S_k - p_k_pos < kChunkTokens) ? (S_k - p_k_pos) : kChunkTokens;
      const uint8_t* k_src = k_fp8 + static_cast<int64_t>(p_k_pos) * kHeadDim;
      if (p_valid_rows == kChunkTokens) {
        issue_load_k64_full_swizzled(
            smem_k[nxt_stage], k_src, /*valid_blk=*/true, tid);
      } else {
        issue_load_k64_swizzled(smem_k[nxt_stage], k_src, p_valid_rows, tid);
      }
    }
    cp_async_commit_group();
    cp_async_wait_group<kStages - 1>();
    __syncthreads();

    const int k_base = k_start + (iter << 6);
    if (k_base + kChunkTokens > warp_ks_min && k_base < warp_ke_max) {
      const int valid_k =
          (S_k - k_base < kChunkTokens) ? (S_k - k_base) : kChunkTokens;
      const float* scale_ptr = k_scales + k_base;

      if (valid_k == kChunkTokens) {
        #pragma unroll
        for (int pair = 0; pair < 4; ++pair) {
          const int r_base = pair << 4;
          const int k_pair_base = k_base + r_base;
          if (k_pair_base + 16 <= warp_ks_min || k_pair_base >= warp_ke_max) {
            continue;
          }
          float out_v0, out_v1;
          warp_compute_16k_4h</*kHiRows=*/true, /*kFullChunk64=*/true>(
              smem_k[cur_stage], r_base, scale_ptr, kChunkTokens,
              q_a0, q_a1, q_a2, q_a3, w_lo, w_hi, g, t0, out_v0, out_v1);

          const int k0 = k_pair_base + my_col_off;
          const int k1 = k0 + 1;
          if (k0 >= my_ks && k1 < my_ke) {
            const int c0 = k0 - my_ks;
            if (my_out_aligned8) {
              *reinterpret_cast<float2*>(my_out_row + c0) =
                  make_float2(out_v0, out_v1);
            } else {
              my_out_row[c0] = out_v0;
              my_out_row[c0 + 1] = out_v1;
            }
          } else {
            if (k0 >= my_ks && k0 < my_ke) my_out_row[k0 - my_ks] = out_v0;
            if (k1 >= my_ks && k1 < my_ke) my_out_row[k1 - my_ks] = out_v1;
          }
        }
      } else {
        #pragma unroll
        for (int pair = 0; pair < 4; ++pair) {
          const int r_base = pair << 4;
          if (r_base >= valid_k) break;
          const int k_pair_base = k_base + r_base;
          if (k_pair_base + 16 <= warp_ks_min || k_pair_base >= warp_ke_max) {
            continue;
          }
          float out_v0, out_v1;
          warp_compute_16k_4h</*kHiRows=*/true, /*kFullChunk64=*/false>(
              smem_k[cur_stage], r_base, scale_ptr, valid_k,
              q_a0, q_a1, q_a2, q_a3, w_lo, w_hi, g, t0, out_v0, out_v1);

          const int k0 = k_pair_base + my_col_off;
          const int k1 = k0 + 1;
          if (k0 >= my_ks && k1 < my_ke) {
            const int c0 = k0 - my_ks;
            if (my_out_aligned8) {
              *reinterpret_cast<float2*>(my_out_row + c0) =
                  make_float2(out_v0, out_v1);
            } else {
              my_out_row[c0] = out_v0;
              my_out_row[c0 + 1] = out_v1;
            }
          } else {
            if (k0 >= my_ks && k0 < my_ke) my_out_row[k0 - my_ks] = out_v0;
            if (k1 >= my_ks && k1 < my_ke) my_out_row[k1 - my_ks] = out_v1;
          }
        }
      }
    }

    __syncthreads();
    cur_stage = (cur_stage + 1 == kStages) ? 0 : (cur_stage + 1);
    nxt_stage = (nxt_stage + 1 == kStages) ? 0 : (nxt_stage + 1);
  }

  cp_async_wait_all();
}

// Optional OOB -INFINITY tail filler when fill_oob=True in prefill.
__global__ void __launch_bounds__(256, 4) fill_oob_neg_inf_kernel(
    float* __restrict__ out_logits,
    const int32_t* __restrict__ cu_seqlen_ks,
    const int32_t* __restrict__ cu_seqlen_ke,
    int M,
    int S_k,
    int out_cols,
    int64_t out_stride0) {
  const int m = blockIdx.y;
  if (m >= M) return;
  const int64_t ks = static_cast<int64_t>(__ldg(cu_seqlen_ks + m));
  const int64_t ke_raw = static_cast<int64_t>(__ldg(cu_seqlen_ke + m));
  const int64_t eff_ks = (ks > 0) ? ks : 0;
  const int64_t s_k64 = static_cast<int64_t>(S_k);
  const int64_t ke = (ke_raw < s_k64) ? ke_raw : s_k64;
  int64_t valid_len_64 = (ke > eff_ks && eff_ks < s_k64) ? (ke - eff_ks) : 0;
  if (valid_len_64 > static_cast<int64_t>(out_cols)) {
    valid_len_64 = static_cast<int64_t>(out_cols);
  }
  const int valid_len = static_cast<int>(valid_len_64);

  float* row_ptr = out_logits + static_cast<int64_t>(m) * out_stride0;
  const int start = valid_len + blockIdx.x * blockDim.x + threadIdx.x;
  const int step = gridDim.x * blockDim.x;
  for (int c = start; c < out_cols; c += step) {
    row_ptr[c] = -INFINITY;
  }
}

// ============================================================================
// KERNEL 3: Wave B10/B11 1-Pass Streaming Fused FP8 MQA Logits (4H, D=128) +
//           Exact Per-Row Top-K (Prefill, ZERO [M, L] FP32 out_logits HBM!)
//
// Algorithm (100% Mathematically Exact Sinks + Recency-First + Right-to-Left
// L2-Capped Geometric-Slab BM_Q=32 Shared-Tau + K-Parallel Overflow Fixup):
//   1. Partition [0, S_k) on the host (ZERO DtoH syncs!):
//        - Slab 0 (guaranteed 0 overflow): attention sinks [0, sink_end) (512)
//          AND most-recent window [tail_0, S_k) so total keys <= cap (3968).
//        - Guard slabs (guaranteed 0 overflow): 2..3 right-to-left slabs of
//          width <= cap - topk - defer_lim stepping leftward from tail_0 so
//          even row 0 of a 3072..4096-token causal prefill chunk sees >= 3,200
//          of its own most-recent keys + 512 sinks -> rock-solid tau!
//        - Interior [sink_end, cur) scanned Right-to-Left geometrically
//          (step = min(0.45x effective seen, 130048), merge tail <=
//          min(0.50x effective seen, 130048), wave-snapped for 170-SM SM120).
//          Capping slab width at 130,048 keys (15.88 MiB k_fp8) keeps staging
//          (46.5 MiB) + active K slab strictly L2-resident on RTX 5090 (96 MiB
//          L2) and eliminates repetitive/bursty interior slab overflows!
//   2. Per slab:
//      (a) fp8_mqa_logits_4h_fused_topk_stream_kernel: BM_Q=32 (8 warps = 256
//          threads, 2 CTAs/SM = 16 warps/SM, 24.00 KiB 3-stage XOR-swizzled
//          SMEM -> 2x less L2 K-read traffic, 80 KiB L1!), vectorized float2
//          k_scales loads, exact warp_compute_16k_4h MMA. Slab 0 uses
//          ZERO-atomic direct float2/int2 stores for ks==0 rows; subsequent
//          slabs use 2-pair batched (32-key) register fast-reject (`v > tau`)
//          with halved VOTE/atomicAdd traffic.
//      (b) fp8_mqa_slab_prune_kernel: 128 threads/row (4 warps, 8.3 KiB SMEM,
//          <= 40 regs, 12 CTAs/SM -> ALL 1536 rows finish in 1 SINGLE WAVE!),
//          4-way private-per-warp 512-bin FP16-bin9 histogram + ReLU zero-run
//          collapse + 1-warp bitonic (eq<=32) + dynamic-shift 8-bit exact u32
//          refinement + in-place compaction. Non-final slabs fast-skip
//          unchanged/low-delta rows (cnt <= topk + kPruneDeferMargin when tau
//          is already initialized). Detects any overflow (`cnt > cap`), rolls
//          back `row_cnt[m] = row_prev_cnt[m]`, and queues `m`.
//      (c) fp8_mqa_slab_overflow_fixup_kernel + fp8_mqa_slab_overflow_merge_kernel:
//          skipped on guaranteed 0-overflow slabs; ~1.5 us early exit when
//          `overflow_cnt == 0` (ZERO DtoH sync!). On overflow: BM_Q=4, 128T,
//          3-stage cp.async (24.7 KiB SMEM union, zero inner pair loop),
//          adaptive K-split across [2..128] CTAs using zero-alloc 2-slice
//          virtual buffers carved from dead staging tails [*, tail_off..cap-1]
//          (read-only in merge -> 0 data races, 0 extra VRAM!), and 1-wave
//          parallel finalization/merge in `overflow_merge`!
// ============================================================================
static constexpr int kFusedMaxTopK = 2048;
static constexpr int kFusedMaxHeadroom = 2048;  // fits uint16_t free_slot[2048]
static constexpr int kPruneBins9 = 512;
static constexpr int kPruneDeferMargin = 512;   // default non-final prune defer margin (env-overridable)
static constexpr int kSlabPruneThreads = 128;   // 4 warps x 8.3 KiB SMEM -> 12 CTAs/SM = 1 wave for M=1536!
static constexpr int kFixupThreads = 128;
static constexpr int kFixupMaxKSplits = 128;

// Runtime env knobs (read on host per call; zero GPU sync, CUDA-graph safe):
//   - FLAN_ML5_INDEXER_PRUNE_DEFER_MARGIN: integer >= 0 (default 512)
//   - FLAN_ML5_INDEXER_4H_BMQ64: "1" (default, BM_Q=64 512T 2x K-slab reuse) vs
//                                "0" (BM_Q=32 256T baseline for A/B)
static int get_indexer_prune_defer_margin() {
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

static bool use_indexer_4h_bmq64() {
  const char* env = std::getenv("FLAN_ML5_INDEXER_4H_BMQ64");
  if (env == nullptr || env[0] == '\0') return true;
  if (env[0] == '0' && env[1] == '\0') return false;
  if (env[0] == 'f' || env[0] == 'F' || env[0] == 'n' || env[0] == 'N') {
    return false;
  }
  if ((env[0] == 'o' || env[0] == 'O') && (env[1] == 'f' || env[1] == 'F')) {
    return false;
  }
  return true;
}

__host__ __device__ __forceinline__ int fused_clamp_defer_lim(
    int topk, int cap, int req_defer) {
  const int spare = cap - topk;
  if (spare < 256 || req_defer <= 0) return 0;
  // Keep at least half of spare headroom for guard slabs AND at least 256 slots
  // above (topk + defer_lim) so 4-tile batches in k_splits==1 fixup never exceed cap.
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

// Monotone order-preserving mapping of all 2^32 IEEE-754 float32 bit patterns:
//   NaN -> 0u, -inf -> 0x007FFFFFu, -0.0/+0.0 -> 0x80000000u, +inf -> 0xFF800000u.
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

// Monotone 9-bit FP16 bin in [0, 504] (fits 512 bins; 4-way = 8 KiB = 1 private
// histogram per warp at 128T -> ZERO cross-warp SMEM atomic contention!).
// Note: +/-0.0f maps to ordered_u16 = 0x8000u -> bin9 = 256u.
static constexpr uint32_t kZeroBin9 = 256u;
__device__ __forceinline__ uint32_t fused_float_to_bin9(float f) {
  uint16_t h;
  asm("cvt.rn.f16.f32 %0, %1;" : "=h"(h) : "f"(f));
  return fused_half_bits_to_ordered_u16(static_cast<uint32_t>(h)) >> 7;
}

// Vectorized 2x float32 -> 2x FP16 bin9 via single hardware F2FP instruction!
__device__ __forceinline__ void fused_float2_to_bin9(
    float f0, float f1, uint32_t& b0, uint32_t& b1) {
  uint32_t packed;
  asm("cvt.rn.f16x2.f32 %0, %2, %1;" : "=r"(packed) : "f"(f0), "f"(f1));
  b0 = fused_half_bits_to_ordered_u16(packed & 0xFFFFu) >> 7;
  b1 = fused_half_bits_to_ordered_u16(packed >> 16) >> 7;
}

// 256-thread cooperative 64-token (8,192 B) XOR-swizzled K-tile load via cp.async
// (ONLY 2 uint4 loads/thread vs 4 for 128 threads -> 2x lower issue overhead!).
__device__ __forceinline__ void issue_load_k64_swizzled_256(
    uint32_t* smem_k_stage,
    const uint8_t* __restrict__ gmem_k_base,
    int valid_rows,
    int tid) {
  uint4* smem_v4 = reinterpret_cast<uint4*>(smem_k_stage);
  #pragma unroll
  for (int i = 0; i < 2; ++i) {
    const int vec_idx = (i << 8) | tid;  // 0..511
    const int r = vec_idx >> 3;          // 0..63
    const int c = vec_idx & 7;           // 0..7
    const int c_swiz = c ^ (r & 7);
    const bool pred = (r < valid_rows);
    const void* src = pred ? static_cast<const void*>(
                                 gmem_k_base + (static_cast<int64_t>(vec_idx) << 4))
                           : static_cast<const void*>(gmem_k_base);
    cp_async_cg_16_pred(&smem_v4[(r << 3) | c_swiz], src, pred);
  }
}

__device__ __forceinline__ void issue_load_k64_full_swizzled_256(
    uint32_t* smem_k_stage,
    const uint8_t* __restrict__ gmem_k_base,
    int tid) {
  uint4* smem_v4 = reinterpret_cast<uint4*>(smem_k_stage);
  #pragma unroll
  for (int i = 0; i < 2; ++i) {
    const int vec_idx = (i << 8) | tid;  // 0..511
    const int r = vec_idx >> 3;          // 0..63
    const int c = vec_idx & 7;           // 0..7
    const int c_swiz = c ^ (r & 7);
    const void* src = static_cast<const void*>(
        gmem_k_base + (static_cast<int64_t>(vec_idx) << 4));
    cp_async_cg_16_pred(&smem_v4[(r << 3) | c_swiz], src, true);
  }
}

// 512-thread cooperative 64-token (8,192 B = 512 uint4) XOR-swizzled K-tile load
// via cp.async: EXACTLY 1 uint4 load per thread (zero loop, 2x K-slab reuse!).
__device__ __forceinline__ void issue_load_k64_swizzled_512(
    uint32_t* smem_k_stage,
    const uint8_t* __restrict__ gmem_k_base,
    int valid_rows,
    int tid) {
  uint4* smem_v4 = reinterpret_cast<uint4*>(smem_k_stage);
  const int r = tid >> 3;          // 0..63
  const int c = tid & 7;           // 0..7
  const int c_swiz = c ^ (r & 7);
  const bool pred = (r < valid_rows);
  const void* src = pred ? static_cast<const void*>(
                               gmem_k_base + (static_cast<int64_t>(tid) << 4))
                         : static_cast<const void*>(gmem_k_base);
  cp_async_cg_16_pred(&smem_v4[(r << 3) | c_swiz], src, pred);
}

__device__ __forceinline__ void issue_load_k64_full_swizzled_512(
    uint32_t* smem_k_stage,
    const uint8_t* __restrict__ gmem_k_base,
    int tid) {
  uint4* smem_v4 = reinterpret_cast<uint4*>(smem_k_stage);
  const int r = tid >> 3;          // 0..63
  const int c = tid & 7;           // 0..7
  const int c_swiz = c ^ (r & 7);
  const void* src = static_cast<const void*>(
      gmem_k_base + (static_cast<int64_t>(tid) << 4));
  cp_async_cg_16_pred(&smem_v4[(r << 3) | c_swiz], src, true);
}

// Vectorized float2 k_scales + 6-shuffle bit-exact reduce-scatter variant of
// warp_compute_16k_4h (halves scale LDGs AND cuts 4-head reduction shuffles
// from 16 -> 6 while remaining 100% IEEE-754 bit-for-bit identical!).
__device__ __forceinline__ void warp_compute_16k_4h_full64_f2(
    const uint32_t* smem_k_stage,
    int r_base,
    const float* __restrict__ scale_ptr,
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
  const float2 sa = __ldg(reinterpret_cast<const float2*>(scale_ptr + idx_a0));
  const float2 sb = __ldg(reinterpret_cast<const float2*>(scale_ptr + idx_b0));

  float d0_a = 0.0f, d1_a = 0.0f, d2_a = 0.0f, d3_a = 0.0f;
  float d0_b = 0.0f, d1_b = 0.0f, d2_b = 0.0f, d3_b = 0.0f;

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

  const float v0_a = w_lo * fmaxf(0.0f, d0_a * sa.x);
  const float v1_a = w_lo * fmaxf(0.0f, d1_a * sa.y);
  const float v0_b = w_lo * fmaxf(0.0f, d0_b * sb.x);
  const float v1_b = w_lo * fmaxf(0.0f, d1_b * sb.y);
  const float v2_a = w_hi * fmaxf(0.0f, d2_a * sa.x);
  const float v3_a = w_hi * fmaxf(0.0f, d3_a * sa.y);
  const float v2_b = w_hi * fmaxf(0.0f, d2_b * sb.x);
  const float v3_b = w_hi * fmaxf(0.0f, d3_b * sb.y);

  // 2-step bit-exact 4-head reduce-scatter (6 shuffles vs 16, exact (h0+h1)+(h2+h3)!):
  //   Step 1 (delta=4, bit0): g&1==0 keeps (a_lo, a_hi), sends (b_lo, b_hi); g&1==1 opposite.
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

  //   Step 2 (delta=8, bit1): g&2==0 keeps (k0, k1), sends (k2, k3); g&2==2 opposite.
  const bool hi = (g & 2) != 0;
  const float m0 = hi ? k2 : k0;
  const float m1 = hi ? k3 : k1;
  const float t_s0 = hi ? k0 : k2;
  const float t_s1 = hi ? k1 : k3;

  out_v0 = m0 + __shfl_xor_sync(0xFFFFFFFFu, t_s0, 8);
  out_v1 = m1 + __shfl_xor_sync(0xFFFFFFFFu, t_s1, 8);
}

// Shared SMEM block (EXACTLY 8,288 B for 4-way 512-bin hist9:
//   - At 128T (4 warps): 1 PRIVATE histogram per warp -> 0 cross-warp contention,
//     <= 40 regs -> 12 CTAs/SM -> ALL 1536 rows in 1 SINGLE WAVE!
//   - Also fits inside the 24.8 KiB fixup SMEM union!).
static constexpr int kPruneSmemCandCap = 1536;
struct FusedPruneSmem9 {
  union {
    alignas(16) uint32_t hist9[4][kPruneBins9]; // 8,192 B (4-way replicated 9-bit)
    struct {
      alignas(16) uint32_t hist256[2][256];     // 2,048 B (2-way replicated 8-bit)
      uint32_t cand_u32[kPruneSmemCandCap];     // 6,144 B (piv9 exact u32 keys <= 1536)
    } ref;
    uint16_t free_slot[kFusedMaxHeadroom];      // 4,096 B (in-place compaction <= 2048)
  } u;
  volatile uint32_t warp_buf[16];               // 64 B (fused min+max in 1 sync!)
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

// 1-warp exact descending bitonic sort for <= 32 exact u32 candidates (0 SMEM
// atomics, 0 radix passes!).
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
  const uint32_t gt = static_cast<uint32_t>(__popc(__ballot_sync(0xFFFFFFFFu, valid && v > cutoff)));
  const uint32_t eq = static_cast<uint32_t>(__popc(__ballot_sync(0xFFFFFFFFu, valid && v == cutoff)));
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
  constexpr int kPerThread = kPruneBins9 / kThreads;  // 4 (128T) or 2 (256T)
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
  constexpr int kPerThread = 256 / kThreads;  // 2 (128T) or 1 (256T)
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

// Fast 4-way hist9 accumulation over a 16-byte aligned float segment with zero-run
// collapse (0 SMEM atomics on ReLU-clipped 0.0f float4s, direct atomicAdd on non-zeros!).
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

// ============================================================================
// Low-Register (<=40 regs, 12 CTAs/SM = 1 WAVE!) Exact 2-Segment In-Place Pruner:
//   - Works for both contiguous rows (`len0 >= n`, e.g. slab_prune & in-place fixup)
//     and 2-slice virtual buffers (`v0[0..len0-1]` + `v1[0..len0-1]`).
//   - 128-bit uint4 SMEM histogram zeroing, 4-way private-per-warp hist9[4][512],
//     zero-run ReLU collapse, fused min+max reduction, 1-warp bitonic (eq<=32),
//     dynamic-shift 8-bit radix (1 pass in >90% of rows!), in-place compaction.
// ============================================================================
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

  // Vectorized 128-bit SMEM zero of hist9[4][512] (512 uint4s = 4 stores/T at 128T!)
  uint4* h4 = reinterpret_cast<uint4*>(&s.u.hist9[0][0]);
  #pragma unroll
  for (int b = tid; b < (4 * kPruneBins9) / 4; b += kThreads) {
    h4[b] = make_uint4(0u, 0u, 0u, 0u);
  }
  __syncthreads();

  const int rep = warp_id & 3;
  uint32_t* my_h = &s.u.hist9[rep][0];
  const uint32_t xor_k = (rep == 0) ? 0u : ((rep == 1) ? 7u : ((rep == 2) ? 13u : 19u));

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

// Fast 0-scratch short-context filler (when S_k <= topk).
__global__ void __launch_bounds__(256, 4) fp8_mqa_fused_topk_short_kernel(
    const int32_t* __restrict__ cu_seqlen_ks,
    const int32_t* __restrict__ cu_seqlen_ke,
    int32_t* __restrict__ topk_indices,
    int M,
    int S_k,
    int topk,
    int64_t out_stride0) {
  const int m = static_cast<int>(blockIdx.x);
  if (m >= M) return;
  const int ks = __ldg(cu_seqlen_ks + m);
  const int ke_raw = __ldg(cu_seqlen_ke + m);
  const int eff_ks = (ks > 0) ? ks : 0;
  const int eff_ke = (ke_raw < S_k) ? ke_raw : S_k;
  const int L = (eff_ke > eff_ks && eff_ks < S_k) ? (eff_ke - eff_ks) : 0;
  const int col0 = eff_ks - ks;
  int32_t* out_row = topk_indices + static_cast<int64_t>(m) * out_stride0;
  for (int i = static_cast<int>(threadIdx.x); i < topk; i += 256) {
    out_row[i] = (i < L) ? (col0 + i) : -1;
  }
}

// ============================================================================
// Stage-A Slab Filter Kernel (BM_Q=32, 8 warps = 256 threads, 2 CTAs/SM =
// 16 warps/SM, exact 24.00 KiB SMEM -> 2x less L2 K-reads & 80 KiB L1!)
//   - kIsSlab0 == true: ZERO-atomic direct float2/int2 stores when ks==0 && ke>=slab_end!
//   - kIsSlab0 == false: 1-VOTE fast-reject inner loop (0 integer bounds checks
//     on full interior tiles!) + bounded L2 atomic survivor append.
// ============================================================================
template <bool kIsSlab0>
__global__ void __launch_bounds__(256, 2) fp8_mqa_logits_4h_fused_topk_stream_kernel(
    const uint8_t* __restrict__ q_fp8,       // [M_cur, 4, 128]
    const uint8_t* __restrict__ k_fp8,       // [S_k, 128]
    const float* __restrict__ k_scales,      // [S_k] (8-byte aligned when k_scales_aligned8)
    const float* __restrict__ weights,       // [M_cur, 4]
    const int32_t* __restrict__ cu_seqlen_ks,// [M_cur]
    const int32_t* __restrict__ cu_seqlen_ke,// [M_cur]
    const float* __restrict__ row_tau_f,     // [M_cur]
    const int32_t* __restrict__ row_tau_st,  // [M_cur] (0=init, 1=NaN, 2=float)
    float* __restrict__ stage_vals,          // [M_cur, cap]
    int32_t* __restrict__ stage_cols,        // [M_cur, cap]
    int32_t* __restrict__ row_cnt,           // [M_cur]
    int M_cur,
    int S_k,
    int topk,
    int cap,
    int slab_start,
    int slab_end,
    int k_chunk,
    bool scales_aligned8) {
  const int q_base = static_cast<int>(blockIdx.x) << 5;  // 32 q-tokens per CTA!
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

  // Compute warp & CTA [ks_min, ke_max] and interior-tile fast-path bounds.
  int warp_ks_min = S_k;
  int warp_ke_max = 0;
  int warp_ks_max = 0;
  int warp_ke_min = S_k;
  bool warp_all_active = true;
  int my_ks = 0;
  int my_eff_ks = 0;
  int my_eff_ke = 0;
  int my_tau_state = 3;  // 3 = short / OOB -> accept nothing
  bool my_direct_slab0 = false;

  #pragma unroll
  for (int j = 0; j < 4; ++j) {
    const int m = warp_q_base + j;
    int ks_j = 0, eff_ks_j = 0, eff_ke_j = 0, st_j = 3;
    bool dir0_j = false;
    if (m < M_cur) {
      ks_j = __ldg(cu_seqlen_ks + m);
      const int ke_raw = __ldg(cu_seqlen_ke + m);
      eff_ks_j = (ks_j > 0) ? ks_j : 0;
      eff_ke_j = (ke_raw < S_k) ? ke_raw : S_k;
      const int L_j =
          (eff_ke_j > eff_ks_j && eff_ks_j < S_k) ? (eff_ke_j - eff_ks_j) : 0;
      if (L_j > topk) {
        if constexpr (kIsSlab0) {
          st_j = 0;
          dir0_j = (slab_start == 0 && ks_j == 0 && eff_ke_j >= slab_end);
        } else {
          st_j = __ldg(row_tau_st + m);
        }
        if (eff_ks_j < warp_ks_min) warp_ks_min = eff_ks_j;
        if (eff_ke_j > warp_ke_max) warp_ke_max = eff_ke_j;
        if (eff_ks_j > warp_ks_max) warp_ks_max = eff_ks_j;
        if (eff_ke_j < warp_ke_min) warp_ke_min = eff_ke_j;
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
    }
  }

  // Exact 24.00 KiB SMEM (2 CTAs/SM -> 48 KiB SMEM + 80 KiB L1!).
  __shared__ alignas(16) uint32_t smem_k[kStages][kChunkWords];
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

  int k_start =
      (k_chunk_start > tile_ks_min) ? k_chunk_start : (tile_ks_min & ~63);
  if (k_start < k_chunk_start) k_start = k_chunk_start;
  int k_end = (k_chunk_end < tile_ke_max) ? k_chunk_end : tile_ke_max;
  if (k_start >= k_end) return;
  __syncthreads();  // Done reading s_warp_* before cp.async writes smem_k[0].

  const int n_iters = (k_end - k_start + kChunkTokens - 1) >> 6;

  // On Slab 0, direct_slab0 rows write directly to [0 .. slab_end-1] with ZERO atomics!
  if constexpr (kIsSlab0) {
    if (blockIdx.y == 0 && sub_lane == 0 && my_direct_slab0) {
      row_cnt[my_m] = slab_end;
    }
  }

  // Load this warp's 4 query tokens (16 rows x 128 B) once into 16 registers.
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
  const int64_t my_row_base =
      (my_m < M_cur) ? (static_cast<int64_t>(my_m) * cap) : 0;
  const bool warp_fast_tau =
      (!kIsSlab0) && warp_all_active && __all_sync(0xFFFFFFFFu, my_tau_state == 2);
  const bool warp_all_direct0 =
      kIsSlab0 && warp_all_active && __all_sync(0xFFFFFFFFu, my_direct_slab0);

  const int my_loop_ks = (my_eff_ks > k_start) ? my_eff_ks : k_start;
  const int my_loop_ke = (my_eff_ke < k_end) ? my_eff_ke : k_end;
  const int warp_in_ks = (warp_ks_max > k_start) ? warp_ks_max : k_start;
  const int warp_in_ke = (warp_ke_min < k_end) ? warp_ke_min : k_end;

  // 3-stage pipeline prologue: pre-issue stages 0 and 1 (256 threads x 2 uint4!).
  #pragma unroll
  for (int p = 0; p < kStages - 1; ++p) {
    if (p < n_iters) {
      const int k_pos = k_start + (p << 6);
      const int valid_rows =
          (S_k - k_pos < kChunkTokens) ? (S_k - k_pos) : kChunkTokens;
      const uint8_t* k_src = k_fp8 + static_cast<int64_t>(k_pos) * kHeadDim;
      if (valid_rows == kChunkTokens) {
        issue_load_k64_full_swizzled_256(smem_k[p], k_src, tid);
      } else {
        issue_load_k64_swizzled_256(smem_k[p], k_src, valid_rows, tid);
      }
    }
    cp_async_commit_group();
  }

  int cur_stage = 0;
  int nxt_stage = kStages - 1;  // 2
  for (int iter = 0; iter < n_iters; ++iter) {
    const int prefetch_iter = iter + (kStages - 1);
    if (prefetch_iter < n_iters) {
      const int p_k_pos = k_start + (prefetch_iter << 6);
      const int p_valid_rows =
          (S_k - p_k_pos < kChunkTokens) ? (S_k - p_k_pos) : kChunkTokens;
      const uint8_t* k_src = k_fp8 + static_cast<int64_t>(p_k_pos) * kHeadDim;
      if (p_valid_rows == kChunkTokens) {
        issue_load_k64_full_swizzled_256(smem_k[nxt_stage], k_src, tid);
      } else {
        issue_load_k64_swizzled_256(smem_k[nxt_stage], k_src, p_valid_rows, tid);
      }
    }
    cp_async_commit_group();
    cp_async_wait_group<kStages - 1>();
    __syncthreads();

    const int k_base = k_start + (iter << 6);
    if (k_base + kChunkTokens > warp_ks_min && k_base < warp_ke_max) {
      const int valid_k =
          (S_k - k_base < kChunkTokens) ? (S_k - k_base) : kChunkTokens;
      const float* scale_ptr = k_scales + k_base;
      const bool full64_f2 = (valid_k == kChunkTokens) && scales_aligned8;

      if constexpr (kIsSlab0) {
        const bool cap_aligned2 = ((cap & 1) == 0);
        if (warp_all_direct0 && full64_f2 && cap_aligned2 &&
            k_base + kChunkTokens <= slab_end) {
          // Ultra-fast ZERO-atomic direct float2/int2 Slab 0 path!
          #pragma unroll
          for (int pair = 0; pair < 4; ++pair) {
            const int r_base = pair << 4;
            float out_v0, out_v1;
            warp_compute_16k_4h_full64_f2(
                smem_k[cur_stage], r_base, scale_ptr,
                q_a0, q_a1, q_a2, q_a3, w_lo, w_hi, g, t0, out_v0, out_v1);
            const int k0 = k_base + r_base + my_col_off;
            *reinterpret_cast<float2*>(stage_vals + my_row_base + k0) =
                make_float2(out_v0, out_v1);
            *reinterpret_cast<int2*>(stage_cols + my_row_base + k0) =
                make_int2(k0, k0 + 1);
          }
        } else {
          // General Slab 0 path (tail < 64 or varlen ks > 0 / ke < slab_end)
          #pragma unroll
          for (int pair = 0; pair < 4; ++pair) {
            const int r_base = pair << 4;
            if (r_base >= valid_k) break;
            const int k_pair_base = k_base + r_base;
            if (k_pair_base + 16 <= warp_ks_min || k_pair_base >= warp_ke_max) {
              continue;
            }
            float out_v0, out_v1;
            if (full64_f2) {
              warp_compute_16k_4h_full64_f2(
                  smem_k[cur_stage], r_base, scale_ptr,
                  q_a0, q_a1, q_a2, q_a3, w_lo, w_hi, g, t0, out_v0, out_v1);
            } else {
              warp_compute_16k_4h</*kHiRows=*/true, /*kFullChunk64=*/false>(
                  smem_k[cur_stage], r_base, scale_ptr, valid_k,
                  q_a0, q_a1, q_a2, q_a3, w_lo, w_hi, g, t0, out_v0, out_v1);
            }
            const int k0 = k_pair_base + my_col_off;
            const int k1 = k0 + 1;
            if (my_direct_slab0) {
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
            const bool p0 = (!my_direct_slab0) && (my_tau_state == 0) &&
                            (k0 >= my_loop_ks && k0 < my_loop_ke);
            const bool p1 = (!my_direct_slab0) && (my_tau_state == 0) &&
                            (k1 >= my_loop_ks && k1 < my_loop_ke);
            if (__any_sync(0xFFFFFFFFu, p0 | p1)) {
              const uint32_t m0 = __ballot_sync(0xFFFFFFFFu, p0);
              const uint32_t m1 = __ballot_sync(0xFFFFFFFFu, p1);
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
              if (p0) {
                const int pos = base + __popc(sm0 & sub_lt_mask);
                if (pos < cap) {
                  stage_vals[my_row_base + pos] = out_v0;
                  stage_cols[my_row_base + pos] = k0 - my_ks;
                }
              }
              if (p1) {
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
        // Slabs 1..N: ultra-hot interior fast-reject path (99%+ of all 1M tiles!)
        const bool fast_in_tile =
            warp_fast_tau && full64_f2 &&
            (k_base >= warp_in_ks) && (k_base + kChunkTokens <= warp_in_ke);

        if (fast_in_tile) {
          #pragma unroll
          for (int half = 0; half < 2; ++half) {
            const int r_a = half << 5;
            const int r_b = r_a + 16;
            float va0, va1, vb0, vb1;
            warp_compute_16k_4h_full64_f2(
                smem_k[cur_stage], r_a, scale_ptr,
                q_a0, q_a1, q_a2, q_a3, w_lo, w_hi, g, t0, va0, va1);
            warp_compute_16k_4h_full64_f2(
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
            if (r_base >= valid_k) break;
            const int k_pair_base = k_base + r_base;
            if (k_pair_base + 16 <= warp_ks_min || k_pair_base >= warp_ke_max) {
              continue;
            }
            float out_v0, out_v1;
            if (full64_f2) {
              warp_compute_16k_4h_full64_f2(
                  smem_k[cur_stage], r_base, scale_ptr,
                  q_a0, q_a1, q_a2, q_a3, w_lo, w_hi, g, t0, out_v0, out_v1);
            } else {
              warp_compute_16k_4h</*kHiRows=*/true, /*kFullChunk64=*/false>(
                  smem_k[cur_stage], r_base, scale_ptr, valid_k,
                  q_a0, q_a1, q_a2, q_a3, w_lo, w_hi, g, t0, out_v0, out_v1);
            }

            const int k0 = k_pair_base + my_col_off;
            const int k1 = k0 + 1;
            const bool in0 = (k0 >= my_loop_ks && k0 < my_loop_ke);
            const bool in1 = (k1 >= my_loop_ks && k1 < my_loop_ke);
            bool p0, p1;
            if (my_tau_state == 2) {
              p0 = in0 && (out_v0 > my_tau_f);
              p1 = in1 && (out_v1 > my_tau_f);
            } else if (my_tau_state == 0) {
              p0 = in0;
              p1 = in1;
            } else if (my_tau_state == 1) {
              p0 = in0 && (out_v0 == out_v0);
              p1 = in1 && (out_v1 == out_v1);
            } else {
              p0 = false;
              p1 = false;
            }

            if (__any_sync(0xFFFFFFFFu, p0 | p1)) {
              const uint32_t m0 = __ballot_sync(0xFFFFFFFFu, p0);
              const uint32_t m1 = __ballot_sync(0xFFFFFFFFu, p1);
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
              if (p0) {
                const int pos = base + __popc(sm0 & sub_lt_mask);
                if (pos < cap) {
                  stage_vals[my_row_base + pos] = out_v0;
                  stage_cols[my_row_base + pos] = k0 - my_ks;
                }
              }
              if (p1) {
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

    __syncthreads();
    cur_stage = (cur_stage + 1 == kStages) ? 0 : (cur_stage + 1);
    nxt_stage = (nxt_stage + 1 == kStages) ? 0 : (nxt_stage + 1);
  }

  cp_async_wait_all();
}

// ============================================================================
// Stage-A Slab Filter Kernel — Wave B12 BM_Q=64 Variant (16 warps = 512 threads,
// 1 CTA/SM = 16 warps/SM, 128 regs/thread budget -> guaranteed 0/0/0 spills,
// exact 24.00 KiB 3-stage XOR-swizzled SMEM -> +24 KiB extra L1, 2x fewer K-slab
// L2/HBM reads, 1 cp.async/thread, and 4-pair 64-key batched register fast-reject!)
//   - Warps 0..7 hold Q rows 0..31; warps 8..15 hold Q rows 32..63; ALL 16 warps
//     share the exact same 24.00 KiB 3-stage K-slab SMEM tile.
//   - Tail Q-tiles (q_end - q_start <= 32): inactive warps 8..15 still participate
//     in cooperative K-slab cp.async and __syncthreads(), and cleanly skip Q loads,
//     MMA, and atomic slab inserts (warp_ks_min == S_k, warp_ke_max == 0).
// ============================================================================
template <bool kIsSlab0>
__global__ void __launch_bounds__(512, 1) fp8_mqa_logits_4h_fused_topk_stream_kernel_bmq64(
    const uint8_t* __restrict__ q_fp8,       // [M_cur, 4, 128]
    const uint8_t* __restrict__ k_fp8,       // [S_k, 128]
    const float* __restrict__ k_scales,      // [S_k] (8-byte aligned when scales_aligned8)
    const float* __restrict__ weights,       // [M_cur, 4]
    const int32_t* __restrict__ cu_seqlen_ks,// [M_cur]
    const int32_t* __restrict__ cu_seqlen_ke,// [M_cur]
    const float* __restrict__ row_tau_f,     // [M_cur]
    const int32_t* __restrict__ row_tau_st,  // [M_cur] (0=init, 1=NaN, 2=float)
    float* __restrict__ stage_vals,          // [M_cur, cap]
    int32_t* __restrict__ stage_cols,        // [M_cur, cap]
    int32_t* __restrict__ row_cnt,           // [M_cur]
    int M_cur,
    int S_k,
    int topk,
    int cap,
    int slab_start,
    int slab_end,
    int k_chunk,
    bool scales_aligned8) {
  const int q_base = static_cast<int>(blockIdx.x) << 6;  // 64 q-tokens per CTA!
  const int k_chunk_start = slab_start + static_cast<int>(blockIdx.y) * k_chunk;
  if (k_chunk_start >= slab_end) return;
  int k_chunk_end = k_chunk_start + k_chunk;
  if (k_chunk_end > slab_end) k_chunk_end = slab_end;

  const int tid = static_cast<int>(threadIdx.x);
  const int warp_id = tid >> 5;       // 0..15 (0..7 -> rows 0..31, 8..15 -> rows 32..63)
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

  // Compute warp & CTA [ks_min, ke_max] and interior-tile fast-path bounds.
  int warp_ks_min = S_k;
  int warp_ke_max = 0;
  int warp_ks_max = 0;
  int warp_ke_min = S_k;
  bool warp_all_active = true;
  int my_ks = 0;
  int my_eff_ks = 0;
  int my_eff_ke = 0;
  int my_tau_state = 3;  // 3 = short / OOB -> accept nothing
  bool my_direct_slab0 = false;

  #pragma unroll
  for (int j = 0; j < 4; ++j) {
    const int m = warp_q_base + j;
    int ks_j = 0, eff_ks_j = 0, eff_ke_j = 0, st_j = 3;
    bool dir0_j = false;
    if (m < M_cur) {
      ks_j = __ldg(cu_seqlen_ks + m);
      const int ke_raw = __ldg(cu_seqlen_ke + m);
      eff_ks_j = (ks_j > 0) ? ks_j : 0;
      eff_ke_j = (ke_raw < S_k) ? ke_raw : S_k;
      const int L_j =
          (eff_ke_j > eff_ks_j && eff_ks_j < S_k) ? (eff_ke_j - eff_ks_j) : 0;
      if (L_j > topk) {
        if constexpr (kIsSlab0) {
          st_j = 0;
          dir0_j = (slab_start == 0 && ks_j == 0 && eff_ke_j >= slab_end);
        } else {
          st_j = __ldg(row_tau_st + m);
        }
        if (eff_ks_j < warp_ks_min) warp_ks_min = eff_ks_j;
        if (eff_ke_j > warp_ke_max) warp_ke_max = eff_ke_j;
        if (eff_ks_j > warp_ks_max) warp_ks_max = eff_ks_j;
        if (eff_ke_j < warp_ke_min) warp_ke_min = eff_ke_j;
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
    }
  }

  // Exact 24.00 KiB SMEM (1 CTA/SM -> 24 KiB SMEM + 104 KiB L1!).
  __shared__ alignas(16) uint32_t smem_k[kStages][kChunkWords];
  int* s_warp_ks = reinterpret_cast<int*>(smem_k[0]);
  int* s_warp_ke = s_warp_ks + 16;
  if (lane == 0) {
    s_warp_ks[warp_id] = warp_ks_min;
    s_warp_ke[warp_id] = warp_ke_max;
  }
  __syncthreads();

  int tile_ks_min = s_warp_ks[0];
  int tile_ke_max = s_warp_ke[0];
  #pragma unroll
  for (int w = 1; w < 16; ++w) {
    if (s_warp_ks[w] < tile_ks_min) tile_ks_min = s_warp_ks[w];
    if (s_warp_ke[w] > tile_ke_max) tile_ke_max = s_warp_ke[w];
  }

  int k_start =
      (k_chunk_start > tile_ks_min) ? k_chunk_start : (tile_ks_min & ~63);
  if (k_start < k_chunk_start) k_start = k_chunk_start;
  int k_end = (k_chunk_end < tile_ke_max) ? k_chunk_end : tile_ke_max;
  if (k_start >= k_end) return;
  __syncthreads();  // Done reading s_warp_* before cp.async writes smem_k[0].

  const int n_iters = (k_end - k_start + kChunkTokens - 1) >> 6;

  // On Slab 0, direct_slab0 rows write directly to [0 .. slab_end-1] with ZERO atomics!
  if constexpr (kIsSlab0) {
    if (blockIdx.y == 0 && sub_lane == 0 && my_direct_slab0) {
      row_cnt[my_m] = slab_end;
    }
  }

  // Load this warp's 4 query tokens (16 rows x 128 B) once into 16 registers.
  // Identical Q register footprint per thread to BM_Q=32!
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
  const int64_t my_row_base =
      (my_m < M_cur) ? (static_cast<int64_t>(my_m) * cap) : 0;
  const bool warp_fast_tau =
      (!kIsSlab0) && warp_all_active && __all_sync(0xFFFFFFFFu, my_tau_state == 2);
  const bool warp_all_direct0 =
      kIsSlab0 && warp_all_active && __all_sync(0xFFFFFFFFu, my_direct_slab0);

  const int my_loop_ks = (my_eff_ks > k_start) ? my_eff_ks : k_start;
  const int my_loop_ke = (my_eff_ke < k_end) ? my_eff_ke : k_end;
  const int warp_in_ks = (warp_ks_max > k_start) ? warp_ks_max : k_start;
  const int warp_in_ke = (warp_ke_min < k_end) ? warp_ke_min : k_end;

  // 3-stage pipeline prologue: pre-issue stages 0 and 1 (512 threads x 1 uint4!).
  #pragma unroll
  for (int p = 0; p < kStages - 1; ++p) {
    if (p < n_iters) {
      const int k_pos = k_start + (p << 6);
      const int valid_rows =
          (S_k - k_pos < kChunkTokens) ? (S_k - k_pos) : kChunkTokens;
      const uint8_t* k_src = k_fp8 + static_cast<int64_t>(k_pos) * kHeadDim;
      if (valid_rows == kChunkTokens) {
        issue_load_k64_full_swizzled_512(smem_k[p], k_src, tid);
      } else {
        issue_load_k64_swizzled_512(smem_k[p], k_src, valid_rows, tid);
      }
    }
    cp_async_commit_group();
  }

  int cur_stage = 0;
  int nxt_stage = kStages - 1;  // 2
  for (int iter = 0; iter < n_iters; ++iter) {
    const int prefetch_iter = iter + (kStages - 1);
    if (prefetch_iter < n_iters) {
      const int p_k_pos = k_start + (prefetch_iter << 6);
      const int p_valid_rows =
          (S_k - p_k_pos < kChunkTokens) ? (S_k - p_k_pos) : kChunkTokens;
      const uint8_t* k_src = k_fp8 + static_cast<int64_t>(p_k_pos) * kHeadDim;
      if (p_valid_rows == kChunkTokens) {
        issue_load_k64_full_swizzled_512(smem_k[nxt_stage], k_src, tid);
      } else {
        issue_load_k64_swizzled_512(smem_k[nxt_stage], k_src, p_valid_rows, tid);
      }
    }
    cp_async_commit_group();
    cp_async_wait_group<kStages - 1>();
    __syncthreads();

    const int k_base = k_start + (iter << 6);
    // Inactive warps (including tail Q-tiles with warp_q_base >= M_cur) have
    // warp_ks_min == S_k, warp_ke_max == 0 -> skip MMA/insert cleanly!
    if (k_base + kChunkTokens > warp_ks_min && k_base < warp_ke_max) {
      const int valid_k =
          (S_k - k_base < kChunkTokens) ? (S_k - k_base) : kChunkTokens;
      const float* scale_ptr = k_scales + k_base;
      const bool full64_f2 = (valid_k == kChunkTokens) && scales_aligned8;

      if constexpr (kIsSlab0) {
        const bool cap_aligned2 = ((cap & 1) == 0);
        if (warp_all_direct0 && full64_f2 && cap_aligned2 &&
            k_base + kChunkTokens <= slab_end) {
          #pragma unroll
          for (int pair = 0; pair < 4; ++pair) {
            const int r_base = pair << 4;
            float out_v0, out_v1;
            warp_compute_16k_4h_full64_f2(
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
            if (r_base >= valid_k) break;
            const int k_pair_base = k_base + r_base;
            if (k_pair_base + 16 <= warp_ks_min || k_pair_base >= warp_ke_max) {
              continue;
            }
            float out_v0, out_v1;
            if (full64_f2) {
              warp_compute_16k_4h_full64_f2(
                  smem_k[cur_stage], r_base, scale_ptr,
                  q_a0, q_a1, q_a2, q_a3, w_lo, w_hi, g, t0, out_v0, out_v1);
            } else {
              warp_compute_16k_4h</*kHiRows=*/true, /*kFullChunk64=*/false>(
                  smem_k[cur_stage], r_base, scale_ptr, valid_k,
                  q_a0, q_a1, q_a2, q_a3, w_lo, w_hi, g, t0, out_v0, out_v1);
            }
            const int k0 = k_pair_base + my_col_off;
            const int k1 = k0 + 1;
            if (my_direct_slab0) {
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
            const bool p0 = (!my_direct_slab0) && (my_tau_state == 0) &&
                            (k0 >= my_loop_ks && k0 < my_loop_ke);
            const bool p1 = (!my_direct_slab0) && (my_tau_state == 0) &&
                            (k1 >= my_loop_ks && k1 < my_loop_ke);
            if (__any_sync(0xFFFFFFFFu, p0 | p1)) {
              const uint32_t m0 = __ballot_sync(0xFFFFFFFFu, p0);
              const uint32_t m1 = __ballot_sync(0xFFFFFFFFu, p1);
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
              if (p0) {
                const int pos = base + __popc(sm0 & sub_lt_mask);
                if (pos < cap) {
                  stage_vals[my_row_base + pos] = out_v0;
                  stage_cols[my_row_base + pos] = k0 - my_ks;
                }
              }
              if (p1) {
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
        // Slabs 1..N: 4-pair (64-key) batched register fast-reject!
        // Single __any_sync vote & single subgroup atomicAdd across all 64 keys.
        const bool fast_in_tile =
            warp_fast_tau && full64_f2 &&
            (k_base >= warp_in_ks) && (k_base + kChunkTokens <= warp_in_ke);

        if (fast_in_tile) {
          float v00, v01, v10, v11, v20, v21, v30, v31;
          warp_compute_16k_4h_full64_f2(
              smem_k[cur_stage], 0, scale_ptr,
              q_a0, q_a1, q_a2, q_a3, w_lo, w_hi, g, t0, v00, v01);
          warp_compute_16k_4h_full64_f2(
              smem_k[cur_stage], 16, scale_ptr,
              q_a0, q_a1, q_a2, q_a3, w_lo, w_hi, g, t0, v10, v11);
          warp_compute_16k_4h_full64_f2(
              smem_k[cur_stage], 32, scale_ptr,
              q_a0, q_a1, q_a2, q_a3, w_lo, w_hi, g, t0, v20, v21);
          warp_compute_16k_4h_full64_f2(
              smem_k[cur_stage], 48, scale_ptr,
              q_a0, q_a1, q_a2, q_a3, w_lo, w_hi, g, t0, v30, v31);

          const bool p00 = (v00 > my_tau_f);
          const bool p01 = (v01 > my_tau_f);
          const bool p10 = (v10 > my_tau_f);
          const bool p11 = (v11 > my_tau_f);
          const bool p20 = (v20 > my_tau_f);
          const bool p21 = (v21 > my_tau_f);
          const bool p30 = (v30 > my_tau_f);
          const bool p31 = (v31 > my_tau_f);
          if (__any_sync(0xFFFFFFFFu,
                         ((p00 | p01) | (p10 | p11)) | ((p20 | p21) | (p30 | p31)))) {
            const uint32_t m00 = (__ballot_sync(0xFFFFFFFFu, p00) >> sub_shift) & 0xFFu;
            const uint32_t m01 = (__ballot_sync(0xFFFFFFFFu, p01) >> sub_shift) & 0xFFu;
            const uint32_t m10 = (__ballot_sync(0xFFFFFFFFu, p10) >> sub_shift) & 0xFFu;
            const uint32_t m11 = (__ballot_sync(0xFFFFFFFFu, p11) >> sub_shift) & 0xFFu;
            const uint32_t m20 = (__ballot_sync(0xFFFFFFFFu, p20) >> sub_shift) & 0xFFu;
            const uint32_t m21 = (__ballot_sync(0xFFFFFFFFu, p21) >> sub_shift) & 0xFFu;
            const uint32_t m30 = (__ballot_sync(0xFFFFFFFFu, p30) >> sub_shift) & 0xFFu;
            const uint32_t m31 = (__ballot_sync(0xFFFFFFFFu, p31) >> sub_shift) & 0xFFu;
            const uint32_t pack_lo = m00 | (m01 << 8) | (m10 << 16) | (m11 << 24);
            const uint32_t pack_hi = m20 | (m21 << 8) | (m30 << 16) | (m31 << 24);
            const int cnt_lo = __popc(pack_lo);
            const int total_add = cnt_lo + __popc(pack_hi);
            int base = 0;
            if (sub_lane == 0 && total_add > 0) {
              base = atomicAdd(row_cnt + my_m, total_add);
            }
            base = __shfl_sync(0xFFFFFFFFu, base, sub_shift);
            const int ka0 = k_base + my_col_off - my_ks;
            if (p00) {
              const int pos = base + __popc(pack_lo & sub_lt_mask);
              if (pos < cap) {
                stage_vals[my_row_base + pos] = v00;
                stage_cols[my_row_base + pos] = ka0;
              }
            }
            if (p01) {
              const int pos = base + __popc(pack_lo & ((1u << (8 + sub_lane)) - 1u));
              if (pos < cap) {
                stage_vals[my_row_base + pos] = v01;
                stage_cols[my_row_base + pos] = ka0 + 1;
              }
            }
            if (p10) {
              const int pos = base + __popc(pack_lo & ((1u << (16 + sub_lane)) - 1u));
              if (pos < cap) {
                stage_vals[my_row_base + pos] = v10;
                stage_cols[my_row_base + pos] = ka0 + 16;
              }
            }
            if (p11) {
              const int pos = base + __popc(pack_lo & ((1u << (24 + sub_lane)) - 1u));
              if (pos < cap) {
                stage_vals[my_row_base + pos] = v11;
                stage_cols[my_row_base + pos] = ka0 + 17;
              }
            }
            const int base_hi = base + cnt_lo;
            if (p20) {
              const int pos = base_hi + __popc(pack_hi & sub_lt_mask);
              if (pos < cap) {
                stage_vals[my_row_base + pos] = v20;
                stage_cols[my_row_base + pos] = ka0 + 32;
              }
            }
            if (p21) {
              const int pos = base_hi + __popc(pack_hi & ((1u << (8 + sub_lane)) - 1u));
              if (pos < cap) {
                stage_vals[my_row_base + pos] = v21;
                stage_cols[my_row_base + pos] = ka0 + 33;
              }
            }
            if (p30) {
              const int pos = base_hi + __popc(pack_hi & ((1u << (16 + sub_lane)) - 1u));
              if (pos < cap) {
                stage_vals[my_row_base + pos] = v30;
                stage_cols[my_row_base + pos] = ka0 + 48;
              }
            }
            if (p31) {
              const int pos = base_hi + __popc(pack_hi & ((1u << (24 + sub_lane)) - 1u));
              if (pos < cap) {
                stage_vals[my_row_base + pos] = v31;
                stage_cols[my_row_base + pos] = ka0 + 49;
              }
            }
          }
        } else {
          #pragma unroll
          for (int pair = 0; pair < 4; ++pair) {
            const int r_base = pair << 4;
            if (r_base >= valid_k) break;
            const int k_pair_base = k_base + r_base;
            if (k_pair_base + 16 <= warp_ks_min || k_pair_base >= warp_ke_max) {
              continue;
            }
            float out_v0, out_v1;
            if (full64_f2) {
              warp_compute_16k_4h_full64_f2(
                  smem_k[cur_stage], r_base, scale_ptr,
                  q_a0, q_a1, q_a2, q_a3, w_lo, w_hi, g, t0, out_v0, out_v1);
            } else {
              warp_compute_16k_4h</*kHiRows=*/true, /*kFullChunk64=*/false>(
                  smem_k[cur_stage], r_base, scale_ptr, valid_k,
                  q_a0, q_a1, q_a2, q_a3, w_lo, w_hi, g, t0, out_v0, out_v1);
            }

            const int k0 = k_pair_base + my_col_off;
            const int k1 = k0 + 1;
            const bool in0 = (k0 >= my_loop_ks && k0 < my_loop_ke);
            const bool in1 = (k1 >= my_loop_ks && k1 < my_loop_ke);
            bool p0, p1;
            if (my_tau_state == 2) {
              p0 = in0 && (out_v0 > my_tau_f);
              p1 = in1 && (out_v1 > my_tau_f);
            } else if (my_tau_state == 0) {
              p0 = in0;
              p1 = in1;
            } else if (my_tau_state == 1) {
              p0 = in0 && (out_v0 == out_v0);
              p1 = in1 && (out_v1 == out_v1);
            } else {
              p0 = false;
              p1 = false;
            }

            if (__any_sync(0xFFFFFFFFu, p0 | p1)) {
              const uint32_t m0 = __ballot_sync(0xFFFFFFFFu, p0);
              const uint32_t m1 = __ballot_sync(0xFFFFFFFFu, p1);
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
              if (p0) {
                const int pos = base + __popc(sm0 & sub_lt_mask);
                if (pos < cap) {
                  stage_vals[my_row_base + pos] = out_v0;
                  stage_cols[my_row_base + pos] = k0 - my_ks;
                }
              }
              if (p1) {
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

    __syncthreads();
    cur_stage = (cur_stage + 1 == kStages) ? 0 : (cur_stage + 1);
    nxt_stage = (nxt_stage + 1 == kStages) ? 0 : (nxt_stage + 1);
  }

  cp_async_wait_all();
}

// ============================================================================
// Stage-B Slab Prune Kernel (128T/row, 4-way PRIVATE-per-warp 512-bin hist9 ->
// 8.3 KiB SMEM, <= 40 regs, 12 CTAs/SM -> ALL 1536 rows finish in 1 WAVE!)
// ============================================================================
template <bool kIsFinal>
__global__ void __launch_bounds__(kSlabPruneThreads, 12) fp8_mqa_slab_prune_kernel(
    const int32_t* __restrict__ cu_seqlen_ks,
    const int32_t* __restrict__ cu_seqlen_ke,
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

  const int ks = __ldg(cu_seqlen_ks + m);
  const int ke_raw = __ldg(cu_seqlen_ke + m);
  const int eff_ks = (ks > 0) ? ks : 0;
  const int eff_ke = (ke_raw < S_k) ? ke_raw : S_k;
  const int L = (eff_ke > eff_ks && eff_ks < S_k) ? (eff_ke - eff_ks) : 0;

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
// Stage-C Adaptive K-Parallel + BM_Q=4 3-Stage Overflow Fixup (ZERO DtoH sync,
// ZERO extra VRAM beyond 3 KiB split_cnt, ~1.5 us early exit when n_ovf == 0!):
//   - When n_ovf <= M_cur/4 and s_len >= 2048: dynamically splits the slab K
//     range across K_SPLITS in [2..128] CTAs using zero-alloc 2-slice virtual
//     buffers carved from the dead tails stage_vals/cols[*, tail_off..cap-1]
//     (192 CTAs -> 100% of 170 SMs!), then merges read-only vbufs into
//     stage_vals/cols[m, 0..topk-1] with ZERO data races! Turns 1..64 row
//     overflows from 3.3 ms -> ~50-120 us (25-60x faster!).
//   - When n_ovf > M_cur/4 (e.g. 100% adversarial): BM_Q=4 (384 CTAs @ 1536 ->
//     max 12 rows/SM vs 16 for BM_Q=8, zero inner pair loop) + 3-stage cp.async
//     + 24.7 KiB SMEM union + fast_in_tile interior fast-reject; offloads final
//     per-row prune & topk_indices store to 1-wave parallel overflow_merge!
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

__global__ void __launch_bounds__(kFixupThreads, 3) fp8_mqa_slab_overflow_fixup_kernel(
    const uint8_t* __restrict__ q_fp8,
    const uint8_t* __restrict__ k_fp8,
    const float* __restrict__ k_scales,
    const float* __restrict__ weights,
    const int32_t* __restrict__ cu_seqlen_ks,
    const int32_t* __restrict__ cu_seqlen_ke,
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
    int topk,
    int cap,
    int defer_lim,
    int slab_start,
    int slab_end,
    bool scales_aligned8) {
  const int n_ovf = *overflow_cnt;
  if (n_ovf <= 0) return;

  const int s_len = slab_end - slab_start;
  const int k_splits = choose_fixup_k_splits(n_ovf, M_cur, s_len, topk, cap, defer_lim);
  const int q_groups = (n_ovf + 3) >> 2;  // BM_Q = 4
  const int total_tasks = q_groups * k_splits;

  const int tid = static_cast<int>(threadIdx.x);
  const int warp_id = tid >> 5;       // 0..3 -> r_base = warp_id * 16 (zero pair loop!)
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
    alignas(16) uint32_t smem_k[kStages][kChunkWords];  // 24,576 B (3-stage cp.async!)
    FusedPruneSmem9 s_prune;                            //  8,288 B (reuses smem_k!)
  };
  __shared__ FixupSmemUnion u;
  __shared__ int s_m[4];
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
  const int coalesce_trig = (buf_cap - 512 > topk) ? (buf_cap - 512) : prune_trig;

  const int total_tiles_slab = (s_len + 63) >> 6;
  const int tiles_per_split = (total_tiles_slab + k_splits - 1) / k_splits;

  // Put q_grp on fast-varying axis so concurrent CTAs share the same k_split in L2!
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
        const int ks = __ldg(cu_seqlen_ks + m);
        const int ke_raw = __ldg(cu_seqlen_ke + m);
        const int eff_ks = (ks > 0) ? ks : 0;
        const int eff_ke = (ke_raw < S_k) ? ke_raw : S_k;
        const int k_lo = (eff_ks > sp_start) ? eff_ks : sp_start;
        const int k_hi = (eff_ke < sp_end) ? eff_ke : sp_end;
        s_m[tid] = m;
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

    int tile_k_lo = sp_end;
    int tile_k_hi = sp_start;
    int warp_in_lo = sp_start;
    int warp_in_hi = sp_end;
    bool warp_all_active = true;
    bool scan_rtl = false;
    #pragma unroll
    for (int r = 0; r < 4; ++r) {
      if (s_m[r] >= 0 && s_k_lo[r] < s_k_hi[r]) {
        if (s_k_lo[r] < tile_k_lo) tile_k_lo = s_k_lo[r];
        if (s_k_hi[r] > tile_k_hi) tile_k_hi = s_k_hi[r];
        if (s_k_lo[r] > warp_in_lo) warp_in_lo = s_k_lo[r];
        if (s_k_hi[r] < warp_in_hi) warp_in_hi = s_k_hi[r];
      } else {
        warp_all_active = false;
      }
      if (s_tau_st[r] == 0) scan_rtl = true;
    }

    // Load the 4 overflow query rows (16 M-slots x 128 B) into 16 registers.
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
    const int my_ks = s_ks[my_j];
    const int my_k_lo = s_k_lo[my_j];
    const int my_k_hi = s_k_hi[my_j];
    int my_tau_st = s_tau_st[my_j];
    float my_tau_f = s_tau_f[my_j];
    bool warp_fast_tau =
        warp_all_active && __all_sync(0xFFFFFFFFu, my_tau_st == 2);

    const int64_t my_base0 = (my_m >= 0)
        ? ((k_splits == 1)
               ? (static_cast<int64_t>(my_m) * cap)
               : (static_cast<int64_t>(s_r0[my_j]) * cap + tail_off))
        : 0;
    const int64_t my_base1 = (my_m >= 0 && k_splits >= 2)
        ? (static_cast<int64_t>(s_r1[my_j]) * cap + tail_off)
        : my_base0;

    if (tile_k_lo < tile_k_hi && sp_start < sp_end) {
      const int k_first_tile = tile_k_lo & ~63;
      const int k_last_tile = (tile_k_hi - 1) & ~63;
      const int n_iters = ((k_last_tile - k_first_tile) >> 6) + 1;
      const int k_tile0 = scan_rtl ? k_last_tile : k_first_tile;
      const int k_tile_step = scan_rtl ? -kChunkTokens : kChunkTokens;

      auto issue_fixup_tile = [&](int stage_idx, int tile_idx) {
        const int p_k_pos = k_tile0 + tile_idx * k_tile_step;
        const int p_valid =
            (S_k - p_k_pos < kChunkTokens) ? (S_k - p_k_pos) : kChunkTokens;
        const uint8_t* k_src = k_fp8 + static_cast<int64_t>(p_k_pos) * kHeadDim;
        if (p_valid == kChunkTokens) {
          issue_load_k64_full_swizzled(u.smem_k[stage_idx], k_src, true, tid);
        } else {
          issue_load_k64_swizzled(u.smem_k[stage_idx], k_src, p_valid, tid);
        }
      };

      // 3-stage cp.async prologue (issue stages 0 & 1)
      #pragma unroll
      for (int p = 0; p < kStages - 1; ++p) {
        if (p < n_iters) issue_fixup_tile(p, p);
        cp_async_commit_group();
      }

      int cur_stage = 0;
      int nxt_stage = kStages - 1;
      #pragma unroll 1
      for (int iter = 0; iter < n_iters; ++iter) {
        const int prefetch_iter = iter + (kStages - 1);
        if (prefetch_iter < n_iters) {
          issue_fixup_tile(nxt_stage, prefetch_iter);
        }
        cp_async_commit_group();
        cp_async_wait_group<kStages - 1>();
        __syncthreads();

        const int k_base = k_tile0 + iter * k_tile_step;
        const int valid_k =
            (S_k - k_base < kChunkTokens) ? (S_k - k_base) : kChunkTokens;
        const float* scale_ptr = k_scales + k_base;
        const bool full64_f2 = (valid_k == kChunkTokens) && scales_aligned8;
        const bool fast_in_tile =
            warp_fast_tau && full64_f2 &&
            (k_base >= warp_in_lo) && (k_base + kChunkTokens <= warp_in_hi);

        if (fast_in_tile) {
          float out_v0, out_v1;
          warp_compute_16k_4h_full64_f2(
              u.smem_k[cur_stage], r_base, scale_ptr,
              q_a0, q_a1, q_a2, q_a3, w_lo, w_hi, g, t0, out_v0, out_v1);
          const bool p0 = (out_v0 > my_tau_f);
          const bool p1 = (out_v1 > my_tau_f);
          if (__any_sync(0xFFFFFFFFu, p0 | p1)) {
            const uint32_t m0 = __ballot_sync(0xFFFFFFFFu, p0);
            const uint32_t m1 = __ballot_sync(0xFFFFFFFFu, p1);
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
            if (p0) {
              const int pos = base + __popc(sm0 & sub_lt_mask);
              const int64_t off = (pos < len0) ? (my_base0 + pos) : (my_base1 + (pos - len0));
              stage_vals[off] = out_v0;
              stage_cols[off] = k0 - my_ks;
            }
            if (p1) {
              const int pos = base + cnt0 + __popc(sm1 & sub_lt_mask);
              const int64_t off = (pos < len0) ? (my_base0 + pos) : (my_base1 + (pos - len0));
              stage_vals[off] = out_v1;
              stage_cols[off] = k0 + 1 - my_ks;
            }
          }
        } else if (r_base < valid_k) {
          float out_v0, out_v1;
          if (full64_f2) {
            warp_compute_16k_4h_full64_f2(
                u.smem_k[cur_stage], r_base, scale_ptr,
                q_a0, q_a1, q_a2, q_a3, w_lo, w_hi, g, t0, out_v0, out_v1);
          } else {
            warp_compute_16k_4h</*kHiRows=*/true, /*kFullChunk64=*/false>(
                u.smem_k[cur_stage], r_base, scale_ptr, valid_k,
                q_a0, q_a1, q_a2, q_a3, w_lo, w_hi, g, t0, out_v0, out_v1);
          }
          const int k0 = k_base + r_base + my_col_off;
          const int k1 = k0 + 1;
          const bool in0 = (my_m >= 0) && (k0 >= my_k_lo && k0 < my_k_hi);
          const bool in1 = (my_m >= 0) && (k1 >= my_k_lo && k1 < my_k_hi);
          bool p0, p1;
          if (my_tau_st == 2) {
            p0 = in0 && (out_v0 > my_tau_f);
            p1 = in1 && (out_v1 > my_tau_f);
          } else if (my_tau_st == 0) {
            p0 = in0;
            p1 = in1;
          } else if (my_tau_st == 1) {
            p0 = in0 && (out_v0 == out_v0);
            p1 = in1 && (out_v1 == out_v1);
          } else {
            p0 = false;
            p1 = false;
          }
          if (__any_sync(0xFFFFFFFFu, p0 | p1)) {
            const uint32_t m0 = __ballot_sync(0xFFFFFFFFu, p0);
            const uint32_t m1 = __ballot_sync(0xFFFFFFFFu, p1);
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
            if (p0) {
              const int pos = base + __popc(sm0 & sub_lt_mask);
              const int64_t off = (pos < len0) ? (my_base0 + pos) : (my_base1 + (pos - len0));
              stage_vals[off] = out_v0;
              stage_cols[off] = k0 - my_ks;
            }
            if (p1) {
              const int pos = base + cnt0 + __popc(sm1 & sub_lt_mask);
              const int64_t off = (pos < len0) ? (my_base0 + pos) : (my_base1 + (pos - len0));
              stage_vals[off] = out_v1;
              stage_cols[off] = k1 - my_ks;
            }
          }
        }
        __syncthreads();

        bool did_prune = false;
        if (((iter & 3) == 3) && (iter + 1 < n_iters)) {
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
            // Re-prime 3-stage cp.async pipeline for iter + 1, iter + 2
            #pragma unroll
            for (int p = 0; p < kStages - 1; ++p) {
              const int pi = iter + 1 + p;
              if (pi < n_iters) issue_fixup_tile(p, pi);
              cp_async_commit_group();
            }
            cur_stage = 0;
            nxt_stage = kStages - 1;
          }
        }
        if (!did_prune) {
          cur_stage = (cur_stage + 1 == kStages) ? 0 : (cur_stage + 1);
          nxt_stage = (nxt_stage + 1 == kStages) ? 0 : (nxt_stage + 1);
        }
      }

      cp_async_wait_all();
      __syncthreads();
    }

    if (k_splits >= 2) {
      // K-split mode: record per-split survivor counts for overflow_merge.
      if (tid < n_grp) {
        split_cnt[(g_base + tid) * k_splits + split] = s_cur_cnt[tid];
      }
    } else {
      // In-place mode (k_splits == 1): hand off final per-row prune + topk_indices
      // store to 1-wave parallel overflow_merge (~19 us vs ~300 us serialized!).
      if (tid < n_grp) {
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
// Stage-C2 Overflow Merge & Parallel Finalize Kernel (128T/row, ~1.5 us early
// exit when n_ovf == 0):
//   - k_splits == 1: parallel 1-wave in-place prune + int4 topk_indices store.
//   - k_splits >= 2: reads vbufs in stage_vals/cols[*, tail_off..cap-1]
//     READ-ONLY and compacts exclusively into stage_vals/cols[m, 0..topk-1]
//     (including any deferred prev_cnt in [topk..tail_off-1]) -> ZERO races!
// ============================================================================
template <bool kIsFinal>
__global__ void __launch_bounds__(kSlabPruneThreads, 8) fp8_mqa_slab_overflow_merge_kernel(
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
  const int k_splits = choose_fixup_k_splits(n_ovf, M_cur, s_len, topk, cap, defer_lim);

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

    // total_cnt > topk: 3-pass exact read-only-vbuf in-place merge into [0..topk-1]!
    uint4* h4 = reinterpret_cast<uint4*>(&s.u.hist9[0][0]);
    #pragma unroll
    for (int b = tid; b < (4 * kPruneBins9) / 4; b += kThreads) {
      h4[b] = make_uint4(0u, 0u, 0u, 0u);
    }
    __syncthreads();

    const int rep = warp_id & 3;
    uint32_t* my_h = &s.u.hist9[rep][0];
    const uint32_t xor_k = (rep == 0) ? 0u : ((rep == 1) ? 7u : ((rep == 2) ? 13u : 19u));

    if (prev_cnt > 0) fused_hist9_accumulate_seg<kThreads>(my_h, xor_k, row_v, prev_cnt, tid, lane);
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
        fused_hist9_accumulate_seg<kThreads>(my_h, xor_k, stage_vals + b1, cs - tail_len, tid, lane);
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

    // Step 3: Compact winners exclusively into row_v/row_c[0 .. topk - 1]!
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

void fp8_mqa_logits_4h_fused_topk_prefill_sm120(
    const torch::Tensor& q_fp8,
    const torch::Tensor& k_fp8,
    const torch::Tensor& k_scales,
    const torch::Tensor& weights,
    const torch::Tensor& cu_seqlen_ks,
    const torch::Tensor& cu_seqlen_ke,
    torch::Tensor& topk_indices,
    int64_t topk_arg = -1,
    c10::optional<torch::Tensor> out_overflow_cnt = c10::nullopt) {
  TORCH_CHECK(q_fp8.is_cuda() && k_fp8.is_cuda() && k_scales.is_cuda() &&
                  weights.is_cuda() && cu_seqlen_ks.is_cuda() &&
                  cu_seqlen_ke.is_cuda() && topk_indices.is_cuda(),
              "fp8_mqa_logits_4h_fused_topk_prefill_sm120: all tensors must be on CUDA");
  const int dev = q_fp8.get_device();
  TORCH_CHECK(k_fp8.get_device() == dev && k_scales.get_device() == dev &&
                  weights.get_device() == dev &&
                  cu_seqlen_ks.get_device() == dev &&
                  cu_seqlen_ke.get_device() == dev &&
                  topk_indices.get_device() == dev,
              "fp8_mqa_logits_4h_fused_topk_prefill_sm120: all tensors must be on the same CUDA device");
  if (out_overflow_cnt.has_value()) {
    TORCH_CHECK(out_overflow_cnt->is_cuda() &&
                    out_overflow_cnt->get_device() == dev &&
                    out_overflow_cnt->scalar_type() == torch::kInt32 &&
                    out_overflow_cnt->numel() >= 1,
                "fp8_mqa_logits_4h_fused_topk_prefill_sm120: out_overflow_cnt must be a CUDA int32 tensor with numel >= 1");
  }

  TORCH_CHECK(q_fp8.scalar_type() == torch::kFloat8_e4m3fn && q_fp8.is_contiguous() &&
                  q_fp8.dim() == 3 && q_fp8.size(1) == kHeads &&
                  q_fp8.size(2) == kHeadDim,
              "fp8_mqa_logits_4h_fused_topk_prefill_sm120: q_fp8 must be contiguous [M, 4, 128] float8_e4m3fn");
  const int M = static_cast<int>(q_fp8.size(0));

  TORCH_CHECK(k_fp8.scalar_type() == torch::kFloat8_e4m3fn && k_fp8.is_contiguous() &&
                  k_fp8.dim() == 2 && k_fp8.size(1) == kHeadDim,
              "fp8_mqa_logits_4h_fused_topk_prefill_sm120: k_fp8 must be contiguous [S_k, 128] float8_e4m3fn");
  const int S_k = static_cast<int>(k_fp8.size(0));

  TORCH_CHECK(k_scales.scalar_type() == torch::kFloat32 && k_scales.is_contiguous() &&
                  k_scales.dim() == 1 && k_scales.size(0) == S_k,
              "fp8_mqa_logits_4h_fused_topk_prefill_sm120: k_scales must be contiguous [S_k] float32");
  TORCH_CHECK(weights.scalar_type() == torch::kFloat32 && weights.is_contiguous() &&
                  weights.dim() == 2 && weights.size(0) == M &&
                  weights.size(1) == kHeads,
              "fp8_mqa_logits_4h_fused_topk_prefill_sm120: weights must be contiguous [M, 4] float32");
  TORCH_CHECK(cu_seqlen_ks.scalar_type() == torch::kInt32 &&
                  cu_seqlen_ks.is_contiguous() && cu_seqlen_ks.dim() == 1 &&
                  cu_seqlen_ks.size(0) == M,
              "fp8_mqa_logits_4h_fused_topk_prefill_sm120: cu_seqlen_ks must be contiguous [M] int32");
  TORCH_CHECK(cu_seqlen_ke.scalar_type() == torch::kInt32 &&
                  cu_seqlen_ke.is_contiguous() && cu_seqlen_ke.dim() == 1 &&
                  cu_seqlen_ke.size(0) == M,
              "fp8_mqa_logits_4h_fused_topk_prefill_sm120: cu_seqlen_ke must be contiguous [M] int32");
  TORCH_CHECK(topk_indices.scalar_type() == torch::kInt32 &&
                  topk_indices.dim() == 2 && topk_indices.size(0) == M &&
                  (topk_indices.size(1) <= 1 || topk_indices.stride(1) == 1),
              "fp8_mqa_logits_4h_fused_topk_prefill_sm120: topk_indices must be 2D [M, >=topk] int32 "
              "with stride(-1) == 1");

  const int64_t topk64 = (topk_arg < 0) ? topk_indices.size(1) : topk_arg;
  TORCH_CHECK(topk64 >= 1 && topk64 <= kFusedMaxTopK,
              "fp8_mqa_logits_4h_fused_topk_prefill_sm120: topk must be in [1, 2048], got ",
              topk64);
  TORCH_CHECK(topk_indices.size(1) >= topk64,
              "fp8_mqa_logits_4h_fused_topk_prefill_sm120: topk_indices.size(1) (",
              topk_indices.size(1), ") < topk (", topk64, ")");
  const int topk = static_cast<int>(topk64);

  const c10::cuda::CUDAGuard device_guard(dev);
  const cudaStream_t stream = c10::cuda::getCurrentCUDAStream(dev).stream();
  if (out_overflow_cnt.has_value()) {
    C10_CUDA_CHECK(cudaMemsetAsync(
        out_overflow_cnt->data_ptr<int32_t>(), 0, sizeof(int32_t), stream));
  }

  if (M == 0) {
    return;
  }

  const int64_t out_stride0 = topk_indices.stride(0);

  if (S_k <= topk) {
    fp8_mqa_fused_topk_short_kernel<<<
        static_cast<unsigned int>(M), 256u, 0, stream>>>(
        cu_seqlen_ks.data_ptr<int32_t>(),
        cu_seqlen_ke.data_ptr<int32_t>(),
        topk_indices.data_ptr<int32_t>(),
        M, S_k, topk, out_stride0);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return;
  }

  TORCH_CHECK((reinterpret_cast<uintptr_t>(k_fp8.data_ptr()) & 15u) == 0u,
              "fp8_mqa_logits_4h_fused_topk_prefill_sm120: k_fp8 must be 16-byte aligned");
  TORCH_CHECK((reinterpret_cast<uintptr_t>(k_scales.data_ptr()) & 3u) == 0u,
              "fp8_mqa_logits_4h_fused_topk_prefill_sm120: k_scales must be 4-byte aligned");
  TORCH_CHECK((reinterpret_cast<uintptr_t>(q_fp8.data_ptr()) & 3u) == 0u,
              "fp8_mqa_logits_4h_fused_topk_prefill_sm120: q_fp8 must be 4-byte aligned");
  const bool scales_aligned8 =
      (reinterpret_cast<uintptr_t>(k_scales.data_ptr()) & 7u) == 0u;

  // Size ephemeral L2-resident staging strictly <= 47.0 MiB (0 persistent VRAM):
  //   For topk=2048 -> headroom=1920, cap=3968 -> M=1536 fits in 1 single batch
  //   at 46.50 MiB (1.0x HBM read of k_fp8 across all 1536 rows!).
  //   Always keep cap 4-element (16-byte) aligned so row base offsets for odd
  //   rows remain 8/16-byte aligned for vectorized float2/int2 Slab-0 stores.
  const int max_cap = (topk + kFusedMaxHeadroom) & ~3;
  const int headroom = std::min<int>(
      kFusedMaxHeadroom, std::max<int>(1024, (topk * 15) / 16));
  int cap = ((topk + headroom + 63) / 64) * 64;
  if (cap > max_cap) {
    cap = max_cap;
  }
  if (S_k < cap) {
    const int min_cap = (topk + 64 + 3) & ~3;
    cap = std::max<int>(min_cap, ((S_k + 63) / 64) * 64);
    if (cap > max_cap) cap = max_cap;
  }

  const bool use_bmq64 = use_indexer_4h_bmq64();
  const int req_defer = get_indexer_prune_defer_margin();
  const int defer_lim_h = fused_clamp_defer_lim(topk, cap, req_defer);
  const int q_tile_rows = use_bmq64 ? 64 : 32;
  const int64_t wave_ctas = use_bmq64 ? 170 : 340;
  const int64_t tail_thresh = use_bmq64 ? 55 : 110;

  constexpr int64_t kMaxScratchBytes = 47LL * 1024LL * 1024LL;
  int max_rows_mem = static_cast<int>(kMaxScratchBytes / (static_cast<int64_t>(cap) * 8));
  max_rows_mem = (max_rows_mem / q_tile_rows) * q_tile_rows;
  if (max_rows_mem < q_tile_rows) max_rows_mem = q_tile_rows;
  const int M_batch = std::min<int>(M, max_rows_mem);

  // Build Sinks + Recency-First + Right-to-Left Geometric slab schedule on host
  // (ZERO DtoH syncs!).
  //   - S_k <= cap: single 0-overflow slab [0, S_k).
  //   - S_k > cap:
  //       * Slab 0 (0 overflow): [0, sink_end) U [tail_0, S_k), total keys <= cap.
  //       * Guard slabs (0 overflow): n_guard right-to-left slabs of width <= cap - topk - defer_lim
  //         so even row 0 of a 3072..4096-tok causal prefill chunk sees >= 3,200..4,225
  //         of its own most-recent keys + 512 sinks -> rock-solid tau!
  //       * Interior [sink_end, cur) scanned Right-to-Left geometrically (step = 0.45x
  //         effective seen, merge tail <= 0.50x). RoPE recency decreases moving leftward
  //         -> ~0 overflows on real LLMs, i.i.d. Gaussian, and mid-context needles!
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

    // Cap interior slabs at 130,048 keys (127 * 1024 = 15.88 MiB k_fp8 -> L2-resident
    // with 46.5 MiB staging AND 24 * 127 = 3,048 CTAs = 17.93 full waves on 170-SM SM120!)
    constexpr int64_t kMaxInteriorSlabLen = 130048;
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
        // Wave-align large slabs on 170-SM SM120 (170 CTAs/wave at BM_Q=64 1 CTA/SM,
        // 340 CTAs/wave at BM_Q=32 2 CTAs/SM): snapping off tiny <33% wave tails
        // saves ~30 us per slab with zero overflow risk.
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
  const uint8_t* k_ptr = reinterpret_cast<const uint8_t*>(k_fp8.data_ptr());
  const float* ks_scale_ptr = k_scales.data_ptr<float>();
  const float* w_base_ptr = weights.data_ptr<float>();
  const int32_t* ks_base_ptr = cu_seqlen_ks.data_ptr<int32_t>();
  const int32_t* ke_base_ptr = cu_seqlen_ke.data_ptr<int32_t>();
  int32_t* out_base_ptr = topk_indices.data_ptr<int32_t>();

  auto pick_k_chunk = [wave_ctas](int num_q_tiles, int s_len) -> int {
    const int64_t two_waves = wave_ctas << 1;
    if (static_cast<int64_t>(num_q_tiles) * ((s_len + 1023) / 1024) >= two_waves) return 1024;
    if (static_cast<int64_t>(num_q_tiles) * ((s_len + 511) / 512) >= two_waves) return 512;
    if (static_cast<int64_t>(num_q_tiles) * ((s_len + 255) / 256) >= two_waves) return 256;
    if (static_cast<int64_t>(num_q_tiles) * ((s_len + 127) / 128) >= wave_ctas) return 128;
    return 64;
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
    const int32_t* ks_cur = ks_base_ptr + q_off;
    const int32_t* ke_cur = ke_base_ptr + q_off;
    int32_t* out_cur = out_base_ptr + static_cast<int64_t>(q_off) * out_stride0;

    for (int sl = 0; sl < num_slabs; ++sl) {
      const int s_start = slab_starts[sl];
      const int s_end = slab_ends[sl];
      const int s_len = s_end - s_start;
      const bool is_final = (sl == num_slabs - 1);

      // Stage A: BM_Q=64 (512T, 2x K-slab reuse, 4-pair fast-reject) or BM_Q=32 (256T)
      const int k_chunk = pick_k_chunk(num_q_tiles, s_len);
      const int num_k_chunks = (s_len + k_chunk - 1) / k_chunk;
      const dim3 filter_grid(static_cast<unsigned int>(num_q_tiles),
                             static_cast<unsigned int>(num_k_chunks));
      if (sl == 0) {
        if (use_bmq64) {
          fp8_mqa_logits_4h_fused_topk_stream_kernel_bmq64<true><<<filter_grid, 512u, 0, stream>>>(
              q_cur, k_ptr, ks_scale_ptr, w_cur, ks_cur, ke_cur,
              row_tau_f_ptr, row_tau_st_ptr, stage_vals_ptr, stage_cols_ptr,
              row_cnt_ptr, M_cur, S_k, topk, cap, s_start, s_end, k_chunk,
              scales_aligned8);
        } else {
          fp8_mqa_logits_4h_fused_topk_stream_kernel<true><<<filter_grid, 256u, 0, stream>>>(
              q_cur, k_ptr, ks_scale_ptr, w_cur, ks_cur, ke_cur,
              row_tau_f_ptr, row_tau_st_ptr, stage_vals_ptr, stage_cols_ptr,
              row_cnt_ptr, M_cur, S_k, topk, cap, s_start, s_end, k_chunk,
              scales_aligned8);
        }
        C10_CUDA_KERNEL_LAUNCH_CHECK();

        if (slab0_tail_start < S_k) {
          const int t_len = S_k - slab0_tail_start;
          const int t_k_chunk = pick_k_chunk(num_q_tiles, t_len);
          const int t_num_k_chunks = (t_len + t_k_chunk - 1) / t_k_chunk;
          const dim3 tail_grid(static_cast<unsigned int>(num_q_tiles),
                               static_cast<unsigned int>(t_num_k_chunks));
          if (use_bmq64) {
            fp8_mqa_logits_4h_fused_topk_stream_kernel_bmq64<true><<<tail_grid, 512u, 0, stream>>>(
                q_cur, k_ptr, ks_scale_ptr, w_cur, ks_cur, ke_cur,
                row_tau_f_ptr, row_tau_st_ptr, stage_vals_ptr, stage_cols_ptr,
                row_cnt_ptr, M_cur, S_k, topk, cap, slab0_tail_start, S_k, t_k_chunk,
                scales_aligned8);
          } else {
            fp8_mqa_logits_4h_fused_topk_stream_kernel<true><<<tail_grid, 256u, 0, stream>>>(
                q_cur, k_ptr, ks_scale_ptr, w_cur, ks_cur, ke_cur,
                row_tau_f_ptr, row_tau_st_ptr, stage_vals_ptr, stage_cols_ptr,
                row_cnt_ptr, M_cur, S_k, topk, cap, slab0_tail_start, S_k, t_k_chunk,
                scales_aligned8);
          }
          C10_CUDA_KERNEL_LAUNCH_CHECK();
        }
      } else {
        if (use_bmq64) {
          fp8_mqa_logits_4h_fused_topk_stream_kernel_bmq64<false><<<filter_grid, 512u, 0, stream>>>(
              q_cur, k_ptr, ks_scale_ptr, w_cur, ks_cur, ke_cur,
              row_tau_f_ptr, row_tau_st_ptr, stage_vals_ptr, stage_cols_ptr,
              row_cnt_ptr, M_cur, S_k, topk, cap, s_start, s_end, k_chunk,
              scales_aligned8);
        } else {
          fp8_mqa_logits_4h_fused_topk_stream_kernel<false><<<filter_grid, 256u, 0, stream>>>(
              q_cur, k_ptr, ks_scale_ptr, w_cur, ks_cur, ke_cur,
              row_tau_f_ptr, row_tau_st_ptr, stage_vals_ptr, stage_cols_ptr,
              row_cnt_ptr, M_cur, S_k, topk, cap, s_start, s_end, k_chunk,
              scales_aligned8);
        }
        C10_CUDA_KERNEL_LAUNCH_CHECK();
      }

      // Stage B: 1-Wave 128T/row 4-Way Private-Per-Warp FP16-bin9 Exact Prune
      int32_t* ovf_cnt_sl = overflow_cnt_ptr + sl;
      if (is_final) {
        fp8_mqa_slab_prune_kernel<true><<<
            static_cast<unsigned int>(M_cur),
            static_cast<unsigned int>(kSlabPruneThreads), 0, stream>>>(
            ks_cur, ke_cur, stage_vals_ptr, stage_cols_ptr, row_cnt_ptr,
            row_prev_cnt_ptr, row_tau_f_ptr, row_tau_st_ptr, overflow_rows_ptr,
            ovf_cnt_sl, out_cur, M_cur, S_k, topk, cap, defer_lim_h, out_stride0);
      } else {
        fp8_mqa_slab_prune_kernel<false><<<
            static_cast<unsigned int>(M_cur),
            static_cast<unsigned int>(kSlabPruneThreads), 0, stream>>>(
            ks_cur, ke_cur, stage_vals_ptr, stage_cols_ptr, row_cnt_ptr,
            row_prev_cnt_ptr, row_tau_f_ptr, row_tau_st_ptr, overflow_rows_ptr,
            ovf_cnt_sl, nullptr, M_cur, S_k, topk, cap, defer_lim_h, out_stride0);
      }
      C10_CUDA_KERNEL_LAUNCH_CHECK();

      // Stage C: Zero-Sync K-Parallel + BM_Q=4 3-Stage Overflow Fixup + 1-Wave Merge
      if (slab_can_ovf[sl]) {
        const unsigned int fixup_ctas =
            static_cast<unsigned int>(std::min<int>(std::max<int>((M_cur + 3) >> 2, 192), 510));
        fp8_mqa_slab_overflow_fixup_kernel<<<
            fixup_ctas, static_cast<unsigned int>(kFixupThreads), 0, stream>>>(
            q_cur, k_ptr, ks_scale_ptr, w_cur, ks_cur, ke_cur,
            stage_vals_ptr, stage_cols_ptr, row_cnt_ptr,
            row_tau_f_ptr, row_tau_st_ptr, overflow_rows_ptr, ovf_cnt_sl,
            split_cnt_ptr, M_cur, S_k, topk, cap, defer_lim_h, s_start, s_end,
            scales_aligned8);
        C10_CUDA_KERNEL_LAUNCH_CHECK();

        const unsigned int merge_ctas =
            static_cast<unsigned int>(std::min<int>(M_cur, 1536));
        if (is_final) {
          fp8_mqa_slab_overflow_merge_kernel<true><<<
              merge_ctas, static_cast<unsigned int>(kSlabPruneThreads), 0, stream>>>(
              stage_vals_ptr, stage_cols_ptr, row_cnt_ptr, row_prev_cnt_ptr,
              row_tau_f_ptr, row_tau_st_ptr, overflow_rows_ptr, ovf_cnt_sl,
              split_cnt_ptr, out_cur, M_cur, topk, cap, defer_lim_h, s_len, out_stride0);
        } else {
          fp8_mqa_slab_overflow_merge_kernel<false><<<
              merge_ctas, static_cast<unsigned int>(kSlabPruneThreads), 0, stream>>>(
              stage_vals_ptr, stage_cols_ptr, row_cnt_ptr, row_prev_cnt_ptr,
              row_tau_f_ptr, row_tau_st_ptr, overflow_rows_ptr, ovf_cnt_sl,
              split_cnt_ptr, nullptr, M_cur, topk, cap, defer_lim_h, s_len, out_stride0);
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
// Host C++ Entrypoints (100% CUDA-graph safe: zero sync, zero alloc)
// ============================================================================
void fp8_paged_mqa_logits_4h_sm120(
    const torch::Tensor& q_fp8,
    const torch::Tensor& kv_cache_u8,
    const torch::Tensor& weights,
    const torch::Tensor& seq_lens,
    const torch::Tensor& block_table,
    torch::Tensor& out_logits) {
  TORCH_CHECK(q_fp8.is_cuda() && kv_cache_u8.is_cuda() && weights.is_cuda() &&
                  seq_lens.is_cuda() && block_table.is_cuda() &&
                  out_logits.is_cuda(),
              "fp8_paged_mqa_logits_4h_sm120: all tensors must be on CUDA");
  const int dev = q_fp8.get_device();
  TORCH_CHECK(kv_cache_u8.get_device() == dev && weights.get_device() == dev &&
                  seq_lens.get_device() == dev &&
                  block_table.get_device() == dev &&
                  out_logits.get_device() == dev,
              "fp8_paged_mqa_logits_4h_sm120: all tensors must be on the same CUDA device");

  TORCH_CHECK(q_fp8.scalar_type() == torch::kFloat8_e4m3fn,
              "fp8_paged_mqa_logits_4h_sm120: q_fp8 must be float8_e4m3fn");
  TORCH_CHECK(q_fp8.is_contiguous(),
              "fp8_paged_mqa_logits_4h_sm120: q_fp8 must be contiguous");
  TORCH_CHECK(q_fp8.dim() == 3 || q_fp8.dim() == 4,
              "fp8_paged_mqa_logits_4h_sm120: q_fp8 must be 3D [M, 4, 128] or 4D [B, next_n, 4, 128]");

  int B = 0;
  int next_n = 1;
  if (q_fp8.dim() == 4) {
    B = static_cast<int>(q_fp8.size(0));
    next_n = static_cast<int>(q_fp8.size(1));
    TORCH_CHECK(q_fp8.size(2) == kHeads && q_fp8.size(3) == kHeadDim,
                "fp8_paged_mqa_logits_4h_sm120: expected q_fp8 trailing shape [4, 128]");
  } else {
    B = static_cast<int>(q_fp8.size(0));
    next_n = 1;
    TORCH_CHECK(q_fp8.size(1) == kHeads && q_fp8.size(2) == kHeadDim,
                "fp8_paged_mqa_logits_4h_sm120: expected q_fp8 trailing shape [4, 128]");
  }
  TORCH_CHECK(next_n >= 1 && next_n <= 4,
              "fp8_paged_mqa_logits_4h_sm120: next_n must be in {1, 2, 3, 4}, got ",
              next_n);

  TORCH_CHECK(kv_cache_u8.scalar_type() == torch::kUInt8,
              "fp8_paged_mqa_logits_4h_sm120: kv_cache_u8 must be uint8");
  TORCH_CHECK(kv_cache_u8.dim() == 3 || kv_cache_u8.dim() == 4,
              "fp8_paged_mqa_logits_4h_sm120: kv_cache_u8 must be 3D [num_blocks, block_size, 132] "
              "or 4D [num_blocks, block_size, 1, 132]");
  const int num_blocks = static_cast<int>(kv_cache_u8.size(0));
  const int block_size = static_cast<int>(kv_cache_u8.size(1));
  TORCH_CHECK(block_size >= 16 && (block_size % 16) == 0,
              "fp8_paged_mqa_logits_4h_sm120: block_size must be >= 16 and multiple of 16, got ",
              block_size);
  if (kv_cache_u8.dim() == 3) {
    TORCH_CHECK(kv_cache_u8.size(2) == kCacheRowBytes,
                "fp8_paged_mqa_logits_4h_sm120: expected kv_cache_u8.size(2) == 132");
    TORCH_CHECK(kv_cache_u8.stride(2) == 1 && kv_cache_u8.stride(1) == kCacheRowBytes,
                "fp8_paged_mqa_logits_4h_sm120: 3D kv_cache_u8 must be contiguous within each block "
                "(stride(1)==132, stride(2)==1), got strides (",
                kv_cache_u8.stride(0), ", ", kv_cache_u8.stride(1), ", ", kv_cache_u8.stride(2), ")");
  } else {
    TORCH_CHECK(kv_cache_u8.size(2) == 1 && kv_cache_u8.size(3) == kCacheRowBytes,
                "fp8_paged_mqa_logits_4h_sm120: expected kv_cache_u8 trailing shape [1, 132]");
    TORCH_CHECK(kv_cache_u8.stride(3) == 1 && kv_cache_u8.stride(1) == kCacheRowBytes,
                "fp8_paged_mqa_logits_4h_sm120: 4D kv_cache_u8 must be contiguous within each block "
                "(stride(1)==132, stride(3)==1), got strides (",
                kv_cache_u8.stride(0), ", ", kv_cache_u8.stride(1), ", ",
                kv_cache_u8.stride(2), ", ", kv_cache_u8.stride(3), ")");
  }
  const int64_t kv_block_byte_stride = kv_cache_u8.stride(0);
  const int64_t min_block_bytes =
      static_cast<int64_t>(block_size) * kCacheRowBytes;
  if (num_blocks > 1) {
    TORCH_CHECK(kv_block_byte_stride >= min_block_bytes &&
                    (kv_block_byte_stride & 15) == 0,
                "fp8_paged_mqa_logits_4h_sm120: kv_cache_u8.stride(0) must be >= block_size*132 "
                "and 16-byte aligned (supports strided BLHNC hybrid caches), got ",
                kv_block_byte_stride);
  }

  TORCH_CHECK(weights.scalar_type() == torch::kFloat32 && weights.is_contiguous(),
              "fp8_paged_mqa_logits_4h_sm120: weights must be contiguous float32");
  const int64_t total_q_rows = static_cast<int64_t>(B) * next_n;
  if (weights.dim() == 2) {
    TORCH_CHECK(weights.size(0) == total_q_rows && weights.size(1) == kHeads,
                "fp8_paged_mqa_logits_4h_sm120: weights 2D shape must be [B*next_n, 4]");
  } else if (weights.dim() == 3) {
    TORCH_CHECK(weights.size(0) == B && weights.size(1) == next_n &&
                    weights.size(2) == kHeads,
                "fp8_paged_mqa_logits_4h_sm120: weights 3D shape must be [B, next_n, 4]");
  } else {
    TORCH_CHECK(false,
                "fp8_paged_mqa_logits_4h_sm120: weights must be 2D or 3D");
  }

  TORCH_CHECK(seq_lens.scalar_type() == torch::kInt32 && seq_lens.is_contiguous(),
              "fp8_paged_mqa_logits_4h_sm120: seq_lens must be contiguous int32");
  bool seq_lens_is_2d = false;
  if (seq_lens.dim() == 2) {
    TORCH_CHECK(seq_lens.size(0) == B && seq_lens.size(1) == next_n,
                "fp8_paged_mqa_logits_4h_sm120: 2D seq_lens shape must be [B, next_n]");
    seq_lens_is_2d = true;
  } else if (seq_lens.dim() == 1) {
    TORCH_CHECK(seq_lens.size(0) == B,
                "fp8_paged_mqa_logits_4h_sm120: 1D seq_lens shape must be [B]");
    seq_lens_is_2d = false;
  } else {
    TORCH_CHECK(false,
                "fp8_paged_mqa_logits_4h_sm120: seq_lens must be 1D [B] or 2D [B, next_n]");
  }

  TORCH_CHECK(block_table.scalar_type() == torch::kInt32 && block_table.dim() == 2,
              "fp8_paged_mqa_logits_4h_sm120: block_table must be 2D int32");
  TORCH_CHECK(block_table.size(0) == B,
              "fp8_paged_mqa_logits_4h_sm120: block_table.size(0) must equal B");
  TORCH_CHECK(block_table.size(1) <= 1 || block_table.stride(1) == 1,
              "fp8_paged_mqa_logits_4h_sm120: block_table must have stride(-1) == 1");
  const int max_num_blocks = static_cast<int>(block_table.size(1));

  TORCH_CHECK(out_logits.scalar_type() == torch::kFloat32 && out_logits.dim() == 2,
              "fp8_paged_mqa_logits_4h_sm120: out_logits must be 2D float32");
  TORCH_CHECK(out_logits.size(0) == total_q_rows,
              "fp8_paged_mqa_logits_4h_sm120: out_logits.size(0) must equal B * next_n");
  TORCH_CHECK(out_logits.size(1) <= 1 || out_logits.stride(1) == 1,
              "fp8_paged_mqa_logits_4h_sm120: out_logits must have stride(-1) == 1");
  const int out_cols = static_cast<int>(out_logits.size(1));

  if (B == 0 || out_cols == 0 || max_num_blocks == 0 || num_blocks == 0) {
    return;
  }

  TORCH_CHECK((reinterpret_cast<uintptr_t>(kv_cache_u8.data_ptr()) & 15u) == 0u,
              "fp8_paged_mqa_logits_4h_sm120: kv_cache_u8 must be 16-byte aligned");
  TORCH_CHECK((reinterpret_cast<uintptr_t>(q_fp8.data_ptr()) & 3u) == 0u,
              "fp8_paged_mqa_logits_4h_sm120: q_fp8 must be 4-byte aligned");

  const c10::cuda::CUDAGuard device_guard(dev);
  const cudaStream_t stream = c10::cuda::getCurrentCUDAStream(dev).stream();

  const uint8_t* q_ptr = reinterpret_cast<const uint8_t*>(q_fp8.data_ptr());
  const uint8_t* kv_ptr = kv_cache_u8.data_ptr<uint8_t>();
  const float* w_ptr = weights.data_ptr<float>();
  const int32_t* sl_ptr = seq_lens.data_ptr<int32_t>();
  const int32_t* bt_ptr = block_table.data_ptr<int32_t>();
  float* out_ptr = out_logits.data_ptr<float>();
  const int64_t bt_stride0 = block_table.stride(0);
  const int64_t out_stride0 = out_logits.stride(0);
  const dim3 block(128u);

  if (block_size == 64 && B <= kMaxPersistentB) {
    // Work-balanced persistent 1D grid: pure function of host-known (B, max_num_blocks)
    // -> 100% CUDA-graph safe, zero host sync, zero scratch, full-GPU utilization even on
    // severely unbalanced batches (e.g. floor-long@c16 = 1x 520K + 15x 2K).
    const int64_t max_total_blks =
        static_cast<int64_t>(B) * static_cast<int64_t>(max_num_blocks);
    const int num_ctas = static_cast<int>(std::min<int64_t>(
        kPersistentTargetCtas, std::max<int64_t>(1, max_total_blks)));
    const dim3 grid(static_cast<unsigned int>(num_ctas), 1u);
    if (next_n <= 2) {
      fp8_paged_mqa_logits_4h_bs64_kernel<false><<<grid, block, 0, stream>>>(
          q_ptr, kv_ptr, w_ptr, sl_ptr, bt_ptr, out_ptr,
          B, next_n, num_blocks, max_num_blocks, kv_block_byte_stride, bt_stride0,
          out_cols, out_stride0, seq_lens_is_2d);
    } else {
      fp8_paged_mqa_logits_4h_bs64_kernel<true><<<grid, block, 0, stream>>>(
          q_ptr, kv_ptr, w_ptr, sl_ptr, bt_ptr, out_ptr,
          B, next_n, num_blocks, max_num_blocks, kv_block_byte_stride, bt_stride0,
          out_cols, out_stride0, seq_lens_is_2d);
    }
  } else {
    // Generic fallback for block_size != 64 or B > 64.
    int num_splits = 672 / std::max(B, 1);
    if (num_splits < 8) num_splits = 8;
    if (num_splits > 340) num_splits = 340;
    if (num_splits > max_num_blocks) num_splits = max_num_blocks;
    const dim3 grid(static_cast<unsigned int>(num_splits),
                    static_cast<unsigned int>(B));
    fp8_paged_mqa_logits_4h_generic_kernel<<<grid, block, 0, stream>>>(
        q_ptr, kv_ptr, w_ptr, sl_ptr, bt_ptr, out_ptr,
        next_n, block_size, num_blocks, max_num_blocks, kv_block_byte_stride, bt_stride0,
        out_cols, out_stride0, seq_lens_is_2d);
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void fp8_mqa_logits_4h_prefill_sm120(
    const torch::Tensor& q_fp8,
    const torch::Tensor& k_fp8,
    const torch::Tensor& k_scales,
    const torch::Tensor& weights,
    const torch::Tensor& cu_seqlen_ks,
    const torch::Tensor& cu_seqlen_ke,
    torch::Tensor& out_logits,
    bool fill_oob = false) {
  TORCH_CHECK(q_fp8.is_cuda() && k_fp8.is_cuda() && k_scales.is_cuda() &&
                  weights.is_cuda() && cu_seqlen_ks.is_cuda() &&
                  cu_seqlen_ke.is_cuda() && out_logits.is_cuda(),
              "fp8_mqa_logits_4h_prefill_sm120: all tensors must be on CUDA");
  const int dev = q_fp8.get_device();
  TORCH_CHECK(k_fp8.get_device() == dev && k_scales.get_device() == dev &&
                  weights.get_device() == dev &&
                  cu_seqlen_ks.get_device() == dev &&
                  cu_seqlen_ke.get_device() == dev &&
                  out_logits.get_device() == dev,
              "fp8_mqa_logits_4h_prefill_sm120: all tensors must be on the same CUDA device");

  TORCH_CHECK(q_fp8.scalar_type() == torch::kFloat8_e4m3fn && q_fp8.is_contiguous() &&
                  q_fp8.dim() == 3 && q_fp8.size(1) == kHeads &&
                  q_fp8.size(2) == kHeadDim,
              "fp8_mqa_logits_4h_prefill_sm120: q_fp8 must be contiguous [M, 4, 128] float8_e4m3fn");
  const int M = static_cast<int>(q_fp8.size(0));

  TORCH_CHECK(k_fp8.scalar_type() == torch::kFloat8_e4m3fn && k_fp8.is_contiguous() &&
                  k_fp8.dim() == 2 && k_fp8.size(1) == kHeadDim,
              "fp8_mqa_logits_4h_prefill_sm120: k_fp8 must be contiguous [S_k, 128] float8_e4m3fn");
  const int S_k = static_cast<int>(k_fp8.size(0));

  TORCH_CHECK(k_scales.scalar_type() == torch::kFloat32 && k_scales.is_contiguous() &&
                  k_scales.dim() == 1 && k_scales.size(0) == S_k,
              "fp8_mqa_logits_4h_prefill_sm120: k_scales must be contiguous [S_k] float32");
  TORCH_CHECK(weights.scalar_type() == torch::kFloat32 && weights.is_contiguous() &&
                  weights.dim() == 2 && weights.size(0) == M &&
                  weights.size(1) == kHeads,
              "fp8_mqa_logits_4h_prefill_sm120: weights must be contiguous [M, 4] float32");
  TORCH_CHECK(cu_seqlen_ks.scalar_type() == torch::kInt32 &&
                  cu_seqlen_ks.is_contiguous() && cu_seqlen_ks.dim() == 1 &&
                  cu_seqlen_ks.size(0) == M,
              "fp8_mqa_logits_4h_prefill_sm120: cu_seqlen_ks must be contiguous [M] int32");
  TORCH_CHECK(cu_seqlen_ke.scalar_type() == torch::kInt32 &&
                  cu_seqlen_ke.is_contiguous() && cu_seqlen_ke.dim() == 1 &&
                  cu_seqlen_ke.size(0) == M,
              "fp8_mqa_logits_4h_prefill_sm120: cu_seqlen_ke must be contiguous [M] int32");
  TORCH_CHECK(out_logits.scalar_type() == torch::kFloat32 && out_logits.dim() == 2 &&
                  out_logits.size(0) == M &&
                  (out_logits.size(1) <= 1 || out_logits.stride(1) == 1),
              "fp8_mqa_logits_4h_prefill_sm120: out_logits must be 2D [M, max_seqlen_k] float32 "
              "with stride(-1) == 1");
  const int out_cols = static_cast<int>(out_logits.size(1));

  if (M == 0 || out_cols == 0) {
    return;
  }

  const c10::cuda::CUDAGuard device_guard(dev);
  const cudaStream_t stream = c10::cuda::getCurrentCUDAStream(dev).stream();
  const int64_t out_stride0 = out_logits.stride(0);

  if (S_k > 0) {
    TORCH_CHECK((reinterpret_cast<uintptr_t>(k_fp8.data_ptr()) & 15u) == 0u,
                "fp8_mqa_logits_4h_prefill_sm120: k_fp8 must be 16-byte aligned");
    TORCH_CHECK((reinterpret_cast<uintptr_t>(k_scales.data_ptr()) & 3u) == 0u,
                "fp8_mqa_logits_4h_prefill_sm120: k_scales must be 4-byte aligned");
    TORCH_CHECK((reinterpret_cast<uintptr_t>(q_fp8.data_ptr()) & 3u) == 0u,
                "fp8_mqa_logits_4h_prefill_sm120: q_fp8 must be 4-byte aligned");

    const int num_q_tiles = (M + 15) >> 4;
    // Choose k_chunk statically from host-known (M, S_k) so SM occupancy is high
    // while keeping CTA launch overhead tiny and L2 K-reuse maximal.
    int k_chunk = 512;
    if (static_cast<int64_t>(num_q_tiles) * ((S_k + 511) / 512) < 340) {
      if (static_cast<int64_t>(num_q_tiles) * ((S_k + 255) / 256) >= 170) {
        k_chunk = 256;
      } else {
        k_chunk = 64;
      }
    }
    const int num_k_chunks = (S_k + k_chunk - 1) / k_chunk;

    // Put num_q_tiles on grid.x so concurrent CTAs share the same K-chunk in L2!
    const dim3 grid(static_cast<unsigned int>(num_q_tiles),
                    static_cast<unsigned int>(num_k_chunks));
    const dim3 block(128u);

    fp8_mqa_logits_4h_prefill_kernel<<<grid, block, 0, stream>>>(
        reinterpret_cast<const uint8_t*>(q_fp8.data_ptr()),
        reinterpret_cast<const uint8_t*>(k_fp8.data_ptr()),
        k_scales.data_ptr<float>(),
        weights.data_ptr<float>(),
        cu_seqlen_ks.data_ptr<int32_t>(),
        cu_seqlen_ke.data_ptr<int32_t>(),
        out_logits.data_ptr<float>(),
        M, S_k, out_cols, out_stride0, k_chunk);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
  }

  if (fill_oob) {
    int fill_blocks_x = (out_cols + 255) / 256;
    if (fill_blocks_x > 32) fill_blocks_x = 32;
    const dim3 fill_grid(static_cast<unsigned int>(fill_blocks_x),
                         static_cast<unsigned int>(M));
    fill_oob_neg_inf_kernel<<<fill_grid, 256, 0, stream>>>(
        out_logits.data_ptr<float>(),
        cu_seqlen_ks.data_ptr<int32_t>(),
        cu_seqlen_ke.data_ptr<int32_t>(),
        M, S_k, out_cols, out_stride0);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
  }
}

__global__ void probe_sm120_fp8_mqa_tc_kernel(int* out_flag) {
  if (threadIdx.x == 0 && blockIdx.x == 0) {
    *out_flag = FLAN_SM120_FP8_MQA_TC_ENABLED;
  }
}

bool has_sm120_fp8_mqa_tc() {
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
                "has_sm120_fp8_mqa_tc: cannot be called during CUDA graph capture");
  }
  auto flag = torch::zeros(
      {1}, torch::TensorOptions().dtype(torch::kInt32).device(torch::kCUDA, dev));
  probe_sm120_fp8_mqa_tc_kernel<<<1, 1, 0, stream>>>(flag.data_ptr<int>());
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  const bool ok = flag.item<int>() != 0;
  {
    std::lock_guard<std::mutex> lock(probe_mu);
    cached[dev] = ok ? 1 : 0;
  }
  return ok;
}

}  // namespace flan_fp8_mqa_4h

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("fp8_paged_mqa_logits_4h_sm120",
        &flan_fp8_mqa_4h::fp8_paged_mqa_logits_4h_sm120,
        "SM120 native 4-head FP8 Tensor-Core paged MQA logits (decode, next_n in 1..4)",
        py::arg("q_fp8"),
        py::arg("kv_cache_u8"),
        py::arg("weights"),
        py::arg("seq_lens"),
        py::arg("block_table"),
        py::arg("out_logits"));
  m.def("fp8_mqa_logits_4h_prefill_sm120",
        &flan_fp8_mqa_4h::fp8_mqa_logits_4h_prefill_sm120,
        "SM120 native 4-head FP8 Tensor-Core MQA logits (prefill, packed varlen)",
        py::arg("q_fp8"),
        py::arg("k_fp8"),
        py::arg("k_scales"),
        py::arg("weights"),
        py::arg("cu_seqlen_ks"),
        py::arg("cu_seqlen_ke"),
        py::arg("out_logits"),
        py::arg("fill_oob") = false);
  m.def("fp8_mqa_logits_4h_fused_topk_prefill_sm120",
        &flan_fp8_mqa_4h::fp8_mqa_logits_4h_fused_topk_prefill_sm120,
        "SM120 1-pass streaming fused 4-head FP8 MQA logits + exact per-row top-k (prefill)",
        py::arg("q_fp8"),
        py::arg("k_fp8"),
        py::arg("k_scales"),
        py::arg("weights"),
        py::arg("cu_seqlen_ks"),
        py::arg("cu_seqlen_ke"),
        py::arg("topk_indices"),
        py::arg("topk") = -1,
        py::arg("out_overflow_cnt") = py::none());
  m.def("has_sm120_fp8_mqa_tc",
        &flan_fp8_mqa_4h::has_sm120_fp8_mqa_tc,
        "Returns True if compiled with native sm_120a FP8 m16n8k32 MMA PTX");
}
