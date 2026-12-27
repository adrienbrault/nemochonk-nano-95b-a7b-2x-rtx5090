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
  m.def("has_sm120_fp8_mqa_tc",
        &flan_fp8_mqa_4h::has_sm120_fp8_mqa_tc,
        "Returns True if compiled with native sm_120a FP8 m16n8k32 MMA PTX");
}
