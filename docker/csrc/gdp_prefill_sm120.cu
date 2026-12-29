// SPDX-License-Identifier: MIT
// SM120 (RTX 5090, sm_120a) Wave B10 + Wave B12 Track 5 Fused GDP Prefill Kernels:
//
// 1. Wave B10 `gdp_prefill_fused_expand_l2norm_sm120`:
//    Fused Householder expand + log_decay + sigmoid(beta) + Q/K L2-norm + compact_q.
//
// 2. Wave B12 Track 5A `gdp_prefill_conv1d_expand_l2norm_sm120`:
//    Fuses width-4 causal depthwise conv1d (SiLU, varlen query_start_loc,
//    cache_indices, has_initial_state, in-place conv_state update, PAD/NULL slot
//    skip) + Householder expand + gates + Q/K L2-norm + compact_q directly from
//    pre-conv `mixed_qkv` [T, C] (zero intermediate mixed_qkv HBM round-trip,
//    zero [C, T] <-> [T, C] transpose!).
//
// 3. Wave B12 Track 5B `gdp_prefill_merge_inv_recompute_wu_sm120` &
//    `gdp_prefill_kkt_inv_recompute_wu_sm120`:
//    Native SM120 CUDA C++ fusion of FLA's `merge_16x16_to_64x64_inverse` (exact
//    IEEE FP32 4x16x16 warp forward-substitution + 0-bank-conflict FP32 block
//    merge) + `recompute_w_u_fwd` (BF16 m16n8k16 Tensor Core with lower-triangular
//    sparsity + 4-shuffle STG.128 epilogue, zero A_inv HBM round-trip!).
//    The `kkt_inv_recompute_wu` variant additionally fuses `chunk_local_cumsum` +
//    `chunk_scaled_dot_kkt_fwd` via BF16 m16n8k16 TC (zero A and zero A_inv HBM!).
//
// Hard invariants:
//   - Strict 0/0/0 ptxas stack/spill_stores/spill_loads on sm_120a.
//   - Zero persistent VRAM (ephemeral torch::empty outputs only; Level-2 sleep/wake
//     and CUDA-graph safe).
//   - Preserves Wave B8/B10 `gdp_prefill_fused_expand_l2norm_sm120` 100% intact.

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <torch/extension.h>

#include <cmath>
#include <cstdint>
#include <cstring>
#include <tuple>
#include <vector>

namespace flan_gdp_prefill {

static constexpr int kThreads = 256;
static constexpr int kWarps = kThreads / 32;  // 8
static constexpr int kBlockT = 32;
// Stride 130 BF16 = 260 B = 65 * 4 B (65 % 32 == 1 -> 0 bank conflicts on STS.16
// and LDS.32, and every row is 4-byte aligned!).
static constexpr int kSmemStrideK = 130;
// Stride 66 BF16 = 132 B = 33 * 4 B (33 % 32 == 1 -> 0 bank conflicts on STS.16
// and LDS.32, and every row is 4-byte aligned!).
static constexpr int kSmemStrideV = 66;

struct GdpPrefillParams {
  const __nv_bfloat16* __restrict__ q;
  const __nv_bfloat16* __restrict__ k;
  const __nv_bfloat16* __restrict__ v;
  const void* __restrict__ decay;
  const void* __restrict__ beta_logits;
  const float* __restrict__ a_log;
  const float* __restrict__ dt_bias;

  __nv_bfloat16* __restrict__ out_q;
  __nv_bfloat16* __restrict__ out_k;
  __nv_bfloat16* __restrict__ out_v;
  float* __restrict__ out_g;
  float* __restrict__ out_beta;

  int64_t q_st_t, q_st_h, q_st_d;
  int64_t k_st_t, k_st_h, k_st_u, k_st_d;
  int64_t v_st_t, v_st_h, v_st_u, v_st_d;
  int64_t d_st_t, d_st_h;
  int64_t b_st_t, b_st_h, b_st_u;
  int64_t al_st, db_st;

  int T;
  int Hk;
  int Hv;
  int NH;
  int Dk;
  int Dv;
  float lower_bound;
  float l2norm_eps;
  bool has_lower_bound;
  bool do_l2norm;
  bool compact_q;
  bool work_major_grid;
  bool decay_is_f32;
  bool beta_is_f32;
};

__device__ __forceinline__ __nv_bfloat162 u32_as_bf16x2(uint32_t u) {
  union {
    uint32_t u;
    __nv_bfloat162 b;
  } cvt;
  cvt.u = u;
  return cvt.b;
}

__device__ __forceinline__ uint32_t bf16x2_as_u32(__nv_bfloat162 b) {
  union {
    uint32_t u;
    __nv_bfloat162 b;
  } cvt;
  cvt.b = b;
  return cvt.u;
}

__device__ __forceinline__ uint32_t load_u16_pair(
    const uint16_t* __restrict__ ptr, int64_t off0, int64_t off1) {
  const uint32_t u_lo = static_cast<uint32_t>(__ldg(ptr + off0));
  const uint32_t u_hi = static_cast<uint32_t>(__ldg(ptr + off1));
  return u_lo | (u_hi << 16);
}

__device__ __forceinline__ float load_bf16_or_f32(
    const void* __restrict__ base, int64_t off, bool is_f32) {
  if (is_f32) {
    return __ldg(reinterpret_cast<const float*>(base) + off);
  }
  return __bfloat162float(__ldg(reinterpret_cast<const __nv_bfloat16*>(base) + off));
}

// In-register 8x32 BF16 transpose across a warp (6 SHFL + 4 PRMT, zero SMEM):
//   Input : lane (sub = lane & 3, c = lane >> 2) holds 8 contiguous tokens
//           [sub*8 .. sub*8+7] for channel c in [0..7].
//   Output: lane holds 8 contiguous channels [0..7] for token
//           tl = (sub << 3) | (b0 << 2) | (b1 << 1) | b2,
//           where b0 = (lane >> 2) & 1, b1 = (lane >> 3) & 1, b2 = (lane >> 4) & 1.
//   Every 8-lane group (0..7, 8..15, 16..23, 24..31) has tl >> 2 spanning all
//   values {0..7}, so writing s_u4[tl][col ^ (tl >> 2)] has strictly 0 bank conflicts!
__device__ __forceinline__ uint4 transpose_8x32_bf16_u4(uint4 raw, int lane) {
  const int b0 = (lane >> 2) & 1;
  const int b1 = (lane >> 3) & 1;
  const int b2 = (lane >> 4) & 1;

  // Stage 1 (xor 4): pair adjacent channels (2k, 2k+1) for 4 tokens
  const uint32_t s1_0 = b0 ? raw.x : raw.z;
  const uint32_t s1_1 = b0 ? raw.y : raw.w;
  const uint32_t g1_0 = __shfl_xor_sync(0xFFFFFFFFu, s1_0, 4);
  const uint32_t g1_1 = __shfl_xor_sync(0xFFFFFFFFu, s1_1, 4);
  const uint32_t a0 = b0 ? g1_0 : raw.x;
  const uint32_t a1 = b0 ? g1_1 : raw.y;
  const uint32_t c0 = b0 ? raw.z : g1_0;
  const uint32_t c1 = b0 ? raw.w : g1_1;
  const uint32_t r0 = __byte_perm(a0, c0, 0x5410u);
  const uint32_t r1 = __byte_perm(a0, c0, 0x7632u);
  const uint32_t r2 = __byte_perm(a1, c1, 0x5410u);
  const uint32_t r3 = __byte_perm(a1, c1, 0x7632u);

  // Stage 2 (xor 8): combine channel quads (4k..4k+3) for 2 tokens
  const uint32_t s2_0 = b1 ? r0 : r2;
  const uint32_t s2_1 = b1 ? r1 : r3;
  const uint32_t g2_0 = __shfl_xor_sync(0xFFFFFFFFu, s2_0, 8);
  const uint32_t g2_1 = __shfl_xor_sync(0xFFFFFFFFu, s2_1, 8);
  const uint32_t t0_01 = b1 ? g2_0 : r0;
  const uint32_t t0_23 = b1 ? r2 : g2_0;
  const uint32_t t1_01 = b1 ? g2_1 : r1;
  const uint32_t t1_23 = b1 ? r3 : g2_1;

  // Stage 3 (xor 16): combine all 8 channels (0..7) for 1 token
  const uint32_t s3_0 = b2 ? t0_01 : t1_01;
  const uint32_t s3_1 = b2 ? t0_23 : t1_23;
  const uint32_t g3_0 = __shfl_xor_sync(0xFFFFFFFFu, s3_0, 16);
  const uint32_t g3_1 = __shfl_xor_sync(0xFFFFFFFFu, s3_1, 16);

  uint4 out;
  out.x = b2 ? g3_0 : t0_01;
  out.y = b2 ? g3_1 : t0_23;
  out.z = b2 ? t1_01 : g3_0;
  out.w = b2 ? t1_23 : g3_1;
  return out;
}

__device__ __forceinline__ int transpose_8x32_tl(int lane) {
  const int sub = lane & 3;
  const int b0 = (lane >> 2) & 1;
  const int b1 = (lane >> 3) & 1;
  const int b2 = (lane >> 4) & 1;
  return (sub << 3) | (b0 << 2) | (b1 << 1) | b2;
}

// Half-warp (16 lanes) L2-norm + coalesced STG.128 write for Dk == 128 (8 BF16s per lane in u).
// Uses half_mask (0x0000FFFFu / 0xFFFF0000u) so half-warps can independently guard t < p.T.
__device__ __forceinline__ void l2norm_and_store_dk128_u4(
    uint4 u,
    __nv_bfloat16* __restrict__ dst_row,
    int half_lane,
    unsigned half_mask,
    bool do_l2norm,
    float eps) {
  uint4* dst_u4 = reinterpret_cast<uint4*>(dst_row);
  if (!do_l2norm) {
    dst_u4[half_lane] = u;
    return;
  }
  const float2 f0 = __bfloat1622float2(u32_as_bf16x2(u.x));
  const float2 f1 = __bfloat1622float2(u32_as_bf16x2(u.y));
  const float2 f2 = __bfloat1622float2(u32_as_bf16x2(u.z));
  const float2 f3 = __bfloat1622float2(u32_as_bf16x2(u.w));
  float sq = (f0.x * f0.x + f0.y * f0.y) + (f1.x * f1.x + f1.y * f1.y) +
             (f2.x * f2.x + f2.y * f2.y) + (f3.x * f3.x + f3.y * f3.y);
  #pragma unroll
  for (int off = 8; off > 0; off >>= 1) {
    sq += __shfl_xor_sync(half_mask, sq, off);
  }
  const float inv_norm = 1.0f / sqrtf(sq + eps);
  uint4 out;
  out.x = bf16x2_as_u32(__floats2bfloat162_rn(f0.x * inv_norm, f0.y * inv_norm));
  out.y = bf16x2_as_u32(__floats2bfloat162_rn(f1.x * inv_norm, f1.y * inv_norm));
  out.z = bf16x2_as_u32(__floats2bfloat162_rn(f2.x * inv_norm, f2.y * inv_norm));
  out.w = bf16x2_as_u32(__floats2bfloat162_rn(f3.x * inv_norm, f3.y * inv_norm));
  dst_u4[half_lane] = out;
}

// Warp-level L2-norm + coalesced STG.32 write for Dk == 128 (4 BF16s per lane in raw0/raw1).
__device__ __forceinline__ void l2norm_and_store_dk128(
    uint32_t raw0,
    uint32_t raw1,
    __nv_bfloat16* __restrict__ dst_row,
    int lane,
    bool do_l2norm,
    float eps) {
  uint32_t* dst_u32 = reinterpret_cast<uint32_t*>(dst_row);
  if (!do_l2norm) {
    dst_u32[lane] = raw0;
    dst_u32[lane + 32] = raw1;
    return;
  }
  const float2 f0 = __bfloat1622float2(u32_as_bf16x2(raw0));
  const float2 f1 = __bfloat1622float2(u32_as_bf16x2(raw1));
  float sq = f0.x * f0.x + f0.y * f0.y + f1.x * f1.x + f1.y * f1.y;
  #pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    sq += __shfl_xor_sync(0xFFFFFFFFu, sq, off);
  }
  const float inv_norm = 1.0f / sqrtf(sq + eps);
  dst_u32[lane] = bf16x2_as_u32(__floats2bfloat162_rn(f0.x * inv_norm, f0.y * inv_norm));
  dst_u32[lane + 32] = bf16x2_as_u32(__floats2bfloat162_rn(f1.x * inv_norm, f1.y * inv_norm));
}

// General Dk L2-norm + store for arbitrary Dk != 128 (strided input -> contiguous output).
__device__ __forceinline__ void l2norm_and_store_dk_generic(
    const __nv_bfloat16* __restrict__ in_row,
    int64_t st_d,
    __nv_bfloat16* __restrict__ dst_row,
    int Dk,
    int lane,
    bool do_l2norm,
    float eps) {
  if (!do_l2norm) {
    for (int d = lane; d < Dk; d += 32) {
      dst_row[d] = __ldg(in_row + static_cast<int64_t>(d) * st_d);
    }
    return;
  }
  float sq = 0.0f;
  for (int d = lane; d < Dk; d += 32) {
    const float v = __bfloat162float(__ldg(in_row + static_cast<int64_t>(d) * st_d));
    sq += v * v;
  }
  #pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    sq += __shfl_xor_sync(0xFFFFFFFFu, sq, off);
  }
  const float inv_norm = 1.0f / sqrtf(sq + eps);
  for (int d = lane; d < Dk; d += 32) {
    const float v = __bfloat162float(__ldg(in_row + static_cast<int64_t>(d) * st_d));
    dst_row[d] = __float2bfloat16(v * inv_norm);
  }
}

// Load 4 BF16s (elements 2*lane, 2*lane+1, 2*lane+64, 2*lane+65) from an arbitrary-strided
// Dk == 128 row, using aligned 32-bit __ldg loads when st_d == 1 and 4-byte aligned.
__device__ __forceinline__ void load_dk128_row_regs(
    const __nv_bfloat16* __restrict__ in_row,
    int64_t st_d,
    int lane,
    uint32_t& raw0,
    uint32_t& raw1) {
  if (st_d == 1 && ((reinterpret_cast<uintptr_t>(in_row) & 3u) == 0u)) {
    const uint32_t* in_u32 = reinterpret_cast<const uint32_t*>(in_row);
    raw0 = __ldg(in_u32 + lane);
    raw1 = __ldg(in_u32 + lane + 32);
  } else {
    const uint16_t* in_u16 = reinterpret_cast<const uint16_t*>(in_row);
    const int d0 = lane << 1;
    const int d1 = d0 + 64;
    raw0 = load_u16_pair(
        in_u16, static_cast<int64_t>(d0) * st_d, static_cast<int64_t>(d0 + 1) * st_d);
    raw1 = load_u16_pair(
        in_u16, static_cast<int64_t>(d1) * st_d, static_cast<int64_t>(d1 + 1) * st_d);
  }
}

// ============================================================================
// Single Fused SM120 GDP Prefill Expand + Gates + Q/K L2-Norm Kernel
// Grid:  (cdiv(T, 32), Hk * (1 + NH) + Hv * NH + 1)
// Block: 256 (8 warps)
// SMEM:  8,320 B (static, 0 bank conflicts -> high occupancy on SM120)
// ============================================================================
__global__ __launch_bounds__(kThreads, 4) void gdp_prefill_fused_expand_l2norm_kernel(
    const GdpPrefillParams p) {
  __shared__ union {
    __align__(16) uint16_t u16[kBlockT * kSmemStrideK];
    __align__(16) uint4 u4_k[kBlockT][16];
    __align__(16) uint4 u4_v[kBlockT][8];
  } s_buf;

  const int t0 = static_cast<int>(p.work_major_grid ? blockIdx.y : blockIdx.x) * kBlockT;
  const int work_id = static_cast<int>(p.work_major_grid ? blockIdx.x : blockIdx.y);
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;

  const int q_end = p.Hk;
  const int k_end = q_end + p.Hk * p.NH;
  const int v_end = k_end + p.Hv * p.NH;

  // --------------------------------------------------------------------------
  // Work Type 1: Q [T, Hk, Dk] ->
  //   compact_q=false: out_q [1, T*NH, Hk, Dk] (u < NH-1 zeroed, u == NH-1 L2-normed)
  //   compact_q=true : out_q [T, Hk, Dk]       (ONLY L2-normed q, zero padding writes!)
  // --------------------------------------------------------------------------
  if (work_id < q_end) {
    const int h = work_id;
    const int u_last = p.NH - 1;
    const __nv_bfloat16* q_head = p.q + static_cast<int64_t>(h) * p.q_st_h;

    if (p.Dk == 128) {
      if (p.q_st_t == 1 && p.q_st_d != 1) {
        const bool aligned_u4 =
            (t0 + kBlockT <= p.T) &&
            ((reinterpret_cast<uintptr_t>(q_head + t0) & 15u) == 0u) &&
            ((p.q_st_d & 7) == 0);
        if (aligned_u4) {
          // Fast SM120 path: 2x LDG.128 -> in-register 8x32 transpose -> 2x STS.128 (0 conflicts)
          const int sub = lane & 3;
          const int c = lane >> 2;
          const int tl_w = transpose_8x32_tl(lane);
          const int swz_w = tl_w >> 2;
          #pragma unroll
          for (int c_blk = 0; c_blk < 2; ++c_blk) {
            const int col = warp + (c_blk << 3);
            const int d = (col << 3) + c;
            const uint4 raw = __ldg(
                reinterpret_cast<const uint4*>(
                    q_head + static_cast<int64_t>(d) * p.q_st_d + t0) +
                sub);
            s_buf.u4_k[tl_w][col ^ swz_w] = transpose_8x32_bf16_u4(raw, lane);
          }
          __syncthreads();

          const int half_lane = lane & 15;
          const int half_id = lane >> 4;
          const unsigned half_mask = (half_id == 0) ? 0x0000FFFFu : 0xFFFF0000u;
          #pragma unroll
          for (int k_it = 0; k_it < 2; ++k_it) {
            const int tl = (k_it << 4) + (warp << 1) + half_id;
            const int t = t0 + tl;
            const uint4 u_val = s_buf.u4_k[tl][half_lane ^ (tl >> 2)];
            if (p.compact_q) {
              __nv_bfloat16* dst_row =
                  p.out_q + (static_cast<int64_t>(t) * p.Hk + h) * 128;
              l2norm_and_store_dk128_u4(
                  u_val, dst_row, half_lane, half_mask, p.do_l2norm, p.l2norm_eps);
            } else {
              for (int u = 0; u < u_last; ++u) {
                __nv_bfloat16* z_row =
                    p.out_q + ((static_cast<int64_t>(t) * p.NH + u) * p.Hk + h) * 128;
                reinterpret_cast<uint4*>(z_row)[half_lane] = make_uint4(0u, 0u, 0u, 0u);
              }
              __nv_bfloat16* dst_row =
                  p.out_q + ((static_cast<int64_t>(t) * p.NH + u_last) * p.Hk + h) * 128;
              l2norm_and_store_dk128_u4(
                  u_val, dst_row, half_lane, half_mask, p.do_l2norm, p.l2norm_eps);
            }
          }
        } else {
          // Unaligned or partial tail st_t == 1 fallback: coalesced u16 SMEM transpose
          const uint16_t* q_u16 = reinterpret_cast<const uint16_t*>(q_head + t0);
          const bool valid_t = (t0 + lane) < p.T;
          const int d_base = warp << 4;
          if (valid_t) {
            #pragma unroll 4
            for (int i = 0; i < 16; ++i) {
              const int d = d_base + i;
              s_buf.u16[lane * kSmemStrideK + d] =
                  __ldg(q_u16 + static_cast<int64_t>(d) * p.q_st_d + lane);
            }
          }
          __syncthreads();

          #pragma unroll 1
          for (int k_it = 0; k_it < 4; ++k_it) {
            const int tl = warp + (k_it << 3);
            const int t = t0 + tl;
            if (t < p.T) {
              if (!p.compact_q) {
                for (int u = 0; u < u_last; ++u) {
                  __nv_bfloat16* z_row =
                      p.out_q + ((static_cast<int64_t>(t) * p.NH + u) * p.Hk + h) * 128;
                  reinterpret_cast<uint2*>(z_row)[lane] = make_uint2(0u, 0u);
                }
              }
              const uint32_t* row_u32 =
                  reinterpret_cast<const uint32_t*>(s_buf.u16 + tl * kSmemStrideK);
              const uint32_t raw0 = row_u32[lane];
              const uint32_t raw1 = row_u32[lane + 32];
              __nv_bfloat16* dst_row =
                  p.compact_q
                      ? (p.out_q + (static_cast<int64_t>(t) * p.Hk + h) * 128)
                      : (p.out_q +
                         ((static_cast<int64_t>(t) * p.NH + u_last) * p.Hk + h) * 128);
              l2norm_and_store_dk128(raw0, raw1, dst_row, lane, p.do_l2norm, p.l2norm_eps);
            }
          }
        }
      } else if (p.q_st_d == 1 &&
                 ((reinterpret_cast<uintptr_t>(q_head) & 15u) == 0u) &&
                 ((p.q_st_t & 7) == 0)) {
        // Direct dim-contiguous 128-bit path (zero SMEM, zero __syncthreads)
        const int half_lane = lane & 15;
        const int half_id = lane >> 4;
        const unsigned half_mask = (half_id == 0) ? 0x0000FFFFu : 0xFFFF0000u;
        #pragma unroll
        for (int k_it = 0; k_it < 2; ++k_it) {
          const int tl = (k_it << 4) + (warp << 1) + half_id;
          const int t = t0 + tl;
          if (t < p.T) {
            const uint4 u_val = __ldg(
                reinterpret_cast<const uint4*>(
                    q_head + static_cast<int64_t>(t) * p.q_st_t) +
                half_lane);
            if (p.compact_q) {
              __nv_bfloat16* dst_row =
                  p.out_q + (static_cast<int64_t>(t) * p.Hk + h) * 128;
              l2norm_and_store_dk128_u4(
                  u_val, dst_row, half_lane, half_mask, p.do_l2norm, p.l2norm_eps);
            } else {
              for (int u = 0; u < u_last; ++u) {
                __nv_bfloat16* z_row =
                    p.out_q + ((static_cast<int64_t>(t) * p.NH + u) * p.Hk + h) * 128;
                reinterpret_cast<uint4*>(z_row)[half_lane] = make_uint4(0u, 0u, 0u, 0u);
              }
              __nv_bfloat16* dst_row =
                  p.out_q + ((static_cast<int64_t>(t) * p.NH + u_last) * p.Hk + h) * 128;
              l2norm_and_store_dk128_u4(
                  u_val, dst_row, half_lane, half_mask, p.do_l2norm, p.l2norm_eps);
            }
          }
        }
      } else {
        // Arbitrary non-unit stride fallback
        #pragma unroll 1
        for (int k_it = 0; k_it < 4; ++k_it) {
          const int tl = warp + (k_it << 3);
          const int t = t0 + tl;
          if (t < p.T) {
            if (!p.compact_q) {
              for (int u = 0; u < u_last; ++u) {
                __nv_bfloat16* z_row =
                    p.out_q + ((static_cast<int64_t>(t) * p.NH + u) * p.Hk + h) * 128;
                reinterpret_cast<uint2*>(z_row)[lane] = make_uint2(0u, 0u);
              }
            }
            uint32_t raw0, raw1;
            load_dk128_row_regs(
                q_head + static_cast<int64_t>(t) * p.q_st_t, p.q_st_d, lane, raw0, raw1);
            __nv_bfloat16* dst_row =
                p.compact_q
                    ? (p.out_q + (static_cast<int64_t>(t) * p.Hk + h) * 128)
                    : (p.out_q +
                       ((static_cast<int64_t>(t) * p.NH + u_last) * p.Hk + h) * 128);
            l2norm_and_store_dk128(raw0, raw1, dst_row, lane, p.do_l2norm, p.l2norm_eps);
          }
        }
      }
    } else {
      // General Dk fallback
      const __nv_bfloat16 z_bf16 = __float2bfloat16(0.0f);
      #pragma unroll 1
      for (int k_it = 0; k_it < 4; ++k_it) {
        const int tl = warp + (k_it << 3);
        const int t = t0 + tl;
        if (t < p.T) {
          if (!p.compact_q) {
            for (int u = 0; u < u_last; ++u) {
              __nv_bfloat16* z_row =
                  p.out_q + ((static_cast<int64_t>(t) * p.NH + u) * p.Hk + h) * p.Dk;
              for (int d = lane; d < p.Dk; d += 32) {
                z_row[d] = z_bf16;
              }
            }
          }
          __nv_bfloat16* dst_row =
              p.compact_q
                  ? (p.out_q + (static_cast<int64_t>(t) * p.Hk + h) * p.Dk)
                  : (p.out_q +
                     ((static_cast<int64_t>(t) * p.NH + u_last) * p.Hk + h) * p.Dk);
          l2norm_and_store_dk_generic(
              q_head + static_cast<int64_t>(t) * p.q_st_t,
              p.q_st_d, dst_row, p.Dk, lane, p.do_l2norm, p.l2norm_eps);
        }
      }
    }
    return;
  }

  // --------------------------------------------------------------------------
  // Work Type 2: K [T, Hk, NH, Dk] -> out_k [1, T*NH, Hk, Dk]
  //   Transpose (Hk, NH) -> (NH, Hk) + optional L2-norm
  // --------------------------------------------------------------------------
  if (work_id < k_end) {
    const int k_id = work_id - q_end;
    const int h = k_id / p.NH;
    const int u = k_id - h * p.NH;
    const __nv_bfloat16* k_hu =
        p.k + static_cast<int64_t>(h) * p.k_st_h + static_cast<int64_t>(u) * p.k_st_u;

    if (p.Dk == 128) {
      if (p.k_st_t == 1 && p.k_st_d != 1) {
        const bool aligned_u4 =
            (t0 + kBlockT <= p.T) &&
            ((reinterpret_cast<uintptr_t>(k_hu + t0) & 15u) == 0u) &&
            ((p.k_st_d & 7) == 0);
        if (aligned_u4) {
          const int sub = lane & 3;
          const int c = lane >> 2;
          const int tl_w = transpose_8x32_tl(lane);
          const int swz_w = tl_w >> 2;
          #pragma unroll
          for (int c_blk = 0; c_blk < 2; ++c_blk) {
            const int col = warp + (c_blk << 3);
            const int d = (col << 3) + c;
            const uint4 raw = __ldg(
                reinterpret_cast<const uint4*>(
                    k_hu + static_cast<int64_t>(d) * p.k_st_d + t0) +
                sub);
            s_buf.u4_k[tl_w][col ^ swz_w] = transpose_8x32_bf16_u4(raw, lane);
          }
          __syncthreads();

          const int half_lane = lane & 15;
          const int half_id = lane >> 4;
          const unsigned half_mask = (half_id == 0) ? 0x0000FFFFu : 0xFFFF0000u;
          #pragma unroll
          for (int k_it = 0; k_it < 2; ++k_it) {
            const int tl = (k_it << 4) + (warp << 1) + half_id;
            const int t = t0 + tl;
            const uint4 u_val = s_buf.u4_k[tl][half_lane ^ (tl >> 2)];
            __nv_bfloat16* dst_row =
                p.out_k + ((static_cast<int64_t>(t) * p.NH + u) * p.Hk + h) * 128;
            l2norm_and_store_dk128_u4(
                u_val, dst_row, half_lane, half_mask, p.do_l2norm, p.l2norm_eps);
          }
        } else {
          const uint16_t* k_u16 = reinterpret_cast<const uint16_t*>(k_hu + t0);
          const bool valid_t = (t0 + lane) < p.T;
          const int d_base = warp << 4;
          if (valid_t) {
            #pragma unroll 4
            for (int i = 0; i < 16; ++i) {
              const int d = d_base + i;
              s_buf.u16[lane * kSmemStrideK + d] =
                  __ldg(k_u16 + static_cast<int64_t>(d) * p.k_st_d + lane);
            }
          }
          __syncthreads();

          #pragma unroll 1
          for (int k_it = 0; k_it < 4; ++k_it) {
            const int tl = warp + (k_it << 3);
            const int t = t0 + tl;
            if (t < p.T) {
              const uint32_t* row_u32 =
                  reinterpret_cast<const uint32_t*>(s_buf.u16 + tl * kSmemStrideK);
              const uint32_t raw0 = row_u32[lane];
              const uint32_t raw1 = row_u32[lane + 32];
              __nv_bfloat16* dst_row =
                  p.out_k + ((static_cast<int64_t>(t) * p.NH + u) * p.Hk + h) * 128;
              l2norm_and_store_dk128(raw0, raw1, dst_row, lane, p.do_l2norm, p.l2norm_eps);
            }
          }
        }
      } else if (p.k_st_d == 1 &&
                 ((reinterpret_cast<uintptr_t>(k_hu) & 15u) == 0u) &&
                 ((p.k_st_t & 7) == 0)) {
        const int half_lane = lane & 15;
        const int half_id = lane >> 4;
        const unsigned half_mask = (half_id == 0) ? 0x0000FFFFu : 0xFFFF0000u;
        #pragma unroll
        for (int k_it = 0; k_it < 2; ++k_it) {
          const int tl = (k_it << 4) + (warp << 1) + half_id;
          const int t = t0 + tl;
          if (t < p.T) {
            const uint4 u_val = __ldg(
                reinterpret_cast<const uint4*>(
                    k_hu + static_cast<int64_t>(t) * p.k_st_t) +
                half_lane);
            __nv_bfloat16* dst_row =
                p.out_k + ((static_cast<int64_t>(t) * p.NH + u) * p.Hk + h) * 128;
            l2norm_and_store_dk128_u4(
                u_val, dst_row, half_lane, half_mask, p.do_l2norm, p.l2norm_eps);
          }
        }
      } else {
        #pragma unroll 1
        for (int k_it = 0; k_it < 4; ++k_it) {
          const int tl = warp + (k_it << 3);
          const int t = t0 + tl;
          if (t < p.T) {
            uint32_t raw0, raw1;
            load_dk128_row_regs(
                k_hu + static_cast<int64_t>(t) * p.k_st_t, p.k_st_d, lane, raw0, raw1);
            __nv_bfloat16* dst_row =
                p.out_k + ((static_cast<int64_t>(t) * p.NH + u) * p.Hk + h) * 128;
            l2norm_and_store_dk128(raw0, raw1, dst_row, lane, p.do_l2norm, p.l2norm_eps);
          }
        }
      }
    } else {
      #pragma unroll 1
      for (int k_it = 0; k_it < 4; ++k_it) {
        const int tl = warp + (k_it << 3);
        const int t = t0 + tl;
        if (t < p.T) {
          __nv_bfloat16* dst_row =
              p.out_k + ((static_cast<int64_t>(t) * p.NH + u) * p.Hk + h) * p.Dk;
          l2norm_and_store_dk_generic(
              k_hu + static_cast<int64_t>(t) * p.k_st_t,
              p.k_st_d, dst_row, p.Dk, lane, p.do_l2norm, p.l2norm_eps);
        }
      }
    }
    return;
  }

  // --------------------------------------------------------------------------
  // Work Type 3: V [T, Hv, NH, Dv] -> out_v [1, T*NH, Hv, Dv]
  //   Transpose (Hv, NH) -> (NH, Hv)
  // --------------------------------------------------------------------------
  if (work_id < v_end) {
    const int v_id = work_id - k_end;
    const int h = v_id / p.NH;
    const int u = v_id - h * p.NH;
    const __nv_bfloat16* v_hu =
        p.v + static_cast<int64_t>(h) * p.v_st_h + static_cast<int64_t>(u) * p.v_st_u;

    if (p.Dv == 64) {
      if (p.v_st_t == 1 && p.v_st_d != 1) {
        const bool aligned_u4 =
            (t0 + kBlockT <= p.T) &&
            ((reinterpret_cast<uintptr_t>(v_hu + t0) & 15u) == 0u) &&
            ((p.v_st_d & 7) == 0);
        if (aligned_u4) {
          // Single LDG.128 -> in-register 8x32 transpose -> single STS.128 -> single LDS.128 -> single STG.128!
          const int sub = lane & 3;
          const int c = lane >> 2;
          const int d = (warp << 3) + c;
          const uint4 raw = __ldg(
              reinterpret_cast<const uint4*>(
                  v_hu + static_cast<int64_t>(d) * p.v_st_d + t0) +
              sub);
          const int tl_w = transpose_8x32_tl(lane);
          s_buf.u4_v[tl_w][warp ^ (tl_w >> 2)] = transpose_8x32_bf16_u4(raw, lane);
          __syncthreads();

          const int q_lane = lane & 7;
          const int q_id = lane >> 3;
          const int tl = (warp << 2) + q_id;
          const int t = t0 + tl;
          uint4* dst_u4 = reinterpret_cast<uint4*>(
              p.out_v + ((static_cast<int64_t>(t) * p.NH + u) * p.Hv + h) * 64);
          dst_u4[q_lane] = s_buf.u4_v[tl][q_lane ^ (tl >> 2)];
        } else {
          const uint16_t* v_u16 = reinterpret_cast<const uint16_t*>(v_hu + t0);
          const bool valid_t = (t0 + lane) < p.T;
          const int d_base = warp << 3;
          if (valid_t) {
            #pragma unroll 4
            for (int i = 0; i < 8; ++i) {
              const int d = d_base + i;
              s_buf.u16[lane * kSmemStrideV + d] =
                  __ldg(v_u16 + static_cast<int64_t>(d) * p.v_st_d + lane);
            }
          }
          __syncthreads();

          #pragma unroll 1
          for (int k_it = 0; k_it < 4; ++k_it) {
            const int tl = warp + (k_it << 3);
            const int t = t0 + tl;
            if (t < p.T) {
              const uint32_t* row_u32 =
                  reinterpret_cast<const uint32_t*>(s_buf.u16 + tl * kSmemStrideV);
              uint32_t* dst_u32 = reinterpret_cast<uint32_t*>(
                  p.out_v + ((static_cast<int64_t>(t) * p.NH + u) * p.Hv + h) * 64);
              dst_u32[lane] = row_u32[lane];
            }
          }
        }
      } else if (p.v_st_d == 1 &&
                 ((reinterpret_cast<uintptr_t>(v_hu) & 15u) == 0u) &&
                 ((p.v_st_t & 7) == 0)) {
        // Direct dim-contiguous 128-bit path: single LDG.128 + single STG.128 per thread!
        const int q_lane = lane & 7;
        const int q_id = lane >> 3;
        const int tl = (warp << 2) + q_id;
        const int t = t0 + tl;
        if (t < p.T) {
          const __nv_bfloat16* in_row = v_hu + static_cast<int64_t>(t) * p.v_st_t;
          uint4* dst_u4 = reinterpret_cast<uint4*>(
              p.out_v + ((static_cast<int64_t>(t) * p.NH + u) * p.Hv + h) * 64);
          dst_u4[q_lane] = __ldg(reinterpret_cast<const uint4*>(in_row) + q_lane);
        }
      } else {
        #pragma unroll 1
        for (int k_it = 0; k_it < 4; ++k_it) {
          const int tl = warp + (k_it << 3);
          const int t = t0 + tl;
          if (t < p.T) {
            const __nv_bfloat16* in_row = v_hu + static_cast<int64_t>(t) * p.v_st_t;
            uint32_t* dst_u32 = reinterpret_cast<uint32_t*>(
                p.out_v + ((static_cast<int64_t>(t) * p.NH + u) * p.Hv + h) * 64);
            if (p.v_st_d == 1 && ((reinterpret_cast<uintptr_t>(in_row) & 3u) == 0u)) {
              dst_u32[lane] = __ldg(reinterpret_cast<const uint32_t*>(in_row) + lane);
            } else {
              const uint16_t* in_u16 = reinterpret_cast<const uint16_t*>(in_row);
              const int d0 = lane << 1;
              dst_u32[lane] = load_u16_pair(
                  in_u16,
                  static_cast<int64_t>(d0) * p.v_st_d,
                  static_cast<int64_t>(d0 + 1) * p.v_st_d);
            }
          }
        }
      }
    } else {
      #pragma unroll 1
      for (int k_it = 0; k_it < 4; ++k_it) {
        const int tl = warp + (k_it << 3);
        const int t = t0 + tl;
        if (t < p.T) {
          const __nv_bfloat16* in_row = v_hu + static_cast<int64_t>(t) * p.v_st_t;
          __nv_bfloat16* dst_row =
              p.out_v + ((static_cast<int64_t>(t) * p.NH + u) * p.Hv + h) * p.Dv;
          for (int d = lane; d < p.Dv; d += 32) {
            dst_row[d] = __ldg(in_row + static_cast<int64_t>(d) * p.v_st_d);
          }
        }
      }
    }
    return;
  }

  // --------------------------------------------------------------------------
  // Work Type 4: Gates -> out_g [1, T*NH, Hv] FP32 & out_beta [1, T*NH, Hv] FP32
  //   100% coalesced FP32 writes across all (tl, u, h) in this 32-token tile.
  // --------------------------------------------------------------------------
  const int n_tok = (p.T - t0 < kBlockT) ? (p.T - t0) : kBlockT;
  const int total_elems = n_tok * p.NH * p.Hv;
  const int64_t out_base = static_cast<int64_t>(t0) * p.NH * p.Hv;

  for (int idx = tid; idx < total_elems; idx += kThreads) {
    const int step = idx / p.Hv;
    const int h = idx - step * p.Hv;
    const int tl = step / p.NH;
    const int u = step - tl * p.NH;
    const int t = t0 + tl;
    const int64_t out_idx = out_base + idx;

    // sigmoid(beta_logits[t, h, u]) in FP32
    const int64_t b_off = static_cast<int64_t>(t) * p.b_st_t
                        + static_cast<int64_t>(h) * p.b_st_h
                        + static_cast<int64_t>(u) * p.b_st_u;
    const float b_val = load_bf16_or_f32(p.beta_logits, b_off, p.beta_is_f32);
    p.out_beta[out_idx] = 1.0f / (1.0f + expf(-b_val));

    // log_decay on u == 0, exact 0.0f on u > 0
    if (u == 0) {
      const int64_t d_off = static_cast<int64_t>(t) * p.d_st_t
                          + static_cast<int64_t>(h) * p.d_st_h;
      const float d_val = load_bf16_or_f32(p.decay, d_off, p.decay_is_f32);
      const float al = __ldg(p.a_log + static_cast<int64_t>(h) * p.al_st);
      const float db = __ldg(p.dt_bias + static_cast<int64_t>(h) * p.db_st);
      const float x = d_val + db;
      const float sp = (x > 20.0f) ? x : log1pf(expf(x));
      float lg = -expf(al) * sp;
      if (p.has_lower_bound && lg < p.lower_bound) {
        lg = p.lower_bound;
      }
      p.out_g[out_idx] = lg;
    } else {
      p.out_g[out_idx] = 0.0f;
    }
  }
}

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor>
gdp_prefill_fused_expand_l2norm_sm120(
    const torch::Tensor& q,
    const torch::Tensor& k,
    const torch::Tensor& v,
    const torch::Tensor& decay,
    const torch::Tensor& beta_logits,
    const torch::Tensor& a_log,
    const torch::Tensor& dt_bias,
    double lower_bound,
    bool has_lower_bound,
    double l2norm_eps,
    bool do_l2norm,
    bool compact_q) {
  TORCH_CHECK(q.is_cuda() && k.is_cuda() && v.is_cuda() &&
                  decay.is_cuda() && beta_logits.is_cuda() &&
                  a_log.is_cuda() && dt_bias.is_cuda(),
              "gdp_prefill_fused_expand_l2norm_sm120: all inputs must be CUDA tensors");
  const int dev = q.get_device();
  TORCH_CHECK(k.get_device() == dev && v.get_device() == dev &&
                  decay.get_device() == dev && beta_logits.get_device() == dev &&
                  a_log.get_device() == dev && dt_bias.get_device() == dev,
              "gdp_prefill_fused_expand_l2norm_sm120: all inputs must be on the same CUDA device");
  const c10::cuda::CUDAGuard device_guard(dev);

  TORCH_CHECK(q.dim() == 3, "gdp_prefill: q must be 3D [T, Hk, Dk]");
  TORCH_CHECK(k.dim() == 4, "gdp_prefill: k must be 4D [T, Hk, NH, Dk]");
  TORCH_CHECK(v.dim() == 4, "gdp_prefill: v must be 4D [T, Hv, NH, Dv]");
  TORCH_CHECK(decay.dim() == 2, "gdp_prefill: decay must be 2D [T, Hv]");
  TORCH_CHECK(beta_logits.dim() == 3, "gdp_prefill: beta_logits must be 3D [T, Hv, NH]");
  TORCH_CHECK(a_log.dim() == 1, "gdp_prefill: a_log must be 1D [Hv]");
  TORCH_CHECK(dt_bias.dim() == 1, "gdp_prefill: dt_bias must be 1D [Hv]");

  const int64_t T = q.size(0);
  const int64_t Hk = q.size(1);
  const int64_t Dk = q.size(2);
  const int64_t NH = k.size(2);
  const int64_t Hv = v.size(1);
  const int64_t Dv = v.size(3);

  TORCH_CHECK(k.size(0) == T && k.size(1) == Hk && k.size(3) == Dk,
              "gdp_prefill: k shape mismatch, expected [", T, ", ", Hk, ", ", NH, ", ", Dk, "]");
  TORCH_CHECK(v.size(0) == T && v.size(2) == NH,
              "gdp_prefill: v shape mismatch, expected [", T, ", ", Hv, ", ", NH, ", ", Dv, "]");
  TORCH_CHECK(decay.size(0) == T && decay.size(1) == Hv,
              "gdp_prefill: decay shape mismatch, expected [", T, ", ", Hv, "]");
  TORCH_CHECK(beta_logits.size(0) == T && beta_logits.size(1) == Hv && beta_logits.size(2) == NH,
              "gdp_prefill: beta_logits shape mismatch, expected [", T, ", ", Hv, ", ", NH, "]");
  TORCH_CHECK(a_log.size(0) == Hv && dt_bias.size(0) == Hv,
              "gdp_prefill: a_log/dt_bias shape mismatch, expected [", Hv, "]");
  TORCH_CHECK(Hk > 0 && Hv > 0 && NH > 0 && Dk > 0 && Dv > 0,
              "gdp_prefill: Hk, Hv, NH, Dk, Dv must all be positive");

  TORCH_CHECK(q.scalar_type() == torch::kBFloat16 &&
                  k.scalar_type() == torch::kBFloat16 &&
                  v.scalar_type() == torch::kBFloat16,
              "gdp_prefill: q, k, v must be bfloat16");
  TORCH_CHECK(decay.scalar_type() == torch::kBFloat16 || decay.scalar_type() == torch::kFloat32,
              "gdp_prefill: decay must be bfloat16 or float32");
  TORCH_CHECK(beta_logits.scalar_type() == torch::kBFloat16 ||
                  beta_logits.scalar_type() == torch::kFloat32,
              "gdp_prefill: beta_logits must be bfloat16 or float32");
  TORCH_CHECK(a_log.scalar_type() == torch::kFloat32 &&
                  dt_bias.scalar_type() == torch::kFloat32,
              "gdp_prefill: a_log and dt_bias must be float32");

  const auto opts_bf16 = q.options().dtype(torch::kBFloat16);
  const auto opts_f32 = q.options().dtype(torch::kFloat32);
  const int64_t steps = T * NH;

  torch::Tensor out_q = compact_q ? torch::empty({T, Hk, Dk}, opts_bf16)
                                  : torch::empty({1, steps, Hk, Dk}, opts_bf16);
  torch::Tensor out_k = torch::empty({1, steps, Hk, Dk}, opts_bf16);
  torch::Tensor out_v = torch::empty({1, steps, Hv, Dv}, opts_bf16);
  torch::Tensor out_g = torch::empty({1, steps, Hv}, opts_f32);
  torch::Tensor out_beta = torch::empty({1, steps, Hv}, opts_f32);

  if (T == 0) {
    return std::make_tuple(out_q, out_k, out_v, out_g, out_beta);
  }

  const int64_t num_t_tiles = (T + kBlockT - 1) / kBlockT;
  const int64_t num_work = Hk * (1 + NH) + Hv * NH + 1;
  // Use (work_id, t_tile) grid for dim-contiguous layouts (dense DRAM writes & reads),
  // and (t_tile, work_id) grid for conv1d_transposed (st_t == 1) layouts (sequential channel reads).
  const bool work_major_grid =
      !(q.stride(0) == 1 && q.stride(2) != 1) && (num_t_tiles <= 65535);
  if (!work_major_grid) {
    TORCH_CHECK(num_work <= 65535,
                "gdp_prefill: num_work (", num_work, ") exceeds CUDA grid.y limit 65535");
  }

  GdpPrefillParams params{};
  params.q = reinterpret_cast<const __nv_bfloat16*>(q.data_ptr());
  params.k = reinterpret_cast<const __nv_bfloat16*>(k.data_ptr());
  params.v = reinterpret_cast<const __nv_bfloat16*>(v.data_ptr());
  params.decay = decay.data_ptr();
  params.beta_logits = beta_logits.data_ptr();
  params.a_log = a_log.data_ptr<float>();
  params.dt_bias = dt_bias.data_ptr<float>();

  params.out_q = reinterpret_cast<__nv_bfloat16*>(out_q.data_ptr());
  params.out_k = reinterpret_cast<__nv_bfloat16*>(out_k.data_ptr());
  params.out_v = reinterpret_cast<__nv_bfloat16*>(out_v.data_ptr());
  params.out_g = out_g.data_ptr<float>();
  params.out_beta = out_beta.data_ptr<float>();

  params.q_st_t = q.stride(0);
  params.q_st_h = q.stride(1);
  params.q_st_d = q.stride(2);
  params.k_st_t = k.stride(0);
  params.k_st_h = k.stride(1);
  params.k_st_u = k.stride(2);
  params.k_st_d = k.stride(3);
  params.v_st_t = v.stride(0);
  params.v_st_h = v.stride(1);
  params.v_st_u = v.stride(2);
  params.v_st_d = v.stride(3);
  params.d_st_t = decay.stride(0);
  params.d_st_h = decay.stride(1);
  params.b_st_t = beta_logits.stride(0);
  params.b_st_h = beta_logits.stride(1);
  params.b_st_u = beta_logits.stride(2);
  params.al_st = a_log.stride(0);
  params.db_st = dt_bias.stride(0);

  params.T = static_cast<int>(T);
  params.Hk = static_cast<int>(Hk);
  params.Hv = static_cast<int>(Hv);
  params.NH = static_cast<int>(NH);
  params.Dk = static_cast<int>(Dk);
  params.Dv = static_cast<int>(Dv);
  params.lower_bound = static_cast<float>(lower_bound);
  params.l2norm_eps = static_cast<float>(l2norm_eps);
  params.has_lower_bound = has_lower_bound;
  params.do_l2norm = do_l2norm;
  params.compact_q = compact_q;
  params.work_major_grid = work_major_grid;
  params.decay_is_f32 = (decay.scalar_type() == torch::kFloat32);
  params.beta_is_f32 = (beta_logits.scalar_type() == torch::kFloat32);

  const dim3 grid = work_major_grid
                        ? dim3(static_cast<unsigned int>(num_work),
                               static_cast<unsigned int>(num_t_tiles))
                        : dim3(static_cast<unsigned int>(num_t_tiles),
                               static_cast<unsigned int>(num_work));
  const cudaStream_t stream = c10::cuda::getCurrentCUDAStream(dev).stream();
  gdp_prefill_fused_expand_l2norm_kernel<<<grid, kThreads, 0, stream>>>(params);
  C10_CUDA_KERNEL_LAUNCH_CHECK();

  return std::make_tuple(out_q, out_k, out_v, out_g, out_beta);
}

// ============================================================================
// Wave B12 Track 5 Shared Device Helpers (Index, Slot, SM120 TC MMA / ldmatrix)
// ============================================================================

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
#define FLAN_GDP_HAS_MMA_BF16 1
#else
#define FLAN_GDP_HAS_MMA_BF16 0
#endif

__device__ __forceinline__ int64_t load_index_i32_or_i64(
    const void* __restrict__ base, int64_t off, bool is_i64) {
  if (is_i64) {
    return __ldg(reinterpret_cast<const int64_t*>(base) + off);
  }
  return static_cast<int64_t>(__ldg(reinterpret_cast<const int32_t*>(base) + off));
}

__device__ __forceinline__ bool is_valid_conv_slot(
    int64_t slot, int64_t num_cache_lines, int64_t pad_slot_id, int64_t null_block_id) {
  if (slot == pad_slot_id) return false;
  if (null_block_id >= 0 && slot == null_block_id) return false;
  return (slot >= 0 && slot < num_cache_lines);
}

// Upper-bound minus 1 on monotone query_start_loc[0..num_seqs]:
// returns largest s in [0, num_seqs - 1] with qsl[s] <= tok (automatically skips
// zero-length empty sequences where qsl[s] == qsl[s+1]).
__device__ __forceinline__ int find_seq_id(
    const void* __restrict__ qsl, bool qsl_is_i64, int num_seqs, int tok) {
  int lo = 0;
  int hi = num_seqs;
  while (lo + 1 < hi) {
    const int mid = (lo + hi) >> 1;
    if (load_index_i32_or_i64(qsl, mid, qsl_is_i64) <= static_cast<int64_t>(tok)) {
      lo = mid;
    } else {
      hi = mid;
    }
  }
  return lo;
}

__device__ __forceinline__ void ldmatrix_x4_b16_addr(
    uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3,
    uint32_t smem_addr) {
#if FLAN_GDP_HAS_MMA_BF16
  asm volatile(
      "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
      : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
      : "r"(smem_addr));
#else
  (void)smem_addr;
  r0 = r1 = r2 = r3 = 0u;
#endif
}

__device__ __forceinline__ void ldmatrix_x4_trans_b16_addr(
    uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3,
    uint32_t smem_addr) {
#if FLAN_GDP_HAS_MMA_BF16
  asm volatile(
      "ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];\n"
      : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
      : "r"(smem_addr));
#else
  (void)smem_addr;
  r0 = r1 = r2 = r3 = 0u;
#endif
}

__device__ __forceinline__ uint32_t smem_ptr_u32(const void* ptr) {
#if defined(__CUDA_ARCH__)
  return static_cast<uint32_t>(__cvta_generic_to_shared(ptr));
#else
  (void)ptr;
  return 0u;
#endif
}

__device__ __forceinline__ uint32_t load_bf16x2_guarded_step(
    const uint16_t* __restrict__ u16,
    int64_t& off,
    int64_t st_d,
    int col,
    int D_total) {
  const uint32_t lo = (col < D_total) ? static_cast<uint32_t>(__ldg(u16 + off)) : 0u;
  off += st_d;
  const uint32_t hi = (col + 1 < D_total) ? static_cast<uint32_t>(__ldg(u16 + off)) : 0u;
  off += st_d;
  return lo | (hi << 16);
}

__device__ __forceinline__ uint4 load_bf16x8_guarded(
    const __nv_bfloat16* __restrict__ row_ptr,
    int64_t st_d,
    int col_start,
    int D_total) {
  if (col_start >= D_total) {
    return make_uint4(0u, 0u, 0u, 0u);
  }
  const uint16_t* u16 = reinterpret_cast<const uint16_t*>(row_ptr);
  int64_t off = static_cast<int64_t>(col_start) * st_d;
  uint4 val;
  val.x = load_bf16x2_guarded_step(u16, off, st_d, col_start + 0, D_total);
  val.y = load_bf16x2_guarded_step(u16, off, st_d, col_start + 2, D_total);
  val.z = load_bf16x2_guarded_step(u16, off, st_d, col_start + 4, D_total);
  val.w = load_bf16x2_guarded_step(u16, off, st_d, col_start + 6, D_total);
  return val;
}

__device__ __forceinline__ void mma_m16n8k16_bf16(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1) {
#if FLAN_GDP_HAS_MMA_BF16
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
      "{%0, %1, %2, %3}, "
      "{%4, %5, %6, %7}, "
      "{%8, %9}, "
      "{%0, %1, %2, %3};\n"
      : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#else
  (void)d0; (void)d1; (void)d2; (void)d3;
  (void)a0; (void)a1; (void)a2; (void)a3; (void)b0; (void)b1;
#endif
}

// 4-lane x 4-word in-register transpose (4 SHFLs, zero SMEM):
//   Input : lane tid in [0..3] holds 4 bf16x2 words from 4 consecutive m16n8 tiles
//           (v0 -> cols 0..7[2*tid..2*tid+1], v1 -> cols 8..15, v2 -> 16..23, v3 -> 24..31).
//   Output: lane tid holds 8 contiguous BF16s (cols tid*8 .. tid*8+7) packed in uint4
//           ready for coalesced STG.128!
__device__ __forceinline__ uint4 pack_4x4_bf16x2_u4(
    uint32_t v0, uint32_t v1, uint32_t v2, uint32_t v3, int tid) {
  const uint32_t t0 = (tid & 1) ? v0 : v1;
  const uint32_t t1 = (tid & 1) ? v2 : v3;
  const uint32_t s0 = __shfl_xor_sync(0xFFFFFFFFu, t0, 1);
  const uint32_t s1 = __shfl_xor_sync(0xFFFFFFFFu, t1, 1);
  const uint32_t a0 = (tid & 1) ? s0 : v0;
  const uint32_t a1 = (tid & 1) ? v1 : s0;
  const uint32_t a2 = (tid & 1) ? s1 : v2;
  const uint32_t a3 = (tid & 1) ? v3 : s1;

  const uint32_t p0 = (tid & 2) ? a0 : a2;
  const uint32_t p1 = (tid & 2) ? a1 : a3;
  const uint32_t q0 = __shfl_xor_sync(0xFFFFFFFFu, p0, 2);
  const uint32_t q1 = __shfl_xor_sync(0xFFFFFFFFu, p1, 2);
  uint4 out;
  out.x = (tid & 2) ? q0 : a0;
  out.y = (tid & 2) ? q1 : a1;
  out.z = (tid & 2) ? a2 : q0;
  out.w = (tid & 2) ? a3 : q1;
  return out;
}

// ============================================================================
// Wave B12 Track 5A: Fused Causal Conv1d (K=4, SiLU, Varlen, conv_state update)
//                    + Householder Expand + Gates + Q/K L2-Norm + compact_q
// ============================================================================

static constexpr int kConvThreads = 64;  // 2 warps = 4 half-warps = 8 quarter-warps
static constexpr int kConvBlockT = 64;   // 16 tok/half-warp (Q/K), 8 tok/quarter-warp (V)

struct GdpConv1dExpandParams {
  const __nv_bfloat16* __restrict__ mixed_qkv;   // [T, C] BF16
  const void* __restrict__ conv_weight;          // [C, 4] BF16 or FP32
  const void* __restrict__ conv_bias;            // optional [C] BF16 or FP32
  __nv_bfloat16* __restrict__ conv_state;        // [num_cache_lines, C, state_len_cap>=3] BF16
  const void* __restrict__ qsl;                  // [num_seqs + 1] int32/int64
  const void* __restrict__ cache_indices;        // optional [num_seqs] int32/int64
  const uint8_t* __restrict__ has_initial_state; // optional [num_seqs] bool/uint8
  const void* __restrict__ decay;                // [T, Hv] BF16 or FP32
  const void* __restrict__ beta_logits;          // [T, Hv, NH] BF16 or FP32
  const float* __restrict__ a_log;               // [Hv] FP32
  const float* __restrict__ dt_bias;             // [Hv] FP32

  __nv_bfloat16* __restrict__ out_q;
  __nv_bfloat16* __restrict__ out_k;
  __nv_bfloat16* __restrict__ out_v;
  float* __restrict__ out_g;
  float* __restrict__ out_beta;

  int64_t x_st_t, x_st_c;
  int64_t w_st_c, w_st_k;
  int64_t b_bias_st;
  int64_t cs_st_seq, cs_st_c, cs_st_k;
  int64_t ci_st;
  int64_t his_st;
  int64_t d_st_t, d_st_h;
  int64_t b_st_t, b_st_h, b_st_u;
  int64_t al_st, db_st;

  int64_t num_cache_lines;
  int64_t pad_slot_id;
  int64_t null_block_id;

  int T;
  int C;
  int num_seqs;
  int Hk;
  int Hv;
  int NH;
  int Dk;
  int Dv;
  float lower_bound;
  float l2norm_eps;
  bool has_lower_bound;
  bool do_l2norm;
  bool compact_q;
  bool silu_activation;
  bool inline_update_state;
  bool skip_if_bos_zero;
  bool fast_u4_x;
  bool fast_u4_w;
  bool w_is_f32;
  bool bias_is_f32;
  bool qsl_is_i64;
  bool ci_is_i64;
  bool decay_is_f32;
  bool beta_is_f32;
};

__device__ __forceinline__ uint4 load_conv_state_8bf16(
    const __nv_bfloat16* __restrict__ cs_slot,
    int64_t cs_st_c,
    int64_t cs_st_k,
    int c0,
    int tap) {
  const __nv_bfloat16* base = cs_slot + static_cast<int64_t>(c0) * cs_st_c +
                              static_cast<int64_t>(tap) * cs_st_k;
  if (cs_st_c == 1 && ((reinterpret_cast<uintptr_t>(base) & 15u) == 0u)) {
    return __ldg(reinterpret_cast<const uint4*>(base));
  }
  const uint16_t* u16 = reinterpret_cast<const uint16_t*>(base);
  uint4 out;
  out.x = load_u16_pair(u16, 0, cs_st_c);
  out.y = load_u16_pair(u16, 2 * cs_st_c, 3 * cs_st_c);
  out.z = load_u16_pair(u16, 4 * cs_st_c, 5 * cs_st_c);
  out.w = load_u16_pair(u16, 6 * cs_st_c, 7 * cs_st_c);
  return out;
}

__device__ __forceinline__ void store_conv_state_8bf16(
    __nv_bfloat16* __restrict__ cs_slot,
    int64_t cs_st_c,
    int64_t cs_st_k,
    int c0,
    int tap,
    uint4 v) {
  __nv_bfloat16* base = cs_slot + static_cast<int64_t>(c0) * cs_st_c +
                        static_cast<int64_t>(tap) * cs_st_k;
  if (cs_st_c == 1 && ((reinterpret_cast<uintptr_t>(base) & 15u) == 0u)) {
    *reinterpret_cast<uint4*>(base) = v;
    return;
  }
  uint16_t* u16 = reinterpret_cast<uint16_t*>(base);
  u16[0 * cs_st_c] = static_cast<uint16_t>(v.x & 0xFFFFu);
  u16[1 * cs_st_c] = static_cast<uint16_t>(v.x >> 16);
  u16[2 * cs_st_c] = static_cast<uint16_t>(v.y & 0xFFFFu);
  u16[3 * cs_st_c] = static_cast<uint16_t>(v.y >> 16);
  u16[4 * cs_st_c] = static_cast<uint16_t>(v.z & 0xFFFFu);
  u16[5 * cs_st_c] = static_cast<uint16_t>(v.z >> 16);
  u16[6 * cs_st_c] = static_cast<uint16_t>(v.w & 0xFFFFu);
  u16[7 * cs_st_c] = static_cast<uint16_t>(v.w >> 16);
}

// Compute width-4 causal conv1d + optional bias + optional SiLU on a pair of BF16 channels.
// Accumulation order matches vLLM's `_causal_conv1d_fwd_kernel` bit-for-bit in FP32, then
// rounds to BF16 (matching the unfused BF16 mixed_qkv intermediate).
__device__ __forceinline__ uint32_t conv1d_k4_pair_u32(
    uint32_t s0_u, uint32_t s1_u, uint32_t s2_u, uint32_t x_u,
    uint4 wp,
    float b_e, float b_o,
    bool silu) {
  const float2 fs0 = __bfloat1622float2(u32_as_bf16x2(s0_u));
  const float2 fs1 = __bfloat1622float2(u32_as_bf16x2(s1_u));
  const float2 fs2 = __bfloat1622float2(u32_as_bf16x2(s2_u));
  const float2 fx  = __bfloat1622float2(u32_as_bf16x2(x_u));
  const float2 we01 = __bfloat1622float2(u32_as_bf16x2(wp.x));
  const float2 we23 = __bfloat1622float2(u32_as_bf16x2(wp.y));
  const float2 wo01 = __bfloat1622float2(u32_as_bf16x2(wp.z));
  const float2 wo23 = __bfloat1622float2(u32_as_bf16x2(wp.w));

  float ae = b_e;
  ae = fmaf(fs0.x, we01.x, ae);
  ae = fmaf(fs1.x, we01.y, ae);
  ae = fmaf(fs2.x, we23.x, ae);
  ae = fmaf(fx.x,  we23.y, ae);

  float ao = b_o;
  ao = fmaf(fs0.y, wo01.x, ao);
  ao = fmaf(fs1.y, wo01.y, ao);
  ao = fmaf(fs2.y, wo23.x, ao);
  ao = fmaf(fx.y,  wo23.y, ao);

  if (silu) {
    ae = ae / (1.0f + expf(-ae));
    ao = ao / (1.0f + expf(-ao));
  }
  return bf16x2_as_u32(__floats2bfloat162_rn(ae, ao));
}

__device__ __forceinline__ void load_conv_bias_8ch(
    const void* __restrict__ conv_bias,
    int64_t b_bias_st,
    bool bias_is_f32,
    int c0,
    float4& b_lo,
    float4& b_hi) {
  if (conv_bias == nullptr) {
    b_lo = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    b_hi = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    return;
  }
  b_lo.x = load_bf16_or_f32(conv_bias, static_cast<int64_t>(c0 + 0) * b_bias_st, bias_is_f32);
  b_lo.y = load_bf16_or_f32(conv_bias, static_cast<int64_t>(c0 + 1) * b_bias_st, bias_is_f32);
  b_lo.z = load_bf16_or_f32(conv_bias, static_cast<int64_t>(c0 + 2) * b_bias_st, bias_is_f32);
  b_lo.w = load_bf16_or_f32(conv_bias, static_cast<int64_t>(c0 + 3) * b_bias_st, bias_is_f32);
  b_hi.x = load_bf16_or_f32(conv_bias, static_cast<int64_t>(c0 + 4) * b_bias_st, bias_is_f32);
  b_hi.y = load_bf16_or_f32(conv_bias, static_cast<int64_t>(c0 + 5) * b_bias_st, bias_is_f32);
  b_hi.z = load_bf16_or_f32(conv_bias, static_cast<int64_t>(c0 + 6) * b_bias_st, bias_is_f32);
  b_hi.w = load_bf16_or_f32(conv_bias, static_cast<int64_t>(c0 + 7) * b_bias_st, bias_is_f32);
}

__device__ __forceinline__ uint4 conv1d_k4_8ch_u4(
    uint4 s0, uint4 s1, uint4 s2, uint4 x_cur,
    uint4 w01, uint4 w23, uint4 w45, uint4 w67,
    float4 b_lo, float4 b_hi,
    bool silu) {
  uint4 y;
  y.x = conv1d_k4_pair_u32(s0.x, s1.x, s2.x, x_cur.x, w01, b_lo.x, b_lo.y, silu);
  y.y = conv1d_k4_pair_u32(s0.y, s1.y, s2.y, x_cur.y, w23, b_lo.z, b_lo.w, silu);
  y.z = conv1d_k4_pair_u32(s0.z, s1.z, s2.z, x_cur.z, w45, b_hi.x, b_hi.y, silu);
  y.w = conv1d_k4_pair_u32(s0.w, s1.w, s2.w, x_cur.w, w67, b_hi.z, b_hi.w, silu);
  return y;
}

__device__ __forceinline__ float load_x_or_state_scalar(
    const GdpConv1dExpandParams& p,
    int c,
    int bos,
    int idx,
    const __nv_bfloat16* __restrict__ cs_slot,
    bool load_init) {
  if (idx >= 0) {
    return __bfloat162float(__ldg(
        p.mixed_qkv + static_cast<int64_t>(bos + idx) * p.x_st_t +
        static_cast<int64_t>(c) * p.x_st_c));
  }
  if (load_init) {
    return __bfloat162float(__ldg(
        cs_slot + static_cast<int64_t>(c) * p.cs_st_c +
        static_cast<int64_t>(3 + idx) * p.cs_st_k));
  }
  return 0.0f;
}

__device__ __forceinline__ __nv_bfloat16 conv1d_k4_scalar_bf16(
    const GdpConv1dExpandParams& p,
    int c,
    int bos,
    int rel_t,
    const __nv_bfloat16* __restrict__ cs_slot,
    bool load_init) {
  float acc = (p.conv_bias != nullptr)
                  ? load_bf16_or_f32(p.conv_bias, static_cast<int64_t>(c) * p.b_bias_st, p.bias_is_f32)
                  : 0.0f;
  const int64_t w_base = static_cast<int64_t>(c) * p.w_st_c;
  const float w0 = load_bf16_or_f32(p.conv_weight, w_base + 0 * p.w_st_k, p.w_is_f32);
  const float w1 = load_bf16_or_f32(p.conv_weight, w_base + 1 * p.w_st_k, p.w_is_f32);
  const float w2 = load_bf16_or_f32(p.conv_weight, w_base + 2 * p.w_st_k, p.w_is_f32);
  const float w3 = load_bf16_or_f32(p.conv_weight, w_base + 3 * p.w_st_k, p.w_is_f32);
  acc = fmaf(load_x_or_state_scalar(p, c, bos, rel_t - 3, cs_slot, load_init), w0, acc);
  acc = fmaf(load_x_or_state_scalar(p, c, bos, rel_t - 2, cs_slot, load_init), w1, acc);
  acc = fmaf(load_x_or_state_scalar(p, c, bos, rel_t - 1, cs_slot, load_init), w2, acc);
  acc = fmaf(load_x_or_state_scalar(p, c, bos, rel_t,     cs_slot, load_init), w3, acc);
  if (p.silu_activation) {
    acc = acc / (1.0f + expf(-acc));
  }
  return __float2bfloat16(acc);
}

__device__ __forceinline__ void get_conv_seq_info(
    const GdpConv1dExpandParams& p,
    int seq,
    int& bos,
    int& eos,
    int64_t& slot,
    bool& slot_valid,
    bool& load_init) {
  bos = static_cast<int>(load_index_i32_or_i64(p.qsl, seq, p.qsl_is_i64));
  eos = static_cast<int>(load_index_i32_or_i64(p.qsl, seq + 1, p.qsl_is_i64));
  slot = (p.cache_indices != nullptr)
             ? load_index_i32_or_i64(p.cache_indices, static_cast<int64_t>(seq) * p.ci_st, p.ci_is_i64)
             : static_cast<int64_t>(seq);
  slot_valid = is_valid_conv_slot(slot, p.num_cache_lines, p.pad_slot_id, p.null_block_id);
  load_init = slot_valid && (p.has_initial_state != nullptr) &&
              (__ldg(p.has_initial_state + static_cast<int64_t>(seq) * p.his_st) != 0);
}

__device__ __forceinline__ uint4 load_tap_u4(
    const GdpConv1dExpandParams& p,
    const __nv_bfloat16* __restrict__ cs_slot,
    bool load_init,
    int bos,
    int rel_idx,
    int c0) {
  if (rel_idx >= 0) {
    return __ldg(reinterpret_cast<const uint4*>(
        p.mixed_qkv + static_cast<int64_t>(bos + rel_idx) * p.x_st_t + c0));
  }
  if (load_init) {
    return load_conv_state_8bf16(cs_slot, p.cs_st_c, p.cs_st_k, c0, 3 + rel_idx);
  }
  return make_uint4(0u, 0u, 0u, 0u);
}

__device__ __forceinline__ void write_qk_zero_u4(
    const GdpConv1dExpandParams& p,
    bool is_q,
    int h,
    int u,
    int t,
    int half_lane) {
  const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);
  if (is_q) {
    if (p.compact_q) {
      __nv_bfloat16* dst = p.out_q + (static_cast<int64_t>(t) * p.Hk + h) * 128;
      reinterpret_cast<uint4*>(dst)[half_lane] = z4;
    } else {
      for (int uu = 0; uu < p.NH; ++uu) {
        __nv_bfloat16* dst = p.out_q + ((static_cast<int64_t>(t) * p.NH + uu) * p.Hk + h) * 128;
        reinterpret_cast<uint4*>(dst)[half_lane] = z4;
      }
    }
  } else {
    __nv_bfloat16* dst = p.out_k + ((static_cast<int64_t>(t) * p.NH + u) * p.Hk + h) * 128;
    reinterpret_cast<uint4*>(dst)[half_lane] = z4;
  }
}

__device__ __forceinline__ void write_qk_val_u4(
    const GdpConv1dExpandParams& p,
    bool is_q,
    int h,
    int u,
    int t,
    uint4 y_u4,
    int half_lane,
    unsigned half_mask) {
  if (is_q) {
    if (p.compact_q) {
      __nv_bfloat16* dst = p.out_q + (static_cast<int64_t>(t) * p.Hk + h) * 128;
      l2norm_and_store_dk128_u4(y_u4, dst, half_lane, half_mask, p.do_l2norm, p.l2norm_eps);
    } else {
      for (int uu = 0; uu < p.NH - 1; ++uu) {
        __nv_bfloat16* z = p.out_q + ((static_cast<int64_t>(t) * p.NH + uu) * p.Hk + h) * 128;
        reinterpret_cast<uint4*>(z)[half_lane] = make_uint4(0u, 0u, 0u, 0u);
      }
      __nv_bfloat16* dst = p.out_q + ((static_cast<int64_t>(t) * p.NH + (p.NH - 1)) * p.Hk + h) * 128;
      l2norm_and_store_dk128_u4(y_u4, dst, half_lane, half_mask, p.do_l2norm, p.l2norm_eps);
    }
  } else {
    __nv_bfloat16* dst = p.out_k + ((static_cast<int64_t>(t) * p.NH + u) * p.Hk + h) * 128;
    l2norm_and_store_dk128_u4(y_u4, dst, half_lane, half_mask, p.do_l2norm, p.l2norm_eps);
  }
}

// Inline single-sequence conv_state update for fast uint4 path (s0, s1, s2 already in regs).
__device__ __forceinline__ void inline_update_conv_state_u4(
    const GdpConv1dExpandParams& p,
    __nv_bfloat16* __restrict__ cs_slot,
    int c0,
    int bos,
    int eos,
    uint4 s1,
    uint4 s2) {
  const int seqlen = eos - bos;
  if (seqlen <= 0) return;
  uint4 ns0, ns1, ns2;
  if (seqlen >= 3) {
    ns0 = __ldg(reinterpret_cast<const uint4*>(p.mixed_qkv + static_cast<int64_t>(eos - 3) * p.x_st_t + c0));
    ns1 = __ldg(reinterpret_cast<const uint4*>(p.mixed_qkv + static_cast<int64_t>(eos - 2) * p.x_st_t + c0));
    ns2 = __ldg(reinterpret_cast<const uint4*>(p.mixed_qkv + static_cast<int64_t>(eos - 1) * p.x_st_t + c0));
  } else if (seqlen == 2) {
    ns0 = s2;
    ns1 = __ldg(reinterpret_cast<const uint4*>(p.mixed_qkv + static_cast<int64_t>(bos) * p.x_st_t + c0));
    ns2 = __ldg(reinterpret_cast<const uint4*>(p.mixed_qkv + static_cast<int64_t>(bos + 1) * p.x_st_t + c0));
  } else {
    ns0 = s1;
    ns1 = s2;
    ns2 = __ldg(reinterpret_cast<const uint4*>(p.mixed_qkv + static_cast<int64_t>(bos) * p.x_st_t + c0));
  }
  store_conv_state_8bf16(cs_slot, p.cs_st_c, p.cs_st_k, c0, 0, ns0);
  store_conv_state_8bf16(cs_slot, p.cs_st_c, p.cs_st_k, c0, 1, ns1);
  store_conv_state_8bf16(cs_slot, p.cs_st_c, p.cs_st_k, c0, 2, ns2);
}

// Inline single-sequence conv_state update for scalar fallback path (after token loop finishes).
__device__ __forceinline__ void inline_update_conv_state_scalar(
    const GdpConv1dExpandParams& p,
    __nv_bfloat16* __restrict__ cs_slot,
    bool load_init,
    int c_base,
    int D,
    int lane,
    int bos,
    int eos) {
  const int seqlen = eos - bos;
  if (seqlen <= 0) return;
  const __nv_bfloat16 zero_b = __float2bfloat16(0.0f);
  for (int d = lane; d < D; d += 32) {
    const int c = c_base + d;
    __nv_bfloat16* cs_c = cs_slot + static_cast<int64_t>(c) * p.cs_st_c;
    __nv_bfloat16 ns0, ns1, ns2;
    if (seqlen >= 3) {
      ns0 = __ldg(p.mixed_qkv + static_cast<int64_t>(eos - 3) * p.x_st_t + static_cast<int64_t>(c) * p.x_st_c);
      ns1 = __ldg(p.mixed_qkv + static_cast<int64_t>(eos - 2) * p.x_st_t + static_cast<int64_t>(c) * p.x_st_c);
      ns2 = __ldg(p.mixed_qkv + static_cast<int64_t>(eos - 1) * p.x_st_t + static_cast<int64_t>(c) * p.x_st_c);
    } else if (seqlen == 2) {
      ns0 = load_init ? __ldg(cs_c + 2 * p.cs_st_k) : zero_b;
      ns1 = __ldg(p.mixed_qkv + static_cast<int64_t>(bos) * p.x_st_t + static_cast<int64_t>(c) * p.x_st_c);
      ns2 = __ldg(p.mixed_qkv + static_cast<int64_t>(bos + 1) * p.x_st_t + static_cast<int64_t>(c) * p.x_st_c);
    } else {
      ns0 = load_init ? __ldg(cs_c + 1 * p.cs_st_k) : zero_b;
      ns1 = load_init ? __ldg(cs_c + 2 * p.cs_st_k) : zero_b;
      ns2 = __ldg(p.mixed_qkv + static_cast<int64_t>(bos) * p.x_st_t + static_cast<int64_t>(c) * p.x_st_c);
    }
    cs_c[0 * p.cs_st_k] = ns0;
    cs_c[1 * p.cs_st_k] = ns1;
    cs_c[2 * p.cs_st_k] = ns2;
  }
}

// ============================================================================
// Kernel 5A: Fused Causal Conv1d + Expand + Gates + Q/K L2-Norm
// Grid:  (num_work, cdiv(T, 64))
// Block: 64 (2 warps = 4 half-warps = 8 quarter-warps)
// SMEM:  2,048 B (static) -> 8 CTAs/SM (512 threads/SM, 128 reg/thread budget -> 0/0/0 spills!)
// ============================================================================
__global__ __launch_bounds__(kConvThreads, 8) void gdp_prefill_conv1d_expand_l2norm_kernel(
    const GdpConv1dExpandParams p) {
  __shared__ union {
    float fb[2][256];
    uint8_t tok_valid[kConvBlockT];
  } s_aux;

  const int work_id = static_cast<int>(blockIdx.x);
  const int t_tile = static_cast<int>(blockIdx.y);
  const int t0 = t_tile * kConvBlockT;
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;

  const int q_end = p.Hk;
  const int k_end = q_end + p.Hk * p.NH;
  const int v_end = k_end + p.Hv * p.NH;

  // --------------------------------------------------------------------------
  // Work Type 1 & 2: Q (work_id < q_end) and K (q_end <= work_id < k_end)
  // --------------------------------------------------------------------------
  if (work_id < k_end) {
    const bool is_q = (work_id < q_end);
    const int h = is_q ? work_id : ((work_id - q_end) / p.NH);
    const int u = is_q ? (p.NH - 1) : ((work_id - q_end) - h * p.NH);
    const int c_base = is_q ? (h * p.Dk) : (p.Hk * p.Dk + (h * p.NH + u) * p.Dk);

    if (p.Dk == 128 && p.fast_u4_x && p.fast_u4_w) {
      // Fast zero-SMEM, zero-syncthreads SM120 streaming path:
      // 4 half-warps x 16 tokens = 64 tokens; each lane owns 8 contiguous channels (uint4).
      const int half_lane = lane & 15;
      const int half_id = lane >> 4;
      const unsigned half_mask = (half_id == 0) ? 0x0000FFFFu : 0xFFFF0000u;
      const int hw_id = (warp << 1) + half_id;
      const int sub_t0 = t0 + (hw_id << 4);
      if (sub_t0 >= p.T) return;
      const int sub_t1 = (sub_t0 + 16 < p.T) ? (sub_t0 + 16) : p.T;
      const int c0 = c_base + (half_lane << 3);

      const __nv_bfloat16* w_bf16 = reinterpret_cast<const __nv_bfloat16*>(p.conv_weight);
      const uint4 w01 = __ldg(reinterpret_cast<const uint4*>(w_bf16 + static_cast<int64_t>(c0 + 0) * 4));
      const uint4 w23 = __ldg(reinterpret_cast<const uint4*>(w_bf16 + static_cast<int64_t>(c0 + 2) * 4));
      const uint4 w45 = __ldg(reinterpret_cast<const uint4*>(w_bf16 + static_cast<int64_t>(c0 + 4) * 4));
      const uint4 w67 = __ldg(reinterpret_cast<const uint4*>(w_bf16 + static_cast<int64_t>(c0 + 6) * 4));
      float4 b_lo, b_hi;
      load_conv_bias_8ch(p.conv_bias, p.b_bias_st, p.bias_is_f32, c0, b_lo, b_hi);

      int seq = find_seq_id(p.qsl, p.qsl_is_i64, p.num_seqs, sub_t0);
      int bos = 0, eos = 0;
      int64_t slot = -1;
      bool slot_valid = false, load_init = false;
      get_conv_seq_info(p, seq, bos, eos, slot, slot_valid, load_init);

      const bool single_seq = (sub_t0 >= bos) && (sub_t1 <= eos);
      if (single_seq) {
        if (!slot_valid) {
          for (int t = sub_t0; t < sub_t1; ++t) {
            write_qk_zero_u4(p, is_q, h, u, t, half_lane);
          }
          return;
        }
        __nv_bfloat16* cs_slot = p.conv_state + slot * p.cs_st_seq;
        const int rel0 = sub_t0 - bos;
        uint4 s0 = load_tap_u4(p, cs_slot, load_init, bos, rel0 - 3, c0);
        uint4 s1 = load_tap_u4(p, cs_slot, load_init, bos, rel0 - 2, c0);
        uint4 s2 = load_tap_u4(p, cs_slot, load_init, bos, rel0 - 1, c0);
        if (p.inline_update_state && sub_t0 == 0 && bos == 0) {
          inline_update_conv_state_u4(p, cs_slot, c0, bos, eos, s1, s2);
        }
        #pragma unroll 1
        for (int t = sub_t0; t < sub_t1; ++t) {
          const uint4 x_cur = __ldg(reinterpret_cast<const uint4*>(
              p.mixed_qkv + static_cast<int64_t>(t) * p.x_st_t + c0));
          const uint4 y_u4 = conv1d_k4_8ch_u4(
              s0, s1, s2, x_cur, w01, w23, w45, w67, b_lo, b_hi, p.silu_activation);
          s0 = s1;
          s1 = s2;
          s2 = x_cur;
          write_qk_val_u4(p, is_q, h, u, t, y_u4, half_lane, half_mask);
        }
      } else {
        // Multi-seq boundary or trailing-padding sub-tile
        uint4 s0 = make_uint4(0u, 0u, 0u, 0u);
        uint4 s1 = make_uint4(0u, 0u, 0u, 0u);
        uint4 s2 = make_uint4(0u, 0u, 0u, 0u);
        bool state_loaded = false;
        #pragma unroll 1
        for (int t = sub_t0; t < sub_t1; ++t) {
          while (t >= eos && seq + 1 < p.num_seqs) {
            ++seq;
            get_conv_seq_info(p, seq, bos, eos, slot, slot_valid, load_init);
            state_loaded = false;
          }
          if (t < bos || t >= eos || !slot_valid) {
            write_qk_zero_u4(p, is_q, h, u, t, half_lane);
            state_loaded = false;
            continue;
          }
          if (!state_loaded) {
            __nv_bfloat16* cs_slot = p.conv_state + slot * p.cs_st_seq;
            const int rel = t - bos;
            s0 = load_tap_u4(p, cs_slot, load_init, bos, rel - 3, c0);
            s1 = load_tap_u4(p, cs_slot, load_init, bos, rel - 2, c0);
            s2 = load_tap_u4(p, cs_slot, load_init, bos, rel - 1, c0);
            if (p.inline_update_state && t == 0 && bos == 0) {
              inline_update_conv_state_u4(p, cs_slot, c0, bos, eos, s1, s2);
            }
            state_loaded = true;
          }
          const uint4 x_cur = __ldg(reinterpret_cast<const uint4*>(
              p.mixed_qkv + static_cast<int64_t>(t) * p.x_st_t + c0));
          const uint4 y_u4 = conv1d_k4_8ch_u4(
              s0, s1, s2, x_cur, w01, w23, w45, w67, b_lo, b_hi, p.silu_activation);
          s0 = s1;
          s1 = s2;
          s2 = x_cur;
          write_qk_val_u4(p, is_q, h, u, t, y_u4, half_lane, half_mask);
        }
      }
      return;
    }

    // General Q/K fallback: arbitrary Dk, strides, alignment, FP32 weights/bias.
    // 2 warps x 32 consecutive tokens = 64 tokens.
    const int sub_t0 = t0 + (warp << 5);
    if (sub_t0 >= p.T) return;
    const int sub_t1 = (sub_t0 + 32 < p.T) ? (sub_t0 + 32) : p.T;
    const __nv_bfloat16 zero_b = __float2bfloat16(0.0f);

    int seq = find_seq_id(p.qsl, p.qsl_is_i64, p.num_seqs, sub_t0);
    int bos = 0, eos = 0;
    int64_t slot = -1;
    bool slot_valid = false, load_init = false;
    get_conv_seq_info(p, seq, bos, eos, slot, slot_valid, load_init);
    const int init_bos = bos, init_eos = eos;
    const int64_t init_slot = slot;
    const bool init_slot_valid = slot_valid, init_load = load_init;

    #pragma unroll 1
    for (int t = sub_t0; t < sub_t1; ++t) {
      while (t >= eos && seq + 1 < p.num_seqs) {
        ++seq;
        get_conv_seq_info(p, seq, bos, eos, slot, slot_valid, load_init);
      }
      if (t < bos || t >= eos || !slot_valid) {
        if (is_q) {
          if (p.compact_q) {
            __nv_bfloat16* dst = p.out_q + (static_cast<int64_t>(t) * p.Hk + h) * p.Dk;
            for (int d = lane; d < p.Dk; d += 32) dst[d] = zero_b;
          } else {
            for (int uu = 0; uu < p.NH; ++uu) {
              __nv_bfloat16* dst = p.out_q + ((static_cast<int64_t>(t) * p.NH + uu) * p.Hk + h) * p.Dk;
              for (int d = lane; d < p.Dk; d += 32) dst[d] = zero_b;
            }
          }
        } else {
          __nv_bfloat16* dst = p.out_k + ((static_cast<int64_t>(t) * p.NH + u) * p.Hk + h) * p.Dk;
          for (int d = lane; d < p.Dk; d += 32) dst[d] = zero_b;
        }
        continue;
      }
      if (is_q && !p.compact_q) {
        for (int uu = 0; uu < p.NH - 1; ++uu) {
          __nv_bfloat16* z = p.out_q + ((static_cast<int64_t>(t) * p.NH + uu) * p.Hk + h) * p.Dk;
          for (int d = lane; d < p.Dk; d += 32) z[d] = zero_b;
        }
      }
      __nv_bfloat16* dst = is_q
          ? (p.compact_q
                 ? (p.out_q + (static_cast<int64_t>(t) * p.Hk + h) * p.Dk)
                 : (p.out_q + ((static_cast<int64_t>(t) * p.NH + (p.NH - 1)) * p.Hk + h) * p.Dk))
          : (p.out_k + ((static_cast<int64_t>(t) * p.NH + u) * p.Hk + h) * p.Dk);
      const __nv_bfloat16* cs_slot = p.conv_state + slot * p.cs_st_seq;
      const int rel = t - bos;

      if (!p.do_l2norm) {
        for (int d = lane; d < p.Dk; d += 32) {
          dst[d] = conv1d_k4_scalar_bf16(p, c_base + d, bos, rel, cs_slot, load_init);
        }
      } else {
        float sq = 0.0f;
        for (int d = lane; d < p.Dk; d += 32) {
          const __nv_bfloat16 yb = conv1d_k4_scalar_bf16(p, c_base + d, bos, rel, cs_slot, load_init);
          const float yf = __bfloat162float(yb);
          if (p.Dk <= 256) s_aux.fb[warp][d] = yf;
          sq += yf * yf;
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
          sq += __shfl_xor_sync(0xFFFFFFFFu, sq, off);
        }
        const float inv_norm = 1.0f / sqrtf(sq + p.l2norm_eps);
        for (int d = lane; d < p.Dk; d += 32) {
          const float yf = (p.Dk <= 256)
                               ? s_aux.fb[warp][d]
                               : __bfloat162float(conv1d_k4_scalar_bf16(p, c_base + d, bos, rel, cs_slot, load_init));
          dst[d] = __float2bfloat16(yf * inv_norm);
        }
      }
    }
    if (p.inline_update_state && sub_t0 == 0 && init_bos == 0 && init_slot_valid) {
      inline_update_conv_state_scalar(
          p, p.conv_state + init_slot * p.cs_st_seq, init_load,
          c_base, p.Dk, lane, init_bos, init_eos);
    }
    return;
  }

  // --------------------------------------------------------------------------
  // Work Type 3: V (k_end <= work_id < v_end)
  // --------------------------------------------------------------------------
  if (work_id < v_end) {
    const int v_id = work_id - k_end;
    const int h = v_id / p.NH;
    const int u = v_id - h * p.NH;
    const int c_base = p.Hk * p.Dk * (1 + p.NH) + (h * p.NH + u) * p.Dv;

    if (p.Dv == 64 && p.fast_u4_x && p.fast_u4_w) {
      // Fast zero-SMEM, zero-syncthreads SM120 streaming path:
      // 8 quarter-warps x 8 tokens = 64 tokens; each lane owns 8 contiguous channels (uint4).
      const int q_lane = lane & 7;
      const int q_id = lane >> 3;
      const int qw_id = (warp << 2) + q_id;
      const int sub_t0 = t0 + (qw_id << 3);
      if (sub_t0 >= p.T) return;
      const int sub_t1 = (sub_t0 + 8 < p.T) ? (sub_t0 + 8) : p.T;
      const int c0 = c_base + (q_lane << 3);

      const __nv_bfloat16* w_bf16 = reinterpret_cast<const __nv_bfloat16*>(p.conv_weight);
      const uint4 w01 = __ldg(reinterpret_cast<const uint4*>(w_bf16 + static_cast<int64_t>(c0 + 0) * 4));
      const uint4 w23 = __ldg(reinterpret_cast<const uint4*>(w_bf16 + static_cast<int64_t>(c0 + 2) * 4));
      const uint4 w45 = __ldg(reinterpret_cast<const uint4*>(w_bf16 + static_cast<int64_t>(c0 + 4) * 4));
      const uint4 w67 = __ldg(reinterpret_cast<const uint4*>(w_bf16 + static_cast<int64_t>(c0 + 6) * 4));
      float4 b_lo, b_hi;
      load_conv_bias_8ch(p.conv_bias, p.b_bias_st, p.bias_is_f32, c0, b_lo, b_hi);

      int seq = find_seq_id(p.qsl, p.qsl_is_i64, p.num_seqs, sub_t0);
      int bos = 0, eos = 0;
      int64_t slot = -1;
      bool slot_valid = false, load_init = false;
      get_conv_seq_info(p, seq, bos, eos, slot, slot_valid, load_init);

      const bool single_seq = (sub_t0 >= bos) && (sub_t1 <= eos);
      if (single_seq) {
        if (!slot_valid) {
          for (int t = sub_t0; t < sub_t1; ++t) {
            uint4* dst = reinterpret_cast<uint4*>(
                p.out_v + ((static_cast<int64_t>(t) * p.NH + u) * p.Hv + h) * 64);
            dst[q_lane] = make_uint4(0u, 0u, 0u, 0u);
          }
          return;
        }
        __nv_bfloat16* cs_slot = p.conv_state + slot * p.cs_st_seq;
        const int rel0 = sub_t0 - bos;
        uint4 s0 = load_tap_u4(p, cs_slot, load_init, bos, rel0 - 3, c0);
        uint4 s1 = load_tap_u4(p, cs_slot, load_init, bos, rel0 - 2, c0);
        uint4 s2 = load_tap_u4(p, cs_slot, load_init, bos, rel0 - 1, c0);
        if (p.inline_update_state && sub_t0 == 0 && bos == 0) {
          inline_update_conv_state_u4(p, cs_slot, c0, bos, eos, s1, s2);
        }
        #pragma unroll 1
        for (int t = sub_t0; t < sub_t1; ++t) {
          const uint4 x_cur = __ldg(reinterpret_cast<const uint4*>(
              p.mixed_qkv + static_cast<int64_t>(t) * p.x_st_t + c0));
          const uint4 y_u4 = conv1d_k4_8ch_u4(
              s0, s1, s2, x_cur, w01, w23, w45, w67, b_lo, b_hi, p.silu_activation);
          s0 = s1;
          s1 = s2;
          s2 = x_cur;
          uint4* dst = reinterpret_cast<uint4*>(
              p.out_v + ((static_cast<int64_t>(t) * p.NH + u) * p.Hv + h) * 64);
          dst[q_lane] = y_u4;
        }
      } else {
        uint4 s0 = make_uint4(0u, 0u, 0u, 0u);
        uint4 s1 = make_uint4(0u, 0u, 0u, 0u);
        uint4 s2 = make_uint4(0u, 0u, 0u, 0u);
        bool state_loaded = false;
        #pragma unroll 1
        for (int t = sub_t0; t < sub_t1; ++t) {
          while (t >= eos && seq + 1 < p.num_seqs) {
            ++seq;
            get_conv_seq_info(p, seq, bos, eos, slot, slot_valid, load_init);
            state_loaded = false;
          }
          uint4* dst = reinterpret_cast<uint4*>(
              p.out_v + ((static_cast<int64_t>(t) * p.NH + u) * p.Hv + h) * 64);
          if (t < bos || t >= eos || !slot_valid) {
            dst[q_lane] = make_uint4(0u, 0u, 0u, 0u);
            state_loaded = false;
            continue;
          }
          if (!state_loaded) {
            __nv_bfloat16* cs_slot = p.conv_state + slot * p.cs_st_seq;
            const int rel = t - bos;
            s0 = load_tap_u4(p, cs_slot, load_init, bos, rel - 3, c0);
            s1 = load_tap_u4(p, cs_slot, load_init, bos, rel - 2, c0);
            s2 = load_tap_u4(p, cs_slot, load_init, bos, rel - 1, c0);
            if (p.inline_update_state && t == 0 && bos == 0) {
              inline_update_conv_state_u4(p, cs_slot, c0, bos, eos, s1, s2);
            }
            state_loaded = true;
          }
          const uint4 x_cur = __ldg(reinterpret_cast<const uint4*>(
              p.mixed_qkv + static_cast<int64_t>(t) * p.x_st_t + c0));
          const uint4 y_u4 = conv1d_k4_8ch_u4(
              s0, s1, s2, x_cur, w01, w23, w45, w67, b_lo, b_hi, p.silu_activation);
          s0 = s1;
          s1 = s2;
          s2 = x_cur;
          dst[q_lane] = y_u4;
        }
      }
      return;
    }

    // General V fallback
    const int sub_t0 = t0 + (warp << 5);
    if (sub_t0 >= p.T) return;
    const int sub_t1 = (sub_t0 + 32 < p.T) ? (sub_t0 + 32) : p.T;
    const __nv_bfloat16 zero_b = __float2bfloat16(0.0f);

    int seq = find_seq_id(p.qsl, p.qsl_is_i64, p.num_seqs, sub_t0);
    int bos = 0, eos = 0;
    int64_t slot = -1;
    bool slot_valid = false, load_init = false;
    get_conv_seq_info(p, seq, bos, eos, slot, slot_valid, load_init);
    const int init_bos = bos, init_eos = eos;
    const int64_t init_slot = slot;
    const bool init_slot_valid = slot_valid, init_load = load_init;

    #pragma unroll 1
    for (int t = sub_t0; t < sub_t1; ++t) {
      while (t >= eos && seq + 1 < p.num_seqs) {
        ++seq;
        get_conv_seq_info(p, seq, bos, eos, slot, slot_valid, load_init);
      }
      __nv_bfloat16* dst = p.out_v + ((static_cast<int64_t>(t) * p.NH + u) * p.Hv + h) * p.Dv;
      if (t < bos || t >= eos || !slot_valid) {
        for (int d = lane; d < p.Dv; d += 32) dst[d] = zero_b;
        continue;
      }
      const __nv_bfloat16* cs_slot = p.conv_state + slot * p.cs_st_seq;
      const int rel = t - bos;
      for (int d = lane; d < p.Dv; d += 32) {
        dst[d] = conv1d_k4_scalar_bf16(p, c_base + d, bos, rel, cs_slot, load_init);
      }
    }
    if (p.inline_update_state && sub_t0 == 0 && init_bos == 0 && init_slot_valid) {
      inline_update_conv_state_scalar(
          p, p.conv_state + init_slot * p.cs_st_seq, init_load,
          c_base, p.Dv, lane, init_bos, init_eos);
    }
    return;
  }

  // --------------------------------------------------------------------------
  // Work Type 4: Gates -> out_g [1, T*NH, Hv] FP32 & out_beta [1, T*NH, Hv] FP32
  // --------------------------------------------------------------------------
  const int n_tok = (p.T - t0 < kConvBlockT) ? (p.T - t0) : kConvBlockT;
  if (tid < n_tok) {
    const int t = t0 + tid;
    const int seq = find_seq_id(p.qsl, p.qsl_is_i64, p.num_seqs, t);
    int bos = 0, eos = 0;
    int64_t slot = -1;
    bool slot_valid = false, load_init = false;
    get_conv_seq_info(p, seq, bos, eos, slot, slot_valid, load_init);
    s_aux.tok_valid[tid] = (t >= bos && t < eos && slot_valid) ? 1u : 0u;
  }
  __syncthreads();

  const int total_elems = n_tok * p.NH * p.Hv;
  const int64_t out_base = static_cast<int64_t>(t0) * p.NH * p.Hv;
  for (int idx = tid; idx < total_elems; idx += kConvThreads) {
    const int step = idx / p.Hv;
    const int h = idx - step * p.Hv;
    const int tl = step / p.NH;
    const int u = step - tl * p.NH;
    const int t = t0 + tl;
    const int64_t out_idx = out_base + idx;

    if (s_aux.tok_valid[tl] == 0u) {
      p.out_beta[out_idx] = 0.0f;
      p.out_g[out_idx] = 0.0f;
      continue;
    }

    const int64_t b_off = static_cast<int64_t>(t) * p.b_st_t
                        + static_cast<int64_t>(h) * p.b_st_h
                        + static_cast<int64_t>(u) * p.b_st_u;
    const float b_val = load_bf16_or_f32(p.beta_logits, b_off, p.beta_is_f32);
    p.out_beta[out_idx] = 1.0f / (1.0f + expf(-b_val));

    if (u == 0) {
      const int64_t d_off = static_cast<int64_t>(t) * p.d_st_t
                          + static_cast<int64_t>(h) * p.d_st_h;
      const float d_val = load_bf16_or_f32(p.decay, d_off, p.decay_is_f32);
      const float al = __ldg(p.a_log + static_cast<int64_t>(h) * p.al_st);
      const float db = __ldg(p.dt_bias + static_cast<int64_t>(h) * p.db_st);
      const float x = d_val + db;
      const float sp = (x > 20.0f) ? x : log1pf(expf(x));
      float lg = -expf(al) * sp;
      if (p.has_lower_bound && lg < p.lower_bound) {
        lg = p.lower_bound;
      }
      p.out_g[out_idx] = lg;
    } else {
      p.out_g[out_idx] = 0.0f;
    }
  }
}

// Race-free conv_state updater (multi-seq batches AND single-seq leading-padding bos > 0).
// When skip_if_bos_zero is true (num_seqs == 1) and bos == 0, Launch 1 already updated
// conv_state inline, so every thread exits immediately in <1 us without writing conv_state.
// Reads all old taps into registers before writing new taps -> safe for seqlen < 3.
__global__ __launch_bounds__(256, 4) void gdp_prefill_update_conv_state_kernel(
    const GdpConv1dExpandParams p) {
  const int c = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
  const int seq = static_cast<int>(blockIdx.y);
  if (c >= p.C || seq >= p.num_seqs) return;

  const int bos = static_cast<int>(load_index_i32_or_i64(p.qsl, seq, p.qsl_is_i64));
  if (p.skip_if_bos_zero && bos == 0) return;
  const int eos = static_cast<int>(load_index_i32_or_i64(p.qsl, seq + 1, p.qsl_is_i64));
  const int seqlen = eos - bos;
  if (seqlen <= 0) return;

  const int64_t slot = (p.cache_indices != nullptr)
                           ? load_index_i32_or_i64(p.cache_indices, static_cast<int64_t>(seq) * p.ci_st, p.ci_is_i64)
                           : static_cast<int64_t>(seq);
  if (!is_valid_conv_slot(slot, p.num_cache_lines, p.pad_slot_id, p.null_block_id)) {
    return;
  }
  const bool load_init = (p.has_initial_state != nullptr) &&
                         (__ldg(p.has_initial_state + static_cast<int64_t>(seq) * p.his_st) != 0);

  __nv_bfloat16* cs_c = p.conv_state + slot * p.cs_st_seq + static_cast<int64_t>(c) * p.cs_st_c;
  const __nv_bfloat16 zero_b = __float2bfloat16(0.0f);
  __nv_bfloat16 ns0, ns1, ns2;
  if (seqlen >= 3) {
    ns0 = __ldg(p.mixed_qkv + static_cast<int64_t>(eos - 3) * p.x_st_t + static_cast<int64_t>(c) * p.x_st_c);
    ns1 = __ldg(p.mixed_qkv + static_cast<int64_t>(eos - 2) * p.x_st_t + static_cast<int64_t>(c) * p.x_st_c);
    ns2 = __ldg(p.mixed_qkv + static_cast<int64_t>(eos - 1) * p.x_st_t + static_cast<int64_t>(c) * p.x_st_c);
  } else if (seqlen == 2) {
    ns0 = load_init ? __ldg(cs_c + 2 * p.cs_st_k) : zero_b;
    ns1 = __ldg(p.mixed_qkv + static_cast<int64_t>(bos) * p.x_st_t + static_cast<int64_t>(c) * p.x_st_c);
    ns2 = __ldg(p.mixed_qkv + static_cast<int64_t>(bos + 1) * p.x_st_t + static_cast<int64_t>(c) * p.x_st_c);
  } else {
    ns0 = load_init ? __ldg(cs_c + 1 * p.cs_st_k) : zero_b;
    ns1 = load_init ? __ldg(cs_c + 2 * p.cs_st_k) : zero_b;
    ns2 = __ldg(p.mixed_qkv + static_cast<int64_t>(bos) * p.x_st_t + static_cast<int64_t>(c) * p.x_st_c);
  }
  cs_c[0 * p.cs_st_k] = ns0;
  cs_c[1 * p.cs_st_k] = ns1;
  cs_c[2 * p.cs_st_k] = ns2;
}

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor>
gdp_prefill_conv1d_expand_l2norm_sm120(
    const torch::Tensor& mixed_qkv,
    const torch::Tensor& conv_weight,
    const c10::optional<torch::Tensor>& conv_bias,
    torch::Tensor& conv_state,
    const torch::Tensor& query_start_loc,
    const c10::optional<torch::Tensor>& cache_indices,
    const c10::optional<torch::Tensor>& has_initial_state,
    const torch::Tensor& decay,
    const torch::Tensor& beta_logits,
    const torch::Tensor& a_log,
    const torch::Tensor& dt_bias,
    int64_t num_k_heads,
    int64_t num_v_heads,
    int64_t head_k_dim,
    int64_t head_v_dim,
    int64_t num_householder,
    double lower_bound,
    bool has_lower_bound,
    double l2norm_eps,
    bool do_l2norm,
    bool compact_q,
    bool silu_activation,
    int64_t pad_slot_id,
    int64_t null_block_id) {
  TORCH_CHECK(mixed_qkv.defined() && conv_weight.defined() && conv_state.defined() &&
                  query_start_loc.defined() && decay.defined() && beta_logits.defined() &&
                  a_log.defined() && dt_bias.defined(),
              "gdp_prefill_conv1d_expand_l2norm_sm120: all required tensors must be defined");
  TORCH_CHECK(mixed_qkv.is_cuda() && conv_weight.is_cuda() && conv_state.is_cuda() &&
                  query_start_loc.is_cuda() && decay.is_cuda() && beta_logits.is_cuda() &&
                  a_log.is_cuda() && dt_bias.is_cuda(),
              "gdp_prefill_conv1d_expand_l2norm_sm120: all required tensors must be CUDA");
  const int dev = mixed_qkv.get_device();
  TORCH_CHECK(conv_weight.get_device() == dev && conv_state.get_device() == dev &&
                  query_start_loc.get_device() == dev && decay.get_device() == dev &&
                  beta_logits.get_device() == dev && a_log.get_device() == dev &&
                  dt_bias.get_device() == dev,
              "gdp_prefill_conv1d_expand_l2norm_sm120: all tensors must be on the same CUDA device");
  const c10::cuda::CUDAGuard device_guard(dev);

  TORCH_CHECK(mixed_qkv.dim() == 2, "gdp_prefill_conv1d: mixed_qkv must be 2D [T, C]");
  TORCH_CHECK(conv_weight.dim() == 2 && conv_weight.size(1) == 4,
              "gdp_prefill_conv1d: conv_weight must be 2D [C, 4]");
  TORCH_CHECK(conv_state.dim() == 3 && conv_state.size(2) >= 3,
              "gdp_prefill_conv1d: conv_state must be 3D [num_cache_lines, C, state_len>=3]");
  TORCH_CHECK(query_start_loc.dim() == 1 && query_start_loc.size(0) >= 1,
              "gdp_prefill_conv1d: query_start_loc must be 1D [num_seqs + 1]");
  TORCH_CHECK(query_start_loc.is_contiguous(),
              "gdp_prefill_conv1d: query_start_loc must be contiguous");
  TORCH_CHECK(decay.dim() == 2, "gdp_prefill_conv1d: decay must be 2D [T, Hv]");
  TORCH_CHECK(a_log.dim() == 1 && dt_bias.dim() == 1,
              "gdp_prefill_conv1d: a_log and dt_bias must be 1D [Hv]");
  TORCH_CHECK(num_k_heads > 0 && num_v_heads > 0 && head_k_dim > 0 &&
                  head_v_dim > 0 && num_householder > 0,
              "gdp_prefill_conv1d: head dims and NH must be positive");

  const int64_t T = mixed_qkv.size(0);
  const int64_t C = mixed_qkv.size(1);
  const int64_t expected_C =
      num_k_heads * head_k_dim * (1 + num_householder) +
      num_v_heads * num_householder * head_v_dim;
  TORCH_CHECK(C == expected_C,
              "gdp_prefill_conv1d: mixed_qkv C=", C, " != expected ", expected_C);
  TORCH_CHECK(conv_weight.size(0) == C,
              "gdp_prefill_conv1d: conv_weight.size(0)=", conv_weight.size(0), " != C=", C);
  TORCH_CHECK(conv_state.size(1) == C,
              "gdp_prefill_conv1d: conv_state.size(1)=", conv_state.size(1), " != C=", C);
  TORCH_CHECK(decay.size(0) == T && decay.size(1) == num_v_heads,
              "gdp_prefill_conv1d: decay shape mismatch");
  TORCH_CHECK(a_log.size(0) == num_v_heads && dt_bias.size(0) == num_v_heads,
              "gdp_prefill_conv1d: a_log/dt_bias shape mismatch");

  // Accept beta_logits as 3D [T, Hv, NH] or 2D [T, Hv*NH] (with unit last stride).
  int64_t b_st_t = 0, b_st_h = 0, b_st_u = 0;
  if (beta_logits.dim() == 3) {
    TORCH_CHECK(beta_logits.size(0) == T && beta_logits.size(1) == num_v_heads &&
                    beta_logits.size(2) == num_householder,
                "gdp_prefill_conv1d: beta_logits 3D shape mismatch");
    b_st_t = beta_logits.stride(0);
    b_st_h = beta_logits.stride(1);
    b_st_u = beta_logits.stride(2);
  } else {
    TORCH_CHECK(beta_logits.dim() == 2 && beta_logits.size(0) == T &&
                    beta_logits.size(1) == num_v_heads * num_householder,
                "gdp_prefill_conv1d: beta_logits must be [T, Hv, NH] or [T, Hv*NH]");
    b_st_t = beta_logits.stride(0);
    b_st_u = beta_logits.stride(1);
    b_st_h = num_householder * b_st_u;
  }

  TORCH_CHECK(mixed_qkv.scalar_type() == torch::kBFloat16 &&
                  conv_state.scalar_type() == torch::kBFloat16,
              "gdp_prefill_conv1d: mixed_qkv and conv_state must be bfloat16");
  TORCH_CHECK(conv_weight.scalar_type() == torch::kBFloat16 ||
                  conv_weight.scalar_type() == torch::kFloat32,
              "gdp_prefill_conv1d: conv_weight must be bfloat16 or float32");
  TORCH_CHECK(query_start_loc.scalar_type() == torch::kInt32 ||
                  query_start_loc.scalar_type() == torch::kInt64,
              "gdp_prefill_conv1d: query_start_loc must be int32 or int64");
  TORCH_CHECK(decay.scalar_type() == torch::kBFloat16 || decay.scalar_type() == torch::kFloat32,
              "gdp_prefill_conv1d: decay must be bfloat16 or float32");
  TORCH_CHECK(beta_logits.scalar_type() == torch::kBFloat16 ||
                  beta_logits.scalar_type() == torch::kFloat32,
              "gdp_prefill_conv1d: beta_logits must be bfloat16 or float32");
  TORCH_CHECK(a_log.scalar_type() == torch::kFloat32 && dt_bias.scalar_type() == torch::kFloat32,
              "gdp_prefill_conv1d: a_log and dt_bias must be float32");

  const int64_t num_seqs = query_start_loc.size(0) - 1;
  if (conv_bias.has_value()) {
    const auto& cb = *conv_bias;
    TORCH_CHECK(cb.is_cuda() && cb.get_device() == dev && cb.dim() == 1 && cb.size(0) == C,
                "gdp_prefill_conv1d: conv_bias must be 1D CUDA [C]");
    TORCH_CHECK(cb.scalar_type() == torch::kBFloat16 || cb.scalar_type() == torch::kFloat32,
                "gdp_prefill_conv1d: conv_bias must be bfloat16 or float32");
  }
  if (cache_indices.has_value()) {
    const auto& ci = *cache_indices;
    TORCH_CHECK(ci.is_cuda() && ci.get_device() == dev && ci.dim() == 1 && ci.size(0) == num_seqs,
                "gdp_prefill_conv1d: cache_indices must be 1D CUDA [num_seqs]");
    TORCH_CHECK(ci.scalar_type() == torch::kInt32 || ci.scalar_type() == torch::kInt64,
                "gdp_prefill_conv1d: cache_indices must be int32 or int64");
  }
  if (has_initial_state.has_value()) {
    const auto& his = *has_initial_state;
    TORCH_CHECK(his.is_cuda() && his.get_device() == dev && his.dim() == 1 && his.size(0) == num_seqs,
                "gdp_prefill_conv1d: has_initial_state must be 1D CUDA [num_seqs]");
    TORCH_CHECK(his.scalar_type() == torch::kBool || his.scalar_type() == torch::kByte,
                "gdp_prefill_conv1d: has_initial_state must be bool or uint8");
  }

  const auto opts_bf16 = mixed_qkv.options().dtype(torch::kBFloat16);
  const auto opts_f32 = mixed_qkv.options().dtype(torch::kFloat32);
  const int64_t steps = T * num_householder;

  torch::Tensor out_q = compact_q ? torch::empty({T, num_k_heads, head_k_dim}, opts_bf16)
                                  : torch::empty({1, steps, num_k_heads, head_k_dim}, opts_bf16);
  torch::Tensor out_k = torch::empty({1, steps, num_k_heads, head_k_dim}, opts_bf16);
  torch::Tensor out_v = torch::empty({1, steps, num_v_heads, head_v_dim}, opts_bf16);
  torch::Tensor out_g = torch::empty({1, steps, num_v_heads}, opts_f32);
  torch::Tensor out_beta = torch::empty({1, steps, num_v_heads}, opts_f32);

  if (T == 0) {
    return std::make_tuple(out_q, out_k, out_v, out_g, out_beta);
  }
  TORCH_CHECK(num_seqs > 0, "gdp_prefill_conv1d: T > 0 requires num_seqs > 0");

  const int64_t num_t_tiles = (T + kConvBlockT - 1) / kConvBlockT;
  const int64_t num_work = num_k_heads * (1 + num_householder) + num_v_heads * num_householder + 1;
  TORCH_CHECK(num_t_tiles <= 65535, "gdp_prefill_conv1d: num_t_tiles exceeds 65535");

  const bool fast_u4_x =
      (mixed_qkv.stride(1) == 1) &&
      ((mixed_qkv.stride(0) & 7) == 0) &&
      ((reinterpret_cast<uintptr_t>(mixed_qkv.data_ptr()) & 15u) == 0u);
  const bool fast_u4_w =
      (conv_weight.scalar_type() == torch::kBFloat16) &&
      (conv_weight.stride(1) == 1) &&
      (conv_weight.stride(0) == 4) &&
      ((reinterpret_cast<uintptr_t>(conv_weight.data_ptr()) & 15u) == 0u);

  GdpConv1dExpandParams params{};
  params.mixed_qkv = reinterpret_cast<const __nv_bfloat16*>(mixed_qkv.data_ptr());
  params.conv_weight = conv_weight.data_ptr();
  params.conv_bias = conv_bias.has_value() ? conv_bias->data_ptr() : nullptr;
  params.conv_state = reinterpret_cast<__nv_bfloat16*>(conv_state.data_ptr());
  params.qsl = query_start_loc.data_ptr();
  params.cache_indices = cache_indices.has_value() ? cache_indices->data_ptr() : nullptr;
  params.has_initial_state =
      has_initial_state.has_value()
          ? reinterpret_cast<const uint8_t*>(has_initial_state->data_ptr())
          : nullptr;
  params.decay = decay.data_ptr();
  params.beta_logits = beta_logits.data_ptr();
  params.a_log = a_log.data_ptr<float>();
  params.dt_bias = dt_bias.data_ptr<float>();

  params.out_q = reinterpret_cast<__nv_bfloat16*>(out_q.data_ptr());
  params.out_k = reinterpret_cast<__nv_bfloat16*>(out_k.data_ptr());
  params.out_v = reinterpret_cast<__nv_bfloat16*>(out_v.data_ptr());
  params.out_g = out_g.data_ptr<float>();
  params.out_beta = out_beta.data_ptr<float>();

  params.x_st_t = mixed_qkv.stride(0);
  params.x_st_c = mixed_qkv.stride(1);
  params.w_st_c = conv_weight.stride(0);
  params.w_st_k = conv_weight.stride(1);
  params.b_bias_st = conv_bias.has_value() ? conv_bias->stride(0) : 0;
  params.cs_st_seq = conv_state.stride(0);
  params.cs_st_c = conv_state.stride(1);
  params.cs_st_k = conv_state.stride(2);
  params.ci_st = cache_indices.has_value() ? cache_indices->stride(0) : 0;
  params.his_st = has_initial_state.has_value() ? has_initial_state->stride(0) : 0;
  params.d_st_t = decay.stride(0);
  params.d_st_h = decay.stride(1);
  params.b_st_t = b_st_t;
  params.b_st_h = b_st_h;
  params.b_st_u = b_st_u;
  params.al_st = a_log.stride(0);
  params.db_st = dt_bias.stride(0);

  params.num_cache_lines = conv_state.size(0);
  params.pad_slot_id = pad_slot_id;
  params.null_block_id = null_block_id;

  params.T = static_cast<int>(T);
  params.C = static_cast<int>(C);
  params.num_seqs = static_cast<int>(num_seqs);
  params.Hk = static_cast<int>(num_k_heads);
  params.Hv = static_cast<int>(num_v_heads);
  params.NH = static_cast<int>(num_householder);
  params.Dk = static_cast<int>(head_k_dim);
  params.Dv = static_cast<int>(head_v_dim);
  params.lower_bound = static_cast<float>(lower_bound);
  params.l2norm_eps = static_cast<float>(l2norm_eps);
  params.has_lower_bound = has_lower_bound;
  params.do_l2norm = do_l2norm;
  params.compact_q = compact_q;
  params.silu_activation = silu_activation;
  // Single-sequence prefill with bos == 0: Launch 1 updates conv_state inline in
  // tile 0 / sub-tile 0 (zero hazard), and Launch 2 skips immediately on bos == 0.
  // Single-sequence leading-padding (bos > 0) and multi-sequence batches: Launch 1
  // stays strictly read-only on conv_state, and Launch 2 updates conv_state race-free
  // with zero D2H sync (100% CUDA-graph safe!).
  params.inline_update_state = (num_seqs == 1);
  params.skip_if_bos_zero = params.inline_update_state;
  params.fast_u4_x = fast_u4_x;
  params.fast_u4_w = fast_u4_w;
  params.w_is_f32 = (conv_weight.scalar_type() == torch::kFloat32);
  params.bias_is_f32 = conv_bias.has_value() && (conv_bias->scalar_type() == torch::kFloat32);
  params.qsl_is_i64 = (query_start_loc.scalar_type() == torch::kInt64);
  params.ci_is_i64 = cache_indices.has_value() && (cache_indices->scalar_type() == torch::kInt64);
  params.decay_is_f32 = (decay.scalar_type() == torch::kFloat32);
  params.beta_is_f32 = (beta_logits.scalar_type() == torch::kFloat32);

  const cudaStream_t stream = c10::cuda::getCurrentCUDAStream(dev).stream();
  const dim3 grid(static_cast<unsigned int>(num_work), static_cast<unsigned int>(num_t_tiles));
  gdp_prefill_conv1d_expand_l2norm_kernel<<<grid, kConvThreads, 0, stream>>>(params);
  C10_CUDA_KERNEL_LAUNCH_CHECK();

  const dim3 upd_grid(static_cast<unsigned int>((C + 255) / 256),
                      static_cast<unsigned int>(num_seqs));
  gdp_prefill_update_conv_state_kernel<<<upd_grid, 256, 0, stream>>>(params);
  C10_CUDA_KERNEL_LAUNCH_CHECK();

  return std::make_tuple(out_q, out_k, out_v, out_g, out_beta);
}

// ============================================================================
// Wave B12 Track 5B: Native SM120 CUDA C++ Fused
//   `merge_16x16_to_64x64_inverse` + `recompute_w_u_fwd`
//   (and optional `chunk_local_cumsum` + `chunk_scaled_dot_kkt_fwd` fusion!)
// ============================================================================

static constexpr int kWuThreads = 128;  // 4 warps -> 4 CTAs/SM at 23.0 KiB SMEM!
static constexpr int kWuBT = 64;
static constexpr int kBlkStride = 18;   // 16x18 FP32 -> 0 bank conflicts on ALL loads/stores!

struct GdpMergeInvWuParams {
  const float* __restrict__ A;            // [B, T, H, 64] FP32 (nullptr when FUSE_KKT)
  const __nv_bfloat16* __restrict__ k;    // [B, T, Hg, K] BF16
  const __nv_bfloat16* __restrict__ v;    // [B, T, H, V] BF16
  const void* __restrict__ beta;          // [B, T, H] FP32 or BF16
  const void* __restrict__ g;             // [B, T, H] FP32 or BF16 (g_cumsum or raw g)
  float* __restrict__ out_g_cs;           // optional [B, T, H] FP32 (written when FUSE_KKT && !g_is_cumsum)
  __nv_bfloat16* __restrict__ out_w;      // [B, T, H, K] BF16
  __nv_bfloat16* __restrict__ out_u;      // [B, T, H, V] BF16

  const void* __restrict__ cu_seqlens;    // optional [N + 1] int32/int64
  const void* __restrict__ chunk_indices; // optional [NT, 2] int32/int64

  int64_t A_st_b, A_st_t, A_st_h, A_st_c;
  int64_t k_st_b, k_st_t, k_st_h, k_st_d;
  int64_t v_st_b, v_st_t, v_st_h, v_st_d;
  int64_t beta_st_b, beta_st_t, beta_st_h;
  int64_t g_st_b, g_st_t, g_st_h;
  int64_t gcs_st_b, gcs_st_t, gcs_st_h;
  int64_t w_st_b, w_st_t, w_st_h;
  int64_t u_st_b, u_st_t, u_st_h;
  int64_t ci_st_0, ci_st_1;

  int B;
  int T;
  int H;
  int Hg;
  int K;
  int V;
  int NT;
  bool is_varlen;
  bool qsl_is_i64;
  bool ci_is_i64;
  bool beta_is_f32;
  bool g_is_f32;
  bool g_is_cumsum;
  bool fast_A_f4;
  bool fast_k_u4;
  bool fast_v_u4;
  bool fast_w_u4;
  bool fast_u_u4;
};

// Compile-time unrolled 16x16 unit-lower-triangular forward substitution in registers
// (lanes 0..15 of a warp; ZERO runtime array indexing -> strictly 0 stack frame & 0 spills!).
template <int R, int K>
__device__ __forceinline__ void fsub_accum(float (&x)[16], float a_rc, float& sum) {
  if constexpr (K < R) {
    const float a_rk = __shfl_sync(0x0000FFFFu, a_rc, K, 16);
    sum = fmaf(a_rk, x[K], sum);
    fsub_accum<R, K + 1>(x, a_rc, sum);
  }
}

template <int R>
__device__ __forceinline__ void fsub_row(
    float (&x)[16], const float (&s_blk)[16][kBlkStride], int c, int valid_rows_blk) {
  const float a_rc = (R < valid_rows_blk && c < R) ? -s_blk[R][c] : 0.0f;
  float sum = a_rc;
  fsub_accum<R, 1>(x, a_rc, sum);
  x[R] = sum;
  if constexpr (R + 1 < 16) {
    fsub_row<R + 1>(x, s_blk, c, valid_rows_blk);
  }
}

template <int R>
__device__ __forceinline__ void fsub_store(
    const float (&x)[16], float (&s_blk)[16][kBlkStride], int c) {
  s_blk[R][c] = (R == c) ? 1.0f : x[R];
  if constexpr (R + 1 < 16) {
    fsub_store<R + 1>(x, s_blk, c);
  }
}

// 1-warp (32-lane) exact IEEE FP32 16x16 x 16x16 SMEM matmul with strictly 0 bank conflicts
// (stride=18 floats -> 4*18 = 72 == 8 mod 32 -> all 32 banks distinct!).
template <bool NEGATE>
__device__ __forceinline__ void matmul_16x16_f32_warp(
    float (&dst)[16][kBlkStride],
    const float (&lhs)[16][kBlkStride],
    const float (&rhs)[16][kBlkStride],
    int lane) {
  const int r0 = (lane >> 3) << 2;  // 0, 4, 8, 12
  const int c0 = lane & 7;          // 0..7 (paired with c0 + 8)
  float d00 = 0.0f, d01 = 0.0f;
  float d10 = 0.0f, d11 = 0.0f;
  float d20 = 0.0f, d21 = 0.0f;
  float d30 = 0.0f, d31 = 0.0f;
  #pragma unroll
  for (int k = 0; k < 16; ++k) {
    const float a0 = lhs[r0 + 0][k];
    const float a1 = lhs[r0 + 1][k];
    const float a2 = lhs[r0 + 2][k];
    const float a3 = lhs[r0 + 3][k];
    const float b0 = rhs[k][c0];
    const float b1 = rhs[k][c0 + 8];
    d00 = fmaf(a0, b0, d00); d01 = fmaf(a0, b1, d01);
    d10 = fmaf(a1, b0, d10); d11 = fmaf(a1, b1, d11);
    d20 = fmaf(a2, b0, d20); d21 = fmaf(a2, b1, d21);
    d30 = fmaf(a3, b0, d30); d31 = fmaf(a3, b1, d31);
  }
  if constexpr (NEGATE) {
    d00 = -d00; d01 = -d01;
    d10 = -d10; d11 = -d11;
    d20 = -d20; d21 = -d21;
    d30 = -d30; d31 = -d31;
  }
  dst[r0 + 0][c0] = d00; dst[r0 + 0][c0 + 8] = d01;
  dst[r0 + 1][c0] = d10; dst[r0 + 1][c0 + 8] = d11;
  dst[r0 + 2][c0] = d20; dst[r0 + 2][c0 + 8] = d21;
  dst[r0 + 3][c0] = d30; dst[r0 + 3][c0 + 8] = d31;
}

__device__ __forceinline__ void add2_16x16_f32_warp(
    float (&dst)[16][kBlkStride],
    const float (&rhs)[16][kBlkStride],
    int lane) {
  const int r0 = (lane >> 3) << 2;
  const int c0 = lane & 7;
  #pragma unroll
  for (int i = 0; i < 4; ++i) {
    dst[r0 + i][c0] += rhs[r0 + i][c0];
    dst[r0 + i][c0 + 8] += rhs[r0 + i][c0 + 8];
  }
}

__device__ __forceinline__ void add3_16x16_f32_warp(
    float (&dst)[16][kBlkStride],
    const float (&r1)[16][kBlkStride],
    const float (&r2)[16][kBlkStride],
    int lane) {
  const int r0 = (lane >> 3) << 2;
  const int c0 = lane & 7;
  #pragma unroll
  for (int i = 0; i < 4; ++i) {
    dst[r0 + i][c0] = (dst[r0 + i][c0] + r1[r0 + i][c0]) + r2[r0 + i][c0];
    dst[r0 + i][c0 + 8] = (dst[r0 + i][c0 + 8] + r1[r0 + i][c0 + 8]) + r2[r0 + i][c0 + 8];
  }
}

__device__ __forceinline__ uint4 scale_bf16x8_u4(uint4 raw, float scale1, float scale2, bool two_mul) {
  const float2 f0 = __bfloat1622float2(u32_as_bf16x2(raw.x));
  const float2 f1 = __bfloat1622float2(u32_as_bf16x2(raw.y));
  const float2 f2 = __bfloat1622float2(u32_as_bf16x2(raw.z));
  const float2 f3 = __bfloat1622float2(u32_as_bf16x2(raw.w));
  uint4 out;
  if (two_mul) {
    out.x = bf16x2_as_u32(__floats2bfloat162_rn((f0.x * scale1) * scale2, (f0.y * scale1) * scale2));
    out.y = bf16x2_as_u32(__floats2bfloat162_rn((f1.x * scale1) * scale2, (f1.y * scale1) * scale2));
    out.z = bf16x2_as_u32(__floats2bfloat162_rn((f2.x * scale1) * scale2, (f2.y * scale1) * scale2));
    out.w = bf16x2_as_u32(__floats2bfloat162_rn((f3.x * scale1) * scale2, (f3.y * scale1) * scale2));
  } else {
    out.x = bf16x2_as_u32(__floats2bfloat162_rn(f0.x * scale1, f0.y * scale1));
    out.y = bf16x2_as_u32(__floats2bfloat162_rn(f1.x * scale1, f1.y * scale1));
    out.z = bf16x2_as_u32(__floats2bfloat162_rn(f2.x * scale1, f2.y * scale1));
    out.w = bf16x2_as_u32(__floats2bfloat162_rn(f3.x * scale1, f3.y * scale1));
  }
  return out;
}

// Lower-triangular SM120 BF16 Tensor Core matmul + 4-shuffle STG.128 epilogue:
//   out[row0..row0+15, col_base..col_base+63] = Ai_bf16[row0..row0+15, 0..63] @ B_bf16[0..63, 0..63]
// Uses explicit uint32_t SMEM base addresses so nvcc never emits generic-pointer conversions.
__device__ __forceinline__ void ai_tc_matmul_store_warp(
    uint32_t ai_smem_base,
    uint32_t b_smem_base,
    __nv_bfloat16* __restrict__ out_head,
    int64_t out_st_t,
    int col_base,
    int D_total,
    int valid_rows,
    int warp,
    int lane,
    bool fast_out_u4) {
  float acc[8][4];
  #pragma unroll
  for (int t = 0; t < 8; ++t) {
    acc[t][0] = 0.0f; acc[t][1] = 0.0f; acc[t][2] = 0.0f; acc[t][3] = 0.0f;
  }

  // Exploit lower-triangular structure of Ai: warp w only needs kb = 0..w!
  // Keep kb non-unrolled so LLVM LICM does not hoist 20 SMEM addresses out of
  // the outer V/K tile loop while keeping pair unrolled (acc strictly in regs).
  {
    const int sub_mat = lane >> 3;
    const int l_r = lane & 7;
    const int a_r_off = (sub_mat & 1) << 3;
    const int a_c_off = sub_mat >> 1;
    const uint32_t a_row_base =
        ai_smem_base + static_cast<uint32_t>(((warp << 4) + a_r_off + l_r) << 7);
    uint32_t b_row_base =
        b_smem_base + static_cast<uint32_t>((a_r_off + l_r) << 7);

    #pragma unroll 1
    for (int kb = 0; kb <= warp; ++kb) {
      uint32_t a0, a1, a2, a3;
      const int col_a = ((kb << 1) + a_c_off) ^ l_r;
      ldmatrix_x4_b16_addr(a0, a1, a2, a3, a_row_base + static_cast<uint32_t>(col_a << 4));

      #pragma unroll
      for (int pair = 0; pair < 4; ++pair) {
        uint32_t b0, b1, b2, b3;
        const int col_b = ((pair << 1) + a_c_off) ^ l_r;
        ldmatrix_x4_trans_b16_addr(
            b0, b1, b2, b3, b_row_base + static_cast<uint32_t>(col_b << 4));
        mma_m16n8k16_bf16(acc[2 * pair + 0][0], acc[2 * pair + 0][1],
                          acc[2 * pair + 0][2], acc[2 * pair + 0][3],
                          a0, a1, a2, a3, b0, b1);
        mma_m16n8k16_bf16(acc[2 * pair + 1][0], acc[2 * pair + 1][1],
                          acc[2 * pair + 1][2], acc[2 * pair + 1][3],
                          a0, a1, a2, a3, b2, b3);
      }
      b_row_base += 2048u;
    }
  }

  const int gid = lane >> 2;
  const int t4 = lane & 3;
  const int out_r0 = (warp << 4) + gid;
  const int out_r1 = out_r0 + 8;

  if (fast_out_u4 && (col_base + 64 <= D_total)) {
    uint4* dst0 = reinterpret_cast<uint4*>(
        out_head + static_cast<int64_t>(out_r0) * out_st_t + col_base);
    {
      const uint4 q0_lo = pack_4x4_bf16x2_u4(
          bf16x2_as_u32(__floats2bfloat162_rn(acc[0][0], acc[0][1])),
          bf16x2_as_u32(__floats2bfloat162_rn(acc[1][0], acc[1][1])),
          bf16x2_as_u32(__floats2bfloat162_rn(acc[2][0], acc[2][1])),
          bf16x2_as_u32(__floats2bfloat162_rn(acc[3][0], acc[3][1])), t4);
      if (out_r0 < valid_rows) dst0[t4] = q0_lo;
    }
    {
      const uint4 q0_hi = pack_4x4_bf16x2_u4(
          bf16x2_as_u32(__floats2bfloat162_rn(acc[4][0], acc[4][1])),
          bf16x2_as_u32(__floats2bfloat162_rn(acc[5][0], acc[5][1])),
          bf16x2_as_u32(__floats2bfloat162_rn(acc[6][0], acc[6][1])),
          bf16x2_as_u32(__floats2bfloat162_rn(acc[7][0], acc[7][1])), t4);
      if (out_r0 < valid_rows) dst0[4 + t4] = q0_hi;
    }

    uint4* dst1 = reinterpret_cast<uint4*>(
        out_head + static_cast<int64_t>(out_r1) * out_st_t + col_base);
    {
      const uint4 q1_lo = pack_4x4_bf16x2_u4(
          bf16x2_as_u32(__floats2bfloat162_rn(acc[0][2], acc[0][3])),
          bf16x2_as_u32(__floats2bfloat162_rn(acc[1][2], acc[1][3])),
          bf16x2_as_u32(__floats2bfloat162_rn(acc[2][2], acc[2][3])),
          bf16x2_as_u32(__floats2bfloat162_rn(acc[3][2], acc[3][3])), t4);
      if (out_r1 < valid_rows) dst1[t4] = q1_lo;
    }
    {
      const uint4 q1_hi = pack_4x4_bf16x2_u4(
          bf16x2_as_u32(__floats2bfloat162_rn(acc[4][2], acc[4][3])),
          bf16x2_as_u32(__floats2bfloat162_rn(acc[5][2], acc[5][3])),
          bf16x2_as_u32(__floats2bfloat162_rn(acc[6][2], acc[6][3])),
          bf16x2_as_u32(__floats2bfloat162_rn(acc[7][2], acc[7][3])), t4);
      if (out_r1 < valid_rows) dst1[4 + t4] = q1_hi;
    }
  } else {
    #pragma unroll
    for (int nb = 0; nb < 8; ++nb) {
      const int c0 = col_base + (nb << 3) + (t4 << 1);
      if (out_r0 < valid_rows) {
        __nv_bfloat16* rp = out_head + static_cast<int64_t>(out_r0) * out_st_t;
        if (c0 < D_total) rp[c0] = __float2bfloat16(acc[nb][0]);
        if (c0 + 1 < D_total) rp[c0 + 1] = __float2bfloat16(acc[nb][1]);
      }
      if (out_r1 < valid_rows) {
        __nv_bfloat16* rp = out_head + static_cast<int64_t>(out_r1) * out_st_t;
        if (c0 < D_total) rp[c0] = __float2bfloat16(acc[nb][2]);
        if (c0 + 1 < D_total) rp[c0 + 1] = __float2bfloat16(acc[nb][3]);
      }
    }
  }
}

__device__ __forceinline__ void scale_store_kkt_m16n8(
    float a00, float a01, float a10, float a11,
    float (*dst_blk)[kBlkStride],
    const float* s_g,
    int r0, int r1, int gid, int cl0, int c0, int valid_rows,
    float br0, float br1, float gr0, float gr1) {
  const int c1 = c0 + 1;
  const float gc0 = s_g[c0];
  const float gc1 = s_g[c1];
  const bool ok_r0 = (r0 < valid_rows);
  const bool ok_r1 = (r1 < valid_rows);
  dst_blk[gid][cl0]         = (ok_r0 && r0 > c0) ? (a00 * br0 * expf(gr0 - gc0)) : 0.0f;
  dst_blk[gid][cl0 + 1]     = (ok_r0 && r0 > c1) ? (a01 * br0 * expf(gr0 - gc1)) : 0.0f;
  dst_blk[gid + 8][cl0]     = (ok_r1 && r1 > c0) ? (a10 * br1 * expf(gr1 - gc0)) : 0.0f;
  dst_blk[gid + 8][cl0 + 1] = (ok_r1 && r1 > c1) ? (a11 * br1 * expf(gr1 - gc1)) : 0.0f;
}

// ============================================================================
// Kernel 5B: Fused SM120 (optional cumsum + kkt) + merge_16x16_to_64x64_inverse
//            + recompute_w_u
// Grid:  (NT, B * H)
// Block: 128 (4 warps)
// SMEM:  23,552 B (23.0 KiB static) -> 4 CTAs/SM on SM120 (100 KiB SMEM/SM)!
// ============================================================================
template <bool FUSE_KKT>
__global__ __launch_bounds__(kWuThreads, 4) void gdp_prefill_merge_inv_recompute_wu_kernel(
    const GdpMergeInvWuParams p) {
  __shared__ union {
    __align__(16) float s_Ai_f32[10][16][kBlkStride];  // 11,520 B
    __align__(16) uint4 s_B_bf16[64][8];               //  8,192 B (XOR-swizzled 64x64 BF16)
  } slot0;
  __shared__ union {
    struct {
      __align__(16) float s_A[6][16][kBlkStride];      //  6,912 B (off-diag A blocks)
      __align__(16) float s_tmp[4][16][kBlkStride];    //  4,608 B (merge scratch)
    } stg1;
    __align__(16) uint4 s_Ai_bf16[64][8];              //  8,192 B (XOR-swizzled 64x64 BF16)
  } slot1;
  __shared__ float s_g[64];                            //    256 B
  __shared__ float s_beta[64];                         //    256 B

  const int cid = static_cast<int>(blockIdx.x);
  const int i_bh = static_cast<int>(blockIdx.y);
  const int i_b = i_bh / p.H;
  const int i_h = i_bh - i_b * p.H;
  const int i_hg = i_h / (p.H / p.Hg);

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;

  int64_t bos = 0;
  int seq_T = 0;
  int i_t = 0;
  if (p.is_varlen) {
    const int64_t i_n = load_index_i32_or_i64(
        p.chunk_indices, static_cast<int64_t>(cid) * p.ci_st_0, p.ci_is_i64);
    i_t = static_cast<int>(load_index_i32_or_i64(
        p.chunk_indices, static_cast<int64_t>(cid) * p.ci_st_0 + p.ci_st_1, p.ci_is_i64));
    bos = load_index_i32_or_i64(p.cu_seqlens, i_n, p.qsl_is_i64);
    const int64_t eos = load_index_i32_or_i64(p.cu_seqlens, i_n + 1, p.qsl_is_i64);
    seq_T = static_cast<int>(eos - bos);
  } else {
    i_t = cid;
    bos = 0;
    seq_T = p.T;
  }

  const int c_start = i_t * kWuBT;
  const int valid_rows = (seq_T - c_start < kWuBT) ? (seq_T - c_start) : kWuBT;
  if (valid_rows <= 0) return;

  const int b_idx = p.is_varlen ? 0 : i_b;
  const int64_t t_base = bos + static_cast<int64_t>(c_start);

  // --------------------------------------------------------------------------
  // Load beta[0..63] and g[0..63] (and compute 64-elem inclusive cumsum if needed)
  // --------------------------------------------------------------------------
  if (tid < 64) {
    if (tid < valid_rows) {
      const int64_t beta_off = static_cast<int64_t>(b_idx) * p.beta_st_b +
                               (t_base + tid) * p.beta_st_t +
                               static_cast<int64_t>(i_h) * p.beta_st_h;
      const int64_t g_off = static_cast<int64_t>(b_idx) * p.g_st_b +
                            (t_base + tid) * p.g_st_t +
                            static_cast<int64_t>(i_h) * p.g_st_h;
      s_beta[tid] = load_bf16_or_f32(p.beta, beta_off, p.beta_is_f32);
      s_g[tid] = load_bf16_or_f32(p.g, g_off, p.g_is_f32);
    } else {
      s_beta[tid] = 0.0f;
      s_g[tid] = 0.0f;
    }
  }
  __syncthreads();

  if constexpr (FUSE_KKT) {
    if (!p.g_is_cumsum) {
      // 64-element inclusive prefix sum across warps 0 & 1 (5 shuffles + 1 add!)
      if (warp < 2) {
        float gv = s_g[tid];
        #pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
          const float up = __shfl_up_sync(0xFFFFFFFFu, gv, off);
          if (lane >= off) gv += up;
        }
        s_g[tid] = gv;
      }
      __syncthreads();
      if (warp == 1) {
        s_g[tid] += s_g[31];
      }
      __syncthreads();
      if (tid < valid_rows && p.out_g_cs != nullptr) {
        const int64_t gcs_off = static_cast<int64_t>(b_idx) * p.gcs_st_b +
                                (t_base + tid) * p.gcs_st_t +
                                static_cast<int64_t>(i_h) * p.gcs_st_h;
        p.out_g_cs[gcs_off] = s_g[tid];
      }
    }

    // Phase 0: Compute strictly lower-triangular A[64, 64] = beta[r]*(k[r].k[c])*exp(g[r]-g[c])
    // directly on SM120 BF16 Tensor Cores (m16n8k16) -> ZERO A HBM round-trip!
    {
      const __nv_bfloat16* k_head =
          p.k + static_cast<int64_t>(b_idx) * p.k_st_b + t_base * p.k_st_t +
          static_cast<int64_t>(i_hg) * p.k_st_h;
      const uint32_t k_smem_base = smem_ptr_u32(&slot0.s_B_bf16[0][0]);

      float acc[8][4];
      #pragma unroll
      for (int t = 0; t < 8; ++t) {
        acc[t][0] = 0.0f; acc[t][1] = 0.0f; acc[t][2] = 0.0f; acc[t][3] = 0.0f;
      }

      const int r_base = tid >> 3;
      const int c_u4 = tid & 7;
      const int swz_c = c_u4 ^ (r_base & 7);

      const int sub_mat = lane >> 3;
      const int l_r = lane & 7;
      const int a_c_off = sub_mat >> 1;
      const int b_c_off = sub_mat & 1;
      const uint32_t a_row_base =
          k_smem_base + static_cast<uint32_t>(((warp << 4) + ((sub_mat & 1) << 3) + l_r) << 7);
      const uint32_t b_row_base =
          k_smem_base + static_cast<uint32_t>((((sub_mat >> 1) << 3) + l_r) << 7);

      #pragma unroll 1
      for (int k0 = 0; k0 < p.K; k0 += 64) {
        const bool full_k_tile = p.fast_k_u4 && (k0 + 64 <= p.K);
        if (full_k_tile) {
          const __nv_bfloat16* k_tile = k_head + k0;
          #pragma unroll 1
          for (int it = 0; it < 4; ++it) {
            const int r = r_base + (it << 4);
            uint4 val = make_uint4(0u, 0u, 0u, 0u);
            if (r < valid_rows) {
              val = __ldg(reinterpret_cast<const uint4*>(
                  k_tile + static_cast<int64_t>(r) * p.k_st_t) + c_u4);
            }
            slot0.s_B_bf16[r][swz_c] = val;
          }
        } else {
          #pragma unroll 1
          for (int it = 0; it < 4; ++it) {
            const int r = r_base + (it << 4);
            uint4 val = make_uint4(0u, 0u, 0u, 0u);
            if (r < valid_rows) {
              val = load_bf16x8_guarded(
                  k_head + static_cast<int64_t>(r) * p.k_st_t, p.k_st_d,
                  k0 + (c_u4 << 3), p.K);
            }
            slot0.s_B_bf16[r][swz_c] = val;
          }
        }
        __syncthreads();

        #pragma unroll 1
        for (int k_sub = 0; k_sub < 4; ++k_sub) {
          uint32_t a0, a1, a2, a3;
          const int col_a = ((k_sub << 1) + a_c_off) ^ l_r;
          ldmatrix_x4_b16_addr(a0, a1, a2, a3, a_row_base + static_cast<uint32_t>(col_a << 4));

          const int col_b = ((k_sub << 1) + b_c_off) ^ l_r;
          const uint32_t b_base = b_row_base + static_cast<uint32_t>(col_b << 4);
          #pragma unroll
          for (int cb = 0; cb < 4; ++cb) {
            if (cb <= warp) {
              uint32_t b0, b1, b2, b3;
              ldmatrix_x4_b16_addr(b0, b1, b2, b3, b_base + static_cast<uint32_t>(cb << 11));
              mma_m16n8k16_bf16(acc[2 * cb + 0][0], acc[2 * cb + 0][1],
                                acc[2 * cb + 0][2], acc[2 * cb + 0][3],
                                a0, a1, a2, a3, b0, b1);
              mma_m16n8k16_bf16(acc[2 * cb + 1][0], acc[2 * cb + 1][1],
                                acc[2 * cb + 1][2], acc[2 * cb + 1][3],
                                a0, a1, a2, a3, b2, b3);
            }
          }
        }
        __syncthreads();
      }

      // Scale strictly lower triangle by beta[r] * expf(g[r] - g[c]) and store into
      // slot0.s_Ai_f32[0..3] (diag) and slot1.stg1.s_A[0..5] (off-diag).
      const int gid = lane >> 2;
      const int t4 = lane & 3;
      const int r0 = (warp << 4) + gid;
      const int r1 = r0 + 8;
      const float br0 = s_beta[r0];
      const float br1 = s_beta[r1];
      const float gr0 = s_g[r0];
      const float gr1 = s_g[r1];

      #pragma unroll
      for (int cb = 0; cb < 4; ++cb) {
        if (cb <= warp) {
          float (*dst_blk)[kBlkStride] =
              (cb == warp) ? slot0.s_Ai_f32[warp]
                           : slot1.stg1.s_A[(warp * (warp - 1)) / 2 + cb];
          #pragma unroll
          for (int hn = 0; hn < 2; ++hn) {
            const int ti = 2 * cb + hn;
            const int cl0 = (hn << 3) + (t4 << 1);
            const int c0 = (cb << 4) + cl0;
            scale_store_kkt_m16n8(
                acc[ti][0], acc[ti][1], acc[ti][2], acc[ti][3],
                dst_blk, s_g, r0, r1, gid, cl0, c0, valid_rows,
                br0, br1, gr0, gr1);
          }
        }
      }
      __syncthreads();
    }
  } else {
    // Load only the 10 lower-triangular 16x16 blocks of A[64, 64] FP32 from HBM
    // (skipping the 6 upper-triangular blocks saves 37.5% of A HBM bandwidth!).
    const float* A_head =
        p.A + static_cast<int64_t>(b_idx) * p.A_st_b + t_base * p.A_st_t +
        static_cast<int64_t>(i_h) * p.A_st_h;
    #pragma unroll
    for (int it = 0; it < 5; ++it) {
      const int idx = tid + (it << 7);  // 0..639 (10 blocks x 64 float4s)
      const int b = idx >> 6;           // 0..9
      const int in_b = idx & 63;
      const int r_loc = in_b >> 2;      // 0..15
      const int c_f4 = in_b & 3;        // 0..3
      const int o = b - 4;
      const int rb = (b < 4) ? b : ((o == 0) ? 1 : ((o <= 2) ? 2 : 3));
      const int cb = (b < 4) ? b : ((o == 0) ? 0 : ((o <= 2) ? (o - 1) : (o - 3)));
      const int row = (rb << 4) + r_loc;
      const int col = (cb << 4) + (c_f4 << 2);

      float4 f = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
      if (row < valid_rows) {
        if (p.fast_A_f4) {
          f = __ldg(reinterpret_cast<const float4*>(
              A_head + static_cast<int64_t>(row) * p.A_st_t + col));
        } else {
          const float* rp = A_head + static_cast<int64_t>(row) * p.A_st_t;
          f.x = __ldg(rp + static_cast<int64_t>(col + 0) * p.A_st_c);
          f.y = __ldg(rp + static_cast<int64_t>(col + 1) * p.A_st_c);
          f.z = __ldg(rp + static_cast<int64_t>(col + 2) * p.A_st_c);
          f.w = __ldg(rp + static_cast<int64_t>(col + 3) * p.A_st_c);
        }
      }
      float (*dst_blk)[kBlkStride] = (b < 4) ? slot0.s_Ai_f32[b] : slot1.stg1.s_A[o];
      const int cl = c_f4 << 2;
      dst_blk[r_loc][cl + 0] = f.x;
      dst_blk[r_loc][cl + 1] = f.y;
      dst_blk[r_loc][cl + 2] = f.z;
      dst_blk[r_loc][cl + 3] = f.w;
    }
    __syncthreads();
  }

  // --------------------------------------------------------------------------
  // Stage 1: Exact IEEE FP32 64x64 Lower-Triangular Inverse (I + tril(A))^{-1}
  // --------------------------------------------------------------------------
  // Step 1.1: Invert all 4 diagonal 16x16 blocks in parallel (1 warp per block, lanes 0..15).
  {
    const int vr_blk = valid_rows - (warp << 4);
    const int valid_rows_blk = (vr_blk < 0) ? 0 : ((vr_blk > 16) ? 16 : vr_blk);
    if (lane < 16) {
      float x[16];
      x[0] = 0.0f;
      fsub_row<1>(x, slot0.s_Ai_f32[warp], lane, valid_rows_blk);
      fsub_store<0>(x, slot0.s_Ai_f32[warp], lane);
    }
  }
  __syncthreads();

  // Step 1.2 (Level 1): Ai_21, Ai_32, Ai_43 on warps 0, 1, 2 in parallel.
  if (warp == 0) {
    matmul_16x16_f32_warp<false>(slot1.stg1.s_tmp[0], slot0.s_Ai_f32[1], slot1.stg1.s_A[0], lane);
    __syncwarp();
    matmul_16x16_f32_warp<true>(slot0.s_Ai_f32[4], slot1.stg1.s_tmp[0], slot0.s_Ai_f32[0], lane);
  } else if (warp == 1) {
    matmul_16x16_f32_warp<false>(slot1.stg1.s_tmp[1], slot0.s_Ai_f32[2], slot1.stg1.s_A[2], lane);
    __syncwarp();
    matmul_16x16_f32_warp<true>(slot0.s_Ai_f32[6], slot1.stg1.s_tmp[1], slot0.s_Ai_f32[1], lane);
  } else if (warp == 2) {
    matmul_16x16_f32_warp<false>(slot1.stg1.s_tmp[2], slot0.s_Ai_f32[3], slot1.stg1.s_A[5], lane);
    __syncwarp();
    matmul_16x16_f32_warp<true>(slot0.s_Ai_f32[9], slot1.stg1.s_tmp[2], slot0.s_Ai_f32[2], lane);
  }
  __syncthreads();

  // Step 1.3 (Level 2): Ai_31 and Ai_42 on all 4 warps -> 2 warps.
  if (warp == 0) {
    matmul_16x16_f32_warp<false>(slot1.stg1.s_tmp[0], slot1.stg1.s_A[1], slot0.s_Ai_f32[0], lane);
  } else if (warp == 1) {
    matmul_16x16_f32_warp<false>(slot1.stg1.s_tmp[1], slot1.stg1.s_A[2], slot0.s_Ai_f32[4], lane);
  } else if (warp == 2) {
    matmul_16x16_f32_warp<false>(slot1.stg1.s_tmp[2], slot1.stg1.s_A[4], slot0.s_Ai_f32[1], lane);
  } else {
    matmul_16x16_f32_warp<false>(slot1.stg1.s_tmp[3], slot1.stg1.s_A[5], slot0.s_Ai_f32[6], lane);
  }
  __syncthreads();
  if (warp == 0) {
    add2_16x16_f32_warp(slot1.stg1.s_tmp[0], slot1.stg1.s_tmp[1], lane);
    __syncwarp();
    matmul_16x16_f32_warp<true>(slot0.s_Ai_f32[5], slot0.s_Ai_f32[2], slot1.stg1.s_tmp[0], lane);
  } else if (warp == 2) {
    add2_16x16_f32_warp(slot1.stg1.s_tmp[2], slot1.stg1.s_tmp[3], lane);
    __syncwarp();
    matmul_16x16_f32_warp<true>(slot0.s_Ai_f32[8], slot0.s_Ai_f32[3], slot1.stg1.s_tmp[2], lane);
  }
  __syncthreads();

  // Step 1.4 (Level 3): Ai_41 on 3 warps -> 1 warp.
  if (warp == 0) {
    matmul_16x16_f32_warp<false>(slot1.stg1.s_tmp[0], slot1.stg1.s_A[3], slot0.s_Ai_f32[0], lane);
  } else if (warp == 1) {
    matmul_16x16_f32_warp<false>(slot1.stg1.s_tmp[1], slot1.stg1.s_A[4], slot0.s_Ai_f32[4], lane);
  } else if (warp == 2) {
    matmul_16x16_f32_warp<false>(slot1.stg1.s_tmp[2], slot1.stg1.s_A[5], slot0.s_Ai_f32[5], lane);
  }
  __syncthreads();
  if (warp == 0) {
    add3_16x16_f32_warp(slot1.stg1.s_tmp[0], slot1.stg1.s_tmp[1], slot1.stg1.s_tmp[2], lane);
    __syncwarp();
    matmul_16x16_f32_warp<true>(slot0.s_Ai_f32[7], slot0.s_Ai_f32[3], slot1.stg1.s_tmp[0], lane);
  }
  __syncthreads();

  // --------------------------------------------------------------------------
  // Transition Stage 1 -> Stage 2:
  //   Convert s_Ai_f32 (slot0) -> XOR-swizzled s_Ai_bf16[64][8] (slot1, RTNE)
  //   and exponentiate s_g[0..63] in place for w = Ai @ (k * beta * exp(g)).
  // --------------------------------------------------------------------------
  if (tid < 64) {
    s_g[tid] = (tid < valid_rows) ? expf(s_g[tid]) : 0.0f;
  }
  #pragma unroll
  for (int it = 0; it < 4; ++it) {
    const int idx = tid + (it << 7);  // 0..511
    const int row = idx >> 3;
    const int c_u4 = idx & 7;
    const int rb = row >> 4;
    const int cb = c_u4 >> 1;
    uint4 packed = make_uint4(0u, 0u, 0u, 0u);
    if (cb <= rb) {
      const int blk_id = (cb == rb) ? rb : (4 + (rb * (rb - 1)) / 2 + cb);
      const int rl = row & 15;
      const int cl = (c_u4 & 1) << 3;
      const float* src = slot0.s_Ai_f32[blk_id][rl] + cl;
      packed.x = bf16x2_as_u32(__floats2bfloat162_rn(src[0], src[1]));
      packed.y = bf16x2_as_u32(__floats2bfloat162_rn(src[2], src[3]));
      packed.z = bf16x2_as_u32(__floats2bfloat162_rn(src[4], src[5]));
      packed.w = bf16x2_as_u32(__floats2bfloat162_rn(src[6], src[7]));
    }
    slot1.s_Ai_bf16[row][c_u4 ^ (row & 7)] = packed;
  }
  __syncthreads();

  // --------------------------------------------------------------------------
  // Stage 2: Native SM120 BF16 Tensor Core matmul (lower-triangular Ai!)
  //   slot0.s_B_bf16[64][8] holds scaled B tile; slot1.s_Ai_bf16[64][8] holds Ai.
  // --------------------------------------------------------------------------
  const uint32_t ai_smem_base = smem_ptr_u32(&slot1.s_Ai_bf16[0][0]);
  const uint32_t b_smem_base = smem_ptr_u32(&slot0.s_B_bf16[0][0]);
  const int r_base = tid >> 3;
  const int c_u4 = tid & 7;
  const int swz_c = c_u4 ^ (r_base & 7);

  // Pass 2A: u[64, V] = Ai_bf16 @ (v * beta).to(BF16)
  {
    const __nv_bfloat16* v_head =
        p.v + static_cast<int64_t>(b_idx) * p.v_st_b + t_base * p.v_st_t +
        static_cast<int64_t>(i_h) * p.v_st_h;
    __nv_bfloat16* u_head =
        p.out_u + static_cast<int64_t>(b_idx) * p.u_st_b + t_base * p.u_st_t +
        static_cast<int64_t>(i_h) * p.u_st_h;
    #pragma unroll 1
    for (int v0 = 0; v0 < p.V; v0 += 64) {
      if (v0 > 0) __syncthreads();
      const bool full_v_tile = p.fast_v_u4 && (v0 + 64 <= p.V);
      if (full_v_tile) {
        const __nv_bfloat16* v_tile = v_head + v0;
        #pragma unroll 1
        for (int it = 0; it < 4; ++it) {
          const int r = r_base + (it << 4);
          uint4 val = make_uint4(0u, 0u, 0u, 0u);
          if (r < valid_rows) {
            val = __ldg(reinterpret_cast<const uint4*>(
                v_tile + static_cast<int64_t>(r) * p.v_st_t) + c_u4);
            val = scale_bf16x8_u4(val, s_beta[r], 1.0f, false);
          }
          slot0.s_B_bf16[r][swz_c] = val;
        }
      } else {
        #pragma unroll 1
        for (int it = 0; it < 4; ++it) {
          const int r = r_base + (it << 4);
          uint4 val = make_uint4(0u, 0u, 0u, 0u);
          if (r < valid_rows) {
            val = load_bf16x8_guarded(
                v_head + static_cast<int64_t>(r) * p.v_st_t, p.v_st_d,
                v0 + (c_u4 << 3), p.V);
            val = scale_bf16x8_u4(val, s_beta[r], 1.0f, false);
          }
          slot0.s_B_bf16[r][swz_c] = val;
        }
      }
      __syncthreads();
      ai_tc_matmul_store_warp(
          ai_smem_base, b_smem_base, u_head, p.u_st_t, v0, p.V, valid_rows, warp, lane, p.fast_u_u4);
    }
  }

  // Pass 2B: w[64, K] = Ai_bf16 @ (k * beta * exp(g)).to(BF16)
  {
    const __nv_bfloat16* k_head =
        p.k + static_cast<int64_t>(b_idx) * p.k_st_b + t_base * p.k_st_t +
        static_cast<int64_t>(i_hg) * p.k_st_h;
    __nv_bfloat16* w_head =
        p.out_w + static_cast<int64_t>(b_idx) * p.w_st_b + t_base * p.w_st_t +
        static_cast<int64_t>(i_h) * p.w_st_h;
    #pragma unroll 1
    for (int k0 = 0; k0 < p.K; k0 += 64) {
      __syncthreads();
      const bool full_k_tile = p.fast_k_u4 && (k0 + 64 <= p.K);
      if (full_k_tile) {
        const __nv_bfloat16* k_tile = k_head + k0;
        #pragma unroll 1
        for (int it = 0; it < 4; ++it) {
          const int r = r_base + (it << 4);
          uint4 val = make_uint4(0u, 0u, 0u, 0u);
          if (r < valid_rows) {
            val = __ldg(reinterpret_cast<const uint4*>(
                k_tile + static_cast<int64_t>(r) * p.k_st_t) + c_u4);
            val = scale_bf16x8_u4(val, s_beta[r], s_g[r], true);
          }
          slot0.s_B_bf16[r][swz_c] = val;
        }
      } else {
        #pragma unroll 1
        for (int it = 0; it < 4; ++it) {
          const int r = r_base + (it << 4);
          uint4 val = make_uint4(0u, 0u, 0u, 0u);
          if (r < valid_rows) {
            val = load_bf16x8_guarded(
                k_head + static_cast<int64_t>(r) * p.k_st_t, p.k_st_d,
                k0 + (c_u4 << 3), p.K);
            val = scale_bf16x8_u4(val, s_beta[r], s_g[r], true);
          }
          slot0.s_B_bf16[r][swz_c] = val;
        }
      }
      __syncthreads();
      ai_tc_matmul_store_warp(
          ai_smem_base, b_smem_base, w_head, p.w_st_t, k0, p.K, valid_rows, warp, lane, p.fast_w_u4);
    }
  }
}

static torch::Tensor build_chunk_indices_bt64(const torch::Tensor& cu_seqlens) {
  const int dev = cu_seqlens.get_device();
  const cudaStream_t stream = c10::cuda::getCurrentCUDAStream(dev).stream();
  cudaStreamCaptureStatus cap_status = cudaStreamCaptureStatusNone;
  if (cudaStreamIsCapturing(stream, &cap_status) == cudaSuccess) {
    TORCH_CHECK(cap_status == cudaStreamCaptureStatusNone,
                "gdp_prefill_merge_inv_wu: chunk_indices must be precomputed during CUDA graph capture");
  }
  auto qsl_cpu = cu_seqlens.to(torch::kCPU, torch::kInt64).contiguous();
  const int64_t* qsl = qsl_cpu.data_ptr<int64_t>();
  const int64_t num_seqs = qsl_cpu.size(0) - 1;
  std::vector<int32_t> pairs;
  for (int64_t s = 0; s < num_seqs; ++s) {
    const int64_t len = qsl[s + 1] - qsl[s];
    const int64_t n_chunks = (len + kWuBT - 1) / kWuBT;
    for (int64_t c = 0; c < n_chunks; ++c) {
      pairs.push_back(static_cast<int32_t>(s));
      pairs.push_back(static_cast<int32_t>(c));
    }
  }
  const int64_t nt = static_cast<int64_t>(pairs.size()) / 2;
  auto opts = torch::TensorOptions().dtype(torch::kInt32).device(torch::kCPU).pinned_memory(true);
  torch::Tensor ci_cpu = torch::empty({nt, 2}, opts);
  if (nt > 0) {
    std::memcpy(ci_cpu.data_ptr<int32_t>(), pairs.data(), pairs.size() * sizeof(int32_t));
  }
  return ci_cpu.to(cu_seqlens.device(), /*non_blocking=*/true);
}

template <bool FUSE_KKT>
static std::tuple<torch::Tensor, torch::Tensor, torch::Tensor> launch_merge_inv_wu_impl(
    const c10::optional<torch::Tensor>& A_opt,
    const torch::Tensor& k,
    const torch::Tensor& v,
    const torch::Tensor& beta,
    const torch::Tensor& g,
    const c10::optional<torch::Tensor>& cu_seqlens,
    const c10::optional<torch::Tensor>& chunk_indices_opt,
    bool g_is_cumsum) {
  TORCH_CHECK(k.is_cuda() && v.is_cuda() && beta.is_cuda() && g.is_cuda(),
              "gdp_prefill_merge_inv_wu: k, v, beta, g must be CUDA tensors");
  const int dev = k.get_device();
  TORCH_CHECK(v.get_device() == dev && beta.get_device() == dev && g.get_device() == dev,
              "gdp_prefill_merge_inv_wu: all inputs must be on the same CUDA device");
  const c10::cuda::CUDAGuard device_guard(dev);

  TORCH_CHECK(k.dim() == 4, "gdp_prefill_merge_inv_wu: k must be 4D [B, T, Hg, K]");
  TORCH_CHECK(v.dim() == 4, "gdp_prefill_merge_inv_wu: v must be 4D [B, T, H, V]");
  TORCH_CHECK(beta.dim() == 3, "gdp_prefill_merge_inv_wu: beta must be 3D [B, T, H]");
  TORCH_CHECK(g.dim() == 3, "gdp_prefill_merge_inv_wu: g must be 3D [B, T, H]");

  const int64_t B = k.size(0);
  const int64_t T = k.size(1);
  const int64_t Hg = k.size(2);
  const int64_t K = k.size(3);
  const int64_t H = v.size(2);
  const int64_t V = v.size(3);

  TORCH_CHECK(v.size(0) == B && v.size(1) == T, "gdp_prefill_merge_inv_wu: v shape mismatch");
  TORCH_CHECK(beta.size(0) == B && beta.size(1) == T && beta.size(2) == H,
              "gdp_prefill_merge_inv_wu: beta shape mismatch");
  TORCH_CHECK(g.size(0) == B && g.size(1) == T && g.size(2) == H,
              "gdp_prefill_merge_inv_wu: g shape mismatch");
  TORCH_CHECK(Hg > 0 && H > 0 && (H % Hg == 0) && K > 0 && V > 0,
              "gdp_prefill_merge_inv_wu: invalid H/Hg/K/V dimensions");
  TORCH_CHECK(k.scalar_type() == torch::kBFloat16 && v.scalar_type() == torch::kBFloat16,
              "gdp_prefill_merge_inv_wu: k and v must be bfloat16");
  TORCH_CHECK(beta.scalar_type() == torch::kFloat32 || beta.scalar_type() == torch::kBFloat16,
              "gdp_prefill_merge_inv_wu: beta must be float32 or bfloat16");
  TORCH_CHECK(g.scalar_type() == torch::kFloat32 || g.scalar_type() == torch::kBFloat16,
              "gdp_prefill_merge_inv_wu: g must be float32 or bfloat16");

  if constexpr (!FUSE_KKT) {
    TORCH_CHECK(A_opt.has_value(), "gdp_prefill_merge_inv_wu: A is required");
    const auto& A = *A_opt;
    TORCH_CHECK(A.is_cuda() && A.get_device() == dev, "gdp_prefill_merge_inv_wu: A must be CUDA");
    TORCH_CHECK(A.dim() == 4 && A.size(0) == B && A.size(1) == T && A.size(2) == H && A.size(3) == kWuBT,
                "gdp_prefill_merge_inv_wu: A must have shape [B, T, H, 64]");
    TORCH_CHECK(A.scalar_type() == torch::kFloat32, "gdp_prefill_merge_inv_wu: A must be float32");
  }

  const bool is_varlen = cu_seqlens.has_value();
  torch::Tensor chunk_indices_buf;
  int64_t NT = 0;
  if (is_varlen) {
    const auto& qsl = *cu_seqlens;
    TORCH_CHECK(B == 1, "gdp_prefill_merge_inv_wu: B must be 1 when cu_seqlens is provided");
    TORCH_CHECK(qsl.is_cuda() && qsl.get_device() == dev && qsl.dim() == 1 && qsl.is_contiguous(),
                "gdp_prefill_merge_inv_wu: cu_seqlens must be contiguous 1D CUDA");
    TORCH_CHECK(qsl.scalar_type() == torch::kInt32 || qsl.scalar_type() == torch::kInt64,
                "gdp_prefill_merge_inv_wu: cu_seqlens must be int32 or int64");
    if (chunk_indices_opt.has_value()) {
      chunk_indices_buf = *chunk_indices_opt;
      TORCH_CHECK(chunk_indices_buf.is_cuda() && chunk_indices_buf.get_device() == dev &&
                      chunk_indices_buf.dim() == 2 && chunk_indices_buf.size(1) == 2,
                  "gdp_prefill_merge_inv_wu: chunk_indices must be 2D CUDA [NT, 2]");
      TORCH_CHECK(chunk_indices_buf.scalar_type() == torch::kInt32 ||
                      chunk_indices_buf.scalar_type() == torch::kInt64,
                  "gdp_prefill_merge_inv_wu: chunk_indices must be int32 or int64");
    } else {
      chunk_indices_buf = build_chunk_indices_bt64(qsl);
    }
    NT = chunk_indices_buf.size(0);
  } else {
    NT = (T + kWuBT - 1) / kWuBT;
  }

  torch::Tensor out_w = torch::empty({B, T, H, K}, k.options());
  torch::Tensor out_u = torch::empty({B, T, H, V}, v.options());
  torch::Tensor out_g_cs = (FUSE_KKT && !g_is_cumsum)
                               ? torch::empty({B, T, H}, g.options().dtype(torch::kFloat32))
                               : g;

  if (T == 0 || NT == 0 || B == 0) {
    return std::make_tuple(out_g_cs, out_w, out_u);
  }

  TORCH_CHECK(B * H <= 65535, "gdp_prefill_merge_inv_wu: B * H exceeds CUDA grid.y limit");

  GdpMergeInvWuParams params{};
  params.A = (!FUSE_KKT && A_opt.has_value()) ? A_opt->data_ptr<float>() : nullptr;
  params.k = reinterpret_cast<const __nv_bfloat16*>(k.data_ptr());
  params.v = reinterpret_cast<const __nv_bfloat16*>(v.data_ptr());
  params.beta = beta.data_ptr();
  params.g = g.data_ptr();
  params.out_g_cs = (FUSE_KKT && !g_is_cumsum) ? out_g_cs.data_ptr<float>() : nullptr;
  params.out_w = reinterpret_cast<__nv_bfloat16*>(out_w.data_ptr());
  params.out_u = reinterpret_cast<__nv_bfloat16*>(out_u.data_ptr());

  params.cu_seqlens = is_varlen ? cu_seqlens->data_ptr() : nullptr;
  params.chunk_indices = is_varlen ? chunk_indices_buf.data_ptr() : nullptr;

  if constexpr (!FUSE_KKT) {
    const auto& A = *A_opt;
    params.A_st_b = A.stride(0);
    params.A_st_t = A.stride(1);
    params.A_st_h = A.stride(2);
    params.A_st_c = A.stride(3);
    params.fast_A_f4 =
        (A.stride(3) == 1) && ((A.stride(1) & 3) == 0) && ((A.stride(2) & 3) == 0) &&
        ((A.stride(0) & 3) == 0) && ((reinterpret_cast<uintptr_t>(A.data_ptr()) & 15u) == 0u);
  }

  params.k_st_b = k.stride(0);
  params.k_st_t = k.stride(1);
  params.k_st_h = k.stride(2);
  params.k_st_d = k.stride(3);
  params.v_st_b = v.stride(0);
  params.v_st_t = v.stride(1);
  params.v_st_h = v.stride(2);
  params.v_st_d = v.stride(3);
  params.beta_st_b = beta.stride(0);
  params.beta_st_t = beta.stride(1);
  params.beta_st_h = beta.stride(2);
  params.g_st_b = g.stride(0);
  params.g_st_t = g.stride(1);
  params.g_st_h = g.stride(2);
  if (FUSE_KKT && !g_is_cumsum) {
    params.gcs_st_b = out_g_cs.stride(0);
    params.gcs_st_t = out_g_cs.stride(1);
    params.gcs_st_h = out_g_cs.stride(2);
  }
  params.w_st_b = out_w.stride(0);
  params.w_st_t = out_w.stride(1);
  params.w_st_h = out_w.stride(2);
  params.u_st_b = out_u.stride(0);
  params.u_st_t = out_u.stride(1);
  params.u_st_h = out_u.stride(2);
  if (is_varlen) {
    params.ci_st_0 = chunk_indices_buf.stride(0);
    params.ci_st_1 = chunk_indices_buf.stride(1);
  }

  params.B = static_cast<int>(B);
  params.T = static_cast<int>(T);
  params.H = static_cast<int>(H);
  params.Hg = static_cast<int>(Hg);
  params.K = static_cast<int>(K);
  params.V = static_cast<int>(V);
  params.NT = static_cast<int>(NT);
  params.is_varlen = is_varlen;
  params.qsl_is_i64 = is_varlen && (cu_seqlens->scalar_type() == torch::kInt64);
  params.ci_is_i64 = is_varlen && (chunk_indices_buf.scalar_type() == torch::kInt64);
  params.beta_is_f32 = (beta.scalar_type() == torch::kFloat32);
  params.g_is_f32 = (g.scalar_type() == torch::kFloat32);
  params.g_is_cumsum = g_is_cumsum;

  params.fast_k_u4 =
      (k.stride(3) == 1) && ((k.stride(1) & 7) == 0) && ((k.stride(2) & 7) == 0) &&
      ((k.stride(0) & 7) == 0) && ((reinterpret_cast<uintptr_t>(k.data_ptr()) & 15u) == 0u);
  params.fast_v_u4 =
      (v.stride(3) == 1) && ((v.stride(1) & 7) == 0) && ((v.stride(2) & 7) == 0) &&
      ((v.stride(0) & 7) == 0) && ((reinterpret_cast<uintptr_t>(v.data_ptr()) & 15u) == 0u);
  params.fast_w_u4 =
      ((out_w.stride(1) & 7) == 0) && ((out_w.stride(2) & 7) == 0) &&
      ((out_w.stride(0) & 7) == 0) && ((reinterpret_cast<uintptr_t>(out_w.data_ptr()) & 15u) == 0u);
  params.fast_u_u4 =
      ((out_u.stride(1) & 7) == 0) && ((out_u.stride(2) & 7) == 0) &&
      ((out_u.stride(0) & 7) == 0) && ((reinterpret_cast<uintptr_t>(out_u.data_ptr()) & 15u) == 0u);

  const cudaStream_t stream = c10::cuda::getCurrentCUDAStream(dev).stream();
  const dim3 grid(static_cast<unsigned int>(NT), static_cast<unsigned int>(B * H));
  gdp_prefill_merge_inv_recompute_wu_kernel<FUSE_KKT><<<grid, kWuThreads, 0, stream>>>(params);
  C10_CUDA_KERNEL_LAUNCH_CHECK();

  return std::make_tuple(out_g_cs, out_w, out_u);
}

std::tuple<torch::Tensor, torch::Tensor> gdp_prefill_merge_inv_recompute_wu_sm120(
    const torch::Tensor& A,
    const torch::Tensor& k,
    const torch::Tensor& v,
    const torch::Tensor& beta,
    const torch::Tensor& g_cumsum,
    const c10::optional<torch::Tensor>& cu_seqlens,
    const c10::optional<torch::Tensor>& chunk_indices) {
  auto res = launch_merge_inv_wu_impl<false>(
      A, k, v, beta, g_cumsum, cu_seqlens, chunk_indices, /*g_is_cumsum=*/true);
  return std::make_tuple(std::get<1>(res), std::get<2>(res));
}

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor> gdp_prefill_kkt_inv_recompute_wu_sm120(
    const torch::Tensor& k,
    const torch::Tensor& v,
    const torch::Tensor& beta,
    const torch::Tensor& g,
    const c10::optional<torch::Tensor>& cu_seqlens,
    const c10::optional<torch::Tensor>& chunk_indices,
    bool g_is_cumsum) {
  return launch_merge_inv_wu_impl<true>(
      c10::nullopt, k, v, beta, g, cu_seqlens, chunk_indices, g_is_cumsum);
}

}  // namespace flan_gdp_prefill

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("gdp_prefill_fused_expand_l2norm_sm120",
        &flan_gdp_prefill::gdp_prefill_fused_expand_l2norm_sm120,
        "Fused SM120 GDP prefill Householder expand + log_decay + sigmoid(beta) + Q/K L2-norm",
        py::arg("q"),
        py::arg("k"),
        py::arg("v"),
        py::arg("decay"),
        py::arg("beta_logits"),
        py::arg("a_log"),
        py::arg("dt_bias"),
        py::arg("lower_bound"),
        py::arg("has_lower_bound"),
        py::arg("l2norm_eps") = 1e-6,
        py::arg("do_l2norm") = true,
        py::arg("compact_q") = false);

  m.def("gdp_prefill_conv1d_expand_l2norm_sm120",
        &flan_gdp_prefill::gdp_prefill_conv1d_expand_l2norm_sm120,
        "Wave B12 Track 5A: Fused SM120 width-4 causal_conv1d (SiLU, varlen, in-place conv_state) "
        "+ Householder expand + gates + Q/K L2-norm + compact_q",
        py::arg("mixed_qkv"),
        py::arg("conv_weight"),
        py::arg("conv_bias"),
        py::arg("conv_state"),
        py::arg("query_start_loc"),
        py::arg("cache_indices") = c10::nullopt,
        py::arg("has_initial_state") = c10::nullopt,
        py::arg("decay") = torch::Tensor(),
        py::arg("beta_logits") = torch::Tensor(),
        py::arg("a_log") = torch::Tensor(),
        py::arg("dt_bias") = torch::Tensor(),
        py::arg("num_k_heads") = 12,
        py::arg("num_v_heads") = 12,
        py::arg("head_k_dim") = 128,
        py::arg("head_v_dim") = 64,
        py::arg("num_householder") = 3,
        py::arg("lower_bound") = 0.0,
        py::arg("has_lower_bound") = false,
        py::arg("l2norm_eps") = 1e-6,
        py::arg("do_l2norm") = true,
        py::arg("compact_q") = true,
        py::arg("silu_activation") = true,
        py::arg("pad_slot_id") = -1,
        py::arg("null_block_id") = -1);

  m.def("gdp_prefill_merge_inv_recompute_wu_sm120",
        &flan_gdp_prefill::gdp_prefill_merge_inv_recompute_wu_sm120,
        "Wave B12 Track 5B: Fused SM120 exact FP32 merge_16x16_to_64x64_inverse "
        "+ BF16 TC recompute_w_u (zero A_inv HBM round-trip)",
        py::arg("A"),
        py::arg("k"),
        py::arg("v"),
        py::arg("beta"),
        py::arg("g_cumsum"),
        py::arg("cu_seqlens") = c10::nullopt,
        py::arg("chunk_indices") = c10::nullopt);

  m.def("gdp_prefill_kkt_inv_recompute_wu_sm120",
        &flan_gdp_prefill::gdp_prefill_kkt_inv_recompute_wu_sm120,
        "Wave B12 Track 5B+: Ultra-fused SM120 (optional cumsum) + scaled_dot_kkt "
        "+ exact FP32 merge_16x16_to_64x64_inverse + BF16 TC recompute_w_u (zero A & A_inv HBM!)",
        py::arg("k"),
        py::arg("v"),
        py::arg("beta"),
        py::arg("g"),
        py::arg("cu_seqlens") = c10::nullopt,
        py::arg("chunk_indices") = c10::nullopt,
        py::arg("g_is_cumsum") = false);
}
