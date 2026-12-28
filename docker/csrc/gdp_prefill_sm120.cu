// SPDX-License-Identifier: MIT
// SM120 (RTX 5090, sm_120a) Wave B10 Fused GDP Prefill Kernel
// (Wave B8 + Wave B10 compact_q & uint4 vectorized transpose/stores):
//   Single-launch fusion of:
//     1. compute_log_decay: -exp(a_log) * softplus(decay + dt_bias), optionally
//        clamped by lower_bound, expanded to [1, T*NH, Hv] FP32 (h_idx==0 gets
//        log_decay, h_idx>0 gets 0.0f).
//     2. beta_logits.float().sigmoid(), transposed & expanded to [1, T*NH, Hv] FP32.
//     3. Householder q processing:
//        - compact_q=False (default): expand q [T, Hk, Dk] -> out_q [1, T*NH, Hk, Dk]
//          BF16 (h_idx < NH-1 zeroed with coalesced STG.128, h_idx == NH-1 optionally
//          L2-normalized with eps=1e-6 matching FLA l2norm_fwd).
//        - compact_q=True: output compact out_q [T, Hk, Dk] BF16 (ONLY L2-normalized q,
//          zero NH-1 padding writes -> 3x less q allocation & output bandwidth for NH=3!).
//     4. Householder transpose + expand of k [T, Hk, NH, Dk] -> out_k [1, T*NH, Hk, Dk]
//        BF16 (optionally L2-normalized with eps=1e-6).
//     5. Householder transpose + expand of v [T, Hv, NH, Dv] -> out_v [1, T*NH, Hv, Dv]
//        BF16.
//
// Memory-layout specialization:
//   - Production causal_conv1d_fn(...).transpose(0, 1) produces mixed_qkv with
//     stride=(1, T_total), so q/k/v have token stride st_t == 1 and channel stride
//     st_d == T_total.
//   - For aligned st_t == 1 tiles (t0 + 32 <= T, 16B-aligned base, st_d % 8 == 0;
//     Dk == 128 or Dv == 64), each warp issues coalesced 128-bit LDG.128 (uint4)
//     loads, performs a 6-SHFL + 4-PRMT in-register 8x32 BF16 transpose, stores
//     to XOR-swizzled SMEM via 0-bank-conflict STS.128, reads back via 0-bank-conflict
//     LDS.128, runs half-warp FP32 L2-norm, and writes contiguous outputs via STG.128.
//   - For unaligned st_t == 1 tiles (e.g. odd num_decode_tokens or partial tail tile),
//     falls back to bank-conflict-free uint16_t SMEM transpose (stride 130 / 66 BF16).
//   - For st_d == 1 (dim-contiguous views), bypasses SMEM and __syncthreads()
//     entirely with direct aligned 128-bit LDG.128 + STG.128 (or 32-bit fallback).
//   - Supports arbitrary non-contiguous strides, any NH >= 1, any Hk/Hv/Dk/Dv,
//     BF16 or FP32 decay/beta_logits, 0/0/0 ptxas spills on sm_120a, CUDA-graph safe.
//
// PyBind11 module (_flan_gdp_prefill_C):
//   gdp_prefill_fused_expand_l2norm_sm120(
//       q, k, v, decay, beta_logits, a_log, dt_bias,
//       lower_bound, has_lower_bound, l2norm_eps=1e-6, do_l2norm=True, compact_q=False)
//   -> (q_out, k_exp, v_exp, g_exp, beta_exp)

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <torch/extension.h>

#include <cmath>
#include <cstdint>
#include <tuple>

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
}
