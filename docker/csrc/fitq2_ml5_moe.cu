// SPDX-License-Identifier: Apache-2.0
// SM120 (RTX 5090) FITQ 2.0 mixed-code (fq2p5/fq3/fq3p5/fq4) fused non-gated MoE kernels
// for Mistral 5 NemoChonk Nano (output-major TP2 pre-packed pools, FP32 srow*unit,
// pre-rotated shared x[M, 768], factored centre, Split-K W2, and single-launch mixed-code prefill).
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <c10/cuda/CUDAStream.h>
#include <torch/extension.h>
#include <cstdint>
#include <cmath>

namespace flan_fitq2 {

enum CodeId : int {
  kFq2p5 = 3,
  kFq3   = 4,
  kFq3p5 = 5,
  kFq4   = 6,
};

template <int kCode>
struct Fq2Spec;

template <>
struct Fq2Spec<kFq2p5> {
  static constexpr int kW = 20;
  static constexpr int kWc = 20;
  static constexpr int kL = 32;
  static constexpr int kSc = 10;
  static constexpr int kFBits = 0;
  static constexpr int kDeltaShift = 0;
  static constexpr int kMode = 2;  // Q3
  static constexpr float kCentre = 22.5f;
};

template <>
struct Fq2Spec<kFq3> {
  static constexpr int kW = 24;
  static constexpr int kWc = 16;
  static constexpr int kL = 32;
  static constexpr int kSc = 8;
  static constexpr int kFBits = 1;
  static constexpr int kDeltaShift = 3;  // delta = 8
  static constexpr int kMode = 1;        // Q2 + 1f
  static constexpr float kCentre = 19.0f;
};

template <>
struct Fq2Spec<kFq3p5> {
  static constexpr int kW = 28;
  static constexpr int kWc = 12;
  static constexpr int kL = 24;
  static constexpr int kSc = 6;
  static constexpr int kFBits = 2;
  static constexpr int kDeltaShift = 2;  // delta = 4
  static constexpr int kMode = 1;        // Q2 + 2f
  static constexpr float kCentre = 21.0f;
};

template <>
struct Fq2Spec<kFq4> {
  static constexpr int kW = 32;
  static constexpr int kWc = 16;
  static constexpr int kL = 32;
  static constexpr int kSc = 8;
  static constexpr int kFBits = 2;
  static constexpr int kDeltaShift = 2;  // delta = 4
  static constexpr int kMode = 2;        // Q3 + 2f
  static constexpr float kCentre = 28.5f;
};

__device__ __forceinline__ uint32_t k0_for_phase(int ph) {
  return ph == 0 ? 0xA4B0A0D3u
       : ph == 1 ? 0x56A38BFBu
       : ph == 2 ? 0x67BC822Du
                 : 0xED744423u;
}

__device__ __forceinline__ uint32_t k1_for_phase(int ph) {
  return ph == 0 ? 0xCA260199u
       : ph == 1 ? 0xE0A3BAE7u
       : ph == 2 ? 0x30541CA5u
                 : 0x6764AA37u;
}

__device__ __forceinline__ uint32_t q2_word(uint32_t X) {
  const uint32_t h = (X >> 4) & 0x0F0F0F0Fu;
  uint32_t r;
  asm("mad.lo.u32 %0, %1, 0xFFFFFFF1, %2;" : "=r"(r) : "r"(h), "r"(X));
  return r;
}

// Precomputed lane-constant addressing for one 16x16 FITQ 2.0 tile (t_lo = lane, t_hi = lane + 32).
template <int kCode>
struct LaneTileAddr {
  using S = Fq2Spec<kCode>;
  int cw0_lo, cw1_lo, cw0_hi, cw1_hi;
  int c_sh;
  int fw_lo, fw_hi;
  int f_rot;
  uint32_t K0, K1;

  __device__ __forceinline__ explicit LaneTileAddr(int lane) {
    constexpr int kB = 32 * S::kWc;
    constexpr int kHalfWc = S::kWc >> 1;
    int b0 = (lane + 1) * S::kSc - S::kL;
    if (b0 < 0) b0 += kB;
    const int w0 = b0 >> 5;
    const int w1 = (w0 + 1 < S::kWc) ? (w0 + 1) : 0;
    cw0_lo = w0;
    cw1_lo = w1;
    cw0_hi = (w0 + kHalfWc < S::kWc) ? (w0 + kHalfWc) : (w0 - kHalfWc);
    cw1_hi = (w1 + kHalfWc < S::kWc) ? (w1 + kHalfWc) : (w1 - kHalfWc);
    c_sh = b0 & 31;

    if constexpr (S::kFBits == 1) {
      fw_lo = S::kWc + (lane >> 3);
      fw_hi = fw_lo + 4;
      f_rot = (S::kDeltaShift - (lane & 7)) & 31;
    } else if constexpr (S::kFBits == 2) {
      fw_lo = S::kWc + (lane >> 2);
      fw_hi = fw_lo + 8;
      f_rot = (S::kDeltaShift - 2 * (lane & 3)) & 31;
    } else {
      fw_lo = 0;
      fw_hi = 0;
      f_rot = 0;
    }

    const int ph = lane & 3;
    K0 = k0_for_phase(ph);
    K1 = (S::kMode == 2) ? k1_for_phase(ph) : 0u;
  }

  __device__ __forceinline__ void decode_pair(
      const uint32_t* __restrict__ tile, uint32_t& w_lo, uint32_t& w_hi) const {
    uint32_t st0 = __funnelshift_l(tile[cw1_lo], tile[cw0_lo], c_sh);
    uint32_t st1 = __funnelshift_l(tile[cw1_hi], tile[cw0_hi], c_sh);
    if constexpr (S::kL < 32) {
      st0 >>= (32 - S::kL);
      st1 >>= (32 - S::kL);
    }
    uint32_t c0, c1;
    if constexpr (S::kMode == 1) {
      c0 = q2_word(st0 * K0);
      c1 = q2_word(st1 * K0);
    } else {
      c0 = q2_word(st0 * K0) + ((st0 * K1) & 0x0F0F0F0Fu);
      c1 = q2_word(st1 * K0) + ((st1 * K1) & 0x0F0F0F0Fu);
    }
    if constexpr (S::kFBits == 1) {
      const uint32_t raw0 = tile[fw_lo];
      const uint32_t raw1 = tile[fw_hi];
      w_lo = c0 + (__funnelshift_l(raw0, raw0, f_rot) & 0x08080808u);
      w_hi = c1 + (__funnelshift_l(raw1, raw1, f_rot) & 0x08080808u);
    } else if constexpr (S::kFBits == 2) {
      const uint32_t raw0 = tile[fw_lo];
      const uint32_t raw1 = tile[fw_hi];
      w_lo = c0 + (__funnelshift_l(raw0, raw0, f_rot) & 0x0C0C0C0Cu);
      w_hi = c1 + (__funnelshift_l(raw1, raw1, f_rot) & 0x0C0C0C0Cu);
    } else {
      w_lo = c0;
      w_hi = c1;
    }
  }
};

// In-place Sylvester Hadamard H_128 on contiguous blocks of length 128 covering [0..len).
// All 256 threads cooperate; uses warp-shuffle H_32 + register H_4 (zero __syncthreads() during H_128!).
__device__ __forceinline__ void hadamard128_smem_inplace(float* smem, int len) {
  __syncthreads();
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int num_warps = blockDim.x >> 5;  // 8
  const int num_blocks128 = len >> 7;
  constexpr float kInvSqrt128 = 0.08838834764831845f;
  for (int b = warp; b < num_blocks128; b += num_warps) {
    float* blk = smem + (b << 7);
    float v0 = blk[lane];
    float v1 = blk[lane + 32];
    float v2 = blk[lane + 64];
    float v3 = blk[lane + 96];
    #pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
      const float sign = (lane & off) ? -1.0f : 1.0f;
      v0 = sign * v0 + __shfl_xor_sync(0xFFFFFFFFu, v0, off);
      v1 = sign * v1 + __shfl_xor_sync(0xFFFFFFFFu, v1, off);
      v2 = sign * v2 + __shfl_xor_sync(0xFFFFFFFFu, v2, off);
      v3 = sign * v3 + __shfl_xor_sync(0xFFFFFFFFu, v3, off);
    }
    const float t0 = v0 + v1;
    const float t1 = v0 - v1;
    const float t2 = v2 + v3;
    const float t3 = v2 - v3;
    blk[lane]      = (t0 + t2) * kInvSqrt128;
    blk[lane + 32] = (t1 + t3) * kInvSqrt128;
    blk[lane + 64] = (t0 - t2) * kInvSqrt128;
    blk[lane + 96] = (t1 - t3) * kInvSqrt128;
  }
  __syncthreads();
}

// ============================================================================
// Decode Step 0: Pre-rotate x[M, H] once per layer with shared w1_suh + H_128
// and compute sum_x[M] for factored-centre GEMV.
// Grid: (M,), Block: 256
// ============================================================================
__global__ void fitq2_prerot_x_kernel(
    const __nv_bfloat16* __restrict__ x,     // [M, H]
    const __half* __restrict__ w1_suh,       // [H]
    float* __restrict__ x_rot,               // [M, H]
    float* __restrict__ sum_x,               // [M]
    int H) {
  const int m = blockIdx.x;
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;

  extern __shared__ float sx[];
  const __nv_bfloat16* x_row = x + static_cast<int64_t>(m) * H;
  for (int i = tid; i < H; i += blockDim.x) {
    sx[i] = __bfloat162float(x_row[i]) * __half2float(w1_suh[i]);
  }
  hadamard128_smem_inplace(sx, H);

  float* dst = x_rot + static_cast<int64_t>(m) * H;
  float local_sum = 0.0f;
  for (int i = tid; i < H; i += blockDim.x) {
    const float v = sx[i];
    dst[i] = v;
    local_sum += v;
  }

  // Reduce local_sum across block
  #pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    local_sum += __shfl_xor_sync(0xFFFFFFFFu, local_sum, off);
  }
  __shared__ float warp_sums[8];
  if (lane == 0) warp_sums[warp] = local_sum;
  __syncthreads();
  if (warp == 0) {
    float s = (lane < 8) ? warp_sums[lane] : 0.0f;
    #pragma unroll
    for (int off = 4; off > 0; off >>= 1) {
      s += __shfl_xor_sync(0xFFFFFFFFu, s, off);
    }
    if (lane == 0) sum_x[m] = s;
  }
}

// Inner K-loop helper for one warp (16 output rows) over output-major tiles [N/16, K/16, kW].
template <int kCode>
__device__ __forceinline__ void fitq2_warp_dot_k(
    const uint32_t* __restrict__ exp_ntile_base,  // points to [n_tile, kt_start, 0]
    uint32_t* __restrict__ my_tile,
    const float* __restrict__ sx,
    int kt_part,
    int lane,
    float sum_x_part,
    float& out_lo,
    float& out_hi) {
  using S = Fq2Spec<kCode>;
  const LaneTileAddr<kCode> addr(lane);
  const int k_sub = (lane & 3) * 4;
  float acc_lo = 0.0f;
  float acc_hi = 0.0f;

  for (int lkt = 0; lkt < kt_part; ++lkt) {
    const uint32_t* gtile = exp_ntile_base + static_cast<int64_t>(lkt) * S::kW;
    if (lane < S::kW) {
      my_tile[lane] = gtile[lane];
    }
    __syncwarp();

    uint32_t w_lo, w_hi;
    addr.decode_pair(my_tile, w_lo, w_hi);

    const float4 xv = *reinterpret_cast<const float4*>(sx + (lkt << 4) + k_sub);

    acc_lo = fmaf(static_cast<float>(w_lo & 0xFFu), xv.x, acc_lo);
    acc_lo = fmaf(static_cast<float>((w_lo >> 8) & 0xFFu), xv.y, acc_lo);
    acc_lo = fmaf(static_cast<float>((w_lo >> 16) & 0xFFu), xv.z, acc_lo);
    acc_lo = fmaf(static_cast<float>((w_lo >> 24) & 0xFFu), xv.w, acc_lo);

    acc_hi = fmaf(static_cast<float>(w_hi & 0xFFu), xv.x, acc_hi);
    acc_hi = fmaf(static_cast<float>((w_hi >> 8) & 0xFFu), xv.y, acc_hi);
    acc_hi = fmaf(static_cast<float>((w_hi >> 16) & 0xFFu), xv.z, acc_hi);
    acc_hi = fmaf(static_cast<float>((w_hi >> 24) & 0xFFu), xv.w, acc_hi);
    __syncwarp();
  }

  acc_lo += __shfl_xor_sync(0xFFFFFFFFu, acc_lo, 1);
  acc_lo += __shfl_xor_sync(0xFFFFFFFFu, acc_lo, 2);
  acc_hi += __shfl_xor_sync(0xFFFFFFFFu, acc_hi, 1);
  acc_hi += __shfl_xor_sync(0xFFFFFFFFu, acc_hi, 2);

  const float c_bias = S::kCentre * sum_x_part;
  out_lo = acc_lo - c_bias;
  out_hi = acc_hi - c_bias;
}

// ============================================================================
// Decode Step 1: Fused mixed-code W1 kernel
//   Uses pre-rotated x_rot[M, H] (shared suh) or falls back to per-expert suh + H_128.
//   y_rot = W1_tilde[e] @ x_rot
//   y     = svh_masked[e] * H_128(srow_u[e] * y_rot)
//   mid   = clamped_relu2(y, clamp_scale)
// Grid: (N / 128, M * topk), Block: 256 (8 warps = 128 output rows)
// ============================================================================
__global__ void fitq2_ml5_w1_kernel(
    const float* __restrict__ x_rot,         // [M, K] (if shared suh) or nullptr
    const float* __restrict__ sum_x,         // [M] (if shared suh) or nullptr
    const __nv_bfloat16* __restrict__ x_raw, // [M, K] (fallback if per-expert suh)
    const int32_t* __restrict__ topk_ids,    // [M, topk]
    const uint32_t* __restrict__ w1_pool,    // flat TP-local output-major pool
    const int64_t* __restrict__ w1_offsets,  // [E] word offsets in w1_pool
    const int32_t* __restrict__ w1_codes,    // [E] code_id in {3,4,5,6}
    const float* __restrict__ w1_srow_u,     // [E, N] FP32 srow * unit
    const __half* __restrict__ w1_suh,       // [E, K] if per-expert, unused if x_rot != nullptr
    const __half* __restrict__ w1_svh,       // [E, N] (+/-1 or 0 with output_mask folded in)
    __nv_bfloat16* __restrict__ mid,         // [M, topk, N]
    int M, int topk, int K, int N,
    float clamp_scale, float inv_clamp_scale) {
  const int assign = blockIdx.y;
  const int m = assign / topk;
  const int e = topk_ids[assign];
  const int n_block = blockIdx.x * 128;
  if (e < 0) {
    __nv_bfloat16* dst = mid + static_cast<int64_t>(assign) * N + n_block;
    for (int i = threadIdx.x; i < 128; i += blockDim.x) {
      dst[i] = __float2bfloat16(0.0f);
    }
    return;
  }

  extern __shared__ float smem[];
  float* sx = smem;                                          // [K]
  float* sy = sx + K;                                        // [128]
  uint32_t* stiles = reinterpret_cast<uint32_t*>(sy + 128);  // [8 * 32]

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;

  float sx_sum;
  if (x_rot != nullptr) {
    // Fast path: coalesced float4 load of pre-rotated x_rot[m]
    const float4* src4 = reinterpret_cast<const float4*>(x_rot + static_cast<int64_t>(m) * K);
    float4* dst4 = reinterpret_cast<float4*>(sx);
    const int k4 = K >> 2;
    for (int i = tid; i < k4; i += blockDim.x) {
      dst4[i] = src4[i];
    }
    __syncthreads();
    sx_sum = sum_x[m];
  } else {
    const __nv_bfloat16* x_row = x_raw + static_cast<int64_t>(m) * K;
    const __half* suh_row = w1_suh + static_cast<int64_t>(e) * K;
    for (int i = tid; i < K; i += blockDim.x) {
      sx[i] = __bfloat162float(x_row[i]) * __half2float(suh_row[i]);
    }
    hadamard128_smem_inplace(sx, K);
    float ls = 0.0f;
    for (int i = tid; i < K; i += blockDim.x) ls += sx[i];
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) ls += __shfl_xor_sync(0xFFFFFFFFu, ls, off);
    __shared__ float wsums[8];
    if (lane == 0) wsums[warp] = ls;
    __syncthreads();
    float tot = (lane < 8) ? wsums[lane] : 0.0f;
    #pragma unroll
    for (int off = 4; off > 0; off >>= 1) tot += __shfl_xor_sync(0xFFFFFFFFu, tot, off);
    sx_sum = __shfl_sync(0xFFFFFFFFu, tot, 0);
  }

  const int n_tile = blockIdx.x * 8 + warp;
  const int k_tiles = K >> 4;
  const int code = w1_codes[e];
  const uint32_t* exp_base = w1_pool + w1_offsets[e];
  uint32_t* my_tile = stiles + warp * 32;

  float acc_lo = 0.0f, acc_hi = 0.0f;
  switch (code) {
    case kFq2p5:
      fitq2_warp_dot_k<kFq2p5>(
          exp_base + static_cast<int64_t>(n_tile) * k_tiles * 20,
          my_tile, sx, k_tiles, lane, sx_sum, acc_lo, acc_hi);
      break;
    case kFq3:
      fitq2_warp_dot_k<kFq3>(
          exp_base + static_cast<int64_t>(n_tile) * k_tiles * 24,
          my_tile, sx, k_tiles, lane, sx_sum, acc_lo, acc_hi);
      break;
    case kFq3p5:
      fitq2_warp_dot_k<kFq3p5>(
          exp_base + static_cast<int64_t>(n_tile) * k_tiles * 28,
          my_tile, sx, k_tiles, lane, sx_sum, acc_lo, acc_hi);
      break;
    case kFq4:
      fitq2_warp_dot_k<kFq4>(
          exp_base + static_cast<int64_t>(n_tile) * k_tiles * 32,
          my_tile, sx, k_tiles, lane, sx_sum, acc_lo, acc_hi);
      break;
  }

  const int r_lo = lane >> 2;
  const int r_hi = r_lo + 8;
  if ((lane & 3) == 0) {
    const float* sr = w1_srow_u + static_cast<int64_t>(e) * N + n_tile * 16;
    sy[warp * 16 + r_lo] = acc_lo * sr[r_lo];
    sy[warp * 16 + r_hi] = acc_hi * sr[r_hi];
  }
  __syncthreads();

  // Single-warp H_128 on sy[128] + svh (with output_mask folded in) + clamped_relu2
  if (warp == 0) {
    constexpr float kInvSqrt128 = 0.08838834764831845f;
    float v0 = sy[lane];
    float v1 = sy[lane + 32];
    float v2 = sy[lane + 64];
    float v3 = sy[lane + 96];
    #pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
      const float sign = (lane & off) ? -1.0f : 1.0f;
      v0 = sign * v0 + __shfl_xor_sync(0xFFFFFFFFu, v0, off);
      v1 = sign * v1 + __shfl_xor_sync(0xFFFFFFFFu, v1, off);
      v2 = sign * v2 + __shfl_xor_sync(0xFFFFFFFFu, v2, off);
      v3 = sign * v3 + __shfl_xor_sync(0xFFFFFFFFu, v3, off);
    }
    const float t0 = v0 + v1;
    const float t1 = v0 - v1;
    const float t2 = v2 + v3;
    const float t3 = v2 - v3;
    const float vals[4] = {
        (t0 + t2) * kInvSqrt128,
        (t1 + t3) * kInvSqrt128,
        (t0 - t2) * kInvSqrt128,
        (t1 - t3) * kInvSqrt128,
    };
    const __half* svh_row = w1_svh + static_cast<int64_t>(e) * N + n_block;
    __nv_bfloat16* dst = mid + static_cast<int64_t>(assign) * N + n_block;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
      const int idx = lane + j * 32;
      const float y = vals[j] * __half2float(svh_row[idx]);
      const float c = clamp_scale * tanhf(y * inv_clamp_scale);
      const float r = fmaxf(0.0f, c);
      dst[idx] = __float2bfloat16(r * r);
    }
  }
}

// ============================================================================
// Decode Step 2: Fused mixed-code Split-K W2 kernel
//   mid_rot = H_128(w2_suh[e, k_off..] * mid[assign, k_off..])
//   y_rot   = W2_tilde[e, :, kt_start..kt_start+kt_part] @ mid_rot
//   y       = topk_weight[assign] * svh[e] * H_128(srow_u[e] * y_rot)
//   out_f32[m, n] += y  (atomicAdd)
// Grid: (N / 128, M * topk, k_splits), Block: 256
// ============================================================================
__global__ void fitq2_ml5_w2_kernel(
    const __nv_bfloat16* __restrict__ mid,   // [M, topk, K]
    const int32_t* __restrict__ topk_ids,    // [M, topk]
    const float* __restrict__ topk_weights,  // [M, topk]
    const uint32_t* __restrict__ w2_pool,    // flat TP-local output-major pool
    const int64_t* __restrict__ w2_offsets,  // [E] word offsets in w2_pool
    const int32_t* __restrict__ w2_codes,    // [E] code_id in {3,4,5,6}
    const float* __restrict__ w2_srow_u,     // [E, N] FP32 srow * unit
    const __half* __restrict__ w2_suh,       // [E, K]
    const __half* __restrict__ w2_svh,       // [E, N]
    float* __restrict__ out_f32,             // [M, N] zero-initialized
    int M, int topk, int K, int N, int k_splits) {
  const int assign = blockIdx.y;
  const int m = assign / topk;
  const int e = topk_ids[assign];
  if (e < 0) return;

  const int k_part = K / k_splits;
  const int k_off = blockIdx.z * k_part;

  extern __shared__ float smem[];
  float* sx = smem;                                          // [k_part]
  float* sy = sx + k_part;                                   // [128]
  uint32_t* stiles = reinterpret_cast<uint32_t*>(sy + 128);  // [8 * 32]

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;

  const __nv_bfloat16* mid_row = mid + static_cast<int64_t>(assign) * K + k_off;
  const __half* suh_row = w2_suh + static_cast<int64_t>(e) * K + k_off;
  for (int i = tid; i < k_part; i += blockDim.x) {
    sx[i] = __bfloat162float(mid_row[i]) * __half2float(suh_row[i]);
  }
  hadamard128_smem_inplace(sx, k_part);

  // Compute sum of sx[0..k_part) for factored centre
  float ls = 0.0f;
  for (int i = tid; i < k_part; i += blockDim.x) ls += sx[i];
  #pragma unroll
  for (int off = 16; off > 0; off >>= 1) ls += __shfl_xor_sync(0xFFFFFFFFu, ls, off);
  __shared__ float wsums[8];
  if (lane == 0) wsums[warp] = ls;
  __syncthreads();
  float tot = (lane < 8) ? wsums[lane] : 0.0f;
  #pragma unroll
  for (int off = 4; off > 0; off >>= 1) tot += __shfl_xor_sync(0xFFFFFFFFu, tot, off);
  const float sx_sum = __shfl_sync(0xFFFFFFFFu, tot, 0);

  const int n_tile = blockIdx.x * 8 + warp;
  const int k_tiles = K >> 4;
  const int kt_start = k_off >> 4;
  const int kt_part = k_part >> 4;
  const int code = w2_codes[e];
  const uint32_t* exp_base = w2_pool + w2_offsets[e];
  uint32_t* my_tile = stiles + warp * 32;

  float acc_lo = 0.0f, acc_hi = 0.0f;
  const int64_t tile_off = static_cast<int64_t>(n_tile) * k_tiles + kt_start;
  switch (code) {
    case kFq2p5:
      fitq2_warp_dot_k<kFq2p5>(
          exp_base + tile_off * 20, my_tile, sx, kt_part, lane, sx_sum, acc_lo, acc_hi);
      break;
    case kFq3:
      fitq2_warp_dot_k<kFq3>(
          exp_base + tile_off * 24, my_tile, sx, kt_part, lane, sx_sum, acc_lo, acc_hi);
      break;
    case kFq3p5:
      fitq2_warp_dot_k<kFq3p5>(
          exp_base + tile_off * 28, my_tile, sx, kt_part, lane, sx_sum, acc_lo, acc_hi);
      break;
    case kFq4:
      fitq2_warp_dot_k<kFq4>(
          exp_base + tile_off * 32, my_tile, sx, kt_part, lane, sx_sum, acc_lo, acc_hi);
      break;
  }

  const int r_lo = lane >> 2;
  const int r_hi = r_lo + 8;
  if ((lane & 3) == 0) {
    const float* sr = w2_srow_u + static_cast<int64_t>(e) * N + n_tile * 16;
    sy[warp * 16 + r_lo] = acc_lo * sr[r_lo];
    sy[warp * 16 + r_hi] = acc_hi * sr[r_hi];
  }
  __syncthreads();

  if (warp == 0) {
    constexpr float kInvSqrt128 = 0.08838834764831845f;
    float v0 = sy[lane];
    float v1 = sy[lane + 32];
    float v2 = sy[lane + 64];
    float v3 = sy[lane + 96];
    #pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
      const float sign = (lane & off) ? -1.0f : 1.0f;
      v0 = sign * v0 + __shfl_xor_sync(0xFFFFFFFFu, v0, off);
      v1 = sign * v1 + __shfl_xor_sync(0xFFFFFFFFu, v1, off);
      v2 = sign * v2 + __shfl_xor_sync(0xFFFFFFFFu, v2, off);
      v3 = sign * v3 + __shfl_xor_sync(0xFFFFFFFFu, v3, off);
    }
    const float t0 = v0 + v1;
    const float t1 = v0 - v1;
    const float t2 = v2 + v3;
    const float t3 = v2 - v3;
    const float rw = topk_weights[assign] * kInvSqrt128;
    const float vals[4] = {
        (t0 + t2) * rw,
        (t1 + t3) * rw,
        (t0 - t2) * rw,
        (t1 - t3) * rw,
    };
    const int n_block = blockIdx.x * 128;
    const __half* svh_row = w2_svh + static_cast<int64_t>(e) * N + n_block;
    float* dst = out_f32 + static_cast<int64_t>(m) * N + n_block;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
      const int idx = lane + j * 32;
      atomicAdd(&dst[idx], vals[j] * __half2float(svh_row[idx]));
    }
  }
}

void fitq2_ml5_moe_forward(
    const torch::Tensor& x,
    const torch::Tensor& topk_ids,
    const torch::Tensor& topk_weights,
    const torch::Tensor& w1_pool,
    const torch::Tensor& w1_offsets,
    const torch::Tensor& w1_codes,
    const torch::Tensor& w1_srow_u,
    const torch::Tensor& w1_suh,
    const torch::Tensor& w1_svh,
    const torch::Tensor& w2_pool,
    const torch::Tensor& w2_offsets,
    const torch::Tensor& w2_codes,
    const torch::Tensor& w2_srow_u,
    const torch::Tensor& w2_suh,
    const torch::Tensor& w2_svh,
    double clamp_scale,
    torch::Tensor& out,
    int64_t w2_k_splits_override) {
  const int M = static_cast<int>(x.size(0));
  const int H = static_cast<int>(x.size(1));
  const int topk = static_cast<int>(topk_ids.size(1));
  const int I = static_cast<int>(w1_srow_u.size(1));
  if (M == 0) return;

  const cudaStream_t stream = c10::cuda::getCurrentCUDAStream().stream();
  auto mid = torch::empty({M, topk, I}, x.options());
  auto out_f32 = torch::zeros({M, H}, x.options().dtype(torch::kFloat32));

  // Step 0: pre-rotate x[M, H] once if w1_suh is shared across experts
  torch::Tensor x_rot_buf, sum_x_buf;
  const float* x_rot_ptr = nullptr;
  const float* sum_x_ptr = nullptr;
  if (w1_suh.dim() == 1) {
    x_rot_buf = torch::empty({M, H}, x.options().dtype(torch::kFloat32));
    sum_x_buf = torch::empty({M}, x.options().dtype(torch::kFloat32));
    fitq2_prerot_x_kernel<<<M, 256, H * sizeof(float), stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()),
        reinterpret_cast<const __half*>(w1_suh.data_ptr()),
        x_rot_buf.data_ptr<float>(),
        sum_x_buf.data_ptr<float>(),
        H);
    x_rot_ptr = x_rot_buf.data_ptr<float>();
    sum_x_ptr = sum_x_buf.data_ptr<float>();
  }

  // Step 1: W1
  {
    const dim3 grid(I / 128, M * topk);
    const size_t smem_bytes = (H + 128) * sizeof(float) + 8 * 32 * sizeof(uint32_t);
    const float cs = static_cast<float>(clamp_scale);
    fitq2_ml5_w1_kernel<<<grid, 256, smem_bytes, stream>>>(
        x_rot_ptr,
        sum_x_ptr,
        reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()),
        topk_ids.data_ptr<int32_t>(),
        reinterpret_cast<const uint32_t*>(w1_pool.data_ptr()),
        w1_offsets.data_ptr<int64_t>(),
        w1_codes.data_ptr<int32_t>(),
        w1_srow_u.data_ptr<float>(),
        reinterpret_cast<const __half*>(w1_suh.data_ptr()),
        reinterpret_cast<const __half*>(w1_svh.data_ptr()),
        reinterpret_cast<__nv_bfloat16*>(mid.data_ptr()),
        M, topk, H, I, cs, 1.0f / cs);
  }

  // Step 2: Split-K W2
  {
    int k_splits;
    if (w2_k_splits_override > 0) {
      k_splits = static_cast<int>(w2_k_splits_override);
    } else if (M <= 4 && I >= 2048 && (I % 512) == 0) {
      k_splits = 4;
    } else if (M <= 16 && I >= 1024 && (I % 256) == 0) {
      k_splits = 2;
    } else {
      k_splits = 1;
    }
    const int k_part = I / k_splits;
    const dim3 grid(H / 128, M * topk, k_splits);
    const size_t smem_bytes = (k_part + 128) * sizeof(float) + 8 * 32 * sizeof(uint32_t);
    fitq2_ml5_w2_kernel<<<grid, 256, smem_bytes, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(mid.data_ptr()),
        topk_ids.data_ptr<int32_t>(),
        topk_weights.data_ptr<float>(),
        reinterpret_cast<const uint32_t*>(w2_pool.data_ptr()),
        w2_offsets.data_ptr<int64_t>(),
        w2_codes.data_ptr<int32_t>(),
        w2_srow_u.data_ptr<float>(),
        reinterpret_cast<const __half*>(w2_suh.data_ptr()),
        reinterpret_cast<const __half*>(w2_svh.data_ptr()),
        out_f32.data_ptr<float>(),
        M, topk, I, H, k_splits);
  }

  out.copy_(out_f32);
}

// ============================================================================
// Prefill helpers: batched H_128 + optional clamped_relu2, and single-launch
// mixed-code dequant from flat output-major pool to BF16 [A, N, K].
// ============================================================================
__global__ void fitq2_had_rows_kernel(
    const __nv_bfloat16* __restrict__ x,      // [R, K]
    const int32_t* __restrict__ row_expert,   // [R] or nullptr
    const __half* __restrict__ suh,           // [K] or [E, K]
    __nv_bfloat16* __restrict__ out,          // [R, K]
    int K, float clamp_scale, float inv_clamp_scale) {
  const int r = blockIdx.x;
  const int tid = threadIdx.x;
  extern __shared__ float sx[];
  const __nv_bfloat16* x_row = x + static_cast<int64_t>(r) * K;
  const __half* suh_row = (row_expert != nullptr)
      ? (suh + static_cast<int64_t>(row_expert[r]) * K)
      : suh;
  if (clamp_scale > 0.0f) {
    for (int i = tid; i < K; i += blockDim.x) {
      const float v = __bfloat162float(x_row[i]);
      const float c = clamp_scale * tanhf(v * inv_clamp_scale);
      const float relu = fmaxf(c, 0.0f);
      sx[i] = (relu * relu) * __half2float(suh_row[i]);
    }
  } else {
    for (int i = tid; i < K; i += blockDim.x) {
      sx[i] = __bfloat162float(x_row[i]) * __half2float(suh_row[i]);
    }
  }
  hadamard128_smem_inplace(sx, K);
  __nv_bfloat16* out_row = out + static_cast<int64_t>(r) * K;
  for (int i = tid; i < K; i += blockDim.x) {
    out_row[i] = __float2bfloat16(sx[i]);
  }
}

template <int kCode>
__device__ __forceinline__ void dequant_warp_tile_to_colbuf(
    const uint32_t* __restrict__ g_tile,
    uint32_t* __restrict__ w_tile,
    const float* __restrict__ e_srow_u,
    float* __restrict__ col_buf,
    int warp, int lane, int col_stride) {
  using S = Fq2Spec<kCode>;
  if (lane < S::kW) {
    w_tile[lane] = g_tile[lane];
  }
  __syncwarp();

  const LaneTileAddr<kCode> addr(lane);
  uint32_t w_lo, w_hi;
  addr.decode_pair(w_tile, w_lo, w_hi);

  const int c_base = (lane & 3) * 4;
  const int r0 = warp * 16 + (lane >> 2);
  const int r1 = r0 + 8;
  const float sc0 = e_srow_u[r0];
  const float sc1 = e_srow_u[r1];

  #pragma unroll
  for (int j = 0; j < 4; ++j) {
    const float b0 = static_cast<float>((w_lo >> (j * 8)) & 0xFFu);
    const float b1 = static_cast<float>((w_hi >> (j * 8)) & 0xFFu);
    col_buf[(c_base + j) * col_stride + r0] = (b0 - S::kCentre) * sc0;
    col_buf[(c_base + j) * col_stride + r1] = (b1 - S::kCentre) * sc1;
  }
}

// Grid: (N / 128, K / 16, A), Block: 256 (8 warps)
__global__ void fitq2_dequant_tiles_bf16_kernel(
    const int32_t* __restrict__ active_e,     // [A]
    const uint32_t* __restrict__ w_pool,      // flat output-major pool
    const int64_t* __restrict__ w_offsets,    // [E]
    const int32_t* __restrict__ w_codes,      // [E]
    const float* __restrict__ srow_u,         // [E, N] FP32 srow * unit
    const __half* __restrict__ svh,           // [E, N] (with output_mask folded in)
    __nv_bfloat16* __restrict__ w_out,        // [A, N, K]
    int N, int K) {
  const int a = blockIdx.z;
  const int e = active_e[a];
  const int n_blk = blockIdx.x;
  const int tk = blockIdx.y;
  const int n_base = n_blk * 128;
  const int k_base = tk * 16;

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;

  constexpr int kColStride = 132;
  extern __shared__ float smem[];
  float* col_buf = smem;  // [16 * 132]
  uint32_t* stiles = reinterpret_cast<uint32_t*>(col_buf + 16 * kColStride);

  const int tn = n_blk * 8 + warp;
  const int tiles_k = K >> 4;
  const int64_t tile_idx = static_cast<int64_t>(tn) * tiles_k + tk;
  const int code = w_codes[e];
  const uint32_t* exp_base = w_pool + w_offsets[e];
  uint32_t* w_tile = stiles + warp * 32;
  const float* e_srow_u = srow_u + static_cast<int64_t>(e) * N + n_base;

  switch (code) {
    case kFq2p5:
      dequant_warp_tile_to_colbuf<kFq2p5>(
          exp_base + tile_idx * 20, w_tile, e_srow_u, col_buf, warp, lane, kColStride);
      break;
    case kFq3:
      dequant_warp_tile_to_colbuf<kFq3>(
          exp_base + tile_idx * 24, w_tile, e_srow_u, col_buf, warp, lane, kColStride);
      break;
    case kFq3p5:
      dequant_warp_tile_to_colbuf<kFq3p5>(
          exp_base + tile_idx * 28, w_tile, e_srow_u, col_buf, warp, lane, kColStride);
      break;
    case kFq4:
      dequant_warp_tile_to_colbuf<kFq4>(
          exp_base + tile_idx * 32, w_tile, e_srow_u, col_buf, warp, lane, kColStride);
      break;
  }
  __syncthreads();

  // In-place H_128 along the 128-row axis for all 16 columns (each warp owns 2 columns)
  #pragma unroll
  for (int ci = 0; ci < 2; ++ci) {
    float* cb = col_buf + (warp * 2 + ci) * kColStride;
    float v0 = cb[lane];
    float v1 = cb[lane + 32];
    float v2 = cb[lane + 64];
    float v3 = cb[lane + 96];
    #pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
      const float sign = (lane & off) ? -1.0f : 1.0f;
      v0 = sign * v0 + __shfl_xor_sync(0xFFFFFFFFu, v0, off);
      v1 = sign * v1 + __shfl_xor_sync(0xFFFFFFFFu, v1, off);
      v2 = sign * v2 + __shfl_xor_sync(0xFFFFFFFFu, v2, off);
      v3 = sign * v3 + __shfl_xor_sync(0xFFFFFFFFu, v3, off);
    }
    const float t0 = v0 + v1;
    const float t1 = v0 - v1;
    const float t2 = v2 + v3;
    const float t3 = v2 - v3;
    cb[lane]      = t0 + t2;
    cb[lane + 32] = t1 + t3;
    cb[lane + 64] = t0 - t2;
    cb[lane + 96] = t1 - t3;
  }
  __syncthreads();

  constexpr float kInvSqrt128 = 0.08838834764831845f;
  const __half* e_svh = svh + static_cast<int64_t>(e) * N + n_base;
  __nv_bfloat16* w_base = w_out + (static_cast<int64_t>(a) * N + n_base) * K + k_base;
  const int r = tid >> 1;
  const int c0 = (tid & 1) << 3;
  const float scale_r = kInvSqrt128 * __half2float(e_svh[r]);
  __nv_bfloat162 vec[4];
  #pragma unroll
  for (int j = 0; j < 4; ++j) {
    const float v0 = col_buf[(c0 + 2 * j) * kColStride + r] * scale_r;
    const float v1 = col_buf[(c0 + 2 * j + 1) * kColStride + r] * scale_r;
    vec[j] = __floats2bfloat162_rn(v0, v1);
  }
  *reinterpret_cast<uint4*>(w_base + static_cast<int64_t>(r) * K + c0) =
      *reinterpret_cast<const uint4*>(vec);
}

void fitq2_had_rows(
    const torch::Tensor& x,
    const c10::optional<torch::Tensor>& row_expert,
    const torch::Tensor& suh,
    torch::Tensor& out,
    double clamp_scale) {
  const int R = static_cast<int>(x.size(0));
  const int K = static_cast<int>(x.size(1));
  if (R == 0) return;
  const cudaStream_t stream = c10::cuda::getCurrentCUDAStream().stream();
  const int32_t* re_ptr = row_expert.has_value() ? row_expert->data_ptr<int32_t>() : nullptr;
  const float cs = static_cast<float>(clamp_scale);
  const float inv_cs = (cs > 0.0f) ? (1.0f / cs) : 0.0f;
  fitq2_had_rows_kernel<<<R, 256, K * sizeof(float), stream>>>(
      reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()),
      re_ptr,
      reinterpret_cast<const __half*>(suh.data_ptr()),
      reinterpret_cast<__nv_bfloat16*>(out.data_ptr()),
      K, cs, inv_cs);
}

void fitq2_dequant_tiles_bf16(
    const torch::Tensor& active_e,
    const torch::Tensor& w_pool,
    const torch::Tensor& w_offsets,
    const torch::Tensor& w_codes,
    const torch::Tensor& srow_u,
    const torch::Tensor& svh,
    torch::Tensor& w_out) {
  const int A = static_cast<int>(active_e.size(0));
  if (A == 0) return;
  const int N = static_cast<int>(w_out.size(1));
  const int K = static_cast<int>(w_out.size(2));
  const cudaStream_t stream = c10::cuda::getCurrentCUDAStream().stream();
  const dim3 grid(N / 128, K / 16, A);
  const size_t smem_bytes = 16 * 132 * sizeof(float) + 8 * 32 * sizeof(uint32_t);
  fitq2_dequant_tiles_bf16_kernel<<<grid, 256, smem_bytes, stream>>>(
      active_e.data_ptr<int32_t>(),
      reinterpret_cast<const uint32_t*>(w_pool.data_ptr()),
      w_offsets.data_ptr<int64_t>(),
      w_codes.data_ptr<int32_t>(),
      srow_u.data_ptr<float>(),
      reinterpret_cast<const __half*>(svh.data_ptr()),
      reinterpret_cast<__nv_bfloat16*>(w_out.data_ptr()),
      N, K);
}

// ============================================================================
// SM120 fast MXFP8 (E4M3 + linear E8M0 per-32) decode GEMV for M <= 16.
// ============================================================================
template <int kMaxM>
__global__ void mxfp8_gemv_sm120_kernel(
    const __nv_bfloat16* __restrict__ x,          // [M, K]
    const uint8_t* __restrict__ w,                // [N, K] float8_e4m3fn
    const uint8_t* __restrict__ ws,               // [N, K/32] float8_e8m0fnu (linear)
    const __nv_bfloat16* __restrict__ bias,       // [N] or nullptr
    __nv_bfloat16* __restrict__ out,              // [M, N]
    int M, int N, int K) {
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int n = blockIdx.x * 4 + warp;
  if (n >= N) return;

  const uint8_t* w_row = w + static_cast<int64_t>(n) * K;
  const uint8_t* ws_row = ws + static_cast<int64_t>(n) * (K >> 5);

  float acc[kMaxM];
  #pragma unroll
  for (int m = 0; m < kMaxM; ++m) acc[m] = 0.0f;

  for (int k = 0; k < K; k += 512) {
    const int col = k + lane * 16;
    if (col < K) {
      const uint4 w_u4 = *reinterpret_cast<const uint4*>(w_row + col);
      const uint8_t s_u8 = ws_row[col >> 5];
      const float scale = (s_u8 == 0xFFu) ? 0.0f : __uint_as_float(static_cast<uint32_t>(s_u8) << 23);

      const uint32_t words[4] = {w_u4.x, w_u4.y, w_u4.z, w_u4.w};
      float wf[16];
      #pragma unroll
      for (int i = 0; i < 4; ++i) {
        const __half2 h0 = __half2(__nv_cvt_fp8x2_to_halfraw2(
            static_cast<__nv_fp8x2_storage_t>(words[i] & 0xFFFFu), __NV_E4M3));
        const __half2 h1 = __half2(__nv_cvt_fp8x2_to_halfraw2(
            static_cast<__nv_fp8x2_storage_t>(words[i] >> 16), __NV_E4M3));
        const float2 f0 = __half22float2(h0);
        const float2 f1 = __half22float2(h1);
        wf[i * 4 + 0] = f0.x * scale;
        wf[i * 4 + 1] = f0.y * scale;
        wf[i * 4 + 2] = f1.x * scale;
        wf[i * 4 + 3] = f1.y * scale;
      }

      #pragma unroll
      for (int m = 0; m < kMaxM; ++m) {
        if (m < M) {
          const uint4* xp = reinterpret_cast<const uint4*>(x + static_cast<int64_t>(m) * K + col);
          const uint4 x0 = xp[0];
          const uint4 x1 = xp[1];
          const __nv_bfloat162* xb0 = reinterpret_cast<const __nv_bfloat162*>(&x0);
          const __nv_bfloat162* xb1 = reinterpret_cast<const __nv_bfloat162*>(&x1);
          float sum = 0.0f;
          #pragma unroll
          for (int j = 0; j < 4; ++j) {
            const float2 fx0 = __bfloat1622float2(xb0[j]);
            const float2 fx1 = __bfloat1622float2(xb1[j]);
            sum = fmaf(wf[j * 2 + 0], fx0.x, sum);
            sum = fmaf(wf[j * 2 + 1], fx0.y, sum);
            sum = fmaf(wf[8 + j * 2 + 0], fx1.x, sum);
            sum = fmaf(wf[8 + j * 2 + 1], fx1.y, sum);
          }
          acc[m] += sum;
        }
      }
    }
  }

  const float bval = (bias != nullptr) ? __bfloat162float(bias[n]) : 0.0f;
  #pragma unroll
  for (int m = 0; m < kMaxM; ++m) {
    if (m < M) {
      float v = acc[m];
      #pragma unroll
      for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_down_sync(0xFFFFFFFFu, v, off);
      }
      if (lane == 0) {
        out[static_cast<int64_t>(m) * N + n] = __float2bfloat16(v + bval);
      }
    }
  }
}

torch::Tensor mxfp8_gemv_sm120(
    const torch::Tensor& x,
    const torch::Tensor& w,
    const torch::Tensor& ws,
    const c10::optional<torch::Tensor>& bias) {
  const int M = static_cast<int>(x.size(0));
  const int K = static_cast<int>(x.size(1));
  const int N = static_cast<int>(w.size(0));
  auto out = torch::empty({M, N}, x.options());
  if (M == 0) return out;
  const cudaStream_t stream = c10::cuda::getCurrentCUDAStream().stream();
  const dim3 grid((N + 3) / 4);
  const __nv_bfloat16* b_ptr = bias.has_value()
      ? reinterpret_cast<const __nv_bfloat16*>(bias->data_ptr())
      : nullptr;
  auto launch = [&](auto max_m_tag) {
    constexpr int kMaxM = decltype(max_m_tag)::value;
    mxfp8_gemv_sm120_kernel<kMaxM><<<grid, 128, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()),
        reinterpret_cast<const uint8_t*>(w.data_ptr()),
        reinterpret_cast<const uint8_t*>(ws.data_ptr()),
        b_ptr,
        reinterpret_cast<__nv_bfloat16*>(out.data_ptr()),
        M, N, K);
  };
  if (M == 1) launch(std::integral_constant<int, 1>{});
  else if (M <= 4) launch(std::integral_constant<int, 4>{});
  else if (M <= 8) launch(std::integral_constant<int, 8>{});
  else if (M <= 16) launch(std::integral_constant<int, 16>{});
  else TORCH_CHECK(false, "mxfp8_gemv_sm120 supports M <= 16, got ", M);
  return out;
}

}  // namespace flan_fitq2

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("fitq2_ml5_moe_forward", &flan_fitq2::fitq2_ml5_moe_forward,
        "SM120 FITQ 2.0 mixed-code fused non-gated MoE forward for Mistral 5",
        py::arg("x"), py::arg("topk_ids"), py::arg("topk_weights"),
        py::arg("w1_pool"), py::arg("w1_offsets"), py::arg("w1_codes"),
        py::arg("w1_srow_u"), py::arg("w1_suh"), py::arg("w1_svh"),
        py::arg("w2_pool"), py::arg("w2_offsets"), py::arg("w2_codes"),
        py::arg("w2_srow_u"), py::arg("w2_suh"), py::arg("w2_svh"),
        py::arg("clamp_scale"), py::arg("out"),
        py::arg("w2_k_splits_override") = 0);
  m.def("fitq2_had_rows", &flan_fitq2::fitq2_had_rows,
        "SM120 FITQ 2.0 batched H_128 row transform (optional fused clamped_relu2)",
        py::arg("x"), py::arg("row_expert"), py::arg("suh"), py::arg("out"),
        py::arg("clamp_scale") = 0.0);
  m.def("fitq2_dequant_tiles_bf16", &flan_fitq2::fitq2_dequant_tiles_bf16,
        "SM120 FITQ 2.0 single-launch mixed-code dequant to BF16");
  m.def("mxfp8_gemv_sm120", &flan_fitq2::mxfp8_gemv_sm120,
        "SM120 fast MXFP8 (E4M3 + linear E8M0) decode GEMV for M <= 16");
}
