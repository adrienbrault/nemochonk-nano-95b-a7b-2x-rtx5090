// SPDX-License-Identifier: Apache-2.0
// SM120 (RTX 5090) FITQ 2.0 mixed-code (fq2p5/fq3/fq3p5/fq4) fused non-gated MoE kernels v2
// for Mistral 5 NemoChonk Nano:
//   - Opt 1: Register-shuffle packed-tile decode (__shfl_sync) + K16 software pipelining
//   - Opt 2: Fused W2 w2_suh + register H_128 + per-128-block mid_sum in W1 epilogue
//   - Opt 3: Fused Step 0 (prerot_x + zero out_f32 + GPU expert histogram/scan/worklist),
//            multi-token (kT in {1,2,3,4}) grouped W1/W2 (CUDA-graph safe), single 256B-aligned
//            workspace, fast float4->bf162 cast kernel, UB-free in-place fitq2_had_rows
//   - Opt 4: Custom SM120 FP32 gate GEMV (fp32_gate_gemv_sm120) for [M, K] x [N, K], M <= 32
//   - Opt 5: Upgraded SM120 MXFP8 GEMV (mxfp8_gemv_sm120) with bank-conflict-free shared x,
//            8 warps/CTA (4 warps/CTA for small N), factored E8M0 scale, and __ldg loads
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <c10/cuda/CUDAStream.h>
#include <torch/extension.h>
#include <cstdint>
#include <cmath>
#include <type_traits>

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

// ============================================================================
// Opt 1: Compact 4-register register-shuffle packed-tile decode (zero SMEM,
// zero __syncwarp; packs 8 small lane/shift indices into 2 uint32s so 4-tile
// w_buf[4] prefetch fits with high occupancy and 0/0/0 spills).
// Bounds verified across all 4 codes:
//   kFq2p5: kW=20, cw* in [0,19], no fw
//   kFq3:   kW=24, cw* in [0,15], fw* in [16,23]
//   kFq3p5: kW=28, cw* in [0,11], fw* in [12,27]
//   kFq4:   kW=32, cw* in [0,15], fw* in [16,31]
// ============================================================================
template <int kCode>
struct LaneTileAddr {
  using S = Fq2Spec<kCode>;
  uint32_t pack_cw;   // [cw0_lo | cw1_lo<<8 | cw0_hi<<16 | cw1_hi<<24]
  uint32_t pack_sh;   // [c_sh | fw_lo<<8 | fw_hi<<16 | f_rot<<24]
  uint32_t K0, K1;

  __device__ __forceinline__ explicit LaneTileAddr(int lane) {
    constexpr int kB = 32 * S::kWc;
    constexpr int kHalfWc = S::kWc >> 1;
    int b0 = (lane + 1) * S::kSc - S::kL;
    if (b0 < 0) b0 += kB;
    const uint32_t w0 = static_cast<uint32_t>(b0 >> 5);
    const uint32_t w1 = (w0 + 1u < S::kWc) ? (w0 + 1u) : 0u;
    const uint32_t w0h = (w0 + kHalfWc < S::kWc) ? (w0 + kHalfWc) : (w0 - kHalfWc);
    const uint32_t w1h = (w1 + kHalfWc < S::kWc) ? (w1 + kHalfWc) : (w1 - kHalfWc);
    pack_cw = w0 | (w1 << 8) | (w0h << 16) | (w1h << 24);

    const uint32_t c_sh = static_cast<uint32_t>(b0 & 31);
    uint32_t fw_lo = 0u, fw_hi = 0u, f_rot = 0u;
    if constexpr (S::kFBits == 1) {
      fw_lo = static_cast<uint32_t>(S::kWc + (lane >> 3));
      fw_hi = fw_lo + 4u;
      f_rot = static_cast<uint32_t>((S::kDeltaShift - (lane & 7)) & 31);
    } else if constexpr (S::kFBits == 2) {
      fw_lo = static_cast<uint32_t>(S::kWc + (lane >> 2));
      fw_hi = fw_lo + 8u;
      f_rot = static_cast<uint32_t>((S::kDeltaShift - 2 * (lane & 3)) & 31);
    }
    pack_sh = c_sh | (fw_lo << 8) | (fw_hi << 16) | (f_rot << 24);

    const int ph = lane & 3;
    K0 = k0_for_phase(ph);
    K1 = (S::kMode == 2) ? k1_for_phase(ph) : 0u;
  }

  __device__ __forceinline__ void decode_pair_reg(
      uint32_t w_reg, uint32_t& w_lo, uint32_t& w_hi) const {
    const int cw0_lo = static_cast<int>(pack_cw & 0xFFu);
    const int cw1_lo = static_cast<int>((pack_cw >> 8) & 0xFFu);
    const int cw0_hi = static_cast<int>((pack_cw >> 16) & 0xFFu);
    const int cw1_hi = static_cast<int>(pack_cw >> 24);
    const int c_sh   = static_cast<int>(pack_sh & 0xFFu);

    const uint32_t t_cw0_lo = __shfl_sync(0xFFFFFFFFu, w_reg, cw0_lo);
    const uint32_t t_cw1_lo = __shfl_sync(0xFFFFFFFFu, w_reg, cw1_lo);
    const uint32_t t_cw0_hi = __shfl_sync(0xFFFFFFFFu, w_reg, cw0_hi);
    const uint32_t t_cw1_hi = __shfl_sync(0xFFFFFFFFu, w_reg, cw1_hi);
    uint32_t st0 = __funnelshift_l(t_cw1_lo, t_cw0_lo, c_sh);
    uint32_t st1 = __funnelshift_l(t_cw1_hi, t_cw0_hi, c_sh);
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
      const int fw_lo = static_cast<int>((pack_sh >> 8) & 0xFFu);
      const int fw_hi = static_cast<int>((pack_sh >> 16) & 0xFFu);
      const int f_rot = static_cast<int>(pack_sh >> 24);
      const uint32_t raw0 = __shfl_sync(0xFFFFFFFFu, w_reg, fw_lo);
      const uint32_t raw1 = __shfl_sync(0xFFFFFFFFu, w_reg, fw_hi);
      w_lo = c0 + (__funnelshift_l(raw0, raw0, f_rot) & 0x08080808u);
      w_hi = c1 + (__funnelshift_l(raw1, raw1, f_rot) & 0x08080808u);
    } else if constexpr (S::kFBits == 2) {
      const int fw_lo = static_cast<int>((pack_sh >> 8) & 0xFFu);
      const int fw_hi = static_cast<int>((pack_sh >> 16) & 0xFFu);
      const int f_rot = static_cast<int>(pack_sh >> 24);
      const uint32_t raw0 = __shfl_sync(0xFFFFFFFFu, w_reg, fw_lo);
      const uint32_t raw1 = __shfl_sync(0xFFFFFFFFu, w_reg, fw_hi);
      w_lo = c0 + (__funnelshift_l(raw0, raw0, f_rot) & 0x0C0C0C0Cu);
      w_hi = c1 + (__funnelshift_l(raw1, raw1, f_rot) & 0x0C0C0C0Cu);
    } else {
      w_lo = c0;
      w_hi = c1;
    }
  }
};

// Streaming L2 evict-first weight load (grouped) vs L2-cached read-only load (ungrouped,
// so duplicate experts across tokens in ungrouped small-M hit L2).
__device__ __forceinline__ uint32_t ld_fitq2_w_cs(const uint32_t* ptr) {
  uint32_t v;
  asm volatile("ld.global.cs.u32 %0, [%1];\n" : "=r"(v) : "l"(ptr));
  return v;
}

__device__ __forceinline__ uint32_t ld_fitq2_w_nc(const uint32_t* ptr) {
  uint32_t v;
  asm volatile("ld.global.nc.u32 %0, [%1];\n" : "=r"(v) : "l"(ptr));
  return v;
}

template <bool kStreaming>
__device__ __forceinline__ uint32_t ld_fitq2_w(const uint32_t* ptr) {
  if constexpr (kStreaming) {
    return ld_fitq2_w_cs(ptr);
  } else {
    return ld_fitq2_w_nc(ptr);
  }
}

// In-place Sylvester Hadamard H_128 on contiguous blocks of length 128 covering [0..len).
// All 256 threads cooperate; uses warp-shuffle H_32 + register H_4 (zero __syncthreads() during H_128).
__device__ __forceinline__ void hadamard128_smem_inplace(float* smem, int len) {
  __syncthreads();
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int num_warps = blockDim.x >> 5;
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

// 32-byte aligned work item for multi-token grouped W1/W2 (kT in {1, 2, 3, 4}).
struct alignas(16) WorkItem {
  int32_t expert;
  int32_t count;
  int32_t pad0;
  int32_t pad1;
  int32_t assign[4];
};

// ============================================================================
// Opt 3: Fused Step 0 kernel
//   Blocks 0..M-1:
//     - Zero out_f32[m, 0..H) with float4 stores
//     - If w1_suh != nullptr (shared 1D w1_suh): pre-rotate x[m, 0..H) -> x_rot[m], sum_x[m]
//   Block M (only when do_group == true, i.e., M > 1):
//     - GPU expert histogram -> exclusive scan -> scatter -> WorkItem worklist + *num_work
// Grid: (M + (do_group ? 1 : 0)), Block: 256
// ============================================================================
__global__ void fitq2_step0_fused_kernel(
    const __nv_bfloat16* __restrict__ x,          // [M, H]
    const __half* __restrict__ w1_suh,            // [H] if shared, else nullptr
    float* __restrict__ x_rot,                    // [M, H] if shared, else nullptr
    float* __restrict__ sum_x,                    // [M] if shared, else nullptr
    float* __restrict__ out_f32,                  // [M, H]
    const int32_t* __restrict__ topk_ids,         // [R] (used if do_group)
    int32_t* __restrict__ sorted_assign,          // [R] (used if do_group)
    WorkItem* __restrict__ worklist,              // [W_max] (used if do_group)
    int32_t* __restrict__ num_work,               // [1] (used if do_group)
    int M, int H, int R, int E) {
  const int bid = blockIdx.x;
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;

  extern __shared__ uint8_t raw_smem[];

  if (bid < M) {
    // Zero out_f32[bid, 0..H)
    float4* out4 = reinterpret_cast<float4*>(out_f32 + static_cast<int64_t>(bid) * H);
    const int h4 = H >> 2;
    const float4 z4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    for (int i = tid; i < h4; i += blockDim.x) {
      out4[i] = z4;
    }

    if (w1_suh != nullptr) {
      float* sx = reinterpret_cast<float*>(raw_smem);
      const __nv_bfloat16* x_row = x + static_cast<int64_t>(bid) * H;
      for (int i = tid; i < H; i += blockDim.x) {
        sx[i] = __bfloat162float(__ldg(x_row + i)) * __half2float(__ldg(w1_suh + i));
      }
      hadamard128_smem_inplace(sx, H);

      float4* dst4 = reinterpret_cast<float4*>(x_rot + static_cast<int64_t>(bid) * H);
      float local_sum = 0.0f;
      for (int i = tid; i < h4; i += blockDim.x) {
        const float4 v = *reinterpret_cast<const float4*>(sx + (i << 2));
        dst4[i] = v;
        local_sum += (v.x + v.y) + (v.z + v.w);
      }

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
        if (lane == 0) sum_x[bid] = s;
      }
    }
    return;
  }

  // Block M: GPU expert histogram -> exclusive scan -> scatter -> WorkItem worklist
  int32_t* s_counts   = reinterpret_cast<int32_t*>(raw_smem);
  int32_t* s_cursor   = s_counts + E;
  int32_t* s_work_off = s_cursor + E;

  for (int e = tid; e < E; e += blockDim.x) {
    s_counts[e] = 0;
  }
  __syncthreads();

  for (int i = tid; i < R; i += blockDim.x) {
    const int32_t e = __ldg(topk_ids + i);
    if (e >= 0 && e < E) {
      atomicAdd(&s_counts[e], 1);
    }
  }
  __syncthreads();

  // Chunked 256-thread exclusive scan for arbitrary E
  __shared__ int32_t warp_tot_a[8];
  __shared__ int32_t warp_tot_w[8];
  __shared__ int32_t chunk_sum_a;
  __shared__ int32_t chunk_sum_w;

  int32_t running_a = 0;
  int32_t running_w = 0;
  for (int base_e = 0; base_e < E; base_e += 256) {
    const int e = base_e + tid;
    const int32_t v_a = (e < E) ? s_counts[e] : 0;
    const int32_t v_w = (v_a + 3) >> 2;

    int32_t inc_a = v_a;
    int32_t inc_w = v_w;
    #pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
      const int32_t na = __shfl_up_sync(0xFFFFFFFFu, inc_a, off);
      const int32_t nw = __shfl_up_sync(0xFFFFFFFFu, inc_w, off);
      if (lane >= off) {
        inc_a += na;
        inc_w += nw;
      }
    }
    if (lane == 31) {
      warp_tot_a[warp] = inc_a;
      warp_tot_w[warp] = inc_w;
    }
    __syncthreads();

    if (warp == 0) {
      int32_t wa = (lane < 8) ? warp_tot_a[lane] : 0;
      int32_t ww = (lane < 8) ? warp_tot_w[lane] : 0;
      const int32_t wa0 = wa;
      const int32_t ww0 = ww;
      #pragma unroll
      for (int off = 1; off < 8; off <<= 1) {
        const int32_t na = __shfl_up_sync(0xFFFFFFFFu, wa, off);
        const int32_t nw = __shfl_up_sync(0xFFFFFFFFu, ww, off);
        if (lane >= off) {
          wa += na;
          ww += nw;
        }
      }
      if (lane < 8) {
        warp_tot_a[lane] = wa - wa0;
        warp_tot_w[lane] = ww - ww0;
      }
      if (lane == 7) {
        chunk_sum_a = wa;
        chunk_sum_w = ww;
      }
    }
    __syncthreads();

    if (e < E) {
      s_cursor[e] = running_a + warp_tot_a[warp] + (inc_a - v_a);
      s_work_off[e] = running_w + warp_tot_w[warp] + (inc_w - v_w);
    }
    running_a += chunk_sum_a;
    running_w += chunk_sum_w;
    __syncthreads();
  }

  if (tid == 0) {
    *num_work = running_w;
  }

  // Scatter assignment indices per expert
  for (int i = tid; i < R; i += blockDim.x) {
    const int32_t e = __ldg(topk_ids + i);
    if (e >= 0 && e < E) {
      const int32_t pos = atomicAdd(&s_cursor[e], 1);
      sorted_assign[pos] = i;
    }
  }
  __syncthreads();

  // Emit grouped WorkItems (up to 4 tokens per WorkItem)
  for (int e = tid; e < E; e += blockDim.x) {
    const int32_t cnt = s_counts[e];
    if (cnt > 0) {
      const int32_t base = s_cursor[e] - cnt;
      const int32_t w_base = s_work_off[e];
      const int32_t nw = (cnt + 3) >> 2;
      for (int32_t k = 0; k < nw; ++k) {
        const int32_t off = k * 4;
        const int32_t rem = cnt - off;
        const int32_t tc = (rem < 4) ? rem : 4;
        WorkItem item;
        item.expert = e;
        item.count = tc;
        item.pad0 = 0;
        item.pad1 = 0;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
          item.assign[j] = (j < tc) ? sorted_assign[base + off + j] : -1;
        }
        worklist[w_base + k] = item;
      }
    }
  }
}

// ============================================================================
// Inner stage-ahead software-pipelined multi-token warp dot + sy store
// (8-tile w_buf[8] for kT==1 ungrouped -> 51 regs / 4 CTAs/SM, 4-tile w_buf[4]
// for kT>1 grouped -> 64 regs / 4 CTAs/SM; compact register-shuffle decode, 0 spills)
// ============================================================================
template <int kCode, int kT, bool kStreamingW>
__device__ __forceinline__ void fitq2_warp_dot_and_store_sy(
    const uint32_t* __restrict__ exp_ntile_base,
    const float* __restrict__ sx,
    int sx_stride,
    int kt_part,
    int lane,
    int warp,
    const float* __restrict__ s_sx_sum,
    const float* __restrict__ sr,
    float* __restrict__ sy) {
  using S = Fq2Spec<kCode>;
  const LaneTileAddr<kCode> addr(lane);
  const int k_sub = (lane & 3) * 4;
  const bool w_lane = (lane < S::kW);

  float acc_lo[kT];
  float acc_hi[kT];
  #pragma unroll
  for (int t = 0; t < kT; ++t) {
    acc_lo[t] = 0.0f;
    acc_hi[t] = 0.0f;
  }

  // Since H % 128 == 0 and I % (128 * k_splits) == 0, kt_part = k_part / 16 is
  // always a positive multiple of 8 (so kPref=8 for kT==1 and kPref=4 for kT>1 divide evenly).
  constexpr int kPref = (kT == 1) ? 8 : 4;
  constexpr int kPrefShift = (kT == 1) ? 3 : 2;
  const int num_stages = kt_part >> kPrefShift;
  if (num_stages > 0) {
    const uint32_t* w_ptr = exp_ntile_base + lane;
    uint32_t w_buf[kPref];
    #pragma unroll
    for (int j = 0; j < kPref; ++j) {
      w_buf[j] = w_lane ? ld_fitq2_w<kStreamingW>(w_ptr + j * S::kW) : 0u;
    }
    w_ptr += kPref * S::kW;

    for (int st = 0; st < num_stages; ++st) {
      const bool has_next = (st + 1 < num_stages);
      #pragma unroll
      for (int sub = 0; sub < kPref; ++sub) {
        const uint32_t w_this = w_buf[sub];
        uint32_t w_pref = 0u;
        if (has_next && w_lane) {
          w_pref = ld_fitq2_w<kStreamingW>(w_ptr + sub * S::kW);
        }

        uint32_t w_lo, w_hi;
        addr.decode_pair_reg(w_this, w_lo, w_hi);

        const int k_off_local = (((st << kPrefShift) + sub) << 4) + k_sub;
        if constexpr (kT == 1) {
          const float4 xv = *reinterpret_cast<const float4*>(sx + k_off_local);
          acc_lo[0] = fmaf(static_cast<float>(w_lo & 0xFFu), xv.x, acc_lo[0]);
          acc_lo[0] = fmaf(static_cast<float>((w_lo >> 8) & 0xFFu), xv.y, acc_lo[0]);
          acc_lo[0] = fmaf(static_cast<float>((w_lo >> 16) & 0xFFu), xv.z, acc_lo[0]);
          acc_lo[0] = fmaf(static_cast<float>((w_lo >> 24) & 0xFFu), xv.w, acc_lo[0]);

          acc_hi[0] = fmaf(static_cast<float>(w_hi & 0xFFu), xv.x, acc_hi[0]);
          acc_hi[0] = fmaf(static_cast<float>((w_hi >> 8) & 0xFFu), xv.y, acc_hi[0]);
          acc_hi[0] = fmaf(static_cast<float>((w_hi >> 16) & 0xFFu), xv.z, acc_hi[0]);
          acc_hi[0] = fmaf(static_cast<float>((w_hi >> 24) & 0xFFu), xv.w, acc_hi[0]);
        } else {
          const float b_lo0 = static_cast<float>(w_lo & 0xFFu);
          const float b_lo1 = static_cast<float>((w_lo >> 8) & 0xFFu);
          const float b_lo2 = static_cast<float>((w_lo >> 16) & 0xFFu);
          const float b_lo3 = static_cast<float>((w_lo >> 24) & 0xFFu);

          const float b_hi0 = static_cast<float>(w_hi & 0xFFu);
          const float b_hi1 = static_cast<float>((w_hi >> 8) & 0xFFu);
          const float b_hi2 = static_cast<float>((w_hi >> 16) & 0xFFu);
          const float b_hi3 = static_cast<float>((w_hi >> 24) & 0xFFu);

          #pragma unroll
          for (int t = 0; t < kT; ++t) {
            const float4 xv = *reinterpret_cast<const float4*>(
                sx + t * sx_stride + k_off_local);
            acc_lo[t] = fmaf(b_lo0, xv.x, acc_lo[t]);
            acc_lo[t] = fmaf(b_lo1, xv.y, acc_lo[t]);
            acc_lo[t] = fmaf(b_lo2, xv.z, acc_lo[t]);
            acc_lo[t] = fmaf(b_lo3, xv.w, acc_lo[t]);

            acc_hi[t] = fmaf(b_hi0, xv.x, acc_hi[t]);
            acc_hi[t] = fmaf(b_hi1, xv.y, acc_hi[t]);
            acc_hi[t] = fmaf(b_hi2, xv.z, acc_hi[t]);
            acc_hi[t] = fmaf(b_hi3, xv.w, acc_hi[t]);
          }
        }
        w_buf[sub] = w_pref;
      }
      w_ptr += kPref * S::kW;
    }
  }

  const int r_lo = lane >> 2;
  const int r_hi = r_lo + 8;
  const bool is_head = ((lane & 3) == 0);
  const float sr_lo = is_head ? __ldg(sr + r_lo) : 0.0f;
  const float sr_hi = is_head ? __ldg(sr + r_hi) : 0.0f;

  #pragma unroll
  for (int t = 0; t < kT; ++t) {
    acc_lo[t] += __shfl_xor_sync(0xFFFFFFFFu, acc_lo[t], 1);
    acc_lo[t] += __shfl_xor_sync(0xFFFFFFFFu, acc_lo[t], 2);
    acc_hi[t] += __shfl_xor_sync(0xFFFFFFFFu, acc_hi[t], 1);
    acc_hi[t] += __shfl_xor_sync(0xFFFFFFFFu, acc_hi[t], 2);

    if (is_head) {
      const float c_bias = S::kCentre * s_sx_sum[t];
      sy[t * 128 + warp * 16 + r_lo] = (acc_lo[t] - c_bias) * sr_lo;
      sy[t * 128 + warp * 16 + r_hi] = (acc_hi[t] - c_bias) * sr_hi;
    }
  }
}

template <int kT, bool kStreamingW>
__device__ __forceinline__ void fitq2_warp_dot_dispatch_code(
    int code,
    const uint32_t* __restrict__ exp_base,
    int64_t tile_off,
    const float* __restrict__ sx,
    int sx_stride,
    int kt_part,
    int lane,
    int warp,
    const float* __restrict__ s_sx_sum,
    const float* __restrict__ sr,
    float* __restrict__ sy) {
  switch (code) {
    case kFq2p5:
      fitq2_warp_dot_and_store_sy<kFq2p5, kT, kStreamingW>(
          exp_base + tile_off * 20, sx, sx_stride, kt_part, lane, warp, s_sx_sum, sr, sy);
      break;
    case kFq3:
      fitq2_warp_dot_and_store_sy<kFq3, kT, kStreamingW>(
          exp_base + tile_off * 24, sx, sx_stride, kt_part, lane, warp, s_sx_sum, sr, sy);
      break;
    case kFq3p5:
      fitq2_warp_dot_and_store_sy<kFq3p5, kT, kStreamingW>(
          exp_base + tile_off * 28, sx, sx_stride, kt_part, lane, warp, s_sx_sum, sr, sy);
      break;
    case kFq4:
      fitq2_warp_dot_and_store_sy<kFq4, kT, kStreamingW>(
          exp_base + tile_off * 32, sx, sx_stride, kt_part, lane, warp, s_sx_sum, sr, sy);
      break;
  }
}

// ============================================================================
// Step 1: Fused mixed-code W1 kernel (with Opt 1 + Opt 2 + Opt 3 + Wave B10)
//   NOTE: "cutlass_" prefix enables CUDA 13.0+ ptxas SM120 scheduling pass.
//   y_rot    = W1_tilde[e] @ x_rot
//   y        = svh_masked[e] * H_128(srow_u[e] * y_rot)
//   mid_bf16 = bf16(clamped_relu2(y, clamp_scale))
//   mid_rot  = H_128(w2_suh[e] * float(mid_bf16))  -> FP32 [R, N]
//   mid_sum  = sum_128(mid_rot)                    -> FP32 [R, N / 128]
// Grid: (N / 128, kGrouped ? W_max : R), Block: 256 (8 warps = 128 output rows)
// ============================================================================
template <bool kGrouped>
__global__ void cutlass_fitq2_ml5_w1_v2_kernel(
    const float* __restrict__ x_rot,         // [M, K] (if shared suh) or nullptr
    const float* __restrict__ sum_x,         // [M] (if shared suh) or nullptr
    const __nv_bfloat16* __restrict__ x_raw, // [M, K] (fallback if per-expert suh)
    const int32_t* __restrict__ topk_ids,    // [R] (used if !kGrouped)
    const WorkItem* __restrict__ worklist,   // [W_max] (used if kGrouped)
    const int32_t* __restrict__ num_work,    // [1] (used if kGrouped)
    const uint32_t* __restrict__ w1_pool,
    const int64_t* __restrict__ w1_offsets,
    const int32_t* __restrict__ w1_codes,
    const float* __restrict__ w1_srow_u,     // [E, N]
    const __half* __restrict__ w1_suh,       // [E, K] if per-expert
    const __half* __restrict__ w1_svh,       // [E, N]
    const __half* __restrict__ w2_suh,       // [E, N] or [N]
    bool w2_suh_shared,
    float* __restrict__ mid_rot,             // [R, N]
    float* __restrict__ mid_sum,             // [R, N / 128]
    int topk, int K, int N, int E,
    float clamp_scale, float inv_clamp_scale) {
  constexpr int kMaxT = kGrouped ? 4 : 1;

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;

  __shared__ int32_t s_assigns[kMaxT];
  __shared__ float s_sx_sum[kMaxT];

  int e;
  int t_count;
  int a0 = 0, a1 = 0, a2 = 0, a3 = 0;
  if constexpr (kGrouped) {
    if (static_cast<int>(blockIdx.y) >= __ldg(num_work)) return;
    const WorkItem item = worklist[blockIdx.y];
    e = item.expert;
    t_count = item.count;
    a0 = item.assign[0];
    a1 = item.assign[1];
    a2 = item.assign[2];
    a3 = item.assign[3];
    if (tid == 0) {
      s_assigns[0] = a0;
      s_assigns[1] = a1;
      s_assigns[2] = a2;
      s_assigns[3] = a3;
    }
  } else {
    a0 = blockIdx.y;
    e = __ldg(topk_ids + a0);
    if (e < 0 || e >= E) return;
    t_count = 1;
  }

  extern __shared__ float smem[];
  float* sx = smem;                     // [kMaxT * K]
  float* sy = sx + kMaxT * K;           // [kMaxT * 128]

  if (x_rot != nullptr) {
    const int k4 = K >> 2;
    auto load_x_slot = [&](int assign_val, int t) {
      const int m = assign_val / topk;
      const float4* src4 = reinterpret_cast<const float4*>(x_rot + static_cast<int64_t>(m) * K);
      float4* dst4 = reinterpret_cast<float4*>(sx + t * K);
      for (int i = tid; i < k4; i += blockDim.x) {
        dst4[i] = __ldg(src4 + i);
      }
      if (tid == 0) s_sx_sum[t] = __ldg(sum_x + m);
    };
    load_x_slot(a0, 0);
    if constexpr (kGrouped) {
      if (t_count >= 2) load_x_slot(a1, 1);
      if (t_count >= 3) load_x_slot(a2, 2);
      if (t_count >= 4) load_x_slot(a3, 3);
    }
    __syncthreads();
  } else {
    const __half* suh_row = w1_suh + static_cast<int64_t>(e) * K;
    __shared__ float wsums[8];
    auto load_x_raw_slot = [&](int assign_val, int t) {
      const int m = assign_val / topk;
      const __nv_bfloat16* x_row = x_raw + static_cast<int64_t>(m) * K;
      float* sx_t = sx + t * K;
      for (int i = tid; i < K; i += blockDim.x) {
        sx_t[i] = __bfloat162float(__ldg(x_row + i)) * __half2float(__ldg(suh_row + i));
      }
      hadamard128_smem_inplace(sx_t, K);
      float ls = 0.0f;
      for (int i = tid; i < K; i += blockDim.x) ls += sx_t[i];
      #pragma unroll
      for (int off = 16; off > 0; off >>= 1) ls += __shfl_xor_sync(0xFFFFFFFFu, ls, off);
      if (lane == 0) wsums[warp] = ls;
      __syncthreads();
      if (warp == 0) {
        float tot = (lane < 8) ? wsums[lane] : 0.0f;
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) tot += __shfl_xor_sync(0xFFFFFFFFu, tot, off);
        if (lane == 0) s_sx_sum[t] = tot;
      }
      __syncthreads();
    };
    load_x_raw_slot(a0, 0);
    if constexpr (kGrouped) {
      if (t_count >= 2) load_x_raw_slot(a1, 1);
      if (t_count >= 3) load_x_raw_slot(a2, 2);
      if (t_count >= 4) load_x_raw_slot(a3, 3);
    }
  }

  const int n_tile = blockIdx.x * 8 + warp;
  const int k_tiles = K >> 4;
  const int code = __ldg(w1_codes + e);
  const uint32_t* exp_base = w1_pool + __ldg(w1_offsets + e);
  const int64_t tile_off = static_cast<int64_t>(n_tile) * k_tiles;
  const float* sr = w1_srow_u + static_cast<int64_t>(e) * N + n_tile * 16;

  if constexpr (kGrouped) {
    switch (t_count) {
      case 1:
        fitq2_warp_dot_dispatch_code<1, true>(
            code, exp_base, tile_off, sx, K, k_tiles, lane, warp, s_sx_sum, sr, sy);
        break;
      case 2:
        fitq2_warp_dot_dispatch_code<2, true>(
            code, exp_base, tile_off, sx, K, k_tiles, lane, warp, s_sx_sum, sr, sy);
        break;
      case 3:
        fitq2_warp_dot_dispatch_code<3, true>(
            code, exp_base, tile_off, sx, K, k_tiles, lane, warp, s_sx_sum, sr, sy);
        break;
      case 4:
        fitq2_warp_dot_dispatch_code<4, true>(
            code, exp_base, tile_off, sx, K, k_tiles, lane, warp, s_sx_sum, sr, sy);
        break;
    }
  } else {
    fitq2_warp_dot_dispatch_code<1, false>(
        code, exp_base, tile_off, sx, K, k_tiles, lane, warp, s_sx_sum, sr, sy);
  }
  __syncthreads();

  // Epilogue: warps 0..t_count-1 run in parallel:
  //   H_128 -> w1_svh -> clamped_relu2 -> BF16 round -> w2_suh -> H_128 -> mid_rot + mid_sum
  if (warp < t_count) {
    constexpr float kInvSqrt128 = 0.08838834764831845f;
    const float* sy_t = sy + warp * 128;
    float v0 = sy_t[lane];
    float v1 = sy_t[lane + 32];
    float v2 = sy_t[lane + 64];
    float v3 = sy_t[lane + 96];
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

    const int n_blk = blockIdx.x;
    const int n_block = n_blk * 128;
    const __half* svh_row = w1_svh + static_cast<int64_t>(e) * N + n_block;
    const __half* w2_suh_row = w2_suh_shared
        ? (w2_suh + n_block)
        : (w2_suh + static_cast<int64_t>(e) * N + n_block);

    float u[4];
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
      const int idx = lane + j * 32;
      const float y = vals[j] * __half2float(__ldg(svh_row + idx));
      const float c = clamp_scale * tanhf(y * inv_clamp_scale);
      const float r = fmaxf(0.0f, c);
      // Preserve exact BF16 rounding boundary before W2 w2_suh + H_128
      const float m_bf16 = __bfloat162float(__float2bfloat16(r * r));
      u[j] = m_bf16 * __half2float(__ldg(w2_suh_row + idx));
    }

    float u0 = u[0], u1 = u[1], u2 = u[2], u3 = u[3];
    #pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
      const float sign = (lane & off) ? -1.0f : 1.0f;
      u0 = sign * u0 + __shfl_xor_sync(0xFFFFFFFFu, u0, off);
      u1 = sign * u1 + __shfl_xor_sync(0xFFFFFFFFu, u1, off);
      u2 = sign * u2 + __shfl_xor_sync(0xFFFFFFFFu, u2, off);
      u3 = sign * u3 + __shfl_xor_sync(0xFFFFFFFFu, u3, off);
    }
    const float s0 = u0 + u1;
    const float s1 = u0 - u1;
    const float s2 = u2 + u3;
    const float s3 = u2 - u3;
    const float r0 = (s0 + s2) * kInvSqrt128;
    const float r1 = (s1 + s3) * kInvSqrt128;
    const float r2 = (s0 - s2) * kInvSqrt128;
    const float r3 = (s1 - s3) * kInvSqrt128;

    const int slot = kGrouped ? s_assigns[warp] : a0;
    float* dst_rot = mid_rot + static_cast<int64_t>(slot) * N + n_block;
    dst_rot[lane]      = r0;
    dst_rot[lane + 32] = r1;
    dst_rot[lane + 64] = r2;
    dst_rot[lane + 96] = r3;

    float blk_sum = (r0 + r1) + (r2 + r3);
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      blk_sum += __shfl_xor_sync(0xFFFFFFFFu, blk_sum, off);
    }
    if (lane == 0) {
      const int num_n_blk = N >> 7;
      mid_sum[static_cast<int64_t>(slot) * num_n_blk + n_blk] = blk_sum;
    }
  }
}

// ============================================================================
// Step 2: Fused mixed-code Split-K W2 kernel (with Opt 1 + Opt 2 + Opt 3)
//   Loads pre-rotated FP32 mid_rot via float4 + sums k_part/128 floats from mid_sum
//   directly in registers (zero w2_suh reads, zero input H_128, zero block reduction!).
//   y_rot = W2_tilde[e, :, kt_start..kt_start+kt_part] @ mid_rot
//   y     = topk_weight[slot] * svh[e] * H_128(srow_u[e] * y_rot)
//   out_f32[m, n] += y  (atomicAdd)
//   NOTE: "cutlass_" prefix enables CUDA 13.0+ ptxas SM120 scheduling pass.
// Grid: (N / 128, kGrouped ? W_max : R, k_splits), Block: 256
// ============================================================================
template <bool kGrouped>
__global__ void cutlass_fitq2_ml5_w2_v2_kernel(
    const float* __restrict__ mid_rot,       // [R, K]
    const float* __restrict__ mid_sum,       // [R, K / 128]
    const int32_t* __restrict__ topk_ids,    // [R] (used if !kGrouped)
    const WorkItem* __restrict__ worklist,   // [W_max] (used if kGrouped)
    const int32_t* __restrict__ num_work,    // [1] (used if kGrouped)
    const float* __restrict__ topk_weights,  // [R]
    const uint32_t* __restrict__ w2_pool,
    const int64_t* __restrict__ w2_offsets,
    const int32_t* __restrict__ w2_codes,
    const float* __restrict__ w2_srow_u,     // [E, N]
    const __half* __restrict__ w2_svh,       // [E, N]
    float* __restrict__ out_f32,             // [M, N] zero-initialized
    int topk, int K, int N, int E, int k_splits) {
  constexpr int kMaxT = kGrouped ? 4 : 1;

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;

  __shared__ int32_t s_assigns[kMaxT];
  __shared__ float s_sx_sum[kMaxT];

  int e;
  int t_count;
  int a0 = 0, a1 = 0, a2 = 0, a3 = 0;
  if constexpr (kGrouped) {
    if (static_cast<int>(blockIdx.y) >= __ldg(num_work)) return;
    const WorkItem item = worklist[blockIdx.y];
    e = item.expert;
    t_count = item.count;
    a0 = item.assign[0];
    a1 = item.assign[1];
    a2 = item.assign[2];
    a3 = item.assign[3];
    if (tid == 0) {
      s_assigns[0] = a0;
      s_assigns[1] = a1;
      s_assigns[2] = a2;
      s_assigns[3] = a3;
    }
  } else {
    a0 = blockIdx.y;
    e = __ldg(topk_ids + a0);
    if (e < 0 || e >= E) return;
    t_count = 1;
  }

  const int k_part = K / k_splits;
  const int k_off = blockIdx.z * k_part;

  extern __shared__ float smem[];
  float* sx = smem;                         // [kMaxT * k_part]
  float* sy = sx + kMaxT * k_part;          // [kMaxT * 128]

  const int k4 = k_part >> 2;
  const int num_k_blk = K >> 7;
  const int kb_start = k_off >> 7;
  const int kb_part = k_part >> 7;

  auto load_mid_slot = [&](int slot, int t) {
    const float4* src4 = reinterpret_cast<const float4*>(
        mid_rot + static_cast<int64_t>(slot) * K + k_off);
    float4* dst4 = reinterpret_cast<float4*>(sx + t * k_part);
    for (int i = tid; i < k4; i += blockDim.x) {
      dst4[i] = __ldg(src4 + i);
    }
    if (warp == t && lane == 0) {
      const float* ms = mid_sum + static_cast<int64_t>(slot) * num_k_blk + kb_start;
      float s = 0.0f;
      for (int kb = 0; kb < kb_part; ++kb) {
        s += __ldg(ms + kb);
      }
      s_sx_sum[t] = s;
    }
  };
  load_mid_slot(a0, 0);
  if constexpr (kGrouped) {
    if (t_count >= 2) load_mid_slot(a1, 1);
    if (t_count >= 3) load_mid_slot(a2, 2);
    if (t_count >= 4) load_mid_slot(a3, 3);
  }
  __syncthreads();

  const int n_tile = blockIdx.x * 8 + warp;
  const int k_tiles = K >> 4;
  const int kt_start = k_off >> 4;
  const int kt_part = k_part >> 4;
  const int code = __ldg(w2_codes + e);
  const uint32_t* exp_base = w2_pool + __ldg(w2_offsets + e);
  const int64_t tile_off = static_cast<int64_t>(n_tile) * k_tiles + kt_start;
  const float* sr = w2_srow_u + static_cast<int64_t>(e) * N + n_tile * 16;

  if constexpr (kGrouped) {
    switch (t_count) {
      case 1:
        fitq2_warp_dot_dispatch_code<1, true>(
            code, exp_base, tile_off, sx, k_part, kt_part, lane, warp, s_sx_sum, sr, sy);
        break;
      case 2:
        fitq2_warp_dot_dispatch_code<2, true>(
            code, exp_base, tile_off, sx, k_part, kt_part, lane, warp, s_sx_sum, sr, sy);
        break;
      case 3:
        fitq2_warp_dot_dispatch_code<3, true>(
            code, exp_base, tile_off, sx, k_part, kt_part, lane, warp, s_sx_sum, sr, sy);
        break;
      case 4:
        fitq2_warp_dot_dispatch_code<4, true>(
            code, exp_base, tile_off, sx, k_part, kt_part, lane, warp, s_sx_sum, sr, sy);
        break;
    }
  } else {
    fitq2_warp_dot_dispatch_code<1, false>(
        code, exp_base, tile_off, sx, k_part, kt_part, lane, warp, s_sx_sum, sr, sy);
  }
  __syncthreads();

  if (warp < t_count) {
    constexpr float kInvSqrt128 = 0.08838834764831845f;
    const float* sy_t = sy + warp * 128;
    float v0 = sy_t[lane];
    float v1 = sy_t[lane + 32];
    float v2 = sy_t[lane + 64];
    float v3 = sy_t[lane + 96];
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

    const int slot = kGrouped ? s_assigns[warp] : a0;
    const int m = slot / topk;
    const float rw = __ldg(topk_weights + slot) * kInvSqrt128;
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
      atomicAdd(&dst[idx], vals[j] * __half2float(__ldg(svh_row + idx)));
    }
  }
}

// Fast float4 -> __nv_bfloat162 cast kernel (grid=M, block=192)
__global__ void fp32_to_bf16_vec4_kernel(
    const float* __restrict__ src,
    __nv_bfloat16* __restrict__ dst,
    int H) {
  const int m = blockIdx.x;
  const int h4 = H >> 2;
  const float4* s4 = reinterpret_cast<const float4*>(src + static_cast<int64_t>(m) * H);
  uint2* d4 = reinterpret_cast<uint2*>(dst + static_cast<int64_t>(m) * H);
  for (int i = threadIdx.x; i < h4; i += blockDim.x) {
    const float4 v = s4[i];
    const __nv_bfloat162 b0 = __floats2bfloat162_rn(v.x, v.y);
    const __nv_bfloat162 b1 = __floats2bfloat162_rn(v.z, v.w);
    uint2 packed;
    packed.x = *reinterpret_cast<const uint32_t*>(&b0);
    packed.y = *reinterpret_cast<const uint32_t*>(&b1);
    d4[i] = packed;
  }
}

static inline size_t align256(size_t n) {
  return (n + 255u) & ~static_cast<size_t>(255u);
}

static inline void ensure_smem(const void* kernel_ptr, size_t smem_bytes) {
  if (smem_bytes <= 48u * 1024u) return;
  struct Entry {
    const void* fn;
    size_t max_bytes;
  };
  static Entry cache[16] = {};
  for (int i = 0; i < 16; ++i) {
    if (cache[i].fn == kernel_ptr) {
      if (smem_bytes <= cache[i].max_bytes) return;
      cudaFuncSetAttribute(
          kernel_ptr, cudaFuncAttributeMaxDynamicSharedMemorySize,
          static_cast<int>(smem_bytes));
      cache[i].max_bytes = smem_bytes;
      return;
    }
    if (cache[i].fn == nullptr) {
      cudaFuncSetAttribute(
          kernel_ptr, cudaFuncAttributeMaxDynamicSharedMemorySize,
          static_cast<int>(smem_bytes));
      cache[i].fn = kernel_ptr;
      cache[i].max_bytes = smem_bytes;
      return;
    }
  }
  cudaFuncSetAttribute(
      kernel_ptr, cudaFuncAttributeMaxDynamicSharedMemorySize,
      static_cast<int>(smem_bytes));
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
    int64_t w2_k_splits_override,
    int64_t group_min_m = 5) {
  const int M = static_cast<int>(x.size(0));
  const int H = static_cast<int>(x.size(1));
  const int topk = static_cast<int>(topk_ids.size(1));
  const int I = static_cast<int>(w1_srow_u.size(1));
  const int E = static_cast<int>(w1_codes.size(0));
  if (M == 0 || topk == 0) return;

  TORCH_CHECK(E > 0, "fitq2_ml5_moe_forward: E must be > 0");
  TORCH_CHECK(H % 128 == 0 && I % 128 == 0,
              "fitq2_ml5_moe_forward: H (", H, ") and I (", I, ") must be multiples of 128");
  TORCH_CHECK(w1_suh.dim() == 1 || w1_suh.dim() == 2,
              "fitq2_ml5_moe_forward: w1_suh must be 1D or 2D");
  TORCH_CHECK(w2_suh.dim() == 1 || w2_suh.dim() == 2,
              "fitq2_ml5_moe_forward: w2_suh must be 1D or 2D");

  int k_splits;
  if (w2_k_splits_override > 0) {
    k_splits = static_cast<int>(w2_k_splits_override);
    TORCH_CHECK(I % (128 * k_splits) == 0,
                "fitq2_ml5_moe_forward: I (", I, ") must be divisible by 128 * k_splits (",
                128 * k_splits, ")");
  } else if ((M == 1 || M == 4) && I >= 2048 && (I % 1024) == 0) {
    k_splits = 8;
  } else if (M <= 4 && I >= 2048 && (I % 512) == 0) {
    k_splits = 4;
  } else if (M <= 16 && I >= 1024 && (I % 256) == 0) {
    k_splits = 2;
  } else {
    k_splits = 1;
  }
  TORCH_CHECK(I % (128 * k_splits) == 0,
              "fitq2_ml5_moe_forward: I (", I, ") must be divisible by 128 * k_splits (",
              128 * k_splits, ")");

  const int R = M * topk;
  const bool shared_w1_suh = (w1_suh.dim() == 1);
  const bool shared_w2_suh = (w2_suh.dim() == 1);
  const int eff_group_min_m = (group_min_m > 1) ? static_cast<int>(group_min_m) : 2;
  const bool do_group = (M >= eff_group_min_m);
  const int W_max = do_group ? ((R <= E) ? R : ((R + 3 * E) / 4)) : R;

  // Single packed 256B-aligned workspace (CUDA-graph safe)
  size_t off = 0;
  const size_t off_out_f32 = off;
  off += align256(static_cast<size_t>(M) * H * sizeof(float));
  const size_t off_mid_rot = off;
  off += align256(static_cast<size_t>(R) * I * sizeof(float));
  const size_t off_mid_sum = off;
  off += align256(static_cast<size_t>(R) * (I >> 7) * sizeof(float));

  size_t off_x_rot = 0;
  size_t off_sum_x = 0;
  if (shared_w1_suh) {
    off_x_rot = off;
    off += align256(static_cast<size_t>(M) * H * sizeof(float));
    off_sum_x = off;
    off += align256(static_cast<size_t>(M) * sizeof(float));
  }

  size_t off_worklist = 0;
  size_t off_num_work = 0;
  size_t off_sorted_assign = 0;
  if (do_group) {
    off_worklist = off;
    off += align256(static_cast<size_t>(W_max) * sizeof(WorkItem));
    off_num_work = off;
    off += align256(sizeof(int32_t));
    off_sorted_assign = off;
    off += align256(static_cast<size_t>(R) * sizeof(int32_t));
  }

  auto workspace = torch::empty(
      {static_cast<int64_t>(off)}, x.options().dtype(torch::kUInt8));
  uint8_t* ws_base = workspace.data_ptr<uint8_t>();

  float* out_f32_ptr = reinterpret_cast<float*>(ws_base + off_out_f32);
  float* mid_rot_ptr = reinterpret_cast<float*>(ws_base + off_mid_rot);
  float* mid_sum_ptr = reinterpret_cast<float*>(ws_base + off_mid_sum);
  float* x_rot_ptr = shared_w1_suh ? reinterpret_cast<float*>(ws_base + off_x_rot) : nullptr;
  float* sum_x_ptr = shared_w1_suh ? reinterpret_cast<float*>(ws_base + off_sum_x) : nullptr;
  WorkItem* worklist_ptr = do_group ? reinterpret_cast<WorkItem*>(ws_base + off_worklist) : nullptr;
  int32_t* num_work_ptr = do_group ? reinterpret_cast<int32_t*>(ws_base + off_num_work) : nullptr;
  int32_t* sorted_assign_ptr = do_group ? reinterpret_cast<int32_t*>(ws_base + off_sorted_assign) : nullptr;

  const cudaStream_t stream = c10::cuda::getCurrentCUDAStream().stream();

  // Step 0: fused prerot_x + zero out_f32 + GPU expert histogram/scan/worklist
  {
    const size_t smem_rot = shared_w1_suh ? (static_cast<size_t>(H) * sizeof(float)) : 0u;
    const size_t smem_grp = do_group ? (static_cast<size_t>(3) * E * sizeof(int32_t)) : 0u;
    const size_t smem_step0 = (smem_rot > smem_grp) ? smem_rot : smem_grp;
    ensure_smem(reinterpret_cast<const void*>(fitq2_step0_fused_kernel), smem_step0);
    const int grid_step0 = M + (do_group ? 1 : 0);
    fitq2_step0_fused_kernel<<<grid_step0, 256, smem_step0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()),
        shared_w1_suh ? reinterpret_cast<const __half*>(w1_suh.data_ptr()) : nullptr,
        x_rot_ptr,
        sum_x_ptr,
        out_f32_ptr,
        topk_ids.data_ptr<int32_t>(),
        sorted_assign_ptr,
        worklist_ptr,
        num_work_ptr,
        M, H, R, E);
  }

  // Step 1: Fused mixed-code W1 + W2 suh + register H_128 + mid_sum
  {
    const float cs = static_cast<float>(clamp_scale);
    const float inv_cs = 1.0f / cs;
    if (do_group) {
      const dim3 grid(I / 128, W_max);
      const size_t smem_w1 = static_cast<size_t>(4) * (H + 128) * sizeof(float);
      ensure_smem(reinterpret_cast<const void*>(cutlass_fitq2_ml5_w1_v2_kernel<true>), smem_w1);
      cutlass_fitq2_ml5_w1_v2_kernel<true><<<grid, 256, smem_w1, stream>>>(
          x_rot_ptr,
          sum_x_ptr,
          reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()),
          topk_ids.data_ptr<int32_t>(),
          worklist_ptr,
          num_work_ptr,
          reinterpret_cast<const uint32_t*>(w1_pool.data_ptr()),
          w1_offsets.data_ptr<int64_t>(),
          w1_codes.data_ptr<int32_t>(),
          w1_srow_u.data_ptr<float>(),
          reinterpret_cast<const __half*>(w1_suh.data_ptr()),
          reinterpret_cast<const __half*>(w1_svh.data_ptr()),
          reinterpret_cast<const __half*>(w2_suh.data_ptr()),
          shared_w2_suh,
          mid_rot_ptr,
          mid_sum_ptr,
          topk, H, I, E, cs, inv_cs);
    } else {
      const dim3 grid(I / 128, R);
      const size_t smem_w1 = static_cast<size_t>(H + 128) * sizeof(float);
      ensure_smem(reinterpret_cast<const void*>(cutlass_fitq2_ml5_w1_v2_kernel<false>), smem_w1);
      cutlass_fitq2_ml5_w1_v2_kernel<false><<<grid, 256, smem_w1, stream>>>(
          x_rot_ptr,
          sum_x_ptr,
          reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()),
          topk_ids.data_ptr<int32_t>(),
          nullptr,
          nullptr,
          reinterpret_cast<const uint32_t*>(w1_pool.data_ptr()),
          w1_offsets.data_ptr<int64_t>(),
          w1_codes.data_ptr<int32_t>(),
          w1_srow_u.data_ptr<float>(),
          reinterpret_cast<const __half*>(w1_suh.data_ptr()),
          reinterpret_cast<const __half*>(w1_svh.data_ptr()),
          reinterpret_cast<const __half*>(w2_suh.data_ptr()),
          shared_w2_suh,
          mid_rot_ptr,
          mid_sum_ptr,
          topk, H, I, E, cs, inv_cs);
    }
  }

  // Step 2: Fused mixed-code Split-K W2
  {
    const int k_part = I / k_splits;
    if (do_group) {
      const dim3 grid(H / 128, W_max, k_splits);
      const size_t smem_w2 = static_cast<size_t>(4) * (k_part + 128) * sizeof(float);
      ensure_smem(reinterpret_cast<const void*>(cutlass_fitq2_ml5_w2_v2_kernel<true>), smem_w2);
      cutlass_fitq2_ml5_w2_v2_kernel<true><<<grid, 256, smem_w2, stream>>>(
          mid_rot_ptr,
          mid_sum_ptr,
          topk_ids.data_ptr<int32_t>(),
          worklist_ptr,
          num_work_ptr,
          topk_weights.data_ptr<float>(),
          reinterpret_cast<const uint32_t*>(w2_pool.data_ptr()),
          w2_offsets.data_ptr<int64_t>(),
          w2_codes.data_ptr<int32_t>(),
          w2_srow_u.data_ptr<float>(),
          reinterpret_cast<const __half*>(w2_svh.data_ptr()),
          out_f32_ptr,
          topk, I, H, E, k_splits);
    } else {
      const dim3 grid(H / 128, R, k_splits);
      const size_t smem_w2 = static_cast<size_t>(k_part + 128) * sizeof(float);
      ensure_smem(reinterpret_cast<const void*>(cutlass_fitq2_ml5_w2_v2_kernel<false>), smem_w2);
      cutlass_fitq2_ml5_w2_v2_kernel<false><<<grid, 256, smem_w2, stream>>>(
          mid_rot_ptr,
          mid_sum_ptr,
          topk_ids.data_ptr<int32_t>(),
          nullptr,
          nullptr,
          topk_weights.data_ptr<float>(),
          reinterpret_cast<const uint32_t*>(w2_pool.data_ptr()),
          w2_offsets.data_ptr<int64_t>(),
          w2_codes.data_ptr<int32_t>(),
          w2_srow_u.data_ptr<float>(),
          reinterpret_cast<const __half*>(w2_svh.data_ptr()),
          out_f32_ptr,
          topk, I, H, E, k_splits);
    }
  }

  // Step 3: Fast float4 -> __nv_bfloat162 cast
  fp32_to_bf16_vec4_kernel<<<M, 192, 0, stream>>>(
      out_f32_ptr,
      reinterpret_cast<__nv_bfloat16*>(out.data_ptr()),
      H);
}

// ============================================================================
// Prefill helpers: batched H_128 + optional clamped_relu2 (UB-free for x == out),
// and single-launch mixed-code dequant from flat output-major pool to BF16 [A, N, K].
// ============================================================================
__global__ void fitq2_had_rows_kernel(
    const __nv_bfloat16* x,                   // [R, K] (may alias out)
    const int32_t* __restrict__ row_expert,   // [R] or nullptr
    const __half* __restrict__ suh,           // [K] or [E, K]
    __nv_bfloat16* out,                       // [R, K] (may alias x)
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
    const float* __restrict__ e_srow_u,
    float* __restrict__ col_buf,
    int warp, int lane, int col_stride) {
  using S = Fq2Spec<kCode>;
  const uint32_t w_reg = (lane < S::kW) ? __ldg(g_tile + lane) : 0u;
  const LaneTileAddr<kCode> addr(lane);
  uint32_t w_lo, w_hi;
  addr.decode_pair_reg(w_reg, w_lo, w_hi);

  const int c_base = (lane & 3) * 4;
  const int r0 = warp * 16 + (lane >> 2);
  const int r1 = r0 + 8;
  const float sc0 = __ldg(e_srow_u + r0);
  const float sc1 = __ldg(e_srow_u + r1);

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
  extern __shared__ float col_buf[];  // [16 * 132]

  const int tn = n_blk * 8 + warp;
  const int tiles_k = K >> 4;
  const int64_t tile_idx = static_cast<int64_t>(tn) * tiles_k + tk;
  const int code = __ldg(w_codes + e);
  const uint32_t* exp_base = w_pool + __ldg(w_offsets + e);
  const float* e_srow_u = srow_u + static_cast<int64_t>(e) * N + n_base;

  switch (code) {
    case kFq2p5:
      dequant_warp_tile_to_colbuf<kFq2p5>(
          exp_base + tile_idx * 20, e_srow_u, col_buf, warp, lane, kColStride);
      break;
    case kFq3:
      dequant_warp_tile_to_colbuf<kFq3>(
          exp_base + tile_idx * 24, e_srow_u, col_buf, warp, lane, kColStride);
      break;
    case kFq3p5:
      dequant_warp_tile_to_colbuf<kFq3p5>(
          exp_base + tile_idx * 28, e_srow_u, col_buf, warp, lane, kColStride);
      break;
    case kFq4:
      dequant_warp_tile_to_colbuf<kFq4>(
          exp_base + tile_idx * 32, e_srow_u, col_buf, warp, lane, kColStride);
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
  const float scale_r = kInvSqrt128 * __half2float(__ldg(e_svh + r));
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
  const size_t smem_bytes = static_cast<size_t>(K) * sizeof(float);
  ensure_smem(reinterpret_cast<const void*>(fitq2_had_rows_kernel), smem_bytes);
  fitq2_had_rows_kernel<<<R, 256, smem_bytes, stream>>>(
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
  const size_t smem_bytes = 16 * 132 * sizeof(float);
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
// Opt 4: Custom fast SM120 FP32 GEMV (fp32_gate_gemv_sm120) for mlp.gate
//   [M, K] (BF16 or FP32) x [N, K] (FP32) -> [M, N] (FP32), M <= 32, K % 4 == 0
//   - M <= 4: 1 row/CTA (4 warps/CTA = 128 threads, N CTAs -> 512 CTAs = 3 CTAs/SM),
//             zero __syncthreads() in K-loop, pure coalesced float4 __ldg.
//   - 5 <= M <= 32: 2 rows/CTA (4 warps/CTA, 2 warps/row, N/2 CTAs = 256 CTAs),
//             K-tiled shared memory sx[kMaxM, kTileK] (0-way bank conflicts, 2x x reuse).
// ============================================================================
template <typename T_X>
__device__ __forceinline__ float4 load_x_float4(const T_X* row, int i4) {
  if constexpr (std::is_same_v<T_X, float>) {
    return __ldg(reinterpret_cast<const float4*>(row) + i4);
  } else {
    const uint2 raw = __ldg(reinterpret_cast<const uint2*>(row) + i4);
    const __nv_bfloat162 b0 = *reinterpret_cast<const __nv_bfloat162*>(&raw.x);
    const __nv_bfloat162 b1 = *reinterpret_cast<const __nv_bfloat162*>(&raw.y);
    const float2 f0 = __bfloat1622float2(b0);
    const float2 f1 = __bfloat1622float2(b1);
    return make_float4(f0.x, f0.y, f1.x, f1.y);
  }
}

template <int kMaxM, typename T_X>
__global__ void fp32_gate_gemv_sm120_r1_kernel(
    const T_X* __restrict__ x,        // [M, K]
    const float* __restrict__ w,      // [N, K]
    const float* __restrict__ bias,   // [N] or nullptr
    float* __restrict__ out,          // [M, N]
    int M, int N, int K) {
  const int n = blockIdx.x;
  if (n >= N) return;
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int k4 = K >> 2;
  const float4* w4 = reinterpret_cast<const float4*>(w + static_cast<int64_t>(n) * K);

  float acc[kMaxM];
  #pragma unroll
  for (int m = 0; m < kMaxM; ++m) acc[m] = 0.0f;

  for (int i = tid; i < k4; i += 128) {
    const float4 wv = __ldg(w4 + i);
    #pragma unroll
    for (int m = 0; m < kMaxM; ++m) {
      if (m < M) {
        const float4 xv = load_x_float4(x + static_cast<int64_t>(m) * K, i);
        acc[m] = fmaf(wv.x, xv.x, acc[m]);
        acc[m] = fmaf(wv.y, xv.y, acc[m]);
        acc[m] = fmaf(wv.z, xv.z, acc[m]);
        acc[m] = fmaf(wv.w, xv.w, acc[m]);
      }
    }
  }

  __shared__ float wsums[4][kMaxM];
  #pragma unroll
  for (int m = 0; m < kMaxM; ++m) {
    if (m < M) {
      float v = acc[m];
      #pragma unroll
      for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_down_sync(0xFFFFFFFFu, v, off);
      }
      if (lane == 0) wsums[warp][m] = v;
    }
  }
  __syncthreads();

  if (warp == 0 && lane < M) {
    const float b = (bias != nullptr) ? __ldg(bias + n) : 0.0f;
    const float tot =
        (wsums[0][lane] + wsums[1][lane]) + (wsums[2][lane] + wsums[3][lane]) + b;
    out[static_cast<int64_t>(lane) * N + n] = tot;
  }
}

template <int kMaxM, int kTileK, typename T_X>
__global__ void fp32_gate_gemv_sm120_r2_kernel(
    const T_X* __restrict__ x,        // [M, K]
    const float* __restrict__ w,      // [N, K]
    const float* __restrict__ bias,   // [N] or nullptr
    float* __restrict__ out,          // [M, N]
    int M, int N, int K) {
  constexpr int kTileK4 = kTileK >> 2;
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int row_local = warp >> 1;    // 0 or 1
  const int sub_warp = warp & 1;      // 0 or 1
  const int sub_tid = sub_warp * 32 + lane;
  const int n = blockIdx.x * 2 + row_local;
  const int k4 = K >> 2;

  __shared__ float4 sx4[kMaxM * kTileK4];

  const float4* w4 = (n < N)
      ? reinterpret_cast<const float4*>(w + static_cast<int64_t>(n) * K)
      : nullptr;

  float acc[kMaxM];
  #pragma unroll
  for (int m = 0; m < kMaxM; ++m) acc[m] = 0.0f;

  const int total_load = M * kTileK4;
  for (int kb4 = 0; kb4 < k4; kb4 += kTileK4) {
    for (int idx = tid; idx < total_load; idx += 128) {
      const int m = idx / kTileK4;
      const int c4 = idx - m * kTileK4;
      const int g4 = kb4 + c4;
      sx4[m * kTileK4 + c4] = (g4 < k4)
          ? load_x_float4(x + static_cast<int64_t>(m) * K, g4)
          : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    }
    __syncthreads();

    if (w4 != nullptr) {
      #pragma unroll
      for (int c4 = sub_tid; c4 < kTileK4; c4 += 64) {
        const int g4 = kb4 + c4;
        if (g4 < k4) {
          const float4 wv = __ldg(w4 + g4);
          #pragma unroll
          for (int m = 0; m < kMaxM; ++m) {
            if (m < M) {
              const float4 xv = sx4[m * kTileK4 + c4];
              acc[m] = fmaf(wv.x, xv.x, acc[m]);
              acc[m] = fmaf(wv.y, xv.y, acc[m]);
              acc[m] = fmaf(wv.z, xv.z, acc[m]);
              acc[m] = fmaf(wv.w, xv.w, acc[m]);
            }
          }
        }
      }
    }
    __syncthreads();
  }

  __shared__ float wsums[2][2][kMaxM];
  if (n < N) {
    #pragma unroll
    for (int m = 0; m < kMaxM; ++m) {
      if (m < M) {
        float v = acc[m];
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
          v += __shfl_down_sync(0xFFFFFFFFu, v, off);
        }
        if (lane == 0) wsums[row_local][sub_warp][m] = v;
      }
    }
  }
  __syncthreads();

  if (n < N && sub_warp == 0 && lane < M) {
    const float b = (bias != nullptr) ? __ldg(bias + n) : 0.0f;
    out[static_cast<int64_t>(lane) * N + n] =
        wsums[row_local][0][lane] + wsums[row_local][1][lane] + b;
  }
}

template <typename T_X>
static void launch_fp32_gate_gemv_typed(
    const T_X* x_ptr,
    const float* w_ptr,
    const float* b_ptr,
    float* out_ptr,
    int M, int N, int K,
    cudaStream_t stream) {
  if (M == 1) {
    fp32_gate_gemv_sm120_r1_kernel<1, T_X><<<N, 128, 0, stream>>>(
        x_ptr, w_ptr, b_ptr, out_ptr, M, N, K);
  } else if (M <= 4) {
    fp32_gate_gemv_sm120_r1_kernel<4, T_X><<<N, 128, 0, stream>>>(
        x_ptr, w_ptr, b_ptr, out_ptr, M, N, K);
  } else if (M <= 8) {
    fp32_gate_gemv_sm120_r2_kernel<8, 512, T_X><<<(N + 1) / 2, 128, 0, stream>>>(
        x_ptr, w_ptr, b_ptr, out_ptr, M, N, K);
  } else if (M <= 16) {
    fp32_gate_gemv_sm120_r2_kernel<16, 512, T_X><<<(N + 1) / 2, 128, 0, stream>>>(
        x_ptr, w_ptr, b_ptr, out_ptr, M, N, K);
  } else {
    fp32_gate_gemv_sm120_r2_kernel<32, 256, T_X><<<(N + 1) / 2, 128, 0, stream>>>(
        x_ptr, w_ptr, b_ptr, out_ptr, M, N, K);
  }
}

torch::Tensor fp32_gate_gemv_sm120(
    const torch::Tensor& x,
    const torch::Tensor& w,
    const c10::optional<torch::Tensor>& bias) {
  TORCH_CHECK(x.dim() == 2 && w.dim() == 2,
              "fp32_gate_gemv_sm120 expects 2D tensors x [M, K] and w [N, K]");
  const int M = static_cast<int>(x.size(0));
  const int K = static_cast<int>(x.size(1));
  const int N = static_cast<int>(w.size(0));
  TORCH_CHECK(w.size(1) == K, "fp32_gate_gemv_sm120 K mismatch");
  TORCH_CHECK(w.scalar_type() == torch::kFloat32, "fp32_gate_gemv_sm120 expects FP32 w");
  TORCH_CHECK(x.scalar_type() == torch::kBFloat16 || x.scalar_type() == torch::kFloat32,
              "fp32_gate_gemv_sm120 expects BF16 or FP32 x");
  TORCH_CHECK(x.is_contiguous() && w.is_contiguous(),
              "fp32_gate_gemv_sm120 expects contiguous x and w");
  TORCH_CHECK(K % 4 == 0, "fp32_gate_gemv_sm120 requires K % 4 == 0, got ", K);
  TORCH_CHECK(M <= 32, "fp32_gate_gemv_sm120 supports M <= 32, got ", M);

  auto out = torch::empty({M, N}, x.options().dtype(torch::kFloat32));
  if (M == 0 || N == 0) return out;

  const float* b_ptr = nullptr;
  if (bias.has_value()) {
    TORCH_CHECK(bias->scalar_type() == torch::kFloat32 && bias->is_contiguous(),
                "fp32_gate_gemv_sm120 expects contiguous FP32 bias");
    b_ptr = bias->data_ptr<float>();
  }

  const cudaStream_t stream = c10::cuda::getCurrentCUDAStream().stream();
  if (x.scalar_type() == torch::kFloat32) {
    launch_fp32_gate_gemv_typed<float>(
        x.data_ptr<float>(), w.data_ptr<float>(), b_ptr, out.data_ptr<float>(),
        M, N, K, stream);
  } else {
    launch_fp32_gate_gemv_typed<__nv_bfloat16>(
        reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()),
        w.data_ptr<float>(), b_ptr, out.data_ptr<float>(),
        M, N, K, stream);
  }
  return out;
}

// ============================================================================
// Opt 5: Upgraded SM120 fast MXFP8 (E4M3 + linear E8M0 per-32) decode GEMV (M <= 16)
//   - M == 1: zero-shmem, zero-barrier direct __ldg kernel (4 warps/CTA = 128 threads,
//     factored E8M0 scale, L1-resident x[1, K]).
//   - 2 <= M <= 16: cooperative load of x[0..M-1, k..k+511] ONCE per CTA into
//     bank-conflict-free split even/odd BF16 shared memory (stride 68 uint4s/row),
//     8 warps/CTA for N > 1024 (4 warps/CTA for N <= 1024), factored E8M0 scale, __ldg.
// ============================================================================
__device__ __forceinline__ float dot4_fp8_bf16(
    uint32_t w_word, uint32_t x_lo, uint32_t x_hi, float sum) {
  const __half2 h0 = __half2(__nv_cvt_fp8x2_to_halfraw2(
      static_cast<__nv_fp8x2_storage_t>(w_word & 0xFFFFu), __NV_E4M3));
  const __half2 h1 = __half2(__nv_cvt_fp8x2_to_halfraw2(
      static_cast<__nv_fp8x2_storage_t>(w_word >> 16), __NV_E4M3));
  const float2 fw0 = __half22float2(h0);
  const float2 fw1 = __half22float2(h1);
  const __nv_bfloat162 xb0 = *reinterpret_cast<const __nv_bfloat162*>(&x_lo);
  const __nv_bfloat162 xb1 = *reinterpret_cast<const __nv_bfloat162*>(&x_hi);
  const float2 fx0 = __bfloat1622float2(xb0);
  const float2 fx1 = __bfloat1622float2(xb1);
  sum = fmaf(fw0.x, fx0.x, sum);
  sum = fmaf(fw0.y, fx0.y, sum);
  sum = fmaf(fw1.x, fx1.x, sum);
  sum = fmaf(fw1.y, fx1.y, sum);
  return sum;
}

__global__ void mxfp8_gemv_sm120_m1_kernel(
    const __nv_bfloat16* __restrict__ x,          // [1, K]
    const uint8_t* __restrict__ w,                // [N, K] float8_e4m3fn
    const uint8_t* __restrict__ ws,               // [N, K/32] float8_e8m0fnu (linear)
    const __nv_bfloat16* __restrict__ bias,       // [N] or nullptr
    __nv_bfloat16* __restrict__ out,              // [1, N]
    int N, int K) {
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int n = blockIdx.x * 4 + warp;
  if (n >= N) return;

  const uint8_t* w_row = w + static_cast<int64_t>(n) * K;
  const uint8_t* ws_row = ws + static_cast<int64_t>(n) * (K >> 5);

  float acc = 0.0f;
  for (int k = 0; k < K; k += 512) {
    const int col = k + (lane << 4);
    if (col < K) {
      const uint4 w_u4 = __ldg(reinterpret_cast<const uint4*>(w_row + col));
      const uint8_t s_u8 = __ldg(ws_row + (col >> 5));
      const float scale = (s_u8 == 0xFFu)
          ? 0.0f
          : __uint_as_float(static_cast<uint32_t>(s_u8) << 23);

      const uint4* xp = reinterpret_cast<const uint4*>(x + col);
      const uint4 x0 = __ldg(xp);
      const uint4 x1 = __ldg(xp + 1);

      float sum = 0.0f;
      sum = dot4_fp8_bf16(w_u4.x, x0.x, x0.y, sum);
      sum = dot4_fp8_bf16(w_u4.y, x0.z, x0.w, sum);
      sum = dot4_fp8_bf16(w_u4.z, x1.x, x1.y, sum);
      sum = dot4_fp8_bf16(w_u4.w, x1.z, x1.w, sum);
      acc = fmaf(sum, scale, acc);
    }
  }

  #pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    acc += __shfl_down_sync(0xFFFFFFFFu, acc, off);
  }
  if (lane == 0) {
    const float bval = (bias != nullptr) ? __bfloat162float(__ldg(bias + n)) : 0.0f;
    out[n] = __float2bfloat16(acc + bval);
  }
}

template <int kMaxM, int kWarps>
__global__ void mxfp8_gemv_sm120_v2_kernel(
    const __nv_bfloat16* __restrict__ x,          // [M, K]
    const uint8_t* __restrict__ w,                // [N, K] float8_e4m3fn
    const uint8_t* __restrict__ ws,               // [N, K/32] float8_e8m0fnu (linear)
    const __nv_bfloat16* __restrict__ bias,       // [N] or nullptr
    __nv_bfloat16* __restrict__ out,              // [M, N]
    int M, int N, int K) {
  constexpr int kThreads = kWarps * 32;
  constexpr int kRowStrideU4 = 68;  // 32 (even c8) + 4 pad + 32 (odd c8) -> 0 bank conflicts

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int n = blockIdx.x * kWarps + warp;
  const bool valid_n = (n < N);

  const uint8_t* w_row = valid_n ? (w + static_cast<int64_t>(n) * K) : nullptr;
  const uint8_t* ws_row = valid_n ? (ws + static_cast<int64_t>(n) * (K >> 5)) : nullptr;

  __shared__ uint4 sx_u4[kMaxM * kRowStrideU4];

  float acc[kMaxM];
  #pragma unroll
  for (int m = 0; m < kMaxM; ++m) acc[m] = 0.0f;

  const int total_u4 = M * 64;
  for (int k = 0; k < K; k += 512) {
    // Cooperative load of x[0..M-1, k..k+511] into bank-conflict-free split even/odd layout
    for (int idx = tid; idx < total_u4; idx += kThreads) {
      const int m = idx >> 6;
      const int c8 = idx & 63;
      const int g_col = k + (c8 << 3);
      const uint4 v = (g_col < K)
          ? __ldg(reinterpret_cast<const uint4*>(x + static_cast<int64_t>(m) * K + g_col))
          : make_uint4(0u, 0u, 0u, 0u);
      const int dst_slot = m * kRowStrideU4 + ((c8 & 1) ? (36 + (c8 >> 1)) : (c8 >> 1));
      sx_u4[dst_slot] = v;
    }
    __syncthreads();

    const int col = k + (lane << 4);
    if (valid_n && col < K) {
      const uint4 w_u4 = __ldg(reinterpret_cast<const uint4*>(w_row + col));
      const uint8_t s_u8 = __ldg(ws_row + (col >> 5));
      const float scale = (s_u8 == 0xFFu)
          ? 0.0f
          : __uint_as_float(static_cast<uint32_t>(s_u8) << 23);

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
        wf[i * 4 + 0] = f0.x;
        wf[i * 4 + 1] = f0.y;
        wf[i * 4 + 2] = f1.x;
        wf[i * 4 + 3] = f1.y;
      }

      #pragma unroll
      for (int m = 0; m < kMaxM; ++m) {
        if (m < M) {
          const uint4 x0 = sx_u4[m * kRowStrideU4 + lane];
          const uint4 x1 = sx_u4[m * kRowStrideU4 + 36 + lane];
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
          acc[m] = fmaf(sum, scale, acc[m]);
        }
      }
    }
    __syncthreads();
  }

  if (!valid_n) return;

  const float bval = (bias != nullptr) ? __bfloat162float(__ldg(bias + n)) : 0.0f;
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
  TORCH_CHECK(M <= 16, "mxfp8_gemv_sm120 supports M <= 16, got ", M);
  TORCH_CHECK(K % 32 == 0, "mxfp8_gemv_sm120 requires K % 32 == 0, got ", K);
  TORCH_CHECK(x.is_contiguous() && w.is_contiguous() && ws.is_contiguous(),
              "mxfp8_gemv_sm120 requires contiguous inputs");
  auto out = torch::empty({M, N}, x.options());
  if (M == 0 || N == 0) return out;
  const cudaStream_t stream = c10::cuda::getCurrentCUDAStream().stream();
  const __nv_bfloat16* b_ptr = bias.has_value()
      ? reinterpret_cast<const __nv_bfloat16*>(bias->data_ptr())
      : nullptr;

  if (M == 1) {
    const dim3 grid((N + 3) / 4);
    mxfp8_gemv_sm120_m1_kernel<<<grid, 128, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()),
        reinterpret_cast<const uint8_t*>(w.data_ptr()),
        reinterpret_cast<const uint8_t*>(ws.data_ptr()),
        b_ptr,
        reinterpret_cast<__nv_bfloat16*>(out.data_ptr()),
        N, K);
    return out;
  }

  auto launch = [&](auto max_m_tag, auto warps_tag) {
    constexpr int kMaxM = decltype(max_m_tag)::value;
    constexpr int kWarps = decltype(warps_tag)::value;
    const dim3 grid((N + kWarps - 1) / kWarps);
    mxfp8_gemv_sm120_v2_kernel<kMaxM, kWarps><<<grid, kWarps * 32, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()),
        reinterpret_cast<const uint8_t*>(w.data_ptr()),
        reinterpret_cast<const uint8_t*>(ws.data_ptr()),
        b_ptr,
        reinterpret_cast<__nv_bfloat16*>(out.data_ptr()),
        M, N, K);
  };

  auto dispatch_warps = [&](auto max_m_tag) {
    if (N <= 1024) {
      launch(max_m_tag, std::integral_constant<int, 4>{});
    } else {
      launch(max_m_tag, std::integral_constant<int, 8>{});
    }
  };

  if (M <= 4) dispatch_warps(std::integral_constant<int, 4>{});
  else if (M <= 8) dispatch_warps(std::integral_constant<int, 8>{});
  else dispatch_warps(std::integral_constant<int, 16>{});
  return out;
}

}  // namespace flan_fitq2

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("fitq2_ml5_moe_forward", &flan_fitq2::fitq2_ml5_moe_forward,
        "SM120 FITQ 2.0 v2 mixed-code fused non-gated MoE forward for Mistral 5",
        py::arg("x"), py::arg("topk_ids"), py::arg("topk_weights"),
        py::arg("w1_pool"), py::arg("w1_offsets"), py::arg("w1_codes"),
        py::arg("w1_srow_u"), py::arg("w1_suh"), py::arg("w1_svh"),
        py::arg("w2_pool"), py::arg("w2_offsets"), py::arg("w2_codes"),
        py::arg("w2_srow_u"), py::arg("w2_suh"), py::arg("w2_svh"),
        py::arg("clamp_scale"), py::arg("out"),
        py::arg("w2_k_splits_override") = 0,
        py::arg("group_min_m") = 5);
  m.def("fitq2_had_rows", &flan_fitq2::fitq2_had_rows,
        "SM120 FITQ 2.0 batched H_128 row transform (optional fused clamped_relu2)",
        py::arg("x"), py::arg("row_expert"), py::arg("suh"), py::arg("out"),
        py::arg("clamp_scale") = 0.0);
  m.def("fitq2_dequant_tiles_bf16", &flan_fitq2::fitq2_dequant_tiles_bf16,
        "SM120 FITQ 2.0 single-launch mixed-code dequant to BF16");
  m.def("mxfp8_gemv_sm120", &flan_fitq2::mxfp8_gemv_sm120,
        "SM120 fast MXFP8 (E4M3 + linear E8M0) decode GEMV for M <= 16",
        py::arg("x"), py::arg("w"), py::arg("ws"),
        py::arg("bias") = c10::nullopt);
  m.def("fp32_gate_gemv_sm120", &flan_fitq2::fp32_gate_gemv_sm120,
        "SM120 fast FP32 gate GEMV ([M, K] x [N, K] -> [M, N] FP32) for M <= 32",
        py::arg("x"), py::arg("w"),
        py::arg("bias") = c10::nullopt);
}
