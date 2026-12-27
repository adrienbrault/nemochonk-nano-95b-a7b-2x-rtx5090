// SPDX-License-Identifier: Apache-2.0
// SM120 (RTX 5090, sm_120a) zero-materialization fused grouped Tensor-Core FITQ 2.0 MoE
// prefill pipeline for Mistral 5 NemoChonk-Nano-95B-A7B:
//   - Stage A  (fitq2_prefill_route_and_prerot_kernel + scan + scatter):
//       100% GPU-only parallel routing & tile scheduler (zero host syncs, CUDA-graph safe):
//         * A1 Blocks 0..M-1: zero out_f32[m] + pre-rotate x[m] with shared 1D w1_suh + H_128
//           into BF16 x_rot[m] and exact FP32 sum_x[m] (sum of BF16-rounded x_rot[m]).
//         * A1 Blocks M..M+P-1 (P=16): P-way parallel SMEM expert histogram over disjoint token slices.
//         * A1b (1 block): reduce P histograms -> exclusive prefix scan -> emit PrefillTile worklist.
//         * A1c (P blocks): parallel scatter with 0 per-element integer division (incremental tok/slot).
//       Optional Stage A2 (only when w1_suh is 2D per-expert): per-assignment x pre-rotation.
//   - Stage B1 (cutlass_fitq2_prefill_w1_tc_kernel):
//       Zero-materialization fused grouped Tensor-Core W1 GEMM (`mma.sync.m16n8k16` BF16->FP32)
//       with zero-transpose K-bijection (swap-AB: A = W[16,16], B = X^T[16,8]), 3-stage cp.async
//       K_STAGE=64 activation ring (1 sync/stage, 32 KiB/CTA -> 3 CTAs/SM = 24 warps/SM at 80 regs,
//       0/0/0 spills), 4-tile stage-ahead streaming weight prefetch (`ld.global.cs.u32` preserving
//       L2-resident mid_rot/out_f32), compact 4-reg register-shuffle FITQ2 decode + PRMT/hsub2
//       u8->BF16x2 conversion, uniform n_m8 early-skip, and 4x-batched fused W1->W2 epilogue:
//         srow_u * (acc - centre * sum_x) -> H_128 -> w1_svh (with output_mask) ->
//         clamped_relu2 -> BF16 round -> w2_suh -> H_128 -> BF16 mid_rot + per-128 mid_sum.
//   - Stage B2 (cutlass_fitq2_prefill_w2_tc_kernel):
//       Zero-materialization fused grouped Tensor-Core W2 GEMM (3-stage cp.async, 4-tile cs
//       prefetch, 3 CTAs/SM at 80 regs, 0/0/0 spills) reading contiguous BF16 mid_rot and
//       summing per-128 mid_sum partials in registers, with 4x-batched fused epilogue:
//         srow_u * (acc - centre * sum_mid) -> H_128 -> w2_svh * routed_weight ->
//         FP32 atomicAdd into L2-resident out_f32[tok_id, n].
//   - Stage C  (fp32_to_bf16_vec4_kernel):
//       Vectorized float4 -> __nv_bfloat162 output cast.

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <c10/cuda/CUDAStream.h>
#include <torch/extension.h>
#include <cstdint>
#include <cmath>
#include <algorithm>
#include <tuple>

namespace flan_fitq2_prefill {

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

// Compact 4-register register-shuffle packed-tile decoder (zero SMEM, zero __syncwarp;
// packs 8 small lane/shift indices into 2 uint32s to unlock 3 CTAs/SM at 80 regs w/ 0 spills).
// Lane `lane = (gid << 2) | tid4` decodes:
//   w_lo bytes [0..3] = W[gid,     tid4*4 + {0,1,2,3}]  (unsigned int in [0, 57])
//   w_hi bytes [0..3] = W[gid + 8, tid4*4 + {0,1,2,3}]  (unsigned int in [0, 57])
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

// Exact uint8x4 (values in [0, 127]) -> two packed __nv_bfloat162 registers (4 ops total).
// For b in [0, 127], (0x4300 | b) is the exact BF16 representation of (128.0 + b),
// and subtracting 128.0 (0x4300) yields exact bf16(b) with zero rounding error.
__device__ __forceinline__ void u8x4_to_bf16x2_pair(
    uint32_t w, uint32_t& lo_bf162, uint32_t& hi_bf162) {
  union Bf16x2Bits {
    uint32_t u;
    __nv_bfloat162 b;
  };
  Bf16x2Bits p0, p1, c128, r0, r1;
  p0.u = __byte_perm(w, 0x43u, 0x4140u);
  p1.u = __byte_perm(w, 0x43u, 0x4342u);
  c128.u = 0x43004300u;
  r0.b = __hsub2(p0.b, c128.b);
  r1.b = __hsub2(p1.b, c128.b);
  lo_bf162 = r0.u;
  hi_bf162 = r1.u;
}

// SM80+/SM120 Tensor Core BF16 MMA: D[16,8] += A[16,16] * B[16,8] (A row-major, B col-major).
// With swap-AB (A = W[16,16], B = X^T[16,8]) and K-bijection pi:
//   pi(2*tid4 + s)     = 4*tid4 + s      (s in {0, 1})  -> (a0, a1) paired with b0
//   pi(2*tid4 + 8 + s) = 4*tid4 + 2 + s  (s in {0, 1})  -> (a2, a3) paired with b1
// Both FITQ2 decoded weights and contiguous BF16 activation rows map directly with zero shuffles.
__device__ __forceinline__ void mma_m16n8k16_bf16(
    float (&d)[4],
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
      "{%0, %1, %2, %3}, "
      "{%4, %5, %6, %7}, "
      "{%8, %9}, "
      "{%0, %1, %2, %3};\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

// Streaming L2 evict-first weight load so 661 MB/layer of packed FITQ2 weights
// does not evict L2-resident x_rot, 80 MiB mid_rot, or out_f32 accumulation tiles.
__device__ __forceinline__ uint32_t ld_fitq2_w(const uint32_t* ptr) {
  uint32_t v;
  asm volatile("ld.global.cs.u32 %0, [%1];\n" : "=r"(v) : "l"(ptr));
  return v;
}

__device__ __forceinline__ void cp_async_cg_16(void* smem_ptr, const void* gmem_ptr) {
  const uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
  asm volatile(
      "cp.async.cg.shared.global [%0], [%1], 16;\n"
      :: "r"(smem_addr), "l"(gmem_ptr)
      : "memory");
}

__device__ __forceinline__ void cp_async_commit() {
  asm volatile("cp.async.commit_group;\n" ::: "memory");
}

template <int kN>
__device__ __forceinline__ void cp_async_wait() {
  asm volatile("cp.async.wait_group %0;\n" :: "n"(kN) : "memory");
}

// Single-warp register-only normalized Sylvester Hadamard H_128 (zero SMEM, zero __syncthreads).
__device__ __forceinline__ void warp_hadamard128_regs(
    float& v0, float& v1, float& v2, float& v3, int lane) {
  constexpr float kInvSqrt128 = 0.08838834764831845f;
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
  v0 = (t0 + t2) * kInvSqrt128;
  v1 = (t1 + t3) * kInvSqrt128;
  v2 = (t0 - t2) * kInvSqrt128;
  v3 = (t1 - t3) * kInvSqrt128;
}

// In-place Sylvester Hadamard H_128 on contiguous blocks of length 128 covering [0..len).
__device__ __forceinline__ void hadamard128_smem_inplace(float* smem, int len) {
  __syncthreads();
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int num_warps = blockDim.x >> 5;
  const int num_blocks128 = len >> 7;
  for (int b = warp; b < num_blocks128; b += num_warps) {
    float* blk = smem + (b << 7);
    float v0 = blk[lane];
    float v1 = blk[lane + 32];
    float v2 = blk[lane + 64];
    float v3 = blk[lane + 96];
    warp_hadamard128_regs(v0, v1, v2, v3, lane);
    blk[lane]      = v0;
    blk[lane + 32] = v1;
    blk[lane + 64] = v2;
    blk[lane + 96] = v3;
  }
  __syncthreads();
}

// 16-byte aligned prefill M-tile descriptor (TILE_M = 64).
struct alignas(16) PrefillTile {
  int32_t expert;
  int32_t m_start;
  int32_t m_len;
  int32_t pad;
};

static constexpr int kTileM = 64;
static constexpr int kStrideK = 80;              // 80 BF16s = 160 B -> 0 bank conflicts (STS.128 & LDS.64)
static constexpr int kStageElems = kTileM * kStrideK;  // 5120 BF16s = 10 KiB per stage
static constexpr int kEpiStride = 132;           // 132 floats -> 0 bank conflicts for 8x128 epilogue

static constexpr int kRouteParts = 16;

// ============================================================================
// Stage A1: Parallel zero out_f32 + 1D x pre-rotation (blocks 0..M-1)
//           AND P-way parallel SMEM expert histogram (blocks M..M+P-1, 0 global atomics!)
// Grid: (M + P), Block: 256
// ============================================================================
__global__ void fitq2_prefill_route_and_prerot_kernel(
    const __nv_bfloat16* __restrict__ x,          // [M, H]
    const __half* __restrict__ w1_suh,            // [H] if 1D shared, else nullptr
    __nv_bfloat16* __restrict__ x_rot,            // [M, H] if 1D shared, else nullptr
    float* __restrict__ sum_x,                    // [M] if 1D shared, else nullptr
    float* __restrict__ out_f32,                  // [M, H]
    const int32_t* __restrict__ topk_ids,         // [R]
    int32_t* __restrict__ part_hist,              // [P, E]
    int M, int H, int topk, int E, int P) {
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

      // Write BF16 x_rot[bid] and accumulate exact sum of BF16-rounded values
      uint2* dst4 = reinterpret_cast<uint2*>(x_rot + static_cast<int64_t>(bid) * H);
      float local_sum = 0.0f;
      for (int i = tid; i < h4; i += blockDim.x) {
        const float4 v = *reinterpret_cast<const float4*>(sx + (i << 2));
        const __nv_bfloat162 b0 = __floats2bfloat162_rn(v.x, v.y);
        const __nv_bfloat162 b1 = __floats2bfloat162_rn(v.z, v.w);
        uint2 packed;
        packed.x = *reinterpret_cast<const uint32_t*>(&b0);
        packed.y = *reinterpret_cast<const uint32_t*>(&b1);
        dst4[i] = packed;
        const float2 f0 = __bfloat1622float2(b0);
        const float2 f1 = __bfloat1622float2(b1);
        local_sum += (f0.x + f0.y) + (f1.x + f1.y);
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

  // Blocks M..M+P-1: partial expert histogram over disjoint token slice [m0, m1)
  const int p = bid - M;
  const int m0 = static_cast<int>((static_cast<int64_t>(M) * p) / P);
  const int m1 = static_cast<int>((static_cast<int64_t>(M) * (p + 1)) / P);
  const int64_t r0 = static_cast<int64_t>(m0) * topk;
  const int64_t r1 = static_cast<int64_t>(m1) * topk;

  int32_t* s_counts = reinterpret_cast<int32_t*>(raw_smem);
  for (int e = tid; e < E; e += blockDim.x) {
    s_counts[e] = 0;
  }
  __syncthreads();

  for (int64_t i = r0 + tid; i < r1; i += blockDim.x) {
    const int32_t e = __ldg(topk_ids + i);
    if (e >= 0 && e < E) {
      atomicAdd(&s_counts[e], 1);
    }
  }
  __syncthreads();

  int32_t* dst_hist = part_hist + static_cast<int64_t>(p) * E;
  for (int e = tid; e < E; e += blockDim.x) {
    dst_hist[e] = s_counts[e];
  }
}

// Stage A1b (1 block, ~2 us): reduce P partial histograms -> exclusive scan -> emit tiles
// and per-partition scatter offsets part_hist[p, e] in-place.
__global__ void fitq2_prefill_route_scan_kernel(
    int32_t* __restrict__ part_hist,              // [P, E] in: counts -> out: scatter offsets
    PrefillTile* __restrict__ tiles,              // [max_tiles]
    int32_t* __restrict__ num_tiles,              // [1]
    int32_t* __restrict__ total_valid,            // [1]
    int E, int P) {
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;

  extern __shared__ int32_t raw_i32[];
  int32_t* s_counts   = raw_i32;
  int32_t* s_base     = s_counts + E;
  int32_t* s_tile_off = s_base + E;

  for (int e = tid; e < E; e += blockDim.x) {
    int32_t sum = 0;
    for (int p = 0; p < P; ++p) {
      const int32_t c = part_hist[p * E + e];
      part_hist[p * E + e] = sum;
      sum += c;
    }
    s_counts[e] = sum;
  }
  __syncthreads();

  __shared__ int32_t warp_tot_a[8];
  __shared__ int32_t warp_tot_t[8];
  __shared__ int32_t chunk_sum_a;
  __shared__ int32_t chunk_sum_t;

  int32_t running_a = 0;
  int32_t running_t = 0;
  for (int base_e = 0; base_e < E; base_e += 256) {
    const int e = base_e + tid;
    const int32_t v_a = (e < E) ? s_counts[e] : 0;
    const int32_t v_t = (v_a + kTileM - 1) >> 6;

    int32_t inc_a = v_a;
    int32_t inc_t = v_t;
    #pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
      const int32_t na = __shfl_up_sync(0xFFFFFFFFu, inc_a, off);
      const int32_t nt = __shfl_up_sync(0xFFFFFFFFu, inc_t, off);
      if (lane >= off) {
        inc_a += na;
        inc_t += nt;
      }
    }
    if (lane == 31) {
      warp_tot_a[warp] = inc_a;
      warp_tot_t[warp] = inc_t;
    }
    __syncthreads();

    if (warp == 0) {
      int32_t wa = (lane < 8) ? warp_tot_a[lane] : 0;
      int32_t wt = (lane < 8) ? warp_tot_t[lane] : 0;
      const int32_t wa0 = wa;
      const int32_t wt0 = wt;
      #pragma unroll
      for (int off = 1; off < 8; off <<= 1) {
        const int32_t na = __shfl_up_sync(0xFFFFFFFFu, wa, off);
        const int32_t nt = __shfl_up_sync(0xFFFFFFFFu, wt, off);
        if (lane >= off) {
          wa += na;
          wt += nt;
        }
      }
      if (lane < 8) {
        warp_tot_a[lane] = wa - wa0;
        warp_tot_t[lane] = wt - wt0;
      }
      if (lane == 7) {
        chunk_sum_a = wa;
        chunk_sum_t = wt;
      }
    }
    __syncthreads();

    if (e < E) {
      s_base[e]     = running_a + warp_tot_a[warp] + (inc_a - v_a);
      s_tile_off[e] = running_t + warp_tot_t[warp] + (inc_t - v_t);
    }
    running_a += chunk_sum_a;
    running_t += chunk_sum_t;
    __syncthreads();
  }

  if (tid == 0) {
    *num_tiles = running_t;
    *total_valid = running_a;
  }

  for (int e = tid; e < E; e += blockDim.x) {
    const int32_t base = s_base[e];
    for (int p = 0; p < P; ++p) {
      part_hist[p * E + e] += base;
    }
    const int32_t cnt = s_counts[e];
    if (cnt > 0) {
      const int32_t t_base = s_tile_off[e];
      const int32_t nt = (cnt + kTileM - 1) >> 6;
      for (int32_t k = 0; k < nt; ++k) {
        const int32_t off = k << 6;
        const int32_t rem = cnt - off;
        PrefillTile tile;
        tile.expert = e;
        tile.m_start = base + off;
        tile.m_len = (rem < kTileM) ? rem : kTileM;
        tile.pad = 0;
        tiles[t_base + k] = tile;
      }
    }
  }
}

// Stage A1c (P blocks, ~4 us): parallel scatter with 0 per-element integer division.
__global__ void fitq2_prefill_route_scatter_kernel(
    const int32_t* __restrict__ topk_ids,         // [R]
    const float* __restrict__ topk_weights,       // [R]
    const int32_t* __restrict__ part_off,         // [P, E]
    int32_t* __restrict__ sorted_tok_ids,         // [R]
    float* __restrict__ sorted_weights,           // [R]
    int32_t* __restrict__ sorted_expert,          // [R] or nullptr
    int M, int topk, int E, int P) {
  const int p = blockIdx.x;
  const int tid = threadIdx.x;
  const int m0 = static_cast<int>((static_cast<int64_t>(M) * p) / P);
  const int m1 = static_cast<int>((static_cast<int64_t>(M) * (p + 1)) / P);

  extern __shared__ int32_t s_cursor[];
  const int32_t* my_off = part_off + static_cast<int64_t>(p) * E;
  for (int e = tid; e < E; e += blockDim.x) {
    s_cursor[e] = my_off[e];
  }
  __syncthreads();

  const int n_tok = m1 - m0;
  const int64_t total_r = static_cast<int64_t>(n_tok) * topk;
  int64_t idx = tid;
  if (idx < total_r) {
    int tok_rel = static_cast<int>(idx / topk);
    int slot = static_cast<int>(idx) - tok_rel * topk;
    const int step_tok = static_cast<int>(blockDim.x) / topk;
    const int step_slot = static_cast<int>(blockDim.x) - step_tok * topk;
    while (idx < total_r) {
      const int64_t g_idx = static_cast<int64_t>(m0 + tok_rel) * topk + slot;
      const int32_t e = __ldg(topk_ids + g_idx);
      if (e >= 0 && e < E) {
        const int32_t pos = atomicAdd(&s_cursor[e], 1);
        sorted_tok_ids[pos] = m0 + tok_rel;
        sorted_weights[pos] = __ldg(topk_weights + g_idx);
        if (sorted_expert != nullptr) {
          sorted_expert[pos] = e;
        }
      }
      idx += blockDim.x;
      tok_rel += step_tok;
      slot += step_slot;
      if (slot >= topk) {
        slot -= topk;
        tok_rel += 1;
      }
    }
  }
}

// Optional Stage A2 (only when w1_suh is 2D [E, H]):
// Pre-rotate compacted valid assignments into x_rot_sorted[pos, H] BF16 + sum_x_sorted[pos] FP32.
__global__ void fitq2_prefill_prerot_2d_kernel(
    const __nv_bfloat16* __restrict__ x,            // [M, H]
    const __half* __restrict__ w1_suh,              // [E, H]
    const int32_t* __restrict__ sorted_tok_ids,     // [R]
    const int32_t* __restrict__ sorted_expert,      // [R]
    const int32_t* __restrict__ total_valid,        // [1]
    __nv_bfloat16* __restrict__ x_rot_sorted,       // [R, H]
    float* __restrict__ sum_x_sorted,               // [R]
    int H) {
  const int pos = blockIdx.x;
  if (pos >= __ldg(total_valid)) return;

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int tok = __ldg(sorted_tok_ids + pos);
  const int e = __ldg(sorted_expert + pos);

  extern __shared__ float sx[];
  const __nv_bfloat16* x_row = x + static_cast<int64_t>(tok) * H;
  const __half* suh_row = w1_suh + static_cast<int64_t>(e) * H;
  for (int i = tid; i < H; i += blockDim.x) {
    sx[i] = __bfloat162float(__ldg(x_row + i)) * __half2float(__ldg(suh_row + i));
  }
  hadamard128_smem_inplace(sx, H);

  const int h4 = H >> 2;
  uint2* dst4 = reinterpret_cast<uint2*>(x_rot_sorted + static_cast<int64_t>(pos) * H);
  float local_sum = 0.0f;
  for (int i = tid; i < h4; i += blockDim.x) {
    const float4 v = *reinterpret_cast<const float4*>(sx + (i << 2));
    const __nv_bfloat162 b0 = __floats2bfloat162_rn(v.x, v.y);
    const __nv_bfloat162 b1 = __floats2bfloat162_rn(v.z, v.w);
    uint2 packed;
    packed.x = *reinterpret_cast<const uint32_t*>(&b0);
    packed.y = *reinterpret_cast<const uint32_t*>(&b1);
    dst4[i] = packed;
    const float2 f0 = __bfloat1622float2(b0);
    const float2 f1 = __bfloat1622float2(b1);
    local_sum += (f0.x + f0.y) + (f1.x + f1.y);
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
    if (lane == 0) sum_x_sorted[pos] = s;
  }
}

// ============================================================================
// Shared Tensor-Core FITQ2 Inner K-Loop (K_STAGE = 64, double-buffered cp.async)
//   Computes acc[mi][0..3] = W_raw[warp*16..+16, 0..K) @ X[m_start..m_end, 0..K)^T
//   (factored -centre * sum_x subtraction happens once in epilogue!).
// ============================================================================
template <int kCode, bool kIndexedX>
__device__ __forceinline__ void fitq2_tc_gemm_k_loop(
    const uint32_t* __restrict__ w_ntile_base,
    const __nv_bfloat16* __restrict__ x_base,
    const int32_t* __restrict__ s_tok_ids,
    __nv_bfloat16* __restrict__ sX,
    int m_start,
    int m_len,
    int n_m8,
    int K,
    int tid,
    int lane,
    float (&acc)[8][4]) {
  using S = Fq2Spec<kCode>;
  const LaneTileAddr<kCode> addr(lane);
  const int gid = lane >> 2;
  const int tid4 = lane & 3;
  const int num_stages = K >> 6;
  const int n_vecs = n_m8 << 6;  // n_m8 * 8 rows * 8 (16B chunks / row)

  #pragma unroll
  for (int mi = 0; mi < 8; ++mi) {
    acc[mi][0] = 0.0f;
    acc[mi][1] = 0.0f;
    acc[mi][2] = 0.0f;
    acc[mi][3] = 0.0f;
  }

  auto issue_stage = [&](int stage_idx, __nv_bfloat16* dst_stage) {
    const int k_off = stage_idx << 6;
    for (int idx = tid; idx < n_vecs; idx += 256) {
      const int r = idx >> 3;
      const int v = idx & 7;
      __nv_bfloat16* dst = dst_stage + r * kStrideK + (v << 3);
      if (r < m_len) {
        const int row_idx = kIndexedX ? s_tok_ids[r] : (m_start + r);
        const __nv_bfloat16* src =
            x_base + static_cast<int64_t>(row_idx) * K + k_off + (v << 3);
        cp_async_cg_16(dst, src);
      } else {
        *reinterpret_cast<uint4*>(dst) = make_uint4(0u, 0u, 0u, 0u);
      }
    }
    cp_async_commit();
  };

  if (num_stages == 0) return;

  // Prologue: 3-stage cp.async ring (stages 0 & 1 in flight, 1 __syncthreads()/stage)
  // + 4-tile stage-ahead streaming weight prefetch (420 B/warp -> 1.71 MB in flight at 3 CTAs/SM!)
  issue_stage(0, sX);
  if (num_stages > 1) {
    issue_stage(1, sX + kStageElems);
  }
  const bool w_lane = (lane < S::kW);
  const uint32_t* w_stage_ptr = w_ntile_base + lane;
  uint32_t w_buf[4];
  #pragma unroll
  for (int j = 0; j < 4; ++j) {
    w_buf[j] = w_lane ? ld_fitq2_w(w_stage_ptr + j * S::kW) : 0u;
  }

  int cur_buf = 0;
  int iss_buf = 2;
  for (int ks = 0; ks < num_stages; ++ks) {
    __nv_bfloat16* sX_cur = sX + cur_buf * kStageElems;
    const bool has_next_stage = (ks + 1 < num_stages);
    const uint32_t* w_next_stage_ptr = w_stage_ptr + static_cast<int64_t>((ks + 1) << 2) * S::kW;

    if (has_next_stage) {
      cp_async_wait<1>();
    } else {
      cp_async_wait<0>();
    }
    __syncthreads();

    #pragma unroll
    for (int tk_sub = 0; tk_sub < 4; ++tk_sub) {
      const uint32_t w_this = w_buf[tk_sub];
      uint32_t w_pref = 0u;
      if (has_next_stage && w_lane) {
        w_pref = ld_fitq2_w(w_next_stage_ptr + tk_sub * S::kW);
      }

      uint32_t w_lo, w_hi;
      addr.decode_pair_reg(w_this, w_lo, w_hi);

      uint32_t a0, a1, a2, a3;
      u8x4_to_bf16x2_pair(w_lo, a0, a2);
      u8x4_to_bf16x2_pair(w_hi, a1, a3);

      const __nv_bfloat16* sX_k = sX_cur + (tk_sub << 4);
      #pragma unroll
      for (int mi = 0; mi < 8; ++mi) {
        if (mi < n_m8) {
          const uint2 xb = *reinterpret_cast<const uint2*>(
              sX_k + (mi * 8 + gid) * kStrideK + (tid4 << 2));
          mma_m16n8k16_bf16(acc[mi], a0, a1, a2, a3, xb.x, xb.y);
        }
      }
      w_buf[tk_sub] = w_pref;
    }

    // iss_buf was last read in iteration ks-1 (before this iteration's __syncthreads()),
    // so issuing stage ks+2 into iss_buf needs no second barrier per stage.
    if (ks + 2 < num_stages) {
      issue_stage(ks + 2, sX + iss_buf * kStageElems);
    }
    cur_buf = (cur_buf == 2) ? 0 : (cur_buf + 1);
    iss_buf = (iss_buf == 2) ? 0 : (iss_buf + 1);
  }
  __syncthreads();
}

template <bool kIndexedX>
__device__ __forceinline__ float fitq2_tc_gemm_dispatch(
    int code,
    const uint32_t* __restrict__ exp_base,
    int n_tile,
    int k_tiles,
    const __nv_bfloat16* __restrict__ x_base,
    const int32_t* __restrict__ s_tok_ids,
    __nv_bfloat16* __restrict__ sX,
    int m_start,
    int m_len,
    int n_m8,
    int K,
    int tid,
    int lane,
    float (&acc)[8][4]) {
  const int64_t tile_base = static_cast<int64_t>(n_tile) * k_tiles;
  switch (code) {
    case kFq2p5:
      fitq2_tc_gemm_k_loop<kFq2p5, kIndexedX>(
          exp_base + tile_base * Fq2Spec<kFq2p5>::kW,
          x_base, s_tok_ids, sX, m_start, m_len, n_m8, K, tid, lane, acc);
      return Fq2Spec<kFq2p5>::kCentre;
    case kFq3:
      fitq2_tc_gemm_k_loop<kFq3, kIndexedX>(
          exp_base + tile_base * Fq2Spec<kFq3>::kW,
          x_base, s_tok_ids, sX, m_start, m_len, n_m8, K, tid, lane, acc);
      return Fq2Spec<kFq3>::kCentre;
    case kFq3p5:
      fitq2_tc_gemm_k_loop<kFq3p5, kIndexedX>(
          exp_base + tile_base * Fq2Spec<kFq3p5>::kW,
          x_base, s_tok_ids, sX, m_start, m_len, n_m8, K, tid, lane, acc);
      return Fq2Spec<kFq3p5>::kCentre;
    case kFq4:
      fitq2_tc_gemm_k_loop<kFq4, kIndexedX>(
          exp_base + tile_base * Fq2Spec<kFq4>::kW,
          x_base, s_tok_ids, sX, m_start, m_len, n_m8, K, tid, lane, acc);
      return Fq2Spec<kFq4>::kCentre;
    default:
      return 0.0f;
  }
}

// ============================================================================
// Stage B1: Zero-Materialization Fused Grouped Tensor-Core W1 Kernel
//   y1_tilde = W1_raw[e] @ x_rot - centre_w1[e] * sum_x
//   y1       = w1_svh[e] * H_128(w1_srow_u[e] * y1_tilde)
//   mid_bf16 = bf16(clamped_relu2(y1, clamp_scale))
//   mid_rot  = bf16(H_128(w2_suh[e] * float(mid_bf16)))  -> BF16 [R_valid, I] (sorted order!)
//   mid_sum  = sum_128(float(mid_rot))                   -> FP32 [R_valid, I / 128]
// Grid: (I / 128, max_tiles), Block: 256 (8 warps = 128 output rows)
// ============================================================================
// NOTE: "cutlass_" prefix enables CUDA 13.0+ ptxas SM120 LDS/HMMA interleaving
// pass. __launch_bounds__(256, 3) + compact LaneTileAddr hits 80 regs / 32 KiB SMEM
// (3 CTAs/SM = 24 warps/SM, 0/0/0 spills; +15.6% to +19.0% across M=1024..4096).
template <bool kIndexedX>
__global__ __launch_bounds__(256, 3) void cutlass_fitq2_prefill_w1_tc_kernel(
    const __nv_bfloat16* __restrict__ x_rot,         // [M, K] if kIndexedX else [R, K]
    const float* __restrict__ sum_x,                 // [M] if kIndexedX else [R]
    const int32_t* __restrict__ sorted_tok_ids,      // [R]
    const PrefillTile* __restrict__ tiles,           // [max_tiles]
    const int32_t* __restrict__ num_tiles,           // [1]
    const uint32_t* __restrict__ w1_pool,
    const int64_t* __restrict__ w1_offsets,
    const int32_t* __restrict__ w1_codes,
    const float* __restrict__ w1_srow_u,             // [E, N]
    const __half* __restrict__ w1_svh,               // [E, N] (output_mask folded in)
    const __half* __restrict__ w2_suh,               // [E, N] or [N]
    bool w2_suh_shared,
    __nv_bfloat16* __restrict__ mid_rot,             // [R, N] (compacted sorted order)
    float* __restrict__ mid_sum,                     // [R, N / 128]
    int K, int N,
    float clamp_scale, float inv_clamp_scale) {
  const int tile_idx = blockIdx.y;
  if (tile_idx >= __ldg(num_tiles)) return;

  const PrefillTile tile = tiles[tile_idx];
  const int e = tile.expert;
  const int m_start = tile.m_start;
  const int m_len = tile.m_len;
  const int n_m8 = (m_len + 7) >> 3;

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int gid = lane >> 2;
  const int tid4 = lane & 3;

  const int n_blk = blockIdx.x;
  const int n_block = n_blk << 7;
  const int n_tile = (n_blk << 3) + warp;
  const int k_tiles = K >> 4;

  extern __shared__ __align__(16) uint8_t dyn_smem[];
  __nv_bfloat16* sX = reinterpret_cast<__nv_bfloat16*>(dyn_smem);  // [2 * 64 * 80] = 20 KiB

  __shared__ int32_t s_tok_ids[kTileM];
  __shared__ float s_sum_x[kTileM];
  __shared__ float s_srow_u[128];
  __shared__ float s_w1_svh[128];
  __shared__ float s_w2_suh[128];

  // Preload tile metadata and per-128-block scales into SMEM once per CTA
  if (tid < m_len) {
    if constexpr (kIndexedX) {
      const int tok = __ldg(sorted_tok_ids + m_start + tid);
      s_tok_ids[tid] = tok;
      s_sum_x[tid] = __ldg(sum_x + tok);
    } else {
      s_tok_ids[tid] = m_start + tid;
      s_sum_x[tid] = __ldg(sum_x + m_start + tid);
    }
  }
  if (tid < 128) {
    const int64_t row_off = static_cast<int64_t>(e) * N + n_block + tid;
    s_srow_u[tid] = __ldg(w1_srow_u + row_off);
    s_w1_svh[tid] = __half2float(__ldg(w1_svh + row_off));
    s_w2_suh[tid] = w2_suh_shared
        ? __half2float(__ldg(w2_suh + n_block + tid))
        : __half2float(__ldg(w2_suh + row_off));
  }
  __syncthreads();

  const int code = __ldg(w1_codes + e);
  const uint32_t* exp_base = w1_pool + __ldg(w1_offsets + e);

  float acc[8][4];
  const float centre = fitq2_tc_gemm_dispatch<kIndexedX>(
      code, exp_base, n_tile, k_tiles,
      x_rot, s_tok_ids, sX, m_start, m_len, n_m8, K, tid, lane, acc);

  // Fused Epilogue: reuse 30 KiB sX as 4x-batched s_epi[32 * 132] FP32 (16.5 KiB <= 30 KiB)
  // Cuts epilogue barriers from 16 down to 4 (or 1 when n_m8 <= 4) and hoists scale regs.
  float* s_epi = reinterpret_cast<float*>(sX);
  const float sr_lo = s_srow_u[(warp << 4) + gid];
  const float sr_hi = s_srow_u[(warp << 4) + gid + 8];
  const int num_n_blk = N >> 7;
  const int r_lo = (warp << 4) + gid;
  const int r_hi = r_lo + 8;

  float r_svh[4], r_suh[4];
  #pragma unroll
  for (int j = 0; j < 4; ++j) {
    const int idx = lane + (j << 5);
    r_svh[j] = s_w1_svh[idx];
    r_suh[j] = s_w2_suh[idx];
  }

  #pragma unroll
  for (int grp = 0; grp < 2; ++grp) {
    const int mi_base = grp << 2;
    if (mi_base < n_m8) {
      #pragma unroll
      for (int dm = 0; dm < 4; ++dm) {
        const int mi = mi_base + dm;
        if (mi < n_m8) {
          const int c0 = (mi << 3) + (tid4 << 1);
          const int c1 = c0 + 1;
          const float sx0 = (c0 < m_len) ? s_sum_x[c0] : 0.0f;
          const float sx1 = (c1 < m_len) ? s_sum_x[c1] : 0.0f;

          const float y0 = (acc[mi][0] - centre * sx0) * sr_lo;
          const float y1 = (acc[mi][1] - centre * sx1) * sr_lo;
          const float y2 = (acc[mi][2] - centre * sx0) * sr_hi;
          const float y3 = (acc[mi][3] - centre * sx1) * sr_hi;

          const int row_base = (dm << 3) + (tid4 << 1);
          s_epi[(row_base + 0) * kEpiStride + r_lo] = y0;
          s_epi[(row_base + 1) * kEpiStride + r_lo] = y1;
          s_epi[(row_base + 0) * kEpiStride + r_hi] = y2;
          s_epi[(row_base + 1) * kEpiStride + r_hi] = y3;
        }
      }
      __syncthreads();

      #pragma unroll
      for (int dm = 0; dm < 4; ++dm) {
        const int c = ((mi_base + dm) << 3) + warp;
        if (c < m_len) {
          const float* sy_c = s_epi + ((dm << 3) + warp) * kEpiStride;
          float v0 = sy_c[lane];
          float v1 = sy_c[lane + 32];
          float v2 = sy_c[lane + 64];
          float v3 = sy_c[lane + 96];
          warp_hadamard128_regs(v0, v1, v2, v3, lane);

          const float vals[4] = {v0, v1, v2, v3};
          float u[4];
          #pragma unroll
          for (int j = 0; j < 4; ++j) {
            const float y = vals[j] * r_svh[j];
            const float clamped = (clamp_scale > 0.0f)
                ? (clamp_scale * tanhf(y * inv_clamp_scale))
                : y;
            const float relu = fmaxf(0.0f, clamped);
            // Match exact BF16 intermediate boundary before W2 suh + H_128
            const float m_bf16 = __bfloat162float(__float2bfloat16(relu * relu));
            u[j] = m_bf16 * r_suh[j];
          }

          float u0 = u[0], u1 = u[1], u2 = u[2], u3 = u[3];
          warp_hadamard128_regs(u0, u1, u2, u3, lane);

          // Round mid_rot to BF16 and compute exact mid_sum over the BF16 values!
          const __nv_bfloat16 b0 = __float2bfloat16(u0);
          const __nv_bfloat16 b1 = __float2bfloat16(u1);
          const __nv_bfloat16 b2 = __float2bfloat16(u2);
          const __nv_bfloat16 b3 = __float2bfloat16(u3);

          const int pos = m_start + c;
          __nv_bfloat16* dst_rot = mid_rot + static_cast<int64_t>(pos) * N + n_block;
          dst_rot[lane]      = b0;
          dst_rot[lane + 32] = b1;
          dst_rot[lane + 64] = b2;
          dst_rot[lane + 96] = b3;

          float blk_sum = (__bfloat162float(b0) + __bfloat162float(b1))
                        + (__bfloat162float(b2) + __bfloat162float(b3));
          #pragma unroll
          for (int off = 16; off > 0; off >>= 1) {
            blk_sum += __shfl_xor_sync(0xFFFFFFFFu, blk_sum, off);
          }
          if (lane == 0) {
            mid_sum[static_cast<int64_t>(pos) * num_n_blk + n_blk] = blk_sum;
          }
        }
      }
      if (grp == 0 && n_m8 > 4) {
        __syncthreads();
      }
    }
  }
}

// ============================================================================
// Stage B2: Zero-Materialization Fused Grouped Tensor-Core W2 Kernel
//   Reads contiguous BF16 mid_rot[m_start..m_end, 0..I) and sums mid_sum[pos, 0..I/128-1].
//   y2_tilde = W2_raw[e] @ mid_rot - centre_w2[e] * sum_mid
//   y2       = sorted_weight * w2_svh[e] * H_128(w2_srow_u[e] * y2_tilde)
//   out_f32[tok_id, n] += y2  (FP32 atomicAdd into L2-resident out_f32)
// Grid: (H / 128, max_tiles), Block: 256 (8 warps = 128 output rows)
// ============================================================================
// NOTE: "cutlass_" prefix enables CUDA 13.0+ ptxas SM120 LDS/HMMA interleaving
// pass. __launch_bounds__(256, 3) + compact LaneTileAddr hits 80 regs / 32 KiB SMEM
// (3 CTAs/SM = 24 warps/SM, 0/0/0 spills).
__global__ __launch_bounds__(256, 3) void cutlass_fitq2_prefill_w2_tc_kernel(
    const __nv_bfloat16* __restrict__ mid_rot,       // [R, K] (compacted sorted order)
    const float* __restrict__ mid_sum,               // [R, K / 128]
    const int32_t* __restrict__ sorted_tok_ids,      // [R]
    const float* __restrict__ sorted_weights,        // [R]
    const PrefillTile* __restrict__ tiles,           // [max_tiles]
    const int32_t* __restrict__ num_tiles,           // [1]
    const uint32_t* __restrict__ w2_pool,
    const int64_t* __restrict__ w2_offsets,
    const int32_t* __restrict__ w2_codes,
    const float* __restrict__ w2_srow_u,             // [E, N]
    const __half* __restrict__ w2_svh,               // [E, N]
    float* __restrict__ out_f32,                     // [M, N] zero-initialized
    int K, int N) {
  const int tile_idx = blockIdx.y;
  if (tile_idx >= __ldg(num_tiles)) return;

  const PrefillTile tile = tiles[tile_idx];
  const int e = tile.expert;
  const int m_start = tile.m_start;
  const int m_len = tile.m_len;
  const int n_m8 = (m_len + 7) >> 3;

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int gid = lane >> 2;
  const int tid4 = lane & 3;

  const int n_blk = blockIdx.x;
  const int n_block = n_blk << 7;
  const int n_tile = (n_blk << 3) + warp;
  const int k_tiles = K >> 4;
  const int num_k_blk = K >> 7;

  extern __shared__ __align__(16) uint8_t dyn_smem[];
  __nv_bfloat16* sX = reinterpret_cast<__nv_bfloat16*>(dyn_smem);  // [2 * 64 * 80] = 20 KiB

  __shared__ int32_t s_tok_ids[kTileM];
  __shared__ float s_weights[kTileM];
  __shared__ float s_sum_x[kTileM];
  __shared__ float s_srow_u[128];
  __shared__ float s_w2_svh[128];

  if (tid < m_len) {
    const int pos = m_start + tid;
    s_tok_ids[tid] = __ldg(sorted_tok_ids + pos);
    s_weights[tid] = __ldg(sorted_weights + pos);
    const float* ms = mid_sum + static_cast<int64_t>(pos) * num_k_blk;
    float s = 0.0f;
    for (int kb = 0; kb < num_k_blk; ++kb) {
      s += __ldg(ms + kb);
    }
    s_sum_x[tid] = s;
  }
  if (tid < 128) {
    const int64_t row_off = static_cast<int64_t>(e) * N + n_block + tid;
    s_srow_u[tid] = __ldg(w2_srow_u + row_off);
    s_w2_svh[tid] = __half2float(__ldg(w2_svh + row_off));
  }
  __syncthreads();

  const int code = __ldg(w2_codes + e);
  const uint32_t* exp_base = w2_pool + __ldg(w2_offsets + e);

  float acc[8][4];
  const float centre = fitq2_tc_gemm_dispatch<false>(
      code, exp_base, n_tile, k_tiles,
      mid_rot, nullptr, sX, m_start, m_len, n_m8, K, tid, lane, acc);

  // Fused Epilogue: 4x-batched s_epi[32 * 132] FP32 -> srow_u -> H_128 -> w2_svh * rw -> atomicAdd
  float* s_epi = reinterpret_cast<float*>(sX);
  const float sr_lo = s_srow_u[(warp << 4) + gid];
  const float sr_hi = s_srow_u[(warp << 4) + gid + 8];
  const int r_lo = (warp << 4) + gid;
  const int r_hi = r_lo + 8;

  float r_svh[4];
  #pragma unroll
  for (int j = 0; j < 4; ++j) {
    r_svh[j] = s_w2_svh[lane + (j << 5)];
  }

  #pragma unroll
  for (int grp = 0; grp < 2; ++grp) {
    const int mi_base = grp << 2;
    if (mi_base < n_m8) {
      #pragma unroll
      for (int dm = 0; dm < 4; ++dm) {
        const int mi = mi_base + dm;
        if (mi < n_m8) {
          const int c0 = (mi << 3) + (tid4 << 1);
          const int c1 = c0 + 1;
          const float sx0 = (c0 < m_len) ? s_sum_x[c0] : 0.0f;
          const float sx1 = (c1 < m_len) ? s_sum_x[c1] : 0.0f;

          const float y0 = (acc[mi][0] - centre * sx0) * sr_lo;
          const float y1 = (acc[mi][1] - centre * sx1) * sr_lo;
          const float y2 = (acc[mi][2] - centre * sx0) * sr_hi;
          const float y3 = (acc[mi][3] - centre * sx1) * sr_hi;

          const int row_base = (dm << 3) + (tid4 << 1);
          s_epi[(row_base + 0) * kEpiStride + r_lo] = y0;
          s_epi[(row_base + 1) * kEpiStride + r_lo] = y1;
          s_epi[(row_base + 0) * kEpiStride + r_hi] = y2;
          s_epi[(row_base + 1) * kEpiStride + r_hi] = y3;
        }
      }
      __syncthreads();

      #pragma unroll
      for (int dm = 0; dm < 4; ++dm) {
        const int c = ((mi_base + dm) << 3) + warp;
        if (c < m_len) {
          const float* sy_c = s_epi + ((dm << 3) + warp) * kEpiStride;
          float v0 = sy_c[lane];
          float v1 = sy_c[lane + 32];
          float v2 = sy_c[lane + 64];
          float v3 = sy_c[lane + 96];
          warp_hadamard128_regs(v0, v1, v2, v3, lane);

          const float rw = s_weights[c];
          const int tok = s_tok_ids[c];
          float* dst = out_f32 + static_cast<int64_t>(tok) * N + n_block;

          const float vals[4] = {v0 * rw, v1 * rw, v2 * rw, v3 * rw};
          #pragma unroll
          for (int j = 0; j < 4; ++j) {
            atomicAdd(&dst[lane + (j << 5)], vals[j] * r_svh[j]);
          }
        }
      }
      if (grp == 0 && n_m8 > 4) {
        __syncthreads();
      }
    }
  }
}

// ============================================================================
// Stage C: Fast float4 -> __nv_bfloat162 cast kernel (grid=M, block=192)
// ============================================================================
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

void fitq2_ml5_prefill_tc_forward_impl(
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
    int /*max_ctas*/,
    cudaEvent_t ev0,
    cudaEvent_t ev1,
    cudaEvent_t ev2,
    cudaEvent_t ev3,
    cudaEvent_t ev4) {
  const int M = static_cast<int>(x.size(0));
  const int H = static_cast<int>(x.size(1));
  const int topk = static_cast<int>(topk_ids.size(1));
  const int I = static_cast<int>(w1_srow_u.size(1));
  const int E = static_cast<int>(w1_codes.size(0));
  if (M == 0) return;
  if (topk == 0) {
    out.zero_();
    return;
  }

  TORCH_CHECK(x.is_cuda() && out.is_cuda(),
              "fitq2_ml5_prefill_tc_forward: inputs must be CUDA tensors");
  TORCH_CHECK(x.scalar_type() == torch::kBFloat16,
              "fitq2_ml5_prefill_tc_forward: x must be bfloat16");
  TORCH_CHECK(out.scalar_type() == torch::kBFloat16 && out.is_contiguous(),
              "fitq2_ml5_prefill_tc_forward: out must be contiguous bfloat16");
  TORCH_CHECK(w1_offsets.scalar_type() == torch::kInt64 &&
              w2_offsets.scalar_type() == torch::kInt64,
              "fitq2_ml5_prefill_tc_forward: w1_offsets/w2_offsets must be int64");
  TORCH_CHECK(w1_codes.scalar_type() == torch::kInt32 &&
              w2_codes.scalar_type() == torch::kInt32,
              "fitq2_ml5_prefill_tc_forward: w1_codes/w2_codes must be int32");
  TORCH_CHECK(w1_srow_u.scalar_type() == torch::kFloat32 &&
              w2_srow_u.scalar_type() == torch::kFloat32,
              "fitq2_ml5_prefill_tc_forward: w1_srow_u/w2_srow_u must be float32");
  TORCH_CHECK(E > 0, "fitq2_ml5_prefill_tc_forward: E must be > 0");
  TORCH_CHECK(H % 128 == 0 && I % 128 == 0,
              "fitq2_ml5_prefill_tc_forward: H (", H, ") and I (", I, ") must be multiples of 128");
  TORCH_CHECK(w1_suh.dim() == 1 || w1_suh.dim() == 2,
              "fitq2_ml5_prefill_tc_forward: w1_suh must be 1D or 2D");
  TORCH_CHECK(w2_suh.dim() == 1 || w2_suh.dim() == 2,
              "fitq2_ml5_prefill_tc_forward: w2_suh must be 1D or 2D");

  auto as_fp16 = [](const torch::Tensor& t) -> torch::Tensor {
    return (t.scalar_type() == torch::kFloat16)
        ? t.contiguous()
        : t.to(torch::kFloat16).contiguous();
  };

  const torch::Tensor x_c = x.contiguous();
  const torch::Tensor ids_i32 = (topk_ids.scalar_type() == torch::kInt32)
      ? topk_ids.contiguous()
      : topk_ids.to(torch::kInt32).contiguous();
  const torch::Tensor wts_f32 = (topk_weights.scalar_type() == torch::kFloat32)
      ? topk_weights.contiguous()
      : topk_weights.to(torch::kFloat32).contiguous();

  const torch::Tensor w1_suh_h = as_fp16(w1_suh);
  const torch::Tensor w1_svh_h = as_fp16(w1_svh);
  const torch::Tensor w2_suh_h = as_fp16(w2_suh);
  const torch::Tensor w2_svh_h = as_fp16(w2_svh);

  const int R = M * topk;
  const bool shared_w1_suh = (w1_suh_h.dim() == 1);
  const bool shared_w2_suh = (w2_suh_h.dim() == 1);
  const int max_tiles = std::min(R, (R + (kTileM - 1) * E) / kTileM);
  TORCH_CHECK(max_tiles <= 65535,
              "fitq2_ml5_prefill_tc_forward: max_tiles (", max_tiles, ") exceeds CUDA gridDim.y limit");

  // Single packed 256B-aligned workspace (zero host syncs, CUDA-graph safe)
  size_t off = 0;
  const size_t off_out_f32 = off;
  off += align256(static_cast<size_t>(M) * H * sizeof(float));

  const size_t x_rot_rows = shared_w1_suh ? static_cast<size_t>(M) : static_cast<size_t>(R);
  const size_t off_x_rot = off;
  off += align256(x_rot_rows * H * sizeof(__nv_bfloat16));
  const size_t off_sum_x = off;
  off += align256(x_rot_rows * sizeof(float));

  const size_t off_mid_rot = off;
  off += align256(static_cast<size_t>(R) * I * sizeof(__nv_bfloat16));
  const size_t off_mid_sum = off;
  off += align256(static_cast<size_t>(R) * (I >> 7) * sizeof(float));

  const size_t off_sorted_tok = off;
  off += align256(static_cast<size_t>(R) * sizeof(int32_t));
  const size_t off_sorted_wt = off;
  off += align256(static_cast<size_t>(R) * sizeof(float));

  size_t off_sorted_exp = 0;
  if (!shared_w1_suh) {
    off_sorted_exp = off;
    off += align256(static_cast<size_t>(R) * sizeof(int32_t));
  }

  const size_t off_tiles = off;
  off += align256(static_cast<size_t>(max_tiles) * sizeof(PrefillTile));
  const size_t off_num_tiles = off;
  off += align256(sizeof(int32_t));
  const size_t off_total_valid = off;
  off += align256(sizeof(int32_t));
  const int route_p = (M >= 64) ? kRouteParts : 1;
  const size_t off_part_hist = off;
  off += align256(static_cast<size_t>(route_p) * E * sizeof(int32_t));

  auto workspace = torch::empty(
      {static_cast<int64_t>(off)}, x_c.options().dtype(torch::kUInt8));
  uint8_t* ws_base = workspace.data_ptr<uint8_t>();

  float* out_f32_ptr         = reinterpret_cast<float*>(ws_base + off_out_f32);
  __nv_bfloat16* x_rot_ptr   = reinterpret_cast<__nv_bfloat16*>(ws_base + off_x_rot);
  float* sum_x_ptr           = reinterpret_cast<float*>(ws_base + off_sum_x);
  __nv_bfloat16* mid_rot_ptr = reinterpret_cast<__nv_bfloat16*>(ws_base + off_mid_rot);
  float* mid_sum_ptr         = reinterpret_cast<float*>(ws_base + off_mid_sum);
  int32_t* sorted_tok_ptr    = reinterpret_cast<int32_t*>(ws_base + off_sorted_tok);
  float* sorted_wt_ptr       = reinterpret_cast<float*>(ws_base + off_sorted_wt);
  int32_t* sorted_exp_ptr    = shared_w1_suh
      ? nullptr
      : reinterpret_cast<int32_t*>(ws_base + off_sorted_exp);
  PrefillTile* tiles_ptr     = reinterpret_cast<PrefillTile*>(ws_base + off_tiles);
  int32_t* num_tiles_ptr     = reinterpret_cast<int32_t*>(ws_base + off_num_tiles);
  int32_t* total_valid_ptr   = reinterpret_cast<int32_t*>(ws_base + off_total_valid);
  int32_t* part_hist_ptr     = reinterpret_cast<int32_t*>(ws_base + off_part_hist);

  const cudaStream_t stream = c10::cuda::getCurrentCUDAStream().stream();
  if (ev0 != nullptr) cudaEventRecord(ev0, stream);

  // Stage A: GPU-only parallel P-way routing + tile worklist + zero out_f32 + 1D x pre-rotation
  {
    const size_t smem_rot = shared_w1_suh ? (static_cast<size_t>(H) * sizeof(float)) : 0u;
    const size_t smem_h1  = static_cast<size_t>(E) * sizeof(int32_t);
    const size_t smem_a1  = (smem_rot > smem_h1) ? smem_rot : smem_h1;
    ensure_smem(reinterpret_cast<const void*>(fitq2_prefill_route_and_prerot_kernel), smem_a1);
    fitq2_prefill_route_and_prerot_kernel<<<M + route_p, 256, smem_a1, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(x_c.data_ptr()),
        shared_w1_suh ? reinterpret_cast<const __half*>(w1_suh_h.data_ptr()) : nullptr,
        shared_w1_suh ? x_rot_ptr : nullptr,
        shared_w1_suh ? sum_x_ptr : nullptr,
        out_f32_ptr,
        ids_i32.data_ptr<int32_t>(),
        part_hist_ptr,
        M, H, topk, E, route_p);

    const size_t smem_a2 = static_cast<size_t>(3) * E * sizeof(int32_t);
    ensure_smem(reinterpret_cast<const void*>(fitq2_prefill_route_scan_kernel), smem_a2);
    fitq2_prefill_route_scan_kernel<<<1, 256, smem_a2, stream>>>(
        part_hist_ptr, tiles_ptr, num_tiles_ptr, total_valid_ptr, E, route_p);

    const size_t smem_a3 = static_cast<size_t>(E) * sizeof(int32_t);
    ensure_smem(reinterpret_cast<const void*>(fitq2_prefill_route_scatter_kernel), smem_a3);
    fitq2_prefill_route_scatter_kernel<<<route_p, 256, smem_a3, stream>>>(
        ids_i32.data_ptr<int32_t>(),
        wts_f32.data_ptr<float>(),
        part_hist_ptr,
        sorted_tok_ptr,
        sorted_wt_ptr,
        sorted_exp_ptr,
        M, topk, E, route_p);
  }

  // Stage A2 (only when w1_suh is 2D per-expert): per-assignment pre-rotation
  if (!shared_w1_suh) {
    const size_t smem_a2 = static_cast<size_t>(H) * sizeof(float);
    ensure_smem(reinterpret_cast<const void*>(fitq2_prefill_prerot_2d_kernel), smem_a2);
    fitq2_prefill_prerot_2d_kernel<<<R, 256, smem_a2, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(x_c.data_ptr()),
        reinterpret_cast<const __half*>(w1_suh_h.data_ptr()),
        sorted_tok_ptr,
        sorted_exp_ptr,
        total_valid_ptr,
        x_rot_ptr,
        sum_x_ptr,
        H);
  }
  if (ev1 != nullptr) cudaEventRecord(ev1, stream);

  // Stage B1: Zero-materialization fused grouped Tensor-Core W1 (3-stage cp.async, 3 CTAs/SM)
  {
    const dim3 grid_w1(I / 128, max_tiles);
    const size_t smem_tc = static_cast<size_t>(3) * kStageElems * sizeof(__nv_bfloat16);
    const float cs = static_cast<float>(clamp_scale);
    const float inv_cs = (cs > 0.0f) ? (1.0f / cs) : 0.0f;
    if (shared_w1_suh) {
      cutlass_fitq2_prefill_w1_tc_kernel<true><<<grid_w1, 256, smem_tc, stream>>>(
          x_rot_ptr,
          sum_x_ptr,
          sorted_tok_ptr,
          tiles_ptr,
          num_tiles_ptr,
          reinterpret_cast<const uint32_t*>(w1_pool.data_ptr()),
          w1_offsets.data_ptr<int64_t>(),
          w1_codes.data_ptr<int32_t>(),
          w1_srow_u.data_ptr<float>(),
          reinterpret_cast<const __half*>(w1_svh_h.data_ptr()),
          reinterpret_cast<const __half*>(w2_suh_h.data_ptr()),
          shared_w2_suh,
          mid_rot_ptr,
          mid_sum_ptr,
          H, I, cs, inv_cs);
    } else {
      cutlass_fitq2_prefill_w1_tc_kernel<false><<<grid_w1, 256, smem_tc, stream>>>(
          x_rot_ptr,
          sum_x_ptr,
          sorted_tok_ptr,
          tiles_ptr,
          num_tiles_ptr,
          reinterpret_cast<const uint32_t*>(w1_pool.data_ptr()),
          w1_offsets.data_ptr<int64_t>(),
          w1_codes.data_ptr<int32_t>(),
          w1_srow_u.data_ptr<float>(),
          reinterpret_cast<const __half*>(w1_svh_h.data_ptr()),
          reinterpret_cast<const __half*>(w2_suh_h.data_ptr()),
          shared_w2_suh,
          mid_rot_ptr,
          mid_sum_ptr,
          H, I, cs, inv_cs);
    }
  }
  if (ev2 != nullptr) cudaEventRecord(ev2, stream);

  // Stage B2: Zero-materialization fused grouped Tensor-Core W2 + FP32 atomicAdd (3-stage, 3 CTAs/SM)
  {
    const dim3 grid_w2(H / 128, max_tiles);
    const size_t smem_tc = static_cast<size_t>(3) * kStageElems * sizeof(__nv_bfloat16);
    cutlass_fitq2_prefill_w2_tc_kernel<<<grid_w2, 256, smem_tc, stream>>>(
        mid_rot_ptr,
        mid_sum_ptr,
        sorted_tok_ptr,
        sorted_wt_ptr,
        tiles_ptr,
        num_tiles_ptr,
        reinterpret_cast<const uint32_t*>(w2_pool.data_ptr()),
        w2_offsets.data_ptr<int64_t>(),
        w2_codes.data_ptr<int32_t>(),
        w2_srow_u.data_ptr<float>(),
        reinterpret_cast<const __half*>(w2_svh_h.data_ptr()),
        out_f32_ptr,
        I, H);
  }
  if (ev3 != nullptr) cudaEventRecord(ev3, stream);

  // Stage C: Fast float4 -> __nv_bfloat162 cast
  fp32_to_bf16_vec4_kernel<<<M, 192, 0, stream>>>(
      out_f32_ptr,
      reinterpret_cast<__nv_bfloat16*>(out.data_ptr()),
      H);
  if (ev4 != nullptr) cudaEventRecord(ev4, stream);
}

void fitq2_ml5_prefill_tc_forward(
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
    int max_ctas = 0) {
  fitq2_ml5_prefill_tc_forward_impl(
      x, topk_ids, topk_weights,
      w1_pool, w1_offsets, w1_codes, w1_srow_u, w1_suh, w1_svh,
      w2_pool, w2_offsets, w2_codes, w2_srow_u, w2_suh, w2_svh,
      clamp_scale, out, max_ctas, nullptr, nullptr, nullptr, nullptr, nullptr);
}

std::tuple<double, double, double, double, double> fitq2_ml5_prefill_tc_profile(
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
    int warmup = 8,
    int iters = 20,
    int max_ctas = 0) {
  for (int i = 0; i < warmup; ++i) {
    fitq2_ml5_prefill_tc_forward(
        x, topk_ids, topk_weights,
        w1_pool, w1_offsets, w1_codes, w1_srow_u, w1_suh, w1_svh,
        w2_pool, w2_offsets, w2_codes, w2_srow_u, w2_suh, w2_svh,
        clamp_scale, out, max_ctas);
  }
  const cudaStream_t stream = c10::cuda::getCurrentCUDAStream().stream();
  cudaStreamSynchronize(stream);

  cudaEvent_t ev0, ev1, ev2, ev3, ev4;
  cudaEventCreate(&ev0);
  cudaEventCreate(&ev1);
  cudaEventCreate(&ev2);
  cudaEventCreate(&ev3);
  cudaEventCreate(&ev4);
  double t_route = 0.0, t_w1 = 0.0, t_w2 = 0.0, t_cast = 0.0, t_tot = 0.0;
  for (int i = 0; i < iters; ++i) {
    fitq2_ml5_prefill_tc_forward_impl(
        x, topk_ids, topk_weights,
        w1_pool, w1_offsets, w1_codes, w1_srow_u, w1_suh, w1_svh,
        w2_pool, w2_offsets, w2_codes, w2_srow_u, w2_suh, w2_svh,
        clamp_scale, out, max_ctas, ev0, ev1, ev2, ev3, ev4);
    cudaEventSynchronize(ev4);
    float d01 = 0.0f, d12 = 0.0f, d23 = 0.0f, d34 = 0.0f, d04 = 0.0f;
    cudaEventElapsedTime(&d01, ev0, ev1);
    cudaEventElapsedTime(&d12, ev1, ev2);
    cudaEventElapsedTime(&d23, ev2, ev3);
    cudaEventElapsedTime(&d34, ev3, ev4);
    cudaEventElapsedTime(&d04, ev0, ev4);
    t_route += d01 * 1000.0;
    t_w1    += d12 * 1000.0;
    t_w2    += d23 * 1000.0;
    t_cast  += d34 * 1000.0;
    t_tot   += d04 * 1000.0;
  }
  cudaEventDestroy(ev0);
  cudaEventDestroy(ev1);
  cudaEventDestroy(ev2);
  cudaEventDestroy(ev3);
  cudaEventDestroy(ev4);
  const double inv = 1.0 / std::max(1, iters);
  return std::make_tuple(t_route * inv, t_w1 * inv, t_w2 * inv, t_cast * inv, t_tot * inv);
}

}  // namespace flan_fitq2_prefill

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("fitq2_ml5_prefill_tc_forward",
        &flan_fitq2_prefill::fitq2_ml5_prefill_tc_forward,
        "SM120 zero-materialization fused grouped Tensor-Core FITQ 2.0 MoE prefill",
        py::arg("x"), py::arg("topk_ids"), py::arg("topk_weights"),
        py::arg("w1_pool"), py::arg("w1_offsets"), py::arg("w1_codes"),
        py::arg("w1_srow_u"), py::arg("w1_suh"), py::arg("w1_svh"),
        py::arg("w2_pool"), py::arg("w2_offsets"), py::arg("w2_codes"),
        py::arg("w2_srow_u"), py::arg("w2_suh"), py::arg("w2_svh"),
        py::arg("clamp_scale"), py::arg("out"),
        py::arg("max_ctas") = 0);
  m.def("fitq2_ml5_prefill_tc_profile",
        &flan_fitq2_prefill::fitq2_ml5_prefill_tc_profile,
        "Per-stage CUDA-event profiler for SM120 FITQ 2.0 MoE prefill (us)",
        py::arg("x"), py::arg("topk_ids"), py::arg("topk_weights"),
        py::arg("w1_pool"), py::arg("w1_offsets"), py::arg("w1_codes"),
        py::arg("w1_srow_u"), py::arg("w1_suh"), py::arg("w1_svh"),
        py::arg("w2_pool"), py::arg("w2_offsets"), py::arg("w2_codes"),
        py::arg("w2_srow_u"), py::arg("w2_suh"), py::arg("w2_svh"),
        py::arg("clamp_scale"), py::arg("out"),
        py::arg("warmup") = 8, py::arg("iters") = 20, py::arg("max_ctas") = 0);
}
