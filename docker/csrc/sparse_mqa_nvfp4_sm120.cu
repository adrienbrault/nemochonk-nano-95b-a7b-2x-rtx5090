// SPDX-License-Identifier: MIT
// SM120 (RTX 5090, 170 SMs, 1,792 GB/s HBM, 96 MiB L2, sm_120a) native NVFP4
// Sparse MQA Forward Kernel for NemoChonk-Nano (HEAD_DIM=256, ROW_BYTES=288).
//
// Exact KV row layout (288 bytes = 18 x uint4, 16-byte aligned):
//   [0..63]    K0 packed E2M1: lo nibble = K[0..63],   hi nibble = K[64..127]
//   [64..127]  K1 packed E2M1: lo nibble = K[128..191], hi nibble = K[192..255]
//   [128..191] V0 packed E2M1: lo nibble = V[0..63],   hi nibble = V[64..127]
//   [192..255] V1 packed E2M1: lo nibble = V[128..191], hi nibble = V[192..255]
//   [256..271] K scales (16 x float8_e4m3fn, 1 per 16 elems:
//                [0..3]=K[0..63], [4..7]=K[64..127],
//                [8..11]=K[128..191], [12..15]=K[192..255])
//   [272..287] V scales (16 x float8_e4m3fn, same mapping for V)
//
// Architecture (BLOCK_N=32, 4 D-warps x {1, 2} head-warps):
//   - Matches the 4 x 64-element NVFP4 half/nibble layout directly:
//       d_warp 0 -> dims [0..63]   (K0/V0 lo)
//       d_warp 1 -> dims [64..127] (K0/V0 hi)
//       d_warp 2 -> dims [128..191](K1/V1 lo)
//       d_warp 3 -> dims [192..255](K1/V1 hi)
//   - For BLOCK_H=32 (8 warps = 256 threads): each thread issues EXACTLY 1
//     coalesced uint4 (128-bit) load for K and 1 for V (8 threads/row x 32 rows
//     = 256 threads, 100% 128B cache-line utilization, 0 raw-SMEM staging!).
//   - Exact hardware E2M1->FP16x2 (cvt.rn.f16x2.e2m1x2) + E4M3->FP16x2 +
//     __hmul2 (mathematically lossless: E2M1*E4M3 has <=6 significand bits,
//     all finite values normal in FP16 and BF16!) -> BF16x2 straight into
//     XOR-swizzled 16 KiB s_K and 16 KiB s_V (0 bank conflicts on STS.128,
//     ldmatrix.m8n8.x4, and ldmatrix.m8n8.x4.trans!).
//   - Dequantizes K and V ONCE across both head-warps (2x fewer dequant ops
//     than per-warp register dequant!).
//   - 3-phase ring buffer (s_K 16 KiB, s_V 16 KiB, s_qk 16 KiB = 48.0 KiB
//     static SMEM -> 2 CTAs/SM = 512 threads/SM on SM120's 100 KiB SMEM) with
//     ONLY 2 __syncthreads() per BLOCK_N=32 iteration, overlapping K_{i+1} HBM
//     loads with PV_i MMAs and V_i dequant with QK_i MMAs!
//   - P stays strictly in registers (QK D-fragment == PV A-fragment layout!),
//     Q stays in 16 regs, O stays in 32 regs -> low register pressure, strict
//     0/0/0 ptxas stack/spills on sm_120a.
//   - Split-K + vectorized warp-per-head merge kernel for decode; ephemeral
//     torch::empty scratch (100% CUDA-graph & Level-2 sleep/wake safe, zero
//     persistent VRAM).
//   - Natural-log (base-e) LSE matching triton_sparse_mqa_fp8_fwd (+inf on
//     empty final rows, -inf on empty split rows).
//
// PyBind11 module (_flan_sparse_mqa_nvfp4_C):
//   sparse_mqa_nvfp4_fwd(q, kv_cache_u8, indices, sm_scale,
//                        valid_counts=None, out=..., lse=None, num_splits=0)

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <torch/extension.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <string>

namespace flan_sparse_mqa_nvfp4 {

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
#define FLAN_SMQA_HAS_MMA_BF16 1
#else
#define FLAN_SMQA_HAS_MMA_BF16 0
#endif

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000)
#define FLAN_SMQA_HAS_E2M1_PTX 1
#else
#define FLAN_SMQA_HAS_E2M1_PTX 0
#endif

// Direct SM120a PTX 9.2 (CUDA 13.2+) cvt.rn.bf16x2.{e2m1x2,e4m3x2} support:
// eliminates FP16 intermediate completely; on CUDA 12.8..13.1 we use an exact
// zero-FP32 bit-repack FP16x2->BF16x2 + BF16x2 mul (0 F2F/F2FP round-trips!).
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200) && \
    (__CUDACC_VER_MAJOR__ > 13 ||                        \
     (__CUDACC_VER_MAJOR__ == 13 && __CUDACC_VER_MINOR__ >= 2))
#define FLAN_SMQA_HAS_BF16_FP4_PTX 1
#else
#define FLAN_SMQA_HAS_BF16_FP4_PTX 0
#endif

static constexpr int kHeadDim = 256;
static constexpr int kRowBytes = 288;
static constexpr int kBlockN = 32;
static constexpr int kDWarpDim = 64;     // 4 D-warps x 64 = 256
static constexpr int kNumDWarps = 4;     // kHeadDim / kDWarpDim
static constexpr int kMaxHeads = 128;
static constexpr int kMaxSplits = 32;
static constexpr float kLog2e = 1.44269504088896340736f;

// ============================================================================
// Bit / packing / fast-math helpers
// ============================================================================
__device__ __forceinline__ uint32_t bf16x2_to_u32(__nv_bfloat162 b) {
  uint32_t u;
  memcpy(&u, &b, sizeof(u));
  return u;
}

__device__ __forceinline__ __nv_bfloat162 u32_to_bf16x2(uint32_t u) {
  __nv_bfloat162 b;
  memcpy(&b, &u, sizeof(b));
  return b;
}

__device__ __forceinline__ uint32_t f16x2_to_u32(__half2 h) {
  uint32_t u;
  memcpy(&u, &h, sizeof(u));
  return u;
}

__device__ __forceinline__ __half2 u32_to_f16x2(uint32_t u) {
  __half2 h;
  memcpy(&h, &u, sizeof(h));
  return h;
}

__device__ __forceinline__ uint32_t pack_f2_to_bf16x2_u32(float a, float b) {
  return bf16x2_to_u32(__float22bfloat162_rn(make_float2(a, b)));
}

__device__ __forceinline__ float fast_exp2(float x) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
  float y;
  asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
  return y;
#else
  return exp2f(x);
#endif
}

// ============================================================================
// NVFP4 (E2M1) + E4M3 -> BF16x2 direct dequantization (0-ULP bit-exact for all
// 4,064 finite (E4M3, E2M1) pairs including +-0.0 and all 14 E4M3 subnormals;
// ZERO FP16x2 -> FP32 -> BF16x2 round-trips!).
//   - CUDA 13.2+ (PTX 9.2 on sm_120a): native cvt.rn.bf16x2.e2m1x2 +
//     cvt.rn.bf16x2.e4m3x2 + __hmul2(bf16x2) (12 ops/4 bytes, 0 F2F/F2FP).
//   - CUDA 12.8..13.1 (PTX 8.6..9.1 on sm_120a): cvt.rn.f16x2.e2m1x2 +
//     exact bit-repack ((h>>3)&0x0FFF0FFF)|(h&0x80008000) (= val * 2^-112) +
//     __hmul2(bf16x2) with (scale * 2^+112) (0 F2F/F2FP, bit-exact!).
// ============================================================================
__device__ __forceinline__ uint32_t e2m1_byte_to_f16x2_sw(uint32_t byte_val) {
  auto nibble_to_f32 = [](uint32_t n) -> float {
    const uint32_t m = n & 7u;
    const uint32_t mag = (m <= 1u) ? (m * 0x3F000000u) : ((m + 252u) << 22);
    const uint32_t bits = mag | ((n & 8u) << 28);
    float f;
    memcpy(&f, &bits, sizeof(f));
    return f;
  };
  const __half2 h = __floats2half2_rn(
      nibble_to_f32(byte_val & 0xFu),
      nibble_to_f32((byte_val >> 4) & 0xFu));
  return f16x2_to_u32(h);
}

__device__ __forceinline__ void cvt_e2m1x4_to_f16x2x4(
    uint32_t& a0, uint32_t& a1, uint32_t& b0, uint32_t& b1, uint32_t word) {
#if FLAN_SMQA_HAS_E2M1_PTX
  asm("{ .reg .b8 x0, x1, x2, x3; mov.b32 {x0, x1, x2, x3}, %4; "
      "cvt.rn.f16x2.e2m1x2 %0, x0; "
      "cvt.rn.f16x2.e2m1x2 %1, x1; "
      "cvt.rn.f16x2.e2m1x2 %2, x2; "
      "cvt.rn.f16x2.e2m1x2 %3, x3; }"
      : "=r"(a0), "=r"(a1), "=r"(b0), "=r"(b1)
      : "r"(word));
#else
  a0 = e2m1_byte_to_f16x2_sw(word & 0xFFu);
  a1 = e2m1_byte_to_f16x2_sw((word >> 8) & 0xFFu);
  b0 = e2m1_byte_to_f16x2_sw((word >> 16) & 0xFFu);
  b1 = e2m1_byte_to_f16x2_sw((word >> 24) & 0xFFu);
#endif
}

// Legacy Wave B11 FP16x2 -> FP32 -> BF16x2 dequant path (kept for clean A/B
// verification via FLAN_ML5_SMQA_FAST_DEQUANT=0).
__device__ __forceinline__ void scale_e4m3_pair_to_h2_legacy(
    uint32_t s_pair, __half2& s_lo_h2, __half2& s_hi_h2) {
  const __half2 h_pair = __half2(__nv_cvt_fp8x2_to_halfraw2(
      static_cast<__nv_fp8x2_storage_t>(s_pair & 0xFFFFu), __NV_E4M3));
  const uint32_t u = f16x2_to_u32(h_pair);
  s_lo_h2 = u32_to_f16x2(__byte_perm(u, u, 0x1010u));
  s_hi_h2 = u32_to_f16x2(__byte_perm(u, u, 0x3232u));
}

__device__ __forceinline__ void dequant_4bytes_legacy(
    uint32_t word,
    __half2 s_lo_h2,
    __half2 s_hi_h2,
    uint32_t& lo0,
    uint32_t& lo1,
    uint32_t& hi0,
    uint32_t& hi1) {
  uint32_t a0, a1, b0, b1;
  cvt_e2m1x4_to_f16x2x4(a0, a1, b0, b1, word);

  const __half2 h_lo0 = __hmul2(u32_to_f16x2(__byte_perm(a0, a1, 0x5410u)), s_lo_h2);
  const __half2 h_hi0 = __hmul2(u32_to_f16x2(__byte_perm(a0, a1, 0x7632u)), s_hi_h2);
  const __half2 h_lo1 = __hmul2(u32_to_f16x2(__byte_perm(b0, b1, 0x5410u)), s_lo_h2);
  const __half2 h_hi1 = __hmul2(u32_to_f16x2(__byte_perm(b0, b1, 0x7632u)), s_hi_h2);

  lo0 = bf16x2_to_u32(__float22bfloat162_rn(__half22float2(h_lo0)));
  lo1 = bf16x2_to_u32(__float22bfloat162_rn(__half22float2(h_lo1)));
  hi0 = bf16x2_to_u32(__float22bfloat162_rn(__half22float2(h_hi0)));
  hi1 = bf16x2_to_u32(__float22bfloat162_rn(__half22float2(h_hi1)));
}

#if FLAN_SMQA_HAS_BF16_FP4_PTX
__device__ __forceinline__ void cvt_e2m1x4_to_bf16x2x4(
    uint32_t& a0, uint32_t& a1, uint32_t& b0, uint32_t& b1, uint32_t word) {
  asm("{ .reg .b8 x0, x1, x2, x3; mov.b32 {x0, x1, x2, x3}, %4; "
      "cvt.rn.bf16x2.e2m1x2 %0, x0; "
      "cvt.rn.bf16x2.e2m1x2 %1, x1; "
      "cvt.rn.bf16x2.e2m1x2 %2, x2; "
      "cvt.rn.bf16x2.e2m1x2 %3, x3; }"
      : "=r"(a0), "=r"(a1), "=r"(b0), "=r"(b1)
      : "r"(word));
}

__device__ __forceinline__ void scale_e4m3_pair_to_b2(
    uint32_t s_pair, __nv_bfloat162& s_lo_b2, __nv_bfloat162& s_hi_b2) {
  uint32_t u;
  const uint16_t sp16 = static_cast<uint16_t>(s_pair & 0xFFFFu);
  asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(u) : "h"(sp16));
  s_lo_b2 = u32_to_bf16x2(__byte_perm(u, u, 0x1010u));
  s_hi_b2 = u32_to_bf16x2(__byte_perm(u, u, 0x3232u));
}

// Converts 4 packed NVFP4 bytes (4 lo + 4 hi elements) directly to 4 bf16x2 words.
__device__ __forceinline__ void dequant_4bytes(
    uint32_t word,
    __nv_bfloat162 s_lo_b2,
    __nv_bfloat162 s_hi_b2,
    uint32_t& lo0,
    uint32_t& lo1,
    uint32_t& hi0,
    uint32_t& hi1) {
  uint32_t a0, a1, b0, b1;
  cvt_e2m1x4_to_bf16x2x4(a0, a1, b0, b1, word);

  lo0 = bf16x2_to_u32(__hmul2(u32_to_bf16x2(__byte_perm(a0, a1, 0x5410u)), s_lo_b2));
  hi0 = bf16x2_to_u32(__hmul2(u32_to_bf16x2(__byte_perm(a0, a1, 0x7632u)), s_hi_b2));
  lo1 = bf16x2_to_u32(__hmul2(u32_to_bf16x2(__byte_perm(b0, b1, 0x5410u)), s_lo_b2));
  hi1 = bf16x2_to_u32(__hmul2(u32_to_bf16x2(__byte_perm(b0, b1, 0x7632u)), s_hi_b2));
}

// Converts two E4M3 scale bytes (s0 in low byte, s1 in high byte) to BF16x2
// (0-ULP identical per-byte to scale_e4m3_pair_to_b2).
__device__ __forceinline__ uint32_t scale_e4m3x2_to_bf16x2_u32(uint32_t s_pair) {
  uint32_t u;
  const uint16_t sp16 = static_cast<uint16_t>(s_pair & 0xFFFFu);
  asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(u) : "h"(sp16));
  return u;
}
#else
// Exact bit-repack of normal/zero FP16x2 (with >=3 trailing zero mantissa bits,
// true for every E2M1 and every E4M3) -> normal/zero BF16x2 = val * 2^-112.
__device__ __forceinline__ __nv_bfloat162 f16x2_exact_to_bf16x2_mul2m112(uint32_t h2) {
  return u32_to_bf16x2(((h2 >> 3) & 0x0FFF0FFFu) | (h2 & 0x80008000u));
}

// Converts two E4M3 scale bytes to BF16x2 adjusted by * 2^+112
// (0-ULP identical per-byte to scale_e4m3_pair_to_b2 on CUDA 12.8..13.1).
__device__ __forceinline__ uint32_t scale_e4m3x2_to_bf16x2_u32(uint32_t s_pair) {
  const __half2 h_pair = __half2(__nv_cvt_fp8x2_to_halfraw2(
      static_cast<__nv_fp8x2_storage_t>(s_pair & 0xFFFFu), __NV_E4M3));
  const __nv_bfloat162 s_sh = f16x2_exact_to_bf16x2_mul2m112(f16x2_to_u32(h_pair));
  const __nv_bfloat162 k2p112 = u32_to_bf16x2(0x77807780u);
  return bf16x2_to_u32(__hmul2(__hmul2(s_sh, k2p112), k2p112));
}

// Converts E4M3 scale pair to exact BF16x2 adjusted by * 2^+112 (strictly normal
// e8 in [230, 247] for all finite nonzero E4M3, exact +-0.0 for +-0.0).
__device__ __forceinline__ void scale_e4m3_pair_to_b2(
    uint32_t s_pair, __nv_bfloat162& s_lo_b2, __nv_bfloat162& s_hi_b2) {
  const __half2 h_pair = __half2(__nv_cvt_fp8x2_to_halfraw2(
      static_cast<__nv_fp8x2_storage_t>(s_pair & 0xFFFFu), __NV_E4M3));
  const __nv_bfloat162 s_sh = f16x2_exact_to_bf16x2_mul2m112(f16x2_to_u32(h_pair));
  // 0x7780 = BF16(2^+112): s_sh * 2^112 = scale, * 2^112 again = scale * 2^+112.
  const __nv_bfloat162 k2p112 = u32_to_bf16x2(0x77807780u);
  const __nv_bfloat162 s_adj = __hmul2(__hmul2(s_sh, k2p112), k2p112);
  const uint32_t u = bf16x2_to_u32(s_adj);
  s_lo_b2 = u32_to_bf16x2(__byte_perm(u, u, 0x1010u));
  s_hi_b2 = u32_to_bf16x2(__byte_perm(u, u, 0x3232u));
}

// Converts 4 packed NVFP4 bytes (4 lo + 4 hi elements) directly to 4 bf16x2 words
// with ZERO FP16x2 -> FP32 -> BF16x2 round-trips (0-ULP bit-exact!).
__device__ __forceinline__ void dequant_4bytes(
    uint32_t word,
    __nv_bfloat162 s_lo_b2,
    __nv_bfloat162 s_hi_b2,
    uint32_t& lo0,
    uint32_t& lo1,
    uint32_t& hi0,
    uint32_t& hi1) {
  uint32_t a0, a1, b0, b1;
  cvt_e2m1x4_to_f16x2x4(a0, a1, b0, b1, word);

  const __nv_bfloat162 b_lo0 = f16x2_exact_to_bf16x2_mul2m112(__byte_perm(a0, a1, 0x5410u));
  const __nv_bfloat162 b_hi0 = f16x2_exact_to_bf16x2_mul2m112(__byte_perm(a0, a1, 0x7632u));
  const __nv_bfloat162 b_lo1 = f16x2_exact_to_bf16x2_mul2m112(__byte_perm(b0, b1, 0x5410u));
  const __nv_bfloat162 b_hi1 = f16x2_exact_to_bf16x2_mul2m112(__byte_perm(b0, b1, 0x7632u));

  lo0 = bf16x2_to_u32(__hmul2(b_lo0, s_lo_b2));
  hi0 = bf16x2_to_u32(__hmul2(b_hi0, s_hi_b2));
  lo1 = bf16x2_to_u32(__hmul2(b_lo1, s_lo_b2));
  hi1 = bf16x2_to_u32(__hmul2(b_hi1, s_hi_b2));
}
#endif

// ============================================================================
// Astra #3 Packed-K helpers (BLOCK_H=16, 29 KiB SMEM -> 3 CTAs/SM on SM120)
//   - Transposes adjacent E2M1 nibbles in 5 ALU ops/4B (lo pairs in bytes 0,2;
//     hi pairs in bytes 1,3), then runs a warp-convergent 4x4 uint16 shuffle
//     across blk=0..3 so each consuming D-warp lane (g, t0) fetches all 4 kb
//     steps for a row via ONE 0-conflict LDS.64 and all 4 BF16 scales via ONE
//     0-conflict LDS.64, then dequantizes directly into MMA B registers with
//     cvt.rn.bf16x2.e2m1x2 + __hmul2 (0-ULP bit-exact vs unpacked s_k!).
// ============================================================================
__device__ __forceinline__ uint32_t transpose_4bytes_nibbles(uint32_t w) {
  // Input  bytes: [hi3 lo3 | hi2 lo2 | hi1 lo1 | hi0 lo0]
  // Output bytes: [hi3 hi2 | lo3 lo2 | hi1 hi0 | lo1 lo0]
  return (w & 0xF00FF00Fu) | ((w >> 4) & 0x00F000F0u) | ((w << 4) & 0x0F000F00u);
}

// Warp-convergent 4x4 uint16 transpose across 4 consecutive lanes (blk = lane & 3):
//   Input  on lane blk: u0 = [t1 << 16 | t0], u1 = [t3 << 16 | t2]  (fixed kb=blk)
//   Output on lane t0:  .x = [kb1 << 16 | kb0], .y = [kb3 << 16 | kb2] (fixed t0=blk)
__device__ __forceinline__ uint2 transpose_4x4_u16_across_4lanes(
    uint32_t u0, uint32_t u1, int blk) {
  const bool hi_blk = (blk & 2) != 0;
  const bool odd_blk = (blk & 1) != 0;

  const uint32_t send2 = hi_blk ? u0 : u1;
  const uint32_t recv2 = __shfl_xor_sync(0xFFFFFFFFu, send2, 2);
  const uint32_t a = hi_blk ? recv2 : u0;
  const uint32_t b = hi_blk ? u1 : recv2;

  const uint32_t keep = __byte_perm(a, b, odd_blk ? 0x7632u : 0x5410u);
  const uint32_t send1 = __byte_perm(a, b, odd_blk ? 0x5410u : 0x7632u);
  const uint32_t recv1 = __shfl_xor_sync(0xFFFFFFFFu, send1, 1);

  const uint32_t p_even = odd_blk ? recv1 : keep;
  const uint32_t p_odd = odd_blk ? keep : recv1;
  return make_uint2(
      __byte_perm(p_even, p_odd, 0x5410u),
      __byte_perm(p_even, p_odd, 0x7632u));
}

template <int kHalfIdx>
__device__ __forceinline__ __nv_bfloat162 broadcast_bf16_half(uint32_t sc_u32) {
  return u32_to_bf16x2(__byte_perm(
      sc_u32, sc_u32, (kHalfIdx == 0) ? 0x1010u : 0x3232u));
}

template <int kHalfIdx>
__device__ __forceinline__ void cvt_e2m1x2_from_u32_to_bf16x2x2(
    uint32_t& b0, uint32_t& b1, uint32_t pk_w) {
#if FLAN_SMQA_HAS_BF16_FP4_PTX
  if constexpr (kHalfIdx == 0) {
    asm("{ .reg .b8 x0, x1, x2, x3; mov.b32 {x0, x1, x2, x3}, %2; "
        "cvt.rn.bf16x2.e2m1x2 %0, x0; "
        "cvt.rn.bf16x2.e2m1x2 %1, x1; }"
        : "=r"(b0), "=r"(b1)
        : "r"(pk_w));
  } else {
    asm("{ .reg .b8 x0, x1, x2, x3; mov.b32 {x0, x1, x2, x3}, %2; "
        "cvt.rn.bf16x2.e2m1x2 %0, x2; "
        "cvt.rn.bf16x2.e2m1x2 %1, x3; }"
        : "=r"(b0), "=r"(b1)
        : "r"(pk_w));
  }
#else
  uint32_t f0, f1;
#if FLAN_SMQA_HAS_E2M1_PTX
  if constexpr (kHalfIdx == 0) {
    asm("{ .reg .b8 x0, x1, x2, x3; mov.b32 {x0, x1, x2, x3}, %2; "
        "cvt.rn.f16x2.e2m1x2 %0, x0; "
        "cvt.rn.f16x2.e2m1x2 %1, x1; }"
        : "=r"(f0), "=r"(f1)
        : "r"(pk_w));
  } else {
    asm("{ .reg .b8 x0, x1, x2, x3; mov.b32 {x0, x1, x2, x3}, %2; "
        "cvt.rn.f16x2.e2m1x2 %0, x2; "
        "cvt.rn.f16x2.e2m1x2 %1, x3; }"
        : "=r"(f0), "=r"(f1)
        : "r"(pk_w));
  }
#else
  const uint32_t shift = (kHalfIdx == 0) ? 0u : 16u;
  f0 = e2m1_byte_to_f16x2_sw((pk_w >> shift) & 0xFFu);
  f1 = e2m1_byte_to_f16x2_sw((pk_w >> (shift + 8u)) & 0xFFu);
#endif
  b0 = bf16x2_to_u32(f16x2_exact_to_bf16x2_mul2m112(f0));
  b1 = bf16x2_to_u32(f16x2_exact_to_bf16x2_mul2m112(f1));
#endif
}

// ============================================================================
// Tensor-Core MMA & ldmatrix helpers (SM80+ / SM120)
// ============================================================================
__device__ __forceinline__ void ldmatrix_x4_b16(
    uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3,
    const void* smem_ptr) {
#if FLAN_SMQA_HAS_MMA_BF16
  const uint32_t addr =
      static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
  asm volatile(
      "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
      : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
      : "r"(addr));
#else
  (void)r0;
  (void)r1;
  (void)r2;
  (void)r3;
  (void)smem_ptr;
#endif
}

__device__ __forceinline__ void ldmatrix_x4_trans_b16(
    uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3,
    const void* smem_ptr) {
#if FLAN_SMQA_HAS_MMA_BF16
  const uint32_t addr =
      static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
  asm volatile(
      "ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];\n"
      : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
      : "r"(addr));
#else
  (void)r0;
  (void)r1;
  (void)r2;
  (void)r3;
  (void)smem_ptr;
#endif
}

__device__ __forceinline__ void mma_m16n8k16_bf16(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1) {
#if FLAN_SMQA_HAS_MMA_BF16
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
      "{%0, %1, %2, %3}, "
      "{%4, %5, %6, %7}, "
      "{%8, %9}, "
      "{%0, %1, %2, %3};\n"
      : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
        "r"(b0), "r"(b1));
#else
  // Exact software fallback for non-SM80 compilation.
  const int lane = threadIdx.x & 31;
  const int t0 = lane & 3;
  auto unpack_bf2 = [](uint32_t w, float& x, float& y) {
    const float2 f = __bfloat1622float2(u32_to_bf16x2(w));
    x = f.x;
    y = f.y;
  };
  float A0[2], A1[2], A2[2], A3[2];
  unpack_bf2(a0, A0[0], A0[1]);
  unpack_bf2(a1, A1[0], A1[1]);
  unpack_bf2(a2, A2[0], A2[1]);
  unpack_bf2(a3, A3[0], A3[1]);
  #pragma unroll
  for (int col = 0; col < 8; ++col) {
    const uint32_t b0c = __shfl_sync(0xFFFFFFFFu, b0, col * 4 + t0);
    const uint32_t b1c = __shfl_sync(0xFFFFFFFFu, b1, col * 4 + t0);
    float B0[2], B1[2];
    unpack_bf2(b0c, B0[0], B0[1]);
    unpack_bf2(b1c, B1[0], B1[1]);
    float s_lo = A0[0] * B0[0] + A0[1] * B0[1] + A2[0] * B1[0] + A2[1] * B1[1];
    float s_hi = A1[0] * B0[0] + A1[1] * B0[1] + A3[0] * B1[0] + A3[1] * B1[1];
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
// Cooperative tile load & dequant helpers (kBlockH in {16, 32})
//   - Coalesced 32-bit LDG.E.32 across the 8 contiguous lanes (col=0..7) of
//     each row loads ALL 32 bytes [256..287] of BOTH K and V E4M3 scales in
//     ONE single 32B sector transaction (4x fewer scale LDGs, 0 V-scale LDGs!),
//     then distributes (s_lo, s_hi) via warp shuffles + __byte_perm!
// ============================================================================
template <int kLoadIters>
struct RawTileRegs {
  uint4 pk[kLoadIters];
  uint32_t kv_sc[kLoadIters];  // col 0..3: K_scales[0..15], col 4..7: V_scales[0..15]
  int64_t row_off[kLoadIters];
};

template <int kLoadIters>
struct RawVRegs {
  uint4 pk[kLoadIters];
  uint32_t s_pair[kLoadIters];
};

template <int kBlockH>
__device__ __forceinline__ void resolve_tile_indices(
    const int32_t* __restrict__ idx_base,
    int start,
    int loop_end,
    int64_t seq_kv,
    int lane,
    int& lane_idx,
    uint32_t& valid_mask) {
  const int64_t pos = static_cast<int64_t>(start) + lane;
  int idx = -1;
  bool v = false;
  if (pos < static_cast<int64_t>(loop_end)) {
    idx = __ldg(idx_base + pos);
    v = (idx >= 0) && (static_cast<int64_t>(idx) < seq_kv);
  }
  lane_idx = idx;
  valid_mask = __ballot_sync(0xFFFFFFFFu, v);
}

template <int kLoadIters>
__device__ __forceinline__ void prefetch_k_and_scales(
    const uint8_t* __restrict__ kv_u8,
    int64_t kv_stride,
    int tid,
    int lane_idx,
    uint32_t valid_mask,
    RawTileRegs<kLoadIters>& reg) {
  const int col = tid & 7;         // 0..7
  const int data_rel = col * 16;   // [0..127] K packed E2M1
  const int sc_rel = 256 + col * 4;  // [256..287] all 16B K + 16B V E4M3 scales!

  #pragma unroll
  for (int it = 0; it < kLoadIters; ++it) {
    const int row = it * 16 + (tid >> 3);
    const bool v = (valid_mask & (1u << row)) != 0u;
    const int idx = __shfl_sync(0xFFFFFFFFu, lane_idx, row);
    if (v) {
      const int64_t ro = static_cast<int64_t>(idx) * kv_stride;
      reg.row_off[it] = ro;
      const uint8_t* rptr = kv_u8 + ro;
      reg.pk[it] = __ldg(reinterpret_cast<const uint4*>(rptr + data_rel));
      reg.kv_sc[it] = __ldg(reinterpret_cast<const uint32_t*>(rptr + sc_rel));
    } else {
      reg.kv_sc[it] = 0u;
    }
  }
}

// Reuses row_off and kv_sc already loaded for K: issues ONLY 1 LDG.128 for V
// data (0 V-scale global loads!) and extracts V's (s_lo, s_hi) via warp shfl.
template <int kLoadIters>
__device__ __forceinline__ void prefetch_v_from_k_meta(
    const uint8_t* __restrict__ kv_u8,
    int tid,
    uint32_t valid_mask,
    const RawTileRegs<kLoadIters>& k_reg,
    RawVRegs<kLoadIters>& v_reg) {
  const int lane = tid & 31;
  const int grp_base = lane & ~7;
  const int col = tid & 7;
  const int half = col >> 2;
  const int blk = col & 3;
  const int data_rel = 128 + col * 16;
  const int v_src_lo = grp_base + 4 + (half << 1);
  const int v_src_hi = v_src_lo + 1;
  const uint32_t perm_sel =
      static_cast<uint32_t>(blk) | (static_cast<uint32_t>(4 + blk) << 4);

  #pragma unroll
  for (int it = 0; it < kLoadIters; ++it) {
    const int row = it * 16 + (tid >> 3);
    if ((valid_mask & (1u << row)) != 0u) {
      const uint8_t* rptr = kv_u8 + k_reg.row_off[it];
      v_reg.pk[it] = __ldg(reinterpret_cast<const uint4*>(rptr + data_rel));
    }
    const uint32_t sc_lo_w = __shfl_sync(0xFFFFFFFFu, k_reg.kv_sc[it], v_src_lo);
    const uint32_t sc_hi_w = __shfl_sync(0xFFFFFFFFu, k_reg.kv_sc[it], v_src_hi);
    v_reg.s_pair[it] = __byte_perm(sc_lo_w, sc_hi_w, perm_sel) & 0xFFFFu;
  }
}

template <int kLoadIters>
__device__ __forceinline__ void dequant_k_tile_to_smem(
    const RawTileRegs<kLoadIters>& reg,
    int tid,
    uint32_t valid_mask,
    uint16_t smem_dst[kNumDWarps][kBlockN][kDWarpDim]) {
  const int lane = tid & 31;
  const int grp_base = lane & ~7;
  const int col = tid & 7;
  const int half = col >> 2;
  const int blk = col & 3;
  const int dw_lo = half * 2;
  const int dw_hi = half * 2 + 1;
  const int k_src_lo = grp_base + (half << 1);
  const int k_src_hi = k_src_lo + 1;
  const uint32_t perm_sel =
      static_cast<uint32_t>(blk) | (static_cast<uint32_t>(4 + blk) << 4);

  #pragma unroll
  for (int it = 0; it < kLoadIters; ++it) {
    const int row = it * 16 + (tid >> 3);
    const int swz0 = ((2 * blk) ^ (row & 7) ^ half) * 8;
    const int swz1 = ((2 * blk + 1) ^ (row & 7) ^ half) * 8;
    const uint32_t sc_lo_w = __shfl_sync(0xFFFFFFFFu, reg.kv_sc[it], k_src_lo);
    const uint32_t sc_hi_w = __shfl_sync(0xFFFFFFFFu, reg.kv_sc[it], k_src_hi);
    if ((valid_mask & (1u << row)) != 0u) {
      const uint32_t s_pair = __byte_perm(sc_lo_w, sc_hi_w, perm_sel) & 0xFFFFu;
      __nv_bfloat162 s_lo_b2, s_hi_b2;
      scale_e4m3_pair_to_b2(s_pair, s_lo_b2, s_hi_b2);

      uint32_t lo0, lo1, lo2, lo3, hi0, hi1, hi2, hi3;
      dequant_4bytes(reg.pk[it].x, s_lo_b2, s_hi_b2, lo0, lo1, hi0, hi1);
      dequant_4bytes(reg.pk[it].y, s_lo_b2, s_hi_b2, lo2, lo3, hi2, hi3);
      *reinterpret_cast<uint4*>(&smem_dst[dw_lo][row][swz0]) =
          make_uint4(lo0, lo1, lo2, lo3);
      *reinterpret_cast<uint4*>(&smem_dst[dw_hi][row][swz0]) =
          make_uint4(hi0, hi1, hi2, hi3);

      dequant_4bytes(reg.pk[it].z, s_lo_b2, s_hi_b2, lo0, lo1, hi0, hi1);
      dequant_4bytes(reg.pk[it].w, s_lo_b2, s_hi_b2, lo2, lo3, hi2, hi3);
      *reinterpret_cast<uint4*>(&smem_dst[dw_lo][row][swz1]) =
          make_uint4(lo0, lo1, lo2, lo3);
      *reinterpret_cast<uint4*>(&smem_dst[dw_hi][row][swz1]) =
          make_uint4(hi0, hi1, hi2, hi3);
    } else {
      const uint4 z = make_uint4(0u, 0u, 0u, 0u);
      *reinterpret_cast<uint4*>(&smem_dst[dw_lo][row][swz0]) = z;
      *reinterpret_cast<uint4*>(&smem_dst[dw_hi][row][swz0]) = z;
      *reinterpret_cast<uint4*>(&smem_dst[dw_lo][row][swz1]) = z;
      *reinterpret_cast<uint4*>(&smem_dst[dw_hi][row][swz1]) = z;
    }
  }
}

template <int kLoadIters, bool kFastPath>
__device__ __forceinline__ void dequant_v_tile_to_smem(
    const RawVRegs<kLoadIters>& reg,
    int tid,
    uint32_t valid_mask,
    uint16_t smem_dst[kNumDWarps][kBlockN][kDWarpDim]) {
  const int col = tid & 7;
  const int half = col >> 2;
  const int blk = col & 3;
  const int dw_lo = half * 2;
  const int dw_hi = half * 2 + 1;

  #pragma unroll
  for (int it = 0; it < kLoadIters; ++it) {
    const int row = it * 16 + (tid >> 3);
    const int swz0 = ((2 * blk) ^ (row & 7) ^ half) * 8;
    const int swz1 = ((2 * blk + 1) ^ (row & 7) ^ half) * 8;
    if ((valid_mask & (1u << row)) != 0u) {
      uint32_t lo0, lo1, lo2, lo3, hi0, hi1, hi2, hi3;
      if constexpr (kFastPath) {
        __nv_bfloat162 s_lo_b2, s_hi_b2;
        scale_e4m3_pair_to_b2(reg.s_pair[it], s_lo_b2, s_hi_b2);
        dequant_4bytes(reg.pk[it].x, s_lo_b2, s_hi_b2, lo0, lo1, hi0, hi1);
        dequant_4bytes(reg.pk[it].y, s_lo_b2, s_hi_b2, lo2, lo3, hi2, hi3);
        *reinterpret_cast<uint4*>(&smem_dst[dw_lo][row][swz0]) =
            make_uint4(lo0, lo1, lo2, lo3);
        *reinterpret_cast<uint4*>(&smem_dst[dw_hi][row][swz0]) =
            make_uint4(hi0, hi1, hi2, hi3);

        dequant_4bytes(reg.pk[it].z, s_lo_b2, s_hi_b2, lo0, lo1, hi0, hi1);
        dequant_4bytes(reg.pk[it].w, s_lo_b2, s_hi_b2, lo2, lo3, hi2, hi3);
        *reinterpret_cast<uint4*>(&smem_dst[dw_lo][row][swz1]) =
            make_uint4(lo0, lo1, lo2, lo3);
        *reinterpret_cast<uint4*>(&smem_dst[dw_hi][row][swz1]) =
            make_uint4(hi0, hi1, hi2, hi3);
      } else {
        __half2 s_lo_h2, s_hi_h2;
        scale_e4m3_pair_to_h2_legacy(reg.s_pair[it], s_lo_h2, s_hi_h2);
        dequant_4bytes_legacy(reg.pk[it].x, s_lo_h2, s_hi_h2, lo0, lo1, hi0, hi1);
        dequant_4bytes_legacy(reg.pk[it].y, s_lo_h2, s_hi_h2, lo2, lo3, hi2, hi3);
        *reinterpret_cast<uint4*>(&smem_dst[dw_lo][row][swz0]) =
            make_uint4(lo0, lo1, lo2, lo3);
        *reinterpret_cast<uint4*>(&smem_dst[dw_hi][row][swz0]) =
            make_uint4(hi0, hi1, hi2, hi3);

        dequant_4bytes_legacy(reg.pk[it].z, s_lo_h2, s_hi_h2, lo0, lo1, hi0, hi1);
        dequant_4bytes_legacy(reg.pk[it].w, s_lo_h2, s_hi_h2, lo2, lo3, hi2, hi3);
        *reinterpret_cast<uint4*>(&smem_dst[dw_lo][row][swz1]) =
            make_uint4(lo0, lo1, lo2, lo3);
        *reinterpret_cast<uint4*>(&smem_dst[dw_hi][row][swz1]) =
            make_uint4(hi0, hi1, hi2, hi3);
      }
    } else {
      const uint4 z = make_uint4(0u, 0u, 0u, 0u);
      *reinterpret_cast<uint4*>(&smem_dst[dw_lo][row][swz0]) = z;
      *reinterpret_cast<uint4*>(&smem_dst[dw_hi][row][swz0]) = z;
      *reinterpret_cast<uint4*>(&smem_dst[dw_lo][row][swz1]) = z;
      *reinterpret_cast<uint4*>(&smem_dst[dw_hi][row][swz1]) = z;
    }
  }
}

template <int kLoadIters>
__device__ __forceinline__ void prefetch_k_legacy(
    const uint8_t* __restrict__ kv_u8,
    int64_t kv_stride,
    int tid,
    int lane_idx,
    uint32_t valid_mask,
    RawTileRegs<kLoadIters>& reg) {
  const int col = tid & 7;
  const int half = col >> 2;
  const int blk = col & 3;
  const int s_lo_rel = 256 + half * 8 + blk;
  const int s_hi_rel = 256 + half * 8 + 4 + blk;
  const int data_rel = col * 16;

  #pragma unroll
  for (int it = 0; it < kLoadIters; ++it) {
    const int row = it * 16 + (tid >> 3);
    const bool v = (valid_mask & (1u << row)) != 0u;
    const int idx = __shfl_sync(0xFFFFFFFFu, lane_idx, row);
    if (v) {
      const int64_t ro = static_cast<int64_t>(idx) * kv_stride;
      reg.row_off[it] = ro;
      const uint8_t* rptr = kv_u8 + ro;
      reg.pk[it] = __ldg(reinterpret_cast<const uint4*>(rptr + data_rel));
      const uint32_t s_lo = static_cast<uint32_t>(__ldg(rptr + s_lo_rel));
      const uint32_t s_hi = static_cast<uint32_t>(__ldg(rptr + s_hi_rel));
      reg.kv_sc[it] = s_lo | (s_hi << 8);
    }
  }
}

template <int kLoadIters>
__device__ __forceinline__ void prefetch_v_legacy(
    const uint8_t* __restrict__ kv_u8,
    int tid,
    uint32_t valid_mask,
    const RawTileRegs<kLoadIters>& k_reg,
    RawVRegs<kLoadIters>& v_reg) {
  const int col = tid & 7;
  const int half = col >> 2;
  const int blk = col & 3;
  const int s_lo_rel = 272 + half * 8 + blk;
  const int s_hi_rel = 272 + half * 8 + 4 + blk;
  const int data_rel = 128 + col * 16;

  #pragma unroll
  for (int it = 0; it < kLoadIters; ++it) {
    const int row = it * 16 + (tid >> 3);
    if ((valid_mask & (1u << row)) != 0u) {
      const uint8_t* rptr = kv_u8 + k_reg.row_off[it];
      v_reg.pk[it] = __ldg(reinterpret_cast<const uint4*>(rptr + data_rel));
      const uint32_t s_lo = static_cast<uint32_t>(__ldg(rptr + s_lo_rel));
      const uint32_t s_hi = static_cast<uint32_t>(__ldg(rptr + s_hi_rel));
      v_reg.s_pair[it] = s_lo | (s_hi << 8);
    }
  }
}

template <int kLoadIters>
__device__ __forceinline__ void dequant_k_tile_legacy(
    const RawTileRegs<kLoadIters>& reg,
    int tid,
    uint32_t valid_mask,
    uint16_t smem_dst[kNumDWarps][kBlockN][kDWarpDim]) {
  const int col = tid & 7;
  const int half = col >> 2;
  const int blk = col & 3;
  const int dw_lo = half * 2;
  const int dw_hi = half * 2 + 1;

  #pragma unroll
  for (int it = 0; it < kLoadIters; ++it) {
    const int row = it * 16 + (tid >> 3);
    const int swz0 = ((2 * blk) ^ (row & 7) ^ half) * 8;
    const int swz1 = ((2 * blk + 1) ^ (row & 7) ^ half) * 8;
    if ((valid_mask & (1u << row)) != 0u) {
      __half2 s_lo_h2, s_hi_h2;
      scale_e4m3_pair_to_h2_legacy(reg.kv_sc[it], s_lo_h2, s_hi_h2);
      uint32_t lo0, lo1, lo2, lo3, hi0, hi1, hi2, hi3;
      dequant_4bytes_legacy(reg.pk[it].x, s_lo_h2, s_hi_h2, lo0, lo1, hi0, hi1);
      dequant_4bytes_legacy(reg.pk[it].y, s_lo_h2, s_hi_h2, lo2, lo3, hi2, hi3);
      *reinterpret_cast<uint4*>(&smem_dst[dw_lo][row][swz0]) =
          make_uint4(lo0, lo1, lo2, lo3);
      *reinterpret_cast<uint4*>(&smem_dst[dw_hi][row][swz0]) =
          make_uint4(hi0, hi1, hi2, hi3);

      dequant_4bytes_legacy(reg.pk[it].z, s_lo_h2, s_hi_h2, lo0, lo1, hi0, hi1);
      dequant_4bytes_legacy(reg.pk[it].w, s_lo_h2, s_hi_h2, lo2, lo3, hi2, hi3);
      *reinterpret_cast<uint4*>(&smem_dst[dw_lo][row][swz1]) =
          make_uint4(lo0, lo1, lo2, lo3);
      *reinterpret_cast<uint4*>(&smem_dst[dw_hi][row][swz1]) =
          make_uint4(hi0, hi1, hi2, hi3);
    } else {
      const uint4 z = make_uint4(0u, 0u, 0u, 0u);
      *reinterpret_cast<uint4*>(&smem_dst[dw_lo][row][swz0]) = z;
      *reinterpret_cast<uint4*>(&smem_dst[dw_hi][row][swz0]) = z;
      *reinterpret_cast<uint4*>(&smem_dst[dw_lo][row][swz1]) = z;
      *reinterpret_cast<uint4*>(&smem_dst[dw_hi][row][swz1]) = z;
    }
  }
}

// Stages packed NVFP4 K (4 KiB) + BF16 K scales (1 KiB) into 0-bank-conflict SMEM
// for BLOCK_H=16 (3 CTAs/SM). Leaves invalid rows strictly zeroed (+0.0 E2M1 & +0.0 scale).
template <int kLoadIters>
__device__ __forceinline__ void stage_k_packed_to_smem(
    const RawTileRegs<kLoadIters>& reg,
    int tid,
    uint32_t valid_mask,
    uint2 smem_k_packed[2][2][kBlockN][4],
    uint2 smem_k_scales[kBlockN][kNumDWarps]) {
  const int col = tid & 7;      // 0..7
  const int half = col >> 2;    // 0 or 1
  const int blk = col & 3;      // 0..3

  #pragma unroll
  for (int it = 0; it < kLoadIters; ++it) {
    const int row = it * 16 + (tid >> 3);
    const bool v = (valid_mask & (1u << row)) != 0u;
    uint32_t lo_t01 = 0u, lo_t23 = 0u, hi_t01 = 0u, hi_t23 = 0u;
    if (v) {
      const uint32_t px = transpose_4bytes_nibbles(reg.pk[it].x);
      const uint32_t pz = transpose_4bytes_nibbles(reg.pk[it].z);
      lo_t01 = __byte_perm(px, pz, 0x6240u);
      hi_t01 = __byte_perm(px, pz, 0x7351u);

      const uint32_t py = transpose_4bytes_nibbles(reg.pk[it].y);
      const uint32_t pw = transpose_4bytes_nibbles(reg.pk[it].w);
      lo_t23 = __byte_perm(py, pw, 0x6240u);
      hi_t23 = __byte_perm(py, pw, 0x7351u);
    }

    // Convergent across all 32 lanes (must remain outside `if (v)`!).
    const int r_swz = row ^ (half << 1);
    smem_k_packed[0][half][r_swz][blk] =
        transpose_4x4_u16_across_4lanes(lo_t01, lo_t23, blk);
    smem_k_packed[1][half][r_swz][blk] =
        transpose_4x4_u16_across_4lanes(hi_t01, hi_t23, blk);

    // col in 0..3 holds all 4 E4M3 K-scales for dw = col (kb = 0..3).
    if (col < 4) {
      const uint32_t sc_w = v ? reg.kv_sc[it] : 0u;
      const uint32_t sb01 = scale_e4m3x2_to_bf16x2_u32(sc_w & 0xFFFFu);
      const uint32_t sb23 = scale_e4m3x2_to_bf16x2_u32(sc_w >> 16);
      smem_k_scales[row][col ^ ((row >> 2) & 1)] = make_uint2(sb01, sb23);
    }
  }
}

template <int kKb>
__device__ __forceinline__ void mma_packed_k_kb_pair(
    float (&qk_a)[4],
    float (&qk_b)[4],
    const uint32_t (&q_kb)[4],
    uint32_t pk_a_w,
    uint32_t pk_b_w,
    uint32_t sc_a_w,
    uint32_t sc_b_w) {
  constexpr int kHalf = kKb & 1;
  uint32_t ba0, ba1, bb0, bb1;
  cvt_e2m1x2_from_u32_to_bf16x2x2<kHalf>(ba0, ba1, pk_a_w);
  cvt_e2m1x2_from_u32_to_bf16x2x2<kHalf>(bb0, bb1, pk_b_w);
  const __nv_bfloat162 sa_b2 = broadcast_bf16_half<kHalf>(sc_a_w);
  const __nv_bfloat162 sb_b2 = broadcast_bf16_half<kHalf>(sc_b_w);
  ba0 = bf16x2_to_u32(__hmul2(u32_to_bf16x2(ba0), sa_b2));
  ba1 = bf16x2_to_u32(__hmul2(u32_to_bf16x2(ba1), sa_b2));
  bb0 = bf16x2_to_u32(__hmul2(u32_to_bf16x2(bb0), sb_b2));
  bb1 = bf16x2_to_u32(__hmul2(u32_to_bf16x2(bb1), sb_b2));
  mma_m16n8k16_bf16(
      qk_a[0], qk_a[1], qk_a[2], qk_a[3],
      q_kb[0], q_kb[1], q_kb[2], q_kb[3],
      ba0, ba1);
  mma_m16n8k16_bf16(
      qk_b[0], qk_b[1], qk_b[2], qk_b[3],
      q_kb[0], q_kb[1], q_kb[2], q_kb[3],
      bb0, bb1);
}

// ============================================================================
// Load Q [16, 64] BF16 fragment directly into MMA A-registers
// ============================================================================
__device__ __forceinline__ uint32_t load_bf16x2_safe(
    const __nv_bfloat16* ptr, bool aligned4) {
  if (aligned4) {
    return __ldg(reinterpret_cast<const uint32_t*>(ptr));
  }
  const uint16_t lo =
      __ldg(reinterpret_cast<const uint16_t*>(ptr));
  const uint16_t hi =
      __ldg(reinterpret_cast<const uint16_t*>(ptr + 1));
  return static_cast<uint32_t>(lo) | (static_cast<uint32_t>(hi) << 16);
}

__device__ __forceinline__ void store_bf16x2_safe(
    __nv_bfloat16* ptr, uint32_t packed, bool aligned4) {
  if (aligned4) {
    *reinterpret_cast<uint32_t*>(ptr) = packed;
  } else {
    *reinterpret_cast<uint16_t*>(ptr) = static_cast<uint16_t>(packed & 0xFFFFu);
    *reinterpret_cast<uint16_t*>(ptr + 1) = static_cast<uint16_t>(packed >> 16);
  }
}

// ============================================================================
// Main NVFP4 Sparse MQA Forward Kernel (kBlockH = 32 -> 8 warps, 48 KiB SMEM;
//                                       kBlockH = 16 -> 4 warps, 40 KiB SMEM)
// ============================================================================
template <int kBlockH, bool kSplitK, bool kFastPath = true>
__global__ __launch_bounds__((kBlockH / 16) * kNumDWarps * 32, 2)
void sparse_mqa_nvfp4_kernel(
    const __nv_bfloat16* __restrict__ q,
    const uint8_t* __restrict__ kv_u8,
    const int32_t* __restrict__ indices,
    const int32_t* __restrict__ valid_counts,
    __nv_bfloat16* __restrict__ out,
    float* __restrict__ lse,
    float* __restrict__ mid_out,
    float* __restrict__ mid_lse,
    int64_t seq_kv,
    int h_q,
    int topk,
    int num_splits,
    int64_t stride_q_token,
    int64_t stride_q_head,
    int64_t stride_kv_token,
    int64_t stride_indices_token,
    int64_t stride_valid_counts,
    int64_t stride_out_token,
    int64_t stride_out_head,
    int64_t stride_lse_token,
    int64_t stride_lse_head,
    int64_t stride_mid_token,
    int64_t stride_mid_head,
    int64_t stride_mid_split,
    int64_t stride_mlse_token,
    int64_t stride_mlse_head,
    int64_t stride_mlse_split,
    float sm_scale_log2) {
  static constexpr int kNumHWarps = kBlockH / 16;          // 1 or 2
  static constexpr int kThreads = kNumHWarps * kNumDWarps * 32;  // 128 or 256
  static constexpr int kLoadIters = (kBlockN * 8) / kThreads;    // 2 or 1

  struct alignas(16) SharedStorage {
    uint16_t s_k[kNumDWarps][kBlockN][kDWarpDim];
    uint16_t s_v[kNumDWarps][kBlockN][kDWarpDim];
    float2 s_qk[kNumDWarps][kNumHWarps][4][2][32];
  };
  static_assert(sizeof(SharedStorage) <= 49152, "Static SMEM must fit in 48 KiB");
  __shared__ SharedStorage smem;

  const int tid = threadIdx.x;
  const int warp_id = tid >> 5;
  const int lane = tid & 31;
  const int g = lane >> 2;   // 0..7
  const int t0 = lane & 3;   // 0..3

  const int dw = warp_id & 3;     // 0..3 (dim slice of 64)
  const int hw = warp_id >> 2;    // 0 or 1 (head slice of 16)
  const int half = dw >> 1;       // 0 for dims 0..127, 1 for dims 128..255

  const int64_t cur_q = static_cast<int64_t>(blockIdx.x);
  const int cur_hg = static_cast<int>(blockIdx.y);
  const int split_id = kSplitK ? static_cast<int>(blockIdx.z) : 0;

  const int h_base = cur_hg * kBlockH + hw * 16;
  const int h_lo = h_base + g;
  const int h_hi = h_base + g + 8;
  const bool valid_h_lo = (h_lo < h_q);
  const bool valid_h_hi = (h_hi < h_q);

  int eff_topk = topk;
  if (valid_counts != nullptr) {
    const int vc = __ldg(valid_counts + cur_q * stride_valid_counts);
    eff_topk = (vc < eff_topk) ? vc : eff_topk;
  }
  if (eff_topk < 0) {
    eff_topk = 0;
  }

  int split_start = 0;
  int loop_end = eff_topk;
  if (kSplitK) {
    // Round split size up to kBlockN to keep interior splits tile-aligned.
    int split_topk = (eff_topk + num_splits - 1) / num_splits;
    split_topk = ((split_topk + kBlockN - 1) / kBlockN) * kBlockN;
    split_start = split_id * split_topk;
    loop_end = split_start + split_topk;
    if (loop_end > eff_topk) {
      loop_end = eff_topk;
    }
  }

  // Load Q[h_base..h_base+15, dw*64..dw*64+63] into 16 registers once.
  uint32_t q_regs[4][4];
  const bool q_aligned4 =
      ((reinterpret_cast<uintptr_t>(q) |
        (static_cast<uintptr_t>(stride_q_token) << 1) |
        (static_cast<uintptr_t>(stride_q_head) << 1)) & 3u) == 0u;
  const __nv_bfloat16* q_row_lo =
      q + cur_q * stride_q_token + static_cast<int64_t>(h_lo) * stride_q_head;
  const __nv_bfloat16* q_row_hi =
      q + cur_q * stride_q_token + static_cast<int64_t>(h_hi) * stride_q_head;
  #pragma unroll
  for (int kb = 0; kb < 4; ++kb) {
    const int d0 = dw * kDWarpDim + kb * 16 + 2 * t0;
    const int d1 = d0 + 8;
    q_regs[kb][0] = valid_h_lo ? load_bf16x2_safe(q_row_lo + d0, q_aligned4) : 0u;
    q_regs[kb][1] = valid_h_hi ? load_bf16x2_safe(q_row_hi + d0, q_aligned4) : 0u;
    q_regs[kb][2] = valid_h_lo ? load_bf16x2_safe(q_row_lo + d1, q_aligned4) : 0u;
    q_regs[kb][3] = valid_h_hi ? load_bf16x2_safe(q_row_hi + d1, q_aligned4) : 0u;
  }

  // Output accumulator [16 heads, 64 dim slice] -> 8 n8-tiles x 4 floats.
  float acc[8][4];
  #pragma unroll
  for (int dt = 0; dt < 8; ++dt) {
    acc[dt][0] = 0.0f;
    acc[dt][1] = 0.0f;
    acc[dt][2] = 0.0f;
    acc[dt][3] = 0.0f;
  }
  float e_max_lo = -INFINITY;
  float e_max_hi = -INFINITY;
  float e_sum_lo = 0.0f;
  float e_sum_hi = 0.0f;

  const int32_t* idx_base = indices + cur_q * stride_indices_token;

  // Advance to the first tile containing at least one valid KV index.
  int start = split_start;
  int lane_idx = -1;
  uint32_t valid_mask = 0u;
  while (start < loop_end) {
    resolve_tile_indices<kBlockH>(
        idx_base, start, loop_end, seq_kv, lane, lane_idx, valid_mask);
    if (valid_mask != 0u) {
      break;
    }
    start += kBlockN;
  }

  RawTileRegs<kLoadIters> k_reg;
  if (start < loop_end) {
    if constexpr (kFastPath) {
      prefetch_k_and_scales<kLoadIters>(
          kv_u8, stride_kv_token, tid, lane_idx, valid_mask, k_reg);
    } else {
      prefetch_k_legacy<kLoadIters>(
          kv_u8, stride_kv_token, tid, lane_idx, valid_mask, k_reg);
    }
  }

  // 3-phase ring-buffer loop (s_k, s_v, s_qk) with 2 __syncthreads() per tile:
  //   Phase A: issue V_i LDG.128 + shfl V scales, dequant K_i -> s_k (0 FP32).
  //   sync 1 : s_k ready; previous s_qk & s_v fully consumed.
  //   Phase B: compute QK_i from s_k -> s_qk, dequant V_i -> s_v (0 FP32).
  //   sync 2 : s_qk & s_v ready; s_k fully consumed.
  //   Phase C: 1-pass deterministic s_qk reduce + online softmax, rescale acc,
  //            prefetch K_{i+1} + coalesced KV_{i+1} scales, compute PV_i from s_v.
  while (start < loop_end) {
    // Phase A: issue V_i LDG.128 first so it overlaps K_i dequant + QK_i MMAs.
    RawVRegs<kLoadIters> v_reg;
    if constexpr (kFastPath) {
      prefetch_v_from_k_meta<kLoadIters>(kv_u8, tid, valid_mask, k_reg, v_reg);
      dequant_k_tile_to_smem<kLoadIters>(k_reg, tid, valid_mask, smem.s_k);
    } else {
      prefetch_v_legacy<kLoadIters>(kv_u8, tid, valid_mask, k_reg, v_reg);
      dequant_k_tile_legacy<kLoadIters>(k_reg, tid, valid_mask, smem.s_k);
    }

    __syncthreads();

    // Phase B: QK_i partial dot product [16, 32] in registers (reuse b0..b3).
    {
      const int m_id = lane >> 3;
      const int r_in = lane & 7;
      const int k_row_off = ((m_id >> 1) * 8) + r_in;
      const int k_col_parity = m_id & 1;

      float qk[4][4];
      #pragma unroll
      for (int nt = 0; nt < 4; ++nt) {
        qk[nt][0] = 0.0f;
        qk[nt][1] = 0.0f;
        qk[nt][2] = 0.0f;
        qk[nt][3] = 0.0f;
      }
      #pragma unroll
      for (int kb = 0; kb < 4; ++kb) {
        const int c16 = ((2 * kb + k_col_parity) ^ r_in ^ half) * 8;
        uint32_t b0, b1, b2, b3;
        ldmatrix_x4_b16(b0, b1, b2, b3, &smem.s_k[dw][k_row_off][c16]);
        mma_m16n8k16_bf16(
            qk[0][0], qk[0][1], qk[0][2], qk[0][3],
            q_regs[kb][0], q_regs[kb][1], q_regs[kb][2], q_regs[kb][3],
            b0, b1);
        mma_m16n8k16_bf16(
            qk[1][0], qk[1][1], qk[1][2], qk[1][3],
            q_regs[kb][0], q_regs[kb][1], q_regs[kb][2], q_regs[kb][3],
            b2, b3);

        ldmatrix_x4_b16(b0, b1, b2, b3, &smem.s_k[dw][16 + k_row_off][c16]);
        mma_m16n8k16_bf16(
            qk[2][0], qk[2][1], qk[2][2], qk[2][3],
            q_regs[kb][0], q_regs[kb][1], q_regs[kb][2], q_regs[kb][3],
            b0, b1);
        mma_m16n8k16_bf16(
            qk[3][0], qk[3][1], qk[3][2], qk[3][3],
            q_regs[kb][0], q_regs[kb][1], q_regs[kb][2], q_regs[kb][3],
            b2, b3);
      }

      #pragma unroll
      for (int nt = 0; nt < 4; ++nt) {
        smem.s_qk[dw][hw][nt][0][lane] = make_float2(qk[nt][0], qk[nt][1]);
        smem.s_qk[dw][hw][nt][1][lane] = make_float2(qk[nt][2], qk[nt][3]);
      }
    }

    // Overlap V_i dequant -> s_v after qk regs are dead.
    dequant_v_tile_to_smem<kLoadIters, kFastPath>(v_reg, tid, valid_mask, smem.s_v);

    __syncthreads();

    // Phase C: deterministic s_qk reduce + online softmax.
    // FastPath uses 1-pass reduce (halves LDS.64 64->32 and FADD 48->24).
    const bool vh_lo = (h_lo < h_q);
    const bool vh_hi = (h_hi < h_q);
    [[maybe_unused]] float2 qk_lo[4];
    [[maybe_unused]] float2 qk_hi[4];
    float tile_max_lo = -INFINITY;
    float tile_max_hi = -INFINITY;
    #pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
      float2 s_lo = smem.s_qk[0][hw][nt][0][lane];
      float2 s_hi = smem.s_qk[0][hw][nt][1][lane];
      #pragma unroll
      for (int odw = 1; odw < kNumDWarps; ++odw) {
        const float2 o_lo = smem.s_qk[odw][hw][nt][0][lane];
        const float2 o_hi = smem.s_qk[odw][hw][nt][1][lane];
        s_lo.x += o_lo.x;
        s_lo.y += o_lo.y;
        s_hi.x += o_hi.x;
        s_hi.y += o_hi.y;
      }
      if constexpr (kFastPath) {
        qk_lo[nt] = s_lo;
        qk_hi[nt] = s_hi;
      }
      const int n0 = nt * 8 + t0 * 2;
      const bool vn0 = (valid_mask & (1u << n0)) != 0u;
      const bool vn1 = (valid_mask & (1u << (n0 + 1))) != 0u;
      if (vh_lo && vn0) tile_max_lo = fmaxf(tile_max_lo, s_lo.x * sm_scale_log2);
      if (vh_lo && vn1) tile_max_lo = fmaxf(tile_max_lo, s_lo.y * sm_scale_log2);
      if (vh_hi && vn0) tile_max_hi = fmaxf(tile_max_hi, s_hi.x * sm_scale_log2);
      if (vh_hi && vn1) tile_max_hi = fmaxf(tile_max_hi, s_hi.y * sm_scale_log2);
    }

    tile_max_lo = fmaxf(tile_max_lo, __shfl_xor_sync(0xFFFFFFFFu, tile_max_lo, 1));
    tile_max_lo = fmaxf(tile_max_lo, __shfl_xor_sync(0xFFFFFFFFu, tile_max_lo, 2));
    tile_max_hi = fmaxf(tile_max_hi, __shfl_xor_sync(0xFFFFFFFFu, tile_max_hi, 1));
    tile_max_hi = fmaxf(tile_max_hi, __shfl_xor_sync(0xFFFFFFFFu, tile_max_hi, 2));

    const float n_e_max_lo = fmaxf(e_max_lo, tile_max_lo);
    const float n_e_max_hi = fmaxf(e_max_hi, tile_max_hi);
    const float safe_max_lo = (n_e_max_lo == -INFINITY) ? 0.0f : n_e_max_lo;
    const float safe_max_hi = (n_e_max_hi == -INFINITY) ? 0.0f : n_e_max_hi;
    const float re_scale_lo = fast_exp2(e_max_lo - safe_max_lo);
    const float re_scale_hi = fast_exp2(e_max_hi - safe_max_hi);

    float tile_sum_lo = 0.0f;
    float tile_sum_hi = 0.0f;
    uint32_t p_bf16[2][4];
    #pragma unroll
    for (int nk = 0; nk < 2; ++nk) {
      const int nt0 = 2 * nk;
      const int nt1 = 2 * nk + 1;

      float2 s0_lo, s0_hi, s1_lo, s1_hi;
      if constexpr (kFastPath) {
        s0_lo = qk_lo[nt0];
        s0_hi = qk_hi[nt0];
        s1_lo = qk_lo[nt1];
        s1_hi = qk_hi[nt1];
      } else {
        s0_lo = smem.s_qk[0][hw][nt0][0][lane];
        s0_hi = smem.s_qk[0][hw][nt0][1][lane];
        s1_lo = smem.s_qk[0][hw][nt1][0][lane];
        s1_hi = smem.s_qk[0][hw][nt1][1][lane];
        #pragma unroll
        for (int odw = 1; odw < kNumDWarps; ++odw) {
          const float2 o0_lo = smem.s_qk[odw][hw][nt0][0][lane];
          const float2 o0_hi = smem.s_qk[odw][hw][nt0][1][lane];
          const float2 o1_lo = smem.s_qk[odw][hw][nt1][0][lane];
          const float2 o1_hi = smem.s_qk[odw][hw][nt1][1][lane];
          s0_lo.x += o0_lo.x;
          s0_lo.y += o0_lo.y;
          s0_hi.x += o0_hi.x;
          s0_hi.y += o0_hi.y;
          s1_lo.x += o1_lo.x;
          s1_lo.y += o1_lo.y;
          s1_hi.x += o1_hi.x;
          s1_hi.y += o1_hi.y;
        }
      }

      const int c0 = nt0 * 8 + t0 * 2;
      const int c1 = nt1 * 8 + t0 * 2;
      const bool v00 = (valid_mask & (1u << c0)) != 0u;
      const bool v01 = (valid_mask & (1u << (c0 + 1))) != 0u;
      const bool v10 = (valid_mask & (1u << c1)) != 0u;
      const bool v11 = (valid_mask & (1u << (c1 + 1))) != 0u;

      const float p00 = (vh_lo && v00) ? fast_exp2(fmaf(s0_lo.x, sm_scale_log2, -safe_max_lo)) : 0.0f;
      const float p01 = (vh_lo && v01) ? fast_exp2(fmaf(s0_lo.y, sm_scale_log2, -safe_max_lo)) : 0.0f;
      const float p10 = (vh_hi && v00) ? fast_exp2(fmaf(s0_hi.x, sm_scale_log2, -safe_max_hi)) : 0.0f;
      const float p11 = (vh_hi && v01) ? fast_exp2(fmaf(s0_hi.y, sm_scale_log2, -safe_max_hi)) : 0.0f;
      const float p20 = (vh_lo && v10) ? fast_exp2(fmaf(s1_lo.x, sm_scale_log2, -safe_max_lo)) : 0.0f;
      const float p21 = (vh_lo && v11) ? fast_exp2(fmaf(s1_lo.y, sm_scale_log2, -safe_max_lo)) : 0.0f;
      const float p30 = (vh_hi && v10) ? fast_exp2(fmaf(s1_hi.x, sm_scale_log2, -safe_max_hi)) : 0.0f;
      const float p31 = (vh_hi && v11) ? fast_exp2(fmaf(s1_hi.y, sm_scale_log2, -safe_max_hi)) : 0.0f;

      tile_sum_lo += (p00 + p01) + (p20 + p21);
      tile_sum_hi += (p10 + p11) + (p30 + p31);

      // QK D-fragment layout == PV A-fragment layout (0 shuffles, 0 SMEM).
      p_bf16[nk][0] = pack_f2_to_bf16x2_u32(p00, p01);
      p_bf16[nk][1] = pack_f2_to_bf16x2_u32(p10, p11);
      p_bf16[nk][2] = pack_f2_to_bf16x2_u32(p20, p21);
      p_bf16[nk][3] = pack_f2_to_bf16x2_u32(p30, p31);
    }

    tile_sum_lo += __shfl_xor_sync(0xFFFFFFFFu, tile_sum_lo, 1);
    tile_sum_lo += __shfl_xor_sync(0xFFFFFFFFu, tile_sum_lo, 2);
    tile_sum_hi += __shfl_xor_sync(0xFFFFFFFFu, tile_sum_hi, 1);
    tile_sum_hi += __shfl_xor_sync(0xFFFFFFFFu, tile_sum_hi, 2);

    e_sum_lo = fmaf(e_sum_lo, re_scale_lo, tile_sum_lo);
    e_sum_hi = fmaf(e_sum_hi, re_scale_hi, tile_sum_hi);
    e_max_lo = n_e_max_lo;
    e_max_hi = n_e_max_hi;

    #pragma unroll
    for (int dt = 0; dt < 8; ++dt) {
      acc[dt][0] *= re_scale_lo;
      acc[dt][1] *= re_scale_lo;
      acc[dt][2] *= re_scale_hi;
      acc[dt][3] *= re_scale_hi;
    }

    // Advance directly into start/valid_mask (PV_i doesn't read them) and
    // overlap K_{i+1} + KV_{i+1} scale HBM loads with PV_i MMAs.
    start += kBlockN;
    valid_mask = 0u;
    while (start < loop_end) {
      resolve_tile_indices<kBlockH>(
          idx_base, start, loop_end, seq_kv, lane, lane_idx, valid_mask);
      if (valid_mask != 0u) {
        break;
      }
      start += kBlockN;
    }
    if (start < loop_end) {
      if constexpr (kFastPath) {
        prefetch_k_and_scales<kLoadIters>(
            kv_u8, stride_kv_token, tid, lane_idx, valid_mask, k_reg);
      } else {
        prefetch_k_legacy<kLoadIters>(
            kv_u8, stride_kv_token, tid, lane_idx, valid_mask, k_reg);
      }
    }

    // PV_i: acc[16, 64] += P[16, 32] @ V[32, 64] via ldmatrix.x4.trans
    {
      const int m_id = lane >> 3;
      const int r_in = lane & 7;
      const int v_row_off = ((m_id & 1) * 8) + r_in;
      const int v_col_parity = m_id >> 1;
      #pragma unroll
      for (int nk = 0; nk < 2; ++nk) {
        const int n_base = nk * 16;
        #pragma unroll
        for (int dp = 0; dp < 4; ++dp) {
          const int c16 = ((2 * dp + v_col_parity) ^ r_in ^ half) * 8;
          uint32_t vb0, vb1, vb2, vb3;
          ldmatrix_x4_trans_b16(
              vb0, vb1, vb2, vb3, &smem.s_v[dw][n_base + v_row_off][c16]);
          mma_m16n8k16_bf16(
              acc[2 * dp][0], acc[2 * dp][1], acc[2 * dp][2], acc[2 * dp][3],
              p_bf16[nk][0], p_bf16[nk][1], p_bf16[nk][2], p_bf16[nk][3],
              vb0, vb1);
          mma_m16n8k16_bf16(
              acc[2 * dp + 1][0], acc[2 * dp + 1][1],
              acc[2 * dp + 1][2], acc[2 * dp + 1][3],
              p_bf16[nk][0], p_bf16[nk][1], p_bf16[nk][2], p_bf16[nk][3],
              vb2, vb3);
        }
      }
    }
  }

  // Epilogue: normalize and store out/lse (final) or mid_out/mid_lse (split).
  const bool has_valid_lo = (e_sum_lo > 0.0f);
  const bool has_valid_hi = (e_sum_hi > 0.0f);
  const float inv_lo = has_valid_lo ? (1.0f / e_sum_lo) : 0.0f;
  const float inv_hi = has_valid_hi ? (1.0f / e_sum_hi) : 0.0f;

  if constexpr (!kSplitK) {
    const bool out_aligned4 =
        ((reinterpret_cast<uintptr_t>(out) |
          (static_cast<uintptr_t>(stride_out_token) << 1) |
          (static_cast<uintptr_t>(stride_out_head) << 1)) & 3u) == 0u;
    __nv_bfloat16* o_lo =
        out + cur_q * stride_out_token + static_cast<int64_t>(h_lo) * stride_out_head;
    __nv_bfloat16* o_hi =
        out + cur_q * stride_out_token + static_cast<int64_t>(h_hi) * stride_out_head;
    #pragma unroll
    for (int dt = 0; dt < 8; ++dt) {
      const int d = dw * kDWarpDim + dt * 8 + t0 * 2;
      if (valid_h_lo) {
        const uint32_t packed = pack_f2_to_bf16x2_u32(
            has_valid_lo ? (acc[dt][0] * inv_lo) : 0.0f,
            has_valid_lo ? (acc[dt][1] * inv_lo) : 0.0f);
        store_bf16x2_safe(o_lo + d, packed, out_aligned4);
      }
      if (valid_h_hi) {
        const uint32_t packed = pack_f2_to_bf16x2_u32(
            has_valid_hi ? (acc[dt][2] * inv_hi) : 0.0f,
            has_valid_hi ? (acc[dt][3] * inv_hi) : 0.0f);
        store_bf16x2_safe(o_hi + d, packed, out_aligned4);
      }
    }
    if (lse != nullptr && dw == 0 && t0 == 0) {
      constexpr float kLoge2 = 0.69314718055994530942f;
      if (valid_h_lo) {
        const float val = has_valid_lo
            ? ((e_max_lo + log2f(e_sum_lo)) * kLoge2)
            : INFINITY;
        lse[cur_q * stride_lse_token + static_cast<int64_t>(h_lo) * stride_lse_head] = val;
      }
      if (valid_h_hi) {
        const float val = has_valid_hi
            ? ((e_max_hi + log2f(e_sum_hi)) * kLoge2)
            : INFINITY;
        lse[cur_q * stride_lse_token + static_cast<int64_t>(h_hi) * stride_lse_head] = val;
      }
    }
  } else {
    float* m_lo = mid_out
        + cur_q * stride_mid_token
        + static_cast<int64_t>(h_lo) * stride_mid_head
        + static_cast<int64_t>(split_id) * stride_mid_split;
    float* m_hi = mid_out
        + cur_q * stride_mid_token
        + static_cast<int64_t>(h_hi) * stride_mid_head
        + static_cast<int64_t>(split_id) * stride_mid_split;
    #pragma unroll
    for (int dt = 0; dt < 8; ++dt) {
      const int d = dw * kDWarpDim + dt * 8 + t0 * 2;
      if (valid_h_lo) {
        *reinterpret_cast<float2*>(m_lo + d) = make_float2(
            has_valid_lo ? (acc[dt][0] * inv_lo) : 0.0f,
            has_valid_lo ? (acc[dt][1] * inv_lo) : 0.0f);
      }
      if (valid_h_hi) {
        *reinterpret_cast<float2*>(m_hi + d) = make_float2(
            has_valid_hi ? (acc[dt][2] * inv_hi) : 0.0f,
            has_valid_hi ? (acc[dt][3] * inv_hi) : 0.0f);
      }
    }
    if (dw == 0 && t0 == 0) {
      constexpr float kLoge2 = 0.69314718055994530942f;
      if (valid_h_lo) {
        // Split sentinel is -inf (matches _sparse_mqa_fp8_split_kernel).
        const float val = has_valid_lo
            ? ((e_max_lo + log2f(e_sum_lo)) * kLoge2)
            : -INFINITY;
        mid_lse[cur_q * stride_mlse_token
                + static_cast<int64_t>(h_lo) * stride_mlse_head
                + static_cast<int64_t>(split_id) * stride_mlse_split] = val;
      }
      if (valid_h_hi) {
        const float val = has_valid_hi
            ? ((e_max_hi + log2f(e_sum_hi)) * kLoge2)
            : -INFINITY;
        mid_lse[cur_q * stride_mlse_token
                + static_cast<int64_t>(h_hi) * stride_mlse_head
                + static_cast<int64_t>(split_id) * stride_mlse_split] = val;
      }
    }
  }
}

// ============================================================================
// Astra #3 Packed-K NVFP4 Sparse MQA Forward Kernel (BLOCK_H=16, 4 warps=128T)
//   - Keeps K packed in SMEM (4 KiB transposed FP4 nibbles + 1 KiB BF16 scales
//     + 16 KiB V + 8 KiB QK = 29.0 KiB total -> 3 * 29 KiB = 87 KiB <= 99 KiB
//     -> 3 resident CTAs/SM = 12 warps/SM on SM120, up from 2 CTAs/SM!).
//   - __launch_bounds__(128, 3) enforces <= 168 regs/thread with 0/0/0 spills.
//   - 0-ULP bit-exact with sparse_mqa_nvfp4_kernel<16, kSplitK, true> on out & lse.
// ============================================================================
template <bool kSplitK>
__global__ __launch_bounds__(128, 3)
void sparse_mqa_nvfp4_packed_k_h16_kernel(
    const __nv_bfloat16* __restrict__ q,
    const uint8_t* __restrict__ kv_u8,
    const int32_t* __restrict__ indices,
    const int32_t* __restrict__ valid_counts,
    __nv_bfloat16* __restrict__ out,
    float* __restrict__ lse,
    float* __restrict__ mid_out,
    float* __restrict__ mid_lse,
    int64_t seq_kv,
    int h_q,
    int topk,
    int num_splits,
    int64_t stride_q_token,
    int64_t stride_q_head,
    int64_t stride_kv_token,
    int64_t stride_indices_token,
    int64_t stride_valid_counts,
    int64_t stride_out_token,
    int64_t stride_out_head,
    int64_t stride_lse_token,
    int64_t stride_lse_head,
    int64_t stride_mid_token,
    int64_t stride_mid_head,
    int64_t stride_mid_split,
    int64_t stride_mlse_token,
    int64_t stride_mlse_head,
    int64_t stride_mlse_split,
    float sm_scale_log2) {
  static constexpr int kBlockH = 16;
  static constexpr int kThreads = kNumDWarps * 32;            // 128
  static constexpr int kLoadIters = (kBlockN * 8) / kThreads; // 2

  struct alignas(16) PackedKSharedStorage {
    uint2 s_k_packed[2][2][kBlockN][4];           // 4,096 B (4 KiB)
    uint2 s_k_scales[kBlockN][kNumDWarps];        // 1,024 B (1 KiB)
    uint16_t s_v[kNumDWarps][kBlockN][kDWarpDim]; // 16,384 B (16 KiB)
    float2 s_qk[kNumDWarps][1][4][2][32];         // 8,192 B (8 KiB)
  };
  static_assert(sizeof(PackedKSharedStorage) == 29696,
                "Packed-K H16 static SMEM must be 29 KiB (3 CTAs/SM <= 99 KiB)");
  __shared__ PackedKSharedStorage smem;

  const int tid = threadIdx.x;
  const int warp_id = tid >> 5;
  const int lane = tid & 31;
  const int g = lane >> 2;   // 0..7
  const int t0 = lane & 3;   // 0..3

  const int dw = warp_id;    // 0..3 (dim slice of 64; 1 head-warp hw = 0)
  const int dw_p = dw & 1;   // 0 for lo nibbles (dw 0,2), 1 for hi nibbles (dw 1,3)
  const int half = dw >> 1;  // 0 for dims 0..127, 1 for dims 128..255

  const int64_t cur_q = static_cast<int64_t>(blockIdx.x);
  const int cur_hg = static_cast<int>(blockIdx.y);
  const int split_id = kSplitK ? static_cast<int>(blockIdx.z) : 0;

  const int h_base = cur_hg * kBlockH;
  const int h_lo = h_base + g;
  const int h_hi = h_base + g + 8;
  const bool valid_h_lo = (h_lo < h_q);
  const bool valid_h_hi = (h_hi < h_q);

  int eff_topk = topk;
  if (valid_counts != nullptr) {
    const int vc = __ldg(valid_counts + cur_q * stride_valid_counts);
    eff_topk = (vc < eff_topk) ? vc : eff_topk;
  }
  if (eff_topk < 0) {
    eff_topk = 0;
  }

  int split_start = 0;
  int loop_end = eff_topk;
  if (kSplitK) {
    int split_topk = (eff_topk + num_splits - 1) / num_splits;
    split_topk = ((split_topk + kBlockN - 1) / kBlockN) * kBlockN;
    split_start = split_id * split_topk;
    loop_end = split_start + split_topk;
    if (loop_end > eff_topk) {
      loop_end = eff_topk;
    }
  }

  // Load Q[h_base..h_base+15, dw*64..dw*64+63] into 16 registers once.
  uint32_t q_regs[4][4];
  const bool q_aligned4 =
      ((reinterpret_cast<uintptr_t>(q) |
        (static_cast<uintptr_t>(stride_q_token) << 1) |
        (static_cast<uintptr_t>(stride_q_head) << 1)) & 3u) == 0u;
  const __nv_bfloat16* q_row_lo =
      q + cur_q * stride_q_token + static_cast<int64_t>(h_lo) * stride_q_head;
  const __nv_bfloat16* q_row_hi =
      q + cur_q * stride_q_token + static_cast<int64_t>(h_hi) * stride_q_head;
  #pragma unroll
  for (int kb = 0; kb < 4; ++kb) {
    const int d0 = dw * kDWarpDim + kb * 16 + 2 * t0;
    const int d1 = d0 + 8;
    q_regs[kb][0] = valid_h_lo ? load_bf16x2_safe(q_row_lo + d0, q_aligned4) : 0u;
    q_regs[kb][1] = valid_h_hi ? load_bf16x2_safe(q_row_hi + d0, q_aligned4) : 0u;
    q_regs[kb][2] = valid_h_lo ? load_bf16x2_safe(q_row_lo + d1, q_aligned4) : 0u;
    q_regs[kb][3] = valid_h_hi ? load_bf16x2_safe(q_row_hi + d1, q_aligned4) : 0u;
  }

  // Output accumulator [16 heads, 64 dim slice] -> 8 n8-tiles x 4 floats.
  float acc[8][4];
  #pragma unroll
  for (int dt = 0; dt < 8; ++dt) {
    acc[dt][0] = 0.0f;
    acc[dt][1] = 0.0f;
    acc[dt][2] = 0.0f;
    acc[dt][3] = 0.0f;
  }
  float e_max_lo = -INFINITY;
  float e_max_hi = -INFINITY;
  float e_sum_lo = 0.0f;
  float e_sum_hi = 0.0f;

  const int32_t* idx_base = indices + cur_q * stride_indices_token;

  // Advance to the first tile containing at least one valid KV index.
  int start = split_start;
  int lane_idx = -1;
  uint32_t valid_mask = 0u;
  while (start < loop_end) {
    resolve_tile_indices<kBlockH>(
        idx_base, start, loop_end, seq_kv, lane, lane_idx, valid_mask);
    if (valid_mask != 0u) {
      break;
    }
    start += kBlockN;
  }

  RawTileRegs<kLoadIters> k_reg;
  if (start < loop_end) {
    prefetch_k_and_scales<kLoadIters>(
        kv_u8, stride_kv_token, tid, lane_idx, valid_mask, k_reg);
  }

  // 3-phase ring-buffer loop (s_k_packed + s_k_scales, s_v, s_qk) with 2 barriers:
  //   Phase A: issue V_i LDG.128 + shfl V scales, stage packed K_i (4 KiB) + BF16 K scales (1 KiB).
  //   sync 1 : s_k_packed & s_k_scales ready; previous s_qk & s_v fully consumed.
  //   Phase B: dequant K_i on-the-fly in consuming D-warp -> QK_i MMAs -> s_qk; dequant V_i -> s_v.
  //   sync 2 : s_qk & s_v ready; s_k_packed & s_k_scales fully consumed.
  //   Phase C: 1-pass deterministic s_qk reduce + online softmax, rescale acc,
  //            prefetch K_{i+1} + coalesced KV_{i+1} scales, compute PV_i from s_v.
  while (start < loop_end) {
    RawVRegs<kLoadIters> v_reg;
    prefetch_v_from_k_meta<kLoadIters>(kv_u8, tid, valid_mask, k_reg, v_reg);
    stage_k_packed_to_smem<kLoadIters>(
        k_reg, tid, valid_mask, smem.s_k_packed, smem.s_k_scales);

    __syncthreads();

    // Phase B: QK_i partial dot product [16, 32] directly from packed K + scales SMEM.
    // Processes 2 nt-tiles at a time (8 qk regs instead of 16) with 4 LDS.64 for
    // packed K and 4 LDS.64 for BF16 scales total (0 bank conflicts, 0 LDS in kb=0..3).
    {
      const int sc_dw_swz = dw ^ (g >> 2);
      const int g_k_swz = g ^ (half << 1);

      #pragma unroll
      for (int np = 0; np < 2; ++np) {
        const int nt_a = 2 * np;
        const int nt_b = 2 * np + 1;
        const uint2 sc_a = smem.s_k_scales[nt_a * 8 + g][sc_dw_swz];
        const uint2 sc_b = smem.s_k_scales[nt_b * 8 + g][sc_dw_swz];
        const uint2 pk_a = smem.s_k_packed[dw_p][half][nt_a * 8 + g_k_swz][t0];
        const uint2 pk_b = smem.s_k_packed[dw_p][half][nt_b * 8 + g_k_swz][t0];

        float qk_a[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float qk_b[4] = {0.0f, 0.0f, 0.0f, 0.0f};

        mma_packed_k_kb_pair<0>(qk_a, qk_b, q_regs[0], pk_a.x, pk_b.x, sc_a.x, sc_b.x);
        mma_packed_k_kb_pair<1>(qk_a, qk_b, q_regs[1], pk_a.x, pk_b.x, sc_a.x, sc_b.x);
        mma_packed_k_kb_pair<2>(qk_a, qk_b, q_regs[2], pk_a.y, pk_b.y, sc_a.y, sc_b.y);
        mma_packed_k_kb_pair<3>(qk_a, qk_b, q_regs[3], pk_a.y, pk_b.y, sc_a.y, sc_b.y);

        smem.s_qk[dw][0][nt_a][0][lane] = make_float2(qk_a[0], qk_a[1]);
        smem.s_qk[dw][0][nt_a][1][lane] = make_float2(qk_a[2], qk_a[3]);
        smem.s_qk[dw][0][nt_b][0][lane] = make_float2(qk_b[0], qk_b[1]);
        smem.s_qk[dw][0][nt_b][1][lane] = make_float2(qk_b[2], qk_b[3]);
      }
    }

    // Overlap V_i dequant -> s_v after qk regs are dead (unchanged).
    dequant_v_tile_to_smem<kLoadIters, true>(v_reg, tid, valid_mask, smem.s_v);

    __syncthreads();

    // Phase C: 1-pass deterministic s_qk reduce + online softmax (unchanged).
    const bool vh_lo = (h_lo < h_q);
    const bool vh_hi = (h_hi < h_q);
    float2 qk_lo[4];
    float2 qk_hi[4];
    float tile_max_lo = -INFINITY;
    float tile_max_hi = -INFINITY;
    #pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
      float2 s_lo = smem.s_qk[0][0][nt][0][lane];
      float2 s_hi = smem.s_qk[0][0][nt][1][lane];
      #pragma unroll
      for (int odw = 1; odw < kNumDWarps; ++odw) {
        const float2 o_lo = smem.s_qk[odw][0][nt][0][lane];
        const float2 o_hi = smem.s_qk[odw][0][nt][1][lane];
        s_lo.x += o_lo.x;
        s_lo.y += o_lo.y;
        s_hi.x += o_hi.x;
        s_hi.y += o_hi.y;
      }
      qk_lo[nt] = s_lo;
      qk_hi[nt] = s_hi;
      const int n0 = nt * 8 + t0 * 2;
      const bool vn0 = (valid_mask & (1u << n0)) != 0u;
      const bool vn1 = (valid_mask & (1u << (n0 + 1))) != 0u;
      if (vh_lo && vn0) tile_max_lo = fmaxf(tile_max_lo, s_lo.x * sm_scale_log2);
      if (vh_lo && vn1) tile_max_lo = fmaxf(tile_max_lo, s_lo.y * sm_scale_log2);
      if (vh_hi && vn0) tile_max_hi = fmaxf(tile_max_hi, s_hi.x * sm_scale_log2);
      if (vh_hi && vn1) tile_max_hi = fmaxf(tile_max_hi, s_hi.y * sm_scale_log2);
    }

    tile_max_lo = fmaxf(tile_max_lo, __shfl_xor_sync(0xFFFFFFFFu, tile_max_lo, 1));
    tile_max_lo = fmaxf(tile_max_lo, __shfl_xor_sync(0xFFFFFFFFu, tile_max_lo, 2));
    tile_max_hi = fmaxf(tile_max_hi, __shfl_xor_sync(0xFFFFFFFFu, tile_max_hi, 1));
    tile_max_hi = fmaxf(tile_max_hi, __shfl_xor_sync(0xFFFFFFFFu, tile_max_hi, 2));

    const float n_e_max_lo = fmaxf(e_max_lo, tile_max_lo);
    const float n_e_max_hi = fmaxf(e_max_hi, tile_max_hi);
    const float safe_max_lo = (n_e_max_lo == -INFINITY) ? 0.0f : n_e_max_lo;
    const float safe_max_hi = (n_e_max_hi == -INFINITY) ? 0.0f : n_e_max_hi;
    const float re_scale_lo = fast_exp2(e_max_lo - safe_max_lo);
    const float re_scale_hi = fast_exp2(e_max_hi - safe_max_hi);

    float tile_sum_lo = 0.0f;
    float tile_sum_hi = 0.0f;
    uint32_t p_bf16[2][4];
    #pragma unroll
    for (int nk = 0; nk < 2; ++nk) {
      const int nt0 = 2 * nk;
      const int nt1 = 2 * nk + 1;
      const float2 s0_lo = qk_lo[nt0];
      const float2 s0_hi = qk_hi[nt0];
      const float2 s1_lo = qk_lo[nt1];
      const float2 s1_hi = qk_hi[nt1];

      const int c0 = nt0 * 8 + t0 * 2;
      const int c1 = nt1 * 8 + t0 * 2;
      const bool v00 = (valid_mask & (1u << c0)) != 0u;
      const bool v01 = (valid_mask & (1u << (c0 + 1))) != 0u;
      const bool v10 = (valid_mask & (1u << c1)) != 0u;
      const bool v11 = (valid_mask & (1u << (c1 + 1))) != 0u;

      const float p00 = (vh_lo && v00) ? fast_exp2(fmaf(s0_lo.x, sm_scale_log2, -safe_max_lo)) : 0.0f;
      const float p01 = (vh_lo && v01) ? fast_exp2(fmaf(s0_lo.y, sm_scale_log2, -safe_max_lo)) : 0.0f;
      const float p10 = (vh_hi && v00) ? fast_exp2(fmaf(s0_hi.x, sm_scale_log2, -safe_max_hi)) : 0.0f;
      const float p11 = (vh_hi && v01) ? fast_exp2(fmaf(s0_hi.y, sm_scale_log2, -safe_max_hi)) : 0.0f;
      const float p20 = (vh_lo && v10) ? fast_exp2(fmaf(s1_lo.x, sm_scale_log2, -safe_max_lo)) : 0.0f;
      const float p21 = (vh_lo && v11) ? fast_exp2(fmaf(s1_lo.y, sm_scale_log2, -safe_max_lo)) : 0.0f;
      const float p30 = (vh_hi && v10) ? fast_exp2(fmaf(s1_hi.x, sm_scale_log2, -safe_max_hi)) : 0.0f;
      const float p31 = (vh_hi && v11) ? fast_exp2(fmaf(s1_hi.y, sm_scale_log2, -safe_max_hi)) : 0.0f;

      tile_sum_lo += (p00 + p01) + (p20 + p21);
      tile_sum_hi += (p10 + p11) + (p30 + p31);

      p_bf16[nk][0] = pack_f2_to_bf16x2_u32(p00, p01);
      p_bf16[nk][1] = pack_f2_to_bf16x2_u32(p10, p11);
      p_bf16[nk][2] = pack_f2_to_bf16x2_u32(p20, p21);
      p_bf16[nk][3] = pack_f2_to_bf16x2_u32(p30, p31);
    }

    tile_sum_lo += __shfl_xor_sync(0xFFFFFFFFu, tile_sum_lo, 1);
    tile_sum_lo += __shfl_xor_sync(0xFFFFFFFFu, tile_sum_lo, 2);
    tile_sum_hi += __shfl_xor_sync(0xFFFFFFFFu, tile_sum_hi, 1);
    tile_sum_hi += __shfl_xor_sync(0xFFFFFFFFu, tile_sum_hi, 2);

    e_sum_lo = fmaf(e_sum_lo, re_scale_lo, tile_sum_lo);
    e_sum_hi = fmaf(e_sum_hi, re_scale_hi, tile_sum_hi);
    e_max_lo = n_e_max_lo;
    e_max_hi = n_e_max_hi;

    #pragma unroll
    for (int dt = 0; dt < 8; ++dt) {
      acc[dt][0] *= re_scale_lo;
      acc[dt][1] *= re_scale_lo;
      acc[dt][2] *= re_scale_hi;
      acc[dt][3] *= re_scale_hi;
    }

    // Advance directly into start/valid_mask and overlap K_{i+1} + KV_{i+1} scales with PV_i.
    start += kBlockN;
    valid_mask = 0u;
    while (start < loop_end) {
      resolve_tile_indices<kBlockH>(
          idx_base, start, loop_end, seq_kv, lane, lane_idx, valid_mask);
      if (valid_mask != 0u) {
        break;
      }
      start += kBlockN;
    }
    if (start < loop_end) {
      prefetch_k_and_scales<kLoadIters>(
          kv_u8, stride_kv_token, tid, lane_idx, valid_mask, k_reg);
    }

    // PV_i: acc[16, 64] += P[16, 32] @ V[32, 64] via ldmatrix.x4.trans (unchanged).
    {
      const int m_id = lane >> 3;
      const int r_in = lane & 7;
      const int v_row_off = ((m_id & 1) * 8) + r_in;
      const int v_col_parity = m_id >> 1;
      #pragma unroll
      for (int nk = 0; nk < 2; ++nk) {
        const int n_base = nk * 16;
        #pragma unroll
        for (int dp = 0; dp < 4; ++dp) {
          const int c16 = ((2 * dp + v_col_parity) ^ r_in ^ half) * 8;
          uint32_t vb0, vb1, vb2, vb3;
          ldmatrix_x4_trans_b16(
              vb0, vb1, vb2, vb3, &smem.s_v[dw][n_base + v_row_off][c16]);
          mma_m16n8k16_bf16(
              acc[2 * dp][0], acc[2 * dp][1], acc[2 * dp][2], acc[2 * dp][3],
              p_bf16[nk][0], p_bf16[nk][1], p_bf16[nk][2], p_bf16[nk][3],
              vb0, vb1);
          mma_m16n8k16_bf16(
              acc[2 * dp + 1][0], acc[2 * dp + 1][1],
              acc[2 * dp + 1][2], acc[2 * dp + 1][3],
              p_bf16[nk][0], p_bf16[nk][1], p_bf16[nk][2], p_bf16[nk][3],
              vb2, vb3);
        }
      }
    }
  }

  // Epilogue: normalize and store out/lse (final) or mid_out/mid_lse (split) (unchanged).
  const bool has_valid_lo = (e_sum_lo > 0.0f);
  const bool has_valid_hi = (e_sum_hi > 0.0f);
  const float inv_lo = has_valid_lo ? (1.0f / e_sum_lo) : 0.0f;
  const float inv_hi = has_valid_hi ? (1.0f / e_sum_hi) : 0.0f;

  if constexpr (!kSplitK) {
    const bool out_aligned4 =
        ((reinterpret_cast<uintptr_t>(out) |
          (static_cast<uintptr_t>(stride_out_token) << 1) |
          (static_cast<uintptr_t>(stride_out_head) << 1)) & 3u) == 0u;
    __nv_bfloat16* o_lo =
        out + cur_q * stride_out_token + static_cast<int64_t>(h_lo) * stride_out_head;
    __nv_bfloat16* o_hi =
        out + cur_q * stride_out_token + static_cast<int64_t>(h_hi) * stride_out_head;
    #pragma unroll
    for (int dt = 0; dt < 8; ++dt) {
      const int d = dw * kDWarpDim + dt * 8 + t0 * 2;
      if (valid_h_lo) {
        const uint32_t packed = pack_f2_to_bf16x2_u32(
            has_valid_lo ? (acc[dt][0] * inv_lo) : 0.0f,
            has_valid_lo ? (acc[dt][1] * inv_lo) : 0.0f);
        store_bf16x2_safe(o_lo + d, packed, out_aligned4);
      }
      if (valid_h_hi) {
        const uint32_t packed = pack_f2_to_bf16x2_u32(
            has_valid_hi ? (acc[dt][2] * inv_hi) : 0.0f,
            has_valid_hi ? (acc[dt][3] * inv_hi) : 0.0f);
        store_bf16x2_safe(o_hi + d, packed, out_aligned4);
      }
    }
    if (lse != nullptr && dw == 0 && t0 == 0) {
      constexpr float kLoge2 = 0.69314718055994530942f;
      if (valid_h_lo) {
        const float val = has_valid_lo
            ? ((e_max_lo + log2f(e_sum_lo)) * kLoge2)
            : INFINITY;
        lse[cur_q * stride_lse_token + static_cast<int64_t>(h_lo) * stride_lse_head] = val;
      }
      if (valid_h_hi) {
        const float val = has_valid_hi
            ? ((e_max_hi + log2f(e_sum_hi)) * kLoge2)
            : INFINITY;
        lse[cur_q * stride_lse_token + static_cast<int64_t>(h_hi) * stride_lse_head] = val;
      }
    }
  } else {
    float* m_lo = mid_out
        + cur_q * stride_mid_token
        + static_cast<int64_t>(h_lo) * stride_mid_head
        + static_cast<int64_t>(split_id) * stride_mid_split;
    float* m_hi = mid_out
        + cur_q * stride_mid_token
        + static_cast<int64_t>(h_hi) * stride_mid_head
        + static_cast<int64_t>(split_id) * stride_mid_split;
    #pragma unroll
    for (int dt = 0; dt < 8; ++dt) {
      const int d = dw * kDWarpDim + dt * 8 + t0 * 2;
      if (valid_h_lo) {
        *reinterpret_cast<float2*>(m_lo + d) = make_float2(
            has_valid_lo ? (acc[dt][0] * inv_lo) : 0.0f,
            has_valid_lo ? (acc[dt][1] * inv_lo) : 0.0f);
      }
      if (valid_h_hi) {
        *reinterpret_cast<float2*>(m_hi + d) = make_float2(
            has_valid_hi ? (acc[dt][2] * inv_hi) : 0.0f,
            has_valid_hi ? (acc[dt][3] * inv_hi) : 0.0f);
      }
    }
    if (dw == 0 && t0 == 0) {
      constexpr float kLoge2 = 0.69314718055994530942f;
      if (valid_h_lo) {
        const float val = has_valid_lo
            ? ((e_max_lo + log2f(e_sum_lo)) * kLoge2)
            : -INFINITY;
        mid_lse[cur_q * stride_mlse_token
                + static_cast<int64_t>(h_lo) * stride_mlse_head
                + static_cast<int64_t>(split_id) * stride_mlse_split] = val;
      }
      if (valid_h_hi) {
        const float val = has_valid_hi
            ? ((e_max_hi + log2f(e_sum_hi)) * kLoge2)
            : -INFINITY;
        mid_lse[cur_q * stride_mlse_token
                + static_cast<int64_t>(h_hi) * stride_mlse_head
                + static_cast<int64_t>(split_id) * stride_mlse_split] = val;
      }
    }
  }
}

// ============================================================================
// Vectorized Warp-Per-Head Split-K Merge Kernel (up to kMaxSplits=32)
//   - 1 warp (32 lanes) merges one (cur_q, h) row of D=256 FP32 -> BF16.
//   - Each lane handles 8 contiguous elements (2 x float4 loads per split,
//     1 x uint4 BF16 store when 16B-aligned).
//   - 4 warps (128 threads) per CTA -> 4 heads/CTA.
// ============================================================================
__global__ void sparse_mqa_nvfp4_merge_kernel(
    const float* __restrict__ mid_out,
    const float* __restrict__ mid_lse,
    __nv_bfloat16* __restrict__ out,
    float* __restrict__ lse,
    int h_q,
    int num_splits,
    int64_t stride_mid_token,
    int64_t stride_mid_head,
    int64_t stride_mid_split,
    int64_t stride_mlse_token,
    int64_t stride_mlse_head,
    int64_t stride_mlse_split,
    int64_t stride_out_token,
    int64_t stride_out_head,
    int64_t stride_lse_token,
    int64_t stride_lse_head) {
  const int64_t cur_q = static_cast<int64_t>(blockIdx.x);
  const int warp_id = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int h = static_cast<int>(blockIdx.y) * 4 + warp_id;
  if (h >= h_q) {
    return;
  }

  const float* mlse_row = mid_lse
      + cur_q * stride_mlse_token
      + static_cast<int64_t>(h) * stride_mlse_head;
  const float my_lse = (lane < num_splits)
      ? __ldg(mlse_row + static_cast<int64_t>(lane) * stride_mlse_split)
      : -INFINITY;

  float g_max = my_lse;
  #pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    g_max = fmaxf(g_max, __shfl_xor_sync(0xFFFFFFFFu, g_max, offset));
  }
  const float safe_max = (g_max == -INFINITY) ? 0.0f : g_max;
  const float my_w = (lane < num_splits && my_lse > -INFINITY)
      ? expf(my_lse - safe_max)
      : 0.0f;

  float g_sum = my_w;
  #pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    g_sum += __shfl_xor_sync(0xFFFFFFFFu, g_sum, offset);
  }
  const bool has_valid = (g_sum > 0.0f);
  const float inv_sum = has_valid ? (1.0f / g_sum) : 0.0f;

  const int d_base = lane * 8;
  const float* mid_row = mid_out
      + cur_q * stride_mid_token
      + static_cast<int64_t>(h) * stride_mid_head
      + d_base;

  float4 a0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
  float4 a1 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);

  if (has_valid) {
    for (int s = 0; s < num_splits; ++s) {
      const float ws = __shfl_sync(0xFFFFFFFFu, my_w, s);
      if (ws > 0.0f) {
        const float* sp = mid_row + static_cast<int64_t>(s) * stride_mid_split;
        const float4 v0 = __ldg(reinterpret_cast<const float4*>(sp));
        const float4 v1 = __ldg(reinterpret_cast<const float4*>(sp + 4));
        a0.x = fmaf(ws, v0.x, a0.x);
        a0.y = fmaf(ws, v0.y, a0.y);
        a0.z = fmaf(ws, v0.z, a0.z);
        a0.w = fmaf(ws, v0.w, a0.w);
        a1.x = fmaf(ws, v1.x, a1.x);
        a1.y = fmaf(ws, v1.y, a1.y);
        a1.z = fmaf(ws, v1.z, a1.z);
        a1.w = fmaf(ws, v1.w, a1.w);
      }
    }
  }

  const uint32_t p0 = pack_f2_to_bf16x2_u32(a0.x * inv_sum, a0.y * inv_sum);
  const uint32_t p1 = pack_f2_to_bf16x2_u32(a0.z * inv_sum, a0.w * inv_sum);
  const uint32_t p2 = pack_f2_to_bf16x2_u32(a1.x * inv_sum, a1.y * inv_sum);
  const uint32_t p3 = pack_f2_to_bf16x2_u32(a1.z * inv_sum, a1.w * inv_sum);

  __nv_bfloat16* out_ptr = out
      + cur_q * stride_out_token
      + static_cast<int64_t>(h) * stride_out_head
      + d_base;
  const uintptr_t align_mask =
      reinterpret_cast<uintptr_t>(out) |
      (static_cast<uintptr_t>(stride_out_token) << 1) |
      (static_cast<uintptr_t>(stride_out_head) << 1);
  if ((align_mask & 15u) == 0u) {
    *reinterpret_cast<uint4*>(out_ptr) = make_uint4(p0, p1, p2, p3);
  } else {
    const bool aligned4 = (align_mask & 3u) == 0u;
    store_bf16x2_safe(out_ptr + 0, p0, aligned4);
    store_bf16x2_safe(out_ptr + 2, p1, aligned4);
    store_bf16x2_safe(out_ptr + 4, p2, aligned4);
    store_bf16x2_safe(out_ptr + 6, p3, aligned4);
  }

  if (lse != nullptr && lane == 0) {
    // Final empty sentinel is +inf (matches _sparse_mqa_merge_kernel).
    lse[cur_q * stride_lse_token + static_cast<int64_t>(h) * stride_lse_head] =
        has_valid ? (g_max + logf(g_sum)) : INFINITY;
  }
}

// ============================================================================
// Carveout configuration (safe with CUDA graphs: skips if stream capturing)
// ============================================================================
static void maybe_configure_max_smem_carveout(
    const void* kernel_fn, int dev, cudaStream_t stream,
    std::atomic<bool>& flag_slot) {
  if (flag_slot.load(std::memory_order_acquire)) {
    return;
  }
  cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
  if (cudaStreamIsCapturing(stream, &cap) != cudaSuccess ||
      cap != cudaStreamCaptureStatusNone) {
    return;
  }
  (void)dev;
  (void)cudaFuncSetAttribute(
      kernel_fn,
      cudaFuncAttributePreferredSharedMemoryCarveout,
      cudaSharedmemCarveoutMaxShared);
  flag_slot.store(true, std::memory_order_release);
}

static int get_device_sm_count(int dev) {
  static std::atomic<int> cached[16]{};
  if (dev >= 0 && dev < 16) {
    const int c = cached[dev].load(std::memory_order_acquire);
    if (c > 0) {
      return c;
    }
  }
  int sm_count = 170;
  cudaDeviceGetAttribute(&sm_count, cudaDevAttrMultiProcessorCount, dev);
  if (sm_count <= 0) {
    sm_count = 170;
  }
  if (dev >= 0 && dev < 16) {
    cached[dev].store(sm_count, std::memory_order_release);
  }
  return sm_count;
}

static int choose_num_splits(
    int64_t s_q, int num_head_groups, int topk, int sm_count) {
  const int64_t base_ctas = s_q * static_cast<int64_t>(num_head_groups);
  if (base_ctas <= 0 || topk <= 128) {
    return 1;
  }
  // Prefill saturates SMs natively; avoid split-K merge traffic.
  if (s_q >= 256 && base_ctas >= sm_count) {
    return 1;
  }
  int max_splits = 1;
  while (max_splits < 16 && (topk / (max_splits * 2)) >= 128) {
    max_splits *= 2;
  }
  // Target 1 wave of SM count to keep split-K merge lean (e.g. s_q=4 -> 16,
  // s_q=64 -> 4 [256 CTAs fits in one 2-CTA/SM wave of 340 slots], s_q>=256 -> 1).
  const int64_t target_ctas = static_cast<int64_t>(sm_count);
  int num_splits = 1;
  while (num_splits < max_splits &&
         base_ctas * num_splits < target_ctas &&
         (topk / num_splits) >= 256) {
    num_splits *= 2;
  }
  return num_splits;
}

static bool parse_env_bool_default_true(const char* name) {
  const char* env = std::getenv(name);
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

static bool use_smqa_fast_dequant() {
  return parse_env_bool_default_true("FLAN_ML5_SMQA_FAST_DEQUANT");
}

// Cached env gate for Astra #3 Packed-K H16 (3 CTAs/SM):
//   -1 = uninitialized (lazily read FLAN_ML5_SMQA_PACKED_K, default 1)
//    0 = disabled (falls back to unpacked 40 KiB H16 kernel, 2 CTAs/SM)
//    1 = prefill-only (num_splits == 1 -> packed-K 3 CTAs/SM; split-K decode stays unpacked)
//    2 = all H16 (both num_splits == 1 and split-K decode use packed-K 3 CTAs/SM)
static std::atomic<int> g_packed_k_mode{-1};

static int parse_packed_k_mode_env() {
  const char* env = std::getenv("FLAN_ML5_SMQA_PACKED_K");
  if (env == nullptr || env[0] == '\0') return 1;
  if (env[0] == '2' && env[1] == '\0') return 2;
  return parse_env_bool_default_true("FLAN_ML5_SMQA_PACKED_K") ? 1 : 0;
}

static int get_packed_k_mode() {
  int mode = g_packed_k_mode.load(std::memory_order_acquire);
  if (mode < 0) {
    mode = parse_packed_k_mode_env();
    g_packed_k_mode.store(mode, std::memory_order_release);
  }
  return mode;
}

static bool use_smqa_packed_k() {
  return get_packed_k_mode() != 0;
}

static int reload_smqa_env() {
  const int mode = parse_packed_k_mode_env();
  g_packed_k_mode.store(mode, std::memory_order_release);
  return mode;
}

static int set_packed_k_mode(int mode) {
  const int resolved = (mode < 0)
      ? parse_packed_k_mode_env()
      : ((mode >= 2) ? 2 : (mode != 0 ? 1 : 0));
  g_packed_k_mode.store(resolved, std::memory_order_release);
  return resolved;
}

template <bool kSplitK>
static void launch_smqa_packed_k_h16_kernel(
    dim3 grid,
    cudaStream_t stream,
    int dev,
    std::atomic<bool>& carveout_flag,
    const __nv_bfloat16* q_ptr,
    const uint8_t* kv_ptr,
    const int32_t* idx_ptr,
    const int32_t* valid_counts_ptr,
    __nv_bfloat16* out_ptr,
    float* lse_ptr,
    float* mid_out_ptr,
    float* mid_lse_ptr,
    int64_t seq_kv,
    int h_q,
    int topk,
    int num_splits,
    int64_t stride_q_token,
    int64_t stride_q_head,
    int64_t stride_kv_token,
    int64_t stride_indices_token,
    int64_t stride_vc,
    int64_t stride_out_token,
    int64_t stride_out_head,
    int64_t stride_lse_t,
    int64_t stride_lse_h,
    int64_t stride_mid_t,
    int64_t stride_mid_h,
    int64_t stride_mid_s,
    int64_t stride_mlse_t,
    int64_t stride_mlse_h,
    int64_t stride_mlse_s,
    float sm_scale_log2) {
  if (dev >= 0 && dev < 16) {
    maybe_configure_max_smem_carveout(
        reinterpret_cast<const void*>(
            sparse_mqa_nvfp4_packed_k_h16_kernel<kSplitK>),
        dev, stream, carveout_flag);
  }
  sparse_mqa_nvfp4_packed_k_h16_kernel<kSplitK><<<grid, 128, 0, stream>>>(
      q_ptr, kv_ptr, idx_ptr, valid_counts_ptr, out_ptr, lse_ptr,
      mid_out_ptr, mid_lse_ptr,
      seq_kv, h_q, topk, num_splits,
      stride_q_token, stride_q_head,
      stride_kv_token, stride_indices_token, stride_vc,
      stride_out_token, stride_out_head, stride_lse_t, stride_lse_h,
      stride_mid_t, stride_mid_h, stride_mid_s,
      stride_mlse_t, stride_mlse_h, stride_mlse_s,
      sm_scale_log2);
}

template <int kBlockH, bool kSplitK, bool kFastPath>
static void launch_smqa_kernel(
    dim3 grid,
    int threads,
    cudaStream_t stream,
    int dev,
    std::atomic<bool>& carveout_flag,
    const __nv_bfloat16* q_ptr,
    const uint8_t* kv_ptr,
    const int32_t* idx_ptr,
    const int32_t* valid_counts_ptr,
    __nv_bfloat16* out_ptr,
    float* lse_ptr,
    float* mid_out_ptr,
    float* mid_lse_ptr,
    int64_t seq_kv,
    int h_q,
    int topk,
    int num_splits,
    int64_t stride_q_token,
    int64_t stride_q_head,
    int64_t stride_kv_token,
    int64_t stride_indices_token,
    int64_t stride_vc,
    int64_t stride_out_token,
    int64_t stride_out_head,
    int64_t stride_lse_t,
    int64_t stride_lse_h,
    int64_t stride_mid_t,
    int64_t stride_mid_h,
    int64_t stride_mid_s,
    int64_t stride_mlse_t,
    int64_t stride_mlse_h,
    int64_t stride_mlse_s,
    float sm_scale_log2) {
  if (dev >= 0 && dev < 16) {
    maybe_configure_max_smem_carveout(
        reinterpret_cast<const void*>(
            sparse_mqa_nvfp4_kernel<kBlockH, kSplitK, kFastPath>),
        dev, stream, carveout_flag);
  }
  sparse_mqa_nvfp4_kernel<kBlockH, kSplitK, kFastPath><<<grid, threads, 0, stream>>>(
      q_ptr, kv_ptr, idx_ptr, valid_counts_ptr, out_ptr, lse_ptr,
      mid_out_ptr, mid_lse_ptr,
      seq_kv, h_q, topk, num_splits,
      stride_q_token, stride_q_head,
      stride_kv_token, stride_indices_token, stride_vc,
      stride_out_token, stride_out_head, stride_lse_t, stride_lse_h,
      stride_mid_t, stride_mid_h, stride_mid_s,
      stride_mlse_t, stride_mlse_h, stride_mlse_s,
      sm_scale_log2);
}

// ============================================================================
// PyBind11 entry point
// ============================================================================
void sparse_mqa_nvfp4_fwd(
    const torch::Tensor& q,
    const torch::Tensor& kv_cache_u8,
    const torch::Tensor& indices,
    double sm_scale,
    const c10::optional<torch::Tensor>& valid_counts,
    torch::Tensor& out,
    const c10::optional<torch::Tensor>& lse,
    int64_t num_splits_arg) {
  TORCH_CHECK(q.is_cuda(), "q must be a CUDA tensor");
  TORCH_CHECK(kv_cache_u8.is_cuda(), "kv_cache_u8 must be a CUDA tensor");
  TORCH_CHECK(indices.is_cuda(), "indices must be a CUDA tensor");
  TORCH_CHECK(out.is_cuda(), "out must be a CUDA tensor");

  TORCH_CHECK(q.dtype() == torch::kBFloat16, "q must be bfloat16");
  TORCH_CHECK(out.dtype() == torch::kBFloat16, "out must be bfloat16");
  TORCH_CHECK(kv_cache_u8.dtype() == torch::kUInt8, "kv_cache_u8 must be uint8");
  TORCH_CHECK(indices.dtype() == torch::kInt32, "indices must be int32");

  TORCH_CHECK(q.dim() == 3 && q.size(2) == kHeadDim,
              "q must have shape [s_q, H, 256]");
  const int64_t s_q = q.size(0);
  const int64_t h_q = q.size(1);
  TORCH_CHECK(h_q >= 1 && h_q <= kMaxHeads, "H must be in [1, 128]");
  TORCH_CHECK(q.stride(2) == 1, "q last dim must be contiguous");

  TORCH_CHECK(out.dim() == 3 && out.size(0) == s_q &&
                  out.size(1) == h_q && out.size(2) == kHeadDim,
              "out must have shape [s_q, H, 256]");
  TORCH_CHECK(out.stride(2) == 1, "out last dim must be contiguous");

  int64_t seq_kv = 0;
  if (kv_cache_u8.dim() == 3) {
    TORCH_CHECK(kv_cache_u8.size(1) == 1 && kv_cache_u8.size(2) == kRowBytes,
                "3D kv_cache_u8 must have shape [s_kv, 1, 288]");
    seq_kv = kv_cache_u8.size(0);
  } else if (kv_cache_u8.dim() == 2) {
    TORCH_CHECK(kv_cache_u8.size(1) == kRowBytes,
                "2D kv_cache_u8 must have shape [s_kv, 288]");
    seq_kv = kv_cache_u8.size(0);
  } else {
    TORCH_CHECK(false, "kv_cache_u8 must be 2D [s_kv, 288] or 3D [s_kv, 1, 288]");
  }
  TORCH_CHECK(kv_cache_u8.stride(-1) == 1,
              "kv_cache_u8 last dim must be contiguous");
  TORCH_CHECK((reinterpret_cast<uintptr_t>(kv_cache_u8.data_ptr()) & 15u) == 0u &&
                  (kv_cache_u8.stride(0) & 15) == 0,
              "kv_cache_u8 base ptr and stride(0) must be 16-byte aligned");

  int64_t topk = 0;
  if (indices.dim() == 3) {
    TORCH_CHECK(indices.size(0) == s_q && indices.size(1) == 1,
                "3D indices must have shape [s_q, 1, topk]");
    topk = indices.size(2);
  } else if (indices.dim() == 2) {
    TORCH_CHECK(indices.size(0) == s_q,
                "2D indices must have shape [s_q, topk]");
    topk = indices.size(1);
  } else {
    TORCH_CHECK(false, "indices must be 2D [s_q, topk] or 3D [s_q, 1, topk]");
  }
  TORCH_CHECK(indices.stride(-1) == 1, "indices last dim must be contiguous");
  TORCH_CHECK(topk >= 0 && topk <= std::numeric_limits<int>::max(),
              "topk out of int32 range");

  const int32_t* valid_counts_ptr = nullptr;
  int64_t stride_vc = 0;
  if (valid_counts.has_value() && valid_counts->defined()) {
    const auto& vc = *valid_counts;
    TORCH_CHECK(vc.is_cuda() && vc.dtype() == torch::kInt32,
                "valid_counts must be a CUDA int32 tensor");
    TORCH_CHECK(vc.dim() == 1 && vc.size(0) == s_q,
                "valid_counts must have shape [s_q]");
    valid_counts_ptr = vc.data_ptr<int32_t>();
    stride_vc = vc.stride(0);
  }

  float* lse_ptr = nullptr;
  int64_t stride_lse_t = 0;
  int64_t stride_lse_h = 0;
  if (lse.has_value() && lse->defined()) {
    const auto& lt = *lse;
    TORCH_CHECK(lt.is_cuda() && lt.dtype() == torch::kFloat32,
                "lse must be a CUDA float32 tensor");
    TORCH_CHECK(lt.dim() == 2 && lt.size(0) == s_q && lt.size(1) == h_q,
                "lse must have shape [s_q, H]");
    lse_ptr = lt.data_ptr<float>();
    stride_lse_t = lt.stride(0);
    stride_lse_h = lt.stride(1);
  }

  if (s_q == 0) {
    return;
  }

  const int dev = q.get_device();
  const c10::cuda::CUDAGuard guard(dev);
  cudaStream_t stream = c10::cuda::getCurrentCUDAStream(dev).stream();

  const int block_h = (h_q <= 16) ? 16 : 32;
  const int num_head_groups = static_cast<int>((h_q + block_h - 1) / block_h);
  const int sm_count = get_device_sm_count(dev);
  int num_splits = 1;
  if (topk <= 0) {
    num_splits = 1;
  } else if (num_splits_arg <= 0) {
    num_splits = choose_num_splits(s_q, num_head_groups, static_cast<int>(topk), sm_count);
  } else {
    num_splits = static_cast<int>(std::min<int64_t>(num_splits_arg, kMaxSplits));
    if (num_splits < 1) {
      num_splits = 1;
    }
  }

  const float sm_scale_log2 = static_cast<float>(sm_scale) * kLog2e;

  const auto* q_ptr = reinterpret_cast<const __nv_bfloat16*>(q.data_ptr<at::BFloat16>());
  const auto* kv_ptr = kv_cache_u8.data_ptr<uint8_t>();
  const auto* idx_ptr = indices.data_ptr<int32_t>();
  auto* out_ptr = reinterpret_cast<__nv_bfloat16*>(out.data_ptr<at::BFloat16>());

  static std::atomic<bool> carveout_set[16][10]{};
  const bool fast_path = use_smqa_fast_dequant();
  const int packed_k_mode = fast_path ? get_packed_k_mode() : 0;
  const bool packed_k_nosplit = packed_k_mode >= 1;
  const bool packed_k_split = packed_k_mode >= 2;
  const int dev_idx = (dev >= 0 && dev < 16) ? dev : 0;

  if (num_splits == 1) {
    dim3 grid(static_cast<unsigned>(s_q), static_cast<unsigned>(num_head_groups), 1u);
    if (block_h == 16) {
      if (packed_k_nosplit) {
        launch_smqa_packed_k_h16_kernel<false>(
            grid, stream, dev, carveout_set[dev_idx][8],
            q_ptr, kv_ptr, idx_ptr, valid_counts_ptr, out_ptr, lse_ptr,
            nullptr, nullptr, seq_kv, static_cast<int>(h_q), static_cast<int>(topk), 1,
            q.stride(0), q.stride(1), kv_cache_u8.stride(0), indices.stride(0), stride_vc,
            out.stride(0), out.stride(1), stride_lse_t, stride_lse_h,
            0, 0, 0, 0, 0, 0, sm_scale_log2);
      } else if (fast_path) {
        launch_smqa_kernel<16, false, true>(
            grid, 128, stream, dev, carveout_set[dev_idx][0],
            q_ptr, kv_ptr, idx_ptr, valid_counts_ptr, out_ptr, lse_ptr,
            nullptr, nullptr, seq_kv, static_cast<int>(h_q), static_cast<int>(topk), 1,
            q.stride(0), q.stride(1), kv_cache_u8.stride(0), indices.stride(0), stride_vc,
            out.stride(0), out.stride(1), stride_lse_t, stride_lse_h,
            0, 0, 0, 0, 0, 0, sm_scale_log2);
      } else {
        launch_smqa_kernel<16, false, false>(
            grid, 128, stream, dev, carveout_set[dev_idx][4],
            q_ptr, kv_ptr, idx_ptr, valid_counts_ptr, out_ptr, lse_ptr,
            nullptr, nullptr, seq_kv, static_cast<int>(h_q), static_cast<int>(topk), 1,
            q.stride(0), q.stride(1), kv_cache_u8.stride(0), indices.stride(0), stride_vc,
            out.stride(0), out.stride(1), stride_lse_t, stride_lse_h,
            0, 0, 0, 0, 0, 0, sm_scale_log2);
      }
    } else {
      if (fast_path) {
        launch_smqa_kernel<32, false, true>(
            grid, 256, stream, dev, carveout_set[dev_idx][1],
            q_ptr, kv_ptr, idx_ptr, valid_counts_ptr, out_ptr, lse_ptr,
            nullptr, nullptr, seq_kv, static_cast<int>(h_q), static_cast<int>(topk), 1,
            q.stride(0), q.stride(1), kv_cache_u8.stride(0), indices.stride(0), stride_vc,
            out.stride(0), out.stride(1), stride_lse_t, stride_lse_h,
            0, 0, 0, 0, 0, 0, sm_scale_log2);
      } else {
        launch_smqa_kernel<32, false, false>(
            grid, 256, stream, dev, carveout_set[dev_idx][5],
            q_ptr, kv_ptr, idx_ptr, valid_counts_ptr, out_ptr, lse_ptr,
            nullptr, nullptr, seq_kv, static_cast<int>(h_q), static_cast<int>(topk), 1,
            q.stride(0), q.stride(1), kv_cache_u8.stride(0), indices.stride(0), stride_vc,
            out.stride(0), out.stride(1), stride_lse_t, stride_lse_h,
            0, 0, 0, 0, 0, 0, sm_scale_log2);
      }
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return;
  }

  // Ephemeral workspace via PyTorch caching allocator (100% CUDA-graph &
  // Level-2 sleep/wake safe, zero persistent VRAM footprint).
  const auto opts_f32 = torch::TensorOptions().dtype(torch::kFloat32).device(q.device());
  auto mid_out = torch::empty({s_q, h_q, num_splits, kHeadDim}, opts_f32);
  auto mid_lse = torch::empty({s_q, h_q, num_splits}, opts_f32);

  dim3 split_grid(
      static_cast<unsigned>(s_q),
      static_cast<unsigned>(num_head_groups),
      static_cast<unsigned>(num_splits));
  if (block_h == 16) {
    if (packed_k_split) {
      launch_smqa_packed_k_h16_kernel<true>(
          split_grid, stream, dev, carveout_set[dev_idx][9],
          q_ptr, kv_ptr, idx_ptr, valid_counts_ptr, out_ptr, lse_ptr,
          mid_out.data_ptr<float>(), mid_lse.data_ptr<float>(),
          seq_kv, static_cast<int>(h_q), static_cast<int>(topk), num_splits,
          q.stride(0), q.stride(1), kv_cache_u8.stride(0), indices.stride(0), stride_vc,
          out.stride(0), out.stride(1), stride_lse_t, stride_lse_h,
          mid_out.stride(0), mid_out.stride(1), mid_out.stride(2),
          mid_lse.stride(0), mid_lse.stride(1), mid_lse.stride(2), sm_scale_log2);
    } else if (fast_path) {
      launch_smqa_kernel<16, true, true>(
          split_grid, 128, stream, dev, carveout_set[dev_idx][2],
          q_ptr, kv_ptr, idx_ptr, valid_counts_ptr, out_ptr, lse_ptr,
          mid_out.data_ptr<float>(), mid_lse.data_ptr<float>(),
          seq_kv, static_cast<int>(h_q), static_cast<int>(topk), num_splits,
          q.stride(0), q.stride(1), kv_cache_u8.stride(0), indices.stride(0), stride_vc,
          out.stride(0), out.stride(1), stride_lse_t, stride_lse_h,
          mid_out.stride(0), mid_out.stride(1), mid_out.stride(2),
          mid_lse.stride(0), mid_lse.stride(1), mid_lse.stride(2), sm_scale_log2);
    } else {
      launch_smqa_kernel<16, true, false>(
          split_grid, 128, stream, dev, carveout_set[dev_idx][6],
          q_ptr, kv_ptr, idx_ptr, valid_counts_ptr, out_ptr, lse_ptr,
          mid_out.data_ptr<float>(), mid_lse.data_ptr<float>(),
          seq_kv, static_cast<int>(h_q), static_cast<int>(topk), num_splits,
          q.stride(0), q.stride(1), kv_cache_u8.stride(0), indices.stride(0), stride_vc,
          out.stride(0), out.stride(1), stride_lse_t, stride_lse_h,
          mid_out.stride(0), mid_out.stride(1), mid_out.stride(2),
          mid_lse.stride(0), mid_lse.stride(1), mid_lse.stride(2), sm_scale_log2);
    }
  } else {
    if (fast_path) {
      launch_smqa_kernel<32, true, true>(
          split_grid, 256, stream, dev, carveout_set[dev_idx][3],
          q_ptr, kv_ptr, idx_ptr, valid_counts_ptr, out_ptr, lse_ptr,
          mid_out.data_ptr<float>(), mid_lse.data_ptr<float>(),
          seq_kv, static_cast<int>(h_q), static_cast<int>(topk), num_splits,
          q.stride(0), q.stride(1), kv_cache_u8.stride(0), indices.stride(0), stride_vc,
          out.stride(0), out.stride(1), stride_lse_t, stride_lse_h,
          mid_out.stride(0), mid_out.stride(1), mid_out.stride(2),
          mid_lse.stride(0), mid_lse.stride(1), mid_lse.stride(2), sm_scale_log2);
    } else {
      launch_smqa_kernel<32, true, false>(
          split_grid, 256, stream, dev, carveout_set[dev_idx][7],
          q_ptr, kv_ptr, idx_ptr, valid_counts_ptr, out_ptr, lse_ptr,
          mid_out.data_ptr<float>(), mid_lse.data_ptr<float>(),
          seq_kv, static_cast<int>(h_q), static_cast<int>(topk), num_splits,
          q.stride(0), q.stride(1), kv_cache_u8.stride(0), indices.stride(0), stride_vc,
          out.stride(0), out.stride(1), stride_lse_t, stride_lse_h,
          mid_out.stride(0), mid_out.stride(1), mid_out.stride(2),
          mid_lse.stride(0), mid_lse.stride(1), mid_lse.stride(2), sm_scale_log2);
    }
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();

  dim3 merge_grid(
      static_cast<unsigned>(s_q),
      static_cast<unsigned>((h_q + 3) / 4),
      1u);
  sparse_mqa_nvfp4_merge_kernel<<<merge_grid, 128, 0, stream>>>(
      mid_out.data_ptr<float>(),
      mid_lse.data_ptr<float>(),
      out_ptr,
      lse_ptr,
      static_cast<int>(h_q),
      num_splits,
      mid_out.stride(0),
      mid_out.stride(1),
      mid_out.stride(2),
      mid_lse.stride(0),
      mid_lse.stride(1),
      mid_lse.stride(2),
      out.stride(0),
      out.stride(1),
      stride_lse_t,
      stride_lse_h);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

// Reports the active SM120a (sm_120a) compile-time BF16 dequant path matching
// FLAN_SMQA_HAS_BF16_FP4_PTX plus runtime Astra #3 Packed-K H16 dispatch mode.
static std::string dequant_backend_info() {
#if defined(__CUDACC_VER_MAJOR__) && \
    (__CUDACC_VER_MAJOR__ > 13 ||    \
     (__CUDACC_VER_MAJOR__ == 13 && __CUDACC_VER_MINOR__ >= 2))
  const std::string base = "ptx92_bf16";
#else
  const std::string base = "sm120_bitrepack_bf16";
#endif
  const int pk_mode = use_smqa_fast_dequant() ? get_packed_k_mode() : 0;
  return base + (pk_mode >= 2 ? "+packed_k_h16_all(3cta)"
                               : (pk_mode == 1 ? "+packed_k_h16_pf(3cta)"
                                               : "+unpacked_k_h16(2cta)"));
}

// Queries runtime CUDA driver attributes + active CTAs/SM for H=16 unpacked vs
// packed-K kernels after configuring max shared memory carveout.
static py::dict packed_k_occupancy_info() {
  int dev = 0;
  C10_CUDA_CHECK(cudaGetDevice(&dev));
  int sm_count = 0;
  int max_smem_per_sm = 0;
  cudaDeviceGetAttribute(&sm_count, cudaDevAttrMultiProcessorCount, dev);
  cudaDeviceGetAttribute(&max_smem_per_sm, cudaDevAttrMaxSharedMemoryPerMultiprocessor, dev);

  auto query_fn = [](const void* fn, int threads) -> py::dict {
    (void)cudaFuncSetAttribute(
        fn,
        cudaFuncAttributePreferredSharedMemoryCarveout,
        cudaSharedmemCarveoutMaxShared);
    cudaFuncAttributes attr{};
    C10_CUDA_CHECK(cudaFuncGetAttributes(&attr, fn));
    int active_blocks = 0;
    C10_CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(
        &active_blocks, fn, threads, 0));
    py::dict d;
    d["regs"] = static_cast<int>(attr.numRegs);
    d["smem_bytes"] = static_cast<int>(attr.sharedSizeBytes);
    d["local_bytes"] = static_cast<int>(attr.localSizeBytes);
    d["max_active_blocks_per_sm"] = active_blocks;
    d["active_warps_per_sm"] = active_blocks * (threads / 32);
    return d;
  };

  py::dict out;
  out["sm_count"] = sm_count;
  out["max_smem_per_sm"] = max_smem_per_sm;
  out["packed_k_mode"] = get_packed_k_mode();
  out["h16_unpacked_nosplit"] = query_fn(
      reinterpret_cast<const void*>(sparse_mqa_nvfp4_kernel<16, false, true>), 128);
  out["h16_packed_nosplit"] = query_fn(
      reinterpret_cast<const void*>(sparse_mqa_nvfp4_packed_k_h16_kernel<false>), 128);
  out["h16_unpacked_split"] = query_fn(
      reinterpret_cast<const void*>(sparse_mqa_nvfp4_kernel<16, true, true>), 128);
  out["h16_packed_split"] = query_fn(
      reinterpret_cast<const void*>(sparse_mqa_nvfp4_packed_k_h16_kernel<true>), 128);
  return out;
}

}  // namespace flan_sparse_mqa_nvfp4

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def(
      "sparse_mqa_nvfp4_fwd",
      &flan_sparse_mqa_nvfp4::sparse_mqa_nvfp4_fwd,
      "SM120 native NVFP4 sparse MQA forward (288B rows, HEAD_DIM=256)",
      py::arg("q"),
      py::arg("kv_cache_u8"),
      py::arg("indices"),
      py::arg("sm_scale"),
      py::arg("valid_counts"),
      py::arg("out"),
      py::arg("lse"),
      py::arg("num_splits") = 0);
  m.def(
      "dequant_backend_info",
      &flan_sparse_mqa_nvfp4::dequant_backend_info,
      "Returns active SM120 NVFP4 BF16 dequant path and packed-K H16 dispatch mode");
  m.def(
      "reload_smqa_env",
      &flan_sparse_mqa_nvfp4::reload_smqa_env,
      "Reloads cached FLAN_ML5_SMQA_PACKED_K env flag and returns resolved mode (0 or 1)");
  m.def(
      "set_packed_k_mode",
      &flan_sparse_mqa_nvfp4::set_packed_k_mode,
      "Sets cached Astra #3 Packed-K H16 mode (0=off, 1=on, <0=reload from env)",
      py::arg("mode"));
  m.def(
      "get_packed_k_mode",
      &flan_sparse_mqa_nvfp4::get_packed_k_mode,
      "Returns active cached Astra #3 Packed-K H16 mode (0 or 1)");
  m.def(
      "packed_k_occupancy_info",
      &flan_sparse_mqa_nvfp4::packed_k_occupancy_info,
      "Queries CUDA driver regs, SMEM, local bytes, and active CTAs/SM for H=16 unpacked vs packed-K kernels");
}
