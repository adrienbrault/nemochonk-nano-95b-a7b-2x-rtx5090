// SPDX-License-Identifier: Apache-2.0
// SM120 (RTX 5090, sm_120a) FITQ 2.0 mixed-code (fq2p5/fq3/fq3p5/fq4) fused non-gated
// Decode MoE v3 kernels for Mistral 5 NemoChonk-Nano-95B-A7B.
//
// Eliminates all 5 verified Wave B3 bottlenecks in fitq2_ml5_moe_v2.cu + Wave B5 v3.1
// + Wave B12 single-kernel persistent fused W1+act+W2 decode upgrades:
//   1. W2 34.8 KiB SMEM occupancy cliff (2 CTAs/SM -> 4-6 CTAs/SM) + 4-stage 1-barrier K-loop:
//        - Path A (TILE_M=16 TC): 4-stage cp.async K_STAGE=64 BF16 SMEM = 10.0 KiB (10,240 B)
//          with power-of-2 ring indexing (ks & 3), 3 stages in flight, and 1 __syncthreads()
//          per stage (+ 1 epilogue drain barrier) (total CTA SMEM: ~10.3-11.9 KiB -> 4-8 CTAs/SM).
//        - Path B (Small-M SIMT): K-staged BF16 SMEM (512 BF16/stage for W2, <=1024 for W1)
//          with aliased sy -> W2 SMEM <= 4.0 KiB, W1 SMEM <= 6.0 KiB (H=768).
//   2. FP32 mid_rot / x_rot bandwidth bloat:
//        - Both x_rot and mid_rot stored in BF16 (with exact FP32 sum_x / mid_sum over
//          BF16-rounded values, matching fitq2_ml5_prefill_tc.cu), halving HBM/L2 traffic.
//   3. SIMT fmaf + kT<=4 hot-expert weight re-reads:
//        - Path A uses zero-transpose K-bijection swap-AB mma.sync.m16n8k16 (BF16->FP32)
//          with TILE_M=16 (n_m8 in {1, 2}, uniform early-skip for <=8 tokens), processing up
//          to 16 tokens per weight load/decode with only 8 accumulator regs (0 spills!).
//   4. W2 atomicAdd contention on out_f32[M, H]:
//        - Supports both no_atomic_w2=0 (L2 FP32 atomicAdd + float4->bf162 cast, OR Wave B13
//          direct FP32 output fast-path when out.dtype==float32, skipping out_buf scratch
//          allocation and fp32_to_bf16_vec4_kernel completely) and no_atomic_w2=1 (lock-free
//          contiguous FP32 partial[k_splits, R, H] + deterministic reduce_topk_to_bf16_kernel,
//          skipping out_f32 zeroing and atomicAdd completely).
//   5. W1->W2 grid barrier & cold W2 HBM latency (Wave B12, inspired by sparkinfer-glmrt):
//        - Single-kernel persistent fused W1+act+W2 decode (FLAN_ML5_FITQ2_V3_FUSED_PERSIST=1):
//          deterministic monotonic w1_cursor drained strictly before w2_cursor (deadlock-free
//          for any grid >= 1 and any Green Context SM count), per-(tile, k_split) readiness
//          counters (zeroed in stage0, zero extra memset), cold W2 weight prefetch into regs/L2
//          overlapping W1+act before acq_rel polling, unified W1/W2 4-stage TC K-loop (0/0/0
//          ptxas spills), and CUDA PDL (FLAN_ML5_FITQ2_V3_PDL=1) across stage0 -> fused -> cast.

#include <cuda.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <torch/extension.h>
#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <mutex>
#include <type_traits>

namespace flan_fitq2_v3 {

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

static_assert(Fq2Spec<kFq2p5>::kW == ((kFq2p5 + 2) << 2), "kFq2p5 kW formula mismatch");
static_assert(Fq2Spec<kFq3>::kW   == ((kFq3   + 2) << 2), "kFq3 kW formula mismatch");
static_assert(Fq2Spec<kFq3p5>::kW == ((kFq3p5 + 2) << 2), "kFq3p5 kW formula mismatch");
static_assert(Fq2Spec<kFq4>::kW   == ((kFq4   + 2) << 2), "kFq4 kW formula mismatch");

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
// packs 8 small lane/shift indices into 2 uint32s to fit 4-tile prefetch at 64 regs / 0 spills).
// Lane `lane = (gid << 2) | tid4` decodes:
//   w_lo bytes [0..3] = W[gid,     tid4*4 + {0,1,2,3}]  (uint8 in [0, 57])
//   w_hi bytes [0..3] = W[gid + 8, tid4*4 + {0,1,2,3}]  (uint8 in [0, 57])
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

  __device__ __forceinline__ LaneTileAddr(uint32_t pcw, uint32_t psh, int lane)
      : pack_cw(pcw),
        pack_sh(psh),
        K0(k0_for_phase(lane & 3)),
        K1((S::kMode == 2) ? k1_for_phase(lane & 3) : 0u) {}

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

// Compute LaneTileAddr's packed shuffle/shift descriptors dynamically from runtime `code`
// (kFq2p5=3, kFq3=4, kFq3p5=5, kFq4=6) so persistent while(true) LICM cannot hoist 4 separate
// code tables (8 regs) simultaneously across the K-loop.
__device__ __forceinline__ void make_lane_tile_addr_packed(
    int code, int lane, uint32_t& pack_cw, uint32_t& pack_sh) {
  const uint32_t c_idx = static_cast<uint32_t>(code - kFq2p5) & 3u;
  // kWc: {3: 20 (0x14), 4: 16 (0x10), 5: 12 (0x0C), 6: 16 (0x10)}; kSc == kWc >> 1 for all 4.
  // kL:  {3: 32 (0x20), 4: 32 (0x20), 5: 24 (0x18), 6: 32 (0x20)}.
  const uint32_t wc = (0x100C1014u >> (c_idx << 3)) & 0xFFu;
  const uint32_t kL = (0x20182020u >> (c_idx << 3)) & 0xFFu;
  const uint32_t half_wc = wc >> 1;
  int b0 = (lane + 1) * static_cast<int>(half_wc) - static_cast<int>(kL);
  if (b0 < 0) b0 += static_cast<int>(wc << 5);
  const uint32_t w0 = static_cast<uint32_t>(b0 >> 5);
  const uint32_t w1 = (w0 + 1u < wc) ? (w0 + 1u) : 0u;
  const uint32_t w0h = (w0 + half_wc < wc) ? (w0 + half_wc) : (w0 - half_wc);
  const uint32_t w1h = (w1 + half_wc < wc) ? (w1 + half_wc) : (w1 - half_wc);
  pack_cw = w0 | (w1 << 8) | (w0h << 16) | (w1h << 24);

  const uint32_t c_sh = static_cast<uint32_t>(b0 & 31);
  uint32_t fw_lo = 0u, fw_hi = 0u, f_rot = 0u;
  if (c_idx == 1u) {
    fw_lo = wc + static_cast<uint32_t>(lane >> 3);
    fw_hi = fw_lo + 4u;
    f_rot = static_cast<uint32_t>((3 - (lane & 7)) & 31);
  } else if (c_idx >= 2u) {
    fw_lo = wc + static_cast<uint32_t>(lane >> 2);
    fw_hi = fw_lo + 8u;
    f_rot = static_cast<uint32_t>((2 - 2 * (lane & 3)) & 31);
  }
  pack_sh = c_sh | (fw_lo << 8) | (fw_hi << 16) | (f_rot << 24);
}

// Zero-instruction compiler barrier preventing LLVM LICM from hoisting thread-indexed
// prologue/epilogue address offsets above a persistent while(true) loop across the K-loop.
__device__ __forceinline__ int no_licm_i32(int v) {
  asm volatile("" : "+r"(v));
  return v;
}

// Streaming L2 evict-first weight load (grouped) vs L2-cached read-only load (ungrouped).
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

// Exact uint8x4 (values in [0, 127]) -> two packed __nv_bfloat162 registers (4 ops total).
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

__device__ __forceinline__ int32_t atomic_add_relaxed_gpu_i32(int32_t* ptr, int32_t val) {
  int32_t old;
  asm volatile(
      "atom.relaxed.gpu.global.add.s32 %0, [%1], %2;\n"
      : "=r"(old)
      : "l"(ptr), "r"(val)
      : "memory");
  return old;
}

__device__ __forceinline__ int32_t atomic_add_acq_rel_gpu_i32(int32_t* ptr, int32_t val) {
  int32_t old;
  asm volatile(
      "atom.acq_rel.gpu.global.add.s32 %0, [%1], %2;\n"
      : "=r"(old)
      : "l"(ptr), "r"(val)
      : "memory");
  return old;
}

__device__ __forceinline__ int32_t ld_global_acquire_gpu_i32(const int32_t* ptr) {
  int32_t v;
  asm volatile(
      "ld.acquire.gpu.global.b32 %0, [%1];\n"
      : "=r"(v)
      : "l"(ptr)
      : "memory");
  return v;
}

__device__ __forceinline__ int32_t ld_global_relaxed_gpu_i32(const int32_t* ptr) {
  int32_t v;
  asm volatile(
      "ld.relaxed.gpu.global.b32 %0, [%1];\n"
      : "=r"(v)
      : "l"(ptr)
      : "memory");
  return v;
}

__device__ __forceinline__ float ld_global_cg_f32(const float* ptr) {
  float v;
  asm volatile(
      "ld.global.cg.f32 %0, [%1];\n"
      : "=f"(v)
      : "l"(ptr)
      : "memory");
  return v;
}

__device__ __forceinline__ void fence_acq_rel_gpu() {
  asm volatile("fence.acq_rel.gpu;\n" ::: "memory");
}

__device__ __forceinline__ void prefetch_global_l2(const void* ptr) {
  asm volatile("prefetch.global.L2 [%0];\n" :: "l"(ptr));
}

__device__ __forceinline__ void nanosleep_64() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
  __nanosleep(64);
#endif
}

__device__ __forceinline__ void pdl_wait() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
  asm volatile("griddepcontrol.wait;\n" ::: "memory");
#endif
}

__device__ __forceinline__ void pdl_launch_dependents() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
  asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory");
#endif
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

// Helper: store FP32 SMEM [0..H) -> BF16 dst[0..H) and write exact FP32 sum of BF16 values.
__device__ __forceinline__ void store_bf16_and_sum(
    const float* __restrict__ sx,
    __nv_bfloat16* __restrict__ dst_bf16,
    float* __restrict__ dst_sum,
    int H, int tid, int warp, int lane) {
  const int h4 = H >> 2;
  uint2* dst4 = reinterpret_cast<uint2*>(dst_bf16);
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
    if (lane == 0) *dst_sum = s;
  }
}

// ============================================================================
// Shared Stage C Kernels (output cast OR lock-free topk/split-K reduction)
// ============================================================================
__global__ void fp32_to_bf16_vec4_kernel(
    const float* __restrict__ src,
    __nv_bfloat16* __restrict__ dst,
    int H,
    bool use_pdl) {
  const int m = blockIdx.x;
  const int h4 = H >> 2;
  const float4* s4 = reinterpret_cast<const float4*>(src + static_cast<int64_t>(m) * H);
  uint2* d4 = reinterpret_cast<uint2*>(dst + static_cast<int64_t>(m) * H);
  if (use_pdl) pdl_wait();
  for (int i = threadIdx.x; i < h4; i += blockDim.x) {
    const float4 v = s4[i];
    const __nv_bfloat162 b0 = __floats2bfloat162_rn(v.x, v.y);
    const __nv_bfloat162 b1 = __floats2bfloat162_rn(v.z, v.w);
    uint2 packed;
    packed.x = *reinterpret_cast<const uint32_t*>(&b0);
    packed.y = *reinterpret_cast<const uint32_t*>(&b1);
    d4[i] = packed;
  }
  if (use_pdl) pdl_launch_dependents();
}

// Deterministic lock-free reduction from partial[k_splits, R, H] FP32 -> out[M, H] BF16.
// Grid: (H / 128, M), Block: 128 (1 thread per output channel in the 128-element tile).
__global__ void reduce_topk_to_bf16_kernel(
    const float* __restrict__ partial,       // [k_splits, R, H]
    const int32_t* __restrict__ topk_ids,    // [M, topk]
    __nv_bfloat16* __restrict__ out,         // [M, H]
    int topk, int R, int H, int E, int k_splits,
    bool use_pdl) {
  const int tok = blockIdx.y;
  const int n = (blockIdx.x << 7) + threadIdx.x;
  const int32_t* ids_row = topk_ids + static_cast<int64_t>(tok) * topk;
  if (use_pdl) pdl_wait();

  float acc = 0.0f;
  if (k_splits == 1) {
    for (int s = 0; s < topk; ++s) {
      const int32_t e = ids_row[s];
      if (e >= 0 && e < E) {
        const int64_t orig_slot = static_cast<int64_t>(tok) * topk + s;
        acc += partial[orig_slot * H + n];
      }
    }
  } else {
    for (int s = 0; s < topk; ++s) {
      const int32_t e = ids_row[s];
      if (e >= 0 && e < E) {
        const int64_t orig_slot = static_cast<int64_t>(tok) * topk + s;
        for (int ks = 0; ks < k_splits; ++ks) {
          acc += partial[(static_cast<int64_t>(ks) * R + orig_slot) * H + n];
        }
      }
    }
  }
  out[static_cast<int64_t>(tok) * H + n] = __float2bfloat16(acc);
  if (use_pdl) pdl_launch_dependents();
}

// ============================================================================
// PATH A: TILE_M = 16 Persistent Decode Tensor-Core Pipeline (M >= tc_min_m)
// ============================================================================
struct alignas(16) DecodeTile {
  int32_t expert;
  int32_t m_start;
  int32_t m_len;
  int32_t pad;
};

static constexpr int kTcTileM = 16;
static constexpr int kTcStrideK = 80;                    // 80 BF16 = 160 B -> 0 bank conflicts
static constexpr int kTcStageElems = kTcTileM * kTcStrideK;  // 1280 BF16 = 2560 B (2.5 KiB/stage)
static constexpr int kTcNumStages = 4;                   // 4-stage cp.async ring: 10240 B (10.0 KiB)
static constexpr int kTcEpiStride = 132;                 // 132 FP32 -> 16*132*4 = 8448 B (1-barrier batched epi)
static constexpr size_t kTcDynSmemBytes =
    (static_cast<size_t>(kTcNumStages) * kTcStageElems * sizeof(__nv_bfloat16) >=
     static_cast<size_t>(kTcTileM) * kTcEpiStride * sizeof(float))
        ? (static_cast<size_t>(kTcNumStages) * kTcStageElems * sizeof(__nv_bfloat16))
        : (static_cast<size_t>(kTcTileM) * kTcEpiStride * sizeof(float));

// Stage A (Path A): zero out_f32 (if atomic mode) + 1D x pre-rotation -> BF16 +
// GPU-only routing & TILE_M=16 worklist + reset persistent work counters & act_ready.
// Grid: (M + 1), Block: 256
__global__ void fitq2_v3_tc_stage0_kernel(
    const __nv_bfloat16* __restrict__ x,          // [M, H]
    const __half* __restrict__ w1_suh,            // [H] if 1D shared, else nullptr
    __nv_bfloat16* __restrict__ x_rot,            // [M, H] if 1D shared, else nullptr
    float* __restrict__ sum_x,                    // [M] if 1D shared, else nullptr
    float* __restrict__ out_f32,                  // [M, H] if atomic W2, else nullptr
    const int32_t* __restrict__ topk_ids,         // [R]
    const float* __restrict__ topk_weights,       // [R]
    int32_t* __restrict__ sorted_tok_ids,         // [R]
    int32_t* __restrict__ sorted_orig_slot,       // [R] if no_atomic_w2, else nullptr
    float* __restrict__ sorted_weights,           // [R]
    int32_t* __restrict__ sorted_expert,          // [R] if 2D w1_suh, else nullptr
    DecodeTile* __restrict__ tiles,               // [max_tiles]
    int32_t* __restrict__ num_tiles,              // [1]
    int32_t* __restrict__ total_valid,            // [1]
    int32_t* __restrict__ work_ctrs,              // [2]: [0]=W1, [1]=W2
    int32_t* __restrict__ act_ready,              // [max_tiles * k_splits] if fused_persist, else nullptr
    int M, int H, int topk, int R, int E, int k_splits,
    bool use_pdl) {
  const int bid = blockIdx.x;
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;

  extern __shared__ uint8_t raw_smem[];

  if (use_pdl) pdl_wait();

  if (bid < M) {
    if (out_f32 != nullptr) {
      float4* out4 = reinterpret_cast<float4*>(out_f32 + static_cast<int64_t>(bid) * H);
      const int h4 = H >> 2;
      const float4 z4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
      for (int i = tid; i < h4; i += blockDim.x) {
        out4[i] = z4;
      }
    }
    if (w1_suh != nullptr) {
      float* sx = reinterpret_cast<float*>(raw_smem);
      const __nv_bfloat16* x_row = x + static_cast<int64_t>(bid) * H;
      for (int i = tid; i < H; i += blockDim.x) {
        sx[i] = __bfloat162float(x_row[i]) * __half2float(__ldg(w1_suh + i));
      }
      hadamard128_smem_inplace(sx, H);
      store_bf16_and_sum(
          sx, x_rot + static_cast<int64_t>(bid) * H, sum_x + bid, H, tid, warp, lane);
    }
    if (use_pdl) pdl_launch_dependents();
    return;
  }

  // Block M: E-bin SMEM expert histogram -> exclusive scan -> scatter ->
  // heavy-first DecodeTile worklist (m_len > 8 before m_len <= 8)
  int32_t* s_counts    = reinterpret_cast<int32_t*>(raw_smem);
  int32_t* s_cursor    = s_counts + E;
  int32_t* s_heavy_off = s_cursor + E;
  int32_t* s_light_off = s_heavy_off + E;

  for (int e = tid; e < E; e += blockDim.x) {
    s_counts[e] = 0;
  }
  __syncthreads();

  for (int i = tid; i < R; i += blockDim.x) {
    const int32_t e = topk_ids[i];
    if (e >= 0 && e < E) {
      atomicAdd(&s_counts[e], 1);
    }
  }
  __syncthreads();

  __shared__ int32_t warp_tot_a[8];
  __shared__ int32_t warp_tot_h[8];
  __shared__ int32_t warp_tot_l[8];
  __shared__ int32_t chunk_sum_a;
  __shared__ int32_t chunk_sum_h;
  __shared__ int32_t chunk_sum_l;

  int32_t running_a = 0;
  int32_t running_h = 0;
  int32_t running_l = 0;
  for (int base_e = 0; base_e < E; base_e += 256) {
    const int e = base_e + tid;
    const int32_t v_a = (e < E) ? s_counts[e] : 0;
    const int32_t v_t = (v_a + kTcTileM - 1) >> 4;
    const int32_t v_h = (v_a + 7) >> 4;   // #tiles with m_len > 8 (n_m8 == 2)
    const int32_t v_l = v_t - v_h;        // #tiles with 1 <= m_len <= 8 (0 or 1 per expert)

    int32_t inc_a = v_a;
    int32_t inc_h = v_h;
    int32_t inc_l = v_l;
    #pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
      const int32_t na = __shfl_up_sync(0xFFFFFFFFu, inc_a, off);
      const int32_t nh = __shfl_up_sync(0xFFFFFFFFu, inc_h, off);
      const int32_t nl = __shfl_up_sync(0xFFFFFFFFu, inc_l, off);
      if (lane >= off) {
        inc_a += na;
        inc_h += nh;
        inc_l += nl;
      }
    }
    if (lane == 31) {
      warp_tot_a[warp] = inc_a;
      warp_tot_h[warp] = inc_h;
      warp_tot_l[warp] = inc_l;
    }
    __syncthreads();

    if (warp == 0) {
      int32_t wa = (lane < 8) ? warp_tot_a[lane] : 0;
      int32_t wh = (lane < 8) ? warp_tot_h[lane] : 0;
      int32_t wl = (lane < 8) ? warp_tot_l[lane] : 0;
      const int32_t wa0 = wa;
      const int32_t wh0 = wh;
      const int32_t wl0 = wl;
      #pragma unroll
      for (int off = 1; off < 8; off <<= 1) {
        const int32_t na = __shfl_up_sync(0xFFFFFFFFu, wa, off);
        const int32_t nh = __shfl_up_sync(0xFFFFFFFFu, wh, off);
        const int32_t nl = __shfl_up_sync(0xFFFFFFFFu, wl, off);
        if (lane >= off) {
          wa += na;
          wh += nh;
          wl += nl;
        }
      }
      if (lane < 8) {
        warp_tot_a[lane] = wa - wa0;
        warp_tot_h[lane] = wh - wh0;
        warp_tot_l[lane] = wl - wl0;
      }
      if (lane == 7) {
        chunk_sum_a = wa;
        chunk_sum_h = wh;
        chunk_sum_l = wl;
      }
    }
    __syncthreads();

    if (e < E) {
      s_cursor[e]    = running_a + warp_tot_a[warp] + (inc_a - v_a);
      s_heavy_off[e] = running_h + warp_tot_h[warp] + (inc_h - v_h);
      s_light_off[e] = running_l + warp_tot_l[warp] + (inc_l - v_l);
    }
    running_a += chunk_sum_a;
    running_h += chunk_sum_h;
    running_l += chunk_sum_l;
    __syncthreads();
  }

  const int32_t nt_total = running_h + running_l;
  if (tid == 0) {
    *num_tiles = nt_total;
    *total_valid = running_a;
    work_ctrs[0] = 0;
    work_ctrs[1] = 0;
  }
  if (act_ready != nullptr) {
    const int32_t total_ready = nt_total * k_splits;
    for (int i = tid; i < total_ready; i += blockDim.x) {
      act_ready[i] = 0;
    }
  }

  // Scatter valid assignments into compacted expert-grouped buffers
  for (int i = tid; i < R; i += blockDim.x) {
    const int32_t e = topk_ids[i];
    if (e >= 0 && e < E) {
      const int32_t pos = atomicAdd(&s_cursor[e], 1);
      sorted_tok_ids[pos] = i / topk;
      sorted_weights[pos] = topk_weights[i];
      if (sorted_orig_slot != nullptr) {
        sorted_orig_slot[pos] = i;
      }
      if (sorted_expert != nullptr) {
        sorted_expert[pos] = e;
      }
    }
  }
  __syncthreads();

  if (use_pdl) pdl_launch_dependents();

  // Emit flat DecodeTile worklist (TILE_M = 16): heavy tiles (m_len > 8, n_m8 == 2) first
  // in [0, running_h), then light tiles (m_len <= 8, n_m8 == 1) in [running_h, num_tiles),
  // deterministically in expert order to prevent heavy-tile tail stragglers.
  for (int e = tid; e < E; e += blockDim.x) {
    const int32_t cnt = s_counts[e];
    if (cnt > 0) {
      const int32_t base = s_cursor[e] - cnt;
      const int32_t nt = (cnt + kTcTileM - 1) >> 4;
      const int32_t nh = (cnt + 7) >> 4;
      const int32_t h_base = s_heavy_off[e];
      for (int32_t k = 0; k < nh; ++k) {
        const int32_t off = k << 4;
        const int32_t rem = cnt - off;
        DecodeTile tile;
        tile.expert = e;
        tile.m_start = base + off;
        tile.m_len = (rem < kTcTileM) ? rem : kTcTileM;
        tile.pad = 0;
        tiles[h_base + k] = tile;
      }
      if (nt > nh) {
        const int32_t off = nh << 4;
        DecodeTile tile;
        tile.expert = e;
        tile.m_start = base + off;
        tile.m_len = cnt - off;
        tile.pad = 0;
        tiles[running_h + s_light_off[e]] = tile;
      }
    }
  }
}

// Optional Stage A2 (Path A, only when w1_suh is 2D [E, H])
__global__ void fitq2_v3_tc_prerot_2d_kernel(
    const __nv_bfloat16* __restrict__ x,            // [M, H]
    const __half* __restrict__ w1_suh,              // [E, H]
    const int32_t* __restrict__ sorted_tok_ids,     // [R]
    const int32_t* __restrict__ sorted_expert,      // [R]
    const int32_t* __restrict__ total_valid,        // [1]
    __nv_bfloat16* __restrict__ x_rot_sorted,       // [R, H]
    float* __restrict__ sum_x_sorted,               // [R]
    int H,
    bool use_pdl) {
  if (use_pdl) pdl_wait();
  const int pos = blockIdx.x;
  if (pos >= ld_global_relaxed_gpu_i32(total_valid)) {
    if (use_pdl) pdl_launch_dependents();
    return;
  }

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int tok = sorted_tok_ids[pos];
  const int e = sorted_expert[pos];

  extern __shared__ float sx[];
  const __nv_bfloat16* x_row = x + static_cast<int64_t>(tok) * H;
  const __half* suh_row = w1_suh + static_cast<int64_t>(e) * H;
  for (int i = tid; i < H; i += blockDim.x) {
    sx[i] = __bfloat162float(x_row[i]) * __half2float(__ldg(suh_row + i));
  }
  hadamard128_smem_inplace(sx, H);
  store_bf16_and_sum(
      sx, x_rot_sorted + static_cast<int64_t>(pos) * H, sum_x_sorted + pos, H, tid, warp, lane);
  if (use_pdl) pdl_launch_dependents();
}

// ============================================================================
// Path A Inner TC K-Loop: TILE_M = 16 (n_m8 in {1, 2}), K_STAGE = 64,
// 4-stage cp.async ring (power-of-2 indexing ks & 3, up to 3 stages in flight,
// 1 __syncthreads() per stage + 1 drain barrier after loop).
// Explicit acc0[4], acc1[4] -> 8 accumulator regs, 0 local stack spills!
// Supports Split-K via (K_full, k_off_base, k_part).
// ============================================================================
template <int kCode, bool kIndexedX>
__device__ __forceinline__ void fitq2_v3_tc_gemm_k_loop(
    const uint32_t* __restrict__ w_base,
    const __nv_bfloat16* __restrict__ x_base,
    const int32_t* __restrict__ s_tok_ids,
    __nv_bfloat16* __restrict__ sX,
    int m_start,
    int m_len,
    int n_m8,
    int K_full,
    int k_off_base,
    int k_part,
    int tid,
    int lane,
    float (&acc0)[4],
    float (&acc1)[4]) {
  using S = Fq2Spec<kCode>;
  const LaneTileAddr<kCode> addr(lane);
  const int gid = lane >> 2;
  const int tid4 = lane & 3;
  const int num_stages = k_part >> 6;
  const int n_vecs = n_m8 << 6;  // 64 (n_m8=1) or 128 (n_m8=2) -> single iteration for 256 threads!

  acc0[0] = 0.0f; acc0[1] = 0.0f; acc0[2] = 0.0f; acc0[3] = 0.0f;
  acc1[0] = 0.0f; acc1[1] = 0.0f; acc1[2] = 0.0f; acc1[3] = 0.0f;

  auto issue_stage = [&](int stage_idx, __nv_bfloat16* dst_stage) {
    if (tid < n_vecs) {
      const int r = tid >> 3;
      const int v = tid & 7;
      __nv_bfloat16* dst = dst_stage + r * kTcStrideK + (v << 3);
      if (r < m_len) {
        const int row_idx = kIndexedX ? s_tok_ids[r] : (m_start + r);
        const __nv_bfloat16* src = x_base + static_cast<int64_t>(row_idx) * K_full
                                 + k_off_base + (stage_idx << 6) + (v << 3);
        cp_async_cg_16(dst, src);
      } else {
        *reinterpret_cast<uint4*>(dst) = make_uint4(0u, 0u, 0u, 0u);
      }
    }
    cp_async_commit();
  };

  if (num_stages == 0) return;

  // Prologue: 4-stage cp.async ring (stages 0, 1, 2 in flight, 1 __syncthreads()/stage)
  // + 4-tile stage-ahead streaming weight prefetch (`ld.global.cs.u32` preserving L2-resident
  // x_rot, mid_rot, and out_f32 while quadrupling GDDR7 memory-level parallelism).
  issue_stage(0, sX);
  if (num_stages > 1) {
    issue_stage(1, sX + kTcStageElems);
  }
  if (num_stages > 2) {
    issue_stage(2, sX + 2 * kTcStageElems);
  }

  const bool w_lane = (lane < S::kW);
  const uint32_t* w_ptr = w_base + lane;
  uint32_t w_buf[4];
  #pragma unroll
  for (int j = 0; j < 4; ++j) {
    w_buf[j] = w_lane ? ld_fitq2_w_cs(w_ptr + j * S::kW) : 0u;
  }
  w_ptr += 4 * S::kW;

  for (int ks = 0; ks < num_stages; ++ks) {
    __nv_bfloat16* sX_cur = sX + (ks & 3) * kTcStageElems;
    const bool has_next_stage = (ks + 1 < num_stages);
    if (ks + 2 < num_stages) {
      cp_async_wait<2>();
    } else if (has_next_stage) {
      cp_async_wait<1>();
    } else {
      cp_async_wait<0>();
    }
    __syncthreads();

    // Immediately issue stage (ks + 3) into just-retired slot ((ks + 3) & 3) == ((ks - 1) & 3),
    // hiding cp.async latency behind 3 full K64 MMA stages with zero WAR/RAW hazards!
    if (ks + 3 < num_stages) {
      issue_stage(ks + 3, sX + ((ks + 3) & 3) * kTcStageElems);
    }

    #pragma unroll
    for (int tk_sub = 0; tk_sub < 4; ++tk_sub) {
      const uint32_t w_this = w_buf[tk_sub];
      uint32_t w_pref = 0u;
      if (has_next_stage && w_lane) {
        w_pref = ld_fitq2_w_cs(w_ptr + tk_sub * S::kW);
      }

      uint32_t w_lo, w_hi;
      addr.decode_pair_reg(w_this, w_lo, w_hi);

      uint32_t a0, a1, a2, a3;
      u8x4_to_bf16x2_pair(w_lo, a0, a2);
      u8x4_to_bf16x2_pair(w_hi, a1, a3);

      const __nv_bfloat16* sX_k = sX_cur + (tk_sub << 4);
      {
        const uint2 xb0 = *reinterpret_cast<const uint2*>(
            sX_k + gid * kTcStrideK + (tid4 << 2));
        mma_m16n8k16_bf16(acc0, a0, a1, a2, a3, xb0.x, xb0.y);
      }
      if (n_m8 > 1) {
        const uint2 xb1 = *reinterpret_cast<const uint2*>(
            sX_k + (8 + gid) * kTcStrideK + (tid4 << 2));
        mma_m16n8k16_bf16(acc1, a0, a1, a2, a3, xb1.x, xb1.y);
      }
      w_buf[tk_sub] = w_pref;
    }

    w_ptr += 4 * S::kW;
  }
  // Single drain barrier after the K-loop so all warps finish reading sX before
  // caller aliases dyn_smem as s_epi.
  __syncthreads();
}

// Lean preloaded K-loop for fused persistent W1+W2: caller precomputes per-thread `x_src_ptr`,
// `cp_elem_off`, dynamic `(pack_cw, pack_sh)`, and issues stages 0..2 BEFORE the 4-way switch,
// keeping x_base/K_full/k_off/m_len/s_row_idx and the other 3 codes' LaneTileAddr tables out
// of the inner loop live set (-> 0/0/0 ptxas spills at 3 CTAs/SM!).
template <int kCode>
__device__ __forceinline__ void fitq2_v3_tc_gemm_k_loop_preloaded(
    const uint32_t* __restrict__ w_ptr,
    const __nv_bfloat16* __restrict__ x_src_ptr,
    __nv_bfloat16* __restrict__ sX,
    int cp_elem_off,
    bool cp_valid,
    bool cp_zero,
    bool has_m16,
    int num_stages,
    int lane,
    uint32_t pack_cw,
    uint32_t pack_sh,
    float (&acc0)[4],
    float (&acc1)[4],
    uint32_t w_init0,
    uint32_t w_init1,
    uint32_t w_init2,
    uint32_t w_init3) {
  using S = Fq2Spec<kCode>;
  const LaneTileAddr<kCode> addr(pack_cw, pack_sh, lane);
  const int gid = lane >> 2;
  const int tid4 = lane & 3;
  const bool w_lane = (lane < S::kW);

  acc0[0] = 0.0f; acc0[1] = 0.0f; acc0[2] = 0.0f; acc0[3] = 0.0f;
  acc1[0] = 0.0f; acc1[1] = 0.0f; acc1[2] = 0.0f; acc1[3] = 0.0f;

  uint32_t w_buf[4] = {w_init0, w_init1, w_init2, w_init3};

  for (int ks = 0; ks < num_stages; ++ks) {
    __nv_bfloat16* sX_cur = sX + (ks & 3) * kTcStageElems;
    const bool has_next_stage = (ks + 1 < num_stages);
    if (ks + 2 < num_stages) {
      cp_async_wait<2>();
    } else if (has_next_stage) {
      cp_async_wait<1>();
    } else {
      cp_async_wait<0>();
    }
    __syncthreads();

    // Immediately issue stage (ks + 3) into just-retired slot ((ks + 3) & 3) == ((ks - 1) & 3),
    // hiding cp.async latency behind 3 full K64 MMA stages with zero WAR/RAW hazards!
    if (ks + 3 < num_stages) {
      __nv_bfloat16* dst = sX + ((ks + 3) & 3) * kTcStageElems + cp_elem_off;
      if (cp_valid) {
        cp_async_cg_16(dst, x_src_ptr);
        x_src_ptr += 64;
      } else if (cp_zero) {
        *reinterpret_cast<uint4*>(dst) = make_uint4(0u, 0u, 0u, 0u);
      }
      cp_async_commit();
    }

    #pragma unroll
    for (int tk_sub = 0; tk_sub < 4; ++tk_sub) {
      const uint32_t w_this = w_buf[tk_sub];
      uint32_t w_pref = 0u;
      if (has_next_stage && w_lane) {
        w_pref = ld_fitq2_w_cs(w_ptr + tk_sub * S::kW);
      }

      uint32_t w_lo, w_hi;
      addr.decode_pair_reg(w_this, w_lo, w_hi);

      uint32_t a0, a1, a2, a3;
      u8x4_to_bf16x2_pair(w_lo, a0, a2);
      u8x4_to_bf16x2_pair(w_hi, a1, a3);

      const __nv_bfloat16* sX_k = sX_cur + (tk_sub << 4);
      {
        const uint2 xb0 = *reinterpret_cast<const uint2*>(
            sX_k + gid * kTcStrideK + (tid4 << 2));
        mma_m16n8k16_bf16(acc0, a0, a1, a2, a3, xb0.x, xb0.y);
      }
      if (has_m16) {
        const uint2 xb1 = *reinterpret_cast<const uint2*>(
            sX_k + (8 + gid) * kTcStrideK + (tid4 << 2));
        mma_m16n8k16_bf16(acc1, a0, a1, a2, a3, xb1.x, xb1.y);
      }
      w_buf[tk_sub] = w_pref;
    }

    w_ptr += 4 * S::kW;
  }
  // Single drain barrier after the K-loop so all warps finish reading sX before
  // caller aliases dyn_smem as s_epi.
  __syncthreads();
}

template <bool kIndexedX>
__device__ __forceinline__ float fitq2_v3_tc_gemm_dispatch(
    int code,
    const uint32_t* __restrict__ exp_base,
    int64_t tile_off,
    const __nv_bfloat16* __restrict__ x_base,
    const int32_t* __restrict__ s_tok_ids,
    __nv_bfloat16* __restrict__ sX,
    int m_start,
    int m_len,
    int n_m8,
    int K_full,
    int k_off_base,
    int k_part,
    int tid,
    int lane,
    float (&acc0)[4],
    float (&acc1)[4]) {
  switch (code) {
    case kFq2p5:
      fitq2_v3_tc_gemm_k_loop<kFq2p5, kIndexedX>(
          exp_base + tile_off * Fq2Spec<kFq2p5>::kW,
          x_base, s_tok_ids, sX, m_start, m_len, n_m8,
          K_full, k_off_base, k_part, tid, lane, acc0, acc1);
      return Fq2Spec<kFq2p5>::kCentre;
    case kFq3:
      fitq2_v3_tc_gemm_k_loop<kFq3, kIndexedX>(
          exp_base + tile_off * Fq2Spec<kFq3>::kW,
          x_base, s_tok_ids, sX, m_start, m_len, n_m8,
          K_full, k_off_base, k_part, tid, lane, acc0, acc1);
      return Fq2Spec<kFq3>::kCentre;
    case kFq3p5:
      fitq2_v3_tc_gemm_k_loop<kFq3p5, kIndexedX>(
          exp_base + tile_off * Fq2Spec<kFq3p5>::kW,
          x_base, s_tok_ids, sX, m_start, m_len, n_m8,
          K_full, k_off_base, k_part, tid, lane, acc0, acc1);
      return Fq2Spec<kFq3p5>::kCentre;
    case kFq4:
      fitq2_v3_tc_gemm_k_loop<kFq4, kIndexedX>(
          exp_base + tile_off * Fq2Spec<kFq4>::kW,
          x_base, s_tok_ids, sX, m_start, m_len, n_m8,
          K_full, k_off_base, k_part, tid, lane, acc0, acc1);
      return Fq2Spec<kFq4>::kCentre;
    default:
      acc0[0] = acc0[1] = acc0[2] = acc0[3] = 0.0f;
      acc1[0] = acc1[1] = acc1[2] = acc1[3] = 0.0f;
      __syncthreads();
      return 0.0f;
  }
}

__device__ __forceinline__ float fitq2_v3_tc_gemm_dispatch_preloaded(
    int code,
    const uint32_t* __restrict__ w_ptr_stage1,
    const __nv_bfloat16* __restrict__ x_src_ptr,
    __nv_bfloat16* __restrict__ sX,
    int cp_elem_off,
    bool cp_valid,
    bool cp_zero,
    bool has_m16,
    int num_stages,
    int lane,
    uint32_t pack_cw,
    uint32_t pack_sh,
    float (&acc0)[4],
    float (&acc1)[4],
    uint32_t w_init0,
    uint32_t w_init1,
    uint32_t w_init2,
    uint32_t w_init3) {
  switch (code) {
    case kFq2p5:
      fitq2_v3_tc_gemm_k_loop_preloaded<kFq2p5>(
          w_ptr_stage1, x_src_ptr, sX, cp_elem_off, cp_valid, cp_zero,
          has_m16, num_stages, lane, pack_cw, pack_sh, acc0, acc1,
          w_init0, w_init1, w_init2, w_init3);
      return Fq2Spec<kFq2p5>::kCentre;
    case kFq3:
      fitq2_v3_tc_gemm_k_loop_preloaded<kFq3>(
          w_ptr_stage1, x_src_ptr, sX, cp_elem_off, cp_valid, cp_zero,
          has_m16, num_stages, lane, pack_cw, pack_sh, acc0, acc1,
          w_init0, w_init1, w_init2, w_init3);
      return Fq2Spec<kFq3>::kCentre;
    case kFq3p5:
      fitq2_v3_tc_gemm_k_loop_preloaded<kFq3p5>(
          w_ptr_stage1, x_src_ptr, sX, cp_elem_off, cp_valid, cp_zero,
          has_m16, num_stages, lane, pack_cw, pack_sh, acc0, acc1,
          w_init0, w_init1, w_init2, w_init3);
      return Fq2Spec<kFq3p5>::kCentre;
    case kFq4:
      fitq2_v3_tc_gemm_k_loop_preloaded<kFq4>(
          w_ptr_stage1, x_src_ptr, sX, cp_elem_off, cp_valid, cp_zero,
          has_m16, num_stages, lane, pack_cw, pack_sh, acc0, acc1,
          w_init0, w_init1, w_init2, w_init3);
      return Fq2Spec<kFq4>::kCentre;
    default:
      cp_async_wait<0>();
      acc0[0] = acc0[1] = acc0[2] = acc0[3] = 0.0f;
      acc1[0] = acc1[1] = acc1[2] = acc1[3] = 0.0f;
      __syncthreads();
      return 0.0f;
  }
}

// ============================================================================
// Wave B12 Path A Stage B: Single-Kernel Persistent Fused W1 + act + W2 Kernel
//   NOTE: "cutlass_" prefix enables CUDA 13.0+ ptxas SM120 LDS/HMMA interleaving.
//   __launch_bounds__(256, 3) -> <=80 regs/thread, 3 CTAs/SM = 24 warps/SM, 0/0/0 spills.
//   Total CTA SMEM = 10,240 B (4-stage dyn sX / 8,448 B s_epi) + 288 B (static) = 10,528 B (~10.3 KiB).
//   Deadlock-freedom: every CTA strictly drains w1_cursor (work_ctrs[0]) to completion BEFORE
//   entering w2_cursor (work_ctrs[1]); deadlock-free for any grid >= 1 and any GreenCtx SM count!
//   Cold W2 overlap: W2 CTAs issue stage-0 W2 loads (regs) + stage-1/2 L2 prefetches BEFORE
//   polling per-(tile, k_split) act_ready with ld.acquire.gpu + __nanosleep(64).
// ============================================================================
struct FusedPersistParams {
  const __nv_bfloat16* x_rot;       // [M, H] if indexed_x else [R, H]
  const float* sum_x;               // [M] if indexed_x else [R]
  const int32_t* sorted_tok_ids;    // [R]
  const int32_t* sorted_dst_idx;    // sorted_orig_slot if kNoAtomic else sorted_tok_ids
  const float* sorted_weights;      // [R]
  const DecodeTile* tiles;          // [max_tiles]
  const int32_t* num_tiles;         // [1]
  int32_t* work_ctrs;               // [2]: [0]=W1, [1]=W2
  int32_t* act_ready;               // [max_tiles * k_splits]
  const uint32_t* w1_pool;
  const int64_t* w1_offsets;
  const int32_t* w1_codes;
  const float* w1_srow_u;           // [E, I]
  const __half* w1_svh;             // [E, I]
  const __half* w2_suh;             // [E, I] or [I]
  const uint32_t* w2_pool;
  const int64_t* w2_offsets;
  const int32_t* w2_codes;
  const float* w2_srow_u;           // [E, H]
  const __half* w2_svh;             // [E, H]
  __nv_bfloat16* mid_rot;           // [R, I]
  float* mid_sum;                   // [R, I / 128]
  float* out_buf;                   // [M, H] or [k_splits * R, H]
  int R;
  int H;
  int I;
  int k_splits;
  int w1_n_blks;                    // I >> 7
  int w2_n_blks;                    // H >> 7
  int w2_nk_stride;                 // (H >> 7) * k_splits
  int w2_k_part;                    // I / k_splits
  int w2_kb_part;                   // (I >> 7) / k_splits
  float clamp_scale;
  float inv_clamp_scale;
  uint8_t indexed_x;
  uint8_t w2_suh_shared;
  uint8_t use_pdl;
  uint8_t pad0;
};

#if defined(__CUDACC_VER_MAJOR__) && (__CUDACC_VER_MAJOR__ >= 12)
#define FLAN_FITQ2_GRID_CONSTANT __grid_constant__
#else
#define FLAN_FITQ2_GRID_CONSTANT
#endif

template <bool kNoAtomic>
__global__ __launch_bounds__(256, 3) void cutlass_fitq2_v3_tc_fused_persist_kernel(
    const FLAN_FITQ2_GRID_CONSTANT FusedPersistParams p) {
  if (p.use_pdl) pdl_wait();
  // Non-__ldg relaxed-gpu load after pdl_wait() so LLVM !invariant.load cannot hoist above wait!
  if (ld_global_relaxed_gpu_i32(p.num_tiles) <= 0) {
    if (p.use_pdl) pdl_launch_dependents();
    return;
  }

  extern __shared__ __align__(16) uint8_t dyn_smem[];
  __nv_bfloat16* sX = reinterpret_cast<__nv_bfloat16*>(dyn_smem);
  float* s_epi = reinterpret_cast<float*>(dyn_smem);

  // Compact CTA-uniform control state in SMEM (reloaded after K-loop -> 0 LICM spills!):
  //   [0]=action (0=W1, 1=W2, 2=EXIT), [1]=tile_idx, [2]=n_blk, [3]=ks,
  //   [4]=expert, [5]=m_start, [6]=m_len,
  //   [7]=flags (bit0=phase_is_w2, bit1=pdl_signaled, bit2=pdl_now_pulse)
  __shared__ int32_t s_ctrl[8];
  __shared__ int32_t s_row_idx[kTcTileM];
  __shared__ int32_t s_dst_idx[kTcTileM];
  __shared__ float s_weights[kTcTileM];
  __shared__ float s_sum_x[kTcTileM];

  if (threadIdx.x == 0) {
    s_ctrl[7] = 0;
  }

  while (true) {
    // Drains all warps' previous epilogue SMEM reads before thread 0 updates s_ctrl.
    __syncthreads();
    if (threadIdx.x == 0) {
      const int nt = ld_global_relaxed_gpu_i32(p.num_tiles);
      int32_t flags = s_ctrl[7] & 3;  // clear bit2 (pdl_now pulse)
      int32_t action = 2;             // EXIT
      int32_t tile_idx = 0;
      int32_t n_blk = 0;
      int32_t ks = 0;
      int32_t pdl_now = 0;

      // Phase 0: Strictly drain W1 cursor before ANY CTA enters W2 (deadlock-free invariant!).
      if ((flags & 1) == 0) {
        const int total_w1 = nt * p.w1_n_blks;
        int wid = total_w1;
        if (ld_global_relaxed_gpu_i32(p.work_ctrs) < total_w1) {
          wid = atomic_add_relaxed_gpu_i32(p.work_ctrs, 1);
        }
        if (wid < total_w1) {
          action = 0;
          tile_idx = wid / p.w1_n_blks;
          n_blk = wid - tile_idx * p.w1_n_blks;
        } else {
          flags |= 1;
        }
      }

      // Phase 1: W2 cursor (reached only after all W1 tasks are claimed!).
      if ((flags & 1) != 0) {
        const int total_w2 = nt * p.w2_nk_stride;
        int wid = total_w2;
        if (ld_global_relaxed_gpu_i32(p.work_ctrs + 1) < total_w2) {
          wid = atomic_add_relaxed_gpu_i32(p.work_ctrs + 1, 1);
        }
        if (wid < total_w2) {
          action = 1;
          tile_idx = wid / p.w2_nk_stride;
          const int rem = wid - tile_idx * p.w2_nk_stride;
          ks = rem / p.w2_n_blks;
          n_blk = rem - ks * p.w2_n_blks;
          if ((wid + static_cast<int>(gridDim.x) >= total_w2) && ((flags & 2) == 0)) {
            pdl_now = 1;
            flags |= 2;
          }
        }
      }

      s_ctrl[0] = action;
      s_ctrl[7] = flags | (pdl_now << 2);
      if (action != 2) {
        const DecodeTile tile = p.tiles[tile_idx];
        s_ctrl[1] = tile_idx;
        s_ctrl[2] = n_blk;
        s_ctrl[3] = ks;
        s_ctrl[4] = tile.expert;
        s_ctrl[5] = tile.m_start;
        s_ctrl[6] = tile.m_len;
      }
    }
    __syncthreads();

    const int action = s_ctrl[0];
    if (action == 2) break;

    if (p.use_pdl && ((s_ctrl[7] & 4) != 0)) {
      pdl_launch_dependents();
    }

    const int tile_idx = s_ctrl[1];
    const int n_blk = s_ctrl[2];
    const int ks = s_ctrl[3];
    const int e = s_ctrl[4];
    const int m_start = s_ctrl[5];
    const int m_len = s_ctrl[6];
    const int p_tid = no_licm_i32(static_cast<int>(threadIdx.x));
    const int warp = p_tid >> 5;
    const int lane = p_tid & 31;

    int code;
    const uint32_t* exp_base;
    int64_t tile_off;
    const __nv_bfloat16* x_base;
    int K_full, k_off, k_part;

    if (action == 0) {
      if (p_tid < m_len) {
        const int pos = m_start + p_tid;
        if (p.indexed_x) {
          const int tok = p.sorted_tok_ids[pos];
          s_row_idx[p_tid] = tok;
          s_sum_x[p_tid] = p.sum_x[tok];
        } else {
          s_row_idx[p_tid] = pos;
          s_sum_x[p_tid] = p.sum_x[pos];
        }
      }
      code = __ldg(p.w1_codes + e);
      exp_base = p.w1_pool + __ldg(p.w1_offsets + e);
      tile_off = static_cast<int64_t>((n_blk << 3) + warp) * (p.H >> 4);
      x_base = p.x_rot;
      K_full = p.H;
      k_off = 0;
      k_part = p.H;
    } else {
      if (p_tid < m_len) {
        const int pos = m_start + p_tid;
        s_row_idx[p_tid] = pos;
        s_dst_idx[p_tid] = p.sorted_dst_idx[pos];
        s_weights[p_tid] = p.sorted_weights[pos];
      }
      code = __ldg(p.w2_codes + e);
      exp_base = p.w2_pool + __ldg(p.w2_offsets + e);
      k_part = p.w2_k_part;
      k_off = ks * k_part;
      tile_off = static_cast<int64_t>((n_blk << 3) + warp) * (p.I >> 4) + (k_off >> 4);
      x_base = p.mid_rot;
      K_full = p.I;
    }

    // Issue stage-0 weights into registers BEFORE barrier / W2 readiness poll!
    // For W2, also prefetch stage-1 and stage-2 cold W2 weights into L2 (0 extra regs),
    // covering every 32B sector across 80-128B tiles ((lane & 7) == 0 || lane == kw - 1)!
    // Compute active code's (pack_cw, pack_sh) dynamically in the load-latency shadow so
    // persistent LICM cannot pin 4 separate LaneTileAddr tables (8 regs) across the K-loop.
    uint32_t w_init0 = 0u, w_init1 = 0u, w_init2 = 0u, w_init3 = 0u;
    const uint32_t* w_ptr_stage1 = nullptr;
    uint32_t pack_cw = 0u, pack_sh = 0u;
    if (code >= kFq2p5 && code <= kFq4) {
      const int kw = (code + 2) << 2;
      const uint32_t* w_ptr0 = exp_base + tile_off * kw + lane;
      if (lane < kw) {
        w_init0 = ld_fitq2_w_cs(w_ptr0);
        w_init1 = ld_fitq2_w_cs(w_ptr0 + kw);
        w_init2 = ld_fitq2_w_cs(w_ptr0 + 2 * kw);
        w_init3 = ld_fitq2_w_cs(w_ptr0 + 3 * kw);
      }
      w_ptr_stage1 = w_ptr0 + 4 * kw;
      if (action != 0) {
        const int num_stages_w2 = k_part >> 6;
        if (num_stages_w2 > 1 && lane < kw && (((lane & 7) == 0) || (lane == kw - 1))) {
          #pragma unroll
          for (int j = 0; j < 4; ++j) {
            prefetch_global_l2(w_ptr_stage1 + j * kw);
          }
          if (num_stages_w2 > 2) {
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
              prefetch_global_l2(w_ptr_stage1 + (4 + j) * kw);
            }
          }
        }
      }
      make_lane_tile_addr_packed(code, lane, pack_cw, pack_sh);
    }

    if (action != 0) {
      const int kb_part = p.w2_kb_part;
      if (p_tid == 0) {
        const int32_t* ready_ptr = p.act_ready + tile_idx * p.k_splits + ks;
        while (ld_global_acquire_gpu_i32(ready_ptr) < kb_part) {
          nanosleep_64();
        }
      }
      __syncthreads();
      // mid_rot & mid_sum for (tile_idx, ks) are now L2-coherent; read mid_sum via ld.global.cg!
      if (p_tid < m_len) {
        const int pos = s_row_idx[p_tid];
        const float* ms = p.mid_sum + static_cast<int64_t>(pos) * p.w1_n_blks + (k_off >> 7);
        float s = 0.0f;
        for (int kb = 0; kb < kb_part; ++kb) {
          s += ld_global_cg_f32(ms + kb);
        }
        s_sum_x[p_tid] = s;
      }
    } else {
      __syncthreads();
    }

    // Precompute per-thread X cp.async pointer + SMEM offset and issue prologue stages 0..2
    // ONCE before the 4-way switch so x_base, K_full, k_off, m_len, and s_row_idx all die
    // before the inner K-loop (eliminating 5-6 live regs and per-stage LDS/IMAD inside K-loop).
    const int n_m8 = (m_len + 7) >> 3;
    const int num_stages = k_part >> 6;
    const int r_cp = p_tid >> 3;
    const int v_cp = p_tid & 7;
    const bool cp_valid = (r_cp < m_len);
    const bool cp_zero = (!cp_valid) && (p_tid < (n_m8 << 6));
    const int cp_elem_off = r_cp * kTcStrideK + (v_cp << 3);
    const __nv_bfloat16* x_src_ptr = nullptr;
    if (cp_valid) {
      const int row_idx = s_row_idx[r_cp];
      x_src_ptr = x_base + static_cast<int64_t>(row_idx) * K_full + k_off + (v_cp << 3);
    }

    // Unified 4-stage TC K-loop for both W1 and W2 (single dispatch site -> 0/0/0 spills!).
    float acc0[4], acc1[4];
    float centre = 0.0f;
    if (num_stages > 0) {
      auto issue_prologue_stage = [&](int slot) {
        __nv_bfloat16* dst = sX + slot * kTcStageElems + cp_elem_off;
        if (cp_valid) {
          cp_async_cg_16(dst, x_src_ptr);
          x_src_ptr += 64;
        } else if (cp_zero) {
          *reinterpret_cast<uint4*>(dst) = make_uint4(0u, 0u, 0u, 0u);
        }
        cp_async_commit();
      };
      issue_prologue_stage(0);
      if (num_stages > 1) {
        issue_prologue_stage(1);
      }
      if (num_stages > 2) {
        issue_prologue_stage(2);
      }
      centre = fitq2_v3_tc_gemm_dispatch_preloaded(
          code, w_ptr_stage1, x_src_ptr, sX,
          cp_elem_off, cp_valid, cp_zero, n_m8 > 1, num_stages,
          lane, pack_cw, pack_sh, acc0, acc1,
          w_init0, w_init1, w_init2, w_init3);
    } else {
      acc0[0] = acc0[1] = acc0[2] = acc0[3] = 0.0f;
      acc1[0] = acc1[1] = acc1[2] = acc1[3] = 0.0f;
      __syncthreads();
    }

    // Reload CTA-uniform metadata from SMEM and derive fresh epilogue thread indices via
    // no_licm_i32 so ZERO epilogue pointers or offsets stay live across the K-loop!
    const int epi_action = s_ctrl[0];
    const int epi_n_blk = s_ctrl[2];
    const int epi_e = s_ctrl[4];
    const int epi_m_len = s_ctrl[6];
    const int epi_n_block = epi_n_blk << 7;
    const int epi_n_m8 = (epi_m_len + 7) >> 3;

    const int e_tid = no_licm_i32(static_cast<int>(threadIdx.x));
    const int e_warp = e_tid >> 5;
    const int e_lane = e_tid & 31;
    const int e_gid = e_lane >> 2;
    const int e_tid4 = e_lane & 3;
    const int r_lo = (e_warp << 4) + e_gid;
    const int r_hi = r_lo + 8;

    const int epi_N = (epi_action == 0) ? p.I : p.H;
    const float* sr_ptr = ((epi_action == 0) ? p.w1_srow_u : p.w2_srow_u)
                        + (static_cast<int64_t>(epi_e) * epi_N + (epi_n_block + r_lo));
    const float sr_lo = __ldg(sr_ptr);
    const float sr_hi = __ldg(sr_ptr + 8);

    // Shared single-barrier batched epilogue scatter into s_epi (16*132*4 = 8448 B).
    {
      const int c0 = e_tid4 << 1;
      const int c1 = c0 + 1;
      const float sx0 = (c0 < epi_m_len) ? s_sum_x[c0] : 0.0f;
      const float sx1 = (c1 < epi_m_len) ? s_sum_x[c1] : 0.0f;
      s_epi[c0 * kTcEpiStride + r_lo] = (acc0[0] - centre * sx0) * sr_lo;
      s_epi[c1 * kTcEpiStride + r_lo] = (acc0[1] - centre * sx1) * sr_lo;
      s_epi[c0 * kTcEpiStride + r_hi] = (acc0[2] - centre * sx0) * sr_hi;
      s_epi[c1 * kTcEpiStride + r_hi] = (acc0[3] - centre * sx1) * sr_hi;
    }
    if (epi_n_m8 > 1) {
      const int c0 = 8 + (e_tid4 << 1);
      const int c1 = c0 + 1;
      const float sx0 = (c0 < epi_m_len) ? s_sum_x[c0] : 0.0f;
      const float sx1 = (c1 < epi_m_len) ? s_sum_x[c1] : 0.0f;
      s_epi[c0 * kTcEpiStride + r_lo] = (acc1[0] - centre * sx0) * sr_lo;
      s_epi[c1 * kTcEpiStride + r_lo] = (acc1[1] - centre * sx1) * sr_lo;
      s_epi[c0 * kTcEpiStride + r_hi] = (acc1[2] - centre * sx0) * sr_hi;
      s_epi[c1 * kTcEpiStride + r_hi] = (acc1[3] - centre * sx1) * sr_hi;
    }
    __syncthreads();

    if (epi_action == 0) {
      // W1 epilogue: H128 -> svh -> clamped_relu2 -> BF16 -> w2_suh -> H128 -> mid_rot + mid_sum
      const int epi_m_start = s_ctrl[5];
      const int col_lane = epi_n_block + e_lane;
      const int64_t e_col = static_cast<int64_t>(epi_e) * p.I + col_lane;
      const __half* svh_ptr = p.w1_svh + e_col;
      const __half* w2_suh_ptr = p.w2_suh_shared
          ? (p.w2_suh + col_lane)
          : (p.w2_suh + e_col);

      for (int mi = 0; mi < epi_n_m8; ++mi) {
        const int c = (mi << 3) + e_warp;
        if (c < epi_m_len) {
          const float* sy_c = s_epi + c * kTcEpiStride;
          float v0 = sy_c[e_lane];
          float v1 = sy_c[e_lane + 32];
          float v2 = sy_c[e_lane + 64];
          float v3 = sy_c[e_lane + 96];
          warp_hadamard128_regs(v0, v1, v2, v3, e_lane);

          const float vals[4] = {v0, v1, v2, v3};
          float u[4];
          #pragma unroll
          for (int j = 0; j < 4; ++j) {
            const float y = vals[j] * __half2float(__ldg(svh_ptr + (j << 5)));
            const float clamped = (p.clamp_scale > 0.0f)
                ? (p.clamp_scale * tanhf(y * p.inv_clamp_scale))
                : y;
            const float relu = fmaxf(0.0f, clamped);
            const float m_bf16 = __bfloat162float(__float2bfloat16(relu * relu));
            u[j] = m_bf16 * __half2float(__ldg(w2_suh_ptr + (j << 5)));
          }

          float u0 = u[0], u1 = u[1], u2 = u[2], u3 = u[3];
          warp_hadamard128_regs(u0, u1, u2, u3, e_lane);

          const __nv_bfloat16 b0 = __float2bfloat16(u0);
          const __nv_bfloat16 b1 = __float2bfloat16(u1);
          const __nv_bfloat16 b2 = __float2bfloat16(u2);
          const __nv_bfloat16 b3 = __float2bfloat16(u3);

          const int pos = epi_m_start + c;
          __nv_bfloat16* dst_rot = p.mid_rot + (static_cast<int64_t>(pos) * p.I + col_lane);
          dst_rot[0]  = b0;
          dst_rot[32] = b1;
          dst_rot[64] = b2;
          dst_rot[96] = b3;

          float blk_sum = (__bfloat162float(b0) + __bfloat162float(b1))
                        + (__bfloat162float(b2) + __bfloat162float(b3));
          #pragma unroll
          for (int off = 16; off > 0; off >>= 1) {
            blk_sum += __shfl_xor_sync(0xFFFFFFFFu, blk_sum, off);
          }
          if (e_lane == 0) {
            p.mid_sum[static_cast<int64_t>(pos) * p.w1_n_blks + epi_n_blk] = blk_sum;
          }
        }
      }
      // Publish all warps' mid_rot & mid_sum stores to L2 at GPU scope before incrementing readiness.
      fence_acq_rel_gpu();
      __syncthreads();
      if (e_tid == 0) {
        const int w1_ks = epi_n_blk / p.w2_kb_part;
        atomic_add_acq_rel_gpu_i32(p.act_ready + s_ctrl[1] * p.k_splits + w1_ks, 1);
      }
    } else {
      // W2 epilogue: H128 -> rw * svh -> out_buf (lock-free partial or atomicAdd out_f32)
      const int col_lane = epi_n_block + e_lane;
      const __half* svh_ptr = p.w2_svh + (static_cast<int64_t>(epi_e) * p.H + col_lane);
      [[maybe_unused]] const int64_t ks_r_off =
          kNoAtomic ? (static_cast<int64_t>(s_ctrl[3]) * p.R) : 0;
      for (int mi = 0; mi < epi_n_m8; ++mi) {
        const int c = (mi << 3) + e_warp;
        if (c < epi_m_len) {
          const float* sy_c = s_epi + c * kTcEpiStride;
          float v0 = sy_c[e_lane];
          float v1 = sy_c[e_lane + 32];
          float v2 = sy_c[e_lane + 64];
          float v3 = sy_c[e_lane + 96];
          warp_hadamard128_regs(v0, v1, v2, v3, e_lane);

          const float rw = s_weights[c];
          const int dst_row = s_dst_idx[c];
          const float vals[4] = {v0 * rw, v1 * rw, v2 * rw, v3 * rw};
          if constexpr (kNoAtomic) {
            float* dst = p.out_buf + ((ks_r_off + dst_row) * p.H + col_lane);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
              dst[j << 5] = vals[j] * __half2float(__ldg(svh_ptr + (j << 5)));
            }
          } else {
            float* dst = p.out_buf + (static_cast<int64_t>(dst_row) * p.H + col_lane);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
              atomicAdd(&dst[j << 5], vals[j] * __half2float(__ldg(svh_ptr + (j << 5))));
            }
          }
        }
      }
    }
  }

  if (p.use_pdl && ((s_ctrl[7] & 2) == 0)) {
    pdl_launch_dependents();
  }
}

// ============================================================================
// Path A Stage B1: Persistent TILE_M=16 Tensor-Core W1 Kernel
//   NOTE: "cutlass_" prefix enables CUDA 13.0+ ptxas SM120 LDS/HMMA interleaving.
//   __launch_bounds__(256, 3) -> <=80 regs/thread, 3 CTAs/SM = 24 warps/SM, 0/0/0 spills.
//   Total CTA SMEM = 10,240 B (4-stage dyn) + 1,668 B (static) = 11,908 B (~11.6 KiB).
// ============================================================================
template <bool kIndexedX>
__global__ __launch_bounds__(256, 3) void cutlass_fitq2_v3_tc_w1_kernel(
    const __nv_bfloat16* __restrict__ x_rot,         // [M, K] if kIndexedX else [R, K]
    const float* __restrict__ sum_x,                 // [M] if kIndexedX else [R]
    const int32_t* __restrict__ sorted_tok_ids,      // [R]
    const DecodeTile* __restrict__ tiles,            // [max_tiles]
    const int32_t* __restrict__ num_tiles,           // [1]
    int32_t* __restrict__ work_ctr,                  // [1]
    const uint32_t* __restrict__ w1_pool,
    const int64_t* __restrict__ w1_offsets,
    const int32_t* __restrict__ w1_codes,
    const float* __restrict__ w1_srow_u,             // [E, N]
    const __half* __restrict__ w1_svh,               // [E, N] (output_mask baked in)
    const __half* __restrict__ w2_suh,               // [E, N] or [N]
    bool w2_suh_shared,
    __nv_bfloat16* __restrict__ mid_rot,             // [R, N] (compacted sorted order)
    float* __restrict__ mid_sum,                     // [R, N / 128]
    int K, int N,
    float clamp_scale, float inv_clamp_scale,
    bool use_pdl) {
  if (use_pdl) pdl_wait();
  if (ld_global_relaxed_gpu_i32(num_tiles) <= 0) {
    if (use_pdl) pdl_launch_dependents();
    return;
  }

  extern __shared__ __align__(16) uint8_t dyn_smem[];
  __nv_bfloat16* sX = reinterpret_cast<__nv_bfloat16*>(dyn_smem);
  float* s_epi = reinterpret_cast<float*>(dyn_smem);

  __shared__ int32_t s_wid;
  __shared__ int32_t s_n_blk;
  __shared__ int32_t s_m_start;
  __shared__ int32_t s_m_len;
  __shared__ int32_t s_tok_ids[kTcTileM];
  __shared__ float s_sum_x[kTcTileM];
  __shared__ float s_srow_u[128];
  __shared__ float s_w1_svh[128];
  __shared__ float s_w2_suh[128];

  while (true) {
    const int tid = threadIdx.x;
    const int n_blks = N >> 7;
    if (tid == 0) {
      s_wid = atomicAdd(work_ctr, 1);
    }
    __syncthreads();
    const int wid = s_wid;
    if (wid >= ld_global_relaxed_gpu_i32(num_tiles) * n_blks) break;

    const int tile_idx = wid / n_blks;
    const int n_blk = wid - tile_idx * n_blks;
    const int n_block = n_blk << 7;

    const DecodeTile tile = tiles[tile_idx];
    const int e = tile.expert;
    const int m_start = tile.m_start;
    const int m_len = tile.m_len;

    if (tid == 0) {
      s_n_blk = n_blk;
      s_m_start = m_start;
      s_m_len = m_len;
    }
    if (tid < m_len) {
      if constexpr (kIndexedX) {
        const int tok = sorted_tok_ids[m_start + tid];
        s_tok_ids[tid] = tok;
        s_sum_x[tid] = sum_x[tok];
      } else {
        s_tok_ids[tid] = m_start + tid;
        s_sum_x[tid] = sum_x[m_start + tid];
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

    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int n_tile = (n_blk << 3) + warp;
    const int code = __ldg(w1_codes + e);
    const uint32_t* exp_base = w1_pool + __ldg(w1_offsets + e);
    const int64_t tile_off = static_cast<int64_t>(n_tile) * (K >> 4);

    float acc0[4], acc1[4];
    const float centre = fitq2_v3_tc_gemm_dispatch<kIndexedX>(
        code, exp_base, tile_off,
        x_rot, s_tok_ids, sX, m_start, m_len, (m_len + 7) >> 3,
        K, 0, K, tid, lane, acc0, acc1);

    // Reload CTA-uniform metadata from SMEM so they are not held live across K-loop!
    const int epi_m_start = s_m_start;
    const int epi_m_len = s_m_len;
    const int epi_n_blk = s_n_blk;
    const int epi_n_block = epi_n_blk << 7;
    const int epi_n_m8 = (epi_m_len + 7) >> 3;
    const int gid = lane >> 2;
    const int tid4 = lane & 3;
    const int r_lo = (warp << 4) + gid;
    const int r_hi = r_lo + 8;
    const float sr_lo = s_srow_u[r_lo];
    const float sr_hi = s_srow_u[r_hi];

    // Single-barrier batched epilogue for both n_m8=1 and n_m8=2 (16*132*4 = 8448 B).
    {
      const int c0 = tid4 << 1;
      const int c1 = c0 + 1;
      const float sx0 = (c0 < epi_m_len) ? s_sum_x[c0] : 0.0f;
      const float sx1 = (c1 < epi_m_len) ? s_sum_x[c1] : 0.0f;
      s_epi[(c0) * kTcEpiStride + r_lo] = (acc0[0] - centre * sx0) * sr_lo;
      s_epi[(c1) * kTcEpiStride + r_lo] = (acc0[1] - centre * sx1) * sr_lo;
      s_epi[(c0) * kTcEpiStride + r_hi] = (acc0[2] - centre * sx0) * sr_hi;
      s_epi[(c1) * kTcEpiStride + r_hi] = (acc0[3] - centre * sx1) * sr_hi;
    }
    if (epi_n_m8 > 1) {
      const int c0 = 8 + (tid4 << 1);
      const int c1 = c0 + 1;
      const float sx0 = (c0 < epi_m_len) ? s_sum_x[c0] : 0.0f;
      const float sx1 = (c1 < epi_m_len) ? s_sum_x[c1] : 0.0f;
      s_epi[(c0) * kTcEpiStride + r_lo] = (acc1[0] - centre * sx0) * sr_lo;
      s_epi[(c1) * kTcEpiStride + r_lo] = (acc1[1] - centre * sx1) * sr_lo;
      s_epi[(c0) * kTcEpiStride + r_hi] = (acc1[2] - centre * sx0) * sr_hi;
      s_epi[(c1) * kTcEpiStride + r_hi] = (acc1[3] - centre * sx1) * sr_hi;
    }
    __syncthreads();

    for (int mi = 0; mi < epi_n_m8; ++mi) {
      const int c = (mi << 3) + warp;
      if (c < epi_m_len) {
        const float* sy_c = s_epi + c * kTcEpiStride;
        float v0 = sy_c[lane];
        float v1 = sy_c[lane + 32];
        float v2 = sy_c[lane + 64];
        float v3 = sy_c[lane + 96];
        warp_hadamard128_regs(v0, v1, v2, v3, lane);

        const float vals[4] = {v0, v1, v2, v3};
        float u[4];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
          const int idx = lane + (j << 5);
          const float y = vals[j] * s_w1_svh[idx];
          const float clamped = (clamp_scale > 0.0f)
              ? (clamp_scale * tanhf(y * inv_clamp_scale))
              : y;
          const float relu = fmaxf(0.0f, clamped);
          const float m_bf16 = __bfloat162float(__float2bfloat16(relu * relu));
          u[j] = m_bf16 * s_w2_suh[idx];
        }

        float u0 = u[0], u1 = u[1], u2 = u[2], u3 = u[3];
        warp_hadamard128_regs(u0, u1, u2, u3, lane);

        const __nv_bfloat16 b0 = __float2bfloat16(u0);
        const __nv_bfloat16 b1 = __float2bfloat16(u1);
        const __nv_bfloat16 b2 = __float2bfloat16(u2);
        const __nv_bfloat16 b3 = __float2bfloat16(u3);

        const int pos = epi_m_start + c;
        __nv_bfloat16* dst_rot = mid_rot + static_cast<int64_t>(pos) * N + epi_n_block;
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
          mid_sum[static_cast<int64_t>(pos) * n_blks + epi_n_blk] = blk_sum;
        }
      }
    }
    // Note: next iteration's `s_wid = atomicAdd(); __syncthreads();` drains all
    // epilogue SMEM reads before any metadata or sX writes occur.
  }
  if (use_pdl) pdl_launch_dependents();
}

// ============================================================================
// Path A Stage B2: Persistent Split-K TILE_M=16 Tensor-Core W2 Kernel
//   NOTE: "cutlass_" prefix enables CUDA 13.0+ ptxas SM120 LDS/HMMA interleaving.
//   __launch_bounds__(256, 3) -> <=80 regs/thread, 3 CTAs/SM = 24 warps/SM, 0/0/0 spills.
//   Total CTA SMEM = 10,240 B (4-stage dyn) + 1,284 B (static) = 11,524 B (~11.3 KiB).
//   - kNoAtomic == false: FP32 atomicAdd into L2-resident out_f32[tok, N]
//   - kNoAtomic == true:  lock-free coalesced store into partial[ks * R + orig_slot, N]
// ============================================================================
template <bool kNoAtomic>
__global__ __launch_bounds__(256, 3) void cutlass_fitq2_v3_tc_w2_kernel(
    const __nv_bfloat16* __restrict__ mid_rot,       // [R, K] (compacted sorted order)
    const float* __restrict__ mid_sum,               // [R, K / 128]
    const int32_t* __restrict__ sorted_dst_idx,      // sorted_orig_slot if kNoAtomic else sorted_tok_ids
    const float* __restrict__ sorted_weights,        // [R]
    const DecodeTile* __restrict__ tiles,            // [max_tiles]
    const int32_t* __restrict__ num_tiles,           // [1]
    int32_t* __restrict__ work_ctr,                  // [1]
    const uint32_t* __restrict__ w2_pool,
    const int64_t* __restrict__ w2_offsets,
    const int32_t* __restrict__ w2_codes,
    const float* __restrict__ w2_srow_u,             // [E, N]
    const __half* __restrict__ w2_svh,               // [E, N]
    float* __restrict__ out_buf,                     // out_f32 [M, N] or partial [k_splits * R, N]
    int R, int K, int N, int k_splits,
    bool use_pdl) {
  if (use_pdl) pdl_wait();
  if (ld_global_relaxed_gpu_i32(num_tiles) <= 0) {
    if (use_pdl) pdl_launch_dependents();
    return;
  }

  extern __shared__ __align__(16) uint8_t dyn_smem[];
  __nv_bfloat16* sX = reinterpret_cast<__nv_bfloat16*>(dyn_smem);
  float* s_epi = reinterpret_cast<float*>(dyn_smem);

  __shared__ int32_t s_wid;
  __shared__ int32_t s_n_blk;
  __shared__ int32_t s_ks;
  __shared__ int32_t s_m_len;
  __shared__ int32_t s_dst_idx[kTcTileM];
  __shared__ float s_weights[kTcTileM];
  __shared__ float s_sum_x[kTcTileM];
  __shared__ float s_srow_u[128];
  __shared__ float s_w2_svh[128];

  while (true) {
    const int tid = threadIdx.x;
    const int n_blks = N >> 7;
    const int nk_stride = n_blks * k_splits;
    if (tid == 0) {
      s_wid = atomicAdd(work_ctr, 1);
    }
    __syncthreads();
    const int wid = s_wid;
    if (wid >= ld_global_relaxed_gpu_i32(num_tiles) * nk_stride) break;

    const int tile_idx = wid / nk_stride;
    const int rem = wid - tile_idx * nk_stride;
    const int ks = rem / n_blks;
    const int n_blk = rem - ks * n_blks;
    const int n_block = n_blk << 7;
    const int k_part = K / k_splits;
    const int k_off = ks * k_part;
    const int kb_start = k_off >> 7;
    const int kb_part = k_part >> 7;

    const DecodeTile tile = tiles[tile_idx];
    const int e = tile.expert;
    const int m_start = tile.m_start;
    const int m_len = tile.m_len;

    if (tid == 0) {
      s_n_blk = n_blk;
      s_ks = ks;
      s_m_len = m_len;
    }
    if (tid < m_len) {
      const int pos = m_start + tid;
      s_dst_idx[tid] = sorted_dst_idx[pos];
      s_weights[tid] = sorted_weights[pos];
      const float* ms = mid_sum + static_cast<int64_t>(pos) * (K >> 7) + kb_start;
      float s = 0.0f;
      for (int kb = 0; kb < kb_part; ++kb) {
        s += ms[kb];
      }
      s_sum_x[tid] = s;
    }
    if (tid < 128) {
      const int64_t row_off = static_cast<int64_t>(e) * N + n_block + tid;
      s_srow_u[tid] = __ldg(w2_srow_u + row_off);
      s_w2_svh[tid] = __half2float(__ldg(w2_svh + row_off));
    }
    __syncthreads();

    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int n_tile = (n_blk << 3) + warp;
    const int code = __ldg(w2_codes + e);
    const uint32_t* exp_base = w2_pool + __ldg(w2_offsets + e);
    const int64_t tile_off = static_cast<int64_t>(n_tile) * (K >> 4) + (k_off >> 4);

    float acc0[4], acc1[4];
    const float centre = fitq2_v3_tc_gemm_dispatch<false>(
        code, exp_base, tile_off,
        mid_rot, nullptr, sX, m_start, m_len, (m_len + 7) >> 3,
        K, k_off, k_part, tid, lane, acc0, acc1);

    // Reload CTA-uniform metadata from SMEM so they are not held live across K-loop!
    const int epi_m_len = s_m_len;
    const int epi_n_block = s_n_blk << 7;
    const int epi_ks = s_ks;
    const int epi_n_m8 = (epi_m_len + 7) >> 3;
    const int gid = lane >> 2;
    const int tid4 = lane & 3;
    const int r_lo = (warp << 4) + gid;
    const int r_hi = r_lo + 8;
    const float sr_lo = s_srow_u[r_lo];
    const float sr_hi = s_srow_u[r_hi];

    // Single-barrier batched epilogue for both n_m8=1 and n_m8=2 (16*132*4 = 8448 B).
    {
      const int c0 = tid4 << 1;
      const int c1 = c0 + 1;
      const float sx0 = (c0 < epi_m_len) ? s_sum_x[c0] : 0.0f;
      const float sx1 = (c1 < epi_m_len) ? s_sum_x[c1] : 0.0f;
      s_epi[(c0) * kTcEpiStride + r_lo] = (acc0[0] - centre * sx0) * sr_lo;
      s_epi[(c1) * kTcEpiStride + r_lo] = (acc0[1] - centre * sx1) * sr_lo;
      s_epi[(c0) * kTcEpiStride + r_hi] = (acc0[2] - centre * sx0) * sr_hi;
      s_epi[(c1) * kTcEpiStride + r_hi] = (acc0[3] - centre * sx1) * sr_hi;
    }
    if (epi_n_m8 > 1) {
      const int c0 = 8 + (tid4 << 1);
      const int c1 = c0 + 1;
      const float sx0 = (c0 < epi_m_len) ? s_sum_x[c0] : 0.0f;
      const float sx1 = (c1 < epi_m_len) ? s_sum_x[c1] : 0.0f;
      s_epi[(c0) * kTcEpiStride + r_lo] = (acc1[0] - centre * sx0) * sr_lo;
      s_epi[(c1) * kTcEpiStride + r_lo] = (acc1[1] - centre * sx1) * sr_lo;
      s_epi[(c0) * kTcEpiStride + r_hi] = (acc1[2] - centre * sx0) * sr_hi;
      s_epi[(c1) * kTcEpiStride + r_hi] = (acc1[3] - centre * sx1) * sr_hi;
    }
    __syncthreads();

    for (int mi = 0; mi < epi_n_m8; ++mi) {
      const int c = (mi << 3) + warp;
      if (c < epi_m_len) {
        const float* sy_c = s_epi + c * kTcEpiStride;
        float v0 = sy_c[lane];
        float v1 = sy_c[lane + 32];
        float v2 = sy_c[lane + 64];
        float v3 = sy_c[lane + 96];
        warp_hadamard128_regs(v0, v1, v2, v3, lane);

        const float rw = s_weights[c];
        const int dst_row = s_dst_idx[c];
        const float vals[4] = {v0 * rw, v1 * rw, v2 * rw, v3 * rw};
        if constexpr (kNoAtomic) {
          float* dst = out_buf + (static_cast<int64_t>(epi_ks) * R + dst_row) * N + epi_n_block;
          #pragma unroll
          for (int j = 0; j < 4; ++j) {
            const int idx = lane + (j << 5);
            dst[idx] = vals[j] * s_w2_svh[idx];
          }
        } else {
          float* dst = out_buf + static_cast<int64_t>(dst_row) * N + epi_n_block;
          #pragma unroll
          for (int j = 0; j < 4; ++j) {
            const int idx = lane + (j << 5);
            atomicAdd(&dst[idx], vals[j] * s_w2_svh[idx]);
          }
        }
      }
    }
    // Note: next iteration's `s_wid = atomicAdd(); __syncthreads();` drains all
    // epilogue SMEM reads before any metadata or sX writes occur.
  }
  if (use_pdl) pdl_launch_dependents();
}

// ============================================================================
// Path A Stage B1 (Non-Persistent, max_ctas == 0): TILE_M=16 Tensor-Core W1 Kernel
//   NOTE: "cutlass_" prefix enables CUDA 13.0+ ptxas SM120 LDS/HMMA interleaving.
//   Eliminating the persistent while(true) loop eliminates LICM register pressure,
//   unlocking 64 regs = 4 CTAs/SM (32 warps/SM) on the 1D w1_suh hot path with 0/0/0 spills!
//   Grid: (I / 128, max_tiles), Block: 256 (8 warps = 128 output rows).
// ============================================================================
template <bool kIndexedX, int kMinBlocks = (kIndexedX ? 4 : 3)>
__global__ __launch_bounds__(256, kMinBlocks) void cutlass_fitq2_v3_tc_w1_np_kernel(
    const __nv_bfloat16* __restrict__ x_rot,         // [M, K] if kIndexedX else [R, K]
    const float* __restrict__ sum_x,                 // [M] if kIndexedX else [R]
    const int32_t* __restrict__ sorted_tok_ids,      // [R]
    const DecodeTile* __restrict__ tiles,            // [max_tiles]
    const int32_t* __restrict__ num_tiles,           // [1]
    const uint32_t* __restrict__ w1_pool,
    const int64_t* __restrict__ w1_offsets,
    const int32_t* __restrict__ w1_codes,
    const float* __restrict__ w1_srow_u,             // [E, N]
    const __half* __restrict__ w1_svh,               // [E, N] (output_mask baked in)
    const __half* __restrict__ w2_suh,               // [E, N] or [N]
    bool w2_suh_shared,
    __nv_bfloat16* __restrict__ mid_rot,             // [R, N] (compacted sorted order)
    float* __restrict__ mid_sum,                     // [R, N / 128]
    int K, int N,
    float clamp_scale, float inv_clamp_scale,
    bool use_pdl) {
  if (use_pdl) pdl_wait();
  const int tile_idx = blockIdx.y;
  if (tile_idx >= ld_global_relaxed_gpu_i32(num_tiles)) {
    if (use_pdl) pdl_launch_dependents();
    return;
  }

  const DecodeTile tile = tiles[tile_idx];
  const int e = tile.expert;
  const int m_start = tile.m_start;
  const int m_len = tile.m_len;
  const int n_m8 = (m_len + 7) >> 3;

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int n_blk = blockIdx.x;
  const int n_block = n_blk << 7;
  const int n_tile = (n_blk << 3) + warp;

  extern __shared__ __align__(16) uint8_t dyn_smem[];
  __nv_bfloat16* sX = reinterpret_cast<__nv_bfloat16*>(dyn_smem);
  float* s_epi = reinterpret_cast<float*>(dyn_smem);

  __shared__ int32_t s_tok_ids[kTcTileM];
  __shared__ float s_sum_x[kTcTileM];

  if (tid < m_len) {
    if constexpr (kIndexedX) {
      const int tok = sorted_tok_ids[m_start + tid];
      s_tok_ids[tid] = tok;
      s_sum_x[tid] = sum_x[tok];
    } else {
      s_tok_ids[tid] = m_start + tid;
      s_sum_x[tid] = sum_x[m_start + tid];
    }
  }
  const int code = __ldg(w1_codes + e);
  const uint32_t* exp_base = w1_pool + __ldg(w1_offsets + e);
  __syncthreads();

  const int64_t tile_off = static_cast<int64_t>(n_tile) * (K >> 4);
  float acc0[4], acc1[4];
  const float centre = fitq2_v3_tc_gemm_dispatch<kIndexedX>(
      code, exp_base, tile_off,
      x_rot, s_tok_ids, sX, m_start, m_len, n_m8,
      K, 0, K, tid, lane, acc0, acc1);

  const int gid = lane >> 2;
  const int tid4 = lane & 3;
  const int r_lo = (warp << 4) + gid;
  const int r_hi = r_lo + 8;
  const float* sr_base = w1_srow_u + static_cast<int64_t>(e) * N + n_block;
  const float sr_lo = __ldg(sr_base + r_lo);
  const float sr_hi = __ldg(sr_base + r_hi);

  // Single-barrier batched epilogue for both n_m8=1 and n_m8=2 (16*132*4 = 8448 B).
  {
    const int c0 = tid4 << 1;
    const int c1 = c0 + 1;
    const float sx0 = (c0 < m_len) ? s_sum_x[c0] : 0.0f;
    const float sx1 = (c1 < m_len) ? s_sum_x[c1] : 0.0f;
    s_epi[c0 * kTcEpiStride + r_lo] = (acc0[0] - centre * sx0) * sr_lo;
    s_epi[c1 * kTcEpiStride + r_lo] = (acc0[1] - centre * sx1) * sr_lo;
    s_epi[c0 * kTcEpiStride + r_hi] = (acc0[2] - centre * sx0) * sr_hi;
    s_epi[c1 * kTcEpiStride + r_hi] = (acc0[3] - centre * sx1) * sr_hi;
  }
  if (n_m8 > 1) {
    const int c0 = 8 + (tid4 << 1);
    const int c1 = c0 + 1;
    const float sx0 = (c0 < m_len) ? s_sum_x[c0] : 0.0f;
    const float sx1 = (c1 < m_len) ? s_sum_x[c1] : 0.0f;
    s_epi[c0 * kTcEpiStride + r_lo] = (acc1[0] - centre * sx0) * sr_lo;
    s_epi[c1 * kTcEpiStride + r_lo] = (acc1[1] - centre * sx1) * sr_lo;
    s_epi[c0 * kTcEpiStride + r_hi] = (acc1[2] - centre * sx0) * sr_hi;
    s_epi[c1 * kTcEpiStride + r_hi] = (acc1[3] - centre * sx1) * sr_hi;
  }
  __syncthreads();

  const int n_blks = N >> 7;
  const __half* svh_row = w1_svh + static_cast<int64_t>(e) * N + n_block;
  const __half* w2_suh_row = w2_suh_shared
      ? (w2_suh + n_block)
      : (w2_suh + static_cast<int64_t>(e) * N + n_block);

  for (int mi = 0; mi < n_m8; ++mi) {
    const int c = (mi << 3) + warp;
    if (c < m_len) {
      const float* sy_c = s_epi + c * kTcEpiStride;
      float v0 = sy_c[lane];
      float v1 = sy_c[lane + 32];
      float v2 = sy_c[lane + 64];
      float v3 = sy_c[lane + 96];
      warp_hadamard128_regs(v0, v1, v2, v3, lane);

      const float vals[4] = {v0, v1, v2, v3};
      float u[4];
      #pragma unroll
      for (int j = 0; j < 4; ++j) {
        const int idx = lane + (j << 5);
        const float y = vals[j] * __half2float(__ldg(svh_row + idx));
        const float clamped = (clamp_scale > 0.0f)
            ? (clamp_scale * tanhf(y * inv_clamp_scale))
            : y;
        const float relu = fmaxf(0.0f, clamped);
        const float m_bf16 = __bfloat162float(__float2bfloat16(relu * relu));
        u[j] = m_bf16 * __half2float(__ldg(w2_suh_row + idx));
      }

      float u0 = u[0], u1 = u[1], u2 = u[2], u3 = u[3];
      warp_hadamard128_regs(u0, u1, u2, u3, lane);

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
        mid_sum[static_cast<int64_t>(pos) * n_blks + n_blk] = blk_sum;
      }
    }
  }
  if (use_pdl) pdl_launch_dependents();
}

// ============================================================================
// Path A Stage B2 (Non-Persistent, max_ctas == 0): Split-K TILE_M=16 Tensor-Core W2 Kernel
//   NOTE: "cutlass_" prefix enables CUDA 13.0+ ptxas SM120 LDS/HMMA interleaving.
//   __launch_bounds__(256, 4) -> 64 regs = 4 CTAs/SM (32 warps/SM), 0/0/0 spills!
//   Tile-major Grid: (H / 128, k_splits, max_tiles) keeps heavy tiles first across
//   all splits, maximizes mid_rot L2 reuse, and puts empty tail tiles at the end.
// ============================================================================
template <bool kNoAtomic>
__global__ __launch_bounds__(256, 4) void cutlass_fitq2_v3_tc_w2_np_kernel(
    const __nv_bfloat16* __restrict__ mid_rot,       // [R, K] (compacted sorted order)
    const float* __restrict__ mid_sum,               // [R, K / 128]
    const int32_t* __restrict__ sorted_dst_idx,      // sorted_orig_slot if kNoAtomic else sorted_tok_ids
    const float* __restrict__ sorted_weights,        // [R]
    const DecodeTile* __restrict__ tiles,            // [max_tiles]
    const int32_t* __restrict__ num_tiles,           // [1]
    const uint32_t* __restrict__ w2_pool,
    const int64_t* __restrict__ w2_offsets,
    const int32_t* __restrict__ w2_codes,
    const float* __restrict__ w2_srow_u,             // [E, N]
    const __half* __restrict__ w2_svh,               // [E, N]
    float* __restrict__ out_buf,                     // out_f32 [M, N] or partial [k_splits * R, N]
    int R, int K, int N, int k_splits,
    bool use_pdl) {
  if (use_pdl) pdl_wait();
  const int tile_idx = blockIdx.z;
  if (tile_idx >= ld_global_relaxed_gpu_i32(num_tiles)) {
    if (use_pdl) pdl_launch_dependents();
    return;
  }

  const DecodeTile tile = tiles[tile_idx];
  const int e = tile.expert;
  const int m_start = tile.m_start;
  const int m_len = tile.m_len;
  const int n_m8 = (m_len + 7) >> 3;

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int n_blk = blockIdx.x;
  const int n_block = n_blk << 7;
  const int n_tile = (n_blk << 3) + warp;
  const int ks = blockIdx.y;
  const int k_part = K / k_splits;
  const int k_off = ks * k_part;

  extern __shared__ __align__(16) uint8_t dyn_smem[];
  __nv_bfloat16* sX = reinterpret_cast<__nv_bfloat16*>(dyn_smem);
  float* s_epi = reinterpret_cast<float*>(dyn_smem);

  __shared__ int32_t s_dst_idx[kTcTileM];
  __shared__ float s_weights[kTcTileM];
  __shared__ float s_sum_x[kTcTileM];

  if (tid < m_len) {
    const int pos = m_start + tid;
    s_dst_idx[tid] = sorted_dst_idx[pos];
    s_weights[tid] = sorted_weights[pos];
    const float* ms = mid_sum + static_cast<int64_t>(pos) * (K >> 7) + (k_off >> 7);
    const int kb_part = k_part >> 7;
    float s = 0.0f;
    for (int kb = 0; kb < kb_part; ++kb) {
      s += ms[kb];
    }
    s_sum_x[tid] = s;
  }
  const int code = __ldg(w2_codes + e);
  const uint32_t* exp_base = w2_pool + __ldg(w2_offsets + e);
  __syncthreads();

  const int64_t tile_off = static_cast<int64_t>(n_tile) * (K >> 4) + (k_off >> 4);
  float acc0[4], acc1[4];
  const float centre = fitq2_v3_tc_gemm_dispatch<false>(
      code, exp_base, tile_off,
      mid_rot, nullptr, sX, m_start, m_len, n_m8,
      K, k_off, k_part, tid, lane, acc0, acc1);

  const int gid = lane >> 2;
  const int tid4 = lane & 3;
  const int r_lo = (warp << 4) + gid;
  const int r_hi = r_lo + 8;
  const float* sr_base = w2_srow_u + static_cast<int64_t>(e) * N + n_block;
  const float sr_lo = __ldg(sr_base + r_lo);
  const float sr_hi = __ldg(sr_base + r_hi);

  // Single-barrier batched epilogue for both n_m8=1 and n_m8=2 (16*132*4 = 8448 B).
  {
    const int c0 = tid4 << 1;
    const int c1 = c0 + 1;
    const float sx0 = (c0 < m_len) ? s_sum_x[c0] : 0.0f;
    const float sx1 = (c1 < m_len) ? s_sum_x[c1] : 0.0f;
    s_epi[c0 * kTcEpiStride + r_lo] = (acc0[0] - centre * sx0) * sr_lo;
    s_epi[c1 * kTcEpiStride + r_lo] = (acc0[1] - centre * sx1) * sr_lo;
    s_epi[c0 * kTcEpiStride + r_hi] = (acc0[2] - centre * sx0) * sr_hi;
    s_epi[c1 * kTcEpiStride + r_hi] = (acc0[3] - centre * sx1) * sr_hi;
  }
  if (n_m8 > 1) {
    const int c0 = 8 + (tid4 << 1);
    const int c1 = c0 + 1;
    const float sx0 = (c0 < m_len) ? s_sum_x[c0] : 0.0f;
    const float sx1 = (c1 < m_len) ? s_sum_x[c1] : 0.0f;
    s_epi[c0 * kTcEpiStride + r_lo] = (acc1[0] - centre * sx0) * sr_lo;
    s_epi[c1 * kTcEpiStride + r_lo] = (acc1[1] - centre * sx1) * sr_lo;
    s_epi[c0 * kTcEpiStride + r_hi] = (acc1[2] - centre * sx0) * sr_hi;
    s_epi[c1 * kTcEpiStride + r_hi] = (acc1[3] - centre * sx1) * sr_hi;
  }
  __syncthreads();

  const __half* svh_row = w2_svh + static_cast<int64_t>(e) * N + n_block;
  for (int mi = 0; mi < n_m8; ++mi) {
    const int c = (mi << 3) + warp;
    if (c < m_len) {
      const float* sy_c = s_epi + c * kTcEpiStride;
      float v0 = sy_c[lane];
      float v1 = sy_c[lane + 32];
      float v2 = sy_c[lane + 64];
      float v3 = sy_c[lane + 96];
      warp_hadamard128_regs(v0, v1, v2, v3, lane);

      const float rw = s_weights[c];
      const int dst_row = s_dst_idx[c];
      const float vals[4] = {v0 * rw, v1 * rw, v2 * rw, v3 * rw};
      if constexpr (kNoAtomic) {
        float* dst = out_buf + (static_cast<int64_t>(ks) * R + dst_row) * N + n_block;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
          const int idx = lane + (j << 5);
          dst[idx] = vals[j] * __half2float(__ldg(svh_row + idx));
        }
      } else {
        float* dst = out_buf + static_cast<int64_t>(dst_row) * N + n_block;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
          const int idx = lane + (j << 5);
          atomicAdd(&dst[idx], vals[j] * __half2float(__ldg(svh_row + idx)));
        }
      }
    }
  }
  if (use_pdl) pdl_launch_dependents();
}

// ============================================================================
// PATH B: Small-M SIMT Pipeline (M < tc_min_m)
//   - BF16 x_rot & mid_rot (halved HBM/L2 traffic, exact sum_x/mid_sum)
//   - K-staged BF16 SMEM (512 BF16/stage for W2, <=1024 for W1) + aliased sy
//     -> W2 SMEM <= 4.0 KiB, W1 SMEM <= 6.0 KiB (H=768) -> 6 CTAs/SM!
//   - Persistent dynamic queue for M > 1 (do_group=true) -> 0 empty CTAs
//   - Supports no_atomic_w2 in {0, 1}
// ============================================================================
struct alignas(16) WorkItem {
  int32_t expert;
  int32_t count;
  int32_t pad0;
  int32_t pad1;
  int32_t assign[4];
};

__global__ void fitq2_v3_simt_stage0_kernel(
    const __nv_bfloat16* __restrict__ x,          // [M, H]
    const __half* __restrict__ w1_suh,            // [H] if 1D shared, else nullptr
    __nv_bfloat16* __restrict__ x_rot,            // [M, H] if 1D shared, else nullptr
    float* __restrict__ sum_x,                    // [M] if 1D shared, else nullptr
    float* __restrict__ out_f32,                  // [M, H] if atomic W2, else nullptr
    const int32_t* __restrict__ topk_ids,         // [R] (used if do_group)
    int32_t* __restrict__ sorted_assign,          // [R] (used if do_group)
    WorkItem* __restrict__ worklist,              // [W_max] (used if do_group)
    int32_t* __restrict__ num_work,               // [1] (used if do_group)
    int32_t* __restrict__ work_ctrs,              // [2] (used if do_group)
    int M, int H, int R, int E) {
  const int bid = blockIdx.x;
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;

  extern __shared__ uint8_t raw_smem[];

  if (bid < M) {
    if (out_f32 != nullptr) {
      float4* out4 = reinterpret_cast<float4*>(out_f32 + static_cast<int64_t>(bid) * H);
      const int h4 = H >> 2;
      const float4 z4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
      for (int i = tid; i < h4; i += blockDim.x) {
        out4[i] = z4;
      }
    }
    if (w1_suh != nullptr) {
      float* sx = reinterpret_cast<float*>(raw_smem);
      const __nv_bfloat16* x_row = x + static_cast<int64_t>(bid) * H;
      for (int i = tid; i < H; i += blockDim.x) {
        sx[i] = __bfloat162float(__ldg(x_row + i)) * __half2float(__ldg(w1_suh + i));
      }
      hadamard128_smem_inplace(sx, H);
      store_bf16_and_sum(
          sx, x_rot + static_cast<int64_t>(bid) * H, sum_x + bid, H, tid, warp, lane);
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
      s_cursor[e]   = running_a + warp_tot_a[warp] + (inc_a - v_a);
      s_work_off[e] = running_w + warp_tot_w[warp] + (inc_w - v_w);
    }
    running_a += chunk_sum_a;
    running_w += chunk_sum_w;
    __syncthreads();
  }

  if (tid == 0) {
    *num_work = running_w;
    work_ctrs[0] = 0;
    work_ctrs[1] = 0;
  }

  for (int i = tid; i < R; i += blockDim.x) {
    const int32_t e = __ldg(topk_ids + i);
    if (e >= 0 && e < E) {
      const int32_t pos = atomicAdd(&s_cursor[e], 1);
      sorted_assign[pos] = i;
    }
  }
  __syncthreads();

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

// Optional Stage A2 (Path B, only when w1_suh is 2D [E, H]): per-slot pre-rotation
__global__ void fitq2_v3_simt_prerot_2d_kernel(
    const __nv_bfloat16* __restrict__ x,          // [M, H]
    const __half* __restrict__ w1_suh,            // [E, H]
    const int32_t* __restrict__ topk_ids,         // [R]
    __nv_bfloat16* __restrict__ x_rot_slot,       // [R, H]
    float* __restrict__ sum_x_slot,               // [R]
    int topk, int H, int E) {
  const int slot = blockIdx.x;
  const int e = __ldg(topk_ids + slot);
  if (e < 0 || e >= E) return;

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int tok = slot / topk;

  extern __shared__ float sx[];
  const __nv_bfloat16* x_row = x + static_cast<int64_t>(tok) * H;
  const __half* suh_row = w1_suh + static_cast<int64_t>(e) * H;
  for (int i = tid; i < H; i += blockDim.x) {
    sx[i] = __bfloat162float(__ldg(x_row + i)) * __half2float(__ldg(suh_row + i));
  }
  hadamard128_smem_inplace(sx, H);
  store_bf16_and_sum(
      sx, x_rot_slot + static_cast<int64_t>(slot) * H, sum_x_slot + slot, H, tid, warp, lane);
}

// K-staged BF16 SIMT dot product with software-pipelined K16 packed loads and aliased sy store.
template <int kCode, int kT, bool kStreamingW>
__device__ __forceinline__ void fitq2_v3_simt_k_staged_dot(
    const uint32_t* __restrict__ exp_ntile_base,
    const __nv_bfloat16* __restrict__ x_base,
    const int32_t* __restrict__ s_row_idx,
    __nv_bfloat16* __restrict__ sx,
    float* __restrict__ sy,
    int K_full,
    int k_off_base,
    int k_part,
    int k_stage_cap,
    int tid,
    int lane,
    int warp,
    const float* __restrict__ s_sx_sum,
    const float* __restrict__ sr) {
  using S = Fq2Spec<kCode>;
  const LaneTileAddr<kCode> addr(lane);
  const int k_sub = (lane & 3) * 4;

  float acc_lo[kT];
  float acc_hi[kT];
  #pragma unroll
  for (int t = 0; t < kT; ++t) {
    acc_lo[t] = 0.0f;
    acc_hi[t] = 0.0f;
  }

  for (int k_stage = 0; k_stage < k_part; k_stage += k_stage_cap) {
    const int k_chunk = (k_part - k_stage < k_stage_cap) ? (k_part - k_stage) : k_stage_cap;
    const int k_chunk_u4 = k_chunk >> 3;  // 8 BF16 per uint4

    if (k_chunk == 512) {
      // Fast division-free cooperative load: 64 uint4s per row, up to 256 threads in 1 step!
      if (tid < (kT << 6)) {
        const int t = tid >> 6;
        const int c8 = tid & 63;
        const int row_idx = s_row_idx[t];
        const uint4 v = __ldg(reinterpret_cast<const uint4*>(
            x_base + static_cast<int64_t>(row_idx) * K_full + k_off_base + k_stage + (c8 << 3)));
        *reinterpret_cast<uint4*>(sx + t * k_stage_cap + (c8 << 3)) = v;
      }
    } else {
      #pragma unroll
      for (int t = 0; t < kT; ++t) {
        const int row_idx = s_row_idx[t];
        const uint4* src4 = reinterpret_cast<const uint4*>(
            x_base + static_cast<int64_t>(row_idx) * K_full + k_off_base + k_stage);
        uint4* dst4 = reinterpret_cast<uint4*>(sx + t * k_stage_cap);
        for (int c8 = tid; c8 < k_chunk_u4; c8 += 256) {
          dst4[c8] = __ldg(src4 + c8);
        }
      }
    }
    __syncthreads();

    const int kt_chunk = k_chunk >> 4;
    const int kt_base = k_stage >> 4;
    if (kt_chunk > 0) {
      uint32_t w_cur = (lane < S::kW)
          ? ld_fitq2_w<kStreamingW>(exp_ntile_base + static_cast<int64_t>(kt_base) * S::kW + lane)
          : 0u;
      for (int lkt = 0; lkt < kt_chunk; ++lkt) {
        uint32_t w_next = 0u;
        if (lkt + 1 < kt_chunk && lane < S::kW) {
          w_next = ld_fitq2_w<kStreamingW>(
              exp_ntile_base + static_cast<int64_t>(kt_base + lkt + 1) * S::kW + lane);
        }

        uint32_t w_lo, w_hi;
        addr.decode_pair_reg(w_cur, w_lo, w_hi);

        const int k_off_local = (lkt << 4) + k_sub;
        if constexpr (kT == 1) {
          const uint2 xraw = *reinterpret_cast<const uint2*>(sx + k_off_local);
          const float2 fx0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xraw.x));
          const float2 fx1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xraw.y));
          acc_lo[0] = fmaf(static_cast<float>(w_lo & 0xFFu), fx0.x, acc_lo[0]);
          acc_lo[0] = fmaf(static_cast<float>((w_lo >> 8) & 0xFFu), fx0.y, acc_lo[0]);
          acc_lo[0] = fmaf(static_cast<float>((w_lo >> 16) & 0xFFu), fx1.x, acc_lo[0]);
          acc_lo[0] = fmaf(static_cast<float>((w_lo >> 24) & 0xFFu), fx1.y, acc_lo[0]);

          acc_hi[0] = fmaf(static_cast<float>(w_hi & 0xFFu), fx0.x, acc_hi[0]);
          acc_hi[0] = fmaf(static_cast<float>((w_hi >> 8) & 0xFFu), fx0.y, acc_hi[0]);
          acc_hi[0] = fmaf(static_cast<float>((w_hi >> 16) & 0xFFu), fx1.x, acc_hi[0]);
          acc_hi[0] = fmaf(static_cast<float>((w_hi >> 24) & 0xFFu), fx1.y, acc_hi[0]);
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
            const uint2 xraw = *reinterpret_cast<const uint2*>(
                sx + t * k_stage_cap + k_off_local);
            const float2 fx0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xraw.x));
            const float2 fx1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xraw.y));
            acc_lo[t] = fmaf(b_lo0, fx0.x, acc_lo[t]);
            acc_lo[t] = fmaf(b_lo1, fx0.y, acc_lo[t]);
            acc_lo[t] = fmaf(b_lo2, fx1.x, acc_lo[t]);
            acc_lo[t] = fmaf(b_lo3, fx1.y, acc_lo[t]);

            acc_hi[t] = fmaf(b_hi0, fx0.x, acc_hi[t]);
            acc_hi[t] = fmaf(b_hi1, fx0.y, acc_hi[t]);
            acc_hi[t] = fmaf(b_hi2, fx1.x, acc_hi[t]);
            acc_hi[t] = fmaf(b_hi3, fx1.y, acc_hi[t]);
          }
        }
        w_cur = w_next;
      }
    }
    // Synchronize before next K-stage overwrites sx OR before sy (aliased with sx) is written!
    __syncthreads();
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
__device__ __forceinline__ void fitq2_v3_simt_dispatch_code(
    int code,
    const uint32_t* __restrict__ exp_base,
    int64_t tile_off,
    const __nv_bfloat16* __restrict__ x_base,
    const int32_t* __restrict__ s_row_idx,
    __nv_bfloat16* __restrict__ sx,
    float* __restrict__ sy,
    int K_full,
    int k_off_base,
    int k_part,
    int k_stage_cap,
    int tid,
    int lane,
    int warp,
    const float* __restrict__ s_sx_sum,
    const float* __restrict__ sr) {
  switch (code) {
    case kFq2p5:
      fitq2_v3_simt_k_staged_dot<kFq2p5, kT, kStreamingW>(
          exp_base + tile_off * 20, x_base, s_row_idx, sx, sy,
          K_full, k_off_base, k_part, k_stage_cap, tid, lane, warp, s_sx_sum, sr);
      break;
    case kFq3:
      fitq2_v3_simt_k_staged_dot<kFq3, kT, kStreamingW>(
          exp_base + tile_off * 24, x_base, s_row_idx, sx, sy,
          K_full, k_off_base, k_part, k_stage_cap, tid, lane, warp, s_sx_sum, sr);
      break;
    case kFq3p5:
      fitq2_v3_simt_k_staged_dot<kFq3p5, kT, kStreamingW>(
          exp_base + tile_off * 28, x_base, s_row_idx, sx, sy,
          K_full, k_off_base, k_part, k_stage_cap, tid, lane, warp, s_sx_sum, sr);
      break;
    case kFq4:
      fitq2_v3_simt_k_staged_dot<kFq4, kT, kStreamingW>(
          exp_base + tile_off * 32, x_base, s_row_idx, sx, sy,
          K_full, k_off_base, k_part, k_stage_cap, tid, lane, warp, s_sx_sum, sr);
      break;
  }
}

// ============================================================================
// Path B Stage B1: Small-M SIMT W1 Kernel (BF16 x_rot -> BF16 mid_rot + mid_sum)
// ============================================================================
template <bool kGrouped, bool kSharedW1Suh, int kMinBlocks = (kGrouped ? 2 : 4)>
__global__ __launch_bounds__(256, kMinBlocks) void fitq2_v3_simt_w1_kernel(
    const __nv_bfloat16* __restrict__ x_rot,         // [M, K] if kSharedW1Suh else [R, K]
    const float* __restrict__ sum_x,                 // [M] if kSharedW1Suh else [R]
    const int32_t* __restrict__ topk_ids,            // [R] (used if !kGrouped)
    const WorkItem* __restrict__ worklist,           // [W_max] (used if kGrouped)
    const int32_t* __restrict__ num_work,            // [1] (used if kGrouped)
    int32_t* __restrict__ work_ctr,                  // [1] (used if kGrouped)
    const uint32_t* __restrict__ w1_pool,
    const int64_t* __restrict__ w1_offsets,
    const int32_t* __restrict__ w1_codes,
    const float* __restrict__ w1_srow_u,             // [E, N]
    const __half* __restrict__ w1_svh,               // [E, N]
    const __half* __restrict__ w2_suh,               // [E, N] or [N]
    bool w2_suh_shared,
    __nv_bfloat16* __restrict__ mid_rot,             // [R, N]
    float* __restrict__ mid_sum,                     // [R, N / 128]
    int topk, int K, int N, int E, int k_stage_cap,
    float clamp_scale, float inv_clamp_scale) {
  constexpr int kMaxT = kGrouped ? 4 : 1;

  const int n_blks = N >> 7;
  const int k_tiles = K >> 4;
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;

  extern __shared__ __align__(16) uint8_t dyn_smem[];
  __nv_bfloat16* sx = reinterpret_cast<__nv_bfloat16*>(dyn_smem);
  float* sy = reinterpret_cast<float*>(dyn_smem);

  __shared__ int32_t s_wid;
  __shared__ int32_t s_assigns[kMaxT];
  __shared__ int32_t s_row_idx[kMaxT];
  __shared__ float s_sx_sum[kMaxT];

  int total_work = 1;
  if constexpr (kGrouped) {
    total_work = __ldg(num_work) * n_blks;
    if (total_work <= 0) return;
  }

  while (true) {
    int n_blk, e, t_count;
    if constexpr (kGrouped) {
      if (tid == 0) {
        s_wid = atomicAdd(work_ctr, 1);
      }
      __syncthreads();
      const int wid = s_wid;
      if (wid >= total_work) break;

      const int w_idx = wid / n_blks;
      n_blk = wid - w_idx * n_blks;
      const WorkItem* item_ptr = worklist + w_idx;
      e = __ldg(&item_ptr->expert);
      t_count = __ldg(&item_ptr->count);
      if (tid < t_count) {
        const int a = __ldg(&item_ptr->assign[tid]);
        const int row_i = kSharedW1Suh ? (a / topk) : a;
        s_assigns[tid] = a;
        s_row_idx[tid] = row_i;
        s_sx_sum[tid] = __ldg(sum_x + row_i);
      }
      __syncthreads();
    } else {
      n_blk = blockIdx.x;
      const int a0 = blockIdx.y;
      e = __ldg(topk_ids + a0);
      if (e < 0 || e >= E) return;
      t_count = 1;
      if (tid == 0) {
        const int row_i = kSharedW1Suh ? (a0 / topk) : a0;
        s_assigns[0] = a0;
        s_row_idx[0] = row_i;
        s_sx_sum[0] = __ldg(sum_x + row_i);
      }
      __syncthreads();
    }

    const int n_block = n_blk << 7;
    const int n_tile = (n_blk << 3) + warp;
    const int code = __ldg(w1_codes + e);
    const uint32_t* exp_base = w1_pool + __ldg(w1_offsets + e);
    const int64_t tile_off = static_cast<int64_t>(n_tile) * k_tiles;
    const float* sr = w1_srow_u + static_cast<int64_t>(e) * N + n_tile * 16;

    if constexpr (kGrouped) {
      switch (t_count) {
        case 1:
          fitq2_v3_simt_dispatch_code<1, true>(
              code, exp_base, tile_off, x_rot, s_row_idx, sx, sy,
              K, 0, K, k_stage_cap, tid, lane, warp, s_sx_sum, sr);
          break;
        case 2:
          fitq2_v3_simt_dispatch_code<2, true>(
              code, exp_base, tile_off, x_rot, s_row_idx, sx, sy,
              K, 0, K, k_stage_cap, tid, lane, warp, s_sx_sum, sr);
          break;
        case 3:
          fitq2_v3_simt_dispatch_code<3, true>(
              code, exp_base, tile_off, x_rot, s_row_idx, sx, sy,
              K, 0, K, k_stage_cap, tid, lane, warp, s_sx_sum, sr);
          break;
        case 4:
          fitq2_v3_simt_dispatch_code<4, true>(
              code, exp_base, tile_off, x_rot, s_row_idx, sx, sy,
              K, 0, K, k_stage_cap, tid, lane, warp, s_sx_sum, sr);
          break;
      }
    } else {
      fitq2_v3_simt_dispatch_code<1, false>(
          code, exp_base, tile_off, x_rot, s_row_idx, sx, sy,
          K, 0, K, k_stage_cap, tid, lane, warp, s_sx_sum, sr);
    }
    __syncthreads();

    if (warp < t_count) {
      const float* sy_t = sy + warp * 128;
      float v0 = sy_t[lane];
      float v1 = sy_t[lane + 32];
      float v2 = sy_t[lane + 64];
      float v3 = sy_t[lane + 96];
      warp_hadamard128_regs(v0, v1, v2, v3, lane);

      const float vals[4] = {v0, v1, v2, v3};
      const __half* svh_row = w1_svh + static_cast<int64_t>(e) * N + n_block;
      const __half* w2_suh_row = w2_suh_shared
          ? (w2_suh + n_block)
          : (w2_suh + static_cast<int64_t>(e) * N + n_block);

      float u[4];
      #pragma unroll
      for (int j = 0; j < 4; ++j) {
        const int idx = lane + (j << 5);
        const float y = vals[j] * __half2float(__ldg(svh_row + idx));
        const float clamped = (clamp_scale > 0.0f)
            ? (clamp_scale * tanhf(y * inv_clamp_scale))
            : y;
        const float r = fmaxf(0.0f, clamped);
        const float m_bf16 = __bfloat162float(__float2bfloat16(r * r));
        u[j] = m_bf16 * __half2float(__ldg(w2_suh_row + idx));
      }

      float u0 = u[0], u1 = u[1], u2 = u[2], u3 = u[3];
      warp_hadamard128_regs(u0, u1, u2, u3, lane);

      const __nv_bfloat16 b0 = __float2bfloat16(u0);
      const __nv_bfloat16 b1 = __float2bfloat16(u1);
      const __nv_bfloat16 b2 = __float2bfloat16(u2);
      const __nv_bfloat16 b3 = __float2bfloat16(u3);

      const int slot = s_assigns[warp];
      __nv_bfloat16* dst_rot = mid_rot + static_cast<int64_t>(slot) * N + n_block;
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
        mid_sum[static_cast<int64_t>(slot) * n_blks + n_blk] = blk_sum;
      }
    }

    if constexpr (!kGrouped) {
      break;
    } else {
      __syncthreads();
    }
  }
}

// ============================================================================
// Path B Stage B2: Small-M SIMT Split-K W2 Kernel (BF16 mid_rot, <=4 KiB SMEM!)
// ============================================================================
template <bool kGrouped, bool kNoAtomic, int kMinBlocks = (kGrouped ? 2 : 4)>
__global__ __launch_bounds__(256, kMinBlocks) void fitq2_v3_simt_w2_kernel(
    const __nv_bfloat16* __restrict__ mid_rot,       // [R, K]
    const float* __restrict__ mid_sum,               // [R, K / 128]
    const int32_t* __restrict__ topk_ids,            // [R] (used if !kGrouped)
    const WorkItem* __restrict__ worklist,           // [W_max] (used if kGrouped)
    const int32_t* __restrict__ num_work,            // [1] (used if kGrouped)
    int32_t* __restrict__ work_ctr,                  // [1] (used if kGrouped)
    const float* __restrict__ topk_weights,          // [R]
    const uint32_t* __restrict__ w2_pool,
    const int64_t* __restrict__ w2_offsets,
    const int32_t* __restrict__ w2_codes,
    const float* __restrict__ w2_srow_u,             // [E, N]
    const __half* __restrict__ w2_svh,               // [E, N]
    float* __restrict__ out_buf,                     // out_f32 [M, N] or partial [k_splits * R, N]
    int topk, int R, int K, int N, int E, int k_splits, int k_stage_cap) {
  constexpr int kMaxT = kGrouped ? 4 : 1;

  const int n_blks = N >> 7;
  const int nk_stride = n_blks * k_splits;
  const int k_tiles = K >> 4;
  const int k_part = K / k_splits;
  const int num_k_blk = K >> 7;
  const int kb_part = k_part >> 7;

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;

  extern __shared__ __align__(16) uint8_t dyn_smem[];
  __nv_bfloat16* sx = reinterpret_cast<__nv_bfloat16*>(dyn_smem);
  float* sy = reinterpret_cast<float*>(dyn_smem);

  __shared__ int32_t s_wid;
  __shared__ int32_t s_assigns[kMaxT];
  __shared__ float s_sx_sum[kMaxT];

  int total_work = 1;
  if constexpr (kGrouped) {
    total_work = __ldg(num_work) * nk_stride;
    if (total_work <= 0) return;
  }

  while (true) {
    int n_blk, ks, e, t_count;
    if constexpr (kGrouped) {
      if (tid == 0) {
        s_wid = atomicAdd(work_ctr, 1);
      }
      __syncthreads();
      const int wid = s_wid;
      if (wid >= total_work) break;

      const int w_idx = wid / nk_stride;
      const int rem = wid - w_idx * nk_stride;
      ks = rem / n_blks;
      n_blk = rem - ks * n_blks;

      const WorkItem* item_ptr = worklist + w_idx;
      e = __ldg(&item_ptr->expert);
      t_count = __ldg(&item_ptr->count);
      const int kb_start = (ks * k_part) >> 7;
      if (tid < t_count) {
        const int slot = __ldg(&item_ptr->assign[tid]);
        s_assigns[tid] = slot;
        const float* ms = mid_sum + static_cast<int64_t>(slot) * num_k_blk + kb_start;
        float s = 0.0f;
        for (int kb = 0; kb < kb_part; ++kb) {
          s += __ldg(ms + kb);
        }
        s_sx_sum[tid] = s;
      }
      __syncthreads();
    } else {
      n_blk = blockIdx.x;
      const int a0 = blockIdx.y;
      ks = blockIdx.z;
      e = __ldg(topk_ids + a0);
      if (e < 0 || e >= E) return;
      t_count = 1;
      const int kb_start = (ks * k_part) >> 7;
      if (tid == 0) {
        s_assigns[0] = a0;
        const float* ms = mid_sum + static_cast<int64_t>(a0) * num_k_blk + kb_start;
        float s = 0.0f;
        for (int kb = 0; kb < kb_part; ++kb) {
          s += __ldg(ms + kb);
        }
        s_sx_sum[0] = s;
      }
      __syncthreads();
    }

    const int k_off = ks * k_part;
    const int kt_start = k_off >> 4;
    const int n_block = n_blk << 7;
    const int n_tile = (n_blk << 3) + warp;
    const int code = __ldg(w2_codes + e);
    const uint32_t* exp_base = w2_pool + __ldg(w2_offsets + e);
    const int64_t tile_off = static_cast<int64_t>(n_tile) * k_tiles + kt_start;
    const float* sr = w2_srow_u + static_cast<int64_t>(e) * N + n_tile * 16;

    if constexpr (kGrouped) {
      switch (t_count) {
        case 1:
          fitq2_v3_simt_dispatch_code<1, true>(
              code, exp_base, tile_off, mid_rot, s_assigns, sx, sy,
              K, k_off, k_part, k_stage_cap, tid, lane, warp, s_sx_sum, sr);
          break;
        case 2:
          fitq2_v3_simt_dispatch_code<2, true>(
              code, exp_base, tile_off, mid_rot, s_assigns, sx, sy,
              K, k_off, k_part, k_stage_cap, tid, lane, warp, s_sx_sum, sr);
          break;
        case 3:
          fitq2_v3_simt_dispatch_code<3, true>(
              code, exp_base, tile_off, mid_rot, s_assigns, sx, sy,
              K, k_off, k_part, k_stage_cap, tid, lane, warp, s_sx_sum, sr);
          break;
        case 4:
          fitq2_v3_simt_dispatch_code<4, true>(
              code, exp_base, tile_off, mid_rot, s_assigns, sx, sy,
              K, k_off, k_part, k_stage_cap, tid, lane, warp, s_sx_sum, sr);
          break;
      }
    } else {
      fitq2_v3_simt_dispatch_code<1, false>(
          code, exp_base, tile_off, mid_rot, s_assigns, sx, sy,
          K, k_off, k_part, k_stage_cap, tid, lane, warp, s_sx_sum, sr);
    }
    __syncthreads();

    if (warp < t_count) {
      const float* sy_t = sy + warp * 128;
      float v0 = sy_t[lane];
      float v1 = sy_t[lane + 32];
      float v2 = sy_t[lane + 64];
      float v3 = sy_t[lane + 96];
      warp_hadamard128_regs(v0, v1, v2, v3, lane);

      const int slot = s_assigns[warp];
      const float rw = __ldg(topk_weights + slot);
      const float vals[4] = {v0 * rw, v1 * rw, v2 * rw, v3 * rw};
      const __half* svh_row = w2_svh + static_cast<int64_t>(e) * N + n_block;

      if constexpr (kNoAtomic) {
        float* dst = out_buf + (static_cast<int64_t>(ks) * R + slot) * N + n_block;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
          const int idx = lane + (j << 5);
          dst[idx] = vals[j] * __half2float(__ldg(svh_row + idx));
        }
      } else {
        const int m = slot / topk;
        float* dst = out_buf + static_cast<int64_t>(m) * N + n_block;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
          const int idx = lane + (j << 5);
          atomicAdd(&dst[idx], vals[j] * __half2float(__ldg(svh_row + idx)));
        }
      }
    }

    if constexpr (!kGrouped) {
      break;
    } else {
      __syncthreads();
    }
  }
}

// ============================================================================
// Host Helpers & Entrypoint
// ============================================================================
static inline size_t align256(size_t n) {
  return (n + 255u) & ~static_cast<size_t>(255u);
}

static inline void ensure_smem(const void* kernel_ptr, size_t smem_bytes) {
  if (smem_bytes <= 48u * 1024u) return;
  static std::mutex mu;
  struct Entry {
    const void* fn;
    size_t max_bytes;
  };
  static Entry cache[32] = {};
  std::lock_guard<std::mutex> lock(mu);
  for (int i = 0; i < 32; ++i) {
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

static inline int get_device_sm_count(int dev) {
  static std::mutex mu;
  static int phys_sms[16] = {};
  if (dev >= 0 && dev < 16) {
    int cached = phys_sms[dev];
    if (cached > 0) return cached;
    std::lock_guard<std::mutex> lock(mu);
    if (phys_sms[dev] > 0) return phys_sms[dev];
    int sm_count = 0;
    cudaDeviceGetAttribute(&sm_count, cudaDevAttrMultiProcessorCount, dev);
    if (sm_count <= 0) sm_count = 170;
    phys_sms[dev] = sm_count;
    return sm_count;
  }
  int sm_count = 0;
  cudaDeviceGetAttribute(&sm_count, cudaDevAttrMultiProcessorCount, dev);
  return (sm_count > 0) ? sm_count : 170;
}

// Query the current stream's actual SM partition count when running inside a CUDA GreenCtx
// (dynamically resolved via cudaGetDriverEntryPointByVersion -> zero -lcuda link dependency),
// falling back gracefully to physical device SM count for standard streams or older drivers.
static inline int get_stream_sm_count(int dev, cudaStream_t stream) {
  const int phys_sms = get_device_sm_count(dev);
#if defined(CUDA_VERSION) && (CUDA_VERSION >= 12040) && defined(CUDART_VERSION) && (CUDART_VERSION >= 12040)
  struct GreenCtxDriverFns {
    using FnStreamGetGreenCtx = CUresult (*)(CUstream, CUgreenCtx*);
    using FnGreenCtxGetDevResource = CUresult (*)(CUgreenCtx, CUdevResource*, CUdevResourceType);
    FnStreamGetGreenCtx stream_get_green_ctx = nullptr;
    FnGreenCtxGetDevResource green_ctx_get_dev_res = nullptr;

    GreenCtxDriverFns() {
      void* p_sggc = nullptr;
      void* p_gcgdr = nullptr;
      cudaDriverEntryPointQueryResult st1 = cudaDriverEntryPointSymbolNotFound;
      cudaDriverEntryPointQueryResult st2 = cudaDriverEntryPointSymbolNotFound;
#if CUDART_VERSION >= 12050
      const cudaError_t e1 = cudaGetDriverEntryPointByVersion(
          "cuStreamGetGreenCtx", &p_sggc, CUDA_VERSION, cudaEnableDefault, &st1);
      const cudaError_t e2 = cudaGetDriverEntryPointByVersion(
          "cuGreenCtxGetDevResource", &p_gcgdr, CUDA_VERSION, cudaEnableDefault, &st2);
#else
      const cudaError_t e1 = cudaGetDriverEntryPoint(
          "cuStreamGetGreenCtx", &p_sggc, cudaEnableDefault, &st1);
      const cudaError_t e2 = cudaGetDriverEntryPoint(
          "cuGreenCtxGetDevResource", &p_gcgdr, cudaEnableDefault, &st2);
#endif
      if (e1 == cudaSuccess && st1 == cudaDriverEntryPointSuccess && p_sggc != nullptr &&
          e2 == cudaSuccess && st2 == cudaDriverEntryPointSuccess && p_gcgdr != nullptr) {
        stream_get_green_ctx = reinterpret_cast<FnStreamGetGreenCtx>(p_sggc);
        green_ctx_get_dev_res = reinterpret_cast<FnGreenCtxGetDevResource>(p_gcgdr);
      } else {
        cudaGetLastError();
      }
    }
  };
  static const GreenCtxDriverFns fns;
  if (fns.stream_get_green_ctx != nullptr && fns.green_ctx_get_dev_res != nullptr) {
    CUgreenCtx gctx = nullptr;
    if (fns.stream_get_green_ctx(reinterpret_cast<CUstream>(stream), &gctx) == CUDA_SUCCESS &&
        gctx != nullptr) {
      CUdevResource res{};
      if (fns.green_ctx_get_dev_res(gctx, &res, CU_DEV_RESOURCE_TYPE_SM) == CUDA_SUCCESS &&
          res.type == CU_DEV_RESOURCE_TYPE_SM &&
          res.sm.smCount > 0u) {
        return static_cast<int>(res.sm.smCount);
      }
    }
  }
#endif
  return phys_sms;
}

static inline int get_blocks_per_sm(
    const void* kernel_ptr, int block_size, size_t dyn_smem_bytes, int dev) {
  static std::mutex mu;
  struct Entry {
    const void* fn;
    size_t smem;
    int dev;
    int blocks_per_sm;
  };
  static Entry cache[32] = {};
  std::lock_guard<std::mutex> lock(mu);
  for (int i = 0; i < 32; ++i) {
    if (cache[i].fn == kernel_ptr && cache[i].smem == dyn_smem_bytes && cache[i].dev == dev) {
      return cache[i].blocks_per_sm;
    }
    if (cache[i].fn == nullptr) {
      int blocks_per_sm = 0;
      cudaOccupancyMaxActiveBlocksPerMultiprocessor(
          &blocks_per_sm, kernel_ptr, block_size, dyn_smem_bytes);
      if (blocks_per_sm <= 0) blocks_per_sm = 4;
      cache[i] = {kernel_ptr, dyn_smem_bytes, dev, blocks_per_sm};
      return blocks_per_sm;
    }
  }
  int blocks_per_sm = 0;
  cudaOccupancyMaxActiveBlocksPerMultiprocessor(
      &blocks_per_sm, kernel_ptr, block_size, dyn_smem_bytes);
  return (blocks_per_sm > 0) ? blocks_per_sm : 4;
}

// Pure host occupancy + GreenCtx-aware SM count lookup -> 100% CUDA-graph safe.
static inline int get_persist_grid(
    const void* kernel_ptr, int block_size, size_t dyn_smem_bytes, int max_work,
    int dev, cudaStream_t stream) {
  if (max_work <= 0) return 0;
  const int sm_count = get_stream_sm_count(dev, stream);
  const int blocks_per_sm = get_blocks_per_sm(kernel_ptr, block_size, dyn_smem_bytes, dev);
  return std::min(max_work, sm_count * blocks_per_sm);
}

int get_current_stream_sm_count() {
  int dev = 0;
  cudaGetDevice(&dev);
  const cudaStream_t stream = c10::cuda::getCurrentCUDAStream(dev).stream();
  return get_stream_sm_count(dev, stream);
}

static inline bool parse_env_bool(const char* name, bool default_val) {
  const char* raw = std::getenv(name);
  if (raw == nullptr || raw[0] == '\0') return default_val;
  if (raw[0] == '0' && raw[1] == '\0') return false;
  if (raw[0] == '1' && raw[1] == '\0') return true;
  if (raw[0] == 'f' || raw[0] == 'F' || raw[0] == 'n' || raw[0] == 'N') return false;
  if (raw[0] == 't' || raw[0] == 'T' || raw[0] == 'y' || raw[0] == 'Y') return true;
  return default_val;
}

// Cached Wave B12 runtime env toggles (-1 = uninitialized, 0 = off, 1 = on).
// Zero per-call std::getenv overhead on hot decode; reload_v3_b12_env() refreshes for A/B tests.
static std::atomic<int> g_fused_persist_mode{-1};
static std::atomic<int> g_fused_persist_min_m{-1};
static std::atomic<int> g_pdl_mode{-1};

static inline int parse_env_int(const char* name, int default_val) {
  const char* raw = std::getenv(name);
  if (raw == nullptr || raw[0] == '\0') return default_val;
  char* endp = nullptr;
  long v = std::strtol(raw, &endp, 10);
  if (endp == raw) return default_val;
  return static_cast<int>(v);
}

static inline bool get_fused_persist_enabled() {
  int v = g_fused_persist_mode.load(std::memory_order_relaxed);
  if (v < 0) {
    v = parse_env_bool("FLAN_ML5_FITQ2_V3_FUSED_PERSIST", true) ? 1 : 0;
    g_fused_persist_mode.store(v, std::memory_order_relaxed);
  }
  return v != 0;
}

static inline int get_fused_persist_min_m() {
  int v = g_fused_persist_min_m.load(std::memory_order_relaxed);
  if (v < 0) {
    // Silicon Cold-L2 A/B: at M=4 corr24, FP=0+PDL=1 beats FP=1 by ~15% (35.9 vs 42.2us),
    // while for M>=8 FP=1+PDL=1 wins -8.9% to -19.4%!
    v = std::max(1, parse_env_int("FLAN_ML5_FITQ2_V3_FUSED_PERSIST_MIN_M", 8));
    g_fused_persist_min_m.store(v, std::memory_order_relaxed);
  }
  return v;
}

static inline bool get_pdl_enabled() {
  int v = g_pdl_mode.load(std::memory_order_relaxed);
  if (v < 0) {
    v = parse_env_bool("FLAN_ML5_FITQ2_V3_PDL", true) ? 1 : 0;
    g_pdl_mode.store(v, std::memory_order_relaxed);
  }
  return v != 0;
}

void reload_v3_b12_env() {
  g_fused_persist_mode.store(
      parse_env_bool("FLAN_ML5_FITQ2_V3_FUSED_PERSIST", true) ? 1 : 0,
      std::memory_order_relaxed);
  g_fused_persist_min_m.store(
      std::max(1, parse_env_int("FLAN_ML5_FITQ2_V3_FUSED_PERSIST_MIN_M", 8)),
      std::memory_order_relaxed);
  g_pdl_mode.store(
      parse_env_bool("FLAN_ML5_FITQ2_V3_PDL", true) ? 1 : 0,
      std::memory_order_relaxed);
}

template <typename KernelFn, typename... Args>
static inline void launch_maybe_pdl_smem(
    KernelFn kernel,
    dim3 grid,
    dim3 block,
    size_t dynamic_smem_bytes,
    cudaStream_t stream,
    bool enable_pdl,
    Args... args) {
  ensure_smem(reinterpret_cast<const void*>(kernel), dynamic_smem_bytes);
#if CUDART_VERSION >= 12000
  if (enable_pdl) {
    cudaLaunchAttribute attr[1];
    attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr[0].val.programmaticStreamSerializationAllowed = 1;
    cudaLaunchConfig_t cfg{};
    cfg.gridDim = grid;
    cfg.blockDim = block;
    cfg.dynamicSmemBytes = dynamic_smem_bytes;
    cfg.stream = stream;
    cfg.attrs = attr;
    cfg.numAttrs = 1;
    cudaError_t err = cudaLaunchKernelEx(&cfg, kernel, args...);
    TORCH_CHECK(err == cudaSuccess,
                "fitq2_ml5_moe_forward (v3): cudaLaunchKernelEx failed: ",
                cudaGetErrorString(err));
    return;
  }
#endif
  kernel<<<grid, block, dynamic_smem_bytes, stream>>>(args...);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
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
    int64_t tc_min_m,
    int64_t no_atomic_w2,
    int64_t max_ctas) {
  TORCH_CHECK(x.is_cuda() && out.is_cuda() &&
                  topk_ids.is_cuda() && topk_weights.is_cuda() &&
                  w1_pool.is_cuda() && w1_offsets.is_cuda() && w1_codes.is_cuda() &&
                  w1_srow_u.is_cuda() && w1_suh.is_cuda() && w1_svh.is_cuda() &&
                  w2_pool.is_cuda() && w2_offsets.is_cuda() && w2_codes.is_cuda() &&
                  w2_srow_u.is_cuda() && w2_suh.is_cuda() && w2_svh.is_cuda(),
              "fitq2_ml5_moe_forward (v3): all tensors must be CUDA tensors");
  const int dev = x.get_device();
  TORCH_CHECK(out.get_device() == dev &&
                  topk_ids.get_device() == dev && topk_weights.get_device() == dev &&
                  w1_pool.get_device() == dev && w1_offsets.get_device() == dev &&
                  w1_codes.get_device() == dev && w1_srow_u.get_device() == dev &&
                  w1_suh.get_device() == dev && w1_svh.get_device() == dev &&
                  w2_pool.get_device() == dev && w2_offsets.get_device() == dev &&
                  w2_codes.get_device() == dev && w2_srow_u.get_device() == dev &&
                  w2_suh.get_device() == dev && w2_svh.get_device() == dev,
              "fitq2_ml5_moe_forward (v3): all tensors must be on the same CUDA device");
  const c10::cuda::CUDAGuard device_guard(dev);

  TORCH_CHECK(x.dim() == 2 && out.dim() == 2 &&
                  topk_ids.dim() == 2 && topk_weights.dim() == 2,
              "fitq2_ml5_moe_forward (v3): x, out, topk_ids, topk_weights must be 2D");
  TORCH_CHECK(w1_pool.dim() == 1 && w2_pool.dim() == 1 &&
                  w1_offsets.dim() == 1 && w2_offsets.dim() == 1 &&
                  w1_codes.dim() == 1 && w2_codes.dim() == 1,
              "fitq2_ml5_moe_forward (v3): w1/w2 pool, offsets, and codes must be 1D");
  TORCH_CHECK(w1_srow_u.dim() == 2 && w2_srow_u.dim() == 2 &&
                  w1_svh.dim() == 2 && w2_svh.dim() == 2,
              "fitq2_ml5_moe_forward (v3): w1/w2 srow_u and svh must be 2D");
  TORCH_CHECK(w1_suh.dim() == 1 || w1_suh.dim() == 2,
              "fitq2_ml5_moe_forward (v3): w1_suh must be 1D or 2D");
  TORCH_CHECK(w2_suh.dim() == 1 || w2_suh.dim() == 2,
              "fitq2_ml5_moe_forward (v3): w2_suh must be 1D or 2D");

  const int M = static_cast<int>(x.size(0));
  const int H = static_cast<int>(x.size(1));
  const int topk = static_cast<int>(topk_ids.size(1));
  const int I = static_cast<int>(w1_srow_u.size(1));
  const int E = static_cast<int>(w1_codes.size(0));

  const bool out_is_f32 = (out.scalar_type() == torch::kFloat32);
  const bool use_no_atomic = (no_atomic_w2 != 0);

  TORCH_CHECK(x.scalar_type() == torch::kBFloat16,
              "fitq2_ml5_moe_forward (v3): x must be bfloat16");
  TORCH_CHECK((out.scalar_type() == torch::kBFloat16 || out_is_f32) && out.is_contiguous(),
              "fitq2_ml5_moe_forward (v3): out must be contiguous bfloat16 or float32");
  TORCH_CHECK(!out_is_f32 || !use_no_atomic,
              "fitq2_ml5_moe_forward (v3): float32 out requires no_atomic_w2 == 0");
  TORCH_CHECK(out.size(0) == M && out.size(1) == H,
              "fitq2_ml5_moe_forward (v3): out shape mismatch, expected [",
              M, ", ", H, "], got [", out.size(0), ", ", out.size(1), "]");
  TORCH_CHECK(topk_ids.size(0) == M &&
                  topk_weights.size(0) == M && topk_weights.size(1) == topk,
              "fitq2_ml5_moe_forward (v3): topk_ids/topk_weights shape mismatch");
  TORCH_CHECK(w1_pool.is_contiguous() && w2_pool.is_contiguous() &&
                  w1_offsets.is_contiguous() && w2_offsets.is_contiguous() &&
                  w1_codes.is_contiguous() && w2_codes.is_contiguous() &&
                  w1_srow_u.is_contiguous() && w2_srow_u.is_contiguous(),
              "fitq2_ml5_moe_forward (v3): packed FITQ2 weight tensors must be contiguous");
  TORCH_CHECK((w1_pool.nbytes() % 4 == 0) && (w2_pool.nbytes() % 4 == 0) &&
                  ((reinterpret_cast<uintptr_t>(w1_pool.data_ptr()) & 3u) == 0u) &&
                  ((reinterpret_cast<uintptr_t>(w2_pool.data_ptr()) & 3u) == 0u),
              "fitq2_ml5_moe_forward (v3): w1_pool/w2_pool must be 4-byte aligned uint32 pools");
  TORCH_CHECK(w1_offsets.scalar_type() == torch::kInt64 &&
                  w2_offsets.scalar_type() == torch::kInt64,
              "fitq2_ml5_moe_forward (v3): w1_offsets/w2_offsets must be int64");
  TORCH_CHECK(w1_codes.scalar_type() == torch::kInt32 &&
                  w2_codes.scalar_type() == torch::kInt32,
              "fitq2_ml5_moe_forward (v3): w1_codes/w2_codes must be int32");
  TORCH_CHECK(w1_srow_u.scalar_type() == torch::kFloat32 &&
                  w2_srow_u.scalar_type() == torch::kFloat32,
              "fitq2_ml5_moe_forward (v3): w1_srow_u/w2_srow_u must be float32");
  TORCH_CHECK(E > 0, "fitq2_ml5_moe_forward (v3): E must be > 0");
  TORCH_CHECK(H > 0 && I > 0 && H % 128 == 0 && I % 128 == 0,
              "fitq2_ml5_moe_forward (v3): H (", H, ") and I (", I, ") must be positive multiples of 128");
  TORCH_CHECK(w1_offsets.size(0) >= E && w2_offsets.size(0) >= E &&
                  w2_codes.size(0) == E,
              "fitq2_ml5_moe_forward (v3): w1/w2 offsets/codes expert count mismatch (expected E=", E, ")");
  TORCH_CHECK(w1_srow_u.size(0) == E && w1_srow_u.size(1) == I &&
                  w2_srow_u.size(0) == E && w2_srow_u.size(1) == H &&
                  w1_svh.size(0) == E && w1_svh.size(1) == I &&
                  w2_svh.size(0) == E && w2_svh.size(1) == H,
              "fitq2_ml5_moe_forward (v3): w1/w2 srow_u/svh shape mismatch");
  TORCH_CHECK((w1_suh.dim() == 1 && w1_suh.size(0) == H) ||
                  (w1_suh.dim() == 2 && w1_suh.size(0) == E && w1_suh.size(1) == H),
              "fitq2_ml5_moe_forward (v3): w1_suh must have shape [H] or [E, H]");
  TORCH_CHECK((w2_suh.dim() == 1 && w2_suh.size(0) == I) ||
                  (w2_suh.dim() == 2 && w2_suh.size(0) == E && w2_suh.size(1) == I),
              "fitq2_ml5_moe_forward (v3): w2_suh must have shape [I] or [E, I]");

  if (M == 0) return;
  if (out_is_f32) {
    TORCH_CHECK(
        (reinterpret_cast<uintptr_t>(out.data_ptr()) & 15u) == 0u,
        "fitq2_ml5_moe_forward (v3): float32 out data_ptr must be 16-byte aligned for float4 zeroing");
  } else {
    TORCH_CHECK(
        (reinterpret_cast<uintptr_t>(out.data_ptr()) & 7u) == 0u,
        "fitq2_ml5_moe_forward (v3): bfloat16 out data_ptr must be 8-byte aligned for uint2 stores");
  }
  if (topk == 0) {
    out.zero_();
    return;
  }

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
  const bool use_tc = (M >= static_cast<int>(tc_min_m));

  int k_splits;
  if (w2_k_splits_override > 0) {
    k_splits = static_cast<int>(w2_k_splits_override);
  } else if (use_tc) {
    // Path A: L05 SM120 split-K (Wave B10 Cold-L2 verified):
    //   - M == 4: ks=2 fits 1 single wave at 4 CTAs/SM (-3.9 us vs ks=4 on uniform M=4!)
    //   - M <= 32 (excl. 4): ks=4 maximizes wave balance & L2 throughput
    //   - 32 < M <= 128: ks=2 halves W2 atomics while beating ks=4 on Zipf
    if (M == 4 && I >= 1024 && (I % 256) == 0) {
      k_splits = 2;
    } else if (M <= 32 && I >= 2048 && (I % 512) == 0) {
      k_splits = 4;
    } else if (M <= 128 && I >= 1024 && (I % 256) == 0) {
      k_splits = 2;
    } else {
      k_splits = 1;
    }
  } else {
    // Path B: Small-M SIMT split-K
    if (M <= 4 && I >= 2048 && (I % 512) == 0) {
      k_splits = 4;
    } else if (M <= 16 && I >= 1024 && (I % 256) == 0) {
      k_splits = 2;
    } else {
      k_splits = 1;
    }
  }
  TORCH_CHECK(I % (128 * k_splits) == 0,
              "fitq2_ml5_moe_forward (v3): I (", I, ") must be divisible by 128 * k_splits (",
              128 * k_splits, ")");

  auto cap_grid = [max_ctas](int g) -> int {
    if (max_ctas > 0 && g > 0) {
      return static_cast<int>(std::max<int64_t>(1, std::min<int64_t>(g, max_ctas)));
    }
    return g;
  };

  const cudaStream_t stream = c10::cuda::getCurrentCUDAStream(dev).stream();
  const float cs = static_cast<float>(clamp_scale);
  const float inv_cs = (cs > 0.0f) ? (1.0f / cs) : 0.0f;

  // ==========================================================================
  // Path A: TILE_M = 16 Persistent Decode Tensor-Core
  // ==========================================================================
  if (use_tc) {
    const bool use_fused_persist =
        get_fused_persist_enabled() && (M >= get_fused_persist_min_m());
    const bool use_pdl = get_pdl_enabled();

    const int max_tiles = static_cast<int>(std::min<int64_t>(
        R, (static_cast<int64_t>(R) + static_cast<int64_t>(kTcTileM - 1) * E) / kTcTileM));

    size_t off = 0;
    size_t off_out_buf = 0;
    if (use_no_atomic) {
      off_out_buf = off;
      off += align256(static_cast<size_t>(k_splits) * R * H * sizeof(float));
    } else if (!out_is_f32) {
      off_out_buf = off;
      off += align256(static_cast<size_t>(M) * H * sizeof(float));
    }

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

    size_t off_sorted_orig_slot = 0;
    if (use_no_atomic) {
      off_sorted_orig_slot = off;
      off += align256(static_cast<size_t>(R) * sizeof(int32_t));
    }
    size_t off_sorted_exp = 0;
    if (!shared_w1_suh) {
      off_sorted_exp = off;
      off += align256(static_cast<size_t>(R) * sizeof(int32_t));
    }

    const size_t off_tiles = off;
    off += align256(static_cast<size_t>(max_tiles) * sizeof(DecodeTile));
    const size_t off_num_tiles = off;
    off += align256(sizeof(int32_t));
    const size_t off_total_valid = off;
    off += align256(sizeof(int32_t));
    const size_t off_work_ctrs = off;
    off += align256(2 * sizeof(int32_t));
    size_t off_act_ready = 0;
    if (use_fused_persist) {
      off_act_ready = off;
      off += align256(static_cast<size_t>(max_tiles) * k_splits * sizeof(int32_t));
    }

    // PyTorch caching allocator: per-stream safe, CUDA-graph safe, zero persistent VRAM!
    auto workspace = torch::empty(
        {static_cast<int64_t>(off)}, x_c.options().dtype(torch::kUInt8));
    uint8_t* ws_base = workspace.data_ptr<uint8_t>();

    float* out_buf_ptr             = out_is_f32
        ? out.data_ptr<float>()
        : reinterpret_cast<float*>(ws_base + off_out_buf);
    __nv_bfloat16* x_rot_ptr       = reinterpret_cast<__nv_bfloat16*>(ws_base + off_x_rot);
    float* sum_x_ptr               = reinterpret_cast<float*>(ws_base + off_sum_x);
    __nv_bfloat16* mid_rot_ptr     = reinterpret_cast<__nv_bfloat16*>(ws_base + off_mid_rot);
    float* mid_sum_ptr             = reinterpret_cast<float*>(ws_base + off_mid_sum);
    int32_t* sorted_tok_ptr        = reinterpret_cast<int32_t*>(ws_base + off_sorted_tok);
    float* sorted_wt_ptr           = reinterpret_cast<float*>(ws_base + off_sorted_wt);
    int32_t* sorted_orig_slot_ptr  = use_no_atomic
        ? reinterpret_cast<int32_t*>(ws_base + off_sorted_orig_slot)
        : static_cast<int32_t*>(nullptr);
    int32_t* sorted_exp_ptr        = shared_w1_suh
        ? static_cast<int32_t*>(nullptr)
        : reinterpret_cast<int32_t*>(ws_base + off_sorted_exp);
    DecodeTile* tiles_ptr          = reinterpret_cast<DecodeTile*>(ws_base + off_tiles);
    int32_t* num_tiles_ptr         = reinterpret_cast<int32_t*>(ws_base + off_num_tiles);
    int32_t* total_valid_ptr       = reinterpret_cast<int32_t*>(ws_base + off_total_valid);
    int32_t* work_ctrs_ptr         = reinterpret_cast<int32_t*>(ws_base + off_work_ctrs);
    int32_t* act_ready_ptr         = use_fused_persist
        ? reinterpret_cast<int32_t*>(ws_base + off_act_ready)
        : static_cast<int32_t*>(nullptr);

    // Stage A
    {
      const size_t smem_rot = shared_w1_suh ? (static_cast<size_t>(H) * sizeof(float)) : 0u;
      const size_t smem_grp = static_cast<size_t>(4) * E * sizeof(int32_t);
      const size_t smem_a = std::max(smem_rot, smem_grp);
      launch_maybe_pdl_smem(
          fitq2_v3_tc_stage0_kernel,
          dim3(static_cast<unsigned int>(M + 1)),
          dim3(256u),
          smem_a,
          stream,
          use_pdl,
          reinterpret_cast<const __nv_bfloat16*>(x_c.data_ptr()),
          shared_w1_suh
              ? reinterpret_cast<const __half*>(w1_suh_h.data_ptr())
              : static_cast<const __half*>(nullptr),
          shared_w1_suh ? x_rot_ptr : static_cast<__nv_bfloat16*>(nullptr),
          shared_w1_suh ? sum_x_ptr : static_cast<float*>(nullptr),
          use_no_atomic ? static_cast<float*>(nullptr) : out_buf_ptr,
          static_cast<const int32_t*>(ids_i32.data_ptr<int32_t>()),
          static_cast<const float*>(wts_f32.data_ptr<float>()),
          sorted_tok_ptr,
          sorted_orig_slot_ptr,
          sorted_wt_ptr,
          sorted_exp_ptr,
          tiles_ptr,
          num_tiles_ptr,
          total_valid_ptr,
          work_ctrs_ptr,
          act_ready_ptr,
          M, H, topk, R, E, k_splits, use_pdl);
    }

    // Stage A2 (only for 2D per-expert w1_suh)
    if (!shared_w1_suh) {
      const size_t smem_a2 = static_cast<size_t>(H) * sizeof(float);
      launch_maybe_pdl_smem(
          fitq2_v3_tc_prerot_2d_kernel,
          dim3(static_cast<unsigned int>(R)),
          dim3(256u),
          smem_a2,
          stream,
          use_pdl,
          reinterpret_cast<const __nv_bfloat16*>(x_c.data_ptr()),
          reinterpret_cast<const __half*>(w1_suh_h.data_ptr()),
          static_cast<const int32_t*>(sorted_tok_ptr),
          static_cast<const int32_t*>(sorted_exp_ptr),
          static_cast<const int32_t*>(total_valid_ptr),
          x_rot_ptr,
          sum_x_ptr,
          H, use_pdl);
    }

    if (use_fused_persist) {
      // Stage B (Wave B12): Single-kernel persistent fused W1 + act + W2 with per-(tile, ks)
      // readiness counters, cold W2 HBM prefetch, 4-stage K-ring, and PDL!
      FusedPersistParams p{};
      p.x_rot = x_rot_ptr;
      p.sum_x = sum_x_ptr;
      p.sorted_tok_ids = sorted_tok_ptr;
      p.sorted_dst_idx = use_no_atomic ? sorted_orig_slot_ptr : sorted_tok_ptr;
      p.sorted_weights = sorted_wt_ptr;
      p.tiles = tiles_ptr;
      p.num_tiles = num_tiles_ptr;
      p.work_ctrs = work_ctrs_ptr;
      p.act_ready = act_ready_ptr;
      p.w1_pool = reinterpret_cast<const uint32_t*>(w1_pool.data_ptr());
      p.w1_offsets = w1_offsets.data_ptr<int64_t>();
      p.w1_codes = w1_codes.data_ptr<int32_t>();
      p.w1_srow_u = w1_srow_u.data_ptr<float>();
      p.w1_svh = reinterpret_cast<const __half*>(w1_svh_h.data_ptr());
      p.w2_suh = reinterpret_cast<const __half*>(w2_suh_h.data_ptr());
      p.w2_pool = reinterpret_cast<const uint32_t*>(w2_pool.data_ptr());
      p.w2_offsets = w2_offsets.data_ptr<int64_t>();
      p.w2_codes = w2_codes.data_ptr<int32_t>();
      p.w2_srow_u = w2_srow_u.data_ptr<float>();
      p.w2_svh = reinterpret_cast<const __half*>(w2_svh_h.data_ptr());
      p.mid_rot = mid_rot_ptr;
      p.mid_sum = mid_sum_ptr;
      p.out_buf = out_buf_ptr;
      p.R = R;
      p.H = H;
      p.I = I;
      p.k_splits = k_splits;
      p.w1_n_blks = I >> 7;
      p.w2_n_blks = H >> 7;
      p.w2_nk_stride = (H >> 7) * k_splits;
      p.w2_k_part = I / k_splits;
      p.w2_kb_part = (I >> 7) / k_splits;
      p.clamp_scale = cs;
      p.inv_clamp_scale = inv_cs;
      p.indexed_x = shared_w1_suh ? 1u : 0u;
      p.w2_suh_shared = shared_w2_suh ? 1u : 0u;
      p.use_pdl = use_pdl ? 1u : 0u;
      p.pad0 = 0u;

      const size_t smem_tc = kTcDynSmemBytes;
      const int64_t max_total_work_64 =
          static_cast<int64_t>(max_tiles) * (static_cast<int64_t>(p.w1_n_blks) + p.w2_nk_stride);
      const int max_total_work = static_cast<int>(
          std::min<int64_t>(max_total_work_64, static_cast<int64_t>(INT32_MAX)));

      if (use_no_atomic) {
        auto fn = cutlass_fitq2_v3_tc_fused_persist_kernel<true>;
        const int grid_fp = cap_grid(
            get_persist_grid(reinterpret_cast<const void*>(fn), 256, smem_tc, max_total_work, dev, stream));
        launch_maybe_pdl_smem(
            fn, dim3(static_cast<unsigned int>(grid_fp)), dim3(256u), smem_tc, stream, use_pdl, p);
      } else {
        auto fn = cutlass_fitq2_v3_tc_fused_persist_kernel<false>;
        const int grid_fp = cap_grid(
            get_persist_grid(reinterpret_cast<const void*>(fn), 256, smem_tc, max_total_work, dev, stream));
        launch_maybe_pdl_smem(
            fn, dim3(static_cast<unsigned int>(grid_fp)), dim3(256u), smem_tc, stream, use_pdl, p);
      }
    } else {
      // Fallback (FLAN_ML5_FITQ2_V3_FUSED_PERSIST=0): separate W1 + W2 (4-stage K-ring + PDL)
      const bool use_np_tc = (max_ctas == 0 && max_tiles <= 65535);
      const size_t smem_tc = kTcDynSmemBytes;

      // Stage B1: Non-persistent 4-CTA/SM (max_ctas==0) or Persistent 3-CTA/SM TC W1
      if (use_np_tc) {
        const dim3 grid_w1(I >> 7, max_tiles);
        if (shared_w1_suh) {
          launch_maybe_pdl_smem(
              cutlass_fitq2_v3_tc_w1_np_kernel<true>, grid_w1, dim3(256u), smem_tc, stream, use_pdl,
              static_cast<const __nv_bfloat16*>(x_rot_ptr),
              static_cast<const float*>(sum_x_ptr),
              static_cast<const int32_t*>(sorted_tok_ptr),
              static_cast<const DecodeTile*>(tiles_ptr),
              static_cast<const int32_t*>(num_tiles_ptr),
              reinterpret_cast<const uint32_t*>(w1_pool.data_ptr()),
              static_cast<const int64_t*>(w1_offsets.data_ptr<int64_t>()),
              static_cast<const int32_t*>(w1_codes.data_ptr<int32_t>()),
              static_cast<const float*>(w1_srow_u.data_ptr<float>()),
              reinterpret_cast<const __half*>(w1_svh_h.data_ptr()),
              reinterpret_cast<const __half*>(w2_suh_h.data_ptr()),
              shared_w2_suh,
              mid_rot_ptr, mid_sum_ptr,
              H, I, cs, inv_cs, use_pdl);
        } else {
          launch_maybe_pdl_smem(
              cutlass_fitq2_v3_tc_w1_np_kernel<false>, grid_w1, dim3(256u), smem_tc, stream, use_pdl,
              static_cast<const __nv_bfloat16*>(x_rot_ptr),
              static_cast<const float*>(sum_x_ptr),
              static_cast<const int32_t*>(sorted_tok_ptr),
              static_cast<const DecodeTile*>(tiles_ptr),
              static_cast<const int32_t*>(num_tiles_ptr),
              reinterpret_cast<const uint32_t*>(w1_pool.data_ptr()),
              static_cast<const int64_t*>(w1_offsets.data_ptr<int64_t>()),
              static_cast<const int32_t*>(w1_codes.data_ptr<int32_t>()),
              static_cast<const float*>(w1_srow_u.data_ptr<float>()),
              reinterpret_cast<const __half*>(w1_svh_h.data_ptr()),
              reinterpret_cast<const __half*>(w2_suh_h.data_ptr()),
              shared_w2_suh,
              mid_rot_ptr, mid_sum_ptr,
              H, I, cs, inv_cs, use_pdl);
        }
      } else {
        const int max_work_w1 = max_tiles * (I >> 7);
        if (shared_w1_suh) {
          auto fn = cutlass_fitq2_v3_tc_w1_kernel<true>;
          const int grid_w1 = cap_grid(
              get_persist_grid(reinterpret_cast<const void*>(fn), 256, smem_tc, max_work_w1, dev, stream));
          launch_maybe_pdl_smem(
              fn, dim3(static_cast<unsigned int>(grid_w1)), dim3(256u), smem_tc, stream, use_pdl,
              static_cast<const __nv_bfloat16*>(x_rot_ptr),
              static_cast<const float*>(sum_x_ptr),
              static_cast<const int32_t*>(sorted_tok_ptr),
              static_cast<const DecodeTile*>(tiles_ptr),
              static_cast<const int32_t*>(num_tiles_ptr),
              work_ctrs_ptr,
              reinterpret_cast<const uint32_t*>(w1_pool.data_ptr()),
              static_cast<const int64_t*>(w1_offsets.data_ptr<int64_t>()),
              static_cast<const int32_t*>(w1_codes.data_ptr<int32_t>()),
              static_cast<const float*>(w1_srow_u.data_ptr<float>()),
              reinterpret_cast<const __half*>(w1_svh_h.data_ptr()),
              reinterpret_cast<const __half*>(w2_suh_h.data_ptr()),
              shared_w2_suh,
              mid_rot_ptr, mid_sum_ptr,
              H, I, cs, inv_cs, use_pdl);
        } else {
          auto fn = cutlass_fitq2_v3_tc_w1_kernel<false>;
          const int grid_w1 = cap_grid(
              get_persist_grid(reinterpret_cast<const void*>(fn), 256, smem_tc, max_work_w1, dev, stream));
          launch_maybe_pdl_smem(
              fn, dim3(static_cast<unsigned int>(grid_w1)), dim3(256u), smem_tc, stream, use_pdl,
              static_cast<const __nv_bfloat16*>(x_rot_ptr),
              static_cast<const float*>(sum_x_ptr),
              static_cast<const int32_t*>(sorted_tok_ptr),
              static_cast<const DecodeTile*>(tiles_ptr),
              static_cast<const int32_t*>(num_tiles_ptr),
              work_ctrs_ptr,
              reinterpret_cast<const uint32_t*>(w1_pool.data_ptr()),
              static_cast<const int64_t*>(w1_offsets.data_ptr<int64_t>()),
              static_cast<const int32_t*>(w1_codes.data_ptr<int32_t>()),
              static_cast<const float*>(w1_srow_u.data_ptr<float>()),
              reinterpret_cast<const __half*>(w1_svh_h.data_ptr()),
              reinterpret_cast<const __half*>(w2_suh_h.data_ptr()),
              shared_w2_suh,
              mid_rot_ptr, mid_sum_ptr,
              H, I, cs, inv_cs, use_pdl);
        }
      }

      // Stage B2: Non-persistent 4-CTA/SM (max_ctas==0) or Persistent 3-CTA/SM Split-K TC W2
      if (use_np_tc) {
        const dim3 grid_w2(H >> 7, k_splits, max_tiles);
        if (use_no_atomic) {
          launch_maybe_pdl_smem(
              cutlass_fitq2_v3_tc_w2_np_kernel<true>, grid_w2, dim3(256u), smem_tc, stream, use_pdl,
              static_cast<const __nv_bfloat16*>(mid_rot_ptr),
              static_cast<const float*>(mid_sum_ptr),
              static_cast<const int32_t*>(sorted_orig_slot_ptr),
              static_cast<const float*>(sorted_wt_ptr),
              static_cast<const DecodeTile*>(tiles_ptr),
              static_cast<const int32_t*>(num_tiles_ptr),
              reinterpret_cast<const uint32_t*>(w2_pool.data_ptr()),
              static_cast<const int64_t*>(w2_offsets.data_ptr<int64_t>()),
              static_cast<const int32_t*>(w2_codes.data_ptr<int32_t>()),
              static_cast<const float*>(w2_srow_u.data_ptr<float>()),
              reinterpret_cast<const __half*>(w2_svh_h.data_ptr()),
              out_buf_ptr,
              R, I, H, k_splits, use_pdl);
        } else {
          launch_maybe_pdl_smem(
              cutlass_fitq2_v3_tc_w2_np_kernel<false>, grid_w2, dim3(256u), smem_tc, stream, use_pdl,
              static_cast<const __nv_bfloat16*>(mid_rot_ptr),
              static_cast<const float*>(mid_sum_ptr),
              static_cast<const int32_t*>(sorted_tok_ptr),
              static_cast<const float*>(sorted_wt_ptr),
              static_cast<const DecodeTile*>(tiles_ptr),
              static_cast<const int32_t*>(num_tiles_ptr),
              reinterpret_cast<const uint32_t*>(w2_pool.data_ptr()),
              static_cast<const int64_t*>(w2_offsets.data_ptr<int64_t>()),
              static_cast<const int32_t*>(w2_codes.data_ptr<int32_t>()),
              static_cast<const float*>(w2_srow_u.data_ptr<float>()),
              reinterpret_cast<const __half*>(w2_svh_h.data_ptr()),
              out_buf_ptr,
              R, I, H, k_splits, use_pdl);
        }
      } else {
        const int max_work_w2 = max_tiles * (H >> 7) * k_splits;
        if (use_no_atomic) {
          auto fn = cutlass_fitq2_v3_tc_w2_kernel<true>;
          const int grid_w2 = cap_grid(
              get_persist_grid(reinterpret_cast<const void*>(fn), 256, smem_tc, max_work_w2, dev, stream));
          launch_maybe_pdl_smem(
              fn, dim3(static_cast<unsigned int>(grid_w2)), dim3(256u), smem_tc, stream, use_pdl,
              static_cast<const __nv_bfloat16*>(mid_rot_ptr),
              static_cast<const float*>(mid_sum_ptr),
              static_cast<const int32_t*>(sorted_orig_slot_ptr),
              static_cast<const float*>(sorted_wt_ptr),
              static_cast<const DecodeTile*>(tiles_ptr),
              static_cast<const int32_t*>(num_tiles_ptr),
              work_ctrs_ptr + 1,
              reinterpret_cast<const uint32_t*>(w2_pool.data_ptr()),
              static_cast<const int64_t*>(w2_offsets.data_ptr<int64_t>()),
              static_cast<const int32_t*>(w2_codes.data_ptr<int32_t>()),
              static_cast<const float*>(w2_srow_u.data_ptr<float>()),
              reinterpret_cast<const __half*>(w2_svh_h.data_ptr()),
              out_buf_ptr,
              R, I, H, k_splits, use_pdl);
        } else {
          auto fn = cutlass_fitq2_v3_tc_w2_kernel<false>;
          const int grid_w2 = cap_grid(
              get_persist_grid(reinterpret_cast<const void*>(fn), 256, smem_tc, max_work_w2, dev, stream));
          launch_maybe_pdl_smem(
              fn, dim3(static_cast<unsigned int>(grid_w2)), dim3(256u), smem_tc, stream, use_pdl,
              static_cast<const __nv_bfloat16*>(mid_rot_ptr),
              static_cast<const float*>(mid_sum_ptr),
              static_cast<const int32_t*>(sorted_tok_ptr),
              static_cast<const float*>(sorted_wt_ptr),
              static_cast<const DecodeTile*>(tiles_ptr),
              static_cast<const int32_t*>(num_tiles_ptr),
              work_ctrs_ptr + 1,
              reinterpret_cast<const uint32_t*>(w2_pool.data_ptr()),
              static_cast<const int64_t*>(w2_offsets.data_ptr<int64_t>()),
              static_cast<const int32_t*>(w2_codes.data_ptr<int32_t>()),
              static_cast<const float*>(w2_srow_u.data_ptr<float>()),
              reinterpret_cast<const __half*>(w2_svh_h.data_ptr()),
              out_buf_ptr,
              R, I, H, k_splits, use_pdl);
        }
      }
    }

    // Stage C: Cast or deterministic lock-free reduction (with PDL).
    // When out is FP32 (out_is_f32 && !use_no_atomic), Stage B accumulated directly into
    // out.data_ptr<float>() (zeroed by Stage A), so skip fp32_to_bf16_vec4_kernel completely.
    if (use_no_atomic) {
      const dim3 grid_red(H >> 7, M);
      launch_maybe_pdl_smem(
          reduce_topk_to_bf16_kernel, grid_red, dim3(128u), 0u, stream, use_pdl,
          static_cast<const float*>(out_buf_ptr),
          static_cast<const int32_t*>(ids_i32.data_ptr<int32_t>()),
          reinterpret_cast<__nv_bfloat16*>(out.data_ptr()),
          topk, R, H, E, k_splits, use_pdl);
    } else if (!out_is_f32) {
      launch_maybe_pdl_smem(
          fp32_to_bf16_vec4_kernel, dim3(static_cast<unsigned int>(M)), dim3(192u), 0u, stream, use_pdl,
          static_cast<const float*>(out_buf_ptr),
          reinterpret_cast<__nv_bfloat16*>(out.data_ptr()),
          H, use_pdl);
    }
    return;
  }

  // ==========================================================================
  // Path B: Upgraded Small-M SIMT (BF16 mid_rot + K-staged SMEM <= 6 KiB)
  // ==========================================================================
  const bool do_group = (M > 1);
  const int W_max = do_group
      ? static_cast<int>(std::min<int64_t>(R, (static_cast<int64_t>(R) + 3LL * E) / 4LL))
      : R;

  size_t off = 0;
  const size_t off_out_buf = off;
  if (use_no_atomic) {
    off += align256(static_cast<size_t>(k_splits) * R * H * sizeof(float));
  } else if (!out_is_f32) {
    off += align256(static_cast<size_t>(M) * H * sizeof(float));
  }

  const size_t x_rot_rows = shared_w1_suh ? static_cast<size_t>(M) : static_cast<size_t>(R);
  const size_t off_x_rot = off;
  off += align256(x_rot_rows * H * sizeof(__nv_bfloat16));
  const size_t off_sum_x = off;
  off += align256(x_rot_rows * sizeof(float));

  const size_t off_mid_rot = off;
  off += align256(static_cast<size_t>(R) * I * sizeof(__nv_bfloat16));
  const size_t off_mid_sum = off;
  off += align256(static_cast<size_t>(R) * (I >> 7) * sizeof(float));

  size_t off_worklist = 0;
  size_t off_num_work = 0;
  size_t off_sorted_assign = 0;
  size_t off_work_ctrs = 0;
  if (do_group) {
    off_worklist = off;
    off += align256(static_cast<size_t>(W_max) * sizeof(WorkItem));
    off_num_work = off;
    off += align256(sizeof(int32_t));
    off_sorted_assign = off;
    off += align256(static_cast<size_t>(R) * sizeof(int32_t));
    off_work_ctrs = off;
    off += align256(2 * sizeof(int32_t));
  }

  auto workspace = torch::empty(
      {static_cast<int64_t>(off)}, x_c.options().dtype(torch::kUInt8));
  uint8_t* ws_base = workspace.data_ptr<uint8_t>();

  float* out_buf_ptr          = out_is_f32
      ? out.data_ptr<float>()
      : reinterpret_cast<float*>(ws_base + off_out_buf);
  __nv_bfloat16* x_rot_ptr    = reinterpret_cast<__nv_bfloat16*>(ws_base + off_x_rot);
  float* sum_x_ptr            = reinterpret_cast<float*>(ws_base + off_sum_x);
  __nv_bfloat16* mid_rot_ptr  = reinterpret_cast<__nv_bfloat16*>(ws_base + off_mid_rot);
  float* mid_sum_ptr          = reinterpret_cast<float*>(ws_base + off_mid_sum);
  WorkItem* worklist_ptr      = do_group ? reinterpret_cast<WorkItem*>(ws_base + off_worklist) : nullptr;
  int32_t* num_work_ptr       = do_group ? reinterpret_cast<int32_t*>(ws_base + off_num_work) : nullptr;
  int32_t* sorted_assign_ptr  = do_group ? reinterpret_cast<int32_t*>(ws_base + off_sorted_assign) : nullptr;
  int32_t* work_ctrs_ptr      = do_group ? reinterpret_cast<int32_t*>(ws_base + off_work_ctrs) : nullptr;

  // Stage 0
  {
    const size_t smem_rot = shared_w1_suh ? (static_cast<size_t>(H) * sizeof(float)) : 0u;
    const size_t smem_grp = do_group ? (static_cast<size_t>(3) * E * sizeof(int32_t)) : 0u;
    const size_t smem_0 = std::max(smem_rot, smem_grp);
    ensure_smem(reinterpret_cast<const void*>(fitq2_v3_simt_stage0_kernel), smem_0);
    const int grid_0 = M + (do_group ? 1 : 0);
    fitq2_v3_simt_stage0_kernel<<<grid_0, 256, smem_0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(x_c.data_ptr()),
        shared_w1_suh ? reinterpret_cast<const __half*>(w1_suh_h.data_ptr()) : nullptr,
        shared_w1_suh ? x_rot_ptr : nullptr,
        shared_w1_suh ? sum_x_ptr : nullptr,
        use_no_atomic ? nullptr : out_buf_ptr,
        ids_i32.data_ptr<int32_t>(),
        sorted_assign_ptr,
        worklist_ptr,
        num_work_ptr,
        work_ctrs_ptr,
        M, H, R, E);
  }

  // Stage 0b (only for 2D per-expert w1_suh)
  if (!shared_w1_suh) {
    const size_t smem_0b = static_cast<size_t>(H) * sizeof(float);
    ensure_smem(reinterpret_cast<const void*>(fitq2_v3_simt_prerot_2d_kernel), smem_0b);
    fitq2_v3_simt_prerot_2d_kernel<<<R, 256, smem_0b, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(x_c.data_ptr()),
        reinterpret_cast<const __half*>(w1_suh_h.data_ptr()),
        ids_i32.data_ptr<int32_t>(),
        x_rot_ptr,
        sum_x_ptr,
        topk, H, E);
  }

  // Stage 1: Small-M SIMT W1 (BF16 x_rot -> BF16 mid_rot)
  {
    const int k_stage_w1 = std::min(H, 1024);
    const int kMaxT = do_group ? 4 : 1;
    const size_t smem_w1 = std::max(
        static_cast<size_t>(kMaxT) * k_stage_w1 * sizeof(__nv_bfloat16),
        static_cast<size_t>(kMaxT) * 128 * sizeof(float));

    auto launch_w1 = [&](auto grp_tag, auto sh_tag) {
      constexpr bool kG = decltype(grp_tag)::value;
      constexpr bool kS = decltype(sh_tag)::value;
      constexpr int kMB = kG ? 2 : 4;
      if constexpr (kG) {
        const int max_work_w1 = W_max * (I >> 7);
        const int grid_w1 = cap_grid(get_persist_grid(
            reinterpret_cast<const void*>(fitq2_v3_simt_w1_kernel<kG, kS, kMB>),
            256, smem_w1, max_work_w1, dev, stream));
        fitq2_v3_simt_w1_kernel<kG, kS, kMB><<<grid_w1, 256, smem_w1, stream>>>(
            x_rot_ptr, sum_x_ptr, ids_i32.data_ptr<int32_t>(),
            worklist_ptr, num_work_ptr, work_ctrs_ptr,
            reinterpret_cast<const uint32_t*>(w1_pool.data_ptr()),
            w1_offsets.data_ptr<int64_t>(),
            w1_codes.data_ptr<int32_t>(),
            w1_srow_u.data_ptr<float>(),
            reinterpret_cast<const __half*>(w1_svh_h.data_ptr()),
            reinterpret_cast<const __half*>(w2_suh_h.data_ptr()),
            shared_w2_suh,
            mid_rot_ptr, mid_sum_ptr,
            topk, H, I, E, k_stage_w1, cs, inv_cs);
      } else {
        const dim3 grid_w1(I >> 7, R);
        fitq2_v3_simt_w1_kernel<kG, kS, kMB><<<grid_w1, 256, smem_w1, stream>>>(
            x_rot_ptr, sum_x_ptr, ids_i32.data_ptr<int32_t>(),
            nullptr, nullptr, nullptr,
            reinterpret_cast<const uint32_t*>(w1_pool.data_ptr()),
            w1_offsets.data_ptr<int64_t>(),
            w1_codes.data_ptr<int32_t>(),
            w1_srow_u.data_ptr<float>(),
            reinterpret_cast<const __half*>(w1_svh_h.data_ptr()),
            reinterpret_cast<const __half*>(w2_suh_h.data_ptr()),
            shared_w2_suh,
            mid_rot_ptr, mid_sum_ptr,
            topk, H, I, E, k_stage_w1, cs, inv_cs);
      }
    };

    if (do_group) {
      if (shared_w1_suh) launch_w1(std::true_type{}, std::true_type{});
      else launch_w1(std::true_type{}, std::false_type{});
    } else {
      if (shared_w1_suh) launch_w1(std::false_type{}, std::true_type{});
      else launch_w1(std::false_type{}, std::false_type{});
    }
  }

  // Stage 2: Small-M SIMT Split-K W2 (K-staged BF16 SMEM <= 4 KiB)
  {
    const int k_part = I / k_splits;
    const int k_stage_w2 = std::min(k_part, 512);
    const int kMaxT = do_group ? 4 : 1;
    const size_t smem_w2 = std::max(
        static_cast<size_t>(kMaxT) * k_stage_w2 * sizeof(__nv_bfloat16),
        static_cast<size_t>(kMaxT) * 128 * sizeof(float));

    auto launch_w2 = [&](auto grp_tag, auto na_tag) {
      constexpr bool kG = decltype(grp_tag)::value;
      constexpr bool kNA = decltype(na_tag)::value;
      constexpr int kMB = kG ? 2 : 4;
      if constexpr (kG) {
        const int max_work_w2 = W_max * (H >> 7) * k_splits;
        const int grid_w2 = cap_grid(get_persist_grid(
            reinterpret_cast<const void*>(fitq2_v3_simt_w2_kernel<kG, kNA, kMB>),
            256, smem_w2, max_work_w2, dev, stream));
        fitq2_v3_simt_w2_kernel<kG, kNA, kMB><<<grid_w2, 256, smem_w2, stream>>>(
            mid_rot_ptr, mid_sum_ptr, ids_i32.data_ptr<int32_t>(),
            worklist_ptr, num_work_ptr, work_ctrs_ptr + 1,
            wts_f32.data_ptr<float>(),
            reinterpret_cast<const uint32_t*>(w2_pool.data_ptr()),
            w2_offsets.data_ptr<int64_t>(),
            w2_codes.data_ptr<int32_t>(),
            w2_srow_u.data_ptr<float>(),
            reinterpret_cast<const __half*>(w2_svh_h.data_ptr()),
            out_buf_ptr,
            topk, R, I, H, E, k_splits, k_stage_w2);
      } else {
        const dim3 grid_w2(H >> 7, R, k_splits);
        fitq2_v3_simt_w2_kernel<kG, kNA, kMB><<<grid_w2, 256, smem_w2, stream>>>(
            mid_rot_ptr, mid_sum_ptr, ids_i32.data_ptr<int32_t>(),
            nullptr, nullptr, nullptr,
            wts_f32.data_ptr<float>(),
            reinterpret_cast<const uint32_t*>(w2_pool.data_ptr()),
            w2_offsets.data_ptr<int64_t>(),
            w2_codes.data_ptr<int32_t>(),
            w2_srow_u.data_ptr<float>(),
            reinterpret_cast<const __half*>(w2_svh_h.data_ptr()),
            out_buf_ptr,
            topk, R, I, H, E, k_splits, k_stage_w2);
      }
    };

    if (do_group) {
      if (use_no_atomic) launch_w2(std::true_type{}, std::true_type{});
      else launch_w2(std::true_type{}, std::false_type{});
    } else {
      if (use_no_atomic) launch_w2(std::false_type{}, std::true_type{});
      else launch_w2(std::false_type{}, std::false_type{});
    }
  }

  // Stage 3: Cast or deterministic lock-free reduction (skipped when out is FP32)
  if (use_no_atomic) {
    const dim3 grid_red(H >> 7, M);
    reduce_topk_to_bf16_kernel<<<grid_red, 128, 0, stream>>>(
        out_buf_ptr,
        ids_i32.data_ptr<int32_t>(),
        reinterpret_cast<__nv_bfloat16*>(out.data_ptr()),
        topk, R, H, E, k_splits, false);
  } else if (!out_is_f32) {
    fp32_to_bf16_vec4_kernel<<<M, 192, 0, stream>>>(
        out_buf_ptr,
        reinterpret_cast<__nv_bfloat16*>(out.data_ptr()),
        H, false);
  }
}

}  // namespace flan_fitq2_v3

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("fitq2_ml5_moe_forward",
        &flan_fitq2_v3::fitq2_ml5_moe_forward,
        "SM120 FITQ 2.0 v3 mixed-code fused non-gated Decode MoE forward "
        "(TILE_M=16 persistent TC + K-staged BF16 SIMT)",
        py::arg("x"), py::arg("topk_ids"), py::arg("topk_weights"),
        py::arg("w1_pool"), py::arg("w1_offsets"), py::arg("w1_codes"),
        py::arg("w1_srow_u"), py::arg("w1_suh"), py::arg("w1_svh"),
        py::arg("w2_pool"), py::arg("w2_offsets"), py::arg("w2_codes"),
        py::arg("w2_srow_u"), py::arg("w2_suh"), py::arg("w2_svh"),
        py::arg("clamp_scale"), py::arg("out"),
        py::arg("w2_k_splits_override") = 0,
        py::arg("tc_min_m") = 4,
        py::arg("no_atomic_w2") = 0,
        py::arg("max_ctas") = 0);
  m.def("reload_v3_b12_env",
        &flan_fitq2_v3::reload_v3_b12_env,
        "Reload cached FLAN_ML5_FITQ2_V3_FUSED_PERSIST and FLAN_ML5_FITQ2_V3_PDL env vars");
  m.def("get_current_stream_sm_count",
        &flan_fitq2_v3::get_current_stream_sm_count,
        "Query current CUDA stream SM count (GreenCtx-aware, falls back to device SM count)");
}
