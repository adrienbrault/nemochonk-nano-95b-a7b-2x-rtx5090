// SPDX-License-Identifier: Apache-2.0
// 100% Bit-Exact Lossless SM120 (RTX 5090, sm_120a, CUDA 13.2) BF12 + CSR
// Swap-AB Tensor Core LM Head CUDA C++ Extension.
//
// Target workload (Mistral 5 NemoChonk-Nano-95B-A7B TP=2 shard):
//   lm_head: [M, 3072] BF16 x [131072, 3072]^T BF16 -> [M, 131072] FP32 (or BF16)
//   - Raw BF16 weights:  768.0 MiB / GPU
//   - BF12 + CSR format: 576.8 MiB / GPU (top-15 exponents cover 99.9792% of
//     real output.weight; only ~83.6k CSR outliers = 0.0208%, 0.64/row)
//   - 100% bit-exact lossless reconstruction across all 65,536 BF16 bit patterns
//     (including +0.0, -0.0, subnormals, max-exp, Inf/NaN).
//
// Format specification (BF12_TILE_N = 16, BF12_CHUNK_K = 128):
//   - exp_lut[0..14]: top-15 most frequent normal BF16 exponents (1..254),
//     packed into 4 uint32_t registers (lut0..lut3); exp_lut[15] = 0 encodes
//     both exact +/-0.0 and CSR outlier slots so dense MMA multiplies outlier
//     slots by +0.0.
//   - packed_dense: uint8[N/16, K/128, 3072], contiguous & 32-byte aligned.
//     Each (n_tile, k_chunk) chunk (16 x 128 = 2,048 weights = 3,072 bytes) is
//     laid out directly in swap-AB mma.sync.aligned.m16n8k16.row.col lane order
//     as three contiguous 1,024-byte arrays (32 lanes x 32 bytes/lane):
//       [0..1023]    sm_lo[32][8 u32]:   sign+mantissa for MMA K-steps ks=0..3
//       [1024..2047] sm_hi[32][8 u32]:   sign+mantissa for MMA K-steps ks=4..7
//       [2048..3071] exp_all[32][8 u32]: 8 nibbles/u32 for MMA K-steps ks=0..7
//     Each warp reads one 16x128 chunk via 3 coalesced 256-bit streaming loads
//     (ld.global.nc.L1::no_allocate.L2::evict_first.v8.b32), unpacks directly to
//     MMA operand A registers via the 11-instruction prmt.b32 + lop3.b32 0xca
//     register-LUT sequence with ZERO shuffles and ZERO shared memory for W.
//   - CSR outlier table:
//       csr_row_ptr: int32[N + 1]
//       csr_col_val: uint32[nnz] packing (u16_weight << 16) | (col & 0xFFFF)
//     Fused into the FP32 accumulator epilogue before output store.
//
// Exports (TORCH_EXTENSION_NAME = _flan_bf12_csr_lm_head_C):
//   1. pack_bf12_csr(weight_bf16) -> (packed_dense, csr_row_ptr, csr_col_val, exp_lut_i32)
//   2. unpack_bf12_csr(packed_dense, csr_row_ptr, csr_col_val, exp_lut_i32, N, K) -> weight_bf16
//   3. exp_lut_to_regs(exp_lut_i32) -> (lut0, lut1, lut2, lut3)
//   4. lm_head_fp32(x_bf16, packed_dense, csr_row_ptr, csr_col_val,
//                   lut0, lut1, lut2, lut3, out_fp32, tile_cfg=0) -> out_fp32
//   5. lm_head_bf16(x_bf16, packed_dense, csr_row_ptr, csr_col_val,
//                   lut0, lut1, lut2, lut3, out_bf16, tile_cfg=0) -> out_bf16

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <torch/extension.h>

#include <algorithm>
#include <array>
#include <cstdint>
#include <tuple>
#include <vector>

namespace flan_bf12_csr_lm_head {

static constexpr int kBf12TileN = 16;
static constexpr int kBf12ChunkK = 128;
static constexpr int kBf12ChunkBytes = 3072;  // 1024 sm_lo + 1024 sm_hi + 1024 exp_all

struct ExpCodeMap {
  uint8_t code[256];
};

struct alignas(32) u32x8 {
  uint32_t r0, r1, r2, r3, r4, r5, r6, r7;
};

// ============================================================================
// Device Primitives: 256-bit SM120 streaming load, BF12 11-inst register-LUT
// unpack, cp.async X staging, and Swap-AB BF16->FP32 m16n8k16 MMA
// ============================================================================

template <bool kStreamW, bool kVolatile = false>
__device__ __forceinline__ u32x8 load_w_v8(const void* ptr) {
  u32x8 v;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200)
  if constexpr (kVolatile) {
    if constexpr (kStreamW) {
      asm volatile(
          "ld.global.nc.L1::no_allocate.L2::evict_first.v8.b32 "
          "{%0, %1, %2, %3, %4, %5, %6, %7}, [%8];\n"
          : "=r"(v.r0), "=r"(v.r1), "=r"(v.r2), "=r"(v.r3),
            "=r"(v.r4), "=r"(v.r5), "=r"(v.r6), "=r"(v.r7)
          : "l"(ptr)
          : "memory");
    } else {
      asm volatile(
          "ld.global.nc.v8.b32 "
          "{%0, %1, %2, %3, %4, %5, %6, %7}, [%8];\n"
          : "=r"(v.r0), "=r"(v.r1), "=r"(v.r2), "=r"(v.r3),
            "=r"(v.r4), "=r"(v.r5), "=r"(v.r6), "=r"(v.r7)
          : "l"(ptr)
          : "memory");
    }
  } else {
    if constexpr (kStreamW) {
      asm("ld.global.nc.L1::no_allocate.L2::evict_first.v8.b32 "
          "{%0, %1, %2, %3, %4, %5, %6, %7}, [%8];\n"
          : "=r"(v.r0), "=r"(v.r1), "=r"(v.r2), "=r"(v.r3),
            "=r"(v.r4), "=r"(v.r5), "=r"(v.r6), "=r"(v.r7)
          : "l"(ptr));
    } else {
      asm("ld.global.nc.v8.b32 "
          "{%0, %1, %2, %3, %4, %5, %6, %7}, [%8];\n"
          : "=r"(v.r0), "=r"(v.r1), "=r"(v.r2), "=r"(v.r3),
            "=r"(v.r4), "=r"(v.r5), "=r"(v.r6), "=r"(v.r7)
          : "l"(ptr));
    }
  }
#else
  const uint4* p4 = reinterpret_cast<const uint4*>(ptr);
  const uint4 a = __ldg(p4);
  const uint4 b = __ldg(p4 + 1);
  v.r0 = a.x; v.r1 = a.y; v.r2 = a.z; v.r3 = a.w;
  v.r4 = b.x; v.r5 = b.y; v.r6 = b.z; v.r7 = b.w;
#endif
  return v;
}

__device__ __forceinline__ void store_u32x8(void* ptr, const u32x8& v) {
  uint4* p4 = reinterpret_cast<uint4*>(ptr);
  p4[0] = make_uint4(v.r0, v.r1, v.r2, v.r3);
  p4[1] = make_uint4(v.r4, v.r5, v.r6, v.r7);
}

// Unpack 4 BF12 weights (sm4: 4 sign+mantissa bytes, nib4: 4 4-bit exp codes
// in bits [15:0]) into two packed bf16x2 words (w01, w23) using the exact
// prmt.b32 + lop3.b32 0xca register-LUT trick.
__device__ __forceinline__ void unpack_bf12_4(
    uint32_t sm4,
    uint32_t nib4,
    uint32_t lut0,
    uint32_t lut1,
    uint32_t lut2,
    uint32_t lut3,
    uint32_t& w01,
    uint32_t& w23) {
  const uint32_t sel3 = nib4 & 0x7777u;
  uint32_t lo4, hi4, mask4, e4, bf01_sm, bf23_sm, e01, e23;
  asm("prmt.b32 %0, %1, %2, %3;" : "=r"(lo4) : "r"(lut0), "r"(lut1), "r"(sel3));
  asm("prmt.b32 %0, %1, %2, %3;" : "=r"(hi4) : "r"(lut2), "r"(lut3), "r"(sel3));
  const uint32_t b3 = (nib4 >> 3) & 0x1111u;
  asm("prmt.b32 %0, %1, %2, %3;" : "=r"(mask4) : "r"(0x0000FF00u), "r"(0u), "r"(b3));
  asm("lop3.b32 %0, %1, %2, %3, 0xca;" : "=r"(e4) : "r"(mask4), "r"(hi4), "r"(lo4));
  const uint32_t sm_m = sm4 & 0x7F7F7F7Fu;
  const uint32_t sm_s = sm4 & 0x80808080u;
  asm("prmt.b32 %0, %1, %2, %3;" : "=r"(bf01_sm) : "r"(sm_m), "r"(sm_s), "r"(0x5140u));
  asm("prmt.b32 %0, %1, %2, %3;" : "=r"(bf23_sm) : "r"(sm_m), "r"(sm_s), "r"(0x7362u));
  asm("prmt.b32 %0, %1, %2, %3;" : "=r"(e01) : "r"(e4), "r"(0u), "r"(0x4140u));
  asm("prmt.b32 %0, %1, %2, %3;" : "=r"(e23) : "r"(e4), "r"(0u), "r"(0x4342u));
  // Non-overlapping bitfields: bf01_sm uses {0..6,15,16..22,31}, (e01<<7) uses {7..14,23..30}.
  // Addition compiles to a single LEA on SM120 and is bit-identical to bitwise OR.
  w01 = bf01_sm + (e01 << 7);
  w23 = bf23_sm + (e23 << 7);
}

__device__ __forceinline__ float bf16_u16_to_f32(uint16_t u16) {
  return __uint_as_float(static_cast<uint32_t>(u16) << 16);
}

// L1-bypassing 16-bit read for strided CSR X lookups (avoids 128B L1 line thrash;
// pulls only a single 32B sector from L2 where X[M, K] <= 384 KiB is hot).
__device__ __forceinline__ uint16_t ldg_bf16_u16_l2(const __nv_bfloat16* ptr) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200)
  uint16_t v;
  asm("ld.global.nc.L1::no_allocate.u16 %0, [%1];\n" : "=h"(v) : "l"(ptr));
  return v;
#elif defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  uint16_t v;
  asm("ld.global.cg.u16 %0, [%1];\n" : "=h"(v) : "l"(ptr));
  return v;
#else
  return *reinterpret_cast<const uint16_t*>(ptr);
#endif
}

// Streaming 128-bit store (evict-first in L1/L2) so write-only [M, N] FP32/BF16
// output logits (up to 33.6 MiB at M=64) never evict hot X activations from L2.
__device__ __forceinline__ void st_cs_f4(float4* ptr, const float4& v) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  asm volatile("st.global.cs.v4.f32 [%0], {%1, %2, %3, %4};\n"
               :
               : "l"(ptr), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w)
               : "memory");
#else
  *ptr = v;
#endif
}

__device__ __forceinline__ void st_cs_u4(uint4* ptr, const uint4& v) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  asm volatile("st.global.cs.v4.u32 [%0], {%1, %2, %3, %4};\n"
               :
               : "l"(ptr), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w)
               : "memory");
#else
  *ptr = v;
#endif
}

__device__ __forceinline__ void mma_m16n8k16_bf16(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
      "{%0, %1, %2, %3}, "
      "{%4, %5, %6, %7}, "
      "{%8, %9}, "
      "{%0, %1, %2, %3};\n"
      : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
        "r"(b0), "r"(b1));
}

__device__ __forceinline__ void cp_async_cg_16_pred(
    uint4* smem_dst, const void* gmem_src, bool pred) {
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
  *smem_dst = pred ? __ldg(reinterpret_cast<const uint4*>(gmem_src))
                   : make_uint4(0u, 0u, 0u, 0u);
#endif
}

__device__ __forceinline__ void cp_async_commit_group() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  asm volatile("cp.async.commit_group;\n" ::: "memory");
#endif
}

template <int kWaitGroups>
__device__ __forceinline__ void cp_async_wait_group() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  asm volatile("cp.async.wait_group %0;\n" : : "n"(kWaitGroups) : "memory");
#endif
}

// ============================================================================
// GPU Packer & Unpacker Kernels (100% Bit-Exact Lossless)
// ============================================================================

__device__ __forceinline__ bool is_bf12_outlier(
    uint16_t u16, const uint8_t* exp_to_code) {
  if ((u16 & 0x7FFFu) == 0u) {
    return false;  // +0.0 (0x0000) and -0.0 (0x8000) stay in dense (code=15)
  }
  const uint32_t exp = (u16 >> 7) & 0xFFu;
  if (exp == 0u || exp == 255u) {
    return true;   // Non-zero subnormal or Inf/NaN -> CSR outlier
  }
  return exp_to_code[exp] >= 15u;
}

__device__ __forceinline__ void encode_bf12_elem(
    uint16_t u16, const uint8_t* exp_to_code,
    uint8_t& sm_out, uint8_t& code_out) {
  if ((u16 & 0x7FFFu) == 0u) {
    // Preserve exact +0.0 (sm=0x00) and -0.0 (sm=0x80) using exp_lut[15] = 0.
    sm_out = static_cast<uint8_t>((u16 >> 8) & 0x80u);
    code_out = 15u;
    return;
  }
  const uint32_t exp = (u16 >> 7) & 0xFFu;
  if (exp == 0u || exp == 255u) {
    // Subnormal or Inf/NaN -> CSR outlier; dense slot holds +0.0.
    sm_out = 0u;
    code_out = 15u;
    return;
  }
  const uint8_t c = exp_to_code[exp];
  if (c < 15u) {
    sm_out = static_cast<uint8_t>(((u16 >> 8) & 0x80u) | (u16 & 0x7Fu));
    code_out = c;
  } else {
    // Rare normal exponent -> CSR outlier; dense slot holds +0.0.
    sm_out = 0u;
    code_out = 15u;
  }
}

__device__ __forceinline__ void encode_bf12_4(
    uint16_t w0, uint16_t w1, uint16_t w2, uint16_t w3,
    const uint8_t* exp_to_code,
    uint32_t& sm4_out, uint32_t& nib4_out) {
  uint8_t s0, c0, s1, c1, s2, c2, s3, c3;
  encode_bf12_elem(w0, exp_to_code, s0, c0);
  encode_bf12_elem(w1, exp_to_code, s1, c1);
  encode_bf12_elem(w2, exp_to_code, s2, c2);
  encode_bf12_elem(w3, exp_to_code, s3, c3);
  sm4_out = static_cast<uint32_t>(s0) |
            (static_cast<uint32_t>(s1) << 8) |
            (static_cast<uint32_t>(s2) << 16) |
            (static_cast<uint32_t>(s3) << 24);
  nib4_out = static_cast<uint32_t>(c0) |
             (static_cast<uint32_t>(c1) << 4) |
             (static_cast<uint32_t>(c2) << 8) |
             (static_cast<uint32_t>(c3) << 12);
}

__global__ void __launch_bounds__(256, 4)
bf12_exp_hist_kernel(
    const uint4* __restrict__ w_u4,
    int64_t total_u4,
    unsigned long long* __restrict__ g_hist) {
  __shared__ uint32_t s_hist[256];
  const int tid = static_cast<int>(threadIdx.x);
  s_hist[tid] = 0u;
  __syncthreads();

  const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
  for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + tid;
       i < total_u4; i += stride) {
    const uint4 v = __ldg(w_u4 + i);
    const uint32_t words[4] = {v.x, v.y, v.z, v.w};
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
      const uint32_t w = words[j];
      const uint16_t u0 = static_cast<uint16_t>(w & 0xFFFFu);
      const uint16_t u1 = static_cast<uint16_t>(w >> 16);
      if ((u0 & 0x7FFFu) != 0u) {
        const uint32_t e0 = (u0 >> 7) & 0xFFu;
        if (e0 != 0u && e0 != 255u) {
          atomicAdd(&s_hist[e0], 1u);
        }
      }
      if ((u1 & 0x7FFFu) != 0u) {
        const uint32_t e1 = (u1 >> 7) & 0xFFu;
        if (e1 != 0u && e1 != 255u) {
          atomicAdd(&s_hist[e1], 1u);
        }
      }
    }
  }
  __syncthreads();
  const uint32_t c = s_hist[tid];
  if (c != 0u) {
    atomicAdd(&g_hist[tid], static_cast<unsigned long long>(c));
  }
}

__global__ void __launch_bounds__(256, 4)
bf12_csr_count_rows_kernel(
    const uint16_t* __restrict__ w_u16,
    int N,
    int K,
    ExpCodeMap map,
    int32_t* __restrict__ row_counts) {
  const int warp_in_cta = static_cast<int>(threadIdx.x) >> 5;
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int row = static_cast<int>(blockIdx.x) * 8 + warp_in_cta;
  if (row >= N) return;

  const uint4* row_u4 = reinterpret_cast<const uint4*>(
      w_u16 + static_cast<int64_t>(row) * K);
  const int k_u4 = K >> 3;  // K % 128 == 0 -> exact multiple of 16

  int cnt = 0;
  for (int i = lane; i < k_u4; i += 32) {
    const uint4 v = __ldg(row_u4 + i);
    const uint32_t words[4] = {v.x, v.y, v.z, v.w};
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
      const uint32_t w = words[j];
      cnt += is_bf12_outlier(static_cast<uint16_t>(w & 0xFFFFu), map.code) ? 1 : 0;
      cnt += is_bf12_outlier(static_cast<uint16_t>(w >> 16), map.code) ? 1 : 0;
    }
  }

  #pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    cnt += __shfl_down_sync(0xFFFFFFFFu, cnt, off);
  }
  if (lane == 0) {
    row_counts[row] = cnt;
  }
}

__global__ void __launch_bounds__(256, 4)
bf12_csr_fill_rows_kernel(
    const uint16_t* __restrict__ w_u16,
    int N,
    int K,
    ExpCodeMap map,
    const int32_t* __restrict__ csr_row_ptr,
    uint32_t* __restrict__ csr_col_val) {
  const int warp_in_cta = static_cast<int>(threadIdx.x) >> 5;
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int row = static_cast<int>(blockIdx.x) * 8 + warp_in_cta;
  if (row >= N) return;

  int pos = csr_row_ptr[row];
  const int end = csr_row_ptr[row + 1];
  if (pos == end) return;

  const uint16_t* row_ptr = w_u16 + static_cast<int64_t>(row) * K;
  const uint32_t lane_mask = (1u << lane) - 1u;

  for (int kb = 0; kb < K; kb += 32) {
    const int col = kb + lane;
    const uint16_t u16 = __ldg(row_ptr + col);
    const bool out = is_bf12_outlier(u16, map.code);
    const uint32_t ballot = __ballot_sync(0xFFFFFFFFu, out);
    if (ballot != 0u) {
      if (out) {
        const int off = __popc(ballot & lane_mask);
        csr_col_val[pos + off] =
            (static_cast<uint32_t>(u16) << 16) | static_cast<uint32_t>(col & 0xFFFF);
      }
      pos += __popc(ballot);
    }
  }
}

__global__ void __launch_bounds__(128, 4)
bf12_pack_dense_kernel(
    const uint16_t* __restrict__ w_u16,
    int num_n_tiles,
    int num_k_chunks,
    int K,
    ExpCodeMap map,
    uint8_t* __restrict__ packed_dense) {
  const int warp_in_cta = static_cast<int>(threadIdx.x) >> 5;
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int64_t chunk_idx = static_cast<int64_t>(blockIdx.x) * 4 + warp_in_cta;
  const int64_t total_chunks = static_cast<int64_t>(num_n_tiles) * num_k_chunks;
  if (chunk_idx >= total_chunks) return;

  const int n_tile = static_cast<int>(chunk_idx / num_k_chunks);
  const int k_chunk = static_cast<int>(chunk_idx % num_k_chunks);

  const int g = lane >> 2;
  const int t0 = lane & 3;
  const int row0 = n_tile * kBf12TileN + g;
  const int row1 = row0 + 8;
  const int k_base = k_chunk * kBf12ChunkK;

  const uint32_t* r0_u32 = reinterpret_cast<const uint32_t*>(
      w_u16 + static_cast<int64_t>(row0) * K + k_base);
  const uint32_t* r1_u32 = reinterpret_cast<const uint32_t*>(
      w_u16 + static_cast<int64_t>(row1) * K + k_base);

  uint32_t sm_lo_arr[8];
  uint32_t sm_hi_arr[8];
  uint32_t exp_arr[8];

  #pragma unroll
  for (int ks = 0; ks < 8; ++ks) {
    const int u32_off0 = ks * 8 + t0;      // cols ks*16 + 2*t0 .. +1
    const int u32_off1 = u32_off0 + 4;     // cols ks*16 + 8 + 2*t0 .. +1
    const uint32_t p_r0_c0 = __ldg(r0_u32 + u32_off0);
    const uint32_t p_r1_c0 = __ldg(r1_u32 + u32_off0);
    const uint32_t p_r0_c1 = __ldg(r0_u32 + u32_off1);
    const uint32_t p_r1_c1 = __ldg(r1_u32 + u32_off1);

    uint32_t sm4_0, nib4_0, sm4_1, nib4_1;
    encode_bf12_4(
        static_cast<uint16_t>(p_r0_c0 & 0xFFFFu),
        static_cast<uint16_t>(p_r0_c0 >> 16),
        static_cast<uint16_t>(p_r1_c0 & 0xFFFFu),
        static_cast<uint16_t>(p_r1_c0 >> 16),
        map.code, sm4_0, nib4_0);
    encode_bf12_4(
        static_cast<uint16_t>(p_r0_c1 & 0xFFFFu),
        static_cast<uint16_t>(p_r0_c1 >> 16),
        static_cast<uint16_t>(p_r1_c1 & 0xFFFFu),
        static_cast<uint16_t>(p_r1_c1 >> 16),
        map.code, sm4_1, nib4_1);

    if (ks < 4) {
      sm_lo_arr[ks * 2 + 0] = sm4_0;
      sm_lo_arr[ks * 2 + 1] = sm4_1;
    } else {
      sm_hi_arr[(ks - 4) * 2 + 0] = sm4_0;
      sm_hi_arr[(ks - 4) * 2 + 1] = sm4_1;
    }
    exp_arr[ks] = nib4_0 | (nib4_1 << 16);
  }

  uint8_t* chunk_dst = packed_dense + chunk_idx * kBf12ChunkBytes;
  u32x8 v_lo = {sm_lo_arr[0], sm_lo_arr[1], sm_lo_arr[2], sm_lo_arr[3],
                sm_lo_arr[4], sm_lo_arr[5], sm_lo_arr[6], sm_lo_arr[7]};
  u32x8 v_hi = {sm_hi_arr[0], sm_hi_arr[1], sm_hi_arr[2], sm_hi_arr[3],
                sm_hi_arr[4], sm_hi_arr[5], sm_hi_arr[6], sm_hi_arr[7]};
  u32x8 v_ex = {exp_arr[0], exp_arr[1], exp_arr[2], exp_arr[3],
                exp_arr[4], exp_arr[5], exp_arr[6], exp_arr[7]};

  store_u32x8(chunk_dst + 0 + lane * 32, v_lo);
  store_u32x8(chunk_dst + 1024 + lane * 32, v_hi);
  store_u32x8(chunk_dst + 2048 + lane * 32, v_ex);
}

__global__ void __launch_bounds__(128, 4)
bf12_unpack_dense_kernel(
    const uint8_t* __restrict__ packed_dense,
    int num_n_tiles,
    int num_k_chunks,
    int K,
    uint32_t lut0,
    uint32_t lut1,
    uint32_t lut2,
    uint32_t lut3,
    uint16_t* __restrict__ out_u16) {
  const int warp_in_cta = static_cast<int>(threadIdx.x) >> 5;
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int64_t chunk_idx = static_cast<int64_t>(blockIdx.x) * 4 + warp_in_cta;
  const int64_t total_chunks = static_cast<int64_t>(num_n_tiles) * num_k_chunks;
  if (chunk_idx >= total_chunks) return;

  const int n_tile = static_cast<int>(chunk_idx / num_k_chunks);
  const int k_chunk = static_cast<int>(chunk_idx % num_k_chunks);

  const int g = lane >> 2;
  const int t0 = lane & 3;
  const int row0 = n_tile * kBf12TileN + g;
  const int row1 = row0 + 8;
  const int k_base = k_chunk * kBf12ChunkK;

  const uint8_t* chunk_src = packed_dense + chunk_idx * kBf12ChunkBytes;
  const u32x8 v_lo = load_w_v8<false>(chunk_src + 0 + lane * 32);
  const u32x8 v_hi = load_w_v8<false>(chunk_src + 1024 + lane * 32);
  const u32x8 v_ex = load_w_v8<false>(chunk_src + 2048 + lane * 32);

  const uint32_t sm_lo[8] = {v_lo.r0, v_lo.r1, v_lo.r2, v_lo.r3,
                             v_lo.r4, v_lo.r5, v_lo.r6, v_lo.r7};
  const uint32_t sm_hi[8] = {v_hi.r0, v_hi.r1, v_hi.r2, v_hi.r3,
                             v_hi.r4, v_hi.r5, v_hi.r6, v_hi.r7};
  const uint32_t ex_w[8]  = {v_ex.r0, v_ex.r1, v_ex.r2, v_ex.r3,
                             v_ex.r4, v_ex.r5, v_ex.r6, v_ex.r7};

  uint32_t* r0_u32 = reinterpret_cast<uint32_t*>(
      out_u16 + static_cast<int64_t>(row0) * K + k_base);
  uint32_t* r1_u32 = reinterpret_cast<uint32_t*>(
      out_u16 + static_cast<int64_t>(row1) * K + k_base);

  #pragma unroll
  for (int ks = 0; ks < 8; ++ks) {
    const uint32_t sm0 = (ks < 4) ? sm_lo[ks * 2 + 0] : sm_hi[(ks - 4) * 2 + 0];
    const uint32_t sm1 = (ks < 4) ? sm_lo[ks * 2 + 1] : sm_hi[(ks - 4) * 2 + 1];
    const uint32_t ew = ex_w[ks];
    uint32_t a0, a1, a2, a3;
    unpack_bf12_4(sm0, ew, lut0, lut1, lut2, lut3, a0, a1);
    unpack_bf12_4(sm1, ew >> 16, lut0, lut1, lut2, lut3, a2, a3);

    const int u32_off0 = ks * 8 + t0;
    const int u32_off1 = u32_off0 + 4;
    r0_u32[u32_off0] = a0;
    r1_u32[u32_off0] = a1;
    r0_u32[u32_off1] = a2;
    r1_u32[u32_off1] = a3;
  }
}

__global__ void __launch_bounds__(256, 4)
bf12_unpack_csr_overlay_kernel(
    const int32_t* __restrict__ csr_row_ptr,
    const uint32_t* __restrict__ csr_col_val,
    int N,
    int K,
    uint16_t* __restrict__ out_u16) {
  const int row = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (row >= N) return;
  const int p0 = csr_row_ptr[row];
  const int p1 = csr_row_ptr[row + 1];
  uint16_t* dst = out_u16 + static_cast<int64_t>(row) * K;
  for (int idx = p0; idx < p1; ++idx) {
    const uint32_t cv = csr_col_val[idx];
    const int col = static_cast<int>(cv & 0xFFFFu);
    const uint16_t u16 = static_cast<uint16_t>(cv >> 16);
    dst[col] = u16;
  }
}

// ============================================================================
// MMA Step & CSR Epilogue Helpers for BF12+CSR LM Head Kernels
// ============================================================================

template <int kMT>
__device__ __forceinline__ void mma_k16_step_ldg_x(
    float (&acc)[kMT][4],
    uint32_t sm0,
    uint32_t sm1,
    uint32_t exp_word,
    uint32_t lut0,
    uint32_t lut1,
    uint32_t lut2,
    uint32_t lut3,
    const uint32_t* __restrict__ x_u32,
    int M,
    int k_u32_stride,
    int m_base,
    int g,
    int t0,
    int k_u32_off) {
  uint32_t a0, a1, a2, a3;
  unpack_bf12_4(sm0, exp_word, lut0, lut1, lut2, lut3, a0, a1);
  unpack_bf12_4(sm1, exp_word >> 16, lut0, lut1, lut2, lut3, a2, a3);

  #pragma unroll
  for (int mt = 0; mt < kMT; ++mt) {
    const int gm = m_base + mt * 8 + g;
    uint32_t b0 = 0u;
    uint32_t b1 = 0u;
    if (gm < M) {
      const uint32_t* x_row =
          x_u32 + static_cast<int64_t>(gm) * k_u32_stride + k_u32_off + t0;
      b0 = __ldg(x_row);
      b1 = __ldg(x_row + 4);
    }
    mma_m16n8k16_bf16(
        acc[mt][0], acc[mt][1], acc[mt][2], acc[mt][3],
        a0, a1, a2, a3, b0, b1);
  }
}

template <int kMT>
__device__ __forceinline__ void mma_k16_step_smem_x_pad(
    float (&acc)[kMT][4],
    uint32_t sm0,
    uint32_t sm1,
    uint32_t exp_word,
    uint32_t lut0,
    uint32_t lut1,
    uint32_t lut2,
    uint32_t lut3,
    const uint32_t* stage_u32,
    int g,
    int t0,
    int k_smem_u32_off) {
  uint32_t a0, a1, a2, a3;
  unpack_bf12_4(sm0, exp_word, lut0, lut1, lut2, lut3, a0, a1);
  unpack_bf12_4(sm1, exp_word >> 16, lut0, lut1, lut2, lut3, a2, a3);

  constexpr int kStrideU32 = 17 * 4;  // 68 u32 (% 32 == 4 -> 0-way bank conflict, constant offset!)
  constexpr int kMtRowStrideU32 = 8 * kStrideU32;
  const uint32_t* x_base = stage_u32 + g * kStrideU32 + k_smem_u32_off + t0;

  #pragma unroll
  for (int mt = 0; mt < kMT; ++mt) {
    const uint32_t* x_row = x_base + mt * kMtRowStrideU32;
    const uint32_t b0 = x_row[0];
    const uint32_t b1 = x_row[4];
    mma_m16n8k16_bf16(
        acc[mt][0], acc[mt][1], acc[mt][2], acc[mt][3],
        a0, a1, a2, a3, b0, b1);
  }
}

template <int kMT, int kStepKs>
__device__ __forceinline__ void mma_k16_step_smem_x_swz(
    float (&acc)[kMT][4],
    uint32_t sm0,
    uint32_t sm1,
    uint32_t exp_word,
    uint32_t lut0,
    uint32_t lut1,
    uint32_t lut2,
    uint32_t lut3,
    const uint32_t* stage_u32,
    int g,
    int t0) {
  uint32_t a0, a1, a2, a3;
  unpack_bf12_4(sm0, exp_word, lut0, lut1, lut2, lut3, a0, a1);
  unpack_bf12_4(sm1, exp_word >> 16, lut0, lut1, lut2, lut3, a2, a3);

  // Zero-padding XOR-swizzled SMEM stage (used at BM=64 for exact 32 KiB -> 3 CTAs/SM)
  const int u32_c0 = (((kStepKs * 2) ^ g) << 2) + t0;
  const int u32_c1 = (((kStepKs * 2 + 1) ^ g) << 2) + t0;
  const uint32_t* x_row_base = stage_u32 + g * 64;

  #pragma unroll
  for (int mt = 0; mt < kMT; ++mt) {
    const uint32_t* row = x_row_base + mt * (8 * 64);
    const uint32_t b0 = row[u32_c0];
    const uint32_t b1 = row[u32_c1];
    mma_m16n8k16_bf16(
        acc[mt][0], acc[mt][1], acc[mt][2], acc[mt][3],
        a0, a1, a2, a3, b0, b1);
  }
}

template <int BM, int kThreads, bool kSwz>
__device__ __forceinline__ void issue_x_tile_cp_async(
    uint4* dst_base,
    const __nv_bfloat16* __restrict__ x,
    int M, int K, int m_base, int kb_tile, int tid) {
  constexpr int kBkU4 = kBf12ChunkK / 8;  // 16 uint4 = 128 BF16
  constexpr int kStrideU4 = kSwz ? 16 : 17;
  constexpr int kTotalU4 = BM * kBkU4;

  if constexpr (kTotalU4 < kThreads) {
    if (tid < kTotalU4) {
      const int ml = tid >> 4;
      const int c8 = tid & 15;
      const int gm = m_base + ml;
      const int gk = kb_tile + (c8 << 3);
      const bool valid = (gm < M) && (gk < K);
      const void* src = valid
          ? static_cast<const void*>(x + static_cast<int64_t>(gm) * K + gk)
          : static_cast<const void*>(x);
      const int dst_c8 = kSwz ? (c8 ^ (ml & 7)) : c8;
      cp_async_cg_16_pred(dst_base + ml * kStrideU4 + dst_c8, src, valid);
    }
  } else {
    static_assert((kTotalU4 % kThreads) == 0,
                  "Total X uint4 loads per tile must be a multiple of kThreads");
    constexpr int kIters = kTotalU4 / kThreads;
    #pragma unroll
    for (int it = 0; it < kIters; ++it) {
      const int idx = tid + it * kThreads;
      const int ml = idx >> 4;
      const int c8 = idx & 15;
      const int gm = m_base + ml;
      const int gk = kb_tile + (c8 << 3);
      const bool valid = (gm < M) && (gk < K);
      const void* src = valid
          ? static_cast<const void*>(x + static_cast<int64_t>(gm) * K + gk)
          : static_cast<const void*>(x);
      const int dst_c8 = kSwz ? (c8 ^ (ml & 7)) : c8;
      cp_async_cg_16_pred(dst_base + ml * kStrideU4 + dst_c8, src, valid);
    }
  }
  cp_async_commit_group();
}

// SMEM-fused CSR outlier accumulation: reads X directly from the current
// on-chip SMEM X stage (0 bytes of L2 traffic for X, 0 extra barriers!).
template <int kMT, bool kSwz>
__device__ __forceinline__ void add_csr_from_smem(
    float (&acc)[kMT][4],
    int acc_col_off,
    const __nv_bfloat16* stage_bf16,
    float wf,
    int col_loc,
    int t0) {
  if constexpr (kSwz) {
    const int swz_c0 = col_loc ^ ((t0 * 2) << 3);
    const int swz_c1 = col_loc ^ ((t0 * 2 + 1) << 3);
    const int base_m0 = (t0 * 2) * 128 + swz_c0;
    const int base_m1 = (t0 * 2 + 1) * 128 + swz_c1;
    #pragma unroll
    for (int mt = 0; mt < kMT; ++mt) {
      const float x0 = __bfloat162float(stage_bf16[base_m0 + mt * (8 * 128)]);
      const float x1 = __bfloat162float(stage_bf16[base_m1 + mt * (8 * 128)]);
      acc[mt][acc_col_off + 0] = fmaf(wf, x0, acc[mt][acc_col_off + 0]);
      acc[mt][acc_col_off + 1] = fmaf(wf, x1, acc[mt][acc_col_off + 1]);
    }
  } else {
    constexpr int kRowBf16 = 17 * 8;  // 136 BF16 per padded row
    const int base_m0 = (t0 * 2) * kRowBf16 + col_loc;
    const int base_m1 = (t0 * 2 + 1) * kRowBf16 + col_loc;
    #pragma unroll
    for (int mt = 0; mt < kMT; ++mt) {
      const float x0 = __bfloat162float(stage_bf16[base_m0 + mt * (8 * kRowBf16)]);
      const float x1 = __bfloat162float(stage_bf16[base_m1 + mt * (8 * kRowBf16)]);
      acc[mt][acc_col_off + 0] = fmaf(wf, x0, acc[mt][acc_col_off + 0]);
      acc[mt][acc_col_off + 1] = fmaf(wf, x1, acc[mt][acc_col_off + 1]);
    }
  }
}

// ============================================================================
// Unified Epilogue: Stage FP32 to SMEM -> Fused Coalesced CSR Outlier Add
// (with all 32 MMA acc regs dead -> 0 register pressure!) -> Coalesced STG.128
// ============================================================================
template <int BM, int BN, int kKWarps, int kThreads, int kMT, bool kOutFp32, bool kDoEpilogueCsr>
__device__ __forceinline__ void store_epilogue_with_csr(
    uint4* raw_smem,
    float (&acc)[kMT][4],
    const __nv_bfloat16* __restrict__ x,
    const int32_t* __restrict__ csr_row_ptr,
    const uint32_t* __restrict__ csr_col_val,
    int nnz,
    void* __restrict__ out_raw,
    int M, int N, int K,
    int m_base, int n_base,
    int n_local_0, int n_local_1,
    int k_warp, int t0, int tid) {
  static_assert(kKWarps == 1 || kKWarps == 2 || kKWarps == 4,
                "Only kKWarps == 1, 2, or 4 supported");
  static_assert(kThreads >= BN, "Need at least BN threads for CSR epilogue");

  constexpr int kStrideF32 = BN + 4;  // 16B-aligned, % 32 == 4 -> 0-way bank conflicts
  constexpr int kEpiSlice = BM * kStrideF32;
  const int m_valid = (M - m_base < BM) ? (M - m_base) : BM;

  float* epi_f32 = reinterpret_cast<float*>(raw_smem);
  float* my_slice = (kKWarps == 1) ? epi_f32 : (epi_f32 + k_warp * kEpiSlice);

  #pragma unroll
  for (int mt = 0; mt < kMT; ++mt) {
    const int m0 = mt * 8 + t0 * 2;
    const int m1 = m0 + 1;
    my_slice[m0 * kStrideF32 + n_local_0] = acc[mt][0];
    my_slice[m1 * kStrideF32 + n_local_0] = acc[mt][1];
    my_slice[m0 * kStrideF32 + n_local_1] = acc[mt][2];
    my_slice[m1 * kStrideF32 + n_local_1] = acc[mt][3];
  }
  __syncthreads();

  // Fused lossless CSR outlier accumulation directly into slice 0 in SMEM
  // (skipped when kDoEpilogueCsr == false because SMEM-X path already fused CSR
  // directly from on-chip SMEM X during the K-loop with zero L2 traffic!).
  if constexpr (kDoEpilogueCsr) {
    if (nnz > 0) {
    if constexpr (BM <= 8) {
      // 1 thread per column (measured <2 us overhead at M=1..8)
      if (tid < BN) {
        const int gn = n_base + tid;
        const int p0 = __ldg(csr_row_ptr + gn);
        const int p1 = __ldg(csr_row_ptr + gn + 1);
        for (int idx = p0; idx < p1; ++idx) {
          const uint32_t cv = __ldg(csr_col_val + idx);
          const int col = static_cast<int>(cv & 0xFFFFu);
          const float wf = bf16_u16_to_f32(static_cast<uint16_t>(cv >> 16));
          const __nv_bfloat16* x_col = x + static_cast<int64_t>(m_base) * K + col;
          for (int ml = 0; ml < m_valid; ++ml) {
            const float xf = __bfloat162float(__ldg(x_col));
            epi_f32[ml * kStrideF32 + tid] = fmaf(wf, xf, epi_f32[ml * kStrideF32 + tid]);
            x_col += K;
          }
        }
      }
    } else {
      // Compact warp-cooperative 32-lane ml-parallel CSR for BM >= 16:
      // Each warp owns BN / kWarps columns (4, 8, or 16). Uses L1-bypassing
      // 32B-sector L2 loads (ldg_bf16_u16_l2) so strided X[ml, col] lookups
      // never thrash L1 cache lines, while keeping register footprint minimal.
      constexpr int kWarps = kThreads / 32;
      constexpr int kColsPerWarp = BN / kWarps;
      static_assert(kColsPerWarp >= 1 && kColsPerWarp <= 32 && (BN % kWarps) == 0,
                    "BN must be divisible by kWarps with <= 32 cols/warp");
      const int warp_id_csr = tid >> 5;
      const int lane_csr = tid & 31;
      const int nl_start = warp_id_csr * kColsPerWarp;

      int p0 = 0;
      int p1 = 0;
      if (lane_csr < kColsPerWarp) {
        const int gn = n_base + nl_start + lane_csr;
        p0 = __ldg(csr_row_ptr + gn);
        p1 = __ldg(csr_row_ptr + gn + 1);
      }
      uint32_t active =
          __ballot_sync(0xFFFFFFFFu, (lane_csr < kColsPerWarp) && (p0 < p1));
      while (active != 0u) {
        const int c = __ffs(active) - 1;
        active &= (active - 1u);
        const int cp0 = __shfl_sync(0xFFFFFFFFu, p0, c);
        const int cp1 = __shfl_sync(0xFFFFFFFFu, p1, c);
        const int nl = nl_start + c;
        for (int idx = cp0; idx < cp1; ++idx) {
          const uint32_t cv = __ldg(csr_col_val + idx);
          const int col = static_cast<int>(cv & 0xFFFFu);
          const float wf = bf16_u16_to_f32(static_cast<uint16_t>(cv >> 16));
          if constexpr (BM > 32) {
            const int ml2 = lane_csr + 32;
            const bool v0 = (lane_csr < m_valid);
            const bool v1 = (ml2 < m_valid);
            const uint16_t u0 = v0
                ? ldg_bf16_u16_l2(x + static_cast<int64_t>(m_base + lane_csr) * K + col)
                : 0u;
            const uint16_t u1 = v1
                ? ldg_bf16_u16_l2(x + static_cast<int64_t>(m_base + ml2) * K + col)
                : 0u;
            if (v0) {
              epi_f32[lane_csr * kStrideF32 + nl] =
                  fmaf(wf, bf16_u16_to_f32(u0), epi_f32[lane_csr * kStrideF32 + nl]);
            }
            if (v1) {
              epi_f32[ml2 * kStrideF32 + nl] =
                  fmaf(wf, bf16_u16_to_f32(u1), epi_f32[ml2 * kStrideF32 + nl]);
            }
          } else {
            if (lane_csr < m_valid) {
              const uint16_t u0 =
                  ldg_bf16_u16_l2(x + static_cast<int64_t>(m_base + lane_csr) * K + col);
              epi_f32[lane_csr * kStrideF32 + nl] =
                  fmaf(wf, bf16_u16_to_f32(u0), epi_f32[lane_csr * kStrideF32 + nl]);
            }
          }
        }
      }
    }
    __syncthreads();
    }
  }

  auto load_f4 = [&](int off) -> float4 {
    const float4 a = *reinterpret_cast<const float4*>(epi_f32 + off);
    if constexpr (kKWarps == 1) {
      return a;
    } else if constexpr (kKWarps == 2) {
      const float4 b = *reinterpret_cast<const float4*>(epi_f32 + kEpiSlice + off);
      return make_float4(a.x + b.x, a.y + b.y, a.z + b.z, a.w + b.w);
    } else {
      const float4 b = *reinterpret_cast<const float4*>(epi_f32 + 1 * kEpiSlice + off);
      const float4 c = *reinterpret_cast<const float4*>(epi_f32 + 2 * kEpiSlice + off);
      const float4 d = *reinterpret_cast<const float4*>(epi_f32 + 3 * kEpiSlice + off);
      return make_float4(
          (a.x + b.x) + (c.x + d.x),
          (a.y + b.y) + (c.y + d.y),
          (a.z + b.z) + (c.z + d.z),
          (a.w + b.w) + (c.w + d.w));
    }
  };

  auto load_f1 = [&](int off) -> float {
    if constexpr (kKWarps == 1) {
      return epi_f32[off];
    } else if constexpr (kKWarps == 2) {
      return epi_f32[off] + epi_f32[kEpiSlice + off];
    } else {
      return (epi_f32[off] + epi_f32[1 * kEpiSlice + off]) +
             (epi_f32[2 * kEpiSlice + off] + epi_f32[3 * kEpiSlice + off]);
    }
  };

  if constexpr (kOutFp32) {
    float* out_f32 = reinterpret_cast<float*>(out_raw);
    const bool aligned16 = (reinterpret_cast<uintptr_t>(out_f32) & 15u) == 0u;
    if (aligned16) {
      constexpr int kBnF4 = BN / 4;
      constexpr int kBnF4Shift =
          (kBnF4 == 32) ? 5 : ((kBnF4 == 16) ? 4 : ((kBnF4 == 8) ? 3 : 2));
      constexpr int kBnF4Mask = kBnF4 - 1;
      const int total_f4 = m_valid * kBnF4;
      for (int idx = tid; idx < total_f4; idx += kThreads) {
        const int ml = idx >> kBnF4Shift;
        const int c4 = idx & kBnF4Mask;
        const float4 v = load_f4(ml * kStrideF32 + (c4 << 2));
        st_cs_f4(
            reinterpret_cast<float4*>(
                out_f32 + static_cast<int64_t>(m_base + ml) * N + n_base + (c4 << 2)),
            v);
      }
    } else {
      constexpr int kBnShift =
          (BN == 128) ? 7 : ((BN == 64) ? 6 : ((BN == 32) ? 5 : 4));
      constexpr int kBnMask = BN - 1;
      const int total_elems = m_valid * BN;
      for (int idx = tid; idx < total_elems; idx += kThreads) {
        const int ml = idx >> kBnShift;
        const int nl = idx & kBnMask;
        out_f32[static_cast<int64_t>(m_base + ml) * N + (n_base + nl)] =
            load_f1(ml * kStrideF32 + nl);
      }
    }
  } else {
    __nv_bfloat16* out_bf16 = reinterpret_cast<__nv_bfloat16*>(out_raw);
    const bool aligned16 = (reinterpret_cast<uintptr_t>(out_bf16) & 15u) == 0u;
    if (aligned16) {
      constexpr int kBnU4 = BN / 8;
      constexpr int kBnU4Shift =
          (kBnU4 == 16) ? 4 : ((kBnU4 == 8) ? 3 : ((kBnU4 == 4) ? 2 : 1));
      constexpr int kBnU4Mask = kBnU4 - 1;
      const int total_u4 = m_valid * kBnU4;
      for (int idx = tid; idx < total_u4; idx += kThreads) {
        const int ml = idx >> kBnU4Shift;
        const int c8 = idx & kBnU4Mask;
        const int off = ml * kStrideF32 + (c8 << 3);
        const float4 v0 = load_f4(off);
        const float4 v1 = load_f4(off + 4);
        const __nv_bfloat162 b0 = __floats2bfloat162_rn(v0.x, v0.y);
        const __nv_bfloat162 b1 = __floats2bfloat162_rn(v0.z, v0.w);
        const __nv_bfloat162 b2 = __floats2bfloat162_rn(v1.x, v1.y);
        const __nv_bfloat162 b3 = __floats2bfloat162_rn(v1.z, v1.w);
        uint4 pack;
        pack.x = *reinterpret_cast<const uint32_t*>(&b0);
        pack.y = *reinterpret_cast<const uint32_t*>(&b1);
        pack.z = *reinterpret_cast<const uint32_t*>(&b2);
        pack.w = *reinterpret_cast<const uint32_t*>(&b3);
        st_cs_u4(
            reinterpret_cast<uint4*>(
                out_bf16 + static_cast<int64_t>(m_base + ml) * N + n_base + (c8 << 3)),
            pack);
      }
    } else {
      constexpr int kBnShift =
          (BN == 128) ? 7 : ((BN == 64) ? 6 : ((BN == 32) ? 5 : 4));
      constexpr int kBnMask = BN - 1;
      const int total_elems = m_valid * BN;
      for (int idx = tid; idx < total_elems; idx += kThreads) {
        const int ml = idx >> kBnShift;
        const int nl = idx & kBnMask;
        out_bf16[static_cast<int64_t>(m_base + ml) * N + (n_base + nl)] =
            __float2bfloat16_rn(load_f1(ml * kStrideF32 + nl));
      }
    }
  }
}

// ============================================================================
// Main Unified Swap-AB BF12+CSR LM Head Kernel
//   - kUseSmemX == false: zero-SMEM L1/L2 __ldg X path (ZERO __syncthreads() in
//     the entire K-loop, maximum warp-independent HBM MLP).
//   - kUseSmemX == true:  2-stage cp.async.cg bank-conflict-free SMEM X path
//     (guarantees 1x X load per CTA shared across kNWarps warps).
//   - Half-chunk overlapped 256-bit v8.b32 weight prefetching (<= 28 peak weight
//     regs, 0/0/0 ptxas spills across every instantiated template!).
// ============================================================================
template <
    int BM,
    int BN,
    int kNWarps,
    int kKWarps,
    bool kUseSmemX,
    bool kStreamW,
    bool kOutFp32>
__global__ void __launch_bounds__(
    kNWarps * kKWarps * 32,
    (kNWarps * kKWarps == 2) ? 4
    : ((kNWarps * kKWarps == 4)
           ? ((kUseSmemX && BM == 64) ? 3 : ((kUseSmemX && BM == 32) ? 5 : 4))
           : 2))
bf12_csr_lm_head_sm120_kernel(
    const __nv_bfloat16* __restrict__ x,
    const uint8_t* __restrict__ packed_dense,
    const int32_t* __restrict__ csr_row_ptr,
    const uint32_t* __restrict__ csr_col_val,
    int nnz,
    uint32_t lut0,
    uint32_t lut1,
    uint32_t lut2,
    uint32_t lut3,
    void* __restrict__ out_raw,
    int M, int N, int K) {
  static_assert(BM == 8 || BM == 16 || BM == 32 || BM == 64,
                "BM must be 8, 16, 32, or 64");
  static_assert(BN == kNWarps * 16, "BN must equal kNWarps * 16");
  static_assert(BN == 16 || BN == 32 || BN == 64 || BN == 128,
                "BN must be 16, 32, 64, or 128");
  static_assert(kKWarps == 1 || kKWarps == 2 || kKWarps == 4,
                "kKWarps must be 1, 2, or 4");
  static_assert(!(kUseSmemX && kKWarps > 1), "SMEM-X path uses kKWarps == 1");

  constexpr int kThreads = kNWarps * kKWarps * 32;
  constexpr int kMT = BM / 8;

  // SMEM X staging:
  //   - BM == 64: zero-padding XOR-swizzled 2x64x16 u4 = exact 32,768 B (32 KiB) -> 3 CTAs/SM!
  //   - BM <= 32: +1 u4 padded 2xBMx17 u4 (constant immediate LDS offsets, ~87 regs -> 5 CTAs/SM!)
  constexpr bool kSwzSmem = (BM == 64);
  constexpr int kStageU4 = BM * (kSwzSmem ? 16 : 17);
  constexpr size_t kXBufU4 = kUseSmemX ? (static_cast<size_t>(2) * kStageU4) : 0u;

  constexpr size_t kEpiU4 = static_cast<size_t>(kKWarps) * BM * (BN + 4) / 4;
  constexpr size_t kSmemU4 = (kXBufU4 > kEpiU4) ? kXBufU4 : kEpiU4;

  __shared__ uint4 raw_smem[kSmemU4];

  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int g = lane >> 2;
  const int t0 = lane & 3;
  const int warp_id_init = static_cast<int>(threadIdx.x) >> 5;
  constexpr int kKShift = (kKWarps == 4) ? 2 : ((kKWarps == 2) ? 1 : 0);
  const int n_warp_init = warp_id_init >> kKShift;
  const int k_warp_init = warp_id_init & (kKWarps - 1);
  const int m_base = static_cast<int>(blockIdx.x) * BM;
  const int n_tile = static_cast<int>(blockIdx.y) * kNWarps + n_warp_init;
  const int num_k_chunks = K >> 7;  // K / 128

  float acc[kMT][4];
  #pragma unroll
  for (int mt = 0; mt < kMT; ++mt) {
    acc[mt][0] = 0.0f;
    acc[mt][1] = 0.0f;
    acc[mt][2] = 0.0f;
    acc[mt][3] = 0.0f;
  }

  const uint8_t* n_tile_base =
      packed_dense +
      (static_cast<int64_t>(n_tile) * num_k_chunks) * kBf12ChunkBytes +
      lane * 32;

  if constexpr (!kUseSmemX) {
    // ========================================================================
    // Zero-SMEM L1/L2 __ldg X path: ZERO __syncthreads() in main K-loop!
    //   - BM <= 16: full 1-chunk-ahead prefetch of BOTH sm_lo and exp_w!
    //   - BM == 32: 3 x u32x8 half-chunk overlapped weight pipeline.
    //   - BM == 64: 2 x u32x8 volatile path (0/0/0 spills).
    // ========================================================================
    const uint32_t* x_u32 = reinterpret_cast<const uint32_t*>(x);
    const int k_u32_stride = K >> 1;

    if (k_warp_init < num_k_chunks) {
      const uint8_t* cur_ptr =
          n_tile_base + static_cast<int64_t>(k_warp_init) * kBf12ChunkBytes;
      constexpr int64_t kStepBytes = static_cast<int64_t>(kKWarps) * kBf12ChunkBytes;

      if constexpr (BM <= 16) {
        u32x8 sm_lo = load_w_v8<kStreamW>(cur_ptr + 0);
        u32x8 exp_w = load_w_v8<kStreamW>(cur_ptr + 2048);

        for (int kc = k_warp_init; kc < num_k_chunks; kc += kKWarps) {
          const bool has_next = (kc + kKWarps) < num_k_chunks;
          const int k_u32_base = kc * 64;

          const u32x8 sm_hi = load_w_v8<kStreamW>(cur_ptr + 1024);

          mma_k16_step_ldg_x<kMT>(acc, sm_lo.r0, sm_lo.r1, exp_w.r0, lut0, lut1, lut2, lut3, x_u32, M, k_u32_stride, m_base, g, t0, k_u32_base + 0);
          mma_k16_step_ldg_x<kMT>(acc, sm_lo.r2, sm_lo.r3, exp_w.r1, lut0, lut1, lut2, lut3, x_u32, M, k_u32_stride, m_base, g, t0, k_u32_base + 8);
          mma_k16_step_ldg_x<kMT>(acc, sm_lo.r4, sm_lo.r5, exp_w.r2, lut0, lut1, lut2, lut3, x_u32, M, k_u32_stride, m_base, g, t0, k_u32_base + 16);
          mma_k16_step_ldg_x<kMT>(acc, sm_lo.r6, sm_lo.r7, exp_w.r3, lut0, lut1, lut2, lut3, x_u32, M, k_u32_stride, m_base, g, t0, k_u32_base + 24);

          u32x8 next_exp;
          if (has_next) {
            cur_ptr += kStepBytes;
            sm_lo = load_w_v8<kStreamW>(cur_ptr + 0);
            next_exp = load_w_v8<kStreamW>(cur_ptr + 2048);
          }

          mma_k16_step_ldg_x<kMT>(acc, sm_hi.r0, sm_hi.r1, exp_w.r4, lut0, lut1, lut2, lut3, x_u32, M, k_u32_stride, m_base, g, t0, k_u32_base + 32);
          mma_k16_step_ldg_x<kMT>(acc, sm_hi.r2, sm_hi.r3, exp_w.r5, lut0, lut1, lut2, lut3, x_u32, M, k_u32_stride, m_base, g, t0, k_u32_base + 40);
          mma_k16_step_ldg_x<kMT>(acc, sm_hi.r4, sm_hi.r5, exp_w.r6, lut0, lut1, lut2, lut3, x_u32, M, k_u32_stride, m_base, g, t0, k_u32_base + 48);
          mma_k16_step_ldg_x<kMT>(acc, sm_hi.r6, sm_hi.r7, exp_w.r7, lut0, lut1, lut2, lut3, x_u32, M, k_u32_stride, m_base, g, t0, k_u32_base + 56);

          if (has_next) {
            exp_w = next_exp;
          }
        }
      } else if constexpr (BM < 64) {
        u32x8 sm_lo = load_w_v8<kStreamW>(cur_ptr + 0);

        for (int kc = k_warp_init; kc < num_k_chunks; kc += kKWarps) {
          const bool has_next = (kc + kKWarps) < num_k_chunks;
          const int k_u32_base = kc * 64;

          const u32x8 exp_w = load_w_v8<kStreamW>(cur_ptr + 2048);
          const u32x8 sm_hi = load_w_v8<kStreamW>(cur_ptr + 1024);

          mma_k16_step_ldg_x<kMT>(acc, sm_lo.r0, sm_lo.r1, exp_w.r0, lut0, lut1, lut2, lut3, x_u32, M, k_u32_stride, m_base, g, t0, k_u32_base + 0);
          mma_k16_step_ldg_x<kMT>(acc, sm_lo.r2, sm_lo.r3, exp_w.r1, lut0, lut1, lut2, lut3, x_u32, M, k_u32_stride, m_base, g, t0, k_u32_base + 8);
          mma_k16_step_ldg_x<kMT>(acc, sm_lo.r4, sm_lo.r5, exp_w.r2, lut0, lut1, lut2, lut3, x_u32, M, k_u32_stride, m_base, g, t0, k_u32_base + 16);
          mma_k16_step_ldg_x<kMT>(acc, sm_lo.r6, sm_lo.r7, exp_w.r3, lut0, lut1, lut2, lut3, x_u32, M, k_u32_stride, m_base, g, t0, k_u32_base + 24);

          if (has_next) {
            cur_ptr += kStepBytes;
            sm_lo = load_w_v8<kStreamW>(cur_ptr + 0);
          }

          mma_k16_step_ldg_x<kMT>(acc, sm_hi.r0, sm_hi.r1, exp_w.r4, lut0, lut1, lut2, lut3, x_u32, M, k_u32_stride, m_base, g, t0, k_u32_base + 32);
          mma_k16_step_ldg_x<kMT>(acc, sm_hi.r2, sm_hi.r3, exp_w.r5, lut0, lut1, lut2, lut3, x_u32, M, k_u32_stride, m_base, g, t0, k_u32_base + 40);
          mma_k16_step_ldg_x<kMT>(acc, sm_hi.r4, sm_hi.r5, exp_w.r6, lut0, lut1, lut2, lut3, x_u32, M, k_u32_stride, m_base, g, t0, k_u32_base + 48);
          mma_k16_step_ldg_x<kMT>(acc, sm_hi.r6, sm_hi.r7, exp_w.r7, lut0, lut1, lut2, lut3, x_u32, M, k_u32_stride, m_base, g, t0, k_u32_base + 56);
        }
      } else {
        for (int kc = k_warp_init; kc < num_k_chunks; kc += kKWarps) {
          const int k_u32_base = kc * 64;
          const u32x8 exp_w = load_w_v8<kStreamW, true>(cur_ptr + 2048);
          u32x8 sm_half = load_w_v8<kStreamW, true>(cur_ptr + 0);

          mma_k16_step_ldg_x<kMT>(acc, sm_half.r0, sm_half.r1, exp_w.r0, lut0, lut1, lut2, lut3, x_u32, M, k_u32_stride, m_base, g, t0, k_u32_base + 0);
          mma_k16_step_ldg_x<kMT>(acc, sm_half.r2, sm_half.r3, exp_w.r1, lut0, lut1, lut2, lut3, x_u32, M, k_u32_stride, m_base, g, t0, k_u32_base + 8);
          mma_k16_step_ldg_x<kMT>(acc, sm_half.r4, sm_half.r5, exp_w.r2, lut0, lut1, lut2, lut3, x_u32, M, k_u32_stride, m_base, g, t0, k_u32_base + 16);
          mma_k16_step_ldg_x<kMT>(acc, sm_half.r6, sm_half.r7, exp_w.r3, lut0, lut1, lut2, lut3, x_u32, M, k_u32_stride, m_base, g, t0, k_u32_base + 24);

          sm_half = load_w_v8<kStreamW, true>(cur_ptr + 1024);

          mma_k16_step_ldg_x<kMT>(acc, sm_half.r0, sm_half.r1, exp_w.r4, lut0, lut1, lut2, lut3, x_u32, M, k_u32_stride, m_base, g, t0, k_u32_base + 32);
          mma_k16_step_ldg_x<kMT>(acc, sm_half.r2, sm_half.r3, exp_w.r5, lut0, lut1, lut2, lut3, x_u32, M, k_u32_stride, m_base, g, t0, k_u32_base + 40);
          mma_k16_step_ldg_x<kMT>(acc, sm_half.r4, sm_half.r5, exp_w.r6, lut0, lut1, lut2, lut3, x_u32, M, k_u32_stride, m_base, g, t0, k_u32_base + 48);
          mma_k16_step_ldg_x<kMT>(acc, sm_half.r6, sm_half.r7, exp_w.r7, lut0, lut1, lut2, lut3, x_u32, M, k_u32_stride, m_base, g, t0, k_u32_base + 56);

          cur_ptr += kStepBytes;
        }
      }
    }
  } else {
    // ========================================================================
    // 2-stage cp.async.cg SMEM X path (kKWarps == 1) with SMEM-FUSED CSR!
    // Outliers read X directly from the current on-chip SMEM X stage (0 bytes
    // of L2 traffic for X, 0 extra barriers in epilogue!).
    // ========================================================================
    const int tid_x = static_cast<int>(threadIdx.x);
    issue_x_tile_cp_async<BM, kThreads, kSwzSmem>(
        raw_smem, x, M, K, m_base, 0, tid_x);

    // Preload CSR cursor & first col_val for this lane's two N-rows (gn0, gn1)
    int cur0 = 0, end0 = 0, cur1 = 0, end1 = 0;
    uint32_t cv0 = 0u, cv1 = 0u;
    if (nnz > 0) {
      const int gn0 = static_cast<int>(blockIdx.y) * BN + n_warp_init * 16 + g;
      cur0 = __ldg(csr_row_ptr + gn0);
      end0 = __ldg(csr_row_ptr + gn0 + 1);
      if (cur0 < end0) cv0 = __ldg(csr_col_val + cur0);
      cur1 = __ldg(csr_row_ptr + gn0 + 8);
      end1 = __ldg(csr_row_ptr + gn0 + 9);
      if (cur1 < end1) cv1 = __ldg(csr_col_val + cur1);
    }

    const uint8_t* cur_ptr = n_tile_base;
    u32x8 sm_lo = load_w_v8<kStreamW>(cur_ptr + 0);

    // At BM==64, BN==64 (3 CTAs/SM -> 168-reg budget), prefetch BOTH sm_lo and
    // exp_w 1 chunk ahead to eliminate top-of-chunk exp_w HBM stall (-12 us!).
    // At BM==32 (5 CTAs/SM -> 96-reg budget) and BM==64 BN==128 (128-reg cap),
    // keep 3 x u32x8 (no next_exp) to preserve max occupancy & 0/0/0 spills.
    constexpr bool kPrefetchExp = (BM == 64 && BN == 64) || (BM <= 16);
    u32x8 exp_w;
    if constexpr (kPrefetchExp) {
      exp_w = load_w_v8<kStreamW>(cur_ptr + 2048);
    }

    cp_async_wait_group<0>();
    __syncthreads();

    int cur_stage = 0;
    int pref_stage = 1;

    for (int kc = 0; kc < num_k_chunks; ++kc) {
      const bool has_next = (kc + 1) < num_k_chunks;
      if (has_next) {
        issue_x_tile_cp_async<BM, kThreads, kSwzSmem>(
            raw_smem + pref_stage * kStageU4,
            x, M, K, m_base, (kc + 1) * kBf12ChunkK, tid_x);
      }

      const uint32_t* stage_u32 =
          reinterpret_cast<const uint32_t*>(raw_smem + cur_stage * kStageU4);

      if constexpr (!kPrefetchExp) {
        exp_w = load_w_v8<kStreamW>(cur_ptr + 2048);
      }
      const u32x8 sm_hi = load_w_v8<kStreamW>(cur_ptr + 1024);

      if constexpr (kSwzSmem) {
        mma_k16_step_smem_x_swz<kMT, 0>(acc, sm_lo.r0, sm_lo.r1, exp_w.r0, lut0, lut1, lut2, lut3, stage_u32, g, t0);
        mma_k16_step_smem_x_swz<kMT, 1>(acc, sm_lo.r2, sm_lo.r3, exp_w.r1, lut0, lut1, lut2, lut3, stage_u32, g, t0);
        mma_k16_step_smem_x_swz<kMT, 2>(acc, sm_lo.r4, sm_lo.r5, exp_w.r2, lut0, lut1, lut2, lut3, stage_u32, g, t0);
        mma_k16_step_smem_x_swz<kMT, 3>(acc, sm_lo.r6, sm_lo.r7, exp_w.r3, lut0, lut1, lut2, lut3, stage_u32, g, t0);
      } else {
        mma_k16_step_smem_x_pad<kMT>(acc, sm_lo.r0, sm_lo.r1, exp_w.r0, lut0, lut1, lut2, lut3, stage_u32, g, t0, 0);
        mma_k16_step_smem_x_pad<kMT>(acc, sm_lo.r2, sm_lo.r3, exp_w.r1, lut0, lut1, lut2, lut3, stage_u32, g, t0, 8);
        mma_k16_step_smem_x_pad<kMT>(acc, sm_lo.r4, sm_lo.r5, exp_w.r2, lut0, lut1, lut2, lut3, stage_u32, g, t0, 16);
        mma_k16_step_smem_x_pad<kMT>(acc, sm_lo.r6, sm_lo.r7, exp_w.r3, lut0, lut1, lut2, lut3, stage_u32, g, t0, 24);
      }

      u32x8 next_exp;
      if (has_next) {
        cur_ptr += kBf12ChunkBytes;
        sm_lo = load_w_v8<kStreamW>(cur_ptr + 0);
        if constexpr (kPrefetchExp) {
          next_exp = load_w_v8<kStreamW>(cur_ptr + 2048);
        }
      }

      if constexpr (kSwzSmem) {
        mma_k16_step_smem_x_swz<kMT, 4>(acc, sm_hi.r0, sm_hi.r1, exp_w.r4, lut0, lut1, lut2, lut3, stage_u32, g, t0);
        mma_k16_step_smem_x_swz<kMT, 5>(acc, sm_hi.r2, sm_hi.r3, exp_w.r5, lut0, lut1, lut2, lut3, stage_u32, g, t0);
        mma_k16_step_smem_x_swz<kMT, 6>(acc, sm_hi.r4, sm_hi.r5, exp_w.r6, lut0, lut1, lut2, lut3, stage_u32, g, t0);
        mma_k16_step_smem_x_swz<kMT, 7>(acc, sm_hi.r6, sm_hi.r7, exp_w.r7, lut0, lut1, lut2, lut3, stage_u32, g, t0);
      } else {
        mma_k16_step_smem_x_pad<kMT>(acc, sm_hi.r0, sm_hi.r1, exp_w.r4, lut0, lut1, lut2, lut3, stage_u32, g, t0, 32);
        mma_k16_step_smem_x_pad<kMT>(acc, sm_hi.r2, sm_hi.r3, exp_w.r5, lut0, lut1, lut2, lut3, stage_u32, g, t0, 40);
        mma_k16_step_smem_x_pad<kMT>(acc, sm_hi.r4, sm_hi.r5, exp_w.r6, lut0, lut1, lut2, lut3, stage_u32, g, t0, 48);
        mma_k16_step_smem_x_pad<kMT>(acc, sm_hi.r6, sm_hi.r7, exp_w.r7, lut0, lut1, lut2, lut3, stage_u32, g, t0, 56);
      }

      // SMEM-fused CSR check for current chunk kc (overlapped with next sm_lo/exp_w & cp.async!)
      if (nnz > 0) {
        const uint32_t k_end = static_cast<uint32_t>((kc + 1) * kBf12ChunkK);
        const __nv_bfloat16* stage_bf16 =
            reinterpret_cast<const __nv_bfloat16*>(stage_u32);
        if (__any_sync(0xFFFFFFFFu, (cur0 < end0) && ((cv0 & 0xFFFFu) < k_end))) {
          while ((cur0 < end0) && ((cv0 & 0xFFFFu) < k_end)) {
            const int col_loc = static_cast<int>(cv0 & 0xFFFFu) - kc * kBf12ChunkK;
            const float wf = bf16_u16_to_f32(static_cast<uint16_t>(cv0 >> 16));
            add_csr_from_smem<kMT, kSwzSmem>(acc, 0, stage_bf16, wf, col_loc, t0);
            ++cur0;
            if (cur0 < end0) cv0 = __ldg(csr_col_val + cur0);
          }
        }
        if (__any_sync(0xFFFFFFFFu, (cur1 < end1) && ((cv1 & 0xFFFFu) < k_end))) {
          while ((cur1 < end1) && ((cv1 & 0xFFFFu) < k_end)) {
            const int col_loc = static_cast<int>(cv1 & 0xFFFFu) - kc * kBf12ChunkK;
            const float wf = bf16_u16_to_f32(static_cast<uint16_t>(cv1 >> 16));
            add_csr_from_smem<kMT, kSwzSmem>(acc, 2, stage_bf16, wf, col_loc, t0);
            ++cur1;
            if (cur1 < end1) cv1 = __ldg(csr_col_val + cur1);
          }
        }
      }

      if (has_next) {
        if constexpr (kPrefetchExp) {
          exp_w = next_exp;
        }
        cp_async_wait_group<0>();
        __syncthreads();
        cur_stage ^= 1;
        pref_stage ^= 1;
      }
    }
    // Ensure all warps finish reading SMEM X before repurposing raw_smem for epilogue
    __syncthreads();
  }

  // Recompute epilogue-only indices after K-loop to minimize K-loop register pressure
  const int tid = static_cast<int>(threadIdx.x);
  const int warp_id = tid >> 5;
  const int n_warp = warp_id >> kKShift;
  const int k_warp = warp_id & (kKWarps - 1);
  const int n_base = static_cast<int>(blockIdx.y) * BN;
  const int n_local_0 = n_warp * 16 + g;
  const int n_local_1 = n_local_0 + 8;

  // ==========================================================================
  // Unified Epilogue: SMEM FP32 stage + (epilogue CSR if !kUseSmemX) + STG.128
  // ==========================================================================
  store_epilogue_with_csr<BM, BN, kKWarps, kThreads, kMT, kOutFp32, !kUseSmemX>(
      raw_smem, acc, x, csr_row_ptr, csr_col_val, nnz, out_raw,
      M, N, K, m_base, n_base, n_local_0, n_local_1, k_warp, t0, tid);
}

// ============================================================================
// Host Packing / Unpacking / Dispatch
// ============================================================================

static inline std::array<uint32_t, 4> pack_lut_array_to_regs(
    const int32_t exp_lut[16]) {
  std::array<uint32_t, 4> regs = {0u, 0u, 0u, 0u};
  for (int i = 0; i < 4; ++i) {
    const uint32_t b0 = static_cast<uint32_t>(exp_lut[4 * i + 0]) & 0xFFu;
    const uint32_t b1 = static_cast<uint32_t>(exp_lut[4 * i + 1]) & 0xFFu;
    const uint32_t b2 = static_cast<uint32_t>(exp_lut[4 * i + 2]) & 0xFFu;
    const uint32_t b3 = static_cast<uint32_t>(exp_lut[4 * i + 3]) & 0xFFu;
    regs[i] = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
  }
  return regs;
}

static inline std::array<uint32_t, 4> extract_lut_regs_from_tensor(
    const torch::Tensor& exp_lut_i32) {
  TORCH_CHECK(exp_lut_i32.dim() == 1 && exp_lut_i32.is_contiguous(),
              "exp_lut_i32 must be a 1D contiguous tensor");
  TORCH_CHECK(exp_lut_i32.scalar_type() == torch::kInt32 ||
                  exp_lut_i32.scalar_type() == torch::kUInt32,
              "exp_lut_i32 must have dtype int32 or uint32");
  const torch::Tensor cpu_t = exp_lut_i32.cpu().contiguous();
  const int64_t len = cpu_t.numel();
  if (len == 16) {
    const int32_t* p = reinterpret_cast<const int32_t*>(cpu_t.data_ptr());
    TORCH_CHECK(p[15] == 0, "exp_lut_i32[15] must be 0, got ", p[15]);
    for (int i = 0; i < 16; ++i) {
      TORCH_CHECK(p[i] >= 0 && p[i] <= 255,
                  "exp_lut_i32[", i, "] out of [0,255]: ", p[i]);
    }
    return pack_lut_array_to_regs(p);
  } else if (len == 4) {
    const uint32_t* p = reinterpret_cast<const uint32_t*>(cpu_t.data_ptr());
    TORCH_CHECK(((p[3] >> 24) & 0xFFu) == 0u,
                "Packed lut3 high byte (exp_lut[15]) must be 0");
    return {p[0], p[1], p[2], p[3]};
  } else {
    TORCH_CHECK(false, "exp_lut_i32 must have 16 elements (exp_lut[0..15]) or 4 packed regs, got ", len);
  }
}

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor>
pack_bf12_csr(const torch::Tensor& weight_bf16) {
  TORCH_CHECK(weight_bf16.is_cuda(), "pack_bf12_csr: weight_bf16 must be a CUDA tensor");
  TORCH_CHECK(weight_bf16.dim() == 2, "pack_bf12_csr: weight_bf16 must be 2D [N, K]");
  TORCH_CHECK(weight_bf16.is_contiguous(), "pack_bf12_csr: weight_bf16 must be contiguous");
  TORCH_CHECK(weight_bf16.scalar_type() == torch::kBFloat16,
              "pack_bf12_csr: weight_bf16 must be bfloat16");

  const int64_t N64 = weight_bf16.size(0);
  const int64_t K64 = weight_bf16.size(1);
  TORCH_CHECK(N64 > 0 && (N64 % kBf12TileN == 0),
              "pack_bf12_csr: requires N > 0 and N % 16 == 0, got N=", N64);
  TORCH_CHECK(K64 > 0 && (K64 % kBf12ChunkK == 0) && K64 <= 65536,
              "pack_bf12_csr: requires 0 < K <= 65536 and K % 128 == 0, got K=", K64);
  TORCH_CHECK((reinterpret_cast<uintptr_t>(weight_bf16.data_ptr()) & 15u) == 0u,
              "pack_bf12_csr: weight_bf16 data_ptr must be 16-byte aligned");

  const int N = static_cast<int>(N64);
  const int K = static_cast<int>(K64);
  const int num_n_tiles = N / kBf12TileN;
  const int num_k_chunks = K / kBf12ChunkK;

  const int dev = weight_bf16.get_device();
  const c10::cuda::CUDAGuard device_guard(dev);
  const cudaStream_t stream = c10::cuda::getCurrentCUDAStream(dev).stream();

  // Step 1: Exponent histogram on GPU
  auto opts_i64 = torch::TensorOptions().dtype(torch::kInt64).device(weight_bf16.device());
  torch::Tensor g_hist = torch::zeros({256}, opts_i64);
  const int64_t total_u4 = (N64 * K64) >> 3;
  const int hist_blocks = static_cast<int>(std::min<int64_t>((total_u4 + 255) / 256, 2048));
  bf12_exp_hist_kernel<<<hist_blocks, 256, 0, stream>>>(
      reinterpret_cast<const uint4*>(weight_bf16.data_ptr()),
      total_u4,
      reinterpret_cast<unsigned long long*>(g_hist.data_ptr()));
  C10_CUDA_KERNEL_LAUNCH_CHECK();

  torch::Tensor h_hist = g_hist.cpu();
  const uint64_t* counts = reinterpret_cast<const uint64_t*>(h_hist.data_ptr());

  // Select top-15 normal exponents (1..254), deterministic tie-break by smaller exp
  std::vector<std::pair<uint64_t, int>> ranked;
  ranked.reserve(254);
  for (int e = 1; e <= 254; ++e) {
    if (counts[e] > 0) {
      ranked.emplace_back(counts[e], e);
    }
  }
  std::sort(ranked.begin(), ranked.end(),
            [](const std::pair<uint64_t, int>& a, const std::pair<uint64_t, int>& b) {
              if (a.first != b.first) return a.first > b.first;
              return a.second < b.second;
            });

  int32_t exp_lut_host[16] = {0};
  ExpCodeMap map;
  for (int i = 0; i < 256; ++i) map.code[i] = 15u;

  const int num_sel = static_cast<int>(std::min<size_t>(ranked.size(), 15));
  for (int i = 0; i < num_sel; ++i) {
    const int e = ranked[i].second;
    exp_lut_host[i] = e;
    map.code[e] = static_cast<uint8_t>(i);
  }
  exp_lut_host[15] = 0;

  auto opts_i32 = torch::TensorOptions().dtype(torch::kInt32).device(weight_bf16.device());
  auto opts_u8 = torch::TensorOptions().dtype(torch::kUInt8).device(weight_bf16.device());
  auto opts_u32 = torch::TensorOptions().dtype(torch::kUInt32).device(weight_bf16.device());

  torch::Tensor exp_lut_i32 = torch::from_blob(
      exp_lut_host, {16}, torch::TensorOptions().dtype(torch::kInt32))
      .to(weight_bf16.device(), /*non_blocking=*/false, /*copy=*/true);

  // Step 2: Count CSR outliers per row
  torch::Tensor row_counts = torch::empty({N}, opts_i32);
  const int row_blocks = (N + 7) / 8;
  bf12_csr_count_rows_kernel<<<row_blocks, 256, 0, stream>>>(
      reinterpret_cast<const uint16_t*>(weight_bf16.data_ptr()),
      N, K, map,
      reinterpret_cast<int32_t*>(row_counts.data_ptr()));
  C10_CUDA_KERNEL_LAUNCH_CHECK();

  // Step 3: Exclusive prefix sum -> csr_row_ptr[N + 1]
  torch::Tensor csr_row_ptr = torch::empty({N + 1}, opts_i32);
  csr_row_ptr.narrow(0, 0, 1).zero_();
  torch::Tensor row_ptr_tail = csr_row_ptr.narrow(0, 1, N);
  torch::cumsum_out(row_ptr_tail, row_counts, 0, torch::kInt32);

  const int64_t nnz = csr_row_ptr.narrow(0, N, 1).item<int64_t>();
  TORCH_CHECK(nnz >= 0 && nnz <= std::numeric_limits<int32_t>::max(),
              "pack_bf12_csr: invalid nnz=", nnz);

  torch::Tensor csr_col_val = torch::empty({nnz}, opts_u32);

  // Step 4A: Fill CSR col_val deterministically in ascending column order
  if (nnz > 0) {
    bf12_csr_fill_rows_kernel<<<row_blocks, 256, 0, stream>>>(
        reinterpret_cast<const uint16_t*>(weight_bf16.data_ptr()),
        N, K, map,
        reinterpret_cast<const int32_t*>(csr_row_ptr.data_ptr()),
        reinterpret_cast<uint32_t*>(csr_col_val.data_ptr()));
    C10_CUDA_KERNEL_LAUNCH_CHECK();
  }

  // Step 4B: Pack dense pre-swizzled BF12 chunks
  torch::Tensor packed_dense =
      torch::empty({num_n_tiles, num_k_chunks, kBf12ChunkBytes}, opts_u8);
  const int64_t total_chunks = static_cast<int64_t>(num_n_tiles) * num_k_chunks;
  const int pack_blocks = static_cast<int>((total_chunks + 3) / 4);
  bf12_pack_dense_kernel<<<pack_blocks, 128, 0, stream>>>(
      reinterpret_cast<const uint16_t*>(weight_bf16.data_ptr()),
      num_n_tiles, num_k_chunks, K, map,
      reinterpret_cast<uint8_t*>(packed_dense.data_ptr()));
  C10_CUDA_KERNEL_LAUNCH_CHECK();

  return std::make_tuple(packed_dense, csr_row_ptr, csr_col_val, exp_lut_i32);
}

torch::Tensor unpack_bf12_csr(
    const torch::Tensor& packed_dense,
    const torch::Tensor& csr_row_ptr,
    const torch::Tensor& csr_col_val,
    const torch::Tensor& exp_lut_i32,
    int64_t N64,
    int64_t K64) {
  TORCH_CHECK(packed_dense.is_cuda() && csr_row_ptr.is_cuda() && csr_col_val.is_cuda(),
              "unpack_bf12_csr: packed_dense, csr_row_ptr, csr_col_val must be CUDA tensors");
  const int dev = packed_dense.get_device();
  TORCH_CHECK(csr_row_ptr.get_device() == dev && csr_col_val.get_device() == dev,
              "unpack_bf12_csr: all CUDA tensors must be on the same device");
  TORCH_CHECK(N64 > 0 && (N64 % kBf12TileN == 0),
              "unpack_bf12_csr: N must be > 0 and multiple of 16, got ", N64);
  TORCH_CHECK(K64 > 0 && (K64 % kBf12ChunkK == 0) && K64 <= 65536,
              "unpack_bf12_csr: K must be in (0, 65536] and multiple of 128, got ", K64);
  TORCH_CHECK(packed_dense.is_contiguous() && packed_dense.scalar_type() == torch::kUInt8,
              "unpack_bf12_csr: packed_dense must be contiguous uint8");
  const int64_t expected_bytes = (N64 / kBf12TileN) * (K64 / kBf12ChunkK) * kBf12ChunkBytes;
  TORCH_CHECK(packed_dense.numel() == expected_bytes,
              "unpack_bf12_csr: packed_dense numel mismatch, expected ", expected_bytes,
              ", got ", packed_dense.numel());
  TORCH_CHECK((reinterpret_cast<uintptr_t>(packed_dense.data_ptr()) & 31u) == 0u,
              "unpack_bf12_csr: packed_dense must be 32-byte aligned");
  TORCH_CHECK(csr_row_ptr.dim() == 1 && csr_row_ptr.is_contiguous() &&
                  csr_row_ptr.scalar_type() == torch::kInt32 &&
                  csr_row_ptr.numel() == N64 + 1,
              "unpack_bf12_csr: csr_row_ptr must be contiguous int32[N+1]");
  TORCH_CHECK(csr_col_val.dim() == 1 && csr_col_val.is_contiguous() &&
                  (csr_col_val.scalar_type() == torch::kUInt32 ||
                   csr_col_val.scalar_type() == torch::kInt32),
              "unpack_bf12_csr: csr_col_val must be contiguous 1D uint32/int32");

  const auto regs = extract_lut_regs_from_tensor(exp_lut_i32);

  const int N = static_cast<int>(N64);
  const int K = static_cast<int>(K64);
  const int num_n_tiles = N / kBf12TileN;
  const int num_k_chunks = K / kBf12ChunkK;

  const c10::cuda::CUDAGuard device_guard(dev);
  const cudaStream_t stream = c10::cuda::getCurrentCUDAStream(dev).stream();

  auto opts_bf16 = torch::TensorOptions().dtype(torch::kBFloat16).device(packed_dense.device());
  torch::Tensor out_w = torch::empty({N64, K64}, opts_bf16);

  const int64_t total_chunks = static_cast<int64_t>(num_n_tiles) * num_k_chunks;
  const int unpack_blocks = static_cast<int>((total_chunks + 3) / 4);
  bf12_unpack_dense_kernel<<<unpack_blocks, 128, 0, stream>>>(
      reinterpret_cast<const uint8_t*>(packed_dense.data_ptr()),
      num_n_tiles, num_k_chunks, K,
      regs[0], regs[1], regs[2], regs[3],
      reinterpret_cast<uint16_t*>(out_w.data_ptr()));
  C10_CUDA_KERNEL_LAUNCH_CHECK();

  if (csr_col_val.numel() > 0) {
    const int overlay_blocks = (N + 255) / 256;
    bf12_unpack_csr_overlay_kernel<<<overlay_blocks, 256, 0, stream>>>(
        reinterpret_cast<const int32_t*>(csr_row_ptr.data_ptr()),
        reinterpret_cast<const uint32_t*>(csr_col_val.data_ptr()),
        N, K,
        reinterpret_cast<uint16_t*>(out_w.data_ptr()));
    C10_CUDA_KERNEL_LAUNCH_CHECK();
  }

  return out_w;
}

std::tuple<int64_t, int64_t, int64_t, int64_t> exp_lut_to_regs(
    const torch::Tensor& exp_lut_i32) {
  const auto regs = extract_lut_regs_from_tensor(exp_lut_i32);
  return std::make_tuple(
      static_cast<int64_t>(regs[0]),
      static_cast<int64_t>(regs[1]),
      static_cast<int64_t>(regs[2]),
      static_cast<int64_t>(regs[3]));
}

// ============================================================================
// Forward Validation & Dispatch (Zero allocations, zero host syncs, CUDA-graph
// capture & replay safe)
// ============================================================================
static inline void validate_forward_inputs(
    const char* name,
    const torch::Tensor& x_bf16,
    const torch::Tensor& packed_dense,
    const torch::Tensor& csr_row_ptr,
    const torch::Tensor& csr_col_val,
    uint32_t lut3,
    const torch::Tensor& out,
    torch::ScalarType expected_out_dtype) {
  TORCH_CHECK(x_bf16.is_cuda() && packed_dense.is_cuda() &&
                  csr_row_ptr.is_cuda() && csr_col_val.is_cuda() && out.is_cuda(),
              name, ": all tensors must be CUDA tensors");
  const int dev = x_bf16.get_device();
  TORCH_CHECK(packed_dense.get_device() == dev &&
                  csr_row_ptr.get_device() == dev &&
                  csr_col_val.get_device() == dev &&
                  out.get_device() == dev,
              name, ": all tensors must be on the same CUDA device");
  TORCH_CHECK(x_bf16.dim() == 2 && out.dim() == 2,
              name, ": expects 2D x_bf16[M,K] and out[M,N]");
  TORCH_CHECK(x_bf16.is_contiguous() && packed_dense.is_contiguous() &&
                  csr_row_ptr.is_contiguous() && csr_col_val.is_contiguous() &&
                  out.is_contiguous(),
              name, ": all tensors must be contiguous");
  TORCH_CHECK(x_bf16.scalar_type() == torch::kBFloat16,
              name, ": x_bf16 must be bfloat16");
  TORCH_CHECK(packed_dense.scalar_type() == torch::kUInt8,
              name, ": packed_dense must be uint8");
  TORCH_CHECK(csr_row_ptr.dim() == 1 && csr_row_ptr.scalar_type() == torch::kInt32,
              name, ": csr_row_ptr must be 1D int32");
  TORCH_CHECK(csr_col_val.dim() == 1 &&
                  (csr_col_val.scalar_type() == torch::kUInt32 ||
                   csr_col_val.scalar_type() == torch::kInt32),
              name, ": csr_col_val must be 1D uint32 or int32");
  TORCH_CHECK(out.scalar_type() == expected_out_dtype,
              name, ": out has unexpected scalar_type");

  const int64_t M = x_bf16.size(0);
  const int64_t K = x_bf16.size(1);
  const int64_t N = out.size(1);
  TORCH_CHECK(M >= 1, name, ": requires M >= 1, got ", M);
  TORCH_CHECK(out.size(0) == M, name, ": out M mismatch (", out.size(0), " vs ", M, ")");
  TORCH_CHECK(N > 0 && (N % kBf12TileN == 0),
              name, ": requires N > 0 and N % 16 == 0, got ", N);
  TORCH_CHECK(K > 0 && (K % kBf12ChunkK == 0) && K <= 65536,
              name, ": requires 0 < K <= 65536 and K % 128 == 0, got ", K);
  TORCH_CHECK(csr_row_ptr.numel() == N + 1,
              name, ": csr_row_ptr must have N+1=", N + 1, " elements, got ", csr_row_ptr.numel());
  const int64_t expected_bytes = (N / kBf12TileN) * (K / kBf12ChunkK) * kBf12ChunkBytes;
  TORCH_CHECK(packed_dense.numel() == expected_bytes,
              name, ": packed_dense size mismatch, expected ", expected_bytes,
              " bytes, got ", packed_dense.numel());
  TORCH_CHECK((reinterpret_cast<uintptr_t>(x_bf16.data_ptr()) & 15u) == 0u,
              name, ": x_bf16 must be 16-byte aligned");
  TORCH_CHECK((reinterpret_cast<uintptr_t>(packed_dense.data_ptr()) & 31u) == 0u,
              name, ": packed_dense must be 32-byte aligned");
  TORCH_CHECK(((lut3 >> 24) & 0xFFu) == 0u,
              name, ": lut3 high byte (exp_lut[15]) must be 0");
}

template <
    int BM,
    int BN,
    int kNWarps,
    int kKWarps,
    bool kUseSmemX,
    bool kStreamW,
    bool kOutFp32>
static inline void launch_bf12_cfg(
    const __nv_bfloat16* x_ptr,
    const uint8_t* packed_ptr,
    const int32_t* row_ptr,
    const uint32_t* col_val_ptr,
    int nnz,
    uint32_t lut0,
    uint32_t lut1,
    uint32_t lut2,
    uint32_t lut3,
    void* out_ptr,
    int M, int N, int K,
    cudaStream_t stream) {
  constexpr int kThreads = kNWarps * kKWarps * 32;
  const int m_tiles = (M + BM - 1) / BM;
  const int n_tiles = N / BN;
  TORCH_CHECK(n_tiles <= 65535, "bf12_csr_lm_head: n_tiles exceeds gridDim.y limit: ", n_tiles);
  const dim3 grid(m_tiles, n_tiles, 1);
  bf12_csr_lm_head_sm120_kernel<BM, BN, kNWarps, kKWarps, kUseSmemX, kStreamW, kOutFp32>
      <<<grid, kThreads, 0, stream>>>(
          x_ptr, packed_ptr, row_ptr, col_val_ptr, nnz,
          lut0, lut1, lut2, lut3, out_ptr, M, N, K);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

// Tile config IDs (0 = auto, 1..8 = explicit configs for silicon sweep):
//   1: BN=64,  4N x 1K, ldg-X (0 K-loop barriers, 0 K-reduce)
//   2: BN=32,  2N x 1K, ldg-X (0 K-loop barriers, 0 K-reduce)
//   3: BN=128, 8N x 1K, ldg-X (0 K-loop barriers, 0 K-reduce)
//   4: BN=64,  4N x 2K, ldg-X (0 K-loop barriers, 2-way K-reduce)
//   5: BN=32,  2N x 2K, ldg-X (0 K-loop barriers, 2-way K-reduce)
//   6: BN=64,  4N x 1K, smem-X (2-stage cp.async, 0 K-reduce)
//   7: BN=128, 8N x 1K, smem-X (2-stage cp.async, 0 K-reduce)
//   8: BN=16,  1N x 2K, ldg-X (fallback for N % 32 != 0)
template <int BM, bool kOutFp32>
static inline void dispatch_for_bm(
    const __nv_bfloat16* x_ptr,
    const uint8_t* packed_ptr,
    const int32_t* row_ptr,
    const uint32_t* col_val_ptr,
    int nnz,
    uint32_t lut0,
    uint32_t lut1,
    uint32_t lut2,
    uint32_t lut3,
    void* out_ptr,
    int M, int N, int K,
    int tile_cfg,
    cudaStream_t stream) {
  const int m_tiles = (M + BM - 1) / BM;
  const bool stream_w = (m_tiles == 1);

  int cfg = tile_cfg;
  if (cfg == 0) {
    // Silicon-tuned SM120 auto dispatch:
    //   - BM == 8  (M <= 8):  BN=32, 2N x 4K ldg-X (0 K-loop barriers, 16 warps/SM, 1,589 GB/s)
    //   - BM == 16 (M <= 16): BN=32, 2N x 4K ldg-X (0 K-loop barriers, 16 warps/SM, 1,585 GB/s)
    //   - BM == 32 (M <= 32): BN=64, 4N x 1K XOR-swizzled smem-X (16 KiB SMEM, 5 CTAs/SM)
    //   - BM == 64 (M >  32): BN=64, 4N x 1K XOR-swizzled smem-X (32 KiB SMEM, 3 CTAs/SM)
    if constexpr (BM <= 16) {
      if (N % 32 == 0 && K >= 512) {
        cfg = 9;
      } else if (N % 32 == 0) {
        cfg = 5;
      } else {
        cfg = 8;
      }
    } else if constexpr (BM == 32) {
      if (N % 64 == 0) {
        cfg = 6;
      } else if (N % 32 == 0) {
        cfg = 2;
      } else {
        cfg = 8;
      }
    } else {
      if (N % 64 == 0) {
        cfg = 6;
      } else if (N % 32 == 0) {
        cfg = 2;
      } else {
        cfg = 8;
      }
    }
  }

  auto req_div = [&](int bn) {
    TORCH_CHECK((N % bn) == 0,
                "bf12_csr_lm_head: N=", N, " must be divisible by BN=", bn,
                " for tile_cfg=", cfg);
  };

  switch (cfg) {
    case 1:
      req_div(64);
      if (stream_w) {
        launch_bf12_cfg<BM, 64, 4, 1, false, true, kOutFp32>(
            x_ptr, packed_ptr, row_ptr, col_val_ptr, nnz, lut0, lut1, lut2, lut3, out_ptr, M, N, K, stream);
      } else {
        launch_bf12_cfg<BM, 64, 4, 1, false, false, kOutFp32>(
            x_ptr, packed_ptr, row_ptr, col_val_ptr, nnz, lut0, lut1, lut2, lut3, out_ptr, M, N, K, stream);
      }
      break;
    case 2:
      req_div(32);
      if (stream_w) {
        launch_bf12_cfg<BM, 32, 2, 1, false, true, kOutFp32>(
            x_ptr, packed_ptr, row_ptr, col_val_ptr, nnz, lut0, lut1, lut2, lut3, out_ptr, M, N, K, stream);
      } else {
        launch_bf12_cfg<BM, 32, 2, 1, false, false, kOutFp32>(
            x_ptr, packed_ptr, row_ptr, col_val_ptr, nnz, lut0, lut1, lut2, lut3, out_ptr, M, N, K, stream);
      }
      break;
    case 3:
      req_div(128);
      if (stream_w) {
        launch_bf12_cfg<BM, 128, 8, 1, false, true, kOutFp32>(
            x_ptr, packed_ptr, row_ptr, col_val_ptr, nnz, lut0, lut1, lut2, lut3, out_ptr, M, N, K, stream);
      } else {
        launch_bf12_cfg<BM, 128, 8, 1, false, false, kOutFp32>(
            x_ptr, packed_ptr, row_ptr, col_val_ptr, nnz, lut0, lut1, lut2, lut3, out_ptr, M, N, K, stream);
      }
      break;
    case 4:
      req_div(64);
      launch_bf12_cfg<BM, 64, 4, 2, false, true, kOutFp32>(
          x_ptr, packed_ptr, row_ptr, col_val_ptr, nnz, lut0, lut1, lut2, lut3, out_ptr, M, N, K, stream);
      break;
    case 5:
      req_div(32);
      launch_bf12_cfg<BM, 32, 2, 2, false, true, kOutFp32>(
          x_ptr, packed_ptr, row_ptr, col_val_ptr, nnz, lut0, lut1, lut2, lut3, out_ptr, M, N, K, stream);
      break;
    case 6:
      req_div(64);
      if (stream_w) {
        launch_bf12_cfg<BM, 64, 4, 1, true, true, kOutFp32>(
            x_ptr, packed_ptr, row_ptr, col_val_ptr, nnz, lut0, lut1, lut2, lut3, out_ptr, M, N, K, stream);
      } else {
        launch_bf12_cfg<BM, 64, 4, 1, true, false, kOutFp32>(
            x_ptr, packed_ptr, row_ptr, col_val_ptr, nnz, lut0, lut1, lut2, lut3, out_ptr, M, N, K, stream);
      }
      break;
    case 7:
      req_div(128);
      if (stream_w) {
        launch_bf12_cfg<BM, 128, 8, 1, true, true, kOutFp32>(
            x_ptr, packed_ptr, row_ptr, col_val_ptr, nnz, lut0, lut1, lut2, lut3, out_ptr, M, N, K, stream);
      } else {
        launch_bf12_cfg<BM, 128, 8, 1, true, false, kOutFp32>(
            x_ptr, packed_ptr, row_ptr, col_val_ptr, nnz, lut0, lut1, lut2, lut3, out_ptr, M, N, K, stream);
      }
      break;
    case 8:
      req_div(16);
      launch_bf12_cfg<BM, 16, 1, 2, false, true, kOutFp32>(
          x_ptr, packed_ptr, row_ptr, col_val_ptr, nnz, lut0, lut1, lut2, lut3, out_ptr, M, N, K, stream);
      break;
    case 9:
      req_div(32);
      if constexpr (BM <= 16) {
        launch_bf12_cfg<BM, 32, 2, 4, false, true, kOutFp32>(
            x_ptr, packed_ptr, row_ptr, col_val_ptr, nnz, lut0, lut1, lut2, lut3, out_ptr, M, N, K, stream);
      } else {
        launch_bf12_cfg<BM, 32, 2, 2, false, true, kOutFp32>(
            x_ptr, packed_ptr, row_ptr, col_val_ptr, nnz, lut0, lut1, lut2, lut3, out_ptr, M, N, K, stream);
      }
      break;
    default:
      TORCH_CHECK(false, "bf12_csr_lm_head: unsupported tile_cfg=", cfg, " (valid: 0..9)");
  }
}

// Configure SM120 100 KiB shared memory carveout once at module init (never inside CUDA graphs!)
// so BM=64 BN=64 XOR-swizzled 32 KiB SMEM hits 3 CTAs/SM = 12 warps/SM (96 KiB <= 100 KiB).
static void configure_smem_carveout_once() {
  auto set_max_smem = [](const void* fn) {
    (void)cudaFuncSetAttribute(
        fn, cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);
    (void)cudaGetLastError();
  };
  set_max_smem(reinterpret_cast<const void*>(
      bf12_csr_lm_head_sm120_kernel<64, 64, 4, 1, true, true, true>));
  set_max_smem(reinterpret_cast<const void*>(
      bf12_csr_lm_head_sm120_kernel<64, 64, 4, 1, true, false, true>));
  set_max_smem(reinterpret_cast<const void*>(
      bf12_csr_lm_head_sm120_kernel<64, 64, 4, 1, true, true, false>));
  set_max_smem(reinterpret_cast<const void*>(
      bf12_csr_lm_head_sm120_kernel<64, 64, 4, 1, true, false, false>));
  set_max_smem(reinterpret_cast<const void*>(
      bf12_csr_lm_head_sm120_kernel<32, 64, 4, 1, true, true, true>));
  set_max_smem(reinterpret_cast<const void*>(
      bf12_csr_lm_head_sm120_kernel<32, 64, 4, 1, true, true, false>));
}

template <bool kOutFp32>
static inline torch::Tensor lm_head_impl(
    const char* name,
    const torch::Tensor& x_bf16,
    const torch::Tensor& packed_dense,
    const torch::Tensor& csr_row_ptr,
    const torch::Tensor& csr_col_val,
    int64_t lut0_i64,
    int64_t lut1_i64,
    int64_t lut2_i64,
    int64_t lut3_i64,
    torch::Tensor& out,
    int64_t tile_cfg) {
  const uint32_t lut0 = static_cast<uint32_t>(lut0_i64);
  const uint32_t lut1 = static_cast<uint32_t>(lut1_i64);
  const uint32_t lut2 = static_cast<uint32_t>(lut2_i64);
  const uint32_t lut3 = static_cast<uint32_t>(lut3_i64);

  validate_forward_inputs(
      name, x_bf16, packed_dense, csr_row_ptr, csr_col_val, lut3, out,
      kOutFp32 ? torch::kFloat32 : torch::kBFloat16);

  const int M = static_cast<int>(x_bf16.size(0));
  const int K = static_cast<int>(x_bf16.size(1));
  const int N = static_cast<int>(out.size(1));
  const int nnz = static_cast<int>(csr_col_val.numel());

  const int dev = x_bf16.get_device();
  const c10::cuda::CUDAGuard device_guard(dev);
  const cudaStream_t stream = c10::cuda::getCurrentCUDAStream(dev).stream();

  const __nv_bfloat16* x_ptr = reinterpret_cast<const __nv_bfloat16*>(x_bf16.data_ptr());
  const uint8_t* packed_ptr = reinterpret_cast<const uint8_t*>(packed_dense.data_ptr());
  const int32_t* row_ptr = reinterpret_cast<const int32_t*>(csr_row_ptr.data_ptr());
  const uint32_t* col_val_ptr = (nnz > 0)
      ? reinterpret_cast<const uint32_t*>(csr_col_val.data_ptr())
      : nullptr;
  void* out_ptr = out.data_ptr();
  const int cfg = static_cast<int>(tile_cfg);

  if (M <= 8) {
    dispatch_for_bm<8, kOutFp32>(
        x_ptr, packed_ptr, row_ptr, col_val_ptr, nnz,
        lut0, lut1, lut2, lut3, out_ptr, M, N, K, cfg, stream);
  } else if (M <= 16) {
    dispatch_for_bm<16, kOutFp32>(
        x_ptr, packed_ptr, row_ptr, col_val_ptr, nnz,
        lut0, lut1, lut2, lut3, out_ptr, M, N, K, cfg, stream);
  } else if (M <= 32) {
    dispatch_for_bm<32, kOutFp32>(
        x_ptr, packed_ptr, row_ptr, col_val_ptr, nnz,
        lut0, lut1, lut2, lut3, out_ptr, M, N, K, cfg, stream);
  } else {
    dispatch_for_bm<64, kOutFp32>(
        x_ptr, packed_ptr, row_ptr, col_val_ptr, nnz,
        lut0, lut1, lut2, lut3, out_ptr, M, N, K, cfg, stream);
  }
  return out;
}

torch::Tensor lm_head_fp32(
    const torch::Tensor& x_bf16,
    const torch::Tensor& packed_dense,
    const torch::Tensor& csr_row_ptr,
    const torch::Tensor& csr_col_val,
    int64_t lut0,
    int64_t lut1,
    int64_t lut2,
    int64_t lut3,
    torch::Tensor& out_fp32,
    int64_t tile_cfg) {
  return lm_head_impl<true>(
      "lm_head_fp32", x_bf16, packed_dense, csr_row_ptr, csr_col_val,
      lut0, lut1, lut2, lut3, out_fp32, tile_cfg);
}

torch::Tensor lm_head_bf16(
    const torch::Tensor& x_bf16,
    const torch::Tensor& packed_dense,
    const torch::Tensor& csr_row_ptr,
    const torch::Tensor& csr_col_val,
    int64_t lut0,
    int64_t lut1,
    int64_t lut2,
    int64_t lut3,
    torch::Tensor& out_bf16,
    int64_t tile_cfg) {
  return lm_head_impl<false>(
      "lm_head_bf16", x_bf16, packed_dense, csr_row_ptr, csr_col_val,
      lut0, lut1, lut2, lut3, out_bf16, tile_cfg);
}

}  // namespace flan_bf12_csr_lm_head

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  flan_bf12_csr_lm_head::configure_smem_carveout_once();
  m.def(
      "pack_bf12_csr",
      &flan_bf12_csr_lm_head::pack_bf12_csr,
      "Pack contiguous BF16 [N, K] weight into 100% bit-exact lossless SM120 BF12+CSR format",
      py::arg("weight_bf16"));
  m.def(
      "unpack_bf12_csr",
      &flan_bf12_csr_lm_head::unpack_bf12_csr,
      "Unpack BF12+CSR representation back to exact BF16 [N, K]",
      py::arg("packed_dense"),
      py::arg("csr_row_ptr"),
      py::arg("csr_col_val"),
      py::arg("exp_lut_i32"),
      py::arg("N"),
      py::arg("K"));
  m.def(
      "exp_lut_to_regs",
      &flan_bf12_csr_lm_head::exp_lut_to_regs,
      "Pack exp_lut_i32[16] into 4 uint32_t register immediates (lut0, lut1, lut2, lut3)",
      py::arg("exp_lut_i32"));
  m.def(
      "lm_head_fp32",
      &flan_bf12_csr_lm_head::lm_head_fp32,
      "SM120 100% bit-exact lossless BF12+CSR lm_head GEMM -> FP32 [M, N]",
      py::arg("x_bf16"),
      py::arg("packed_dense"),
      py::arg("csr_row_ptr"),
      py::arg("csr_col_val"),
      py::arg("lut0"),
      py::arg("lut1"),
      py::arg("lut2"),
      py::arg("lut3"),
      py::arg("out_fp32"),
      py::arg("tile_cfg") = 0);
  m.def(
      "lm_head_bf16",
      &flan_bf12_csr_lm_head::lm_head_bf16,
      "SM120 100% bit-exact lossless BF12+CSR lm_head GEMM -> BF16 [M, N]",
      py::arg("x_bf16"),
      py::arg("packed_dense"),
      py::arg("csr_row_ptr"),
      py::arg("csr_col_val"),
      py::arg("lut0"),
      py::arg("lut1"),
      py::arg("lut2"),
      py::arg("lut3"),
      py::arg("out_bf16"),
      py::arg("tile_cfg") = 0);
}
