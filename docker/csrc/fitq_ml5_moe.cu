// SPDX-License-Identifier: Apache-2.0
// SM120 (RTX 5090) FITQ 1.0 SyAv (t2/t2p5/t3) fused non-gated MoE kernels for Mistral 5 NemoChonk.
// Exact FORMAT.md §6.2 & §7.2 math with FP32 activations (A16/FP32, zero activation quant error).
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <c10/cuda/CUDAStream.h>
#include <torch/extension.h>
#include <cstdint>
#include <cmath>

namespace flan_fitq {

template <int kS>
__device__ __forceinline__ constexpr float fitq_centre() {
  if constexpr (kS == 14) return 21.0f;
  else if constexpr (kS == 16) return 28.5f;
  else return 32347.0f / 256.0f;  // 126.35546875f exact (t2/t2p5/t3 SyAv)
}

__device__ __forceinline__ uint32_t syav_k(int phase) {
  return phase == 0 ? 0x229C08B7u
       : phase == 1 ? 0x1721C301u
       : phase == 2 ? 0x1CBE79B1u
                    : 0xEF93FDEDu;
}

__device__ __forceinline__ uint32_t fitq_k0(int phase) {
  return phase == 0 ? 0xA4B0A0D3u
       : phase == 1 ? 0x56A38BFBu
       : phase == 2 ? 0x67BC822Du
                    : 0xED744423u;
}

__device__ __forceinline__ uint32_t fitq_k1(int phase) {
  return phase == 0 ? 0xCA260199u
       : phase == 1 ? 0xE0A3BAE7u
       : phase == 2 ? 0x30541CA5u
                    : 0x6764AA37u;
}

__device__ __forceinline__ uint32_t syav_word(uint32_t state, uint32_t K) {
  const uint32_t r1 = state * K;
  return (r1 & 0x87878787u) * 0x11u + r1;
}

// In-place Sylvester Hadamard transform of length B (power of two) on blocks covering [0..len).
// All 256 threads in the CTA cooperate; requires len <= 4096 and B <= len.
// Uses warp-shuffle H_32 for strides 1..16 (eliminating 5 __syncthreads() per call).
__device__ __forceinline__ void hadamard_smem_inplace(float* smem, int len, int B) {
  const int tid = threadIdx.x;
  const int half_len = len >> 1;
  if (B >= 32 && (len & 31) == 0) {
    __syncthreads();
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int num_warps = blockDim.x >> 5;
    const int num_blocks32 = len >> 5;
    for (int b = warp; b < num_blocks32; b += num_warps) {
      float v = smem[(b << 5) + lane];
      #pragma unroll
      for (int off = 1; off < 32; off <<= 1) {
        const float sign = (lane & off) ? -1.0f : 1.0f;
        v = sign * v + __shfl_xor_sync(0xFFFFFFFFu, v, off);
      }
      smem[(b << 5) + lane] = v;
    }
    for (int stride = 32; stride < B; stride <<= 1) {
      __syncthreads();
      for (int p = tid; p < half_len; p += blockDim.x) {
        const int blk = p / stride;
        const int off = p - blk * stride;
        const int i = (blk * 2) * stride + off;
        const int j = i + stride;
        const float a = smem[i];
        const float b = smem[j];
        smem[i] = a + b;
        smem[j] = a - b;
      }
    }
  } else {
    for (int stride = 1; stride < B; stride <<= 1) {
      __syncthreads();
      for (int p = tid; p < half_len; p += blockDim.x) {
        const int blk = p / stride;
        const int off = p - blk * stride;
        const int i = (blk * 2) * stride + off;
        const int j = i + stride;
        const float a = smem[i];
        const float b = smem[j];
        smem[i] = a + b;
        smem[j] = a - b;
      }
    }
  }
  __syncthreads();
  const float inv_sqrt_b = rsqrtf(static_cast<float>(B));
  for (int i = tid; i < len; i += blockDim.x) {
    smem[i] *= inv_sqrt_b;
  }
  __syncthreads();
}

// Extract 4 decoded uint8 weights for step t in [0..63] from a kW-word FITQ 1.0 tile in smem.
// Supports both §6.2 SyAv (kS=8,10,12 -> t2/t2p5/t3) and §6.3 split-trellis (kS=14,16 -> t3p5/t4).
template <int kS>
__device__ __forceinline__ uint32_t decode_step(const uint32_t* tile, int t) {
  if constexpr (kS == 14) {
    // t3p5: coarse W_c=12 (B_c=384, L=24, kS_c=6), fine wf = tile + 12 (f=2, sc=1, delta=4)
    int b0 = (t + 1) * 6 - 24;
    if (b0 < 0) b0 += 384;
    const int w0 = b0 >> 5;
    const int w1 = (w0 + 1 < 12) ? (w0 + 1) : 0;
    const int sh = b0 & 31;
    const uint32_t x = __funnelshift_l(tile[w1], tile[w0], sh) >> 8;
    const uint32_t A = x * fitq_k0(t & 3);
    const uint32_t c = (A & 0x0F0F0F0Fu) + ((A >> 4) & 0x0F0F0F0Fu);
    const uint32_t f_t = (tile[12 + (t >> 2)] >> (2 * (t & 3))) & 0x03030303u;
    return c + (f_t << 2);
  } else if constexpr (kS == 16) {
    // t4: coarse W_c=16 (B_c=512, L=32, kS_c=8), fine wf = tile + 16 (f=2, sc=1, delta=4)
    int b0 = (t + 1) * 8 - 32;
    if (b0 < 0) b0 += 512;
    const int w0 = b0 >> 5;
    const int w1 = (w0 + 1 < 16) ? (w0 + 1) : 0;
    const int sh = b0 & 31;
    const uint32_t x = __funnelshift_l(tile[w1], tile[w0], sh);
    const uint32_t A = x * fitq_k0(t & 3);
    const uint32_t B = x * fitq_k1(t & 3);
    const uint32_t c = (A & 0x0F0F0F0Fu) + ((A >> 4) & 0x0F0F0F0Fu) + (B & 0x0F0F0F0Fu);
    const uint32_t f_t = (tile[16 + (t >> 2)] >> (2 * (t & 3))) & 0x03030303u;
    return c + (f_t << 2);
  } else {
    constexpr int kW = 2 * kS;
    constexpr int kB = 64 * kS;
    int b0 = (t + 1) * kS - 32;
    if (b0 < 0) b0 += kB;
    const int w0 = b0 >> 5;
    const int w1 = (w0 + 1 < kW) ? (w0 + 1) : 0;
    const int sh = b0 & 31;
    const uint32_t state = __funnelshift_l(tile[w1], tile[w0], sh);
    return syav_word(state, syav_k(t & 3));
  }
}

// Fused W1 kernel:
//   x_rot = had_{rot_in}(suh * x[m])
//   y_rot = W1_tilde[e] @ x_rot
//   y     = out_signs * had_128(y_rot)
//   mid   = clamped_relu2(y, clamp_scale)
// Grid: (N / 128, M * topk), Block: 256 (8 warps, 16 output rows per warp)
template <int kS>
__global__ void fitq_ml5_w1_kernel(
    const __nv_bfloat16* __restrict__ x,          // [M, K]
    const int32_t* __restrict__ topk_ids,         // [M, topk]
    const uint32_t* __restrict__ trellis,         // [E, N/16, K/16, kW]
    const __half* __restrict__ srow,              // [E, N]
    const __half* __restrict__ suh,               // [K] (shared) or [E, K]
    const __half* __restrict__ svh,               // [E, N] (+/-1.0)
    __nv_bfloat16* __restrict__ mid,              // [M, topk, N]
    int M, int topk, int K, int N,
    int rot_in, int suh_per_expert,
    float unit, float clamp_scale, float inv_clamp_scale) {
  constexpr int kW = 2 * kS;
  const int assign = blockIdx.y;
  const int m = assign / topk;
  const int slot = assign - m * topk;
  const int e = topk_ids[assign];
  if (e < 0) {
    // Padding slot: write zeros
    const int n_base = blockIdx.x * 128;
    __nv_bfloat16* dst = mid + (static_cast<int64_t>(assign) * N) + n_base;
    for (int i = threadIdx.x; i < 128; i += blockDim.x) {
      dst[i] = __float2bfloat16(0.0f);
    }
    return;
  }

  extern __shared__ float smem[];
  float* sx = smem;                               // [K]
  float* sy = sx + K;                             // [128]
  uint32_t* stiles = reinterpret_cast<uint32_t*>(sy + 128);  // [8 * kW]

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;

  // 1. Load x[m] * suh into smem and apply had_{rot_in}
  const __nv_bfloat16* x_row = x + static_cast<int64_t>(m) * K;
  const __half* suh_row = suh_per_expert ? (suh + static_cast<int64_t>(e) * K) : suh;
  for (int i = tid; i < K; i += blockDim.x) {
    sx[i] = __bfloat162float(x_row[i]) * __half2float(suh_row[i]);
  }
  hadamard_smem_inplace(sx, K, rot_in);

  // 2. Each warp owns 16 output rows (1 tile in N): n_tile = blockIdx.x * 8 + warp
  const int n_tile = blockIdx.x * 8 + warp;
  const int k_tiles = K >> 4;
  const int n_tiles = N >> 4;
  const uint32_t* exp_tiles = trellis + (static_cast<int64_t>(e) * n_tiles + n_tile) * k_tiles * kW;
  uint32_t* my_tile = stiles + warp * kW;

  const int r_lo = lane >> 2;          // 0..7
  const int r_hi = r_lo + 8;           // 8..15
  const int k_sub = (lane & 3) * 4;    // 0, 4, 8, 12
  const int t_lo = lane;               // step 0..31 -> rows 0..7
  const int t_hi = lane + 32;          // step 32..63 -> rows 8..15

  float acc_lo = 0.0f;
  float acc_hi = 0.0f;

  for (int kt = 0; kt < k_tiles; ++kt) {
    const uint32_t* gtile = exp_tiles + kt * kW;
    if (lane < kW) {
      my_tile[lane] = gtile[lane];
    }
    __syncwarp();

    const uint32_t w_lo = decode_step<kS>(my_tile, t_lo);
    const uint32_t w_hi = decode_step<kS>(my_tile, t_hi);

    const float4 xv = *reinterpret_cast<const float4*>(sx + (kt << 4) + k_sub);

    acc_lo += (static_cast<float>(w_lo & 0xFFu) - fitq_centre<kS>()) * xv.x;
    acc_lo += (static_cast<float>((w_lo >> 8) & 0xFFu) - fitq_centre<kS>()) * xv.y;
    acc_lo += (static_cast<float>((w_lo >> 16) & 0xFFu) - fitq_centre<kS>()) * xv.z;
    acc_lo += (static_cast<float>((w_lo >> 24) & 0xFFu) - fitq_centre<kS>()) * xv.w;

    acc_hi += (static_cast<float>(w_hi & 0xFFu) - fitq_centre<kS>()) * xv.x;
    acc_hi += (static_cast<float>((w_hi >> 8) & 0xFFu) - fitq_centre<kS>()) * xv.y;
    acc_hi += (static_cast<float>((w_hi >> 16) & 0xFFu) - fitq_centre<kS>()) * xv.z;
    acc_hi += (static_cast<float>((w_hi >> 24) & 0xFFu) - fitq_centre<kS>()) * xv.w;
    __syncwarp();
  }

  // Reduce across the 4 lanes sharing each output row
  acc_lo += __shfl_xor_sync(0xFFFFFFFFu, acc_lo, 1);
  acc_lo += __shfl_xor_sync(0xFFFFFFFFu, acc_lo, 2);
  acc_hi += __shfl_xor_sync(0xFFFFFFFFu, acc_hi, 1);
  acc_hi += __shfl_xor_sync(0xFFFFFFFFu, acc_hi, 2);

  if ((lane & 3) == 0) {
    const int n_base = n_tile * 16;
    const __half* sr = srow + static_cast<int64_t>(e) * N + n_base;
    sy[warp * 16 + r_lo] = acc_lo * unit * __half2float(sr[r_lo]);
    sy[warp * 16 + r_hi] = acc_hi * unit * __half2float(sr[r_hi]);
  }
  __syncthreads();

  // 3. Output H128 + out_signs + clamped_relu2
  hadamard_smem_inplace(sy, 128, 128);

  const int n_block = blockIdx.x * 128;
  const __half* svh_row = svh + static_cast<int64_t>(e) * N + n_block;
  __nv_bfloat16* dst = mid + static_cast<int64_t>(assign) * N + n_block;
  if (tid < 128) {
    const float y = sy[tid] * __half2float(svh_row[tid]);
    const float c = clamp_scale * tanhf(y * inv_clamp_scale);
    const float r = fmaxf(0.0f, c);
    dst[tid] = __float2bfloat16(r * r);
  }
}

// Fused W2 kernel:
//   mid_rot = had_{rot_in}(suh[e] * mid[m, slot])
//   y_rot   = W2_tilde[e] @ mid_rot
//   y       = topk_weight[m, slot] * out_signs[e] * had_128(y_rot)
//   out_f32[m, n] += y  (atomicAdd)
// Grid: (N / 128, M * topk, k_splits), Block: 256
template <int kS>
__global__ void fitq_ml5_w2_kernel(
    const __nv_bfloat16* __restrict__ mid,        // [M, topk, K]
    const int32_t* __restrict__ topk_ids,         // [M, topk]
    const float* __restrict__ topk_weights,       // [M, topk]
    const uint32_t* __restrict__ trellis,         // [E, N/16, K/16, kW]
    const __half* __restrict__ srow,              // [E, N]
    const __half* __restrict__ suh,               // [E, K]
    const __half* __restrict__ svh,               // [E, N] (+/-1.0)
    float* __restrict__ out_f32,                  // [M, N] (zero-initialized)
    int M, int topk, int K, int N,
    int rot_in, int k_splits, float unit) {
  constexpr int kW = 2 * kS;
  const int assign = blockIdx.y;
  const int m = assign / topk;
  const int e = topk_ids[assign];
  if (e < 0) return;

  const int k_part = K / k_splits;
  const int k_off = blockIdx.z * k_part;

  extern __shared__ float smem[];
  float* sx = smem;                               // [k_part]
  float* sy = sx + k_part;                        // [128]
  uint32_t* stiles = reinterpret_cast<uint32_t*>(sy + 128);  // [8 * kW]

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;

  // 1. Load mid[assign, k_off..k_off+k_part) * suh[e, k_off..] into smem and apply had_{rot_in}
  const __nv_bfloat16* mid_row = mid + static_cast<int64_t>(assign) * K + k_off;
  const __half* suh_row = suh + static_cast<int64_t>(e) * K + k_off;
  for (int i = tid; i < k_part; i += blockDim.x) {
    sx[i] = __bfloat162float(mid_row[i]) * __half2float(suh_row[i]);
  }
  hadamard_smem_inplace(sx, k_part, rot_in);

  // 2. Tiled FITQ GEMM over k_part
  const int n_tile = blockIdx.x * 8 + warp;
  const int k_tiles = K >> 4;
  const int kt_start = k_off >> 4;
  const int kt_part = k_part >> 4;
  const int n_tiles = N >> 4;
  const uint32_t* exp_tiles = trellis + (static_cast<int64_t>(e) * n_tiles + n_tile) * k_tiles * kW;
  uint32_t* my_tile = stiles + warp * kW;

  const int r_lo = lane >> 2;
  const int r_hi = r_lo + 8;
  const int k_sub = (lane & 3) * 4;
  const int t_lo = lane;
  const int t_hi = lane + 32;

  float acc_lo = 0.0f;
  float acc_hi = 0.0f;

  for (int lkt = 0; lkt < kt_part; ++lkt) {
    const uint32_t* gtile = exp_tiles + (kt_start + lkt) * kW;
    if (lane < kW) {
      my_tile[lane] = gtile[lane];
    }
    __syncwarp();

    const uint32_t w_lo = decode_step<kS>(my_tile, t_lo);
    const uint32_t w_hi = decode_step<kS>(my_tile, t_hi);

    const float4 xv = *reinterpret_cast<const float4*>(sx + (lkt << 4) + k_sub);

    acc_lo += (static_cast<float>(w_lo & 0xFFu) - fitq_centre<kS>()) * xv.x;
    acc_lo += (static_cast<float>((w_lo >> 8) & 0xFFu) - fitq_centre<kS>()) * xv.y;
    acc_lo += (static_cast<float>((w_lo >> 16) & 0xFFu) - fitq_centre<kS>()) * xv.z;
    acc_lo += (static_cast<float>((w_lo >> 24) & 0xFFu) - fitq_centre<kS>()) * xv.w;

    acc_hi += (static_cast<float>(w_hi & 0xFFu) - fitq_centre<kS>()) * xv.x;
    acc_hi += (static_cast<float>((w_hi >> 8) & 0xFFu) - fitq_centre<kS>()) * xv.y;
    acc_hi += (static_cast<float>((w_hi >> 16) & 0xFFu) - fitq_centre<kS>()) * xv.z;
    acc_hi += (static_cast<float>((w_hi >> 24) & 0xFFu) - fitq_centre<kS>()) * xv.w;
    __syncwarp();
  }

  acc_lo += __shfl_xor_sync(0xFFFFFFFFu, acc_lo, 1);
  acc_lo += __shfl_xor_sync(0xFFFFFFFFu, acc_lo, 2);
  acc_hi += __shfl_xor_sync(0xFFFFFFFFu, acc_hi, 1);
  acc_hi += __shfl_xor_sync(0xFFFFFFFFu, acc_hi, 2);

  if ((lane & 3) == 0) {
    const int n_base = n_tile * 16;
    const __half* sr = srow + static_cast<int64_t>(e) * N + n_base;
    sy[warp * 16 + r_lo] = acc_lo * unit * __half2float(sr[r_lo]);
    sy[warp * 16 + r_hi] = acc_hi * unit * __half2float(sr[r_hi]);
  }
  __syncthreads();

  // 3. Output H128 + out_signs * topk_weight -> atomicAdd into out_f32
  hadamard_smem_inplace(sy, 128, 128);

  const int n_block = blockIdx.x * 128;
  const __half* svh_row = svh + static_cast<int64_t>(e) * N + n_block;
  const float rw = topk_weights[assign];
  float* dst = out_f32 + static_cast<int64_t>(m) * N + n_block;
  if (tid < 128) {
    const float y = sy[tid] * __half2float(svh_row[tid]) * rw;
    atomicAdd(&dst[tid], y);
  }
}

void fitq_ml5_moe_forward(
    const torch::Tensor& x,
    const torch::Tensor& topk_ids,
    const torch::Tensor& topk_weights,
    const torch::Tensor& w1_trellis,
    const torch::Tensor& w1_srow,
    const torch::Tensor& w1_suh,
    const torch::Tensor& w1_svh,
    const torch::Tensor& w2_trellis,
    const torch::Tensor& w2_srow,
    const torch::Tensor& w2_suh,
    const torch::Tensor& w2_svh,
    int64_t ks_w1,
    int64_t ks_w2,
    int64_t rot_in_w1,
    int64_t rot_in_w2,
    double unit_w1,
    double unit_w2,
    double clamp_scale,
    torch::Tensor& out) {
  const int M = static_cast<int>(x.size(0));
  const int H = static_cast<int>(x.size(1));
  const int topk = static_cast<int>(topk_ids.size(1));
  const int I = static_cast<int>(w1_srow.size(1));
  if (M == 0) return;

  const int suh_w1_per_exp = (w1_suh.dim() == 2) ? 1 : 0;
  auto mid = torch::empty({M, topk, I}, x.options());
  auto out_f32 = torch::zeros({M, H}, x.options().dtype(torch::kFloat32));

  const cudaStream_t stream = c10::cuda::getCurrentCUDAStream().stream();

  // Launch W1
  {
    const dim3 grid(I / 128, M * topk);
    const int kw = 2 * static_cast<int>(ks_w1);
    const size_t smem_bytes = (H + 128) * sizeof(float) + 8 * kw * sizeof(uint32_t);
    const float inv_cs = 1.0f / static_cast<float>(clamp_scale);
    auto launch_w1 = [&](auto ks_tag) {
      constexpr int kS = decltype(ks_tag)::value;
      fitq_ml5_w1_kernel<kS><<<grid, 256, smem_bytes, stream>>>(
          reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()),
          topk_ids.data_ptr<int32_t>(),
          reinterpret_cast<const uint32_t*>(w1_trellis.data_ptr()),
          reinterpret_cast<const __half*>(w1_srow.data_ptr()),
          reinterpret_cast<const __half*>(w1_suh.data_ptr()),
          reinterpret_cast<const __half*>(w1_svh.data_ptr()),
          reinterpret_cast<__nv_bfloat16*>(mid.data_ptr()),
          M, topk, H, I, static_cast<int>(rot_in_w1), suh_w1_per_exp,
          static_cast<float>(unit_w1), static_cast<float>(clamp_scale), inv_cs);
    };
    if (ks_w1 == 8) launch_w1(std::integral_constant<int, 8>{});
    else if (ks_w1 == 10) launch_w1(std::integral_constant<int, 10>{});
    else if (ks_w1 == 12) launch_w1(std::integral_constant<int, 12>{});
    else if (ks_w1 == 14) launch_w1(std::integral_constant<int, 14>{});
    else if (ks_w1 == 16) launch_w1(std::integral_constant<int, 16>{});
    else TORCH_CHECK(false, "Unsupported ks_w1: ", ks_w1);
  }

  // Launch W2 (split-K=2 for M<=8 when K>=2048 and rot_in<=1024 -> 2x CTAs, 0.5x SMEM, -30% latency!)
  {
    const int k_splits = (M <= 8 && I >= 2048 && rot_in_w2 <= 1024 && (I % 2) == 0 && ((I / 2) % rot_in_w2) == 0) ? 2 : 1;
    const int k_part = I / k_splits;
    const dim3 grid(H / 128, M * topk, k_splits);
    const int kw = 2 * static_cast<int>(ks_w2);
    const size_t smem_bytes = (k_part + 128) * sizeof(float) + 8 * kw * sizeof(uint32_t);
    auto launch_w2 = [&](auto ks_tag) {
      constexpr int kS = decltype(ks_tag)::value;
      fitq_ml5_w2_kernel<kS><<<grid, 256, smem_bytes, stream>>>(
          reinterpret_cast<const __nv_bfloat16*>(mid.data_ptr()),
          topk_ids.data_ptr<int32_t>(),
          topk_weights.data_ptr<float>(),
          reinterpret_cast<const uint32_t*>(w2_trellis.data_ptr()),
          reinterpret_cast<const __half*>(w2_srow.data_ptr()),
          reinterpret_cast<const __half*>(w2_suh.data_ptr()),
          reinterpret_cast<const __half*>(w2_svh.data_ptr()),
          out_f32.data_ptr<float>(),
          M, topk, I, H, static_cast<int>(rot_in_w2), k_splits, static_cast<float>(unit_w2));
    };
    if (ks_w2 == 8) launch_w2(std::integral_constant<int, 8>{});
    else if (ks_w2 == 10) launch_w2(std::integral_constant<int, 10>{});
    else if (ks_w2 == 12) launch_w2(std::integral_constant<int, 12>{});
    else if (ks_w2 == 14) launch_w2(std::integral_constant<int, 14>{});
    else if (ks_w2 == 16) launch_w2(std::integral_constant<int, 16>{});
    else TORCH_CHECK(false, "Unsupported ks_w2: ", ks_w2);
  }

  out.copy_(out_f32);
}

// ============================================================================
// Grouped-expert prefill path (M >= 64):
//   1. fitq_had_rows_kernel: y[r] = had_{rot_in}(suh * x[r])
//   2. fitq_dequant_tiles_bf16_kernel<kS>: W_eff[a] = diag(svh) @ H128 @ diag(srow) @ W_tilde[active_e[a]]
//   3. cuBLAS BF16 GEMM per active expert (batched in groups of 64 experts -> <=192 MiB peak)
// ============================================================================
__global__ void fitq_had_rows_kernel(
    const __nv_bfloat16* __restrict__ x,          // [R, K]
    const int32_t* __restrict__ row_expert,       // [R] or nullptr if shared suh
    const __half* __restrict__ suh,               // [K] or [E, K]
    __nv_bfloat16* __restrict__ out,              // [R, K]
    int K, int rot_in,
    float clamp_scale, float inv_clamp_scale) {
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
      float c = clamp_scale * tanhf(v * inv_clamp_scale);
      c = __bfloat162float(__float2bfloat16(c));
      const float relu = fmaxf(c, 0.0f);
      const float act = __bfloat162float(__float2bfloat16(relu * relu));
      sx[i] = act * __half2float(suh_row[i]);
    }
  } else {
    for (int i = tid; i < K; i += blockDim.x) {
      sx[i] = __bfloat162float(x_row[i]) * __half2float(suh_row[i]);
    }
  }
  hadamard_smem_inplace(sx, K, rot_in);
  __nv_bfloat16* out_row = out + static_cast<int64_t>(r) * K;
  for (int i = tid; i < K; i += blockDim.x) {
    out_row[i] = __float2bfloat16(sx[i]);
  }
}

// Grid: (N / 128, K / 16, A), Block: 256 (8 warps, warp w decodes tile row w -> 16 rows x 16 cols)
template <int kS>
__global__ void fitq_dequant_tiles_bf16_kernel(
    const int32_t* __restrict__ active_e,         // [A]
    const uint32_t* __restrict__ trellis,         // [E, N/16, K/16, kW]
    const __half* __restrict__ srow,              // [E, N]
    const __half* __restrict__ svh,               // [E, N]
    __nv_bfloat16* __restrict__ w_out,            // [A, N, K]
    int N, int K, float unit) {
  constexpr int kW = 2 * kS;
  const int a = blockIdx.z;
  const int e = active_e[a];
  const int n_blk = blockIdx.x;   // 0 .. N/128 - 1
  const int tk = blockIdx.y;      // 0 .. K/16 - 1
  const int n_base = n_blk * 128;
  const int k_base = tk * 16;

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;

  // SMEM layout: col_buf[16][132] (stride 132 avoids 32-bank conflicts during H128 & transpose)
  //              + stiles[8][kW]
  constexpr int kColStride = 132;
  extern __shared__ float smem[];
  float* col_buf = smem;  // [16 * 132]
  uint32_t* stiles = reinterpret_cast<uint32_t*>(col_buf + 16 * kColStride);

  const int tn = n_blk * 8 + warp;
  const int tiles_n = N >> 4;
  const int tiles_k = K >> 4;
  const int64_t tile_idx = (static_cast<int64_t>(e) * tiles_n + tn) * tiles_k + tk;
  const uint32_t* g_tile = trellis + tile_idx * kW;
  uint32_t* w_tile = stiles + warp * kW;
  if (lane < kW) {
    w_tile[lane] = g_tile[lane];
  }
  __syncwarp();

  const __half* e_srow = srow + static_cast<int64_t>(e) * N + n_base;
  #pragma unroll
  for (int pass = 0; pass < 2; ++pass) {
    const int t = lane + pass * 32;
    const uint32_t packed = decode_step<kS>(w_tile, t);
    const int r_local = warp * 16 + (t >> 2);
    const int c_base = (t & 3) * 4;
    const float sc = __half2float(e_srow[r_local]) * unit;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
      const float byte_val = static_cast<float>((packed >> (j * 8)) & 0xFFu);
      col_buf[(c_base + j) * kColStride + r_local] = (byte_val - fitq_centre<kS>()) * sc;
    }
  }
  __syncthreads();

  // In-place H_128 along the 128-row axis for all 16 columns using warp-shuffle + register H_4:
  // Each of the 8 warps owns 2 full columns (zero __syncthreads() during H_128!).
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

  // Vectorized 128-bit (8x bf16) coalesced global store: 128 rows x 2 halves = 256 threads (1 store/thread!)
  constexpr float kInvSqrt128 = 0.08838834764831845f;
  const __half* e_svh = svh + static_cast<int64_t>(e) * N + n_base;
  __nv_bfloat16* w_base = w_out + (static_cast<int64_t>(a) * N + n_base) * K + k_base;
  const int r = tid >> 1;          // 0..127
  const int c0 = (tid & 1) << 3;   // 0 or 8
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

__global__ void clamped_relu2_inplace_kernel(
    __nv_bfloat16* __restrict__ data,
    int64_t numel,
    float clamp_scale,
    float inv_clamp_scale) {
  const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= numel) return;
  const float v = __bfloat162float(data[idx]);
  float c = clamp_scale * tanhf(v * inv_clamp_scale);
  c = __bfloat162float(__float2bfloat16(c));
  const float r = fmaxf(c, 0.0f);
  data[idx] = __float2bfloat16(r * r);
}

void fitq_ml5_moe_prefill(
    const torch::Tensor& x,
    const torch::Tensor& topk_ids,
    const torch::Tensor& topk_weights,
    const torch::Tensor& w1_trellis,
    const torch::Tensor& w1_srow,
    const torch::Tensor& w1_suh,
    const torch::Tensor& w1_svh,
    const torch::Tensor& w2_trellis,
    const torch::Tensor& w2_srow,
    const torch::Tensor& w2_suh,
    const torch::Tensor& w2_svh,
    int64_t ks_w1,
    int64_t ks_w2,
    int64_t rot_in_w1,
    int64_t rot_in_w2,
    double unit_w1,
    double unit_w2,
    double clamp_scale,
    torch::Tensor& out) {
  const int M = static_cast<int>(x.size(0));
  const int H = static_cast<int>(x.size(1));
  const int topk = static_cast<int>(topk_ids.size(1));
  const int E = static_cast<int>(w1_srow.size(0));
  const int I = static_cast<int>(w1_srow.size(1));
  const cudaStream_t stream = c10::cuda::getCurrentCUDAStream().stream();

  // Filter out padding slots (e < 0) and sort remaining assignments by expert id
  auto flat_ids = topk_ids.reshape({-1});
  auto flat_wts = topk_weights.reshape({-1});
  auto valid_mask = flat_ids >= 0;
  auto valid_pos = torch::nonzero(valid_mask).squeeze(1);  // [R] int64
  const int64_t R = valid_pos.size(0);
  if (R == 0) {
    out.zero_();
    return;
  }
  auto valid_e = flat_ids.index_select(0, valid_pos);       // [R] int32
  auto sort_order = std::get<1>(torch::sort(valid_e));      // [R] int64
  auto sorted_e = valid_e.index_select(0, sort_order);      // [R] int32
  auto sorted_pos = valid_pos.index_select(0, sort_order);  // [R] int64
  auto sorted_tok = torch::div(sorted_pos, topk, "floor");  // [R] int64
  auto sorted_wts = flat_wts.index_select(0, sorted_pos);   // [R] float32

  // Compute expert counts & offsets on CPU (tiny: E=512 ints)
  auto counts_cpu = torch::bincount(sorted_e.to(torch::kInt64), {}, E).to(torch::kCPU);
  const int64_t* counts_ptr = counts_cpu.data_ptr<int64_t>();
  std::vector<int32_t> active_vec;
  std::vector<int64_t> starts_vec;
  std::vector<int64_t> lens_vec;
  active_vec.reserve(E);
  starts_vec.reserve(E);
  lens_vec.reserve(E);
  int64_t cur = 0;
  for (int e = 0; e < E; ++e) {
    if (counts_ptr[e] > 0) {
      active_vec.push_back(e);
      starts_vec.push_back(cur);
      lens_vec.push_back(counts_ptr[e]);
      cur += counts_ptr[e];
    }
  }
  const int num_active = static_cast<int>(active_vec.size());
  auto active_gpu = torch::from_blob(active_vec.data(), {num_active}, torch::kInt32)
                        .to(x.device());

  // 1. Rotate input x [M, H] once if shared w1_suh, else gather+rotate [R, H]
  torch::Tensor x_rot_sorted;
  if (w1_suh.dim() == 1) {
    auto x_rot = torch::empty_like(x);
    fitq_had_rows_kernel<<<M, 256, H * sizeof(float), stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()),
        nullptr,
        reinterpret_cast<const __half*>(w1_suh.data_ptr()),
        reinterpret_cast<__nv_bfloat16*>(x_rot.data_ptr()),
        H, static_cast<int>(rot_in_w1), 0.0f, 0.0f);
    x_rot_sorted = x_rot.index_select(0, sorted_tok);
  } else {
    auto x_gathered = x.index_select(0, sorted_tok);
    x_rot_sorted = torch::empty_like(x_gathered);
    fitq_had_rows_kernel<<<static_cast<int>(R), 256, H * sizeof(float), stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(x_gathered.data_ptr()),
        sorted_e.data_ptr<int32_t>(),
        reinterpret_cast<const __half*>(w1_suh.data_ptr()),
        reinterpret_cast<__nv_bfloat16*>(x_rot_sorted.data_ptr()),
        H, static_cast<int>(rot_in_w1), 0.0f, 0.0f);
  }

  // Reusable BF16 weight scratch for up to kBatch experts (64 * 2048 * 768 * 2 = 192 MiB)
  constexpr int kBatch = 64;
  auto w_scratch = torch::empty({std::min(kBatch, num_active), I, H}, x.options());

  // 2. W1: dequant batches of kBatch active experts + cuBLAS BF16 GEMM
  auto mid_sorted = torch::empty({R, I}, x.options());
  for (int b0 = 0; b0 < num_active; b0 += kBatch) {
    const int b_len = std::min(kBatch, num_active - b0);
    auto w_buf = w_scratch.narrow(0, 0, b_len);
    const dim3 grid(I / 128, H / 16, b_len);
    const int kw = 2 * static_cast<int>(ks_w1);
    const size_t smem_bytes = 16 * 132 * sizeof(float) + 8 * kw * sizeof(uint32_t);
    auto launch_dq1 = [&](auto ks_tag) {
      constexpr int kS = decltype(ks_tag)::value;
      fitq_dequant_tiles_bf16_kernel<kS><<<grid, 256, smem_bytes, stream>>>(
          active_gpu.data_ptr<int32_t>() + b0,
          reinterpret_cast<const uint32_t*>(w1_trellis.data_ptr()),
          reinterpret_cast<const __half*>(w1_srow.data_ptr()),
          reinterpret_cast<const __half*>(w1_svh.data_ptr()),
          reinterpret_cast<__nv_bfloat16*>(w_buf.data_ptr()),
          I, H, static_cast<float>(unit_w1));
    };
    if (ks_w1 == 8) launch_dq1(std::integral_constant<int, 8>{});
    else if (ks_w1 == 10) launch_dq1(std::integral_constant<int, 10>{});
    else if (ks_w1 == 12) launch_dq1(std::integral_constant<int, 12>{});
    else TORCH_CHECK(false, "Unsupported ks_w1: ", ks_w1);

    for (int bi = 0; bi < b_len; ++bi) {
      const int idx = b0 + bi;
      auto x_sl = x_rot_sorted.narrow(0, starts_vec[idx], lens_vec[idx]);
      auto out_sl = mid_sorted.narrow(0, starts_vec[idx], lens_vec[idx]);
      auto w_e = w_buf[bi];  // [I, H]
      torch::mm_out(out_sl, x_sl, w_e.t());
    }
  }

  // 3. Clamped ReLU^2 in-place on mid_sorted, then rotate by w2_suh + H_{rot_in_w2}
  {
    const int64_t numel = R * I;
    const int threads = 256;
    const int blocks = static_cast<int>((numel + threads - 1) / threads);
    clamped_relu2_inplace_kernel<<<blocks, threads, 0, stream>>>(
        reinterpret_cast<__nv_bfloat16*>(mid_sorted.data_ptr()),
        numel,
        static_cast<float>(clamp_scale),
        1.0f / static_cast<float>(clamp_scale));
    fitq_had_rows_kernel<<<static_cast<int>(R), 256, I * sizeof(float), stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(mid_sorted.data_ptr()),
        sorted_e.data_ptr<int32_t>(),
        reinterpret_cast<const __half*>(w2_suh.data_ptr()),
        reinterpret_cast<__nv_bfloat16*>(mid_sorted.data_ptr()),
        I, static_cast<int>(rot_in_w2), 0.0f, 0.0f);
  }

  // 4. W2: dequant batches of kBatch active experts (reusing w_scratch viewed as [b_len, H, I]) + cuBLAS GEMM
  auto y_sorted = torch::empty({R, H}, x.options());
  for (int b0 = 0; b0 < num_active; b0 += kBatch) {
    const int b_len = std::min(kBatch, num_active - b0);
    auto w_buf = w_scratch.narrow(0, 0, b_len).view({b_len, H, I});
    const dim3 grid(H / 128, I / 16, b_len);
    const int kw = 2 * static_cast<int>(ks_w2);
    const size_t smem_bytes = 16 * 132 * sizeof(float) + 8 * kw * sizeof(uint32_t);
    auto launch_dq2 = [&](auto ks_tag) {
      constexpr int kS = decltype(ks_tag)::value;
      fitq_dequant_tiles_bf16_kernel<kS><<<grid, 256, smem_bytes, stream>>>(
          active_gpu.data_ptr<int32_t>() + b0,
          reinterpret_cast<const uint32_t*>(w2_trellis.data_ptr()),
          reinterpret_cast<const __half*>(w2_srow.data_ptr()),
          reinterpret_cast<const __half*>(w2_svh.data_ptr()),
          reinterpret_cast<__nv_bfloat16*>(w_buf.data_ptr()),
          H, I, static_cast<float>(unit_w2));
    };
    if (ks_w2 == 8) launch_dq2(std::integral_constant<int, 8>{});
    else if (ks_w2 == 10) launch_dq2(std::integral_constant<int, 10>{});
    else if (ks_w2 == 12) launch_dq2(std::integral_constant<int, 12>{});
    else TORCH_CHECK(false, "Unsupported ks_w2: ", ks_w2);

    for (int bi = 0; bi < b_len; ++bi) {
      const int idx = b0 + bi;
      auto m_sl = mid_sorted.narrow(0, starts_vec[idx], lens_vec[idx]);
      auto y_sl = y_sorted.narrow(0, starts_vec[idx], lens_vec[idx]);
      auto w_e = w_buf[bi];  // [H, I]
      torch::mm_out(y_sl, m_sl, w_e.t());
    }
  }

  // 5. Weight by topk_weights and scatter-add into out_f32 [M, H]
  auto out_f32 = torch::zeros({M, H}, x.options().dtype(torch::kFloat32));
  auto weighted_y = y_sorted.to(torch::kFloat32) * sorted_wts.unsqueeze(1);
  out_f32.index_add_(0, sorted_tok, weighted_y);
  out.copy_(out_f32);
}

void fitq_had_rows(
    const torch::Tensor& x,
    const c10::optional<torch::Tensor>& row_expert,
    const torch::Tensor& suh,
    torch::Tensor& out,
    int64_t rot_in,
    double clamp_scale) {
  const int R = static_cast<int>(x.size(0));
  const int K = static_cast<int>(x.size(1));
  if (R == 0) return;
  const cudaStream_t stream = c10::cuda::getCurrentCUDAStream().stream();
  const int32_t* re_ptr = row_expert.has_value() ? row_expert->data_ptr<int32_t>() : nullptr;
  const float cs = static_cast<float>(clamp_scale);
  const float inv_cs = (cs > 0.0f) ? (1.0f / cs) : 0.0f;
  fitq_had_rows_kernel<<<R, 256, K * sizeof(float), stream>>>(
      reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()),
      re_ptr,
      reinterpret_cast<const __half*>(suh.data_ptr()),
      reinterpret_cast<__nv_bfloat16*>(out.data_ptr()),
      K, static_cast<int>(rot_in), cs, inv_cs);
}

void fitq_dequant_tiles_bf16(
    const torch::Tensor& active_e,
    const torch::Tensor& trellis,
    const torch::Tensor& srow,
    const torch::Tensor& svh,
    torch::Tensor& w_out,
    int64_t ks,
    double unit) {
  const int A = static_cast<int>(active_e.size(0));
  if (A == 0) return;
  const int N = static_cast<int>(w_out.size(1));
  const int K = static_cast<int>(w_out.size(2));
  const cudaStream_t stream = c10::cuda::getCurrentCUDAStream().stream();
  const dim3 grid(N / 128, K / 16, A);
  const int kw = 2 * static_cast<int>(ks);
  const size_t smem_bytes = 16 * 132 * sizeof(float) + 8 * kw * sizeof(uint32_t);
  auto launch = [&](auto ks_tag) {
    constexpr int kS = decltype(ks_tag)::value;
    fitq_dequant_tiles_bf16_kernel<kS><<<grid, 256, smem_bytes, stream>>>(
        active_e.data_ptr<int32_t>(),
        reinterpret_cast<const uint32_t*>(trellis.data_ptr()),
        reinterpret_cast<const __half*>(srow.data_ptr()),
        reinterpret_cast<const __half*>(svh.data_ptr()),
        reinterpret_cast<__nv_bfloat16*>(w_out.data_ptr()),
        N, K, static_cast<float>(unit));
  };
  if (ks == 8) launch(std::integral_constant<int, 8>{});
  else if (ks == 10) launch(std::integral_constant<int, 10>{});
  else if (ks == 12) launch(std::integral_constant<int, 12>{});
  else if (ks == 14) launch(std::integral_constant<int, 14>{});
  else if (ks == 16) launch(std::integral_constant<int, 16>{});
  else TORCH_CHECK(false, "Unsupported ks: ", ks);
}

void clamped_relu2_inplace(torch::Tensor& data, double clamp_scale) {
  const int64_t numel = data.numel();
  if (numel == 0) return;
  const cudaStream_t stream = c10::cuda::getCurrentCUDAStream().stream();
  const int threads = 256;
  const int blocks = static_cast<int>((numel + threads - 1) / threads);
  clamped_relu2_inplace_kernel<<<blocks, threads, 0, stream>>>(
      reinterpret_cast<__nv_bfloat16*>(data.data_ptr()),
      numel,
      static_cast<float>(clamp_scale),
      1.0f / static_cast<float>(clamp_scale));
}

// ============================================================================
// SM120 fast MXFP8 (E4M3 + linear E8M0 per-32) decode GEMV for M <= 16.
// Eliminates separate activation quantization + CUTLASS 128x32 TMA overhead.
// 4 warps/CTA = 4 output rows/CTA, 16 FP8 weights/lane via uint4 = 512 cols/iter.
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

}  // namespace flan_fitq

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("fitq_ml5_moe_forward", &flan_fitq::fitq_ml5_moe_forward,
        "SM120 FITQ 1.0 SyAv fused non-gated MoE forward for Mistral 5");
  m.def("fitq_ml5_moe_prefill", &flan_fitq::fitq_ml5_moe_prefill,
        "SM120 FITQ 1.0 SyAv grouped-expert prefill forward for Mistral 5");
  m.def("fitq_had_rows", &flan_fitq::fitq_had_rows,
        "SM120 FITQ batched Sylvester Hadamard row transform (optional fused clamped_relu2)",
        py::arg("x"), py::arg("row_expert"), py::arg("suh"), py::arg("out"),
        py::arg("rot_in"), py::arg("clamp_scale") = 0.0);
  m.def("fitq_dequant_tiles_bf16", &flan_fitq::fitq_dequant_tiles_bf16,
        "SM120 FITQ dequantize active expert tiles to BF16");
  m.def("clamped_relu2_inplace", &flan_fitq::clamped_relu2_inplace,
        "In-place Mistral 5 tanh-clamped squared ReLU");
  m.def("mxfp8_gemv_sm120", &flan_fitq::mxfp8_gemv_sm120,
        "SM120 fast MXFP8 (E4M3 + linear E8M0) decode GEMV for M <= 16");
}
