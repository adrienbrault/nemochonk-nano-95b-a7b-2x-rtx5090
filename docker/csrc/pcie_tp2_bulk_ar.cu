// SPDX-License-Identifier: Apache-2.0
// SM120 (2x RTX 5090, PCIe Gen5 x16 P2P) TP=2 Bidirectional Bulk IPC Collectives
// Extension module: _flan_pcie_tp2_bulk_C
//
// Implements 100% lossless, bit-exact, Level-2 sleep/wake safe, CUDA-graph capture &
// replay safe PCIe Gen5 P2P collectives bounded to 16.02 MiB/GPU IPC slab + 16 MiB/GPU
// local BF12 pack staging at default BUF_MIB=16 (8.02 + 8 MiB/GPU at BUF_MIB=8):
//
//   1. all_reduce_bf16(inp, out, blocks=0, threads=256, enable_pdl=True)
//      4-subslot chunk-pipelined (2x 2 MiB per 4 MiB half-slab, 0 extra VRAM)
//      bidirectional 1.0x push (st.global.wt.v4.u32) + per-CTA release/acquire
//      system-scope sync + L1-bypassing coherent read (ld.global.cv.v4.u32) +
//      exact IEEE BF16 __hadd2 reduction. Overlaps chunk c+2 PCIe push with
//      chunk c local HBM reduce+writeback across multi-chunk prefill tensors
//      ([1408..8192, 3072]), while keeping a zero-overhead 1-chunk fast path
//      and Green-Context-friendly default block count (26 CTAs < 128 KiB,
//      48 CTAs 128 KiB..512 KiB, 64 CTAs > 512 KiB / prefill, configurable via
//      FLAN_ML5_PCIE_BULK_AR_DECODE_BLOCKS / FLAN_ML5_PCIE_BULK_AR_PREFILL_BLOCKS
//      / FLAN_ML5_PCIE_BULK_AR_BLOCKS).
//      Supports in-place (inp == out), arbitrary numel (including non-multiple-of-8
//      tails and unaligned pointers), and arbitrarily large multi-chunk payloads.
//
//   1c. all_reduce_bf16_dma(inp, out, blocks=0, threads=256)
//       Pure hardware Copy-Engine (cudaMemcpyAsync D2D) double-buffered TP=2
//       bit-exact BF16 AllReduce. Uses ZERO SMs during PCIe transfer (28.1 GB/s
//       on PCIe Gen5 x8 PHB), device-side monotonic per-slot sequence counters
//       (100% CUDA-graph capture/replay safe), 2-stream pipelining over a dedicated
//       highest-priority DMA stream for multi-chunk payloads (> slot_bytes, e.g.
//       12-24 MiB on 4 MiB slots), and automatic device-side SM-epoch rendezvous
//       for race-free interop with pre-captured SM CUDA graphs.
//
//   1d. all_reduce_bf16_dma_bf12(inp, out, blocks=0, threads=256)
//       Copy-Engine PCIe DMA + 100% Bit-Exact BF12-Wire (32-elem half-warp groups
//       + sparse outlier escape list) TP=2 AllReduce. Packs 64B BF16 -> 48B dense
//       (32B sign+mant + 16B 4-bit delta-exp nibbles) + 1B e_max + sparse outlier
//       tail (~0.797x raw BF16 bytes, ~20.3% wire reduction), ZERO D2H syncs,
//       0% overflow on Gaussian/Student-t/ReLU^2/1%-30x-outlier/subnormal/Inf/NaN
//       distributions, exact signed-zero preservation, in-place & CUDA-graph safe.
//
//   1b. bulk_all_reduce_int8 / all_reduce_int8(inp, out, blocks=0, threads=256,
//       enable_pdl=True, symmetric=True)
//      Opt-in per-row symmetric INT8 compressed TP=2 bulk AllReduce for [..., H]
//      (H % 16 == 0, 16B aligned). Packs 16B FP32 scale+flags header + H bytes
//      symmetric INT8 [-127, 127] (~2x fewer PCIe bytes: 6.32 MB vs 12.58 MB at
//      [2048, 3072]), chunk-pipelined across the same 4-subslot 8 MiB IPC slab.
//      Cleanly handles all-zero, subnormal, outlier, and NaN/Inf edge rows.
//      Default symmetric=True guarantees bit-exact Rank 0 == Rank 1 parity.
//
//   2. all_gather(inp, out, dim=-1, blocks=0, threads=256, enable_pdl=False)
//      Fused single-kernel bidirectional PCIe Gen5 AllGather supporting any dtype
//      (FP32, BF16, FP16, INT*, UINT8) and any gather dim (including 2D row-strided
//      dim=-1 for LogitsProcessor [M, 131072] -> [M, 262144] and flat dim=0).
//      Overlaps the local shard copy into out with the 1.0x PCIe push to peer, then
//      unpacks the peer shard directly into out (zero extra cat/transpose kernel).
//
//   3. all_to_all_vocab_shards(logits_shard, send_n0, send_n1, out_full, ...)
//      Zero-permute bit-exact TP=2 replacement for vLLM's batch_shard
//      all_to_all_vocab_shards. Handles symmetric, asymmetric (send_n0 != send_n1),
//      zero-side (send_n1 == 0 at c1), and multi-chunk payloads in lockstep.
//
//   3b. all_gather_i32(local_rows, out_rows, n0, n1, blocks=0, threads=256, enable_pdl=False)
//      Fast TP=2 PCIe IPC int32 row AllGather for arbitrary [n0, K] (rank 0) and
//      [n1, K] (rank 1) -> [n0+n1, K] on both ranks (K % 4 == 0, e.g. K=2048).
//      1-shot ultra-low-latency push+pull for decode (<= slot_bytes) and 4-subslot
//      chunk-pipelined bidirectional transfer for large prefill (> slot_bytes, 0 extra VRAM).
//
//   4. dist_stochastic_top64_exchange(...)
//      100%-exact distributed Top-64 nucleus + Philox-4x32-10 Gumbel-max + LSE +
//      draft logit exchange using 2-level exact radix/histogram Top-64 (0 spills,
//      <= 8.5 KiB SMEM, native BF16 & FP32) + 800 B/row IPC payload exchange,
//      reusing the existing double-buffered IPC slab (0 extra VRAM).
//
//   4b. apply_local_min_tokens_inplace(...) & dist_stochastic_mtp_sample(...)
//      1-launch native BF16/FP32 local-shard min_tokens masking (< 2 us, 0 allocs)
//      and fully fused zero-fallback, zero-D2H-sync TP=2 distributed stochastic +
//      MTP rejection sampling (prep w/ TP-identical all_unseeded PRNG + native-BF16
//      top64 exchange + conditional distributed 256-bin exact radix tail bisection
//      + filtered Philox Gumbel-Max + 64-thread finalize, 100% CUDA-graph safe, 0 spills).
//
//   5. exchange_pairs_f32_i64 / argmax_reduce_f32_i64
//      1-CTA ultra-low-latency scalar (float32, int64) pair exchange and tie-broken
//      global argmax reduction for TP=2 greedy verify / MTP draft local-argmax.
//
//   6. dma_all_reduce_bf16 / dma_all_gather
//      Hardware Copy Engine (cudaMemcpyPeerAsync) baselines for direct A/B bandwidth
//      comparison against SM st.global.wt.v4.u32 push on live SM120 hardware.
//
// Synchronization & CUDA-graph safety:
//   - Workspace is allocated as a SINGLE contiguous raw cudaMalloc slab (NEVER
//     PyTorch caching allocator / CuMemAllocator), so Level-2 sleep/wake never
//     unmaps the peer IPC pointer.
//   - A device-resident 64-bit monotonic epoch (call_epoch) is read by all CTAs at
//     kernel entry and advanced by the strictly last CTA to exit (via atomicAdd on
//     cta_done). No host-side epoch counter is ever baked into CUDA graphs, and
//     arbitrary sequences of mixed grid sizes / ops / chunk counts stay lockstep
//     and race-free across unbounded CUDA graph replays.

#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <pybind11/pybind11.h>
#include <torch/extension.h>

#include <algorithm>
#include <cctype>
#include <cerrno>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <string>
#include <tuple>
#include <type_traits>

namespace py = pybind11;

namespace flan_pcie_tp2 {

static constexpr int kMaxCTAs = 256;
// 64 bytes per CTA flag = 2x 32B L2 cache sectors -> zero false sharing between CTAs.
static constexpr size_t kFlagStrideBytes = 64;
static constexpr size_t kReadyRegionBytes =
    static_cast<size_t>(kMaxCTAs) * kFlagStrideBytes;  // 16 KiB
static constexpr size_t kMetaRegionBytes = 4096;       // 4 KiB
static constexpr size_t kMinSlotBytes = 65536;         // 64 KiB
static constexpr int64_t kMaxSlotBytes = 512ll << 20;  // 512 MiB
static constexpr size_t kDefaultSlotBytes = 8u * 1024u * 1024u;  // 8 MiB/slot (BUF_MIB=16)

// Metadata byte offsets inside the 4 KiB control block (each on its own 64B line).
static constexpr size_t kOffCallEpoch = 0;
static constexpr size_t kOffCtaDone = 64;
static constexpr size_t kOffDmaReadyFlag = 128;
static constexpr size_t kOffDmaDoneFlag = 192;
static constexpr size_t kOffDmaReadyEpoch = 256;
static constexpr size_t kOffDmaDoneEpoch = 320;
// Double-buffered Copy-Engine DMA collectives (all_reduce_bf16_dma / all_reduce_bf16_dma_bf12):
static constexpr size_t kOffDma2TxSeq0 = 384;
static constexpr size_t kOffDma2TxSeq1 = 448;
static constexpr size_t kOffDma2RxSeq0 = 512;
static constexpr size_t kOffDma2RxSeq1 = 576;
static constexpr size_t kOffDma2Arrived0 = 640;
static constexpr size_t kOffDma2Arrived1 = 704;
static constexpr size_t kOffDma2Consumed0 = 768;
static constexpr size_t kOffDma2Consumed1 = 832;
static constexpr size_t kOffDma2LocalSent0 = 896;
static constexpr size_t kOffDma2LocalSent1 = 960;
static constexpr size_t kOffDma2CtaDone0 = 1024;
static constexpr size_t kOffDma2CtaDone1 = 1088;
static constexpr size_t kOffDma2SeenSmEpoch = 1152;
static constexpr size_t kOffDma2RendezFlag = 1216;
static constexpr size_t kOffDma2RendezEpoch = 1280;
static constexpr size_t kOffDma2Bf12Overflow = 1344;
// Wave B13 Track 4: Fused Projection-Epilogue Direct Peer Store sync metadata (64B-aligned):
static constexpr size_t kOffPreStagedEpoch = 1408;
static constexpr size_t kOffPreStagedCtaDone = 1472;
// Wave B14 Track 4B: Independent Aux Slot 1 (+slot_bytes/2) epilogue peer-store metadata:
static constexpr size_t kOffAuxCallEpoch = 1536;
static constexpr size_t kOffAuxPreStagedEpoch = 1600;
static constexpr size_t kOffAuxPreStagedCtaDone = 1664;
static constexpr size_t kGeneralSmemMarginBytes = 512u;

// ============================================================================
// Low-level PTX primitives (SM80+ / SM120 Blackwell, zero stack arrays)
// ============================================================================

__device__ __forceinline__ void st_rel_sys_u64(uint64_t* ptr, uint64_t val) {
  asm volatile("st.release.sys.global.u64 [%0], %1;"
               :: "l"(ptr), "l"(val)
               : "memory");
}

__device__ __forceinline__ uint64_t ld_acq_sys_u64(const uint64_t* ptr) {
  uint64_t val;
  asm volatile("ld.acquire.sys.global.u64 %0, [%1];"
               : "=l"(val)
               : "l"(ptr)
               : "memory");
  return val;
}

__device__ __forceinline__ uint64_t ld_cg_u64(const uint64_t* ptr) {
  uint64_t val;
  asm volatile("ld.global.cg.u64 %0, [%1];"
               : "=l"(val)
               : "l"(ptr)
               : "memory");
  return val;
}

__device__ __forceinline__ void st_cg_u64(uint64_t* ptr, uint64_t val) {
  asm volatile("st.global.cg.u64 [%0], %1;"
               :: "l"(ptr), "l"(val)
               : "memory");
}

__device__ __forceinline__ void st_cg_u32(uint32_t* ptr, uint32_t val) {
  asm volatile("st.global.cg.u32 [%0], %1;"
               :: "l"(ptr), "r"(val)
               : "memory");
}

__device__ __forceinline__ void st_wt_u4(uint4* ptr, uint4 v) {
  asm volatile("st.global.wt.v4.u32 [%0], {%1, %2, %3, %4};"
               :: "l"(ptr), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w)
               : "memory");
}

__device__ __forceinline__ uint4 ld_cv_u4(const uint4* ptr) {
  uint4 v;
  asm volatile("ld.global.cv.v4.u32 {%0, %1, %2, %3}, [%4];"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
               : "l"(ptr)
               : "memory");
  return v;
}

__device__ __forceinline__ uint2 ld_cv_u2(const uint2* ptr) {
  uint2 v;
  asm volatile("ld.global.cv.v2.u32 {%0, %1}, [%2];"
               : "=r"(v.x), "=r"(v.y)
               : "l"(ptr)
               : "memory");
  return v;
}

__device__ __forceinline__ void st_rel_gpu_u64(uint64_t* ptr, uint64_t val) {
  asm volatile("st.release.gpu.global.u64 [%0], %1;"
               :: "l"(ptr), "l"(val)
               : "memory");
}

__device__ __forceinline__ uint64_t ld_acq_gpu_u64(const uint64_t* ptr) {
  uint64_t val;
  asm volatile("ld.acquire.gpu.global.u64 %0, [%1];"
               : "=l"(val)
               : "l"(ptr)
               : "memory");
  return val;
}

__device__ __forceinline__ uint32_t ld_cv_u8(const uint8_t* ptr) {
  uint32_t val;
  asm volatile("ld.global.cv.u8 %0, [%1];"
               : "=r"(val)
               : "l"(ptr)
               : "memory");
  return val;
}

__device__ __forceinline__ uint32_t ld_cv_u16(const uint16_t* ptr) {
  uint32_t val;
  asm volatile("ld.global.cv.u16 %0, [%1];"
               : "=r"(val)
               : "l"(ptr)
               : "memory");
  return val;
}

__device__ __forceinline__ uint32_t ld_cv_u32(const uint32_t* ptr) {
  uint32_t val;
  asm volatile("ld.global.cv.u32 %0, [%1];"
               : "=r"(val)
               : "l"(ptr)
               : "memory");
  return val;
}

__device__ __forceinline__ uint64_t ld_cv_u64(const uint64_t* ptr) {
  uint64_t val;
  asm volatile("ld.global.cv.u64 %0, [%1];"
               : "=l"(val)
               : "l"(ptr)
               : "memory");
  return val;
}

__device__ __forceinline__ uint32_t add_bf16x2_u32(uint32_t a, uint32_t b) {
  __nv_bfloat162 ha, hb, ho;
  memcpy(&ha, &a, sizeof(uint32_t));
  memcpy(&hb, &b, sizeof(uint32_t));
  ho = __hadd2(ha, hb);
  uint32_t out;
  memcpy(&out, &ho, sizeof(uint32_t));
  return out;
}

__device__ __forceinline__ uint4 add_bf16_u4(uint4 a, uint4 b) {
  uint4 out;
  out.x = add_bf16x2_u32(a.x, b.x);
  out.y = add_bf16x2_u32(a.y, b.y);
  out.z = add_bf16x2_u32(a.z, b.z);
  out.w = add_bf16x2_u32(a.w, b.w);
  return out;
}

__device__ __forceinline__ uint64_t* flag_ptr_for_cta(uint8_t* flags_base, int bid) {
  return reinterpret_cast<uint64_t*>(flags_base + static_cast<size_t>(bid) * kFlagStrideBytes);
}

__device__ __forceinline__ uint32_t pack_bf16_pair_unaligned(const __nv_bfloat16* p) {
  uint16_t lo, hi;
  const __nv_bfloat16 v0 = p[0];
  const __nv_bfloat16 v1 = p[1];
  memcpy(&lo, &v0, sizeof(uint16_t));
  memcpy(&hi, &v1, sizeof(uint16_t));
  return static_cast<uint32_t>(lo) | (static_cast<uint32_t>(hi) << 16);
}

__device__ __forceinline__ void unpack_bf16_pair_unaligned(__nv_bfloat16* p, uint32_t w) {
  const uint16_t lo = static_cast<uint16_t>(w & 0xffffu);
  const uint16_t hi = static_cast<uint16_t>(w >> 16);
  __nv_bfloat16 v0, v1;
  memcpy(&v0, &lo, sizeof(uint16_t));
  memcpy(&v1, &hi, sizeof(uint16_t));
  p[0] = v0;
  p[1] = v1;
}

__device__ __forceinline__ uint4 load_bf16_u4_unaligned(
    const __nv_bfloat16* base, uint32_t pack_idx) {
  const __nv_bfloat16* p = base + static_cast<size_t>(pack_idx) * 8u;
  uint4 v;
  v.x = pack_bf16_pair_unaligned(p + 0);
  v.y = pack_bf16_pair_unaligned(p + 2);
  v.z = pack_bf16_pair_unaligned(p + 4);
  v.w = pack_bf16_pair_unaligned(p + 6);
  return v;
}

__device__ __forceinline__ void store_bf16_u4_unaligned(
    __nv_bfloat16* base, uint32_t pack_idx, uint4 v) {
  __nv_bfloat16* p = base + static_cast<size_t>(pack_idx) * 8u;
  unpack_bf16_pair_unaligned(p + 0, v.x);
  unpack_bf16_pair_unaligned(p + 2, v.y);
  unpack_bf16_pair_unaligned(p + 4, v.z);
  unpack_bf16_pair_unaligned(p + 6, v.w);
}

__device__ __forceinline__ uint32_t pack_bf16_pair_tail(
    const __nv_bfloat16* p, int idx0, int tail_elems) {
  uint16_t lo = 0u;
  uint16_t hi = 0u;
  if (idx0 < tail_elems) {
    const __nv_bfloat16 v = p[idx0];
    memcpy(&lo, &v, sizeof(uint16_t));
  }
  if (idx0 + 1 < tail_elems) {
    const __nv_bfloat16 v = p[idx0 + 1];
    memcpy(&hi, &v, sizeof(uint16_t));
  }
  return static_cast<uint32_t>(lo) | (static_cast<uint32_t>(hi) << 16);
}

__device__ __forceinline__ void add_store_bf16_pair_tail(
    const __nv_bfloat16* inp_t,
    __nv_bfloat16* out_t,
    uint32_t peer_word,
    int idx0,
    int tail_elems) {
  if (idx0 < tail_elems) {
    const uint16_t lo = static_cast<uint16_t>(peer_word & 0xffffu);
    __nv_bfloat16 pb;
    memcpy(&pb, &lo, sizeof(uint16_t));
    out_t[idx0] = __hadd(inp_t[idx0], pb);
  }
  if (idx0 + 1 < tail_elems) {
    const uint16_t hi = static_cast<uint16_t>(peer_word >> 16);
    __nv_bfloat16 pb;
    memcpy(&pb, &hi, sizeof(uint16_t));
    out_t[idx0 + 1] = __hadd(inp_t[idx0 + 1], pb);
  }
}

__device__ __forceinline__ size_t ag_map_out_idx(uint32_t p, uint32_t row_packs, uint32_t r) {
  const uint32_t row = p / row_packs;
  const uint32_t col = p - row * row_packs;
  return static_cast<size_t>(row * 2u + r) * static_cast<size_t>(row_packs) +
         static_cast<size_t>(col);
}

__device__ __forceinline__ uint32_t pack_4bytes_and_store_local(
    const uint8_t* inp,
    uint8_t* out,
    int64_t base_b,
    int64_t total_bytes,
    int64_t row_bytes,
    int64_t rank) {
  uint32_t word = 0u;
#pragma unroll
  for (int k = 0; k < 4; ++k) {
    const int64_t bi = base_b + k;
    if (bi < total_bytes) {
      const uint8_t val = inp[bi];
      word |= static_cast<uint32_t>(val) << (k * 8);
      const int64_t row = bi / row_bytes;
      const int64_t col = bi - row * row_bytes;
      out[(row * 2 + rank) * row_bytes + col] = val;
    }
  }
  return word;
}

__device__ __forceinline__ void unpack_4bytes_store_peer(
    uint8_t* out,
    uint32_t word,
    int64_t base_b,
    int64_t total_bytes,
    int64_t row_bytes,
    int64_t peer) {
#pragma unroll
  for (int k = 0; k < 4; ++k) {
    const int64_t bi = base_b + k;
    if (bi < total_bytes) {
      const uint8_t val = static_cast<uint8_t>((word >> (k * 8)) & 0xffu);
      const int64_t row = bi / row_bytes;
      const int64_t col = bi - row * row_bytes;
      out[(row * 2 + peer) * row_bytes + col] = val;
    }
  }
}

// ============================================================================
// Kernel 1: 4-Subslot Chunk-Pipelined Bidirectional BF16 AllReduce
//   - Single-chunk fast path (kPipelined=false): 1 push -> sync -> 1 reduce.
//   - Multi-chunk pipelined path (kPipelined=true, even num_chunks >= 4):
//     Splits the existing 2 x 4 MiB IPC slab into 4 x 2 MiB sub-slots
//     (H0_lo, H0_hi in half slot(base_epoch+1); H1_lo, H1_hi in half slot(base_epoch)),
//     overlaps Push(c+2) with Reduce(c) per CTA with strict release/acquire
//     system-scope ordering, and advances call_epoch by num_chunks + ((num_chunks/2)&1)
//     so the epilogue half always matches slot(new_epoch) for 100% compatibility
//     with every 2-slot collective sharing PcieTp2Workspace.
// ============================================================================

template <bool kAligned>
__device__ __forceinline__ void ar_bf16_push_chunk(
    const __nv_bfloat16* inp,
    uint4* p_dst,
    uint32_t in_start,
    uint32_t lane_packs,
    uint32_t full_packs,
    int tail_elems,
    uint32_t tid,
    uint32_t bdim,
    uint32_t stride2) {
  const uint32_t rem = (in_start < full_packs) ? (full_packs - in_start) : 0u;
  const uint32_t count = (rem < lane_packs) ? rem : lane_packs;

  if constexpr (kAligned) {
    const uint4* inp_u4 = reinterpret_cast<const uint4*>(inp) + in_start;
    uint32_t i = tid;
    for (; i + bdim < count; i += stride2) {
      const uint4 v0 = inp_u4[i];
      const uint4 v1 = inp_u4[i + bdim];
      st_wt_u4(p_dst + i, v0);
      st_wt_u4(p_dst + i + bdim, v1);
    }
    for (; i < count; i += bdim) {
      st_wt_u4(p_dst + i, inp_u4[i]);
    }
  } else {
    for (uint32_t i = tid; i < count; i += bdim) {
      st_wt_u4(p_dst + i, load_bf16_u4_unaligned(inp, in_start + i));
    }
  }

  const bool has_tail =
      (tail_elems > 0) && (full_packs >= in_start) && ((full_packs - in_start) < lane_packs);
  if (has_tail && tid == 0u) {
    const __nv_bfloat16* tp = inp + static_cast<size_t>(full_packs) * 8u;
    uint4 tv;
    tv.x = pack_bf16_pair_tail(tp, 0, tail_elems);
    tv.y = pack_bf16_pair_tail(tp, 2, tail_elems);
    tv.z = pack_bf16_pair_tail(tp, 4, tail_elems);
    tv.w = pack_bf16_pair_tail(tp, 6, tail_elems);
    st_wt_u4(p_dst + (full_packs - in_start), tv);
  }
}

template <bool kAligned>
__device__ __forceinline__ void ar_bf16_reduce_chunk(
    const __nv_bfloat16* inp,
    __nv_bfloat16* out,
    const uint4* l_src,
    uint32_t in_start,
    uint32_t lane_packs,
    uint32_t full_packs,
    int tail_elems,
    uint32_t tid,
    uint32_t bdim,
    uint32_t stride2) {
  const uint32_t rem = (in_start < full_packs) ? (full_packs - in_start) : 0u;
  const uint32_t count = (rem < lane_packs) ? rem : lane_packs;

  if constexpr (kAligned) {
    const uint4* inp_u4 = reinterpret_cast<const uint4*>(inp) + in_start;
    uint4* out_u4 = reinterpret_cast<uint4*>(out) + in_start;
    uint32_t i = tid;
    for (; i + bdim < count; i += stride2) {
      const uint4 a0 = inp_u4[i];
      const uint4 a1 = inp_u4[i + bdim];
      const uint4 b0 = ld_cv_u4(l_src + i);
      const uint4 b1 = ld_cv_u4(l_src + i + bdim);
      out_u4[i] = add_bf16_u4(a0, b0);
      out_u4[i + bdim] = add_bf16_u4(a1, b1);
    }
    for (; i < count; i += bdim) {
      const uint4 a = inp_u4[i];
      const uint4 b = ld_cv_u4(l_src + i);
      out_u4[i] = add_bf16_u4(a, b);
    }
  } else {
    for (uint32_t i = tid; i < count; i += bdim) {
      const uint4 a = load_bf16_u4_unaligned(inp, in_start + i);
      const uint4 b = ld_cv_u4(l_src + i);
      store_bf16_u4_unaligned(out, in_start + i, add_bf16_u4(a, b));
    }
  }

  const bool has_tail =
      (tail_elems > 0) && (full_packs >= in_start) && ((full_packs - in_start) < lane_packs);
  if (has_tail && tid == 0u) {
    const uint4 pv = ld_cv_u4(l_src + (full_packs - in_start));
    const __nv_bfloat16* tp = inp + static_cast<size_t>(full_packs) * 8u;
    __nv_bfloat16* op = out + static_cast<size_t>(full_packs) * 8u;
    add_store_bf16_pair_tail(tp, op, pv.x, 0, tail_elems);
    add_store_bf16_pair_tail(tp, op, pv.y, 2, tail_elems);
    add_store_bf16_pair_tail(tp, op, pv.z, 4, tail_elems);
    add_store_bf16_pair_tail(tp, op, pv.w, 6, tail_elems);
  }
}

template <bool kAligned>
__device__ __forceinline__ void ar_bf16_push_and_reduce_interleaved(
    const __nv_bfloat16* inp,
    __nv_bfloat16* out,
    uint4* p_dst_next,
    const uint4* l_src_cur,
    uint32_t in_start_next,
    uint32_t in_start_cur,
    uint32_t lane_packs,
    uint32_t full_packs,
    int tail_elems,
    uint32_t tid,
    uint32_t bdim,
    uint32_t stride2) {
  const uint32_t rem_next = (in_start_next < full_packs) ? (full_packs - in_start_next) : 0u;
  const uint32_t count_next = (rem_next < lane_packs) ? rem_next : lane_packs;
  const uint32_t rem_cur = (in_start_cur < full_packs) ? (full_packs - in_start_cur) : 0u;
  const uint32_t count_cur = (rem_cur < lane_packs) ? rem_cur : lane_packs;
  const uint32_t common = (count_next < count_cur) ? count_next : count_cur;

  if constexpr (kAligned) {
    const uint4* inp_next = reinterpret_cast<const uint4*>(inp) + in_start_next;
    const uint4* inp_cur = reinterpret_cast<const uint4*>(inp) + in_start_cur;
    uint4* out_cur = reinterpret_cast<uint4*>(out) + in_start_cur;

    // Interleave 2x PCIe WT pushes with 2x local HBM reduces (peak 8 live data regs).
    uint32_t i = tid;
    for (; i + bdim < common; i += stride2) {
      const uint4 vp0 = inp_next[i];
      const uint4 vp1 = inp_next[i + bdim];
      st_wt_u4(p_dst_next + i, vp0);
      st_wt_u4(p_dst_next + i + bdim, vp1);
      const uint4 a0 = inp_cur[i];
      const uint4 b0 = ld_cv_u4(l_src_cur + i);
      out_cur[i] = add_bf16_u4(a0, b0);
      const uint4 a1 = inp_cur[i + bdim];
      const uint4 b1 = ld_cv_u4(l_src_cur + i + bdim);
      out_cur[i + bdim] = add_bf16_u4(a1, b1);
    }
    for (; i < common; i += bdim) {
      st_wt_u4(p_dst_next + i, inp_next[i]);
      const uint4 a = inp_cur[i];
      const uint4 b = ld_cv_u4(l_src_cur + i);
      out_cur[i] = add_bf16_u4(a, b);
    }
    for (uint32_t j = i; j < count_next; j += bdim) {
      st_wt_u4(p_dst_next + j, inp_next[j]);
    }
    for (uint32_t j = i; j < count_cur; j += bdim) {
      const uint4 a = inp_cur[j];
      const uint4 b = ld_cv_u4(l_src_cur + j);
      out_cur[j] = add_bf16_u4(a, b);
    }
  } else {
    uint32_t i = tid;
    for (; i < common; i += bdim) {
      st_wt_u4(p_dst_next + i, load_bf16_u4_unaligned(inp, in_start_next + i));
      const uint4 a = load_bf16_u4_unaligned(inp, in_start_cur + i);
      const uint4 b = ld_cv_u4(l_src_cur + i);
      store_bf16_u4_unaligned(out, in_start_cur + i, add_bf16_u4(a, b));
    }
    for (uint32_t j = i; j < count_next; j += bdim) {
      st_wt_u4(p_dst_next + j, load_bf16_u4_unaligned(inp, in_start_next + j));
    }
    for (uint32_t j = i; j < count_cur; j += bdim) {
      const uint4 a = load_bf16_u4_unaligned(inp, in_start_cur + j);
      const uint4 b = ld_cv_u4(l_src_cur + j);
      store_bf16_u4_unaligned(out, in_start_cur + j, add_bf16_u4(a, b));
    }
  }

  if (tail_elems > 0 && tid == 0u) {
    if ((full_packs >= in_start_next) && ((full_packs - in_start_next) < lane_packs)) {
      const __nv_bfloat16* tp = inp + static_cast<size_t>(full_packs) * 8u;
      uint4 tv;
      tv.x = pack_bf16_pair_tail(tp, 0, tail_elems);
      tv.y = pack_bf16_pair_tail(tp, 2, tail_elems);
      tv.z = pack_bf16_pair_tail(tp, 4, tail_elems);
      tv.w = pack_bf16_pair_tail(tp, 6, tail_elems);
      st_wt_u4(p_dst_next + (full_packs - in_start_next), tv);
    }
    if ((full_packs >= in_start_cur) && ((full_packs - in_start_cur) < lane_packs)) {
      const uint4 pv = ld_cv_u4(l_src_cur + (full_packs - in_start_cur));
      const __nv_bfloat16* tp = inp + static_cast<size_t>(full_packs) * 8u;
      __nv_bfloat16* op = out + static_cast<size_t>(full_packs) * 8u;
      add_store_bf16_pair_tail(tp, op, pv.x, 0, tail_elems);
      add_store_bf16_pair_tail(tp, op, pv.y, 2, tail_elems);
      add_store_bf16_pair_tail(tp, op, pv.z, 4, tail_elems);
      add_store_bf16_pair_tail(tp, op, pv.w, 6, tail_elems);
    }
  }
}

template <bool kAligned, bool kUsePdl, bool kPipelined, bool kPreStagedPeer = false>
__global__ __launch_bounds__(512, 2) void tp2_bulk_all_reduce_bf16_kernel(
    const __nv_bfloat16* inp,
    __nv_bfloat16* out,
    uint4* __restrict__ local_buf,
    uint4* __restrict__ peer_buf,
    uint8_t* __restrict__ local_flags,
    uint8_t* __restrict__ peer_flags,
    uint64_t* __restrict__ call_epoch_ptr,
    uint32_t* __restrict__ cta_done_ptr,
    uint32_t slot_stride_packs,
    uint32_t full_packs,
    int tail_elems,
    uint32_t lane_packs,
    int num_chunks) {
  static_assert(!(kPipelined && kPreStagedPeer), "pre_staged_peer requires single-chunk path");
  // Pre-compute CTA/flag coordinates before PDL wait so setup overlaps with
  // the predecessor kernel's epilogue drain.
  const uint32_t bid = static_cast<uint32_t>(blockIdx.x);
  const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
  const uint32_t bdim = static_cast<uint32_t>(blockDim.x);
  const uint32_t gdim = static_cast<uint32_t>(gridDim.x);

  // When kPreStagedPeer == true, caller passes local_pre_staged_epoch() via local_flags.
  uint64_t* const local_flag = kPreStagedPeer
      ? reinterpret_cast<uint64_t*>(local_flags)
      : flag_ptr_for_cta(local_flags, static_cast<int>(bid));
  uint64_t* const peer_flag = kPreStagedPeer
      ? nullptr
      : flag_ptr_for_cta(peer_flags, static_cast<int>(bid));

  const uint32_t chunk_packs = gdim * lane_packs;
  const uint32_t lane_slot_base = bid * lane_packs;
  const uint32_t stride2 = bdim * 2u;

#if __CUDA_ARCH__ >= 900
  if constexpr (kUsePdl) {
    asm volatile("griddepcontrol.wait;");
  }
#endif

  __shared__ uint64_t s_base_epoch;
  if (tid == 0u) {
    s_base_epoch = ld_cg_u64(call_epoch_ptr);
  }
  __syncthreads();
  const uint64_t base_epoch = s_base_epoch;

  uint64_t epoch_advance = static_cast<uint64_t>(num_chunks);

  if constexpr (kPreStagedPeer) {
    // Producer epilogue already wrote peer_buf[slot(base_epoch)], updated call_epoch
    // to base_epoch, and published peer_pre_staged_epoch = base_epoch.
    const uint64_t e = base_epoch;
    const size_t slot_off =
        (e & 1ull) ? static_cast<size_t>(slot_stride_packs) : static_cast<size_t>(0);
    const uint4* const l_src = local_buf + slot_off + lane_slot_base;
    if (tid == 0u) {
      while (ld_acq_sys_u64(local_flag) < e) {
        // Spin on local coherent pre-staged epoch; zero PCIe read traffic.
      }
    }
    __syncthreads();
    ar_bf16_reduce_chunk<kAligned>(
        inp, out, l_src, lane_slot_base, lane_packs, full_packs, tail_elems, tid, bdim, stride2);
  } else if constexpr (!kPipelined) {
    for (int c = 0; c < num_chunks; ++c) {
      const uint64_t e = base_epoch + 1ull + static_cast<uint64_t>(c);
      const size_t slot_off =
          (e & 1ull) ? static_cast<size_t>(slot_stride_packs) : static_cast<size_t>(0);
      uint4* const p_dst = peer_buf + slot_off + lane_slot_base;
      const uint4* const l_src = local_buf + slot_off + lane_slot_base;
      const uint32_t in_start = static_cast<uint32_t>(c) * chunk_packs + lane_slot_base;

      ar_bf16_push_chunk<kAligned>(
          inp, p_dst, in_start, lane_packs, full_packs, tail_elems, tid, bdim, stride2);

      // Per-CTA system-scope release/acquire barrier (no cross-CTA sync needed).
      __syncthreads();
      if (tid == 0u) {
        st_rel_sys_u64(peer_flag, e);
        while (ld_acq_sys_u64(local_flag) < e) {
          // Spin on local coherent flag; zero PCIe read traffic.
        }
      }
      __syncthreads();

      ar_bf16_reduce_chunk<kAligned>(
          inp, out, l_src, in_start, lane_packs, full_packs, tail_elems, tid, bdim, stride2);
    }
  } else {
    // 4-subslot pipelined path (num_chunks = 2k >= 4):
    //   H0 = slot(base_epoch + 1) is guaranteed free at kernel entry (sub-slots 0, 1).
    //   H1 = slot(base_epoch) is free once peer signals base_epoch + 1 (sub-slots 2, 3).
    const uint32_t half_slot_packs = slot_stride_packs >> 1;
    const uint32_t base_half = static_cast<uint32_t>((base_epoch + 1ull) & 1ull);
    auto subslot_off = [&](int chunk_idx) -> size_t {
      const uint32_t cu = static_cast<uint32_t>(chunk_idx);
      const uint32_t half_sel = base_half ^ ((cu >> 1) & 1u);
      const uint32_t sub_sel = cu & 1u;
      return static_cast<size_t>(half_sel) * static_cast<size_t>(slot_stride_packs) +
             static_cast<size_t>(sub_sel) * static_cast<size_t>(half_slot_packs);
    };

    // Prologue: push sub-chunks 0 and 1 back-to-back into free half H0 (no stall between 0 and 1).
    ar_bf16_push_chunk<kAligned>(
        inp,
        peer_buf + subslot_off(0) + lane_slot_base,
        lane_slot_base,
        lane_packs,
        full_packs,
        tail_elems,
        tid,
        bdim,
        stride2);
    __syncthreads();
    if (tid == 0u) {
      st_rel_sys_u64(peer_flag, base_epoch + 1ull);
    }

    ar_bf16_push_chunk<kAligned>(
        inp,
        peer_buf + subslot_off(1) + lane_slot_base,
        chunk_packs + lane_slot_base,
        lane_packs,
        full_packs,
        tail_elems,
        tid,
        bdim,
        stride2);
    __syncthreads();
    if (tid == 0u) {
      st_rel_sys_u64(peer_flag, base_epoch + 2ull);
      while (ld_acq_sys_u64(local_flag) < base_epoch + 1ull) {
        // Wait for peer's chunk 0 (usually already landed during our chunk 1 push).
      }
    }
    __syncthreads();

    // Steady-state pipelined loop: overlap Push(c + 2) with Reduce(c).
    for (int c = 0; c < num_chunks - 2; ++c) {
      const int next = c + 2;
      const uint32_t in_start_next = static_cast<uint32_t>(next) * chunk_packs + lane_slot_base;
      const uint32_t in_start_cur = static_cast<uint32_t>(c) * chunk_packs + lane_slot_base;
      ar_bf16_push_and_reduce_interleaved<kAligned>(
          inp,
          out,
          peer_buf + subslot_off(next) + lane_slot_base,
          local_buf + subslot_off(c) + lane_slot_base,
          in_start_next,
          in_start_cur,
          lane_packs,
          full_packs,
          tail_elems,
          tid,
          bdim,
          stride2);
      __syncthreads();
      if (tid == 0u) {
        st_rel_sys_u64(peer_flag, base_epoch + 1ull + static_cast<uint64_t>(next));
        const uint64_t wait_e = base_epoch + 1ull + static_cast<uint64_t>(c + 1);
        while (ld_acq_sys_u64(local_flag) < wait_e) {
          // Wait for peer's chunk c+1 (also confirms peer finished reading subslot(c+3) if c>=1).
        }
      }
      __syncthreads();
    }

    // Epilogue: reduce final two sub-chunks (both reside in the same 4 MiB half).
    const int c_penult = num_chunks - 2;
    ar_bf16_reduce_chunk<kAligned>(
        inp,
        out,
        local_buf + subslot_off(c_penult) + lane_slot_base,
        static_cast<uint32_t>(c_penult) * chunk_packs + lane_slot_base,
        lane_packs,
        full_packs,
        tail_elems,
        tid,
        bdim,
        stride2);

    if (tid == 0u) {
      const uint64_t wait_last = base_epoch + static_cast<uint64_t>(num_chunks);
      while (ld_acq_sys_u64(local_flag) < wait_last) {
        // Wait for peer's final sub-chunk.
      }
    }
    __syncthreads();

    const int c_last = num_chunks - 1;
    ar_bf16_reduce_chunk<kAligned>(
        inp,
        out,
        local_buf + subslot_off(c_last) + lane_slot_base,
        static_cast<uint32_t>(c_last) * chunk_packs + lane_slot_base,
        lane_packs,
        full_packs,
        tail_elems,
        tid,
        bdim,
        stride2);

    // Match new_epoch parity to the epilogue half so the next collective pushes to
    // the already-drained opposite half.
    epoch_advance = static_cast<uint64_t>(num_chunks) +
                    static_cast<uint64_t>((num_chunks >> 1) & 1);
  }

  // Advance device-side monotonic epoch once all CTAs have finished reading call_epoch
  // and completed all chunks (skipped when kPreStagedPeer == true; producer already bumped it).
  if constexpr (!kPreStagedPeer) {
    __syncthreads();
    if (tid == 0u) {
      const unsigned int prev = atomicAdd(cta_done_ptr, 1u);
      if (prev == gdim - 1u) {
        st_cg_u32(cta_done_ptr, 0u);
        st_cg_u64(call_epoch_ptr, base_epoch + epoch_advance);
        __threadfence();
      }
    }
  }

#if __CUDA_ARCH__ >= 900
  if constexpr (kUsePdl) {
    __syncthreads();
    asm volatile("griddepcontrol.launch_dependents;");
  }
#endif
}

// ============================================================================
// Kernel 1a-exp12: 100% Bit-Exact 12-Bit BF16 Exponent-Packed Bulk AllReduce
//   Zero-CTA-barrier, 8 independent warp-owned streams per CTA (threads = 256):
//     - 1 warp (32 lanes) encodes 1 group of 64 contiguous BF16s (128 B raw,
//       1 uint32_t pair = 2 BF16s per lane):
//       * tag in [0, 254]: packed (base_exp = tag), 6 x uint4 (96 B, -25.0% data!)
//         code12 = (sign << 11) | (d_exp << 7) | mant
//         d_exp == 15 -> exact signed zero (+0.0 or -0.0, mant == 0).
//         d_exp in [0, 14] -> exact (sign, base_exp + d_exp, mant), incl. subnormals.
//       * tag == 0xff: raw fallback (any Inf/NaN or e_max - e_min > 14), 8 x uint4 (128 B).
//     - Header: 1 byte/group (16 groups = 1024 BF16s per 16B uint4 header pack,
//       buffered in registers on lane 0; wire ratio 97/128 = 0.7578, -24.2% PCIe bytes).
//     - Warp-private SMEM s_w[8][8] (1 KiB total): ZERO __syncthreads() in Push/Reduce
//       loops (only __syncwarp()), 100% coalesced 128B HBM uint32_t load/store on aligned
//       fast path, 100% bit-exact IEEE BF16 __hadd2 parity with bf16 AllReduce.
// ============================================================================

__device__ __forceinline__ void exp12_hdr_or_byte(
    uint4& hdr, uint32_t slot16, uint32_t tag_u8) {
  const uint32_t sh = (slot16 & 3u) * 8u;
  if (slot16 < 4u) {
    hdr.x |= (tag_u8 << sh);
  } else if (slot16 < 8u) {
    hdr.y |= (tag_u8 << sh);
  } else if (slot16 < 12u) {
    hdr.z |= (tag_u8 << sh);
  } else {
    hdr.w |= (tag_u8 << sh);
  }
}

__device__ __forceinline__ uint32_t exp12_hdr_get_byte(uint4 hdr, uint32_t slot16) {
  const uint32_t w = (slot16 < 4u)
      ? hdr.x
      : ((slot16 < 8u) ? hdr.y : ((slot16 < 12u) ? hdr.z : hdr.w));
  return (w >> ((slot16 & 3u) * 8u)) & 0xffu;
}

template <bool kAligned>
__device__ __forceinline__ void exp12_push_one_group(
    const uint32_t* inp_u32,
    const uint16_t* inp_u16,
    int64_t numel,
    uint32_t full_groups,
    uint32_t g_global,
    uint32_t idx,
    uint32_t n_active,
    uint4* p_dst_hdr_w,
    uint4* p_dst_data_w,
    uint32_t& cur_out_packs,
    uint4& hdr_out,
    uint32_t lane,
    uint4* sw_u4) {
  uint32_t p;
  if constexpr (kAligned) {
    if (g_global < full_groups) {
      p = inp_u32[static_cast<size_t>(g_global) * 32u + static_cast<size_t>(lane)];
    } else {
      const int64_t e0 =
          static_cast<int64_t>(g_global) * 64ll + static_cast<int64_t>(lane * 2u);
      const uint32_t lo = (e0 < numel) ? static_cast<uint32_t>(inp_u16[e0]) : 0u;
      const uint32_t hi = (e0 + 1ll < numel) ? static_cast<uint32_t>(inp_u16[e0 + 1ll]) : 0u;
      p = lo | (hi << 16);
    }
  } else {
    const int64_t e0 =
        static_cast<int64_t>(g_global) * 64ll + static_cast<int64_t>(lane * 2u);
    const uint32_t lo = (e0 < numel) ? static_cast<uint32_t>(inp_u16[e0]) : 0u;
    const uint32_t hi = (e0 + 1ll < numel) ? static_cast<uint32_t>(inp_u16[e0 + 1ll]) : 0u;
    p = lo | (hi << 16);
  }

  const uint32_t u0 = p & 0xffffu;
  const uint32_t u1 = p >> 16;
  const uint32_t s0 = (u0 >> 15) & 1u;
  const uint32_t e0 = (u0 >> 7) & 0xffu;
  const uint32_t m0 = u0 & 0x7fu;
  const uint32_t s1 = (u1 >> 15) & 1u;
  const uint32_t e1 = (u1 >> 7) & 0xffu;
  const uint32_t m1 = u1 & 0x7fu;

  const bool z0 = ((u0 & 0x7fffu) == 0u);
  const bool z1 = ((u1 & 0x7fffu) == 0u);
  const uint32_t min_lane =
      ((z0 ? 255u : e0) < (z1 ? 255u : e1)) ? (z0 ? 255u : e0) : (z1 ? 255u : e1);
  const uint32_t max_lane =
      ((z0 ? 0u : e0) > (z1 ? 0u : e1)) ? (z0 ? 0u : e0) : (z1 ? 0u : e1);

  const uint32_t e_min = __reduce_min_sync(0xffffffffu, min_lane);
  const uint32_t e_max = __reduce_max_sync(0xffffffffu, max_lane);
  const bool any_nonfin = (__any_sync(0xffffffffu, (e0 == 0xffu) || (e1 == 0xffu)) != 0);
  const bool all_zero = (__all_sync(0xffffffffu, z0 && z1) != 0);

  const bool can_pack = (!any_nonfin) && (all_zero || ((e_max - e_min) <= 14u));
  const uint32_t base_exp = all_zero ? 0u : e_min;
  const uint32_t tag_u8 = can_pack ? base_exp : 0xffu;

  uint32_t* const sw = reinterpret_cast<uint32_t*>(sw_u4);
  if (can_pack) {
    const uint32_t d0 = z0 ? 15u : (e0 - base_exp);
    const uint32_t d1 = z1 ? 15u : (e1 - base_exp);
    const uint32_t c0 = (s0 << 11) | (d0 << 7) | m0;
    const uint32_t c1 = (s1 << 11) | (d1 << 7) | m1;
    const uint32_t n_c0 = __shfl_down_sync(0xffffffffu, c0, 1);
    const uint32_t n_c1 = __shfl_down_sync(0xffffffffu, c1, 1);
    const uint32_t q = lane >> 2u;
    const uint32_t r = lane & 3u;
    if (r == 0u) {
      sw[q * 3u + 0u] = c0 | (c1 << 12) | ((n_c0 & 0xffu) << 24);
    } else if (r == 1u) {
      sw[q * 3u + 1u] = (c0 >> 8) | (c1 << 4) | (n_c0 << 16) | ((n_c1 & 0xfu) << 28);
    } else if (r == 2u) {
      sw[q * 3u + 2u] = (c1 >> 4) | (n_c0 << 8) | (n_c1 << 20);
    }
    __syncwarp();
    if (lane < 6u) {
      st_wt_u4(p_dst_data_w + cur_out_packs + lane, sw_u4[lane]);
    }
    cur_out_packs += 6u;
  } else {
    sw[lane] = p;
    __syncwarp();
    if (lane < 8u) {
      st_wt_u4(p_dst_data_w + cur_out_packs + lane, sw_u4[lane]);
    }
    cur_out_packs += 8u;
  }
  __syncwarp();

  if (lane == 0u) {
    const uint32_t s16 = idx & 15u;
    if (s16 == 0u) hdr_out = make_uint4(0u, 0u, 0u, 0u);
    exp12_hdr_or_byte(hdr_out, s16, tag_u8);
    if (s16 == 15u || idx == (n_active - 1u)) {
      st_wt_u4(p_dst_hdr_w + (idx >> 4u), hdr_out);
    }
  }
}

template <bool kAligned>
__device__ __forceinline__ void exp12_reduce_one_group(
    const __nv_bfloat16* inp,
    __nv_bfloat16* out,
    const uint32_t* inp_u32,
    uint32_t* out_u32,
    int64_t numel,
    uint32_t full_groups,
    uint32_t g_global,
    uint32_t idx,
    const uint4* l_src_hdr_w,
    const uint4* l_src_data_w,
    uint32_t& cur_in_packs,
    uint4& hdr_in,
    uint32_t lane,
    uint4* sw_u4) {
  const uint32_t s16 = idx & 15u;
  uint32_t tag_u = 0u;
  if (lane == 0u) {
    if (s16 == 0u) {
      hdr_in = ld_cv_u4(l_src_hdr_w + (idx >> 4u));
    }
    tag_u = exp12_hdr_get_byte(hdr_in, s16);
  }
  tag_u = __shfl_sync(0xffffffffu, tag_u, 0);

  const uint32_t packs = (tag_u == 0xffu) ? 8u : 6u;
  if (lane < packs) {
    sw_u4[lane] = ld_cv_u4(l_src_data_w + cur_in_packs + lane);
  }
  cur_in_packs += packs;
  __syncwarp();

  const uint32_t* const sw = reinterpret_cast<const uint32_t*>(sw_u4);
  uint32_t peer_pair;
  if (tag_u == 0xffu) {
    peer_pair = sw[lane];
  } else {
    const uint32_t q = lane >> 2u;
    const uint32_t r = lane & 3u;
    const uint32_t* const qw = sw + q * 3u;
    uint32_t c0, c1;
    if (r == 0u) {
      c0 = qw[0] & 0xfffu;
      c1 = (qw[0] >> 12) & 0xfffu;
    } else if (r == 1u) {
      c0 = ((qw[0] >> 24) & 0xffu) | ((qw[1] & 0xfu) << 8);
      c1 = (qw[1] >> 4) & 0xfffu;
    } else if (r == 2u) {
      c0 = (qw[1] >> 16) & 0xfffu;
      c1 = ((qw[1] >> 28) & 0xfu) | ((qw[2] & 0xffu) << 4);
    } else {
      c0 = (qw[2] >> 8) & 0xfffu;
      c1 = (qw[2] >> 20) & 0xfffu;
    }
    auto dec12 = [&](uint32_t c) -> uint32_t {
      const uint32_t s = (c >> 11) & 1u;
      const uint32_t d = (c >> 7) & 0xfu;
      const uint32_t m = c & 0x7fu;
      return (d == 15u) ? (s << 15) : ((s << 15) | ((tag_u + d) << 7) | m);
    };
    peer_pair = dec12(c0) | (dec12(c1) << 16);
  }
  __syncwarp();

  if constexpr (kAligned) {
    if (g_global < full_groups) {
      const size_t idx32 = static_cast<size_t>(g_global) * 32u + static_cast<size_t>(lane);
      out_u32[idx32] = add_bf16x2_u32(inp_u32[idx32], peer_pair);
    } else {
      const int64_t e0 =
          static_cast<int64_t>(g_global) * 64ll + static_cast<int64_t>(lane * 2u);
      if (e0 < numel) {
        const uint16_t pb0 = static_cast<uint16_t>(peer_pair & 0xffffu);
        __nv_bfloat16 h;
        memcpy(&h, &pb0, sizeof(uint16_t));
        out[e0] = __hadd(inp[e0], h);
      }
      if (e0 + 1ll < numel) {
        const uint16_t pb1 = static_cast<uint16_t>(peer_pair >> 16);
        __nv_bfloat16 h;
        memcpy(&h, &pb1, sizeof(uint16_t));
        out[e0 + 1ll] = __hadd(inp[e0 + 1ll], h);
      }
    }
  } else {
    const int64_t e0 =
        static_cast<int64_t>(g_global) * 64ll + static_cast<int64_t>(lane * 2u);
    if (e0 < numel) {
      const uint16_t pb0 = static_cast<uint16_t>(peer_pair & 0xffffu);
      __nv_bfloat16 h;
      memcpy(&h, &pb0, sizeof(uint16_t));
      out[e0] = __hadd(inp[e0], h);
    }
    if (e0 + 1ll < numel) {
      const uint16_t pb1 = static_cast<uint16_t>(peer_pair >> 16);
      __nv_bfloat16 h;
      memcpy(&h, &pb1, sizeof(uint16_t));
      out[e0 + 1ll] = __hadd(inp[e0 + 1ll], h);
    }
  }
}

template <bool kAligned>
__device__ __forceinline__ void exp12_push_warp_chunk(
    const uint32_t* inp_u32,
    const uint16_t* inp_u16,
    int64_t numel,
    uint32_t full_groups,
    uint4* p_dst_hdr_w,
    uint32_t warp_grp_start,
    uint32_t warp_groups,
    uint32_t warp_hdr_packs,
    uint32_t total_groups,
    uint32_t lane,
    uint4* sw_u4) {
  if (warp_grp_start >= total_groups) return;
  const uint32_t rem = total_groups - warp_grp_start;
  const uint32_t n_active = (rem < warp_groups) ? rem : warp_groups;
  uint4* const p_dst_data_w = p_dst_hdr_w + warp_hdr_packs;
  uint32_t cur_out_packs = 0u;
  uint4 hdr_out = make_uint4(0u, 0u, 0u, 0u);
  for (uint32_t idx = 0u; idx < n_active; ++idx) {
    exp12_push_one_group<kAligned>(
        inp_u32, inp_u16, numel, full_groups, warp_grp_start + idx, idx, n_active,
        p_dst_hdr_w, p_dst_data_w, cur_out_packs, hdr_out, lane, sw_u4);
  }
}

template <bool kAligned>
__device__ __forceinline__ void exp12_reduce_warp_chunk(
    const __nv_bfloat16* inp,
    __nv_bfloat16* out,
    const uint32_t* inp_u32,
    uint32_t* out_u32,
    int64_t numel,
    uint32_t full_groups,
    const uint4* l_src_hdr_w,
    uint32_t warp_grp_start,
    uint32_t warp_groups,
    uint32_t warp_hdr_packs,
    uint32_t total_groups,
    uint32_t lane,
    uint4* sw_u4) {
  if (warp_grp_start >= total_groups) return;
  const uint32_t rem = total_groups - warp_grp_start;
  const uint32_t n_active = (rem < warp_groups) ? rem : warp_groups;
  const uint4* const l_src_data_w = l_src_hdr_w + warp_hdr_packs;
  uint32_t cur_in_packs = 0u;
  uint4 hdr_in = make_uint4(0u, 0u, 0u, 0u);
  for (uint32_t idx = 0u; idx < n_active; ++idx) {
    exp12_reduce_one_group<kAligned>(
        inp, out, inp_u32, out_u32, numel, full_groups, warp_grp_start + idx, idx,
        l_src_hdr_w, l_src_data_w, cur_in_packs, hdr_in, lane, sw_u4);
  }
}

template <bool kAligned, bool kUsePdl, bool kPipelined>
__global__ __launch_bounds__(256, 2) void tp2_bulk_all_reduce_bf16_exp12_kernel(
    const __nv_bfloat16* inp,
    __nv_bfloat16* out,
    uint4* __restrict__ local_buf,
    uint4* __restrict__ peer_buf,
    uint8_t* __restrict__ local_flags,
    uint8_t* __restrict__ peer_flags,
    uint64_t* __restrict__ call_epoch_ptr,
    uint32_t* __restrict__ cta_done_ptr,
    uint32_t slot_stride_packs,
    int64_t numel,
    uint32_t full_groups,
    uint32_t total_groups,
    uint32_t warp_groups,
    uint32_t warp_hdr_packs,
    uint32_t warp_slot_packs,
    int num_chunks) {
  const uint32_t bid = static_cast<uint32_t>(blockIdx.x);
  const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
  const uint32_t warp = tid >> 5u;
  const uint32_t lane = tid & 31u;
  const uint32_t gdim = static_cast<uint32_t>(gridDim.x);
  const uint32_t gwarp = bid * 8u + warp;

  uint64_t* const local_flag = flag_ptr_for_cta(local_flags, static_cast<int>(bid));
  uint64_t* const peer_flag = flag_ptr_for_cta(peer_flags, static_cast<int>(bid));
  const uint16_t* const inp_u16 = reinterpret_cast<const uint16_t*>(inp);
  const uint32_t* const inp_u32 = reinterpret_cast<const uint32_t*>(inp);
  uint32_t* const out_u32 = reinterpret_cast<uint32_t*>(out);

  const uint32_t chunk_groups = gdim * 8u * warp_groups;
  const uint32_t warp_grp_base = gwarp * warp_groups;
  const size_t warp_slot_base =
      static_cast<size_t>(gwarp) * static_cast<size_t>(warp_slot_packs);

#if __CUDA_ARCH__ >= 900
  if constexpr (kUsePdl) {
    asm volatile("griddepcontrol.wait;");
  }
#endif

  __shared__ uint64_t s_base_epoch;
  __shared__ uint4 s_w[8][8];  // 1 KiB warp-private scratch; ZERO CTA barriers inside loops!
  uint4* const sw_u4 = s_w[warp];

  if (tid == 0u) {
    s_base_epoch = ld_cg_u64(call_epoch_ptr);
  }
  __syncthreads();
  const uint64_t base_epoch = s_base_epoch;

  uint64_t epoch_advance = static_cast<uint64_t>(num_chunks);

  if constexpr (!kPipelined) {
    for (int c = 0; c < num_chunks; ++c) {
      const uint64_t e = base_epoch + 1ull + static_cast<uint64_t>(c);
      const size_t slot_off =
          (e & 1ull) ? static_cast<size_t>(slot_stride_packs) : static_cast<size_t>(0);
      uint4* const p_dst_w = peer_buf + slot_off + warp_slot_base;
      const uint4* const l_src_w = local_buf + slot_off + warp_slot_base;
      const uint32_t warp_grp_start = static_cast<uint32_t>(c) * chunk_groups + warp_grp_base;

      exp12_push_warp_chunk<kAligned>(
          inp_u32, inp_u16, numel, full_groups, p_dst_w,
          warp_grp_start, warp_groups, warp_hdr_packs, total_groups, lane, sw_u4);

      __syncthreads();
      if (tid == 0u) {
        st_rel_sys_u64(peer_flag, e);
        while (ld_acq_sys_u64(local_flag) < e) {
          // spin on local coherent flag
        }
      }
      __syncthreads();

      exp12_reduce_warp_chunk<kAligned>(
          inp, out, inp_u32, out_u32, numel, full_groups, l_src_w,
          warp_grp_start, warp_groups, warp_hdr_packs, total_groups, lane, sw_u4);
    }
  } else {
    // 4-subslot pipelined path (num_chunks = 2k >= 4): identical half-slab & epoch
    // advance contract as tp2_bulk_all_reduce_bf16_kernel<..., true>.
    const uint32_t half_slot_packs = slot_stride_packs >> 1;
    const uint32_t base_half = static_cast<uint32_t>((base_epoch + 1ull) & 1ull);
    auto subslot_off = [&](int chunk_idx) -> size_t {
      const uint32_t cu = static_cast<uint32_t>(chunk_idx);
      const uint32_t half_sel = base_half ^ ((cu >> 1) & 1u);
      const uint32_t sub_sel = cu & 1u;
      return static_cast<size_t>(half_sel) * static_cast<size_t>(slot_stride_packs) +
             static_cast<size_t>(sub_sel) * static_cast<size_t>(half_slot_packs);
    };

    // Prologue: push sub-chunks 0 and 1 back-to-back into free half H0.
    exp12_push_warp_chunk<kAligned>(
        inp_u32, inp_u16, numel, full_groups,
        peer_buf + subslot_off(0) + warp_slot_base,
        warp_grp_base, warp_groups, warp_hdr_packs, total_groups, lane, sw_u4);
    __syncthreads();
    if (tid == 0u) {
      st_rel_sys_u64(peer_flag, base_epoch + 1ull);
    }

    exp12_push_warp_chunk<kAligned>(
        inp_u32, inp_u16, numel, full_groups,
        peer_buf + subslot_off(1) + warp_slot_base,
        chunk_groups + warp_grp_base, warp_groups, warp_hdr_packs, total_groups, lane, sw_u4);
    __syncthreads();
    if (tid == 0u) {
      st_rel_sys_u64(peer_flag, base_epoch + 2ull);
      while (ld_acq_sys_u64(local_flag) < base_epoch + 1ull) {
        // Wait for peer's chunk 0.
      }
    }
    __syncthreads();

    // Steady-state pipelined loop: zero CTA barriers inside the per-warp group loop!
    for (int c = 0; c < num_chunks - 2; ++c) {
      const int next = c + 2;
      const uint32_t grp_next = static_cast<uint32_t>(next) * chunk_groups + warp_grp_base;
      const uint32_t grp_cur = static_cast<uint32_t>(c) * chunk_groups + warp_grp_base;
      const uint32_t n_next =
          (grp_next < total_groups)
              ? (((total_groups - grp_next) < warp_groups) ? (total_groups - grp_next) : warp_groups)
              : 0u;
      const uint32_t n_cur =
          (grp_cur < total_groups)
              ? (((total_groups - grp_cur) < warp_groups) ? (total_groups - grp_cur) : warp_groups)
              : 0u;
      const uint32_t n_max = (n_next > n_cur) ? n_next : n_cur;

      uint4* const p_dst_hdr_w = peer_buf + subslot_off(next) + warp_slot_base;
      uint4* const p_dst_data_w = p_dst_hdr_w + warp_hdr_packs;
      const uint4* const l_src_hdr_w = local_buf + subslot_off(c) + warp_slot_base;
      const uint4* const l_src_data_w = l_src_hdr_w + warp_hdr_packs;

      uint32_t cur_out_packs = 0u;
      uint32_t cur_in_packs = 0u;
      uint4 hdr_out = make_uint4(0u, 0u, 0u, 0u);
      uint4 hdr_in = make_uint4(0u, 0u, 0u, 0u);

      for (uint32_t idx = 0u; idx < n_max; ++idx) {
        if (idx < n_next) {
          exp12_push_one_group<kAligned>(
              inp_u32, inp_u16, numel, full_groups, grp_next + idx, idx, n_next,
              p_dst_hdr_w, p_dst_data_w, cur_out_packs, hdr_out, lane, sw_u4);
        }
        if (idx < n_cur) {
          exp12_reduce_one_group<kAligned>(
              inp, out, inp_u32, out_u32, numel, full_groups, grp_cur + idx, idx,
              l_src_hdr_w, l_src_data_w, cur_in_packs, hdr_in, lane, sw_u4);
        }
      }

      __syncthreads();
      if (tid == 0u) {
        st_rel_sys_u64(peer_flag, base_epoch + 1ull + static_cast<uint64_t>(next));
        const uint64_t wait_e = base_epoch + 1ull + static_cast<uint64_t>(c + 1);
        while (ld_acq_sys_u64(local_flag) < wait_e) {
          // Wait for peer's chunk c+1.
        }
      }
      __syncthreads();
    }

    // Epilogue: reduce final two sub-chunks (both live in the same 4 MiB half).
    const int c_penult = num_chunks - 2;
    exp12_reduce_warp_chunk<kAligned>(
        inp, out, inp_u32, out_u32, numel, full_groups,
        local_buf + subslot_off(c_penult) + warp_slot_base,
        static_cast<uint32_t>(c_penult) * chunk_groups + warp_grp_base,
        warp_groups, warp_hdr_packs, total_groups, lane, sw_u4);

    if (tid == 0u) {
      const uint64_t wait_last = base_epoch + static_cast<uint64_t>(num_chunks);
      while (ld_acq_sys_u64(local_flag) < wait_last) {
        // Wait for peer's final sub-chunk.
      }
    }
    __syncthreads();

    const int c_last = num_chunks - 1;
    exp12_reduce_warp_chunk<kAligned>(
        inp, out, inp_u32, out_u32, numel, full_groups,
        local_buf + subslot_off(c_last) + warp_slot_base,
        static_cast<uint32_t>(c_last) * chunk_groups + warp_grp_base,
        warp_groups, warp_hdr_packs, total_groups, lane, sw_u4);

    epoch_advance = static_cast<uint64_t>(num_chunks) +
                    static_cast<uint64_t>((num_chunks >> 1) & 1);
  }

  __syncthreads();
  if (tid == 0u) {
    const unsigned int prev = atomicAdd(cta_done_ptr, 1u);
    if (prev == gdim - 1u) {
      st_cg_u32(cta_done_ptr, 0u);
      st_cg_u64(call_epoch_ptr, base_epoch + epoch_advance);
      __threadfence();
    }
  }

#if __CUDA_ARCH__ >= 900
  if constexpr (kUsePdl) {
    __syncthreads();
    asm volatile("griddepcontrol.launch_dependents;");
  }
#endif
}

// ============================================================================
// Kernel 1b: Per-Row Symmetric INT8 Compressed TP=2 Bulk AllReduce
//   Wire format per row (16B-aligned, 1 + H/16 uint4 packs):
//     pack 0:            { float_bits(scale), flags (0=finite, 1=has_nonfin), 0, 0 }
//     packs 1 .. H/16:   16 signed int8_t per uint4
//       flags == 0: symmetric [-127, 127], scale = amax / 127.0f (0 if amax < 1e-35f)
//       flags == 1: finite in [-126, 126] (scale = finite_amax / 126.0f),
//                   +127 = +Inf, -127 = -Inf, -128 = qNaN
//   2x fewer PCIe bytes (6.32 MB vs 12.58 MB at [2048, 3072]), chunk-pipelined
//   across the same 4-subslot 8 MiB IPC slab (0 extra VRAM, 0 register spills).
// ============================================================================

__device__ __forceinline__ void scan_bf16x2_amax_nf(
    uint32_t pair_u32, float& amax, uint32_t& nonfin) {
  __nv_bfloat162 h;
  memcpy(&h, &pair_u32, sizeof(uint32_t));
  const float2 f = __bfloat1622float2(h);
  if (isfinite(f.x)) {
    amax = fmaxf(amax, fabsf(f.x));
  } else {
    nonfin = 1u;
  }
  if (isfinite(f.y)) {
    amax = fmaxf(amax, fabsf(f.y));
  } else {
    nonfin = 1u;
  }
}

__device__ __forceinline__ void scan_bf16_u4_amax_nf(
    uint4 v, float& amax, uint32_t& nonfin) {
  scan_bf16x2_amax_nf(v.x, amax, nonfin);
  scan_bf16x2_amax_nf(v.y, amax, nonfin);
  scan_bf16x2_amax_nf(v.z, amax, nonfin);
  scan_bf16x2_amax_nf(v.w, amax, nonfin);
}

__device__ __forceinline__ void cta_reduce_amax_nonfin(
    float local_amax,
    uint32_t local_nf,
    uint32_t tid,
    uint32_t bdim,
    float* s_warp_max,
    uint32_t* s_warp_nf,
    float& out_amax,
    uint32_t& out_nf) {
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    local_amax = fmaxf(local_amax, __shfl_down_sync(0xffffffffu, local_amax, offset));
    local_nf |= __shfl_down_sync(0xffffffffu, local_nf, offset);
  }
  const uint32_t lane = tid & 31u;
  const uint32_t warp = tid >> 5;
  const uint32_t num_warps = bdim >> 5;
  if (lane == 0u) {
    s_warp_max[warp] = local_amax;
    s_warp_nf[warp] = local_nf;
  }
  __syncthreads();
  if (warp == 0u) {
    float v = (lane < num_warps) ? s_warp_max[lane] : 0.0f;
    uint32_t nf = (lane < num_warps) ? s_warp_nf[lane] : 0u;
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
      v = fmaxf(v, __shfl_down_sync(0xffffffffu, v, offset));
      nf |= __shfl_down_sync(0xffffffffu, nf, offset);
    }
    if (lane == 0u) {
      s_warp_max[0] = v;
      s_warp_nf[0] = nf;
    }
  }
  __syncthreads();
  out_amax = s_warp_max[0];
  out_nf = s_warp_nf[0];
  __syncthreads();
}

__device__ __forceinline__ void int8_compute_scale(
    float amax, uint32_t nonfin, float& scale, float& inv_scale) {
  const float qmax = (nonfin == 0u) ? 127.0f : 126.0f;
  const float inv_qmax = (nonfin == 0u) ? (1.0f / 127.0f) : (1.0f / 126.0f);
  if (amax >= 1e-35f) {
    scale = amax * inv_qmax;
    inv_scale = qmax / amax;
  } else {
    scale = 0.0f;
    inv_scale = 0.0f;
  }
}

__device__ __forceinline__ int32_t quant_f32_to_i8_normal(float x, float inv_scale) {
  const float qf = fminf(fmaxf(x * inv_scale, -127.0f), 127.0f);
  return __float2int_rn(qf);
}

__device__ __forceinline__ int32_t quant_f32_to_i8_nonfin(float x, float inv_scale) {
  if (isnan(x)) return -128;
  if (isinf(x)) return (x > 0.0f) ? 127 : -127;
  const float qf = fminf(fmaxf(x * inv_scale, -126.0f), 126.0f);
  return __float2int_rn(qf);
}

__device__ __forceinline__ uint32_t pack_4_i8(
    int32_t q0, int32_t q1, int32_t q2, int32_t q3) {
  return (static_cast<uint32_t>(q0) & 0xffu) |
         ((static_cast<uint32_t>(q1) & 0xffu) << 8) |
         ((static_cast<uint32_t>(q2) & 0xffu) << 16) |
         ((static_cast<uint32_t>(q3) & 0xffu) << 24);
}

__device__ __forceinline__ uint32_t quant_bf16x4_to_u32(
    uint32_t p01, uint32_t p23, float inv_scale, uint32_t flags) {
  __nv_bfloat162 h01, h23;
  memcpy(&h01, &p01, sizeof(uint32_t));
  memcpy(&h23, &p23, sizeof(uint32_t));
  const float2 f01 = __bfloat1622float2(h01);
  const float2 f23 = __bfloat1622float2(h23);
  if (__builtin_expect(flags == 0u, 1)) {
    return pack_4_i8(
        quant_f32_to_i8_normal(f01.x, inv_scale),
        quant_f32_to_i8_normal(f01.y, inv_scale),
        quant_f32_to_i8_normal(f23.x, inv_scale),
        quant_f32_to_i8_normal(f23.y, inv_scale));
  }
  return pack_4_i8(
      quant_f32_to_i8_nonfin(f01.x, inv_scale),
      quant_f32_to_i8_nonfin(f01.y, inv_scale),
      quant_f32_to_i8_nonfin(f23.x, inv_scale),
      quant_f32_to_i8_nonfin(f23.y, inv_scale));
}

__device__ __forceinline__ uint4 quant_bf16x16_to_u4(
    uint4 a_lo, uint4 a_hi, float inv_scale, uint32_t flags) {
  uint4 q;
  q.x = quant_bf16x4_to_u32(a_lo.x, a_lo.y, inv_scale, flags);
  q.y = quant_bf16x4_to_u32(a_lo.z, a_lo.w, inv_scale, flags);
  q.z = quant_bf16x4_to_u32(a_hi.x, a_hi.y, inv_scale, flags);
  q.w = quant_bf16x4_to_u32(a_hi.z, a_hi.w, inv_scale, flags);
  return q;
}

__device__ __forceinline__ float dequant_i8_byte(
    uint32_t w, int shift, float scale, uint32_t flags) {
  const int32_t q = static_cast<int32_t>(static_cast<int8_t>((w >> shift) & 0xffu));
  if (__builtin_expect(flags == 0u, 1)) {
    return __fmul_rn(static_cast<float>(q), scale);
  }
  if (q == -128) return __int_as_float(0x7fc00000);
  if (q == 127) return __int_as_float(0x7f800000);
  if (q == -127) return __int_as_float(0xff800000);
  return __fmul_rn(static_cast<float>(q), scale);
}

__device__ __forceinline__ uint32_t dequant_add_local_bf16x2(
    uint32_t local_pair, uint32_t qword, int byte_lo, float p_scale, uint32_t p_flags) {
  __nv_bfloat162 h_loc;
  memcpy(&h_loc, &local_pair, sizeof(uint32_t));
  const float2 f_loc = __bfloat1622float2(h_loc);
  const float p0 = dequant_i8_byte(qword, byte_lo * 8, p_scale, p_flags);
  const float p1 = dequant_i8_byte(qword, (byte_lo + 1) * 8, p_scale, p_flags);
  const __nv_bfloat162 h_out = __floats2bfloat162_rn(
      __fadd_rn(f_loc.x, p0), __fadd_rn(f_loc.y, p1));
  uint32_t out_u32;
  memcpy(&out_u32, &h_out, sizeof(uint32_t));
  return out_u32;
}

__device__ __forceinline__ uint32_t dequant_add_sym_bf16x2(
    uint32_t qloc_w,
    uint32_t qpeer_w,
    int byte_lo,
    float l_scale,
    uint32_t l_flags,
    float p_scale,
    uint32_t p_flags) {
  // Explicit IEEE-754 non-contracted multiply and add prevent SM120 FMA contraction
  // from breaking commutative Rank 0 == Rank 1 bit equality on opposite-signed inputs.
  const float l0 = dequant_i8_byte(qloc_w, byte_lo * 8, l_scale, l_flags);
  const float l1 = dequant_i8_byte(qloc_w, (byte_lo + 1) * 8, l_scale, l_flags);
  const float p0 = dequant_i8_byte(qpeer_w, byte_lo * 8, p_scale, p_flags);
  const float p1 = dequant_i8_byte(qpeer_w, (byte_lo + 1) * 8, p_scale, p_flags);
  const __nv_bfloat162 h_out = __floats2bfloat162_rn(
      __fadd_rn(l0, p0), __fadd_rn(l1, p1));
  uint32_t out_u32;
  memcpy(&out_u32, &h_out, sizeof(uint32_t));
  return out_u32;
}

__device__ __forceinline__ void int8_push_row(
    const uint4* inp_row_u4,
    uint4* p_dst_row,
    uint32_t h_packs,
    uint32_t tid,
    uint32_t bdim,
    float* s_warp_max,
    uint32_t* s_warp_nf) {
  float local_amax = 0.0f;
  uint32_t local_nf = 0u;
  if (h_packs <= bdim) {
    // Register-cached single-HBM-read fast path (covers H <= 4096 at bdim=256, incl. H=3072).
    uint4 a_lo = make_uint4(0u, 0u, 0u, 0u);
    uint4 a_hi = make_uint4(0u, 0u, 0u, 0u);
    if (tid < h_packs) {
      a_lo = inp_row_u4[tid * 2u];
      a_hi = inp_row_u4[tid * 2u + 1u];
      scan_bf16_u4_amax_nf(a_lo, local_amax, local_nf);
      scan_bf16_u4_amax_nf(a_hi, local_amax, local_nf);
    }
    float row_amax = 0.0f;
    uint32_t row_nf = 0u;
    cta_reduce_amax_nonfin(
        local_amax, local_nf, tid, bdim, s_warp_max, s_warp_nf, row_amax, row_nf);
    float scale = 0.0f;
    float inv_scale = 0.0f;
    int8_compute_scale(row_amax, row_nf, scale, inv_scale);
    if (tid == 0u) {
      uint4 hdr;
      hdr.x = __float_as_uint(scale);
      hdr.y = row_nf;
      hdr.z = 0u;
      hdr.w = 0u;
      st_wt_u4(p_dst_row, hdr);
    }
    if (tid < h_packs) {
      st_wt_u4(p_dst_row + 1u + tid, quant_bf16x16_to_u4(a_lo, a_hi, inv_scale, row_nf));
    }
  } else {
    for (uint32_t g = tid; g < h_packs; g += bdim) {
      const uint4 a_lo = inp_row_u4[g * 2u];
      const uint4 a_hi = inp_row_u4[g * 2u + 1u];
      scan_bf16_u4_amax_nf(a_lo, local_amax, local_nf);
      scan_bf16_u4_amax_nf(a_hi, local_amax, local_nf);
    }
    float row_amax = 0.0f;
    uint32_t row_nf = 0u;
    cta_reduce_amax_nonfin(
        local_amax, local_nf, tid, bdim, s_warp_max, s_warp_nf, row_amax, row_nf);
    float scale = 0.0f;
    float inv_scale = 0.0f;
    int8_compute_scale(row_amax, row_nf, scale, inv_scale);
    if (tid == 0u) {
      uint4 hdr;
      hdr.x = __float_as_uint(scale);
      hdr.y = row_nf;
      hdr.z = 0u;
      hdr.w = 0u;
      st_wt_u4(p_dst_row, hdr);
    }
    for (uint32_t g = tid; g < h_packs; g += bdim) {
      const uint4 a_lo = inp_row_u4[g * 2u];
      const uint4 a_hi = inp_row_u4[g * 2u + 1u];
      st_wt_u4(p_dst_row + 1u + g, quant_bf16x16_to_u4(a_lo, a_hi, inv_scale, row_nf));
    }
  }
}

template <bool kSymmetric>
__device__ __forceinline__ void int8_reduce_row(
    const uint4* inp_row_u4,
    uint4* out_row_u4,
    const uint4* l_src_row,
    uint32_t h_packs,
    uint32_t tid,
    uint32_t bdim,
    float* s_warp_max,
    uint32_t* s_warp_nf,
    uint4* s_peer_hdr) {
  if (tid == 0u) {
    *s_peer_hdr = ld_cv_u4(l_src_row);
  }
  __syncthreads();
  const uint4 phdr = *s_peer_hdr;
  const float p_scale = __uint_as_float(phdr.x);
  const uint32_t p_flags = phdr.y;

  if constexpr (kSymmetric) {
    float local_amax = 0.0f;
    uint32_t local_nf = 0u;
    if (h_packs <= bdim) {
      uint4 a_lo = make_uint4(0u, 0u, 0u, 0u);
      uint4 a_hi = make_uint4(0u, 0u, 0u, 0u);
      if (tid < h_packs) {
        a_lo = inp_row_u4[tid * 2u];
        a_hi = inp_row_u4[tid * 2u + 1u];
        scan_bf16_u4_amax_nf(a_lo, local_amax, local_nf);
        scan_bf16_u4_amax_nf(a_hi, local_amax, local_nf);
      }
      float row_amax = 0.0f;
      uint32_t row_nf = 0u;
      cta_reduce_amax_nonfin(
          local_amax, local_nf, tid, bdim, s_warp_max, s_warp_nf, row_amax, row_nf);
      float l_scale = 0.0f;
      float l_inv_scale = 0.0f;
      int8_compute_scale(row_amax, row_nf, l_scale, l_inv_scale);
      if (tid < h_packs) {
        const uint4 q_loc = quant_bf16x16_to_u4(a_lo, a_hi, l_inv_scale, row_nf);
        const uint4 q_peer = ld_cv_u4(l_src_row + 1u + tid);
        uint4 o_lo;
        o_lo.x = dequant_add_sym_bf16x2(q_loc.x, q_peer.x, 0, l_scale, row_nf, p_scale, p_flags);
        o_lo.y = dequant_add_sym_bf16x2(q_loc.x, q_peer.x, 2, l_scale, row_nf, p_scale, p_flags);
        o_lo.z = dequant_add_sym_bf16x2(q_loc.y, q_peer.y, 0, l_scale, row_nf, p_scale, p_flags);
        o_lo.w = dequant_add_sym_bf16x2(q_loc.y, q_peer.y, 2, l_scale, row_nf, p_scale, p_flags);
        out_row_u4[tid * 2u] = o_lo;
        uint4 o_hi;
        o_hi.x = dequant_add_sym_bf16x2(q_loc.z, q_peer.z, 0, l_scale, row_nf, p_scale, p_flags);
        o_hi.y = dequant_add_sym_bf16x2(q_loc.z, q_peer.z, 2, l_scale, row_nf, p_scale, p_flags);
        o_hi.z = dequant_add_sym_bf16x2(q_loc.w, q_peer.w, 0, l_scale, row_nf, p_scale, p_flags);
        o_hi.w = dequant_add_sym_bf16x2(q_loc.w, q_peer.w, 2, l_scale, row_nf, p_scale, p_flags);
        out_row_u4[tid * 2u + 1u] = o_hi;
      }
    } else {
      for (uint32_t g = tid; g < h_packs; g += bdim) {
        const uint4 a_lo = inp_row_u4[g * 2u];
        const uint4 a_hi = inp_row_u4[g * 2u + 1u];
        scan_bf16_u4_amax_nf(a_lo, local_amax, local_nf);
        scan_bf16_u4_amax_nf(a_hi, local_amax, local_nf);
      }
      float row_amax = 0.0f;
      uint32_t row_nf = 0u;
      cta_reduce_amax_nonfin(
          local_amax, local_nf, tid, bdim, s_warp_max, s_warp_nf, row_amax, row_nf);
      float l_scale = 0.0f;
      float l_inv_scale = 0.0f;
      int8_compute_scale(row_amax, row_nf, l_scale, l_inv_scale);
      for (uint32_t g = tid; g < h_packs; g += bdim) {
        const uint4 a_lo = inp_row_u4[g * 2u];
        const uint4 a_hi = inp_row_u4[g * 2u + 1u];
        const uint4 q_loc = quant_bf16x16_to_u4(a_lo, a_hi, l_inv_scale, row_nf);
        const uint4 q_peer = ld_cv_u4(l_src_row + 1u + g);
        uint4 o_lo;
        o_lo.x = dequant_add_sym_bf16x2(q_loc.x, q_peer.x, 0, l_scale, row_nf, p_scale, p_flags);
        o_lo.y = dequant_add_sym_bf16x2(q_loc.x, q_peer.x, 2, l_scale, row_nf, p_scale, p_flags);
        o_lo.z = dequant_add_sym_bf16x2(q_loc.y, q_peer.y, 0, l_scale, row_nf, p_scale, p_flags);
        o_lo.w = dequant_add_sym_bf16x2(q_loc.y, q_peer.y, 2, l_scale, row_nf, p_scale, p_flags);
        out_row_u4[g * 2u] = o_lo;
        uint4 o_hi;
        o_hi.x = dequant_add_sym_bf16x2(q_loc.z, q_peer.z, 0, l_scale, row_nf, p_scale, p_flags);
        o_hi.y = dequant_add_sym_bf16x2(q_loc.z, q_peer.z, 2, l_scale, row_nf, p_scale, p_flags);
        o_hi.z = dequant_add_sym_bf16x2(q_loc.w, q_peer.w, 0, l_scale, row_nf, p_scale, p_flags);
        o_hi.w = dequant_add_sym_bf16x2(q_loc.w, q_peer.w, 2, l_scale, row_nf, p_scale, p_flags);
        out_row_u4[g * 2u + 1u] = o_hi;
      }
    }
  } else {
    for (uint32_t g = tid; g < h_packs; g += bdim) {
      const uint4 a_lo = inp_row_u4[g * 2u];
      const uint4 a_hi = inp_row_u4[g * 2u + 1u];
      const uint4 q_peer = ld_cv_u4(l_src_row + 1u + g);
      uint4 o_lo;
      o_lo.x = dequant_add_local_bf16x2(a_lo.x, q_peer.x, 0, p_scale, p_flags);
      o_lo.y = dequant_add_local_bf16x2(a_lo.y, q_peer.x, 2, p_scale, p_flags);
      o_lo.z = dequant_add_local_bf16x2(a_lo.z, q_peer.y, 0, p_scale, p_flags);
      o_lo.w = dequant_add_local_bf16x2(a_lo.w, q_peer.y, 2, p_scale, p_flags);
      out_row_u4[g * 2u] = o_lo;
      uint4 o_hi;
      o_hi.x = dequant_add_local_bf16x2(a_hi.x, q_peer.z, 0, p_scale, p_flags);
      o_hi.y = dequant_add_local_bf16x2(a_hi.y, q_peer.z, 2, p_scale, p_flags);
      o_hi.z = dequant_add_local_bf16x2(a_hi.z, q_peer.w, 0, p_scale, p_flags);
      o_hi.w = dequant_add_local_bf16x2(a_hi.w, q_peer.w, 2, p_scale, p_flags);
      out_row_u4[g * 2u + 1u] = o_hi;
    }
  }
  __syncthreads();
}

template <bool kPipelined, bool kSymmetric, bool kUsePdl>
__global__ __launch_bounds__(512, 2) void tp2_bulk_all_reduce_int8_kernel(
    const uint4* inp_u4,
    uint4* out_u4,
    uint4* __restrict__ local_buf,
    uint4* __restrict__ peer_buf,
    uint8_t* __restrict__ local_flags,
    uint8_t* __restrict__ peer_flags,
    uint64_t* __restrict__ call_epoch_ptr,
    uint32_t* __restrict__ cta_done_ptr,
    uint32_t slot_stride_packs,
    uint32_t M,
    uint32_t h_packs,
    uint32_t lane_rows,
    int num_chunks) {
  const uint32_t bid = static_cast<uint32_t>(blockIdx.x);
  const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
  const uint32_t bdim = static_cast<uint32_t>(blockDim.x);
  const uint32_t gdim = static_cast<uint32_t>(gridDim.x);

  uint64_t* const local_flag = flag_ptr_for_cta(local_flags, static_cast<int>(bid));
  uint64_t* const peer_flag = flag_ptr_for_cta(peer_flags, static_cast<int>(bid));

  const uint32_t row_bf16_u4 = h_packs * 2u;
  const uint32_t row_wire_packs = h_packs + 1u;
  const uint32_t chunk_rows = gdim * lane_rows;
  const uint32_t lane_row_base = bid * lane_rows;
  const size_t lane_wire_base = static_cast<size_t>(lane_row_base) * static_cast<size_t>(row_wire_packs);

#if __CUDA_ARCH__ >= 900
  if constexpr (kUsePdl) {
    asm volatile("griddepcontrol.wait;");
  }
#endif

  __shared__ uint64_t s_base_epoch;
  __shared__ float s_warp_max[16];
  __shared__ uint32_t s_warp_nf[16];
  __shared__ uint4 s_peer_hdr;
  if (tid == 0u) {
    s_base_epoch = ld_cg_u64(call_epoch_ptr);
  }
  __syncthreads();
  const uint64_t base_epoch = s_base_epoch;

  uint64_t epoch_advance = static_cast<uint64_t>(num_chunks);

  if constexpr (!kPipelined) {
    for (int c = 0; c < num_chunks; ++c) {
      const uint64_t e = base_epoch + 1ull + static_cast<uint64_t>(c);
      const size_t slot_off =
          (e & 1ull) ? static_cast<size_t>(slot_stride_packs) : static_cast<size_t>(0);
      uint4* const p_lane = peer_buf + slot_off + lane_wire_base;
      const uint4* const l_lane = local_buf + slot_off + lane_wire_base;
      const uint32_t row_start = static_cast<uint32_t>(c) * chunk_rows + lane_row_base;

      for (uint32_t lr = 0u; lr < lane_rows; ++lr) {
        const uint32_t r = row_start + lr;
        if (r < M) {
          int8_push_row(
              inp_u4 + static_cast<size_t>(r) * static_cast<size_t>(row_bf16_u4),
              p_lane + static_cast<size_t>(lr) * static_cast<size_t>(row_wire_packs),
              h_packs,
              tid,
              bdim,
              s_warp_max,
              s_warp_nf);
        }
      }

      __syncthreads();
      if (tid == 0u) {
        st_rel_sys_u64(peer_flag, e);
        while (ld_acq_sys_u64(local_flag) < e) {
          // spin on local coherent flag
        }
      }
      __syncthreads();

      for (uint32_t lr = 0u; lr < lane_rows; ++lr) {
        const uint32_t r = row_start + lr;
        if (r < M) {
          int8_reduce_row<kSymmetric>(
              inp_u4 + static_cast<size_t>(r) * static_cast<size_t>(row_bf16_u4),
              out_u4 + static_cast<size_t>(r) * static_cast<size_t>(row_bf16_u4),
              l_lane + static_cast<size_t>(lr) * static_cast<size_t>(row_wire_packs),
              h_packs,
              tid,
              bdim,
              s_warp_max,
              s_warp_nf,
              &s_peer_hdr);
        }
      }
    }
  } else {
    // 4-subslot pipelined path (num_chunks = 2k >= 4): identical epoch/half-slab
    // contract as tp2_bulk_all_reduce_bf16_kernel<..., true>.
    const uint32_t half_slot_packs = slot_stride_packs >> 1;
    const uint32_t base_half = static_cast<uint32_t>((base_epoch + 1ull) & 1ull);
    auto subslot_off = [&](int chunk_idx) -> size_t {
      const uint32_t cu = static_cast<uint32_t>(chunk_idx);
      const uint32_t half_sel = base_half ^ ((cu >> 1) & 1u);
      const uint32_t sub_sel = cu & 1u;
      return static_cast<size_t>(half_sel) * static_cast<size_t>(slot_stride_packs) +
             static_cast<size_t>(sub_sel) * static_cast<size_t>(half_slot_packs);
    };

    // Prologue: push sub-chunks 0 and 1 back-to-back into free half H0.
    {
      uint4* const p_lane0 = peer_buf + subslot_off(0) + lane_wire_base;
      for (uint32_t lr = 0u; lr < lane_rows; ++lr) {
        const uint32_t r = lane_row_base + lr;
        if (r < M) {
          int8_push_row(
              inp_u4 + static_cast<size_t>(r) * static_cast<size_t>(row_bf16_u4),
              p_lane0 + static_cast<size_t>(lr) * static_cast<size_t>(row_wire_packs),
              h_packs,
              tid,
              bdim,
              s_warp_max,
              s_warp_nf);
        }
      }
      __syncthreads();
      if (tid == 0u) {
        st_rel_sys_u64(peer_flag, base_epoch + 1ull);
      }

      uint4* const p_lane1 = peer_buf + subslot_off(1) + lane_wire_base;
      for (uint32_t lr = 0u; lr < lane_rows; ++lr) {
        const uint32_t r = chunk_rows + lane_row_base + lr;
        if (r < M) {
          int8_push_row(
              inp_u4 + static_cast<size_t>(r) * static_cast<size_t>(row_bf16_u4),
              p_lane1 + static_cast<size_t>(lr) * static_cast<size_t>(row_wire_packs),
              h_packs,
              tid,
              bdim,
              s_warp_max,
              s_warp_nf);
        }
      }
      __syncthreads();
      if (tid == 0u) {
        st_rel_sys_u64(peer_flag, base_epoch + 2ull);
        while (ld_acq_sys_u64(local_flag) < base_epoch + 1ull) {
          // Wait for peer's chunk 0
        }
      }
      __syncthreads();
    }

    // Steady-state pipelined loop: interleave per-row Push(c+2) and Reduce(c).
    for (int c = 0; c < num_chunks - 2; ++c) {
      const int next = c + 2;
      uint4* const p_lane_next = peer_buf + subslot_off(next) + lane_wire_base;
      const uint4* const l_lane_cur = local_buf + subslot_off(c) + lane_wire_base;
      const uint32_t row_start_next = static_cast<uint32_t>(next) * chunk_rows + lane_row_base;
      const uint32_t row_start_cur = static_cast<uint32_t>(c) * chunk_rows + lane_row_base;

      for (uint32_t lr = 0u; lr < lane_rows; ++lr) {
        const uint32_t rn = row_start_next + lr;
        if (rn < M) {
          int8_push_row(
              inp_u4 + static_cast<size_t>(rn) * static_cast<size_t>(row_bf16_u4),
              p_lane_next + static_cast<size_t>(lr) * static_cast<size_t>(row_wire_packs),
              h_packs,
              tid,
              bdim,
              s_warp_max,
              s_warp_nf);
        }
        const uint32_t rc = row_start_cur + lr;
        if (rc < M) {
          int8_reduce_row<kSymmetric>(
              inp_u4 + static_cast<size_t>(rc) * static_cast<size_t>(row_bf16_u4),
              out_u4 + static_cast<size_t>(rc) * static_cast<size_t>(row_bf16_u4),
              l_lane_cur + static_cast<size_t>(lr) * static_cast<size_t>(row_wire_packs),
              h_packs,
              tid,
              bdim,
              s_warp_max,
              s_warp_nf,
              &s_peer_hdr);
        }
      }

      __syncthreads();
      if (tid == 0u) {
        st_rel_sys_u64(peer_flag, base_epoch + 1ull + static_cast<uint64_t>(next));
        const uint64_t wait_e = base_epoch + 1ull + static_cast<uint64_t>(c + 1);
        while (ld_acq_sys_u64(local_flag) < wait_e) {
          // Wait for peer's chunk c+1
        }
      }
      __syncthreads();
    }

    // Epilogue: reduce final two sub-chunks (both live in the same 4 MiB half).
    {
      const int c_penult = num_chunks - 2;
      const uint4* const l_lane_p = local_buf + subslot_off(c_penult) + lane_wire_base;
      const uint32_t row_start_p = static_cast<uint32_t>(c_penult) * chunk_rows + lane_row_base;
      for (uint32_t lr = 0u; lr < lane_rows; ++lr) {
        const uint32_t r = row_start_p + lr;
        if (r < M) {
          int8_reduce_row<kSymmetric>(
              inp_u4 + static_cast<size_t>(r) * static_cast<size_t>(row_bf16_u4),
              out_u4 + static_cast<size_t>(r) * static_cast<size_t>(row_bf16_u4),
              l_lane_p + static_cast<size_t>(lr) * static_cast<size_t>(row_wire_packs),
              h_packs,
              tid,
              bdim,
              s_warp_max,
              s_warp_nf,
              &s_peer_hdr);
        }
      }

      if (tid == 0u) {
        const uint64_t wait_last = base_epoch + static_cast<uint64_t>(num_chunks);
        while (ld_acq_sys_u64(local_flag) < wait_last) {
          // Wait for peer's final sub-chunk
        }
      }
      __syncthreads();

      const int c_last = num_chunks - 1;
      const uint4* const l_lane_l = local_buf + subslot_off(c_last) + lane_wire_base;
      const uint32_t row_start_l = static_cast<uint32_t>(c_last) * chunk_rows + lane_row_base;
      for (uint32_t lr = 0u; lr < lane_rows; ++lr) {
        const uint32_t r = row_start_l + lr;
        if (r < M) {
          int8_reduce_row<kSymmetric>(
              inp_u4 + static_cast<size_t>(r) * static_cast<size_t>(row_bf16_u4),
              out_u4 + static_cast<size_t>(r) * static_cast<size_t>(row_bf16_u4),
              l_lane_l + static_cast<size_t>(lr) * static_cast<size_t>(row_wire_packs),
              h_packs,
              tid,
              bdim,
              s_warp_max,
              s_warp_nf,
              &s_peer_hdr);
        }
      }
    }

    epoch_advance = static_cast<uint64_t>(num_chunks) +
                    static_cast<uint64_t>((num_chunks >> 1) & 1);
  }

  __syncthreads();
  if (tid == 0u) {
    const unsigned int prev = atomicAdd(cta_done_ptr, 1u);
    if (prev == gdim - 1u) {
      st_cg_u32(cta_done_ptr, 0u);
      st_cg_u64(call_epoch_ptr, base_epoch + epoch_advance);
      __threadfence();
    }
  }

#if __CUDA_ARCH__ >= 900
  if constexpr (kUsePdl) {
    __syncthreads();
    asm volatile("griddepcontrol.launch_dependents;");
  }
#endif
}

// ============================================================================
// Kernel 2: Fused Chunked Bidirectional AllGather (16B-aligned fast path)
//   Supports flat dim=0 (kFlat=true, M=1) and 2D row-strided dim=-1/any (kFlat=false)
// ============================================================================

template <bool kFlat, bool kUsePdl>
__global__ __launch_bounds__(512, 2) void tp2_bulk_all_gather_u4_kernel(
    const uint4* inp,
    uint4* out,
    uint4* __restrict__ local_buf,
    uint4* __restrict__ peer_buf,
    uint8_t* __restrict__ local_flags,
    uint8_t* __restrict__ peer_flags,
    uint64_t* __restrict__ call_epoch_ptr,
    uint32_t* __restrict__ cta_done_ptr,
    uint32_t slot_stride_packs,
    uint32_t total_packs,
    uint32_t row_packs,
    uint32_t lane_packs,
    int num_chunks,
    uint32_t rank) {
#if __CUDA_ARCH__ >= 900
  if constexpr (kUsePdl) {
    asm volatile("griddepcontrol.wait;");
  }
#endif

  const uint32_t bid = static_cast<uint32_t>(blockIdx.x);
  const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
  const uint32_t bdim = static_cast<uint32_t>(blockDim.x);
  const uint32_t gdim = static_cast<uint32_t>(gridDim.x);
  const uint32_t peer = rank ^ 1u;

  __shared__ uint64_t s_base_epoch;
  if (tid == 0u) {
    s_base_epoch = ld_cg_u64(call_epoch_ptr);
  }
  __syncthreads();
  const uint64_t base_epoch = s_base_epoch;

  uint64_t* const local_flag = flag_ptr_for_cta(local_flags, static_cast<int>(bid));
  uint64_t* const peer_flag = flag_ptr_for_cta(peer_flags, static_cast<int>(bid));

  const uint32_t chunk_packs = gdim * lane_packs;
  const uint32_t lane_slot_base = bid * lane_packs;
  const uint32_t stride2 = bdim * 2u;

  for (int c = 0; c < num_chunks; ++c) {
    const uint64_t e = base_epoch + 1ull + static_cast<uint64_t>(c);
    const size_t slot_off =
        (e & 1ull) ? static_cast<size_t>(slot_stride_packs) : static_cast<size_t>(0);
    uint4* const p_dst = peer_buf + slot_off + lane_slot_base;
    const uint4* const l_src = local_buf + slot_off + lane_slot_base;

    const uint32_t in_start = static_cast<uint32_t>(c) * chunk_packs + lane_slot_base;
    const uint32_t in_end =
        (in_start + lane_packs < total_packs) ? (in_start + lane_packs) : total_packs;
    const uint32_t count = (in_end > in_start) ? (in_end - in_start) : 0u;

    // Phase 1: 2x unrolled PCIe push + overlapped local shard write to out
    // (reads inp only ONCE; local HBM write overlaps PCIe push for free).
    const uint4* inp_c = inp + in_start;
    if constexpr (kFlat) {
      uint4* const out_local =
          out + static_cast<size_t>(rank) * static_cast<size_t>(row_packs) + in_start;
      uint32_t i = tid;
      for (; i + bdim < count; i += stride2) {
        const uint4 v0 = inp_c[i];
        const uint4 v1 = inp_c[i + bdim];
        st_wt_u4(p_dst + i, v0);
        st_wt_u4(p_dst + i + bdim, v1);
        out_local[i] = v0;
        out_local[i + bdim] = v1;
      }
      for (; i < count; i += bdim) {
        const uint4 v = inp_c[i];
        st_wt_u4(p_dst + i, v);
        out_local[i] = v;
      }
    } else {
      uint32_t i = tid;
      for (; i + bdim < count; i += stride2) {
        const uint4 v0 = inp_c[i];
        const uint4 v1 = inp_c[i + bdim];
        st_wt_u4(p_dst + i, v0);
        st_wt_u4(p_dst + i + bdim, v1);
        out[ag_map_out_idx(in_start + i, row_packs, rank)] = v0;
        out[ag_map_out_idx(in_start + i + bdim, row_packs, rank)] = v1;
      }
      for (; i < count; i += bdim) {
        const uint4 v = inp_c[i];
        st_wt_u4(p_dst + i, v);
        out[ag_map_out_idx(in_start + i, row_packs, rank)] = v;
      }
    }

    // Per-CTA release/acquire barrier.
    __syncthreads();
    if (tid == 0u) {
      st_rel_sys_u64(peer_flag, e);
      while (ld_acq_sys_u64(local_flag) < e) {
        // spin
      }
    }
    __syncthreads();

    // Phase 2: 2x unrolled peer shard unpack from coherent local slab directly into out.
    if constexpr (kFlat) {
      uint4* const out_peer =
          out + static_cast<size_t>(peer) * static_cast<size_t>(row_packs) + in_start;
      uint32_t i = tid;
      for (; i + bdim < count; i += stride2) {
        const uint4 v0 = ld_cv_u4(l_src + i);
        const uint4 v1 = ld_cv_u4(l_src + i + bdim);
        out_peer[i] = v0;
        out_peer[i + bdim] = v1;
      }
      for (; i < count; i += bdim) {
        out_peer[i] = ld_cv_u4(l_src + i);
      }
    } else {
      uint32_t i = tid;
      for (; i + bdim < count; i += stride2) {
        const uint4 v0 = ld_cv_u4(l_src + i);
        const uint4 v1 = ld_cv_u4(l_src + i + bdim);
        out[ag_map_out_idx(in_start + i, row_packs, peer)] = v0;
        out[ag_map_out_idx(in_start + i + bdim, row_packs, peer)] = v1;
      }
      for (; i < count; i += bdim) {
        out[ag_map_out_idx(in_start + i, row_packs, peer)] = ld_cv_u4(l_src + i);
      }
    }
  }

  __syncthreads();
  if (tid == 0u) {
    const unsigned int prev = atomicAdd(cta_done_ptr, 1u);
    if (prev == gdim - 1u) {
      st_cg_u32(cta_done_ptr, 0u);
      st_cg_u64(call_epoch_ptr, base_epoch + static_cast<uint64_t>(num_chunks));
      __threadfence();
    }
  }

#if __CUDA_ARCH__ >= 900
  if constexpr (kUsePdl) {
    __syncthreads();
    asm volatile("griddepcontrol.launch_dependents;");
  }
#endif
}

// ============================================================================
// Kernel 2b: Generic byte-granularity AllGather fallback (unaligned / odd rows)
// ============================================================================

__global__ __launch_bounds__(512, 2) void tp2_bulk_all_gather_bytes_kernel(
    const uint8_t* inp,
    uint8_t* out,
    uint4* __restrict__ local_buf,
    uint4* __restrict__ peer_buf,
    uint8_t* __restrict__ local_flags,
    uint8_t* __restrict__ peer_flags,
    uint64_t* __restrict__ call_epoch_ptr,
    uint32_t* __restrict__ cta_done_ptr,
    uint32_t slot_stride_packs,
    int64_t total_bytes,
    int64_t row_bytes,
    uint32_t lane_packs,
    int num_chunks,
    int rank) {
  const uint32_t bid = static_cast<uint32_t>(blockIdx.x);
  const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
  const uint32_t bdim = static_cast<uint32_t>(blockDim.x);
  const uint32_t gdim = static_cast<uint32_t>(gridDim.x);
  const int64_t rank64 = static_cast<int64_t>(rank);
  const int64_t peer64 = static_cast<int64_t>(rank ^ 1);

  __shared__ uint64_t s_base_epoch;
  if (tid == 0u) {
    s_base_epoch = ld_cg_u64(call_epoch_ptr);
  }
  __syncthreads();
  const uint64_t base_epoch = s_base_epoch;

  uint64_t* const local_flag = flag_ptr_for_cta(local_flags, static_cast<int>(bid));
  uint64_t* const peer_flag = flag_ptr_for_cta(peer_flags, static_cast<int>(bid));

  const uint32_t total_packs = static_cast<uint32_t>((total_bytes + 15) / 16);
  const uint32_t chunk_packs = gdim * lane_packs;
  const uint32_t lane_slot_base = bid * lane_packs;

  for (int c = 0; c < num_chunks; ++c) {
    const uint64_t e = base_epoch + 1ull + static_cast<uint64_t>(c);
    const size_t slot_off =
        (e & 1ull) ? static_cast<size_t>(slot_stride_packs) : static_cast<size_t>(0);
    uint4* const p_dst = peer_buf + slot_off + lane_slot_base;
    const uint4* const l_src = local_buf + slot_off + lane_slot_base;

    const uint32_t in_start = static_cast<uint32_t>(c) * chunk_packs + lane_slot_base;
    const uint32_t in_end =
        (in_start + lane_packs < total_packs) ? (in_start + lane_packs) : total_packs;
    const uint32_t count = (in_end > in_start) ? (in_end - in_start) : 0u;

    for (uint32_t i = tid; i < count; i += bdim) {
      const int64_t base_b = static_cast<int64_t>(in_start + i) * 16;
      uint4 v;
      v.x = pack_4bytes_and_store_local(inp, out, base_b + 0, total_bytes, row_bytes, rank64);
      v.y = pack_4bytes_and_store_local(inp, out, base_b + 4, total_bytes, row_bytes, rank64);
      v.z = pack_4bytes_and_store_local(inp, out, base_b + 8, total_bytes, row_bytes, rank64);
      v.w = pack_4bytes_and_store_local(inp, out, base_b + 12, total_bytes, row_bytes, rank64);
      st_wt_u4(p_dst + i, v);
    }

    __syncthreads();
    if (tid == 0u) {
      st_rel_sys_u64(peer_flag, e);
      while (ld_acq_sys_u64(local_flag) < e) {
        // spin
      }
    }
    __syncthreads();

    for (uint32_t i = tid; i < count; i += bdim) {
      const int64_t base_b = static_cast<int64_t>(in_start + i) * 16;
      const uint4 pv = ld_cv_u4(l_src + i);
      unpack_4bytes_store_peer(out, pv.x, base_b + 0, total_bytes, row_bytes, peer64);
      unpack_4bytes_store_peer(out, pv.y, base_b + 4, total_bytes, row_bytes, peer64);
      unpack_4bytes_store_peer(out, pv.z, base_b + 8, total_bytes, row_bytes, peer64);
      unpack_4bytes_store_peer(out, pv.w, base_b + 12, total_bytes, row_bytes, peer64);
    }
  }

  __syncthreads();
  if (tid == 0u) {
    const unsigned int prev = atomicAdd(cta_done_ptr, 1u);
    if (prev == gdim - 1u) {
      st_cg_u32(cta_done_ptr, 0u);
      st_cg_u64(call_epoch_ptr, base_epoch + static_cast<uint64_t>(num_chunks));
    }
  }
}

// ============================================================================
// Kernel 3: 1-CTA Fast Scalar Pair Exchange & Tie-Broken Global Argmax
//   Packs (float32, int64) into one 16-byte uint4 per token (M <= 128 in 1 iter)
// ============================================================================

template <bool kReduceArgmax, bool kUsePdl>
__global__ __launch_bounds__(256, 2) void tp2_exchange_pairs_f32_i64_kernel(
    const float* local_vals,
    const int64_t* local_idxs,
    float* out_vals,
    int64_t* out_idxs,
    uint4* __restrict__ local_buf,
    uint4* __restrict__ peer_buf,
    uint8_t* __restrict__ local_flags,
    uint8_t* __restrict__ peer_flags,
    uint64_t* __restrict__ call_epoch_ptr,
    uint32_t slot_stride_packs,
    int M,
    uint32_t rank) {
#if __CUDA_ARCH__ >= 900
  if constexpr (kUsePdl) {
    asm volatile("griddepcontrol.wait;");
  }
#endif

  const int tid = threadIdx.x;
  const int bdim = blockDim.x;

  __shared__ uint64_t s_epoch;
  if (tid == 0) {
    s_epoch = ld_cg_u64(call_epoch_ptr) + 1ull;
  }
  __syncthreads();
  const uint64_t e = s_epoch;

  const size_t slot_off =
      (e & 1ull) ? static_cast<size_t>(slot_stride_packs) : static_cast<size_t>(0);
  uint4* const p_dst = peer_buf + slot_off;
  const uint4* const l_src = local_buf + slot_off;
  uint64_t* const local_flag = flag_ptr_for_cta(local_flags, 0);
  uint64_t* const peer_flag = flag_ptr_for_cta(peer_flags, 0);

  for (int i = tid; i < M; i += bdim) {
    const float val = local_vals[i];
    const int64_t idx = local_idxs[i];
    uint32_t fbits;
    uint64_t ubits;
    memcpy(&fbits, &val, sizeof(uint32_t));
    memcpy(&ubits, &idx, sizeof(uint64_t));
    uint4 packed;
    packed.x = fbits;
    packed.y = 0u;
    packed.z = static_cast<uint32_t>(ubits & 0xffffffffull);
    packed.w = static_cast<uint32_t>(ubits >> 32);
    st_wt_u4(p_dst + i, packed);
  }

  __syncthreads();
  if (tid == 0) {
    st_rel_sys_u64(peer_flag, e);
    while (ld_acq_sys_u64(local_flag) < e) {
      // spin
    }
    // Single-CTA kernel: safe to advance call_epoch directly without atomicAdd.
    st_cg_u64(call_epoch_ptr, e);
    __threadfence();
  }
  __syncthreads();

  for (int i = tid; i < M; i += bdim) {
    const uint4 pv = ld_cv_u4(l_src + i);
    float pval;
    memcpy(&pval, &pv.x, sizeof(uint32_t));
    const uint64_t pubits =
        static_cast<uint64_t>(pv.z) | (static_cast<uint64_t>(pv.w) << 32);
    int64_t pidx;
    memcpy(&pidx, &pubits, sizeof(int64_t));

    if constexpr (kReduceArgmax) {
      // Canonical (rank0, rank1) comparison with NaN sanitization and smaller
      // global index tie-break so both GPUs always select the exact same token.
      const float raw_v0 = (rank == 0u) ? local_vals[i] : pval;
      const int64_t i0 = (rank == 0u) ? local_idxs[i] : pidx;
      const float raw_v1 = (rank == 0u) ? pval : local_vals[i];
      const int64_t i1 = (rank == 0u) ? pidx : local_idxs[i];
      const float v0 = isnan(raw_v0) ? __int_as_float(static_cast<int>(0xff800000u)) : raw_v0;
      const float v1 = isnan(raw_v1) ? __int_as_float(static_cast<int>(0xff800000u)) : raw_v1;
      const bool r1_wins = (v1 > v0) || (v1 == v0 && i1 < i0);
      out_vals[i] = r1_wins ? v1 : v0;
      out_idxs[i] = r1_wins ? i1 : i0;
    } else {
      out_vals[i] = pval;
      out_idxs[i] = pidx;
    }
  }

#if __CUDA_ARCH__ >= 900
  if constexpr (kUsePdl) {
    __syncthreads();
    asm volatile("griddepcontrol.launch_dependents;");
  }
#endif
}

// ============================================================================
// Kernel 4: Zero-Permute Chunked Bidirectional All-to-All Vocab Shards
//   Bit-exact TP=2 replacement for vLLM batch_shard.all_to_all_vocab_shards.
//   Supports symmetric, asymmetric (send_n0 != send_n1), and zero-side
//   (send_n1 == 0 at c1) splits in strict epoch lockstep.
// ============================================================================

template <bool kUsePdl>
__global__ __launch_bounds__(512, 2) void tp2_all_to_all_vocab_shards_u4_kernel(
    const uint4* inp,
    uint4* out,
    uint4* __restrict__ local_buf,
    uint4* __restrict__ peer_buf,
    uint8_t* __restrict__ local_flags,
    uint8_t* __restrict__ peer_flags,
    uint64_t* __restrict__ call_epoch_ptr,
    uint32_t* __restrict__ cta_done_ptr,
    uint32_t slot_stride_packs,
    uint32_t send_packs,
    uint32_t recv_packs,
    uint32_t send_base_pack,
    uint32_t own_base_pack,
    uint32_t row_packs,
    uint32_t lane_packs,
    int num_chunks,
    uint32_t rank) {
  const uint32_t bid = static_cast<uint32_t>(blockIdx.x);
  const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
  const uint32_t bdim = static_cast<uint32_t>(blockDim.x);
  const uint32_t gdim = static_cast<uint32_t>(gridDim.x);
  const uint32_t peer = rank ^ 1u;

  uint64_t* const local_flag = flag_ptr_for_cta(local_flags, static_cast<int>(bid));
  uint64_t* const peer_flag = flag_ptr_for_cta(peer_flags, static_cast<int>(bid));

  const uint32_t chunk_packs = gdim * lane_packs;
  const uint32_t lane_slot_base = bid * lane_packs;
  const uint32_t stride2 = bdim * 2u;

#if __CUDA_ARCH__ >= 900
  if constexpr (kUsePdl) {
    asm volatile("griddepcontrol.wait;");
  }
#endif

  __shared__ uint64_t s_base_epoch;
  if (tid == 0u) {
    s_base_epoch = ld_cg_u64(call_epoch_ptr);
  }
  __syncthreads();
  const uint64_t base_epoch = s_base_epoch;

  const uint4* const send_inp = inp + static_cast<size_t>(send_base_pack);
  const uint4* const own_inp = inp + static_cast<size_t>(own_base_pack);

  for (int c = 0; c < num_chunks; ++c) {
    const uint64_t e = base_epoch + 1ull + static_cast<uint64_t>(c);
    const size_t slot_off =
        (e & 1ull) ? static_cast<size_t>(slot_stride_packs) : static_cast<size_t>(0);
    uint4* const p_dst = peer_buf + slot_off + lane_slot_base;
    const uint4* const l_src = local_buf + slot_off + lane_slot_base;

    const uint32_t in_start = static_cast<uint32_t>(c) * chunk_packs + lane_slot_base;
    const uint32_t send_end =
        (in_start + lane_packs < send_packs) ? (in_start + lane_packs) : send_packs;
    const uint32_t send_count = (send_end > in_start) ? (send_end - in_start) : 0u;

    const uint32_t recv_end =
        (in_start + lane_packs < recv_packs) ? (in_start + lane_packs) : recv_packs;
    const uint32_t recv_count = (recv_end > in_start) ? (recv_end - in_start) : 0u;

    // Phase 1: Push peer-owned rows over PCIe immediately so peer sees them ASAP.
    if (send_count > 0u) {
      const uint4* sc = send_inp + in_start;
      uint32_t i = tid;
      for (; i + bdim < send_count; i += stride2) {
        const uint4 v0 = sc[i];
        const uint4 v1 = sc[i + bdim];
        st_wt_u4(p_dst + i, v0);
        st_wt_u4(p_dst + i + bdim, v1);
      }
      for (; i < send_count; i += bdim) {
        st_wt_u4(p_dst + i, sc[i]);
      }
    }

    // Release peer flag as soon as PCIe push completes (before local HBM copy!).
    __syncthreads();
    if (tid == 0u) {
      st_rel_sys_u64(peer_flag, e);
    }

    // Phase 2 (overlapped with PCIe flight): Copy own rows directly into
    // out_full[:, rank * V_local : (rank + 1) * V_local].
    if (recv_count > 0u) {
      const uint4* oc = own_inp + in_start;
      uint32_t i = tid;
      for (; i + bdim < recv_count; i += stride2) {
        const uint4 v0 = oc[i];
        const uint4 v1 = oc[i + bdim];
        out[ag_map_out_idx(in_start + i, row_packs, rank)] = v0;
        out[ag_map_out_idx(in_start + i + bdim, row_packs, rank)] = v1;
      }
      for (; i < recv_count; i += bdim) {
        out[ag_map_out_idx(in_start + i, row_packs, rank)] = oc[i];
      }
    }

    // Wait for peer's push of our own rows' other vocab half.
    if (tid == 0u) {
      while (ld_acq_sys_u64(local_flag) < e) {
        // spin on local coherent flag
      }
    }
    __syncthreads();

    // Phase 3: Unpack received peer vocab half directly into
    // out_full[:, peer * V_local : (peer + 1) * V_local].
    if (recv_count > 0u) {
      uint32_t i = tid;
      for (; i + bdim < recv_count; i += stride2) {
        const uint4 v0 = ld_cv_u4(l_src + i);
        const uint4 v1 = ld_cv_u4(l_src + i + bdim);
        out[ag_map_out_idx(in_start + i, row_packs, peer)] = v0;
        out[ag_map_out_idx(in_start + i + bdim, row_packs, peer)] = v1;
      }
      for (; i < recv_count; i += bdim) {
        out[ag_map_out_idx(in_start + i, row_packs, peer)] = ld_cv_u4(l_src + i);
      }
    }
  }

  __syncthreads();
  if (tid == 0u) {
    const unsigned int prev = atomicAdd(cta_done_ptr, 1u);
    if (prev == gdim - 1u) {
      st_cg_u32(cta_done_ptr, 0u);
      st_cg_u64(call_epoch_ptr, base_epoch + static_cast<uint64_t>(num_chunks));
      __threadfence();
    }
  }

#if __CUDA_ARCH__ >= 900
  if constexpr (kUsePdl) {
    __syncthreads();
    asm volatile("griddepcontrol.launch_dependents;");
  }
#endif
}

// ============================================================================
// Kernel 4b: TP=2 Fast PCIe IPC int32 Row AllGather (all_gather_i32)
//   Gathers [n0, K] from rank 0 and [n1, K] from rank 1 -> contiguous [n0+n1, K]
//   on both ranks (K % 4 == 0 -> row_bytes % 16 == 0, e.g. K=2048 = 8 KiB/row).
//   - Single-chunk fast path (kPipelined=false): pushes peer rows immediately,
//     releases peer flag before overlapped local HBM copy, then unpacks peer rows.
//   - Multi-chunk pipelined path (kPipelined=true, even num_chunks >= 4):
//     4-subslot (2x 2 MiB per 4 MiB half-slab, 0 extra VRAM) overlapping Push(c+2)
//     with Unpack(c) at full bidirectional PCIe Gen5 speed.
// ============================================================================

__device__ __forceinline__ void ag_i32_push_only_chunk(
    const uint4* inp,
    uint4* p_dst,
    uint32_t in_start,
    uint32_t lane_packs,
    uint32_t send_packs,
    uint32_t tid,
    uint32_t bdim,
    uint32_t stride2) {
  const uint32_t rem = (in_start < send_packs) ? (send_packs - in_start) : 0u;
  const uint32_t count = (rem < lane_packs) ? rem : lane_packs;
  if (count == 0u) return;
  const uint4* sc = inp + in_start;
  uint32_t i = tid;
  for (; i + bdim < count; i += stride2) {
    const uint4 v0 = sc[i];
    const uint4 v1 = sc[i + bdim];
    st_wt_u4(p_dst + i, v0);
    st_wt_u4(p_dst + i + bdim, v1);
  }
  for (; i < count; i += bdim) {
    st_wt_u4(p_dst + i, sc[i]);
  }
}

__device__ __forceinline__ void ag_i32_copy_local_chunk(
    const uint4* inp,
    uint4* out_own,
    uint32_t in_start,
    uint32_t lane_packs,
    uint32_t send_packs,
    uint32_t tid,
    uint32_t bdim,
    uint32_t stride2) {
  const uint32_t rem = (in_start < send_packs) ? (send_packs - in_start) : 0u;
  const uint32_t count = (rem < lane_packs) ? rem : lane_packs;
  if (count == 0u) return;
  const uint4* sc = inp + in_start;
  uint4* oc = out_own + in_start;
  uint32_t i = tid;
  for (; i + bdim < count; i += stride2) {
    const uint4 v0 = sc[i];
    const uint4 v1 = sc[i + bdim];
    oc[i] = v0;
    oc[i + bdim] = v1;
  }
  for (; i < count; i += bdim) {
    oc[i] = sc[i];
  }
}

__device__ __forceinline__ void ag_i32_push_and_local_chunk(
    const uint4* inp,
    uint4* out_own,
    uint4* p_dst,
    uint32_t in_start,
    uint32_t lane_packs,
    uint32_t send_packs,
    bool skip_local_copy,
    uint32_t tid,
    uint32_t bdim,
    uint32_t stride2) {
  const uint32_t rem = (in_start < send_packs) ? (send_packs - in_start) : 0u;
  const uint32_t count = (rem < lane_packs) ? rem : lane_packs;
  if (count == 0u) return;
  const uint4* sc = inp + in_start;
  if (skip_local_copy) {
    uint32_t i = tid;
    for (; i + bdim < count; i += stride2) {
      const uint4 v0 = sc[i];
      const uint4 v1 = sc[i + bdim];
      st_wt_u4(p_dst + i, v0);
      st_wt_u4(p_dst + i + bdim, v1);
    }
    for (; i < count; i += bdim) {
      st_wt_u4(p_dst + i, sc[i]);
    }
  } else {
    uint4* oc = out_own + in_start;
    uint32_t i = tid;
    for (; i + bdim < count; i += stride2) {
      const uint4 v0 = sc[i];
      const uint4 v1 = sc[i + bdim];
      st_wt_u4(p_dst + i, v0);
      st_wt_u4(p_dst + i + bdim, v1);
      oc[i] = v0;
      oc[i + bdim] = v1;
    }
    for (; i < count; i += bdim) {
      const uint4 v = sc[i];
      st_wt_u4(p_dst + i, v);
      oc[i] = v;
    }
  }
}

__device__ __forceinline__ void ag_i32_unpack_peer_chunk(
    uint4* out_peer,
    const uint4* l_src,
    uint32_t in_start,
    uint32_t lane_packs,
    uint32_t recv_packs,
    uint32_t tid,
    uint32_t bdim,
    uint32_t stride2) {
  const uint32_t rem = (in_start < recv_packs) ? (recv_packs - in_start) : 0u;
  const uint32_t count = (rem < lane_packs) ? rem : lane_packs;
  if (count == 0u) return;
  uint4* dp = out_peer + in_start;
  uint32_t i = tid;
  for (; i + bdim < count; i += stride2) {
    const uint4 v0 = ld_cv_u4(l_src + i);
    const uint4 v1 = ld_cv_u4(l_src + i + bdim);
    dp[i] = v0;
    dp[i + bdim] = v1;
  }
  for (; i < count; i += bdim) {
    dp[i] = ld_cv_u4(l_src + i);
  }
}

__device__ __forceinline__ void ag_i32_push_and_unpack_interleaved(
    const uint4* inp,
    uint4* out_own,
    uint4* out_peer,
    uint4* p_dst_next,
    const uint4* l_src_cur,
    uint32_t in_start_next,
    uint32_t in_start_cur,
    uint32_t lane_packs,
    uint32_t send_packs,
    uint32_t recv_packs,
    bool skip_local_copy,
    uint32_t tid,
    uint32_t bdim,
    uint32_t stride2) {
  const uint32_t rem_s = (in_start_next < send_packs) ? (send_packs - in_start_next) : 0u;
  const uint32_t count_s = (rem_s < lane_packs) ? rem_s : lane_packs;
  const uint32_t rem_r = (in_start_cur < recv_packs) ? (recv_packs - in_start_cur) : 0u;
  const uint32_t count_r = (rem_r < lane_packs) ? rem_r : lane_packs;
  const uint32_t common = (count_s < count_r) ? count_s : count_r;

  const uint4* sc = inp + in_start_next;
  uint4* oc = out_own + in_start_next;
  uint4* dp = out_peer + in_start_cur;

  uint32_t i = tid;
  if (skip_local_copy) {
    for (; i + bdim < common; i += stride2) {
      const uint4 vs0 = sc[i];
      const uint4 vs1 = sc[i + bdim];
      st_wt_u4(p_dst_next + i, vs0);
      st_wt_u4(p_dst_next + i + bdim, vs1);
      const uint4 vr0 = ld_cv_u4(l_src_cur + i);
      const uint4 vr1 = ld_cv_u4(l_src_cur + i + bdim);
      dp[i] = vr0;
      dp[i + bdim] = vr1;
    }
    for (; i < common; i += bdim) {
      st_wt_u4(p_dst_next + i, sc[i]);
      dp[i] = ld_cv_u4(l_src_cur + i);
    }
    for (uint32_t j = i; j < count_s; j += bdim) {
      st_wt_u4(p_dst_next + j, sc[j]);
    }
  } else {
    for (; i + bdim < common; i += stride2) {
      const uint4 vs0 = sc[i];
      const uint4 vs1 = sc[i + bdim];
      st_wt_u4(p_dst_next + i, vs0);
      st_wt_u4(p_dst_next + i + bdim, vs1);
      oc[i] = vs0;
      oc[i + bdim] = vs1;
      const uint4 vr0 = ld_cv_u4(l_src_cur + i);
      const uint4 vr1 = ld_cv_u4(l_src_cur + i + bdim);
      dp[i] = vr0;
      dp[i + bdim] = vr1;
    }
    for (; i < common; i += bdim) {
      const uint4 vs = sc[i];
      st_wt_u4(p_dst_next + i, vs);
      oc[i] = vs;
      dp[i] = ld_cv_u4(l_src_cur + i);
    }
    for (uint32_t j = i; j < count_s; j += bdim) {
      const uint4 vs = sc[j];
      st_wt_u4(p_dst_next + j, vs);
      oc[j] = vs;
    }
  }
  for (uint32_t j = i; j < count_r; j += bdim) {
    dp[j] = ld_cv_u4(l_src_cur + j);
  }
}

template <bool kPipelined, bool kUsePdl>
__global__ __launch_bounds__(512, 2) void tp2_all_gather_i32_u4_kernel(
    const uint4* inp,
    uint4* out,
    uint4* __restrict__ local_buf,
    uint4* __restrict__ peer_buf,
    uint8_t* __restrict__ local_flags,
    uint8_t* __restrict__ peer_flags,
    uint64_t* __restrict__ call_epoch_ptr,
    uint32_t* __restrict__ cta_done_ptr,
    uint32_t slot_stride_packs,
    uint32_t send_packs,
    uint32_t recv_packs,
    uint32_t own_out_base,
    uint32_t peer_out_base,
    uint32_t lane_packs,
    int num_chunks,
    bool skip_local_copy) {
  const uint32_t bid = static_cast<uint32_t>(blockIdx.x);
  const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
  const uint32_t bdim = static_cast<uint32_t>(blockDim.x);
  const uint32_t gdim = static_cast<uint32_t>(gridDim.x);

  uint64_t* const local_flag = flag_ptr_for_cta(local_flags, static_cast<int>(bid));
  uint64_t* const peer_flag = flag_ptr_for_cta(peer_flags, static_cast<int>(bid));

  const uint32_t chunk_packs = gdim * lane_packs;
  const uint32_t lane_slot_base = bid * lane_packs;
  const uint32_t stride2 = bdim * 2u;

#if __CUDA_ARCH__ >= 900
  if constexpr (kUsePdl) {
    asm volatile("griddepcontrol.wait;");
  }
#endif

  __shared__ uint64_t s_base_epoch;
  if (tid == 0u) {
    s_base_epoch = ld_cg_u64(call_epoch_ptr);
  }
  __syncthreads();
  const uint64_t base_epoch = s_base_epoch;

  uint4* const out_own = out + static_cast<size_t>(own_out_base);
  uint4* const out_peer = out + static_cast<size_t>(peer_out_base);
  uint64_t epoch_advance = static_cast<uint64_t>(num_chunks);

  if constexpr (!kPipelined) {
    for (int c = 0; c < num_chunks; ++c) {
      const uint64_t e = base_epoch + 1ull + static_cast<uint64_t>(c);
      const size_t slot_off =
          (e & 1ull) ? static_cast<size_t>(slot_stride_packs) : static_cast<size_t>(0);
      uint4* const p_dst = peer_buf + slot_off + lane_slot_base;
      const uint4* const l_src = local_buf + slot_off + lane_slot_base;
      const uint32_t in_start = static_cast<uint32_t>(c) * chunk_packs + lane_slot_base;

      // Phase 1: Push local rows over PCIe immediately so peer sees them ASAP.
      ag_i32_push_only_chunk(inp, p_dst, in_start, lane_packs, send_packs, tid, bdim, stride2);

      // Release peer flag before local HBM copy so local copy overlaps PCIe flight!
      __syncthreads();
      if (tid == 0u) {
        st_rel_sys_u64(peer_flag, e);
      }

      // Phase 2: Overlapped local HBM copy into out_rows[own_slice].
      if (!skip_local_copy) {
        ag_i32_copy_local_chunk(
            inp, out_own, in_start, lane_packs, send_packs, tid, bdim, stride2);
      }

      // Wait for peer's push.
      if (tid == 0u) {
        while (ld_acq_sys_u64(local_flag) < e) {
          // spin on local coherent flag
        }
      }
      __syncthreads();

      // Phase 3: Unpack peer rows from coherent local slab into out_rows[peer_slice].
      ag_i32_unpack_peer_chunk(
          out_peer, l_src, in_start, lane_packs, recv_packs, tid, bdim, stride2);
    }
  } else {
    // 4-subslot pipelined path (num_chunks = 2k >= 4): identical epoch/half-slab
    // contract as tp2_bulk_all_reduce_bf16_kernel<..., true>.
    const uint32_t half_slot_packs = slot_stride_packs >> 1;
    const uint32_t base_half = static_cast<uint32_t>((base_epoch + 1ull) & 1ull);
    auto subslot_off = [&](int chunk_idx) -> size_t {
      const uint32_t cu = static_cast<uint32_t>(chunk_idx);
      const uint32_t half_sel = base_half ^ ((cu >> 1) & 1u);
      const uint32_t sub_sel = cu & 1u;
      return static_cast<size_t>(half_sel) * static_cast<size_t>(slot_stride_packs) +
             static_cast<size_t>(sub_sel) * static_cast<size_t>(half_slot_packs);
    };

    // Prologue: push sub-chunks 0 and 1 back-to-back into free half H0.
    ag_i32_push_and_local_chunk(
        inp,
        out_own,
        peer_buf + subslot_off(0) + lane_slot_base,
        lane_slot_base,
        lane_packs,
        send_packs,
        skip_local_copy,
        tid,
        bdim,
        stride2);
    __syncthreads();
    if (tid == 0u) {
      st_rel_sys_u64(peer_flag, base_epoch + 1ull);
    }

    ag_i32_push_and_local_chunk(
        inp,
        out_own,
        peer_buf + subslot_off(1) + lane_slot_base,
        chunk_packs + lane_slot_base,
        lane_packs,
        send_packs,
        skip_local_copy,
        tid,
        bdim,
        stride2);
    __syncthreads();
    if (tid == 0u) {
      st_rel_sys_u64(peer_flag, base_epoch + 2ull);
      while (ld_acq_sys_u64(local_flag) < base_epoch + 1ull) {
        // Wait for peer's sub-chunk 0.
      }
    }
    __syncthreads();

    // Steady-state pipelined loop: overlap Push(c + 2) with Unpack(c).
    for (int c = 0; c < num_chunks - 2; ++c) {
      const int next = c + 2;
      const uint32_t in_start_next = static_cast<uint32_t>(next) * chunk_packs + lane_slot_base;
      const uint32_t in_start_cur = static_cast<uint32_t>(c) * chunk_packs + lane_slot_base;
      ag_i32_push_and_unpack_interleaved(
          inp,
          out_own,
          out_peer,
          peer_buf + subslot_off(next) + lane_slot_base,
          local_buf + subslot_off(c) + lane_slot_base,
          in_start_next,
          in_start_cur,
          lane_packs,
          send_packs,
          recv_packs,
          skip_local_copy,
          tid,
          bdim,
          stride2);
      __syncthreads();
      if (tid == 0u) {
        st_rel_sys_u64(peer_flag, base_epoch + 1ull + static_cast<uint64_t>(next));
        const uint64_t wait_e = base_epoch + 1ull + static_cast<uint64_t>(c + 1);
        while (ld_acq_sys_u64(local_flag) < wait_e) {
          // Wait for peer's sub-chunk c+1.
        }
      }
      __syncthreads();
    }

    // Epilogue: unpack final two sub-chunks (both live in the same 4 MiB half).
    const int c_penult = num_chunks - 2;
    ag_i32_unpack_peer_chunk(
        out_peer,
        local_buf + subslot_off(c_penult) + lane_slot_base,
        static_cast<uint32_t>(c_penult) * chunk_packs + lane_slot_base,
        lane_packs,
        recv_packs,
        tid,
        bdim,
        stride2);

    if (tid == 0u) {
      const uint64_t wait_last = base_epoch + static_cast<uint64_t>(num_chunks);
      while (ld_acq_sys_u64(local_flag) < wait_last) {
        // Wait for peer's final sub-chunk.
      }
    }
    __syncthreads();

    const int c_last = num_chunks - 1;
    ag_i32_unpack_peer_chunk(
        out_peer,
        local_buf + subslot_off(c_last) + lane_slot_base,
        static_cast<uint32_t>(c_last) * chunk_packs + lane_slot_base,
        lane_packs,
        recv_packs,
        tid,
        bdim,
        stride2);

    epoch_advance = static_cast<uint64_t>(num_chunks) +
                    static_cast<uint64_t>((num_chunks >> 1) & 1);
  }

  __syncthreads();
  if (tid == 0u) {
    const unsigned int prev = atomicAdd(cta_done_ptr, 1u);
    if (prev == gdim - 1u) {
      st_cg_u32(cta_done_ptr, 0u);
      st_cg_u64(call_epoch_ptr, base_epoch + epoch_advance);
      __threadfence();
    }
  }

#if __CUDA_ARCH__ >= 900
  if constexpr (kUsePdl) {
    __syncthreads();
    asm volatile("griddepcontrol.launch_dependents;");
  }
#endif
}

// ============================================================================
// Kernel 3c (Wave B11): Bit-Packed 3x21-bit in uint64_t TP=2 int32 Row AllGather
//   Maps idx in [-1, (1<<21)-2] -> v = uint32(idx + 1) in [0, (1<<21)-1].
//   Packs 3 contiguous warp tiles (96 uint4 = 384 int32 = 1536 B) into
//   2 contiguous warp tiles (64 uint4 = 1024 B) = exact -33.33% PCIe wire bytes!
//   Zero shared memory, zero warp shuffles, 100% coalesced 128-bit load/store.
// ============================================================================

__device__ __forceinline__ uint64_t ag_pack3x21(uint32_t x0, uint32_t x1, uint32_t x2) {
  const uint64_t a = static_cast<uint64_t>((x0 + 1u) & 0x1FFFFFu);
  const uint64_t b = static_cast<uint64_t>((x1 + 1u) & 0x1FFFFFu);
  const uint64_t c = static_cast<uint64_t>((x2 + 1u) & 0x1FFFFFu);
  return a | (b << 21) | (c << 42);
}

__device__ __forceinline__ void ag_unpack3x21(
    uint64_t w, uint32_t& x0, uint32_t& x1, uint32_t& x2) {
  x0 = static_cast<uint32_t>(w & 0x1FFFFFu) - 1u;
  x1 = static_cast<uint32_t>((w >> 21) & 0x1FFFFFu) - 1u;
  x2 = static_cast<uint32_t>((w >> 42) & 0x1FFFFFu) - 1u;
}

__device__ __forceinline__ void ag_pack_3u4_to_2u4_21b(
    uint4 a, uint4 b, uint4 c, uint4& w0, uint4& w1) {
  const uint64_t u0 = ag_pack3x21(a.x, a.y, a.z);
  const uint64_t u1 = ag_pack3x21(a.w, b.x, b.y);
  const uint64_t u2 = ag_pack3x21(b.z, b.w, c.x);
  const uint64_t u3 = ag_pack3x21(c.y, c.z, c.w);
  w0 = make_uint4(
      static_cast<uint32_t>(u0),
      static_cast<uint32_t>(u0 >> 32),
      static_cast<uint32_t>(u1),
      static_cast<uint32_t>(u1 >> 32));
  w1 = make_uint4(
      static_cast<uint32_t>(u2),
      static_cast<uint32_t>(u2 >> 32),
      static_cast<uint32_t>(u3),
      static_cast<uint32_t>(u3 >> 32));
}

__device__ __forceinline__ void ag_unpack_2u4_to_3u4_21b(
    uint4 w0, uint4 w1, uint4& a, uint4& b, uint4& c) {
  const uint64_t u0 = static_cast<uint64_t>(w0.x) | (static_cast<uint64_t>(w0.y) << 32);
  const uint64_t u1 = static_cast<uint64_t>(w0.z) | (static_cast<uint64_t>(w0.w) << 32);
  const uint64_t u2 = static_cast<uint64_t>(w1.x) | (static_cast<uint64_t>(w1.y) << 32);
  const uint64_t u3 = static_cast<uint64_t>(w1.z) | (static_cast<uint64_t>(w1.w) << 32);
  ag_unpack3x21(u0, a.x, a.y, a.z);
  ag_unpack3x21(u1, a.w, b.x, b.y);
  ag_unpack3x21(u2, b.z, b.w, c.x);
  ag_unpack3x21(u3, c.y, c.z, c.w);
}

__device__ __forceinline__ void ag_i32_packed_push_wblock(
    const uint4* inp,
    uint4* out_own,
    uint4* p_dst,
    uint32_t raw_base,
    uint32_t wire_base,
    uint32_t send_packs,
    bool do_local_copy,
    uint32_t lane) {
  if (raw_base >= send_packs) return;
  const uint32_t p0 = raw_base + lane;
  const uint32_t p1 = raw_base + 32u + lane;
  const uint32_t p2 = raw_base + 64u + lane;
  uint4 a, b, c;
  if (raw_base + 96u <= send_packs) {
    a = inp[p0];
    b = inp[p1];
    c = inp[p2];
    if (do_local_copy) {
      out_own[p0] = a;
      out_own[p1] = b;
      out_own[p2] = c;
    }
  } else {
    a = make_uint4(0u, 0u, 0u, 0u);
    b = make_uint4(0u, 0u, 0u, 0u);
    c = make_uint4(0u, 0u, 0u, 0u);
    if (p0 < send_packs) {
      a = inp[p0];
      if (do_local_copy) out_own[p0] = a;
    }
    if (p1 < send_packs) {
      b = inp[p1];
      if (do_local_copy) out_own[p1] = b;
    }
    if (p2 < send_packs) {
      c = inp[p2];
      if (do_local_copy) out_own[p2] = c;
    }
  }
  uint4 w0, w1;
  ag_pack_3u4_to_2u4_21b(a, b, c, w0, w1);
  st_wt_u4(p_dst + wire_base + lane, w0);
  st_wt_u4(p_dst + wire_base + 32u + lane, w1);
}

__device__ __forceinline__ void ag_i32_packed_unpack_wblock(
    uint4* out_peer,
    const uint4* l_src,
    uint32_t raw_base,
    uint32_t wire_base,
    uint32_t recv_packs,
    uint32_t lane) {
  if (raw_base >= recv_packs) return;
  const uint4 w0 = ld_cv_u4(l_src + wire_base + lane);
  const uint4 w1 = ld_cv_u4(l_src + wire_base + 32u + lane);
  uint4 a, b, c;
  ag_unpack_2u4_to_3u4_21b(w0, w1, a, b, c);
  const uint32_t p0 = raw_base + lane;
  const uint32_t p1 = raw_base + 32u + lane;
  const uint32_t p2 = raw_base + 64u + lane;
  if (raw_base + 96u <= recv_packs) {
    out_peer[p0] = a;
    out_peer[p1] = b;
    out_peer[p2] = c;
  } else {
    if (p0 < recv_packs) out_peer[p0] = a;
    if (p1 < recv_packs) out_peer[p1] = b;
    if (p2 < recv_packs) out_peer[p2] = c;
  }
}

template <bool kPipelined, bool kUsePdl>
__global__ __launch_bounds__(512, 2) void tp2_all_gather_i32_packed_u4_kernel(
    const uint4* inp,
    uint4* out,
    uint4* __restrict__ local_buf,
    uint4* __restrict__ peer_buf,
    uint8_t* __restrict__ local_flags,
    uint8_t* __restrict__ peer_flags,
    uint64_t* __restrict__ call_epoch_ptr,
    uint32_t* __restrict__ cta_done_ptr,
    uint32_t slot_stride_packs,
    uint32_t send_packs,
    uint32_t recv_packs,
    uint32_t own_out_base,
    uint32_t peer_out_base,
    uint32_t lane_wblocks,
    int num_chunks,
    bool skip_local_copy) {
  const uint32_t bid = static_cast<uint32_t>(blockIdx.x);
  const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
  const uint32_t bdim = static_cast<uint32_t>(blockDim.x);
  const uint32_t gdim = static_cast<uint32_t>(gridDim.x);
  const uint32_t lane = tid & 31u;
  const uint32_t warp_id = tid >> 5;
  const uint32_t num_warps = bdim >> 5;

  uint64_t* const local_flag = flag_ptr_for_cta(local_flags, static_cast<int>(bid));
  uint64_t* const peer_flag = flag_ptr_for_cta(peer_flags, static_cast<int>(bid));

  const uint32_t chunk_wblocks = gdim * lane_wblocks;
  const uint32_t lane_wb_base = bid * lane_wblocks;
  const uint32_t lane_wire_base = lane_wb_base * 64u;
  const uint32_t stride2 = bdim * 2u;

#if __CUDA_ARCH__ >= 900
  if constexpr (kUsePdl) {
    asm volatile("griddepcontrol.wait;");
  }
#endif

  __shared__ uint64_t s_base_epoch;
  if (tid == 0u) {
    s_base_epoch = ld_cg_u64(call_epoch_ptr);
  }
  __syncthreads();
  const uint64_t base_epoch = s_base_epoch;

  uint4* const out_own = out + static_cast<size_t>(own_out_base);
  uint4* const out_peer = out + static_cast<size_t>(peer_out_base);
  uint64_t epoch_advance = static_cast<uint64_t>(num_chunks);

  if constexpr (!kPipelined) {
    for (int c = 0; c < num_chunks; ++c) {
      const uint64_t e = base_epoch + 1ull + static_cast<uint64_t>(c);
      const size_t slot_off =
          (e & 1ull) ? static_cast<size_t>(slot_stride_packs) : static_cast<size_t>(0);
      uint4* const p_dst = peer_buf + slot_off + lane_wire_base;
      const uint4* const l_src = local_buf + slot_off + lane_wire_base;
      const uint32_t wb_start = static_cast<uint32_t>(c) * chunk_wblocks + lane_wb_base;

      // Phase 1: Pack & push local indices over PCIe immediately (33.3% fewer wire bytes).
      for (uint32_t wb = warp_id; wb < lane_wblocks; wb += num_warps) {
        ag_i32_packed_push_wblock(
            inp, out_own, p_dst,
            (wb_start + wb) * 96u, wb * 64u, send_packs, false, lane);
      }

      __syncthreads();
      if (tid == 0u) {
        st_rel_sys_u64(peer_flag, e);
      }

      // Phase 2: Overlapped local HBM copy while packed payload flies over PCIe.
      if (!skip_local_copy) {
        ag_i32_copy_local_chunk(
            inp, out_own, wb_start * 96u, lane_wblocks * 96u, send_packs, tid, bdim, stride2);
      }

      if (tid == 0u) {
        while (ld_acq_sys_u64(local_flag) < e) {
        }
      }
      __syncthreads();

      // Phase 3: Unpack peer 3x21b payload into out_rows[peer_slice].
      for (uint32_t wb = warp_id; wb < lane_wblocks; wb += num_warps) {
        ag_i32_packed_unpack_wblock(
            out_peer, l_src, (wb_start + wb) * 96u, wb * 64u, recv_packs, lane);
      }
    }
  } else {
    // 4-subslot pipelined path (num_chunks = 2k >= 4): identical epoch/half-slab
    // contract as tp2_all_gather_i32_u4_kernel<true, ...>.
    const uint32_t half_slot_packs = slot_stride_packs >> 1;
    const uint32_t base_half = static_cast<uint32_t>((base_epoch + 1ull) & 1ull);
    auto subslot_off = [&](int chunk_idx) -> size_t {
      const uint32_t cu = static_cast<uint32_t>(chunk_idx);
      const uint32_t half_sel = base_half ^ ((cu >> 1) & 1u);
      const uint32_t sub_sel = cu & 1u;
      return static_cast<size_t>(half_sel) * static_cast<size_t>(slot_stride_packs) +
             static_cast<size_t>(sub_sel) * static_cast<size_t>(half_slot_packs);
    };

    const bool do_local = !skip_local_copy;

    // Prologue: push sub-chunks 0 and 1 back-to-back into free half H0.
    {
      uint4* const p_dst0 = peer_buf + subslot_off(0) + lane_wire_base;
      for (uint32_t wb = warp_id; wb < lane_wblocks; wb += num_warps) {
        ag_i32_packed_push_wblock(
            inp, out_own, p_dst0, (lane_wb_base + wb) * 96u, wb * 64u, send_packs, do_local, lane);
      }
    }
    __syncthreads();
    if (tid == 0u) {
      st_rel_sys_u64(peer_flag, base_epoch + 1ull);
    }

    {
      uint4* const p_dst1 = peer_buf + subslot_off(1) + lane_wire_base;
      const uint32_t wb1 = chunk_wblocks + lane_wb_base;
      for (uint32_t wb = warp_id; wb < lane_wblocks; wb += num_warps) {
        ag_i32_packed_push_wblock(
            inp, out_own, p_dst1, (wb1 + wb) * 96u, wb * 64u, send_packs, do_local, lane);
      }
    }
    __syncthreads();
    if (tid == 0u) {
      st_rel_sys_u64(peer_flag, base_epoch + 2ull);
      while (ld_acq_sys_u64(local_flag) < base_epoch + 1ull) {
      }
    }
    __syncthreads();

    // Steady-state pipelined loop: overlap Push(c + 2) with Unpack(c).
    for (int c = 0; c < num_chunks - 2; ++c) {
      const int next = c + 2;
      uint4* const p_dst_next = peer_buf + subslot_off(next) + lane_wire_base;
      const uint4* const l_src_cur = local_buf + subslot_off(c) + lane_wire_base;
      const uint32_t wb_next = static_cast<uint32_t>(next) * chunk_wblocks + lane_wb_base;
      const uint32_t wb_cur = static_cast<uint32_t>(c) * chunk_wblocks + lane_wb_base;

      for (uint32_t wb = warp_id; wb < lane_wblocks; wb += num_warps) {
        ag_i32_packed_push_wblock(
            inp, out_own, p_dst_next, (wb_next + wb) * 96u, wb * 64u, send_packs, do_local, lane);
        ag_i32_packed_unpack_wblock(
            out_peer, l_src_cur, (wb_cur + wb) * 96u, wb * 64u, recv_packs, lane);
      }
      __syncthreads();
      if (tid == 0u) {
        st_rel_sys_u64(peer_flag, base_epoch + 1ull + static_cast<uint64_t>(next));
        const uint64_t wait_e = base_epoch + 1ull + static_cast<uint64_t>(c + 1);
        while (ld_acq_sys_u64(local_flag) < wait_e) {
        }
      }
      __syncthreads();
    }

    // Epilogue: unpack final two sub-chunks.
    const int c_penult = num_chunks - 2;
    {
      const uint4* const l_src_p = local_buf + subslot_off(c_penult) + lane_wire_base;
      const uint32_t wb_p = static_cast<uint32_t>(c_penult) * chunk_wblocks + lane_wb_base;
      for (uint32_t wb = warp_id; wb < lane_wblocks; wb += num_warps) {
        ag_i32_packed_unpack_wblock(
            out_peer, l_src_p, (wb_p + wb) * 96u, wb * 64u, recv_packs, lane);
      }
    }

    if (tid == 0u) {
      const uint64_t wait_last = base_epoch + static_cast<uint64_t>(num_chunks);
      while (ld_acq_sys_u64(local_flag) < wait_last) {
      }
    }
    __syncthreads();

    const int c_last = num_chunks - 1;
    {
      const uint4* const l_src_l = local_buf + subslot_off(c_last) + lane_wire_base;
      const uint32_t wb_l = static_cast<uint32_t>(c_last) * chunk_wblocks + lane_wb_base;
      for (uint32_t wb = warp_id; wb < lane_wblocks; wb += num_warps) {
        ag_i32_packed_unpack_wblock(
            out_peer, l_src_l, (wb_l + wb) * 96u, wb * 64u, recv_packs, lane);
      }
    }

    epoch_advance = static_cast<uint64_t>(num_chunks) +
                    static_cast<uint64_t>((num_chunks >> 1) & 1);
  }

  __syncthreads();
  if (tid == 0u) {
    const unsigned int prev = atomicAdd(cta_done_ptr, 1u);
    if (prev == gdim - 1u) {
      st_cg_u32(cta_done_ptr, 0u);
      st_cg_u64(call_epoch_ptr, base_epoch + epoch_advance);
      __threadfence();
    }
  }

#if __CUDA_ARCH__ >= 900
  if constexpr (kUsePdl) {
    __syncthreads();
    asm volatile("griddepcontrol.launch_dependents;");
  }
#endif
}
//   Stage 1: grid=(M, S), block=256, <= 8.5 KiB SMEM, 0 spills.
//            Pass 1 computes exact online (max, sumexp), draft_logit,
//            Philox-4x32-10 Gumbel-max, and 2048-bin top-11-bit ordered-float
//            histogram; refines to 22-bit / 32-bit exact threshold when needed
//            (incl. exact ascending-gid tie handling on all-equal inputs).
//            Writes partials to exclusively-owned local_slot[base_epoch & 1].
//   Stage 2: grid=min(M, kMaxCTAs), block=128, <= 4.2 KiB SMEM, 0 spills.
//            Merges S local splits via 7-step 128-elem bitonic merge, pushes
//            800 B/row Top64RowPayload over PCIe IPC into slot[(base_epoch+1)&1],
//            merges local + peer into all 7 exact output tensors, advances epoch.
// ============================================================================

struct alignas(16) Top64SplitPartial {
  float max_val;
  float sumexp;
  float draft_logit;
  float gumbel_val;
  int64_t gumbel_id;
  uint64_t pad0;
  uint32_t top_keys[64];
  uint32_t top_rels[64];
};
static_assert(sizeof(Top64SplitPartial) == 544, "Top64SplitPartial size mismatch");
static_assert(sizeof(Top64SplitPartial) % 16 == 0, "Top64SplitPartial must be 16B aligned");

struct alignas(16) Top64RowPayload {
  float max_val;
  float sumexp;
  float draft_logit;
  float gumbel_val;
  int64_t gumbel_id;
  uint64_t pad0;
  float top_vals[64];
  int64_t top_ids[64];
};
static_assert(sizeof(Top64RowPayload) == 800, "Top64RowPayload size mismatch");
static_assert(sizeof(Top64RowPayload) % 16 == 0, "Top64RowPayload must be 16B aligned");
static constexpr uint32_t kTop64PayloadPacks =
    static_cast<uint32_t>(sizeof(Top64RowPayload) / 16u);
static constexpr int64_t kInvalidTokenId = 0x7fffffffffffffffll;

__device__ __forceinline__ float neg_inf_f() {
  return __int_as_float(static_cast<int>(0xff800000u));
}

__device__ __forceinline__ float pos_inf_f() {
  return __int_as_float(static_cast<int>(0x7f800000u));
}

__device__ __forceinline__ __nv_bfloat16 neg_inf_bf16() {
  const uint16_t bits = 0xff80u;
  __nv_bfloat16 out;
  memcpy(&out, &bits, sizeof(uint16_t));
  return out;
}

template <typename T>
__device__ __forceinline__ float logit_to_float(T v);

template <>
__device__ __forceinline__ float logit_to_float<float>(float v) {
  return v;
}

template <>
__device__ __forceinline__ float logit_to_float<__nv_bfloat16>(__nv_bfloat16 v) {
  return __bfloat162float(v);
}

__device__ __forceinline__ float2 bf16x2_u32_to_float2(uint32_t w) {
  __nv_bfloat162 h2;
  memcpy(&h2, &w, sizeof(uint32_t));
  return __bfloat1622float2(h2);
}

__device__ __forceinline__ int64_t load_index_i32_or_i64(
    const void* ptr, int64_t idx, bool is_i64) {
  return is_i64
      ? reinterpret_cast<const int64_t*>(ptr)[idx]
      : static_cast<int64_t>(reinterpret_cast<const int32_t*>(ptr)[idx]);
}

__device__ __forceinline__ void store_index_i32_or_i64(
    void* ptr, int64_t idx, int64_t val, bool is_i64) {
  if (is_i64) {
    reinterpret_cast<int64_t*>(ptr)[idx] = val;
  } else {
    reinterpret_cast<int32_t*>(ptr)[idx] = static_cast<int32_t>(val);
  }
}

__device__ __forceinline__ uint32_t flan_hash_u32(
    int64_t a, int64_t b, uint32_t salt) {
  const uint64_t ua = static_cast<uint64_t>(a);
  const uint64_t ub = static_cast<uint64_t>(b);
  const uint32_t lo_a = static_cast<uint32_t>(ua & 0xffffffffull);
  const uint32_t hi_a = static_cast<uint32_t>((ua >> 32) & 0xffffffffull);
  const uint32_t lo_b = static_cast<uint32_t>(ub & 0xffffffffull);
  uint32_t h = lo_a ^ (hi_a * 0x45D9F3Bu) ^ (lo_b * 0x119DE1F3u) ^ salt;
  h = ((h >> 16) ^ h) * 0x45D9F3Bu;
  h = ((h >> 16) ^ h) * 0x45D9F3Bu;
  h = (h >> 16) ^ h;
  return h;
}

__device__ __forceinline__ float flan_uniform_open01(
    int64_t a, int64_t b, uint32_t salt) {
  const uint32_t h = flan_hash_u32(a, b, salt);
  // 23-bit midpoint uniform in [2^-24, 1 - 2^-24] (exact in FP32, strictly in (0, 1)).
  return (static_cast<float>(h >> 9) + 0.5f) * (1.0f / 8388608.0f);
}

__device__ __forceinline__ float block64_max(float x, float* s_warp_f) {
  const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
  const uint32_t lane = tid & 31u;
  const uint32_t warp = tid >> 5u;
  float v = x;
#pragma unroll
  for (int d = 16; d > 0; d >>= 1) {
    v = fmaxf(v, __shfl_down_sync(0xffffffffu, v, d));
  }
  if (lane == 0u) s_warp_f[warp] = v;
  __syncthreads();
  const float mx = fmaxf(s_warp_f[0], s_warp_f[1]);
  __syncthreads();
  return mx;
}

__device__ __forceinline__ float block64_sum(float x, float* s_warp_f) {
  const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
  const uint32_t lane = tid & 31u;
  const uint32_t warp = tid >> 5u;
  float v = x;
#pragma unroll
  for (int d = 16; d > 0; d >>= 1) {
    v += __shfl_down_sync(0xffffffffu, v, d);
  }
  if (lane == 0u) s_warp_f[warp] = v;
  __syncthreads();
  const float total = s_warp_f[0] + s_warp_f[1];
  __syncthreads();
  return total;
}

__device__ __forceinline__ float block64_scan_incl(float x, float* s_warp_f) {
  const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
  const uint32_t lane = tid & 31u;
  const uint32_t warp = tid >> 5u;
  float v = x;
#pragma unroll
  for (int d = 1; d < 32; d <<= 1) {
    const float n = __shfl_up_sync(0xffffffffu, v, d);
    if (lane >= static_cast<uint32_t>(d)) v += n;
  }
  if (lane == 31u && warp == 0u) {
    s_warp_f[0] = v;
  }
  __syncthreads();
  if (warp == 1u) {
    v += s_warp_f[0];
  }
  __syncthreads();
  return v;
}

__device__ __forceinline__ uint32_t float_to_ordered_u32(float x) {
  uint32_t u;
  memcpy(&u, &x, sizeof(uint32_t));
  // Canonicalize -0.0f to +0.0f so both share the exact same key (0x80000000u).
  if (x == 0.0f) u = 0u;
  const uint32_t mask = (u & 0x80000000u) ? 0xffffffffu : 0x80000000u;
  return u ^ mask;
}

__device__ __forceinline__ float ordered_u32_to_float(uint32_t k) {
  const uint32_t mask = (k & 0x80000000u) ? 0x80000000u : 0xffffffffu;
  const uint32_t u = k ^ mask;
  float f;
  memcpy(&f, &u, sizeof(float));
  return f;
}

__device__ __forceinline__ uint4 philox4x32_10(uint64_t seed, uint64_t quad_idx) {
  uint32_t k0 = static_cast<uint32_t>(seed & 0xffffffffull);
  uint32_t k1 = static_cast<uint32_t>(seed >> 32);
  uint32_t c0 = static_cast<uint32_t>(quad_idx & 0xffffffffull);
  uint32_t c1 = static_cast<uint32_t>(quad_idx >> 32);
  uint32_t c2 = 0u;
  uint32_t c3 = 0u;

  static constexpr uint32_t kM0 = 0xD2511F53u;
  static constexpr uint32_t kM1 = 0xCD9E8D57u;
  static constexpr uint32_t kW0 = 0x9E3779B9u;
  static constexpr uint32_t kW1 = 0xBB67AE85u;

#pragma unroll
  for (int r = 0; r < 10; ++r) {
    const uint32_t hi0 = __umulhi(kM0, c0);
    const uint32_t lo0 = kM0 * c0;
    const uint32_t hi1 = __umulhi(kM1, c2);
    const uint32_t lo1 = kM1 * c2;
    c0 = hi1 ^ c1 ^ k0;
    c1 = lo1;
    c2 = hi0 ^ c3 ^ k1;
    c3 = lo0;
    k0 += kW0;
    k1 += kW1;
  }
  return make_uint4(c0, c1, c2, c3);
}

__device__ __forceinline__ uint32_t philox_lane_u32(uint4 r, uint32_t lane) {
  return (lane == 0u) ? r.x : ((lane == 1u) ? r.y : ((lane == 2u) ? r.z : r.w));
}

__device__ __forceinline__ float gumbel_from_u32(uint32_t r) {
  // 23-bit midpoint uniform in [2^-24, 1 - 2^-24] (exact in FP32, strictly in (0, 1)).
  const float u = (static_cast<float>(r >> 9) + 0.5f) * (1.0f / 8388608.0f);
  return -logf(-logf(u));
}

__device__ __forceinline__ float transform_logit(
    float v, float scale, float soft_cap, float temp) {
  if (isnan(v) || (isinf(v) && v > 0.0f)) {
    return pos_inf_f();
  }
  if (v <= neg_inf_f()) {
    return neg_inf_f();
  }
  if (soft_cap > 0.0f) {
    v = soft_cap * tanhf(v / soft_cap);
  }
  if (scale != 1.0f) {
    v *= scale;
  }
  const float s = v / temp;
  if (isnan(s) || (isinf(s) && s > 0.0f)) {
    return pos_inf_f();
  }
  return s;
}

__device__ __forceinline__ void online_lse_update(
    float s, float& t_max, float& t_sumexp) {
  if (!isfinite(s)) {
    if (isnan(s) || s > 0.0f) {
      t_max = pos_inf_f();
      t_sumexp = 0.0f;
    }
    return;
  }
  if (isinf(t_max) && t_max > 0.0f) {
    return;
  }
  if (s > t_max) {
    t_sumexp = (t_max > neg_inf_f()) ? (t_sumexp * expf(t_max - s) + 1.0f) : 1.0f;
    t_max = s;
  } else {
    t_sumexp += expf(s - t_max);
  }
}

__device__ __forceinline__ void gumbel_update(
    float raw_v, float s, uint32_t r_u32, int64_t gid,
    float& best_val, int64_t& best_id) {
  if (!isfinite(raw_v) || raw_v <= -1e30f || !isfinite(s) || s <= -1e30f) {
    return;
  }
  const float sg = s + gumbel_from_u32(r_u32);
  if (!isfinite(sg)) {
    return;
  }
  if (best_id == kInvalidTokenId || sg > best_val || (sg == best_val && gid < best_id)) {
    best_val = sg;
    best_id = gid;
  }
}

__device__ __forceinline__ uint32_t block_scan_excl_256(
    uint32_t val, uint32_t* s_warp_sums, uint32_t* out_total) {
  const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
  const uint32_t lane = tid & 31u;
  const uint32_t warp = tid >> 5u;

  uint32_t x = val;
#pragma unroll
  for (int delta = 1; delta < 32; delta <<= 1) {
    const uint32_t n = __shfl_up_sync(0xffffffffu, x, delta);
    if (lane >= static_cast<uint32_t>(delta)) x += n;
  }
  const uint32_t warp_excl = x - val;
  if (lane == 31u) {
    s_warp_sums[warp] = x;
  }
  __syncthreads();

  if (warp == 0u) {
    const uint32_t wv = (lane < 8u) ? s_warp_sums[lane] : 0u;
    uint32_t wx = wv;
#pragma unroll
    for (int delta = 1; delta < 8; delta <<= 1) {
      const uint32_t n = __shfl_up_sync(0xffffffffu, wx, delta);
      if (lane >= static_cast<uint32_t>(delta)) wx += n;
    }
    if (lane < 8u) {
      s_warp_sums[lane] = wx - wv;
    }
    if (lane == 7u) {
      s_warp_sums[8] = wx;
    }
  }
  __syncthreads();

  if (out_total != nullptr) {
    *out_total = s_warp_sums[8];
  }
  return warp_excl + s_warp_sums[warp];
}

__device__ __forceinline__ void find_hist_bin_desc_2048(
    const uint32_t* s_hist,
    uint32_t k_target,
    uint32_t* s_warp_sums,
    uint32_t* s_out_bin,
    uint32_t* s_out_above,
    uint32_t* s_out_cnt) {
  const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
  const uint32_t rev_base = tid * 8u;
  uint32_t local_sum = 0u;
#pragma unroll
  for (uint32_t k = 0u; k < 8u; ++k) {
    local_sum += s_hist[2047u - (rev_base + k)];
  }
  const uint32_t excl = block_scan_excl_256(local_sum, s_warp_sums, nullptr);
  uint32_t running = excl;
#pragma unroll
  for (uint32_t k = 0u; k < 8u; ++k) {
    const uint32_t b = 2047u - (rev_base + k);
    const uint32_t c = s_hist[b];
    if (running < k_target && running + c >= k_target) {
      *s_out_bin = b;
      *s_out_above = running;
      *s_out_cnt = c;
    }
    running += c;
  }
  __syncthreads();
}

__device__ __forceinline__ void bitonic_sort_256_key_rel(
    uint32_t* s_key, uint32_t* s_rel) {
  const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
  for (uint32_t k = 2u; k <= 256u; k <<= 1u) {
    for (uint32_t j = k >> 1u; j > 0u; j >>= 1u) {
      const uint32_t ixj = tid ^ j;
      if (ixj > tid) {
        const bool asc_dir = ((tid & k) == 0u);
        const uint32_t ka = s_key[tid];
        const uint32_t ra = s_rel[tid];
        const uint32_t kb = s_key[ixj];
        const uint32_t rb = s_rel[ixj];
        const bool a_before_b = (ka > kb) || (ka == kb && ra < rb);
        if (asc_dir ? !a_before_b : a_before_b) {
          s_key[tid] = kb;
          s_rel[tid] = rb;
          s_key[ixj] = ka;
          s_rel[ixj] = ra;
        }
      }
      __syncthreads();
    }
  }
}

__device__ __forceinline__ void bitonic_merge_128_key_rel(
    uint32_t* s_key, uint32_t* s_rel) {
  const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
  for (uint32_t j = 64u; j > 0u; j >>= 1u) {
    const uint32_t ixj = tid ^ j;
    if (ixj > tid) {
      const uint32_t ka = s_key[tid];
      const uint32_t ra = s_rel[tid];
      const uint32_t kb = s_key[ixj];
      const uint32_t rb = s_rel[ixj];
      const bool a_before_b = (ka > kb) || (ka == kb && ra < rb);
      if (!a_before_b) {
        s_key[tid] = kb;
        s_rel[tid] = rb;
        s_key[ixj] = ka;
        s_rel[ixj] = ra;
      }
    }
    __syncthreads();
  }
}

__device__ __forceinline__ void bitonic_merge_128_val_id(
    float* s_val, int64_t* s_id) {
  const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
  for (uint32_t j = 64u; j > 0u; j >>= 1u) {
    const uint32_t ixj = tid ^ j;
    if (ixj > tid) {
      const float va = s_val[tid];
      const int64_t ia = s_id[tid];
      const float vb = s_val[ixj];
      const int64_t ib = s_id[ixj];
      const bool a_before_b = (va > vb) || (va == vb && ia < ib);
      if (!a_before_b) {
        s_val[tid] = vb;
        s_id[tid] = ib;
        s_val[ixj] = va;
        s_id[ixj] = ia;
      }
    }
    __syncthreads();
  }
}

template <typename LogitT>
__global__ __launch_bounds__(256, 2) void tp2_dist_top64_stage1_kernel(
    const LogitT* __restrict__ logits_local,
    const float* __restrict__ temperatures,
    const int64_t* __restrict__ draft_ids,
    const int64_t* __restrict__ seeds,
    uint4* __restrict__ local_buf,
    const uint64_t* __restrict__ call_epoch_ptr,
    uint32_t slot_stride_packs,
    int64_t v_local,
    int64_t valid_cols,
    int64_t vocab_start,
    int64_t split_elems,
    int num_splits,
    float scale,
    float soft_cap) {
  const int m = static_cast<int>(blockIdx.x);
  const int s_idx = static_cast<int>(blockIdx.y);
  const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
  const uint32_t lane = tid & 31u;
  const uint32_t warp = tid >> 5u;

  __shared__ union {
    uint32_t hist[2048];
    struct {
      uint32_t key[256];
      uint32_t rel[256];
    } cand;
  } s_work;
  __shared__ uint32_t s_warp_sums[9];
  __shared__ float s_warp_f[8];
  __shared__ int64_t s_warp_i[8];
  __shared__ uint64_t s_base_epoch;
  __shared__ uint32_t s_found_bin;
  __shared__ uint32_t s_found_above;
  __shared__ uint32_t s_found_cnt;
  __shared__ uint32_t s_gt_cnt;
  __shared__ uint32_t s_eq_cnt;

  if (tid == 0u) {
    s_base_epoch = ld_cg_u64(call_epoch_ptr);
  }
  __syncthreads();

  const size_t scratch_slot_off =
      (s_base_epoch & 1ull) ? static_cast<size_t>(slot_stride_packs) : static_cast<size_t>(0);
  Top64SplitPartial* const partial_out =
      reinterpret_cast<Top64SplitPartial*>(local_buf + scratch_slot_off) +
      static_cast<size_t>(m) * static_cast<size_t>(num_splits) +
      static_cast<size_t>(s_idx);

  const int64_t j_raw0 = static_cast<int64_t>(s_idx) * split_elems;
  const int64_t j_raw1 = static_cast<int64_t>(s_idx + 1) * split_elems;
  const int64_t j_start = (j_raw0 < v_local) ? j_raw0 : v_local;
  const int64_t j_end = (j_raw1 < v_local) ? j_raw1 : v_local;
  const int64_t j_valid_end = (j_end < valid_cols) ? j_end : valid_cols;
  const int64_t n_valid = (j_valid_end > j_start) ? (j_valid_end - j_start) : 0ll;

  if (n_valid == 0ll) {
    if (tid == 0u) {
      partial_out->max_val = neg_inf_f();
      partial_out->sumexp = 0.0f;
      partial_out->draft_logit = neg_inf_f();
      partial_out->gumbel_val = neg_inf_f();
      partial_out->gumbel_id = kInvalidTokenId;
      partial_out->pad0 = 0ull;
    }
    if (tid < 64u) {
      partial_out->top_keys[tid] = 0u;
      partial_out->top_rels[tid] = 0xffffffffu;
    }
    return;
  }

  const LogitT* const row_ptr =
      logits_local + static_cast<size_t>(m) * static_cast<size_t>(v_local);
  const float temp = temperatures[m];
  const uint64_t seed = static_cast<uint64_t>(seeds[m]);

  // Zero 2048-bin histogram when n_valid > 256 (otherwise collect directly!).
  const bool use_hist = (n_valid > 256ll);
  if (use_hist) {
#pragma unroll
    for (uint32_t k = 0u; k < 8u; ++k) {
      s_work.hist[tid + k * 256u] = 0u;
    }
  } else {
    s_work.cand.key[tid] = 0u;
    s_work.cand.rel[tid] = 0xffffffffu;
  }
  __syncthreads();

  // Exact O(1) draft_logit lookup if draft_ids[m] lies in this split.
  // Also broadcast draft_id_m so the single-pass Gumbel-Max scan excludes
  // gid == draft_id_m on MTP draft slots (draft_id_m >= 0), making out_gumbel_id[m]
  // an exact sample from the one-hot residual p_target \ {draft_id_m} (and from
  // full p_target when draft_id_m < 0 on bonus/non-spec rows) with zero collisions!
  const int64_t draft_id_m = draft_ids[m];
  float draft_s = neg_inf_f();
  if (tid == 0u) {
    if (draft_id_m >= vocab_start + j_start && draft_id_m < vocab_start + j_valid_end) {
      draft_s = transform_logit(
          logit_to_float(row_ptr[draft_id_m - vocab_start]), scale, soft_cap, temp);
    }
  }

  // Pass 1: Single streaming pass computing exact online (max, sumexp),
  // Philox-4x32-10 Gumbel-max, and top-11-bit histogram (or direct collect if <= 256).
  float t_max = neg_inf_f();
  float t_sumexp = 0.0f;
  float t_gval = neg_inf_f();
  int64_t t_gid = kInvalidTokenId;

  constexpr int64_t kVecMask = std::is_same_v<LogitT, float> ? 3ll : 7ll;
  const bool can_vec =
      ((reinterpret_cast<uintptr_t>(row_ptr) & 15u) == 0u) &&
      ((j_start & kVecMask) == 0ll) &&
      ((vocab_start & kVecMask) == 0ll);
  const int64_t j_vec_end = can_vec ? (j_valid_end & ~kVecMask) : j_start;

  if (can_vec && j_vec_end > j_start) {
    const uint64_t vstart_q = static_cast<uint64_t>(vocab_start) >> 2;
    if constexpr (std::is_same_v<LogitT, float>) {
      const float4* const row_f4 = reinterpret_cast<const float4*>(row_ptr);
      const int64_t q_start = j_start >> 2;
      const int64_t q_end = j_vec_end >> 2;
      for (int64_t q = q_start + static_cast<int64_t>(tid); q < q_end; q += 256ll) {
        const float4 v4 = row_f4[q];
        const uint4 r4 = philox4x32_10(seed, vstart_q + static_cast<uint64_t>(q));
        const int64_t j0 = q << 2;
        const int64_t g0 = vocab_start + j0;

        const float s0 = transform_logit(v4.x, scale, soft_cap, temp);
        const float s1 = transform_logit(v4.y, scale, soft_cap, temp);
        const float s2 = transform_logit(v4.z, scale, soft_cap, temp);
        const float s3 = transform_logit(v4.w, scale, soft_cap, temp);

        online_lse_update(s0, t_max, t_sumexp);
        online_lse_update(s1, t_max, t_sumexp);
        online_lse_update(s2, t_max, t_sumexp);
        online_lse_update(s3, t_max, t_sumexp);

        if (g0 + 0ll != draft_id_m) gumbel_update(v4.x, s0, r4.x, g0 + 0ll, t_gval, t_gid);
        if (g0 + 1ll != draft_id_m) gumbel_update(v4.y, s1, r4.y, g0 + 1ll, t_gval, t_gid);
        if (g0 + 2ll != draft_id_m) gumbel_update(v4.z, s2, r4.z, g0 + 2ll, t_gval, t_gid);
        if (g0 + 3ll != draft_id_m) gumbel_update(v4.w, s3, r4.w, g0 + 3ll, t_gval, t_gid);

        const uint32_t k0 = float_to_ordered_u32(s0);
        const uint32_t k1 = float_to_ordered_u32(s1);
        const uint32_t k2 = float_to_ordered_u32(s2);
        const uint32_t k3 = float_to_ordered_u32(s3);

        if (use_hist) {
          atomicAdd(&s_work.hist[k0 >> 21], 1u);
          atomicAdd(&s_work.hist[k1 >> 21], 1u);
          atomicAdd(&s_work.hist[k2 >> 21], 1u);
          atomicAdd(&s_work.hist[k3 >> 21], 1u);
        } else {
          const uint32_t base = static_cast<uint32_t>(j0 - j_start);
          s_work.cand.key[base + 0u] = k0;
          s_work.cand.rel[base + 0u] = static_cast<uint32_t>(j0 + 0ll);
          s_work.cand.key[base + 1u] = k1;
          s_work.cand.rel[base + 1u] = static_cast<uint32_t>(j0 + 1ll);
          s_work.cand.key[base + 2u] = k2;
          s_work.cand.rel[base + 2u] = static_cast<uint32_t>(j0 + 2ll);
          s_work.cand.key[base + 3u] = k3;
          s_work.cand.rel[base + 3u] = static_cast<uint32_t>(j0 + 3ll);
        }
      }
    } else {
      // Native BF16: 128-bit uint4 = 8 BF16s per load, processed in two 4-element
      // halves in registers so register footprint matches FP32 (0 spills).
      const uint4* const row_u4 = reinterpret_cast<const uint4*>(row_ptr);
      const int64_t q_start = j_start >> 3;
      const int64_t q_end = j_vec_end >> 3;
      for (int64_t q = q_start + static_cast<int64_t>(tid); q < q_end; q += 256ll) {
        const uint4 v8 = row_u4[q];
        const int64_t j0 = q << 3;
        const int64_t g0 = vocab_start + j0;

        {
          const float2 f01 = bf16x2_u32_to_float2(v8.x);
          const float2 f23 = bf16x2_u32_to_float2(v8.y);
          const uint4 r4 = philox4x32_10(seed, vstart_q + static_cast<uint64_t>(q << 1));

          const float s0 = transform_logit(f01.x, scale, soft_cap, temp);
          const float s1 = transform_logit(f01.y, scale, soft_cap, temp);
          const float s2 = transform_logit(f23.x, scale, soft_cap, temp);
          const float s3 = transform_logit(f23.y, scale, soft_cap, temp);

          online_lse_update(s0, t_max, t_sumexp);
          online_lse_update(s1, t_max, t_sumexp);
          online_lse_update(s2, t_max, t_sumexp);
          online_lse_update(s3, t_max, t_sumexp);

          if (g0 + 0ll != draft_id_m) gumbel_update(f01.x, s0, r4.x, g0 + 0ll, t_gval, t_gid);
          if (g0 + 1ll != draft_id_m) gumbel_update(f01.y, s1, r4.y, g0 + 1ll, t_gval, t_gid);
          if (g0 + 2ll != draft_id_m) gumbel_update(f23.x, s2, r4.z, g0 + 2ll, t_gval, t_gid);
          if (g0 + 3ll != draft_id_m) gumbel_update(f23.y, s3, r4.w, g0 + 3ll, t_gval, t_gid);

          const uint32_t k0 = float_to_ordered_u32(s0);
          const uint32_t k1 = float_to_ordered_u32(s1);
          const uint32_t k2 = float_to_ordered_u32(s2);
          const uint32_t k3 = float_to_ordered_u32(s3);

          if (use_hist) {
            atomicAdd(&s_work.hist[k0 >> 21], 1u);
            atomicAdd(&s_work.hist[k1 >> 21], 1u);
            atomicAdd(&s_work.hist[k2 >> 21], 1u);
            atomicAdd(&s_work.hist[k3 >> 21], 1u);
          } else {
            const uint32_t base = static_cast<uint32_t>(j0 - j_start);
            s_work.cand.key[base + 0u] = k0;
            s_work.cand.rel[base + 0u] = static_cast<uint32_t>(j0 + 0ll);
            s_work.cand.key[base + 1u] = k1;
            s_work.cand.rel[base + 1u] = static_cast<uint32_t>(j0 + 1ll);
            s_work.cand.key[base + 2u] = k2;
            s_work.cand.rel[base + 2u] = static_cast<uint32_t>(j0 + 2ll);
            s_work.cand.key[base + 3u] = k3;
            s_work.cand.rel[base + 3u] = static_cast<uint32_t>(j0 + 3ll);
          }
        }
        {
          const float2 f45 = bf16x2_u32_to_float2(v8.z);
          const float2 f67 = bf16x2_u32_to_float2(v8.w);
          const uint4 r4 =
              philox4x32_10(seed, vstart_q + static_cast<uint64_t>((q << 1) + 1ll));

          const float s4 = transform_logit(f45.x, scale, soft_cap, temp);
          const float s5 = transform_logit(f45.y, scale, soft_cap, temp);
          const float s6 = transform_logit(f67.x, scale, soft_cap, temp);
          const float s7 = transform_logit(f67.y, scale, soft_cap, temp);

          online_lse_update(s4, t_max, t_sumexp);
          online_lse_update(s5, t_max, t_sumexp);
          online_lse_update(s6, t_max, t_sumexp);
          online_lse_update(s7, t_max, t_sumexp);

          if (g0 + 4ll != draft_id_m) gumbel_update(f45.x, s4, r4.x, g0 + 4ll, t_gval, t_gid);
          if (g0 + 5ll != draft_id_m) gumbel_update(f45.y, s5, r4.y, g0 + 5ll, t_gval, t_gid);
          if (g0 + 6ll != draft_id_m) gumbel_update(f67.x, s6, r4.z, g0 + 6ll, t_gval, t_gid);
          if (g0 + 7ll != draft_id_m) gumbel_update(f67.y, s7, r4.w, g0 + 7ll, t_gval, t_gid);

          const uint32_t k4 = float_to_ordered_u32(s4);
          const uint32_t k5 = float_to_ordered_u32(s5);
          const uint32_t k6 = float_to_ordered_u32(s6);
          const uint32_t k7 = float_to_ordered_u32(s7);

          if (use_hist) {
            atomicAdd(&s_work.hist[k4 >> 21], 1u);
            atomicAdd(&s_work.hist[k5 >> 21], 1u);
            atomicAdd(&s_work.hist[k6 >> 21], 1u);
            atomicAdd(&s_work.hist[k7 >> 21], 1u);
          } else {
            const uint32_t base = static_cast<uint32_t>(j0 - j_start);
            s_work.cand.key[base + 4u] = k4;
            s_work.cand.rel[base + 4u] = static_cast<uint32_t>(j0 + 4ll);
            s_work.cand.key[base + 5u] = k5;
            s_work.cand.rel[base + 5u] = static_cast<uint32_t>(j0 + 5ll);
            s_work.cand.key[base + 6u] = k6;
            s_work.cand.rel[base + 6u] = static_cast<uint32_t>(j0 + 6ll);
            s_work.cand.key[base + 7u] = k7;
            s_work.cand.rel[base + 7u] = static_cast<uint32_t>(j0 + 7ll);
          }
        }
      }
    }
  }

  for (int64_t j = j_vec_end + static_cast<int64_t>(tid); j < j_valid_end; j += 256ll) {
    const int64_t gid = vocab_start + j;
    const float raw_v = logit_to_float(row_ptr[j]);
    const float s = transform_logit(raw_v, scale, soft_cap, temp);
    const uint4 r4 = philox4x32_10(seed, static_cast<uint64_t>(gid) >> 2);
    const uint32_t r = philox_lane_u32(r4, static_cast<uint32_t>(gid & 3ll));

    online_lse_update(s, t_max, t_sumexp);
    if (gid != draft_id_m) gumbel_update(raw_v, s, r, gid, t_gval, t_gid);

    const uint32_t k = float_to_ordered_u32(s);
    if (use_hist) {
      atomicAdd(&s_work.hist[k >> 21], 1u);
    } else {
      const uint32_t idx = static_cast<uint32_t>(j - j_start);
      s_work.cand.key[idx] = k;
      s_work.cand.rel[idx] = static_cast<uint32_t>(j);
    }
  }

  // Block-reduce exact (max, sumexp).
  float b_max = t_max;
#pragma unroll
  for (int d = 16; d > 0; d >>= 1) {
    b_max = fmaxf(b_max, __shfl_down_sync(0xffffffffu, b_max, d));
  }
  if (lane == 0u) s_warp_f[warp] = b_max;
  __syncthreads();
  if (warp == 0u) {
    float wm = (lane < 8u) ? s_warp_f[lane] : neg_inf_f();
#pragma unroll
    for (int d = 4; d > 0; d >>= 1) {
      wm = fmaxf(wm, __shfl_down_sync(0xffffffffu, wm, d));
    }
    if (lane == 0u) s_warp_f[0] = wm;
  }
  __syncthreads();
  const float split_max = s_warp_f[0];
  __syncthreads();

  float contrib = (isfinite(t_max) && isfinite(split_max))
                      ? (t_sumexp * expf(t_max - split_max))
                      : 0.0f;
#pragma unroll
  for (int d = 16; d > 0; d >>= 1) {
    contrib += __shfl_down_sync(0xffffffffu, contrib, d);
  }
  if (lane == 0u) s_warp_f[warp] = contrib;
  __syncthreads();
  if (warp == 0u) {
    float ws = (lane < 8u) ? s_warp_f[lane] : 0.0f;
#pragma unroll
    for (int d = 4; d > 0; d >>= 1) {
      ws += __shfl_down_sync(0xffffffffu, ws, d);
    }
    if (lane == 0u) s_warp_f[0] = ws;
  }
  __syncthreads();
  const float split_sumexp = s_warp_f[0];
  __syncthreads();

  // Block-reduce exact Gumbel-max (t_gval, t_gid) with smaller-gid tie-break.
  float bg_v = t_gval;
  int64_t bg_i = t_gid;
#pragma unroll
  for (int d = 16; d > 0; d >>= 1) {
    const float ov = __shfl_down_sync(0xffffffffu, bg_v, d);
    const uint32_t olo =
        __shfl_down_sync(0xffffffffu, static_cast<uint32_t>(bg_i & 0xffffffffll), d);
    const uint32_t ohi =
        __shfl_down_sync(0xffffffffu, static_cast<uint32_t>(static_cast<uint64_t>(bg_i) >> 32), d);
    const int64_t oi =
        static_cast<int64_t>(static_cast<uint64_t>(olo) | (static_cast<uint64_t>(ohi) << 32));
    if ((oi != kInvalidTokenId) &&
        ((bg_i == kInvalidTokenId) || ov > bg_v || (ov == bg_v && oi < bg_i))) {
      bg_v = ov;
      bg_i = oi;
    }
  }
  if (lane == 0u) {
    s_warp_f[warp] = bg_v;
    s_warp_i[warp] = bg_i;
  }
  __syncthreads();
  if (warp == 0u) {
    float wv = (lane < 8u) ? s_warp_f[lane] : neg_inf_f();
    int64_t wi = (lane < 8u) ? s_warp_i[lane] : kInvalidTokenId;
#pragma unroll
    for (int d = 4; d > 0; d >>= 1) {
      const float ov = __shfl_down_sync(0xffffffffu, wv, d);
      const uint32_t olo =
          __shfl_down_sync(0xffffffffu, static_cast<uint32_t>(wi & 0xffffffffll), d);
      const uint32_t ohi =
          __shfl_down_sync(0xffffffffu, static_cast<uint32_t>(static_cast<uint64_t>(wi) >> 32), d);
      const int64_t oi =
          static_cast<int64_t>(static_cast<uint64_t>(olo) | (static_cast<uint64_t>(ohi) << 32));
      if ((oi != kInvalidTokenId) &&
          ((wi == kInvalidTokenId) || ov > wv || (ov == wv && oi < wi))) {
        wv = ov;
        wi = oi;
      }
    }
    if (lane == 0u) {
      partial_out->max_val = split_max;
      partial_out->sumexp = split_sumexp;
      partial_out->draft_logit = draft_s;
      partial_out->gumbel_val = wv;
      partial_out->gumbel_id = wi;
      partial_out->pad0 = 0ull;
    }
  }
  __syncthreads();

  // Exact Top-64 selection via 11/11/10-bit radix histogram + SMEM bitonic sort.
  if (use_hist) {
    constexpr uint32_t kTopK = 64u;
    find_hist_bin_desc_2048(
        s_work.hist, kTopK, s_warp_sums, &s_found_bin, &s_found_above, &s_found_cnt);
    const uint32_t b11 = s_found_bin;
    const uint32_t above11 = s_found_above;
    const uint32_t cnt11 = s_found_cnt;

    uint32_t collect_shift = 21u;
    uint32_t collect_prefix = b11;
    bool exact_tie_mode = false;
    uint32_t need_eq = 0u;

    if (above11 + cnt11 > 256u) {
      // Refine Pass A: 11-bit histogram on bits [20:10] within bin b11.
      __syncthreads();
#pragma unroll
      for (uint32_t k = 0u; k < 8u; ++k) {
        s_work.hist[tid + k * 256u] = 0u;
      }
      __syncthreads();

      for (int64_t j = j_start + static_cast<int64_t>(tid); j < j_valid_end; j += 256ll) {
        const float s = transform_logit(logit_to_float(row_ptr[j]), scale, soft_cap, temp);
        const uint32_t key = float_to_ordered_u32(s);
        if ((key >> 21) == b11) {
          atomicAdd(&s_work.hist[(key >> 10) & 0x7ffu], 1u);
        }
      }
      __syncthreads();

      find_hist_bin_desc_2048(
          s_work.hist, kTopK - above11, s_warp_sums, &s_found_bin, &s_found_above, &s_found_cnt);
      const uint32_t prefix22 = (b11 << 11) | s_found_bin;
      const uint32_t above22 = above11 + s_found_above;
      const uint32_t cnt22 = s_found_cnt;

      if (above22 + cnt22 <= 256u) {
        collect_shift = 10u;
        collect_prefix = prefix22;
      } else {
        // Refine Pass B: 10-bit histogram on bits [9:0] within prefix22.
        __syncthreads();
#pragma unroll
        for (uint32_t k = 0u; k < 8u; ++k) {
          s_work.hist[tid + k * 256u] = 0u;
        }
        __syncthreads();

        for (int64_t j = j_start + static_cast<int64_t>(tid); j < j_valid_end; j += 256ll) {
          const float s = transform_logit(logit_to_float(row_ptr[j]), scale, soft_cap, temp);
          const uint32_t key = float_to_ordered_u32(s);
          if ((key >> 10) == prefix22) {
            atomicAdd(&s_work.hist[key & 0x3ffu], 1u);
          }
        }
        __syncthreads();

        find_hist_bin_desc_2048(
            s_work.hist, kTopK - above22, s_warp_sums, &s_found_bin, &s_found_above, &s_found_cnt);
        const uint32_t thresh_key = (prefix22 << 10) | s_found_bin;
        const uint32_t above32 = above22 + s_found_above;
        const uint32_t cnt32 = s_found_cnt;

        collect_shift = 0u;
        collect_prefix = thresh_key;
        if (above32 + cnt32 > 256u) {
          exact_tie_mode = true;
          need_eq = kTopK - above32;
        }
      }
    }

    // Done with s_work.hist; reuse s_work.cand for exact candidate collection.
    __syncthreads();
    s_work.cand.key[tid] = 0u;
    s_work.cand.rel[tid] = 0xffffffffu;
    if (tid == 0u) {
      s_gt_cnt = 0u;
      s_eq_cnt = 0u;
    }
    __syncthreads();

    if (!exact_tie_mode) {
      if (can_vec && j_vec_end > j_start) {
        if constexpr (std::is_same_v<LogitT, float>) {
          const float4* const row_f4 = reinterpret_cast<const float4*>(row_ptr);
          const int64_t q_start = j_start >> 2;
          const int64_t q_end = j_vec_end >> 2;
          for (int64_t q = q_start + static_cast<int64_t>(tid); q < q_end; q += 256ll) {
            const float4 v4 = row_f4[q];
            const int64_t j0 = q << 2;
            const uint32_t k0 = float_to_ordered_u32(transform_logit(v4.x, scale, soft_cap, temp));
            const uint32_t k1 = float_to_ordered_u32(transform_logit(v4.y, scale, soft_cap, temp));
            const uint32_t k2 = float_to_ordered_u32(transform_logit(v4.z, scale, soft_cap, temp));
            const uint32_t k3 = float_to_ordered_u32(transform_logit(v4.w, scale, soft_cap, temp));
            if ((k0 >> collect_shift) >= collect_prefix) {
              const uint32_t p = atomicAdd(&s_gt_cnt, 1u);
              s_work.cand.key[p] = k0;
              s_work.cand.rel[p] = static_cast<uint32_t>(j0 + 0ll);
            }
            if ((k1 >> collect_shift) >= collect_prefix) {
              const uint32_t p = atomicAdd(&s_gt_cnt, 1u);
              s_work.cand.key[p] = k1;
              s_work.cand.rel[p] = static_cast<uint32_t>(j0 + 1ll);
            }
            if ((k2 >> collect_shift) >= collect_prefix) {
              const uint32_t p = atomicAdd(&s_gt_cnt, 1u);
              s_work.cand.key[p] = k2;
              s_work.cand.rel[p] = static_cast<uint32_t>(j0 + 2ll);
            }
            if ((k3 >> collect_shift) >= collect_prefix) {
              const uint32_t p = atomicAdd(&s_gt_cnt, 1u);
              s_work.cand.key[p] = k3;
              s_work.cand.rel[p] = static_cast<uint32_t>(j0 + 3ll);
            }
          }
        } else {
          const uint4* const row_u4 = reinterpret_cast<const uint4*>(row_ptr);
          const int64_t q_start = j_start >> 3;
          const int64_t q_end = j_vec_end >> 3;
          for (int64_t q = q_start + static_cast<int64_t>(tid); q < q_end; q += 256ll) {
            const uint4 v8 = row_u4[q];
            const int64_t j0 = q << 3;
            {
              const float2 f01 = bf16x2_u32_to_float2(v8.x);
              const float2 f23 = bf16x2_u32_to_float2(v8.y);
              const uint32_t k0 =
                  float_to_ordered_u32(transform_logit(f01.x, scale, soft_cap, temp));
              const uint32_t k1 =
                  float_to_ordered_u32(transform_logit(f01.y, scale, soft_cap, temp));
              const uint32_t k2 =
                  float_to_ordered_u32(transform_logit(f23.x, scale, soft_cap, temp));
              const uint32_t k3 =
                  float_to_ordered_u32(transform_logit(f23.y, scale, soft_cap, temp));
              if ((k0 >> collect_shift) >= collect_prefix) {
                const uint32_t p = atomicAdd(&s_gt_cnt, 1u);
                s_work.cand.key[p] = k0;
                s_work.cand.rel[p] = static_cast<uint32_t>(j0 + 0ll);
              }
              if ((k1 >> collect_shift) >= collect_prefix) {
                const uint32_t p = atomicAdd(&s_gt_cnt, 1u);
                s_work.cand.key[p] = k1;
                s_work.cand.rel[p] = static_cast<uint32_t>(j0 + 1ll);
              }
              if ((k2 >> collect_shift) >= collect_prefix) {
                const uint32_t p = atomicAdd(&s_gt_cnt, 1u);
                s_work.cand.key[p] = k2;
                s_work.cand.rel[p] = static_cast<uint32_t>(j0 + 2ll);
              }
              if ((k3 >> collect_shift) >= collect_prefix) {
                const uint32_t p = atomicAdd(&s_gt_cnt, 1u);
                s_work.cand.key[p] = k3;
                s_work.cand.rel[p] = static_cast<uint32_t>(j0 + 3ll);
              }
            }
            {
              const float2 f45 = bf16x2_u32_to_float2(v8.z);
              const float2 f67 = bf16x2_u32_to_float2(v8.w);
              const uint32_t k4 =
                  float_to_ordered_u32(transform_logit(f45.x, scale, soft_cap, temp));
              const uint32_t k5 =
                  float_to_ordered_u32(transform_logit(f45.y, scale, soft_cap, temp));
              const uint32_t k6 =
                  float_to_ordered_u32(transform_logit(f67.x, scale, soft_cap, temp));
              const uint32_t k7 =
                  float_to_ordered_u32(transform_logit(f67.y, scale, soft_cap, temp));
              if ((k4 >> collect_shift) >= collect_prefix) {
                const uint32_t p = atomicAdd(&s_gt_cnt, 1u);
                s_work.cand.key[p] = k4;
                s_work.cand.rel[p] = static_cast<uint32_t>(j0 + 4ll);
              }
              if ((k5 >> collect_shift) >= collect_prefix) {
                const uint32_t p = atomicAdd(&s_gt_cnt, 1u);
                s_work.cand.key[p] = k5;
                s_work.cand.rel[p] = static_cast<uint32_t>(j0 + 5ll);
              }
              if ((k6 >> collect_shift) >= collect_prefix) {
                const uint32_t p = atomicAdd(&s_gt_cnt, 1u);
                s_work.cand.key[p] = k6;
                s_work.cand.rel[p] = static_cast<uint32_t>(j0 + 6ll);
              }
              if ((k7 >> collect_shift) >= collect_prefix) {
                const uint32_t p = atomicAdd(&s_gt_cnt, 1u);
                s_work.cand.key[p] = k7;
                s_work.cand.rel[p] = static_cast<uint32_t>(j0 + 7ll);
              }
            }
          }
        }
      }
      for (int64_t j = j_vec_end + static_cast<int64_t>(tid); j < j_valid_end; j += 256ll) {
        const uint32_t k =
            float_to_ordered_u32(transform_logit(logit_to_float(row_ptr[j]), scale, soft_cap, temp));
        if ((k >> collect_shift) >= collect_prefix) {
          const uint32_t p = atomicAdd(&s_gt_cnt, 1u);
          s_work.cand.key[p] = k;
          s_work.cand.rel[p] = static_cast<uint32_t>(j);
        }
      }
      __syncthreads();
    } else {
      // Exact tie-aware collect: collect all (< 64) strictly-greater elements into
      // slots [0..63) and the exact `need_eq` smallest-j equal elements into [64..128).
      const uint32_t thresh_key = collect_prefix;
      for (int64_t base = j_start; base < j_valid_end; base += 256ll) {
        const int64_t j = base + static_cast<int64_t>(tid);
        const bool in_r = (j < j_valid_end);
        uint32_t k = 0u;
        if (in_r) {
          k = float_to_ordered_u32(
              transform_logit(logit_to_float(row_ptr[j]), scale, soft_cap, temp));
          if (k > thresh_key) {
            const uint32_t p = atomicAdd(&s_gt_cnt, 1u);
            s_work.cand.key[p] = k;
            s_work.cand.rel[p] = static_cast<uint32_t>(j);
          }
        }
        const uint32_t cur_eq = s_eq_cnt;
        if (cur_eq < need_eq) {
          const uint32_t is_eq = (in_r && k == thresh_key) ? 1u : 0u;
          uint32_t step_total = 0u;
          const uint32_t eq_excl = block_scan_excl_256(is_eq, s_warp_sums, &step_total);
          if (is_eq && (cur_eq + eq_excl < need_eq)) {
            const uint32_t dst = 64u + cur_eq + eq_excl;
            s_work.cand.key[dst] = k;
            s_work.cand.rel[dst] = static_cast<uint32_t>(j);
          }
          __syncthreads();
          if (tid == 0u) {
            const uint32_t nxt = cur_eq + step_total;
            s_eq_cnt = (nxt < need_eq) ? nxt : need_eq;
          }
          __syncthreads();
        }
      }
      __syncthreads();
    }
  }

  bitonic_sort_256_key_rel(s_work.cand.key, s_work.cand.rel);

  if (tid < 64u) {
    partial_out->top_keys[tid] = s_work.cand.key[tid];
    partial_out->top_rels[tid] = s_work.cand.rel[tid];
  }
}

template <bool kUsePdl>
__global__ __launch_bounds__(128, 4) void tp2_dist_top64_stage2_ipc_kernel(
    uint4* __restrict__ local_buf,
    uint4* __restrict__ peer_buf,
    uint8_t* __restrict__ local_flags,
    uint8_t* __restrict__ peer_flags,
    uint64_t* __restrict__ call_epoch_ptr,
    uint32_t* __restrict__ cta_done_ptr,
    uint32_t slot_stride_packs,
    int64_t vocab_start,
    int M,
    int num_splits,
    uint32_t rank,
    float* __restrict__ out_global_lse,
    float* __restrict__ out_global_max,
    float* __restrict__ out_draft_logit,
    int64_t* __restrict__ out_gumbel_id,
    float* __restrict__ out_top64_vals,
    int64_t* __restrict__ out_top64_ids,
    float* __restrict__ out_top64_mass) {
  const uint32_t bid = static_cast<uint32_t>(blockIdx.x);
  const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
  const uint32_t gdim = static_cast<uint32_t>(gridDim.x);

  uint64_t* const local_flag = flag_ptr_for_cta(local_flags, static_cast<int>(bid));
  uint64_t* const peer_flag = flag_ptr_for_cta(peer_flags, static_cast<int>(bid));

#if __CUDA_ARCH__ >= 900
  if constexpr (kUsePdl) {
    asm volatile("griddepcontrol.wait;");
  }
#endif

  __shared__ Top64RowPayload s_local_p;
  __shared__ Top64RowPayload s_peer_p;
  __shared__ uint32_t s_k[128];
  __shared__ uint32_t s_r[128];
  __shared__ float s_mv[128];
  __shared__ int64_t s_mi[128];
  __shared__ float s_warp_p[4];
  __shared__ uint64_t s_base_epoch;

  if (tid == 0u) {
    s_base_epoch = ld_cg_u64(call_epoch_ptr);
  }
  __syncthreads();
  const uint64_t base_epoch = s_base_epoch;
  const uint64_t e = base_epoch + 1ull;

  const size_t scratch_slot_off =
      (base_epoch & 1ull) ? static_cast<size_t>(slot_stride_packs) : static_cast<size_t>(0);
  const size_t ipc_slot_off =
      (e & 1ull) ? static_cast<size_t>(slot_stride_packs) : static_cast<size_t>(0);

  const Top64SplitPartial* const splits_base =
      reinterpret_cast<const Top64SplitPartial*>(local_buf + scratch_slot_off);
  const bool multi_row = (M > static_cast<int>(gdim));

  // Phase 1: Merge local splits per row and push Top64RowPayload to peer IPC slot.
  for (int m = static_cast<int>(bid); m < M; m += static_cast<int>(gdim)) {
    const Top64SplitPartial* const row_splits =
        splits_base + static_cast<size_t>(m) * static_cast<size_t>(num_splits);

    if (tid == 0u) {
      float loc_max = neg_inf_f();
      float loc_draft = neg_inf_f();
      float loc_gval = neg_inf_f();
      int64_t loc_gid = kInvalidTokenId;
      bool loc_bad_nonfin = false;
      for (int s = 0; s < num_splits; ++s) {
        const Top64SplitPartial& sp = row_splits[s];
        if (isnan(sp.max_val) || (isinf(sp.max_val) && sp.max_val > 0.0f) ||
            !isfinite(sp.sumexp)) {
          loc_bad_nonfin = true;
        } else if (isfinite(sp.max_val) && sp.max_val > loc_max) {
          loc_max = sp.max_val;
        }
        if (isnan(sp.draft_logit) || (isinf(sp.draft_logit) && sp.draft_logit > 0.0f)) {
          loc_draft = pos_inf_f();
        } else if (isfinite(sp.draft_logit) &&
                   (!isfinite(loc_draft) ? !(isinf(loc_draft) && loc_draft > 0.0f)
                                         : (sp.draft_logit > loc_draft))) {
          loc_draft = sp.draft_logit;
        }
        if (sp.gumbel_id != kInvalidTokenId && isfinite(sp.gumbel_val)) {
          if (loc_gid == kInvalidTokenId || sp.gumbel_val > loc_gval ||
              (sp.gumbel_val == loc_gval && sp.gumbel_id < loc_gid)) {
            loc_gval = sp.gumbel_val;
            loc_gid = sp.gumbel_id;
          }
        }
      }
      float loc_sumexp = 0.0f;
      if (loc_bad_nonfin) {
        loc_max = pos_inf_f();
        loc_sumexp = 0.0f;
      } else if (isfinite(loc_max)) {
        for (int s = 0; s < num_splits; ++s) {
          const Top64SplitPartial& sp = row_splits[s];
          if (isfinite(sp.max_val)) {
            loc_sumexp = __fadd_rn(
                loc_sumexp,
                __fmul_rn(sp.sumexp, expf(__fsub_rn(sp.max_val, loc_max))));
          }
        }
      }
      s_local_p.max_val = loc_max;
      s_local_p.sumexp = loc_sumexp;
      s_local_p.draft_logit = loc_draft;
      s_local_p.gumbel_val = loc_gval;
      s_local_p.gumbel_id = loc_gid;
      s_local_p.pad0 = 0ull;
    }

    if (tid < 64u) {
      s_k[tid] = row_splits[0].top_keys[tid];
      s_r[tid] = row_splits[0].top_rels[tid];
    }
    __syncthreads();

    for (int s = 1; s < num_splits; ++s) {
      if (tid >= 64u) {
        const uint32_t rev = 127u - tid;
        s_k[tid] = row_splits[s].top_keys[rev];
        s_r[tid] = row_splits[s].top_rels[rev];
      }
      __syncthreads();
      bitonic_merge_128_key_rel(s_k, s_r);
    }

    if (tid < 64u) {
      const uint32_t k = s_k[tid];
      const uint32_t r = s_r[tid];
      s_local_p.top_vals[tid] = (k == 0u) ? neg_inf_f() : ordered_u32_to_float(k);
      s_local_p.top_ids[tid] =
          (r == 0xffffffffu) ? kInvalidTokenId : (vocab_start + static_cast<int64_t>(r));
    }
    __syncthreads();

    // Push 800 B (50 uint4) to peer's IPC slot.
    const uint4* const src_u4 = reinterpret_cast<const uint4*>(&s_local_p);
    uint4* const dst_u4 =
        peer_buf + ipc_slot_off + static_cast<size_t>(m) * kTop64PayloadPacks;
    if (tid < kTop64PayloadPacks) {
      st_wt_u4(dst_u4 + tid, src_u4[tid]);
    }

    if (multi_row) {
      // Stash local payload in outputs temporarily when CTA handles > 1 row.
      if (tid == 0u) {
        out_global_max[m] = s_local_p.max_val;
        out_global_lse[m] = s_local_p.sumexp;
        out_draft_logit[m] = s_local_p.draft_logit;
        out_top64_mass[m] = s_local_p.gumbel_val;
        out_gumbel_id[m] = s_local_p.gumbel_id;
      }
      if (tid < 64u) {
        out_top64_vals[static_cast<size_t>(m) * 64u + tid] = s_local_p.top_vals[tid];
        out_top64_ids[static_cast<size_t>(m) * 64u + tid] = s_local_p.top_ids[tid];
      }
    }
    __syncthreads();
  }

  // Per-CTA system-scope release/acquire barrier.
  if (tid == 0u) {
    st_rel_sys_u64(peer_flag, e);
    while (ld_acq_sys_u64(local_flag) < e) {
      // spin
    }
  }
  __syncthreads();

  // Phase 2: Read peer Top64RowPayload and merge local + peer into global outputs.
  for (int m = static_cast<int>(bid); m < M; m += static_cast<int>(gdim)) {
    if (multi_row) {
      if (tid == 0u) {
        s_local_p.max_val = out_global_max[m];
        s_local_p.sumexp = out_global_lse[m];
        s_local_p.draft_logit = out_draft_logit[m];
        s_local_p.gumbel_val = out_top64_mass[m];
        s_local_p.gumbel_id = out_gumbel_id[m];
      }
      if (tid < 64u) {
        s_local_p.top_vals[tid] = out_top64_vals[static_cast<size_t>(m) * 64u + tid];
        s_local_p.top_ids[tid] = out_top64_ids[static_cast<size_t>(m) * 64u + tid];
      }
    }

    const uint4* const psrc_u4 =
        local_buf + ipc_slot_off + static_cast<size_t>(m) * kTop64PayloadPacks;
    uint4* const pdst_u4 = reinterpret_cast<uint4*>(&s_peer_p);
    if (tid < kTop64PayloadPacks) {
      pdst_u4[tid] = ld_cv_u4(psrc_u4 + tid);
    }
    __syncthreads();

    // Canonical TP-rank order: p0 = rank 0, p1 = rank 1 on BOTH GPUs so every
    // IEEE-754 non-contracted reduction and Top-64 merge is bit-for-bit identical.
    const Top64RowPayload& p0 = (rank == 0u) ? s_local_p : s_peer_p;
    const Top64RowPayload& p1 = (rank == 0u) ? s_peer_p : s_local_p;

    // Compute exact global max, global LSE, draft_logit, and Gumbel-max ID in canonical order.
    if (tid == 0u) {
      const float m0 = p0.max_val;
      const float m1 = p1.max_val;
      const float s0 = p0.sumexp;
      const float s1 = p1.sumexp;
      const bool bad_nonfin =
          isnan(m0) || isnan(m1) ||
          (isinf(m0) && m0 > 0.0f) || (isinf(m1) && m1 > 0.0f) ||
          !isfinite(s0) || !isfinite(s1);
      float g_max = neg_inf_f();
      float g_lse = neg_inf_f();
      if (bad_nonfin) {
        g_max = pos_inf_f();
        g_lse = pos_inf_f();
      } else {
        const bool m0_fin = isfinite(m0);
        const bool m1_fin = isfinite(m1);
        if (m0_fin || m1_fin) {
          g_max = (m0_fin && m1_fin) ? ((m1 > m0) ? m1 : m0) : (m0_fin ? m0 : m1);
          const float t0 = m0_fin ? __fmul_rn(s0, expf(__fsub_rn(m0, g_max))) : 0.0f;
          const float t1 = m1_fin ? __fmul_rn(s1, expf(__fsub_rn(m1, g_max))) : 0.0f;
          const float g_sumexp = __fadd_rn(t0, t1);
          if (isfinite(g_sumexp) && g_sumexp > 0.0f) {
            g_lse = __fadd_rn(g_max, logf(g_sumexp));
          }
        }
      }
      s_warp_p[2] = g_lse;
      out_global_max[m] = g_max;
      out_global_lse[m] = g_lse;

      const float d0 = p0.draft_logit;
      const float d1 = p1.draft_logit;
      float g_draft = neg_inf_f();
      if (isnan(d0) || isnan(d1) || (isinf(d0) && d0 > 0.0f) || (isinf(d1) && d1 > 0.0f)) {
        g_draft = pos_inf_f();
      } else if (isfinite(d0) && isfinite(d1)) {
        g_draft = (d1 > d0) ? d1 : d0;
      } else if (isfinite(d0)) {
        g_draft = d0;
      } else if (isfinite(d1)) {
        g_draft = d1;
      }
      out_draft_logit[m] = g_draft;

      const int64_t gi0 =
          (p0.gumbel_id == kInvalidTokenId || !isfinite(p0.gumbel_val))
              ? kInvalidTokenId
              : p0.gumbel_id;
      const int64_t gi1 =
          (p1.gumbel_id == kInvalidTokenId || !isfinite(p1.gumbel_val))
              ? kInvalidTokenId
              : p1.gumbel_id;
      const float gv0 = (gi0 == kInvalidTokenId) ? neg_inf_f() : p0.gumbel_val;
      const float gv1 = (gi1 == kInvalidTokenId) ? neg_inf_f() : p1.gumbel_val;
      const bool r1_g_wins =
          (gi1 != kInvalidTokenId) &&
          ((gi0 == kInvalidTokenId) || (gv1 > gv0) || (gv1 == gv0 && gi1 < gi0));
      out_gumbel_id[m] = r1_g_wins ? gi1 : gi0;
    }

    // Load rank-0 Top-64 (desc) + rank-1 Top-64 (reversed -> asc) for canonical 7-step bitonic merge.
    if (tid < 64u) {
      s_mv[tid] = p0.top_vals[tid];
      s_mi[tid] = p0.top_ids[tid];
    } else {
      const uint32_t rev = 127u - tid;
      s_mv[tid] = p1.top_vals[rev];
      s_mi[tid] = p1.top_ids[rev];
    }
    __syncthreads();

    bitonic_merge_128_val_id(s_mv, s_mi);

    const float g_lse = s_warp_p[2];
    if (tid < 64u) {
      const float v = s_mv[tid];
      out_top64_vals[static_cast<size_t>(m) * 64u + tid] = v;
      out_top64_ids[static_cast<size_t>(m) * 64u + tid] = s_mi[tid];
      s_mv[tid] = (isfinite(v) && isfinite(g_lse)) ? expf(__fsub_rn(v, g_lse)) : 0.0f;
    }
    __syncthreads();

    // Canonical sorted-order non-contracted sum_{i=0..63} exp(top64_vals[i] - global_lse)
    // so both ranks produce bit-identical top64_mass and certificate decisions.
    if (tid == 0u) {
      float mass = 0.0f;
#pragma unroll 4
      for (int i = 0; i < 64; ++i) {
        mass = __fadd_rn(mass, s_mv[i]);
      }
      out_top64_mass[m] = mass;
    }
    __syncthreads();
  }

  // Advance device-side monotonic epoch once all CTAs have finished.
  if (tid == 0u) {
    const unsigned int prev = atomicAdd(cta_done_ptr, 1u);
    if (prev == gdim - 1u) {
      st_cg_u32(cta_done_ptr, 0u);
      st_cg_u64(call_epoch_ptr, e);
      __threadfence();
    }
  }

#if __CUDA_ARCH__ >= 900
  if constexpr (kUsePdl) {
    __syncthreads();
    asm volatile("griddepcontrol.launch_dependents;");
  }
#endif
}

// ============================================================================
// Kernel 6: 1-Launch Local-Shard min_tokens Masking (BF16 or FP32, 0 spills)
//   grid = (M,), block = 128 (< 2 us, 0 allocations, 0 D2H syncs).
// ============================================================================

template <typename LogitT>
__global__ __launch_bounds__(128, 4) void apply_local_min_tokens_inplace_kernel(
    LogitT* __restrict__ local_logits,
    const void* __restrict__ positions_ptr,
    bool pos_is_i64,
    const void* __restrict__ expanded_idx_ptr,
    bool idx_is_i64,
    const int32_t* __restrict__ min_lens,
    const int32_t* __restrict__ num_stops,
    const int32_t* __restrict__ stop_ids,
    int64_t max_num_reqs,
    int64_t v_local,
    int64_t stop_stride,
    int64_t vocab_start,
    int64_t valid_width,
    int64_t eff_max_stops) {
  const int64_t m = static_cast<int64_t>(blockIdx.x);
  const int64_t req_idx = load_index_i32_or_i64(expanded_idx_ptr, m, idx_is_i64);
  if (req_idx < 0ll || req_idx >= max_num_reqs) return;

  const int64_t ml = static_cast<int64_t>(min_lens[req_idx]);
  const int64_t pos = load_index_i32_or_i64(positions_ptr, m, pos_is_i64);
  if (pos + 1ll >= ml) return;

  int64_t n_stops = static_cast<int64_t>(num_stops[req_idx]);
  if (n_stops <= 0ll) return;
  if (n_stops > eff_max_stops) n_stops = eff_max_stops;

  const int32_t* const req_stops = stop_ids + req_idx * stop_stride;
  LogitT* const row_logits = local_logits + m * v_local;
  const int64_t shard_end = vocab_start + valid_width;

  for (int64_t t = static_cast<int64_t>(threadIdx.x); t < n_stops; t += 128ll) {
    const int64_t tid = static_cast<int64_t>(req_stops[t]);
    if (tid >= vocab_start && tid < shard_end) {
      if constexpr (std::is_same_v<LogitT, __nv_bfloat16>) {
        row_logits[tid - vocab_start] = neg_inf_bf16();
      } else {
        row_logits[tid - vocab_start] = neg_inf_f();
      }
    }
  }
}

static void apply_local_min_tokens_inplace(
    torch::Tensor& local_logits,
    const torch::Tensor& positions,
    const torch::Tensor& expanded_idx,
    const torch::Tensor& min_lens,
    const torch::Tensor& num_stops,
    const torch::Tensor& stop_ids,
    int64_t vocab_start,
    int64_t vocab_end,
    int64_t max_stops) {
  TORCH_CHECK(
      local_logits.is_cuda() && positions.is_cuda() && expanded_idx.is_cuda() &&
          min_lens.is_cuda() && num_stops.is_cuda() && stop_ids.is_cuda(),
      "apply_local_min_tokens_inplace requires CUDA tensors");
  const int dev = local_logits.get_device();
  TORCH_CHECK(
      positions.get_device() == dev && expanded_idx.get_device() == dev &&
          min_lens.get_device() == dev && num_stops.get_device() == dev &&
          stop_ids.get_device() == dev,
      "All tensors in apply_local_min_tokens_inplace must be on the same CUDA device");
  TORCH_CHECK(
      local_logits.dim() == 2 && local_logits.is_contiguous(),
      "local_logits must be a contiguous 2D [M, V_local] tensor");
  TORCH_CHECK(
      local_logits.scalar_type() == torch::kBFloat16 ||
          local_logits.scalar_type() == torch::kFloat32,
      "local_logits must be bfloat16 or float32");
  TORCH_CHECK(
      positions.is_contiguous() && expanded_idx.is_contiguous() &&
          min_lens.is_contiguous() && num_stops.is_contiguous() &&
          stop_ids.is_contiguous(),
      "All tensors in apply_local_min_tokens_inplace must be contiguous");
  TORCH_CHECK(
      positions.scalar_type() == torch::kInt32 || positions.scalar_type() == torch::kInt64,
      "positions must be int32 or int64");
  TORCH_CHECK(
      expanded_idx.scalar_type() == torch::kInt32 ||
          expanded_idx.scalar_type() == torch::kInt64,
      "expanded_idx must be int32 or int64");
  TORCH_CHECK(
      min_lens.scalar_type() == torch::kInt32 && num_stops.scalar_type() == torch::kInt32 &&
          stop_ids.scalar_type() == torch::kInt32,
      "min_lens, num_stops, and stop_ids must be int32");
  TORCH_CHECK(stop_ids.dim() == 2, "stop_ids must be 2D [max_num_reqs, S]");

  const int64_t M = local_logits.size(0);
  const int64_t v_local = local_logits.size(1);
  const int64_t max_num_reqs = min_lens.numel();
  const int64_t stop_stride = stop_ids.size(1);
  TORCH_CHECK(
      positions.numel() == M && expanded_idx.numel() == M,
      "positions and expanded_idx must have numel == M (", M, ")");
  TORCH_CHECK(
      num_stops.numel() == max_num_reqs && stop_ids.size(0) == max_num_reqs,
      "min_lens, num_stops, and stop_ids.size(0) must all equal max_num_reqs");

  const int64_t valid_width =
      std::max<int64_t>(0, std::min<int64_t>(v_local, vocab_end - vocab_start));
  const int64_t eff_max_stops = std::min<int64_t>(max_stops, stop_stride);
  if (M == 0 || valid_width == 0 || eff_max_stops <= 0) {
    return;
  }

  const bool pos_is_i64 = (positions.scalar_type() == torch::kInt64);
  const bool idx_is_i64 = (expanded_idx.scalar_type() == torch::kInt64);
  const c10::cuda::CUDAGuard device_guard(dev);
  const cudaStream_t stream = c10::cuda::getCurrentCUDAStream(dev).stream();

  if (local_logits.scalar_type() == torch::kBFloat16) {
    apply_local_min_tokens_inplace_kernel<__nv_bfloat16>
        <<<static_cast<unsigned int>(M), 128u, 0, stream>>>(
            reinterpret_cast<__nv_bfloat16*>(local_logits.data_ptr()),
            positions.data_ptr(),
            pos_is_i64,
            expanded_idx.data_ptr(),
            idx_is_i64,
            min_lens.data_ptr<int32_t>(),
            num_stops.data_ptr<int32_t>(),
            stop_ids.data_ptr<int32_t>(),
            max_num_reqs,
            v_local,
            stop_stride,
            vocab_start,
            valid_width,
            eff_max_stops);
  } else {
    apply_local_min_tokens_inplace_kernel<float>
        <<<static_cast<unsigned int>(M), 128u, 0, stream>>>(
            local_logits.data_ptr<float>(),
            positions.data_ptr(),
            pos_is_i64,
            expanded_idx.data_ptr(),
            idx_is_i64,
            min_lens.data_ptr<int32_t>(),
            num_stops.data_ptr<int32_t>(),
            stop_ids.data_ptr<int32_t>(),
            max_num_reqs,
            v_local,
            stop_stride,
            vocab_start,
            valid_width,
            eff_max_stops);
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

// ============================================================================
// Kernel 6b: 1-Launch Local-Shard Grammar Bitmask Masking (BF16 or FP32, 0 spills)
//   Matches vllm/v1/worker/gpu/structured_outputs.py:_apply_grammar_bitmask_kernel
//   bit-for-bit on a local TP vocabulary shard.
//   Wave B7 coalesced-tile optimization:
//   - grid = (grid_x, num_masks), block = 256 (8 warps).
//   - Each CTA cooperatively loads a 256-word (1 KiB = 8,192 vocab tokens) tile
//     from row_mask[word_offset + tile_base + tid] into __shared__ uint32_t s_words[256]
//     using coalesced 128B warp bursts (32x fewer PCIe UVA transactions).
//   - CTA-wide __syncthreads_or(w != 0xFFFFFFFFu) fast-skips entire 8,192-token
//     all-allowed tiles in 1 cycle with ZERO HBM write traffic.
//   - Preserves 100% bit-exactness across aligned/unaligned word_offset, partial
//     boundary words straddling eff_local_vocab, word_idx >= bitmask_stride, and
//     padded vocab tails (col >= eff_local_vocab).
// ============================================================================

template <typename LogitT>
__global__ __launch_bounds__(256, 4) void apply_local_grammar_bitmask_inplace_kernel(
    LogitT* __restrict__ local_logits,
    const int32_t* __restrict__ logits_indices,
    const int32_t* __restrict__ cu_num_logits,
    const int32_t* __restrict__ bitmask,
    int64_t M,
    int64_t v_local,
    int64_t num_reqs,
    int64_t bitmask_stride,
    int64_t mask_stride,
    int64_t word_offset,
    int64_t eff_local_vocab) {
  const int64_t bitmask_idx = static_cast<int64_t>(blockIdx.y);
  const int64_t mapping_idx = static_cast<int64_t>(logits_indices[bitmask_idx]);
  if (mapping_idx < 0ll) return;
  const int64_t req_idx = mapping_idx / mask_stride;
  const int64_t pos_idx = mapping_idx % mask_stride;
  if (req_idx >= num_reqs) return;

  const int64_t row_start = static_cast<int64_t>(cu_num_logits[req_idx]);
  const int64_t row_end = static_cast<int64_t>(cu_num_logits[req_idx + 1ll]);
  if (pos_idx >= (row_end - row_start)) return;

  const int64_t logits_row = row_start + pos_idx;
  if (logits_row < 0ll || logits_row >= M) return;

  LogitT* const row_logits = local_logits + logits_row * v_local;
  const int32_t* const row_mask = bitmask + bitmask_idx * bitmask_stride;

  __shared__ uint32_t s_words[256];

  const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
  const uint32_t lane = tid & 31u;
  const int warp_id = static_cast<int>(tid >> 5);
  const int64_t total_words = (v_local + 31ll) >> 5;
  const int64_t num_tiles = (total_words + 255ll) >> 8;
  const int64_t grid_stride = static_cast<int64_t>(gridDim.x);

  for (int64_t tile = static_cast<int64_t>(blockIdx.x); tile < num_tiles; tile += grid_stride) {
    const int64_t tile_base = tile << 8;
    const int64_t lw = tile_base + static_cast<int64_t>(tid);

    // Phase 1: Coalesced 256-word load (8 x 128B full PCIe cache-line bursts per tile).
    uint32_t w = 0xFFFFFFFFu;
    if (lw < total_words) {
      const int64_t col_base = lw << 5;
      if (col_base >= eff_local_vocab) {
        // Entire 32-column word lies in the padded vocab tail -> mask all valid columns.
        w = 0u;
      } else {
        const int64_t word_idx = word_offset + lw;
        uint32_t raw_w =
            (word_idx < bitmask_stride) ? static_cast<uint32_t>(row_mask[word_idx]) : 0xFFFFFFFFu;
        if (col_base + 32ll > eff_local_vocab) {
          // Boundary word straddling eff_local_vocab: clear bits >= (eff_local_vocab - col_base).
          const uint32_t valid_bits = static_cast<uint32_t>(eff_local_vocab - col_base);
          raw_w &= ((1u << valid_bits) - 1u);
        }
        w = raw_w;
      }
    }
    s_words[tid] = w;

    // Hardware CTA-wide sync + fast-skip: if all 256 words (8,192 tokens) are 0xFFFFFFFF,
    // skip all HBM writes in 1 cycle.
    if (!__syncthreads_or(w != 0xFFFFFFFFu)) {
      continue;
    }

    // Phase 2: Each warp applies 32 consecutive words (1,024 cols) from shared memory.
    const int64_t rem_words = total_words - tile_base;
    const int tile_words = (rem_words < 256ll) ? static_cast<int>(rem_words) : 256;
    const int w_start = warp_id * 32;
    const int w_end = (w_start + 32 < tile_words) ? (w_start + 32) : tile_words;

    for (int wi = w_start; wi < w_end; ++wi) {
      const uint32_t ew = s_words[wi];
      if (ew == 0xFFFFFFFFu) {
        continue;  // All 32 tokens allowed -> zero HBM write traffic.
      }
      const int64_t c = ((tile_base + static_cast<int64_t>(wi)) << 5) + static_cast<int64_t>(lane);
      if (c < v_local && (((ew >> lane) & 1u) == 0u)) {
        if constexpr (std::is_same_v<LogitT, __nv_bfloat16>) {
          row_logits[c] = neg_inf_bf16();
        } else {
          row_logits[c] = neg_inf_f();
        }
      }
    }

    if (tile + grid_stride < num_tiles) {
      __syncthreads();
    }
  }
}

static void apply_local_grammar_bitmask_inplace(
    torch::Tensor local_logits,
    torch::Tensor logits_indices,
    torch::Tensor cu_num_logits,
    torch::Tensor bitmask,
    int64_t mask_stride,
    int64_t word_offset,
    int64_t effective_local_vocab) {
  TORCH_CHECK(
      local_logits.is_cuda(),
      "apply_local_grammar_bitmask_inplace: local_logits must be a CUDA tensor");
  const int dev = local_logits.get_device();
  const c10::cuda::CUDAGuard device_guard(dev);

  TORCH_CHECK(
      local_logits.dim() == 2 && local_logits.is_contiguous(),
      "apply_local_grammar_bitmask_inplace: local_logits must be contiguous 2D [M, V_local]");
  TORCH_CHECK(
      local_logits.scalar_type() == torch::kBFloat16 ||
          local_logits.scalar_type() == torch::kFloat32,
      "apply_local_grammar_bitmask_inplace: local_logits must be bfloat16 or float32");
  TORCH_CHECK(
      logits_indices.dim() == 1,
      "apply_local_grammar_bitmask_inplace: logits_indices must be 1D [num_masks]");
  TORCH_CHECK(
      cu_num_logits.dim() == 1 && cu_num_logits.is_cuda() &&
          cu_num_logits.get_device() == dev && cu_num_logits.is_contiguous() &&
          cu_num_logits.scalar_type() == torch::kInt32 && cu_num_logits.numel() >= 1,
      "apply_local_grammar_bitmask_inplace: cu_num_logits must be contiguous 1D CUDA int32 [num_reqs + 1]");
  TORCH_CHECK(
      bitmask.dim() == 2,
      "apply_local_grammar_bitmask_inplace: bitmask must be 2D [num_masks, bitmask_stride]");
  TORCH_CHECK(
      mask_stride >= 1,
      "apply_local_grammar_bitmask_inplace: mask_stride must be >= 1, got ", mask_stride);
  TORCH_CHECK(
      word_offset >= 0,
      "apply_local_grammar_bitmask_inplace: word_offset must be >= 0, got ", word_offset);
  TORCH_CHECK(
      effective_local_vocab >= 0,
      "apply_local_grammar_bitmask_inplace: effective_local_vocab must be >= 0, got ",
      effective_local_vocab);

  const int64_t M = local_logits.size(0);
  const int64_t v_local = local_logits.size(1);
  const int64_t num_masks = logits_indices.size(0);
  const int64_t num_reqs = cu_num_logits.numel() - 1;
  const int64_t bitmask_stride = bitmask.size(1);
  TORCH_CHECK(
      bitmask.size(0) >= num_masks,
      "apply_local_grammar_bitmask_inplace: bitmask.size(0) (", bitmask.size(0),
      ") < num_masks (", num_masks, ")");

  auto resolve_cuda_or_uva_i32 =
      [dev](const torch::Tensor& t, const char* arg_name) -> const int32_t* {
    TORCH_CHECK(
        t.scalar_type() == torch::kInt32 && t.is_contiguous(),
        "apply_local_grammar_bitmask_inplace: ", arg_name, " must be contiguous int32");
    if (t.is_cuda()) {
      TORCH_CHECK(
          t.get_device() == dev,
          "apply_local_grammar_bitmask_inplace: ", arg_name,
          " must be on CUDA device ", dev);
      return t.data_ptr<int32_t>();
    }
    TORCH_CHECK(
        t.is_pinned(),
        "apply_local_grammar_bitmask_inplace: ", arg_name,
        " must be a CUDA tensor or pinned UVA host tensor");
    void* dev_ptr = nullptr;
    cudaError_t err = cudaHostGetDevicePointer(&dev_ptr, t.data_ptr(), 0);
    TORCH_CHECK(
        err == cudaSuccess,
        "apply_local_grammar_bitmask_inplace: cudaHostGetDevicePointer failed for ",
        arg_name, ": ", cudaGetErrorString(err));
    return reinterpret_cast<const int32_t*>(dev_ptr);
  };

  // Validate dtypes/devices/UVA even on early-return empty shapes.
  const int32_t* logits_indices_ptr = resolve_cuda_or_uva_i32(logits_indices, "logits_indices");
  const int32_t* bitmask_ptr = resolve_cuda_or_uva_i32(bitmask, "bitmask");

  if (num_masks == 0 || M == 0 || v_local == 0 || num_reqs == 0) {
    return;
  }

  const int64_t eff_v = std::min<int64_t>(v_local, effective_local_vocab);
  const int64_t total_words = (v_local + 31ll) >> 5;
  int64_t grid_x = (total_words + 255ll) >> 8;  // 256 words (8192 cols) per CTA
  if (grid_x < 1ll) grid_x = 1ll;
  if (grid_x > 64ll) grid_x = 64ll;
  const dim3 grid(static_cast<unsigned int>(grid_x), static_cast<unsigned int>(num_masks));
  const cudaStream_t stream = c10::cuda::getCurrentCUDAStream(dev).stream();

  if (local_logits.scalar_type() == torch::kBFloat16) {
    apply_local_grammar_bitmask_inplace_kernel<__nv_bfloat16><<<grid, 256u, 0, stream>>>(
        reinterpret_cast<__nv_bfloat16*>(local_logits.data_ptr()),
        logits_indices_ptr,
        cu_num_logits.data_ptr<int32_t>(),
        bitmask_ptr,
        M,
        v_local,
        num_reqs,
        bitmask_stride,
        mask_stride,
        word_offset,
        eff_v);
  } else {
    apply_local_grammar_bitmask_inplace_kernel<float><<<grid, 256u, 0, stream>>>(
        local_logits.data_ptr<float>(),
        logits_indices_ptr,
        cu_num_logits.data_ptr<int32_t>(),
        bitmask_ptr,
        M,
        v_local,
        num_reqs,
        bitmask_stride,
        mask_stride,
        word_offset,
        eff_v);
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

// ============================================================================
// Kernel 7: Fused Stochastic Prep Kernel (grid=(num_reqs,), block=64, 0 spills)
//   Replaces ~65 eager Python/PyTorch ops (gather sampling params, verify_draft_ids,
//   3x Mueller 32-bit bijective hash for gumbel_seeds / u_accept / u_sample).
// ============================================================================

__device__ __forceinline__ bool check_cu_valid_64(
    const void* cu_num_logits_ptr,
    bool cu_is_i64,
    int64_t num_reqs,
    int64_t M,
    uint32_t* s_warp_u) {
  const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
  const uint32_t lane = tid & 31u;
  const uint32_t warp = tid >> 5u;
  bool ok = true;
  if (tid == 0u) {
    const int64_t first = load_index_i32_or_i64(cu_num_logits_ptr, 0ll, cu_is_i64);
    const int64_t last = load_index_i32_or_i64(cu_num_logits_ptr, num_reqs, cu_is_i64);
    if (first != 0ll || last != M) {
      ok = false;
    }
  }
  for (int64_t i = static_cast<int64_t>(tid); i < num_reqs; i += 64ll) {
    const int64_t a = load_index_i32_or_i64(cu_num_logits_ptr, i, cu_is_i64);
    const int64_t b = load_index_i32_or_i64(cu_num_logits_ptr, i + 1ll, cu_is_i64);
    if (a < 0ll || b < a || b > M) {
      ok = false;
    }
  }
  const uint32_t warp_ok = __all_sync(0xffffffffu, ok) ? 1u : 0u;
  if (lane == 0u) {
    s_warp_u[warp] = warp_ok;
  }
  __syncthreads();
  const bool all_ok = (s_warp_u[0] != 0u) && (s_warp_u[1] != 0u);
  __syncthreads();
  return all_ok;
}

__global__ __launch_bounds__(64, 8) void tp2_dist_stoch_prep_kernel(
    const void* __restrict__ cu_num_logits_ptr,
    bool cu_is_i64,
    const void* __restrict__ expanded_idx_ptr,
    bool exp_idx_is_i64,
    const void* __restrict__ positions_ptr,
    bool pos_is_i64,
    const void* __restrict__ draft_sampled_ptr,
    bool draft_is_i64,
    bool has_drafts,
    const float* __restrict__ ss_temp,
    const float* __restrict__ ss_top_p,
    const int32_t* __restrict__ ss_top_k,
    const float* __restrict__ ss_min_p,
    const void* __restrict__ ss_seeds_ptr,
    bool seeds_is_i64,
    int64_t num_reqs,
    int64_t M,
    int64_t state_len,
    int64_t step_counter,
    int64_t vocab_size,
    bool all_pure_temp,
    bool all_unseeded,
    float* __restrict__ out_row_temp,
    float* __restrict__ out_row_top_p,
    int32_t* __restrict__ out_row_top_k,
    float* __restrict__ out_row_min_p,
    int64_t* __restrict__ out_verify_draft_ids,
    int64_t* __restrict__ out_gumbel_seeds,
    float* __restrict__ out_u_accept,
    float* __restrict__ out_u_sample,
    uint8_t* __restrict__ out_row_meta_invalid,
    int32_t* __restrict__ out_certified_flag) {
  const int64_t req = static_cast<int64_t>(blockIdx.x);
  const int64_t tid = static_cast<int64_t>(threadIdx.x);

  __shared__ uint32_t s_warp_ok[2];

  if (req == 0ll && tid == 0ll) {
    out_certified_flag[0] = 1;
  }

  const bool cu_ok = check_cu_valid_64(cu_num_logits_ptr, cu_is_i64, num_reqs, M, s_warp_ok);
  if (!cu_ok) {
    // Non-monotonic or out-of-bounds cu_num_logits: initialize all scratch rows
    // with safe defaults & invalid flags without indexing via cu_num_logits.
    const int64_t gtid = req * 64ll + tid;
    const int64_t gstride = num_reqs * 64ll;
    for (int64_t m = gtid; m < M; m += gstride) {
      out_row_temp[m] = 1.0f;
      out_row_top_p[m] = 1.0f;
      out_row_top_k[m] = 0;
      out_row_min_p[m] = 0.0f;
      out_verify_draft_ids[m] = -1ll;
      out_gumbel_seeds[m] = 0ll;
      out_u_accept[m] = 0.5f;
      out_u_sample[m] = 0.5f;
      out_row_meta_invalid[m] = 1u;
    }
    return;
  }

  const int64_t r0 = load_index_i32_or_i64(cu_num_logits_ptr, req, cu_is_i64);
  const int64_t r1 = load_index_i32_or_i64(cu_num_logits_ptr, req + 1ll, cu_is_i64);
  const int64_t count = r1 - r0;

  for (int64_t k = tid; k < count; k += 64ll) {
    const int64_t m = r0 + k;
    const int64_t req_idx = load_index_i32_or_i64(expanded_idx_ptr, m, exp_idx_is_i64);
    const int64_t pos = load_index_i32_or_i64(positions_ptr, m, pos_is_i64);

    if (req_idx < 0ll || req_idx >= state_len) {
      out_row_temp[m] = 1.0f;
      out_row_top_p[m] = 1.0f;
      out_row_top_k[m] = 0;
      out_row_min_p[m] = 0.0f;
      out_verify_draft_ids[m] = -1ll;
      out_gumbel_seeds[m] = 0ll;
      out_u_accept[m] = 0.5f;
      out_u_sample[m] = 0.5f;
      out_row_meta_invalid[m] = 1u;
      continue;
    }

    const float temp = ss_temp[req_idx];
    const bool temp_ok = isfinite(temp) && (temp > 0.0f);
    out_row_temp[m] = temp_ok ? temp : 1.0f;
    bool params_ok = temp_ok;
    if (all_pure_temp) {
      out_row_top_p[m] = 1.0f;
      out_row_top_k[m] = 0;
      out_row_min_p[m] = 0.0f;
    } else {
      const float raw_tp = ss_top_p[req_idx];
      const float raw_mp = ss_min_p[req_idx];
      if (!isfinite(raw_tp) || !isfinite(raw_mp)) {
        params_ok = false;
        out_row_top_p[m] = 1.0f;
        out_row_top_k[m] = 0;
        out_row_min_p[m] = 0.0f;
      } else {
        out_row_top_p[m] = raw_tp;
        const int32_t raw_tk = ss_top_k[req_idx];
        out_row_top_k[m] =
            (raw_tk <= 0 || static_cast<int64_t>(raw_tk) >= vocab_size) ? 0 : raw_tk;
        out_row_min_p[m] = raw_mp;
      }
    }

    if (has_drafts && k < count - 1ll) {
      out_verify_draft_ids[m] =
          load_index_i32_or_i64(draft_sampled_ptr, m + 1ll, draft_is_i64);
    } else {
      out_verify_draft_ids[m] = -1ll;
    }

    // Wave B8 Bug fix #1 (PRNG rank-safety): when all_unseeded == true, NEVER read
    // ss_seeds_ptr (vLLM assigns independent random signed int64 seeds per TP rank!).
    const int64_t unseeded_key = static_cast<int64_t>(
        (static_cast<uint64_t>(step_counter) << 16) ^ static_cast<uint64_t>(req_idx));
    int64_t rng_seed = unseeded_key;
    if (!all_unseeded && ss_seeds_ptr != nullptr) {
      const int64_t raw_seed = load_index_i32_or_i64(ss_seeds_ptr, req_idx, seeds_is_i64);
      if (raw_seed >= 0ll) {
        rng_seed = raw_seed;
      }
    }

    const uint64_t g_lo = static_cast<uint64_t>(flan_hash_u32(rng_seed, pos, 0x7A3C19u));
    const uint64_t g_hi = static_cast<uint64_t>(flan_hash_u32(rng_seed, pos, 0x19F4E2u));
    out_gumbel_seeds[m] = static_cast<int64_t>(g_lo | (g_hi << 32));
    out_u_accept[m] = flan_uniform_open01(rng_seed, pos, 0x2B9E41u);
    out_u_sample[m] = flan_uniform_open01(rng_seed, pos, 0x51A7F3u);
    out_row_meta_invalid[m] = params_ok ? 0u : 1u;
  }
}

// ============================================================================
// Kernel 7b & 7c: Zero-Fallback Exact Distributed Tail top_p / min_p / top_k
//   - Kernel 7b (grid=1, block=256, ~1.2 us): classifies every row on GPU into
//     mode 0 (certified by top-64 / pure-temp / invalid), mode 1 (pure min_p),
//     mode 2 (top_p w/ or w/o min_p), mode 3 (top_k > 64 only), or mode 4
//     (top_k > 64 + top_p < 1.0), compacting uncertified row indices in strict
//     ascending order (100% bit-identical across TP=2 ranks, ZERO D2H syncs).
//   - Kernel 7c (grid=min(M, kMaxCTAs, slot_cap), block=256, <= 4.6 KiB SMEM,
//     0 spills): exits immediately (~1.3 us, 0 PCIe traffic) when uncert_count == 0;
//     otherwise runs exact 256-bin (8-bit) ordered-u32 distributed radix search
//     (4 rounds = bit-exact 32-bit IEEE-754 tau_key!) + exact ascending-gid tie
//     inclusion + exact filtered Z_filt, p_draft, and residual Philox Gumbel-Max.
// ============================================================================

static constexpr uint32_t kTailHistPayloadPacks = 128u;  // 256 * 8 B = 2048 B = 128 uint4
static constexpr size_t kTailHistPayloadBytes =
    static_cast<size_t>(kTailHistPayloadPacks) * 16u;

struct alignas(16) TailFinalPayload {
  float z_filt;
  float draft_w;
  float gumbel_val;
  uint32_t draft_kept;
  int64_t gumbel_id;
  uint64_t pad0;
};
static_assert(sizeof(TailFinalPayload) == 32, "TailFinalPayload size mismatch");
static_assert(sizeof(TailFinalPayload) % 16 == 0, "TailFinalPayload must be 16B aligned");

__global__ __launch_bounds__(256, 2) void tp2_dist_stoch_classify_tail_kernel(
    const float* __restrict__ row_top_p,
    const int32_t* __restrict__ row_top_k,
    const float* __restrict__ row_min_p,
    const uint8_t* __restrict__ row_meta_invalid,
    const float* __restrict__ global_lse,
    const float* __restrict__ global_max,
    const float* __restrict__ top64_vals,
    const float* __restrict__ top64_mass,
    int64_t M,
    bool fast_delta,
    uint8_t* __restrict__ out_row_uncert,
    int32_t* __restrict__ out_uncert_rows,
    int32_t* __restrict__ out_uncert_count,
    int32_t* __restrict__ out_tail_max_rounds) {
  const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
  const uint32_t lane = tid & 31u;
  const uint32_t warp = tid >> 5u;

  __shared__ uint32_t s_warp_u[9];
  __shared__ uint32_t s_warp_max[8];

  uint32_t total_uncert = 0u;
  uint32_t local_max_mode = 0u;

  for (int64_t base = 0ll; base < M; base += 256ll) {
    const int64_t m = base + static_cast<int64_t>(tid);
    uint8_t mode = 0u;
    if (m < M) {
      const float top_p = row_top_p[m];
      const int32_t top_k = row_top_k[m];
      const float min_p = row_min_p[m];
      const float g_max = global_max[m];
      const float g_lse = global_lse[m];
      const bool is_pure_temp = (top_p >= 1.0f) && (top_k <= 0) && (min_p <= 0.0f);
      const bool row_invalid =
          (row_meta_invalid[m] != 0u) || !isfinite(g_max) || (g_max <= -1e30f) || !isfinite(g_lse);
      if (!row_invalid && !is_pure_temp) {
        const float min_p_cutoff =
            (min_p > 0.0f) ? __fadd_rn(g_max, logf(fmaxf(min_p, 1e-38f))) : neg_inf_f();
        const bool is_topk_cov = (top_k > 0) && (top_k <= 64);
        const float val63 = top64_vals[static_cast<size_t>(m) * 64u + 63u];
        const bool min_p_cov =
            (min_p > 0.0f) && isfinite(min_p_cutoff) && (val63 < min_p_cutoff);
        const bool top_p_cov =
            (top_k <= 0) && (min_p <= 0.0f) && (top_p < 1.0f) &&
            isfinite(top64_mass[m]) && (top64_mass[m] >= top_p);
        if (!(is_topk_cov || min_p_cov || top_p_cov)) {
          if (top_k > 64) {
            mode = (top_p < 1.0f) ? 4u : 3u;
          } else if (top_p < 1.0f) {
            mode = 2u;
          } else {
            mode = 1u;
          }
        }
      }
      out_row_uncert[m] = mode;
      if (static_cast<uint32_t>(mode) > local_max_mode) {
        local_max_mode = static_cast<uint32_t>(mode);
      }
    }

    uint32_t step_cnt = 0u;
    const uint32_t excl = block_scan_excl_256((mode != 0u) ? 1u : 0u, s_warp_u, &step_cnt);
    if (m < M && mode != 0u) {
      out_uncert_rows[total_uncert + excl] = static_cast<int32_t>(m);
    }
    total_uncert += step_cnt;
    __syncthreads();
  }

  uint32_t wm = local_max_mode;
#pragma unroll
  for (int d = 16; d > 0; d >>= 1) {
    const uint32_t ov = __shfl_down_sync(0xffffffffu, wm, d);
    if (ov > wm) wm = ov;
  }
  if (lane == 0u) s_warp_max[warp] = wm;
  __syncthreads();
  if (warp == 0u) {
    uint32_t gm = (lane < 8u) ? s_warp_max[lane] : 0u;
#pragma unroll
    for (int d = 4; d > 0; d >>= 1) {
      const uint32_t ov = __shfl_down_sync(0xffffffffu, gm, d);
      if (ov > gm) gm = ov;
    }
    if (lane == 0u) {
      out_uncert_count[0] = static_cast<int32_t>(total_uncert);
      int32_t rounds = 0;
      if (total_uncert > 0u) {
        if (gm == 1u) {
          rounds = 1;
        } else if (gm <= 3u) {
          // fast_delta reserves e_final drain slot strictly above max IPC round (1+4+1=6 < 7).
          rounds = fast_delta ? 7 : 5;
        } else {
          // fast_delta reserves e_final drain slot strictly above max IPC round (8+1=9 < 11).
          rounds = fast_delta ? 11 : 9;
        }
      }
      out_tail_max_rounds[0] = rounds;
    }
  }
}

// 0-atomic warp-privatized histogram update via __match_any_sync:
// aggregates matching lanes in registers inside each warp so only the unique
// leader lane performs a plain non-atomic RMW into warp-private SMEM[warp][bin].
// Warp-privatized radix histogram update (NO while(m) divergence loop):
//   - On shift == 24 (all elements pass prefix): fast 5-step butterfly + single
//     lane-0 RMW when all 32 lanes hit the same hot exponent bin; otherwise plain
//     warp-private atomicAdd (8x lower contention than CTA-shared [256]).
//   - On shift < 24 (99.9%+ filtered out): skip all warp intrinsics immediately!
__device__ __forceinline__ void tail_radix_accum_elem(
    float raw_v,
    int64_t gid,
    float scale,
    float soft_cap,
    float temp,
    float g_max,
    float min_p,
    float min_p_cutoff,
    int64_t top0_id,
    uint32_t shift,
    uint32_t prefix,
    bool has_lower_bound,
    uint32_t lower_bound_key,
    uint32_t warp,
    uint32_t lane,
    float (*s_warp_mass)[256],
    uint32_t (*s_warp_cnt)[256]) {
  bool valid = isfinite(raw_v) && (raw_v > -1e30f);
  uint32_t bin = 0u;
  float w = 0.0f;
  if (valid) {
    const float s = transform_logit(raw_v, scale, soft_cap, temp);
    if (!isfinite(s) || s <= -1e30f || (min_p > 0.0f && s < min_p_cutoff && gid != top0_id)) {
      valid = false;
    } else {
      const uint32_t key = float_to_ordered_u32(s);
      if ((has_lower_bound && key <= lower_bound_key) ||
          (shift < 24u && (key >> (shift + 8u)) != prefix)) {
        valid = false;
      } else {
        bin = (key >> shift) & 0xffu;
        const float diff = __fsub_rn(s, g_max);
        // exp(-105) ~= 2.5e-46 < 2^-150, strictly flushes to +0.0f in IEEE-754 FP32.
        w = (diff < -105.0f) ? 0.0f : expf(diff);
      }
    }
  }
  if (shift == 24u) {
    const uint32_t active = __activemask();
    const uint32_t valid_mask = __ballot_sync(active, valid);
    if (!valid) return;
    const uint32_t match = __match_any_sync(valid_mask, bin);
    if (match == 0xffffffffu) {
      float sw = w;
#pragma unroll
      for (int d = 16; d > 0; d >>= 1) {
        sw = __fadd_rn(sw, __shfl_down_sync(0xffffffffu, sw, d));
      }
      if (lane == 0u) {
        s_warp_mass[warp][bin] = __fadd_rn(s_warp_mass[warp][bin], sw);
        s_warp_cnt[warp][bin] += 32u;
      }
      return;
    }
    if (w != 0.0f) atomicAdd(&s_warp_mass[warp][bin], w);
    atomicAdd(&s_warp_cnt[warp][bin], 1u);
  } else {
    if (!valid) return;
    if (w != 0.0f) atomicAdd(&s_warp_mass[warp][bin], w);
    atomicAdd(&s_warp_cnt[warp][bin], 1u);
  }
}

__device__ __forceinline__ void tail_radix_warp_zero_and_reduce(
    uint32_t tid,
    float (*s_warp_mass)[256],
    uint32_t (*s_warp_cnt)[256],
    float* s_hist_mass,
    uint32_t* s_hist_cnt) {
  float sm = 0.0f;
  uint32_t sc = 0u;
#pragma unroll
  for (uint32_t w = 0u; w < 8u; ++w) {
    sm = __fadd_rn(sm, s_warp_mass[w][tid]);
    sc += s_warp_cnt[w][tid];
  }
  s_hist_mass[tid] = sm;
  s_hist_cnt[tid] = sc;
}

// Monotonicity proof for tail_delta_bin(s, g_max) (0.03125 = 1/32 logit width):
//   Bins 0..254 cover delta in [0, 7.96875); bin 255 covers delta >= 7.96875f.
//   For any finite s1 <= s2 and finite g_max, IEEE-754 RN subtraction gives
//   delta1 = __fsub_rn(g_max, s1) >= __fsub_rn(g_max, s2) = delta2.
//   Since multiplication by 32.0f (exact power of 2), floor, and clamp to [0, 255]
//   are all monotonically non-decreasing, bin(s1) >= bin(s2).
//   Contrapositively, bin(s1) < bin(s2) => s1 > s2 strictly (and hence
//   float_to_ordered_u32(s1) > float_to_ordered_u32(s2) strictly).
//   Elements sharing the exact cutoff bin b* are collected and sorted by exact
//   (float_to_ordered_u32(s) desc, gid asc), eliminating all boundary ambiguity.
__device__ __forceinline__ uint32_t tail_delta_bin(float s, float g_max) {
  const float delta = __fsub_rn(g_max, s);
  if (!(delta > 0.0f)) return 0u;
  if (delta >= 7.96875f) return 255u;
  const int b = __float2int_rd(__fmul_rn(delta, 32.0f));
  if (b <= 0) return 0u;
  if (b >= 255) return 255u;
  return static_cast<uint32_t>(b);
}

// Fast register-accumulated delta bin update:
//   - 99%+ of vocab (delta >= 7.96875f -> bin 255): zero SMEM touches! Accumulates
//     into thread-local (t_ovf_mass, t_ovf_cnt), skipping expf when diff < -105.0f.
//   - <1% of vocab (delta < 7.96875f -> bin < 255): direct warp-private atomicAdd
//     (zero inter-warp contention, zero while(m) divergence loop).
__device__ __forceinline__ void tail_delta_accum_elem(
    float raw_v,
    int64_t gid,
    float scale,
    float soft_cap,
    float temp,
    float g_max,
    float min_p,
    float min_p_cutoff,
    int64_t top0_id,
    uint32_t warp,
    float& t_ovf_mass,
    uint32_t& t_ovf_cnt,
    float (*s_warp_mass)[256],
    uint32_t (*s_warp_cnt)[256]) {
  if (!isfinite(raw_v) || raw_v <= -1e30f) return;
  const float s = transform_logit(raw_v, scale, soft_cap, temp);
  if (!isfinite(s) || s <= -1e30f || (min_p > 0.0f && s < min_p_cutoff && gid != top0_id)) {
    return;
  }
  const uint32_t bin = tail_delta_bin(s, g_max);
  const float diff = __fsub_rn(s, g_max);
  if (bin == 255u) {
    if (diff >= -105.0f) {
      t_ovf_mass = __fadd_rn(t_ovf_mass, expf(diff));
    }
    t_ovf_cnt += 1u;
  } else {
    const float w = (diff < -105.0f) ? 0.0f : expf(diff);
    atomicAdd(&s_warp_mass[warp][bin], w);
    atomicAdd(&s_warp_cnt[warp][bin], 1u);
  }
}

template <typename LogitT, bool kDeltaMode>
__device__ __forceinline__ void tail_hist_scan_row(
    const LogitT* __restrict__ row_ptr,
    int64_t valid_cols,
    int64_t vocab_start,
    float scale,
    float soft_cap,
    float temp,
    float g_max,
    float min_p,
    float min_p_cutoff,
    int64_t top0_id,
    uint32_t shift,
    uint32_t prefix,
    bool has_lower_bound,
    uint32_t lower_bound_key,
    float (*s_warp_mass)[256],
    uint32_t (*s_warp_cnt)[256],
    float* s_hist_mass,
    uint32_t* s_hist_cnt,
    float* s_warp_f,
    uint32_t* s_warp_u) {
  const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
  const uint32_t warp = tid >> 5u;
  const uint32_t lane = tid & 31u;

#pragma unroll
  for (uint32_t w = 0u; w < 8u; ++w) {
    s_warp_mass[w][tid] = 0.0f;
    s_warp_cnt[w][tid] = 0u;
  }
  __syncthreads();

  float t_ovf_mass = 0.0f;
  uint32_t t_ovf_cnt = 0u;

  auto accum_one = [&](float rv, int64_t gid) {
    if constexpr (kDeltaMode) {
      tail_delta_accum_elem(
          rv, gid, scale, soft_cap, temp, g_max, min_p, min_p_cutoff, top0_id,
          warp, t_ovf_mass, t_ovf_cnt, s_warp_mass, s_warp_cnt);
    } else {
      tail_radix_accum_elem(
          rv, gid, scale, soft_cap, temp, g_max, min_p, min_p_cutoff, top0_id,
          shift, prefix, has_lower_bound, lower_bound_key, warp, lane,
          s_warp_mass, s_warp_cnt);
    }
  };

  constexpr int64_t kVecMask = std::is_same_v<LogitT, float> ? 3ll : 7ll;
  const bool can_vec = ((reinterpret_cast<uintptr_t>(row_ptr) & 15u) == 0u);
  const int64_t j_vec_end = can_vec ? (valid_cols & ~kVecMask) : 0ll;

  if (can_vec && j_vec_end > 0ll) {
    if constexpr (std::is_same_v<LogitT, float>) {
      const float4* const row_f4 = reinterpret_cast<const float4*>(row_ptr);
      const int64_t q_end = j_vec_end >> 2;
      for (int64_t q = static_cast<int64_t>(tid); q < q_end; q += 256ll) {
        const float4 v4 = row_f4[q];
        const int64_t g0 = vocab_start + (q << 2);
        accum_one(v4.x, g0 + 0ll);
        accum_one(v4.y, g0 + 1ll);
        accum_one(v4.z, g0 + 2ll);
        accum_one(v4.w, g0 + 3ll);
      }
    } else {
      const uint4* const row_u4 = reinterpret_cast<const uint4*>(row_ptr);
      const int64_t q_end = j_vec_end >> 3;
      for (int64_t q = static_cast<int64_t>(tid); q < q_end; q += 256ll) {
        const uint4 v8 = row_u4[q];
        const int64_t g0 = vocab_start + (q << 3);
        {
          const float2 f01 = bf16x2_u32_to_float2(v8.x);
          const float2 f23 = bf16x2_u32_to_float2(v8.y);
          accum_one(f01.x, g0 + 0ll);
          accum_one(f01.y, g0 + 1ll);
          accum_one(f23.x, g0 + 2ll);
          accum_one(f23.y, g0 + 3ll);
        }
        {
          const float2 f45 = bf16x2_u32_to_float2(v8.z);
          const float2 f67 = bf16x2_u32_to_float2(v8.w);
          accum_one(f45.x, g0 + 4ll);
          accum_one(f45.y, g0 + 5ll);
          accum_one(f67.x, g0 + 6ll);
          accum_one(f67.y, g0 + 7ll);
        }
      }
    }
  }

  for (int64_t j = j_vec_end + static_cast<int64_t>(tid); j < valid_cols; j += 256ll) {
    accum_one(logit_to_float(row_ptr[j]), vocab_start + j);
  }
  __syncthreads();
  tail_radix_warp_zero_and_reduce(tid, s_warp_mass, s_warp_cnt, s_hist_mass, s_hist_cnt);
  if constexpr (kDeltaMode) {
    float om = t_ovf_mass;
    uint32_t oc = t_ovf_cnt;
#pragma unroll
    for (int d = 16; d > 0; d >>= 1) {
      om = __fadd_rn(om, __shfl_down_sync(0xffffffffu, om, d));
      oc += __shfl_down_sync(0xffffffffu, oc, d);
    }
    if (lane == 0u) {
      s_warp_f[warp] = om;
      s_warp_u[warp] = oc;
    }
    __syncthreads();
    if (warp == 0u) {
      float gm = (lane < 8u) ? s_warp_f[lane] : 0.0f;
      uint32_t gc = (lane < 8u) ? s_warp_u[lane] : 0u;
#pragma unroll
      for (int d = 4; d > 0; d >>= 1) {
        gm = __fadd_rn(gm, __shfl_down_sync(0xffffffffu, gm, d));
        gc += __shfl_down_sync(0xffffffffu, gc, d);
      }
      if (lane == 0u) {
        s_hist_mass[255] = __fadd_rn(s_hist_mass[255], gm);
        s_hist_cnt[255] += gc;
      }
    }
  }
  __syncthreads();
}

__device__ __forceinline__ void bitonic_sort_pow2_key_tag(
    uint32_t* s_key, uint32_t* s_tag, uint32_t n_pow2) {
  const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
  for (uint32_t k = 2u; k <= n_pow2; k <<= 1u) {
    for (uint32_t j = k >> 1u; j > 0u; j >>= 1u) {
      for (uint32_t i = tid; i < n_pow2; i += 256u) {
        const uint32_t ixj = i ^ j;
        if (ixj > i) {
          const bool asc_dir = ((i & k) == 0u);
          const uint32_t ka = s_key[i];
          const uint32_t ta = s_tag[i];
          const uint32_t kb = s_key[ixj];
          const uint32_t tb = s_tag[ixj];
          const bool a_before_b = (ka > kb) || (ka == kb && ta < tb);
          if (asc_dir ? !a_before_b : a_before_b) {
            s_key[i] = kb;
            s_tag[i] = tb;
            s_key[ixj] = ka;
            s_tag[ixj] = ta;
          }
        }
      }
      __syncthreads();
    }
  }
}

__device__ __forceinline__ int tail_delta_classify_elem(
    float raw_v,
    int64_t gid,
    float scale,
    float soft_cap,
    float temp,
    float g_max,
    float min_p,
    float min_p_cutoff,
    int64_t top0_id,
    uint32_t b_star,
    float& out_s) {
  out_s = neg_inf_f();
  if (!isfinite(raw_v) || raw_v <= -1e30f) return -1;
  const float s = transform_logit(raw_v, scale, soft_cap, temp);
  if (!isfinite(s) || s <= -1e30f) return -1;
  if (min_p > 0.0f && s < min_p_cutoff && gid != top0_id) return -1;
  const uint32_t bin = tail_delta_bin(s, g_max);
  if (bin > b_star) return -1;
  out_s = s;
  return (bin < b_star) ? 1 : 0;  // 1 = strictly kept, 0 = candidate in b*
}

__device__ __forceinline__ uint32_t tail_compute_top_p_k_tie(
    float top_p,
    double z_pre,
    double m_gt,
    float w_eq,
    uint32_t c_gt,
    uint32_t c_eq_limit) {
  if (c_eq_limit == 0u) return 0u;
  if (top_p <= 0.0f) return (c_gt == 0u) ? 1u : 0u;
  const double target = static_cast<double>(top_p) * z_pre;
  const double rem = target - m_gt;
  if (rem <= 0.0) {
    return (c_gt == 0u) ? 1u : 0u;
  }
  if (!(w_eq > 0.0f) || !isfinite(w_eq)) {
    return c_eq_limit;
  }
  const double raw = ceil(rem / static_cast<double>(w_eq));
  uint32_t k_tie = 1u;
  if (raw >= static_cast<double>(c_eq_limit)) {
    k_tie = c_eq_limit;
  } else if (raw >= 1.0) {
    k_tie = static_cast<uint32_t>(raw);
  }
  // Exact FP32 excl_cum < top_p boundary polish (at most 4 steps).
  const float z_f = static_cast<float>(z_pre);
  if (z_f > 0.0f && isfinite(z_f)) {
    const uint32_t min_k = (c_gt == 0u) ? 1u : 0u;
    for (int it = 0; it < 4 && k_tie < c_eq_limit; ++it) {
      const float excl =
          static_cast<float>(m_gt + static_cast<double>(k_tie) * static_cast<double>(w_eq)) / z_f;
      if (excl < top_p) {
        ++k_tie;
      } else {
        break;
      }
    }
    for (int it = 0; it < 4 && k_tie > min_k; ++it) {
      const float excl_prev =
          static_cast<float>(m_gt + static_cast<double>(k_tie - 1u) * static_cast<double>(w_eq)) /
          z_f;
      if (excl_prev >= top_p) {
        --k_tie;
      } else {
        break;
      }
    }
  }
  return k_tie;
}

__device__ __forceinline__ bool tail_final_eval_elem(
    float raw_v,
    int64_t gid,
    float scale,
    float soft_cap,
    float temp,
    float min_p,
    float min_p_cutoff,
    int64_t top0_id,
    uint32_t tau_key,
    bool keep_eq,
    float& out_s) {
  out_s = neg_inf_f();
  if (!isfinite(raw_v) || raw_v <= -1e30f) return false;
  const float s = transform_logit(raw_v, scale, soft_cap, temp);
  if (!isfinite(s) || s <= -1e30f) return false;
  if (min_p > 0.0f && s < min_p_cutoff && gid != top0_id) return false;
  const uint32_t key = float_to_ordered_u32(s);
  const bool kept = keep_eq ? (key >= tau_key) : (key > tau_key);
  if (kept) {
    out_s = s;
  }
  return kept;
}

__device__ __forceinline__ void tail_final_accum_kept(
    float raw_v,
    float s,
    int64_t gid,
    uint32_t r_u32,
    float g_max,
    int64_t draft_id,
    float& t_z_filt,
    float& t_gval,
    int64_t& t_gid,
    uint32_t* s_draft_kept,
    float* s_draft_w) {
  const float w = expf(__fsub_rn(s, g_max));
  t_z_filt += w;
  if (gid == draft_id) {
    *s_draft_kept = 1u;
    *s_draft_w = w;
  } else {
    gumbel_update(raw_v, s, r_u32, gid, t_gval, t_gid);
  }
}

template <typename LogitT, bool kUsePdl>
__global__ __launch_bounds__(256, 2) void tp2_dist_stoch_tail_ipc_kernel(
    const LogitT* __restrict__ logits_local,
    const float* __restrict__ row_temp,
    const float* __restrict__ row_top_p,
    const int32_t* __restrict__ row_top_k,
    const float* __restrict__ row_min_p,
    const int64_t* __restrict__ verify_draft_ids,
    const int64_t* __restrict__ gumbel_seeds,
    const float* __restrict__ global_max,
    const int64_t* __restrict__ top64_ids,
    const uint8_t* __restrict__ row_uncert,
    const int32_t* __restrict__ uncert_rows,
    const int32_t* __restrict__ uncert_count_ptr,
    const int32_t* __restrict__ tail_max_rounds_ptr,
    uint4* __restrict__ local_buf,
    uint4* __restrict__ peer_buf,
    uint8_t* __restrict__ local_flags,
    uint8_t* __restrict__ peer_flags,
    uint64_t* __restrict__ call_epoch_ptr,
    uint32_t* __restrict__ cta_done_ptr,
    uint32_t slot_stride_packs,
    int64_t v_local,
    int64_t valid_cols,
    int64_t vocab_start,
    float scale,
    float soft_cap,
    uint32_t rank,
    bool fast_delta,
    float* __restrict__ out_tail_p_draft,
    int64_t* __restrict__ out_tail_sampled) {
  const uint32_t bid = static_cast<uint32_t>(blockIdx.x);
  const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
  const uint32_t lane = tid & 31u;
  const uint32_t warp = tid >> 5u;
  const uint32_t gdim = static_cast<uint32_t>(gridDim.x);

#if __CUDA_ARCH__ >= 900
  if constexpr (kUsePdl) {
    asm volatile("griddepcontrol.wait;");
  }
#endif

  // Total SMEM = 16 KiB union + 4 KiB histograms + ~0.3 KiB scalars = ~20.3 KiB
  // (fits comfortably with __launch_bounds__(256, 2) under 48 KiB default SMEM/CTA).
  __shared__ union {
    struct {
      float warp_mass[8][256];
      uint32_t warp_cnt[8][256];
    } radix;
    struct {
      uint32_t loc_key[256];
      uint32_t loc_rel[256];
      float loc_raw[256];
      uint32_t peer_key[256];
      uint32_t peer_rel[256];
      uint32_t all_key[512];
      uint32_t all_tag[512];
    } delta;
  } s_work;
  __shared__ float s_hist_mass[256];
  __shared__ uint32_t s_hist_cnt[256];
  __shared__ float s_peer_mass[256];
  __shared__ uint32_t s_peer_cnt[256];
  __shared__ uint32_t s_warp_u[9];
  __shared__ float s_warp_f[8];
  __shared__ int64_t s_warp_i[8];
  __shared__ TailFinalPayload s_loc_fin;
  __shared__ TailFinalPayload s_peer_fin;

  __shared__ uint64_t s_base_epoch;
  __shared__ int32_t s_uncert_count;
  __shared__ int32_t s_batch_rounds;
  __shared__ int32_t s_m;
  __shared__ uint32_t s_mode;
  __shared__ float s_temp;
  __shared__ float s_top_p;
  __shared__ uint32_t s_top_k;
  __shared__ float s_min_p;
  __shared__ float s_min_p_cutoff;
  __shared__ float s_g_max;
  __shared__ int64_t s_draft_id;
  __shared__ uint64_t s_seed;
  __shared__ int64_t s_top0_id;

  __shared__ uint32_t s_prefix;
  __shared__ double s_M_gt;
  __shared__ uint32_t s_C_gt;
  __shared__ uint32_t s_c_eq_0;
  __shared__ uint32_t s_c_eq_1;
  __shared__ double s_Z_pre;
  __shared__ double s_target_mass;
  __shared__ uint32_t s_is_count;
  __shared__ uint32_t s_init_z_from_r0;
  __shared__ uint32_t s_has_lower;
  __shared__ uint32_t s_lower_key;
  __shared__ uint32_t s_continue_phase1;

  __shared__ uint32_t s_tau_key;
  __shared__ uint32_t s_local_c_eq;
  __shared__ uint32_t s_local_k_tie;
  __shared__ uint32_t s_keep_all_eq;
  __shared__ uint32_t s_draft_kept;
  __shared__ float s_draft_w;

  __shared__ uint32_t s_delta_ok;
  __shared__ uint32_t s_b_star;
  __shared__ uint32_t s_cand_cnt;
  __shared__ uint32_t s_cutoff_rel;
  __shared__ uint32_t s_has_cutoff_rel;

  if (tid == 0u) {
    s_uncert_count = *uncert_count_ptr;
    s_batch_rounds = *tail_max_rounds_ptr;
  }
  __syncthreads();

  const int32_t uncert_count = s_uncert_count;
  const int32_t batch_rounds = s_batch_rounds;
  if (uncert_count <= 0 || batch_rounds <= 0) {
    // Fast exit when all rows are certified inside top-64 (~1.5 us, 0 PCIe traffic).
#if __CUDA_ARCH__ >= 900
    if constexpr (kUsePdl) {
      __syncthreads();
      asm volatile("griddepcontrol.launch_dependents;");
    }
#endif
    return;
  }

  if (tid == 0u) {
    s_base_epoch = ld_cg_u64(call_epoch_ptr);
  }
  __syncthreads();
  const uint64_t base_epoch = s_base_epoch;

  uint64_t* const local_flag = flag_ptr_for_cta(local_flags, static_cast<int>(bid));
  uint64_t* const peer_flag = flag_ptr_for_cta(peer_flags, static_cast<int>(bid));

  const int32_t num_batches =
      (uncert_count + static_cast<int32_t>(gdim) - 1) / static_cast<int32_t>(gdim);

  for (int32_t b = 0; b < num_batches; ++b) {
    const uint64_t batch_base =
        base_epoch + static_cast<uint64_t>(b) * static_cast<uint64_t>(batch_rounds);
    const uint64_t e_final = batch_base + static_cast<uint64_t>(batch_rounds);
    const int32_t idx = b * static_cast<int32_t>(gdim) + static_cast<int32_t>(bid);

    if (idx >= uncert_count) {
      if (b > 0) {
        if (tid == 0u) {
          st_rel_sys_u64(peer_flag, e_final);
          while (ld_acq_sys_u64(local_flag) < e_final) {
            // Drain batch b - 1 slot before returning.
          }
        }
        __syncthreads();
      }
      continue;
    }

    if (tid == 0u) {
      const int32_t m = uncert_rows[idx];
      const uint32_t mode = static_cast<uint32_t>(row_uncert[m]);
      const float g_max = global_max[m];
      const float min_p = row_min_p[m];
      const float min_p_cutoff =
          (min_p > 0.0f) ? __fadd_rn(g_max, logf(fmaxf(min_p, 1e-38f))) : neg_inf_f();

      s_m = m;
      s_mode = mode;
      s_temp = row_temp[m];
      s_top_p = row_top_p[m];
      s_top_k = static_cast<uint32_t>(row_top_k[m]);
      s_min_p = min_p;
      s_min_p_cutoff = min_p_cutoff;
      s_g_max = g_max;
      s_draft_id = verify_draft_ids[m];
      s_seed = static_cast<uint64_t>(gumbel_seeds[m]);
      s_top0_id = top64_ids[static_cast<size_t>(m) * 64u];

      s_prefix = 0u;
      s_M_gt = 0.0;
      s_C_gt = 0u;
      s_c_eq_0 = 0u;
      s_c_eq_1 = 0u;
      s_Z_pre = 0.0;
      s_target_mass = 0.0;
      s_is_count = (mode >= 3u) ? 1u : 0u;
      s_init_z_from_r0 = (mode == 2u) ? 1u : 0u;
      s_has_lower = 0u;
      s_lower_key = 0u;
      s_continue_phase1 = 0u;

      s_tau_key = 0u;
      s_local_c_eq = 0u;
      s_local_k_tie = 0u;
      s_keep_all_eq = (mode == 1u) ? 1u : 0u;
      s_draft_kept = 0u;
      s_draft_w = 0.0f;
      s_delta_ok = 0u;
      s_b_star = 0u;
      s_cand_cnt = 0u;
      s_cutoff_rel = 0u;
      s_has_cutoff_rel = 0u;
    }
    __syncthreads();

    const LogitT* const row_ptr =
        logits_local + static_cast<size_t>(s_m) * static_cast<size_t>(v_local);

    // Epoch-lockstep invariant across all modes (1, 2_fast, 2_fallback, 3, 4):
    //   Every IPC round increments e_cur by 1 (strictly alternating slot parity
    //   e_cur & 1). When fast_delta == true and gm >= 2, batch_rounds reserves
    //   e_final strictly above the maximum possible IPC round (6 < 7 for gm<=3,
    //   9 < 11 for gm==4), and every batch finishes with a 0-payload drain sync
    //   at e_final AFTER reading s_peer_fin, guaranteeing both slots 0 and 1 are
    //   completely drained on both GPUs before batch b + 1 starts.
    uint64_t e_cur = batch_base;
    bool did_fast_delta = false;
    float t_z_filt = 0.0f;
    float t_gval = neg_inf_f();
    int64_t t_gid = kInvalidTokenId;

    // Fast Path (mode == 2): 2-pass exact delta-histogram (0.03125 logit width, 256 bins).
    if (fast_delta && (s_mode == 2u) && (valid_cols <= 0x7fffffffll)) {
      e_cur += 1ull;
      tail_hist_scan_row<LogitT, true>(
          row_ptr,
          valid_cols,
          vocab_start,
          scale,
          soft_cap,
          s_temp,
          s_g_max,
          s_min_p,
          s_min_p_cutoff,
          s_top0_id,
          0u,
          0u,
          false,
          0u,
          s_work.radix.warp_mass,
          s_work.radix.warp_cnt,
          s_hist_mass,
          s_hist_cnt,
          s_warp_f,
          s_warp_u);

      const size_t slot_off_d1 =
          (e_cur & 1ull) ? static_cast<size_t>(slot_stride_packs) : static_cast<size_t>(0);
      uint4* const p_dst_d1 =
          peer_buf + slot_off_d1 + static_cast<size_t>(bid) * kTailHistPayloadPacks;
      const uint4* const l_src_d1 =
          local_buf + slot_off_d1 + static_cast<size_t>(bid) * kTailHistPayloadPacks;

      if (tid < 128u) {
        uint4 pkt;
        pkt.x = __float_as_uint(s_hist_mass[tid * 2u]);
        pkt.y = s_hist_cnt[tid * 2u];
        pkt.z = __float_as_uint(s_hist_mass[tid * 2u + 1u]);
        pkt.w = s_hist_cnt[tid * 2u + 1u];
        st_wt_u4(p_dst_d1 + tid, pkt);
      }
      __syncthreads();
      if (tid == 0u) {
        st_rel_sys_u64(peer_flag, e_cur);
        while (ld_acq_sys_u64(local_flag) < e_cur) {
          // spin on local coherent flag
        }
      }
      __syncthreads();
      if (tid < 128u) {
        const uint4 pv = ld_cv_u4(l_src_d1 + tid);
        s_peer_mass[tid * 2u] = __uint_as_float(pv.x);
        s_peer_cnt[tid * 2u] = pv.y;
        s_peer_mass[tid * 2u + 1u] = __uint_as_float(pv.z);
        s_peer_cnt[tid * 2u + 1u] = pv.w;
      }
      __syncthreads();

      if (tid == 0u) {
        double z_tot = 0.0;
        for (int bi = 0; bi < 256; ++bi) {
          const float m0 = (rank == 0u) ? s_hist_mass[bi] : s_peer_mass[bi];
          const float m1 = (rank == 0u) ? s_peer_mass[bi] : s_hist_mass[bi];
          z_tot += static_cast<double>(__fadd_rn(m0, m1));
        }
        const double target_m = static_cast<double>(s_top_p) * z_tot;
        double run_m = 0.0;
        uint32_t run_c = 0u;
        uint32_t b_star = 255u;
        uint32_t c0_star = 0u;
        uint32_t c1_star = 0u;
        bool found = false;
        for (int bi = 0; bi < 256; ++bi) {
          const uint32_t c0 = (rank == 0u) ? s_hist_cnt[bi] : s_peer_cnt[bi];
          const uint32_t c1 = (rank == 0u) ? s_peer_cnt[bi] : s_hist_cnt[bi];
          const uint32_t bc = c0 + c1;
          if (bc == 0u) continue;
          const float m0 = (rank == 0u) ? s_hist_mass[bi] : s_peer_mass[bi];
          const float m1 = (rank == 0u) ? s_peer_mass[bi] : s_hist_mass[bi];
          const double bm = static_cast<double>(__fadd_rn(m0, m1));
          if ((run_m + bm) >= target_m || target_m <= 0.0) {
            b_star = static_cast<uint32_t>(bi);
            c0_star = c0;
            c1_star = c1;
            found = true;
            break;
          }
          run_m += bm;
          run_c += bc;
        }
        const uint32_t c_tot_star = c0_star + c1_star;
        const bool fast_ok =
            found && (b_star < 255u) && (c0_star <= 256u) && (c1_star <= 256u) && (c_tot_star > 0u);
        s_delta_ok = fast_ok ? 1u : 0u;
        if (fast_ok) {
          s_b_star = b_star;
          s_M_gt = run_m;
          s_C_gt = run_c;
          s_c_eq_0 = c0_star;
          s_c_eq_1 = c1_star;
          s_Z_pre = z_tot;
          s_target_mass = target_m;
          s_cand_cnt = 0u;
        }
      }
      __syncthreads();

      if (s_delta_ok != 0u) {
        did_fast_delta = true;
        const uint32_t b_star = s_b_star;
        const uint32_t c_bin_0 = s_c_eq_0;
        const uint32_t c_bin_1 = s_c_eq_1;
        const uint32_t c_loc = (rank == 0u) ? c_bin_0 : c_bin_1;
        const uint32_t c_peer = (rank == 0u) ? c_bin_1 : c_bin_0;
        const uint32_t c_tot = c_bin_0 + c_bin_1;

        const float temp = s_temp;
        const float g_max = s_g_max;
        const float min_p = s_min_p;
        const float min_p_cutoff = s_min_p_cutoff;
        const int64_t draft_id = s_draft_id;
        const uint64_t seed = s_seed;
        const int64_t top0_id = s_top0_id;

        auto append_cand = [&](float rv, float sv, int64_t rel_j) {
          const uint32_t p = atomicAdd(&s_cand_cnt, 1u);
          if (p < 256u) {
            s_work.delta.loc_key[p] = float_to_ordered_u32(sv);
            s_work.delta.loc_rel[p] = static_cast<uint32_t>(rel_j);
            s_work.delta.loc_raw[p] = rv;
          }
        };

        // Pass 2 (THE FINAL HBM PASS!): reject bin > b*, keep bin < b*, collect bin == b*.
        constexpr int64_t kVecMask = std::is_same_v<LogitT, float> ? 3ll : 7ll;
        const bool can_vec =
            ((reinterpret_cast<uintptr_t>(row_ptr) & 15u) == 0u) &&
            ((vocab_start & kVecMask) == 0ll);
        const int64_t j_vec_end = can_vec ? (valid_cols & ~kVecMask) : 0ll;

        if (can_vec && j_vec_end > 0ll) {
          const uint64_t vstart_q = static_cast<uint64_t>(vocab_start) >> 2;
          if constexpr (std::is_same_v<LogitT, float>) {
            const float4* const row_f4 = reinterpret_cast<const float4*>(row_ptr);
            const int64_t q_end = j_vec_end >> 2;
            for (int64_t q = static_cast<int64_t>(tid); q < q_end; q += 256ll) {
              const float4 v4 = row_f4[q];
              const int64_t j0 = q << 2;
              const int64_t g0 = vocab_start + j0;
              float s0, s1, s2, s3;
              const int c0 = tail_delta_classify_elem(
                  v4.x, g0 + 0ll, scale, soft_cap, temp, g_max, min_p, min_p_cutoff, top0_id, b_star, s0);
              const int c1 = tail_delta_classify_elem(
                  v4.y, g0 + 1ll, scale, soft_cap, temp, g_max, min_p, min_p_cutoff, top0_id, b_star, s1);
              const int c2 = tail_delta_classify_elem(
                  v4.z, g0 + 2ll, scale, soft_cap, temp, g_max, min_p, min_p_cutoff, top0_id, b_star, s2);
              const int c3 = tail_delta_classify_elem(
                  v4.w, g0 + 3ll, scale, soft_cap, temp, g_max, min_p, min_p_cutoff, top0_id, b_star, s3);
              if (c0 == 1 || c1 == 1 || c2 == 1 || c3 == 1) {
                const uint4 r4 = philox4x32_10(seed, vstart_q + static_cast<uint64_t>(q));
                if (c0 == 1) {
                  tail_final_accum_kept(
                      v4.x, s0, g0 + 0ll, r4.x, g_max, draft_id, t_z_filt, t_gval, t_gid,
                      &s_draft_kept, &s_draft_w);
                }
                if (c1 == 1) {
                  tail_final_accum_kept(
                      v4.y, s1, g0 + 1ll, r4.y, g_max, draft_id, t_z_filt, t_gval, t_gid,
                      &s_draft_kept, &s_draft_w);
                }
                if (c2 == 1) {
                  tail_final_accum_kept(
                      v4.z, s2, g0 + 2ll, r4.z, g_max, draft_id, t_z_filt, t_gval, t_gid,
                      &s_draft_kept, &s_draft_w);
                }
                if (c3 == 1) {
                  tail_final_accum_kept(
                      v4.w, s3, g0 + 3ll, r4.w, g_max, draft_id, t_z_filt, t_gval, t_gid,
                      &s_draft_kept, &s_draft_w);
                }
              }
              if (c0 == 0) append_cand(v4.x, s0, j0 + 0ll);
              if (c1 == 0) append_cand(v4.y, s1, j0 + 1ll);
              if (c2 == 0) append_cand(v4.z, s2, j0 + 2ll);
              if (c3 == 0) append_cand(v4.w, s3, j0 + 3ll);
            }
          } else {
            const uint4* const row_u4 = reinterpret_cast<const uint4*>(row_ptr);
            const int64_t q_end = j_vec_end >> 3;
            for (int64_t q = static_cast<int64_t>(tid); q < q_end; q += 256ll) {
              const uint4 v8 = row_u4[q];
              const int64_t j0 = q << 3;
              const int64_t g0 = vocab_start + j0;
              {
                const float2 f01 = bf16x2_u32_to_float2(v8.x);
                const float2 f23 = bf16x2_u32_to_float2(v8.y);
                float s0, s1, s2, s3;
                const int c0 = tail_delta_classify_elem(
                    f01.x, g0 + 0ll, scale, soft_cap, temp, g_max, min_p, min_p_cutoff, top0_id, b_star, s0);
                const int c1 = tail_delta_classify_elem(
                    f01.y, g0 + 1ll, scale, soft_cap, temp, g_max, min_p, min_p_cutoff, top0_id, b_star, s1);
                const int c2 = tail_delta_classify_elem(
                    f23.x, g0 + 2ll, scale, soft_cap, temp, g_max, min_p, min_p_cutoff, top0_id, b_star, s2);
                const int c3 = tail_delta_classify_elem(
                    f23.y, g0 + 3ll, scale, soft_cap, temp, g_max, min_p, min_p_cutoff, top0_id, b_star, s3);
                if (c0 == 1 || c1 == 1 || c2 == 1 || c3 == 1) {
                  const uint4 r4 = philox4x32_10(seed, vstart_q + static_cast<uint64_t>(q << 1));
                  if (c0 == 1) {
                    tail_final_accum_kept(
                        f01.x, s0, g0 + 0ll, r4.x, g_max, draft_id, t_z_filt, t_gval, t_gid,
                        &s_draft_kept, &s_draft_w);
                  }
                  if (c1 == 1) {
                    tail_final_accum_kept(
                        f01.y, s1, g0 + 1ll, r4.y, g_max, draft_id, t_z_filt, t_gval, t_gid,
                        &s_draft_kept, &s_draft_w);
                  }
                  if (c2 == 1) {
                    tail_final_accum_kept(
                        f23.x, s2, g0 + 2ll, r4.z, g_max, draft_id, t_z_filt, t_gval, t_gid,
                        &s_draft_kept, &s_draft_w);
                  }
                  if (c3 == 1) {
                    tail_final_accum_kept(
                        f23.y, s3, g0 + 3ll, r4.w, g_max, draft_id, t_z_filt, t_gval, t_gid,
                        &s_draft_kept, &s_draft_w);
                  }
                }
                if (c0 == 0) append_cand(f01.x, s0, j0 + 0ll);
                if (c1 == 0) append_cand(f01.y, s1, j0 + 1ll);
                if (c2 == 0) append_cand(f23.x, s2, j0 + 2ll);
                if (c3 == 0) append_cand(f23.y, s3, j0 + 3ll);
              }
              {
                const float2 f45 = bf16x2_u32_to_float2(v8.z);
                const float2 f67 = bf16x2_u32_to_float2(v8.w);
                float s4, s5, s6, s7;
                const int c4 = tail_delta_classify_elem(
                    f45.x, g0 + 4ll, scale, soft_cap, temp, g_max, min_p, min_p_cutoff, top0_id, b_star, s4);
                const int c5 = tail_delta_classify_elem(
                    f45.y, g0 + 5ll, scale, soft_cap, temp, g_max, min_p, min_p_cutoff, top0_id, b_star, s5);
                const int c6 = tail_delta_classify_elem(
                    f67.x, g0 + 6ll, scale, soft_cap, temp, g_max, min_p, min_p_cutoff, top0_id, b_star, s6);
                const int c7 = tail_delta_classify_elem(
                    f67.y, g0 + 7ll, scale, soft_cap, temp, g_max, min_p, min_p_cutoff, top0_id, b_star, s7);
                if (c4 == 1 || c5 == 1 || c6 == 1 || c7 == 1) {
                  const uint4 r4 =
                      philox4x32_10(seed, vstart_q + static_cast<uint64_t>((q << 1) + 1ll));
                  if (c4 == 1) {
                    tail_final_accum_kept(
                        f45.x, s4, g0 + 4ll, r4.x, g_max, draft_id, t_z_filt, t_gval, t_gid,
                        &s_draft_kept, &s_draft_w);
                  }
                  if (c5 == 1) {
                    tail_final_accum_kept(
                        f45.y, s5, g0 + 5ll, r4.y, g_max, draft_id, t_z_filt, t_gval, t_gid,
                        &s_draft_kept, &s_draft_w);
                  }
                  if (c6 == 1) {
                    tail_final_accum_kept(
                        f67.x, s6, g0 + 6ll, r4.z, g_max, draft_id, t_z_filt, t_gval, t_gid,
                        &s_draft_kept, &s_draft_w);
                  }
                  if (c7 == 1) {
                    tail_final_accum_kept(
                        f67.y, s7, g0 + 7ll, r4.w, g_max, draft_id, t_z_filt, t_gval, t_gid,
                        &s_draft_kept, &s_draft_w);
                  }
                }
                if (c4 == 0) append_cand(f45.x, s4, j0 + 4ll);
                if (c5 == 0) append_cand(f45.y, s5, j0 + 5ll);
                if (c6 == 0) append_cand(f67.x, s6, j0 + 6ll);
                if (c7 == 0) append_cand(f67.y, s7, j0 + 7ll);
              }
            }
          }
        }

        for (int64_t j = j_vec_end + static_cast<int64_t>(tid); j < valid_cols; j += 256ll) {
          const int64_t gid = vocab_start + j;
          const float raw_v = logit_to_float(row_ptr[j]);
          float s = neg_inf_f();
          const int cls = tail_delta_classify_elem(
              raw_v, gid, scale, soft_cap, temp, g_max, min_p, min_p_cutoff, top0_id, b_star, s);
          if (cls == 1) {
            const uint4 r4 = philox4x32_10(seed, static_cast<uint64_t>(gid) >> 2);
            const uint32_t r_u32 = philox_lane_u32(r4, static_cast<uint32_t>(gid & 3ll));
            tail_final_accum_kept(
                raw_v, s, gid, r_u32, g_max, draft_id, t_z_filt, t_gval, t_gid,
                &s_draft_kept, &s_draft_w);
          } else if (cls == 0) {
            append_cand(raw_v, s, j);
          }
        }
        __syncthreads();

        // Exchange <= 256 (key, rel) candidates (<= 128 uint4 packs) in 1 IPC round.
        e_cur += 1ull;
        const size_t slot_off_d2 =
            (e_cur & 1ull) ? static_cast<size_t>(slot_stride_packs) : static_cast<size_t>(0);
        uint4* const p_dst_d2 =
            peer_buf + slot_off_d2 + static_cast<size_t>(bid) * kTailHistPayloadPacks;
        const uint4* const l_src_d2 =
            local_buf + slot_off_d2 + static_cast<size_t>(bid) * kTailHistPayloadPacks;

        const uint32_t send_packs = (c_loc + 1u) >> 1;
        if (tid < send_packs) {
          const uint32_t i0 = tid * 2u;
          const uint32_t i1 = i0 + 1u;
          uint4 pkt;
          pkt.x = s_work.delta.loc_key[i0];
          pkt.y = s_work.delta.loc_rel[i0];
          pkt.z = (i1 < c_loc) ? s_work.delta.loc_key[i1] : 0u;
          pkt.w = (i1 < c_loc) ? s_work.delta.loc_rel[i1] : 0xffffffffu;
          st_wt_u4(p_dst_d2 + tid, pkt);
        }
        __syncthreads();
        if (tid == 0u) {
          st_rel_sys_u64(peer_flag, e_cur);
          while (ld_acq_sys_u64(local_flag) < e_cur) {
            // spin on local coherent flag
          }
        }
        __syncthreads();
        const uint32_t recv_packs = (c_peer + 1u) >> 1;
        if (tid < recv_packs) {
          const uint4 pv = ld_cv_u4(l_src_d2 + tid);
          const uint32_t i0 = tid * 2u;
          const uint32_t i1 = i0 + 1u;
          s_work.delta.peer_key[i0] = pv.x;
          s_work.delta.peer_rel[i0] = pv.y;
          if (i1 < c_peer) {
            s_work.delta.peer_key[i1] = pv.z;
            s_work.delta.peer_rel[i1] = pv.w;
          }
        }
        __syncthreads();

        // Populate combined array [0..c0-1] = rank 0, [c0..c_tot-1] = rank 1, pad to power-of-2.
        uint32_t n_pow2 = 2u;
        while (n_pow2 < c_tot) n_pow2 <<= 1u;
        for (uint32_t i = tid; i < n_pow2; i += 256u) {
          if (i < c_bin_0) {
            s_work.delta.all_key[i] =
                (rank == 0u) ? s_work.delta.loc_key[i] : s_work.delta.peer_key[i];
            s_work.delta.all_tag[i] =
                (rank == 0u) ? s_work.delta.loc_rel[i] : s_work.delta.peer_rel[i];
          } else if (i < c_tot) {
            const uint32_t j = i - c_bin_0;
            s_work.delta.all_key[i] =
                (rank == 1u) ? s_work.delta.loc_key[j] : s_work.delta.peer_key[j];
            const uint32_t rel1 =
                (rank == 1u) ? s_work.delta.loc_rel[j] : s_work.delta.peer_rel[j];
            s_work.delta.all_tag[i] = 0x80000000u | rel1;
          } else {
            s_work.delta.all_key[i] = 0u;
            s_work.delta.all_tag[i] = 0xffffffffu;
          }
        }
        __syncthreads();

        bitonic_sort_pow2_key_tag(s_work.delta.all_key, s_work.delta.all_tag, n_pow2);

        if (tid == 0u) {
          const double z_pre = s_Z_pre;
          const double target_m = s_target_mass;
          double run_m = s_M_gt;
          uint32_t run_c = s_C_gt;

          uint32_t chosen_tau = 0u;
          uint32_t chosen_c_loc = 0u;
          uint32_t chosen_k_tie = 0u;
          uint32_t chosen_has_cut = 0u;
          uint32_t chosen_cut_rel = 0u;

          uint32_t g_start = 0u;
          while (g_start < c_tot) {
            const uint32_t key_g = s_work.delta.all_key[g_start];
            uint32_t g_end = g_start + 1u;
            while (g_end < c_tot && s_work.delta.all_key[g_end] == key_g) {
              ++g_end;
            }
            const uint32_t group_cnt = g_end - g_start;
            const float w_g = expf(__fsub_rn(ordered_u32_to_float(key_g), g_max));
            const double group_m = static_cast<double>(group_cnt) * static_cast<double>(w_g);
            const bool hit =
                (run_m + group_m >= target_m) || (target_m <= 0.0) || (g_end == c_tot);
            if (hit) {
              const uint32_t k_tie = tail_compute_top_p_k_tie(
                  s_top_p, z_pre, run_m, w_g, run_c, group_cnt);
              uint32_t c0_g = 0u;
              for (uint32_t q = g_start; q < g_end; ++q) {
                if ((s_work.delta.all_tag[q] & 0x80000000u) == 0u) ++c0_g;
              }
              const uint32_t c1_g = group_cnt - c0_g;
              const uint32_t loc_c = (rank == 0u) ? c0_g : c1_g;
              const uint32_t loc_k = (rank == 0u)
                  ? ((k_tie < c0_g) ? k_tie : c0_g)
                  : ((k_tie > c0_g) ? (((k_tie - c0_g) < c1_g) ? (k_tie - c0_g) : c1_g) : 0u);
              chosen_tau = key_g;
              chosen_c_loc = loc_c;
              chosen_k_tie = loc_k;
              if (loc_k > 0u && loc_k < loc_c) {
                // Entries in [g_start, g_end) are sorted by (rank0 before rank1, rel asc).
                const uint32_t loc_off = (rank == 0u) ? g_start : (g_start + c0_g);
                chosen_cut_rel = s_work.delta.all_tag[loc_off + loc_k - 1u] & 0x7fffffffu;
                chosen_has_cut = 1u;
              }
              break;
            }
            run_m += group_m;
            run_c += group_cnt;
            g_start = g_end;
          }

          s_tau_key = chosen_tau;
          s_local_c_eq = chosen_c_loc;
          s_local_k_tie = chosen_k_tie;
          s_cutoff_rel = chosen_cut_rel;
          s_has_cutoff_rel = chosen_has_cut;
        }
        __syncthreads();

        // Accumulate kept local candidates in b* (at most 256 elements total -> 1 elem/thread).
        if (tid < c_loc) {
          const uint32_t ck = s_work.delta.loc_key[tid];
          const uint32_t cr = s_work.delta.loc_rel[tid];
          const uint32_t tau_key = s_tau_key;
          bool kept = (ck > tau_key);
          if (!kept && ck == tau_key) {
            if (s_has_cutoff_rel != 0u) {
              kept = (cr <= s_cutoff_rel);
            } else {
              kept = (s_local_k_tie >= s_local_c_eq && s_local_c_eq > 0u);
            }
          }
          if (kept) {
            const float raw_v = s_work.delta.loc_raw[tid];
            const float sv = ordered_u32_to_float(ck);
            const int64_t gid = vocab_start + static_cast<int64_t>(cr);
            const uint4 r4 = philox4x32_10(seed, static_cast<uint64_t>(gid) >> 2);
            const uint32_t r_u32 = philox_lane_u32(r4, static_cast<uint32_t>(gid & 3ll));
            tail_final_accum_kept(
                raw_v, sv, gid, r_u32, g_max, draft_id, t_z_filt, t_gval, t_gid,
                &s_draft_kept, &s_draft_w);
          }
        }
        __syncthreads();
      }
    }

    // Phase A: Exact 4-round (or 8-round for top_k>64 + top_p<1) 0-atomic 256-bin radix search.
    if (!did_fast_delta && s_mode >= 2u) {
      const int max_phases = (s_mode == 4u) ? 2 : 1;
      for (int phase = 0; phase < max_phases; ++phase) {
        if (phase == 1 && s_continue_phase1 == 0u) {
          break;
        }
        for (int r = 0; r < 4; ++r) {
          const uint32_t shift = static_cast<uint32_t>(24 - r * 8);
          e_cur += 1ull;
          const uint64_t round_epoch = e_cur;
          tail_hist_scan_row<LogitT, false>(
              row_ptr,
              valid_cols,
              vocab_start,
              scale,
              soft_cap,
              s_temp,
              s_g_max,
              s_min_p,
              s_min_p_cutoff,
              s_top0_id,
              shift,
              s_prefix,
              s_has_lower != 0u,
              s_lower_key,
              s_work.radix.warp_mass,
              s_work.radix.warp_cnt,
              s_hist_mass,
              s_hist_cnt,
              s_warp_f,
              s_warp_u);

          const size_t slot_off =
              (round_epoch & 1ull) ? static_cast<size_t>(slot_stride_packs) : static_cast<size_t>(0);
          uint4* const p_dst =
              peer_buf + slot_off + static_cast<size_t>(bid) * kTailHistPayloadPacks;
          const uint4* const l_src =
              local_buf + slot_off + static_cast<size_t>(bid) * kTailHistPayloadPacks;

          if (tid < 128u) {
            uint4 pkt;
            pkt.x = __float_as_uint(s_hist_mass[tid * 2u]);
            pkt.y = s_hist_cnt[tid * 2u];
            pkt.z = __float_as_uint(s_hist_mass[tid * 2u + 1u]);
            pkt.w = s_hist_cnt[tid * 2u + 1u];
            st_wt_u4(p_dst + tid, pkt);
          }
          __syncthreads();
          if (tid == 0u) {
            st_rel_sys_u64(peer_flag, round_epoch);
            while (ld_acq_sys_u64(local_flag) < round_epoch) {
              // spin on local coherent flag
            }
          }
          __syncthreads();
          if (tid < 128u) {
            const uint4 pv = ld_cv_u4(l_src + tid);
            s_peer_mass[tid * 2u] = __uint_as_float(pv.x);
            s_peer_cnt[tid * 2u] = pv.y;
            s_peer_mass[tid * 2u + 1u] = __uint_as_float(pv.z);
            s_peer_cnt[tid * 2u + 1u] = pv.w;
          }
          __syncthreads();

          if (tid == 0u) {
            if (r == 0 && s_init_z_from_r0 != 0u) {
              double z_tot = 0.0;
              for (int bi = 255; bi >= 0; --bi) {
                const float m0 = (rank == 0u) ? s_hist_mass[bi] : s_peer_mass[bi];
                const float m1 = (rank == 0u) ? s_peer_mass[bi] : s_hist_mass[bi];
                z_tot += static_cast<double>(__fadd_rn(m0, m1));
              }
              s_Z_pre = z_tot;
              s_target_mass = static_cast<double>(s_top_p) * z_tot;
            }

            double run_m = s_M_gt;
            uint32_t run_c = s_C_gt;
            uint32_t chosen_b = 0u;
            bool found = false;
            uint32_t last_b = 0u;
            double last_m = s_M_gt;
            uint32_t last_c = s_C_gt;
            uint32_t last_c0 = 0u;
            uint32_t last_c1 = 0u;
            bool has_any = false;
            const bool is_count = (s_is_count != 0u);
            const uint32_t target_c = s_top_k;
            const double target_m = s_target_mass;

            for (int bi = 255; bi >= 0; --bi) {
              const uint32_t c0 = (rank == 0u) ? s_hist_cnt[bi] : s_peer_cnt[bi];
              const uint32_t c1 = (rank == 0u) ? s_peer_cnt[bi] : s_hist_cnt[bi];
              const uint32_t bc = c0 + c1;
              if (bc == 0u) continue;
              const float m0 = (rank == 0u) ? s_hist_mass[bi] : s_peer_mass[bi];
              const float m1 = (rank == 0u) ? s_peer_mass[bi] : s_hist_mass[bi];
              const double bm = static_cast<double>(__fadd_rn(m0, m1));
              last_b = static_cast<uint32_t>(bi);
              last_m = run_m;
              last_c = run_c;
              last_c0 = c0;
              last_c1 = c1;
              has_any = true;

              const bool hit = is_count
                  ? ((run_c + bc) >= target_c)
                  : ((run_m + bm) >= target_m || target_m <= 0.0);
              if (hit) {
                chosen_b = static_cast<uint32_t>(bi);
                s_M_gt = run_m;
                s_C_gt = run_c;
                s_c_eq_0 = c0;
                s_c_eq_1 = c1;
                found = true;
                break;
              }
              run_m += bm;
              run_c += bc;
            }
            if (!found && has_any) {
              chosen_b = last_b;
              s_M_gt = last_m;
              s_C_gt = last_c;
              s_c_eq_0 = last_c0;
              s_c_eq_1 = last_c1;
            }
            s_prefix = (s_prefix << 8) | chosen_b;
          }
          __syncthreads();
        }

        if (tid == 0u) {
          const uint32_t c0 = s_c_eq_0;
          const uint32_t c1 = s_c_eq_1;
          const uint32_t c_eq_tot = c0 + c1;
          const uint32_t key_found = s_prefix;
          const float w_eq = expf(__fsub_rn(ordered_u32_to_float(key_found), s_g_max));

          if (phase == 0 && s_mode == 4u) {
            const uint32_t need_tk = (s_top_k > s_C_gt) ? (s_top_k - s_C_gt) : 0u;
            const uint32_t k_tie_tk = (need_tk < c_eq_tot) ? need_tk : c_eq_tot;
            const double z_post_tk =
                s_M_gt + static_cast<double>(k_tie_tk) * static_cast<double>(w_eq);
            const double target_m = static_cast<double>(s_top_p) * z_post_tk;
            if (target_m > s_M_gt || s_C_gt == 0u) {
              const uint32_t k_tie = tail_compute_top_p_k_tie(
                  s_top_p, z_post_tk, s_M_gt, w_eq, s_C_gt, k_tie_tk);
              s_tau_key = key_found;
              s_local_c_eq = (rank == 0u) ? c0 : c1;
              s_local_k_tie = (rank == 0u)
                                  ? ((k_tie < c0) ? k_tie : c0)
                                  : ((k_tie > c0)
                                         ? (((k_tie - c0) < c1) ? (k_tie - c0) : c1)
                                         : 0u);
              s_keep_all_eq = 0u;
              s_continue_phase1 = 0u;
            } else {
              s_is_count = 0u;
              s_init_z_from_r0 = 0u;
              s_has_lower = 1u;
              s_lower_key = key_found;
              s_Z_pre = z_post_tk;
              s_target_mass = target_m;
              s_prefix = 0u;
              s_M_gt = 0.0;
              s_C_gt = 0u;
              s_c_eq_0 = 0u;
              s_c_eq_1 = 0u;
              s_continue_phase1 = 1u;
            }
          } else {
            uint32_t k_tie = 0u;
            if (s_is_count != 0u) {
              const uint32_t need_tk = (s_top_k > s_C_gt) ? (s_top_k - s_C_gt) : 0u;
              k_tie = (need_tk < c_eq_tot) ? need_tk : c_eq_tot;
            } else {
              k_tie = tail_compute_top_p_k_tie(
                  s_top_p, s_Z_pre, s_M_gt, w_eq, s_C_gt, c_eq_tot);
            }
            s_tau_key = key_found;
            s_local_c_eq = (rank == 0u) ? c0 : c1;
            s_local_k_tie = (rank == 0u)
                                ? ((k_tie < c0) ? k_tie : c0)
                                : ((k_tie > c0)
                                       ? (((k_tie - c0) < c1) ? (k_tie - c0) : c1)
                                       : 0u);
            s_keep_all_eq = 0u;
          }
        }
        __syncthreads();
      }
    }

    // Phase B: Final pass computing exact Z_filt, draft_w/draft_kept, and filtered
    // Philox-4x32-10 Gumbel-Max excluding verify_draft_ids[m] (skipped on fast delta path).
    if (!did_fast_delta) {
      const float temp = s_temp;
      const float g_max = s_g_max;
      const float min_p = s_min_p;
      const float min_p_cutoff = s_min_p_cutoff;
      const int64_t draft_id = s_draft_id;
      const uint64_t seed = s_seed;
      const int64_t top0_id = s_top0_id;
      const uint32_t tau_key = s_tau_key;
      const bool keep_all_eq = (s_keep_all_eq != 0u);
      const uint32_t local_c_eq = s_local_c_eq;
      const uint32_t local_k_tie = s_local_k_tie;
      const bool use_tie_scan =
          (!keep_all_eq) && (local_k_tie > 0u) && (local_k_tie < local_c_eq);

      if (!use_tie_scan) {
        const bool keep_eq = keep_all_eq || (local_k_tie >= local_c_eq && local_c_eq > 0u);
        constexpr int64_t kVecMask = std::is_same_v<LogitT, float> ? 3ll : 7ll;
        const bool can_vec =
            ((reinterpret_cast<uintptr_t>(row_ptr) & 15u) == 0u) &&
            ((vocab_start & kVecMask) == 0ll);
        const int64_t j_vec_end = can_vec ? (valid_cols & ~kVecMask) : 0ll;

        if (can_vec && j_vec_end > 0ll) {
          const uint64_t vstart_q = static_cast<uint64_t>(vocab_start) >> 2;
          if constexpr (std::is_same_v<LogitT, float>) {
            const float4* const row_f4 = reinterpret_cast<const float4*>(row_ptr);
            const int64_t q_end = j_vec_end >> 2;
            for (int64_t q = static_cast<int64_t>(tid); q < q_end; q += 256ll) {
              const float4 v4 = row_f4[q];
              const int64_t g0 = vocab_start + (q << 2);
              float s0, s1, s2, s3;
              const bool k0 = tail_final_eval_elem(
                  v4.x, g0 + 0ll, scale, soft_cap, temp, min_p, min_p_cutoff, top0_id, tau_key,
                  keep_eq, s0);
              const bool k1 = tail_final_eval_elem(
                  v4.y, g0 + 1ll, scale, soft_cap, temp, min_p, min_p_cutoff, top0_id, tau_key,
                  keep_eq, s1);
              const bool k2 = tail_final_eval_elem(
                  v4.z, g0 + 2ll, scale, soft_cap, temp, min_p, min_p_cutoff, top0_id, tau_key,
                  keep_eq, s2);
              const bool k3 = tail_final_eval_elem(
                  v4.w, g0 + 3ll, scale, soft_cap, temp, min_p, min_p_cutoff, top0_id, tau_key,
                  keep_eq, s3);
              if (k0 || k1 || k2 || k3) {
                const uint4 r4 = philox4x32_10(seed, vstart_q + static_cast<uint64_t>(q));
                if (k0) {
                  tail_final_accum_kept(
                      v4.x, s0, g0 + 0ll, r4.x, g_max, draft_id, t_z_filt, t_gval, t_gid,
                      &s_draft_kept, &s_draft_w);
                }
                if (k1) {
                  tail_final_accum_kept(
                      v4.y, s1, g0 + 1ll, r4.y, g_max, draft_id, t_z_filt, t_gval, t_gid,
                      &s_draft_kept, &s_draft_w);
                }
                if (k2) {
                  tail_final_accum_kept(
                      v4.z, s2, g0 + 2ll, r4.z, g_max, draft_id, t_z_filt, t_gval, t_gid,
                      &s_draft_kept, &s_draft_w);
                }
                if (k3) {
                  tail_final_accum_kept(
                      v4.w, s3, g0 + 3ll, r4.w, g_max, draft_id, t_z_filt, t_gval, t_gid,
                      &s_draft_kept, &s_draft_w);
                }
              }
            }
          } else {
            const uint4* const row_u4 = reinterpret_cast<const uint4*>(row_ptr);
            const int64_t q_end = j_vec_end >> 3;
            for (int64_t q = static_cast<int64_t>(tid); q < q_end; q += 256ll) {
              const uint4 v8 = row_u4[q];
              const int64_t g0 = vocab_start + (q << 3);
              {
                const float2 f01 = bf16x2_u32_to_float2(v8.x);
                const float2 f23 = bf16x2_u32_to_float2(v8.y);
                float s0, s1, s2, s3;
                const bool k0 = tail_final_eval_elem(
                    f01.x, g0 + 0ll, scale, soft_cap, temp, min_p, min_p_cutoff, top0_id, tau_key,
                    keep_eq, s0);
                const bool k1 = tail_final_eval_elem(
                    f01.y, g0 + 1ll, scale, soft_cap, temp, min_p, min_p_cutoff, top0_id, tau_key,
                    keep_eq, s1);
                const bool k2 = tail_final_eval_elem(
                    f23.x, g0 + 2ll, scale, soft_cap, temp, min_p, min_p_cutoff, top0_id, tau_key,
                    keep_eq, s2);
                const bool k3 = tail_final_eval_elem(
                    f23.y, g0 + 3ll, scale, soft_cap, temp, min_p, min_p_cutoff, top0_id, tau_key,
                    keep_eq, s3);
                if (k0 || k1 || k2 || k3) {
                  const uint4 r4 = philox4x32_10(seed, vstart_q + static_cast<uint64_t>(q << 1));
                  if (k0) {
                    tail_final_accum_kept(
                        f01.x, s0, g0 + 0ll, r4.x, g_max, draft_id, t_z_filt, t_gval, t_gid,
                        &s_draft_kept, &s_draft_w);
                  }
                  if (k1) {
                    tail_final_accum_kept(
                        f01.y, s1, g0 + 1ll, r4.y, g_max, draft_id, t_z_filt, t_gval, t_gid,
                        &s_draft_kept, &s_draft_w);
                  }
                  if (k2) {
                    tail_final_accum_kept(
                        f23.x, s2, g0 + 2ll, r4.z, g_max, draft_id, t_z_filt, t_gval, t_gid,
                        &s_draft_kept, &s_draft_w);
                  }
                  if (k3) {
                    tail_final_accum_kept(
                        f23.y, s3, g0 + 3ll, r4.w, g_max, draft_id, t_z_filt, t_gval, t_gid,
                        &s_draft_kept, &s_draft_w);
                  }
                }
              }
              {
                const float2 f45 = bf16x2_u32_to_float2(v8.z);
                const float2 f67 = bf16x2_u32_to_float2(v8.w);
                float s4, s5, s6, s7;
                const bool k4 = tail_final_eval_elem(
                    f45.x, g0 + 4ll, scale, soft_cap, temp, min_p, min_p_cutoff, top0_id, tau_key,
                    keep_eq, s4);
                const bool k5 = tail_final_eval_elem(
                    f45.y, g0 + 5ll, scale, soft_cap, temp, min_p, min_p_cutoff, top0_id, tau_key,
                    keep_eq, s5);
                const bool k6 = tail_final_eval_elem(
                    f67.x, g0 + 6ll, scale, soft_cap, temp, min_p, min_p_cutoff, top0_id, tau_key,
                    keep_eq, s6);
                const bool k7 = tail_final_eval_elem(
                    f67.y, g0 + 7ll, scale, soft_cap, temp, min_p, min_p_cutoff, top0_id, tau_key,
                    keep_eq, s7);
                if (k4 || k5 || k6 || k7) {
                  const uint4 r4 =
                      philox4x32_10(seed, vstart_q + static_cast<uint64_t>((q << 1) + 1ll));
                  if (k4) {
                    tail_final_accum_kept(
                        f45.x, s4, g0 + 4ll, r4.x, g_max, draft_id, t_z_filt, t_gval, t_gid,
                        &s_draft_kept, &s_draft_w);
                  }
                  if (k5) {
                    tail_final_accum_kept(
                        f45.y, s5, g0 + 5ll, r4.y, g_max, draft_id, t_z_filt, t_gval, t_gid,
                        &s_draft_kept, &s_draft_w);
                  }
                  if (k6) {
                    tail_final_accum_kept(
                        f67.x, s6, g0 + 6ll, r4.z, g_max, draft_id, t_z_filt, t_gval, t_gid,
                        &s_draft_kept, &s_draft_w);
                  }
                  if (k7) {
                    tail_final_accum_kept(
                        f67.y, s7, g0 + 7ll, r4.w, g_max, draft_id, t_z_filt, t_gval, t_gid,
                        &s_draft_kept, &s_draft_w);
                  }
                }
              }
            }
          }
        }

        for (int64_t j = j_vec_end + static_cast<int64_t>(tid); j < valid_cols; j += 256ll) {
          const int64_t gid = vocab_start + j;
          const float raw_v = logit_to_float(row_ptr[j]);
          float s = neg_inf_f();
          if (tail_final_eval_elem(
                  raw_v, gid, scale, soft_cap, temp, min_p, min_p_cutoff, top0_id, tau_key,
                  keep_eq, s)) {
            const uint4 r4 = philox4x32_10(seed, static_cast<uint64_t>(gid) >> 2);
            const uint32_t r_u32 = philox_lane_u32(r4, static_cast<uint32_t>(gid & 3ll));
            tail_final_accum_kept(
                raw_v, s, gid, r_u32, g_max, draft_id, t_z_filt, t_gval, t_gid,
                &s_draft_kept, &s_draft_w);
          }
        }
      } else {
        // Exact ascending-gid partial tie inclusion at tau_key (0 < local_k_tie < local_c_eq).
        uint32_t seen_eq = 0u;
        for (int64_t base = 0ll; base < valid_cols; base += 256ll) {
          const int64_t j = base + static_cast<int64_t>(tid);
          const bool in_r = (j < valid_cols);
          const int64_t gid = vocab_start + j;
          float raw_v = neg_inf_f();
          float s = neg_inf_f();
          bool is_gt = false;
          bool is_eq = false;
          if (in_r) {
            raw_v = logit_to_float(row_ptr[j]);
            if (isfinite(raw_v) && raw_v > -1e30f) {
              s = transform_logit(raw_v, scale, soft_cap, temp);
              if (isfinite(s) && s > -1e30f &&
                  (min_p <= 0.0f || s >= min_p_cutoff || gid == top0_id)) {
                const uint32_t key = float_to_ordered_u32(s);
                is_gt = (key > tau_key);
                is_eq = (key == tau_key);
              }
            }
          }
          uint32_t step_eq = 0u;
          const uint32_t eq_excl =
              block_scan_excl_256(is_eq ? 1u : 0u, s_warp_u, &step_eq);
          const bool kept = is_gt || (is_eq && (seen_eq + eq_excl < local_k_tie));
          seen_eq += step_eq;
          if (kept) {
            const uint4 r4 = philox4x32_10(seed, static_cast<uint64_t>(gid) >> 2);
            const uint32_t r_u32 = philox_lane_u32(r4, static_cast<uint32_t>(gid & 3ll));
            tail_final_accum_kept(
                raw_v, s, gid, r_u32, g_max, draft_id, t_z_filt, t_gval, t_gid,
                &s_draft_kept, &s_draft_w);
          }
          __syncthreads();
        }
      }
    }

    // Block-reduce t_z_filt
    float bz = t_z_filt;
#pragma unroll
    for (int d = 16; d > 0; d >>= 1) {
      bz = __fadd_rn(bz, __shfl_down_sync(0xffffffffu, bz, d));
    }
    if (lane == 0u) s_warp_f[warp] = bz;
    __syncthreads();
    if (warp == 0u) {
      float wz = (lane < 8u) ? s_warp_f[lane] : 0.0f;
#pragma unroll
      for (int d = 4; d > 0; d >>= 1) {
        wz = __fadd_rn(wz, __shfl_down_sync(0xffffffffu, wz, d));
      }
      if (lane == 0u) s_loc_fin.z_filt = wz;
    }
    __syncthreads();

    // Block-reduce filtered Gumbel-max (t_gval, t_gid) with smaller-gid tie-break
    float bg_v = t_gval;
    int64_t bg_i = t_gid;
#pragma unroll
    for (int d = 16; d > 0; d >>= 1) {
      const float ov = __shfl_down_sync(0xffffffffu, bg_v, d);
      const uint32_t olo =
          __shfl_down_sync(0xffffffffu, static_cast<uint32_t>(bg_i & 0xffffffffll), d);
      const uint32_t ohi =
          __shfl_down_sync(0xffffffffu, static_cast<uint32_t>(static_cast<uint64_t>(bg_i) >> 32), d);
      const int64_t oi =
          static_cast<int64_t>(static_cast<uint64_t>(olo) | (static_cast<uint64_t>(ohi) << 32));
      if ((oi != kInvalidTokenId) &&
          ((bg_i == kInvalidTokenId) || ov > bg_v || (ov == bg_v && oi < bg_i))) {
        bg_v = ov;
        bg_i = oi;
      }
    }
    if (lane == 0u) {
      s_warp_f[warp] = bg_v;
      s_warp_i[warp] = bg_i;
    }
    __syncthreads();
    if (warp == 0u) {
      float wv = (lane < 8u) ? s_warp_f[lane] : neg_inf_f();
      int64_t wi = (lane < 8u) ? s_warp_i[lane] : kInvalidTokenId;
#pragma unroll
      for (int d = 4; d > 0; d >>= 1) {
        const float ov = __shfl_down_sync(0xffffffffu, wv, d);
        const uint32_t olo =
            __shfl_down_sync(0xffffffffu, static_cast<uint32_t>(wi & 0xffffffffll), d);
        const uint32_t ohi =
            __shfl_down_sync(0xffffffffu, static_cast<uint32_t>(static_cast<uint64_t>(wi) >> 32), d);
        const int64_t oi =
            static_cast<int64_t>(static_cast<uint64_t>(olo) | (static_cast<uint64_t>(ohi) << 32));
        if ((oi != kInvalidTokenId) &&
            ((wi == kInvalidTokenId) || ov > wv || (ov == wv && oi < wi))) {
          wv = ov;
          wi = oi;
        }
      }
      if (lane == 0u) {
        s_loc_fin.gumbel_val = wv;
        s_loc_fin.gumbel_id = wi;
        s_loc_fin.draft_kept = s_draft_kept;
        s_loc_fin.draft_w = s_draft_w;
        s_loc_fin.pad0 = 0ull;
      }
    }
    __syncthreads();

    // Exchange 32-byte TailFinalPayload over PCIe IPC on the next alternating epoch e_cur.
    e_cur += 1ull;
    const size_t slot_off_fin =
        (e_cur & 1ull) ? static_cast<size_t>(slot_stride_packs) : static_cast<size_t>(0);
    uint4* const p_dst_fin =
        peer_buf + slot_off_fin + static_cast<size_t>(bid) * kTailHistPayloadPacks;
    const uint4* const l_src_fin =
        local_buf + slot_off_fin + static_cast<size_t>(bid) * kTailHistPayloadPacks;

    if (tid < 2u) {
      const uint4* const src_u4 = reinterpret_cast<const uint4*>(&s_loc_fin);
      st_wt_u4(p_dst_fin + tid, src_u4[tid]);
    }
    __syncthreads();
    if (tid == 0u) {
      st_rel_sys_u64(peer_flag, e_cur);
      while (ld_acq_sys_u64(local_flag) < e_cur) {
        // spin
      }
    }
    __syncthreads();
    if (tid < 2u) {
      uint4* const dst_u4 = reinterpret_cast<uint4*>(&s_peer_fin);
      dst_u4[tid] = ld_cv_u4(l_src_fin + tid);
    }
    __syncthreads();

    // Canonical Rank-0 + Rank-1 merge on thread 0 (100% bit-identical across TP=2 ranks!).
    if (tid == 0u) {
      const TailFinalPayload& p0 = (rank == 0u) ? s_loc_fin : s_peer_fin;
      const TailFinalPayload& p1 = (rank == 0u) ? s_peer_fin : s_loc_fin;
      const float z_total = __fadd_rn(p0.z_filt, p1.z_filt);
      const bool d_kept = (p0.draft_kept != 0u) || (p1.draft_kept != 0u);
      const float d_w = (p0.draft_kept != 0u)
                            ? p0.draft_w
                            : ((p1.draft_kept != 0u) ? p1.draft_w : 0.0f);
      float p_draft = 0.0f;
      if (d_kept && isfinite(z_total) && z_total > 0.0f) {
        p_draft = fminf(1.0f, d_w / z_total);
      }

      const int64_t gi0 =
          (p0.gumbel_id == kInvalidTokenId || !isfinite(p0.gumbel_val))
              ? kInvalidTokenId
              : p0.gumbel_id;
      const int64_t gi1 =
          (p1.gumbel_id == kInvalidTokenId || !isfinite(p1.gumbel_val))
              ? kInvalidTokenId
              : p1.gumbel_id;
      const float gv0 = (gi0 == kInvalidTokenId) ? neg_inf_f() : p0.gumbel_val;
      const float gv1 = (gi1 == kInvalidTokenId) ? neg_inf_f() : p1.gumbel_val;
      const bool r1_wins =
          (gi1 != kInvalidTokenId) &&
          ((gi0 == kInvalidTokenId) || (gv1 > gv0) || (gv1 == gv0 && gi1 < gi0));
      int64_t sampled = r1_wins ? gi1 : gi0;

      if (s_draft_id >= 0ll && d_kept && (p_draft >= 1.0f || sampled == kInvalidTokenId)) {
        p_draft = 1.0f;
        sampled = s_draft_id;
      } else if (sampled == kInvalidTokenId) {
        sampled = (s_top0_id != kInvalidTokenId && s_top0_id >= 0ll) ? s_top0_id : 0ll;
      }

      out_tail_p_draft[s_m] = p_draft;
      out_tail_sampled[s_m] = sampled;
    }
    // 0-payload drain sync at e_final guarantees both slots 0 and 1 are drained
    // on both GPUs before batch b + 1 or the next collective starts.
    if (e_cur < e_final) {
      if (tid == 0u) {
        st_rel_sys_u64(peer_flag, e_final);
        while (ld_acq_sys_u64(local_flag) < e_final) {
          // drain lockstep sync
        }
      }
    }
    __syncthreads();
  }

  // Advance device-side monotonic epoch once all CTAs have finished.
  const uint64_t total_epochs =
      static_cast<uint64_t>(num_batches) * static_cast<uint64_t>(batch_rounds);
  if (tid == 0u) {
    const unsigned int prev = atomicAdd(cta_done_ptr, 1u);
    if (prev == gdim - 1u) {
      st_cg_u32(cta_done_ptr, 0u);
      st_cg_u64(call_epoch_ptr, base_epoch + total_epochs);
      __threadfence();
    }
  }

#if __CUDA_ARCH__ >= 900
  if constexpr (kUsePdl) {
    __syncthreads();
    asm volatile("griddepcontrol.launch_dependents;");
  }
#endif
}

// ============================================================================
// Kernel 8: Fused Top-64 + Zero-Fallback Tail + Sequential MTP Rejection
//   grid = (num_reqs,), block = 64 (2 warps = 1 lane per top-64 element).
//   536 B SMEM, 0 local arrays, 0 spills, ~2-3 us total.
// ============================================================================

__global__ __launch_bounds__(64, 8) void tp2_dist_stoch_finalize_mtp_kernel(
    const void* __restrict__ cu_num_logits_ptr,
    bool cu_is_i64,
    const float* __restrict__ row_top_p,
    const int32_t* __restrict__ row_top_k,
    const float* __restrict__ row_min_p,
    const uint8_t* __restrict__ row_meta_invalid,
    const uint8_t* __restrict__ row_uncert,
    const float* __restrict__ tail_p_draft,
    const int64_t* __restrict__ tail_sampled,
    const int64_t* __restrict__ verify_draft_ids,
    const float* __restrict__ u_accept,
    const float* __restrict__ u_sample,
    const float* __restrict__ global_lse,
    const float* __restrict__ global_max,
    const float* __restrict__ draft_logit,
    const int64_t* __restrict__ gumbel_id,
    const float* __restrict__ top64_vals,
    const int64_t* __restrict__ top64_ids,
    const float* __restrict__ top64_mass,
    int64_t num_reqs,
    int64_t M,
    int64_t state_len,
    int64_t decode_width,
    bool has_drafts,
    bool all_pure_temp,
    bool all_cpu_certified,
    void* __restrict__ out_sampled_token_ids,
    bool out_tok_is_i64,
    void* __restrict__ out_num_sampled_raw,
    bool out_ns_is_i64,
    int32_t* __restrict__ out_certified_flag) {
  (void)state_len;
  (void)top64_mass;
  const int64_t req = static_cast<int64_t>(blockIdx.x);
  const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
  const uint32_t lane = tid & 31u;
  const uint32_t warp = tid >> 5u;

  __shared__ int64_t s_ids[64];
  __shared__ float s_warp_f[2];
  __shared__ uint32_t s_warp_u[2];
  __shared__ uint32_t s_warp_pos[2];
  __shared__ int s_req_num_accepted;
  __shared__ int s_req_rejected_flag;

  if (tid == 0u) {
    s_req_num_accepted = 0;
    s_req_rejected_flag = 0;
  }
  __syncthreads();

  const bool cu_ok = check_cu_valid_64(cu_num_logits_ptr, cu_is_i64, num_reqs, M, s_warp_u);
  if (!cu_ok) {
    if (tid == 0u) {
      atomicExch(out_certified_flag, 0);
      store_index_i32_or_i64(out_num_sampled_raw, req, 0ll, out_ns_is_i64);
    }
    for (int64_t col = static_cast<int64_t>(tid); col < decode_width; col += 64ll) {
      store_index_i32_or_i64(
          out_sampled_token_ids, req * decode_width + col, -1ll, out_tok_is_i64);
    }
    return;
  }

  const int64_t r0 = load_index_i32_or_i64(cu_num_logits_ptr, req, cu_is_i64);
  const int64_t r1 = load_index_i32_or_i64(cu_num_logits_ptr, req + 1ll, cu_is_i64);
  const int64_t count = r1 - r0;
  if (count <= 0ll || (has_drafts && count > decode_width)) {
    if (tid == 0u) {
      atomicExch(out_certified_flag, 0);
      store_index_i32_or_i64(out_num_sampled_raw, req, 0ll, out_ns_is_i64);
    }
    for (int64_t col = static_cast<int64_t>(tid); col < decode_width; col += 64ll) {
      store_index_i32_or_i64(
          out_sampled_token_ids, req * decode_width + col, -1ll, out_tok_is_i64);
    }
    return;
  }
  const int64_t num_drafts = has_drafts ? (count - 1ll) : 0ll;

  for (int64_t k = 0ll; k < count; ++k) {
    const int64_t m = r0 + k;
    const float top_p = row_top_p[m];
    const int32_t top_k = row_top_k[m];
    const float min_p = row_min_p[m];
    const float g_max = global_max[m];
    const float g_lse = global_lse[m];
    const int64_t draft_id = verify_draft_ids[m];
    const bool is_pure_temp =
        all_pure_temp || ((top_p >= 1.0f) && (top_k <= 0) && (min_p <= 0.0f));
    bool row_invalid =
        (row_meta_invalid[m] != 0u) || !isfinite(g_max) || (g_max <= -1e30f) || !isfinite(g_lse);
    const bool use_tail = (!all_pure_temp) && (!row_invalid) && (row_uncert[m] != 0u);
    const float min_p_cutoff =
        (min_p > 0.0f && isfinite(g_max))
            ? __fadd_rn(g_max, logf(fmaxf(min_p, 1e-38f)))
            : neg_inf_f();

    if (s_req_rejected_flag != 0) {
      if (tid == 0u && row_invalid) {
        atomicExch(out_certified_flag, 0);
      }
      continue;
    }

    float p_draft_m = 0.0f;
    int64_t row_sampled_m = 0ll;

    if (row_invalid) {
      // Degenerate row (all -inf / NaN / +inf / invalid metadata): deterministic
      // rank-identical fallback to token 0 (p_draft = 0.0 -> never falsely accepts).
      if (tid == 0u) {
        p_draft_m = 0.0f;
        row_sampled_m = 0ll;
      }
    } else if (use_tail) {
      // Exact distributed tail result computed by tp2_dist_stoch_tail_ipc_kernel.
      if (tid == 0u) {
        p_draft_m = tail_p_draft[m];
        row_sampled_m = tail_sampled[m];
      }
    } else if (is_pure_temp) {
      if (tid == 0u) {
        const int64_t gid = gumbel_id[m];
        if (has_drafts && k < num_drafts && draft_id >= 0ll) {
          const float d_log = draft_logit[m];
          const bool draft_finite = isfinite(d_log) && (d_log > -1e30f);
          if (draft_finite) {
            p_draft_m = expf(fminf(__fsub_rn(d_log, g_lse), 0.0f));
          }
          // P1-11: Accept a valid probability-one draft token directly even when
          // excluding it from the residual leaves zero positive residual mass.
          const bool draft_prob1 =
              draft_finite &&
              ((isfinite(p_draft_m) && p_draft_m >= 1.0f) || (gid == kInvalidTokenId));
          if (draft_prob1) {
            p_draft_m = 1.0f;
            row_sampled_m = draft_id;
          } else {
            row_sampled_m = gid;
            if (row_sampled_m == kInvalidTokenId) {
              row_invalid = true;
              row_sampled_m = 0ll;
            }
          }
        } else {
          row_sampled_m = gid;
          if (row_sampled_m == kInvalidTokenId) {
            row_invalid = true;
            row_sampled_m = 0ll;
          }
        }
      }
    } else {
      // Exact 64-lane filter matching _flan_dist_stochastic_sample_from_top64:
      // 1. min_p (keeping rank 0), 2. top_k, 3. top_p (exact full-vocab Z when
      // top_k <= 0 && min_p <= 0, else renormed softmax), 4. post-filter p_draft
      // and exact one-hot residual p \ {draft_id} inverse CDF with u_sample[m].
      float v = top64_vals[static_cast<size_t>(m) * 64u + tid];
      const int64_t id = top64_ids[static_cast<size_t>(m) * 64u + tid];
      s_ids[tid] = id;
      if (!isfinite(v) || v <= -1e30f || id == kInvalidTokenId) {
        v = neg_inf_f();
      }

      if (min_p > 0.0f && tid > 0u && v < min_p_cutoff) {
        v = neg_inf_f();
      }
      if (top_k > 0 && static_cast<int32_t>(tid) >= top_k) {
        v = neg_inf_f();
      }
      if (top_p < 1.0f) {
        const bool use_full_lse = (top_k <= 0) && (min_p <= 0.0f);
        float p_pre = 0.0f;
        if (use_full_lse) {
          if (isfinite(v) && isfinite(g_lse)) {
            p_pre = expf(fminf(__fsub_rn(v, g_lse), 0.0f));
          }
        } else {
          const float mx = block64_max(v, s_warp_f);
          const float ex = (isfinite(v) && isfinite(mx)) ? expf(__fsub_rn(v, mx)) : 0.0f;
          const float z = block64_sum(ex, s_warp_f);
          p_pre = (isfinite(z) && z > 0.0f) ? (ex / z) : 0.0f;
        }
        const float incl_cum = block64_scan_incl(p_pre, s_warp_f);
        const float excl_cum = incl_cum - p_pre;
        if (tid > 0u && excl_cum >= top_p) {
          v = neg_inf_f();
        }
      }

      const float mx_f = block64_max(v, s_warp_f);
      const float ex_f = (isfinite(v) && isfinite(mx_f)) ? expf(__fsub_rn(v, mx_f)) : 0.0f;
      const float z_f = block64_sum(ex_f, s_warp_f);
      const bool empty_filtered = (!isfinite(z_f) || z_f <= 0.0f);
      if (empty_filtered) {
        row_invalid = true;
      }
      const float prob_f = empty_filtered ? 0.0f : (ex_f / z_f);

      const bool is_draft_lane =
          (draft_id >= 0ll) && (id == draft_id) && isfinite(v) && (v > -1e30f);
      p_draft_m = block64_sum(is_draft_lane ? prob_f : 0.0f, s_warp_f);

      const float res_prob = is_draft_lane ? 0.0f : prob_f;
      const float res_sum = block64_sum(res_prob, s_warp_f);
      // P1-11: Accept a valid probability-one draft token directly even when the
      // residual distribution has zero positive mass.
      const bool draft_prob1 =
          !row_invalid && has_drafts && (k < num_drafts) && (draft_id >= 0ll) &&
          isfinite(p_draft_m) &&
          ((p_draft_m >= 1.0f) || ((p_draft_m > 0.0f) && (!isfinite(res_sum) || res_sum <= 0.0f)));
      if (draft_prob1) {
        p_draft_m = 1.0f;
      } else if (has_drafts && (k < num_drafts) && (draft_id >= 0ll) &&
                 (!isfinite(res_sum) || res_sum <= 0.0f)) {
        row_invalid = true;
      }
      const float safe_prob =
          (isfinite(res_sum) && res_sum > 0.0f) ? (res_prob / fmaxf(res_sum, 1e-38f)) : prob_f;

      float cdf = block64_scan_incl(safe_prob, s_warp_f);
      if (tid == 63u) cdf = 1.0f;

      const float u_s = u_sample[m];
      const uint32_t lt_mask = __ballot_sync(0xffffffffu, cdf < u_s);
      const uint32_t pos_mask = __ballot_sync(0xffffffffu, safe_prob > 0.0f);
      if (lane == 0u) {
        s_warp_u[warp] = static_cast<uint32_t>(__popc(lt_mask));
        s_warp_pos[warp] = pos_mask;
      }
      __syncthreads();
      if (tid == 0u) {
        if (draft_prob1) {
          row_sampled_m = draft_id;
        } else if (row_invalid) {
          row_sampled_m = 0ll;
        } else {
          uint32_t pick_col = s_warp_u[0] + s_warp_u[1];
          uint32_t last_pos = 0u;
          if (s_warp_pos[1] != 0u) {
            last_pos = 32u + (31u - static_cast<uint32_t>(__clz(s_warp_pos[1])));
          } else if (s_warp_pos[0] != 0u) {
            last_pos = 31u - static_cast<uint32_t>(__clz(s_warp_pos[0]));
          }
          if (pick_col > last_pos) pick_col = last_pos;
          if (pick_col > 63u) pick_col = 63u;
          row_sampled_m = s_ids[pick_col];
          if (row_sampled_m == kInvalidTokenId) {
            row_invalid = true;
            row_sampled_m = 0ll;
          }
        }
      }
    }

    if (tid == 0u && row_invalid) {
      atomicExch(out_certified_flag, 0);
    }

    if (tid == 0u) {
      if (!has_drafts) {
        if (decode_width > 0ll) {
          store_index_i32_or_i64(
              out_sampled_token_ids, req * decode_width, row_sampled_m, out_tok_is_i64);
        }
        s_req_rejected_flag = 1;
      } else if (k < num_drafts) {
        const bool accepted =
            !row_invalid && (draft_id >= 0ll) && isfinite(p_draft_m) &&
            ((p_draft_m >= 1.0f) || (u_accept[m] < p_draft_m));
        if (accepted) {
          if (k < decode_width) {
            store_index_i32_or_i64(
                out_sampled_token_ids, req * decode_width + k, draft_id, out_tok_is_i64);
          }
          s_req_num_accepted = static_cast<int>(k + 1ll);
        } else {
          if (k < decode_width) {
            store_index_i32_or_i64(
                out_sampled_token_ids,
                req * decode_width + k,
                row_sampled_m,
                out_tok_is_i64);
          }
          s_req_rejected_flag = 1;
        }
      } else if (k == num_drafts) {
        if (k < decode_width) {
          store_index_i32_or_i64(
              out_sampled_token_ids, req * decode_width + k, row_sampled_m, out_tok_is_i64);
        }
        s_req_rejected_flag = 1;
      }
    }
    __syncthreads();
    (void)all_cpu_certified;
  }

  const int64_t num_sampled =
      has_drafts ? static_cast<int64_t>(s_req_num_accepted + 1) : 1ll;
  if (tid == 0u) {
    store_index_i32_or_i64(out_num_sampled_raw, req, num_sampled, out_ns_is_i64);
  }
  for (int64_t col = static_cast<int64_t>(tid); col < decode_width; col += 64ll) {
    if (col >= num_sampled) {
      store_index_i32_or_i64(
          out_sampled_token_ids, req * decode_width + col, -1ll, out_tok_is_i64);
    }
  }
}

// ============================================================================
// Sample Scratch Layout Helpers (raw cudaMalloc for M <= 256, 0 allocs hot path)
// ============================================================================

static constexpr int64_t kMaxSampleScratchM = 256;

static inline size_t align_up_16(size_t n) {
  return (n + 15u) & ~static_cast<size_t>(15u);
}

struct SampleScratchView {
  float* row_temp;
  float* row_top_p;
  int32_t* row_top_k;
  float* row_min_p;
  uint8_t* row_meta_invalid;
  uint8_t* row_uncert;
  int32_t* uncert_rows;
  float* tail_p_draft;
  int64_t* tail_sampled;
  int64_t* verify_draft_ids;
  int64_t* gumbel_seeds;
  float* u_accept;
  float* u_sample;
  float* global_lse;
  float* global_max;
  float* draft_logit;
  int64_t* gumbel_id;
  float* top64_vals;
  int64_t* top64_ids;
  float* top64_mass;
  int32_t* certified_flag;
  int32_t* uncert_count;
  int32_t* tail_max_rounds;
};

static inline size_t compute_sample_scratch_bytes(int64_t M) {
  const size_t m = static_cast<size_t>(std::max<int64_t>(M, 1));
  size_t off = 0;
  off += align_up_16(m * sizeof(float));          // row_temp
  off += align_up_16(m * sizeof(float));          // row_top_p
  off += align_up_16(m * sizeof(int32_t));        // row_top_k
  off += align_up_16(m * sizeof(float));          // row_min_p
  off += align_up_16(m * sizeof(uint8_t));        // row_meta_invalid
  off += align_up_16(m * sizeof(uint8_t));        // row_uncert
  off += align_up_16(m * sizeof(int32_t));        // uncert_rows
  off += align_up_16(m * sizeof(float));          // tail_p_draft
  off += align_up_16(m * sizeof(int64_t));        // tail_sampled
  off += align_up_16(m * sizeof(int64_t));        // verify_draft_ids
  off += align_up_16(m * sizeof(int64_t));        // gumbel_seeds
  off += align_up_16(m * sizeof(float));          // u_accept
  off += align_up_16(m * sizeof(float));          // u_sample
  off += align_up_16(m * sizeof(float));          // global_lse
  off += align_up_16(m * sizeof(float));          // global_max
  off += align_up_16(m * sizeof(float));          // draft_logit
  off += align_up_16(m * sizeof(int64_t));        // gumbel_id
  off += align_up_16(m * 64u * sizeof(float));    // top64_vals
  off += align_up_16(m * 64u * sizeof(int64_t));  // top64_ids
  off += align_up_16(m * sizeof(float));          // top64_mass
  off += align_up_16(sizeof(int32_t));            // certified_flag
  off += align_up_16(sizeof(int32_t));            // uncert_count
  off += align_up_16(sizeof(int32_t));            // tail_max_rounds
  return off;
}

static inline SampleScratchView make_sample_scratch_view(uint8_t* base, int64_t M) {
  const size_t m = static_cast<size_t>(std::max<int64_t>(M, 1));
  size_t off = 0;
  auto alloc = [&](size_t bytes) -> uint8_t* {
    uint8_t* p = base + off;
    off += align_up_16(bytes);
    return p;
  };
  SampleScratchView v{};
  v.row_temp = reinterpret_cast<float*>(alloc(m * sizeof(float)));
  v.row_top_p = reinterpret_cast<float*>(alloc(m * sizeof(float)));
  v.row_top_k = reinterpret_cast<int32_t*>(alloc(m * sizeof(int32_t)));
  v.row_min_p = reinterpret_cast<float*>(alloc(m * sizeof(float)));
  v.row_meta_invalid = reinterpret_cast<uint8_t*>(alloc(m * sizeof(uint8_t)));
  v.row_uncert = reinterpret_cast<uint8_t*>(alloc(m * sizeof(uint8_t)));
  v.uncert_rows = reinterpret_cast<int32_t*>(alloc(m * sizeof(int32_t)));
  v.tail_p_draft = reinterpret_cast<float*>(alloc(m * sizeof(float)));
  v.tail_sampled = reinterpret_cast<int64_t*>(alloc(m * sizeof(int64_t)));
  v.verify_draft_ids = reinterpret_cast<int64_t*>(alloc(m * sizeof(int64_t)));
  v.gumbel_seeds = reinterpret_cast<int64_t*>(alloc(m * sizeof(int64_t)));
  v.u_accept = reinterpret_cast<float*>(alloc(m * sizeof(float)));
  v.u_sample = reinterpret_cast<float*>(alloc(m * sizeof(float)));
  v.global_lse = reinterpret_cast<float*>(alloc(m * sizeof(float)));
  v.global_max = reinterpret_cast<float*>(alloc(m * sizeof(float)));
  v.draft_logit = reinterpret_cast<float*>(alloc(m * sizeof(float)));
  v.gumbel_id = reinterpret_cast<int64_t*>(alloc(m * sizeof(int64_t)));
  v.top64_vals = reinterpret_cast<float*>(alloc(m * 64u * sizeof(float)));
  v.top64_ids = reinterpret_cast<int64_t*>(alloc(m * 64u * sizeof(int64_t)));
  v.top64_mass = reinterpret_cast<float*>(alloc(m * sizeof(float)));
  v.certified_flag = reinterpret_cast<int32_t*>(alloc(sizeof(int32_t)));
  v.uncert_count = reinterpret_cast<int32_t*>(alloc(sizeof(int32_t)));
  v.tail_max_rounds = reinterpret_cast<int32_t*>(alloc(sizeof(int32_t)));
  return v;
}

// ============================================================================
// Baseline Helpers: Hardware Copy Engine (cudaMemcpyPeerAsync) + Sync + Reduce
// ============================================================================

__global__ void dma_flag_sync_kernel(
    uint64_t* __restrict__ local_flag,
    uint64_t* __restrict__ peer_flag,
    uint64_t* __restrict__ epoch_ptr) {
  if (threadIdx.x == 0 && blockIdx.x == 0) {
    const uint64_t e = ld_cg_u64(epoch_ptr) + 1ull;
    st_cg_u64(epoch_ptr, e);
    st_rel_sys_u64(peer_flag, e);
    while (ld_acq_sys_u64(local_flag) < e) {
      // spin
    }
  }
}

__global__ __launch_bounds__(256, 4) void dma_bf16_add_kernel(
    const __nv_bfloat16* inp,
    const __nv_bfloat16* __restrict__ peer_buf,
    __nv_bfloat16* out,
    uint32_t full_packs,
    int tail_elems) {
  const uint4* a_u4 = reinterpret_cast<const uint4*>(inp);
  const uint4* __restrict__ b_u4 = reinterpret_cast<const uint4*>(peer_buf);
  uint4* o_u4 = reinterpret_cast<uint4*>(out);

  const uint32_t tid =
      static_cast<uint32_t>(blockIdx.x) * static_cast<uint32_t>(blockDim.x) +
      static_cast<uint32_t>(threadIdx.x);
  const uint32_t stride =
      static_cast<uint32_t>(gridDim.x) * static_cast<uint32_t>(blockDim.x);
  for (uint32_t i = tid; i < full_packs; i += stride) {
    o_u4[i] = add_bf16_u4(a_u4[i], ld_cv_u4(b_u4 + i));
  }
  if (tail_elems > 0 && tid == 0u) {
    const uint4 pv = ld_cv_u4(b_u4 + full_packs);
    const __nv_bfloat16* tp = inp + static_cast<size_t>(full_packs) * 8u;
    __nv_bfloat16* op = out + static_cast<size_t>(full_packs) * 8u;
    add_store_bf16_pair_tail(tp, op, pv.x, 0, tail_elems);
    add_store_bf16_pair_tail(tp, op, pv.y, 2, tail_elems);
    add_store_bf16_pair_tail(tp, op, pv.z, 4, tail_elems);
    add_store_bf16_pair_tail(tp, op, pv.w, 6, tail_elems);
  }
}

__global__ __launch_bounds__(256, 4) void dma_ag_unpack_u4_kernel(
    const uint4* inp,
    const uint4* __restrict__ peer_buf,
    uint4* out,
    uint32_t base_pack,
    uint32_t chunk_packs,
    uint32_t row_packs,
    uint32_t rank,
    bool is_flat) {
  const uint32_t peer = rank ^ 1u;
  const uint32_t tid =
      static_cast<uint32_t>(blockIdx.x) * static_cast<uint32_t>(blockDim.x) +
      static_cast<uint32_t>(threadIdx.x);
  const uint32_t stride =
      static_cast<uint32_t>(gridDim.x) * static_cast<uint32_t>(blockDim.x);
  for (uint32_t i = tid; i < chunk_packs; i += stride) {
    const uint32_t p = base_pack + i;
    const uint4 vl = inp[p];
    const uint4 vp = ld_cv_u4(peer_buf + i);
    if (is_flat) {
      out[static_cast<size_t>(rank) * static_cast<size_t>(row_packs) + p] = vl;
      out[static_cast<size_t>(peer) * static_cast<size_t>(row_packs) + p] = vp;
    } else {
      out[ag_map_out_idx(p, row_packs, rank)] = vl;
      out[ag_map_out_idx(p, row_packs, peer)] = vp;
    }
  }
}

// ============================================================================
// Wave B9+ Double-Buffered Copy-Engine DMA Collectives:
//   - all_reduce_bf16_dma: Pure CE-DMA bit-exact BF16 AllReduce (0 SMs during copy)
//   - all_reduce_bf16_dma_bf12: CE-DMA + 100% Bit-Exact BF12-Wire (32-elem groups
//     + sparse outlier escape list, ~0.797x wire bytes, 0 D2H syncs)
// ============================================================================

template <bool kCheckSmEpoch>
__global__ void dma2_pre_copy_wait_kernel(
    const uint64_t* __restrict__ local_tx_seq,
    const uint64_t* __restrict__ local_consumed,
    const uint64_t* __restrict__ local_call_epoch,
    uint64_t* __restrict__ local_seen_sm_epoch,
    const uint64_t* __restrict__ local_rendez_flag,
    uint64_t* __restrict__ peer_rendez_flag,
    uint64_t* __restrict__ local_rendez_epoch) {
  if (threadIdx.x == 0 && blockIdx.x == 0) {
    if constexpr (kCheckSmEpoch) {
      const uint64_t cur_sm = ld_cg_u64(local_call_epoch);
      if (cur_sm != ld_cg_u64(local_seen_sm_epoch)) {
        st_cg_u64(local_seen_sm_epoch, cur_sm);
        const uint64_t re = ld_cg_u64(local_rendez_epoch) + 1ull;
        st_cg_u64(local_rendez_epoch, re);
        st_rel_sys_u64(peer_rendez_flag, re);
        while (ld_acq_sys_u64(local_rendez_flag) < re) {
          // Wait for peer to finish preceding SM collective.
        }
      }
    }
    const uint64_t prev = ld_cg_u64(local_tx_seq);
    if (prev > 0ull) {
      while (ld_acq_sys_u64(local_consumed) < prev) {
        // Wait for peer to finish consuming previous payload in this slot.
      }
    }
  }
}

__global__ void dma2_post_copy_signal_kernel(
    uint64_t* __restrict__ local_tx_seq,
    uint64_t* __restrict__ peer_arrived,
    uint64_t* __restrict__ local_sent,
    uint32_t* __restrict__ reset_pack_hdr) {
  if (threadIdx.x == 0 && blockIdx.x == 0) {
    __threadfence_system();
    if (reset_pack_hdr != nullptr) {
      st_cg_u32(reset_pack_hdr, 0u);
    }
    const uint64_t seq = ld_cg_u64(local_tx_seq) + 1ull;
    st_cg_u64(local_tx_seq, seq);
    st_rel_sys_u64(peer_arrived, seq);
    st_rel_gpu_u64(local_sent, seq);
  }
}

__global__ void dma2_wait_arrived_and_sent_kernel(
    uint64_t* __restrict__ local_rx_seq,
    const uint64_t* __restrict__ local_arrived,
    const uint64_t* __restrict__ local_sent) {
  if (threadIdx.x == 0 && blockIdx.x == 0) {
    const uint64_t seq = ld_cg_u64(local_rx_seq) + 1ull;
    st_cg_u64(local_rx_seq, seq);
    while (ld_acq_gpu_u64(local_sent) < seq) {
      // Wait for local DMA copy to finish reading input (in-place safe).
    }
    while (ld_acq_sys_u64(local_arrived) < seq) {
      // Wait for peer CE-DMA push to land in local_slot[s].
    }
  }
}

__global__ void dma2_signal_and_wait_single_kernel(
    uint64_t* __restrict__ local_tx_seq,
    uint64_t* __restrict__ local_rx_seq,
    uint64_t* __restrict__ peer_arrived,
    const uint64_t* __restrict__ local_arrived,
    uint64_t* __restrict__ local_sent,
    uint32_t* __restrict__ reset_pack_hdr) {
  if (threadIdx.x == 0 && blockIdx.x == 0) {
    __threadfence_system();
    if (reset_pack_hdr != nullptr) {
      st_cg_u32(reset_pack_hdr, 0u);
    }
    const uint64_t seq = ld_cg_u64(local_tx_seq) + 1ull;
    st_cg_u64(local_tx_seq, seq);
    st_cg_u64(local_rx_seq, seq);
    st_rel_sys_u64(peer_arrived, seq);
    st_rel_gpu_u64(local_sent, seq);
    while (ld_acq_sys_u64(local_arrived) < seq) {
      // Wait for peer CE-DMA push to land in local_slot[s].
    }
  }
}

template <bool kAligned, bool kWaitExit>
__global__ __launch_bounds__(512, 2) void dma2_bf16_reduce_ack_kernel(
    const __nv_bfloat16* inp,
    const __nv_bfloat16* __restrict__ peer_buf,
    __nv_bfloat16* out,
    uint32_t full_packs,
    int tail_elems,
    const uint64_t* __restrict__ local_rx_seq,
    uint32_t* __restrict__ cta_done_ptr,
    uint64_t* __restrict__ peer_consumed,
    const uint64_t* __restrict__ local_consumed,
    const uint64_t* __restrict__ other_rx_seq,
    const uint64_t* __restrict__ other_consumed) {
  const uint32_t bid = static_cast<uint32_t>(blockIdx.x);
  const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
  const uint32_t bdim = static_cast<uint32_t>(blockDim.x);
  const uint32_t gdim = static_cast<uint32_t>(gridDim.x);
  const uint32_t gtid = bid * bdim + tid;
  const uint32_t gstride = gdim * bdim;
  const uint4* __restrict__ b_u4 = reinterpret_cast<const uint4*>(peer_buf);

  if constexpr (kAligned) {
    const uint4* a_u4 = reinterpret_cast<const uint4*>(inp);
    uint4* o_u4 = reinterpret_cast<uint4*>(out);
    uint32_t i = gtid;
    const uint32_t gstride2 = gstride * 2u;
    for (; i + gstride < full_packs; i += gstride2) {
      const uint4 a0 = a_u4[i];
      const uint4 a1 = a_u4[i + gstride];
      const uint4 b0 = ld_cv_u4(b_u4 + i);
      const uint4 b1 = ld_cv_u4(b_u4 + i + gstride);
      o_u4[i] = add_bf16_u4(a0, b0);
      o_u4[i + gstride] = add_bf16_u4(a1, b1);
    }
    for (; i < full_packs; i += gstride) {
      o_u4[i] = add_bf16_u4(a_u4[i], ld_cv_u4(b_u4 + i));
    }
  } else {
    for (uint32_t i = gtid; i < full_packs; i += gstride) {
      const uint4 a = load_bf16_u4_unaligned(inp, i);
      const uint4 b = ld_cv_u4(b_u4 + i);
      store_bf16_u4_unaligned(out, i, add_bf16_u4(a, b));
    }
  }

  if (tail_elems > 0 && gtid == 0u) {
    const uint4 pv = ld_cv_u4(b_u4 + full_packs);
    const __nv_bfloat16* tp = inp + static_cast<size_t>(full_packs) * 8u;
    __nv_bfloat16* op = out + static_cast<size_t>(full_packs) * 8u;
    add_store_bf16_pair_tail(tp, op, pv.x, 0, tail_elems);
    add_store_bf16_pair_tail(tp, op, pv.y, 2, tail_elems);
    add_store_bf16_pair_tail(tp, op, pv.z, 4, tail_elems);
    add_store_bf16_pair_tail(tp, op, pv.w, 6, tail_elems);
  }

  __syncthreads();
  if (tid == 0u) {
    __threadfence();
    const unsigned int prev = atomicAdd(cta_done_ptr, 1u);
    if (prev == gdim - 1u) {
      st_cg_u32(cta_done_ptr, 0u);
      const uint64_t seq = ld_cg_u64(local_rx_seq);
      __threadfence_system();
      st_rel_sys_u64(peer_consumed, seq);
      if constexpr (kWaitExit) {
        while (ld_acq_sys_u64(local_consumed) < seq) {
          // Guarantee peer finished reading our slot before returning (SM-graph interop safe).
        }
        if (other_rx_seq != nullptr) {
          const uint64_t other_seq = ld_cg_u64(other_rx_seq);
          if (other_seq > 0ull) {
            while (ld_acq_sys_u64(other_consumed) < other_seq) {
              // Drain other slot too so immediately following SM collectives are 100% race-free.
            }
          }
        }
      }
    }
  }
}

// ---- BF12-Wire layout & uint4-vectorized bit-exact sparse-outlier pack/unpack kernels ----
// Each lane processes 8 contiguous BF16s (1 uint4 = 16B) -> 1 uint2 (8B) dense_sm +
// 1 uint32_t (4B) dense_nib. Four lanes form one 32-element group (width-4 XOR shuffle,
// 2 instructions); 1 warp (32 lanes) processes 8 groups = 256 elements per iteration.

struct Bf12ChunkLayout {
  uint32_t num_elems;
  uint32_t num_groups;      // (num_elems + 31) / 32
  uint32_t num_warp_tiles;  // (num_elems + 255) / 256 (8 groups = 256 elems per warp)
  uint32_t full_warp_tiles; // num_elems / 256
  uint32_t outlier_cap;     // min(num_elems, max(128, (num_elems + 255) / 256))
  size_t off_sm;            // 64
  size_t off_nib;
  size_t off_emax;
  size_t off_outliers;
  size_t total_bytes;
};

static inline size_t align64_sz(size_t x) {
  return (x + 63u) & ~static_cast<size_t>(63u);
}

static inline Bf12ChunkLayout compute_bf12_layout(uint32_t num_elems) {
  Bf12ChunkLayout lay{};
  lay.num_elems = num_elems;
  lay.num_groups = (num_elems + 31u) / 32u;
  lay.num_warp_tiles = (num_elems + 255u) / 256u;
  lay.full_warp_tiles = num_elems / 256u;
  const uint32_t raw_cap = std::max<uint32_t>(128u, (num_elems + 127u) / 128u);
  lay.outlier_cap = std::min<uint32_t>(num_elems, raw_cap);

  lay.off_sm = 64u;
  const size_t sz_sm = align64_sz(static_cast<size_t>(lay.num_warp_tiles) * 256u);
  lay.off_nib = lay.off_sm + sz_sm;
  const size_t sz_nib = align64_sz(static_cast<size_t>(lay.num_warp_tiles) * 128u);
  lay.off_emax = lay.off_nib + sz_nib;
  const size_t sz_emax = align64_sz(static_cast<size_t>(lay.num_groups));
  lay.off_outliers = lay.off_emax + sz_emax;
  const size_t sz_outliers =
      align64_sz(static_cast<size_t>(lay.outlier_cap) * sizeof(uint64_t));
  lay.total_bytes = lay.off_outliers + sz_outliers;
  return lay;
}

static inline uint32_t max_bf12_chunk_elems(size_t slot_cap_bytes) {
  // Approximate packed size is 1.59375 * N + ~320 bytes -> N ~= (slot_cap - 512) * 32 / 51.
  if (slot_cap_bytes <= 2048u) return 256u;
  const size_t est = ((slot_cap_bytes - 512u) * 32u) / 51u;
  uint32_t n = static_cast<uint32_t>(
      std::min<size_t>(est, static_cast<size_t>(0x3fffff00u))) & ~255u;
  if (n < 256u) n = 256u;
  while (n > 256u && compute_bf12_layout(n).total_bytes > slot_cap_bytes) {
    n -= 256u;
  }
  while (n <= 0x3ffffe00u && compute_bf12_layout(n + 256u).total_bytes <= slot_cap_bytes) {
    n += 256u;
  }
  return n;
}

__device__ __forceinline__ uint32_t bf12_finite_exp_u16(uint32_t u16) {
  const uint32_t a = u16 & 0x7FFFu;
  const uint32_t e = a >> 7;
  return (a != 0u && e != 255u) ? e : 0u;
}

__device__ __forceinline__ uint32_t bf12_finite_exp_pair(uint32_t pair) {
  const uint32_t e0 = bf12_finite_exp_u16(pair & 0xFFFFu);
  const uint32_t e1 = bf12_finite_exp_u16(pair >> 16);
  return (e0 > e1) ? e0 : e1;
}

__device__ __forceinline__ void bf12_encode_elem(
    uint16_t u16,
    uint32_t e_max,
    uint32_t elem_idx,
    uint32_t outlier_cap,
    uint32_t* outlier_count_ptr,
    uint64_t* outliers_ptr,
    unsigned long long* overflow_count_ptr,
    uint32_t& out_sm,
    uint32_t& out_code) {
  const uint32_t abs_u16 = static_cast<uint32_t>(u16 & 0x7FFFu);
  const uint32_t sign = static_cast<uint32_t>(u16 >> 15);
  if (abs_u16 == 0u) {
    out_sm = sign << 7;
    out_code = 15u;
    return;
  }
  const uint32_t exp = (abs_u16 >> 7) & 0xFFu;
  const uint32_t mant = abs_u16 & 0x7Fu;
  const uint32_t sm = (sign << 7) | mant;
  if (exp != 255u) {
    const uint32_t delta = e_max - exp;
    if (delta <= 14u) {
      out_sm = sm;
      out_code = delta;
      return;
    }
    if (delta == 15u && mant != 0u && sm != 0x01u) {
      out_sm = sm;
      out_code = 15u;
      return;
    }
  }
  const uint32_t pos = atomicAdd(outlier_count_ptr, 1u);
  if (pos < outlier_cap) {
    outliers_ptr[pos] =
        (static_cast<uint64_t>(elem_idx) << 16) | static_cast<uint64_t>(u16);
    out_sm = 0x01u;
    out_code = 15u;
  } else {
    atomicAdd(overflow_count_ptr, static_cast<unsigned long long>(1));
    out_sm = 0x00u;
    out_code = 15u;
  }
}

__device__ __forceinline__ void bf12_encode_pair(
    uint32_t pair,
    uint32_t e_max,
    uint32_t e_base,
    uint32_t num_elems,
    uint32_t outlier_cap,
    uint32_t* outlier_count_ptr,
    uint64_t* outliers_ptr,
    unsigned long long* overflow_count_ptr,
    uint32_t& sm_pair,
    uint32_t& nib_pair) {
  uint32_t sm0 = 0u, c0 = 15u, sm1 = 0u, c1 = 15u;
  if (e_base < num_elems) {
    bf12_encode_elem(
        static_cast<uint16_t>(pair & 0xFFFFu), e_max, e_base,
        outlier_cap, outlier_count_ptr, outliers_ptr, overflow_count_ptr, sm0, c0);
  }
  if (e_base + 1u < num_elems) {
    bf12_encode_elem(
        static_cast<uint16_t>(pair >> 16), e_max, e_base + 1u,
        outlier_cap, outlier_count_ptr, outliers_ptr, overflow_count_ptr, sm1, c1);
  }
  sm_pair = sm0 | (sm1 << 8);
  nib_pair = c0 | (c1 << 4);
}

__device__ __forceinline__ uint16_t bf12_decode_elem(
    uint32_t sm, uint32_t code, uint32_t e_max, bool& is_outlier) {
  if (code < 15u) {
    is_outlier = false;
    const uint32_t sign = (sm & 0x80u) << 8;
    const uint32_t exp = (e_max - code) << 7;
    const uint32_t mant = sm & 0x7Fu;
    return static_cast<uint16_t>(sign | exp | mant);
  }
  if ((sm & 0x7Fu) == 0u) {
    is_outlier = false;
    return static_cast<uint16_t>((sm & 0x80u) << 8);
  }
  if (sm == 0x01u) {
    is_outlier = true;
    return 0u;
  }
  is_outlier = false;
  const uint32_t sign = (sm & 0x80u) << 8;
  const uint32_t exp = (e_max - 15u) << 7;
  const uint32_t mant = sm & 0x7Fu;
  return static_cast<uint16_t>(sign | exp | mant);
}

__device__ __forceinline__ uint32_t bf12_decode_pair(
    uint32_t sm_pair, uint32_t nib_pair, uint32_t e_max, uint32_t& out_bits) {
  bool o0 = false, o1 = false;
  const uint16_t p0 = bf12_decode_elem(sm_pair & 0xFFu, nib_pair & 0xFu, e_max, o0);
  const uint16_t p1 = bf12_decode_elem((sm_pair >> 8) & 0xFFu, (nib_pair >> 4) & 0xFu, e_max, o1);
  out_bits = (o0 ? 1u : 0u) | (o1 ? 2u : 0u);
  return static_cast<uint32_t>(p0) | (static_cast<uint32_t>(p1) << 16);
}

__device__ __forceinline__ void bf12_store_pair_masked(
    const __nv_bfloat16* inp,
    __nv_bfloat16* out,
    uint32_t peer_pair,
    uint32_t e_base,
    uint32_t num_elems,
    uint32_t out_bits) {
  if (e_base < num_elems && (out_bits & 1u) == 0u) {
    const uint16_t lo = static_cast<uint16_t>(peer_pair & 0xFFFFu);
    __nv_bfloat16 pv;
    memcpy(&pv, &lo, sizeof(uint16_t));
    out[e_base] = __hadd(inp[e_base], pv);
  }
  if (e_base + 1u < num_elems && (out_bits & 2u) == 0u) {
    const uint16_t hi = static_cast<uint16_t>(peer_pair >> 16);
    __nv_bfloat16 pv;
    memcpy(&pv, &hi, sizeof(uint16_t));
    out[e_base + 1u] = __hadd(inp[e_base + 1u], pv);
  }
}

template <bool kAligned>
__global__ __launch_bounds__(512, 2) void dma2_bf12_pack_kernel(
    const __nv_bfloat16* __restrict__ inp,
    uint8_t* __restrict__ pack_base,
    uint32_t num_elems,
    uint32_t num_groups,
    uint32_t num_warp_tiles,
    uint32_t full_warp_tiles,
    uint32_t outlier_cap,
    size_t off_sm,
    size_t off_nib,
    size_t off_emax,
    size_t off_outliers,
    uint64_t* __restrict__ overflow_count_ptr) {
  static_assert(sizeof(unsigned long long) == sizeof(uint64_t), "64-bit ULL required");
  const uint32_t bid = static_cast<uint32_t>(blockIdx.x);
  const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
  const uint32_t bdim = static_cast<uint32_t>(blockDim.x);
  const uint32_t gdim = static_cast<uint32_t>(gridDim.x);
  const uint32_t lane = tid & 31u;
  const uint32_t sub_g = lane >> 2;  // 0..7 (8 x 32-elem groups per warp)
  const uint32_t sub_l = lane & 3u;  // 0..3 (4 lanes x 8 BF16s = 32 elems/group)
  const uint32_t warps_per_cta = bdim >> 5;
  const uint32_t global_warp = bid * warps_per_cta + (tid >> 5);
  const uint32_t total_warps = gdim * warps_per_cta;

  const uint4* inp_u4 = reinterpret_cast<const uint4*>(inp);
  const uint16_t* inp_u16 = reinterpret_cast<const uint16_t*>(inp);
  uint32_t* outlier_count_ptr = reinterpret_cast<uint32_t*>(pack_base);
  uint2* dense_sm_u2 = reinterpret_cast<uint2*>(pack_base + off_sm);
  uint32_t* dense_nib_u32 = reinterpret_cast<uint32_t*>(pack_base + off_nib);
  uint8_t* emax_out = pack_base + off_emax;
  uint64_t* outliers_ptr = reinterpret_cast<uint64_t*>(pack_base + off_outliers);
  unsigned long long* ovf_ull = reinterpret_cast<unsigned long long*>(overflow_count_ptr);

  for (uint32_t wg = global_warp; wg < num_warp_tiles; wg += total_warps) {
    const size_t lane_idx = static_cast<size_t>(wg) * 32u + lane;
    const uint32_t e_base = wg * 256u + lane * 8u;
    uint4 v;
    if constexpr (kAligned) {
      if (wg < full_warp_tiles) {
        v = inp_u4[lane_idx];
      } else {
        auto ld_p = [&](uint32_t off) -> uint32_t {
          const uint32_t lo = (e_base + off < num_elems) ? inp_u16[e_base + off] : 0u;
          const uint32_t hi = (e_base + off + 1u < num_elems) ? inp_u16[e_base + off + 1u] : 0u;
          return lo | (hi << 16);
        };
        v.x = ld_p(0u);
        v.y = ld_p(2u);
        v.z = ld_p(4u);
        v.w = ld_p(6u);
      }
    } else {
      auto ld_p = [&](uint32_t off) -> uint32_t {
        const uint32_t lo = (e_base + off < num_elems) ? inp_u16[e_base + off] : 0u;
        const uint32_t hi = (e_base + off + 1u < num_elems) ? inp_u16[e_base + off + 1u] : 0u;
        return lo | (hi << 16);
      };
      v.x = ld_p(0u);
      v.y = ld_p(2u);
      v.z = ld_p(4u);
      v.w = ld_p(6u);
    }

    uint32_t emax = bf12_finite_exp_pair(v.x);
    uint32_t e_tmp = bf12_finite_exp_pair(v.y);
    if (e_tmp > emax) emax = e_tmp;
    e_tmp = bf12_finite_exp_pair(v.z);
    if (e_tmp > emax) emax = e_tmp;
    e_tmp = bf12_finite_exp_pair(v.w);
    if (e_tmp > emax) emax = e_tmp;

    // Quarter-warp (width=4) max reduction across 4 lanes = 32 elements (only 2 shuffles!).
    uint32_t sh = __shfl_xor_sync(0xFFFFFFFFu, emax, 2u, 4);
    if (sh > emax) emax = sh;
    sh = __shfl_xor_sync(0xFFFFFFFFu, emax, 1u, 4);
    if (sh > emax) emax = sh;

    const uint32_t g = wg * 8u + sub_g;
    if (sub_l == 0u && g < num_groups) {
      emax_out[g] = static_cast<uint8_t>(emax);
    }

    uint32_t smp0, nib0, smp1, nib1, smp2, nib2, smp3, nib3;
    bf12_encode_pair(v.x, emax, e_base + 0u, num_elems, outlier_cap, outlier_count_ptr, outliers_ptr, ovf_ull, smp0, nib0);
    bf12_encode_pair(v.y, emax, e_base + 2u, num_elems, outlier_cap, outlier_count_ptr, outliers_ptr, ovf_ull, smp1, nib1);
    bf12_encode_pair(v.z, emax, e_base + 4u, num_elems, outlier_cap, outlier_count_ptr, outliers_ptr, ovf_ull, smp2, nib2);
    bf12_encode_pair(v.w, emax, e_base + 6u, num_elems, outlier_cap, outlier_count_ptr, outliers_ptr, ovf_ull, smp3, nib3);

    uint2 sm_out;
    sm_out.x = smp0 | (smp1 << 16);
    sm_out.y = smp2 | (smp3 << 16);
    const uint32_t nib_out = nib0 | (nib1 << 8) | (nib2 << 16) | (nib3 << 24);
    dense_sm_u2[lane_idx] = sm_out;
    dense_nib_u32[lane_idx] = nib_out;
  }
}

template <bool kAligned, bool kWaitExit>
__global__ __launch_bounds__(512, 2) void dma2_bf12_unpack_reduce_ack_kernel(
    const __nv_bfloat16* inp,
    const uint8_t* __restrict__ peer_packed_base,
    __nv_bfloat16* out,
    uint32_t num_elems,
    uint32_t num_groups,
    uint32_t num_warp_tiles,
    uint32_t full_warp_tiles,
    uint32_t outlier_cap,
    size_t off_sm,
    size_t off_nib,
    size_t off_emax,
    size_t off_outliers,
    const uint64_t* __restrict__ local_rx_seq,
    uint32_t* __restrict__ cta_done_ptr,
    uint64_t* __restrict__ peer_consumed,
    const uint64_t* __restrict__ local_consumed,
    const uint64_t* __restrict__ other_rx_seq,
    const uint64_t* __restrict__ other_consumed) {
  const uint32_t bid = static_cast<uint32_t>(blockIdx.x);
  const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
  const uint32_t bdim = static_cast<uint32_t>(blockDim.x);
  const uint32_t gdim = static_cast<uint32_t>(gridDim.x);
  const uint32_t lane = tid & 31u;
  const uint32_t sub_g = lane >> 2;
  const uint32_t sub_l = lane & 3u;
  const uint32_t warps_per_cta = bdim >> 5;
  const uint32_t global_warp = bid * warps_per_cta + (tid >> 5);
  const uint32_t total_warps = gdim * warps_per_cta;

  const uint4* inp_u4 = reinterpret_cast<const uint4*>(inp);
  uint4* out_u4 = reinterpret_cast<uint4*>(out);
  const uint2* dense_sm_u2 = reinterpret_cast<const uint2*>(peer_packed_base + off_sm);
  const uint32_t* dense_nib_u32 = reinterpret_cast<const uint32_t*>(peer_packed_base + off_nib);
  const uint8_t* emax_in = peer_packed_base + off_emax;
  const uint64_t* outliers_ptr =
      reinterpret_cast<const uint64_t*>(peer_packed_base + off_outliers);

  for (uint32_t wg = global_warp; wg < num_warp_tiles; wg += total_warps) {
    const uint32_t g = wg * 8u + sub_g;
    uint32_t emax = (sub_l == 0u && g < num_groups) ? ld_cv_u8(emax_in + g) : 0u;
    emax = __shfl_sync(0xFFFFFFFFu, emax, 0, 4);

    const size_t lane_idx = static_cast<size_t>(wg) * 32u + lane;
    const uint2 sm_in = ld_cv_u2(dense_sm_u2 + lane_idx);
    const uint32_t nib_in = ld_cv_u32(dense_nib_u32 + lane_idx);

    uint32_t ob0, ob1, ob2, ob3;
    uint4 pv;
    pv.x = bf12_decode_pair(sm_in.x & 0xFFFFu, nib_in & 0xFFu, emax, ob0);
    pv.y = bf12_decode_pair(sm_in.x >> 16, (nib_in >> 8) & 0xFFu, emax, ob1);
    pv.z = bf12_decode_pair(sm_in.y & 0xFFFFu, (nib_in >> 16) & 0xFFu, emax, ob2);
    pv.w = bf12_decode_pair(sm_in.y >> 16, nib_in >> 24, emax, ob3);

    const uint32_t any_out = ob0 | ob1 | ob2 | ob3;
    if constexpr (kAligned) {
      if (wg < full_warp_tiles && any_out == 0u) {
        out_u4[lane_idx] = add_bf16_u4(inp_u4[lane_idx], pv);
        continue;
      }
    }

    const uint32_t e_base = wg * 256u + lane * 8u;
    bf12_store_pair_masked(inp, out, pv.x, e_base + 0u, num_elems, ob0);
    bf12_store_pair_masked(inp, out, pv.y, e_base + 2u, num_elems, ob1);
    bf12_store_pair_masked(inp, out, pv.z, e_base + 4u, num_elems, ob2);
    bf12_store_pair_masked(inp, out, pv.w, e_base + 6u, num_elems, ob3);
  }

  // Disjoint sparse-outlier patch pass: dense pass skipped every recorded outlier
  // index (sm==0x01, code==15), so inp[eidx] is unmodified even when inp == out!
  const uint32_t gtid = bid * bdim + tid;
  const uint32_t gstride = gdim * bdim;
  const uint32_t raw_cnt =
      ld_cv_u32(reinterpret_cast<const uint32_t*>(peer_packed_base));
  const uint32_t cnt = (raw_cnt < outlier_cap) ? raw_cnt : outlier_cap;
  for (uint32_t k = gtid; k < cnt; k += gstride) {
    const uint64_t entry = ld_cv_u64(outliers_ptr + k);
    const uint32_t eidx = static_cast<uint32_t>(entry >> 16);
    const uint16_t raw_u16 = static_cast<uint16_t>(entry & 0xFFFFu);
    if (eidx < num_elems) {
      __nv_bfloat16 pv;
      memcpy(&pv, &raw_u16, sizeof(uint16_t));
      out[eidx] = __hadd(inp[eidx], pv);
    }
  }

  __syncthreads();
  if (tid == 0u) {
    __threadfence();
    const unsigned int prev = atomicAdd(cta_done_ptr, 1u);
    if (prev == gdim - 1u) {
      st_cg_u32(cta_done_ptr, 0u);
      const uint64_t seq = ld_cg_u64(local_rx_seq);
      __threadfence_system();
      st_rel_sys_u64(peer_consumed, seq);
      if constexpr (kWaitExit) {
        while (ld_acq_sys_u64(local_consumed) < seq) {
        }
        if (other_rx_seq != nullptr) {
          const uint64_t other_seq = ld_cg_u64(other_rx_seq);
          if (other_seq > 0ull) {
            while (ld_acq_sys_u64(other_consumed) < other_seq) {
            }
          }
        }
      }
    }
  }
}

// ============================================================================
// Wave B10: Fused TP=2 PCIe-IPC & CE-DMA BF12 AllReduce + Wide-Residual
// Write/Read + RMSNorm (+ OCP/FlashInfer F8_128x4 Swizzled MXFP8 Quant)
// ============================================================================

struct WideNormParams {
  const void* streams;
  const __nv_bfloat16* update;
  const __nv_bfloat16* extra_update;
  const float* write_logit;
  const float* retention_logit;
  const float* read_logit1;
  const __nv_bfloat16* weight1;
  const float* read_logit2;
  const __nv_bfloat16* weight2;
  void* new_streams;
  __nv_bfloat16* out1;
  uint8_t* q1;
  uint8_t* scales1;
  __nv_bfloat16* out2;
  uint8_t* q2;
  uint8_t* scales2;
  size_t streams_row_stride_vec;  // 16B vector stride: stride(0)/4 (FP32) or stride(0)/8 (BF16)
  size_t extra_row_stride_u4;
  size_t out1_row_stride_u4;
  size_t out2_row_stride_u4;
  float max_forget;
  float eps1;
  float eps2;
  uint32_t M;
  uint32_t H;
  uint32_t num_streams;
  uint8_t store_normed1;
  uint8_t quantize1;
  uint8_t store_normed2;
  uint8_t quantize2;
};

__device__ __forceinline__ void prefetch_l1(const void* ptr) {
  asm volatile("prefetch.global.L1 [%0];" :: "l"(ptr));
}

__device__ __forceinline__ float wide_sigmoid_rn(float z) {
  return __fdiv_rn(1.0f, __fadd_rn(1.0f, expf(-z)));
}

template <bool kStreamsBf16>
__device__ __forceinline__ float wide_read_factor(float logit) {
  const float f = wide_sigmoid_rn(logit);
  if constexpr (kStreamsBf16) {
    return __bfloat162float(__float2bfloat16_rn(f));
  }
  return f;
}

__device__ __forceinline__ uint16_t f32x2_to_e4m3x2_rn(float a, float b) {
#if __CUDA_ARCH__ >= 890
  uint16_t d;
  // PTX: cvt.rn.satfinite.e4m3x2.f32 d, src_hi, src_lo -> d[7:0]=src_lo, d[15:8]=src_hi.
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(d) : "f"(b), "f"(a));
  return d;
#else
  (void)a;
  (void)b;
  return 0u;
#endif
}

__device__ __forceinline__ void unpack_bf16_u4_to_f32x8(
    uint4 v,
    float& f0, float& f1, float& f2, float& f3,
    float& f4, float& f5, float& f6, float& f7) {
  __nv_bfloat162 h0, h1, h2, h3;
  memcpy(&h0, &v.x, sizeof(uint32_t));
  memcpy(&h1, &v.y, sizeof(uint32_t));
  memcpy(&h2, &v.z, sizeof(uint32_t));
  memcpy(&h3, &v.w, sizeof(uint32_t));
  const float2 p0 = __bfloat1622float2(h0);
  const float2 p1 = __bfloat1622float2(h1);
  const float2 p2 = __bfloat1622float2(h2);
  const float2 p3 = __bfloat1622float2(h3);
  f0 = p0.x; f1 = p0.y;
  f2 = p1.x; f3 = p1.y;
  f4 = p2.x; f5 = p2.y;
  f6 = p3.x; f7 = p3.y;
}

__device__ __forceinline__ uint4 pack_f32x8_to_bf16_u4(
    float f0, float f1, float f2, float f3,
    float f4, float f5, float f6, float f7) {
  const __nv_bfloat162 h0 = __floats2bfloat162_rn(f0, f1);
  const __nv_bfloat162 h1 = __floats2bfloat162_rn(f2, f3);
  const __nv_bfloat162 h2 = __floats2bfloat162_rn(f4, f5);
  const __nv_bfloat162 h3 = __floats2bfloat162_rn(f6, f7);
  uint4 v;
  memcpy(&v.x, &h0, sizeof(uint32_t));
  memcpy(&v.y, &h1, sizeof(uint32_t));
  memcpy(&v.z, &h2, sizeof(uint32_t));
  memcpy(&v.w, &h3, sizeof(uint32_t));
  return v;
}

template <bool kStreamsBf16, bool kRead2>
__device__ __forceinline__ void wide_stream_update_mix_vec8(
    const void* __restrict__ st_row_ptr,
    void* __restrict__ nst_row_ptr,
    uint32_t s,
    uint32_t col_u4,
    uint32_t h_u4,
    float ws,
    float rs,
    float f1,
    float f2,
    bool do_read2,
    float u0, float u1, float u2, float u3,
    float u4, float u5, float u6, float u7,
    float& m1_0, float& m1_1, float& m1_2, float& m1_3,
    float& m1_4, float& m1_5, float& m1_6, float& m1_7,
    float& m2_0, float& m2_1, float& m2_2, float& m2_3,
    float& m2_4, float& m2_5, float& m2_6, float& m2_7) {
  if constexpr (kStreamsBf16) {
    const uint4* st_row = reinterpret_cast<const uint4*>(st_row_ptr);
    uint4* nst_row = reinterpret_cast<uint4*>(nst_row_ptr);
    const size_t idx = static_cast<size_t>(s) * static_cast<size_t>(h_u4) + col_u4;
    float x0, x1, x2, x3, x4, x5, x6, x7;
    unpack_bf16_u4_to_f32x8(st_row[idx], x0, x1, x2, x3, x4, x5, x6, x7);
    x0 = fmaf(u0, ws, __fmul_rn(x0, rs));
    x1 = fmaf(u1, ws, __fmul_rn(x1, rs));
    x2 = fmaf(u2, ws, __fmul_rn(x2, rs));
    x3 = fmaf(u3, ws, __fmul_rn(x3, rs));
    x4 = fmaf(u4, ws, __fmul_rn(x4, rs));
    x5 = fmaf(u5, ws, __fmul_rn(x5, rs));
    x6 = fmaf(u6, ws, __fmul_rn(x6, rs));
    x7 = fmaf(u7, ws, __fmul_rn(x7, rs));
    const uint4 nx_u4 = pack_f32x8_to_bf16_u4(x0, x1, x2, x3, x4, x5, x6, x7);
    nst_row[idx] = nx_u4;
    unpack_bf16_u4_to_f32x8(nx_u4, x0, x1, x2, x3, x4, x5, x6, x7);
    m1_0 = fmaf(f1, x0, m1_0); m1_1 = fmaf(f1, x1, m1_1);
    m1_2 = fmaf(f1, x2, m1_2); m1_3 = fmaf(f1, x3, m1_3);
    m1_4 = fmaf(f1, x4, m1_4); m1_5 = fmaf(f1, x5, m1_5);
    m1_6 = fmaf(f1, x6, m1_6); m1_7 = fmaf(f1, x7, m1_7);
    if constexpr (kRead2) {
      if (do_read2) {
        m2_0 = fmaf(f2, x0, m2_0); m2_1 = fmaf(f2, x1, m2_1);
        m2_2 = fmaf(f2, x2, m2_2); m2_3 = fmaf(f2, x3, m2_3);
        m2_4 = fmaf(f2, x4, m2_4); m2_5 = fmaf(f2, x5, m2_5);
        m2_6 = fmaf(f2, x6, m2_6); m2_7 = fmaf(f2, x7, m2_7);
      }
    }
  } else {
    const float4* st_row = reinterpret_cast<const float4*>(st_row_ptr);
    float4* nst_row = reinterpret_cast<float4*>(nst_row_ptr);
    const size_t h_f4 = static_cast<size_t>(h_u4) * 2u;
    const size_t idx = static_cast<size_t>(s) * h_f4 + static_cast<size_t>(col_u4) * 2u;
    float4 sa = st_row[idx];
    float4 sb = st_row[idx + 1u];
    sa.x = fmaf(u0, ws, __fmul_rn(sa.x, rs));
    sa.y = fmaf(u1, ws, __fmul_rn(sa.y, rs));
    sa.z = fmaf(u2, ws, __fmul_rn(sa.z, rs));
    sa.w = fmaf(u3, ws, __fmul_rn(sa.w, rs));
    sb.x = fmaf(u4, ws, __fmul_rn(sb.x, rs));
    sb.y = fmaf(u5, ws, __fmul_rn(sb.y, rs));
    sb.z = fmaf(u6, ws, __fmul_rn(sb.z, rs));
    sb.w = fmaf(u7, ws, __fmul_rn(sb.w, rs));
    nst_row[idx] = sa;
    nst_row[idx + 1u] = sb;
    m1_0 = fmaf(f1, sa.x, m1_0); m1_1 = fmaf(f1, sa.y, m1_1);
    m1_2 = fmaf(f1, sa.z, m1_2); m1_3 = fmaf(f1, sa.w, m1_3);
    m1_4 = fmaf(f1, sb.x, m1_4); m1_5 = fmaf(f1, sb.y, m1_5);
    m1_6 = fmaf(f1, sb.z, m1_6); m1_7 = fmaf(f1, sb.w, m1_7);
    if constexpr (kRead2) {
      if (do_read2) {
        m2_0 = fmaf(f2, sa.x, m2_0); m2_1 = fmaf(f2, sa.y, m2_1);
        m2_2 = fmaf(f2, sa.z, m2_2); m2_3 = fmaf(f2, sa.w, m2_3);
        m2_4 = fmaf(f2, sb.x, m2_4); m2_5 = fmaf(f2, sb.y, m2_5);
        m2_6 = fmaf(f2, sb.z, m2_6); m2_7 = fmaf(f2, sb.w, m2_7);
      }
    }
  }
}

template <bool kRead2>
__device__ __forceinline__ void wide_zero_scale_padding(
    const WideNormParams& p,
    uint32_t bid,
    uint32_t tid,
    uint32_t bdim,
    uint32_t gdim) {
  const uint32_t m_in_tile = p.M & 127u;
  if (m_in_tile == 0u) return;
  const uint32_t tile_base = p.M & ~127u;
  const uint32_t num_groups = p.H >> 5;
  const uint32_t num_g4 = num_groups >> 2;
  const size_t tile_byte_off = static_cast<size_t>(tile_base) * static_cast<size_t>(num_groups);
  // Coalesced F8_128x4 layout: each g4 block is 32 contiguous 16B uint4s (r32 = 0..31),
  // where lane q in {0,1,2,3} of the uint4 corresponds to row = tile_base + q*32 + r32.
  // Adjacent threads hit adjacent r32 inside the same g4 -> 100% coalesced 512B stores!
  const uint32_t total_u4 = num_g4 * 32u;
  const uint32_t gtid = bid * bdim + tid;
  const uint32_t gstride = gdim * bdim;
  const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);
  for (uint32_t idx = gtid; idx < total_u4; idx += gstride) {
    const uint32_t g4 = idx >> 5;
    const uint32_t r32 = idx & 31u;
    const size_t off = tile_byte_off + static_cast<size_t>(g4) * 512u + static_cast<size_t>(r32) * 16u;
    if (r32 >= m_in_tile) {
      if (p.quantize1) {
        *reinterpret_cast<uint4*>(p.scales1 + off) = z4;
      }
      if constexpr (kRead2) {
        if (p.quantize2) {
          *reinterpret_cast<uint4*>(p.scales2 + off) = z4;
        }
      }
    } else {
      if (p.quantize1) {
        uint32_t* s1_u32 = reinterpret_cast<uint32_t*>(p.scales1 + off);
        if (r32 + 32u >= m_in_tile) s1_u32[1] = 0u;
        if (r32 + 64u >= m_in_tile) s1_u32[2] = 0u;
        if (r32 + 96u >= m_in_tile) s1_u32[3] = 0u;
      }
      if constexpr (kRead2) {
        if (p.quantize2) {
          uint32_t* s2_u32 = reinterpret_cast<uint32_t*>(p.scales2 + off);
          if (r32 + 32u >= m_in_tile) s2_u32[1] = 0u;
          if (r32 + 64u >= m_in_tile) s2_u32[2] = 0u;
          if (r32 + 96u >= m_in_tile) s2_u32[3] = 0u;
        }
      }
    }
  }
}

__device__ __forceinline__ void wide_mxfp8_store_vec8(
    uint4 out_bf16_u4,
    uint2* q_row_u2,
    uint8_t* scales,
    uint32_t global_row,
    uint32_t col_u4,
    uint32_t num_groups,
    uint32_t lane,
    bool valid_col) {
  float y0 = 0.0f, y1 = 0.0f, y2 = 0.0f, y3 = 0.0f;
  float y4 = 0.0f, y5 = 0.0f, y6 = 0.0f, y7 = 0.0f;
  if (valid_col) {
    unpack_bf16_u4_to_f32x8(out_bf16_u4, y0, y1, y2, y3, y4, y5, y6, y7);
  }
  float amax = fmaxf(
      fmaxf(fmaxf(fabsf(y0), fabsf(y1)), fmaxf(fabsf(y2), fabsf(y3))),
      fmaxf(fmaxf(fabsf(y4), fabsf(y5)), fmaxf(fabsf(y6), fabsf(y7))));
  // 4 consecutive lanes = 32 contiguous elements = 1 MXFP8 group!
  amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2u, 4));
  amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1u, 4));

  const float scaled = __fmul_rn(amax, 1.0f / 448.0f);
  const uint32_t bits = __float_as_uint(scaled);
  const uint32_t exponent = (bits >> 23) & 0xFFu;
  const uint32_t mantissa = bits & 0x7FFFFFu;
  const uint32_t round_up =
      ((mantissa != 0u) && ((exponent != 0u) || (mantissa > 0x400000u))) ? 1u : 0u;
  uint32_t e8m0 = exponent + round_up;
  if (e8m0 > 254u) e8m0 = 254u;
  const float inv_scale =
      (e8m0 == 0u) ? 0.0f : __uint_as_float((254u - e8m0) << 23);

  if (valid_col) {
    auto clamp_q = [inv_scale](float y) -> float {
      return fmaxf(fminf(__fmul_rn(y, inv_scale), 448.0f), -448.0f);
    };
    const uint16_t p0 = f32x2_to_e4m3x2_rn(clamp_q(y0), clamp_q(y1));
    const uint16_t p1 = f32x2_to_e4m3x2_rn(clamp_q(y2), clamp_q(y3));
    const uint16_t p2 = f32x2_to_e4m3x2_rn(clamp_q(y4), clamp_q(y5));
    const uint16_t p3 = f32x2_to_e4m3x2_rn(clamp_q(y6), clamp_q(y7));
    uint2 q_val;
    q_val.x = static_cast<uint32_t>(p0) | (static_cast<uint32_t>(p1) << 16);
    q_val.y = static_cast<uint32_t>(p2) | (static_cast<uint32_t>(p3) << 16);
    q_row_u2[col_u4] = q_val;
  }

  // Pack 4 consecutive group scales (g=4k..4k+3) via warp shuffle into 1 aligned uint32_t store.
  const uint32_t e1 = __shfl_down_sync(0xFFFFFFFFu, e8m0, 4u);
  const uint32_t e2 = __shfl_down_sync(0xFFFFFFFFu, e8m0, 8u);
  const uint32_t e3 = __shfl_down_sync(0xFFFFFFFFu, e8m0, 12u);
  if ((lane & 15u) == 0u && valid_col) {
    const uint32_t g4 = col_u4 >> 4;
    const uint32_t packed_sf =
        (e8m0 & 0xFFu) | ((e1 & 0xFFu) << 8) | ((e2 & 0xFFu) << 16) | ((e3 & 0xFFu) << 24);
    const size_t sf_base =
        static_cast<size_t>(g4) * 512u +
        static_cast<size_t>(global_row & 31u) * 16u +
        static_cast<size_t>((global_row & 127u) >> 5) * 4u +
        static_cast<size_t>(global_row >> 7) * 128u * static_cast<size_t>(num_groups);
    *reinterpret_cast<uint32_t*>(scales + sf_base) = packed_sf;
  }
}

// Fused single-pass dual-read RMSNorm + optional MXFP8 quant:
// Reduces BOTH mix1 (lanes 0..15) and mix2 (lanes 16..31) in ONE single pair of barriers!
// s_reduce requires 34 floats: [0..15]=ss1 warps, [16..31]=ss2 warps, [32]=inv_rms1, [33]=inv_rms2.
// Optional cta_done_ptr/call_epoch_ptr allows retiring SM IPC call_epoch right after barrier 2
// (once all IPC reads are complete) in parallel with output stores, avoiding an extra exit barrier!
template <bool kRead2, bool kAnyQuant>
__device__ __forceinline__ void wide_rms_norm_store_dual_single_pass(
    float m1_0, float m1_1, float m1_2, float m1_3,
    float m1_4, float m1_5, float m1_6, float m1_7,
    float m2_0, float m2_1, float m2_2, float m2_3,
    float m2_4, float m2_5, float m2_6, float m2_7,
    const WideNormParams& p,
    float* __restrict__ s_reduce,
    uint32_t global_row,
    uint32_t tid,
    uint32_t bdim,
    uint32_t gdim,
    bool do_retire_epoch,
    uint32_t* __restrict__ cta_done_ptr,
    uint64_t* __restrict__ call_epoch_ptr,
    uint64_t retire_epoch) {
  const uint32_t lane = tid & 31u;
  const uint32_t warp_id = tid >> 5;
  const uint32_t num_warps = bdim >> 5;

  // Exact match to wide_residual.py line 71: x = mix.to(w.dtype).to(tl.float32)
  const uint4 x1_bf16 = pack_f32x8_to_bf16_u4(m1_0, m1_1, m1_2, m1_3, m1_4, m1_5, m1_6, m1_7);
  float x1_0, x1_1, x1_2, x1_3, x1_4, x1_5, x1_6, x1_7;
  unpack_bf16_u4_to_f32x8(x1_bf16, x1_0, x1_1, x1_2, x1_3, x1_4, x1_5, x1_6, x1_7);

  float ss1 = __fadd_rn(
      __fadd_rn(__fadd_rn(__fmul_rn(x1_0, x1_0), __fmul_rn(x1_1, x1_1)),
                __fadd_rn(__fmul_rn(x1_2, x1_2), __fmul_rn(x1_3, x1_3))),
      __fadd_rn(__fadd_rn(__fmul_rn(x1_4, x1_4), __fmul_rn(x1_5, x1_5)),
                __fadd_rn(__fmul_rn(x1_6, x1_6), __fmul_rn(x1_7, x1_7))));
#pragma unroll
  for (int mask = 16; mask > 0; mask >>= 1) {
    ss1 = __fadd_rn(ss1, __shfl_xor_sync(0xFFFFFFFFu, ss1, mask));
  }
  if (lane == 0u) {
    s_reduce[warp_id] = ss1;
  }

  uint4 x2_bf16{};
  if constexpr (kRead2) {
    x2_bf16 = pack_f32x8_to_bf16_u4(m2_0, m2_1, m2_2, m2_3, m2_4, m2_5, m2_6, m2_7);
    float x2_0, x2_1, x2_2, x2_3, x2_4, x2_5, x2_6, x2_7;
    unpack_bf16_u4_to_f32x8(x2_bf16, x2_0, x2_1, x2_2, x2_3, x2_4, x2_5, x2_6, x2_7);
    float ss2 = __fadd_rn(
        __fadd_rn(__fadd_rn(__fmul_rn(x2_0, x2_0), __fmul_rn(x2_1, x2_1)),
                  __fadd_rn(__fmul_rn(x2_2, x2_2), __fmul_rn(x2_3, x2_3))),
        __fadd_rn(__fadd_rn(__fmul_rn(x2_4, x2_4), __fmul_rn(x2_5, x2_5)),
                  __fadd_rn(__fmul_rn(x2_6, x2_6), __fmul_rn(x2_7, x2_7))));
#pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) {
      ss2 = __fadd_rn(ss2, __shfl_xor_sync(0xFFFFFFFFu, ss2, mask));
    }
    if (lane == 0u) {
      s_reduce[16u + warp_id] = ss2;
    }
  }

  // Overlap L2-resident weight load(s) with block reduction barriers!
  const uint4 w1_u4 = reinterpret_cast<const uint4*>(p.weight1)[tid];
  uint4 w2_u4{};
  if constexpr (kRead2) {
    w2_u4 = reinterpret_cast<const uint4*>(p.weight2)[tid];
  }

  __syncthreads();

  if (warp_id == 0u) {
    if constexpr (kRead2) {
      // Lanes 0..15 reduce mix1, lanes 16..31 reduce mix2 in parallel!
      const uint32_t half_lane = lane & 15u;
      const uint32_t base_off = (lane >= 16u) ? 16u : 0u;
      float v = (half_lane < num_warps) ? s_reduce[base_off + half_lane] : 0.0f;
#pragma unroll
      for (int mask = 8; mask > 0; mask >>= 1) {
        v = __fadd_rn(v, __shfl_xor_sync(0xFFFFFFFFu, v, mask, 16));
      }
      if (lane == 0u) {
        s_reduce[32u] = rsqrtf(__fadd_rn(__fdiv_rn(v, static_cast<float>(p.H)), p.eps1));
      } else if (lane == 16u) {
        s_reduce[33u] = rsqrtf(__fadd_rn(__fdiv_rn(v, static_cast<float>(p.H)), p.eps2));
      }
    } else {
      float v = (lane < num_warps) ? s_reduce[lane] : 0.0f;
#pragma unroll
      for (int mask = 8; mask > 0; mask >>= 1) {
        v = __fadd_rn(v, __shfl_xor_sync(0xFFFFFFFFu, v, mask));
      }
      if (lane == 0u) {
        s_reduce[32u] = rsqrtf(__fadd_rn(__fdiv_rn(v, static_cast<float>(p.H)), p.eps1));
      }
    }
  }

  __syncthreads();

  // All IPC slot/epoch reads finished prior to the reduction barriers; retire call_epoch
  // in parallel with output stores (no extra exit __syncthreads() or __threadfence()!).
  if (do_retire_epoch && tid == 0u) {
    const unsigned int prev = atomicAdd(cta_done_ptr, 1u);
    if (prev == gdim - 1u) {
      st_cg_u32(cta_done_ptr, 0u);
      st_cg_u64(call_epoch_ptr, retire_epoch);
      __threadfence();
    }
  }

  const float inv_rms1 = s_reduce[32u];
  const size_t q_row_off = static_cast<size_t>(global_row) * static_cast<size_t>(bdim);
  {
    float w0, w1, w2, w3, w4, w5, w6, w7;
    unpack_bf16_u4_to_f32x8(w1_u4, w0, w1, w2, w3, w4, w5, w6, w7);
    const uint4 out1_val = pack_f32x8_to_bf16_u4(
        __fmul_rn(__fmul_rn(x1_0, inv_rms1), w0),
        __fmul_rn(__fmul_rn(x1_1, inv_rms1), w1),
        __fmul_rn(__fmul_rn(x1_2, inv_rms1), w2),
        __fmul_rn(__fmul_rn(x1_3, inv_rms1), w3),
        __fmul_rn(__fmul_rn(x1_4, inv_rms1), w4),
        __fmul_rn(__fmul_rn(x1_5, inv_rms1), w5),
        __fmul_rn(__fmul_rn(x1_6, inv_rms1), w6),
        __fmul_rn(__fmul_rn(x1_7, inv_rms1), w7));
    if (p.store_normed1) {
      reinterpret_cast<uint4*>(p.out1)
          [static_cast<size_t>(global_row) * p.out1_row_stride_u4 + tid] = out1_val;
    }
    if constexpr (kAnyQuant) {
      if (p.quantize1) {
        wide_mxfp8_store_vec8(
            out1_val,
            reinterpret_cast<uint2*>(p.q1) + q_row_off,
            p.scales1,
            global_row,
            tid,
            p.H >> 5,
            lane,
            true);
      }
    }
  }

  if constexpr (kRead2) {
    const float inv_rms2 = s_reduce[33u];
    float x2_0, x2_1, x2_2, x2_3, x2_4, x2_5, x2_6, x2_7;
    float w0, w1, w2, w3, w4, w5, w6, w7;
    unpack_bf16_u4_to_f32x8(x2_bf16, x2_0, x2_1, x2_2, x2_3, x2_4, x2_5, x2_6, x2_7);
    unpack_bf16_u4_to_f32x8(w2_u4, w0, w1, w2, w3, w4, w5, w6, w7);
    const uint4 out2_val = pack_f32x8_to_bf16_u4(
        __fmul_rn(__fmul_rn(x2_0, inv_rms2), w0),
        __fmul_rn(__fmul_rn(x2_1, inv_rms2), w1),
        __fmul_rn(__fmul_rn(x2_2, inv_rms2), w2),
        __fmul_rn(__fmul_rn(x2_3, inv_rms2), w3),
        __fmul_rn(__fmul_rn(x2_4, inv_rms2), w4),
        __fmul_rn(__fmul_rn(x2_5, inv_rms2), w5),
        __fmul_rn(__fmul_rn(x2_6, inv_rms2), w6),
        __fmul_rn(__fmul_rn(x2_7, inv_rms2), w7));
    if (p.store_normed2) {
      reinterpret_cast<uint4*>(p.out2)
          [static_cast<size_t>(global_row) * p.out2_row_stride_u4 + tid] = out2_val;
    }
    if constexpr (kAnyQuant) {
      if (p.quantize2) {
        wide_mxfp8_store_vec8(
            out2_val,
            reinterpret_cast<uint2*>(p.q2) + q_row_off,
            p.scales2,
            global_row,
            tid,
            p.H >> 5,
            lane,
            true);
      }
    }
  }
}

// Helper for general multi-pass RMSNorm pass 2 from BF16 SMEM s_mix_u4[H/8].
template <bool kAnyQuant>
__device__ __forceinline__ void wide_rms_norm_store_from_smem(
    const uint4* __restrict__ s_mix_u4,
    const uint4* __restrict__ weight_u4,
    uint4* __restrict__ out_row_u4,
    uint2* __restrict__ q_row_u2,
    uint8_t* __restrict__ scales,
    float* __restrict__ s_reduce,
    float local_ss,
    uint32_t global_row,
    uint32_t H,
    uint32_t h_u4,
    float eps,
    bool store_normed,
    bool quantize,
    uint32_t tid,
    uint32_t bdim) {
  float ss = local_ss;
#pragma unroll
  for (int mask = 16; mask > 0; mask >>= 1) {
    ss = __fadd_rn(ss, __shfl_xor_sync(0xFFFFFFFFu, ss, mask));
  }
  const uint32_t lane = tid & 31u;
  const uint32_t warp_id = tid >> 5;
  const uint32_t num_warps = bdim >> 5;
  if (lane == 0u) {
    s_reduce[warp_id] = ss;
  }
  __syncthreads();
  if (warp_id == 0u) {
    float v = (lane < num_warps) ? s_reduce[lane] : 0.0f;
#pragma unroll
    for (int mask = 8; mask > 0; mask >>= 1) {
      v = __fadd_rn(v, __shfl_xor_sync(0xFFFFFFFFu, v, mask));
    }
    if (lane == 0u) {
      const float var = __fdiv_rn(v, static_cast<float>(H));
      s_reduce[16] = rsqrtf(__fadd_rn(var, eps));
    }
  }
  __syncthreads();
  const float inv_rms = s_reduce[16];
  const uint32_t num_groups = H >> 5;

  for (uint32_t base = 0u; base < h_u4; base += bdim) {
    const uint32_t col_u4 = base + tid;
    const bool valid = (col_u4 < h_u4);
    uint4 out_u4_val{};
    if (valid) {
      float x0, x1, x2, x3, x4, x5, x6, x7;
      float w0, w1, w2, w3, w4, w5, w6, w7;
      unpack_bf16_u4_to_f32x8(s_mix_u4[col_u4], x0, x1, x2, x3, x4, x5, x6, x7);
      unpack_bf16_u4_to_f32x8(weight_u4[col_u4], w0, w1, w2, w3, w4, w5, w6, w7);
      out_u4_val = pack_f32x8_to_bf16_u4(
          __fmul_rn(__fmul_rn(x0, inv_rms), w0),
          __fmul_rn(__fmul_rn(x1, inv_rms), w1),
          __fmul_rn(__fmul_rn(x2, inv_rms), w2),
          __fmul_rn(__fmul_rn(x3, inv_rms), w3),
          __fmul_rn(__fmul_rn(x4, inv_rms), w4),
          __fmul_rn(__fmul_rn(x5, inv_rms), w5),
          __fmul_rn(__fmul_rn(x6, inv_rms), w6),
          __fmul_rn(__fmul_rn(x7, inv_rms), w7));
      if (store_normed) {
        out_row_u4[col_u4] = out_u4_val;
      }
    }
    if constexpr (kAnyQuant) {
      if (quantize) {
        wide_mxfp8_store_vec8(
            out_u4_val, q_row_u2, scales, global_row, col_u4, num_groups, lane, valid);
      }
    }
  }
}

// ---- Kernel B1: 1-Shot Decode Fast Path (H % 256 == 0, H <= 4096, NUM_STREAMS in {3, 4}) ----
// Supports both BF16 streams (kStreamsBf16=true, 1x uint4/thread -> 2x less HBM traffic) and
// FP32 streams (kStreamsBf16=false, 2x float4/thread).
// blockDim.x = H / 8 (384 threads for H = 3072), only 4 CTA barriers total for M <= gdim:
//   Phase 1: Broadcast-load call_epoch (no barrier), push update row(s) via st.global.wt.v4.u32,
//            BARRIER 1, release per-CTA flag.
//   Phase 2: OVERLAPPED WITH PCIe WIRE LATENCY — Warp 1 computes parallel logit sigmoids,
//            non-blocking 1-inst/thread L1 prefetch of streams[0..kNumStreams-1] & extra_update (0 extra regs,
//            0 stall on tid==0!), coalesced 16B scale-pad zeroing.
//   Phase 3: tid==0 acquires peer flag + BARRIER 2 + ld.global.cv.v4.u32 + IEEE BF16 __hadd2 +
//            stream-by-stream write/store + fused dual-read RMSNorm (BARRIERS 3 & 4) + epoch retire.
template <bool kStreamsBf16, bool kRead2, bool kAnyQuant, bool kUsePdl, int kNumStreams = 4,
          bool kPreStagedPeer = false>
__global__ __launch_bounds__(512, 1) void tp2_ar_wide_norm_1shot_fast_kernel(
    WideNormParams p,
    uint4* __restrict__ local_buf,
    uint4* __restrict__ peer_buf,
    uint8_t* __restrict__ local_flags,
    uint8_t* __restrict__ peer_flags,
    uint64_t* __restrict__ call_epoch_ptr,
    uint32_t* __restrict__ cta_done_ptr,
    uint32_t slot_stride_packs) {
  const uint32_t bid = static_cast<uint32_t>(blockIdx.x);
  const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
  const uint32_t bdim = static_cast<uint32_t>(blockDim.x);  // == H / 8
  const uint32_t gdim = static_cast<uint32_t>(gridDim.x);
  const uint32_t h_u4 = bdim;
  const uint32_t h_f4 = h_u4 * 2u;

  // When kPreStagedPeer == true, caller passes local_pre_staged_epoch() via local_flags.
  uint64_t* const local_flag = kPreStagedPeer
      ? reinterpret_cast<uint64_t*>(local_flags)
      : flag_ptr_for_cta(local_flags, static_cast<int>(bid));
  uint64_t* const peer_flag = kPreStagedPeer
      ? nullptr
      : flag_ptr_for_cta(peer_flags, static_cast<int>(bid));

  __shared__ float s_w[4];
  __shared__ float s_r[4];
  __shared__ float s_f1[4];
  __shared__ float s_f2[4];
  __shared__ float s_reduce[34];

#if __CUDA_ARCH__ >= 900
  if constexpr (kUsePdl) {
    asm volatile("griddepcontrol.wait;");
  }
#endif

  // ---- Phase 1: Immediate PCIe push of update row(s) + release CTA flag (0 pre-push barriers!) ----
  // When kPreStagedPeer == true, producer epilogue already pushed peer_buf[slot(e)],
  // updated call_epoch = e, and released peer_pre_staged_epoch = e: skip push & barrier 1!
  const uint64_t e = kPreStagedPeer
      ? ld_cg_u64(call_epoch_ptr)
      : (ld_cg_u64(call_epoch_ptr) + 1ull);
  const size_t slot_off =
      (e & 1ull) ? static_cast<size_t>(slot_stride_packs) : static_cast<size_t>(0);
  const uint4* upd_all = reinterpret_cast<const uint4*>(p.update);

  const size_t row0_pack_off = static_cast<size_t>(bid) * static_cast<size_t>(h_u4);
  uint4 local_u0{};
  if constexpr (!kPreStagedPeer) {
    local_u0 = upd_all[row0_pack_off + tid];
    st_wt_u4(peer_buf + slot_off + row0_pack_off + tid, local_u0);
    for (uint32_t row = bid + gdim; row < p.M; row += gdim) {
      const size_t r_off = static_cast<size_t>(row) * static_cast<size_t>(h_u4);
      st_wt_u4(peer_buf + slot_off + r_off + tid, upd_all[r_off + tid]);
    }
    __syncthreads();
    if (tid == 0u) {
      st_rel_sys_u64(peer_flag, e);
    }
  }

  // ---- Phase 2 (OVERLAPPED WITH PCIe WIRE LATENCY): Warp-1 sigmoids + L1 prefetch + pad zero ----
  // Keep Warp 0 (tid == 0) completely free to poll local_flag immediately!
  const uint32_t sig_base = (bdim >= 64u) ? 32u : 0u;
  if (tid >= sig_base && tid < sig_base + 16u) {
    const uint32_t idx = tid - sig_base;
    const uint32_t s = idx & 3u;
    const uint32_t kind = idx >> 2;
    if (s < static_cast<uint32_t>(kNumStreams)) {
      if (kind == 0u) {
        s_w[s] = __fmul_rn(wide_sigmoid_rn(p.write_logit[s]), 2.0f);
      } else if (kind == 1u) {
        s_r[s] = fmaf(wide_sigmoid_rn(-p.retention_logit[s]), -p.max_forget, 1.0f);
      } else if (kind == 2u) {
        s_f1[s] = wide_read_factor<kStreamsBf16>(p.read_logit1[s]);
      } else if constexpr (kRead2) {
        s_f2[s] = wide_read_factor<kStreamsBf16>(p.read_logit2[s]);
      }
    }
  }

  if (tid != 0u) {
    if constexpr (kStreamsBf16) {
      // 1 non-blocking L1 prefetch per thread covers all kNumStreams BF16 streams (128B lines)
      // plus extra_update with zero duplicate cache-line prefetches and 0 extra regs!
      const uint4* st_row0 =
          reinterpret_cast<const uint4*>(p.streams) +
          static_cast<size_t>(bid) * p.streams_row_stride_vec;
      const uint32_t lane8 = tid & 7u;
      const uint32_t pf_c = tid & ~7u;
      if (lane8 < static_cast<uint32_t>(kNumStreams)) {
        prefetch_l1(st_row0 + static_cast<size_t>(lane8) * h_u4 + pf_c);
      } else if (tid == 4u) {
        prefetch_l1(st_row0);  // stream 0 cache line 0 skipped by tid == 0
      } else if (p.extra_update != nullptr && lane8 == 7u) {
        prefetch_l1(reinterpret_cast<const uint4*>(p.extra_update) +
                    static_cast<size_t>(bid) * p.extra_row_stride_u4 + pf_c);
      }
    } else {
      // 1 non-blocking L1 prefetch per thread covers all kNumStreams FP32 streams (128B lines, 0 regs)!
      const float4* st_row0 =
          reinterpret_cast<const float4*>(p.streams) +
          static_cast<size_t>(bid) * p.streams_row_stride_vec;
      const uint32_t pf_s = tid & 3u;
      const uint32_t pf_c = (tid & ~3u) * 2u;
      if (pf_s < static_cast<uint32_t>(kNumStreams)) {
        prefetch_l1(st_row0 + pf_s * h_f4 + pf_c);
      }
      if (tid == 4u) {
        prefetch_l1(st_row0);  // stream 0 cache line 0 skipped by tid == 0
      }
      if (p.extra_update != nullptr && (tid & 7u) == 1u) {
        prefetch_l1(reinterpret_cast<const uint4*>(p.extra_update) +
                    static_cast<size_t>(bid) * p.extra_row_stride_u4 + (tid & ~7u));
      }
    }
  }

  if constexpr (kAnyQuant) {
    if (tid >= 32u || bdim < 64u) {
      const uint32_t eff_bdim = (bdim >= 64u) ? (bdim - 32u) : bdim;
      const uint32_t eff_tid = (bdim >= 64u) ? (tid - 32u) : tid;
      wide_zero_scale_padding<kRead2>(p, bid, eff_tid, eff_bdim, gdim);
    }
  }

  if constexpr (kPreStagedPeer) {
    if (tid != 0u) {
      local_u0 = upd_all[row0_pack_off + tid];
    }
  }

  // ---- Phase 3: Acquire peer flag + exact BF16 reduce + WideNorm (+ MXFP8) ----
  if (tid == 0u) {
    while (ld_acq_sys_u64(local_flag) < e) {
    }
    if constexpr (kPreStagedPeer) {
      local_u0 = upd_all[row0_pack_off + 0u];
    }
  }
  __syncthreads();

  const size_t nst_h_vec =
      static_cast<size_t>(kNumStreams) * static_cast<size_t>(kStreamsBf16 ? h_u4 : h_f4);
  for (uint32_t row = bid; row < p.M; row += gdim) {
    const size_t row_pack_off = static_cast<size_t>(row) * static_cast<size_t>(h_u4);
    const uint4 local_u = (row == bid) ? local_u0 : upd_all[row_pack_off + tid];
    const uint4 peer_u = ld_cv_u4(local_buf + slot_off + row_pack_off + tid);
    const uint4 red_u = add_bf16_u4(local_u, peer_u);

    float u0, u1, u2, u3, u4, u5, u6, u7;
    unpack_bf16_u4_to_f32x8(red_u, u0, u1, u2, u3, u4, u5, u6, u7);
    if (p.extra_update != nullptr) {
      const uint4 extra_u = reinterpret_cast<const uint4*>(p.extra_update)
          [static_cast<size_t>(row) * p.extra_row_stride_u4 + tid];
      float e0, e1, e2, e3, e4, e5, e6, e7;
      unpack_bf16_u4_to_f32x8(extra_u, e0, e1, e2, e3, e4, e5, e6, e7);
      u0 = __fadd_rn(u0, e0); u1 = __fadd_rn(u1, e1);
      u2 = __fadd_rn(u2, e2); u3 = __fadd_rn(u3, e3);
      u4 = __fadd_rn(u4, e4); u5 = __fadd_rn(u5, e5);
      u6 = __fadd_rn(u6, e6); u7 = __fadd_rn(u7, e7);
    }

    const void* st_row_ptr =
        reinterpret_cast<const uint4*>(p.streams) +
        static_cast<size_t>(row) * p.streams_row_stride_vec;
    void* nst_row_ptr =
        reinterpret_cast<uint4*>(p.new_streams) + static_cast<size_t>(row) * nst_h_vec;

    float m1_0 = 0.0f, m1_1 = 0.0f, m1_2 = 0.0f, m1_3 = 0.0f;
    float m1_4 = 0.0f, m1_5 = 0.0f, m1_6 = 0.0f, m1_7 = 0.0f;
    float m2_0 = 0.0f, m2_1 = 0.0f, m2_2 = 0.0f, m2_3 = 0.0f;
    float m2_4 = 0.0f, m2_5 = 0.0f, m2_6 = 0.0f, m2_7 = 0.0f;

#pragma unroll
    for (uint32_t s = 0u; s < static_cast<uint32_t>(kNumStreams); ++s) {
      wide_stream_update_mix_vec8<kStreamsBf16, kRead2>(
          st_row_ptr, nst_row_ptr, s, tid, h_u4,
          s_w[s], s_r[s], s_f1[s], kRead2 ? s_f2[s] : 0.0f,
          kRead2,
          u0, u1, u2, u3, u4, u5, u6, u7,
          m1_0, m1_1, m1_2, m1_3, m1_4, m1_5, m1_6, m1_7,
          m2_0, m2_1, m2_2, m2_3, m2_4, m2_5, m2_6, m2_7);
    }

    const bool is_last_row = !kPreStagedPeer && (row + gdim >= p.M);
    wide_rms_norm_store_dual_single_pass<kRead2, kAnyQuant>(
        m1_0, m1_1, m1_2, m1_3, m1_4, m1_5, m1_6, m1_7,
        m2_0, m2_1, m2_2, m2_3, m2_4, m2_5, m2_6, m2_7,
        p,
        s_reduce,
        row,
        tid,
        bdim,
        gdim,
        is_last_row,
        cta_done_ptr,
        call_epoch_ptr,
        e);
  }

#if __CUDA_ARCH__ >= 900
  if constexpr (kUsePdl) {
    asm volatile("griddepcontrol.launch_dependents;");
  }
#endif
}

// ---- Kernel B2: General SM PCIe-IPC Fused AllReduce + WideNorm (arbitrary M, H%32==0, S<=8) ----
template <bool kStreamsBf16, bool kUsePdl, bool kPreStagedPeer = false>
__global__ __launch_bounds__(256, 2) void tp2_ar_wide_norm_sm_general_kernel(
    WideNormParams p,
    uint4* __restrict__ local_buf,
    uint4* __restrict__ peer_buf,
    uint8_t* __restrict__ local_flags,
    uint8_t* __restrict__ peer_flags,
    uint64_t* __restrict__ call_epoch_ptr,
    uint32_t* __restrict__ cta_done_ptr,
    uint32_t slot_stride_packs,
    uint32_t row_offset,
    uint32_t chunk_rows,
    bool is_last_chunk) {
  extern __shared__ uint4 s_dyn[];
  const uint32_t bid = static_cast<uint32_t>(blockIdx.x);
  const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
  const uint32_t bdim = static_cast<uint32_t>(blockDim.x);  // 256
  const uint32_t gdim = static_cast<uint32_t>(gridDim.x);
  const uint32_t h_u4 = p.H >> 3;
  const uint32_t h_f4 = p.H >> 2;
  const uint32_t nst = p.num_streams;
  const bool read2 = (p.read_logit2 != nullptr);

  uint4* const s_mix1_u4 = s_dyn;
  uint4* const s_mix2_u4 = s_dyn + h_u4;

  // When kPreStagedPeer == true, caller passes local_pre_staged_epoch() via local_flags.
  uint64_t* const local_flag = kPreStagedPeer
      ? reinterpret_cast<uint64_t*>(local_flags)
      : flag_ptr_for_cta(local_flags, static_cast<int>(bid));
  uint64_t* const peer_flag = kPreStagedPeer
      ? nullptr
      : flag_ptr_for_cta(peer_flags, static_cast<int>(bid));

  __shared__ uint64_t s_epoch;
  __shared__ float s_w[8];
  __shared__ float s_r[8];
  __shared__ float s_f1[8];
  __shared__ float s_f2[8];
  __shared__ float s_reduce[17];

  if (tid < nst) {
    s_w[tid] = __fmul_rn(wide_sigmoid_rn(p.write_logit[tid]), 2.0f);
    s_r[tid] = fmaf(wide_sigmoid_rn(-p.retention_logit[tid]), -p.max_forget, 1.0f);
    s_f1[tid] = wide_read_factor<kStreamsBf16>(p.read_logit1[tid]);
    if (read2) {
      s_f2[tid] = wide_read_factor<kStreamsBf16>(p.read_logit2[tid]);
    }
  }

#if __CUDA_ARCH__ >= 900
  if constexpr (kUsePdl) {
    asm volatile("griddepcontrol.wait;");
  }
#endif

  if (tid == 0u) {
    s_epoch = kPreStagedPeer
        ? ld_cg_u64(call_epoch_ptr)
        : (ld_cg_u64(call_epoch_ptr) + 1ull);
  }
  __syncthreads();

  const uint64_t e = s_epoch;
  const size_t slot_off =
      (e & 1ull) ? static_cast<size_t>(slot_stride_packs) : static_cast<size_t>(0);

  // Phase 1: Push all rows owned by this CTA (skipped when pre-staged in producer epilogue).
  const uint4* upd_all = reinterpret_cast<const uint4*>(p.update);
  if constexpr (!kPreStagedPeer) {
    for (uint32_t lr = bid; lr < chunk_rows; lr += gdim) {
      const uint32_t gr = row_offset + lr;
      const uint4* src_row = upd_all + static_cast<size_t>(gr) * h_u4;
      uint4* dst_row = peer_buf + slot_off + static_cast<size_t>(lr) * h_u4;
      for (uint32_t c = tid; c < h_u4; c += bdim) {
        st_wt_u4(dst_row + c, src_row[c]);
      }
    }
    __syncthreads();
    if (tid == 0u) {
      st_rel_sys_u64(peer_flag, e);
    }
  }

  // Phase 2: Zero trailing scale padding rows while peer push is in flight.
  if (is_last_chunk && (p.quantize1 || (read2 && p.quantize2))) {
    wide_zero_scale_padding<true>(p, bid, tid, bdim, gdim);
  }

  // Phase 3: Acquire peer flag + row-by-row WideNorm (+ MXFP8).
  if (tid == 0u) {
    while (ld_acq_sys_u64(local_flag) < e) {
    }
  }
  __syncthreads();

  const size_t nst_h_vec =
      static_cast<size_t>(nst) * static_cast<size_t>(kStreamsBf16 ? h_u4 : h_f4);
  for (uint32_t lr = bid; lr < chunk_rows; lr += gdim) {
    const uint32_t gr = row_offset + lr;
    const uint4* loc_row = upd_all + static_cast<size_t>(gr) * h_u4;
    const uint4* peer_row = local_buf + slot_off + static_cast<size_t>(lr) * h_u4;
    const uint4* ext_row =
        (p.extra_update != nullptr)
            ? reinterpret_cast<const uint4*>(p.extra_update) +
                  static_cast<size_t>(gr) * p.extra_row_stride_u4
            : nullptr;
    const void* st_row_ptr =
        reinterpret_cast<const uint4*>(p.streams) +
        static_cast<size_t>(gr) * p.streams_row_stride_vec;
    void* nst_row_ptr =
        reinterpret_cast<uint4*>(p.new_streams) + static_cast<size_t>(gr) * nst_h_vec;

    float ss1 = 0.0f;
    float ss2 = 0.0f;
    for (uint32_t c = tid; c < h_u4; c += bdim) {
      const uint4 red_u = add_bf16_u4(loc_row[c], ld_cv_u4(peer_row + c));
      float u0, u1, u2, u3, u4, u5, u6, u7;
      unpack_bf16_u4_to_f32x8(red_u, u0, u1, u2, u3, u4, u5, u6, u7);
      if (ext_row != nullptr) {
        float e0, e1, e2, e3, e4, e5, e6, e7;
        unpack_bf16_u4_to_f32x8(ext_row[c], e0, e1, e2, e3, e4, e5, e6, e7);
        u0 = __fadd_rn(u0, e0); u1 = __fadd_rn(u1, e1);
        u2 = __fadd_rn(u2, e2); u3 = __fadd_rn(u3, e3);
        u4 = __fadd_rn(u4, e4); u5 = __fadd_rn(u5, e5);
        u6 = __fadd_rn(u6, e6); u7 = __fadd_rn(u7, e7);
      }

      float m1_0 = 0.0f, m1_1 = 0.0f, m1_2 = 0.0f, m1_3 = 0.0f;
      float m1_4 = 0.0f, m1_5 = 0.0f, m1_6 = 0.0f, m1_7 = 0.0f;
      float m2_0 = 0.0f, m2_1 = 0.0f, m2_2 = 0.0f, m2_3 = 0.0f;
      float m2_4 = 0.0f, m2_5 = 0.0f, m2_6 = 0.0f, m2_7 = 0.0f;
      for (uint32_t s = 0u; s < nst; ++s) {
        wide_stream_update_mix_vec8<kStreamsBf16, true>(
            st_row_ptr, nst_row_ptr, s, c, h_u4,
            s_w[s], s_r[s], s_f1[s], read2 ? s_f2[s] : 0.0f,
            read2,
            u0, u1, u2, u3, u4, u5, u6, u7,
            m1_0, m1_1, m1_2, m1_3, m1_4, m1_5, m1_6, m1_7,
            m2_0, m2_1, m2_2, m2_3, m2_4, m2_5, m2_6, m2_7);
      }

      const uint4 x1_bf16 = pack_f32x8_to_bf16_u4(
          m1_0, m1_1, m1_2, m1_3, m1_4, m1_5, m1_6, m1_7);
      s_mix1_u4[c] = x1_bf16;
      float x0, x1, x2, x3, x4, x5, x6, x7;
      unpack_bf16_u4_to_f32x8(x1_bf16, x0, x1, x2, x3, x4, x5, x6, x7);
      ss1 = __fadd_rn(
          ss1,
          __fadd_rn(
              __fadd_rn(__fadd_rn(__fmul_rn(x0, x0), __fmul_rn(x1, x1)),
                        __fadd_rn(__fmul_rn(x2, x2), __fmul_rn(x3, x3))),
              __fadd_rn(__fadd_rn(__fmul_rn(x4, x4), __fmul_rn(x5, x5)),
                        __fadd_rn(__fmul_rn(x6, x6), __fmul_rn(x7, x7)))));
      if (read2) {
        const uint4 x2_bf16 = pack_f32x8_to_bf16_u4(
            m2_0, m2_1, m2_2, m2_3, m2_4, m2_5, m2_6, m2_7);
        s_mix2_u4[c] = x2_bf16;
        unpack_bf16_u4_to_f32x8(x2_bf16, x0, x1, x2, x3, x4, x5, x6, x7);
        ss2 = __fadd_rn(
            ss2,
            __fadd_rn(
                __fadd_rn(__fadd_rn(__fmul_rn(x0, x0), __fmul_rn(x1, x1)),
                          __fadd_rn(__fmul_rn(x2, x2), __fmul_rn(x3, x3))),
                __fadd_rn(__fadd_rn(__fmul_rn(x4, x4), __fmul_rn(x5, x5)),
                          __fadd_rn(__fmul_rn(x6, x6), __fmul_rn(x7, x7)))));
      }
    }

    const size_t q_row_off = static_cast<size_t>(gr) * h_u4;
    wide_rms_norm_store_from_smem<true>(
        s_mix1_u4,
        reinterpret_cast<const uint4*>(p.weight1),
        p.store_normed1
            ? reinterpret_cast<uint4*>(p.out1) + static_cast<size_t>(gr) * p.out1_row_stride_u4
            : nullptr,
        p.quantize1 ? reinterpret_cast<uint2*>(p.q1) + q_row_off : nullptr,
        p.scales1,
        s_reduce,
        ss1,
        gr,
        p.H,
        h_u4,
        p.eps1,
        p.store_normed1 != 0u,
        p.quantize1 != 0u,
        tid,
        bdim);

    if (read2) {
      wide_rms_norm_store_from_smem<true>(
          s_mix2_u4,
          reinterpret_cast<const uint4*>(p.weight2),
          p.store_normed2
              ? reinterpret_cast<uint4*>(p.out2) + static_cast<size_t>(gr) * p.out2_row_stride_u4
              : nullptr,
          p.quantize2 ? reinterpret_cast<uint2*>(p.q2) + q_row_off : nullptr,
          p.scales2,
          s_reduce,
          ss2,
          gr,
          p.H,
          h_u4,
          p.eps2,
          p.store_normed2 != 0u,
          p.quantize2 != 0u,
          tid,
          bdim);
    }
    __syncthreads();
  }

  if constexpr (!kPreStagedPeer) {
    __syncthreads();
    if (tid == 0u) {
      __threadfence();
      const unsigned int prev = atomicAdd(cta_done_ptr, 1u);
      if (prev == gdim - 1u) {
        st_cg_u32(cta_done_ptr, 0u);
        st_cg_u64(call_epoch_ptr, e);
        __threadfence();
      }
    }
  }
#if __CUDA_ARCH__ >= 900
  if constexpr (kUsePdl) {
    __syncthreads();
    asm volatile("griddepcontrol.launch_dependents;");
  }
#endif
}

// ---- Kernel C1: Fused Prefill CE-DMA (BF12 or Raw BF16) Unpack + WideNorm Fast Path ----
// For H % 256 == 0, H <= 3072 (BF16 S=3, __launch_bounds__(384, 2) -> 2 CTAs/SM across 170 SMs)
// or H <= 4096 (FP32 S=4, __launch_bounds__(512, 1)), blockDim.x = H / 8 (384 for H = 3072).
// Fast path (no outliers in chunk): 0 SMEM traffic, 0 extra barriers, coalesced 32-bit emax load!
// Outlier row path: patches matching outliers in 6 KiB SMEM s_peer_u16[H] -> 100% bit-exact!
template <bool kStreamsBf16, bool kRead2, bool kAnyQuant, bool kWaitExit, int kNumStreams = 4,
          bool kBf12 = true>
__global__ __launch_bounds__(kStreamsBf16 ? 384 : 512, kStreamsBf16 ? 2 : 1)
void dma2_bf12_unpack_wide_norm_fast_ack_kernel(
    WideNormParams p,
    const uint8_t* __restrict__ peer_packed_base,
    uint32_t row_offset,
    uint32_t chunk_rows,
    uint32_t outlier_cap,
    size_t off_sm,
    size_t off_nib,
    size_t off_emax,
    size_t off_outliers,
    bool is_last_chunk,
    const uint64_t* __restrict__ local_rx_seq,
    uint32_t* __restrict__ cta_done_ptr,
    uint64_t* __restrict__ peer_consumed,
    const uint64_t* __restrict__ local_consumed,
    const uint64_t* __restrict__ other_rx_seq,
    const uint64_t* __restrict__ other_consumed) {
  extern __shared__ uint16_t s_peer_u16[];
  const uint32_t bid = static_cast<uint32_t>(blockIdx.x);
  const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
  const uint32_t bdim = static_cast<uint32_t>(blockDim.x);  // == H / 8
  const uint32_t gdim = static_cast<uint32_t>(gridDim.x);
  const uint32_t h_u4 = bdim;
  const uint32_t h_f4 = h_u4 * 2u;
  const uint32_t lane = tid & 31u;
  const uint32_t sub_g = lane >> 2;

  __shared__ float s_w[4];
  __shared__ float s_r[4];
  __shared__ float s_f1[4];
  __shared__ float s_f2[4];
  __shared__ float s_reduce[34];
  __shared__ uint32_t s_outlier_cnt;

  if (tid < 16u) {
    const uint32_t s = tid & 3u;
    const uint32_t kind = tid >> 2;
    if (s < static_cast<uint32_t>(kNumStreams)) {
      if (kind == 0u) {
        s_w[s] = __fmul_rn(wide_sigmoid_rn(p.write_logit[s]), 2.0f);
      } else if (kind == 1u) {
        s_r[s] = fmaf(wide_sigmoid_rn(-p.retention_logit[s]), -p.max_forget, 1.0f);
      } else if (kind == 2u) {
        s_f1[s] = wide_read_factor<kStreamsBf16>(p.read_logit1[s]);
      } else if constexpr (kRead2) {
        s_f2[s] = wide_read_factor<kStreamsBf16>(p.read_logit2[s]);
      }
    }
  }
  if constexpr (kBf12) {
    if (tid == 0u) {
      const uint32_t raw_cnt =
          ld_cv_u32(reinterpret_cast<const uint32_t*>(peer_packed_base));
      s_outlier_cnt = (raw_cnt < outlier_cap) ? raw_cnt : outlier_cap;
    }
  }
  __syncthreads();

  const uint2* dense_sm_u2 = reinterpret_cast<const uint2*>(peer_packed_base + off_sm);
  const uint32_t* dense_nib_u32 = reinterpret_cast<const uint32_t*>(peer_packed_base + off_nib);
  const uint32_t* emax_u32 = reinterpret_cast<const uint32_t*>(peer_packed_base + off_emax);
  const uint64_t* outliers_ptr =
      reinterpret_cast<const uint64_t*>(peer_packed_base + off_outliers);
  const uint4* peer_raw_u4 = reinterpret_cast<const uint4*>(peer_packed_base);
  const uint4* upd_all = reinterpret_cast<const uint4*>(p.update);
  const size_t nst_h_vec =
      static_cast<size_t>(kNumStreams) * static_cast<size_t>(kStreamsBf16 ? h_u4 : h_f4);

  for (uint32_t lr = bid; lr < chunk_rows; lr += gdim) {
    const uint32_t gr = row_offset + lr;
    const uint32_t e_row_start = lr * p.H;
    const size_t lane_idx = static_cast<size_t>(e_row_start >> 3) + tid;

    uint4 peer_u;
    if constexpr (kBf12) {
      // H % 256 == 0 -> warp covers 8 groups (8 contiguous bytes, 8B-aligned in emax_in).
      // Lanes 0 & 1 issue two coalesced 32-bit loads instead of 8 scattered byte loads.
      const uint32_t warp_g0_u32 = ((e_row_start + ((tid & ~31u) * 8u)) >> 5) >> 2;
      const uint32_t raw_ew = (lane < 2u) ? ld_cv_u32(emax_u32 + warp_g0_u32 + lane) : 0u;
      const uint32_t emax_w = __shfl_sync(0xFFFFFFFFu, raw_ew, static_cast<int>(sub_g >> 2));
      const uint32_t emax = (emax_w >> ((sub_g & 3u) * 8u)) & 0xFFu;

      const uint2 sm_in = ld_cv_u2(dense_sm_u2 + lane_idx);
      const uint32_t nib_in = ld_cv_u32(dense_nib_u32 + lane_idx);

      uint32_t ob0, ob1, ob2, ob3;
      peer_u.x = bf12_decode_pair(sm_in.x & 0xFFFFu, nib_in & 0xFFu, emax, ob0);
      peer_u.y = bf12_decode_pair(sm_in.x >> 16, (nib_in >> 8) & 0xFFu, emax, ob1);
      peer_u.z = bf12_decode_pair(sm_in.y & 0xFFFFu, (nib_in >> 16) & 0xFFu, emax, ob2);
      peer_u.w = bf12_decode_pair(sm_in.y >> 16, nib_in >> 24, emax, ob3);

      // Uniform chunk-level fast-skip: skips __syncthreads_or barrier on zero-outlier chunks!
      if (s_outlier_cnt != 0u && __syncthreads_or((ob0 | ob1 | ob2 | ob3) != 0u)) {
        reinterpret_cast<uint4*>(s_peer_u16)[tid] = peer_u;
        __syncthreads();
        const uint32_t cnt = s_outlier_cnt;
        const uint32_t e_row_end = e_row_start + p.H;
        for (uint32_t k = tid; k < cnt; k += bdim) {
          const uint64_t entry = ld_cv_u64(outliers_ptr + k);
          const uint32_t eidx = static_cast<uint32_t>(entry >> 16);
          if (eidx >= e_row_start && eidx < e_row_end) {
            s_peer_u16[eidx - e_row_start] = static_cast<uint16_t>(entry & 0xFFFFu);
          }
        }
        __syncthreads();
        peer_u = reinterpret_cast<const uint4*>(s_peer_u16)[tid];
      }
    } else {
      peer_u = ld_cv_u4(peer_raw_u4 + lane_idx);
    }

    const size_t row_pack_off = static_cast<size_t>(gr) * h_u4;
    const uint4 local_u = upd_all[row_pack_off + tid];
    const uint4 red_u = add_bf16_u4(local_u, peer_u);

    float u0, u1, u2, u3, u4, u5, u6, u7;
    unpack_bf16_u4_to_f32x8(red_u, u0, u1, u2, u3, u4, u5, u6, u7);
    if (p.extra_update != nullptr) {
      const uint4 extra_u = reinterpret_cast<const uint4*>(p.extra_update)
          [static_cast<size_t>(gr) * p.extra_row_stride_u4 + tid];
      float e0, e1, e2, e3, e4, e5, e6, e7;
      unpack_bf16_u4_to_f32x8(extra_u, e0, e1, e2, e3, e4, e5, e6, e7);
      u0 = __fadd_rn(u0, e0); u1 = __fadd_rn(u1, e1);
      u2 = __fadd_rn(u2, e2); u3 = __fadd_rn(u3, e3);
      u4 = __fadd_rn(u4, e4); u5 = __fadd_rn(u5, e5);
      u6 = __fadd_rn(u6, e6); u7 = __fadd_rn(u7, e7);
    }

    const void* st_row_ptr =
        reinterpret_cast<const uint4*>(p.streams) +
        static_cast<size_t>(gr) * p.streams_row_stride_vec;
    void* nst_row_ptr =
        reinterpret_cast<uint4*>(p.new_streams) + static_cast<size_t>(gr) * nst_h_vec;

    float m1_0 = 0.0f, m1_1 = 0.0f, m1_2 = 0.0f, m1_3 = 0.0f;
    float m1_4 = 0.0f, m1_5 = 0.0f, m1_6 = 0.0f, m1_7 = 0.0f;
    float m2_0 = 0.0f, m2_1 = 0.0f, m2_2 = 0.0f, m2_3 = 0.0f;
    float m2_4 = 0.0f, m2_5 = 0.0f, m2_6 = 0.0f, m2_7 = 0.0f;

#pragma unroll
    for (uint32_t s = 0u; s < static_cast<uint32_t>(kNumStreams); ++s) {
      wide_stream_update_mix_vec8<kStreamsBf16, kRead2>(
          st_row_ptr, nst_row_ptr, s, tid, h_u4,
          s_w[s], s_r[s], s_f1[s], kRead2 ? s_f2[s] : 0.0f,
          kRead2,
          u0, u1, u2, u3, u4, u5, u6, u7,
          m1_0, m1_1, m1_2, m1_3, m1_4, m1_5, m1_6, m1_7,
          m2_0, m2_1, m2_2, m2_3, m2_4, m2_5, m2_6, m2_7);
    }

    wide_rms_norm_store_dual_single_pass<kRead2, kAnyQuant>(
        m1_0, m1_1, m1_2, m1_3, m1_4, m1_5, m1_6, m1_7,
        m2_0, m2_1, m2_2, m2_3, m2_4, m2_5, m2_6, m2_7,
        p,
        s_reduce,
        gr,
        tid,
        bdim,
        gdim,
        false,
        nullptr,
        nullptr,
        0ull);
  }

  if constexpr (kAnyQuant) {
    if (is_last_chunk) {
      wide_zero_scale_padding<kRead2>(p, bid, tid, bdim, gdim);
    }
  }

  __syncthreads();
  if (tid == 0u) {
    __threadfence();
    const unsigned int prev = atomicAdd(cta_done_ptr, 1u);
    if (prev == gdim - 1u) {
      st_cg_u32(cta_done_ptr, 0u);
      const uint64_t seq = ld_cg_u64(local_rx_seq);
      __threadfence_system();
      st_rel_sys_u64(peer_consumed, seq);
      if constexpr (kWaitExit) {
        while (ld_acq_sys_u64(local_consumed) < seq) {
        }
        if (other_rx_seq != nullptr) {
          const uint64_t other_seq = ld_cg_u64(other_rx_seq);
          if (other_seq > 0ull) {
            while (ld_acq_sys_u64(other_consumed) < other_seq) {
            }
          }
        }
      }
    }
  }
}

// ---- Kernel C2: Fused Prefill CE-DMA (BF12 or Raw BF16) Unpack + WideNorm General Path ----
template <bool kStreamsBf16, bool kWaitExit, bool kBf12 = true>
__global__ __launch_bounds__(256, 2) void dma2_bf12_unpack_wide_norm_general_ack_kernel(
    WideNormParams p,
    const uint8_t* __restrict__ peer_packed_base,
    uint32_t row_offset,
    uint32_t chunk_rows,
    uint32_t outlier_cap,
    size_t off_sm,
    size_t off_nib,
    size_t off_emax,
    size_t off_outliers,
    bool is_last_chunk,
    const uint64_t* __restrict__ local_rx_seq,
    uint32_t* __restrict__ cta_done_ptr,
    uint64_t* __restrict__ peer_consumed,
    const uint64_t* __restrict__ local_consumed,
    const uint64_t* __restrict__ other_rx_seq,
    const uint64_t* __restrict__ other_consumed) {
  extern __shared__ uint4 s_dyn[];
  const uint32_t bid = static_cast<uint32_t>(blockIdx.x);
  const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
  const uint32_t bdim = static_cast<uint32_t>(blockDim.x);  // 256
  const uint32_t gdim = static_cast<uint32_t>(gridDim.x);
  const uint32_t h_u4 = p.H >> 3;
  const uint32_t h_f4 = p.H >> 2;
  const uint32_t nst = p.num_streams;
  const uint32_t sub_l = tid & 3u;
  const bool read2 = (p.read_logit2 != nullptr);

  // Dynamic SMEM layout: [s_peer_u4[256] (4 KiB if kBf12)] + s_mix1_u4[h_u4] + [s_mix2_u4[h_u4]]
  uint4* const s_peer_u4 = s_dyn;
  uint16_t* const s_peer_u16 = reinterpret_cast<uint16_t*>(s_peer_u4);
  uint4* const s_mix1_u4 = s_dyn + (kBf12 ? 256u : 0u);
  uint4* const s_mix2_u4 = s_mix1_u4 + h_u4;

  __shared__ float s_w[8];
  __shared__ float s_r[8];
  __shared__ float s_f1[8];
  __shared__ float s_f2[8];
  __shared__ float s_reduce[17];
  __shared__ uint32_t s_outlier_cnt;

  if (tid < nst) {
    s_w[tid] = __fmul_rn(wide_sigmoid_rn(p.write_logit[tid]), 2.0f);
    s_r[tid] = fmaf(wide_sigmoid_rn(-p.retention_logit[tid]), -p.max_forget, 1.0f);
    s_f1[tid] = wide_read_factor<kStreamsBf16>(p.read_logit1[tid]);
    if (read2) {
      s_f2[tid] = wide_read_factor<kStreamsBf16>(p.read_logit2[tid]);
    }
  }
  if constexpr (kBf12) {
    if (tid == 0u) {
      const uint32_t raw_cnt =
          ld_cv_u32(reinterpret_cast<const uint32_t*>(peer_packed_base));
      s_outlier_cnt = (raw_cnt < outlier_cap) ? raw_cnt : outlier_cap;
    }
  }
  __syncthreads();

  const uint2* dense_sm_u2 = reinterpret_cast<const uint2*>(peer_packed_base + off_sm);
  const uint32_t* dense_nib_u32 = reinterpret_cast<const uint32_t*>(peer_packed_base + off_nib);
  const uint8_t* emax_in = peer_packed_base + off_emax;
  const uint64_t* outliers_ptr =
      reinterpret_cast<const uint64_t*>(peer_packed_base + off_outliers);
  const uint4* peer_raw_u4 = reinterpret_cast<const uint4*>(peer_packed_base);
  const uint4* upd_all = reinterpret_cast<const uint4*>(p.update);
  const size_t nst_h_vec =
      static_cast<size_t>(nst) * static_cast<size_t>(kStreamsBf16 ? h_u4 : h_f4);

  for (uint32_t lr = bid; lr < chunk_rows; lr += gdim) {
    const uint32_t gr = row_offset + lr;
    const uint32_t e_row_start = lr * p.H;
    const uint4* loc_row = upd_all + static_cast<size_t>(gr) * h_u4;
    const uint4* ext_row =
        (p.extra_update != nullptr)
            ? reinterpret_cast<const uint4*>(p.extra_update) +
                  static_cast<size_t>(gr) * p.extra_row_stride_u4
            : nullptr;
    const void* st_row_ptr =
        reinterpret_cast<const uint4*>(p.streams) +
        static_cast<size_t>(gr) * p.streams_row_stride_vec;
    void* nst_row_ptr =
        reinterpret_cast<uint4*>(p.new_streams) + static_cast<size_t>(gr) * nst_h_vec;

    float ss1 = 0.0f;
    float ss2 = 0.0f;
    for (uint32_t base = 0u; base < h_u4; base += bdim) {
      const uint32_t c = base + tid;
      const bool valid = (c < h_u4);
      const uint32_t tile_e_start = e_row_start + base * 8u;
      const uint32_t tile_e_end = e_row_start + min(h_u4, base + bdim) * 8u;

      uint4 peer_u{};
      if constexpr (kBf12) {
        uint32_t emax = 0u;
        if (valid && sub_l == 0u) {
          const uint32_t g = (e_row_start + c * 8u) >> 5;
          emax = ld_cv_u8(emax_in + g);
        }
        emax = __shfl_sync(0xFFFFFFFFu, emax, 0, 4);

        uint32_t any_out = 0u;
        if (valid) {
          const size_t lane_idx = static_cast<size_t>(e_row_start >> 3) + c;
          const uint2 sm_in = ld_cv_u2(dense_sm_u2 + lane_idx);
          const uint32_t nib_in = ld_cv_u32(dense_nib_u32 + lane_idx);
          uint32_t ob0, ob1, ob2, ob3;
          peer_u.x = bf12_decode_pair(sm_in.x & 0xFFFFu, nib_in & 0xFFu, emax, ob0);
          peer_u.y = bf12_decode_pair(sm_in.x >> 16, (nib_in >> 8) & 0xFFu, emax, ob1);
          peer_u.z = bf12_decode_pair(sm_in.y & 0xFFFFu, (nib_in >> 16) & 0xFFu, emax, ob2);
          peer_u.w = bf12_decode_pair(sm_in.y >> 16, nib_in >> 24, emax, ob3);
          any_out = ob0 | ob1 | ob2 | ob3;
        }

        if (s_outlier_cnt != 0u && __syncthreads_or(any_out != 0u)) {
          if (valid) {
            s_peer_u4[tid] = peer_u;
          }
          __syncthreads();
          const uint32_t cnt = s_outlier_cnt;
          for (uint32_t k = tid; k < cnt; k += bdim) {
            const uint64_t entry = ld_cv_u64(outliers_ptr + k);
            const uint32_t eidx = static_cast<uint32_t>(entry >> 16);
            if (eidx >= tile_e_start && eidx < tile_e_end) {
              s_peer_u16[eidx - tile_e_start] = static_cast<uint16_t>(entry & 0xFFFFu);
            }
          }
          __syncthreads();
          if (valid) {
            peer_u = s_peer_u4[tid];
          }
        }
      } else {
        if (valid) {
          const size_t lane_idx = static_cast<size_t>(e_row_start >> 3) + c;
          peer_u = ld_cv_u4(peer_raw_u4 + lane_idx);
        }
      }

      if (valid) {
        const uint4 red_u = add_bf16_u4(loc_row[c], peer_u);
        float u0, u1, u2, u3, u4, u5, u6, u7;
        unpack_bf16_u4_to_f32x8(red_u, u0, u1, u2, u3, u4, u5, u6, u7);
        if (ext_row != nullptr) {
          float e0, e1, e2, e3, e4, e5, e6, e7;
          unpack_bf16_u4_to_f32x8(ext_row[c], e0, e1, e2, e3, e4, e5, e6, e7);
          u0 = __fadd_rn(u0, e0); u1 = __fadd_rn(u1, e1);
          u2 = __fadd_rn(u2, e2); u3 = __fadd_rn(u3, e3);
          u4 = __fadd_rn(u4, e4); u5 = __fadd_rn(u5, e5);
          u6 = __fadd_rn(u6, e6); u7 = __fadd_rn(u7, e7);
        }

        float m1_0 = 0.0f, m1_1 = 0.0f, m1_2 = 0.0f, m1_3 = 0.0f;
        float m1_4 = 0.0f, m1_5 = 0.0f, m1_6 = 0.0f, m1_7 = 0.0f;
        float m2_0 = 0.0f, m2_1 = 0.0f, m2_2 = 0.0f, m2_3 = 0.0f;
        float m2_4 = 0.0f, m2_5 = 0.0f, m2_6 = 0.0f, m2_7 = 0.0f;
        for (uint32_t s = 0u; s < nst; ++s) {
          wide_stream_update_mix_vec8<kStreamsBf16, true>(
              st_row_ptr, nst_row_ptr, s, c, h_u4,
              s_w[s], s_r[s], s_f1[s], read2 ? s_f2[s] : 0.0f,
              read2,
              u0, u1, u2, u3, u4, u5, u6, u7,
              m1_0, m1_1, m1_2, m1_3, m1_4, m1_5, m1_6, m1_7,
              m2_0, m2_1, m2_2, m2_3, m2_4, m2_5, m2_6, m2_7);
        }

        const uint4 x1_bf16 = pack_f32x8_to_bf16_u4(
            m1_0, m1_1, m1_2, m1_3, m1_4, m1_5, m1_6, m1_7);
        s_mix1_u4[c] = x1_bf16;
        float x0, x1, x2, x3, x4, x5, x6, x7;
        unpack_bf16_u4_to_f32x8(x1_bf16, x0, x1, x2, x3, x4, x5, x6, x7);
        ss1 = __fadd_rn(
            ss1,
            __fadd_rn(
                __fadd_rn(__fadd_rn(__fmul_rn(x0, x0), __fmul_rn(x1, x1)),
                          __fadd_rn(__fmul_rn(x2, x2), __fmul_rn(x3, x3))),
                __fadd_rn(__fadd_rn(__fmul_rn(x4, x4), __fmul_rn(x5, x5)),
                          __fadd_rn(__fmul_rn(x6, x6), __fmul_rn(x7, x7)))));
        if (read2) {
          const uint4 x2_bf16 = pack_f32x8_to_bf16_u4(
              m2_0, m2_1, m2_2, m2_3, m2_4, m2_5, m2_6, m2_7);
          s_mix2_u4[c] = x2_bf16;
          unpack_bf16_u4_to_f32x8(x2_bf16, x0, x1, x2, x3, x4, x5, x6, x7);
          ss2 = __fadd_rn(
              ss2,
              __fadd_rn(
                  __fadd_rn(__fadd_rn(__fmul_rn(x0, x0), __fmul_rn(x1, x1)),
                            __fadd_rn(__fmul_rn(x2, x2), __fmul_rn(x3, x3))),
                  __fadd_rn(__fadd_rn(__fmul_rn(x4, x4), __fmul_rn(x5, x5)),
                            __fadd_rn(__fmul_rn(x6, x6), __fmul_rn(x7, x7)))));
        }
      }
    }

    const size_t q_row_off = static_cast<size_t>(gr) * h_u4;
    wide_rms_norm_store_from_smem<true>(
        s_mix1_u4,
        reinterpret_cast<const uint4*>(p.weight1),
        p.store_normed1
            ? reinterpret_cast<uint4*>(p.out1) + static_cast<size_t>(gr) * p.out1_row_stride_u4
            : nullptr,
        p.quantize1 ? reinterpret_cast<uint2*>(p.q1) + q_row_off : nullptr,
        p.scales1,
        s_reduce,
        ss1,
        gr,
        p.H,
        h_u4,
        p.eps1,
        p.store_normed1 != 0u,
        p.quantize1 != 0u,
        tid,
        bdim);

    if (read2) {
      wide_rms_norm_store_from_smem<true>(
          s_mix2_u4,
          reinterpret_cast<const uint4*>(p.weight2),
          p.store_normed2
              ? reinterpret_cast<uint4*>(p.out2) + static_cast<size_t>(gr) * p.out2_row_stride_u4
              : nullptr,
          p.quantize2 ? reinterpret_cast<uint2*>(p.q2) + q_row_off : nullptr,
          p.scales2,
          s_reduce,
          ss2,
          gr,
          p.H,
          h_u4,
          p.eps2,
          p.store_normed2 != 0u,
          p.quantize2 != 0u,
          tid,
          bdim);
    }
    __syncthreads();
  }

  if (is_last_chunk && (p.quantize1 || (read2 && p.quantize2))) {
    wide_zero_scale_padding<true>(p, bid, tid, bdim, gdim);
  }

  __syncthreads();
  if (tid == 0u) {
    __threadfence();
    const unsigned int prev = atomicAdd(cta_done_ptr, 1u);
    if (prev == gdim - 1u) {
      st_cg_u32(cta_done_ptr, 0u);
      const uint64_t seq = ld_cg_u64(local_rx_seq);
      __threadfence_system();
      st_rel_sys_u64(peer_consumed, seq);
      if constexpr (kWaitExit) {
        while (ld_acq_sys_u64(local_consumed) < seq) {
        }
        if (other_rx_seq != nullptr) {
          const uint64_t other_seq = ld_cg_u64(other_rx_seq);
          if (other_seq > 0ull) {
            while (ld_acq_sys_u64(other_consumed) < other_seq) {
            }
          }
        }
      }
    }
  }
}

// ---- Kernel C3 (Wave B12): Fused Prefill CE-DMA (BF12 or Raw BF16) Unpack + RMSNorm Fast Path ----
// For H % 256 == 0, 256 <= H <= 3072 (covers H=768 routed MoE & H=3072 L39/dense MLP),
// blockDim.x = H / 8, __launch_bounds__(384, 2), 0/0/0 spills, bit-exact with tp2_ar_rmsnorm_1shot_fast!
template <bool kWaitExit, bool kBf12 = true>
__global__ __launch_bounds__(384, 2) void dma2_bf12_unpack_rmsnorm_fast_ack_kernel(
    const __nv_bfloat16* inp,
    const __nv_bfloat16* __restrict__ weight,
    __nv_bfloat16* out,
    const uint8_t* __restrict__ peer_packed_base,
    uint32_t row_offset,
    uint32_t chunk_rows,
    uint32_t H,
    float eps,
    uint32_t outlier_cap,
    size_t off_sm,
    size_t off_nib,
    size_t off_emax,
    size_t off_outliers,
    const uint64_t* __restrict__ local_rx_seq,
    uint32_t* __restrict__ cta_done_ptr,
    uint64_t* __restrict__ peer_consumed,
    const uint64_t* __restrict__ local_consumed,
    const uint64_t* __restrict__ other_rx_seq,
    const uint64_t* __restrict__ other_consumed) {
  extern __shared__ uint16_t s_peer_u16[];
  const uint32_t bid = static_cast<uint32_t>(blockIdx.x);
  const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
  const uint32_t bdim = static_cast<uint32_t>(blockDim.x);  // == H / 8
  const uint32_t gdim = static_cast<uint32_t>(gridDim.x);
  const uint32_t h_u4 = bdim;
  const uint32_t lane = tid & 31u;
  const uint32_t warp_id = tid >> 5;
  const uint32_t num_warps = bdim >> 5;
  const uint32_t sub_g = lane >> 2;

  __shared__ float s_reduce[17];
  __shared__ uint32_t s_outlier_cnt;

  if constexpr (kBf12) {
    if (tid == 0u) {
      const uint32_t raw_cnt =
          ld_cv_u32(reinterpret_cast<const uint32_t*>(peer_packed_base));
      s_outlier_cnt = (raw_cnt < outlier_cap) ? raw_cnt : outlier_cap;
    }
    __syncthreads();
  }

  const uint4 w_u4 = reinterpret_cast<const uint4*>(weight)[tid];
  const uint2* dense_sm_u2 = reinterpret_cast<const uint2*>(peer_packed_base + off_sm);
  const uint32_t* dense_nib_u32 = reinterpret_cast<const uint32_t*>(peer_packed_base + off_nib);
  const uint32_t* emax_u32 = reinterpret_cast<const uint32_t*>(peer_packed_base + off_emax);
  const uint64_t* outliers_ptr =
      reinterpret_cast<const uint64_t*>(peer_packed_base + off_outliers);
  const uint4* peer_raw_u4 = reinterpret_cast<const uint4*>(peer_packed_base);
  const uint4* inp_u4 = reinterpret_cast<const uint4*>(inp);
  uint4* out_u4 = reinterpret_cast<uint4*>(out);

  for (uint32_t lr = bid; lr < chunk_rows; lr += gdim) {
    const uint32_t gr = row_offset + lr;
    const uint32_t e_row_start = lr * H;
    const size_t lane_idx = static_cast<size_t>(e_row_start >> 3) + tid;

    uint4 peer_u;
    if constexpr (kBf12) {
      const uint32_t warp_g0_u32 = ((e_row_start + ((tid & ~31u) * 8u)) >> 5) >> 2;
      const uint32_t raw_ew = (lane < 2u) ? ld_cv_u32(emax_u32 + warp_g0_u32 + lane) : 0u;
      const uint32_t emax_w = __shfl_sync(0xFFFFFFFFu, raw_ew, static_cast<int>(sub_g >> 2));
      const uint32_t emax = (emax_w >> ((sub_g & 3u) * 8u)) & 0xFFu;

      const uint2 sm_in = ld_cv_u2(dense_sm_u2 + lane_idx);
      const uint32_t nib_in = ld_cv_u32(dense_nib_u32 + lane_idx);

      uint32_t ob0, ob1, ob2, ob3;
      peer_u.x = bf12_decode_pair(sm_in.x & 0xFFFFu, nib_in & 0xFFu, emax, ob0);
      peer_u.y = bf12_decode_pair(sm_in.x >> 16, (nib_in >> 8) & 0xFFu, emax, ob1);
      peer_u.z = bf12_decode_pair(sm_in.y & 0xFFFFu, (nib_in >> 16) & 0xFFu, emax, ob2);
      peer_u.w = bf12_decode_pair(sm_in.y >> 16, nib_in >> 24, emax, ob3);

      if (s_outlier_cnt != 0u && __syncthreads_or((ob0 | ob1 | ob2 | ob3) != 0u)) {
        reinterpret_cast<uint4*>(s_peer_u16)[tid] = peer_u;
        __syncthreads();
        const uint32_t cnt = s_outlier_cnt;
        const uint32_t e_row_end = e_row_start + H;
        for (uint32_t k = tid; k < cnt; k += bdim) {
          const uint64_t entry = ld_cv_u64(outliers_ptr + k);
          const uint32_t eidx = static_cast<uint32_t>(entry >> 16);
          if (eidx >= e_row_start && eidx < e_row_end) {
            s_peer_u16[eidx - e_row_start] = static_cast<uint16_t>(entry & 0xFFFFu);
          }
        }
        __syncthreads();
        peer_u = reinterpret_cast<const uint4*>(s_peer_u16)[tid];
      }
    } else {
      peer_u = ld_cv_u4(peer_raw_u4 + lane_idx);
    }

    const size_t r_off = static_cast<size_t>(gr) * static_cast<size_t>(h_u4);
    const uint4 red_u = add_bf16_u4(inp_u4[r_off + tid], peer_u);

    float x0, x1, x2, x3, x4, x5, x6, x7;
    unpack_bf16_u4_to_f32x8(red_u, x0, x1, x2, x3, x4, x5, x6, x7);

    float ss = __fadd_rn(
        __fadd_rn(__fadd_rn(__fmul_rn(x0, x0), __fmul_rn(x1, x1)),
                  __fadd_rn(__fmul_rn(x2, x2), __fmul_rn(x3, x3))),
        __fadd_rn(__fadd_rn(__fmul_rn(x4, x4), __fmul_rn(x5, x5)),
                  __fadd_rn(__fmul_rn(x6, x6), __fmul_rn(x7, x7))));
#pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) {
      ss = __fadd_rn(ss, __shfl_xor_sync(0xFFFFFFFFu, ss, mask));
    }
    if (lane == 0u) {
      s_reduce[warp_id] = ss;
    }
    __syncthreads();

    if (warp_id == 0u) {
      float v = (lane < num_warps) ? s_reduce[lane] : 0.0f;
#pragma unroll
      for (int mask = 8; mask > 0; mask >>= 1) {
        v = __fadd_rn(v, __shfl_xor_sync(0xFFFFFFFFu, v, mask));
      }
      if (lane == 0u) {
        s_reduce[16u] = rsqrtf(__fadd_rn(__fdiv_rn(v, static_cast<float>(H)), eps));
      }
    }
    __syncthreads();

    const float inv_rms = s_reduce[16u];
    float w0, w1, w2, w3, w4, w5, w6, w7;
    unpack_bf16_u4_to_f32x8(w_u4, w0, w1, w2, w3, w4, w5, w6, w7);
    out_u4[r_off + tid] = pack_f32x8_to_bf16_u4(
        __fmul_rn(__fmul_rn(x0, inv_rms), w0),
        __fmul_rn(__fmul_rn(x1, inv_rms), w1),
        __fmul_rn(__fmul_rn(x2, inv_rms), w2),
        __fmul_rn(__fmul_rn(x3, inv_rms), w3),
        __fmul_rn(__fmul_rn(x4, inv_rms), w4),
        __fmul_rn(__fmul_rn(x5, inv_rms), w5),
        __fmul_rn(__fmul_rn(x6, inv_rms), w6),
        __fmul_rn(__fmul_rn(x7, inv_rms), w7));
  }

  __syncthreads();
  if (tid == 0u) {
    __threadfence();
    const unsigned int prev = atomicAdd(cta_done_ptr, 1u);
    if (prev == gdim - 1u) {
      st_cg_u32(cta_done_ptr, 0u);
      const uint64_t seq = ld_cg_u64(local_rx_seq);
      __threadfence_system();
      st_rel_sys_u64(peer_consumed, seq);
      if constexpr (kWaitExit) {
        while (ld_acq_sys_u64(local_consumed) < seq) {
        }
        if (other_rx_seq != nullptr) {
          const uint64_t other_seq = ld_cg_u64(other_rx_seq);
          if (other_seq > 0ull) {
            while (ld_acq_sys_u64(other_consumed) < other_seq) {
            }
          }
        }
      }
    }
  }
}

// ---- Kernel C4 (Wave B12): Fused Prefill CE-DMA (BF12 or Raw BF16) Unpack + RMSNorm General Path ----
template <bool kWaitExit, bool kBf12 = true>
__global__ __launch_bounds__(256, 2) void dma2_bf12_unpack_rmsnorm_general_ack_kernel(
    const __nv_bfloat16* inp,
    const __nv_bfloat16* __restrict__ weight,
    __nv_bfloat16* out,
    const uint8_t* __restrict__ peer_packed_base,
    uint32_t row_offset,
    uint32_t chunk_rows,
    uint32_t H,
    float eps,
    uint32_t outlier_cap,
    size_t off_sm,
    size_t off_nib,
    size_t off_emax,
    size_t off_outliers,
    const uint64_t* __restrict__ local_rx_seq,
    uint32_t* __restrict__ cta_done_ptr,
    uint64_t* __restrict__ peer_consumed,
    const uint64_t* __restrict__ local_consumed,
    const uint64_t* __restrict__ other_rx_seq,
    const uint64_t* __restrict__ other_consumed) {
  extern __shared__ uint4 s_dyn[];
  const uint32_t bid = static_cast<uint32_t>(blockIdx.x);
  const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
  const uint32_t bdim = static_cast<uint32_t>(blockDim.x);  // 256
  const uint32_t gdim = static_cast<uint32_t>(gridDim.x);
  const uint32_t h_u4 = H >> 3;
  const uint32_t lane = tid & 31u;
  const uint32_t warp_id = tid >> 5;
  const uint32_t num_warps = bdim >> 5;
  const uint32_t sub_l = tid & 3u;

  uint4* const s_peer_u4 = s_dyn;
  uint16_t* const s_peer_u16 = reinterpret_cast<uint16_t*>(s_peer_u4);
  uint4* const s_red_u4 = s_dyn + (kBf12 ? 256u : 0u);

  __shared__ float s_reduce[17];
  __shared__ uint32_t s_outlier_cnt;

  if constexpr (kBf12) {
    if (tid == 0u) {
      const uint32_t raw_cnt =
          ld_cv_u32(reinterpret_cast<const uint32_t*>(peer_packed_base));
      s_outlier_cnt = (raw_cnt < outlier_cap) ? raw_cnt : outlier_cap;
    }
    __syncthreads();
  }

  const uint2* dense_sm_u2 = reinterpret_cast<const uint2*>(peer_packed_base + off_sm);
  const uint32_t* dense_nib_u32 = reinterpret_cast<const uint32_t*>(peer_packed_base + off_nib);
  const uint8_t* emax_in = peer_packed_base + off_emax;
  const uint64_t* outliers_ptr =
      reinterpret_cast<const uint64_t*>(peer_packed_base + off_outliers);
  const uint4* peer_raw_u4 = reinterpret_cast<const uint4*>(peer_packed_base);
  const uint4* inp_u4 = reinterpret_cast<const uint4*>(inp);
  const uint4* weight_u4 = reinterpret_cast<const uint4*>(weight);
  uint4* out_u4 = reinterpret_cast<uint4*>(out);

  for (uint32_t lr = bid; lr < chunk_rows; lr += gdim) {
    const uint32_t gr = row_offset + lr;
    const uint32_t e_row_start = lr * H;
    const uint4* loc_row = inp_u4 + static_cast<size_t>(gr) * static_cast<size_t>(h_u4);
    uint4* out_row = out_u4 + static_cast<size_t>(gr) * static_cast<size_t>(h_u4);

    float ss = 0.0f;
    for (uint32_t base = 0u; base < h_u4; base += bdim) {
      const uint32_t c = base + tid;
      const bool valid = (c < h_u4);
      const uint32_t tile_e_start = e_row_start + base * 8u;
      const uint32_t tile_e_end = e_row_start + min(h_u4, base + bdim) * 8u;

      uint4 peer_u{};
      if constexpr (kBf12) {
        uint32_t emax = 0u;
        if (valid && sub_l == 0u) {
          const uint32_t g = (e_row_start + c * 8u) >> 5;
          emax = ld_cv_u8(emax_in + g);
        }
        emax = __shfl_sync(0xFFFFFFFFu, emax, 0, 4);

        uint32_t any_out = 0u;
        if (valid) {
          const size_t lane_idx = static_cast<size_t>(e_row_start >> 3) + c;
          const uint2 sm_in = ld_cv_u2(dense_sm_u2 + lane_idx);
          const uint32_t nib_in = ld_cv_u32(dense_nib_u32 + lane_idx);
          uint32_t ob0, ob1, ob2, ob3;
          peer_u.x = bf12_decode_pair(sm_in.x & 0xFFFFu, nib_in & 0xFFu, emax, ob0);
          peer_u.y = bf12_decode_pair(sm_in.x >> 16, (nib_in >> 8) & 0xFFu, emax, ob1);
          peer_u.z = bf12_decode_pair(sm_in.y & 0xFFFFu, (nib_in >> 16) & 0xFFu, emax, ob2);
          peer_u.w = bf12_decode_pair(sm_in.y >> 16, nib_in >> 24, emax, ob3);
          any_out = ob0 | ob1 | ob2 | ob3;
        }

        if (s_outlier_cnt != 0u && __syncthreads_or(any_out != 0u)) {
          if (valid) {
            s_peer_u4[tid] = peer_u;
          }
          __syncthreads();
          const uint32_t cnt = s_outlier_cnt;
          for (uint32_t k = tid; k < cnt; k += bdim) {
            const uint64_t entry = ld_cv_u64(outliers_ptr + k);
            const uint32_t eidx = static_cast<uint32_t>(entry >> 16);
            if (eidx >= tile_e_start && eidx < tile_e_end) {
              s_peer_u16[eidx - tile_e_start] = static_cast<uint16_t>(entry & 0xFFFFu);
            }
          }
          __syncthreads();
          if (valid) {
            peer_u = s_peer_u4[tid];
          }
        }
      } else {
        if (valid) {
          const size_t lane_idx = static_cast<size_t>(e_row_start >> 3) + c;
          peer_u = ld_cv_u4(peer_raw_u4 + lane_idx);
        }
      }

      if (valid) {
        const uint4 red_u = add_bf16_u4(loc_row[c], peer_u);
        s_red_u4[c] = red_u;
        float x0, x1, x2, x3, x4, x5, x6, x7;
        unpack_bf16_u4_to_f32x8(red_u, x0, x1, x2, x3, x4, x5, x6, x7);
        ss = __fadd_rn(
            ss,
            __fadd_rn(
                __fadd_rn(__fadd_rn(__fmul_rn(x0, x0), __fmul_rn(x1, x1)),
                          __fadd_rn(__fmul_rn(x2, x2), __fmul_rn(x3, x3))),
                __fadd_rn(__fadd_rn(__fmul_rn(x4, x4), __fmul_rn(x5, x5)),
                          __fadd_rn(__fmul_rn(x6, x6), __fmul_rn(x7, x7)))));
      }
    }

#pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) {
      ss = __fadd_rn(ss, __shfl_xor_sync(0xFFFFFFFFu, ss, mask));
    }
    if (lane == 0u) {
      s_reduce[warp_id] = ss;
    }
    __syncthreads();

    if (warp_id == 0u) {
      float v = (lane < num_warps) ? s_reduce[lane] : 0.0f;
#pragma unroll
      for (int mask = 8; mask > 0; mask >>= 1) {
        v = __fadd_rn(v, __shfl_xor_sync(0xFFFFFFFFu, v, mask));
      }
      if (lane == 0u) {
        s_reduce[16u] = rsqrtf(__fadd_rn(__fdiv_rn(v, static_cast<float>(H)), eps));
      }
    }
    __syncthreads();

    const float inv_rms = s_reduce[16u];
    for (uint32_t c = tid; c < h_u4; c += bdim) {
      float x0, x1, x2, x3, x4, x5, x6, x7;
      float w0, w1, w2, w3, w4, w5, w6, w7;
      unpack_bf16_u4_to_f32x8(s_red_u4[c], x0, x1, x2, x3, x4, x5, x6, x7);
      unpack_bf16_u4_to_f32x8(weight_u4[c], w0, w1, w2, w3, w4, w5, w6, w7);
      out_row[c] = pack_f32x8_to_bf16_u4(
          __fmul_rn(__fmul_rn(x0, inv_rms), w0),
          __fmul_rn(__fmul_rn(x1, inv_rms), w1),
          __fmul_rn(__fmul_rn(x2, inv_rms), w2),
          __fmul_rn(__fmul_rn(x3, inv_rms), w3),
          __fmul_rn(__fmul_rn(x4, inv_rms), w4),
          __fmul_rn(__fmul_rn(x5, inv_rms), w5),
          __fmul_rn(__fmul_rn(x6, inv_rms), w6),
          __fmul_rn(__fmul_rn(x7, inv_rms), w7));
    }
    __syncthreads();
  }

  __syncthreads();
  if (tid == 0u) {
    __threadfence();
    const unsigned int prev = atomicAdd(cta_done_ptr, 1u);
    if (prev == gdim - 1u) {
      st_cg_u32(cta_done_ptr, 0u);
      const uint64_t seq = ld_cg_u64(local_rx_seq);
      __threadfence_system();
      st_rel_sys_u64(peer_consumed, seq);
      if constexpr (kWaitExit) {
        while (ld_acq_sys_u64(local_consumed) < seq) {
        }
        if (other_rx_seq != nullptr) {
          const uint64_t other_seq = ld_cg_u64(other_rx_seq);
          if (other_seq > 0ull) {
            while (ld_acq_sys_u64(other_consumed) < other_seq) {
            }
          }
        }
      }
    }
  }
}

// ============================================================================
// Wave B11 Kernel D: Fused Decode Routed-MoE 1-Shot PCIe-IPC
//   (FP32->BF16 or BF16) + AllReduce + RMSNorm -> BF16
//   Replaces 3 launches (fp32_to_bf16_vec4 -> IPC push -> vllm::rms_norm)
//   with ONE CUDA-graph-safe launch matching vllm::rms_norm bit-exact!
// ============================================================================

template <bool kInputFp32, bool kUsePdl, bool kPreStagedPeer = false>
__global__ __launch_bounds__(512, 2) void tp2_ar_rmsnorm_1shot_fast_kernel(
    const void* __restrict__ inp,
    const __nv_bfloat16* __restrict__ weight,
    __nv_bfloat16* __restrict__ out,
    uint4* __restrict__ local_buf,
    uint4* __restrict__ peer_buf,
    uint8_t* __restrict__ local_flags,
    uint8_t* __restrict__ peer_flags,
    uint64_t* __restrict__ call_epoch_ptr,
    uint32_t* __restrict__ cta_done_ptr,
    uint32_t slot_stride_packs,
    uint32_t M,
    uint32_t H,
    float eps) {
  static_assert(!(kInputFp32 && kPreStagedPeer), "pre_staged_peer requires BF16 inp");
  const uint32_t bid = static_cast<uint32_t>(blockIdx.x);
  const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
  const uint32_t bdim = static_cast<uint32_t>(blockDim.x);  // == H / 8
  const uint32_t gdim = static_cast<uint32_t>(gridDim.x);
  const uint32_t h_u4 = bdim;
  const uint32_t lane = tid & 31u;
  const uint32_t warp_id = tid >> 5;
  const uint32_t num_warps = bdim >> 5;

  uint64_t* const local_flag = kPreStagedPeer
      ? reinterpret_cast<uint64_t*>(local_flags)
      : flag_ptr_for_cta(local_flags, static_cast<int>(bid));
  uint64_t* const peer_flag = kPreStagedPeer
      ? nullptr
      : flag_ptr_for_cta(peer_flags, static_cast<int>(bid));

  __shared__ float s_reduce[17];

#if __CUDA_ARCH__ >= 900
  if constexpr (kUsePdl) {
    asm volatile("griddepcontrol.wait;");
  }
#endif

  auto load_row_bf16_u4 = [&](uint32_t row, uint32_t col_u4) -> uint4 {
    if constexpr (kInputFp32) {
      const float4* f4 = reinterpret_cast<const float4*>(inp) +
                         static_cast<size_t>(row) * static_cast<size_t>(h_u4 * 2u) +
                         static_cast<size_t>(col_u4) * 2u;
      const float4 a = f4[0];
      const float4 b = f4[1];
      return pack_f32x8_to_bf16_u4(a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w);
    } else {
      const uint4* u4 = reinterpret_cast<const uint4*>(inp) +
                        static_cast<size_t>(row) * static_cast<size_t>(h_u4);
      return u4[col_u4];
    }
  };

  // Phase 1: Convert (if FP32) + immediate PCIe push + release CTA flag (0 pre-push barriers!).
  const uint64_t e = kPreStagedPeer
      ? ld_cg_u64(call_epoch_ptr)
      : (ld_cg_u64(call_epoch_ptr) + 1ull);
  const size_t slot_off =
      (e & 1ull) ? static_cast<size_t>(slot_stride_packs) : static_cast<size_t>(0);

  const size_t row0_off = static_cast<size_t>(bid) * static_cast<size_t>(h_u4);
  uint4 local_u0{};
  if constexpr (!kPreStagedPeer) {
    local_u0 = load_row_bf16_u4(bid, tid);
    st_wt_u4(peer_buf + slot_off + row0_off + tid, local_u0);
    for (uint32_t row = bid + gdim; row < M; row += gdim) {
      const size_t r_off = static_cast<size_t>(row) * static_cast<size_t>(h_u4);
      st_wt_u4(peer_buf + slot_off + r_off + tid, load_row_bf16_u4(row, tid));
    }
    __syncthreads();
    if (tid == 0u) {
      st_rel_sys_u64(peer_flag, e);
    }
  }

  // Phase 2 (overlapped with PCIe flight): pre-load norm_weight (& local_u0) on tid != 0!
  uint4 w_u4{};
  if (tid != 0u) {
    w_u4 = reinterpret_cast<const uint4*>(weight)[tid];
    if constexpr (kPreStagedPeer) {
      local_u0 = load_row_bf16_u4(bid, tid);
    }
  }
  if (tid == 0u) {
    while (ld_acq_sys_u64(local_flag) < e) {
    }
    w_u4 = reinterpret_cast<const uint4*>(weight)[0];
    if constexpr (kPreStagedPeer) {
      local_u0 = load_row_bf16_u4(bid, 0u);
    }
  }
  __syncthreads();

  float w0, w1, w2, w3, w4, w5, w6, w7;
  unpack_bf16_u4_to_f32x8(w_u4, w0, w1, w2, w3, w4, w5, w6, w7);

  // Phase 3: Exact IEEE BF16 sum + FP32 RMSNorm + parallel epoch retire.
  uint4* const out_u4 = reinterpret_cast<uint4*>(out);
  for (uint32_t row = bid; row < M; row += gdim) {
    const size_t r_off = static_cast<size_t>(row) * static_cast<size_t>(h_u4);
    const uint4 local_u = (row == bid) ? local_u0 : load_row_bf16_u4(row, tid);
    const uint4 peer_u = ld_cv_u4(local_buf + slot_off + r_off + tid);
    const uint4 red_u = add_bf16_u4(local_u, peer_u);

    float x0, x1, x2, x3, x4, x5, x6, x7;
    unpack_bf16_u4_to_f32x8(red_u, x0, x1, x2, x3, x4, x5, x6, x7);

    float ss = __fadd_rn(
        __fadd_rn(__fadd_rn(__fmul_rn(x0, x0), __fmul_rn(x1, x1)),
                  __fadd_rn(__fmul_rn(x2, x2), __fmul_rn(x3, x3))),
        __fadd_rn(__fadd_rn(__fmul_rn(x4, x4), __fmul_rn(x5, x5)),
                  __fadd_rn(__fmul_rn(x6, x6), __fmul_rn(x7, x7))));
#pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) {
      ss = __fadd_rn(ss, __shfl_xor_sync(0xFFFFFFFFu, ss, mask));
    }
    if (lane == 0u) {
      s_reduce[warp_id] = ss;
    }
    __syncthreads();

    if (warp_id == 0u) {
      float v = (lane < num_warps) ? s_reduce[lane] : 0.0f;
#pragma unroll
      for (int mask = 8; mask > 0; mask >>= 1) {
        v = __fadd_rn(v, __shfl_xor_sync(0xFFFFFFFFu, v, mask));
      }
      if (lane == 0u) {
        s_reduce[16u] = rsqrtf(__fadd_rn(__fdiv_rn(v, static_cast<float>(H)), eps));
      }
    }
    __syncthreads();

    if constexpr (!kPreStagedPeer) {
      const bool is_last_row = (row + gdim >= M);
      if (is_last_row && tid == 0u) {
        const unsigned int prev = atomicAdd(cta_done_ptr, 1u);
        if (prev == gdim - 1u) {
          st_cg_u32(cta_done_ptr, 0u);
          st_cg_u64(call_epoch_ptr, e);
          __threadfence();
        }
      }
    }

    const float inv_rms = s_reduce[16u];
    out_u4[r_off + tid] = pack_f32x8_to_bf16_u4(
        __fmul_rn(__fmul_rn(x0, inv_rms), w0),
        __fmul_rn(__fmul_rn(x1, inv_rms), w1),
        __fmul_rn(__fmul_rn(x2, inv_rms), w2),
        __fmul_rn(__fmul_rn(x3, inv_rms), w3),
        __fmul_rn(__fmul_rn(x4, inv_rms), w4),
        __fmul_rn(__fmul_rn(x5, inv_rms), w5),
        __fmul_rn(__fmul_rn(x6, inv_rms), w6),
        __fmul_rn(__fmul_rn(x7, inv_rms), w7));
  }

#if __CUDA_ARCH__ >= 900
  if constexpr (kUsePdl) {
    asm volatile("griddepcontrol.launch_dependents;");
  }
#endif
}

template <bool kInputFp32, bool kUsePdl, bool kPreStagedPeer = false>
__global__ __launch_bounds__(256, 2) void tp2_ar_rmsnorm_general_kernel(
    const void* __restrict__ inp,
    const __nv_bfloat16* __restrict__ weight,
    __nv_bfloat16* __restrict__ out,
    uint4* __restrict__ local_buf,
    uint4* __restrict__ peer_buf,
    uint8_t* __restrict__ local_flags,
    uint8_t* __restrict__ peer_flags,
    uint64_t* __restrict__ call_epoch_ptr,
    uint32_t* __restrict__ cta_done_ptr,
    uint32_t slot_stride_packs,
    uint32_t row_offset,
    uint32_t chunk_rows,
    uint32_t H,
    float eps) {
  static_assert(!(kInputFp32 && kPreStagedPeer), "pre_staged_peer requires BF16 inp");
  extern __shared__ uint4 s_red_u4[];
  const uint32_t bid = static_cast<uint32_t>(blockIdx.x);
  const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
  const uint32_t bdim = static_cast<uint32_t>(blockDim.x);  // 256
  const uint32_t gdim = static_cast<uint32_t>(gridDim.x);
  const uint32_t h_u4 = H >> 3;
  const uint32_t lane = tid & 31u;
  const uint32_t warp_id = tid >> 5;
  const uint32_t num_warps = bdim >> 5;

  uint64_t* const local_flag = kPreStagedPeer
      ? reinterpret_cast<uint64_t*>(local_flags)
      : flag_ptr_for_cta(local_flags, static_cast<int>(bid));
  uint64_t* const peer_flag = kPreStagedPeer
      ? nullptr
      : flag_ptr_for_cta(peer_flags, static_cast<int>(bid));

  __shared__ uint64_t s_epoch;
  __shared__ float s_reduce[17];

#if __CUDA_ARCH__ >= 900
  if constexpr (kUsePdl) {
    asm volatile("griddepcontrol.wait;");
  }
#endif

  if (tid == 0u) {
    s_epoch = kPreStagedPeer
        ? ld_cg_u64(call_epoch_ptr)
        : (ld_cg_u64(call_epoch_ptr) + 1ull);
  }
  __syncthreads();

  const uint64_t e = s_epoch;
  const size_t slot_off =
      (e & 1ull) ? static_cast<size_t>(slot_stride_packs) : static_cast<size_t>(0);

  auto load_row_bf16_u4 = [&](uint32_t gr, uint32_t col_u4) -> uint4 {
    if constexpr (kInputFp32) {
      const float4* f4 = reinterpret_cast<const float4*>(inp) +
                         static_cast<size_t>(gr) * static_cast<size_t>(h_u4 * 2u) +
                         static_cast<size_t>(col_u4) * 2u;
      const float4 a = f4[0];
      const float4 b = f4[1];
      return pack_f32x8_to_bf16_u4(a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w);
    } else {
      const uint4* u4 = reinterpret_cast<const uint4*>(inp) +
                        static_cast<size_t>(gr) * static_cast<size_t>(h_u4);
      return u4[col_u4];
    }
  };

  // Phase 1: Push all rows owned by this CTA (skipped when pre-staged in producer epilogue).
  if constexpr (!kPreStagedPeer) {
    for (uint32_t lr = bid; lr < chunk_rows; lr += gdim) {
      const uint32_t gr = row_offset + lr;
      uint4* dst_row = peer_buf + slot_off + static_cast<size_t>(lr) * static_cast<size_t>(h_u4);
      for (uint32_t c = tid; c < h_u4; c += bdim) {
        st_wt_u4(dst_row + c, load_row_bf16_u4(gr, c));
      }
    }
    __syncthreads();
    if (tid == 0u) {
      st_rel_sys_u64(peer_flag, e);
      while (ld_acq_sys_u64(local_flag) < e) {
      }
    }
    __syncthreads();
  } else {
    if (tid == 0u) {
      while (ld_acq_sys_u64(local_flag) < e) {
      }
    }
    __syncthreads();
  }

  const uint4* const weight_u4 = reinterpret_cast<const uint4*>(weight);
  uint4* const out_u4 = reinterpret_cast<uint4*>(out);

  for (uint32_t lr = bid; lr < chunk_rows; lr += gdim) {
    const uint32_t gr = row_offset + lr;
    const uint4* peer_row =
        local_buf + slot_off + static_cast<size_t>(lr) * static_cast<size_t>(h_u4);
    uint4* out_row = out_u4 + static_cast<size_t>(gr) * static_cast<size_t>(h_u4);

    float ss = 0.0f;
    for (uint32_t c = tid; c < h_u4; c += bdim) {
      const uint4 red_u = add_bf16_u4(load_row_bf16_u4(gr, c), ld_cv_u4(peer_row + c));
      s_red_u4[c] = red_u;
      float x0, x1, x2, x3, x4, x5, x6, x7;
      unpack_bf16_u4_to_f32x8(red_u, x0, x1, x2, x3, x4, x5, x6, x7);
      ss = __fadd_rn(
          ss,
          __fadd_rn(
              __fadd_rn(__fadd_rn(__fmul_rn(x0, x0), __fmul_rn(x1, x1)),
                        __fadd_rn(__fmul_rn(x2, x2), __fmul_rn(x3, x3))),
              __fadd_rn(__fadd_rn(__fmul_rn(x4, x4), __fmul_rn(x5, x5)),
                        __fadd_rn(__fmul_rn(x6, x6), __fmul_rn(x7, x7)))));
    }
#pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) {
      ss = __fadd_rn(ss, __shfl_xor_sync(0xFFFFFFFFu, ss, mask));
    }
    if (lane == 0u) {
      s_reduce[warp_id] = ss;
    }
    __syncthreads();

    if (warp_id == 0u) {
      float v = (lane < num_warps) ? s_reduce[lane] : 0.0f;
#pragma unroll
      for (int mask = 8; mask > 0; mask >>= 1) {
        v = __fadd_rn(v, __shfl_xor_sync(0xFFFFFFFFu, v, mask));
      }
      if (lane == 0u) {
        s_reduce[16u] = rsqrtf(__fadd_rn(__fdiv_rn(v, static_cast<float>(H)), eps));
      }
    }
    __syncthreads();

    const float inv_rms = s_reduce[16u];
    for (uint32_t c = tid; c < h_u4; c += bdim) {
      float x0, x1, x2, x3, x4, x5, x6, x7;
      float w0, w1, w2, w3, w4, w5, w6, w7;
      unpack_bf16_u4_to_f32x8(s_red_u4[c], x0, x1, x2, x3, x4, x5, x6, x7);
      unpack_bf16_u4_to_f32x8(weight_u4[c], w0, w1, w2, w3, w4, w5, w6, w7);
      out_row[c] = pack_f32x8_to_bf16_u4(
          __fmul_rn(__fmul_rn(x0, inv_rms), w0),
          __fmul_rn(__fmul_rn(x1, inv_rms), w1),
          __fmul_rn(__fmul_rn(x2, inv_rms), w2),
          __fmul_rn(__fmul_rn(x3, inv_rms), w3),
          __fmul_rn(__fmul_rn(x4, inv_rms), w4),
          __fmul_rn(__fmul_rn(x5, inv_rms), w5),
          __fmul_rn(__fmul_rn(x6, inv_rms), w6),
          __fmul_rn(__fmul_rn(x7, inv_rms), w7));
    }
    __syncthreads();
  }

  if constexpr (!kPreStagedPeer) {
    __syncthreads();
    if (tid == 0u) {
      __threadfence();
      const unsigned int prev = atomicAdd(cta_done_ptr, 1u);
      if (prev == gdim - 1u) {
        st_cg_u32(cta_done_ptr, 0u);
        st_cg_u64(call_epoch_ptr, e);
        __threadfence();
      }
    }
  }
#if __CUDA_ARCH__ >= 900
  if constexpr (kUsePdl) {
    __syncthreads();
    asm volatile("griddepcontrol.launch_dependents;");
  }
#endif
}

// ============================================================================
// Wave B12 Kernel D2: Fused Decode L39 / MTP 1-Shot PCIe-IPC
//   BF16 AllReduce + Optional Residual Add/Store + RMSNorm -> BF16
//   Covers H=3072 (L39 final_norm & MTP eagle_linear / self_attn / mlp norms)
//   and H=768, M in [1..64], 100% CUDA-graph capture/replay safe, 0/0/0 spills!
// ============================================================================

template <bool kUsePdl, bool kPreStagedPeer = false>
__global__ __launch_bounds__(512, 2) void tp2_ar_add_rmsnorm_1shot_fast_kernel(
    const __nv_bfloat16* inp,
    const __nv_bfloat16* __restrict__ weight,
    const __nv_bfloat16* residual_in,
    __nv_bfloat16* residual_out,
    __nv_bfloat16* out,
    uint4* __restrict__ local_buf,
    uint4* __restrict__ peer_buf,
    uint8_t* __restrict__ local_flags,
    uint8_t* __restrict__ peer_flags,
    uint64_t* __restrict__ call_epoch_ptr,
    uint32_t* __restrict__ cta_done_ptr,
    uint32_t slot_stride_packs,
    uint32_t M,
    uint32_t H,
    float eps) {
  const uint32_t bid = static_cast<uint32_t>(blockIdx.x);
  const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
  const uint32_t bdim = static_cast<uint32_t>(blockDim.x);  // == H / 8
  const uint32_t gdim = static_cast<uint32_t>(gridDim.x);
  const uint32_t h_u4 = bdim;
  const uint32_t lane = tid & 31u;
  const uint32_t warp_id = tid >> 5;
  const uint32_t num_warps = bdim >> 5;

  uint64_t* const local_flag = kPreStagedPeer
      ? reinterpret_cast<uint64_t*>(local_flags)
      : flag_ptr_for_cta(local_flags, static_cast<int>(bid));
  uint64_t* const peer_flag = kPreStagedPeer
      ? nullptr
      : flag_ptr_for_cta(peer_flags, static_cast<int>(bid));

  __shared__ float s_reduce[17];

#if __CUDA_ARCH__ >= 900
  if constexpr (kUsePdl) {
    asm volatile("griddepcontrol.wait;");
  }
#endif

  const uint4* inp_u4 = reinterpret_cast<const uint4*>(inp);
  const uint4* res_in_u4 = reinterpret_cast<const uint4*>(residual_in);
  uint4* res_out_u4 = reinterpret_cast<uint4*>(residual_out);
  uint4* out_u4 = reinterpret_cast<uint4*>(out);

  // Phase 1: Immediate PCIe push + release CTA flag (0 pre-push barriers!).
  const uint64_t e = kPreStagedPeer
      ? ld_cg_u64(call_epoch_ptr)
      : (ld_cg_u64(call_epoch_ptr) + 1ull);
  const size_t slot_off =
      (e & 1ull) ? static_cast<size_t>(slot_stride_packs) : static_cast<size_t>(0);

  const size_t row0_off = static_cast<size_t>(bid) * static_cast<size_t>(h_u4);
  uint4 local_u0{};
  if constexpr (!kPreStagedPeer) {
    local_u0 = inp_u4[row0_off + tid];
    st_wt_u4(peer_buf + slot_off + row0_off + tid, local_u0);
    for (uint32_t row = bid + gdim; row < M; row += gdim) {
      const size_t r_off = static_cast<size_t>(row) * static_cast<size_t>(h_u4);
      st_wt_u4(peer_buf + slot_off + r_off + tid, inp_u4[r_off + tid]);
    }
    __syncthreads();
    if (tid == 0u) {
      st_rel_sys_u64(peer_flag, e);
    }
  }

  // Phase 2 (overlapped with PCIe flight): preload weight (& local_u0) & prefetch residual_in!
  uint4 w_u4{};
  if (tid != 0u) {
    w_u4 = reinterpret_cast<const uint4*>(weight)[tid];
    if (res_in_u4 != nullptr) {
      prefetch_l1(res_in_u4 + row0_off + tid);
    }
    if constexpr (kPreStagedPeer) {
      local_u0 = inp_u4[row0_off + tid];
    }
  }
  if (tid == 0u) {
    while (ld_acq_sys_u64(local_flag) < e) {
    }
    w_u4 = reinterpret_cast<const uint4*>(weight)[0];
    if constexpr (kPreStagedPeer) {
      local_u0 = inp_u4[row0_off + 0u];
    }
  }
  __syncthreads();

  // Phase 3: Exact IEEE BF16 AR (+ residual_in -> residual_out) + FP32 RMSNorm + epoch retire.
  for (uint32_t row = bid; row < M; row += gdim) {
    const size_t r_off = static_cast<size_t>(row) * static_cast<size_t>(h_u4);
    const uint4 local_u = (row == bid) ? local_u0 : inp_u4[r_off + tid];
    const uint4 peer_u = ld_cv_u4(local_buf + slot_off + r_off + tid);
    uint4 sum_u = add_bf16_u4(local_u, peer_u);
    if (res_in_u4 != nullptr) {
      sum_u = add_bf16_u4(sum_u, res_in_u4[r_off + tid]);
    }
    if (res_out_u4 != nullptr) {
      res_out_u4[r_off + tid] = sum_u;
    }

    float x0, x1, x2, x3, x4, x5, x6, x7;
    unpack_bf16_u4_to_f32x8(sum_u, x0, x1, x2, x3, x4, x5, x6, x7);

    float ss = __fadd_rn(
        __fadd_rn(__fadd_rn(__fmul_rn(x0, x0), __fmul_rn(x1, x1)),
                  __fadd_rn(__fmul_rn(x2, x2), __fmul_rn(x3, x3))),
        __fadd_rn(__fadd_rn(__fmul_rn(x4, x4), __fmul_rn(x5, x5)),
                  __fadd_rn(__fmul_rn(x6, x6), __fmul_rn(x7, x7))));
#pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) {
      ss = __fadd_rn(ss, __shfl_xor_sync(0xFFFFFFFFu, ss, mask));
    }
    if (lane == 0u) {
      s_reduce[warp_id] = ss;
    }
    __syncthreads();

    if (warp_id == 0u) {
      float v = (lane < num_warps) ? s_reduce[lane] : 0.0f;
#pragma unroll
      for (int mask = 8; mask > 0; mask >>= 1) {
        v = __fadd_rn(v, __shfl_xor_sync(0xFFFFFFFFu, v, mask));
      }
      if (lane == 0u) {
        s_reduce[16u] = rsqrtf(__fadd_rn(__fdiv_rn(v, static_cast<float>(H)), eps));
      }
    }
    __syncthreads();

    if constexpr (!kPreStagedPeer) {
      const bool is_last_row = (row + gdim >= M);
      if (is_last_row && tid == 0u) {
        const unsigned int prev = atomicAdd(cta_done_ptr, 1u);
        if (prev == gdim - 1u) {
          st_cg_u32(cta_done_ptr, 0u);
          st_cg_u64(call_epoch_ptr, e);
          __threadfence();
        }
      }
    }

    const float inv_rms = s_reduce[16u];
    float w0, w1, w2, w3, w4, w5, w6, w7;
    unpack_bf16_u4_to_f32x8(w_u4, w0, w1, w2, w3, w4, w5, w6, w7);
    out_u4[r_off + tid] = pack_f32x8_to_bf16_u4(
        __fmul_rn(__fmul_rn(x0, inv_rms), w0),
        __fmul_rn(__fmul_rn(x1, inv_rms), w1),
        __fmul_rn(__fmul_rn(x2, inv_rms), w2),
        __fmul_rn(__fmul_rn(x3, inv_rms), w3),
        __fmul_rn(__fmul_rn(x4, inv_rms), w4),
        __fmul_rn(__fmul_rn(x5, inv_rms), w5),
        __fmul_rn(__fmul_rn(x6, inv_rms), w6),
        __fmul_rn(__fmul_rn(x7, inv_rms), w7));
  }

#if __CUDA_ARCH__ >= 900
  if constexpr (kUsePdl) {
    asm volatile("griddepcontrol.launch_dependents;");
  }
#endif
}

template <bool kUsePdl, bool kPreStagedPeer = false>
__global__ __launch_bounds__(256, 2) void tp2_ar_add_rmsnorm_general_kernel(
    const __nv_bfloat16* inp,
    const __nv_bfloat16* __restrict__ weight,
    const __nv_bfloat16* residual_in,
    __nv_bfloat16* residual_out,
    __nv_bfloat16* out,
    uint4* __restrict__ local_buf,
    uint4* __restrict__ peer_buf,
    uint8_t* __restrict__ local_flags,
    uint8_t* __restrict__ peer_flags,
    uint64_t* __restrict__ call_epoch_ptr,
    uint32_t* __restrict__ cta_done_ptr,
    uint32_t slot_stride_packs,
    uint32_t row_offset,
    uint32_t chunk_rows,
    uint32_t H,
    float eps) {
  extern __shared__ uint4 s_red_u4[];
  const uint32_t bid = static_cast<uint32_t>(blockIdx.x);
  const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
  const uint32_t bdim = static_cast<uint32_t>(blockDim.x);  // 256
  const uint32_t gdim = static_cast<uint32_t>(gridDim.x);
  const uint32_t h_u4 = H >> 3;
  const uint32_t lane = tid & 31u;
  const uint32_t warp_id = tid >> 5;
  const uint32_t num_warps = bdim >> 5;

  uint64_t* const local_flag = kPreStagedPeer
      ? reinterpret_cast<uint64_t*>(local_flags)
      : flag_ptr_for_cta(local_flags, static_cast<int>(bid));
  uint64_t* const peer_flag = kPreStagedPeer
      ? nullptr
      : flag_ptr_for_cta(peer_flags, static_cast<int>(bid));

  __shared__ uint64_t s_epoch;
  __shared__ float s_reduce[17];

#if __CUDA_ARCH__ >= 900
  if constexpr (kUsePdl) {
    asm volatile("griddepcontrol.wait;");
  }
#endif

  if (tid == 0u) {
    s_epoch = kPreStagedPeer
        ? ld_cg_u64(call_epoch_ptr)
        : (ld_cg_u64(call_epoch_ptr) + 1ull);
  }
  __syncthreads();

  const uint64_t e = s_epoch;
  const size_t slot_off =
      (e & 1ull) ? static_cast<size_t>(slot_stride_packs) : static_cast<size_t>(0);

  const uint4* inp_u4 = reinterpret_cast<const uint4*>(inp);
  const uint4* res_in_u4 = reinterpret_cast<const uint4*>(residual_in);
  uint4* res_out_u4 = reinterpret_cast<uint4*>(residual_out);
  const uint4* weight_u4 = reinterpret_cast<const uint4*>(weight);
  uint4* out_u4 = reinterpret_cast<uint4*>(out);

  if constexpr (!kPreStagedPeer) {
    for (uint32_t lr = bid; lr < chunk_rows; lr += gdim) {
      const uint32_t gr = row_offset + lr;
      const uint4* src_row = inp_u4 + static_cast<size_t>(gr) * static_cast<size_t>(h_u4);
      uint4* dst_row = peer_buf + slot_off + static_cast<size_t>(lr) * static_cast<size_t>(h_u4);
      for (uint32_t c = tid; c < h_u4; c += bdim) {
        st_wt_u4(dst_row + c, src_row[c]);
      }
    }
    __syncthreads();
    if (tid == 0u) {
      st_rel_sys_u64(peer_flag, e);
      while (ld_acq_sys_u64(local_flag) < e) {
      }
    }
    __syncthreads();
  } else {
    if (tid == 0u) {
      while (ld_acq_sys_u64(local_flag) < e) {
      }
    }
    __syncthreads();
  }

  for (uint32_t lr = bid; lr < chunk_rows; lr += gdim) {
    const uint32_t gr = row_offset + lr;
    const size_t r_off = static_cast<size_t>(gr) * static_cast<size_t>(h_u4);
    const uint4* loc_row = inp_u4 + r_off;
    const uint4* peer_row =
        local_buf + slot_off + static_cast<size_t>(lr) * static_cast<size_t>(h_u4);
    const uint4* rin_row = (res_in_u4 != nullptr) ? (res_in_u4 + r_off) : nullptr;
    uint4* rout_row = (res_out_u4 != nullptr) ? (res_out_u4 + r_off) : nullptr;
    uint4* out_row = out_u4 + r_off;

    float ss = 0.0f;
    for (uint32_t c = tid; c < h_u4; c += bdim) {
      uint4 sum_u = add_bf16_u4(loc_row[c], ld_cv_u4(peer_row + c));
      if (rin_row != nullptr) {
        sum_u = add_bf16_u4(sum_u, rin_row[c]);
      }
      if (rout_row != nullptr) {
        rout_row[c] = sum_u;
      }
      s_red_u4[c] = sum_u;
      float x0, x1, x2, x3, x4, x5, x6, x7;
      unpack_bf16_u4_to_f32x8(sum_u, x0, x1, x2, x3, x4, x5, x6, x7);
      ss = __fadd_rn(
          ss,
          __fadd_rn(
              __fadd_rn(__fadd_rn(__fmul_rn(x0, x0), __fmul_rn(x1, x1)),
                        __fadd_rn(__fmul_rn(x2, x2), __fmul_rn(x3, x3))),
              __fadd_rn(__fadd_rn(__fmul_rn(x4, x4), __fmul_rn(x5, x5)),
                        __fadd_rn(__fmul_rn(x6, x6), __fmul_rn(x7, x7)))));
    }
#pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) {
      ss = __fadd_rn(ss, __shfl_xor_sync(0xFFFFFFFFu, ss, mask));
    }
    if (lane == 0u) {
      s_reduce[warp_id] = ss;
    }
    __syncthreads();

    if (warp_id == 0u) {
      float v = (lane < num_warps) ? s_reduce[lane] : 0.0f;
#pragma unroll
      for (int mask = 8; mask > 0; mask >>= 1) {
        v = __fadd_rn(v, __shfl_xor_sync(0xFFFFFFFFu, v, mask));
      }
      if (lane == 0u) {
        s_reduce[16u] = rsqrtf(__fadd_rn(__fdiv_rn(v, static_cast<float>(H)), eps));
      }
    }
    __syncthreads();

    const float inv_rms = s_reduce[16u];
    for (uint32_t c = tid; c < h_u4; c += bdim) {
      float x0, x1, x2, x3, x4, x5, x6, x7;
      float w0, w1, w2, w3, w4, w5, w6, w7;
      unpack_bf16_u4_to_f32x8(s_red_u4[c], x0, x1, x2, x3, x4, x5, x6, x7);
      unpack_bf16_u4_to_f32x8(weight_u4[c], w0, w1, w2, w3, w4, w5, w6, w7);
      out_row[c] = pack_f32x8_to_bf16_u4(
          __fmul_rn(__fmul_rn(x0, inv_rms), w0),
          __fmul_rn(__fmul_rn(x1, inv_rms), w1),
          __fmul_rn(__fmul_rn(x2, inv_rms), w2),
          __fmul_rn(__fmul_rn(x3, inv_rms), w3),
          __fmul_rn(__fmul_rn(x4, inv_rms), w4),
          __fmul_rn(__fmul_rn(x5, inv_rms), w5),
          __fmul_rn(__fmul_rn(x6, inv_rms), w6),
          __fmul_rn(__fmul_rn(x7, inv_rms), w7));
    }
    __syncthreads();
  }

  if constexpr (!kPreStagedPeer) {
    __syncthreads();
    if (tid == 0u) {
      __threadfence();
      const unsigned int prev = atomicAdd(cta_done_ptr, 1u);
      if (prev == gdim - 1u) {
        st_cg_u32(cta_done_ptr, 0u);
        st_cg_u64(call_epoch_ptr, e);
        __threadfence();
      }
    }
  }
#if __CUDA_ARCH__ >= 900
  if constexpr (kUsePdl) {
    __syncthreads();
    asm volatile("griddepcontrol.launch_dependents;");
  }
#endif
}

// ============================================================================
// Launch helpers & Peer Access helper
// ============================================================================

static bool enable_peer_access(int peer_device) {
  int cur_dev = -1;
  cudaError_t err = cudaGetDevice(&cur_dev);
  TORCH_CHECK(err == cudaSuccess, "cudaGetDevice failed: ", cudaGetErrorString(err));
  if (cur_dev == peer_device) return false;

  int can_access = 0;
  err = cudaDeviceCanAccessPeer(&can_access, cur_dev, peer_device);
  TORCH_CHECK(err == cudaSuccess, "cudaDeviceCanAccessPeer failed: ", cudaGetErrorString(err));
  if (!can_access) return false;

  err = cudaDeviceEnablePeerAccess(peer_device, 0);
  if (err == cudaErrorPeerAccessAlreadyEnabled) {
    cudaGetLastError();  // clear sticky error
    return true;
  }
  TORCH_CHECK(err == cudaSuccess, "cudaDeviceEnablePeerAccess failed: ", cudaGetErrorString(err));
  return true;
}

static inline int64_t parse_env_i64(const char* name, int64_t default_val) {
  const char* raw = std::getenv(name);
  if (raw == nullptr || raw[0] == '\0') return default_val;
  errno = 0;
  char* end = nullptr;
  const long long v = std::strtoll(raw, &end, 10);
  if (errno == ERANGE || end == raw || v <= 0) return default_val;
  while (*end != '\0' && std::isspace(static_cast<unsigned char>(*end))) {
    ++end;
  }
  if (*end != '\0') return default_val;
  return static_cast<int64_t>(v);
}

static inline void check_storage_overlap(
    const char* name,
    const torch::Tensor& inp,
    const torch::Tensor& out,
    bool allow_exact_inplace) {
  const int64_t inp_numel = inp.numel();
  const int64_t out_numel = out.numel();
  if (inp_numel <= 0 || out_numel <= 0) return;
  if (inp.device() != out.device()) return;

  const size_t inp_bytes =
      static_cast<size_t>(inp_numel) * static_cast<size_t>(inp.element_size());
  const size_t out_bytes =
      static_cast<size_t>(out_numel) * static_cast<size_t>(out.element_size());
  const uintptr_t inp_start = reinterpret_cast<uintptr_t>(inp.data_ptr());
  const uintptr_t out_start = reinterpret_cast<uintptr_t>(out.data_ptr());

  const bool exact_inplace = (inp_start == out_start) && (inp_bytes == out_bytes);
  if (exact_inplace) {
    TORCH_CHECK(
        allow_exact_inplace,
        name, " does not support in-place / overlapping input and output tensors");
    return;
  }

  const bool overlaps =
      (inp_start < out_start)
          ? ((out_start - inp_start) < inp_bytes)
          : ((inp_start - out_start) < out_bytes);
  TORCH_CHECK(
      !overlaps,
      name, " does not support partially overlapping input and output tensors");
}

// Green-Context-friendly shape-aware block count for BF16/INT8 AllReduce on SM120 (170 SMs):
//   - Decode / small-M (< 128 KiB default, overridable via
//     FLAN_ML5_PCIE_BULK_AR_DECODE_MAX_BYTES):
//     defaults to 26 CTAs (exact 170 - 144 free SMs beside Green Context 144),
//     overridable via FLAN_ML5_PCIE_BULK_AR_DECODE_BLOCKS (e.g. 24/26/32) or
//     legacy FLAN_ML5_PCIE_BULK_AR_BLOCKS.
//   - Medium-M (128 KiB <= total_bytes <= 512 KiB, c8/c16 sweet spot):
//     defaults to 48 CTAs (measured c8 18.4 -> 10.1 us, c16 25.4 -> 17.9 us).
//   - Bulk prefill (> 512 KiB, incl. [1024..8192, 3072]):
//     defaults to 64 CTAs (optimal SM BF16 PCIe Gen5 x8 saturation).
//   - Phase-specific overrides (DECODE_BLOCKS / PREFILL_BLOCKS) take priority over
//     global FLAN_ML5_PCIE_BULK_AR_BLOCKS when user_blocks == 0 (or matches global env).
//     Explicit caller user_blocks > 0 is respected verbatim.
static inline int choose_ar_blocks(int64_t total_bytes, int64_t total_items, int user_blocks) {
  const int64_t env_decode_max =
      parse_env_i64("FLAN_ML5_PCIE_BULK_AR_DECODE_MAX_BYTES", 0ll);
  const int64_t decode_max_bytes = (env_decode_max > 0ll) ? env_decode_max : 131072ll;
  const bool is_decode_env = (total_bytes <= decode_max_bytes);
  const bool is_decode =
      (env_decode_max > 0ll) ? is_decode_env : (total_bytes < 131072ll);
  const int64_t env_global = parse_env_i64("FLAN_ML5_PCIE_BULK_AR_BLOCKS", 0ll);
  const int64_t env_decode = parse_env_i64("FLAN_ML5_PCIE_BULK_AR_DECODE_BLOCKS", 0ll);
  const int64_t env_prefill = parse_env_i64("FLAN_ML5_PCIE_BULK_AR_PREFILL_BLOCKS", 0ll);

  int64_t blocks = static_cast<int64_t>(user_blocks);
  if (blocks > 0) {
    if (is_decode_env && env_decode > 0 && env_global > 0 && blocks == env_global) {
      blocks = env_decode;
    } else if (!is_decode_env && env_prefill > 0 && env_global > 0 && blocks == env_global) {
      blocks = env_prefill;
    }
  } else {
    if (is_decode_env && env_decode > 0) {
      blocks = env_decode;
    } else if (is_decode_env && env_global > 0) {
      blocks = env_global;
    } else if (is_decode) {
      blocks = 26;
    } else if (!is_decode_env && env_prefill > 0) {
      blocks = env_prefill;
    } else if (env_global > 0) {
      blocks = env_global;
    } else {
      blocks = (total_bytes <= 524288ll) ? 48 : 64;
    }
  }

  static constexpr int64_t kMaxArCTAs = 128ll;
  blocks = std::max<int64_t>(
      1, std::min<int64_t>(blocks, std::min<int64_t>(static_cast<int64_t>(kMaxCTAs), kMaxArCTAs)));
  if (total_items > 0 && blocks > total_items) {
    blocks = total_items;
  }
  return static_cast<int>(std::max<int64_t>(1, blocks));
}

static inline int choose_dma_sm_blocks(
    int64_t chunk_bytes, int64_t work_items, int user_blocks) {
  int64_t blocks = static_cast<int64_t>(user_blocks);
  if (blocks <= 0) {
    const int64_t env_blk = parse_env_i64("FLAN_ML5_DMA_SM_BLOCKS", 0ll);
    if (env_blk > 0ll && chunk_bytes > 1048576ll) {
      blocks = env_blk;
    } else {
      blocks = (chunk_bytes <= 262144ll) ? 32ll : ((chunk_bytes <= 1048576ll) ? 64ll : 170ll);
    }
  }
  blocks = std::max<int64_t>(1ll, std::min<int64_t>(blocks, 512ll));
  if (work_items > 0ll && blocks > work_items) {
    blocks = work_items;
  }
  return static_cast<int>(std::max<int64_t>(1ll, blocks));
}

static int resolve_ar_blocks(int64_t total_bytes, int64_t total_items = 0, int user_blocks = 0) {
  return choose_ar_blocks(total_bytes, total_items, user_blocks);
}

static inline int choose_blocks(int64_t total_bytes, int64_t total_packs, int user_blocks) {
  int blocks = user_blocks;
  if (blocks <= 0) {
    if (total_bytes <= 65536) {
      blocks = 16;
    } else if (total_bytes <= 524288) {
      blocks = 32;
    } else {
      blocks = 64;
    }
  }
  blocks = std::max(1, std::min(blocks, kMaxCTAs));
  if (total_packs > 0 && static_cast<int64_t>(blocks) > total_packs) {
    blocks = static_cast<int>(total_packs);
  }
  return std::max(1, blocks);
}

static inline int validate_threads(int threads) {
  TORCH_CHECK(
      threads == 128 || threads == 256 || threads == 512,
      "threads must be 128, 256, or 512, got ", threads);
  return threads;
}

template <typename KernelFn, typename... Args>
static inline void launch_maybe_pdl_smem(
    KernelFn kernel,
    int blocks,
    int threads,
    size_t dynamic_smem_bytes,
    cudaStream_t stream,
    bool enable_pdl,
    Args... args) {
  if (dynamic_smem_bytes > 48u * 1024u) {
    cudaError_t attr_err = cudaFuncSetAttribute(
        kernel,
        cudaFuncAttributeMaxDynamicSharedMemorySize,
        static_cast<int>(dynamic_smem_bytes));
    TORCH_CHECK(
        attr_err == cudaSuccess,
        "cudaFuncSetAttribute(MaxDynamicSharedMemorySize) failed: ",
        cudaGetErrorString(attr_err));
  }
#if CUDART_VERSION >= 12000
  if (enable_pdl) {
    cudaLaunchAttribute attr[1];
    attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr[0].val.programmaticStreamSerializationAllowed = 1;
    cudaLaunchConfig_t cfg{};
    cfg.gridDim = dim3(static_cast<unsigned int>(blocks));
    cfg.blockDim = dim3(static_cast<unsigned int>(threads));
    cfg.dynamicSmemBytes = dynamic_smem_bytes;
    cfg.stream = stream;
    cfg.attrs = attr;
    cfg.numAttrs = 1;
    cudaError_t err = cudaLaunchKernelEx(&cfg, kernel, args...);
    TORCH_CHECK(err == cudaSuccess, "cudaLaunchKernelEx failed: ", cudaGetErrorString(err));
    return;
  }
#endif
  kernel<<<
      static_cast<unsigned int>(blocks),
      static_cast<unsigned int>(threads),
      dynamic_smem_bytes,
      stream>>>(args...);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

template <typename KernelFn, typename... Args>
static inline void launch_maybe_pdl(
    KernelFn kernel,
    int blocks,
    int threads,
    cudaStream_t stream,
    bool enable_pdl,
    Args... args) {
  launch_maybe_pdl_smem(kernel, blocks, threads, 0u, stream, enable_pdl, args...);
}

// ============================================================================
// Async Split Prefill CE-DMA Handle (Wave B11 / B12 2-Slot FIFO Queue)
//   Keeps input tensor alive across submit -> overlapped compute -> finish.
//   Supports up to 2 concurrent single-slot in-flight async ops in strict FIFO
//   order (e.g., 2-microbatch ping-pong: submit(mb0) -> submit(mb1) ->
//   finish(mb0) -> finish(mb1) with [1536, 3072] BF12 = 7.17 MiB <= 8 MiB slot).
// ============================================================================

enum class AsyncDmaKind : int {
  kNone = 0,
  kBf16Ar = 1,
  kWideNorm = 2,
  kRmsNorm = 3,
};

struct AsyncDmaHandle {
  uint64_t token = 0ull;
  AsyncDmaKind kind = AsyncDmaKind::kNone;
  bool use_bf12 = true;
  bool aligned = true;
  bool consumed = false;
  bool captured = false;
  unsigned long long capture_id = 0ull;
  cudaStream_t capture_stream = nullptr;
  int start_slot = 0;
  int slots_reserved = 0;
  int64_t num_chunks = 0;
  int64_t prefetched_chunks = 0;
  int64_t chunk_step = 0;  // elements (kBf16Ar) or rows (kWideNorm / kRmsNorm)
  int64_t numel = 0;
  int64_t M = 0;
  int64_t H = 0;
  int64_t slice_offset = 0;
  int64_t slice_rows = 0;
  int blocks = 0;
  int threads = 256;
  torch::Tensor inp_ref;

  int kind_int() const { return static_cast<int>(kind); }
};

// ============================================================================
// PcieTp2Workspace: Raw cudaMalloc IPC slab (Level-2 sleep/wake safe)
// ============================================================================

class PcieTp2Workspace {
 public:
  PcieTp2Workspace(int rank, int peer_device, int64_t slot_bytes = kDefaultSlotBytes)
      : rank_(rank), peer_device_(peer_device) {
    TORCH_CHECK(rank_ == 0 || rank_ == 1, "TP=2 workspace requires rank 0 or 1, got ", rank_);
    TORCH_CHECK(
        slot_bytes >= static_cast<int64_t>(kMinSlotBytes) && slot_bytes <= kMaxSlotBytes,
        "slot_bytes must be in [", kMinSlotBytes, ", ", kMaxSlotBytes, "], got ", slot_bytes);
    TORCH_CHECK(
        (slot_bytes % 4096ll) == 0,
        "slot_bytes must be a multiple of 4096, got ", slot_bytes);

    const uint64_t sb_u64 = static_cast<uint64_t>(slot_bytes);
    const uint64_t stride_packs_u64 = sb_u64 / 16ull;
    TORCH_CHECK(
        stride_packs_u64 <= static_cast<uint64_t>(std::numeric_limits<uint32_t>::max()),
        "slot_stride_packs exceeds uint32_t for slot_bytes=", slot_bytes);
    const uint64_t overhead_bytes =
        static_cast<uint64_t>(kReadyRegionBytes) + static_cast<uint64_t>(kMetaRegionBytes);
    TORCH_CHECK(
        sb_u64 <= (static_cast<uint64_t>(std::numeric_limits<size_t>::max()) - overhead_bytes) / 2ull,
        "total_slab_bytes overflow for slot_bytes=", slot_bytes);

    cudaError_t err = cudaGetDevice(&device_);
    TORCH_CHECK(err == cudaSuccess, "cudaGetDevice failed: ", cudaGetErrorString(err));
    TORCH_CHECK(peer_device_ != device_, "peer_device must differ from current device");

    int optin_smem = 0;
    cudaError_t smem_err =
        cudaDeviceGetAttribute(&optin_smem, cudaDevAttrMaxSharedMemoryPerBlockOptin, device_);
    if (smem_err == cudaSuccess && optin_smem > 0) {
      max_optin_smem_ = static_cast<size_t>(optin_smem);
    } else {
      max_optin_smem_ = 48u * 1024u;
    }

    p2p_enabled_ = enable_peer_access(peer_device_);
    TORCH_CHECK(
        p2p_enabled_,
        "CUDA P2P access from device ", device_, " to ", peer_device_, " is not available");

    slot_bytes_ = static_cast<size_t>(sb_u64);
    slot_stride_packs_ = static_cast<uint32_t>(stride_packs_u64);
    total_slab_bytes_ = 2u * slot_bytes_ + kReadyRegionBytes + kMetaRegionBytes;

    // Allocate via raw cudaMalloc (NEVER CuMemAllocator / caching allocator)
    // so vLLM Level-2 sleep/wake never unmaps the peer IPC handle.
    void* raw = nullptr;
    err = cudaMalloc(&raw, total_slab_bytes_);
    TORCH_CHECK(err == cudaSuccess, "cudaMalloc IPC slab failed: ", cudaGetErrorString(err));
    err = cudaMemset(raw, 0, total_slab_bytes_);
    if (err != cudaSuccess) {
      cudaFree(raw);
      TORCH_CHECK(false, "cudaMemset IPC slab failed: ", cudaGetErrorString(err));
    }

    local_slab_ = static_cast<uint8_t*>(raw);
    err = cudaIpcGetMemHandle(&local_handle_, local_slab_);
    if (err != cudaSuccess) {
      cudaFree(local_slab_);
      local_slab_ = nullptr;
      TORCH_CHECK(false, "cudaIpcGetMemHandle failed: ", cudaGetErrorString(err));
    }

    // Allocate raw cudaMalloc scratch for fused dist_stochastic_mtp_sample (M <= 256).
    // Raw cudaMalloc (never CuMemAllocator) keeps this 100% Level-2 sleep & CUDA-graph safe.
    sample_scratch_bytes_ = compute_sample_scratch_bytes(kMaxSampleScratchM);
    void* scratch_raw = nullptr;
    err = cudaMalloc(&scratch_raw, sample_scratch_bytes_);
    if (err != cudaSuccess) {
      close_noexcept();
      TORCH_CHECK(false, "cudaMalloc sample_scratch failed: ", cudaGetErrorString(err));
    }
    sample_scratch_ = static_cast<uint8_t*>(scratch_raw);

    // Dedicated highest-priority non-blocking DMA stream & lightweight events for
    // multi-chunk overlapped Copy-Engine DMA + SM reduce (CUDA-graph fork/join safe).
    int least_prio = 0;
    int greatest_prio = 0;
    err = cudaDeviceGetStreamPriorityRange(&least_prio, &greatest_prio);
    if (err != cudaSuccess) {
      close_noexcept();
      TORCH_CHECK(false, "cudaDeviceGetStreamPriorityRange failed: ", cudaGetErrorString(err));
    }
    err = cudaStreamCreateWithPriority(&dma_stream_, cudaStreamNonBlocking, greatest_prio);
    if (err != cudaSuccess) {
      close_noexcept();
      TORCH_CHECK(false, "cudaStreamCreateWithPriority(dma_stream) failed: ", cudaGetErrorString(err));
    }
    err = cudaEventCreateWithFlags(&ev_compute_to_dma_, cudaEventDisableTiming);
    if (err != cudaSuccess) {
      close_noexcept();
      TORCH_CHECK(
          false, "cudaEventCreateWithFlags(ev_compute_to_dma) failed: ", cudaGetErrorString(err));
    }
    err = cudaEventCreateWithFlags(&ev_dma_to_compute_, cudaEventDisableTiming);
    if (err != cudaSuccess) {
      close_noexcept();
      TORCH_CHECK(
          false, "cudaEventCreateWithFlags(ev_dma_to_compute) failed: ", cudaGetErrorString(err));
    }
    for (int i = 0; i < 2; ++i) {
      err = cudaStreamCreateWithPriority(&pack_stream_[i], cudaStreamNonBlocking, greatest_prio);
      if (err != cudaSuccess) {
        close_noexcept();
        TORCH_CHECK(
            false, "cudaStreamCreateWithPriority(pack_stream) failed: ", cudaGetErrorString(err));
      }
      err = cudaEventCreateWithFlags(&ev_pre_pack_[i], cudaEventDisableTiming);
      if (err != cudaSuccess) {
        close_noexcept();
        TORCH_CHECK(
            false, "cudaEventCreateWithFlags(ev_pre_pack) failed: ", cudaGetErrorString(err));
      }
      err = cudaEventCreateWithFlags(&ev_pack_done_[i], cudaEventDisableTiming);
      if (err != cudaSuccess) {
        close_noexcept();
        TORCH_CHECK(
            false, "cudaEventCreateWithFlags(ev_pack_done) failed: ", cudaGetErrorString(err));
      }
      err = cudaEventCreateWithFlags(&ev_pack_slot_free_[i], cudaEventDisableTiming);
      if (err != cudaSuccess) {
        close_noexcept();
        TORCH_CHECK(
            false,
            "cudaEventCreateWithFlags(ev_pack_slot_free) failed: ",
            cudaGetErrorString(err));
      }
      err = cudaEventCreateWithFlags(&ev_pack_slot_free_cap_[i], cudaEventDisableTiming);
      if (err != cudaSuccess) {
        close_noexcept();
        TORCH_CHECK(
            false,
            "cudaEventCreateWithFlags(ev_pack_slot_free_cap) failed: ",
            cudaGetErrorString(err));
      }
      err = cudaEventCreateWithFlags(&ev_dma_slot_done_[i], cudaEventDisableTiming);
      if (err != cudaSuccess) {
        close_noexcept();
        TORCH_CHECK(
            false,
            "cudaEventCreateWithFlags(ev_dma_slot_done) failed: ",
            cudaGetErrorString(err));
      }
      pack_slot_event_recorded_[i] = false;
      pack_slot_cap_recorded_[i] = false;
      pack_slot_cap_id_[i] = 0ull;
    }

    // Local-only (non-IPC) double-buffered staging for BF12-Wire pack (capped at 24 MiB/slot;
    // raw cudaMalloc so Level-2 sleep/wake & CUDA graphs remain 100% safe, zero IPC VRAM bloat).
    local_dma_pack_slot_bytes_ = std::min<size_t>(slot_bytes_, 24u * 1024u * 1024u);
    void* pack_raw = nullptr;
    err = cudaMalloc(&pack_raw, 2u * local_dma_pack_slot_bytes_);
    if (err != cudaSuccess) {
      close_noexcept();
      TORCH_CHECK(false, "cudaMalloc local_dma_pack_buf failed: ", cudaGetErrorString(err));
    }
    local_dma_pack_buf_ = static_cast<uint8_t*>(pack_raw);
    err = cudaMemset(local_dma_pack_buf_, 0, 64u);
    if (err == cudaSuccess) {
      err = cudaMemset(local_dma_pack_buf_ + local_dma_pack_slot_bytes_, 0, 64u);
    }
    if (err != cudaSuccess) {
      close_noexcept();
      TORCH_CHECK(false, "cudaMemset local_dma_pack_buf hdr failed: ", cudaGetErrorString(err));
    }
  }

  ~PcieTp2Workspace() {
    close_noexcept();
  }

  PcieTp2Workspace(const PcieTp2Workspace&) = delete;
  PcieTp2Workspace& operator=(const PcieTp2Workspace&) = delete;

  py::bytes get_ipc_handle() const {
    TORCH_CHECK(local_slab_ != nullptr, "Workspace is closed");
    return py::bytes(
        reinterpret_cast<const char*>(&local_handle_), sizeof(cudaIpcMemHandle_t));
  }

  // Single-stream ownership contract (P0-3 / P0-6):
  //   Each PcieTp2Workspace owns one 2-slot IPC slab + monotonic call_epoch/flags and
  //   serves strictly serialized TP=2 collectives on one active CUDA stream at a time.
  //   Peer IPC binding is write-once (reconnecting or resetting epoch on a connected
  //   workspace is prohibited because captured CUDA graphs bake peer_slab_ addresses).
  void open_peer_handle(const py::bytes& handle_bytes, int64_t peer_slot_bytes = 0) {
    TORCH_CHECK(local_slab_ != nullptr, "Workspace is closed");
    TORCH_CHECK(
        peer_slab_ == nullptr,
        "Peer IPC handle already opened; close and recreate workspace to reconnect");
    if (peer_slot_bytes != 0) {
      TORCH_CHECK(
          peer_slot_bytes == static_cast<int64_t>(slot_bytes_),
          "Peer IPC slot_bytes mismatch: local=", slot_bytes_,
          ", peer=", peer_slot_bytes);
    }
    std::string raw = handle_bytes;
    TORCH_CHECK(
        raw.size() == sizeof(cudaIpcMemHandle_t),
        "Invalid IPC handle size: expected ", sizeof(cudaIpcMemHandle_t), ", got ", raw.size());

    const c10::cuda::CUDAGuard device_guard(device_);
    const cudaStream_t stream = c10::cuda::getCurrentCUDAStream(device_).stream();
    cudaStreamCaptureStatus cap_status = cudaStreamCaptureStatusNone;
    cudaError_t cap_err = cudaStreamIsCapturing(stream, &cap_status);
    TORCH_CHECK(
        cap_err == cudaSuccess && cap_status == cudaStreamCaptureStatusNone,
        "open_peer_handle cannot be called during CUDA graph capture");

    cudaIpcMemHandle_t h;
    memcpy(&h, raw.data(), sizeof(cudaIpcMemHandle_t));
    void* ptr = nullptr;
    cudaError_t err = cudaIpcOpenMemHandle(&ptr, h, cudaIpcMemLazyEnablePeerAccess);
    TORCH_CHECK(err == cudaSuccess, "cudaIpcOpenMemHandle failed: ", cudaGetErrorString(err));
    peer_slab_ = static_cast<uint8_t*>(ptr);
  }

  void close() {
    close_noexcept();
  }

  void reset_epoch() {
    TORCH_CHECK(local_slab_ != nullptr, "Workspace is closed");
    TORCH_CHECK(
        !is_connected(),
        "reset_epoch cannot be called on a connected workspace; call before open_peer_handle "
        "or close and recreate the workspace across both TP ranks");
    const c10::cuda::CUDAGuard device_guard(device_);
    const cudaStream_t stream = c10::cuda::getCurrentCUDAStream(device_).stream();
    cudaStreamCaptureStatus cap_status = cudaStreamCaptureStatusNone;
    cudaError_t cap_err = cudaStreamIsCapturing(stream, &cap_status);
    TORCH_CHECK(
        cap_err == cudaSuccess,
        "reset_epoch cudaStreamIsCapturing failed: ", cudaGetErrorString(cap_err));
    TORCH_CHECK(
        cap_status == cudaStreamCaptureStatusNone,
        "reset_epoch cannot be called during CUDA graph capture");
    cudaError_t sync_err = cudaDeviceSynchronize();
    TORCH_CHECK(
        sync_err == cudaSuccess,
        "reset_epoch cudaDeviceSynchronize failed: ", cudaGetErrorString(sync_err));
    cudaError_t err = cudaMemsetAsync(
        local_slab_ + 2u * slot_bytes_, 0, kReadyRegionBytes + kMetaRegionBytes, stream);
    TORCH_CHECK(err == cudaSuccess, "reset_epoch cudaMemsetAsync failed: ", cudaGetErrorString(err));
    if (local_dma_pack_buf_ != nullptr) {
      err = cudaMemsetAsync(local_dma_pack_buf_, 0, 64u, stream);
      TORCH_CHECK(err == cudaSuccess, "reset_epoch pack hdr0 memset failed: ", cudaGetErrorString(err));
      err = cudaMemsetAsync(local_dma_pack_buf_ + local_dma_pack_slot_bytes_, 0, 64u, stream);
      TORCH_CHECK(err == cudaSuccess, "reset_epoch pack hdr1 memset failed: ", cudaGetErrorString(err));
    }
    sync_err = cudaDeviceSynchronize();
    TORCH_CHECK(
        sync_err == cudaSuccess,
        "reset_epoch post-clear cudaDeviceSynchronize failed: ", cudaGetErrorString(sync_err));
    host_dma_slot_ = 0;
    pending_head_ = 0;
    pending_count_ = 0;
    pending_slots_used_ = 0;
    poisoned_ = false;
    async_cap_stream_ = nullptr;
    async_cap_id_ = 0ull;
    async_cap_id_valid_ = false;
    pack_slot_event_recorded_[0] = false;
    pack_slot_event_recorded_[1] = false;
    pack_slot_cap_recorded_[0] = false;
    pack_slot_cap_recorded_[1] = false;
    pack_slot_cap_id_[0] = 0ull;
    pack_slot_cap_id_[1] = 0ull;
  }

  int64_t bf12_overflow_count() const {
    TORCH_CHECK(local_slab_ != nullptr, "Workspace is closed");
    const c10::cuda::CUDAGuard device_guard(device_);
    const cudaStream_t stream = c10::cuda::getCurrentCUDAStream(device_).stream();
    cudaStreamCaptureStatus cap_status = cudaStreamCaptureStatusNone;
    cudaError_t cap_err = cudaStreamIsCapturing(stream, &cap_status);
    TORCH_CHECK(
        cap_err == cudaSuccess && cap_status == cudaStreamCaptureStatusNone,
        "bf12_overflow_count cannot be called during CUDA graph capture");
    uint64_t val = 0ull;
    cudaError_t err = cudaMemcpyAsync(
        &val, local_dma2_bf12_overflow(), sizeof(uint64_t), cudaMemcpyDeviceToHost, stream);
    TORCH_CHECK(
        err == cudaSuccess,
        "bf12_overflow_count cudaMemcpyAsync failed: ", cudaGetErrorString(err));
    err = cudaStreamSynchronize(stream);
    TORCH_CHECK(
        err == cudaSuccess,
        "bf12_overflow_count cudaStreamSynchronize failed: ", cudaGetErrorString(err));
    return static_cast<int64_t>(val);
  }

  void reset_bf12_overflow_count() {
    TORCH_CHECK(local_slab_ != nullptr, "Workspace is closed");
    const c10::cuda::CUDAGuard device_guard(device_);
    const cudaStream_t stream = c10::cuda::getCurrentCUDAStream(device_).stream();
    cudaStreamCaptureStatus cap_status = cudaStreamCaptureStatusNone;
    cudaError_t cap_err = cudaStreamIsCapturing(stream, &cap_status);
    TORCH_CHECK(
        cap_err == cudaSuccess && cap_status == cudaStreamCaptureStatusNone,
        "reset_bf12_overflow_count cannot be called during CUDA graph capture");
    cudaError_t err = cudaMemsetAsync(local_dma2_bf12_overflow(), 0, sizeof(uint64_t), stream);
    TORCH_CHECK(
        err == cudaSuccess,
        "reset_bf12_overflow_count cudaMemsetAsync failed: ", cudaGetErrorString(err));
  }

  // ---- Accessors ----
  int rank() const { return rank_; }
  int device() const { return device_; }
  int peer_device() const { return peer_device_; }
  int64_t slot_bytes() const { return static_cast<int64_t>(slot_bytes_); }
  int64_t total_slab_bytes() const { return static_cast<int64_t>(total_slab_bytes_); }
  bool is_connected() const { return local_slab_ != nullptr && peer_slab_ != nullptr; }
  bool is_poisoned() const { return poisoned_; }
  int64_t max_optin_smem() const { return static_cast<int64_t>(max_optin_smem_); }
  bool has_zero_fallback_top_p() const { return true; }
  int64_t local_slab_ptr() const { return reinterpret_cast<int64_t>(local_slab_); }
  int64_t peer_slab_ptr() const { return reinterpret_cast<int64_t>(peer_slab_); }

  // Wave B13/B14 Track 4: Read-only raw device pointer tuple for fused producer-epilogue
  // direct peer stores (100% immutable across Level-2 sleep/wake & CUDA graph replays).
  // slot == 0: main half [0..slot_bytes/2), slot == 1: aux half [+slot_bytes/2..slot_bytes).
  // Returns (peer_buf_u64, slot_stride_packs_u32, peer_epoch_u64, local_epoch_u64,
  //          cta_done_u64, my_epoch_u64).
  std::tuple<uint64_t, uint32_t, uint64_t, uint64_t, uint64_t, uint64_t>
  get_epilogue_peer_store_handles(int slot = 0) const {
    check_connected();
    TORCH_CHECK(
        slot == 0 || slot == 1,
        "get_epilogue_peer_store_handles: slot must be 0 or 1, got ", slot);
    if (slot == 1) {
      TORCH_CHECK(
          slot_bytes_ >= 2u * 1024u * 1024u,
          "get_epilogue_peer_store_handles(slot=1): requires slot_bytes >= 2 MiB, got ",
          slot_bytes_);
      return std::make_tuple(
          static_cast<uint64_t>(reinterpret_cast<uintptr_t>(peer_slot0_aux())),
          slot_stride_packs_,
          static_cast<uint64_t>(reinterpret_cast<uintptr_t>(peer_aux_pre_staged_epoch())),
          static_cast<uint64_t>(reinterpret_cast<uintptr_t>(local_aux_pre_staged_epoch())),
          static_cast<uint64_t>(reinterpret_cast<uintptr_t>(local_aux_pre_staged_cta_done())),
          static_cast<uint64_t>(reinterpret_cast<uintptr_t>(local_aux_call_epoch())));
    }
    return std::make_tuple(
        static_cast<uint64_t>(reinterpret_cast<uintptr_t>(peer_slot0())),
        slot_stride_packs_,
        static_cast<uint64_t>(reinterpret_cast<uintptr_t>(peer_pre_staged_epoch())),
        static_cast<uint64_t>(reinterpret_cast<uintptr_t>(local_pre_staged_epoch())),
        static_cast<uint64_t>(reinterpret_cast<uintptr_t>(local_pre_staged_cta_done())),
        static_cast<uint64_t>(reinterpret_cast<uintptr_t>(local_call_epoch())));
  }
  bool has_pending_async() const { return pending_count_ > 0; }
  int pending_async_count() const { return pending_count_; }
  int pending_async_slots() const { return pending_slots_used_; }
  int free_async_slots() const { return kMaxPendingAsync - pending_slots_used_; }
  int max_pending_async() const { return kMaxPendingAsync; }
  int64_t bf12_pipe_cap_bytes(int64_t numel) const {
    return static_cast<int64_t>(resolve_bf12_pipe_cap(numel));
  }
  bool can_submit_async_bf16(int64_t numel, bool use_bf12 = true) const {
    if (!is_connected() || poisoned_) return false;
    if (numel <= 0) return true;
    const int64_t nc = compute_async_elems_num_chunks(numel, use_bf12);
    if (nc <= 0) return false;
    const int need_slots = (nc == 1) ? 1 : kMaxPendingAsync;
    return (pending_count_ < kMaxPendingAsync) &&
           (pending_slots_used_ + need_slots <= kMaxPendingAsync);
  }
  bool can_submit_async_wide(int64_t M, int64_t H, bool use_bf12 = true) const {
    if (!is_connected() || poisoned_) return false;
    if (H <= 0 || (H % 32ll) != 0ll) return false;
    if (H > 4096ll || (H % 256ll) != 0ll) {
      const size_t min_gen_smem =
          (use_bf12 ? 4096u : 0u) + static_cast<size_t>(H) * 2u;
      if (min_gen_smem + kGeneralSmemMarginBytes > max_optin_smem_) return false;
    }
    if (M <= 0) return true;
    const int64_t nc = compute_async_rows_num_chunks(M, H, use_bf12);
    if (nc <= 0) return false;
    const int need_slots = (nc == 1) ? 1 : kMaxPendingAsync;
    return (pending_count_ < kMaxPendingAsync) &&
           (pending_slots_used_ + need_slots <= kMaxPendingAsync);
  }

  // ---- Collective 1: BF16 Bidirectional Bulk AllReduce ----
  torch::Tensor all_reduce_bf16(
      const torch::Tensor& inp,
      torch::Tensor& out,
      int blocks = 0,
      int threads = 256,
      bool enable_pdl = true,
      bool pre_staged_peer = false) {
    check_ready();
    TORCH_CHECK(inp.is_cuda() && out.is_cuda(), "inp and out must be CUDA tensors");
    TORCH_CHECK(
        inp.get_device() == device_ && out.get_device() == device_,
        "inp and out must live on workspace device ", device_);
    TORCH_CHECK(
        inp.scalar_type() == torch::kBFloat16 && out.scalar_type() == torch::kBFloat16,
        "all_reduce_bf16 requires bfloat16 tensors");
    TORCH_CHECK(inp.is_contiguous() && out.is_contiguous(), "inp and out must be contiguous");
    TORCH_CHECK(inp.numel() == out.numel(), "inp and out must have identical numel");
    check_storage_overlap("all_reduce_bf16", inp, out, /*allow_exact_inplace=*/true);

    const int64_t numel = inp.numel();
    if (numel == 0) return out;

    threads = validate_threads(threads);
    const int64_t full_packs = numel / 8;
    const int tail_elems = static_cast<int>(numel - full_packs * 8);
    const int64_t total_packs = full_packs + (tail_elems > 0 ? 1 : 0);
    TORCH_CHECK(total_packs <= 0x7fffffffll, "tensor exceeds 32 GiB pack limit");
    const int64_t total_bytes = numel * 2;

    const int gdim = choose_ar_blocks(total_bytes, total_packs, blocks);
    const int64_t slot_packs = static_cast<int64_t>(slot_stride_packs_);
    const int64_t max_lane_packs_full = slot_packs / gdim;
    TORCH_CHECK(max_lane_packs_full >= 1, "slot_bytes too small for blocks=", gdim);

    const int64_t max_chunk_packs_full = max_lane_packs_full * gdim;
    const int64_t half_packs = slot_packs / 2;
    const int64_t max_lane_packs_half = half_packs / gdim;
    if (pre_staged_peer) {
      TORCH_CHECK(
          total_packs <= slot_packs,
          "all_reduce_bf16(pre_staged_peer=True): payload (", total_packs,
          " packs) exceeds single IPC slot (", slot_packs, " packs)");
    }
    const bool use_pipelined =
        !pre_staged_peer && (total_packs > max_chunk_packs_full) && (max_lane_packs_half >= 1);

    int num_chunks = 1;
    uint32_t lane_packs = 0u;
    if (pre_staged_peer) {
      num_chunks = 1;
      lane_packs = static_cast<uint32_t>((total_packs + gdim - 1) / gdim);
    } else if (use_pipelined) {
      const int64_t max_chunk_packs = max_lane_packs_half * gdim;
      const int64_t raw_chunks = (total_packs + max_chunk_packs - 1) / max_chunk_packs;
      num_chunks = static_cast<int>(std::max<int64_t>(4, ((raw_chunks + 1) / 2) * 2));
      const int64_t denom = static_cast<int64_t>(num_chunks) * gdim;
      lane_packs = static_cast<uint32_t>((total_packs + denom - 1) / denom);
    } else {
      num_chunks = static_cast<int>(
          (total_packs + max_chunk_packs_full - 1) / max_chunk_packs_full);
      const int64_t denom = static_cast<int64_t>(num_chunks) * gdim;
      lane_packs = static_cast<uint32_t>((total_packs + denom - 1) / denom);
    }

    const c10::cuda::CUDAGuard device_guard(device_);
    const cudaStream_t stream = c10::cuda::getCurrentCUDAStream(device_).stream();
    const __nv_bfloat16* inp_ptr = reinterpret_cast<const __nv_bfloat16*>(inp.data_ptr());
    __nv_bfloat16* out_ptr = reinterpret_cast<__nv_bfloat16*>(out.data_ptr());
    const bool aligned = ((reinterpret_cast<uintptr_t>(inp_ptr) |
                           reinterpret_cast<uintptr_t>(out_ptr)) &
                          15u) == 0u;

    if (pre_staged_peer) {
      if (aligned) {
        if (enable_pdl) {
          launch_ar_bf16<true, true, false, true>(
              gdim, threads, stream, inp_ptr, out_ptr,
              static_cast<uint32_t>(full_packs), tail_elems, lane_packs, 1);
        } else {
          launch_ar_bf16<true, false, false, true>(
              gdim, threads, stream, inp_ptr, out_ptr,
              static_cast<uint32_t>(full_packs), tail_elems, lane_packs, 1);
        }
      } else {
        if (enable_pdl) {
          launch_ar_bf16<false, true, false, true>(
              gdim, threads, stream, inp_ptr, out_ptr,
              static_cast<uint32_t>(full_packs), tail_elems, lane_packs, 1);
        } else {
          launch_ar_bf16<false, false, false, true>(
              gdim, threads, stream, inp_ptr, out_ptr,
              static_cast<uint32_t>(full_packs), tail_elems, lane_packs, 1);
        }
      }
    } else if (use_pipelined) {
      if (aligned) {
        if (enable_pdl) {
          launch_ar_bf16<true, true, true>(
              gdim, threads, stream, inp_ptr, out_ptr,
              static_cast<uint32_t>(full_packs), tail_elems, lane_packs, num_chunks);
        } else {
          launch_ar_bf16<true, false, true>(
              gdim, threads, stream, inp_ptr, out_ptr,
              static_cast<uint32_t>(full_packs), tail_elems, lane_packs, num_chunks);
        }
      } else {
        if (enable_pdl) {
          launch_ar_bf16<false, true, true>(
              gdim, threads, stream, inp_ptr, out_ptr,
              static_cast<uint32_t>(full_packs), tail_elems, lane_packs, num_chunks);
        } else {
          launch_ar_bf16<false, false, true>(
              gdim, threads, stream, inp_ptr, out_ptr,
              static_cast<uint32_t>(full_packs), tail_elems, lane_packs, num_chunks);
        }
      }
    } else {
      if (aligned) {
        if (enable_pdl) {
          launch_ar_bf16<true, true, false>(
              gdim, threads, stream, inp_ptr, out_ptr,
              static_cast<uint32_t>(full_packs), tail_elems, lane_packs, num_chunks);
        } else {
          launch_ar_bf16<true, false, false>(
              gdim, threads, stream, inp_ptr, out_ptr,
              static_cast<uint32_t>(full_packs), tail_elems, lane_packs, num_chunks);
        }
      } else {
        if (enable_pdl) {
          launch_ar_bf16<false, true, false>(
              gdim, threads, stream, inp_ptr, out_ptr,
              static_cast<uint32_t>(full_packs), tail_elems, lane_packs, num_chunks);
        } else {
          launch_ar_bf16<false, false, false>(
              gdim, threads, stream, inp_ptr, out_ptr,
              static_cast<uint32_t>(full_packs), tail_elems, lane_packs, num_chunks);
        }
      }
    }
    return out;
  }

  // ---- Collective 1a-exp12: 100% Bit-Exact 12-Bit BF16 Exponent-Packed AllReduce ----
  torch::Tensor all_reduce_bf16_exp12(
      const torch::Tensor& inp,
      torch::Tensor& out,
      int blocks = 0,
      int threads = 256,
      bool enable_pdl = true) {
    check_ready();
    TORCH_CHECK(inp.is_cuda() && out.is_cuda(), "inp and out must be CUDA tensors");
    TORCH_CHECK(
        inp.get_device() == device_ && out.get_device() == device_,
        "inp and out must live on workspace device ", device_);
    TORCH_CHECK(
        inp.scalar_type() == torch::kBFloat16 && out.scalar_type() == torch::kBFloat16,
        "all_reduce_bf16_exp12 requires bfloat16 tensors");
    TORCH_CHECK(inp.is_contiguous() && out.is_contiguous(), "inp and out must be contiguous");
    TORCH_CHECK(inp.numel() == out.numel(), "inp and out must have identical numel");
    check_storage_overlap("all_reduce_bf16_exp12", inp, out, /*allow_exact_inplace=*/true);

    const int64_t numel = inp.numel();
    if (numel == 0) return out;

    TORCH_CHECK(
        threads == 256,
        "all_reduce_bf16_exp12 requires threads=256 (8 independent warp streams), got ",
        threads);

    const int64_t full_groups = numel / 64ll;
    const int64_t total_groups = (numel + 63ll) / 64ll;
    TORCH_CHECK(total_groups <= 0x7fffffffll, "tensor exceeds uint32 group limit");
    const int64_t total_bytes = numel * 2ll;

    auto max_warp_groups_for_budget = [](int64_t budget_warp_packs) -> int64_t {
      const int64_t b_al = budget_warp_packs & ~7ll;
      if (b_al < 16ll) return 0ll;
      int64_t wg = (b_al * 16ll - 15ll) / 129ll;
      if (wg < 0ll) wg = 0ll;
      while (wg > 0ll &&
             (((((wg + 15ll) / 16ll) + wg * 8ll) + 7ll) & ~7ll) > budget_warp_packs) {
        --wg;
      }
      return wg;
    };

    const int64_t slot_packs = static_cast<int64_t>(slot_stride_packs_);
    const int64_t half_packs = slot_packs / 2ll;
    const int64_t total_warps_cap = slot_packs / 16ll;
    TORCH_CHECK(total_warps_cap >= 8ll, "slot_bytes too small for exp12 AllReduce");
    int gdim = choose_ar_blocks(total_bytes, (total_groups + 7ll) / 8ll, blocks);
    gdim = static_cast<int>(std::min<int64_t>(gdim, total_warps_cap / 8ll));
    gdim = std::max(1, gdim);

    int64_t max_wg_single = max_warp_groups_for_budget(slot_packs / (static_cast<int64_t>(gdim) * 8ll));
    TORCH_CHECK(max_wg_single >= 1ll, "slot_bytes too small for blocks=", gdim);

    const int64_t max_chunk_groups_single = max_wg_single * static_cast<int64_t>(gdim) * 8ll;
    const int64_t max_wg_half =
        max_warp_groups_for_budget(half_packs / (static_cast<int64_t>(gdim) * 8ll));
    const bool use_pipelined =
        (total_groups > max_chunk_groups_single) && (max_wg_half >= 1ll);

    int num_chunks = 1;
    uint32_t warp_groups = 0u;
    if (use_pipelined) {
      const int64_t max_chunk_groups = max_wg_half * static_cast<int64_t>(gdim) * 8ll;
      const int64_t raw_chunks = (total_groups + max_chunk_groups - 1ll) / max_chunk_groups;
      num_chunks = static_cast<int>(std::max<int64_t>(4ll, ((raw_chunks + 1ll) / 2ll) * 2ll));
      const int64_t denom = static_cast<int64_t>(num_chunks) * static_cast<int64_t>(gdim) * 8ll;
      warp_groups = static_cast<uint32_t>((total_groups + denom - 1ll) / denom);
    } else {
      num_chunks = static_cast<int>(
          (total_groups + max_chunk_groups_single - 1ll) / max_chunk_groups_single);
      const int64_t denom = static_cast<int64_t>(num_chunks) * static_cast<int64_t>(gdim) * 8ll;
      warp_groups = static_cast<uint32_t>((total_groups + denom - 1ll) / denom);
    }

    const uint32_t warp_hdr_packs = (warp_groups + 15u) / 16u;
    const uint32_t warp_slot_packs =
        ((warp_hdr_packs + warp_groups * 8u) + 7u) & ~7u;

    const c10::cuda::CUDAGuard device_guard(device_);
    const cudaStream_t stream = c10::cuda::getCurrentCUDAStream(device_).stream();
    const __nv_bfloat16* inp_ptr = reinterpret_cast<const __nv_bfloat16*>(inp.data_ptr());
    __nv_bfloat16* out_ptr = reinterpret_cast<__nv_bfloat16*>(out.data_ptr());
    const bool aligned = ((reinterpret_cast<uintptr_t>(inp_ptr) |
                           reinterpret_cast<uintptr_t>(out_ptr)) &
                          3u) == 0u;

    if (use_pipelined) {
      if (aligned) {
        if (enable_pdl) {
          launch_ar_bf16_exp12<true, true, true>(
              gdim, threads, stream, inp_ptr, out_ptr, numel,
              static_cast<uint32_t>(full_groups), static_cast<uint32_t>(total_groups),
              warp_groups, warp_hdr_packs, warp_slot_packs, num_chunks);
        } else {
          launch_ar_bf16_exp12<true, false, true>(
              gdim, threads, stream, inp_ptr, out_ptr, numel,
              static_cast<uint32_t>(full_groups), static_cast<uint32_t>(total_groups),
              warp_groups, warp_hdr_packs, warp_slot_packs, num_chunks);
        }
      } else {
        if (enable_pdl) {
          launch_ar_bf16_exp12<false, true, true>(
              gdim, threads, stream, inp_ptr, out_ptr, numel,
              static_cast<uint32_t>(full_groups), static_cast<uint32_t>(total_groups),
              warp_groups, warp_hdr_packs, warp_slot_packs, num_chunks);
        } else {
          launch_ar_bf16_exp12<false, false, true>(
              gdim, threads, stream, inp_ptr, out_ptr, numel,
              static_cast<uint32_t>(full_groups), static_cast<uint32_t>(total_groups),
              warp_groups, warp_hdr_packs, warp_slot_packs, num_chunks);
        }
      }
    } else {
      if (aligned) {
        if (enable_pdl) {
          launch_ar_bf16_exp12<true, true, false>(
              gdim, threads, stream, inp_ptr, out_ptr, numel,
              static_cast<uint32_t>(full_groups), static_cast<uint32_t>(total_groups),
              warp_groups, warp_hdr_packs, warp_slot_packs, num_chunks);
        } else {
          launch_ar_bf16_exp12<true, false, false>(
              gdim, threads, stream, inp_ptr, out_ptr, numel,
              static_cast<uint32_t>(full_groups), static_cast<uint32_t>(total_groups),
              warp_groups, warp_hdr_packs, warp_slot_packs, num_chunks);
        }
      } else {
        if (enable_pdl) {
          launch_ar_bf16_exp12<false, true, false>(
              gdim, threads, stream, inp_ptr, out_ptr, numel,
              static_cast<uint32_t>(full_groups), static_cast<uint32_t>(total_groups),
              warp_groups, warp_hdr_packs, warp_slot_packs, num_chunks);
        } else {
          launch_ar_bf16_exp12<false, false, false>(
              gdim, threads, stream, inp_ptr, out_ptr, numel,
              static_cast<uint32_t>(full_groups), static_cast<uint32_t>(total_groups),
              warp_groups, warp_hdr_packs, warp_slot_packs, num_chunks);
        }
      }
    }
    return out;
  }

  // ---- Collective 1b: Opt-In Per-Row Symmetric INT8 Compressed Bulk AllReduce ----
  torch::Tensor all_reduce_int8(
      const torch::Tensor& inp,
      torch::Tensor& out,
      int blocks = 0,
      int threads = 256,
      bool enable_pdl = true,
      bool symmetric = true) {
    check_ready();
    TORCH_CHECK(inp.is_cuda() && out.is_cuda(), "inp and out must be CUDA tensors");
    TORCH_CHECK(
        inp.get_device() == device_ && out.get_device() == device_,
        "inp and out must live on workspace device ", device_);
    TORCH_CHECK(
        inp.scalar_type() == torch::kBFloat16 && out.scalar_type() == torch::kBFloat16,
        "all_reduce_int8 requires bfloat16 tensors");
    TORCH_CHECK(inp.is_contiguous() && out.is_contiguous(), "inp and out must be contiguous");
    TORCH_CHECK(inp.numel() == out.numel(), "inp and out must have identical numel");
    TORCH_CHECK(inp.dim() >= 2, "all_reduce_int8 requires >= 2D tensor [..., H]");
    check_storage_overlap("all_reduce_int8", inp, out, /*allow_exact_inplace=*/true);

    const int64_t H = inp.size(-1);
    TORCH_CHECK(H > 0 && (H % 16 == 0), "all_reduce_int8 requires H > 0 and H % 16 == 0, got ", H);
    const int64_t numel = inp.numel();
    if (numel == 0) return out;
    const int64_t M = numel / H;
    TORCH_CHECK(M <= 0x7fffffffll, "all_reduce_int8 row count exceeds uint32 range");

    TORCH_CHECK(
        ((reinterpret_cast<uintptr_t>(inp.data_ptr()) |
          reinterpret_cast<uintptr_t>(out.data_ptr())) &
         15u) == 0u,
        "all_reduce_int8 requires 16-byte aligned inp and out pointers");

    threads = validate_threads(threads);
    const int64_t h_packs = H / 16;
    const int64_t row_wire_packs = h_packs + 1;
    const int64_t total_bytes = numel * 2;
    const int64_t slot_packs = static_cast<int64_t>(slot_stride_packs_);

    int gdim = choose_ar_blocks(total_bytes, M, blocks);
    int64_t max_lane_rows_single = slot_packs / (static_cast<int64_t>(gdim) * row_wire_packs);
    if (max_lane_rows_single < 1) {
      const int64_t max_ctas = slot_packs / row_wire_packs;
      TORCH_CHECK(max_ctas >= 1, "slot_bytes too small for single INT8 row H=", H);
      gdim = static_cast<int>(std::min<int64_t>(gdim, max_ctas));
      max_lane_rows_single = slot_packs / (static_cast<int64_t>(gdim) * row_wire_packs);
    }

    const int64_t max_chunk_rows_single = max_lane_rows_single * gdim;
    const int64_t half_packs = slot_packs / 2;
    const int64_t max_lane_rows_half = half_packs / (static_cast<int64_t>(gdim) * row_wire_packs);
    const bool use_pipelined =
        (M > max_chunk_rows_single) && (max_lane_rows_half >= 1);

    int num_chunks = 1;
    uint32_t lane_rows = 0u;
    if (use_pipelined) {
      const int64_t max_chunk_rows = max_lane_rows_half * gdim;
      const int64_t raw_chunks = (M + max_chunk_rows - 1) / max_chunk_rows;
      num_chunks = static_cast<int>(std::max<int64_t>(4, ((raw_chunks + 1) / 2) * 2));
      const int64_t denom = static_cast<int64_t>(num_chunks) * gdim;
      lane_rows = static_cast<uint32_t>((M + denom - 1) / denom);
    } else {
      num_chunks = static_cast<int>(
          (M + max_chunk_rows_single - 1) / max_chunk_rows_single);
      const int64_t denom = static_cast<int64_t>(num_chunks) * gdim;
      lane_rows = static_cast<uint32_t>((M + denom - 1) / denom);
    }

    const c10::cuda::CUDAGuard device_guard(device_);
    const cudaStream_t stream = c10::cuda::getCurrentCUDAStream(device_).stream();
    const uint4* inp_u4 = reinterpret_cast<const uint4*>(inp.data_ptr());
    uint4* out_u4 = reinterpret_cast<uint4*>(out.data_ptr());

    if (use_pipelined) {
      if (symmetric) {
        if (enable_pdl) {
          launch_ar_int8<true, true, true>(
              gdim, threads, stream, inp_u4, out_u4,
              static_cast<uint32_t>(M), static_cast<uint32_t>(h_packs), lane_rows, num_chunks);
        } else {
          launch_ar_int8<true, true, false>(
              gdim, threads, stream, inp_u4, out_u4,
              static_cast<uint32_t>(M), static_cast<uint32_t>(h_packs), lane_rows, num_chunks);
        }
      } else {
        if (enable_pdl) {
          launch_ar_int8<true, false, true>(
              gdim, threads, stream, inp_u4, out_u4,
              static_cast<uint32_t>(M), static_cast<uint32_t>(h_packs), lane_rows, num_chunks);
        } else {
          launch_ar_int8<true, false, false>(
              gdim, threads, stream, inp_u4, out_u4,
              static_cast<uint32_t>(M), static_cast<uint32_t>(h_packs), lane_rows, num_chunks);
        }
      }
    } else {
      if (symmetric) {
        if (enable_pdl) {
          launch_ar_int8<false, true, true>(
              gdim, threads, stream, inp_u4, out_u4,
              static_cast<uint32_t>(M), static_cast<uint32_t>(h_packs), lane_rows, num_chunks);
        } else {
          launch_ar_int8<false, true, false>(
              gdim, threads, stream, inp_u4, out_u4,
              static_cast<uint32_t>(M), static_cast<uint32_t>(h_packs), lane_rows, num_chunks);
        }
      } else {
        if (enable_pdl) {
          launch_ar_int8<false, false, true>(
              gdim, threads, stream, inp_u4, out_u4,
              static_cast<uint32_t>(M), static_cast<uint32_t>(h_packs), lane_rows, num_chunks);
        } else {
          launch_ar_int8<false, false, false>(
              gdim, threads, stream, inp_u4, out_u4,
              static_cast<uint32_t>(M), static_cast<uint32_t>(h_packs), lane_rows, num_chunks);
        }
      }
    }
    return out;
  }

  // ---- Collective 2: Generic Bidirectional Bulk AllGather ----
  torch::Tensor all_gather(
      const torch::Tensor& inp,
      torch::Tensor& out,
      int64_t dim = -1,
      int blocks = 0,
      int threads = 256,
      bool enable_pdl = false) {
    check_ready();
    TORCH_CHECK(inp.is_cuda() && out.is_cuda(), "inp and out must be CUDA tensors");
    TORCH_CHECK(
        inp.get_device() == device_ && out.get_device() == device_,
        "inp and out must live on workspace device ", device_);
    TORCH_CHECK(inp.scalar_type() == out.scalar_type(), "inp and out dtypes must match");
    TORCH_CHECK(inp.is_contiguous() && out.is_contiguous(), "inp and out must be contiguous");
    check_storage_overlap("all_gather", inp, out, /*allow_exact_inplace=*/false);

    const int64_t ndim = inp.dim();
    TORCH_CHECK(ndim >= 1, "inp must have at least 1 dimension");
    if (dim < 0) dim += ndim;
    TORCH_CHECK(dim >= 0 && dim < ndim, "dim out of range: ", dim);

    TORCH_CHECK(out.numel() == 2 * inp.numel(), "out.numel() must equal 2 * inp.numel()");
    if (out.dim() == ndim) {
      for (int64_t d = 0; d < ndim; ++d) {
        const int64_t expected = (d == dim) ? (2 * inp.size(d)) : inp.size(d);
        TORCH_CHECK(
            out.size(d) == expected,
            "out shape mismatch on dim ", d, ": expected ", expected, ", got ", out.size(d));
      }
    } else {
      // Allow flat [2, ...] output when gathering along dim=0.
      TORCH_CHECK(
          dim == 0 && out.dim() == ndim + 1 && out.size(0) == 2,
          "out shape must match inp with dim doubled (or [2, *inp.shape] for dim=0)");
    }

    const int64_t numel = inp.numel();
    if (numel == 0) return out;

    int64_t outer = 1;
    for (int64_t d = 0; d < dim; ++d) outer *= inp.size(d);
    const int64_t inner_elems = numel / outer;
    const int64_t elem_bytes = static_cast<int64_t>(inp.element_size());
    const int64_t row_bytes = inner_elems * elem_bytes;
    const int64_t total_bytes = numel * elem_bytes;

    threads = validate_threads(threads);
    const bool fast_u4 =
        (row_bytes % 16 == 0) &&
        (((reinterpret_cast<uintptr_t>(inp.data_ptr()) |
           reinterpret_cast<uintptr_t>(out.data_ptr())) &
          15u) == 0u);

    const int64_t total_packs = (total_bytes + 15) / 16;
    TORCH_CHECK(total_packs <= 0x7fffffffll, "tensor exceeds 32 GiB pack limit");
    const int gdim = choose_blocks(total_bytes, total_packs, blocks);
    const int64_t slot_packs = static_cast<int64_t>(slot_stride_packs_);
    const int64_t max_lane_packs = slot_packs / gdim;
    TORCH_CHECK(max_lane_packs >= 1, "slot_bytes too small for blocks=", gdim);

    const int64_t max_chunk_packs = max_lane_packs * gdim;
    const int num_chunks =
        static_cast<int>((total_packs + max_chunk_packs - 1) / max_chunk_packs);
    const int64_t denom = static_cast<int64_t>(num_chunks) * gdim;
    const uint32_t lane_packs = static_cast<uint32_t>((total_packs + denom - 1) / denom);

    const c10::cuda::CUDAGuard device_guard(device_);
    const cudaStream_t stream = c10::cuda::getCurrentCUDAStream(device_).stream();

    if (fast_u4) {
      const uint32_t row_packs = static_cast<uint32_t>(row_bytes / 16);
      const bool is_flat = (outer == 1);
      const uint4* inp_u4 = reinterpret_cast<const uint4*>(inp.data_ptr());
      uint4* out_u4 = reinterpret_cast<uint4*>(out.data_ptr());

      if (is_flat) {
        if (enable_pdl) {
          launch_ag_u4<true, true>(
              gdim, threads, stream, inp_u4, out_u4,
              static_cast<uint32_t>(total_packs), row_packs, lane_packs, num_chunks);
        } else {
          launch_ag_u4<true, false>(
              gdim, threads, stream, inp_u4, out_u4,
              static_cast<uint32_t>(total_packs), row_packs, lane_packs, num_chunks);
        }
      } else {
        if (enable_pdl) {
          launch_ag_u4<false, true>(
              gdim, threads, stream, inp_u4, out_u4,
              static_cast<uint32_t>(total_packs), row_packs, lane_packs, num_chunks);
        } else {
          launch_ag_u4<false, false>(
              gdim, threads, stream, inp_u4, out_u4,
              static_cast<uint32_t>(total_packs), row_packs, lane_packs, num_chunks);
        }
      }
    } else {
      tp2_bulk_all_gather_bytes_kernel<<<
          static_cast<unsigned int>(gdim), static_cast<unsigned int>(threads), 0, stream>>>(
          reinterpret_cast<const uint8_t*>(inp.data_ptr()),
          reinterpret_cast<uint8_t*>(out.data_ptr()),
          local_slot0(),
          peer_slot0(),
          local_flags(),
          peer_flags(),
          local_call_epoch(),
          local_cta_done(),
          slot_stride_packs_,
          total_bytes,
          row_bytes,
          lane_packs,
          num_chunks,
          rank_);
      C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
    return out;
  }

  // ---- Collective 2b: Zero-Permute TP=2 All-to-All Vocab Shards ----
  torch::Tensor all_to_all_vocab_shards(
      const torch::Tensor& logits_shard,
      int64_t send_n0,
      int64_t send_n1,
      torch::Tensor& out_full,
      int blocks = 0,
      int threads = 256,
      bool enable_pdl = false) {
    check_ready();
    TORCH_CHECK(
        logits_shard.is_cuda() && out_full.is_cuda(),
        "logits_shard and out_full must be CUDA tensors");
    TORCH_CHECK(
        logits_shard.get_device() == device_ && out_full.get_device() == device_,
        "logits_shard and out_full must live on workspace device ", device_);
    TORCH_CHECK(
        logits_shard.scalar_type() == torch::kFloat32 ||
            logits_shard.scalar_type() == torch::kBFloat16 ||
            logits_shard.scalar_type() == torch::kFloat16,
        "all_to_all_vocab_shards supports float32, bfloat16, or float16");
    TORCH_CHECK(
        logits_shard.scalar_type() == out_full.scalar_type(),
        "logits_shard and out_full dtypes must match");
    TORCH_CHECK(
        logits_shard.is_contiguous() && out_full.is_contiguous(),
        "logits_shard and out_full must be contiguous");
    TORCH_CHECK(
        logits_shard.dim() == 2 && out_full.dim() == 2,
        "logits_shard and out_full must be 2D tensors");
    TORCH_CHECK(send_n0 >= 0 && send_n1 >= 0, "send_n0 and send_n1 must be non-negative");
    TORCH_CHECK(
        logits_shard.size(0) == send_n0 + send_n1,
        "logits_shard.size(0) must equal send_n0 + send_n1");

    const int64_t v_local = logits_shard.size(1);
    const int64_t my_rows = (rank_ == 0) ? send_n0 : send_n1;
    const int64_t send_rows = (rank_ == 0) ? send_n1 : send_n0;
    TORCH_CHECK(
        out_full.size(0) == my_rows && out_full.size(1) == 2 * v_local,
        "out_full shape mismatch: expected [", my_rows, ", ", 2 * v_local,
        "], got [", out_full.size(0), ", ", out_full.size(1), "]");

    const int64_t elem_bytes = static_cast<int64_t>(logits_shard.element_size());
    const int64_t row_bytes = v_local * elem_bytes;
    TORCH_CHECK(
        row_bytes % 16 == 0,
        "all_to_all_vocab_shards requires V_local * elem_size divisible by 16, got ", row_bytes);

    // Symmetric no-op check so both ranks skip together.
    if ((send_n0 == 0 && send_n1 == 0) || v_local == 0) {
      return out_full;
    }

    TORCH_CHECK(
        (reinterpret_cast<uintptr_t>(logits_shard.data_ptr()) & 15u) == 0u,
        "logits_shard pointer must be 16-byte aligned");
    if (my_rows > 0) {
      TORCH_CHECK(
          (reinterpret_cast<uintptr_t>(out_full.data_ptr()) & 15u) == 0u,
          "out_full pointer must be 16-byte aligned");
      check_storage_overlap(
          "all_to_all_vocab_shards", logits_shard, out_full, /*allow_exact_inplace=*/false);
    }

    threads = validate_threads(threads);
    const int64_t row_packs = row_bytes / 16;
    const int64_t max_rows = std::max(send_n0, send_n1);
    const int64_t max_packs = max_rows * row_packs;
    const int64_t max_bytes = max_rows * row_bytes;
    TORCH_CHECK(max_packs <= 0x7fffffffll, "payload exceeds 32 GiB pack limit");

    // Derive gdim, lane_packs, num_chunks ONLY from symmetric max(send_n0, send_n1)
    // so both ranks always launch identical grids & epochs (even if send_n1 == 0!).
    const int gdim = choose_blocks(max_bytes, max_packs, blocks);
    const int64_t slot_packs = static_cast<int64_t>(slot_stride_packs_);
    const int64_t max_lane_packs = slot_packs / gdim;
    TORCH_CHECK(max_lane_packs >= 1, "slot_bytes too small for blocks=", gdim);

    const int64_t max_chunk_packs = max_lane_packs * gdim;
    const int num_chunks =
        static_cast<int>((max_packs + max_chunk_packs - 1) / max_chunk_packs);
    const int64_t denom = static_cast<int64_t>(num_chunks) * gdim;
    const uint32_t lane_packs = static_cast<uint32_t>((max_packs + denom - 1) / denom);

    const int64_t send_packs = send_rows * row_packs;
    const int64_t recv_packs = my_rows * row_packs;
    const int64_t send_base_pack = ((rank_ == 0) ? send_n0 : 0) * row_packs;
    const int64_t own_base_pack = ((rank_ == 0) ? 0 : send_n0) * row_packs;
    TORCH_CHECK(
        send_base_pack <= 0x7fffffffll && own_base_pack <= 0x7fffffffll,
        "pack offset exceeds uint32 range");

    const c10::cuda::CUDAGuard device_guard(device_);
    const cudaStream_t stream = c10::cuda::getCurrentCUDAStream(device_).stream();
    const uint4* inp_u4 = reinterpret_cast<const uint4*>(logits_shard.data_ptr());
    uint4* out_u4 =
        (my_rows > 0) ? reinterpret_cast<uint4*>(out_full.data_ptr()) : nullptr;

    if (enable_pdl) {
      launch_a2a_u4<true>(
          gdim, threads, stream, inp_u4, out_u4,
          static_cast<uint32_t>(send_packs), static_cast<uint32_t>(recv_packs),
          static_cast<uint32_t>(send_base_pack), static_cast<uint32_t>(own_base_pack),
          static_cast<uint32_t>(row_packs), lane_packs, num_chunks);
    } else {
      launch_a2a_u4<false>(
          gdim, threads, stream, inp_u4, out_u4,
          static_cast<uint32_t>(send_packs), static_cast<uint32_t>(recv_packs),
          static_cast<uint32_t>(send_base_pack), static_cast<uint32_t>(own_base_pack),
          static_cast<uint32_t>(row_packs), lane_packs, num_chunks);
    }
    return out_full;
  }

  // ---- Collective 2b-ii: TP=2 Fast PCIe IPC int32 Row AllGather ----
  //   Rank 0 supplies local_rows [n0, K], Rank 1 supplies local_rows [n1, K],
  //   both receive contiguous out_rows [n0 + n1, K] (K % 4 == 0, int32).
  //   1-shot push+pull for small/decode (<= slot_bytes), 4-subslot chunk-pipelined
  //   over the existing IPC slab for large/prefill (> slot_bytes, 0 extra VRAM).
  torch::Tensor all_gather_i32(
      const torch::Tensor& local_rows,
      torch::Tensor& out_rows,
      int64_t n0,
      int64_t n1,
      int blocks = 0,
      int threads = 256,
      bool enable_pdl = false) {
    check_ready();
    TORCH_CHECK(
        local_rows.is_cuda() && out_rows.is_cuda(),
        "all_gather_i32: local_rows and out_rows must be CUDA tensors");
    TORCH_CHECK(
        local_rows.get_device() == device_ && out_rows.get_device() == device_,
        "all_gather_i32: local_rows and out_rows must live on workspace device ", device_);
    TORCH_CHECK(
        local_rows.scalar_type() == torch::kInt32 && out_rows.scalar_type() == torch::kInt32,
        "all_gather_i32 requires int32 tensors");
    TORCH_CHECK(
        local_rows.is_contiguous() && out_rows.is_contiguous(),
        "all_gather_i32 requires contiguous tensors");
    TORCH_CHECK(
        local_rows.dim() == 2 && out_rows.dim() == 2,
        "all_gather_i32 requires 2D tensors [n_local, K] and [n0+n1, K]");
    TORCH_CHECK(n0 >= 0 && n1 >= 0, "all_gather_i32: n0 and n1 must be non-negative");

    const int64_t my_rows = (rank_ == 0) ? n0 : n1;
    const int64_t peer_rows = (rank_ == 0) ? n1 : n0;
    const int64_t K = out_rows.size(1);
    TORCH_CHECK(
        local_rows.size(0) == my_rows && local_rows.size(1) == K,
        "all_gather_i32: local_rows shape mismatch: expected [", my_rows, ", ", K,
        "], got [", local_rows.size(0), ", ", local_rows.size(1), "]");
    TORCH_CHECK(
        out_rows.size(0) == n0 + n1,
        "all_gather_i32: out_rows.size(0) mismatch: expected ", n0 + n1,
        ", got ", out_rows.size(0));
    TORCH_CHECK(
        (K % 4) == 0,
        "all_gather_i32 requires K divisible by 4 (16-byte rows), got K=", K);

    // Symmetric early return so both ranks skip together.
    if ((n0 == 0 && n1 == 0) || K == 0) {
      return out_rows;
    }

    const int64_t row_bytes = K * 4;
    const int64_t row_packs = K / 4;
    const int64_t own_out_row = (rank_ == 0) ? 0 : n0;
    const int64_t peer_out_row = (rank_ == 0) ? n0 : 0;

    TORCH_CHECK(
        (reinterpret_cast<uintptr_t>(out_rows.data_ptr()) & 15u) == 0u,
        "all_gather_i32: out_rows pointer must be 16-byte aligned");

    bool skip_local_copy = false;
    if (my_rows > 0) {
      TORCH_CHECK(
          (reinterpret_cast<uintptr_t>(local_rows.data_ptr()) & 15u) == 0u,
          "all_gather_i32: local_rows pointer must be 16-byte aligned");
      const uintptr_t inp_start = reinterpret_cast<uintptr_t>(local_rows.data_ptr());
      const size_t inp_bytes = static_cast<size_t>(my_rows) * static_cast<size_t>(row_bytes);
      const uintptr_t out_base = reinterpret_cast<uintptr_t>(out_rows.data_ptr());
      const uintptr_t own_start =
          out_base + static_cast<size_t>(own_out_row) * static_cast<size_t>(row_bytes);
      const uintptr_t peer_start =
          out_base + static_cast<size_t>(peer_out_row) * static_cast<size_t>(row_bytes);
      const size_t peer_bytes = static_cast<size_t>(peer_rows) * static_cast<size_t>(row_bytes);
      if (peer_bytes > 0) {
        const bool overlaps_peer =
            (inp_start < peer_start) ? ((peer_start - inp_start) < inp_bytes)
                                     : ((inp_start - peer_start) < peer_bytes);
        TORCH_CHECK(
            !overlaps_peer,
            "all_gather_i32: local_rows must not overlap peer slice of out_rows");
      }
      if (inp_start == own_start) {
        skip_local_copy = true;
      } else {
        const bool overlaps_own =
            (inp_start < own_start) ? ((own_start - inp_start) < inp_bytes)
                                    : ((inp_start - own_start) < inp_bytes);
        TORCH_CHECK(
            !overlaps_own,
            "all_gather_i32: local_rows partially overlaps own slice of out_rows");
      }
    }

    threads = validate_threads(threads);
    const int64_t max_rows = std::max(n0, n1);
    const int64_t max_packs = max_rows * row_packs;
    const int64_t max_bytes = max_rows * row_bytes;
    TORCH_CHECK(max_packs <= 0x7fffffffll, "all_gather_i32 payload exceeds 32 GiB pack limit");

    // Derive gdim, use_pipelined, num_chunks, lane_packs ONLY from symmetric max(n0, n1)
    // so both ranks launch identical grids & epochs even when n0 != n1 or one side is 0!
    const int gdim = choose_blocks(max_bytes, max_packs, blocks);
    const int64_t slot_packs = static_cast<int64_t>(slot_stride_packs_);
    const int64_t max_lane_packs_full = slot_packs / gdim;
    TORCH_CHECK(max_lane_packs_full >= 1, "slot_bytes too small for blocks=", gdim);

    const int64_t max_chunk_packs_full = max_lane_packs_full * gdim;
    const int64_t half_packs = slot_packs / 2;
    const int64_t max_lane_packs_half = half_packs / gdim;
    const bool use_pipelined =
        (max_packs > max_chunk_packs_full) && (max_lane_packs_half >= 1);

    int num_chunks = 1;
    uint32_t lane_packs = 0u;
    if (use_pipelined) {
      const int64_t max_chunk_packs = max_lane_packs_half * gdim;
      const int64_t raw_chunks = (max_packs + max_chunk_packs - 1) / max_chunk_packs;
      num_chunks = static_cast<int>(std::max<int64_t>(4, ((raw_chunks + 1) / 2) * 2));
      const int64_t denom = static_cast<int64_t>(num_chunks) * gdim;
      lane_packs = static_cast<uint32_t>((max_packs + denom - 1) / denom);
    } else {
      num_chunks = static_cast<int>(
          (max_packs + max_chunk_packs_full - 1) / max_chunk_packs_full);
      const int64_t denom = static_cast<int64_t>(num_chunks) * gdim;
      lane_packs = static_cast<uint32_t>((max_packs + denom - 1) / denom);
    }

    const int64_t send_packs = my_rows * row_packs;
    const int64_t recv_packs = peer_rows * row_packs;
    const int64_t own_out_base = own_out_row * row_packs;
    const int64_t peer_out_base = peer_out_row * row_packs;
    TORCH_CHECK(
        own_out_base <= 0x7fffffffll && peer_out_base <= 0x7fffffffll,
        "all_gather_i32 pack offset exceeds uint32 range");

    const c10::cuda::CUDAGuard device_guard(device_);
    const cudaStream_t stream = c10::cuda::getCurrentCUDAStream(device_).stream();
    uint4* out_u4 = reinterpret_cast<uint4*>(out_rows.data_ptr());
    const uint4* inp_u4 =
        (my_rows > 0) ? reinterpret_cast<const uint4*>(local_rows.data_ptr()) : out_u4;

    if (use_pipelined) {
      if (enable_pdl) {
        launch_ag_i32<true, true>(
            gdim, threads, stream, inp_u4, out_u4,
            static_cast<uint32_t>(send_packs), static_cast<uint32_t>(recv_packs),
            static_cast<uint32_t>(own_out_base), static_cast<uint32_t>(peer_out_base),
            lane_packs, num_chunks, skip_local_copy);
      } else {
        launch_ag_i32<true, false>(
            gdim, threads, stream, inp_u4, out_u4,
            static_cast<uint32_t>(send_packs), static_cast<uint32_t>(recv_packs),
            static_cast<uint32_t>(own_out_base), static_cast<uint32_t>(peer_out_base),
            lane_packs, num_chunks, skip_local_copy);
      }
    } else {
      if (enable_pdl) {
        launch_ag_i32<false, true>(
            gdim, threads, stream, inp_u4, out_u4,
            static_cast<uint32_t>(send_packs), static_cast<uint32_t>(recv_packs),
            static_cast<uint32_t>(own_out_base), static_cast<uint32_t>(peer_out_base),
            lane_packs, num_chunks, skip_local_copy);
      } else {
        launch_ag_i32<false, false>(
            gdim, threads, stream, inp_u4, out_u4,
            static_cast<uint32_t>(send_packs), static_cast<uint32_t>(recv_packs),
            static_cast<uint32_t>(own_out_base), static_cast<uint32_t>(peer_out_base),
            lane_packs, num_chunks, skip_local_copy);
      }
    }
    return out_rows;
  }

  // ---- Collective 2b-iii (Wave B11): Bit-Packed 3x21b TP=2 int32 Row AllGather ----
  //   Exact -33.3% PCIe wire bytes for indices in [-1, max_seqlen_k - 1] when
  //   max_seqlen_k < (1 << 21) - 2 (2,097,150). Transparently falls back to raw 32-bit
  //   all_gather_i32 when max_seqlen_k >= (1 << 21) - 2!
  torch::Tensor all_gather_i32_packed(
      const torch::Tensor& local_rows,
      torch::Tensor& out_rows,
      int64_t n0,
      int64_t n1,
      int64_t max_seqlen_k,
      int blocks = 0,
      int threads = 256,
      bool enable_pdl = false) {
    TORCH_CHECK(max_seqlen_k >= 0, "all_gather_i32_packed: max_seqlen_k must be >= 0, got ", max_seqlen_k);
    if (max_seqlen_k >= ((1ll << 21) - 2ll)) {
      return all_gather_i32(local_rows, out_rows, n0, n1, blocks, threads, enable_pdl);
    }

    check_ready();
    TORCH_CHECK(
        local_rows.is_cuda() && out_rows.is_cuda(),
        "all_gather_i32_packed: local_rows and out_rows must be CUDA tensors");
    TORCH_CHECK(
        local_rows.get_device() == device_ && out_rows.get_device() == device_,
        "all_gather_i32_packed: local_rows and out_rows must live on workspace device ", device_);
    TORCH_CHECK(
        local_rows.scalar_type() == torch::kInt32 && out_rows.scalar_type() == torch::kInt32,
        "all_gather_i32_packed requires int32 tensors");
    TORCH_CHECK(
        local_rows.is_contiguous() && out_rows.is_contiguous(),
        "all_gather_i32_packed requires contiguous tensors");
    TORCH_CHECK(
        local_rows.dim() == 2 && out_rows.dim() == 2,
        "all_gather_i32_packed requires 2D tensors [n_local, K] and [n0+n1, K]");
    TORCH_CHECK(n0 >= 0 && n1 >= 0, "all_gather_i32_packed: n0 and n1 must be non-negative");

    const int64_t my_rows = (rank_ == 0) ? n0 : n1;
    const int64_t peer_rows = (rank_ == 0) ? n1 : n0;
    const int64_t K = out_rows.size(1);
    TORCH_CHECK(
        local_rows.size(0) == my_rows && local_rows.size(1) == K,
        "all_gather_i32_packed: local_rows shape mismatch: expected [", my_rows, ", ", K,
        "], got [", local_rows.size(0), ", ", local_rows.size(1), "]");
    TORCH_CHECK(
        out_rows.size(0) == n0 + n1,
        "all_gather_i32_packed: out_rows.size(0) mismatch: expected ", n0 + n1,
        ", got ", out_rows.size(0));
    TORCH_CHECK(
        (K % 4) == 0,
        "all_gather_i32_packed requires K divisible by 4 (16-byte rows), got K=", K);

    if ((n0 == 0 && n1 == 0) || K == 0) {
      return out_rows;
    }

    const int64_t row_bytes = K * 4;
    const int64_t row_packs = K / 4;
    const int64_t own_out_row = (rank_ == 0) ? 0 : n0;
    const int64_t peer_out_row = (rank_ == 0) ? n0 : 0;

    TORCH_CHECK(
        (reinterpret_cast<uintptr_t>(out_rows.data_ptr()) & 15u) == 0u,
        "all_gather_i32_packed: out_rows pointer must be 16-byte aligned");

    bool skip_local_copy = false;
    if (my_rows > 0) {
      TORCH_CHECK(
          (reinterpret_cast<uintptr_t>(local_rows.data_ptr()) & 15u) == 0u,
          "all_gather_i32_packed: local_rows pointer must be 16-byte aligned");
      const uintptr_t inp_start = reinterpret_cast<uintptr_t>(local_rows.data_ptr());
      const size_t inp_bytes = static_cast<size_t>(my_rows) * static_cast<size_t>(row_bytes);
      const uintptr_t out_base = reinterpret_cast<uintptr_t>(out_rows.data_ptr());
      const uintptr_t own_start =
          out_base + static_cast<size_t>(own_out_row) * static_cast<size_t>(row_bytes);
      const uintptr_t peer_start =
          out_base + static_cast<size_t>(peer_out_row) * static_cast<size_t>(row_bytes);
      const size_t peer_bytes = static_cast<size_t>(peer_rows) * static_cast<size_t>(row_bytes);
      if (peer_bytes > 0) {
        const bool overlaps_peer =
            (inp_start < peer_start) ? ((peer_start - inp_start) < inp_bytes)
                                     : ((inp_start - peer_start) < peer_bytes);
        TORCH_CHECK(
            !overlaps_peer,
            "all_gather_i32_packed: local_rows must not overlap peer slice of out_rows");
      }
      if (inp_start == own_start) {
        skip_local_copy = true;
      } else {
        const bool overlaps_own =
            (inp_start < own_start) ? ((own_start - inp_start) < inp_bytes)
                                    : ((inp_start - own_start) < inp_bytes);
        TORCH_CHECK(
            !overlaps_own,
            "all_gather_i32_packed: local_rows partially overlaps own slice of out_rows");
      }
    }

    threads = validate_threads(threads);
    const int64_t max_rows = std::max(n0, n1);
    const int64_t max_raw_packs = max_rows * row_packs;
    const int64_t max_wblocks = (max_raw_packs + 95ll) / 96ll;
    const int64_t max_wire_packs = max_wblocks * 64ll;
    const int64_t max_wire_bytes = max_wire_packs * 16ll;
    TORCH_CHECK(
        max_raw_packs <= 0x7fffffffll && max_wire_packs <= 0x7fffffffll,
        "all_gather_i32_packed payload exceeds uint32 pack limit");

    // Derive gdim, use_pipelined, num_chunks, lane_wblocks ONLY from symmetric max(n0, n1).
    const int64_t slot_packs = static_cast<int64_t>(slot_stride_packs_);
    const int64_t max_ctas_by_slot = slot_packs / 64ll;
    TORCH_CHECK(max_ctas_by_slot >= 1ll, "slot_bytes too small for all_gather_i32_packed");

    int gdim = choose_blocks(max_wire_bytes, max_wblocks, blocks);
    gdim = static_cast<int>(std::min<int64_t>(gdim, max_ctas_by_slot));
    gdim = std::max(1, gdim);

    const int64_t max_lane_wb_full = slot_packs / (static_cast<int64_t>(gdim) * 64ll);
    TORCH_CHECK(max_lane_wb_full >= 1ll, "slot_bytes too small for blocks=", gdim);
    const int64_t max_chunk_wb_full = max_lane_wb_full * gdim;

    const int64_t half_packs = slot_packs / 2ll;
    const int64_t max_lane_wb_half = half_packs / (static_cast<int64_t>(gdim) * 64ll);
    const bool use_pipelined =
        (max_wblocks > max_chunk_wb_full) && (max_lane_wb_half >= 1ll);

    int num_chunks = 1;
    uint32_t lane_wblocks = 0u;
    if (use_pipelined) {
      const int64_t max_chunk_wb = max_lane_wb_half * gdim;
      const int64_t raw_chunks = (max_wblocks + max_chunk_wb - 1ll) / max_chunk_wb;
      num_chunks = static_cast<int>(std::max<int64_t>(4ll, ((raw_chunks + 1ll) / 2ll) * 2ll));
      const int64_t denom = static_cast<int64_t>(num_chunks) * gdim;
      lane_wblocks = static_cast<uint32_t>((max_wblocks + denom - 1ll) / denom);
    } else {
      num_chunks = static_cast<int>(
          (max_wblocks + max_chunk_wb_full - 1ll) / max_chunk_wb_full);
      const int64_t denom = static_cast<int64_t>(num_chunks) * gdim;
      lane_wblocks = static_cast<uint32_t>((max_wblocks + denom - 1ll) / denom);
    }

    const int64_t send_packs = my_rows * row_packs;
    const int64_t recv_packs = peer_rows * row_packs;
    const int64_t own_out_base = own_out_row * row_packs;
    const int64_t peer_out_base = peer_out_row * row_packs;
    TORCH_CHECK(
        own_out_base <= 0x7fffffffll && peer_out_base <= 0x7fffffffll,
        "all_gather_i32_packed pack offset exceeds uint32 range");

    const c10::cuda::CUDAGuard device_guard(device_);
    const cudaStream_t stream = c10::cuda::getCurrentCUDAStream(device_).stream();
    uint4* out_u4 = reinterpret_cast<uint4*>(out_rows.data_ptr());
    const uint4* inp_u4 =
        (my_rows > 0) ? reinterpret_cast<const uint4*>(local_rows.data_ptr()) : out_u4;

    if (use_pipelined) {
      if (enable_pdl) {
        launch_ag_i32_packed<true, true>(
            gdim, threads, stream, inp_u4, out_u4,
            static_cast<uint32_t>(send_packs), static_cast<uint32_t>(recv_packs),
            static_cast<uint32_t>(own_out_base), static_cast<uint32_t>(peer_out_base),
            lane_wblocks, num_chunks, skip_local_copy);
      } else {
        launch_ag_i32_packed<true, false>(
            gdim, threads, stream, inp_u4, out_u4,
            static_cast<uint32_t>(send_packs), static_cast<uint32_t>(recv_packs),
            static_cast<uint32_t>(own_out_base), static_cast<uint32_t>(peer_out_base),
            lane_wblocks, num_chunks, skip_local_copy);
      }
    } else {
      if (enable_pdl) {
        launch_ag_i32_packed<false, true>(
            gdim, threads, stream, inp_u4, out_u4,
            static_cast<uint32_t>(send_packs), static_cast<uint32_t>(recv_packs),
            static_cast<uint32_t>(own_out_base), static_cast<uint32_t>(peer_out_base),
            lane_wblocks, num_chunks, skip_local_copy);
      } else {
        launch_ag_i32_packed<false, false>(
            gdim, threads, stream, inp_u4, out_u4,
            static_cast<uint32_t>(send_packs), static_cast<uint32_t>(recv_packs),
            static_cast<uint32_t>(own_out_base), static_cast<uint32_t>(peer_out_base),
            lane_wblocks, num_chunks, skip_local_copy);
      }
    }
    return out_rows;
  }

  // ---- Collective 1f (Wave B11): Fused Decode Routed-MoE (FP32->BF16 or BF16) + AR + RMSNorm ----
  torch::Tensor ar_f32_to_bf16_rmsnorm(
      const torch::Tensor& inp,
      const torch::Tensor& norm_weight,
      torch::Tensor& out,
      double eps,
      bool enable_pdl = true,
      bool pre_staged_peer = false) {
    check_ready();
    TORCH_CHECK(
        inp.is_cuda() && norm_weight.is_cuda() && out.is_cuda(),
        "ar_f32_to_bf16_rmsnorm: inp, norm_weight, and out must be CUDA tensors");
    TORCH_CHECK(
        inp.get_device() == device_ && norm_weight.get_device() == device_ &&
            out.get_device() == device_,
        "ar_f32_to_bf16_rmsnorm: all tensors must live on workspace device ", device_);
    const bool is_fp32 = (inp.scalar_type() == torch::kFloat32);
    TORCH_CHECK(
        is_fp32 || inp.scalar_type() == torch::kBFloat16,
        "ar_f32_to_bf16_rmsnorm: inp must be float32 or bfloat16");
    if (pre_staged_peer) {
      TORCH_CHECK(!is_fp32, "ar_f32_to_bf16_rmsnorm(pre_staged_peer=True) requires bfloat16 inp");
    }
    TORCH_CHECK(
        norm_weight.scalar_type() == torch::kBFloat16 && out.scalar_type() == torch::kBFloat16,
        "ar_f32_to_bf16_rmsnorm: norm_weight and out must be bfloat16");
    TORCH_CHECK(
        inp.is_contiguous() && norm_weight.is_contiguous() && out.is_contiguous(),
        "ar_f32_to_bf16_rmsnorm: all tensors must be contiguous");
    TORCH_CHECK(
        inp.dim() >= 1 && out.dim() == inp.dim() && norm_weight.dim() == 1,
        "ar_f32_to_bf16_rmsnorm: shape rank mismatch");
    TORCH_CHECK(
        inp.numel() == out.numel(),
        "ar_f32_to_bf16_rmsnorm: inp and out must have identical numel");
    const int64_t H = norm_weight.size(0);
    TORCH_CHECK(
        H > 0 && (H % 8ll) == 0ll && inp.size(-1) == H && out.size(-1) == H,
        "ar_f32_to_bf16_rmsnorm: last dim must match norm_weight and be divisible by 8, got H=", H);
    check_storage_overlap(
        "ar_f32_to_bf16_rmsnorm", inp, out, /*allow_exact_inplace=*/!is_fp32);

    const int64_t numel = inp.numel();
    if (numel == 0) return out;
    const int64_t M = numel / H;
    TORCH_CHECK(M <= 0x7fffffffll && H <= 0x7fffffffll, "ar_f32_to_bf16_rmsnorm: M/H out of bounds");
    TORCH_CHECK(
        ((reinterpret_cast<uintptr_t>(inp.data_ptr()) |
          reinterpret_cast<uintptr_t>(norm_weight.data_ptr()) |
          reinterpret_cast<uintptr_t>(out.data_ptr())) & 15u) == 0u,
        "ar_f32_to_bf16_rmsnorm: inp, norm_weight, and out must be 16-byte aligned");

    const c10::cuda::CUDAGuard device_guard(device_);
    const cudaStream_t stream = c10::cuda::getCurrentCUDAStream(device_).stream();
    const void* inp_ptr = inp.data_ptr();
    const __nv_bfloat16* w_ptr = reinterpret_cast<const __nv_bfloat16*>(norm_weight.data_ptr());
    __nv_bfloat16* out_ptr = reinterpret_cast<__nv_bfloat16*>(out.data_ptr());

    const int64_t max_sm_rows = static_cast<int64_t>(slot_bytes_ / (static_cast<size_t>(H) * 2u));
    TORCH_CHECK(max_sm_rows >= 1, "slot_bytes too small for H=", H);
    if (pre_staged_peer) {
      TORCH_CHECK(
          M <= max_sm_rows,
          "ar_f32_to_bf16_rmsnorm(pre_staged_peer=True): M=", M,
          " exceeds single IPC slot capacity (", max_sm_rows, " rows)");
    }

    const bool fast_shape = ((H % 256ll) == 0ll) && (H >= 256ll) && (H <= 3072ll);
    if (fast_shape) {
      const int threads = static_cast<int>(H / 8ll);
      for (int64_t roff = 0; roff < M; roff += max_sm_rows) {
        const int64_t crows = std::min(max_sm_rows, M - roff);
        const int64_t default_cap = pre_staged_peer
            ? std::min<int64_t>(crows, 64ll)
            : ((H <= 1024ll)
                   ? 64ll
                   : ((crows <= 16ll) ? crows : ((crows <= 40ll) ? 16ll : 64ll)));
        const int64_t env_cap = parse_env_i64("FLAN_ML5_AR_RMSNORM_MAX_CTAS", default_cap);
        const int64_t cap =
            std::max<int64_t>(1ll, std::min<int64_t>(env_cap, static_cast<int64_t>(kMaxCTAs)));
        const int gdim = static_cast<int>(std::min<int64_t>(crows, cap));
        const void* chunk_inp = is_fp32
            ? static_cast<const void*>(reinterpret_cast<const float*>(inp_ptr) + roff * H)
            : static_cast<const void*>(reinterpret_cast<const __nv_bfloat16*>(inp_ptr) + roff * H);
        launch_ar_rmsnorm_1shot_fast(
            is_fp32, enable_pdl, pre_staged_peer, gdim, threads, stream,
            chunk_inp, w_ptr, out_ptr + roff * H,
            static_cast<uint32_t>(crows), static_cast<uint32_t>(H), static_cast<float>(eps));
      }
      return out;
    }

    const size_t gen_smem = static_cast<size_t>(H) * sizeof(__nv_bfloat16);
    check_general_smem("ar_f32_to_bf16_rmsnorm", gen_smem, H);
    for (int64_t roff = 0; roff < M; roff += max_sm_rows) {
      const int64_t crows = std::min(max_sm_rows, M - roff);
      const int gdim = static_cast<int>(std::min<int64_t>(crows, 128ll));
      launch_ar_rmsnorm_general(
          is_fp32, enable_pdl, pre_staged_peer, gdim, 256, gen_smem, stream,
          inp_ptr, w_ptr, out_ptr,
          static_cast<uint32_t>(roff), static_cast<uint32_t>(crows),
          static_cast<uint32_t>(H), static_cast<float>(eps));
    }
    return out;
  }

  // ---- Collective 1f-ii (Wave B12): Fused Decode L39/MTP AR + Residual + RMSNorm ----
  //   Supports H=3072 (L39 final_norm & MTP eagle_linear / self_attn / mlp norms) and H=768,
  //   M in [1..64] via 1-shot IPC kernel (CUDA-graph safe, 0/0/0 spills).
  //   residual_in=None, residual_out=None -> delegates directly to ar_f32_to_bf16_rmsnorm.
  //   residual_in=None, residual_out=res  -> res = AR(inp); out = RMSNorm(res, w, eps).
  //   residual_in=res,  residual_out=res  -> res = res + AR(inp); out = RMSNorm(res, w, eps).
  //   residual_in=res,  residual_out=None -> out = RMSNorm(res + AR(inp), w, eps).
  torch::Tensor ar_add_rmsnorm(
      const torch::Tensor& inp,
      const torch::Tensor& norm_weight,
      torch::Tensor& out,
      double eps,
      const c10::optional<torch::Tensor>& residual_in = c10::nullopt,
      const c10::optional<torch::Tensor>& residual_out = c10::nullopt,
      bool enable_pdl = true,
      bool pre_staged_peer = false) {
    if (!residual_in.has_value() && !residual_out.has_value()) {
      return ar_f32_to_bf16_rmsnorm(inp, norm_weight, out, eps, enable_pdl, pre_staged_peer);
    }
    check_ready();
    TORCH_CHECK(
        inp.is_cuda() && norm_weight.is_cuda() && out.is_cuda(),
        "ar_add_rmsnorm: inp, norm_weight, and out must be CUDA tensors");
    TORCH_CHECK(
        inp.get_device() == device_ && norm_weight.get_device() == device_ &&
            out.get_device() == device_,
        "ar_add_rmsnorm: all tensors must live on workspace device ", device_);
    TORCH_CHECK(
        inp.scalar_type() == torch::kBFloat16 &&
            norm_weight.scalar_type() == torch::kBFloat16 &&
            out.scalar_type() == torch::kBFloat16,
        "ar_add_rmsnorm: inp, norm_weight, and out must be bfloat16");
    TORCH_CHECK(
        inp.is_contiguous() && norm_weight.is_contiguous() && out.is_contiguous(),
        "ar_add_rmsnorm: all tensors must be contiguous");
    TORCH_CHECK(
        inp.dim() >= 1 && out.dim() == inp.dim() && norm_weight.dim() == 1,
        "ar_add_rmsnorm: shape rank mismatch");
    TORCH_CHECK(
        inp.numel() == out.numel(),
        "ar_add_rmsnorm: inp and out must have identical numel");
    const int64_t H = norm_weight.size(0);
    TORCH_CHECK(
        H > 0 && (H % 8ll) == 0ll && inp.size(-1) == H && out.size(-1) == H,
        "ar_add_rmsnorm: last dim must match norm_weight and be divisible by 8, got H=", H);

    const __nv_bfloat16* rin_ptr = nullptr;
    __nv_bfloat16* rout_ptr = nullptr;
    if (residual_in.has_value()) {
      const torch::Tensor& ri = *residual_in;
      TORCH_CHECK(
          ri.is_cuda() && ri.get_device() == device_ &&
              ri.scalar_type() == torch::kBFloat16 && ri.is_contiguous() &&
              ri.dim() == inp.dim() && ri.numel() == inp.numel() && ri.size(-1) == H,
          "ar_add_rmsnorm: residual_in layout/dtype/shape mismatch");
      TORCH_CHECK(
          ri.numel() == 0 || (reinterpret_cast<uintptr_t>(ri.data_ptr()) & 15u) == 0u,
          "ar_add_rmsnorm: residual_in must be 16-byte aligned");
      rin_ptr = reinterpret_cast<const __nv_bfloat16*>(ri.data_ptr());
    }
    if (residual_out.has_value()) {
      const torch::Tensor& ro = *residual_out;
      TORCH_CHECK(
          ro.is_cuda() && ro.get_device() == device_ &&
              ro.scalar_type() == torch::kBFloat16 && ro.is_contiguous() &&
              ro.dim() == inp.dim() && ro.numel() == inp.numel() && ro.size(-1) == H,
          "ar_add_rmsnorm: residual_out layout/dtype/shape mismatch");
      TORCH_CHECK(
          ro.numel() == 0 || (reinterpret_cast<uintptr_t>(ro.data_ptr()) & 15u) == 0u,
          "ar_add_rmsnorm: residual_out must be 16-byte aligned");
      rout_ptr = reinterpret_cast<__nv_bfloat16*>(ro.data_ptr());
    }

    check_storage_overlap("ar_add_rmsnorm(inp,out)", inp, out, /*allow_exact_inplace=*/true);
    if (residual_in.has_value()) {
      check_storage_overlap("ar_add_rmsnorm(out,residual_in)", out, *residual_in, false);
    }
    if (residual_out.has_value()) {
      check_storage_overlap("ar_add_rmsnorm(out,residual_out)", out, *residual_out, false);
      check_storage_overlap("ar_add_rmsnorm(inp,residual_out)", inp, *residual_out, false);
    }
    if (residual_in.has_value() && residual_out.has_value()) {
      check_storage_overlap(
          "ar_add_rmsnorm(residual_in,residual_out)", *residual_in, *residual_out,
          /*allow_exact_inplace=*/true);
    }

    const int64_t numel = inp.numel();
    if (numel == 0) return out;
    const int64_t M = numel / H;
    TORCH_CHECK(M <= 0x7fffffffll && H <= 0x7fffffffll, "ar_add_rmsnorm: M/H out of bounds");
    TORCH_CHECK(
        ((reinterpret_cast<uintptr_t>(inp.data_ptr()) |
          reinterpret_cast<uintptr_t>(norm_weight.data_ptr()) |
          reinterpret_cast<uintptr_t>(out.data_ptr())) & 15u) == 0u,
        "ar_add_rmsnorm: inp, norm_weight, and out must be 16-byte aligned");

    const c10::cuda::CUDAGuard device_guard(device_);
    const cudaStream_t stream = c10::cuda::getCurrentCUDAStream(device_).stream();
    const __nv_bfloat16* inp_ptr = reinterpret_cast<const __nv_bfloat16*>(inp.data_ptr());
    const __nv_bfloat16* w_ptr = reinterpret_cast<const __nv_bfloat16*>(norm_weight.data_ptr());
    __nv_bfloat16* out_ptr = reinterpret_cast<__nv_bfloat16*>(out.data_ptr());

    const int64_t max_sm_rows = static_cast<int64_t>(slot_bytes_ / (static_cast<size_t>(H) * 2u));
    TORCH_CHECK(max_sm_rows >= 1, "slot_bytes too small for H=", H);
    if (pre_staged_peer) {
      TORCH_CHECK(
          M <= max_sm_rows,
          "ar_add_rmsnorm(pre_staged_peer=True): M=", M,
          " exceeds single IPC slot capacity (", max_sm_rows, " rows)");
    }

    const bool fast_shape = ((H % 256ll) == 0ll) && (H >= 256ll) && (H <= 3072ll);
    if (fast_shape) {
      const int threads = static_cast<int>(H / 8ll);
      for (int64_t roff = 0; roff < M; roff += max_sm_rows) {
        const int64_t crows = std::min(max_sm_rows, M - roff);
        const int64_t default_cap = pre_staged_peer
            ? std::min<int64_t>(crows, 64ll)
            : ((H <= 1024ll)
                   ? 64ll
                   : ((crows <= 16ll) ? crows : ((crows <= 40ll) ? 16ll : 64ll)));
        const int64_t env_cap = parse_env_i64("FLAN_ML5_AR_RMSNORM_MAX_CTAS", default_cap);
        const int64_t cap =
            std::max<int64_t>(1ll, std::min<int64_t>(env_cap, static_cast<int64_t>(kMaxCTAs)));
        const int gdim = static_cast<int>(std::min<int64_t>(crows, cap));
        launch_ar_add_rmsnorm_1shot_fast(
            enable_pdl, pre_staged_peer, gdim, threads, stream,
            inp_ptr + roff * H, w_ptr,
            rin_ptr != nullptr ? rin_ptr + roff * H : nullptr,
            rout_ptr != nullptr ? rout_ptr + roff * H : nullptr,
            out_ptr + roff * H,
            static_cast<uint32_t>(crows), static_cast<uint32_t>(H), static_cast<float>(eps));
      }
      return out;
    }

    const size_t gen_smem = static_cast<size_t>(H) * sizeof(__nv_bfloat16);
    check_general_smem("ar_add_rmsnorm", gen_smem, H);
    for (int64_t roff = 0; roff < M; roff += max_sm_rows) {
      const int64_t crows = std::min(max_sm_rows, M - roff);
      const int gdim = static_cast<int>(std::min<int64_t>(crows, 128ll));
      launch_ar_add_rmsnorm_general(
          enable_pdl, pre_staged_peer, gdim, 256, gen_smem, stream,
          inp_ptr, w_ptr, rin_ptr, rout_ptr, out_ptr,
          static_cast<uint32_t>(roff), static_cast<uint32_t>(crows),
          static_cast<uint32_t>(H), static_cast<float>(eps));
    }
    return out;
  }

  // ---- Collective 2c: 100%-Exact Distributed Top-64 + Gumbel-Max + LSE + Draft ----
  //   Supports native BF16 (128-bit uint4 = 8 BF16s/load, 0 FP32 cast/alloc) and FP32.
  void dist_stochastic_top64_exchange(
      const torch::Tensor& logits_local,
      int64_t vocab_start,
      int64_t vocab_end,
      double scale,
      double soft_cap,
      const torch::Tensor& temperatures,
      const torch::Tensor& draft_ids,
      const torch::Tensor& seeds,
      torch::Tensor& out_global_lse,
      torch::Tensor& out_global_max,
      torch::Tensor& out_draft_logit,
      torch::Tensor& out_gumbel_id,
      torch::Tensor& out_top64_vals,
      torch::Tensor& out_top64_ids,
      torch::Tensor& out_top64_mass,
      bool enable_pdl = false) {
    check_ready();
    TORCH_CHECK(
        logits_local.is_cuda() && temperatures.is_cuda() && draft_ids.is_cuda() &&
            seeds.is_cuda() && out_global_lse.is_cuda() && out_global_max.is_cuda() &&
            out_draft_logit.is_cuda() && out_gumbel_id.is_cuda() &&
            out_top64_vals.is_cuda() && out_top64_ids.is_cuda() &&
            out_top64_mass.is_cuda(),
        "All tensors for dist_stochastic_top64_exchange must be CUDA tensors");
    TORCH_CHECK(
        logits_local.get_device() == device_ && temperatures.get_device() == device_ &&
            draft_ids.get_device() == device_ && seeds.get_device() == device_ &&
            out_global_lse.get_device() == device_ && out_global_max.get_device() == device_ &&
            out_draft_logit.get_device() == device_ && out_gumbel_id.get_device() == device_ &&
            out_top64_vals.get_device() == device_ && out_top64_ids.get_device() == device_ &&
            out_top64_mass.get_device() == device_,
        "All tensors must live on workspace device ", device_);
    TORCH_CHECK(
        logits_local.scalar_type() == torch::kFloat32 ||
            logits_local.scalar_type() == torch::kBFloat16,
        "logits_local must be float32 or bfloat16");
    TORCH_CHECK(
        temperatures.scalar_type() == torch::kFloat32 &&
            out_global_lse.scalar_type() == torch::kFloat32 &&
            out_global_max.scalar_type() == torch::kFloat32 &&
            out_draft_logit.scalar_type() == torch::kFloat32 &&
            out_top64_vals.scalar_type() == torch::kFloat32 &&
            out_top64_mass.scalar_type() == torch::kFloat32,
        "temperatures and float outputs must be float32");
    TORCH_CHECK(
        draft_ids.scalar_type() == torch::kInt64 &&
            seeds.scalar_type() == torch::kInt64 &&
            out_gumbel_id.scalar_type() == torch::kInt64 &&
            out_top64_ids.scalar_type() == torch::kInt64,
        "draft_ids/seeds/id outputs must be int64");
    TORCH_CHECK(
        logits_local.is_contiguous() && temperatures.is_contiguous() &&
            draft_ids.is_contiguous() && seeds.is_contiguous() &&
            out_global_lse.is_contiguous() && out_global_max.is_contiguous() &&
            out_draft_logit.is_contiguous() && out_gumbel_id.is_contiguous() &&
            out_top64_vals.is_contiguous() && out_top64_ids.is_contiguous() &&
            out_top64_mass.is_contiguous(),
        "All tensors for dist_stochastic_top64_exchange must be contiguous");

    TORCH_CHECK(logits_local.dim() == 2, "logits_local must be 2D [M, V_local]");
    const int64_t M = logits_local.size(0);
    const int64_t v_local = logits_local.size(1);
    TORCH_CHECK(
        temperatures.numel() == M && draft_ids.numel() == M && seeds.numel() == M &&
            out_global_lse.numel() == M && out_global_max.numel() == M &&
            out_draft_logit.numel() == M && out_gumbel_id.numel() == M &&
            out_top64_mass.numel() == M,
        "1D per-row tensors must have numel == M (", M, ")");
    TORCH_CHECK(
        out_top64_vals.dim() == 2 && out_top64_vals.size(0) == M && out_top64_vals.size(1) == 64 &&
            out_top64_ids.dim() == 2 && out_top64_ids.size(0) == M && out_top64_ids.size(1) == 64,
        "out_top64_vals and out_top64_ids must have shape [M, 64]");

    if (M == 0) return;

    // P0-8 / New P2 #2: Reject aliasing among outputs and between outputs and inputs
    // because Stage 2 uses output buffers as scratch in multi_row mode.
    const torch::Tensor* ins[4] = {&logits_local, &temperatures, &draft_ids, &seeds};
    const torch::Tensor* outs[7] = {
        &out_global_lse,
        &out_global_max,
        &out_draft_logit,
        &out_gumbel_id,
        &out_top64_vals,
        &out_top64_ids,
        &out_top64_mass,
    };
    for (int i = 0; i < 7; ++i) {
      for (int j = 0; j < 4; ++j) {
        check_storage_overlap(
            "dist_stochastic_top64_exchange", *ins[j], *outs[i], /*allow_exact_inplace=*/false);
      }
      for (int k = i + 1; k < 7; ++k) {
        check_storage_overlap(
            "dist_stochastic_top64_exchange", *outs[i], *outs[k], /*allow_exact_inplace=*/false);
      }
    }

    const c10::cuda::CUDAGuard device_guard(device_);
    const cudaStream_t stream = c10::cuda::getCurrentCUDAStream(device_).stream();
    const bool is_bf16 = (logits_local.scalar_type() == torch::kBFloat16);
    launch_dist_top64_exchange_raw(
        logits_local.data_ptr(),
        is_bf16,
        M,
        v_local,
        vocab_start,
        vocab_end,
        scale,
        soft_cap,
        temperatures.data_ptr<float>(),
        draft_ids.data_ptr<int64_t>(),
        seeds.data_ptr<int64_t>(),
        out_global_lse.data_ptr<float>(),
        out_global_max.data_ptr<float>(),
        out_draft_logit.data_ptr<float>(),
        out_gumbel_id.data_ptr<int64_t>(),
        out_top64_vals.data_ptr<float>(),
        out_top64_ids.data_ptr<int64_t>(),
        out_top64_mass.data_ptr<float>(),
        enable_pdl,
        stream);
  }

  // ---- Collective 2d: Zero-Fallback Zero-D2H-Sync Stochastic + MTP Rejection ----
  //   Handles ALL valid (T > 0, top_p in (0, 1], top_k >= 0, min_p in [0, 1]) on GPU
  //   with ZERO D2H syncs and ZERO full-vocab all-to-all fallback (100% CUDA-graph
  //   capture & replay safe!). When all_unseeded == true, NEVER reads ss_seeds and
  //   derives TP-identical rng_seed = (step_counter << 16) ^ req_idx on both ranks.
  bool dist_stochastic_mtp_sample(
      torch::Tensor& local_logits,
      const torch::Tensor& cu_num_logits,
      const torch::Tensor& expanded_idx,
      const torch::Tensor& positions,
      const c10::optional<torch::Tensor>& draft_sampled,
      const torch::Tensor& ss_temp,
      const torch::Tensor& ss_top_p,
      const torch::Tensor& ss_top_k,
      const torch::Tensor& ss_min_p,
      const c10::optional<torch::Tensor>& ss_seeds,
      const c10::optional<torch::Tensor>& lbs_min_lens,
      const c10::optional<torch::Tensor>& lbs_num_stops,
      const c10::optional<torch::Tensor>& lbs_stop_ids,
      int64_t max_stops,
      int64_t vocab_start,
      int64_t vocab_end,
      int64_t vocab_size,
      double scale,
      double soft_cap,
      int64_t step_counter,
      int64_t decode_width,
      bool has_drafts,
      bool all_pure_temp,
      bool all_cpu_certified,
      torch::Tensor& out_sampled_token_ids,
      torch::Tensor& out_num_sampled_raw,
      bool enable_pdl = false,
      bool all_unseeded = false,
      bool fast_delta = true) {
    check_ready();
    (void)all_cpu_certified;
    TORCH_CHECK(
        local_logits.is_cuda() && cu_num_logits.is_cuda() && expanded_idx.is_cuda() &&
            positions.is_cuda() && ss_temp.is_cuda() && ss_top_p.is_cuda() &&
            ss_top_k.is_cuda() && ss_min_p.is_cuda() &&
            out_sampled_token_ids.is_cuda() && out_num_sampled_raw.is_cuda(),
        "All tensors for dist_stochastic_mtp_sample must be CUDA tensors");
    TORCH_CHECK(
        local_logits.get_device() == device_ && cu_num_logits.get_device() == device_ &&
            expanded_idx.get_device() == device_ && positions.get_device() == device_ &&
            ss_temp.get_device() == device_ && ss_top_p.get_device() == device_ &&
            ss_top_k.get_device() == device_ && ss_min_p.get_device() == device_ &&
            out_sampled_token_ids.get_device() == device_ &&
            out_num_sampled_raw.get_device() == device_,
        "All tensors for dist_stochastic_mtp_sample must live on workspace device ", device_);
    TORCH_CHECK(
        local_logits.dim() == 2 && local_logits.is_contiguous(),
        "local_logits must be contiguous 2D [M, V_local]");
    TORCH_CHECK(
        local_logits.scalar_type() == torch::kBFloat16 ||
            local_logits.scalar_type() == torch::kFloat32,
        "local_logits must be bfloat16 or float32");
    TORCH_CHECK(
        cu_num_logits.is_contiguous() && expanded_idx.is_contiguous() &&
            positions.is_contiguous() && ss_temp.is_contiguous() &&
            ss_top_p.is_contiguous() && ss_top_k.is_contiguous() &&
            ss_min_p.is_contiguous() &&
            out_sampled_token_ids.is_contiguous() && out_num_sampled_raw.is_contiguous(),
        "All tensors for dist_stochastic_mtp_sample must be contiguous");
    TORCH_CHECK(
        cu_num_logits.scalar_type() == torch::kInt32 ||
            cu_num_logits.scalar_type() == torch::kInt64,
        "cu_num_logits must be int32 or int64");
    TORCH_CHECK(
        expanded_idx.scalar_type() == torch::kInt32 ||
            expanded_idx.scalar_type() == torch::kInt64,
        "expanded_idx must be int32 or int64");
    TORCH_CHECK(
        positions.scalar_type() == torch::kInt32 || positions.scalar_type() == torch::kInt64,
        "positions must be int32 or int64");
    TORCH_CHECK(
        ss_temp.scalar_type() == torch::kFloat32 && ss_top_p.scalar_type() == torch::kFloat32 &&
            ss_top_k.scalar_type() == torch::kInt32 &&
            ss_min_p.scalar_type() == torch::kFloat32,
        "SamplingStates dtypes mismatch");
    TORCH_CHECK(
        out_sampled_token_ids.scalar_type() == torch::kInt32 ||
            out_sampled_token_ids.scalar_type() == torch::kInt64,
        "out_sampled_token_ids must be int32 or int64");
    TORCH_CHECK(
        out_num_sampled_raw.scalar_type() == torch::kInt32 ||
            out_num_sampled_raw.scalar_type() == torch::kInt64,
        "out_num_sampled_raw must be int32 or int64");

    const void* seeds_ptr = nullptr;
    bool seeds_is_i64 = true;
    int64_t state_len = ss_temp.numel();
    if (!all_unseeded) {
      TORCH_CHECK(ss_seeds.has_value(), "ss_seeds required when all_unseeded=False");
      const torch::Tensor& sd = *ss_seeds;
      TORCH_CHECK(
          sd.is_cuda() && sd.get_device() == device_ && sd.is_contiguous(),
          "ss_seeds must be a contiguous CUDA tensor on workspace device ", device_);
      TORCH_CHECK(
          sd.scalar_type() == torch::kInt64 || sd.scalar_type() == torch::kInt32,
          "ss_seeds must be int64 or int32");
      seeds_ptr = sd.data_ptr();
      seeds_is_i64 = (sd.scalar_type() == torch::kInt64);
      state_len = std::min<int64_t>(state_len, sd.numel());
    }

    const int64_t M = local_logits.size(0);
    const int64_t v_local = local_logits.size(1);
    const int64_t num_reqs = cu_num_logits.numel() - 1;
    TORCH_CHECK(num_reqs >= 0, "cu_num_logits must have length num_reqs + 1 >= 1");
    if (num_reqs == 0 || M == 0) {
      return true;
    }

    TORCH_CHECK(
        expanded_idx.numel() == M && positions.numel() == M,
        "expanded_idx and positions must have numel == M (", M, ")");
    TORCH_CHECK(decode_width >= 1, "decode_width must be >= 1");
    TORCH_CHECK(
        out_sampled_token_ids.numel() == num_reqs * decode_width,
        "out_sampled_token_ids numel mismatch: expected ", num_reqs * decode_width,
        ", got ", out_sampled_token_ids.numel());
    TORCH_CHECK(
        out_num_sampled_raw.numel() == num_reqs,
        "out_num_sampled_raw numel mismatch: expected ", num_reqs,
        ", got ", out_num_sampled_raw.numel());

    const void* draft_ptr = nullptr;
    bool draft_is_i64 = true;
    if (has_drafts) {
      TORCH_CHECK(draft_sampled.has_value(), "draft_sampled required when has_drafts=True");
      const torch::Tensor& ds = *draft_sampled;
      TORCH_CHECK(
          ds.is_cuda() && ds.get_device() == device_ && ds.is_contiguous() && ds.numel() == M,
          "draft_sampled must be contiguous CUDA tensor of numel M on workspace device");
      TORCH_CHECK(
          ds.scalar_type() == torch::kInt32 || ds.scalar_type() == torch::kInt64,
          "draft_sampled must be int32 or int64");
      draft_ptr = ds.data_ptr();
      draft_is_i64 = (ds.scalar_type() == torch::kInt64);
    }

    const c10::cuda::CUDAGuard device_guard(device_);
    const cudaStream_t stream = c10::cuda::getCurrentCUDAStream(device_).stream();

    if (!all_pure_temp) {
      state_len = std::min<int64_t>(
          state_len,
          std::min<int64_t>(
              ss_top_p.numel(),
              std::min<int64_t>(ss_top_k.numel(), ss_min_p.numel())));
    }

    // Optional Launch 0: 1-launch in-place local min_tokens stop-token -inf masking.
    if (max_stops > 0 && lbs_min_lens.has_value() && lbs_num_stops.has_value() &&
        lbs_stop_ids.has_value()) {
      apply_local_min_tokens_inplace(
          local_logits,
          positions,
          expanded_idx,
          *lbs_min_lens,
          *lbs_num_stops,
          *lbs_stop_ids,
          vocab_start,
          vocab_end,
          max_stops);
    }

    // Use static raw-cudaMalloc scratch for M <= 256 (zero allocations on hot path),
    // with seamless dynamic fallback for M > 256.
    torch::Tensor dyn_scratch;
    uint8_t* scratch_base = sample_scratch_;
    if (M > kMaxSampleScratchM) {
      const size_t need = compute_sample_scratch_bytes(M);
      dyn_scratch = torch::empty(
          {static_cast<int64_t>(need)},
          torch::TensorOptions().dtype(torch::kUInt8).device(local_logits.device()));
      scratch_base = dyn_scratch.data_ptr<uint8_t>();
    }
    const SampleScratchView sc = make_sample_scratch_view(scratch_base, M);

    const bool cu_is_i64 = (cu_num_logits.scalar_type() == torch::kInt64);
    const bool exp_idx_is_i64 = (expanded_idx.scalar_type() == torch::kInt64);
    const bool pos_is_i64 = (positions.scalar_type() == torch::kInt64);
    const bool out_tok_is_i64 = (out_sampled_token_ids.scalar_type() == torch::kInt64);
    const bool out_ns_is_i64 = (out_num_sampled_raw.scalar_type() == torch::kInt64);

    // Launch 1: Fused prep (bounds-checked sampling params + verify_draft_ids + Mueller hash RNG).
    tp2_dist_stoch_prep_kernel<<<static_cast<unsigned int>(num_reqs), 64u, 0, stream>>>(
        cu_num_logits.data_ptr(),
        cu_is_i64,
        expanded_idx.data_ptr(),
        exp_idx_is_i64,
        positions.data_ptr(),
        pos_is_i64,
        draft_ptr,
        draft_is_i64,
        has_drafts,
        ss_temp.data_ptr<float>(),
        ss_top_p.data_ptr<float>(),
        ss_top_k.data_ptr<int32_t>(),
        ss_min_p.data_ptr<float>(),
        seeds_ptr,
        seeds_is_i64,
        num_reqs,
        M,
        state_len,
        step_counter,
        vocab_size,
        all_pure_temp,
        all_unseeded,
        sc.row_temp,
        sc.row_top_p,
        sc.row_top_k,
        sc.row_min_p,
        sc.verify_draft_ids,
        sc.gumbel_seeds,
        sc.u_accept,
        sc.u_sample,
        sc.row_meta_invalid,
        sc.certified_flag);
    C10_CUDA_KERNEL_LAUNCH_CHECK();

    // Launch 2: Native BF16/FP32 exact distributed Top-64 + Gumbel-Max + LSE + Draft IPC.
    const bool is_bf16 = (local_logits.scalar_type() == torch::kBFloat16);
    launch_dist_top64_exchange_raw(
        local_logits.data_ptr(),
        is_bf16,
        M,
        v_local,
        vocab_start,
        vocab_end,
        scale,
        soft_cap,
        sc.row_temp,
        sc.verify_draft_ids,
        sc.gumbel_seeds,
        sc.global_lse,
        sc.global_max,
        sc.draft_logit,
        sc.gumbel_id,
        sc.top64_vals,
        sc.top64_ids,
        sc.top64_mass,
        enable_pdl,
        stream);

    // Launch 2b + 2c: Zero-fallback exact distributed tail top_p / min_p / top_k.
    // Skipped completely when all_pure_temp == true; otherwise classifies on GPU and
    // exits in ~1.5 us with 0 PCIe traffic when uncert_count == 0 (ZERO D2H syncs!).
    if (!all_pure_temp) {
      tp2_dist_stoch_classify_tail_kernel<<<1u, 256u, 0, stream>>>(
          sc.row_top_p,
          sc.row_top_k,
          sc.row_min_p,
          sc.row_meta_invalid,
          sc.global_lse,
          sc.global_max,
          sc.top64_vals,
          sc.top64_mass,
          M,
          fast_delta,
          sc.row_uncert,
          sc.uncert_rows,
          sc.uncert_count,
          sc.tail_max_rounds);
      C10_CUDA_KERNEL_LAUNCH_CHECK();

      const int max_tail_ctas_by_slot =
          static_cast<int>(slot_bytes_ / kTailHistPayloadBytes);
      TORCH_CHECK(
          max_tail_ctas_by_slot >= 1,
          "slot_bytes=", slot_bytes_, " too small for distributed tail histogram");
      const int gdim_tail = static_cast<int>(std::min<int64_t>(
          M, std::min<int64_t>(kMaxCTAs, max_tail_ctas_by_slot)));
      const int64_t valid_cols =
          std::max<int64_t>(0, std::min<int64_t>(v_local, vocab_end - vocab_start));

      if (is_bf16) {
        if (enable_pdl) {
          launch_dist_stoch_tail<__nv_bfloat16, true>(
              gdim_tail, stream, reinterpret_cast<const __nv_bfloat16*>(local_logits.data_ptr()),
              sc, v_local, valid_cols, vocab_start, static_cast<float>(scale),
              static_cast<float>(soft_cap), fast_delta);
        } else {
          launch_dist_stoch_tail<__nv_bfloat16, false>(
              gdim_tail, stream, reinterpret_cast<const __nv_bfloat16*>(local_logits.data_ptr()),
              sc, v_local, valid_cols, vocab_start, static_cast<float>(scale),
              static_cast<float>(soft_cap), fast_delta);
        }
      } else {
        if (enable_pdl) {
          launch_dist_stoch_tail<float, true>(
              gdim_tail, stream, local_logits.data_ptr<float>(),
              sc, v_local, valid_cols, vocab_start, static_cast<float>(scale),
              static_cast<float>(soft_cap), fast_delta);
        } else {
          launch_dist_stoch_tail<float, false>(
              gdim_tail, stream, local_logits.data_ptr<float>(),
              sc, v_local, valid_cols, vocab_start, static_cast<float>(scale),
              static_cast<float>(soft_cap), fast_delta);
        }
      }
    }

    // Launch 3: Fused 64-thread top-64 / tail merge + sequential MTP rejection.
    tp2_dist_stoch_finalize_mtp_kernel<<<static_cast<unsigned int>(num_reqs), 64u, 0, stream>>>(
        cu_num_logits.data_ptr(),
        cu_is_i64,
        sc.row_top_p,
        sc.row_top_k,
        sc.row_min_p,
        sc.row_meta_invalid,
        sc.row_uncert,
        sc.tail_p_draft,
        sc.tail_sampled,
        sc.verify_draft_ids,
        sc.u_accept,
        sc.u_sample,
        sc.global_lse,
        sc.global_max,
        sc.draft_logit,
        sc.gumbel_id,
        sc.top64_vals,
        sc.top64_ids,
        sc.top64_mass,
        num_reqs,
        M,
        state_len,
        decode_width,
        has_drafts,
        all_pure_temp,
        all_cpu_certified,
        out_sampled_token_ids.data_ptr(),
        out_tok_is_i64,
        out_num_sampled_raw.data_ptr(),
        out_ns_is_i64,
        sc.certified_flag);
    C10_CUDA_KERNEL_LAUNCH_CHECK();

    // Zero D2H syncs: 100% asynchronous & CUDA-graph capture/replay safe!
    return true;
  }

  // ---- Collective 3a: 1-CTA Fast Scalar Pair Exchange ----
  void exchange_pairs_f32_i64(
      const torch::Tensor& local_vals,
      const torch::Tensor& local_idxs,
      torch::Tensor& out_peer_vals,
      torch::Tensor& out_peer_idxs,
      bool enable_pdl = false) {
    launch_pairs_impl<false>(
        local_vals, local_idxs, out_peer_vals, out_peer_idxs, enable_pdl);
  }

  // ---- Collective 3b: 1-CTA Fast Scalar Argmax Reduce ----
  void argmax_reduce_f32_i64(
      const torch::Tensor& local_vals,
      const torch::Tensor& local_idxs,
      torch::Tensor& out_best_vals,
      torch::Tensor& out_best_idxs,
      bool enable_pdl = false) {
    launch_pairs_impl<true>(
        local_vals, local_idxs, out_best_vals, out_best_idxs, enable_pdl);
  }

  // ---- Collective 1c: Pure Hardware Copy-Engine Bit-Exact BF16 TP=2 AllReduce ----
  torch::Tensor all_reduce_bf16_dma(
      const torch::Tensor& inp,
      torch::Tensor& out,
      int blocks = 0,
      int threads = 256) {
    check_ready();
    TORCH_CHECK(inp.is_cuda() && out.is_cuda(), "inp and out must be CUDA tensors");
    TORCH_CHECK(
        inp.get_device() == device_ && out.get_device() == device_,
        "inp and out must live on workspace device ", device_);
    TORCH_CHECK(
        inp.scalar_type() == torch::kBFloat16 && out.scalar_type() == torch::kBFloat16,
        "all_reduce_bf16_dma requires bfloat16 tensors");
    TORCH_CHECK(inp.is_contiguous() && out.is_contiguous(), "inp and out must be contiguous");
    TORCH_CHECK(inp.numel() == out.numel(), "inp and out must have identical numel");
    check_storage_overlap("all_reduce_bf16_dma", inp, out, /*allow_exact_inplace=*/true);

    const int64_t numel = inp.numel();
    if (numel == 0) return out;
    threads = validate_threads(threads);

    const c10::cuda::CUDAGuard device_guard(device_);
    const cudaStream_t stream = c10::cuda::getCurrentCUDAStream(device_).stream();
    const __nv_bfloat16* inp_ptr = reinterpret_cast<const __nv_bfloat16*>(inp.data_ptr());
    __nv_bfloat16* out_ptr = reinterpret_cast<__nv_bfloat16*>(out.data_ptr());
    const bool aligned = ((reinterpret_cast<uintptr_t>(inp_ptr) |
                           reinterpret_cast<uintptr_t>(out_ptr)) &
                          15u) == 0u;

    // Max elements per slot aligned to 8 elems (16B) so multi-chunk offsets keep alignment.
    const int64_t max_chunk_elems = static_cast<int64_t>((slot_bytes_ / 2u) & ~static_cast<size_t>(7u));
    TORCH_CHECK(max_chunk_elems >= 8, "slot_bytes too small for all_reduce_bf16_dma");

    if (numel <= max_chunk_elems) {
      // Single-chunk fast path directly on compute_stream (zero fork/join event latency).
      const int s = host_dma_slot_;
      host_dma_slot_ ^= 1;
      const size_t nbytes = static_cast<size_t>(numel) * 2u;
      const uint32_t full_packs = static_cast<uint32_t>(numel / 8ll);
      const int tail_elems = static_cast<int>(numel - static_cast<int64_t>(full_packs) * 8ll);
      const int gdim = choose_dma_sm_blocks(
          static_cast<int64_t>(nbytes), std::max<int64_t>(1ll, (full_packs + 31u) / 32u), blocks);

      dma2_pre_copy_wait_kernel<true><<<1, 1, 0, stream>>>(
          local_dma2_tx_seq(s),
          local_dma2_consumed(s),
          local_call_epoch(),
          local_dma2_seen_sm_epoch(),
          local_dma2_rendez_flag(),
          peer_dma2_rendez_flag(),
          local_dma2_rendez_epoch());
      C10_CUDA_KERNEL_LAUNCH_CHECK();

      cudaError_t err = cudaMemcpyAsync(
          peer_slot_bytes_ptr(s), inp_ptr, nbytes, cudaMemcpyDeviceToDevice, stream);
      TORCH_CHECK(err == cudaSuccess, "all_reduce_bf16_dma cudaMemcpyAsync failed: ", cudaGetErrorString(err));

      dma2_signal_and_wait_single_kernel<<<1, 1, 0, stream>>>(
          local_dma2_tx_seq(s),
          local_dma2_rx_seq(s),
          peer_dma2_arrived(s),
          local_dma2_arrived(s),
          local_dma2_local_sent(s),
          nullptr);
      C10_CUDA_KERNEL_LAUNCH_CHECK();

      launch_dma2_bf16_reduce(
          aligned, /*wait_exit=*/true, gdim, threads, stream,
          inp_ptr, local_slot_bf16(s), out_ptr, full_packs, tail_elems, s);
      return out;
    }

    // Multi-chunk 2-stream overlapped path (dma_stream_ pushes next chunk via Copy Engine
    // while compute_stream reduces previous chunk; fork/join events are CUDA-graph safe).
    int64_t num_chunks = (numel + max_chunk_elems - 1ll) / max_chunk_elems;
    int64_t chunk_step = (((numel + num_chunks - 1ll) / num_chunks) + 7ll) & ~7ll;
    chunk_step = std::min(chunk_step, max_chunk_elems);
    num_chunks = (numel + chunk_step - 1ll) / chunk_step;

    cudaError_t err = cudaEventRecord(ev_compute_to_dma_, stream);
    TORCH_CHECK(err == cudaSuccess, "cudaEventRecord(compute_to_dma) failed: ", cudaGetErrorString(err));
    err = cudaStreamWaitEvent(dma_stream_, ev_compute_to_dma_, 0);
    TORCH_CHECK(err == cudaSuccess, "cudaStreamWaitEvent(dma_stream) failed: ", cudaGetErrorString(err));

    for (int64_t c = 0; c < num_chunks; ++c) {
      const int s = host_dma_slot_;
      host_dma_slot_ ^= 1;
      const int64_t off = c * chunk_step;
      const int64_t celems = std::min(chunk_step, numel - off);
      const size_t cbytes = static_cast<size_t>(celems) * 2u;
      const uint32_t full_packs = static_cast<uint32_t>(celems / 8ll);
      const int tail_elems = static_cast<int>(celems - static_cast<int64_t>(full_packs) * 8ll);
      const int gdim = choose_dma_sm_blocks(
          static_cast<int64_t>(cbytes), std::max<int64_t>(1ll, (full_packs + 31u) / 32u), blocks);

      if (c == 0) {
        dma2_pre_copy_wait_kernel<true><<<1, 1, 0, dma_stream_>>>(
            local_dma2_tx_seq(s),
            local_dma2_consumed(s),
            local_call_epoch(),
            local_dma2_seen_sm_epoch(),
            local_dma2_rendez_flag(),
            peer_dma2_rendez_flag(),
            local_dma2_rendez_epoch());
        C10_CUDA_KERNEL_LAUNCH_CHECK();
      } else if (c >= 2) {
        dma2_pre_copy_wait_kernel<false><<<1, 1, 0, dma_stream_>>>(
            local_dma2_tx_seq(s),
            local_dma2_consumed(s),
            local_call_epoch(),
            local_dma2_seen_sm_epoch(),
            local_dma2_rendez_flag(),
            peer_dma2_rendez_flag(),
            local_dma2_rendez_epoch());
        C10_CUDA_KERNEL_LAUNCH_CHECK();
      }

      err = cudaMemcpyAsync(
          peer_slot_bytes_ptr(s), inp_ptr + off, cbytes, cudaMemcpyDeviceToDevice, dma_stream_);
      TORCH_CHECK(err == cudaSuccess, "all_reduce_bf16_dma cudaMemcpyAsync failed: ", cudaGetErrorString(err));

      dma2_post_copy_signal_kernel<<<1, 1, 0, dma_stream_>>>(
          local_dma2_tx_seq(s), peer_dma2_arrived(s), local_dma2_local_sent(s), nullptr);
      C10_CUDA_KERNEL_LAUNCH_CHECK();

      dma2_wait_arrived_and_sent_kernel<<<1, 1, 0, stream>>>(
          local_dma2_rx_seq(s), local_dma2_arrived(s), local_dma2_local_sent(s));
      C10_CUDA_KERNEL_LAUNCH_CHECK();

      const bool is_last = (c == num_chunks - 1);
      launch_dma2_bf16_reduce(
          aligned, is_last, gdim, threads, stream,
          inp_ptr + off, local_slot_bf16(s), out_ptr + off, full_packs, tail_elems, s);
    }

    err = cudaEventRecord(ev_dma_to_compute_, dma_stream_);
    TORCH_CHECK(err == cudaSuccess, "cudaEventRecord(dma_to_compute) failed: ", cudaGetErrorString(err));
    err = cudaStreamWaitEvent(stream, ev_dma_to_compute_, 0);
    TORCH_CHECK(err == cudaSuccess, "cudaStreamWaitEvent(compute_stream) failed: ", cudaGetErrorString(err));
    return out;
  }

  // ---- Collective 1d: Copy-Engine DMA + 100% Bit-Exact BF12-Wire TP=2 AllReduce ----
  torch::Tensor all_reduce_bf16_dma_bf12(
      const torch::Tensor& inp,
      torch::Tensor& out,
      int blocks = 0,
      int threads = 256) {
    check_ready();
    TORCH_CHECK(inp.is_cuda() && out.is_cuda(), "inp and out must be CUDA tensors");
    TORCH_CHECK(
        inp.get_device() == device_ && out.get_device() == device_,
        "inp and out must live on workspace device ", device_);
    TORCH_CHECK(
        inp.scalar_type() == torch::kBFloat16 && out.scalar_type() == torch::kBFloat16,
        "all_reduce_bf16_dma_bf12 requires bfloat16 tensors");
    TORCH_CHECK(inp.is_contiguous() && out.is_contiguous(), "inp and out must be contiguous");
    TORCH_CHECK(inp.numel() == out.numel(), "inp and out must have identical numel");
    check_storage_overlap("all_reduce_bf16_dma_bf12", inp, out, /*allow_exact_inplace=*/true);

    const int64_t numel = inp.numel();
    if (numel == 0) return out;
    threads = validate_threads(threads);

    const c10::cuda::CUDAGuard device_guard(device_);
    const cudaStream_t stream = c10::cuda::getCurrentCUDAStream(device_).stream();
    const __nv_bfloat16* inp_ptr = reinterpret_cast<const __nv_bfloat16*>(inp.data_ptr());
    __nv_bfloat16* out_ptr = reinterpret_cast<__nv_bfloat16*>(out.data_ptr());
    const bool aligned = ((reinterpret_cast<uintptr_t>(inp_ptr) |
                           reinterpret_cast<uintptr_t>(out_ptr)) &
                          15u) == 0u;

    const size_t pipe_cap = resolve_bf12_pipe_cap(numel);
    const int64_t max_chunk_elems = static_cast<int64_t>(max_bf12_chunk_elems(pipe_cap));
    TORCH_CHECK(max_chunk_elems >= 256, "slot_bytes too small for all_reduce_bf16_dma_bf12");

    if (numel <= max_chunk_elems) {
      // Single-chunk fast path on compute_stream: pack releases all SMs immediately;
      // tiny <<<1, 1>>> pre-copy wait handles SM epoch rendezvous + slot consume without
      // pinning 128 CTAs during rank skew!
      const int s = host_dma_slot_;
      host_dma_slot_ ^= 1;
      const Bf12ChunkLayout lay = compute_bf12_layout(static_cast<uint32_t>(numel));
      const int warps_per_cta = threads >> 5;
      const int64_t work_ctas =
          std::max<int64_t>(1ll, (static_cast<int64_t>(lay.num_warp_tiles) + warps_per_cta - 1) / warps_per_cta);
      const int gdim = choose_dma_sm_blocks(numel * 2ll, work_ctas, blocks);

      launch_dma2_bf12_pack(aligned, gdim, threads, stream, inp_ptr, local_pack_slot(s), lay);

      dma2_pre_copy_wait_kernel<true><<<1, 1, 0, stream>>>(
          local_dma2_tx_seq(s),
          local_dma2_consumed(s),
          local_call_epoch(),
          local_dma2_seen_sm_epoch(),
          local_dma2_rendez_flag(),
          peer_dma2_rendez_flag(),
          local_dma2_rendez_epoch());
      C10_CUDA_KERNEL_LAUNCH_CHECK();

      cudaError_t err = cudaMemcpyAsync(
          peer_slot_bytes_ptr(s), local_pack_slot(s), lay.total_bytes,
          cudaMemcpyDeviceToDevice, stream);
      TORCH_CHECK(err == cudaSuccess, "all_reduce_bf16_dma_bf12 cudaMemcpyAsync failed: ", cudaGetErrorString(err));

      dma2_signal_and_wait_single_kernel<<<1, 1, 0, stream>>>(
          local_dma2_tx_seq(s),
          local_dma2_rx_seq(s),
          peer_dma2_arrived(s),
          local_dma2_arrived(s),
          local_dma2_local_sent(s),
          reinterpret_cast<uint32_t*>(local_pack_slot(s)));
      C10_CUDA_KERNEL_LAUNCH_CHECK();

      launch_dma2_bf12_unpack_reduce(
          aligned, /*wait_exit=*/true, gdim, threads, stream,
          inp_ptr, local_slot_bytes_ptr(s), out_ptr, lay, s);
      return out;
    }

    // Zero-bubble, zero-SM-stall 2-stream overlapped pipeline:
    //   compute_stream runs pure-compute pack(c) (releasing all SMs immediately) and
    //   unpack(c), while dma_stream_ overlaps <<<1, 1>>> pre_copy_wait with pack(c)
    //   and streams back-to-back CE cudaMemcpyAsync + post_copy_signal [fused hdr zero]!
    int64_t num_chunks = (numel + max_chunk_elems - 1ll) / max_chunk_elems;
    int64_t chunk_step = (((numel + num_chunks - 1ll) / num_chunks) + 255ll) & ~255ll;
    chunk_step = std::min(chunk_step, max_chunk_elems);
    num_chunks = (numel + chunk_step - 1ll) / chunk_step;

    const int start_slot = host_dma_slot_;
    host_dma_slot_ ^= static_cast<int>(num_chunks & 1ll);
    const int warps_per_cta = threads >> 5;
    cudaStreamCaptureStatus cap_st = cudaStreamCaptureStatusNone;
    const bool is_capturing =
        (cudaStreamIsCapturing(stream, &cap_st) == cudaSuccess &&
         cap_st != cudaStreamCaptureStatusNone);

    auto issue_pack_and_dma = [&](int64_t c) {
      const int s = (start_slot + static_cast<int>(c)) & 1;
      const int64_t off = c * chunk_step;
      const uint32_t celems = static_cast<uint32_t>(std::min(chunk_step, numel - off));
      const Bf12ChunkLayout lay = compute_bf12_layout(celems);
      const int64_t work_ctas =
          std::max<int64_t>(1ll, (static_cast<int64_t>(lay.num_warp_tiles) + warps_per_cta - 1) / warps_per_cta);
      const int gdim = choose_dma_sm_blocks(static_cast<int64_t>(celems) * 2ll, work_ctas, blocks);

      cudaError_t err = cudaSuccess;
      if (c == 0) {
        err = cudaEventRecord(ev_pre_pack_[0], stream);
        TORCH_CHECK(err == cudaSuccess, "cudaEventRecord(bf12 pre_pack) failed: ", cudaGetErrorString(err));
      }

      launch_dma2_bf12_pack(aligned, gdim, threads, stream, inp_ptr + off, local_pack_slot(s), lay);

      err = cudaEventRecord(ev_compute_to_dma_, stream);
      TORCH_CHECK(err == cudaSuccess, "cudaEventRecord(bf12 pack->dma) failed: ", cudaGetErrorString(err));

      if (c == 0) {
        err = cudaStreamWaitEvent(dma_stream_, ev_pre_pack_[0], 0);
        TORCH_CHECK(err == cudaSuccess, "cudaStreamWaitEvent(bf12 pre_pack) failed: ", cudaGetErrorString(err));
        dma2_pre_copy_wait_kernel<true><<<1, 1, 0, dma_stream_>>>(
            local_dma2_tx_seq(s),
            local_dma2_consumed(s),
            local_call_epoch(),
            local_dma2_seen_sm_epoch(),
            local_dma2_rendez_flag(),
            peer_dma2_rendez_flag(),
            local_dma2_rendez_epoch());
        C10_CUDA_KERNEL_LAUNCH_CHECK();
      } else if (c >= 2) {
        dma2_pre_copy_wait_kernel<false><<<1, 1, 0, dma_stream_>>>(
            local_dma2_tx_seq(s),
            local_dma2_consumed(s),
            local_call_epoch(),
            local_dma2_seen_sm_epoch(),
            local_dma2_rendez_flag(),
            peer_dma2_rendez_flag(),
            local_dma2_rendez_epoch());
        C10_CUDA_KERNEL_LAUNCH_CHECK();
      }

      err = cudaStreamWaitEvent(dma_stream_, ev_compute_to_dma_, 0);
      TORCH_CHECK(err == cudaSuccess, "cudaStreamWaitEvent(bf12 pack->dma) failed: ", cudaGetErrorString(err));

      err = cudaMemcpyAsync(
          peer_slot_bytes_ptr(s), local_pack_slot(s), lay.total_bytes,
          cudaMemcpyDeviceToDevice, dma_stream_);
      TORCH_CHECK(err == cudaSuccess, "all_reduce_bf16_dma_bf12 cudaMemcpyAsync failed: ", cudaGetErrorString(err));

      dma2_post_copy_signal_kernel<<<1, 1, 0, dma_stream_>>>(
          local_dma2_tx_seq(s),
          peer_dma2_arrived(s),
          local_dma2_local_sent(s),
          reinterpret_cast<uint32_t*>(local_pack_slot(s)));
      C10_CUDA_KERNEL_LAUNCH_CHECK();
      if (!is_capturing) {
        err = cudaEventRecord(ev_pack_slot_free_[s], dma_stream_);
        TORCH_CHECK(err == cudaSuccess, "cudaEventRecord(bf12 pack_slot_free) failed: ", cudaGetErrorString(err));
        pack_slot_event_recorded_[s] = true;
      }
    };

    auto issue_wait_and_unpack = [&](int64_t c) {
      const int s = (start_slot + static_cast<int>(c)) & 1;
      const int64_t off = c * chunk_step;
      const uint32_t celems = static_cast<uint32_t>(std::min(chunk_step, numel - off));
      const Bf12ChunkLayout lay = compute_bf12_layout(celems);
      const int64_t work_ctas =
          std::max<int64_t>(1ll, (static_cast<int64_t>(lay.num_warp_tiles) + warps_per_cta - 1) / warps_per_cta);
      const int gdim = choose_dma_sm_blocks(static_cast<int64_t>(celems) * 2ll, work_ctas, blocks);

      dma2_wait_arrived_and_sent_kernel<<<1, 1, 0, stream>>>(
          local_dma2_rx_seq(s), local_dma2_arrived(s), local_dma2_local_sent(s));
      C10_CUDA_KERNEL_LAUNCH_CHECK();

      const bool is_last = (c == num_chunks - 1);
      launch_dma2_bf12_unpack_reduce(
          aligned, is_last, gdim, threads, stream,
          inp_ptr + off, local_slot_bytes_ptr(s), out_ptr + off, lay, s);
    };

    // Prologue: pack chunks 0 & 1 up front so Copy Engine streams chunk 0 -> chunk 1 back-to-back!
    issue_pack_and_dma(0);
    issue_pack_and_dma(1);
    for (int64_t c = 0; c < num_chunks - 2; ++c) {
      issue_wait_and_unpack(c);
      issue_pack_and_dma(c + 2);
    }
    issue_wait_and_unpack(num_chunks - 2);
    issue_wait_and_unpack(num_chunks - 1);

    cudaError_t err = cudaEventRecord(ev_dma_to_compute_, dma_stream_);
    TORCH_CHECK(err == cudaSuccess, "cudaEventRecord(dma_to_compute) failed: ", cudaGetErrorString(err));
    err = cudaStreamWaitEvent(stream, ev_dma_to_compute_, 0);
    TORCH_CHECK(err == cudaSuccess, "cudaStreamWaitEvent(compute_stream) failed: ", cudaGetErrorString(err));
    return out;
  }

  // ---- Collective 1e: Fused AllReduce + Wide-Residual Write/Read + RMSNorm (+ MXFP8 Quant) ----
  void all_reduce_wide_write_read_rms_norm(
      const torch::Tensor& streams,
      const torch::Tensor& update,
      const c10::optional<torch::Tensor>& extra_update,
      const torch::Tensor& write_logit,
      const torch::Tensor& retention_logit,
      double max_forget,
      const torch::Tensor& read_logit1,
      const torch::Tensor& weight1,
      double eps1,
      bool store_normed1,
      bool quantize1,
      const c10::optional<torch::Tensor>& read_logit2,
      const c10::optional<torch::Tensor>& weight2,
      double eps2,
      bool store_normed2,
      bool quantize2,
      torch::Tensor& new_streams,
      const c10::optional<torch::Tensor>& out1,
      const c10::optional<torch::Tensor>& q1,
      const c10::optional<torch::Tensor>& scales1,
      const c10::optional<torch::Tensor>& out2,
      const c10::optional<torch::Tensor>& q2,
      const c10::optional<torch::Tensor>& scales2,
      bool enable_pdl = true,
      bool pre_staged_peer = false,
      int pre_staged_slot = 0) {
    check_ready();
    TORCH_CHECK(
        pre_staged_slot == 0 || pre_staged_slot == 1,
        "all_reduce_wide_write_read_rms_norm: pre_staged_slot must be 0 or 1, got ",
        pre_staged_slot);
    TORCH_CHECK(
        !pre_staged_peer || pending_count_ == 0,
        "all_reduce_wide_write_read_rms_norm(pre_staged_peer=True): pending async DMA in flight");
    TORCH_CHECK(
        streams.is_cuda() && update.is_cuda() && write_logit.is_cuda() &&
            retention_logit.is_cuda() && read_logit1.is_cuda() &&
            weight1.is_cuda() && new_streams.is_cuda(),
        "all_reduce_wide_write_read_rms_norm: core tensors must be on CUDA");
    TORCH_CHECK(
        streams.get_device() == device_ && update.get_device() == device_ &&
            write_logit.get_device() == device_ && retention_logit.get_device() == device_ &&
            read_logit1.get_device() == device_ && weight1.get_device() == device_ &&
            new_streams.get_device() == device_,
        "all_reduce_wide_write_read_rms_norm: all tensors must live on workspace device ",
        device_);
    const bool streams_bf16 = (streams.scalar_type() == torch::kBFloat16);
    TORCH_CHECK(
        (streams_bf16 || streams.scalar_type() == torch::kFloat32) &&
            new_streams.scalar_type() == streams.scalar_type(),
        "all_reduce_wide_write_read_rms_norm: streams and new_streams must both be bfloat16 or float32");
    TORCH_CHECK(
        write_logit.scalar_type() == torch::kFloat32 &&
            retention_logit.scalar_type() == torch::kFloat32 &&
            read_logit1.scalar_type() == torch::kFloat32,
        "all_reduce_wide_write_read_rms_norm: logits must be float32");
    TORCH_CHECK(
        update.scalar_type() == torch::kBFloat16 && weight1.scalar_type() == torch::kBFloat16,
        "all_reduce_wide_write_read_rms_norm: update and weight1 must be bfloat16");
    TORCH_CHECK(
        streams.dim() == 2 && update.dim() == 2 && new_streams.dim() == 2 &&
            weight1.dim() == 1 && write_logit.dim() == 1 &&
            retention_logit.dim() == 1 && read_logit1.dim() == 1,
        "all_reduce_wide_write_read_rms_norm: unexpected tensor rank");

    const int64_t M = streams.size(0);
    const int64_t width = streams.size(1);
    const int64_t H = weight1.size(0);
    TORCH_CHECK(H > 0 && (H % 32ll) == 0ll, "hidden_size must be positive and divisible by 32, got ", H);
    TORCH_CHECK(width > 0 && (width % H) == 0ll, "streams.size(1) must be a multiple of hidden_size");
    const int64_t num_streams = width / H;
    TORCH_CHECK(
        num_streams >= 1 && num_streams <= 8,
        "num_streams must be in [1, 8], got ", num_streams);
    TORCH_CHECK(
        update.size(0) == M && update.size(1) == H && update.is_contiguous(),
        "update must be contiguous [M, H]");
    const int64_t streams_vec_elems = streams_bf16 ? 8ll : 4ll;
    TORCH_CHECK(
        streams.stride(1) == 1 && (streams.stride(0) % streams_vec_elems) == 0ll,
        "streams must have stride(1)==1 and 16B-aligned row stride");
    TORCH_CHECK(
        new_streams.size(0) == M && new_streams.size(1) == width && new_streams.is_contiguous(),
        "new_streams must be contiguous [M, num_streams * H]");
    TORCH_CHECK(
        write_logit.is_contiguous() && write_logit.size(0) == num_streams &&
            retention_logit.is_contiguous() && retention_logit.size(0) == num_streams &&
            read_logit1.is_contiguous() && read_logit1.size(0) == num_streams &&
            weight1.is_contiguous(),
        "logits and weight1 must be contiguous with matching sizes");

    const bool has_extra = extra_update.has_value();
    if (has_extra) {
      const torch::Tensor& eu = *extra_update;
      TORCH_CHECK(
          eu.is_cuda() && eu.get_device() == device_ &&
              eu.scalar_type() == torch::kBFloat16 &&
              eu.dim() == 2 && eu.size(0) == M && eu.size(1) == H &&
              eu.stride(1) == 1 && (eu.stride(0) % 8ll) == 0ll,
          "extra_update must be bfloat16 [M, H] on workspace device with 16B-aligned row stride");
    }

    const bool read2 = read_logit2.has_value();
    const bool eff_store2 = read2 && store_normed2;
    const bool eff_quant2 = read2 && quantize2;
    if (read2) {
      TORCH_CHECK(weight2.has_value(), "read_logit2 requires weight2");
      const torch::Tensor& rl2 = *read_logit2;
      const torch::Tensor& w2 = *weight2;
      TORCH_CHECK(
          rl2.is_cuda() && rl2.get_device() == device_ &&
              rl2.scalar_type() == torch::kFloat32 && rl2.dim() == 1 &&
              rl2.size(0) == num_streams && rl2.is_contiguous(),
          "read_logit2 must be contiguous float32 [num_streams]");
      TORCH_CHECK(
          w2.is_cuda() && w2.get_device() == device_ &&
              w2.scalar_type() == torch::kBFloat16 && w2.dim() == 1 &&
              w2.size(0) == H && w2.is_contiguous(),
          "weight2 must be contiguous bfloat16 [H]");
    }

    const bool any_quant = quantize1 || eff_quant2;
    if (any_quant) {
      TORCH_CHECK((H % 128ll) == 0ll, "MXFP8 quantization requires hidden_size % 128 == 0, got ", H);
    }

    if (M == 0) return;

    const int64_t expected_scales = ((M + 127ll) / 128ll) * 128ll * (H / 32ll);

    auto validate_out = [&](const char* name, const c10::optional<torch::Tensor>& t, bool enabled)
        -> std::pair<__nv_bfloat16*, size_t> {
      if (!enabled) return {nullptr, 0u};
      TORCH_CHECK(t.has_value(), name, " must be provided when store_normed is true");
      const torch::Tensor& x = *t;
      TORCH_CHECK(
          x.is_cuda() && x.get_device() == device_ &&
              x.scalar_type() == torch::kBFloat16 && x.dim() == 2 &&
              x.size(0) == M && x.size(1) == H && x.stride(1) == 1 &&
              (x.stride(0) % 8ll) == 0ll,
          name, " must be bfloat16 [M, H] with 16B-aligned row stride");
      TORCH_CHECK(
          (reinterpret_cast<uintptr_t>(x.data_ptr()) & 15u) == 0u,
          name, " must be 16-byte aligned");
      return {reinterpret_cast<__nv_bfloat16*>(x.data_ptr()),
              static_cast<size_t>(x.stride(0) / 8ll)};
    };

    auto validate_quant = [&](const char* qname, const char* sname,
                              const c10::optional<torch::Tensor>& qt,
                              const c10::optional<torch::Tensor>& st,
                              bool enabled) -> std::pair<uint8_t*, uint8_t*> {
      if (!enabled) return {nullptr, nullptr};
      TORCH_CHECK(qt.has_value() && st.has_value(),
                  qname, " and ", sname, " must be provided when quantize is true");
      const torch::Tensor& qx = *qt;
      const torch::Tensor& sx = *st;
      TORCH_CHECK(
          qx.is_cuda() && qx.get_device() == device_ &&
              qx.scalar_type() == torch::kFloat8_e4m3fn && qx.dim() == 2 &&
              qx.size(0) == M && qx.size(1) == H && qx.is_contiguous(),
          qname, " must be contiguous float8_e4m3fn [M, H]");
      TORCH_CHECK(
          sx.is_cuda() && sx.get_device() == device_ &&
              sx.scalar_type() == torch::kUInt8 && sx.is_contiguous() &&
              sx.numel() == expected_scales,
          sname, " must be contiguous uint8 with numel=", expected_scales);
      TORCH_CHECK(
          (reinterpret_cast<uintptr_t>(qx.data_ptr()) & 7u) == 0u &&
              (reinterpret_cast<uintptr_t>(sx.data_ptr()) & 15u) == 0u,
          qname, "/", sname, " must be 8B/16B aligned");
      return {reinterpret_cast<uint8_t*>(qx.data_ptr()),
              reinterpret_cast<uint8_t*>(sx.data_ptr())};
    };

    auto [out1_ptr, out1_stride_u4] = validate_out("out1", out1, store_normed1);
    auto [out2_ptr, out2_stride_u4] = validate_out("out2", out2, eff_store2);
    auto [q1_ptr, sc1_ptr] = validate_quant("q1", "scales1", q1, scales1, quantize1);
    auto [q2_ptr, sc2_ptr] = validate_quant("q2", "scales2", q2, scales2, eff_quant2);

    check_storage_overlap(
        "all_reduce_wide_write_read_rms_norm(streams,new_streams)",
        streams, new_streams, /*allow_exact_inplace=*/true);
    check_storage_overlap(
        "all_reduce_wide_write_read_rms_norm(update,new_streams)",
        update, new_streams, /*allow_exact_inplace=*/false);
    if (store_normed1) {
      check_storage_overlap("all_reduce_wide_write_read_rms_norm(update,out1)", update, *out1, false);
    }
    if (eff_store2) {
      check_storage_overlap("all_reduce_wide_write_read_rms_norm(update,out2)", update, *out2, false);
    }
    if (has_extra) {
      check_storage_overlap(
          "all_reduce_wide_write_read_rms_norm(extra_update,new_streams)",
          *extra_update, new_streams, /*allow_exact_inplace=*/false);
      if (store_normed1) {
        check_storage_overlap(
            "all_reduce_wide_write_read_rms_norm(extra_update,out1)",
            *extra_update, *out1, /*allow_exact_inplace=*/false);
      }
      if (eff_store2) {
        check_storage_overlap(
            "all_reduce_wide_write_read_rms_norm(extra_update,out2)",
            *extra_update, *out2, /*allow_exact_inplace=*/false);
      }
    }

    TORCH_CHECK(
        ((reinterpret_cast<uintptr_t>(streams.data_ptr()) |
          reinterpret_cast<uintptr_t>(update.data_ptr()) |
          reinterpret_cast<uintptr_t>(weight1.data_ptr()) |
          reinterpret_cast<uintptr_t>(new_streams.data_ptr())) & 15u) == 0u,
        "all_reduce_wide_write_read_rms_norm requires 16-byte aligned core pointers");
    if (has_extra) {
      TORCH_CHECK(
          (reinterpret_cast<uintptr_t>(extra_update->data_ptr()) & 15u) == 0u,
          "extra_update must be 16-byte aligned");
    }
    if (read2) {
      TORCH_CHECK(
          (reinterpret_cast<uintptr_t>(weight2->data_ptr()) & 15u) == 0u,
          "weight2 must be 16-byte aligned");
    }
    TORCH_CHECK(M <= 0x7fffffffll && H <= 0x7fffffffll, "M/H exceeds uint32 range");

    WideNormParams params{};
    params.streams = streams.data_ptr();
    params.update = reinterpret_cast<const __nv_bfloat16*>(update.data_ptr());
    params.extra_update =
        has_extra ? reinterpret_cast<const __nv_bfloat16*>(extra_update->data_ptr()) : nullptr;
    params.write_logit = write_logit.data_ptr<float>();
    params.retention_logit = retention_logit.data_ptr<float>();
    params.read_logit1 = read_logit1.data_ptr<float>();
    params.weight1 = reinterpret_cast<const __nv_bfloat16*>(weight1.data_ptr());
    params.read_logit2 = read2 ? read_logit2->data_ptr<float>() : nullptr;
    params.weight2 = read2 ? reinterpret_cast<const __nv_bfloat16*>(weight2->data_ptr()) : nullptr;
    params.new_streams = new_streams.data_ptr();
    params.out1 = out1_ptr;
    params.q1 = q1_ptr;
    params.scales1 = sc1_ptr;
    params.out2 = out2_ptr;
    params.q2 = q2_ptr;
    params.scales2 = sc2_ptr;
    params.streams_row_stride_vec = static_cast<size_t>(streams.stride(0) / streams_vec_elems);
    params.extra_row_stride_u4 =
        has_extra ? static_cast<size_t>(extra_update->stride(0) / 8ll) : 0u;
    params.out1_row_stride_u4 = out1_stride_u4;
    params.out2_row_stride_u4 = out2_stride_u4;
    params.max_forget = static_cast<float>(max_forget);
    params.eps1 = static_cast<float>(eps1);
    params.eps2 = static_cast<float>(eps2);
    params.M = static_cast<uint32_t>(M);
    params.H = static_cast<uint32_t>(H);
    params.num_streams = static_cast<uint32_t>(num_streams);
    params.store_normed1 = store_normed1 ? 1u : 0u;
    params.quantize1 = quantize1 ? 1u : 0u;
    params.store_normed2 = eff_store2 ? 1u : 0u;
    params.quantize2 = eff_quant2 ? 1u : 0u;

    const c10::cuda::CUDAGuard device_guard(device_);
    const cudaStream_t stream = c10::cuda::getCurrentCUDAStream(device_).stream();
    cudaStreamCaptureStatus cap_status = cudaStreamCaptureStatusNone;
    cudaError_t cap_err = cudaStreamIsCapturing(stream, &cap_status);
    const bool is_capturing =
        (cap_err == cudaSuccess && cap_status != cudaStreamCaptureStatusNone);

    const bool fast_shape =
        ((streams_bf16 && num_streams == 3 && H <= 3072ll) ||
         (!streams_bf16 && num_streams == 4 && H <= 4096ll)) &&
        ((H % 256ll) == 0ll);
    const int64_t numel = M * H;

    // Check if Fused Prefill CE-DMA BF12 should handle large prefill payloads.
    const char* env_dma_en = std::getenv("FLAN_ML5_PCIE_BULK_AR_DMA_BF12");
    const bool dma_bf12_enabled = !(env_dma_en != nullptr && std::strcmp(env_dma_en, "0") == 0);
    const int64_t dma_bf12_min_elems =
        parse_env_i64("FLAN_ML5_PCIE_BULK_AR_DMA_BF12_MIN_ELEMS", 786432ll);
    const size_t pipe_cap = resolve_bf12_pipe_cap(numel);
    const int64_t max_bf12_elems = static_cast<int64_t>(max_bf12_chunk_elems(pipe_cap));
    const int64_t max_bf12_rows = max_bf12_elems / H;

    if (!pre_staged_peer && !is_capturing && dma_bf12_enabled && M > 64 &&
        numel >= dma_bf12_min_elems && max_bf12_rows >= 1) {
      const bool fast_shape_dma = fast_shape && (!streams_bf16 || H <= 3072ll);
      if (!fast_shape_dma) {
        const size_t dma_gen_smem =
            4096u + static_cast<size_t>(read2 ? 2u : 1u) * static_cast<size_t>(H) * 2u;
        check_general_smem("all_reduce_wide_write_read_rms_norm(dma_bf12)", dma_gen_smem, H);
      }
      // ---- Part C: Fused Prefill CE-DMA BF12 (whole-row chunked double-buffered pipeline) ----
      const __nv_bfloat16* upd_ptr = params.update;
      const int pack_threads = 256;
      const int pack_warps_per_cta = pack_threads >> 5;

      auto launch_unpack_wide = [&](uint32_t row_off, uint32_t crows,
                                    const Bf12ChunkLayout& lay, bool is_last,
                                    bool wait_exit, int slot) {
        const int64_t env_max_ctas =
            parse_env_i64("FLAN_ML5_DMA_UNPACK_WIDE_MAX_CTAS", 256ll);
        const uint32_t max_ctas = static_cast<uint32_t>(
            std::max<int64_t>(1ll, std::min<int64_t>(env_max_ctas, 4096ll)));
        const int gdim = static_cast<int>(std::min<uint32_t>(crows, max_ctas));
        if (fast_shape_dma) {
          const int u_threads = static_cast<int>(H / 8ll);
          const size_t smem_bytes = static_cast<size_t>(H) * sizeof(uint16_t);
          launch_dma2_bf12_unpack_wide_fast(
              streams_bf16, read2, any_quant, wait_exit, /*use_bf12=*/true,
              gdim, u_threads, smem_bytes, stream,
              params, local_slot_bytes_ptr(slot), row_off, crows, lay, is_last, slot);
        } else {
          const size_t smem_bytes =
              4096u + static_cast<size_t>(read2 ? 2u : 1u) * static_cast<size_t>(H) * 2u;
          launch_dma2_bf12_unpack_wide_general(
              streams_bf16, wait_exit, /*use_bf12=*/true,
              gdim, 256, smem_bytes, stream,
              params, local_slot_bytes_ptr(slot), row_off, crows, lay, is_last, slot);
        }
      };

      // Double-buffer whenever M >= 256 so chunk 0's unpack+wide_norm overlaps with
      // chunk 1's CE-DMA PCIe transfer (turns M=512 from 1.0x to ~1.25x!).
      if (M <= max_bf12_rows && M < 256) {
        const int s = host_dma_slot_;
        host_dma_slot_ ^= 1;
        const Bf12ChunkLayout lay = compute_bf12_layout(static_cast<uint32_t>(numel));
        const int64_t work_ctas = std::max<int64_t>(
            1ll, (static_cast<int64_t>(lay.num_warp_tiles) + pack_warps_per_cta - 1) /
                     pack_warps_per_cta);
        const int pack_gdim = choose_dma_sm_blocks(numel * 2ll, work_ctas, 0);

        launch_dma2_bf12_pack(true, pack_gdim, pack_threads, stream, upd_ptr, local_pack_slot(s), lay);

        dma2_pre_copy_wait_kernel<true><<<1, 1, 0, stream>>>(
            local_dma2_tx_seq(s),
            local_dma2_consumed(s),
            local_call_epoch(),
            local_dma2_seen_sm_epoch(),
            local_dma2_rendez_flag(),
            peer_dma2_rendez_flag(),
            local_dma2_rendez_epoch());
        C10_CUDA_KERNEL_LAUNCH_CHECK();

        cudaError_t err = cudaMemcpyAsync(
            peer_slot_bytes_ptr(s), local_pack_slot(s), lay.total_bytes,
            cudaMemcpyDeviceToDevice, stream);
        TORCH_CHECK(err == cudaSuccess,
                    "all_reduce_wide_write_read_rms_norm dma cudaMemcpyAsync failed: ",
                    cudaGetErrorString(err));

        dma2_signal_and_wait_single_kernel<<<1, 1, 0, stream>>>(
            local_dma2_tx_seq(s),
            local_dma2_rx_seq(s),
            peer_dma2_arrived(s),
            local_dma2_arrived(s),
            local_dma2_local_sent(s),
            reinterpret_cast<uint32_t*>(local_pack_slot(s)));
        C10_CUDA_KERNEL_LAUNCH_CHECK();

        launch_unpack_wide(0u, static_cast<uint32_t>(M), lay, /*is_last=*/true, /*wait_exit=*/true, s);
        return;
      }

      // Multi-chunk whole-row 2-stream overlapped CE-DMA BF12 pipeline!
      int64_t num_chunks = std::max<int64_t>(2ll, (M + max_bf12_rows - 1ll) / max_bf12_rows);
      int64_t chunk_rows_step = (M + num_chunks - 1ll) / num_chunks;
      chunk_rows_step = std::min(chunk_rows_step, max_bf12_rows);
      num_chunks = (M + chunk_rows_step - 1ll) / chunk_rows_step;

      const int start_slot = host_dma_slot_;
      host_dma_slot_ ^= static_cast<int>(num_chunks & 1ll);

      auto issue_pack_and_dma = [&](int64_t c) {
        const int s = (start_slot + static_cast<int>(c)) & 1;
        const int64_t roff = c * chunk_rows_step;
        const int64_t crows = std::min(chunk_rows_step, M - roff);
        const uint32_t celems = static_cast<uint32_t>(crows * H);
        const Bf12ChunkLayout lay = compute_bf12_layout(celems);
        const int64_t work_ctas = std::max<int64_t>(
            1ll, (static_cast<int64_t>(lay.num_warp_tiles) + pack_warps_per_cta - 1) /
                     pack_warps_per_cta);
        const int pack_gdim = choose_dma_sm_blocks(static_cast<int64_t>(celems) * 2ll, work_ctas, 0);

        cudaError_t err = cudaSuccess;
        if (c == 0) {
          err = cudaEventRecord(ev_pre_pack_[0], stream);
          TORCH_CHECK(err == cudaSuccess, "cudaEventRecord(wide pre_pack) failed: ", cudaGetErrorString(err));
        }

        launch_dma2_bf12_pack(
            true, pack_gdim, pack_threads, stream, upd_ptr + roff * H, local_pack_slot(s), lay);

        err = cudaEventRecord(ev_compute_to_dma_, stream);
        TORCH_CHECK(err == cudaSuccess, "cudaEventRecord(wide pack->dma) failed: ", cudaGetErrorString(err));

        if (c == 0) {
          err = cudaStreamWaitEvent(dma_stream_, ev_pre_pack_[0], 0);
          TORCH_CHECK(err == cudaSuccess, "cudaStreamWaitEvent(wide pre_pack) failed: ", cudaGetErrorString(err));
          dma2_pre_copy_wait_kernel<true><<<1, 1, 0, dma_stream_>>>(
              local_dma2_tx_seq(s),
              local_dma2_consumed(s),
              local_call_epoch(),
              local_dma2_seen_sm_epoch(),
              local_dma2_rendez_flag(),
              peer_dma2_rendez_flag(),
              local_dma2_rendez_epoch());
          C10_CUDA_KERNEL_LAUNCH_CHECK();
        } else if (c >= 2) {
          dma2_pre_copy_wait_kernel<false><<<1, 1, 0, dma_stream_>>>(
              local_dma2_tx_seq(s),
              local_dma2_consumed(s),
              local_call_epoch(),
              local_dma2_seen_sm_epoch(),
              local_dma2_rendez_flag(),
              peer_dma2_rendez_flag(),
              local_dma2_rendez_epoch());
          C10_CUDA_KERNEL_LAUNCH_CHECK();
        }

        err = cudaStreamWaitEvent(dma_stream_, ev_compute_to_dma_, 0);
        TORCH_CHECK(err == cudaSuccess, "cudaStreamWaitEvent(wide pack->dma) failed: ", cudaGetErrorString(err));

        err = cudaMemcpyAsync(
            peer_slot_bytes_ptr(s), local_pack_slot(s), lay.total_bytes,
            cudaMemcpyDeviceToDevice, dma_stream_);
        TORCH_CHECK(err == cudaSuccess,
                    "all_reduce_wide_write_read_rms_norm dma cudaMemcpyAsync failed: ",
                    cudaGetErrorString(err));

        dma2_post_copy_signal_kernel<<<1, 1, 0, dma_stream_>>>(
            local_dma2_tx_seq(s),
            peer_dma2_arrived(s),
            local_dma2_local_sent(s),
            reinterpret_cast<uint32_t*>(local_pack_slot(s)));
        C10_CUDA_KERNEL_LAUNCH_CHECK();
        err = cudaEventRecord(ev_pack_slot_free_[s], dma_stream_);
        TORCH_CHECK(err == cudaSuccess, "cudaEventRecord(wide pack_slot_free) failed: ", cudaGetErrorString(err));
        pack_slot_event_recorded_[s] = true;
      };

      auto issue_wait_and_unpack = [&](int64_t c) {
        const int s = (start_slot + static_cast<int>(c)) & 1;
        const int64_t roff = c * chunk_rows_step;
        const int64_t crows = std::min(chunk_rows_step, M - roff);
        const uint32_t celems = static_cast<uint32_t>(crows * H);
        const Bf12ChunkLayout lay = compute_bf12_layout(celems);

        dma2_wait_arrived_and_sent_kernel<<<1, 1, 0, stream>>>(
            local_dma2_rx_seq(s), local_dma2_arrived(s), local_dma2_local_sent(s));
        C10_CUDA_KERNEL_LAUNCH_CHECK();

        const bool is_last = (c == num_chunks - 1);
        launch_unpack_wide(
            static_cast<uint32_t>(roff), static_cast<uint32_t>(crows),
            lay, is_last, is_last, s);
      };

      issue_pack_and_dma(0);
      issue_pack_and_dma(1);
      for (int64_t c = 0; c < num_chunks - 2; ++c) {
        issue_wait_and_unpack(c);
        issue_pack_and_dma(c + 2);
      }
      issue_wait_and_unpack(num_chunks - 2);
      issue_wait_and_unpack(num_chunks - 1);

      cudaError_t err = cudaEventRecord(ev_dma_to_compute_, dma_stream_);
      TORCH_CHECK(err == cudaSuccess, "cudaEventRecord(wide dma->compute) failed: ", cudaGetErrorString(err));
      err = cudaStreamWaitEvent(stream, ev_dma_to_compute_, 0);
      TORCH_CHECK(err == cudaSuccess, "cudaStreamWaitEvent(wide dma->compute) failed: ", cudaGetErrorString(err));
      return;
    }

    // ---- Part B: Single-Kernel SM120 PCIe-IPC Fused Path (Decode M<=64 fast + general) ----
    const bool use_aux_slot = pre_staged_peer && (pre_staged_slot == 1);
    if (use_aux_slot) {
      TORCH_CHECK(
          slot_bytes_ >= 2u * 1024u * 1024u,
          "all_reduce_wide_write_read_rms_norm(pre_staged_peer=True, pre_staged_slot=1): "
          "requires slot_bytes >= 2 MiB, got ", slot_bytes_);
      const size_t need_packs = static_cast<size_t>(M) * static_cast<size_t>(H / 8ll);
      const size_t aux_cap_packs = static_cast<size_t>(slot_stride_packs_ - aux_pack_offset());
      TORCH_CHECK(
          need_packs <= aux_cap_packs,
          "all_reduce_wide_write_read_rms_norm(pre_staged_peer=True, pre_staged_slot=1): "
          "payload (", need_packs, " packs) exceeds aux slot capacity (",
          aux_cap_packs, " packs)");
    }
    const size_t eff_slot_bytes = use_aux_slot
        ? (static_cast<size_t>(slot_stride_packs_ - aux_pack_offset()) * 16u)
        : slot_bytes_;
    const int64_t max_sm_rows = static_cast<int64_t>(eff_slot_bytes / (static_cast<size_t>(H) * 2u));
    TORCH_CHECK(max_sm_rows >= 1, "slot_bytes too small for hidden_size=", H);
    if (pre_staged_peer) {
      TORCH_CHECK(
          M <= max_sm_rows,
          "all_reduce_wide_write_read_rms_norm(pre_staged_peer=True): M=", M,
          " exceeds single IPC slot capacity (", max_sm_rows, " rows)");
    }

    if (fast_shape && M <= max_sm_rows) {
      // M<=16: 1 CTA/row; 17<=M<=40: cap at 16 CTAs (avoids SM120 PCIe Gen5 x8 write-credit
      // cliff at 24..32 CTAs, cutting M=32 from 17.6 us to 13.9 us); M>40: min(M, 64).
      // When pre_staged_peer == true, consumer issues zero PCIe writes -> no write-credit cliff!
      const int64_t default_cap = pre_staged_peer
          ? std::min<int64_t>(M, 64ll)
          : ((M <= 16) ? M : ((M <= 40) ? 16ll : 64ll));
      const int64_t env_cap = parse_env_i64("FLAN_ML5_AR_WIDE_MAX_CTAS", default_cap);
      const int64_t cap =
          std::max<int64_t>(1ll, std::min<int64_t>(env_cap, static_cast<int64_t>(kMaxCTAs)));
      const int gdim = static_cast<int>(std::min<int64_t>(M, cap));
      const int threads = static_cast<int>(H / 8ll);
      launch_ar_wide_1shot_fast(
          streams_bf16, read2, any_quant, enable_pdl, pre_staged_peer, pre_staged_slot,
          gdim, threads, stream, params);
      return;
    }

    const size_t gen_smem = static_cast<size_t>(read2 ? 2u : 1u) * static_cast<size_t>(H) * 2u;
    check_general_smem("all_reduce_wide_write_read_rms_norm(sm_general)", gen_smem, H);
    for (int64_t roff = 0; roff < M; roff += max_sm_rows) {
      const int64_t crows = std::min(max_sm_rows, M - roff);
      const bool is_last = (roff + crows == M);
      const int gdim = static_cast<int>(std::min<int64_t>(crows, 128ll));
      launch_ar_wide_sm_general(
          streams_bf16, enable_pdl, pre_staged_peer, pre_staged_slot, gdim, 256, gen_smem, stream,
          params, static_cast<uint32_t>(roff), static_cast<uint32_t>(crows), is_last);
    }
  }

  // ---- Collective 1g (Wave B11/B12 Pair A): 2-Slot FIFO Async CE-DMA BF16/BF12 AllReduce ----
  //   Supports up to kMaxPendingAsync=2 concurrent single-slot async ops in strict FIFO
  //   order (e.g., submit(mb0) -> submit(mb1) -> finish(mb0) -> finish(mb1)), optional
  //   dim-0 slice_offset/slice_rows, cross-stream submit->finish, and multi-chunk ops
  //   (which reserve both physical slots when payload exceeds slot_bytes/pipe_cap).
  AsyncDmaHandle all_reduce_bf16_dma_submit(
      const torch::Tensor& inp,
      bool use_bf12 = true,
      int blocks = 0,
      int threads = 256,
      int64_t slice_offset = 0,
      int64_t slice_rows = -1) {
    check_connected();
    TORCH_CHECK(inp.is_cuda(), "all_reduce_bf16_dma_submit: inp must be a CUDA tensor");
    TORCH_CHECK(
        inp.get_device() == device_,
        "all_reduce_bf16_dma_submit: inp must live on workspace device ", device_);
    TORCH_CHECK(
        inp.scalar_type() == torch::kBFloat16,
        "all_reduce_bf16_dma_submit requires bfloat16 tensor");
    TORCH_CHECK(inp.is_contiguous(), "all_reduce_bf16_dma_submit requires contiguous tensor");
    threads = validate_threads(threads);

    torch::Tensor inp_slice = inp;
    int64_t eff_slice_offset = 0;
    int64_t eff_slice_rows = (inp.dim() >= 1) ? inp.size(0) : 0;
    if (slice_offset != 0 || slice_rows >= 0) {
      TORCH_CHECK(inp.dim() >= 1, "all_reduce_bf16_dma_submit: slice requires dim >= 1");
      const int64_t d0 = inp.size(0);
      TORCH_CHECK(
          slice_offset >= 0 && slice_offset <= d0,
          "all_reduce_bf16_dma_submit: slice_offset=", slice_offset, " out of bounds for size(0)=", d0);
      eff_slice_rows = (slice_rows < 0) ? (d0 - slice_offset) : slice_rows;
      TORCH_CHECK(
          eff_slice_rows >= 0 && slice_offset + eff_slice_rows <= d0,
          "all_reduce_bf16_dma_submit: slice [", slice_offset, ", ", slice_offset + eff_slice_rows,
          ") exceeds size(0)=", d0);
      eff_slice_offset = slice_offset;
      if (slice_offset != 0 || eff_slice_rows != d0) {
        inp_slice = inp.narrow(0, slice_offset, eff_slice_rows);
      }
      TORCH_CHECK(inp_slice.is_contiguous(), "all_reduce_bf16_dma_submit: slice must be contiguous");
    }

    AsyncDmaHandle h{};
    h.kind = AsyncDmaKind::kBf16Ar;
    h.use_bf12 = use_bf12;
    h.numel = inp_slice.numel();
    h.slice_offset = eff_slice_offset;
    h.slice_rows = eff_slice_rows;
    h.blocks = blocks;
    h.threads = threads;
    if (h.numel == 0) {
      return h;
    }

    const __nv_bfloat16* inp_ptr = reinterpret_cast<const __nv_bfloat16*>(inp_slice.data_ptr());
    h.aligned = ((reinterpret_cast<uintptr_t>(inp_ptr)) & 15u) == 0u;

    int64_t max_chunk_elems = 0;
    if (use_bf12) {
      const size_t pipe_cap = resolve_bf12_pipe_cap(h.numel);
      max_chunk_elems = static_cast<int64_t>(max_bf12_chunk_elems(pipe_cap));
      TORCH_CHECK(max_chunk_elems >= 256, "slot_bytes too small for async BF12 DMA");
      if (h.numel <= max_chunk_elems) {
        h.num_chunks = 1;
        h.chunk_step = h.numel;
      } else {
        int64_t nc = (h.numel + max_chunk_elems - 1ll) / max_chunk_elems;
        int64_t step = (((h.numel + nc - 1ll) / nc) + 255ll) & ~255ll;
        step = std::min(step, max_chunk_elems);
        h.chunk_step = step;
        h.num_chunks = (h.numel + step - 1ll) / step;
      }
    } else {
      max_chunk_elems = static_cast<int64_t>((slot_bytes_ / 2u) & ~static_cast<size_t>(7u));
      TORCH_CHECK(max_chunk_elems >= 8, "slot_bytes too small for async raw-BF16 DMA");
      if (h.numel <= max_chunk_elems) {
        h.num_chunks = 1;
        h.chunk_step = h.numel;
      } else {
        int64_t nc = (h.numel + max_chunk_elems - 1ll) / max_chunk_elems;
        int64_t step = (((h.numel + nc - 1ll) / nc) + 7ll) & ~7ll;
        step = std::min(step, max_chunk_elems);
        h.chunk_step = step;
        h.num_chunks = (h.numel + step - 1ll) / step;
      }
    }

    const int slots_needed = (h.num_chunks == 1) ? 1 : kMaxPendingAsync;
    TORCH_CHECK(
        pending_count_ < kMaxPendingAsync &&
            (pending_slots_used_ + slots_needed) <= kMaxPendingAsync,
        "all_reduce_bf16_dma_submit: async DMA queue full (pending_count=", pending_count_,
        ", pending_slots=", pending_slots_used_, ", needed_slots=", slots_needed,
        ", num_chunks=", h.num_chunks, ", max_slots=", kMaxPendingAsync,
        "); call *_finish on the oldest handle first");

    const bool check_sm_epoch = (pending_count_ == 0);
    const c10::cuda::CUDAGuard device_guard(device_);
    const cudaStream_t stream = c10::cuda::getCurrentCUDAStream(device_).stream();
    bool is_capturing = false;
    unsigned long long cap_id = 0ull;
    query_stream_capture(stream, &is_capturing, &cap_id);
    validate_async_submit_capture("all_reduce_bf16_dma_submit", stream, is_capturing, cap_id);

    h.start_slot = host_dma_slot_;
    h.slots_reserved = slots_needed;
    h.prefetched_chunks = std::min<int64_t>(h.num_chunks, 2ll);
    h.captured = is_capturing;
    h.capture_id = cap_id;
    h.capture_stream = is_capturing ? stream : nullptr;
    h.inp_ref = inp_slice;
    h.token = next_async_token_ + 1ull;

    bool any_gpu_work = false;
    try {
      for (int64_t c = 0; c < h.prefetched_chunks; ++c) {
        issue_async_dma_elems_chunk(
            stream, inp_ptr, h.numel, h.chunk_step, h.start_slot, c,
            h.num_chunks, h.use_bf12, h.aligned, h.blocks, h.threads,
            is_capturing, cap_id, check_sm_epoch && (c == 0), &any_gpu_work);
      }
    } catch (...) {
      if (any_gpu_work) {
        poisoned_ = true;
      }
      throw;
    }

    next_async_token_ = h.token;
    host_dma_slot_ ^= static_cast<int>(h.num_chunks & 1ll);
    enqueue_pending_async(h);
    if (is_capturing) {
      async_cap_stream_ = stream;
      async_cap_id_ = cap_id;
      async_cap_id_valid_ = true;
    }
    return h;
  }

  torch::Tensor all_reduce_bf16_dma_finish(
      AsyncDmaHandle& handle,
      torch::Tensor& out,
      int64_t slice_offset = -1) {
    check_connected();
    TORCH_CHECK(!handle.consumed, "all_reduce_bf16_dma_finish: handle was already consumed");
    TORCH_CHECK(
        handle.kind == AsyncDmaKind::kBf16Ar,
        "all_reduce_bf16_dma_finish: handle was not created by all_reduce_bf16_dma_submit");
    TORCH_CHECK(out.is_cuda(), "all_reduce_bf16_dma_finish: out must be a CUDA tensor");
    TORCH_CHECK(
        out.get_device() == device_,
        "all_reduce_bf16_dma_finish: out must live on workspace device ", device_);
    TORCH_CHECK(
        out.scalar_type() == torch::kBFloat16 && out.is_contiguous(),
        "all_reduce_bf16_dma_finish requires contiguous bfloat16 out tensor");

    torch::Tensor out_slice = out;
    if (out.numel() != handle.numel) {
      const int64_t eff_off = (slice_offset >= 0) ? slice_offset : handle.slice_offset;
      TORCH_CHECK(
          out.dim() >= 1 && eff_off >= 0 && eff_off + handle.slice_rows <= out.size(0),
          "all_reduce_bf16_dma_finish: out numel/slice mismatch: expected ", handle.numel,
          ", got ", out.numel());
      out_slice = out.narrow(0, eff_off, handle.slice_rows);
      TORCH_CHECK(
          out_slice.is_contiguous() && out_slice.numel() == handle.numel,
          "all_reduce_bf16_dma_finish: narrowed out slice numel mismatch: expected ", handle.numel,
          ", got ", out_slice.numel());
    } else if (slice_offset > 0) {
      TORCH_CHECK(
          false,
          "all_reduce_bf16_dma_finish: explicit slice_offset=", slice_offset,
          " invalid for already-sized out tensor of numel=", out.numel());
    }

    if (handle.num_chunks == 0) {
      handle.consumed = true;
      return out;
    }

    TORCH_CHECK(
        pending_count_ > 0 && handle.token == pending_queue_[pending_head_].token,
        "all_reduce_bf16_dma_finish: FIFO violation or stale handle (expected head token=",
        (pending_count_ > 0 ? pending_queue_[pending_head_].token : 0ull),
        ", got ", handle.token, "; finish handles strictly in submit order!)");
    check_storage_overlap(
        "all_reduce_bf16_dma_finish", handle.inp_ref, out_slice, /*allow_exact_inplace=*/true);

    const c10::cuda::CUDAGuard device_guard(device_);
    const cudaStream_t stream = c10::cuda::getCurrentCUDAStream(device_).stream();
    bool is_capturing = false;
    unsigned long long cap_id = 0ull;
    query_stream_capture(stream, &is_capturing, &cap_id);
    validate_async_finish_capture(
        "all_reduce_bf16_dma_finish", handle, stream, is_capturing, cap_id);

    const __nv_bfloat16* inp_ptr =
        reinterpret_cast<const __nv_bfloat16*>(handle.inp_ref.data_ptr());
    __nv_bfloat16* out_ptr = reinterpret_cast<__nv_bfloat16*>(out_slice.data_ptr());
    const bool aligned =
        handle.aligned && ((reinterpret_cast<uintptr_t>(out_ptr) & 15u) == 0u);
    const int warps_per_cta = handle.threads >> 5;
    const bool queue_empty_after = (pending_count_ == 1);

    bool any_gpu_work = false;
    try {
      for (int64_t c = 0; c < handle.num_chunks; ++c) {
        const int s = (handle.start_slot + static_cast<int>(c)) & 1;
        const int64_t off = c * handle.chunk_step;
        const int64_t celems = std::min(handle.chunk_step, handle.numel - off);
        const bool is_last = (c == handle.num_chunks - 1);
        const bool wait_exit = is_last && queue_empty_after;

        any_gpu_work = true;
        dma2_wait_arrived_and_sent_kernel<<<1, 1, 0, stream>>>(
            local_dma2_rx_seq(s), local_dma2_arrived(s), local_dma2_local_sent(s));
        C10_CUDA_KERNEL_LAUNCH_CHECK();

        if (handle.use_bf12) {
          const Bf12ChunkLayout lay = compute_bf12_layout(static_cast<uint32_t>(celems));
          const int64_t work_ctas = std::max<int64_t>(
              1ll,
              (static_cast<int64_t>(lay.num_warp_tiles) + warps_per_cta - 1) / warps_per_cta);
          const int gdim = choose_dma_sm_blocks(celems * 2ll, work_ctas, handle.blocks);
          launch_dma2_bf12_unpack_reduce(
              aligned, wait_exit, gdim, handle.threads, stream,
              inp_ptr + off, local_slot_bytes_ptr(s), out_ptr + off, lay, s);
        } else {
          const uint32_t full_packs = static_cast<uint32_t>(celems / 8ll);
          const int tail_elems =
              static_cast<int>(celems - static_cast<int64_t>(full_packs) * 8ll);
          const int gdim = choose_dma_sm_blocks(
              celems * 2ll, std::max<int64_t>(1ll, (full_packs + 31u) / 32u), handle.blocks);
          launch_dma2_bf16_reduce(
              aligned, wait_exit, gdim, handle.threads, stream,
              inp_ptr + off, local_slot_bf16(s), out_ptr + off, full_packs, tail_elems, s);
        }

        if (c + 2 < handle.num_chunks) {
          issue_async_dma_elems_chunk(
              stream, inp_ptr, handle.numel, handle.chunk_step, handle.start_slot, c + 2,
              handle.num_chunks, handle.use_bf12, handle.aligned, handle.blocks,
              handle.threads, is_capturing, cap_id, /*check_sm_epoch=*/false, &any_gpu_work);
        }
      }

      // Join ONLY this handle's final DMA slot event (NEVER waits on a newer queued mb1 op!).
      const int last_s = (handle.start_slot + static_cast<int>(handle.num_chunks - 1)) & 1;
      cudaError_t err = cudaStreamWaitEvent(stream, ev_dma_slot_done_[last_s], 0);
      TORCH_CHECK(err == cudaSuccess, "cudaStreamWaitEvent(async bf16 slot_done) failed: ", cudaGetErrorString(err));
    } catch (...) {
      if (any_gpu_work) {
        poisoned_ = true;
      }
      throw;
    }

    pop_pending_async();
    handle.consumed = true;
    handle.inp_ref = torch::Tensor();
    return out;
  }

  // ---- Collective 1h (Wave B11/B12 Pair B): 2-Slot FIFO Async Wide-Residual + RMSNorm CE-DMA ----
  //   With BUF_MIB=16 (slot_bytes=8 MiB, pipe_cap=8 MiB):
  //     - [1536, 3072] BF12 = 7.17 MiB -> 1 single DMA chunk & 1 single slot!
  //     - Enables 2-microbatch ping-pong: submit(mb0) -> mixer(mb1) -> submit(mb1) ->
  //       finish(mb0) -> shared(mb0) -> finish(mb1) with ZERO s19 stall while mb1 transfers!
  //     - Accepts already-sliced views (streams[start:end]) OR full tensors with slice_offset/slice_rows!
  AsyncDmaHandle all_reduce_wide_dma_submit(
      const torch::Tensor& update,
      bool use_bf12 = true,
      int64_t slice_offset = 0,
      int64_t slice_rows = -1) {
    check_connected();
    TORCH_CHECK(update.is_cuda(), "all_reduce_wide_dma_submit: update must be a CUDA tensor");
    TORCH_CHECK(
        update.get_device() == device_,
        "all_reduce_wide_dma_submit: update must live on workspace device ", device_);
    TORCH_CHECK(
        update.scalar_type() == torch::kBFloat16 && update.is_contiguous() && update.dim() == 2,
        "all_reduce_wide_dma_submit requires contiguous 2D bfloat16 [M, H] tensor");
    const int64_t M_full = update.size(0);
    const int64_t H = update.size(1);
    TORCH_CHECK(H > 0 && (H % 32ll) == 0ll, "all_reduce_wide_dma_submit requires H > 0 and H % 32 == 0, got ", H);
    TORCH_CHECK(
        slice_offset >= 0 && slice_offset <= M_full,
        "all_reduce_wide_dma_submit: slice_offset=", slice_offset, " out of bounds for M_full=", M_full);
    const int64_t M = (slice_rows < 0) ? (M_full - slice_offset) : slice_rows;
    TORCH_CHECK(
        M >= 0 && slice_offset + M <= M_full,
        "all_reduce_wide_dma_submit: slice [", slice_offset, ", ", slice_offset + M,
        ") exceeds M_full=", M_full);
    const torch::Tensor upd_slice =
        (slice_offset == 0 && M == M_full) ? update : update.narrow(0, slice_offset, M);
    TORCH_CHECK(
        upd_slice.is_contiguous() &&
            (M == 0 || (reinterpret_cast<uintptr_t>(upd_slice.data_ptr()) & 15u) == 0u),
        "all_reduce_wide_dma_submit requires contiguous 16-byte aligned update");
    TORCH_CHECK(M <= 0x7fffffffll && H <= 0x7fffffffll, "M/H exceeds uint32 range");
    if (M > 0 && (H > 4096ll || (H % 256ll) != 0ll)) {
      const size_t min_gen_smem =
          (use_bf12 ? 4096u : 0u) + static_cast<size_t>(H) * 2u;
      check_general_smem("all_reduce_wide_dma_submit", min_gen_smem, H);
    }

    AsyncDmaHandle h{};
    h.kind = AsyncDmaKind::kWideNorm;
    h.use_bf12 = use_bf12;
    h.aligned = true;
    h.M = M;
    h.H = H;
    h.numel = M * H;
    h.slice_offset = slice_offset;
    h.slice_rows = M;
    h.blocks = 0;
    h.threads = 256;
    if (M == 0) {
      return h;
    }

    int64_t max_rows = 0;
    if (use_bf12) {
      const size_t pipe_cap = resolve_bf12_pipe_cap(h.numel);
      const int64_t max_bf12_elems = static_cast<int64_t>(max_bf12_chunk_elems(pipe_cap));
      max_rows = max_bf12_elems / H;
    } else {
      max_rows = static_cast<int64_t>(slot_bytes_ / (static_cast<size_t>(H) * 2u));
    }
    TORCH_CHECK(max_rows >= 1, "slot_bytes too small for H=", H);

    // Single-slot whenever M <= max_rows (e.g., [1536, 3072] BF12 = 7.17 MiB <= 8 MiB slot!)
    // so 2-microbatch ping-pong runs in 1 Memcpy PtoP + 1 dma2_wait per microbatch!
    if (M <= max_rows) {
      h.num_chunks = 1;
      h.chunk_step = M;
    } else {
      int64_t nc = (M + max_rows - 1ll) / max_rows;
      int64_t step = (M + nc - 1ll) / nc;
      step = std::min(step, max_rows);
      h.chunk_step = step;
      h.num_chunks = (M + step - 1ll) / step;
    }

    const int slots_needed = (h.num_chunks == 1) ? 1 : kMaxPendingAsync;
    TORCH_CHECK(
        pending_count_ < kMaxPendingAsync &&
            (pending_slots_used_ + slots_needed) <= kMaxPendingAsync,
        "all_reduce_wide_dma_submit: async DMA queue full (pending_count=", pending_count_,
        ", pending_slots=", pending_slots_used_, ", needed_slots=", slots_needed,
        ", num_chunks=", h.num_chunks, ", max_slots=", kMaxPendingAsync,
        "); call *_finish on the oldest handle first");

    const bool check_sm_epoch = (pending_count_ == 0);
    const c10::cuda::CUDAGuard device_guard(device_);
    const cudaStream_t stream = c10::cuda::getCurrentCUDAStream(device_).stream();
    bool is_capturing = false;
    unsigned long long cap_id = 0ull;
    query_stream_capture(stream, &is_capturing, &cap_id);
    validate_async_submit_capture("all_reduce_wide_dma_submit", stream, is_capturing, cap_id);

    h.start_slot = host_dma_slot_;
    h.slots_reserved = slots_needed;
    h.prefetched_chunks = std::min<int64_t>(h.num_chunks, 2ll);
    h.captured = is_capturing;
    h.capture_id = cap_id;
    h.capture_stream = is_capturing ? stream : nullptr;
    h.inp_ref = upd_slice;
    h.token = next_async_token_ + 1ull;

    const __nv_bfloat16* upd_ptr = reinterpret_cast<const __nv_bfloat16*>(upd_slice.data_ptr());
    bool any_gpu_work = false;
    try {
      for (int64_t c = 0; c < h.prefetched_chunks; ++c) {
        issue_async_dma_elems_chunk(
            stream, upd_ptr, h.numel, h.chunk_step * H, h.start_slot, c,
            h.num_chunks, h.use_bf12, /*aligned=*/true, /*blocks=*/0, /*threads=*/256,
            is_capturing, cap_id, check_sm_epoch && (c == 0), &any_gpu_work);
      }
    } catch (...) {
      if (any_gpu_work) {
        poisoned_ = true;
      }
      throw;
    }

    next_async_token_ = h.token;
    host_dma_slot_ ^= static_cast<int>(h.num_chunks & 1ll);
    enqueue_pending_async(h);
    if (is_capturing) {
      async_cap_stream_ = stream;
      async_cap_id_ = cap_id;
      async_cap_id_valid_ = true;
    }
    return h;
  }

  void all_reduce_wide_dma_finish(
      AsyncDmaHandle& handle,
      const torch::Tensor& streams,
      const c10::optional<torch::Tensor>& extra_update,
      const torch::Tensor& write_logit,
      const torch::Tensor& retention_logit,
      double max_forget,
      const torch::Tensor& read_logit1,
      const torch::Tensor& weight1,
      double eps1,
      bool store_normed1,
      bool quantize1,
      const c10::optional<torch::Tensor>& read_logit2,
      const c10::optional<torch::Tensor>& weight2,
      double eps2,
      bool store_normed2,
      bool quantize2,
      torch::Tensor& new_streams,
      const c10::optional<torch::Tensor>& out1,
      const c10::optional<torch::Tensor>& q1,
      const c10::optional<torch::Tensor>& scales1,
      const c10::optional<torch::Tensor>& out2,
      const c10::optional<torch::Tensor>& q2,
      const c10::optional<torch::Tensor>& scales2,
      int64_t slice_offset = -1) {
    check_connected();
    TORCH_CHECK(!handle.consumed, "all_reduce_wide_dma_finish: handle was already consumed");
    TORCH_CHECK(
        handle.kind == AsyncDmaKind::kWideNorm,
        "all_reduce_wide_dma_finish: handle was not created by all_reduce_wide_dma_submit");
    if (handle.num_chunks == 0) {
      handle.consumed = true;
      return;
    }
    TORCH_CHECK(
        pending_count_ > 0 && handle.token == pending_queue_[pending_head_].token,
        "all_reduce_wide_dma_finish: FIFO violation or stale handle (expected head token=",
        (pending_count_ > 0 ? pending_queue_[pending_head_].token : 0ull),
        ", got ", handle.token, "; finish handles strictly in submit order!)");

    const torch::Tensor& update = handle.inp_ref;
    TORCH_CHECK(
        streams.is_cuda() && write_logit.is_cuda() && retention_logit.is_cuda() &&
            read_logit1.is_cuda() && weight1.is_cuda() && new_streams.is_cuda(),
        "all_reduce_wide_dma_finish: core tensors must be on CUDA");
    TORCH_CHECK(
        streams.get_device() == device_ && write_logit.get_device() == device_ &&
            retention_logit.get_device() == device_ && read_logit1.get_device() == device_ &&
            weight1.get_device() == device_ && new_streams.get_device() == device_,
        "all_reduce_wide_dma_finish: all tensors must live on workspace device ", device_);
    const bool streams_bf16 = (streams.scalar_type() == torch::kBFloat16);
    TORCH_CHECK(
        (streams_bf16 || streams.scalar_type() == torch::kFloat32) &&
            new_streams.scalar_type() == streams.scalar_type(),
        "all_reduce_wide_dma_finish: streams and new_streams must both be bfloat16 or float32");
    TORCH_CHECK(
        write_logit.scalar_type() == torch::kFloat32 &&
            retention_logit.scalar_type() == torch::kFloat32 &&
            read_logit1.scalar_type() == torch::kFloat32,
        "all_reduce_wide_dma_finish: logits must be float32");
    TORCH_CHECK(
        weight1.scalar_type() == torch::kBFloat16,
        "all_reduce_wide_dma_finish: weight1 must be bfloat16");
    TORCH_CHECK(
        streams.dim() == 2 && new_streams.dim() == 2 && weight1.dim() == 1 &&
            write_logit.dim() == 1 && retention_logit.dim() == 1 && read_logit1.dim() == 1,
        "all_reduce_wide_dma_finish: unexpected tensor rank");

    const int64_t M = handle.M;
    const int64_t H = handle.H;
    const int64_t eff_slice_offset = (slice_offset >= 0) ? slice_offset : handle.slice_offset;
    TORCH_CHECK(eff_slice_offset >= 0, "all_reduce_wide_dma_finish: slice_offset must be >= 0");
    const int64_t streams_full_M = streams.size(0);

    auto maybe_slice_2d = [&](const char* name, const torch::Tensor& t) -> torch::Tensor {
      TORCH_CHECK(t.dim() == 2, "all_reduce_wide_dma_finish: ", name, " must be 2D");
      if (t.size(0) == M) {
        TORCH_CHECK(
            slice_offset <= 0,
            "all_reduce_wide_dma_finish: explicit slice_offset=", slice_offset,
            " invalid for already-sliced ", name, " with M=", M);
        return t;
      }
      TORCH_CHECK(
          eff_slice_offset + M <= t.size(0),
          "all_reduce_wide_dma_finish: ", name, ".size(0)=", t.size(0),
          " too small for slice [", eff_slice_offset, ", ", eff_slice_offset + M, ")");
      return t.narrow(0, eff_slice_offset, M);
    };

    const torch::Tensor streams_v = maybe_slice_2d("streams", streams);
    const torch::Tensor new_streams_v = maybe_slice_2d("new_streams", new_streams);

    const int64_t width = streams_v.size(1);
    TORCH_CHECK(weight1.size(0) == H, "H mismatch against submitted handle");
    TORCH_CHECK(width > 0 && (width % H) == 0ll, "streams.size(1) must be a multiple of H");
    const int64_t num_streams = width / H;
    TORCH_CHECK(num_streams >= 1 && num_streams <= 8, "num_streams must be in [1, 8]");
    const int64_t streams_vec_elems = streams_bf16 ? 8ll : 4ll;
    TORCH_CHECK(
        streams_v.stride(1) == 1 && (streams_v.stride(0) % streams_vec_elems) == 0ll &&
            new_streams_v.size(0) == M && new_streams_v.size(1) == width &&
            new_streams_v.is_contiguous(),
        "streams / new_streams layout mismatch");
    TORCH_CHECK(
        write_logit.is_contiguous() && write_logit.size(0) == num_streams &&
            retention_logit.is_contiguous() && retention_logit.size(0) == num_streams &&
            read_logit1.is_contiguous() && read_logit1.size(0) == num_streams &&
            weight1.is_contiguous(),
        "logits and weight1 must be contiguous with matching sizes");

    const bool has_extra = extra_update.has_value();
    torch::Tensor extra_v;
    if (has_extra) {
      extra_v = maybe_slice_2d("extra_update", *extra_update);
      TORCH_CHECK(
          extra_v.is_cuda() && extra_v.get_device() == device_ &&
              extra_v.scalar_type() == torch::kBFloat16 && extra_v.dim() == 2 &&
              extra_v.size(0) == M && extra_v.size(1) == H && extra_v.stride(1) == 1 &&
              (extra_v.stride(0) % 8ll) == 0ll &&
              (reinterpret_cast<uintptr_t>(extra_v.data_ptr()) & 15u) == 0u,
          "extra_update layout/alignment mismatch");
    }

    const bool read2 = read_logit2.has_value();
    const bool eff_store2 = read2 && store_normed2;
    const bool eff_quant2 = read2 && quantize2;
    if (read2) {
      TORCH_CHECK(weight2.has_value(), "read_logit2 requires weight2");
      const torch::Tensor& rl2 = *read_logit2;
      const torch::Tensor& w2 = *weight2;
      TORCH_CHECK(
          rl2.is_cuda() && rl2.get_device() == device_ && rl2.scalar_type() == torch::kFloat32 &&
              rl2.dim() == 1 && rl2.size(0) == num_streams && rl2.is_contiguous() &&
              w2.is_cuda() && w2.get_device() == device_ && w2.scalar_type() == torch::kBFloat16 &&
              w2.dim() == 1 && w2.size(0) == H && w2.is_contiguous() &&
              (reinterpret_cast<uintptr_t>(w2.data_ptr()) & 15u) == 0u,
          "read_logit2 / weight2 mismatch");
    }

    const bool any_quant = quantize1 || eff_quant2;
    if (any_quant) {
      TORCH_CHECK((H % 128ll) == 0ll, "MXFP8 quantization requires H % 128 == 0");
    }

    const int64_t expected_scales = ((M + 127ll) / 128ll) * 128ll * (H / 32ll);
    const int64_t expected_full_scales =
        ((streams_full_M + 127ll) / 128ll) * 128ll * (H / 32ll);

    torch::Tensor out1_v, out2_v;
    auto validate_out = [&](const char* name, const c10::optional<torch::Tensor>& t, bool enabled,
                            torch::Tensor& holder) -> std::pair<__nv_bfloat16*, size_t> {
      if (!enabled) return {nullptr, 0u};
      TORCH_CHECK(t.has_value(), name, " must be provided when store_normed is true");
      holder = maybe_slice_2d(name, *t);
      TORCH_CHECK(
          holder.is_cuda() && holder.get_device() == device_ &&
              holder.scalar_type() == torch::kBFloat16 && holder.dim() == 2 &&
              holder.size(0) == M && holder.size(1) == H && holder.stride(1) == 1 &&
              (holder.stride(0) % 8ll) == 0ll &&
              (reinterpret_cast<uintptr_t>(holder.data_ptr()) & 15u) == 0u,
          name, " layout/alignment mismatch");
      return {reinterpret_cast<__nv_bfloat16*>(holder.data_ptr()),
              static_cast<size_t>(holder.stride(0) / 8ll)};
    };
    auto validate_quant = [&](const char* qname, const char* sname,
                              const c10::optional<torch::Tensor>& qt,
                              const c10::optional<torch::Tensor>& st,
                              bool enabled) -> std::pair<uint8_t*, uint8_t*> {
      if (!enabled) return {nullptr, nullptr};
      TORCH_CHECK(qt.has_value() && st.has_value(), qname, " and ", sname, " required");
      const torch::Tensor qx = maybe_slice_2d(qname, *qt);
      const torch::Tensor& sx_raw = *st;
      TORCH_CHECK(
          qx.is_cuda() && qx.get_device() == device_ && qx.scalar_type() == torch::kFloat8_e4m3fn &&
              qx.dim() == 2 && qx.size(0) == M && qx.size(1) == H && qx.is_contiguous() &&
              sx_raw.is_cuda() && sx_raw.get_device() == device_ &&
              sx_raw.scalar_type() == torch::kUInt8 && sx_raw.is_contiguous() &&
              (reinterpret_cast<uintptr_t>(qx.data_ptr()) & 7u) == 0u,
          qname, "/", sname, " layout/alignment mismatch");
      const int64_t q_full_M = qt->size(0);
      const int64_t expected_q_full_scales =
          ((q_full_M + 127ll) / 128ll) * 128ll * (H / 32ll);
      uint8_t* sc_ptr = nullptr;
      if (q_full_M > M && sx_raw.numel() == expected_q_full_scales) {
        TORCH_CHECK(
            (eff_slice_offset % 128ll) == 0ll &&
                ((M % 128ll) == 0ll || (eff_slice_offset + M) == q_full_M),
            sname, " full-tensor MXFP8 slice requires slice_offset % 128 == 0 and "
            "(M % 128 == 0 or tail slice), got slice=[", eff_slice_offset, ", ",
            eff_slice_offset + M, "), full_M=", q_full_M);
        sc_ptr = reinterpret_cast<uint8_t*>(sx_raw.data_ptr()) +
                 static_cast<size_t>(eff_slice_offset) * static_cast<size_t>(H / 32ll);
      } else if (sx_raw.numel() == expected_scales) {
        sc_ptr = reinterpret_cast<uint8_t*>(sx_raw.data_ptr());
      } else if (streams_full_M > M && sx_raw.numel() == expected_full_scales) {
        TORCH_CHECK(
            (eff_slice_offset % 128ll) == 0ll &&
                ((M % 128ll) == 0ll || (eff_slice_offset + M) == streams_full_M),
            sname, " full-tensor MXFP8 slice requires slice_offset % 128 == 0 and "
            "(M % 128 == 0 or tail slice), got slice=[", eff_slice_offset, ", ",
            eff_slice_offset + M, "), full_M=", streams_full_M);
        sc_ptr = reinterpret_cast<uint8_t*>(sx_raw.data_ptr()) +
                 static_cast<size_t>(eff_slice_offset) * static_cast<size_t>(H / 32ll);
      } else {
        TORCH_CHECK(
            false, sname, " numel mismatch: expected ", expected_scales,
            " (slice) or ", expected_full_scales, " (full), got ", sx_raw.numel());
      }
      TORCH_CHECK(
          (reinterpret_cast<uintptr_t>(sc_ptr) & 15u) == 0u,
          sname, " must be 16-byte aligned");
      return {reinterpret_cast<uint8_t*>(qx.data_ptr()), sc_ptr};
    };

    auto [out1_ptr, out1_stride_u4] = validate_out("out1", out1, store_normed1, out1_v);
    auto [out2_ptr, out2_stride_u4] = validate_out("out2", out2, eff_store2, out2_v);
    auto [q1_ptr, sc1_ptr] = validate_quant("q1", "scales1", q1, scales1, quantize1);
    auto [q2_ptr, sc2_ptr] = validate_quant("q2", "scales2", q2, scales2, eff_quant2);

    check_storage_overlap("all_reduce_wide_dma_finish(streams,new_streams)", streams_v, new_streams_v, true);
    check_storage_overlap("all_reduce_wide_dma_finish(update,new_streams)", update, new_streams_v, false);
    if (store_normed1) {
      check_storage_overlap("all_reduce_wide_dma_finish(update,out1)", update, out1_v, false);
    }
    if (eff_store2) {
      check_storage_overlap("all_reduce_wide_dma_finish(update,out2)", update, out2_v, false);
    }
    if (has_extra) {
      check_storage_overlap(
          "all_reduce_wide_dma_finish(extra_update,new_streams)",
          extra_v, new_streams_v, /*allow_exact_inplace=*/false);
      if (store_normed1) {
        check_storage_overlap(
            "all_reduce_wide_dma_finish(extra_update,out1)",
            extra_v, out1_v, /*allow_exact_inplace=*/false);
      }
      if (eff_store2) {
        check_storage_overlap(
            "all_reduce_wide_dma_finish(extra_update,out2)",
            extra_v, out2_v, /*allow_exact_inplace=*/false);
      }
    }
    TORCH_CHECK(
        ((reinterpret_cast<uintptr_t>(streams_v.data_ptr()) |
          reinterpret_cast<uintptr_t>(weight1.data_ptr()) |
          reinterpret_cast<uintptr_t>(new_streams_v.data_ptr())) & 15u) == 0u,
        "all_reduce_wide_dma_finish requires 16-byte aligned core pointers");

    const bool fast_shape_dma =
        ((streams_bf16 && num_streams == 3 && H <= 3072ll) ||
         (!streams_bf16 && num_streams == 4 && H <= 4096ll)) &&
        ((H % 256ll) == 0ll);
    const size_t gen_smem_bytes =
        (handle.use_bf12 ? 4096u : 0u) +
        static_cast<size_t>(read2 ? 2u : 1u) * static_cast<size_t>(H) * 2u;
    if (!fast_shape_dma) {
      check_general_smem("all_reduce_wide_dma_finish", gen_smem_bytes, H);
    }

    WideNormParams params{};
    params.streams = streams_v.data_ptr();
    params.update = reinterpret_cast<const __nv_bfloat16*>(update.data_ptr());
    params.extra_update =
        has_extra ? reinterpret_cast<const __nv_bfloat16*>(extra_v.data_ptr()) : nullptr;
    params.write_logit = write_logit.data_ptr<float>();
    params.retention_logit = retention_logit.data_ptr<float>();
    params.read_logit1 = read_logit1.data_ptr<float>();
    params.weight1 = reinterpret_cast<const __nv_bfloat16*>(weight1.data_ptr());
    params.read_logit2 = read2 ? read_logit2->data_ptr<float>() : nullptr;
    params.weight2 = read2 ? reinterpret_cast<const __nv_bfloat16*>(weight2->data_ptr()) : nullptr;
    params.new_streams = new_streams_v.data_ptr();
    params.out1 = out1_ptr;
    params.q1 = q1_ptr;
    params.scales1 = sc1_ptr;
    params.out2 = out2_ptr;
    params.q2 = q2_ptr;
    params.scales2 = sc2_ptr;
    params.streams_row_stride_vec = static_cast<size_t>(streams_v.stride(0) / streams_vec_elems);
    params.extra_row_stride_u4 =
        has_extra ? static_cast<size_t>(extra_v.stride(0) / 8ll) : 0u;
    params.out1_row_stride_u4 = out1_stride_u4;
    params.out2_row_stride_u4 = out2_stride_u4;
    params.max_forget = static_cast<float>(max_forget);
    params.eps1 = static_cast<float>(eps1);
    params.eps2 = static_cast<float>(eps2);
    params.M = static_cast<uint32_t>(M);
    params.H = static_cast<uint32_t>(H);
    params.num_streams = static_cast<uint32_t>(num_streams);
    params.store_normed1 = store_normed1 ? 1u : 0u;
    params.quantize1 = quantize1 ? 1u : 0u;
    params.store_normed2 = eff_store2 ? 1u : 0u;
    params.quantize2 = eff_quant2 ? 1u : 0u;

    const c10::cuda::CUDAGuard device_guard(device_);
    const cudaStream_t stream = c10::cuda::getCurrentCUDAStream(device_).stream();
    bool is_capturing = false;
    unsigned long long cap_id = 0ull;
    query_stream_capture(stream, &is_capturing, &cap_id);
    validate_async_finish_capture(
        "all_reduce_wide_dma_finish", handle, stream, is_capturing, cap_id);

    const int64_t env_max_ctas = parse_env_i64("FLAN_ML5_DMA_UNPACK_WIDE_MAX_CTAS", 256ll);
    const uint32_t max_ctas = static_cast<uint32_t>(
        std::max<int64_t>(1ll, std::min<int64_t>(env_max_ctas, 4096ll)));
    const __nv_bfloat16* upd_ptr = params.update;
    const bool queue_empty_after = (pending_count_ == 1);

    bool any_gpu_work = false;
    try {
      for (int64_t c = 0; c < handle.num_chunks; ++c) {
        const int s = (handle.start_slot + static_cast<int>(c)) & 1;
        const int64_t roff = c * handle.chunk_step;
        const int64_t crows = std::min(handle.chunk_step, M - roff);
        const uint32_t celems = static_cast<uint32_t>(crows * H);
        const Bf12ChunkLayout lay =
            handle.use_bf12 ? compute_bf12_layout(celems) : Bf12ChunkLayout{};
        const bool is_last = (c == handle.num_chunks - 1);
        const bool wait_exit = is_last && queue_empty_after;

        any_gpu_work = true;
        dma2_wait_arrived_and_sent_kernel<<<1, 1, 0, stream>>>(
            local_dma2_rx_seq(s), local_dma2_arrived(s), local_dma2_local_sent(s));
        C10_CUDA_KERNEL_LAUNCH_CHECK();

        const int gdim = static_cast<int>(std::min<uint32_t>(static_cast<uint32_t>(crows), max_ctas));
        if (fast_shape_dma) {
          const int u_threads = static_cast<int>(H / 8ll);
          const size_t smem_bytes = handle.use_bf12 ? (static_cast<size_t>(H) * sizeof(uint16_t)) : 0u;
          launch_dma2_bf12_unpack_wide_fast(
              streams_bf16, read2, any_quant, wait_exit, handle.use_bf12,
              gdim, u_threads, smem_bytes, stream,
              params, local_slot_bytes_ptr(s),
              static_cast<uint32_t>(roff), static_cast<uint32_t>(crows),
              lay, is_last, s);
        } else {
          launch_dma2_bf12_unpack_wide_general(
              streams_bf16, wait_exit, handle.use_bf12,
              gdim, 256, gen_smem_bytes, stream,
              params, local_slot_bytes_ptr(s),
              static_cast<uint32_t>(roff), static_cast<uint32_t>(crows),
              lay, is_last, s);
        }

        if (c + 2 < handle.num_chunks) {
          issue_async_dma_elems_chunk(
              stream, upd_ptr, handle.numel, handle.chunk_step * H, handle.start_slot, c + 2,
              handle.num_chunks, handle.use_bf12, /*aligned=*/true, /*blocks=*/0, /*threads=*/256,
              is_capturing, cap_id, /*check_sm_epoch=*/false, &any_gpu_work);
        }
      }

      // Join ONLY this handle's final DMA slot event (NEVER waits on a newer queued mb1 op!).
      const int last_s = (handle.start_slot + static_cast<int>(handle.num_chunks - 1)) & 1;
      cudaError_t err = cudaStreamWaitEvent(stream, ev_dma_slot_done_[last_s], 0);
      TORCH_CHECK(err == cudaSuccess, "cudaStreamWaitEvent(async wide slot_done) failed: ", cudaGetErrorString(err));
    } catch (...) {
      if (any_gpu_work) {
        poisoned_ = true;
      }
      throw;
    }

    pop_pending_async();
    handle.consumed = true;
    handle.inp_ref = torch::Tensor();
  }

  // ---- Collective 1i (Wave B12 Pair C): 2-Slot FIFO Async CE-DMA AllReduce + RMSNorm ----
  //   Fused prefill CE-DMA (BF12 or raw BF16) + exact FP32 RMSNorm (for L39 final_norm,
  //   dense MLP / routed MoE prefill norms, and 2-microbatch ping-pong). Shares the
  //   exact same 2-slot FIFO async queue with Pair A & Pair B!
  AsyncDmaHandle all_reduce_rmsnorm_dma_submit(
      const torch::Tensor& inp,
      bool use_bf12 = true,
      int64_t slice_offset = 0,
      int64_t slice_rows = -1) {
    check_connected();
    TORCH_CHECK(inp.is_cuda(), "all_reduce_rmsnorm_dma_submit: inp must be a CUDA tensor");
    TORCH_CHECK(
        inp.get_device() == device_,
        "all_reduce_rmsnorm_dma_submit: inp must live on workspace device ", device_);
    TORCH_CHECK(
        inp.scalar_type() == torch::kBFloat16 && inp.is_contiguous() && inp.dim() == 2,
        "all_reduce_rmsnorm_dma_submit requires contiguous 2D bfloat16 [M, H] tensor");
    const int64_t M_full = inp.size(0);
    const int64_t H = inp.size(1);
    TORCH_CHECK(
        H > 0 && (H % 32ll) == 0ll && H <= 0x7fffffffll,
        "all_reduce_rmsnorm_dma_submit requires 0 < H <= INT32_MAX and H % 32 == 0, got ", H);
    TORCH_CHECK(
        slice_offset >= 0 && slice_offset <= M_full,
        "all_reduce_rmsnorm_dma_submit: slice_offset=", slice_offset, " out of bounds for M_full=", M_full);
    const int64_t M = (slice_rows < 0) ? (M_full - slice_offset) : slice_rows;
    TORCH_CHECK(
        M >= 0 && slice_offset + M <= M_full,
        "all_reduce_rmsnorm_dma_submit: slice [", slice_offset, ", ", slice_offset + M,
        ") exceeds M_full=", M_full);
    const torch::Tensor inp_slice =
        (slice_offset == 0 && M == M_full) ? inp : inp.narrow(0, slice_offset, M);
    TORCH_CHECK(
        inp_slice.is_contiguous() &&
            (M == 0 || (reinterpret_cast<uintptr_t>(inp_slice.data_ptr()) & 15u) == 0u),
        "all_reduce_rmsnorm_dma_submit requires contiguous 16-byte aligned inp");
    TORCH_CHECK(M <= 0x7fffffffll, "M exceeds uint32 range");
    const bool fast_shape = ((H % 256ll) == 0ll) && (H >= 256ll) && (H <= 3072ll);
    if (M > 0 && !fast_shape) {
      const size_t gen_smem =
          (use_bf12 ? 4096u : 0u) + static_cast<size_t>(H) * sizeof(uint16_t);
      check_general_smem("all_reduce_rmsnorm_dma_submit", gen_smem, H);
    }

    AsyncDmaHandle h{};
    h.kind = AsyncDmaKind::kRmsNorm;
    h.use_bf12 = use_bf12;
    h.aligned = true;
    h.M = M;
    h.H = H;
    h.numel = M * H;
    h.slice_offset = slice_offset;
    h.slice_rows = M;
    h.blocks = 0;
    h.threads = 256;
    if (M == 0) {
      return h;
    }

    int64_t max_rows = 0;
    if (use_bf12) {
      const size_t pipe_cap = resolve_bf12_pipe_cap(h.numel);
      const int64_t max_bf12_elems = static_cast<int64_t>(max_bf12_chunk_elems(pipe_cap));
      max_rows = max_bf12_elems / H;
    } else {
      max_rows = static_cast<int64_t>(slot_bytes_ / (static_cast<size_t>(H) * 2u));
    }
    TORCH_CHECK(max_rows >= 1, "slot_bytes too small for H=", H);

    if (M <= max_rows) {
      h.num_chunks = 1;
      h.chunk_step = M;
    } else {
      int64_t nc = (M + max_rows - 1ll) / max_rows;
      int64_t step = (M + nc - 1ll) / nc;
      step = std::min(step, max_rows);
      h.chunk_step = step;
      h.num_chunks = (M + step - 1ll) / step;
    }

    const int slots_needed = (h.num_chunks == 1) ? 1 : kMaxPendingAsync;
    TORCH_CHECK(
        pending_count_ < kMaxPendingAsync &&
            (pending_slots_used_ + slots_needed) <= kMaxPendingAsync,
        "all_reduce_rmsnorm_dma_submit: async DMA queue full (pending_count=", pending_count_,
        ", pending_slots=", pending_slots_used_, ", needed_slots=", slots_needed,
        ", num_chunks=", h.num_chunks, ", max_slots=", kMaxPendingAsync,
        "); call *_finish on the oldest handle first");

    const bool check_sm_epoch = (pending_count_ == 0);
    const c10::cuda::CUDAGuard device_guard(device_);
    const cudaStream_t stream = c10::cuda::getCurrentCUDAStream(device_).stream();
    bool is_capturing = false;
    unsigned long long cap_id = 0ull;
    query_stream_capture(stream, &is_capturing, &cap_id);
    validate_async_submit_capture("all_reduce_rmsnorm_dma_submit", stream, is_capturing, cap_id);

    h.start_slot = host_dma_slot_;
    h.slots_reserved = slots_needed;
    h.prefetched_chunks = std::min<int64_t>(h.num_chunks, 2ll);
    h.captured = is_capturing;
    h.capture_id = cap_id;
    h.capture_stream = is_capturing ? stream : nullptr;
    h.inp_ref = inp_slice;
    h.token = next_async_token_ + 1ull;

    const __nv_bfloat16* inp_ptr = reinterpret_cast<const __nv_bfloat16*>(inp_slice.data_ptr());
    bool any_gpu_work = false;
    try {
      for (int64_t c = 0; c < h.prefetched_chunks; ++c) {
        issue_async_dma_elems_chunk(
            stream, inp_ptr, h.numel, h.chunk_step * H, h.start_slot, c,
            h.num_chunks, h.use_bf12, /*aligned=*/true, /*blocks=*/0, /*threads=*/256,
            is_capturing, cap_id, check_sm_epoch && (c == 0), &any_gpu_work);
      }
    } catch (...) {
      if (any_gpu_work) {
        poisoned_ = true;
      }
      throw;
    }

    next_async_token_ = h.token;
    host_dma_slot_ ^= static_cast<int>(h.num_chunks & 1ll);
    enqueue_pending_async(h);
    if (is_capturing) {
      async_cap_stream_ = stream;
      async_cap_id_ = cap_id;
      async_cap_id_valid_ = true;
    }
    return h;
  }

  torch::Tensor all_reduce_rmsnorm_dma_finish(
      AsyncDmaHandle& handle,
      const torch::Tensor& norm_weight,
      torch::Tensor& out,
      double eps,
      int64_t slice_offset = -1) {
    check_connected();
    TORCH_CHECK(!handle.consumed, "all_reduce_rmsnorm_dma_finish: handle was already consumed");
    TORCH_CHECK(
        handle.kind == AsyncDmaKind::kRmsNorm,
        "all_reduce_rmsnorm_dma_finish: handle was not created by all_reduce_rmsnorm_dma_submit");
    TORCH_CHECK(
        norm_weight.is_cuda() && out.is_cuda(),
        "all_reduce_rmsnorm_dma_finish: norm_weight and out must be CUDA tensors");
    TORCH_CHECK(
        norm_weight.get_device() == device_ && out.get_device() == device_,
        "all_reduce_rmsnorm_dma_finish: tensors must live on workspace device ", device_);
    TORCH_CHECK(
        norm_weight.scalar_type() == torch::kBFloat16 && norm_weight.is_contiguous() &&
            norm_weight.dim() == 1 && out.scalar_type() == torch::kBFloat16 &&
            out.is_contiguous() && out.dim() == 2,
        "all_reduce_rmsnorm_dma_finish: dtype/contiguity/rank mismatch");

    const int64_t M = handle.M;
    const int64_t H = handle.H;
    TORCH_CHECK(
        norm_weight.size(0) == H && out.size(1) == H,
        "all_reduce_rmsnorm_dma_finish: H mismatch against submitted handle");

    const int64_t eff_slice_offset = (slice_offset >= 0) ? slice_offset : handle.slice_offset;
    torch::Tensor out_v = out;
    if (out.size(0) == M) {
      TORCH_CHECK(
          slice_offset <= 0,
          "all_reduce_rmsnorm_dma_finish: explicit slice_offset=", slice_offset,
          " invalid for already-sliced out with M=", M);
    } else {
      TORCH_CHECK(
          eff_slice_offset >= 0 && eff_slice_offset + M <= out.size(0),
          "all_reduce_rmsnorm_dma_finish: out.size(0)=", out.size(0),
          " too small for slice [", eff_slice_offset, ", ", eff_slice_offset + M, ")");
      out_v = out.narrow(0, eff_slice_offset, M);
    }

    if (handle.num_chunks == 0) {
      handle.consumed = true;
      return out;
    }

    TORCH_CHECK(
        pending_count_ > 0 && handle.token == pending_queue_[pending_head_].token,
        "all_reduce_rmsnorm_dma_finish: FIFO violation or stale handle (expected head token=",
        (pending_count_ > 0 ? pending_queue_[pending_head_].token : 0ull),
        ", got ", handle.token, "; finish handles strictly in submit order!)");
    check_storage_overlap(
        "all_reduce_rmsnorm_dma_finish", handle.inp_ref, out_v, /*allow_exact_inplace=*/true);
    TORCH_CHECK(
        ((reinterpret_cast<uintptr_t>(norm_weight.data_ptr()) |
          reinterpret_cast<uintptr_t>(out_v.data_ptr())) & 15u) == 0u,
        "all_reduce_rmsnorm_dma_finish: norm_weight and out must be 16-byte aligned");

    const bool fast_shape = ((H % 256ll) == 0ll) && (H >= 256ll) && (H <= 3072ll);
    const size_t gen_smem_bytes =
        (handle.use_bf12 ? 4096u : 0u) + static_cast<size_t>(H) * sizeof(uint16_t);
    if (!fast_shape) {
      check_general_smem("all_reduce_rmsnorm_dma_finish", gen_smem_bytes, H);
    }

    const c10::cuda::CUDAGuard device_guard(device_);
    const cudaStream_t stream = c10::cuda::getCurrentCUDAStream(device_).stream();
    bool is_capturing = false;
    unsigned long long cap_id = 0ull;
    query_stream_capture(stream, &is_capturing, &cap_id);
    validate_async_finish_capture(
        "all_reduce_rmsnorm_dma_finish", handle, stream, is_capturing, cap_id);

    const __nv_bfloat16* inp_ptr =
        reinterpret_cast<const __nv_bfloat16*>(handle.inp_ref.data_ptr());
    const __nv_bfloat16* w_ptr =
        reinterpret_cast<const __nv_bfloat16*>(norm_weight.data_ptr());
    __nv_bfloat16* out_ptr = reinterpret_cast<__nv_bfloat16*>(out_v.data_ptr());
    const int64_t env_max_ctas = parse_env_i64("FLAN_ML5_DMA_UNPACK_WIDE_MAX_CTAS", 256ll);
    const uint32_t max_ctas = static_cast<uint32_t>(
        std::max<int64_t>(1ll, std::min<int64_t>(env_max_ctas, 4096ll)));
    const bool queue_empty_after = (pending_count_ == 1);

    bool any_gpu_work = false;
    try {
      for (int64_t c = 0; c < handle.num_chunks; ++c) {
        const int s = (handle.start_slot + static_cast<int>(c)) & 1;
        const int64_t roff = c * handle.chunk_step;
        const int64_t crows = std::min(handle.chunk_step, M - roff);
        const uint32_t celems = static_cast<uint32_t>(crows * H);
        const Bf12ChunkLayout lay =
            handle.use_bf12 ? compute_bf12_layout(celems) : Bf12ChunkLayout{};
        const bool is_last = (c == handle.num_chunks - 1);
        const bool wait_exit = is_last && queue_empty_after;

        any_gpu_work = true;
        dma2_wait_arrived_and_sent_kernel<<<1, 1, 0, stream>>>(
            local_dma2_rx_seq(s), local_dma2_arrived(s), local_dma2_local_sent(s));
        C10_CUDA_KERNEL_LAUNCH_CHECK();

        const int gdim = static_cast<int>(std::min<uint32_t>(static_cast<uint32_t>(crows), max_ctas));
        if (fast_shape) {
          const int u_threads = static_cast<int>(H / 8ll);
          const size_t smem_bytes = handle.use_bf12 ? (static_cast<size_t>(H) * sizeof(uint16_t)) : 0u;
          launch_dma2_bf12_unpack_rmsnorm_fast(
              wait_exit, handle.use_bf12, gdim, u_threads, smem_bytes, stream,
              inp_ptr, w_ptr, out_ptr, local_slot_bytes_ptr(s),
              static_cast<uint32_t>(roff), static_cast<uint32_t>(crows),
              static_cast<uint32_t>(H), static_cast<float>(eps), lay, s);
        } else {
          launch_dma2_bf12_unpack_rmsnorm_general(
              wait_exit, handle.use_bf12, gdim, 256, gen_smem_bytes, stream,
              inp_ptr, w_ptr, out_ptr, local_slot_bytes_ptr(s),
              static_cast<uint32_t>(roff), static_cast<uint32_t>(crows),
              static_cast<uint32_t>(H), static_cast<float>(eps), lay, s);
        }

        if (c + 2 < handle.num_chunks) {
          issue_async_dma_elems_chunk(
              stream, inp_ptr, handle.numel, handle.chunk_step * H, handle.start_slot, c + 2,
              handle.num_chunks, handle.use_bf12, /*aligned=*/true, /*blocks=*/0, /*threads=*/256,
              is_capturing, cap_id, /*check_sm_epoch=*/false, &any_gpu_work);
        }
      }

      const int last_s = (handle.start_slot + static_cast<int>(handle.num_chunks - 1)) & 1;
      cudaError_t err = cudaStreamWaitEvent(stream, ev_dma_slot_done_[last_s], 0);
      TORCH_CHECK(err == cudaSuccess, "cudaStreamWaitEvent(async rmsnorm slot_done) failed: ", cudaGetErrorString(err));
    } catch (...) {
      if (any_gpu_work) {
        poisoned_ = true;
      }
      throw;
    }

    pop_pending_async();
    handle.consumed = true;
    handle.inp_ref = torch::Tensor();
    return out;
  }

  // ---- Baseline 4a: cudaMemcpyPeerAsync + BF16 Add ----
  torch::Tensor dma_all_reduce_bf16(const torch::Tensor& inp, torch::Tensor& out) {
    check_ready();
    TORCH_CHECK(inp.is_cuda() && out.is_cuda(), "inp and out must be CUDA tensors");
    TORCH_CHECK(
        inp.get_device() == device_ && out.get_device() == device_,
        "inp and out must live on workspace device ", device_);
    TORCH_CHECK(
        inp.scalar_type() == torch::kBFloat16 && out.scalar_type() == torch::kBFloat16,
        "dma_all_reduce_bf16 requires bfloat16 tensors");
    TORCH_CHECK(inp.is_contiguous() && out.is_contiguous(), "inp and out must be contiguous");
    TORCH_CHECK(inp.numel() == out.numel(), "inp and out numel mismatch");
    check_storage_overlap("dma_all_reduce_bf16", inp, out, /*allow_exact_inplace=*/true);

    const int64_t numel = inp.numel();
    if (numel == 0) return out;

    const int64_t max_chunk_elems = static_cast<int64_t>(slot_bytes_ / 2u);
    const __nv_bfloat16* inp_ptr = reinterpret_cast<const __nv_bfloat16*>(inp.data_ptr());
    __nv_bfloat16* out_ptr = reinterpret_cast<__nv_bfloat16*>(out.data_ptr());
    TORCH_CHECK(
        ((reinterpret_cast<uintptr_t>(inp_ptr) | reinterpret_cast<uintptr_t>(out_ptr)) & 15u) == 0u,
        "dma_all_reduce_bf16 requires 16-byte aligned inp and out pointers");

    const c10::cuda::CUDAGuard device_guard(device_);
    const cudaStream_t stream = c10::cuda::getCurrentCUDAStream(device_).stream();

    // P0-4: Bilateral entry rendezvous before copying into peer slot 0 so any
    // preceding regular collective's reader on the peer is guaranteed complete.
    dma_flag_sync_kernel<<<1, 1, 0, stream>>>(
        local_dma_done_flag(), peer_dma_done_flag(), local_dma_done_epoch());
    C10_CUDA_KERNEL_LAUNCH_CHECK();

    for (int64_t off = 0; off < numel; off += max_chunk_elems) {
      const int64_t chunk_elems = std::min(max_chunk_elems, numel - off);
      const size_t chunk_bytes = static_cast<size_t>(chunk_elems) * 2u;

      cudaError_t err = cudaMemcpyPeerAsync(
          peer_slot0(), peer_device_, inp_ptr + off, device_, chunk_bytes, stream);
      TORCH_CHECK(err == cudaSuccess, "cudaMemcpyPeerAsync failed: ", cudaGetErrorString(err));

      dma_flag_sync_kernel<<<1, 1, 0, stream>>>(
          local_dma_ready_flag(), peer_dma_ready_flag(), local_dma_ready_epoch());

      const uint32_t full_packs = static_cast<uint32_t>(chunk_elems / 8);
      const int tail_elems = static_cast<int>(chunk_elems - static_cast<int64_t>(full_packs) * 8);
      const int blocks = static_cast<int>(
          std::max<uint32_t>(1u, std::min<uint32_t>(256u, (full_packs + 255u) / 256u)));
      dma_bf16_add_kernel<<<blocks, 256, 0, stream>>>(
          inp_ptr + off,
          reinterpret_cast<const __nv_bfloat16*>(local_slot0()),
          out_ptr + off,
          full_packs,
          tail_elems);

      dma_flag_sync_kernel<<<1, 1, 0, stream>>>(
          local_dma_done_flag(), peer_dma_done_flag(), local_dma_done_epoch());
      C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
    return out;
  }

  // ---- Baseline 4b: cudaMemcpyPeerAsync + AllGather unpack ----
  torch::Tensor dma_all_gather(
      const torch::Tensor& inp, torch::Tensor& out, int64_t dim = -1) {
    check_ready();
    TORCH_CHECK(inp.is_cuda() && out.is_cuda(), "inp and out must be CUDA tensors");
    TORCH_CHECK(
        inp.get_device() == device_ && out.get_device() == device_,
        "inp and out must live on workspace device ", device_);
    TORCH_CHECK(inp.scalar_type() == out.scalar_type(), "dtype mismatch");
    TORCH_CHECK(inp.is_contiguous() && out.is_contiguous(), "contiguous required");
    check_storage_overlap("dma_all_gather", inp, out, /*allow_exact_inplace=*/false);
    const int64_t ndim = inp.dim();
    TORCH_CHECK(ndim >= 1, "inp must have at least 1 dimension");
    if (dim < 0) dim += ndim;
    TORCH_CHECK(dim >= 0 && dim < ndim, "dim out of range");
    TORCH_CHECK(out.numel() == 2 * inp.numel(), "out.numel() must be 2 * inp.numel()");

    const int64_t numel = inp.numel();
    if (numel == 0) return out;

    int64_t outer = 1;
    for (int64_t d = 0; d < dim; ++d) outer *= inp.size(d);
    const int64_t row_bytes = (numel / outer) * static_cast<int64_t>(inp.element_size());
    const int64_t total_bytes = numel * static_cast<int64_t>(inp.element_size());
    TORCH_CHECK(row_bytes % 16 == 0, "dma_all_gather requires 16-byte aligned row_bytes");
    TORCH_CHECK(
        ((reinterpret_cast<uintptr_t>(inp.data_ptr()) |
          reinterpret_cast<uintptr_t>(out.data_ptr())) &
         15u) == 0u,
        "dma_all_gather requires 16-byte aligned inp and out pointers");

    const c10::cuda::CUDAGuard device_guard(device_);
    const cudaStream_t stream = c10::cuda::getCurrentCUDAStream(device_).stream();
    const int64_t total_packs = total_bytes / 16;
    TORCH_CHECK(total_packs <= 0x7fffffffll, "tensor exceeds 32 GiB pack limit");
    const uint32_t row_packs = static_cast<uint32_t>(row_bytes / 16);
    const int64_t max_chunk_packs = static_cast<int64_t>(slot_stride_packs_);
    const uint4* inp_u4 = reinterpret_cast<const uint4*>(inp.data_ptr());
    uint4* out_u4 = reinterpret_cast<uint4*>(out.data_ptr());
    const bool is_flat = (outer == 1);

    // P0-4: Bilateral entry rendezvous before copying into peer slot 0 so any
    // preceding regular collective's reader on the peer is guaranteed complete.
    dma_flag_sync_kernel<<<1, 1, 0, stream>>>(
        local_dma_done_flag(), peer_dma_done_flag(), local_dma_done_epoch());
    C10_CUDA_KERNEL_LAUNCH_CHECK();

    for (int64_t off = 0; off < total_packs; off += max_chunk_packs) {
      const uint32_t cpacks = static_cast<uint32_t>(std::min(max_chunk_packs, total_packs - off));
      const size_t cbytes = static_cast<size_t>(cpacks) * 16u;

      cudaError_t err = cudaMemcpyPeerAsync(
          peer_slot0(), peer_device_, inp_u4 + off, device_, cbytes, stream);
      TORCH_CHECK(err == cudaSuccess, "cudaMemcpyPeerAsync failed: ", cudaGetErrorString(err));

      dma_flag_sync_kernel<<<1, 1, 0, stream>>>(
          local_dma_ready_flag(), peer_dma_ready_flag(), local_dma_ready_epoch());

      const int blocks = static_cast<int>(
          std::max<uint32_t>(1u, std::min<uint32_t>(256u, (cpacks + 255u) / 256u)));
      dma_ag_unpack_u4_kernel<<<blocks, 256, 0, stream>>>(
          inp_u4, local_slot0(), out_u4,
          static_cast<uint32_t>(off), cpacks, row_packs,
          static_cast<uint32_t>(rank_), is_flat);

      dma_flag_sync_kernel<<<1, 1, 0, stream>>>(
          local_dma_done_flag(), peer_dma_done_flag(), local_dma_done_epoch());
      C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
    return out;
  }

 private:
  template <bool kReduceArgmax>
  void launch_pairs_impl(
      const torch::Tensor& local_vals,
      const torch::Tensor& local_idxs,
      torch::Tensor& out_vals,
      torch::Tensor& out_idxs,
      bool enable_pdl) {
    check_ready();
    TORCH_CHECK(
        local_vals.is_cuda() && local_idxs.is_cuda() &&
            out_vals.is_cuda() && out_idxs.is_cuda(),
        "All tensors must be on CUDA");
    TORCH_CHECK(
        local_vals.get_device() == device_ && local_idxs.get_device() == device_ &&
            out_vals.get_device() == device_ && out_idxs.get_device() == device_,
        "All tensors must live on workspace device ", device_);
    TORCH_CHECK(
        local_vals.scalar_type() == torch::kFloat32 && out_vals.scalar_type() == torch::kFloat32,
        "vals tensors must be float32");
    TORCH_CHECK(
        local_idxs.scalar_type() == torch::kInt64 && out_idxs.scalar_type() == torch::kInt64,
        "idxs tensors must be int64");
    TORCH_CHECK(
        local_vals.is_contiguous() && local_idxs.is_contiguous() &&
            out_vals.is_contiguous() && out_idxs.is_contiguous(),
        "All tensors must be contiguous");

    const char* op_name =
        kReduceArgmax ? "argmax_reduce_f32_i64" : "exchange_pairs_f32_i64";
    check_storage_overlap(op_name, local_vals, out_vals, /*allow_exact_inplace=*/false);
    check_storage_overlap(op_name, local_vals, out_idxs, /*allow_exact_inplace=*/false);
    check_storage_overlap(op_name, local_idxs, out_vals, /*allow_exact_inplace=*/false);
    check_storage_overlap(op_name, local_idxs, out_idxs, /*allow_exact_inplace=*/false);
    check_storage_overlap(op_name, out_vals, out_idxs, /*allow_exact_inplace=*/false);

    const int64_t M = local_vals.numel();
    TORCH_CHECK(
        local_idxs.numel() == M && out_vals.numel() == M && out_idxs.numel() == M,
        "All 4 tensors must have identical numel");
    if (M == 0) return;

    const int64_t max_pairs = static_cast<int64_t>(slot_stride_packs_);
    TORCH_CHECK(M <= max_pairs, "M=", M, " exceeds slot capacity ", max_pairs);

    const c10::cuda::CUDAGuard device_guard(device_);
    const cudaStream_t stream = c10::cuda::getCurrentCUDAStream(device_).stream();
    const int threads = (M <= 32) ? 32 : ((M <= 128) ? 128 : 256);
    const float* lv_ptr = static_cast<const float*>(local_vals.data_ptr<float>());
    const int64_t* li_ptr = static_cast<const int64_t*>(local_idxs.data_ptr<int64_t>());
    float* ov_ptr = out_vals.data_ptr<float>();
    int64_t* oi_ptr = out_idxs.data_ptr<int64_t>();

    if (enable_pdl) {
      launch_maybe_pdl(
          tp2_exchange_pairs_f32_i64_kernel<kReduceArgmax, true>,
          1,
          threads,
          stream,
          true,
          lv_ptr,
          li_ptr,
          ov_ptr,
          oi_ptr,
          local_slot0(),
          peer_slot0(),
          local_flags(),
          peer_flags(),
          local_call_epoch(),
          slot_stride_packs_,
          static_cast<int>(M),
          static_cast<uint32_t>(rank_));
    } else {
      launch_maybe_pdl(
          tp2_exchange_pairs_f32_i64_kernel<kReduceArgmax, false>,
          1,
          threads,
          stream,
          false,
          lv_ptr,
          li_ptr,
          ov_ptr,
          oi_ptr,
          local_slot0(),
          peer_slot0(),
          local_flags(),
          peer_flags(),
          local_call_epoch(),
          slot_stride_packs_,
          static_cast<int>(M),
          static_cast<uint32_t>(rank_));
    }
  }

  template <bool kAl, bool kPdl, bool kPipe, bool kPreStaged = false>
  void launch_ar_bf16(
      int gdim,
      int threads,
      cudaStream_t stream,
      const __nv_bfloat16* inp_ptr,
      __nv_bfloat16* out_ptr,
      uint32_t full_packs,
      int tail_elems,
      uint32_t lane_packs,
      int num_chunks) {
    uint8_t* const l_flags = kPreStaged
        ? reinterpret_cast<uint8_t*>(local_pre_staged_epoch())
        : local_flags();
    uint8_t* const p_flags = kPreStaged ? nullptr : peer_flags();
    launch_maybe_pdl(
        tp2_bulk_all_reduce_bf16_kernel<kAl, kPdl, kPipe, kPreStaged>,
        gdim,
        threads,
        stream,
        kPdl,
        inp_ptr,
        out_ptr,
        local_slot0(),
        peer_slot0(),
        l_flags,
        p_flags,
        local_call_epoch(),
        local_cta_done(),
        slot_stride_packs_,
        full_packs,
        tail_elems,
        lane_packs,
        num_chunks);
  }

  template <bool kAl, bool kPdl, bool kPipe>
  void launch_ar_bf16_exp12(
      int gdim,
      int threads,
      cudaStream_t stream,
      const __nv_bfloat16* inp_ptr,
      __nv_bfloat16* out_ptr,
      int64_t numel,
      uint32_t full_groups,
      uint32_t total_groups,
      uint32_t warp_groups,
      uint32_t warp_hdr_packs,
      uint32_t warp_slot_packs,
      int num_chunks) {
    launch_maybe_pdl(
        tp2_bulk_all_reduce_bf16_exp12_kernel<kAl, kPdl, kPipe>,
        gdim,
        threads,
        stream,
        kPdl,
        inp_ptr,
        out_ptr,
        local_slot0(),
        peer_slot0(),
        local_flags(),
        peer_flags(),
        local_call_epoch(),
        local_cta_done(),
        slot_stride_packs_,
        numel,
        full_groups,
        total_groups,
        warp_groups,
        warp_hdr_packs,
        warp_slot_packs,
        num_chunks);
  }

  template <bool kPipe, bool kSym, bool kPdl>
  void launch_ar_int8(
      int gdim,
      int threads,
      cudaStream_t stream,
      const uint4* inp_u4,
      uint4* out_u4,
      uint32_t M,
      uint32_t h_packs,
      uint32_t lane_rows,
      int num_chunks) {
    launch_maybe_pdl(
        tp2_bulk_all_reduce_int8_kernel<kPipe, kSym, kPdl>,
        gdim,
        threads,
        stream,
        kPdl,
        inp_u4,
        out_u4,
        local_slot0(),
        peer_slot0(),
        local_flags(),
        peer_flags(),
        local_call_epoch(),
        local_cta_done(),
        slot_stride_packs_,
        M,
        h_packs,
        lane_rows,
        num_chunks);
  }

  template <bool kFl, bool kPdl>
  void launch_ag_u4(
      int gdim,
      int threads,
      cudaStream_t stream,
      const uint4* inp_u4,
      uint4* out_u4,
      uint32_t total_packs,
      uint32_t row_packs,
      uint32_t lane_packs,
      int num_chunks) {
    launch_maybe_pdl(
        tp2_bulk_all_gather_u4_kernel<kFl, kPdl>,
        gdim,
        threads,
        stream,
        kPdl,
        inp_u4,
        out_u4,
        local_slot0(),
        peer_slot0(),
        local_flags(),
        peer_flags(),
        local_call_epoch(),
        local_cta_done(),
        slot_stride_packs_,
        total_packs,
        row_packs,
        lane_packs,
        num_chunks,
        static_cast<uint32_t>(rank_));
  }

  template <bool kPdl>
  void launch_a2a_u4(
      int gdim,
      int threads,
      cudaStream_t stream,
      const uint4* inp_u4,
      uint4* out_u4,
      uint32_t send_packs,
      uint32_t recv_packs,
      uint32_t send_base_pack,
      uint32_t own_base_pack,
      uint32_t row_packs,
      uint32_t lane_packs,
      int num_chunks) {
    launch_maybe_pdl(
        tp2_all_to_all_vocab_shards_u4_kernel<kPdl>,
        gdim,
        threads,
        stream,
        kPdl,
        inp_u4,
        out_u4,
        local_slot0(),
        peer_slot0(),
        local_flags(),
        peer_flags(),
        local_call_epoch(),
        local_cta_done(),
        slot_stride_packs_,
        send_packs,
        recv_packs,
        send_base_pack,
        own_base_pack,
        row_packs,
        lane_packs,
        num_chunks,
        static_cast<uint32_t>(rank_));
  }

  template <bool kPipe, bool kPdl>
  void launch_ag_i32_packed(
      int gdim,
      int threads,
      cudaStream_t stream,
      const uint4* inp_u4,
      uint4* out_u4,
      uint32_t send_packs,
      uint32_t recv_packs,
      uint32_t own_out_base,
      uint32_t peer_out_base,
      uint32_t lane_wblocks,
      int num_chunks,
      bool skip_local_copy) {
    launch_maybe_pdl(
        tp2_all_gather_i32_packed_u4_kernel<kPipe, kPdl>,
        gdim,
        threads,
        stream,
        kPdl,
        inp_u4,
        out_u4,
        local_slot0(),
        peer_slot0(),
        local_flags(),
        peer_flags(),
        local_call_epoch(),
        local_cta_done(),
        slot_stride_packs_,
        send_packs,
        recv_packs,
        own_out_base,
        peer_out_base,
        lane_wblocks,
        num_chunks,
        skip_local_copy);
  }

  void launch_ar_rmsnorm_1shot_fast(
      bool is_fp32,
      bool enable_pdl,
      bool pre_staged_peer,
      int gdim,
      int threads,
      cudaStream_t stream,
      const void* inp_ptr,
      const __nv_bfloat16* w_ptr,
      __nv_bfloat16* out_ptr,
      uint32_t M,
      uint32_t H,
      float eps) {
    uint8_t* const l_flags = pre_staged_peer
        ? reinterpret_cast<uint8_t*>(local_pre_staged_epoch())
        : local_flags();
    uint8_t* const p_flags = pre_staged_peer ? nullptr : peer_flags();
    auto run = [&](auto kfn, bool pdl) {
      launch_maybe_pdl(
          kfn, gdim, threads, stream, pdl,
          inp_ptr, w_ptr, out_ptr,
          local_slot0(), peer_slot0(), l_flags, p_flags,
          local_call_epoch(), local_cta_done(), slot_stride_packs_,
          M, H, eps);
    };
    if (pre_staged_peer) {
      if (enable_pdl) {
        run(tp2_ar_rmsnorm_1shot_fast_kernel<false, true, true>, true);
      } else {
        run(tp2_ar_rmsnorm_1shot_fast_kernel<false, false, true>, false);
      }
      return;
    }
    const int mode = (is_fp32 ? 2 : 0) | (enable_pdl ? 1 : 0);
    switch (mode) {
      case 0: run(tp2_ar_rmsnorm_1shot_fast_kernel<false, false, false>, false); break;
      case 1: run(tp2_ar_rmsnorm_1shot_fast_kernel<false, true, false>, true); break;
      case 2: run(tp2_ar_rmsnorm_1shot_fast_kernel<true, false, false>, false); break;
      default: run(tp2_ar_rmsnorm_1shot_fast_kernel<true, true, false>, true); break;
    }
  }

  void launch_ar_rmsnorm_general(
      bool is_fp32,
      bool enable_pdl,
      bool pre_staged_peer,
      int gdim,
      int threads,
      size_t smem_bytes,
      cudaStream_t stream,
      const void* inp_ptr,
      const __nv_bfloat16* w_ptr,
      __nv_bfloat16* out_ptr,
      uint32_t row_offset,
      uint32_t chunk_rows,
      uint32_t H,
      float eps) {
    uint8_t* const l_flags = pre_staged_peer
        ? reinterpret_cast<uint8_t*>(local_pre_staged_epoch())
        : local_flags();
    uint8_t* const p_flags = pre_staged_peer ? nullptr : peer_flags();
    auto run = [&](auto kfn, bool pdl) {
      launch_maybe_pdl_smem(
          kfn, gdim, threads, smem_bytes, stream, pdl,
          inp_ptr, w_ptr, out_ptr,
          local_slot0(), peer_slot0(), l_flags, p_flags,
          local_call_epoch(), local_cta_done(), slot_stride_packs_,
          row_offset, chunk_rows, H, eps);
    };
    if (pre_staged_peer) {
      if (enable_pdl) {
        run(tp2_ar_rmsnorm_general_kernel<false, true, true>, true);
      } else {
        run(tp2_ar_rmsnorm_general_kernel<false, false, true>, false);
      }
      return;
    }
    const int mode = (is_fp32 ? 2 : 0) | (enable_pdl ? 1 : 0);
    switch (mode) {
      case 0: run(tp2_ar_rmsnorm_general_kernel<false, false, false>, false); break;
      case 1: run(tp2_ar_rmsnorm_general_kernel<false, true, false>, true); break;
      case 2: run(tp2_ar_rmsnorm_general_kernel<true, false, false>, false); break;
      default: run(tp2_ar_rmsnorm_general_kernel<true, true, false>, true); break;
    }
  }

  void launch_ar_add_rmsnorm_1shot_fast(
      bool enable_pdl,
      bool pre_staged_peer,
      int gdim,
      int threads,
      cudaStream_t stream,
      const __nv_bfloat16* inp_ptr,
      const __nv_bfloat16* w_ptr,
      const __nv_bfloat16* rin_ptr,
      __nv_bfloat16* rout_ptr,
      __nv_bfloat16* out_ptr,
      uint32_t M,
      uint32_t H,
      float eps) {
    uint8_t* const l_flags = pre_staged_peer
        ? reinterpret_cast<uint8_t*>(local_pre_staged_epoch())
        : local_flags();
    uint8_t* const p_flags = pre_staged_peer ? nullptr : peer_flags();
    auto run = [&](auto kfn, bool pdl) {
      launch_maybe_pdl(
          kfn, gdim, threads, stream, pdl,
          inp_ptr, w_ptr, rin_ptr, rout_ptr, out_ptr,
          local_slot0(), peer_slot0(), l_flags, p_flags,
          local_call_epoch(), local_cta_done(), slot_stride_packs_,
          M, H, eps);
    };
    const int mode = (pre_staged_peer ? 2 : 0) | (enable_pdl ? 1 : 0);
    switch (mode) {
      case 0: run(tp2_ar_add_rmsnorm_1shot_fast_kernel<false, false>, false); break;
      case 1: run(tp2_ar_add_rmsnorm_1shot_fast_kernel<true, false>, true); break;
      case 2: run(tp2_ar_add_rmsnorm_1shot_fast_kernel<false, true>, false); break;
      default: run(tp2_ar_add_rmsnorm_1shot_fast_kernel<true, true>, true); break;
    }
  }

  void launch_ar_add_rmsnorm_general(
      bool enable_pdl,
      bool pre_staged_peer,
      int gdim,
      int threads,
      size_t smem_bytes,
      cudaStream_t stream,
      const __nv_bfloat16* inp_ptr,
      const __nv_bfloat16* w_ptr,
      const __nv_bfloat16* rin_ptr,
      __nv_bfloat16* rout_ptr,
      __nv_bfloat16* out_ptr,
      uint32_t row_offset,
      uint32_t chunk_rows,
      uint32_t H,
      float eps) {
    uint8_t* const l_flags = pre_staged_peer
        ? reinterpret_cast<uint8_t*>(local_pre_staged_epoch())
        : local_flags();
    uint8_t* const p_flags = pre_staged_peer ? nullptr : peer_flags();
    auto run = [&](auto kfn, bool pdl) {
      launch_maybe_pdl_smem(
          kfn, gdim, threads, smem_bytes, stream, pdl,
          inp_ptr, w_ptr, rin_ptr, rout_ptr, out_ptr,
          local_slot0(), peer_slot0(), l_flags, p_flags,
          local_call_epoch(), local_cta_done(), slot_stride_packs_,
          row_offset, chunk_rows, H, eps);
    };
    const int mode = (pre_staged_peer ? 2 : 0) | (enable_pdl ? 1 : 0);
    switch (mode) {
      case 0: run(tp2_ar_add_rmsnorm_general_kernel<false, false>, false); break;
      case 1: run(tp2_ar_add_rmsnorm_general_kernel<true, false>, true); break;
      case 2: run(tp2_ar_add_rmsnorm_general_kernel<false, true>, false); break;
      default: run(tp2_ar_add_rmsnorm_general_kernel<true, true>, true); break;
    }
  }

  size_t resolve_bf12_pipe_cap(int64_t numel) const {
    const size_t slot_cap = std::min(slot_bytes_, local_dma_pack_slot_bytes_);
    const int64_t env_cap_mib = parse_env_i64("FLAN_ML5_PCIE_BULK_PIPE_CAP_MIB", 8ll);
    const size_t cap_bytes =
        static_cast<size_t>(std::max<int64_t>(1ll, std::min<int64_t>(env_cap_mib, 24ll))) *
        1024u * 1024u;
    // Cap per-chunk packed target to <= pipe_cap (default 8 MiB, up from 6 MiB in B11)
    // on large payloads (>= 8 MiB raw) so [3072, 3072] drops 4 -> 2 chunks at BUF_MIB=16
    // and [1536, 3072] (7.17 MiB BF12) fits in 1 single DMA chunk!
    return (numel * 2ll >= 8ll * 1024ll * 1024ll)
               ? std::min<size_t>(slot_cap, cap_bytes)
               : slot_cap;
  }

  int64_t compute_async_elems_num_chunks(int64_t numel, bool use_bf12) const {
    if (numel <= 0) return 0;
    if (use_bf12) {
      const int64_t max_ce = static_cast<int64_t>(max_bf12_chunk_elems(resolve_bf12_pipe_cap(numel)));
      if (max_ce < 256) return -1;
      if (numel <= max_ce) return 1;
      int64_t nc = (numel + max_ce - 1ll) / max_ce;
      int64_t step = (((numel + nc - 1ll) / nc) + 255ll) & ~255ll;
      step = std::min(step, max_ce);
      return (numel + step - 1ll) / step;
    }
    const int64_t max_ce = static_cast<int64_t>((slot_bytes_ / 2u) & ~static_cast<size_t>(7u));
    if (max_ce < 8) return -1;
    if (numel <= max_ce) return 1;
    int64_t nc = (numel + max_ce - 1ll) / max_ce;
    int64_t step = (((numel + nc - 1ll) / nc) + 7ll) & ~7ll;
    step = std::min(step, max_ce);
    return (numel + step - 1ll) / step;
  }

  int64_t compute_async_rows_num_chunks(int64_t M, int64_t H, bool use_bf12) const {
    if (M <= 0) return 0;
    int64_t max_rows = 0;
    if (use_bf12) {
      const int64_t max_ce =
          static_cast<int64_t>(max_bf12_chunk_elems(resolve_bf12_pipe_cap(M * H)));
      max_rows = max_ce / H;
    } else {
      max_rows = static_cast<int64_t>(slot_bytes_ / (static_cast<size_t>(H) * 2u));
    }
    if (max_rows < 1) return -1;
    if (M <= max_rows) return 1;
    int64_t nc = (M + max_rows - 1ll) / max_rows;
    int64_t step = (M + nc - 1ll) / nc;
    step = std::min(step, max_rows);
    return (M + step - 1ll) / step;
  }

  static void query_stream_capture(
      cudaStream_t stream,
      bool* out_is_capturing,
      unsigned long long* out_cap_id) {
    cudaStreamCaptureStatus cap_st = cudaStreamCaptureStatusNone;
    unsigned long long cap_id = 0ull;
    cudaError_t err = cudaStreamGetCaptureInfo(stream, &cap_st, &cap_id);
    TORCH_CHECK(
        err == cudaSuccess,
        "cudaStreamGetCaptureInfo failed: ", cudaGetErrorString(err));
    TORCH_CHECK(
        cap_st != cudaStreamCaptureStatusInvalidated,
        "CUDA stream capture is invalidated; abort capture before invoking collectives");
    const bool capturing = (cap_st == cudaStreamCaptureStatusActive);
    *out_is_capturing = capturing;
    *out_cap_id = capturing ? cap_id : 0ull;
  }

  void check_general_smem(const char* op_name, size_t dyn_smem_bytes, int64_t H) const {
    TORCH_CHECK(
        dyn_smem_bytes + kGeneralSmemMarginBytes <= max_optin_smem_,
        op_name, ": required dynamic SMEM (", dyn_smem_bytes, " B + ",
        kGeneralSmemMarginBytes, " B static margin) exceeds device opt-in limit (",
        max_optin_smem_, " B) for H=", H);
  }

  void validate_async_submit_capture(
      const char* op_name,
      cudaStream_t stream,
      bool is_capturing,
      unsigned long long cap_id) const {
    if (pending_count_ > 0) {
      TORCH_CHECK(
          pending_queue_[pending_head_].captured == is_capturing,
          op_name,
          ": cannot mix CUDA-graph-captured and eager async DMA ops in the same queue");
      if (is_capturing) {
        TORCH_CHECK(
            async_cap_id_valid_ && cap_id == async_cap_id_ && stream == async_cap_stream_,
            op_name,
            ": cross-stream or cross-capture async DMA submit is forbidden during CUDA graph capture");
      }
    } else if (is_capturing && async_cap_id_valid_ && cap_id == async_cap_id_) {
      TORCH_CHECK(
          stream == async_cap_stream_,
          op_name,
          ": cross-stream async DMA submit within the same CUDA graph capture is forbidden");
    }
  }

  void validate_async_finish_capture(
      const char* op_name,
      const AsyncDmaHandle& handle,
      cudaStream_t stream,
      bool is_capturing,
      unsigned long long cap_id) const {
    TORCH_CHECK(
        is_capturing == handle.captured,
        op_name, ": submit/finish capture-state mismatch (submit captured=",
        handle.captured, ", finish captured=", is_capturing, ")");
    if (is_capturing) {
      TORCH_CHECK(
          cap_id == handle.capture_id && stream == handle.capture_stream,
          op_name,
          ": finish during CUDA graph capture must execute on the same stream and capture as submit");
    }
  }

  void enqueue_pending_async(const AsyncDmaHandle& h) {
    const int tail = (pending_head_ + pending_count_) % kMaxPendingAsync;
    pending_queue_[tail] = PendingAsyncSlot{
        h.token, h.kind, h.start_slot, h.slots_reserved, h.num_chunks, h.captured};
    ++pending_count_;
    pending_slots_used_ += h.slots_reserved;
  }

  void pop_pending_async() {
    const int released = pending_queue_[pending_head_].slots_reserved;
    pending_queue_[pending_head_] = PendingAsyncSlot{};
    pending_head_ = (pending_head_ + 1) % kMaxPendingAsync;
    --pending_count_;
    pending_slots_used_ -= released;
  }

  void issue_async_dma_elems_chunk(
      cudaStream_t caller_stream,
      const __nv_bfloat16* inp_ptr,
      int64_t total_elems,
      int64_t chunk_elem_step,
      int start_slot,
      int64_t c,
      int64_t num_chunks,
      bool use_bf12,
      bool aligned,
      int blocks,
      int threads,
      bool is_capturing,
      unsigned long long cap_id,
      bool check_sm_epoch,
      bool* any_gpu_work) {
    const int s = (start_slot + static_cast<int>(c)) & 1;
    const int pre_ev_idx = start_slot & 1;
    const int64_t off = c * chunk_elem_step;
    const int64_t celems = std::min(chunk_elem_step, total_elems - off);
    const int warps_per_cta = threads >> 5;
    (void)num_chunks;

    auto mark_gpu = [&]() {
      if (any_gpu_work != nullptr) *any_gpu_work = true;
    };

    cudaError_t err = cudaSuccess;
    if (c == 0) {
      mark_gpu();
      err = cudaEventRecord(ev_pre_pack_[pre_ev_idx], caller_stream);
      TORCH_CHECK(err == cudaSuccess, "cudaEventRecord(async pre_pack) failed: ", cudaGetErrorString(err));
    }

    size_t copy_bytes = static_cast<size_t>(celems) * 2u;
    const void* src_ptr = inp_ptr + off;
    uint32_t* reset_hdr = nullptr;

    // Run BF12 pack on per-slot highest-priority pack_stream_[s] so:
    //   (1) caller_stream (s19) returns with ZERO SM stall during submit(),
    //   (2) pack(mb1) overlaps in parallel with memcpy(mb0) on dma_stream_ -> 0 CE bubble!,
    //   (3) cross-stream submits (s158 FITQ2 + s19 shared_experts) never head-of-line block
    //       each other on a single shared pack_stream_!
    if (use_bf12) {
      cudaStream_t pstream = pack_stream_[s];
      mark_gpu();
      if (c == 0 || c == 1) {
        // Both chunk 0 (pack_stream_[start_slot&1]) and chunk 1 (pack_stream_[(start_slot^1)&1])
        // must wait on caller_stream's ev_pre_pack_[pre_ev_idx] before reading inp_ptr!
        err = cudaStreamWaitEvent(pstream, ev_pre_pack_[pre_ev_idx], 0);
        TORCH_CHECK(err == cudaSuccess, "cudaStreamWaitEvent(pack pre_pack) failed: ", cudaGetErrorString(err));
      }
      if (!is_capturing && pack_slot_event_recorded_[s]) {
        err = cudaStreamWaitEvent(pstream, ev_pack_slot_free_[s], 0);
        TORCH_CHECK(err == cudaSuccess, "cudaStreamWaitEvent(pack slot_free) failed: ", cudaGetErrorString(err));
      } else if (is_capturing && pack_slot_cap_recorded_[s] && pack_slot_cap_id_[s] == cap_id) {
        err = cudaStreamWaitEvent(pstream, ev_pack_slot_free_cap_[s], 0);
        TORCH_CHECK(err == cudaSuccess, "cudaStreamWaitEvent(pack slot_free_cap) failed: ", cudaGetErrorString(err));
      }
      const Bf12ChunkLayout lay = compute_bf12_layout(static_cast<uint32_t>(celems));
      const int64_t work_ctas = std::max<int64_t>(
          1ll,
          (static_cast<int64_t>(lay.num_warp_tiles) + warps_per_cta - 1) / warps_per_cta);
      const int gdim = choose_dma_sm_blocks(celems * 2ll, work_ctas, blocks);
      launch_dma2_bf12_pack(aligned, gdim, threads, pstream, inp_ptr + off, local_pack_slot(s), lay);
      err = cudaEventRecord(ev_pack_done_[s], pstream);
      TORCH_CHECK(err == cudaSuccess, "cudaEventRecord(async pack_done) failed: ", cudaGetErrorString(err));
      copy_bytes = lay.total_bytes;
      src_ptr = local_pack_slot(s);
      reset_hdr = reinterpret_cast<uint32_t*>(local_pack_slot(s));
    }

    mark_gpu();
    if (c == 0 && (check_sm_epoch || !use_bf12)) {
      err = cudaStreamWaitEvent(dma_stream_, ev_pre_pack_[pre_ev_idx], 0);
      TORCH_CHECK(err == cudaSuccess, "cudaStreamWaitEvent(async dma pre_pack) failed: ", cudaGetErrorString(err));
    }

    if (check_sm_epoch) {
      dma2_pre_copy_wait_kernel<true><<<1, 1, 0, dma_stream_>>>(
          local_dma2_tx_seq(s),
          local_dma2_consumed(s),
          local_call_epoch(),
          local_dma2_seen_sm_epoch(),
          local_dma2_rendez_flag(),
          peer_dma2_rendez_flag(),
          local_dma2_rendez_epoch());
    } else {
      dma2_pre_copy_wait_kernel<false><<<1, 1, 0, dma_stream_>>>(
          local_dma2_tx_seq(s),
          local_dma2_consumed(s),
          local_call_epoch(),
          local_dma2_seen_sm_epoch(),
          local_dma2_rendez_flag(),
          peer_dma2_rendez_flag(),
          local_dma2_rendez_epoch());
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();

    if (use_bf12) {
      err = cudaStreamWaitEvent(dma_stream_, ev_pack_done_[s], 0);
      TORCH_CHECK(err == cudaSuccess, "cudaStreamWaitEvent(async dma pack_done) failed: ", cudaGetErrorString(err));
    }

    err = cudaMemcpyAsync(
        peer_slot_bytes_ptr(s), src_ptr, copy_bytes, cudaMemcpyDeviceToDevice, dma_stream_);
    TORCH_CHECK(err == cudaSuccess, "async dma cudaMemcpyAsync failed: ", cudaGetErrorString(err));

    dma2_post_copy_signal_kernel<<<1, 1, 0, dma_stream_>>>(
        local_dma2_tx_seq(s),
        peer_dma2_arrived(s),
        local_dma2_local_sent(s),
        reset_hdr);
    C10_CUDA_KERNEL_LAUNCH_CHECK();

    if (use_bf12) {
      if (!is_capturing) {
        err = cudaEventRecord(ev_pack_slot_free_[s], dma_stream_);
        TORCH_CHECK(err == cudaSuccess, "cudaEventRecord(async pack_slot_free) failed: ", cudaGetErrorString(err));
        pack_slot_event_recorded_[s] = true;
      } else {
        err = cudaEventRecord(ev_pack_slot_free_cap_[s], dma_stream_);
        TORCH_CHECK(err == cudaSuccess, "cudaEventRecord(async pack_slot_free_cap) failed: ", cudaGetErrorString(err));
        pack_slot_cap_recorded_[s] = true;
        pack_slot_cap_id_[s] = cap_id;
      }
    }
    err = cudaEventRecord(ev_dma_slot_done_[s], dma_stream_);
    TORCH_CHECK(err == cudaSuccess, "cudaEventRecord(async dma_slot_done) failed: ", cudaGetErrorString(err));
  }

  template <bool kPipe, bool kPdl>
  void launch_ag_i32(
      int gdim,
      int threads,
      cudaStream_t stream,
      const uint4* inp_u4,
      uint4* out_u4,
      uint32_t send_packs,
      uint32_t recv_packs,
      uint32_t own_out_base,
      uint32_t peer_out_base,
      uint32_t lane_packs,
      int num_chunks,
      bool skip_local_copy) {
    launch_maybe_pdl(
        tp2_all_gather_i32_u4_kernel<kPipe, kPdl>,
        gdim,
        threads,
        stream,
        kPdl,
        inp_u4,
        out_u4,
        local_slot0(),
        peer_slot0(),
        local_flags(),
        peer_flags(),
        local_call_epoch(),
        local_cta_done(),
        slot_stride_packs_,
        send_packs,
        recv_packs,
        own_out_base,
        peer_out_base,
        lane_packs,
        num_chunks,
        skip_local_copy);
  }

  template <typename LogitT, bool kPdl>
  void launch_dist_stoch_tail(
      int gdim,
      cudaStream_t stream,
      const LogitT* logits_ptr,
      const SampleScratchView& sc,
      int64_t v_local,
      int64_t valid_cols,
      int64_t vocab_start,
      float scale,
      float soft_cap,
      bool fast_delta) {
    launch_maybe_pdl(
        tp2_dist_stoch_tail_ipc_kernel<LogitT, kPdl>,
        gdim,
        256,
        stream,
        kPdl,
        logits_ptr,
        sc.row_temp,
        sc.row_top_p,
        sc.row_top_k,
        sc.row_min_p,
        sc.verify_draft_ids,
        sc.gumbel_seeds,
        sc.global_max,
        sc.top64_ids,
        sc.row_uncert,
        sc.uncert_rows,
        sc.uncert_count,
        sc.tail_max_rounds,
        local_slot0(),
        peer_slot0(),
        local_flags(),
        peer_flags(),
        local_call_epoch(),
        local_cta_done(),
        slot_stride_packs_,
        v_local,
        valid_cols,
        vocab_start,
        scale,
        soft_cap,
        static_cast<uint32_t>(rank_),
        fast_delta,
        sc.tail_p_draft,
        sc.tail_sampled);
  }

  void launch_dist_top64_exchange_raw(
      const void* logits_ptr,
      bool is_bf16,
      int64_t M,
      int64_t v_local,
      int64_t vocab_start,
      int64_t vocab_end,
      double scale,
      double soft_cap,
      const float* temperatures,
      const int64_t* draft_ids,
      const int64_t* seeds,
      float* out_global_lse,
      float* out_global_max,
      float* out_draft_logit,
      int64_t* out_gumbel_id,
      float* out_top64_vals,
      int64_t* out_top64_ids,
      float* out_top64_mass,
      bool enable_pdl,
      cudaStream_t stream) {
    TORCH_CHECK(
        static_cast<size_t>(M) * sizeof(Top64RowPayload) <= slot_bytes_,
        "M=", M, " exceeds IPC slot capacity (", slot_bytes_ / sizeof(Top64RowPayload), " rows)");

    const int max_splits_by_slot = static_cast<int>(
        slot_bytes_ / (static_cast<size_t>(M) * sizeof(Top64SplitPartial)));
    TORCH_CHECK(
        max_splits_by_slot >= 1,
        "slot_bytes=", slot_bytes_, " too small for Stage 1 partials at M=", M);

    const int max_splits_by_v =
        static_cast<int>(std::max<int64_t>(1, (v_local + 2047) / 2048));
    const int target_splits =
        (M <= 4) ? 16 : ((M <= 32) ? 8 : ((M <= 64) ? 4 : ((M <= 256) ? 2 : 1)));
    const int num_splits = std::max(
        1,
        std::min(target_splits, std::min(max_splits_by_slot, std::min(max_splits_by_v, 16))));
    // Align split_elems to 8 elements so both FP32 (float4) and BF16 (uint4=8) stay 16B aligned.
    const int64_t split_elems =
        (v_local > 0) ? (((v_local + num_splits - 1) / num_splits + 7) & ~7ll) : 0ll;
    const int64_t valid_cols =
        std::max<int64_t>(0, std::min<int64_t>(v_local, vocab_end - vocab_start));

    const dim3 grid1(static_cast<unsigned int>(M), static_cast<unsigned int>(num_splits));
    if (is_bf16) {
      tp2_dist_top64_stage1_kernel<__nv_bfloat16><<<grid1, 256u, 0, stream>>>(
          reinterpret_cast<const __nv_bfloat16*>(logits_ptr),
          temperatures,
          draft_ids,
          seeds,
          local_slot0(),
          local_call_epoch(),
          slot_stride_packs_,
          v_local,
          valid_cols,
          vocab_start,
          split_elems,
          num_splits,
          static_cast<float>(scale),
          static_cast<float>(soft_cap));
    } else {
      tp2_dist_top64_stage1_kernel<float><<<grid1, 256u, 0, stream>>>(
          reinterpret_cast<const float*>(logits_ptr),
          temperatures,
          draft_ids,
          seeds,
          local_slot0(),
          local_call_epoch(),
          slot_stride_packs_,
          v_local,
          valid_cols,
          vocab_start,
          split_elems,
          num_splits,
          static_cast<float>(scale),
          static_cast<float>(soft_cap));
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();

    const int gdim2 = static_cast<int>(std::min<int64_t>(M, kMaxCTAs));
    if (enable_pdl) {
      launch_top64_stage2<true>(
          gdim2, stream, vocab_start, static_cast<int>(M), num_splits,
          out_global_lse, out_global_max, out_draft_logit, out_gumbel_id,
          out_top64_vals, out_top64_ids, out_top64_mass);
    } else {
      launch_top64_stage2<false>(
          gdim2, stream, vocab_start, static_cast<int>(M), num_splits,
          out_global_lse, out_global_max, out_draft_logit, out_gumbel_id,
          out_top64_vals, out_top64_ids, out_top64_mass);
    }
  }

  template <bool kPdl>
  void launch_top64_stage2(
      int gdim,
      cudaStream_t stream,
      int64_t vocab_start,
      int M,
      int num_splits,
      float* out_global_lse,
      float* out_global_max,
      float* out_draft_logit,
      int64_t* out_gumbel_id,
      float* out_top64_vals,
      int64_t* out_top64_ids,
      float* out_top64_mass) {
    launch_maybe_pdl(
        tp2_dist_top64_stage2_ipc_kernel<kPdl>,
        gdim,
        128,
        stream,
        kPdl,
        local_slot0(),
        peer_slot0(),
        local_flags(),
        peer_flags(),
        local_call_epoch(),
        local_cta_done(),
        slot_stride_packs_,
        vocab_start,
        M,
        num_splits,
        static_cast<uint32_t>(rank_),
        out_global_lse,
        out_global_max,
        out_draft_logit,
        out_gumbel_id,
        out_top64_vals,
        out_top64_ids,
        out_top64_mass);
  }

  void launch_dma2_bf16_reduce(
      bool aligned,
      bool wait_exit,
      int gdim,
      int threads,
      cudaStream_t stream,
      const __nv_bfloat16* inp_ptr,
      const __nv_bfloat16* peer_buf,
      __nv_bfloat16* out_ptr,
      uint32_t full_packs,
      int tail_elems,
      int slot) {
    const uint64_t* other_rx = wait_exit ? local_dma2_rx_seq(slot ^ 1) : nullptr;
    const uint64_t* other_cons = wait_exit ? local_dma2_consumed(slot ^ 1) : nullptr;
    if (aligned) {
      if (wait_exit) {
        dma2_bf16_reduce_ack_kernel<true, true><<<gdim, threads, 0, stream>>>(
            inp_ptr, peer_buf, out_ptr, full_packs, tail_elems,
            local_dma2_rx_seq(slot), local_dma2_cta_done(slot),
            peer_dma2_consumed(slot), local_dma2_consumed(slot),
            other_rx, other_cons);
      } else {
        dma2_bf16_reduce_ack_kernel<true, false><<<gdim, threads, 0, stream>>>(
            inp_ptr, peer_buf, out_ptr, full_packs, tail_elems,
            local_dma2_rx_seq(slot), local_dma2_cta_done(slot),
            peer_dma2_consumed(slot), local_dma2_consumed(slot),
            nullptr, nullptr);
      }
    } else {
      if (wait_exit) {
        dma2_bf16_reduce_ack_kernel<false, true><<<gdim, threads, 0, stream>>>(
            inp_ptr, peer_buf, out_ptr, full_packs, tail_elems,
            local_dma2_rx_seq(slot), local_dma2_cta_done(slot),
            peer_dma2_consumed(slot), local_dma2_consumed(slot),
            other_rx, other_cons);
      } else {
        dma2_bf16_reduce_ack_kernel<false, false><<<gdim, threads, 0, stream>>>(
            inp_ptr, peer_buf, out_ptr, full_packs, tail_elems,
            local_dma2_rx_seq(slot), local_dma2_cta_done(slot),
            peer_dma2_consumed(slot), local_dma2_consumed(slot),
            nullptr, nullptr);
      }
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
  }

  void launch_dma2_bf12_pack(
      bool aligned,
      int gdim,
      int threads,
      cudaStream_t stream,
      const __nv_bfloat16* inp_ptr,
      uint8_t* pack_base,
      const Bf12ChunkLayout& lay) {
    if (aligned) {
      dma2_bf12_pack_kernel<true><<<gdim, threads, 0, stream>>>(
          inp_ptr, pack_base,
          lay.num_elems, lay.num_groups, lay.num_warp_tiles, lay.full_warp_tiles,
          lay.outlier_cap, lay.off_sm, lay.off_nib, lay.off_emax, lay.off_outliers,
          local_dma2_bf12_overflow());
    } else {
      dma2_bf12_pack_kernel<false><<<gdim, threads, 0, stream>>>(
          inp_ptr, pack_base,
          lay.num_elems, lay.num_groups, lay.num_warp_tiles, lay.full_warp_tiles,
          lay.outlier_cap, lay.off_sm, lay.off_nib, lay.off_emax, lay.off_outliers,
          local_dma2_bf12_overflow());
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
  }

  template <bool kStreamsBf16, int kS, bool kPreStaged = false>
  void launch_ar_wide_1shot_fast_s(
      bool read2,
      bool any_quant,
      bool enable_pdl,
      int pre_staged_slot,
      int gdim,
      int threads,
      cudaStream_t stream,
      const WideNormParams& p) {
    const bool use_aux = kPreStaged && (pre_staged_slot == 1);
    uint4* const l_buf = use_aux ? local_slot0_aux() : local_slot0();
    uint4* const p_buf = use_aux ? peer_slot0_aux() : peer_slot0();
    uint8_t* const l_flags = kPreStaged
        ? reinterpret_cast<uint8_t*>(
              use_aux ? local_aux_pre_staged_epoch() : local_pre_staged_epoch())
        : local_flags();
    uint8_t* const p_flags = kPreStaged ? nullptr : peer_flags();
    uint64_t* const c_epoch = use_aux ? local_aux_call_epoch() : local_call_epoch();
    uint32_t* const c_done = use_aux ? local_aux_pre_staged_cta_done() : local_cta_done();
    auto run = [&](auto kfn, bool pdl) {
      launch_maybe_pdl(
          kfn, gdim, threads, stream, pdl,
          p, l_buf, p_buf, l_flags, p_flags,
          c_epoch, c_done, slot_stride_packs_);
    };
    const int mode = (read2 ? 4 : 0) | (any_quant ? 2 : 0) | (enable_pdl ? 1 : 0);
    switch (mode) {
      case 0: run(tp2_ar_wide_norm_1shot_fast_kernel<kStreamsBf16, false, false, false, kS, kPreStaged>, false); break;
      case 1: run(tp2_ar_wide_norm_1shot_fast_kernel<kStreamsBf16, false, false, true, kS, kPreStaged>, true); break;
      case 2: run(tp2_ar_wide_norm_1shot_fast_kernel<kStreamsBf16, false, true, false, kS, kPreStaged>, false); break;
      case 3: run(tp2_ar_wide_norm_1shot_fast_kernel<kStreamsBf16, false, true, true, kS, kPreStaged>, true); break;
      case 4: run(tp2_ar_wide_norm_1shot_fast_kernel<kStreamsBf16, true, false, false, kS, kPreStaged>, false); break;
      case 5: run(tp2_ar_wide_norm_1shot_fast_kernel<kStreamsBf16, true, false, true, kS, kPreStaged>, true); break;
      case 6: run(tp2_ar_wide_norm_1shot_fast_kernel<kStreamsBf16, true, true, false, kS, kPreStaged>, false); break;
      default: run(tp2_ar_wide_norm_1shot_fast_kernel<kStreamsBf16, true, true, true, kS, kPreStaged>, true); break;
    }
  }

  void launch_ar_wide_1shot_fast(
      bool streams_bf16,
      bool read2,
      bool any_quant,
      bool enable_pdl,
      bool pre_staged_peer,
      int pre_staged_slot,
      int gdim,
      int threads,
      cudaStream_t stream,
      const WideNormParams& p) {
    if (streams_bf16) {
      if (pre_staged_peer) {
        launch_ar_wide_1shot_fast_s<true, 3, true>(
            read2, any_quant, enable_pdl, pre_staged_slot, gdim, threads, stream, p);
      } else {
        launch_ar_wide_1shot_fast_s<true, 3, false>(
            read2, any_quant, enable_pdl, 0, gdim, threads, stream, p);
      }
    } else {
      if (pre_staged_peer) {
        launch_ar_wide_1shot_fast_s<false, 4, true>(
            read2, any_quant, enable_pdl, pre_staged_slot, gdim, threads, stream, p);
      } else {
        launch_ar_wide_1shot_fast_s<false, 4, false>(
            read2, any_quant, enable_pdl, 0, gdim, threads, stream, p);
      }
    }
  }

  void launch_ar_wide_sm_general(
      bool streams_bf16,
      bool enable_pdl,
      bool pre_staged_peer,
      int pre_staged_slot,
      int gdim,
      int threads,
      size_t smem_bytes,
      cudaStream_t stream,
      const WideNormParams& p,
      uint32_t row_offset,
      uint32_t chunk_rows,
      bool is_last_chunk) {
    const bool use_aux = pre_staged_peer && (pre_staged_slot == 1);
    uint4* const l_buf = use_aux ? local_slot0_aux() : local_slot0();
    uint4* const p_buf = use_aux ? peer_slot0_aux() : peer_slot0();
    uint8_t* const l_flags = pre_staged_peer
        ? reinterpret_cast<uint8_t*>(
              use_aux ? local_aux_pre_staged_epoch() : local_pre_staged_epoch())
        : local_flags();
    uint8_t* const p_flags = pre_staged_peer ? nullptr : peer_flags();
    uint64_t* const c_epoch = use_aux ? local_aux_call_epoch() : local_call_epoch();
    uint32_t* const c_done = use_aux ? local_aux_pre_staged_cta_done() : local_cta_done();
    auto run = [&](auto kfn, bool pdl) {
      launch_maybe_pdl_smem(
          kfn, gdim, threads, smem_bytes, stream, pdl,
          p, l_buf, p_buf, l_flags, p_flags,
          c_epoch, c_done, slot_stride_packs_,
          row_offset, chunk_rows, is_last_chunk);
    };
    const int mode = (pre_staged_peer ? 4 : 0) | (streams_bf16 ? 2 : 0) | (enable_pdl ? 1 : 0);
    switch (mode) {
      case 0: run(tp2_ar_wide_norm_sm_general_kernel<false, false, false>, false); break;
      case 1: run(tp2_ar_wide_norm_sm_general_kernel<false, true, false>, true); break;
      case 2: run(tp2_ar_wide_norm_sm_general_kernel<true, false, false>, false); break;
      case 3: run(tp2_ar_wide_norm_sm_general_kernel<true, true, false>, true); break;
      case 4: run(tp2_ar_wide_norm_sm_general_kernel<false, false, true>, false); break;
      case 5: run(tp2_ar_wide_norm_sm_general_kernel<false, true, true>, true); break;
      case 6: run(tp2_ar_wide_norm_sm_general_kernel<true, false, true>, false); break;
      default: run(tp2_ar_wide_norm_sm_general_kernel<true, true, true>, true); break;
    }
  }

  template <bool kStreamsBf16, int kS, bool kBf12>
  void launch_dma2_bf12_unpack_wide_fast_s(
      bool read2,
      bool any_quant,
      bool wait_exit,
      int gdim,
      int threads,
      size_t smem_bytes,
      cudaStream_t stream,
      const WideNormParams& p,
      const uint8_t* peer_packed_base,
      uint32_t row_offset,
      uint32_t chunk_rows,
      const Bf12ChunkLayout& lay,
      bool is_last_chunk,
      int slot) {
    auto run = [&](auto kfn) {
      if (smem_bytes > 48u * 1024u) {
        cudaError_t attr_err = cudaFuncSetAttribute(
            kfn, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(smem_bytes));
        TORCH_CHECK(attr_err == cudaSuccess,
                    "cudaFuncSetAttribute(wide_fast) failed: ", cudaGetErrorString(attr_err));
      }
      const uint64_t* other_rx = wait_exit ? local_dma2_rx_seq(slot ^ 1) : nullptr;
      const uint64_t* other_cons = wait_exit ? local_dma2_consumed(slot ^ 1) : nullptr;
      kfn<<<static_cast<unsigned int>(gdim), static_cast<unsigned int>(threads), smem_bytes, stream>>>(
          p, peer_packed_base, row_offset, chunk_rows,
          lay.outlier_cap, lay.off_sm, lay.off_nib, lay.off_emax, lay.off_outliers,
          is_last_chunk, local_dma2_rx_seq(slot), local_dma2_cta_done(slot),
          peer_dma2_consumed(slot), local_dma2_consumed(slot),
          other_rx, other_cons);
    };
    const int mode = (read2 ? 4 : 0) | (any_quant ? 2 : 0) | (wait_exit ? 1 : 0);
    switch (mode) {
      case 0: run(dma2_bf12_unpack_wide_norm_fast_ack_kernel<kStreamsBf16, false, false, false, kS, kBf12>); break;
      case 1: run(dma2_bf12_unpack_wide_norm_fast_ack_kernel<kStreamsBf16, false, false, true, kS, kBf12>); break;
      case 2: run(dma2_bf12_unpack_wide_norm_fast_ack_kernel<kStreamsBf16, false, true, false, kS, kBf12>); break;
      case 3: run(dma2_bf12_unpack_wide_norm_fast_ack_kernel<kStreamsBf16, false, true, true, kS, kBf12>); break;
      case 4: run(dma2_bf12_unpack_wide_norm_fast_ack_kernel<kStreamsBf16, true, false, false, kS, kBf12>); break;
      case 5: run(dma2_bf12_unpack_wide_norm_fast_ack_kernel<kStreamsBf16, true, false, true, kS, kBf12>); break;
      case 6: run(dma2_bf12_unpack_wide_norm_fast_ack_kernel<kStreamsBf16, true, true, false, kS, kBf12>); break;
      default: run(dma2_bf12_unpack_wide_norm_fast_ack_kernel<kStreamsBf16, true, true, true, kS, kBf12>); break;
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
  }

  void launch_dma2_bf12_unpack_wide_fast(
      bool streams_bf16,
      bool read2,
      bool any_quant,
      bool wait_exit,
      bool use_bf12,
      int gdim,
      int threads,
      size_t smem_bytes,
      cudaStream_t stream,
      const WideNormParams& p,
      const uint8_t* peer_packed_base,
      uint32_t row_offset,
      uint32_t chunk_rows,
      const Bf12ChunkLayout& lay,
      bool is_last_chunk,
      int slot) {
    if (streams_bf16) {
      if (use_bf12) {
        launch_dma2_bf12_unpack_wide_fast_s<true, 3, true>(
            read2, any_quant, wait_exit, gdim, threads, smem_bytes, stream,
            p, peer_packed_base, row_offset, chunk_rows, lay, is_last_chunk, slot);
      } else {
        launch_dma2_bf12_unpack_wide_fast_s<true, 3, false>(
            read2, any_quant, wait_exit, gdim, threads, smem_bytes, stream,
            p, peer_packed_base, row_offset, chunk_rows, lay, is_last_chunk, slot);
      }
    } else {
      if (use_bf12) {
        launch_dma2_bf12_unpack_wide_fast_s<false, 4, true>(
            read2, any_quant, wait_exit, gdim, threads, smem_bytes, stream,
            p, peer_packed_base, row_offset, chunk_rows, lay, is_last_chunk, slot);
      } else {
        launch_dma2_bf12_unpack_wide_fast_s<false, 4, false>(
            read2, any_quant, wait_exit, gdim, threads, smem_bytes, stream,
            p, peer_packed_base, row_offset, chunk_rows, lay, is_last_chunk, slot);
      }
    }
  }

  void launch_dma2_bf12_unpack_wide_general(
      bool streams_bf16,
      bool wait_exit,
      bool use_bf12,
      int gdim,
      int threads,
      size_t smem_bytes,
      cudaStream_t stream,
      const WideNormParams& p,
      const uint8_t* peer_packed_base,
      uint32_t row_offset,
      uint32_t chunk_rows,
      const Bf12ChunkLayout& lay,
      bool is_last_chunk,
      int slot) {
    auto run = [&](auto kfn) {
      if (smem_bytes > 48u * 1024u) {
        cudaError_t attr_err = cudaFuncSetAttribute(
            kfn, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(smem_bytes));
        TORCH_CHECK(attr_err == cudaSuccess,
                    "cudaFuncSetAttribute(wide_general) failed: ", cudaGetErrorString(attr_err));
      }
      const uint64_t* other_rx = wait_exit ? local_dma2_rx_seq(slot ^ 1) : nullptr;
      const uint64_t* other_cons = wait_exit ? local_dma2_consumed(slot ^ 1) : nullptr;
      kfn<<<static_cast<unsigned int>(gdim), static_cast<unsigned int>(threads), smem_bytes, stream>>>(
          p, peer_packed_base, row_offset, chunk_rows,
          lay.outlier_cap, lay.off_sm, lay.off_nib, lay.off_emax, lay.off_outliers,
          is_last_chunk, local_dma2_rx_seq(slot), local_dma2_cta_done(slot),
          peer_dma2_consumed(slot), local_dma2_consumed(slot),
          other_rx, other_cons);
    };
    const int mode = (use_bf12 ? 4 : 0) | (streams_bf16 ? 2 : 0) | (wait_exit ? 1 : 0);
    switch (mode) {
      case 0: run(dma2_bf12_unpack_wide_norm_general_ack_kernel<false, false, false>); break;
      case 1: run(dma2_bf12_unpack_wide_norm_general_ack_kernel<false, true, false>); break;
      case 2: run(dma2_bf12_unpack_wide_norm_general_ack_kernel<true, false, false>); break;
      case 3: run(dma2_bf12_unpack_wide_norm_general_ack_kernel<true, true, false>); break;
      case 4: run(dma2_bf12_unpack_wide_norm_general_ack_kernel<false, false, true>); break;
      case 5: run(dma2_bf12_unpack_wide_norm_general_ack_kernel<false, true, true>); break;
      case 6: run(dma2_bf12_unpack_wide_norm_general_ack_kernel<true, false, true>); break;
      default: run(dma2_bf12_unpack_wide_norm_general_ack_kernel<true, true, true>); break;
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
  }

  void launch_dma2_bf12_unpack_rmsnorm_fast(
      bool wait_exit,
      bool use_bf12,
      int gdim,
      int threads,
      size_t smem_bytes,
      cudaStream_t stream,
      const __nv_bfloat16* inp_ptr,
      const __nv_bfloat16* w_ptr,
      __nv_bfloat16* out_ptr,
      const uint8_t* peer_packed_base,
      uint32_t row_offset,
      uint32_t chunk_rows,
      uint32_t H,
      float eps,
      const Bf12ChunkLayout& lay,
      int slot) {
    const uint64_t* other_rx = wait_exit ? local_dma2_rx_seq(slot ^ 1) : nullptr;
    const uint64_t* other_cons = wait_exit ? local_dma2_consumed(slot ^ 1) : nullptr;
    auto run = [&](auto kfn) {
      if (smem_bytes > 48u * 1024u) {
        cudaError_t attr_err = cudaFuncSetAttribute(
            kfn, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(smem_bytes));
        TORCH_CHECK(attr_err == cudaSuccess,
                    "cudaFuncSetAttribute(rmsnorm_fast) failed: ", cudaGetErrorString(attr_err));
      }
      kfn<<<static_cast<unsigned int>(gdim), static_cast<unsigned int>(threads), smem_bytes, stream>>>(
          inp_ptr, w_ptr, out_ptr, peer_packed_base, row_offset, chunk_rows, H, eps,
          lay.outlier_cap, lay.off_sm, lay.off_nib, lay.off_emax, lay.off_outliers,
          local_dma2_rx_seq(slot), local_dma2_cta_done(slot),
          peer_dma2_consumed(slot), local_dma2_consumed(slot),
          other_rx, other_cons);
    };
    const int mode = (use_bf12 ? 2 : 0) | (wait_exit ? 1 : 0);
    switch (mode) {
      case 0: run(dma2_bf12_unpack_rmsnorm_fast_ack_kernel<false, false>); break;
      case 1: run(dma2_bf12_unpack_rmsnorm_fast_ack_kernel<true, false>); break;
      case 2: run(dma2_bf12_unpack_rmsnorm_fast_ack_kernel<false, true>); break;
      default: run(dma2_bf12_unpack_rmsnorm_fast_ack_kernel<true, true>); break;
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
  }

  void launch_dma2_bf12_unpack_rmsnorm_general(
      bool wait_exit,
      bool use_bf12,
      int gdim,
      int threads,
      size_t smem_bytes,
      cudaStream_t stream,
      const __nv_bfloat16* inp_ptr,
      const __nv_bfloat16* w_ptr,
      __nv_bfloat16* out_ptr,
      const uint8_t* peer_packed_base,
      uint32_t row_offset,
      uint32_t chunk_rows,
      uint32_t H,
      float eps,
      const Bf12ChunkLayout& lay,
      int slot) {
    const uint64_t* other_rx = wait_exit ? local_dma2_rx_seq(slot ^ 1) : nullptr;
    const uint64_t* other_cons = wait_exit ? local_dma2_consumed(slot ^ 1) : nullptr;
    auto run = [&](auto kfn) {
      if (smem_bytes > 48u * 1024u) {
        cudaError_t attr_err = cudaFuncSetAttribute(
            kfn, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(smem_bytes));
        TORCH_CHECK(attr_err == cudaSuccess,
                    "cudaFuncSetAttribute(rmsnorm_general) failed: ", cudaGetErrorString(attr_err));
      }
      kfn<<<static_cast<unsigned int>(gdim), static_cast<unsigned int>(threads), smem_bytes, stream>>>(
          inp_ptr, w_ptr, out_ptr, peer_packed_base, row_offset, chunk_rows, H, eps,
          lay.outlier_cap, lay.off_sm, lay.off_nib, lay.off_emax, lay.off_outliers,
          local_dma2_rx_seq(slot), local_dma2_cta_done(slot),
          peer_dma2_consumed(slot), local_dma2_consumed(slot),
          other_rx, other_cons);
    };
    const int mode = (use_bf12 ? 2 : 0) | (wait_exit ? 1 : 0);
    switch (mode) {
      case 0: run(dma2_bf12_unpack_rmsnorm_general_ack_kernel<false, false>); break;
      case 1: run(dma2_bf12_unpack_rmsnorm_general_ack_kernel<true, false>); break;
      case 2: run(dma2_bf12_unpack_rmsnorm_general_ack_kernel<false, true>); break;
      default: run(dma2_bf12_unpack_rmsnorm_general_ack_kernel<true, true>); break;
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
  }

  void launch_dma2_bf12_unpack_reduce(
      bool aligned,
      bool wait_exit,
      int gdim,
      int threads,
      cudaStream_t stream,
      const __nv_bfloat16* inp_ptr,
      const uint8_t* peer_packed_base,
      __nv_bfloat16* out_ptr,
      const Bf12ChunkLayout& lay,
      int slot) {
    const uint64_t* other_rx = wait_exit ? local_dma2_rx_seq(slot ^ 1) : nullptr;
    const uint64_t* other_cons = wait_exit ? local_dma2_consumed(slot ^ 1) : nullptr;
    auto invoke = [&](auto kfn) {
      kfn<<<gdim, threads, 0, stream>>>(
          inp_ptr, peer_packed_base, out_ptr,
          lay.num_elems, lay.num_groups, lay.num_warp_tiles, lay.full_warp_tiles,
          lay.outlier_cap, lay.off_sm, lay.off_nib, lay.off_emax, lay.off_outliers,
          local_dma2_rx_seq(slot), local_dma2_cta_done(slot),
          peer_dma2_consumed(slot), local_dma2_consumed(slot),
          other_rx, other_cons);
    };
    if (aligned) {
      if (wait_exit) {
        invoke(dma2_bf12_unpack_reduce_ack_kernel<true, true>);
      } else {
        invoke(dma2_bf12_unpack_reduce_ack_kernel<true, false>);
      }
    } else {
      if (wait_exit) {
        invoke(dma2_bf12_unpack_reduce_ack_kernel<false, true>);
      } else {
        invoke(dma2_bf12_unpack_reduce_ack_kernel<false, false>);
      }
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
  }

  void check_connected() const {
    TORCH_CHECK(local_slab_ != nullptr, "PcieTp2Workspace has been closed");
    TORCH_CHECK(peer_slab_ != nullptr, "Peer IPC handle not opened yet");
    TORCH_CHECK(
        !poisoned_,
        "PcieTp2Workspace is poisoned after a mid-launch CUDA failure; "
        "close and recreate the workspace across both TP ranks to avoid peer deadlock");
  }

  void check_ready() const {
    check_connected();
    TORCH_CHECK(
        pending_count_ == 0,
        "Cannot invoke a synchronous collective while ", pending_count_,
        " async DMA handle(s) are in flight; call *_finish first");
  }

  void close_noexcept() {
    if (local_slab_ == nullptr && peer_slab_ == nullptr && sample_scratch_ == nullptr &&
        local_dma_pack_buf_ == nullptr && dma_stream_ == nullptr &&
        pack_stream_[0] == nullptr && pack_stream_[1] == nullptr &&
        ev_compute_to_dma_ == nullptr && ev_dma_to_compute_ == nullptr &&
        ev_pre_pack_[0] == nullptr && ev_pre_pack_[1] == nullptr &&
        ev_pack_done_[0] == nullptr && ev_pack_done_[1] == nullptr &&
        ev_pack_slot_free_[0] == nullptr && ev_pack_slot_free_[1] == nullptr &&
        ev_pack_slot_free_cap_[0] == nullptr && ev_pack_slot_free_cap_[1] == nullptr &&
        ev_dma_slot_done_[0] == nullptr && ev_dma_slot_done_[1] == nullptr) {
      return;
    }
    int prev_dev = -1;
    cudaGetDevice(&prev_dev);
    if (device_ >= 0 && prev_dev != device_) cudaSetDevice(device_);
    // Quiesce in-flight kernels on this device before releasing peer/local IPC memory.
    (void)cudaDeviceSynchronize();
    for (int i = 0; i < 2; ++i) {
      if (ev_dma_slot_done_[i] != nullptr) {
        cudaEventDestroy(ev_dma_slot_done_[i]);
        ev_dma_slot_done_[i] = nullptr;
      }
      if (ev_pack_slot_free_cap_[i] != nullptr) {
        cudaEventDestroy(ev_pack_slot_free_cap_[i]);
        ev_pack_slot_free_cap_[i] = nullptr;
      }
      if (ev_pack_slot_free_[i] != nullptr) {
        cudaEventDestroy(ev_pack_slot_free_[i]);
        ev_pack_slot_free_[i] = nullptr;
      }
      if (ev_pack_done_[i] != nullptr) {
        cudaEventDestroy(ev_pack_done_[i]);
        ev_pack_done_[i] = nullptr;
      }
      if (ev_pre_pack_[i] != nullptr) {
        cudaEventDestroy(ev_pre_pack_[i]);
        ev_pre_pack_[i] = nullptr;
      }
      if (pack_stream_[i] != nullptr) {
        cudaStreamDestroy(pack_stream_[i]);
        pack_stream_[i] = nullptr;
      }
      pack_slot_event_recorded_[i] = false;
      pack_slot_cap_recorded_[i] = false;
      pack_slot_cap_id_[i] = 0ull;
      pending_queue_[i] = PendingAsyncSlot{};
    }
    pending_head_ = 0;
    pending_count_ = 0;
    pending_slots_used_ = 0;
    poisoned_ = false;
    async_cap_stream_ = nullptr;
    async_cap_id_ = 0ull;
    async_cap_id_valid_ = false;
    if (ev_compute_to_dma_ != nullptr) {
      cudaEventDestroy(ev_compute_to_dma_);
      ev_compute_to_dma_ = nullptr;
    }
    if (ev_dma_to_compute_ != nullptr) {
      cudaEventDestroy(ev_dma_to_compute_);
      ev_dma_to_compute_ = nullptr;
    }
    if (dma_stream_ != nullptr) {
      cudaStreamDestroy(dma_stream_);
      dma_stream_ = nullptr;
    }
    if (peer_slab_ != nullptr) {
      cudaIpcCloseMemHandle(peer_slab_);
      peer_slab_ = nullptr;
    }
    if (local_dma_pack_buf_ != nullptr) {
      cudaFree(local_dma_pack_buf_);
      local_dma_pack_buf_ = nullptr;
      local_dma_pack_slot_bytes_ = 0;
    }
    if (sample_scratch_ != nullptr) {
      cudaFree(sample_scratch_);
      sample_scratch_ = nullptr;
      sample_scratch_bytes_ = 0;
    }
    if (local_slab_ != nullptr) {
      cudaFree(local_slab_);
      local_slab_ = nullptr;
    }
    if (prev_dev >= 0 && prev_dev != device_) cudaSetDevice(prev_dev);
  }

  uint4* local_slot0() const { return reinterpret_cast<uint4*>(local_slab_); }
  uint4* peer_slot0() const { return reinterpret_cast<uint4*>(peer_slab_); }
  uint32_t aux_pack_offset() const { return slot_stride_packs_ / 2u; }
  uint4* local_slot0_aux() const {
    return local_slot0() + static_cast<size_t>(aux_pack_offset());
  }
  uint4* peer_slot0_aux() const {
    return peer_slot0() + static_cast<size_t>(aux_pack_offset());
  }
  uint8_t* local_slot_bytes_ptr(int slot) const {
    return local_slab_ + static_cast<size_t>(slot & 1) * slot_bytes_;
  }
  uint8_t* peer_slot_bytes_ptr(int slot) const {
    return peer_slab_ + static_cast<size_t>(slot & 1) * slot_bytes_;
  }
  const __nv_bfloat16* local_slot_bf16(int slot) const {
    return reinterpret_cast<const __nv_bfloat16*>(local_slot_bytes_ptr(slot));
  }
  uint8_t* local_pack_slot(int slot) const {
    return local_dma_pack_buf_ + static_cast<size_t>(slot & 1) * local_dma_pack_slot_bytes_;
  }

  uint8_t* local_flags() const { return local_slab_ + 2u * slot_bytes_; }
  uint8_t* peer_flags() const { return peer_slab_ + 2u * slot_bytes_; }

  uint8_t* local_meta() const { return local_slab_ + 2u * slot_bytes_ + kReadyRegionBytes; }
  uint8_t* peer_meta() const { return peer_slab_ + 2u * slot_bytes_ + kReadyRegionBytes; }

  uint64_t* local_call_epoch() const {
    return reinterpret_cast<uint64_t*>(local_meta() + kOffCallEpoch);
  }
  uint32_t* local_cta_done() const {
    return reinterpret_cast<uint32_t*>(local_meta() + kOffCtaDone);
  }
  uint64_t* local_dma_ready_flag() const {
    return reinterpret_cast<uint64_t*>(local_meta() + kOffDmaReadyFlag);
  }
  uint64_t* peer_dma_ready_flag() const {
    return reinterpret_cast<uint64_t*>(peer_meta() + kOffDmaReadyFlag);
  }
  uint64_t* local_dma_done_flag() const {
    return reinterpret_cast<uint64_t*>(local_meta() + kOffDmaDoneFlag);
  }
  uint64_t* peer_dma_done_flag() const {
    return reinterpret_cast<uint64_t*>(peer_meta() + kOffDmaDoneFlag);
  }
  uint64_t* local_dma_ready_epoch() const {
    return reinterpret_cast<uint64_t*>(local_meta() + kOffDmaReadyEpoch);
  }
  uint64_t* local_dma_done_epoch() const {
    return reinterpret_cast<uint64_t*>(local_meta() + kOffDmaDoneEpoch);
  }
  uint64_t* local_dma2_tx_seq(int slot) const {
    return reinterpret_cast<uint64_t*>(
        local_meta() + ((slot & 1) ? kOffDma2TxSeq1 : kOffDma2TxSeq0));
  }
  uint64_t* local_dma2_rx_seq(int slot) const {
    return reinterpret_cast<uint64_t*>(
        local_meta() + ((slot & 1) ? kOffDma2RxSeq1 : kOffDma2RxSeq0));
  }
  uint64_t* local_dma2_arrived(int slot) const {
    return reinterpret_cast<uint64_t*>(
        local_meta() + ((slot & 1) ? kOffDma2Arrived1 : kOffDma2Arrived0));
  }
  uint64_t* peer_dma2_arrived(int slot) const {
    return reinterpret_cast<uint64_t*>(
        peer_meta() + ((slot & 1) ? kOffDma2Arrived1 : kOffDma2Arrived0));
  }
  uint64_t* local_dma2_consumed(int slot) const {
    return reinterpret_cast<uint64_t*>(
        local_meta() + ((slot & 1) ? kOffDma2Consumed1 : kOffDma2Consumed0));
  }
  uint64_t* peer_dma2_consumed(int slot) const {
    return reinterpret_cast<uint64_t*>(
        peer_meta() + ((slot & 1) ? kOffDma2Consumed1 : kOffDma2Consumed0));
  }
  uint64_t* local_dma2_local_sent(int slot) const {
    return reinterpret_cast<uint64_t*>(
        local_meta() + ((slot & 1) ? kOffDma2LocalSent1 : kOffDma2LocalSent0));
  }
  uint32_t* local_dma2_cta_done(int slot) const {
    return reinterpret_cast<uint32_t*>(
        local_meta() + ((slot & 1) ? kOffDma2CtaDone1 : kOffDma2CtaDone0));
  }
  uint64_t* local_dma2_seen_sm_epoch() const {
    return reinterpret_cast<uint64_t*>(local_meta() + kOffDma2SeenSmEpoch);
  }
  uint64_t* local_dma2_rendez_flag() const {
    return reinterpret_cast<uint64_t*>(local_meta() + kOffDma2RendezFlag);
  }
  uint64_t* peer_dma2_rendez_flag() const {
    return reinterpret_cast<uint64_t*>(peer_meta() + kOffDma2RendezFlag);
  }
  uint64_t* local_dma2_rendez_epoch() const {
    return reinterpret_cast<uint64_t*>(local_meta() + kOffDma2RendezEpoch);
  }
  uint64_t* local_dma2_bf12_overflow() const {
    return reinterpret_cast<uint64_t*>(local_meta() + kOffDma2Bf12Overflow);
  }
  uint64_t* local_pre_staged_epoch() const {
    return reinterpret_cast<uint64_t*>(local_meta() + kOffPreStagedEpoch);
  }
  uint64_t* peer_pre_staged_epoch() const {
    return reinterpret_cast<uint64_t*>(peer_meta() + kOffPreStagedEpoch);
  }
  uint32_t* local_pre_staged_cta_done() const {
    return reinterpret_cast<uint32_t*>(local_meta() + kOffPreStagedCtaDone);
  }
  uint64_t* local_aux_call_epoch() const {
    return reinterpret_cast<uint64_t*>(local_meta() + kOffAuxCallEpoch);
  }
  uint64_t* local_aux_pre_staged_epoch() const {
    return reinterpret_cast<uint64_t*>(local_meta() + kOffAuxPreStagedEpoch);
  }
  uint64_t* peer_aux_pre_staged_epoch() const {
    return reinterpret_cast<uint64_t*>(peer_meta() + kOffAuxPreStagedEpoch);
  }
  uint32_t* local_aux_pre_staged_cta_done() const {
    return reinterpret_cast<uint32_t*>(local_meta() + kOffAuxPreStagedCtaDone);
  }

  static constexpr int kMaxPendingAsync = 2;

  struct PendingAsyncSlot {
    uint64_t token = 0ull;
    AsyncDmaKind kind = AsyncDmaKind::kNone;
    int start_slot = 0;
    int slots_reserved = 0;
    int64_t num_chunks = 0;
    bool captured = false;
  };

  int rank_ = 0;
  int device_ = -1;
  int peer_device_ = -1;
  bool p2p_enabled_ = false;
  size_t max_optin_smem_ = 48u * 1024u;
  size_t slot_bytes_ = 0;
  uint32_t slot_stride_packs_ = 0;
  size_t total_slab_bytes_ = 0;
  uint8_t* local_slab_ = nullptr;
  uint8_t* peer_slab_ = nullptr;
  uint8_t* sample_scratch_ = nullptr;
  size_t sample_scratch_bytes_ = 0;
  uint8_t* local_dma_pack_buf_ = nullptr;
  size_t local_dma_pack_slot_bytes_ = 0;
  cudaStream_t dma_stream_ = nullptr;
  cudaStream_t pack_stream_[2] = {nullptr, nullptr};
  cudaEvent_t ev_compute_to_dma_ = nullptr;
  cudaEvent_t ev_dma_to_compute_ = nullptr;
  cudaEvent_t ev_pre_pack_[2] = {nullptr, nullptr};
  cudaEvent_t ev_pack_done_[2] = {nullptr, nullptr};
  cudaEvent_t ev_pack_slot_free_[2] = {nullptr, nullptr};
  cudaEvent_t ev_pack_slot_free_cap_[2] = {nullptr, nullptr};
  cudaEvent_t ev_dma_slot_done_[2] = {nullptr, nullptr};
  bool pack_slot_event_recorded_[2] = {false, false};
  bool pack_slot_cap_recorded_[2] = {false, false};
  unsigned long long pack_slot_cap_id_[2] = {0ull, 0ull};
  cudaStream_t async_cap_stream_ = nullptr;
  unsigned long long async_cap_id_ = 0ull;
  bool async_cap_id_valid_ = false;
  PendingAsyncSlot pending_queue_[kMaxPendingAsync];
  int pending_head_ = 0;
  int pending_count_ = 0;
  int pending_slots_used_ = 0;
  uint64_t next_async_token_ = 0ull;
  int host_dma_slot_ = 0;
  bool poisoned_ = false;
  cudaIpcMemHandle_t local_handle_{};
};

// Free-function wrappers matching the requested kernel entry names.
static std::tuple<uint64_t, uint32_t, uint64_t, uint64_t, uint64_t, uint64_t>
tp2_get_epilogue_peer_store_handles(const PcieTp2Workspace& ws, int slot = 0) {
  return ws.get_epilogue_peer_store_handles(slot);
}

static torch::Tensor tp2_bulk_all_reduce_bf16(
    PcieTp2Workspace& ws,
    const torch::Tensor& inp,
    torch::Tensor& out,
    int blocks = 0,
    int threads = 256,
    bool enable_pdl = true,
    bool pre_staged_peer = false) {
  return ws.all_reduce_bf16(inp, out, blocks, threads, enable_pdl, pre_staged_peer);
}

static torch::Tensor tp2_bulk_all_reduce_bf16_dma(
    PcieTp2Workspace& ws,
    const torch::Tensor& inp,
    torch::Tensor& out,
    int blocks = 0,
    int threads = 256) {
  return ws.all_reduce_bf16_dma(inp, out, blocks, threads);
}

static torch::Tensor tp2_bulk_all_reduce_bf16_dma_bf12(
    PcieTp2Workspace& ws,
    const torch::Tensor& inp,
    torch::Tensor& out,
    int blocks = 0,
    int threads = 256) {
  return ws.all_reduce_bf16_dma_bf12(inp, out, blocks, threads);
}

static void tp2_all_reduce_wide_write_read_rms_norm(
    PcieTp2Workspace& ws,
    const torch::Tensor& streams,
    const torch::Tensor& update,
    const c10::optional<torch::Tensor>& extra_update,
    const torch::Tensor& write_logit,
    const torch::Tensor& retention_logit,
    double max_forget,
    const torch::Tensor& read_logit1,
    const torch::Tensor& weight1,
    double eps1,
    bool store_normed1,
    bool quantize1,
    const c10::optional<torch::Tensor>& read_logit2,
    const c10::optional<torch::Tensor>& weight2,
    double eps2,
    bool store_normed2,
    bool quantize2,
    torch::Tensor& new_streams,
    const c10::optional<torch::Tensor>& out1,
    const c10::optional<torch::Tensor>& q1,
    const c10::optional<torch::Tensor>& scales1,
    const c10::optional<torch::Tensor>& out2,
    const c10::optional<torch::Tensor>& q2,
    const c10::optional<torch::Tensor>& scales2,
    bool enable_pdl = true,
    bool pre_staged_peer = false,
    int pre_staged_slot = 0) {
  ws.all_reduce_wide_write_read_rms_norm(
      streams, update, extra_update, write_logit, retention_logit, max_forget,
      read_logit1, weight1, eps1, store_normed1, quantize1,
      read_logit2, weight2, eps2, store_normed2, quantize2,
      new_streams, out1, q1, scales1, out2, q2, scales2,
      enable_pdl, pre_staged_peer, pre_staged_slot);
}

static torch::Tensor tp2_bulk_all_reduce_bf16_exp12(
    PcieTp2Workspace& ws,
    const torch::Tensor& inp,
    torch::Tensor& out,
    int blocks = 0,
    int threads = 256,
    bool enable_pdl = true) {
  return ws.all_reduce_bf16_exp12(inp, out, blocks, threads, enable_pdl);
}

static torch::Tensor tp2_bulk_all_reduce_int8(
    PcieTp2Workspace& ws,
    const torch::Tensor& inp,
    torch::Tensor& out,
    int blocks = 0,
    int threads = 256,
    bool enable_pdl = true,
    bool symmetric = true) {
  return ws.all_reduce_int8(inp, out, blocks, threads, enable_pdl, symmetric);
}

static torch::Tensor tp2_bulk_all_gather(
    PcieTp2Workspace& ws,
    const torch::Tensor& inp,
    torch::Tensor& out,
    int64_t dim = -1,
    int blocks = 0,
    int threads = 256,
    bool enable_pdl = false) {
  return ws.all_gather(inp, out, dim, blocks, threads, enable_pdl);
}

static torch::Tensor tp2_all_to_all_vocab_shards(
    PcieTp2Workspace& ws,
    const torch::Tensor& logits_shard,
    int64_t send_n0,
    int64_t send_n1,
    torch::Tensor& out_full,
    int blocks = 0,
    int threads = 256,
    bool enable_pdl = false) {
  return ws.all_to_all_vocab_shards(
      logits_shard, send_n0, send_n1, out_full, blocks, threads, enable_pdl);
}

static torch::Tensor tp2_all_gather_i32(
    PcieTp2Workspace& ws,
    const torch::Tensor& local_rows,
    torch::Tensor& out_rows,
    int64_t n0,
    int64_t n1,
    int blocks = 0,
    int threads = 256,
    bool enable_pdl = false) {
  return ws.all_gather_i32(local_rows, out_rows, n0, n1, blocks, threads, enable_pdl);
}

static torch::Tensor tp2_all_gather_i32_packed(
    PcieTp2Workspace& ws,
    const torch::Tensor& local_rows,
    torch::Tensor& out_rows,
    int64_t n0,
    int64_t n1,
    int64_t max_seqlen_k,
    int blocks = 0,
    int threads = 256,
    bool enable_pdl = false) {
  return ws.all_gather_i32_packed(
      local_rows, out_rows, n0, n1, max_seqlen_k, blocks, threads, enable_pdl);
}

static torch::Tensor tp2_ar_f32_to_bf16_rmsnorm(
    PcieTp2Workspace& ws,
    const torch::Tensor& inp,
    const torch::Tensor& norm_weight,
    torch::Tensor& out,
    double eps,
    bool enable_pdl = true,
    bool pre_staged_peer = false) {
  return ws.ar_f32_to_bf16_rmsnorm(inp, norm_weight, out, eps, enable_pdl, pre_staged_peer);
}

static torch::Tensor tp2_ar_add_rmsnorm(
    PcieTp2Workspace& ws,
    const torch::Tensor& inp,
    const torch::Tensor& norm_weight,
    torch::Tensor& out,
    double eps,
    const c10::optional<torch::Tensor>& residual_in = c10::nullopt,
    const c10::optional<torch::Tensor>& residual_out = c10::nullopt,
    bool enable_pdl = true,
    bool pre_staged_peer = false) {
  return ws.ar_add_rmsnorm(
      inp, norm_weight, out, eps, residual_in, residual_out, enable_pdl, pre_staged_peer);
}

static AsyncDmaHandle tp2_all_reduce_bf16_dma_submit(
    PcieTp2Workspace& ws,
    const torch::Tensor& inp,
    bool use_bf12 = true,
    int blocks = 0,
    int threads = 256,
    int64_t slice_offset = 0,
    int64_t slice_rows = -1) {
  return ws.all_reduce_bf16_dma_submit(inp, use_bf12, blocks, threads, slice_offset, slice_rows);
}

static torch::Tensor tp2_all_reduce_bf16_dma_finish(
    PcieTp2Workspace& ws,
    AsyncDmaHandle& handle,
    torch::Tensor& out,
    int64_t slice_offset = -1) {
  return ws.all_reduce_bf16_dma_finish(handle, out, slice_offset);
}

static AsyncDmaHandle tp2_all_reduce_wide_dma_submit(
    PcieTp2Workspace& ws,
    const torch::Tensor& update,
    bool use_bf12 = true,
    int64_t slice_offset = 0,
    int64_t slice_rows = -1) {
  return ws.all_reduce_wide_dma_submit(update, use_bf12, slice_offset, slice_rows);
}

static void tp2_all_reduce_wide_dma_finish(
    PcieTp2Workspace& ws,
    AsyncDmaHandle& handle,
    const torch::Tensor& streams,
    const c10::optional<torch::Tensor>& extra_update,
    const torch::Tensor& write_logit,
    const torch::Tensor& retention_logit,
    double max_forget,
    const torch::Tensor& read_logit1,
    const torch::Tensor& weight1,
    double eps1,
    bool store_normed1,
    bool quantize1,
    const c10::optional<torch::Tensor>& read_logit2,
    const c10::optional<torch::Tensor>& weight2,
    double eps2,
    bool store_normed2,
    bool quantize2,
    torch::Tensor& new_streams,
    const c10::optional<torch::Tensor>& out1,
    const c10::optional<torch::Tensor>& q1,
    const c10::optional<torch::Tensor>& scales1,
    const c10::optional<torch::Tensor>& out2,
    const c10::optional<torch::Tensor>& q2,
    const c10::optional<torch::Tensor>& scales2,
    int64_t slice_offset = -1) {
  ws.all_reduce_wide_dma_finish(
      handle, streams, extra_update, write_logit, retention_logit, max_forget,
      read_logit1, weight1, eps1, store_normed1, quantize1,
      read_logit2, weight2, eps2, store_normed2, quantize2,
      new_streams, out1, q1, scales1, out2, q2, scales2, slice_offset);
}

static AsyncDmaHandle tp2_all_reduce_rmsnorm_dma_submit(
    PcieTp2Workspace& ws,
    const torch::Tensor& inp,
    bool use_bf12 = true,
    int64_t slice_offset = 0,
    int64_t slice_rows = -1) {
  return ws.all_reduce_rmsnorm_dma_submit(inp, use_bf12, slice_offset, slice_rows);
}

static torch::Tensor tp2_all_reduce_rmsnorm_dma_finish(
    PcieTp2Workspace& ws,
    AsyncDmaHandle& handle,
    const torch::Tensor& norm_weight,
    torch::Tensor& out,
    double eps,
    int64_t slice_offset = -1) {
  return ws.all_reduce_rmsnorm_dma_finish(handle, norm_weight, out, eps, slice_offset);
}

static void tp2_dist_stochastic_top64_exchange(
    PcieTp2Workspace& ws,
    const torch::Tensor& logits_local,
    int64_t vocab_start,
    int64_t vocab_end,
    double scale,
    double soft_cap,
    const torch::Tensor& temperatures,
    const torch::Tensor& draft_ids,
    const torch::Tensor& seeds,
    torch::Tensor& out_global_lse,
    torch::Tensor& out_global_max,
    torch::Tensor& out_draft_logit,
    torch::Tensor& out_gumbel_id,
    torch::Tensor& out_top64_vals,
    torch::Tensor& out_top64_ids,
    torch::Tensor& out_top64_mass,
    bool enable_pdl = false) {
  ws.dist_stochastic_top64_exchange(
      logits_local,
      vocab_start,
      vocab_end,
      scale,
      soft_cap,
      temperatures,
      draft_ids,
      seeds,
      out_global_lse,
      out_global_max,
      out_draft_logit,
      out_gumbel_id,
      out_top64_vals,
      out_top64_ids,
      out_top64_mass,
      enable_pdl);
}

static bool tp2_dist_stochastic_mtp_sample(
    PcieTp2Workspace& ws,
    torch::Tensor& local_logits,
    const torch::Tensor& cu_num_logits,
    const torch::Tensor& expanded_idx,
    const torch::Tensor& positions,
    const c10::optional<torch::Tensor>& draft_sampled,
    const torch::Tensor& ss_temp,
    const torch::Tensor& ss_top_p,
    const torch::Tensor& ss_top_k,
    const torch::Tensor& ss_min_p,
    const c10::optional<torch::Tensor>& ss_seeds,
    const c10::optional<torch::Tensor>& lbs_min_lens,
    const c10::optional<torch::Tensor>& lbs_num_stops,
    const c10::optional<torch::Tensor>& lbs_stop_ids,
    int64_t max_stops,
    int64_t vocab_start,
    int64_t vocab_end,
    int64_t vocab_size,
    double scale,
    double soft_cap,
    int64_t step_counter,
    int64_t decode_width,
    bool has_drafts,
    bool all_pure_temp,
    bool all_cpu_certified,
    torch::Tensor& out_sampled_token_ids,
    torch::Tensor& out_num_sampled_raw,
    bool enable_pdl = false,
    bool all_unseeded = false,
    bool fast_delta = true) {
  return ws.dist_stochastic_mtp_sample(
      local_logits,
      cu_num_logits,
      expanded_idx,
      positions,
      draft_sampled,
      ss_temp,
      ss_top_p,
      ss_top_k,
      ss_min_p,
      ss_seeds,
      lbs_min_lens,
      lbs_num_stops,
      lbs_stop_ids,
      max_stops,
      vocab_start,
      vocab_end,
      vocab_size,
      scale,
      soft_cap,
      step_counter,
      decode_width,
      has_drafts,
      all_pure_temp,
      all_cpu_certified,
      out_sampled_token_ids,
      out_num_sampled_raw,
      enable_pdl,
      all_unseeded,
      fast_delta);
}

static void tp2_exchange_pairs_f32_i64(
    PcieTp2Workspace& ws,
    const torch::Tensor& local_vals,
    const torch::Tensor& local_idxs,
    torch::Tensor& out_peer_vals,
    torch::Tensor& out_peer_idxs,
    bool enable_pdl = false) {
  ws.exchange_pairs_f32_i64(local_vals, local_idxs, out_peer_vals, out_peer_idxs, enable_pdl);
}

static void tp2_argmax_reduce_f32_i64(
    PcieTp2Workspace& ws,
    const torch::Tensor& local_vals,
    const torch::Tensor& local_idxs,
    torch::Tensor& out_best_vals,
    torch::Tensor& out_best_idxs,
    bool enable_pdl = false) {
  ws.argmax_reduce_f32_i64(local_vals, local_idxs, out_best_vals, out_best_idxs, enable_pdl);
}

}  // namespace flan_pcie_tp2

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.doc() = "SM120 TP=2 PCIe Gen5 Bidirectional Double-Buffered IPC Bulk Collectives";

  m.def(
      "enable_peer_access",
      &flan_pcie_tp2::enable_peer_access,
      "Idempotently enable CUDA P2P access from current device to peer_device",
      py::arg("peer_device"));

  m.def(
      "has_zero_fallback_top_p",
      []() { return true; },
      "Returns True when zero-fallback exact distributed top_p/min_p/top_k is compiled in");

  m.def(
      "resolve_ar_blocks",
      &flan_pcie_tp2::resolve_ar_blocks,
      "Resolve effective AllReduce CTA block count for total_bytes under current env vars",
      py::arg("total_bytes"),
      py::arg("total_items") = 0,
      py::arg("user_blocks") = 0);

  m.def(
      "apply_local_min_tokens_inplace",
      &flan_pcie_tp2::apply_local_min_tokens_inplace,
      "1-launch in-place local-shard min_tokens stop-token -inf masking (BF16 or FP32)",
      py::arg("local_logits"),
      py::arg("positions"),
      py::arg("expanded_idx"),
      py::arg("min_lens"),
      py::arg("num_stops"),
      py::arg("stop_ids"),
      py::arg("vocab_start"),
      py::arg("vocab_end"),
      py::arg("max_stops"));

  m.def(
      "apply_local_grammar_bitmask_inplace",
      &flan_pcie_tp2::apply_local_grammar_bitmask_inplace,
      "1-launch in-place local-shard grammar bitmask -inf masking (BF16 or FP32)",
      py::arg("local_logits"),
      py::arg("logits_indices"),
      py::arg("cu_num_logits"),
      py::arg("bitmask"),
      py::arg("mask_stride"),
      py::arg("word_offset"),
      py::arg("effective_local_vocab"));

  py::class_<flan_pcie_tp2::AsyncDmaHandle>(m, "AsyncDmaHandle")
      .def_property_readonly("kind", &flan_pcie_tp2::AsyncDmaHandle::kind_int)
      .def_readonly("use_bf12", &flan_pcie_tp2::AsyncDmaHandle::use_bf12)
      .def_readonly("num_chunks", &flan_pcie_tp2::AsyncDmaHandle::num_chunks)
      .def_readonly("prefetched_chunks", &flan_pcie_tp2::AsyncDmaHandle::prefetched_chunks)
      .def_readonly("start_slot", &flan_pcie_tp2::AsyncDmaHandle::start_slot)
      .def_readonly("slots_reserved", &flan_pcie_tp2::AsyncDmaHandle::slots_reserved)
      .def_readonly("slice_offset", &flan_pcie_tp2::AsyncDmaHandle::slice_offset)
      .def_readonly("slice_rows", &flan_pcie_tp2::AsyncDmaHandle::slice_rows)
      .def_readonly("token", &flan_pcie_tp2::AsyncDmaHandle::token)
      .def_readonly("consumed", &flan_pcie_tp2::AsyncDmaHandle::consumed)
      .def_readonly("captured", &flan_pcie_tp2::AsyncDmaHandle::captured);

  py::class_<flan_pcie_tp2::PcieTp2Workspace>(m, "PcieTp2Workspace")
      .def(
          py::init<int, int, int64_t>(),
          py::arg("rank"),
          py::arg("peer_device"),
          py::arg("slot_bytes") = static_cast<int64_t>(flan_pcie_tp2::kDefaultSlotBytes))
      .def("get_ipc_handle", &flan_pcie_tp2::PcieTp2Workspace::get_ipc_handle)
      .def("open_peer_handle", &flan_pcie_tp2::PcieTp2Workspace::open_peer_handle,
           py::arg("handle_bytes"),
           py::arg("peer_slot_bytes") = 0)
      .def("close", &flan_pcie_tp2::PcieTp2Workspace::close)
      .def("reset_epoch", &flan_pcie_tp2::PcieTp2Workspace::reset_epoch)
      .def("bf12_overflow_count", &flan_pcie_tp2::PcieTp2Workspace::bf12_overflow_count)
      .def("reset_bf12_overflow_count", &flan_pcie_tp2::PcieTp2Workspace::reset_bf12_overflow_count)
      .def_property_readonly("rank", &flan_pcie_tp2::PcieTp2Workspace::rank)
      .def_property_readonly("device", &flan_pcie_tp2::PcieTp2Workspace::device)
      .def_property_readonly("peer_device", &flan_pcie_tp2::PcieTp2Workspace::peer_device)
      .def_property_readonly("slot_bytes", &flan_pcie_tp2::PcieTp2Workspace::slot_bytes)
      .def_property_readonly("total_slab_bytes", &flan_pcie_tp2::PcieTp2Workspace::total_slab_bytes)
      .def_property_readonly("is_connected", &flan_pcie_tp2::PcieTp2Workspace::is_connected)
      .def_property_readonly("is_poisoned", &flan_pcie_tp2::PcieTp2Workspace::is_poisoned)
      .def_property_readonly("max_optin_smem", &flan_pcie_tp2::PcieTp2Workspace::max_optin_smem)
      .def("has_zero_fallback_top_p", &flan_pcie_tp2::PcieTp2Workspace::has_zero_fallback_top_p)
      .def_property_readonly("local_slab_ptr", &flan_pcie_tp2::PcieTp2Workspace::local_slab_ptr)
      .def_property_readonly("peer_slab_ptr", &flan_pcie_tp2::PcieTp2Workspace::peer_slab_ptr)
      .def(
          "get_epilogue_peer_store_handles",
          &flan_pcie_tp2::PcieTp2Workspace::get_epilogue_peer_store_handles,
          py::arg("slot") = 0,
          "Return immutable raw device pointer tuple "
          "(peer_buf_u64, slot_stride_packs_u32, peer_epoch_u64, local_epoch_u64, "
          "cta_done_u64, my_epoch_u64) for fused producer-epilogue direct peer store "
          "(slot=0: main half, slot=1: aux +slot_bytes/2 region)")
      .def("has_pending_async", &flan_pcie_tp2::PcieTp2Workspace::has_pending_async)
      .def("pending_async_count", &flan_pcie_tp2::PcieTp2Workspace::pending_async_count)
      .def("pending_async_slots", &flan_pcie_tp2::PcieTp2Workspace::pending_async_slots)
      .def("free_async_slots", &flan_pcie_tp2::PcieTp2Workspace::free_async_slots)
      .def("max_pending_async", &flan_pcie_tp2::PcieTp2Workspace::max_pending_async)
      .def("bf12_pipe_cap_bytes", &flan_pcie_tp2::PcieTp2Workspace::bf12_pipe_cap_bytes,
           py::arg("numel"))
      .def("can_submit_async_bf16", &flan_pcie_tp2::PcieTp2Workspace::can_submit_async_bf16,
           py::arg("numel"),
           py::arg("use_bf12") = true)
      .def("can_submit_async_wide", &flan_pcie_tp2::PcieTp2Workspace::can_submit_async_wide,
           py::arg("M"),
           py::arg("H"),
           py::arg("use_bf12") = true)
      .def(
          "all_reduce_bf16",
          &flan_pcie_tp2::PcieTp2Workspace::all_reduce_bf16,
          py::arg("inp"),
          py::arg("out"),
          py::arg("blocks") = 0,
          py::arg("threads") = 256,
          py::arg("enable_pdl") = true,
          py::arg("pre_staged_peer") = false)
      .def(
          "all_reduce_bf16_exp12",
          &flan_pcie_tp2::PcieTp2Workspace::all_reduce_bf16_exp12,
          py::arg("inp"),
          py::arg("out"),
          py::arg("blocks") = 0,
          py::arg("threads") = 256,
          py::arg("enable_pdl") = true)
      .def(
          "all_reduce_bf16_dma",
          &flan_pcie_tp2::PcieTp2Workspace::all_reduce_bf16_dma,
          py::arg("inp"),
          py::arg("out"),
          py::arg("blocks") = 0,
          py::arg("threads") = 256)
      .def(
          "all_reduce_bf16_dma_bf12",
          &flan_pcie_tp2::PcieTp2Workspace::all_reduce_bf16_dma_bf12,
          py::arg("inp"),
          py::arg("out"),
          py::arg("blocks") = 0,
          py::arg("threads") = 256)
      .def(
          "all_reduce_bf16_dma_submit",
          &flan_pcie_tp2::PcieTp2Workspace::all_reduce_bf16_dma_submit,
          py::arg("inp"),
          py::arg("use_bf12") = true,
          py::arg("blocks") = 0,
          py::arg("threads") = 256,
          py::arg("slice_offset") = 0,
          py::arg("slice_rows") = -1)
      .def(
          "all_reduce_bf16_dma_finish",
          &flan_pcie_tp2::PcieTp2Workspace::all_reduce_bf16_dma_finish,
          py::arg("handle"),
          py::arg("out"),
          py::arg("slice_offset") = -1)
      .def(
          "all_reduce_wide_dma_submit",
          &flan_pcie_tp2::PcieTp2Workspace::all_reduce_wide_dma_submit,
          py::arg("update"),
          py::arg("use_bf12") = true,
          py::arg("slice_offset") = 0,
          py::arg("slice_rows") = -1)
      .def(
          "all_reduce_wide_dma_finish",
          &flan_pcie_tp2::PcieTp2Workspace::all_reduce_wide_dma_finish,
          py::arg("handle"),
          py::arg("streams"),
          py::arg("extra_update"),
          py::arg("write_logit"),
          py::arg("retention_logit"),
          py::arg("max_forget"),
          py::arg("read_logit1"),
          py::arg("weight1"),
          py::arg("eps1"),
          py::arg("store_normed1"),
          py::arg("quantize1"),
          py::arg("read_logit2"),
          py::arg("weight2"),
          py::arg("eps2"),
          py::arg("store_normed2"),
          py::arg("quantize2"),
          py::arg("new_streams"),
          py::arg("out1"),
          py::arg("q1"),
          py::arg("scales1"),
          py::arg("out2"),
          py::arg("q2"),
          py::arg("scales2"),
          py::arg("slice_offset") = -1)
      .def(
          "all_reduce_rmsnorm_dma_submit",
          &flan_pcie_tp2::PcieTp2Workspace::all_reduce_rmsnorm_dma_submit,
          py::arg("inp"),
          py::arg("use_bf12") = true,
          py::arg("slice_offset") = 0,
          py::arg("slice_rows") = -1)
      .def(
          "all_reduce_rmsnorm_dma_finish",
          &flan_pcie_tp2::PcieTp2Workspace::all_reduce_rmsnorm_dma_finish,
          py::arg("handle"),
          py::arg("norm_weight"),
          py::arg("out"),
          py::arg("eps"),
          py::arg("slice_offset") = -1)
      .def(
          "ar_f32_to_bf16_rmsnorm",
          &flan_pcie_tp2::PcieTp2Workspace::ar_f32_to_bf16_rmsnorm,
          py::arg("inp"),
          py::arg("norm_weight"),
          py::arg("out"),
          py::arg("eps"),
          py::arg("enable_pdl") = true,
          py::arg("pre_staged_peer") = false)
      .def(
          "ar_add_rmsnorm",
          &flan_pcie_tp2::PcieTp2Workspace::ar_add_rmsnorm,
          py::arg("inp"),
          py::arg("norm_weight"),
          py::arg("out"),
          py::arg("eps"),
          py::arg("residual_in") = c10::nullopt,
          py::arg("residual_out") = c10::nullopt,
          py::arg("enable_pdl") = true,
          py::arg("pre_staged_peer") = false)
      .def(
          "tp2_ar_f32_to_bf16_rmsnorm",
          &flan_pcie_tp2::PcieTp2Workspace::ar_f32_to_bf16_rmsnorm,
          py::arg("inp"),
          py::arg("norm_weight"),
          py::arg("out"),
          py::arg("eps"),
          py::arg("enable_pdl") = true,
          py::arg("pre_staged_peer") = false)
      .def(
          "tp2_ar_routed_f32_bf16_rmsnorm",
          &flan_pcie_tp2::PcieTp2Workspace::ar_f32_to_bf16_rmsnorm,
          py::arg("inp"),
          py::arg("norm_weight"),
          py::arg("out"),
          py::arg("eps"),
          py::arg("enable_pdl") = true,
          py::arg("pre_staged_peer") = false)
      .def(
          "all_reduce_wide_write_read_rms_norm",
          &flan_pcie_tp2::PcieTp2Workspace::all_reduce_wide_write_read_rms_norm,
          py::arg("streams"),
          py::arg("update"),
          py::arg("extra_update"),
          py::arg("write_logit"),
          py::arg("retention_logit"),
          py::arg("max_forget"),
          py::arg("read_logit1"),
          py::arg("weight1"),
          py::arg("eps1"),
          py::arg("store_normed1"),
          py::arg("quantize1"),
          py::arg("read_logit2"),
          py::arg("weight2"),
          py::arg("eps2"),
          py::arg("store_normed2"),
          py::arg("quantize2"),
          py::arg("new_streams"),
          py::arg("out1"),
          py::arg("q1"),
          py::arg("scales1"),
          py::arg("out2"),
          py::arg("q2"),
          py::arg("scales2"),
          py::arg("enable_pdl") = true,
          py::arg("pre_staged_peer") = false,
          py::arg("pre_staged_slot") = 0)
      .def(
          "all_reduce_int8",
          &flan_pcie_tp2::PcieTp2Workspace::all_reduce_int8,
          py::arg("inp"),
          py::arg("out"),
          py::arg("blocks") = 0,
          py::arg("threads") = 256,
          py::arg("enable_pdl") = true,
          py::arg("symmetric") = true)
      .def(
          "bulk_all_reduce_int8",
          &flan_pcie_tp2::PcieTp2Workspace::all_reduce_int8,
          py::arg("inp"),
          py::arg("out"),
          py::arg("blocks") = 0,
          py::arg("threads") = 256,
          py::arg("enable_pdl") = true,
          py::arg("symmetric") = true)
      .def(
          "all_gather",
          &flan_pcie_tp2::PcieTp2Workspace::all_gather,
          py::arg("inp"),
          py::arg("out"),
          py::arg("dim") = -1,
          py::arg("blocks") = 0,
          py::arg("threads") = 256,
          py::arg("enable_pdl") = false)
      .def(
          "all_to_all_vocab_shards",
          &flan_pcie_tp2::PcieTp2Workspace::all_to_all_vocab_shards,
          py::arg("logits_shard"),
          py::arg("send_n0"),
          py::arg("send_n1"),
          py::arg("out_full"),
          py::arg("blocks") = 0,
          py::arg("threads") = 256,
          py::arg("enable_pdl") = false)
      .def(
          "all_gather_i32",
          &flan_pcie_tp2::PcieTp2Workspace::all_gather_i32,
          py::arg("local_rows"),
          py::arg("out_rows"),
          py::arg("n0"),
          py::arg("n1"),
          py::arg("blocks") = 0,
          py::arg("threads") = 256,
          py::arg("enable_pdl") = false)
      .def(
          "all_gather_i32_packed",
          &flan_pcie_tp2::PcieTp2Workspace::all_gather_i32_packed,
          py::arg("local_rows"),
          py::arg("out_rows"),
          py::arg("n0"),
          py::arg("n1"),
          py::arg("max_seqlen_k"),
          py::arg("blocks") = 0,
          py::arg("threads") = 256,
          py::arg("enable_pdl") = false)
      .def(
          "tp2_all_gather_i32_packed",
          &flan_pcie_tp2::PcieTp2Workspace::all_gather_i32_packed,
          py::arg("local_rows"),
          py::arg("out_rows"),
          py::arg("n0"),
          py::arg("n1"),
          py::arg("max_seqlen_k"),
          py::arg("blocks") = 0,
          py::arg("threads") = 256,
          py::arg("enable_pdl") = false)
      .def(
          "dist_stochastic_top64_exchange",
          &flan_pcie_tp2::PcieTp2Workspace::dist_stochastic_top64_exchange,
          py::arg("logits_local"),
          py::arg("vocab_start"),
          py::arg("vocab_end"),
          py::arg("scale"),
          py::arg("soft_cap"),
          py::arg("temperatures"),
          py::arg("draft_ids"),
          py::arg("seeds"),
          py::arg("out_global_lse"),
          py::arg("out_global_max"),
          py::arg("out_draft_logit"),
          py::arg("out_gumbel_id"),
          py::arg("out_top64_vals"),
          py::arg("out_top64_ids"),
          py::arg("out_top64_mass"),
          py::arg("enable_pdl") = false)
      .def(
          "dist_stochastic_mtp_sample",
          &flan_pcie_tp2::PcieTp2Workspace::dist_stochastic_mtp_sample,
          py::arg("local_logits"),
          py::arg("cu_num_logits"),
          py::arg("expanded_idx"),
          py::arg("positions"),
          py::arg("draft_sampled"),
          py::arg("ss_temp"),
          py::arg("ss_top_p"),
          py::arg("ss_top_k"),
          py::arg("ss_min_p"),
          py::arg("ss_seeds"),
          py::arg("lbs_min_lens"),
          py::arg("lbs_num_stops"),
          py::arg("lbs_stop_ids"),
          py::arg("max_stops"),
          py::arg("vocab_start"),
          py::arg("vocab_end"),
          py::arg("vocab_size"),
          py::arg("scale"),
          py::arg("soft_cap"),
          py::arg("step_counter"),
          py::arg("decode_width"),
          py::arg("has_drafts"),
          py::arg("all_pure_temp"),
          py::arg("all_cpu_certified"),
          py::arg("out_sampled_token_ids"),
          py::arg("out_num_sampled_raw"),
          py::arg("enable_pdl") = false,
          py::arg("all_unseeded") = false,
          py::arg("fast_delta") = true)
      .def(
          "exchange_pairs_f32_i64",
          &flan_pcie_tp2::PcieTp2Workspace::exchange_pairs_f32_i64,
          py::arg("local_vals"),
          py::arg("local_idxs"),
          py::arg("out_peer_vals"),
          py::arg("out_peer_idxs"),
          py::arg("enable_pdl") = false)
      .def(
          "argmax_reduce_f32_i64",
          &flan_pcie_tp2::PcieTp2Workspace::argmax_reduce_f32_i64,
          py::arg("local_vals"),
          py::arg("local_idxs"),
          py::arg("out_best_vals"),
          py::arg("out_best_idxs"),
          py::arg("enable_pdl") = false)
      .def(
          "dma_all_reduce_bf16",
          &flan_pcie_tp2::PcieTp2Workspace::dma_all_reduce_bf16,
          py::arg("inp"),
          py::arg("out"))
      .def(
          "dma_all_gather",
          &flan_pcie_tp2::PcieTp2Workspace::dma_all_gather,
          py::arg("inp"),
          py::arg("out"),
          py::arg("dim") = -1);

  m.def(
      "tp2_get_epilogue_peer_store_handles",
      &flan_pcie_tp2::tp2_get_epilogue_peer_store_handles,
      py::arg("ws"),
      py::arg("slot") = 0);
  m.def(
      "tp2_bulk_all_reduce_bf16",
      &flan_pcie_tp2::tp2_bulk_all_reduce_bf16,
      py::arg("ws"),
      py::arg("inp"),
      py::arg("out"),
      py::arg("blocks") = 0,
      py::arg("threads") = 256,
      py::arg("enable_pdl") = true,
      py::arg("pre_staged_peer") = false);
  m.def(
      "tp2_bulk_all_reduce_bf16_exp12",
      &flan_pcie_tp2::tp2_bulk_all_reduce_bf16_exp12,
      py::arg("ws"),
      py::arg("inp"),
      py::arg("out"),
      py::arg("blocks") = 0,
      py::arg("threads") = 256,
      py::arg("enable_pdl") = true);
  m.def(
      "tp2_bulk_all_reduce_bf16_dma",
      &flan_pcie_tp2::tp2_bulk_all_reduce_bf16_dma,
      py::arg("ws"),
      py::arg("inp"),
      py::arg("out"),
      py::arg("blocks") = 0,
      py::arg("threads") = 256);
  m.def(
      "tp2_bulk_all_reduce_bf16_dma_bf12",
      &flan_pcie_tp2::tp2_bulk_all_reduce_bf16_dma_bf12,
      py::arg("ws"),
      py::arg("inp"),
      py::arg("out"),
      py::arg("blocks") = 0,
      py::arg("threads") = 256);
  m.def(
      "tp2_all_reduce_wide_write_read_rms_norm",
      &flan_pcie_tp2::tp2_all_reduce_wide_write_read_rms_norm,
      py::arg("ws"),
      py::arg("streams"),
      py::arg("update"),
      py::arg("extra_update"),
      py::arg("write_logit"),
      py::arg("retention_logit"),
      py::arg("max_forget"),
      py::arg("read_logit1"),
      py::arg("weight1"),
      py::arg("eps1"),
      py::arg("store_normed1"),
      py::arg("quantize1"),
      py::arg("read_logit2"),
      py::arg("weight2"),
      py::arg("eps2"),
      py::arg("store_normed2"),
      py::arg("quantize2"),
      py::arg("new_streams"),
      py::arg("out1"),
      py::arg("q1"),
      py::arg("scales1"),
      py::arg("out2"),
      py::arg("q2"),
      py::arg("scales2"),
      py::arg("enable_pdl") = true,
      py::arg("pre_staged_peer") = false,
      py::arg("pre_staged_slot") = 0);
  m.def(
      "tp2_bulk_all_reduce_int8",
      &flan_pcie_tp2::tp2_bulk_all_reduce_int8,
      py::arg("ws"),
      py::arg("inp"),
      py::arg("out"),
      py::arg("blocks") = 0,
      py::arg("threads") = 256,
      py::arg("enable_pdl") = true,
      py::arg("symmetric") = true);
  m.def(
      "bulk_all_reduce_int8",
      &flan_pcie_tp2::tp2_bulk_all_reduce_int8,
      py::arg("ws"),
      py::arg("inp"),
      py::arg("out"),
      py::arg("blocks") = 0,
      py::arg("threads") = 256,
      py::arg("enable_pdl") = true,
      py::arg("symmetric") = true);
  m.def(
      "tp2_bulk_all_gather",
      &flan_pcie_tp2::tp2_bulk_all_gather,
      py::arg("ws"),
      py::arg("inp"),
      py::arg("out"),
      py::arg("dim") = -1,
      py::arg("blocks") = 0,
      py::arg("threads") = 256,
      py::arg("enable_pdl") = false);
  m.def(
      "tp2_all_to_all_vocab_shards",
      &flan_pcie_tp2::tp2_all_to_all_vocab_shards,
      py::arg("ws"),
      py::arg("logits_shard"),
      py::arg("send_n0"),
      py::arg("send_n1"),
      py::arg("out_full"),
      py::arg("blocks") = 0,
      py::arg("threads") = 256,
      py::arg("enable_pdl") = false);
  m.def(
      "tp2_all_gather_i32",
      &flan_pcie_tp2::tp2_all_gather_i32,
      py::arg("ws"),
      py::arg("local_rows"),
      py::arg("out_rows"),
      py::arg("n0"),
      py::arg("n1"),
      py::arg("blocks") = 0,
      py::arg("threads") = 256,
      py::arg("enable_pdl") = false);
  m.def(
      "tp2_all_gather_i32_packed",
      &flan_pcie_tp2::tp2_all_gather_i32_packed,
      py::arg("ws"),
      py::arg("local_rows"),
      py::arg("out_rows"),
      py::arg("n0"),
      py::arg("n1"),
      py::arg("max_seqlen_k"),
      py::arg("blocks") = 0,
      py::arg("threads") = 256,
      py::arg("enable_pdl") = false);
  m.def(
      "tp2_ar_f32_to_bf16_rmsnorm",
      &flan_pcie_tp2::tp2_ar_f32_to_bf16_rmsnorm,
      py::arg("ws"),
      py::arg("inp"),
      py::arg("norm_weight"),
      py::arg("out"),
      py::arg("eps"),
      py::arg("enable_pdl") = true,
      py::arg("pre_staged_peer") = false);
  m.def(
      "tp2_ar_routed_f32_bf16_rmsnorm",
      &flan_pcie_tp2::tp2_ar_f32_to_bf16_rmsnorm,
      py::arg("ws"),
      py::arg("inp"),
      py::arg("norm_weight"),
      py::arg("out"),
      py::arg("eps"),
      py::arg("enable_pdl") = true,
      py::arg("pre_staged_peer") = false);
  m.def(
      "tp2_ar_add_rmsnorm",
      &flan_pcie_tp2::tp2_ar_add_rmsnorm,
      py::arg("ws"),
      py::arg("inp"),
      py::arg("norm_weight"),
      py::arg("out"),
      py::arg("eps"),
      py::arg("residual_in") = c10::nullopt,
      py::arg("residual_out") = c10::nullopt,
      py::arg("enable_pdl") = true,
      py::arg("pre_staged_peer") = false);
  m.def(
      "tp2_all_reduce_bf16_dma_submit",
      &flan_pcie_tp2::tp2_all_reduce_bf16_dma_submit,
      py::arg("ws"),
      py::arg("inp"),
      py::arg("use_bf12") = true,
      py::arg("blocks") = 0,
      py::arg("threads") = 256,
      py::arg("slice_offset") = 0,
      py::arg("slice_rows") = -1);
  m.def(
      "tp2_all_reduce_bf16_dma_finish",
      &flan_pcie_tp2::tp2_all_reduce_bf16_dma_finish,
      py::arg("ws"),
      py::arg("handle"),
      py::arg("out"),
      py::arg("slice_offset") = -1);
  m.def(
      "tp2_all_reduce_wide_dma_submit",
      &flan_pcie_tp2::tp2_all_reduce_wide_dma_submit,
      py::arg("ws"),
      py::arg("update"),
      py::arg("use_bf12") = true,
      py::arg("slice_offset") = 0,
      py::arg("slice_rows") = -1);
  m.def(
      "tp2_all_reduce_wide_dma_finish",
      &flan_pcie_tp2::tp2_all_reduce_wide_dma_finish,
      py::arg("ws"),
      py::arg("handle"),
      py::arg("streams"),
      py::arg("extra_update"),
      py::arg("write_logit"),
      py::arg("retention_logit"),
      py::arg("max_forget"),
      py::arg("read_logit1"),
      py::arg("weight1"),
      py::arg("eps1"),
      py::arg("store_normed1"),
      py::arg("quantize1"),
      py::arg("read_logit2"),
      py::arg("weight2"),
      py::arg("eps2"),
      py::arg("store_normed2"),
      py::arg("quantize2"),
      py::arg("new_streams"),
      py::arg("out1"),
      py::arg("q1"),
      py::arg("scales1"),
      py::arg("out2"),
      py::arg("q2"),
      py::arg("scales2"),
      py::arg("slice_offset") = -1);
  m.def(
      "tp2_all_reduce_rmsnorm_dma_submit",
      &flan_pcie_tp2::tp2_all_reduce_rmsnorm_dma_submit,
      py::arg("ws"),
      py::arg("inp"),
      py::arg("use_bf12") = true,
      py::arg("slice_offset") = 0,
      py::arg("slice_rows") = -1);
  m.def(
      "tp2_all_reduce_rmsnorm_dma_finish",
      &flan_pcie_tp2::tp2_all_reduce_rmsnorm_dma_finish,
      py::arg("ws"),
      py::arg("handle"),
      py::arg("norm_weight"),
      py::arg("out"),
      py::arg("eps"),
      py::arg("slice_offset") = -1);
  m.def(
      "tp2_dist_stochastic_top64_exchange",
      &flan_pcie_tp2::tp2_dist_stochastic_top64_exchange,
      py::arg("ws"),
      py::arg("logits_local"),
      py::arg("vocab_start"),
      py::arg("vocab_end"),
      py::arg("scale"),
      py::arg("soft_cap"),
      py::arg("temperatures"),
      py::arg("draft_ids"),
      py::arg("seeds"),
      py::arg("out_global_lse"),
      py::arg("out_global_max"),
      py::arg("out_draft_logit"),
      py::arg("out_gumbel_id"),
      py::arg("out_top64_vals"),
      py::arg("out_top64_ids"),
      py::arg("out_top64_mass"),
      py::arg("enable_pdl") = false);
  m.def(
      "tp2_dist_stochastic_mtp_sample",
      &flan_pcie_tp2::tp2_dist_stochastic_mtp_sample,
      py::arg("ws"),
      py::arg("local_logits"),
      py::arg("cu_num_logits"),
      py::arg("expanded_idx"),
      py::arg("positions"),
      py::arg("draft_sampled"),
      py::arg("ss_temp"),
      py::arg("ss_top_p"),
      py::arg("ss_top_k"),
      py::arg("ss_min_p"),
      py::arg("ss_seeds"),
      py::arg("lbs_min_lens"),
      py::arg("lbs_num_stops"),
      py::arg("lbs_stop_ids"),
      py::arg("max_stops"),
      py::arg("vocab_start"),
      py::arg("vocab_end"),
      py::arg("vocab_size"),
      py::arg("scale"),
      py::arg("soft_cap"),
      py::arg("step_counter"),
      py::arg("decode_width"),
      py::arg("has_drafts"),
      py::arg("all_pure_temp"),
      py::arg("all_cpu_certified"),
      py::arg("out_sampled_token_ids"),
      py::arg("out_num_sampled_raw"),
      py::arg("enable_pdl") = false,
      py::arg("all_unseeded") = false,
      py::arg("fast_delta") = true);
  m.def(
      "tp2_exchange_pairs_f32_i64",
      &flan_pcie_tp2::tp2_exchange_pairs_f32_i64,
      py::arg("ws"),
      py::arg("local_vals"),
      py::arg("local_idxs"),
      py::arg("out_peer_vals"),
      py::arg("out_peer_idxs"),
      py::arg("enable_pdl") = false);
  m.def(
      "tp2_argmax_reduce_f32_i64",
      &flan_pcie_tp2::tp2_argmax_reduce_f32_i64,
      py::arg("ws"),
      py::arg("local_vals"),
      py::arg("local_idxs"),
      py::arg("out_best_vals"),
      py::arg("out_best_idxs"),
      py::arg("enable_pdl") = false);
}
