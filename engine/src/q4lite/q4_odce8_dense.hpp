// src/q4lite/q4_odce8_dense.hpp - Dense ODCE8 / S_K / F16 GEMV & GEMM launchers for .strata v2.
// Kept separate from q4_moe.hpp so existing v1.1 Qwen4 objects remain completely untouched.
#pragma once

#include <cuda_runtime.h>

#include <cstdint>

#include "ling32_kernels.hpp"

namespace strata::q4lite::gpu {

// Idempotent per-device initialization of E8P12 codebook, QTIP Gaussian LUT, and QTIP-2.5 pair-LUT.
bool dense_odce8_init(int device);

// Dense GEMV/GEMM with Q8_1 (64-wide) activations: codes 4 (S4_K), 8 (S8_K), 11 (E8P12), 12 (QTIP25), 13 (QTIP30).
// W: [rows, K] row-major superblocks (K % 256 == 0).  x_q8: [N, K/64] Q8Blk.  out: [N, out_stride].
// Automatically dispatches RDNA3/RDNA4 INT8 WMMA or LDS-tiled NT=16 dp4a for N >= 16 (STRATA_V2_DENSE_WMMA=0 disables WMMA).
void odce8_dense_gemv_q8(const uint8_t* W, int code, int rows, int K,
                         const strata::ling32::gpu::Q8Blk* x_q8, int N,
                         float* out, int out_stride, bool accumulate, cudaStream_t s);

// Planar Q8 Dense GEMV/GEMM (x_q: [N, K] int8, x_sc: [N, K/64] float32): 128-bit uint4 coalesced loads.
void odce8_dense_gemv_q8_planar(const uint8_t* W, int code, int rows, int K,
                                const int8_t* x_q, const float* x_sc, int N,
                                float* out, int out_stride, bool accumulate, cudaStream_t s);

// Runtime override for unit tests (`-1` auto/env, `0` force non-WMMA, `1` force WMMA when supported).
void odce8_dense_set_wmma_override(int mode);
bool odce8_dense_wmma_available(int device);

// Hardware auto-detection + persistent disk auto-tune cache (%LOCALAPPDATA%\OctaQuanta\cache or $XDG_CACHE_HOME/octaquanta).
// Runs a fast (~0.2-0.5s) micro-benchmark once per (GPU, CU count, active codecs, H, I) on cache miss; loads in <1 ms on hit.
// Controlled by STRATA_V2_AUTOTUNE=auto|0|force and OCTAQUANTA_CACHE_DIR.
void odce8_dense_autotune_or_load(int device, uint32_t code_mask, int H, int I, cudaStream_t s);

// Dense GEMV/GEMM with float32 activations: codes 4 (S4_K), 8 (S8_K), 11 (E8P12), 12 (QTIP25), 13 (QTIP30).
// W: [rows, K] row-major superblocks (K % 256 == 0).  x: [N, K] float32.  out: [N, out_stride].
void odce8_dense_gemv_f32(const uint8_t* W, int code, int rows, int K,
                          const float* x, int N,
                          float* out, int out_stride, bool accumulate, cudaStream_t s);

// Dense FP16 linear for non-256 fallback projections (arbitrary K > 0).
// W: [rows, K] row-major fp16.  x: [N, K] float32.  out: [N, out_stride].
void odce8_dense_f16_linear(const uint16_t* W, int rows, int K,
                            const float* x, int N,
                            float* out, int out_stride, bool accumulate, cudaStream_t s);

// Exact CPU float32 reference for codes {4, 8, 11, 12, 13} (used by unit tests).
void odce8_dense_cpu_ref(const uint8_t* W, int code, int rows, int K,
                         const float* x, int N, float* out);

// ============================================================================
// Generic `.strata v2` MoE kernels (requires H % 256 == 0, moe_I % 256 == 0, E <= 512, n_group <= 64)
// ============================================================================

struct V2ExpertDesc {
    uint64_t gu_off;   // byte offset in Section 4 to W_gu [2*moe_I, H]
    uint64_t dn_off;   // byte offset in Section 4 to W_dn [H, moe_I]
    uint8_t  gu_code;  // 4=S4_K, 8=S8_K, 11=E8P12, 12=QTIP25, 13=QTIP30
    uint8_t  dn_code;
    uint16_t pad[3];
};

// Generic MoE router: router_type 0=softmax, 1=sigmoid_bias (+ optional grouped top-k & exp_bias).
void odce8_v2_moe_router(
    const float* logits, const float* exp_bias,
    int N, int E, int top_k, int router_type, int norm_topk_prob,
    float w_scale, int n_group, int topk_group,
    int32_t* out_ids, float* out_wts, cudaStream_t s);

// Bitmask helper for code_mask arguments: bit (code) set if any expert in the layer uses `code`.
inline uint32_t v2_code_bit(int code) {
    return (code >= 0 && code < 32) ? (1u << code) : 0u;
}

// Routed Gate+Up projection reading Section 4 expert slabs `[W_gu (2*moe_I, H) | W_dn (H, moe_I)]`.
void odce8_v2_moe_gu_q8(
    const uint8_t* slab_base, const V2ExpertDesc* descs, uint32_t code_mask,
    const int32_t* topk_ids, const strata::ling32::gpu::Q8Blk* x_q8,
    int N, int top_k, int H, int moe_I,
    float* gu_rot_out, cudaStream_t s);

// Fused inverse Block-256 RHT -> SiLU/GeGLU -> forward Block-256 RHT -> Q8_1 quantize.
void odce8_v2_moe_act_rht_q8(
    const float* gu_rot, const int8_t* signs_i,
    strata::ling32::gpu::Q8Blk* act_q8,
    int M_pairs, int moe_I, int act_type, cudaStream_t s);

// Dense variant: separate gate_rot [N, I] and up_rot [N, I] -> fused inv_rht -> SiLU/GeGLU -> fwd_rht -> Q8Blk.
void odce8_v2_dense_act_rht_q8(
    const float* gate_rot, const float* up_rot, const int8_t* signs_i,
    strata::ling32::gpu::Q8Blk* act_q8,
    int N, int I, int act_type, cudaStream_t s);

// Planar Dense variant: separate gate_rot [N, I] and up_rot [N, I] -> fused inv_rht -> SiLU/GeGLU -> fwd_rht -> planar x_q/x_sc.
void odce8_v2_dense_act_rht_q8_planar(
    const float* gate_rot, const float* up_rot, const int8_t* signs_i,
    int8_t* x_q, float* x_sc,
    int N, int I, int act_type, cudaStream_t s);

// Routed Down projection reading Section 4 expert slabs `[W_dn (H, moe_I)]`.
void odce8_v2_moe_dn_q8(
    const uint8_t* slab_base, const V2ExpertDesc* descs, uint32_t code_mask,
    const int32_t* topk_ids, const strata::ling32::gpu::Q8Blk* act_q8,
    int N, int top_k, int H, int moe_I,
    float* dn_rot_out, cudaStream_t s);

// Fused weighted expert combine + inverse Block-256 RHT.
void odce8_v2_moe_merge_inv_rht(
    const float* dn_rot, const float* topk_wts, const int8_t* signs_h,
    float* out, int N, int top_k, int H, cudaStream_t s);

}  // namespace strata::q4lite::gpu
