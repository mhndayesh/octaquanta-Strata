// src/q4lite/q4_odce8_v2.hpp - Block-256 Hadamard RHT helpers for .strata v2 (arbitrary dim % 256 == 0).
// Kept separate from q4_moe.hpp so existing v1.1 Qwen4 objects do not need recompilation.
#pragma once

#include <cuda_runtime.h>

#include <cstdint>

#include "ling32_kernels.hpp"

namespace strata::q4lite::gpu {

// Block-256 Hadamard RHT: works for any dim > 0 with (dim % 256) == 0 using 1 KiB LDS.
//   inv == 0: y[off..off+255] = H_256 @ (x[off..off+255] * signs[off..off+255])
//   inv != 0: y[off..off+255] = (H_256 @ x[off..off+255]) * signs[off..off+255]
void odce8_rht_b256(const float* x, const int8_t* signs, float* y, int N, int dim, int inv, cudaStream_t s);

// Fused forward Block-256 RHT + Q8Blk quantization (eliminates global FP32 round-trip).
void odce8_rht_b256_q8(const float* x, const int8_t* signs, strata::ling32::gpu::Q8Blk* out, int N, int dim, cudaStream_t s);

// Fused forward Block-256 RHT + planar int8/fp32 scale quantization (optimal uint4 coalesced loads for Dense WMMA).
void odce8_rht_b256_q8_planar(const float* x, const int8_t* signs, int8_t* x_q, float* x_sc, int N, int dim, cudaStream_t s);

// Fused RMSNorm + forward Block-256 RHT + planar Q8 quantization (saves 1 launch + 1 HBM roundtrip).
void odce8_rmsnorm_rht_b256_q8_planar(
    const float* h, const float* norm_w, float eps, const int8_t* signs,
    int8_t* x_q, float* x_sc, int N, int dim, cudaStream_t s);

// Fused residual add (h += delta in-place) + RMSNorm + forward Block-256 RHT + planar Q8 quantization.
void odce8_add_rmsnorm_rht_b256_q8_planar(
    float* h_inout, const float* delta, const float* norm_w, float eps, const int8_t* signs,
    int8_t* x_q, float* x_sc, int N, int dim, cudaStream_t s);

// Fused sigmoid-gate multiply (attn * sigmoid(gate)) + forward Block-256 RHT + planar Q8 quantization.
void odce8_sigmoid_mul_rht_b256_q8_planar(
    const float* attn, const float* gate, const int8_t* signs,
    int8_t* x_q, float* x_sc, int N, int dim, cudaStream_t s);

// Exact CPU reference implementation (stack float buf[256], zero heap allocation).
void odce8_rht_b256_cpu(const float* x, const int8_t* signs, float* y, int N, int dim, int inv);

}  // namespace strata::q4lite::gpu
