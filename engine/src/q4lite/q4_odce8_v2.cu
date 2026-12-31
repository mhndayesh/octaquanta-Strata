// src/q4lite/q4_odce8_v2.cu - Block-256 Hadamard RHT kernels for .strata v2 (arbitrary dim % 256 == 0).
#include "q4_odce8_v2.hpp"
#include "ling32_dev.cuh"

#include <cstring>

namespace strata::q4lite::gpu {
namespace {

namespace dk = strata::ling32::gpu::dev;
constexpr unsigned kFullV2 = 0xFFFFFFFFu;

__device__ __forceinline__ float warp_fwht32_v2(float v, int lane) {
#pragma unroll
    for (int s = 1; s < 32; s <<= 1) {
        const float o = __shfl_xor_sync(kFullV2, v, s);
        v = (lane & s) ? (o - v) : (v + o);
    }
    return v;
}

__global__ void __launch_bounds__(256) k_odce8_rht_b256(
        const float* __restrict__ x,
        const int8_t* __restrict__ signs,
        float* __restrict__ out,
        int dim, int inv) {
    __shared__ float sh[256];
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int row = blockIdx.x;
    const int off = static_cast<int>(blockIdx.y) * 256;
    const float* xb = x + static_cast<size_t>(row) * dim + off;
    float* ob = out + static_cast<size_t>(row) * dim + off;
    const int8_t* sb = signs + off;

    const float v = (inv == 0) ? (xb[tid] * static_cast<float>(sb[tid])) : xb[tid];
    sh[tid] = warp_fwht32_v2(v, lane);
    __syncthreads();

#pragma unroll
    for (int s = 0; s < 3; ++s) {
        const int step = 32 << s;
        if (tid < 128) {
            const int mask = step - 1;
            const int i0 = ((tid >> (5 + s)) << (6 + s)) | (tid & mask);
            const int i1 = i0 + step;
            const float a = sh[i0];
            const float c = sh[i1];
            sh[i0] = a + c;
            sh[i1] = a - c;
        }
        __syncthreads();
    }

    const float val = sh[tid] * 0.0625f;
    ob[tid] = (inv == 0) ? val : (val * static_cast<float>(sb[tid]));
}

__global__ void __launch_bounds__(256) k_odce8_rht_b256_q8(
        const float* __restrict__ x,
        const int8_t* __restrict__ signs,
        strata::ling32::gpu::Q8Blk* __restrict__ out,
        int dim) {
    __shared__ float sh[256];
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int row = blockIdx.x;
    const int chunk = blockIdx.y;
    const int off = chunk * 256;
    const float* xb = x + static_cast<size_t>(row) * dim + off;
    const int8_t* sb = signs + off;

    sh[tid] = warp_fwht32_v2(xb[tid] * static_cast<float>(sb[tid]), lane);
    __syncthreads();

#pragma unroll
    for (int s = 0; s < 3; ++s) {
        const int step = 32 << s;
        if (tid < 128) {
            const int mask = step - 1;
            const int i0 = ((tid >> (5 + s)) << (6 + s)) | (tid & mask);
            const int i1 = i0 + step;
            const float a = sh[i0];
            const float c = sh[i1];
            sh[i0] = a + c;
            sh[i1] = a - c;
        }
        __syncthreads();
    }

    // 256 weights = 4 x Q8Blk (64 each) = 2 warp-pairs via dk::q8_store_warp (128 weights per call)
    if (warp < 2) {
        float v[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) v[j] = sh[warp * 128 + lane * 4 + j] * 0.0625f;
        dk::q8_store_warp(v, lane, out + (static_cast<size_t>(row) * (dim / 64) + chunk * 4 + warp * 2));
    }
}

__global__ void __launch_bounds__(256) k_odce8_rht_b256_q8_planar(
        const float* __restrict__ x,
        const int8_t* __restrict__ signs,
        int8_t* __restrict__ x_q,
        float* __restrict__ x_sc,
        int dim) {
    __shared__ float sh[256];
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int row = blockIdx.x;
    const int chunk = blockIdx.y;
    const int off = chunk * 256;
    const float* xb = x + static_cast<size_t>(row) * dim + off;
    const int8_t* sb = signs + off;

    sh[tid] = warp_fwht32_v2(xb[tid] * static_cast<float>(sb[tid]), lane);
    __syncthreads();

#pragma unroll
    for (int s = 0; s < 3; ++s) {
        const int step = 32 << s;
        if (tid < 128) {
            const int mask = step - 1;
            const int i0 = ((tid >> (5 + s)) << (6 + s)) | (tid & mask);
            const int i1 = i0 + step;
            const float a = sh[i0];
            const float c = sh[i1];
            sh[i0] = a + c;
            sh[i1] = a - c;
        }
        __syncthreads();
    }

    const int g = tid >> 6;       // 0..3
    const int in_g = tid & 63;    // 0..63
    if (in_g < 32) {
        const int base = g * 64;
        const float v0 = sh[base + lane] * 0.0625f;
        const float v1 = sh[base + 32 + lane] * 0.0625f;
        float am = fmaxf(fabsf(v0), fabsf(v1));
#pragma unroll
        for (int o = 16; o >= 1; o >>= 1) am = fmaxf(am, __shfl_xor_sync(kFullV2, am, o));
        const float d = am * (1.0f / 127.0f);
        const float inv = (am > 0.0f) ? (127.0f / am) : 0.0f;
        const size_t q_off = static_cast<size_t>(row) * dim + off + base;
        x_q[q_off + lane] = static_cast<int8_t>(max(-127, min(127, __float2int_rn(v0 * inv))));
        x_q[q_off + 32 + lane] = static_cast<int8_t>(max(-127, min(127, __float2int_rn(v1 * inv))));
        if (lane == 0) {
            x_sc[static_cast<size_t>(row) * (dim >> 6) + chunk * 4 + g] = d;
        }
    }
}

}  // namespace

void odce8_rht_b256(const float* x, const int8_t* signs, float* y, int N, int dim, int inv, cudaStream_t s) {
    if (N <= 0 || dim <= 0 || (dim % 256) != 0) return;
    dim3 grid(static_cast<unsigned int>(N), static_cast<unsigned int>(dim / 256), 1u);
    k_odce8_rht_b256<<<grid, 256, 0, s>>>(x, signs, y, dim, inv);
}

void odce8_rht_b256_q8(const float* x, const int8_t* signs, strata::ling32::gpu::Q8Blk* out, int N, int dim, cudaStream_t s) {
    if (N <= 0 || dim <= 0 || (dim % 256) != 0) return;
    dim3 grid(static_cast<unsigned int>(N), static_cast<unsigned int>(dim / 256), 1u);
    k_odce8_rht_b256_q8<<<grid, 256, 0, s>>>(x, signs, out, dim);
}

void odce8_rht_b256_q8_planar(const float* x, const int8_t* signs, int8_t* x_q, float* x_sc, int N, int dim, cudaStream_t s) {
    if (N <= 0 || dim <= 0 || (dim % 256) != 0) return;
    dim3 grid(static_cast<unsigned int>(N), static_cast<unsigned int>(dim / 256), 1u);
    k_odce8_rht_b256_q8_planar<<<grid, 256, 0, s>>>(x, signs, x_q, x_sc, dim);
}

void odce8_rht_b256_cpu(const float* x, const int8_t* signs, float* y, int N, int dim, int inv) {
    if (N <= 0 || dim <= 0 || (dim % 256) != 0) return;
    float buf[256];
    for (int r = 0; r < N; ++r) {
        const float* xr = x + static_cast<size_t>(r) * dim;
        float* yr = y + static_cast<size_t>(r) * dim;
        for (int off = 0; off < dim; off += 256) {
            const float* xb = xr + off;
            float* yb = yr + off;
            const int8_t* sb = signs + off;
            if (inv == 0) {
                for (int i = 0; i < 256; ++i) buf[i] = xb[i] * static_cast<float>(sb[i]);
            } else {
                std::memcpy(buf, xb, 256 * sizeof(float));
            }
            for (int step = 1; step < 256; step <<= 1) {
                for (int j = 0; j < 256; j += step << 1) {
                    for (int k = 0; k < step; ++k) {
                        const float a = buf[j + k];
                        const float c = buf[j + k + step];
                        buf[j + k] = a + c;
                        buf[j + k + step] = a - c;
                    }
                }
            }
            if (inv == 0) {
                for (int i = 0; i < 256; ++i) yb[i] = buf[i] * 0.0625f;
            } else {
                for (int i = 0; i < 256; ++i) yb[i] = buf[i] * 0.0625f * static_cast<float>(sb[i]);
            }
        }
    }
}

}  // namespace strata::q4lite::gpu
