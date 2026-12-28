// src/q4lite/q4_odce8_dense.cu - Dense ODCE8 (S4_K/S8_K/E8P12/QTIP25/QTIP30) & F16 kernels for .strata v2.
#include "q4_odce8_dense.hpp"
#include "q4_codec.hpp"
#include "ling32_dev.cuh"

#include <cuda_fp16.h>

#include <atomic>
#include <cstdint>
#include <cstring>
#include <mutex>

namespace strata::q4lite::gpu {
namespace {

namespace dk = strata::ling32::gpu::dev;
constexpr unsigned kFullD = 0xFFFFFFFFu;

alignas(16) __constant__ uint32_t c_d_e8p12_tab[512];
alignas(16) __constant__ int8_t   c_d_qtip_lut[256];
__device__ uint16_t g_d_qtip25_pair_lut[8192];

std::mutex g_dense_init_mu;
std::atomic<uint64_t> g_dense_init_mask{0};

__device__ __forceinline__ float d_warp_sum(float v) {
#pragma unroll
    for (int o = 16; o >= 1; o >>= 1) v += __shfl_xor_sync(kFullD, v, o);
    return v;
}

__device__ __forceinline__ uint32_t d_ld16(const uint8_t* p) {
    return static_cast<uint32_t>(*reinterpret_cast<const uint16_t*>(p));
}

__device__ __forceinline__ uint32_t d_swar_sub4(uint32_t x, uint32_t y) {
    return ((x | 0x80808080u) - (y & 0x7F7F7F7Fu)) ^ ((x ^ ~y) & 0x80808080u);
}

__device__ __forceinline__ float d_div255(uint32_t u) {
    const float uf = __uint_as_float(u | 0x4B000000u) - 8388608.0f;
    const float rcp = 1.0f / 255.0f;
    const float q = uf * rcp;
    const float r = fmaf(-q, 255.0f, uf);
    return fmaf(r, rcp, q);
}

__device__ __forceinline__ int d_dp4a(int a, int b, int c) {
#if defined(STRATA_USE_HIP) || (defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 610)
    return __dp4a(a, b, c);
#else
    int r = c;
    r += static_cast<int>(static_cast<int8_t>(a)) * static_cast<int>(static_cast<int8_t>(b));
    r += static_cast<int>(static_cast<int8_t>(a >> 8)) * static_cast<int>(static_cast<int8_t>(b >> 8));
    r += static_cast<int>(static_cast<int8_t>(a >> 16)) * static_cast<int>(static_cast<int8_t>(b >> 16));
    r += static_cast<int>(static_cast<int8_t>(a >> 24)) * static_cast<int>(static_cast<int8_t>(b >> 24));
    return r;
#endif
}

template <int C>
__device__ __forceinline__ void dense_fill_tab(uint32_t* s_tab, int tid, int nt) {
    if constexpr (C == 11) {
        for (int i = tid; i < 128; i += nt) {
            reinterpret_cast<uint4*>(s_tab)[i] = reinterpret_cast<const uint4*>(c_d_e8p12_tab)[i];
        }
        __syncthreads();
    } else if constexpr (C == 13) {
        for (int i = tid; i < 16; i += nt) {
            reinterpret_cast<uint4*>(s_tab)[i] = reinterpret_cast<const uint4*>(c_d_qtip_lut)[i];
        }
        __syncthreads();
    }
}

template <int C>
__device__ __forceinline__ void dense_unpack8(
        const uint8_t* blk, int lane, const uint32_t* s_tab, uint32_t& w0, uint32_t& w1) {
    if constexpr (C == 11) {
        const uint32_t v = d_ld16(blk + 6 + 2 * lane);
        const uint32_t idx = v & 0xFFu, flags = v >> 8;
        const uint32_t sg7 = flags & 0x7Fu;
        const uint32_t raw0 = s_tab[idx * 2];
        const uint32_t m1 = s_tab[idx * 2 + 1] << 1;
        const uint32_t par = raw0 >> 31;
        const uint32_t m0 = (raw0 & 0x7FFFFFFFu) << 1;
        const uint32_t bit7 = (static_cast<uint32_t>(__popc(sg7)) ^ par) & 1u;
        const uint32_t sg = sg7 | (bit7 << 7);
        const uint32_t n0 = (((sg & 15u) * 0x00204081u) & 0x01010101u) * 255u;
        const uint32_t n1 = ((((sg >> 4) & 15u) * 0x00204081u) & 0x01010101u) * 255u;
        const uint32_t q0 = d_swar_sub4(m0 ^ n0, n0);
        const uint32_t q1 = d_swar_sub4(m1 ^ n1, n1);
        if (flags & 0x80u) {
            w0 = q0 - 0x01010101u;
            w1 = q1 - 0x01010101u;
        } else {
            w0 = q0 + 0x01010101u;
            w1 = q1 + 0x01010101u;
        }
    } else if constexpr (C == 12) {
        qtip_decode_lane_pairlut_i8_t<5>(blk + 6, lane, g_d_qtip25_pair_lut, w0, w1);
    } else if constexpr (C == 13) {
        qtip_decode_lane_i8_t<6>(blk + 6, lane, reinterpret_cast<const int8_t*>(s_tab), w0, w1);
    } else if constexpr (C == 4) {
        uint32_t w[2];
        dk::load_w8<4>(blk + 6, 8 * lane, w);
        w0 = w[0];
        w1 = w[1];
    } else {
        uint32_t w[2];
        dk::load_w8<8>(blk + 6, 8 * lane, w);
        w0 = w[0];
        w1 = w[1];
    }
}

template <int C>
__device__ __forceinline__ float dense_qval(uint32_t word, int j) {
    if constexpr (C == 4) {
        const uint32_t b = (word >> (8 * j)) & 0xFFu;
        return (__uint_as_float(b | 0x4B000000u) - 8388608.0f) - 7.5f;
    } else {
        const uint32_t wp = word ^ 0x80808080u;
        const uint32_t b = (wp >> (8 * j)) & 0xFFu;
        return __uint_as_float(b | 0x4B000000u) - 8388736.0f;
    }
}

constexpr int dense_tab_u32(int C) { return C == 11 ? 512 : (C == 13 ? 64 : 1); }

template <int C, int NT, int RB>
__global__ void __launch_bounds__(256) k_odce8_dense_gemv_q8(
        const uint8_t* __restrict__ W, int rows, int K,
        const strata::ling32::gpu::Q8Blk* __restrict__ x_q8, int N,
        float* __restrict__ out, int out_stride, int accumulate) {
    __shared__ uint32_t s_tab[dense_tab_u32(C)];
    dense_fill_tab<C>(s_tab, threadIdx.x, 256);

    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int g = lane >> 3;
    const int in_g = (lane & 7) * 8;
    const int nsb = K >> 8;
    const int k_q8 = K >> 6;
    const int row0 = (static_cast<int>(blockIdx.x) * 8 + warp) * RB;
    const int t0 = static_cast<int>(blockIdx.y) * NT;
    if (row0 >= rows) return;

    constexpr size_t kSbB = static_cast<size_t>(sb_bytes(C));
    const size_t row_bytes = static_cast<size_t>(nsb) * kSbB;

    float acc[RB][NT];
#pragma unroll
    for (int r = 0; r < RB; ++r) {
#pragma unroll
        for (int t = 0; t < NT; ++t) acc[r][t] = 0.0f;
    }

    for (int sb = 0; sb < nsb; ++sb) {
        int x0[NT], x1[NT];
        float xd[NT], xs[NT];
#pragma unroll
        for (int t = 0; t < NT; ++t) {
            if (t0 + t < N) {
                const auto& xb = x_q8[static_cast<size_t>(t0 + t) * k_q8 + sb * 4 + g];
                x0[t] = *reinterpret_cast<const int*>(xb.qs + in_g);
                x1[t] = *reinterpret_cast<const int*>(xb.qs + in_g + 4);
                xd[t] = xb.d;
                xs[t] = xb.s;
            } else {
                x0[t] = 0; x1[t] = 0; xd[t] = 0.0f; xs[t] = 0.0f;
            }
        }
#pragma unroll
        for (int r = 0; r < RB; ++r) {
            const int row = row0 + r;
            if (row >= rows) continue;
            const uint8_t* blk = W + static_cast<size_t>(row) * row_bytes + static_cast<size_t>(sb) * kSbB;
            const float D = __half2float(__ushort_as_half(static_cast<unsigned short>(d_ld16(blk))));
            const float eff = D * d_div255(blk[2 + g]);
            uint32_t w0, w1;
            dense_unpack8<C>(blk, lane, s_tab, w0, w1);
#pragma unroll
            for (int t = 0; t < NT; ++t) {
                int isum = d_dp4a(static_cast<int>(w0), x0[t], 0);
                isum = d_dp4a(static_cast<int>(w1), x1[t], isum);
                if constexpr (C == 4) {
                    acc[r][t] = fmaf(eff, fmaf(xd[t], static_cast<float>(isum), -7.5f * xs[t] * 0.125f), acc[r][t]);
                } else {
                    acc[r][t] = fmaf(eff * xd[t], static_cast<float>(isum), acc[r][t]);
                }
            }
        }
    }

#pragma unroll
    for (int r = 0; r < RB; ++r) {
        const int row = row0 + r;
        if (row >= rows) continue;
#pragma unroll
        for (int t = 0; t < NT; ++t) {
            const float s = d_warp_sum(acc[r][t]);
            if (lane == 0 && (t0 + t < N)) {
                float& dst = out[static_cast<size_t>(t0 + t) * out_stride + row];
                dst = accumulate ? (dst + s) : s;
            }
        }
    }
}

template <int C, int NT>
__global__ void __launch_bounds__(256) k_odce8_dense_gemv_f32(
        const uint8_t* __restrict__ W, int rows, int K,
        const float* __restrict__ x, int N,
        float* __restrict__ out, int out_stride, int accumulate) {
    __shared__ uint32_t s_tab[dense_tab_u32(C)];
    dense_fill_tab<C>(s_tab, threadIdx.x, 256);

    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int g = lane >> 3;
    const int row = static_cast<int>(blockIdx.x) * 8 + warp;
    const int t0 = static_cast<int>(blockIdx.y) * NT;
    if (row >= rows) return;

    const int nsb = K >> 8;
    constexpr size_t kSbB = static_cast<size_t>(sb_bytes(C));
    const uint8_t* rowp = W + static_cast<size_t>(row) * static_cast<size_t>(nsb) * kSbB;

    float acc[NT];
#pragma unroll
    for (int t = 0; t < NT; ++t) acc[t] = 0.0f;

    for (int sb = 0; sb < nsb; ++sb) {
        const uint8_t* blk = rowp + static_cast<size_t>(sb) * kSbB;
        const float D = __half2float(__ushort_as_half(static_cast<unsigned short>(d_ld16(blk))));
        const float eff = D * d_div255(blk[2 + g]);
        uint32_t w0, w1;
        dense_unpack8<C>(blk, lane, s_tab, w0, w1);
        float q[8];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            q[j] = dense_qval<C>(w0, j);
            q[j + 4] = dense_qval<C>(w1, j);
        }
        const int x_off = sb * 256 + lane * 8;
#pragma unroll
        for (int t = 0; t < NT; ++t) {
            if (t0 + t >= N) break;
            const float4* xp = reinterpret_cast<const float4*>(x + static_cast<size_t>(t0 + t) * K + x_off);
            const float4 a = xp[0];
            const float4 b = xp[1];
            float s = fmaf(q[0], a.x, fmaf(q[1], a.y, fmaf(q[2], a.z, q[3] * a.w)));
            s = fmaf(q[4], b.x, fmaf(q[5], b.y, fmaf(q[6], b.z, fmaf(q[7], b.w, s))));
            acc[t] = fmaf(eff, s, acc[t]);
        }
    }

#pragma unroll
    for (int t = 0; t < NT; ++t) {
        const float s = d_warp_sum(acc[t]);
        if (lane == 0 && (t0 + t < N)) {
            float& dst = out[static_cast<size_t>(t0 + t) * out_stride + row];
            dst = accumulate ? (dst + s) : s;
        }
    }
}

template <int NT>
__global__ void __launch_bounds__(256) k_odce8_dense_f16_linear(
        const uint16_t* __restrict__ W, int rows, int K,
        const float* __restrict__ x, int N,
        float* __restrict__ out, int out_stride, int accumulate) {
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int row = static_cast<int>(blockIdx.x) * 8 + warp;
    const int t0 = static_cast<int>(blockIdx.y) * NT;
    if (row >= rows) return;

    const uint16_t* rowp = W + static_cast<size_t>(row) * K;
    float acc[NT];
#pragma unroll
    for (int t = 0; t < NT; ++t) acc[t] = 0.0f;

    for (int k = lane; k < K; k += 32) {
        const float wv = __half2float(__ushort_as_half(rowp[k]));
#pragma unroll
        for (int t = 0; t < NT; ++t) {
            if (t0 + t < N) acc[t] = fmaf(wv, x[static_cast<size_t>(t0 + t) * K + k], acc[t]);
        }
    }

#pragma unroll
    for (int t = 0; t < NT; ++t) {
        const float s = d_warp_sum(acc[t]);
        if (lane == 0 && (t0 + t < N)) {
            float& dst = out[static_cast<size_t>(t0 + t) * out_stride + row];
            dst = accumulate ? (dst + s) : s;
        }
    }
}

template <int C>
void launch_q8_code(const uint8_t* W, int rows, int K,
                    const strata::ling32::gpu::Q8Blk* x_q8, int N,
                    float* out, int out_stride, int accumulate, cudaStream_t s) {
    if (N <= 1) {
        const dim3 grid(static_cast<unsigned>((rows + 15) / 16), 1u, 1u);
        k_odce8_dense_gemv_q8<C, 1, 2><<<grid, 256, 0, s>>>(W, rows, K, x_q8, N, out, out_stride, accumulate);
    } else if (N <= 4) {
        const dim3 grid(static_cast<unsigned>((rows + 7) / 8), static_cast<unsigned>((N + 3) / 4), 1u);
        k_odce8_dense_gemv_q8<C, 4, 1><<<grid, 256, 0, s>>>(W, rows, K, x_q8, N, out, out_stride, accumulate);
    } else {
        const dim3 grid(static_cast<unsigned>((rows + 7) / 8), static_cast<unsigned>((N + 7) / 8), 1u);
        k_odce8_dense_gemv_q8<C, 8, 1><<<grid, 256, 0, s>>>(W, rows, K, x_q8, N, out, out_stride, accumulate);
    }
}

template <int C>
void launch_f32_code(const uint8_t* W, int rows, int K,
                     const float* x, int N,
                     float* out, int out_stride, int accumulate, cudaStream_t s) {
    if (N <= 1) {
        const dim3 grid(static_cast<unsigned>((rows + 7) / 8), 1u, 1u);
        k_odce8_dense_gemv_f32<C, 1><<<grid, 256, 0, s>>>(W, rows, K, x, N, out, out_stride, accumulate);
    } else if (N <= 4) {
        const dim3 grid(static_cast<unsigned>((rows + 7) / 8), static_cast<unsigned>((N + 3) / 4), 1u);
        k_odce8_dense_gemv_f32<C, 4><<<grid, 256, 0, s>>>(W, rows, K, x, N, out, out_stride, accumulate);
    } else {
        const dim3 grid(static_cast<unsigned>((rows + 7) / 8), static_cast<unsigned>((N + 7) / 8), 1u);
        k_odce8_dense_gemv_f32<C, 8><<<grid, 256, 0, s>>>(W, rows, K, x, N, out, out_stride, accumulate);
    }
}

}  // namespace

bool dense_odce8_init(int device) {
    const int dbit = (device >= 0 ? device : 0) & 63;
    const uint64_t bit = 1ull << dbit;
    if (g_dense_init_mask.load(std::memory_order_acquire) & bit) return true;

    std::lock_guard<std::mutex> lk(g_dense_init_mu);
    if (g_dense_init_mask.load(std::memory_order_relaxed) & bit) return true;

    int cur = 0;
    if (cudaGetDevice(&cur) != cudaSuccess) return false;
    if (device >= 0 && device != cur && cudaSetDevice(device) != cudaSuccess) return false;

    uint8_t cb12[2048], par12[256];
    build_e8p12_codebook(cb12, par12);
    uint32_t cb12_packed[512];
    std::memcpy(cb12_packed, cb12, 2048);
    for (int i = 0; i < 256; ++i) {
        cb12_packed[i * 2] |= (static_cast<uint32_t>(par12[i] & 1u) << 31);
    }

    uint16_t h_p25[8192];
    for (uint32_t u = 0; u < 8192; ++u) {
        const uint32_t h = qtip_hash_u(u);
        const uint32_t b0 = static_cast<uint32_t>(static_cast<uint8_t>(kQtipGaussLutI8[h & 0xFFu]));
        const uint32_t b1 = static_cast<uint32_t>(static_cast<uint8_t>(kQtipGaussLutI8[(h >> 8) & 0xFFu]));
        h_p25[u] = static_cast<uint16_t>(b0 | (b1 << 8));
    }

    const bool ok =
        cudaMemcpyToSymbol(c_d_e8p12_tab, cb12_packed, sizeof(cb12_packed)) == cudaSuccess &&
        cudaMemcpyToSymbol(c_d_qtip_lut, kQtipGaussLutI8, sizeof(kQtipGaussLutI8)) == cudaSuccess &&
        cudaMemcpyToSymbol(g_d_qtip25_pair_lut, h_p25, sizeof(h_p25)) == cudaSuccess;

    if (device >= 0 && device != cur) cudaSetDevice(cur);
    if (ok) g_dense_init_mask.fetch_or(bit, std::memory_order_release);
    return ok;
}

void odce8_dense_gemv_q8(const uint8_t* W, int code, int rows, int K,
                         const strata::ling32::gpu::Q8Blk* x_q8, int N,
                         float* out, int out_stride, bool accumulate, cudaStream_t s) {
    if (rows <= 0 || K <= 0 || N <= 0 || (K % 256) != 0) return;
    const int acc = accumulate ? 1 : 0;
    switch (code) {
    case kCodeS4K:    launch_q8_code<4>(W, rows, K, x_q8, N, out, out_stride, acc, s); break;
    case kCodeS8K:    launch_q8_code<8>(W, rows, K, x_q8, N, out, out_stride, acc, s); break;
    case kCodeE8P12:  launch_q8_code<11>(W, rows, K, x_q8, N, out, out_stride, acc, s); break;
    case kCodeQtip25: launch_q8_code<12>(W, rows, K, x_q8, N, out, out_stride, acc, s); break;
    case kCodeQtip30: launch_q8_code<13>(W, rows, K, x_q8, N, out, out_stride, acc, s); break;
    default: break;
    }
}

void odce8_dense_gemv_f32(const uint8_t* W, int code, int rows, int K,
                          const float* x, int N,
                          float* out, int out_stride, bool accumulate, cudaStream_t s) {
    if (rows <= 0 || K <= 0 || N <= 0 || (K % 256) != 0) return;
    const int acc = accumulate ? 1 : 0;
    switch (code) {
    case kCodeS4K:    launch_f32_code<4>(W, rows, K, x, N, out, out_stride, acc, s); break;
    case kCodeS8K:    launch_f32_code<8>(W, rows, K, x, N, out, out_stride, acc, s); break;
    case kCodeE8P12:  launch_f32_code<11>(W, rows, K, x, N, out, out_stride, acc, s); break;
    case kCodeQtip25: launch_f32_code<12>(W, rows, K, x, N, out, out_stride, acc, s); break;
    case kCodeQtip30: launch_f32_code<13>(W, rows, K, x, N, out, out_stride, acc, s); break;
    default: break;
    }
}

void odce8_dense_f16_linear(const uint16_t* W, int rows, int K,
                            const float* x, int N,
                            float* out, int out_stride, bool accumulate, cudaStream_t s) {
    if (rows <= 0 || K <= 0 || N <= 0) return;
    const int acc = accumulate ? 1 : 0;
    if (N <= 1) {
        const dim3 grid(static_cast<unsigned>((rows + 7) / 8), 1u, 1u);
        k_odce8_dense_f16_linear<1><<<grid, 256, 0, s>>>(W, rows, K, x, N, out, out_stride, acc);
    } else if (N <= 4) {
        const dim3 grid(static_cast<unsigned>((rows + 7) / 8), static_cast<unsigned>((N + 3) / 4), 1u);
        k_odce8_dense_f16_linear<4><<<grid, 256, 0, s>>>(W, rows, K, x, N, out, out_stride, acc);
    } else {
        const dim3 grid(static_cast<unsigned>((rows + 7) / 8), static_cast<unsigned>((N + 7) / 8), 1u);
        k_odce8_dense_f16_linear<8><<<grid, 256, 0, s>>>(W, rows, K, x, N, out, out_stride, acc);
    }
}

void odce8_dense_cpu_ref(const uint8_t* W, int code, int rows, int K,
                         const float* x, int N, float* out) {
    const int nsb = K / 256;
    const int sbb = sb_bytes(code);
    if (sbb <= 0) return;
    const E8P12Tables& e12 = e8p12_tables();

    for (int r = 0; r < rows; ++r) {
        float w_row[256];
        for (int t = 0; t < N; ++t) out[static_cast<size_t>(t) * rows + r] = 0.0f;
        for (int sb = 0; sb < nsb; ++sb) {
            const uint8_t* blk = W + (static_cast<size_t>(r) * nsb + sb) * sbb;
            uint16_t dh = 0;
            std::memcpy(&dh, blk, 2);
            const float D = q4_fp16_to_f32(dh);
            const uint8_t* pl = blk + 6;
            for (int g = 0; g < 4; ++g) {
                const float eff = D * (static_cast<float>(blk[2 + g]) / 255.0f);
                for (int i = 0; i < 64; ++i) {
                    const int idx = g * 64 + i;
                    float q = 0.0f;
                    if (code == kCodeS4K) {
                        const uint8_t b = pl[idx >> 1];
                        q = static_cast<float>((idx & 1) ? (b >> 4) : (b & 0x0Fu)) - 7.5f;
                    } else if (code == kCodeS8K) {
                        q = static_cast<float>(static_cast<int8_t>(pl[idx]));
                    } else if (code == kCodeE8P12) {
                        const int lane = idx >> 3;
                        const int j = idx & 7;
                        uint16_t v = 0;
                        std::memcpy(&v, pl + lane * 2, 2);
                        const uint32_t cb_i = v & 0xFFu;
                        const uint32_t flags = v >> 8;
                        const uint32_t sg7 = flags & 0x7Fu;
                        uint32_t pop = 0;
                        for (int b = 0; b < 7; ++b) pop ^= (sg7 >> b) & 1u;
                        const uint32_t bit7 = (pop ^ e12.par[cb_i]) & 1u;
                        const uint32_t sg = sg7 | (bit7 << 7);
                        int mag = static_cast<int>(e12.cb[cb_i * 8 + j]) * 2;
                        if ((sg >> j) & 1u) mag = -mag;
                        q = static_cast<float>((flags & 0x80u) ? (mag - 1) : (mag + 1));
                    } else if (code == kCodeQtip25 || code == kCodeQtip30) {
                        const int Kbit = (code == kCodeQtip25) ? 5 : 6;
                        const int lane = idx >> 3;
                        const int j = idx & 7;
                        uint32_t w0 = 0, w1 = 0;
                        qtip_decode_lane_i8(Kbit, pl, lane, kQtipGaussLutI8, w0, w1);
                        const uint32_t wd = (j < 4) ? w0 : w1;
                        const int8_t qi = static_cast<int8_t>((wd >> (8 * (j & 3))) & 0xFFu);
                        q = static_cast<float>(qi);
                    }
                    w_row[idx] = q * eff;
                }
            }
            for (int t = 0; t < N; ++t) {
                const float* xp = x + static_cast<size_t>(t) * K + sb * 256;
                float s = 0.0f;
                for (int i = 0; i < 256; ++i) s += w_row[i] * xp[i];
                out[static_cast<size_t>(t) * rows + r] += s;
            }
        }
    }
}

// ============================================================================
// Generic `.strata v2` MoE kernels (arbitrary H, moe_I % 256 == 0, E <= 512)
// ============================================================================

namespace {

__device__ __forceinline__ float d_warp_max(float v) {
#pragma unroll
    for (int o = 16; o >= 1; o >>= 1) v = fmaxf(v, __shfl_xor_sync(kFullD, v, o));
    return v;
}

__device__ __forceinline__ void d_fwht256_inplace(float* sh, int tid) {
    for (int len = 1; len < 256; len <<= 1) {
        if (tid < 128) {
            const int j = tid & (len - 1);
            const int i = (tid - j) * 2 + j;
            const float a = sh[i];
            const float b = sh[i + len];
            sh[i] = a + b;
            sh[i + len] = a - b;
        }
        __syncthreads();
    }
}

// 1 warp per token; supports E <= 512, n_group <= 64.
__global__ void __launch_bounds__(32) k_odce8_v2_moe_router(
        const float* __restrict__ logits,
        const float* __restrict__ exp_bias,
        int E, int top_k, int router_type, int norm_topk_prob,
        float w_scale, int n_group, int topk_group,
        int32_t* __restrict__ out_ids, float* __restrict__ out_wts) {
    __shared__ float sm_probs[512];
    __shared__ float sm_sel[512];
    __shared__ float sm_gs[64];

    const int tok = blockIdx.x;
    const int lane = threadIdx.x;
    const float* lg = logits + static_cast<size_t>(tok) * E;

    if (router_type == 1) {
        for (int e = lane; e < E; e += 32) {
            const float p = 1.0f / (1.0f + expf(-lg[e]));
            sm_probs[e] = p;
            sm_sel[e] = exp_bias ? (p + exp_bias[e]) : p;
        }
    } else {
        float mx = -3.402823466e+38f;
        for (int e = lane; e < E; e += 32) mx = fmaxf(mx, lg[e]);
        mx = d_warp_max(mx);
        float sum = 0.0f;
        for (int e = lane; e < E; e += 32) {
            const float ex = expf(lg[e] - mx);
            sm_probs[e] = ex;
            sum += ex;
        }
        sum = d_warp_sum(sum);
        const float inv = (sum > 0.0f) ? (1.0f / sum) : 0.0f;
        for (int e = lane; e < E; e += 32) {
            const float p = sm_probs[e] * inv;
            sm_probs[e] = p;
            sm_sel[e] = exp_bias ? (p + exp_bias[e]) : p;
        }
    }
    __syncwarp();

    if (n_group > 1 && topk_group > 0 && topk_group < n_group && (E % n_group) == 0) {
        const int epg = E / n_group;
        for (int g = lane; g < n_group; g += 32) {
            float t1 = -3.402823466e+38f, t2 = -3.402823466e+38f;
            const int base = g * epg;
            for (int j = 0; j < epg; ++j) {
                const float v = sm_sel[base + j];
                if (v > t1) {
                    t2 = t1;
                    t1 = v;
                } else if (v > t2) {
                    t2 = v;
                }
            }
            sm_gs[g] = (router_type == 1 && epg > 1) ? (t1 + t2) : t1;
        }
        __syncwarp();
        // Keep top topk_group groups; mark kept as NaN? No, use sign-less threshold mask via lane 0 loop
        if (lane == 0) {
            uint64_t keep_mask = 0;
            for (int k = 0; k < topk_group; ++k) {
                float bv = -3.402823466e+38f;
                int bi = 0;
                for (int g = 0; g < n_group; ++g) {
                    if ((keep_mask & (1ull << g)) == 0 && sm_gs[g] > bv) {
                        bv = sm_gs[g];
                        bi = g;
                    }
                }
                keep_mask |= (1ull << bi);
            }
            for (int g = 0; g < n_group; ++g) {
                if ((keep_mask & (1ull << g)) == 0) {
                    const int base = g * epg;
                    for (int j = 0; j < epg; ++j) sm_sel[base + j] = -3.402823466e+38f;
                }
            }
        }
        __syncwarp();
    }

    int32_t* o_ids = out_ids + static_cast<size_t>(tok) * top_k;
    float* o_wts = out_wts + static_cast<size_t>(tok) * top_k;

    float wsum = 0.0f;
    for (int k = 0; k < top_k; ++k) {
        float bv = -3.402823466e+38f;
        int bi = 0;
        for (int e = lane; e < E; e += 32) {
            const float v = sm_sel[e];
            if (v > bv || (v == bv && e < bi)) {
                bv = v;
                bi = e;
            }
        }
#pragma unroll
        for (int o = 16; o >= 1; o >>= 1) {
            const float ov = __shfl_xor_sync(kFullD, bv, o);
            const int oi = __shfl_xor_sync(kFullD, bi, o);
            if (ov > bv || (ov == bv && oi < bi)) {
                bv = ov;
                bi = oi;
            }
        }
        if (lane == 0) {
            o_ids[k] = bi;
            const float w = sm_probs[bi];
            o_wts[k] = w;
            wsum += w;
            sm_sel[bi] = -3.402823466e+38f;
        }
        __syncwarp();
    }
    if (lane == 0) {
        const float sc = (w_scale > 0.0f) ? w_scale : 1.0f;
        const float norm = norm_topk_prob ? (1.0f / fmaxf(wsum, 6.103515625e-5f)) : 1.0f;
        for (int k = 0; k < top_k; ++k) o_wts[k] *= (norm * sc);
    }
}

template <int C>
__global__ void __launch_bounds__(256) k_odce8_v2_moe_gu_q8(
        const uint8_t* __restrict__ slab_base,
        const V2ExpertDesc* __restrict__ descs,
        const int32_t* __restrict__ topk_ids,
        const strata::ling32::gpu::Q8Blk* __restrict__ x_q8,
        int top_k, int H, int moe_I,
        float* __restrict__ gu_rot_out) {
    const int pair = static_cast<int>(blockIdx.y);
    const int eid = topk_ids[pair];
    const V2ExpertDesc desc = descs[eid];
    if (desc.gu_code != C) return;

    __shared__ uint32_t s_tab[dense_tab_u32(C)];
    dense_fill_tab<C>(s_tab, threadIdx.x, 256);

    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int g = lane >> 3;
    const int in_g = (lane & 7) * 8;
    const int rows = 2 * moe_I;
    const int row = static_cast<int>(blockIdx.x) * 8 + warp;
    if (row >= rows) return;

    const int tok = pair / top_k;
    const int nsb = H >> 8;
    const int k_q8 = H >> 6;
    constexpr size_t kSbB = static_cast<size_t>(sb_bytes(C));
    const uint8_t* rowp = slab_base + desc.gu_off + static_cast<size_t>(row) * static_cast<size_t>(nsb) * kSbB;
    const strata::ling32::gpu::Q8Blk* xp = x_q8 + static_cast<size_t>(tok) * k_q8;

    float acc = 0.0f;
    for (int sb = 0; sb < nsb; ++sb) {
        const auto& xb = xp[sb * 4 + g];
        const int x0 = *reinterpret_cast<const int*>(xb.qs + in_g);
        const int x1 = *reinterpret_cast<const int*>(xb.qs + in_g + 4);
        const uint8_t* blk = rowp + static_cast<size_t>(sb) * kSbB;
        const float D = __half2float(__ushort_as_half(static_cast<unsigned short>(d_ld16(blk))));
        const float eff = D * d_div255(blk[2 + g]);
        uint32_t w0, w1;
        dense_unpack8<C>(blk, lane, s_tab, w0, w1);
        int isum = d_dp4a(static_cast<int>(w0), x0, 0);
        isum = d_dp4a(static_cast<int>(w1), x1, isum);
        if constexpr (C == 4) {
            acc = fmaf(eff, fmaf(xb.d, static_cast<float>(isum), -7.5f * xb.s * 0.125f), acc);
        } else {
            acc = fmaf(eff * xb.d, static_cast<float>(isum), acc);
        }
    }
    const float s = d_warp_sum(acc);
    if (lane == 0) {
        gu_rot_out[static_cast<size_t>(pair) * rows + row] = s;
    }
}

template <int C>
__global__ void __launch_bounds__(256) k_odce8_v2_moe_dn_q8(
        const uint8_t* __restrict__ slab_base,
        const V2ExpertDesc* __restrict__ descs,
        const int32_t* __restrict__ topk_ids,
        const strata::ling32::gpu::Q8Blk* __restrict__ act_q8,
        int H, int moe_I,
        float* __restrict__ dn_rot_out) {
    const int pair = static_cast<int>(blockIdx.y);
    const int eid = topk_ids[pair];
    const V2ExpertDesc desc = descs[eid];
    if (desc.dn_code != C) return;

    __shared__ uint32_t s_tab[dense_tab_u32(C)];
    dense_fill_tab<C>(s_tab, threadIdx.x, 256);

    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int g = lane >> 3;
    const int in_g = (lane & 7) * 8;
    const int row = static_cast<int>(blockIdx.x) * 8 + warp;
    if (row >= H) return;

    const int nsb = moe_I >> 8;
    const int k_q8 = moe_I >> 6;
    constexpr size_t kSbB = static_cast<size_t>(sb_bytes(C));
    const uint8_t* rowp = slab_base + desc.dn_off + static_cast<size_t>(row) * static_cast<size_t>(nsb) * kSbB;
    const strata::ling32::gpu::Q8Blk* xp = act_q8 + static_cast<size_t>(pair) * k_q8;

    float acc = 0.0f;
    for (int sb = 0; sb < nsb; ++sb) {
        const auto& xb = xp[sb * 4 + g];
        const int x0 = *reinterpret_cast<const int*>(xb.qs + in_g);
        const int x1 = *reinterpret_cast<const int*>(xb.qs + in_g + 4);
        const uint8_t* blk = rowp + static_cast<size_t>(sb) * kSbB;
        const float D = __half2float(__ushort_as_half(static_cast<unsigned short>(d_ld16(blk))));
        const float eff = D * d_div255(blk[2 + g]);
        uint32_t w0, w1;
        dense_unpack8<C>(blk, lane, s_tab, w0, w1);
        int isum = d_dp4a(static_cast<int>(w0), x0, 0);
        isum = d_dp4a(static_cast<int>(w1), x1, isum);
        if constexpr (C == 4) {
            acc = fmaf(eff, fmaf(xb.d, static_cast<float>(isum), -7.5f * xb.s * 0.125f), acc);
        } else {
            acc = fmaf(eff * xb.d, static_cast<float>(isum), acc);
        }
    }
    const float s = d_warp_sum(acc);
    if (lane == 0) {
        dn_rot_out[static_cast<size_t>(pair) * H + row] = s;
    }
}

// Fused inverse Block-256 RHT (gate, up) -> SiLU/GeGLU -> forward Block-256 RHT -> Q8Blk (per 64).
// 1 block of 256 threads per (pair, block256).
__global__ void __launch_bounds__(256) k_odce8_v2_moe_act_rht_q8(
        const float* __restrict__ gu_rot,
        const int8_t* __restrict__ signs_i,
        strata::ling32::gpu::Q8Blk* __restrict__ act_q8,
        int moe_I, int act_type) {
    __shared__ float sh_g[256];
    __shared__ float sh_u[256];
    const int b = static_cast<int>(blockIdx.x);
    const int pair = static_cast<int>(blockIdx.y);
    const int tid = threadIdx.x;
    const int idx = b * 256 + tid;
    const float* gp = gu_rot + static_cast<size_t>(pair) * (2 * moe_I);
    const float* up = gp + moe_I;
    const float sgn = static_cast<float>(signs_i[idx]);

    sh_g[tid] = gp[idx];
    sh_u[tid] = up[idx];
    __syncthreads();

    // Inverse FWHT-256 on gate and up in lockstep (128 butterflies per stage)
    for (int len = 1; len < 256; len <<= 1) {
        if (tid < 128) {
            const int j = tid & (len - 1);
            const int i = (tid - j) * 2 + j;
            const float ga = sh_g[i], gb = sh_g[i + len];
            const float ua = sh_u[i], ub = sh_u[i + len];
            sh_g[i] = ga + gb;
            sh_g[i + len] = ga - gb;
            sh_u[i] = ua + ub;
            sh_u[i + len] = ua - ub;
        }
        __syncthreads();
    }
    constexpr float kInvSqrt256 = 1.0f / 16.0f;
    const float gv = sh_g[tid] * kInvSqrt256 * sgn;
    const float uv = sh_u[tid] * kInvSqrt256 * sgn;
    float av;
    if (act_type == 1) {
        av = 0.5f * gv * (1.0f + tanhf(0.7978845608028654f * (gv + 0.044715f * gv * gv * gv))) * uv;
    } else {
        av = (gv / (1.0f + expf(-gv))) * uv;
    }

    // Forward Block-256 RHT: sign then FWHT
    sh_g[tid] = av * sgn;
    __syncthreads();
    d_fwht256_inplace(sh_g, tid);
    const float y = sh_g[tid] * kInvSqrt256;

    // Quantize 4 groups of 64 elements into Q8Blk (2 warps per 64-group, 32 lanes each)
    const int g = tid >> 6;        // 0..3
    const int in_g = tid & 63;     // 0..63
    const int lane = tid & 31;
    const int half_w = in_g >> 5;  // 0 or 1
    // Use sh_u as temporary for reducing amax/sum across each 64-element group
    sh_u[tid] = y;
    __syncthreads();
    if (in_g < 32) {
        const int base = g * 64;
        const float v0 = sh_u[base + lane];
        const float v1 = sh_u[base + 32 + lane];
        const float am = d_warp_max(fmaxf(fabsf(v0), fabsf(v1)));
        const float sm = d_warp_sum(v0 + v1);
        const float d = am / 127.0f;
        const float inv = (d > 0.0f) ? (1.0f / d) : 0.0f;
        auto& dst = act_q8[static_cast<size_t>(pair) * (moe_I >> 6) + b * 4 + g];
        dst.qs[lane] = static_cast<int8_t>(max(-127, min(127, __float2int_rn(v0 * inv))));
        dst.qs[32 + lane] = static_cast<int8_t>(max(-127, min(127, __float2int_rn(v1 * inv))));
        if (lane == 0) {
            dst.d = d;
            dst.s = sm;
        }
    }
    (void)half_w;
}

__global__ void __launch_bounds__(256) k_odce8_v2_moe_merge_inv_rht(
        const float* __restrict__ dn_rot,
        const float* __restrict__ topk_wts,
        const int8_t* __restrict__ signs_h,
        float* __restrict__ out,
        int top_k, int H) {
    __shared__ float sh[256];
    const int b = static_cast<int>(blockIdx.x);
    const int tok = static_cast<int>(blockIdx.y);
    const int tid = threadIdx.x;
    const int idx = b * 256 + tid;

    float acc = 0.0f;
    const int base_pair = tok * top_k;
    for (int k = 0; k < top_k; ++k) {
        const float w = topk_wts[base_pair + k];
        acc = fmaf(w, dn_rot[static_cast<size_t>(base_pair + k) * H + idx], acc);
    }
    sh[tid] = acc;
    __syncthreads();
    d_fwht256_inplace(sh, tid);
    constexpr float kInvSqrt256 = 1.0f / 16.0f;
    out[static_cast<size_t>(tok) * H + idx] = sh[tid] * kInvSqrt256 * static_cast<float>(signs_h[idx]);
}

template <int C>
void launch_v2_moe_gu(const uint8_t* slab_base, const V2ExpertDesc* descs,
                      const int32_t* topk_ids, const strata::ling32::gpu::Q8Blk* x_q8,
                      int M_pairs, int top_k, int H, int moe_I,
                      float* gu_rot_out, cudaStream_t s) {
    const dim3 grid(static_cast<unsigned>((2 * moe_I + 7) / 8), static_cast<unsigned>(M_pairs), 1u);
    k_odce8_v2_moe_gu_q8<C><<<grid, 256, 0, s>>>(slab_base, descs, topk_ids, x_q8, top_k, H, moe_I, gu_rot_out);
}

template <int C>
void launch_v2_moe_dn(const uint8_t* slab_base, const V2ExpertDesc* descs,
                      const int32_t* topk_ids, const strata::ling32::gpu::Q8Blk* act_q8,
                      int M_pairs, int H, int moe_I,
                      float* dn_rot_out, cudaStream_t s) {
    const dim3 grid(static_cast<unsigned>((H + 7) / 8), static_cast<unsigned>(M_pairs), 1u);
    k_odce8_v2_moe_dn_q8<C><<<grid, 256, 0, s>>>(slab_base, descs, topk_ids, act_q8, H, moe_I, dn_rot_out);
}

}  // namespace

void odce8_v2_moe_router(
        const float* logits, const float* exp_bias,
        int N, int E, int top_k, int router_type, int norm_topk_prob,
        float w_scale, int n_group, int topk_group,
        int32_t* out_ids, float* out_wts, cudaStream_t s) {
    if (N <= 0 || E <= 0 || E > 512 || top_k <= 0 || n_group > 64) return;
    k_odce8_v2_moe_router<<<static_cast<unsigned>(N), 32, 0, s>>>(
        logits, exp_bias, E, top_k, router_type, norm_topk_prob, w_scale, n_group, topk_group, out_ids, out_wts);
}

void odce8_v2_moe_gu_q8(
        const uint8_t* slab_base, const V2ExpertDesc* descs, uint32_t code_mask,
        const int32_t* topk_ids, const strata::ling32::gpu::Q8Blk* x_q8,
        int N, int top_k, int H, int moe_I,
        float* gu_rot_out, cudaStream_t s) {
    const int M_pairs = N * top_k;
    if (M_pairs <= 0 || H <= 0 || moe_I <= 0 || (H % 256) != 0) return;
    if (code_mask & v2_code_bit(4))  launch_v2_moe_gu<4>(slab_base, descs, topk_ids, x_q8, M_pairs, top_k, H, moe_I, gu_rot_out, s);
    if (code_mask & v2_code_bit(8))  launch_v2_moe_gu<8>(slab_base, descs, topk_ids, x_q8, M_pairs, top_k, H, moe_I, gu_rot_out, s);
    if (code_mask & v2_code_bit(11)) launch_v2_moe_gu<11>(slab_base, descs, topk_ids, x_q8, M_pairs, top_k, H, moe_I, gu_rot_out, s);
    if (code_mask & v2_code_bit(12)) launch_v2_moe_gu<12>(slab_base, descs, topk_ids, x_q8, M_pairs, top_k, H, moe_I, gu_rot_out, s);
    if (code_mask & v2_code_bit(13)) launch_v2_moe_gu<13>(slab_base, descs, topk_ids, x_q8, M_pairs, top_k, H, moe_I, gu_rot_out, s);
}

void odce8_v2_moe_act_rht_q8(
        const float* gu_rot, const int8_t* signs_i,
        strata::ling32::gpu::Q8Blk* act_q8,
        int M_pairs, int moe_I, int act_type, cudaStream_t s) {
    if (M_pairs <= 0 || moe_I <= 0 || (moe_I % 256) != 0) return;
    const dim3 grid(static_cast<unsigned>(moe_I / 256), static_cast<unsigned>(M_pairs), 1u);
    k_odce8_v2_moe_act_rht_q8<<<grid, 256, 0, s>>>(gu_rot, signs_i, act_q8, moe_I, act_type);
}

void odce8_v2_moe_dn_q8(
        const uint8_t* slab_base, const V2ExpertDesc* descs, uint32_t code_mask,
        const int32_t* topk_ids, const strata::ling32::gpu::Q8Blk* act_q8,
        int N, int top_k, int H, int moe_I,
        float* dn_rot_out, cudaStream_t s) {
    const int M_pairs = N * top_k;
    if (M_pairs <= 0 || H <= 0 || moe_I <= 0 || (moe_I % 256) != 0) return;
    if (code_mask & v2_code_bit(4))  launch_v2_moe_dn<4>(slab_base, descs, topk_ids, act_q8, M_pairs, H, moe_I, dn_rot_out, s);
    if (code_mask & v2_code_bit(8))  launch_v2_moe_dn<8>(slab_base, descs, topk_ids, act_q8, M_pairs, H, moe_I, dn_rot_out, s);
    if (code_mask & v2_code_bit(11)) launch_v2_moe_dn<11>(slab_base, descs, topk_ids, act_q8, M_pairs, H, moe_I, dn_rot_out, s);
    if (code_mask & v2_code_bit(12)) launch_v2_moe_dn<12>(slab_base, descs, topk_ids, act_q8, M_pairs, H, moe_I, dn_rot_out, s);
    if (code_mask & v2_code_bit(13)) launch_v2_moe_dn<13>(slab_base, descs, topk_ids, act_q8, M_pairs, H, moe_I, dn_rot_out, s);
}

void odce8_v2_moe_merge_inv_rht(
        const float* dn_rot, const float* topk_wts, const int8_t* signs_h,
        float* out, int N, int top_k, int H, cudaStream_t s) {
    if (N <= 0 || top_k <= 0 || H <= 0 || (H % 256) != 0) return;
    const dim3 grid(static_cast<unsigned>(H / 256), static_cast<unsigned>(N), 1u);
    k_odce8_v2_moe_merge_inv_rht<<<grid, 256, 0, s>>>(dn_rot, topk_wts, signs_h, out, top_k, H);
}

}  // namespace strata::q4lite::gpu
