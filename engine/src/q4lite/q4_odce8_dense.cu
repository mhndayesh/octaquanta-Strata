// src/q4lite/q4_odce8_dense.cu - Dense ODCE8 (S4_K/S8_K/E8P12/QTIP25/QTIP30) & F16 kernels for .strata v2.
#include "q4_odce8_dense.hpp"
#include "q4_codec.hpp"
#include "ling32_dev.cuh"

#include <cuda_fp16.h>

#if defined(_WIN32)
#include <process.h>
#else
#include <unistd.h>
#endif
#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <mutex>
#include <string>
#include <vector>

namespace strata::q4lite::gpu {
namespace {

namespace dk = strata::ling32::gpu::dev;
constexpr unsigned kFullD = 0xFFFFFFFFu;

alignas(16) __constant__ uint32_t c_d_e8p12_tab[512];
alignas(16) __constant__ uint2    c_d_e8p12_tab_x2[256];
alignas(16) __constant__ int8_t   c_d_qtip_lut[256];
alignas(16) __device__ uint16_t g_d_qtip25_pair_lut[8192];
alignas(16) __device__ uint16_t g_d_qtip30_pair_lut[16384];

std::mutex g_dense_init_mu;
std::atomic<uint64_t> g_dense_init_mask{0};
std::atomic<int> g_dense_wmma_override{-1};

int dense_wmma_arch(int dev) {
#if defined(STRATA_USE_HIP)
    static int cache[64] = {};
    if (dev < 0 || dev >= 64) return 0;
    if (cache[dev] != 0) return cache[dev];
    cudaDeviceProp p{};
    if (cudaGetDeviceProperties(&p, dev) != cudaSuccess) return 0;
    const char* gcn = p.gcnArchName;
    int kind = -1;
    if (std::strncmp(gcn, "gfx1200", 7) == 0 || std::strncmp(gcn, "gfx1201", 7) == 0) {
        kind = 12;
    } else if (std::strncmp(gcn, "gfx1100", 7) == 0 || std::strncmp(gcn, "gfx1101", 7) == 0 ||
               std::strncmp(gcn, "gfx1102", 7) == 0 || std::strncmp(gcn, "gfx1103", 7) == 0 ||
               std::strncmp(gcn, "gfx1150", 7) == 0 || std::strncmp(gcn, "gfx1151", 7) == 0) {
        kind = 11;
    }
    cache[dev] = kind;
    return kind;
#else
    (void)dev;
    return 0;
#endif
}

bool dense_wmma_enabled(int dev) {
    const int ov = g_dense_wmma_override.load(std::memory_order_relaxed);
    if (ov == 0) return false;
    if (dense_wmma_arch(dev) < 11) return false;
    if (ov == 1) return true;
    static const int env_on = [] {
        const char* e = std::getenv("STRATA_V2_DENSE_WMMA");
        return (e && e[0] == '0') ? 0 : 1;
    }();
    return env_on != 0;
}

#if !defined(STRATA_USE_HIP)
__global__ void k_dense_cuda_imma_probe(int* out) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
    if (threadIdx.x == 0 && blockIdx.x == 0) *out = 1;
#else
    if (threadIdx.x == 0 && blockIdx.x == 0) *out = 0;
#endif
}
#endif

int dense_cuda_imma_arch(int dev) {
#if !defined(STRATA_USE_HIP)
    static std::atomic<int> cache[64]{};
    if (dev < 0 || dev >= 64) return 0;
    const int cached = cache[dev].load(std::memory_order_acquire);
    if (cached != 0) return cached;
    cudaDeviceProp p{};
    if (cudaGetDeviceProperties(&p, dev) != cudaSuccess) {
        (void)cudaGetLastError();
        return 0;
    }
    const int arch = p.major * 10 + p.minor;
    if (arch < 75) {
        const int val = (arch > 0) ? arch : -1;
        cache[dev].store(val, std::memory_order_release);
        return val;
    }
    int cur = 0;
    const bool have_cur = (cudaGetDevice(&cur) == cudaSuccess);
    if (have_cur && dev != cur && cudaSetDevice(dev) != cudaSuccess) {
        (void)cudaGetLastError();
        return 0;
    }
    cudaFuncAttributes attr{};
    const cudaError_t ae = cudaFuncGetAttributes(&attr, k_dense_cuda_imma_probe);
    if (ae != cudaSuccess) (void)cudaGetLastError();
    if (have_cur && dev != cur) (void)cudaSetDevice(cur);
    const bool compiled_ok = (ae == cudaSuccess) && (attr.binaryVersion >= 75) &&
                             (attr.ptxVersion == 0 || attr.ptxVersion >= 75);
    const int val = compiled_ok ? arch : -1;
    cache[dev].store(val, std::memory_order_release);
    return val;
#else
    (void)dev;
    return 0;
#endif
}

bool dense_cuda_imma_enabled(int dev) {
    const int ov = g_dense_wmma_override.load(std::memory_order_relaxed);
    if (ov == 0) return false;
    if (dense_cuda_imma_arch(dev) < 75) return false;
    if (ov == 1) return true;
    static const int env_on = [] {
        const char* e = std::getenv("STRATA_V2_DENSE_WMMA");
        const char* c = std::getenv("STRATA_V2_CUDA_IMMA");
        if (e && e[0] == '0') return 0;
        if (c && c[0] == '0') return 0;
        return 1;
    }();
    return env_on != 0;
}

#if defined(__HIPCC__) && (defined(__gfx1200__) || defined(__gfx1201__))
#define STRATA_DENSE_WMMA_GFX12 1
#define STRATA_DENSE_WMMA_AVAIL 1
#elif defined(__HIPCC__) && (defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || \
                             defined(__gfx1103__) || defined(__gfx1150__) || defined(__gfx1151__))
#define STRATA_DENSE_WMMA_GFX11 1
#define STRATA_DENSE_WMMA_AVAIL 1
#else
#define STRATA_DENSE_WMMA_AVAIL 0
#endif

__device__ __forceinline__ uint32_t d_ld16(const uint8_t* p);
__device__ __forceinline__ uint32_t d_swar_sub4(uint32_t x, uint32_t y);
__device__ __forceinline__ float d_div255(uint32_t u);
__device__ __forceinline__ float d_warp_sum(float v);
__device__ __forceinline__ int d_dp4a(int a, int b, int c);

__host__ __device__ constexpr int dense_tab_u32(int C) { return C == 11 ? 512 : (C == 13 ? 64 : 1); }

template <int C>
__device__ __forceinline__ void dense_fill_tab(uint32_t* s_tab, int tid, int nt);

template <int C>
__device__ __forceinline__ void dense_unpack8(
        const uint8_t* blk, int lane, const uint32_t* s_tab, uint32_t& w0, uint32_t& w1);

__device__ __forceinline__ void d_s4k_unpack8_s8(const uint8_t* blk, int lane, uint32_t& w0, uint32_t& w1) {
    // S4_K: 4 bytes (2x 2B-aligned uint16_t on 134B superblock) -> 8 exact signed int8 (2*q - 15) in [-15..+15]
    const uint32_t u = d_ld16(blk + 6 + 4 * lane) | (d_ld16(blk + 6 + 4 * lane + 2) << 16);
    const uint32_t u_lo = u & 0xFFFFu;
    const uint32_t u_hi = u >> 16;
    const uint32_t lo4 = (u_lo & 0x000Fu) | ((u_lo & 0x00F0u) << 4) | ((u_lo & 0x0F00u) << 8) | ((u_lo & 0xF000u) << 12);
    const uint32_t hi4 = (u_hi & 0x000Fu) | ((u_hi & 0x00F0u) << 4) | ((u_hi & 0x0F00u) << 8) | ((u_hi & 0xF000u) << 12);
    w0 = d_swar_sub4(lo4 << 1, 0x0F0F0F0Fu);
    w1 = d_swar_sub4(hi4 << 1, 0x0F0F0F0Fu);
}

#if STRATA_DENSE_WMMA_AVAIL
typedef int d_i32x2_t __attribute__((ext_vector_type(2)));
typedef int d_i32x4_t __attribute__((ext_vector_type(4)));
typedef int d_i32x8_t __attribute__((ext_vector_type(8)));

__device__ __forceinline__ int d_wmma_row_off(int l, int half_id) {
#if defined(STRATA_DENSE_WMMA_GFX12)
    return half_id * 8 + l;
#else
    return 2 * l + half_id;
#endif
}

template <int C>
__device__ __forceinline__ float d_wmma_scale_mul() {
    // S4_K uses exact signed int8 mapping (2 * nibble - 15) -> multiply eff_row by 0.5
    return (C == 4) ? 0.5f : 1.0f;
}

template <int C>
__device__ __forceinline__ void d_wmma_unpack8_s8(
        const uint8_t* blk, int lane, const uint32_t* s_tab, uint32_t& w0, uint32_t& w1) {
    if constexpr (C == 4) {
        d_s4k_unpack8_s8(blk, lane, w0, w1);
    } else {
        dense_unpack8<C>(blk, lane, s_tab, w0, w1);
    }
}
#endif

__device__ __forceinline__ void d_fill_e8p12_x2_tab(uint2* s_tab, int tid, int nt) {
    for (int i = tid; i < 256; i += nt) {
        const uint32_t raw0 = c_d_e8p12_tab[i * 2];
        const uint32_t raw1 = c_d_e8p12_tab[i * 2 + 1];
        s_tab[i] = make_uint2(((raw0 & 0x7FFFFFFFu) << 1) | (raw0 & 0x80000000u), raw1 << 1);
    }
}

__device__ __forceinline__ void d_fill_pair_lut_u4(uint16_t* dst, const uint16_t* src, int n_u16, int tid, int nt) {
    const int n_u4 = n_u16 >> 3;
    const uint4* s4 = reinterpret_cast<const uint4*>(src);
    uint4* d4 = reinterpret_cast<uint4*>(dst);
    for (int i = tid; i < n_u4; i += nt) d4[i] = s4[i];
}

__device__ __forceinline__ void d_e8p12_unpack8_fast(uint32_t v, const uint2* s_tab, uint32_t& w0, uint32_t& w1) {
    const uint32_t idx = v & 0xFFu, flags = v >> 8;
    const uint32_t sg7 = flags & 0x7Fu;
    const uint2 mv = s_tab[idx];
    const uint32_t par = mv.x >> 31;
    const uint32_t m0 = mv.x & 0x7FFFFFFFu;
    const uint32_t m1 = mv.y;
    const uint32_t bit7 = (static_cast<uint32_t>(__popc(sg7)) ^ par) & 1u;
    const uint32_t sg = sg7 | (bit7 << 7);
    const uint32_t b0 = ((sg & 15u) * 0x00204081u) & 0x01010101u;
    const uint32_t n0 = b0 * 255u;
    const uint32_t b1 = (((sg >> 4) & 15u) * 0x00204081u) & 0x01010101u;
    const uint32_t n1 = b1 * 255u;
    const uint32_t x0 = m0 ^ n0;
    const uint32_t x1 = m1 ^ n1;
    if (flags & 0x80u) {
        w0 = x0 - (0x01010101u ^ b0);
        w1 = x1 - (0x01010101u ^ b1);
    } else {
        w0 = x0 + (0x01010101u + b0);
        w1 = x1 + (0x01010101u + b1);
    }
}

template <int K>
__device__ __forceinline__ void d_qtip_unpack_win_lds(
        uint32_t u0, uint32_t u1, int lane, const uint16_t* s_pair, const int8_t* s_qlut,
        bool use_pair, uint32_t& w0, uint32_t& w1) {
    constexpr int max_h = (K == 5) ? 42 : 50;
    auto fetch_h = [&](int idx) -> uint32_t {
        const int c = (idx < max_h) ? idx : max_h;
        const uint32_t lo = __shfl_sync(kFullD, u0, c & 31);
        const uint32_t hi = __shfl_sync(kFullD, u1, c & 31);
        return (c < 32) ? lo : hi;
    };
    uint32_t e[6];
    if constexpr (K == 5) {
        const int bit0 = (lane == 0) ? 0 : (lane * 20 - 10);
        const int h0 = bit0 >> 4;
        const int sh = bit0 & 15;
        const uint32_t h_a = fetch_h(3 + h0);
        const uint32_t h_b = fetch_h(3 + h0 + 1);
        const uint32_t h_c = fetch_h(3 + h0 + 2);
        const uint32_t w_lo = h_a | (h_b << 16);
        uint32_t win = (sh <= 2) ? ((w_lo >> sh) & 0x3FFFFFFFu)
                                 : (((w_lo >> sh) | (h_c << (32 - sh))) & 0x3FFFFFFFu);
        if (lane == 0) win = (w_lo & 0xFFFFFu) << 10;
#pragma unroll
        for (int i = 0; i < 6; ++i) e[i] = (win >> (5 * i)) & 0x1Fu;
    } else {
        const int bit0 = (lane == 0) ? 0 : (lane * 24 - 12);
        const int h0 = bit0 >> 4;
        const int sh = bit0 & 15;
        const uint32_t h_a = fetch_h(3 + h0);
        const uint32_t h_b = fetch_h(3 + h0 + 1);
        const uint32_t h_c = fetch_h(3 + h0 + 2);
        const uint64_t raw = static_cast<uint64_t>(h_a)
                           | (static_cast<uint64_t>(h_b) << 16)
                           | (static_cast<uint64_t>(h_c) << 32);
        uint64_t win64 = raw >> sh;
        if (lane == 0) win64 = (raw & 0xFFFFFFULL) << 12;
#pragma unroll
        for (int i = 0; i < 6; ++i) e[i] = static_cast<uint32_t>((win64 >> (6 * i)) & 0x3FULL);
    }
    if (use_pair) {
        const uint32_t u_0 = ((((e[0] << K) | e[1]) & 0xFFu) << K) | e[2];
        const uint32_t u_1 = ((((e[1] << K) | e[2]) & 0xFFu) << K) | e[3];
        const uint32_t u_2 = ((((e[2] << K) | e[3]) & 0xFFu) << K) | e[4];
        const uint32_t u_3 = ((((e[3] << K) | e[4]) & 0xFFu) << K) | e[5];
        w0 = static_cast<uint32_t>(s_pair[u_0]) | (static_cast<uint32_t>(s_pair[u_1]) << 16);
        w1 = static_cast<uint32_t>(s_pair[u_2]) | (static_cast<uint32_t>(s_pair[u_3]) << 16);
    } else {
        uint32_t lo = 0u, hi = 0u;
#pragma unroll
        for (int s = 0; s < 4; ++s) {
            const uint32_t u = ((((e[s] << K) | e[s + 1]) & 0xFFu) << K) | e[s + 2];
            const uint32_t h = qtip_hash_u(u);
            const uint32_t b0 = static_cast<uint32_t>(static_cast<uint8_t>(s_qlut[h & 0xFFu]));
            const uint32_t b1 = static_cast<uint32_t>(static_cast<uint8_t>(s_qlut[(h >> 8) & 0xFFu]));
            if (s < 2) lo |= (b0 << (16 * s)) | (b1 << (16 * s + 8));
            else       hi |= (b0 << (16 * (s - 2))) | (b1 << (16 * (s - 2) + 8));
        }
        w0 = lo;
        w1 = hi;
    }
}

template <int K>
__device__ __forceinline__ void d_qtip_unpack_pair_direct(
        const uint8_t* pl, int lane, const uint16_t* pair_lut, uint32_t& w0, uint32_t& w1) {
    uint32_t e[6];
    if constexpr (K == 5) {
        uint32_t win;
        if (lane == 0) {
            const uint32_t u = d_ld16(pl) | (d_ld16(pl + 2) << 16);
            win = (u & 0xFFFFFu) << 10;
        } else {
            const int bit0 = lane * 20 - 10, h0 = bit0 >> 4, sh = bit0 & 15;
            const uint32_t w_lo = d_ld16(pl + h0 * 2) | (d_ld16(pl + h0 * 2 + 2) << 16);
            win = (sh <= 2) ? ((w_lo >> sh) & 0x3FFFFFFFu)
                            : (((w_lo >> sh) | (d_ld16(pl + h0 * 2 + 4) << (32 - sh))) & 0x3FFFFFFFu);
        }
#pragma unroll
        for (int i = 0; i < 6; ++i) e[i] = (win >> (5 * i)) & 0x1Fu;
    } else {
        uint64_t win64;
        if (lane == 0) {
            const uint32_t u = d_ld16(pl) | (d_ld16(pl + 2) << 16);
            win64 = static_cast<uint64_t>(u & 0xFFFFFFu) << 12;
        } else {
            const int bit0 = lane * 24 - 12, h0 = bit0 >> 4, sh = bit0 & 15;
            const uint64_t raw = static_cast<uint64_t>(d_ld16(pl + h0 * 2))
                               | (static_cast<uint64_t>(d_ld16(pl + h0 * 2 + 2)) << 16)
                               | (static_cast<uint64_t>(d_ld16(pl + h0 * 2 + 4)) << 32);
            win64 = raw >> sh;
        }
#pragma unroll
        for (int i = 0; i < 6; ++i) e[i] = static_cast<uint32_t>((win64 >> (6 * i)) & 0x3FULL);
    }
    const uint32_t u0 = ((((e[0] << K) | e[1]) & 0xFFu) << K) | e[2];
    const uint32_t u1 = ((((e[1] << K) | e[2]) & 0xFFu) << K) | e[3];
    const uint32_t u2 = ((((e[2] << K) | e[3]) & 0xFFu) << K) | e[4];
    const uint32_t u3 = ((((e[3] << K) | e[4]) & 0xFFu) << K) | e[5];
    const uint32_t p0 = static_cast<uint32_t>(__ldg(pair_lut + u0));
    const uint32_t p1 = static_cast<uint32_t>(__ldg(pair_lut + u1));
    const uint32_t p2 = static_cast<uint32_t>(__ldg(pair_lut + u2));
    const uint32_t p3 = static_cast<uint32_t>(__ldg(pair_lut + u3));
    w0 = p0 | (p1 << 16);
    w1 = p2 | (p3 << 16);
}

__device__ __forceinline__ void d_qtip_extract_e5_32(
        const uint8_t* pl, int lane, uint32_t e[6]) {
    uint32_t win;
    if (lane == 0) {
        const uint32_t u = d_ld16(pl) | (d_ld16(pl + 2) << 16);
        win = (u & 0xFFFFFu) << 10;
    } else {
        const int bit0 = lane * 20 - 10, h0 = bit0 >> 4, sh = bit0 & 15;
        const uint32_t w_lo = d_ld16(pl + h0 * 2) | (d_ld16(pl + h0 * 2 + 2) << 16);
        win = (sh <= 2) ? ((w_lo >> sh) & 0x3FFFFFFFu)
                        : (((w_lo >> sh) | (d_ld16(pl + h0 * 2 + 4) << (32 - sh))) & 0x3FFFFFFFu);
    }
#pragma unroll
    for (int i = 0; i < 6; ++i) e[i] = (win >> (5 * i)) & 0x1Fu;
}

__device__ __forceinline__ void d_qtip_extract_e6_32(
        const uint8_t* pl, int lane, uint32_t e[6]) {
    uint32_t lo32, hi32;
    if (lane == 0) {
        const uint32_t u = d_ld16(pl) | (d_ld16(pl + 2) << 16);
        lo32 = (u & 0xFFFFFFu) << 12;
        hi32 = (u & 0xFFFFFFu) >> 20;
    } else {
        const int bit0 = lane * 24 - 12, h0 = bit0 >> 4, sh = bit0 & 15;
        const uint32_t w0 = d_ld16(pl + h0 * 2) | (d_ld16(pl + h0 * 2 + 2) << 16);
        const uint32_t w1 = d_ld16(pl + h0 * 2 + 4);
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
        lo32 = __funnelshift_r(w0, w1, sh);
#else
        lo32 = sh ? ((w0 >> sh) | (w1 << (32 - sh))) : w0;
#endif
        hi32 = w1 >> sh;
    }
    e[0] = lo32 & 63u;
    e[1] = (lo32 >> 6) & 63u;
    e[2] = (lo32 >> 12) & 63u;
    e[3] = (lo32 >> 18) & 63u;
    e[4] = (lo32 >> 24) & 63u;
    e[5] = ((lo32 >> 30) | (hi32 << 2)) & 63u;
}

template <int C, bool UseLdsPairLut>
__device__ __forceinline__ void d_load_sb_and_unpack8(
        const uint8_t* blk, int lane, const void* s_lut, float& eff, uint32_t& w0, uint32_t& w1) {
    const int g = lane >> 3;
    constexpr float kSM = (C == 4) ? 0.5f : 1.0f;
    const float d = __half2float(__ushort_as_half(static_cast<unsigned short>(d_ld16(blk))));
    eff = d * d_div255(static_cast<uint32_t>(blk[2 + g])) * kSM;

    if constexpr (C == 11) {
        const uint32_t v = d_ld16(blk + 6 + 2 * lane);
        d_e8p12_unpack8_fast(v, c_d_e8p12_tab_x2, w0, w1);
    } else if constexpr (C == 12) {
        if constexpr (UseLdsPairLut) {
            const uint16_t* s_pair = static_cast<const uint16_t*>(s_lut);
            uint32_t e[6];
            d_qtip_extract_e5_32(blk + 6, lane, e);
            const uint32_t u0 = ((((e[0] << 5) | e[1]) & 0xFFu) << 5) | e[2];
            const uint32_t u1 = ((((e[1] << 5) | e[2]) & 0xFFu) << 5) | e[3];
            const uint32_t u2 = ((((e[2] << 5) | e[3]) & 0xFFu) << 5) | e[4];
            const uint32_t u3 = ((((e[3] << 5) | e[4]) & 0xFFu) << 5) | e[5];
            w0 = static_cast<uint32_t>(s_pair[u0]) | (static_cast<uint32_t>(s_pair[u1]) << 16);
            w1 = static_cast<uint32_t>(s_pair[u2]) | (static_cast<uint32_t>(s_pair[u3]) << 16);
        } else {
            // 256B constant scalar LUT: 0 B LDS, 0 L0 thrash
            dense_unpack8<12>(blk, lane, reinterpret_cast<const uint32_t*>(c_d_qtip_lut), w0, w1);
        }
    } else if constexpr (C == 13) {
        if constexpr (UseLdsPairLut) {
            const uint16_t* s_pair = static_cast<const uint16_t*>(s_lut);
            uint32_t e[6];
            d_qtip_extract_e6_32(blk + 6, lane, e);
            const uint32_t u0 = ((e[0] & 3u) << 12) | (e[1] << 6) | e[2];
            const uint32_t u1 = ((e[1] & 3u) << 12) | (e[2] << 6) | e[3];
            const uint32_t u2 = ((e[2] & 3u) << 12) | (e[3] << 6) | e[4];
            const uint32_t u3 = ((e[3] & 3u) << 12) | (e[4] << 6) | e[5];
            w0 = static_cast<uint32_t>(s_pair[u0]) | (static_cast<uint32_t>(s_pair[u1]) << 16);
            w1 = static_cast<uint32_t>(s_pair[u2]) | (static_cast<uint32_t>(s_pair[u3]) << 16);
        } else {
            dense_unpack8<13>(blk, lane, reinterpret_cast<const uint32_t*>(c_d_qtip_lut), w0, w1);
        }
    } else if constexpr (C == 4) {
        d_s4k_unpack8_s8(blk, lane, w0, w1);
    } else {
        dense_unpack8<C>(blk, lane, static_cast<const uint32_t*>(s_lut), w0, w1);
    }
}

template <int C, bool UseLdsPairLut>
__host__ __device__ constexpr size_t d_lut_bytes() {
    return (C == 11) ? 0
         : (C == 12) ? (UseLdsPairLut ? (8192 * sizeof(uint16_t)) : 0)
         : (C == 13) ? (UseLdsPairLut ? (16384 * sizeof(uint16_t)) : 0)
         : 0;
}

template <int C, bool UseLdsPairLut>
__device__ __forceinline__ void d_fill_codec_lut(void* s_lut, int tid, int nt) {
    if constexpr (C == 12 && UseLdsPairLut) {
        d_fill_pair_lut_u4(static_cast<uint16_t*>(s_lut), g_d_qtip25_pair_lut, 8192, tid, nt);
        __syncthreads();
    } else if constexpr (C == 13 && UseLdsPairLut) {
        d_fill_pair_lut_u4(static_cast<uint16_t*>(s_lut), g_d_qtip30_pair_lut, 16384, tid, nt);
        __syncthreads();
    }
}

// ZERO-LDS, ZERO-__syncthreads(), ZERO-shuffle direct decode GEMV (max occupancy on RDNA4!)
template <int C, int RB>
__global__ void __launch_bounds__(128) k_odce8_dense_gemv_q8_nolut(
        const uint8_t* __restrict__ W, int rows, int K,
        const strata::ling32::gpu::Q8Blk* __restrict__ x_q8,
        float* __restrict__ out, int accumulate) {
    const int tid  = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int row0 = (static_cast<int>(blockIdx.x) * 4 + warp) * RB;
    if (row0 >= rows) return;
    const int g = lane >> 3;
    const int in_g = (lane & 7) * 8;
    const int nsb = K >> 8;
    constexpr size_t kSbB = static_cast<size_t>(sb_bytes(C));
    const size_t row_bytes = static_cast<size_t>(nsb) * kSbB;

    float acc[RB];
#pragma unroll
    for (int r = 0; r < RB; ++r) acc[r] = 0.0f;

#pragma unroll 2
    for (int sb = 0; sb < nsb; ++sb) {
        const auto& xb = x_q8[sb * 4 + g];
        const int2 xq = *reinterpret_cast<const int2*>(xb.qs + in_g);
        const float xs = xb.d;
#pragma unroll
        for (int r = 0; r < RB; ++r) {
            const int row = row0 + r;
            if (RB > 1 && row >= rows) continue;
            const uint8_t* blk = W + static_cast<size_t>(row) * row_bytes + static_cast<size_t>(sb) * kSbB;
            float eff;
            uint32_t w0, w1;
            d_load_sb_and_unpack8<C, false>(blk, lane, nullptr, eff, w0, w1);
            int isum = d_dp4a(static_cast<int>(w0), xq.x, 0);
            isum = d_dp4a(static_cast<int>(w1), xq.y, isum);
            acc[r] = fmaf(eff * xs, static_cast<float>(isum), acc[r]);
        }
    }
#pragma unroll
    for (int r = 0; r < RB; ++r) {
        const int row = row0 + r;
        if (RB > 1 && row >= rows) continue;
        const float v = d_warp_sum(acc[r]);
        if (lane == 0) out[row] = accumulate ? (out[row] + v) : v;
    }
}

// Fast Direct Decode GEMV (N == 1, full occupancy, tiny LDS + coalesced wave32 superblock load)
template <int C>
__global__ void __launch_bounds__(128) k_odce8_dense_gemv_q8_fast(
        const uint8_t* __restrict__ W, int rows, int K,
        const strata::ling32::gpu::Q8Blk* __restrict__ x_q8,
        float* __restrict__ out, int accumulate) {
    __shared__ __align__(16) uint32_t s_tab[512];
    const int tid  = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    d_fill_codec_lut<C, false>(s_tab, tid, 128);
    const int row = static_cast<int>(blockIdx.x) * 4 + warp;
    if (row >= rows) return;

    const int g = lane >> 3;
    const int in_g = (lane & 7) * 8;
    const int nsb = K >> 8;
    constexpr size_t kSbB = static_cast<size_t>(sb_bytes(C));
    const uint8_t* row_ptr = W + static_cast<size_t>(row) * static_cast<size_t>(nsb) * kSbB;
    float acc = 0.0f;
#pragma unroll 2
    for (int sb = 0; sb < nsb; ++sb) {
        const auto& xb = x_q8[sb * 4 + g];
        const int x0 = *reinterpret_cast<const int*>(xb.qs + in_g);
        const int x1 = *reinterpret_cast<const int*>(xb.qs + in_g + 4);
        const float xd = xb.d;
        float eff;
        uint32_t w0, w1;
        d_load_sb_and_unpack8<C, false>(row_ptr + static_cast<size_t>(sb) * kSbB, lane, s_tab, eff, w0, w1);
        int isum = d_dp4a(static_cast<int>(w0), x0, 0);
        isum = d_dp4a(static_cast<int>(w1), x1, isum);
        acc = fmaf(eff * xd, static_cast<float>(isum), acc);
    }
    const float s = d_warp_sum(acc);
    if (lane == 0) {
        float& dst = out[row];
        dst = accumulate ? (dst + s) : s;
    }
}

// Persistent Grid-Stride Decode GEMV (N == 1) with LDS pair-LUT + coalesced wave32 superblock load
template <int C, int RB, bool UseLdsPairLut>
__global__ void __launch_bounds__(128) k_odce8_dense_gemv_q8_persist(
        const uint8_t* __restrict__ W, int rows, int K,
        const strata::ling32::gpu::Q8Blk* __restrict__ x_q8,
        float* __restrict__ out, int out_stride, int accumulate) {
    extern __shared__ __align__(16) uint8_t smem_raw[];
    void* s_lut = smem_raw;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    d_fill_codec_lut<C, UseLdsPairLut>(s_lut, tid, 128);

    const int g = lane >> 3;
    const int in_g = (lane & 7) * 8;
    const int nsb = K >> 8;
    const int k_q8 = K >> 6;
    constexpr size_t kSbB = static_cast<size_t>(sb_bytes(C));
    const size_t row_bytes = static_cast<size_t>(nsb) * kSbB;
    const int step = static_cast<int>(gridDim.x) * 4 * RB;

    for (int row0 = (static_cast<int>(blockIdx.x) * 4 + warp) * RB; row0 < rows; row0 += step) {
        float acc[RB];
#pragma unroll
        for (int r = 0; r < RB; ++r) acc[r] = 0.0f;

        for (int sb = 0; sb < nsb; ++sb) {
            const auto& xb = x_q8[sb * 4 + g];
            const int x0 = *reinterpret_cast<const int*>(xb.qs + in_g);
            const int x1 = *reinterpret_cast<const int*>(xb.qs + in_g + 4);
            const float xd = xb.d;
#pragma unroll
            for (int r = 0; r < RB; ++r) {
                const int row = row0 + r;
                if (row >= rows) continue;
                const uint8_t* blk = W + static_cast<size_t>(row) * row_bytes + static_cast<size_t>(sb) * kSbB;
                float eff;
                uint32_t w0, w1;
                d_load_sb_and_unpack8<C, UseLdsPairLut>(blk, lane, s_lut, eff, w0, w1);
                int isum = d_dp4a(static_cast<int>(w0), x0, 0);
                isum = d_dp4a(static_cast<int>(w1), x1, isum);
                acc[r] = fmaf(eff * xd, static_cast<float>(isum), acc[r]);
            }
        }

#pragma unroll
        for (int r = 0; r < RB; ++r) {
            const int row = row0 + r;
            if (row >= rows) continue;
            const float s = d_warp_sum(acc[r]);
            if (lane == 0) {
                float& dst = out[row];
                dst = accumulate ? (dst + s) : s;
            }
        }
    }
}

// LDS-Tiled Coalesced RDNA4/RDNA3 INT8 WMMA GEMM:
// Supports 32x64 (128t), 32x128 (256t), 64x128 (256t, 4 C-tiles/w), and 128x128 (256t, 8 C-tiles/w)!
template <int C, int BM, int BN, int WM_TILES, int WN_TILES, bool UseLdsPairLut>
__global__ void __launch_bounds__((BM / (16 * WM_TILES)) * (BN / (16 * WN_TILES)) * 32) k_odce8_dense_wmma_tiled(
        const uint8_t* __restrict__ W, int rows, int K,
        const strata::ling32::gpu::Q8Blk* __restrict__ x_q8, int N,
        float* __restrict__ out, int out_stride, int accumulate) {
#if STRATA_DENSE_WMMA_AVAIL
    constexpr int kWarpsM = BM / (16 * WM_TILES);
    constexpr int kWarpsN = BN / (16 * WN_TILES);
    constexpr int kWarps  = kWarpsM * kWarpsN;
    constexpr int kBS     = kWarps * 32;

    constexpr int kGChunk = 1;
    extern __shared__ __align__(16) uint8_t smem_raw[];
    int8_t* s_w   = reinterpret_cast<int8_t*>(smem_raw);
    int8_t* s_xq  = s_w + (4 * BM * 72);
    float*  s_eff = reinterpret_cast<float*>(s_xq + (kGChunk * BN * 72));
    float*  s_xs  = s_eff + (4 * BM);
    void*   s_lut = reinterpret_cast<void*>(s_xs + (kGChunk * BN));

    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g_l  = lane >> 3;
    const int in_g = (lane & 7) * 8;
    d_fill_codec_lut<C, UseLdsPairLut>(s_lut, tid, kBS);

    const int wm = warp / kWarpsN;
    const int wn = warp % kWarpsN;
    const int l16 = lane & 15;
    const int half_id = lane >> 4;
    const int row_base = static_cast<int>(blockIdx.x) * BM;
    const int t_base   = static_cast<int>(blockIdx.y) * BN;

    const int nsb = K >> 8;
    const int k_q8 = K >> 6;
    constexpr size_t kSbB = static_cast<size_t>(sb_bytes(C));
    const size_t row_bytes = static_cast<size_t>(nsb) * kSbB;

    float c[WM_TILES][WN_TILES][8];
#pragma unroll
    for (int mi = 0; mi < WM_TILES; ++mi) {
#pragma unroll
        for (int ni = 0; ni < WN_TILES; ++ni) {
#pragma unroll
            for (int l = 0; l < 8; ++l) c[mi][ni][l] = 0.0f;
        }
    }

    for (int sb = 0; sb < nsb; ++sb) {
        // Phase A: each warp decodes 1 contiguous row per iteration -> 100% coalesced W loads
        for (int r = warp; r < BM; r += kWarps) {
            const int gr = row_base + r;
            if (gr < rows) {
                const uint8_t* blk = W + static_cast<size_t>(gr) * row_bytes + static_cast<size_t>(sb) * kSbB;
                float eff;
                uint32_t w0, w1;
                d_load_sb_and_unpack8<C, UseLdsPairLut>(blk, lane, s_lut, eff, w0, w1);
                *reinterpret_cast<uint2*>(s_w + ((g_l * BM + r) * 72) + in_g) = make_uint2(w0, w1);
                if ((lane & 7) == 0) s_eff[g_l * BM + r] = eff;
            } else {
                *reinterpret_cast<uint2*>(s_w + ((g_l * BM + r) * 72) + in_g) = make_uint2(0u, 0u);
                if ((lane & 7) == 0) s_eff[g_l * BM + r] = 0.0f;
            }
        }
        __syncthreads();

#pragma unroll
        for (int g0 = 0; g0 < 4; g0 += kGChunk) {
            // Phase B: coalesced 8-byte uint2 loads of kGChunk * BN * 64 B into s_xq
            for (int c_g = 0; c_g < kGChunk; ++c_g) {
                const int g_ld = g0 + c_g;
                const int q8_off = sb * 4 + g_ld;
                int8_t* s_xq_g = s_xq + c_g * BN * 72;
                float*  s_xs_g = s_xs + c_g * BN;
                for (int idx = tid; idx < BN * 8; idx += kBS) {
                    const int tok_l = idx >> 3;
                    const int u2_l  = idx & 7;
                    const int gt = t_base + tok_l;
                    uint2 val = make_uint2(0u, 0u);
                    if (gt < N) {
                        const auto& xb = x_q8[static_cast<size_t>(gt) * k_q8 + q8_off];
                        val = *reinterpret_cast<const uint2*>(xb.qs + u2_l * 8);
                    }
                    *reinterpret_cast<uint2*>(s_xq_g + tok_l * 72 + u2_l * 8) = val;
                }
                if (tid < BN) {
                    const int gt = t_base + tid;
                    s_xs_g[tid] = (gt < N) ? x_q8[static_cast<size_t>(gt) * k_q8 + q8_off].d : 0.0f;
                }
            }
            __syncthreads();

            // Phase C: pure LDS -> WMMA compute across kGChunk groups per barrier
            const int w_r_base = wm * (16 * WM_TILES);
            const int w_t_base = wn * (16 * WN_TILES);
#pragma unroll
            for (int c_g = 0; c_g < kGChunk; ++c_g) {
                const int g = g0 + c_g;
                const int8_t* s_xq_g = s_xq + c_g * BN * 72;
                const float*  s_xs_g = s_xs + c_g * BN;
                float er_tab[WM_TILES][8];
#pragma unroll
                for (int mi = 0; mi < WM_TILES; ++mi) {
                    const int mr = g * BM + w_r_base + mi * 16;
#pragma unroll
                    for (int l = 0; l < 8; ++l) {
                        er_tab[mi][l] = s_eff[mr + d_wmma_row_off(l, half_id)];
                    }
                }
#if defined(STRATA_DENSE_WMMA_GFX12)
                d_i32x2_t a_frag[WM_TILES][4];
#pragma unroll
                for (int mi = 0; mi < WM_TILES; ++mi) {
                    const int8_t* ap = s_w + ((g * BM + w_r_base + mi * 16 + l16) * 72) + half_id * 8;
#pragma unroll
                    for (int step = 0; step < 4; ++step) {
                        a_frag[mi][step] = *reinterpret_cast<const d_i32x2_t*>(ap + step * 16);
                    }
                }
#pragma unroll
                for (int ni = 0; ni < WN_TILES; ++ni) {
                    const int tn = w_t_base + ni * 16 + l16;
                    const float xsn = s_xs_g[tn];
                    const int8_t* bp = s_xq_g + tn * 72 + half_id * 8;
                    d_i32x8_t blk_c[WM_TILES];
#pragma unroll
                    for (int mi = 0; mi < WM_TILES; ++mi) blk_c[mi] = d_i32x8_t{0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll
                    for (int step = 0; step < 4; ++step) {
                        const d_i32x2_t b_frag = *reinterpret_cast<const d_i32x2_t*>(bp + step * 16);
#pragma unroll
                        for (int mi = 0; mi < WM_TILES; ++mi) {
                            blk_c[mi] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, a_frag[mi][step], true, b_frag, blk_c[mi], false);
                        }
                    }
#pragma unroll
                    for (int mi = 0; mi < WM_TILES; ++mi) {
#pragma unroll
                        for (int l = 0; l < 8; ++l) {
                            c[mi][ni][l] = fmaf(static_cast<float>(blk_c[mi][l]), er_tab[mi][l] * xsn, c[mi][ni][l]);
                        }
                    }
                }
#else
#pragma unroll
                for (int ni = 0; ni < WN_TILES; ++ni) {
                    const int tn = w_t_base + ni * 16 + l16;
                    const float xsn = s_xs_g[tn];
                    const int8_t* bp = s_xq_g + tn * 72;
                    d_i32x8_t blk_c[WM_TILES];
#pragma unroll
                    for (int mi = 0; mi < WM_TILES; ++mi) blk_c[mi] = d_i32x8_t{0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll
                    for (int step = 0; step < 4; ++step) {
                        const uint2* bp2 = reinterpret_cast<const uint2*>(bp + step * 16);
                        const uint2 b0 = bp2[0], b1 = bp2[1];
                        const d_i32x4_t b_frag = { static_cast<int>(b0.x), static_cast<int>(b0.y), static_cast<int>(b1.x), static_cast<int>(b1.y) };
#pragma unroll
                        for (int mi = 0; mi < WM_TILES; ++mi) {
                            const int8_t* ap = s_w + ((g * BM + w_r_base + mi * 16 + l16) * 72) + step * 16;
                            const uint2* ap2 = reinterpret_cast<const uint2*>(ap);
                            const uint2 a0 = ap2[0], a1 = ap2[1];
                            const d_i32x4_t a_frag = { static_cast<int>(a0.x), static_cast<int>(a0.y), static_cast<int>(a1.x), static_cast<int>(a1.y) };
                            blk_c[mi] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a_frag, true, b_frag, blk_c[mi], false);
                        }
                    }
#pragma unroll
                    for (int mi = 0; mi < WM_TILES; ++mi) {
#pragma unroll
                        for (int l = 0; l < 8; ++l) {
                            c[mi][ni][l] = fmaf(static_cast<float>(blk_c[mi][l]), er_tab[mi][l] * xsn, c[mi][ni][l]);
                        }
                    }
                }
#endif
            }
            __syncthreads();
        }
    }

    const int w_r_base = row_base + wm * (16 * WM_TILES);
    const int w_t_base = t_base + wn * (16 * WN_TILES);
#pragma unroll
    for (int ni = 0; ni < WN_TILES; ++ni) {
        const int ti = w_t_base + ni * 16 + l16;
        if (ti < N) {
#pragma unroll
            for (int mi = 0; mi < WM_TILES; ++mi) {
                const int r_base_m = w_r_base + mi * 16;
                float* dst_row = out + static_cast<size_t>(ti) * out_stride + r_base_m;
#pragma unroll
                for (int l = 0; l < 8; ++l) {
                    const int r_off = d_wmma_row_off(l, half_id);
                    if (r_base_m + r_off < rows) {
                        dst_row[r_off] = accumulate ? (dst_row[r_off] + c[mi][ni][l]) : c[mi][ni][l];
                    }
                }
            }
        }
    }
#else
    (void)W; (void)rows; (void)K; (void)x_q8; (void)N; (void)out; (void)out_stride; (void)accumulate;
#endif
}

// =========================================================================
// NVIDIA Tensor Core INT8 IMMA (mma.sync.aligned.m16n8k32 / sm_75 4x m8n8k16)
// =========================================================================
__device__ __forceinline__ void d_cuda_mma16832_s8(int (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
#if !defined(STRATA_USE_HIP) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
#elif !defined(STRATA_USE_HIP) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
    asm volatile("mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%0,%1}, {%2}, {%3}, {%0,%1};\n"
                 : "+r"(d[0]), "+r"(d[1]) : "r"(a[0]), "r"(b0));
    asm volatile("mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%0,%1}, {%2}, {%3}, {%0,%1};\n"
                 : "+r"(d[2]), "+r"(d[3]) : "r"(a[1]), "r"(b0));
    asm volatile("mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%0,%1}, {%2}, {%3}, {%0,%1};\n"
                 : "+r"(d[0]), "+r"(d[1]) : "r"(a[2]), "r"(b1));
    asm volatile("mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%0,%1}, {%2}, {%3}, {%0,%1};\n"
                 : "+r"(d[2]), "+r"(d[3]) : "r"(a[3]), "r"(b1));
#else
    (void)d; (void)a; (void)b0; (void)b1;
#endif
}

template <int C, int BM, int BN, int WM_TILES, int WN_TILES, bool UseLdsPairLut>
__global__ void __launch_bounds__((BM / (16 * WM_TILES)) * (BN / (8 * WN_TILES)) * 32) k_odce8_dense_imma_tiled(
        const uint8_t* __restrict__ W, int rows, int K,
        const strata::ling32::gpu::Q8Blk* __restrict__ x_q8, int N,
        float* __restrict__ out, int out_stride, int accumulate) {
#if !defined(STRATA_USE_HIP) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
    constexpr int kWarpsM = BM / (16 * WM_TILES);
    constexpr int kWarpsN = BN / (8 * WN_TILES);
    constexpr int kWarps  = kWarpsM * kWarpsN;
    constexpr int kBS     = kWarps * 32;

    extern __shared__ __align__(16) uint8_t smem_raw[];
    int8_t* s_w   = reinterpret_cast<int8_t*>(smem_raw);
    int8_t* s_xq  = s_w + (4 * BM * 72);
    float*  s_eff = reinterpret_cast<float*>(s_xq + (BN * 72));
    float*  s_xs  = s_eff + (4 * BM);
    void*   s_lut = reinterpret_cast<void*>(s_xs + BN);

    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g_l  = lane >> 3;
    const int in_g = (lane & 7) * 8;
    d_fill_codec_lut<C, UseLdsPairLut>(s_lut, tid, kBS);

    const int wm = warp / kWarpsN;
    const int wn = warp % kWarpsN;
    const int group_id = lane >> 2;
    const int tid_in_grp = lane & 3;
    const int row_base = static_cast<int>(blockIdx.x) * BM;
    const int t_base   = static_cast<int>(blockIdx.y) * BN;

    const int nsb = K >> 8;
    const int k_q8 = K >> 6;
    constexpr size_t kSbB = static_cast<size_t>(sb_bytes(C));
    const size_t row_bytes = static_cast<size_t>(nsb) * kSbB;

    float c[WM_TILES][WN_TILES][4];
#pragma unroll
    for (int mi = 0; mi < WM_TILES; ++mi) {
#pragma unroll
        for (int ni = 0; ni < WN_TILES; ++ni) {
            c[mi][ni][0] = 0.0f; c[mi][ni][1] = 0.0f;
            c[mi][ni][2] = 0.0f; c[mi][ni][3] = 0.0f;
        }
    }

    for (int sb = 0; sb < nsb; ++sb) {
        for (int r = warp; r < BM; r += kWarps) {
            const int gr = row_base + r;
            if (gr < rows) {
                const uint8_t* blk = W + static_cast<size_t>(gr) * row_bytes + static_cast<size_t>(sb) * kSbB;
                float eff;
                uint32_t w0, w1;
                d_load_sb_and_unpack8<C, UseLdsPairLut>(blk, lane, s_lut, eff, w0, w1);
                *reinterpret_cast<uint2*>(s_w + ((g_l * BM + r) * 72) + in_g) = make_uint2(w0, w1);
                if ((lane & 7) == 0) s_eff[g_l * BM + r] = eff;
            } else {
                *reinterpret_cast<uint2*>(s_w + ((g_l * BM + r) * 72) + in_g) = make_uint2(0u, 0u);
                if ((lane & 7) == 0) s_eff[g_l * BM + r] = 0.0f;
            }
        }
        __syncthreads();

#pragma unroll
        for (int g = 0; g < 4; ++g) {
            const int q8_off = sb * 4 + g;
            for (int idx = tid; idx < BN * 8; idx += kBS) {
                const int tok_l = idx >> 3;
                const int u2_l  = idx & 7;
                const int gt = t_base + tok_l;
                uint2 val = make_uint2(0u, 0u);
                if (gt < N) {
                    const auto& xb = x_q8[static_cast<size_t>(gt) * k_q8 + q8_off];
                    val = *reinterpret_cast<const uint2*>(xb.qs + u2_l * 8);
                }
                *reinterpret_cast<uint2*>(s_xq + tok_l * 72 + u2_l * 8) = val;
            }
            if (tid < BN) {
                const int gt = t_base + tid;
                s_xs[tid] = (gt < N) ? x_q8[static_cast<size_t>(gt) * k_q8 + q8_off].d : 0.0f;
            }
            __syncthreads();

            const int w_r_base = wm * (16 * WM_TILES);
            const int w_t_base = wn * (8 * WN_TILES);
            const int k_col0 = tid_in_grp * 4;
#pragma unroll
            for (int ni = 0; ni < WN_TILES; ++ni) {
                const int c0 = w_t_base + ni * 8;
                const int tn = c0 + group_id;
                const float xs0 = s_xs[c0 + tid_in_grp * 2 + 0];
                const float xs1 = s_xs[c0 + tid_in_grp * 2 + 1];
                int acc[WM_TILES][4];
#pragma unroll
                for (int mi = 0; mi < WM_TILES; ++mi) {
                    acc[mi][0] = 0; acc[mi][1] = 0; acc[mi][2] = 0; acc[mi][3] = 0;
                }
#pragma unroll
                for (int k_off = 0; k_off < 64; k_off += 32) {
                    const int8_t* bp = s_xq + tn * 72 + k_off + k_col0;
                    const uint32_t b0 = *reinterpret_cast<const uint32_t*>(bp);
                    const uint32_t b1 = *reinterpret_cast<const uint32_t*>(bp + 16);
#pragma unroll
                    for (int mi = 0; mi < WM_TILES; ++mi) {
                        const int r_a0 = g * BM + w_r_base + mi * 16 + group_id;
                        const int8_t* ap0 = s_w + r_a0 * 72 + k_off + k_col0;
                        const int8_t* ap1 = s_w + (r_a0 + 8) * 72 + k_off + k_col0;
                        uint32_t a[4];
                        a[0] = *reinterpret_cast<const uint32_t*>(ap0);
                        a[1] = *reinterpret_cast<const uint32_t*>(ap1);
                        a[2] = *reinterpret_cast<const uint32_t*>(ap0 + 16);
                        a[3] = *reinterpret_cast<const uint32_t*>(ap1 + 16);
                        d_cuda_mma16832_s8(acc[mi], a, b0, b1);
                    }
                }
#pragma unroll
                for (int mi = 0; mi < WM_TILES; ++mi) {
                    const int er_base = g * BM + w_r_base + mi * 16 + group_id;
                    const float er0 = s_eff[er_base];
                    const float er1 = s_eff[er_base + 8];
                    c[mi][ni][0] = fmaf(static_cast<float>(acc[mi][0]), er0 * xs0, c[mi][ni][0]);
                    c[mi][ni][1] = fmaf(static_cast<float>(acc[mi][1]), er0 * xs1, c[mi][ni][1]);
                    c[mi][ni][2] = fmaf(static_cast<float>(acc[mi][2]), er1 * xs0, c[mi][ni][2]);
                    c[mi][ni][3] = fmaf(static_cast<float>(acc[mi][3]), er1 * xs1, c[mi][ni][3]);
                }
            }
            __syncthreads();
        }
    }

    const int w_r_base = row_base + wm * (16 * WM_TILES);
    const int w_t_base = t_base + wn * (8 * WN_TILES);
#pragma unroll
    for (int ni = 0; ni < WN_TILES; ++ni) {
        const int t0 = w_t_base + ni * 8 + tid_in_grp * 2;
        const int t1 = t0 + 1;
#pragma unroll
        for (int mi = 0; mi < WM_TILES; ++mi) {
            const int r0 = w_r_base + mi * 16 + group_id;
            const int r1 = r0 + 8;
            if (t0 < N) {
                if (r0 < rows) { float& d = out[static_cast<size_t>(t0) * out_stride + r0]; d = accumulate ? (d + c[mi][ni][0]) : c[mi][ni][0]; }
                if (r1 < rows) { float& d = out[static_cast<size_t>(t0) * out_stride + r1]; d = accumulate ? (d + c[mi][ni][2]) : c[mi][ni][2]; }
            }
            if (t1 < N) {
                if (r0 < rows) { float& d = out[static_cast<size_t>(t1) * out_stride + r0]; d = accumulate ? (d + c[mi][ni][1]) : c[mi][ni][1]; }
                if (r1 < rows) { float& d = out[static_cast<size_t>(t1) * out_stride + r1]; d = accumulate ? (d + c[mi][ni][3]) : c[mi][ni][3]; }
            }
        }
    }
#else
    (void)W; (void)rows; (void)K; (void)x_q8; (void)N; (void)out; (void)out_stride; (void)accumulate;
#endif
}

template <int C, int BM, int BN, int WM_TILES, int WN_TILES, bool UseLdsPairLut>
void launch_dense_imma_cfg(const uint8_t* W, int rows, int K,
                           const strata::ling32::gpu::Q8Blk* x_q8, int N,
                           float* out, int out_stride, int accumulate, cudaStream_t s) {
    constexpr int kThr = (BM / (16 * WM_TILES)) * (BN / (8 * WN_TILES)) * 32;
    constexpr size_t kLut = d_lut_bytes<C, UseLdsPairLut>();
    constexpr size_t kSmem = (4 * BM * 72) + (BN * 72) + (4 * BM + BN) * sizeof(float) + kLut;
    static_assert(kSmem <= 65536, "SMEM exceeds 64 KiB limit");
    static std::atomic<int> attr_state[64]{};
    if constexpr (kSmem > 48 * 1024) {
        int dev = 0;
        if (cudaGetDevice(&dev) == cudaSuccess && dev >= 0 && dev < 64) {
            int st = attr_state[dev].load(std::memory_order_relaxed);
            if (st == 0) {
                const cudaError_t ae = cudaFuncSetAttribute(
                    reinterpret_cast<const void*>(k_odce8_dense_imma_tiled<C, BM, BN, WM_TILES, WN_TILES, UseLdsPairLut>),
                    cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(kSmem));
                if (ae == cudaSuccess) {
                    st = 1;
                } else {
                    (void)cudaGetLastError();
                    st = -1;
                }
                attr_state[dev].store(st, std::memory_order_relaxed);
            }
            if (st < 0) {
                if constexpr (UseLdsPairLut) {
                    launch_dense_imma_cfg<C, BM, BN, WM_TILES, WN_TILES, false>(
                        W, rows, K, x_q8, N, out, out_stride, accumulate, s);
                }
                return;
            }
        }
    }
    const dim3 grid(static_cast<unsigned>((rows + BM - 1) / BM), static_cast<unsigned>((N + BN - 1) / BN), 1u);
    k_odce8_dense_imma_tiled<C, BM, BN, WM_TILES, WN_TILES, UseLdsPairLut><<<grid, kThr, kSmem, s>>>(
        W, rows, K, x_q8, N, out, out_stride, accumulate);
}

template <int C, bool UseLdsPairLut>
void launch_dense_imma_tiled(const uint8_t* W, int rows, int K,
                             const strata::ling32::gpu::Q8Blk* x_q8, int N,
                             float* out, int out_stride, int accumulate, int tile_mode, cudaStream_t s) {
    if (N >= 96) {
        if (tile_mode == 2 && rows >= 128) {
            launch_dense_imma_cfg<C, 128, 128, 2, 8, false>(W, rows, K, x_q8, N, out, out_stride, accumulate, s);
        } else if (tile_mode >= 1 && rows >= 64) {
            launch_dense_imma_cfg<C, 64, 128, 1, 8, UseLdsPairLut>(W, rows, K, x_q8, N, out, out_stride, accumulate, s);
        } else {
            launch_dense_imma_cfg<C, 32, 128, 1, 4, UseLdsPairLut>(W, rows, K, x_q8, N, out, out_stride, accumulate, s);
        }
    } else {
        launch_dense_imma_cfg<C, 32, 64, 1, 4, UseLdsPairLut>(W, rows, K, x_q8, N, out, out_stride, accumulate, s);
    }
}

template <int C, int BM, int BN, int WM_TILES, int WN_TILES, bool UseLdsPairLut>
void launch_dense_wmma_cfg(const uint8_t* W, int rows, int K,
                           const strata::ling32::gpu::Q8Blk* x_q8, int N,
                           float* out, int out_stride, int accumulate, cudaStream_t s) {
    constexpr int kThr = (BM / (16 * WM_TILES)) * (BN / (16 * WN_TILES)) * 32;
    constexpr int kGChunk = 1;
    constexpr size_t kLut = d_lut_bytes<C, UseLdsPairLut>();
    constexpr size_t kSmem = (4 * BM * 72) + (kGChunk * BN * 72) + (4 * BM + kGChunk * BN) * sizeof(float) + kLut;
    static_assert(kSmem <= 65536, "LDS exceeds 64 KiB limit");
    static std::atomic<bool> attr_set[64]{};
    if constexpr (kSmem > 48 * 1024) {
        int dev = 0;
        if (cudaGetDevice(&dev) == cudaSuccess && dev >= 0 && dev < 64) {
            if (!attr_set[dev].load(std::memory_order_relaxed)) {
                const cudaError_t ae = cudaFuncSetAttribute(k_odce8_dense_wmma_tiled<C, BM, BN, WM_TILES, WN_TILES, UseLdsPairLut>,
                                                            cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(kSmem));
                if (ae == cudaSuccess) {
                    attr_set[dev].store(true, std::memory_order_relaxed);
                }
            }
        }
    }
    const dim3 grid(static_cast<unsigned>((rows + BM - 1) / BM),
                    static_cast<unsigned>((N + BN - 1) / BN), 1u);
    k_odce8_dense_wmma_tiled<C, BM, BN, WM_TILES, WN_TILES, UseLdsPairLut><<<grid, kThr, kSmem, s>>>(
        W, rows, K, x_q8, N, out, out_stride, accumulate);
}

template <int C, bool UseLdsPairLut>
void launch_dense_wmma_tiled(const uint8_t* W, int rows, int K,
                             const strata::ling32::gpu::Q8Blk* x_q8, int N,
                             float* out, int out_stride, int accumulate, int tile_mode, cudaStream_t s) {
    if (N >= 96) {
        if (tile_mode == 2 && rows >= 128) {
            // BM=128 never uses 16/32 KB LDS pair-LUT (exceeds 64 KB)
            launch_dense_wmma_cfg<C, 128, 128, 2, 4, false>(W, rows, K, x_q8, N, out, out_stride, accumulate, s);
        } else if (tile_mode >= 1 && rows >= 64) {
            launch_dense_wmma_cfg<C, 64, 128, 1, 4, UseLdsPairLut>(W, rows, K, x_q8, N, out, out_stride, accumulate, s);
        } else {
            launch_dense_wmma_cfg<C, 32, 128, 1, 2, UseLdsPairLut>(W, rows, K, x_q8, N, out, out_stride, accumulate, s);
        }
    } else {
        launch_dense_wmma_cfg<C, 32, 64, 1, 2, UseLdsPairLut>(W, rows, K, x_q8, N, out, out_stride, accumulate, s);
    }
}

template <int C, int NT_TILES>
__global__ void __launch_bounds__(128) k_odce8_dense_wmma_i8(
        const uint8_t* __restrict__ W, int rows, int K,
        const strata::ling32::gpu::Q8Blk* __restrict__ x_q8, int N,
        float* __restrict__ out, int out_stride, int accumulate) {
#if STRATA_DENSE_WMMA_AVAIL
    __shared__ __align__(16) uint32_t s_tab[dense_tab_u32(C)];
    dense_fill_tab<C>(s_tab, threadIdx.x, 128);

    const int warp_id = threadIdx.x >> 5;
    const int lane    = threadIdx.x & 31;
    const int l16     = lane & 15;
    const int half_id = lane >> 4;
    const int row_base = static_cast<int>(blockIdx.x) * 64 + warp_id * 16;
    const int my_row   = row_base + l16;
    const int row_safe = (my_row < rows) ? my_row : (rows - 1);

    const int t_block_base = static_cast<int>(blockIdx.y) * (16 * NT_TILES);
    int ts[NT_TILES];
    bool has_t[NT_TILES];
#pragma unroll
    for (int nt = 0; nt < NT_TILES; ++nt) {
        const int ti = t_block_base + nt * 16 + l16;
        ts[nt] = (ti < N) ? ti : -1;
        has_t[nt] = (t_block_base + nt * 16) < N;
    }

    const int nsb = K >> 8;
    const int k_q8 = K >> 6;
    constexpr size_t kSbB = static_cast<size_t>(sb_bytes(C));
    const uint8_t* wrow = W + static_cast<size_t>(row_safe) * static_cast<size_t>(nsb) * kSbB;

    float c[NT_TILES][8];
#pragma unroll
    for (int nt = 0; nt < NT_TILES; ++nt) {
#pragma unroll
        for (int l = 0; l < 8; ++l) c[nt][l] = 0.0f;
    }

    for (int sb = 0; sb < nsb; ++sb) {
        const uint8_t* blk = wrow + static_cast<size_t>(sb) * kSbB;
        const float d_row = (my_row < rows) ? __half2float(__ushort_as_half(static_cast<unsigned short>(d_ld16(blk)))) : 0.0f;
#pragma unroll
        for (int g = 0; g < 4; ++g) {
            const float eff_row = d_row * d_div255(blk[2 + g]) * d_wmma_scale_mul<C>();
            float er[8];
#pragma unroll
            for (int l = 0; l < 8; ++l) {
                er[l] = __shfl_sync(kFullD, eff_row, d_wmma_row_off(l, half_id));
            }
            const int q8_off = sb * 4 + g;
            float xs[NT_TILES];
#pragma unroll
            for (int nt = 0; nt < NT_TILES; ++nt) {
                xs[nt] = (ts[nt] >= 0) ? x_q8[static_cast<size_t>(ts[nt]) * k_q8 + q8_off].d : 0.0f;
            }
            d_i32x8_t blk_c[NT_TILES];
#pragma unroll
            for (int nt = 0; nt < NT_TILES; ++nt) {
                blk_c[nt] = d_i32x8_t{0, 0, 0, 0, 0, 0, 0, 0};
            }
#pragma unroll
            for (int step = 0; step < 4; ++step) {
                uint32_t w0 = 0, w1 = 0;
                d_wmma_unpack8_s8<C>(blk, g * 8 + step * 2 + half_id, s_tab, w0, w1);
#if defined(STRATA_DENSE_WMMA_GFX12)
                const d_i32x2_t a_frag = d_i32x2_t{static_cast<int>(w0), static_cast<int>(w1)};
#else
                const int p0 = __shfl_xor_sync(kFullD, static_cast<int>(w0), 16);
                const int p1 = __shfl_xor_sync(kFullD, static_cast<int>(w1), 16);
                const d_i32x4_t a_frag = half_id
                    ? d_i32x4_t{p0, p1, static_cast<int>(w0), static_cast<int>(w1)}
                    : d_i32x4_t{static_cast<int>(w0), static_cast<int>(w1), p0, p1};
#endif
                const int in_g = step * 16;
#pragma unroll
                for (int nt = 0; nt < NT_TILES; ++nt) {
                    if (!has_t[nt]) continue;
#if defined(STRATA_DENSE_WMMA_GFX12)
                    d_i32x2_t b_frag = d_i32x2_t{0, 0};
                    if (ts[nt] >= 0) {
                        const auto& xb = x_q8[static_cast<size_t>(ts[nt]) * k_q8 + q8_off];
                        b_frag = *reinterpret_cast<const d_i32x2_t*>(xb.qs + in_g + half_id * 8);
                    }
                    blk_c[nt] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, a_frag, true, b_frag, blk_c[nt], false);
#else
                    d_i32x4_t b_frag = d_i32x4_t{0, 0, 0, 0};
                    if (ts[nt] >= 0) {
                        const auto& xb = x_q8[static_cast<size_t>(ts[nt]) * k_q8 + q8_off];
                        b_frag = *reinterpret_cast<const d_i32x4_t*>(xb.qs + in_g);
                    }
                    blk_c[nt] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a_frag, true, b_frag, blk_c[nt], false);
#endif
                }
            }
#pragma unroll
            for (int nt = 0; nt < NT_TILES; ++nt) {
                if (!has_t[nt]) continue;
#pragma unroll
                for (int l = 0; l < 8; ++l) {
                    c[nt][l] = fmaf(static_cast<float>(blk_c[nt][l]), er[l] * xs[nt], c[nt][l]);
                }
            }
        }
    }

#pragma unroll
    for (int nt = 0; nt < NT_TILES; ++nt) {
        if (ts[nt] >= 0) {
            float* dst_row = out + static_cast<size_t>(ts[nt]) * out_stride + row_base;
#pragma unroll
            for (int l = 0; l < 8; ++l) {
                const int r_off = d_wmma_row_off(l, half_id);
                if (row_base + r_off < rows) {
                    dst_row[r_off] = accumulate ? (dst_row[r_off] + c[nt][l]) : c[nt][l];
                }
            }
        }
    }
#else
    (void)W; (void)rows; (void)K; (void)x_q8; (void)N; (void)out; (void)out_stride; (void)accumulate;
#endif
}

// LDS-Tiled NT=16 Q8 dp4a Dense Prefill (NVIDIA / RDNA2 / CDNA / non-WMMA fallback)
template <int C>
__global__ void __launch_bounds__(256) k_odce8_dense_dp4a_tiled(
        const uint8_t* __restrict__ W, int rows, int K,
        const strata::ling32::gpu::Q8Blk* __restrict__ x_q8, int N,
        float* __restrict__ out, int out_stride, int accumulate) {
    __shared__ __align__(16) uint32_t s_tab[dense_tab_u32(C)];
    __shared__ uint32_t s_xq[16][64];
    __shared__ float    s_xs[16][4];
    __shared__ float    s_xsum[16][4];
    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    dense_fill_tab<C>(s_tab, tid, 256);

    const int t_base = static_cast<int>(blockIdx.y) * 16;
    const int cnt = min(16, N - t_base);
    if (cnt <= 0) return;

    const int row  = static_cast<int>(blockIdx.x) * 8 + warp;
    const int nsb  = K >> 8;
    const int k_q8 = K >> 6;
    const int g    = lane >> 3;
    const int in_g = (lane & 7) * 8;
    constexpr size_t kSbB = static_cast<size_t>(sb_bytes(C));
    const uint8_t* wrow = W + static_cast<size_t>(min(row, rows - 1)) * static_cast<size_t>(nsb) * kSbB;

    float acc[16];
#pragma unroll
    for (int m = 0; m < 16; ++m) acc[m] = 0.0f;

    for (int sb = 0; sb < nsb; ++sb) {
        for (int m = warp; m < cnt; m += 8) {
            const auto& xb = x_q8[static_cast<size_t>(t_base + m) * k_q8 + sb * 4 + g];
            s_xq[m][lane * 2 + 0] = static_cast<uint32_t>(*reinterpret_cast<const int*>(xb.qs + in_g));
            s_xq[m][lane * 2 + 1] = static_cast<uint32_t>(*reinterpret_cast<const int*>(xb.qs + in_g + 4));
            if ((lane & 7) == 0) {
                s_xs[m][g] = xb.d;
                if constexpr (C == 4) s_xsum[m][g] = xb.s;
            }
        }
        __syncthreads();
        if (row < rows) {
            const uint8_t* blk = wrow + static_cast<size_t>(sb) * kSbB;
            const float eff = __half2float(__ushort_as_half(static_cast<unsigned short>(d_ld16(blk)))) * d_div255(blk[2 + g]);
            uint32_t w0 = 0, w1 = 0;
            dense_unpack8<C>(blk, lane, s_tab, w0, w1);
#pragma unroll
            for (int m = 0; m < 16; ++m) {
                if (m >= cnt) break;
                int isum = d_dp4a(static_cast<int>(w0), static_cast<int>(s_xq[m][lane * 2 + 0]), 0);
                isum = d_dp4a(static_cast<int>(w1), static_cast<int>(s_xq[m][lane * 2 + 1]), isum);
                if constexpr (C == 4) {
                    acc[m] = fmaf(eff, fmaf(s_xs[m][g], static_cast<float>(isum), -7.5f * s_xsum[m][g] * 0.125f), acc[m]);
                } else {
                    acc[m] = fmaf(eff * s_xs[m][g], static_cast<float>(isum), acc[m]);
                }
            }
        }
        __syncthreads();
    }

    if (row < rows) {
        for (int m = 0; m < cnt; ++m) {
            const float s = d_warp_sum(acc[m]);
            if (lane == 0) {
                float& dst = out[static_cast<size_t>(t_base + m) * out_stride + row];
                dst = accumulate ? (dst + s) : s;
            }
        }
    }
}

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
#if defined(STRATA_USE_HIP) && (defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || \
                                defined(__gfx1103__) || defined(__gfx1150__) || defined(__gfx1151__) || \
                                defined(__gfx1200__) || defined(__gfx1201__))
    return __builtin_amdgcn_sudot4(true, a, true, b, c, false);
#elif defined(STRATA_USE_HIP) || (defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 610)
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

template <int C, int NT, int RB, int BS = 256>
__global__ void __launch_bounds__(BS) k_odce8_dense_gemv_q8(
        const uint8_t* __restrict__ W, int rows, int K,
        const strata::ling32::gpu::Q8Blk* __restrict__ x_q8, int N,
        float* __restrict__ out, int out_stride, int accumulate) {
    __shared__ __align__(16) uint32_t s_tab[dense_tab_u32(C)];
    dense_fill_tab<C>(s_tab, threadIdx.x, BS);

    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    constexpr int kWarps = BS >> 5;
    const int g = lane >> 3;
    const int in_g = (lane & 7) * 8;
    const int nsb = K >> 8;
    const int k_q8 = K >> 6;
    const int row0 = (static_cast<int>(blockIdx.x) * kWarps + warp) * RB;
    const int t0 = static_cast<int>(blockIdx.y) * NT;
    if (row0 >= rows) return;

    constexpr size_t kSbB = static_cast<size_t>(sb_bytes(C));
    constexpr float kScaleMul = (C == 4) ? 0.5f : 1.0f;
    const size_t row_bytes = static_cast<size_t>(nsb) * kSbB;

    float acc[RB][NT];
#pragma unroll
    for (int r = 0; r < RB; ++r) {
#pragma unroll
        for (int t = 0; t < NT; ++t) acc[r][t] = 0.0f;
    }

#pragma unroll 2
    for (int sb = 0; sb < nsb; ++sb) {
        int x0[NT], x1[NT];
        float xd[NT];
#pragma unroll
        for (int t = 0; t < NT; ++t) {
            if (t0 + t < N) {
                const auto& xb = x_q8[static_cast<size_t>(t0 + t) * k_q8 + sb * 4 + g];
                x0[t] = *reinterpret_cast<const int*>(xb.qs + in_g);
                x1[t] = *reinterpret_cast<const int*>(xb.qs + in_g + 4);
                xd[t] = xb.d;
            } else {
                x0[t] = 0; x1[t] = 0; xd[t] = 0.0f;
            }
        }
#pragma unroll
        for (int r = 0; r < RB; ++r) {
            const int row = row0 + r;
            if (row >= rows) continue;
            const uint8_t* blk = W + static_cast<size_t>(row) * row_bytes + static_cast<size_t>(sb) * kSbB;
            const float D = __half2float(__ushort_as_half(static_cast<unsigned short>(d_ld16(blk))));
            const float eff = D * (static_cast<float>(blk[2 + g]) * (1.0f / 255.0f)) * kScaleMul;
            uint32_t w0, w1;
            if constexpr (C == 4) {
                d_s4k_unpack8_s8(blk, lane, w0, w1);
            } else {
                dense_unpack8<C>(blk, lane, s_tab, w0, w1);
            }
#pragma unroll
            for (int t = 0; t < NT; ++t) {
                int isum = d_dp4a(static_cast<int>(w0), x0[t], 0);
                isum = d_dp4a(static_cast<int>(w1), x1[t], isum);
                acc[r][t] = fmaf(eff * xd[t], static_cast<float>(isum), acc[r][t]);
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
    __shared__ __align__(16) uint32_t s_tab[dense_tab_u32(C)];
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

struct DenseCodecTune {
    int decode_mode = 0;      // 0=direct, 1=persist_rb1, 2=persist_rb2, 3=nolut_rb1, 4=nolut_rb2, 5=persist512_pairlut
    int decode_blocks = 256;  // persistent grid size when decode_mode > 0
    int decode_pairlut = 0;   // 1=LDS pair_lut (QTIP25/30), 0=256B LDS s_qlut
    int prefill_pairlut = 0;  // 1=LDS pair_lut (QTIP25/30), 0=256B LDS s_qlut
    int wmma_mode = 0;        // 0=tiled, 1=legacy
    int prefill_tile = 1;     // 0=32x128, 1=64x128 (2=128x128 disabled due to VGPR spilling)
    bool loaded = false;
};

static inline bool valid_dense_tune_fields(int dm, int blk, int dpl, int ppl, int wm, int pt) {
    return dm >= 0 && dm <= 7 &&
           blk >= 32 && blk <= 16384 &&
           (dpl == 0 || dpl == 1) &&
           (ppl == 0 || ppl == 1) &&
           (wm == 0 || wm == 1) &&
           (pt == 0 || pt == 1);
}

DenseCodecTune g_dense_tune[64][16];

DenseCodecTune default_dense_tune(int code, int cu_count) {
    DenseCodecTune t;
    const int base_blk = std::max(64, cu_count * 4);
    t.decode_mode = (code == 12 || code == 13) ? 5 : 4;
    t.decode_blocks = base_blk;
    t.decode_pairlut = (code == 12 || code == 13) ? 1 : 0;
    t.prefill_pairlut = 0;
    t.wmma_mode = 0;
    t.prefill_tile = 1;
    return t;
}

// =========================================================================
// Planar Q8 (int8_t x_q[N, K] + float x_sc[N, K/64]) Dense Kernels (T-035)
// 128-bit uint4 coalesced loads -> ~80 TFLOPS on RDNA4 (vs ~48 TFLOPS AoS)
// =========================================================================

template <int C, int RB>
__global__ void __launch_bounds__(128) k_odce8_dense_gemv_q8_nolut_planar(
        const uint8_t* __restrict__ W, int rows, int K,
        const int8_t* __restrict__ x_q, const float* __restrict__ x_sc,
        float* __restrict__ out, int accumulate) {
    const int tid  = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int row0 = (static_cast<int>(blockIdx.x) * 4 + warp) * RB;
    if (row0 >= rows) return;
    const int g = lane >> 3;
    const int nsb = K >> 8;
    constexpr size_t kSbB = static_cast<size_t>(sb_bytes(C));
    const size_t row_bytes = static_cast<size_t>(nsb) * kSbB;

    float acc[RB];
#pragma unroll
    for (int r = 0; r < RB; ++r) acc[r] = 0.0f;

#pragma unroll 2
    for (int sb = 0; sb < nsb; ++sb) {
        const int2 xq = *reinterpret_cast<const int2*>(x_q + sb * 256 + lane * 8);
        const float xs = x_sc[sb * 4 + g];
#pragma unroll
        for (int r = 0; r < RB; ++r) {
            const int row = row0 + r;
            if (RB > 1 && row >= rows) continue;
            const uint8_t* blk = W + static_cast<size_t>(row) * row_bytes + static_cast<size_t>(sb) * kSbB;
            float eff;
            uint32_t w0, w1;
            d_load_sb_and_unpack8<C, false>(blk, lane, nullptr, eff, w0, w1);
            int isum = d_dp4a(static_cast<int>(w0), xq.x, 0);
            isum = d_dp4a(static_cast<int>(w1), xq.y, isum);
            acc[r] = fmaf(eff * xs, static_cast<float>(isum), acc[r]);
        }
    }
#pragma unroll
    for (int r = 0; r < RB; ++r) {
        const int row = row0 + r;
        if (RB > 1 && row >= rows) continue;
        const float v = d_warp_sum(acc[r]);
        if (lane == 0) out[row] = accumulate ? (out[row] + v) : v;
    }
}

template <int C, int RB, bool UseLdsPairLut>
__global__ void __launch_bounds__(128) k_odce8_dense_gemv_q8_persist_planar(
        const uint8_t* __restrict__ W, int rows, int K,
        const int8_t* __restrict__ x_q, const float* __restrict__ x_sc,
        float* __restrict__ out, int accumulate) {
    extern __shared__ __align__(16) uint8_t smem_raw[];
    void* s_lut = smem_raw;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    d_fill_codec_lut<C, UseLdsPairLut>(s_lut, tid, 128);

    const int g = lane >> 3;
    const int nsb = K >> 8;
    constexpr size_t kSbB = static_cast<size_t>(sb_bytes(C));
    const size_t row_bytes = static_cast<size_t>(nsb) * kSbB;
    const int step = static_cast<int>(gridDim.x) * 4 * RB;

    for (int row0 = (static_cast<int>(blockIdx.x) * 4 + warp) * RB; row0 < rows; row0 += step) {
        float acc[RB];
#pragma unroll
        for (int r = 0; r < RB; ++r) acc[r] = 0.0f;
        for (int sb = 0; sb < nsb; ++sb) {
            const int2 xq = *reinterpret_cast<const int2*>(x_q + sb * 256 + lane * 8);
            const float xs = x_sc[sb * 4 + g];
#pragma unroll
            for (int r = 0; r < RB; ++r) {
                const int row = row0 + r;
                if (row >= rows) continue;
                const uint8_t* blk = W + static_cast<size_t>(row) * row_bytes + static_cast<size_t>(sb) * kSbB;
                float eff;
                uint32_t w0, w1;
                d_load_sb_and_unpack8<C, UseLdsPairLut>(blk, lane, s_lut, eff, w0, w1);
                int isum = d_dp4a(static_cast<int>(w0), xq.x, 0);
                isum = d_dp4a(static_cast<int>(w1), xq.y, isum);
                acc[r] = fmaf(eff * xs, static_cast<float>(isum), acc[r]);
            }
        }
#pragma unroll
        for (int r = 0; r < RB; ++r) {
            const int row = row0 + r;
            if (row >= rows) continue;
            const float v = d_warp_sum(acc[r]);
            if (lane == 0) out[row] = accumulate ? (out[row] + v) : v;
        }
    }
}

template <int C>
__global__ void __launch_bounds__(512) k_odce8_dense_gemv_q8_persist512_planar(
        const uint8_t* __restrict__ W, int rows, int K,
        const int8_t* __restrict__ x_q, const float* __restrict__ x_sc,
        float* __restrict__ out, int accumulate) {
    extern __shared__ __align__(16) uint8_t smem_raw[];
    void* s_lut = smem_raw;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    d_fill_codec_lut<C, true>(s_lut, tid, 512);

    const int g = lane >> 3;
    const int nsb = K >> 8;
    constexpr size_t kSbB = static_cast<size_t>(sb_bytes(C));
    const size_t row_bytes = static_cast<size_t>(nsb) * kSbB;
    const int step = static_cast<int>(gridDim.x) * 16;

    for (int row = static_cast<int>(blockIdx.x) * 16 + warp; row < rows; row += step) {
        float acc = 0.0f;
        for (int sb = 0; sb < nsb; ++sb) {
            const int2 xq = *reinterpret_cast<const int2*>(x_q + sb * 256 + lane * 8);
            const float xs = x_sc[sb * 4 + g];
            const uint8_t* blk = W + static_cast<size_t>(row) * row_bytes + static_cast<size_t>(sb) * kSbB;
            float eff;
            uint32_t w0, w1;
            d_load_sb_and_unpack8<C, true>(blk, lane, s_lut, eff, w0, w1);
            int isum = d_dp4a(static_cast<int>(w0), xq.x, 0);
            isum = d_dp4a(static_cast<int>(w1), xq.y, isum);
            acc = fmaf(eff * xs, static_cast<float>(isum), acc);
        }
        const float v = d_warp_sum(acc);
        if (lane == 0) out[row] = accumulate ? (out[row] + v) : v;
    }
}

// 100% odd-symmetric half of kQtipGaussLutI8[0..127] packed as 1 uint32_t per lane (0 B LDS, 0 bank conflicts).
alignas(16) __device__ __constant__ uint32_t c_d_qtip_half_lut[32] = {
    0x9F999181u, 0xADAAA7A3u, 0xB5B3B1AFu, 0xBCBAB9B7u, 0xC1C0BFBDu, 0xC5C4C3C2u, 0xC9C8C7C7u, 0xCDCCCBCAu,
    0xD0CFCFCEu, 0xD3D2D2D1u, 0xD6D5D5D4u, 0xD9D8D7D7u, 0xDBDBDAD9u, 0xDEDDDCDCu, 0xE0DFDFDEu, 0xE2E1E1E0u,
    0xE4E4E3E3u, 0xE6E6E5E5u, 0xE8E8E7E7u, 0xEAEAE9E9u, 0xECECEBEBu, 0xEEEEEDEDu, 0xF0EFEFEFu, 0xF2F1F1F0u,
    0xF4F3F3F2u, 0xF5F5F4F4u, 0xF7F7F6F6u, 0xF9F8F8F8u, 0xFBFAFAF9u, 0xFCFCFBFBu, 0xFEFEFDFDu, 0x00FFFFFEu,
};

__device__ __forceinline__ uint32_t d_qtip_half_lut_word(int lane) {
    return c_d_qtip_half_lut[lane & 31];
}

__device__ __forceinline__ uint32_t d_shfl_u32_w32(uint32_t v, int src_lane) {
#if defined(STRATA_USE_HIP)
    return static_cast<uint32_t>(__shfl(static_cast<int>(v), src_lane, 32));
#else
    return __shfl_sync(0xFFFFFFFFu, v, src_lane, 32);
#endif
}

__device__ __forceinline__ uint32_t d_qtip_reglut_byte(uint32_t lut_reg, uint32_t idx) {
    const uint32_t flip = idx & 0x80u;
    const uint32_t i7 = flip ? (255u - idx) : idx;
    const uint32_t w = d_shfl_u32_w32(lut_reg, static_cast<int>(i7 >> 2));
    const int sv = static_cast<int>(static_cast<int8_t>((w >> ((i7 & 3u) * 8u)) & 0xFFu));
    return static_cast<uint32_t>(static_cast<uint8_t>(flip ? -sv : sv));
}

template <int K>
__device__ __forceinline__ void d_qtip_decode_lane_reglut_i8(
        const uint8_t* pl, int lane, uint32_t lut_reg, uint32_t& w0, uint32_t& w1) {
    uint32_t e[6];
    if constexpr (K == 5) {
        uint32_t win;
        if (lane == 0) {
            const uint32_t u = qtip_ld16(pl) | (qtip_ld16(pl + 2) << 16);
            win = (u & 0xFFFFFu) << 10;
        } else {
            const int bit0 = lane * 20 - 10;
            const int h0 = bit0 >> 4;
            const int sh = bit0 & 15;
            const uint32_t w_lo = qtip_ld16(pl + h0 * 2) | (qtip_ld16(pl + h0 * 2 + 2) << 16);
            if (sh <= 2) {
                win = (w_lo >> sh) & 0x3FFFFFFFu;
            } else {
                const uint32_t w_hi = qtip_ld16(pl + h0 * 2 + 4);
                win = ((w_lo >> sh) | (w_hi << (32 - sh))) & 0x3FFFFFFFu;
            }
        }
#pragma unroll
        for (int i = 0; i < 6; ++i) e[i] = (win >> (5 * i)) & 0x1Fu;
    } else {
        uint64_t win64;
        if (lane == 0) {
            const uint32_t u = qtip_ld16(pl) | (qtip_ld16(pl + 2) << 16);
            win64 = static_cast<uint64_t>(u & 0xFFFFFFu) << 12;
        } else {
            const int bit0 = lane * 24 - 12;
            const int h0 = bit0 >> 4;
            const int sh = bit0 & 15;
            const uint64_t raw =
                static_cast<uint64_t>(qtip_ld16(pl + h0 * 2)) |
                (static_cast<uint64_t>(qtip_ld16(pl + h0 * 2 + 2)) << 16) |
                (static_cast<uint64_t>(qtip_ld16(pl + h0 * 2 + 4)) << 32);
            win64 = raw >> sh;
        }
#pragma unroll
        for (int i = 0; i < 6; ++i) e[i] = static_cast<uint32_t>((win64 >> (6 * i)) & 0x3FULL);
    }
    uint32_t lo = 0u, hi = 0u;
#pragma unroll
    for (int s = 0; s < 4; ++s) {
        const uint32_t u = (K == 6)
            ? (((e[s] & 3u) << 12) | (e[s + 1] << 6) | e[s + 2])
            : (((((e[s] << K) | e[s + 1]) & 0xFFu) << K) | e[s + 2]);
        const uint32_t h = qtip_hash_u(u);
        const uint32_t b0 = d_qtip_reglut_byte(lut_reg, h & 0xFFu);
        const uint32_t b1 = d_qtip_reglut_byte(lut_reg, (h >> 8) & 0xFFu);
        if (s < 2) lo |= (b0 << (16 * s)) | (b1 << (16 * s + 8));
        else       hi |= (b0 << (16 * (s - 2))) | (b1 << (16 * (s - 2) + 8));
    }
    w0 = lo;
    w1 = hi;
}

template <int C, int RB>
__global__ void __launch_bounds__(128) k_odce8_dense_gemv_q8_reglut_planar(
        const uint8_t* __restrict__ W, int rows, int K,
        const int8_t* __restrict__ x_q, const float* __restrict__ x_sc,
        float* __restrict__ out, int accumulate) {
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int row0 = (static_cast<int>(blockIdx.x) * 4 + warp) * RB;
    if (row0 >= rows) return;
    const int g = lane >> 3;
    const int nsb = K >> 8;
    constexpr size_t kSbB = static_cast<size_t>(sb_bytes(C));
    const size_t row_bytes = static_cast<size_t>(nsb) * kSbB;
    const uint32_t lut_reg = d_qtip_half_lut_word(lane);
    float acc[RB];
#pragma unroll
    for (int r = 0; r < RB; ++r) acc[r] = 0.0f;

#pragma unroll 2
    for (int sb = 0; sb < nsb; ++sb) {
        const int2 xq = *reinterpret_cast<const int2*>(x_q + sb * 256 + lane * 8);
        const float xs = x_sc[sb * 4 + g];
#pragma unroll
        for (int r = 0; r < RB; ++r) {
            const int row = row0 + r;
            if (RB > 1 && row >= rows) continue;
            const uint8_t* blk = W + static_cast<size_t>(row) * row_bytes + static_cast<size_t>(sb) * kSbB;
            const float eff = __half2float(__ushort_as_half(static_cast<unsigned short>(d_ld16(blk)))) * d_div255(blk[2 + g]);
            uint32_t w0, w1;
            if constexpr (C == 12) {
                d_qtip_decode_lane_reglut_i8<5>(blk + 6, lane, lut_reg, w0, w1);
            } else {
                d_qtip_decode_lane_reglut_i8<6>(blk + 6, lane, lut_reg, w0, w1);
            }
            int isum = d_dp4a(static_cast<int>(w0), xq.x, 0);
            isum = d_dp4a(static_cast<int>(w1), xq.y, isum);
            acc[r] = fmaf(eff * xs, static_cast<float>(isum), acc[r]);
        }
    }
#pragma unroll
    for (int r = 0; r < RB; ++r) {
        const int row = row0 + r;
        if (RB > 1 && row >= rows) continue;
        const float v = d_warp_sum(acc[r]);
        if (lane == 0) out[row] = accumulate ? (out[row] + v) : v;
    }
}

template <int C, int NT>
__global__ void __launch_bounds__(256) k_odce8_dense_gemv_q8_smalln_planar(
        const uint8_t* __restrict__ W, int rows, int K,
        const int8_t* __restrict__ x_q, const float* __restrict__ x_sc, int N,
        float* __restrict__ out, int out_stride, int accumulate) {
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int row = static_cast<int>(blockIdx.x) * 8 + warp;
    const int t0 = static_cast<int>(blockIdx.y) * NT;
    if (row >= rows) return;
    const int g = lane >> 3;
    const int nsb = K >> 8;
    const int ngrp = nsb * 4;
    constexpr size_t kSbB = static_cast<size_t>(sb_bytes(C));
    const uint8_t* wrow = W + static_cast<size_t>(row) * static_cast<size_t>(nsb) * kSbB;
    const uint32_t lut_reg = (C == 12 || C == 13) ? d_qtip_half_lut_word(lane) : 0u;
    float acc[NT];
#pragma unroll
    for (int t = 0; t < NT; ++t) acc[t] = 0.0f;
    for (int sb = 0; sb < nsb; ++sb) {
        const uint8_t* blk = wrow + static_cast<size_t>(sb) * kSbB;
        float eff;
        uint32_t w0, w1;
        if constexpr (C == 12) {
            eff = __half2float(__ushort_as_half(static_cast<unsigned short>(d_ld16(blk)))) * d_div255(blk[2 + g]);
            d_qtip_decode_lane_reglut_i8<5>(blk + 6, lane, lut_reg, w0, w1);
        } else if constexpr (C == 13) {
            eff = __half2float(__ushort_as_half(static_cast<unsigned short>(d_ld16(blk)))) * d_div255(blk[2 + g]);
            d_qtip_decode_lane_reglut_i8<6>(blk + 6, lane, lut_reg, w0, w1);
        } else {
            d_load_sb_and_unpack8<C, false>(blk, lane, nullptr, eff, w0, w1);
        }
#pragma unroll
        for (int t = 0; t < NT; ++t) {
            const int gt = t0 + t;
            const int gtc = (gt < N) ? gt : (N - 1);
            const int2 xq = *reinterpret_cast<const int2*>(x_q + static_cast<size_t>(gtc) * K + sb * 256 + lane * 8);
            const float xs = x_sc[static_cast<size_t>(gtc) * ngrp + sb * 4 + g];
            int isum = d_dp4a(static_cast<int>(w0), xq.x, 0);
            isum = d_dp4a(static_cast<int>(w1), xq.y, isum);
            acc[t] = fmaf(eff * xs, static_cast<float>(isum), acc[t]);
        }
    }
#pragma unroll
    for (int t = 0; t < NT; ++t) {
        const int gt = t0 + t;
        const float s = d_warp_sum(acc[t]);
        if (lane == 0 && gt < N) {
            float& dst = out[static_cast<size_t>(gt) * out_stride + row];
            dst = accumulate ? (dst + s) : s;
        }
    }
}

template <int C, int BM, int BN, int WM_TILES, int WN_TILES, bool UseLdsPairLut>
__global__ void __launch_bounds__((BM / (16 * WM_TILES)) * (BN / (16 * WN_TILES)) * 32) k_odce8_dense_wmma_tiled_planar(
        const uint8_t* __restrict__ W, int rows, int K,
        const int8_t* __restrict__ x_q, const float* __restrict__ x_sc, int N,
        float* __restrict__ out, int out_stride, int accumulate) {
#if STRATA_DENSE_WMMA_AVAIL
    constexpr int kWarpsM = BM / (16 * WM_TILES);
    constexpr int kWarpsN = BN / (16 * WN_TILES);
    constexpr int kWarps  = kWarpsM * kWarpsN;
    constexpr int kBS     = kWarps * 32;

    extern __shared__ __align__(16) uint8_t smem_raw[];
    int8_t* s_w   = reinterpret_cast<int8_t*>(smem_raw);
    int8_t* s_xq  = s_w + (4 * BM * 72);
    float*  s_eff = reinterpret_cast<float*>(s_xq + (BN * 72));
    float*  s_xs  = s_eff + (4 * BM);
    void*   s_lut = reinterpret_cast<void*>(s_xs + BN);

    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g_l  = lane >> 3;
    const int in_g = (lane & 7) * 8;
    d_fill_codec_lut<C, UseLdsPairLut>(s_lut, tid, kBS);

    const int wm = warp / kWarpsN;
    const int wn = warp % kWarpsN;
    const int l16 = lane & 15;
    const int half_id = lane >> 4;
    const int row_base = static_cast<int>(blockIdx.x) * BM;
    const int t_base   = static_cast<int>(blockIdx.y) * BN;

    const int nsb = K >> 8;
    const int ngrp = nsb * 4;
    constexpr size_t kSbB = static_cast<size_t>(sb_bytes(C));
    const size_t row_bytes = static_cast<size_t>(nsb) * kSbB;

    float c[WM_TILES][WN_TILES][8];
#pragma unroll
    for (int mi = 0; mi < WM_TILES; ++mi)
#pragma unroll
        for (int ni = 0; ni < WN_TILES; ++ni)
#pragma unroll
            for (int l = 0; l < 8; ++l) c[mi][ni][l] = 0.0f;

    for (int sb = 0; sb < nsb; ++sb) {
        for (int r = warp; r < BM; r += kWarps) {
            const int gr = row_base + r;
            if (gr < rows) {
                const uint8_t* blk = W + static_cast<size_t>(gr) * row_bytes + static_cast<size_t>(sb) * kSbB;
                float eff;
                uint32_t w0, w1;
                d_load_sb_and_unpack8<C, UseLdsPairLut>(blk, lane, s_lut, eff, w0, w1);
                *reinterpret_cast<uint2*>(s_w + ((g_l * BM + r) * 72) + in_g) = make_uint2(w0, w1);
                if ((lane & 7) == 0) s_eff[g_l * BM + r] = eff;
            } else {
                *reinterpret_cast<uint2*>(s_w + ((g_l * BM + r) * 72) + in_g) = make_uint2(0u, 0u);
                if ((lane & 7) == 0) s_eff[g_l * BM + r] = 0.0f;
            }
        }
        __syncthreads();

#pragma unroll
        for (int g = 0; g < 4; ++g) {
            const int k_g_base = sb * 256 + g * 64;
            for (int idx = tid; idx < BN * 4; idx += kBS) {
                const int tok_l = idx >> 2;
                const int u4_l  = idx & 3;
                const int gt = t_base + tok_l;
                uint4 val = make_uint4(0u, 0u, 0u, 0u);
                if (gt < N) {
                    val = *reinterpret_cast<const uint4*>(x_q + static_cast<size_t>(gt) * K + k_g_base + u4_l * 16);
                }
                uint2* dst2 = reinterpret_cast<uint2*>(s_xq + tok_l * 72 + u4_l * 16);
                dst2[0] = make_uint2(val.x, val.y);
                dst2[1] = make_uint2(val.z, val.w);
            }
            if (tid < BN) {
                const int gt = t_base + tid;
                s_xs[tid] = (gt < N) ? x_sc[static_cast<size_t>(gt) * ngrp + sb * 4 + g] : 0.0f;
            }
            __syncthreads();

            const int w_r_base = wm * (16 * WM_TILES);
            const int w_t_base = wn * (16 * WN_TILES);
            float er_tab[WM_TILES][8];
#pragma unroll
            for (int mi = 0; mi < WM_TILES; ++mi) {
                const int mr = g * BM + w_r_base + mi * 16;
#pragma unroll
                for (int l = 0; l < 8; ++l) {
                    er_tab[mi][l] = s_eff[mr + d_wmma_row_off(l, half_id)];
                }
            }
#if defined(STRATA_DENSE_WMMA_GFX12)
            d_i32x2_t a_frag[WM_TILES][4];
#pragma unroll
            for (int mi = 0; mi < WM_TILES; ++mi) {
                const int8_t* ap = s_w + ((g * BM + w_r_base + mi * 16 + l16) * 72) + half_id * 8;
#pragma unroll
                for (int step = 0; step < 4; ++step) {
                    a_frag[mi][step] = *reinterpret_cast<const d_i32x2_t*>(ap + step * 16);
                }
            }
#pragma unroll
            for (int ni = 0; ni < WN_TILES; ++ni) {
                const int tn = w_t_base + ni * 16 + l16;
                const float xsn = s_xs[tn];
                const int8_t* bp = s_xq + tn * 72 + half_id * 8;
                d_i32x8_t blk_c[WM_TILES];
#pragma unroll
                for (int mi = 0; mi < WM_TILES; ++mi) blk_c[mi] = d_i32x8_t{0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll
                for (int step = 0; step < 4; ++step) {
                    const d_i32x2_t b_frag = *reinterpret_cast<const d_i32x2_t*>(bp + step * 16);
#pragma unroll
                    for (int mi = 0; mi < WM_TILES; ++mi) {
                        blk_c[mi] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, a_frag[mi][step], true, b_frag, blk_c[mi], false);
                    }
                }
#pragma unroll
                for (int mi = 0; mi < WM_TILES; ++mi)
#pragma unroll
                    for (int l = 0; l < 8; ++l)
                        c[mi][ni][l] = fmaf(static_cast<float>(blk_c[mi][l]), er_tab[mi][l] * xsn, c[mi][ni][l]);
            }
#else
#pragma unroll
            for (int ni = 0; ni < WN_TILES; ++ni) {
                const int tn = w_t_base + ni * 16 + l16;
                const float xsn = s_xs[tn];
                const int8_t* bp = s_xq + tn * 72;
                d_i32x8_t blk_c[WM_TILES];
#pragma unroll
                for (int mi = 0; mi < WM_TILES; ++mi) blk_c[mi] = d_i32x8_t{0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll
                for (int step = 0; step < 4; ++step) {
                    const uint2* bp2 = reinterpret_cast<const uint2*>(bp + step * 16);
                    const uint2 b0 = bp2[0], b1 = bp2[1];
                    const d_i32x4_t b_frag = { static_cast<int>(b0.x), static_cast<int>(b0.y), static_cast<int>(b1.x), static_cast<int>(b1.y) };
#pragma unroll
                    for (int mi = 0; mi < WM_TILES; ++mi) {
                        const int8_t* ap = s_w + ((g * BM + w_r_base + mi * 16 + l16) * 72) + step * 16;
                        const uint2* ap2 = reinterpret_cast<const uint2*>(ap);
                        const uint2 a0 = ap2[0], a1 = ap2[1];
                        const d_i32x4_t a_frag = { static_cast<int>(a0.x), static_cast<int>(a0.y), static_cast<int>(a1.x), static_cast<int>(a1.y) };
                        blk_c[mi] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a_frag, true, b_frag, blk_c[mi], false);
                    }
                }
#pragma unroll
                for (int mi = 0; mi < WM_TILES; ++mi)
#pragma unroll
                    for (int l = 0; l < 8; ++l)
                        c[mi][ni][l] = fmaf(static_cast<float>(blk_c[mi][l]), er_tab[mi][l] * xsn, c[mi][ni][l]);
            }
#endif
            __syncthreads();
        }
    }

    const int w_r_base = row_base + wm * (16 * WM_TILES);
    const int w_t_base = t_base + wn * (16 * WN_TILES);
#pragma unroll
    for (int ni = 0; ni < WN_TILES; ++ni) {
        const int ti = w_t_base + ni * 16 + l16;
        if (ti < N) {
#pragma unroll
            for (int mi = 0; mi < WM_TILES; ++mi) {
                const int r_base_m = w_r_base + mi * 16;
                float* dst_row = out + static_cast<size_t>(ti) * out_stride + r_base_m;
#pragma unroll
                for (int l = 0; l < 8; ++l) {
                    const int r_off = d_wmma_row_off(l, half_id);
                    if (r_base_m + r_off < rows) {
                        dst_row[r_off] = accumulate ? (dst_row[r_off] + c[mi][ni][l]) : c[mi][ni][l];
                    }
                }
            }
        }
    }
#else
    (void)W; (void)rows; (void)K; (void)x_q; (void)x_sc; (void)N; (void)out; (void)out_stride; (void)accumulate;
#endif
}

template <int C, int BM, int BN, int WM_TILES, int WN_TILES, bool UseLdsPairLut>
__global__ void __launch_bounds__((BM / (16 * WM_TILES)) * (BN / (8 * WN_TILES)) * 32) k_odce8_dense_imma_tiled_planar(
        const uint8_t* __restrict__ W, int rows, int K,
        const int8_t* __restrict__ x_q, const float* __restrict__ x_sc, int N,
        float* __restrict__ out, int out_stride, int accumulate) {
#if !defined(STRATA_USE_HIP) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
    constexpr int kWarpsM = BM / (16 * WM_TILES);
    constexpr int kWarpsN = BN / (8 * WN_TILES);
    constexpr int kWarps  = kWarpsM * kWarpsN;
    constexpr int kBS     = kWarps * 32;

    extern __shared__ __align__(16) uint8_t smem_raw[];
    int8_t* s_w   = reinterpret_cast<int8_t*>(smem_raw);
    int8_t* s_xq  = s_w + (4 * BM * 72);
    float*  s_eff = reinterpret_cast<float*>(s_xq + (BN * 72));
    float*  s_xs  = s_eff + (4 * BM);
    void*   s_lut = reinterpret_cast<void*>(s_xs + BN);

    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g_l  = lane >> 3;
    const int in_g = (lane & 7) * 8;
    d_fill_codec_lut<C, UseLdsPairLut>(s_lut, tid, kBS);

    const int wm = warp / kWarpsN;
    const int wn = warp % kWarpsN;
    const int group_id = lane >> 2;
    const int tid_in_grp = lane & 3;
    const int row_base = static_cast<int>(blockIdx.x) * BM;
    const int t_base   = static_cast<int>(blockIdx.y) * BN;

    const int nsb = K >> 8;
    const int ngrp = nsb * 4;
    constexpr size_t kSbB = static_cast<size_t>(sb_bytes(C));
    const size_t row_bytes = static_cast<size_t>(nsb) * kSbB;

    float c[WM_TILES][WN_TILES][4];
#pragma unroll
    for (int mi = 0; mi < WM_TILES; ++mi)
#pragma unroll
        for (int ni = 0; ni < WN_TILES; ++ni)
            c[mi][ni][0] = c[mi][ni][1] = c[mi][ni][2] = c[mi][ni][3] = 0.0f;

    for (int sb = 0; sb < nsb; ++sb) {
        for (int r = warp; r < BM; r += kWarps) {
            const int gr = row_base + r;
            if (gr < rows) {
                const uint8_t* blk = W + static_cast<size_t>(gr) * row_bytes + static_cast<size_t>(sb) * kSbB;
                float eff;
                uint32_t w0, w1;
                d_load_sb_and_unpack8<C, UseLdsPairLut>(blk, lane, s_lut, eff, w0, w1);
                *reinterpret_cast<uint2*>(s_w + ((g_l * BM + r) * 72) + in_g) = make_uint2(w0, w1);
                if ((lane & 7) == 0) s_eff[g_l * BM + r] = eff;
            } else {
                *reinterpret_cast<uint2*>(s_w + ((g_l * BM + r) * 72) + in_g) = make_uint2(0u, 0u);
                if ((lane & 7) == 0) s_eff[g_l * BM + r] = 0.0f;
            }
        }
        __syncthreads();

#pragma unroll
        for (int g = 0; g < 4; ++g) {
            const int k_g_base = sb * 256 + g * 64;
            for (int idx = tid; idx < BN * 4; idx += kBS) {
                const int tok_l = idx >> 2;
                const int u4_l  = idx & 3;
                const int gt = t_base + tok_l;
                uint4 val = make_uint4(0u, 0u, 0u, 0u);
                if (gt < N) {
                    val = *reinterpret_cast<const uint4*>(x_q + static_cast<size_t>(gt) * K + k_g_base + u4_l * 16);
                }
                uint2* dst2 = reinterpret_cast<uint2*>(s_xq + tok_l * 72 + u4_l * 16);
                dst2[0] = make_uint2(val.x, val.y);
                dst2[1] = make_uint2(val.z, val.w);
            }
            if (tid < BN) {
                const int gt = t_base + tid;
                s_xs[tid] = (gt < N) ? x_sc[static_cast<size_t>(gt) * ngrp + sb * 4 + g] : 0.0f;
            }
            __syncthreads();

            const int w_r_base = wm * (16 * WM_TILES);
            const int w_t_base = wn * (8 * WN_TILES);
            const int k_col0 = tid_in_grp * 4;
#pragma unroll
            for (int ni = 0; ni < WN_TILES; ++ni) {
                const int c0 = w_t_base + ni * 8;
                const int tn = c0 + group_id;
                const float xs0 = s_xs[c0 + tid_in_grp * 2 + 0];
                const float xs1 = s_xs[c0 + tid_in_grp * 2 + 1];
                int acc[WM_TILES][4];
#pragma unroll
                for (int mi = 0; mi < WM_TILES; ++mi) acc[mi][0] = acc[mi][1] = acc[mi][2] = acc[mi][3] = 0;
#pragma unroll
                for (int k_off = 0; k_off < 64; k_off += 32) {
                    const int8_t* bp = s_xq + tn * 72 + k_off + k_col0;
                    const uint32_t b0 = *reinterpret_cast<const uint32_t*>(bp);
                    const uint32_t b1 = *reinterpret_cast<const uint32_t*>(bp + 16);
#pragma unroll
                    for (int mi = 0; mi < WM_TILES; ++mi) {
                        const int r_a0 = g * BM + w_r_base + mi * 16 + group_id;
                        const int8_t* ap0 = s_w + r_a0 * 72 + k_off + k_col0;
                        const int8_t* ap1 = s_w + (r_a0 + 8) * 72 + k_off + k_col0;
                        uint32_t a[4];
                        a[0] = *reinterpret_cast<const uint32_t*>(ap0);
                        a[1] = *reinterpret_cast<const uint32_t*>(ap1);
                        a[2] = *reinterpret_cast<const uint32_t*>(ap0 + 16);
                        a[3] = *reinterpret_cast<const uint32_t*>(ap1 + 16);
                        d_cuda_mma16832_s8(acc[mi], a, b0, b1);
                    }
                }
#pragma unroll
                for (int mi = 0; mi < WM_TILES; ++mi) {
                    const int er_base = g * BM + w_r_base + mi * 16 + group_id;
                    const float er0 = s_eff[er_base];
                    const float er1 = s_eff[er_base + 8];
                    c[mi][ni][0] = fmaf(static_cast<float>(acc[mi][0]), er0 * xs0, c[mi][ni][0]);
                    c[mi][ni][1] = fmaf(static_cast<float>(acc[mi][1]), er0 * xs1, c[mi][ni][1]);
                    c[mi][ni][2] = fmaf(static_cast<float>(acc[mi][2]), er1 * xs0, c[mi][ni][2]);
                    c[mi][ni][3] = fmaf(static_cast<float>(acc[mi][3]), er1 * xs1, c[mi][ni][3]);
                }
            }
            __syncthreads();
        }
    }

    const int w_r_base = row_base + wm * (16 * WM_TILES);
    const int w_t_base = t_base + wn * (8 * WN_TILES);
#pragma unroll
    for (int ni = 0; ni < WN_TILES; ++ni) {
        const int t0 = w_t_base + ni * 8 + tid_in_grp * 2;
        const int t1 = t0 + 1;
#pragma unroll
        for (int mi = 0; mi < WM_TILES; ++mi) {
            const int r0 = w_r_base + mi * 16 + group_id;
            const int r1 = r0 + 8;
            if (t0 < N) {
                if (r0 < rows) { float& d = out[static_cast<size_t>(t0) * out_stride + r0]; d = accumulate ? (d + c[mi][ni][0]) : c[mi][ni][0]; }
                if (r1 < rows) { float& d = out[static_cast<size_t>(t0) * out_stride + r1]; d = accumulate ? (d + c[mi][ni][2]) : c[mi][ni][2]; }
            }
            if (t1 < N) {
                if (r0 < rows) { float& d = out[static_cast<size_t>(t1) * out_stride + r0]; d = accumulate ? (d + c[mi][ni][1]) : c[mi][ni][1]; }
                if (r1 < rows) { float& d = out[static_cast<size_t>(t1) * out_stride + r1]; d = accumulate ? (d + c[mi][ni][3]) : c[mi][ni][3]; }
            }
        }
    }
#else
    (void)W; (void)rows; (void)K; (void)x_q; (void)x_sc; (void)N; (void)out; (void)out_stride; (void)accumulate;
#endif
}

template <int C>
__global__ void __launch_bounds__(256) k_odce8_dense_dp4a_tiled_planar(
        const uint8_t* __restrict__ W, int rows, int K,
        const int8_t* __restrict__ x_q, const float* __restrict__ x_sc, int N,
        float* __restrict__ out, int out_stride, int accumulate) {
    __shared__ uint32_t s_xq[16][64];
    __shared__ float    s_xs[16][4];
    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int t_base = static_cast<int>(blockIdx.y) * 16;
    const int cnt = min(16, N - t_base);
    if (cnt <= 0) return;
    const int row  = static_cast<int>(blockIdx.x) * 8 + warp;
    const int nsb  = K >> 8;
    const int ngrp = nsb * 4;
    const int g    = lane >> 3;
    const int in_g = (lane & 7) * 8;
    constexpr size_t kSbB = static_cast<size_t>(sb_bytes(C));
    const uint8_t* wrow = W + static_cast<size_t>(min(row, rows - 1)) * static_cast<size_t>(nsb) * kSbB;

    float acc[16];
#pragma unroll
    for (int m = 0; m < 16; ++m) acc[m] = 0.0f;

    for (int sb = 0; sb < nsb; ++sb) {
        for (int m = warp; m < cnt; m += 8) {
            const int8_t* xp = x_q + static_cast<size_t>(t_base + m) * K + sb * 256 + g * 64 + in_g;
            s_xq[m][lane * 2 + 0] = static_cast<uint32_t>(*reinterpret_cast<const int*>(xp));
            s_xq[m][lane * 2 + 1] = static_cast<uint32_t>(*reinterpret_cast<const int*>(xp + 4));
            if ((lane & 7) == 0) s_xs[m][g] = x_sc[static_cast<size_t>(t_base + m) * ngrp + sb * 4 + g];
        }
        __syncthreads();
        if (row < rows) {
            const uint8_t* blk = wrow + static_cast<size_t>(sb) * kSbB;
            float eff;
            uint32_t w0 = 0, w1 = 0;
            d_load_sb_and_unpack8<C, false>(blk, lane, nullptr, eff, w0, w1);
#pragma unroll
            for (int m = 0; m < 16; ++m) {
                if (m >= cnt) break;
                int isum = d_dp4a(static_cast<int>(w0), static_cast<int>(s_xq[m][lane * 2 + 0]), 0);
                isum = d_dp4a(static_cast<int>(w1), static_cast<int>(s_xq[m][lane * 2 + 1]), isum);
                acc[m] = fmaf(eff * s_xs[m][g], static_cast<float>(isum), acc[m]);
            }
        }
        __syncthreads();
    }
    if (row < rows) {
        for (int m = 0; m < cnt; ++m) {
            const float s = d_warp_sum(acc[m]);
            if (lane == 0) {
                float& dst = out[static_cast<size_t>(t_base + m) * out_stride + row];
                dst = accumulate ? (dst + s) : s;
            }
        }
    }
}

template <int C, int BM, int BN, int WM_TILES, int WN_TILES, bool UseLdsPairLut>
void launch_dense_wmma_cfg_planar(const uint8_t* W, int rows, int K,
                                  const int8_t* x_q, const float* x_sc, int N,
                                  float* out, int out_stride, int accumulate, cudaStream_t s) {
    constexpr int kThr = (BM / (16 * WM_TILES)) * (BN / (16 * WN_TILES)) * 32;
    constexpr size_t kLut = d_lut_bytes<C, UseLdsPairLut>();
    constexpr size_t kSmem = (4 * BM * 72) + (BN * 72) + (4 * BM + BN) * sizeof(float) + kLut;
    static_assert(kSmem <= 65536, "LDS exceeds 64 KiB limit");
    static std::atomic<bool> attr_set[64]{};
    if constexpr (kSmem > 48 * 1024) {
        int dev = 0;
        if (cudaGetDevice(&dev) == cudaSuccess && dev >= 0 && dev < 64) {
            if (!attr_set[dev].load(std::memory_order_relaxed)) {
                const cudaError_t ae = cudaFuncSetAttribute(
                    k_odce8_dense_wmma_tiled_planar<C, BM, BN, WM_TILES, WN_TILES, UseLdsPairLut>,
                    cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(kSmem));
                if (ae == cudaSuccess) attr_set[dev].store(true, std::memory_order_relaxed);
            }
        }
    }
    const dim3 grid(static_cast<unsigned>((rows + BM - 1) / BM),
                    static_cast<unsigned>((N + BN - 1) / BN), 1u);
    k_odce8_dense_wmma_tiled_planar<C, BM, BN, WM_TILES, WN_TILES, UseLdsPairLut><<<grid, kThr, kSmem, s>>>(
        W, rows, K, x_q, x_sc, N, out, out_stride, accumulate);
}

template <int C, bool UseLdsPairLut>
void launch_dense_wmma_tiled_planar(const uint8_t* W, int rows, int K,
                                    const int8_t* x_q, const float* x_sc, int N,
                                    float* out, int out_stride, int accumulate, int tile_mode, cudaStream_t s) {
    if (N >= 96) {
        if (tile_mode >= 1 && rows >= 64) {
            launch_dense_wmma_cfg_planar<C, 64, 128, 1, 4, UseLdsPairLut>(W, rows, K, x_q, x_sc, N, out, out_stride, accumulate, s);
        } else {
            launch_dense_wmma_cfg_planar<C, 32, 128, 1, 2, UseLdsPairLut>(W, rows, K, x_q, x_sc, N, out, out_stride, accumulate, s);
        }
    } else {
        launch_dense_wmma_cfg_planar<C, 32, 64, 1, 2, UseLdsPairLut>(W, rows, K, x_q, x_sc, N, out, out_stride, accumulate, s);
    }
}

template <int C, int BM, int BN, int WM_TILES, int WN_TILES, bool UseLdsPairLut>
void launch_dense_imma_cfg_planar(const uint8_t* W, int rows, int K,
                                  const int8_t* x_q, const float* x_sc, int N,
                                  float* out, int out_stride, int accumulate, cudaStream_t s) {
    constexpr int kThr = (BM / (16 * WM_TILES)) * (BN / (8 * WN_TILES)) * 32;
    constexpr size_t kLut = d_lut_bytes<C, UseLdsPairLut>();
    constexpr size_t kSmem = (4 * BM * 72) + (BN * 72) + (4 * BM + BN) * sizeof(float) + kLut;
    static_assert(kSmem <= 65536, "SMEM exceeds 64 KiB limit");
    static std::atomic<int> attr_state[64]{};
    if constexpr (kSmem > 48 * 1024) {
        int dev = 0;
        if (cudaGetDevice(&dev) == cudaSuccess && dev >= 0 && dev < 64) {
            int st = attr_state[dev].load(std::memory_order_relaxed);
            if (st == 0) {
                const cudaError_t ae = cudaFuncSetAttribute(
                    reinterpret_cast<const void*>(k_odce8_dense_imma_tiled_planar<C, BM, BN, WM_TILES, WN_TILES, UseLdsPairLut>),
                    cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(kSmem));
                if (ae == cudaSuccess) {
                    st = 1;
                } else {
                    (void)cudaGetLastError();
                    st = -1;
                }
                attr_state[dev].store(st, std::memory_order_relaxed);
            }
            if (st < 0) {
                if constexpr (UseLdsPairLut) {
                    launch_dense_imma_cfg_planar<C, BM, BN, WM_TILES, WN_TILES, false>(
                        W, rows, K, x_q, x_sc, N, out, out_stride, accumulate, s);
                }
                return;
            }
        }
    }
    const dim3 grid(static_cast<unsigned>((rows + BM - 1) / BM),
                    static_cast<unsigned>((N + BN - 1) / BN), 1u);
    k_odce8_dense_imma_tiled_planar<C, BM, BN, WM_TILES, WN_TILES, UseLdsPairLut><<<grid, kThr, kSmem, s>>>(
        W, rows, K, x_q, x_sc, N, out, out_stride, accumulate);
}

template <int C, bool UseLdsPairLut>
void launch_dense_imma_tiled_planar(const uint8_t* W, int rows, int K,
                                    const int8_t* x_q, const float* x_sc, int N,
                                    float* out, int out_stride, int accumulate, int tile_mode, cudaStream_t s) {
    if (N >= 96) {
        if (tile_mode >= 1 && rows >= 64) {
            launch_dense_imma_cfg_planar<C, 64, 128, 1, 8, UseLdsPairLut>(W, rows, K, x_q, x_sc, N, out, out_stride, accumulate, s);
        } else {
            launch_dense_imma_cfg_planar<C, 32, 128, 1, 4, UseLdsPairLut>(W, rows, K, x_q, x_sc, N, out, out_stride, accumulate, s);
        }
    } else {
        launch_dense_imma_cfg_planar<C, 32, 64, 1, 4, UseLdsPairLut>(W, rows, K, x_q, x_sc, N, out, out_stride, accumulate, s);
    }
}

template <int C>
void launch_q8_planar_code(const uint8_t* W, int rows, int K,
                           const int8_t* x_q, const float* x_sc, int N,
                           float* out, int out_stride, int accumulate, cudaStream_t s) {
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) dev = 0;
    static const int qtip30_pair_env = [] { const char* e = std::getenv("STRATA_V2_QTIP30_PAIRLUT"); return e ? ((e[0] == '0') ? 0 : 1) : -1; }();
    static const int qtip25_pair_env = [] { const char* e = std::getenv("STRATA_V2_QTIP25_PAIRLUT"); return e ? ((e[0] == '0') ? 0 : 1) : -1; }();
    static const int persist_blocks_env = [] { const char* e = std::getenv("STRATA_V2_PERSIST_BLOCKS"); return e ? std::atoi(e) : 0; }();
    static const int dmode_env = [] { const char* e = std::getenv("STRATA_V2_DMODE"); return e ? std::atoi(e) : -1; }();
    static const int tile_env = [] { const char* e = std::getenv("STRATA_V2_WMMA_TILE"); return e ? std::atoi(e) : -1; }();

    const DenseCodecTune& tc = g_dense_tune[dev][C & 15];
    const DenseCodecTune eff_tc = tc.loaded ? tc : default_dense_tune(C, 64);

    if (N >= 16) {
        if (dense_cuda_imma_enabled(dev)) {
#if !defined(STRATA_USE_HIP)
            const int tm = (tile_env >= 0) ? tile_env : eff_tc.prefill_tile;
            if constexpr (C == 12 || C == 13) {
                const int env_p = (C == 12) ? qtip25_pair_env : qtip30_pair_env;
                const int use_p = (env_p >= 0) ? env_p : eff_tc.prefill_pairlut;
                if (use_p) launch_dense_imma_tiled_planar<C, true>(W, rows, K, x_q, x_sc, N, out, out_stride, accumulate, tm, s);
                else       launch_dense_imma_tiled_planar<C, false>(W, rows, K, x_q, x_sc, N, out, out_stride, accumulate, tm, s);
            } else {
                launch_dense_imma_tiled_planar<C, false>(W, rows, K, x_q, x_sc, N, out, out_stride, accumulate, tm, s);
            }
            return;
#endif
        }
        if (dense_wmma_enabled(dev)) {
#if defined(STRATA_USE_HIP)
            const int tm = (tile_env >= 0) ? tile_env : eff_tc.prefill_tile;
            if constexpr (C == 12 || C == 13) {
                const int env_p = (C == 12) ? qtip25_pair_env : qtip30_pair_env;
                const int use_p = (env_p >= 0) ? env_p : eff_tc.prefill_pairlut;
                if (use_p) launch_dense_wmma_tiled_planar<C, true>(W, rows, K, x_q, x_sc, N, out, out_stride, accumulate, tm, s);
                else       launch_dense_wmma_tiled_planar<C, false>(W, rows, K, x_q, x_sc, N, out, out_stride, accumulate, tm, s);
            } else {
                launch_dense_wmma_tiled_planar<C, false>(W, rows, K, x_q, x_sc, N, out, out_stride, accumulate, tm, s);
            }
            return;
#endif
        }
        const dim3 grid(static_cast<unsigned>((rows + 7) / 8), static_cast<unsigned>((N + 15) / 16), 1u);
        k_odce8_dense_dp4a_tiled_planar<C><<<grid, 256, 0, s>>>(W, rows, K, x_q, x_sc, N, out, out_stride, accumulate);
        return;
    }
    if (N <= 1) {
        const int dmode = (dmode_env >= 0) ? dmode_env : eff_tc.decode_mode;
        if (dmode == 6 || dmode == 7) {
            if constexpr (C == 12 || C == 13) {
                if (dmode == 6) {
                    k_odce8_dense_gemv_q8_reglut_planar<C, 1><<<(rows + 3) / 4, 128, 0, s>>>(W, rows, K, x_q, x_sc, out, accumulate);
                } else {
                    k_odce8_dense_gemv_q8_reglut_planar<C, 2><<<(rows + 7) / 8, 128, 0, s>>>(W, rows, K, x_q, x_sc, out, accumulate);
                }
                return;
            }
        }
        if (dmode == 5) {
            if constexpr (C == 12 || C == 13) {
                if (rows >= 1024) {
                    const int max_b = (persist_blocks_env > 0) ? persist_blocks_env : eff_tc.decode_blocks;
                    const int nblk = std::min(max_b, (rows + 15) / 16);
                    constexpr size_t kSmem = d_lut_bytes<C, true>();
                    k_odce8_dense_gemv_q8_persist512_planar<C><<<nblk, 512, kSmem, s>>>(W, rows, K, x_q, x_sc, out, accumulate);
                    return;
                }
                k_odce8_dense_gemv_q8_reglut_planar<C, 1><<<(rows + 3) / 4, 128, 0, s>>>(W, rows, K, x_q, x_sc, out, accumulate);
                return;
            }
        }
        if (dmode == 3) {
            k_odce8_dense_gemv_q8_nolut_planar<C, 1><<<(rows + 3) / 4, 128, 0, s>>>(W, rows, K, x_q, x_sc, out, accumulate);
            return;
        }
        if (dmode == 4 || dmode == 0) {
            k_odce8_dense_gemv_q8_nolut_planar<C, 2><<<(rows + 7) / 8, 128, 0, s>>>(W, rows, K, x_q, x_sc, out, accumulate);
            return;
        }
        const int max_b = (persist_blocks_env > 0) ? persist_blocks_env : eff_tc.decode_blocks;
        const bool is_rb2 = (dmode == 2);
        const int nblk = is_rb2 ? std::min(max_b, (rows + 7) / 8) : std::min(max_b, (rows + 3) / 4);
        if constexpr (C == 12 || C == 13) {
            const int env_p = (C == 12) ? qtip25_pair_env : qtip30_pair_env;
            const int use_p = (env_p >= 0) ? env_p : eff_tc.decode_pairlut;
            if (use_p) {
                constexpr size_t kSmem = d_lut_bytes<C, true>();
                if (is_rb2) k_odce8_dense_gemv_q8_persist_planar<C, 2, true><<<nblk, 128, kSmem, s>>>(W, rows, K, x_q, x_sc, out, accumulate);
                else        k_odce8_dense_gemv_q8_persist_planar<C, 1, true><<<nblk, 128, kSmem, s>>>(W, rows, K, x_q, x_sc, out, accumulate);
            } else {
                constexpr size_t kSmem = d_lut_bytes<C, false>();
                if (is_rb2) k_odce8_dense_gemv_q8_persist_planar<C, 2, false><<<nblk, 128, kSmem, s>>>(W, rows, K, x_q, x_sc, out, accumulate);
                else        k_odce8_dense_gemv_q8_persist_planar<C, 1, false><<<nblk, 128, kSmem, s>>>(W, rows, K, x_q, x_sc, out, accumulate);
            }
        } else {
            constexpr size_t kSmem = d_lut_bytes<C, false>();
            if (is_rb2) k_odce8_dense_gemv_q8_persist_planar<C, 2, false><<<nblk, 128, kSmem, s>>>(W, rows, K, x_q, x_sc, out, accumulate);
            else        k_odce8_dense_gemv_q8_persist_planar<C, 1, false><<<nblk, 128, kSmem, s>>>(W, rows, K, x_q, x_sc, out, accumulate);
        }
    } else if (N <= 4) {
        const dim3 grid(static_cast<unsigned>((rows + 7) / 8), static_cast<unsigned>((N + 3) / 4), 1u);
        k_odce8_dense_gemv_q8_smalln_planar<C, 4><<<grid, 256, 0, s>>>(W, rows, K, x_q, x_sc, N, out, out_stride, accumulate);
    } else {
        const dim3 grid(static_cast<unsigned>((rows + 7) / 8), static_cast<unsigned>((N + 7) / 8), 1u);
        k_odce8_dense_gemv_q8_smalln_planar<C, 8><<<grid, 256, 0, s>>>(W, rows, K, x_q, x_sc, N, out, out_stride, accumulate);
    }
}

template <int C>
float bench_one_dense_decode_planar(const uint8_t* W, int rows, int K,
                                    const int8_t* x_q, const float* x_sc,
                                    float* out, int dmode, int blocks, int pairlut, cudaStream_t s) {
    auto launch = [&]() {
        if ((dmode == 6 || dmode == 7) && (C == 12 || C == 13)) {
            if constexpr (C == 12 || C == 13) {
                if (dmode == 6) k_odce8_dense_gemv_q8_reglut_planar<C, 1><<<(rows + 3) / 4, 128, 0, s>>>(W, rows, K, x_q, x_sc, out, 0);
                else            k_odce8_dense_gemv_q8_reglut_planar<C, 2><<<(rows + 7) / 8, 128, 0, s>>>(W, rows, K, x_q, x_sc, out, 0);
            }
        } else if (dmode == 5 && (C == 12 || C == 13)) {
            if constexpr (C == 12 || C == 13) {
                const int nblk = std::min(blocks, (rows + 15) / 16);
                constexpr size_t kSmem = d_lut_bytes<C, true>();
                k_odce8_dense_gemv_q8_persist512_planar<C><<<nblk, 512, kSmem, s>>>(W, rows, K, x_q, x_sc, out, 0);
            }
        } else if (dmode == 3) {
            k_odce8_dense_gemv_q8_nolut_planar<C, 1><<<(rows + 3) / 4, 128, 0, s>>>(W, rows, K, x_q, x_sc, out, 0);
        } else if (dmode == 4 || dmode == 0) {
            k_odce8_dense_gemv_q8_nolut_planar<C, 2><<<(rows + 7) / 8, 128, 0, s>>>(W, rows, K, x_q, x_sc, out, 0);
        } else {
            const bool is_rb2 = (dmode == 2);
            const int nblk = is_rb2 ? std::min(blocks, (rows + 7) / 8) : std::min(blocks, (rows + 3) / 4);
            if constexpr (C == 12 || C == 13) {
                if (pairlut) {
                    constexpr size_t kSmem = d_lut_bytes<C, true>();
                    if (is_rb2) k_odce8_dense_gemv_q8_persist_planar<C, 2, true><<<nblk, 128, kSmem, s>>>(W, rows, K, x_q, x_sc, out, 0);
                    else        k_odce8_dense_gemv_q8_persist_planar<C, 1, true><<<nblk, 128, kSmem, s>>>(W, rows, K, x_q, x_sc, out, 0);
                } else {
                    constexpr size_t kSmem = d_lut_bytes<C, false>();
                    if (is_rb2) k_odce8_dense_gemv_q8_persist_planar<C, 2, false><<<nblk, 128, kSmem, s>>>(W, rows, K, x_q, x_sc, out, 0);
                    else        k_odce8_dense_gemv_q8_persist_planar<C, 1, false><<<nblk, 128, kSmem, s>>>(W, rows, K, x_q, x_sc, out, 0);
                }
            } else {
                constexpr size_t kSmem = d_lut_bytes<C, false>();
                if (is_rb2) k_odce8_dense_gemv_q8_persist_planar<C, 2, false><<<nblk, 128, kSmem, s>>>(W, rows, K, x_q, x_sc, out, 0);
                else        k_odce8_dense_gemv_q8_persist_planar<C, 1, false><<<nblk, 128, kSmem, s>>>(W, rows, K, x_q, x_sc, out, 0);
            }
        }
    };
    (void)cudaGetLastError();
    launch();
    launch();
    if (cudaGetLastError() != cudaSuccess) return 1e9f;
    cudaEvent_t ev0, ev1;
    cudaEventCreate(&ev0);
    cudaEventCreate(&ev1);
    cudaEventRecord(ev0, s);
    for (int i = 0; i < 12; ++i) launch();
    const bool launch_ok = (cudaGetLastError() == cudaSuccess);
    cudaEventRecord(ev1, s);
    const bool sync_ok = launch_ok && (cudaEventSynchronize(ev1) == cudaSuccess);
    float ms = 1e9f;
    if (!sync_ok || cudaEventElapsedTime(&ms, ev0, ev1) != cudaSuccess) {
        (void)cudaGetLastError();
        ms = 1e9f;
    }
    cudaEventDestroy(ev0);
    cudaEventDestroy(ev1);
    return ms;
}

template <int C>
float bench_one_dense_prefill_planar(const uint8_t* W, int rows, int K,
                                     const int8_t* x_q, const float* x_sc, int N,
                                     float* out, int pairlut, int tile_mode, bool use_cuda_imma, cudaStream_t s) {
    auto launch = [&]() {
        if (use_cuda_imma) {
            if constexpr (C == 12 || C == 13) {
                if (pairlut) launch_dense_imma_tiled_planar<C, true>(W, rows, K, x_q, x_sc, N, out, rows, 0, tile_mode, s);
                else         launch_dense_imma_tiled_planar<C, false>(W, rows, K, x_q, x_sc, N, out, rows, 0, tile_mode, s);
            } else {
                launch_dense_imma_tiled_planar<C, false>(W, rows, K, x_q, x_sc, N, out, rows, 0, tile_mode, s);
            }
        } else {
            if constexpr (C == 12 || C == 13) {
                if (pairlut) launch_dense_wmma_tiled_planar<C, true>(W, rows, K, x_q, x_sc, N, out, rows, 0, tile_mode, s);
                else         launch_dense_wmma_tiled_planar<C, false>(W, rows, K, x_q, x_sc, N, out, rows, 0, tile_mode, s);
            } else {
                launch_dense_wmma_tiled_planar<C, false>(W, rows, K, x_q, x_sc, N, out, rows, 0, tile_mode, s);
            }
        }
    };
    (void)cudaGetLastError();
    launch();
    if (cudaGetLastError() != cudaSuccess) return 1e9f;
    cudaEvent_t ev0, ev1;
    cudaEventCreate(&ev0);
    cudaEventCreate(&ev1);
    cudaEventRecord(ev0, s);
    for (int i = 0; i < 4; ++i) launch();
    const bool launch_ok = (cudaGetLastError() == cudaSuccess);
    cudaEventRecord(ev1, s);
    const bool sync_ok = launch_ok && (cudaEventSynchronize(ev1) == cudaSuccess);
    float ms = 1e9f;
    if (!sync_ok || cudaEventElapsedTime(&ms, ev0, ev1) != cudaSuccess) {
        (void)cudaGetLastError();
        ms = 1e9f;
    }
    cudaEventDestroy(ev0);
    cudaEventDestroy(ev1);
    return ms;
}

template <int C>
DenseCodecTune autotune_codec_gpu_planar(const uint8_t* W, int rows, int K,
                                         const int8_t* x_q, const float* x_sc, int N,
                                         float* out, int cu_count, bool tune_tc, bool use_cuda_imma, cudaStream_t s) {
    DenseCodecTune best = default_dense_tune(C, cu_count);
    const int b2 = std::max(32, cu_count * 2);
    const int b4 = std::max(64, cu_count * 4);
    const int b8 = std::max(128, cu_count * 8);
    float best_dec = 1e9f;
    auto try_dec = [&](int dm, int blk, int pl) {
        const float ms = bench_one_dense_decode_planar<C>(W, rows, K, x_q, x_sc, out, dm, blk, pl, s);
        if (ms < best_dec) {
            best_dec = ms;
            best.decode_mode = dm;
            best.decode_blocks = blk;
            best.decode_pairlut = pl;
        }
    };
    try_dec(3, b4, 0);
    try_dec(4, b4, 0);
    if constexpr (C == 12 || C == 13) {
        try_dec(2, b8, 1);
        try_dec(5, b2, 1);
        try_dec(5, b4, 1);
        if constexpr (C == 12) try_dec(5, b8, 1);
        try_dec(6, b4, 0);
        try_dec(7, b4, 0);
    } else {
        try_dec(2, b8, 0);
    }
    best.wmma_mode = 0;
    if (tune_tc) {
        float best_pf = 1e9f;
        auto try_pf = [&](int tile, int pl) {
            const float ms = bench_one_dense_prefill_planar<C>(W, rows, K, x_q, x_sc, N, out, pl, tile, use_cuda_imma, s);
            if (ms < best_pf) {
                best_pf = ms;
                best.prefill_tile = tile;
                best.prefill_pairlut = pl;
            }
        };
        try_pf(0, 0);
        try_pf(1, 0);
        if constexpr (C == 12 || C == 13) {
            try_pf(0, 1);
            try_pf(1, 1);
        }
    }
    best.loaded = true;
    return best;
}

std::string octaquanta_cache_dir() {
    if (const char* e = std::getenv("OCTAQUANTA_CACHE_DIR")) {
        if (e[0] != '\0') return std::string(e);
    }
#if defined(_WIN32)
    if (const char* e = std::getenv("LOCALAPPDATA")) {
        if (e[0] != '\0') return std::string(e) + "\\OctaQuanta\\cache";
    }
    return "octaquanta_cache";
#else
    if (const char* e = std::getenv("XDG_CACHE_HOME")) {
        if (e[0] != '\0') return std::string(e) + "/octaquanta";
    }
    if (const char* e = std::getenv("HOME")) {
        if (e[0] != '\0') return std::string(e) + "/.cache/octaquanta";
    }
    return ".octaquanta_cache";
#endif
}

template <int C>
void launch_q8_code(const uint8_t* W, int rows, int K,
                    const strata::ling32::gpu::Q8Blk* x_q8, int N,
                    float* out, int out_stride, int accumulate, cudaStream_t s) {
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) dev = 0;
    static const int qtip30_pair_env = [] {
        const char* e = std::getenv("STRATA_V2_QTIP30_PAIRLUT");
        return e ? ((e[0] == '0') ? 0 : 1) : -1;
    }();
    static const int qtip25_pair_env = [] {
        const char* e = std::getenv("STRATA_V2_QTIP25_PAIRLUT");
        return e ? ((e[0] == '0') ? 0 : 1) : -1;
    }();
    static const int legacy_wmma_env = [] {
        const char* e = std::getenv("STRATA_V2_LEGACY_WMMA");
        return (e && e[0] == '1') ? 1 : 0;
    }();
    static const int persist_blocks_env = [] {
        const char* e = std::getenv("STRATA_V2_PERSIST_BLOCKS");
        return e ? std::atoi(e) : 0;
    }();
    static const int no_persist_env = [] {
        const char* e = std::getenv("STRATA_V2_NO_PERSIST");
        return e ? ((e[0] == '1') ? 1 : 0) : -1;
    }();
    static const int rb2_env = [] {
        const char* e = std::getenv("STRATA_V2_GEMV_RB2");
        return e ? ((e[0] == '1') ? 1 : 0) : -1;
    }();

    const DenseCodecTune& tc = g_dense_tune[dev][C & 15];
    const DenseCodecTune eff_tc = tc.loaded ? tc : default_dense_tune(C, 64);

    if (N >= 16) {
        if (dense_cuda_imma_enabled(dev)) {
#if !defined(STRATA_USE_HIP)
            static const int tile_env = [] {
                const char* e = std::getenv("STRATA_V2_WMMA_TILE");
                return e ? std::atoi(e) : -1;
            }();
            if (C == 4 || C == 11 || C == 12 || C == 13) {
                const int tm = (tile_env >= 0) ? tile_env : eff_tc.prefill_tile;
                if constexpr (C == 12) {
                    const int use_p = (qtip25_pair_env >= 0) ? qtip25_pair_env : eff_tc.prefill_pairlut;
                    if (use_p && tm != 2) launch_dense_imma_tiled<C, true>(W, rows, K, x_q8, N, out, out_stride, accumulate, tm, s);
                    else                  launch_dense_imma_tiled<C, false>(W, rows, K, x_q8, N, out, out_stride, accumulate, tm, s);
                } else if constexpr (C == 13) {
                    const int use_p = (qtip30_pair_env >= 0) ? qtip30_pair_env : eff_tc.prefill_pairlut;
                    if (use_p && tm != 2) launch_dense_imma_tiled<C, true>(W, rows, K, x_q8, N, out, out_stride, accumulate, tm, s);
                    else                  launch_dense_imma_tiled<C, false>(W, rows, K, x_q8, N, out, out_stride, accumulate, tm, s);
                } else {
                    launch_dense_imma_tiled<C, false>(W, rows, K, x_q8, N, out, out_stride, accumulate, tm, s);
                }
                return;
            }
#endif
        }
        if (dense_wmma_enabled(dev)) {
#if defined(STRATA_USE_HIP)
            static const int tile_env = [] {
                const char* e = std::getenv("STRATA_V2_WMMA_TILE");
                return e ? std::atoi(e) : -1;
            }();
            const bool use_legacy = legacy_wmma_env || (eff_tc.wmma_mode == 1);
            if (!use_legacy && (C == 4 || C == 11 || C == 12 || C == 13)) {
                const int tm = (tile_env >= 0) ? tile_env : eff_tc.prefill_tile;
                if constexpr (C == 12) {
                    const int use_p = (qtip25_pair_env >= 0) ? qtip25_pair_env : eff_tc.prefill_pairlut;
                    if (use_p && tm != 2) launch_dense_wmma_tiled<C, true>(W, rows, K, x_q8, N, out, out_stride, accumulate, tm, s);
                    else                  launch_dense_wmma_tiled<C, false>(W, rows, K, x_q8, N, out, out_stride, accumulate, tm, s);
                } else if constexpr (C == 13) {
                    const int use_p = (qtip30_pair_env >= 0) ? qtip30_pair_env : eff_tc.prefill_pairlut;
                    if (use_p && tm != 2) launch_dense_wmma_tiled<C, true>(W, rows, K, x_q8, N, out, out_stride, accumulate, tm, s);
                    else                  launch_dense_wmma_tiled<C, false>(W, rows, K, x_q8, N, out, out_stride, accumulate, tm, s);
                } else {
                    launch_dense_wmma_tiled<C, false>(W, rows, K, x_q8, N, out, out_stride, accumulate, tm, s);
                }
                return;
            }
            static const int nt2_env = [] {
                const char* e = std::getenv("STRATA_V2_WMMA_NT2");
                if (!e) return -1;
                return (e[0] == '0') ? 0 : 1;
            }();
            const bool force_nt2 = (nt2_env >= 0) ? (nt2_env != 0) : (C == 11);
            if (!force_nt2 && dense_wmma_arch(dev) >= 12) {
                constexpr int kNT = 4;
                const dim3 grid(static_cast<unsigned>((rows + 63) / 64),
                                static_cast<unsigned>((N + 16 * kNT - 1) / (16 * kNT)), 1u);
                k_odce8_dense_wmma_i8<C, kNT><<<grid, 128, 0, s>>>(W, rows, K, x_q8, N, out, out_stride, accumulate);
            } else {
                constexpr int kNT = 2;
                const dim3 grid(static_cast<unsigned>((rows + 63) / 64),
                                static_cast<unsigned>((N + 16 * kNT - 1) / (16 * kNT)), 1u);
                k_odce8_dense_wmma_i8<C, kNT><<<grid, 128, 0, s>>>(W, rows, K, x_q8, N, out, out_stride, accumulate);
            }
            return;
#endif
        }
        const dim3 grid(static_cast<unsigned>((rows + 7) / 8),
                        static_cast<unsigned>((N + 15) / 16), 1u);
        k_odce8_dense_dp4a_tiled<C><<<grid, 256, 0, s>>>(W, rows, K, x_q8, N, out, out_stride, accumulate);
        return;
    }
    if (N <= 1) {
        static const int dmode_env = [] {
            const char* e = std::getenv("STRATA_V2_DMODE");
            return e ? std::atoi(e) : -1;
        }();
        int dmode = (dmode_env >= 0) ? dmode_env : eff_tc.decode_mode;
        if (dmode_env < 0) {
            if (no_persist_env == 1) dmode = 0;
            else if (no_persist_env == 0 && dmode == 0) dmode = (rb2_env == 1) ? 2 : 1;
            if (rb2_env == 1 && (dmode == 1 || dmode == 2)) dmode = 2;
            else if (rb2_env == 0 && (dmode == 1 || dmode == 2)) dmode = 1;
        }
        if (dmode == 3 && (C == 4 || C == 11 || C == 12 || C == 13)) {
            const dim3 grid(static_cast<unsigned>((rows + 3) / 4), 1u, 1u);
            k_odce8_dense_gemv_q8_nolut<C, 1><<<grid, 128, 0, s>>>(W, rows, K, x_q8, out, accumulate);
            return;
        }
        if (dmode == 4 && (C == 4 || C == 11 || C == 12 || C == 13)) {
            const dim3 grid(static_cast<unsigned>((rows + 7) / 8), 1u, 1u);
            k_odce8_dense_gemv_q8_nolut<C, 2><<<grid, 128, 0, s>>>(W, rows, K, x_q8, out, accumulate);
            return;
        }
        if ((dmode == 1 || dmode == 2) && (C == 4 || C == 11 || C == 12 || C == 13)) {
            const int max_blocks = (persist_blocks_env > 0) ? persist_blocks_env : eff_tc.decode_blocks;
            const bool is_rb2 = (dmode == 2);
            const int nblk = is_rb2 ? std::min(max_blocks, (rows + 7) / 8) : std::min(max_blocks, (rows + 3) / 4);
            if constexpr (C == 12 || C == 13) {
                const int env_p = (C == 12) ? qtip25_pair_env : qtip30_pair_env;
                const int use_p = (env_p >= 0) ? env_p : eff_tc.decode_pairlut;
                if (use_p) {
                    constexpr size_t kSmem = d_lut_bytes<C, true>();
                    if (is_rb2) k_odce8_dense_gemv_q8_persist<C, 2, true><<<nblk, 128, kSmem, s>>>(W, rows, K, x_q8, out, out_stride, accumulate);
                    else        k_odce8_dense_gemv_q8_persist<C, 1, true><<<nblk, 128, kSmem, s>>>(W, rows, K, x_q8, out, out_stride, accumulate);
                } else {
                    constexpr size_t kSmem = d_lut_bytes<C, false>();
                    if (is_rb2) k_odce8_dense_gemv_q8_persist<C, 2, false><<<nblk, 128, kSmem, s>>>(W, rows, K, x_q8, out, out_stride, accumulate);
                    else        k_odce8_dense_gemv_q8_persist<C, 1, false><<<nblk, 128, kSmem, s>>>(W, rows, K, x_q8, out, out_stride, accumulate);
                }
            } else {
                constexpr size_t kSmem = d_lut_bytes<C, true>();
                if (is_rb2) k_odce8_dense_gemv_q8_persist<C, 2, true><<<nblk, 128, kSmem, s>>>(W, rows, K, x_q8, out, out_stride, accumulate);
                else        k_odce8_dense_gemv_q8_persist<C, 1, true><<<nblk, 128, kSmem, s>>>(W, rows, K, x_q8, out, out_stride, accumulate);
            }
            return;
        }
        if constexpr (C == 13) {
            const dim3 grid(static_cast<unsigned>((rows + 3) / 4), 1u, 1u);
            k_odce8_dense_gemv_q8_fast<C><<<grid, 128, 0, s>>>(W, rows, K, x_q8, out, accumulate);
            return;
        }
        static const int rb1_env = [] {
            const char* e = std::getenv("STRATA_V2_GEMV_RB1");
            if (!e) return -1;
            return (e[0] == '0') ? 0 : 1;
        }();
        const bool use_rb1 = (rb1_env >= 0) ? (rb1_env != 0) : (C != 13);
        if (use_rb1) {
            const dim3 grid(static_cast<unsigned>((rows + 3) / 4), 1u, 1u);
            k_odce8_dense_gemv_q8<C, 1, 1, 128><<<grid, 128, 0, s>>>(W, rows, K, x_q8, N, out, out_stride, accumulate);
        } else {
            const dim3 grid(static_cast<unsigned>((rows + 15) / 16), 1u, 1u);
            k_odce8_dense_gemv_q8<C, 1, 2, 256><<<grid, 256, 0, s>>>(W, rows, K, x_q8, N, out, out_stride, accumulate);
        }
    } else if (N <= 4) {
        const dim3 grid(static_cast<unsigned>((rows + 7) / 8), static_cast<unsigned>((N + 3) / 4), 1u);
        k_odce8_dense_gemv_q8<C, 4, 1><<<grid, 256, 0, s>>>(W, rows, K, x_q8, N, out, out_stride, accumulate);
    } else {
        const dim3 grid(static_cast<unsigned>((rows + 7) / 8), static_cast<unsigned>((N + 7) / 8), 1u);
        k_odce8_dense_gemv_q8<C, 8, 1><<<grid, 256, 0, s>>>(W, rows, K, x_q8, N, out, out_stride, accumulate);
    }
}

template <int C>
float bench_one_dense_decode(const uint8_t* W, int rows, int K, const strata::ling32::gpu::Q8Blk* xq,
                             float* out, int dmode, int blocks, int pairlut, cudaStream_t s) {
    auto launch = [&]() {
        if (dmode == 3) {
            const dim3 grid(static_cast<unsigned>((rows + 3) / 4), 1u, 1u);
            k_odce8_dense_gemv_q8_nolut<C, 1><<<grid, 128, 0, s>>>(W, rows, K, xq, out, 0);
        } else if (dmode == 4) {
            const dim3 grid(static_cast<unsigned>((rows + 7) / 8), 1u, 1u);
            k_odce8_dense_gemv_q8_nolut<C, 2><<<grid, 128, 0, s>>>(W, rows, K, xq, out, 0);
        } else if (dmode == 0) {
            if constexpr (C == 13) {
                const dim3 grid(static_cast<unsigned>((rows + 3) / 4), 1u, 1u);
                k_odce8_dense_gemv_q8_fast<C><<<grid, 128, 0, s>>>(W, rows, K, xq, out, 0);
            } else {
                const dim3 grid(static_cast<unsigned>((rows + 3) / 4), 1u, 1u);
                k_odce8_dense_gemv_q8<C, 1, 1, 128><<<grid, 128, 0, s>>>(W, rows, K, xq, 1, out, rows, 0);
            }
        } else {
            const bool is_rb2 = (dmode == 2);
            const int nblk = is_rb2 ? std::min(blocks, (rows + 7) / 8) : std::min(blocks, (rows + 3) / 4);
            if constexpr (C == 12 || C == 13) {
                if (pairlut) {
                    constexpr size_t kSmem = d_lut_bytes<C, true>();
                    if (is_rb2) k_odce8_dense_gemv_q8_persist<C, 2, true><<<nblk, 128, kSmem, s>>>(W, rows, K, xq, out, rows, 0);
                    else        k_odce8_dense_gemv_q8_persist<C, 1, true><<<nblk, 128, kSmem, s>>>(W, rows, K, xq, out, rows, 0);
                } else {
                    constexpr size_t kSmem = d_lut_bytes<C, false>();
                    if (is_rb2) k_odce8_dense_gemv_q8_persist<C, 2, false><<<nblk, 128, kSmem, s>>>(W, rows, K, xq, out, rows, 0);
                    else        k_odce8_dense_gemv_q8_persist<C, 1, false><<<nblk, 128, kSmem, s>>>(W, rows, K, xq, out, rows, 0);
                }
            } else {
                constexpr size_t kSmem = d_lut_bytes<C, true>();
                if (is_rb2) k_odce8_dense_gemv_q8_persist<C, 2, true><<<nblk, 128, kSmem, s>>>(W, rows, K, xq, out, rows, 0);
                else        k_odce8_dense_gemv_q8_persist<C, 1, true><<<nblk, 128, kSmem, s>>>(W, rows, K, xq, out, rows, 0);
            }
        }
    };
    (void)cudaGetLastError();
    launch();
    if (cudaGetLastError() != cudaSuccess) return 1e9f;
    cudaEvent_t ev0, ev1;
    cudaEventCreate(&ev0);
    cudaEventCreate(&ev1);
    cudaEventRecord(ev0, s);
    for (int i = 0; i < 6; ++i) launch();
    const bool launch_ok = (cudaGetLastError() == cudaSuccess);
    cudaEventRecord(ev1, s);
    const bool sync_ok = launch_ok && (cudaEventSynchronize(ev1) == cudaSuccess);
    float ms = 1e9f;
    if (!sync_ok || cudaEventElapsedTime(&ms, ev0, ev1) != cudaSuccess) {
        (void)cudaGetLastError();
        ms = 1e9f;
    }
    cudaEventDestroy(ev0);
    cudaEventDestroy(ev1);
    return ms;
}

template <int C>
float bench_one_dense_prefill(const uint8_t* W, int rows, int K, const strata::ling32::gpu::Q8Blk* xq,
                              int N, float* out, int pairlut, int tile_mode, bool use_cuda_imma, cudaStream_t s) {
    auto launch = [&]() {
        if (use_cuda_imma) {
            if constexpr (C == 12 || C == 13) {
                if (pairlut && tile_mode != 2) launch_dense_imma_tiled<C, true>(W, rows, K, xq, N, out, rows, 0, tile_mode, s);
                else                           launch_dense_imma_tiled<C, false>(W, rows, K, xq, N, out, rows, 0, tile_mode, s);
            } else {
                launch_dense_imma_tiled<C, false>(W, rows, K, xq, N, out, rows, 0, tile_mode, s);
            }
        } else {
            if constexpr (C == 12 || C == 13) {
                if (pairlut && tile_mode != 2) launch_dense_wmma_tiled<C, true>(W, rows, K, xq, N, out, rows, 0, tile_mode, s);
                else                           launch_dense_wmma_tiled<C, false>(W, rows, K, xq, N, out, rows, 0, tile_mode, s);
            } else {
                launch_dense_wmma_tiled<C, false>(W, rows, K, xq, N, out, rows, 0, tile_mode, s);
            }
        }
    };
    (void)cudaGetLastError();
    launch();
    if (cudaGetLastError() != cudaSuccess) return 1e9f;
    cudaEvent_t ev0, ev1;
    cudaEventCreate(&ev0);
    cudaEventCreate(&ev1);
    cudaEventRecord(ev0, s);
    for (int i = 0; i < 4; ++i) launch();
    const bool launch_ok = (cudaGetLastError() == cudaSuccess);
    cudaEventRecord(ev1, s);
    const bool sync_ok = launch_ok && (cudaEventSynchronize(ev1) == cudaSuccess);
    float ms = 1e9f;
    if (!sync_ok || cudaEventElapsedTime(&ms, ev0, ev1) != cudaSuccess) {
        (void)cudaGetLastError();
        ms = 1e9f;
    }
    cudaEventDestroy(ev0);
    cudaEventDestroy(ev1);
    return ms;
}

template <int C>
DenseCodecTune autotune_codec_gpu(const uint8_t* W, int rows, int K, const strata::ling32::gpu::Q8Blk* xq,
                                  int N, float* out, int cu_count, bool tune_tc, bool use_cuda_imma, cudaStream_t s) {
    DenseCodecTune best = default_dense_tune(C, cu_count);
    const int b4 = std::max(64, cu_count * 4);
    const int b8 = std::max(128, cu_count * 8);
    float best_dec = 1e9f;
    auto try_dec = [&](int dm, int blk, int pl) {
        const float ms = bench_one_dense_decode<C>(W, rows, K, xq, out, dm, blk, pl, s);
        if (ms < best_dec) {
            best_dec = ms;
            best.decode_mode = dm;
            best.decode_blocks = blk;
            best.decode_pairlut = pl;
        }
    };
    try_dec(0, b8, 0);
    try_dec(3, b8, 0); // nolut_rb1 (0 LDS, 0 sync, 0 shuffles)
    try_dec(4, b8, 0); // nolut_rb2 (0 LDS, 0 sync, 0 shuffles)
    if constexpr (C == 12 || C == 13) {
        try_dec(2, b8, 1);
    } else {
        try_dec(2, b8, 0);
    }

    best.wmma_mode = 0;
    if (tune_tc) {
        float best_pf = 1e9f;
        auto try_pf = [&](int tile, int pl) {
            const float ms = bench_one_dense_prefill<C>(W, rows, K, xq, N, out, pl, tile, use_cuda_imma, s);
            if (ms < best_pf) {
                best_pf = ms;
                best.prefill_tile = tile;
                best.prefill_pairlut = pl;
            }
        };
        if constexpr (C == 12 || C == 13) {
            try_pf(0, 0);
            try_pf(0, 1);
            try_pf(1, 0);
            try_pf(1, 1);
        } else {
            try_pf(0, 0);
            try_pf(1, 0);
        }
    }
    best.loaded = true;
    return best;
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
    int cur = 0;
    if (cudaGetDevice(&cur) != cudaSuccess) return false;
    const int target = (device >= 0) ? device : cur;
    const int dbit = target & 63;
    const uint64_t bit = 1ull << dbit;
    if (g_dense_init_mask.load(std::memory_order_acquire) & bit) return true;

    std::lock_guard<std::mutex> lk(g_dense_init_mu);
    if (g_dense_init_mask.load(std::memory_order_relaxed) & bit) return true;

    if (target != cur && cudaSetDevice(target) != cudaSuccess) return false;

    uint8_t cb12[2048], par12[256];
    build_e8p12_codebook(cb12, par12);
    uint32_t cb12_packed[512];
    uint2 cb12_x2[256];
    std::memcpy(cb12_packed, cb12, 2048);
    for (int i = 0; i < 256; ++i) {
        const uint32_t r0 = cb12_packed[i * 2];
        const uint32_t r1 = cb12_packed[i * 2 + 1];
        cb12_packed[i * 2] = r0 | (static_cast<uint32_t>(par12[i] & 1u) << 31);
        cb12_x2[i] = make_uint2((r0 << 1) | (static_cast<uint32_t>(par12[i] & 1u) << 31), r1 << 1);
    }

    uint16_t h_p25[8192];
    for (uint32_t u = 0; u < 8192; ++u) {
        const uint32_t h = qtip_hash_u(u);
        const uint32_t b0 = static_cast<uint32_t>(static_cast<uint8_t>(kQtipGaussLutI8[h & 0xFFu]));
        const uint32_t b1 = static_cast<uint32_t>(static_cast<uint8_t>(kQtipGaussLutI8[(h >> 8) & 0xFFu]));
        h_p25[u] = static_cast<uint16_t>(b0 | (b1 << 8));
    }
    uint16_t h_p30[16384];
    for (uint32_t u = 0; u < 16384; ++u) {
        const uint32_t h = qtip_hash_u(u);
        const uint32_t b0 = static_cast<uint32_t>(static_cast<uint8_t>(kQtipGaussLutI8[h & 0xFFu]));
        const uint32_t b1 = static_cast<uint32_t>(static_cast<uint8_t>(kQtipGaussLutI8[(h >> 8) & 0xFFu]));
        h_p30[u] = static_cast<uint16_t>(b0 | (b1 << 8));
    }

    const bool ok =
        cudaMemcpyToSymbol(c_d_e8p12_tab, cb12_packed, sizeof(cb12_packed)) == cudaSuccess &&
        cudaMemcpyToSymbol(c_d_e8p12_tab_x2, cb12_x2, sizeof(cb12_x2)) == cudaSuccess &&
        cudaMemcpyToSymbol(c_d_qtip_lut, kQtipGaussLutI8, sizeof(kQtipGaussLutI8)) == cudaSuccess &&
        cudaMemcpyToSymbol(g_d_qtip25_pair_lut, h_p25, sizeof(h_p25)) == cudaSuccess &&
        cudaMemcpyToSymbol(g_d_qtip30_pair_lut, h_p30, sizeof(h_p30)) == cudaSuccess;

    if (ok) (void)dense_cuda_imma_arch(target);
    if (target != cur) cudaSetDevice(cur);
    if (ok) g_dense_init_mask.fetch_or(bit, std::memory_order_release);
    return ok;
}

void odce8_dense_set_wmma_override(int mode) {
    g_dense_wmma_override.store(mode < 0 ? -1 : (mode ? 1 : 0), std::memory_order_relaxed);
}

bool odce8_dense_wmma_available(int device) {
    return dense_wmma_arch(device) >= 11 || dense_cuda_imma_arch(device) >= 75;
}

void odce8_dense_autotune_or_load(int device, uint32_t code_mask, int H, int I, cudaStream_t s) {
    if (device < 0 || device >= 64 || code_mask == 0) return;
    if (!dense_odce8_init(device)) return;
    const char* mode_env = std::getenv("STRATA_V2_AUTOTUNE");
    const bool disabled = (mode_env && mode_env[0] == '0');
    const bool force = (mode_env && std::strcmp(mode_env, "force") == 0);

    cudaDeviceProp prop{};
    if (cudaGetDeviceProperties(&prop, device) != cudaSuccess) return;
    const int cu_count = std::max(1, prop.multiProcessorCount);
    std::string arch = "gpu";
#if defined(STRATA_USE_HIP)
    if (prop.gcnArchName[0] != '\0') arch = prop.gcnArchName;
    const auto colon = arch.find(':');
    if (colon != std::string::npos) arch = arch.substr(0, colon);
#else
    arch = "sm_" + std::to_string(prop.major) + std::to_string(prop.minor);
#endif

    if (disabled) {
        for (int c : {4, 11, 12, 13}) {
            if (code_mask & (1u << c)) {
                g_dense_tune[device][c] = default_dense_tune(c, cu_count);
                g_dense_tune[device][c].loaded = true;
            }
        }
        return;
    }

    const std::string cdir = octaquanta_cache_dir();
    char fname[160];
    std::snprintf(fname, sizeof(fname), "strata_v2_v5_%s_cu%d_m%u_h%d_i%d.cfg", arch.c_str(), cu_count, code_mask, H, I);
    const std::filesystem::path cpath = std::filesystem::path(cdir) / fname;

    // Try loading cached profile (< 1 ms)
    std::error_code ec;
    if (!force && std::filesystem::exists(cpath, ec) && !ec) {
        std::ifstream ifs(cpath);
        std::string line;
        bool ok_hdr = false;
        bool ok_arch = false;
        bool ok_cu = false;
        bool ok_mask = false;
        DenseCodecTune tmp[16];
        for (int c = 0; c < 16; ++c) tmp[c] = default_dense_tune(c, cu_count);
        while (std::getline(ifs, line)) {
            if (!line.empty() && line.back() == '\r') line.pop_back();
            if (line == "schema=5") { ok_hdr = true; continue; }
            if (line == ("gpu_arch=" + arch)) { ok_arch = true; continue; }
            if (line == ("cu_count=" + std::to_string(cu_count))) { ok_cu = true; continue; }
            if (line == ("code_mask=" + std::to_string(code_mask))) { ok_mask = true; continue; }
            int c = 0, dm = 0, blk = 256, dpl = 0, ppl = 0, wm = 0, pt = 1;
            if (std::sscanf(line.c_str(), "c%d=%d,%d,%d,%d,%d,%d", &c, &dm, &blk, &dpl, &ppl, &wm, &pt) == 7 &&
                c >= 0 && c < 16 && valid_dense_tune_fields(dm, blk, dpl, ppl, wm, pt)) {
                tmp[c].decode_mode = dm;
                tmp[c].decode_blocks = blk;
                tmp[c].decode_pairlut = dpl;
                tmp[c].prefill_pairlut = ppl;
                tmp[c].wmma_mode = wm;
                tmp[c].prefill_tile = pt;
                tmp[c].loaded = true;
            }
        }
        if (ok_hdr && ok_arch && ok_cu && ok_mask) {
            bool all_found = true;
            for (int c : {4, 11, 12, 13}) {
                if ((code_mask & (1u << c)) && !tmp[c].loaded) all_found = false;
            }
            if (all_found) {
                for (int c : {4, 11, 12, 13}) {
                    if (code_mask & (1u << c)) g_dense_tune[device][c] = tmp[c];
                }
                std::fprintf(stderr, "[OctaQuanta AutoTune] Loaded cached profile v4 (%s, %d CUs) from %s\n",
                             arch.c_str(), cu_count, cpath.string().c_str());
                return;
            }
        }
    }

    // Cache miss: run fast micro-benchmark (~200-500 ms) using bounded planar scratch buffers
    struct AutoTuneDevGuard {
        int prev = 0;
        bool switched = false;
        explicit AutoTuneDevGuard(int target) {
            if (cudaGetDevice(&prev) == cudaSuccess && prev != target) {
                switched = (cudaSetDevice(target) == cudaSuccess);
            }
        }
        ~AutoTuneDevGuard() {
            if (switched) (void)cudaSetDevice(prev);
        }
    } dev_guard(device);

    const int rows = ((std::min(std::max(H, 2048), 6656) + 255) & ~255);
    const int K = rows;
    const int N = 512;
    const size_t w_bytes = static_cast<size_t>(rows) * (K / 256) * 134;
    const size_t xq_bytes = static_cast<size_t>(N) * K;
    const size_t xs_bytes = static_cast<size_t>(N) * (K / 64) * sizeof(float);
    const size_t o_bytes = static_cast<size_t>(N) * rows * sizeof(float);
    uint8_t* d_w = nullptr;
    int8_t* d_xq = nullptr;
    float* d_xs = nullptr;
    float* d_out = nullptr;
    if (cudaMalloc(&d_w, w_bytes) != cudaSuccess ||
        cudaMalloc(&d_xq, xq_bytes) != cudaSuccess ||
        cudaMalloc(&d_xs, xs_bytes) != cudaSuccess ||
        cudaMalloc(&d_out, o_bytes) != cudaSuccess) {
        if (d_w) cudaFree(d_w);
        if (d_xq) cudaFree(d_xq);
        if (d_xs) cudaFree(d_xs);
        if (d_out) cudaFree(d_out);
        for (int c : {4, 11, 12, 13}) {
            if (code_mask & (1u << c)) {
                g_dense_tune[device][c] = default_dense_tune(c, cu_count);
                g_dense_tune[device][c].loaded = true;
            }
        }
        return;
    }
    cudaMemsetAsync(d_xq, 0x01, xq_bytes, s);
    cudaMemsetAsync(d_xs, 0x00, xs_bytes, s);
    std::vector<uint32_t> h_rand(w_bytes / 4);
    uint32_t rng = 0x9E3779B9u;
    for (size_t i = 0; i < h_rand.size(); ++i) {
        rng = rng * 1664525u + 1013904223u;
        h_rand[i] = rng;
    }
    cudaMemcpyAsync(d_w, h_rand.data(), h_rand.size() * 4, cudaMemcpyHostToDevice, s);
    for (int wi = 0; wi < 8; ++wi) {
        k_odce8_dense_gemv_q8_nolut_planar<4, 1><<<(rows + 3) / 4, 128, 0, s>>>(d_w, rows, K, d_xq, d_xs, d_out, 0);
    }
    cudaStreamSynchronize(s);

    cudaEvent_t t0, t1;
    cudaEventCreate(&t0);
    cudaEventCreate(&t1);
    cudaEventRecord(t0, s);

    const bool use_amd_wmma = dense_wmma_enabled(device);
    const bool use_cuda_imma = dense_cuda_imma_enabled(device);
    const bool tune_tc = use_amd_wmma || use_cuda_imma;
    for (int c : {4, 11, 12, 13}) {
        if (!(code_mask & (1u << c))) continue;
        if (c == 4)       g_dense_tune[device][c] = autotune_codec_gpu_planar<4>(d_w, rows, K, d_xq, d_xs, N, d_out, cu_count, tune_tc, use_cuda_imma, s);
        else if (c == 11) g_dense_tune[device][c] = autotune_codec_gpu_planar<11>(d_w, rows, K, d_xq, d_xs, N, d_out, cu_count, tune_tc, use_cuda_imma, s);
        else if (c == 12) g_dense_tune[device][c] = autotune_codec_gpu_planar<12>(d_w, rows, K, d_xq, d_xs, N, d_out, cu_count, tune_tc, use_cuda_imma, s);
        else if (c == 13) g_dense_tune[device][c] = autotune_codec_gpu_planar<13>(d_w, rows, K, d_xq, d_xs, N, d_out, cu_count, tune_tc, use_cuda_imma, s);
    }

    cudaEventRecord(t1, s);
    cudaEventSynchronize(t1);
    float tune_ms = 0.0f;
    cudaEventElapsedTime(&tune_ms, t0, t1);
    cudaEventDestroy(t0);
    cudaEventDestroy(t1);
    cudaFree(d_w);
    cudaFree(d_xq);
    cudaFree(d_xs);
    cudaFree(d_out);

    try {
        std::filesystem::create_directories(cdir);
#if defined(_WIN32)
        const unsigned long pid = static_cast<unsigned long>(_getpid());
#else
        const unsigned long pid = static_cast<unsigned long>(getpid());
#endif
        const std::filesystem::path tmp_path = cpath.string() + ".tmp." + std::to_string(pid);
        bool wrote = false;
        {
            std::ofstream ofs(tmp_path, std::ios::out | std::ios::trunc);
            if (ofs) {
                ofs << "schema=5\n"
                    << "gpu_arch=" << arch << "\n"
                    << "cu_count=" << cu_count << "\n"
                    << "code_mask=" << code_mask << "\n";
                for (int c : {4, 11, 12, 13}) {
                    if (!(code_mask & (1u << c))) continue;
                    const auto& tc = g_dense_tune[device][c];
                    ofs << "c" << c << "=" << tc.decode_mode << "," << tc.decode_blocks << ","
                        << tc.decode_pairlut << "," << tc.prefill_pairlut << "," << tc.wmma_mode << "," << tc.prefill_tile << "\n";
                }
                ofs.flush();
                wrote = ofs.good();
            }
        }
        if (wrote) {
            std::error_code rec;
            std::filesystem::rename(tmp_path, cpath, rec);
            if (rec) {
                std::error_code rm_ec;
                std::filesystem::remove(cpath, rm_ec);
                rec.clear();
                std::filesystem::rename(tmp_path, cpath, rec);
            }
            if (rec) {
                std::error_code rm_ec;
                std::filesystem::remove(tmp_path, rm_ec);
            } else {
                std::fprintf(stderr, "[OctaQuanta AutoTune] Tuned & cached v4 (%s, %d CUs) in %.0f ms -> %s\n",
                             arch.c_str(), cu_count, tune_ms, cpath.string().c_str());
            }
        } else {
            std::error_code rm_ec;
            std::filesystem::remove(tmp_path, rm_ec);
        }
    } catch (...) {
        // Non-fatal: keep tuned config in memory if cache dir is not writable
    }
}

void odce8_dense_gemv_q8_planar(const uint8_t* W, int code, int rows, int K,
                                const int8_t* x_q, const float* x_sc, int N,
                                float* out, int out_stride, bool accumulate, cudaStream_t s) {
    if (rows <= 0 || K <= 0 || N <= 0 || (K % 256) != 0) return;
    const int acc = accumulate ? 1 : 0;
    switch (code) {
    case kCodeS4K:    launch_q8_planar_code<4>(W, rows, K, x_q, x_sc, N, out, out_stride, acc, s); break;
    case kCodeS8K:    launch_q8_planar_code<8>(W, rows, K, x_q, x_sc, N, out, out_stride, acc, s); break;
    case kCodeE8P12:  launch_q8_planar_code<11>(W, rows, K, x_q, x_sc, N, out, out_stride, acc, s); break;
    case kCodeQtip25: launch_q8_planar_code<12>(W, rows, K, x_q, x_sc, N, out, out_stride, acc, s); break;
    case kCodeQtip30: launch_q8_planar_code<13>(W, rows, K, x_q, x_sc, N, out, out_stride, acc, s); break;
    default: break;
    }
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

__device__ __forceinline__ float d_warp_fwht32(float v, int lane) {
#pragma unroll
    for (int s = 1; s < 32; s <<= 1) {
        const float o = __shfl_xor_sync(kFullD, v, s);
        v = (lane & s) ? (o - v) : (v + o);
    }
    return v;
}

__device__ __forceinline__ void d_fwht256_inplace(float* sh, int tid) {
    // 5 register-shuffle stages + only 3 __syncthreads() stages (down from 8 barriers!)
    const int lane = tid & 31;
    sh[tid] = d_warp_fwht32(sh[tid], lane);
    __syncthreads();
#pragma unroll
    for (int s = 0; s < 3; ++s) {
        const int step = 32 << s;
        if (tid < 128) {
            const int mask = step - 1;
            const int i0 = ((tid >> (5 + s)) << (6 + s)) | (tid & mask);
            const int i1 = i0 + step;
            const float a = sh[i0];
            const float b = sh[i1];
            sh[i0] = a + b;
            sh[i1] = a - b;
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

    __shared__ __align__(16) uint32_t s_tab[dense_tab_u32(C)];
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

    __shared__ __align__(16) uint32_t s_tab[dense_tab_u32(C)];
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

// Dense FFN fused: separate gate_rot [N, I] + up_rot [N, I] -> inv_rht -> SiLU/GeGLU -> fwd_rht -> Q8Blk.
__global__ void __launch_bounds__(256) k_odce8_v2_dense_act_rht_q8(
        const float* __restrict__ gate_rot,
        const float* __restrict__ up_rot,
        const int8_t* __restrict__ signs_i,
        strata::ling32::gpu::Q8Blk* __restrict__ act_q8,
        int I, int act_type) {
    __shared__ float sh_g[256];
    __shared__ float sh_u[256];
    const int b = static_cast<int>(blockIdx.x);
    const int tok = static_cast<int>(blockIdx.y);
    const int tid = threadIdx.x;
    const int idx = b * 256 + tid;
    const size_t off = static_cast<size_t>(tok) * I + idx;
    const float sgn = static_cast<float>(signs_i[idx]);

    sh_g[tid] = gate_rot[off];
    sh_u[tid] = up_rot[off];
    __syncthreads();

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

    sh_g[tid] = av * sgn;
    __syncthreads();
    d_fwht256_inplace(sh_g, tid);
    const float y = sh_g[tid] * kInvSqrt256;

    const int g = tid >> 6;
    const int in_g = tid & 63;
    const int lane = tid & 31;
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
        auto& dst = act_q8[static_cast<size_t>(tok) * (I >> 6) + b * 4 + g];
        dst.qs[lane] = static_cast<int8_t>(max(-127, min(127, __float2int_rn(v0 * inv))));
        dst.qs[32 + lane] = static_cast<int8_t>(max(-127, min(127, __float2int_rn(v1 * inv))));
        if (lane == 0) {
            dst.d = d;
            dst.s = sm;
        }
    }
}

void odce8_v2_moe_act_rht_q8(
        const float* gu_rot, const int8_t* signs_i,
        strata::ling32::gpu::Q8Blk* act_q8,
        int M_pairs, int moe_I, int act_type, cudaStream_t s) {
    if (M_pairs <= 0 || moe_I <= 0 || (moe_I % 256) != 0) return;
    const dim3 grid(static_cast<unsigned>(moe_I / 256), static_cast<unsigned>(M_pairs), 1u);
    k_odce8_v2_moe_act_rht_q8<<<grid, 256, 0, s>>>(gu_rot, signs_i, act_q8, moe_I, act_type);
}

// Planar Dense FFN fused: gate_rot + up_rot -> fast warp-FWHT inv -> SiLU/GeGLU -> fast warp-FWHT fwd -> planar x_q/x_sc.
__global__ void __launch_bounds__(256) k_odce8_v2_dense_act_rht_q8_planar(
        const float* __restrict__ gate_rot,
        const float* __restrict__ up_rot,
        const int8_t* __restrict__ signs_i,
        int8_t* __restrict__ x_q,
        float* __restrict__ x_sc,
        int I, int act_type) {
    __shared__ float sh_g[256];
    __shared__ float sh_u[256];
    const int b = static_cast<int>(blockIdx.x);
    const int tok = static_cast<int>(blockIdx.y);
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int idx = b * 256 + tid;
    const size_t off = static_cast<size_t>(tok) * I + idx;
    const float sgn = static_cast<float>(signs_i[idx]);

    sh_g[tid] = d_warp_fwht32(gate_rot[off], lane);
    sh_u[tid] = d_warp_fwht32(up_rot[off], lane);
    __syncthreads();

#pragma unroll
    for (int s = 0; s < 3; ++s) {
        const int step = 32 << s;
        if (tid < 128) {
            const int mask = step - 1;
            const int i0 = ((tid >> (5 + s)) << (6 + s)) | (tid & mask);
            const int i1 = i0 + step;
            const float ga = sh_g[i0], gb = sh_g[i1];
            const float ua = sh_u[i0], ub = sh_u[i1];
            sh_g[i0] = ga + gb; sh_g[i1] = ga - gb;
            sh_u[i0] = ua + ub; sh_u[i1] = ua - ub;
        }
        __syncthreads();
    }
    constexpr float kInvSqrt256 = 1.0f / 16.0f;
    const float gv = sh_g[tid] * kInvSqrt256 * sgn;
    const float uv = sh_u[tid] * kInvSqrt256 * sgn;
    const float av = (act_type == 1)
        ? (0.5f * gv * (1.0f + tanhf(0.7978845608028654f * (gv + 0.044715f * gv * gv * gv))) * uv)
        : ((gv / (1.0f + expf(-gv))) * uv);

    sh_g[tid] = d_warp_fwht32(av * sgn, lane);
    __syncthreads();
#pragma unroll
    for (int s = 0; s < 3; ++s) {
        const int step = 32 << s;
        if (tid < 128) {
            const int mask = step - 1;
            const int i0 = ((tid >> (5 + s)) << (6 + s)) | (tid & mask);
            const int i1 = i0 + step;
            const float a = sh_g[i0], c = sh_g[i1];
            sh_g[i0] = a + c; sh_g[i1] = a - c;
        }
        __syncthreads();
    }

    const int g = tid >> 6;
    const int in_g = tid & 63;
    if (in_g < 32) {
        const int base = g * 64;
        const float v0 = sh_g[base + lane] * kInvSqrt256;
        const float v1 = sh_g[base + 32 + lane] * kInvSqrt256;
        const float am = d_warp_max(fmaxf(fabsf(v0), fabsf(v1)));
        const float d = am * (1.0f / 127.0f);
        const float inv = (am > 0.0f) ? (127.0f / am) : 0.0f;
        const size_t q_off = static_cast<size_t>(tok) * I + b * 256 + base;
        x_q[q_off + lane] = static_cast<int8_t>(max(-127, min(127, __float2int_rn(v0 * inv))));
        x_q[q_off + 32 + lane] = static_cast<int8_t>(max(-127, min(127, __float2int_rn(v1 * inv))));
        if (lane == 0) {
            x_sc[static_cast<size_t>(tok) * (I >> 6) + b * 4 + g] = d;
        }
    }
}

void odce8_v2_dense_act_rht_q8_planar(
        const float* gate_rot, const float* up_rot, const int8_t* signs_i,
        int8_t* x_q, float* x_sc,
        int N, int I, int act_type, cudaStream_t s) {
    if (N <= 0 || I <= 0 || (I % 256) != 0) return;
    const dim3 grid(static_cast<unsigned>(I / 256), static_cast<unsigned>(N), 1u);
    k_odce8_v2_dense_act_rht_q8_planar<<<grid, 256, 0, s>>>(gate_rot, up_rot, signs_i, x_q, x_sc, I, act_type);
}

void odce8_v2_dense_act_rht_q8(
        const float* gate_rot, const float* up_rot, const int8_t* signs_i,
        strata::ling32::gpu::Q8Blk* act_q8,
        int N, int I, int act_type, cudaStream_t s) {
    if (N <= 0 || I <= 0 || (I % 256) != 0) return;
    const dim3 grid(static_cast<unsigned>(I / 256), static_cast<unsigned>(N), 1u);
    k_odce8_v2_dense_act_rht_q8<<<grid, 256, 0, s>>>(gate_rot, up_rot, signs_i, act_q8, I, act_type);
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
