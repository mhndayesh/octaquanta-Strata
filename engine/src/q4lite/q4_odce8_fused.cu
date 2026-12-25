// src/q4lite/q4_odce8_fused.cu - Persistent single-launch fused ODCE8 MoE kernel (N=1, top_k=8, D=2048, I=512).
// Kept in its own translation unit so q4_moe.cu does not bloat AMDGPU codegen / link time.
#include "q4_moe.hpp"

#include <atomic>
#include <cstdint>

namespace strata::q4lite::gpu {
namespace {

constexpr unsigned kFull = 0xFFFFFFFFu;
constexpr int kFRB = 4;

__device__ __forceinline__ int ld_vol_int(const int* p) { return *reinterpret_cast<const volatile int*>(p); }
__device__ __forceinline__ float div255_f(uint8_t u) { return static_cast<float>(u) * (1.0f / 255.0f); }

__device__ __forceinline__ uint16_t ld16_f(const uint8_t* p) {
    return static_cast<uint16_t>(p[0]) | (static_cast<uint16_t>(p[1]) << 8);
}

__device__ __forceinline__ float warp_sum_f(float x) {
#pragma unroll
    for (int off = 16; off >= 1; off >>= 1) x += __shfl_xor_sync(kFull, x, off);
    return x;
}

__device__ __forceinline__ float fwht32_f(float x, int lane) {
#pragma unroll
    for (int step = 1; step < 32; step <<= 1) {
        const float other = __shfl_xor_sync(kFull, x, step);
        x = (lane & step) ? (other - x) : (x + other);
    }
    return x;
}

__device__ __forceinline__ void unpack_p5_lane_f(const uint8_t* __restrict__ sb_base, int lane, uint32_t& w0, uint32_t& w1) {
    const uint32_t lo = reinterpret_cast<const uint32_t*>(sb_base)[lane];
    const uint32_t hi = static_cast<uint32_t>(sb_base[128 + lane]);
    const int q0 = static_cast<int>(lo & 31u) - 16;
    const int q1 = static_cast<int>((lo >> 5) & 31u) - 16;
    const int q2 = static_cast<int>((lo >> 10) & 31u) - 16;
    const int q3 = static_cast<int>((lo >> 15) & 31u) - 16;
    const int q4 = static_cast<int>((lo >> 20) & 31u) - 16;
    const int q5 = static_cast<int>((lo >> 25) & 31u) - 16;
    const int q6 = static_cast<int>(((lo >> 30) & 3u) | ((hi & 7u) << 2)) - 16;
    const int q7 = static_cast<int>((hi >> 3) & 31u) - 16;
    w0 = static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q0))) |
         (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q1))) << 8) |
         (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q2))) << 16) |
         (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q3))) << 24);
    w1 = static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q4))) |
         (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q5))) << 8) |
         (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q6))) << 16) |
         (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q7))) << 24);
}

__device__ __forceinline__ void odce8_dot_rows_f32(int code, const uint8_t* wbase, int row0, int rows, int nsb,
                                                   const float* act, int lane, const uint64_t* odce8_lut,
                                                   const int8_t* hbase, size_t hot_stride, bool hot_p5,
                                                   float (&acc)[kFRB]) {
    const int g = lane >> 3;
    const int idx0 = lane * 8;
    const int sb_b = (code == 9) ? 102 : 70;
#pragma unroll
    for (int r = 0; r < kFRB; ++r) acc[r] = 0.0f;

    for (int sb = 0; sb < nsb; ++sb) {
        const float4* xp = reinterpret_cast<const float4*>(act + sb * 256 + idx0);
        const float4 xa = xp[0], xb = xp[1];
        const float xs[8] = {xa.x, xa.y, xa.z, xa.w, xb.x, xb.y, xb.z, xb.w};
#pragma unroll
        for (int r = 0; r < kFRB; ++r) {
            const int rr = min(row0 + r, rows - 1);
            const uint8_t* blk = wbase + (static_cast<size_t>(rr) * nsb + sb) * sb_b;
            const float D = __half2float(__ushort_as_half(static_cast<unsigned short>(ld16_f(blk))));
            const float eff = D * div255_f(blk[2 + g]);
            uint32_t w0 = 0, w1 = 0;
            if (code == 9) {
                if (hbase) {
                    const uint8_t* hr = reinterpret_cast<const uint8_t*>(hbase + static_cast<size_t>(rr) * hot_stride);
                    if (hot_p5) {
                        unpack_p5_lane_f(hr + static_cast<size_t>(sb) * 160u, lane, w0, w1);
                    } else {
                        const uint32_t* q32 = reinterpret_cast<const uint32_t*>(hr + static_cast<size_t>(sb) * 256u + idx0);
                        w0 = q32[0];
                        w1 = q32[1];
                    }
                } else {
                    const uint8_t* p3 = blk + 6 + 3 * lane;
                    odce8_decode_3bytes_i8(p3[0], p3[1], p3[2], w0, w1);
                }
            } else {
                const uint8_t* p2 = blk + 6 + 2 * lane;
                if (odce8_lut) {
                    const uint32_t k16 = static_cast<uint32_t>(p2[0]) | (static_cast<uint32_t>(p2[1]) << 8);
                    const uint64_t packed = odce8_lut[k16];
                    w0 = static_cast<uint32_t>(packed);
                    w1 = static_cast<uint32_t>(packed >> 32);
                } else {
                    odce8_decode_2bytes_i8(p2[0], p2[1], w0, w1);
                }
            }
            float s = 0.0f;
            s = fmaf(static_cast<float>(static_cast<int8_t>(w0 & 0xFFu)), xs[0], s);
            s = fmaf(static_cast<float>(static_cast<int8_t>((w0 >> 8) & 0xFFu)), xs[1], s);
            s = fmaf(static_cast<float>(static_cast<int8_t>((w0 >> 16) & 0xFFu)), xs[2], s);
            s = fmaf(static_cast<float>(static_cast<int8_t>((w0 >> 24) & 0xFFu)), xs[3], s);
            s = fmaf(static_cast<float>(static_cast<int8_t>(w1 & 0xFFu)), xs[4], s);
            s = fmaf(static_cast<float>(static_cast<int8_t>((w1 >> 8) & 0xFFu)), xs[5], s);
            s = fmaf(static_cast<float>(static_cast<int8_t>((w1 >> 16) & 0xFFu)), xs[6], s);
            s = fmaf(static_cast<float>(static_cast<int8_t>((w1 >> 24) & 0xFFu)), xs[7], s);
            acc[r] = fmaf(eff, s, acc[r]);
        }
    }
#pragma unroll
    for (int r = 0; r < kFRB; ++r) acc[r] = warp_sum_f(acc[r]);
}

__global__ void __launch_bounds__(128) k_odce8_fused_standalone(
    const uint8_t* __restrict__ sec4, const ExpertDesc* __restrict__ desc, int layer_base,
    const int* __restrict__ idx, int top_k, int D, int I,
    const float* __restrict__ act_in, const int8_t* __restrict__ signs_512,
    float* gu, float* __restrict__ ye, int* ctr,
    const uint8_t* const* __restrict__ slab_ptrs, const uint64_t* __restrict__ odce8_lut,
    const int8_t* const* __restrict__ odce8_hot_gu, const int8_t* const* __restrict__ odce8_hot_dn,
    bool hot_p5) {
    __shared__ __align__(16) float sh_g[512];
    __shared__ __align__(16) float sh_u[512];
    __shared__ int s_unit;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, nw = blockDim.x >> 5;
    const int per_unit = nw * kFRB;
    const int rows1 = 2 * I;
    const int u1 = (rows1 + per_unit - 1) / per_unit;
    const int u2 = (D + per_unit - 1) / per_unit;
    const int n1 = top_k * u1, n2 = top_k * u2;
    const size_t gu_hot_stride = hot_p5 ? (static_cast<size_t>(D >> 8) * 160u) : static_cast<size_t>(D);
    const size_t dn_hot_stride = hot_p5 ? (static_cast<size_t>(I >> 8) * 160u) : static_cast<size_t>(I);
    const float inv_sqrt_I = rsqrtf(static_cast<float>(I));
    int cur = -1;

    for (;;) {
        if (tid == 0) s_unit = atomicAdd(&ctr[0], 1);
        __syncthreads();
        const int u = s_unit;
        __syncthreads();
        if (u >= n1 + n2) break;

        if (u < n1) {
            const int p = u / u1;
            const int rbase = ((u % u1) * nw + warp) * kFRB;
            const int e_glob = layer_base + idx[p];
            const ExpertDesc d = desc[e_glob];
            const uint8_t* slab = slab_ptrs ? slab_ptrs[e_glob] : sec4 + d.off;
            if (slab && (d.gu_code == 9 || d.gu_code == 10)) {
                const int8_t* hbase = (odce8_hot_gu && d.gu_code == 9) ? odce8_hot_gu[e_glob] : nullptr;
                float acc[kFRB];
                odce8_dot_rows_f32(d.gu_code, slab + 2 * I, rbase, rows1, D >> 8, act_in, lane, odce8_lut, hbase, gu_hot_stride, hot_p5, acc);
                if (lane == 0) {
#pragma unroll
                    for (int r = 0; r < kFRB; ++r)
                        if (rbase + r < rows1) gu[static_cast<size_t>(p) * rows1 + rbase + r] = acc[r];
                }
            }
            __syncthreads();
            if (tid == 0) {
                __threadfence();
                atomicAdd(&ctr[2 + p], 1);
            }
        } else {
            const int v = u - n1;
            const int p = v / u2;
            const int rbase = ((v % u2) * nw + warp) * kFRB;
            const int e_glob = layer_base + idx[p];
            const ExpertDesc d = desc[e_glob];
            const uint8_t* slab = slab_ptrs ? slab_ptrs[e_glob] : sec4 + d.off;
            if (!slab || (d.dn_code != 9 && d.dn_code != 10)) continue;
            if (cur != p) {
                if (tid == 0) {
                    while (ld_vol_int(&ctr[2 + p]) < u1) {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 700 || defined(STRATA_USE_HIP)
                        __nanosleep(64);
#endif
                    }
                    __threadfence();
                }
                __syncthreads();
                const float* gb = gu + static_cast<size_t>(p) * rows1;
                const float* ub = gb + I;
                for (int i = tid; i < I; i += blockDim.x) {
                    sh_g[i] = fwht32_f(*reinterpret_cast<const volatile float*>(gb + i), lane);
                    sh_u[i] = fwht32_f(*reinterpret_cast<const volatile float*>(ub + i), lane);
                }
                __syncthreads();
                const int half_I = I >> 1;
                int shift = 5;
                for (int step = 32; step < I; step <<= 1, ++shift) {
                    const int mask = step - 1;
                    for (int k = tid; k < half_I; k += blockDim.x) {
                        const int i0 = ((k >> shift) << (shift + 1)) | (k & mask);
                        const int i1 = i0 + step;
                        const float ga = sh_g[i0], gc = sh_g[i1];
                        sh_g[i0] = ga + gc; sh_g[i1] = ga - gc;
                        const float ua = sh_u[i0], uc = sh_u[i1];
                        sh_u[i0] = ua + uc; sh_u[i1] = ua - uc;
                    }
                    __syncthreads();
                }
                for (int i = tid; i < I; i += blockDim.x) {
                    const float sgn = static_cast<float>(signs_512[i]);
                    const float g = sh_g[i] * inv_sqrt_I * sgn;
                    const float uv = sh_u[i] * inv_sqrt_I * sgn;
                    sh_g[i] = fwht32_f(q4_silu(g) * uv * sgn, lane);
                }
                __syncthreads();
                shift = 5;
                for (int step = 32; step < I; step <<= 1, ++shift) {
                    const int mask = step - 1;
                    for (int k = tid; k < half_I; k += blockDim.x) {
                        const int i0 = ((k >> shift) << (shift + 1)) | (k & mask);
                        const int i1 = i0 + step;
                        const float a = sh_g[i0], c = sh_g[i1];
                        sh_g[i0] = a + c; sh_g[i1] = a - c;
                    }
                    __syncthreads();
                }
                for (int i = tid; i < I; i += blockDim.x) sh_g[i] *= inv_sqrt_I;
                __syncthreads();
                cur = p;
            }
            const int8_t* hbase = (odce8_hot_dn && d.dn_code == 9) ? odce8_hot_dn[e_glob] : nullptr;
            float acc[kFRB];
            odce8_dot_rows_f32(d.dn_code, slab + d.dn_off, rbase, D, I >> 8, sh_g, lane, odce8_lut, hbase, dn_hot_stride, hot_p5, acc);
            if (lane == 0) {
#pragma unroll
                for (int r = 0; r < kFRB; ++r)
                    if (rbase + r < D) ye[static_cast<size_t>(p) * D + rbase + r] = acc[r];
            }
        }
    }
    __syncthreads();
    if (tid == 0) {
        __threadfence();
        if (atomicAdd(&ctr[1], 1) == static_cast<int>(gridDim.x) - 1) {
            ctr[0] = 0;
            ctr[1] = 0;
            for (int i = 0; i < top_k; ++i) ctr[2 + i] = 0;
            __threadfence();
        }
    }
}

}  // namespace

bool odce8_moe_fused_ok(int top_k, int D, int I) { return top_k == 8 && I == 512 && D == 2048; }

void odce8_moe_experts_fused(const uint8_t* sec4, const ExpertDesc* desc, int layer_base, const int* idx, int top_k, int D, int I,
                             const float* act_in, const int8_t* signs_512, float* gu, float* ye, int* ctr,
                             const uint8_t* const* slab_ptrs, const int8_t* const* odce8_hot_gu, const int8_t* const* odce8_hot_dn,
                             int odce8_hot_bits, cudaStream_t s) {
    static std::atomic<int> sms[64];
    int dev = 0;
    cudaGetDevice(&dev);
    int n = sms[dev & 63].load();
    if (n == 0) {
        cudaDeviceGetAttribute(&n, cudaDevAttrMultiProcessorCount, dev);
        sms[dev & 63].store(n);
    }
    const int nw = 4, per_unit = nw * kFRB;
    const int units = top_k * ((2 * I + per_unit - 1) / per_unit) + top_k * ((D + per_unit - 1) / per_unit);
    const int blocks = (units < n) ? units : n;  // <= 1 block/CU: 100% concurrent residency, WDDM deadlock-free
    const uint64_t* olut = odce8_2b_lut_dev();
    k_odce8_fused_standalone<<<blocks, 128, 0, s>>>(sec4, desc, layer_base, idx, top_k, D, I, act_in, signs_512, gu, ye, ctr,
                                                    slab_ptrs, olut, odce8_hot_gu, odce8_hot_dn, odce8_hot_bits == 5);
}

}  // namespace strata::q4lite::gpu
