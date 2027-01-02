// src/v2/v2_engine.cu - Generic Dense GQA inference engine, graph capture, CLI & serve for `.strata v2`.
#include "v2_engine.hpp"
#include "strata/spec/suffix_drafter.hpp"

#include <cuda_fp16.h>

#ifdef _WIN32
#include <io.h>
#define V2_DUP _dup
#define V2_DUP2 _dup2
#define V2_FILENO _fileno
#define V2_FDOPEN _fdopen
#else
#include <unistd.h>
#define V2_DUP dup
#define V2_DUP2 dup2
#define V2_FILENO fileno
#define V2_FDOPEN fdopen
#endif

#include <algorithm>
#include <atomic>
#include <cctype>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdarg>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <fstream>
#include <iostream>
#include <memory>
#include <mutex>
#include <numeric>
#include <random>
#include <sstream>
#include <thread>

#include "ling32_kernels.hpp"
#include "q4_odce8_dense.hpp"
#include "q4_odce8_v2.hpp"
#include "strata/artifact/strata_reader.hpp"
#if defined(STRATA_USE_SYCL)
#include "v2_sy_kernels.hpp"
#endif

namespace strata::v2 {
namespace {

constexpr unsigned kFullWarp = 0xFFFFFFFFu;
constexpr int kMaxHeadDim = 256;

struct V2RopeParams {
    double base = 10000.0;
    int scale_kind = 0;  // 0=none, 1=linear, 2=llama3, 3=yarn
    float factor = 1.0f;
    int orig_ctx = 0;
    float low_f = 1.0f;
    float high_f = 4.0f;
    float beta_fast = 32.0f;
    float beta_slow = 1.0f;
};

#if !defined(STRATA_USE_SYCL)
__device__ __forceinline__ double v2_rope_inv_freq(int j, int rope_dim, V2RopeParams rp) {
    const double inv_f = 1.0 / pow(rp.base, static_cast<double>(2 * j) / static_cast<double>(rope_dim));
    if (rp.scale_kind == 1 && rp.factor > 0.0f) {
        return inv_f / static_cast<double>(rp.factor);
    }
    if (rp.scale_kind == 2 && rp.orig_ctx > 0 && rp.factor > 0.0f) {
        constexpr double kTwoPi = 6.28318530717958647692;
        const double wl = kTwoPi / inv_f;
        const double low_wl = static_cast<double>(rp.orig_ctx) / static_cast<double>(rp.low_f);
        const double high_wl = static_cast<double>(rp.orig_ctx) / static_cast<double>(rp.high_f);
        if (wl < high_wl) return inv_f;
        if (wl > low_wl) return inv_f / static_cast<double>(rp.factor);
        const double smooth = (static_cast<double>(rp.orig_ctx) / wl - static_cast<double>(rp.low_f)) /
                              static_cast<double>(rp.high_f - rp.low_f);
        return (1.0 - smooth) * (inv_f / static_cast<double>(rp.factor)) + smooth * inv_f;
    }
    if (rp.scale_kind == 3 && rp.orig_ctx > 0 && rp.factor > 1.0f) {
        constexpr double kTwoPi = 6.28318530717958647692;
        const double log_base = log(rp.base);
        const double low = (static_cast<double>(rope_dim) * log(static_cast<double>(rp.orig_ctx) / (static_cast<double>(rp.beta_fast) * kTwoPi))) / (2.0 * log_base);
        const double high = (static_cast<double>(rope_dim) * log(static_cast<double>(rp.orig_ctx) / (static_cast<double>(rp.beta_slow) * kTwoPi))) / (2.0 * log_base);
        const double denom = (fabs(high - low) < 1e-6) ? 1e-6 : (high - low);
        const double ramp = fmin(1.0, fmax(0.0, (static_cast<double>(j) - low) / denom));
        const double ext_mask = 1.0 - ramp;
        return (inv_f / static_cast<double>(rp.factor)) * (1.0 - ext_mask) + inv_f * ext_mask;
    }
    return inv_f;
}

__device__ __forceinline__ float v2_warp_sum(float v) {
#pragma unroll
    for (int o = 16; o >= 1; o >>= 1) v += __shfl_xor_sync(kFullWarp, v, o);
    return v;
}

__device__ __forceinline__ float v2_warp_max(float v) {
#pragma unroll
    for (int o = 16; o >= 1; o >>= 1) v = fmaxf(v, __shfl_xor_sync(kFullWarp, v, o));
    return v;
}

__device__ __forceinline__ float v2_half_to_f(uint16_t h) {
    return __half2float(__ushort_as_half(h));
}

__device__ __forceinline__ uint16_t v2_f_to_half(float f) {
    return __half_as_ushort(__float2half(f));
}

// ============================================================================
// Utility kernels
// ============================================================================

__global__ void k_v2_embed_f16(const uint16_t* __restrict__ W, int D, const int* __restrict__ ids, float* __restrict__ out) {
    const int tok = blockIdx.x;
    const uint16_t* row = W + static_cast<size_t>(ids[tok]) * D;
    float* dst = out + static_cast<size_t>(tok) * D;
    for (int i = threadIdx.x; i < D; i += blockDim.x) {
        dst[i] = v2_half_to_f(row[i]);
    }
}

__global__ void k_v2_scale_f32(float* __restrict__ x, float s, int n) {
    const int i = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) x[i] *= s;
}

__global__ void k_v2_add_bias_f32(float* __restrict__ y, const float* __restrict__ b, int N, int C) {
    const int idx = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx < N * C) y[idx] += b[idx % C];
}

__global__ void k_v2_add_f32(float* __restrict__ dst, const float* __restrict__ src, int n) {
    const int i = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) dst[i] += src[i];
}

__global__ void k_v2_act_mul_f32(const float* __restrict__ g, const float* __restrict__ u, float* __restrict__ out, int n, int act_type) {
    const int i = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float gv = g[i];
    float a;
    if (act_type == 1) {
        // tanh-approx GeLU (matches PyTorch F.gelu(x, approximate='tanh'))
        a = 0.5f * gv * (1.0f + tanhf(0.7978845608028654f * (gv + 0.044715f * gv * gv * gv)));
    } else {
        a = gv / (1.0f + expf(-gv));
    }
    out[i] = a * u[i];
}

__global__ void k_v2_softcap_f32(float* __restrict__ x, float cap, int n) {
    const int i = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) x[i] = cap * tanhf(x[i] / cap);
}

__global__ void k_v2_scale_softcap_f32(float* __restrict__ x, float scale, float cap, int n) {
    const int i = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) {
        float v = x[i] * scale;
        if (cap > 0.0f) v = cap * tanhf(v / cap);
        x[i] = v;
    }
}

__global__ void __launch_bounds__(256) k_v2_rmsnorm_noweight_f32(float* __restrict__ x, float eps, int D) {
    __shared__ float sm[8];
    const int tok = blockIdx.x;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    float* row = x + static_cast<size_t>(tok) * D;
    float ss = 0.0f;
    for (int i = tid; i < D; i += 256) {
        const float v = row[i];
        ss = fmaf(v, v, ss);
    }
    ss = v2_warp_sum(ss);
    if (lane == 0) sm[warp] = ss;
    __syncthreads();
    if (warp == 0) {
        float v = (lane < 8) ? sm[lane] : 0.0f;
        for (int o = 4; o >= 1; o >>= 1) v += __shfl_xor_sync(kFullWarp, v, o);
        if (lane == 0) sm[0] = rsqrtf(v / static_cast<float>(D) + eps);
    }
    __syncthreads();
    const float inv = sm[0];
    for (int i = tid; i < D; i += 256) row[i] *= inv;
}

__global__ void k_v2_sigmoid_mul_inplace(float* __restrict__ y, const float* __restrict__ gate, int n) {
    const int i = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) y[i] *= 1.0f / (1.0f + expf(-gate[i]));
}

__global__ void k_v2_inc_pos(int* __restrict__ d_pos, int delta) {
    if (threadIdx.x == 0 && blockIdx.x == 0) (*d_pos) += delta;
}

__global__ void __launch_bounds__(256) k_v2_batched_argmax_stage1(
        const float* __restrict__ logits, int vocab, float scale, float cap,
        float* __restrict__ out_val, int* __restrict__ out_idx) {
    __shared__ float sm_val[8];
    __shared__ int sm_idx[8];
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int chunk = blockIdx.x;
    const int tok = blockIdx.y;
    const float* x = logits + static_cast<size_t>(tok) * vocab;
    const int step = gridDim.x * 256;

    float best_v = -3.402823466e+38f;
    int best_i = 0;
    for (int i = chunk * 256 + tid; i < vocab; i += step) {
        float v = x[i] * scale;
        if (cap > 0.0f) v = cap * tanhf(v / cap);
        if (v > best_v || (v == best_v && i < best_i)) {
            best_v = v;
            best_i = i;
        }
    }
#pragma unroll
    for (int o = 16; o >= 1; o >>= 1) {
        const float ov = __shfl_xor_sync(kFullWarp, best_v, o);
        const int oi = __shfl_xor_sync(kFullWarp, best_i, o);
        if (ov > best_v || (ov == best_v && oi < best_i)) {
            best_v = ov;
            best_i = oi;
        }
    }
    if (lane == 0) {
        sm_val[warp] = best_v;
        sm_idx[warp] = best_i;
    }
    __syncthreads();
    if (warp == 0) {
        float v = (lane < 8) ? sm_val[lane] : -3.402823466e+38f;
        int idx = (lane < 8) ? sm_idx[lane] : 0;
#pragma unroll
        for (int o = 4; o >= 1; o >>= 1) {
            const float ov = __shfl_xor_sync(kFullWarp, v, o);
            const int oi = __shfl_xor_sync(kFullWarp, idx, o);
            if (ov > v || (ov == v && oi < idx)) {
                v = ov;
                idx = oi;
            }
        }
        if (lane == 0) {
            const int off = tok * 64 + chunk;
            out_val[off] = v;
            out_idx[off] = idx;
        }
    }
}

__global__ void __launch_bounds__(64) k_v2_batched_argmax_stage2(
        const float* __restrict__ in_val, const int* __restrict__ in_idx,
        int* __restrict__ out_argmax) {
    __shared__ float sm_val[2];
    __shared__ int sm_idx[2];
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int tok = blockIdx.x;
    const int off = tok * 64 + tid;
    float v = in_val[off];
    int idx = in_idx[off];
#pragma unroll
    for (int o = 16; o >= 1; o >>= 1) {
        const float ov = __shfl_xor_sync(kFullWarp, v, o);
        const int oi = __shfl_xor_sync(kFullWarp, idx, o);
        if (ov > v || (ov == v && oi < idx)) {
            v = ov;
            idx = oi;
        }
    }
    if (lane == 0) {
        sm_val[warp] = v;
        sm_idx[warp] = idx;
    }
    __syncthreads();
    if (tid == 0) {
        const bool pick1 = (sm_val[1] > sm_val[0]) || (sm_val[1] == sm_val[0] && sm_idx[1] < sm_idx[0]);
        out_argmax[tok] = pick1 ? sm_idx[1] : sm_idx[0];
    }
}

__global__ void __launch_bounds__(256) k_v2_argmax_f32(const float* __restrict__ x, int n, int* __restrict__ out_idx) {
    __shared__ float sm_val[8];
    __shared__ int sm_idx[8];
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;

    float best_v = -3.402823466e+38f;
    int best_i = 0;
    for (int i = tid; i < n; i += 256) {
        const float v = x[i];
        if (v > best_v || (v == best_v && i < best_i)) {
            best_v = v;
            best_i = i;
        }
    }
#pragma unroll
    for (int o = 16; o >= 1; o >>= 1) {
        const float ov = __shfl_xor_sync(kFullWarp, best_v, o);
        const int oi = __shfl_xor_sync(kFullWarp, best_i, o);
        if (ov > best_v || (ov == best_v && oi < best_i)) {
            best_v = ov;
            best_i = oi;
        }
    }
    if (lane == 0) {
        sm_val[warp] = best_v;
        sm_idx[warp] = best_i;
    }
    __syncthreads();
    if (warp == 0) {
        float v = (lane < 8) ? sm_val[lane] : -3.402823466e+38f;
        int idx = (lane < 8) ? sm_idx[lane] : 0;
#pragma unroll
        for (int o = 4; o >= 1; o >>= 1) {
            const float ov = __shfl_xor_sync(kFullWarp, v, o);
            const int oi = __shfl_xor_sync(kFullWarp, idx, o);
            if (ov > v || (ov == v && oi < idx)) {
                v = ov;
                idx = oi;
            }
        }
        if (lane == 0) *out_idx = idx;
    }
}

// ============================================================================
// KV Cache pack/unpack helpers: fp16 (0), int8 (1), q4_0 (4)
// ============================================================================

__device__ __forceinline__ void v2_kv_write_vec(
        void* cache, uint16_t* scales, int kv_fmt,
        int pos, int kv_cap, int kvh, int nkv, int hd,
        const float* vec, int lane, float* sh_tmp) {
    const int slot = (kv_cap > 0) ? (pos % kv_cap) : pos;
    const size_t row = (static_cast<size_t>(slot) * nkv + kvh);
    if (kv_fmt == 0) {
        uint16_t* dst = static_cast<uint16_t*>(cache) + row * hd;
        for (int i = lane; i < hd; i += 32) dst[i] = v2_f_to_half(vec[i]);
    } else if (kv_fmt == 1) {
        float amax = 0.0f;
        for (int i = lane; i < hd; i += 32) amax = fmaxf(amax, fabsf(vec[i]));
        amax = v2_warp_max(amax);
        const float sc = amax / 127.0f;
        const float inv = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
        if (lane == 0) scales[row] = v2_f_to_half(sc);
        int8_t* dst = static_cast<int8_t*>(cache) + row * hd;
        for (int i = lane; i < hd; i += 32) {
            const int q = max(-127, min(127, __float2int_rn(vec[i] * inv)));
            dst[i] = static_cast<int8_t>(q);
        }
    } else {
        // q4_0: blocks of 32 elements, 18 B per block = [fp16 scale (2 B) | 16 B nibbles (q+8)]
        const int nblk = hd >> 5;
        uint8_t* dst = static_cast<uint8_t*>(cache) + row * nblk * 18;
        for (int b = 0; b < nblk; ++b) {
            const float v = vec[b * 32 + lane];
            const float amax = v2_warp_max(fabsf(v));
            const float sc = amax / 7.0f;
            const float inv = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
            const int q = max(-8, min(7, __float2int_rn(v * inv)));
            sh_tmp[lane] = static_cast<float>(q + 8);
            __syncwarp();
            uint8_t* bp = dst + b * 18;
            if (lane == 0) {
                const uint16_t sh = v2_f_to_half(sc);
                bp[0] = static_cast<uint8_t>(sh & 0xFFu);
                bp[1] = static_cast<uint8_t>(sh >> 8);
            }
            if (lane < 16) {
                const uint8_t lo = static_cast<uint8_t>(sh_tmp[lane * 2]);
                const uint8_t hi = static_cast<uint8_t>(sh_tmp[lane * 2 + 1]);
                bp[2 + lane] = static_cast<uint8_t>((lo & 0x0Fu) | ((hi & 0x0Fu) << 4));
            }
            __syncwarp();
        }
    }
}

__device__ __forceinline__ float v2_kv_read_elem(
        const void* cache, const uint16_t* scales, int kv_fmt,
        int pos, int kv_cap, int kvh, int nkv, int hd, int i) {
    const int slot = (kv_cap > 0) ? (pos % kv_cap) : pos;
    const size_t row = (static_cast<size_t>(slot) * nkv + kvh);
    if (kv_fmt == 0) {
        return v2_half_to_f(static_cast<const uint16_t*>(cache)[row * hd + i]);
    } else if (kv_fmt == 1) {
        const float sc = v2_half_to_f(scales[row]);
        return static_cast<float>(static_cast<const int8_t*>(cache)[row * hd + i]) * sc;
    } else {
        const int nblk = hd >> 5;
        const int b = i >> 5;
        const int j = i & 31;
        const uint8_t* bp = static_cast<const uint8_t*>(cache) + (row * nblk + b) * 18;
        const uint16_t sh = static_cast<uint16_t>(bp[0]) | (static_cast<uint16_t>(bp[1]) << 8);
        const float sc = v2_half_to_f(sh);
        const uint8_t byte = bp[2 + (j >> 1)];
        const int q = ((j & 1) ? (byte >> 4) : (byte & 0x0Fu)) - 8;
        return static_cast<float>(q) * sc;
    }
}

// One warp per (token, head) across nh Q heads + nkv K heads + nkv V heads.
// Applies optional QK-norm, optional HF split-half NEOX RoPE, and writes K/V into cache.
__global__ void __launch_bounds__(32) k_v2_qk_norm_rope_kv_write(
        float* __restrict__ q,
        float* __restrict__ k,
        const float* __restrict__ v,
        const float* __restrict__ q_norm,
        const float* __restrict__ k_norm,
        void* __restrict__ k_cache,
        void* __restrict__ v_cache,
        uint16_t* __restrict__ k_scale,
        uint16_t* __restrict__ v_scale,
        const int* __restrict__ d_pos,
        int kv_cap, int nh, int nkv, int hd, int rope_dim, V2RopeParams rp, float rms_eps,
        int kv_fmt, int do_qk_norm, int do_rope) {
    __shared__ float sh[kMaxHeadDim];
    __shared__ float sh_tmp[32];
    const int tok = blockIdx.x;
    const int hid = blockIdx.y;
    const int lane = threadIdx.x;
    const int pos = (*d_pos) + tok;

    const bool is_q = (hid < nh);
    const bool is_k = (hid >= nh && hid < nh + nkv);
    const bool is_v = (hid >= nh + nkv);

    if (is_v) {
        const int vh = hid - (nh + nkv);
        const float* vp = v + (static_cast<size_t>(tok) * nkv + vh) * hd;
        for (int i = lane; i < hd; i += 32) sh[i] = vp[i];
        __syncwarp();
        v2_kv_write_vec(v_cache, v_scale, kv_fmt, pos, kv_cap, vh, nkv, hd, sh, lane, sh_tmp);
        return;
    }

    float* ptr = is_q
        ? (q + (static_cast<size_t>(tok) * nh + hid) * hd)
        : (k + (static_cast<size_t>(tok) * nkv + (hid - nh)) * hd);
    const float* norm_w = is_q ? q_norm : k_norm;

    for (int i = lane; i < hd; i += 32) sh[i] = ptr[i];
    __syncwarp();

    if (do_qk_norm && norm_w != nullptr) {
        float ss = 0.0f;
        for (int i = lane; i < hd; i += 32) ss += sh[i] * sh[i];
        ss = v2_warp_sum(ss);
        const float inv = rsqrtf(ss / static_cast<float>(hd) + rms_eps);
        for (int i = lane; i < hd; i += 32) sh[i] = sh[i] * inv * norm_w[i];
        __syncwarp();
    }

    if (do_rope && rope_dim > 0) {
        const int half = rope_dim >> 1;
        for (int j = lane; j < half; j += 32) {
            const double inv_freq = v2_rope_inv_freq(j, rope_dim, rp);
            const float angle = static_cast<float>(static_cast<double>(pos) * inv_freq);
            float s_val, c_val;
            sincosf(angle, &s_val, &c_val);
            const float x0 = sh[j];
            const float x1 = sh[j + half];
            sh[j]        = x0 * c_val - x1 * s_val;
            sh[j + half] = x1 * c_val + x0 * s_val;
        }
        __syncwarp();
    }

    if (is_q) {
        for (int i = lane; i < hd; i += 32) ptr[i] = sh[i];
    } else if (is_k) {
        const int kh = hid - nh;
        for (int i = lane; i < hd; i += 32) ptr[i] = sh[i];
        v2_kv_write_vec(k_cache, k_scale, kv_fmt, pos, kv_cap, kh, nkv, hd, sh, lane, sh_tmp);
    }
}

// ============================================================================
// GQA Flash-Attention: Decode (N==1, 8 warps split KV) & Prefill (1 warp/q)
// ============================================================================

template <int KV_FMT>
__global__ void __launch_bounds__(256) k_v2_gqa_decode_t(
        const float* __restrict__ q,
        const void* __restrict__ k_cache,
        const void* __restrict__ v_cache,
        const uint16_t* __restrict__ k_scale,
        const uint16_t* __restrict__ v_scale,
        float* __restrict__ out,
        const int* __restrict__ d_pos,
        int kv_cap, int nh, int nkv, int hd, float attn_scale, float softcap, int sw) {
    // 8 warps collaborate on one query head h
    __shared__ float sm_m[8];
    __shared__ float sm_l[8];
    __shared__ float sm_o[8 * kMaxHeadDim];

    const int h = blockIdx.x;
    const int kvh = h / (nh / nkv);
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int pos = *d_pos;
    const int kv_len = pos + 1;
    const int kv_start = (sw > 0 && kv_len > sw) ? (kv_len - sw) : 0;

    const float* qp = q + static_cast<size_t>(h) * hd;

    float m = -3.402823466e+38f;
    float l = 0.0f;

    const int t0 = kv_start + warp;
    int slot = (kv_cap > 0) ? (t0 % kv_cap) : t0;
    const size_t row_stride = static_cast<size_t>(nkv);

    if constexpr (KV_FMT == 0 || KV_FMT == 1) {
        if ((hd & 127) == 0 && hd <= kMaxHeadDim) {
            // Fast vectorized path: 128 or 256 head_dim -> 4 contiguous elements per lane (zero sm_q, zero modulo in loop)
            const int chunks = hd >> 7;  // 1 for hd=128, 2 for hd=256
            float4 qv[2];
            float4 ov[2];
#pragma unroll
            for (int c = 0; c < 2; ++c) {
                qv[c] = (c < chunks) ? reinterpret_cast<const float4*>(qp)[c * 32 + lane] : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                ov[c] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            }
            for (int t = t0; t < kv_len; t += 8) {
                const size_t row = static_cast<size_t>(slot) * row_stride + kvh;
                float dot = 0.0f;
                if constexpr (KV_FMT == 0) {
                    const uint2* kp = reinterpret_cast<const uint2*>(static_cast<const uint16_t*>(k_cache) + row * hd);
#pragma unroll
                    for (int c = 0; c < 2; ++c) {
                        if (c >= chunks) break;
                        const uint2 raw = kp[c * 32 + lane];
                        const float2 k0 = __half22float2(*reinterpret_cast<const __half2*>(&raw.x));
                        const float2 k1 = __half22float2(*reinterpret_cast<const __half2*>(&raw.y));
                        dot = fmaf(qv[c].x, k0.x, fmaf(qv[c].y, k0.y, fmaf(qv[c].z, k1.x, fmaf(qv[c].w, k1.y, dot))));
                    }
                } else {
                    const uint32_t* kp = reinterpret_cast<const uint32_t*>(static_cast<const int8_t*>(k_cache) + row * hd);
                    const float ksc = v2_half_to_f(k_scale[row]);
#pragma unroll
                    for (int c = 0; c < 2; ++c) {
                        if (c >= chunks) break;
                        const uint32_t raw = kp[c * 32 + lane];
                        const float d0 = static_cast<float>(static_cast<int8_t>(raw & 0xFFu));
                        const float d1 = static_cast<float>(static_cast<int8_t>((raw >> 8) & 0xFFu));
                        const float d2 = static_cast<float>(static_cast<int8_t>((raw >> 16) & 0xFFu));
                        const float d3 = static_cast<float>(static_cast<int8_t>(raw >> 24));
                        dot = fmaf(qv[c].x, d0, fmaf(qv[c].y, d1, fmaf(qv[c].z, d2, fmaf(qv[c].w, d3, dot))));
                    }
                    dot *= ksc;
                }
                float score = v2_warp_sum(dot) * attn_scale;
                if (softcap > 0.0f) score = softcap * tanhf(score / softcap);
                const float m_new = fmaxf(m, score);
                const float alpha = (l > 0.0f) ? expf(m - m_new) : 0.0f;
                const float p = expf(score - m_new);
                l = l * alpha + p;
                m = m_new;
                if constexpr (KV_FMT == 0) {
                    const uint2* vp = reinterpret_cast<const uint2*>(static_cast<const uint16_t*>(v_cache) + row * hd);
#pragma unroll
                    for (int c = 0; c < 2; ++c) {
                        if (c >= chunks) break;
                        const uint2 raw = vp[c * 32 + lane];
                        const float2 v0 = __half22float2(*reinterpret_cast<const __half2*>(&raw.x));
                        const float2 v1 = __half22float2(*reinterpret_cast<const __half2*>(&raw.y));
                        ov[c].x = fmaf(p, v0.x, ov[c].x * alpha);
                        ov[c].y = fmaf(p, v0.y, ov[c].y * alpha);
                        ov[c].z = fmaf(p, v1.x, ov[c].z * alpha);
                        ov[c].w = fmaf(p, v1.y, ov[c].w * alpha);
                    }
                } else {
                    const uint32_t* vp = reinterpret_cast<const uint32_t*>(static_cast<const int8_t*>(v_cache) + row * hd);
                    const float pv = p * v2_half_to_f(v_scale[row]);
#pragma unroll
                    for (int c = 0; c < 2; ++c) {
                        if (c >= chunks) break;
                        const uint32_t raw = vp[c * 32 + lane];
                        ov[c].x = fmaf(pv, static_cast<float>(static_cast<int8_t>(raw & 0xFFu)), ov[c].x * alpha);
                        ov[c].y = fmaf(pv, static_cast<float>(static_cast<int8_t>((raw >> 8) & 0xFFu)), ov[c].y * alpha);
                        ov[c].z = fmaf(pv, static_cast<float>(static_cast<int8_t>((raw >> 16) & 0xFFu)), ov[c].z * alpha);
                        ov[c].w = fmaf(pv, static_cast<float>(static_cast<int8_t>(raw >> 24)), ov[c].w * alpha);
                    }
                }
                slot += 8;
                if (kv_cap > 0 && slot >= kv_cap) slot -= kv_cap;
            }
            if (lane == 0) {
                sm_m[warp] = m;
                sm_l[warp] = l;
            }
#pragma unroll
            for (int c = 0; c < 2; ++c) {
                if (c >= chunks) break;
                float* dst = sm_o + warp * kMaxHeadDim + c * 128 + lane * 4;
                *reinterpret_cast<float4*>(dst) = ov[c];
            }
            __syncthreads();
            float gm = -3.402823466e+38f;
            for (int w = 0; w < 8; ++w) {
                if (sm_l[w] > 0.0f) gm = fmaxf(gm, sm_m[w]);
            }
            float gl = 0.0f;
            float w_sc[8];
            for (int w = 0; w < 8; ++w) {
                w_sc[w] = (sm_l[w] > 0.0f) ? expf(sm_m[w] - gm) : 0.0f;
                gl += sm_l[w] * w_sc[w];
            }
            const float inv_l = (gl > 0.0f) ? (1.0f / gl) : 0.0f;
            float* op = out + static_cast<size_t>(h) * hd;
            for (int i = tid; i < hd; i += 256) {
                float acc = 0.0f;
                for (int w = 0; w < 8; ++w) {
                    if (w_sc[w] > 0.0f) acc = fmaf(sm_o[w * kMaxHeadDim + i], w_sc[w], acc);
                }
                op[i] = acc * inv_l;
            }
            return;
        }
    }

    // General fallback (arbitrary head_dim or q4_0), still with hoisted slot (zero modulo inside loop)
    __shared__ float sm_q[kMaxHeadDim];
    for (int i = tid; i < hd; i += 256) sm_q[i] = qp[i];
    __syncthreads();

    float o[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) o[j] = 0.0f;

    const int elems = (hd + 31) >> 5;
    for (int t = t0; t < kv_len; t += 8) {
        float dot = 0.0f;
        for (int j = 0; j < elems; ++j) {
            const int i = j * 32 + lane;
            if (i < hd) dot = fmaf(sm_q[i], v2_kv_read_elem(k_cache, k_scale, KV_FMT, slot, 0, kvh, nkv, hd, i), dot);
        }
        float score = v2_warp_sum(dot) * attn_scale;
        if (softcap > 0.0f) score = softcap * tanhf(score / softcap);
        const float m_new = fmaxf(m, score);
        const float alpha = (l > 0.0f) ? expf(m - m_new) : 0.0f;
        const float p = expf(score - m_new);
        l = l * alpha + p;
        m = m_new;
        for (int j = 0; j < elems; ++j) {
            const int i = j * 32 + lane;
            if (i < hd) o[j] = fmaf(p, v2_kv_read_elem(v_cache, v_scale, KV_FMT, slot, 0, kvh, nkv, hd, i), o[j] * alpha);
        }
        slot += 8;
        if (kv_cap > 0 && slot >= kv_cap) slot -= kv_cap;
    }

    if (lane == 0) {
        sm_m[warp] = m;
        sm_l[warp] = l;
    }
    for (int j = 0; j < elems; ++j) {
        const int i = j * 32 + lane;
        if (i < hd) sm_o[warp * kMaxHeadDim + i] = o[j];
    }
    __syncthreads();

    float gm = -3.402823466e+38f;
    for (int w = 0; w < 8; ++w) {
        if (sm_l[w] > 0.0f) gm = fmaxf(gm, sm_m[w]);
    }
    float gl = 0.0f;
    float w_sc[8];
    for (int w = 0; w < 8; ++w) {
        w_sc[w] = (sm_l[w] > 0.0f) ? expf(sm_m[w] - gm) : 0.0f;
        gl += sm_l[w] * w_sc[w];
    }
    const float inv_l = (gl > 0.0f) ? (1.0f / gl) : 0.0f;
    float* op = out + static_cast<size_t>(h) * hd;
    for (int i = tid; i < hd; i += 256) {
        float acc = 0.0f;
        for (int w = 0; w < 8; ++w) {
            if (w_sc[w] > 0.0f) acc = fmaf(sm_o[w * kMaxHeadDim + i], w_sc[w], acc);
        }
        op[i] = acc * inv_l;
    }
}

// High-GQA BK=16 tiled shared-KV prefill for hd==128 (16 KiB LDS, 16x fewer __syncthreads() barriers!).
__global__ void __launch_bounds__(256) k_v2_gqa_prefill_shared_kv_bk16(
        const float* __restrict__ q,
        const void* __restrict__ k_cache,
        const void* __restrict__ v_cache,
        const uint16_t* __restrict__ k_scale,
        const uint16_t* __restrict__ v_scale,
        float* __restrict__ out,
        const int* __restrict__ d_pos,
        int kv_cap, int nh, int nkv, float attn_scale, float softcap, int sw, int kv_fmt) {
    __shared__ float sm_k[16][128];
    __shared__ float sm_v[16][128];

    const int tok = static_cast<int>(blockIdx.x);
    const int kvh = static_cast<int>(blockIdx.y);
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int G = nh / nkv;

    const int pos = (*d_pos) + tok;
    const int kv_len = pos + 1;
    const int kv_start = (sw > 0 && kv_len > sw) ? (kv_len - sw) : 0;

    if (G > 8 && G <= 16) {
        // Fast path for G in (8, 16] (e.g., Muse 1.5 G=16): 2 query heads per warp, KV read ONCE!
        const int g_a = warp;
        const int g_b = warp + 8;
        const bool act_b = (g_b < G);
        const int h_a = kvh * G + g_a;
        const int h_b = kvh * G + g_b;
        float q_a[4], q_b[4], o_a[4], o_b[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int i = j * 32 + lane;
            q_a[j] = q[(static_cast<size_t>(tok) * nh + h_a) * 128 + i];
            q_b[j] = act_b ? q[(static_cast<size_t>(tok) * nh + h_b) * 128 + i] : 0.0f;
            o_a[j] = 0.0f;
            o_b[j] = 0.0f;
        }
        float m_a = -3.402823466e+38f, l_a = 0.0f;
        float m_b = -3.402823466e+38f, l_b = 0.0f;

        for (int t0 = kv_start; t0 < kv_len; t0 += 16) {
            const int tile_n = min(16, kv_len - t0);
            for (int dt = warp; dt < tile_n; dt += 8) {
                const int t = t0 + dt;
                const int slot = (kv_cap > 0) ? (t % kv_cap) : t;
                const size_t row = static_cast<size_t>(slot) * nkv + kvh;
                if (kv_fmt == 0) {
                    const uint2* kp = reinterpret_cast<const uint2*>(static_cast<const uint16_t*>(k_cache) + row * 128);
                    const uint2* vp = reinterpret_cast<const uint2*>(static_cast<const uint16_t*>(v_cache) + row * 128);
                    const uint2 rk = kp[lane];
                    const float2 k0 = __half22float2(*reinterpret_cast<const __half2*>(&rk.x));
                    const float2 k1 = __half22float2(*reinterpret_cast<const __half2*>(&rk.y));
                    *reinterpret_cast<float4*>(sm_k[dt] + lane * 4) = make_float4(k0.x, k0.y, k1.x, k1.y);
                    const uint2 rv = vp[lane];
                    const float2 v0 = __half22float2(*reinterpret_cast<const __half2*>(&rv.x));
                    const float2 v1 = __half22float2(*reinterpret_cast<const __half2*>(&rv.y));
                    *reinterpret_cast<float4*>(sm_v[dt] + lane * 4) = make_float4(v0.x, v0.y, v1.x, v1.y);
                } else {
                    const float ksc = v2_half_to_f(k_scale[row]);
                    const float vsc = v2_half_to_f(v_scale[row]);
                    const uint32_t* kp = reinterpret_cast<const uint32_t*>(static_cast<const int8_t*>(k_cache) + row * 128);
                    const uint32_t* vp = reinterpret_cast<const uint32_t*>(static_cast<const int8_t*>(v_cache) + row * 128);
                    const uint32_t rk = kp[lane];
                    *reinterpret_cast<float4*>(sm_k[dt] + lane * 4) = make_float4(
                        static_cast<float>(static_cast<int8_t>(rk & 0xFFu)) * ksc,
                        static_cast<float>(static_cast<int8_t>((rk >> 8) & 0xFFu)) * ksc,
                        static_cast<float>(static_cast<int8_t>((rk >> 16) & 0xFFu)) * ksc,
                        static_cast<float>(static_cast<int8_t>(rk >> 24)) * ksc);
                    const uint32_t rv = vp[lane];
                    *reinterpret_cast<float4*>(sm_v[dt] + lane * 4) = make_float4(
                        static_cast<float>(static_cast<int8_t>(rv & 0xFFu)) * vsc,
                        static_cast<float>(static_cast<int8_t>((rv >> 8) & 0xFFu)) * vsc,
                        static_cast<float>(static_cast<int8_t>((rv >> 16) & 0xFFu)) * vsc,
                        static_cast<float>(static_cast<int8_t>(rv >> 24)) * vsc);
                }
            }
            __syncthreads();
            for (int dt = 0; dt < tile_n; ++dt) {
                const float* sk = sm_k[dt];
                const float* sv = sm_v[dt];
                float skv[4];
                float dot_a = 0.0f, dot_b = 0.0f;
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    skv[j] = sk[j * 32 + lane];
                    dot_a = fmaf(q_a[j], skv[j], dot_a);
                    dot_b = fmaf(q_b[j], skv[j], dot_b);
                }
                float sc_a = v2_warp_sum(dot_a) * attn_scale;
                if (softcap > 0.0f) sc_a = softcap * tanhf(sc_a / softcap);
                const float ma_new = fmaxf(m_a, sc_a);
                const float aa = (l_a > 0.0f) ? expf(m_a - ma_new) : 0.0f;
                const float pa = expf(sc_a - ma_new);
                l_a = l_a * aa + pa;
                m_a = ma_new;

                float ab = 0.0f, pb = 0.0f;
                if (act_b) {
                    float sc_b = v2_warp_sum(dot_b) * attn_scale;
                    if (softcap > 0.0f) sc_b = softcap * tanhf(sc_b / softcap);
                    const float mb_new = fmaxf(m_b, sc_b);
                    ab = (l_b > 0.0f) ? expf(m_b - mb_new) : 0.0f;
                    pb = expf(sc_b - mb_new);
                    l_b = l_b * ab + pb;
                    m_b = mb_new;
                }
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const float svv = sv[j * 32 + lane];
                    o_a[j] = fmaf(pa, svv, o_a[j] * aa);
                    if (act_b) o_b[j] = fmaf(pb, svv, o_b[j] * ab);
                }
            }
            __syncthreads();
        }
        const float inv_la = (l_a > 0.0f) ? (1.0f / l_a) : 0.0f;
        float* op_a = out + (static_cast<size_t>(tok) * nh + h_a) * 128;
#pragma unroll
        for (int j = 0; j < 4; ++j) op_a[j * 32 + lane] = o_a[j] * inv_la;
        if (act_b) {
            const float inv_lb = (l_b > 0.0f) ? (1.0f / l_b) : 0.0f;
            float* op_b = out + (static_cast<size_t>(tok) * nh + h_b) * 128;
#pragma unroll
            for (int j = 0; j < 4; ++j) op_b[j * 32 + lane] = o_b[j] * inv_lb;
        }
        return;
    }

    for (int g0 = 0; g0 < G; g0 += 8) {
        const int g = g0 + warp;
        const bool active = (g < G);
        const int h = kvh * G + g;
        float qreg[4];
        float o[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int i = j * 32 + lane;
            qreg[j] = active ? q[(static_cast<size_t>(tok) * nh + h) * 128 + i] : 0.0f;
            o[j] = 0.0f;
        }
        float m = -3.402823466e+38f;
        float l = 0.0f;

        for (int t0 = kv_start; t0 < kv_len; t0 += 16) {
            const int tile_n = min(16, kv_len - t0);
            // All 8 warps cooperatively load up to 16 KV rows (coalesced 128-dim per warp)
            for (int dt = warp; dt < tile_n; dt += 8) {
                const int t = t0 + dt;
                const int slot = (kv_cap > 0) ? (t % kv_cap) : t;
                const size_t row = static_cast<size_t>(slot) * nkv + kvh;
                if (kv_fmt == 0) {
                    const uint2* kp = reinterpret_cast<const uint2*>(static_cast<const uint16_t*>(k_cache) + row * 128);
                    const uint2* vp = reinterpret_cast<const uint2*>(static_cast<const uint16_t*>(v_cache) + row * 128);
                    const uint2 rk = kp[lane];
                    const float2 k0 = __half22float2(*reinterpret_cast<const __half2*>(&rk.x));
                    const float2 k1 = __half22float2(*reinterpret_cast<const __half2*>(&rk.y));
                    *reinterpret_cast<float4*>(sm_k[dt] + lane * 4) = make_float4(k0.x, k0.y, k1.x, k1.y);
                    const uint2 rv = vp[lane];
                    const float2 v0 = __half22float2(*reinterpret_cast<const __half2*>(&rv.x));
                    const float2 v1 = __half22float2(*reinterpret_cast<const __half2*>(&rv.y));
                    *reinterpret_cast<float4*>(sm_v[dt] + lane * 4) = make_float4(v0.x, v0.y, v1.x, v1.y);
                } else {
                    const float ksc = v2_half_to_f(k_scale[row]);
                    const float vsc = v2_half_to_f(v_scale[row]);
                    const uint32_t* kp = reinterpret_cast<const uint32_t*>(static_cast<const int8_t*>(k_cache) + row * 128);
                    const uint32_t* vp = reinterpret_cast<const uint32_t*>(static_cast<const int8_t*>(v_cache) + row * 128);
                    const uint32_t rk = kp[lane];
                    *reinterpret_cast<float4*>(sm_k[dt] + lane * 4) = make_float4(
                        static_cast<float>(static_cast<int8_t>(rk & 0xFFu)) * ksc,
                        static_cast<float>(static_cast<int8_t>((rk >> 8) & 0xFFu)) * ksc,
                        static_cast<float>(static_cast<int8_t>((rk >> 16) & 0xFFu)) * ksc,
                        static_cast<float>(static_cast<int8_t>(rk >> 24)) * ksc);
                    const uint32_t rv = vp[lane];
                    *reinterpret_cast<float4*>(sm_v[dt] + lane * 4) = make_float4(
                        static_cast<float>(static_cast<int8_t>(rv & 0xFFu)) * vsc,
                        static_cast<float>(static_cast<int8_t>((rv >> 8) & 0xFFu)) * vsc,
                        static_cast<float>(static_cast<int8_t>((rv >> 16) & 0xFFu)) * vsc,
                        static_cast<float>(static_cast<int8_t>(rv >> 24)) * vsc);
                }
            }
            __syncthreads();
            if (active) {
                for (int dt = 0; dt < tile_n; ++dt) {
                    const float* sk = sm_k[dt];
                    const float* sv = sm_v[dt];
                    float dot = 0.0f;
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        dot = fmaf(qreg[j], sk[j * 32 + lane], dot);
                    }
                    float score = v2_warp_sum(dot) * attn_scale;
                    if (softcap > 0.0f) score = softcap * tanhf(score / softcap);
                    const float m_new = fmaxf(m, score);
                    const float alpha = (l > 0.0f) ? expf(m - m_new) : 0.0f;
                    const float p = expf(score - m_new);
                    l = l * alpha + p;
                    m = m_new;
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        o[j] = fmaf(p, sv[j * 32 + lane], o[j] * alpha);
                    }
                }
            }
            __syncthreads();
        }
        if (active) {
            const float inv_l = (l > 0.0f) ? (1.0f / l) : 0.0f;
            float* op = out + (static_cast<size_t>(tok) * nh + h) * 128;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                op[j * 32 + lane] = o[j] * inv_l;
            }
        }
    }
}

// High-GQA shared-KV prefill (1 block per (tok, kvh), 8 warps loop over G query heads reading K/V ONCE into LDS).
__global__ void __launch_bounds__(256) k_v2_gqa_prefill_shared_kv(
        const float* __restrict__ q,
        const void* __restrict__ k_cache,
        const void* __restrict__ v_cache,
        const uint16_t* __restrict__ k_scale,
        const uint16_t* __restrict__ v_scale,
        float* __restrict__ out,
        const int* __restrict__ d_pos,
        int kv_cap, int nh, int nkv, int hd, float attn_scale, float softcap, int sw, int kv_fmt) {
    __shared__ float sm_k[kMaxHeadDim];
    __shared__ float sm_v[kMaxHeadDim];

    const int tok = static_cast<int>(blockIdx.x);
    const int kvh = static_cast<int>(blockIdx.y);
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int G = nh / nkv;
    const int elems = (hd + 31) >> 5;

    const int pos = (*d_pos) + tok;
    const int kv_len = pos + 1;
    const int kv_start = (sw > 0 && kv_len > sw) ? (kv_len - sw) : 0;

    for (int g0 = 0; g0 < G; g0 += 8) {
        const int g = g0 + warp;
        const bool active = (g < G);
        const int h = kvh * G + g;
        float qreg[8];
        float o[8];
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int i = j * 32 + lane;
            qreg[j] = (active && j < elems && i < hd) ? q[(static_cast<size_t>(tok) * nh + h) * hd + i] : 0.0f;
            o[j] = 0.0f;
        }
        float m = -3.402823466e+38f;
        float l = 0.0f;
        int slot = (kv_cap > 0) ? (kv_start % kv_cap) : kv_start;
        for (int t = kv_start; t < kv_len; ++t) {
            if ((kv_fmt == 0 || kv_fmt == 1) && (hd & 127) == 0) {
                const size_t row = static_cast<size_t>(slot) * nkv + kvh;
                const int chunks = hd >> 7;
                if (tid < 32) {
                    if (kv_fmt == 0) {
                        const uint2* kp = reinterpret_cast<const uint2*>(static_cast<const uint16_t*>(k_cache) + row * hd);
                        const uint2* vp = reinterpret_cast<const uint2*>(static_cast<const uint16_t*>(v_cache) + row * hd);
                        for (int c = 0; c < chunks; ++c) {
                            const uint2 rk = kp[c * 32 + tid];
                            const float2 k0 = __half22float2(*reinterpret_cast<const __half2*>(&rk.x));
                            const float2 k1 = __half22float2(*reinterpret_cast<const __half2*>(&rk.y));
                            *reinterpret_cast<float4*>(sm_k + c * 128 + tid * 4) = make_float4(k0.x, k0.y, k1.x, k1.y);
                            const uint2 rv = vp[c * 32 + tid];
                            const float2 v0 = __half22float2(*reinterpret_cast<const __half2*>(&rv.x));
                            const float2 v1 = __half22float2(*reinterpret_cast<const __half2*>(&rv.y));
                            *reinterpret_cast<float4*>(sm_v + c * 128 + tid * 4) = make_float4(v0.x, v0.y, v1.x, v1.y);
                        }
                    } else {
                        const float ksc = v2_half_to_f(k_scale[row]);
                        const float vsc = v2_half_to_f(v_scale[row]);
                        const uint32_t* kp = reinterpret_cast<const uint32_t*>(static_cast<const int8_t*>(k_cache) + row * hd);
                        const uint32_t* vp = reinterpret_cast<const uint32_t*>(static_cast<const int8_t*>(v_cache) + row * hd);
                        for (int c = 0; c < chunks; ++c) {
                            const uint32_t rk = kp[c * 32 + tid];
                            *reinterpret_cast<float4*>(sm_k + c * 128 + tid * 4) = make_float4(
                                static_cast<float>(static_cast<int8_t>(rk & 0xFFu)) * ksc,
                                static_cast<float>(static_cast<int8_t>((rk >> 8) & 0xFFu)) * ksc,
                                static_cast<float>(static_cast<int8_t>((rk >> 16) & 0xFFu)) * ksc,
                                static_cast<float>(static_cast<int8_t>(rk >> 24)) * ksc);
                            const uint32_t rv = vp[c * 32 + tid];
                            *reinterpret_cast<float4*>(sm_v + c * 128 + tid * 4) = make_float4(
                                static_cast<float>(static_cast<int8_t>(rv & 0xFFu)) * vsc,
                                static_cast<float>(static_cast<int8_t>((rv >> 8) & 0xFFu)) * vsc,
                                static_cast<float>(static_cast<int8_t>((rv >> 16) & 0xFFu)) * vsc,
                                static_cast<float>(static_cast<int8_t>(rv >> 24)) * vsc);
                        }
                    }
                }
            } else {
                for (int i = tid; i < hd; i += 256) {
                    sm_k[i] = v2_kv_read_elem(k_cache, k_scale, kv_fmt, slot, 0, kvh, nkv, hd, i);
                    sm_v[i] = v2_kv_read_elem(v_cache, v_scale, kv_fmt, slot, 0, kvh, nkv, hd, i);
                }
            }
            __syncthreads();
            if (active) {
                float dot = 0.0f;
                for (int j = 0; j < elems; ++j) {
                    const int i = j * 32 + lane;
                    if (i < hd) dot = fmaf(qreg[j], sm_k[i], dot);
                }
                float score = v2_warp_sum(dot) * attn_scale;
                if (softcap > 0.0f) score = softcap * tanhf(score / softcap);
                const float m_new = fmaxf(m, score);
                const float alpha = (l > 0.0f) ? expf(m - m_new) : 0.0f;
                const float p = expf(score - m_new);
                l = l * alpha + p;
                m = m_new;
                for (int j = 0; j < elems; ++j) {
                    const int i = j * 32 + lane;
                    if (i < hd) o[j] = fmaf(p, sm_v[i], o[j] * alpha);
                }
            }
            __syncthreads();
            if (kv_cap > 0 && ++slot == kv_cap) slot = 0;
        }
        if (active) {
            const float inv_l = (l > 0.0f) ? (1.0f / l) : 0.0f;
            float* op = out + (static_cast<size_t>(tok) * nh + h) * hd;
            for (int j = 0; j < elems; ++j) {
                const int i = j * 32 + lane;
                if (i < hd) op[i] = o[j] * inv_l;
            }
        }
    }
}

__global__ void __launch_bounds__(128) k_v2_gqa_prefill(
        const float* __restrict__ q,
        const void* __restrict__ k_cache,
        const void* __restrict__ v_cache,
        const uint16_t* __restrict__ k_scale,
        const uint16_t* __restrict__ v_scale,
        float* __restrict__ out,
        const int* __restrict__ d_pos,
        int kv_cap, int N, int nh, int nkv, int hd, float attn_scale, float softcap, int sw, int kv_fmt) {
    // 4 warps per block, 1 warp per (token, head)
    const int wid = static_cast<int>(blockIdx.x) * 4 + (threadIdx.x >> 5);
    const int total = N * nh;
    if (wid >= total) return;
    const int lane = threadIdx.x & 31;
    const int tok = wid / nh;
    const int h = wid - tok * nh;
    const int kvh = h / (nh / nkv);
    const int pos = (*d_pos) + tok;
    const int kv_len = pos + 1;
    const int kv_start = (sw > 0 && kv_len > sw) ? (kv_len - sw) : 0;

    const int elems = (hd + 31) >> 5;
    const float* qp = q + (static_cast<size_t>(tok) * nh + h) * hd;
    float qreg[8];
    float o[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const int i = j * 32 + lane;
        qreg[j] = (j < elems && i < hd) ? qp[i] : 0.0f;
        o[j] = 0.0f;
    }

    float m = -3.402823466e+38f;
    float l = 0.0f;
    int slot = (kv_cap > 0) ? (kv_start % kv_cap) : kv_start;
    for (int t = kv_start; t < kv_len; ++t) {
        float dot = 0.0f;
        for (int j = 0; j < elems; ++j) {
            const int i = j * 32 + lane;
            if (i < hd) dot = fmaf(qreg[j], v2_kv_read_elem(k_cache, k_scale, kv_fmt, slot, 0, kvh, nkv, hd, i), dot);
        }
        float score = v2_warp_sum(dot) * attn_scale;
        if (softcap > 0.0f) score = softcap * tanhf(score / softcap);
        const float m_new = fmaxf(m, score);
        const float alpha = (l > 0.0f) ? expf(m - m_new) : 0.0f;
        const float p = expf(score - m_new);
        l = l * alpha + p;
        m = m_new;
        for (int j = 0; j < elems; ++j) {
            const int i = j * 32 + lane;
            if (i < hd) o[j] = fmaf(p, v2_kv_read_elem(v_cache, v_scale, kv_fmt, slot, 0, kvh, nkv, hd, i), o[j] * alpha);
        }
        if (kv_cap > 0 && ++slot == kv_cap) slot = 0;
    }

    const float inv_l = (l > 0.0f) ? (1.0f / l) : 0.0f;
    float* op = out + (static_cast<size_t>(tok) * nh + h) * hd;
    for (int j = 0; j < elems; ++j) {
        const int i = j * 32 + lane;
        if (i < hd) op[i] = o[j] * inv_l;
    }
}
#endif

void launch_v2_gqa_step(
        float* q, float* k, float* v,
        const float* q_norm, const float* k_norm,
        void* k_cache, void* v_cache, uint16_t* k_scale, uint16_t* v_scale,
        float* attn_out,
        const int* d_pos, int kv_cap, int n,
        int nh, int nkv, int hd, int rope_dim, V2RopeParams rp, float rms_eps,
        float attn_scale, float softcap, int sw, int kv_fmt,
        bool do_qk_norm, bool do_rope, cudaStream_t s) {
#if defined(STRATA_USE_SYCL)
    syk::gqa_step(q, k, v, q_norm, k_norm, k_cache, v_cache, k_scale, v_scale, attn_out,
                  d_pos, kv_cap, n, nh, nkv, hd, rope_dim,
                  rp.base, rp.scale_kind, rp.factor, rp.orig_ctx,
                  rp.low_f, rp.high_f, rp.beta_fast, rp.beta_slow,
                  rms_eps, attn_scale, softcap, sw, kv_fmt, do_qk_norm, do_rope, s);
#else
    const dim3 wgrid(static_cast<unsigned>(n), static_cast<unsigned>(nh + 2 * nkv), 1u);
    k_v2_qk_norm_rope_kv_write<<<wgrid, 32, 0, s>>>(
        q, k, v, q_norm, k_norm, k_cache, v_cache, k_scale, v_scale, d_pos,
        kv_cap, nh, nkv, hd, rope_dim, rp, rms_eps, kv_fmt, do_qk_norm ? 1 : 0, do_rope ? 1 : 0);
    if (n == 1) {
        if (kv_fmt == 0) {
            k_v2_gqa_decode_t<0><<<static_cast<unsigned>(nh), 256, 0, s>>>(
                q, k_cache, v_cache, k_scale, v_scale, attn_out, d_pos,
                kv_cap, nh, nkv, hd, attn_scale, softcap, sw);
        } else if (kv_fmt == 1) {
            k_v2_gqa_decode_t<1><<<static_cast<unsigned>(nh), 256, 0, s>>>(
                q, k_cache, v_cache, k_scale, v_scale, attn_out, d_pos,
                kv_cap, nh, nkv, hd, attn_scale, softcap, sw);
        } else {
            k_v2_gqa_decode_t<4><<<static_cast<unsigned>(nh), 256, 0, s>>>(
                q, k_cache, v_cache, k_scale, v_scale, attn_out, d_pos,
                kv_cap, nh, nkv, hd, attn_scale, softcap, sw);
        }
    } else if ((nh / nkv) >= 4 && hd == 128 && (kv_fmt == 0 || kv_fmt == 1)) {
        const dim3 pgrid(static_cast<unsigned>(n), static_cast<unsigned>(nkv), 1u);
        k_v2_gqa_prefill_shared_kv_bk16<<<pgrid, 256, 0, s>>>(
            q, k_cache, v_cache, k_scale, v_scale, attn_out, d_pos,
            kv_cap, nh, nkv, attn_scale, softcap, sw, kv_fmt);
    } else if ((nh / nkv) >= 4 && hd <= kMaxHeadDim) {
        const dim3 pgrid(static_cast<unsigned>(n), static_cast<unsigned>(nkv), 1u);
        k_v2_gqa_prefill_shared_kv<<<pgrid, 256, 0, s>>>(
            q, k_cache, v_cache, k_scale, v_scale, attn_out, d_pos,
            kv_cap, nh, nkv, hd, attn_scale, softcap, sw, kv_fmt);
    } else {
        const int nblocks = (n * nh + 3) / 4;
        k_v2_gqa_prefill<<<static_cast<unsigned>(nblocks), 128, 0, s>>>(
            q, k_cache, v_cache, k_scale, v_scale, attn_out, d_pos,
            kv_cap, n, nh, nkv, hd, attn_scale, softcap, sw, kv_fmt);
    }
#endif
}

}  // namespace

void v2_gqa_attn_step_test(
        float* q, float* k, float* v,
        const float* q_norm, const float* k_norm,
        void* k_cache, void* v_cache, uint16_t* k_scale, uint16_t* v_scale,
        float* attn_out,
        const int* d_pos, int n, int max_ctx,
        int nh, int nkv, int hd, int rope_dim, double rope_theta, float rms_eps,
        float attn_scale, float softcap, int sliding_window, int kv_fmt,
        bool do_qk_norm, bool do_rope, cudaStream_t s) {
    V2RopeParams rp;
    rp.base = rope_theta;
    launch_v2_gqa_step(q, k, v, q_norm, k_norm, k_cache, v_cache, k_scale, v_scale, attn_out, d_pos, max_ctx, n,
                       nh, nkv, hd, rope_dim, rp, rms_eps, attn_scale, softcap, sliding_window, kv_fmt,
                       do_qk_norm, do_rope, s);
}

// ============================================================================
// DeepSeek MLA absorbed latent attention (fp16 / int8 / q4_0) & FP32 router
// ============================================================================

namespace {

constexpr int kMaxMlaR = 1024;

#if !defined(STRATA_USE_SYCL)
__global__ void __launch_bounds__(256) k_v2_f32_linear(
        const float* __restrict__ W, int rows, int K,
        const float* __restrict__ x, int N, float* __restrict__ out) {
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int row = static_cast<int>(blockIdx.x) * 8 + warp;
    const int tok = static_cast<int>(blockIdx.y);
    if (row >= rows || tok >= N) return;
    const float* wp = W + static_cast<size_t>(row) * K;
    const float* xp = x + static_cast<size_t>(tok) * K;
    float acc = 0.0f;
    for (int k = lane; k < K; k += 32) acc = fmaf(wp[k], xp[k], acc);
    const float s = v2_warp_sum(acc);
    if (lane == 0) out[static_cast<size_t>(tok) * rows + row] = s;
}

__device__ __forceinline__ void v2_mla_cache_write_seg(
        void* cache, uint16_t* scales, int kv_fmt,
        int pos, int seg, int D_tot, int seg_off, int seg_len,
        const float* vec, int tid, int nt) {
    // seg=0 (c_kv, length R), seg=1 (k_pe, length P)
    if (kv_fmt == 0) {
        uint16_t* dst = static_cast<uint16_t*>(cache) + static_cast<size_t>(pos) * D_tot + seg_off;
        for (int i = tid; i < seg_len; i += nt) dst[i] = v2_f_to_half(vec[i]);
    } else if (kv_fmt == 1) {
        __shared__ float sm_am[8];
        const int lane = tid & 31;
        const int warp = tid >> 5;
        float am = 0.0f;
        for (int i = tid; i < seg_len; i += nt) am = fmaxf(am, fabsf(vec[i]));
        am = v2_warp_max(am);
        if (lane == 0) sm_am[warp] = am;
        __syncthreads();
        float gam = 0.0f;
        const int nw = (nt + 31) >> 5;
        for (int w = 0; w < nw; ++w) gam = fmaxf(gam, sm_am[w]);
        const float sc = gam / 127.0f;
        const float inv = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
        if (tid == 0) scales[static_cast<size_t>(pos) * 2 + seg] = v2_f_to_half(sc);
        int8_t* dst = static_cast<int8_t*>(cache) + static_cast<size_t>(pos) * D_tot + seg_off;
        for (int i = tid; i < seg_len; i += nt) {
            dst[i] = static_cast<int8_t>(max(-127, min(127, __float2int_rn(vec[i] * inv))));
        }
        __syncthreads();
    } else {
        // q4_0: blocks of 32 across seg_len (R and P are multiples of 32)
        const int nblk = seg_len >> 5;
        const int blk_off = seg_off >> 5;
        const int tot_blk = D_tot >> 5;
        const int warp = tid >> 5;
        const int lane = tid & 31;
        const int nw = nt >> 5;
        uint8_t* base = static_cast<uint8_t*>(cache) + static_cast<size_t>(pos) * tot_blk * 18 + blk_off * 18;
        __shared__ float sm_q[8 * 32];
        for (int b = warp; b < nblk; b += nw) {
            const float v = vec[b * 32 + lane];
            const float am = v2_warp_max(fabsf(v));
            const float sc = am / 7.0f;
            const float inv = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
            const int q = max(-8, min(7, __float2int_rn(v * inv)));
            sm_q[warp * 32 + lane] = static_cast<float>(q + 8);
            __syncwarp();
            uint8_t* bp = base + b * 18;
            if (lane == 0) {
                const uint16_t sh = v2_f_to_half(sc);
                bp[0] = static_cast<uint8_t>(sh & 0xFFu);
                bp[1] = static_cast<uint8_t>(sh >> 8);
            }
            if (lane < 16) {
                const uint8_t lo = static_cast<uint8_t>(sm_q[warp * 32 + lane * 2]);
                const uint8_t hi = static_cast<uint8_t>(sm_q[warp * 32 + lane * 2 + 1]);
                bp[2 + lane] = static_cast<uint8_t>((lo & 0x0Fu) | ((hi & 0x0Fu) << 4));
            }
            __syncwarp();
        }
    }
}

__device__ __forceinline__ float v2_mla_cache_read(
        const void* cache, const uint16_t* scales, int kv_fmt,
        int pos, int D_tot, int R, int idx) {
    if (kv_fmt == 0) {
        return v2_half_to_f(static_cast<const uint16_t*>(cache)[static_cast<size_t>(pos) * D_tot + idx]);
    } else if (kv_fmt == 1) {
        const int seg = (idx < R) ? 0 : 1;
        const float sc = v2_half_to_f(scales[static_cast<size_t>(pos) * 2 + seg]);
        return static_cast<float>(static_cast<const int8_t*>(cache)[static_cast<size_t>(pos) * D_tot + idx]) * sc;
    } else {
        const int tot_blk = D_tot >> 5;
        const int b = idx >> 5;
        const int j = idx & 31;
        const uint8_t* bp = static_cast<const uint8_t*>(cache) + (static_cast<size_t>(pos) * tot_blk + b) * 18;
        const uint16_t sh = static_cast<uint16_t>(bp[0]) | (static_cast<uint16_t>(bp[1]) << 8);
        const float sc = v2_half_to_f(sh);
        const uint8_t byte = bp[2 + (j >> 1)];
        const int q = ((j & 1) ? (byte >> 4) : (byte & 0x0Fu)) - 8;
        return static_cast<float>(q) * sc;
    }
}

// Interleaved (NORM) RoPE on q_pe (in-place) + kv_a_norm(c_kv) + NORM RoPE(k_pe) -> latent cache.
// grid = (N, nh + 1), blockDim = 256.
__global__ void __launch_bounds__(256) k_v2_mla_prep_write(
        float* __restrict__ q,
        const float* __restrict__ kv_a,
        const float* __restrict__ kv_a_norm,
        void* __restrict__ lat_cache,
        uint16_t* __restrict__ lat_scale,
        const int* __restrict__ d_pos,
        int nh, int R, int P, int nope, V2RopeParams rp, float rms_eps, int kv_fmt) {
    __shared__ float sm_c[kMaxMlaR];
    __shared__ float sm_p[kMaxHeadDim];
    __shared__ float sm_red[8];

    const int tok = static_cast<int>(blockIdx.x);
    const int hid = static_cast<int>(blockIdx.y);
    const int tid = threadIdx.x;
    const int pos = (*d_pos) + tok;

    if (hid < nh) {
        // Apply interleaved RoPE in-place to q_pe
        float* q_pe = q + (static_cast<size_t>(tok) * nh + hid) * (nope + P) + nope;
        const int half = P >> 1;
        for (int j = tid; j < half; j += 256) {
            const double inv_freq = v2_rope_inv_freq(j, P, rp);
            const float angle = static_cast<float>(static_cast<double>(pos) * inv_freq);
            float sv, cv;
            sincosf(angle, &sv, &cv);
            const float x0 = q_pe[2 * j];
            const float x1 = q_pe[2 * j + 1];
            q_pe[2 * j]     = x0 * cv - x1 * sv;
            q_pe[2 * j + 1] = x1 * cv + x0 * sv;
        }
        return;
    }

    // hid == nh: normalize c_kv, RoPE k_pe, write both segments into latent cache
    const int D_tot = R + P;
    const float* src = kv_a + static_cast<size_t>(tok) * D_tot;
    float ss = 0.0f;
    for (int i = tid; i < R; i += 256) {
        const float v = src[i];
        sm_c[i] = v;
        ss = fmaf(v, v, ss);
    }
    ss = v2_warp_sum(ss);
    if ((tid & 31) == 0) sm_red[tid >> 5] = ss;
    __syncthreads();
    if (tid == 0) {
        float tot = 0.0f;
        for (int w = 0; w < 8; ++w) tot += sm_red[w];
        sm_red[0] = rsqrtf(tot / static_cast<float>(R) + rms_eps);
    }
    __syncthreads();
    const float inv = sm_red[0];
    for (int i = tid; i < R; i += 256) sm_c[i] = sm_c[i] * inv * kv_a_norm[i];

    const int half = P >> 1;
    for (int j = tid; j < half; j += 256) {
        const double inv_freq = v2_rope_inv_freq(j, P, rp);
        const float angle = static_cast<float>(static_cast<double>(pos) * inv_freq);
        float sv, cv;
        sincosf(angle, &sv, &cv);
        const float x0 = src[R + 2 * j];
        const float x1 = src[R + 2 * j + 1];
        sm_p[2 * j]     = x0 * cv - x1 * sv;
        sm_p[2 * j + 1] = x1 * cv + x0 * sv;
    }
    __syncthreads();

    v2_mla_cache_write_seg(lat_cache, lat_scale, kv_fmt, pos, 0, D_tot, 0, R, sm_c, tid, 256);
    v2_mla_cache_write_seg(lat_cache, lat_scale, kv_fmt, pos, 1, D_tot, R, P, sm_p, tid, 256);
}

// Absorbed query projection: q_abs[tok, h, r] = dot(q_nope[tok, h, :], w_kb[h, r, :])
__global__ void __launch_bounds__(256) k_v2_mla_q_absorb(
        const float* __restrict__ q,
        const uint16_t* __restrict__ w_kb,
        float* __restrict__ q_abs,
        int nh, int R, int nope, int P) {
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int th = static_cast<int>(blockIdx.x);
    const int r = static_cast<int>(blockIdx.y) * 8 + warp;
    if (r >= R) return;
    const int h = th % nh;
    const float* qn = q + static_cast<size_t>(th) * (nope + P);
    const uint16_t* kp = w_kb + (static_cast<size_t>(h) * R + r) * nope;
    float acc = 0.0f;
    for (int d = lane; d < nope; d += 32) {
        acc = fmaf(qn[d], v2_half_to_f(kp[d]), acc);
    }
    const float s = v2_warp_sum(acc);
    if (lane == 0) q_abs[static_cast<size_t>(th) * R + r] = s;
}

// Tiled online-softmax MLA attention in LDS (zero global score buffer, zero register spill).
// 1 block of 256 threads per (tok, h); supports R <= 1024, arbitrary max_ctx.
__global__ void __launch_bounds__(256) k_v2_mla_attend(
        const float* __restrict__ q_abs,
        const float* __restrict__ q,
        const void* __restrict__ lat_cache,
        const uint16_t* __restrict__ lat_scale,
        float* __restrict__ o_lat,
        const int* __restrict__ d_pos,
        int nh, int R, int P, int nope, float mla_scale, int kv_fmt) {
    __shared__ float sm_o[kMaxMlaR];
    __shared__ float sm_red[8];
    __shared__ float sm_m;
    __shared__ float sm_l;
    __shared__ float sm_alpha;
    __shared__ float sm_p;

    const int th = static_cast<int>(blockIdx.x);
    const int tok = th / nh;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int kv_len = (*d_pos) + tok + 1;
    const int D_tot = R + P;

    const float* qa = q_abs + static_cast<size_t>(th) * R;
    const float* qp = q + static_cast<size_t>(th) * (nope + P) + nope;

    for (int r = tid; r < R; r += 256) sm_o[r] = 0.0f;
    if (tid == 0) {
        sm_m = -3.402823466e+38f;
        sm_l = 0.0f;
    }
    __syncthreads();

    for (int t = 0; t < kv_len; ++t) {
        float dot = 0.0f;
        for (int r = tid; r < R; r += 256) {
            dot = fmaf(qa[r], v2_mla_cache_read(lat_cache, lat_scale, kv_fmt, t, D_tot, R, r), dot);
        }
        for (int p = tid; p < P; p += 256) {
            dot = fmaf(qp[p], v2_mla_cache_read(lat_cache, lat_scale, kv_fmt, t, D_tot, R, R + p), dot);
        }
        dot = v2_warp_sum(dot);
        if (lane == 0) sm_red[warp] = dot;
        __syncthreads();
        if (tid == 0) {
            float sc = 0.0f;
            for (int w = 0; w < 8; ++w) sc += sm_red[w];
            sc *= mla_scale;
            const float m_new = fmaxf(sm_m, sc);
            const float alpha = (sm_l > 0.0f) ? expf(sm_m - m_new) : 0.0f;
            const float pv = expf(sc - m_new);
            sm_l = sm_l * alpha + pv;
            sm_m = m_new;
            sm_alpha = alpha;
            sm_p = pv;
        }
        __syncthreads();
        const float alpha = sm_alpha;
        const float pv = sm_p;
        for (int r = tid; r < R; r += 256) {
            const float cv = v2_mla_cache_read(lat_cache, lat_scale, kv_fmt, t, D_tot, R, r);
            sm_o[r] = fmaf(pv, cv, sm_o[r] * alpha);
        }
        __syncthreads();
    }

    const float inv_l = (sm_l > 0.0f) ? (1.0f / sm_l) : 0.0f;
    float* op = o_lat + static_cast<size_t>(th) * R;
    for (int r = tid; r < R; r += 256) op[r] = sm_o[r] * inv_l;
}

// Decompress latent attention output: attn_out[tok, h, v] = dot(o_lat[tok, h, :], w_vb[h, v, :])
__global__ void __launch_bounds__(256) k_v2_mla_v_decompress(
        const float* __restrict__ o_lat,
        const uint16_t* __restrict__ w_vb,
        float* __restrict__ attn_out,
        int nh, int R, int v_dim) {
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int th = static_cast<int>(blockIdx.x);
    const int v = static_cast<int>(blockIdx.y) * 8 + warp;
    if (v >= v_dim) return;
    const int h = th % nh;
    const float* ol = o_lat + static_cast<size_t>(th) * R;
    const uint16_t* vp = w_vb + (static_cast<size_t>(h) * v_dim + v) * R;
    float acc = 0.0f;
    for (int r = lane; r < R; r += 32) {
        acc = fmaf(ol[r], v2_half_to_f(vp[r]), acc);
    }
    const float s = v2_warp_sum(acc);
    if (lane == 0) attn_out[static_cast<size_t>(th) * v_dim + v] = s;
}
#endif

void launch_v2_mla_step(
        float* q, float* kv_a, const float* kv_a_norm,
        const uint16_t* w_kb, const uint16_t* w_vb,
        void* lat_cache, uint16_t* lat_scale,
        float* q_abs, float* o_lat, float* attn_out,
        const int* d_pos, int n,
        int nh, int R, int P, int nope, int v_dim,
        V2RopeParams rp, float rms_eps, float mla_scale, int kv_fmt, cudaStream_t s) {
#if defined(STRATA_USE_SYCL)
    syk::mla_step(q, kv_a, kv_a_norm, w_kb, w_vb, lat_cache, lat_scale, q_abs, o_lat, attn_out,
                  d_pos, n, nh, R, P, nope, v_dim,
                  rp.base, rp.scale_kind, rp.factor, rp.orig_ctx,
                  rp.low_f, rp.high_f, rp.beta_fast, rp.beta_slow,
                  rms_eps, mla_scale, kv_fmt, s);
#else
    const dim3 pgrid(static_cast<unsigned>(n), static_cast<unsigned>(nh + 1), 1u);
    k_v2_mla_prep_write<<<pgrid, 256, 0, s>>>(
        q, kv_a, kv_a_norm, lat_cache, lat_scale, d_pos, nh, R, P, nope, rp, rms_eps, kv_fmt);
    const dim3 qgrid(static_cast<unsigned>(n * nh), static_cast<unsigned>((R + 7) / 8), 1u);
    k_v2_mla_q_absorb<<<qgrid, 256, 0, s>>>(q, w_kb, q_abs, nh, R, nope, P);
    k_v2_mla_attend<<<static_cast<unsigned>(n * nh), 256, 0, s>>>(
        q_abs, q, lat_cache, lat_scale, o_lat, d_pos, nh, R, P, nope, mla_scale, kv_fmt);
    const dim3 vgrid(static_cast<unsigned>(n * nh), static_cast<unsigned>((v_dim + 7) / 8), 1u);
    k_v2_mla_v_decompress<<<vgrid, 256, 0, s>>>(o_lat, w_vb, attn_out, nh, R, v_dim);
#endif
}

}  // namespace

void v2_mla_attn_step_test(
        float* q, float* kv_a, const float* kv_a_norm,
        const uint16_t* w_kb, const uint16_t* w_vb,
        void* lat_cache, uint16_t* lat_scale,
        float* q_abs, float* o_lat, float* attn_out,
        const int* d_pos, int n, int /*max_ctx*/,
        int nh, int R, int P, int nope, int v_dim,
        double rope_theta, float rms_eps, float mla_scale, int kv_fmt, cudaStream_t s) {
    V2RopeParams rp;
    rp.base = rope_theta;
    launch_v2_mla_step(q, kv_a, kv_a_norm, w_kb, w_vb, lat_cache, lat_scale, q_abs, o_lat, attn_out,
                       d_pos, n, nh, R, P, nope, v_dim, rp, rms_eps, mla_scale, kv_fmt, s);
}

// ============================================================================
// V2Engine lifecycle & forward
// ============================================================================

void V2Engine::destroy_graph_() {
    if (decode_graph_exec_) {
        cudaGraphExecDestroy(decode_graph_exec_);
        decode_graph_exec_ = nullptr;
    }
    if (decode_graph_) {
        cudaGraphDestroy(decode_graph_);
        decode_graph_ = nullptr;
    }
}

void V2Engine::destroy() {
    destroy_graph_();
#if !defined(STRATA_USE_SYCL)
    strata::q4lite::gpu::bw_vhead_release(vhead_bp_);
    strata::q4lite::gpu::bw_vhead_scratch_free(vhead_sc_);
#endif
    if (!owned_allocs_.empty() || !owned_host_allocs_.empty()) {
        int prev = -1;
        cudaGetDevice(&prev);
        if (prev != opts_.device) cudaSetDevice(opts_.device);
        for (void* p : owned_allocs_) {
            if (p) cudaFree(p);
        }
        owned_allocs_.clear();
        for (void* p : owned_host_allocs_) {
            if (p) cudaFreeHost(p);
        }
        owned_host_allocs_.clear();
        if (prev >= 0 && prev != opts_.device) cudaSetDevice(prev);
    }
    h_embed_stage_ = nullptr;
    d_embed_rows_ = nullptr;
    d_iota_ = nullptr;
    d_attn_gate_ = nullptr;
    d_xq_ = nullptr;
    d_xs_ = nullptr;
    kv_.clear();
    if (owns_stream_ && stream_) {
        cudaStreamDestroy(stream_);
        stream_ = nullptr;
        owns_stream_ = false;
    }
    kv_bytes_ = 0;
    model_ = nullptr;
}

bool V2Engine::init(V2Model& model, const V2EngineOptions& opts, std::string& err) {
    destroy();
    model_ = &model;
    opts_ = opts;
    if (opts_.max_tokens <= 0) opts_.max_tokens = 256;
    if (opts_.max_ctx <= 0) opts_.max_ctx = 4096;
    if (opts_.kv_format != 0 && opts_.kv_format != 1 && opts_.kv_format != 4) {
        err = "v2 engine supports --kv fp16|int8|q4_0";
        return false;
    }
    const V2ArchSpec& a = model.man.arch;
    const bool is_mla = (a.attn_type == "mla");
    if (!is_mla && a.head_dim > kMaxHeadDim) {
        err = "v2 engine head_dim > 256 not yet supported: " + std::to_string(a.head_dim);
        return false;
    }
    if (is_mla && (a.kv_lora_rank > kMaxMlaR || a.qk_rope_head_dim > kMaxHeadDim)) {
        err = "v2 engine MLA requires kv_lora_rank <= 1024 and qk_rope_head_dim <= 256";
        return false;
    }
    if (cudaSetDevice(opts_.device) != cudaSuccess) {
        err = "cudaSetDevice failed";
        return false;
    }
    if (cudaStreamCreate(&stream_) != cudaSuccess) {
        err = "cudaStreamCreate failed";
        return false;
    }
    owns_stream_ = true;

    vocab_ = model.lm_head.rows;
    const int H = a.hidden_size;
    const int I = std::max(1, a.intermediate_size);
    const int Q = is_mla ? (a.n_heads * (a.qk_nope_head_dim + a.qk_rope_head_dim)) : (a.n_heads * a.head_dim);
    const int A_OUT = is_mla ? (a.n_heads * a.v_head_dim) : Q;
    const int KV = is_mla ? (a.kv_lora_rank + a.qk_rope_head_dim) : (a.n_kv_heads * a.head_dim);
    const int N = opts_.max_tokens;
    max_dim_ = std::max({H, I, Q, A_OUT, KV, a.q_lora_rank, a.moe_intermediate_size, a.shared_intermediate_size});

    auto alloc = [&](size_t bytes, const char* name) -> void* {
        void* p = nullptr;
        const cudaError_t e = cudaMalloc(&p, bytes);
        if (e != cudaSuccess) {
            err = std::string("cudaMalloc(") + name + "): " + cudaGetErrorString(e);
            return nullptr;
        }
        owned_allocs_.push_back(p);
        return p;
    };

    d_ids_     = static_cast<int*>(alloc(static_cast<size_t>(N) * sizeof(int), "d_ids"));
    if (model.embed_on_host) {
        std::vector<int> h_iota(static_cast<size_t>(N));
        for (int i = 0; i < N; ++i) h_iota[static_cast<size_t>(i)] = i;
        d_iota_ = static_cast<int*>(alloc(static_cast<size_t>(N) * sizeof(int), "d_iota"));
        d_embed_rows_ = alloc(static_cast<size_t>(N) * model.embed_row_bytes, "d_embed_rows");
        void* hs = nullptr;
        if (!d_iota_ || !d_embed_rows_ ||
            cudaMemcpy(d_iota_, h_iota.data(), h_iota.size() * sizeof(int), cudaMemcpyHostToDevice) != cudaSuccess ||
            cudaHostAlloc(&hs, static_cast<size_t>(N) * model.embed_row_bytes, cudaHostAllocDefault) != cudaSuccess) {
            err = "v2 host-embed staging alloc failed";
            destroy();
            return false;
        }
        owned_host_allocs_.push_back(hs);
        h_embed_stage_ = static_cast<uint8_t*>(hs);
    }
    d_pos_     = static_cast<int*>(alloc(sizeof(int), "d_pos"));
    d_argmax_  = static_cast<int*>(alloc(static_cast<size_t>(kMaxVerifyN) * sizeof(int), "d_argmax"));
    d_argmax_val_tmp_ = static_cast<float*>(alloc(static_cast<size_t>(kMaxVerifyN) * 64 * sizeof(float), "d_argmax_val_tmp"));
    d_argmax_idx_tmp_ = static_cast<int*>(alloc(static_cast<size_t>(kMaxVerifyN) * 64 * sizeof(int), "d_argmax_idx_tmp"));
    d_h_       = static_cast<float*>(alloc(static_cast<size_t>(N) * H * sizeof(float), "d_h"));
    d_x_       = static_cast<float*>(alloc(static_cast<size_t>(N) * H * sizeof(float), "d_x"));
    d_q_       = static_cast<float*>(alloc(static_cast<size_t>(N) * Q * sizeof(float), "d_q"));
    d_k_       = static_cast<float*>(alloc(static_cast<size_t>(N) * KV * sizeof(float), "d_k"));
    d_v_       = static_cast<float*>(alloc(static_cast<size_t>(N) * KV * sizeof(float), "d_v"));
    if (a.attn_gate) {
        d_attn_gate_ = static_cast<float*>(alloc(static_cast<size_t>(N) * Q * sizeof(float), "d_attn_gate"));
        if (!d_attn_gate_) { destroy(); return false; }
    }
    d_attn_    = static_cast<float*>(alloc(static_cast<size_t>(N) * A_OUT * sizeof(float), "d_attn"));
    d_o_       = static_cast<float*>(alloc(static_cast<size_t>(N) * H * sizeof(float), "d_o"));
    d_gate_    = static_cast<float*>(alloc(static_cast<size_t>(N) * I * sizeof(float), "d_gate"));
    d_up_      = static_cast<float*>(alloc(static_cast<size_t>(N) * I * sizeof(float), "d_up"));
    d_act_     = static_cast<float*>(alloc(static_cast<size_t>(N) * I * sizeof(float), "d_act"));
    d_ffn_     = static_cast<float*>(alloc(static_cast<size_t>(N) * H * sizeof(float), "d_ffn"));
    d_rot_in_  = static_cast<float*>(alloc(static_cast<size_t>(N) * max_dim_ * sizeof(float), "d_rot_in"));
    size_t rot_out_elems = static_cast<size_t>(N) * max_dim_;
    if (model.lm_head.use_rht) {
        rot_out_elems = std::max(rot_out_elems, static_cast<size_t>(kMaxVerifyN) * static_cast<size_t>(vocab_));
    }
    d_rot_out_ = static_cast<float*>(alloc(rot_out_elems * sizeof(float), "d_rot_out"));
    const size_t q8_blocks = static_cast<size_t>(N) * ((max_dim_ + 63) / 64);
#if !defined(STRATA_USE_SYCL)
    d_xq_      = static_cast<int8_t*>(alloc(static_cast<size_t>(N) * max_dim_, "d_xq"));
    d_xs_      = static_cast<float*>(alloc(q8_blocks * sizeof(float), "d_xs"));
    if (a.is_moe) {
        d_q8_  = alloc(q8_blocks * sizeof(strata::ling32::gpu::Q8Blk), "d_q8");
    }
#else
    d_q8_      = alloc(q8_blocks * sizeof(strata::ling32::gpu::Q8Blk), "d_q8");
#endif
    d_logits_  = static_cast<float*>(alloc(static_cast<size_t>(kMaxVerifyN) * static_cast<size_t>(vocab_) * sizeof(float), "d_logits"));
    if (!d_ids_ || !d_pos_ || !d_argmax_ || !d_argmax_val_tmp_ || !d_argmax_idx_tmp_ || !d_h_ || !d_x_ || !d_q_ || !d_k_ || !d_v_ ||
        !d_attn_ || !d_o_ || !d_gate_ || !d_up_ || !d_act_ || !d_ffn_ ||
        !d_rot_in_ || !d_rot_out_ || !d_logits_ ||
#if !defined(STRATA_USE_SYCL)
        !d_xq_ || !d_xs_ || (a.is_moe && !d_q8_)
#else
        !d_q8_
#endif
        ) {
        destroy();
        return false;
    }

    if (is_mla) {
        if (a.q_lora_rank > 0) d_qa_ = static_cast<float*>(alloc(static_cast<size_t>(N) * a.q_lora_rank * sizeof(float), "d_qa"));
        d_kva_   = static_cast<float*>(alloc(static_cast<size_t>(N) * KV * sizeof(float), "d_kva"));
        d_q_abs_ = static_cast<float*>(alloc(static_cast<size_t>(N) * a.n_heads * a.kv_lora_rank * sizeof(float), "d_q_abs"));
        d_o_lat_ = static_cast<float*>(alloc(static_cast<size_t>(N) * a.n_heads * a.kv_lora_rank * sizeof(float), "d_o_lat"));
        if (!d_kva_ || !d_q_abs_ || !d_o_lat_ || (a.q_lora_rank > 0 && !d_qa_)) {
            destroy();
            return false;
        }
    }

    if (a.is_moe) {
        const int M_pairs = N * a.top_k;
        d_router_logits_ = static_cast<float*>(alloc(static_cast<size_t>(N) * a.n_experts * sizeof(float), "d_router_logits"));
        d_topk_ids_      = static_cast<int32_t*>(alloc(static_cast<size_t>(M_pairs) * sizeof(int32_t), "d_topk_ids"));
        d_topk_wts_      = static_cast<float*>(alloc(static_cast<size_t>(M_pairs) * sizeof(float), "d_topk_wts"));
        d_moe_gu_        = static_cast<float*>(alloc(static_cast<size_t>(M_pairs) * 2 * a.moe_intermediate_size * sizeof(float), "d_moe_gu"));
        d_moe_act_q8_    = alloc(static_cast<size_t>(M_pairs) * ((a.moe_intermediate_size + 63) / 64) * sizeof(strata::ling32::gpu::Q8Blk), "d_moe_act_q8");
        d_moe_dn_        = static_cast<float*>(alloc(static_cast<size_t>(M_pairs) * H * sizeof(float), "d_moe_dn"));
        if (!d_router_logits_ || !d_topk_ids_ || !d_topk_wts_ || !d_moe_gu_ || !d_moe_act_q8_ || !d_moe_dn_) {
            destroy();
            return false;
        }
        if (a.n_shared_experts > 0 && a.shared_intermediate_size > 0) {
            const size_t sb = static_cast<size_t>(N) * a.shared_intermediate_size * sizeof(float);
            d_sh_gate_ = static_cast<float*>(alloc(sb, "d_sh_gate"));
            d_sh_up_   = static_cast<float*>(alloc(sb, "d_sh_up"));
            d_sh_act_  = static_cast<float*>(alloc(sb, "d_sh_act"));
            if (!d_sh_gate_ || !d_sh_up_ || !d_sh_act_) {
                destroy();
                return false;
            }
        }
    }

    // Per-layer KV / MLA latent cache
    kv_.resize(static_cast<size_t>(a.n_layers));
    if (is_mla) {
        const int D_tot = a.kv_lora_rank + a.qk_rope_head_dim;
        const size_t vec_bytes = (opts_.kv_format == 0) ? (static_cast<size_t>(opts_.max_ctx) * D_tot * 2)
                               : (opts_.kv_format == 1) ? (static_cast<size_t>(opts_.max_ctx) * D_tot)
                                                        : (static_cast<size_t>(opts_.max_ctx) * (D_tot >> 5) * 18);
        const size_t sc_bytes = (opts_.kv_format == 1) ? (static_cast<size_t>(opts_.max_ctx) * 2 * 2) : 0;
        for (int il = 0; il < a.n_layers; ++il) {
            kv_[static_cast<size_t>(il)].k_data = alloc(vec_bytes, "mla_lat");
            kv_bytes_ += vec_bytes;
            if (sc_bytes > 0) {
                kv_[static_cast<size_t>(il)].k_scale = static_cast<uint16_t*>(alloc(sc_bytes, "mla_ls"));
                kv_bytes_ += sc_bytes;
            }
            if (!kv_[static_cast<size_t>(il)].k_data) {
                destroy();
                return false;
            }
        }
    } else {
        for (int il = 0; il < a.n_layers; ++il) {
            const int sw = a.layer_has_sliding_window(il) ? a.sliding_window : 0;
            const int cap = (sw > 0 && opts_.max_ctx > sw + opts_.max_tokens) ? (sw + opts_.max_tokens) : opts_.max_ctx;
            const size_t rows_kv = static_cast<size_t>(cap) * a.n_kv_heads;
            const size_t vec_bytes = (opts_.kv_format == 0) ? (rows_kv * a.head_dim * 2)
                                   : (opts_.kv_format == 1) ? (rows_kv * a.head_dim)
                                                            : (rows_kv * (a.head_dim >> 5) * 18);
            const size_t sc_bytes = (opts_.kv_format == 1) ? (rows_kv * 2) : 0;
            kv_[static_cast<size_t>(il)].kv_cap = cap;
            kv_[static_cast<size_t>(il)].k_data = alloc(vec_bytes, "kv_k");
            kv_[static_cast<size_t>(il)].v_data = alloc(vec_bytes, "kv_v");
            kv_bytes_ += 2 * vec_bytes;
            if (sc_bytes > 0) {
                kv_[static_cast<size_t>(il)].k_scale = static_cast<uint16_t*>(alloc(sc_bytes, "kv_ks"));
                kv_[static_cast<size_t>(il)].v_scale = static_cast<uint16_t*>(alloc(sc_bytes, "kv_vs"));
                kv_bytes_ += 2 * sc_bytes;
            }
            if (!kv_[static_cast<size_t>(il)].k_data || !kv_[static_cast<size_t>(il)].v_data) {
                destroy();
                return false;
            }
        }
    }

    uint32_t dense_code_mask = 0;
    for (const auto& lw : model.layers) {
        if (lw.q_proj.use_rht) dense_code_mask |= strata::q4lite::gpu::v2_code_bit(lw.q_proj.code);
        if (lw.k_proj.use_rht) dense_code_mask |= strata::q4lite::gpu::v2_code_bit(lw.k_proj.code);
        if (lw.v_proj.use_rht) dense_code_mask |= strata::q4lite::gpu::v2_code_bit(lw.v_proj.code);
        if (lw.o_proj.use_rht) dense_code_mask |= strata::q4lite::gpu::v2_code_bit(lw.o_proj.code);
        if (lw.gate_proj.use_rht) dense_code_mask |= strata::q4lite::gpu::v2_code_bit(lw.gate_proj.code);
        if (lw.up_proj.use_rht) dense_code_mask |= strata::q4lite::gpu::v2_code_bit(lw.up_proj.code);
        if (lw.down_proj.use_rht) dense_code_mask |= strata::q4lite::gpu::v2_code_bit(lw.down_proj.code);
    }
    if (dense_code_mask != 0) {
        strata::q4lite::gpu::odce8_dense_autotune_or_load(opts_.device, dense_code_mask, H, I, stream_);
    }
#if !defined(STRATA_USE_SYCL)
    {
        static const int sk_tc_env = [] {
            const char* e = std::getenv("STRATA_V2_SK_TC");
            return (e && e[0] == '0') ? 0 : 1;
        }();
        if (sk_tc_env && strata::ling32::gpu::g_tc_min_n == 0) {
            strata::ling32::gpu::g_tc_min_n = 16;
        }
        static const int vhead_bp_env = [] {
            const char* e = std::getenv("STRATA_V2_VHEAD_BP");
            return (e && e[0] == '0') ? 0 : 1;
        }();
        if (vhead_bp_env && model.lm_head.code == 8 && !model.lm_head.use_rht &&
            model.lm_head.bias == nullptr &&
            (H % 256) == 0 && vocab_ > 0 && a.logit_scale > 0.0f && a.final_logit_softcap >= 0.0f) {
            std::string verr;
#ifdef _WIN32
            constexpr uint64_t kKeepFree = 2560ULL * 1024ULL * 1024ULL;
#else
            constexpr uint64_t kKeepFree = 1024ULL * 1024ULL * 1024ULL;
#endif
            if (strata::q4lite::gpu::bw_vhead_build_gen(
                    vhead_bp_, static_cast<const uint8_t*>(model.lm_head.p),
                    vocab_, H, kKeepFree, opts_.device, verr) &&
                vhead_bp_.valid()) {
                if (!strata::q4lite::gpu::bw_vhead_scratch_alloc_gen(vhead_sc_, 1, vocab_, H, verr)) {
                    std::fprintf(stderr, "strata-v2: bit-plane scratch alloc failed (%s); falling back to gemv_sk\n",
                                 verr.c_str());
                    strata::q4lite::gpu::bw_vhead_release(vhead_bp_);
                } else {
                    std::fprintf(stderr, "strata-v2: vhead_bp=on (%.1f MiB, V=%d, K=%d)\n",
                                 (vhead_bp_.bytes + vhead_sc_.arena_bytes) / 1048576.0, vocab_, H);
                }
            } else {
                if (!verr.empty()) {
                    std::fprintf(stderr, "strata-v2: vhead_bp=off (%s)\n", verr.c_str());
                } else {
                    std::fprintf(stderr, "strata-v2: vhead_bp=off (insufficient free VRAM)\n");
                }
                strata::q4lite::gpu::bw_vhead_release(vhead_bp_);
            }
        } else {
            std::fprintf(stderr, "strata-v2: vhead_bp=off (env=%d code=%d rht=%d scale=%.3f softcap=%.3f)\n",
                         vhead_bp_env, model.lm_head.code, model.lm_head.use_rht ? 1 : 0,
                         a.logit_scale, a.final_logit_softcap);
        }
    }
#endif

    reset();
    return true;
}

void V2Engine::reset() {
    pos_host_ = 0;
    if (d_pos_ && stream_) {
        cudaMemsetAsync(d_pos_, 0, sizeof(int), stream_);
    }
}

void V2Engine::run_linear_(const V2Matrix& mat, const float* x_f32, const void* x_q8, const float* /*x_rot_f32*/,
                           int n, float* out_f32) {
    if (mat.use_rht) {
        const int8_t* s_out = model_->sign_for(mat.rows);
#if !defined(STRATA_USE_SYCL)
        strata::q4lite::gpu::odce8_dense_gemv_q8_planar(
            static_cast<const uint8_t*>(mat.p), mat.code, mat.rows, mat.cols,
            d_xq_, d_xs_, n,
            d_rot_out_, mat.rows, false, stream_);
#else
        strata::q4lite::gpu::odce8_dense_gemv_q8(
            static_cast<const uint8_t*>(mat.p), mat.code, mat.rows, mat.cols,
            static_cast<const strata::ling32::gpu::Q8Blk*>(x_q8), n,
            d_rot_out_, mat.rows, false, stream_);
#endif
        strata::q4lite::gpu::odce8_rht_b256(d_rot_out_, s_out, out_f32, n, mat.rows, 1, stream_);
    } else if (mat.code == 8) {
        strata::ling32::gpu::gemv_sk(static_cast<const uint8_t*>(mat.p), 8, mat.rows, mat.cols,
                                     x_f32, false, n, out_f32, mat.rows, false, stream_);
    } else {
        strata::q4lite::gpu::odce8_dense_f16_linear(
            static_cast<const uint16_t*>(mat.p), mat.rows, mat.cols,
            x_f32, n, out_f32, mat.rows, false, stream_);
    }
    if (mat.bias != nullptr) {
        const int tot = n * mat.rows;
#if defined(STRATA_USE_SYCL)
        syk::add_bias_f32(out_f32, mat.bias, n, mat.rows, stream_);
#else
        k_v2_add_bias_f32<<<(tot + 255) / 256, 256, 0, stream_>>>(out_f32, mat.bias, n, mat.rows);
#endif
        (void)tot;
    }
}

bool V2Engine::forward_body_(const int* d_ids, int n, bool want_logits, bool want_argmax, bool /*use_dev_pos*/) {
    const V2ArchSpec& a = model_->man.arch;
    const int H = a.hidden_size;
    const int I = a.intermediate_size;
    const int Q = a.n_heads * a.head_dim;
    const int KV = a.n_kv_heads * a.head_dim;
    const float eps = a.rms_norm_eps;
    const float post_eps = a.effective_post_norm_eps();
    const float attn_scale = a.effective_attn_scale();
    const int rope_dim = a.effective_rope_dim();
    const int act_type = a.is_geglu() ? 1 : 0;

    // 1. Token embeddings
    const void* emb_src = model_->embed_on_host ? d_embed_rows_ : model_->embed.p;
    const int* emb_idx = model_->embed_on_host ? d_iota_ : d_ids;
    if (model_->embed.code == 8) {
        strata::ling32::gpu::embed_s8k(static_cast<const uint8_t*>(emb_src), H, emb_idx, n, d_h_, stream_);
    } else {
#if defined(STRATA_USE_SYCL)
        syk::embed_f16(static_cast<const uint16_t*>(emb_src), H, emb_idx, n, d_h_, stream_);
#else
        k_v2_embed_f16<<<static_cast<unsigned>(n), 256, 0, stream_>>>(
            static_cast<const uint16_t*>(emb_src), H, emb_idx, d_h_);
#endif
    }
    if (a.embed_norm) {
#if defined(STRATA_USE_SYCL)
        syk::rmsnorm_noweight_f32(d_h_, eps, n, H, stream_);
#else
        k_v2_rmsnorm_noweight_f32<<<static_cast<unsigned>(n), 256, 0, stream_>>>(d_h_, eps, H);
#endif
    }
    if (a.embed_scale != 1.0f) {
        const int tot = n * H;
#if defined(STRATA_USE_SYCL)
        syk::scale_f32(d_h_, a.embed_scale, tot, stream_);
#else
        k_v2_scale_f32<<<(tot + 255) / 256, 256, 0, stream_>>>(d_h_, a.embed_scale, tot);
#endif
    }

    // 2. Transformer layers
    const bool is_mla = (a.attn_type == "mla");
    const int A_OUT = is_mla ? (a.n_heads * a.v_head_dim) : Q;
    const int8_t* s_h = model_->sign_for(H);
    const int8_t* s_q = model_->sign_for(A_OUT);
    const int8_t* s_i = model_->sign_for(I);
    const int8_t* s_mi = model_->sign_for(a.moe_intermediate_size);
    const int8_t* s_si = model_->sign_for(a.shared_intermediate_size);
    const int8_t* s_ql = model_->sign_for(a.q_lora_rank);
    auto* q8_buf = static_cast<strata::ling32::gpu::Q8Blk*>(d_q8_);
    const int router_kind = (a.router_type == "sigmoid_bias") ? 1 : 0;

    for (int il = 0; il < a.n_layers; ++il) {
        const V2LayerWeights& lw = model_->layers[static_cast<size_t>(il)];
        const V2KvCache& kvc = kv_[static_cast<size_t>(il)];

        // Pre-attention RMSNorm (+ fused forward RHT + planar Q8 for GQA all-RHT layers)
#if !defined(STRATA_USE_SYCL)
        const bool fuse_pre_attn_rht = !is_mla &&
            lw.q_proj.use_rht && lw.k_proj.use_rht && lw.v_proj.use_rht &&
            (!a.attn_gate || lw.attn_gate_proj.use_rht);
#else
        const bool fuse_pre_attn_rht = false;
#endif
        if (!fuse_pre_attn_rht) {
            strata::ling32::gpu::rmsnorm(d_h_, lw.input_norm, eps, d_x_, n, H, stream_);
        }

        if (is_mla) {
            const bool in_rht = lw.kv_a_proj.use_rht || (a.q_lora_rank > 0 ? lw.q_a_proj.use_rht : lw.q_proj.use_rht);
            const bool in_f32 = (n > 8) && in_rht && (lw.kv_a_proj.code == 4 || (a.q_lora_rank > 0 ? lw.q_a_proj.code == 4 : lw.q_proj.code == 4));
            if (in_rht) {
                if (in_f32) strata::q4lite::gpu::odce8_rht_b256(d_x_, s_h, d_rot_in_, n, H, 0, stream_);
#if !defined(STRATA_USE_SYCL)
                strata::q4lite::gpu::odce8_rht_b256_q8_planar(d_x_, s_h, d_xq_, d_xs_, n, H, stream_);
#else
                strata::q4lite::gpu::odce8_rht_b256_q8(d_x_, s_h, q8_buf, n, H, stream_);
#endif
            }
            run_linear_(lw.kv_a_proj, d_x_, q8_buf, in_f32 ? d_rot_in_ : nullptr, n, d_kva_);
            if (a.q_lora_rank > 0) {
                run_linear_(lw.q_a_proj, d_x_, q8_buf, in_f32 ? d_rot_in_ : nullptr, n, d_qa_);
                strata::ling32::gpu::rmsnorm(d_qa_, lw.q_a_norm, eps, d_qa_, n, a.q_lora_rank, stream_);
                const bool qb_f32 = (n > 8) && lw.q_b_proj.use_rht && (lw.q_b_proj.code == 4);
                if (lw.q_b_proj.use_rht) {
                    if (qb_f32) strata::q4lite::gpu::odce8_rht_b256(d_qa_, s_ql, d_rot_in_, n, a.q_lora_rank, 0, stream_);
#if !defined(STRATA_USE_SYCL)
                    strata::q4lite::gpu::odce8_rht_b256_q8_planar(d_qa_, s_ql, d_xq_, d_xs_, n, a.q_lora_rank, stream_);
#else
                    strata::q4lite::gpu::odce8_rht_b256_q8(d_qa_, s_ql, q8_buf, n, a.q_lora_rank, stream_);
#endif
                }
                run_linear_(lw.q_b_proj, d_qa_, q8_buf, qb_f32 ? d_rot_in_ : nullptr, n, d_q_);
            } else {
                run_linear_(lw.q_proj, d_x_, q8_buf, in_f32 ? d_rot_in_ : nullptr, n, d_q_);
            }
            V2RopeParams rp;
            rp.base = a.layer_rope_theta(il);
            rp.scale_kind = a.layer_rope_scale_kind(il);
            rp.factor = a.rope_scaling_factor;
            rp.orig_ctx = a.rope_orig_max_pos;
            rp.low_f = a.rope_low_freq_factor;
            rp.high_f = a.rope_high_freq_factor;
            rp.beta_fast = a.rope_yarn_beta_fast;
            rp.beta_slow = a.rope_yarn_beta_slow;
            launch_v2_mla_step(
                d_q_, d_kva_, lw.kv_a_norm, lw.mla_w_kb, lw.mla_w_vb,
                kvc.k_data, kvc.k_scale, d_q_abs_, d_o_lat_, d_attn_,
                d_pos_, n, a.n_heads, a.kv_lora_rank, a.qk_rope_head_dim,
                a.qk_nope_head_dim, a.v_head_dim, rp, eps,
                a.effective_mla_scale(), opts_.kv_format, stream_);
        } else {
            // Share forward RHT across Q, K, V (+ optional attn_gate_proj)
            const bool qkv_rht = lw.q_proj.use_rht || lw.k_proj.use_rht || lw.v_proj.use_rht ||
                                 (a.attn_gate && lw.attn_gate_proj.use_rht);
            if (fuse_pre_attn_rht) {
#if !defined(STRATA_USE_SYCL)
                strata::q4lite::gpu::odce8_rmsnorm_rht_b256_q8_planar(
                    d_h_, lw.input_norm, eps, s_h, d_xq_, d_xs_, n, H, stream_);
#endif
            } else if (qkv_rht) {
#if !defined(STRATA_USE_SYCL)
                strata::q4lite::gpu::odce8_rht_b256_q8_planar(d_x_, s_h, d_xq_, d_xs_, n, H, stream_);
#else
                strata::q4lite::gpu::odce8_rht_b256_q8(d_x_, s_h, q8_buf, n, H, stream_);
#endif
            }
            run_linear_(lw.q_proj, d_x_, q8_buf, nullptr, n, d_q_);
            run_linear_(lw.k_proj, d_x_, q8_buf, nullptr, n, d_k_);
            run_linear_(lw.v_proj, d_x_, q8_buf, nullptr, n, d_v_);
            if (a.attn_gate) {
                run_linear_(lw.attn_gate_proj, d_x_, q8_buf, nullptr, n, d_attn_gate_);
            }

            // QK-norm + NEOX RoPE + KV cache append + GQA Flash-Attention
            const int sw = a.layer_has_sliding_window(il) ? a.sliding_window : 0;
            const bool do_rope = !a.layer_is_nope(il);
            V2RopeParams rp;
            rp.base = a.layer_rope_theta(il);
            rp.scale_kind = a.layer_rope_scale_kind(il);
            rp.factor = a.rope_scaling_factor;
            rp.orig_ctx = a.rope_orig_max_pos;
            rp.low_f = a.rope_low_freq_factor;
            rp.high_f = a.rope_high_freq_factor;
            rp.beta_fast = a.rope_yarn_beta_fast;
            rp.beta_slow = a.rope_yarn_beta_slow;
            launch_v2_gqa_step(
                d_q_, d_k_, d_v_, lw.q_norm, lw.k_norm,
                kvc.k_data, kvc.v_data, kvc.k_scale, kvc.v_scale,
                d_attn_, d_pos_, kvc.kv_cap, n,
                a.n_heads, a.n_kv_heads, a.head_dim, rope_dim, rp, eps,
                attn_scale, a.attn_logit_softcap, sw, opts_.kv_format,
                a.qk_norm, do_rope, stream_);
#if !defined(STRATA_USE_SYCL)
            const bool fuse_o_gate_rht = a.attn_gate && lw.o_proj.use_rht;
#else
            const bool fuse_o_gate_rht = false;
#endif
            if (a.attn_gate && !fuse_o_gate_rht) {
                const int tot = n * Q;
#if defined(STRATA_USE_SYCL)
                syk::sigmoid_mul_inplace(d_attn_, d_attn_gate_, tot, stream_);
#else
                k_v2_sigmoid_mul_inplace<<<(tot + 255) / 256, 256, 0, stream_>>>(d_attn_, d_attn_gate_, tot);
#endif
            }
        }

        // Output projection
        if (lw.o_proj.use_rht) {
#if !defined(STRATA_USE_SYCL)
            if (!is_mla && a.attn_gate) {
                strata::q4lite::gpu::odce8_sigmoid_mul_rht_b256_q8_planar(
                    d_attn_, d_attn_gate_, s_q, d_xq_, d_xs_, n, A_OUT, stream_);
            } else {
                strata::q4lite::gpu::odce8_rht_b256_q8_planar(d_attn_, s_q, d_xq_, d_xs_, n, A_OUT, stream_);
            }
#else
            strata::q4lite::gpu::odce8_rht_b256_q8(d_attn_, s_q, q8_buf, n, A_OUT, stream_);
#endif
        }
        run_linear_(lw.o_proj, d_attn_, q8_buf, nullptr, n, d_o_);

        if (a.post_norm && lw.post_attn_norm != nullptr) {
            strata::ling32::gpu::rmsnorm(d_o_, lw.post_attn_norm, post_eps, d_o_, n, H, stream_);
        }
        // Pre-FFN residual add + RMSNorm (+ fused forward RHT + planar Q8 for dense all-RHT layers)
        const float* ffn_norm = lw.pre_ffn_norm ? lw.pre_ffn_norm : lw.post_attn_norm;
#if !defined(STRATA_USE_SYCL)
        const bool fuse_post_attn_ffn_rht = !lw.is_moe && lw.gate_proj.use_rht && lw.up_proj.use_rht;
#else
        const bool fuse_post_attn_ffn_rht = false;
#endif
        if (fuse_post_attn_ffn_rht) {
#if !defined(STRATA_USE_SYCL)
            strata::q4lite::gpu::odce8_add_rmsnorm_rht_b256_q8_planar(
                d_h_, d_o_, ffn_norm, eps, s_h, d_xq_, d_xs_, n, H, stream_);
#endif
        } else {
#if defined(STRATA_USE_SYCL)
            syk::add_f32(d_h_, d_o_, n * H, stream_);
#else
            k_v2_add_f32<<<(n * H + 255) / 256, 256, 0, stream_>>>(d_h_, d_o_, n * H);
#endif
            strata::ling32::gpu::rmsnorm(d_h_, ffn_norm, eps, d_x_, n, H, stream_);
        }

        if (lw.is_moe) {
#if defined(STRATA_USE_SYCL)
            syk::f32_linear(lw.router_w, a.n_experts, H, d_x_, n, d_router_logits_, stream_);
#else
            const dim3 rgrid(static_cast<unsigned>((a.n_experts + 7) / 8), static_cast<unsigned>(n), 1u);
            k_v2_f32_linear<<<rgrid, 256, 0, stream_>>>(lw.router_w, a.n_experts, H, d_x_, n, d_router_logits_);
#endif
            strata::q4lite::gpu::odce8_v2_moe_router(
                d_router_logits_, lw.exp_bias, n, a.n_experts, a.top_k,
                router_kind, a.norm_topk_prob ? 1 : 0, a.routed_scaling_factor,
                a.n_group, a.topk_group, d_topk_ids_, d_topk_wts_, stream_);

            strata::q4lite::gpu::odce8_rht_b256_q8(d_x_, s_h, q8_buf, n, H, stream_);
            strata::q4lite::gpu::odce8_v2_moe_gu_q8(
                model_->moe_slab_base, lw.moe_descs, lw.moe_gu_code_mask,
                d_topk_ids_, q8_buf, n, a.top_k, H, a.moe_intermediate_size, d_moe_gu_, stream_);
            strata::q4lite::gpu::odce8_v2_moe_act_rht_q8(
                d_moe_gu_, s_mi, static_cast<strata::ling32::gpu::Q8Blk*>(d_moe_act_q8_),
                n * a.top_k, a.moe_intermediate_size, act_type, stream_);
            strata::q4lite::gpu::odce8_v2_moe_dn_q8(
                model_->moe_slab_base, lw.moe_descs, lw.moe_dn_code_mask,
                d_topk_ids_, static_cast<strata::ling32::gpu::Q8Blk*>(d_moe_act_q8_),
                n, a.top_k, H, a.moe_intermediate_size, d_moe_dn_, stream_);
            strata::q4lite::gpu::odce8_v2_moe_merge_inv_rht(
                d_moe_dn_, d_topk_wts_, s_h, d_ffn_, n, a.top_k, H, stream_);

            if (lw.has_shared_exp) {
                const bool sgu_f32 = (n > 8) && (lw.sh_gate_proj.use_rht || lw.sh_up_proj.use_rht) &&
                                     (lw.sh_gate_proj.code == 4 || lw.sh_up_proj.code == 4);
                if (sgu_f32) strata::q4lite::gpu::odce8_rht_b256(d_x_, s_h, d_rot_in_, n, H, 0, stream_);
#if !defined(STRATA_USE_SYCL)
                if (lw.sh_gate_proj.use_rht || lw.sh_up_proj.use_rht) {
                    strata::q4lite::gpu::odce8_rht_b256_q8_planar(d_x_, s_h, d_xq_, d_xs_, n, H, stream_);
                }
#endif
                run_linear_(lw.sh_gate_proj, d_x_, q8_buf, sgu_f32 ? d_rot_in_ : nullptr, n, d_sh_gate_);
                run_linear_(lw.sh_up_proj, d_x_, q8_buf, sgu_f32 ? d_rot_in_ : nullptr, n, d_sh_up_);
#if defined(STRATA_USE_SYCL)
                syk::act_mul_f32(d_sh_gate_, d_sh_up_, d_sh_act_, n * a.shared_intermediate_size, act_type, stream_);
#else
                k_v2_act_mul_f32<<<(n * a.shared_intermediate_size + 255) / 256, 256, 0, stream_>>>(
                    d_sh_gate_, d_sh_up_, d_sh_act_, n * a.shared_intermediate_size, act_type);
#endif
                const bool sdn_f32 = (n > 8) && lw.sh_down_proj.use_rht && (lw.sh_down_proj.code == 4);
                if (lw.sh_down_proj.use_rht) {
                    if (sdn_f32) strata::q4lite::gpu::odce8_rht_b256(d_sh_act_, s_si, d_rot_in_, n, a.shared_intermediate_size, 0, stream_);
#if !defined(STRATA_USE_SYCL)
                    strata::q4lite::gpu::odce8_rht_b256_q8_planar(d_sh_act_, s_si, d_xq_, d_xs_, n, a.shared_intermediate_size, stream_);
#else
                    strata::q4lite::gpu::odce8_rht_b256_q8(d_sh_act_, s_si, q8_buf, n, a.shared_intermediate_size, stream_);
#endif
                }
                run_linear_(lw.sh_down_proj, d_sh_act_, q8_buf, sdn_f32 ? d_rot_in_ : nullptr, n, d_o_);
#if defined(STRATA_USE_SYCL)
                syk::add_f32(d_ffn_, d_o_, n * H, stream_);
#else
                k_v2_add_f32<<<(n * H + 255) / 256, 256, 0, stream_>>>(d_ffn_, d_o_, n * H);
#endif
            }
        } else {
            // Share forward RHT across gate & up
            const bool gu_rht = lw.gate_proj.use_rht || lw.up_proj.use_rht;
            if (!fuse_post_attn_ffn_rht && gu_rht) {
#if !defined(STRATA_USE_SYCL)
                strata::q4lite::gpu::odce8_rht_b256_q8_planar(d_x_, s_h, d_xq_, d_xs_, n, H, stream_);
#else
                strata::q4lite::gpu::odce8_rht_b256_q8(d_x_, s_h, q8_buf, n, H, stream_);
#endif
            }
            static const bool fused_ffn = [] {
                const char* e = std::getenv("STRATA_V2_FUSED_FFN_RHT");
                return !(e && e[0] == '0');
            }();
            const bool can_fuse_ffn = fused_ffn &&
                lw.gate_proj.use_rht && lw.up_proj.use_rht && lw.down_proj.use_rht &&
                lw.gate_proj.bias == nullptr && lw.up_proj.bias == nullptr &&
                (I % 256) == 0;
            if (can_fuse_ffn) {
                // Skip both inverse RHTs + FP32 SwiGLU + forward RHT: fuse directly into planar x_q/x_sc!
#if !defined(STRATA_USE_SYCL)
                strata::q4lite::gpu::odce8_dense_gemv_q8_planar(
                    static_cast<const uint8_t*>(lw.gate_proj.p), lw.gate_proj.code, lw.gate_proj.rows, lw.gate_proj.cols,
                    d_xq_, d_xs_, n, d_gate_, lw.gate_proj.rows, false, stream_);
                strata::q4lite::gpu::odce8_dense_gemv_q8_planar(
                    static_cast<const uint8_t*>(lw.up_proj.p), lw.up_proj.code, lw.up_proj.rows, lw.up_proj.cols,
                    d_xq_, d_xs_, n, d_up_, lw.up_proj.rows, false, stream_);
                strata::q4lite::gpu::odce8_v2_dense_act_rht_q8_planar(
                    d_gate_, d_up_, s_i, d_xq_, d_xs_, n, I, act_type, stream_);
#else
                strata::q4lite::gpu::odce8_dense_gemv_q8(
                    static_cast<const uint8_t*>(lw.gate_proj.p), lw.gate_proj.code, lw.gate_proj.rows, lw.gate_proj.cols,
                    q8_buf, n, d_gate_, lw.gate_proj.rows, false, stream_);
                strata::q4lite::gpu::odce8_dense_gemv_q8(
                    static_cast<const uint8_t*>(lw.up_proj.p), lw.up_proj.code, lw.up_proj.rows, lw.up_proj.cols,
                    q8_buf, n, d_up_, lw.up_proj.rows, false, stream_);
                strata::q4lite::gpu::odce8_v2_dense_act_rht_q8(
                    d_gate_, d_up_, s_i, q8_buf, n, I, act_type, stream_);
#endif
            } else {
                run_linear_(lw.gate_proj, d_x_, q8_buf, nullptr, n, d_gate_);
                run_linear_(lw.up_proj, d_x_, q8_buf, nullptr, n, d_up_);
#if defined(STRATA_USE_SYCL)
                syk::act_mul_f32(d_gate_, d_up_, d_act_, n * I, act_type, stream_);
#else
                k_v2_act_mul_f32<<<(n * I + 255) / 256, 256, 0, stream_>>>(d_gate_, d_up_, d_act_, n * I, act_type);
#endif
                if (lw.down_proj.use_rht) {
#if !defined(STRATA_USE_SYCL)
                    strata::q4lite::gpu::odce8_rht_b256_q8_planar(d_act_, s_i, d_xq_, d_xs_, n, I, stream_);
#else
                    strata::q4lite::gpu::odce8_rht_b256_q8(d_act_, s_i, q8_buf, n, I, stream_);
#endif
                }
            }
            run_linear_(lw.down_proj, d_act_, q8_buf, nullptr, n, d_ffn_);
        }

        if (a.post_norm && lw.post_ffn_norm != nullptr) {
            strata::ling32::gpu::rmsnorm(d_ffn_, lw.post_ffn_norm, post_eps, d_ffn_, n, H, stream_);
        }
#if defined(STRATA_USE_SYCL)
        syk::add_f32(d_h_, d_ffn_, n * H, stream_);
#else
        k_v2_add_f32<<<(n * H + 255) / 256, 256, 0, stream_>>>(d_h_, d_ffn_, n * H);
#endif
    }

    // 3. Final norm + lm_head on LAST token only (when requested)
    if (want_logits || want_argmax) {
        const float* h_last = d_h_ + static_cast<size_t>(n - 1) * H;
#if !defined(STRATA_USE_SYCL)
        if (!want_logits && want_argmax && a.logit_scale > 0.0f && a.final_logit_softcap >= 0.0f &&
            vhead_bp_.valid() && vhead_sc_.arena != nullptr) {
            strata::ling32::gpu::rmsnorm(h_last, model_->output_norm, eps, d_x_, 1, H, stream_);
            strata::q4lite::gpu::bw_vhead_argmax_gen(vhead_bp_, vhead_sc_, d_x_, d_argmax_, stream_,
                                                     a.logit_scale, a.final_logit_softcap);
        } else
#endif
        {
#if !defined(STRATA_USE_SYCL)
            if (model_->lm_head.use_rht) {
                const int8_t* s_h = model_->sign_for(H);
                strata::q4lite::gpu::odce8_rmsnorm_rht_b256_q8_planar(
                    h_last, model_->output_norm, eps, s_h, d_xq_, d_xs_, 1, H, stream_);
            } else {
                strata::ling32::gpu::rmsnorm(h_last, model_->output_norm, eps, d_x_, 1, H, stream_);
            }
            run_linear_(model_->lm_head, d_x_, d_q8_, nullptr, 1, d_logits_);
            if (!want_logits && want_argmax) {
                k_v2_batched_argmax_stage1<<<dim3(64, 1, 1), 256, 0, stream_>>>(
                    d_logits_, vocab_, a.logit_scale, a.final_logit_softcap, d_argmax_val_tmp_, d_argmax_idx_tmp_);
                k_v2_batched_argmax_stage2<<<1, 64, 0, stream_>>>(
                    d_argmax_val_tmp_, d_argmax_idx_tmp_, d_argmax_);
            } else {
                if (a.logit_scale != 1.0f || a.final_logit_softcap > 0.0f) {
                    k_v2_scale_softcap_f32<<<(vocab_ + 255) / 256, 256, 0, stream_>>>(
                        d_logits_, a.logit_scale, a.final_logit_softcap, vocab_);
                }
                if (want_argmax) {
                    k_v2_batched_argmax_stage1<<<dim3(64, 1, 1), 256, 0, stream_>>>(
                        d_logits_, vocab_, 1.0f, 0.0f, d_argmax_val_tmp_, d_argmax_idx_tmp_);
                    k_v2_batched_argmax_stage2<<<1, 64, 0, stream_>>>(
                        d_argmax_val_tmp_, d_argmax_idx_tmp_, d_argmax_);
                }
            }
#else
            strata::ling32::gpu::rmsnorm(h_last, model_->output_norm, eps, d_x_, 1, H, stream_);
            if (model_->lm_head.use_rht) {
                const int8_t* s_h = model_->sign_for(H);
                auto* q8_buf = static_cast<strata::ling32::gpu::Q8Blk*>(d_q8_);
                strata::q4lite::gpu::odce8_rht_b256_q8(d_x_, s_h, q8_buf, 1, H, stream_);
            }
            run_linear_(model_->lm_head, d_x_, d_q8_, nullptr, 1, d_logits_);
            if (a.logit_scale != 1.0f || a.final_logit_softcap > 0.0f) {
                syk::scale_softcap_f32(d_logits_, a.logit_scale, a.final_logit_softcap, vocab_, stream_);
            }
            if (want_argmax) {
                syk::argmax_f32(d_logits_, vocab_, d_argmax_, stream_);
            }
#endif
        }
    }

    // Advance device position counter
#if defined(STRATA_USE_SYCL)
    syk::inc_pos(d_pos_, n, stream_);
#else
    k_v2_inc_pos<<<1, 1, 0, stream_>>>(d_pos_, n);
#endif
    return true;
}

void V2Engine::rewind_pos(int new_pos) {
    if (new_pos < 0) new_pos = 0;
    if (new_pos > opts_.max_ctx) new_pos = opts_.max_ctx;
    pos_host_ = new_pos;
    if (d_pos_) {
        cudaMemcpyAsync(d_pos_, &pos_host_, sizeof(int), cudaMemcpyHostToDevice, stream_);
    }
}

bool V2Engine::verify_window_greedy(const int* ids_host, int n, int* argmax_out, std::string& err) {
    if (!model_ || n < 2 || n > kMaxVerifyN || n > opts_.max_tokens) {
        err = "v2 verify_window_greedy invalid n=" + std::to_string(n);
        return false;
    }
    if (pos_host_ + n > opts_.max_ctx) {
        err = "v2 verify_window_greedy exceeds max_ctx=" + std::to_string(opts_.max_ctx);
        return false;
    }
    if (model_->embed_on_host) {
        const size_t rb = model_->embed_row_bytes;
        const uint8_t* tbl = model_->embed_host_buf.data();
        const int max_id = model_->embed.rows - 1;
        for (int i = 0; i < n; ++i) {
            const int tid = std::max(0, std::min(max_id, ids_host[i]));
            std::memcpy(h_embed_stage_ + static_cast<size_t>(i) * rb, tbl + static_cast<size_t>(tid) * rb, rb);
        }
        if (cudaMemcpyAsync(d_embed_rows_, h_embed_stage_, static_cast<size_t>(n) * rb, cudaMemcpyHostToDevice, stream_) != cudaSuccess) {
            err = "v2 verify H2D host-embed failed";
            return false;
        }
    }
    if (cudaMemcpyAsync(d_ids_, ids_host, static_cast<size_t>(n) * sizeof(int), cudaMemcpyHostToDevice, stream_) != cudaSuccess ||
        cudaMemcpyAsync(d_pos_, &pos_host_, sizeof(int), cudaMemcpyHostToDevice, stream_) != cudaSuccess) {
        err = "v2 verify H2D ids/pos failed";
        return false;
    }
    if (!forward_body_(d_ids_, n, false, false, false)) {
        err = "v2 verify forward_body_ failed";
        return false;
    }
    const V2ArchSpec& a = model_->man.arch;
    const int H = a.hidden_size;
    const float eps = a.rms_norm_eps;
#if !defined(STRATA_USE_SYCL)
    if (model_->lm_head.use_rht) {
        const int8_t* s_h = model_->sign_for(H);
        strata::q4lite::gpu::odce8_rmsnorm_rht_b256_q8_planar(
            d_h_, model_->output_norm, eps, s_h, d_xq_, d_xs_, n, H, stream_);
    } else {
        strata::ling32::gpu::rmsnorm(d_h_, model_->output_norm, eps, d_x_, n, H, stream_);
    }
    run_linear_(model_->lm_head, d_x_, d_q8_, nullptr, n, d_logits_);
    k_v2_batched_argmax_stage1<<<dim3(64, static_cast<unsigned>(n), 1), 256, 0, stream_>>>(
        d_logits_, vocab_, a.logit_scale, a.final_logit_softcap, d_argmax_val_tmp_, d_argmax_idx_tmp_);
    k_v2_batched_argmax_stage2<<<static_cast<unsigned>(n), 64, 0, stream_>>>(
        d_argmax_val_tmp_, d_argmax_idx_tmp_, d_argmax_);
#else
    strata::ling32::gpu::rmsnorm(d_h_, model_->output_norm, eps, d_x_, n, H, stream_);
    if (model_->lm_head.use_rht) {
        const int8_t* s_h = model_->sign_for(H);
        auto* q8_buf = static_cast<strata::ling32::gpu::Q8Blk*>(d_q8_);
        strata::q4lite::gpu::odce8_rht_b256_q8(d_x_, s_h, q8_buf, n, H, stream_);
    }
    run_linear_(model_->lm_head, d_x_, d_q8_, nullptr, n, d_logits_);
    if (a.logit_scale != 1.0f || a.final_logit_softcap > 0.0f) {
        syk::scale_softcap_f32(d_logits_, a.logit_scale, a.final_logit_softcap, n * vocab_, stream_);
    }
    for (int i = 0; i < n; ++i) {
        syk::argmax_f32(d_logits_ + static_cast<size_t>(i) * vocab_, vocab_, d_argmax_ + i, stream_);
    }
#endif
    if (cudaMemcpyAsync(argmax_out, d_argmax_, static_cast<size_t>(n) * sizeof(int), cudaMemcpyDeviceToHost, stream_) != cudaSuccess ||
        cudaStreamSynchronize(stream_) != cudaSuccess) {
        err = "v2 verify D2H argmax failed";
        return false;
    }
    pos_host_ += n;
    return true;
}

bool V2Engine::forward(const int* ids_host, int n, float* logits_out, std::string& err, int* argmax_out) {
    if (n <= 0 || n > opts_.max_tokens) {
        err = "v2 forward invalid n=" + std::to_string(n);
        return false;
    }
    if (pos_host_ + n > opts_.max_ctx) {
        err = "v2 forward exceeds max_ctx=" + std::to_string(opts_.max_ctx);
        return false;
    }
    const bool want_logits = (logits_out != nullptr);
    const bool want_argmax = (argmax_out != nullptr);

    // Copy input token ids H2D (and host-embed rows when embed_on_host is enabled)
    if (model_->embed_on_host) {
        const size_t rb = model_->embed_row_bytes;
        const uint8_t* tbl = model_->embed_host_buf.data();
        const int max_id = model_->embed.rows - 1;
        for (int i = 0; i < n; ++i) {
            const int tid = std::max(0, std::min(max_id, ids_host[i]));
            std::memcpy(h_embed_stage_ + static_cast<size_t>(i) * rb, tbl + static_cast<size_t>(tid) * rb, rb);
        }
        if (cudaMemcpyAsync(d_embed_rows_, h_embed_stage_, static_cast<size_t>(n) * rb, cudaMemcpyHostToDevice, stream_) != cudaSuccess) {
            err = "v2 H2D host-embed rows failed";
            return false;
        }
    }
    if (cudaMemcpyAsync(d_ids_, ids_host, static_cast<size_t>(n) * sizeof(int), cudaMemcpyHostToDevice, stream_) != cudaSuccess) {
        err = "v2 H2D ids failed";
        return false;
    }

    // HIP/CUDA Graph capture for N == 1 greedy decode (zero Python/host kernel-launch overhead)
    const bool env_no_graph = (std::getenv("STRATA_V2_NO_GRAPH") && std::getenv("STRATA_V2_NO_GRAPH")[0] == '1');
#if defined(STRATA_USE_SYCL)
    const bool can_graph = false;
#else
    const bool can_graph = opts_.use_graphs && !env_no_graph && !graph_failed_ && (n == 1) && want_argmax && !want_logits;
#endif

    if (can_graph) {
        if (!decode_graph_exec_) {
            const cudaError_t cap_b = cudaStreamBeginCapture(stream_, cudaStreamCaptureModeGlobal);
            if (cap_b == cudaSuccess) {
                forward_body_(d_ids_, 1, false, true, true);
                const cudaError_t cap_e = cudaStreamEndCapture(stream_, &decode_graph_);
                if (cap_e == cudaSuccess && decode_graph_ != nullptr) {
                    const cudaError_t inst = cudaGraphInstantiate(&decode_graph_exec_, decode_graph_, 0);
                    if (inst != cudaSuccess) {
                        std::fprintf(stderr, "strata-v2: note: graph instantiate failed (%s), falling back to eager\n",
                                     cudaGetErrorString(inst));
                        destroy_graph_();
                        graph_failed_ = true;
                        cudaGetLastError();
                    }
                } else {
                    std::fprintf(stderr, "strata-v2: note: graph capture failed (%s), falling back to eager\n",
                                 cudaGetErrorString(cap_e));
                    destroy_graph_();
                    graph_failed_ = true;
                    cudaGetLastError();
                }
            } else {
                graph_failed_ = true;
                cudaGetLastError();
            }
            if (!decode_graph_exec_) {
                (void)cudaGetLastError();
                forward_body_(d_ids_, 1, false, true, true);
                const cudaError_t ke = cudaGetLastError();
                if (ke != cudaSuccess) {
                    err = std::string("v2 kernel launch failed: ") + cudaGetErrorString(ke);
                    return false;
                }
            } else {
                const cudaError_t le = cudaGraphLaunch(decode_graph_exec_, stream_);
                if (le != cudaSuccess) {
                    err = std::string("v2 graph launch failed: ") + cudaGetErrorString(le);
                    return false;
                }
            }
        } else {
            const cudaError_t le = cudaGraphLaunch(decode_graph_exec_, stream_);
            if (le != cudaSuccess) {
                err = std::string("v2 graph launch failed: ") + cudaGetErrorString(le);
                return false;
            }
        }
    } else {
        (void)cudaGetLastError();
        forward_body_(d_ids_, n, want_logits, want_argmax, true);
        const cudaError_t ke = cudaGetLastError();
        if (ke != cudaSuccess) {
            err = std::string("v2 kernel launch failed: ") + cudaGetErrorString(ke);
            return false;
        }
    }

    if (want_argmax) {
        if (cudaMemcpyAsync(argmax_out, d_argmax_, sizeof(int), cudaMemcpyDeviceToHost, stream_) != cudaSuccess) {
            err = "v2 D2H argmax failed";
            return false;
        }
    }
    if (want_logits) {
        if (cudaMemcpyAsync(logits_out, d_logits_, static_cast<size_t>(vocab_) * sizeof(float), cudaMemcpyDeviceToHost, stream_) != cudaSuccess) {
            err = "v2 D2H logits failed";
            return false;
        }
    }
    const cudaError_t se = cudaStreamSynchronize(stream_);
    if (se != cudaSuccess) {
        err = std::string("v2 stream sync failed: ") + cudaGetErrorString(se);
        return false;
    }
    pos_host_ += n;
    return true;
}

// ============================================================================
// Minimal sampling & CLI / --serve helpers
// ============================================================================

namespace {

std::vector<int> v2_parse_ids(const std::string& s) {
    std::vector<int> v;
    size_t i = 0;
    while (i < s.size()) {
        while (i < s.size() && (s[i] == ',' || s[i] == ' ' || s[i] == '\t' || s[i] == '\r' || s[i] == '\n')) ++i;
        if (i >= s.size()) break;
        char* e = nullptr;
        const long x = std::strtol(s.c_str() + i, &e, 10);
        if (e == s.c_str() + i) break;
        v.push_back(static_cast<int>(x));
        i = static_cast<size_t>(e - s.c_str());
    }
    return v;
}

int v2_sample_logits(const float* lg, int V, float temp, float top_p, int top_k, std::mt19937_64& rng) {
    if (temp <= 0.0f) {
        int best = 0;
        for (int i = 1; i < V; ++i) {
            if (lg[i] > lg[best]) best = i;
        }
        return best;
    }
    const int k = std::max(1, std::min(V, top_k <= 0 ? 64 : top_k));
    std::vector<int> idx(static_cast<size_t>(V));
    std::iota(idx.begin(), idx.end(), 0);
    std::partial_sort(idx.begin(), idx.begin() + k, idx.end(),
                      [&](int a, int b) { return lg[a] > lg[b]; });
    std::vector<float> probs(static_cast<size_t>(k));
    const float max_l = lg[idx[0]];
    float sum = 0.0f;
    for (int i = 0; i < k; ++i) {
        probs[static_cast<size_t>(i)] = std::exp((lg[idx[i]] - max_l) / temp);
        sum += probs[static_cast<size_t>(i)];
    }
    for (int i = 0; i < k; ++i) probs[static_cast<size_t>(i)] /= std::max(1e-12f, sum);
    int keep = k;
    if (top_p > 0.0f && top_p < 1.0f) {
        float cum = 0.0f;
        for (int i = 0; i < k; ++i) {
            cum += probs[static_cast<size_t>(i)];
            if (cum >= top_p) {
                keep = i + 1;
                break;
            }
        }
    }
    float keep_sum = 0.0f;
    for (int i = 0; i < keep; ++i) keep_sum += probs[static_cast<size_t>(i)];
    std::uniform_real_distribution<float> dist(0.0f, keep_sum);
    float r = dist(rng);
    for (int i = 0; i < keep; ++i) {
        r -= probs[static_cast<size_t>(i)];
        if (r <= 0.0f) return idx[static_cast<size_t>(i)];
    }
    return idx[static_cast<size_t>(keep - 1)];
}

int v2_serve_loop(V2Engine& eng, const V2Model& model, const V2CliOpts& o) {
    // Use q4_main's pre-redirected protocol stream when present, else redirect stdout->stderr once
    FILE* proto_f = o.proto_out;
    if (!proto_f) {
        const int saved_out = V2_DUP(V2_FILENO(stdout));
        if (saved_out >= 0) {
            V2_DUP2(V2_FILENO(stderr), V2_FILENO(stdout));
            proto_f = V2_FDOPEN(saved_out, "w");
        }
        if (!proto_f) proto_f = stdout;
    }

    auto proto = [&](const char* fmt, ...) {
        char buf[2048];
        va_list ap;
        va_start(ap, fmt);
        std::vsnprintf(buf, sizeof(buf), fmt, ap);
        va_end(ap);
        std::fputs(buf, proto_f);
        std::fputc('\n', proto_f);
        std::fflush(proto_f);
    };

    std::string base = o.model;
    const size_t sl = base.find_last_of("/\\");
    if (sl != std::string::npos) base = base.substr(sl + 1);
    for (char& ch : base) if (ch == ' ') ch = '_';
    const char* kv_name = (o.kv_format == 1) ? "int8" : (o.kv_format == 4) ? "q4_0" : "fp16";
#if defined(STRATA_USE_HIP)
    const char* backend = "hip";
#else
    const char* backend = "cuda";
#endif

    std::vector<int> eos = v2_parse_ids(o.eos_csv);
    if (eos.empty() && model.man.arch.eos_token_id > 0) eos.push_back(model.man.arch.eos_token_id);

    proto("INFO engine=strata-v2-serve-0 arch=%s backend=%s model=%s layers=%d vocab=%d chunk=%d session_reuse=1 tier=A kv=%s spec=off images=0 loop=0",
          model.man.arch.family.c_str(), backend, base.c_str(),
          model.man.arch.n_layers, eng.vocab(), o.max_tokens, kv_name);
    proto("READY %d stop", eng.max_ctx());

    struct InputState {
        std::atomic<bool> stop{false};
        std::mutex mu;
        std::condition_variable cv;
        std::deque<std::string> lines;
        bool eof = false;
    };
    auto st = std::make_shared<InputState>();
    std::thread([st] {
        std::string line;
        while (std::getline(std::cin, line)) {
            while (!line.empty() && (line.back() == '\r' || line.back() == '\n')) line.pop_back();
            if (line == "STOP") {
                st->stop.store(true);
                continue;
            }
            const bool quit = (line == "QUIT");
            std::lock_guard<std::mutex> lk(st->mu);
            st->lines.push_back(std::move(line));
            st->cv.notify_one();
            if (quit) break;
        }
        std::lock_guard<std::mutex> lk(st->mu);
        st->eof = true;
        st->cv.notify_all();
    }).detach();

    std::vector<float> logits(static_cast<size_t>(eng.vocab()));
    std::string line;
    for (;;) {
        {
            std::unique_lock<std::mutex> lk(st->mu);
            st->cv.wait(lk, [&] { return !st->lines.empty() || st->eof; });
            if (st->lines.empty()) break;
            line = std::move(st->lines.front());
            st->lines.pop_front();
        }
        if (line == "QUIT") break;
        if (line.empty()) continue;

        // Parse GEN <max_new> [k=v ...] <ids>
        std::vector<std::string> w;
        size_t i = 0;
        while (i < line.size()) {
            while (i < line.size() && line[i] == ' ') ++i;
            size_t j = i;
            while (j < line.size() && line[j] != ' ') ++j;
            if (j > i) w.push_back(line.substr(i, j - i));
            i = j;
        }
        if (w.size() < 3 || w[0] != "GEN") {
            proto("ERR expected: GEN <max_new> [key=value ...] <ids>");
            continue;
        }
        int max_new = std::atoi(w[1].c_str());
        float temp = 0.0f, top_p = 1.0f;
        int top_k = 64;
        uint64_t seed = 0;
        for (size_t k = 2; k + 1 < w.size(); ++k) {
            const size_t eq = w[k].find('=');
            if (eq == std::string::npos) continue;
            const std::string key = w[k].substr(0, eq), val = w[k].substr(eq + 1);
            if (key == "temperature") temp = static_cast<float>(std::atof(val.c_str()));
            else if (key == "top_p") top_p = static_cast<float>(std::atof(val.c_str()));
            else if (key == "top_k") top_k = std::atoi(val.c_str());
            else if (key == "seed") seed = static_cast<uint64_t>(std::strtoull(val.c_str(), nullptr, 10));
        }
        std::vector<int> ids = v2_parse_ids(w.back());
        if (ids.empty()) {
            proto("ERR empty prompt ids");
            continue;
        }
        if (static_cast<int>(ids.size()) > eng.max_ctx()) {
            proto("ERR prompt length %zu exceeds max_ctx %d", ids.size(), eng.max_ctx());
            continue;
        }
        st->stop.store(false);
        eng.reset();

        const auto t_pp0 = std::chrono::steady_clock::now();
        int next_tok = 0;
        std::string err;
        size_t done = 0;
        bool failed = false;
        while (done < ids.size()) {
            const int chunk = static_cast<int>(std::min<size_t>(o.max_tokens, ids.size() - done));
            const bool last = (done + chunk == ids.size());
            const auto tc0 = std::chrono::steady_clock::now();
            if (last && temp > 0.0f) {
                if (!eng.forward(ids.data() + done, chunk, logits.data(), err, nullptr)) { failed = true; break; }
                std::mt19937_64 rng(seed);
                next_tok = v2_sample_logits(logits.data(), eng.vocab(), temp, top_p, top_k, rng);
            } else {
                if (!eng.forward(ids.data() + done, chunk, nullptr, err, last ? &next_tok : nullptr)) { failed = true; break; }
            }
            done += static_cast<size_t>(chunk);
            const double cms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tc0).count();
            proto("PP %zu %zu %.2f %.1f", done, ids.size(), cms, (cms > 0.0) ? (chunk * 1000.0 / cms) : 0.0);
        }
        if (failed) {
            proto("ERR forward: %s", err.c_str());
            std::fflush(proto_f);
            std::_Exit(1);
        }
        const double pp_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_pp0).count();

        const auto t_dg0 = std::chrono::steady_clock::now();
        std::mt19937_64 rng(seed ^ 0x9E3779B97F4A7C15ULL);
        int made = 0;
        const char* why = "length";
        for (int g = 0; g < max_new; ++g) {
            if (st->stop.load()) { why = "cancel"; break; }
            proto("T %d", next_tok);
            ++made;
            bool is_eos = false;
            for (int e : eos) if (e == next_tok) { is_eos = true; break; }
            if (is_eos) { why = "stop"; break; }
            if (g + 1 >= max_new || eng.pos() >= eng.max_ctx()) break;
            int nxt = 0;
            if (temp > 0.0f) {
                if (!eng.forward(&next_tok, 1, logits.data(), err, nullptr)) { failed = true; break; }
                nxt = v2_sample_logits(logits.data(), eng.vocab(), temp, top_p, top_k, rng);
            } else {
                if (!eng.forward(&next_tok, 1, nullptr, err, &nxt)) { failed = true; break; }
            }
            next_tok = nxt;
        }
        if (failed) {
            proto("ERR forward: %s", err.c_str());
            std::fflush(proto_f);
            std::_Exit(1);
        }
        const double dg_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_dg0).count();
        const double pp_tps = (pp_ms > 0.0) ? (static_cast<double>(ids.size()) * 1000.0 / pp_ms) : 0.0;
        const double dg_tps = (dg_ms > 0.0 && made > 1) ? (static_cast<double>(made - 1) * 1000.0 / dg_ms) : 0.0;
        proto("STAT prefetch_hit=0 h2d_mb_per_tok=0.0 ssd_mb_per_tok=0 decode_tps=%.2f prefill_tps=%.2f", dg_tps, pp_tps);
        proto("DONE %d %zu %.2f %.2f %s 0 0 0 0 0", made, ids.size(), pp_ms, dg_ms, why);
    }
    return 0;
}

}  // namespace

int v2_run_cli(const V2CliOpts& o) {
    if (o.info) {
        strata::artifact::StrataFileReader r;
        std::string err;
        if (!r.open(o.model, err)) { std::fprintf(stderr, "v2 open: %s\n", err.c_str()); return 1; }
        if (o.verify) {
            if (!r.verify_all_sections(err)) {
                std::fprintf(stderr, "v2 sha256 verify FAILED: %s\n", err.c_str());
                return 1;
            }
        }
        V2Manifest man;
        if (!parse_v2_manifest(r.manifest_json(), man, err)) { std::fprintf(stderr, "v2 manifest: %s\n", err.c_str()); return 1; }
        const V2ArchSpec& a = man.arch;
        std::map<std::string, int> fmts;
        for (const auto& t : man.trunk_tensors) fmts[t.format]++;
        std::printf("strata-v2 info: model=%s tier=%s family=%s schema_version=2\n",
                    man.model_name.c_str(), man.tier.c_str(), a.family.c_str());
        std::printf("  arch: layers=%d H=%d I=%d attn=%s heads=%d/%dx%d ffn=%s norm=%s qk_norm=%d post_norm=%d tied=%d rht_b=%d file=%.3f GB\n",
                    a.n_layers, a.hidden_size, a.intermediate_size, a.attn_type.c_str(),
                    a.n_heads, a.n_kv_heads, a.head_dim,
                    a.ffn_type.c_str(), a.norm_type.c_str(), a.qk_norm ? 1 : 0, a.post_norm ? 1 : 0,
                    a.tie_word_embeddings ? 1 : 0, man.odce8_rht ? man.odce8_rht_block_size : 0,
                    static_cast<double>(r.file_size()) / 1e9);
        if (a.is_moe) {
            std::printf("  moe: E=%d top_k=%d moe_I=%d router=%s norm_topk=%d scale=%.2f groups=%d/%d first_dense=%d shared=%d experts_dir=%zu s4=%.3f MB\n",
                        a.n_experts, a.top_k, a.moe_intermediate_size, a.router_type.c_str(),
                        a.norm_topk_prob ? 1 : 0, a.routed_scaling_factor, a.n_group, a.topk_group,
                        a.first_k_dense_replace, a.n_shared_experts, r.expert_directory().size(),
                        static_cast<double>(r.header().sections[4].byte_length) / 1e6);
        }
        if (a.attn_type == "mla") {
            std::printf("  mla: q_lora=%d kv_lora=%d nope=%d rope=%d v_dim=%d\n",
                        a.q_lora_rank, a.kv_lora_rank, a.qk_nope_head_dim, a.qk_rope_head_dim, a.v_head_dim);
        }
        std::printf("  tensors: %zu (", man.trunk_tensors.size());
        bool first = true;
        for (const auto& kv : fmts) {
            if (!first) std::printf(", ");
            first = false;
            std::printf("%s:%d", kv.first.c_str(), kv.second);
        }
        std::printf(")\n");
        if (o.verify) std::printf("  sha256: all sections verified OK\n");
        return 0;
    }

    std::string err;
    if (o.verify) {
        strata::artifact::StrataFileReader vr;
        if (!vr.open(o.model, err) || !vr.verify_all_sections(err)) {
            std::fprintf(stderr, "v2 sha256 verify FAILED: %s\n", err.c_str());
            return 1;
        }
        std::fprintf(stderr, "strata-v2: sha256: all sections verified OK\n");
    }
    V2Model model;
    if (!model.load(o.model, o.device, err, o.embed_host)) {
        std::fprintf(stderr, "v2 load: %s\n", err.c_str());
        return 1;
    }
    V2EngineOptions eo;
    eo.max_tokens = o.max_tokens;
    eo.max_ctx = o.max_ctx;
    eo.kv_format = o.kv_format;
    eo.device = o.device;
    eo.use_graphs = true;
#ifdef _WIN32
    {
        size_t fr = 0, tot = 0;
        if (cudaMemGetInfo(&fr, &tot) == cudaSuccess && tot > 0 &&
            tot <= (18ull << 30) && model.file_bytes >= (12ull << 30)) {
            bool clamped = false;
            if (!o.chunk_set && eo.max_tokens > 512) { eo.max_tokens = 512; clamped = true; }
            if (!o.ctx_set && model.file_bytes >= (13500ull << 20) && eo.max_ctx > 4096) { eo.max_ctx = 4096; clamped = true; }
            if (clamped) {
                std::fprintf(stderr,
                    "strata-v2: note: Windows WDDM <=16 GB card with large model: clamping chunk=%d, max_ctx=%d (override with --max-tokens / --max-ctx)\n",
                    eo.max_tokens, eo.max_ctx);
            }
        }
    }
#endif
    V2CliOpts eff_o = o;
    eff_o.max_tokens = eo.max_tokens;
    eff_o.max_ctx = eo.max_ctx;
    V2Engine eng;
    if (!eng.init(model, eo, err)) {
        std::fprintf(stderr, "v2 engine init: %s\n", err.c_str());
        return 1;
    }
    std::fprintf(stderr, "%s | kv=%.1f MiB (fmt=%d)\n",
                 model.describe().c_str(),
                 static_cast<double>(eng.kv_bytes()) / 1048576.0,
                 o.kv_format);

    if (o.serve) {
        return v2_serve_loop(eng, model, eff_o);
    }

    std::vector<std::vector<int>> plist;
    if (!o.ids_csv.empty()) plist.push_back(v2_parse_ids(o.ids_csv));
    if (!o.prompts.empty()) {
        std::ifstream pf(o.prompts);
        if (!pf) { std::fprintf(stderr, "cannot read %s\n", o.prompts.c_str()); return 1; }
        std::string line;
        while (std::getline(pf, line)) {
            auto v = v2_parse_ids(line);
            if (!v.empty()) plist.push_back(std::move(v));
        }
    }
    if (plist.empty()) {
        std::fprintf(stderr, "strata-v2: specify --info, --serve, --ids, or --prompts\n");
        return 2;
    }

    std::vector<float> logits;
    if (o.temp > 0.0f) logits.resize(static_cast<size_t>(eng.vocab()));
    std::mt19937_64 rng(o.seed);

    for (size_t pi = 0; pi < plist.size(); ++pi) {
        const auto& ids = plist[pi];
        eng.reset();
        const auto t0 = std::chrono::steady_clock::now();
        int cur = 0;
        size_t done = 0;
        while (done < ids.size()) {
            const int chunk = static_cast<int>(std::min<size_t>(eff_o.max_tokens, ids.size() - done));
            const bool last = (done + chunk == ids.size());
            if (last && o.temp > 0.0f) {
                if (!eng.forward(ids.data() + done, chunk, logits.data(), err, nullptr)) {
                    std::fprintf(stderr, "v2 forward: %s\n", err.c_str());
                    return 1;
                }
                cur = v2_sample_logits(logits.data(), eng.vocab(), o.temp, o.top_p, o.top_k, rng);
            } else {
                if (!eng.forward(ids.data() + done, chunk, nullptr, err, last ? &cur : nullptr)) {
                    std::fprintf(stderr, "v2 forward: %s\n", err.c_str());
                    return 1;
                }
            }
            done += static_cast<size_t>(chunk);
        }
        const double pf_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        const auto t1 = std::chrono::steady_clock::now();
        std::vector<int> out;
        out.reserve(static_cast<size_t>(std::max(0, o.gen)));
        static const bool v2_suffix_on = [] {
            const char* e = std::getenv("STRATA_V2_SUFFIX");
            return !(e && e[0] == '0');
        }();
        const bool use_suffix = v2_suffix_on && (o.temp <= 0.0f) && (o.gen >= 4);
        std::unique_ptr<strata::spec::SuffixDrafter> suf;
        if (use_suffix) {
            suf.reset(new strata::spec::SuffixDrafter(3, 64, static_cast<size_t>(eff_o.max_ctx) + 4096));
            suf->append(reinterpret_cast<const int32_t*>(ids.data()), ids.size());
        }
        long suf_rounds = 0, suf_tried = 0, suf_acc = 0;
        int made = 0;
        while (made < o.gen) {
            out.push_back(cur);
            if (suf) suf->append(reinterpret_cast<const int32_t*>(&cur), 1);
            ++made;
            if (made >= o.gen || eng.pos() >= eng.max_ctx()) break;

            bool did_suf = false;
            if (suf && (o.gen - made) >= 2 && (eng.max_ctx() - eng.pos()) >= 3) {
                const int room = std::min(7, std::min(eff_o.max_tokens - 1, std::min(o.gen - made, eng.max_ctx() - eng.pos() - 1)));
                int32_t draft[8] = {};
                const int nd = room >= 2 ? suf->propose(room, draft) : 0;
                if (nd >= 2) {
                    int win[8] = {};
                    int am[8] = {};
                    win[0] = cur;
                    for (int j = 0; j < nd; ++j) win[1 + j] = draft[j];
                    const int pos0 = eng.pos();
                    if (!eng.verify_window_greedy(win, nd + 1, am, err)) {
                        std::fprintf(stderr, "v2 verify: %s\n", err.c_str());
                        return 1;
                    }
                    int keep = 1;
                    while (keep <= nd && am[keep - 1] == win[keep]) ++keep;
                    eng.rewind_pos(pos0 + keep);
                    ++suf_rounds;
                    suf_tried += nd;
                    suf_acc += (keep - 1);
                    for (int j = 1; j < keep && made < o.gen; ++j) {
                        out.push_back(win[j]);
                        suf->append(reinterpret_cast<const int32_t*>(&win[j]), 1);
                        ++made;
                    }
                    cur = am[keep - 1];
                    did_suf = true;
                }
            }
            if (!did_suf) {
                int nxt = 0;
                if (o.temp > 0.0f) {
                    if (!eng.forward(&cur, 1, logits.data(), err, nullptr)) {
                        std::fprintf(stderr, "v2 forward: %s\n", err.c_str());
                        return 1;
                    }
                    nxt = v2_sample_logits(logits.data(), eng.vocab(), o.temp, o.top_p, o.top_k, rng);
                } else {
                    if (!eng.forward(&cur, 1, nullptr, err, &nxt)) {
                        std::fprintf(stderr, "v2 forward: %s\n", err.c_str());
                        return 1;
                    }
                }
                cur = nxt;
            }
        }
        const double dg_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t1).count();
        const double pp_tps = (pf_s > 0.0) ? (static_cast<double>(ids.size()) / pf_s) : 0.0;
        const double dg_tps = (o.gen > 1 && dg_s > 0.0) ? (static_cast<double>(o.gen - 1) / dg_s) : 0.0;
        if (suf_rounds > 0) {
            std::printf("prompt %zu (%zu tokens): prefill %.3f s (%.2f tok/s); decode %d tokens %.3f s (%.2f tok/s) [graph=%s, suffix=%ld rds %ld/%ld acc]\n",
                        pi, ids.size(), pf_s, pp_tps, o.gen, dg_s, dg_tps,
                        eng.graph_active() ? "on" : "off", suf_rounds, suf_acc, suf_tried);
        } else {
            std::printf("prompt %zu (%zu tokens): prefill %.3f s (%.2f tok/s); plain decode %d tokens %.3f s (%.2f tok/s) [graph=%s]\n",
                        pi, ids.size(), pf_s, pp_tps, o.gen, dg_s, dg_tps, eng.graph_active() ? "on" : "off");
        }
        std::printf("ids:");
        for (int t : out) std::printf(" %d", t);
        std::printf("\n");
    }
    return 0;
}

}  // namespace strata::v2
