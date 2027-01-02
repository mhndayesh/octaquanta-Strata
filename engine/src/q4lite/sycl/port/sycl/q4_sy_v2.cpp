// engine/src/q4lite/sycl/port/sycl/q4_sy_v2.cpp - Intel Arc SYCL implementation of `.strata v2`
// (Muse-Glimmer-1.5-30B, Llama/Qwen/Mistral/Gemma, MoE, DeepSeek MLA).
#include "q4_odce8_dense.hpp"
#include "q4_odce8_v2.hpp"
#include "v2_sy_kernels.hpp"
#include "q4_codec.hpp"
#include "sycl_runtime.hpp"

#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <mutex>

namespace sy = strata::sy;

namespace {

inline float sy_fp16_to_f32(uint16_t bits) {
    sycl::half h;
    std::memcpy(&h, &bits, sizeof(h));
    return float(h);
}

inline uint16_t sy_f32_to_fp16(float v) {
    sycl::half h = static_cast<sycl::half>(v);
    uint16_t bits = 0;
    std::memcpy(&bits, &h, sizeof(bits));
    return bits;
}

inline float sy_silu(float x) { return x / (1.0f + sycl::exp(-x)); }

inline float sy_act_fn(float g, float u, int act_type) {
    if (act_type == 1) {
        const float c = 0.7978845608f * (g + 0.044715f * g * g * g);
        return 0.5f * g * (1.0f + sycl::tanh(c)) * u;
    }
    return sy_silu(g) * u;
}

inline float sy_rope_freq(int idx, int rope_dim, double base, int scale_kind, float factor,
                          int orig_ctx, float low_f, float high_f, float beta_fast, float beta_slow) {
    float inv_f = 1.0f / sycl::pow(static_cast<float>(base), static_cast<float>(2 * idx) / static_cast<float>(rope_dim));
    if (scale_kind == 1 && factor > 0.0f) {
        inv_f /= factor;
    } else if (scale_kind == 2 && factor > 0.0f && orig_ctx > 0) {
        const float wavelen = 6.283185307179586f / inv_f;
        const float low_w = static_cast<float>(orig_ctx) / low_f;
        const float high_w = static_cast<float>(orig_ctx) / high_f;
        if (wavelen > low_w) inv_f /= factor;
        else if (wavelen >= high_w) {
            const float smooth = (static_cast<float>(orig_ctx) / wavelen - low_f) / (high_f - low_f);
            inv_f = (1.0f - smooth) * inv_f / factor + smooth * inv_f;
        }
    } else if (scale_kind == 3 && factor > 1.0f && orig_ctx > 0) {
        const float log_base = sycl::log(static_cast<float>(base));
        const float low = (static_cast<float>(rope_dim) * sycl::log(static_cast<float>(orig_ctx) / (beta_fast * 6.283185307179586f))) / (2.0f * log_base);
        const float high = (static_cast<float>(rope_dim) * sycl::log(static_cast<float>(orig_ctx) / (beta_slow * 6.283185307179586f))) / (2.0f * log_base);
        const float ramp = sycl::clamp((static_cast<float>(idx) - low) / sycl::fmax(0.001f, high - low), 0.0f, 1.0f);
        inv_f = inv_f * (1.0f - ramp) + (inv_f / factor) * ramp;
    }
    return inv_f;
}

inline void sy_decode_s4k_8(const uint8_t* pl, int lane, float out8[8]) {
    for (int i = 0; i < 4; ++i) {
        const uint8_t b = pl[lane * 4 + i];
        out8[2 * i + 0] = static_cast<float>(int(b & 0x0Fu) * 2 - 15);
        out8[2 * i + 1] = static_cast<float>(int(b >> 4) * 2 - 15);
    }
}

inline uint32_t sy_qtip_hash(uint32_t u) {
    uint32_t h = u * 0x9E3779B1u;
    h ^= (h >> 16);
    h *= 0x85EBCA6Bu;
    h ^= (h >> 13);
    return h;
}

inline int sy_qtip_half_lut_i8(uint32_t idx, const int8_t* lut) {
    const bool neg = (idx >= 128u);
    const uint32_t j = neg ? (255u - idx) : idx;
    const int v = static_cast<int>(lut[j]);
    return neg ? -v : v;
}

template <int K>
inline void sy_decode_qtip_8(const uint8_t* pl, int lane, const int8_t* lut, float out8[8]) {
    uint32_t e[6];
    if constexpr (K == 5) {
        uint32_t win;
        if (lane == 0) {
            win = ((uint32_t(pl[0]) | (uint32_t(pl[1]) << 8) | (uint32_t(pl[2]) << 16)) & 0xFFFFFu) << 10;
        } else {
            const int bit0 = lane * 20 - 10, h0 = bit0 >> 4, sh = bit0 & 15;
            const uint32_t w_lo = uint32_t(pl[h0 * 2]) | (uint32_t(pl[h0 * 2 + 1]) << 8) |
                                  (uint32_t(pl[h0 * 2 + 2]) << 16) | (uint32_t(pl[h0 * 2 + 3]) << 24);
            if (sh <= 2) win = (w_lo >> sh) & 0x3FFFFFFFu;
            else {
                const uint32_t w_hi = uint32_t(pl[h0 * 2 + 4]) | (uint32_t(pl[h0 * 2 + 5]) << 8);
                win = ((w_lo >> sh) | (w_hi << (32 - sh))) & 0x3FFFFFFFu;
            }
        }
        for (int i = 0; i < 6; ++i) e[i] = (win >> (5 * i)) & 0x1Fu;
    } else {
        uint64_t win64;
        if (lane == 0) {
            win64 = uint64_t((uint32_t(pl[0]) | (uint32_t(pl[1]) << 8) | (uint32_t(pl[2]) << 16)) & 0xFFFFFFu) << 12;
        } else {
            const int bit0 = lane * 24 - 12, h0 = bit0 >> 4, sh = bit0 & 15;
            const uint64_t raw = uint64_t(pl[h0 * 2]) | (uint64_t(pl[h0 * 2 + 1]) << 8) |
                                 (uint64_t(pl[h0 * 2 + 2]) << 16) | (uint64_t(pl[h0 * 2 + 3]) << 24) |
                                 (uint64_t(pl[h0 * 2 + 4]) << 32) | (uint64_t(pl[h0 * 2 + 5]) << 40);
            win64 = raw >> sh;
        }
        for (int i = 0; i < 6; ++i) e[i] = uint32_t((win64 >> (6 * i)) & 0x3Full);
    }
    for (int s = 0; s < 4; ++s) {
        const uint32_t prev_s = ((e[s] << K) | e[s + 1]) & 0xFFu;
        const uint32_t h = sy_qtip_hash((prev_s << K) | e[s + 2]);
        out8[2 * s + 0] = static_cast<float>(sy_qtip_half_lut_i8(h & 0xFFu, lut));
        out8[2 * s + 1] = static_cast<float>(sy_qtip_half_lut_i8((h >> 8) & 0xFFu, lut));
    }
}

inline void sy_decode_e8p12_8(const uint8_t* pl, int lane, const uint8_t* tab, float out8[8]) {
    const uint16_t pr = uint16_t(pl[lane * 2]) | (uint16_t(pl[lane * 2 + 1]) << 8);
    const uint32_t idx = pr & 255u, flags = pr >> 8, sg7 = flags & 127u;
    const uint32_t bit7 = (static_cast<uint32_t>(sycl::popcount(sg7)) ^ uint32_t(tab[2048 + idx])) & 1u;
    const uint32_t sg = sg7 | (bit7 << 7);
    const float shift = (flags & 128u) ? -1.0f : 1.0f;
    for (int j = 0; j < 8; ++j) {
        const float m2 = static_cast<float>(tab[idx * 8 + j]) * 2.0f;
        out8[j] = (((sg >> j) & 1u) ? -m2 : m2) + shift;
    }
}

inline float sy_decode_dot_q8(const uint8_t* blk, int code, int lane,
                              const strata::ling32::gpu::Q8Blk& xb,
                              const uint8_t* e12_tab, const int8_t* qtip_lut) {
    const float D = sy_fp16_to_f32(uint16_t(blk[0]) | (uint16_t(blk[1]) << 8));
    const int g = lane >> 3;
    const float eff = D * (static_cast<float>(blk[2 + g]) * (1.0f / 255.0f)) * ((code == 4) ? 0.5f : 1.0f);
    const uint8_t* pl = blk + 6;
    float w8[8];
    if (code == 4)       sy_decode_s4k_8(pl, lane, w8);
    else if (code == 8)  { for (int j = 0; j < 8; ++j) w8[j] = static_cast<float>(static_cast<int8_t>(pl[lane * 8 + j])); }
    else if (code == 11) sy_decode_e8p12_8(pl, lane, e12_tab, w8);
    else if (code == 12) sy_decode_qtip_8<5>(pl, lane, qtip_lut, w8);
    else if (code == 13) sy_decode_qtip_8<6>(pl, lane, qtip_lut, w8);
    else                 { for (int j = 0; j < 8; ++j) w8[j] = 0.0f; }
    const int xoff = (lane & 7) * 8;
    float acc = 0.0f;
    for (int j = 0; j < 8; ++j) acc = sycl::fma(w8[j], static_cast<float>(xb.qs[xoff + j]), acc);
    return acc * eff * xb.d;
}

inline float sy_decode_dot_f32(const uint8_t* blk, int code, int lane,
                               const float* x_sb,
                               const uint8_t* e12_tab, const int8_t* qtip_lut) {
    const float D = sy_fp16_to_f32(uint16_t(blk[0]) | (uint16_t(blk[1]) << 8));
    const int g = lane >> 3;
    const float eff = D * (static_cast<float>(blk[2 + g]) * (1.0f / 255.0f)) * ((code == 4) ? 0.5f : 1.0f);
    const uint8_t* pl = blk + 6;
    float w8[8];
    if (code == 4)       sy_decode_s4k_8(pl, lane, w8);
    else if (code == 8)  { for (int j = 0; j < 8; ++j) w8[j] = static_cast<float>(static_cast<int8_t>(pl[lane * 8 + j])); }
    else if (code == 11) sy_decode_e8p12_8(pl, lane, e12_tab, w8);
    else if (code == 12) sy_decode_qtip_8<5>(pl, lane, qtip_lut, w8);
    else if (code == 13) sy_decode_qtip_8<6>(pl, lane, qtip_lut, w8);
    else                 { for (int j = 0; j < 8; ++j) w8[j] = 0.0f; }
    float acc = 0.0f;
    for (int j = 0; j < 8; ++j) acc = sycl::fma(w8[j], x_sb[lane * 8 + j], acc);
    return acc * eff;
}

inline const uint8_t* sy_e8p12_tab_dev(cudaStream_t s = nullptr) {
    static std::atomic<uint8_t*> tabs[64]{};
    static std::mutex mu;
    int dev = 0;
    (void)cudaGetDevice(&dev);
    if (dev < 0 || dev >= 64) dev = 0;
    uint8_t* p_cur = tabs[dev].load(std::memory_order_acquire);
    if (!p_cur) {
        std::lock_guard<std::mutex> lk(mu);
        p_cur = tabs[dev].load(std::memory_order_relaxed);
        if (!p_cur) {
            const auto& t = strata::q4lite::e8p12_tables();
            uint8_t host[2048 + 256];
            std::memcpy(host, t.tab, 2048);
            std::memcpy(host + 2048, t.par, 256);
            void* p = nullptr;
            (void)cudaMalloc(&p, sizeof(host));
            p_cur = static_cast<uint8_t*>(p);
            sy::queue_of(s).memcpy(p_cur, host, sizeof(host)).wait();
            tabs[dev].store(p_cur, std::memory_order_release);
        }
    }
    return p_cur;
}

inline const int8_t* sy_qtip_lut_dev(cudaStream_t s = nullptr) {
    static std::atomic<int8_t*> luts[64]{};
    static std::mutex mu;
    int dev = 0;
    (void)cudaGetDevice(&dev);
    if (dev < 0 || dev >= 64) dev = 0;
    int8_t* p_cur = luts[dev].load(std::memory_order_acquire);
    if (!p_cur) {
        std::lock_guard<std::mutex> lk(mu);
        p_cur = luts[dev].load(std::memory_order_relaxed);
        if (!p_cur) {
            const auto& l = strata::q4lite::qtip_tables();
            void* p = nullptr;
            (void)cudaMalloc(&p, 256);
            p_cur = static_cast<int8_t*>(p);
            sy::queue_of(s).memcpy(p_cur, l.lut, 256).wait();
            luts[dev].store(p_cur, std::memory_order_release);
        }
    }
    return p_cur;
}

inline void sy_kv_load_vec(const void* data, const uint16_t* sc, int slot, int nkv, int h, int hd, int kv_fmt, float* out) {
    const size_t base = (size_t(slot) * nkv + h) * hd;
    if (kv_fmt == 0) {
        const uint16_t* p = static_cast<const uint16_t*>(data) + base;
        for (int d = 0; d < hd; ++d) out[d] = sy_fp16_to_f32(p[d]);
    } else if (kv_fmt == 1) {
        const int8_t* p = static_cast<const int8_t*>(data) + base;
        const float s = sy_fp16_to_f32(sc[size_t(slot) * nkv + h]);
        for (int d = 0; d < hd; ++d) out[d] = static_cast<float>(p[d]) * s;
    } else {
        const int nb = hd / 32;
        const uint8_t* p = static_cast<const uint8_t*>(data) + (size_t(slot) * nkv + h) * nb * 18;
        for (int b = 0; b < nb; ++b) {
            const uint8_t* blk = p + b * 18;
            const float d = sy_fp16_to_f32(uint16_t(blk[0]) | (uint16_t(blk[1]) << 8));
            for (int i = 0; i < 16; ++i) {
                const uint8_t q = blk[2 + i];
                out[b * 32 + i]      = static_cast<float>(int(q & 0x0Fu) - 8) * d;
                out[b * 32 + i + 16] = static_cast<float>(int(q >> 4) - 8) * d;
            }
        }
    }
}

inline void sy_kv_store_vec(void* data, uint16_t* sc, int slot, int nkv, int h, int hd, int kv_fmt, const float* in) {
    const size_t base = (size_t(slot) * nkv + h) * hd;
    if (kv_fmt == 0) {
        uint16_t* p = static_cast<uint16_t*>(data) + base;
        for (int d = 0; d < hd; ++d) p[d] = sy_f32_to_fp16(in[d]);
    } else if (kv_fmt == 1) {
        float am = 0.0f;
        for (int d = 0; d < hd; ++d) am = sycl::fmax(am, sycl::fabs(in[d]));
        const float s = am / 127.0f;
        const float inv = (s > 0.0f) ? (1.0f / s) : 0.0f;
        sc[size_t(slot) * nkv + h] = sy_f32_to_fp16(s);
        int8_t* p = static_cast<int8_t*>(data) + base;
        for (int d = 0; d < hd; ++d) p[d] = static_cast<int8_t>(sycl::clamp(static_cast<int>(sycl::rint(in[d] * inv)), -127, 127));
    } else {
        const int nb = hd / 32;
        uint8_t* p = static_cast<uint8_t*>(data) + (size_t(slot) * nkv + h) * nb * 18;
        for (int b = 0; b < nb; ++b) {
            float am = 0.0f;
            for (int i = 0; i < 32; ++i) am = sycl::fmax(am, sycl::fabs(in[b * 32 + i]));
            const float d = am / 7.0f;
            const float inv = (d > 0.0f) ? (1.0f / d) : 0.0f;
            const uint16_t dh = sy_f32_to_fp16(d);
            uint8_t* blk = p + b * 18;
            blk[0] = uint8_t(dh & 0xFFu); blk[1] = uint8_t(dh >> 8);
            for (int i = 0; i < 16; ++i) {
                const uint8_t lo = uint8_t(sycl::clamp(static_cast<int>(sycl::rint(in[b * 32 + i] * inv)) + 8, 0, 15));
                const uint8_t hi = uint8_t(sycl::clamp(static_cast<int>(sycl::rint(in[b * 32 + i + 16] * inv)) + 8, 0, 15));
                blk[2 + i] = lo | (hi << 4);
            }
        }
    }
}

}  // namespace

namespace strata::v2::syk {

void mla_split_kv_b(const float* dy, int nh, int R, int nope, int v_dim,
                    uint16_t* out_kb, uint16_t* out_vb, cudaStream_t s) {
    const int rows = nh * (nope + v_dim);
    sy::queue_of(s).parallel_for(sycl::range<2>(nh, R), [=](sycl::id<2> id) {
        const int h = static_cast<int>(id[0]), r = static_cast<int>(id[1]);
        const float* src = dy + size_t(r) * rows + h * (nope + v_dim);
        for (int d = 0; d < nope; ++d) out_kb[(size_t(h) * R + r) * nope + d] = sy_f32_to_fp16(src[d]);
        for (int v = 0; v < v_dim; ++v) out_vb[(size_t(h) * v_dim + v) * R + r] = sy_f32_to_fp16(src[nope + v]);
    });
}

void embed_f16(const uint16_t* W, int D, const int* ids, int n, float* out, cudaStream_t s) {
    sy::queue_of(s).parallel_for(sycl::range<2>(n, D), [=](sycl::id<2> id) {
        const int t = static_cast<int>(id[0]), d = static_cast<int>(id[1]);
        out[size_t(t) * D + d] = sy_fp16_to_f32(W[size_t(ids[t]) * D + d]);
    });
}

void scale_f32(float* x, float scale, int n, cudaStream_t s) {
    sy::queue_of(s).parallel_for(sycl::range<1>(n), [=](sycl::id<1> i) { x[i[0]] *= scale; });
}

void add_bias_f32(float* y, const float* b, int N, int C, cudaStream_t s) {
    sy::queue_of(s).parallel_for(sycl::range<1>(N * C), [=](sycl::id<1> i) { y[i[0]] += b[i[0] % C]; });
}

void add_f32(float* dst, const float* src, int n, cudaStream_t s) {
    sy::queue_of(s).parallel_for(sycl::range<1>(n), [=](sycl::id<1> i) { dst[i[0]] += src[i[0]]; });
}

void act_mul_f32(const float* g, const float* u, float* out, int n, int act_type, cudaStream_t s) {
    sy::queue_of(s).parallel_for(sycl::range<1>(n), [=](sycl::id<1> i) { out[i[0]] = sy_act_fn(g[i[0]], u[i[0]], act_type); });
}

void scale_softcap_f32(float* x, float scale, float cap, int n, cudaStream_t s) {
    sy::queue_of(s).parallel_for(sycl::range<1>(n), [=](sycl::id<1> i) {
        float v = x[i[0]] * scale;
        if (cap > 0.0f) v = cap * sycl::tanh(v / cap);
        x[i[0]] = v;
    });
}

void rmsnorm_noweight_f32(float* x, float eps, int n, int D, cudaStream_t s) {
    sy::queue_of(s).parallel_for(sycl::range<1>(n), [=](sycl::id<1> id) {
        float* r = x + size_t(id[0]) * D;
        float ss = 0.0f;
        for (int i = 0; i < D; ++i) ss += r[i] * r[i];
        const float inv = sycl::rsqrt(ss / static_cast<float>(D) + eps);
        for (int i = 0; i < D; ++i) r[i] *= inv;
    });
}

void sigmoid_mul_inplace(float* y, const float* gate, int n, cudaStream_t s) {
    sy::queue_of(s).parallel_for(sycl::range<1>(n), [=](sycl::id<1> i) {
        y[i[0]] *= 1.0f / (1.0f + sycl::exp(-gate[i[0]]));
    });
}

void inc_pos(int* d_pos, int delta, cudaStream_t s) {
    sy::queue_of(s).single_task([=]() { d_pos[0] += delta; });
}

void argmax_f32(const float* x, int n, int* out_idx, cudaStream_t s) {
    sy::queue_of(s).single_task([=]() {
        float bv = -INFINITY; int bi = 0;
        for (int i = 0; i < n; ++i) if (x[i] > bv) { bv = x[i]; bi = i; }
        out_idx[0] = bi;
    });
}

void f32_linear(const float* W, int rows, int K, const float* x, int N, float* out, cudaStream_t s) {
    sy::queue_of(s).parallel_for(sycl::range<2>(N, rows), [=](sycl::id<2> id) {
        const int t = static_cast<int>(id[0]), r = static_cast<int>(id[1]);
        const float* wr = W + size_t(r) * K;
        const float* xr = x + size_t(t) * K;
        float acc = 0.0f;
        for (int k = 0; k < K; ++k) acc = sycl::fma(wr[k], xr[k], acc);
        out[size_t(t) * rows + r] = acc;
    });
}

void gqa_step(
    float* q, float* k, float* v,
    const float* q_norm, const float* k_norm,
    void* k_cache, void* v_cache, uint16_t* k_scale, uint16_t* v_scale,
    float* attn_out, const int* d_pos, int kv_cap, int n,
    int nh, int nkv, int hd, int rope_dim,
    double rope_base, int rope_scale_kind, float rope_factor, int rope_orig_ctx,
    float rope_low_f, float rope_high_f, float rope_beta_fast, float rope_beta_slow,
    float rms_eps, float attn_scale, float softcap, int sw, int kv_fmt,
    bool do_qk_norm, bool do_rope, cudaStream_t s) {
    // QK-norm + NEOX RoPE + KV cache write
    sy::queue_of(s).parallel_for(sycl::range<2>(n, nh + 2 * nkv), [=](sycl::id<2> id) {
        const int t = static_cast<int>(id[0]);
        const int kind = static_cast<int>(id[1]);
        const int pos = d_pos[0] + t;
        const int slot = (kv_cap > 0) ? (pos % kv_cap) : pos;
        if (kind < nh + nkv) {
            const bool is_q = (kind < nh);
            const int h = is_q ? kind : (kind - nh);
            float* vec = is_q ? (q + (size_t(t) * nh + h) * hd) : (k + (size_t(t) * nkv + h) * hd);
            const float* nw = is_q ? q_norm : k_norm;
            if (do_qk_norm && nw != nullptr) {
                float ss = 0.0f;
                for (int d = 0; d < hd; ++d) ss += vec[d] * vec[d];
                const float inv = sycl::rsqrt(ss / static_cast<float>(hd) + rms_eps);
                for (int d = 0; d < hd; ++d) vec[d] *= inv * nw[d];
            }
            if (do_rope && rope_dim > 0) {
                const int half_r = rope_dim / 2;
                for (int i = 0; i < half_r; ++i) {
                    const float freq = sy_rope_freq(i, rope_dim, rope_base, rope_scale_kind, rope_factor,
                                                    rope_orig_ctx, rope_low_f, rope_high_f, rope_beta_fast, rope_beta_slow);
                    const float ang = static_cast<float>(pos) * freq;
                    const float c = sycl::cos(ang), sn = sycl::sin(ang);
                    const float v0 = vec[i], v1 = vec[i + half_r];
                    vec[i] = v0 * c - v1 * sn;
                    vec[i + half_r] = v0 * sn + v1 * c;
                }
            }
            if (!is_q) sy_kv_store_vec(k_cache, k_scale, slot, nkv, h, hd, kv_fmt, vec);
        } else {
            const int h = kind - nh - nkv;
            const float* vec = v + (size_t(t) * nkv + h) * hd;
            sy_kv_store_vec(v_cache, v_scale, slot, nkv, h, hd, kv_fmt, vec);
        }
    });
    // Online-softmax GQA attention
    sy::queue_of(s).parallel_for(sycl::range<2>(n, nh), [=](sycl::id<2> id) {
        const int t = static_cast<int>(id[0]), h = static_cast<int>(id[1]);
        const int kv_h = h / (nh / nkv);
        const int pos = d_pos[0] + t;
        const int p0 = (sw > 0 && pos >= sw) ? (pos - sw + 1) : 0;
        const float* qv = q + (size_t(t) * nh + h) * hd;
        float kbuf[256], vbuf[256], obuf[256];
        for (int d = 0; d < hd; ++d) obuf[d] = 0.0f;
        float mx = -INFINITY, lsum = 0.0f;
        for (int p = p0; p <= pos; ++p) {
            const int slot = (kv_cap > 0) ? (p % kv_cap) : p;
            sy_kv_load_vec(k_cache, k_scale, slot, nkv, kv_h, hd, kv_fmt, kbuf);
            sy_kv_load_vec(v_cache, v_scale, slot, nkv, kv_h, hd, kv_fmt, vbuf);
            float sc = 0.0f;
            for (int d = 0; d < hd; ++d) sc = sycl::fma(qv[d], kbuf[d], sc);
            sc *= attn_scale;
            if (softcap > 0.0f) sc = softcap * sycl::tanh(sc / softcap);
            const float nmx = sycl::fmax(mx, sc);
            const float alpha = (mx == -INFINITY) ? 0.0f : sycl::exp(mx - nmx);
            const float beta = sycl::exp(sc - nmx);
            lsum = lsum * alpha + beta;
            for (int d = 0; d < hd; ++d) obuf[d] = obuf[d] * alpha + beta * vbuf[d];
            mx = nmx;
        }
        const float inv = (lsum > 0.0f) ? (1.0f / lsum) : 0.0f;
        float* op = attn_out + (size_t(t) * nh + h) * hd;
        for (int d = 0; d < hd; ++d) op[d] = obuf[d] * inv;
    });
}

void mla_step(
    float* q, float* kv_a, const float* kv_a_norm,
    const uint16_t* w_kb, const uint16_t* w_vb,
    void* lat_cache, uint16_t* lat_scale,
    float* q_abs, float* o_lat, float* attn_out,
    const int* d_pos, int n, int nh, int R, int P, int nope, int v_dim,
    double rope_base, int rope_scale_kind, float rope_factor, int rope_orig_ctx,
    float rope_low_f, float rope_high_f, float rope_beta_fast, float rope_beta_slow,
    float rms_eps, float mla_scale, int kv_fmt, cudaStream_t s) {
    const int q_hd = nope + P;
    const int lat_d = R + P;
    sy::queue_of(s).parallel_for(sycl::range<2>(n, nh + 1), [=](sycl::id<2> id) {
        const int t = static_cast<int>(id[0]), kind = static_cast<int>(id[1]);
        const int pos = d_pos[0] + t;
        const int half_p = P / 2;
        if (kind < nh) {
            float* qp = q + (size_t(t) * nh + kind) * q_hd + nope;
            for (int i = 0; i < half_p; ++i) {
                const float f = sy_rope_freq(i, P, rope_base, rope_scale_kind, rope_factor, rope_orig_ctx, rope_low_f, rope_high_f, rope_beta_fast, rope_beta_slow);
                const float ang = static_cast<float>(pos) * f, c = sycl::cos(ang), sn = sycl::sin(ang);
                const float e0 = qp[2 * i], e1 = qp[2 * i + 1];
                qp[2 * i] = e0 * c - e1 * sn; qp[2 * i + 1] = e0 * sn + e1 * c;
            }
        } else {
            float* kvp = kv_a + size_t(t) * lat_d;
            float ss = 0.0f;
            for (int d = 0; d < R; ++d) ss += kvp[d] * kvp[d];
            const float inv = sycl::rsqrt(ss / static_cast<float>(R) + rms_eps);
            for (int d = 0; d < R; ++d) kvp[d] *= inv * kv_a_norm[d];
            float* kp = kvp + R;
            for (int i = 0; i < half_p; ++i) {
                const float f = sy_rope_freq(i, P, rope_base, rope_scale_kind, rope_factor, rope_orig_ctx, rope_low_f, rope_high_f, rope_beta_fast, rope_beta_slow);
                const float ang = static_cast<float>(pos) * f, c = sycl::cos(ang), sn = sycl::sin(ang);
                const float e0 = kp[2 * i], e1 = kp[2 * i + 1];
                kp[2 * i] = e0 * c - e1 * sn; kp[2 * i + 1] = e0 * sn + e1 * c;
            }
            if (kv_fmt == 1) {
                float am0 = 0.0f, am1 = 0.0f;
                for (int d = 0; d < R; ++d) am0 = sycl::fmax(am0, sycl::fabs(kvp[d]));
                for (int d = 0; d < P; ++d) am1 = sycl::fmax(am1, sycl::fabs(kvp[R + d]));
                const float s0 = am0 / 127.0f, inv0 = (s0 > 0.0f) ? (1.0f / s0) : 0.0f;
                const float s1 = am1 / 127.0f, inv1 = (s1 > 0.0f) ? (1.0f / s1) : 0.0f;
                lat_scale[size_t(pos) * 2 + 0] = sy_f32_to_fp16(s0);
                lat_scale[size_t(pos) * 2 + 1] = sy_f32_to_fp16(s1);
                int8_t* dst = static_cast<int8_t*>(lat_cache) + size_t(pos) * lat_d;
                for (int d = 0; d < R; ++d) dst[d] = static_cast<int8_t>(sycl::clamp(static_cast<int>(sycl::rint(kvp[d] * inv0)), -127, 127));
                for (int d = 0; d < P; ++d) dst[R + d] = static_cast<int8_t>(sycl::clamp(static_cast<int>(sycl::rint(kvp[R + d] * inv1)), -127, 127));
            } else {
                sy_kv_store_vec(lat_cache, lat_scale, pos, 1, 0, lat_d, kv_fmt, kvp);
            }
        }
    });
    sy::queue_of(s).parallel_for(sycl::range<2>(n * nh, R), [=](sycl::id<2> id) {
        const int th = static_cast<int>(id[0]), r = static_cast<int>(id[1]);
        const int h = th % nh;
        const float* qn = q + size_t(th) * q_hd;
        const uint16_t* kb = w_kb + (size_t(h) * R + r) * nope;
        float acc = 0.0f;
        for (int d = 0; d < nope; ++d) acc = sycl::fma(qn[d], sy_fp16_to_f32(kb[d]), acc);
        q_abs[size_t(th) * R + r] = acc;
    });
    sy::queue_of(s).parallel_for(sycl::range<2>(n, nh), [=](sycl::id<2> id) {
        const int t = static_cast<int>(id[0]), h = static_cast<int>(id[1]);
        const int pos = d_pos[0] + t;
        const float* qa = q_abs + (size_t(t) * nh + h) * R;
        const float* qp = q + (size_t(t) * nh + h) * q_hd + nope;
        float lbuf[1280], obuf[1024];
        for (int r = 0; r < R; ++r) obuf[r] = 0.0f;
        float mx = -INFINITY, lsum = 0.0f;
        for (int p = 0; p <= pos; ++p) {
            if (kv_fmt == 1) {
                const int8_t* src = static_cast<const int8_t*>(lat_cache) + size_t(p) * lat_d;
                const float s0 = sy_fp16_to_f32(lat_scale[size_t(p) * 2 + 0]);
                const float s1 = sy_fp16_to_f32(lat_scale[size_t(p) * 2 + 1]);
                for (int d = 0; d < R; ++d) lbuf[d] = static_cast<float>(src[d]) * s0;
                for (int d = 0; d < P; ++d) lbuf[R + d] = static_cast<float>(src[R + d]) * s1;
            } else {
                sy_kv_load_vec(lat_cache, lat_scale, p, 1, 0, lat_d, kv_fmt, lbuf);
            }
            float sc = 0.0f;
            for (int r = 0; r < R; ++r) sc = sycl::fma(qa[r], lbuf[r], sc);
            for (int d = 0; d < P; ++d) sc = sycl::fma(qp[d], lbuf[R + d], sc);
            sc *= mla_scale;
            const float nmx = sycl::fmax(mx, sc);
            const float alpha = (mx == -INFINITY) ? 0.0f : sycl::exp(mx - nmx);
            const float beta = sycl::exp(sc - nmx);
            lsum = lsum * alpha + beta;
            for (int r = 0; r < R; ++r) obuf[r] = obuf[r] * alpha + beta * lbuf[r];
            mx = nmx;
        }
        const float inv = (lsum > 0.0f) ? (1.0f / lsum) : 0.0f;
        float* op = o_lat + (size_t(t) * nh + h) * R;
        for (int r = 0; r < R; ++r) op[r] = obuf[r] * inv;
    });
    sy::queue_of(s).parallel_for(sycl::range<2>(n * nh, v_dim), [=](sycl::id<2> id) {
        const int th = static_cast<int>(id[0]), v = static_cast<int>(id[1]);
        const int h = th % nh;
        const float* ol = o_lat + size_t(th) * R;
        const uint16_t* vb = w_vb + (size_t(h) * v_dim + v) * R;
        float acc = 0.0f;
        for (int r = 0; r < R; ++r) acc = sycl::fma(ol[r], sy_fp16_to_f32(vb[r]), acc);
        attn_out[size_t(th) * v_dim + v] = acc;
    });
}

}  // namespace strata::v2::syk

namespace strata::q4lite::gpu {

bool dense_odce8_init(int dev) {
    (void)cudaSetDevice(dev);
    (void)sy_e8p12_tab_dev(nullptr);
    (void)sy_qtip_lut_dev(nullptr);
    return true;
}
void odce8_dense_set_wmma_override(int) {}
bool odce8_dense_wmma_available(int) { return false; }
void odce8_dense_autotune_or_load(int dev, uint32_t, int, int, cudaStream_t) { dense_odce8_init(dev); }

void odce8_dense_gemv_q8(const uint8_t* W, int code, int rows, int K,
                         const strata::ling32::gpu::Q8Blk* x_q8, int N,
                         float* out, int out_stride, bool accumulate, cudaStream_t s) {
    if (rows <= 0 || K <= 0 || N <= 0 || (K % 256) != 0) return;
    const uint8_t* e12 = sy_e8p12_tab_dev(s);
    const int8_t* lut = sy_qtip_lut_dev(s);
    const int nsb = K >> 8, k_q8 = K >> 6, sbb = strata::q4lite::sb_bytes(code);
    const size_t n_sg = (rows + 3) / 4;
    sy::queue_of(s).parallel_for(
        sycl::nd_range<2>(sycl::range<2>(N, n_sg * 128), sycl::range<2>(1, 128)),
        [=](sycl::nd_item<2> item) [[sycl::reqd_sub_group_size(32)]] {
            auto sg = item.get_sub_group();
            const int row = static_cast<int>(item.get_group(1)) * 4 + static_cast<int>(sg.get_group_linear_id());
            if (row >= rows) return;
            const int lane = static_cast<int>(sg.get_local_linear_id());
            const int tok = static_cast<int>(item.get_group(0));
            const uint8_t* wrow = W + size_t(row) * nsb * sbb;
            const auto* xrow = x_q8 + size_t(tok) * k_q8;
            float acc = 0.0f;
            for (int sb = 0; sb < nsb; ++sb) acc += sy_decode_dot_q8(wrow + sb * sbb, code, lane, xrow[sb * 4 + (lane >> 3)], e12, lut);
            const float sum = sycl::reduce_over_group(sg, acc, sycl::plus<float>());
            if (lane == 0) { float& d = out[size_t(tok) * out_stride + row]; d = accumulate ? (d + sum) : sum; }
        });
}

void odce8_dense_gemv_f32(const uint8_t* W, int code, int rows, int K,
                          const float* x, int N,
                          float* out, int out_stride, bool accumulate, cudaStream_t s) {
    if (rows <= 0 || K <= 0 || N <= 0 || (K % 256) != 0) return;
    const uint8_t* e12 = sy_e8p12_tab_dev(s);
    const int8_t* lut = sy_qtip_lut_dev(s);
    const int nsb = K >> 8, sbb = strata::q4lite::sb_bytes(code);
    const size_t n_sg = (rows + 3) / 4;
    sy::queue_of(s).parallel_for(
        sycl::nd_range<2>(sycl::range<2>(N, n_sg * 128), sycl::range<2>(1, 128)),
        [=](sycl::nd_item<2> item) [[sycl::reqd_sub_group_size(32)]] {
            auto sg = item.get_sub_group();
            const int row = static_cast<int>(item.get_group(1)) * 4 + static_cast<int>(sg.get_group_linear_id());
            if (row >= rows) return;
            const int lane = static_cast<int>(sg.get_local_linear_id());
            const int tok = static_cast<int>(item.get_group(0));
            const uint8_t* wrow = W + size_t(row) * nsb * sbb;
            const float* xrow = x + size_t(tok) * K;
            float acc = 0.0f;
            for (int sb = 0; sb < nsb; ++sb) acc += sy_decode_dot_f32(wrow + sb * sbb, code, lane, xrow + sb * 256, e12, lut);
            const float sum = sycl::reduce_over_group(sg, acc, sycl::plus<float>());
            if (lane == 0) { float& d = out[size_t(tok) * out_stride + row]; d = accumulate ? (d + sum) : sum; }
        });
}

void odce8_dense_f16_linear(const uint16_t* W, int rows, int K,
                            const float* x, int N,
                            float* out, int out_stride, bool accumulate, cudaStream_t s) {
    sy::queue_of(s).parallel_for(sycl::range<2>(N, rows), [=](sycl::id<2> id) {
        const int t = static_cast<int>(id[0]), r = static_cast<int>(id[1]);
        const uint16_t* wr = W + size_t(r) * K;
        const float* xr = x + size_t(t) * K;
        float acc = 0.0f;
        for (int k = 0; k < K; ++k) acc = sycl::fma(sy_fp16_to_f32(wr[k]), xr[k], acc);
        float& d = out[size_t(t) * out_stride + r];
        d = accumulate ? (d + acc) : acc;
    });
}

void odce8_rht_b256_q8(const float* x, const int8_t* signs, strata::ling32::gpu::Q8Blk* out, int N, int dim, cudaStream_t s) {
    if (N <= 0 || dim <= 0 || (dim % 256) != 0) return;
    const int nb = dim / 256;
    sy::queue_of(s).submit([&](sycl::handler& cgh) {
        sycl::local_accessor<float, 1> sh(sycl::range<1>(256), cgh);
        cgh.parallel_for(sycl::nd_range<2>(sycl::range<2>(N, nb * 256), sycl::range<2>(1, 256)), [=](sycl::nd_item<2> item) {
            const int tok = static_cast<int>(item.get_group(0)), b = static_cast<int>(item.get_group(1)), tid = static_cast<int>(item.get_local_id(1));
            const int off = b * 256;
            sh[tid] = x[size_t(tok) * dim + off + tid] * static_cast<float>(signs[off + tid]);
            item.barrier(sycl::access::fence_space::local_space);
            for (int step = 1; step < 256; step <<= 1) {
                if (tid < 128) {
                    const int i0 = ((tid & ~(step - 1)) << 1) | (tid & (step - 1)), i1 = i0 + step;
                    const float a = sh[i0], c = sh[i1]; sh[i0] = a + c; sh[i1] = a - c;
                }
                item.barrier(sycl::access::fence_space::local_space);
            }
            sh[tid] *= 0.0625f;
            item.barrier(sycl::access::fence_space::local_space);
            if (tid < 4) {
                const int g = tid;
                float am = 0.0f, sm = 0.0f;
                for (int j = 0; j < 64; ++j) { const float v = sh[g * 64 + j]; am = sycl::fmax(am, sycl::fabs(v)); sm += v; }
                const float d = am / 127.0f, inv = (d > 0.0f) ? (1.0f / d) : 0.0f;
                auto& ob = out[size_t(tok) * (dim >> 6) + b * 4 + g];
                for (int j = 0; j < 64; ++j) ob.qs[j] = static_cast<int8_t>(sycl::clamp(static_cast<int>(sycl::rint(sh[g * 64 + j] * inv)), -127, 127));
                ob.d = d; ob.s = sm;
            }
        });
    });
}

void odce8_v2_dense_act_rht_q8(const float* gate_rot, const float* up_rot, const int8_t* signs_i,
                               strata::ling32::gpu::Q8Blk* act_q8, int N, int I, int act_type, cudaStream_t s) {
    const int nb = I / 256;
    sy::queue_of(s).submit([&](sycl::handler& cgh) {
        sycl::local_accessor<float, 1> sg(sycl::range<1>(256), cgh);
        sycl::local_accessor<float, 1> su(sycl::range<1>(256), cgh);
        cgh.parallel_for(sycl::nd_range<2>(sycl::range<2>(N, nb * 256), sycl::range<2>(1, 256)), [=](sycl::nd_item<2> item) {
            const int tok = static_cast<int>(item.get_group(0)), b = static_cast<int>(item.get_group(1)), tid = static_cast<int>(item.get_local_id(1));
            const int off = b * 256;
            sg[tid] = gate_rot[size_t(tok) * I + off + tid];
            su[tid] = up_rot[size_t(tok) * I + off + tid];
            item.barrier(sycl::access::fence_space::local_space);
            for (int step = 1; step < 256; step <<= 1) {
                if (tid < 128) {
                    const int i0 = ((tid & ~(step - 1)) << 1) | (tid & (step - 1)), i1 = i0 + step;
                    const float ga = sg[i0], gc = sg[i1]; sg[i0] = ga + gc; sg[i1] = ga - gc;
                    const float ua = su[i0], uc = su[i1]; su[i0] = ua + uc; su[i1] = ua - uc;
                }
                item.barrier(sycl::access::fence_space::local_space);
            }
            const float sn = static_cast<float>(signs_i[off + tid]);
            sg[tid] = sy_act_fn(sg[tid] * 0.0625f * sn, su[tid] * 0.0625f * sn, act_type) * sn;
            item.barrier(sycl::access::fence_space::local_space);
            for (int step = 1; step < 256; step <<= 1) {
                if (tid < 128) {
                    const int i0 = ((tid & ~(step - 1)) << 1) | (tid & (step - 1)), i1 = i0 + step;
                    const float a = sg[i0], c = sg[i1]; sg[i0] = a + c; sg[i1] = a - c;
                }
                item.barrier(sycl::access::fence_space::local_space);
            }
            sg[tid] *= 0.0625f;
            item.barrier(sycl::access::fence_space::local_space);
            if (tid < 4) {
                const int g = tid;
                float am = 0.0f, sm = 0.0f;
                for (int j = 0; j < 64; ++j) { const float v = sg[g * 64 + j]; am = sycl::fmax(am, sycl::fabs(v)); sm += v; }
                const float d = am / 127.0f, inv = (d > 0.0f) ? (1.0f / d) : 0.0f;
                auto& ob = act_q8[size_t(tok) * (I >> 6) + b * 4 + g];
                for (int j = 0; j < 64; ++j) ob.qs[j] = static_cast<int8_t>(sycl::clamp(static_cast<int>(sycl::rint(sg[g * 64 + j] * inv)), -127, 127));
                ob.d = d; ob.s = sm;
            }
        });
    });
}

void odce8_v2_moe_router(const float* logits, const float* exp_bias, int N, int E, int top_k,
                         int router_type, int norm_topk_prob, float w_scale, int n_group, int topk_group,
                         int32_t* out_ids, float* out_wts, cudaStream_t s) {
    if (N <= 0 || E <= 0 || E > 512 || top_k <= 0 || n_group > 64) return;
    sy::queue_of(s).parallel_for(sycl::range<1>(N), [=](sycl::id<1> id) {
        const int tok = static_cast<int>(id[0]);
        const float* lg = logits + size_t(tok) * E;
        float probs[512], sel[512];
        if (router_type == 1) {
            for (int e = 0; e < E; ++e) {
                const float p = 1.0f / (1.0f + sycl::exp(-lg[e]));
                probs[e] = p;
                sel[e] = exp_bias ? (p + exp_bias[e]) : p;
            }
        } else {
            float mx = -INFINITY, sum = 0.0f;
            for (int e = 0; e < E; ++e) mx = sycl::fmax(mx, lg[e]);
            for (int e = 0; e < E; ++e) { const float ex = sycl::exp(lg[e] - mx); probs[e] = ex; sum += ex; }
            const float inv = (sum > 0.0f) ? (1.0f / sum) : 0.0f;
            for (int e = 0; e < E; ++e) {
                const float p = probs[e] * inv;
                probs[e] = p;
                sel[e] = exp_bias ? (p + exp_bias[e]) : p;
            }
        }
        if (n_group > 1 && topk_group > 0 && topk_group < n_group && (E % n_group) == 0) {
            const int epg = E / n_group;
            float gs[64];
            for (int g = 0; g < n_group; ++g) {
                float t1 = -INFINITY, t2 = -INFINITY;
                for (int j = 0; j < epg; ++j) {
                    const float v = sel[g * epg + j];
                    if (v > t1) { t2 = t1; t1 = v; }
                    else if (v > t2) { t2 = v; }
                }
                gs[g] = (router_type == 1 && epg > 1) ? (t1 + t2) : t1;
            }
            uint64_t keep_mask = 0;
            for (int k = 0; k < topk_group; ++k) {
                float bv = -INFINITY; int bi = 0;
                for (int g = 0; g < n_group; ++g) {
                    if ((keep_mask & (1ull << g)) == 0 && gs[g] > bv) { bv = gs[g]; bi = g; }
                }
                keep_mask |= (1ull << bi);
            }
            for (int g = 0; g < n_group; ++g) {
                if ((keep_mask & (1ull << g)) == 0) {
                    for (int j = 0; j < epg; ++j) sel[g * epg + j] = -INFINITY;
                }
            }
        }
        float wsum = 0.0f;
        for (int k = 0; k < top_k; ++k) {
            float bv = -INFINITY; int bi = 0;
            for (int e = 0; e < E; ++e) {
                if (sel[e] > bv || (sel[e] == bv && e < bi)) { bv = sel[e]; bi = e; }
            }
            sel[bi] = -INFINITY;
            out_ids[tok * top_k + k] = bi;
            out_wts[tok * top_k + k] = probs[bi];
            wsum += probs[bi];
        }
        const float wn = (norm_topk_prob && wsum > 0.0f) ? (w_scale / wsum) : w_scale;
        for (int k = 0; k < top_k; ++k) out_wts[tok * top_k + k] *= wn;
    });
}

void odce8_v2_moe_gu_q8(const uint8_t* slab_base, const V2ExpertDesc* descs, uint32_t,
                        const int32_t* topk_ids, const strata::ling32::gpu::Q8Blk* x_q8,
                        int N, int top_k, int H, int moe_I, float* gu_rot_out, cudaStream_t s) {
    const uint8_t* e12 = sy_e8p12_tab_dev(s);
    const int8_t* lut = sy_qtip_lut_dev(s);
    const int M = 2 * moe_I, nsb = H >> 8, k_q8 = H >> 6, pairs = N * top_k;
    const size_t n_sg = (M + 3) / 4;
    sy::queue_of(s).parallel_for(
        sycl::nd_range<2>(sycl::range<2>(pairs, n_sg * 128), sycl::range<2>(1, 128)),
        [=](sycl::nd_item<2> item) [[sycl::reqd_sub_group_size(32)]] {
            auto sg = item.get_sub_group();
            const int row = static_cast<int>(item.get_group(1)) * 4 + static_cast<int>(sg.get_group_linear_id());
            if (row >= M) return;
            const int lane = static_cast<int>(sg.get_local_linear_id());
            const int p = static_cast<int>(item.get_group(0));
            const int tok = p / top_k;
            const auto& dsc = descs[topk_ids[p]];
            const int sbb = strata::q4lite::sb_bytes(dsc.gu_code);
            const uint8_t* wrow = slab_base + dsc.gu_off + size_t(row) * nsb * sbb;
            const auto* xrow = x_q8 + size_t(tok) * k_q8;
            float acc = 0.0f;
            for (int sb = 0; sb < nsb; ++sb) acc += sy_decode_dot_q8(wrow + sb * sbb, dsc.gu_code, lane, xrow[sb * 4 + (lane >> 3)], e12, lut);
            const float sum = sycl::reduce_over_group(sg, acc, sycl::plus<float>());
            if (lane == 0) gu_rot_out[size_t(p) * M + row] = sum;
        });
}

void odce8_v2_moe_act_rht_q8(const float* gu_rot, const int8_t* signs_i,
                             strata::ling32::gpu::Q8Blk* act_q8, int M_pairs, int moe_I, int act_type, cudaStream_t s) {
    const int nb = moe_I / 256;
    sy::queue_of(s).submit([&](sycl::handler& cgh) {
        sycl::local_accessor<float, 1> sg(sycl::range<1>(256), cgh);
        sycl::local_accessor<float, 1> su(sycl::range<1>(256), cgh);
        cgh.parallel_for(sycl::nd_range<2>(sycl::range<2>(M_pairs, nb * 256), sycl::range<2>(1, 256)), [=](sycl::nd_item<2> item) {
            const int p = static_cast<int>(item.get_group(0)), b = static_cast<int>(item.get_group(1)), tid = static_cast<int>(item.get_local_id(1));
            const int off = b * 256;
            const float* g0 = gu_rot + size_t(p) * 2 * moe_I + off;
            sg[tid] = g0[tid]; su[tid] = g0[moe_I + tid];
            item.barrier(sycl::access::fence_space::local_space);
            for (int step = 1; step < 256; step <<= 1) {
                if (tid < 128) {
                    const int i0 = ((tid & ~(step - 1)) << 1) | (tid & (step - 1)), i1 = i0 + step;
                    const float ga = sg[i0], gc = sg[i1]; sg[i0] = ga + gc; sg[i1] = ga - gc;
                    const float ua = su[i0], uc = su[i1]; su[i0] = ua + uc; su[i1] = ua - uc;
                }
                item.barrier(sycl::access::fence_space::local_space);
            }
            const float sn = static_cast<float>(signs_i[off + tid]);
            sg[tid] = sy_act_fn(sg[tid] * 0.0625f * sn, su[tid] * 0.0625f * sn, act_type) * sn;
            item.barrier(sycl::access::fence_space::local_space);
            for (int step = 1; step < 256; step <<= 1) {
                if (tid < 128) {
                    const int i0 = ((tid & ~(step - 1)) << 1) | (tid & (step - 1)), i1 = i0 + step;
                    const float a = sg[i0], c = sg[i1]; sg[i0] = a + c; sg[i1] = a - c;
                }
                item.barrier(sycl::access::fence_space::local_space);
            }
            sg[tid] *= 0.0625f;
            item.barrier(sycl::access::fence_space::local_space);
            if (tid < 4) {
                const int g = tid;
                float am = 0.0f, sm = 0.0f;
                for (int j = 0; j < 64; ++j) { const float v = sg[g * 64 + j]; am = sycl::fmax(am, sycl::fabs(v)); sm += v; }
                const float d = am / 127.0f, inv = (d > 0.0f) ? (1.0f / d) : 0.0f;
                auto& ob = act_q8[size_t(p) * (moe_I >> 6) + b * 4 + g];
                for (int j = 0; j < 64; ++j) ob.qs[j] = static_cast<int8_t>(sycl::clamp(static_cast<int>(sycl::rint(sg[g * 64 + j] * inv)), -127, 127));
                ob.d = d; ob.s = sm;
            }
        });
    });
}

void odce8_v2_moe_dn_q8(const uint8_t* slab_base, const V2ExpertDesc* descs, uint32_t,
                        const int32_t* topk_ids, const strata::ling32::gpu::Q8Blk* act_q8,
                        int N, int top_k, int H, int moe_I, float* dn_rot_out, cudaStream_t s) {
    const uint8_t* e12 = sy_e8p12_tab_dev(s);
    const int8_t* lut = sy_qtip_lut_dev(s);
    const int nsb = moe_I >> 8, k_q8 = moe_I >> 6, pairs = N * top_k;
    const size_t n_sg = (H + 3) / 4;
    sy::queue_of(s).parallel_for(
        sycl::nd_range<2>(sycl::range<2>(pairs, n_sg * 128), sycl::range<2>(1, 128)),
        [=](sycl::nd_item<2> item) [[sycl::reqd_sub_group_size(32)]] {
            auto sg = item.get_sub_group();
            const int row = static_cast<int>(item.get_group(1)) * 4 + static_cast<int>(sg.get_group_linear_id());
            if (row >= H) return;
            const int lane = static_cast<int>(sg.get_local_linear_id());
            const int p = static_cast<int>(item.get_group(0));
            const auto& dsc = descs[topk_ids[p]];
            const int sbb = strata::q4lite::sb_bytes(dsc.dn_code);
            const uint8_t* wrow = slab_base + dsc.dn_off + size_t(row) * nsb * sbb;
            const auto* xrow = act_q8 + size_t(p) * k_q8;
            float acc = 0.0f;
            for (int sb = 0; sb < nsb; ++sb) acc += sy_decode_dot_q8(wrow + sb * sbb, dsc.dn_code, lane, xrow[sb * 4 + (lane >> 3)], e12, lut);
            const float sum = sycl::reduce_over_group(sg, acc, sycl::plus<float>());
            if (lane == 0) dn_rot_out[size_t(p) * H + row] = sum;
        });
}

void odce8_v2_moe_merge_inv_rht(const float* dn_rot, const float* topk_wts, const int8_t* signs_h,
                                float* out, int N, int top_k, int H, cudaStream_t s) {
    const int nb = H / 256;
    sy::queue_of(s).submit([&](sycl::handler& cgh) {
        sycl::local_accessor<float, 1> sh(sycl::range<1>(256), cgh);
        cgh.parallel_for(sycl::nd_range<2>(sycl::range<2>(N, nb * 256), sycl::range<2>(1, 256)), [=](sycl::nd_item<2> item) {
            const int tok = static_cast<int>(item.get_group(0)), b = static_cast<int>(item.get_group(1)), tid = static_cast<int>(item.get_local_id(1));
            const int idx = b * 256 + tid;
            float acc = 0.0f;
            for (int k = 0; k < top_k; ++k) acc = sycl::fma(topk_wts[tok * top_k + k], dn_rot[size_t(tok * top_k + k) * H + idx], acc);
            sh[tid] = acc;
            item.barrier(sycl::access::fence_space::local_space);
            for (int step = 1; step < 256; step <<= 1) {
                if (tid < 128) {
                    const int i0 = ((tid & ~(step - 1)) << 1) | (tid & (step - 1)), i1 = i0 + step;
                    const float a = sh[i0], c = sh[i1]; sh[i0] = a + c; sh[i1] = a - c;
                }
                item.barrier(sycl::access::fence_space::local_space);
            }
            out[size_t(tok) * H + idx] = sh[tid] * 0.0625f * static_cast<float>(signs_h[idx]);
        });
    });
}

}  // namespace strata::q4lite::gpu
