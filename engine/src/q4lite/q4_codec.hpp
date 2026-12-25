// src/q4lite/q4_codec.hpp - the superblock codes of the Qwen4-35B-A3B routed experts, shared by the CPU reference (q4_moe_cpu.cpp) and the CUDA kernels (q4_moe.cu).
//
// A routed expert slab (Section 4 body, 16 KiB aligned) is the Ling-3.2-Air layout:  fp16 S_xd[I], then W_gu [2I, D] (gate rows 0..I-1, up rows I..2I-1) in gu_code,
// at dn_off W_dn [D, I] in dn_code.  Rows are contiguous runs of D/256 (or I/256) superblocks of 256 weights.
//
//   code 1  S1.5    58 B  = 6 B hdr + 52 B payload: base-3 ternary, 5 trits per byte (trit j of byte b = (b / 3^j) % 3 - 1, weights 5b .. 5b+4, the last 4 trits of the 260 unused)
//   code 2  S2_K    70 B  = 6 B hdr + 64 B: 2-bit, q = bits - 1.5
//   code 3  S3_K   102 B  = 6 B hdr + 96 B: 3-bit, q = bits - 3.5
//   code 4  S4_K   134 B  = 6 B hdr + 128 B: 4-bit, q = bits - 7.5
//   code 5  S5_K   166 B,  code 6  S6_K 198 B (q = bits - 15.5 / 31.5),  code 8  S8_K 262 B (int8 q)
//   code 7  S2_E8P  70 B  = 6 B hdr + 32 x u16 [ 8-bit codebook index (low byte) | 8-bit xor signs (high byte) ]: u16 number l covers the 8 weights 8l .. 8l+7,
//                         |q_j| = codebook[idx][j] (a 256 x 8 table of small non-negative integers, sq.e8p_tables of Section 1), sign of weight j = bit j of the sign byte (1 = negative)
//   header: fp16 D at byte 0, then 4 u8 sub-scales u[0..3] (one per 64 weights): the decoded weight is  q * (D * (u[g] / 255)).
//
// Both the CPU and the GPU decode to the same integers q (or half-integers for the 2..6-bit S_K) and form eff = D * (u / 255.0f) in float32.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>

#if defined(__CUDACC__) || defined(__HIPCC__)
#define Q4_HD __host__ __device__
#else
#define Q4_HD
#endif

namespace strata::q4lite {

constexpr int kCodeS15 = 1, kCodeS2K = 2, kCodeS3K = 3, kCodeS4K = 4, kCodeS5K = 5, kCodeS6K = 6, kCodeE8P = 7, kCodeS8K = 8, kCodeOdce8_3B = 9, kCodeOdce8_2B = 10;
constexpr int kSbWeights = 256;

Q4_HD constexpr int sb_bytes(int code) {
    return code == 1 ? 58 : code == 2 ? 70 : code == 3 ? 102 : code == 4 ? 134 : code == 5 ? 166 : code == 6 ? 198 : code == 7 ? 70 : code == 8 ? 262 : code == 9 ? 102 : code == 10 ? 70 : 0;
}
Q4_HD constexpr bool code_supported(int code) { return sb_bytes(code) != 0; }
// q = byte - half for the unsigned-bit codes 2..6; codes 1, 7, 8, 9, 10 carry signed integers directly
Q4_HD constexpr float sk_half(int code) { return code == 2 ? 1.5f : code == 3 ? 3.5f : code == 4 ? 7.5f : code == 5 ? 15.5f : code == 6 ? 31.5f : 0.0f; }
Q4_HD constexpr bool code_signed(int code) { return code == 1 || code == 7 || code == 8 || code == 9 || code == 10; }

constexpr float kNorm128 = 0.08838834764831845f;

// expf with only +, -, *, fma and a bit-level scale: the same instruction sequence on the host and in the kernels (CUDA's expf and the C library's differ in the last bit now and then),
// so the CPU expert and the GPU experts agree bit for bit through the SwiGLU.  Cephes expf coefficients, about 1 ulp.
Q4_HD inline float q4_expf(float x) {
    if (!(x == x)) return x;
    if (x > 88.7228f) { union { uint32_t u; float f; } inf; inf.u = 0x7F800000u; return inf.f; }
    if (x < -87.3365f) return 0.0f;
    const float z = fmaf(x, 1.44269504088896341f, 0.5f);
    float n = floorf(z);
    float r = fmaf(-n, 0.693359375f, x);
    r = fmaf(-n, -2.12194440e-4f, r);
    float y = 1.9875691500E-4f;
    y = fmaf(y, r, 1.3981999507E-3f);
    y = fmaf(y, r, 8.3334519073E-3f);
    y = fmaf(y, r, 4.1665795894E-2f);
    y = fmaf(y, r, 1.6666665459E-1f);
    y = fmaf(y, r, 5.0000001201E-1f);
    const float rr = r * r;
    y = fmaf(y, rr, r);
    y = y + 1.0f;
    const int ni = static_cast<int>(n);
    union { uint32_t u; float f; } sc;
    sc.u = static_cast<uint32_t>(ni + 127) << 23;
    return y * sc.f;
}
Q4_HD inline float q4_silu(float x) { return x / (1.0f + q4_expf(-x)); }
// SwiGLU as the model has it (hidden_act silu): silu(g) * u; lim > 0 selects Ling's clamped forms (kept for the Ling-layout experts of other models)
Q4_HD inline float q4_swiglu(float g, float u, float lim, int post_silu) {
    if (lim > 0.0f) {
        const float gg = post_silu ? fminf(q4_silu(g), lim) : q4_silu(fminf(g, lim));
        return gg * fmaxf(-lim, fminf(u, lim));
    }
    return q4_silu(g) * u;
}

// The 256 x 8 E8P magnitude codebook (what Section 1 stores as sq.e8p_tables), built exactly as _build_e8p_codebook_256 of the Ling hand-off pack golden does.
inline void build_e8p_codebook(uint8_t out[2048]) {
    int n = 0;
    auto put = [&](const int (&v)[8]) {
        for (int j = 0; j < 8; ++j) out[n * 8 + j] = static_cast<uint8_t>(v[j]);
        ++n;
    };
    { const int v[8] = {0, 0, 0, 0, 0, 0, 0, 0}; put(v); }
    for (int a = 0; a < 8; ++a)
        for (int b = a + 1; b < 8; ++b) { int v[8] = {0, 0, 0, 0, 0, 0, 0, 0}; v[a] = 2; v[b] = 2; put(v); }
    { const int v[8] = {1, 1, 1, 1, 1, 1, 1, 1}; put(v); }
    for (int a = 0; a < 8; ++a) { int v[8] = {0, 0, 0, 0, 0, 0, 0, 0}; v[a] = 4; put(v); }
    for (int a = 0; a < 8; ++a)
        for (int b = a + 1; b < 8; ++b)
            for (int c = b + 1; c < 8; ++c)
                for (int d = c + 1; d < 8; ++d) { int v[8] = {0, 0, 0, 0, 0, 0, 0, 0}; v[a] = v[b] = v[c] = v[d] = 2; put(v); }
    for (int a = 0; a < 8; ++a) { int v[8] = {1, 1, 1, 1, 1, 1, 1, 1}; v[a] = 3; put(v); }
    for (int a = 0; a < 8; ++a)   // 6 twos, 2 zeros: itertools.combinations(range(8), 6) order
        for (int b = a + 1; b < 8; ++b)
            for (int c = b + 1; c < 8; ++c)
                for (int d = c + 1; d < 8; ++d)
                    for (int e = d + 1; e < 8; ++e)
                        for (int f = e + 1; f < 8; ++f) { int v[8] = {0, 0, 0, 0, 0, 0, 0, 0}; v[a] = v[b] = v[c] = v[d] = v[e] = v[f] = 2; put(v); }
    for (int a = 0; a < 8; ++a)
        for (int b = a + 1; b < 8; ++b) { int v[8] = {1, 1, 1, 1, 1, 1, 1, 1}; v[a] = 3; v[b] = 3; put(v); }
    for (int p4 = 0; p4 < 8; ++p4) {   // one 4, two 2s: the combinations of the remaining 7 positions whose (p4 + a + b) is even
        int rem[7], k = 0;
        for (int i = 0; i < 8; ++i)
            if (i != p4) rem[k++] = i;
        for (int i = 0; i < 7; ++i)
            for (int j = i + 1; j < 7; ++j)
                if (((p4 + rem[i] + rem[j]) % 2) == 0) { int v[8] = {0, 0, 0, 0, 0, 0, 0, 0}; v[p4] = 4; v[rem[i]] = 2; v[rem[j]] = 2; put(v); }
    }
}

// Exact ODCE8 Voronoi E8/8E8 (code 9, 3-bit) & E8/4E8 (code 10, 2-bit) lattice decoders.
// Output: 8 signed int8 values equal to 2 * p[i] (in [-8..+8] for 3-bit, [-4..+4] for 2-bit),
// so the superblock scale stores 0.5f * inv_scale (exact 0.000000 rounding error).
Q4_HD inline void odce8_nearest_d8(const float x[8], float z[8]) {
    float sum_z = 0.0f;
    float max_abs_diff = -1.0f;
    int max_idx = 0;
    float max_diff = 0.0f;
    for (int i = 0; i < 8; ++i) {
        float zi = rintf(x[i]);
        float d = x[i] - zi;
        float ad = fabsf(d);
        z[i] = zi;
        sum_z += zi;
        if (ad > max_abs_diff) {
            max_abs_diff = ad;
            max_idx = i;
            max_diff = d;
        }
    }
    if (static_cast<int>(rintf(sum_z)) & 1) {
        z[max_idx] += (max_diff >= 0.0f) ? 1.0f : -1.0f;
    }
}

Q4_HD inline void odce8_nearest_e8(const float x[8], float p[8]) {
    float p1[8], p2[8], xm[8];
    odce8_nearest_d8(x, p1);
    for (int i = 0; i < 8; ++i) xm[i] = x[i] - 0.5f;
    odce8_nearest_d8(xm, p2);
    float d1 = 0.0f, d2 = 0.0f;
    for (int i = 0; i < 8; ++i) {
        p2[i] += 0.5f;
        float e1 = x[i] - p1[i];
        float e2 = x[i] - p2[i];
        d1 += e1 * e1;
        d2 += e2 * e2;
    }
    if (d1 <= d2) {
        for (int i = 0; i < 8; ++i) p[i] = p1[i];
    } else {
        for (int i = 0; i < 8; ++i) p[i] = p2[i];
    }
}

Q4_HD inline void odce8_decode_3bytes_f32(uint8_t b0, uint8_t b1, uint8_t b2, float out8[8]) {
    uint32_t bits = static_cast<uint32_t>(b0) | (static_cast<uint32_t>(b1) << 8) | (static_cast<uint32_t>(b2) << 16);
    float u0 = static_cast<float>(bits & 7U);
    float u1 = static_cast<float>((bits >> 3) & 7U);
    float u2 = static_cast<float>((bits >> 6) & 7U);
    float u3 = static_cast<float>((bits >> 9) & 7U);
    float u4 = static_cast<float>((bits >> 12) & 7U);
    float u5 = static_cast<float>((bits >> 15) & 7U);
    float u6 = static_cast<float>((bits >> 18) & 7U);
    float u7 = static_cast<float>((bits >> 21) & 7U);
    float h = 0.5f * u7;
    float q[8], q8[8], c[8];
    q[0] = (2.0f * u0 - u1) + h;
    q[1] = (u1 - u2) + h;
    q[2] = (u2 - u3) + h;
    q[3] = (u3 - u4) + h;
    q[4] = (u4 - u5) + h;
    q[5] = (u5 - u6) + h;
    q[6] = u6 + h;
    q[7] = h;
    for (int i = 0; i < 8; ++i) q8[i] = q[i] * 0.125f;
    odce8_nearest_e8(q8, c);
    for (int i = 0; i < 8; ++i) out8[i] = q[i] - 8.0f * c[i];
}

Q4_HD inline void odce8_decode_2bytes_f32(uint8_t b0, uint8_t b1, float out8[8]) {
    uint32_t bits = static_cast<uint32_t>(b0) | (static_cast<uint32_t>(b1) << 8);
    float u0 = static_cast<float>(bits & 3U);
    float u1 = static_cast<float>((bits >> 2) & 3U);
    float u2 = static_cast<float>((bits >> 4) & 3U);
    float u3 = static_cast<float>((bits >> 6) & 3U);
    float u4 = static_cast<float>((bits >> 8) & 3U);
    float u5 = static_cast<float>((bits >> 10) & 3U);
    float u6 = static_cast<float>((bits >> 12) & 3U);
    float u7 = static_cast<float>((bits >> 14) & 3U);
    float h = 0.5f * u7;
    float q[8], q4[8], c[8];
    q[0] = (2.0f * u0 - u1) + h;
    q[1] = (u1 - u2) + h;
    q[2] = (u2 - u3) + h;
    q[3] = (u3 - u4) + h;
    q[4] = (u4 - u5) + h;
    q[5] = (u5 - u6) + h;
    q[6] = u6 + h;
    q[7] = h;
    for (int i = 0; i < 8; ++i) q4[i] = q[i] * 0.25f;
    odce8_nearest_e8(q4, c);
    for (int i = 0; i < 8; ++i) out8[i] = q[i] - 4.0f * c[i];
}

Q4_HD inline void odce8_decode_3bytes_i8(uint8_t b0, uint8_t b1, uint8_t b2, uint32_t& w0, uint32_t& w1) {
    float p[8];
    odce8_decode_3bytes_f32(b0, b1, b2, p);
    uint32_t lo = 0, hi = 0;
    for (int i = 0; i < 4; ++i) {
        lo |= static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(rintf(2.0f * p[i])))) << (i * 8);
        hi |= static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(rintf(2.0f * p[i + 4])))) << (i * 8);
    }
    w0 = lo;
    w1 = hi;
}

Q4_HD inline void odce8_decode_2bytes_i8(uint8_t b0, uint8_t b1, uint32_t& w0, uint32_t& w1) {
    float p[8];
    odce8_decode_2bytes_f32(b0, b1, p);
    uint32_t lo = 0, hi = 0;
    for (int i = 0; i < 4; ++i) {
        lo |= static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(rintf(2.0f * p[i])))) << (i * 8);
        hi |= static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(rintf(2.0f * p[i + 4])))) << (i * 8);
    }
    w0 = lo;
    w1 = hi;
}

inline float q4_fp16_to_f32(uint16_t h) {
    const uint32_t s = (static_cast<uint32_t>(h) >> 15) & 1u;
    const uint32_t e = (static_cast<uint32_t>(h) >> 10) & 0x1Fu;
    const uint32_t m = static_cast<uint32_t>(h) & 0x3FFu;
    float v;
    if (e == 0) v = std::ldexp(static_cast<float>(m), -24);
    else if (e == 31) v = m ? std::nanf("") : INFINITY;
    else v = std::ldexp(static_cast<float>(m | 0x400u), static_cast<int>(e) - 25);
    return s ? -v : v;
}

inline uint16_t q4_f32_to_fp16(float f) {
    uint32_t x = 0;
    std::memcpy(&x, &f, 4);
    const uint32_t sign = (x >> 16) & 0x8000u;
    int32_t exp = static_cast<int32_t>((x >> 23) & 0xFFu) - 127 + 15;
    uint32_t mant = x & 0x7FFFFFu;
    if (exp >= 31) return static_cast<uint16_t>(sign | 0x7BFFu);
    if (exp <= 0) {
        if (exp < -10) return static_cast<uint16_t>(sign);
        mant = (mant | 0x800000u) >> (1 - exp);
        return static_cast<uint16_t>(sign | ((mant + 0x1000u) >> 13));
    }
    const uint32_t r = mant + 0x1000u;
    if (r & 0x800000u) {
        ++exp;
        if (exp >= 31) return static_cast<uint16_t>(sign | 0x7BFFu);
        return static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp) << 10));
    }
    return static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp) << 10) | (r >> 13));
}

// Load-time host compaction: S8_K (262 B / 256 weights) -> S4_K (134 B / 256 weights).
// S4_K nibble layout matches sk_codecs.cpp unpack_s4k_sb: low nibble = even weight, high nibble = odd weight.
inline void reencode_s8k_to_s4k(const uint8_t* src, uint8_t* dst, size_t n_sb) {
    for (size_t s = 0; s < n_sb; ++s) {
        const uint8_t* sb_in = src + s * 262;
        uint8_t* sb_out = dst + s * 134;
        uint16_t dh_in = 0;
        std::memcpy(&dh_in, sb_in, 2);
        const float d_in = q4_fp16_to_f32(dh_in);
        float w[256];
        float amax[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        for (int g = 0; g < 4; ++g) {
            const float eff_in = d_in * (static_cast<float>(sb_in[2 + g]) / 255.0f);
            const int8_t* q_in = reinterpret_cast<const int8_t*>(sb_in + 6 + g * 64);
            float gm = 0.0f;
            for (int i = 0; i < 64; ++i) {
                const float v = static_cast<float>(q_in[i]) * eff_in;
                w[g * 64 + i] = v;
                const float av = fabsf(v);
                if (av > gm) gm = av;
            }
            amax[g] = gm;
        }
        const float max_a = std::max({amax[0], amax[1], amax[2], amax[3]});
        if (max_a <= 0.0f) {
            std::memset(sb_out, 0, 134);
            continue;
        }
        const uint16_t dh_out = q4_f32_to_fp16(max_a / 7.5f);
        const float d_out = q4_fp16_to_f32(dh_out);
        std::memcpy(sb_out, &dh_out, 2);
        uint8_t q_out[256];
        for (int g = 0; g < 4; ++g) {
            if (d_out <= 0.0f || amax[g] <= 0.0f) {
                sb_out[2 + g] = 0;
                for (int i = 0; i < 64; ++i) q_out[g * 64 + i] = 8;
                continue;
            }
            int u = static_cast<int>(std::lrintf((amax[g] / (7.5f * d_out)) * 255.0f));
            u = std::max(1, std::min(255, u));
            sb_out[2 + g] = static_cast<uint8_t>(u);
            const float inv_eff = 1.0f / (d_out * (static_cast<float>(u) / 255.0f));
            for (int i = 0; i < 64; ++i) {
                int q = static_cast<int>(std::lrintf(w[g * 64 + i] * inv_eff + 7.5f));
                q_out[g * 64 + i] = static_cast<uint8_t>(std::max(0, std::min(15, q)));
            }
        }
        uint8_t* pl = sb_out + 6;
        for (int i = 0; i < 128; ++i) {
            pl[i] = static_cast<uint8_t>((q_out[2 * i] & 0x0Fu) | ((q_out[2 * i + 1] & 0x0Fu) << 4));
        }
    }
}

// Load-time host compaction: S8_K (262 B / 256 weights) -> S6_K (198 B / 256 weights).
// Layout matches sk_codecs.cpp unpack_s6k_sb: pl[0..127] = low 4 bits (lo=even, hi=odd), pl[128..191] = high 2 bits (4 per byte).
inline void reencode_s8k_to_s6k(const uint8_t* src, uint8_t* dst, size_t n_sb) {
    for (size_t s = 0; s < n_sb; ++s) {
        const uint8_t* sb_in = src + s * 262;
        uint8_t* sb_out = dst + s * 198;
        uint16_t dh_in = 0;
        std::memcpy(&dh_in, sb_in, 2);
        const float d_in = q4_fp16_to_f32(dh_in);
        float w[256];
        float amax[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        for (int g = 0; g < 4; ++g) {
            const float eff_in = d_in * (static_cast<float>(sb_in[2 + g]) / 255.0f);
            const int8_t* q_in = reinterpret_cast<const int8_t*>(sb_in + 6 + g * 64);
            float gm = 0.0f;
            for (int i = 0; i < 64; ++i) {
                const float v = static_cast<float>(q_in[i]) * eff_in;
                w[g * 64 + i] = v;
                const float av = fabsf(v);
                if (av > gm) gm = av;
            }
            amax[g] = gm;
        }
        const float max_a = std::max({amax[0], amax[1], amax[2], amax[3]});
        if (max_a <= 0.0f) {
            std::memset(sb_out, 0, 198);
            continue;
        }
        const uint16_t dh_out = q4_f32_to_fp16(max_a / 31.5f);
        const float d_out = q4_fp16_to_f32(dh_out);
        std::memcpy(sb_out, &dh_out, 2);
        uint8_t q_out[256];
        for (int g = 0; g < 4; ++g) {
            if (d_out <= 0.0f || amax[g] <= 0.0f) {
                sb_out[2 + g] = 0;
                for (int i = 0; i < 64; ++i) q_out[g * 64 + i] = 32;
                continue;
            }
            int u = static_cast<int>(std::lrintf((amax[g] / (31.5f * d_out)) * 255.0f));
            u = std::max(1, std::min(255, u));
            sb_out[2 + g] = static_cast<uint8_t>(u);
            const float inv_eff = 1.0f / (d_out * (static_cast<float>(u) / 255.0f));
            for (int i = 0; i < 64; ++i) {
                int q = static_cast<int>(std::lrintf(w[g * 64 + i] * inv_eff + 31.5f));
                q_out[g * 64 + i] = static_cast<uint8_t>(std::max(0, std::min(63, q)));
            }
        }
        uint8_t* pl = sb_out + 6;
        for (int i = 0; i < 128; ++i) {
            pl[i] = static_cast<uint8_t>((q_out[2 * i] & 0x0Fu) | ((q_out[2 * i + 1] & 0x0Fu) << 4));
        }
        uint8_t* ph = pl + 128;
        for (int i = 0; i < 64; ++i) {
            ph[i] = static_cast<uint8_t>(((q_out[4 * i] >> 4) & 3u) |
                                         (((q_out[4 * i + 1] >> 4) & 3u) << 2) |
                                         (((q_out[4 * i + 2] >> 4) & 3u) << 4) |
                                         (((q_out[4 * i + 3] >> 4) & 3u) << 6));
        }
    }
}

}  // namespace strata::q4lite
