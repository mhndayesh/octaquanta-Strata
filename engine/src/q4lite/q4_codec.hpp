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
constexpr int kCodeE8P12 = 11, kCodeQtip25 = 12, kCodeQtip30 = 13;
constexpr int kSbWeights = 256;

Q4_HD constexpr int sb_bytes(int code) {
    return code == 1 ? 58 : code == 2 ? 70 : code == 3 ? 102 : code == 4 ? 134 : code == 5 ? 166 : code == 6 ? 198 : code == 7 ? 70 : code == 8 ? 262 : code == 9 ? 102 : code == 10 ? 70 : code == 11 ? 70 : code == 12 ? 86 : code == 13 ? 102 : 0;
}
Q4_HD constexpr bool code_supported(int code) { return sb_bytes(code) != 0; }
// q = byte - half for the unsigned-bit codes 2..6; codes 1, 7, 8, 9, 10, 11, 12, 13 carry signed integers directly
Q4_HD constexpr float sk_half(int code) { return code == 2 ? 1.5f : code == 3 ? 3.5f : code == 4 ? 7.5f : code == 5 ? 15.5f : code == 6 ? 31.5f : 0.0f; }
Q4_HD constexpr bool code_signed(int code) { return code == 1 || code == 7 || code == 8 || code == 9 || code == 10 || code == 11 || code == 12 || code == 13; }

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

// ============================================================================
// Exact QuIP# E8P12 (code 11, 70 B/sb, 2 KiB LUT, 65,536/65,536 unique pts)
// & QTIP TCQ (code 12 = 2.5 bpw 86 B/sb, code 13 = 3.0 bpw 102 B/sb, 256 B LUT)
// ============================================================================
inline constexpr int8_t kQtipGaussLutI8[256] = {
    -127, -111, -103,  -97,  -93,  -89,  -86,  -83,  -81,  -79,  -77,  -75,  -73,  -71,  -70,  -68,
     -67,  -65,  -64,  -63,  -62,  -61,  -60,  -59,  -57,  -57,  -56,  -55,  -54,  -53,  -52,  -51,
     -50,  -49,  -49,  -48,  -47,  -46,  -46,  -45,  -44,  -43,  -43,  -42,  -41,  -41,  -40,  -39,
     -39,  -38,  -37,  -37,  -36,  -36,  -35,  -34,  -34,  -33,  -33,  -32,  -32,  -31,  -31,  -30,
     -29,  -29,  -28,  -28,  -27,  -27,  -26,  -26,  -25,  -25,  -24,  -24,  -23,  -23,  -22,  -22,
     -21,  -21,  -20,  -20,  -19,  -19,  -18,  -18,  -17,  -17,  -17,  -16,  -16,  -15,  -15,  -14,
     -14,  -13,  -13,  -12,  -12,  -12,  -11,  -11,  -10,  -10,   -9,   -9,   -8,   -8,   -8,   -7,
      -7,   -6,   -6,   -5,   -5,   -5,   -4,   -4,   -3,   -3,   -2,   -2,   -2,   -1,   -1,    0,
       0,    1,    1,    2,    2,    2,    3,    3,    4,    4,    5,    5,    5,    6,    6,    7,
       7,    8,    8,    8,    9,    9,   10,   10,   11,   11,   12,   12,   12,   13,   13,   14,
      14,   15,   15,   16,   16,   17,   17,   17,   18,   18,   19,   19,   20,   20,   21,   21,
      22,   22,   23,   23,   24,   24,   25,   25,   26,   26,   27,   27,   28,   28,   29,   29,
      30,   31,   31,   32,   32,   33,   33,   34,   34,   35,   36,   36,   37,   37,   38,   39,
      39,   40,   41,   41,   42,   43,   43,   44,   45,   46,   46,   47,   48,   49,   49,   50,
      51,   52,   53,   54,   55,   56,   57,   57,   59,   60,   61,   62,   63,   64,   65,   67,
      68,   70,   71,   73,   75,   77,   79,   81,   83,   86,   89,   93,   97,  103,  111,  127
};

inline void build_e8p12_codebook(uint8_t out_cb[2048], uint8_t out_par[256]) {
    struct Cand { int n2; uint8_t v[8]; };
    Cand cands[1024];
    int cnt = 0;
    const uint8_t vals[4] = {1, 3, 5, 7};
    for (int i0 = 0; i0 < 4; ++i0) {
        int s0 = vals[i0] * vals[i0]; if (s0 > 48) break;
        for (int i1 = 0; i1 < 4; ++i1) {
            int s1 = s0 + vals[i1] * vals[i1]; if (s1 > 48) break;
            for (int i2 = 0; i2 < 4; ++i2) {
                int s2 = s1 + vals[i2] * vals[i2]; if (s2 > 48) break;
                for (int i3 = 0; i3 < 4; ++i3) {
                    int s3 = s2 + vals[i3] * vals[i3]; if (s3 > 48) break;
                    for (int i4 = 0; i4 < 4; ++i4) {
                        int s4 = s3 + vals[i4] * vals[i4]; if (s4 > 48) break;
                        for (int i5 = 0; i5 < 4; ++i5) {
                            int s5 = s4 + vals[i5] * vals[i5]; if (s5 > 48) break;
                            for (int i6 = 0; i6 < 4; ++i6) {
                                int s6 = s5 + vals[i6] * vals[i6]; if (s6 > 48) break;
                                for (int i7 = 0; i7 < 4; ++i7) {
                                    int s7 = s6 + vals[i7] * vals[i7];
                                    if (s7 <= 48 && cnt < 1024) {
                                        Cand& c = cands[cnt++];
                                        c.n2 = s7;
                                        c.v[0] = vals[i0]; c.v[1] = vals[i1]; c.v[2] = vals[i2]; c.v[3] = vals[i3];
                                        c.v[4] = vals[i4]; c.v[5] = vals[i5]; c.v[6] = vals[i6]; c.v[7] = vals[i7];
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    std::sort(cands, cands + cnt, [](const Cand& a, const Cand& b) {
        if (a.n2 != b.n2) return a.n2 < b.n2;
        for (int j = 0; j < 8; ++j) if (a.v[j] != b.v[j]) return a.v[j] < b.v[j];
        return false;
    });
    for (int i = 0; i < 256; ++i) {
        uint8_t p = 0;
        for (int j = 0; j < 8; ++j) {
            out_cb[i * 8 + j] = cands[i].v[j];
            p ^= static_cast<uint8_t>((cands[i].v[j] >> 1) & 1u);
        }
        out_par[i] = p;
    }
}

struct E8P12Tables {
    uint8_t cb[2048];
    uint8_t par[256];
};

inline const E8P12Tables& e8p12_tables() {
    static const E8P12Tables tab = []() {
        E8P12Tables t{};
        build_e8p12_codebook(t.cb, t.par);
        return t;
    }();
    return tab;
}

Q4_HD inline uint32_t qtip_hash_u(uint32_t u) {
    uint32_t h = u * 0x9E3779B1u;
    h ^= (h >> 16);
    h *= 0x85EBCA6Bu;
    h ^= (h >> 13);
    return h;
}

Q4_HD inline uint32_t qtip_get_edge_k5(const uint8_t* pl, int t) {
    if (t < 0) return 0u;
    const int g = t >> 3;
    const int r = t & 7;
    const int o = g * 5;
    const uint64_t v =
        static_cast<uint64_t>(pl[o + 0]) |
        (static_cast<uint64_t>(pl[o + 1]) << 8) |
        (static_cast<uint64_t>(pl[o + 2]) << 16) |
        (static_cast<uint64_t>(pl[o + 3]) << 24) |
        (static_cast<uint64_t>(pl[o + 4]) << 32);
    return static_cast<uint32_t>((v >> (5 * r)) & 0x1FULL);
}

Q4_HD inline uint32_t qtip_get_edge_k6(const uint8_t* pl, int t) {
    if (t < 0) return 0u;
    const int g = t >> 2;
    const int r = t & 3;
    const int o = g * 3;
    const uint32_t v =
        static_cast<uint32_t>(pl[o + 0]) |
        (static_cast<uint32_t>(pl[o + 1]) << 8) |
        (static_cast<uint32_t>(pl[o + 2]) << 16);
    return (v >> (6 * r)) & 0x3Fu;
}

Q4_HD inline uint32_t qtip_ld16(const uint8_t* p) {
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
    return static_cast<uint32_t>(*reinterpret_cast<const uint16_t*>(p));
#else
    uint16_t v = 0;
    std::memcpy(&v, p, 2);
    return static_cast<uint32_t>(v);
#endif
}

template <int K>
Q4_HD inline void qtip_decode_lane_i8_t(const uint8_t* pl, int lane, const int8_t* lut, uint32_t& w0, uint32_t& w1) {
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
        const uint32_t prev_s = ((e[s] << K) | e[s + 1]) & 0xFFu;
        const uint32_t u = (prev_s << K) | e[s + 2];
        const uint32_t h = qtip_hash_u(u);
        const uint32_t b0 = static_cast<uint32_t>(static_cast<uint8_t>(lut[h & 0xFFu]));
        const uint32_t b1 = static_cast<uint32_t>(static_cast<uint8_t>(lut[(h >> 8) & 0xFFu]));
        if (s < 2) lo |= (b0 << (16 * s)) | (b1 << (16 * s + 8));
        else       hi |= (b0 << (16 * (s - 2))) | (b1 << (16 * (s - 2) + 8));
    }
    w0 = lo;
    w1 = hi;
}

Q4_HD inline void qtip_decode_lane_i8(int K, const uint8_t* pl, int lane, const int8_t* lut, uint32_t& w0, uint32_t& w1) {
    if (K == 5) qtip_decode_lane_i8_t<5>(pl, lane, lut, w0, w1);
    else        qtip_decode_lane_i8_t<6>(pl, lane, lut, w0, w1);
}

#if defined(__CUDACC__) || defined(__HIPCC__)
// Pre-packed 16 KiB (K=5) / 32 KiB (K=6) pair-LUT QTIP decoder: zero hash ALU, 4x uint16_t L0/L1 loads, bit-exact.
template <int K>
__device__ __forceinline__ void qtip_decode_lane_pairlut_i8_t(
        const uint8_t* pl, int lane, const uint16_t* pair_lut, uint32_t& w0, uint32_t& w1) {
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
#endif

}  // namespace strata::q4lite
