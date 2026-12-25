// metal/tests/sk_codes_parity.cpp - sk_codes.metal (the S_K family, codes 1..8 of the .strata container) against an independent CPU decode.
// Random superblocks (small fp16 D, random sub-block scales, random payload; S1.5 bytes below 243), every code, 1 / 4 / 16 tokens, awkward
// row counts, K = 512 and 2048; the reference decodes weight by weight following ling32_squant_codecs_v11.py decode_sk_gpu and sums in double.
#include "mtl_rt.h"
#include "ref_quant.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#include "sk_e8p_tab.inc"
#include <algorithm>

namespace {
int sbb(int c) { return c == 1 ? 58 : (c == 2 || c == 7 || c == 10 || c == 11) ? 70 : c == 12 ? 86 : (c == 3 || c == 9 || c == 13) ? 102 : c == 4 ? 134 : c == 5 ? 166 : c == 6 ? 198 : 262; }

static const int8_t kQtipLutRef[256] = {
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

struct E8p12Ref { uint8_t cb[2048]; uint8_t par[256]; };
static const E8p12Ref& e8p12_ref() {
    static const E8p12Ref t = []() {
        E8p12Ref r{};
        struct C { int n2; uint8_t v[8]; };
        C cands[1024]; int cnt = 0;
        const uint8_t vals[4] = {1, 3, 5, 7};
        for (int i0 = 0; i0 < 4; ++i0) for (int i1 = 0; i1 < 4; ++i1) for (int i2 = 0; i2 < 4; ++i2) for (int i3 = 0; i3 < 4; ++i3)
        for (int i4 = 0; i4 < 4; ++i4) for (int i5 = 0; i5 < 4; ++i5) for (int i6 = 0; i6 < 4; ++i6) for (int i7 = 0; i7 < 4; ++i7) {
            const int n2 = vals[i0]*vals[i0] + vals[i1]*vals[i1] + vals[i2]*vals[i2] + vals[i3]*vals[i3]
                         + vals[i4]*vals[i4] + vals[i5]*vals[i5] + vals[i6]*vals[i6] + vals[i7]*vals[i7];
            if (n2 <= 48 && cnt < 1024) {
                C& c = cands[cnt++]; c.n2 = n2;
                c.v[0]=vals[i0]; c.v[1]=vals[i1]; c.v[2]=vals[i2]; c.v[3]=vals[i3];
                c.v[4]=vals[i4]; c.v[5]=vals[i5]; c.v[6]=vals[i6]; c.v[7]=vals[i7];
            }
        }
        std::sort(cands, cands + cnt, [](const C& a, const C& b) {
            if (a.n2 != b.n2) return a.n2 < b.n2;
            for (int j = 0; j < 8; ++j) if (a.v[j] != b.v[j]) return a.v[j] < b.v[j];
            return false;
        });
        for (int i = 0; i < 256; ++i) {
            uint8_t p = 0;
            for (int j = 0; j < 8; ++j) { r.cb[i*8+j] = cands[i].v[j]; p ^= uint8_t((cands[i].v[j] >> 1) & 1u); }
            r.par[i] = p;
        }
        return r;
    }();
    return t;
}

static uint32_t qtip_hash_ref(uint32_t u) {
    uint32_t h = u * 0x9E3779B1u; h ^= (h >> 16); h *= 0x85EBCA6Bu; h ^= (h >> 13); return h;
}
static uint32_t qtip_edge_ref(const uint8_t* pl, int k, int t) {
    if (t < 0) return 0u;
    if (k == 5) {
        const int o = (t >> 3) * 5;
        uint64_t v = uint64_t(pl[o]) | (uint64_t(pl[o+1])<<8) | (uint64_t(pl[o+2])<<16) | (uint64_t(pl[o+3])<<24) | (uint64_t(pl[o+4])<<32);
        return uint32_t((v >> (5 * (t & 7))) & 0x1Full);
    }
    const int o = (t >> 2) * 3;
    uint32_t v = uint32_t(pl[o]) | (uint32_t(pl[o+1])<<8) | (uint32_t(pl[o+2])<<16);
    return (v >> (6 * (t & 3))) & 0x3Fu;
}

static void odce8_d8_ref(const double x[8], double z[8]) {
    double sum_z = 0.0, max_ad = -1.0, max_d = 0.0;
    int max_i = 0;
    for (int i = 0; i < 8; ++i) {
        const double zi = std::rint(x[i]), d = x[i] - zi, ad = std::fabs(d);
        z[i] = zi; sum_z += zi;
        if (ad > max_ad) { max_ad = ad; max_i = i; max_d = d; }
    }
    if (((int) std::rint(sum_z)) & 1) z[max_i] += (max_d >= 0.0) ? 1.0 : -1.0;
}
static void odce8_e8_ref(const double x[8], double p[8]) {
    double p1[8], p2[8], xm[8];
    odce8_d8_ref(x, p1);
    for (int i = 0; i < 8; ++i) xm[i] = x[i] - 0.5;
    odce8_d8_ref(xm, p2);
    double d1 = 0.0, d2 = 0.0;
    for (int i = 0; i < 8; ++i) {
        p2[i] += 0.5;
        d1 += (x[i] - p1[i]) * (x[i] - p1[i]);
        d2 += (x[i] - p2[i]) * (x[i] - p2[i]);
    }
    for (int i = 0; i < 8; ++i) p[i] = (d1 <= d2) ? p1[i] : p2[i];
}

// weight i (0..255) of a superblock, as the python decoder gives it
double weight(const uint8_t* blk, int code, int i) {
    uint16_t dh;
    std::memcpy(&dh, blk, 2);
    const double D = ref::f16_to_f32(dh);
    const int g = i / 64;
    const double eff = D * (blk[2 + g] / 255.0);
    const uint8_t* pl = blk + 6;
    double q = 0;
    if (code == 8) q = (int8_t) pl[i];
    else if (code == 9 || code == 10) {
        const int grp = i / 8, j = i % 8;
        const uint32_t bits = (code == 9)
            ? (uint32_t(pl[3 * grp]) | (uint32_t(pl[3 * grp + 1]) << 8) | (uint32_t(pl[3 * grp + 2]) << 16))
            : (uint32_t(pl[2 * grp]) | (uint32_t(pl[2 * grp + 1]) << 8));
        const int sh = (code == 9) ? 3 : 2;
        const uint32_t m = (code == 9) ? 7u : 3u;
        const double u0 = double(bits & m), u1 = double((bits >> sh) & m), u2 = double((bits >> (2 * sh)) & m), u3 = double((bits >> (3 * sh)) & m);
        const double u4 = double((bits >> (4 * sh)) & m), u5 = double((bits >> (5 * sh)) & m), u6 = double((bits >> (6 * sh)) & m), u7 = double((bits >> (7 * sh)) & m);
        const double h = 0.5 * u7;
        double qv[8] = {(2.0 * u0 - u1) + h, (u1 - u2) + h, (u2 - u3) + h, (u3 - u4) + h, (u4 - u5) + h, (u5 - u6) + h, u6 + h, h};
        double qs[8], c[8];
        const double sc = (code == 9) ? 0.125 : 0.25, mul = (code == 9) ? 8.0 : 4.0;
        for (int k = 0; k < 8; ++k) qs[k] = qv[k] * sc;
        odce8_e8_ref(qs, c);
        q = std::rint(2.0 * (qv[j] - mul * c[j]));
    }
    else if (code == 11) {
        const E8p12Ref& t12 = e8p12_ref();
        const int grp = i / 8, j = i % 8;
        const int idx = pl[2 * grp];
        const uint8_t flags = pl[2 * grp + 1];
        const uint32_t sg7 = flags & 0x7Fu;
        uint32_t pc = 0; for (int b = 0; b < 7; ++b) pc += (sg7 >> b) & 1u;
        const uint32_t sg = sg7 | (((pc ^ uint32_t(t12.par[idx])) & 1u) << 7);
        const int m2 = 2 * int(t12.cb[idx * 8 + j]);
        q = (((sg >> j) & 1u) ? -m2 : m2) + ((flags & 0x80u) ? -1 : 1);
    } else if (code == 12 || code == 13) {
        const int K = (code == 12) ? 5 : 6;
        const int step = i >> 1, sub = i & 1;
        const uint32_t e0 = qtip_edge_ref(pl, K, step - 2);
        const uint32_t e1 = qtip_edge_ref(pl, K, step - 1);
        const uint32_t e2 = qtip_edge_ref(pl, K, step);
        const uint32_t u = ((((e0 << K) | e1) & 0xFFu) << K) | e2;
        const uint32_t h = qtip_hash_ref(u);
        q = double(kQtipLutRef[sub ? ((h >> 8) & 0xFFu) : (h & 0xFFu)]);
    } else if (code == 7) {
        const int grp = i / 8, j = i % 8;
        const int idx = pl[2 * grp], sg = pl[2 * grp + 1];
        const double m = kE8pTab[idx * 8 + j];
        q = ((sg >> j) & 1) ? -m : m;
    } else if (code == 1) {
        const int b = i / 5, d = i % 5;
        int v = pl[b];
        for (int k = 0; k < d; ++k) v /= 3;
        q = (v % 3) - 1;
    } else if (code == 2) {
        q = ((pl[i / 4] >> (2 * (i % 4))) & 3) - 1.5;
    } else if (code == 3) {
        const int lo = (pl[i / 4] >> (2 * (i % 4))) & 3, hi = (pl[64 + i / 8] >> (i % 8)) & 1;
        q = (lo | (hi << 2)) - 3.5;
    } else if (code == 4) {
        q = ((i & 1) ? (pl[i / 2] >> 4) : (pl[i / 2] & 15)) - 7.5;
    } else if (code == 5) {
        const int lo = (i & 1) ? (pl[i / 2] >> 4) : (pl[i / 2] & 15), hi = (pl[128 + i / 8] >> (i % 8)) & 1;
        q = (lo | (hi << 4)) - 15.5;
    } else {
        const int lo = (i & 1) ? (pl[i / 2] >> 4) : (pl[i / 2] & 15), hi = (pl[128 + i / 4] >> (2 * (i % 4))) & 3;
        q = (lo | (hi << 4)) - 31.5;
    }
    return q * eff;
}
}  // namespace

int main() {
    mtl::Context cx;
    const int lib = cx.compile({"sk_codes.metal"});
    std::printf("device %s\n", cx.device_name().c_str());
    int fails = 0, runs = 0;
    for (int code = 1; code <= 13; ++code) {
        for (int K : {512, 2048}) {
            for (int rows : {37, 128}) {
                for (int NT : {1, 4, 16}) {
                    const int N = NT == 1 ? 1 : NT == 4 ? 6 : 19;   // a ragged last token group
                    const int nsb = K / 256, SB = sbb(code);
                    mtl::Buffer W = cx.alloc((size_t) rows * nsb * SB), x = cx.alloc(4 * (size_t) N * K), y = cx.alloc(4 * (size_t) N * rows);
                    ref::Rng r(100 + code * 7 + K + rows + NT);
                    uint8_t* w = W.as<uint8_t>();
                    for (int rr = 0; rr < rows * nsb; ++rr) {
                        uint8_t* blk = w + (size_t) rr * SB;
                        const uint16_t dh = ref::f32_to_f16(0.002f + 0.004f * r.uni());
                        std::memcpy(blk, &dh, 2);
                        for (int g = 0; g < 4; ++g) blk[2 + g] = (uint8_t) (1 + r.next() % 255);
                        for (int b = 6; b < SB; ++b) blk[b] = (uint8_t) (r.next() & 255);
                        if (code == 1) for (int b = 6; b < SB; ++b) blk[b] = (uint8_t) (r.next() % 243);
                    }
                    for (size_t i = 0; i < (size_t) N * K; ++i) x.as<float>()[i] = r.sym();
                    mtl::Pipeline p = cx.pipeline(lib, "sk_gemv_" + std::to_string(code) + "_" + std::to_string(NT));
                    struct A { int rows, K, N, stride, acc; } a{rows, K, N, rows, 0};
                    mtl::Dispatch d;
                    d.p = &p;
                    d.args = {mtl::Arg::B(W), mtl::Arg::B(x), mtl::Arg::B(y), mtl::Arg::V(a.rows), mtl::Arg::V(a.K), mtl::Arg::V(a.N), mtl::Arg::V(a.stride), mtl::Arg::V(a.acc)};
                    d.grid[0] = (rows + 3) / 4; d.grid[1] = (N + NT - 1) / NT; d.tg[0] = 128;
                    std::vector<mtl::Dispatch> ds{d};
                    cx.run(ds);
                    double num = 0, den = 0, mx = 0;
                    for (int t = 0; t < N; ++t)
                        for (int rr = 0; rr < rows; ++rr) {
                            double s = 0;
                            for (int sb = 0; sb < nsb; ++sb)
                                for (int i = 0; i < 256; ++i) s += weight(w + ((size_t) rr * nsb + sb) * SB, code, i) * (double) x.as<float>()[(size_t) t * K + sb * 256 + i];
                            const double e = y.as<float>()[(size_t) t * rows + rr] - s;
                            num += e * e; den += s * s; mx = std::fmax(mx, std::fabs(e));
                        }
                    const double rel = std::sqrt(num / den);
                    ++runs;
                    const bool ok = rel < 2e-6;
                    if (!ok) ++fails;
                    if (!ok || (K == 2048 && rows == 128 && NT == 16)) std::printf("code %d K %d rows %d NT %d: rel L2 %.2e max abs %.2e %s\n", code, K, rows, NT, rel, mx, ok ? "PASS" : "FAIL");
                }
            }
        }
    }
    std::printf("sk_codes_parity: %d runs, %d failures\n", runs, fails);
    return fails ? 1 : 0;
}
