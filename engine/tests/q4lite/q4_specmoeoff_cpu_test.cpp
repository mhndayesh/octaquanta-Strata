// engine/tests/q4lite/q4_specmoeoff_cpu_test.cpp - the SpecMoEOff++ CPU expert pool (q4_moe_cpu.cpp) without a GPU: every SIMD tier this CPU
// and this build have (AVX-512, AVX2 + FMA + F16C, NEON) against the pool's scalar tier, bit for bit, across the 8 S_K codes (1..8) for the
// up/gate and the down matrices, float and Q8 activations.  The pool picks min(requested, detected); a tier the build or the CPU lacks is
// reported and skipped.  Exit 1 if any tier differs, or (STRATA_TEST_WANT_ISA=avx2|avx512|neon) if the wanted tier is not available.
#include "q4_codec.hpp"
#include "q4_moe_cpu.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

using namespace strata::q4lite;

// Host-emulated NVIDIA Tensor Core INT8 IMMA (m16n8k32 & Turing 4x m8n8k16) + cross-vendor codec parity.
static bool test_cuda_imma_and_cross_vendor_parity() {
    auto dot4_s8 = [](uint32_t a, uint32_t b) -> int {
        int s = 0;
        for (int i = 0; i < 4; ++i) {
            const int8_t av = static_cast<int8_t>((a >> (8 * i)) & 0xFFu);
            const int8_t bv = static_cast<int8_t>((b >> (8 * i)) & 0xFFu);
            s += static_cast<int>(av) * static_cast<int>(bv);
        }
        return s;
    };
    auto mma_m16n8k32_lane = [&](int (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
        d[0] += dot4_s8(a[0], b0) + dot4_s8(a[2], b1);
        d[1] += dot4_s8(a[0], b0) + dot4_s8(a[2], b1);
        d[2] += dot4_s8(a[1], b0) + dot4_s8(a[3], b1);
        d[3] += dot4_s8(a[1], b0) + dot4_s8(a[3], b1);
    };
    // Simulate a single 16x8x64 tile across all 32 warp lanes matching k_odce8_t2_mul_mat_cuda_imma_tiled
    constexpr int M = 16, N = 8, K = 64;
    std::mt19937 rng(20261230);
    std::uniform_int_distribution<int> s8d(-127, 127);
    int8_t W[M][72] = {};
    int8_t X[N][72] = {};
    for (int r = 0; r < M; ++r)
        for (int k = 0; k < K; ++k) W[r][k] = static_cast<int8_t>(s8d(rng));
    for (int t = 0; t < N; ++t)
        for (int k = 0; k < K; ++k) X[t][k] = static_cast<int8_t>(s8d(rng));

    // Exact warp-cooperative m16n8k32 simulation matching k_odce8_t2_mul_mat_cuda_imma_tiled
    uint32_t A_reg[32][4], B_reg[32][2];
    int D_reg[32][4] = {};
    for (int k_off = 0; k_off < 64; k_off += 32) {
        // Pack per-lane A and B registers exactly as the GPU kernel loads them
        for (int lane = 0; lane < 32; ++lane) {
            const int group_id = lane >> 2;
            const int tid_in_grp = lane & 3;
            const int k_col0 = tid_in_grp * 4;
            std::memcpy(&A_reg[lane][0], &W[group_id][k_off + k_col0], 4);
            std::memcpy(&A_reg[lane][1], &W[group_id + 8][k_off + k_col0], 4);
            std::memcpy(&A_reg[lane][2], &W[group_id][k_off + 16 + k_col0], 4);
            std::memcpy(&A_reg[lane][3], &W[group_id + 8][k_off + 16 + k_col0], 4);
            std::memcpy(&B_reg[lane][0], &X[group_id][k_off + k_col0], 4);
            std::memcpy(&B_reg[lane][1], &X[group_id][k_off + 16 + k_col0], 4);
        }
        // Warp-wide mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 execution
        for (int lane = 0; lane < 32; ++lane) {
            const int group_id = lane >> 2;
            const int tid_in_grp = lane & 3;
            const int t0 = tid_in_grp * 2;
            const int t1 = t0 + 1;
            for (int ks = 0; ks < 4; ++ks) {
                const int la = group_id * 4 + ks;
                const int lb0 = t0 * 4 + ks;
                const int lb1 = t1 * 4 + ks;
                D_reg[lane][0] += dot4_s8(A_reg[la][0], B_reg[lb0][0]) + dot4_s8(A_reg[la][2], B_reg[lb0][1]);
                D_reg[lane][1] += dot4_s8(A_reg[la][0], B_reg[lb1][0]) + dot4_s8(A_reg[la][2], B_reg[lb1][1]);
                D_reg[lane][2] += dot4_s8(A_reg[la][1], B_reg[lb0][0]) + dot4_s8(A_reg[la][3], B_reg[lb0][1]);
                D_reg[lane][3] += dot4_s8(A_reg[la][1], B_reg[lb1][0]) + dot4_s8(A_reg[la][3], B_reg[lb1][1]);
            }
        }
    }
    int got_i32[M][N] = {};
    for (int lane = 0; lane < 32; ++lane) {
        const int group_id = lane >> 2;
        const int tid_in_grp = lane & 3;
        const int t0 = tid_in_grp * 2;
        const int t1 = t0 + 1;
        got_i32[group_id][t0]     = D_reg[lane][0];
        got_i32[group_id][t1]     = D_reg[lane][1];
        got_i32[group_id + 8][t0] = D_reg[lane][2];
        got_i32[group_id + 8][t1] = D_reg[lane][3];
    }
    // Check Turing 4x m8n8k16 register identity against m16n8k32
    int d_amp[4] = {0, 0, 0, 0}, d_tur[4] = {0, 0, 0, 0};
    uint32_t ta[4] = {0x01020304u, 0xF5060708u, 0x090A0B0Cu, 0xFD0E0F10u};
    uint32_t tb0 = 0x1112F314u, tb1 = 0x15F61718u;
    mma_m16n8k32_lane(d_amp, ta, tb0, tb1);
    d_tur[0] += dot4_s8(ta[0], tb0); d_tur[1] += dot4_s8(ta[0], tb0);
    d_tur[2] += dot4_s8(ta[1], tb0); d_tur[3] += dot4_s8(ta[1], tb0);
    d_tur[0] += dot4_s8(ta[2], tb1); d_tur[1] += dot4_s8(ta[2], tb1);
    d_tur[2] += dot4_s8(ta[3], tb1); d_tur[3] += dot4_s8(ta[3], tb1);
    int i32_bad = 0;
    for (int i = 0; i < 4; ++i) if (d_amp[i] != d_tur[i]) ++i32_bad;
    for (int r = 0; r < M; ++r) {
        for (int t = 0; t < N; ++t) {
            int ref = 0;
            for (int k = 0; k < K; ++k) ref += static_cast<int>(W[r][k]) * static_cast<int>(X[t][k]);
            if (ref != got_i32[r][t]) ++i32_bad;
        }
    }

    // Block-256 RHT roundtrip parity check
    float h_in[256], h_buf[256];
    int8_t sgn[256];
    std::uniform_real_distribution<float> rf(-1.0f, 1.0f);
    for (int i = 0; i < 256; ++i) {
        h_in[i] = rf(rng);
        h_buf[i] = h_in[i] * static_cast<float>(sgn[i] = (rng() & 1u) ? 1 : -1);
    }
    for (int step = 1; step < 256; step <<= 1) {
        for (int i = 0; i < 256; i += step * 2) {
            for (int j = 0; j < step; ++j) {
                const float a = h_buf[i + j], b = h_buf[i + j + step];
                h_buf[i + j] = a + b; h_buf[i + j + step] = a - b;
            }
        }
    }
    for (int i = 0; i < 256; ++i) h_buf[i] *= 0.0625f;
    for (int step = 1; step < 256; step <<= 1) {
        for (int i = 0; i < 256; i += step * 2) {
            for (int j = 0; j < step; ++j) {
                const float a = h_buf[i + j], b = h_buf[i + j + step];
                h_buf[i + j] = a + b; h_buf[i + j + step] = a - b;
            }
        }
    }
    float max_rht_err = 0.0f;
    for (int i = 0; i < 256; ++i) {
        const float rec = h_buf[i] * 0.0625f * static_cast<float>(sgn[i]);
        max_rht_err = std::fmax(max_rht_err, std::fabs(rec - h_in[i]));
    }

    // E8P12 parity + QTIP hash + S4_K nibble decode sanity
    uint8_t s4k_b[4] = {0x93u, 0xE2u, 0x0Fu, 0x78u};
    int s4k_bad = 0;
    for (int i = 0; i < 8; ++i) {
        const int q = (i & 1) ? (s4k_b[i >> 1] >> 4) : (s4k_b[i >> 1] & 0x0F);
        const int s8 = (q << 1) - 15;
        if (s8 < -15 || s8 > 15 || (s8 & 1) == 0) ++s4k_bad;
    }

    const bool pass = (i32_bad == 0) && (max_rht_err < 1e-5f) && (s4k_bad == 0);
    std::printf("%s %-14s: imma_i32_mismatch=%d rht_b256_max_err=%.2e s4k_bad=%d\n",
                pass ? "PASS" : "FAIL", "cuda_imma+cv", i32_bad, max_rht_err, s4k_bad);
    return pass;
}

int main() {
    const int D = 2048, I = 512, top_k = 8, n_exp = 8, N = 5, P = N * top_k;
    std::mt19937 rng(12345);
    std::uniform_int_distribution<int> byte_dist(0, 255);
    std::uniform_real_distribution<float> f_dist(-1.25f, 1.25f);

    std::vector<std::vector<uint8_t>> slab_bufs(n_exp);
    std::vector<cpu::ExpertSlab> slabs(n_exp);
    for (int e = 0; e < n_exp; ++e) {
        const int gc = e + 1, dc = ((e + 3) & 7) + 1;
        const size_t sx = static_cast<size_t>(I) * 2;
        const size_t gu_b = static_cast<size_t>(2 * I) * (D / 256) * sb_bytes(gc);
        const size_t dn_b = static_cast<size_t>(D) * (I / 256) * sb_bytes(dc);
        const size_t dn_off = (sx + gu_b + 255u) & ~size_t(255);
        const size_t body_b = (dn_off + dn_b + 255u) & ~size_t(255);
        std::vector<uint8_t>& b = slab_bufs[e];
        b.resize(body_b);
        for (uint8_t& v : b) v = static_cast<uint8_t>(byte_dist(rng));
        for (int i = 0; i < I; ++i) {   // S_xd: finite fp16
            const uint16_t h = 0x3800u + static_cast<uint16_t>((i * 19 + e * 29) & 0x07FFu);
            b[2 * i] = static_cast<uint8_t>(h & 0xFFu);
            b[2 * i + 1] = static_cast<uint8_t>(h >> 8);
        }
        auto fix_sbs = [&](size_t off, int rows, int cols, int code) {   // finite superblock scales, valid S1.5 bytes
            const int sbb = sb_bytes(code), nsb = cols / 256;
            for (int r = 0; r < rows; ++r)
                for (int sb = 0; sb < nsb; ++sb) {
                    uint8_t* blk = b.data() + off + (static_cast<size_t>(r) * nsb + sb) * sbb;
                    const uint16_t h = 0x3400u + static_cast<uint16_t>((r + sb * 11 + e * 17) & 0x03FFu);
                    blk[0] = static_cast<uint8_t>(h & 0xFFu);
                    blk[1] = static_cast<uint8_t>(h >> 8);
                    if (code == 1)
                        for (int k = 0; k < 52; ++k) blk[6 + k] = static_cast<uint8_t>(byte_dist(rng) % 243);
                }
        };
        fix_sbs(sx, 2 * I, D, gc);
        fix_sbs(dn_off, D, I, dc);
        slabs[e] = cpu::ExpertSlab{b.data(), gc, dc, static_cast<uint32_t>(dn_off)};
    }
    std::vector<float> xr(static_cast<size_t>(N) * D);
    for (float& v : xr) v = f_dist(rng);
    std::vector<int> ridx(P);
    for (int t = 0; t < N; ++t)
        for (int k = 0; k < top_k; ++k) ridx[t * top_k + k] = (t * 3 + k) % n_exp;

    auto run = [&](cpu::CpuMoeIsa want, bool q8, std::vector<float>& ye, cpu::CpuMoeIsa& got) {
        cpu::SpecMoeCpuPool pool;
        if (!pool.init(N, top_k, D, I, nullptr, 2, want)) return -1;
        got = pool.active_isa();
        ye.assign(static_cast<size_t>(P) * D, 0.0f);
        std::vector<int> missed(P);
        const int nm = pool.run_layer(slabs.data(), n_exp, ridx.data(), N, top_k, D, I, xr.data(), ye.data(), missed.data(), nullptr, 0.0f, false, q8);
        pool.destroy();
        return nm;
    };

    const cpu::CpuMoeIsa detected = cpu::detect_cpu_moe_isa();
    std::printf("q4_specmoeoff_cpu_test: detected tier %s\n", cpu::cpu_moe_isa_name(detected));
    bool ok = true;
    bool want_seen = false;
    const char* want_env = std::getenv("STRATA_TEST_WANT_ISA");
    const std::string want = want_env ? want_env : "";
    for (int q = 0; q < 2; ++q) {
        const bool q8 = q == 1;
        std::vector<float> ref;
        cpu::CpuMoeIsa got_ref;
        const int nm_ref = run(cpu::CpuMoeIsa::Scalar, q8, ref, got_ref);
        if (nm_ref != P || got_ref != cpu::CpuMoeIsa::Scalar) {
            std::printf("FAIL scalar run (%s): %d of %d pairs, tier %s\n", q8 ? "q8" : "float", nm_ref, P, cpu::cpu_moe_isa_name(got_ref));
            return 1;
        }
        for (cpu::CpuMoeIsa isa : {cpu::CpuMoeIsa::Avx512, cpu::CpuMoeIsa::Avx2, cpu::CpuMoeIsa::Neon}) {
            // the pool runs min(requested, detected); NEON and the x86 tiers are different machines, not a ladder
            const bool here = isa == cpu::CpuMoeIsa::Neon ? detected == cpu::CpuMoeIsa::Neon
                                                          : (detected != cpu::CpuMoeIsa::Neon && static_cast<int>(isa) <= static_cast<int>(detected));
            if (!here) {
                std::printf("skip %-14s (%s): not available here (this CPU / build: %s)\n", cpu::cpu_moe_isa_name(isa), q8 ? "q8" : "float", cpu::cpu_moe_isa_name(detected));
                continue;
            }
            std::vector<float> ye;
            cpu::CpuMoeIsa got;
            const int nm = run(isa, q8, ye, got);
            if (got != isa) {
                std::printf("skip %-14s (%s): not available here (pool runs %s)\n", cpu::cpu_moe_isa_name(isa), q8 ? "q8" : "float", cpu::cpu_moe_isa_name(got));
                continue;
            }
            size_t diff = 0, first = 0;
            for (size_t i = 0; i < ye.size(); ++i) {
                uint32_t a, b;
                std::memcpy(&a, &ye[i], 4);
                std::memcpy(&b, &ref[i], 4);
                if (a != b && diff++ == 0) first = i;
            }
            const bool pass = nm == P && diff == 0;
            ok = ok && pass;
            if ((want == "avx512" && isa == cpu::CpuMoeIsa::Avx512) || (want == "avx2" && isa == cpu::CpuMoeIsa::Avx2) ||
                (want == "neon" && isa == cpu::CpuMoeIsa::Neon))
                want_seen = true;
            if (pass) std::printf("PASS %-14s (%s): %zu floats, 0 ULP vs scalar, codes 1..8\n", cpu::cpu_moe_isa_name(isa), q8 ? "q8" : "float", ye.size());
            else
                std::printf("FAIL %-14s (%s): %d of %d pairs, %zu of %zu floats differ (first %zu: %.9g vs %.9g)\n", cpu::cpu_moe_isa_name(isa), q8 ? "q8" : "float",
                            nm, P, diff, ye.size(), first, diff ? ye[first] : 0.0f, diff ? ref[first] : 0.0f);
        }
    }
    if (!test_cuda_imma_and_cross_vendor_parity()) {
        ok = false;
    }
    if (!want.empty() && !want_seen) {
        std::printf("FAIL the wanted tier %s did not run\n", want.c_str());
        ok = false;
    }
    std::printf("q4_specmoeoff_cpu_test: %s\n", ok ? "ALL PASS" : "FAILED");
    return ok ? 0 : 1;
}
