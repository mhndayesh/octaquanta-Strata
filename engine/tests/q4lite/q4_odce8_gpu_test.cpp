// q4_odce8_gpu_test.cpp - Tiny (<10 MB VRAM) GPU parity self-test for ODCE8 codes 9/10 and RHT kernels.
#include "q4_codec.hpp"
#include "q4_gemv.hpp"
#include "q4_moe.hpp"
#include "q4_odce8_v2.hpp"
#include "q4_odce8_dense.hpp"
#include "v2_engine.hpp"
#include "q4_moe_cpu.hpp"
#include "q4_prefill.hpp"
#include "q4_hc.hpp"
#include "strata/artifact/dequant.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace {

using strata::q4lite::odce8_decode_2bytes_f32;
using strata::q4lite::odce8_decode_3bytes_f32;
using strata::q4lite::sb_bytes;
using namespace strata::q4lite::gpu;

static uint32_t g_rng = 0x12345678u;
static uint32_t xorshift32() {
    uint32_t x = g_rng;
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    g_rng = x;
    return x;
}
static float randf(float scale = 1.0f) {
    return (static_cast<float>(xorshift32() & 0xFFFFFFu) / 8388608.0f - 1.0f) * scale;
}

static bool check_cu(cudaError_t e, const char* what) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "CUDA/HIP error at %s: %s\n", what, cudaGetErrorString(e));
        return false;
    }
    return true;
}

static void cpu_fwht_inplace(float* x, int n) {
    for (int step = 1; step < n; step <<= 1) {
        for (int i = 0; i < n; i += step << 1) {
            for (int j = 0; j < step; ++j) {
                const float a = x[i + j];
                const float b = x[i + j + step];
                x[i + j] = a + b;
                x[i + j + step] = a - b;
            }
        }
    }
}

static void cpu_rht(const float* in, const int8_t* signs, float* out, int dim, bool inv) {
    const float sc = 1.0f / std::sqrt(static_cast<float>(dim));
    for (int i = 0; i < dim; ++i) out[i] = inv ? in[i] : (in[i] * static_cast<float>(signs[i]));
    cpu_fwht_inplace(out, dim);
    for (int i = 0; i < dim; ++i) out[i] = inv ? (out[i] * sc * static_cast<float>(signs[i])) : (out[i] * sc);
}

static void fill_odce8_blocks(std::vector<uint8_t>& buf, int code, int n_sb) {
    const int sb = sb_bytes(code);
    const int c = (code == 9) ? 3 : 2;
    buf.assign(static_cast<size_t>(n_sb) * sb, 0);
    for (int s = 0; s < n_sb; ++s) {
        uint8_t* p = buf.data() + static_cast<size_t>(s) * sb;
        const float d = 0.05f + 0.25f * (static_cast<float>(s % 7) / 6.0f);
        const __half dh = __float2half(d);
        uint16_t du = 0;
        std::memcpy(&du, &dh, 2);
        p[0] = static_cast<uint8_t>(du & 0xFFu);
        p[1] = static_cast<uint8_t>(du >> 8);
        for (int g = 0; g < 4; ++g) p[2 + g] = static_cast<uint8_t>(100 + ((s * 37 + g * 53) % 156));
        for (int i = 0; i < 32 * c; ++i) p[6 + i] = static_cast<uint8_t>(xorshift32() & 0xFFu);
    }
}

static void cpu_decode_sb(int code, const uint8_t* blocks, int n_sb, std::vector<float>& out) {
    const int sb = sb_bytes(code);
    out.assign(static_cast<size_t>(n_sb) * 256, 0.0f);
    for (int s = 0; s < n_sb; ++s) {
        const uint8_t* p = blocks + static_cast<size_t>(s) * sb;
        uint16_t du = static_cast<uint16_t>(p[0]) | (static_cast<uint16_t>(p[1]) << 8);
        __half dh;
        std::memcpy(&dh, &du, 2);
        const float D = __half2float(dh);
        for (int lane = 0; lane < 32; ++lane) {
            const int g = lane >> 3;
            const float eff = D * (static_cast<float>(p[2 + g]) / 255.0f);
            float w[8];
            if (code == 9) odce8_decode_3bytes_f32(p[6 + 3 * lane], p[6 + 3 * lane + 1], p[6 + 3 * lane + 2], w);
            else odce8_decode_2bytes_f32(p[6 + 2 * lane], p[6 + 2 * lane + 1], w);
            // odce8_decode_*_f32 returns p_i (half of int8 2*p_i), so multiply by 2 to match unpack8 int8 scale
            for (int j = 0; j < 8; ++j) out[static_cast<size_t>(s) * 256 + lane * 8 + j] = (2.0f * w[j]) * eff;
        }
    }
}

static float max_abs_diff(const std::vector<float>& a, const std::vector<float>& b) {
    float m = 0.0f;
    for (size_t i = 0; i < a.size(); ++i) {
        const float d = std::fabs(a[i] - b[i]);
        if (d > m || !std::isfinite(a[i]) || !std::isfinite(b[i])) m = std::isfinite(d) ? d : 1e30f;
    }
    return m;
}

static bool test_decode_and_dot(int code, const char* name) {
    const int n_sb = 8;
    std::vector<uint8_t> h_blk;
    fill_odce8_blocks(h_blk, code, n_sb);
    std::vector<float> ref_dec;
    cpu_decode_sb(code, h_blk.data(), n_sb, ref_dec);

    uint8_t* d_blk = nullptr;
    float* d_out = nullptr;
    if (!check_cu(cudaMalloc(&d_blk, h_blk.size()), "malloc blk") ||
        !check_cu(cudaMalloc(&d_out, ref_dec.size() * sizeof(float)), "malloc dec out")) return false;
    check_cu(cudaMemcpy(d_blk, h_blk.data(), h_blk.size(), cudaMemcpyHostToDevice), "H2D blk");

    debug::decode_sb(code, d_blk, n_sb, d_out, 0);
    if (!check_cu(cudaDeviceSynchronize(), "sync decode_sb")) return false;

    std::vector<float> got_dec(ref_dec.size());
    check_cu(cudaMemcpy(got_dec.data(), d_out, got_dec.size() * sizeof(float), cudaMemcpyDeviceToHost), "D2H dec");
    const float dec_err = max_abs_diff(ref_dec, got_dec);
    std::printf("[Test A %s] decode_sb max_abs_diff = %.6e\n", name, dec_err);
    cudaFree(d_blk);
    cudaFree(d_out);
    if (dec_err > 1e-4f) return false;

    // Test B: dot_rows (rows=16, K=512) FP32 & Q8
    const int rows = 16, K = 512, nsb_row = K / 256;
    std::vector<uint8_t> h_w;
    fill_odce8_blocks(h_w, code, rows * nsb_row);
    std::vector<float> h_wd;
    cpu_decode_sb(code, h_w.data(), rows * nsb_row, h_wd);
    std::vector<float> h_x(K);
    for (int i = 0; i < K; ++i) h_x[i] = randf(1.5f);
    std::vector<float> ref_dot(rows, 0.0f);
    for (int r = 0; r < rows; ++r) {
        double acc = 0.0;
        for (int k = 0; k < K; ++k) acc += static_cast<double>(h_wd[r * K + k]) * h_x[k];
        ref_dot[r] = static_cast<float>(acc);
    }

    uint8_t* d_w = nullptr;
    float *d_x = nullptr, *d_dot = nullptr;
    Q8Blk* d_q8 = nullptr;
    check_cu(cudaMalloc(&d_w, h_w.size()), "malloc w");
    check_cu(cudaMalloc(&d_x, K * sizeof(float)), "malloc x");
    check_cu(cudaMalloc(&d_dot, rows * sizeof(float)), "malloc dot");
    check_cu(cudaMalloc(&d_q8, (K / 64) * sizeof(Q8Blk)), "malloc q8");
    check_cu(cudaMemcpy(d_w, h_w.data(), h_w.size(), cudaMemcpyHostToDevice), "H2D w");
    check_cu(cudaMemcpy(d_x, h_x.data(), K * sizeof(float), cudaMemcpyHostToDevice), "H2D x");

    debug::dot_rows(code, d_w, rows, K, d_x, nullptr, d_dot, 0);
    if (!check_cu(cudaDeviceSynchronize(), "sync dot_rows fp32")) return false;
    std::vector<float> got_dot(rows);
    check_cu(cudaMemcpy(got_dot.data(), d_dot, rows * sizeof(float), cudaMemcpyDeviceToHost), "D2H dot");
    const float fp32_err = max_abs_diff(ref_dot, got_dot);

    strata::q4lite::gpu::quant_q8(d_x, d_q8, 1, K, false, 0);
    debug::dot_rows(code, d_w, rows, K, nullptr, d_q8, d_dot, 0);
    if (!check_cu(cudaDeviceSynchronize(), "sync dot_rows q8")) return false;
    std::vector<float> got_q8(rows);
    check_cu(cudaMemcpy(got_q8.data(), d_dot, rows * sizeof(float), cudaMemcpyDeviceToHost), "D2H dot q8");
    const float q8_err = max_abs_diff(ref_dot, got_q8);
    float max_ref = 1e-6f;
    for (float v : ref_dot) max_ref = std::fmax(max_ref, std::fabs(v));
    const float q8_rel = q8_err / max_ref;

    std::printf("[Test B %s] dot_rows FP32 max_abs_diff = %.6e | Q8 max_abs_diff = %.6e (rel=%.4f)\n",
                name, fp32_err, q8_err, q8_rel);
    cudaFree(d_w);
    cudaFree(d_x);
    cudaFree(d_dot);
    cudaFree(d_q8);
    return fp32_err < 1e-2f && q8_rel < 0.05f;
}

static bool test_rht_roundtrip(int N, int dim) {
    std::vector<float> h_x(static_cast<size_t>(N) * dim);
    std::vector<int8_t> h_s(dim);
    for (auto& v : h_x) v = randf(2.0f);
    for (auto& s : h_s) s = (xorshift32() & 1u) ? 1 : -1;

    float *d_x = nullptr, *d_y = nullptr, *d_z = nullptr;
    int8_t* d_s = nullptr;
    check_cu(cudaMalloc(&d_x, h_x.size() * sizeof(float)), "malloc rht x");
    check_cu(cudaMalloc(&d_y, h_x.size() * sizeof(float)), "malloc rht y");
    check_cu(cudaMalloc(&d_z, h_x.size() * sizeof(float)), "malloc rht z");
    check_cu(cudaMalloc(&d_s, dim), "malloc rht s");
    check_cu(cudaMemcpy(d_x, h_x.data(), h_x.size() * sizeof(float), cudaMemcpyHostToDevice), "H2D rht x");
    check_cu(cudaMemcpy(d_s, h_s.data(), dim, cudaMemcpyHostToDevice), "H2D rht s");

    odce8_rht(d_x, d_s, d_y, N, dim, 0, 0);
    odce8_rht(d_y, d_s, d_z, N, dim, 1, 0);
    if (!check_cu(cudaDeviceSynchronize(), "sync rht")) return false;

    std::vector<float> got(h_x.size());
    check_cu(cudaMemcpy(got.data(), d_z, got.size() * sizeof(float), cudaMemcpyDeviceToHost), "D2H rht");
    const float err = max_abs_diff(h_x, got);
    std::printf("[Test C RHT dim=%d] roundtrip max_abs_diff = %.6e\n", dim, err);
    cudaFree(d_x);
    cudaFree(d_y);
    cudaFree(d_z);
    cudaFree(d_s);
    return err < 1e-4f;
}

static bool test_moe_act_and_merge() {
    const int N = 2, top_k = 8, D = 2048, I = 512, hc = 4, P = N * top_k;
    std::vector<int8_t> h_s512(I), h_s2048(D);
    for (auto& s : h_s512) s = (xorshift32() & 1u) ? 1 : -1;
    for (auto& s : h_s2048) s = (xorshift32() & 1u) ? 1 : -1;

    std::vector<float> h_gu(static_cast<size_t>(P) * 2 * I);
    for (auto& v : h_gu) v = randf(1.5f);

    std::vector<float> ref_act(static_cast<size_t>(P) * I);
    std::vector<float> tmp_g(I), tmp_u(I), tmp_a(I);
    for (int p = 0; p < P; ++p) {
        cpu_rht(h_gu.data() + static_cast<size_t>(p) * 2 * I, h_s512.data(), tmp_g.data(), I, true);
        cpu_rht(h_gu.data() + static_cast<size_t>(p) * 2 * I + I, h_s512.data(), tmp_u.data(), I, true);
        for (int i = 0; i < I; ++i) tmp_a[i] = (tmp_g[i] / (1.0f + std::exp(-tmp_g[i]))) * tmp_u[i];
        cpu_rht(tmp_a.data(), h_s512.data(), ref_act.data() + static_cast<size_t>(p) * I, I, false);
    }

    float *d_gu = nullptr, *d_act = nullptr;
    Q8Blk* d_act_q8 = nullptr;
    int8_t *d_s512 = nullptr, *d_s2048 = nullptr;
    check_cu(cudaMalloc(&d_gu, h_gu.size() * sizeof(float)), "malloc gu");
    check_cu(cudaMalloc(&d_act, ref_act.size() * sizeof(float)), "malloc act");
    check_cu(cudaMalloc(&d_act_q8, static_cast<size_t>(P) * (I / 64) * sizeof(Q8Blk)), "malloc act_q8");
    check_cu(cudaMalloc(&d_s512, I), "malloc s512");
    check_cu(cudaMalloc(&d_s2048, D), "malloc s2048");
    check_cu(cudaMemcpy(d_gu, h_gu.data(), h_gu.size() * sizeof(float), cudaMemcpyHostToDevice), "H2D gu");
    check_cu(cudaMemcpy(d_s512, h_s512.data(), I, cudaMemcpyHostToDevice), "H2D s512");
    check_cu(cudaMemcpy(d_s2048, h_s2048.data(), D, cudaMemcpyHostToDevice), "H2D s2048");

    odce8_moe_act(d_gu, d_s512, d_act, false, N, top_k, I, 0);
    odce8_moe_act(d_gu, d_s512, d_act_q8, true, N, top_k, I, 0);
    if (!check_cu(cudaDeviceSynchronize(), "sync moe_act")) return false;
    std::vector<float> got_act(ref_act.size());
    check_cu(cudaMemcpy(got_act.data(), d_act, got_act.size() * sizeof(float), cudaMemcpyDeviceToHost), "D2H act");
    const float act_err = max_abs_diff(ref_act, got_act);
    std::printf("[Test D1 odce8_moe_act] FP32 max_abs_diff = %.6e\n", act_err);
    if (act_err > 1e-3f) return false;

    // Test D2: odce8_moe_merge_rht_inv (fuse_inject=false and true)
    std::vector<float> h_ye(static_cast<size_t>(P) * D);
    std::vector<float> h_rw(P), h_sh(static_cast<size_t>(N) * D), h_sg(N);
    std::vector<float> h_raw(static_cast<size_t>(N) * hc), h_h(static_cast<size_t>(N) * hc * D);
    for (auto& v : h_ye) v = randf(0.5f);
    for (auto& v : h_rw) v = 0.05f + 0.1f * std::fabs(randf(1.0f));
    for (auto& v : h_sh) v = randf(0.5f);
    for (auto& v : h_sg) v = randf(1.0f);
    for (auto& v : h_raw) v = randf(1.0f);
    for (auto& v : h_h) v = randf(0.5f);

    std::vector<float> ref_y(static_cast<size_t>(N) * D);
    std::vector<float> ref_h = h_h;
    std::vector<float> sum(D), inv(D);
    for (int t = 0; t < N; ++t) {
        for (int i = 0; i < D; ++i) {
            float s = 0.0f;
            for (int k = 0; k < top_k; ++k) s += h_rw[t * top_k + k] * h_ye[(t * top_k + k) * D + i];
            sum[i] = s;
        }
        cpu_rht(sum.data(), h_s2048.data(), inv.data(), D, true);
        const float gs = 1.0f / (1.0f + std::exp(-h_sg[t]));
        for (int i = 0; i < D; ++i) {
            const float yv = inv[i] + gs * h_sh[t * D + i];
            ref_y[t * D + i] = yv;
            for (int c = 0; c < hc; ++c) {
                const float inj = 2.0f / (1.0f + std::exp(-h_raw[t * hc + c]));
                ref_h[(t * hc + c) * D + i] += inj * yv;
            }
        }
    }

    float *d_ye = nullptr, *d_rw = nullptr, *d_sh = nullptr, *d_sg = nullptr;
    float *d_y = nullptr, *d_raw = nullptr, *d_h = nullptr;
    check_cu(cudaMalloc(&d_ye, h_ye.size() * sizeof(float)), "malloc ye");
    check_cu(cudaMalloc(&d_rw, h_rw.size() * sizeof(float)), "malloc rw");
    check_cu(cudaMalloc(&d_sh, h_sh.size() * sizeof(float)), "malloc sh");
    check_cu(cudaMalloc(&d_sg, h_sg.size() * sizeof(float)), "malloc sg");
    check_cu(cudaMalloc(&d_y, ref_y.size() * sizeof(float)), "malloc y");
    check_cu(cudaMalloc(&d_raw, h_raw.size() * sizeof(float)), "malloc raw");
    check_cu(cudaMalloc(&d_h, h_h.size() * sizeof(float)), "malloc h");
    check_cu(cudaMemcpy(d_ye, h_ye.data(), h_ye.size() * sizeof(float), cudaMemcpyHostToDevice), "H2D ye");
    check_cu(cudaMemcpy(d_rw, h_rw.data(), h_rw.size() * sizeof(float), cudaMemcpyHostToDevice), "H2D rw");
    check_cu(cudaMemcpy(d_sh, h_sh.data(), h_sh.size() * sizeof(float), cudaMemcpyHostToDevice), "H2D sh");
    check_cu(cudaMemcpy(d_sg, h_sg.data(), h_sg.size() * sizeof(float), cudaMemcpyHostToDevice), "H2D sg");
    check_cu(cudaMemcpy(d_raw, h_raw.data(), h_raw.size() * sizeof(float), cudaMemcpyHostToDevice), "H2D raw");
    check_cu(cudaMemcpy(d_h, h_h.data(), h_h.size() * sizeof(float), cudaMemcpyHostToDevice), "H2D h");

    odce8_moe_merge_rht_inv(d_ye, d_rw, d_sh, d_sg, d_s2048, d_y, d_raw, d_h, N, top_k, D, hc, false, 0);
    odce8_moe_merge_rht_inv(d_ye, d_rw, d_sh, d_sg, d_s2048, d_y, d_raw, d_h, N, top_k, D, hc, true, 0);
    if (!check_cu(cudaDeviceSynchronize(), "sync merge")) return false;

    std::vector<float> got_y(ref_y.size()), got_h(ref_h.size());
    check_cu(cudaMemcpy(got_y.data(), d_y, got_y.size() * sizeof(float), cudaMemcpyDeviceToHost), "D2H y");
    check_cu(cudaMemcpy(got_h.data(), d_h, got_h.size() * sizeof(float), cudaMemcpyDeviceToHost), "D2H h");
    const float y_err = max_abs_diff(ref_y, got_y);
    const float h_err = max_abs_diff(ref_h, got_h);
    std::printf("[Test D2 odce8_moe_merge_rht_inv] y max_abs_diff = %.6e | fused_h max_abs_diff = %.6e\n", y_err, h_err);

    cudaFree(d_gu); cudaFree(d_act); cudaFree(d_act_q8); cudaFree(d_s512); cudaFree(d_s2048);
    cudaFree(d_ye); cudaFree(d_rw); cudaFree(d_sh); cudaFree(d_sg); cudaFree(d_y); cudaFree(d_raw); cudaFree(d_h);
    return y_err < 1e-3f && h_err < 1e-3f;
}

static bool test_rht_q8_and_lut() {
    const uint64_t* lut = odce8_2b_lut_dev(0);
    std::printf("[Test E1 odce8_2b_lut_dev] ptr=%s\n", lut ? "OK" : "NULL");
    if (!lut) return false;

    const int N = 4, dim = 2048;
    std::vector<float> h_x(static_cast<size_t>(N) * dim);
    std::vector<int8_t> h_s(dim);
    for (auto& v : h_x) v = randf(2.0f);
    for (auto& s : h_s) s = (xorshift32() & 1u) ? 1 : -1;

    float *d_x = nullptr, *d_y = nullptr;
    int8_t* d_s = nullptr;
    Q8Blk *d_ref = nullptr, *d_got = nullptr;
    const size_t nblk = static_cast<size_t>(N) * (dim / 64);
    check_cu(cudaMalloc(&d_x, h_x.size() * sizeof(float)), "malloc rhtq8 x");
    check_cu(cudaMalloc(&d_y, h_x.size() * sizeof(float)), "malloc rhtq8 y");
    check_cu(cudaMalloc(&d_s, dim), "malloc rhtq8 s");
    check_cu(cudaMalloc(&d_ref, nblk * sizeof(Q8Blk)), "malloc rhtq8 ref");
    check_cu(cudaMalloc(&d_got, nblk * sizeof(Q8Blk)), "malloc rhtq8 got");
    check_cu(cudaMemcpy(d_x, h_x.data(), h_x.size() * sizeof(float), cudaMemcpyHostToDevice), "H2D rhtq8 x");
    check_cu(cudaMemcpy(d_s, h_s.data(), dim, cudaMemcpyHostToDevice), "H2D rhtq8 s");

    odce8_rht(d_x, d_s, d_y, N, dim, 0, 0);
    strata::q4lite::gpu::quant_q8(d_y, d_ref, N, dim, false, 0);
    odce8_rht_q8(d_x, d_s, d_got, N, dim, 0);
    if (!check_cu(cudaDeviceSynchronize(), "sync rht_q8")) return false;

    std::vector<Q8Blk> h_ref(nblk), h_got(nblk);
    check_cu(cudaMemcpy(h_ref.data(), d_ref, nblk * sizeof(Q8Blk), cudaMemcpyDeviceToHost), "D2H rhtq8 ref");
    check_cu(cudaMemcpy(h_got.data(), d_got, nblk * sizeof(Q8Blk), cudaMemcpyDeviceToHost), "D2H rhtq8 got");
    int max_qi = 0;
    float max_d = 0.0f;
    for (size_t b = 0; b < nblk; ++b) {
        max_d = std::fmax(max_d, std::fabs(h_ref[b].d - h_got[b].d));
        for (int i = 0; i < 64; ++i) {
            const int d = std::abs(static_cast<int>(h_ref[b].qs[i]) - static_cast<int>(h_got[b].qs[i]));
            if (d > max_qi) max_qi = d;
        }
    }
    std::printf("[Test E2 odce8_rht_q8] max_d_diff=%.6e | max_q_diff=%d\n", max_d, max_qi);
    cudaFree(d_x); cudaFree(d_y); cudaFree(d_s); cudaFree(d_ref); cudaFree(d_got);
    return max_d < 1e-5f && max_qi <= 1;
}

static bool test_odce8_3b_hot_cache_parity() {
    const int D = 2048, I = 512, rows = 2 * I, top_k = 1;
    const int nsb = D / 256;
    const size_t sb_b = static_cast<size_t>(sb_bytes(9));
    const size_t sx_b = static_cast<size_t>(I) * 2;
    const size_t wgu_b = static_cast<size_t>(rows) * nsb * sb_b;
    std::vector<uint8_t> h_slab(sx_b + wgu_b, 0);
    for (size_t i = 0; i < wgu_b; ++i) h_slab[sx_b + i] = static_cast<uint8_t>(xorshift32() & 0xFFu);
    for (int r = 0; r < rows; ++r) {
        for (int s = 0; s < nsb; ++s) {
            uint8_t* blk = h_slab.data() + sx_b + (static_cast<size_t>(r) * nsb + s) * sb_b;
            const __half d = __float2half(0.05f);
            std::memcpy(blk, &d, 2);
            blk[2] = blk[3] = blk[4] = blk[5] = 255;
            if (r == 0 && s == 0) {
                blk[6] = 0x04; blk[7] = 0x00; blk[8] = 0x00;  // explicit -16 lower-bound boundary
            }
        }
    }
    std::vector<float> h_x(D);
    for (auto& v : h_x) v = randf(1.0f);

    uint8_t* d_slab = nullptr;
    int8_t* d_hot = nullptr;
    const int8_t** d_hot_tab = nullptr;
    strata::q4lite::ExpertDesc* d_desc = nullptr;
    int* d_idx = nullptr;
    float *d_x = nullptr, *d_ref = nullptr, *d_got = nullptr;
    check_cu(cudaMalloc(&d_slab, h_slab.size()), "malloc hot slab");
    check_cu(cudaMalloc(&d_hot, static_cast<size_t>(rows) * D), "malloc hot q");
    check_cu(cudaMalloc(reinterpret_cast<void**>(&d_hot_tab), sizeof(const int8_t*)), "malloc hot tab");
    check_cu(cudaMalloc(&d_desc, sizeof(strata::q4lite::ExpertDesc)), "malloc hot desc");
    check_cu(cudaMalloc(&d_idx, sizeof(int)), "malloc hot idx");
    check_cu(cudaMalloc(&d_x, h_x.size() * sizeof(float)), "malloc hot x");
    check_cu(cudaMalloc(&d_ref, rows * sizeof(float)), "malloc hot ref");
    check_cu(cudaMalloc(&d_got, rows * sizeof(float)), "malloc hot got");

    strata::q4lite::ExpertDesc hd{};
    hd.off = 0;
    hd.gu_code = 9;
    hd.dn_code = 9;
    hd.dn_off = static_cast<int>(sx_b + wgu_b);
    hd.body_bytes = static_cast<int>(h_slab.size());
    int h_idx = 0;

    check_cu(cudaMemcpy(d_slab, h_slab.data(), h_slab.size(), cudaMemcpyHostToDevice), "H2D hot slab");
    check_cu(cudaMemcpy(d_desc, &hd, sizeof(hd), cudaMemcpyHostToDevice), "H2D hot desc");
    check_cu(cudaMemcpy(d_idx, &h_idx, sizeof(int), cudaMemcpyHostToDevice), "H2D hot idx");
    check_cu(cudaMemcpy(d_x, h_x.data(), h_x.size() * sizeof(float), cudaMemcpyHostToDevice), "H2D hot x");

    odce8_3b_predecode_i8(d_slab + sx_b, rows, D, d_hot, 0);
    const int8_t* h_tab = d_hot;
    check_cu(cudaMemcpy(d_hot_tab, &h_tab, sizeof(const int8_t*), cudaMemcpyHostToDevice), "H2D hot tab");

    moe_gu(d_slab, d_desc, 0, d_idx, 1, top_k, 1, D, I, d_x, false, d_ref, 0, nullptr, nullptr);
    moe_gu(d_slab, d_desc, 0, d_idx, 1, top_k, 1, D, I, d_x, false, d_got, 0, nullptr, d_hot_tab);
    if (!check_cu(cudaDeviceSynchronize(), "sync hot parity")) return false;

    std::vector<float> h_ref(rows), h_got(rows);
    check_cu(cudaMemcpy(h_ref.data(), d_ref, rows * sizeof(float), cudaMemcpyDeviceToHost), "D2H hot ref");
    check_cu(cudaMemcpy(h_got.data(), d_got, rows * sizeof(float), cudaMemcpyDeviceToHost), "D2H hot got");
    float max_diff = 0.0f;
    for (int r = 0; r < rows; ++r) max_diff = std::fmax(max_diff, std::fabs(h_ref[r] - h_got[r]));
    std::printf("[Test F odce8_3b_hot_cache_i8] max_abs_diff = %.6e\n", max_diff);

    cudaFree(d_slab); cudaFree(d_hot); cudaFree(d_hot_tab); cudaFree(d_desc);
    cudaFree(d_idx); cudaFree(d_x); cudaFree(d_ref); cudaFree(d_got);
    return max_diff == 0.0f;
}

static bool test_s8k_to_s4k_roundtrip() {
    const size_t n_sb = 16;
    std::vector<uint8_t> src(n_sb * 262), dst(n_sb * 134);
    std::vector<float> orig(n_sb * 256), recon(n_sb * 256);
    for (size_t s = 0; s < n_sb; ++s) {
        uint8_t* p = src.data() + s * 262;
        const uint16_t dh = strata::q4lite::q4_f32_to_fp16(0.02f);
        std::memcpy(p, &dh, 2);
        const float d = strata::q4lite::q4_fp16_to_f32(dh);
        for (int g = 0; g < 4; ++g) {
            const uint8_t u = static_cast<uint8_t>(120 + 35 * g);
            p[2 + g] = u;
            const float eff = d * (static_cast<float>(u) / 255.0f);
            for (int i = 0; i < 64; ++i) {
                const int8_t q = static_cast<int8_t>(std::max(-127, std::min(127, static_cast<int>(std::lrintf(randf(60.0f))))));
                p[6 + g * 64 + i] = static_cast<uint8_t>(q);
                orig[s * 256 + g * 64 + i] = static_cast<float>(q) * eff;
            }
        }
    }
    strata::q4lite::reencode_s8k_to_s4k(src.data(), dst.data(), n_sb);
    for (size_t s = 0; s < n_sb; ++s) {
        const uint8_t* p = dst.data() + s * 134;
        uint16_t dh = 0;
        std::memcpy(&dh, p, 2);
        const float d = strata::q4lite::q4_fp16_to_f32(dh);
        const uint8_t* pl = p + 6;
        for (int g = 0; g < 4; ++g) {
            const float eff = d * (static_cast<float>(p[2 + g]) / 255.0f);
            for (int i = 0; i < 64; ++i) {
                const int idx = g * 64 + i;
                const uint8_t b = pl[idx >> 1];
                const int q = (idx & 1) ? (b >> 4) : (b & 0x0F);
                recon[s * 256 + idx] = (static_cast<float>(q) - 7.5f) * eff;
            }
        }
    }
    double dot = 0.0, n0 = 0.0, n1 = 0.0;
    for (size_t i = 0; i < orig.size(); ++i) {
        dot += double(orig[i]) * double(recon[i]);
        n0 += double(orig[i]) * double(orig[i]);
        n1 += double(recon[i]) * double(recon[i]);
    }
    const double cos = dot / std::sqrt(n0 * n1);
    std::printf("[Test G reencode_s8k_to_s4k] cosine = %.6f\n", cos);
    return cos > 0.995;
}

static bool test_odce8_3b_hot_cache_p5_parity() {
    const int D = 2048, I = 512, rows = 2 * I, top_k = 1;
    const int nsb = D / 256;
    const size_t sb_b = static_cast<size_t>(sb_bytes(9));
    const size_t sx_b = static_cast<size_t>(I) * 2;
    const size_t wgu_b = static_cast<size_t>(rows) * nsb * sb_b;
    const size_t p5_b = static_cast<size_t>(rows) * nsb * 160u;
    std::vector<uint8_t> h_slab(sx_b + wgu_b, 0);
    for (size_t i = 0; i < wgu_b; ++i) h_slab[sx_b + i] = static_cast<uint8_t>(xorshift32() & 0xFFu);
    for (int r = 0; r < rows; ++r) {
        for (int s = 0; s < nsb; ++s) {
            uint8_t* blk = h_slab.data() + sx_b + (static_cast<size_t>(r) * nsb + s) * sb_b;
            const __half d = __float2half(0.05f);
            std::memcpy(blk, &d, 2);
            blk[2] = blk[3] = blk[4] = blk[5] = 255;
            if (r == 0 && s == 0) {
                blk[6] = 0x04; blk[7] = 0x00; blk[8] = 0x00;  // explicit -16 lower-bound boundary
            }
        }
    }
    std::vector<float> h_x(D);
    for (auto& v : h_x) v = randf(1.0f);

    uint8_t *d_slab = nullptr, *d_hot_p5 = nullptr;
    const int8_t** d_hot_tab = nullptr;
    strata::q4lite::ExpertDesc* d_desc = nullptr;
    int* d_idx = nullptr;
    float *d_x = nullptr, *d_ref = nullptr, *d_got = nullptr;
    check_cu(cudaMalloc(&d_slab, h_slab.size()), "malloc p5 slab");
    check_cu(cudaMalloc(&d_hot_p5, p5_b), "malloc p5 buf");
    check_cu(cudaMalloc(reinterpret_cast<void**>(&d_hot_tab), sizeof(const int8_t*)), "malloc p5 tab");
    check_cu(cudaMalloc(&d_desc, sizeof(strata::q4lite::ExpertDesc)), "malloc p5 desc");
    check_cu(cudaMalloc(&d_idx, sizeof(int)), "malloc p5 idx");
    check_cu(cudaMalloc(&d_x, h_x.size() * sizeof(float)), "malloc p5 x");
    check_cu(cudaMalloc(&d_ref, rows * sizeof(float)), "malloc p5 ref");
    check_cu(cudaMalloc(&d_got, rows * sizeof(float)), "malloc p5 got");

    strata::q4lite::ExpertDesc hd{};
    hd.off = 0; hd.gu_code = 9; hd.dn_code = 9; hd.dn_off = static_cast<int>(sx_b + wgu_b); hd.body_bytes = static_cast<int>(h_slab.size());
    int h_idx = 0;
    check_cu(cudaMemcpy(d_slab, h_slab.data(), h_slab.size(), cudaMemcpyHostToDevice), "H2D p5 slab");
    check_cu(cudaMemcpy(d_desc, &hd, sizeof(hd), cudaMemcpyHostToDevice), "H2D p5 desc");
    check_cu(cudaMemcpy(d_idx, &h_idx, sizeof(int), cudaMemcpyHostToDevice), "H2D p5 idx");
    check_cu(cudaMemcpy(d_x, h_x.data(), h_x.size() * sizeof(float), cudaMemcpyHostToDevice), "H2D p5 x");

    odce8_3b_predecode_p5(d_slab + sx_b, rows, D, d_hot_p5, 0);
    const int8_t* h_tab = reinterpret_cast<const int8_t*>(d_hot_p5);
    check_cu(cudaMemcpy(d_hot_tab, &h_tab, sizeof(const int8_t*), cudaMemcpyHostToDevice), "H2D p5 tab");

    moe_gu(d_slab, d_desc, 0, d_idx, 1, top_k, 1, D, I, d_x, false, d_ref, 0, nullptr, nullptr, 8);
    moe_gu(d_slab, d_desc, 0, d_idx, 1, top_k, 1, D, I, d_x, false, d_got, 0, nullptr, d_hot_tab, 5);
    if (!check_cu(cudaDeviceSynchronize(), "sync p5 parity")) return false;

    std::vector<float> h_ref(rows), h_got(rows);
    check_cu(cudaMemcpy(h_ref.data(), d_ref, rows * sizeof(float), cudaMemcpyDeviceToHost), "D2H p5 ref");
    check_cu(cudaMemcpy(h_got.data(), d_got, rows * sizeof(float), cudaMemcpyDeviceToHost), "D2H p5 got");
    float max_diff = 0.0f;
    for (int r = 0; r < rows; ++r) max_diff = std::fmax(max_diff, std::fabs(h_ref[r] - h_got[r]));
    std::printf("[Test H odce8_3b_hot_cache_p5] max_abs_diff = %.6e\n", max_diff);

    cudaFree(d_slab); cudaFree(d_hot_p5); cudaFree(d_hot_tab); cudaFree(d_desc);
    cudaFree(d_idx); cudaFree(d_x); cudaFree(d_ref); cudaFree(d_got);
    return max_diff == 0.0f;
}

static bool test_s8k_to_s6k_roundtrip() {
    const size_t n_sb = 16;
    std::vector<uint8_t> src(n_sb * 262), dst(n_sb * 198);
    std::vector<float> orig(n_sb * 256), recon(n_sb * 256);
    for (size_t s = 0; s < n_sb; ++s) {
        uint8_t* p = src.data() + s * 262;
        const uint16_t dh = strata::q4lite::q4_f32_to_fp16(0.02f);
        std::memcpy(p, &dh, 2);
        const float d = strata::q4lite::q4_fp16_to_f32(dh);
        for (int g = 0; g < 4; ++g) {
            const uint8_t u = static_cast<uint8_t>(120 + 35 * g);
            p[2 + g] = u;
            const float eff = d * (static_cast<float>(u) / 255.0f);
            for (int i = 0; i < 64; ++i) {
                const int8_t q = static_cast<int8_t>(std::max(-127, std::min(127, static_cast<int>(std::lrintf(randf(60.0f))))));
                p[6 + g * 64 + i] = static_cast<uint8_t>(q);
                orig[s * 256 + g * 64 + i] = static_cast<float>(q) * eff;
            }
        }
    }
    strata::q4lite::reencode_s8k_to_s6k(src.data(), dst.data(), n_sb);
    for (size_t s = 0; s < n_sb; ++s) {
        const uint8_t* p = dst.data() + s * 198;
        uint16_t dh = 0;
        std::memcpy(&dh, p, 2);
        const float d = strata::q4lite::q4_fp16_to_f32(dh);
        const uint8_t* pl = p + 6;
        const uint8_t* ph = pl + 128;
        for (int g = 0; g < 4; ++g) {
            const float eff = d * (static_cast<float>(p[2 + g]) / 255.0f);
            for (int i = 0; i < 64; ++i) {
                const int idx = g * 64 + i;
                const uint8_t b = pl[idx >> 1];
                const int lo = (idx & 1) ? (b >> 4) : (b & 0x0F);
                const int hi = (ph[idx >> 2] >> ((idx & 3) * 2)) & 3;
                const int q = lo | (hi << 4);
                recon[s * 256 + idx] = (static_cast<float>(q) - 31.5f) * eff;
            }
        }
    }
    double dot = 0.0, n0 = 0.0, n1 = 0.0;
    for (size_t i = 0; i < orig.size(); ++i) {
        dot += double(orig[i]) * double(recon[i]);
        n0 += double(orig[i]) * double(orig[i]);
        n1 += double(recon[i]) * double(recon[i]);
    }
    const double cos = dot / std::sqrt(n0 * n1);
    std::printf("[Test J reencode_s8k_to_s6k] cosine = %.6f\n", cos);
    return cos > 0.9995;
}

static bool test_cpu_vs_gpu_parity(int code, const char* name) {
    const int n_sb = 8, K = n_sb * 256, rows = 8;
    const int sbb = strata::q4lite::sb_bytes(code);
    std::vector<uint8_t> W(static_cast<size_t>(rows) * n_sb * sbb);
    std::vector<float> x(K), cpu_dec(K), gpu_dec(K), cpu_dot(rows), gpu_dot(rows);
    for (int i = 0; i < K; ++i) x[i] = randf(1.0f);
    for (int r = 0; r < rows; ++r) {
        for (int s = 0; s < n_sb; ++s) {
            uint8_t* p = W.data() + (static_cast<size_t>(r) * n_sb + s) * sbb;
            const uint16_t dh = strata::q4lite::q4_f32_to_fp16(0.05f);
            std::memcpy(p, &dh, 2);
            for (int g = 0; g < 4; ++g) p[2 + g] = static_cast<uint8_t>(100 + 30 * g);
            for (int b = 6; b < sbb; ++b) p[b] = static_cast<uint8_t>(xorshift32() & 0xFFu);
        }
    }
    strata::q4lite::cpu::decode_row(code, W.data(), K, cpu_dec.data(), nullptr);
    for (int r = 0; r < rows; ++r) {
        cpu_dot[r] = strata::q4lite::cpu::dot_row(code, W.data() + static_cast<size_t>(r) * n_sb * sbb, K, x.data(), nullptr);
    }
    uint8_t* d_W = nullptr;
    float *d_x = nullptr, *d_dec = nullptr, *d_dot = nullptr;
    if (!check_cu(cudaMalloc(&d_W, W.size()), "malloc d_W K")) return false;
    if (!check_cu(cudaMalloc(&d_x, x.size() * 4), "malloc d_x K")) return false;
    if (!check_cu(cudaMalloc(&d_dec, gpu_dec.size() * 4), "malloc d_dec K")) return false;
    if (!check_cu(cudaMalloc(&d_dot, gpu_dot.size() * 4), "malloc d_dot K")) return false;
    cudaMemcpy(d_W, W.data(), W.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(d_x, x.data(), x.size() * 4, cudaMemcpyHostToDevice);
    strata::q4lite::gpu::debug::decode_sb(code, d_W, n_sb, d_dec, 0);
    strata::q4lite::gpu::debug::dot_rows(code, d_W, rows, K, d_x, nullptr, d_dot, 0);
    cudaMemcpy(gpu_dec.data(), d_dec, gpu_dec.size() * 4, cudaMemcpyDeviceToHost);
    cudaMemcpy(gpu_dot.data(), d_dot, gpu_dot.size() * 4, cudaMemcpyDeviceToHost);
    cudaFree(d_W); cudaFree(d_x); cudaFree(d_dec); cudaFree(d_dot);
    float max_dec = 0.0f, max_dot = 0.0f;
    for (int i = 0; i < K; ++i) {
        if (!std::isfinite(cpu_dec[i]) || !std::isfinite(gpu_dec[i])) {
            std::printf("[Test K cpu_vs_gpu %s] FAIL non-finite decode at %d\n", name, i);
            return false;
        }
        max_dec = std::max(max_dec, std::fabs(cpu_dec[i] - gpu_dec[i]));
    }
    for (int r = 0; r < rows; ++r) {
        if (!std::isfinite(cpu_dot[r]) || !std::isfinite(gpu_dot[r])) {
            std::printf("[Test K cpu_vs_gpu %s] FAIL non-finite dot at %d\n", name, r);
            return false;
        }
        max_dot = std::max(max_dot, std::fabs(cpu_dot[r] - gpu_dot[r]));
    }
    std::printf("[Test K cpu_vs_gpu %s] max_dec_diff = %.6e  max_dot_diff = %.6e\n", name, max_dec, max_dot);
    return max_dec == 0.0f && max_dot < 1e-4f;
}

static bool bench_tier2_moe_speed() {
    std::printf("\n=== RX 9070 XT Routed MoE Speed Benchmark (E=256, D=2048, I=512, top_k=8, cold VRAM) ===\n");
    const int E = 256, D = 2048, I = 512, top_k = 8;
    const int max_N = 128, max_P = max_N * top_k;
    const int sx_b = (2 * I + 255) & ~255;

    std::vector<int8_t> h_s512(I), h_s2048(D);
    for (auto& s : h_s512) s = (xorshift32() & 1u) ? 1 : -1;
    for (auto& s : h_s2048) s = (xorshift32() & 1u) ? 1 : -1;
    std::vector<float> h_x(static_cast<size_t>(max_N) * D);
    for (auto& v : h_x) v = randf(0.5f);

    float *d_x = nullptr, *d_gu = nullptr, *d_act = nullptr, *d_ye = nullptr;
    Q8Blk *d_xq8 = nullptr, *d_aq8 = nullptr;
    int8_t *d_s512 = nullptr, *d_s2048 = nullptr;
    int *d_idx = nullptr, *d_idx_sets = nullptr;
    GroupWork gw{};
    bool gw_ok = false;
    cudaEvent_t ev0 = nullptr, ev1 = nullptr;
    bool bench_ok = true;

    const int n_sets = 32;
    std::vector<int> h_idx_sets(static_cast<size_t>(n_sets) * top_k);
    for (int s = 0; s < n_sets; ++s) {
        for (int k = 0; k < top_k; ++k) h_idx_sets[s * top_k + k] = (s * top_k + k) % E;
    }
    std::vector<int> h_idx_pf(max_P);
    for (int t = 0; t < max_N; ++t) {
        for (int k = 0; k < top_k; ++k) h_idx_pf[t * top_k + k] = (t * 17 + k * 29) % E;
    }

    bench_ok = check_cu(cudaMalloc(&d_x, h_x.size() * sizeof(float)), "b malloc x") &&
               check_cu(cudaMalloc(&d_gu, static_cast<size_t>(max_P) * 2 * I * sizeof(float)), "b malloc gu") &&
               check_cu(cudaMalloc(&d_act, static_cast<size_t>(max_P) * I * sizeof(float)), "b malloc act") &&
               check_cu(cudaMalloc(&d_ye, static_cast<size_t>(max_P) * D * sizeof(float)), "b malloc ye") &&
               check_cu(cudaMalloc(&d_xq8, static_cast<size_t>(max_N) * (D / 64) * sizeof(Q8Blk)), "b malloc xq8") &&
               check_cu(cudaMalloc(&d_aq8, static_cast<size_t>(max_P) * (I / 64) * sizeof(Q8Blk)), "b malloc aq8") &&
               check_cu(cudaMalloc(&d_s512, I), "b malloc s512") &&
               check_cu(cudaMalloc(&d_s2048, D), "b malloc s2048") &&
               check_cu(cudaMalloc(&d_idx, static_cast<size_t>(max_P) * sizeof(int)), "b malloc idx") &&
               check_cu(cudaMalloc(&d_idx_sets, static_cast<size_t>(n_sets) * top_k * sizeof(int)), "b malloc idx sets") &&
               check_cu(cudaMemcpy(d_x, h_x.data(), h_x.size() * sizeof(float), cudaMemcpyHostToDevice), "b H2D x") &&
               check_cu(cudaMemcpy(d_s512, h_s512.data(), I, cudaMemcpyHostToDevice), "b H2D s512") &&
               check_cu(cudaMemcpy(d_s2048, h_s2048.data(), D, cudaMemcpyHostToDevice), "b H2D s2048") &&
               check_cu(cudaMemcpy(d_idx_sets, h_idx_sets.data(), h_idx_sets.size() * sizeof(int), cudaMemcpyHostToDevice), "b H2D idx sets") &&
               check_cu(cudaMemcpy(d_idx, h_idx_pf.data(), h_idx_pf.size() * sizeof(int), cudaMemcpyHostToDevice), "b H2D idx pf");

    if (bench_ok) {
        gw_ok = grouped_alloc(gw, max_P, E);
        if (!gw_ok) {
            std::fprintf(stderr, "grouped_alloc failed\n");
            bench_ok = false;
        }
    }
    if (bench_ok) {
        bench_ok = check_cu(cudaEventCreate(&ev0), "b create ev0") &&
                   check_cu(cudaEventCreate(&ev1), "b create ev1");
    }

    struct CodecInfo { int code; const char* name; };
    const CodecInfo codecs[] = {
        {9,  "ODCE8_3B (old 3b)"},
        {10, "ODCE8_2B (old 2b)"},
        {11, "E8P12    (new 2b)"},
        {12, "QTIP-2.5 (new 2.5b)"},
        {13, "QTIP-3.0 (new 3b)"},
    };

    const int prev_pf_i8 = g_pf_i8_moe;
    if (bench_ok) {
        std::printf("%-21s | %4s | %8s | %9s | %9s | %9s | %9s | %9s\n",
                    "Codec", "B/sb", "GB (48L)", "Dec1 FP32", "Dec1 Q8", "Dec1 BW", "PF32 ms", "PF128 ms");
        std::printf("----------------------+------+----------+-----------+-----------+-----------+-----------+----------\n");
        g_pf_i8_moe = 2;  // exact 2-slice WMMA
    }

    for (const auto& ci : codecs) {
        if (!bench_ok) break;
        const size_t sbb = static_cast<size_t>(sb_bytes(ci.code));
        const size_t wgu_b = static_cast<size_t>(2 * I) * (D / 256) * sbb;
        const size_t wdn_b = static_cast<size_t>(D) * (I / 256) * sbb;
        const size_t slab_b = (static_cast<size_t>(sx_b) + wgu_b + wdn_b + 16383u) & ~size_t(16383u);
        const size_t tot_b = static_cast<size_t>(E) * slab_b;

        std::vector<uint8_t> h_sec4(tot_b, 0x55);
        std::vector<strata::q4lite::ExpertDesc> h_desc(E);
        for (int e = 0; e < E; ++e) {
            const size_t off = static_cast<size_t>(e) * slab_b;
            h_desc[e] = {off, ci.code, ci.code, static_cast<int>(sx_b + wgu_b), static_cast<int>(slab_b)};
            uint8_t* p = h_sec4.data() + off + sx_b;
            const uint16_t dh = strata::q4lite::q4_f32_to_fp16(0.02f);
            for (size_t b = 0; b < (wgu_b + wdn_b) / sbb; ++b) {
                std::memcpy(p + b * sbb, &dh, 2);
                p[b * sbb + 2] = p[b * sbb + 3] = p[b * sbb + 4] = p[b * sbb + 5] = 200;
            }
        }
        uint8_t* d_sec4 = nullptr;
        strata::q4lite::ExpertDesc* d_desc = nullptr;
        const bool alloc_ok =
            check_cu(cudaMalloc(&d_sec4, tot_b), "b malloc sec4") &&
            check_cu(cudaMalloc(&d_desc, E * sizeof(strata::q4lite::ExpertDesc)), "b malloc desc") &&
            check_cu(cudaMemcpy(d_sec4, h_sec4.data(), tot_b, cudaMemcpyHostToDevice), "b H2D sec4") &&
            check_cu(cudaMemcpy(d_desc, h_desc.data(), E * sizeof(strata::q4lite::ExpertDesc), cudaMemcpyHostToDevice), "b H2D desc");
        if (!alloc_ok) {
            cudaFree(d_sec4);
            cudaFree(d_desc);
            bench_ok = false;
            break;
        }

        // 1) Decode N=1 FP32
        for (int it = 0; it < 16; ++it) {
            const int* di = d_idx_sets + (it % n_sets) * top_k;
            moe_gu(d_sec4, d_desc, 0, di, 1, top_k, E, D, I, d_x, false, d_gu, 0);
            odce8_moe_act(d_gu, d_s512, d_act, false, 1, top_k, I, 0);
            moe_dn(d_sec4, d_desc, 0, di, 1, top_k, E, D, I, d_act, false, d_ye, 0);
        }
        cudaDeviceSynchronize();
        cudaEventRecord(ev0, 0);
        for (int it = 0; it < 128; ++it) {
            const int* di = d_idx_sets + (it % n_sets) * top_k;
            moe_gu(d_sec4, d_desc, 0, di, 1, top_k, E, D, I, d_x, false, d_gu, 0);
            odce8_moe_act(d_gu, d_s512, d_act, false, 1, top_k, I, 0);
            moe_dn(d_sec4, d_desc, 0, di, 1, top_k, E, D, I, d_act, false, d_ye, 0);
        }
        cudaEventRecord(ev1, 0);
        cudaEventSynchronize(ev1);
        if (!check_cu(cudaGetLastError(), "bench dec fp32")) bench_ok = false;
        float ms_dec_f = 0.0f;
        cudaEventElapsedTime(&ms_dec_f, ev0, ev1);
        const float us_dec_f = (ms_dec_f * 1000.0f) / 128.0f;

        // 2) Decode N=1 Q8 v_dot4
        for (int it = 0; it < 16; ++it) {
            const int* di = d_idx_sets + (it % n_sets) * top_k;
            strata::q4lite::gpu::quant_q8(d_x, d_xq8, 1, D, false, 0);
            strata::q4lite::gpu::moe_gu(d_sec4, d_desc, 0, di, 1, top_k, E, D, I, d_xq8, true, d_gu, 0);
            odce8_moe_act(d_gu, d_s512, d_aq8, true, 1, top_k, I, 0);
            strata::q4lite::gpu::moe_dn(d_sec4, d_desc, 0, di, 1, top_k, E, D, I, d_aq8, true, d_ye, 0);
        }
        cudaDeviceSynchronize();
        cudaEventRecord(ev0, 0);
        for (int it = 0; it < 128; ++it) {
            const int* di = d_idx_sets + (it % n_sets) * top_k;
            strata::q4lite::gpu::quant_q8(d_x, d_xq8, 1, D, false, 0);
            strata::q4lite::gpu::moe_gu(d_sec4, d_desc, 0, di, 1, top_k, E, D, I, d_xq8, true, d_gu, 0);
            odce8_moe_act(d_gu, d_s512, d_aq8, true, 1, top_k, I, 0);
            strata::q4lite::gpu::moe_dn(d_sec4, d_desc, 0, di, 1, top_k, E, D, I, d_aq8, true, d_ye, 0);
        }
        cudaEventRecord(ev1, 0);
        cudaEventSynchronize(ev1);
        if (!check_cu(cudaGetLastError(), "bench dec q8")) bench_ok = false;
        float ms_dec_q8 = 0.0f;
        cudaEventElapsedTime(&ms_dec_q8, ev0, ev1);
        const float us_dec_q8 = (ms_dec_q8 * 1000.0f) / 128.0f;
        const float eff_gbs = (static_cast<float>(top_k) * static_cast<float>(wgu_b + wdn_b)) / (us_dec_q8 * 1e3f);

        // 3) Prefill N=32 & N=128 (RDNA4 int8 WMMA)
        const unsigned mask = (1u << ci.code);
        float ms_pf32 = 0.0f, ms_pf128 = 0.0f;
        for (int N : {32, 128}) {
            const int P = N * top_k;
            bool pf_ok = true;
            for (int it = 0; it < 4; ++it) {
                grouped_tc_route(gw, d_idx, P, 0);
                const bool ok_gu = grouped_tc_gu(gw, d_sec4, d_desc, 0, nullptr, P, top_k, D, I, d_x, d_gu, 0, mask, 0);
                odce8_moe_act(d_gu, d_s512, d_act, false, N, top_k, I, 0);
                const bool ok_dn = grouped_tc_dn(gw, d_sec4, d_desc, 0, nullptr, P, top_k, D, I, d_act, d_ye, 0, mask, 0);
                if (!ok_gu || !ok_dn) pf_ok = false;
            }
            if (!pf_ok) {
                std::fprintf(stderr, "WARN: grouped_tc_gu/dn returned false for %s N=%d\n", ci.name, N);
                bench_ok = false;
            }
            cudaDeviceSynchronize();
            cudaEventRecord(ev0, 0);
            for (int it = 0; it < 20; ++it) {
                grouped_tc_route(gw, d_idx, P, 0);
                const bool ok_gu = grouped_tc_gu(gw, d_sec4, d_desc, 0, nullptr, P, top_k, D, I, d_x, d_gu, 0, mask, 0);
                odce8_moe_act(d_gu, d_s512, d_act, false, N, top_k, I, 0);
                const bool ok_dn = grouped_tc_dn(gw, d_sec4, d_desc, 0, nullptr, P, top_k, D, I, d_act, d_ye, 0, mask, 0);
                if (!ok_gu || !ok_dn) pf_ok = false;
            }
            cudaEventRecord(ev1, 0);
            cudaEventSynchronize(ev1);
            if (!check_cu(cudaGetLastError(), "bench prefill wmma")) bench_ok = false;
            if (!pf_ok) {
                std::fprintf(stderr, "WARN: grouped_tc_gu/dn returned false in timed loop for %s N=%d\n", ci.name, N);
                bench_ok = false;
            }
            float tot_ms = 0.0f;
            cudaEventElapsedTime(&tot_ms, ev0, ev1);
            if (N == 32) ms_pf32 = tot_ms / 20.0f;
            else ms_pf128 = tot_ms / 20.0f;
        }

        std::printf("%-21s | %4zu | %8.3f | %6.1f us | %6.1f us | %5.0f GBs | %6.3f ms | %6.3f ms\n",
                    ci.name, sbb, (48.0 * tot_b) / 1e9, us_dec_f, us_dec_q8, eff_gbs, ms_pf32, ms_pf128);
        cudaFree(d_sec4);
        cudaFree(d_desc);
    }

    g_pf_i8_moe = prev_pf_i8;
    if (ev0) cudaEventDestroy(ev0);
    if (ev1) cudaEventDestroy(ev1);
    if (gw_ok) grouped_free(gw);
    cudaFree(d_x); cudaFree(d_gu); cudaFree(d_act); cudaFree(d_ye);
    cudaFree(d_xq8); cudaFree(d_aq8); cudaFree(d_s512); cudaFree(d_s2048);
    cudaFree(d_idx); cudaFree(d_idx_sets);
    return bench_ok;
}

static bool test_tiered_q4g64() {
    const int rows = 64, K = 2048, nsb = K / 256, ngr = K / 64, out_stride = 96, off = 16;
    std::vector<uint8_t> h_s8(static_cast<size_t>(rows) * nsb * 262u, 0);
    std::vector<float> h_w(static_cast<size_t>(rows) * K, 0.0f);
    for (int r = 0; r < rows; ++r) {
        for (int sb = 0; sb < nsb; ++sb) {
            uint8_t* blk = h_s8.data() + (static_cast<size_t>(r) * nsb + sb) * 262u;
            const __half dh = __float2half(0.02f + 0.005f * (r & 3));
            const float df = __half2float(dh);
            std::memcpy(blk, &dh, 2);
            for (int g = 0; g < 4; ++g) {
                const uint8_t u = static_cast<uint8_t>(128 + ((r * 17 + sb * 13 + g * 29) & 127));
                blk[2 + g] = u;
                const float eff = df * (static_cast<float>(u) / 255.0f);
                for (int i = 0; i < 64; ++i) {
                    const int8_t q = static_cast<int8_t>(static_cast<int>(xorshift32() % 201u) - 100);
                    blk[6 + g * 64 + i] = static_cast<uint8_t>(q);
                    h_w[static_cast<size_t>(r) * K + sb * 256 + g * 64 + i] = static_cast<float>(q) * eff;
                }
            }
        }
    }
    const int N_max = 3;
    std::vector<float> h_x(static_cast<size_t>(N_max) * K);
    for (auto& v : h_x) v = randf(1.0f);

    uint8_t* d_s8 = nullptr;
    uint32_t* d_q4 = nullptr;
    float* d_sc = nullptr;
    float *d_x = nullptr, *d_out = nullptr;
    check_cu(cudaMalloc(&d_s8, h_s8.size()), "malloc s8");
    check_cu(cudaMalloc(&d_q4, static_cast<size_t>(rows) * (K / 8) * sizeof(uint32_t)), "malloc q4");
    check_cu(cudaMalloc(&d_sc, static_cast<size_t>(rows) * ngr * sizeof(float)), "malloc sc");
    check_cu(cudaMalloc(&d_x, h_x.size() * sizeof(float)), "malloc tx");
    check_cu(cudaMalloc(&d_out, static_cast<size_t>(N_max) * out_stride * sizeof(float)), "malloc tout");
    check_cu(cudaMemcpy(d_s8, h_s8.data(), h_s8.size(), cudaMemcpyHostToDevice), "H2D s8");
    check_cu(cudaMemcpy(d_x, h_x.data(), h_x.size() * sizeof(float), cudaMemcpyHostToDevice), "H2D tx");

    strata::q4lite::gpu::repack_s8_to_q4g64(d_s8, rows, K, d_q4, d_sc, 0);
    if (!check_cu(cudaDeviceSynchronize(), "sync repack_s8_to_q4g64")) return false;

    double min_cos = 1.0;
    double max_rel_err = 0.0;
    bool bounds_ok = true;
    bool finite_ok = true;
    for (int N : {1, 3}) {
        check_cu(cudaMemset(d_out, 0, static_cast<size_t>(N_max) * out_stride * sizeof(float)), "zero tout");
        strata::q4lite::gpu::gemv_q4g64(d_q4, d_sc, rows, K, d_x, N, d_out + off, out_stride, 0);
        if (!check_cu(cudaDeviceSynchronize(), "sync gemv_q4g64")) return false;
        std::vector<float> h_out(static_cast<size_t>(N) * out_stride, 0.0f);
        check_cu(cudaMemcpy(h_out.data(), d_out, h_out.size() * sizeof(float), cudaMemcpyDeviceToHost), "D2H tout");
        double dot = 0.0, nr = 0.0, ng = 0.0, err_sq = 0.0;
        for (int t = 0; t < N; ++t) {
            for (int r = 0; r < off; ++r) if (h_out[t * out_stride + r] != 0.0f) bounds_ok = false;
            for (int r = off + rows; r < out_stride; ++r) if (h_out[t * out_stride + r] != 0.0f) bounds_ok = false;
            for (int r = 0; r < rows; ++r) {
                double ref = 0.0;
                for (int k = 0; k < K; ++k) ref += static_cast<double>(h_w[static_cast<size_t>(r) * K + k]) * h_x[static_cast<size_t>(t) * K + k];
                const double got = h_out[t * out_stride + off + r];
                if (!std::isfinite(got)) {
                    finite_ok = false;
                } else {
                    const double diff = got - ref;
                    err_sq += diff * diff;
                    dot += ref * got;
                    nr += ref * ref;
                    ng += got * got;
                }
            }
        }
        const double cos = (nr > 0 && ng > 0) ? (dot / (std::sqrt(nr) * std::sqrt(ng))) : 0.0;
        const double rel_err = (nr > 0) ? std::sqrt(err_sq / nr) : 0.0;
        if (!std::isfinite(cos) || !std::isfinite(rel_err)) finite_ok = false;
        if (cos < min_cos) min_cos = cos;
        if (rel_err > max_rel_err) max_rel_err = rel_err;
    }
    // Verify repack_s8p_to_q4g64 matches repack_s8_to_q4g64 bit-identically
    int8_t* d_qp = nullptr;
    float* d_ep = nullptr;
    uint32_t* d_q4p = nullptr;
    float* d_scp = nullptr;
    check_cu(cudaMalloc(&d_qp, static_cast<size_t>(rows) * K), "malloc qp");
    check_cu(cudaMalloc(&d_ep, static_cast<size_t>(rows) * ngr * sizeof(float)), "malloc ep");
    check_cu(cudaMalloc(&d_q4p, static_cast<size_t>(rows) * (K / 8) * sizeof(uint32_t)), "malloc q4p");
    check_cu(cudaMalloc(&d_scp, static_cast<size_t>(rows) * ngr * sizeof(float)), "malloc scp");
    strata::ling32::gpu::repack_s8(d_s8, rows, K, d_qp, d_ep, 0);
    strata::q4lite::gpu::repack_s8p_to_q4g64(d_qp, d_ep, rows, K, d_q4p, d_scp, 0);
    if (!check_cu(cudaDeviceSynchronize(), "sync repack_s8p_to_q4g64")) return false;
    std::vector<uint32_t> h_q4a(static_cast<size_t>(rows) * (K / 8)), h_q4b(static_cast<size_t>(rows) * (K / 8));
    std::vector<float> h_sca(static_cast<size_t>(rows) * ngr), h_scb(static_cast<size_t>(rows) * ngr);
    check_cu(cudaMemcpy(h_q4a.data(), d_q4, h_q4a.size() * 4, cudaMemcpyDeviceToHost), "D2H q4a");
    check_cu(cudaMemcpy(h_q4b.data(), d_q4p, h_q4b.size() * 4, cudaMemcpyDeviceToHost), "D2H q4b");
    check_cu(cudaMemcpy(h_sca.data(), d_sc, h_sca.size() * sizeof(float), cudaMemcpyDeviceToHost), "D2H sca");
    check_cu(cudaMemcpy(h_scb.data(), d_scp, h_scb.size() * sizeof(float), cudaMemcpyDeviceToHost), "D2H scb");
    size_t q4_diff = 0, sc_diff = 0;
    for (size_t i = 0; i < h_q4a.size(); ++i) if (h_q4a[i] != h_q4b[i]) ++q4_diff;
    for (size_t i = 0; i < h_sca.size(); ++i) {
        const float a = h_sca[i], b = h_scb[i];
        if (!std::isfinite(a) || !std::isfinite(b) || std::fabs(a - b) > 1e-6f * std::max(1.0f, std::fabs(a))) ++sc_diff;
    }
    cudaFree(d_qp); cudaFree(d_ep); cudaFree(d_q4p); cudaFree(d_scp);

    std::printf("[Test L tiered_q4g64] min_cos = %.6f | max_rel_err = %.6f | finite = %d | bounds_ok = %d | s8p_q4_diff = %zu | s8p_sc_diff = %zu\n",
                min_cos, max_rel_err, finite_ok ? 1 : 0, bounds_ok ? 1 : 0, q4_diff, sc_diff);
    cudaFree(d_s8); cudaFree(d_q4); cudaFree(d_sc); cudaFree(d_x); cudaFree(d_out);
    return finite_ok && bounds_ok && min_cos > 0.995 && max_rel_err < 0.25 && q4_diff == 0 && sc_diff == 0;
}

static bool test_rdna2_q8_tiled_parity(int code, const char* name) {
    const int D = 512, I = 256, E = 4, top_k = 2, N = 32, P = N * top_k;
    const size_t sbb = static_cast<size_t>(sb_bytes(code));
    const size_t sx_b = static_cast<size_t>(I) * 2u;
    const size_t wgu_b = static_cast<size_t>(2 * I) * (D / 256) * sbb;
    const size_t wdn_b = static_cast<size_t>(D) * (I / 256) * sbb;
    const size_t slab_b = (sx_b + wgu_b + wdn_b + 16383u) & ~size_t(16383u);

    std::vector<uint8_t> h_sec4(E * slab_b, 0x33);
    std::vector<strata::q4lite::ExpertDesc> h_desc(E);
    const uint16_t dh = strata::q4lite::q4_f32_to_fp16(0.02f);
    for (int e = 0; e < E; ++e) {
        const size_t off = static_cast<size_t>(e) * slab_b;
        h_desc[e] = {off, code, code, static_cast<int>(sx_b + wgu_b), static_cast<int>(slab_b)};
        uint8_t* p = h_sec4.data() + off + sx_b;
        for (size_t b = 0; b < (wgu_b + wdn_b) / sbb; ++b) {
            std::memcpy(p + b * sbb, &dh, 2);
            p[b * sbb + 2] = 180;
            p[b * sbb + 3] = 200;
            p[b * sbb + 4] = 220;
            p[b * sbb + 5] = 190;
            for (size_t j = 6; j < sbb; ++j) p[b * sbb + j] = static_cast<uint8_t>((xorshift32() >> 8) & 0xFFu);
        }
    }
    std::vector<float> h_x(static_cast<size_t>(N) * D);
    for (auto& v : h_x) v = randf(1.0f);
    std::vector<int> h_idx(P);
    for (int t = 0; t < N; ++t) {
        h_idx[t * top_k + 0] = t % E;
        h_idx[t * top_k + 1] = (t + 1) % E;
    }

    uint8_t* d_sec4 = nullptr;
    strata::q4lite::ExpertDesc* d_desc = nullptr;
    float *d_x = nullptr, *d_gu_ref = nullptr, *d_gu_r2 = nullptr, *d_act_ref = nullptr, *d_ye_ref = nullptr, *d_ye_r2 = nullptr;
    Q8Blk *d_xq8 = nullptr, *d_aq8 = nullptr;
    int8_t* d_s512 = nullptr;
    int* d_idx = nullptr;
    std::vector<int8_t> h_s512(I, 1);
    for (int i = 0; i < I; ++i) if (xorshift32() & 1u) h_s512[i] = -1;

    check_cu(cudaMalloc(&d_sec4, h_sec4.size()), "r2 malloc sec4");
    check_cu(cudaMalloc(&d_desc, E * sizeof(strata::q4lite::ExpertDesc)), "r2 malloc desc");
    check_cu(cudaMalloc(&d_x, h_x.size() * sizeof(float)), "r2 malloc x");
    check_cu(cudaMalloc(&d_gu_ref, static_cast<size_t>(P) * 2 * I * sizeof(float)), "r2 malloc gu_ref");
    check_cu(cudaMalloc(&d_gu_r2, static_cast<size_t>(P) * 2 * I * sizeof(float)), "r2 malloc gu_r2");
    check_cu(cudaMalloc(&d_act_ref, static_cast<size_t>(P) * I * sizeof(float)), "r2 malloc act");
    check_cu(cudaMalloc(&d_ye_ref, static_cast<size_t>(P) * D * sizeof(float)), "r2 malloc ye_ref");
    check_cu(cudaMalloc(&d_ye_r2, static_cast<size_t>(P) * D * sizeof(float)), "r2 malloc ye_r2");
    check_cu(cudaMalloc(&d_xq8, static_cast<size_t>(N) * (D / 64) * sizeof(Q8Blk)), "r2 malloc xq8");
    check_cu(cudaMalloc(&d_aq8, static_cast<size_t>(P) * (I / 64) * sizeof(Q8Blk)), "r2 malloc aq8");
    check_cu(cudaMalloc(&d_s512, I), "r2 malloc s512");
    check_cu(cudaMalloc(&d_idx, P * sizeof(int)), "r2 malloc idx");
    check_cu(cudaMemcpy(d_sec4, h_sec4.data(), h_sec4.size(), cudaMemcpyHostToDevice), "r2 H2D sec4");
    check_cu(cudaMemcpy(d_desc, h_desc.data(), E * sizeof(strata::q4lite::ExpertDesc), cudaMemcpyHostToDevice), "r2 H2D desc");
    check_cu(cudaMemcpy(d_x, h_x.data(), h_x.size() * sizeof(float), cudaMemcpyHostToDevice), "r2 H2D x");
    check_cu(cudaMemcpy(d_s512, h_s512.data(), I, cudaMemcpyHostToDevice), "r2 H2D s512");
    check_cu(cudaMemcpy(d_idx, h_idx.data(), P * sizeof(int), cudaMemcpyHostToDevice), "r2 H2D idx");

    strata::q4lite::gpu::GroupWork gw;
    const bool gw_ok = grouped_alloc(gw, P, E);
    if (!gw_ok) return false;

    strata::q4lite::gpu::quant_q8(d_x, d_xq8, N, D, false, 0);
    strata::q4lite::gpu::moe_gu(d_sec4, d_desc, 0, d_idx, N, top_k, E, D, I, d_xq8, true, d_gu_ref, 0);
    odce8_moe_act(d_gu_ref, d_s512, d_aq8, true, N, top_k, I, 0);
    strata::q4lite::gpu::moe_dn(d_sec4, d_desc, 0, d_idx, N, top_k, E, D, I, d_aq8, true, d_ye_ref, 0);

    rdna2_grouped_route(gw, d_idx, d_desc, 0, nullptr, P, 0);
    rdna2_grouped_gu_q8(gw, d_sec4, d_desc, 0, nullptr, P, top_k, D, I, d_xq8, d_gu_r2, 0);
    rdna2_grouped_dn_q8(gw, d_sec4, d_desc, 0, nullptr, P, top_k, D, I, d_aq8, d_ye_r2, 0);
    if (!check_cu(cudaDeviceSynchronize(), "r2 sync")) return false;

    auto cmp = [&](const float* da, const float* db, size_t n, double& out_cos, double& out_diff) {
        std::vector<float> a(n), b(n);
        cudaMemcpy(a.data(), da, n * sizeof(float), cudaMemcpyDeviceToHost);
        cudaMemcpy(b.data(), db, n * sizeof(float), cudaMemcpyDeviceToHost);
        double dot = 0.0, na = 0.0, nb = 0.0, mx = 0.0;
        bool fin = true;
        for (size_t i = 0; i < n; ++i) {
            if (!std::isfinite(a[i]) || !std::isfinite(b[i])) fin = false;
            dot += static_cast<double>(a[i]) * b[i];
            na += static_cast<double>(a[i]) * a[i];
            nb += static_cast<double>(b[i]) * b[i];
            const double d = std::fabs(static_cast<double>(a[i]) - b[i]);
            if (d > mx) mx = d;
        }
        out_cos = (na > 0 && nb > 0) ? (dot / (std::sqrt(na) * std::sqrt(nb))) : 0.0;
        out_diff = mx;
        return fin && out_cos > 0.999999 && mx < 1e-4;
    };

    double c_gu = 0.0, d_gu_m = 0.0, c_dn = 0.0, d_dn_m = 0.0;
    const bool ok_gu = cmp(d_gu_ref, d_gu_r2, static_cast<size_t>(P) * 2 * I, c_gu, d_gu_m);
    const bool ok_dn = cmp(d_ye_ref, d_ye_r2, static_cast<size_t>(P) * D, c_dn, d_dn_m);
    std::printf("[Test M rdna2_q8_tiled %-8s] gu_cos=%.6f max_d=%.2e | dn_cos=%.6f max_d=%.2e\n",
                name, c_gu, d_gu_m, c_dn, d_dn_m);

    grouped_free(gw);
    cudaFree(d_sec4); cudaFree(d_desc); cudaFree(d_x); cudaFree(d_gu_ref); cudaFree(d_gu_r2);
    cudaFree(d_act_ref); cudaFree(d_ye_ref); cudaFree(d_ye_r2); cudaFree(d_xq8); cudaFree(d_aq8);
    cudaFree(d_s512); cudaFree(d_idx);
    return ok_gu && ok_dn;
}

static bool test_ep_split_merge_parity() {
    const int N = 4, top_k = 8, D = 2048, hc = 4, split_e = 128;
    std::vector<float> h_ye(static_cast<size_t>(N) * top_k * D), h_rw(N * top_k), h_sh(N * D), h_sg(N), h_raw(N * hc), h_h(static_cast<size_t>(N) * hc * D);
    std::vector<int> h_ridx(N * top_k);
    std::vector<int8_t> h_s(D);
    for (auto& v : h_ye) v = randf(0.5f);
    for (auto& v : h_rw) v = 0.05f + std::fabs(randf(0.2f));
    for (auto& v : h_sh) v = randf(0.3f);
    for (auto& v : h_sg) v = randf(0.5f);
    for (auto& v : h_raw) v = randf(0.5f);
    for (auto& v : h_h) v = randf(0.2f);
    for (auto& v : h_ridx) v = static_cast<int>(xorshift32() & 255u);
    for (auto& s : h_s) s = (xorshift32() & 1u) ? 1 : -1;

    float *d_ye = nullptr, *d_rw = nullptr, *d_sh = nullptr, *d_sg = nullptr, *d_raw = nullptr;
    float *d_y_ref = nullptr, *d_y_ep = nullptr, *d_y_part = nullptr;
    int* d_ridx = nullptr;
    int8_t* d_s = nullptr;
    check_cu(cudaMalloc(&d_ye, h_ye.size() * 4), "ep ye");
    check_cu(cudaMalloc(&d_rw, h_rw.size() * 4), "ep rw");
    check_cu(cudaMalloc(&d_sh, h_sh.size() * 4), "ep sh");
    check_cu(cudaMalloc(&d_sg, h_sg.size() * 4), "ep sg");
    check_cu(cudaMalloc(&d_raw, h_raw.size() * 4), "ep raw");
    check_cu(cudaMalloc(&d_y_ref, static_cast<size_t>(N) * D * 4), "ep yref");
    check_cu(cudaMalloc(&d_y_ep, static_cast<size_t>(N) * D * 4), "ep yep");
    check_cu(cudaMalloc(&d_y_part, static_cast<size_t>(N) * D * 4), "ep ypart");
    check_cu(cudaMalloc(&d_ridx, h_ridx.size() * 4), "ep ridx");
    check_cu(cudaMalloc(&d_s, D), "ep s");

    check_cu(cudaMemcpy(d_ye, h_ye.data(), h_ye.size() * 4, cudaMemcpyHostToDevice), "ep H2D ye");
    check_cu(cudaMemcpy(d_rw, h_rw.data(), h_rw.size() * 4, cudaMemcpyHostToDevice), "ep H2D rw");
    check_cu(cudaMemcpy(d_sh, h_sh.data(), h_sh.size() * 4, cudaMemcpyHostToDevice), "ep H2D sh");
    check_cu(cudaMemcpy(d_sg, h_sg.data(), h_sg.size() * 4, cudaMemcpyHostToDevice), "ep H2D sg");
    check_cu(cudaMemcpy(d_raw, h_raw.data(), h_raw.size() * 4, cudaMemcpyHostToDevice), "ep H2D raw");
    check_cu(cudaMemcpy(d_ridx, h_ridx.data(), h_ridx.size() * 4, cudaMemcpyHostToDevice), "ep H2D ridx");
    check_cu(cudaMemcpy(d_s, h_s.data(), D, cudaMemcpyHostToDevice), "ep H2D s");

    odce8_moe_merge_rht_inv(d_ye, d_rw, d_sh, d_sg, d_s, d_y_ref, d_raw, nullptr, N, top_k, D, hc, false, 0);
    ep_reduce_ye(d_ye, d_rw, d_ridx, split_e, 256, d_y_part, N, top_k, D, 0);
    odce8_moe_merge_rht_inv(d_ye, d_rw, d_sh, d_sg, d_s, d_y_ep, d_raw, nullptr, N, top_k, D, hc, false, 0, d_ridx, split_e, d_y_part);
    if (!check_cu(cudaDeviceSynchronize(), "ep sync")) return false;

    std::vector<float> y_ref(static_cast<size_t>(N) * D), y_ep(static_cast<size_t>(N) * D);
    check_cu(cudaMemcpy(y_ref.data(), d_y_ref, y_ref.size() * 4, cudaMemcpyDeviceToHost), "ep D2H ref");
    check_cu(cudaMemcpy(y_ep.data(), d_y_ep, y_ep.size() * 4, cudaMemcpyDeviceToHost), "ep D2H ep");
    const float max_d = max_abs_diff(y_ref, y_ep);
    std::printf("[Test N ep_split_merge] max_abs_diff = %.6e\n", max_d);

    cudaFree(d_ye); cudaFree(d_rw); cudaFree(d_sh); cudaFree(d_sg); cudaFree(d_raw);
    cudaFree(d_y_ref); cudaFree(d_y_ep); cudaFree(d_y_part); cudaFree(d_ridx); cudaFree(d_s);
    return max_d < 1e-5f;
}

}  // namespace

static bool test_odce8_rht_b256_parity() {
    const int N = 4;
    const int dims[] = {256, 2304, 2560, 7168, 14336};
    bool all_ok = true;
    for (int dim : dims) {
        std::vector<float> h_x(static_cast<size_t>(N) * dim);
        std::vector<int8_t> h_s(dim);
        std::vector<float> h_ref_fwd(h_x.size()), h_gpu_fwd(h_x.size()), h_gpu_rt(h_x.size());
        for (auto& v : h_x) v = randf(1.5f);
        for (auto& s : h_s) s = (xorshift32() & 1u) ? 1 : -1;
        odce8_rht_b256_cpu(h_x.data(), h_s.data(), h_ref_fwd.data(), N, dim, 0);

        float *d_x = nullptr, *d_y = nullptr, *d_rt = nullptr;
        int8_t* d_s = nullptr;
        Q8Blk *d_q8_ref = nullptr, *d_q8_got = nullptr;
        const size_t n_q8 = static_cast<size_t>(N) * (dim / 64);
        check_cu(cudaMalloc(&d_x, h_x.size() * sizeof(float)), "malloc b256 x");
        check_cu(cudaMalloc(&d_y, h_x.size() * sizeof(float)), "malloc b256 y");
        check_cu(cudaMalloc(&d_rt, h_x.size() * sizeof(float)), "malloc b256 rt");
        check_cu(cudaMalloc(&d_s, static_cast<size_t>(dim)), "malloc b256 s");
        check_cu(cudaMalloc(&d_q8_ref, n_q8 * sizeof(Q8Blk)), "malloc b256 q8ref");
        check_cu(cudaMalloc(&d_q8_got, n_q8 * sizeof(Q8Blk)), "malloc b256 q8got");

        check_cu(cudaMemcpy(d_x, h_x.data(), h_x.size() * sizeof(float), cudaMemcpyHostToDevice), "H2D b256 x");
        check_cu(cudaMemcpy(d_s, h_s.data(), static_cast<size_t>(dim), cudaMemcpyHostToDevice), "H2D b256 s");

        odce8_rht_b256(d_x, d_s, d_y, N, dim, 0, 0);
        odce8_rht_b256(d_y, d_s, d_rt, N, dim, 1, 0);
        strata::q4lite::gpu::quant_q8(d_y, d_q8_ref, N, dim, false, 0);
        odce8_rht_b256_q8(d_x, d_s, d_q8_got, N, dim, 0);
        if (!check_cu(cudaDeviceSynchronize(), "sync b256")) return false;

        check_cu(cudaMemcpy(h_gpu_fwd.data(), d_y, h_x.size() * sizeof(float), cudaMemcpyDeviceToHost), "D2H b256 y");
        check_cu(cudaMemcpy(h_gpu_rt.data(), d_rt, h_x.size() * sizeof(float), cudaMemcpyDeviceToHost), "D2H b256 rt");
        std::vector<Q8Blk> h_q8_ref(n_q8), h_q8_got(n_q8);
        check_cu(cudaMemcpy(h_q8_ref.data(), d_q8_ref, n_q8 * sizeof(Q8Blk), cudaMemcpyDeviceToHost), "D2H b256 q8ref");
        check_cu(cudaMemcpy(h_q8_got.data(), d_q8_got, n_q8 * sizeof(Q8Blk), cudaMemcpyDeviceToHost), "D2H b256 q8got");

        const float cpu_diff = max_abs_diff(h_ref_fwd, h_gpu_fwd);
        const float rt_diff = max_abs_diff(h_x, h_gpu_rt);
        float max_d_diff = 0.0f;
        int max_q_diff = 0;
        for (size_t i = 0; i < n_q8; ++i) {
            max_d_diff = std::fmax(max_d_diff, std::fabs(h_q8_ref[i].d - h_q8_got[i].d));
            for (int j = 0; j < 64; ++j) {
                const int dq = std::abs(static_cast<int>(h_q8_ref[i].qs[j]) - static_cast<int>(h_q8_got[i].qs[j]));
                if (dq > max_q_diff) max_q_diff = dq;
            }
        }
        const bool ok_d = (cpu_diff < 1e-6f && rt_diff < 1e-6f && max_d_diff == 0.0f && max_q_diff == 0);
        std::printf("[Test O odce8_rht_b256 dim=%5d] cpu_diff=%.2e rt_diff=%.2e max_d_diff=%.2e max_q_diff=%d %s\n",
                    dim, cpu_diff, rt_diff, max_d_diff, max_q_diff, ok_d ? "OK" : "FAIL");
        all_ok = all_ok && ok_d;

        cudaFree(d_x); cudaFree(d_y); cudaFree(d_rt); cudaFree(d_s);
        cudaFree(d_q8_ref); cudaFree(d_q8_got);
    }
    return all_ok;
}

static bool test_odce8_dense_gemv_gemm_parity() {
    if (!strata::q4lite::gpu::dense_odce8_init(0)) {
        std::fprintf(stderr, "dense_odce8_init(0) failed\n");
        return false;
    }
    const int codes[] = {4, 8, 11, 12, 13};
    const char* names[] = {"S4_K", "S8_K", "E8P12", "QTIP25", "QTIP30"};
    const int rows = 256, K = 512, nsb = K / 256;
    const int Ns[] = {1, 16};
    bool all_ok = true;

    for (int ci = 0; ci < 5; ++ci) {
        const int code = codes[ci];
        const size_t sbb = static_cast<size_t>(sb_bytes(code));
        std::vector<uint8_t> h_W(static_cast<size_t>(rows) * nsb * sbb);
        for (auto& b : h_W) b = static_cast<uint8_t>(xorshift32() & 0xFFu);
        for (int r = 0; r < rows; ++r) {
            for (int sb = 0; sb < nsb; ++sb) {
                uint8_t* blk = h_W.data() + (static_cast<size_t>(r) * nsb + sb) * sbb;
                const uint16_t dh = strata::q4lite::q4_f32_to_fp16(code == 8 ? 0.005f : 0.03f);
                std::memcpy(blk, &dh, 2);
                blk[2] = 180; blk[3] = 210; blk[4] = 240; blk[5] = 255;
            }
        }
        uint8_t* d_W = nullptr;
        check_cu(cudaMalloc(&d_W, h_W.size()), "dense W malloc");
        check_cu(cudaMemcpy(d_W, h_W.data(), h_W.size(), cudaMemcpyHostToDevice), "dense W H2D");

        for (int N : Ns) {
            std::vector<float> h_x(static_cast<size_t>(N) * K);
            for (auto& v : h_x) v = randf(1.0f);
            std::vector<float> h_ref(static_cast<size_t>(N) * rows), h_f32(h_ref.size()), h_q8(h_ref.size());
            odce8_dense_cpu_ref(h_W.data(), code, rows, K, h_x.data(), N, h_ref.data());

            float *d_x = nullptr, *d_out = nullptr;
            Q8Blk* d_xq = nullptr;
            check_cu(cudaMalloc(&d_x, h_x.size() * 4), "dense x malloc");
            check_cu(cudaMalloc(&d_out, h_ref.size() * 4), "dense out malloc");
            check_cu(cudaMalloc(&d_xq, static_cast<size_t>(N) * (K / 64) * sizeof(Q8Blk)), "dense xq malloc");
            check_cu(cudaMemcpy(d_x, h_x.data(), h_x.size() * 4, cudaMemcpyHostToDevice), "dense x H2D");

            odce8_dense_gemv_f32(d_W, code, rows, K, d_x, N, d_out, rows, false, 0);
            if (!check_cu(cudaDeviceSynchronize(), "dense f32 sync")) return false;
            check_cu(cudaMemcpy(h_f32.data(), d_out, h_f32.size() * 4, cudaMemcpyDeviceToHost), "dense f32 D2H");

            strata::q4lite::gpu::quant_q8(d_x, d_xq, N, K, false, 0);
            odce8_dense_gemv_q8(d_W, code, rows, K, d_xq, N, d_out, rows, false, 0);
            if (!check_cu(cudaDeviceSynchronize(), "dense q8 sync")) return false;
            check_cu(cudaMemcpy(h_q8.data(), d_out, h_q8.size() * 4, cudaMemcpyDeviceToHost), "dense q8 D2H");

            const float f32_err = max_abs_diff(h_ref, h_f32);
            double num = 0.0, den = 0.0;
            for (size_t i = 0; i < h_ref.size(); ++i) {
                const double d = double(h_ref[i]) - double(h_q8[i]);
                num += d * d;
                den += double(h_ref[i]) * double(h_ref[i]);
            }
            const double q8_rel = std::sqrt(num / std::max(1e-18, den));
            const bool ok_c = (f32_err < 1e-4f && q8_rel < 2e-2);
            std::printf("[Test P dense_%-6s N=%2d] f32_max=%.2e q8_rel=%.4f %s\n",
                        names[ci], N, f32_err, q8_rel, ok_c ? "OK" : "FAIL");
            all_ok = all_ok && ok_c;
            cudaFree(d_x); cudaFree(d_out); cudaFree(d_xq);
        }
        cudaFree(d_W);
    }

    // Non-256 FP16 linear (SmolLM2-360M kv=320, H=960)
    {
        const int r16 = 320, k16 = 960;
        std::vector<uint16_t> h_W(static_cast<size_t>(r16) * k16);
        std::vector<float> h_Wf(h_W.size());
        for (size_t i = 0; i < h_W.size(); ++i) {
            const float v = randf(0.1f);
            const uint16_t h = strata::q4lite::q4_f32_to_fp16(v);
            h_W[i] = h;
            h_Wf[i] = strata::q4lite::q4_fp16_to_f32(h);
        }
        uint16_t* d_W = nullptr;
        check_cu(cudaMalloc(&d_W, h_W.size() * 2), "f16 W malloc");
        check_cu(cudaMemcpy(d_W, h_W.data(), h_W.size() * 2, cudaMemcpyHostToDevice), "f16 W H2D");
        for (int N : {1, 12}) {
            std::vector<float> h_x(static_cast<size_t>(N) * k16);
            for (auto& v : h_x) v = randf(1.0f);
            std::vector<float> h_ref(static_cast<size_t>(N) * r16, 0.0f), h_got(h_ref.size());
            for (int t = 0; t < N; ++t) {
                for (int r = 0; r < r16; ++r) {
                    float s = 0.0f;
                    for (int k = 0; k < k16; ++k) s += h_Wf[static_cast<size_t>(r) * k16 + k] * h_x[static_cast<size_t>(t) * k16 + k];
                    h_ref[static_cast<size_t>(t) * r16 + r] = s;
                }
            }
            float *d_x = nullptr, *d_out = nullptr;
            check_cu(cudaMalloc(&d_x, h_x.size() * 4), "f16 x malloc");
            check_cu(cudaMalloc(&d_out, h_got.size() * 4), "f16 out malloc");
            check_cu(cudaMemcpy(d_x, h_x.data(), h_x.size() * 4, cudaMemcpyHostToDevice), "f16 x H2D");
            odce8_dense_f16_linear(d_W, r16, k16, d_x, N, d_out, r16, false, 0);
            if (!check_cu(cudaDeviceSynchronize(), "f16 sync")) return false;
            check_cu(cudaMemcpy(h_got.data(), d_out, h_got.size() * 4, cudaMemcpyDeviceToHost), "f16 D2H");
            const float err = max_abs_diff(h_ref, h_got);
            const bool ok_f = (err < 1e-3f);
            std::printf("[Test P dense_F16    N=%2d] max_abs=%.2e %s\n", N, err, ok_f ? "OK" : "FAIL");
            all_ok = all_ok && ok_f;
            cudaFree(d_x); cudaFree(d_out);
        }
        cudaFree(d_W);
    }
    return all_ok;
}

static bool test_v2_gqa_kv_parity() {
    const int nh = 8, nkv = 2, hd = 128, max_ctx = 32;
    const int n_pf = 12, n_dec = 4, n_tot = n_pf + n_dec;
    const double theta = 1000000.0;
    const float eps = 1e-6f, scale = 1.0f / std::sqrt(static_cast<float>(hd)), softcap = 50.0f;
    const int sw = 8;

    std::vector<float> h_q0(static_cast<size_t>(n_tot) * nh * hd);
    std::vector<float> h_k0(static_cast<size_t>(n_tot) * nkv * hd);
    std::vector<float> h_v0(static_cast<size_t>(n_tot) * nkv * hd);
    std::vector<float> h_qn(hd), h_kn(hd);
    for (auto& x : h_q0) x = randf(1.2f);
    for (auto& x : h_k0) x = randf(1.2f);
    for (auto& x : h_v0) x = randf(1.2f);
    for (auto& x : h_qn) x = 0.8f + randf(0.4f);
    for (auto& x : h_kn) x = 0.8f + randf(0.4f);

    // Exact CPU reference (fp32): QK-norm + NEOX RoPE + GQA + softcap + sliding_window
    auto q_ref = h_q0, k_ref = h_k0;
    auto norm_rope = [&](std::vector<float>& buf, const std::vector<float>& nw, int heads) {
        for (int t = 0; t < n_tot; ++t) {
            for (int h = 0; h < heads; ++h) {
                float* p = buf.data() + (static_cast<size_t>(t) * heads + h) * hd;
                double ss = 0.0;
                for (int i = 0; i < hd; ++i) ss += double(p[i]) * double(p[i]);
                const float inv = 1.0f / std::sqrt(static_cast<float>(ss / hd) + eps);
                for (int i = 0; i < hd; ++i) p[i] = p[i] * inv * nw[i];
                const int half = hd / 2;
                for (int j = 0; j < half; ++j) {
                    const double freq = 1.0 / std::pow(theta, double(2 * j) / double(hd));
                    const float ang = static_cast<float>(double(t) * freq);
                    const float c = std::cos(ang), s = std::sin(ang);
                    const float x0 = p[j], x1 = p[j + half];
                    p[j] = x0 * c - x1 * s;
                    p[j + half] = x1 * c + x0 * s;
                }
            }
        }
    };
    norm_rope(q_ref, h_qn, nh);
    norm_rope(k_ref, h_kn, nkv);
    std::vector<float> out_ref(static_cast<size_t>(n_tot) * nh * hd, 0.0f);
    for (int t = 0; t < n_tot; ++t) {
        const int kv_len = t + 1;
        const int kv_start = std::max(0, kv_len - sw);
        for (int h = 0; h < nh; ++h) {
            const int kvh = h / (nh / nkv);
            const float* qp = q_ref.data() + (static_cast<size_t>(t) * nh + h) * hd;
            std::vector<float> sc(kv_len - kv_start);
            float mx = -1e30f;
            for (int kt = kv_start; kt < kv_len; ++kt) {
                const float* kp = k_ref.data() + (static_cast<size_t>(kt) * nkv + kvh) * hd;
                float dot = 0.0f;
                for (int i = 0; i < hd; ++i) dot += qp[i] * kp[i];
                float s = dot * scale;
                if (softcap > 0.0f) s = softcap * std::tanh(s / softcap);
                sc[kt - kv_start] = s;
                mx = std::max(mx, s);
            }
            float sum = 0.0f;
            for (auto& s : sc) { s = std::exp(s - mx); sum += s; }
            float* op = out_ref.data() + (static_cast<size_t>(t) * nh + h) * hd;
            for (int kt = kv_start; kt < kv_len; ++kt) {
                const float w = sc[kt - kv_start] / sum;
                const float* vp = h_v0.data() + (static_cast<size_t>(kt) * nkv + kvh) * hd;
                for (int i = 0; i < hd; ++i) op[i] += w * vp[i];
            }
        }
    }

    const int fmts[] = {0, 1, 4};
    const char* fnames[] = {"fp16", "int8", "q4_0"};
    const float tols[] = {2e-3f, 3e-2f, 1.5e-1f};
    bool all_ok = true;

    float *d_qn = nullptr, *d_kn = nullptr;
    check_cu(cudaMalloc(&d_qn, hd * 4), "q qn");
    check_cu(cudaMalloc(&d_kn, hd * 4), "q kn");
    check_cu(cudaMemcpy(d_qn, h_qn.data(), hd * 4, cudaMemcpyHostToDevice), "q qn H2D");
    check_cu(cudaMemcpy(d_kn, h_kn.data(), hd * 4, cudaMemcpyHostToDevice), "q kn H2D");

    for (int fi = 0; fi < 3; ++fi) {
        const int kv_fmt = fmts[fi];
        const size_t rows_kv = static_cast<size_t>(max_ctx) * nkv;
        const size_t vbytes = (kv_fmt == 0) ? (rows_kv * hd * 2) : (kv_fmt == 1 ? rows_kv * hd : rows_kv * (hd / 32) * 18);
        const size_t sbytes = (kv_fmt == 1) ? (rows_kv * 2) : 0;
        void *d_kc = nullptr, *d_vc = nullptr;
        uint16_t *d_ks = nullptr, *d_vs = nullptr;
        int* d_pos = nullptr;
        float *d_q = nullptr, *d_k = nullptr, *d_v = nullptr, *d_o = nullptr;
        check_cu(cudaMalloc(&d_kc, vbytes), "q kc");
        check_cu(cudaMalloc(&d_vc, vbytes), "q vc");
        if (sbytes) { check_cu(cudaMalloc(&d_ks, sbytes), "q ks"); check_cu(cudaMalloc(&d_vs, sbytes), "q vs"); }
        check_cu(cudaMalloc(&d_pos, 4), "q pos");
        check_cu(cudaMalloc(&d_q, h_q0.size() * 4), "q q");
        check_cu(cudaMalloc(&d_k, h_k0.size() * 4), "q k");
        check_cu(cudaMalloc(&d_v, h_v0.size() * 4), "q v");
        check_cu(cudaMalloc(&d_o, out_ref.size() * 4), "q o");
        check_cu(cudaMemcpy(d_q, h_q0.data(), h_q0.size() * 4, cudaMemcpyHostToDevice), "q q H2D");
        check_cu(cudaMemcpy(d_k, h_k0.data(), h_k0.size() * 4, cudaMemcpyHostToDevice), "q k H2D");
        check_cu(cudaMemcpy(d_v, h_v0.data(), h_v0.size() * 4, cudaMemcpyHostToDevice), "q v H2D");

        int pos0 = 0;
        check_cu(cudaMemcpy(d_pos, &pos0, 4, cudaMemcpyHostToDevice), "q pos0");
        strata::v2::v2_gqa_attn_step_test(d_q, d_k, d_v, d_qn, d_kn, d_kc, d_vc, d_ks, d_vs, d_o,
                                          d_pos, n_pf, max_ctx, nh, nkv, hd, hd, theta, eps, scale, softcap, sw, kv_fmt,
                                          true, true, 0);
        for (int s = 0; s < n_dec; ++s) {
            const int p = n_pf + s;
            check_cu(cudaMemcpy(d_pos, &p, 4, cudaMemcpyHostToDevice), "q posd");
            strata::v2::v2_gqa_attn_step_test(d_q + static_cast<size_t>(p) * nh * hd,
                                              d_k + static_cast<size_t>(p) * nkv * hd,
                                              d_v + static_cast<size_t>(p) * nkv * hd,
                                              d_qn, d_kn, d_kc, d_vc, d_ks, d_vs,
                                              d_o + static_cast<size_t>(p) * nh * hd,
                                              d_pos, 1, max_ctx, nh, nkv, hd, hd, theta, eps, scale, softcap, sw, kv_fmt,
                                              true, true, 0);
        }
        if (!check_cu(cudaDeviceSynchronize(), "q sync")) return false;
        std::vector<float> out_got(out_ref.size());
        check_cu(cudaMemcpy(out_got.data(), d_o, out_got.size() * 4, cudaMemcpyDeviceToHost), "q D2H");
        const float max_d = max_abs_diff(out_ref, out_got);
        const bool ok_f = (max_d < tols[fi]);
        std::printf("[Test Q v2_gqa_kv=%-4s] max_abs_diff=%.4e (tol=%.1e) %s\n", fnames[fi], max_d, tols[fi], ok_f ? "OK" : "FAIL");
        all_ok = all_ok && ok_f;

        cudaFree(d_kc); cudaFree(d_vc);
        if (d_ks) cudaFree(d_ks);
        if (d_vs) cudaFree(d_vs);
        cudaFree(d_pos); cudaFree(d_q); cudaFree(d_k); cudaFree(d_v); cudaFree(d_o);
    }
    cudaFree(d_qn); cudaFree(d_kn);
    return all_ok;
}

static bool test_v2_moe_router_and_slabs_parity() {
    bool all_ok = true;

    // 1. Router parity: softmax (E=8, top_k=2) and grouped sigmoid+bias (E=16, top_k=4, 4 groups -> 2)
    auto cpu_route = [](const std::vector<float>& logits, const std::vector<float>& bias,
                        int N, int E, int top_k, int rtype, int norm_w, float w_scale,
                        int n_group, int topk_group,
                        std::vector<int32_t>& ids, std::vector<float>& wts) {
        ids.assign(static_cast<size_t>(N) * top_k, 0);
        wts.assign(static_cast<size_t>(N) * top_k, 0.0f);
        for (int t = 0; t < N; ++t) {
            const float* lg = logits.data() + static_cast<size_t>(t) * E;
            std::vector<float> pr(E), sel(E);
            if (rtype == 1) {
                for (int e = 0; e < E; ++e) pr[e] = 1.0f / (1.0f + std::exp(-lg[e]));
            } else {
                float mx = -1e30f;
                for (int e = 0; e < E; ++e) mx = std::max(mx, lg[e]);
                float sum = 0.0f;
                for (int e = 0; e < E; ++e) { pr[e] = std::exp(lg[e] - mx); sum += pr[e]; }
                for (int e = 0; e < E; ++e) pr[e] /= sum;
            }
            for (int e = 0; e < E; ++e) sel[e] = bias.empty() ? pr[e] : (pr[e] + bias[e]);
            if (n_group > 1 && topk_group > 0 && topk_group < n_group) {
                const int epg = E / n_group;
                std::vector<float> gs(n_group);
                for (int g = 0; g < n_group; ++g) {
                    float t1 = -1e30f, t2 = -1e30f;
                    for (int j = 0; j < epg; ++j) {
                        const float v = sel[g * epg + j];
                        if (v > t1) { t2 = t1; t1 = v; }
                        else if (v > t2) t2 = v;
                    }
                    gs[g] = (rtype == 1 && epg > 1) ? (t1 + t2) : t1;
                }
                std::vector<bool> keep(n_group, false);
                for (int k = 0; k < topk_group; ++k) {
                    float bv = -1e30f; int bi = 0;
                    for (int g = 0; g < n_group; ++g) if (!keep[g] && gs[g] > bv) { bv = gs[g]; bi = g; }
                    keep[bi] = true;
                }
                for (int g = 0; g < n_group; ++g)
                    if (!keep[g]) for (int j = 0; j < epg; ++j) sel[g * epg + j] = -1e30f;
            }
            float wsum = 0.0f;
            for (int k = 0; k < top_k; ++k) {
                float bv = -1e30f; int bi = 0;
                for (int e = 0; e < E; ++e) if (sel[e] > bv || (sel[e] == bv && e < bi)) { bv = sel[e]; bi = e; }
                ids[static_cast<size_t>(t) * top_k + k] = bi;
                wts[static_cast<size_t>(t) * top_k + k] = pr[bi];
                wsum += pr[bi];
                sel[bi] = -1e30f;
            }
            const float norm = norm_w ? (1.0f / std::max(wsum, 6.103515625e-5f)) : 1.0f;
            for (int k = 0; k < top_k; ++k) wts[static_cast<size_t>(t) * top_k + k] *= norm * (w_scale > 0.0f ? w_scale : 1.0f);
        }
    };

    for (int mode = 0; mode < 3; ++mode) {
        // mode 0: plain softmax; mode 1: DeepSeek-V3 sigmoid+bias+grouped (top-2 sum); mode 2: DeepSeek-V2 softmax+grouped (max)
        const int rtype = (mode == 1) ? 1 : 0;
        const int N = 4, E = (mode == 0) ? 8 : 16, top_k = (mode == 0) ? 2 : 4;
        const int n_group = (mode == 0) ? 0 : 4, topk_group = (mode == 0) ? 0 : 2;
        const float w_scale = (mode == 1) ? 2.5f : 1.0f;
        std::vector<float> h_lg(static_cast<size_t>(N) * E), h_b(mode == 1 ? E : 0);
        for (auto& v : h_lg) v = randf(2.0f);
        for (auto& v : h_b) v = randf(0.2f);
        std::vector<int32_t> ref_ids, got_ids(static_cast<size_t>(N) * top_k);
        std::vector<float> ref_wts, got_wts(static_cast<size_t>(N) * top_k);
        cpu_route(h_lg, h_b, N, E, top_k, rtype, 1, w_scale, n_group, topk_group, ref_ids, ref_wts);

        float *d_lg = nullptr, *d_b = nullptr, *d_wts = nullptr;
        int32_t* d_ids = nullptr;
        check_cu(cudaMalloc(&d_lg, h_lg.size() * 4), "r lg");
        check_cu(cudaMemcpy(d_lg, h_lg.data(), h_lg.size() * 4, cudaMemcpyHostToDevice), "r lg H2D");
        if (!h_b.empty()) {
            check_cu(cudaMalloc(&d_b, h_b.size() * 4), "r b");
            check_cu(cudaMemcpy(d_b, h_b.data(), h_b.size() * 4, cudaMemcpyHostToDevice), "r b H2D");
        }
        check_cu(cudaMalloc(&d_ids, got_ids.size() * 4), "r ids");
        check_cu(cudaMalloc(&d_wts, got_wts.size() * 4), "r wts");
        odce8_v2_moe_router(d_lg, d_b, N, E, top_k, rtype, 1, w_scale, n_group, topk_group, d_ids, d_wts, 0);
        if (!check_cu(cudaDeviceSynchronize(), "r sync")) return false;
        check_cu(cudaMemcpy(got_ids.data(), d_ids, got_ids.size() * 4, cudaMemcpyDeviceToHost), "r ids D2H");
        check_cu(cudaMemcpy(got_wts.data(), d_wts, got_wts.size() * 4, cudaMemcpyDeviceToHost), "r wts D2H");
        bool id_ok = (got_ids == ref_ids);
        float wd = max_abs_diff(ref_wts, got_wts);
        bool ok_m = id_ok && (wd < 1e-5f);
        const char* mname = (mode == 0) ? "softmax" : (mode == 1 ? "sigmoid" : "sm_grp");
        std::printf("[Test R moe_router_%-7s] ids=%s w_max_diff=%.2e %s\n",
                    mname, id_ok ? "EXACT" : "DIFF", wd, ok_m ? "OK" : "FAIL");
        all_ok = all_ok && ok_m;
        cudaFree(d_lg); if (d_b) cudaFree(d_b); cudaFree(d_ids); cudaFree(d_wts);
    }

    // 2. Mixed-codec MoE slab pipeline (E=4: S4_K, E8P12, QTIP25, QTIP30 in one layer!)
    if (!dense_odce8_init(0)) return false;
    auto fill_random_sb = [](int code, std::vector<uint8_t>& buf, int rows, int nsb) {
        const size_t sbb = static_cast<size_t>(sb_bytes(code));
        for (auto& b : buf) b = static_cast<uint8_t>(xorshift32() & 0xFFu);
        for (int r = 0; r < rows; ++r) {
            for (int sb = 0; sb < nsb; ++sb) {
                uint8_t* blk = buf.data() + (static_cast<size_t>(r) * nsb + sb) * sbb;
                const uint16_t dh = strata::q4lite::q4_f32_to_fp16(code == 8 ? 0.004f : 0.02f);
                std::memcpy(blk, &dh, 2);
                blk[2] = 180; blk[3] = 210; blk[4] = 240; blk[5] = 255;
            }
        }
    };
    const int H = 256, moe_I = 256, E = 4, top_k = 2;
    const int codes[4] = {4, 11, 12, 13};
    std::vector<uint8_t> slab;
    std::vector<V2ExpertDesc> h_descs(E);
    uint32_t mask = 0;
    for (int e = 0; e < E; ++e) {
        const int c = codes[e];
        const size_t gu_bytes = static_cast<size_t>(2 * moe_I) * (H / 256) * sb_bytes(c);
        const size_t dn_bytes = static_cast<size_t>(H) * (moe_I / 256) * sb_bytes(c);
        std::vector<uint8_t> gu(gu_bytes), dn(dn_bytes);
        fill_random_sb(c, gu, 2 * moe_I, H / 256);
        fill_random_sb(c, dn, H, moe_I / 256);
        auto& d = h_descs[e];
        d.gu_off = slab.size();
        slab.insert(slab.end(), gu.begin(), gu.end());
        d.dn_off = slab.size();
        slab.insert(slab.end(), dn.begin(), dn.end());
        d.gu_code = static_cast<uint8_t>(c);
        d.dn_code = static_cast<uint8_t>(c);
        d.pad[0] = d.pad[1] = d.pad[2] = 0;
        mask |= v2_code_bit(c);
    }

    std::vector<int8_t> h_sh(H), h_si(moe_I);
    for (auto& v : h_sh) v = (randf(1.0f) >= 0.0f) ? 1 : -1;
    for (auto& v : h_si) v = (randf(1.0f) >= 0.0f) ? 1 : -1;

    uint8_t* d_slab = nullptr;
    V2ExpertDesc* d_descs = nullptr;
    int8_t *d_sh = nullptr, *d_si = nullptr;
    check_cu(cudaMalloc(&d_slab, slab.size()), "rs slab");
    check_cu(cudaMemcpy(d_slab, slab.data(), slab.size(), cudaMemcpyHostToDevice), "rs slab H2D");
    check_cu(cudaMalloc(&d_descs, h_descs.size() * sizeof(V2ExpertDesc)), "rs desc");
    check_cu(cudaMemcpy(d_descs, h_descs.data(), h_descs.size() * sizeof(V2ExpertDesc), cudaMemcpyHostToDevice), "rs desc H2D");
    check_cu(cudaMalloc(&d_sh, H), "rs sh"); check_cu(cudaMemcpy(d_sh, h_sh.data(), H, cudaMemcpyHostToDevice), "rs sh H2D");
    check_cu(cudaMalloc(&d_si, moe_I), "rs si"); check_cu(cudaMemcpy(d_si, h_si.data(), moe_I, cudaMemcpyHostToDevice), "rs si H2D");

    for (int N : {1, 3}) {
        std::vector<float> h_x(static_cast<size_t>(N) * H);
        for (auto& v : h_x) v = randf(0.8f);
        std::vector<int32_t> h_ids(static_cast<size_t>(N) * top_k);
        std::vector<float> h_wts(static_cast<size_t>(N) * top_k);
        for (int t = 0; t < N; ++t) {
            h_ids[t * top_k + 0] = (t * 2) % E;
            h_ids[t * top_k + 1] = (t * 2 + 1) % E;
            h_wts[t * top_k + 0] = 0.65f;
            h_wts[t * top_k + 1] = 0.35f;
        }

        // Exact CPU float32 reference
        std::vector<float> h_xr(h_x.size());
        odce8_rht_b256_cpu(h_x.data(), h_sh.data(), h_xr.data(), N, H, 0);
        std::vector<float> h_ref(static_cast<size_t>(N) * H, 0.0f);
        for (int t = 0; t < N; ++t) {
            std::vector<float> sum_rot(H, 0.0f);
            for (int k = 0; k < top_k; ++k) {
                const int eid = h_ids[t * top_k + k];
                const float w = h_wts[t * top_k + k];
                const auto& d = h_descs[eid];
                std::vector<float> gu(2 * moe_I), g(moe_I), u(moe_I), a(moe_I), ar(moe_I), dn(H);
                odce8_dense_cpu_ref(slab.data() + d.gu_off, d.gu_code, 2 * moe_I, H, h_xr.data() + t * H, 1, gu.data());
                odce8_rht_b256_cpu(gu.data(), h_si.data(), g.data(), 1, moe_I, 1);
                odce8_rht_b256_cpu(gu.data() + moe_I, h_si.data(), u.data(), 1, moe_I, 1);
                for (int i = 0; i < moe_I; ++i) a[i] = (g[i] / (1.0f + std::exp(-g[i]))) * u[i];
                odce8_rht_b256_cpu(a.data(), h_si.data(), ar.data(), 1, moe_I, 0);
                odce8_dense_cpu_ref(slab.data() + d.dn_off, d.dn_code, H, moe_I, ar.data(), 1, dn.data());
                for (int i = 0; i < H; ++i) sum_rot[i] += w * dn[i];
            }
            odce8_rht_b256_cpu(sum_rot.data(), h_sh.data(), h_ref.data() + t * H, 1, H, 1);
        }

        float *d_x = nullptr, *d_gu = nullptr, *d_dn = nullptr, *d_out = nullptr, *d_wts = nullptr;
        int32_t* d_ids = nullptr;
        strata::ling32::gpu::Q8Blk *d_xq = nullptr, *d_aq = nullptr;
        const int M_pairs = N * top_k;
        check_cu(cudaMalloc(&d_x, h_x.size() * 4), "rs x"); check_cu(cudaMemcpy(d_x, h_x.data(), h_x.size() * 4, cudaMemcpyHostToDevice), "rs x H2D");
        check_cu(cudaMalloc(&d_ids, h_ids.size() * 4), "rs ids"); check_cu(cudaMemcpy(d_ids, h_ids.data(), h_ids.size() * 4, cudaMemcpyHostToDevice), "rs ids H2D");
        check_cu(cudaMalloc(&d_wts, h_wts.size() * 4), "rs wts"); check_cu(cudaMemcpy(d_wts, h_wts.data(), h_wts.size() * 4, cudaMemcpyHostToDevice), "rs wts H2D");
        check_cu(cudaMalloc(&d_xq, static_cast<size_t>(N) * (H / 64) * sizeof(strata::ling32::gpu::Q8Blk)), "rs xq");
        check_cu(cudaMalloc(&d_gu, static_cast<size_t>(M_pairs) * 2 * moe_I * 4), "rs gu");
        check_cu(cudaMalloc(&d_aq, static_cast<size_t>(M_pairs) * (moe_I / 64) * sizeof(strata::ling32::gpu::Q8Blk)), "rs aq");
        check_cu(cudaMalloc(&d_dn, static_cast<size_t>(M_pairs) * H * 4), "rs dn");
        check_cu(cudaMalloc(&d_out, h_ref.size() * 4), "rs out");

        odce8_rht_b256_q8(d_x, d_sh, d_xq, N, H, 0);
        odce8_v2_moe_gu_q8(d_slab, d_descs, mask, d_ids, d_xq, N, top_k, H, moe_I, d_gu, 0);
        odce8_v2_moe_act_rht_q8(d_gu, d_si, d_aq, M_pairs, moe_I, 0, 0);
        odce8_v2_moe_dn_q8(d_slab, d_descs, mask, d_ids, d_aq, N, top_k, H, moe_I, d_dn, 0);
        odce8_v2_moe_merge_inv_rht(d_dn, d_wts, d_sh, d_out, N, top_k, H, 0);
        if (!check_cu(cudaDeviceSynchronize(), "rs sync")) return false;

        std::vector<float> h_got(h_ref.size());
        check_cu(cudaMemcpy(h_got.data(), d_out, h_got.size() * 4, cudaMemcpyDeviceToHost), "rs D2H");
        double num = 0.0, den = 0.0;
        for (size_t i = 0; i < h_ref.size(); ++i) {
            const double d = double(h_got[i]) - double(h_ref[i]);
            num += d * d;
            den += double(h_ref[i]) * double(h_ref[i]);
        }
        const double rel = std::sqrt(num / std::max(1e-18, den));
        const bool ok_n = (rel < 5e-2);
        std::printf("[Test R moe_mixed_slab N=%d] rel_l2=%.4f %s\n", N, rel, ok_n ? "OK" : "FAIL");
        all_ok = all_ok && ok_n;
        cudaFree(d_x); cudaFree(d_ids); cudaFree(d_wts); cudaFree(d_xq);
        cudaFree(d_gu); cudaFree(d_aq); cudaFree(d_dn); cudaFree(d_out);
    }
    cudaFree(d_slab); cudaFree(d_descs); cudaFree(d_sh); cudaFree(d_si);
    return all_ok;
}

static bool test_v2_mla_attn_parity() {
    const int nh = 4, R = 256, P = 64, nope = 64, v_dim = 64, max_ctx = 16;
    const int n_pf = 5, n_dec = 3, n_tot = n_pf + n_dec;
    const int D_tot = R + P;
    const double theta = 10000.0;
    const float eps = 1e-6f;
    const float mla_scale = 1.0f / std::sqrt(static_cast<float>(nope + P));

    std::vector<float> h_q0(static_cast<size_t>(n_tot) * nh * (nope + P));
    std::vector<float> h_kva(static_cast<size_t>(n_tot) * D_tot);
    std::vector<float> h_norm(R);
    std::vector<uint16_t> h_kb(static_cast<size_t>(nh) * R * nope);
    std::vector<uint16_t> h_vb(static_cast<size_t>(nh) * v_dim * R);
    std::vector<float> h_kbf(h_kb.size()), h_vbf(h_vb.size());
    for (auto& x : h_q0) x = randf(0.8f);
    for (auto& x : h_kva) x = randf(0.8f);
    for (auto& x : h_norm) x = 0.8f + randf(0.4f);
    for (size_t i = 0; i < h_kb.size(); ++i) {
        const float v = randf(0.15f);
        h_kb[i] = strata::q4lite::q4_f32_to_fp16(v);
        h_kbf[i] = strata::q4lite::q4_fp16_to_f32(h_kb[i]);
    }
    for (size_t i = 0; i < h_vb.size(); ++i) {
        const float v = randf(0.15f);
        h_vb[i] = strata::q4lite::q4_f32_to_fp16(v);
        h_vbf[i] = strata::q4lite::q4_fp16_to_f32(h_vb[i]);
    }

    // Exact uncompressed CPU reference (c_kv -> W_kb @ c_kv = k_nope, W_vb @ c_kv = v, interleaved RoPE)
    auto rope_norm = [&](float* p, int pos) {
        for (int j = 0; j < P / 2; ++j) {
            const double inv_f = 1.0 / std::pow(theta, double(2 * j) / double(P));
            const float ang = static_cast<float>(double(pos) * inv_f);
            const float c = std::cos(ang), s = std::sin(ang);
            const float x0 = p[2 * j], x1 = p[2 * j + 1];
            p[2 * j] = x0 * c - x1 * s;
            p[2 * j + 1] = x1 * c + x0 * s;
        }
    };
    auto q_ref = h_q0;
    std::vector<float> c_kv_ref(static_cast<size_t>(n_tot) * R);
    std::vector<float> k_pe_ref(static_cast<size_t>(n_tot) * P);
    for (int t = 0; t < n_tot; ++t) {
        for (int h = 0; h < nh; ++h) {
            rope_norm(q_ref.data() + (static_cast<size_t>(t) * nh + h) * (nope + P) + nope, t);
        }
        const float* src = h_kva.data() + static_cast<size_t>(t) * D_tot;
        double ss = 0.0;
        for (int r = 0; r < R; ++r) ss += double(src[r]) * double(src[r]);
        const float inv = 1.0f / std::sqrt(static_cast<float>(ss / R) + eps);
        for (int r = 0; r < R; ++r) c_kv_ref[static_cast<size_t>(t) * R + r] = src[r] * inv * h_norm[r];
        for (int p = 0; p < P; ++p) k_pe_ref[static_cast<size_t>(t) * P + p] = src[R + p];
        rope_norm(k_pe_ref.data() + static_cast<size_t>(t) * P, t);
    }

    std::vector<float> out_ref(static_cast<size_t>(n_tot) * nh * v_dim, 0.0f);
    for (int t = 0; t < n_tot; ++t) {
        for (int h = 0; h < nh; ++h) {
            const float* qn = q_ref.data() + (static_cast<size_t>(t) * nh + h) * (nope + P);
            const float* qp = qn + nope;
            std::vector<float> sc(t + 1);
            float mx = -1e30f;
            for (int kt = 0; kt <= t; ++kt) {
                const float* ck = c_kv_ref.data() + static_cast<size_t>(kt) * R;
                const float* kp = k_pe_ref.data() + static_cast<size_t>(kt) * P;
                float dot = 0.0f;
                for (int d = 0; d < nope; ++d) {
                    float kn = 0.0f;
                    for (int r = 0; r < R; ++r) kn += h_kbf[(static_cast<size_t>(h) * R + r) * nope + d] * ck[r];
                    dot += qn[d] * kn;
                }
                for (int p = 0; p < P; ++p) dot += qp[p] * kp[p];
                sc[kt] = dot * mla_scale;
                mx = std::max(mx, sc[kt]);
            }
            float sum = 0.0f;
            for (auto& s : sc) { s = std::exp(s - mx); sum += s; }
            float* op = out_ref.data() + (static_cast<size_t>(t) * nh + h) * v_dim;
            for (int kt = 0; kt <= t; ++kt) {
                const float w = sc[kt] / sum;
                const float* ck = c_kv_ref.data() + static_cast<size_t>(kt) * R;
                for (int v = 0; v < v_dim; ++v) {
                    float vv = 0.0f;
                    for (int r = 0; r < R; ++r) vv += h_vbf[(static_cast<size_t>(h) * v_dim + v) * R + r] * ck[r];
                    op[v] += w * vv;
                }
            }
        }
    }

    float *d_norm = nullptr;
    uint16_t *d_kb = nullptr, *d_vb = nullptr;
    check_cu(cudaMalloc(&d_norm, R * 4), "s norm"); check_cu(cudaMemcpy(d_norm, h_norm.data(), R * 4, cudaMemcpyHostToDevice), "s norm H2D");
    check_cu(cudaMalloc(&d_kb, h_kb.size() * 2), "s kb"); check_cu(cudaMemcpy(d_kb, h_kb.data(), h_kb.size() * 2, cudaMemcpyHostToDevice), "s kb H2D");
    check_cu(cudaMalloc(&d_vb, h_vb.size() * 2), "s vb"); check_cu(cudaMemcpy(d_vb, h_vb.data(), h_vb.size() * 2, cudaMemcpyHostToDevice), "s vb H2D");

    const int fmts[] = {0, 1, 4};
    const char* fnames[] = {"fp16", "int8", "q4_0"};
    const float tols[] = {5e-3f, 5e-2f, 3e-1f};
    bool all_ok = true;

    for (int fi = 0; fi < 3; ++fi) {
        const int kv_fmt = fmts[fi];
        const size_t cbytes = (kv_fmt == 0) ? (static_cast<size_t>(max_ctx) * D_tot * 2)
                            : (kv_fmt == 1) ? (static_cast<size_t>(max_ctx) * D_tot)
                                            : (static_cast<size_t>(max_ctx) * (D_tot / 32) * 18);
        const size_t sbytes = (kv_fmt == 1) ? (static_cast<size_t>(max_ctx) * 2 * 2) : 0;
        void* d_cache = nullptr; uint16_t* d_sc = nullptr;
        int* d_pos = nullptr;
        float *d_q = nullptr, *d_kva = nullptr, *d_qa = nullptr, *d_ol = nullptr, *d_o = nullptr;
        check_cu(cudaMalloc(&d_cache, cbytes), "s cache");
        if (sbytes) check_cu(cudaMalloc(&d_sc, sbytes), "s sc");
        check_cu(cudaMalloc(&d_pos, 4), "s pos");
        check_cu(cudaMalloc(&d_q, h_q0.size() * 4), "s q"); check_cu(cudaMemcpy(d_q, h_q0.data(), h_q0.size() * 4, cudaMemcpyHostToDevice), "s q H2D");
        check_cu(cudaMalloc(&d_kva, h_kva.size() * 4), "s kva"); check_cu(cudaMemcpy(d_kva, h_kva.data(), h_kva.size() * 4, cudaMemcpyHostToDevice), "s kva H2D");
        check_cu(cudaMalloc(&d_qa, static_cast<size_t>(n_tot) * nh * R * 4), "s qa");
        check_cu(cudaMalloc(&d_ol, static_cast<size_t>(n_tot) * nh * R * 4), "s ol");
        check_cu(cudaMalloc(&d_o, out_ref.size() * 4), "s o");

        int pos0 = 0;
        check_cu(cudaMemcpy(d_pos, &pos0, 4, cudaMemcpyHostToDevice), "s pos0");
        strata::v2::v2_mla_attn_step_test(d_q, d_kva, d_norm, d_kb, d_vb, d_cache, d_sc, d_qa, d_ol, d_o,
                                          d_pos, n_pf, max_ctx, nh, R, P, nope, v_dim, theta, eps, mla_scale, kv_fmt, 0);
        for (int s = 0; s < n_dec; ++s) {
            const int p = n_pf + s;
            check_cu(cudaMemcpy(d_pos, &p, 4, cudaMemcpyHostToDevice), "s posd");
            strata::v2::v2_mla_attn_step_test(
                d_q + static_cast<size_t>(p) * nh * (nope + P),
                d_kva + static_cast<size_t>(p) * D_tot,
                d_norm, d_kb, d_vb, d_cache, d_sc,
                d_qa + static_cast<size_t>(p) * nh * R,
                d_ol + static_cast<size_t>(p) * nh * R,
                d_o + static_cast<size_t>(p) * nh * v_dim,
                d_pos, 1, max_ctx, nh, R, P, nope, v_dim, theta, eps, mla_scale, kv_fmt, 0);
        }
        if (!check_cu(cudaDeviceSynchronize(), "s sync")) return false;
        std::vector<float> out_got(out_ref.size());
        check_cu(cudaMemcpy(out_got.data(), d_o, out_got.size() * 4, cudaMemcpyDeviceToHost), "s D2H");
        const float max_d = max_abs_diff(out_ref, out_got);
        const bool ok_f = (max_d < tols[fi]);
        std::printf("[Test S v2_mla_kv=%-4s] max_abs_diff=%.4e (tol=%.1e) %s\n", fnames[fi], max_d, tols[fi], ok_f ? "OK" : "FAIL");
        all_ok = all_ok && ok_f;
        cudaFree(d_cache); if (d_sc) cudaFree(d_sc);
        cudaFree(d_pos); cudaFree(d_q); cudaFree(d_kva); cudaFree(d_qa); cudaFree(d_ol); cudaFree(d_o);
    }
    cudaFree(d_norm); cudaFree(d_kb); cudaFree(d_vb);
    return all_ok;
}

static bool test_ple_q4_0_dequant_parity() {
    bool all_ok = true;
    const int dims[2] = {128, 160};
    for (int di = 0; di < 2; ++di) {
        const int hd = dims[di];
        const int nblk = hd / 32;
        const int rb = nblk * 18;
        const int64_t rows = 64;
        std::vector<uint8_t> h_raw(static_cast<size_t>(rows) * rb, 0);
        for (int64_t r = 0; r < rows; ++r) {
            for (int b = 0; b < nblk; ++b) {
                uint8_t* bp = h_raw.data() + r * rb + b * 18;
                uint16_t dh = 0;
                if (r == 0) {
                    // Out-of-range +0.0f sentinel row: scale +0.0f, nibble 8 -> (8 - 8) * +0.0f = +0.0f
                    dh = 0x0000u;
                    std::memset(bp, 0, 2);
                    std::memset(bp + 2, 0x88, 16);
                    continue;
                } else if (r == 1) {
                    dh = 0x0001u;   // smallest positive fp16 subnormal
                } else if (r == 2) {
                    dh = 0xBC00u;   // -1.0f
                } else {
                    dh = static_cast<uint16_t>(xorshift32() & 0xFFFFu);
                    if (((dh >> 10) & 0x1Fu) == 0x1Fu) dh &= static_cast<uint16_t>(~0x0400u);   // finite fp16 only
                }
                bp[0] = static_cast<uint8_t>(dh & 0xFFu);
                bp[1] = static_cast<uint8_t>(dh >> 8);
                for (int j = 0; j < 16; ++j) bp[2 + j] = static_cast<uint8_t>(xorshift32() & 0xFFu);
            }
        }
        std::vector<float> h_ref(static_cast<size_t>(rows) * hd, 0.0f);
        for (int64_t r = 0; r < rows; ++r) {
            for (int b = 0; b < nblk; ++b) {
                strata::dequantize_q4_0(h_raw.data() + r * rb + b * 18, h_ref.data() + r * hd + b * 32);
            }
        }
        uint8_t* d_raw = nullptr;
        float* d_out = nullptr;
        check_cu(cudaMalloc(&d_raw, h_raw.size()), "ple q4 raw malloc");
        check_cu(cudaMalloc(&d_out, h_ref.size() * sizeof(float)), "ple q4 out malloc");
        check_cu(cudaMemcpy(d_raw, h_raw.data(), h_raw.size(), cudaMemcpyHostToDevice), "ple q4 raw H2D");
        ple_q4_0_dequant(d_raw, rows, hd, rb, d_out, 0);
        if (!check_cu(cudaDeviceSynchronize(), "ple q4 sync")) return false;
        std::vector<float> h_got(h_ref.size(), 0.0f);
        check_cu(cudaMemcpy(h_got.data(), d_out, h_got.size() * sizeof(float), cudaMemcpyDeviceToHost), "ple q4 out D2H");
        int bit_mismatches = 0;
        int neg_zero_hits = 0;
        for (size_t i = 0; i < h_ref.size(); ++i) {
            uint32_t br = 0, bg = 0;
            std::memcpy(&br, &h_ref[i], 4);
            std::memcpy(&bg, &h_got[i], 4);
            if (br != bg) ++bit_mismatches;
            if (i < static_cast<size_t>(hd) && bg != 0x00000000u) ++neg_zero_hits;
        }
        const bool ok_d = (bit_mismatches == 0 && neg_zero_hits == 0);
        std::printf("[Test T ple_q4_0_dequant hd=%3d rb=%2d] bit_mismatch=%d sentinel_bad=%d %s\n",
                    hd, rb, bit_mismatches, neg_zero_hits, ok_d ? "OK" : "FAIL");
        all_ok = all_ok && ok_d;
        cudaFree(d_raw);
        cudaFree(d_out);
    }
    return all_ok;
}

static bool test_v2_dense_wmma_parity() {
    if (!strata::q4lite::gpu::dense_odce8_init(0)) return false;
    const int codes[] = {4, 8, 11, 12, 13};
    const char* names[] = {"S4_K", "S8_K", "E8P12", "QTIP25", "QTIP30"};
    const int M = 256, K = 512;
    const int nsb = K / 256;
    const int k_q8 = K / 64;
    const bool has_wmma = strata::q4lite::gpu::odce8_dense_wmma_available(0);
    bool all_ok = true;

    for (int N : {64, 192}) {
        std::vector<float> h_x(static_cast<size_t>(N) * K);
        for (auto& v : h_x) v = randf(1.0f);
        float* d_x = nullptr;
        Q8Blk* d_xq8 = nullptr;
        check_cu(cudaMalloc(&d_x, h_x.size() * sizeof(float)), "tu x");
        check_cu(cudaMalloc(&d_xq8, static_cast<size_t>(N) * k_q8 * sizeof(Q8Blk)), "tu xq8");
        check_cu(cudaMemcpy(d_x, h_x.data(), h_x.size() * sizeof(float), cudaMemcpyHostToDevice), "tu h2d x");
        strata::q4lite::gpu::quant_q8(d_x, d_xq8, N, K, false, 0);

        for (int ci = 0; ci < 5; ++ci) {
            const int code = codes[ci];
            const size_t sbb = static_cast<size_t>(sb_bytes(code));
            std::vector<uint8_t> h_w(static_cast<size_t>(M) * nsb * sbb);
            const uint16_t dh = strata::q4lite::q4_f32_to_fp16(0.02f);
            for (size_t b = 0; b < static_cast<size_t>(M) * nsb; ++b) {
                uint8_t* blk = h_w.data() + b * sbb;
                std::memcpy(blk, &dh, 2);
                blk[2] = 170; blk[3] = 210; blk[4] = 195; blk[5] = 240;
                for (size_t j = 6; j < sbb; ++j) blk[j] = static_cast<uint8_t>((xorshift32() >> 8) & 0xFFu);
            }
            std::vector<float> h_ref(static_cast<size_t>(N) * M, 0.0f);
            strata::q4lite::gpu::odce8_dense_cpu_ref(h_w.data(), code, M, K, h_x.data(), N, h_ref.data());

            uint8_t* d_w = nullptr;
            float* d_o0 = nullptr;
            float* d_o1 = nullptr;
            check_cu(cudaMalloc(&d_w, h_w.size()), "tu w");
            check_cu(cudaMalloc(&d_o0, h_ref.size() * sizeof(float)), "tu o0");
            check_cu(cudaMalloc(&d_o1, h_ref.size() * sizeof(float)), "tu o1");
            check_cu(cudaMemcpy(d_w, h_w.data(), h_w.size(), cudaMemcpyHostToDevice), "tu h2d w");

            strata::q4lite::gpu::odce8_dense_set_wmma_override(0);
            strata::q4lite::gpu::odce8_dense_gemv_q8(d_w, code, M, K, d_xq8, N, d_o0, M, false, 0);
            strata::q4lite::gpu::odce8_dense_set_wmma_override(1);
            strata::q4lite::gpu::odce8_dense_gemv_q8(d_w, code, M, K, d_xq8, N, d_o1, M, false, 0);
            strata::q4lite::gpu::odce8_dense_set_wmma_override(-1);
            if (!check_cu(cudaDeviceSynchronize(), "tu sync")) return false;

            std::vector<float> h_o0(h_ref.size()), h_o1(h_ref.size());
            check_cu(cudaMemcpy(h_o0.data(), d_o0, h_o0.size() * sizeof(float), cudaMemcpyDeviceToHost), "tu d2h o0");
            check_cu(cudaMemcpy(h_o1.data(), d_o1, h_o1.size() * sizeof(float), cudaMemcpyDeviceToHost), "tu d2h o1");

            double nr = 0.0, e0 = 0.0, e1 = 0.0, max_01 = 0.0;
            for (size_t i = 0; i < h_ref.size(); ++i) {
                const double r = h_ref[i], a = h_o0[i], b = h_o1[i];
                nr += r * r;
                e0 += (a - r) * (a - r);
                e1 += (b - r) * (b - r);
                max_01 = std::max(max_01, std::fabs(a - b));
            }
            const double rel0 = std::sqrt(e0 / std::max(1e-30, nr));
            const double rel1 = std::sqrt(e1 / std::max(1e-30, nr));
            const bool ok_c = rel0 < 0.01 && rel1 < 0.01 && max_01 < 1e-3;
            std::printf("[Test U v2_dense_%-6s N=%3d wmma=%d] rel_dp4a=%.4f rel_wmma=%.4f max_diff=%.2e %s\n",
                        names[ci], N, has_wmma ? 1 : 0, rel0, rel1, max_01, ok_c ? "OK" : "FAIL");
            all_ok = all_ok && ok_c;
            cudaFree(d_w); cudaFree(d_o0); cudaFree(d_o1);
        }
        cudaFree(d_x); cudaFree(d_xq8);
    }

    // Microbenchmark on Muse 1.5 FFN shape: [6656, 19968] x [512, 19968]^T
    const int BM = 6656, BK = 19968, BN = 512;
    const int b_nsb = BK / 256;
    const int b_kq8 = BK / 64;
    Q8Blk* d_bx = nullptr;
    float* d_bo = nullptr;
    cudaEvent_t ev0 = nullptr, ev1 = nullptr;
    bool ev0_ok = false, ev1_ok = false;
    bool bench_ok = check_cu(cudaMalloc(&d_bx, static_cast<size_t>(BN) * b_kq8 * sizeof(Q8Blk)), "tub x") &&
                    check_cu(cudaMalloc(&d_bo, static_cast<size_t>(BN) * BM * sizeof(float)), "tub o") &&
                    check_cu(cudaMemset(d_bx, 0x05, static_cast<size_t>(BN) * b_kq8 * sizeof(Q8Blk)), "tub memset x");
    if (bench_ok) {
        ev0_ok = check_cu(cudaEventCreate(&ev0), "tub ev0");
        ev1_ok = check_cu(cudaEventCreate(&ev1), "tub ev1");
        bench_ok = ev0_ok && ev1_ok;
    }
    if (bench_ok) {
        std::printf("\n=== Muse 1.5 Dense [6656 x 19968] Prefill N=512 (dp4a_tiled vs WMMA) ===\n");
        for (int ci = 0; ci < 5 && bench_ok; ++ci) {
            const int code = codes[ci];
            const size_t wbytes = static_cast<size_t>(BM) * b_nsb * sb_bytes(code);
            uint8_t* d_bw = nullptr;
            if (!check_cu(cudaMalloc(&d_bw, wbytes), "tub w") ||
                !check_cu(cudaMemset(d_bw, 0x11, wbytes), "tub memset w")) {
                bench_ok = false;
                if (d_bw) cudaFree(d_bw);
                break;
            }
            float ms[2] = {};
            for (int arm = 0; arm < 2 && bench_ok; ++arm) {
                strata::q4lite::gpu::odce8_dense_set_wmma_override(arm);
                strata::q4lite::gpu::odce8_dense_gemv_q8(d_bw, code, BM, BK, d_bx, BN, d_bo, BM, false, 0);
                if (!check_cu(cudaDeviceSynchronize(), "tub warmup sync") ||
                    !check_cu(cudaEventRecord(ev0, 0), "tub ev0 rec")) {
                    bench_ok = false;
                    break;
                }
                for (int r = 0; r < 5; ++r) {
                    strata::q4lite::gpu::odce8_dense_gemv_q8(d_bw, code, BM, BK, d_bx, BN, d_bo, BM, false, 0);
                }
                if (!check_cu(cudaEventRecord(ev1, 0), "tub ev1 rec") ||
                    !check_cu(cudaEventSynchronize(ev1), "tub ev1 sync") ||
                    !check_cu(cudaEventElapsedTime(&ms[arm], ev0, ev1), "tub elapsed")) {
                    bench_ok = false;
                    break;
                }
                ms[arm] /= 5.0f;
            }
            strata::q4lite::gpu::odce8_dense_set_wmma_override(-1);
            if (bench_ok) {
                const double tflops1 = (2.0 * BM * BK * BN) / (ms[1] * 1e9);
                std::printf("  %-6s  dp4a_tiled=%6.2f ms | wmma=%6.2f ms (%5.2fx, %5.1f TFLOPS)\n",
                            names[ci], ms[0], ms[1], ms[0] / std::max(1e-6f, ms[1]), tflops1);
            }
            cudaFree(d_bw);
        }
    }
    strata::q4lite::gpu::odce8_dense_set_wmma_override(-1);
    if (ev0_ok) cudaEventDestroy(ev0);
    if (ev1_ok) cudaEventDestroy(ev1);
    if (d_bx) cudaFree(d_bx);
    if (d_bo) cudaFree(d_bo);
    all_ok = all_ok && bench_ok;
    return all_ok;
}

int main() {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    if (!check_cu(cudaSetDevice(0), "cudaSetDevice(0)")) return 1;
    if (!moe_init(0)) {
        std::fprintf(stderr, "moe_init(0) failed\n");
        return 1;
    }
    bool ok = true;
    ok = ok && test_decode_and_dot(9, "ODCE8_3B");
    ok = ok && test_decode_and_dot(10, "ODCE8_2B");
    ok = ok && test_rht_roundtrip(4, 2048);
    ok = ok && test_rht_roundtrip(4, 512);
    ok = ok && test_moe_act_and_merge();
    ok = ok && test_rht_q8_and_lut();
    ok = ok && test_odce8_3b_hot_cache_parity();
    ok = ok && test_s8k_to_s4k_roundtrip();
    ok = ok && test_odce8_3b_hot_cache_p5_parity();
    ok = ok && test_s8k_to_s6k_roundtrip();
    ok = ok && test_cpu_vs_gpu_parity(9, "ODCE8_3B");
    ok = ok && test_cpu_vs_gpu_parity(10, "ODCE8_2B");
    ok = ok && test_cpu_vs_gpu_parity(11, "E8P12");
    ok = ok && test_cpu_vs_gpu_parity(12, "QTIP-2.5");
    ok = ok && test_cpu_vs_gpu_parity(13, "QTIP-3.0");
    ok = ok && test_tiered_q4g64();
    ok = ok && test_rdna2_q8_tiled_parity(11, "E8P12");
    ok = ok && test_rdna2_q8_tiled_parity(12, "QTIP-2.5");
    ok = ok && test_rdna2_q8_tiled_parity(13, "QTIP-3.0");
    ok = ok && test_ep_split_merge_parity();
    ok = ok && test_odce8_rht_b256_parity();
    ok = ok && test_odce8_dense_gemv_gemm_parity();
    ok = ok && test_v2_gqa_kv_parity();
    ok = ok && test_v2_moe_router_and_slabs_parity();
    ok = ok && test_v2_mla_attn_parity();
    ok = ok && test_ple_q4_0_dequant_parity();
    ok = ok && test_v2_dense_wmma_parity();
    std::printf("%s\n", ok ? "ALL PASS" : "FAIL");
    if (ok) ok = bench_tier2_moe_speed();
    return ok ? 0 : 1;
}
