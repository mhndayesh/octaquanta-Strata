// q4_odce8_gpu_test.cpp - Tiny (<10 MB VRAM) GPU parity self-test for ODCE8 codes 9/10 and RHT kernels.
#include "q4_codec.hpp"
#include "q4_gemv.hpp"
#include "q4_moe.hpp"
#include "q4_moe_cpu.hpp"
#include "q4_prefill.hpp"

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

static bool test_odce8_fused_parity() {
    const int D = 2048, I = 512, top_k = 8, E = 2;
    const size_t sx_b = static_cast<size_t>(I) * 2;
    const size_t wgu3_b = static_cast<size_t>(2 * I) * (D / 256) * sb_bytes(9);
    const size_t wdn3_b = static_cast<size_t>(D) * (I / 256) * sb_bytes(9);
    const size_t wgu2_b = static_cast<size_t>(2 * I) * (D / 256) * sb_bytes(10);
    const size_t wdn2_b = static_cast<size_t>(D) * (I / 256) * sb_bytes(10);
    const size_t s0_b = sx_b + wgu3_b + wdn3_b;
    const size_t s1_b = sx_b + wgu2_b + wdn2_b;
    std::vector<uint8_t> h_sec4(s0_b + s1_b, 0);
    auto fill_mat = [](uint8_t* base, int rows, int nsb, int code) {
        const size_t sb = sb_bytes(code);
        for (int r = 0; r < rows; ++r) {
            for (int s = 0; s < nsb; ++s) {
                uint8_t* blk = base + (static_cast<size_t>(r) * nsb + s) * sb;
                const __half d = __float2half(0.03f);
                std::memcpy(blk, &d, 2);
                blk[2] = blk[3] = blk[4] = blk[5] = 200;
                for (size_t i = 6; i < sb; ++i) blk[i] = static_cast<uint8_t>(xorshift32() & 0xFFu);
            }
        }
    };
    fill_mat(h_sec4.data() + sx_b, 2 * I, D / 256, 9);
    fill_mat(h_sec4.data() + sx_b + wgu3_b, D, I / 256, 9);
    fill_mat(h_sec4.data() + s0_b + sx_b, 2 * I, D / 256, 10);
    fill_mat(h_sec4.data() + s0_b + sx_b + wgu2_b, D, I / 256, 10);

    std::vector<strata::q4lite::ExpertDesc> hd(E);
    hd[0] = {0, 9, 9, static_cast<int>(sx_b + wgu3_b), static_cast<int>(s0_b)};
    hd[1] = {s0_b, 10, 10, static_cast<int>(sx_b + wgu2_b), static_cast<int>(s1_b)};
    std::vector<int> h_idx = {0, 1, 0, 1, 0, 1, 0, 1};
    std::vector<float> h_x(D);
    std::vector<int8_t> h_s512(I);
    for (auto& v : h_x) v = randf(0.5f);
    for (auto& s : h_s512) s = (xorshift32() & 1u) ? 1 : -1;

    uint8_t* d_sec4 = nullptr; uint8_t* d_hot_gu = nullptr; uint8_t* d_hot_dn = nullptr;
    const int8_t **d_hgu_tab = nullptr, **d_hdn_tab = nullptr;
    strata::q4lite::ExpertDesc* d_desc = nullptr;
    int *d_idx = nullptr, *d_ctr = nullptr;
    int8_t* d_s512 = nullptr;
    float *d_x = nullptr, *d_gu = nullptr, *d_act = nullptr, *d_ye_ref = nullptr, *d_ye_got = nullptr;
    const size_t gu_p5_b = static_cast<size_t>(2 * I) * (D / 256) * 160u;
    const size_t dn_p5_b = static_cast<size_t>(D) * (I / 256) * 160u;
    check_cu(cudaMalloc(&d_sec4, h_sec4.size()), "malloc f sec4");
    check_cu(cudaMalloc(&d_hot_gu, gu_p5_b), "malloc f hgu");
    check_cu(cudaMalloc(&d_hot_dn, dn_p5_b), "malloc f hdn");
    check_cu(cudaMalloc(reinterpret_cast<void**>(&d_hgu_tab), E * sizeof(const int8_t*)), "malloc f hgutab");
    check_cu(cudaMalloc(reinterpret_cast<void**>(&d_hdn_tab), E * sizeof(const int8_t*)), "malloc f hdntab");
    check_cu(cudaMalloc(&d_desc, E * sizeof(strata::q4lite::ExpertDesc)), "malloc f desc");
    check_cu(cudaMalloc(&d_idx, top_k * sizeof(int)), "malloc f idx");
    check_cu(cudaMalloc(&d_ctr, 32 * sizeof(int)), "malloc f ctr");
    check_cu(cudaMalloc(&d_s512, I), "malloc f s512");
    check_cu(cudaMalloc(&d_x, D * sizeof(float)), "malloc f x");
    check_cu(cudaMalloc(&d_gu, static_cast<size_t>(top_k) * 2 * I * sizeof(float)), "malloc f gu");
    check_cu(cudaMalloc(&d_act, static_cast<size_t>(top_k) * I * sizeof(float)), "malloc f act");
    check_cu(cudaMalloc(&d_ye_ref, static_cast<size_t>(top_k) * D * sizeof(float)), "malloc f yer");
    check_cu(cudaMalloc(&d_ye_got, static_cast<size_t>(top_k) * D * sizeof(float)), "malloc f yeg");

    check_cu(cudaMemcpy(d_sec4, h_sec4.data(), h_sec4.size(), cudaMemcpyHostToDevice), "H2D f sec4");
    check_cu(cudaMemcpy(d_desc, hd.data(), E * sizeof(strata::q4lite::ExpertDesc), cudaMemcpyHostToDevice), "H2D f desc");
    check_cu(cudaMemcpy(d_idx, h_idx.data(), top_k * sizeof(int), cudaMemcpyHostToDevice), "H2D f idx");
    check_cu(cudaMemset(d_ctr, 0, 32 * sizeof(int)), "zero f ctr");
    check_cu(cudaMemcpy(d_s512, h_s512.data(), I, cudaMemcpyHostToDevice), "H2D f s512");
    check_cu(cudaMemcpy(d_x, h_x.data(), D * sizeof(float), cudaMemcpyHostToDevice), "H2D f x");

    odce8_3b_predecode_p5(d_sec4 + sx_b, 2 * I, D, d_hot_gu, 0);
    odce8_3b_predecode_p5(d_sec4 + sx_b + wgu3_b, D, I, d_hot_dn, 0);
    const int8_t* h_hgu[2] = {reinterpret_cast<const int8_t*>(d_hot_gu), nullptr};
    const int8_t* h_hdn[2] = {reinterpret_cast<const int8_t*>(d_hot_dn), nullptr};
    check_cu(cudaMemcpy(d_hgu_tab, h_hgu, sizeof(h_hgu), cudaMemcpyHostToDevice), "H2D f hgutab");
    check_cu(cudaMemcpy(d_hdn_tab, h_hdn, sizeof(h_hdn), cudaMemcpyHostToDevice), "H2D f hdntab");

    moe_gu(d_sec4, d_desc, 0, d_idx, 1, top_k, E, D, I, d_x, false, d_gu, 0, nullptr, d_hgu_tab, 5);
    odce8_moe_act(d_gu, d_s512, d_act, false, 1, top_k, I, 0);
    moe_dn(d_sec4, d_desc, 0, d_idx, 1, top_k, E, D, I, d_act, false, d_ye_ref, 0, nullptr, d_hdn_tab, 5);
    odce8_moe_experts_fused(d_sec4, d_desc, 0, d_idx, top_k, D, I, d_x, d_s512, d_gu, d_ye_got, d_ctr, nullptr, d_hgu_tab, d_hdn_tab, 5, 0);
    if (!check_cu(cudaDeviceSynchronize(), "sync f parity")) return false;

    std::vector<float> h_ref(static_cast<size_t>(top_k) * D), h_got(static_cast<size_t>(top_k) * D);
    check_cu(cudaMemcpy(h_ref.data(), d_ye_ref, h_ref.size() * sizeof(float), cudaMemcpyDeviceToHost), "D2H f ref");
    check_cu(cudaMemcpy(h_got.data(), d_ye_got, h_got.size() * sizeof(float), cudaMemcpyDeviceToHost), "D2H f got");
    const float diff = max_abs_diff(h_ref, h_got);
    std::printf("[Test I odce8_fused_p5] max_abs_diff = %.6e\n", diff);

    cudaFree(d_sec4); cudaFree(d_hot_gu); cudaFree(d_hot_dn); cudaFree(d_hgu_tab); cudaFree(d_hdn_tab);
    cudaFree(d_desc); cudaFree(d_idx); cudaFree(d_ctr); cudaFree(d_s512);
    cudaFree(d_x); cudaFree(d_gu); cudaFree(d_act); cudaFree(d_ye_ref); cudaFree(d_ye_got);
    return diff < 1e-4f;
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
    float max_d = 0.0f;
    for (size_t i = 0; i < y_ref.size(); ++i) max_d = std::fmax(max_d, std::fabs(y_ref[i] - y_ep[i]));
    std::printf("[Test N ep_split_merge] max_abs_diff = %.6e\n", max_d);

    cudaFree(d_ye); cudaFree(d_rw); cudaFree(d_sh); cudaFree(d_sg); cudaFree(d_raw);
    cudaFree(d_y_ref); cudaFree(d_y_ep); cudaFree(d_y_part); cudaFree(d_ridx); cudaFree(d_s);
    return max_d < 1e-5f;
}

}  // namespace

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
    ok = ok && test_odce8_fused_parity();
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
    std::printf("%s\n", ok ? "ALL PASS" : "FAIL");
    if (ok) ok = bench_tier2_moe_speed();
    return ok ? 0 : 1;
}
