// engine/src/v2/v2_sy_kernels.hpp - Host-callable SYCL kernel launchers for `.strata v2`.
// Used only when STRATA_USE_SYCL=1 so CUDA/HIP builds remain 100% unchanged.
#pragma once

#include <cuda_runtime.h>
#include <cstdint>

namespace strata::v2::syk {

void mla_split_kv_b(const float* dy, int nh, int R, int nope, int v_dim,
                    uint16_t* out_kb, uint16_t* out_vb, cudaStream_t s);

void embed_f16(const uint16_t* W, int D, const int* ids, int n, float* out, cudaStream_t s);
void scale_f32(float* x, float scale, int n, cudaStream_t s);
void add_bias_f32(float* y, const float* b, int N, int C, cudaStream_t s);
void add_f32(float* dst, const float* src, int n, cudaStream_t s);
void act_mul_f32(const float* g, const float* u, float* out, int n, int act_type, cudaStream_t s);
void scale_softcap_f32(float* x, float scale, float cap, int n, cudaStream_t s);
void rmsnorm_noweight_f32(float* x, float eps, int n, int D, cudaStream_t s);
void sigmoid_mul_inplace(float* y, const float* gate, int n, cudaStream_t s);
void inc_pos(int* d_pos, int delta, cudaStream_t s);
void argmax_f32(const float* x, int n, int* out_idx, cudaStream_t s);
void f32_linear(const float* W, int rows, int K, const float* x, int N, float* out, cudaStream_t s);

void gqa_step(
    float* q, float* k, float* v,
    const float* q_norm, const float* k_norm,
    void* k_cache, void* v_cache, uint16_t* k_scale, uint16_t* v_scale,
    float* attn_out, const int* d_pos, int kv_cap, int n,
    int nh, int nkv, int hd, int rope_dim,
    double rope_base, int rope_scale_kind, float rope_factor, int rope_orig_ctx,
    float rope_low_f, float rope_high_f, float rope_beta_fast, float rope_beta_slow,
    float rms_eps, float attn_scale, float softcap, int sw, int kv_fmt,
    bool do_qk_norm, bool do_rope, cudaStream_t s);

void mla_step(
    float* q, float* kv_a, const float* kv_a_norm,
    const uint16_t* w_kb, const uint16_t* w_vb,
    void* lat_cache, uint16_t* lat_scale,
    float* q_abs, float* o_lat, float* attn_out,
    const int* d_pos, int n, int nh, int R, int P, int nope, int v_dim,
    double rope_base, int rope_scale_kind, float rope_factor, int rope_orig_ctx,
    float rope_low_f, float rope_high_f, float rope_beta_fast, float rope_beta_slow,
    float rms_eps, float mla_scale, int kv_fmt, cudaStream_t s);

}  // namespace strata::v2::syk
