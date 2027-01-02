// src/v2/v2_engine.hpp - Generic Dense GQA inference engine for `.strata v2`.
#pragma once

#include <cuda_runtime.h>

#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

#include "v2_model.hpp"
#if !defined(STRATA_USE_SYCL)
#include "q4_vhead_bw.hpp"
#endif

namespace strata::v2 {

struct V2EngineOptions {
    int max_tokens = 512;
    int max_ctx = 8192;
    int kv_format = 0;   // 0=fp16, 1=int8, 4=q4_0
    int device = 0;
    bool use_graphs = true;
};

struct V2CliOpts {
    std::string model;
    std::string ids_csv;
    std::string prompts;
    std::string eos_csv;
    int gen = 0;
    int max_tokens = 512;
    int max_ctx = 8192;
    int kv_format = 0;
    int device = 0;
    float temp = 0.0f;
    float top_p = 1.0f;
    int top_k = 64;
    uint64_t seed = 0;
    bool info = false;
    bool serve = false;
    bool version = false;
    int embed_host = -1;         // --embed-host on|off|auto (-1 auto)
    FILE* proto_out = nullptr;   // optional pre-redirected stdout stream from q4_main --serve
    bool verify = false;         // --verify: full SHA-256 verification of all sections
    bool chunk_set = false;      // true if user explicitly passed --chunk / --max-tokens
    bool ctx_set = false;        // true if user explicitly passed --max-ctx / --max-context
};

struct V2KvCache {
    void* k_data = nullptr;
    void* v_data = nullptr;
    uint16_t* k_scale = nullptr;  // int8 only: [kv_cap, nkv]
    uint16_t* v_scale = nullptr;  // int8 only: [kv_cap, nkv]
    int kv_cap = 0;               // ring capacity (sw + max_tokens for sliding layers, else max_ctx)
};

class V2Engine {
public:
    V2Engine() = default;
    ~V2Engine() { destroy(); }
    V2Engine(const V2Engine&) = delete;
    V2Engine& operator=(const V2Engine&) = delete;

    bool init(V2Model& model, const V2EngineOptions& opts, std::string& err);
    void destroy();
    void reset();

    // Feed `n` tokens starting at current device position `*d_pos`.
    // If `argmax_out != nullptr`, computes argmax of the LAST token's logits on GPU.
    // If `logits_out != nullptr`, copies the LAST token's logits (vocab floats) to host.
    bool forward(const int* ids_host, int n, float* logits_out, std::string& err, int* argmax_out = nullptr);

    int pos() const { return pos_host_; }
    int max_ctx() const { return opts_.max_ctx; }
    int vocab() const { return vocab_; }
    int kv_format() const { return opts_.kv_format; }
    uint64_t kv_bytes() const { return kv_bytes_; }
    bool graph_active() const { return decode_graph_exec_ != nullptr; }
    cudaStream_t stream() const { return stream_; }
    bool verify_window_greedy(const int* ids_host, int n, int* argmax_out, std::string& err);
    void rewind_pos(int new_pos);

private:
    static constexpr int kMaxVerifyN = 8;
    bool forward_body_(const int* d_ids, int n, bool want_logits, bool want_argmax, bool use_dev_pos);
    void run_linear_(const V2Matrix& mat, const float* x_f32, const void* x_q8, const float* x_rot_f32,
                     int n, float* out_f32);
    void destroy_graph_();

    V2Model* model_ = nullptr;
    V2EngineOptions opts_{};
    cudaStream_t stream_ = nullptr;
    bool owns_stream_ = false;
    int vocab_ = 0;
    int max_dim_ = 0;
    int pos_host_ = 0;
    uint64_t kv_bytes_ = 0;

    std::vector<V2KvCache> kv_;
    std::vector<void*> owned_allocs_;
    std::vector<void*> owned_host_allocs_;

    // Fixed device buffers (graph-capturable addresses)
    int* d_ids_ = nullptr;
    int* d_iota_ = nullptr;
    void* d_embed_rows_ = nullptr;
    uint8_t* h_embed_stage_ = nullptr;
    int* d_pos_ = nullptr;
    int* d_argmax_ = nullptr;
    float* d_argmax_val_tmp_ = nullptr;
    int* d_argmax_idx_tmp_ = nullptr;
    float* d_h_ = nullptr;
    float* d_x_ = nullptr;
    float* d_q_ = nullptr;
    float* d_k_ = nullptr;
    float* d_v_ = nullptr;
    float* d_attn_gate_ = nullptr;
    float* d_attn_ = nullptr;
    float* d_o_ = nullptr;
    float* d_gate_ = nullptr;
    float* d_up_ = nullptr;
    float* d_act_ = nullptr;
    float* d_ffn_ = nullptr;
    float* d_rot_in_ = nullptr;
    float* d_rot_out_ = nullptr;
    int8_t* d_xq_ = nullptr;
    float* d_xs_ = nullptr;
    void* d_q8_ = nullptr;
    float* d_logits_ = nullptr;

    // MLA scratch buffers (allocated only when attn_type == "mla")
    float* d_qa_ = nullptr;
    float* d_kva_ = nullptr;
    float* d_q_abs_ = nullptr;
    float* d_o_lat_ = nullptr;

    // MoE scratch buffers (allocated only when is_moe)
    float* d_router_logits_ = nullptr;
    int32_t* d_topk_ids_ = nullptr;
    float* d_topk_wts_ = nullptr;
    float* d_moe_gu_ = nullptr;
    void* d_moe_act_q8_ = nullptr;
    float* d_moe_dn_ = nullptr;
    float* d_sh_gate_ = nullptr;
    float* d_sh_up_ = nullptr;
    float* d_sh_act_ = nullptr;

    cudaGraph_t decode_graph_ = nullptr;
    cudaGraphExec_t decode_graph_exec_ = nullptr;
    bool graph_failed_ = false;

#if !defined(STRATA_USE_SYCL)
    strata::q4lite::gpu::BwVheadBitplane vhead_bp_;
    strata::q4lite::gpu::BwVheadScratch vhead_sc_;
#endif
};

// Standalone GQA attention step helper for unit tests (`Test Q`).
void v2_gqa_attn_step_test(
    float* q, float* k, float* v,
    const float* q_norm, const float* k_norm,
    void* k_cache, void* v_cache, uint16_t* k_scale, uint16_t* v_scale,
    float* attn_out,
    const int* d_pos, int n, int max_ctx,
    int nh, int nkv, int hd, int rope_dim, double rope_theta, float rms_eps,
    float attn_scale, float softcap, int sliding_window, int kv_fmt,
    bool do_qk_norm, bool do_rope, cudaStream_t s);

// Standalone absorbed DeepSeek MLA attention step helper for unit tests (`Test S`).
void v2_mla_attn_step_test(
    float* q, float* kv_a,
    const float* kv_a_norm,
    const uint16_t* w_kb, const uint16_t* w_vb,
    void* lat_cache, uint16_t* lat_scale,
    float* q_abs, float* o_lat, float* attn_out,
    const int* d_pos, int n, int max_ctx,
    int nh, int R, int P, int nope, int v_dim,
    double rope_theta, float rms_eps, float mla_scale, int kv_fmt, cudaStream_t s);

// CLI / --serve entrypoint for `.strata v2` files.
int v2_run_cli(const V2CliOpts& o);

}  // namespace strata::v2
