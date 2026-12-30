// engine/metal/src/v2/v2_metal_engine.hpp - Apple Silicon Metal `.strata v2` engine.
#pragma once

#include <cstdint>
#include <map>
#include <string>
#include <vector>

#include "mtl_rt.h"
#include "strata/v2/v2_manifest.hpp"

namespace strata::v2_metal {

struct V2MetalOptions {
    int max_ctx = 8192;
    int max_tokens = 256;
    int kv_format = 0;   // 0=fp16, 1=int8, 4=q4_0
};

struct V2MetalMatrix {
    mtl::Buffer buf;
    mtl::Buffer bias;
    int code = 0;
    int rows = 0;
    int cols = 0;
    bool use_rht = false;
    bool valid = false;
};

struct V2MetalLayer {
    V2MetalMatrix q_proj, k_proj, v_proj, attn_gate_proj, o_proj;
    V2MetalMatrix gate_proj, up_proj, down_proj;
    mtl::Buffer input_norm, post_attn_norm, pre_ffn_norm, post_ffn_norm, q_norm, k_norm;
    mtl::Buffer kv_k, kv_v, kv_k_sc, kv_v_sc;
    int kv_cap = 0;
};

class V2MetalEngine {
public:
    V2MetalEngine() = default;
    ~V2MetalEngine() = default;

    bool load(const std::string& path, const V2MetalOptions& opts, std::string& err);
    void reset();
    bool forward(const std::vector<int>& ids, std::vector<float>& logits_out, int* argmax_out, std::string& err);

    const strata::v2::V2Manifest& manifest() const { return man_; }
    int pos() const { return pos_; }
    int vocab() const { return man_.arch.vocab_size; }
    std::string device_name() const { return ctx_.device_name(); }

private:
    bool compile_kernels_(std::string& err);
    void encode_linear_(std::vector<mtl::Dispatch>& ds, const V2MetalMatrix& m,
                        const mtl::Buffer& x, const mtl::Buffer& x_rot,
                        int n, mtl::Buffer& out);

    mtl::Context ctx_;
    int lib_ = -1;
    strata::v2::V2Manifest man_;
    V2MetalOptions opts_{};
    int pos_ = 0;

    V2MetalMatrix embed_, lm_head_;
    bool lm_head_tied_ = false;
    mtl::Buffer output_norm_;
    std::vector<V2MetalLayer> layers_;
    std::map<int, mtl::Buffer> rht_signs_;

    mtl::Buffer d_ids_, d_pos_, d_argmax_;
    mtl::Buffer d_h_, d_x_, d_q_, d_k_, d_v_, d_attn_gate_, d_attn_, d_o_;
    mtl::Buffer d_gate_, d_up_, d_act_, d_ffn_, d_rot_, d_logits_;

    mtl::Pipeline p_embed_f16_, p_embed_s8k_, p_rmsnorm_, p_rmsnorm_nw_;
    mtl::Pipeline p_scale_, p_add_bias_, p_add_, p_act_mul_, p_sig_mul_, p_softcap_, p_argmax_;
    mtl::Pipeline p_rht_b256_, p_f16_lin_, p_f32_lin_;
    mtl::Pipeline p_qk_norm_rope_kv_, p_gqa_attn_;
    std::map<int, mtl::Pipeline> p_gemv1_, p_gemv4_, p_gemv16_, p_gemm_;
};

int run_v2_metal_cli(int argc, char** argv);

}  // namespace strata::v2_metal
