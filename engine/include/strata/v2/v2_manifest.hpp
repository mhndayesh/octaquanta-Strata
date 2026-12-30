// include/strata/v2/v2_manifest.hpp - Header-only `.strata v2` JSON manifest parser.
#pragma once

#include <cmath>
#include <cstdint>
#include <string>
#include <vector>

#include "strata/ling32/ling32_json.hpp"

namespace strata::v2 {

inline int format_to_code(const std::string& fmt) {
    if (fmt == "F16")    return 0;
    if (fmt == "F32")    return -1;
    if (fmt == "I8")     return -2;
    if (fmt == "S4_K")   return 4;
    if (fmt == "S8_K")   return 8;
    if (fmt == "E8P12")  return 11;
    if (fmt == "QTIP25") return 12;
    if (fmt == "QTIP30") return 13;
    return -99;
}

inline bool is_odce8_rht_code(int code) {
    return code == 4 || code == 11 || code == 12 || code == 13;
}

struct V2ArchSpec {
    int schema_version = 2;
    std::string family = "llama";
    std::string model_type = "llama";
    bool is_moe = false;
    std::string attn_type = "gqa";       // gqa | mla
    std::string ffn_type = "dense_swiglu";  // dense_swiglu | dense_geglu | moe_swiglu | moe_geglu
    std::string norm_type = "rmsnorm";   // rmsnorm | rmsnorm_plus1
    bool post_norm = false;
    bool qk_norm = false;
    bool embed_norm = false;
    float post_norm_eps = 0.0f;
    bool final_norm_plus1 = true;
    bool qk_norm_plus1 = true;
    bool attn_gate = false;
    float logit_scale = 1.0f;
    float embed_scale = 1.0f;
    float attn_scale = 0.0f;
    float attn_logit_softcap = 0.0f;
    float final_logit_softcap = 0.0f;
    int sliding_window = 0;
    std::string sliding_window_pattern = "none";  // none | alternating | every_n
    int sliding_window_period = 0;
    double rope_theta = 10000.0;
    double rope_local_base_freq = 0.0;
    std::string rope_scaling_type = "none";  // none | default | linear | llama3 | yarn
    float rope_scaling_factor = 1.0f;
    int rope_orig_max_pos = 0;
    float rope_low_freq_factor = 1.0f;
    float rope_high_freq_factor = 4.0f;
    float rope_yarn_beta_fast = 32.0f;
    float rope_yarn_beta_slow = 1.0f;
    float rope_yarn_mscale = 1.0f;
    float rope_yarn_mscale_all_dim = 0.0f;
    int rope_dim = 0;
    int n_layers = 0;
    int hidden_size = 0;
    int n_heads = 0;
    int n_kv_heads = 0;
    int head_dim = 0;
    int intermediate_size = 0;
    int n_experts = 0;
    int top_k = 0;
    int moe_intermediate_size = 0;
    int n_shared_experts = 0;
    int shared_intermediate_size = 0;
    std::string router_type = "none";
    bool norm_topk_prob = true;
    float routed_scaling_factor = 1.0f;
    int n_group = 0;
    int topk_group = 0;
    int first_k_dense_replace = 0;
    int q_lora_rank = 0;
    int kv_lora_rank = 0;
    int qk_nope_head_dim = 0;
    int qk_rope_head_dim = 0;
    int v_head_dim = 0;
    float rms_norm_eps = 1e-6f;
    bool tie_word_embeddings = false;
    int vocab_size = 0;
    int bos_token_id = 0;
    int eos_token_id = 0;
    std::vector<int> no_rope_layers;

    bool layer_has_sliding_window(int il) const {
        if (sliding_window <= 0) return false;
        if (sliding_window_pattern == "alternating") return (il % 2) == 0;
        if (sliding_window_pattern == "every_n" && sliding_window_period > 0) {
            return ((il + 1) % sliding_window_period) != 0;
        }
        return true;
    }

    bool layer_is_nope(int il) const {
        for (int x : no_rope_layers) {
            if (x == il) return true;
        }
        return false;
    }

    float effective_attn_scale() const {
        return attn_scale > 0.0f ? attn_scale : (1.0f / std::sqrt(static_cast<float>(head_dim)));
    }

    float effective_post_norm_eps() const {
        return post_norm_eps > 0.0f ? post_norm_eps : rms_norm_eps;
    }

    int effective_rope_dim() const {
        return rope_dim > 0 ? rope_dim : head_dim;
    }

    bool is_geglu() const {
        return ffn_type.find("geglu") != std::string::npos;
    }

    bool is_rmsnorm_plus1() const {
        return norm_type == "rmsnorm_plus1";
    }

    bool layer_is_moe(int il) const {
        return is_moe && il >= first_k_dense_replace;
    }

    int rope_scale_kind() const {
        if (rope_scaling_type.empty() || rope_scaling_type == "none" || rope_scaling_type == "default") return 0;
        if (rope_scaling_type == "linear") return 1;
        if (rope_scaling_type == "llama3") return 2;
        if (rope_scaling_type == "yarn") return 3;
        return -1;
    }

    double layer_rope_theta(int il) const {
        if (layer_has_sliding_window(il) && rope_local_base_freq > 0.0) return rope_local_base_freq;
        return rope_theta;
    }

    int layer_rope_scale_kind(int il) const {
        if (layer_has_sliding_window(il) && rope_local_base_freq > 0.0) return 0;
        return rope_scale_kind();
    }

    float effective_mla_scale() const {
        if (attn_scale > 0.0f) return attn_scale;
        float sc = 1.0f / std::sqrt(static_cast<float>(qk_nope_head_dim + qk_rope_head_dim));
        if (rope_scale_kind() == 3 && rope_scaling_factor > 1.0f && rope_yarn_mscale_all_dim > 0.0f) {
            const float mscale = 0.1f * rope_yarn_mscale_all_dim * std::log(rope_scaling_factor) + 1.0f;
            sc *= mscale * mscale;
        }
        return sc;
    }
};

struct V2TensorInfo {
    std::string name;
    std::string format;
    int code = -99;
    std::vector<int64_t> shape;
    uint64_t offset = 0;
    uint64_t bytes = 0;
};

struct V2Manifest {
    int schema_version = 2;
    std::string format = "strata-v2";
    std::string model_name;
    std::string tier;
    bool odce8_rht = true;
    int odce8_rht_block_size = 256;
    int num_physical_layers = 0;
    int num_experts_per_layer = 0;
    V2ArchSpec arch;
    std::vector<V2TensorInfo> trunk_tensors;

    const V2TensorInfo* find_tensor(const std::string& name) const {
        for (const auto& t : trunk_tensors) {
            if (t.name == name) return &t;
        }
        return nullptr;
    }
};

inline bool parse_v2_manifest(const std::string& json_str, V2Manifest& out, std::string& err) {
    using strata::ling32::json::JVal;
    JVal root;
    try {
        root = strata::ling32::json::json_parse(json_str);
    } catch (const std::exception& e) {
        err = std::string("v2 manifest JSON parse error: ") + e.what();
        return false;
    }
    if (root.t != JVal::Obj) {
        err = "v2 manifest root is not a JSON object";
        return false;
    }

    auto gi = [](const JVal& o, const char* k, int dflt) -> int {
        const JVal* v = o.get(k);
        return (v && v->t == JVal::Num) ? static_cast<int>(v->i()) : dflt;
    };
    auto gu = [](const JVal& o, const char* k, uint64_t dflt) -> uint64_t {
        const JVal* v = o.get(k);
        return (v && v->t == JVal::Num) ? static_cast<uint64_t>(v->i()) : dflt;
    };
    auto gf = [](const JVal& o, const char* k, float dflt) -> float {
        const JVal* v = o.get(k);
        return (v && v->t == JVal::Num) ? static_cast<float>(v->f()) : dflt;
    };
    auto gd = [](const JVal& o, const char* k, double dflt) -> double {
        const JVal* v = o.get(k);
        return (v && v->t == JVal::Num) ? v->f() : dflt;
    };
    auto gb = [](const JVal& o, const char* k, bool dflt) -> bool {
        const JVal* v = o.get(k);
        return (v && v->t == JVal::Bool) ? v->b : dflt;
    };
    auto gs = [](const JVal& o, const char* k, const std::string& dflt) -> std::string {
        const JVal* v = o.get(k);
        return (v && v->t == JVal::Str) ? v->str() : dflt;
    };

    out = V2Manifest{};
    out.schema_version = gi(root, "schema_version", 0);
    if (out.schema_version != 2) {
        err = "expected schema_version == 2, got " + std::to_string(out.schema_version);
        return false;
    }
    out.format = gs(root, "format", "strata-v2");
    out.model_name = gs(root, "model_name", "unnamed");
    out.tier = gs(root, "tier", "v2");
    out.odce8_rht = gb(root, "odce8_rht", true);
    out.odce8_rht_block_size = gi(root, "odce8_rht_block_size", 256);
    out.num_physical_layers = gi(root, "num_physical_layers", 0);
    out.num_experts_per_layer = gi(root, "num_experts_per_layer", 0);

    const JVal* aj = root.get("arch");
    if (!aj || aj->t != JVal::Obj) {
        err = "v2 manifest missing 'arch' object";
        return false;
    }
    V2ArchSpec& a = out.arch;
    a.schema_version = gi(*aj, "schema_version", 2);
    a.family = gs(*aj, "family", "llama");
    a.model_type = gs(*aj, "model_type", a.family);
    a.is_moe = gb(*aj, "is_moe", false);
    a.attn_type = gs(*aj, "attn_type", "gqa");
    a.ffn_type = gs(*aj, "ffn_type", "dense_swiglu");
    a.norm_type = gs(*aj, "norm_type", "rmsnorm");
    a.post_norm = gb(*aj, "post_norm", false);
    a.qk_norm = gb(*aj, "qk_norm", false);
    a.embed_norm = gb(*aj, "embed_norm", false);
    a.post_norm_eps = gf(*aj, "post_norm_eps", 0.0f);
    a.final_norm_plus1 = gb(*aj, "final_norm_plus1", true);
    a.qk_norm_plus1 = gb(*aj, "qk_norm_plus1", true);
    a.attn_gate = gb(*aj, "attn_gate", false);
    a.logit_scale = gf(*aj, "logit_scale", 1.0f);
    a.embed_scale = gf(*aj, "embed_scale", 1.0f);
    a.attn_scale = gf(*aj, "attn_scale", 0.0f);
    a.attn_logit_softcap = gf(*aj, "attn_logit_softcap", 0.0f);
    a.final_logit_softcap = gf(*aj, "final_logit_softcap", 0.0f);
    a.sliding_window = gi(*aj, "sliding_window", 0);
    a.sliding_window_pattern = gs(*aj, "sliding_window_pattern", "none");
    a.sliding_window_period = gi(*aj, "sliding_window_period", 0);
    a.rope_theta = gd(*aj, "rope_theta", 10000.0);
    a.rope_local_base_freq = gd(*aj, "rope_local_base_freq", 0.0);
    a.rope_scaling_type = gs(*aj, "rope_scaling_type", "none");
    a.rope_scaling_factor = gf(*aj, "rope_scaling_factor", 1.0f);
    a.rope_orig_max_pos = gi(*aj, "rope_orig_max_pos", 0);
    a.rope_low_freq_factor = gf(*aj, "rope_low_freq_factor", 1.0f);
    a.rope_high_freq_factor = gf(*aj, "rope_high_freq_factor", 4.0f);
    a.rope_yarn_beta_fast = gf(*aj, "rope_yarn_beta_fast", 32.0f);
    a.rope_yarn_beta_slow = gf(*aj, "rope_yarn_beta_slow", 1.0f);
    a.rope_yarn_mscale = gf(*aj, "rope_yarn_mscale", 1.0f);
    a.rope_yarn_mscale_all_dim = gf(*aj, "rope_yarn_mscale_all_dim", 0.0f);
    a.rope_dim = gi(*aj, "rope_dim", 0);
    a.n_layers = gi(*aj, "n_layers", 0);
    a.hidden_size = gi(*aj, "hidden_size", 0);
    a.n_heads = gi(*aj, "n_heads", 0);
    a.n_kv_heads = gi(*aj, "n_kv_heads", a.n_heads);
    a.head_dim = gi(*aj, "head_dim", a.n_heads > 0 ? a.hidden_size / a.n_heads : 0);
    a.intermediate_size = gi(*aj, "intermediate_size", 0);
    a.n_experts = gi(*aj, "n_experts", 0);
    a.top_k = gi(*aj, "top_k", 0);
    a.moe_intermediate_size = gi(*aj, "moe_intermediate_size", 0);
    a.n_shared_experts = gi(*aj, "n_shared_experts", 0);
    a.shared_intermediate_size = gi(*aj, "shared_intermediate_size", 0);
    a.router_type = gs(*aj, "router_type", "none");
    a.norm_topk_prob = gb(*aj, "norm_topk_prob", true);
    a.routed_scaling_factor = gf(*aj, "routed_scaling_factor", 1.0f);
    a.n_group = gi(*aj, "n_group", 0);
    a.topk_group = gi(*aj, "topk_group", 0);
    a.first_k_dense_replace = gi(*aj, "first_k_dense_replace", 0);
    a.q_lora_rank = gi(*aj, "q_lora_rank", 0);
    a.kv_lora_rank = gi(*aj, "kv_lora_rank", 0);
    a.qk_nope_head_dim = gi(*aj, "qk_nope_head_dim", 0);
    a.qk_rope_head_dim = gi(*aj, "qk_rope_head_dim", 0);
    a.v_head_dim = gi(*aj, "v_head_dim", 0);
    a.rms_norm_eps = gf(*aj, "rms_norm_eps", 1e-6f);
    a.tie_word_embeddings = gb(*aj, "tie_word_embeddings", false);
    a.vocab_size = gi(*aj, "vocab_size", 0);
    a.bos_token_id = gi(*aj, "bos_token_id", 0);
    a.eos_token_id = gi(*aj, "eos_token_id", 0);
    if (const JVal* nrl = aj->get("no_rope_layers"); nrl && nrl->t == JVal::Arr) {
        for (const auto& item : nrl->a) {
            if (item.t == JVal::Num) a.no_rope_layers.push_back(static_cast<int>(item.i()));
        }
    }

    const JVal* tj = root.get("trunk_tensors");
    if (!tj || tj->t != JVal::Arr) {
        err = "v2 manifest missing 'trunk_tensors' array";
        return false;
    }
    out.trunk_tensors.reserve(tj->a.size());
    for (const auto& item : tj->a) {
        if (item.t != JVal::Obj) continue;
        V2TensorInfo ti;
        ti.name = gs(item, "name", "");
        ti.format = gs(item, "format", "");
        ti.code = format_to_code(ti.format);
        if (ti.code == -99) {
            err = "unknown trunk tensor format '" + ti.format + "' for tensor " + ti.name;
            return false;
        }
        ti.offset = gu(item, "offset", 0);
        ti.bytes = gu(item, "bytes", 0);
        if (const JVal* sh = item.get("shape"); sh && sh->t == JVal::Arr) {
            for (const auto& d : sh->a) {
                if (d.t == JVal::Num) ti.shape.push_back(d.i());
            }
        }
        out.trunk_tensors.push_back(std::move(ti));
    }
    return true;
}

}  // namespace strata::v2
