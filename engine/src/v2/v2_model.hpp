// src/v2/v2_model.hpp - Streaming GPU loader for `.strata v2` Dense, MoE & MLA models.
#pragma once

#include <cstdint>
#include <map>
#include <string>
#include <vector>

#include "q4_odce8_dense.hpp"
#include "strata/v2/v2_manifest.hpp"

namespace strata::v2 {

struct V2Matrix {
    void* p = nullptr;
    float* bias = nullptr;
    int code = 0;        // 0=F16, 4=S4_K, 8=S8_K, 11=E8P12, 12=QTIP25, 13=QTIP30
    int rows = 0;
    int cols = 0;
    bool use_rht = false;
    uint64_t bytes = 0;
};

struct V2LayerWeights {
    // GQA attention weights
    V2Matrix q_proj, k_proj, v_proj, attn_gate_proj, o_proj;
    // MLA attention weights (DeepSeek-V2/V3)
    V2Matrix q_a_proj, q_b_proj, kv_a_proj;
    float* q_a_norm = nullptr;
    float* kv_a_norm = nullptr;
    uint16_t* mla_w_kb = nullptr;   // [n_heads, kv_lora_rank, qk_nope_head_dim] fp16 (coalesced dot over nope)
    uint16_t* mla_w_vb = nullptr;   // [n_heads, v_head_dim, kv_lora_rank] fp16 (coalesced dot over R)

    // Dense FFN weights
    V2Matrix gate_proj, up_proj, down_proj;

    // MoE FFN weights
    bool is_moe = false;
    float* router_w = nullptr;      // [n_experts, H] fp32
    float* exp_bias = nullptr;      // [n_experts] fp32 (optional)
    strata::q4lite::gpu::V2ExpertDesc* moe_descs = nullptr;
    uint32_t moe_gu_code_mask = 0;
    uint32_t moe_dn_code_mask = 0;
    bool has_shared_exp = false;
    V2Matrix sh_gate_proj, sh_up_proj, sh_down_proj;

    // Norms
    float* input_norm = nullptr;
    float* post_attn_norm = nullptr;
    float* pre_ffn_norm = nullptr;
    float* post_ffn_norm = nullptr;
    float* q_norm = nullptr;
    float* k_norm = nullptr;
};

class V2Model {
public:
    V2Model() = default;
    ~V2Model() { destroy(); }
    V2Model(const V2Model&) = delete;
    V2Model& operator=(const V2Model&) = delete;

    bool load(const std::string& path, int device, std::string& err, int embed_host_mode = -1);
    void destroy();

    const int8_t* sign_for(int dim) const {
        auto it = rht_signs.find(dim);
        return it != rht_signs.end() ? it->second : nullptr;
    }

    std::string describe() const;

    V2Manifest man;
    int device = 0;
    V2Matrix embed;
    bool embed_on_host = false;
    std::vector<uint8_t> embed_host_buf;
    size_t embed_row_bytes = 0;
    V2Matrix lm_head;
    bool lm_head_tied = false;
    float* output_norm = nullptr;
    std::vector<V2LayerWeights> layers;
    std::map<int, int8_t*> rht_signs;
    uint8_t* moe_slab_base = nullptr;
    uint64_t moe_slab_bytes = 0;
    bool moe_slab_on_host = false;
    uint64_t vram_bytes = 0;
    uint64_t file_bytes = 0;

private:
    std::vector<void*> owned_allocs_;
    std::vector<void*> owned_host_allocs_;
};

}  // namespace strata::v2
