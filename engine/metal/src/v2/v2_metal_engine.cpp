// engine/metal/src/v2/v2_metal_engine.cpp - Apple Silicon Metal `.strata v2` engine.
#include "v2_metal_engine.hpp"

#include "strata/artifact/strata_reader.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <sstream>

#ifndef STRATA_METAL_KERNELS_DEFAULT
#define STRATA_METAL_KERNELS_DEFAULT "."
#endif

namespace strata::v2_metal {
namespace {

struct RopeArgs {
    float base = 10000.0f;
    int32_t scale_kind = 0;
    float factor = 1.0f;
    int32_t orig_ctx = 0;
    float low_f = 1.0f;
    float high_f = 4.0f;
    float beta_fast = 32.0f;
    float beta_slow = 1.0f;
};

struct AttnParams {
    int32_t kv_cap = 0;
    int32_t n = 0;
    int32_t nh = 0;
    int32_t nkv = 0;
    int32_t hd = 0;
    int32_t rope_dim = 0;
    float rms_eps = 1e-6f;
    float attn_scale = 1.0f;
    float softcap = 0.0f;
    int32_t sw = 0;
    int32_t kv_fmt = 0;
    int32_t do_qk_norm = 0;
    int32_t do_rope = 1;
    RopeArgs rp;
};

RopeArgs make_rope_args(const strata::v2::V2ArchSpec& a, int il) {
    RopeArgs rp;
    rp.base = static_cast<float>(a.layer_rope_theta(il));
    rp.scale_kind = a.layer_rope_scale_kind(il);
    rp.factor = a.rope_scaling_factor;
    rp.orig_ctx = a.rope_orig_max_pos;
    rp.low_f = a.rope_low_freq_factor;
    rp.high_f = a.rope_high_freq_factor;
    rp.beta_fast = a.rope_yarn_beta_fast;
    rp.beta_slow = a.rope_yarn_beta_slow;
    return rp;
}

const strata::v2::V2TensorInfo* find_v2_tensor(
        const strata::v2::V2Manifest& man,
        const std::string& hf_name,
        const std::string& legacy_gguf_name = "") {
    if (const auto* t = man.find_tensor(hf_name)) return t;
    if (!legacy_gguf_name.empty()) return man.find_tensor(legacy_gguf_name);
    return nullptr;
}

bool expected_v2_matrix_bytes(int code, int rows, int cols, uint64_t& out_bytes) {
    if (rows <= 0 || cols <= 0) return false;
    const uint64_t r = static_cast<uint64_t>(rows);
    const uint64_t c = static_cast<uint64_t>(cols);
    switch (code) {
    case -1: out_bytes = r * c * 4ull; return true;
    case 0:  out_bytes = r * c * 2ull; return true;
    case 4:  if (cols % 256) return false; out_bytes = r * (c / 256ull) * 134ull; return true;
    case 8:  if (cols % 256) return false; out_bytes = r * (c / 256ull) * 262ull; return true;
    case 11: if (cols % 256) return false; out_bytes = r * (c / 256ull) * 70ull;  return true;
    case 12: if (cols % 256) return false; out_bytes = r * (c / 256ull) * 86ull;  return true;
    case 13: if (cols % 256) return false; out_bytes = r * (c / 256ull) * 102ull; return true;
    default: return false;
    }
}

bool upload_tensor(mtl::Context& ctx,
                   const strata::artifact::StrataFileReader& reader,
                   uint64_t sec1_off,
                   uint64_t sec1_len,
                   const strata::v2::V2TensorInfo& ti,
                   bool add_plus1_f32,
                   mtl::Buffer& out,
                   std::string& err) {
    if (ti.bytes == 0) return true;
    if (ti.offset > sec1_len || ti.bytes > sec1_len - ti.offset) {
        err = "v2 metal tensor " + ti.name + " exceeds Section 1 bounds";
        return false;
    }
    out = ctx.alloc(static_cast<size_t>(ti.bytes));
    if (!reader.read_at(sec1_off + ti.offset, out.ptr, static_cast<size_t>(ti.bytes), err)) {
        err = "read tensor " + ti.name + ": " + err;
        return false;
    }
    if (add_plus1_f32 && ti.code == -1) {
        const size_t n = static_cast<size_t>(ti.bytes) / sizeof(float);
        float* fp = out.as<float>();
        for (size_t i = 0; i < n; ++i) fp[i] += 1.0f;
    }
    return true;
}

bool load_mat(mtl::Context& ctx,
              const strata::artifact::StrataFileReader& reader,
              uint64_t sec1_off,
              uint64_t sec1_len,
              const strata::v2::V2Manifest& man,
              const std::string& hf_w_name,
              const std::string& gguf_w_name,
              const std::string& hf_b_name,
              const std::string& gguf_b_name,
              const std::map<int, mtl::Buffer>& rht_signs,
              bool allow_rht,
              V2MetalMatrix& out,
              std::string& err) {
    const auto* ti = find_v2_tensor(man, hf_w_name, gguf_w_name);
    if (!ti) { err = "v2 metal missing tensor: " + hf_w_name; return false; }
    if (ti->shape.size() != 2 || ti->shape[0] <= 0 || ti->shape[1] <= 0) {
        err = "v2 metal invalid 2D shape for " + ti->name;
        return false;
    }
    if (ti->code != -1 && ti->code != 0 && ti->code != 4 && ti->code != 8 &&
        ti->code != 11 && ti->code != 12 && ti->code != 13) {
        err = "v2 metal unsupported tensor code " + std::to_string(ti->code) + " for " + ti->name;
        return false;
    }
    const int rows = static_cast<int>(ti->shape[0]);
    const int cols = static_cast<int>(ti->shape[1]);
    uint64_t exp_bytes = 0;
    if (!expected_v2_matrix_bytes(ti->code, rows, cols, exp_bytes) || ti->bytes != exp_bytes) {
        err = "v2 metal byte size mismatch for " + ti->name;
        return false;
    }
    out = V2MetalMatrix{};
    out.code = ti->code;
    out.rows = rows;
    out.cols = cols;
    out.use_rht = allow_rht && man.odce8_rht && strata::v2::is_odce8_rht_code(ti->code);
    if (strata::v2::is_odce8_rht_code(ti->code) && !out.use_rht) {
        err = "v2 metal ODCE8 matrix " + ti->name + " requires RHT enabled";
        return false;
    }
    if (out.use_rht) {
        if ((rows % 256) != 0 || (cols % 256) != 0) {
            err = "v2 metal RHT matrix " + ti->name + " requires rows and cols % 256 == 0";
            return false;
        }
        if (!rht_signs.count(cols) || !rht_signs.count(rows)) {
            err = "v2 metal missing odce8.rht_signs for " + ti->name;
            return false;
        }
    }
    if (!upload_tensor(ctx, reader, sec1_off, sec1_len, *ti, false, out.buf, err)) return false;
    if (!hf_b_name.empty()) {
        if (const auto* bi = find_v2_tensor(man, hf_b_name, gguf_b_name)) {
            if (bi->code != -1 || bi->shape.size() != 1 || bi->shape[0] != rows ||
                bi->bytes != static_cast<uint64_t>(rows) * sizeof(float)) {
                err = "v2 metal invalid bias tensor " + bi->name;
                return false;
            }
            if (!upload_tensor(ctx, reader, sec1_off, sec1_len, *bi, false, out.bias, err)) return false;
        }
    }
    out.valid = true;
    return true;
}

bool load_norm(mtl::Context& ctx,
               const strata::artifact::StrataFileReader& reader,
               uint64_t sec1_off,
               uint64_t sec1_len,
               const strata::v2::V2Manifest& man,
               const std::string& hf_name,
               const std::string& gguf_name,
               int expected_dim,
               bool plus1,
               bool required,
               mtl::Buffer& out,
               std::string& err) {
    const auto* t = find_v2_tensor(man, hf_name, gguf_name);
    if (!t) {
        if (required) { err = "v2 metal missing norm tensor: " + hf_name; return false; }
        return true;
    }
    if (t->code != -1 || t->shape.size() != 1 ||
        (expected_dim > 0 && t->shape[0] != expected_dim) ||
        t->bytes != static_cast<uint64_t>(t->shape[0]) * sizeof(float)) {
        err = "v2 metal invalid norm tensor: " + t->name;
        return false;
    }
    return upload_tensor(ctx, reader, sec1_off, sec1_len, *t, plus1, out, err);
}

std::vector<int> parse_csv_ids(const std::string& s) {
    std::vector<int> v;
    const char* p = s.c_str();
    while (*p) {
        while (*p == ' ' || *p == ',' || *p == '\t' || *p == '\r' || *p == '\n') ++p;
        if (!*p) break;
        char* end = nullptr;
        long x = std::strtol(p, &end, 10);
        if (end == p) break;
        v.push_back(static_cast<int>(x));
        p = end;
    }
    return v;
}

}  // namespace

bool V2MetalEngine::compile_kernels_(std::string& err) {
    const char* env_dir = std::getenv("STRATA_METAL_KERNELS");
    const std::string kdir = (env_dir && env_dir[0]) ? env_dir : STRATA_METAL_KERNELS_DEFAULT;
    std::vector<std::string> files = {
        kdir + "/sk_codes.metal",
        kdir + "/v2_odce8.metal",
    };
    lib_ = ctx_.compile_try(files, "", false, &err);
    if (lib_ < 0) return false;

    p_embed_f16_      = ctx_.pipeline(lib_, "v2_embed_f16");
    p_embed_s8k_      = ctx_.pipeline(lib_, "v2_embed_s8k");
    p_rmsnorm_        = ctx_.pipeline(lib_, "v2_rmsnorm");
    p_rmsnorm_nw_     = ctx_.pipeline(lib_, "v2_rmsnorm_noweight");
    p_scale_          = ctx_.pipeline(lib_, "v2_scale_f32");
    p_add_bias_       = ctx_.pipeline(lib_, "v2_add_bias_f32");
    p_add_            = ctx_.pipeline(lib_, "v2_add_f32");
    p_act_mul_        = ctx_.pipeline(lib_, "v2_act_mul_f32");
    p_sig_mul_        = ctx_.pipeline(lib_, "v2_sigmoid_mul_inplace");
    p_softcap_        = ctx_.pipeline(lib_, "v2_scale_softcap_f32");
    p_argmax_         = ctx_.pipeline(lib_, "v2_argmax_f32");
    p_rht_b256_       = ctx_.pipeline(lib_, "v2_rht_b256_f32");
    p_f16_lin_        = ctx_.pipeline(lib_, "v2_f16_linear");
    p_f32_lin_        = ctx_.pipeline(lib_, "v2_f32_linear");
    p_qk_norm_rope_kv_ = ctx_.pipeline(lib_, "v2_qk_norm_rope_kv_write");
    p_gqa_attn_       = ctx_.pipeline(lib_, "v2_gqa_attn");

    for (int c : {4, 8, 11, 12, 13}) {
        p_gemv1_[c]  = ctx_.pipeline(lib_, "sk_gemv_" + std::to_string(c) + "_1");
        p_gemv4_[c]  = ctx_.pipeline(lib_, "sk_gemv_" + std::to_string(c) + "_4");
        p_gemv16_[c] = ctx_.pipeline(lib_, "sk_gemv_" + std::to_string(c) + "_16");
        p_gemm_[c]   = ctx_.pipeline(lib_, "v2_sk_gemm_" + std::to_string(c));
    }
    return true;
}

bool V2MetalEngine::load(const std::string& path, const V2MetalOptions& opts, std::string& err) {
    opts_ = opts;
    strata::artifact::StrataFileReader reader;
    if (!reader.open(path, err)) return false;

    if (!strata::v2::parse_v2_manifest(reader.manifest_json(), man_, err)) return false;
    if (man_.arch.attn_type != "gqa") {
        err = "v2 metal runtime currently supports Dense GQA (attn_type=gqa); got " + man_.arch.attn_type;
        return false;
    }
    if (man_.arch.is_moe) {
        err = "v2 metal runtime currently supports Dense models (is_moe=false)";
        return false;
    }
    if (man_.arch.head_dim <= 0 || man_.arch.head_dim > 256) {
        err = "v2 metal runtime supports head_dim in [1, 256]; got " + std::to_string(man_.arch.head_dim);
        return false;
    }

    const uint64_t sec1_off = reader.header().sections[1].file_offset;
    const uint64_t sec1_len = reader.header().sections[1].byte_length;
    if (sec1_len == 0) {
        err = "v2 model missing section 1 (weights)";
        return false;
    }
    if (!compile_kernels_(err)) return false;

    // Load RHT sign vectors (odce8.rht_signs.<dim>)
    for (const auto& t : man_.trunk_tensors) {
        const std::string pfx = "odce8.rht_signs.";
        if (t.name.rfind(pfx, 0) == 0) {
            const int dim = static_cast<int>(std::strtol(t.name.c_str() + pfx.size(), nullptr, 10));
            if (dim <= 0 || (dim % 256) != 0 || t.code != -2 || t.bytes != static_cast<uint64_t>(dim)) {
                err = "v2 metal invalid RHT sign tensor: " + t.name;
                return false;
            }
            mtl::Buffer sb;
            if (!upload_tensor(ctx_, reader, sec1_off, sec1_len, t, false, sb, err)) return false;
            const int8_t* sp = sb.as<int8_t>();
            for (int i = 0; i < dim; ++i) {
                if (sp[i] != 1 && sp[i] != -1) {
                    err = "v2 metal invalid RHT sign value (!= +-1) in " + t.name;
                    return false;
                }
            }
            rht_signs_[dim] = std::move(sb);
        }
    }

    const auto& a = man_.arch;
    const bool plus1 = a.is_rmsnorm_plus1();
    if (!load_mat(ctx_, reader, sec1_off, sec1_len, man_,
                  "model.embed_tokens.weight", "tok_embd.weight", "", "",
                  rht_signs_, false, embed_, err)) return false;
    if (!load_norm(ctx_, reader, sec1_off, sec1_len, man_,
                   "model.norm.weight", "output_norm.weight", a.hidden_size,
                   plus1 && a.final_norm_plus1, true, output_norm_, err)) return false;
    if (a.tie_word_embeddings || !find_v2_tensor(man_, "lm_head.weight", "output.weight")) {
        lm_head_tied_ = true;
    } else {
        lm_head_tied_ = false;
        if (!load_mat(ctx_, reader, sec1_off, sec1_len, man_,
                      "lm_head.weight", "output.weight", "", "",
                      rht_signs_, true, lm_head_, err)) return false;
    }

    layers_.resize(static_cast<size_t>(a.n_layers));
    const int kv_fmt = opts_.kv_format;
    for (int il = 0; il < a.n_layers; ++il) {
        auto& lw = layers_[static_cast<size_t>(il)];
        const std::string hp = "model.layers." + std::to_string(il) + ".";
        const std::string gp = "blk." + std::to_string(il) + ".";
        if (!load_mat(ctx_, reader, sec1_off, sec1_len, man_,
                      hp + "self_attn.q_proj.weight", gp + "attn_q.weight",
                      hp + "self_attn.q_proj.bias", gp + "attn_q.bias",
                      rht_signs_, true, lw.q_proj, err)) return false;
        if (!load_mat(ctx_, reader, sec1_off, sec1_len, man_,
                      hp + "self_attn.k_proj.weight", gp + "attn_k.weight",
                      hp + "self_attn.k_proj.bias", gp + "attn_k.bias",
                      rht_signs_, true, lw.k_proj, err)) return false;
        if (!load_mat(ctx_, reader, sec1_off, sec1_len, man_,
                      hp + "self_attn.v_proj.weight", gp + "attn_v.weight",
                      hp + "self_attn.v_proj.bias", gp + "attn_v.bias",
                      rht_signs_, true, lw.v_proj, err)) return false;
        if (a.attn_gate) {
            if (!load_mat(ctx_, reader, sec1_off, sec1_len, man_,
                          hp + "self_attn.gate_proj.weight", gp + "attn_gate.weight", "", "",
                          rht_signs_, true, lw.attn_gate_proj, err)) return false;
        }
        if (!load_mat(ctx_, reader, sec1_off, sec1_len, man_,
                      hp + "self_attn.o_proj.weight", gp + "attn_output.weight",
                      hp + "self_attn.o_proj.bias", gp + "attn_output.bias",
                      rht_signs_, true, lw.o_proj, err)) return false;
        if (!load_mat(ctx_, reader, sec1_off, sec1_len, man_,
                      hp + "mlp.gate_proj.weight", gp + "ffn_gate.weight", "", "",
                      rht_signs_, true, lw.gate_proj, err)) return false;
        if (!load_mat(ctx_, reader, sec1_off, sec1_len, man_,
                      hp + "mlp.up_proj.weight", gp + "ffn_up.weight", "", "",
                      rht_signs_, true, lw.up_proj, err)) return false;
        if (!load_mat(ctx_, reader, sec1_off, sec1_len, man_,
                      hp + "mlp.down_proj.weight", gp + "ffn_down.weight", "", "",
                      rht_signs_, true, lw.down_proj, err)) return false;

        if (!load_norm(ctx_, reader, sec1_off, sec1_len, man_,
                       hp + "input_layernorm.weight", gp + "attn_norm.weight",
                       a.hidden_size, plus1, true, lw.input_norm, err)) return false;
        if (!load_norm(ctx_, reader, sec1_off, sec1_len, man_,
                       hp + "pre_feedforward_layernorm.weight", gp + "ffn_norm.weight",
                       a.hidden_size, plus1, false, lw.pre_ffn_norm, err)) return false;
        if (!load_norm(ctx_, reader, sec1_off, sec1_len, man_,
                       hp + "post_attention_layernorm.weight", gp + "post_attention_norm.weight",
                       a.hidden_size, plus1, a.post_norm || !lw.pre_ffn_norm.handle, lw.post_attn_norm, err)) return false;
        if (!load_norm(ctx_, reader, sec1_off, sec1_len, man_,
                       hp + "post_feedforward_layernorm.weight", gp + "post_ffw_norm.weight",
                       a.hidden_size, plus1, a.post_norm && lw.pre_ffn_norm.handle, lw.post_ffn_norm, err)) return false;
        if (!load_norm(ctx_, reader, sec1_off, sec1_len, man_,
                       hp + "self_attn.q_norm.weight", gp + "attn_q_norm.weight",
                       a.head_dim, plus1 && a.qk_norm_plus1, a.qk_norm, lw.q_norm, err)) return false;
        if (!load_norm(ctx_, reader, sec1_off, sec1_len, man_,
                       hp + "self_attn.k_norm.weight", gp + "attn_k_norm.weight",
                       a.head_dim, plus1 && a.qk_norm_plus1, a.qk_norm, lw.k_norm, err)) return false;

        const bool has_sw = a.layer_has_sliding_window(il);
        lw.kv_cap = has_sw ? std::min(opts_.max_ctx, a.sliding_window + opts_.max_tokens) : opts_.max_ctx;
        const size_t n_vec = static_cast<size_t>(lw.kv_cap) * static_cast<size_t>(a.n_kv_heads);
        const size_t kv_bytes = (kv_fmt == 0) ? (n_vec * a.head_dim * 2)
                              : (kv_fmt == 1) ? (n_vec * a.head_dim)
                              : (n_vec * (a.head_dim / 32) * 18);
        lw.kv_k = ctx_.alloc(kv_bytes);
        lw.kv_v = ctx_.alloc(kv_bytes);
        if (kv_fmt == 1) {
            lw.kv_k_sc = ctx_.alloc(n_vec * 2);
            lw.kv_v_sc = ctx_.alloc(n_vec * 2);
        }
    }

    const size_t mt = static_cast<size_t>(opts_.max_tokens);
    const size_t H = static_cast<size_t>(a.hidden_size);
    const size_t Q = static_cast<size_t>(a.n_heads) * a.head_dim;
    const size_t KV = static_cast<size_t>(a.n_kv_heads) * a.head_dim;
    const size_t I = static_cast<size_t>(a.intermediate_size);
    const size_t max_dim = std::max({H, Q, I});

    d_ids_       = ctx_.alloc(mt * sizeof(int32_t));
    d_pos_       = ctx_.alloc(sizeof(int32_t));
    d_argmax_    = ctx_.alloc(sizeof(int32_t));
    d_h_         = ctx_.alloc(mt * H * sizeof(float));
    d_x_         = ctx_.alloc(mt * H * sizeof(float));
    d_q_         = ctx_.alloc(mt * Q * sizeof(float));
    d_k_         = ctx_.alloc(mt * KV * sizeof(float));
    d_v_         = ctx_.alloc(mt * KV * sizeof(float));
    d_attn_gate_ = ctx_.alloc(mt * Q * sizeof(float));
    d_attn_      = ctx_.alloc(mt * Q * sizeof(float));
    d_o_         = ctx_.alloc(mt * H * sizeof(float));
    d_gate_      = ctx_.alloc(mt * I * sizeof(float));
    d_up_        = ctx_.alloc(mt * I * sizeof(float));
    d_act_       = ctx_.alloc(mt * I * sizeof(float));
    d_ffn_       = ctx_.alloc(mt * H * sizeof(float));
    d_rot_       = ctx_.alloc(mt * max_dim * sizeof(float));
    d_logits_    = ctx_.alloc(static_cast<size_t>(a.vocab_size) * sizeof(float));
    pos_ = 0;
    return true;
}

void V2MetalEngine::reset() {
    pos_ = 0;
}

void V2MetalEngine::encode_linear_(std::vector<mtl::Dispatch>& ds, const V2MetalMatrix& m,
                                   const mtl::Buffer& x, const mtl::Buffer& x_rot,
                                   int n, mtl::Buffer& out) {
    const mtl::Buffer* src = &x;
    if (m.use_rht) {
        auto it = rht_signs_.find(m.cols);
        if (it != rht_signs_.end()) {
            ds.push_back({&p_rht_b256_,
                          {mtl::Arg::B(x), mtl::Arg::B(it->second), mtl::Arg::B(x_rot),
                           mtl::Arg::V<int32_t>(m.cols), mtl::Arg::V<int32_t>(0)},
                          {static_cast<uint32_t>(m.cols / 256), static_cast<uint32_t>(n), 1},
                          {256, 1, 1}});
            src = &x_rot;
        }
    }
    if (m.code == -1) {
        ds.push_back({&p_f32_lin_,
                      {mtl::Arg::B(m.buf), mtl::Arg::B(*src), mtl::Arg::B(out),
                       mtl::Arg::V<int32_t>(m.rows), mtl::Arg::V<int32_t>(m.cols), mtl::Arg::V<int32_t>(n)},
                      {static_cast<uint32_t>((m.rows + 3) / 4), static_cast<uint32_t>(n), 1},
                      {128, 1, 1}});
    } else if (m.code == 0) {
        ds.push_back({&p_f16_lin_,
                      {mtl::Arg::B(m.buf), mtl::Arg::B(*src), mtl::Arg::B(out),
                       mtl::Arg::V<int32_t>(m.rows), mtl::Arg::V<int32_t>(m.cols), mtl::Arg::V<int32_t>(n)},
                      {static_cast<uint32_t>((m.rows + 3) / 4), static_cast<uint32_t>(n), 1},
                      {128, 1, 1}});
    } else if (n >= 8 && (m.cols % 256) == 0 && p_gemm_.count(m.code)) {
        ds.push_back({&p_gemm_.at(m.code),
                      {mtl::Arg::B(m.buf), mtl::Arg::B(*src), mtl::Arg::B(out),
                       mtl::Arg::V<int32_t>(m.rows), mtl::Arg::V<int32_t>(m.cols), mtl::Arg::V<int32_t>(n),
                       mtl::Arg::V<int32_t>(m.rows), mtl::Arg::V<int32_t>(0)},
                      {static_cast<uint32_t>((m.rows + 31) / 32), static_cast<uint32_t>((n + 31) / 32), 1},
                      {128, 1, 1}});
    } else {
        const int nt = (n >= 16) ? 16 : (n >= 4 ? 4 : 1);
        const auto& pipe = (nt == 16) ? p_gemv16_.at(m.code) : (nt == 4 ? p_gemv4_.at(m.code) : p_gemv1_.at(m.code));
        ds.push_back({&pipe,
                      {mtl::Arg::B(m.buf), mtl::Arg::B(*src), mtl::Arg::B(out),
                       mtl::Arg::V<int32_t>(m.rows), mtl::Arg::V<int32_t>(m.cols), mtl::Arg::V<int32_t>(n),
                       mtl::Arg::V<int32_t>(m.rows), mtl::Arg::V<int32_t>(0)},
                      {static_cast<uint32_t>((m.rows + 3) / 4), static_cast<uint32_t>((n + nt - 1) / nt), 1},
                      {128, 1, 1}});
    }
    if (m.use_rht) {
        auto it_out = rht_signs_.find(m.rows);
        if (it_out != rht_signs_.end() && (m.rows % 256) == 0) {
            ds.push_back({&p_rht_b256_,
                          {mtl::Arg::B(out), mtl::Arg::B(it_out->second), mtl::Arg::B(out),
                           mtl::Arg::V<int32_t>(m.rows), mtl::Arg::V<int32_t>(1)},
                          {static_cast<uint32_t>(m.rows / 256), static_cast<uint32_t>(n), 1},
                          {256, 1, 1}});
        }
    }
    if (m.bias.handle) {
        const int tot = n * m.rows;
        ds.push_back({&p_add_bias_,
                      {mtl::Arg::B(out), mtl::Arg::B(m.bias), mtl::Arg::V<int32_t>(n), mtl::Arg::V<int32_t>(m.rows)},
                      {static_cast<uint32_t>((tot + 255) / 256), 1, 1},
                      {256, 1, 1}});
    }
}

bool V2MetalEngine::forward(const std::vector<int>& ids, std::vector<float>& logits_out,
                            int* argmax_out, std::string& err) {
    const int n = static_cast<int>(ids.size());
    if (n <= 0 || n > opts_.max_tokens) {
        err = "v2 metal forward token count out of range";
        return false;
    }
    if (pos_ + n > opts_.max_ctx) {
        err = "v2 metal context limit exceeded";
        return false;
    }
    const auto& a = man_.arch;
    for (int id : ids) {
        if (id < 0 || id >= a.vocab_size) {
            err = "v2 metal token id out of range: " + std::to_string(id);
            return false;
        }
    }
    const int H = a.hidden_size;
    const int Q = a.n_heads * a.head_dim;
    const int I = a.intermediate_size;
    const int act_type = a.is_geglu() ? 1 : 0;
    const float eps = a.rms_norm_eps;
    const float peps = a.effective_post_norm_eps();

    std::memcpy(d_ids_.ptr, ids.data(), static_cast<size_t>(n) * sizeof(int32_t));
    *d_pos_.as<int32_t>() = pos_;

    std::vector<mtl::Dispatch> ds;
    ds.reserve(static_cast<size_t>(a.n_layers) * 18 + 8);

    const auto& emb_p = (embed_.code == 8) ? p_embed_s8k_ : p_embed_f16_;
    ds.push_back({&emb_p,
                  {mtl::Arg::B(embed_.buf), mtl::Arg::B(d_ids_), mtl::Arg::B(d_h_), mtl::Arg::V<int32_t>(H)},
                  {static_cast<uint32_t>(n), 1, 1}, {256, 1, 1}});
    if (a.embed_norm) {
        ds.push_back({&p_rmsnorm_nw_,
                      {mtl::Arg::B(d_h_), mtl::Arg::V<int32_t>(H), mtl::Arg::V<float>(eps)},
                      {static_cast<uint32_t>(n), 1, 1}, {256, 1, 1}});
    }
    if (a.embed_scale != 1.0f) {
        const int tot = n * H;
        ds.push_back({&p_scale_,
                      {mtl::Arg::B(d_h_), mtl::Arg::V<int32_t>(tot), mtl::Arg::V<float>(a.embed_scale)},
                      {static_cast<uint32_t>((tot + 255) / 256), 1, 1}, {256, 1, 1}});
    }

    for (int il = 0; il < a.n_layers; ++il) {
        const auto& lw = layers_[static_cast<size_t>(il)];
        ds.push_back({&p_rmsnorm_,
                      {mtl::Arg::B(d_h_), mtl::Arg::B(lw.input_norm), mtl::Arg::B(d_x_),
                       mtl::Arg::V<int32_t>(H), mtl::Arg::V<float>(eps)},
                      {static_cast<uint32_t>(n), 1, 1}, {256, 1, 1}});
        encode_linear_(ds, lw.q_proj, d_x_, d_rot_, n, d_q_);
        encode_linear_(ds, lw.k_proj, d_x_, d_rot_, n, d_k_);
        encode_linear_(ds, lw.v_proj, d_x_, d_rot_, n, d_v_);
        if (a.attn_gate && lw.attn_gate_proj.valid) {
            encode_linear_(ds, lw.attn_gate_proj, d_x_, d_rot_, n, d_attn_gate_);
        }

        AttnParams ap;
        ap.kv_cap = lw.kv_cap;
        ap.n = n;
        ap.nh = a.n_heads;
        ap.nkv = a.n_kv_heads;
        ap.hd = a.head_dim;
        ap.rope_dim = a.effective_rope_dim();
        ap.rms_eps = eps;
        ap.attn_scale = a.effective_attn_scale();
        ap.softcap = a.attn_logit_softcap;
        ap.sw = a.layer_has_sliding_window(il) ? a.sliding_window : 0;
        ap.kv_fmt = opts_.kv_format;
        ap.do_qk_norm = (a.qk_norm && lw.q_norm.handle && lw.k_norm.handle) ? 1 : 0;
        ap.do_rope = a.layer_is_nope(il) ? 0 : 1;
        ap.rp = make_rope_args(a, il);

        const mtl::Buffer& qn = lw.q_norm.handle ? lw.q_norm : lw.input_norm;
        const mtl::Buffer& kn = lw.k_norm.handle ? lw.k_norm : lw.input_norm;
        const mtl::Buffer& ks = lw.kv_k_sc.handle ? lw.kv_k_sc : lw.kv_k;
        const mtl::Buffer& vs = lw.kv_v_sc.handle ? lw.kv_v_sc : lw.kv_v;
        ds.push_back({&p_qk_norm_rope_kv_,
                      {mtl::Arg::B(d_q_), mtl::Arg::B(d_k_), mtl::Arg::B(d_v_),
                       mtl::Arg::B(qn), mtl::Arg::B(kn),
                       mtl::Arg::B(lw.kv_k), mtl::Arg::B(lw.kv_v),
                       mtl::Arg::B(ks), mtl::Arg::B(vs),
                       mtl::Arg::B(d_pos_), mtl::Arg::V<AttnParams>(ap)},
                      {static_cast<uint32_t>(n), static_cast<uint32_t>(a.n_heads + 2 * a.n_kv_heads), 1},
                      {32, 1, 1}});
        ds.push_back({&p_gqa_attn_,
                      {mtl::Arg::B(d_q_), mtl::Arg::B(lw.kv_k), mtl::Arg::B(lw.kv_v),
                       mtl::Arg::B(ks), mtl::Arg::B(vs),
                       mtl::Arg::B(d_attn_), mtl::Arg::B(d_pos_), mtl::Arg::V<AttnParams>(ap)},
                      {static_cast<uint32_t>(n), static_cast<uint32_t>(a.n_heads), 1},
                      {32, 1, 1}});
        if (a.attn_gate && lw.attn_gate_proj.valid) {
            const int tot = n * Q;
            ds.push_back({&p_sig_mul_,
                          {mtl::Arg::B(d_attn_), mtl::Arg::B(d_attn_gate_), mtl::Arg::V<int32_t>(tot)},
                          {static_cast<uint32_t>((tot + 255) / 256), 1, 1}, {256, 1, 1}});
        }
        encode_linear_(ds, lw.o_proj, d_attn_, d_rot_, n, d_o_);
        if (a.post_norm && lw.post_attn_norm.handle) {
            ds.push_back({&p_rmsnorm_,
                          {mtl::Arg::B(d_o_), mtl::Arg::B(lw.post_attn_norm), mtl::Arg::B(d_o_),
                           mtl::Arg::V<int32_t>(H), mtl::Arg::V<float>(peps)},
                          {static_cast<uint32_t>(n), 1, 1}, {256, 1, 1}});
        }
        ds.push_back({&p_add_,
                      {mtl::Arg::B(d_h_), mtl::Arg::B(d_o_), mtl::Arg::V<int32_t>(n * H)},
                      {static_cast<uint32_t>((n * H + 255) / 256), 1, 1}, {256, 1, 1}});

        const mtl::Buffer& ffn_norm = lw.pre_ffn_norm.handle ? lw.pre_ffn_norm : lw.post_attn_norm;
        ds.push_back({&p_rmsnorm_,
                      {mtl::Arg::B(d_h_), mtl::Arg::B(ffn_norm), mtl::Arg::B(d_x_),
                       mtl::Arg::V<int32_t>(H), mtl::Arg::V<float>(eps)},
                      {static_cast<uint32_t>(n), 1, 1}, {256, 1, 1}});
        encode_linear_(ds, lw.gate_proj, d_x_, d_rot_, n, d_gate_);
        encode_linear_(ds, lw.up_proj, d_x_, d_rot_, n, d_up_);
        ds.push_back({&p_act_mul_,
                      {mtl::Arg::B(d_gate_), mtl::Arg::B(d_up_), mtl::Arg::B(d_act_),
                       mtl::Arg::V<int32_t>(n * I), mtl::Arg::V<int32_t>(act_type)},
                      {static_cast<uint32_t>((n * I + 255) / 256), 1, 1}, {256, 1, 1}});
        encode_linear_(ds, lw.down_proj, d_act_, d_rot_, n, d_ffn_);
        if (a.post_norm && lw.post_ffn_norm.handle) {
            ds.push_back({&p_rmsnorm_,
                          {mtl::Arg::B(d_ffn_), mtl::Arg::B(lw.post_ffn_norm), mtl::Arg::B(d_ffn_),
                           mtl::Arg::V<int32_t>(H), mtl::Arg::V<float>(peps)},
                          {static_cast<uint32_t>(n), 1, 1}, {256, 1, 1}});
        }
        ds.push_back({&p_add_,
                      {mtl::Arg::B(d_h_), mtl::Arg::B(d_ffn_), mtl::Arg::V<int32_t>(n * H)},
                      {static_cast<uint32_t>((n * H + 255) / 256), 1, 1}, {256, 1, 1}});
    }

    const size_t last_off = static_cast<size_t>(n - 1) * H * sizeof(float);
    ds.push_back({&p_rmsnorm_,
                  {mtl::Arg::B(d_h_, last_off), mtl::Arg::B(output_norm_), mtl::Arg::B(d_x_),
                   mtl::Arg::V<int32_t>(H), mtl::Arg::V<float>(eps)},
                  {1, 1, 1}, {256, 1, 1}});
    const auto& head = lm_head_tied_ ? embed_ : lm_head_;
    encode_linear_(ds, head, d_x_, d_rot_, 1, d_logits_);
    if (a.logit_scale != 1.0f || a.final_logit_softcap > 0.0f) {
        const int V = a.vocab_size;
        ds.push_back({&p_softcap_,
                      {mtl::Arg::B(d_logits_), mtl::Arg::V<int32_t>(V),
                       mtl::Arg::V<float>(a.logit_scale), mtl::Arg::V<float>(a.final_logit_softcap)},
                      {static_cast<uint32_t>((V + 255) / 256), 1, 1}, {256, 1, 1}});
    }
    if (argmax_out) {
        ds.push_back({&p_argmax_,
                      {mtl::Arg::B(d_logits_), mtl::Arg::B(d_argmax_), mtl::Arg::V<int32_t>(a.vocab_size)},
                      {1, 1, 1}, {256, 1, 1}});
    }

    ctx_.run(ds, 1, false, true);
    pos_ += n;
    if (argmax_out) *argmax_out = *d_argmax_.as<int32_t>();
    if (!logits_out.empty()) {
        logits_out.resize(static_cast<size_t>(a.vocab_size));
        std::memcpy(logits_out.data(), d_logits_.ptr, static_cast<size_t>(a.vocab_size) * sizeof(float));
    }
    return true;
}

int run_v2_metal_cli(int argc, char** argv) {
    std::string model, ids_csv, kv = "fp16";
    int gen = 0, max_ctx = 8192, max_tokens = 256;
    bool info = false, verify = false;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto next = [&]() -> const char* { return (i + 1 < argc) ? argv[++i] : ""; };
        if (a == "--model") model = next();
        else if (a == "--ids") ids_csv = next();
        else if (a == "--gen") gen = static_cast<int>(std::strtol(next(), nullptr, 10));
        else if (a == "--max-ctx") max_ctx = static_cast<int>(std::strtol(next(), nullptr, 10));
        else if (a == "--max-tokens" || a == "--chunk") max_tokens = static_cast<int>(std::strtol(next(), nullptr, 10));
        else if (a == "--kv") kv = next();
        else if (a == "--info") info = true;
        else if (a == "--verify") verify = true;
    }
    if (model.empty()) {
        std::fprintf(stderr, "usage: strata-v2-metal --model PATH [--info] [--verify] [--ids 1,2,3 --gen N --max-ctx N --kv fp16|int8|q4]\n");
        return 2;
    }
    if (verify) {
        strata::artifact::StrataFileReader vr;
        std::string verr;
        if (!vr.open(model, verr) || !vr.verify_all_sections(verr)) {
            std::fprintf(stderr, "strata-v2-metal verify FAILED: %s\n", verr.c_str());
            return 1;
        }
        std::printf("strata-v2-metal sha256: all sections verified OK\n");
    }
    V2MetalOptions opts;
    opts.max_ctx = max_ctx;
    opts.max_tokens = max_tokens;
    opts.kv_format = (kv == "int8") ? 1 : (kv == "q4" ? 4 : 0);

    V2MetalEngine eng;
    std::string err;
    if (!eng.load(model, opts, err)) {
        std::fprintf(stderr, "strata-v2-metal: %s\n", err.c_str());
        return 1;
    }
    if (info) {
        const auto& m = eng.manifest();
        std::printf("strata-v2-metal device=%s model=%s layers=%d hidden=%d vocab=%d kv=%s\n",
                    eng.device_name().c_str(), m.model_name.c_str(), m.arch.n_layers,
                    m.arch.hidden_size, m.arch.vocab_size, kv.c_str());
        return 0;
    }
    auto ids = parse_csv_ids(ids_csv);
    if (ids.empty()) {
        std::fprintf(stderr, "strata-v2-metal: --ids is required\n");
        return 2;
    }
    std::vector<float> logits;
    int next_tok = 0;
    const size_t chunk_lim = static_cast<size_t>(std::max(1, opts.max_tokens));
    for (size_t done = 0; done < ids.size(); ) {
        const size_t n_chunk = std::min(chunk_lim, ids.size() - done);
        const bool is_last = (done + n_chunk == ids.size());
        std::vector<int> chunk(ids.begin() + static_cast<ptrdiff_t>(done),
                               ids.begin() + static_cast<ptrdiff_t>(done + n_chunk));
        if (!eng.forward(chunk, logits, is_last ? &next_tok : nullptr, err)) {
            std::fprintf(stderr, "strata-v2-metal prefill: %s\n", err.c_str());
            return 1;
        }
        done += n_chunk;
    }
    std::vector<int> out;
    for (int i = 0; i < gen; ++i) {
        out.push_back(next_tok);
        if (i + 1 < gen) {
            if (!eng.forward({next_tok}, logits, &next_tok, err)) {
                std::fprintf(stderr, "strata-v2-metal decode: %s\n", err.c_str());
                return 1;
            }
        }
    }
    for (size_t i = 0; i < out.size(); ++i) std::printf("%s%d", i ? "," : "", out[i]);
    std::printf("\n");
    return 0;
}

}  // namespace strata::v2_metal
