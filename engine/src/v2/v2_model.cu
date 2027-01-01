// src/v2/v2_model.cu - Streaming GPU loader for `.strata v2` Dense GQA models.
#include "v2_model.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <sstream>

#include "q4_odce8_dense.hpp"
#include "q4_odce8_v2.hpp"
#include "strata/artifact/strata_reader.hpp"
#if defined(STRATA_USE_SYCL)
#include "v2_sy_kernels.hpp"
#endif

namespace strata::v2 {
namespace {

#if !defined(STRATA_USE_SYCL)
// Converts d_y[r, row] (= W_kv_b[row, r]) into coalesced FP16 mla_w_kb[nh, R, nope] & mla_w_vb[nh, v_dim, R].
__global__ void k_v2_mla_split_kv_b(
        const float* __restrict__ dy, int nh, int R, int nope, int v_dim,
        uint16_t* __restrict__ w_kb, uint16_t* __restrict__ w_vb) {
    const int r = static_cast<int>(blockIdx.y);
    const int h = static_cast<int>(blockIdx.z);
    const int rows = nh * (nope + v_dim);
    const int head_base = h * (nope + v_dim);
    const float* src_r = dy + static_cast<size_t>(r) * rows + head_base;

    for (int d = threadIdx.x; d < nope; d += blockDim.x) {
        w_kb[(static_cast<size_t>(h) * R + r) * nope + d] = __half_as_ushort(__float2half(src_r[d]));
    }
    for (int v = threadIdx.x; v < v_dim; v += blockDim.x) {
        w_vb[(static_cast<size_t>(h) * v_dim + v) * R + r] = __half_as_ushort(__float2half(src_r[nope + v]));
    }
}
#endif

bool materialize_mla_kb_vb(
        const V2Matrix& kvb, int nh, int R, int nope, int v_dim,
        const std::map<int, int8_t*>& signs,
        std::vector<void*>& owned, uint64_t& vram_bytes,
        uint16_t*& out_kb, uint16_t*& out_vb, std::string& err) {
    const int rows = nh * (nope + v_dim);
    std::vector<float> h_eye(static_cast<size_t>(R) * R, 0.0f);
    for (int i = 0; i < R; ++i) h_eye[static_cast<size_t>(i) * R + i] = 1.0f;

    float *d_eye = nullptr, *d_xrot = nullptr, *d_yrot = nullptr, *d_y = nullptr;
    auto bail = [&](const std::string& msg) -> bool {
        if (d_eye) cudaFree(d_eye);
        if (d_xrot) cudaFree(d_xrot);
        if (d_yrot) cudaFree(d_yrot);
        if (d_y) cudaFree(d_y);
        err = msg;
        return false;
    };
    if (cudaMalloc(&d_eye, h_eye.size() * sizeof(float)) != cudaSuccess) return bail("mla eye malloc failed");
    if (cudaMemcpy(d_eye, h_eye.data(), h_eye.size() * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess) return bail("mla eye H2D failed");
    if (cudaMalloc(&d_y, static_cast<size_t>(R) * rows * sizeof(float)) != cudaSuccess) return bail("mla dy malloc failed");

    if (kvb.use_rht) {
        auto it_r = signs.find(R);
        auto it_o = signs.find(rows);
        if (it_r == signs.end() || it_o == signs.end()) return bail("mla kv_b_proj missing RHT signs");
        if (cudaMalloc(&d_xrot, h_eye.size() * sizeof(float)) != cudaSuccess) return bail("mla xrot malloc failed");
        if (cudaMalloc(&d_yrot, static_cast<size_t>(R) * rows * sizeof(float)) != cudaSuccess) return bail("mla yrot malloc failed");
        strata::q4lite::gpu::odce8_rht_b256(d_eye, it_r->second, d_xrot, R, R, 0, 0);
        strata::q4lite::gpu::odce8_dense_gemv_f32(static_cast<const uint8_t*>(kvb.p), kvb.code, rows, R, d_xrot, R, d_yrot, rows, false, 0);
        strata::q4lite::gpu::odce8_rht_b256(d_yrot, it_o->second, d_y, R, rows, 1, 0);
    } else if (kvb.code == 0) {
        strata::q4lite::gpu::odce8_dense_f16_linear(static_cast<const uint16_t*>(kvb.p), rows, R, d_eye, R, d_y, rows, false, 0);
    } else {
        strata::q4lite::gpu::odce8_dense_gemv_f32(static_cast<const uint8_t*>(kvb.p), kvb.code, rows, R, d_eye, R, d_y, rows, false, 0);
    }

    const size_t kb_bytes = static_cast<size_t>(nh) * R * nope * sizeof(uint16_t);
    const size_t vb_bytes = static_cast<size_t>(nh) * v_dim * R * sizeof(uint16_t);
    if (cudaMalloc(&out_kb, kb_bytes) != cudaSuccess) return bail("mla kb malloc failed");
    if (cudaMalloc(&out_vb, vb_bytes) != cudaSuccess) { cudaFree(out_kb); out_kb = nullptr; return bail("mla vb malloc failed"); }

#if defined(STRATA_USE_SYCL)
    syk::mla_split_kv_b(d_y, nh, R, nope, v_dim, out_kb, out_vb, nullptr);
#else
    const dim3 grid(1u, static_cast<unsigned>(R), static_cast<unsigned>(nh));
    k_v2_mla_split_kv_b<<<grid, 128, 0, 0>>>(d_y, nh, R, nope, v_dim, out_kb, out_vb);
#endif
    const cudaError_t se = cudaDeviceSynchronize();
    if (d_eye) cudaFree(d_eye);
    if (d_xrot) cudaFree(d_xrot);
    if (d_yrot) cudaFree(d_yrot);
    if (d_y) cudaFree(d_y);
    if (se != cudaSuccess) {
        cudaFree(out_kb); cudaFree(out_vb); out_kb = nullptr; out_vb = nullptr;
        err = std::string("mla split kv_b sync failed: ") + cudaGetErrorString(se);
        return false;
    }
    owned.push_back(out_kb);
    owned.push_back(out_vb);
    vram_bytes += kb_bytes + vb_bytes;
    return true;
}

bool expected_v2_matrix_bytes(int code, int rows, int cols, uint64_t& out_bytes) {
    if (rows <= 0 || cols <= 0) return false;
    const uint64_t r = static_cast<uint64_t>(rows);
    const uint64_t c = static_cast<uint64_t>(cols);
    switch (code) {
    case 0:  out_bytes = r * c * 2ull; return true;
    case 4:  if (cols % 256) return false; out_bytes = r * (c / 256ull) * 134ull; return true;
    case 8:  if (cols % 256) return false; out_bytes = r * (c / 256ull) * 262ull; return true;
    case 11: if (cols % 256) return false; out_bytes = r * (c / 256ull) * 70ull;  return true;
    case 12: if (cols % 256) return false; out_bytes = r * (c / 256ull) * 86ull;  return true;
    case 13: if (cols % 256) return false; out_bytes = r * (c / 256ull) * 102ull; return true;
    default: return false;
    }
}

bool alloc_and_upload(const strata::artifact::StrataFileReader& reader,
                      uint64_t sec1_off,
                      uint64_t sec1_len,
                      const V2TensorInfo& ti,
                      bool add_plus1_f32,
                      std::vector<uint8_t>& stage,
                      std::vector<void*>& owned,
                      uint64_t& vram_bytes,
                      void*& out_ptr,
                      std::string& err) {
    if (ti.bytes == 0) {
        out_ptr = nullptr;
        return true;
    }
    if (ti.offset > sec1_len || ti.bytes > sec1_len - ti.offset) {
        err = "v2 tensor " + ti.name + " exceeds Section 1 bounds";
        return false;
    }
    stage.resize(static_cast<size_t>(ti.bytes));
    if (!reader.read_at(sec1_off + ti.offset, stage.data(), static_cast<size_t>(ti.bytes), err)) {
        err = "read tensor " + ti.name + ": " + err;
        return false;
    }
    if (add_plus1_f32 && ti.code == -1) {
        const size_t n = static_cast<size_t>(ti.bytes) / sizeof(float);
        float* fp = reinterpret_cast<float*>(stage.data());
        for (size_t i = 0; i < n; ++i) fp[i] += 1.0f;
    }
    void* dev = nullptr;
    const cudaError_t ce = cudaMalloc(&dev, static_cast<size_t>(ti.bytes));
    if (ce != cudaSuccess) {
        err = "cudaMalloc(" + ti.name + ", " + std::to_string(ti.bytes) + " B): " + cudaGetErrorString(ce);
        return false;
    }
    const cudaError_t mc = cudaMemcpy(dev, stage.data(), static_cast<size_t>(ti.bytes), cudaMemcpyHostToDevice);
    if (mc != cudaSuccess) {
        cudaFree(dev);
        err = "cudaMemcpy(" + ti.name + "): " + cudaGetErrorString(mc);
        return false;
    }
    owned.push_back(dev);
    vram_bytes += ti.bytes;
    out_ptr = dev;
    return true;
}

bool alloc_and_upload_f32(const strata::artifact::StrataFileReader& reader,
                          uint64_t sec1_off,
                          uint64_t sec1_len,
                          const V2TensorInfo& ti,
                          std::vector<uint8_t>& stage,
                          std::vector<void*>& owned,
                          uint64_t& vram_bytes,
                          float*& out_ptr,
                          std::string& err) {
    if (ti.code != -1) {
        err = "expected F32 tensor for " + ti.name + ", got " + ti.format;
        return false;
    }
    void* dp = nullptr;
    if (!alloc_and_upload(reader, sec1_off, sec1_len, ti, false, stage, owned, vram_bytes, dp, err)) return false;
    out_ptr = static_cast<float*>(dp);
    return true;
}

bool load_matrix(const strata::artifact::StrataFileReader& reader,
                 uint64_t sec1_off,
                 uint64_t sec1_len,
                 const V2Manifest& man,
                 const std::string& w_name,
                 const std::string& b_name,
                 bool allow_rht,
                 std::vector<uint8_t>& stage,
                 std::vector<void*>& owned,
                 uint64_t& vram_bytes,
                 const std::map<int, int8_t*>& signs,
                 V2Matrix& out,
                 std::string& err) {
    const V2TensorInfo* ti = man.find_tensor(w_name);
    if (!ti) {
        err = "v2 model missing tensor: " + w_name;
        return false;
    }
    if (ti->shape.size() != 2 || ti->shape[0] <= 0 || ti->shape[1] <= 0) {
        err = "v2 matrix " + w_name + " expected valid positive rank-2 shape";
        return false;
    }
    if (ti->code != 0 && ti->code != 4 && ti->code != 8 &&
        ti->code != 11 && ti->code != 12 && ti->code != 13) {
        err = "v2 matrix " + w_name + " has unsupported format: " + ti->format;
        return false;
    }
    out = V2Matrix{};
    out.code = ti->code;
    out.rows = static_cast<int>(ti->shape[0]);
    out.cols = static_cast<int>(ti->shape[1]);
    out.bytes = ti->bytes;
    uint64_t exp_bytes = 0;
    if (!expected_v2_matrix_bytes(out.code, out.rows, out.cols, exp_bytes) || ti->bytes != exp_bytes) {
        err = "v2 matrix " + w_name + " byte size mismatch (got " + std::to_string(ti->bytes) +
              ", expected " + std::to_string(exp_bytes) + ")";
        return false;
    }
    out.use_rht = allow_rht && man.odce8_rht && is_odce8_rht_code(ti->code);
    if (is_odce8_rht_code(ti->code) && !out.use_rht) {
        err = "v2 matrix " + w_name + " uses quantized ODCE8 format '" + ti->format + "' without RHT enabled";
        return false;
    }
    if (out.code != 0 && (out.cols % 256) != 0) {
        err = "v2 matrix " + w_name + " format '" + ti->format + "' requires cols % 256 == 0, got " + std::to_string(out.cols);
        return false;
    }
    if (out.use_rht) {
        if ((out.rows % 256) != 0 || (out.cols % 256) != 0) {
            err = "v2 matrix " + w_name + " requires rows and cols % 256 == 0 for Block-256 RHT";
            return false;
        }
        if (signs.find(out.cols) == signs.end() || signs.find(out.rows) == signs.end()) {
            err = "v2 matrix " + w_name + " requires odce8.rht_signs for dims (" +
                  std::to_string(out.cols) + ", " + std::to_string(out.rows) + ")";
            return false;
        }
    }
    if (!alloc_and_upload(reader, sec1_off, sec1_len, *ti, false, stage, owned, vram_bytes, out.p, err)) {
        return false;
    }
    if (!b_name.empty()) {
        if (const V2TensorInfo* bi = man.find_tensor(b_name)) {
            if (bi->code != -1 || bi->shape.size() != 1 || bi->shape[0] != out.rows ||
                bi->bytes != static_cast<uint64_t>(out.rows) * sizeof(float)) {
                err = "v2 bias tensor " + b_name + " shape/size mismatch";
                return false;
            }
            void* bp = nullptr;
            if (!alloc_and_upload(reader, sec1_off, sec1_len, *bi, false, stage, owned, vram_bytes, bp, err)) {
                return false;
            }
            out.bias = static_cast<float*>(bp);
        }
    }
    return true;
}

bool load_opt_norm(const strata::artifact::StrataFileReader& reader,
                   uint64_t sec1_off,
                   uint64_t sec1_len,
                   const V2Manifest& man,
                   const std::string& name,
                   int expected_dim,
                   bool plus1,
                   bool required,
                   std::vector<uint8_t>& stage,
                   std::vector<void*>& owned,
                   uint64_t& vram_bytes,
                   float*& out,
                   std::string& err) {
    const V2TensorInfo* ti = man.find_tensor(name);
    if (!ti) {
        if (required) {
            err = "v2 model missing norm tensor: " + name;
            return false;
        }
        out = nullptr;
        return true;
    }
    if (ti->code != -1 || ti->shape.size() != 1 || ti->shape[0] <= 0 ||
        (expected_dim > 0 && ti->shape[0] != expected_dim) ||
        ti->bytes != static_cast<uint64_t>(ti->shape[0]) * sizeof(float)) {
        err = "v2 norm tensor " + name + " invalid format/shape/size";
        return false;
    }
    void* dp = nullptr;
    if (!alloc_and_upload(reader, sec1_off, sec1_len, *ti, plus1, stage, owned, vram_bytes, dp, err)) {
        return false;
    }
    out = static_cast<float*>(dp);
    return true;
}

}  // namespace

void V2Model::destroy() {
    if (!owned_allocs_.empty() || !owned_host_allocs_.empty()) {
        int prev = -1;
        cudaGetDevice(&prev);
        if (prev != device) cudaSetDevice(device);
        for (void* p : owned_allocs_) {
            if (p) cudaFree(p);
        }
        owned_allocs_.clear();
        for (void* p : owned_host_allocs_) {
            if (p) cudaFreeHost(p);
        }
        owned_host_allocs_.clear();
        if (prev >= 0 && prev != device) cudaSetDevice(prev);
    }
    rht_signs.clear();
    layers.clear();
    embed = V2Matrix{};
    embed_on_host = false;
    embed_host_buf.clear();
    embed_row_bytes = 0;
    lm_head = V2Matrix{};
    output_norm = nullptr;
    moe_slab_base = nullptr;
    moe_slab_bytes = 0;
    moe_slab_on_host = false;
    vram_bytes = 0;
}

bool V2Model::load(const std::string& path, int dev, std::string& err, int embed_host_mode) {
    destroy();
    device = dev;

    strata::artifact::StrataFileReader reader;
    if (!reader.open(path, err)) return false;
    file_bytes = reader.file_size();
    if (!parse_v2_manifest(reader.manifest_json(), man, err)) return false;

    const V2ArchSpec& a = man.arch;
    if (a.attn_type != "gqa" && a.attn_type != "mla") {
        err = "`.strata v2` supports attn_type=gqa|mla only; got " + a.attn_type;
        return false;
    }
    if (a.n_layers <= 0 || a.hidden_size <= 0 || a.n_heads <= 0) {
        err = "`.strata v2` invalid layer/attention geometry in manifest";
        return false;
    }
    if (a.attn_type == "gqa" && (a.n_kv_heads <= 0 || a.head_dim <= 0)) {
        err = "`.strata v2` invalid GQA geometry in manifest";
        return false;
    }
    if (man.odce8_rht && man.odce8_rht_block_size != 256) {
        err = "`.strata v2` requires odce8_rht_block_size == 256, got " + std::to_string(man.odce8_rht_block_size);
        return false;
    }
    if (a.rope_scale_kind() < 0) {
        err = "`.strata v2` unsupported rope_scaling_type: " + a.rope_scaling_type;
        return false;
    }
    if (a.is_moe) {
        if (a.n_experts <= 0 || a.n_experts > 512) {
            err = "`.strata v2` invalid n_experts (must be 1..512): " + std::to_string(a.n_experts);
            return false;
        }
        if (a.top_k <= 0 || a.top_k > a.n_experts) {
            err = "`.strata v2` invalid top_k: " + std::to_string(a.top_k);
            return false;
        }
        if (a.n_group < 0 || a.n_group > 64) {
            err = "`.strata v2` invalid n_group (must be 0..64): " + std::to_string(a.n_group);
            return false;
        }
        if ((a.hidden_size % 256) != 0 || (a.moe_intermediate_size % 256) != 0) {
            err = "`.strata v2` MoE requires hidden_size and moe_intermediate_size % 256 == 0";
            return false;
        }
    }
    if (a.attn_type == "mla" && (a.kv_lora_rank <= 0 || a.qk_nope_head_dim <= 0 || a.qk_rope_head_dim <= 0 || a.v_head_dim <= 0)) {
        err = "`.strata v2` invalid MLA geometry in manifest";
        return false;
    }

    if (cudaSetDevice(device) != cudaSuccess) {
        err = "cudaSetDevice(" + std::to_string(device) + ") failed";
        return false;
    }
    if (!strata::q4lite::gpu::dense_odce8_init(device)) {
        err = "dense_odce8_init failed";
        return false;
    }

    const uint64_t sec1_off = reader.header().sections[1].file_offset;
    const uint64_t sec1_len = reader.header().sections[1].byte_length;
    std::vector<uint8_t> stage;

    // 1. Load & validate all odce8.rht_signs.<dim> arrays (must be +-1)
    const std::string sign_prefix = "odce8.rht_signs.";
    for (const auto& ti : man.trunk_tensors) {
        if (ti.name.rfind(sign_prefix, 0) == 0 && ti.code == -2 && ti.shape.size() == 1) {
            const int64_t dim64 = ti.shape[0];
            if (dim64 <= 0 || (dim64 % 256) != 0 || ti.bytes != static_cast<uint64_t>(dim64) ||
                ti.offset > sec1_len || ti.bytes > sec1_len - ti.offset) {
                err = "v2 invalid RHT sign tensor bounds/shape: " + ti.name;
                destroy();
                return false;
            }
            const int dim = static_cast<int>(dim64);
            stage.resize(static_cast<size_t>(ti.bytes));
            if (!reader.read_at(sec1_off + ti.offset, stage.data(), static_cast<size_t>(ti.bytes), err)) {
                err = "read tensor " + ti.name + ": " + err;
                destroy();
                return false;
            }
            for (size_t i = 0; i < stage.size(); ++i) {
                const int8_t sv = static_cast<int8_t>(stage[i]);
                if (sv != 1 && sv != -1) {
                    err = "v2 invalid RHT sign value (!= +-1) in " + ti.name;
                    destroy();
                    return false;
                }
            }
            void* dp = nullptr;
            if (cudaMalloc(&dp, stage.size()) != cudaSuccess ||
                cudaMemcpy(dp, stage.data(), stage.size(), cudaMemcpyHostToDevice) != cudaSuccess) {
                if (dp) cudaFree(dp);
                err = "cudaMalloc/Memcpy failed for " + ti.name;
                destroy();
                return false;
            }
            owned_allocs_.push_back(dp);
            vram_bytes += ti.bytes;
            rht_signs[dim] = static_cast<int8_t*>(dp);
        }
    }

    // 2. Embeddings & output norm & lm_head
    const bool plus1 = a.is_rmsnorm_plus1();
    const bool can_host_embed = !a.tie_word_embeddings && (man.find_tensor("lm_head.weight") != nullptr);
    int eh_env = -1;
    if (const char* e = std::getenv("STRATA_V2_EMBED_HOST")) {
        if (e[0] == '1') eh_env = 1;
        else if (e[0] == '0') eh_env = 0;
    }
    const int eh_req = (embed_host_mode >= 0) ? embed_host_mode : eh_env;
    size_t free_b0 = 0, total_b0 = 0;
    cudaMemGetInfo(&free_b0, &total_b0);
    const bool auto_host_embed = can_host_embed && (file_bytes + (2ull << 30) > free_b0);
    embed_on_host = can_host_embed && (eh_req == 1 || (eh_req < 0 && auto_host_embed));
    if (embed_on_host) {
        const V2TensorInfo* eti = man.find_tensor("model.embed_tokens.weight");
        uint64_t exp_emb_b = 0;
        if (!eti || eti->shape.size() != 2 || eti->shape[0] <= 0 || eti->shape[1] != a.hidden_size ||
            (eti->code != 0 && eti->code != 8) ||
            !expected_v2_matrix_bytes(eti->code, static_cast<int>(eti->shape[0]), static_cast<int>(eti->shape[1]), exp_emb_b) ||
            eti->bytes != exp_emb_b ||
            eti->offset > sec1_len || eti->bytes > sec1_len - eti->offset) {
            err = "v2 model invalid embed_tokens tensor for host mode";
            destroy();
            return false;
        }
        embed = V2Matrix{};
        embed.code = eti->code;
        embed.rows = static_cast<int>(eti->shape[0]);
        embed.cols = static_cast<int>(eti->shape[1]);
        embed.bytes = eti->bytes;
        embed_row_bytes = static_cast<size_t>(eti->bytes) / static_cast<size_t>(embed.rows);
        embed_host_buf.resize(static_cast<size_t>(eti->bytes));
        if (!reader.read_at(sec1_off + eti->offset, embed_host_buf.data(), static_cast<size_t>(eti->bytes), err)) {
            err = "read host embed_tokens: " + err;
            destroy();
            return false;
        }
    } else {
        if (!load_matrix(reader, sec1_off, sec1_len, man, "model.embed_tokens.weight", "", false,
                         stage, owned_allocs_, vram_bytes, rht_signs, embed, err)) {
            destroy();
            return false;
        }
    }
    if (!load_opt_norm(reader, sec1_off, sec1_len, man, "model.norm.weight", a.hidden_size,
                       plus1 && a.final_norm_plus1, true,
                       stage, owned_allocs_, vram_bytes, output_norm, err)) {
        destroy();
        return false;
    }
    if (a.tie_word_embeddings || man.find_tensor("lm_head.weight") == nullptr) {
        lm_head = embed;
        lm_head_tied = true;
    } else {
        if (!load_matrix(reader, sec1_off, sec1_len, man, "lm_head.weight", "", false,
                         stage, owned_allocs_, vram_bytes, rht_signs, lm_head, err)) {
            destroy();
            return false;
        }
        lm_head_tied = false;
    }

    // 3. Per-layer weights, norms, routers & expert descriptors (loaded BEFORE Section 4 slabs so VRAM check sees true remaining free memory)
    const auto& exp_dir = reader.expert_directory();
    const auto& s4 = reader.header().sections[4];
    if (a.is_moe && (s4.byte_length == 0 || exp_dir.empty())) {
        err = "`.strata v2` MoE model missing Section 3/4 expert slabs";
        destroy();
        return false;
    }
    layers.resize(static_cast<size_t>(a.n_layers));
    int moe_layer_idx = 0;
    for (int il = 0; il < a.n_layers; ++il) {
        const std::string p = "model.layers." + std::to_string(il);
        V2LayerWeights& lw = layers[static_cast<size_t>(il)];

        auto lm = [&](const std::string& sub, bool has_bias, V2Matrix& dst) -> bool {
            return load_matrix(reader, sec1_off, sec1_len, man,
                               p + "." + sub + ".weight",
                               has_bias ? (p + "." + sub + ".bias") : "",
                               true, stage, owned_allocs_, vram_bytes, rht_signs, dst, err);
        };

        if (a.attn_type == "mla") {
            if (a.q_lora_rank > 0) {
                if (!lm("self_attn.q_a_proj", false, lw.q_a_proj) ||
                    !load_opt_norm(reader, sec1_off, sec1_len, man, p + ".self_attn.q_a_layernorm.weight",
                                   a.q_lora_rank, plus1, true,
                                   stage, owned_allocs_, vram_bytes, lw.q_a_norm, err) ||
                    !lm("self_attn.q_b_proj", false, lw.q_b_proj)) {
                    destroy();
                    return false;
                }
            } else {
                if (!lm("self_attn.q_proj", false, lw.q_proj)) {
                    destroy();
                    return false;
                }
            }
            V2Matrix kvb_tmp;
            if (!lm("self_attn.kv_a_proj_with_mqa", false, lw.kv_a_proj) ||
                !load_opt_norm(reader, sec1_off, sec1_len, man, p + ".self_attn.kv_a_layernorm.weight",
                               a.kv_lora_rank, plus1, true,
                               stage, owned_allocs_, vram_bytes, lw.kv_a_norm, err) ||
                !lm("self_attn.kv_b_proj", false, kvb_tmp) ||
                !lm("self_attn.o_proj", false, lw.o_proj)) {
                destroy();
                return false;
            }
            if (!materialize_mla_kb_vb(kvb_tmp, a.n_heads, a.kv_lora_rank, a.qk_nope_head_dim, a.v_head_dim,
                                       rht_signs, owned_allocs_, vram_bytes, lw.mla_w_kb, lw.mla_w_vb, err)) {
                destroy();
                return false;
            }
            // Free temporary kv_b_proj device buffer once absorbed into mla_w_kb/mla_w_vb
            if (kvb_tmp.p) {
                cudaFree(kvb_tmp.p);
                for (auto it = owned_allocs_.rbegin(); it != owned_allocs_.rend(); ++it) {
                    if (*it == kvb_tmp.p) { owned_allocs_.erase(std::next(it).base()); break; }
                }
                vram_bytes -= kvb_tmp.bytes;
            }
        } else {
            if (!lm("self_attn.q_proj", true, lw.q_proj) ||
                !lm("self_attn.k_proj", true, lw.k_proj) ||
                !lm("self_attn.v_proj", true, lw.v_proj) ||
                !lm("self_attn.o_proj", true, lw.o_proj)) {
                destroy();
                return false;
            }
            if (a.attn_gate) {
                if (!lm("self_attn.gate_proj", false, lw.attn_gate_proj)) {
                    destroy();
                    return false;
                }
            }
        }

        if (a.layer_is_moe(il)) {
            lw.is_moe = true;
            const std::string r_name = (a.family == "mixtral")
                ? (p + ".block_sparse_moe.gate.weight")
                : (p + ".mlp.gate.weight");
            const V2TensorInfo* rti = man.find_tensor(r_name);
            if (!rti || rti->shape.size() != 2 || rti->shape[0] != a.n_experts || rti->shape[1] != a.hidden_size ||
                rti->bytes != static_cast<uint64_t>(a.n_experts) * static_cast<uint64_t>(a.hidden_size) * sizeof(float)) {
                err = "v2 MoE layer missing or invalid router tensor: " + r_name;
                destroy();
                return false;
            }
            if (!alloc_and_upload_f32(reader, sec1_off, sec1_len, *rti, stage, owned_allocs_, vram_bytes, lw.router_w, err)) {
                destroy();
                return false;
            }
            if (const V2TensorInfo* bti = man.find_tensor(p + ".mlp.gate.e_score_correction_bias")) {
                if (bti->shape.size() != 1 || bti->shape[0] != a.n_experts ||
                    bti->bytes != static_cast<uint64_t>(a.n_experts) * sizeof(float)) {
                    err = "v2 MoE layer invalid router bias tensor for layer " + std::to_string(il);
                    destroy();
                    return false;
                }
                if (!alloc_and_upload_f32(reader, sec1_off, sec1_len, *bti, stage, owned_allocs_, vram_bytes, lw.exp_bias, err)) {
                    destroy();
                    return false;
                }
            }
            const size_t base_idx = static_cast<size_t>(moe_layer_idx) * a.n_experts;
            if (base_idx + static_cast<size_t>(a.n_experts) > exp_dir.size()) {
                err = "v2 MoE Section 3 directory too small for layer " + std::to_string(il);
                destroy();
                return false;
            }
            std::vector<strata::q4lite::gpu::V2ExpertDesc> h_descs(static_cast<size_t>(a.n_experts));
            lw.moe_gu_code_mask = 0;
            lw.moe_dn_code_mask = 0;
            for (int e = 0; e < a.n_experts; ++e) {
                const auto& ent = exp_dir[base_idx + static_cast<size_t>(e)];
                auto valid_code = [](uint8_t c) {
                    return c == 4 || c == 8 || c == 11 || c == 12 || c == 13;
                };
                if (!valid_code(ent.gu_code_id) || !valid_code(ent.dn_code_id)) {
                    err = "unsupported expert codec in layer " + std::to_string(il) + " expert " + std::to_string(e);
                    destroy();
                    return false;
                }
                if (ent.body_offset > s4.byte_length || ent.body_bytes > s4.byte_length - ent.body_offset || ent.dn_offset > ent.body_bytes) {
                    err = "invalid expert slab bounds in layer " + std::to_string(il) + " expert " + std::to_string(e);
                    destroy();
                    return false;
                }
                auto& d = h_descs[static_cast<size_t>(e)];
                d.gu_off = ent.body_offset;
                d.dn_off = ent.body_offset + ent.dn_offset;
                d.gu_code = ent.gu_code_id;
                d.dn_code = ent.dn_code_id;
                d.pad[0] = d.pad[1] = d.pad[2] = 0;
                lw.moe_gu_code_mask |= strata::q4lite::gpu::v2_code_bit(ent.gu_code_id);
                lw.moe_dn_code_mask |= strata::q4lite::gpu::v2_code_bit(ent.dn_code_id);
            }
            void* dp_desc = nullptr;
            const size_t desc_bytes = h_descs.size() * sizeof(strata::q4lite::gpu::V2ExpertDesc);
            if (cudaMalloc(&dp_desc, desc_bytes) != cudaSuccess ||
                cudaMemcpy(dp_desc, h_descs.data(), desc_bytes, cudaMemcpyHostToDevice) != cudaSuccess) {
                if (dp_desc) cudaFree(dp_desc);
                err = "upload MoE expert descriptors failed for layer " + std::to_string(il);
                destroy();
                return false;
            }
            owned_allocs_.push_back(dp_desc);
            vram_bytes += desc_bytes;
            lw.moe_descs = static_cast<strata::q4lite::gpu::V2ExpertDesc*>(dp_desc);

            if (a.n_shared_experts > 0 && man.find_tensor(p + ".mlp.shared_experts.gate_proj.weight") != nullptr) {
                if (!lm("mlp.shared_experts.gate_proj", false, lw.sh_gate_proj) ||
                    !lm("mlp.shared_experts.up_proj", false, lw.sh_up_proj) ||
                    !lm("mlp.shared_experts.down_proj", false, lw.sh_down_proj)) {
                    destroy();
                    return false;
                }
                lw.has_shared_exp = true;
            }
            ++moe_layer_idx;
        } else {
            if (!lm("mlp.gate_proj", false, lw.gate_proj) ||
                !lm("mlp.up_proj", false, lw.up_proj) ||
                !lm("mlp.down_proj", false, lw.down_proj)) {
                destroy();
                return false;
            }
        }

        if (!load_opt_norm(reader, sec1_off, sec1_len, man, p + ".input_layernorm.weight", a.hidden_size, plus1, true,
                           stage, owned_allocs_, vram_bytes, lw.input_norm, err) ||
            !load_opt_norm(reader, sec1_off, sec1_len, man, p + ".post_attention_layernorm.weight", a.hidden_size, plus1, true,
                           stage, owned_allocs_, vram_bytes, lw.post_attn_norm, err) ||
            !load_opt_norm(reader, sec1_off, sec1_len, man, p + ".pre_feedforward_layernorm.weight", a.hidden_size, plus1, false,
                           stage, owned_allocs_, vram_bytes, lw.pre_ffn_norm, err) ||
            !load_opt_norm(reader, sec1_off, sec1_len, man, p + ".post_feedforward_layernorm.weight", a.hidden_size, plus1, false,
                           stage, owned_allocs_, vram_bytes, lw.post_ffn_norm, err) ||
            !load_opt_norm(reader, sec1_off, sec1_len, man, p + ".self_attn.q_norm.weight", a.head_dim, plus1 && a.qk_norm_plus1, a.qk_norm,
                           stage, owned_allocs_, vram_bytes, lw.q_norm, err) ||
            !load_opt_norm(reader, sec1_off, sec1_len, man, p + ".self_attn.k_norm.weight", a.head_dim, plus1 && a.qk_norm_plus1, a.qk_norm,
                           stage, owned_allocs_, vram_bytes, lw.k_norm, err)) {
            destroy();
            return false;
        }
    }

    // 4. Section 4 expert slabs (placed LAST so free VRAM already accounts for all trunk tensors)
    if (a.is_moe) {
        moe_slab_bytes = s4.byte_length;
        size_t free_b = 0, total_b = 0;
        cudaMemGetInfo(&free_b, &total_b);
        const uint64_t reserve_b = std::max<uint64_t>(512ull << 20, total_b / 10);
        void* dev_slab = nullptr;
        const bool try_vram = (moe_slab_bytes + reserve_b < free_b);
        if (try_vram && cudaMalloc(&dev_slab, static_cast<size_t>(moe_slab_bytes)) == cudaSuccess) {
            moe_slab_base = static_cast<uint8_t*>(dev_slab);
            moe_slab_on_host = false;
            owned_allocs_.push_back(dev_slab);
            vram_bytes += moe_slab_bytes;
            constexpr size_t kChunk = 64ull << 20;
            stage.resize(std::min<size_t>(kChunk, static_cast<size_t>(moe_slab_bytes)));
            uint64_t off = 0;
            while (off < moe_slab_bytes) {
                const size_t n = static_cast<size_t>(std::min<uint64_t>(kChunk, moe_slab_bytes - off));
                if (!reader.read_at(s4.file_offset + off, stage.data(), n, err)) {
                    err = "read Section 4 slab: " + err;
                    destroy();
                    return false;
                }
                if (cudaMemcpy(moe_slab_base + off, stage.data(), n, cudaMemcpyHostToDevice) != cudaSuccess) {
                    err = "H2D Section 4 slab failed";
                    destroy();
                    return false;
                }
                off += n;
            }
        } else {
            void* host_slab = nullptr;
            if (cudaHostAlloc(&host_slab, static_cast<size_t>(moe_slab_bytes), cudaHostAllocMapped) != cudaSuccess) {
                err = "cudaHostAlloc fallback for Section 4 slab failed";
                destroy();
                return false;
            }
            if (!reader.read_at(s4.file_offset, host_slab, static_cast<size_t>(moe_slab_bytes), err)) {
                cudaFreeHost(host_slab);
                destroy();
                return false;
            }
            void* mapped_dev = nullptr;
            if (cudaHostGetDevicePointer(&mapped_dev, host_slab, 0) != cudaSuccess) {
                cudaFreeHost(host_slab);
                err = "cudaHostGetDevicePointer failed for Section 4 slab";
                destroy();
                return false;
            }
            owned_host_allocs_.push_back(host_slab);
            moe_slab_base = static_cast<uint8_t*>(mapped_dev);
            moe_slab_on_host = true;
        }
    }

    return true;
}

std::string V2Model::describe() const {
    const V2ArchSpec& a = man.arch;
    std::map<std::string, int> fmt_counts;
    for (const auto& ti : man.trunk_tensors) fmt_counts[ti.format]++;
    std::ostringstream os;
    os << "strata-v2: model=" << man.model_name
       << " tier=" << man.tier
       << " family=" << a.family
       << " layers=" << a.n_layers
       << " H=" << a.hidden_size
       << " I=" << a.intermediate_size;
    if (a.attn_type == "mla") {
        os << " attn=mla(nh=" << a.n_heads << ",q_lora=" << a.q_lora_rank
           << ",kv_lora=" << a.kv_lora_rank << ",nope=" << a.qk_nope_head_dim
           << ",rope=" << a.qk_rope_head_dim << ",v=" << a.v_head_dim << ")";
    } else {
        os << " heads=" << a.n_heads << "/" << a.n_kv_heads << "x" << a.head_dim;
    }
    if (a.is_moe) {
        os << " moe(E=" << a.n_experts << ",k=" << a.top_k << ",I=" << a.moe_intermediate_size
           << ",router=" << a.router_type << ",sh=" << a.n_shared_experts
           << ",slab=" << (static_cast<double>(moe_slab_bytes) / 1e6) << "MB/"
           << (moe_slab_on_host ? "host" : "vram") << ")";
    }
    os << " ffn=" << a.ffn_type
       << " norm=" << a.norm_type
       << " qk_norm=" << (a.qk_norm ? 1 : 0)
       << " post_norm=" << (a.post_norm ? 1 : 0)
       << " tied=" << (lm_head_tied ? 1 : 0)
       << " embed_host=" << (embed_on_host ? 1 : 0)
       << " attn_gate=" << (a.attn_gate ? 1 : 0)
       << " rht_b=" << (man.odce8_rht ? man.odce8_rht_block_size : 0)
       << " file=" << (static_cast<double>(file_bytes) / 1e9) << " GB"
       << " vram=" << (static_cast<double>(vram_bytes) / 1e9) << " GB"
       << " formats=[";
    bool first = true;
    for (const auto& kv : fmt_counts) {
        if (!first) os << ", ";
        first = false;
        os << kv.first << ":" << kv.second;
    }
    os << "]";
    return os.str();
}

}  // namespace strata::v2
