// src/q4lite/q4_engine.cu - see q4_engine.hpp
#include "q4_engine.hpp"
#include "q4_arch_switches.hpp"
#include "q4_hc_bf16_prefill.cuh"
#include "q4_batch_bw.hpp"
#include "q4_bw.hpp"
#include "q4_elastic.hpp"
#include "q4_lru_bw.hpp"
#include "q4_prefill_bw.hpp"
#include "q4_tree_bw.hpp"
#include "q4_verify_bw.hpp"
#include "q4_vhead_bw.hpp"

#include "q4_glue.hpp"
#include "q4_mixers.hpp"
#include "q4_loop.hpp"
#include "q4_hc.hpp"
#include "q4_moe.hpp"
#include "q4_router.hpp"
#include "q4_spec.hpp"
#include "q4_rdna23.hpp"
#include "q4_moe_cpu_rdna23.hpp"
#include "q4_specmoeoff.hpp"
#include "q4_halo.hpp"
#include "q4_sublayer_mega.cuh"
#include "ling32_kernels.hpp"
#include "strata/core/q4_arch_switch.hpp"
#include "strata/kernels/ngram.hpp"
#include "strata/kernels/mrope.hpp"
#include "strata/kernels/qsa_select.hpp"

#include <cuda_fp16.h>

#include <algorithm>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstring>
#include <functional>
#include <map>
#include <mutex>
#include <thread>

namespace strata::q4lite {

namespace L = strata::ling32::gpu;

namespace {
bool cu_ok(cudaError_t e, const char* what, std::string& err) {
    if (e == cudaSuccess) return true;
    err = std::string(what) + ": " + cudaGetErrorString(e);
    return false;
}
template <class T>
bool dalloc(T** p, size_t n, const char* what, std::string& err) {
    return cu_ok(cudaMalloc(reinterpret_cast<void**>(p), n * sizeof(T)), what, err);
}

#if !defined(STRATA_USE_HIP) && defined(CUDART_VERSION) && CUDART_VERSION >= 12040
// Zero-Doorbell device loop controller for cudaGraphConditionalHandle WHILE loop.
// state[5]: {0: n_emitted, 1: n_rounds, 2: total_accepted, 3: next_anchor, 4: hit_eos}
// params[4]: {0: max_new, 1: max_iters, 2: n_stop, 3: max_ctx}
__global__ void k_bw_cond_loop_step(cudaGraphConditionalHandle handle,
                                    const int32_t* __restrict__ d_win_toks,
                                    const int32_t* __restrict__ d_keep,
                                    const int32_t* __restrict__ d_next_anchor,
                                    int32_t* __restrict__ d_p0,
                                    const int32_t* __restrict__ d_stops,
                                    const int32_t* __restrict__ d_params,
                                    int32_t* __restrict__ d_state,
                                    int32_t* __restrict__ d_out,
                                    int out_cap,
                                    int N) {
    if (threadIdx.x != 0 || blockIdx.x != 0) return;
    const int keep       = max(1, min(*d_keep, N));
    const int next_anc   = *d_next_anchor;
    const int max_new    = d_params[0];
    const int max_iters  = d_params[1];
    const int n_stop     = d_params[2];
    const int max_ctx    = d_params[3];

    int emitted  = d_state[0];
    int rounds   = d_state[1] + 1;
    int tot_acc  = d_state[2] + keep;
    int hit_eos  = d_state[4];

    // Newly generated tokens in this round: d_win_toks[0..keep-1] (= target_argmax[win_slots[0..keep-1]]).
    for (int i = 0; i < keep; ++i) {
        if (hit_eos || emitted >= max_new) break;
        const int tok = d_win_toks[i];
        if (emitted < out_cap) d_out[emitted] = tok;
        ++emitted;
        for (int s = 0; s < n_stop; ++s) {
            if (tok == d_stops[s]) { hit_eos = 1; break; }
        }
    }

    const int new_p0 = (*d_p0) + keep;
    *d_p0 = new_p0;
    d_state[0] = emitted;
    d_state[1] = rounds;
    d_state[2] = tot_acc;
    d_state[3] = next_anc;
    d_state[4] = hit_eos;

    const unsigned int cont = (!hit_eos && emitted < max_new && rounds < max_iters && (new_p0 + N <= max_ctx)) ? 1u : 0u;
    cudaGraphSetConditional(handle, cont);
}
#endif

// the routed-expert math of one layer (KEXP's kernels: per-expert codes 1..8; xr is the FWHT-128 rotated input)
struct MoeScratch {
    gpu::GroupWork gw;
    int* ctr = nullptr;
    bool tc = false;          // tensor-core grouped kernels for batches of >= tc_min_n tokens
    int tc_min_n = 64, tc_mode = 0;
    unsigned tc_mask = 0;     // the expert codes of the model
    // STRATA_HALO_Q4 fast form (STRATA_HALO_Q4_ACTQ8, default on there): the per-pair kernels of 1..q8_max tokens run on Q8_1 activations (v_dot4: xr and the expert activations quantised)
    gpu::Q8Blk* q8x = nullptr;   // [q8_max][D / 64]
    gpu::Q8Blk* q8a = nullptr;   // [q8_max * top_k][I_moe / 64]
    int q8_max = 0;
};
// the codes of the loaded experts: the tensor-core kernels have codes 1 and 3..8 (code 2, or no experts loaded yet: the scalar grouped kernels)
bool tc_codes_ok(const GpuModel& m, MoeScratch& ms) {
    unsigned mask = 0;
    for (int code = 0; code < 16; ++code) if (m.has_code[code]) mask |= 1u << code;
    ms.tc_mask = mask;
    return mask != 0 && (mask & ~((1u << 1) | (1u << 3) | (1u << 4) | (1u << 5) | (1u << 6) | (1u << 7) | (1u << 8) | (1u << 9) | (1u << 10) | (1u << 11) | (1u << 12) | (1u << 13))) == 0;
}
void moe_routed(const GpuModel& m, MoeScratch& ms, int grouped_min_n, int il, int N, const int* d_idx, const float* d_xr, float* d_gu, float* d_act, float* d_ye, cudaStream_t s,
                const uint8_t* const* slab_override = nullptr, gpu::Q8Blk* d_xr_q8 = nullptr, gpu::Q8Blk* d_act_q8 = nullptr, bool xr_q8_ready = false) {
    const Q4Cfg& c = m.cfg;
    const int lb = il * c.n_exp;
    const int P = N * c.top_k;
    const uint8_t* const* slabs = slab_override ? slab_override : m.d_slab_ptrs;
    auto run_act = [&](void* out, bool out_q8) {
        if (m.odce8_rht) gpu::odce8_moe_act(d_gu, m.d_rht_signs_512, out, out_q8, N, c.top_k, c.I_moe, s);
        else gpu::moe_act(m.d_sec4, m.d_experts, lb, d_idx, d_gu, N, c.top_k, c.I_moe, 0.0f, false, out, out_q8, s, slabs);
    };
    static const bool use_fused = std::getenv("STRATA_Q4_FUSED") != nullptr;   // the three-kernel chain is faster at N = 1 (KEXP: 33-43 us vs 52-58 us)
    if (!m.odce8_rht && use_fused && N == 1 && gpu::moe_experts_fused_ok(c.top_k, c.D, c.I_moe)) {
        gpu::moe_experts_fused(m.d_sec4, m.d_experts, lb, d_idx, c.top_k, c.D, c.I_moe, d_xr, 0.0f, false, d_gu, d_ye, ms.ctr, slabs, s);
    } else if (grouped_min_n > 0 && ms.tc && N >= ms.tc_min_n && ms.gw.perm && tc_codes_ok(m, ms)) {
        gpu::grouped_tc_route(ms.gw, d_idx, P, s);
        gpu::grouped_tc_gu(ms.gw, m.d_sec4, m.d_experts, lb, slabs, P, c.top_k, c.D, c.I_moe, d_xr, d_gu, ms.tc_mode, ms.tc_mask, s);
        run_act(d_act, false);
        gpu::grouped_tc_dn(ms.gw, m.d_sec4, m.d_experts, lb, slabs, P, c.top_k, c.D, c.I_moe, d_act, d_ye, ms.tc_mode, ms.tc_mask, s);
    } else if (grouped_min_n > 0 && N >= grouped_min_n && ms.gw.perm) {
        gpu::grouped_route(ms.gw, d_idx, P, s);
        if (d_xr_q8 && d_act_q8) {
            if (!xr_q8_ready) gpu::quant_q8(d_xr, d_xr_q8, N, c.D, false, s);
            gpu::grouped_gu_q8(ms.gw, m.d_sec4, m.d_experts, lb, slabs, P, c.top_k, c.D, c.I_moe, d_xr_q8, d_gu, s, m.d_odce8_hot_gu, m.odce8_hot_bits);
            run_act(d_act_q8, true);
            gpu::grouped_dn_q8(ms.gw, m.d_sec4, m.d_experts, lb, slabs, P, c.top_k, c.D, c.I_moe, d_act_q8, d_ye, s, m.d_odce8_hot_dn, m.odce8_hot_bits);
        } else {
            gpu::grouped_gu(ms.gw, m.d_sec4, m.d_experts, lb, slabs, P, c.top_k, c.D, c.I_moe, d_xr, d_gu, s, m.d_odce8_hot_gu, m.odce8_hot_bits);
            run_act(d_act, false);
            gpu::grouped_dn(ms.gw, m.d_sec4, m.d_experts, lb, slabs, P, c.top_k, c.D, c.I_moe, d_act, d_ye, s, m.d_odce8_hot_dn, m.odce8_hot_bits);
        }
    } else if (d_xr_q8 && d_act_q8) {
        // Blackwell FAST mode (Defect B1 fix) or ODCE8 fused RHT-Q8: 72-byte Q8Blk __dp4a path for routed MoE decode
        if (!xr_q8_ready) gpu::quant_q8(d_xr, d_xr_q8, N, c.D, false, s);
        gpu::moe_gu(m.d_sec4, m.d_experts, lb, d_idx, N, c.top_k, c.n_exp, c.D, c.I_moe, d_xr_q8, true, d_gu, s, slabs, m.d_odce8_hot_gu, m.odce8_hot_bits);
        run_act(d_act_q8, true);
        gpu::moe_dn(m.d_sec4, m.d_experts, lb, d_idx, N, c.top_k, c.n_exp, c.D, c.I_moe, d_act_q8, true, d_ye, s, slabs, m.d_odce8_hot_dn, m.odce8_hot_bits);
    } else if (ms.q8_max > 0 && N <= ms.q8_max) {
        // STRATA_HALO_Q4 fast form (lossy, listed in HANDOFF.md): the rotated input and the expert activations as Q8_1 blocks, the dot products on v_dot4 (q4_moe.cu's Q8 = true kernels)
        if (!xr_q8_ready || m.odce8_rht) gpu::quant_q8(d_xr, ms.q8x, N, c.D, false, s);
        gpu::moe_gu(m.d_sec4, m.d_experts, lb, d_idx, N, c.top_k, c.n_exp, c.D, c.I_moe, ms.q8x, true, d_gu, s, slabs, m.d_odce8_hot_gu, m.odce8_hot_bits);
        run_act(ms.q8a, true);
        gpu::moe_dn(m.d_sec4, m.d_experts, lb, d_idx, N, c.top_k, c.n_exp, c.D, c.I_moe, ms.q8a, true, d_ye, s, slabs, m.d_odce8_hot_dn, m.odce8_hot_bits);
    } else {
        gpu::moe_gu(m.d_sec4, m.d_experts, lb, d_idx, N, c.top_k, c.n_exp, c.D, c.I_moe, d_xr, false, d_gu, s, slabs, m.d_odce8_hot_gu, m.odce8_hot_bits);
        run_act(d_act, false);
        gpu::moe_dn(m.d_sec4, m.d_experts, lb, d_idx, N, c.top_k, c.n_exp, c.D, c.I_moe, d_act, false, d_ye, s, slabs, m.d_odce8_hot_dn, m.odce8_hot_bits);
    }
}

// owner/gpu-rdna23: its moe_routed, unchanged but for the name, for the STRATA_RDNA23 layer path below (rdna23_check_device(dev).active only):
// the RDNA2 prefill grouping, the code-list TC route and the forced grouped pass for its CPU / staged experts.
void moe_routed_rdna23(const GpuModel& m, MoeScratch& ms, int grouped_min_n, int il, int N, const int* d_idx, const float* d_xr, float* d_gu, float* d_act, float* d_ye, cudaStream_t s,
                       const uint8_t* const* slab_ptrs = nullptr, bool rdna2_pf = false, bool tc_code_lists = false, bool force_grouped = false, const int* host_code_ntiles = nullptr,
                       int host_active_tiles = -1) {
    const Q4Cfg& c = m.cfg;
    const int lb = il * c.n_exp;
    const int P = N * c.top_k;
    const uint8_t* const* sp = slab_ptrs ? slab_ptrs : m.d_slab_ptrs;
    static const bool use_fused = std::getenv("STRATA_Q4_FUSED") != nullptr;   // the three-kernel chain is faster at N = 1 (KEXP: 33-43 us vs 52-58 us)
    if (!force_grouped && use_fused && N == 1 && gpu::moe_experts_fused_ok(c.top_k, c.D, c.I_moe)) {
        gpu::moe_experts_fused(m.d_sec4, m.d_experts, lb, d_idx, c.top_k, c.D, c.I_moe, d_xr, 0.0f, false, d_gu, d_ye, ms.ctr, sp, s);
    } else if (rdna2_pf && N >= 16 && ms.gw.perm) {
        gpu::rdna2_grouped_route(ms.gw, d_idx, m.d_experts, lb, sp, P, s);
        gpu::rdna2_grouped_gu(ms.gw, m.d_sec4, m.d_experts, lb, sp, P, c.top_k, c.D, c.I_moe, d_xr, d_gu, s, host_active_tiles);
        gpu::moe_act(m.d_sec4, m.d_experts, lb, d_idx, d_gu, N, c.top_k, c.I_moe, 0.0f, false, d_act, false, s, sp);
        gpu::rdna2_grouped_dn(ms.gw, m.d_sec4, m.d_experts, lb, sp, P, c.top_k, c.D, c.I_moe, d_act, d_ye, s, host_active_tiles);
    } else if (ms.tc && N >= ms.tc_min_n && ms.gw.perm && tc_codes_ok(m, ms)) {
        if (tc_code_lists) {
            gpu::grouped_tc_route_rdna23(ms.gw, d_idx, m.d_experts, lb, sp, P, s);
            if (host_code_ntiles) {
                for (int i = 0; i < 32; ++i) ms.gw.h_code_ntiles[i] = host_code_ntiles[i];
            }
        } else {
            gpu::grouped_tc_route(ms.gw, d_idx, P, s);
        }
        gpu::grouped_tc_gu(ms.gw, m.d_sec4, m.d_experts, lb, sp, P, c.top_k, c.D, c.I_moe, d_xr, d_gu, ms.tc_mode, ms.tc_mask, s);
        gpu::moe_act(m.d_sec4, m.d_experts, lb, d_idx, d_gu, N, c.top_k, c.I_moe, 0.0f, false, d_act, false, s, sp);
        gpu::grouped_tc_dn(ms.gw, m.d_sec4, m.d_experts, lb, sp, P, c.top_k, c.D, c.I_moe, d_act, d_ye, ms.tc_mode, ms.tc_mask, s);
    } else if ((force_grouped || (grouped_min_n > 0 && N >= grouped_min_n)) && ms.gw.perm) {
        gpu::grouped_route(ms.gw, d_idx, P, s);
        gpu::grouped_gu(ms.gw, m.d_sec4, m.d_experts, lb, sp, P, c.top_k, c.D, c.I_moe, d_xr, d_gu, s);
        gpu::moe_act(m.d_sec4, m.d_experts, lb, d_idx, d_gu, N, c.top_k, c.I_moe, 0.0f, false, d_act, false, s, sp);
        gpu::grouped_dn(ms.gw, m.d_sec4, m.d_experts, lb, sp, P, c.top_k, c.D, c.I_moe, d_act, d_ye, s);
    } else {
        gpu::moe_gu(m.d_sec4, m.d_experts, lb, d_idx, N, c.top_k, c.n_exp, c.D, c.I_moe, d_xr, false, d_gu, s, sp);
        gpu::moe_act(m.d_sec4, m.d_experts, lb, d_idx, d_gu, N, c.top_k, c.I_moe, 0.0f, false, d_act, false, s, sp);
        gpu::moe_dn(m.d_sec4, m.d_experts, lb, d_idx, N, c.top_k, c.n_exp, c.D, c.I_moe, d_act, false, d_ye, s, sp);
    }
}
// STRATA_Q4_TIMING=1: the host time of the PLE gather of single-token forwards (printed when the engine is destroyed)
double g_ple_ms = 0;
long g_ple_calls = 0;

int env_int(const char* name, int dflt) {
    const char* e = std::getenv(name);
    return e && e[0] ? std::atoi(e) : dflt;
}

// STRATA_HALO_Q4: the serve loop's finite_row check (every 97th logit) on the device, for the rows whose argmax is returned without the logits.  flag must be 0 before; grid rows, block 256.
__global__ void k_halo_finite97(const float* __restrict__ lg, int V, int* __restrict__ flag) {
    const float* r = lg + static_cast<size_t>(blockIdx.x) * V;
    for (int i = threadIdx.x * 97; i < V; i += blockDim.x * 97)
        if (!isfinite(r[i])) flag[0] = 1;
}

// STRATA_HALO_Q4 fast form: dequant Q8_0 PLE hot-seed rows on GPU directly into ple_emb (one block per head slot; seed_idx[b] < 0 leaves the host-gathered miss slot intact).
__global__ void k_halo_ple_seed_dequant(const uint8_t* __restrict__ q8_rows, int row_bytes, int head_dim, const int* __restrict__ seed_idx, float* __restrict__ ple_emb) {
    const int idx = seed_idx[blockIdx.x];
    if (idx < 0) return;
    const int d = threadIdx.x;
    if (d >= head_dim) return;
    const int b = d >> 5;
    const int l = d & 31;
    const uint8_t* bp = q8_rows + static_cast<size_t>(idx) * row_bytes + b * 34;
    const unsigned short dh = static_cast<unsigned short>(bp[0]) | (static_cast<unsigned short>(bp[1]) << 8);
    const float sc = __half2float(__ushort_as_half(dh));
    ple_emb[static_cast<size_t>(blockIdx.x) * head_dim + d] = sc * static_cast<float>(reinterpret_cast<const int8_t*>(bp + 2)[l]);
}

}  // namespace

struct Q4Engine::Impl {
    cudaStream_t s = nullptr, s2 = nullptr;   // s2: the shared expert runs beside the router and the routed experts
    cudaEvent_t ev_fork = nullptr, ev_join = nullptr;
    std::unique_ptr<Mixers> mix;
    std::unique_ptr<LoopAdapter> loop;   // opt.loop_passes >= 2
    bool loop_bypass = false;            // set_loop_bypass: the stock single pass
    float *loop_anchor = nullptr, *loop_mprev = nullptr;   // [max_tokens, hc*D]: the core's input state, the previous pass's exit state
    strata::kernels::PleTable* ple = nullptr;
    PleHash hash;
    int32_t ple_ctx[2];
    std::vector<int32_t> ids_hist;     // all tokens fed so far (PLE needs only the last two; kept for debugging)
    // device buffers
    int* d_ids = nullptr;
    float *h = nullptr, *hn = nullptr, *u = nullptr, *x = nullptr, *y = nullptr, *t = nullptr, *raw = nullptr;
    float *xr = nullptr, *x_rht = nullptr, *rlog = nullptr, *rw = nullptr, *sh_a = nullptr, *sh_y = nullptr, *sg = nullptr, *gu = nullptr, *act = nullptr, *ye = nullptr;
    int* ridx = nullptr;
    float *ple_emb = nullptr, *ple_key = nullptr, *ple_kn = nullptr, *ple_qn = nullptr, *ple_val = nullptr, *ple_gv = nullptr, *ple_gvn = nullptr, *ple_hist = nullptr, *ple_tmp = nullptr;
    // Phase 2 PR 2.4: Lifetime-aliased PLE/MoE scratch union slab (STRATA_Q4_SCRATCH_ALIAS) + BF16 HC residual (STRATA_Q4_HC_BF16)
    uint8_t* scratch_union = nullptr;
    bool scratch_aliased = false;
    uint16_t* h_bf16 = nullptr;
    float* hc_rstd = nullptr;
    float *lg = nullptr, *xlast = nullptr;
    int* d_argmax = nullptr;
    float* ple_snap = nullptr;         // speculative window: PLE conv history before the window
    int32_t ple_ctx_save[2] = {0, 0};
    int spec_pos0 = 0, spec_n = 0;
    bool spec_open = false;
    std::vector<int> spec_ids;
    // graph-based speculative windows (spec_launch): one verify graph and one commit graph per window size n = 2..64
    int* d_keep = nullptr;             // device: the accepted count of the last window
    int* d_p0 = nullptr;               // device: the position of the window's first token
    int h_p0 = 0;
    bool win_req = false, win_mode = false;
    int win_state[65] = {0};           // per n: 0 fresh, 1 warmed up (one eager window), 2 graphs captured
    cudaGraphExec_t gwin[65] = {nullptr}, gcom[65] = {nullptr}, gwin_fused[65] = {nullptr};
    int win_start_ctx[2] = {0, 0};
    // sampling windows (host accept): the verify graph without the accept kernel, the commit launched later with the host's keep
    bool win_sample = false;
    int win_n = 0;
    int win_stateS[65] = {0}, win_stateCS[65] = {0};
    cudaGraphExec_t gwinS[65] = {nullptr}, gcomS[65] = {nullptr};
    float *rot = nullptr, *trot = nullptr, *shr = nullptr, *ple_embr = nullptr;   // FWHT-128 domain copies (all dense S_K weights live in that domain)
    // embed_tokens on the host (12 GB cards): the S8_K rows of the N tokens are copied to d_embrows, embed_s8k then reads them with the ids 0..N-1 (d_iota)
    uint8_t *d_embrows = nullptr, *h_embstage = nullptr;
    const uint8_t* d_h_embed = nullptr;   // UVA device alias of model.h_embed (used only by DFlash2 tree windows when ids == nullptr)
    int* d_iota = nullptr;
    size_t embrow_bytes = 0;
    MoeScratch moe;
    int32_t* d_mrope = nullptr;                 // --vision: the device table [max_ctx][3] of M-RoPE (t, h, w) per cell (mrope.hpp)
    const float* const* embd_rows = nullptr;    // set_embd_rows: picture rows of the next forward() (null entries = the token's own embedding)
    unsigned int* rctr = nullptr;   // the fused router's ticket counter
    bool graphs = true, graph_ready = false, gdn_pos_dirty = false, has_ple = false;
    std::vector<cudaGraphExec_t> gexec;   // decode graphs: one per segment between two eager points (slot 0; the graphs capture the slot's state pointers, so every slot has its own set)
    std::vector<cudaGraphExec_t> gexec_bp;   // Blackwell bit-plane lm_head greedy decode graphs (logits == nullptr)
    // PR 3.2 (STRATA_QSA_LSA_SCAN): 1.125 * 2^e active-block bucketed decode graphs (zero overhead when off)
    std::map<int64_t, std::vector<cudaGraphExec_t>> gexec_buckets, gexec_bp_buckets;
    // Blackwell sm_120 runtime state (all null/inactive when STRATA_BW_Q4=0)
    gpu::Q8Blk *xr_q8 = nullptr, *act_q8 = nullptr;
    gpu::Q8Blk *odce8_q8x = nullptr, *odce8_q8a = nullptr;
    gpu::BwVheadScratch vhead_sc;
    gpu::BwMoeLru lru;
    bool lru_tried = false;
    // Stage 7/8: 16GB partial-VRAM double-buffered async copy-stream H2D DMA stager (100% overlapped, bit-exact in EXACT & FAST)
    cudaStream_t s_copy = nullptr;
    cudaEvent_t ev_stage_done[2] = {nullptr, nullptr};
    cudaEvent_t ev_moe_done[2] = {nullptr, nullptr};
    uint8_t* pf_stage_buf[2] = {nullptr, nullptr};
    int pf_stage_nbuf = 0;
    size_t pf_stage_cap = 0;
    bool pf_stage_tried = false;
    const uint8_t** d_pf_stage_slabs = nullptr;
    const uint8_t** h_pf_slabs_cur = nullptr;
    const uint8_t** h_pf_slabs_staged = nullptr;
    size_t pf_slabs_n = 0;
    // --parallel: batch slots.  Slot 0's state lives in pos_ / ple_ctx / ple_hist; select_slot swaps the current slot's values into slots[cur] and loads the new one's.
    struct SlotSt { int pos = 0; int32_t ctx[2] = {0, 0}; float* hist = nullptr; std::vector<cudaGraphExec_t> gexec; std::vector<cudaGraphExec_t> gexec_bp; std::map<int64_t, std::vector<cudaGraphExec_t>> gexec_buckets, gexec_bp_buckets; };
    int nslots = 1, cur = 0;
    std::vector<SlotSt> slots;
    std::vector<cudaGraphExec_t>& gx() { return cur == 0 ? gexec : slots[cur].gexec; }
    std::vector<cudaGraphExec_t>& gx_bp() { return cur == 0 ? gexec_bp : slots[cur].gexec_bp; }
    std::vector<cudaGraphExec_t>& gx_bucket(int64_t b) { return cur == 0 ? gexec_buckets[b] : slots[cur].gexec_buckets[b]; }
    std::vector<cudaGraphExec_t>& gx_bp_bucket(int64_t b) { return cur == 0 ? gexec_bp_buckets[b] : slots[cur].gexec_bp_buckets[b]; }
    // forward_batch: one token per row, row r = slot bslot[r] at position bpos[r]
    bool batch = false;
    std::vector<int> bslot, bpos;
    int32_t* d_bslot = nullptr;
    float** d_ple_hist_tab = nullptr;
    std::map<uint64_t, cudaGraphExec_t> gbatch;
    std::map<uint64_t, int> gbatch_state;
    // Blackwell Stage 9: DFlash2 block-input taps + Tree16 single-graph verify+commit + Zero-Doorbell Conditional WHILE Graph
    std::vector<int> tap_layers;
    int tap_slot[64] = {};
    unsigned layer_gu_mask[64] = {};
    unsigned layer_dn_mask[64] = {};
    int n_taps = 0;
    float* d_taps = nullptr;
    float* d_taps_win = nullptr;
    bool tree_req = false;
    bool cond_req = false;
    const gpu::BwTree16Dev* tree_cur = nullptr;
    const int* tree_h_ids = nullptr;
    const int* tree_h_parent = nullptr;
    const int32_t* active_tree_parent = nullptr;
    int tree_tag = 0;
    std::function<bool(cudaStream_t, std::string&)> tree_post;
    std::map<uint64_t, cudaGraphExec_t> gtree;
    std::map<uint64_t, int> gtree_state;
    std::map<uint64_t, cudaGraphExec_t> gcond;
    int32_t* d_cond_out = nullptr;
    int32_t* d_cond_stops = nullptr;
    int32_t* d_cond_params = nullptr;
    int32_t* d_cond_state = nullptr;
    int cond_out_cap = 0;
    int cond_max_new = 0, cond_max_iters = 0, cond_n_stop = 0;
    const int* cond_stops_host = nullptr;
    std::vector<int>* cond_out_vec = nullptr;
    Q4Engine::CondLoopResult* cond_res = nullptr;
    // forward_segments: the joint read of several prompts; segment j = n[j] consecutive tokens of slot sg_slot[j] from position sg_pos[j], starting at row sg_row0[j].  sg_lrow = the rows whose logits are wanted
    bool seg = false;
    std::vector<int> sg_slot, sg_row0, sg_n, sg_pos, sg_lrow;
    // Persistent single background worker for async PLE prefill gather (zero thread-spawn cost per chunk).
    struct PleBgWorker {
        std::mutex mu;
        std::condition_variable cv_req;
        std::condition_variable cv_done;
        std::thread th;
        bool started = false;
        bool stop = false;
        bool busy = false;
        bool has_job = false;
        strata::kernels::PleTable* ple = nullptr;
        const uint32_t* rows = nullptr;
        size_t n_tokens = 0;
        bool use_raw = false;
        uint8_t* dst_raw = nullptr;
        float* dst_f32 = nullptr;
        bool ok = false;
        std::string err;

        ~PleBgWorker() { shutdown(); }
        void ensure_started() {
            if (started) return;
            started = true;
            stop = false;
            th = std::thread([this] {
                for (;;) {
                    std::unique_lock<std::mutex> lk(mu);
                    cv_req.wait(lk, [this] { return stop || has_job; });
                    if (stop && !has_job) return;
                    has_job = false;
                    strata::kernels::PleTable* p = ple;
                    const uint32_t* r = rows;
                    const size_t nt = n_tokens;
                    const bool raw = use_raw;
                    uint8_t* dr = dst_raw;
                    float* df = dst_f32;
                    lk.unlock();

                    std::string gerr;
                    bool gok = false;
                    if (p && r && nt > 0) {
                        gok = raw ? p->gather_raw_q4_0(r, nt, dr, gerr)
                                  : p->gather_batch(r, nt, df, gerr);
                    }

                    lk.lock();
                    ok = gok;
                    err = std::move(gerr);
                    busy = false;
                    cv_done.notify_all();
                }
            });
        }
        bool submit(strata::kernels::PleTable* p, const uint32_t* r, size_t nt, bool raw, uint8_t* dr, float* df) {
            if (!p || !r || nt == 0 || (raw ? (dr == nullptr) : (df == nullptr))) return false;
            std::lock_guard<std::mutex> lk(mu);
            if (busy || stop) return false;
            ensure_started();
            ple = p;
            rows = r;
            n_tokens = nt;
            use_raw = raw;
            dst_raw = dr;
            dst_f32 = df;
            ok = false;
            err.clear();
            busy = true;
            has_job = true;
            cv_req.notify_one();
            return true;
        }
        bool wait(std::string& out_err) {
            std::unique_lock<std::mutex> lk(mu);
            cv_done.wait(lk, [this] { return !busy; });
            out_err = err;
            return ok;
        }
        void shutdown() {
            {
                std::lock_guard<std::mutex> lk(mu);
                if (!started) return;
                stop = true;
                cv_req.notify_all();
            }
            if (th.joinable()) th.join();
            started = false;
            busy = false;
            has_job = false;
            stop = false;
        }
    };
    PleBgWorker ple_bg;
    int ple_bg_active = 0;   // 0=none, 1=current chunk (ple_rows -> ple_cur_slot), 2=next hint (pre_rows -> 1 - ple_cur_slot)
    float* h_ple_f32[2] = {nullptr, nullptr};
    std::vector<float> ple_f32_fb[2];
    uint8_t* h_ple_raw[2] = {nullptr, nullptr};
    uint8_t* d_ple_raw = nullptr;
    bool ple_raw_mode = false;
    int ple_cur_slot = 0;
    cudaEvent_t ev_ple_h2d_done[2] = {nullptr, nullptr};
    bool ple_h2d_inflight[2] = {false, false};
    float* ple_f32_buf(int slot) { return h_ple_f32[slot] ? h_ple_f32[slot] : ple_f32_fb[slot].data(); }
    void wait_ple_slot_h2d(int slot) {
        if (ple_h2d_inflight[slot] && ev_ple_h2d_done[slot]) {
            (void)cudaEventSynchronize(ev_ple_h2d_done[slot]);
            ple_h2d_inflight[slot] = false;
        }
    }
    void drain_ple_bg() {
        if (ple_bg_active == 0) return;
        std::string gerr;
        const bool gok = ple_bg.wait(gerr);
        if (ple_bg_active == 2) pre_valid = gok;
        ple_bg_active = 0;
    }

    std::vector<uint32_t> ple_rows;
    // the PLE rows of the NEXT prefill chunk, gathered on the host while the GPU runs this one (hint_next): valid for exactly these ids and this context
    std::vector<int32_t> hint, pre_ids;
    std::vector<uint32_t> pre_rows;
    int32_t pre_ctx[2] = {0, 0};
    bool pre_valid = false;
    int V = 0;
    // STRATA_RDNA23: eager verify-window state, hybrid Zen 5 CPU MoE pool, and async VRAM prefill staging
    bool spec_verify = false;
    bool cpu_moe_tried = false, cpu_moe_ready = false;
    cpu::Rdna23CpuMoePool cpu_pool;
    int cpu_max_n = 16;
    int* h_cpu_ridx = nullptr;         // pinned [max_tokens * top_k]
    float* h_cpu_xr = nullptr;         // pinned [cpu_max_n * D]
    float* h_cpu_ye = nullptr;         // pinned [cpu_max_n * top_k * D]
    cudaEvent_t ev_rdna_cpu = nullptr, ev_rdna_h2d = nullptr;
    std::vector<cpu::ExpertSlab> h_cpu_slabs;
    std::vector<uint8_t> h_cpu_mask;
    std::vector<int> h_cpu_missed_pairs;
    bool rdna_pf_stage_tried = false, pf_stage_ready = false;   // RDNA23 prefill stage (the NVIDIA Stage 7/8 stager has its own pf_stage_tried above)
    uint8_t* d_pf_stage = nullptr;
    size_t pf_stage_bytes = 0;
    const uint8_t** d_stage_slab_ptrs = nullptr;
    const uint8_t** h_stage_slab_ptrs = nullptr;   // pinned [64 * n_exp]
    int h_stage_slots = 0;
    // STRATA_HALO_Q4 (q4_halo.hpp): 0 off (every path below is the stock one), 1 exact form, 2 fast form
    int halo = 0;
    int* d_fin = nullptr;     // halo: the non-finite flag of the argmax rows (k_halo_finite97)
    int h_fin = 0;
    int* d_ple_seed_idx = nullptr;   // halo fast: device hot-seed lookup indices [M * n_heads] (-1 = miss)
    std::vector<int> h_ple_seed_idx;
    // Phase 2 PR 2.3: SpecMoEOff++ & MoRE hybrid offload engine (inactive when STRATA_Q4_ARCH & sub-switches are OFF)
    specmoeoff::SpecMoEOffEngine spec_off;
    bool spec_off_inited = false;
    cudaGraphExec_t gwin_pre[65] = {nullptr}, gwin_post[65] = {nullptr};
    int win_state_ple[65] = {0};
};

Q4Engine::Q4Engine() : p_(new Impl) {}
Q4Engine::~Q4Engine() { destroy(); }

bool Q4Engine::init(GpuModel& model, const EngineOptions& o, strata::kernels::PleTable* ple, std::string& err) {
    destroy();
    m_ = &model;
    opt = o;
    if (opt.logits_rows <= 0) opt.logits_rows = opt.max_tokens;
    auto env_int = [](const char* name, int dflt) { const char* e = std::getenv(name); return e && e[0] ? std::atoi(e) : dflt; };
#if defined(STRATA_USE_HIP)
    constexpr int kTcDefault = 0;   // the HIP tensor-core paths are Ling's (gemv_sk g_tc_min_n), not these kernels
#else
    constexpr int kTcDefault = 1;   // CUDA sm_70+: tensor-core prefill is the default (STRATA_Q4_TC_MIN_N=0 / STRATA_Q4_MOE_TC=0 turn it off)
#endif
    if (opt.tc_min_n < 0) opt.tc_min_n = kTcDefault ? env_int("STRATA_Q4_TC_MIN_N", 32) : 0;
    if (opt.tc_mode < 0) opt.tc_mode = env_int("STRATA_Q4_TC_MODE", 0);
#if defined(STRATA_USE_HIP)
    if (opt.moe_tc < 0) opt.moe_tc = env_int("STRATA_Q4_MOE_TC", 1);   // HIP: the WMMA grouped experts are on by default (gfx11 / gfx12, golden unchanged); STRATA_Q4_MOE_TC=0 turns them off
#else
    if (opt.moe_tc < 0) opt.moe_tc = env_int("STRATA_Q4_MOE_TC", kTcDefault);
#endif
    gpu::g_dense_tc_min_n = opt.tc_min_n;   // process-wide switch of the dense projections (q4_model.hpp gemv_dense): batches with N >= tc_min_n go to the tensor-core GEMM
    gpu::g_dense_tc_mode = opt.tc_mode;
    {   // STRATA_Q4_PF_I8 (0.2.27): prompt batches on the int8 tensor cores (CUDA sm_80+; the experts and the dense projections have their own overrides).  0 = off, 1 = two int8 activation slices, 2 = one.
        const auto slices = [](int v) { return v == 1 ? 2 : v == 2 ? 1 : 0; };
        int pf_default = 0;   // default ON for CUDA sm_80+ (0.2.27) and HIP gfx11 / gfx12 WMMA cards (faster on every card measured, golden in band); sm_70 / sm_75 / Pascal and RDNA2 and older stay as they were.  Kill switch: STRATA_Q4_PF_I8=0
#if !defined(STRATA_USE_HIP)
        {
            int maj = 0;
            if (cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, opt.device) == cudaSuccess && maj >= 8) pf_default = 1;
        }
#else
        {
            cudaDeviceProp dp{};
            if (cudaGetDeviceProperties(&dp, opt.device) == cudaSuccess) {
                if (std::strncmp(dp.gcnArchName, "gfx12", 5) == 0) pf_default = 2;
                else if (std::strncmp(dp.gcnArchName, "gfx11", 5) == 0) pf_default = 1;
            }
        }
#endif
        const int all = env_int("STRATA_Q4_PF_I8", pf_default);
        gpu::g_pf_i8_moe = slices(env_int("STRATA_Q4_PF_I8_MOE", all));
        gpu::g_pf_i8_dense = slices(env_int("STRATA_Q4_PF_I8_DENSE", all));
#if defined(STRATA_USE_HIP)
        // HIP: with the int8 dense GEMM on, the trunk projections of prompt batches (N >= 16) take the register-direct int8 WMMA kernel (q4_moe_i8_direct.inc) instead of Ling's fp16 GEMM;
        // STRATA_Q4_PF_I8_TRUNK=0 keeps them on Ling's (the shared expert still uses the int8 GEMM)
        if (gpu::g_pf_i8_dense > 0 && gpu::g_dense_tc_min_n == 0 && env_int("STRATA_Q4_PF_I8_TRUNK", 1) != 0) gpu::g_dense_tc_min_n = 16;
#endif
        if (((gpu::rdna23_rdna2_pf_on(opt.device) && !gpu::rdna23_exact_enabled()) || gpu::rdna2_dense_pf_on(opt.device)) && gpu::g_dense_tc_min_n == 0) gpu::g_dense_tc_min_n = 16;
    }
    const Q4Cfg& c = model.cfg;
    if (!cu_ok(cudaSetDevice(opt.device), "cudaSetDevice", err)) return false;
#if !defined(STRATA_USE_HIP)
    {   // STRATA_Q4_D_PDL=1: programmatic dependent launch (sm_90+) for the kernels that use launch_pdl (Ling's single-token GEMVs, the hc up/mix kernel)
        const char* pd = std::getenv("STRATA_Q4_D_PDL");
        int ccmaj = 0;
        cudaDeviceGetAttribute(&ccmaj, cudaDevAttrComputeCapabilityMajor, opt.device);
        if ((pd && pd[0] == '1' && ccmaj >= 9) || (!pd && bw::pdl_on(opt.device) && ccmaj >= 9)) strata::ling32::gpu::g_pdl_on = true;
    }
    gpu::bw_prefill_warmup(opt.device);
    if (bw::win_tc_on(opt.device)) {
        if (!gpu::bw_verify_init(opt.device)) {
            std::fprintf(stderr, "q4lite bw: verify TC workspace unavailable\n");
        }
    }
#endif
#if defined(STRATA_USE_HIP)
    {   // AMD wave32 WMMA (gfx11 / gfx12): the trunk projections of prompt batches go through Ling's WMMA GEMM (exact integer weights, group-scaled hi/lo activations, tc mode 2), as the Ling engine's defaults do;
        // other AMD targets (RDNA2) keep the dp4a / float GEMV.  STRATA_Q4_TC_MIN_N=0 turns it off, n > 0 sets the batch size from which it is used.
        cudaDeviceProp dp{};
        if (cudaGetDeviceProperties(&dp, opt.device) == cudaSuccess && (std::strncmp(dp.gcnArchName, "gfx11", 5) == 0 || std::strncmp(dp.gcnArchName, "gfx12", 5) == 0)) {
            const char* e = std::getenv("STRATA_Q4_TC_MIN_N");
            ling32::gpu::g_tc_min_n = e ? std::atoi(e) : 16;
            ling32::gpu::g_tc_mode = 2;
            if (std::strncmp(dp.gcnArchName, "gfx12", 5) == 0) {
                if (ling32::gpu::g_w2_nt == 0) ling32::gpu::g_w2_nt = 4;
                if (ling32::gpu::g_w2_etn == 0) ling32::gpu::g_w2_etn = 2;
                if (ling32::gpu::g_w2_pack < 0) ling32::gpu::g_w2_pack = 1;
            } else {
                ling32::gpu::g_w2_pack = 0;
            }
        }
    }
#endif
    Impl& I = *p_;
    I.V = c.V;
    I.ple = ple;
    I.halo = halo_q4_mode(opt.device);   // 0 unless STRATA_HALO_Q4=1 on a real Strix Halo (gfx1151, 40 CUs, integrated)
    if (!cu_ok(cudaStreamCreateWithFlags(&I.s, cudaStreamNonBlocking), "stream", err)) return false;
    if (!cu_ok(cudaStreamCreateWithFlags(&I.s2, cudaStreamNonBlocking), "stream 2", err) || !cu_ok(cudaEventCreateWithFlags(&I.ev_fork, cudaEventDisableTiming), "event", err) ||
        !cu_ok(cudaEventCreateWithFlags(&I.ev_join, cudaEventDisableTiming), "event", err))
        return false;
    const size_t M = opt.max_tokens, D = c.D, HD = c.hcD();
    bool has_ple_early = false;
    for (const Layer& l : model.layers) has_ple_early = has_ple_early || l.ple.present;
    const bool use_alias = arch::scratch_alias_on() && has_ple_early;
    I.scratch_aliased = use_alias;
    bool ok = dalloc(&I.d_ids, M, "ids", err) && dalloc(&I.h, M * HD, "h", err) && dalloc(&I.hn, M * HD, "hn", err) && dalloc(&I.u, M * HD, "u", err) &&
              dalloc(&I.x, M * D, "x", err) && dalloc(&I.y, M * D, "y", err) && dalloc(&I.t, M * c.hc_rank, "t", err) && dalloc(&I.raw, M * c.hc, "raw", err) &&
              dalloc(&I.xr, M * D, "xr", err) && dalloc(&I.rlog, M * c.n_exp, "rlog", err) && dalloc(&I.rw, M * c.top_k, "rw", err) && dalloc(&I.ridx, M * c.top_k, "ridx", err) &&
              dalloc(&I.sh_a, M * c.I_shared, "sh_a", err) && dalloc(&I.sh_y, M * D, "sh_y", err) && dalloc(&I.sg, M, "sg", err) &&
              dalloc(&I.lg, static_cast<size_t>(opt.logits_rows) * c.V, "logits", err) && dalloc(&I.xlast, static_cast<size_t>(std::max(opt.logits_rows, bw::enabled(opt.device) ? 64 : 1)) * D, "xlast", err) &&
              dalloc(&I.rot, M * HD, "rot", err) && dalloc(&I.trot, M * c.hc_rank, "trot", err) && dalloc(&I.shr, M * c.I_shared, "shr", err);
    if (!ok) return false;
    if (use_alias) {
        // Phase 2 PR 2.4: PLE temporary buffers written/consumed strictly inside f_ple(il==1) (ple_embr..ple_gv)
        // and MoE temporary buffers (gu/act/ye) have strictly disjoint lifetimes!
        // Note: ple_emb is uploaded before layer 0 and ple_gvn is read at speculative commit, so both stay dedicated.
        auto al256 = [](size_t b) { return (b + 255u) & ~size_t(255u); };
        const size_t pe = static_cast<size_t>(c.ple_dim);
        const size_t sz_gu  = al256(M * c.top_k * 2 * c.I_moe * sizeof(float));
        const size_t sz_act = al256(M * c.top_k * c.I_moe * sizeof(float));
        const size_t sz_ye  = al256(M * c.top_k * D * sizeof(float));
        const size_t moe_tot = sz_gu + sz_act + sz_ye;
        const size_t sz_pe = al256(M * pe * sizeof(float));
        const size_t sz_hd = al256(M * HD * sizeof(float));
        const size_t sz_d  = al256(M * D * sizeof(float));
        const size_t ple_tot = sz_pe + 4 * sz_hd + sz_d;
        const size_t union_bytes = std::max(moe_tot, ple_tot);
        if (!cu_ok(cudaMalloc(&I.scratch_union, union_bytes), "scratch_union", err)) return false;
        uint8_t* pm = I.scratch_union;
        I.gu  = reinterpret_cast<float*>(pm); pm += sz_gu;
        I.act = reinterpret_cast<float*>(pm); pm += sz_act;
        I.ye  = reinterpret_cast<float*>(pm);
        uint8_t* pp = I.scratch_union;
        I.ple_embr = reinterpret_cast<float*>(pp); pp += sz_pe;
        I.ple_key  = reinterpret_cast<float*>(pp); pp += sz_hd;
        I.ple_kn   = reinterpret_cast<float*>(pp); pp += sz_hd;
        I.ple_qn   = reinterpret_cast<float*>(pp); pp += sz_hd;
        I.ple_val  = reinterpret_cast<float*>(pp); pp += sz_d;
        I.ple_gv   = reinterpret_cast<float*>(pp);
    } else {
        ok = dalloc(&I.gu, M * c.top_k * 2 * c.I_moe, "gu", err) && dalloc(&I.act, M * c.top_k * c.I_moe, "act", err) && dalloc(&I.ye, M * c.top_k * D, "ye", err);
        if (!ok) return false;
    }
    if (arch::hc_bf16_on(opt.device)) {
        if (!dalloc(&I.h_bf16, M * HD, "h_bf16", err) || !dalloc(&I.hc_rstd, M * c.hc, "hc_rstd", err)) return false;
    }
    if (!cu_ok(cudaMemset(I.gu, 0, M * c.top_k * 2 * c.I_moe * sizeof(float)), "zero gu", err) ||
        !cu_ok(cudaMemset(I.act, 0, M * c.top_k * c.I_moe * sizeof(float)), "zero act", err))
        return false;
    if (model.h_embed) {
        I.embrow_bytes = static_cast<size_t>(D / 256) * 262;
        std::vector<int> iota(M);
        for (size_t i = 0; i < M; ++i) iota[i] = static_cast<int>(i);
        ok = cu_ok(cudaMalloc(reinterpret_cast<void**>(&I.d_embrows), M * I.embrow_bytes), "embed rows", err) && cu_ok(cudaMallocHost(reinterpret_cast<void**>(&I.h_embstage), M * I.embrow_bytes), "embed stage", err) &&
             dalloc(&I.d_iota, M, "iota", err) && cu_ok(cudaMemcpy(I.d_iota, iota.data(), M * sizeof(int), cudaMemcpyHostToDevice), "iota H2D", err);
        if (!ok) return false;
#if !defined(STRATA_USE_HIP)
        void* mapped_emb = nullptr;
        if (cudaHostGetDevicePointer(&mapped_emb, const_cast<uint8_t*>(model.h_embed), 0) == cudaSuccess) {
            I.d_h_embed = static_cast<const uint8_t*>(mapped_emb);
        } else {
            (void)cudaGetLastError();
        }
#endif
    }
    bool has_ple = false;
    for (const Layer& l : model.layers) has_ple = has_ple || l.ple.present;
    I.has_ple = has_ple;
    for (int il = 0; il < c.n_layers && il < 64; ++il) {
        unsigned gm = 0u, dm = 0u;
        const size_t base = static_cast<size_t>(il) * static_cast<size_t>(c.n_exp);
        if (base + static_cast<size_t>(c.n_exp) <= model.experts.size()) {
            for (int ei = 0; ei < c.n_exp; ++ei) {
                const int gc = model.experts[base + ei].gu_code;
                const int dc = model.experts[base + ei].dn_code;
                if (gc > 0 && gc < 16) gm |= (1u << gc);
                if (dc > 0 && dc < 16) dm |= (1u << dc);
            }
        }
        I.layer_gu_mask[il] = gm;
        I.layer_dn_mask[il] = dm;
    }
#if defined(STRATA_USE_HIP)
    // HIP graphs cost more than they save on RDNA (R9700, Compact: 46 tok/s with, 68 without): off unless STRATA_Q4_GRAPH=1 (or STRATA_HALO_Q4=1 on Strix Halo, where one-stream graphs are on)
    if (const char* eg = std::getenv("STRATA_Q4_GRAPH")) I.graphs = eg[0] == '1';
    else I.graphs = I.halo != 0 && halo_q4_env_sub("STRATA_HALO_Q4_GRAPH", true);
#else
    I.graphs = std::getenv("STRATA_Q4_GRAPH") == nullptr || std::getenv("STRATA_Q4_GRAPH")[0] != '0';
#endif
    if (has_ple) {
        const size_t pe = static_cast<size_t>(c.ple_dim);
        if (I.scratch_aliased) {
            // ple_embr..ple_gv already aliased into I.scratch_union; keep ple_emb/ple_gvn/ple_hist/ple_tmp/ple_snap dedicated!
            ok = dalloc(&I.ple_emb, M * pe, "ple_emb", err) && dalloc(&I.ple_gvn, M * HD, "ple_gvn", err) &&
                 dalloc(&I.ple_hist, HD * (c.ple_conv_k - 1) * c.ngram, "ple_hist", err) && dalloc(&I.ple_tmp, HD * (c.ple_conv_k - 1) * c.ngram, "ple_tmp", err) &&
                 dalloc(&I.ple_snap, HD * (c.ple_conv_k - 1) * c.ngram, "ple_snap", err);
        } else {
            ok = dalloc(&I.ple_emb, M * pe, "ple_emb", err) && dalloc(&I.ple_embr, M * pe, "ple_embr", err) && dalloc(&I.ple_key, M * HD, "ple_key", err) && dalloc(&I.ple_kn, M * HD, "ple_kn", err) && dalloc(&I.ple_qn, M * HD, "ple_qn", err) &&
                 dalloc(&I.ple_val, M * D, "ple_val", err) && dalloc(&I.ple_gv, M * HD, "ple_gv", err) && dalloc(&I.ple_gvn, M * HD, "ple_gvn", err) &&
                 dalloc(&I.ple_hist, HD * (c.ple_conv_k - 1) * c.ngram, "ple_hist", err) && dalloc(&I.ple_tmp, HD * (c.ple_conv_k - 1) * c.ngram, "ple_tmp", err) &&
                 dalloc(&I.ple_snap, HD * (c.ple_conv_k - 1) * c.ngram, "ple_snap", err);
        }
        if (!ok) return false;
        const size_t n_heads_ple = static_cast<size_t>(c.ngram_heads) * static_cast<size_t>(c.ngram - 1);
        const size_t ple_f32_bytes = M * pe * sizeof(float);
        for (int bi = 0; bi < 2; ++bi) {
            if (cudaEventCreateWithFlags(&I.ev_ple_h2d_done[bi], cudaEventDisableTiming) != cudaSuccess) {
                (void)cudaGetLastError();
                I.ev_ple_h2d_done[bi] = nullptr;
            }
            if (cudaMallocHost(reinterpret_cast<void**>(&I.h_ple_f32[bi]), ple_f32_bytes) != cudaSuccess) {
                (void)cudaGetLastError();
                I.h_ple_f32[bi] = nullptr;
                I.ple_f32_fb[bi].resize(M * pe);
            }
        }
        I.ple_cur_slot = 0;
        I.ple_bg_active = 0;
        I.ple_raw_mode = false;
        const bool ple_check_on = [] { const char* v = std::getenv("STRATA_PLE_CHECK"); return v != nullptr && std::atoi(v) != 0; }();
        const bool raw_env_ok = !ple_check_on && !(std::getenv("STRATA_Q4_PLE_RAW") && std::getenv("STRATA_Q4_PLE_RAW")[0] == '0');
        if (raw_env_ok && ple && ple->is_q4_0() &&
            c.ple_dim == strata::kernels::NG_N_EMBD &&
            n_heads_ple == static_cast<size_t>(strata::kernels::PLE_N_HEADS) &&
            (c.ple_dim % 32) == 0) {
            const size_t raw_bytes = M * n_heads_ple * static_cast<size_t>(strata::kernels::PLE_ROW_BYTES);
            const bool rok = cudaMallocHost(reinterpret_cast<void**>(&I.h_ple_raw[0]), raw_bytes) == cudaSuccess &&
                             cudaMallocHost(reinterpret_cast<void**>(&I.h_ple_raw[1]), raw_bytes) == cudaSuccess &&
                             cudaMalloc(reinterpret_cast<void**>(&I.d_ple_raw), raw_bytes) == cudaSuccess;
            if (rok) {
                I.ple_raw_mode = true;
            } else {
                (void)cudaGetLastError();
                for (int bi = 0; bi < 2; ++bi) {
                    if (I.h_ple_raw[bi]) { cudaFreeHost(I.h_ple_raw[bi]); I.h_ple_raw[bi] = nullptr; }
                }
                if (I.d_ple_raw) { cudaFree(I.d_ple_raw); I.d_ple_raw = nullptr; }
            }
        }
        I.ple_rows.resize(M * n_heads_ple);
        I.pre_rows.resize(I.ple_rows.size());
        I.hash.init(c.ngram, c.ngram_heads, c.ngram_vocab_base, c.V, c.ngram_seed, 0, c.eos_id);
    }
    if (model.odce8_rht) {
        if (!dalloc(&I.x_rht, M * D, "x_rht", err)) return false;
        static const bool force_r2_pf = [] { const char* e = std::getenv("STRATA_ODCE8_FORCE_RDNA2_PF"); return e && e[0] == '1'; }();
        const size_t oq8_m = (gpu::is_rdna2_device(opt.device) || force_r2_pf) ? static_cast<size_t>(M) : std::min<size_t>(M, 16);
        if (!dalloc(&I.odce8_q8x, oq8_m * (D / 64), "odce8 q8x", err) ||
            !dalloc(&I.odce8_q8a, oq8_m * c.top_k * (c.I_moe / 64), "odce8 q8a", err)) return false;
    }
    if (!dalloc(&I.d_argmax, static_cast<size_t>(std::max(opt.logits_rows, bw::enabled(opt.device) ? 64 : 16)), "argmax", err) || !dalloc(&I.d_keep, 8, "keep", err) || !dalloc(&I.d_p0, 8, "p0", err)) return false;
#if !defined(STRATA_USE_HIP)
    // Volta sm_70 has +8.9% FP16 prompt-attn baseline KL; skip lossy 7-bit Q8Blk MoE activations on sm_70
    // so Balanced.strata FAST stays inside the +10% Golden KL gate while keeping 2.2x cublasLt prefill.
    const auto& act_bwp = bw::device_profile(opt.device);
    if ((bw::act_q8_on(opt.device) && !(act_bwp.cc_major == 7 && act_bwp.cc_minor == 0)) || opt.act_q8) {
        const size_t q8_m = std::min<size_t>(M, 64);
        if (!dalloc(&I.xr_q8, q8_m * (D / 64), "bw xr_q8", err) || !dalloc(&I.act_q8, q8_m * c.top_k * (c.I_moe / 64), "bw act_q8", err)) return false;
    }
    if (bw::vhead_on(opt.device)) {
        if (!gpu::bw_vhead_scratch_alloc(I.vhead_sc, 16, c.V, err)) return false;
    }
#endif
    if (I.halo) {
        if (!dalloc(&I.d_fin, 8, "halo finite flag", err)) return false;
        // fast form: Q8_1 activations for the per-pair routed experts of 1..16 tokens (decode and verify windows); STRATA_HALO_Q4_ACTQ8=0 keeps them float
        if (I.halo == 2 && halo_q4_env_sub("STRATA_HALO_Q4_ACTQ8", true)) {
            const int qm = static_cast<int>(std::min<size_t>(M, 16));
            if (!dalloc(&I.moe.q8x, static_cast<size_t>(qm) * (D / 64), "halo q8 x", err) || !dalloc(&I.moe.q8a, static_cast<size_t>(qm) * c.top_k * (c.I_moe / 64), "halo q8 act", err)) return false;
            I.moe.q8_max = qm;
        }
        if (I.halo == 2) {
            const bool dq8 = halo_q4_env_sub("STRATA_HALO_Q4_DENSE_Q8", true);
            const bool s6q8 = halo_q4_env_sub("STRATA_HALO_Q4_S6_Q8", true);
            if (dq8 || s6q8) gpu::halo_dense_q8_init(16, std::max<int>(c.hcD(), 8192));
            g_halo_dense_q8 = dq8 && gpu::halo_dense_q8_ready();
            g_halo_s6_q8 = s6q8 && gpu::halo_dense_q8_ready();
        }
        if (I.halo == 2 && has_ple && model.ple_seed_rows > 0) {
            const size_t nh = M * static_cast<size_t>(c.ngram_heads) * static_cast<size_t>(c.ngram - 1);
            if (!dalloc(&I.d_ple_seed_idx, nh, "halo ple seed idx", err)) return false;
            I.h_ple_seed_idx.resize(nh);
        }
    }
    if (!gpu::moe_init(opt.device)) { err = "moe_init failed"; return false; }
    if (!dalloc(&I.moe.ctr, 32, "moe ctr", err)) return false;
    cudaMemset(I.moe.ctr, 0, 32 * sizeof(int));
    const size_t rctr_n = I.halo ? 256 : 32;
    if (!dalloc(&I.rctr, rctr_n, "router ctr", err)) return false;
    cudaMemset(I.rctr, 0, rctr_n * sizeof(unsigned int));
    if (!gpu::grouped_alloc(I.moe.gw, static_cast<int>(M) * c.top_k, c.n_exp)) { err = "grouped_alloc failed"; return false; }
    if (const char* gm = std::getenv("STRATA_Q4_D_GRP")) opt.moe_tc_min_n = std::atoi(gm);   // routed experts of windows with at least this many tokens: the grouped kernels (each selected expert read once for all its tokens); default 16
    if (opt.moe_tc_min_tokens < 0) opt.moe_tc_min_tokens = env_int("STRATA_Q4_MOE_TC_MIN_N", 64);
    if (opt.moe_tc_mode < 0) opt.moe_tc_mode = env_int("STRATA_Q4_MOE_TC_MODE", 0);
    I.moe.tc_min_n = opt.moe_tc_min_tokens;
    I.moe.tc_mode = opt.moe_tc_mode;
    I.moe.tc = opt.moe_tc > 0 && gpu::grouped_tc_available(opt.device);   // the expert codes are read per call (the experts may be loaded after init)
    if (opt.loop_passes >= 2) {   // the owner's Loop: loaded before the mixers so that they know the core range
        I.loop.reset(new LoopAdapter);
        if (!I.loop->load(opt.loop_file, opt.loop_coda, opt.loop_passes, c.D, c.hc, c.n_layers, opt.max_tokens, opt.device, err)) return false;
        opt.loop_core_start = I.loop->core_start();
        opt.loop_core_end = I.loop->core_end();
        if (!dalloc(&I.loop_anchor, M * HD, "loop anchor", err) || !dalloc(&I.loop_mprev, M * HD, "loop mprev", err)) return false;
        I.graphs = false;   // the decode graphs know nothing of the extra passes
        std::fprintf(stderr, "q4lite: %s\n", I.loop->summary().c_str());
    }
    I.mix = make_mixers();
    if (!I.mix || !I.mix->init(model, opt, err)) {
        if (err.empty()) err = "the token mixers failed to initialise";
        return false;
    }
    I.nslots = std::max(1, I.mix->slots());
    I.cur = 0;
    I.slots.assign(I.nslots, {});
    for (int k = 1; k < I.nslots; ++k)
        if (I.ple_hist && !dalloc(&I.slots[k].hist, HD * (c.ple_conv_k - 1) * c.ngram, "ple_hist (slot)", err)) return false;
    I.slots[0].hist = I.ple_hist;
    if (I.nslots > 1 && bw::batch_graph_on(opt.device)) {
        dalloc(&I.d_bslot, static_cast<size_t>(std::max(64, I.nslots)), "d_bslot", err);
        if (I.ple_hist) {
            std::vector<float*> h_ph(I.nslots, nullptr);
            for (int k = 0; k < I.nslots; ++k) h_ph[k] = I.slots[k].hist;
            if (cudaMalloc(&I.d_ple_hist_tab, h_ph.size() * sizeof(float*)) == cudaSuccess) {
                cudaMemcpy(I.d_ple_hist_tab, h_ph.data(), h_ph.size() * sizeof(float*), cudaMemcpyHostToDevice);
            } else {
                (void)cudaGetLastError();
                I.d_ple_hist_tab = nullptr;
            }
        }
    }
    if (I.nslots > 1 && opt.logits_rows < I.nslots) {
        err = "--parallel: logits_rows (" + std::to_string(opt.logits_rows) + ") < slots (" + std::to_string(I.nslots) + ")";
        return false;
    }
    for (int k = 0; k < I.nslots; ++k) {   // every slot starts empty
        select_slot(k);
        reset();
    }
    select_slot(0);
    return true;
}

int Q4Engine::slots() const { return p_ ? p_->nslots : 1; }
size_t Q4Engine::state_bytes() const { return p_ && p_->mix ? p_->mix->state_bytes() : 0; }
int Q4Engine::slot() const { return p_ ? p_->cur : 0; }
int Q4Engine::slot_pos(int k) const { return !p_ || k < 0 || k >= p_->nslots ? 0 : (k == p_->cur ? pos_ : p_->slots[k].pos); }

// the engine's per-sequence values (position, PLE context, PLE conv history, decode graphs) follow the slot; the mixers switch their state
bool Q4Engine::select_slot(int k) {
    Impl& I = *p_;
    if (k < 0 || k >= I.nslots) return false;
    if (k == I.cur) return true;
    if (I.spec_open) return false;   // a speculative window belongs to its slot until it is committed
    Impl::SlotSt& a = I.slots[I.cur];
    a.pos = pos_;
    a.ctx[0] = I.ple_ctx[0];
    a.ctx[1] = I.ple_ctx[1];
    a.hist = I.ple_hist;
    I.cur = k;
    const Impl::SlotSt& b = I.slots[k];
    pos_ = b.pos;
    I.ple_ctx[0] = b.ctx[0];
    I.ple_ctx[1] = b.ctx[1];
    I.ple_hist = b.hist;
    I.mix->set_slot(k);
    I.gdn_pos_dirty = true;   // the new slot's GDN host trackers are re-synced before its next graph decode
    I.drain_ple_bg();
    I.pre_valid = false;
    I.hint.clear();
    return true;
}

void Q4Engine::destroy() {
    if (!p_) return;
    Impl& I = *p_;
    I.ple_bg.shutdown();
    I.ple_bg_active = 0;
    I.pre_valid = false;
    I.ple_raw_mode = false;
    for (int bi = 0; bi < 2; ++bi) {
        if (I.ev_ple_h2d_done[bi]) { cudaEventDestroy(I.ev_ple_h2d_done[bi]); I.ev_ple_h2d_done[bi] = nullptr; }
        I.ple_h2d_inflight[bi] = false;
        if (I.h_ple_f32[bi]) { cudaFreeHost(I.h_ple_f32[bi]); I.h_ple_f32[bi] = nullptr; }
        I.ple_f32_fb[bi].clear();
        if (I.h_ple_raw[bi]) { cudaFreeHost(I.h_ple_raw[bi]); I.h_ple_raw[bi] = nullptr; }
    }
    if (I.d_ple_raw) { cudaFree(I.d_ple_raw); I.d_ple_raw = nullptr; }
    if (g_ple_calls > 0 && std::getenv("STRATA_Q4_TIMING")) { std::fprintf(stderr, "q4lite timing: PLE gather (host) %.1f us per single-token forward over %ld calls\n", 1000.0 * g_ple_ms / g_ple_calls, g_ple_calls); g_ple_calls = 0; g_ple_ms = 0; }
    for (cudaGraphExec_t g : I.gexec) if (g) cudaGraphExecDestroy(g);
    I.gexec.clear();
    for (cudaGraphExec_t g : I.gexec_bp) if (g) cudaGraphExecDestroy(g);
    I.gexec_bp.clear();
    for (auto& kv : I.gexec_buckets) for (cudaGraphExec_t g : kv.second) if (g) cudaGraphExecDestroy(g);
    I.gexec_buckets.clear();
    for (auto& kv : I.gexec_bp_buckets) for (cudaGraphExec_t g : kv.second) if (g) cudaGraphExecDestroy(g);
    I.gexec_bp_buckets.clear();
    for (size_t k = 1; k < I.slots.size(); ++k) {
        for (cudaGraphExec_t g : I.slots[k].gexec) if (g) cudaGraphExecDestroy(g);
        I.slots[k].gexec.clear();
        for (cudaGraphExec_t g : I.slots[k].gexec_bp) if (g) cudaGraphExecDestroy(g);
        I.slots[k].gexec_bp.clear();
        for (auto& kv : I.slots[k].gexec_buckets) for (cudaGraphExec_t g : kv.second) if (g) cudaGraphExecDestroy(g);
        I.slots[k].gexec_buckets.clear();
        for (auto& kv : I.slots[k].gexec_bp_buckets) for (cudaGraphExec_t g : kv.second) if (g) cudaGraphExecDestroy(g);
        I.slots[k].gexec_bp_buckets.clear();
        if (I.slots[k].hist && I.slots[k].hist != I.ple_hist) cudaFree(I.slots[k].hist);
    }
    if (I.xr_q8) { cudaFree(I.xr_q8); I.xr_q8 = nullptr; }
    if (I.odce8_q8x) { cudaFree(I.odce8_q8x); I.odce8_q8x = nullptr; }
    if (I.odce8_q8a) { cudaFree(I.odce8_q8a); I.odce8_q8a = nullptr; }
    if (I.act_q8) { cudaFree(I.act_q8); I.act_q8 = nullptr; }
    gpu::bw_vhead_scratch_free(I.vhead_sc);
    I.lru.destroy();
    I.lru_tried = false;
    if (I.s_copy) { cudaStreamSynchronize(I.s_copy); cudaStreamDestroy(I.s_copy); I.s_copy = nullptr; }
    for (int i = 0; i < 2; ++i) {
        if (I.ev_stage_done[i]) { cudaEventDestroy(I.ev_stage_done[i]); I.ev_stage_done[i] = nullptr; }
        if (I.ev_moe_done[i]) { cudaEventDestroy(I.ev_moe_done[i]); I.ev_moe_done[i] = nullptr; }
        if (I.pf_stage_buf[i]) { cudaFree(I.pf_stage_buf[i]); I.pf_stage_buf[i] = nullptr; }
    }
    if (I.d_pf_stage_slabs) { cudaFree(I.d_pf_stage_slabs); I.d_pf_stage_slabs = nullptr; }
    if (I.h_pf_slabs_cur) { cudaFreeHost(I.h_pf_slabs_cur); I.h_pf_slabs_cur = nullptr; }
    if (I.h_pf_slabs_staged) { cudaFreeHost(I.h_pf_slabs_staged); I.h_pf_slabs_staged = nullptr; }
    I.pf_stage_nbuf = 0;
    I.pf_stage_cap = 0;
    I.pf_stage_tried = false;
    I.pf_slabs_n = 0;
    I.slots.clear();
    I.nslots = 1;
    I.cur = 0;
    for (int n = 0; n < 65; ++n) {
        if (I.gwin[n]) { cudaGraphExecDestroy(I.gwin[n]); I.gwin[n] = nullptr; }
        if (I.gcom[n]) { cudaGraphExecDestroy(I.gcom[n]); I.gcom[n] = nullptr; }
        if (I.gwin_fused[n]) { cudaGraphExecDestroy(I.gwin_fused[n]); I.gwin_fused[n] = nullptr; }
        if (I.gwinS[n]) { cudaGraphExecDestroy(I.gwinS[n]); I.gwinS[n] = nullptr; }
        if (I.gcomS[n]) { cudaGraphExecDestroy(I.gcomS[n]); I.gcomS[n] = nullptr; }
        if (I.gwin_pre[n]) { cudaGraphExecDestroy(I.gwin_pre[n]); I.gwin_pre[n] = nullptr; }
        if (I.gwin_post[n]) { cudaGraphExecDestroy(I.gwin_post[n]); I.gwin_post[n] = nullptr; }
        I.win_state[n] = I.win_stateS[n] = I.win_stateCS[n] = I.win_state_ple[n] = 0;
    }
    for (auto& kv : I.gbatch) if (kv.second) cudaGraphExecDestroy(kv.second);
    I.gbatch.clear();
    I.gbatch_state.clear();
    for (auto& kv : I.gtree) if (kv.second) cudaGraphExecDestroy(kv.second);
    I.gtree.clear();
    I.gtree_state.clear();
    for (auto& kv : I.gcond) if (kv.second) cudaGraphExecDestroy(kv.second);
    I.gcond.clear();
    if (I.d_taps) { cudaFree(I.d_taps); I.d_taps = nullptr; }
    if (I.d_taps_win) { cudaFree(I.d_taps_win); I.d_taps_win = nullptr; }
    I.tap_layers.clear();
    I.n_taps = 0;
    if (I.d_cond_out) { cudaFree(I.d_cond_out); I.d_cond_out = nullptr; }
    if (I.d_cond_stops) { cudaFree(I.d_cond_stops); I.d_cond_stops = nullptr; }
    if (I.d_cond_params) { cudaFree(I.d_cond_params); I.d_cond_params = nullptr; }
    if (I.d_cond_state) { cudaFree(I.d_cond_state); I.d_cond_state = nullptr; }
    I.cond_out_cap = 0;
    gpu::bw_verify_release();
    if (I.d_bslot) { cudaFree(I.d_bslot); I.d_bslot = nullptr; }
    if (I.d_ple_hist_tab) { cudaFree(I.d_ple_hist_tab); I.d_ple_hist_tab = nullptr; }
    if (I.d_keep) { cudaFree(I.d_keep); I.d_keep = nullptr; }
    if (I.d_p0) { cudaFree(I.d_p0); I.d_p0 = nullptr; }
    I.graph_ready = false;
    if (I.mix) { I.mix->destroy(); I.mix.reset(); }
    if (I.loop) { I.loop->destroy(); I.loop.reset(); }
    if (I.loop_anchor) { cudaFree(I.loop_anchor); I.loop_anchor = nullptr; }
    if (I.loop_mprev) { cudaFree(I.loop_mprev); I.loop_mprev = nullptr; }
    gpu::grouped_free(I.moe.gw);
    gpu::dense_release();
    if (I.moe.ctr) { cudaFree(I.moe.ctr); I.moe.ctr = nullptr; }
    if (I.moe.q8x) { cudaFree(I.moe.q8x); I.moe.q8x = nullptr; }
    if (I.moe.q8a) { cudaFree(I.moe.q8a); I.moe.q8a = nullptr; }
    I.moe.q8_max = 0;
    if (I.d_fin) { cudaFree(I.d_fin); I.d_fin = nullptr; }
    if (I.d_ple_seed_idx) { cudaFree(I.d_ple_seed_idx); I.d_ple_seed_idx = nullptr; }
    I.h_ple_seed_idx.clear();
    if (I.halo == 2) {
        g_halo_dense_q8 = false;
        g_halo_s6_q8 = false;
        gpu::halo_dense_q8_free();
    }
    I.halo = 0;
    if (I.rctr) { cudaFree(I.rctr); I.rctr = nullptr; }
    if (I.scratch_aliased) {
        I.gu = I.act = I.ye = nullptr;
        I.ple_embr = I.ple_key = I.ple_kn = I.ple_qn = I.ple_val = I.ple_gv = nullptr;
        if (I.scratch_union) { cudaFree(I.scratch_union); I.scratch_union = nullptr; }
        I.scratch_aliased = false;
    }
    if (I.h_bf16) { cudaFree(I.h_bf16); I.h_bf16 = nullptr; }
    if (I.hc_rstd) { cudaFree(I.hc_rstd); I.hc_rstd = nullptr; }
    float** fp[] = {&I.h, &I.hn, &I.u, &I.x, &I.y, &I.t, &I.raw, &I.xr, &I.x_rht, &I.rlog, &I.rw, &I.sh_a, &I.sh_y, &I.sg, &I.gu, &I.act, &I.ye, &I.ple_emb, &I.ple_key, &I.ple_kn, &I.ple_qn, &I.ple_val,
                    &I.ple_gv, &I.ple_gvn, &I.ple_hist, &I.ple_tmp, &I.lg, &I.xlast, &I.rot, &I.trot, &I.shr, &I.ple_embr, &I.ple_snap};
    for (float** p : fp) if (*p) { cudaFree(*p); *p = nullptr; }
    if (I.d_ids) { cudaFree(I.d_ids); I.d_ids = nullptr; }
    if (I.d_embrows) { cudaFree(I.d_embrows); I.d_embrows = nullptr; }
    if (I.d_mrope) { strata::kernels::mrope_table_set(nullptr); cudaFree(I.d_mrope); I.d_mrope = nullptr; }
    if (I.d_iota) { cudaFree(I.d_iota); I.d_iota = nullptr; }
    if (I.h_embstage) { cudaFreeHost(I.h_embstage); I.h_embstage = nullptr; }
    if (I.d_argmax) { cudaFree(I.d_argmax); I.d_argmax = nullptr; }
    I.spec_open = false;
    if (I.ridx) { cudaFree(I.ridx); I.ridx = nullptr; }
    if (I.s) { cudaStreamDestroy(I.s); I.s = nullptr; }
    if (I.s2) { cudaStreamDestroy(I.s2); I.s2 = nullptr; }
    if (I.ev_fork) { cudaEventDestroy(I.ev_fork); I.ev_fork = nullptr; }
    if (I.ev_join) { cudaEventDestroy(I.ev_join); I.ev_join = nullptr; }
    ep1_.reset();
    stage1_.reset();
    if (h_pipe_buf_) { cudaFreeHost(h_pipe_buf_); h_pipe_buf_ = nullptr; h_pipe_cap_ = 0; }
    h_pipe_in_ = nullptr;
    I.cpu_pool.destroy();
    I.spec_off.destroy();
    I.spec_off_inited = false;
    if (I.h_cpu_ridx) { cudaFreeHost(I.h_cpu_ridx); I.h_cpu_ridx = nullptr; }
    if (I.h_cpu_xr) { cudaFreeHost(I.h_cpu_xr); I.h_cpu_xr = nullptr; }
    if (I.h_cpu_ye) { cudaFreeHost(I.h_cpu_ye); I.h_cpu_ye = nullptr; }
    if (I.ev_rdna_cpu) { cudaEventDestroy(I.ev_rdna_cpu); I.ev_rdna_cpu = nullptr; }
    if (I.ev_rdna_h2d) { cudaEventDestroy(I.ev_rdna_h2d); I.ev_rdna_h2d = nullptr; }
    if (I.d_pf_stage) { cudaFree(I.d_pf_stage); I.d_pf_stage = nullptr; }
    if (I.d_stage_slab_ptrs) { cudaFree(I.d_stage_slab_ptrs); I.d_stage_slab_ptrs = nullptr; }
    if (I.h_stage_slab_ptrs) { cudaFreeHost(I.h_stage_slab_ptrs); I.h_stage_slab_ptrs = nullptr; }
    I.cpu_moe_tried = I.cpu_moe_ready = false;
    I.rdna_pf_stage_tried = I.pf_stage_ready = false;
    I.pf_stage_bytes = 0;
    I.h_stage_slots = 0;
    I.spec_verify = false;
    m_ = nullptr;
}

void Q4Engine::set_loop_bypass(bool b) { p_->loop_bypass = b; }
bool Q4Engine::loop_loaded() const { return p_->loop != nullptr; }

void Q4Engine::set_graphs(bool on) { if (p_) p_->graphs = on && p_->graphs; }

void Q4Engine::reset() {
    cudaSetDevice(opt.device);
    Impl& I = *p_;
    pos_ = 0;
    I.ids_hist.clear();
    I.ple_ctx[0] = I.ple_ctx[1] = m_ ? m_->cfg.eos_id : 248044;
    I.drain_ple_bg();
    I.pre_valid = false;
    I.hint.clear();
    if (I.spec_off_inited) I.spec_off.ple_cancel_batch(I.ple);
    if (I.ple_hist) cudaMemsetAsync(I.ple_hist, 0, sizeof(float) * m_->cfg.hcD() * (m_->cfg.ple_conv_k - 1) * m_->cfg.ngram, I.s);
    cudaStreamSynchronize(I.s);
    if (I.mix) { if (I.nslots > 1) I.mix->reset_slot(I.cur); else I.mix->reset(); }   // with batch slots: the current slot only
    if (stage1_) stage1_->reset();
}

bool Q4Engine::mm_enabled() const { return p_ && p_->d_mrope != nullptr; }

bool Q4Engine::enable_mm(std::string& err) {
    if (!p_ || !m_) { err = "enable_mm: engine not initialised"; return false; }
    Impl& I = *p_;
    if (I.d_mrope) return true;
    if (!cu_ok(cudaSetDevice(opt.device), "cudaSetDevice", err)) return false;
    const size_t n = static_cast<size_t>(opt.max_ctx) * 3;
    if (!cu_ok(cudaMalloc(reinterpret_cast<void**>(&I.d_mrope), n * sizeof(int32_t)), "mrope table", err)) { I.d_mrope = nullptr; return false; }
    if (!set_mm_positions(nullptr, 0, err)) { cudaFree(I.d_mrope); I.d_mrope = nullptr; return false; }
    strata::kernels::mrope_table_set(I.d_mrope);
    return true;
}

bool Q4Engine::set_mm_positions(const int32_t* tab, int cells, std::string& err) {
    if (!p_ || !p_->d_mrope) { err = "pictures are not enabled"; return false; }
    Impl& I = *p_;
    const int total = opt.max_ctx;
    if (cells < 0 || cells > total) { err = "set_mm_positions: too many cells"; return false; }
    std::vector<int32_t> h(static_cast<size_t>(total) * 3);
    for (int c = 0; c < total; ++c) {
        for (int a = 0; a < 3; ++a) h[static_cast<size_t>(c) * 3 + a] = (tab && c < cells) ? tab[static_cast<size_t>(c) * 3 + a] : c;   // cells past the table: text (identity)
    }
    if (!cu_ok(cudaStreamSynchronize(I.s), "mrope sync", err)) return false;
    return cu_ok(cudaMemcpy(I.d_mrope, h.data(), h.size() * sizeof(int32_t), cudaMemcpyHostToDevice), "mrope upload", err);
}

void Q4Engine::set_embd_rows(const float* const* rows) { if (p_) p_->embd_rows = rows; }

void Q4Engine::hint_next(const int* ids, int n) {
    if (!p_) return;
    if (ids && n > 0) p_->hint.assign(ids, ids + n);
    else p_->hint.clear();
}

void Q4Engine::ple_spec_prefetch(const int* ids, int N) {
    if (!p_ || !m_ || !specmoeoff::ple_spec_batch_on()) return;
    Impl& I = *p_;
    if (!I.ple || !I.has_ple || !ids || N < 1) return;
    if (!I.spec_off_inited) {
        I.spec_off_inited = true;
        std::string serr;
        (void)I.spec_off.init(*m_, opt.max_tokens, opt.device, serr);
    }
    if (!I.spec_off.ple_compact_ready()) return;
    I.spec_off.ple_cancel_batch(I.ple);
    I.spec_off.ple_issue_spec_batch(I.ple, I.hash, ids, N, I.ple_ctx);
}

std::string Q4Engine::profile_report(bool reset) {
    std::string r;
    double tot = 0;
    for (auto& kv : prof_ms_) tot += kv.second;
    char b[160];
    for (auto& kv : prof_ms_) {
        std::snprintf(b, sizeof b, "  %-18s %8.3f ms/call  %5.1f %%\n", kv.first.c_str(), kv.second / std::max(1, prof_calls_), tot > 0 ? 100.0 * kv.second / tot : 0.0);
        r += b;
    }
    std::snprintf(b, sizeof b, "  total %.3f ms/call over %d calls\n", tot / std::max(1, prof_calls_), prof_calls_);
    r += b;
    if (reset) { prof_ms_.clear(); prof_calls_ = 0; }
    return r;
}

bool Q4Engine::last_streams(std::vector<float>& out, int rows, std::string& err) {
    if (stage1_) return stage1_->last_streams(out, rows, err);
    cudaSetDevice(opt.device);
    const size_t HD = m_->cfg.hcD();
    out.resize(static_cast<size_t>(rows) * HD);
    return cu_ok(cudaMemcpy(out.data(), p_->h, out.size() * sizeof(float), cudaMemcpyDeviceToHost), "streams D2H", err);
}

struct Q4Engine::EpPeer {
    const GpuModel* model = nullptr;
    int dev0 = 0;
    int dev1 = -1;
    int split_e = 0;
    bool use_p2p = false;
    cudaStream_t s1 = nullptr;
    cudaStream_t s_xfer0 = nullptr;
    cudaEvent_t ev_in0 = nullptr;
    cudaEvent_t ev_in_h = nullptr;
    cudaEvent_t ev_out1 = nullptr;
    // GPU 0 remote receive buffer
    float* d_y_remote0 = nullptr;
    // GPU 1 scratch
    int* ridx1 = nullptr;
    float* rw1 = nullptr;
    float* x_rht1 = nullptr;
    gpu::Q8Blk* q8x1 = nullptr;
    float* gu1 = nullptr;
    float* act1 = nullptr;
    gpu::Q8Blk* q8a1 = nullptr;
    float* ye1 = nullptr;
    float* y_part1 = nullptr;
    MoeScratch moe1;
    // Pinned host staging (Windows WDDM-safe, zero P2P)
    int* h_ridx = nullptr;
    float* h_rw = nullptr;
    float* h_xrht = nullptr;
    gpu::Q8Blk* h_q8x = nullptr;
    float* h_y_part = nullptr;
    size_t max_tokens = 0;
    size_t oq8_m = 0;

    void destroy() {
        if (dev1 >= 0 && cudaSetDevice(dev1) == cudaSuccess) {
            if (s1) { cudaStreamSynchronize(s1); cudaStreamDestroy(s1); s1 = nullptr; }
            if (ev_out1) { cudaEventDestroy(ev_out1); ev_out1 = nullptr; }
            if (ridx1) { cudaFree(ridx1); ridx1 = nullptr; }
            if (rw1) { cudaFree(rw1); rw1 = nullptr; }
            if (x_rht1) { cudaFree(x_rht1); x_rht1 = nullptr; }
            if (q8x1) { cudaFree(q8x1); q8x1 = nullptr; }
            if (gu1) { cudaFree(gu1); gu1 = nullptr; }
            if (act1) { cudaFree(act1); act1 = nullptr; }
            if (q8a1) { cudaFree(q8a1); q8a1 = nullptr; }
            if (ye1) { cudaFree(ye1); ye1 = nullptr; }
            if (y_part1) { cudaFree(y_part1); y_part1 = nullptr; }
            if (moe1.ctr) { cudaFree(moe1.ctr); moe1.ctr = nullptr; }
            gpu::grouped_free(moe1.gw);
        }
        if (cudaSetDevice(dev0) == cudaSuccess) {
            if (s_xfer0) { cudaStreamSynchronize(s_xfer0); cudaStreamDestroy(s_xfer0); s_xfer0 = nullptr; }
            if (ev_in0) { cudaEventDestroy(ev_in0); ev_in0 = nullptr; }
            if (ev_in_h) { cudaEventDestroy(ev_in_h); ev_in_h = nullptr; }
            if (d_y_remote0) { cudaFree(d_y_remote0); d_y_remote0 = nullptr; }
        }
        if (h_ridx) { cudaFreeHost(h_ridx); h_ridx = nullptr; }
        if (h_rw) { cudaFreeHost(h_rw); h_rw = nullptr; }
        if (h_xrht) { cudaFreeHost(h_xrht); h_xrht = nullptr; }
        if (h_q8x) { cudaFreeHost(h_q8x); h_q8x = nullptr; }
        if (h_y_part) { cudaFreeHost(h_y_part); h_y_part = nullptr; }
        model = nullptr;
        dev1 = -1;
    }
    ~EpPeer() { destroy(); }
};

bool Q4Engine::ep1_p2p() const { return ep1_ && ep1_->use_p2p; }

bool Q4Engine::attach_ep1(const GpuModel& ep_model, int dev1, int split_e, std::string& err) {
    if (!m_ || !p_) { err = "attach_ep1: engine not initialised"; return false; }
    if (!m_->odce8_rht) { err = "attach_ep1: Expert-Parallel currently supports ODCE8 models only"; return false; }
    if (dev1 == opt.device) { err = "attach_ep1: ep-gpu2 must differ from --device"; return false; }
    if (stage1_) { err = "attach_ep1: cannot combine --gpu2 and --ep-gpu2"; return false; }
    const Q4Cfg& c = m_->cfg;
    if (split_e <= 0 || split_e >= c.n_exp) { err = "attach_ep1: invalid ep split"; return false; }
    auto ep = std::make_unique<EpPeer>();
    ep->model = &ep_model;
    ep->dev0 = opt.device;
    ep->dev1 = dev1;
    ep->split_e = split_e;
    const size_t M = static_cast<size_t>(opt.max_tokens);
    const size_t D = static_cast<size_t>(c.D);
    const size_t K = static_cast<size_t>(c.top_k);
    const size_t I_m = static_cast<size_t>(c.I_moe);
    ep->max_tokens = M;
    static const bool force_r2_pf = [] { const char* e = std::getenv("STRATA_ODCE8_FORCE_RDNA2_PF"); return e && e[0] == '1'; }();
    ep->oq8_m = (gpu::is_rdna2_device(dev1) || force_r2_pf) ? M : std::min<size_t>(M, 16);

    // P2P on Linux (HIP/CUDA) and Windows CUDA when both directions are supported.
    // Never enable direct P2P on Windows ROCm (WDDM safety).
#if !(defined(STRATA_USE_HIP) && defined(_WIN32))
    if (!std::getenv("STRATA_EP_NO_P2P") || std::getenv("STRATA_EP_NO_P2P")[0] != '1') {
        int c01 = 0, c10 = 0;
        if (cudaDeviceCanAccessPeer(&c01, ep->dev0, ep->dev1) == cudaSuccess &&
            cudaDeviceCanAccessPeer(&c10, ep->dev1, ep->dev0) == cudaSuccess && c01 && c10) {
            cudaSetDevice(ep->dev0);
            const cudaError_t e0 = cudaDeviceEnablePeerAccess(ep->dev1, 0);
            if (e0 == cudaErrorPeerAccessAlreadyEnabled) (void)cudaGetLastError();
            cudaSetDevice(ep->dev1);
            const cudaError_t e1 = cudaDeviceEnablePeerAccess(ep->dev0, 0);
            if (e1 == cudaErrorPeerAccessAlreadyEnabled) (void)cudaGetLastError();
            ep->use_p2p = ((e0 == cudaSuccess || e0 == cudaErrorPeerAccessAlreadyEnabled) &&
                           (e1 == cudaSuccess || e1 == cudaErrorPeerAccessAlreadyEnabled));
        }
    }
#endif

    // GPU 0 buffers
    if (!cu_ok(cudaSetDevice(ep->dev0), "cudaSetDevice(ep dev0)", err)) return false;
    if (!cu_ok(cudaStreamCreateWithFlags(&ep->s_xfer0, cudaStreamNonBlocking), "ep s_xfer0", err) ||
        !cu_ok(cudaEventCreateWithFlags(&ep->ev_in0, cudaEventDisableTiming), "ep ev_in0", err) ||
        !cu_ok(cudaEventCreateWithFlags(&ep->ev_in_h, cudaEventDisableTiming), "ep ev_in_h", err) ||
        !dalloc(&ep->d_y_remote0, M * D, "ep d_y_remote0", err)) return false;

    // Pinned host buffers (always allocated for non-P2P WDDM path)
    if (!ep->use_p2p) {
        if (!cu_ok(cudaMallocHost(reinterpret_cast<void**>(&ep->h_ridx), M * K * sizeof(int)), "ep h_ridx", err) ||
            !cu_ok(cudaMallocHost(reinterpret_cast<void**>(&ep->h_rw), M * K * sizeof(float)), "ep h_rw", err) ||
            !cu_ok(cudaMallocHost(reinterpret_cast<void**>(&ep->h_xrht), M * D * sizeof(float)), "ep h_xrht", err) ||
            !cu_ok(cudaMallocHost(reinterpret_cast<void**>(&ep->h_q8x), ep->oq8_m * (D / 64) * sizeof(gpu::Q8Blk)), "ep h_q8x", err) ||
            !cu_ok(cudaMallocHost(reinterpret_cast<void**>(&ep->h_y_part), M * D * sizeof(float)), "ep h_y_part", err)) return false;
    }

    // GPU 1 buffers & kernel tables
    if (!cu_ok(cudaSetDevice(ep->dev1), "cudaSetDevice(ep dev1)", err)) return false;
    if (!gpu::moe_init(ep->dev1)) { err = "attach_ep1: moe_init(dev1) failed"; return false; }
    if (!cu_ok(cudaStreamCreateWithFlags(&ep->s1, cudaStreamNonBlocking), "ep s1", err) ||
        !cu_ok(cudaEventCreateWithFlags(&ep->ev_out1, cudaEventDisableTiming), "ep ev_out1", err) ||
        !dalloc(&ep->ridx1, M * K, "ep ridx1", err) ||
        !dalloc(&ep->rw1, M * K, "ep rw1", err) ||
        !dalloc(&ep->x_rht1, M * D, "ep x_rht1", err) ||
        !dalloc(&ep->q8x1, ep->oq8_m * (D / 64), "ep q8x1", err) ||
        !dalloc(&ep->gu1, M * K * 2 * I_m, "ep gu1", err) ||
        !dalloc(&ep->act1, M * K * I_m, "ep act1", err) ||
        !dalloc(&ep->q8a1, ep->oq8_m * K * (I_m / 64), "ep q8a1", err) ||
        !dalloc(&ep->ye1, M * K * D, "ep ye1", err) ||
        !dalloc(&ep->y_part1, M * D, "ep y_part1", err) ||
        !dalloc(&ep->moe1.ctr, 32, "ep moe1.ctr", err)) return false;
    cudaMemset(ep->moe1.ctr, 0, 32 * sizeof(int));
    if (!gpu::grouped_alloc(ep->moe1.gw, static_cast<int>(M * K), c.n_exp)) {
        err = "attach_ep1: grouped_alloc(dev1) failed";
        return false;
    }
    ep->moe1.tc = gpu::grouped_tc_available(ep->dev1) && opt.moe_tc != 0;
    ep->moe1.tc_min_n = p_->moe.tc_min_n;
    ep->moe1.tc_mode = p_->moe.tc_mode;
    ep->moe1.tc_mask = 0;
    for (int i = 0; i < 16; ++i) if (ep_model.has_code[i]) ep->moe1.tc_mask |= (1u << i);
    // Restore device 0
    if (!cu_ok(cudaSetDevice(ep->dev0), "cudaSetDevice(restore dev0)", err)) return false;
    p_->graphs = false;
    ep1_ = std::move(ep);
    return true;
}

bool Q4Engine::attach_stage1(std::unique_ptr<Q4Engine> s1, std::string& err) {
    if (!m_ || !s1 || !s1->m_) { err = "attach_stage1: engines not initialised"; return false; }
    if (m_->layer_end != s1->m_->layer_start || s1->m_->layer_end != m_->cfg.n_layers) {
        err = "attach_stage1: layer ranges do not partition [0, n_layers)";
        return false;
    }
    if (opt.device == s1->opt.device) { err = "attach_stage1: stage0 and stage1 must be on different devices"; return false; }
    if (!cu_ok(cudaSetDevice(opt.device), "cudaSetDevice(stage0)", err)) return false;
    const size_t need = static_cast<size_t>(opt.max_tokens) * static_cast<size_t>(m_->cfg.hcD());
    if (h_pipe_buf_) { cudaFreeHost(h_pipe_buf_); h_pipe_buf_ = nullptr; h_pipe_cap_ = 0; }
    if (!cu_ok(cudaMallocHost(reinterpret_cast<void**>(&h_pipe_buf_), need * sizeof(float)), "cudaMallocHost(pipe_buf)", err)) return false;
    h_pipe_cap_ = need;
    p_->graphs = false;
    s1->p_->graphs = false;
    stage1_ = std::move(s1);
    return true;
}

bool Q4Engine::forward_from_h(const float* h_host_in, int N, int n_logits, std::vector<float>* logits, std::string& err, int* argmax_out) {
    if (!h_host_in) { err = "forward_from_h: null h_host_in"; return false; }
    h_pipe_in_ = h_host_in;
    const bool ok = forward(nullptr, N, n_logits, logits, err, argmax_out);
    h_pipe_in_ = nullptr;
    return ok;
}

bool Q4Engine::forward_spec_from_h(const float* h_host_in, int N, std::vector<float>* logits, int* argmax_out, std::string& err) {
    if (!h_host_in) { err = "forward_spec_from_h: null h_host_in"; return false; }
    Impl& I = *p_;
    if (N < 2 || N > 16 || N > opt.max_tokens || N > opt.logits_rows) { err = "forward_spec_from_h: N out of range"; return false; }
    if (I.spec_open) { err = "forward_spec_from_h: previous window not committed"; return false; }
    if (!cu_ok(cudaSetDevice(opt.device), "cudaSetDevice(stage1)", err)) return false;
    I.spec_pos0 = pos_;
    I.spec_n = N;
    I.spec_ids.assign(static_cast<size_t>(N), 0);
    I.mix->checkpoint();
    const bool saved_win_gemv = g_win_gemv;
    const bool use_spec_fast = gpu::rdna23_mtp_on(opt.device);
    if (use_spec_fast) { I.spec_verify = true; g_win_gemv = true; }
    const bool ok = forward_from_h(h_host_in, N, N, logits, err, argmax_out);
    I.spec_verify = false;
    g_win_gemv = saved_win_gemv;
    if (!ok) return false;
    I.spec_open = true;
    return true;
}

bool Q4Engine::forward(const int* ids, int N, int n_logits, std::vector<float>* logits, std::string& err, int* argmax_out) {
    if (stage1_ && !in_stage0_) {
        in_stage0_ = true;
        const bool ok0 = forward(ids, N, 0, nullptr, err, nullptr);
        in_stage0_ = false;
        if (!ok0) return false;
        return stage1_->forward_from_h(h_pipe_buf_, N, n_logits, logits, err, argmax_out);
    }
    Impl& I = *p_;
    struct PleCurrentGuard {
        Impl& I;
        ~PleCurrentGuard() {
            if (I.ple_bg_active == 1) {
                std::string ignored;
                (void)I.ple_bg.wait(ignored);
                I.ple_bg_active = 0;
            }
        }
    } ple_cur_guard{I};
    const Q4Cfg& c = m_->cfg;
    if (!cu_ok(cudaSetDevice(opt.device), "cudaSetDevice(forward)", err)) return false;
    const bool is_stage0 = (m_->layer_end < c.n_layers);
    const bool is_stage1 = (m_->layer_start > 0);
    if (is_stage0) n_logits = 0;
    if (N < 1 || N > opt.max_tokens) { err = "forward: N must be 1.." + std::to_string(opt.max_tokens); return false; }
    if (!I.batch && pos_ + N > opt.max_ctx) { err = "forward: context full (" + std::to_string(opt.max_ctx) + ")"; return false; }   // (a batched step checks every slot's position in forward_batch / forward_segments)
    if (!I.batch && opt.kv_elastic && !I.mix->ensure_ctx(pos_ + N, err)) return false;   // Q4-ELASTIC: map the KV chunks this call needs (the expert tier gives them up); a batched step does it per slot
    if (m_->tracker && !m_->tracker->tick(N, I.s, err)) return false;   // Q4-ELASTIC: the usage counts are read, hot experts swapped in between two forward() calls (also in batched steps: the counts cover the rows of every slot)
    if (!I.spec_off_inited && (specmoeoff::specmoeoff_on() || specmoeoff::more_prefetch_on() || specmoeoff::ple_spec_batch_on())) {
        I.spec_off_inited = true;
        std::string serr;
        (void)I.spec_off.init(*m_, opt.max_tokens, opt.device, serr);
    }
    if (I.spec_off_inited) {
        I.spec_off.sync_slabs(*m_);
        I.spec_off.begin_forward();
    }
#if !defined(STRATA_USE_HIP)
    // Only lazily initialize decode LRU during decode (N <= 4) so it NEVER steals VRAM from prefill DMA staging on 16 GB cards!
    if (!I.lru_tried && N <= 4 && m_->experts_host >= 128 && bw::lru_on(opt.device) && !m_->stager) {
        I.lru_tried = true;
        std::string lerr;
        I.lru.init(*m_, opt.device, 384ULL << 20, lerr);
    }
    if (I.lru.active() && N <= 4) I.lru.sync_residency(*m_, I.s);
    // Stage 8: Lazily allocate double-buffered ping-pong VRAM stager on dedicated copy stream for partial-VRAM prefill
    if (!I.pf_stage_tried && N >= 64 && !I.batch && !I.win_req && m_->experts_host > 0 && !m_->stager && m_->d_slab_ptrs && bw::host_stage_on(opt.device)) {
        I.pf_stage_tried = true;
        size_t freeb = 0, totb = 0;
        // Keep >= 384 MiB free headroom so subsequent decode/verify CUDA graphs & cuBLASLt scratch never OOM on 12-24 GB cards
        if (cudaMemGetInfo(&freeb, &totb) == cudaSuccess && freeb > (448ULL << 20)) {
            const size_t avail = freeb - (384ULL << 20);
            const size_t nsl = static_cast<size_t>(c.n_layers) * static_cast<size_t>(c.n_exp);
            int want_nbuf = (avail >= (256ULL << 20)) ? 2 : 1;
            size_t cap = (want_nbuf == 2) ? (std::min<size_t>(256ULL << 20, avail / 2) & ~size_t(255))
                                          : (std::min<size_t>(256ULL << 20, avail) & ~size_t(255));
            bool ok_st = (cap >= (64ULL << 20)) &&
                         cudaStreamCreateWithFlags(&I.s_copy, cudaStreamNonBlocking) == cudaSuccess &&
                         cudaEventCreateWithFlags(&I.ev_stage_done[0], cudaEventDisableTiming) == cudaSuccess &&
                         cudaEventCreateWithFlags(&I.ev_stage_done[1], cudaEventDisableTiming) == cudaSuccess &&
                         cudaEventCreateWithFlags(&I.ev_moe_done[0], cudaEventDisableTiming) == cudaSuccess &&
                         cudaEventCreateWithFlags(&I.ev_moe_done[1], cudaEventDisableTiming) == cudaSuccess &&
                         cudaMalloc(&I.pf_stage_buf[0], cap) == cudaSuccess &&
                         (want_nbuf < 2 || cudaMalloc(&I.pf_stage_buf[1], cap) == cudaSuccess) &&
                         cudaMalloc(&I.d_pf_stage_slabs, nsl * sizeof(const uint8_t*)) == cudaSuccess &&
                         cudaMallocHost(&I.h_pf_slabs_cur, nsl * sizeof(const uint8_t*)) == cudaSuccess &&
                         cudaMallocHost(&I.h_pf_slabs_staged, nsl * sizeof(const uint8_t*)) == cudaSuccess;
            if (ok_st) {
                I.pf_stage_nbuf = want_nbuf;
                I.pf_stage_cap = cap;
                I.pf_slabs_n = nsl;
                std::fprintf(stderr, "q4lite nv: async prefill host-expert DMA stager ready (%d x %.0f MiB VRAM)\n", want_nbuf, cap / 1048576.0);
            } else {
                (void)cudaGetLastError();
                if (I.s_copy) { cudaStreamDestroy(I.s_copy); I.s_copy = nullptr; }
                for (int i = 0; i < 2; ++i) {
                    if (I.ev_stage_done[i]) { cudaEventDestroy(I.ev_stage_done[i]); I.ev_stage_done[i] = nullptr; }
                    if (I.ev_moe_done[i]) { cudaEventDestroy(I.ev_moe_done[i]); I.ev_moe_done[i] = nullptr; }
                    if (I.pf_stage_buf[i]) { cudaFree(I.pf_stage_buf[i]); I.pf_stage_buf[i] = nullptr; }
                }
                if (I.d_pf_stage_slabs) { cudaFree(I.d_pf_stage_slabs); I.d_pf_stage_slabs = nullptr; }
                if (I.h_pf_slabs_cur) { cudaFreeHost(I.h_pf_slabs_cur); I.h_pf_slabs_cur = nullptr; }
                if (I.h_pf_slabs_staged) { cudaFreeHost(I.h_pf_slabs_staged); I.h_pf_slabs_staged = nullptr; }
                I.pf_stage_nbuf = 0;
                I.pf_stage_cap = 0;
                I.pf_slabs_n = 0;
            }
        }
    }
    const bool pf_stage_active = (N >= 64 && !I.batch && !I.win_req && I.pf_stage_nbuf > 0 && m_->experts_host > 0 && !m_->stager && m_->d_slab_ptrs != nullptr && !I.loop);
    std::vector<uint8_t> pf_layer_staged(pf_stage_active ? static_cast<size_t>(c.n_layers) : 0u, 0u);
    auto enqueue_stage_layer = [&](int il, int slot) {
        const int lb = il * c.n_exp;
        const uint8_t** h_dst = I.h_pf_slabs_staged + lb;
        uint8_t* dst_buf = I.pf_stage_buf[slot];
        size_t off = 0;
        int e_i = 0;
        bool staged_any = false;
        while (e_i < c.n_exp) {
            const int k = lb + e_i;
            const uint8_t* sp = I.h_pf_slabs_cur[k];
            const size_t bb = static_cast<size_t>(m_->experts[k].body_bytes);
            const size_t ab = (bb + 255u) & ~size_t(255);
            if (!m_->expert_in_vram[k] && sp && bb > 0 && off + ab <= I.pf_stage_cap) {
                size_t run_bytes = bb;
                const size_t off0 = off;
                h_dst[e_i] = dst_buf + off;
                off += ab;
                int e_j = e_i + 1;
                while (e_j < c.n_exp) {
                    const int kj = lb + e_j;
                    const uint8_t* spj = I.h_pf_slabs_cur[kj];
                    const size_t bbj = static_cast<size_t>(m_->experts[kj].body_bytes);
                    const size_t abj = (bbj + 255u) & ~size_t(255);
                    if (!m_->expert_in_vram[kj] && spj == sp + run_bytes && (run_bytes & 255u) == 0 && bbj == abj && off + abj <= I.pf_stage_cap) {
                        h_dst[e_j] = dst_buf + off;
                        run_bytes += bbj;
                        off += abj;
                        ++e_j;
                    } else {
                        break;
                    }
                }
                cudaMemcpyAsync(dst_buf + off0, sp, run_bytes, cudaMemcpyDefault, I.s_copy);
                staged_any = true;
                e_i = e_j;
            } else {
                h_dst[e_i] = sp;
                ++e_i;
            }
        }
        if (staged_any) {
            cudaMemcpyAsync(I.d_pf_stage_slabs + lb, h_dst, static_cast<size_t>(c.n_exp) * sizeof(const uint8_t*), cudaMemcpyHostToDevice, I.s_copy);
            cudaEventRecord(I.ev_stage_done[slot], I.s_copy);
            pf_layer_staged[il] = 1;
        }
    };
    if (pf_stage_active) {
        // Ensure prior multi-chunk forward()'s non-blocking compute stream has finished reading both staging buffers
        // and d_pf_stage_slabs before s_copy overwrites them for layer 0 of this chunk!
        cudaStreamWaitEvent(I.s_copy, I.ev_moe_done[0], 0);
        cudaStreamWaitEvent(I.s_copy, I.ev_moe_done[1], 0);
        cudaMemcpy(I.h_pf_slabs_cur, m_->d_slab_ptrs, I.pf_slabs_n * sizeof(const uint8_t*), cudaMemcpyDeviceToHost);
        cudaMemcpyAsync(I.d_pf_stage_slabs, m_->d_slab_ptrs, I.pf_slabs_n * sizeof(const uint8_t*), cudaMemcpyDeviceToDevice, I.s_copy);
        enqueue_stage_layer(0, 0);   // overlap layer 0 DMA with embed + ple + hc_attn + gdn/attn + hc_mlp!
    }
#else
    const bool pf_stage_active = false;
#endif
    const bool wide_vhead_ok = (I.win_req && !I.win_sample && logits == nullptr && m_->vhead_bp.valid() && I.vhead_sc.arena != nullptr && n_logits <= 64);
    if (n_logits > N || (n_logits > opt.logits_rows && !wide_vhead_ok)) { err = "forward: n_logits too large"; return false; }
    const auto t0 = std::chrono::steady_clock::now();
    const int D = c.D, HD = c.hcD();
    cudaStream_t s = I.s;
    cap_.clear();
    auto capture = [&](int il, const char* tag, const float* d, int width) {
        if (!opt.capture) return;
        cudaStreamSynchronize(s);
        std::vector<float> v(static_cast<size_t>(N) * width);
        cudaMemcpy(v.data(), d, v.size() * sizeof(float), cudaMemcpyDeviceToHost);
        cap_["L" + std::to_string(il) + "." + tag] = std::move(v);
    };
    auto tprev = std::chrono::steady_clock::now();
    auto sec = [&](const char* name) {
        if (!opt.profile) return;
        cudaStreamSynchronize(s);
        const auto t = std::chrono::steady_clock::now();
        prof_ms_[name] += std::chrono::duration<double, std::milli>(t - tprev).count();
        tprev = std::chrono::steady_clock::now();
    };
    ++prof_calls_;
    if (!is_stage1) {
        if (!m_->embed.p && !m_->h_embed) { err = "embed_tokens is neither on the device nor on the host"; return false; }
        if (ids != nullptr) {
            if (!cu_ok(cudaMemcpyAsync(I.d_ids, ids, N * sizeof(int), cudaMemcpyHostToDevice, s), "ids H2D", err)) return false;
            if (!m_->embed.p) {   // host-resident embedding table: gather the rows of the N tokens
                for (int i = 0; i < N; ++i) {
                    if (ids[i] < 0 || ids[i] >= c.V) { err = "forward: token id out of range"; return false; }
                    std::memcpy(I.h_embstage + static_cast<size_t>(i) * I.embrow_bytes, m_->h_embed + static_cast<size_t>(ids[i]) * I.embrow_bytes, I.embrow_bytes);
                }
                if (!cu_ok(cudaMemcpyAsync(I.d_embrows, I.h_embstage, static_cast<size_t>(N) * I.embrow_bytes, cudaMemcpyHostToDevice, s), "embed rows H2D", err)) return false;
            }
        }
    } else if (!h_pipe_in_) {
        err = "forward(stage1): missing h_pipe_in_";
        return false;
    }

    const float* const* embd_in = I.embd_rows;   // pictures: consumed by this call (set_embd_rows)
    I.embd_rows = nullptr;
    bool embd_fail = false;
    if (embd_in) {
        bool any = false;
        for (int i = 0; i < N && !any; ++i) any = embd_in[i] != nullptr;
        if (!any) embd_in = nullptr;
    }
    // ---- the pieces of a forward pass: every one is plain kernel launches (no host work, no sync), so a run of them can be captured into a CUDA graph
    auto f_embed = [&](cudaStream_t st) {
        if (bw::enabled(opt.device) && !embd_in && !opt.capture && m_->embed.p && (D & 255) == 0) {
            gpu::embed_fwht_hc_s8k(m_->embed.p, D, I.d_ids, N, c.hc, I.h, st);
            return;
        }
        if (m_->embed.p) L::embed_s8k(m_->embed.p, D, I.d_ids, N, I.x, st);
        else if (ids == nullptr && I.d_h_embed) L::embed_s8k(I.d_h_embed, D, I.d_ids, N, I.x, st);
        else L::embed_s8k(I.d_embrows, D, I.d_iota, N, I.x, st);
        L::fwht128(I.x, I.xr, N, D, st);   // the embedding rows are stored in the FWHT-128 domain
        if (embd_in) {   // pictures: the encoder's rows are in the true domain already: they replace the rotated rows (eager path only: the decode graphs never see this)
            for (int i = 0; i < N;) {
                if (!embd_in[i]) { ++i; continue; }
                int j = i + 1;
                while (j < N && embd_in[j] == embd_in[j - 1] + D) ++j;   // consecutive rows of one picture are one copy
                if (cudaMemcpyAsync(I.xr + static_cast<size_t>(i) * D, embd_in[i], static_cast<size_t>(j - i) * D * sizeof(float), cudaMemcpyHostToDevice, st) != cudaSuccess) embd_fail = true;
                i = j;
            }
        }
        gpu::hc_repeat(I.xr, N, c.hc, D, I.h, st);
    };
    // hyper-connection read: h -> x (the mixed input of the sub-layer) and raw (the inject weights); optionally xr = fwht128(x)
    static const bool no_fuse = std::getenv("STRATA_Q4_NOFUSE") != nullptr;
    auto f_hc_read = [&](const HcWeights& hw, bool want_xr, cudaStream_t st) {
        const bool use_win_tc = I.win_mode && N >= bw::win_tc_min_n(opt.device) && N <= 16 && bw::win_tc_on(opt.device) && c.hc == 4 && D == 2048 && c.hc_rank == 256;
        static const bool halo_hc_pf = halo_q4_env_sub("STRATA_HALO_Q4_HC_PF", true);
        static const bool halo_hc_q8 = halo_q4_env_sub("STRATA_HALO_Q4_HC_Q8", true);
        static const bool r4_hc_pf = [] { const char* v = std::getenv("STRATA_Q4_RDNA4_HC_PF"); return v == nullptr || std::atoi(v) != 0; }();
        bool is_gfx12_hc = false;
#if defined(STRATA_USE_HIP)
        {
            static int g12_cache[64] = {};
            const int ds = opt.device & 63;
            if (g12_cache[ds] == 0) {
                cudaDeviceProp dp{};
                g12_cache[ds] = (cudaGetDeviceProperties(&dp, opt.device) == cudaSuccess && std::strncmp(dp.gcnArchName, "gfx12", 5) == 0) ? 2 : 1;
            }
            is_gfx12_hc = (g12_cache[ds] == 2);
        }
#endif
        if (!no_fuse && N >= 1 && N <= 16 && gpu::rdna23_hc_on(opt.device) && d_s8f_on() && !hw.down.qp && !hw.up.qp && hw.down.p && hw.up.p && hw.down.code == 8 && hw.up.code == 8 &&
            (!hw.inject.p || (!hw.inject.qp && hw.inject.code == 8)) && gpu::hc_fused_ok(c.hc, D, c.hc_rank, HD, N) &&
            (N == 1 || !gpu::rdna23_exact_enabled())) {   // EXACT: N = 2..16 run the switch-off path's unfused chain (hc_norm, fwht128, gemv_dense, hc_down_act, hc_mix): this fused read's arithmetic differs there (mixed input x, RX 7900 XT, N = 3); N = 1 is the switch-off path's own kernel family
            gpu::hc_read_fused_f_rdna23(I.h, hw.norm, hw.down.p, hw.up.p, hw.inject.p, c.hc, D, c.hc_rank, c.eps, N, I.hn, I.rot, I.t, I.raw, I.x, st);
        } else if ((I.halo == 2 || (is_gfx12_hc && r4_hc_pf && gpu::g_pf_i8_dense == 1)) && !no_fuse && halo_hc_pf && N >= 128 && hw.down.p && hw.up.p && hw.down.code == 8 && hw.up.code == 8 &&
            (!hw.inject.p || hw.inject.code == 8) &&
            gpu::hc_read_prefill_halo(I.h, hw.norm, hw.down.p, hw.up.p, hw.inject.p, c.hc, D, c.hc_rank, c.eps, N, I.rot, I.u, I.t, I.trot, I.raw, I.x, st,
                                      hw.down.qp, hw.down.ep, hw.up.qp, hw.up.ep)) {
            // STRATA_HALO_Q4 / RDNA4 fast form (HIP gfx11/gfx12): fused prefill HC read (~112 GB -> ~31 GB DRAM per 4K chunk)
        } else if (I.halo && !no_fuse && d_s8f_on() && !hw.down.qp && !hw.up.qp && hw.down.p && hw.up.p && hw.down.code == 8 && hw.up.code == 8 &&
            (!hw.inject.p || (!hw.inject.qp && hw.inject.code == 8)) && gpu::hc_fused_ok_halo(c.hc, D, c.hc_rank, HD, N) &&
            (N <= 4 || I.win_mode || (I.batch && !I.seg))) {
            // STRATA_HALO_Q4 (no packed copies on Strix Halo): 1..64 rows over file-form S8_K using weight-reusing k_hc_up_mix_mfn<4, NT>; fast form uses Q8_1 + v_dot4 down/inject
            if (I.halo == 2 && halo_hc_q8)
                gpu::hc_read_fused_fn_q8(I.h, hw.norm, hw.down.p, hw.up.p, hw.inject.p, c.hc, D, c.hc_rank, c.eps, N, I.hn, I.rot, I.t, I.raw, I.x, st);
            else
                gpu::hc_read_fused_fn_halo(I.h, hw.norm, hw.down.p, hw.up.p, hw.inject.p, c.hc, D, c.hc_rank, c.eps, N, I.hn, I.rot, I.t, I.raw, I.x, st);
        } else if (!no_fuse && N == 1 && d_s8f_on() && !hw.down.qp && !hw.up.qp && hw.down.p && hw.up.p && hw.down.code == 8 && hw.up.code == 8 && (!hw.inject.p || (!hw.inject.qp && hw.inject.code == 8)) &&
            gpu::hc_fused_ok(c.hc, D, c.hc_rank, HD, N)) {
            gpu::hc_read_fused_f(I.h, hw.norm, hw.down.p, hw.up.p, hw.inject.p, c.hc, D, c.hc_rank, c.eps, I.hn, I.rot, I.t, I.raw, I.x, st);   // file-form S8_K, no packed copy
        } else if (!no_fuse && !use_win_tc && N > 1 && N <= 16 && (m_->odce8_rht || bw::s8f_on(opt.device) || (bw::enabled(opt.device) && I.win_mode)) && d_s8f_on() && !hw.down.qp && !hw.up.qp && hw.down.p && hw.up.p && hw.down.code == 8 && hw.up.code == 8 &&
                   (!hw.inject.p || (!hw.inject.qp && hw.inject.code == 8)) && gpu::hc_fused_ok(c.hc, D, c.hc_rank, HD, N) && (N <= 4 || I.win_mode || I.spec_verify || (I.batch && !I.seg && opt.max_tokens >= 16))) {
            gpu::hc_read_fused_fn(I.h, hw.norm, hw.down.p, hw.up.p, hw.inject.p, c.hc, D, c.hc_rank, c.eps, N, I.hn, I.rot, I.t, I.raw, I.x, st);
        } else if (!no_fuse && !use_win_tc && hw.down.qp && hw.up.qp && (!has_data(hw.inject) || hw.inject.qp) && gpu::hc_fused_ok(c.hc, D, c.hc_rank, HD, N) && (N <= 4 || I.win_mode || I.spec_verify || (I.batch && !I.seg && opt.max_tokens >= 16))) {   // 5..16 rows only in a verify/batched step (prompt chunks keep today's unfused path)
            gpu::hc_read_fused(I.h, hw.norm, hw.down.qp, hw.down.ep, hw.up.qp, hw.up.ep, has_data(hw.inject) ? hw.inject.qp : nullptr, has_data(hw.inject) ? hw.inject.ep : nullptr, c.hc, D, c.hc_rank, c.eps, N, I.hn,
                               I.rot, I.t, I.raw, I.x, st);
        } else {
            bool fast_hc_done = false;
#if !defined(STRATA_USE_HIP)
            if (!no_fuse && N >= 64 && bw::fast_mode(opt.device) && bw::hc_prefill_on(opt.device) &&
                bw::device_profile(opt.device).has_tc_sm80 &&
                c.hc == 4 && D == 2048 && c.hc_rank == 256 &&
                has_data(hw.down) && hw.down.code == 8 && has_data(hw.up) && hw.up.code == 8 && (!has_data(hw.inject) || hw.inject.code == 8)) {
                gpu::hc_prefill_norm_rot_inj_f16(I.h, hw.norm, hw.inject.qp, hw.inject.ep, hw.inject.p, c.hc, D, c.eps, N, I.hn, I.rot, I.raw, st);
                if (gpu::bw_dense_gemm_cublaslt_x16(hw.down.p, hw.down.code, hw.down.qp, hw.down.ep, c.hc_rank, HD, I.rot, N, I.t, c.hc_rank, opt.device, st)) {
                    gpu::hc_down_act_rot_prefill(I.t, N, c.hc_rank, c.hc, nullptr, I.trot, st);
                    gpu::hc_prefill_up_mix_tc_f16(I.trot, hw.up.qp, hw.up.ep, hw.up.p, I.h, hw.norm, I.hn, c.hc, D, N, I.x, st);
                    fast_hc_done = true;
                }
            }
#endif
            if (!fast_hc_done) {
                if (!no_fuse && (N >= 16 || use_win_tc) && (bw::hc_prefill_on(opt.device) || use_win_tc) && D == 2048 && c.hc_rank == 256) {
                    gpu::hc_norm_rot_prefill(I.h, hw.norm, c.hc, D, c.eps, N, I.hn, I.rot, st);
                    bool rot_q = false;
#if !defined(STRATA_USE_HIP)
                    if (use_win_tc && gpu::bw_verify_dense_prequant(I.rot, N, HD, opt.device, st)) {
                        rot_q = true;
                        if (!gpu::bw_verify_dense_use_x(hw.down.p, hw.down.code, hw.down.rows, hw.down.cols, hw.down.qp, hw.down.ep, N, I.t, c.hc_rank, opt.device, st)) {
                            gemv_dense(hw.down, I.rot, N, I.t, c.hc_rank, st);
                        }
                        if (has_data(hw.inject) && !gpu::bw_verify_dense_use_x(hw.inject.p, hw.inject.code, hw.inject.rows, hw.inject.cols, hw.inject.qp, hw.inject.ep, N, I.raw, c.hc, opt.device, st)) {
                            gemv_dense(hw.inject, I.rot, N, I.raw, c.hc, st);
                        }
                    }
#endif
                    if (!rot_q) gemv_dense(hw.down, I.rot, N, I.t, c.hc_rank, st);
                    gpu::hc_down_act_rot_prefill(I.t, N, c.hc_rank, c.hc, I.trot, nullptr, st);
                    gemv_dense(hw.up, I.trot, N, I.u, HD, st);
                    gpu::hc_mix(I.u, I.hn, N, c.hc, D, I.x, st);
                    if (!rot_q && has_data(hw.inject)) gemv_dense(hw.inject, I.rot, N, I.raw, c.hc, st);
                } else {
                    gpu::hc_norm(I.h, hw.norm, N, c.hc, D, c.eps, I.hn, st);
                    L::fwht128(I.hn, I.rot, N, HD, st);
                    gemv_dense(hw.down, I.rot, N, I.t, c.hc_rank, st);
                    gpu::hc_down_act(I.t, N, c.hc_rank, c.hc, st);
                    L::fwht128(I.t, I.trot, N, c.hc_rank, st);
                    gemv_dense(hw.up, I.trot, N, I.u, HD, st);
                    gpu::hc_mix(I.u, I.hn, N, c.hc, D, I.x, st);
                    if (has_data(hw.inject)) gemv_dense(hw.inject, I.rot, N, I.raw, c.hc, st);
                }
            }
        }
        if (want_xr) L::fwht128(I.x, I.xr, N, D, st);
    };
    auto f_inject = [&](cudaStream_t st) { gpu::hc_inject(I.h, I.y, I.raw, N, c.hc, D, st); };
    std::string stage_err;   // the SSD tier's failure (f_moe cannot return one)
    auto ensure_cpu_moe = [&]() {
        if (I.cpu_moe_tried) return;
        I.cpu_moe_tried = true;
        if (!gpu::rdna23_cpu_moe_on(opt.device) || m_->experts_host <= 0 || m_->stager || !m_->d_vram_slab_ptrs || m_->rdna23_host_slabs.empty()) return;
        if (!cpu::rdna23_avx512_supported()) return;
        const int max_cn = std::min(128, opt.max_tokens);
        std::string cerr;
        if (I.cpu_pool.init(max_cn, c.top_k, D, c.I_moe, nullptr) &&
            cu_ok(cudaMallocHost(reinterpret_cast<void**>(&I.h_cpu_ridx), static_cast<size_t>(opt.max_tokens) * c.top_k * sizeof(int)), "cpu ridx", cerr) &&
            cu_ok(cudaMallocHost(reinterpret_cast<void**>(&I.h_cpu_xr), static_cast<size_t>(max_cn) * D * sizeof(float)), "cpu xr", cerr) &&
            cu_ok(cudaMallocHost(reinterpret_cast<void**>(&I.h_cpu_ye), static_cast<size_t>(max_cn) * c.top_k * D * sizeof(float)), "cpu ye", cerr) &&
            cu_ok(cudaEventCreateWithFlags(&I.ev_rdna_cpu, cudaEventDisableTiming), "ev_rdna_cpu", cerr) &&
            cu_ok(cudaEventCreateWithFlags(&I.ev_rdna_h2d, cudaEventDisableTiming), "ev_rdna_h2d", cerr)) {
            I.cpu_max_n = max_cn;
            I.h_cpu_slabs.resize(m_->experts.size());
            for (size_t k = 0; k < m_->experts.size(); ++k) {
                const ExpertDesc& ed = m_->experts[k];
                I.h_cpu_slabs[k] = cpu::ExpertSlab{m_->rdna23_host_slabs[k], static_cast<uint8_t>(ed.gu_code), static_cast<uint8_t>(ed.dn_code), static_cast<uint32_t>(ed.dn_off)};
            }
            I.h_cpu_mask.resize(c.n_exp);
            I.h_cpu_missed_pairs.resize(static_cast<size_t>(max_cn) * c.top_k);
            I.cpu_moe_ready = true;
        }
    };
    auto ensure_pf_stage = [&]() {
        if (I.rdna_pf_stage_tried) return;
        I.rdna_pf_stage_tried = true;
        if (!gpu::rdna23_pf_stage_on(opt.device) || m_->experts_host <= 0 || m_->stager || !m_->d_vram_slab_ptrs || m_->rdna23_host_slabs.empty()) return;
        size_t free_b = 0, tot_b = 0;
        if (cudaMemGetInfo(&free_b, &tot_b) != cudaSuccess) return;
        const size_t headroom_mb = static_cast<size_t>(std::max(64, env_int("STRATA_RDNA23_PF_HEADROOM_MB", 128)));
        const size_t target_mb = static_cast<size_t>(gpu::rdna23_pf_stage_mib());   // (q4_main.cpp added it to the VRAM reserve: q4_rdna23_stage_reserve_mib)
        const size_t headroom = headroom_mb << 20;
        if (free_b <= headroom + (32ull << 20)) return;
        const size_t avail_mb = (free_b - headroom) >> 20;
        const size_t use_mb = std::min(target_mb, avail_mb);
        if (use_mb < 32) return;
        const size_t bytes = use_mb << 20;
        if (cudaMalloc(reinterpret_cast<void**>(&I.d_pf_stage), bytes) != cudaSuccess) {
            I.d_pf_stage = nullptr;
            return;
        }
        const int slots = 64;
        if (cudaMalloc(reinterpret_cast<void**>(&I.d_stage_slab_ptrs), m_->experts.size() * sizeof(const uint8_t*)) != cudaSuccess ||
            cudaMemset(const_cast<const uint8_t**>(I.d_stage_slab_ptrs), 0, m_->experts.size() * sizeof(const uint8_t*)) != cudaSuccess ||
            cudaMallocHost(reinterpret_cast<void**>(&I.h_stage_slab_ptrs), static_cast<size_t>(slots) * c.n_exp * sizeof(const uint8_t*)) != cudaSuccess) {
            cudaFree(I.d_pf_stage); I.d_pf_stage = nullptr;
            cudaFree(I.d_stage_slab_ptrs); I.d_stage_slab_ptrs = nullptr;
            if (I.h_stage_slab_ptrs) { cudaFreeHost(I.h_stage_slab_ptrs); I.h_stage_slab_ptrs = nullptr; }
            return;
        }
        if (!I.h_cpu_ridx) {
            if (cudaMallocHost(reinterpret_cast<void**>(&I.h_cpu_ridx), static_cast<size_t>(opt.max_tokens) * c.top_k * sizeof(int)) != cudaSuccess) {
                cudaFree(I.d_pf_stage); I.d_pf_stage = nullptr;
                cudaFree(I.d_stage_slab_ptrs); I.d_stage_slab_ptrs = nullptr;
                cudaFreeHost(I.h_stage_slab_ptrs); I.h_stage_slab_ptrs = nullptr;
                return;
            }
        }
        if (!I.ev_rdna_h2d) {
            if (cudaEventCreateWithFlags(&I.ev_rdna_h2d, cudaEventDisableTiming) != cudaSuccess) {
                cudaFree(I.d_pf_stage); I.d_pf_stage = nullptr;
                cudaFree(I.d_stage_slab_ptrs); I.d_stage_slab_ptrs = nullptr;
                cudaFreeHost(I.h_stage_slab_ptrs); I.h_stage_slab_ptrs = nullptr;
                return;
            }
        }
        I.pf_stage_bytes = bytes;
        I.h_stage_slots = slots;
        I.pf_stage_ready = true;
    };
    auto copy_cpu_ye_coalesced = [&](int n_missed, cudaStream_t dst_stream) {
        if (n_missed <= 0) return;
        std::sort(I.h_cpu_missed_pairs.begin(), I.h_cpu_missed_pairs.begin() + n_missed);
        for (int idx0 = 0; idx0 < n_missed;) {
            int idx1 = idx0 + 1;
            while (idx1 < n_missed && I.h_cpu_missed_pairs[idx1] == I.h_cpu_missed_pairs[idx1 - 1] + 1) ++idx1;
            const int p0 = I.h_cpu_missed_pairs[idx0];
            const size_t cnt_elems = static_cast<size_t>(idx1 - idx0) * D;
            cudaMemcpyAsync(I.ye + static_cast<size_t>(p0) * D, I.h_cpu_ye + static_cast<size_t>(p0) * D, cnt_elems * sizeof(float), cudaMemcpyHostToDevice, dst_stream);
            idx0 = idx1;
        }
    };
    auto f_moe = [&](int il, cudaStream_t st, bool fuse_inject = false) {
        const MoeLayer& e = m_->layers[il].moe;
        const bool is_verify = I.win_mode || I.spec_verify;
        L::fwht128(I.x, I.xr, N, D, st);   // x in the FWHT-128 domain: the shared expert's dense weights and the routed experts read it
        // Phase 2 PR 2.2: MonoMoE + Mirage Weight-Major SwapAB MoE (M = 1..8, folded shared expert id=256, W2_TABLE, LAST-32 L2 prefetch).
        // Off by default (STRATA_Q4_MONOMOE=1); STRATA_Q4_MONOMOE_EXACT=1 / STRATA_Q4_ARCH_EXACT=1 selects FP32 reference tier.
        if (!m_->odce8_rht && arch::monomoe_on(opt.device) && N >= 1 && N <= 8 && !m_->stager && m_->experts_host == 0 && !opt.profile &&
            e.sh_gate.p != nullptr && e.sh_up.p != nullptr && e.sh_down.p != nullptr &&
            c.n_exp <= 256 && c.top_k <= 8 && D <= 2048 && c.I_moe <= 512 && c.I_shared == c.I_moe) {
            gpu::moe_monomoe_prefetch_last32(m_->d_sec4, m_->d_experts, il, c.n_exp, m_->d_slab_ptrs, c.I_moe, opt.device, st);
            const bool fused_r = !std::getenv("STRATA_Q4_NOFUSE") && gpu::router_fused_ok(c.n_exp, D, c.top_k, N);
            if (fused_r) {
                if (e.gate_bf16) gpu::router_fused_bf16(e.gate_bf16, I.x, e.sh_gate_w, c.n_exp, D, c.top_k, c.norm_topk, N, I.rlog, I.sg, I.ridx, I.rw, I.rctr, st);
                else gpu::router_fused(e.gate, I.x, e.sh_gate_w, c.n_exp, D, c.top_k, c.norm_topk, N, I.rlog, I.sg, I.ridx, I.rw, I.rctr, st);
            } else {
                if (e.gate_bf16) gpu::gemv_bf16(e.gate_bf16, c.n_exp, D, I.x, N, I.rlog, st);
                else L::gemv_f32(e.gate, c.n_exp, D, I.x, N, I.rlog, st);
                gpu::route_topk(I.rlog, N, c.n_exp, c.top_k, c.norm_topk, I.ridx, I.rw, st);
                L::gemv_f32(e.sh_gate_w, 1, D, I.x, N, I.sg, st);
            }
            if (m_->d_usage) elastic_count_route(I.ridx, N * c.top_k, il, c.n_exp, m_->d_usage, st);
            gpu::MonoMoeSharedDesc shd{e.sh_gate.p, e.sh_gate.code, e.sh_up.p, e.sh_up.code, e.sh_down.p, e.sh_down.code};
            if (gpu::moe_monomoe_swapab(m_->d_sec4, m_->d_experts, il, c.n_exp, m_->d_slab_ptrs, shd,
                                        I.ridx, I.rw, I.sg, I.xr, N, c.top_k, D, c.I_moe,
                                        I.y, arch::monomoe_exact(), opt.device, st)) {
                if (fuse_inject) gpu::hc_inject(I.h, I.y, I.raw, N, c.hc, D, st);
                return;
            }
        }
        // the shared expert on a second stream (fork / join with events: also inside a captured graph on CUDA; on HIP with STRATA_Q4_ARCH=1, single-stream inside hipGraph only so eager prefill keeps dual-stream overlap)
        const bool halo_one_stream = I.halo != 0 && halo_q4_env_sub("STRATA_HALO_Q4_GRAPH", true);
#if defined(STRATA_USE_HIP)
        // On RDNA4 ROCm 7.10 (R9700 gfx1201), dual-stream hipGraph overlaps shared expert (+7.5% faster: 82.6 vs 76.9 tok/s,
        // 15.6 vs 17.4 ms/round); keep graph-scoped single-stream opt-in via STRATA_HIP_GRAPH_1STREAM=1 for older ROCm stacks.
        const bool hip_in_graph = strata::core::q4_arch_env_on("STRATA_HIP_GRAPH_1STREAM") &&
            (I.win_mode || (I.graphs && !embd_in && !I.batch && N == 1 && n_logits <= 1 && !opt.capture && !opt.profile && !m_->stager));
#else
        constexpr bool hip_in_graph = false;
#endif
        const char* os_env = std::getenv("STRATA_Q4_ONE_STREAM");
#if defined(STRATA_USE_HIP)
        const bool one_stream_req = os_env ? (os_env[0] != '0') : m_->odce8_rht;
#else
        const bool one_stream_req = os_env && os_env[0] != '0';
#endif
        const bool two = !opt.profile && I.s2 && !hip_in_graph && !one_stream_req && !halo_one_stream;
        cudaStream_t s2 = two ? I.s2 : st;
        if (two) { cudaEventRecord(I.ev_fork, st); cudaStreamWaitEvent(s2, I.ev_fork, 0); }
#if defined(STRATA_USE_HIP)
        const bool sh_min = (gpu::g_pf_i8_dense > 0 && N >= 32) || (N >= 16 && !is_verify && ((!gpu::rdna23_exact_enabled() && gpu::rdna23_rdna2_pf_on(opt.device)) || gpu::rdna2_dense_pf_on(opt.device)));
#else
        const bool sh_min = gpu::g_dense_tc_min_n > 0 && N >= gpu::g_dense_tc_min_n;
#endif
        bool sh_win_tc = false;
#if !defined(STRATA_USE_HIP)
        if (I.win_mode && N >= bw::win_tc_min_n(opt.device) && (N <= 16 || bw::exact_mode(opt.device)) && bw::win_tc_on(opt.device)) {
            sh_win_tc = true;
            for (int off = 0; off < N && sh_win_tc; off += 16) {
                const int nb = std::min(16, N - off);
                sh_win_tc = gpu::bw_verify_dense_prequant(I.xr + static_cast<size_t>(off) * D, nb, D, opt.device, s2) &&
                            gpu::bw_verify_dense_use_x(e.sh_gate.p, e.sh_gate.code, e.sh_gate.rows, e.sh_gate.cols, e.sh_gate.qp, e.sh_gate.ep, nb, I.sh_a + static_cast<size_t>(off) * c.I_shared, c.I_shared, opt.device, s2) &&
                            gpu::bw_verify_dense_use_x(e.sh_up.p, e.sh_up.code, e.sh_up.rows, e.sh_up.cols, e.sh_up.qp, e.sh_up.ep, nb, I.shr + static_cast<size_t>(off) * c.I_shared, c.I_shared, opt.device, s2);
            }
        }
#endif
        const bool sh_tc = !sh_win_tc && N > 1 && sh_min && gpu::dense_gemm(e.sh_gate.p, e.sh_gate.code, e.sh_gate.rows, e.sh_gate.cols, e.sh_gate.qp, e.sh_gate.ep, I.xr, N, I.sh_a, c.I_shared, s2) &&
                           gpu::dense_gemm_reuse(e.sh_up.p, e.sh_up.code, e.sh_up.rows, e.sh_up.cols, e.sh_up.qp, e.sh_up.ep, I.xr, N, I.shr, c.I_shared, s2);
        bool xr_q8_ready = false;
        bool sh_down_done = false;
        if (sh_win_tc || sh_tc) {
            gpu::swiglu_mul(I.sh_a, I.shr, I.sh_a, static_cast<size_t>(N) * c.I_shared, s2);   // verify & prefill batches: tensor-core GEMMs + SwiGLU
#if defined(STRATA_USE_HIP)
            if (sh_tc && gpu::g_pf_i8_dense > 0 && N >= 16 && (c.I_shared & 255) == 0 &&
                (e.sh_down.code == 4 || e.sh_down.code == 5 || e.sh_down.code == 6 || e.sh_down.code == 8)) {
                sh_down_done = gpu::dense_gemm_fwht(e.sh_down.p, e.sh_down.code, e.sh_down.rows, e.sh_down.cols, e.sh_down.qp, e.sh_down.ep, I.sh_a, N, I.sh_y, D, s2);
            }
#endif
        } else if (I.halo == 2 && !two && g_halo_dense_q8 && I.moe.q8_max > 0 && N <= I.moe.q8_max && e.sh_gate.code == 8 && e.sh_up.code == 8 && e.sh_gate.p && e.sh_up.p) {
            gpu::quant_q8(I.xr, I.moe.q8x, N, D, false, st);
            xr_q8_ready = true;
            gpu::gemv2_swiglu_s8_q8_halo(e.sh_gate.p, e.sh_up.p, c.I_shared, D, I.moe.q8x, N, I.sh_a, c.I_shared, st);
        } else if (e.sh_gate.qp && e.sh_gate.ep && e.sh_up.qp && e.sh_up.ep) {
            gpu::gemv2_swiglu_s8_split(e.sh_gate.qp, e.sh_gate.ep, e.sh_up.qp, e.sh_up.ep, c.I_shared, D, I.xr, N, I.sh_a, c.I_shared, s2);
        } else {
            L::gemv2_swiglu_s8(e.sh_gate.p, e.sh_up.p, c.I_shared, D, I.xr, N, 0.0f, false, I.sh_a, c.I_shared, s2);
        }
        if (!sh_down_done) {
            L::fwht128(I.sh_a, I.shr, N, c.I_shared, s2);
            gemv_dense(e.sh_down, I.shr, N, I.sh_y, D, s2);
        }
        const bool fused_router_wide = I.win_mode && N > 16 && N <= 64 && bw::exact_mode(opt.device) && !std::getenv("STRATA_Q4_NOFUSE") && gpu::router_fused_ok(c.n_exp, D, c.top_k, 16);
        const bool fused_router = fused_router_wide || (!std::getenv("STRATA_Q4_NOFUSE") &&
                                  ((gpu::router_fused_ok(c.n_exp, D, c.top_k, N) && (N <= 4 || (I.win_mode && N <= 16) || I.spec_verify)) ||
                                   (I.halo == 2 && I.batch && !I.seg && gpu::router_fused_ok_halo(c.n_exp, D, c.top_k, N))));   // (spec_verify: only STRATA_RDNA23 MTP windows set it)
        if (!fused_router) L::gemv_f32(e.sh_gate_w, 1, D, I.x, N, I.sg, s2);   // BF16 tensors are plain (unrotated x)
        if (two) cudaEventRecord(I.ev_join, s2);
        if (fused_router_wide) {
            for (int off = 0; off < N; off += 16) {
                const int nb = std::min(16, N - off);
                if (e.gate_bf16) {
                    gpu::router_fused_bf16(e.gate_bf16, I.x + static_cast<size_t>(off) * D, e.sh_gate_w, c.n_exp, D, c.top_k, c.norm_topk, nb,
                                           I.rlog + static_cast<size_t>(off) * c.n_exp, I.sg + off,
                                           I.ridx + static_cast<size_t>(off) * c.top_k, I.rw + static_cast<size_t>(off) * c.top_k, I.rctr, st);
                } else {
                    gpu::router_fused(e.gate, I.x + static_cast<size_t>(off) * D, e.sh_gate_w, c.n_exp, D, c.top_k, c.norm_topk, nb,
                                      I.rlog + static_cast<size_t>(off) * c.n_exp, I.sg + off,
                                      I.ridx + static_cast<size_t>(off) * c.top_k, I.rw + static_cast<size_t>(off) * c.top_k, I.rctr, st);
                }
            }
        } else if (fused_router) {
            if (e.gate_bf16) {
                gpu::router_fused_bf16(e.gate_bf16, I.x, e.sh_gate_w, c.n_exp, D, c.top_k, c.norm_topk, N, I.rlog, I.sg, I.ridx, I.rw, I.rctr, st);
            } else {
                gpu::router_fused(e.gate, I.x, e.sh_gate_w, c.n_exp, D, c.top_k, c.norm_topk, N, I.rlog, I.sg, I.ridx, I.rw, I.rctr, st);   // router + shared-expert gate dot + softmax/top-k in one launch
            }
        } else {
            if (e.gate_bf16) gpu::gemv_bf16(e.gate_bf16, c.n_exp, D, I.x, N, I.rlog, st);
            else L::gemv_f32(e.gate, c.n_exp, D, I.x, N, I.rlog, st);
            gpu::route_topk(I.rlog, N, c.n_exp, c.top_k, c.norm_topk, I.ridx, I.rw, st);
        }
        if (m_->d_usage) elastic_count_route(I.ridx, N * c.top_k, il, c.n_exp, m_->d_usage, st);   // Q4-ELASTIC: the usage of the experts, counted on the device
        if (opt.profile) sec("router_shared");
        if (m_->stager && !m_->stager->stage(il, N * c.top_k, I.ridx, st, stage_err) && stage_err.empty()) stage_err = "expert staging failed";   // the SSD tier: the selected experts become addressable
        if (!m_->odce8_rht && gpu::rdna23_check_device(opt.device).active) {
            // owner/gpu-rdna23 (STRATA_RDNA23=1 on an RX 7900 XT / RX 6700 XT that passed its device guard): its layer path as it had it,
            // the Zen 5 CPU / VRAM hybrid, the staged prefill experts and moe_routed_rdna23. Every other device takes the path below.
            const int lb = il * c.n_exp;
            const int P = N * c.top_k;
            const bool rdna2_pf = (N >= 16) && !is_verify && gpu::rdna23_rdna2_pf_on(opt.device);
            const bool tc_code_lists = (N >= 16) && !is_verify && gpu::rdna23_pf_direct_on(opt.device);
            const int grp_min = I.win_mode ? 0 : (is_verify && gpu::rdna23_mtp_on(opt.device) ? 2 : opt.moe_tc_min_n);
            // The CPU expert gives the GPU float path's bits (moe_gu / moe_dn), not the tensor-core grouped path's.  Under STRATA_RDNA23_EXACT a host
            // expert goes to the CPU only where the switch-off path would run that float path: no tensor-core route, or a chunk below its minimum
            // (on the RX 7900 XT the switch-off path takes WMMA from tc_min_n tokens on; the RX 6700 XT has no tensor-core route).
            const bool cpu_ok_exact = !gpu::rdna23_exact_enabled() || !I.moe.tc || N < I.moe.tc_min_n || !I.moe.gw.perm || !tc_codes_ok(*m_, I.moe);

            // Regime 1: concurrent GPU (VRAM experts) + 12-core Zen 5 AVX-512 CPU (host-spilled experts) for N <= 16 (decode & MTP verify) or small tail chunks when pf_stage is off.
            const bool want_cpu_hybrid = cpu_ok_exact && (N <= 16) && (N < 16 || is_verify || !gpu::rdna23_pf_stage_on(opt.device)) &&
                                         !I.graphs && !I.win_mode && !m_->stager && m_->experts_host > 0 &&
                                         m_->d_vram_slab_ptrs && !m_->rdna23_host_slabs.empty() && gpu::rdna23_cpu_moe_on(opt.device);
            // Regime 2: async VRAM staging buffer for prefill (N >= 16) when experts_host > 0.
            const bool want_pf_stage = (N >= 16) && !is_verify && !I.graphs && !I.win_mode && !m_->stager &&
                                       m_->experts_host > 0 && m_->d_vram_slab_ptrs && !m_->rdna23_host_slabs.empty() && gpu::rdna23_pf_stage_on(opt.device);

            bool handled = false;
            if (want_cpu_hybrid) {
                ensure_cpu_moe();
                if (I.cpu_moe_ready && N <= I.cpu_max_n) {
                    handled = true;
                    for (int eid = 0; eid < c.n_exp; ++eid) I.h_cpu_slabs[lb + eid].body = m_->rdna23_host_slabs[lb + eid];
                    cudaMemcpyAsync(I.h_cpu_ridx, I.ridx, static_cast<size_t>(P) * sizeof(int), cudaMemcpyDeviceToHost, st);
                    cudaMemcpyAsync(I.h_cpu_xr, I.xr, static_cast<size_t>(N) * D * sizeof(float), cudaMemcpyDeviceToHost, st);
                    cudaEventRecord(I.ev_rdna_cpu, st);
                    // Launch VRAM experts concurrently on st (skipping host experts via d_vram_slab_ptrs)
                    moe_routed_rdna23(*m_, I.moe, grp_min, il, N, I.ridx, I.xr, I.gu, I.act, I.ye, st, m_->d_vram_slab_ptrs, false, false, false);
                    while (cudaEventQuery(I.ev_rdna_cpu) == cudaErrorNotReady) {}
                    const int n_missed = I.cpu_pool.run_layer(I.h_cpu_slabs.data() + lb, c.n_exp, I.h_cpu_ridx, N, c.top_k, D, c.I_moe,
                                                              I.h_cpu_xr, I.h_cpu_ye, I.h_cpu_missed_pairs.data(), nullptr, 0.0f, false);
                    if (n_missed > 0) {
                        copy_cpu_ye_coalesced(n_missed, s2);
                        if (two) {
                            cudaEventRecord(I.ev_rdna_h2d, s2);
                            cudaStreamWaitEvent(st, I.ev_rdna_h2d, 0);
                        }
                    }
                }
            } else if (want_pf_stage) {
                if (N < 128 && gpu::rdna23_cpu_moe_on(opt.device)) ensure_cpu_moe();
                ensure_pf_stage();
                if (I.pf_stage_ready) {
                    handled = true;
                    cudaMemcpyAsync(I.h_cpu_ridx, I.ridx, static_cast<size_t>(P) * sizeof(int), cudaMemcpyDeviceToHost, st);
                    cudaStreamSynchronize(st);

                    std::vector<int> exp_cnt_h(static_cast<size_t>(std::max(0, c.n_exp)), 0);   // (was int[256]: a model with more experts overflowed it)
                    for (int p = 0; p < P; ++p) {
                        const int eid = I.h_cpu_ridx[p];
                        if (eid >= 0 && eid < c.n_exp) ++exp_cnt_h[eid];
                    }
                    int vram_hits = 0, cold_cpu_cnt = 0;
                    std::vector<int> stage_list;
                    stage_list.reserve(c.n_exp);
                    if (static_cast<int>(I.h_cpu_mask.size()) < c.n_exp) I.h_cpu_mask.resize(c.n_exp);
                    for (int eid = 0; eid < c.n_exp; ++eid) {
                        I.h_cpu_mask[eid] = 0;
                        if (exp_cnt_h[eid] == 0) continue;
                        if (m_->rdna23_vram_slabs[lb + eid]) {
                            ++vram_hits;
                        } else if (m_->rdna23_host_slabs[lb + eid]) {
                            if (cpu_ok_exact && I.cpu_moe_ready && N < 128 && exp_cnt_h[eid] <= 3) {
                                I.h_cpu_mask[eid] = 1;
                                ++cold_cpu_cnt;
                            } else {
                                stage_list.push_back(eid);
                            }
                        }
                    }

                    // Partition stage_list into chunks fitting within I.pf_stage_bytes.
                    struct StageChunk {
                        int slot = 0;
                        int active_tiles = -1;
                        int h_cnt[32]{};
                        std::vector<int> exps;
                        std::vector<size_t> offs;
                    };
                    std::vector<StageChunk> chunks;
                    for (size_t idx_s = 0; idx_s < stage_list.size();) {
                        StageChunk ch;
                        ch.slot = static_cast<int>(chunks.size()) % I.h_stage_slots;
                        size_t used = 0;
                        while (idx_s < stage_list.size()) {
                            const int eid = stage_list[idx_s];
                            const size_t b = (static_cast<size_t>(m_->experts[lb + eid].body_bytes) + 255) & ~size_t(255);
                            if (used + b > I.pf_stage_bytes && !ch.exps.empty()) break;
                            if (b > I.pf_stage_bytes) {
                                // Single slab somehow larger than staging buffer: fall back to cold CPU or host pointer directly
                                if (I.cpu_moe_ready && N <= I.cpu_max_n) { I.h_cpu_mask[eid] = 1; ++cold_cpu_cnt; }
                                ++idx_s;
                                continue;
                            }
                            ch.exps.push_back(eid);
                            ch.offs.push_back(used);
                            used += b;
                            ++idx_s;
                        }
                        if (!ch.exps.empty()) chunks.push_back(std::move(ch));
                    }

                    // Precompute w.tn to match grouped_tc_route_rdna23 / rdna2_grouped_route (tn = 32) so we can supply exact host_code_ntiles & active tile count.
                    static const int force_tc_tn = std::getenv("STRATA_Q4_TC_TN") ? std::atoi(std::getenv("STRATA_Q4_TC_TN")) : 0;
                    const int avg_p = P / std::max(1, c.n_exp);
                    const int pred_tn = rdna2_pf ? 32 : ((force_tc_tn == 16 || force_tc_tn == 32 || force_tc_tn == 64) ? force_tc_tn : avg_p >= 40 ? 64 : avg_p >= 12 ? 32 : 16);
                    auto fill_cnt = [&](const uint8_t* const* sp_arr, int out_c[32]) -> int {
                        for (int i = 0; i < 32; ++i) out_c[i] = 0;
                        int tot_tiles = 0;
                        for (int eid = 0; eid < c.n_exp; ++eid) {
                            if (exp_cnt_h[eid] == 0 || !sp_arr[eid]) continue;
                            const int tiles = (exp_cnt_h[eid] + pred_tn - 1) / pred_tn;
                            tot_tiles += tiles;
                            const ExpertDesc& ed = m_->experts[lb + eid];
                            if (ed.gu_code >= 1 && ed.gu_code <= 13) out_c[ed.gu_code] += tiles;
                            if (ed.dn_code >= 1 && ed.dn_code <= 13) out_c[16 + ed.dn_code] += tiles;
                        }
                        return tot_tiles;
                    };

                    // If host-side staging slots overflowed (impossible with 64 slots unless huge slabs), serialize safely on st.
                    const bool use_tc_lists = tc_code_lists && I.moe.tc && N >= I.moe.tc_min_n && tc_codes_ok(*m_, I.moe);
                    const bool want_cnt = use_tc_lists || rdna2_pf;
                    if (cold_cpu_cnt > 0) {
                        for (int eid = 0; eid < c.n_exp; ++eid) I.h_cpu_slabs[lb + eid].body = m_->rdna23_host_slabs[lb + eid];
                        cudaMemcpyAsync(I.h_cpu_xr, I.xr, static_cast<size_t>(N) * D * sizeof(float), cudaMemcpyDeviceToHost, s2);
                        cudaEventRecord(I.ev_rdna_cpu, s2);
                    }

                    if (vram_hits > 0) {
                        int pass0_cnt[32];
                        const int pass0_active = want_cnt ? fill_cnt(m_->rdna23_vram_slabs.data() + lb, pass0_cnt) : -1;
                        moe_routed_rdna23(*m_, I.moe, grp_min, il, N, I.ridx, I.xr, I.gu, I.act, I.ye, st, m_->d_vram_slab_ptrs, rdna2_pf, use_tc_lists, true,
                                   use_tc_lists ? pass0_cnt : nullptr, pass0_active);
                    }

                    for (size_t ci = 0; ci < chunks.size(); ++ci) {
                        StageChunk& ch = chunks[ci];
                        const uint8_t** h_tab = I.h_stage_slab_ptrs + static_cast<size_t>(ch.slot) * c.n_exp;
                        std::memset(h_tab, 0, static_cast<size_t>(c.n_exp) * sizeof(const uint8_t*));
                        for (size_t k = 0; k < ch.exps.size(); ++k) h_tab[ch.exps[k]] = I.d_pf_stage + ch.offs[k];
                        if (want_cnt) ch.active_tiles = fill_cnt(h_tab, ch.h_cnt);

                        const cudaStream_t dma_s = (ci == 0 && two && chunks.size() <= static_cast<size_t>(I.h_stage_slots)) ? s2 : st;
                        for (size_t k = 0; k < ch.exps.size(); ++k) {
                            const int eid = ch.exps[k];
                            cudaMemcpyAsync(I.d_pf_stage + ch.offs[k], m_->rdna23_host_slabs[lb + eid], static_cast<size_t>(m_->experts[lb + eid].body_bytes),
                                            cudaMemcpyHostToDevice, dma_s);
                        }
                        cudaMemcpyAsync(const_cast<const uint8_t**>(I.d_stage_slab_ptrs + lb), h_tab, static_cast<size_t>(c.n_exp) * sizeof(const uint8_t*),
                                        cudaMemcpyHostToDevice, dma_s);
                        if (dma_s != st) {
                            cudaEventRecord(I.ev_rdna_h2d, dma_s);
                            cudaStreamWaitEvent(st, I.ev_rdna_h2d, 0);
                        }
                        moe_routed_rdna23(*m_, I.moe, grp_min, il, N, I.ridx, I.xr, I.gu, I.act, I.ye, st, I.d_stage_slab_ptrs, rdna2_pf, use_tc_lists, true,
                                   use_tc_lists ? ch.h_cnt : nullptr, ch.active_tiles);
                    }

                    if (cold_cpu_cnt > 0) {
                        while (cudaEventQuery(I.ev_rdna_cpu) == cudaErrorNotReady) {}
                        const int n_missed = I.cpu_pool.run_layer(I.h_cpu_slabs.data() + lb, c.n_exp, I.h_cpu_ridx, N, c.top_k, D, c.I_moe,
                                                                  I.h_cpu_xr, I.h_cpu_ye, I.h_cpu_missed_pairs.data(), I.h_cpu_mask.data(), 0.0f, false);
                        copy_cpu_ye_coalesced(n_missed, st);
                    }
                }
            }
            if (!handled) {
                moe_routed_rdna23(*m_, I.moe, grp_min, il, N, I.ridx, I.xr, I.gu, I.act, I.ye, st, nullptr, rdna2_pf, tc_code_lists, false, nullptr);
            }
        } else {
            const uint8_t* const* eff_slabs = (I.lru.active() && !m_->stager && N <= 4) ? I.lru.admit_and_fill(il, N * c.top_k, I.ridx, m_->d_slab_ptrs, m_->d_experts, st) : nullptr;
#if !defined(STRATA_USE_HIP)
            int pf_slot = 0;
            if (pf_stage_active && !eff_slabs) {
                pf_slot = (I.pf_stage_nbuf == 2) ? (il & 1) : 0;
                if (pf_layer_staged[il]) {
                    cudaStreamWaitEvent(st, I.ev_stage_done[pf_slot], 0);
                    eff_slabs = I.d_pf_stage_slabs;
                }
                // Overlap layer il+1 PCIe DMA on s_copy with layer il's k_tc8 + layer il+1's hc/gdn/attn!
                if (I.pf_stage_nbuf == 2 && il + 1 < c.n_layers) {
                    const int next_slot = (il + 1) & 1;
                    if (il >= 1) cudaStreamWaitEvent(I.s_copy, I.ev_moe_done[next_slot], 0);
                    enqueue_stage_layer(il + 1, next_slot);
                }
            }
#endif
            gpu::Q8Blk* q8_in = (I.xr_q8 && N <= 64) ? I.xr_q8 : nullptr;
            gpu::Q8Blk* q8_act = (I.act_q8 && N <= 64) ? I.act_q8 : nullptr;
            if (specmoeoff::specmoeoff_on() && specmoeoff::exact_mode()) { q8_in = nullptr; q8_act = nullptr; }
            bool moe_win_tc_done = false;
            bool spec_off_done = false;
            // Phase 2 PR 2.3 (STRATA_Q4_SPECMOEOFF=1):
            //   - N == 1 with experts_host > 0: CUDA-Graph-compatible mapped-host doorbell (GPU VRAM || CPU DDR5 cold experts)
            //   - N = 2..16 with experts_host > 0 (eager verify / decode): deduplicated multi-hit dma_stream staging + MoRE + CPU single-hit pool
            if (!m_->odce8_rht && specmoeoff::specmoeoff_on() && !ep1_ && m_->experts_host > 0 && !m_->stager && m_->d_vram_slab_ptrs &&
                !I.batch && !I.seg && !opt.capture && !I.loop) {
                cudaStreamCaptureStatus cap_st = cudaStreamCaptureStatusNone;
                const bool capturing = (cudaStreamIsCapturing(st, &cap_st) == cudaSuccess && cap_st != cudaStreamCaptureStatusNone);
                if (N == 1 && I.spec_off.doorbell_ready()) {
                    I.spec_off.ring_doorbell(il, 1, I.ridx, I.xr, st);
                    moe_routed(*m_, I.moe, 0, il, 1, I.ridx, I.xr, I.gu, I.act, I.ye, st, m_->d_vram_slab_ptrs, q8_in, q8_act, xr_q8_ready);
                    I.spec_off.wait_scatter_doorbell(1, I.ye, st);
                    spec_off_done = true;
                } else if (!capturing && N >= 2 && N <= 16 && I.spec_off.hybrid_ready()) {
                    spec_off_done = I.spec_off.run_moe_hybrid(*m_, il, N, I.ridx, I.xr, I.ye, st,
                        [&](const uint8_t* const* sp, int grp_min) {
                            moe_routed(*m_, I.moe, grp_min, il, N, I.ridx, I.xr, I.gu, I.act, I.ye, st, sp, q8_in, q8_act, xr_q8_ready);
                        });
                }
            }
#if !defined(STRATA_USE_HIP)
            if (!m_->odce8_rht && !spec_off_done && I.win_mode && m_->experts_host == 0 && N >= bw::win_tc_min_n(opt.device) && (N <= 16 || bw::exact_mode(opt.device)) && bw::win_tc_on(opt.device)) {
                unsigned gu_mask = (il < 64) ? I.layer_gu_mask[il] : 0u;
                unsigned dn_mask = (il < 64) ? I.layer_dn_mask[il] : 0u;
                if (gu_mask == 0u) {
                    for (int ci = 0; ci < 16; ++ci) if (m_->has_code[ci]) gu_mask |= (1u << ci);
                    dn_mask = gu_mask;
                }
                const uint8_t* const* sp = eff_slabs ? eff_slabs : m_->d_slab_ptrs;
                moe_win_tc_done = gpu::bw_verify_moe(m_->d_sec4, m_->d_experts, il * c.n_exp, sp, I.ridx,
                                                     N, c.top_k, c.n_exp, D, c.I_moe, gu_mask,
                                                     I.xr, I.gu, I.act, I.ye, opt.device, st, dn_mask);
            }
#endif
            if (!spec_off_done && !moe_win_tc_done) {
                int eff_grp_min = (I.win_mode && N >= 2 && N <= 16 && bw::win_group_on(opt.device)) ? 2 : ((I.win_mode && (N <= 16 || bw::exact_mode(opt.device))) ? 0 : opt.moe_tc_min_n);
                static const int halo_win_grp = halo_q4_env_sub_int("STRATA_HALO_Q4_WIN_GRP", 4);   // STRATA_HALO_Q4: verify windows take the grouped kernel from this many rows
                if (I.halo && I.win_mode && halo_win_grp > 0) eff_grp_min = halo_win_grp;
                if (m_->odce8_rht) {
                    static const bool odce8_act_q8 = [] { const char* e = std::getenv("STRATA_ODCE8_ACT_Q8"); return !e || e[0] != '0'; }();
                    static const bool force_r2_pf = [] { const char* e = std::getenv("STRATA_ODCE8_FORCE_RDNA2_PF"); return e && e[0] == '1'; }();
                    const bool use_tc_path = !(force_r2_pf && N >= 16) && eff_grp_min > 0 && I.moe.tc && N >= I.moe.tc_min_n && I.moe.gw.perm && tc_codes_ok(*m_, I.moe);
                    const bool use_r2_q8_pf = odce8_act_q8 && (gpu::is_rdna2_device(opt.device) || force_r2_pf) && !use_tc_path && N >= 16 && I.moe.gw.perm && I.odce8_q8x && I.odce8_q8a;
                    const bool use_q8_dec = !use_r2_q8_pf && odce8_act_q8 && !use_tc_path && N <= 16 && I.odce8_q8x && I.odce8_q8a;
                    const int lb = il * c.n_exp;
                    const int P = N * c.top_k;
                    const uint8_t* const* sp = eff_slabs ? eff_slabs : m_->d_slab_ptrs;
                    const bool ep_active = (ep1_ != nullptr && !I.batch && !I.seg && !m_->stager);
                    const bool send_q8 = ep_active && (use_r2_q8_pf || use_q8_dec) && (static_cast<size_t>(N) <= ep1_->oq8_m);
                    const bool use_fused_odce8_tc = !ep_active && use_tc_path && gpu::g_pf_i8_moe > 0;
                    if (use_r2_q8_pf) {
                        gpu::odce8_rht_q8(I.x, m_->d_rht_signs_2048, I.odce8_q8x, N, D, st);
                        if (ep_active && !send_q8) gpu::odce8_rht(I.x, m_->d_rht_signs_2048, I.x_rht, N, D, 0, st);
                    } else if (use_q8_dec) {
                        gpu::odce8_rht_q8(I.x, m_->d_rht_signs_2048, I.odce8_q8x, N, D, st);
                        if (ep_active && !send_q8) gpu::odce8_rht(I.x, m_->d_rht_signs_2048, I.x_rht, N, D, 0, st);
                    } else if (!use_fused_odce8_tc) {
                        gpu::odce8_rht(I.x, m_->d_rht_signs_2048, I.x_rht, N, D, 0, st);
                    }

                    if (ep_active) {
                        EpPeer& ep = *ep1_;
                        const size_t ridx_b = static_cast<size_t>(P) * sizeof(int);
                        const size_t rw_b = static_cast<size_t>(P) * sizeof(float);
                        const size_t xr_b = static_cast<size_t>(N) * D * sizeof(float);
                        const size_t q8x_b = static_cast<size_t>(N) * (D / 64) * sizeof(gpu::Q8Blk);
                        cudaEventRecord(ep.ev_in0, st);
                        cudaStreamWaitEvent(ep.s_xfer0, ep.ev_in0, 0);
                        if (ep.use_p2p) {
                            cudaMemcpyPeerAsync(ep.ridx1, ep.dev1, I.ridx, ep.dev0, ridx_b, ep.s_xfer0);
                            cudaMemcpyPeerAsync(ep.rw1, ep.dev1, I.rw, ep.dev0, rw_b, ep.s_xfer0);
                            if (send_q8) cudaMemcpyPeerAsync(ep.q8x1, ep.dev1, I.odce8_q8x, ep.dev0, q8x_b, ep.s_xfer0);
                            else cudaMemcpyPeerAsync(ep.x_rht1, ep.dev1, I.x_rht, ep.dev0, xr_b, ep.s_xfer0);
                            cudaEventRecord(ep.ev_in_h, ep.s_xfer0);
                        } else {
                            cudaMemcpyAsync(ep.h_ridx, I.ridx, ridx_b, cudaMemcpyDeviceToHost, ep.s_xfer0);
                            cudaMemcpyAsync(ep.h_rw, I.rw, rw_b, cudaMemcpyDeviceToHost, ep.s_xfer0);
                            if (send_q8) cudaMemcpyAsync(ep.h_q8x, I.odce8_q8x, q8x_b, cudaMemcpyDeviceToHost, ep.s_xfer0);
                            else cudaMemcpyAsync(ep.h_xrht, I.x_rht, xr_b, cudaMemcpyDeviceToHost, ep.s_xfer0);
                            cudaEventRecord(ep.ev_in_h, ep.s_xfer0);
                        }
                        // Overlap GPU 0 local experts [0, split_e) with input transfer
                        if (use_r2_q8_pf) {
                            gpu::rdna2_grouped_route(I.moe.gw, I.ridx, m_->d_experts, lb, sp, P, st);
                            gpu::rdna2_grouped_gu_q8(I.moe.gw, m_->d_sec4, m_->d_experts, lb, sp, P, c.top_k, D, c.I_moe, I.odce8_q8x, I.gu, st);
                            gpu::odce8_moe_act(I.gu, m_->d_rht_signs_512, I.odce8_q8a, true, N, c.top_k, c.I_moe, st);
                            gpu::rdna2_grouped_dn_q8(I.moe.gw, m_->d_sec4, m_->d_experts, lb, sp, P, c.top_k, D, c.I_moe, I.odce8_q8a, I.ye, st);
                        } else if (use_q8_dec) {
                            moe_routed(*m_, I.moe, eff_grp_min, il, N, I.ridx, I.x_rht, I.gu, I.act, I.ye, st, eff_slabs, I.odce8_q8x, I.odce8_q8a, true);
                        } else {
                            moe_routed(*m_, I.moe, eff_grp_min, il, N, I.ridx, I.x_rht, I.gu, I.act, I.ye, st, eff_slabs, q8_in, q8_act, false);
                        }
                        // Wait for inputs to reach host (non-P2P), then launch GPU 1 remote experts [split_e, n_exp)
                        if (!ep.use_p2p) cudaEventSynchronize(ep.ev_in_h);
                        cudaSetDevice(ep.dev1);
                        if (ep.use_p2p) {
                            cudaStreamWaitEvent(ep.s1, ep.ev_in_h, 0);
                        } else {
                            cudaMemcpyAsync(ep.ridx1, ep.h_ridx, ridx_b, cudaMemcpyHostToDevice, ep.s1);
                            cudaMemcpyAsync(ep.rw1, ep.h_rw, rw_b, cudaMemcpyHostToDevice, ep.s1);
                            if (send_q8) cudaMemcpyAsync(ep.q8x1, ep.h_q8x, q8x_b, cudaMemcpyHostToDevice, ep.s1);
                            else cudaMemcpyAsync(ep.x_rht1, ep.h_xrht, xr_b, cudaMemcpyHostToDevice, ep.s1);
                        }
                        const GpuModel& m1 = *ep.model;
                        const bool r2_1 = (gpu::is_rdna2_device(ep.dev1) || force_r2_pf) && !use_tc_path && N >= 16 && ep.moe1.gw.perm && send_q8;
                        if (r2_1) {
                            gpu::rdna2_grouped_route(ep.moe1.gw, ep.ridx1, m1.d_experts, lb, m1.d_slab_ptrs, P, ep.s1);
                            gpu::rdna2_grouped_gu_q8(ep.moe1.gw, m1.d_sec4, m1.d_experts, lb, m1.d_slab_ptrs, P, c.top_k, D, c.I_moe, ep.q8x1, ep.gu1, ep.s1);
                            gpu::odce8_moe_act(ep.gu1, m1.d_rht_signs_512, ep.q8a1, true, N, c.top_k, c.I_moe, ep.s1);
                            gpu::rdna2_grouped_dn_q8(ep.moe1.gw, m1.d_sec4, m1.d_experts, lb, m1.d_slab_ptrs, P, c.top_k, D, c.I_moe, ep.q8a1, ep.ye1, ep.s1);
                        } else if (send_q8 && use_q8_dec) {
                            moe_routed(m1, ep.moe1, eff_grp_min, il, N, ep.ridx1, ep.x_rht1, ep.gu1, ep.act1, ep.ye1, ep.s1, m1.d_slab_ptrs, ep.q8x1, ep.q8a1, true);
                        } else {
                            moe_routed(m1, ep.moe1, eff_grp_min, il, N, ep.ridx1, ep.x_rht1, ep.gu1, ep.act1, ep.ye1, ep.s1, m1.d_slab_ptrs, nullptr, nullptr, false);
                        }
                        gpu::ep_reduce_ye(ep.ye1, ep.rw1, ep.ridx1, ep.split_e, c.n_exp, ep.y_part1, N, c.top_k, D, ep.s1);
                        if (ep.use_p2p) {
                            cudaMemcpyPeerAsync(ep.d_y_remote0, ep.dev0, ep.y_part1, ep.dev1, xr_b, ep.s1);
                            cudaEventRecord(ep.ev_out1, ep.s1);
                        } else {
                            cudaMemcpyAsync(ep.h_y_part, ep.y_part1, xr_b, cudaMemcpyDeviceToHost, ep.s1);
                            cudaEventRecord(ep.ev_out1, ep.s1);
                            cudaEventSynchronize(ep.ev_out1);
                        }
                        cudaSetDevice(ep.dev0);
                        if (ep.use_p2p) {
                            cudaStreamWaitEvent(st, ep.ev_out1, 0);
                        } else {
                            cudaMemcpyAsync(ep.d_y_remote0, ep.h_y_part, xr_b, cudaMemcpyHostToDevice, st);
                        }
                    } else if (use_r2_q8_pf) {
                        gpu::rdna2_grouped_route(I.moe.gw, I.ridx, m_->d_experts, lb, sp, P, st);
                        gpu::rdna2_grouped_gu_q8(I.moe.gw, m_->d_sec4, m_->d_experts, lb, sp, P, c.top_k, D, c.I_moe, I.odce8_q8x, I.gu, st);
                        gpu::odce8_moe_act(I.gu, m_->d_rht_signs_512, I.odce8_q8a, true, N, c.top_k, c.I_moe, st);
                        gpu::rdna2_grouped_dn_q8(I.moe.gw, m_->d_sec4, m_->d_experts, lb, sp, P, c.top_k, D, c.I_moe, I.odce8_q8a, I.ye, st);
                    } else if (use_fused_odce8_tc) {
                        gpu::grouped_tc_route(I.moe.gw, I.ridx, P, st);
                        if (!gpu::grouped_tc_gu_odce8_rht(I.moe.gw, m_->d_sec4, m_->d_experts, lb, sp, P, c.top_k, D, c.I_moe, I.x, m_->d_rht_signs_2048, I.gu, I.moe.tc_mask, st) ||
                            !gpu::grouped_tc_dn_odce8_act(I.moe.gw, m_->d_sec4, m_->d_experts, lb, sp, P, c.top_k, D, c.I_moe, I.gu, m_->d_rht_signs_512, I.ye, I.moe.tc_mask, st)) {
                            gpu::odce8_rht(I.x, m_->d_rht_signs_2048, I.x_rht, N, D, 0, st);
                            moe_routed(*m_, I.moe, eff_grp_min, il, N, I.ridx, I.x_rht, I.gu, I.act, I.ye, st, eff_slabs, q8_in, q8_act, false);
                        }
                    } else if (use_q8_dec) {
                        moe_routed(*m_, I.moe, eff_grp_min, il, N, I.ridx, I.x_rht, I.gu, I.act, I.ye, st, eff_slabs, I.odce8_q8x, I.odce8_q8a, true);
                    } else {
                        moe_routed(*m_, I.moe, eff_grp_min, il, N, I.ridx, I.x_rht, I.gu, I.act, I.ye, st, eff_slabs, q8_in, q8_act, false);
                    }
                } else {
                    moe_routed(*m_, I.moe, eff_grp_min, il, N, I.ridx, I.xr, I.gu, I.act, I.ye, st, eff_slabs, q8_in, q8_act, xr_q8_ready);
                }
            }
#if !defined(STRATA_USE_HIP)
            if (pf_stage_active) {
                cudaEventRecord(I.ev_moe_done[pf_slot], st);
                if (I.pf_stage_nbuf == 1 && il + 1 < c.n_layers) {
                    cudaStreamWaitEvent(I.s_copy, I.ev_moe_done[0], 0);
                    enqueue_stage_layer(il + 1, 0);
                }
            }
#endif
        }
        if (opt.profile) sec("moe_routed");
        if (two) cudaStreamWaitEvent(st, I.ev_join, 0);
        if (m_->odce8_rht) {
            if (ep1_ && !I.batch && !I.seg && !m_->stager) {
                gpu::odce8_moe_merge_rht_inv(I.ye, I.rw, I.sh_y, I.sg, m_->d_rht_signs_2048, I.y, I.raw, I.h, N, c.top_k, D, c.hc, fuse_inject, st, I.ridx, ep1_->split_e, ep1_->d_y_remote0);
            } else {
                gpu::odce8_moe_merge_rht_inv(I.ye, I.rw, I.sh_y, I.sg, m_->d_rht_signs_2048, I.y, I.raw, I.h, N, c.top_k, D, c.hc, fuse_inject, st);
            }
        } else if (fuse_inject && N >= 1 && N <= 8 && gpu::q4_sublayer_mega_enabled(opt.device)) {
            gpu::Q4MoeHcSublayerParams mp{};
            mp.M = N;
            mp.D = D;
            mp.hc = c.hc;
            mp.top_k = c.top_k;
            mp.eps = c.eps;
            mp.ye = I.ye;
            mp.rw = I.rw;
            mp.sh_y = I.sh_y;
            mp.sg = I.sg;
            mp.raw_moe = I.raw;
            mp.h = I.h;
            if (il + 1 < c.n_layers) {
                const Layer& Nxt = m_->layers[il + 1];
                mp.prefetch_ptr0 = Nxt.hc_attn.down.qp ? static_cast<const void*>(Nxt.hc_attn.down.qp)
                                                       : static_cast<const void*>(Nxt.hc_attn.down.p);
                mp.prefetch_bytes0 = 256u * 1024u;
                mp.prefetch_ptr1 = Nxt.is_full
                                       ? (Nxt.attn.q.qp ? static_cast<const void*>(Nxt.attn.q.qp) : static_cast<const void*>(Nxt.attn.q.p))
                                       : (Nxt.gdn.qkv.qp ? static_cast<const void*>(Nxt.gdn.qkv.qp) : static_cast<const void*>(Nxt.gdn.qkv.p));
                mp.prefetch_bytes1 = 256u * 1024u;
            }
            gpu::launch_q4_moe_hc_sublayer(mp, opt.device, st);
        } else if (fuse_inject) gpu::moe_merge_inject_n(I.ye, I.rw, I.sh_y, I.sg, I.raw, N, c.top_k, D, c.hc, I.h, st);   // fused moe_merge + hc_inject
        else gpu::moe_merge(I.ye, I.rw, I.sh_y, I.sg, N, c.top_k, D, I.y, st);
    };
    const bool use_vhead_bp = m_->vhead_bp.valid() && I.vhead_sc.arena != nullptr && n_logits > 0 && n_logits <= 64 && !I.seg && logits == nullptr &&
                              (argmax_out != nullptr || (I.win_req && !I.win_sample) || I.tree_req);
    auto f_final = [&](cudaStream_t st) {
        f_hc_read(m_->mixer, false, st);
        if (n_logits > 0 && I.seg) {   // the last row of each segment that wants logits
            for (int j = 0; j < n_logits; ++j) cudaMemcpyAsync(I.xr + static_cast<size_t>(j) * D, I.x + static_cast<size_t>(I.sg_lrow[j]) * D, static_cast<size_t>(D) * sizeof(float), cudaMemcpyDeviceToDevice, st);
            L::fwht128(I.xr, I.xlast, n_logits, D, st);
            gemv_head(*m_, I.xlast, n_logits, I.lg, c.V, st);
        } else if (n_logits > 0) {
            const float* xl = I.x + static_cast<size_t>(N - n_logits) * D;
            L::fwht128(xl, I.xlast, n_logits, D, st);
            if (use_vhead_bp) {
                gpu::bw_vhead_argmax(m_->vhead_bp, I.vhead_sc, I.xlast, n_logits, I.d_argmax, st);
            } else {
                gemv_head(*m_, I.xlast, n_logits, I.lg, c.V, st);
            }
        }
    };
    // PLE: host hash + gather + upload (with async double-buffered Q4_0 raw fast path when eligible)
    auto ple_upload_slot = [&](int slot, int n_tok, cudaStream_t st, std::string& uerr) -> bool {
        if (I.ple_raw_mode) {
            const size_t n_heads = static_cast<size_t>(c.ngram_heads) * static_cast<size_t>(c.ngram - 1);
            const size_t bytes = static_cast<size_t>(n_tok) * n_heads * static_cast<size_t>(strata::kernels::PLE_ROW_BYTES);
            if (!cu_ok(cudaMemcpyAsync(I.d_ple_raw, I.h_ple_raw[slot], bytes, cudaMemcpyHostToDevice, st), "ple raw H2D", uerr)) return false;
            gpu::ple_q4_0_dequant(I.d_ple_raw, static_cast<int64_t>(n_tok) * static_cast<int64_t>(n_heads),
                                  strata::kernels::PLE_HEAD_DIM, strata::kernels::PLE_ROW_BYTES, I.ple_emb, st);
        } else {
            if (!cu_ok(cudaMemcpyAsync(I.ple_emb, I.ple_f32_buf(slot), static_cast<size_t>(n_tok) * c.ple_dim * sizeof(float), cudaMemcpyHostToDevice, st), "ple H2D", uerr)) return false;
        }
        if (I.ev_ple_h2d_done[slot]) {
            (void)cudaEventRecord(I.ev_ple_h2d_done[slot], st);
            I.ple_h2d_inflight[slot] = true;
        }
        return true;
    };
    static const bool ple_async_pf = [] { const char* e = std::getenv("STRATA_Q4_PLE_ASYNC"); return !(e && e[0] == '0'); }();
    auto ple_launch_next_bg = [&](int n_cur, const int* ids_cur, cudaStream_t st) {
        if (!ple_async_pf || !I.ple || !I.has_ple || I.hint.empty() || opt.profile || opt.capture || I.batch || I.seg ||
            I.ple_bg_active != 0 || ids_cur == nullptr) return;
        const int n2 = static_cast<int>(I.hint.size());
        if (n2 > 0 && n2 <= opt.max_tokens) {
            (void)cudaStreamQuery(st);
            const int nxt_slot = 1 - I.ple_cur_slot;
            I.wait_ple_slot_h2d(nxt_slot);
            int32_t ctx[2] = {n_cur >= 2 ? ids_cur[n_cur - 2] : I.ple_ctx[1], ids_cur[n_cur - 1]};
            I.hash.rows(I.hint.data(), n2, ctx, I.pre_rows.data());
            I.pre_ids = I.hint;
            I.pre_ctx[0] = ctx[0];
            I.pre_ctx[1] = ctx[1];
            I.pre_valid = false;
            if (I.ple_bg.submit(I.ple, I.pre_rows.data(), static_cast<size_t>(n2), I.ple_raw_mode, I.h_ple_raw[nxt_slot], I.ple_f32_buf(nxt_slot))) {
                I.ple_bg_active = 2;
            }
        }
        I.hint.clear();
    };
    auto e_ple_gather = [&](bool& ok) {
        if (I.pre_valid && static_cast<int>(I.pre_ids.size()) == N && std::equal(I.pre_ids.begin(), I.pre_ids.end(), ids) && I.pre_ctx[0] == I.ple_ctx[0] && I.pre_ctx[1] == I.ple_ctx[1]) {
            I.ple_cur_slot = 1 - I.ple_cur_slot;   // gathered during the previous chunk
            I.pre_valid = false;
            if (!ple_upload_slot(I.ple_cur_slot, N, s, err)) ok = false;
            return;
        }
        if (I.seg) {   // consecutive tokens of several sequences: each segment hashes with the context of its slot
            const size_t stride = static_cast<size_t>(c.ngram_heads) * (c.ngram - 1);
            for (size_t j = 0; j < I.sg_slot.size(); ++j) {
                const int k = I.sg_slot[j];
                const int32_t* cx = k == I.cur ? I.ple_ctx : I.slots[k].ctx;
                I.hash.rows(ids + I.sg_row0[j], I.sg_n[j], cx, I.ple_rows.data() + static_cast<size_t>(I.sg_row0[j]) * stride);
            }
        } else if (I.batch) {   // one token of each of N sequences: every row has the context of its own slot
            const size_t stride = static_cast<size_t>(c.ngram_heads) * (c.ngram - 1);
            for (int i = 0; i < N; ++i) {
                const int k = I.bslot[i];
                const int32_t* cx = k == I.cur ? I.ple_ctx : I.slots[k].ctx;
                I.hash.rows(ids + i, 1, cx, I.ple_rows.data() + i * stride);
            }
        } else if (I.tree_req && I.tree_h_ids && I.tree_h_parent) {
            const size_t stride = static_cast<size_t>(c.ngram_heads) * (c.ngram - 1);
            for (int t = 0; t < N; ++t) {
                int32_t ctx_t[2];
                if (t == 0) {
                    ctx_t[0] = I.ple_ctx[0];
                    ctx_t[1] = I.ple_ctx[1];
                } else {
                    const int p1 = I.tree_h_parent[t];
                    const int p2 = (p1 > 0) ? I.tree_h_parent[p1] : -1;
                    ctx_t[0] = (p2 >= 0) ? I.tree_h_ids[p2] : ((p1 == 0) ? I.ple_ctx[1] : I.ple_ctx[0]);
                    ctx_t[1] = (p1 >= 0) ? I.tree_h_ids[p1] : I.ple_ctx[1];
                }
                I.hash.rows(I.tree_h_ids + t, 1, ctx_t, I.ple_rows.data() + static_cast<size_t>(t) * stride);
            }
        } else {
            I.hash.rows(ids, N, I.ple_ctx, I.ple_rows.data());
        }
        I.wait_ple_slot_h2d(I.ple_cur_slot);
        float* cur_f32 = I.ple_f32_buf(I.ple_cur_slot);
        if (I.halo == 2 && N <= 16 && m_->ple_seed_rows > 0 && I.d_ple_seed_idx) {
            const size_t n_heads = static_cast<size_t>(c.ngram_heads) * static_cast<size_t>(c.ngram - 1);
            const size_t total_h = static_cast<size_t>(N) * n_heads;
            const auto& sids = m_->ple_seed_ids;
            const auto& sord = m_->ple_seed_order;
            size_t hits = 0;
            for (size_t i = 0; i < total_h; ++i) {
                const uint32_t row = I.ple_rows[i];
                auto it = std::lower_bound(sord.begin(), sord.end(), row, [&](uint32_t ord_idx, uint32_t target) { return sids[ord_idx] < target; });
                if (it != sord.end() && sids[*it] == row) { I.h_ple_seed_idx[i] = static_cast<int>(*it); ++hits; }
                else I.h_ple_seed_idx[i] = -1;
            }
            I.pre_valid = false;
            if (hits == total_h) {
                if (!cu_ok(cudaMemcpyAsync(I.d_ple_seed_idx, I.h_ple_seed_idx.data(), total_h * sizeof(int), cudaMemcpyHostToDevice, s), "ple seed idx H2D", err)) { ok = false; return; }
                k_halo_ple_seed_dequant<<<static_cast<unsigned>(total_h), static_cast<unsigned>(m_->ple_seed_head_dim), 0, s>>>(m_->d_ple_seed_q8, m_->ple_seed_row_bytes, m_->ple_seed_head_dim, I.d_ple_seed_idx, I.ple_emb);
                return;
            }
            if (hits > 0) {
                const int hd = m_->ple_seed_head_dim;
                for (size_t i = 0; i < total_h; ++i)
                    if (I.h_ple_seed_idx[i] < 0) I.ple->read_row(I.ple_rows[i], cur_f32 + i * static_cast<size_t>(hd));
                if (!cu_ok(cudaMemcpyAsync(I.ple_emb, cur_f32, static_cast<size_t>(N) * c.ple_dim * sizeof(float), cudaMemcpyHostToDevice, s), "ple H2D", err) ||
                    !cu_ok(cudaMemcpyAsync(I.d_ple_seed_idx, I.h_ple_seed_idx.data(), total_h * sizeof(int), cudaMemcpyHostToDevice, s), "ple seed idx H2D", err)) { ok = false; return; }
                if (I.ev_ple_h2d_done[I.ple_cur_slot]) { (void)cudaEventRecord(I.ev_ple_h2d_done[I.ple_cur_slot], s); I.ple_h2d_inflight[I.ple_cur_slot] = true; }
                k_halo_ple_seed_dequant<<<static_cast<unsigned>(total_h), static_cast<unsigned>(hd), 0, s>>>(m_->d_ple_seed_q8, m_->ple_seed_row_bytes, hd, I.d_ple_seed_idx, I.ple_emb);
                return;
            }
        }
        const bool gok = I.ple_raw_mode
            ? I.ple->gather_raw_q4_0(I.ple_rows.data(), static_cast<size_t>(N), I.h_ple_raw[I.ple_cur_slot], err)
            : I.ple->gather_batch(I.ple_rows.data(), static_cast<size_t>(N), cur_f32, err);
        if (!gok) { err = "PLE gather: " + err; ok = false; return; }
        I.pre_valid = false;
        if (!ple_upload_slot(I.ple_cur_slot, N, s, err)) { ok = false; return; }
    };
    auto f_ple = [&](int il, cudaStream_t st) {
        const Layer& Ly = m_->layers[il];
        bool ple_kv_fused = false;
#if defined(STRATA_USE_HIP)
        if (N >= 16 && gpu::g_pf_i8_dense > 0 && (c.ple_dim & 255) == 0 &&
            Ly.ple.key.cols == c.ple_dim && Ly.ple.value.cols == c.ple_dim &&
            (Ly.ple.key.code == 4 || Ly.ple.key.code == 5 || Ly.ple.key.code == 6 || Ly.ple.key.code == 8) &&
            (Ly.ple.value.code == 4 || Ly.ple.value.code == 5 || Ly.ple.value.code == 6 || Ly.ple.value.code == 8)) {
            if (gpu::dense_gemm_fwht(Ly.ple.key.p, Ly.ple.key.code, Ly.ple.key.rows, Ly.ple.key.cols, Ly.ple.key.qp, Ly.ple.key.ep, I.ple_emb, N, I.ple_key, HD, st)) {
                gpu::hc_norm(I.ple_key, Ly.ple.norm_key, N, c.hc, D, c.eps, I.ple_kn, st);
                ple_kv_fused = gpu::dense_gemm_reuse(Ly.ple.value.p, Ly.ple.value.code, Ly.ple.value.rows, Ly.ple.value.cols, Ly.ple.value.qp, Ly.ple.value.ep, I.ple_emb, N, I.ple_val, D, st);
            }
        }
#endif
        if (!ple_kv_fused) {
            L::fwht128(I.ple_emb, I.ple_embr, N, c.ple_dim, st);
            gemv_dense(Ly.ple.key, I.ple_embr, N, I.ple_key, HD, st);
            gpu::hc_norm(I.ple_key, Ly.ple.norm_key, N, c.hc, D, c.eps, I.ple_kn, st);
            gemv_dense(Ly.ple.value, I.ple_embr, N, I.ple_val, D, st);
        }
        gpu::hc_norm(I.h, Ly.ple.norm_query, N, c.hc, D, c.eps, I.ple_qn, st);
        gpu::ple_gate(I.ple_kn, I.ple_qn, I.ple_val, N, c.hc, D, I.ple_gv, st);
        gpu::hc_norm(I.ple_gv, Ly.ple.norm_conv, N, c.hc, D, c.eps, I.ple_gvn, st);
        if (I.seg) {   // the conv history is per sequence: one call per segment on its slot's history
            for (size_t j = 0; j < I.sg_slot.size(); ++j) {
                const int k = I.sg_slot[j];
                const size_t r0 = static_cast<size_t>(I.sg_row0[j]) * HD;
                gpu::ple_conv_add(I.h + r0, I.ple_gv + r0, I.ple_gvn + r0, Ly.ple.conv, k == I.cur ? I.ple_hist : I.slots[k].hist, I.ple_tmp, I.sg_n[j], HD, c.ple_conv_k, c.ngram, st);
            }
        } else if (I.batch) {   // the conv history is per sequence: one call per row on its slot's history
            for (int i = 0; i < N; ++i) {
                const int k = I.bslot[i];
                gpu::ple_conv_add(I.h + static_cast<size_t>(i) * HD, I.ple_gv + static_cast<size_t>(i) * HD, I.ple_gvn + static_cast<size_t>(i) * HD, Ly.ple.conv,
                                  k == I.cur ? I.ple_hist : I.slots[k].hist, I.ple_tmp, 1, HD, c.ple_conv_k, c.ngram, st);
            }
        } else if (I.win_mode && I.active_tree_parent != nullptr) {
            gpu::ple_conv_only_tree(I.h, I.ple_gv, I.ple_gvn, Ly.ple.conv, I.ple_hist, I.active_tree_parent, N, HD, c.ple_conv_k, c.ngram, st);
        } else if (I.win_mode) gpu::ple_conv_only(I.h, I.ple_gv, I.ple_gvn, Ly.ple.conv, I.ple_hist, N, HD, c.ple_conv_k, c.ngram, st);   // a verify window leaves the history to ple_hist_commit
        else gpu::ple_conv_add(I.h, I.ple_gv, I.ple_gvn, Ly.ple.conv, I.ple_hist, I.ple_tmp, N, HD, c.ple_conv_k, c.ngram, st);
    };

    // STRATA_Q4_D_PLE (default on, =0 off) (decode graph, one token): the PLE rows are only ISSUED here (the SSD reads run on the reader's thread) and collected just before the segment that holds the PLE layer, so the
    // GPU runs embed + the layers before it meanwhile (PleTable::issue / collect; the rows and their decode are the ones gather_batch returns)
    static const bool ple_overlap = [] { const char* e = std::getenv("STRATA_Q4_D_PLE"); return !(e && e[0] == '0'); }();
    const bool ple_spec_eligible = specmoeoff::ple_spec_batch_on() && I.spec_off.ple_compact_ready() && I.ple && I.has_ple &&
                                   ids != nullptr && N >= 1 && N <= 16 && !embd_in && !I.batch && !I.seg && !opt.capture &&
                                   !opt.profile && !m_->stager && !I.tree_req && !I.loop && !(I.halo == 2 && m_->ple_seed_rows > 0) &&
                                   (N == 1 || I.win_req || I.spec_verify);
    const bool ple_split = !ple_spec_eligible && ple_overlap && !(I.halo == 2 && m_->ple_seed_rows > 0) && I.ple && I.has_ple && N == 1 && n_logits <= 1 && !embd_in && I.graphs && !I.batch && !I.seg && !opt.capture && !opt.profile && !m_->stager && !I.win_req && !I.tree_req && !I.loop;
    bool ple_spec_active = false;
    bool ple_collected = !ple_split;
    bool ple_cur_deferred = false;
    int ple_deferred_slot = 0;
    const bool can_ple_async = ple_async_pf && I.ple && I.has_ple && !is_stage1 && ids != nullptr && N >= 32 &&
                               !I.win_req && !I.tree_req && !I.batch && !I.seg && !opt.capture && !opt.profile &&
                               !I.loop && !(I.halo == 2 && m_->ple_seed_rows > 0) && !ple_spec_eligible && !ple_split;
    if (I.ple && I.has_ple && !(I.tree_req && !I.tree_h_ids)) {
        bool pok = true;
        const auto tg0 = std::chrono::steady_clock::now();
        if (can_ple_async) {
            const bool pre_matches = (I.pre_valid || I.ple_bg_active == 2) &&
                                     static_cast<int>(I.pre_ids.size()) == N &&
                                     std::equal(I.pre_ids.begin(), I.pre_ids.end(), ids) &&
                                     I.pre_ctx[0] == I.ple_ctx[0] && I.pre_ctx[1] == I.ple_ctx[1];
            if (pre_matches && I.ple_bg_active == 2) {
                ple_cur_deferred = true;
                ple_deferred_slot = 1 - I.ple_cur_slot;
                ple_collected = false;
            } else if (pre_matches && I.pre_valid) {
                I.ple_cur_slot = 1 - I.ple_cur_slot;
                I.pre_valid = false;
                if (!ple_upload_slot(I.ple_cur_slot, N, s, err)) return false;
                ple_collected = true;
            } else {
                I.drain_ple_bg();
                I.pre_valid = false;
                I.wait_ple_slot_h2d(I.ple_cur_slot);
                I.hash.rows(ids, N, I.ple_ctx, I.ple_rows.data());
                if (I.ple_bg.submit(I.ple, I.ple_rows.data(), static_cast<size_t>(N), I.ple_raw_mode, I.h_ple_raw[I.ple_cur_slot], I.ple_f32_buf(I.ple_cur_slot))) {
                    I.ple_bg_active = 1;
                    ple_cur_deferred = true;
                    ple_deferred_slot = I.ple_cur_slot;
                    ple_collected = false;
                } else {
                    e_ple_gather(pok);
                }
            }
        } else {
            I.drain_ple_bg();
            if (ple_spec_eligible) {
                if (I.spec_off.ple_matches_batch(ids, N, I.ple_ctx)) {
                    I.pre_valid = false;
                    ple_spec_active = true;
                    ple_collected = false;
                } else {
                    I.spec_off.ple_cancel_batch(I.ple);
                    if (I.spec_off.ple_issue_spec_batch(I.ple, I.hash, ids, N, I.ple_ctx)) {
                        I.pre_valid = false;
                        ple_spec_active = true;
                        ple_collected = false;
                    } else {
                        e_ple_gather(pok);
                    }
                }
            } else if (ple_split) {
                I.hash.rows(ids, 1, I.ple_ctx, I.ple_rows.data());
                I.pre_valid = false;
                if (!I.ple->issue(I.ple_rows.data())) { err = "PLE issue failed"; return false; }
            } else {
                if (I.spec_off_inited) I.spec_off.ple_cancel_batch(I.ple);
                e_ple_gather(pok);
            }
        }
        if (N == 1) { g_ple_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tg0).count(); ++g_ple_calls; }
        if (!pok) return false;
    }
    if (I.tree_req) {
        // ---- Blackwell Stage 9: m<=16 Tree16 single-graph verify+commit (+ optional Zero-Doorbell Conditional WHILE Graph)
        I.tree_req = false;
        const bool is_cond = I.cond_req;
        I.cond_req = false;
        if (!I.mix->window_graph_ok(N)) { err = "tree window graphs are not available for N = " + std::to_string(N); return false; }
        if (N < 2 || N > 16 || n_logits != N || !I.tree_cur) { err = "tree window: invalid N or null tree"; return false; }
        const gpu::BwTree16Dev& tr = *I.tree_cur;
        I.win_mode = true; g_win_gemv = true; g_win_dev = opt.device;
        I.active_tree_parent = tr.d_parent;
        auto body_tree = [&](cudaStream_t st) -> bool {
            cudaMemcpyAsync(I.d_ids, tr.d_tokens, static_cast<size_t>(N) * sizeof(int), cudaMemcpyDeviceToDevice, st);
            if (!I.mix->set_window_tree_dev(I.d_p0, tr.d_depth, N, st, err)) return false;
            f_embed(st);
            if (opt.profile) sec("embed");
            for (int il = 0; il < c.n_layers; ++il) {
                const Layer& Ly = m_->layers[il];
                if (Ly.ple.present && I.ple) f_ple(il, st);
                if (opt.profile) sec("ple");
                f_hc_read(Ly.hc_attn, true, st);
                if (I.d_taps && il < 64 && I.tap_slot[il] >= 0) {
                    gpu::df2_capture_tap(I.x, I.d_taps, N, D, I.n_taps, I.tap_slot[il], st);
                }
                if (opt.profile) sec("hc_pre");
                const bool okm = Ly.is_full
                    ? I.mix->attn_window_tree(il, I.x, I.xr, N, tr.d_anc, I.y, st, err)
                    : I.mix->gdn_window_tree(il, I.x, I.xr, N, tr.d_parent, tr.d_gdn_save, tr.d_gdn_load, I.y, st, err);
                if (!okm) return false;
                if (opt.profile) sec(Ly.is_full ? "attn" : "gdn");
                f_inject(st);
                f_hc_read(Ly.hc_mlp, false, st);
                if (opt.profile) sec("hc_pre");
                if (bw::enabled(opt.device) && has_data(Ly.hc_mlp.inject)) {
                    f_moe(il, st, true);
                    if (!stage_err.empty()) { err = stage_err; return false; }
                } else {
                    f_moe(il, st);
                    if (!stage_err.empty()) { err = stage_err; return false; }
                    f_inject(st);
                }
            }
            f_final(st);
            if (!use_vhead_bp) gpu::argmax_rows_q4(I.lg, N, c.V, I.d_argmax, 0, st);
            if (opt.profile) sec("final_head");
            gpu::bw_tree16_accept_dev(tr, I.d_argmax, N, st);
            if (!I.mix->commit_window_tree(N, tr.d_win_slots, tr.d_keep, st, err)) return false;
            if (I.ple && I.has_ple) gpu::ple_hist_commit_tree(I.ple_gvn, I.ple_hist, I.ple_tmp, tr.d_win_slots, tr.d_keep, HD, c.ple_conv_k, c.ngram, st);
            if (I.d_taps && I.d_taps_win) gpu::bw_tree16_gather_taps_dev(I.d_taps, tr.d_win_slots, tr.d_keep, N, I.n_taps * D, I.d_taps_win, st);
            if (opt.profile) sec("tree_commit");
            if (I.tree_post && !I.tree_post(st, err)) return false;
            if (opt.profile) sec("tree_draft");
            return true;
        };
        const bool use_tree_graphs = I.graphs && !opt.profile;
        const uint64_t tkey = (static_cast<uint64_t>(I.tree_tag) << 8) | static_cast<uint64_t>(N) | (use_vhead_bp ? 0x10000ull : 0ull);
        bool ok = true;
        if (!is_cond) {
            I.h_p0 = pos_;
            ok = cu_ok(cudaMemcpyAsync(I.d_p0, &I.h_p0, sizeof(int), cudaMemcpyHostToDevice, s), "tree p0 H2D", err);
            int& tstate = I.gtree_state[tkey];
            if (ok && (tstate == 0 || !use_tree_graphs)) {
                ok = body_tree(s);
                if (ok && use_tree_graphs) tstate = 1;
            } else if (ok) {
                if (tstate == 1) {
                    if (!cu_ok(cudaStreamBeginCapture(s, cudaStreamCaptureModeThreadLocal), "tree graph begin", err)) ok = false;
                    if (ok) {
                        const bool bok = body_tree(s);
                        cudaGraph_t g = nullptr;
                        cudaError_t e = cudaStreamEndCapture(s, &g);
                        if (!bok || e != cudaSuccess) {
                            if (g) cudaGraphDestroy(g);
                            if (e != cudaSuccess) err = std::string("tree graph end: ") + cudaGetErrorString(e);
                            ok = false;
                        } else {
                            cudaGraphExec_t ge = nullptr;
                            e = cudaGraphInstantiate(&ge, g, 0);
                            cudaGraphDestroy(g);
                            if (e != cudaSuccess) { err = std::string("tree graph instantiate: ") + cudaGetErrorString(e); ok = false; }
                            else { I.gtree[tkey] = ge; tstate = 2; }
                        }
                    }
                }
                if (ok) ok = cu_ok(cudaGraphLaunch(I.gtree[tkey], s), "tree graph launch", err);
            }
        } else {
#if !defined(STRATA_USE_HIP) && defined(CUDART_VERSION) && CUDART_VERSION >= 12040
            // Zero-Doorbell cudaGraphConditionalHandle WHILE loop (when !has_ple && bw::cond_loop_on)
            const int need_cap = std::max(I.cond_max_new + 32, 256);
            if (I.cond_out_cap < need_cap) {
                if (I.d_cond_out) { cudaFree(I.d_cond_out); I.d_cond_out = nullptr; }
                for (auto& kv : I.gcond) if (kv.second) cudaGraphExecDestroy(kv.second);
                I.gcond.clear();
                if (!dalloc(&I.d_cond_out, static_cast<size_t>(need_cap), "cond_out", err)) ok = false;
                else I.cond_out_cap = need_cap;
            }
            if (ok && !I.d_cond_stops) ok = dalloc(&I.d_cond_stops, 16, "cond_stops", err);
            if (ok && !I.d_cond_params) ok = dalloc(&I.d_cond_params, 4, "cond_params", err);
            if (ok && !I.d_cond_state) ok = dalloc(&I.d_cond_state, 5, "cond_state", err);
            if (ok) {
                I.h_p0 = pos_;
                const int nst = std::min(16, std::max(0, I.cond_n_stop));
                const int32_t hparams[4] = {I.cond_max_new, I.cond_max_iters, nst, opt.max_ctx};
                ok = cu_ok(cudaMemcpyAsync(I.d_p0, &I.h_p0, sizeof(int), cudaMemcpyHostToDevice, s), "cond p0 H2D", err) &&
                     cu_ok(cudaMemcpyAsync(I.d_cond_params, hparams, sizeof(hparams), cudaMemcpyHostToDevice, s), "cond params H2D", err) &&
                     cu_ok(cudaMemsetAsync(I.d_cond_state, 0, 5 * sizeof(int32_t), s), "cond state clear", err);
                if (ok && nst > 0 && I.cond_stops_host) {
                    ok = cu_ok(cudaMemcpyAsync(I.d_cond_stops, I.cond_stops_host, static_cast<size_t>(nst) * sizeof(int32_t), cudaMemcpyHostToDevice, s), "cond stops H2D", err);
                }
            }
            if (ok && !I.gcond.count(tkey)) {
                cudaGraph_t root_g = nullptr;
                cudaGraphConditionalHandle handle{};
                cudaGraphNode_t cond_node = nullptr;
                cudaGraph_t cap_g = nullptr;
                cudaError_t e = cudaGraphCreate(&root_g, 0);
                if (e == cudaSuccess) e = cudaGraphConditionalHandleCreate(&handle, root_g, 1, cudaGraphCondAssignDefault);
                cudaGraphNodeParams cparams = {};
                cparams.type = cudaGraphNodeTypeConditional;
                cparams.conditional.handle = handle;
                cparams.conditional.type = cudaGraphCondTypeWhile;
                cparams.conditional.size = 1;
#if CUDART_VERSION >= 13000
                if (e == cudaSuccess) e = cudaGraphAddNode(&cond_node, root_g, nullptr, nullptr, 0, &cparams);
#else
                if (e == cudaSuccess) e = cudaGraphAddNode(&cond_node, root_g, nullptr, 0, &cparams);
#endif
                if (e == cudaSuccess) e = cudaStreamBeginCapture(s, cudaStreamCaptureModeThreadLocal);
                if (e == cudaSuccess) {
                    const bool bok = body_tree(s);
                    if (bok) {
                        k_bw_cond_loop_step<<<1, 1, 0, s>>>(handle, tr.d_accepted_toks, tr.d_keep, tr.d_next_anchor,
                                                            I.d_p0, I.d_cond_stops, I.d_cond_params, I.d_cond_state,
                                                            I.d_cond_out, I.cond_out_cap, N);
                    }
                    cudaError_t ce = cudaStreamEndCapture(s, &cap_g);
                    if (!bok || ce != cudaSuccess) e = (ce != cudaSuccess) ? ce : cudaErrorUnknown;
                }
                cudaGraphNode_t child_node = nullptr;
                if (e == cudaSuccess) e = cudaGraphAddChildGraphNode(&child_node, cparams.conditional.phGraph_out[0], nullptr, 0, cap_g);
                cudaGraphExec_t ge = nullptr;
                if (e == cudaSuccess) e = cudaGraphInstantiate(&ge, root_g, 0);
                if (cap_g) cudaGraphDestroy(cap_g);
                if (root_g) cudaGraphDestroy(root_g);
                if (e != cudaSuccess) { err = std::string("cond loop graph: ") + cudaGetErrorString(e); ok = false; }
                else I.gcond[tkey] = ge;
            }
            if (ok) ok = cu_ok(cudaGraphLaunch(I.gcond[tkey], s), "cond loop launch", err);
            int32_t hstate[5] = {};
            if (ok) ok = cu_ok(cudaMemcpyAsync(hstate, I.d_cond_state, sizeof(hstate), cudaMemcpyDeviceToHost, s), "cond state D2H", err) &&
                         cu_ok(cudaStreamSynchronize(s), "cond loop sync", err);
            if (ok && I.cond_res && I.cond_out_vec) {
                I.cond_res->n_emitted      = hstate[0];
                I.cond_res->n_rounds       = hstate[1];
                I.cond_res->total_accepted = hstate[2];
                I.cond_res->next_anchor    = hstate[3];
                I.cond_res->hit_eos        = (hstate[4] != 0);
                I.cond_out_vec->resize(static_cast<size_t>(std::max(0, hstate[0])));
                if (hstate[0] > 0) {
                    ok = cu_ok(cudaMemcpy(I.cond_out_vec->data(), I.d_cond_out, static_cast<size_t>(hstate[0]) * sizeof(int32_t), cudaMemcpyDeviceToHost), "cond out D2H", err);
                }
                I.mix->window_committed(pos_, hstate[2]);
                pos_ += hstate[2];
                I.gdn_pos_dirty = false;
            }
#else
            err = "spec_run_cond_loop: requires CUDA >= 12.4";
            ok = false;
#endif
        }
        I.active_tree_parent = nullptr;
        I.win_mode = false; g_win_gemv = false; g_win_dev = -1;
        return ok;
    }
    if (I.win_req) {
        // ---- graph-based verify window (spec_launch): embed -> layers (window mixers: state untouched) -> head -> argmax -> accept (device keep), then the commit graph.
        // The first window of each size runs eagerly (kernel warm-up), the second one captures the two graphs, later ones launch them.  No host sync here.
        I.win_req = false;
        if (!I.mix->window_graph_ok(N)) { err = "window graphs are not available for N = " + std::to_string(N); return false; }
        if (N < 2 || N > 64 || n_logits != N || (I.win_sample && N > opt.logits_rows)) { err = "window: N must be 2..64 with logits for every row"; return false; }
        I.h_p0 = pos_;
        if (!cu_ok(cudaMemcpyAsync(I.d_p0, &I.h_p0, sizeof(int), cudaMemcpyHostToDevice, s), "p0 H2D", err)) return false;
        if (!I.mix->set_window_pos(pos_, N, s, err)) return false;
        I.win_mode = true; g_win_gemv = (N <= 16 || bw::exact_mode(opt.device)); g_win_dev = opt.device;
        const bool spec_off_hybrid_win = specmoeoff::specmoeoff_on() && I.spec_off.hybrid_ready() && m_->experts_host > 0 && !m_->stager && N >= 2 && N <= 16;
        const bool more_win_on = specmoeoff::more_prefetch_on() && I.spec_off.hybrid_ready() && m_->experts_host > 0 && !m_->stager && N >= 2 && N <= 16;
        auto run_win_layer = [&](int il, cudaStream_t st, bool eager_layer) -> bool {
            const Layer& Ly = m_->layers[il];
            if (Ly.ple.present && I.ple) {
                if (eager_layer && ple_spec_active && !ple_collected) {
                    if (!I.spec_off.ple_collect_upload_dequant(I.ple, I.ple_emb, N, c.ple_dim, st, err)) return false;
                    ple_collected = true;
                }
                f_ple(il, st);
            }
            if (opt.profile) sec("ple");
            f_hc_read(Ly.hc_attn, true, st);
            if (eager_layer && more_win_on) I.spec_off.more_prefetch_next(*m_, il, N, I.x, st);
            if (I.d_taps && il < 64 && I.tap_slot[il] >= 0) {
                gpu::df2_capture_tap(I.x, I.d_taps, N, D, I.n_taps, I.tap_slot[il], st);
            }
            if (opt.profile) sec("hc_pre");
            if (Ly.is_full ? !I.mix->attn_window(il, I.x, I.xr, N, I.y, st, err) : !I.mix->gdn_window(il, I.x, I.xr, N, I.y, st, err)) return false;
            if (opt.profile) sec(Ly.is_full ? "attn" : "gdn");
            f_inject(st);
            f_hc_read(Ly.hc_mlp, false, st);
            if (opt.profile) sec("hc_pre");
            if (bw::enabled(opt.device) && has_data(Ly.hc_mlp.inject)) {
                f_moe(il, st, true);
                if (!stage_err.empty()) { err = stage_err; return false; }
            } else {
                f_moe(il, st);
                if (!stage_err.empty()) { err = stage_err; return false; }
                f_inject(st);
            }
            return true;
        };
        auto body_verify = [&](cudaStream_t st) -> bool {
            f_embed(st);
            if (opt.profile) sec("embed");
            for (int il = 0; il < c.n_layers; ++il) {
                if (!run_win_layer(il, st, spec_off_hybrid_win || !I.graphs || opt.profile)) return false;
            }
            f_final(st);
            if (!I.win_sample) {   // greedy window: the argmax of every row and the accepted count on the device; a sampling window leaves the logits to the host
                if (!use_vhead_bp) gpu::argmax_rows_q4(I.lg, N, c.V, I.d_argmax, 0, st);
                gpu::spec_accept(I.d_argmax, I.d_ids, N, I.d_keep, st);
            }
            if (opt.profile) sec("final_head");
            return true;
        };
        auto body_commit = [&](cudaStream_t st) -> bool {
            if (!I.mix->commit_window(N, I.d_keep, st, err)) return false;
            if (I.ple && I.has_ple) gpu::ple_hist_commit(I.ple_gvn, I.ple_hist, I.ple_tmp, I.d_keep, HD, c.ple_conv_k, c.ngram, st);
            return true;
        };
        auto capture_graph = [&](cudaGraphExec_t& ge, const std::function<bool(cudaStream_t)>& body) -> bool {
            if (!cu_ok(cudaStreamBeginCapture(s, cudaStreamCaptureModeThreadLocal), "window graph begin", err)) return false;
            const bool bok = body(s);
            cudaGraph_t g = nullptr;
            cudaError_t e = cudaStreamEndCapture(s, &g);
            if (!bok || e != cudaSuccess) { if (g) cudaGraphDestroy(g); if (e != cudaSuccess) err = std::string("window graph end: ") + cudaGetErrorString(e); return false; }
            e = cudaGraphInstantiate(&ge, g, 0);
            cudaGraphDestroy(g);
            if (e != cudaSuccess) { err = std::string("window graph instantiate: ") + cudaGetErrorString(e); return false; }
            return true;
        };
        const bool use_win_graphs = I.graphs && !opt.profile && !spec_off_hybrid_win;
        const int ple_il = [&] { for (int il = 0; il < c.n_layers; ++il) if (m_->layers[il].ple.present) return il; return -1; }();
        const bool split_win_ple = use_win_graphs && !I.win_sample && ple_spec_active && !ple_collected && ple_il > 0;
        bool ok = true;
        if (split_win_ple) {
            // SpecMoEOff++ (STRATA_Q4_PLE_SPEC_BATCH=1): overlap embed + layers 0..ple_il-1 graph with NVMe Direct-IO batch,
            // then upload compact 72-B IQ4_NL rows + GPU dequant on ple_copy_stream right before Layer ple_il!
            auto body_pre = [&](cudaStream_t st) -> bool {
                f_embed(st);
                for (int il = 0; il < ple_il; ++il) if (!run_win_layer(il, st, false)) return false;
                return true;
            };
            auto body_post = [&](cudaStream_t st) -> bool {
                for (int il = ple_il; il < c.n_layers; ++il) if (!run_win_layer(il, st, false)) return false;
                f_final(st);
                if (!use_vhead_bp) gpu::argmax_rows_q4(I.lg, N, c.V, I.d_argmax, 0, st);
                gpu::spec_accept(I.d_argmax, I.d_ids, N, I.d_keep, st);
                return body_commit(st);
            };
            if (I.win_state_ple[N] == 0) {
                ok = body_pre(s);
                if (ok) { ok = I.spec_off.ple_collect_upload_dequant(I.ple, I.ple_emb, N, c.ple_dim, s, err); ple_collected = true; }
                if (ok) ok = body_post(s);
                if (ok) I.win_state_ple[N] = 1;
            } else {
                if (I.win_state_ple[N] == 1) {
                    ok = capture_graph(I.gwin_pre[N], body_pre);
                    if (ok) ok = cu_ok(cudaGraphLaunch(I.gwin_pre[N], s), "window pre-PLE graph launch", err);
                    if (ok) { ok = I.spec_off.ple_collect_upload_dequant(I.ple, I.ple_emb, N, c.ple_dim, s, err); ple_collected = true; }
                    if (ok) ok = capture_graph(I.gwin_post[N], body_post);
                    if (ok) ok = cu_ok(cudaGraphLaunch(I.gwin_post[N], s), "window post-PLE graph launch", err);
                    if (ok) I.win_state_ple[N] = 2;
                } else {
                    ok = cu_ok(cudaGraphLaunch(I.gwin_pre[N], s), "window pre-PLE graph launch", err);
                    if (ok) { ok = I.spec_off.ple_collect_upload_dequant(I.ple, I.ple_emb, N, c.ple_dim, s, err); ple_collected = true; }
                    if (ok) ok = cu_ok(cudaGraphLaunch(I.gwin_post[N], s), "window post-PLE graph launch", err);
                }
            }
        } else if (I.win_sample) {
            if (ple_spec_active && !ple_collected && use_win_graphs) {
                if (!I.spec_off.ple_collect_upload_dequant(I.ple, I.ple_emb, N, c.ple_dim, s, err)) ok = false;
                ple_collected = true;
            }
            if (ok && (I.win_stateS[N] == 0 || !use_win_graphs)) {
                ok = body_verify(s);
                if (ok && use_win_graphs) I.win_stateS[N] = 1;
            } else if (ok) {
                if (I.win_stateS[N] == 1) {
                    ok = capture_graph(I.gwinS[N], body_verify);
                    if (ok) I.win_stateS[N] = 2;
                }
                ok = ok && cu_ok(cudaGraphLaunch(I.gwinS[N], s), "window graph launch", err);
            }
        } else if (I.win_state[N] == 0 || !use_win_graphs) {
            ok = body_verify(s) && body_commit(s);
            if (ok && use_win_graphs) I.win_state[N] = 1;
        } else if (bw::mtp_tree_on(opt.device)) {
            if (ple_spec_active && !ple_collected) {
                if (!I.spec_off.ple_collect_upload_dequant(I.ple, I.ple_emb, N, c.ple_dim, s, err)) ok = false;
                ple_collected = true;
            }
            // Blackwell Stage 3: fuse verify + commit into ONE single CUDA Graph launch per round!
            if (ok && I.win_state[N] == 1) {
                auto body_both = [&](cudaStream_t st) -> bool { return body_verify(st) && body_commit(st); };
                ok = capture_graph(I.gwin_fused[N], body_both);
                if (ok) I.win_state[N] = 2;
            }
            ok = ok && cu_ok(cudaGraphLaunch(I.gwin_fused[N], s), "fused window+commit graph launch", err);
        } else if (I.halo) {
            if (ple_spec_active && !ple_collected) {
                if (!I.spec_off.ple_collect_upload_dequant(I.ple, I.ple_emb, N, c.ple_dim, s, err)) ok = false;
                ple_collected = true;
            }
            // STRATA_HALO_Q4: fuse verify + commit into 1 hipGraph per window size N
            if (ok && I.win_state[N] == 1) {
                ok = capture_graph(I.gwin_fused[N], [&](cudaStream_t st) { return body_verify(st) && body_commit(st); });
                if (ok) I.win_state[N] = 2;
            }
            ok = ok && cu_ok(cudaGraphLaunch(I.gwin_fused[N], s), "window graph launch", err);
        } else {
            if (ple_spec_active && !ple_collected) {
                if (!I.spec_off.ple_collect_upload_dequant(I.ple, I.ple_emb, N, c.ple_dim, s, err)) ok = false;
                ple_collected = true;
            }
            if (ok && I.win_state[N] == 1) {
                ok = capture_graph(I.gwin[N], body_verify) && capture_graph(I.gcom[N], body_commit);
                if (ok) I.win_state[N] = 2;
            }
            ok = ok && cu_ok(cudaGraphLaunch(I.gwin[N], s), "window graph launch", err) && cu_ok(cudaGraphLaunch(I.gcom[N], s), "commit graph launch", err);
        }
        I.win_mode = false; g_win_gemv = false; g_win_dev = -1;
        return ok;
    }
    const bool graphs = I.graphs && !embd_in && !I.batch && N == 1 && n_logits <= 1 && !opt.capture && !opt.profile && !m_->stager;   // the SSD tier syncs the stream at every MoE layer
    if (graphs) {
        // ---- decode with CUDA graphs: the GDN / MoE / hyper-connection work between two eager points (the PLE gather, an attention mixer) is one captured graph
        if (I.gdn_pos_dirty || !I.graph_ready) { I.mix->sync_gdn_pos(pos_); I.gdn_pos_dirty = false; }
        // attention layers inside the graph (device-side position, constant-grid kernels) when the mixers support it: the only eager point left is the PLE gather.
        // STRATA_HALO_Q4: on in both exact and fast forms (attn_decode_dev runs the same kernels as attn_run at N=1); STRATA_HALO_Q4_ATTN_GRAPH=0 keeps attention eager
        const bool attn_in_graph = I.mix->decode_graph_ok() && !std::getenv("STRATA_Q4_ATTN_EAGER") && (!I.halo || halo_q4_env_sub("STRATA_HALO_Q4_ATTN_GRAPH", true));
        const bool use_lsa_buckets = attn_in_graph && strata::kernels::qsa_lsa_scan_enabled();
        const int64_t lsa_bucket_blocks = use_lsa_buckets
            ? strata::kernels::qsa_lsa_bucket_blocks(static_cast<int64_t>(pos_) + 1, static_cast<int64_t>(opt.max_ctx) / 4 + 2)
            : -1;
        I.mix->set_decode_active_blocks(lsa_bucket_blocks);
        if (attn_in_graph && !I.mix->set_decode_pos(pos_, s, err)) return false;
        int seg = 0;
        bool ok = true;
        auto run_seg = [&](const std::function<bool(cudaStream_t)>& body) -> bool {
            std::vector<cudaGraphExec_t>& gxv = use_lsa_buckets
                ? (use_vhead_bp ? I.gx_bp_bucket(lsa_bucket_blocks) : I.gx_bucket(lsa_bucket_blocks))
                : (use_vhead_bp ? I.gx_bp() : I.gx());   // separate graph set for bit-plane lm_head greedy decode (never leaves I.lg stale)
            if (static_cast<int>(gxv.size()) <= seg) gxv.resize(seg + 1, nullptr);
            if (!gxv[seg]) {
                if (!cu_ok(cudaStreamBeginCapture(s, cudaStreamCaptureModeThreadLocal), "graph begin", err)) return false;
                const bool bok = body(s);
                cudaGraph_t g = nullptr;
                cudaError_t e = cudaStreamEndCapture(s, &g);
                if (!bok || e != cudaSuccess) { if (g) cudaGraphDestroy(g); if (e != cudaSuccess) err = std::string("graph end: ") + cudaGetErrorString(e); return false; }
                e = cudaGraphInstantiate(&gxv[seg], g, 0);
                cudaGraphDestroy(g);
                if (e != cudaSuccess) { err = std::string("graph instantiate: ") + cudaGetErrorString(e); return false; }
            }
            ++seg;
            return cu_ok(cudaGraphLaunch(gxv[seg - 1], s), "graph launch", err);
        };
        // the sequence of segments is the same for every token: each begins where the previous eager point ended
        bool first = true;   // the first segment starts with the embedding
        auto seg_begin_layer = [&](int il) {};
        (void)seg_begin_layer;
        int il = 0;
        bool carry_sub1 = false;   // layer il's attention mixer has just run eagerly: its inject and the mlp half come first in the next segment
        while (il < c.n_layers && ok) {
            const bool is_ple = m_->layers[il].ple.present && I.ple && !(il == 0 && false);
            if (is_ple && !ple_collected) {   // the rows issued at the top of forward: wait for them now (the GPU is busy with the segments launched so far), upload, go on
                const auto tg1 = std::chrono::steady_clock::now();
                if (ple_spec_active) {
                    if (!I.spec_off.ple_collect_upload_dequant(I.ple, I.ple_emb, 1, c.ple_dim, s, err)) return false;
                } else {
                    I.wait_ple_slot_h2d(I.ple_cur_slot);
                    float* cur_f32 = I.ple_f32_buf(I.ple_cur_slot);
                    if (!I.ple->collect(cur_f32, err)) { err = "PLE collect: " + err; return false; }
                    if (!cu_ok(cudaMemcpyAsync(I.ple_emb, cur_f32, static_cast<size_t>(c.ple_dim) * sizeof(float), cudaMemcpyHostToDevice, s), "ple H2D", err)) return false;
                    if (I.ev_ple_h2d_done[I.ple_cur_slot]) { (void)cudaEventRecord(I.ev_ple_h2d_done[I.ple_cur_slot], s); I.ple_h2d_inflight[I.ple_cur_slot] = true; }
                }
                g_ple_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tg1).count();
                ple_collected = true;
            }
            // one segment: [embed] [ple] ... layers ... up to (and including) the hc read of the next attention layer, or the end
            const int il0 = il;
            const bool carry = carry_sub1;
            const bool first_here = first;
            int stop_attn = -1;   // the attention layer that ends this segment
            std::vector<int> layers_here;
            for (int l = il; l < c.n_layers; ++l) {
                layers_here.push_back(l);
                if (!attn_in_graph && m_->layers[l].is_full && !(l == il && carry)) { stop_attn = l; break; }
                if (l + 1 < c.n_layers && m_->layers[l + 1].ple.present && I.ple) break;   // the next layer needs a PLE gather first
            }
            ok = run_seg([&](cudaStream_t st) -> bool {
                if (first_here) f_embed(st);
                if (is_ple) f_ple(il0, st);
                for (size_t k = 0; k < layers_here.size(); ++k) {
                    const int l = layers_here[k];
                    const Layer& Ly = m_->layers[l];
                    if (!(k == 0 && carry)) {
                        f_hc_read(Ly.hc_attn, true, st);
                        if (Ly.is_full) {
                            if (!attn_in_graph) break;   // the segment ends before the attention mixer
                            if (!I.mix->attn_decode(l, I.x, I.xr, I.y, st, err)) return false;
                        } else if (!I.mix->gdn(l, I.x, I.xr, N, pos_, I.y, st, err)) {
                            return false;
                        }
                    }
                    if (gpu::q4_sublayer_mega_enabled(opt.device) && N <= 8) {
                        gpu::Q4AttnGdnSublayerParams ap{};
                        ap.M = N;
                        ap.D = D;
                        ap.hc = c.hc;
                        ap.eps = c.eps;
                        ap.run_gdn_core = false;
                        ap.run_hc_epilogue = true;
                        ap.y_sub = I.y;
                        ap.raw_prev = I.raw;
                        ap.h = I.h;
                        ap.prefetch_ptr0 = Ly.moe.gate_bf16 ? static_cast<const void*>(Ly.moe.gate_bf16)
                                                            : static_cast<const void*>(Ly.moe.gate);
                        ap.prefetch_bytes0 = 256u * 1024u;
                        ap.prefetch_ptr1 = Ly.moe.sh_gate.qp ? static_cast<const void*>(Ly.moe.sh_gate.qp)
                                                             : static_cast<const void*>(Ly.moe.sh_gate.p);
                        ap.prefetch_bytes1 = 128u * 1024u;
                        gpu::launch_q4_attn_or_gdn_sublayer(ap, Ly.is_full, !gpu::q4_sublayer_mega_exact(), opt.device, st);
                    } else {
                        f_inject(st);
                    }
                    f_hc_read(Ly.hc_mlp, false, st);
                    static const bool mi = [] { const char* e = std::getenv("STRATA_Q4_D_MI"); return !(e && e[0] == '0'); }();
                    if (mi && has_data(Ly.hc_mlp.inject)) {   // moe_merge + hc_inject in one launch
                        f_moe(l, st, true);
                    } else {
                        f_moe(l, st);
                        f_inject(st);
                    }
                }
                if (stop_attn < 0 && layers_here.back() + 1 == c.n_layers) f_final(st);
                return true;
            });
            first = false;
            if (!ok) return false;
            if (stop_attn >= 0) {
                // eager attention mixer (position-dependent host arguments), then the next segment carries on with its inject
                if (!I.mix->attn(stop_attn, I.x, I.xr, N, pos_, I.y, s, err)) return false;
                carry_sub1 = true;
                il = stop_attn;
            } else {
                carry_sub1 = false;
                il = layers_here.back() + 1;
            }
        }
        if (!ok) return false;
        if (n_logits > 0 && logits) {
            logits->resize(static_cast<size_t>(n_logits) * c.V);
            if (!cu_ok(cudaMemcpyAsync(logits->data(), I.lg, logits->size() * sizeof(float), cudaMemcpyDeviceToHost, s), "logits D2H", err)) return false;
        }
        if (n_logits > 0 && argmax_out) {
            if (!use_vhead_bp) gpu::argmax_rows_q4(I.lg, n_logits, c.V, I.d_argmax, 0, s);
            if (!cu_ok(cudaMemcpyAsync(argmax_out, I.d_argmax, n_logits * sizeof(int), cudaMemcpyDeviceToHost, s), "argmax D2H", err)) return false;
            if (I.halo && I.d_fin) {   // STRATA_HALO_Q4: the serve loop's finite check of the rows, without their logits D2H
                I.h_fin = 0;
                cudaMemsetAsync(I.d_fin, 0, sizeof(int), s);
                k_halo_finite97<<<n_logits, 256, 0, s>>>(I.lg, c.V, I.d_fin);
                if (!cu_ok(cudaMemcpyAsync(&I.h_fin, I.d_fin, sizeof(int), cudaMemcpyDeviceToHost, s), "finite flag D2H", err)) return false;
            }
        }
        if (!cu_ok(cudaStreamSynchronize(s), "forward", err)) return false;
        I.graph_ready = true;
        I.gdn_pos_dirty = true;
        for (int i = 0; i < N; ++i) { I.ple_ctx[0] = I.ple_ctx[1]; I.ple_ctx[1] = ids[i]; }
        pos_ += N;
        last_forward_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        return true;
    }

    // ---- Blackwell Stage 3: Single-Graph Batched Serving (C1..C64, Defect B8 fix: 14,340 launches -> 1 graph launch!)
    const bool batch_graph_ready = I.batch && !I.seg && bw::batch_graph_on(opt.device) && I.graphs && I.mix->batch_graph_ok() &&
                                   I.d_bslot != nullptr && !embd_in && !opt.capture && !opt.profile && !m_->stager && !I.loop &&
                                   N >= 1 && N <= 64 && (!I.has_ple || !I.ple || I.d_ple_hist_tab != nullptr);
    if (batch_graph_ready) {
        if (!cu_ok(cudaMemcpyAsync(I.d_bslot, I.bslot.data(), static_cast<size_t>(N) * sizeof(int32_t), cudaMemcpyHostToDevice, s), "bslot H2D", err)) return false;
        if (!I.mix->batch_prepare_dev(I.bslot.data(), I.bpos.data(), N, s, err)) return false;
        const bool want_am = (n_logits > 0 && argmax_out != nullptr);
        const uint64_t bkey = (static_cast<uint64_t>(N) << 3) | (want_am ? 4ull : 0ull) | (use_vhead_bp ? 2ull : 0ull) | (n_logits > 0 ? 1ull : 0ull);
        auto batch_body = [&](cudaStream_t st) -> bool {
            f_embed(st);
            for (int il = 0; il < c.n_layers; ++il) {
                const Layer& Ly = m_->layers[il];
                if (Ly.ple.present && I.ple) {
                    L::fwht128(I.ple_emb, I.ple_embr, N, c.ple_dim, st);
                    gemv_dense(Ly.ple.key, I.ple_embr, N, I.ple_key, HD, st);
                    gpu::hc_norm(I.ple_key, Ly.ple.norm_key, N, c.hc, D, c.eps, I.ple_kn, st);
                    gemv_dense(Ly.ple.value, I.ple_embr, N, I.ple_val, D, st);
                    gpu::hc_norm(I.h, Ly.ple.norm_query, N, c.hc, D, c.eps, I.ple_qn, st);
                    gpu::ple_gate(I.ple_kn, I.ple_qn, I.ple_val, N, c.hc, D, I.ple_gv, st);
                    gpu::hc_norm(I.ple_gv, Ly.ple.norm_conv, N, c.hc, D, c.eps, I.ple_gvn, st);
                    gpu::bw_ple_conv_batch(I.h, I.ple_gv, I.ple_gvn, Ly.ple.conv, I.d_ple_hist_tab, I.d_bslot, N, HD, c.ple_conv_k, c.ngram, st);
                }
                f_hc_read(Ly.hc_attn, true, st);
                const bool okm = Ly.is_full ? I.mix->attn_batch_dev(il, I.x, I.xr, N, I.y, st, err)
                                            : I.mix->gdn_batch_dev(il, I.x, I.xr, N, I.y, st, err);
                if (!okm) return false;
                f_inject(st);
                f_hc_read(Ly.hc_mlp, false, st);
                if (bw::enabled(opt.device) && has_data(Ly.hc_mlp.inject)) {
                    f_moe(il, st, true);
                    if (!stage_err.empty()) { err = stage_err; return false; }
                } else {
                    f_moe(il, st);
                    if (!stage_err.empty()) { err = stage_err; return false; }
                    f_inject(st);
                }
            }
            f_final(st);
            if (want_am && !use_vhead_bp) gpu::argmax_rows_q4(I.lg, n_logits, c.V, I.d_argmax, 0, st);
            return true;
        };
        int& bstate = I.gbatch_state[bkey];
        bool ok = true;
        if (bstate == 0) {
            // First call for this batch size runs eagerly (warms up all kernel attributes before capture)
            ok = batch_body(s);
            if (ok) bstate = 1;
        } else {
            if (bstate == 1) {
                if (!cu_ok(cudaStreamBeginCapture(s, cudaStreamCaptureModeThreadLocal), "batch graph begin", err)) return false;
                const bool bok = batch_body(s);
                cudaGraph_t g = nullptr;
                cudaError_t e = cudaStreamEndCapture(s, &g);
                if (!bok || e != cudaSuccess) {
                    if (g) cudaGraphDestroy(g);
                    if (e != cudaSuccess) err = std::string("batch graph end: ") + cudaGetErrorString(e);
                    return false;
                }
                cudaGraphExec_t ge = nullptr;
                e = cudaGraphInstantiate(&ge, g, 0);
                cudaGraphDestroy(g);
                if (e != cudaSuccess) { err = std::string("batch graph instantiate: ") + cudaGetErrorString(e); return false; }
                I.gbatch[bkey] = ge;
                bstate = 2;
            }
            ok = cu_ok(cudaGraphLaunch(I.gbatch[bkey], s), "batch graph launch", err);
        }
        if (!ok) return false;
        if (n_logits > 0 && logits) {
            logits->resize(static_cast<size_t>(n_logits) * c.V);
            if (!cu_ok(cudaMemcpyAsync(logits->data(), I.lg, logits->size() * sizeof(float), cudaMemcpyDeviceToHost, s), "logits D2H", err)) return false;
        }
        if (want_am) {
            if (!cu_ok(cudaMemcpyAsync(argmax_out, I.d_argmax, n_logits * sizeof(int), cudaMemcpyDeviceToHost, s), "argmax D2H", err)) return false;
        }
        if (!cu_ok(cudaStreamSynchronize(s), "forward_batch(graph)", err)) return false;
        I.mix->batch_committed(I.bslot.data(), I.bpos.data(), N);
        for (int i = 0; i < N; ++i) {
            const int k = I.bslot[i];
            int32_t* cx = k == I.cur ? I.ple_ctx : I.slots[k].ctx;
            cx[0] = cx[1];
            cx[1] = ids[i];
            if (k == I.cur) ++pos_; else ++I.slots[k].pos;
        }
        last_forward_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        return true;
    }

    // ---- generic path (prefill, verify batches, capture, profile)
    if (I.gdn_pos_dirty) { I.mix->sync_gdn_pos(pos_); I.gdn_pos_dirty = false; }
    if (!is_stage1) {
        f_embed(s);
        if (embd_fail) { err = "forward: the picture rows upload failed"; return false; }
        capture(-1, "embed", I.x, D);
    } else {
        if (!cu_ok(cudaMemcpyAsync(I.h, h_pipe_in_, static_cast<size_t>(N) * HD * sizeof(float), cudaMemcpyHostToDevice, s), "pipe h H2D", err)) return false;
    }
    sec("embed");
    const bool loop_run = I.loop != nullptr && !I.loop_bypass;
    const bool use_hc_bf16 = (I.h_bf16 != nullptr && I.hc_rstd != nullptr) && N >= 64 && !opt.capture && !loop_run &&
                             !I.win_mode && !I.batch && !I.seg && D == 2048 && c.hc == 4 && c.hc_rank == 256;
    auto f_hc_read_bf16 = [&](const HcWeights& hw, bool scatter_prev, bool want_xr, cudaStream_t st) {
        gpu::hc_scatter_norm_fwht_bf16(I.h_bf16, scatter_prev ? I.y : nullptr, scatter_prev ? I.raw : nullptr,
                                       hw.norm, c.hc, D, c.eps, N, I.hc_rstd, I.rot, st);
        gemv_dense(hw.down, I.rot, N, I.t, c.hc_rank, st);
        gpu::hc_down_act_rot_prefill(I.t, N, c.hc_rank, c.hc, I.trot, nullptr, st);
        gemv_dense(hw.up, I.trot, N, I.u, HD, st);
        gpu::hc_mix_bf16(I.u, I.h_bf16, hw.norm, I.hc_rstd, c.hc, D, N, I.x, st);
        if (has_data(hw.inject)) gemv_dense(hw.inject, I.rot, N, I.raw, c.hc, st);
        if (want_xr) L::fwht128(I.x, I.xr, N, D, st);
    };
    if (use_hc_bf16) {
        gpu::hc_f32_to_bf16(I.h, I.h_bf16, static_cast<size_t>(N) * HD, s);
    }
    bool bf16_pending_scatter = false;
    int loop_pass = 0;   // the core pass the layer body runs for (0 = stock; the owner's Loop adds LoRAs on the passes >= 1 and on the coda)
    auto run_layer = [&](int il) -> bool {
        const Layer& Ly = m_->layers[il];
        if (opt.capture) capture(il, "h_in", I.h, HD);
        if (Ly.ple.present && I.ple) {
            if (ple_cur_deferred && !ple_collected) {
                std::string gerr;
                const bool bg_ok = I.ple_bg.wait(gerr);
                const int was_kind = I.ple_bg_active;
                I.ple_bg_active = 0;
                if (bg_ok) {
                    I.ple_cur_slot = ple_deferred_slot;
                    I.pre_valid = false;
                } else if (was_kind == 2) {
                    I.wait_ple_slot_h2d(I.ple_cur_slot);
                    I.hash.rows(ids, N, I.ple_ctx, I.ple_rows.data());
                    const bool gok = I.ple_raw_mode
                        ? I.ple->gather_raw_q4_0(I.ple_rows.data(), static_cast<size_t>(N), I.h_ple_raw[I.ple_cur_slot], err)
                        : I.ple->gather_batch(I.ple_rows.data(), static_cast<size_t>(N), I.ple_f32_buf(I.ple_cur_slot), err);
                    if (!gok) { err = "PLE gather: " + err; return false; }
                    I.pre_valid = false;
                } else {
                    err = "PLE gather: " + gerr;
                    return false;
                }
                if (!ple_upload_slot(I.ple_cur_slot, N, s, err)) return false;
                ple_collected = true;
            }
            if (ple_spec_active && !ple_collected) {
                if (!I.spec_off.ple_collect_upload_dequant(I.ple, I.ple_emb, N, c.ple_dim, s, err)) return false;
                ple_collected = true;
            }
            if (use_hc_bf16) {
                if (bf16_pending_scatter) { gpu::hc_inject_bf16(I.h_bf16, I.y, I.raw, c.hc, D, N, s); bf16_pending_scatter = false; }
                gpu::hc_bf16_to_f32(I.h_bf16, I.h, static_cast<size_t>(N) * HD, s);
            }
            f_ple(il, s);
            ple_launch_next_bg(N, ids, s);
            if (use_hc_bf16) {
                gpu::hc_f32_to_bf16(I.h, I.h_bf16, static_cast<size_t>(N) * HD, s);
            }
            capture(il, "after_ple", I.h, HD);
        }
        sec("ple");
        if (use_hc_bf16) {
            f_hc_read_bf16(Ly.hc_attn, bf16_pending_scatter, true, s);
            bf16_pending_scatter = false;
        } else {
            f_hc_read(Ly.hc_attn, true, s);
        }
        if (specmoeoff::more_prefetch_on() && I.spec_off.hybrid_ready() && !I.batch && !I.seg && !opt.capture && !loop_run && N >= 1 && N <= 16 && m_->experts_host > 0 && !m_->stager) {
            I.spec_off.more_prefetch_next(*m_, il, N, I.x, s);
        }
        if (I.d_taps && il < 64 && I.tap_slot[il] >= 0) {
            gpu::df2_capture_tap(I.x, I.d_taps, N, D, I.n_taps, I.tap_slot[il], s);
        }
        sec("hc_pre");
        capture(il, "attn_x", I.x, D);
        const bool okm = I.seg ? (Ly.is_full ? I.mix->attn_seg(il, I.x, I.xr, N, static_cast<int>(I.sg_slot.size()), I.sg_slot.data(), I.sg_row0.data(), I.sg_n.data(), I.sg_pos.data(), I.y, s, err)
                                              : I.mix->gdn_seg(il, I.x, I.xr, N, static_cast<int>(I.sg_slot.size()), I.sg_slot.data(), I.sg_row0.data(), I.sg_n.data(), I.sg_pos.data(), I.y, s, err))
                         : I.batch ? (Ly.is_full ? I.mix->attn_batch(il, I.x, I.xr, N, I.bslot.data(), I.bpos.data(), I.y, s, err) : I.mix->gdn_batch(il, I.x, I.xr, N, I.bslot.data(), I.bpos.data(), I.y, s, err))
                                 : (Ly.is_full ? I.mix->attn(il, I.x, I.xr, N, pos_, I.y, s, err) : I.mix->gdn(il, I.x, I.xr, N, pos_, I.y, s, err));
        if (!okm) return false;
        if (loop_run) I.loop->lora_add(0, loop_pass, il, I.x, I.y, N, s);   // the owner's Loop: attn LoRA on the token mixer's output
        capture(il, "mixer_y", I.y, D);
        sec(Ly.is_full ? "attn" : "gdn");
        if (use_hc_bf16) {
            // Fused into hc_mlp read: 1 BF16 read + 1 BF16 write instead of separate hc_inject + hc_norm + fwht128!
            f_hc_read_bf16(Ly.hc_mlp, true, false, s);
        } else {
            f_inject(s);
            capture(il, "h_attn", I.h, HD);
            f_hc_read(Ly.hc_mlp, false, s);
        }
        sec("hc_pre");
        capture(il, "mlp_x", I.x, D);
        const bool fuse_pf_mi = !use_hc_bf16 && bw::enabled(opt.device) && !loop_run && !opt.capture && has_data(Ly.hc_mlp.inject);
        f_moe(il, s, fuse_pf_mi);
        if (!stage_err.empty()) { err = stage_err; return false; }
        if (loop_run) I.loop->lora_add(1, loop_pass, il, I.x, I.y, N, s);   // mlp LoRA on the MoE block's output
        if (opt.capture) {
            capture(il, "moe_y", I.y, D);
            cudaStreamSynchronize(s);
            std::vector<int> ri(static_cast<size_t>(N) * c.top_k);
            std::vector<float> rwv(ri.size());
            cudaMemcpy(ri.data(), I.ridx, ri.size() * sizeof(int), cudaMemcpyDeviceToHost);
            cudaMemcpy(rwv.data(), I.rw, rwv.size() * sizeof(float), cudaMemcpyDeviceToHost);
            std::vector<float> rf(ri.begin(), ri.end());
            cap_["L" + std::to_string(il) + ".route_idx"] = std::move(rf);
            cap_["L" + std::to_string(il) + ".route_w"] = std::move(rwv);
        }
        if (use_hc_bf16) {
            bf16_pending_scatter = true;
        } else if (!fuse_pf_mi) {
            f_inject(s);
        }
        capture(il, "h_out", I.h, HD);
        if (il == 0 && ple_cur_deferred && !ple_collected) (void)cudaStreamQuery(s);
        return true;
    };
    if (!loop_run) {
        for (int il = m_->layer_start; il < m_->layer_end; ++il)
            if (!run_layer(il)) return false;
        if (use_hc_bf16) {
            if (bf16_pending_scatter) { gpu::hc_inject_bf16(I.h_bf16, I.y, I.raw, c.hc, D, N, s); bf16_pending_scatter = false; }
            gpu::hc_bf16_to_f32(I.h_bf16, I.h, static_cast<size_t>(N) * HD, s);
        }
    } else {
        // the owner's Loop (q4_loop.hpp): the stock pass over the prelude and the core, T - 1 extra core passes from the core's input state, then the coda
        LoopAdapter& LA = *I.loop;
        const size_t hb = static_cast<size_t>(N) * HD * sizeof(float);
        LA.set_flags(ids, N, pos_, s);
        for (int il = 0; il < LA.core_end(); ++il) {
            if (!run_layer(il)) return false;
            if (il == LA.core_start() - 1) cudaMemcpyAsync(I.loop_anchor, I.h, hb, cudaMemcpyDeviceToDevice, s);
        }
        cudaMemcpyAsync(I.loop_mprev, I.h, hb, cudaMemcpyDeviceToDevice, s);
        for (int p = 1; p < LA.passes(); ++p) {
            loop_pass = p;
            I.mix->set_pass(p);
            cudaMemcpyAsync(I.h, I.loop_anchor, hb, cudaMemcpyDeviceToDevice, s);
            for (int il = LA.core_start(); il < LA.core_end(); ++il) {
                LA.mixer(il, I.h, I.loop_mprev, N, s);
                if (!run_layer(il)) { I.mix->set_pass(0); return false; }
            }
            cudaMemcpyAsync(I.loop_mprev, I.h, hb, cudaMemcpyDeviceToDevice, s);
        }
        loop_pass = 0;
        I.mix->set_pass(0);
        for (int il = LA.core_end(); il < c.n_layers; ++il)
            if (!run_layer(il)) return false;
    }
    if (is_stage0) {
        if (!stage1_ || !h_pipe_buf_ || static_cast<size_t>(N) * HD > h_pipe_cap_) { err = "stage0: missing stage1 or pipe buffer too small"; return false; }
        if (!cu_ok(cudaMemcpyAsync(h_pipe_buf_, I.h, static_cast<size_t>(N) * HD * sizeof(float), cudaMemcpyDeviceToHost, s), "pipe h D2H", err)) return false;
        if (I.ple && I.has_ple && !I.hint.empty() && !opt.profile) {
            (void)cudaStreamQuery(s);
            const int n2 = static_cast<int>(I.hint.size());
            if (n2 <= opt.max_tokens && I.ple_bg_active == 0) {
                const int nxt_slot = 1 - I.ple_cur_slot;
                I.wait_ple_slot_h2d(nxt_slot);
                int32_t ctx[2] = {N >= 2 ? ids[N - 2] : I.ple_ctx[1], ids[N - 1]};
                I.hash.rows(I.hint.data(), n2, ctx, I.pre_rows.data());
                std::string gerr;
                I.pre_valid = I.ple_raw_mode
                    ? I.ple->gather_raw_q4_0(I.pre_rows.data(), static_cast<size_t>(n2), I.h_ple_raw[nxt_slot], gerr)
                    : I.ple->gather_batch(I.pre_rows.data(), static_cast<size_t>(n2), I.ple_f32_buf(nxt_slot), gerr);
                I.pre_ids = I.hint;
                I.pre_ctx[0] = ctx[0];
                I.pre_ctx[1] = ctx[1];
            }
            I.hint.clear();
        }
        if (!cu_ok(cudaStreamSynchronize(s), "stage0 sync", err)) return false;
        for (int i = 0; i < N; ++i) { I.ple_ctx[0] = I.ple_ctx[1]; I.ple_ctx[1] = ids[i]; }
        pos_ += N;
        last_forward_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        return true;
    }
    f_final(s);
    if (I.ple && I.has_ple && !I.hint.empty() && !opt.profile) {
        // the whole chunk is queued: gather the PLE rows of the next chunk (host hash + table reads) while the GPU works
        (void)cudaStreamQuery(s);
        const int n2 = static_cast<int>(I.hint.size());
        if (n2 <= opt.max_tokens && I.ple_bg_active == 0) {
            const int nxt_slot = 1 - I.ple_cur_slot;
            I.wait_ple_slot_h2d(nxt_slot);
            int32_t ctx[2] = {N >= 2 ? ids[N - 2] : I.ple_ctx[1], ids[N - 1]};
            I.hash.rows(I.hint.data(), n2, ctx, I.pre_rows.data());
            std::string gerr;
            I.pre_valid = I.ple_raw_mode
                ? I.ple->gather_raw_q4_0(I.pre_rows.data(), static_cast<size_t>(n2), I.h_ple_raw[nxt_slot], gerr)
                : I.ple->gather_batch(I.pre_rows.data(), static_cast<size_t>(n2), I.ple_f32_buf(nxt_slot), gerr);
            I.pre_ids = I.hint;
            I.pre_ctx[0] = ctx[0];
            I.pre_ctx[1] = ctx[1];
        }
        I.hint.clear();
    }
    capture(c.n_layers, "mixer_out", I.x, D);
    sec("hc_final");
    if (n_logits > 0 && logits) {
        logits->resize(static_cast<size_t>(n_logits) * c.V);
        if (!cu_ok(cudaMemcpyAsync(logits->data(), I.lg, logits->size() * sizeof(float), cudaMemcpyDeviceToHost, s), "logits D2H", err)) return false;
    }
    if (n_logits > 0 && argmax_out) {
        if (!use_vhead_bp) gpu::argmax_rows_q4(I.lg, n_logits, c.V, I.d_argmax, 0, s);
        if (!cu_ok(cudaMemcpyAsync(argmax_out, I.d_argmax, n_logits * sizeof(int), cudaMemcpyDeviceToHost, s), "argmax D2H", err)) return false;
        if (I.halo && I.d_fin) {   // STRATA_HALO_Q4: the serve loop's finite check of the rows, without their logits D2H
            I.h_fin = 0;
            cudaMemsetAsync(I.d_fin, 0, sizeof(int), s);
            k_halo_finite97<<<n_logits, 256, 0, s>>>(I.lg, c.V, I.d_fin);
            if (!cu_ok(cudaMemcpyAsync(&I.h_fin, I.d_fin, sizeof(int), cudaMemcpyDeviceToHost, s), "finite flag D2H", err)) return false;
        }
    }
    if (!cu_ok(cudaStreamSynchronize(s), "forward", err)) return false;
    sec("head_sync");
    // PLE context: the last ngram - 1 tokens of the sequence
    if (I.seg) {   // n consecutive tokens of each segment's slot
        for (size_t j = 0; j < I.sg_slot.size(); ++j) {
            const int k = I.sg_slot[j];
            int32_t* cx = k == I.cur ? I.ple_ctx : I.slots[k].ctx;
            for (int i = 0; i < I.sg_n[j]; ++i) { cx[0] = cx[1]; cx[1] = ids[I.sg_row0[j] + i]; }
            if (k == I.cur) pos_ += I.sg_n[j]; else I.slots[k].pos += I.sg_n[j];
        }
    } else if (I.batch) {   // one token of each slot: that slot's context and position advance
        for (int i = 0; i < N; ++i) {
            const int k = I.bslot[i];
            int32_t* cx = k == I.cur ? I.ple_ctx : I.slots[k].ctx;
            cx[0] = cx[1];
            cx[1] = ids[i];
            if (k == I.cur) ++pos_; else ++I.slots[k].pos;
        }
    } else {
        if (!is_stage1 && ids != nullptr) {
            for (int i = 0; i < N; ++i) { I.ple_ctx[0] = I.ple_ctx[1]; I.ple_ctx[1] = ids[i]; }
        }
        pos_ += N;
    }
    last_forward_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    return true;
}

// ---- --parallel: one decode step of B sequences.  Row r runs ids[r] in slot slots[r] (distinct slots) at that slot's next position; the dense, hyper-connection, router and expert work
// is one batch over the B rows, the GDN / attention recurrences run per slot.  Returns the logits of every row (logits [B][V]) and / or the greedy token of every row.
bool Q4Engine::forward_batch(const int* slots, const int* ids, int B, std::vector<float>* logits, std::string& err, int* argmax_out) {
    Impl& I = *p_;
    if (I.nslots < 2) { err = "forward_batch: the engine has one slot (--parallel N)"; return false; }
    if (B < 1 || B > I.nslots || B > opt.max_tokens || B > opt.logits_rows) { err = "forward_batch: B must be 1.." + std::to_string(std::min(I.nslots, std::min(opt.max_tokens, opt.logits_rows))); return false; }
    if (I.spec_open) { err = "forward_batch: a speculative window is open"; return false; }
    I.bslot.assign(slots, slots + B);
    I.bpos.resize(B);
    for (int i = 0; i < B; ++i) {
        const int k = slots[i];
        if (k < 0 || k >= I.nslots) { err = "forward_batch: slot out of range"; return false; }
        for (int j = 0; j < i; ++j) if (slots[j] == k) { err = "forward_batch: a slot twice"; return false; }
        I.bpos[i] = slot_pos(k);
        if (I.bpos[i] + 1 > opt.max_ctx) { err = "forward_batch: context full in slot " + std::to_string(k); return false; }
        if (opt.kv_elastic) {   // the KV chunks of that slot's pools
            I.mix->set_slot(k);
            const bool ok = I.mix->ensure_ctx(I.bpos[i] + 1, err);
            I.mix->set_slot(I.cur);
            if (!ok) return false;
        }
    }
    I.drain_ple_bg();
    I.pre_valid = false;
    I.hint.clear();
    // the routed experts of a batched step: the tensor-core grouped kernels from 8 rows (the scalar grouped ones are slow for 16..63 rows: 16 slots 141 -> 206 tok/s, 32 slots 226 -> 380);
    // an explicit STRATA_Q4_MOE_TC_MIN_N keeps the user's value
    static const bool tc_env = std::getenv("STRATA_Q4_MOE_TC_MIN_N") != nullptr;
    const int tc_saved = I.moe.tc_min_n;
    if (!tc_env && B >= 8) I.moe.tc_min_n = std::min(tc_saved, 8);
    I.batch = true;
    const bool ok = forward(ids, B, B, logits, err, argmax_out);
    I.batch = false;
    I.moe.tc_min_n = tc_saved;
    return ok;
}

// ---- --parallel: the joint read of several prompts (BCO).  Segment j = lens[j] consecutive tokens of slot slots[j] (distinct) from that slot's position; ids holds the segments one after the other.
// The dense, hyper-connection, router and expert work is one pass over all the rows (each routed expert is read once for every prompt); the recurrences / attention run per segment on the slot's state.
// logits [n][V] = the logits of the last token of each segment with want[j] != 0, in segment order.
bool Q4Engine::forward_segments(const int* slots, const int* lens, const int* want, int nseg, const int* ids, std::vector<float>* logits, std::string& err) {
    Impl& I = *p_;
    if (I.nslots < 2) { err = "forward_segments: the engine has one slot (--parallel N)"; return false; }
    if (I.loop && !I.loop_bypass) { err = "forward_segments: not with the Loop"; return false; }
    if (I.spec_open) { err = "forward_segments: a speculative window is open"; return false; }
    if (nseg < 1) { err = "forward_segments: no segment"; return false; }
    int N = 0, nl = 0;
    I.sg_slot.assign(slots, slots + nseg);
    I.sg_n.assign(lens, lens + nseg);
    I.sg_row0.resize(nseg);
    I.sg_pos.resize(nseg);
    I.sg_lrow.clear();
    for (int j = 0; j < nseg; ++j) {
        const int k = slots[j];
        if (k < 0 || k >= I.nslots) { err = "forward_segments: slot out of range"; return false; }
        for (int i = 0; i < j; ++i) if (slots[i] == k) { err = "forward_segments: a slot twice"; return false; }
        if (lens[j] < 1) { err = "forward_segments: an empty segment"; return false; }
        I.sg_row0[j] = N;
        I.sg_pos[j] = slot_pos(k);
        N += lens[j];
        if (I.sg_pos[j] + lens[j] > opt.max_ctx) { err = "forward_segments: context full in slot " + std::to_string(k); return false; }
        if (want[j]) I.sg_lrow.push_back(N - 1);
    }
    nl = static_cast<int>(I.sg_lrow.size());
    if (N > opt.max_tokens) { err = "forward_segments: " + std::to_string(N) + " tokens in one pass (at most " + std::to_string(opt.max_tokens) + ")"; return false; }
    if (nl > opt.logits_rows) { err = "forward_segments: too many logits rows"; return false; }
    if (opt.kv_elastic) {   // the KV chunks of each slot's pools
        for (int j = 0; j < nseg; ++j) {
            I.mix->set_slot(slots[j]);
            const bool ok = I.mix->ensure_ctx(I.sg_pos[j] + lens[j], err);
            I.mix->set_slot(I.cur);
            if (!ok) return false;
        }
    }
    I.drain_ple_bg();
    I.pre_valid = false;
    I.hint.clear();
    I.batch = true;
    I.seg = true;
    const bool ok = forward(ids, N, nl, nl > 0 ? logits : nullptr, err, nullptr);
    I.seg = false;
    I.batch = false;
    return ok;
}

bool Q4Engine::window_ok(int N) const {
    if (stage1_) return false;
    if (!m_ || !p_->mix || p_->cur != 0 || !p_->graphs || N < 2 || N > opt.max_tokens || !p_->mix->window_graph_ok(N)) return false;
    if (N <= 16) return N <= opt.logits_rows;
    return N <= 64 && m_->vhead_bp.valid() && p_->vhead_sc.arena != nullptr;
}

int Q4Engine::wide_window_max() const {
    if (window_ok(64)) return 64;
    if (window_ok(32)) return 32;
    return window_ok(16) ? 16 : 0;
}

bool Q4Engine::spec_launch(const int* ids, int N, std::string& err, bool sample) {
    Impl& I = *p_;
    if (!window_ok(N) || (sample && N > opt.logits_rows)) { err = "spec_launch: no window graphs for N = " + std::to_string(N); return false; }
    if (I.spec_open) { err = "spec_launch: the eager window was not committed"; return false; }
    I.spec_pos0 = pos_;
    I.spec_ids.assign(ids, ids + N);
    I.win_req = true;
    I.win_sample = sample;
    static const bool tc_env = std::getenv("STRATA_Q4_MOE_TC_MIN_N") != nullptr;
    const int tc_saved = I.moe.tc_min_n;
    if (!tc_env && N > 16 && !bw::exact_mode(opt.device)) I.moe.tc_min_n = std::min(tc_saved, 8);
    const bool ok = forward(ids, N, N, nullptr, err, nullptr);
    I.moe.tc_min_n = tc_saved;
    I.win_sample = false;
    I.win_n = N;
    return ok;
}

bool Q4Engine::spec_logits(float* host, int N, std::string& err) {
    Impl& I = *p_;
    return cu_ok(cudaMemcpyAsync(host, I.lg, static_cast<size_t>(N) * m_->cfg.V * sizeof(float), cudaMemcpyDeviceToHost, I.s), "window logits D2H", err) && cu_ok(cudaStreamSynchronize(I.s), "window logits", err);
}

// the commit of a sampling window with the host's accepted count: d_keep and the token that follows the kept rows (the drafter's refresh reads it from the argmax slots) go in
bool Q4Engine::spec_commit_keep(int keep, int next_tok, std::string& err) {
    Impl& I = *p_;
    const int N = I.win_n;
    if (keep < 1 || keep > N) { err = "spec_commit_keep: keep out of range"; return false; }
    cudaStream_t s = I.s;
    if (!cu_ok(cudaMemcpyAsync(I.d_keep, &keep, sizeof(int), cudaMemcpyHostToDevice, s), "keep H2D", err) ||
        !cu_ok(cudaMemcpyAsync(I.d_argmax + (keep - 1), &next_tok, sizeof(int), cudaMemcpyHostToDevice, s), "next token H2D", err))
        return false;
    return spec_commit_dev(err);
}

bool Q4Engine::spec_commit_dev(std::string& err) {
    Impl& I = *p_;
    const int N = I.win_n;
    const Q4Cfg& c = m_->cfg;
    cudaStream_t s = I.s;
    auto body = [&](cudaStream_t st) -> bool {
        if (!I.mix->commit_window(N, I.d_keep, st, err)) return false;
        if (I.ple && I.has_ple) gpu::ple_hist_commit(I.ple_gvn, I.ple_hist, I.ple_tmp, I.d_keep, c.hcD(), c.ple_conv_k, c.ngram, st);
        return true;
    };
    if (I.win_stateCS[N] == 0 || !I.graphs) {
        const bool ok = body(s);
        if (ok && I.graphs) I.win_stateCS[N] = 1;
        return ok;
    }
    if (I.win_stateCS[N] == 1) {
        if (!cu_ok(cudaStreamBeginCapture(s, cudaStreamCaptureModeThreadLocal), "commit graph begin", err)) return false;
        const bool bok = body(s);
        cudaGraph_t g = nullptr;
        cudaError_t e = cudaStreamEndCapture(s, &g);
        if (!bok || e != cudaSuccess) { if (g) cudaGraphDestroy(g); if (e != cudaSuccess) err = std::string("commit graph end: ") + cudaGetErrorString(e); return false; }
        e = cudaGraphInstantiate(&I.gcomS[N], g, 0);
        cudaGraphDestroy(g);
        if (e != cudaSuccess) { err = std::string("commit graph instantiate: ") + cudaGetErrorString(e); return false; }
        I.win_stateCS[N] = 2;
    }
    return cu_ok(cudaGraphLaunch(I.gcomS[N], s), "commit graph launch", err);
}

const float* Q4Engine::logits_dev() const { return p_->lg; }
int* Q4Engine::keep_dev() { return p_->d_keep; }
int* Q4Engine::argmax_dev() { return p_->d_argmax; }

void Q4Engine::spec_finish(int keep) {
    Impl& I = *p_;
    for (int i = 0; i < keep && i < static_cast<int>(I.spec_ids.size()); ++i) { I.ple_ctx[0] = I.ple_ctx[1]; I.ple_ctx[1] = I.spec_ids[i]; }
    I.mix->window_committed(I.spec_pos0, keep);
    pos_ = I.spec_pos0 + keep;
    I.gdn_pos_dirty = false;
}

Q4Engine::SpecDev Q4Engine::spec_dev() const { return SpecDev{p_->d_ids, p_->d_argmax, p_->d_keep, p_->d_p0, p_->h}; }

bool Q4Engine::enable_taps(const std::vector<int>& layers, std::string& err) {
    Impl& I = *p_;
    if (!m_) { err = "enable_taps: engine not initialized"; return false; }
    if (layers.empty()) { err = "enable_taps: empty layer list"; return false; }
    if (I.d_taps) { cudaFree(I.d_taps); I.d_taps = nullptr; }
    if (I.d_taps_win) { cudaFree(I.d_taps_win); I.d_taps_win = nullptr; }
    for (int i = 0; i < 64; ++i) I.tap_slot[i] = -1;
    I.tap_layers = layers;
    I.n_taps = static_cast<int>(layers.size());
    for (int i = 0; i < I.n_taps; ++i) {
        if (layers[i] < 0 || layers[i] >= 64) { err = "enable_taps: layer index out of range"; return false; }
        I.tap_slot[layers[i]] = i;
    }
    const size_t w = static_cast<size_t>(I.n_taps) * static_cast<size_t>(m_->cfg.D);
    if (!dalloc(&I.d_taps, static_cast<size_t>(opt.max_tokens) * w, "d_taps", err) ||
        !dalloc(&I.d_taps_win, 16ull * w, "d_taps_win", err)) {
        if (I.d_taps) { cudaFree(I.d_taps); I.d_taps = nullptr; }
        if (I.d_taps_win) { cudaFree(I.d_taps_win); I.d_taps_win = nullptr; }
        I.n_taps = 0;
        return false;
    }
    return true;
}

const float* Q4Engine::taps_dev() const { return p_ ? p_->d_taps : nullptr; }
float* Q4Engine::taps_win_dev() const { return p_ ? p_->d_taps_win : nullptr; }
int Q4Engine::taps_width() const { return (p_ && m_) ? (p_->n_taps * m_->cfg.D) : 0; }
bool Q4Engine::has_ple() const { return p_ && p_->ple != nullptr && p_->has_ple; }

bool Q4Engine::spec_launch_tree(const gpu::BwTree16Dev& tree, int N, const int* h_ids, const int* h_parent,
                                const std::function<bool(cudaStream_t, std::string&)>& post_commit, std::string& err, int graph_tag) {
    Impl& I = *p_;
    if (!window_ok(N)) { err = "spec_launch_tree: no window graphs for N = " + std::to_string(N); return false; }
    if (I.spec_open) { err = "spec_launch_tree: eager window open"; return false; }
    if (I.has_ple && I.ple && (!h_ids || !h_parent)) { err = "spec_launch_tree: host ids/parent required when PLE is active"; return false; }
    I.spec_pos0 = pos_;
    I.tree_req = true;
    I.cond_req = false;
    I.tree_cur = &tree;
    I.tree_h_ids = h_ids;
    I.tree_h_parent = h_parent;
    I.tree_tag = graph_tag;
    I.tree_post = post_commit;
    const bool ok = forward(nullptr, N, N, nullptr, err, nullptr);
    I.tree_cur = nullptr;
    I.tree_h_ids = nullptr;
    I.tree_h_parent = nullptr;
    I.tree_post = nullptr;
    I.win_n = N;
    return ok;
}

void Q4Engine::spec_tree_finish(int keep, const int* accepted_toks) {
    Impl& I = *p_;
    for (int i = 0; i < keep; ++i) {
        I.ple_ctx[0] = I.ple_ctx[1];
        I.ple_ctx[1] = accepted_toks[i];
    }
    I.mix->window_committed(I.spec_pos0, keep);
    pos_ = I.spec_pos0 + keep;
    I.gdn_pos_dirty = false;
}

bool Q4Engine::spec_run_cond_loop(const gpu::BwTree16Dev& tree, int N, int max_new, int max_iters,
                                  const int* stop_ids, int n_stop,
                                  const std::function<bool(cudaStream_t, std::string&)>& post_commit,
                                  std::vector<int>& out_tokens, CondLoopResult& res, std::string& err) {
    Impl& I = *p_;
    if (!window_ok(N)) { err = "spec_run_cond_loop: no window graphs for N = " + std::to_string(N); return false; }
    if (I.has_ple && I.ple) { err = "spec_run_cond_loop: host PLE active (use spec_launch_tree per round)"; return false; }
    if (I.spec_open) { err = "spec_run_cond_loop: eager window open"; return false; }
    if (opt.kv_elastic && !I.mix->ensure_ctx(std::min(opt.max_ctx, pos_ + max_iters * N + N), err)) return false;
    I.spec_pos0 = pos_;
    I.tree_req = true;
    I.cond_req = true;
    I.tree_cur = &tree;
    I.tree_h_ids = nullptr;
    I.tree_h_parent = nullptr;
    I.tree_tag = 100;
    I.tree_post = post_commit;
    I.cond_max_new = max_new;
    I.cond_max_iters = max_iters;
    I.cond_stops_host = stop_ids;
    I.cond_n_stop = n_stop;
    I.cond_out_vec = &out_tokens;
    I.cond_res = &res;
    const bool ok = forward(nullptr, N, N, nullptr, err, nullptr);
    I.tree_cur = nullptr;
    I.tree_post = nullptr;
    I.cond_stops_host = nullptr;
    I.cond_out_vec = nullptr;
    I.cond_res = nullptr;
    return ok;
}

const float* Q4Engine::streams_dev() const { return stage1_ ? stage1_->streams_dev() : p_->h; }
cudaStream_t Q4Engine::stream() const { return stage1_ ? stage1_->stream() : p_->s; }
int Q4Engine::halo_mode() const { return p_ ? p_->halo : 0; }
bool Q4Engine::last_argmax_finite() const { return stage1_ ? stage1_->last_argmax_finite() : (!p_ || p_->h_fin == 0); }

bool Q4Engine::eager_spec_ok(int N) const {
    if (stage1_) return m_ && p_->mix && p_->cur == 0 && N >= 2 && N <= 16 && N <= opt.max_tokens && N <= stage1_->opt.logits_rows;
    return m_ && p_->mix && p_->cur == 0 && !p_->graphs && N >= 2 && N <= 16 && N <= opt.max_tokens && N <= opt.logits_rows;
}

bool Q4Engine::forward_spec(const int* ids, int N, int* argmax_out, std::string& err) {
    return forward_spec_logits(ids, N, nullptr, argmax_out, err);
}

bool Q4Engine::forward_spec_logits(const int* ids, int N, std::vector<float>* logits, int* argmax_out, std::string& err) {
    Impl& I = *p_;
    const int lr = stage1_ ? stage1_->opt.logits_rows : opt.logits_rows;
    if (N < 2 || N > 16 || N > opt.max_tokens || N > lr) { err = "forward_spec: N must be 2..16 and within max_tokens / logits_rows"; return false; }
    if (I.spec_open) { err = "forward_spec: the previous window was not committed"; return false; }
    if (I.cur != 0) { err = "forward_spec: speculative windows run in slot 0 only"; return false; }
    if (!cu_ok(cudaSetDevice(opt.device), "cudaSetDevice(forward_spec)", err)) return false;
    I.spec_pos0 = pos_;
    I.spec_n = N;
    I.spec_ids.assign(ids, ids + N);
    I.ple_ctx_save[0] = I.ple_ctx[0];
    I.ple_ctx_save[1] = I.ple_ctx[1];
    const size_t hist_bytes = I.ple_hist ? sizeof(float) * static_cast<size_t>(m_->cfg.hcD()) * (m_->cfg.ple_conv_k - 1) * m_->cfg.ngram : 0;
    if (hist_bytes && !cu_ok(cudaMemcpyAsync(I.ple_snap, I.ple_hist, hist_bytes, cudaMemcpyDeviceToDevice, I.s), "ple snapshot", err)) return false;
    I.mix->checkpoint();
    const bool use_spec_fast = gpu::rdna23_mtp_on(opt.device);
    const bool saved_win_gemv = g_win_gemv;
    if (use_spec_fast) {
        I.spec_verify = true;
        g_win_gemv = true;
    }
    in_stage0_ = true;
    const bool ok0 = forward(ids, N, stage1_ ? 0 : N, stage1_ ? nullptr : logits, err, stage1_ ? nullptr : argmax_out);
    in_stage0_ = false;
    I.spec_verify = false;
    g_win_gemv = saved_win_gemv;
    if (!ok0) return false;
    if (stage1_) {
        if (!stage1_->forward_spec_from_h(h_pipe_buf_, N, logits, argmax_out, err)) return false;
    }
    I.spec_open = true;
    return true;
}

bool Q4Engine::spec_commit(int n_keep, std::string& err) {
    Impl& I = *p_;
    struct PleCurrentGuard {
        Impl& I;
        ~PleCurrentGuard() {
            if (I.ple_bg_active == 1) {
                std::string ignored;
                (void)I.ple_bg.wait(ignored);
                I.ple_bg_active = 0;
            }
        }
    } ple_cur_guard{I};
    const Q4Cfg& c = m_->cfg;
    if (!I.spec_open) { err = "spec_commit: no open window"; return false; }
    if (n_keep < 1 || n_keep > I.spec_n) { err = "spec_commit: n_keep out of range"; return false; }
    if (!cu_ok(cudaSetDevice(opt.device), "cudaSetDevice(spec_commit)", err)) return false;
    I.spec_open = false;
    const bool stream_ord = gpu::rdna23_mtp_on(opt.device) || stage1_ != nullptr || (m_->layer_start > 0);
    if (stream_ord) {
        if (!I.mix->rollback_on_stream(I.spec_pos0, n_keep, I.s, err)) return false;
    } else {
        if (!I.mix->rollback(I.spec_pos0, n_keep, err)) return false;
    }
    if (n_keep < I.spec_n) {
        // PLE: the conv history back to before the window, then advanced by the kept tokens' normed gates (still in ple_gvn from the window); the context = the last two tokens
        if (I.ple_hist) {
            const size_t hist_bytes = sizeof(float) * static_cast<size_t>(c.hcD()) * (c.ple_conv_k - 1) * c.ngram;
            if (!cu_ok(cudaMemcpyAsync(I.ple_hist, I.ple_snap, hist_bytes, cudaMemcpyDeviceToDevice, I.s), "ple restore", err)) return false;
            for (const Layer& Ly : m_->layers)
                if (Ly.ple.present) {
                    gpu::ple_conv_add(I.hn, I.ple_gv, I.ple_gvn, Ly.ple.conv, I.ple_hist, I.ple_tmp, n_keep, c.hcD(), c.ple_conv_k, c.ngram, I.s);   // h = scratch (hn): only the history matters
                    break;
                }
            if (!stream_ord && !cu_ok(cudaStreamSynchronize(I.s), "spec_commit", err)) return false;
        }
        I.ple_ctx[0] = I.ple_ctx_save[0];
        I.ple_ctx[1] = I.ple_ctx_save[1];
        for (int i = 0; i < n_keep; ++i) { I.ple_ctx[0] = I.ple_ctx[1]; I.ple_ctx[1] = I.spec_ids[i]; }
    }
    pos_ = I.spec_pos0 + n_keep;
    I.gdn_pos_dirty = true;   // the next graph decode re-syncs the mixers' host position counters
    if (stage1_) {
        if (!stage1_->spec_commit(n_keep, err)) return false;
    }
    return true;
}

int env_int(const char* name, int dflt) {
    const char* e = std::getenv(name);
    return e && e[0] ? std::atoi(e) : dflt;
}
}  // namespace strata::q4lite
