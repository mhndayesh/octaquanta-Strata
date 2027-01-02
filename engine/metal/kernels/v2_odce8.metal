// v2_odce8.metal - `.strata v2` Dense GQA / MoE / DeepSeek MLA Metal compute kernels.
// Compiled concatenated AFTER `sk_codes.metal` so it reuses `sk_sb_bytes`, `sk_eff`,
// `sk_load8<CODE>`, `sk_row_dot`, `E8P12_TAB`, and `QTIP_LUT` with zero duplication.

struct V2RopeArgs {
    float base;
    int   scale_kind;  // 0=none, 1=linear, 2=llama3, 3=yarn
    float factor;
    int   orig_ctx;
    float low_f;
    float high_f;
    float beta_fast;
    float beta_slow;
};

inline float v2_rope_freq(int idx, int rope_dim, V2RopeArgs rp) {
    float inv_f = pow(rp.base, -float(2 * idx) / float(rope_dim));
    if (rp.scale_kind == 1 && rp.factor > 0.0f) {
        inv_f /= rp.factor;
    } else if (rp.scale_kind == 2 && rp.factor > 0.0f && rp.orig_ctx > 0) {
        const float wavelen = 6.283185307179586f / inv_f;
        const float low_w = float(rp.orig_ctx) / rp.low_f;
        const float high_w = float(rp.orig_ctx) / rp.high_f;
        if (wavelen > low_w) inv_f /= rp.factor;
        else if (wavelen >= high_w) {
            const float smooth = (float(rp.orig_ctx) / wavelen - rp.low_f) / (rp.high_f - rp.low_f);
            inv_f = (1.0f - smooth) * inv_f / rp.factor + smooth * inv_f;
        }
    } else if (rp.scale_kind == 3 && rp.factor > 1.0f && rp.orig_ctx > 0) {
        const float low = (float(rope_dim) * log(float(rp.orig_ctx) / (rp.beta_fast * 6.283185307179586f))) / (2.0f * log(rp.base));
        const float high = (float(rope_dim) * log(float(rp.orig_ctx) / (rp.beta_slow * 6.283185307179586f))) / (2.0f * log(rp.base));
        const float ramp = clamp((float(idx) - low) / max(0.001f, high - low), 0.0f, 1.0f);
        inv_f = inv_f * (1.0f - ramp) + (inv_f / rp.factor) * ramp;
    }
    return inv_f;
}

inline float v2_kv_read(device const uchar* data, device const ushort* sc,
                        int slot, int nkv, int h, int hd, int d, int kv_fmt) {
    if (kv_fmt == 0) {
        device const half* p = (device const half*)data;
        return float(p[(ulong(slot) * nkv + h) * hd + d]);
    }
    if (kv_fmt == 1) {
        device const char* p = (device const char*)data;
        const float s = float(as_type<half>(sc[ulong(slot) * nkv + h]));
        return float(p[(ulong(slot) * nkv + h) * hd + d]) * s;
    }
    const int nb = hd >> 5;
    const int b = d >> 5;
    const int in_b = d & 31;
    device const uchar* blk = data + ((ulong(slot) * nkv + h) * nb + b) * 18;
    const float s = float(as_type<half>(*(device const ushort*)blk));
    const uchar q = blk[2 + (in_b & 15)];
    const int v = (in_b < 16) ? int(q & 15u) : int(q >> 4);
    return float(v - 8) * s;
}

inline void v2_kv_write_vec(device uchar* data, device ushort* sc,
                            int slot, int nkv, int h, int hd, int kv_fmt,
                            thread const float* in, uint lane) {
    const ulong base = (ulong(slot) * nkv + h) * hd;
    if (kv_fmt == 0) {
        device half* p = (device half*)data + base;
        for (int d = int(lane); d < hd; d += 32) p[d] = half(in[d]);
        return;
    }
    if (kv_fmt == 1) {
        float am = 0.0f;
        for (int d = int(lane); d < hd; d += 32) am = max(am, fabs(in[d]));
        am = simd_max(am);
        const float s = am / 127.0f;
        const float inv = (s > 0.0f) ? (1.0f / s) : 0.0f;
        if (lane == 0) sc[ulong(slot) * nkv + h] = as_type<ushort>(half(s));
        device char* p = (device char*)data + base;
        for (int d = int(lane); d < hd; d += 32) {
            p[d] = char(clamp(int(rint(in[d] * inv)), -127, 127));
        }
        return;
    }
    const int nb = hd >> 5;
    device uchar* p = data + (ulong(slot) * nkv + h) * nb * 18;
    for (int b = 0; b < nb; ++b) {
        const float v = in[b * 32 + int(lane)];
        const float am = simd_max(fabs(v));
        const float s = am / 7.0f;
        const float inv = (s > 0.0f) ? (1.0f / s) : 0.0f;
        const int q = clamp(int(rint(v * inv)) + 8, 0, 15);
        const int q_hi = simd_shuffle_down(q, 16);
        device uchar* blk = p + b * 18;
        if (lane == 0) *(device ushort*)blk = as_type<ushort>(half(s));
        if (lane < 16) blk[2 + lane] = uchar(q | (q_hi << 4));
    }
}

// ---- Elementwise / Norms / Embedding / Argmax ----

kernel void v2_embed_f16(device const half* W [[buffer(0)]],
                         device const int* ids [[buffer(1)]],
                         device float* out [[buffer(2)]],
                         constant int& D [[buffer(3)]],
                         uint2 gid [[threadgroup_position_in_grid]],
                         uint tid [[thread_index_in_threadgroup]]) {
    const int tok = int(gid.x);
    const int id = ids[tok];
    device const half* src = W + ulong(id) * D;
    device float* dst = out + ulong(tok) * D;
    for (int i = int(tid); i < D; i += 256) dst[i] = float(src[i]);
}

kernel void v2_embed_s8k(device const uchar* W [[buffer(0)]],
                         device const int* ids [[buffer(1)]],
                         device float* out [[buffer(2)]],
                         constant int& D [[buffer(3)]],
                         uint2 gid [[threadgroup_position_in_grid]],
                         uint tid [[thread_index_in_threadgroup]]) {
    const int tok = int(gid.x);
    const int id = ids[tok];
    const int nsb = D >> 8;
    device const uchar* row = W + ulong(id) * nsb * 262;
    device float* dst = out + ulong(tok) * D;
    for (int i = int(tid); i < D; i += 256) {
        const int sb = i >> 8;
        const int in_sb = i & 255;
        const int g = in_sb >> 6;
        device const uchar* blk = row + sb * 262;
        const float eff = sk_eff(blk, g);
        dst[i] = float(char(blk[6 + in_sb])) * eff;
    }
}

kernel void v2_rmsnorm(device const float* x [[buffer(0)]],
                       device const float* w [[buffer(1)]],
                       device float* out [[buffer(2)]],
                       constant int& D [[buffer(3)]],
                       constant float& eps [[buffer(4)]],
                       uint gid [[threadgroup_position_in_grid]],
                       uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float red[8];
    device const float* xp = x + ulong(gid) * D;
    device float* op = out + ulong(gid) * D;
    float ss = 0.0f;
    for (int i = int(tid); i < D; i += 256) ss = fma(xp[i], xp[i], ss);
    ss = simd_sum(ss);
    if ((tid & 31) == 0) red[tid >> 5] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        float tot = 0.0f;
        for (int i = 0; i < 8; ++i) tot += red[i];
        red[0] = rsqrt(tot / float(D) + eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv = red[0];
    for (int i = int(tid); i < D; i += 256) op[i] = xp[i] * inv * w[i];
}

kernel void v2_rmsnorm_noweight(device float* x [[buffer(0)]],
                                constant int& D [[buffer(1)]],
                                constant float& eps [[buffer(2)]],
                                uint gid [[threadgroup_position_in_grid]],
                                uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float red[8];
    device float* xp = x + ulong(gid) * D;
    float ss = 0.0f;
    for (int i = int(tid); i < D; i += 256) ss = fma(xp[i], xp[i], ss);
    ss = simd_sum(ss);
    if ((tid & 31) == 0) red[tid >> 5] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        float tot = 0.0f;
        for (int i = 0; i < 8; ++i) tot += red[i];
        red[0] = rsqrt(tot / float(D) + eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv = red[0];
    for (int i = int(tid); i < D; i += 256) xp[i] *= inv;
}

kernel void v2_scale_f32(device float* x [[buffer(0)]],
                         constant int& n [[buffer(1)]],
                         constant float& s [[buffer(2)]],
                         uint i [[thread_position_in_grid]]) {
    if (int(i) < n) x[i] *= s;
}

kernel void v2_add_bias_f32(device float* y [[buffer(0)]],
                            device const float* b [[buffer(1)]],
                            constant int& N [[buffer(2)]],
                            constant int& C [[buffer(3)]],
                            uint i [[thread_position_in_grid]]) {
    if (int(i) < N * C) y[i] += b[int(i) % C];
}

kernel void v2_add_f32(device float* dst [[buffer(0)]],
                       device const float* src [[buffer(1)]],
                       constant int& n [[buffer(2)]],
                       uint i [[thread_position_in_grid]]) {
    if (int(i) < n) dst[i] += src[i];
}

kernel void v2_act_mul_f32(device const float* g [[buffer(0)]],
                           device const float* u [[buffer(1)]],
                           device float* out [[buffer(2)]],
                           constant int& n [[buffer(3)]],
                           constant int& act_type [[buffer(4)]],
                           uint i [[thread_position_in_grid]]) {
    if (int(i) >= n) return;
    const float gv = g[i];
    const float a = (act_type == 1)
        ? 0.5f * gv * (1.0f + tanh(0.7978845608f * (gv + 0.044715f * gv * gv * gv)))
        : (gv / (1.0f + exp(-gv)));
    out[i] = a * u[i];
}

kernel void v2_sigmoid_mul_inplace(device float* y [[buffer(0)]],
                                   device const float* gate [[buffer(1)]],
                                   constant int& n [[buffer(2)]],
                                   uint i [[thread_position_in_grid]]) {
    if (int(i) < n) y[i] *= 1.0f / (1.0f + exp(-gate[i]));
}

kernel void v2_scale_softcap_f32(device float* x [[buffer(0)]],
                                 constant int& n [[buffer(1)]],
                                 constant float& scale [[buffer(2)]],
                                 constant float& cap [[buffer(3)]],
                                 uint i [[thread_position_in_grid]]) {
    if (int(i) >= n) return;
    float v = x[i] * scale;
    if (cap > 0.0f) v = cap * tanh(v / cap);
    x[i] = v;
}

kernel void v2_argmax_f32(device const float* x [[buffer(0)]],
                          device int* out_idx [[buffer(1)]],
                          constant int& n [[buffer(2)]],
                          uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float bv[256];
    threadgroup int   bi[256];
    float best_v = -INFINITY;
    int best_i = 0;
    for (int i = int(tid); i < n; i += 256) {
        if (x[i] > best_v) { best_v = x[i]; best_i = i; }
    }
    bv[tid] = best_v; bi[tid] = best_i;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = 128; s > 0; s >>= 1) {
        if (tid < s) {
            if (bv[tid + s] > bv[tid] || (bv[tid + s] == bv[tid] && bi[tid + s] < bi[tid])) {
                bv[tid] = bv[tid + s]; bi[tid] = bi[tid + s];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid == 0) out_idx[0] = bi[0];
}

// ---- Block-256 RHT (forward/inverse) ----

kernel void v2_rht_b256_f32(device const float* x [[buffer(0)]],
                            device const char* signs [[buffer(1)]],
                            device float* y [[buffer(2)]],
                            constant int& dim [[buffer(3)]],
                            constant int& inv [[buffer(4)]],
                            uint2 gid [[threadgroup_position_in_grid]],
                            uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float sh[256];
    const int off = int(gid.x) * 256;
    const ulong base = ulong(gid.y) * dim + ulong(off);
    const float v = x[base + tid];
    sh[tid] = inv ? v : (v * float(signs[off + tid]));
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int step = 1; step < 256; step <<= 1) {
        const int partner = int(tid) ^ step;
        const float a = sh[tid];
        const float b = sh[partner];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        sh[tid] = (int(tid) < partner) ? (a + b) : (b - a);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    constexpr float kInvSqrt256 = 0.0625f;
    float o = sh[tid] * kInvSqrt256;
    if (inv) o *= float(signs[off + tid]);
    y[base + tid] = o;
}

// ---- F16 / F32 linear ----

kernel void v2_f16_linear(device const half* W [[buffer(0)]],
                          device const float* x [[buffer(1)]],
                          device float* out [[buffer(2)]],
                          constant int& rows [[buffer(3)]],
                          constant int& K [[buffer(4)]],
                          constant int& N [[buffer(5)]],
                          uint2 gid [[threadgroup_position_in_grid]],
                          uint sgid [[simdgroup_index_in_threadgroup]],
                          uint lane [[thread_index_in_simdgroup]]) {
    const int row = int(gid.x) * 4 + int(sgid);
    const int tok = int(gid.y);
    if (row >= rows || tok >= N) return;
    device const half* wp = W + ulong(row) * K;
    device const float* xp = x + ulong(tok) * K;
    float acc = 0.0f;
    for (int k = int(lane); k < K; k += 32) acc = fma(float(wp[k]), xp[k], acc);
    acc = simd_sum(acc);
    if (lane == 0) out[ulong(tok) * rows + row] = acc;
}

kernel void v2_f32_linear(device const float* W [[buffer(0)]],
                          device const float* x [[buffer(1)]],
                          device float* out [[buffer(2)]],
                          constant int& rows [[buffer(3)]],
                          constant int& K [[buffer(4)]],
                          constant int& N [[buffer(5)]],
                          uint2 gid [[threadgroup_position_in_grid]],
                          uint sgid [[simdgroup_index_in_threadgroup]],
                          uint lane [[thread_index_in_simdgroup]]) {
    const int row = int(gid.x) * 4 + int(sgid);
    const int tok = int(gid.y);
    if (row >= rows || tok >= N) return;
    device const float* wp = W + ulong(row) * K;
    device const float* xp = x + ulong(tok) * K;
    float acc = 0.0f;
    for (int k = int(lane); k < K; k += 32) acc = fma(wp[k], xp[k], acc);
    acc = simd_sum(acc);
    if (lane == 0) out[ulong(tok) * rows + row] = acc;
}

// ---- Tiled 32x32 simdgroup_float8x8 prefill GEMM reusing sk_load8<CODE> ----

template <int CODE>
kernel void v2_sk_gemm_f32(device const uchar* W [[buffer(0)]],
                           device const float* x [[buffer(1)]],
                           device float* out [[buffer(2)]],
                           constant int& rows [[buffer(3)]],
                           constant int& K [[buffer(4)]],
                           constant int& N [[buffer(5)]],
                           constant int& out_stride [[buffer(6)]],
                           constant int& accumulate [[buffer(7)]],
                           uint2 gid [[threadgroup_position_in_grid]],
                           uint tid [[thread_index_in_threadgroup]],
                           uint sgid [[simdgroup_index_in_threadgroup]]) {
    threadgroup float sa[32][68];
    threadgroup float sb[32][68];
    const int r_base = int(gid.x) * 32;
    const int t_base = int(gid.y) * 32;
    const int nsb = K >> 8;
    constexpr int SBB = sk_sb_bytes(CODE);
    const int wm = int(sgid >> 1);
    const int wn = int(sgid & 1);

    simdgroup_float8x8 acc[2][2];
    for (int mi = 0; mi < 2; ++mi)
        for (int ni = 0; ni < 2; ++ni)
            acc[mi][ni] = simdgroup_float8x8(0.0f);

    for (int sb_i = 0; sb_i < nsb; ++sb_i) {
        for (int g = 0; g < 4; ++g) {
            const int rl = int(tid >> 2);
            const int ql = int(tid & 3);
            const int gr = r_base + rl;
            if (gr < rows) {
                device const uchar* blk = W + ulong(gr) * nsb * SBB + ulong(sb_i * SBB);
                const float eff = sk_eff(blk, g);
                for (int sub = 0; sub < 2; ++sub) {
                    const int idx0 = g * 64 + (ql * 2 + sub) * 8;
                    float q[8];
                    sk_load8<CODE>(blk + 6, idx0, q);
                    const int c0 = (ql * 2 + sub) * 8;
                    for (int j = 0; j < 8; ++j) sa[rl][c0 + j] = q[j] * eff;
                }
            } else {
                const int c0 = ql * 16;
                for (int j = 0; j < 16; ++j) sa[rl][c0 + j] = 0.0f;
            }
            const int gt = t_base + rl;
            const int c0 = ql * 16;
            if (gt < N) {
                device const float* xr = x + ulong(gt) * K + sb_i * 256 + g * 64 + c0;
                for (int j = 0; j < 16; ++j) sb[rl][c0 + j] = xr[j];
            } else {
                for (int j = 0; j < 16; ++j) sb[rl][c0 + j] = 0.0f;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            for (int kk = 0; kk < 64; kk += 8) {
                simdgroup_float8x8 ma[2], mb[2];
                for (int mi = 0; mi < 2; ++mi)
                    simdgroup_load(ma[mi], &sa[wm * 16 + mi * 8][kk], 68);
                for (int ni = 0; ni < 2; ++ni)
                    simdgroup_load(mb[ni], &sb[wn * 16 + ni * 8][kk], 68, 0, true);
                for (int mi = 0; mi < 2; ++mi)
                    for (int ni = 0; ni < 2; ++ni)
                        simdgroup_multiply_accumulate(acc[mi][ni], ma[mi], mb[ni], acc[mi][ni]);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
    threadgroup float* sc = &sa[0][0];
    for (int mi = 0; mi < 2; ++mi)
        for (int ni = 0; ni < 2; ++ni)
            simdgroup_store(acc[mi][ni], sc + (wm * 16 + mi * 8) * 32 + (wn * 16 + ni * 8), 32);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int i = int(tid); i < 1024; i += 128) {
        const int rl = i >> 5;
        const int cl = i & 31;
        const int gr = r_base + rl;
        const int gt = t_base + cl;
        if (gr < rows && gt < N) {
            device float* o = out + ulong(gt) * out_stride + gr;
            *o = accumulate ? (*o + sc[i]) : sc[i];
        }
    }
}

#define V2_GEMM_INST(C) template [[host_name("v2_sk_gemm_" #C)]] kernel void v2_sk_gemm_f32<C>(device const uchar*, device const float*, device float*, constant int&, constant int&, constant int&, constant int&, constant int&, uint2, uint, uint);
V2_GEMM_INST(4)
V2_GEMM_INST(8)
V2_GEMM_INST(11)
V2_GEMM_INST(12)
V2_GEMM_INST(13)

// ---- GQA QK-Norm + RoPE + KV Cache Write & Attention ----

struct V2AttnParams {
    int   kv_cap;
    int   n;
    int   nh;
    int   nkv;
    int   hd;
    int   rope_dim;
    float rms_eps;
    float attn_scale;
    float softcap;
    int   sw;
    int   kv_fmt;
    int   do_qk_norm;
    int   do_rope;
    V2RopeArgs rp;
};

kernel void v2_qk_norm_rope_kv_write(device float* q [[buffer(0)]],
                                     device float* k [[buffer(1)]],
                                     device const float* v [[buffer(2)]],
                                     device const float* q_norm [[buffer(3)]],
                                     device const float* k_norm [[buffer(4)]],
                                     device uchar* k_cache [[buffer(5)]],
                                     device uchar* v_cache [[buffer(6)]],
                                     device ushort* k_scale [[buffer(7)]],
                                     device ushort* v_scale [[buffer(8)]],
                                     device const int* d_pos [[buffer(9)]],
                                     constant V2AttnParams& ap [[buffer(10)]],
                                     uint2 gid [[threadgroup_position_in_grid]],
                                     uint lane [[thread_index_in_simdgroup]]) {
    const int tok = int(gid.x);
    const int kind = int(gid.y);
    const int pos = d_pos[0] + tok;
    const int slot = (ap.kv_cap > 0) ? (pos % ap.kv_cap) : pos;

    if (kind < ap.nh) {
        const int h = kind;
        device float* qp = q + (ulong(tok) * ap.nh + h) * ap.hd;
        if (ap.do_qk_norm) {
            float ss = 0.0f;
            for (int d = int(lane); d < ap.hd; d += 32) ss = fma(qp[d], qp[d], ss);
            const float inv = rsqrt(simd_sum(ss) / float(ap.hd) + ap.rms_eps);
            for (int d = int(lane); d < ap.hd; d += 32) qp[d] = qp[d] * inv * q_norm[d];
        }
        if (ap.do_rope) {
            const int half_r = ap.rope_dim >> 1;
            for (int i = int(lane); i < half_r; i += 32) {
                const float ang = float(pos) * v2_rope_freq(i, ap.rope_dim, ap.rp);
                const float cs = cos(ang), sn = sin(ang);
                const float a = qp[i], b = qp[i + half_r];
                qp[i] = a * cs - b * sn;
                qp[i + half_r] = a * sn + b * cs;
            }
        }
    } else if (kind < ap.nh + ap.nkv) {
        const int h = kind - ap.nh;
        device float* kp = k + (ulong(tok) * ap.nkv + h) * ap.hd;
        float buf[256];
        for (int d = 0; d < ap.hd; ++d) buf[d] = kp[d];
        if (ap.do_qk_norm) {
            float ss = 0.0f;
            for (int d = int(lane); d < ap.hd; d += 32) ss = fma(buf[d], buf[d], ss);
            const float inv = rsqrt(simd_sum(ss) / float(ap.hd) + ap.rms_eps);
            for (int d = 0; d < ap.hd; ++d) buf[d] = buf[d] * inv * k_norm[d];
        }
        if (ap.do_rope) {
            const int half_r = ap.rope_dim >> 1;
            for (int i = 0; i < half_r; ++i) {
                const float ang = float(pos) * v2_rope_freq(i, ap.rope_dim, ap.rp);
                const float cs = cos(ang), sn = sin(ang);
                const float a = buf[i], b = buf[i + half_r];
                buf[i] = a * cs - b * sn;
                buf[i + half_r] = a * sn + b * cs;
            }
        }
        v2_kv_write_vec(k_cache, k_scale, slot, ap.nkv, h, ap.hd, ap.kv_fmt, buf, lane);
    } else {
        const int h = kind - ap.nh - ap.nkv;
        device const float* vp = v + (ulong(tok) * ap.nkv + h) * ap.hd;
        float buf[256];
        for (int d = 0; d < ap.hd; ++d) buf[d] = vp[d];
        v2_kv_write_vec(v_cache, v_scale, slot, ap.nkv, h, ap.hd, ap.kv_fmt, buf, lane);
    }
}

kernel void v2_gqa_attn(device const float* q [[buffer(0)]],
                        device const uchar* k_cache [[buffer(1)]],
                        device const uchar* v_cache [[buffer(2)]],
                        device const ushort* k_scale [[buffer(3)]],
                        device const ushort* v_scale [[buffer(4)]],
                        device float* out [[buffer(5)]],
                        device const int* d_pos [[buffer(6)]],
                        constant V2AttnParams& ap [[buffer(7)]],
                        uint2 gid [[threadgroup_position_in_grid]],
                        uint lane [[thread_index_in_simdgroup]]) {
    const int tok = int(gid.x);
    const int h = int(gid.y);
    const int kvh = h / (ap.nh / ap.nkv);
    const int pos = d_pos[0] + tok;
    const int start_p = (ap.sw > 0 && pos >= ap.sw) ? (pos - ap.sw + 1) : 0;
    device const float* qp = q + (ulong(tok) * ap.nh + h) * ap.hd;

    float o[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    float m = -INFINITY, l = 0.0f;
    for (int p = start_p; p <= pos; ++p) {
        const int slot = (ap.kv_cap > 0) ? (p % ap.kv_cap) : p;
        float dot = 0.0f;
        for (int d = int(lane); d < ap.hd; d += 32) {
            dot = fma(qp[d], v2_kv_read(k_cache, k_scale, slot, ap.nkv, kvh, ap.hd, d, ap.kv_fmt), dot);
        }
        float score = simd_sum(dot) * ap.attn_scale;
        if (ap.softcap > 0.0f) score = ap.softcap * tanh(score / ap.softcap);
        const float m_new = max(m, score);
        const float alpha = exp(m - m_new);
        const float beta = exp(score - m_new);
        l = l * alpha + beta;
        for (int j = 0; j < 8; ++j) {
            const int d = j * 32 + int(lane);
            if (d < ap.hd) {
                o[j] = o[j] * alpha + beta * v2_kv_read(v_cache, v_scale, slot, ap.nkv, kvh, ap.hd, d, ap.kv_fmt);
            }
        }
        m = m_new;
    }
    const float inv_l = (l > 0.0f) ? (1.0f / l) : 0.0f;
    device float* op = out + (ulong(tok) * ap.nh + h) * ap.hd;
    for (int j = 0; j < 8; ++j) {
        const int d = j * 32 + int(lane);
        if (d < ap.hd) op[d] = o[j] * inv_l;
    }
}

// ---- DeepSeek MLA absorbed latent attention ----

struct V2MlaParams {
    int   n;
    int   nh;
    int   R;
    int   P;
    int   nope;
    int   v_dim;
    float rms_eps;
    float mla_scale;
    int   kv_fmt;
    V2RopeArgs rp;
};

inline void v2_mla_write_seg(device uchar* cache, device ushort* sc, int kv_fmt,
                           int pos, int seg, int D_tot, int seg_off, int seg_len,
                           threadgroup const float* vec, uint lane) {
    if (kv_fmt == 0) {
        device half* dst = (device half*)cache + ulong(pos) * D_tot + seg_off;
        for (int i = int(lane); i < seg_len; i += 32) dst[i] = half(vec[i]);
    } else if (kv_fmt == 1) {
        float am = 0.0f;
        for (int i = int(lane); i < seg_len; i += 32) am = max(am, fabs(vec[i]));
        am = simd_max(am);
        const float s = am / 127.0f;
        const float inv = (s > 0.0f) ? (1.0f / s) : 0.0f;
        if (lane == 0) sc[ulong(pos) * 2 + seg] = as_type<ushort>(half(s));
        device char* dst = (device char*)cache + ulong(pos) * D_tot + seg_off;
        for (int i = int(lane); i < seg_len; i += 32) {
            dst[i] = char(clamp(int(rint(vec[i] * inv)), -127, 127));
        }
    } else {
        const int nblk = seg_len >> 5;
        const int blk_off = seg_off >> 5;
        const int tot_blk = D_tot >> 5;
        device uchar* base = cache + ulong(pos) * tot_blk * 18 + blk_off * 18;
        for (int b = 0; b < nblk; ++b) {
            const float v = vec[b * 32 + int(lane)];
            const float am = simd_max(fabs(v));
            const float s = am / 7.0f;
            const float inv = (s > 0.0f) ? (1.0f / s) : 0.0f;
            const int q = clamp(int(rint(v * inv)) + 8, 0, 15);
            const int q_hi = simd_shuffle_down(q, 16);
            device uchar* bp = base + b * 18;
            if (lane == 0) *(device ushort*)bp = as_type<ushort>(half(s));
            if (lane < 16) bp[2 + lane] = uchar(q | (q_hi << 4));
        }
    }
}

inline float v2_mla_read_elem(device const uchar* cache, device const ushort* sc,
                              int kv_fmt, int pos, int D_tot, int R, int idx) {
    if (kv_fmt == 0) {
        return float(((device const half*)cache)[ulong(pos) * D_tot + idx]);
    }
    if (kv_fmt == 1) {
        const int seg = (idx < R) ? 0 : 1;
        const float s = float(as_type<half>(sc[ulong(pos) * 2 + seg]));
        return float(((device const char*)cache)[ulong(pos) * D_tot + idx]) * s;
    }
    const int tot_blk = D_tot >> 5;
    const int b = idx >> 5;
    const int j = idx & 31;
    device const uchar* bp = cache + (ulong(pos) * tot_blk + b) * 18;
    const float s = float(as_type<half>(*(device const ushort*)bp));
    const uchar byte = bp[2 + (j & 15)];
    const int q = (j < 16) ? int(byte & 15u) : int(byte >> 4);
    return float(q - 8) * s;
}

kernel void v2_mla_prep_write(device float* q [[buffer(0)]],
                              device const float* kv_a [[buffer(1)]],
                              device const float* kv_a_norm [[buffer(2)]],
                              device uchar* lat_cache [[buffer(3)]],
                              device ushort* lat_scale [[buffer(4)]],
                              device const int* d_pos [[buffer(5)]],
                              constant V2MlaParams& mp [[buffer(6)]],
                              uint2 gid [[threadgroup_position_in_grid]],
                              uint lane [[thread_index_in_simdgroup]]) {
    const int tok = int(gid.x);
    const int kind = int(gid.y);
    const int pos = d_pos[0] + tok;
    const int half_p = mp.P >> 1;
    if (kind < mp.nh) {
        // Interleaved (NORM) RoPE on q_pe (matches v2_engine.cu)
        device float* qr = q + (ulong(tok) * mp.nh + kind) * (mp.nope + mp.P) + mp.nope;
        for (int i = int(lane); i < half_p; i += 32) {
            const float ang = float(pos) * v2_rope_freq(i, mp.P, mp.rp);
            const float cs = cos(ang), sn = sin(ang);
            const float x0 = qr[2 * i], x1 = qr[2 * i + 1];
            qr[2 * i]     = x0 * cs - x1 * sn;
            qr[2 * i + 1] = x1 * cs + x0 * sn;
        }
    } else {
        device const float* src = kv_a + ulong(tok) * (mp.R + mp.P);
        const int stride = mp.R + mp.P;
        threadgroup float c_buf[1024];
        threadgroup float p_buf[256];
        float ss = 0.0f;
        for (int i = int(lane); i < mp.R; i += 32) {
            const float v = src[i];
            c_buf[i] = v;
            ss = fma(v, v, ss);
        }
        const float inv = rsqrt(simd_sum(ss) / float(mp.R) + mp.rms_eps);
        for (int i = int(lane); i < mp.R; i += 32) c_buf[i] = c_buf[i] * inv * kv_a_norm[i];
        // Interleaved (NORM) RoPE on k_pe (matches v2_engine.cu)
        for (int i = int(lane); i < half_p; i += 32) {
            const float ang = float(pos) * v2_rope_freq(i, mp.P, mp.rp);
            const float cs = cos(ang), sn = sin(ang);
            const float x0 = src[mp.R + 2 * i], x1 = src[mp.R + 2 * i + 1];
            p_buf[2 * i]     = x0 * cs - x1 * sn;
            p_buf[2 * i + 1] = x1 * cs + x0 * sn;
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        v2_mla_write_seg(lat_cache, lat_scale, mp.kv_fmt, pos, 0, stride, 0, mp.R, c_buf, lane);
        v2_mla_write_seg(lat_cache, lat_scale, mp.kv_fmt, pos, 1, stride, mp.R, mp.P, p_buf, lane);
    }
}

kernel void v2_mla_q_absorb(device const float* q [[buffer(0)]],
                            device const half* w_kb [[buffer(1)]],
                            device float* q_abs [[buffer(2)]],
                            constant V2MlaParams& mp [[buffer(3)]],
                            uint2 gid [[threadgroup_position_in_grid]],
                            uint lane [[thread_index_in_simdgroup]]) {
    const int th = int(gid.x);
    const int r = int(gid.y);
    const int h = th % mp.nh;
    device const float* qp = q + ulong(th) * (mp.nope + mp.P);
    device const half* kp = w_kb + (ulong(h) * mp.R + r) * mp.nope;
    float acc = 0.0f;
    for (int d = int(lane); d < mp.nope; d += 32) acc = fma(qp[d], float(kp[d]), acc);
    acc = simd_sum(acc);
    if (lane == 0) q_abs[ulong(th) * mp.R + r] = acc;
}

kernel void v2_mla_attend(device const float* q_abs [[buffer(0)]],
                          device const float* q [[buffer(1)]],
                          device const uchar* lat_cache [[buffer(2)]],
                          device const ushort* lat_scale [[buffer(3)]],
                          device float* o_lat [[buffer(4)]],
                          device const int* d_pos [[buffer(5)]],
                          constant V2MlaParams& mp [[buffer(6)]],
                          uint gid [[threadgroup_position_in_grid]],
                          uint lane [[thread_index_in_simdgroup]]) {
    const int th = int(gid);
    const int tok = th / mp.nh;
    const int pos = d_pos[0] + tok;
    const int stride = mp.R + mp.P;
    device const float* qap = q_abs + ulong(th) * mp.R;
    device const float* qrp = q + ulong(th) * (mp.nope + mp.P) + mp.nope;
    device float* op = o_lat + ulong(th) * mp.R;
    for (int r = int(lane); r < mp.R; r += 32) op[r] = 0.0f;
    float m = -INFINITY, l = 0.0f;
    for (int p = 0; p <= pos; ++p) {
        float dot = 0.0f;
        for (int r = int(lane); r < mp.R; r += 32)
            dot = fma(qap[r], v2_mla_read_elem(lat_cache, lat_scale, mp.kv_fmt, p, stride, mp.R, r), dot);
        for (int i = int(lane); i < mp.P; i += 32)
            dot = fma(qrp[i], v2_mla_read_elem(lat_cache, lat_scale, mp.kv_fmt, p, stride, mp.R, mp.R + i), dot);
        const float score = simd_sum(dot) * mp.mla_scale;
        const float m_new = max(m, score);
        const float alpha = (l > 0.0f) ? exp(m - m_new) : 0.0f;
        const float beta = exp(score - m_new);
        l = l * alpha + beta;
        for (int r = int(lane); r < mp.R; r += 32)
            op[r] = op[r] * alpha + beta * v2_mla_read_elem(lat_cache, lat_scale, mp.kv_fmt, p, stride, mp.R, r);
        m = m_new;
    }
    const float inv_l = (l > 0.0f) ? (1.0f / l) : 0.0f;
    for (int r = int(lane); r < mp.R; r += 32) op[r] *= inv_l;
}

kernel void v2_mla_v_decompress(device const float* o_lat [[buffer(0)]],
                                device const half* w_vb [[buffer(1)]],
                                device float* out [[buffer(2)]],
                                constant V2MlaParams& mp [[buffer(3)]],
                                uint2 gid [[threadgroup_position_in_grid]],
                                uint lane [[thread_index_in_simdgroup]]) {
    const int th = int(gid.x);
    const int v = int(gid.y);
    const int h = th % mp.nh;
    device const float* ol = o_lat + ulong(th) * mp.R;
    device const half* vp = w_vb + (ulong(h) * mp.v_dim + v) * mp.R;
    float acc = 0.0f;
    for (int r = int(lane); r < mp.R; r += 32) acc = fma(ol[r], float(vp[r]), acc);
    acc = simd_sum(acc);
    if (lane == 0) out[ulong(th) * mp.v_dim + v] = acc;
}

// ---- MoE routing ----

kernel void v2_moe_topk_route(device const float* logits [[buffer(0)]],
                              device const float* bias [[buffer(1)]],
                              device int* topk_ids [[buffer(2)]],
                              device float* topk_wts [[buffer(3)]],
                              constant int& n_exp [[buffer(4)]],
                              constant int& top_k [[buffer(5)]],
                              constant int& has_bias [[buffer(6)]],
                              constant int& norm_prob [[buffer(7)]],
                              constant float& routed_scale [[buffer(8)]],
                              constant int& router_type [[buffer(9)]],
                              constant int& n_group [[buffer(10)]],
                              constant int& topk_group [[buffer(11)]],
                              uint gid [[threadgroup_position_in_grid]],
                              uint tid [[thread_index_in_threadgroup]]) {
    if (tid != 0 || n_exp <= 0 || n_exp > 512) return;
    device const float* lg = logits + ulong(gid) * n_exp;
    float probs[512];
    float sel[512];
    if (router_type == 1) {
        // sigmoid_bias
        for (int e = 0; e < n_exp; ++e) {
            const float p = 1.0f / (1.0f + exp(-lg[e]));
            probs[e] = p;
            sel[e] = has_bias ? (p + bias[e]) : p;
        }
    } else {
        // Numerically stable max-shifted softmax (prevents exp overflow / NaN)
        float mx = -INFINITY;
        for (int e = 0; e < n_exp; ++e) mx = max(mx, lg[e]);
        float sum = 0.0f;
        for (int e = 0; e < n_exp; ++e) {
            const float ex = exp(lg[e] - mx);
            probs[e] = ex;
            sum += ex;
        }
        const float inv_s = (sum > 0.0f) ? (1.0f / sum) : 0.0f;
        for (int e = 0; e < n_exp; ++e) {
            const float p = probs[e] * inv_s;
            probs[e] = p;
            sel[e] = has_bias ? (p + bias[e]) : p;
        }
    }
    if (n_group > 1 && topk_group > 0 && topk_group < n_group && n_group <= 64 && (n_exp % n_group) == 0) {
        const int epg = n_exp / n_group;
        float gs[64];
        for (int g = 0; g < n_group; ++g) {
            float t1 = -INFINITY, t2 = -INFINITY;
            const int base = g * epg;
            for (int j = 0; j < epg; ++j) {
                const float v = sel[base + j];
                if (v > t1) { t2 = t1; t1 = v; }
                else if (v > t2) { t2 = v; }
            }
            gs[g] = (router_type == 1 && epg > 1) ? (t1 + t2) : t1;
        }
        ulong keep_mask = 0;
        for (int k = 0; k < topk_group; ++k) {
            float bv = -INFINITY;
            int bi = 0;
            for (int g = 0; g < n_group; ++g) {
                if ((keep_mask & (1ul << g)) == 0 && gs[g] > bv) { bv = gs[g]; bi = g; }
            }
            keep_mask |= (1ul << bi);
        }
        for (int g = 0; g < n_group; ++g) {
            if ((keep_mask & (1ul << g)) == 0) {
                const int base = g * epg;
                for (int j = 0; j < epg; ++j) sel[base + j] = -INFINITY;
            }
        }
    }
    float sum_w = 0.0f;
    for (int k = 0; k < top_k; ++k) {
        int best_e = 0;
        float best_s = -INFINITY;
        for (int e = 0; e < n_exp; ++e) {
            const float s = sel[e];
            if (s > best_s || (s == best_s && e < best_e)) { best_s = s; best_e = e; }
        }
        topk_ids[ulong(gid) * top_k + k] = best_e;
        const float w = probs[best_e];
        topk_wts[ulong(gid) * top_k + k] = w;
        sum_w += w;
        sel[best_e] = -INFINITY;
    }
    const float sc = (routed_scale > 0.0f) ? routed_scale : 1.0f;
    const float norm = norm_prob ? (1.0f / max(sum_w, 6.103515625e-5f)) : 1.0f;
    for (int k = 0; k < top_k; ++k) topk_wts[ulong(gid) * top_k + k] *= (norm * sc);
}
