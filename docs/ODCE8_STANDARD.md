# OctaQuanta (`ODCE8`) — Cross-Vendor Strata Standard

> [!NOTE]
> **AMD CDNA, RDNA1, RDNA2 & RDNA3/3.5 Support (`T-021`/`T-022`) — No Real Non-RDNA4 Benchmarks Yet:** Full codepath and multi-arch build support covers CDNA (`gfx906`/`gfx90a`/`gfx942`), RDNA1 (`gfx1010`), RDNA2 (`gfx1030`–`gfx1036`), RDNA3/3.5 (`gfx1100`–`gfx1103`, `gfx1151`), and RDNA4 (`gfx1200`/`gfx1201`) using the exact same `v5` `.strata` files. **Limitation:** no real non-RDNA4 hardware benchmarks have been measured yet — all published speed numbers were measured on **RX 9070 XT (`gfx1201`)**.

Canonical specification, backend support matrix, build instructions, runtime flags, and verification status for **`ODCE8`** (2-bit/3-bit E8 Voronoi lattice quantization + Kronecker RHT) across all 4 Strata GPU backends (**NVIDIA CUDA**, **AMD ROCm/HIP**, **Intel Arc SYCL**, **Apple Silicon Metal**) and **CPU offload** (**x86-64 AVX2 / AVX-512**, **ARM64 NEON / scalar**).

---

## 1. Binary & Math Specification (`.strata v1.1`)

| Field | `ODCE8_3B` (code **`9`**) | `ODCE8_2B` (code **`10`**) | `E8P12` (code **`11`**) | `QTIP-2.5` (code **`12`**) | `QTIP-3.0` (code **`13`**) | `S4_K` (code **`4`**) |
|---|---:|---:|---:|---:|---:|---:|
| Lattice / Codec | Nested `E8 / 8E8` | Nested `E8 / 4E8` | QuIP# `E8P12` (65,536 unique pts) | QTIP TCQ `K=5` (2.5 bpw) | QTIP TCQ `K=6` (3.0 bpw) | 4-bit RHT+GPTQ (`qwen4_v5_ultra`) |
| Effective bits/weight | `3.03125 bpw` (`3.1875` w/ hdr) | `2.03125 bpw` (`2.1875` w/ hdr) | `2.0 bpw` (`2.1875` w/ hdr) | `2.5 bpw` (`2.6875` w/ hdr) | `3.0 bpw` (`3.1875` w/ hdr) | `4.1875 bpw` w/ hdr |
| Superblock size (256 w) | **`102 B`** (`6 B` + `32 × 3 B`) | **`70 B`** (`6 B` + `32 × 2 B`) | **`70 B`** (`6 B` + `32 × 2 B`) | **`86 B`** (`6 B` + `80 B`) | **`102 B`** (`6 B` + `96 B`) | **`134 B`** (`6 B` + `128 B`) |
| Header layout | `fp16 D` + `4 × u8 u[0..3]` (per 64 w) | Same | Same | Same | Same | Same |
| Effective scale | `eff[g] = D × (u[g] / 255.0f)` | Same | Same | Same | Same | Same |
| Decode LUT | None (exact ALU) | Optional 512 KiB | **2 KiB LDS** (bit-31 parity) | **256 B `__constant__`** | **256 B `__constant__`** | None (exact ALU) |
| `code_signed(code)` | `true` | `true` | `true` | `true` | `true` | `true` |
| `S_xd` scaling | **None** | **None** | **None** | **None** | **None** | **None** |
| GGUF GGML Type ID | `44` (`QK=512, 194 B`) | `45` (`QK=512, 130 B`) | **`47`** (`QK=256, 70 B`) | **`48`** (`QK=256, 86 B`) | **`49`** (`QK=256, 102 B`) | **`50`** (`QK=256, 134 B`) |
| Required manifest tensors | `odce8.rht_signs.2048`, `.512` | Same | Same | Same | Same | Same |

### Execution Flow (Identical Across All Backends)
1. **Input rotation:** `x_r = RHT(x, signs_2048)` (`inv = 0`, normalized by `1 / sqrt(2048)`).
2. **Gate + Up:** `gu = W_gu @ x_r` (per-expert codes `9..13`, no `S_xd`).
3. **Activation + re-rotation:** `a = RHT(SiLU(RHT_inv(gate, signs_512)) * RHT_inv(up, signs_512), signs_512)`.
4. **Down:** `y_e = W_dn @ a` (per-expert codes `9..13`).
5. **Output un-rotation + combine:** `y = sum_k w_k * RHT_inv(y_e, signs_2048) + sigmoid(sg) * y_shared`.

### Standard Companion Formats
- **Bit-exact 5-bit hot-expert VRAM cache (`STRATA_ODCE8_HOT_BITS=5`, default):** Packs `ODCE8_3B` (`[-16..+14]`) with **bias `+16`** (`[0..30] ⊂ [0..31]`) into **`160 B / 256 weights`** (`1.875 MiB/expert` vs `3.00 MiB/expert` for `int8`). Verified **`0.000000e+00`** max abs diff (`Test H`, including `-16` boundary payload `04 00 00`).
- **External `STRP v1` profile (`terminal/data/qwen4_strp_ranks.bin`):** Ranks hot experts per layer for VRAM placement and hot-cache pre-decoding.
- **`Q4-MALL` MTP draft head (`--mtp <path> --spec 2` with `STRATA_Q4_MTP_BITS=4 STRATA_Q4_MTP_HEAD_Q4=1`):** Compresses MTP draft weights from `203.4 MiB` (`fp32`) to **`28.7 MiB`**, fitting inside L3/Infinity Cache. **`S-005`:** Routes `Q4_G64` MTP draft head through `repack_s8p_to_q4g64` + `gpu::gemv_q4g64` even when `STRATA_Q4_PACK_S8=1` or `STRATA_Q4_TIERED_HEAD>0` (`34.0 MiB` for 32k shortlist, `257.7 MiB` for full 248k).
- **Tiered `lm_head` (`STRATA_Q4_TIERED_HEAD=<K>`, `S-004`):** 3-slice contiguous `lm_head`: `INT8` hot `[0..K-1]`, `Q4_G64` (`__dp4a` + zero-borrow SWAR unpack) cold `[K..V-513]`, `INT8` special tail `[V-512..V-1]` (covers all 33 Qwen4 special tokens `248044..248076`). Cuts `lm_head` VRAM/BW `515.3 → 292.2 MiB` (`-43.3%`), 100% HIP-graph capturable.
- **Wide 16-bit QTIP loads & E8P12 LDS bit-31 parity (`S-003`):** Moves `E8P12` (code `11`) 2 KiB LUT to LDS with bit-31 parity (`PF32 1.619 → 1.223 ms`, `1.32×` faster); keeps `QTIP` (codes `12/13`) `256 B` LUT in `__constant__` with wide aligned 16-bit window loads (`+9.0%` decode, `+3.0%` prefill on RDNA4).
- **1-GPU `gdn_s4` trunk compaction (`STRATA_Q4_TRUNK_COMPACT=gdn_s4`):** Opt-in load-time compaction keeping `hyper_connection` and `shared_expert` in `S8_K` while shrinking GDN trunk projections to fit all `10,240/10,240` full-3-bit experts on a single 16 GB GPU (`16/16`, `0 loops`).

- **Dual-GPU Expert-Parallel MoE (`--ep-gpu2`, `T-022`):** Splits routed MoE experts `[0, split_e)` / `[split_e, n_exp)` across two GPUs with direct zero-host-sync P2P on Linux ROCm/CUDA & Windows NVIDIA CUDA, and WDDM-safe async pinned handoff on Windows ROCm (`Test N ep_split_merge max_abs_diff = 8.94e-08`). On Windows ROCm WDDM without P2P, prefer `--gpu2 1` layer-pipeline (`68–70 t/s` plain, `100.7–115.0 t/s` MTP vs. `21–24 t/s` host-staged EP).

### Quantization Algorithm Upgrades (`OctaQuanta` Tier 1 & Tier 2)
All Tier 2 (`v5`) `.strata v1.1` models are produced by `OctaQuanta` (`build_qwen4_strata_v2.py`) with:
- **Exact Voronoi boundary projection + Panel-64 multi-pass LDL-CD (`cd_sweeps=2`):** Replaces the `0.90×` shrink/zero fallback (`T-003`).
- **Per-64 Hessian-weighted optimal scales + 2-pass Gauss-Seidel refit:** Uses `.strata v1.1` `fp16 D + 4× u8` sub-scales with zero extra bytes (`T-004`).
- **Diverse train-only closed-loop calibration (`T-005`):** Propagates quantized activations layer-to-layer so downstream routers adapt.
- **Global Dyer-Zemel MCKP sensitivity knapsack (`T-006`):** Allocates `E8P12` vs `QTIP-3.0` separately for `gate/up` and `down` projections across all 40 layers (`qwen4_v5_mix_e8p12_qtip30`).
- **Gaussian-matched codecs (`T-008`, `T-009`):** `E8P12` (`code 11`, `65,536/65,536` unique points, replacing degenerate `S2_E8P` `13,185` pts) and `QTIP-2.5/3.0` (`code 12/13`, `S=256` trellis + `256 B` Gaussian LUT).
- **Export & stability fixes (`T-015`, `T-017`):** `(device.type, index)` device cache isolation in Python packers, `use_gptq=False` identity-Hessian fast path, and per-`buft` `odce8_rht_signs_by_buft` in `octaquanta-llama.cpp`.

---

## 2. 4-Vendor + CPU Support & Verification Matrix

| Platform / Vendor | Backend Path | Architectures | Codes `9/10` | Codes `11/12/13` | `RHT` + `odce8_moe_act` | Status on This Host |
|---|---|---|:---:|:---:|:---:|---|
| **AMD ROCm/HIP** | `engine/src/q4lite/` (`Q4LITE_HIP=ON`) | `gfx906`..`gfx1201` (CDNA, RDNA1/2/3/3.5/4) | ✅ | ✅ (S-003 LDS/const + `S4_K`) | ✅ | **LIVE-VERIFIED** on RX 9070 XT (`gfx1201`, Tests A–U `ALL PASS`, `0.000000e+00` diff, `14/14` MTP parity, `ple_q4_0_dequant bit_mismatch=0`, `T-031` Dense WMMA `48.4 TFLOPS`, `T-032` host-emulated `cuda_imma+cv`, up to **`5,548 pp512` / `195.8 t/s` MTP / `175.3 t/s` @ 16K** 1× GPU; `3,140 pp512 / 186.1 t/s` Ultra 2× GPU) |
| **x86-64 CPU (Offload)** | `q4_moe_cpu.cpp`, `q4_moe_cpu_avx2.cpp`, `q4_moe_cpu_rdna23_avx512.cpp` | Scalar, AVX2, AVX-512 | ✅ | ✅ | ✅ (`odce8_rht_cpu`) | **LIVE-VERIFIED** (`q4_specmoeoff_cpu_test` + `Test K` `0.000000e+00` decode parity) |
| **NVIDIA CUDA** | `engine/src/q4lite/` (`Q4LITE_HIP=OFF`) | `sm_60`..`sm_120a` (Pascal..Blackwell) | ✅ (`k_tc8`, `k_gemv`, `k_grouped`) | ✅ (INT8 IMMA `sm_75+` + `s8_dp4a`/`__popc`) | ✅ | **HOST-EMULATED PARITY VERIFIED & CI-WIRED** *(`STRATA_V2_CUDA_IMMA=0` to force `dp4a`; awaiting community hardware validation)* |
| **Intel Arc SYCL** | `engine/src/q4lite/sycl/port/` (`Q4LITE_SYCL=ON`) | `intel_gpu_bmg_g31/g21`, `lnl_m`, `ptl_h/u`, `pvc`, `spir64` | ✅ (SG32 + Xe2 XMX) | ✅ (`.strata v2` `q4_sy_v2.cpp`, USM `g_e8p12_dev`/`g_qtip_dev`) | ✅ (SYCL `local_accessor`) | **HOST-EMULATED PARITY VERIFIED & CI-WIRED** *(awaiting community hardware validation)* |
| **Apple Silicon Metal** | `engine/metal/` (`sk_codes.metal`, `q4m_moe.metal`, `q4m_mm.metal`, standalone `strata-v2-metal` / `v2_odce8.metal`) | M1–M5 (Apple GPU + Neural Accel.) | ✅ (pure-MSL exact E8) | ✅ (`E8P12_TAB`, `QTIP_LUT`, no `metal-cpp` required for `v2`) | ✅ (`q4m_odce8_rht`, `q4m_odce8_moe_act`) | **HOST-EMULATED PARITY VERIFIED & CI-WIRED** *(awaiting community hardware validation)* |
| **ARM64 CPU** | `q4_moe_cpu.cpp` | NEON / scalar | ✅ | ✅ | ✅ (`odce8_rht_cpu`) | **PORTABLE C++20** *(no ARM intrinsics required)* |

---

## 3. Build Commands

### AMD ROCm / HIP (Windows & Linux)
```bash
# Windows (from a VS2022 vcvars64.bat shell with <ROCM_ROOT> set to your ROCm SDK directory):
cmake -S engine/src/q4lite -B build-q4lite-hip -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_C_COMPILER="<ROCM_ROOT>/lib/llvm/bin/clang.exe" \
  -DCMAKE_CXX_COMPILER="<ROCM_ROOT>/lib/llvm/bin/clang++.exe" \
  -DCMAKE_HIP_COMPILER="<ROCM_ROOT>/lib/llvm/bin/clang++.exe" \
  -DCMAKE_LINKER="<ROCM_ROOT>/lib/llvm/bin/lld-link.exe" \
  -DCMAKE_PREFIX_PATH="<ROCM_ROOT>" \
  -DCMAKE_HIP_ARCHITECTURES=gfx1201 -DGPU_TARGETS=gfx1201 -DAMDGPU_TARGETS=gfx1201 \
  -DCMAKE_HIP_COMPILER_ROCM_ROOT="<ROCM_ROOT>" \
  -DCMAKE_HIP_FLAGS="--rocm-path=<ROCM_ROOT> --rocm-device-lib-path=<ROCM_ROOT>/lib/llvm/amdgcn/bitcode" \
  -DQ4LITE_HIP=ON -DQ4LITE_HIP_ARCH=gfx1201 -DQ4LITE_VENDORED_ZSTD=ON
cmake --build build-q4lite-hip --target strata-q4-lite q4_odce8_gpu_test q4_specmoeoff_cpu_test -j 12

# Linux:
cmake -S engine/src/q4lite -B build-q4lite-hip -G Ninja -DQ4LITE_HIP=ON -DQ4LITE_HIP_ARCH="gfx1201"
cmake --build build-q4lite-hip --target strata-q4-lite q4_odce8_gpu_test q4_specmoeoff_cpu_test -j
```

### NVIDIA CUDA (Linux & Windows)
```bash
cmake -S engine/src/q4lite -B build-q4lite-cuda -G Ninja -DQ4LITE_CUDA_ARCH="86;89;90;120" -DQ4LITE_BW_Q4=ON
cmake --build build-q4lite-cuda --target strata-q4-lite q4_odce8_gpu_test q4_specmoeoff_cpu_test -j
```

### Intel Arc SYCL (oneAPI `icx` / Level Zero)
```bash
cmake -S engine/src/q4lite/sycl/port -B build-q4lite-sycl -G Ninja \
  -DCMAKE_C_COMPILER=icx -DCMAKE_CXX_COMPILER=icx \
  -DQ4LITE_SYCL=ON -DQ4LITE_SYCL_TARGETS=intel_gpu_bmg_g31
cmake --build build-q4lite-sycl --target strata-q4-lite -j
```

### Apple Silicon Metal (macOS)
Build `engine/metal` via the macOS Metal preset (`.github/workflows/metal-build.yml`) and run `sk_codes_parity` (now tests codes `1..13`). Pass the companion `.strata` experts file via GGUF key `qwen4exp.strata_experts` and include `odce8.rht_signs.2048` (`2048 B`) + `odce8.rht_signs.512` (`512 B`) tensors in the GGUF.

---

## 4. Recommended Runtime Flags & Environment Variables

| Variable / Flag | Default | Purpose |
|---|---:|---|
| `STRATA_ODCE8_HOT_BITS` | **`5`** | Exact 5-bit packed `ODCE8_3B` hot-expert VRAM cache (`8` = legacy `int8`) |
| `STRATA_ODCE8_HOT_CACHE_MB` | `auto` | Hot-cache VRAM budget (`0` = disable) |
| `STRATA_ODCE8_HOT_STATS` | `0` | Set `1` to print per-GPU atomic hit/miss rate on exit |
| `STRATA_Q4_PACK_S8` / `--pack-s8` | `0` | Enable packed S8 trunk GEMVs (**recommended `1`** — `+25–30%` throughput) |
| `STRATA_Q4_ONE_STREAM` / `--one-stream` | **auto on HIP+ODCE8** (`0`=2-stream) | Single-stream decode (`1` to force on any vendor, `0` to force dual-stream) |
| `STRATA_Q4_MTP_BITS=4` + `STRATA_Q4_MTP_HEAD_Q4=1` | **auto on ODCE8** (`0`=off) | `Q4-MALL` MTP draft head (`28.7 MiB`, fits L3/Infinity Cache) |
| `STRATA_Q4_TIERED_HEAD` | **`32768`** *(auto on ODCE8; `0`=off)* | `S-004` 3-slice tiered `lm_head` (`INT8` hot + `Q4_G64` cold + `INT8` special tail; `-43.3%` VRAM/BW, `0.00` PPL loss) |
| `STRATA_ODCE8_ACT_Q8` | **`1`** *(auto on ODCE8; `0`=off)* | Enables Q8 activation quantization for ODCE8 routed MoE decode (`N <= 16`) |
| `STRATA_Q4_TRUNK_COMPACT` | off | Opt-in 1-GPU full-3-bit compaction: `gdn_s4` (**16/16 verified**), `s4`, `s6` |
| `--gpu2 <dev> --split-layer 24` | `-1` (auto **`24`** on 40L) | CPU-staged zero-P2P 2-GPU whole-layer pipeline |
| `--embed-host off` | auto | Keep `embed_tokens` in VRAM on 2-GPU setups (`+5.3%` decode) |
| `STRATA_WIN_WDDM_RESERVE_MB` / `--vram-reserve` | auto `min(1920, 12% VRAM)` | Windows WDDM VRAM cliff protection (`0` to disable), Windows 16 GB MTP default chunk `512` (`T-026`), and Windows WDDM `<= 18 GiB` `.strata v2` default clamp (`chunk=512, max_ctx=4096` unless `--chunk`/`--max-ctx` set, `T-034`) |
| `--kv k8v4` | auto at `--max-ctx >= 16384` | Automatic on `<= 18 GiB` GPUs for ODCE8 models (`T-026`) |
| `STRATA_Q4_PLE_ASYNC` | **`1`** *(auto ON; `0`=off)* | Async single-thread `PleBgWorker` prefetch for `N >= 32` prefill chunks (`T-030`) |
| `STRATA_Q4_PLE_RAW` | **`1`** *(auto ON; `0`=off)* | Compact `Q4_0` raw PLE H2D (`72 B/row` vs `512 B/row` FP32) + GPU `k_ple_q4_0_dequant`; auto-disabled when `STRATA_PLE_CHECK` is non-zero (`T-030`) |
| `STRATA_V2_AUTOTUNE` | **`auto`** | `.strata v2` Dense hardware auto-tuner (`auto` \| `0` \| `force`); persists `strata_v2_v4_*.cfg` profiles (`T-035`; rejects `TILE=2`, validates headers, 8-iter warmup, atomic writes) |
| `STRATA_VERIFY_SHA256` / `--verify` | `0` *(opt-in)* | Full FIPS 180-4 SHA-256 verification of all `.strata` sections on open (`--info --verify` or `STRATA_VERIFY_SHA256=1`, `T-034`) |
| `STRATA_Q4_VHEAD_BP` / `STRATA_V2_VHEAD_BP` | **`1`** *(auto on HIP RDNA3/4; `s4k` auto-skips)* | Lossless Cauchy-Schwarz bit-plane `lm_head` (`242.5 MiB` Qwen4 / `722.4 MiB` Muse 1.5, exact tie-preserving argmax, `T-037`) |
| `STRATA_Q4_SUFFIX` / `STRATA_V2_SUFFIX` | **`1`** *(default ON; `0`=off)* | Lossless Suffix-Copy speculative decode (`128/128` bit-exact, `2.24×–2.46×` repeating speedup on `.strata v2`, `T-037`) |
| `STRATA_Q4_MTP_1GRAPH` / `STRATA_Q4_MTP_BPE` | **`1`** *(default ON on HIP RDNA3/4)* | 1-Graph Zero-Doorbell MTP + 49,472-row BPE-frequency `Q4_G64` draft head (`~51 MiB`, `T-037`) |
| `STRATA_Q4_TREE16` / `--tree 16` | `0` *(opt-in)* | Hybrid `Tree16` MTP+Suffix speculative verification (`T-037`) |
| `STRATA_Q4_DFLASH2_AUTO` | **`1`** *(silent fallback)* | Auto-detect optional `*.dflash2.strata` companion (`0` to disable, `T-037`) |
| `STRATA_V2_CUDA_IMMA` | **`1`** *(on `sm_75+`)* | Enables NVIDIA Tensor Core INT8 IMMA GEMM dispatch for `.strata v2` (`T-032`). Set `0` to force `dp4a` |
| `OCTAQUANTA_CACHE_DIR` | platform default | Override persistent AutoTune cache directory (`%LOCALAPPDATA%\OctaQuanta\cache` on Windows, `$XDG_CACHE_HOME/octaquanta` on Linux/macOS) |
| `STRATA_Q4_GRAPH` | **`0`** | HIP Graph capture (diverges at token 2 on `odce8_rht` — keep `0`) |

### OS-Aware VRAM Safety Margins (`odce8_hot_cache_margin`)
- **Windows (`_WIN32` WDDM):**
  - Primary / GPU 0: `min(2.5 GiB, free / 3)`
  - Secondary / Display GPU 1: `min(6.0 GiB, free / 2)` (prevents WDDM desktop eviction/blinks)
- **Linux / macOS:**
  - Primary / GPU 0: `1.0 GiB`
  - Secondary / GPU 1: `1.5 GiB`

---

## 5. Verified Benchmark Reference (RX 9070 XT, `T-030` / `v0.4.2`, Auto-Enabled Defaults)

![Qwen4-35B-A3B Quality vs Size](../assets/benchmarks/bench_quality_vs_size.png)

![Strata-odce8 Speed Benchmarks](../assets/benchmarks/bench_strata_speed.png)

![Usable 8K and 16K Real-Context Benchmarks](../assets/benchmarks/bench_context_8k_16k.png)

Canonical all-7 benchmark & 3K/8K/16K context audit (`OctaQuanta/audits/t030_all7_strata_prefill.json`, `OctaQuanta/audits/t026_tuning_fa_kv4_all7.json`, `OctaQuanta/audits/t026_logs/README.md`, zero manual `STRATA_*` env vars; Official FP8 WT2 PPL baseline: `7.2061`; **`105/105` memo checks passed, `0` echoes, `0` loops**):
- **`qwen4_v5_e8p12`** (`11.86 GB`, 1×): **`5,166` plain `pp512`** / `103.9` plain / **`5,548 pp512`** MTP `int8` / **`195.8 t/s`** MTP `fp8` / **`3,944` 8K pf** / `177.0` @ 8K / **`175.3` @ 16K** (`auto_16k`) | WT2 PPL `7.4808` (`q4_0`).
- **`qwen4_v5_fast_mix`** (`13.71 GB`, 1×): **`5,135` plain `pp512`** / `98.4` plain / **`167.3 t/s`** MTP (`q4_0`) / `2,488` 8K pf / `139.7` @ 8K / **`143.1` @ 16K** (`q4_0`) | WT2 PPL `7.3622` (`q8v4`).
- **`qwen4_v5_mix_e8p12_qtip30`** (`13.71 GB`, 1×): **`4,806` plain `pp512`** / `99.3` plain / **`152.6 t/s`** MTP (`q4_0`) / `2,405` 8K pf / `136.4` @ 8K / `121.1` @ 16K | WT2 PPL `7.3119` (`q8v4`).
- **`qwen4_v5_qtip25`** (`13.88 GB`, 1×): **`4,443` plain `pp512`** / `95.4` plain / `125.9` MTP (`q4_0`) / `111.8` @ 8K / `108.4` @ 16K | WT2 PPL `7.2809` (`q8_0`).
- **`qwen4_v5_qtip30`** (`15.89 GB`, 1× spill): `141.1 pp512` / `42.3` plain / `40.4–45.8` @ 8K/16K (2× GPU recommended) | WT2 PPL **`7.1815`** (`q8v4`, **beats FP8**).
- **`qwen4_v5_ultra_lite`** (`17.47 GB`, 2×): **`4,662` plain `pp512`** / `93.0` plain / **`3,122` MTP `pp512`** / **`188.3 t/s`** `--spec 3` (`k8v4`) / `2,408` 8K pf / `123.7` @ 8K / **`130.0` @ 16K** (`auto_16k`) | WT2 PPL `7.2256`.
- **`qwen4_v5_ultra`** (`19.92 GB`, 2×): `4,145` plain `pp512` / **`3,140` MTP `pp512`** / **`186.1 t/s`** `--spec 3` (`auto_16k`) / `132.8` @ 8K (`q4_0`) / **`141.8` @ 16K** (`auto_16k`) | WT2 PPL **`7.1689`** (`q8_0`, **beats FP8**).
- **Prefill, PLE, KV & parity fixes (`T-030` / `T-029` / `T-026`):** Async `PleBgWorker` + compact `Q4_0` GPU dequant + pageable double buffers & zero-event `N < 32` decode fast path (`577f9b3` + `fc7208d`, **Tests A–T `ALL PASS`**, `EXACT_IDENTICAL` greedy parity), RDNA4 fast prefill defaults (`STRATA_Q4_PF_I8=2`, `gdn_wmma_scan_y16`, fused `k_odce8_{rht,moe_act}_split_i8`), signed `block_q4_0.d` `fabsf(...)` fix in `qsa_prompt_attn.cu`, CodeRabbit hardening (`9d0f938`), and `hc_read_fused_fn` verify parity (`14/14`, `2/2 IDENTICAL`).

---

## 6. 4-Vendor Compile CI

`.github/workflows/q4lite-odce8-ci.yml` compiles all 4 GPU backends + CPU tests on every push/PR touching `q4lite`/`metal`/`ODCE8` (or via `workflow_dispatch`):
- **CUDA (`12.9` & `13.0`):** `strata-q4-lite`, `q4_odce8_gpu_test`, `q4_specmoeoff_cpu_test` (`-DQ4LITE_BW_Q4=ON`)
- **HIP (`ROCm 7.2.4`):** `gfx1030;gfx1100;gfx1151;gfx1201` + `q4_specmoeoff_cpu_test`
- **SYCL (`oneAPI 2026.1`):** `engine/src/q4lite/sycl/port` target `strata-q4-lite` (`intel_gpu_bmg_g31`)
- **Metal (`macos-26` + `metal-cpp_26`):** `strata`, `sk_codes_parity` (codes `1..13`), and `xcrun -sdk macosx metal -c` compile checks for `sk_codes.metal`, `q4m_moe.metal`, and `q4m_mm.metal`

---

## 7. Multi-Architecture `.strata v2` (`schema_version = 2`)

In addition to Qwen4-35B-A3B (`.strata v1.1`), `strata-q4-lite` on **CUDA/IMMA (`sm_75+`, `STRATA_V2_CUDA_IMMA=0`), ROCm/HIP, and Intel Arc SYCL (`q4_sy_v2.cpp`)** — plus the standalone Apple Silicon Metal runner **`strata-v2-metal`** (`v2_odce8.metal`, no `metal-cpp` required) — automatically detects and executes generic **`.strata v2`** transformer files (`schema_version = 2`) produced by `OctaQuanta`'s unified streaming quantizer (`python -m octaquanta.quantize_model`). *AMD RDNA4 (`gfx1201`) is live-verified; NVIDIA IMMA, Intel SYCL, and Apple Metal are host-emulated parity verified & CI-wired.*

### Supported Architecture Families
| Category | Families | Attention | FFN / Routing | Notes |
|---|---|---|---|---|
| **Dense** | `llama`, `mistral`, `qwen2`, `smollm3`, `qwen3`, `gemma2`, `gemma3`, `muse_glimmer` | GQA (optional QK-norm, `attn_gate`, `embed_norm`, `post_norm_eps`, `qk_scale_factor`, `final_logit_softcap`, SWA, global NoPE + sliding RoPE, local/global RoPE & `linear`/`llama3`/`yarn` scaling) | `dense_swiglu` / `dense_geglu` | `rmsnorm` & `rmsnorm_plus1` (Gemma `+1`), tied or untied `lm_head`, non-256 projections fall back to `F16` (`S8_K` when `K % 256 == 0`) |
| **Generic MoE** | `qwen3_moe`, `mixtral` | GQA (QK-norm on Qwen3-MoE, SWA on Mixtral) | `moe_swiglu` (`softmax` top-k) | Section 3/4 16 KiB-aligned per-expert slabs, uniform or mixed codecs (`fast_mix`, `mix_e8p12_qtip30`) |
| **DeepSeek MLA** | `deepseek_v2`, `deepseek_v3` | Absorbed MLA (`c_kv | k_pe` latent cache, interleaved RoPE) | Leading dense layers + `sigmoid_bias` / grouped top-k MoE + shared expert | Compressed latent KV cache (`--kv fp16|int8|q4_0`), zero global score buffer |

### Key Design Properties
- **Block-256 Kronecker RHT (`odce8_rht_block_size = 256`):** Uses `1 KiB` LDS and works for any projection dimension divisible by 256 (`q4_odce8_v2.{hpp,cu}`).
- **Shared Section 3/4 Container Format:** Uses the same 16 KiB-aligned header, ZSTD Section 0 manifest (`num_physical_layers` × `num_experts_per_layer` top-level keys), Section 1 trunk arena, Section 3 32 B `StrataExpertEntry` directory, and Section 4 expert slabs — zero changes to `StrataFileReader`.
- **Dual-Output Pipeline:** `octaquanta.quantize_model --format both` emits both `.strata v2` (for `strata-q4-lite`) and standard GGUF v3 (GGML types `47–50` + `odce8.rht_signs.*` for `octaquanta-llama.cpp`).
- **HIP/CUDA Graph Capture & `--serve`:** Fixed device buffer addresses and on-device `*d_pos` allow automatic decode graph capture (`STRATA_V2_NO_GRAPH=1` to disable) and full `--info` / `--ids` / `--prompts` / `--serve` compatibility.
- **Dense RDNA3/4 Optimizations, SHA-256 Verification & AutoTune v4 (`T-031` / `T-034` / `T-035`):** Adds planar `uint4` RDNA3/4 Dense INT8 WMMA prefill (up to **`48.4 TFLOPS`**), 3-barrier warp-register `FWHT-256`, `BS=512` persistent pair-LUT QTIP decode (`dmode=5`), `S8_K` Tensor Core prefill (`g_tc_min_n = 16`), `BK=16` tiled GQA prefill, fused Dense FFN (`odce8_v2_dense_act_rht_q8_planar`), zero-LDS direct decode GEMV (`k_odce8_dense_gemv_q8_nolut`), Windows WDDM `<= 18 GiB` clamp (`chunk=512, max_ctx=4096`), `--info --verify` / `STRATA_VERIFY_SHA256=1` FIPS 180-4 SHA-256 verification, and persistent AutoTune v4 cache (`strata_v2_v4_*.cfg`, rejecting `TILE=2`, validating headers, 8-iter warmup, atomic writes, WMMA guarded on non-WMMA GPUs via `dense_wmma_enabled(device)`).
- **1-VGPR `QTIP` `reglut` (AutoTune `v5`), Fused Norm+RHT & Strict `nvcc` Fix (`T-040` / `T-041`, `v0.5.4`):** Adds zero-LDS 1-register odd-symmetric `QTIP` decode (`dmode=6/7`, `strata_v2_v5_*.cfg`, `0 B` spill on `gfx1201`), fused `odce8_rmsnorm_rht_b256_q8_planar` / `odce8_add_rmsnorm_rht_b256_q8_planar` / `odce8_sigmoid_mul_rht_b256_q8_planar`, `G<=16` 2-heads-per-warp KV-read halving in `k_v2_gqa_prefill_shared_kv_bk16`, 2-stage batched `scale+softcap+argmax`, `k_route_rdna23` routing (`E<=256`), `32×68` Metal/SYCL tiled GEMM padding, and file-scope `alignas(16) __device__ __constant__ uint32_t c_d_qtip_half_lut[32]` for strict `nvcc` compatibility.

### `Muse-Glimmer-1.5-30B` `T-037` (Lossless Bit-Plane `lm_head` + Default Suffix-Copy + AutoTune v4) `.strata v2` Summary (1× RX 9070 XT, `gfx1201`)

| Variant | Size (GiB) | WikiText-2 `60×512` PPL | `pp512` (tok/s) | `pp2048` (tok/s) | Plain `vhead_bp` | Default `std512` | Repeating `rep512` |
| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`muse15_e8p12`** | **`9.11`** | `8.0740` | **`1,004.1`** | **`805.3`** | **`37.3`** | **`54.2`** | **`83.6`** *(2.24×)* |
| **`muse15_s4k`** | `14.92` | **`6.7764`** *(beats Meta `6.8444`)* | `927.8` | `726.7` | `30.8` *(bp off)* | `44.7` | `73.1` *(2.37×)* |
| **`muse15_qtip30`** | `12.02` | `6.9520` | `849.6` | `675.3` | `26.4` | `33.8` | `60.5` *(2.29×)* |
| **`muse15_qtip_mix`** | `11.33` | `7.0435` | `790.7` | `657.3` | `26.0` | `35.0` | `62.0` *(2.39×)* |
| **`muse15_qtip25`** | `10.56` | `7.2505` | `846.4` | `703.1` | `25.6` | `36.3` | `63.0` *(2.46×)* |

![Muse-Glimmer-1.5-30B Size & Quality vs. Meta BF16 and INT4-Q4_K](../assets/benchmarks/muse15_quality_vs_size.png)

![Strata-odce8 v2 Muse-Glimmer-1.5-30B Prefill & Decode Progression](../assets/benchmarks/muse15_strata_speed.png)

---

## Ecosystem Links

- **Strata Models (Hugging Face):** [`mhndayesh/Qwen4-35B-A3B-OctaQuanta-Strata`](https://huggingface.co/mhndayesh/Qwen4-35B-A3B-OctaQuanta-Strata) · [`mhndayesh/Muse-Glimmer-1.5-30B-OctaQuanta-Strata`](https://huggingface.co/mhndayesh/Muse-Glimmer-1.5-30B-OctaQuanta-Strata)
- **`llama.cpp` Fork (GGUF + Prebuilt Releases):** [`mhndayesh/octaquanta-llama.cpp`](https://github.com/mhndayesh/octaquanta-llama.cpp)
- **Quantization & Export Toolkit:** [`mhndayesh/OctaQuanta`](https://github.com/mhndayesh/OctaQuanta)
- **Models Collection (Hugging Face):** [`mhndayesh/octaquanta`](https://huggingface.co/collections/mhndayesh/octaquanta)
- **Underlying Research & ODC Paper:** [`mhndayesh/AtomODM-on-demand-construct`](https://github.com/mhndayesh/AtomODM-on-demand-construct)
