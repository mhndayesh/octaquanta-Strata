# OctaQuanta (`ODCE8`) — Cross-Vendor Strata Standard

Canonical specification, backend support matrix, build instructions, runtime flags, and verification status for **`ODCE8`** (2-bit/3-bit E8 Voronoi lattice quantization + Kronecker RHT) across all 4 Strata GPU backends (**NVIDIA CUDA**, **AMD ROCm/HIP**, **Intel Arc SYCL**, **Apple Silicon Metal**) and **CPU offload** (**x86-64 AVX2 / AVX-512**, **ARM64 NEON / scalar**).

---

## 1. Binary & Math Specification (`.strata v1.1`)

| Field | `ODCE8_3B` (code **`9`**) | `ODCE8_2B` (code **`10`**) | `E8P12` (code **`11`**) | `QTIP-2.5` (code **`12`**) | `QTIP-3.0` (code **`13`**) |
|---|---:|---:|---:|---:|---:|
| Lattice / Codec | Nested `E8 / 8E8` | Nested `E8 / 4E8` | QuIP# `E8P12` (65,536 unique pts) | QTIP TCQ `K=5` (2.5 bpw) | QTIP TCQ `K=6` (3.0 bpw) |
| Effective bits/weight | `3.03125 bpw` (`3.1875` w/ hdr) | `2.03125 bpw` (`2.1875` w/ hdr) | `2.0 bpw` (`2.1875` w/ hdr) | `2.5 bpw` (`2.6875` w/ hdr) | `3.0 bpw` (`3.1875` w/ hdr) |
| Superblock size (256 w) | **`102 B`** (`6 B` + `32 × 3 B`) | **`70 B`** (`6 B` + `32 × 2 B`) | **`70 B`** (`6 B` + `32 × 2 B`) | **`86 B`** (`6 B` + `80 B`) | **`102 B`** (`6 B` + `96 B`) |
| Header layout | `fp16 D` + `4 × u8 u[0..3]` (per 64 w) | Same | Same | Same | Same |
| Effective scale | `eff[g] = D × (u[g] / 255.0f)` | Same | Same | Same | Same |
| Decode LUT | None (exact ALU) | Optional 512 KiB | **2 KiB LDS** (bit-31 parity) | **256 B `__constant__`** | **256 B `__constant__`** |
| `code_signed(code)` | `true` | `true` | `true` | `true` | `true` |
| `S_xd` scaling | **None** | **None** | **None** | **None** | **None** |
| GGUF GGML Type ID | `44` (`QK=512, 194 B`) | `45` (`QK=512, 130 B`) | **`47`** (`QK=256, 70 B`) | **`48`** (`QK=256, 86 B`) | **`49`** (`QK=256, 102 B`) |
| Required manifest tensors | `odce8.rht_signs.2048`, `.512` | Same | Same | Same | Same |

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

### Quantization Algorithm Upgrades (`OctaQuanta` Tier 1 & Tier 2)
All Tier 2 (`v4`) `.strata v1.1` models are produced by `OctaQuanta` (`build_qwen4_strata_v2.py`) with:
- **Exact Voronoi boundary projection + Panel-64 multi-pass LDL-CD (`cd_sweeps=2`):** Replaces the `0.90×` shrink/zero fallback (`T-003`).
- **Per-64 Hessian-weighted optimal scales + 2-pass Gauss-Seidel refit:** Uses `.strata v1.1` `fp16 D + 4× u8` sub-scales with zero extra bytes (`T-004`).
- **Diverse train-only closed-loop calibration (`T-005`):** Propagates quantized activations layer-to-layer so downstream routers adapt.
- **Global Dyer-Zemel MCKP sensitivity knapsack (`T-006`):** Allocates `E8P12` vs `QTIP-3.0` separately for `gate/up` and `down` projections across all 40 layers (`v4_mix_e8p12_qtip30`).
- **Gaussian-matched codecs (`T-008`, `T-009`):** `E8P12` (`code 11`, `65,536/65,536` unique points, replacing degenerate `S2_E8P` `13,185` pts) and `QTIP-2.5/3.0` (`code 12/13`, `S=256` trellis + `256 B` Gaussian LUT).
- **Export & stability fixes (`T-015`, `T-017`):** `(device.type, index)` device cache isolation in Python packers, `use_gptq=False` identity-Hessian fast path, and per-`buft` `odce8_rht_signs_by_buft` in `octaquanta-llama.cpp`.

---

## 2. 4-Vendor + CPU Support & Verification Matrix

| Platform / Vendor | Backend Path | Architectures | Codes `9/10` | Codes `11/12/13` | `RHT` + `odce8_moe_act` | Status on This Host |
|---|---|---|:---:|:---:|:---:|---|
| **AMD ROCm/HIP** | `engine/src/q4lite/` (`Q4LITE_HIP=ON`) | `gfx1030`..`gfx1201` (RDNA2/3/4, Strix Halo) | ✅ | ✅ (S-003 LDS/const) | ✅ | **LIVE-VERIFIED** on RX 9070 XT (`gfx1201`, Tests A–L `ALL PASS`, `0.000000e+00` diff, `173.0 t/s` / `3,723.8 t/s`) |
| **x86-64 CPU (Offload)** | `q4_moe_cpu.cpp`, `q4_moe_cpu_avx2.cpp`, `q4_moe_cpu_rdna23_avx512.cpp` | Scalar, AVX2, AVX-512 | ✅ | ✅ | ✅ (`odce8_rht_cpu`) | **LIVE-VERIFIED** (`q4_specmoeoff_cpu_test` + `Test K` `0.000000e+00` decode parity) |
| **NVIDIA CUDA** | `engine/src/q4lite/` (`Q4LITE_HIP=OFF`) | `sm_60`..`sm_120a` (Pascal..Blackwell) | ✅ (`k_tc8`, `k_gemv`, `k_grouped`) | ✅ (portable `s8_dp4a`/`__popc`) | ✅ | **CODE-AUDITED / CI-READY** *(`nvcc` not installed locally)* |
| **Intel Arc SYCL** | `engine/src/q4lite/sycl/port/` (`Q4LITE_SYCL=ON`) | `intel_gpu_bmg_g31/g21`, `lnl_m`, `ptl_h/u`, `pvc`, `spir64` | ✅ (SG32 + Xe2 XMX) | ✅ (USM `g_e8p12_dev`/`g_qtip_dev`) | ✅ (SYCL `local_accessor`) | **HOST C++20 PARITY VERIFIED + STATIC-AUDITED** *(`icx` not installed locally)* |
| **Apple Silicon Metal** | `engine/metal/` (`sk_codes.metal`, `q4m_moe.metal`, `q4m_mm.metal`) | M1–M5 (Apple GPU + Neural Accel.) | ✅ (pure-MSL exact E8) | ✅ (`E8P12_TAB`, `QTIP_LUT`) | ✅ (`q4m_odce8_rht`, `q4m_odce8_moe_act`) | **REF PARITY VERIFIED + STATIC-AUDITED** *(requires macOS Xcode Metal toolchain)* |
| **ARM64 CPU** | `q4_moe_cpu.cpp` | NEON / scalar | ✅ | ✅ | ✅ (`odce8_rht_cpu`) | **PORTABLE C++20** *(no ARM intrinsics required)* |

---

## 3. Build Commands

### AMD ROCm / HIP (Windows & Linux)
```bash
# Windows (from a VS2022 vcvars64.bat shell with <ROCM_ROOT> set to your ROCm SDK directory):
cmake -S engine/src/q4lite -B build-q4lite-hip-win -G Ninja \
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
cmake --build build-q4lite-hip-win --target strata-q4-lite q4_odce8_gpu_test q4_specmoeoff_cpu_test -j 12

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
| `STRATA_ODCE8_FUSED` | **`0`** | Persistent fused kernel (regressed `-51%`/`-66%` on RDNA4 — keep `0`) |
| `STRATA_Q4_GRAPH` | **`0`** | HIP Graph capture (diverges at token 2 on `odce8_rht` — keep `0`) |

### OS-Aware VRAM Safety Margins (`odce8_hot_cache_margin`)
- **Windows (`_WIN32` WDDM):**
  - Primary / GPU 0: `min(2.5 GiB, free / 3)`
  - Secondary / Display GPU 1: `min(6.0 GiB, free / 2)` (prevents WDDM desktop eviction/blinks)
- **Linux / macOS:**
  - Primary / GPU 0: `1.0 GiB`
  - Secondary / GPU 1: `1.5 GiB`

---

## 5. Verified Benchmark Reference (Dual 16 GB AMD RX 9070 XT)

| Model & Setup | 16-Prompt *(loops)* | `40L w_rel` | WT2 PPL *(vs FP8 `7.2061` / Q4 `7.1628`)* | **Prefill** *(`pp512`)* | **Decode** *(`tg128`)* | **Avg 16-Prompt** | Hot-Cache Hit Rate |
|---|---:|---:|---:|---:|---:|---:|---|
| **`v4_e8p12`** (`11.86 GB`, 1 GPU, `10,240/0`, `ODCE8_ACT_Q8=1`, `tiered=32768`, `MTP(2) 32k`) | **16/16** (`0`) | `14.28%` | `7.7112` (`+0.51`) | **3,723.8 t/s** | **158.6 t/s** | **173.0 t/s** | `0` *(all in VRAM)* |
| **`v4_e8p12`** (`11.86 GB`, 1 GPU, `10,240/0`, `ODCE8_ACT_Q8=1`, `tiered=32768`, `plain s6`) | **16/16** (`1`) | `14.28%` | `7.7112` (`+0.51`) | **3,619.7 t/s** | **105.5 t/s** | **109.2 t/s** | `0` *(all in VRAM)* |
| **`v4_mix_e8p12_qtip30`** (`13.71 GB`, 1 GPU, `10,240/0`, `ODCE8_ACT_Q8=1`, `tiered=32768`, `MTP(2) full`) | **16/16** (`1`) | **7.75%** | `7.4689` (`+0.26`) | **3,466.5 t/s** | **160.0 t/s** | **170.7 t/s** | `0` *(all in VRAM)* |
| **`v4_mix_e8p12_qtip30`** (`13.71 GB`, 1 GPU, `10,240/0`, `ODCE8_ACT_Q8=1`, `tiered=32768`, `plain s6`) | **16/16** (`1`) | **7.75%** | `7.4689` (`+0.26`) | **3,407.7 t/s** | **104.5 t/s** | **108.0 t/s** | `0` *(all in VRAM)* |
| **`v4_qtip25`** (`13.88 GB`, 1 GPU, `10,240/0`, `ODCE8_ACT_Q8=1`, `tiered=32768`, `MTP(2) full`, S-005) | **16/16** (`0`) | `10.03%` | **`7.3402`** (`+0.13`) | **3,411.7 t/s** | **145.0 t/s** | **158.6 t/s** | `0` *(all in VRAM)* |
| **`v4_qtip30`** (`15.89 GB`, 1 GPU, `9,525/715` spill, `plain s6`) | `15/16` (`0`) | **7.11%** | **`7.2318`** (`+0.03`) | `271.3 t/s` | `60.0 t/s` | `61.5 t/s` | `715` host spill |
| **`v3c_mixed_2b3b`** (`OQ2_3_Compact`), 1 GPU + `hot5` + `MTP(2) Q4-MALL` | **16/16** (`0`) | — | `8.0946` (`+0.89`) | **1,824.09 t/s** | **121.44 t/s** | **128.17 t/s** | `359` exp (`14.30%`) |
| **`v2_int8`** (`OQ3_HQ`), 2 GPUs `sp24 eh0` + `hot5` + `MTP(2) Q4-MALL` | **16/16** (`0`) | — | `7.5018` (`+0.30`) | **1,759.52 t/s** | **105.29 t/s** | **109.01 t/s** | `2,143+1,812` exp |
| **`v2_int8`** (`OQ3_HQ`), 1 GPU `gdn_s4` (`10,240/0` VRAM) | **16/16** (`0`) | — | `7.5018` (`+0.30`) | **1,801.24 t/s** | **84.85 t/s** | **86.59 t/s** | `0` *(all in VRAM)* |

---

## 6. 4-Vendor Compile CI

`.github/workflows/q4lite-odce8-ci.yml` compiles all 4 GPU backends + CPU tests on every push/PR touching `q4lite`/`metal`/`ODCE8` (or via `workflow_dispatch`):
- **CUDA (`12.9` & `13.0`):** `strata-q4-lite`, `q4_odce8_gpu_test`, `q4_specmoeoff_cpu_test` (`-DQ4LITE_BW_Q4=ON`)
- **HIP (`ROCm 7.2.4`):** `gfx1030;gfx1100;gfx1151;gfx1201` + `q4_specmoeoff_cpu_test`
- **SYCL (`oneAPI 2026.1`):** `engine/src/q4lite/sycl/port` target `strata-q4-lite` (`intel_gpu_bmg_g31`)
- **Metal (`macos-26` + `metal-cpp_26`):** `strata`, `sk_codes_parity` (codes `1..13`), and `xcrun -sdk macosx metal -c` compile checks for `sk_codes.metal`, `q4m_moe.metal`, and `q4m_mm.metal`

---

## Ecosystem Links

- **Strata Models (Hugging Face):** [`mhndayesh/Qwen4-35B-A3B-OctaQuanta-Strata`](https://huggingface.co/mhndayesh/Qwen4-35B-A3B-OctaQuanta-Strata)
- **`llama.cpp` Fork (GGUF + Prebuilt Releases):** [`mhndayesh/octaquanta-llama.cpp`](https://github.com/mhndayesh/octaquanta-llama.cpp)
- **Quantization & Export Toolkit:** [`mhndayesh/OctaQuanta`](https://github.com/mhndayesh/OctaQuanta)
- **Models Collection (Hugging Face):** [`mhndayesh/octaquanta`](https://huggingface.co/collections/mhndayesh/octaquanta)
- **Underlying Research & ODC Paper:** [`mhndayesh/AtomODM-on-demand-construct`](https://github.com/mhndayesh/AtomODM-on-demand-construct)
