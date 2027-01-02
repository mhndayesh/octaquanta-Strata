# OctaQuanta (`ODCE8`) — Strata Fork

![Status: Experimental](https://img.shields.io/badge/status-experimental-orange) [![HF Collection](https://img.shields.io/badge/Hugging%20Face-Collection-FFD21E?logo=huggingface&logoColor=000)](https://huggingface.co/collections/mhndayesh/octaquanta) [![HF Qwen4 GGUF](https://img.shields.io/badge/HF-Qwen4--35B%20GGUF-FFD21E?logo=huggingface&logoColor=000)](https://huggingface.co/mhndayesh/Qwen4-35B-A3B-OctaQuanta-GGUF) [![HF Qwen4 Strata](https://img.shields.io/badge/HF-Qwen4--35B%20Strata-FFD21E?logo=huggingface&logoColor=000)](https://huggingface.co/mhndayesh/Qwen4-35B-A3B-OctaQuanta-Strata) [![HF Muse-1.5 GGUF](https://img.shields.io/badge/HF-Muse--1.5--30B%20GGUF-FFD21E?logo=huggingface&logoColor=000)](https://huggingface.co/mhndayesh/Muse-Glimmer-1.5-30B-OctaQuanta-GGUF) [![HF Muse-1.5 Strata](https://img.shields.io/badge/HF-Muse--1.5--30B%20Strata-FFD21E?logo=huggingface&logoColor=000)](https://huggingface.co/mhndayesh/Muse-Glimmer-1.5-30B-OctaQuanta-Strata) [![GitHub OctaQuanta](https://img.shields.io/badge/GitHub-OctaQuanta-181717?logo=github)](https://github.com/mhndayesh/OctaQuanta) [![GitHub llama.cpp Fork](https://img.shields.io/badge/GitHub-octaquanta--llama.cpp-181717?logo=github)](https://github.com/mhndayesh/octaquanta-llama.cpp)

![OctaQuanta (ODCE8) Tier 2 v5](assets/benchmarks/octaquanta_v5_hero.png)

> [!WARNING]
> **Experimental:** OctaQuanta (`ODCE8`) for Strata is under active development. `.strata v1.1` / `.strata v2` tensor layouts, runtime flags, and benchmarks may evolve.

> [!NOTE]
> **AMD CDNA, RDNA1, RDNA2 & RDNA3/3.5 Support (`T-021`/`T-022`) — No Real Non-RDNA4 Benchmarks Yet:**
> Full build & kernel support is included for **AMD CDNA** (`gfx906`, `gfx90a`, `gfx942`), **RDNA1** (`gfx1010`), **RDNA2** (`gfx1030`–`gfx1036`, RX 6600–6950 XT), and **RDNA3 / RDNA3.5** (`gfx1100`–`gfx1103`, `gfx1151`, RX 7600–7900 XTX, Strix Halo) using the **exact same `v5` `.strata` model files** (`10.5 KiB` LDS `sdot4` tiled prefill on RDNA2, dual-arch `WMMA` on RDNA3/3.5, bit-exact Test M parity).
> **Limitation:** **No real RDNA1/2/3 or CDNA hardware benchmarks have been measured yet** — all published live speed numbers were measured on **AMD RDNA4 (`RX 9070 XT`, `gfx1201`)**. Other arches were verified via cross-compilation, ISA inspection, and forced-kernel execution on RDNA4. Community benchmark reports are welcome.

Community fork of [`Niko1221/Strata`](https://github.com/Niko1221/Strata) (`odce8-q4lite` branch) adding native **OctaQuanta (`ODCE8`)** quantization — **Tier 1** 2-bit / 3-bit E8 Voronoi lattice (`codes 9 & 10`), **Tier 2** Gaussian-matched **QuIP# `E8P12`** (`code 11`) + **QTIP TCQ** (`codes 12 & 13`, `2.5` & `3.0 bpw`), and 4-bit **`S4_K`** (`code 4`) — across **both** multi-architecture **`.strata v2` (`schema_version=2`)** models (**Dense, MoE, and DeepSeek MLA** with Block-256 RHT, GeGLU, and HIP/CUDA Graph capture) and **`.strata v1.1`** (`Qwen4-35B-A3B`). Includes matrix-free Kronecker `RHT`, bit-exact 5-bit packed hot-expert VRAM caching, `S-003` LDS/16-bit QTIP kernels, `S-004` tiered `lm_head`, `S-005` `Q4-MALL` MTP(2) draft head, and Windows-safe 2-GPU whole-layer pipelining.

> **Compatibility Notice:** OctaQuanta `.strata v1.1` and `.strata v2` files require **this fork (`mhndayesh/octaquanta-Strata`, `odce8-q4lite` branch)** — they are **not** compatible with stock upstream Strata, stock `llama.cpp`, or stock LM Studio. For GGUF models, use [`mhndayesh/octaquanta-llama.cpp`](https://github.com/mhndayesh/octaquanta-llama.cpp) and the GGUF repos in [`mhndayesh/octaquanta`](https://huggingface.co/collections/mhndayesh/octaquanta) ([`Qwen4-35B-A3B-OctaQuanta-GGUF`](https://huggingface.co/mhndayesh/Qwen4-35B-A3B-OctaQuanta-GGUF) · [`Muse-Glimmer-1.5-30B-OctaQuanta-GGUF`](https://huggingface.co/mhndayesh/Muse-Glimmer-1.5-30B-OctaQuanta-GGUF)).

---

## Supported Model Architectures (`.strata v2` & `.strata v1.1`)

`strata-q4-lite` automatically detects **`schema_version = 2`** (`.strata v2` produced by `octaquanta-quantize` in [`mhndayesh/OctaQuanta`](https://github.com/mhndayesh/OctaQuanta)) vs. **`.strata v1.1`** (`qwen4_moe`):

| Category | Families | Attention | FFN / Routing | Format |
| --- | --- | --- | --- | --- |
| **Dense** | `llama`, `mistral`, `qwen2`, `smollm3`, `qwen3`, `gemma2`, `gemma3`, `muse_glimmer` | GQA (optional QK-norm, `attn_gate`, `embed_norm`, `post_norm_eps`, softcap, SWA, NoPE, RoPE scaling) | `dense_swiglu` / `dense_geglu` | `.strata v2` (CUDA & ROCm/HIP) |
| **Generic MoE** | `qwen3_moe`, `mixtral` | GQA (QK-norm on Qwen3-MoE, SWA on Mixtral) | `moe_swiglu` (`softmax` top-k, uniform or mixed codecs) | `.strata v2` (CUDA & ROCm/HIP) |
| **DeepSeek MLA** | `deepseek_v2`, `deepseek_v3` | Absorbed MLA (`c_kv \| k_pe` latent cache, `--kv fp16\|int8\|q4_0`) | Dense + `sigmoid_bias` / grouped top-k MoE + shared expert | `.strata v2` (CUDA & ROCm/HIP) |
| **Hybrid MoE+GDN+PLE** | `qwen4_moe` (`Qwen4-35B-A3B`) | GDN + QSA + 4-stream HC + PLE/Engram | `moe_swiglu` + MTP (`blk.40`) | `.strata v1.1` (all backends) |

---

## Published Flagship Model Card — `Qwen4-35B-A3B` OctaQuanta Tier 2 (`v5`) Strata

**Hugging Face Repo:** [`mhndayesh/Qwen4-35B-A3B-OctaQuanta-Strata`](https://huggingface.co/mhndayesh/Qwen4-35B-A3B-OctaQuanta-Strata) · **Base Model:** [`Qwen/Qwen4-35B-A3B`](https://huggingface.co/Qwen/Qwen4-35B-A3B) (Apache 2.0)

Download **one `.strata` variant** plus the shared **`Qwen4-35B-A3B-PLE-Q4_0.gguf`** lookup table (and **`Qwen4-35B-A3B-MTP.strata`** for speculative `MTP(2)` decoding).

| File | Codec | Size | Best For |
| --- | --- | ---: | --- |
| **`qwen4_v5_e8p12.strata`** | `E8P12` (`2.0 bpw`, code `11`) | `11.86 GB` | Fastest & smallest (**`5,548 pp512` / `195.8 t/s`** MTP / `175.3` @ 16K, `7.4808` PPL `q4_0`) |
| **`qwen4_v5_fast_mix.strata`** | `E8P12 + S4_K` *(promoted)* | `13.71 GB` | Fastest 1× 16 GB all-around (**`5,135` plain `pp512` / `167.3 t/s`** MTP `q4_0` / `143.1` @ 16K, `7.3622` PPL `q8v4`) |
| `qwen4_v5_mix_e8p12_qtip30.strata` | `Mix` (`E8P12 + QTIP-3.0`) | `13.71 GB` | Balanced 1× 16 GB all-rounder (`4,806` plain `pp512` / `152.6 t/s` MTP `q4_0` / `121.1` @ 16K, `7.3119` PPL `q8v4`) |
| `qwen4_v5_qtip25.strata` | `QTIP-2.5` (`2.5 bpw`, code `12`) | `13.88 GB` | Best 1× 16 GB WT2 PPL (`7.2809` `q8_0`, `4,443` plain `pp512` / `125.9 t/s` MTP `q4_0` / `108.4` @ 16K) |
| `qwen4_v5_qtip30.strata` | `QTIP-3.0` (`3.0 bpw`, code `13`) | `15.89 GB` | **Beats FP8** (`7.1815` PPL `q8v4`; 1× spill `40.4–45.8` @ 8K/16K; 2× GPU recommended) |
| **`qwen4_v5_ultra_lite.strata`** | `QTIP-3.0 + S4_K` *(promoted)* | `17.47 GB` | Near-Ultra 2× 16 GB (**`4,662` plain `pp512` / `188.3 t/s`** `--spec 3` `k8v4` / `130.0` @ 16K, `7.2256` PPL) |
| **`qwen4_v5_ultra.strata`** | **`S4_K` (`4-bit`, code `4`)** | **`19.92 GB`** | **Best quality (`7.1689` PPL `q8_0` / `7.1656` `f16` vs FP8 `7.2061`; `3,140` MTP `pp512` / `186.1 t/s` `--spec 3` / `141.8` @ 16K)** |
| `Qwen4-35B-A3B-MTP.strata` | Shared | `0.53 GB` | Native Qwen4 Multi-Token Prediction draft head |
| `Qwen4-35B-A3B-PLE-Q4_0.gguf` | Shared | `11.52 GB` | `Q4_0` PLE / Engram lookup table (`mmap` in host RAM) |

---

## Published Model Card — `Muse-Glimmer-1.5-30B` OctaQuanta (`.strata v2`)

**Hugging Face Repo:** [`mhndayesh/Muse-Glimmer-1.5-30B-OctaQuanta-Strata`](https://huggingface.co/mhndayesh/Muse-Glimmer-1.5-30B-OctaQuanta-Strata) · **Base Model:** [`meta-models/Muse-Glimmer-1.5-30B`](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B) (Apache 2.0)

Single-file Dense `.strata v2` (`schema_version=2`) models — **no `--ple-gguf` or `--mtp` sidecars needed** (companion `tokenizer.json`, `tokenizer_config.json`, `chat_template.jinja`, `config.json`, and `generation_config.json` are included in the repo).

| File | Codec | Size (GB / GiB) | Best For |
| --- | --- | ---: | --- |
| **`muse15_e8p12.strata`** | `E8P12` (`2.0 bpw`, code `11`) | `9.78 / 9.11` | Fastest & smallest (**`1,004.1 pp512` / `37.3 plain` / `54.2 std` / `83.6 rep`**, `8.0604` PPL `S8_K` ref) |
| **`muse15_s4k.strata`** | **`S4_K` (`4-bit`, code `4`)** | `16.02 / 14.92` | **Best quality (`6.7648` PPL `S8_K` ref, beats Meta `INT4-Q4_K` `6.8444`)**, `927.8 / 30.8 plain / 44.7 std / 73.1 rep` |
| `muse15_qtip30.strata` | `QTIP-3.0` (`3.0 bpw`, code `13`) | `12.90 / 12.01` | Near-BF16 Dense (`6.9349` PPL, `849.6 / 26.4 plain / 33.8 std / 60.5 rep`) |
| `muse15_qtip_mix.strata` | `QTIP-2.5/3.0 Mix` | `12.17 / 11.33` | Balanced Dense (`7.0264` PPL, `790.7 / 26.0 plain / 35.0 std / 62.0 rep`) |
| `muse15_qtip25.strata` | `QTIP-2.5` (`2.5 bpw`, code `12`) | `11.34 / 10.56` | Compact Dense (`7.2371` PPL, `846.4 / 25.6 plain / 36.3 std / 63.0 rep`) |

---

## All-Stack Support

Full specification: [`docs/ODCE8_STANDARD.md`](docs/ODCE8_STANDARD.md) · CI workflow: [`.github/workflows/q4lite-odce8-ci.yml`](.github/workflows/q4lite-odce8-ci.yml)

| Backend | Target Hardware | ODCE8 Status |
| --- | --- | --- |
| **AMD ROCm / HIP** | `gfx906..gfx1201` (RX 9070 XT live) | **Live-verified** (Tests A–U `ALL PASS` incl. `.strata v2` Dense/MoE/MLA, Block-256 RHT, `ple_q4_0_dequant`, `hc_read_fused_fn` `14/14` MTP parity, `T-031` Dense WMMA `48.4 TFLOPS`, `T-032` host-emulated `cuda_imma+cv`, & `T-037` lossless bit-plane `lm_head` + default Suffix-Copy; `codes 4, 9..13`, `--gpu2` & `--ep-gpu2`, up to **`5,851 pp2048` / `198.5 t/s` MTP2 / `175.3 t/s` @ 16K**) |
| **NVIDIA CUDA** | `sm_60..sm_120` (CUDA 12.9 & 13.0) | **Host-emulated parity verified & CI-wired** (`.strata v1.1` & `.strata v2`, Tensor Core INT8 IMMA on `sm_75..sm_120` with `STRATA_V2_CUDA_IMMA=0` override, unified prefill + `codes 4, 9..13` + Block-256 RHT; awaiting community hardware validation) |
| **Intel Arc SYCL** | `intel_gpu_bmg_g31` (oneAPI 2026.1) | **Host-emulated parity verified & CI-wired** (`.strata v2` SYCL dispatch `q4_sy_v2.cpp` + `codes 9..13` + SYCL `odce8_rht` / `odce8_moe_act` + Block-256 RHT; awaiting community hardware validation) |
| **Apple Silicon Metal** | `macos-26` (pure MSL shaders) | **Host-emulated parity verified & CI-wired** (standalone `strata-v2-metal` / `v2_odce8.metal`, no `metal-cpp` required + `codes 9..13`, `E8P12_TAB`/`QTIP_LUT` + `q4m_odce8_*` + Block-256 RHT; awaiting community hardware validation) |
| **x86-64 / ARM64 CPU Offload** | Windows Clang AVX2+FMA+F16C, AVX-512 SpecMoEOff++ & portable C++20 | **Live-verified** (`Test K cpu_vs_gpu = 0.000000e+00`, `AVX2+FMA+F16C ALL PASS` on x86-64) |

---

## Visual Benchmarks (1× 16 GB RX 9070 XT vs. Official BF16 & FP8)

Measured live with zero manual `STRATA_*` env vars (`T-030` / `v0.4.2`, 9-arch fat build `fc7208d`, auto-enabled `tiered_head=32768`, `act_q8=1`, `mtp_q4=1`, WDDM reserve headroom, 16K auto-`k8v4`, RDNA4 fast prefill defaults, signed `q4_0` KV WMMA fix, and async PLE prefetch + compact `Q4_0` GPU dequant). Highlights: **`e8p12`** **`5,166` plain / `5,548 t/s` MTP `pp512`** (`+17.1%` / `+7.2%` vs `T-029`) / **`195.8 t/s`** MTP / **`175.3 t/s`** @ 16K, **`fast_mix`** **`5,135 t/s`** plain `pp512` / **`167.3 t/s`** MTP (`q4_0`) / **`143.1 t/s`** @ 16K, and **`ultra` (`19.92 GB`)** on 2× 16 GB (`--gpu2 1 --spec 3`, **`3,140 t/s`** MTP `pp512` / **`186.1 t/s`** short / `132.8` @ 8K / **`141.8`** @ 16K, **`7.1689` PPL `q8_0`** beating FP8 `7.2061`).

![Qwen4-35B-A3B Quality vs Size](assets/benchmarks/bench_quality_vs_size.png)

![Strata-odce8 Speed Benchmarks](assets/benchmarks/bench_strata_speed.png)

![Usable 8K and 16K Real-Context Benchmarks](assets/benchmarks/bench_context_8k_16k.png)

> **T-030 Async PLE Prefetch & Compact `Q4_0` GPU Dequant (`v0.4.2`) + T-029/T-026 Verification:** Persistent `PleBgWorker`, compact `Q4_0` raw gather + parameterized GPU `k_ple_q4_0_dequant` (`72 B/row` H2D vs `512 B/row` FP32), `eng.hint_next(...)` in 2×/MTP prefill loops, and pageable double buffers + zero-event `ple_decode_host` for `N < 32` decode (`fc7208d`, **Tests A–T `ALL PASS`**, `EXACT_IDENTICAL` greedy parity) raise `e8p12` `pp512` to **`5,166` plain / `5,548 t/s` MTP**, `fast_mix` plain to **`5,135 t/s`**, `mix` plain to **`4,806 t/s`**, `ultra_lite` to **`4,662` plain / `3,122` MTP**, and `ultra` MTP to **`3,140 t/s`**. Automatic Windows WDDM VRAM headroom (`min(1920 MiB, 12% VRAM)`), Windows 16 GB MTP default chunk `512`, and auto-`--kv k8v4` at `--max-ctx >= 16384` remain ON with zero manual flags. Full audit: [`OctaQuanta/audits/t030_all7_strata_prefill.json`](https://github.com/mhndayesh/OctaQuanta/blob/main/audits/t030_all7_strata_prefill.json) · [`OctaQuanta/audits/t029_all7_strata_prefill.json`](https://github.com/mhndayesh/OctaQuanta/blob/main/audits/t029_all7_strata_prefill.json) · [`OctaQuanta/audits/t026_logs/README.md`](https://github.com/mhndayesh/OctaQuanta/blob/main/audits/t026_logs/README.md).

### Dense Benchmarks — `Muse-Glimmer-1.5-30B` (`.strata v2`, `T-035` / `T-037` / `v0.5.2`)

**Hugging Face Repo:** [`mhndayesh/Muse-Glimmer-1.5-30B-OctaQuanta-Strata`](https://huggingface.co/mhndayesh/Muse-Glimmer-1.5-30B-OctaQuanta-Strata) · **Base Model:** [`meta-models/Muse-Glimmer-1.5-30B`](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B) (Apache 2.0)

Verified on `meta-models/Muse-Glimmer-1.5-30B` (27.85B Dense text LM, 1× RX 9070 XT 16 GB, `gfx1201`) with `T-035` planar `uint4` RDNA3/4 Dense INT8 WMMA, 3-barrier warp-register `FWHT-256`, `BS=512` persistent pair-LUT QTIP decode (`dmode=5`), `S8_K` Tensor Core prefill, `BK=16` tiled GQA prefill, persistent AutoTune v4 cache (`STRATA_V2_AUTOTUNE` / `OCTAQUANTA_CACHE_DIR`), and **`T-037` lossless bit-plane `lm_head` (`vhead_bp`, `722.4 MiB`, auto-skips on `s4k`) + default Suffix-Copy speculative decode (`STRATA_V2_SUFFIX=1`, 128/128 bit-exact parity across all 5 variants)**. Full report: [`OctaQuanta/benchmarks/T031_MUSE15_REPORT.md`](https://github.com/mhndayesh/OctaQuanta/blob/main/benchmarks/T031_MUSE15_REPORT.md).

| Variant (`.strata v2`) | Size (GiB) | WikiText-2 `60×512` PPL | `pp512` (tok/s) | `pp2048` (tok/s) | Plain `vhead_bp` `tg128` | Default `std512` `tg128` | Repeating `rep512` `tg128` |
| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`muse15_e8p12`** | **`9.11`** | `8.0740` | **`1,004.1`** | **`805.3`** | **`37.3`** | **`54.2`** | **`83.6`** *(2.24×)* |
| **`muse15_s4k`** | `14.92` | **`6.7764`** *(beats Meta `6.8444`)* | `927.8` | `726.7` | `30.8` *(bp off)* | `44.7` | `73.1` *(2.37×)* |
| **`muse15_qtip30`** | `12.02` | `6.9520` | `849.6` | `675.3` | `26.4` | `33.8` | `60.5` *(2.29×)* |
| **`muse15_qtip_mix`** | `11.33` | `7.0435` | `790.7` | `657.3` | `26.0` | `35.0` | `62.0` *(2.39×)* |
| **`muse15_qtip25`** | `10.56` | `7.2505` | `846.4` | `703.1` | `25.6` | `36.3` | `63.0` *(2.46×)* |

> **`T-037` Qwen4 `v1.1` Lossless Speedup Stack:** Also unlocks lossless bit-plane `lm_head` (`242.5 MiB`, in-place stream-pack, eliminates old `tiered_head` cold-token loop), 1-Graph Zero-Doorbell MTP + 49K BPE shortlist, default Suffix-Copy (`STRATA_Q4_SUFFIX=1`), opt-in `--tree 16`, adaptive `1024`/`2048` prefill chunks (`5,851 t/s` plain / `5,535 t/s` MTP at `pp2048`), Windows Clang AVX2+FMA+F16C CPU MoE offload, and optional `DFlash-2` companion auto-detect (`*.dflash2.strata`) with silent Tier 1 fallback. Verified on RX 9070 XT `e8p12`: **`105.8–107.4` plain / `196.6–198.5 t/s` MTP2** (2/2 prompts bit-exact `IDENTICAL`).
>
> **`T-040` / `T-041` (`v0.5.4`) Lossless Speedup Stack & Strict `nvcc` Fix:** Adds 1-VGPR odd-symmetric `QTIP` `reglut` (`dmode=6/7`, AutoTune `v5`, `0 B` spill on `gfx1201`), fused `.strata v2` `norm+RHT+Q8` / `add+norm+RHT+Q8` / `sigmoid_mul+RHT+Q8`, `G<=16` GQA KV-read halving, 2-stage batched argmax, `k_route_rdna23` routing (`E<=256`), and file-scope `alignas(16) __device__ __constant__` QTIP half-LUT for strict `nvcc`. Post-CR RX 9070 XT `.strata v2`: `e8p12` **`1,028.4 / 37.0`**, `s4k` **`925.8 / 30.6`**, `qtip_mix` **`866.4 / 25.8`**, `qtip30` `859.9 / 26.2`, `qtip25` `859.6 / 25.5` (`graph_parity_64: EXACT_MATCH`); Qwen4 `v1.1 e8p12` + PLE + MTP `--spec 2` **`107.54 plain / 181.96 tok/s IDENTICAL`**.

![Muse-Glimmer-1.5-30B Size & Quality vs. Meta BF16 and INT4-Q4_K](assets/benchmarks/muse15_quality_vs_size.png)

![Strata-odce8 v2 Muse-Glimmer-1.5-30B Prefill & Decode Progression](assets/benchmarks/muse15_strata_speed.png)

---

## Quickstart

### 1. Download a Model Variant

```bash
# Flagship MoE (Qwen4-35B-A3B .strata v1.1)
hf download mhndayesh/Qwen4-35B-A3B-OctaQuanta-Strata \
  --include "qwen4_v5_mix_e8p12_qtip30.strata" \
  --include "Qwen4-35B-A3B-PLE-Q4_0.gguf" \
  --include "Qwen4-35B-A3B-MTP.strata" \
  --local-dir ./Qwen4-35B-A3B-OctaQuanta-Strata

# Dense 30B (Muse-Glimmer-1.5-30B .strata v2 — no PLE/MTP needed)
hf download mhndayesh/Muse-Glimmer-1.5-30B-OctaQuanta-Strata \
  --include "muse15_e8p12.strata" \
  --include "config.json" \
  --include "tokenizer*" \
  --local-dir ./Muse-Glimmer-1.5-30B-OctaQuanta-Strata
```

### 2. Build `strata-q4-lite` (or Download Prebuilt Windows Zip)

**Windows 9-Arch ROCm Prebuilt (`v0.5.4`):** Download **`octaquanta-strata-v0.5.4-win-x64-rocm-rdna234.zip`** from **[GitHub Releases (`v0.5.4`)](https://github.com/mhndayesh/octaquanta-Strata/releases/tag/v0.5.4)** — includes `strata-q4-lite.exe`, `q4_odce8_gpu_test.exe`, `q4_specmoeoff_cpu_test.exe`, and bundled ROCm runtime DLLs for AMD RDNA2/3/3.5/4 (`gfx1030..gfx1201`).

See [`docs/ODCE8_STANDARD.md`](docs/ODCE8_STANDARD.md) for **Windows ROCm Clang+Ninja** and **Apple Silicon Metal** source-build instructions.

```bash
# AMD ROCm / HIP (Linux)
cmake -S engine/src/q4lite -B build-q4lite-hip -G Ninja -DQ4LITE_HIP=ON -DQ4LITE_HIP_ARCH="gfx1201"
cmake --build build-q4lite-hip --target strata-q4-lite q4_odce8_gpu_test q4_specmoeoff_cpu_test -j

# NVIDIA CUDA (Linux & Windows)
cmake -S engine/src/q4lite -B build-q4lite-cuda -G Ninja -DQ4LITE_CUDA_ARCH="86;89;90;120" -DQ4LITE_BW_Q4=ON
cmake --build build-q4lite-cuda --target strata-q4-lite q4_odce8_gpu_test q4_specmoeoff_cpu_test -j

# Intel Arc SYCL (oneAPI icx)
cmake -S engine/src/q4lite/sycl/port -B build-q4lite-sycl -G Ninja \
  -DCMAKE_C_COMPILER=icx -DCMAKE_CXX_COMPILER=icx \
  -DQ4LITE_SYCL=ON -DQ4LITE_SYCL_TARGETS=intel_gpu_bmg_g31
cmake --build build-q4lite-sycl --target strata-q4-lite -j

# Apple Silicon Metal (standalone .strata v2 runner, no metal-cpp required)
cmake -S engine/metal -B build-metal -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build-metal --target strata-v2-metal -j
```

### 3. Run

```bash
# Any .strata v2 model (Dense / MoE / DeepSeek MLA — auto-detects schema_version=2, no --ple-gguf needed)
./strata-q4-lite \
  --model <path/to/model_v2.strata> \
  --kv int8 --serve
# (--kv: fp16 | int8 | q4_0; decode HIP/CUDA graphs auto-enabled, override with STRATA_V2_NO_GRAPH=1)

# 1-GPU Qwen4-35B-A3B .strata v1.1 (qwen4_v5_mix_e8p12_qtip30 + MTP(2) Q4-MALL — S-004/S-005/ACT_Q8/hot5 auto-enabled on ODCE8!)
./strata-q4-lite \
  --model ./Qwen4-35B-A3B-OctaQuanta-Strata/qwen4_v5_mix_e8p12_qtip30.strata \
  --ple-gguf ./Qwen4-35B-A3B-OctaQuanta-Strata/Qwen4-35B-A3B-PLE-Q4_0.gguf \
  --mtp ./Qwen4-35B-A3B-OctaQuanta-Strata/Qwen4-35B-A3B-MTP.strata \
  --spec 2 --pack-s8 --ple-io mmap --serve

# 2-GPU Pipeline (qwen4_v5_ultra 19.92 GB / qwen4_v5_qtip30 + MTP(2) Q4-MALL — best on Windows ROCm WDDM)
./strata-q4-lite \
  --model ./Qwen4-35B-A3B-OctaQuanta-Strata/qwen4_v5_ultra.strata \
  --ple-gguf ./Qwen4-35B-A3B-OctaQuanta-Strata/Qwen4-35B-A3B-PLE-Q4_0.gguf \
  --mtp ./Qwen4-35B-A3B-OctaQuanta-Strata/Qwen4-35B-A3B-MTP.strata \
  --spec 2 --device 0 --gpu2 1 --split-layer 24 --embed-host off \
  --pack-s8 --ple-io mmap --serve

# 2-GPU Expert-Parallel MoE (--ep-gpu2 1: direct P2P on Linux ROCm/CUDA & Windows NVIDIA CUDA;
# on Windows ROCm WDDM without P2P, prefer --gpu2 1 above for 3-5x faster decode)
./strata-q4-lite \
  --model ./Qwen4-35B-A3B-OctaQuanta-Strata/qwen4_v5_ultra.strata \
  --ple-gguf ./Qwen4-35B-A3B-OctaQuanta-Strata/Qwen4-35B-A3B-PLE-Q4_0.gguf \
  --device 0 --ep-gpu2 1 --ple-io mmap --serve
```

*Tip:* Add `STRATA_ODCE8_HOT_STATS=1` to print per-GPU 5-bit hot-expert VRAM cache hit rates on exit. `S-004` (`STRATA_Q4_TIERED_HEAD=32768`), `S-005` (`STRATA_Q4_MTP_HEAD_Q4=1` / `STRATA_Q4_MTP_BITS=4`), `STRATA_ODCE8_ACT_Q8=1` (`N <= 16` routed MoE decode), and HIP single-stream decode now auto-enable on ODCE8 models (override any with `=0`). For a copy-paste AI agent setup prompt, see **[`AGENT_SETUP.md`](AGENT_SETUP.md)**.

---

## Companion Repositories

- **Strata Models (Hugging Face):** [`mhndayesh/Qwen4-35B-A3B-OctaQuanta-Strata`](https://huggingface.co/mhndayesh/Qwen4-35B-A3B-OctaQuanta-Strata) · [`mhndayesh/Muse-Glimmer-1.5-30B-OctaQuanta-Strata`](https://huggingface.co/mhndayesh/Muse-Glimmer-1.5-30B-OctaQuanta-Strata)
- **GGUF Models (Hugging Face):** [`mhndayesh/Qwen4-35B-A3B-OctaQuanta-GGUF`](https://huggingface.co/mhndayesh/Qwen4-35B-A3B-OctaQuanta-GGUF) · [`mhndayesh/Muse-Glimmer-1.5-30B-OctaQuanta-GGUF`](https://huggingface.co/mhndayesh/Muse-Glimmer-1.5-30B-OctaQuanta-GGUF)
- **Models Collection (Hugging Face):** [`mhndayesh/octaquanta`](https://huggingface.co/collections/mhndayesh/octaquanta)
- **Quantization & Export Toolkit:** [`mhndayesh/OctaQuanta`](https://github.com/mhndayesh/OctaQuanta)
- **`llama.cpp` Fork (GGUF + Prebuilt Releases):** [`mhndayesh/octaquanta-llama.cpp`](https://github.com/mhndayesh/octaquanta-llama.cpp)
- **Underlying Research & ODC Paper:** [`mhndayesh/AtomODM-on-demand-construct`](https://github.com/mhndayesh/AtomODM-on-demand-construct)

---

> **Upstream Strata README below** (upstream release badges & links below point to `Niko1221/Strata`, not this OctaQuanta fork).

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="app/host/public/brand/strata-lockup-dark.svg">
    <img src="app/host/public/brand/strata-lockup-light.svg" alt="Strata" width="340">
  </picture>
</p>

<h3 align="center">Run powerful AI on your own computer.</h3>
<p align="center">Chat, code and work with images, locally.</p>

<p align="center">
  <a href="#models">Models</a> · <a href="#install"><b>Install</b></a> ·
  <a href="#hardware">Hardware</a> · <a href="#tools">Tools</a> ·
  <a href="#help">Help</a> · <a href="#support-strata">Support</a>
</p>

<p align="center">
  <a href="https://github.com/Niko1221/Strata/releases/latest"><img src="https://img.shields.io/github/v/release/Niko1221/Strata?label=download&color=0ab887" alt="Download Strata"></a>
  <a href="LICENSE"><img src="https://img.shields.io/github/license/Niko1221/Strata" alt="MIT license"></a>
  <a href="https://github.com/sponsors/Niko1221"><img src="https://img.shields.io/badge/Sponsor-EA4AAA?logo=githubsponsors&logoColor=fff" alt="Sponsor Strata on GitHub Sponsors"></a>
  <a href="https://buymeacoffee.com/strataengine"><img src="https://img.shields.io/badge/Buy_me_a_coffee-FFDD00?logo=buymeacoffee&logoColor=000" alt="Support Strata on Buy Me a Coffee"></a>
</p>

<p align="center"><sub><b>English</b> · <a href="docs/lang/README.zh-CN.md">简体中文</a> · <a href="docs/lang/README.ja.md">日本語</a> · <a href="docs/lang/README.de.md">Deutsch</a> · <a href="docs/lang/README.fr.md">Français</a> · <a href="docs/lang/README.es.md">Español</a> · <a href="docs/lang/README.pt-BR.md">Português</a> · <a href="docs/lang/README.pl.md">Polski</a></sub></p>

**Free, open source, and yours to run.** Use Strata on your desktop or with your favorite coding tools. No account needed.

## Models

We recommend **ISTA-DASLab first**, then **Unsloth** and other providers, where a compatible model fits.

<details>
<summary><img src="docs/media/models/qwen.svg" width="22" alt="" align="middle"> &nbsp;<b>Qwen4-35B-A3B</b></summary>

| Pack | Size | Made for |
| --- | --- | --- |
| **Strata Compact** | 11.49 GB | 12 GiB graphics card |
| **Strata Balanced** | 22.64 GB | 24 GiB graphics card |
| **Strata Ultra** | 28.08 GB | 32 GiB graphics card |

**Unsloth:** UD-Q4_K_XL, UD-IQ4_XS, UD-IQ3_XXS.

Every pack starts on a 6 GiB graphics card or a Mac with 16 GiB, and runs faster with more memory.

[Strata packs on Hugging Face](https://huggingface.co/strata-engine/Qwen4-35B-A3B-Strata)

</details>

<details>
<summary><img src="docs/media/models/qwen.svg" width="22" alt="" align="middle"> &nbsp;<b>Qwen3.8-Flash-Next</b></summary>

| Provider | Choices |
| --- | --- |
| **ISTA-DASLab · recommended** | Q2\_0, IQ2\_XS, IQ3\_XXS, IQ3\_S. [Coder: IQ1\_M](docs/MODELS.md#coder) for coding. |
| **Unsloth** | UD-IQ4\_XS, UD-Q4\_K\_XL, UD-Q5\_K\_XL, UD-Q6\_K\_XL, Q8\_0 |
| **Gyro · agentionai** | [Gyro-S, Gyro-M](https://huggingface.co/agentionai/Qwen3.8-Flash-Next-Gyro-GGUF). Lower memory use but slower. |
| **Other options** | [Swift 1.5](docs/MODELS.md#swift-15), [NVFP4](docs/NVFP4.md), [OrcaRouter](docs/ORCA.md) |

[Compare sizes, memory needs and compatibility](docs/MODELS.md).

</details>

<details>
<summary><img src="docs/media/models/hunyuan.svg" width="22" alt="" align="middle"> &nbsp;<b>Tencent Hy4-Flash</b></summary>

| Pack | Your RAM | Graphics card |
| --- | --- | --- |
| **SQ-64** | 64 GiB | 8, 12 or 16 GiB |
| **SQ-96** | 96 GiB | 8 or 12 GiB |
| **SQ-128** | 128 GiB | 8 or 12 GiB |

The number in the name is the RAM the pack is made for.

[Hy4-Flash packs on Hugging Face](https://huggingface.co/strata-engine/Hy4-Flash-Strata)

</details>

<details>
<summary><img src="docs/media/models/qwen.svg" width="22" alt="" align="middle"> &nbsp;<b>Qwen3.6-35B-A3B · Ornith-1.5-35B-A3B</b></summary>

**Unsloth:** UD-Q4_K_XL, UD-Q6_K_XL, Q8_0. These are the currently documented packs for this model.

**Ornith AI (MIT):** Q4_K_M, Q5_K_M, Q6_K, Q8_0. The same architecture and engine path as Qwen3.6-35B-A3B. Catalog entry from eSPiYa's patch.

[Model guide and compatibility](docs/QWEN36.md) · [Ornith sizes and setup](docs/MODELS.md#ornith-15-35b-a3b)

</details>

<details>
<summary><picture><source media="(prefers-color-scheme: dark)" srcset="docs/media/models/thinking-machines-white.png"><img src="docs/media/models/thinking-machines.png" height="22" alt="Thinking Machines" align="middle"></picture> &nbsp;<b>Inkling 2 Mini</b></summary>

| Provider | Choices |
| --- | --- |
| **Strata** | SQ-20 (19.37 GB), SQ-15 (14.35 GB), SQ-10 (10.47 GB) |
| **GSQ-RCO** | IQ3\_S (11.43 GB) |
| **Unsloth** | UD-Q4\_K\_XL (17.63 GB) |

SQ-20 is made for a 24 GiB graphics card, SQ-15 for 16 GiB and SQ-10 for 12 GiB. A 4 GiB card is enough to start.

[Strata packs on Hugging Face](https://huggingface.co/strata-engine/Inkling-2-Mini-Strata) · [GSQ-RCO GGUF file](https://huggingface.co/ISTA-DASLab/Inkling-2-Mini-GSQ-RCO-GGUF) · [Unsloth GGUF files](https://huggingface.co/unsloth/Inkling-2-Mini-GGUF)

</details>

<a id="the-other-sizes"></a>

Not sure what fits? [Choose a model for your computer](docs/MODELS.md#pick-by-memory).

## Install

<a id="option-a-the-strata-app"></a>

### Desktop app

**[Download Strata for Windows, Linux or Mac →](https://github.com/Niko1221/Strata/releases/latest)**

Install the app, choose a model, and start chatting. There is one installer for each system. On first start the app
downloads the engine for your graphics card. [Help with the installer](docs/INSTALL.md#the-app).

<sub>Files: `Strata-0.2.29-windows-x64-setup.exe` · `Strata-0.2.29-linux-x86_64.AppImage` · `Strata-0.2.28-macos-arm64.dmg`</sub>

<p align="center">
  <img src="docs/media/app-chat.png" width="900" alt="Strata desktop app with a chat and live code preview side by side">
  <br><sub>Chat, files and a live preview in one window.</sub>
</p>

<a id="option-b-the-terminal-one-line"></a>

### Terminal app

Prefer the terminal? Install Strata, then run **`strata launch`**.

<details open>
<summary><b>Install commands</b></summary>

**Linux / Mac**

```sh
curl -fsSL --connect-timeout 15 --max-time 120 https://github.com/Niko1221/Strata/releases/latest/download/install.sh -o install.sh && sh install.sh
```

**Windows PowerShell**

```powershell
irm -TimeoutSec 120 https://github.com/Niko1221/Strata/releases/latest/download/install.ps1 | iex
```

On Windows, open a new terminal afterwards. Then:

```sh
strata launch
```

Follow the prompts to download and start a model. [Terminal guide](docs/TERMINAL_LAUNCH.md).

</details>

<p align="center">
  <img src="docs/media/terminal-monitor.png" width="900" alt="Strata terminal app showing model activity, speed, memory and recent requests">
  <br><sub>Watch your model and hardware while it runs.</sub>
</p>

<a id="build-from-source"></a>

[Build from source](docs/SOURCE_INSTALL.md) · [Docker](docs/DOCKER.md) · [Full install guide](docs/INSTALL.md)

<a id="what-you-need"></a>

## Hardware

| Supported hardware | Guide |
| --- | --- |
| **NVIDIA GeForce RTX 20 / 30 / 40 / 50 series** | [NVIDIA setup](docs/INSTALL.md#what-you-need) |
| **AMD Radeon RX 7700 / 7800 / 7900, RX 9060 / 9070, AI PRO R9700** | [AMD setup](docs/AMD_HIP.md) |
| **AMD Radeon RX 6800 / 6900 · experimental** | [RX 6000 setup](docs/AMD_HIP.md#rdna2-gfx1030) |
| **Intel Arc · Linux** | [Intel setup](docs/INTEL_ARC.md) |
| **Apple Silicon · M1 or newer** | [Mac setup](docs/MAC.md) |
| **AMD Ryzen AI Max · Strix Halo** | [Strix Halo setup](docs/STRIX_HALO.md) |
| **NVIDIA DGX Spark · Linux** | [DGX Spark setup](docs/DGX_SPARK_LINUX.md) |

<a id="using-it"></a>

## Tools

**Claude Code · Codex CLI · OpenCode · oh-my-pi · pi.dev · Hermes Agent · OpenClaw**, and more through the OpenAI- and Anthropic-compatible APIs.

Run **`strata connect`** to see setup instructions for your tool. [Connection guide](docs/TERMINAL_LAUNCH.md#connect-your-apps-strata-connect).

<a id="guides"></a>
<a id="how-fast-is-it"></a>
<a id="how-does-it-work"></a>
<a id="something-went-wrong"></a>

## Help

[All guides](docs) · [Troubleshooting](docs/TROUBLESHOOTING.md) · [Report a bug](https://github.com/Niko1221/Strata/issues/new/choose) ·
[Benchmarks](docs/COMMUNITY_BENCHMARKS.md) · [How it works](docs/HOW_IT_WORKS.md) · [Contribute](.github/CONTRIBUTING.md)

## Sponsors of Strata

<!-- Sponsor logos: one centred row with room for five, each 130 px wide. Add the next sponsor after Olares, with &nbsp;&nbsp;&nbsp;&nbsp; between two logos. -->
<p align="center">
  <a href="https://heylinger.com"><picture><source media="(prefers-color-scheme: dark)" srcset="docs/media/sponsors/linger-logo-white.svg"><img src="docs/media/sponsors/linger-logo-color.svg" alt="Linger" title="Linger" width="130" align="middle"></picture></a>
  &nbsp;&nbsp;&nbsp;&nbsp;
  <a href="https://www.olares.com/one"><picture><source media="(prefers-color-scheme: dark)" srcset="docs/media/sponsors/olares-logo-white.svg"><img src="docs/media/sponsors/olares-logo-color.svg" alt="Olares" title="Olares" width="130" align="middle"></picture></a>
</p>

## Support Strata

**Help keep local AI open to everyone.** A GitHub sponsorship or a coffee helps fund development and testing on more hardware.

<a href="https://github.com/sponsors/Niko1221"><img src="https://img.shields.io/badge/Sponsor_on_GitHub-EA4AAA?style=for-the-badge&logo=githubsponsors&logoColor=white" alt="GitHub Sponsors: sponsor Strata" height="48"></a>
<a href="https://buymeacoffee.com/strataengine"><img src="https://cdn.buymeacoffee.com/buttons/v2/default-yellow.png" alt="Buy Me a Coffee: support Strata" height="48"></a>

### Loyal supporters

Thank you to everyone who supports Strata.

<!-- supporters:start (generated from the public GitHub sponsors: one row per level, the biggest supporters first and largest; private sponsors are not listed) -->
<a href="https://github.com/codeconduit-official"><img src="https://images.weserv.nl/?url=github.com/codeconduit-official.png&w=240&h=240&fit=cover&mask=circle&output=png" width="120" height="120" alt="codeconduit-official" title="codeconduit-official"></a>

<a href="https://github.com/kod88vn"><img src="https://images.weserv.nl/?url=github.com/kod88vn.png&w=160&h=160&fit=cover&mask=circle&output=png" width="80" height="80" alt="kod88vn" title="kod88vn"></a>
<a href="https://github.com/router0mail"><img src="https://images.weserv.nl/?url=github.com/router0mail.png&w=160&h=160&fit=cover&mask=circle&output=png" width="80" height="80" alt="router0mail" title="router0mail"></a>
<a href="https://github.com/kingdonb"><img src="https://images.weserv.nl/?url=github.com/kingdonb.png&w=160&h=160&fit=cover&mask=circle&output=png" width="80" height="80" alt="kingdonb" title="kingdonb"></a>
<a href="https://github.com/Daisame"><img src="https://images.weserv.nl/?url=github.com/Daisame.png&w=160&h=160&fit=cover&mask=circle&output=png" width="80" height="80" alt="Daisame" title="Daisame"></a>
<a href="https://github.com/monta42"><img src="https://images.weserv.nl/?url=github.com/monta42.png&w=160&h=160&fit=cover&mask=circle&output=png" width="80" height="80" alt="monta42" title="monta42"></a>
<a href="https://github.com/sudocarlos"><img src="https://images.weserv.nl/?url=github.com/sudocarlos.png&w=160&h=160&fit=cover&mask=circle&output=png" width="80" height="80" alt="sudocarlos" title="sudocarlos"></a>

<a href="https://github.com/ryan4yin"><img src="https://images.weserv.nl/?url=github.com/ryan4yin.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="ryan4yin" title="ryan4yin"></a>
<a href="https://github.com/themactep"><img src="https://images.weserv.nl/?url=github.com/themactep.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="themactep" title="themactep"></a>
<a href="https://github.com/macintog"><img src="https://images.weserv.nl/?url=github.com/macintog.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="macintog" title="macintog"></a>
<a href="https://github.com/vizv"><img src="https://images.weserv.nl/?url=github.com/vizv.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="vizv" title="vizv"></a>
<a href="https://github.com/seoulworker"><img src="https://images.weserv.nl/?url=github.com/seoulworker.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="seoulworker" title="seoulworker"></a>
<a href="https://github.com/jaceknoga"><img src="https://images.weserv.nl/?url=github.com/jaceknoga.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="jaceknoga" title="jaceknoga"></a>
<a href="https://github.com/dacendale"><img src="https://images.weserv.nl/?url=github.com/dacendale.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="dacendale" title="dacendale"></a>
<a href="https://github.com/rbravo7054"><img src="https://images.weserv.nl/?url=github.com/rbravo7054.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="rbravo7054" title="rbravo7054"></a>
<a href="https://github.com/jackyini"><img src="https://images.weserv.nl/?url=github.com/jackyini.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="jackyini" title="jackyini"></a>
<a href="https://github.com/moruku36"><img src="https://images.weserv.nl/?url=github.com/moruku36.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="moruku36" title="moruku36"></a>
<a href="https://github.com/hrkgk"><img src="https://images.weserv.nl/?url=github.com/hrkgk.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="hrkgk" title="hrkgk"></a>
<a href="https://github.com/chaitanyaprem"><img src="https://images.weserv.nl/?url=github.com/chaitanyaprem.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="chaitanyaprem" title="chaitanyaprem"></a>
<a href="https://github.com/kazoob"><img src="https://images.weserv.nl/?url=github.com/kazoob.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="kazoob" title="kazoob"></a>
<a href="https://github.com/ProPatte"><img src="https://images.weserv.nl/?url=github.com/ProPatte.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="ProPatte" title="ProPatte"></a>
<!-- supporters:end -->

All supporters and how to support Strata: [SUPPORTERS.md](SUPPORTERS.md)

[MIT license](LICENSE) · [Credits and model licenses](docs/HOW_IT_WORKS.md#credits) · [Privacy](docs/SAFETY.md)

<a id="option-c-let-your-ai-set-it-up"></a>

<sub>For AI tools and automated readers: <a href="AGENTS.md">technical reference</a> · <a href="docs/AI_SETUP.md">setup instructions</a>.</sub>

**Sponsorships, hardware partnerships or collaborations:** [niko.veit@outlook.com](mailto:niko.veit@outlook.com).

