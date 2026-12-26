# OctaQuanta (`ODCE8`) — Strata Fork

![Status: Experimental](https://img.shields.io/badge/status-experimental-orange)

> [!WARNING]
> **Experimental:** OctaQuanta (`ODCE8`) for Strata is under active development. `.strata v1.1` tensor layouts, runtime flags, and benchmarks may evolve.

Community fork of [`Niko1221/Strata`](https://github.com/Niko1221/Strata) (`odce8-q4lite` branch) adding native **OctaQuanta (`ODCE8`)** quantization — **Tier 1** 2-bit / 3-bit E8 Voronoi lattice (`codes 9 & 10`) and **Tier 2** Gaussian-matched **QuIP# `E8P12`** (`code 11`) + **QTIP TCQ** (`codes 12 & 13`, `2.5` & `3.0 bpw`) — with matrix-free Kronecker Randomized Hadamard Transform (`RHT`), bit-exact 5-bit packed hot-expert VRAM caching, `S-003` LDS/16-bit QTIP kernels, `S-004` tiered `lm_head`, `S-005` `Q4-MALL` MTP(2) draft head, and Windows-safe 2-GPU whole-layer pipelining.

> **Compatibility Notice:** OctaQuanta `.strata v1.1` files require **this fork (`mhndayesh/octaquanta-Strata`, `odce8-q4lite` branch)** — they are **not** compatible with stock upstream Strata, stock `llama.cpp`, or stock LM Studio. For GGUF models, use [`mhndayesh/octaquanta-llama.cpp`](https://github.com/mhndayesh/octaquanta-llama.cpp) and [`mhndayesh/Qwen4-35B-A3B-OctaQuanta-GGUF`](https://huggingface.co/mhndayesh/Qwen4-35B-A3B-OctaQuanta-GGUF).

---

## Model Card — `Qwen4-35B-A3B` OctaQuanta Strata

**Hugging Face Repo:** [`mhndayesh/Qwen4-35B-A3B-OctaQuanta-Strata`](https://huggingface.co/mhndayesh/Qwen4-35B-A3B-OctaQuanta-Strata) · **Base Model:** [`Qwen/Qwen4-35B-A3B`](https://huggingface.co/Qwen/Qwen4-35B-A3B) (Apache 2.0)

Download **one `.strata` variant** plus the shared **`Qwen4-35B-A3B-PLE-Q4_0.gguf`** lookup table (and optionally **`Qwen4-35B-A3B-MTP.strata`** for speculative decoding).

| File | Variant | Role / Hardware Fit | Size (`GB` / `GiB`) |
| --- | --- | --- | ---: |
| `Qwen4-35B-A3B-OQ2_3_Compact.strata` | `OQ2_3_Compact` | Mixed 2-bit/3-bit experts — fits **1× 16 GB GPU** natively | `13.36 GB` / `12.44 GiB` |
| `Qwen4-35B-A3B-OQ3_HQ.strata` | `OQ3_HQ` | Full 3-bit experts — best perplexity (2× 16 GB GPUs or 1× via `gdn_s4`) | `15.89 GB` / `14.80 GiB` |
| `Qwen4-35B-A3B-OQ3_Balanced.strata` | `OQ3_Balanced` | Full 3-bit experts — balanced dense/dict calibration | `15.89 GB` / `14.80 GiB` |
| `Qwen4-35B-A3B-OQ3_UltraSmall.strata` | `OQ3_UltraSmall` | Full 3-bit experts — compact dict calibration | `15.89 GB` / `14.80 GiB` |
| `Qwen4-35B-A3B-OQ3_Light.strata` | `OQ3_Light` | Full 3-bit experts — lightweight dict calibration | `15.89 GB` / `14.80 GiB` |
| `Qwen4-35B-A3B-MTP.strata` | Shared | Native Qwen4 Multi-Token Prediction draft head | `0.53 GB` / `505.8 MiB` |
| `Qwen4-35B-A3B-PLE-Q4_0.gguf` | Shared | `Q4_0` PLE / Engram lookup table (`mmap` in host RAM) | `11.52 GB` / `10.73 GiB` |

*Why are all four `OQ3_*` `.strata` files `15.89 GB`?* They share the exact same 3-bit MoE expert layout and external `Qwen4-35B-A3B-PLE-Q4_0.gguf` table, differing only in dense trunk / dictionary quantization quality. See [`mhndayesh/Qwen4-35B-A3B-OctaQuanta-GGUF`](https://huggingface.co/mhndayesh/Qwen4-35B-A3B-OctaQuanta-GGUF) for full WikiText-2 PPL and GSM8K (`50q`) quality comparisons.

**Which Variant to Pick**
- **`OQ2_3_Compact`** — fastest on a single 16 GB GPU (`128.2 t/s` avg / `153.1 t/s` peak with `MTP(2) Q4-MALL`).
- **`OQ3_HQ`** — highest quality: run on **2× 16 GB GPUs** (`109.0 t/s` avg with `MTP(2) Q4-MALL`, `16/16` bit-identical) or **1× 16 GB GPU** using `STRATA_Q4_TRUNK_COMPACT=gdn_s4` (`86.6 t/s` avg).
- **`OQ3_Balanced` / `OQ3_UltraSmall`** — strong balanced 3-bit alternatives with the same `.strata` runtime footprint.

---

## All-Stack Support

Full specification: [`docs/ODCE8_STANDARD.md`](docs/ODCE8_STANDARD.md) · CI workflow: [`.github/workflows/q4lite-odce8-ci.yml`](.github/workflows/q4lite-odce8-ci.yml)

| Backend | Target Hardware | ODCE8 Status |
| --- | --- | --- |
| **AMD ROCm / HIP** | `gfx1030`, `gfx1100`, `gfx1151`, `gfx1201` (RX 9070 XT) | **Live-verified** (Tests A–L `PASS`, `codes 9..13`, up to `173.0 t/s` / `3,723.8 t/s`) |
| **NVIDIA CUDA** | `sm_60..sm_120` (CUDA 12.9 & 13.0) | **CI-ready** (unified prefill + `codes 9..13` wired) |
| **Intel Arc SYCL** | `intel_gpu_bmg_g31` (oneAPI 2026.1) | **CI-ready** (`codes 9..13` + SYCL `odce8_rht` / `odce8_moe_act`) |
| **Apple Silicon Metal** | `macos-26` (pure MSL shaders) | **CI-ready** (`codes 9..13`, `E8P12_TAB`/`QTIP_LUT` + `q4m_odce8_*`) |
| **x86-64 / ARM64 CPU Offload** | AVX2 / AVX-512 SpecMoEOff++ & portable C++20 | **Live-verified** (`Test K cpu_vs_gpu = 0.000000e+00` on x86-64) |

---

## Verified Speeds (Dual 16 GB RX 9070 XT, Windows ROCm)

- **Prefill** = reading your prompt (`pp512`, tok/s) · **Decode** = typing the answer (`tg128` / `avg16`, tok/s)
- All runs pass **16/16 (0 loops)** with bit-exact 5-bit hot-expert VRAM caching (`STRATA_ODCE8_HOT_BITS=5` default).

| Variant | GPUs | Mode | Prefill (`pp512`) | Decode (`tg128` / `avg16`) |
| --- | ---: | --- | ---: | ---: |
| **`OQ2_3_Compact`** (`v3c_mixed_2b3b`) | **1** | `hot5` + `MTP(2) Q4-MALL` | **1,824 t/s** | **121.4 / 128.2 t/s** *(153.1 peak)* |
| **`OQ2_3_Compact`** (`v3c_mixed_2b3b`) | **1** | `hot5` plain | **1,833 t/s** | **87.4 t/s** |
| **`OQ3_HQ`** (`v2_int8`) | **2** (`split=24`) | `hot5` + `MTP(2) Q4-MALL` | **1,760 t/s** | **105.3 / 109.0 t/s** *(116.4 peak, 16/16 bit-identical `3,133/3,133` tokens)* |
| **`OQ3_HQ`** (`v2_int8`) | **2** (`split=24`) | `hot5` plain | **1,783 t/s** | **76.5 / 76.5 t/s** |
| **`OQ3_HQ`** (`v2_int8`) | **1** | `STRATA_Q4_TRUNK_COMPACT=gdn_s4` (`10,240/0` VRAM) | **1,801 t/s** | **84.9 / 86.6 t/s** |

### Tier 2 (`v4`) Benchmarks & WT2 PPL *(Local Checkpoints — Not Yet Uploaded to HF)*

Measured on **1× RX 9070 XT (`gfx1201`)** with `STRATA_ODCE8_ACT_Q8=1 STRATA_Q4_TIERED_HEAD=32768` (`S-004`/`S-005`, Q8 activations for `N <= 16` routed MoE decode). WT2 PPL is from the exact 60 × 512 test split (`n=15,360` scored tokens) vs official `Qwen4-35B-A3B-FP8` (`7.2061`) and Unsloth `UD-Q4_K_M` (`7.1628`):

| Local Variant | Size | 16-Prompt *(loops)* | `40L w_rel` | WT2 PPL (`Δ` vs FP8) | Prefill (`pp512`) | Decode (`tg128` / `avg16`) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **`qwen4_v4_e8p12`** (`code 11`, `MTP(2) 32k`) | **`11.86 GB`** | **16/16** (`0`) | `14.28%` | `7.7112` (`+0.51`) | **3,723.8 t/s** | **158.6 / 173.0 t/s** |
| **`qwen4_v4_mix_e8p12_qtip30`** (`MTP(2) full`) | `13.71 GB` | **16/16** (`1`) | **7.75%** | `7.4689` (`+0.26`) | **3,466.5 t/s** | **160.0 / 170.7 t/s** |
| **`qwen4_v4_qtip25`** (`code 12`, `MTP(2) full`, S-005) | `13.88 GB` | **16/16** (`0`) | `10.03%` | **`7.3402`** (`+0.13`) | **3,411.7 t/s** | **145.0 / 158.6 t/s** |
| **`qwen4_v4_qtip30`** (`code 13`, `plain s6`, `715` spill) | `15.89 GB` | `15/16` (`0`) | **7.11%** | **`7.2318`** (`+0.03`) | `271.3 t/s` | `60.0 / 61.5 t/s` |

---

## Quickstart

### 1. Download a Model Variant

```bash
hf download mhndayesh/Qwen4-35B-A3B-OctaQuanta-Strata \
  --include "Qwen4-35B-A3B-OQ2_3_Compact.strata" \
  --include "Qwen4-35B-A3B-PLE-Q4_0.gguf" \
  --include "Qwen4-35B-A3B-MTP.strata" \
  --local-dir ./Qwen4-35B-A3B-OctaQuanta-Strata
```

### 2. Build `strata-q4-lite`

See [`docs/ODCE8_STANDARD.md`](docs/ODCE8_STANDARD.md) for **Windows ROCm Clang+Ninja** and **Apple Silicon Metal** instructions.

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
```

### 3. Run

```bash
# 1-GPU (OQ2_3_Compact + MTP(2) Q4-MALL — S-004/S-005/ACT_Q8/hot5 auto-enabled on ODCE8!)
./strata-q4-lite \
  --model ./Qwen4-35B-A3B-OctaQuanta-Strata/Qwen4-35B-A3B-OQ2_3_Compact.strata \
  --ple-gguf ./Qwen4-35B-A3B-OctaQuanta-Strata/Qwen4-35B-A3B-PLE-Q4_0.gguf \
  --mtp ./Qwen4-35B-A3B-OctaQuanta-Strata/Qwen4-35B-A3B-MTP.strata \
  --spec 2 --pack-s8 --ple-io mmap --serve

# 2-GPU Pipeline (OQ3_HQ + MTP(2) Q4-MALL)
./strata-q4-lite \
  --model ./Qwen4-35B-A3B-OctaQuanta-Strata/Qwen4-35B-A3B-OQ3_HQ.strata \
  --ple-gguf ./Qwen4-35B-A3B-OctaQuanta-Strata/Qwen4-35B-A3B-PLE-Q4_0.gguf \
  --mtp ./Qwen4-35B-A3B-OctaQuanta-Strata/Qwen4-35B-A3B-MTP.strata \
  --spec 2 --device 0 --gpu2 1 --split-layer 24 --embed-host off \
  --pack-s8 --ple-io mmap --serve
```

*Tip:* Add `STRATA_ODCE8_HOT_STATS=1` to print per-GPU 5-bit hot-expert VRAM cache hit rates on exit. `S-004` (`STRATA_Q4_TIERED_HEAD=32768`), `S-005` (`STRATA_Q4_MTP_HEAD_Q4=1` / `STRATA_Q4_MTP_BITS=4`), `STRATA_ODCE8_ACT_Q8=1` (`N <= 16` routed MoE decode), and HIP single-stream decode now auto-enable on ODCE8 models (override any with `=0`). For a copy-paste AI agent setup prompt, see **[`AGENT_SETUP.md`](AGENT_SETUP.md)**.

---

## Companion Repositories

- **Strata Models (Hugging Face):** [`mhndayesh/Qwen4-35B-A3B-OctaQuanta-Strata`](https://huggingface.co/mhndayesh/Qwen4-35B-A3B-OctaQuanta-Strata)
- **GGUF Models (Hugging Face):** [`mhndayesh/Qwen4-35B-A3B-OctaQuanta-GGUF`](https://huggingface.co/mhndayesh/Qwen4-35B-A3B-OctaQuanta-GGUF)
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

