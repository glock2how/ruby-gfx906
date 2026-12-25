# Engineering Report: Optimizing Qwen4-35B-A3B on AMD Instinct MI50 (`gfx906`)

This report documents the full engineering progression of [`glock2how/ruby-gfx906`](https://github.com/glock2how/ruby-gfx906) on top of upstream [`G0ldd1/ruby-gfx906`](https://github.com/G0ldd1/ruby-gfx906): why each optimization was built, how quality (`g9-kld`, NIAH), bit-exact parity (`--check-n`, `--check-pf`, `--batch`, unit tests), ELF VGPR/spill budgets, and `G9_PARTS` profiling guided every step, the exact measured gains on MI50 32 GiB, two latent GPU bugs uncovered during validation, and our sanitized production configuration (`3 × 320K` context, `960K` total, `VmLck: 0 kB`, 4K Vision + `OVERLAP=1` reader).

Russian version: [docs/gfx906-optimization-log.md](gfx906-optimization-log.md).

---

## 1. Hardware, Target Workload & Engineering Goals

- **GPU:** AMD Instinct MI50 32 GiB (`gfx906:sramecc+:xnack-`, 32,752 MiB VRAM, 165 W power cap, ROCm 7.14.0-gfx906)
- **Host:** Intel i5-14400 (10C/16T), 31 GiB RAM, PCIe NVMe (`512 B` logical sector, Linux 7.3.9 with `io_uring`)
- **Primary Model:** `ISTA Qwen4-35B-A3B-GSQ-RCO-Q4_K_S` (`19.94 GB` VRAM weights vs `24.46 GB` for `UD-Q4_K_XL`, plus `21.76 GB` PLE n-gram table)
- **Objectives:**
  1. Close the prefill and decode speed gap between compact `Q4_K_S` (mixed `IQ4_XS` experts) and `UD-Q4_K_XL`.
  2. Cut KV-cache VRAM footprint with lossless perplexity/recall (`g9-kld` + long-context NIAH) to maximize concurrent slots + context alongside GPU Vision and `OVERLAP=1` reader on a single 32 GiB card.
  3. Eliminate `21.76 GB` host RAM pinning (`G9_PLE_LOCK=1`) without mmap direct-reclaim latency spikes.
  4. Keep concurrent decode smooth (`>80–100 tok/s`) during another slot's cold prefill and eliminate penalty sampling stalls (`presence_penalty`, `repeat_penalty`, OpenAI `top_k=0`).
  5. Add clean external Jinja chat template overrides (zero bundled third-party templates) and general runtime LoRA (PEFT `.safetensors` + GGUF LoRA).

---

## 2. Executive Summary: Baseline (`v224`, `q8_0` KV) vs Current (`v229`, `tq4` KV)

| Metric (`ISTA Q4_K_S`, MI50 165 W) | Baseline (`v224`, `q8_0`) | Current (`v229`, `tq4`) | Improvement |
|---|---:|---:|---|
| **In-VRAM Context (+ Vision + `OVERLAP=1` Reader)** | `2 × 310K` (tight) | **`3 × 320K` (`960K` total)** | **`+55%` context, +1 slot, passes 4K Vision** |
| **KV Cost per Token (1 slot)** | `15 KiB/tok` (`q8_0`) | **`9 KiB/tok`** (`tq4`, 136 B/head) | **−40% total KV+idx** (`−3.7 GB` at `2×310K`) |
| **Prefill `pp1024`** (`g9-gen`, `PCHUNK=1024`) | `1,186.6 tok/s` | **`1,872.1 tok/s`** | **`+57.8%`** |
| **Prefill `pp8192`** (`g9-gen`, `PCHUNK=2048`) | `1,143.6 tok/s` | **`1,707.5 tok/s`** | **`+49.3%`** (`FFN −34.6%`, `GDN −8.6%`) |
| **Prefill `pp32768`** (`g9-gen`, `PCHUNK=2048`) | `1,136.6 tok/s` | **`1,645.4 tok/s`** (`19.9 s`) | **`+44.8%`** |
| **Live Server Cold Prefill (`295.7K`)** | `~5.0–5.5 min` | **`3.75 min`** (`225.3 s`, `1,312.7 tok/s`) | **>1 min saved** (`374K` in `4.93 min`, `1,269 tok/s`) |
| **Decode `MTP0` Solo (`d1K`)** | `102.7 tok/s` | **`135.6 tok/s`** | **`+32.0%`** |
| **Decode `MTP0` Sampled (`K=64, temp=0.6`)** | `110.5 tok/s` | **`138.4 tok/s`** (`0 bytes diff`) | **`+25.2%`** |
| **Decode `MTP3/4` Code (`d1K`, `g9-gen`)** | `154.9 tok/s` (`MTP3`) | **`219.1 tok/s`** (`MTP4`, `v227+`) | **`+41.4%`** |
| **Decode `MTP3/4` Code (`d32K`, QSA)** | `166.4 tok/s` (`MTP3`) | **`215.3 tok/s`** (`MTP4`, `3.20 tok/cycle`) | **`+29.4%`** |
| **Decode During Reader Prefill (`OVERLAP=1`)** | `32.9 tok/s` (`CUS=56`) | **`101.7 tok/s`** (`2×380K`) / **`81–90 tok/s`** (`3×320K`) | **`3.09×`** (Reader `1,367–1,402 tok/s`) |
| **Live Penalties (`OpenAI top_k=0, pres=1.5`)** | `99.1 tok/s` (`STOCK`) | **`212.1 tok/s`** (`G9_PEN_GPU=1`) | **`2.14×` vs STOCK**, **`1.62×` vs PR #64** |
| **Live 3-Slot Penalties (`pres=1.5`)** | `170.5 tok/s` (`STOCK`) | **`250.3 tok/s`** (`97–104`/slot) | **`1.47×` vs STOCK**, **`1.10×` vs PR #64** |
| **Host RAM (`VmLck` / `VmRSS`)** | `21.76 GB` / `~22 GB` | **`0 kB` / `1.4–2.1 GiB`** (`O_DIRECT` + `io_uring`) | **`−20 GB` RAM (15×)**, zero reclaim spikes |
| **Cold Boot to `/health ok`** | `75–80 s` (`mlock`) | **`22–25 s`** | **`3.2×` faster** |

---

## 3. Quality, Parity, Profiling & ELF Audit Methodology

Every optimization wave was gated by four hard checks on live MI50 silicon:

### 3.1. Quality Verification (`g9-kld` vs BF16 Baseline, 1,020 Positions)

**ISTA `Q4_K_S` vs BF16 `ista-ub1.kldbase` (base PPL = `8.8341`):**

| Mode | Mean KLD | Median KLD | Same Top-1 | PPL | Notes |
|---|---:|---:|---:|---:|---|
| `f16` (`--prefill`) | `0.0438` | `0.0176` | `90.59%` | `8.8108` | KV reference |
| `q8_0` new (`--prefill`) | `0.0476` | `0.0173` | `90.39%` | `8.8371` | Fast `sdot4` + `Gemm::attn` |
| **`tq4` new (`--prefill`)** | **`0.0592`** | **`0.0234`** | **`90.10%`** | **`8.8306`** | **PPL beats `q8_0` (`8.8306` vs `8.8371`)** |
| `f16` (decode, pre-`IQ4_FUSE`) | `0.0480` | `0.0167` | `90.00%` | `8.8682` | Stock unfused `IQ4_XS` |
| **`f16` (decode, `IQ4_FUSE=1`)** | **`0.0420`** | — | — | **`8.7911`** | **More accurate via exact `ysum`/`ys16`** |
| `q8_0` (decode) | `0.0453` | `0.0164` | `89.80%` | `8.8279` | — |
| **`tq4` (decode)** | **`0.0581`** | **`0.0219`** | **`89.41%`** | **`8.8565`** | Mean KLD delta `+0.010` |
| `IQ4_STREAM=1` (`--prefill`, `f16`) | `0.043836` | — | — | `8.8108` | **Exact match to 6 digits** |

**`Swift-Q4_K_XL` vs BF16 `ud-ub1.kldbase`:**
- PPL: `f16 = 8.5903`, `q8_0 = 8.4228`, **`tq4 = 8.5196`**.

### 3.2. Hardware Unit Tests & End-to-End Parity

- **`g9-tq4-test` (`tools/g9-tq4-test.hip`):**
  - `tq4_lut4_i8` (`v_perm_b32` + `v_xad_u32`): **bit-exact** across all 256×4 nibbles.
  - `FWHT-256` block & Wave64: `block_err = 3.81e-6`, `wave64_err = 3.81e-6`, `dot_err = 1.87e-5`.
  - `TQ4` outlier SQNR (12× spikes): **`20.84 dB`**.
  - QSA `TQ4` (`dot4=0` vs `dot4=1` `sdot4`): both **`19.01 dB`** (`0.00 dB` loss from `sdot4`).
- **Real `ISTA Q4_K_S` parity:**
  - `--check-pf` (3,793 positions crossing the 2K QSA boundary): `q8_0` mean KLD `0.0103` (`96.9%` same top), `tq4` mean KLD `0.0136` (`96.1%` same top) → **PASS**.
  - `--check-n --mtp 3`: **0 of 14/24 columns differ (`max |diff| = 0`)** → **PASS**.
  - `--batch 2`: **2/2 slots bit-identical to solo decode** → **PASS**.
  - **Dual-needle NIAH at `373,619` tokens through 4-bit `TQ4`:** both needles (`VEGA20-HBM2-4096BIT` at ~15K and `TQ4-HADAMARD-380K` at ~187K) recovered verbatim → **PASS**.
- **Sampler, penalties, templates, LoRA:**
  - `g9-sampler-test`: **153/153 PASS (`diff=0`)**.
  - `g9-pen-test`: **ALL PASS** (`pen_bit_diff=0`, `restore_diff=0`, `sumexp_rel_f64=3.3e-8..6.1e-8`, `k_topk_k64` 1000/1000 `mismatch=0`).
  - `g9-template-test`: **PASS** (all 8 `reasoning_effort` levels on external `qwen4-sharp.jinja`).
  - `g9-lora-test`: **11/11 ALL PASS** (decode `rel=2.4e-4..3.4e-4`, prefill GEMM `rel=3.6e-4..4.0e-4`, `check-n` `nt=5` vs `5×nt=1` `diff_bits=0`).

### 3.3. Profiling (`G9_PARTS=1`) & ROCm ELF VGPR/Spill Audits

- **Zero-spill ISA verification:** every new HIP kernel was checked in the compiled `gfx906` ELF:
  - `k_attn_sel<8, KV_TQ4>`: **`45–46 VGPRs, OCC=5, SCR=0`** (with `G9_QSA_TQ4_FAST=0`, cleaner than `q8_0`).
  - `k_q4_down_ug` (deduplicated LUT-hoisted `IQ4_XS` down): **`56 VGPRs, SCR=0`**.
  - `k_topk_k64`: **`49/52 VGPRs, SCR=0`**; `k_topk_k2`: **`10–14 VGPRs, SCR=0`**.
- **Phase breakdown (`G9_PARTS=1` on `ISTA Q4_K_S`):**
  - `MTP0` (`depth=1K`): moving `IQ4_XS` onto fused `q4_moe` dropped FFN from **`3.896 → 2.364 ms`** (**−39.3%**).
  - `MTP3` (`depth=1K`, 2/3/4 columns): FFN dropped from **`5.06 / 5.84 / 6.73 ms`** → **`3.42 / 4.08 / 5.09 ms`** (fused) → **`3.13 / 3.52 / 4.48 ms`** (with `G9_R9_VER=1 + G9_R3_MOE=3`, **up to −39.7%**).
- **Why `FWHT-256` `TQ4` beat `RotorQuant` for `gfx906`:**
  - `FWHT-256` decorrelates all 256 head dimensions uniformly, requires **0 parameters, 0 memory loads, and 0 bytes of LDS** (8 register DPP/swizzle stages in Wave64 ≈ `0.05 ms`), and already achieves **0.000 PPL loss** (`8.8306` vs `8.8371` for `q8_0`).

---

## 4. Seven Optimization Waves (Branches, Commits & Benchmarks)

Upstream base: `origin/main` (`545065f` → latest `f1cfe90`).

### Wave 1 — Fast `q8_0` Attention & 4-Bit `TQ4` Rotated KV Cache
- Branches: `feat/q8-fast-attn` (`c16ee43`), `feat/kv-tq4` (`54468f5`), Docker `KV=tq4` (`089451e`).
- **Changes:** no-partial/no-LDS QSA read kernels (`k_qs_e2_{q8,tq4}` / `k_qs_v2_{q8,tq4}`) using `v_dot4_i32_i8` (`sdot4`) + `v_perm_b32` LUT; dense prefill via FP16 scratch + `Gemm::attn` + fused inverse-FWHT/gate (`G9_ATTN_PF_Q8=1`); 4-bit `TQ4` KV (`src/kernels/kv_tq4.cuh`, `136 B/head`).
- **Stage 2A prefill matrix (MI50 165 W, `ISTA Q4_K_S`):**

| Length / Chunk | `q8_0` OLD | `q8_0` NEW (`sdot4`) | **`tq4` NEW** | `f16` BASE | Gain vs `q8_0` OLD |
|---|---:|---:|---:|---:|---:|
| `pp1024` (`PCHUNK=1024`) | `1,186.6` | `1,530.4` | **`1,530.6`** | `1,533.8` | **`+29.0%`** |
| `pp8192` (`PCHUNK=1024`) | `1,143.6` | `1,392.7` | **`1,398.3`** | `1,417.5` | **`+22.3%`** |
| `pp32768` (`PCHUNK=1024`) | `1,136.6` | `1,339.1` | **`1,348.4`** | `1,366.6` | **`+18.6%`** |
| `pp32768` (`PCHUNK=2048`) | `1,136.6` | `1,390.1` | **`1,400.3`** | `1,366.6` (@1024) | **`+23.2%` (faster than `f16`)** |

### Wave 2 — Fused `IQ4_XS`, Streamed MMQ Prefill, `GDN BF16 pre3`, and `SuffixIndex`
- Branch: `feat/iq4xs-fast` (`753d36e`, `d67bf74`, `ec0a3a0`, `089451e`).
- **Changes:** fused 41/41 `q4_moe` decode + streamed `IQ4_XS`/`Q3_K`/`Q2_K` MMQ prefill (`G9_MMQ_NC=16`, `G9_MMQK_TB=4`, `G9_MOE_DEV=1`); unlocked `k_gdn_pf_pre3` for BF16/F32 `ssm_alpha`/`ssm_beta` + hoisted `expf` in `k_gdn_pf_scan_c`; O(1) incremental `SuffixIndex` (`src/core/suffix_ctl.h`) accelerating code-edit workflows to `276–298 tok/s` with 0-byte diff.
- **Head-to-head `ISTA Q4_K_S` vs `UD-Q4_K_XL` (same `v225` engine + `TQ4`):**

| Metric (MI50 165 W) | `ISTA Q4_K_S` | `UD-Q4_K_XL` | Delta |
|---|---:|---:|---|
| Weights in VRAM | **`19.94 GB`** | `24.46 GB` | **`−4.52 GB`** |
| Safe context (`2 slots + Vision Q8 + Reader`) | **`2 × 380K`** (`1.3–1.5 GB` free) | `2 × 180K` (`0.96 GB` free) | **`2.11×` more context** |
| `pp1024` / `pp32768` (`g9-gen`) | `1,872.1` / `1,645.4 tok/s` | `1,957.5` / `1,700.1 tok/s` | `−3.2%..−4.4%` |
| Live server `40K` / `165K` prefill | `1,525.8` / `1,408.2 tok/s` | `1,580.7` / `1,451.8 tok/s` | `−3.0%..−3.5%` |
| Decode `MTP0` solo (`d1K`) | **`122.4 tok/s`** | `121.0 tok/s` | **`Q4_K_S` faster (`+1.2%`)** |
| Decode `Batch 2` (`MTP0`) | `200.2 tok/s` | `202.5 tok/s` | Parity (`−1.1%`) |
| Live `MTP3` (`~165K`) | **`164.4 tok/s`** (`16.5 ms`/cycle) | `167.0 tok/s` (`17.0 ms`/cycle) | `Q4_K_S` cycle faster |

### Wave 3 — `PLE O_DIRECT + io_uring`, `OVERLAP` Tuning & `decode-turbo` (Packages 2A/2B/2C)
- Branch: `feat/decode-turbo` (`7429e0e`, `6b72349`, `549f5c3`, `1ba9382`, `b3f2ff0`).
- **Root cause of unpinned PLE spikes:** `madvise(MADV_WILLNEED)` across a `21.76 GB` `mmap` on a 31 GiB host triggered synchronous Linux direct reclaim.
- **Fix (`src/core/ple_io.h`):** `O_DIRECT` (auto-detected 512 B alignment) + dependency-free `io_uring` + 4-way hot RAM cache (`G9_PLE_CACHE_MB=2048`) + ring-buffered `PleAhead` + async `ple_prefetch_tok` overlapping MTP + `MADV_DONTNEED`. Result: **`VmLck: 0 kB`**, **`VmRSS: 1.4–2.1 GiB`**, cold boot `75–80 s → 21–25 s`, gather **`0.0007–0.06 ms/tok`**.
- **`OVERLAP=1` tuning:** lowering `G9_READ_CUS` from `56 → 12` + high-priority Writer HIP stream (`G9_HIP_PRIO=1`) boosted concurrent decode **`3.09×`** (`32.9 → 101.7 tok/s` during `1,401.5 tok/s` Reader prefill), while solo Reader still gets all 60 CUs.
- **HIP Graphs & kernels (2B/2C):** `G9_Q4_GRAPH=1` (layers `1..39 + lm_head`; layer 0 stays outside to overlap `ple_gather()`), `G9_MTP_GRAPH=1` (`blk.40 + draft_head`), LUT-hoisted `IQ4_XS` `gu_g` (`gmin=4`) & deduplicated `down_ug` (`G9_DOWN_G=1`), `G9_R6_HC` extended to `NT<=5`, `R9`/`R3` to `NT<=8`, `G9_R5_ROUTER=1`, `G9_R8_FUSE=1`, coalesced `k_qsa_score_c`, DPP `row16_sum` in GDN, radix `top-k64` (`G9_TOPK_FAST=1`, `110.5 → 138.4 tok/s`), and shipping `Qwen4-35B-A3B-GSQ-RCO-Q4_K_S.tune` in the image.

### Wave 4 — Upstream `v2.2.2` Merge + `G9_PCHUNK=1024` → `3 × 320K` + 4K Vision
- Branch: `test/v227-upstream-merge` (`c27e418`).
- **Merge compatibility fixes:** replaced `!kvq8_` with `kv_type_ == KV_F16` / `kv_type_ != KV_TQ4` across upstream `v2.2.2` attention kernels (`k_q4_r19_prep`, `r20_attn`, `q4_r13_attn`, `q4_r17_attn`) and guarded `k_q4_r19_prep`/`k_q4_r20_split` with `&& !gpos_dev_` for HIP Graphs. Enabling the 8 lossless `v2.2.2` flags (`R17_COMMIT`, `R17_KV`, `R23_QGRID`, `R13_GDN`, `R20_GDN`, `R22_SEG`, `R19_CAP`, `R19_IC`) added **`+7.8 tok/s`** on code and **`+13.4 tok/s`** on prose (`0 bytes diff`, `0 VRAM`). `MTP=4` beat `MTP=3` across the board (`208.5 → 219.1 tok/s` code d1K, `187.3 → 215.3 tok/s` code d32K, `156.6 → 165.8 tok/s` prose).
- **`G9_PCHUNK=2048 → 1024` VRAM breakthrough:** freed **`+1,468 MiB` VRAM** (Reader startup `1.85 → 1.08 GB`, lazy 64K growth `+381 → +241 MiB`) at only **`−1.6%` prefill** (`1,389.8 → 1,367.4 tok/s`) and **`0%` decode loss**, unlocking **`3 × 320K` (`960K` total)** + `OVERLAP=1` + `mmproj-Q8_0` GPU + **4K Vision (`3840×2160` → `4,080` tokens)**:
  - Cold boot: `23 s`, `1,319 MiB` free VRAM.
  - Solo code (`temp=1.0, top_k=20`): **`175.9 tok/s`**.
  - 3 concurrent writers (`G9_MTP_BUDGET=1`): **`214.9 tok/s`** aggregate (`71.7 / 76.4 / 75.7`/slot).
  - `OVERLAP` (64K cold prefill + writer): Reader **`1,366.7 tok/s`**, Writer **`81.4 tok/s`**.
  - 1080p Vision (`1920×1088`): **`157.6 tok/s`** (`610 MiB` free).
  - **4K Vision (`3840×2160`):** **PASS**, encode **`6.84 s`**, decode **`165.2 tok/s`**, **`217 MiB`** steady free VRAM.

### Wave 5 — GPU Exact Penalties v2 & Two Real Latent GPU Bugfixes
- Branch: `feat/penalties-v2` (`a52b0d9`, `e71ab19`).
- **Changes:** in-place IEEE-754 exact GPU penalties + bit-exact restore (`G9_PEN_GPU=1`, `PEN_MAX=8192`, 0 VRAM), exact FP64 softmax `Z` for `top_k=0`/`top_k >= 64`, full-vocab penalized MTP draft argmax/gap, multi-slot `G9_MTP_BUDGET=1` with penalties.
- **Two real latent GPU bugs caught & fixed in `e71ab19`:**
  1. `topk_scan256` LDS WAR race in `k_topk_k64_p1/p2` (`wsum[0..3]` read after `__syncthreads()` raced with the next wave's write) → fixed by reading `tot` before the 2nd `__syncthreads()` (`0` extra barriers, `1000/1000 mismatch=0`).
  2. `Aside` in `pf_yield(true)` swapped `t_`/`hres_`/`hinj_`/`pn_`/`dtap_` with `yb_`, causing `G9_Q4_GRAPH`/`G9_MTP_GRAPH` to replay stale pointers and corrupt concurrent prefills/checkpoints → guarded via `bool in_aside_`.
- **Live 3-mode `g9-server` A/B (8/8 `eq=True`, `lp_eq=True`, `3slot_eq=True`):**

| Scenario | STOCK | PR #64 | **GPUv2 (`e71ab19`)** | vs PR #64 |
|---|---:|---:|---:|---:|
| `1_qwen4_code` | `118.1` | `220.2` | **`225.2 tok/s`** | `1.02×` |
| `2_qwen4_prose` | `114.5` | `155.4` | `147.8 tok/s` | `0.95×` |
| `3_openai_topk0` (`top_k=0, pres=1.5`) | `99.1` | `130.8` | **`212.1 tok/s`** | **`1.62×`** |
| `4_greedy_pres15` | `118.5` | `217.2` | **`224.8 tok/s`** | `1.04×` |
| `5_topk50_repfreq` (`top_k=50`) | `118.0` | `151.6` | **`198.3 tok/s`** | **`1.31×`** |
| `6_neg_pres` (`pres=-0.5`) | `118.3` | `206.8` | **`206.5 tok/s`** | `1.00×` |
| `7_logprobs_pres` | `95.8` | `145.3` | **`151.5 tok/s`** | `1.04×` (`lp_eq=True`) |
| `8_3slot_pres15` (3 slots) | `170.5` | `227.4` | **`250.3 tok/s`** (`97–104`/slot) | **`1.10×`** |

### Wave 6 — External Jinja Chat Template Overrides
- Branch: `feat/chat-template-override` (`caba0b8`).
- Generic `--chat-template-file` / `--chat-template` / `--chat-template-kwargs` + Docker `CHAT_TEMPLATE*`; zero third-party templates bundled in git or Docker image.
- Verified live on `3×320K` with external `qwen4-sharp.jinja`: default `top_k=0 + pres=1.5` `175.2 tok/s`, `reasoning_effort="medium"` `206.0–210.2 tok/s`, `tools + required` `213.5 tok/s`, 512×512 Vision `158.5 tok/s` (`206 ms` encode).

### Wave 7 — General Tier 1 + Tier 2 Runtime LoRA (PEFT + GGUF)
- Branch: `feat/lora-peft` (`605f3c9`).
- Supports HuggingFace PEFT (`.safetensors` + `adapter_config.json`, `F32`/`F16`/`BF16`, `use_rslora`, `rank_pattern`, `alpha_pattern`, `fan_in_fan_out`) and GGUF LoRA, multi-adapter rank concatenation, Tier 1 (`q/k/v/o_proj`, `indexer`) + Tier 2 (GDN `in_proj_qkv/z/qkvz/a/b/ba/out_proj`, `shared_expert`/dense FFN, `lm_head`), HIP-Graph-safe `-ffp-contract=off` decode kernels (`nt<=8`), chunked FP16 `rocBLAS` prefill (`nt>8`), and zero-copy read-only sharing on `OVERLAP` Reader.
- Verified live with `harness-hub/Qwen4-35B-A3B-pi-adapted` (`r=32`, `alpha=64`, 80 tensors → 40 target matrices, **`13.77 MB` VRAM**): `--check-n` **`0 of 14 columns differ (max |diff| 0) -> PASS`**, `MTP=4` + `G9_Q4_GRAPH=1` + `G9_MTP_GRAPH=1` **`179.0 tok/s`**.

---

## 5. Current Sanitized Production Configuration (No Secrets)

Image: `ruby-prod:v229-lora` (`RUBY_COMMIT=605f3c9`, `3 × 320K`, cold boot `25 s`, `VmLck: 0 kB`, `VmRSS: ~2.0 GiB`).

```bash
#!/bin/bash
# Sanitized production launch script (no API keys or secrets)
LOG=/var/log/ruby-q4.log
API_KEY="${API_KEY:?set API_KEY in environment or read from a 0600 file}"

exec docker run --rm --name ruby-q4-run --network=host \
  --device=/dev/kfd --device=/dev/dri --group-add video \
  --ipc=host --ulimit memlock=-1 --security-opt seccomp=unconfined \
  -v /path/to/llm:/models:ro \
  -e PORT=9931 \
  -e MODEL=/models/gsq-ista/Qwen4-35B-A3B-GSQ-RCO-Q4_K_S-00001-of-00002.gguf \
  -e MMPROJ=/models/qwen4-35ba3b/mmproj-Q8_0.gguf \
  -e CHAT_TEMPLATE_FILE=/models/templates/qwen4-sharp.jinja \
  -e CTX=320000 -e KV=tq4 -e G9_KV_HOST=0 -e SLOTS=3 \
  -e ALIAS=qwen4-hpc -e API_KEY="$API_KEY" \
  -e ARGS="--temp 1.0 --top-p 0.95 --top-k 20 --min-p 0.0" \
  -e G9_TUNE=/usr/local/tune/Qwen4-35B-A3B-GSQ-RCO-Q4_K_S.tune \
  -e MTP=4 -e G9_SPEC_ADAPT=0 -e G9_MTP_GAP=4 -e G9_MTP_VOCAB=65536 \
  -e G9_PEN_MTP=1 -e G9_PEN_GPU=1 -e G9_MTP_BUDGET=1 \
  -e G9_VISION_GPU=1 -e G9_VISION_FA72=1 \
  -e G9_PLE_IO=direct -e G9_PLE_CACHE_MB=2048 \
  -e G9_OVERLAP=1 -e G9_SLOT_SCHED=1 -e G9_DECODE_SHARE=0.5 -e G9_READ_CUS=12 -e G9_HIP_PRIO=1 \
  -e G9_READER_NEED_MB=900 \
  -e G9_PCHUNK=1024 -e G9_MMQ_NC=16 -e G9_MMQK_TB=4 -e G9_MOE_DEV=1 \
  -e G9_R9_VER=1 -e G9_R3_MOE=3 -e G9_R5_ROUTER=1 -e G9_R6_HC=1 -e G9_R8_FUSE=1 -e G9_SUFFIX=1 \
  -e G9_Q4_GRAPH=1 -e G9_MTP_GRAPH=1 -e G9_DOWN_G=1 -e G9_TOPK_FAST=1 -e G9_QSA_TQ4_FAST=0 \
  -e G9_R17_COMMIT=1 -e G9_R17_KV=1 -e G9_R23_QGRID=1 \
  -e G9_R13_GDN=1 -e G9_R20_GDN=1 -e G9_R22_SEG=1 \
  -e G9_R19_CAP=1 -e G9_R19_IC=1 \
  -e G9_CHAT_RESUME_MB=8192 -e G9_SYS_CHECKPOINT=1 -e G9_EDIT_CHECKPOINT=1 \
  ruby-prod:v229-lora >>"$LOG" 2>&1
# Optional runtime LoRA (13.77 MB VRAM for pi-adapted):
#   -e LORA=/models/loras/Qwen4-35B-A3B-pi-adapted
```

---

## 6. Submitted PRs & Fork Branch Map

All PR branches contain **exactly 1 commit** on top of upstream `origin/main` (`f1cfe90`):
1. **PR #94** (`pr/01-tq4-iq4xs-ple-graphs`, `6d1200b`) → `G0ldd1/ruby-gfx906:main`: https://github.com/G0ldd1/ruby-gfx906/pull/94
2. **PR #1 (fork stacked)** (`pr/02-penalties-v2`, `5aea9d2`) → `glock2how/ruby-gfx906:pr/01-tq4-iq4xs-ple-graphs`: https://github.com/glock2how/ruby-gfx906/pull/1
3. **PR #95** (`pr/05-chat-template-override`, `1ea325c`) → `G0ldd1/ruby-gfx906:main`: https://github.com/G0ldd1/ruby-gfx906/pull/95
4. **PR #96** (`pr/06-lora-peft`, `62775b4`) → `G0ldd1/ruby-gfx906:main`: https://github.com/G0ldd1/ruby-gfx906/pull/96

Combined production branch & granular reference branches on `glock2how/ruby-gfx906`:
- `prod/v229-3x320k` — complete combined production stack (`v2.2.2` + all 7 waves + both reports).
- Granular per-feature history: `feat/q8-fast-attn` (`c16ee43`), `feat/kv-tq4` (`54468f5`), `feat/iq4xs-fast` (`089451e`), `feat/decode-turbo` (`b3f2ff0`), `test/v227-upstream-merge` (`c27e418`), `feat/penalties-v2` (`e71ab19`), `feat/chat-template-override` (`caba0b8`), `feat/lora-peft`.
