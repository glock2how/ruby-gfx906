# Engineering Report: Running NemoChonk-Nano-95B-A7B (`IQ3_XXS`, `300K` Context) on a Single AMD Instinct MI50 (`gfx906`)

This report documents the clean-room `SpillMoe` hybrid GPU/CPU MoE offloading engine, native `IQ3`/`IQ2` `gfx906` kernels, `NemoChonk-Nano-95B-A7B` (`arch = "nemochonk"`) inference stack, `300K` sub-5-minute prefill pipeline, speculative decoding (`blk.40` MXFP4 MTP + `SuffixIndex` + optional `DFlash-2`), and switchable dual-production setup built on top of [`glock2how/ruby-gfx906`](https://github.com/glock2how/ruby-gfx906) (`prod/v229-3x320k` → `feat/iq-spill-nemochonk`).

Companion Qwen4 optimization report: [docs/gfx906-optimization-report.md](gfx906-optimization-report.md).

---

## 1. Hardware, Target Model & Engineering Goals

- **GPU:** Single AMD Instinct MI50 32 GiB (`gfx906:sramecc+:xnack-`, `32,752 MiB` VRAM, 60 CUs, `165 W` power cap, ROCm 7.14.0-gfx906)
- **Host:** Intel Core i5-14400 (`6P + 4E = 16T`: P-cores `CPU 0..11 @ 4700 MHz` pairs `(0,1)..(10,11)`, E-cores `CPU 12..15 @ 3500 MHz`), `64 GiB` RAM, PCIe Gen4 x16, PCIe NVMe
- **Target Model:** `ISTA-DASLab/NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-GGUF`
  - **`IQ3_XXS`** (`37.01 GB`, 1,048 tensors): 40 layers (`32` Gated DeltaProduct `H=3` + `8` Sparse MQA `16Q/1KV × 256` NoPE with INT8 Lightning Indexer `4×128` top-2048; `28` MoE layers with `512` experts, top-10, latent `D=768`, `F=4096`, `ReLU(clamp=16)^2`), `hc_mult=3`, `vocab=262,144`, `ctx_train=1,048,576`.
  - **Quantization mix:** `IQ3_XXS` `35.3%` (42), `IQ3_S` `25.1%` (67), `IQ2_S` `18.2%` (21), `IQ2_XS` `8.9%` (10), `BF16` `4.6%` (97), `IQ4_XS` `2.9%` (106), `IQ2_XXS` `2.2%` (2), `Q8_0` `1.8%` (80), `F32` `0.5%` (598), `Q4_K` `0.4%` (25).
  - **Speculative Drafters Tested:**
    - `unsloth/NemoChonk-Nano-95B-A7B-Preview-GGUF` `mtp-NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf` (`3.28 GiB`, single `blk.40` NextN layer) — **production winner**.
    - `TensorFold/NemoChonk-Nano-95B-A7B-DFlash2` (`1.843 GB` BF16 → `746 MB` `Q4_K` / `1.15 GB` `Q8_0` via `g9-dflash-quant`, 5 non-causal layers + `CandidateSelector`) — implemented & verified 100% lossless, kept optional (`--dflash-file`).
- **Engineering Goals:**
  1. Fit a `37.01 GB` 95B MoE model + `300K` context (`307,200` tokens) + MTP drafter onto a single `32 GiB` MI50 with **zero GTT allocation** and **zero weight repacking** (`G9_R4=0`).
  2. Push `300K` cold prefill under **5 minutes (`< 300 s`)** on a single MI50.
  3. Achieve fast, lossless decode (`~85–98 tok/s`) via overlapped GPU/CPU MoE execution, 1-to-1 P-core pinning, LFU HBM2 expert promotion, HIP Graphs, `blk.40` MTP, and `O(1)` `SuffixIndex`.
  4. Preserve **100% bit-exact parity (`--check-n = 0 diffs`)** and **zero performance regression** on `Qwen4-35B-A3B` (`3 × 320K`), plus cherry-pick useful upstream PR #104 fixes (Jinja unary `+`/`-` after keywords + `mv_wide.inc` `NT=5..8` R4/`IQ2`).
  5. Provide a clean switchable dual-production setup (`ruby-switch q4 | nemo | status`) sharing port `9931` and API credentials.

---

## 2. Executive Summary: Key Results on MI50 (`165 W`)

### 2.1. `NemoChonk-Nano-95B-A7B` (`IQ3_XXS`, `37.01 GB`)

| Metric (Single MI50 `32 GiB`, `165 W`, i5-14400) | Initial Bring-up | Final (`v230-nemochonk`) | Improvement |
|---|---:|---:|---|
| **HBM2 Expert Residency (`CTX=307,200` + `blk.40` MTP)** | `~79.9%` (`409/512`) | **`85.5–88.7%` (`438–454/512`)** | `0 B` GTT, compact `v4` (`G9_R4=0`) |
| **Prefill `pp1024` (short depth)** | `~170 tok/s` (early CPU-bound) | **`1,054–1,130 tok/s`** | **`>6×`** (triple-buffered PCIe Gen4 `PrefillSpan` + `mmq_iq`) |
| **Cold Prefill `307,200` tokens (`300K`)** | `>15 min` (unoptimized) | **`295.6 s` (`4 min 55.6 s`, `1,039.2 tok/s`)** | **Fits under 5-minute SLA!** |
| **Decode Plain (`--mtp 0`, `g9-gen`)** | `~55 tok/s` | **`75.0–76.2 tok/s`** | **`+38%`** (fused `moe_iq`, HIP Graphs, P-core pin) |
| **Decode `blk.40` MTP-1 + `SuffixIndex` (CODE)** | `87.7 tok/s` (unpinned) | **`87.2–92.3 tok/s`** | **`+5.2%`** from `G9_SPILL_PIN=1` (`cpu −26.4%`, `DMA +30%`) |
| **Decode `blk.40` MTP-1 + `SuffixIndex` (JSON / EDIT)** | — | **`91.8 tok/s` (JSON) / `98.5 tok/s` (EDIT)** | **`+22%..+30%`** over plain decode |
| **Decode `blk.40` MTP-1 + `SuffixIndex` (Russian prose)** | — | **`84.9 tok/s`** | `1.72 tok/cyc`, `96.4%` suffix hit rate |
| **Parity (`--check-n`, `--check-pf`, greedy diff)** | — | **`0 diffs PASS` / `0 bytes diff`** | 100% lossless greedy & sampled verification |

### 2.2. `Qwen4-35B-A3B` (`ISTA Q4_K_S`) Zero-Regression Verification

| Check (`Qwen4-35B-A3B ISTA Q4_K_S`, MI50 `165 W`) | `v229-lora` Baseline | `v230-nemochonk` | Verdict |
|---|---:|---:|---|
| `--check-n --mtp 3` (`--ctx 4096`) | `0 diffs PASS` | **`0 of 5 columns differ (max \|diff\| 0) -> PASS`** | Bit-exact PASS |
| `--pp 1024` (`PCHUNK=1024`, `G9_PLE_IO=direct`) | `1,872.1 tok/s` | **`1,908.1 tok/s`** | **`+1.9%`** (no regression) |
| PR #104 Jinja unary `+`/`-` after `else` | Parse error | **PASS (`-x`, `+x` rendered cleanly)** | Fixed |

---

## 3. Architecture & Core Subsystems

### 3.1. `SpillMoe` — Clean-Room Hybrid GPU/CPU MoE Engine ([`spill_moe.h`](../src/core/spill_moe.h), [`spill_moe.cpp`](../src/core/spill_moe.cpp), [`spill_ring.hip`](../src/kernels/spill_ring.hip))

> **Concept & Attribution:** Architecturally inspired by the hybrid GPU/CPU MoE streaming paradigm demonstrated in [`sfumato-ai/seppia`](https://github.com/sfumato-ai/seppia), implemented **100% clean-room under MIT** for `gfx906` / ROCm HIP Graphs (zero code copied from `seppia`'s `BUSL-1.1` repository).

#### What is `SpillMoe` and how does it differ from an Expert Cache (or GTT)?

When a `37.01 GB` 95B MoE model does not fit into `32 GiB` HBM2, there are three ways to handle the overflow experts:

| Approach | Where cold experts live & execute | PCIe traffic per decode step | GPU stall on miss | HIP Graph compatible? | Best suited for |
|---|---|---|---|---|---|
| **GTT / Unified Memory Paging** | Mapped host RAM, fetched on-demand by GPU page faults | Huge (uncoalesced cache-line fetches + TLB thrash) | Severe (`10–30 tok/s`) | Breaks latency determinism | Fallback only |
| **Demand Expert Cache (LRU / async H2D cache)** | Host RAM; on cache miss, **weight matrices** (`~2.4 MB`/expert) are DMA-copied over PCIe into a VRAM cache slot (evicting an older expert), then **GPU executes** the expert | **Weight-sized** (`~2.4 MB` per cold miss × 28 layers = tens of MB/token; plus eviction/repack overhead) | GPU waits for H2D weight transfer + v4 repack on every miss; thrashing when working set > HBM2 | Hard (dynamic H2D + slot remap mid-layer breaks static graphs) | Large batches / prefill where weight reuse across many tokens amortizes H2D |
| **`SpillMoe` (Hybrid GPU/CPU Split + Inter-Step LFU Promotion)** | **Decode:** cold experts stay in Host RAM and are **computed directly on CPU** (AVX2/AVX-VNNI) while GPU runs hot experts + shared expert in parallel.<br>**Prefill:** cold experts stream via triple-buffered PCIe Gen4 DMA into GPU `mmq_iq`. | **Activation-sized only on decode!** (`nt × 768 × 4 B` = **`~3–24 KB`** input/output via coherent mailbox — **~100–500× less PCIe traffic** than copying weights!) | **Near-zero:** CPU cold compute (`~0.21 ms/ring`) hides behind GPU hot experts + shared expert | **100% HIP-Graph safe** (fixed-address `slot_table_dev` + coherent doorbell; promotions happen *between* steps) | Low-latency single/few-user decode on 1 GPU (`~85–98 tok/s`) **and** fast prefill (`<5 min` @ `300K`) |

In short:
- An **expert cache** tries to *move weights to the GPU* inside the forward pass on every miss — great when a batch of 1,024 prefill tokens reuses each transferred weight 20+ times, but bottlenecked by PCIe weight bandwidth and cache thrashing during 1–2 token decode.
- **`SpillMoe`** flips the direction on decode: instead of shipping `~2.4 MB` of cold weights to the GPU for a single vector, it ships only the `~3 KB` activation vector to the CPU over a coherent mailbox, computes the cold experts on pinned P-cores in parallel with the GPU's hot experts + shared expert, and **only promotes genuinely hot experts into HBM2 asynchronously between steps** (slow-changing LFU residency + persistent `G9_EXP_PROFILE`, never thrashing per token). On prefill (`nt > 8`), where weight reuse is high, `SpillMoe` automatically switches to **triple-buffered PCIe Gen4 DMA (`PrefillSpan`)** so the GPU computes all experts at full `mmq_iq` throughput.

#### Implementation Details

`SpillMoe` cleanly splits each MoE layer into **hot** experts (HBM2, compact `v4` layout, `G9_R4=0` = 0% expansion) and **cold** experts (regular pageable host RAM in raw GGUF row layout, **`0 B` GTT**, zero page faults):

1. **Decode / Verify Path (`nt <= 8`, HIP-Graph Safe):**
   - A 64-byte-aligned coherent mapped `SpillMailbox` carries `(layer_id, nt, n_cold, cold_tok[], cold_ids[], cold_wts[], x_in[])` and atomic `ring_ticket` / `done_ticket`.
   - `k_spill_ring` partitions top-K routed experts via fixed-address device `slot_table_dev[n_expert]` (`>= 0` HBM2 slot, `< 0` cold CPU expert), increments per-expert `hit_counts_dev`, and releases `ring_ticket` with system scope — all inside a captured **HIP Graph** with zero host syncs.
   - While MI50 executes hot HBM2 experts (`moe_iq_up_act` + `moe_iq_down_w`) **and** the dense shared expert (`ffn_up_shexp` / `ffn_down_shexp`), the CPU worker pool computes cold experts directly on raw GGUF blocks using `ggml` AVX2/AVX-VNNI `vec_dot_*_q8_K` kernels.
   - `k_spill_merge` spins briefly on `done_ticket` (with a safety timeout counter) and accumulates `out_host` into `lat_out_`.
2. **1-to-1 Physical-First P-Core Worker Pinning (`G9_SPILL_PIN=1`, default):**
   - On hybrid Intel Alder/Raptor Lake CPUs (`i5-14400`: `6P @ 4.7 GHz` + `4E @ 3.5 GHz`), OS scheduling drifts spinning workers onto E-cores or shares physical cores unevenly, while external `taskset` starves the main/HIP driver threads (`30.3 tok/s`).
   - `SpillMoe::init_cpu_affinity()` reads `/sys/devices/system/cpu/cpu*/cpufreq/cpuinfo_max_freq` + `topology/{physical_package_id,core_id}` + `sched_getaffinity`, pins **only** SpillMoe's `T=8` worker threads 1-to-1 to physical P-cores first (`0, 2, 4, 6, 8, 10`), then HT P-cores (`1, 3`), leaving CPUs free for the main/HIP threads (refusing to pin if `allowed_cpus <= n_threads`).
   - **Measured impact on `IQ3_XXS --mtp 1 -n 512` (CODE LRU):**
     - `G9_SPILL_PIN=0, T=8`: `87.7 tok/s`, `0.288 ms/ring`, `DMA 14.6 GB/s`
     - **`G9_SPILL_PIN=1, T=8` (default):** **`92.3 tok/s` (`+5.2%`)**, `0.212 ms/ring` (`−26.4%`), **`DMA 18.9–19.9 GB/s` (`+30%`)** (beat `T=6` `0.239 ms/ring`, `pin=2 T=8` `0.220 ms/ring`, and `T=10` `0.226 ms/ring`).
3. **Dynamic Inter-Step LFU Promotion & Persistent Profiles (`G9_EXP_PROMOTE=1`, `G9_EXP_PROFILE`):**
   - Between decode steps (and post-prefill), `SpillMoe` swaps the hottest cold experts into HBM2 via GPU `k_v4_pack_batch` / `k_v4_unpack_batch` and updates `slot_table_dev` in-place (preserving HIP Graph validity!).
   - Saving/reloading `G9_EXP_PROFILE` eliminates cold-start warm-up across server restarts.
4. **Triple-Buffered PCIe Gen4 `PrefillSpan` (`nt > 8`):**
   - During prefill (`chunk = 1024..2048`), hot experts execute immediately on GPU via `mmq_iq`.
   - Cold experts are streamed in 3-stage pipelined batches over PCIe Gen4 (`~33.5 GB/s` measured H2D) into device staging rings, packed on-GPU via `k_v4_pack_batch`, and computed at full MI50 throughput via `mmq_iq`, overlapping with the shared expert (`ffn_up_shexp` / `ffn_down_shexp`) and `mids_` D2H preparation.

### 3.2. Native `IQ3`/`IQ2` `gfx906` Kernels (`src/kernels/moe_iq.{h,hip}`, `src/kernels/mmq_iq.{h,hip}`)

- **Decode/Verify (`moe_iq`):** Slot-table-aware fused `IQ3_XXS`, `IQ3_S`, `IQ2_S`, `IQ2_XS`, `IQ2_XXS`, `IQ4_XS`, `Q4_K`, `Q8_0`, and `MXFP4` MoE kernels working directly on compact `v4` weights (`G9_R4=0`).
  - `moe_iq_up_act`: fuses `up` (or `gate+up`) + `ReLU(clamp)^2` / `SwiGLU` + direct `block_q8_1` quantization in one pass.
  - `moe_iq_down_w`: 2-step high-occupancy split-K `part` + L2-hot `reduce` saturating all 60 CUs on NemoChonk's `N=768` latent projection.
  - Note on grouped `moe_iq` dedup: an experimental 4-column grouped kernel was audited in compiled ELF (`llvm-readelf --notes`) and showed `SGPR=104` (>102 hw limit) + `716–1484 B` scratch spills; kept disabled by default (`moe_dedup_on_ = false`) to guarantee zero-spill speed.
- **Prefill (`mmq_iq`):** High-throughput tiled integer dot-product (`sdot4`) MMQ kernels for all `IQ3`/`IQ2` formats plus `MXFP4`, used by both dense/hot layers and `SpillMoe::prefill_layer()`.
- **Multi-column F32 & BF16 Decode Matvecs (`nemochonk.hip`):** Added `k_nc_mv_f32_n<1..8>` (`ffn_gate_inp.weight` F32 `[3072, 512]` read once across `nt <= 8` verify columns) and `k_nc_mv_bf16_multi_n<1..8>` (`ssm_alpha/beta` and MQA `K/V/idxK`), bit-exact to `nt=1` (`--check-n = 0 diffs PASS`).

### 3.3. `NemoChonk-Nano-95B-A7B` Engine (`src/models/nemochonk/nemochonk.{h,hip}`)

- Full clean-room implementation of `arch = "nemochonk"`:
  - **Hyper-Connections (`hc_mult = 3`):** Register-cached fused `k_nc_hc_read_norm`, `k_nc_hc_read2_norm` (reads 3 streams once for both attention and pre-MoE shortcut), and `k_nc_hc_write_read_norm` (fuses end-of-sublayer HC write with next sublayer's read + RMSNorm + `q8_1`).
  - **Gated DeltaProduct (`H=3`, 32 layers):** Chunked LDS-tiled prefill scan (`k_nc_gdp_scan<true>`) + DPP `row16_sum` decode scan (`k_nc_gdp_scan<false>`) + `~0.2 ms` graph-captured recurrent-only partial `commit(a)` (zero matvecs/MQA/MoE replay on partial speculative accept).
  - **Sparse MQA Attention (`16Q/1KV × 256` NoPE, 8 layers) + INT8 Lightning Indexer (`4×128`, top-2048):** Split `Q8_0` KV cache (`8 KiB/tok` total across 8 layers -> `2.46 GB` at `300K`!), INT8 `sdot4` indexer scoring, and 4-pass 8-bit deterministic warp-ballot radix top-2048 (`0` atomicAdd collection -> 100% bit-exact `--check-n`).
  - **HIP Graphs (`G9_NEMO_GRAPH=1`):** Separate bucketed graphs for `decode(1)`, `forward_n(nt<=8)`, partial `commit(a)`, and `blk.40` MTP (`dg_mtp_`).
  - **300K Prefill Tuning:** With `PCHUNK=2048`, tiled F32 `k_nc_router_gemm`, chunked `k_nc_gdp_scan<true>`, triple-buffered PCIe Gen4 `PrefillSpan`, and `mmq_iq`, **`307,200` tokens complete in `295.6 s` (`4 min 55.6 s`, `1,039.2 tok/s`)**, meeting the `< 5 min` target.

### 3.4. Speculative Decoding Evaluation: `blk.40` MXFP4 MTP vs `DFlash-2`

We implemented and rigorously benchmarked **both** speculative drafters on MI50 (`IQ3_XXS`, `CTX=8192`, `--chat`, `temp=0`, `-n 256`, `G9_SUFFIX=1` unless noted):

1. **`blk.40` MXFP4 MTP (`mtp-NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf`):**
   - Single NextN layer (`~2.4 ms/draft`), verifies `nt=2` in `~17.1 ms`, supports both greedy and exact lossless sampled verification (`temp=1.0, min_p=0.005`), combined with `O(1)` `SuffixIndex` (`G9_SUFFIX=1`).
2. **`TensorFold/NemoChonk-Nano-95B-A7B-DFlash2` (`nemo_dflash2.{h,hip}`, `tools/g9-dflash-quant.cpp`):**
   - Quantized to `Q4_K` (`489 MiB` VRAM weights via `k_gl_w4` + `k_nc_bf16_v4`; `256 MiB` `CandidateSelector` codebooks kept in Host RAM = `0 MB` VRAM).
   - Fixed initial `k_nc_topk1` register spill (`75.50 ms → 0.52 ms`, **`145×` faster**) via zero-spill 8 KiB LDS-cached 2-pass Top-32 (`NSEG=128`), bringing total GPU draft down to **`6.86 ms`** (`layers 5.38 + lmh 0.91 + topk 0.53 + d2h 0.02`, `ingest 0.20 ms`).
   - Verified post-block normed readout tap (`xn_`, zero extra compute) and **100% byte-identical greedy parity (`0 bytes diff` across 559 bytes)** against `--mtp 0`.
   - **Head-to-Head on Single MI50 (`IQ3_XXS`, `256` tokens, `--chat`, `temp=0`):**

| Workload | Plain (`--mtp 0`) | **`blk.40` MTP-1 + Suffix** | `DFlash-2` (`Q4_K`, `n_max=3..4`) | Winner on MI50 |
|---|---:|---:|---:|---|
| **Python LRU Code** | `76.2 tok/s` | **`87.2 tok/s`** *(up to **`92.3 tok/s`** long prompt)* | `51.9–61.8 tok/s` (`1.83–1.86 tok/cyc`) | **`blk.40` MTP (`+41..+68%`)** |
| **Structured JSON (12 Pods)** | `75.0 tok/s` | **`91.8 tok/s`** (`1.88 tok/cyc`, `90.6%` suffix) | `60.1 tok/s` (`2.02 tok/cyc`) | **`blk.40` MTP (`+53%`)** |
| **Russian Technical Prose** | `75.7 tok/s` | **`84.9 tok/s`** (`1.72 tok/cyc`, `96.4%` suffix) | `54.2 tok/s` (`1.85 tok/cyc`) | **`blk.40` MTP (`+57%`)** |
| **Code Edit (`EDIT`)** | `~75 tok/s` | **`98.5 tok/s`** (`SuffixIndex` bursts) | — | **`blk.40` MTP** |

**Why `blk.40` MTP wins decisively on a single MI50 with `SpillMoe`:**
On a unified-memory machine (e.g. M5 Ultra, 100% resident), `nt=5..8` verification costs only ~1.3× `nt=1`. On a single MI50 with ~13% cold experts spilled to CPU, wider `nt=5..8` verification triggers ~3–4× more distinct cold experts per layer (`wall = 30–45 ms/cyc` + `6.3–7.0 ms` draft), whereas `blk.40` MTP (`nt=2`) takes only `~19.5 ms/cyc` (`2.4 ms` draft + `17.1 ms` verify) at `~1.80–1.95 tok/cyc`. Therefore **`blk.40` MXFP4 MTP-1 + `SuffixIndex`** is our production default, while `DFlash-2` remains cleanly available via `--dflash-file`.

### 3.5. Upstream PR #104 Cherry-Picks & Tooling

- **`third_party/llama.cpp/common/jinja/parser.cpp`:** Fixes unary `+`/`-` immediately following Jinja keywords (`else`, `and`, `or`, `in`, etc.).
- **`src/kernels/mv_wide.inc`:** Extends `NT=5..8` R4 (`G9_R4X`/`G9_R4S`) and `NT=5..6` `IQ2_S`/`IQ2_XS` multi-column dispatch.
- **`tools/g9-info.cpp`:** Added `Arch::NEMOCHONK` support (`0.000 GB` matrices without v4 layout or kernels on `IQ3_XXS`).

---

## 4. Verification & Parity Summary

| Test / Check | Target | Result |
|---|---|---|
| `g9-iq-test` (all `IQ3`/`IQ2` decode & MMQ kernels) | `gfx906` | **ALL PASS** |
| `g9-spill-test` (doorbell, ring, merge, pack/unpack) | `gfx906` | **ALL PASS** |
| `NemoChonk IQ3_XXS --check-n --depth 0` | `nt=1..8` vs `decode()` | **`0 of 6 columns differ (max \|diff\| 0) -> PASS`** |
| `NemoChonk IQ3_XXS --check-pf` | prefill vs `decode()` | **PASS** |
| `NemoChonk IQ3_XXS` greedy parity (`--mtp 0` vs `--dflash-file`) | 128 tok (`559 B`) | **`0 bytes diff -> PASS`** |
| `NemoChonk IQ3_XXS` `300K` cold prefill (`307,200` tokens) | MI50 `165 W` | **`295.6 s` (`1,039.2 tok/s`) -> `< 5 min` PASS** |
| `Qwen4-35B-A3B ISTA Q4_K_S --check-n --mtp 3` | `nt=1..5` vs `decode()` | **`0 of 5 columns differ (max \|diff\| 0) -> PASS`** |
| `Qwen4-35B-A3B ISTA Q4_K_S --pp 1024` | MI50 `165 W` | **`1,908.1 tok/s` (zero regression vs `1,872.1`)** |
| PR #104 Jinja unary `+/-` after `else` | `g9-gen --chat-template` | **PASS** |

---

## 5. Sanitized Dual-Production Setup (Switchable on Port `9931`)

Both production configs live side by side on HPC using the same `ruby-prod:v230-nemochonk` image (`RUBY_PORTABLE=OFF`, native i5-14400 AVX2/AVX-VNNI), mutually guarded via systemd `Conflicts=`:

- **`ruby-q4.service` (`qwen4-hpc`):** `Qwen4-35B-A3B ISTA Q4_K_S`, `3 × 320K` (`tq4` KV), `mmproj-Q8_0`, `qwen4-sharp.jinja`, `MTP=4`, `OVERLAP=1`, `G9_PEN_GPU=1`.
- **`ruby-nemo.service` (`nemochonk-hpc`):** `NemoChonk-Nano-95B-A7B-Preview GSQ-RCO IQ3_XXS`, `CTX=307200`, `SLOTS=1`, `MTP=1` (`blk.40` MXFP4), `ARGS="--temp 1.0 --top-p 1.0 --min-p 0.005"`, `G9_SPILL_PIN=1`, `G9_EXP_PROMOTE=1`, `G9_EXP_PROFILE=/home/admin/llm/ruby/nemochonk-exp.prof`, `G9_NEMO_GRAPH=1`, `G9_SUFFIX=1`, `G9_CHAT_RESUME_MB=8192`.
- **Switcher (`/usr/local/bin/ruby-switch` → `/home/admin/llm/ruby/ruby-switch`):**
  ```bash
  ruby-switch nemo    # stops ruby-q4, enables & starts ruby-nemo, waits for :9931 /v1/models
  ruby-switch q4      # stops ruby-nemo, enables & starts ruby-q4, waits for :9931 /v1/models
  ruby-switch status  # shows systemd state, MI50 VRAM usage, container, and /v1/models
  ruby-switch stop    # stops both services and frees MI50 VRAM
  ```

### Live Dual-Prod Smoke Test Results (`ruby-prod:v230-nemochonk`, Port `9931`)

Full roundtrip verified live on MI50 (`ruby-switch q4 → nemo → q4`):

| Service (`ALIAS`) | Cold Boot to `/v1/models` | MI50 VRAM | Greedy CODE (256 tok) | Sampled CODE (256 tok) |
|---|---:|---:|---:|---:|
| **`ruby-q4` (`qwen4-hpc`, `3 × 320K`, Vision)** | `20 s` | `30.74 / 31.98 GiB` (`1.38 GB` free) | **`177.8 tok/s`** (`1.26 acc/cyc`) | **`175.9 tok/s`** (`temp=1.0, top_k=20, pres=1.5`) |
| **`ruby-nemo` (`nemochonk-hpc`, `1 × 300K`, `blk.40` MTP)** | `30 s` | `31.28 / 31.98 GiB` (`1.22 GB` free) | **`80.8–81.6 tok/s`** (`0.73 acc/cyc`) | **`80.7–83.0 tok/s`** (`temp=1.0, min_p=0.005`, `0.02 s` cached prompt) |
