# Qwen4-35B-A3B на AMD Instinct MI50 (`gfx906`): лог оптимизаций, веток и замеров

Документ фиксирует весь путь ускорения форка `glock2how/ruby-gfx906` от базового апстрима (`origin/main` `545065f`) до текущего прода `ruby-prod:v229-lora` (`605f3c9`), с разбивкой по веткам, коммитам, замерам на железе и найденным багам.

---

## 1. Железо и целевой прод-конфиг

- **GPU:** AMD Instinct MI50 32 GiB (`gfx906:sramecc+:xnack-`, 32 752 MiB VRAM, power cap 165 W, ROCm 7.14.0-gfx906)
- **CPU / RAM / Disk:** Intel i5-14400 (10C/16T), 31 GiB RAM, PCIe NVMe
- **Модель:** `ISTA Qwen4-35B-A3B-GSQ-RCO-Q4_K_S` (`00001-of-00002.gguf` + PLE `00002-of-00002.gguf` 21.76 GB)
- **Прод-конфигурация (`ruby-prod:v229-lora`, `3 × 320K`):**
  - Контекст: **`3 × 320 000`** (`960K` суммарно)
  - KV-кэш: **`KV=tq4`** (4-бит, 136 B/head против 512 B/head у `f16` и 272 B/head у `q8_0`)
  - Vision: `mmproj-Q8_0.gguf` на GPU (`G9_VISION_GPU=1`, `G9_VISION_FA72=1`)
  - Overlap Reader: `G9_OVERLAP=1`, `G9_READ_CUS=12`, `G9_DECODE_SHARE=0.5`, `G9_READER_NEED_MB=900`
  - Спекулятивное декодирование: **`MTP=4`**, `G9_MTP_GAP=4`, `G9_MTP_VOCAB=65536`, `G9_MTP_BUDGET=1`, `G9_SPEC_ADAPT=0`, `G9_SUFFIX=1`
  - PLE I/O: `G9_PLE_IO=direct` (`O_DIRECT` + `io_uring`, `G9_PLE_CACHE_MB=2048`, **`VmLck: 0 kB`**)
  - Ядра / графы: `G9_Q4_GRAPH=1`, `G9_MTP_GRAPH=1`, `G9_R5_ROUTER=1`, `G9_R6_HC=1`, `G9_R8_FUSE=1`, `G9_R9_VER=1`, `G9_R3_MOE=3`, `G9_R17_KV=1`, `G9_R23_QGRID=1`, `G9_DOWN_G=1`, `G9_TOPK_FAST=1`, `G9_MOE_DEV=1`, `G9_HIP_PRIO=1`, `G9_PCHUNK=1024`
  - Penalties: `G9_PEN_GPU=1`, `G9_PEN_MTP=1`
  - Chat template: внешний файл `CHAT_TEMPLATE_FILE=/home/admin/llm/templates/qwen4-sharp.jinja` (не зашит в образ)
  - LoRA: опциональный внешний адаптер через `LORA=...` / `--lora PATH[:SCALE]` (в базовом проде выключен; `pi-adapted` проверен локально — 13.77 MB VRAM)
  - Свободная VRAM в проде (с `3×320K`, Reader, Vision Q8): **~974 MiB**, старт сервиса **25–27 s**

---

## 2. Граф веток и коммитов (от `origin/main` `545065f`)

```text
origin/main (545065f)
 ├── feat/q8-fast-attn        c16ee43  (2026-12-24)  Быстрый q8_0 attention + QSA sdot4 + GEMM prefill
 ├── feat/kv-tq4              54468f5  (2026-12-24)  4-битный TQ4 KV-кэш (FWHT-256 + Lloyd-Max + sdot4)
 ├── feat/iq4xs-fast          753d36e  (2026-12-24)  Fused IQ4_XS 41/41 q4_moe + streamed MMQ prefill
 │                            d67bf74  (2026-12-24)  k_gdn_pf_pre3 для BF16/F32 alpha/beta + hoist expf
 │                            ec0a3a0  (2026-12-24)  O(1) SuffixIndex + confidence gating + fast MTP skip
 │                            089451e  (2026-12-24)  docker entrypoint: поддержка KV=tq4
 ├── test/v225-tq4-iq4xs-sfx  c734f96  (2026-12-23)  PR #64 + PR #65 на v2.2.1
 │                            400ca1b  (2026-12-24)  fit-gate для Reader (G9_READER_NEED_MB, G9_VISION_RESERVE_MB)
 ├── feat/decode-turbo        7429e0e  (2026-12-24)  PLE O_DIRECT+io_uring, HIP prio, R6/R9/R3, IQ4_XS gu_g
 │                            6b72349  (2026-12-24)  Package 2B: HIP Graphs (слои 1..39+lm), float4 top-k, MADV_DONTNEED
 │                            549f5c3  (2026-12-24)  Package 2C: LUT-hoisted IQ4_XS, MTP HIP Graph, TQ4 QSA dot4/vperm, DPP GDN, radix topk64
 │                            1ba9382  (2026-12-24)  Полировка дефолтов Package 2C (gmin=4, down_gmin=4)
 │                            b3f2ff0  (2026-12-24)  G9_QSA_TQ4_FAST=0 по умолчанию (bit-exact, 46 VGPR, 0 spill)
 ├── test/v227-upstream-merge c27e418  (2026-12-24)  Мёрж origin/main (v2.2.2) с сохранением всех наших патчей
 ├── feat/penalties-v2        a52b0d9  (2026-12-24)  GPU exact IEEE-754 penalties, top_k=0 Z, multi-slot budget
 │                            e71ab19  (2026-12-24)  Фиксы topk_scan256 LDS WAR race + Aside HIP Graph guard, PEN_MAX=8192
 ├── feat/chat-template-override caba0b8 (2026-12-24) Внешние Jinja-шаблоны (--chat-template-file / CHAT_TEMPLATE_FILE)
 └── feat/lora-peft           605f3c9  (2026-12-25)  Общий Tier 1 + Tier 2 runtime LoRA (PEFT .safetensors + GGUF LoRA)
```

Вспомогательные ветки из ранних этапов:
- `pr/prefill-progress` (`cf50bc1`) — live-метрики прогресса префила на `/metrics`
- `pr/cancel-client-gone` (`d9ecb16`) — отмена запроса при отключении клиента
- `notes/ple-findings` (`bb9fa03`) — заметки по гонкам и матрице замеров PLE префила

---

## 3. Этапы ускорения и что именно сделано

### Этап A — Быстрый `q8_0` attention (`feat/q8-fast-attn`, `c16ee43`)
- QSA read-ядра `k_qs_e2_q8` / `k_qs_v2_q8` без промежуточных partials и LDS, с `v_dot4_i32_i8` (`sdot4`) на `gfx906` (`G9_QSA_Q8_DOT4=1`).
- Плотный prefill для `nt > NMAX` через деквантизацию K/V в fp16 scratch (~2 MB на Qwen4) и `Gemm::attn` (`rocBLAS`) вместо per-token split (`G9_ATTN_PF_Q8=1`).
- Поддержка batched verify для `q8_0` KV.

### Этап B — 4-битный TQ4 KV-кэш (`feat/kv-tq4`, `54468f5`)
- Ортогональное преобразование Walsh-Hadamard (256-pt FWHT) + 16-уровневый симметричный гауссовский квантователь Lloyd-Max с несмещёнными per-64 least-squares масштабами.
- **136 B/head** (~4× меньше `f16` и ~2× меньше `q8_0`).
- Декодирование через `v_perm_b32` LUT + `v_dot4_i32_i8` (`sdot4`) на `gfx906`.
- На Qwen4 `Q4_K_S` позволило поднять прод-конфигурацию с **`2 × 310K` → `3 × 300K` → `3 × 320K`** (`960K` суммарного контекста) вместе с `OVERLAP=1` Reader и `mmproj-Q8_0` Vision на одной MI50 32 GiB.
- Юнит-тест `tools/g9-tq4-test.hip`.

### Этап C — Fused `IQ4_XS` + GDN prefill + O(1) SuffixIndex (`feat/iq4xs-fast`, `753d36e`..`089451e`)
- `753d36e`: возвращены `IQ4_XS`-веса `Q4_K_S` на fused путь `q4_moe` (41/41 слоёв) и streamed MMQ prefill для `IQ4_XS` / `Q3_K` / `Q2_K`.
- `d67bf74`: разблокирован `k_gdn_pf_pre3` для `BF16` / `F32` `ssm_alpha`/`ssm_beta` и вынесен `expf` в `scan_c`.
- `ec0a3a0`: инкрементальный `SuffixIndex` (`O(1)`), confidence gating в стиле Arctic и пропуск лишнего MTP при длинном уверенном совпадении (`G9_SUFFIX_SKIP_MTP`).
- `089451e`: поддержка `KV=tq4` в `docker/entrypoint.sh`.

### Этап D — Декод-оптимизации, PLE `O_DIRECT`, HIP Graphs (`feat/decode-turbo`, `7429e0e`..`b3f2ff0`)
- `7429e0e`:
  - **PLE `O_DIRECT` + `io_uring` + RAM-кэш** (`src/core/ple_io.h`): стриминг таблицы `per_layer_token_embd` (21.76 GB) прямо с NVMe без пиннинга 20 GB RAM (`VmLck: 0 kB`, без раздувания page cache).
  - Приоритетный HIP-стрим (`G9_HIP_PRIO=1`), расширение `R6` (`nt<=5`), `R9`/`R3` (`nt<=8`), `IQ4_XS` `gu_g`, coalesced QSA score.
- `6b72349` (Package 2B):
  - **HIP Graphs для тела Qwen4 (`G9_Q4_GRAPH=1`):** слои `1..39 + lm_head` захватываются в граф (слой 0 остаётся снаружи, чтобы `ple_gather()` перекрывался с вычислением слоя 0).
  - `float4` top-k, `IQ4_XS` `gmin=4`, `R6 maxnt=3`, `MADV_DONTNEED` для удержания низкого `VmRSS`.
- `549f5c3` / `1ba9382` (Package 2C):
  - LUT-hoisted `IQ4_XS` `gu_g` / `down_g` (`G9_DOWN_G=1`, `down_gmin=4`, без спиллов).
  - **HIP Graph для MTP-головы (`G9_MTP_GRAPH=1`):** `blk.40 + draft_head`.
  - TQ4 QSA `dot4` / `v_perm`, DPP-редукции в GDN, radix top-k64 (`G9_TOPK_FAST=1`).
- `b3f2ff0`:
  - По умолчанию `G9_QSA_TQ4_FAST=0` (bit-exact, 46 VGPR, 0 spill).

### Этап E — GPU Exact Penalties v2 и два критических фикса (`feat/penalties-v2`, `a52b0d9`, `e71ab19`)
- Exact IEEE-754 GPU-штрафы (`G9_PEN_GPU=1`, `PEN_MAX=8192`, 0 лишней VRAM — 557 KiB pinned host staging), точный FP64 softmax `Z` для `top_k=0`, full-vocab penalized MTP draft argmax/gap, поддержка `G9_MTP_BUDGET=1` с штрафами.
- **Фикс 1 (`topk_scan256` LDS WAR race):** в `k_topk_k64_p1` / `k_topk_k64_p2` чтение `wsum[0..3]` после `__syncthreads()` гонялось с записью следующей волны; исправлено чтением `tot` до второго `__syncthreads()` (0 дополнительных барьеров).
- **Фикс 2 (`in_aside_` guard):** `Aside` внутри `pf_yield(true)` подменял `t_`/`hres_`/`hinj_`/`pn_`/`dtap_` на `yb_`, из-за чего `G9_Q4_GRAPH`/`G9_MTP_GRAPH` проигрывали устаревшие указатели и портили параллельный prefill/чекпоинты.

### Этап F — Внешние Jinja chat templates (`feat/chat-template-override`, `caba0b8`)
- Поддержка `--chat-template`, `--chat-template-file`, `--chat-template-kwargs`, env `G9_CHAT_TEMPLATE*` и Docker `CHAT_TEMPLATE_FILE` / `CHAT_TEMPLATE` / `CHAT_TEMPLATE_KWARGS`.
- Сторонние шаблоны **не бандлятся** в репозиторий или Docker-образ (внешний файл `/home/admin/llm/templates/qwen4-sharp.jinja`, 19 660 B).

### Этап G — Общий Tier 1 + Tier 2 runtime LoRA (`feat/lora-peft`, `605f3c9`)
- Поддержка **HuggingFace PEFT** (`.safetensors` + `adapter_config.json`, `F32`/`F16`/`BF16`, `r`, `lora_alpha`, `use_rslora`, `rank_pattern`, `alpha_pattern`, `fan_in_fan_out`) и **GGUF LoRA** (`*.gguf`).
- **Tier 1:** full-attention `q_proj`, `k_proj`, `v_proj`, `o_proj` (+ `indexer.q/k_proj`).
- **Tier 2:** GDN (`in_proj_qkv`, `in_proj_z`, fused `in_proj_qkvz`, `in_proj_a`, `in_proj_b`, fused `in_proj_ba`, `out_proj`), MoE `shared_expert` / dense FFN (`gate/up/down_proj`, fused `gate_up_proj`), `lm_head` (включая reduced-vocab draft head).
- Склейка нескольких LoRA по рангу при загрузке; per-rank нормализация в FP16 `[-1, 1]` + FP32 scale; точный FP64 merge для `ssm_alpha`/`ssm_beta` в F32 ROW; zero extra VRAM на `OVERLAP` Reader.
- `nt <= 8`: HIP-ядра с `-ffp-contract=off` (bit-exact `check-n`, совместимы с `G9_Q4_GRAPH=1` / `G9_MTP_GRAPH=1`).
- `nt > 8`: chunked FP16 `rocblas_gemm_ex` с FP32-аккумуляцией и `beta = 1.0` in-place.
- CLI: `--lora PATH[:SCALE]`, `--lora-scaled PATH SCALE`, env `G9_LORA`, Docker `LORA`.

---

## 4. Зафиксированные результаты тестов и бенчмарков на MI50

### 4.1. `feat/penalties-v2` (`e71ab19`) — живой 3-режимный A/B на `g9-server`

Все 8 сценариев: **8/8 `eq=True`, `lp_eq=True`, `3slot_eq=True`**; CPU `g9-sampler-test`: **153/153 PASS (`diff=0`)**; GPU `g9-pen-test`: **ALL PASS** (`pen_bit_diff=0`, `restore_diff=0`, `sumexp_rel_f64=3.3e-8..6.1e-8`, `k_topk_k64` 1000/1000 `mismatch=0`).

| Сценарий | STOCK (tok/s) | PR #64 (tok/s) | GPUv2 `e71ab19` (tok/s) | vs PR #64 |
| :--- | ---: | ---: | ---: | ---: |
| `1_qwen4_code` | 118.1 | 220.2 | **225.2** | `1.02×` |
| `2_qwen4_prose` | 114.5 | 155.4 | 147.8 | `0.95×` |
| `3_openai_topk0` | 99.1 | 130.8 | **212.1** | **`1.62×`** |
| `4_greedy_pres15` | 118.5 | 217.2 | **224.8** | `1.04×` |
| `5_topk50_repfreq` | 118.0 | 151.6 | **198.3** | **`1.31×`** |
| `6_neg_pres` | 118.3 | 206.8 | **206.5** | `1.00×` |
| `7_logprobs_pres` | 95.8 | 145.3 | **151.5** | `1.04×` (`lp_eq=True`) |
| `8_3slot_pres15` (3 слота) | 170.5 | 227.4 | **250.3** (`97.0–103.8`/слот) | **`1.10×`** (`3slot_eq=True`) |

### 4.2. `feat/chat-template-override` (`caba0b8`) — smoke-тесты на `3 × 320K`

- `g9-template-test`: **PASS** (все 8 уровней `reasoning_effort` на внешнем `/home/admin/llm/templates/qwen4-sharp.jinja`).
- Default Sharp + `top_k=0` + `presence_penalty=1.5`: **175.2 tok/s** (`has_think=True`).
- `reasoning_effort="medium"`: **206.0–210.2 tok/s**.
- `chat_template_kwargs={"terse": false, "enable_thinking": false}`: **184.5 tok/s**.
- `tools` + `tool_choice="required"`: **213.5 tok/s** (`{"city":"Moscow","metric":true}`).
- Vision 512×512 PNG (`mmproj-Q8_0.gguf`): **158.5 tok/s**, encode **206 ms**, свободно **974 MiB VRAM**, **`VmLck: 0 kB`**.

### 4.3. `feat/lora-peft` (`605f3c9`) — проверки с `Qwen4-35B-A3B-pi-adapted`

- `g9-lora-test`: **11/11 ALL PASS**:
  - Decode `nt=1..8`: `rel = 2.399e-4 .. 3.389e-4` (порог `2e-3`).
  - Prefill chunked GEMM `nt=16..300`: `rel = 3.577e-4 .. 4.013e-4` (порог `5e-3`).
  - `check-n` bit-exact (`nt=5` vs `5×nt=1`): **`diff_bits=0`**.
- `g9-gen --lora /home/admin/llm/loras/Qwen4-35B-A3B-pi-adapted --kv tq4 --check-n`:
  - `40 target matrices (max r=32, 13.77 MB VRAM)`
  - **`check-n: 0 of 14 columns differ from decode() (max |diff| 0) -> PASS`**
- Живая генерация `MTP=4` + `G9_MTP_GAP=4` + `G9_Q4_GRAPH=1` + `G9_MTP_GRAPH=1`:
  - **`179.0 tok/s`**, `1.78` accepted/cycle (гистограмма `3 12 1 1 6`), `PLE direct cache` `0.0608 ms/token`.
- Прод `ruby-prod:v229-lora` (без LoRA, `3 × 320K`):
  - Старт **25 s**, `systemd=active`, `/health` `{"status":"ok"}`, живой запрос: **`195.1 tok/s`** (`has_think: True`).

---

## 5. План нарезки чистых PR в апстрим

1. **PR #1 — `KV=tq4`** (`feat/kv-tq4`, 4-bit FWHT + Lloyd-Max KV + `g9-tq4-test.hip`)
2. **PR #2 — `IQ4_XS` fused + streamed MMQ + `k_gdn_pf_pre3`** (`feat/iq4xs-fast`)
3. **PR #3 — `PLE O_DIRECT + io_uring` + HIP Graphs (`G9_Q4_GRAPH`/`G9_MTP_GRAPH`) + Package 2B/2C** (`feat/decode-turbo`)
4. **PR #4 — GPU exact penalties v2 + фиксы `topk_scan256` и `in_aside_`** (`feat/penalties-v2`)
5. **PR #5 — Внешние chat templates (`--chat-template-file` / `CHAT_TEMPLATE_FILE`)** (`feat/chat-template-override`)
6. **PR #6 — Tier 1 + Tier 2 runtime LoRA (PEFT + GGUF)** (`feat/lora-peft`)
