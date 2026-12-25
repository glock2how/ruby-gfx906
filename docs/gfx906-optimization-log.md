# Полный инженерный отчёт: ускорение Qwen4-35B-A3B на AMD Instinct MI50 (`gfx906`)

Этот документ фиксирует весь путь оптимизации форка [`glock2how/ruby-gfx906`](https://github.com/glock2how/ruby-gfx906) поверх апстрима [`G0ldd1/ruby-gfx906`](https://github.com/G0ldd1/ruby-gfx906): методологию замеров (KLD, паритет, ELF VGPR/spill аудит, `G9_PARTS`), хронологию всех 7 волн оптимизаций с ветками, коммитами и таблицами замеров, сравнение `ISTA Q4_K_S` vs `UD-Q4_K_XL`, два найденных скрытых GPU-бага и актуальную очищенную (без ключей) конфигурацию продакшена `ruby-prod:v229-lora`.

English version for upstream review: [docs/gfx906-optimization-report.md](gfx906-optimization-report.md).

---

## 1. Железо, целевая модель и постановка задачи

- **GPU:** AMD Instinct MI50 32 GiB (`gfx906:sramecc+:xnack-`, 32 752 MiB VRAM, power cap 165 W, ROCm 7.14.0-gfx906)
- **CPU / RAM / Disk:** Intel i5-14400 (10C/16T), 31 GiB RAM, PCIe NVMe (`nvme0n1`, сектор 512 B, Linux 7.3.9 с поддержкой `io_uring`)
- **Основная продовая модель:** `ISTA Qwen4-35B-A3B-GSQ-RCO-Q4_K_S` (`19.94 GB` весов в VRAM против `24.46 GB` у `UD-Q4_K_XL`, + n-gram PLE таблица `21.76 GB`)
- **Цель:**
  1. Убрать разрыв по скорости между компактной `Q4_K_S` (с `IQ4_XS` экспертами) и быстрой `UD-Q4_K_XL`.
  2. Снизить расход VRAM под KV-кэш без потери качества (`KLD` / `PPL` / `NIAH`), чтобы на одной MI50 32 GiB поместился максимальный многослотовый контекст **вместе с GPU Vision и `OVERLAP=1` Reader**.
  3. Убрать `mlock` на 21.8 GB хост-RAM (`G9_PLE_LOCK=1`) без спайков латентности.
  4. Держать декод `>80–100 tok/s` даже во время параллельного префила второго слота и без просадок на penalties (`presence_penalty` / `repeat_penalty` / `top_k=0`).
  5. Добавить внешние Jinja chat-шаблоны (без бандлинга в образ) и общую поддержку runtime LoRA (PEFT `.safetensors` + GGUF).

---

## 2. Сводный итог: Было (`v224`, `q8_0` KV) → Стало (`v229`, `tq4` KV)

| Метрика (`ISTA Q4_K_S`, MI50 165 W) | Было (`v224`, `q8_0`) | Стало (`v229`, `tq4`) | Эффект |
|---|---:|---:|---|
| **Контекст в VRAM (+ Vision + Reader `OVERLAP=1`)** | `2 × 310K` (впритык) | **`3 × 320K` (`960K` суммарно)** | **`+55%` контекста, +1 слот, 4K Vision влезает** |
| **Цена KV-кэша на токен (1 слот)** | `15 KiB/tok` (`q8_0`) | **`9 KiB/tok`** (`tq4`, 136 B/head) | **−40% суммарного KV+индекс** (`−3.7 GB` на `2×310K`) |
| **Prefill `pp1024`** (`g9-gen`, `PCHUNK=1024`) | `1,186.6 tok/s` | **`1,872.1 tok/s`** | **`+57.8%`** |
| **Prefill `pp8192`** (`g9-gen`, `PCHUNK=2048`) | `1,143.6 tok/s` | **`1,707.5 tok/s`** | **`+49.3%`** (`FFN −34.6%`, `GDN −8.6%`) |
| **Prefill `pp32768`** (`g9-gen`, `PCHUNK=2048`) | `1,136.6 tok/s` | **`1,645.4 tok/s`** (`19.9 s`) | **`+44.8%`** |
| **Живой сервер `295.7K` (~300K cold prefill)** | `~5.0–5.5 мин` | **`3.75 мин`** (`225.3 s`, `1,312.7 tok/s`) | **−1.5 мин**; `374K` за **`4.93 мин`** (`1,269 tok/s`) |
| **Decode `MTP0` solo (`d1K`)** | `102.7 tok/s` | **`135.6 tok/s`** | **`+32.0%`** |
| **Decode `MTP0` sampled (`K=64, temp=0.6`)** | `110.5 tok/s` | **`138.4 tok/s`** (`0 bytes diff`) | **`+25.2%`** |
| **Decode `MTP3/4` code (`d1K`, `g9-gen`)** | `154.9 tok/s` (`MTP3`) | **`219.1 tok/s`** (`MTP4`, `v227+`) | **`+41.4%`** |
| **Decode `MTP3/4` code (`d32K`, QSA)** | `166.4 tok/s` (`MTP3`) | **`215.3 tok/s`** (`MTP4`, `3.20 tok/cycle`) | **`+29.4%`** |
| **Decode во время префила (`OVERLAP=1`)** | `32.9 tok/s` (`CUS=56`) | **`101.7 tok/s`** (`2×380K`) / **`81–90 tok/s`** (`3×320K`) | **`×3.09`** (Reader `1,367–1,402 tok/s`) |
| **Live penalties (`OpenAI top_k=0, pres=1.5`)** | `99.1 tok/s` (`STOCK`) | **`212.1 tok/s`** (`G9_PEN_GPU=1`) | **`×2.14` vs STOCK**, **`×1.62` vs PR #64** |
| **Live 3 слота с penalties (`pres=1.5`)** | `170.5 tok/s` (`STOCK`) | **`250.3 tok/s`** (`97–104`/слот) | **`×1.47` vs STOCK**, **`×1.10` vs PR #64** |
| **Хост RAM (`VmLck` / `VmRSS`)** | `21.76 GB` / `~22 GB` | **`0 kB` / `1.4–2.1 GiB`** (`O_DIRECT` + `io_uring`) | **`−20 GB` RAM (×15)**, `0` спайков |
| **Холодный старт до `/health ok`** | `75–80 s` (`mlock`) | **`22–25 s`** | **`×3.2` быстрее** |

---

## 3. Методология проверки качества, паритета и профилирования

Каждое изменение проходило 4 обязательных гейта на реальной MI50:

### 3.1. Качество (`g9-kld` против BF16 эталона, 1 020 позиций)

**ISTA `Q4_K_S` против BF16 `ista-ub1.kldbase` (base PPL = `8.8341`):**

| Режим | Mean KLD | Median KLD | Same Top-1 | PPL | Примечание |
|---|---:|---:|---:|---:|---|
| `f16` (`--prefill`) | `0.0438` | `0.0176` | `90.59%` | `8.8108` | Эталон KV |
| `q8_0` новый (`--prefill`) | `0.0476` | `0.0173` | `90.39%` | `8.8371` | Быстрый `sdot4` + `Gemm::attn` |
| **`tq4` новый (`--prefill`)** | **`0.0592`** | **`0.0234`** | **`90.10%`** | **`8.8306`** | **PPL лучше `q8_0` (`8.8306` vs `8.8371`)** |
| `f16` (decode, до `IQ4_FUSE`) | `0.0480` | `0.0167` | `90.00%` | `8.8682` | Старый unfused `IQ4_XS` |
| **`f16` (decode, с `IQ4_FUSE=1`)** | **`0.0420`** | — | — | **`8.7911`** | **Точнее за счёт точных `ysum`/`ys16`** |
| `q8_0` (decode) | `0.0453` | `0.0164` | `89.80%` | `8.8279` | — |
| **`tq4` (decode)** | **`0.0581`** | **`0.0219`** | **`89.41%`** | **`8.8565`** | Дельта Mean KLD всего `+0.010` |
| `IQ4_STREAM=1` (`--prefill`, `f16`) | `0.043836` | — | — | `8.8108` | **Бит-в-бит идентично до 6 знаков** |

**`Swift-Q4_K_XL` против BF16 `ud-ub1.kldbase`:**
- PPL: `f16 = 8.5903`, `q8_0 = 8.4228`, **`tq4 = 8.5196`** (на 4-битном `TQ4` PPL даже ниже `f16`).

### 3.2. Аппаратные юнит-тесты и паритет на MI50

- **`g9-tq4-test` (`tools/g9-tq4-test.hip`):**
  - `tq4_lut4_i8` (`v_perm_b32` + `v_xad_u32`): **bit-exact** по всем 256×4 нибблам.
  - `FWHT-256` block & Wave64: `block_err = 3.81e-6`, `wave64_err = 3.81e-6`, `dot_err = 1.87e-5`.
  - `TQ4` outlier SQNR (12× выбросы): **`20.84 dB`**.
  - QSA `TQ4` (`dot4=0` vs `dot4=1` `sdot4`): оба **`19.01 dB`** (`0.00 dB` потерь от `sdot4`).
- **Сквозной паритет на реальной `ISTA Q4_K_S`:**
  - `--check-pf` (3 793 поз., через границу 2K в QSA): `q8_0` mean KLD `0.0103` (`96.9%` same top), `tq4` mean KLD `0.0136` (`96.1%` same top) → **PASS**.
  - `--check-n --mtp 3`: **0 из 14/24 колонок отличаются (`max |diff| = 0`)** → **PASS**.
  - `--batch 2`: **2/2 слота побитово идентичны solo decode** → **PASS**.
  - **Dual-Needle NIAH на `373,619` токенах через 4-битный `TQ4`:** обе иглы (`VEGA20-HBM2-4096BIT` на ~15K и `TQ4-HADAMARD-380K` на ~187K) извлечены символ-в-символ → **PASS**.
- **Сэмплер, штрафы, шаблоны, LoRA:**
  - `g9-sampler-test`: **153/153 PASS (`diff=0`)**.
  - `g9-pen-test`: **ALL PASS** (`pen_bit_diff=0`, `restore_diff=0`, `sumexp_rel_f64=3.3e-8..6.1e-8`, `k_topk_k64` 1000/1000 `mismatch=0`).
  - `g9-template-test`: **PASS** (все 8 уровней `reasoning_effort` на внешнем `qwen4-sharp.jinja`).
  - `g9-lora-test`: **11/11 ALL PASS** (decode `rel=2.4e-4..3.4e-4`, prefill GEMM `rel=3.6e-4..4.0e-4`, `check-n` `nt=5` vs `5×nt=1` `diff_bits=0`).

### 3.3. Профилирование (`G9_PARTS=1`, `G9_MTP_PROF=1`) и ELF VGPR/spill аудит

- **Аудит ROCm ELF (`llvm-objdump` / метаданные компилятора):** каждое новое HIP-ядро проверялось на отсутствие scratch-спиллов (`SCR=0`) и высокую occupancy на `gfx906`:
  - `k_attn_sel<8, KV_TQ4>`: **`45–46 VGPRs, OCC=5, SCR=0`** (при `G9_QSA_TQ4_FAST=0`, лучше `q8_0`).
  - `k_q4_down_ug` (`IQ4_XS` deduplicated LUT-hoisted down): **`56 VGPRs, SCR=0`**.
  - `k_topk_k64`: **`49/52 VGPRs, SCR=0`**; `k_topk_k2`: **`10–14 VGPRs, SCR=0`**.
- **Разбор фаз декода (`G9_PARTS=1` на `ISTA Q4_K_S`):**
  - `MTP0` (`depth=1K`): перенос `IQ4_XS` на fused `q4_moe` обвалил FFN с **`3.896 → 2.364 ms`** (**−39.3%**).
  - `MTP3` (`depth=1K`, 2/3/4 колонки): FFN упал с **`5.06 / 5.84 / 6.73 ms`** → **`3.42 / 4.08 / 5.09 ms`** (fused) → **`3.13 / 3.52 / 4.48 ms`** (с `G9_R9_VER=1 + G9_R3_MOE=3`, **до −39.7%**).
- **Почему `RotorQuant` не нужен поверх `TQ4`:**
  - `FWHT-256` смешивает все 256 координат равномерно (vs группы по 3/4 у роторов), имеет **0 параметров, 0 чтений памяти и 0 байт LDS** (8 регистровых DPP/swizzle-стадий в Wave64 ≈ `0.05 ms`), а `TQ4` уже дал **0.000 потерь PPL** (`8.8306` vs `8.8371` у `q8_0`).

---

## 4. Хронология всех 7 волн оптимизаций (ветки и коммиты)

База апстрима: `origin/main` (`545065f` → актуальный `f1cfe90`).

### Волна 1 — Быстрый `q8_0` attention и 4-битный `TQ4` KV-кэш
- Ветки: `feat/q8-fast-attn` (`c16ee43`), `feat/kv-tq4` (`54468f5`), Docker `KV=tq4` (`089451e`).
- **Что сделано:**
  - Бесчастичные QSA-ядра `k_qs_e2_q8`/`k_qs_v2_q8` и `k_qs_e2_tq4`/`k_qs_v2_tq4` с `sdot4` (`v_dot4_i32_i8`) и `v_perm_b32` LUT.
  - Плотный prefill через `Gemm::attn` (`rocBLAS`) + fused inverse-FWHT + gate (`G9_ATTN_PF_Q8=1`).
  - 4-битный KV-кэш `TQ4` ([kv_tq4.cuh](file:///home/admin/git/ruby-gfx906/src/kernels/kv_tq4.cuh)): ортогональный FWHT-256 + симметричный 16-уровневый Lloyd-Max с per-64 least-squares масштабами (`136 B/head`).
- **Замеры Stage 2A (MI50 165 W, `ISTA Q4_K_S`):**

| Длина / режим | `q8_0` OLD | `q8_0` NEW (`sdot4`) | **`tq4` NEW** | `f16` BASE | Прирост vs `q8_0` OLD |
|---|---:|---:|---:|---:|---:|
| `pp1024` (`PCHUNK=1024`) | `1,186.6` | `1,530.4` | **`1,530.6`** | `1,533.8` | **`+29.0%`** |
| `pp8192` (`PCHUNK=1024`) | `1,143.6` | `1,392.7` | **`1,398.3`** | `1,417.5` | **`+22.3%`** |
| `pp32768` (`PCHUNK=1024`) | `1,136.6` | `1,339.1` | **`1,348.4`** | `1,366.6` | **`+18.6%`** |
| `pp32768` (`PCHUNK=2048`) | `1,136.6` | `1,390.1` | **`1,400.3`** | `1,366.6` (@1024) | **`+23.2%` (быстрее `f16`)** |
| `pp32768` (`PCHUNK=4096`) | — | — | `1,358.7` | — | Оптимум: `PCHUNK=2048` (для макс. скорости) / `1024` (для макс. слотов) |

### Волна 2 — Fused `IQ4_XS` + Streamed MMQ + `GDN BF16 pre3` + `SuffixIndex`
- Ветка: `feat/iq4xs-fast` (`753d36e`, `d67bf74`, `ec0a3a0`, `089451e`).
- **Что сделано:**
  - `753d36e`: возврат `IQ4_XS` / `Q3_K` / `Q2_K` экспертов `Q4_K_S` на fused путь `q4_moe` (41/41 слоёв) и streamed MMQ prefill (`G9_MMQ_NC=16`, `G9_MMQK_TB=4`, `G9_MOE_DEV=1`). `NC=16` (`1,662.1 tok/s`, FFN `387.7 ms`) обогнал `NC=32` (`1,646.4 tok/s`, `400.9 ms`) за счёт лучшего `TB=4` occupancy.
  - `d67bf74`: разблокировка `k_gdn_pf_pre3` для `BF16`/`F32` `ssm_alpha`/`ssm_beta` + hoist `expf` в `k_gdn_pf_scan_c` (`GDN −8.6%` на префиле).
  - `ec0a3a0`: $O(1)$ инкрементальный [suffix_ctl.h](file:///home/admin/git/ruby-gfx906/src/core/suffix_ctl.h) + confidence gating + быстрый пропуск MTP на длинных совпадениях (разгоняет правки кода до `276–298 tok/s` с 0 байт отличий).
- **Контрольный замер лоб-в-лоб `ISTA Q4_K_S` vs `UD-Q4_K_XL` (на одном движке `v225` + `TQ4`):**

| Метрика (MI50 165 W) | `ISTA Q4_K_S` | `UD-Q4_K_XL` | Вывод |
|---|---:|---:|---|
| Веса в VRAM | **`19.94 GB`** | `24.46 GB` | **`−4.52 GB`** |
| Безопасный контекст (`2 слота + Vision Q8 + Reader`) | **`2 × 380K`** (`1.3–1.5 GB` free) | `2 × 180K` (`0.96 GB` free) | **`×2.11` больше контекста** |
| `pp1024` / `pp32768` (`g9-gen`) | `1,872.1` / `1,645.4 tok/s` | `1,957.5` / `1,700.1 tok/s` | Разрыв всего `3.2–4.4%` |
| Live сервер `40K` / `165K` префил | `1,525.8` / `1,408.2 tok/s` | `1,580.7` / `1,451.8 tok/s` | Разрыв всего `3.0–3.5%` |
| Decode `MTP0` solo (`d1K`) | **`122.4 tok/s`** | `121.0 tok/s` | **`Q4_K_S` быстрее (`+1.2%`)** |
| Decode `Batch 2` (`MTP0`) | `200.2 tok/s` | `202.5 tok/s` | Паритет (`−1.1%`) |
| Live `MTP3` (`~165K`) | **`164.4 tok/s`** (`16.5 ms`/цикл) | `167.0 tok/s` (`17.0 ms`/цикл) | Цикл `Q4_K_S` быстрее |

Компромисс «быстрый `UD-Q4_K_XL` vs длинный `Q4_K_S`» был полностью снят.

### Волна 3 — `PLE O_DIRECT + io_uring`, `OVERLAP` тюнинг и `decode-turbo` (Packages 2A/2B/2C)
- Ветка: `feat/decode-turbo` (`7429e0e`, `6b72349`, `549f5c3`, `1ba9382`, `b3f2ff0`).
- **Почему `PLE` спайковал без `mlock`:** на 31 GiB RAM `madvise(MADV_WILLNEED)` на `21.76 GB` `mmap` запускал синхронный direct reclaim ядра Linux.
- **Решение ([ple_io.h](file:///home/admin/git/ruby-gfx906/src/core/ple_io.h)):** чтение с NVMe через `O_DIRECT` (автодетект выравнивания 512 B) + беззависимый `io_uring` + 4-way горячий RAM-кэш (`G9_PLE_CACHE_MB=2048`) + кольцевой `PleAhead` для префила + `ple_prefetch_tok` в параллель с MTP + `MADV_DONTNEED`.
  - Итог: **`VmLck: 0 kB`**, **`VmRSS: 1.4–2.1 GiB`** (экономия **20 GB RAM**), холодный старт **`75–80 s → 21–25 s`**, `ple gather` **`0.0007–0.06 ms/tok`** без спайков.
- **Тюнинг `OVERLAP=1`:** снижение `G9_READ_CUS` с `56` → **`12`** + высокоприоритетный HIP-стрим для Writer (`G9_HIP_PRIO=1`) подняло параллельный декод во время префила в **3.09×** (`32.9 → 101.7 tok/s`), при этом одиночный Reader без писателя всё равно забирает все 60 CU.
- **HIP Graphs & ядра 2B/2C:**
  - `G9_Q4_GRAPH=1` (слои `1..39 + lm_head`, слой 0 снаружи для перекрытия с `ple_gather()`), `G9_MTP_GRAPH=1` (`blk.40 + draft_head`).
  - LUT-hoisted `IQ4_XS` `gu_g` (`gmin=4`) и дедуплицированный `down_ug` (`G9_DOWN_G=1`, `down_gmin=4`).
  - Расширение `G9_R6_HC` (`NT<=5`), `R9_VER`/`R3_MOE=3` (`NT<=8`), `G9_R5_ROUTER=1`, `G9_R8_FUSE=1`, коалесцированный `k_qsa_score_c`, DPP `row16_sum` в GDN, radix `top-k64` (`G9_TOPK_FAST=1`, `110.5 → 138.4 tok/s` на sampled `K=64`), добавлен отсутствовавший в образе `Qwen4-35B-A3B-GSQ-RCO-Q4_K_S.tune` (`+~10 tok/s`).
  - `G9_QSA_TQ4_FAST=0` по умолчанию (bit-exact, 46 VGPR, 0 spill).

### Волна 4 — Мёрж апстрима `v2.2.2` + `G9_PCHUNK=1024` → выход на `3 × 320K` + `4K Vision`
- Ветка: `test/v227-upstream-merge` (`c27e418`).
- **Ловушки при мёрже `v2.2.2` (+97 коммитов):**
  - В новых ядрах апстрима (`k_q4_r19_prep`, `r20_attn`, `q4_r13_attn`, `q4_r17_attn`) проверки `!kvq8_` трактовали наш `KV_TQ4` как `FP16` — везде заменено на `kv_type_ == KV_F16` / `kv_type_ != KV_TQ4`.
  - `k_q4_r19_prep` и `k_q4_r20_split` защищены `&& !gpos_dev_` для совместимости с HIP Graphs.
  - Включены 8 проверенных lossless-флагов `v2.2.2` (`R17_COMMIT`, `R17_KV`, `R23_QGRID`, `R13_GDN`, `R20_GDN`, `R22_SEG`, `R19_CAP`, `R19_IC`): **`+7.8 tok/s`** на коде (`207.9 → 215.7 tok/s`), **`+13.4 tok/s`** на прозе, `0 bytes diff`, `0 VRAM`.
  - **`MTP=4` vs `MTP=3` (`v227`, `0 bytes diff`):** Code d1K `208.5 → 219.1 tok/s` (`+5.1%`), Code d32K `187.3 → 215.3 tok/s`, Prose d1K `156.6 → 165.8 tok/s` (`+5.9%`).
- **Прорыв по VRAM — `G9_PCHUNK=2048 → 1024`:**
  - Освободил **`+1,468 MiB` VRAM** (Reader при старте `1.85 GB → 1.08 GB`, ленивый рост на 64K `+381 → +241 MiB`, цена на префиле 64K всего **`−1.6%`**: `1,389.8 → 1,367.4 tok/s`, по декоду **`0%` потерь**).
  - Это позволило поднять прод до **`3 × 320K` (`960K` суммарно)** с `OVERLAP=1` Reader, `mmproj-Q8_0` GPU (`FA72`) и прохождением **живого 4K Vision (`3840×2160` → `4,080` токенов)**:
    - Старт `/health ok`: **`23 s`**, свободно **`1,319 MiB` VRAM**.
    - Solo code (`temp=1.0, top_k=20`): **`175.9 tok/s`**.
    - 3 слота одновременно (`G9_MTP_BUDGET=1`): **`214.9 tok/s`** (`71.7 / 76.4 / 75.7`/слот).
    - `OVERLAP` (64K cold prefill + writer): Reader **`1,366.7 tok/s`**, Writer **`81.4 tok/s`**.
    - Vision `1920×1088`: **`157.6 tok/s`** (`610 MiB` free).
    - **Vision 4K `3840×2160`:** **PASS**, encode **`6.84 s`**, decode **`165.2 tok/s`**, steady free VRAM **`217 MiB`**.

### Волна 5 — GPU Exact Penalties v2 + 2 критических GPU-фикса
- Ветка: `feat/penalties-v2` (`a52b0d9`, `e71ab19`).
- **Что сделано:**
  - `k_pen_apply` / `k_pen_restore` на GPU (побитово exact IEEE-754 с `llama.cpp`, 0 VRAM — 557 KiB pinned RAM, `PEN_MAX=8192`), `k_row_sumexp_p1/p2` (точный FP64 softmax `Z` для `top_k=0` и `top_k >= 64`), точный full-vocab penalized MTP draft argmax/gap, поддержка `G9_MTP_BUDGET=1`.
  - **Багфикс #1 (`topk_scan256` LDS WAR race):** в `k_topk_k64_p1/p2` чтение `wsum[0..3]` после `__syncthreads()` гонялось с записью следующей волны; починено чтением `tot` до второго барьера (0 доп. барьеров, `1000/1000 mismatch=0`).
  - **Багфикс #2 (`in_aside_` HIP Graph guard):** `Aside` в `pf_yield(true)` подменял указатели `t_`/`hres_`/`hinj_`/`pn_`/`dtap_` на `yb_`, из-за чего `G9_Q4_GRAPH`/`G9_MTP_GRAPH` проигрывали устаревшие адреса и портили параллельный префил/чекпоинты.
- **Живой 3-режимный A/B на `g9-server` (8/8 `eq=True`, `lp_eq=True`, `3slot_eq=True`):**

| Сценарий | STOCK | PR #64 | **GPUv2 (`e71ab19`)** | vs PR #64 |
|---|---:|---:|---:|---:|
| `1_qwen4_code` | `118.1` | `220.2` | **`225.2 tok/s`** | `1.02×` |
| `2_qwen4_prose` | `114.5` | `155.4` | `147.8 tok/s` | `0.95×` |
| `3_openai_topk0` (`top_k=0, pres=1.5`) | `99.1` | `130.8` | **`212.1 tok/s`** | **`1.62×`** |
| `4_greedy_pres15` | `118.5` | `217.2` | **`224.8 tok/s`** | `1.04×` |
| `5_topk50_repfreq` (`top_k=50`) | `118.0` | `151.6` | **`198.3 tok/s`** | **`1.31×`** |
| `6_neg_pres` (`pres=-0.5`) | `118.3` | `206.8` | **`206.5 tok/s`** | `1.00×` |
| `7_logprobs_pres` | `95.8` | `145.3` | **`151.5 tok/s`** | `1.04×` (`lp_eq=True`) |
| `8_3slot_pres15` (3 слота) | `170.5` | `227.4` | **`250.3 tok/s`** (`97–104`/слот) | **`1.10×`** |

### Волна 6 — Внешние Jinja chat templates (без бандлинга)
- Ветка: `feat/chat-template-override` (`caba0b8`).
- CLI/Env/Docker: `--chat-template-file`, `--chat-template`, `--chat-template-kwargs`, `CHAT_TEMPLATE_FILE`, `CHAT_TEMPLATE`, `CHAT_TEMPLATE_KWARGS`.
- Сторонние шаблоны полностью вынесены из репо и Docker-образа; в проде используется внешний файл `/home/admin/llm/templates/qwen4-sharp.jinja` (19 660 B).
- Live smoke на `3×320K`: default `top_k=0 + pres=1.5` **`175.2 tok/s`**, `reasoning_effort="medium"` **`206–210.2 tok/s`**, `tools + required` **`213.5 tok/s`**, Vision 512×512 **`158.5 tok/s`** (`206 ms` encode).

### Волна 7 — Общая runtime-поддержка Tier 1 + Tier 2 LoRA (PEFT + GGUF)
- Ветка: `feat/lora-peft` (`605f3c9`).
- Файлы: [lora.h](file:///home/admin/git/ruby-gfx906/src/core/lora.h), [lora.cpp](file:///home/admin/git/ruby-gfx906/src/core/lora.cpp), [lora.hip](file:///home/admin/git/ruby-gfx906/src/kernels/lora.hip), [g9-lora-test.hip](file:///home/admin/git/ruby-gfx906/tools/g9-lora-test.hip).
- Поддерживает **PEFT** (`.safetensors` + `adapter_config.json`, `F32`/`F16`/`BF16`, `r`, `lora_alpha`, `use_rslora`, `rank_pattern`, `alpha_pattern`, `fan_in_fan_out`) и **GGUF LoRA**, стек из нескольких адаптеров, Tier 1 (`q/k/v/o_proj` + `indexer`) + Tier 2 (GDN `in_proj_qkv/z/qkvz/a/b/ba/out_proj`, `shared_expert`/dense FFN, `lm_head`), HIP Graph capture (`nt<=8`), chunked FP16 `rocBLAS` prefill (`nt>8`), shared read-only веса на `OVERLAP` Reader.
- Живой тест на **`harness-hub/Qwen4-35B-A3B-pi-adapted`** (`r=32`, `alpha=64`, 80 тензоров → 40 матриц, **`13.77 MB` VRAM**):
  - `--check-n` с `G9_Q4_GRAPH=1`: **`0 of 14 columns differ (max |diff| 0) -> PASS`**.
  - Живой `MTP=4` + `G9_MTP_GAP=4` + `G9_Q4_GRAPH=1` + `G9_MTP_GRAPH=1`: **`179.0 tok/s`** (`1.78` accepted/cycle).

---

## 5. Текущая очищенная настройка продакшена (без ключей)

Образ: `ruby-prod:v229-lora` (`RUBY_COMMIT=605f3c9`, `3 × 320K`, `systemd=active`, старт 25 s, `VmLck: 0 kB`, `VmRSS: ~2.0 GiB`).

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
# Optional runtime LoRA (adds 13.77 MB VRAM for pi-adapted):
#   -e LORA=/models/loras/Qwen4-35B-A3B-pi-adapted
```

---

## 6. Карта веток в форке и открытых PR

### Открытые PR (каждый строго по 1 коммиту поверх `origin/main` `f1cfe90`)
1. **PR #94** (`pr/01-tq4-iq4xs-ple-graphs`, `6d1200b`) → `G0ldd1/ruby-gfx906:main`: https://github.com/G0ldd1/ruby-gfx906/pull/94
2. **PR #1 (stacked в форке)** (`pr/02-penalties-v2`, `5aea9d2`) → `glock2how/ruby-gfx906:pr/01-tq4-iq4xs-ple-graphs`: https://github.com/glock2how/ruby-gfx906/pull/1
3. **PR #95** (`pr/05-chat-template-override`, `1ea325c`) → `G0ldd1/ruby-gfx906:main`: https://github.com/G0ldd1/ruby-gfx906/pull/95
4. **PR #96** (`pr/06-lora-peft`, `62775b4`) → `G0ldd1/ruby-gfx906:main`: https://github.com/G0ldd1/ruby-gfx906/pull/96

### Сводная прод-ветка и гранулярные ветки на `fork`
- `prod/v229-3x320k` — полный объединённый стек прода (`v2.2.2` + все 7 волн + оба отчёта).
- `feat/q8-fast-attn` (`c16ee43`), `feat/kv-tq4` (`54468f5`), `feat/iq4xs-fast` (`089451e`), `feat/decode-turbo` (`b3f2ff0`), `test/v227-upstream-merge` (`c27e418`), `feat/penalties-v2` (`e71ab19`), `feat/chat-template-override` (`caba0b8`), `feat/lora-peft`.
