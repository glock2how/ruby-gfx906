# PATCHES.md — наши патчи поверх апстрима G0ldd1/ruby-gfx906

Ветка **`patch/prefill-progress`** (форк `glock2how/ruby-gfx906`, remote `fork`):

- `ad7d996` гауги live-префилла в `/metrics`: `ruby_prefill_progress/tokens_total/tok_s/slot`;
- `36a45c3` forward-декларации `pf_begin/pf_mark/pf_end`;
- `4f55dab` реальные rate/прогресс: хук `Qwen35::pf_hook` на границах чанков префилла
  (`qwen4_host.inc`, `qwen35.hip`), `pf_mark` в g9-server, хук на `m_` и reader `rd_`;
- `9200a23` `tools/strata-telemetry-adapter.py` — адаптер strata-телеметрии для панелей TUI
  (deploy на HPC: `~/strata/telemetry-adapter.py`, systemd `ruby-telemetry-adapter.service`, порт 9932).

## Обновление апстрима

```sh
git fetch origin
git checkout patch/prefill-progress
git rebase origin/main          # или cherry-pick коммитов на новый тег
# пересобрать и протестировать (HPC): scripts/build.sh g9-server в build2 (GGML_HIP=ON!),
# образ: FROM ghcr.io/g0ldd1/ruby-gfx906:<tag> + COPY build2/bin/g9-server
# тест: гауги ruby_prefill_* под длинным запросом; TUI против адаптера.
git push fork patch/prefill-progress
```

⚠️ Бинарник для образа всегда из cmake с `-DGGML_HIP=ON` (`build2`), не из `scripts/build.sh`
(тот не передаёт GGML_HIP → vision-краш `ROCm0 unavailable`).

Прод HPC: образ `ruby-prefill:local` = тег 2.1.1 + наш бинарник; конфиг `~/strata/ruby-q4-service.sh`
(+ `G9_TUNE` UD-Q4_K_XL), бэкапы `.bak-pre-prefill`, `.bak-pre-tune`.
