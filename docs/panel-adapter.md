# Panel adapter (strata TUI)

Ruby exposes Prometheus text at `/metrics` only. The strata terminal client expects a JSON telemetry API, so a small
adapter translates between the two and adds host-level facts Ruby does not report. It runs next to the container and
serves the OpenAI-compatible panel endpoints plus the legacy JSON the rich overview reads.

## Endpoints

| Path | Payload |
| --- | --- |
| `/v1/telemetry` | strata schema v1 (`schema`, `server`, `runtime`, `hardware`, `rates`, `activity`, `recent`) |
| `/v1/status` | compact status (`state`, `engine`, `hardware`) |
| `/metrics` | legacy JSON (`live`, `engine`, `hardware`, `hardware_static`, `totals`, `requests`, `history`) — the rich overview source |
| `/health` | `{"status":"ok"}` |

Bearer auth is forwarded to Ruby for `/v1/models` and `/metrics`; the adapter itself listens on `ADAPTER_PORT`
(default 9932).

## What it reads

- **Prefill/generation:** `ruby_prefill_progress`, `ruby_prefill_tokens_total`, `ruby_prefill_tok_s`,
  `ruby_prefill_slot` gauges (added by `patch/prefill-progress`), `llamacpp:*` counters.
- **Recent requests:** tail of `docker logs <container>` — per-request prompt/output tokens, reused-cache tokens,
  durations, finish reasons.
- **GPU:** junction temperature (`temp2_input`), power draw and cap from `hwmon`, PCIe gen/width from
  `/sys/bus/pci`, estimated PCIe bandwidth from `rocm-smi --showbw` (sampled in a background thread).
- **Host:** CPU/RAM from `/proc`, disk throughput from `/proc/diskstats` (sectors 512 B), experts in VRAM from
  `g9-info --tensors`.

## Run

```sh
# host, next to the container
python3 telemetry-adapter.py &          # ADAPTER_* env: RUBY_URL, KEY_FILE, CONTAINER, G9_INFO, PORT
~/strata/tui.sh                         # strata monitor against http://127.0.0.1:9932
```

GNOME panels (`voxtype-indicator`) consume the separate `hpc-metrics` collector on :9935, which reads the same
prefill gauges for its progress bars.

## Local patch branch

`patch/prefill-progress` (fork `glock2how/ruby-gfx906`): prefill progress gauges + real rates from chunk-boundary
hooks (`Qwen35::pf_hook`), plus this adapter under `tools/`. Update flow: `git fetch origin && git rebase
origin/main`, rebuild in `build2` with `-DGGML_HIP=ON` (never the `scripts/build.sh` binary — it drops HIP and the
vision tower crashes), re-test the gauges under a long prompt, push the fork. Image: tag `2.1.1` + the patched
`g9-server` binary; keep the previous image/tag for rollback.
