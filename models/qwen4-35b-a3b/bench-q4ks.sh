#!/bin/bash
# Ruby vs llama.cpp on the PRODUCTION ring: ISTA GSQ-RCO Qwen4-35B-A3B Q4_K_S (2 shards, shard-2 = PLE ngram
# table). Same session, same file: decode (128 tokens) without MTP and at the production depths, prefill of
# 512 tokens. Three Ruby runs each, cooling gate before every run like bench.sh.
#
#   ./bench-q4ks.sh [RUBY_BIN_DIR] [LLAMA_BIN_DIR] [MODEL-00001-of-00002.gguf]
#
# Defaults:  RUBY_BIN_DIR = ~/git/ruby-gfx906/build2/bin   (g9-gen)
#            LLAMA_BIN_DIR = ~/git/llama.cpp/build-gfx906-r7/bin  (llama-bench)
#            MODEL = ~/llm/models/gsq-ista/Qwen4-35B-A3B-GSQ-RCO-Q4_K_S-00001-of-00002.gguf
# Env:  COOL=40   wait for an idle GPU and junction <= N C before every run (at most 10 min); 0: don't wait
#       RUN=      prefix for every command (e.g. a docker run ... for the ROCm runtime)
#       DEPTHS="0 1 3"   Ruby decode MTP depths; 3 is the production stack (see configs/*.env: G9_SPEC_ADAPT=0,
#                        G9_MTP_GAP=4, G9_MTP_VOCAB=65536 — the settings the separate 12-07 head file carries)
# The power cap is read and printed, never changed.
set -u
RB=${1:-$HOME/git/ruby-gfx906/build2/bin}
LB=${2:-$HOME/git/llama.cpp/build-gfx906-r7/bin}
M=${3:-$HOME/llm/models/gsq-ista/Qwen4-35B-A3B-GSQ-RCO-Q4_K_S-00001-of-00002.gguf}
COOL=${COOL:-40}; RUN=${RUN:-}; DEPTHS=${DEPTHS:-"0 1 3"}
D=$(for c in /sys/class/drm/card[0-9]*/device; do [ -f $c/gpu_busy_percent ] || continue; [ -n "${ROCR_VISIBLE_DEVICES:-}" ] && [ "GPU-$(cat $c/unique_id 2>/dev/null)" != "${ROCR_VISIBLE_DEVICES%%,*}" ] && continue; echo $c; break; done); H=$(ls -d $D/hwmon/hwmon* | head -1)
tl() { for t in $H/temp*_label; do [ "$(cat $t)" = "$1" ] && cat ${t%_label}_input && return; done; echo 0; }
rest() { [ "$COOL" = 0 ] && return
  while [ "$(cat $D/gpu_busy_percent)" -ge 10 ]; do sleep 5; done; sleep 60
  for i in $(seq 120); do [ $(tl junction) -le $((COOL * 1000)) ] && break; sleep 5; done; }
st() { echo "[cap $(($(cat $H/power1_cap) / 1000000)) W, junction $(($(tl junction) / 1000)) C]"; }
P="The history of the Roman Empire"

echo "== $(basename "$M") $(st)"
if [ "${SKIP_LLAMA:-0}" != 1 ]; then
rest; s=$(st)
export LD_LIBRARY_PATH="${LD_LIBRARY_PATH:+$LD_LIBRARY_PATH:}$LB"
LL=$($LB/llama-bench -m "$M" -ngl 99 -fa 1 -ot per_layer_token_embd=CPU -p 512 -n 128 -r 3 2>/dev/null |
  grep -E 'pp512|tg128' | awk -F'|' '{print $(NF-1)}' | tr -s ' ' | tr '\n' ' ')
if [ -z "$LL" ]; then
  # this ring is arch qwen4exp with the PLE ngram table as shard-2; an upstream llama.cpp may refuse it.
  echo "llama.cpp pp512 tg128: NOT LOADED (arch qwen4exp / PLE shard-2) — see the post notes $(st)"
else
  echo "llama.cpp pp512 tg128: $LL $s"
fi
fi
for r in 1 2 3; do rest; s=$(st)
  echo "ruby prefill 512 r$r: $($RUN $RB/g9-gen "$M" --pp 512 2>&1 | grep -oE 'run 2: [0-9.]+ s \([0-9.]+ tok/s\)') $s"; done
for d in $DEPTHS; do for r in 1 2 3; do rest; s=$(st)
  if [ $d = 3 ]; then export G9_SPEC_ADAPT=0 G9_MTP_GAP=4 G9_MTP_VOCAB=65536; else unset G9_SPEC_ADAPT G9_MTP_GAP G9_MTP_VOCAB; fi
  echo "ruby decode mtp $d r$r: $($RUN $RB/g9-gen "$M" -p "$P" --temp 0 -n 128 --mtp $d 2>&1 |
    grep -oE 'decode [0-9]+ tokens.*' | tail -1) $s"; done; done
echo "== done"
