#!/usr/bin/env python3
"""Strata-telemetry adapter for ruby g9-server on HPC (v2).

Отдаёт read-only контракт strata TUI (terminal/strata_cli/client.py):
  GET /v1/telemetry  -> JSON schema_version 1
  GET /v1/status     -> упрощённый снимок
  GET /health        -> {"status":"ok"}
Источники:
  - ruby /metrics (HTTP, 9931): gauge/counter, live-префилл (ruby_prefill_*);
  - docker logsruby-контейнера: точные строки запросов (prompt/reused/generated/tok/s)
    для панели Recent requests; admin в группе docker, CLI `docker logs -f`;
  - /sys/class/drm + /proc/meminfo: GPU/RAM.
Bearer = ключ ruby (~/strata/apikey-q4.txt), читается при старте, не логируется.
"""
import json
import os
import re
import subprocess
import threading
import time
import urllib.request
from collections import deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

RUBY = os.environ.get("ADAPTER_RUBY_URL", "http://127.0.0.1:9931")
KEY_FILE = os.environ.get("ADAPTER_KEY_FILE", "/home/admin/strata/apikey-q4.txt")
CONTAINER = os.environ.get("ADAPTER_CONTAINER", "ruby-q4-run")
PORT = int(os.environ.get("ADAPTER_PORT", "9932"))
BOOT = time.time()

REQ_RE = re.compile(
    r"slot (\d+): waited ([\d.]+) s, read ([\d.]+) s, wrote ([\d.]+) s: "
    r"prompt (\d+) \((\d+) reused\), (\d+) generated \((\w+)\), ([\d.]+) tok/s")

def read_key():
    with open(KEY_FILE) as f:
        return f.read().strip()

KEY = read_key()

_state_lock = threading.Lock()
recent = deque(maxlen=50)          # completed requests from the log
held_tokens = 0                    # approximate context held by the slot
live = {"state": "idle", "slot": -1, "prompt": 0, "read": 0, "generated": 0, "tok_s": None}

def metrics():
    req = urllib.request.Request(RUBY + "/metrics", headers={"Authorization": "Bearer " + KEY})
    out = {}
    with urllib.request.urlopen(req, timeout=5) as r:
        for line in r.read().decode("utf-8", "replace").splitlines():
            if line.startswith("#") or " " not in line:
                continue
            name, val = line.split(" ", 1)
            try:
                out[name] = float(val)
            except ValueError:
                pass
    return out

def model_id():
    req = urllib.request.Request(RUBY + "/v1/models", headers={"Authorization": "Bearer " + KEY})
    with urllib.request.urlopen(req, timeout=5) as r:
        d = json.load(r)
    return d["data"][0]["id"] if d.get("data") else "ruby"

def log_tail():
    """Follow `docker logs -f` of the ruby container; parse completed-request lines."""
    global held_tokens
    since = None
    while True:
        try:
            p = subprocess.Popen(["docker", "logs", "-f", "--tail", "20", CONTAINER] if not since else ["docker", "logs", "-f", "--since", since, CONTAINER],
                                 stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
            for line in p.stdout:
                m = REQ_RE.search(line)
                if not m:
                    continue
                slot, wait, read, write, prompt, reused, gen, finish, toks = m.groups()
                dur = float(read) + float(write)
                row = {"id": f"req-{len(recent) + 1}", "time": time.time(), "duration_s": dur,
                       "finish": finish, "prompt_tokens": int(prompt), "reused": int(reused),
                       "output_tokens": int(gen), "prompt_ms": float(read) * 1000, "decode_ms": float(write) * 1000}
                with _state_lock:
                    recent.append(row)
                    held_tokens = int(prompt) + int(gen)
                since = time.strftime("%Y-%m-%dT%H:%M:%S", time.gmtime())
        except Exception:
            pass
        time.sleep(2)

def gpu_devices():
    """One row per DRM card (cardN only): VRAM, util, junction temp, power, PCIe link."""
    import glob
    GEN = {2.5: 1, 5.0: 2, 8.0: 3, 16.0: 4, 32.0: 5}
    hwmons = []
    for h in sorted(glob.glob("/sys/class/hwmon/hwmon*")):
        try:
            if open(os.path.join(h, "name")).read().strip() == "amdgpu":
                hwmons.append((os.path.realpath(os.path.join(h, "device")), h))
        except OSError:
            continue
    rows = []
    try:
        cards = sorted(os.listdir("/sys/class/drm"))
    except OSError:
        return rows
    for card in cards:
        if not re.fullmatch(r"card\d+", card):
            continue
        dev = os.path.join("/sys/class/drm", card, "device")
        try:
            tot = int(open(os.path.join(dev, "mem_info_vram_total")).read().strip())
            used = int(open(os.path.join(dev, "mem_info_vram_used")).read().strip())
        except OSError:
            continue
        row = {"index": len(rows), "mem_used": used, "mem_total": tot}   # bytes (dashboard _gib делит на 2^30)
        try:
            row["name"] = open(os.path.join(dev, "product_name")).read().strip()
        except OSError:
            row["name"] = "MI50" if tot > 20 * 2**30 else "GPU" + card.replace("card", "")
        try:
            row["util"] = float(open(os.path.join(dev, "gpu_busy_percent")).read().strip())   # проценты 0..100
        except OSError:
            pass
        hdir = next((h for d, h in hwmons if os.path.realpath(dev) == d), None)
        if hdir:
            for fn in ("temp2_input", "temp1_input"):   # junction сначала
                try:
                    row["temp"] = float(open(os.path.join(hdir, fn)).read().strip()) / 1000.0
                    break
                except OSError:
                    continue
            for fn, key, div in (("power1_average", "power", 1e6), ("power1_input", "power", 1e6), ("power1_cap", "power_limit", 1e6)):
                try:
                    row[key] = float(open(os.path.join(hdir, fn)).read().strip()) / div
                except OSError:
                    continue
        pci = os.path.basename(os.path.realpath(dev))
        try:
            spd = open("/sys/bus/pci/devices/%s/current_link_speed" % pci).read().strip().split()[0]
            row["pcie_gen"] = GEN.get(float(spd))
            row["pcie_width"] = int(open("/sys/bus/pci/devices/%s/current_link_width" % pci).read().strip())
        except OSError:
            pass
        rows.append(row)
    return rows

def ram():
    try:
        info = {}
        for line in open("/proc/meminfo"):
            k, v = line.split(":", 1)
            info[k.strip()] = int(v.strip().split()[0]) * 1024
        total = info.get("MemTotal")
        avail = info.get("MemAvailable")
        return {"used": (total - avail) if total and avail is not None else None, "total": total}
    except OSError:
        return {"used": None, "total": None}

_cpu_prev = {"t": 0.0, "idle": 0, "total": 0}

def cpu():
    """Usage % between calls and core count; None until the second sample."""
    import os as _os
    now = time.time()
    try:
        with open("/proc/stat") as f:
            parts = f.readline().split()[1:]
        vals = [int(x) for x in parts]
        idle = vals[3] + (vals[4] if len(vals) > 4 else 0)
        total = sum(vals)
    except OSError:
        return {"percent": None, "cores": _os.cpu_count()}
    dt = now - _cpu_prev["t"] if _cpu_prev["t"] else 0.0
    didle, dtot = idle - _cpu_prev["idle"], total - _cpu_prev["total"]
    _cpu_prev.update(t=now, idle=idle, total=total)
    pct = (1 - didle / dtot) * 100 if dt > 0 and dtot > 0 else None
    return {"percent": pct, "cores": _os.cpu_count()}

_disk_prev = {"t": 0.0, "r": 0, "w": 0}

def disk():
    """Read/write MB/s on the root device between calls."""
    now = time.time()
    try:
        best = None
        with open("/proc/diskstats") as f:
            for line in f:
                p = line.split()
                name = p[2]
                if not (name.startswith("nvme") or name.startswith("sd")):
                    continue
                r = int(p[5]) * 512   # sectors read
                w = int(p[9]) * 512   # sectors written
                if best is None or r + w > best[0] + best[1]:
                    best = (r, w)   # the whole disk (its total covers partitions)
    except OSError:
        return {"read_mb_s": None, "write_mb_s": None}
    dt = now - _disk_prev["t"] if _disk_prev["t"] else 0.0
    dr, dw = best[0] - _disk_prev["r"], best[1] - _disk_prev["w"]
    _disk_prev.update(t=now, r=best[0], w=best[1])
    return {"read_mb_s": dr / dt / 1e6 if dt > 0 else None, "write_mb_s": dw / dt / 1e6 if dt > 0 else None}

_prev = {"t": 0.0, "gen": 0.0, "prompt": 0.0, "ptime": 0.0}
_experts = None   # (count, bytes) из g9-info --tensors: все expert-тензоры модели резидентны в VRAM

def experts_info():
    global _experts
    if _experts is not None:
        return _experts
    info = os.environ.get("ADAPTER_G9_INFO", "/home/admin/git/ruby-gfx906/build/bin/g9-info")
    model = os.environ.get("ADAPTER_MODEL", "/home/admin/llm/models/swift-qwen4/Q4_K_XL/Swift-Qwen4-35B-A3B-Q4_K_XL-00001-of-00002.gguf")
    try:
        out = subprocess.run([info, model, "--tensors"], capture_output=True, text=True, timeout=60).stdout
        n = b = 0
        for line in out.splitlines():
            p = line.split()
            if len(p) >= 5 and "exps" in p[0]:
                n += 1
                b += int(p[-1])
        _experts = (n, b) if n else (0, 0)
    except Exception:
        _experts = (0, 0)
    return _experts

_cache = {"t": 0.0, "rates": None, "cpu": None, "disk": None, "pcie": None}

def pcie_bw():
    """rocm-smi --showbw: estimated PCIe bandwidth over the last second, MB/s (AMD's answer to NVML pcie counters)."""
    import re as _re
    try:
        out = subprocess.run([os.environ.get("ADAPTER_ROCM_SMI", "/opt/rocm/bin/rocm-smi"), "--showbw"],
                             capture_output=True, text=True, timeout=10).stdout
        m = _re.search(r"\(MB/s\):\s*([\d.]+)", out)
        return float(m.group(1)) if m else None
    except Exception:
        return None

def pcie_loop():
    while True:
        _cache["pcie"] = pcie_bw()
        time.sleep(2)

def sampled():
    """rates/cpu/disk с кэшем 1 с: два эндпоинта не «съедают» дельты друг у друга; pcie — из фонового потока."""
    now = time.time()
    if _cache["rates"] is None or now - _cache["t"] >= 1.0:
        _cache["rates"] = rates(metrics())
        _cache["cpu"] = cpu()
        _cache["disk"] = disk()
        _cache["t"] = now
    return _cache["rates"], _cache["cpu"], _cache["disk"]
_hist = {"tok_s": [], "gpu_util": [], "gpu_mem_used": [], "gpu_temp": [], "gpu_power": [], "cpu": [], "disk_read_mb": []}

def _hist_push(vals):
    for k, v in vals.items():
        h = _hist[k]
        h.append(v)
        if len(h) > 60:
            del h[:-60]

def rates(m):
    now = time.time()
    gen = m.get("llamacpp:tokens_predicted_total", 0.0)
    prompt = m.get("llamacpp:prompt_tokens_total", 0.0)
    ptime = m.get("llamacpp:prompt_seconds_total", 0.0)
    dt = now - _prev["t"] if _prev["t"] else 0.0
    answer = prefill = None
    if dt > 0:
        dg = gen - _prev["gen"]
        if dg > 0:
            answer = dg / dt
        dp = prompt - _prev["prompt"]
        dpt = ptime - _prev["ptime"]
        if dp > 0 and dpt > 0:
            prefill = dp / dpt
    _prev.update(t=now, gen=gen, prompt=prompt, ptime=ptime)
    return {"answer_tok_s": answer, "answer_window_s": dt or None, "prefill_tok_s": prefill}

def live_rows(m):
    """One row for the in-flight request (prefill progress / generating), from ruby gauges."""
    proc = int(m.get("llamacpp:requests_processing", 0))
    if proc <= 0:
        return None
    slot = int(m.get("ruby_prefill_slot", -1))
    prog = m.get("ruby_prefill_progress", 0.0)
    total = m.get("ruby_prefill_tokens_total", 0.0)
    reading = slot >= 0 and prog < 0.995
    state = "reading" if reading else "generating"
    prompt = int(total) if reading else held_tokens
    read = int(prog * total) if reading else held_tokens
    return {"id": f"live-{slot}", "state": state, "slot": slot if slot >= 0 else 0,
            "prompt_tokens": prompt, "prompt_read": read, "generated": None,
            "first_engine_token_s": None}

def telemetry():
    m = metrics()
    mid = model_id()
    lr = live_rows(m)
    proc = int(m.get("llamacpp:requests_processing", 0))
    slots = []
    if lr:
        slots.append({"slot": lr["slot"], "state": lr["state"], "held_tokens": lr["prompt_tokens"],
                      "prompt_tokens": lr["prompt_tokens"], "prompt_read": lr["prompt_read"],
                      "generated": None, "elapsed_s": None, "tok_s": m.get("ruby_prefill_tok_s") if lr["state"] == "reading" else None})
    requests = [lr] if lr else []
    with _state_lock:
        rec = list(recent)[-20:]
        held = held_tokens
    return {
        "schema_version": 1,
        "source": "ruby-adapter",
        "sampled_at": time.time(),
        "instance": {"id": "ruby-q4", "boot_time": BOOT, "server": "ruby g9-server", "state": "ready"},
        "model": {"id": mid, "loaded": True, "context": m.get("ruby_ctx_tokens")},
        "work": {"slots_effective": int(m.get("ruby_slots", 1)), "active": proc,
                 "queued": int(m.get("llamacpp:requests_deferred", 0)),
                 "slots": slots, "requests": requests, "occupied_slots": proc,
                 "held_tokens": held},
        "rates": sampled()[0],
        "topology": {"mode": "single", "resolved": True},
        "devices": gpu_devices(),
        "ram": ram(),
        "cpu": cpu(),
        "disk": disk(),
        "recent": rec,
        "totals": {"since": time.time() - BOOT, "requests": m.get("ruby_requests_total"),
                   "prompt_tokens": m.get("llamacpp:prompt_tokens_total"),
                   "output_tokens": m.get("llamacpp:tokens_predicted_total")},
        "activity": {"events": []},
        "quality": {"telemetry": "available", "request_correlation": "unavailable", "per_device": "measured"},
    }

def status():
    m = metrics()
    return {"service": "ruby g9-server", "model": model_id(), "loaded": True,
            "cache_max_tokens": m.get("ruby_ctx_tokens"), "started": BOOT,
            "concurrency": {"serving": int(m.get("llamacpp:requests_processing", 0))}}

def legacy_metrics():
    """Strata's legacy JSON /metrics: overview.build() reads it (rich Overview: tiles, bars, Recent requests)."""
    m = metrics()
    mid = model_id()
    dev = gpu_devices()
    g = dev[0] if dev else {}
    proc = int(m.get("llamacpp:requests_processing", 0))
    slot = int(m.get("ruby_prefill_slot", -1))
    prog = m.get("ruby_prefill_progress", 0.0)
    total = m.get("ruby_prefill_tokens_total", 0.0)
    reading = proc > 0 and slot >= 0 and prog < 0.995
    state = "reading" if reading else ("generating" if proc > 0 else "idle")
    r, cpu_s, disk_s = sampled()
    ram_s = ram()
    _hist_push({"tok_s": r["answer_tok_s"], "gpu_util": g.get("util"), "gpu_mem_used": g.get("mem_used"),
                "gpu_temp": g.get("temp"), "gpu_power": g.get("power"), "cpu": cpu_s.get("percent"),
                "disk_read_mb": disk_s.get("read_mb_s")})
    with _state_lock:
        rec = list(recent)[-6:]
        held = held_tokens
    requests = [{"time": r["time"], "finish": r["finish"], "prompt_tokens": r["prompt_tokens"],
                 "reused": r["reused"], "output_tokens": r["output_tokens"],
                 "decode_ms": r["decode_ms"], "duration_s": r["duration_s"]} for r in rec]
    return {
        "time": time.time(),
        "live": {"state": state, "queued": int(m.get("llamacpp:requests_deferred", 0)),
                 "prompt_read": int(prog * total) if reading else None,
                 "prompt_total": int(total) if reading else None,
                 "generated": None, "max_tokens": None,
                 "prompt_tokens": held or (int(total) if reading else None),
                 "tok_s": r["answer_tok_s"] if state == "generating" else None,
                 "prefill_tok_s_mean": m.get("ruby_prefill_tok_s")},
        "engine": {"model": mid, "max_context": m.get("ruby_ctx_tokens"), "error": None,
                   "expert_slots": experts_info()[0], "experts": experts_info()[0],
                   "expert_cache_mib": experts_info()[1] / 1048576.0},
        "hardware": {"gpu_util": g.get("util"), "gpu_mem_used": g.get("mem_used"), "gpu_mem_total": g.get("mem_total"),
                     "gpu_temp": g.get("temp"), "gpu_power": g.get("power"), "gpu_power_limit": g.get("power_limit"),
                     "gpu_name": g.get("name"), "gpu_pcie_gen": g.get("pcie_gen"), "gpu_pcie_width": g.get("pcie_width"),
                     "gpu_pcie_rx_mb": _cache["pcie"],
                     "cpu_pct": cpu_s.get("percent"), "disk_read_mb": disk_s.get("read_mb_s"),
                     "disk_write_mb": disk_s.get("write_mb_s"), "ram_used": ram_s.get("used"), "ram_total": ram_s.get("total")},
        "hardware_static": {"gpu_name": g.get("name"), "gpu_count": len(dev) or 1, "cores": cpu_s.get("cores"),
                            "threads": cpu_s.get("cores"), "sockets": 1},
        "totals": {"output_tokens": m.get("llamacpp:tokens_predicted_total"),
                   "decode_ms": (m.get("llamacpp:tokens_predicted_seconds_total") or 0) * 1000},
        "requests": requests,
        "history": {k: list(v) for k, v in _hist.items()},
    }

class Handler(BaseHTTPRequestHandler):
    server_version = "ruby-adapter/0.2"

    def log_message(self, fmt, *args):
        pass

    def _send(self, obj, code=200):
        body = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        path = self.path.split("?", 1)[0]
        if path == "/health":
            return self._send({"status": "ok"})
        if self.headers.get("Authorization", "") != "Bearer " + KEY:
            return self._send({"error": "unauthorized"}, 401)
        try:
            if path == "/v1/telemetry":
                return self._send(telemetry())
            if path == "/v1/status":
                return self._send(status())
            if path == "/metrics":
                return self._send(legacy_metrics())
        except Exception as e:
            return self._send({"error": type(e).__name__}, 500)
        return self._send({"error": "not found"}, 404)

    def handle_error(self, request, client_address):
        pass   # client gone mid-write is normal for a polling TUI

def main():
    threading.Thread(target=log_tail, daemon=True).start()
    threading.Thread(target=pcie_loop, daemon=True).start()
    ThreadingHTTPServer(("0.0.0.0", PORT), Handler).serve_forever()

if __name__ == "__main__":
    main()
