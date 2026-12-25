#!/usr/bin/env python3
"""Live local web telemetry dashboard for the TV voice assistant (Pi 5).

Reads /proc directly (CPU per core, memory, swap, thermal zone, network rate,
per-service RSS/CPU%/threads/uptime, top other processes), probes each service's
health endpoint, and streams turn latency statistics from TURN_LOG/turns.jsonl
over Server-Sent Events (SSE). Zero third-party dependencies.

The page is telemetry.html next to this file (read on every request, so it can change without a restart).
/api/snapshot and /api/stream: live metrics and turn summaries. /api/turn?ref=: one turn from the whole log.
/api/turns: recent turns grouped into
sessions, plus a per-day trend. /api/clip?f=<date>/<name>.wav: a turn's recorded audio.

Env vars:
  TELEMETRY_HOST   bind address (default 0.0.0.0)
  TELEMETRY_PORT   listen port (default 8770)
  TURN_LOG         folder holding turns.jsonl (default ../turns)
  EDGE_URL         edge server base URL (default http://127.0.0.1:8765)
  BRAIN_URL        brain llama-server base URL (default http://127.0.0.1:8282)
  CHAT_URL         chat llama-server base URL (default http://127.0.0.1:8284)
  ONE_MODEL        1: one-model stack (no brain server; the chat server is the one-model brain)
  MODE_ENV         the live stack's mode file; its ONE_MODEL line is used when ONE_MODEL is unset
  SEARXNG_URL      optional SearXNG base URL (default http://127.0.0.1:8888)
  SAMPLE_S         background sampling interval in seconds (default 1.0)
  TITLE            page heading (default "Talking Bad Telemetry")
"""

from __future__ import annotations

import collections
import datetime as _dt
import http.server
import json
import os
import pathlib
import re
import shutil
import socket
import socketserver
import subprocess
import threading
import time
import urllib.error
import urllib.parse
import urllib.request

HOST = os.environ.get("TELEMETRY_HOST", "0.0.0.0")
PORT = int(os.environ.get("TELEMETRY_PORT", "8770"))
TURN_LOG = pathlib.Path(os.environ.get("TURN_LOG", "../turns"))
EDGE_URL = os.environ.get("EDGE_URL", "http://127.0.0.1:8765").rstrip("/")
BRAIN_URL = os.environ.get("BRAIN_URL", "http://127.0.0.1:8282").rstrip("/")
CHAT_URL = os.environ.get("CHAT_URL", "http://127.0.0.1:8284").rstrip("/")
SEARXNG_URL = os.environ.get("SEARXNG_URL", "http://127.0.0.1:8888").rstrip("/")
SAMPLE_S = max(0.5, float(os.environ.get("SAMPLE_S", "1.0")))
PAGE_TITLE = os.environ.get("TITLE", "Talking Bad Telemetry")
DISK_PATH = os.environ.get("DISK_PATH", "/")

CLK_TCK = os.sysconf("SC_CLK_TCK")
PAGE_SIZE = os.sysconf("SC_PAGE_SIZE")
HISTORY_LEN = 60

SERVICES = [
    {"id": "talking-bad-edge", "label": "Edge Server", "role": "STT + VAD + Piper TTS + Router", "unit": "talking-bad-edge.service", "health": f"{EDGE_URL}/health", "port": 8765},
    {"id": "talking-bad-router", "label": "Brain LLM", "role": "Action router (llama-server)", "unit": "talking-bad-router.service", "health": f"{BRAIN_URL}/health", "port": 8282},
    {"id": "talking-bad-brain", "label": "Chat LLM", "role": "4-slot persona chat (llama-server)", "unit": "talking-bad-brain.service", "health": f"{CHAT_URL}/health", "port": 8284},
    {"id": "talking-bad-telemetry", "label": "Telemetry", "role": "This live web dashboard", "unit": "talking-bad-telemetry.service", "health": "", "port": PORT},
]
def _one_model() -> bool:
    """ONE_MODEL=1, or that line in the stack's mode file (MODE_ENV): talking-bad-router is stopped, talking-bad-brain serves the one-model
    brain. Only this flag is read from the file: its CHAT_URL means something else to the edge server."""
    if "ONE_MODEL" in os.environ:
        return os.environ["ONE_MODEL"] == "1"
    try:
        return "ONE_MODEL=1" in pathlib.Path(os.environ.get("MODE_ENV", "")).read_text().split()
    except OSError:
        return False


if _one_model():
    SERVICES = [s for s in SERVICES if s["id"] != "talking-bad-router"]
    SERVICES[1].update(label="One-model Brain", role="Action + reply, 4 persona slots (llama-server)")


def _read_text(path: str) -> str:
    try:
        with open(path, "r", encoding="utf-8", errors="ignore") as f:
            return f.read()
    except OSError:
        return ""


def _read_cpu_times() -> dict[str, tuple[int, int]]:
    """Return {label: (busy, total)} for 'cpu' and each 'cpuN'."""
    out: dict[str, tuple[int, int]] = {}
    for line in _read_text("/proc/stat").splitlines():
        if not line.startswith("cpu"):
            continue
        parts = line.split()
        label = parts[0]
        vals = [int(x) for x in parts[1:]]
        if len(vals) < 4:
            continue
        idle = vals[3] + (vals[4] if len(vals) > 4 else 0)
        total = sum(vals)
        out[label] = (total - idle, total)
    return out


def _read_meminfo() -> dict[str, int]:
    info: dict[str, int] = {}
    for line in _read_text("/proc/meminfo").splitlines():
        parts = line.split(":")
        if len(parts) != 2:
            continue
        val = parts[1].strip().split()[0]
        try:
            info[parts[0]] = int(val) * 1024
        except ValueError:
            pass
    total = info.get("MemTotal", 0)
    avail = info.get("MemAvailable", 0)
    free = info.get("MemFree", 0)
    buffers = info.get("Buffers", 0)
    cached = info.get("Cached", 0) + info.get("SReclaimable", 0)
    swap_total = info.get("SwapTotal", 0)
    swap_free = info.get("SwapFree", 0)
    used = max(0, total - avail)
    return {
        "total": total,
        "used": used,
        "available": avail,
        "free": free,
        "cache": buffers + cached,
        "swap_total": swap_total,
        "swap_used": max(0, swap_total - swap_free),
    }


def _read_temp_c() -> float | None:
    for z in ("/sys/class/thermal/thermal_zone0/temp", "/sys/class/thermal/thermal_zone1/temp"):
        raw = _read_text(z).strip()
        if raw:
            try:
                v = float(raw)
                return round(v / 1000.0 if v > 200 else v, 1)
            except ValueError:
                pass
    return None


def _read_uptime_s() -> float:
    raw = _read_text("/proc/uptime").split()
    return float(raw[0]) if raw else 0.0


def _read_loadavg() -> list[float]:
    parts = _read_text("/proc/loadavg").split()
    try:
        return [round(float(parts[0]), 2), round(float(parts[1]), 2), round(float(parts[2]), 2)]
    except (IndexError, ValueError):
        return [0.0, 0.0, 0.0]


def _read_net_bytes() -> tuple[int, int]:
    rx = tx = 0
    for line in _read_text("/proc/net/dev").splitlines()[2:]:
        if ":" not in line:
            continue
        iface, rest = line.split(":", 1)
        iface = iface.strip()
        if iface == "lo" or iface.startswith(("veth", "br-", "docker")):
            continue
        cols = rest.split()
        if len(cols) >= 9:
            rx += int(cols[0])
            tx += int(cols[8])
    return rx, tx


def _read_proc_stat(pid: int) -> dict | None:
    raw = _read_text(f"/proc/{pid}/stat")
    if not raw:
        return None
    rparen = raw.rfind(")")
    if rparen < 0:
        return None
    comm = raw[raw.find("(") + 1:rparen]
    rest = raw[rparen + 2:].split()
    if len(rest) < 22:
        return None
    utime = int(rest[11])
    stime = int(rest[12])
    threads = int(rest[17])
    starttime = int(rest[19])
    rss_pages = int(rest[21])
    cmdline = _read_text(f"/proc/{pid}/cmdline").replace("\x00", " ").strip()
    return {
        "pid": pid,
        "comm": comm,
        "cmdline": cmdline[:180],
        "ticks": utime + stime,
        "threads": threads,
        "rss": rss_pages * PAGE_SIZE,
        "starttime": starttime,
    }


def _scan_procs() -> dict[int, dict]:
    procs: dict[int, dict] = {}
    try:
        entries = os.listdir("/proc")
    except OSError:
        return procs
    for name in entries:
        if not name.isdigit():
            continue
        info = _read_proc_stat(int(name))
        if info is not None:
            procs[info["pid"]] = info
    return procs


def _systemd_user_show(units: list[str]) -> dict[str, dict]:
    out: dict[str, dict] = {}
    if not units:
        return out
    try:
        res = subprocess.run(
            ["systemctl", "--user", "show", *units, "-p", "Id,LoadState,ActiveState,SubState,MainPID,NRestarts"],
            capture_output=True, text=True, timeout=2.5, check=False,
        )
    except Exception:  # noqa: BLE001
        return out
    cur: dict[str, str] = {}
    for line in res.stdout.splitlines() + [""]:
        if not line.strip():
            if cur.get("Id"):
                out[cur["Id"]] = {
                    "loaded": cur.get("LoadState") == "loaded",
                    "active": cur.get("ActiveState", "unknown"),
                    "sub": cur.get("SubState", ""),
                    "pid": int(cur["MainPID"]) if cur.get("MainPID", "").isdigit() else 0,
                    "restarts": int(cur["NRestarts"]) if cur.get("NRestarts", "").isdigit() else 0,
                }
            cur = {}
        elif "=" in line:
            k, v = line.split("=", 1)
            cur[k] = v
    return out


def _http_probe(url: str, timeout: float = 1.2, max_bytes: int = 1024) -> tuple[bool, float | None, str]:
    if not url:
        return True, 0.0, "ok"
    t0 = time.monotonic()
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "talking-bad-telemetry"})
        with urllib.request.urlopen(req, timeout=timeout) as r:
            body = r.read(max_bytes).decode("utf-8", errors="ignore").strip()
            ms = round((time.monotonic() - t0) * 1000.0, 1)
            return 200 <= r.status < 400, ms, body
    except urllib.error.HTTPError as e:
        ms = round((time.monotonic() - t0) * 1000.0, 1)
        return False, ms, f"HTTP {e.code}"
    except Exception as e:  # noqa: BLE001
        return False, None, str(e)[:80]


def _percentile(vals: list[float], p: float) -> float | None:
    if not vals:
        return None
    s = sorted(vals)
    idx = (len(s) - 1) * p
    lo = int(idx)
    hi = min(lo + 1, len(s) - 1)
    frac = idx - lo
    return round(s[lo] * (1.0 - frac) + s[hi] * frac, 3)


def _stat_block(vals: list[float]) -> dict:
    if not vals:
        return {"n": 0, "p50": None, "p90": None, "avg": None, "max": None}
    return {
        "n": len(vals),
        "p50": _percentile(vals, 0.5),
        "p90": _percentile(vals, 0.9),
        "avg": round(sum(vals) / len(vals), 3),
        "max": round(max(vals), 3),
    }


def _classify_turn(r: dict) -> str:
    d = r.get("decision") or {}
    models = r.get("models") or {}
    if d.get("action") == "none":
        return "silence"
    if d.get("parsed") or models.get("brain") == "parser":
        return "parser"
    if d.get("chat_model") or models.get("chat"):
        return "chat"
    if d.get("action") == "web_search":
        return "web"
    return "brain"


def _summarize_turns(rows: list[dict]) -> dict:
    first = [float(r["first_audio_s"]) for r in rows if r.get("first_audio_s") is not None]
    stt = [float(r["stt_s"]) for r in rows if r.get("stt_s") is not None and r.get("stt_s", 0) > 0]
    brain_all = [float(r["brain_s"]) for r in rows if r.get("brain_s") is not None and r.get("brain_s", 0) > 0]
    tts_noncache = [float(r["tts_s"]) for r in rows if r.get("tts_s") is not None and not r.get("cached_voice") and r.get("tts_s", 0) > 0]
    upload = [float(r["upload_s"]) for r in rows if r.get("upload_s") is not None]
    total = [float(r["total_s"]) for r in rows if r.get("total_s") is not None]
    chat_first = [float(r["first_audio_s"]) for r in rows if _classify_turn(r) == "chat" and r.get("first_audio_s") is not None]
    cmd_first = [float(r["first_audio_s"]) for r in rows if _classify_turn(r) in ("parser", "brain") and r.get("first_audio_s") is not None]

    kinds = collections.Counter(_classify_turn(r) for r in rows)
    cached = sum(1 for r in rows if r.get("cached_voice"))
    by_persona: dict[str, list[float]] = collections.defaultdict(list)
    for r in rows:
        p = r.get("persona") or "unknown"
        if r.get("first_audio_s") is not None:
            by_persona[p].append(float(r["first_audio_s"]))

    return {
        "count": len(rows),
        "first_audio": _stat_block(first),
        "stt": _stat_block(stt),
        "brain": _stat_block(brain_all),
        "tts": _stat_block(tts_noncache),
        "upload": _stat_block(upload),
        "total": _stat_block(total),
        "chat_first": _stat_block(chat_first),
        "cmd_first": _stat_block(cmd_first),
        "paths": dict(kinds),
        "parser_pct": round(100.0 * kinds.get("parser", 0) / len(rows), 1) if rows else 0.0,
        "cache_pct": round(100.0 * cached / len(rows), 1) if rows else 0.0,
        "by_persona": {
            p: {"n": len(vs), "p50": _percentile(vs, 0.5), "avg": round(sum(vs) / len(vs), 2)}
            for p, vs in sorted(by_persona.items())
        },
    }


def _compact_turn(r: dict, i: int = 0) -> dict:
    d = r.get("decision") or {}
    models = r.get("models") or {}
    return {
        "id": i,
        "time": r.get("time", ""),
        "persona": r.get("persona", ""),
        "path": _classify_turn(r),
        "heard": (r.get("heard") or "")[:300],
        "action": d.get("action", ""),
        "app": d.get("app", ""),
        "query": (d.get("query") or "")[:120],
        "say": (d.get("say") or "")[:600],
        "screen": (r.get("screen") or "").split(".")[-1],
        "cached_voice": bool(r.get("cached_voice")),
        "audio_s": r.get("audio_s"),
        "upload_s": r.get("upload_s"),
        "stt_s": r.get("stt_s"),
        "brain_s": r.get("brain_s"),
        "tts_s": r.get("tts_s"),
        "first_audio_s": r.get("first_audio_s"),
        "total_s": r.get("total_s"),
        "models": models,
        "actions": r.get("actions") or [],
        "clip": _clip_path(r.get("clip") or ""),
        "context": r.get("context") or {},  # what the brain knew: last suggestion, recap, follow-up rule (20 Dec on)
    }


def _clip_path(clip: str) -> str:
    """Turns from before day folders (12 Dec) name a bare file that now lives in turns/old/."""
    return f"old/{clip}" if clip and "/" not in clip else clip


SESSION_GAP_S = 20 * 60  # a quiet gap this long starts a new session
CLIP_NAME = re.compile(r"^(?:\d{4}-\d{2}-\d{2}|old)/[A-Za-z0-9_-]+\.wav$")


def _ts(r: dict) -> float:
    try:
        return _dt.datetime.strptime(str(r.get("time", "")), "%Y-%m-%d %H:%M:%S").timestamp()
    except ValueError:
        return 0.0


def _sessions(rows: list[dict]) -> list[list[dict]]:
    out: list[list[dict]] = []
    last = None
    for r in rows:
        t = _ts(r)
        if not out or last is None or t - last > SESSION_GAP_S:
            out.append([])
        out[-1].append(r)
        last = t
    return out


def _daily(rows: list[dict]) -> list[dict]:
    by: dict[str, list[dict]] = collections.defaultdict(list)
    for r in rows:
        by[str(r.get("time", ""))[:10]].append(r)
    out = []
    for day, rs in sorted(by.items()):
        if not day:
            continue
        sm = _summarize_turns(rs)
        out.append({"day": day, "n": sm["count"], "first": sm["first_audio"], "chat": sm["chat_first"],
                    "cmd": sm["cmd_first"], "silence": sm["paths"].get("silence", 0)})
    return out


class Collector:
    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.cond = threading.Condition(self.lock)
        self.seq = 0
        self.latest: dict = {}

        self.prev_cpu = _read_cpu_times()
        self.prev_procs = _scan_procs()
        self.prev_net = _read_net_bytes()
        self.prev_ts = time.monotonic()

        self.cpu_hist: collections.deque[float] = collections.deque(maxlen=HISTORY_LEN)
        self.temp_hist: collections.deque[float | None] = collections.deque(maxlen=HISTORY_LEN)
        self.svc_hist: dict[str, collections.deque[float]] = {
            s["id"]: collections.deque(maxlen=HISTORY_LEN) for s in SERVICES
        }

        self.last_models_ts = 0.0
        self.models: dict = {}
        self.last_systemd_ts = 0.0
        self.systemd_state: dict[str, dict] = {}
        self.last_searx_ts = 0.0
        self.searx_info: dict = {"ok": None, "ms": None, "msg": ""}

        self.turns_mtime = -1.0
        self.turns_size = -1
        self.turns_raw: list[dict] = []
        self.turns_cache: dict = {}
        self.turns_detail: dict = {"rev": "", "sessions": [], "daily": []}
        self.hostname = socket.gethostname()
        self.ncpu = os.cpu_count() or 1

    def _refresh_models(self, now: float) -> None:
        if now - self.last_models_ts < 20.0:
            return
        self.last_models_ts = now
        ok, _, body = _http_probe(f"{EDGE_URL}/models", timeout=4.0, max_bytes=16384)
        if not ok or not body.startswith("{"):
            self.last_models_ts = now - 15.0  # edge restarting: try again in 5 s, keep the last good answer
        if ok:
            try:
                self.models = json.loads(body)
            except json.JSONDecodeError:
                pass

    def _refresh_systemd(self, now: float) -> None:
        if now - self.last_systemd_ts < 3.0:
            return
        self.last_systemd_ts = now
        self.systemd_state = _systemd_user_show([s["unit"] for s in SERVICES])

    def _refresh_searx(self, now: float) -> None:
        if not SEARXNG_URL or now - self.last_searx_ts < 10.0:
            return
        self.last_searx_ts = now
        ok, ms, msg = _http_probe(SEARXNG_URL, timeout=1.2)
        self.searx_info = {"ok": ok, "ms": ms, "msg": msg, "url": SEARXNG_URL}

    def _refresh_turns(self) -> None:
        path = TURN_LOG / "turns.jsonl"
        try:
            st = path.stat()
        except OSError:
            self.turns_cache = {"rev": "", "latest_time": "", "scopes": {}, "daily": []}
            self.turns_detail = {"rev": "", "sessions": [], "daily": []}
            return
        if st.st_mtime == self.turns_mtime and st.st_size == self.turns_size:
            return
        self.turns_mtime = st.st_mtime
        self.turns_size = st.st_size
        rows: list[dict] = []
        try:
            with path.open("r", encoding="utf-8", errors="ignore") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        rows.append(json.loads(line))
                    except json.JSONDecodeError:
                        pass
        except OSError:
            pass
        self.turns_raw = rows
        rev = f"{st.st_mtime_ns}-{st.st_size}"
        today_str = _dt.date.today().isoformat()
        sessions = _sessions(rows)
        daily = _daily(rows)
        scopes = {
            "session": _summarize_turns(sessions[-1] if sessions else []),
            "today": _summarize_turns([r for r in rows if str(r.get("time", "")).startswith(today_str)]),
            "all": _summarize_turns(rows),
        }
        idx = 0
        sess_out = []
        for ss in sessions:
            turns = []
            for r in ss:
                turns.append(_compact_turn(r, idx))
                idx += 1
            sm = _summarize_turns(ss)
            sess_out.append({"start": ss[0].get("time", ""), "end": ss[-1].get("time", ""), "n": len(ss),
                             "first": sm["first_audio"], "paths": sm["paths"],
                             "personas": sorted({r.get("persona") or "" for r in ss} - {""}), "turns": turns})
        keep, count = [], 0
        for se in reversed(sess_out):  # newest sessions first, about 400 turns in all
            keep.append(se)
            count += se["n"]
            if count >= 400:
                break
        self.turns_cache = {"rev": rev, "latest_time": rows[-1].get("time", "") if rows else "",
                            "sessions_total": len(sess_out), "scopes": scopes, "daily": daily}
        self.turns_detail = {"rev": rev, "sessions": keep, "daily": daily}

    def sample(self) -> dict:
        now = time.monotonic()
        dt = max(0.05, now - self.prev_ts)
        cur_cpu = _read_cpu_times()
        cur_procs = _scan_procs()
        cur_net = _read_net_bytes()
        uptime_s = _read_uptime_s()
        mem = _read_meminfo()
        temp_c = _read_temp_c()
        load = _read_loadavg()
        try:
            du = shutil.disk_usage(DISK_PATH)
            disk = {"total": du.total, "used": du.used, "free": du.free, "pct": round(100.0 * du.used / du.total, 1) if du.total else 0.0}
        except OSError:
            disk = {"total": 0, "used": 0, "free": 0, "pct": 0.0}

        # CPU % total and per core
        def _cpu_pct(label: str) -> float:
            b0, t0 = self.prev_cpu.get(label, (0, 0))
            b1, t1 = cur_cpu.get(label, (0, 0))
            dtot = t1 - t0
            return round(100.0 * max(0, b1 - b0) / dtot, 1) if dtot > 0 else 0.0

        total_cpu = _cpu_pct("cpu")
        cores = [_cpu_pct(f"cpu{i}") for i in range(self.ncpu)]

        # Total elapsed ticks across all CPUs (used to scale per-process CPU to htop-style 0..100*ncpu or 0..100)
        rx_rate = max(0.0, (cur_net[0] - self.prev_net[0]) / dt)
        tx_rate = max(0.0, (cur_net[1] - self.prev_net[1]) / dt)

        def _proc_cpu_pct(pid: int, info: dict) -> float:
            prev = self.prev_procs.get(pid)
            if not prev or prev["starttime"] != info["starttime"]:
                return 0.0
            dticks = max(0, info["ticks"] - prev["ticks"])
            return round(100.0 * (dticks / CLK_TCK) / dt, 1)

        self._refresh_systemd(now)
        self._refresh_models(now)
        self._refresh_searx(now)
        self._refresh_turns()

        # Build service cards
        svc_pids: set[int] = set()
        svc_out: list[dict] = []
        for s in SERVICES:
            sd = self.systemd_state.get(s["unit"], {})
            pid = sd.get("pid") or (os.getpid() if s["id"] == "talking-bad-telemetry" else 0)
            pinfo = cur_procs.get(pid) if pid else None
            cpu_pct = _proc_cpu_pct(pid, pinfo) if pinfo else 0.0
            rss = pinfo["rss"] if pinfo else 0
            threads = pinfo["threads"] if pinfo else 0
            pup = round(max(0.0, uptime_s - (pinfo["starttime"] / CLK_TCK)), 0) if pinfo else 0
            if pid:
                svc_pids.add(pid)
            ok, hms, hmsg = _http_probe(s["health"])
            self.svc_hist[s["id"]].append(cpu_pct)
            svc_out.append({
                "id": s["id"],
                "label": s["label"],
                "role": s["role"],
                "unit": s["unit"],
                "port": s["port"],
                "active": sd.get("active", "active" if pinfo else "unknown"),
                "sub": sd.get("sub", "running" if pinfo else ""),
                "restarts": sd.get("restarts", 0),
                "pid": pid,
                "cpu_pct": cpu_pct,
                "cpu_hist": list(self.svc_hist[s["id"]]),
                "rss": rss,
                "mem_pct": round(100.0 * rss / mem["total"], 1) if mem["total"] else 0.0,
                "threads": threads,
                "uptime_s": pup,
                "health_ok": ok,
                "health_ms": hms,
                "health_msg": hmsg,
                # Without a systemd unit (scripts/serve.sh) the health endpoint alone says it is up.
                "up": ok and bool(pid or not sd.get("loaded")),
            })

        # Top other processes (so user can see what else on Pi competes for CPU/RAM)
        others: list[dict] = []
        for pid, info in cur_procs.items():
            if pid in svc_pids:
                continue
            cpu_pct = _proc_cpu_pct(pid, info)
            rss = info["rss"]
            if cpu_pct < 0.2 and rss < 40 * 1024 * 1024:
                continue
            others.append({
                "pid": pid,
                "name": info["comm"],
                "cmd": info["cmdline"][:90],
                "cpu_pct": cpu_pct,
                "rss": rss,
                "mem_pct": round(100.0 * rss / mem["total"], 1) if mem["total"] else 0.0,
                "threads": info["threads"],
            })
        top_cpu = sorted(others, key=lambda x: (x["cpu_pct"], x["rss"]), reverse=True)[:8]
        top_mem = sorted(others, key=lambda x: (x["rss"], x["cpu_pct"]), reverse=True)[:8]

        self.cpu_hist.append(total_cpu)
        self.temp_hist.append(temp_c)

        self.prev_cpu = cur_cpu
        self.prev_procs = cur_procs
        self.prev_net = cur_net
        self.prev_ts = now

        # Overall stack health
        core_svcs = [x for x in svc_out if x["id"] in ("talking-bad-edge", "talking-bad-router", "talking-bad-brain")]
        up_count = sum(1 for x in core_svcs if x["up"])
        overall = "ok" if up_count == len(core_svcs) else ("degraded" if up_count > 0 else "down")

        payload = {
            "ts": time.time(),
            "clock": _dt.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "title": PAGE_TITLE,
            "hostname": self.hostname,
            "ncpu": self.ncpu,
            "overall": overall,
            "system": {
                "cpu_pct": total_cpu,
                "cores": cores,
                "cpu_hist": list(self.cpu_hist),
                "temp_c": temp_c,
                "temp_hist": list(self.temp_hist),
                "load": load,
                "uptime_s": round(uptime_s, 0),
                "mem": mem,
                "disk": disk,
                "rx_bps": round(rx_rate, 0),
                "tx_bps": round(tx_rate, 0),
            },
            "models": self.models,
            "services": svc_out,
            "searxng": self.searx_info,
            "top_cpu": top_cpu,
            "top_mem": top_mem,
            "turns": self.turns_cache,
        }
        with self.cond:
            self.latest = payload
            self.seq += 1
            self.cond.notify_all()
        return payload

    def run(self) -> None:
        self.sample()  # prime deltas
        time.sleep(0.3)
        while True:
            t0 = time.monotonic()
            try:
                self.sample()
            except Exception:  # noqa: BLE001
                pass
            wait = max(0.1, SAMPLE_S - (time.monotonic() - t0))
            time.sleep(wait)


COLLECTOR = Collector()


PAGE = pathlib.Path(__file__).with_name("telemetry.html")


class Handler(http.server.BaseHTTPRequestHandler):
    def log_message(self, fmt: str, *args) -> None:
        pass

    def _send(self, code: int, body: bytes, ctype: str, extra: dict | None = None) -> None:
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        if extra:
            for k, v in extra.items():
                self.send_header(k, v)
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:
        path = self.path.split("?", 1)[0]
        if path == "/health":
            return self._send(200, b"ok\n", "text/plain; charset=utf-8")
        if path in ("/", "/index.html"):
            try:
                page = PAGE.read_bytes()
            except OSError:
                return self._send(500, b"telemetry.html missing\n", "text/plain; charset=utf-8")
            return self._send(200, page, "text/html; charset=utf-8")
        if path == "/api/turns":
            with COLLECTOR.lock:
                data = COLLECTOR.turns_detail
                blob = json.dumps(data).encode("utf-8")
            return self._send(200, blob, "application/json")
        if path == "/api/turn":
            # One turn by its share reference (recording name, or time), searched in the whole log,
            # so a shared link keeps working after the turn drops out of /api/turns.
            q = urllib.parse.parse_qs(self.path.split("?", 1)[1] if "?" in self.path else "")
            ref = (q.get("ref") or [""])[0]
            with COLLECTOR.lock:
                rows = list(COLLECTOR.turns_raw)
            for i, r in enumerate(rows):
                clip = _clip_path(str(r.get("clip") or ""))
                key = clip[:-4].replace("/", "_", 1) if clip.endswith(".wav") else str(r.get("time", "")).replace(" ", "_")
                if ref and ref in (key, f"{key}_{i}"):
                    return self._send(200, json.dumps(_compact_turn(r, i)).encode("utf-8"), "application/json")
            return self._send(404, b"no turn\n", "text/plain; charset=utf-8")
        if path == "/api/clip":
            q = urllib.parse.parse_qs(self.path.split("?", 1)[1] if "?" in self.path else "")
            name = (q.get("f") or [""])[0]
            f = (TURN_LOG / name).resolve() if CLIP_NAME.match(name) else None
            if not f or TURN_LOG.resolve() not in f.parents or not f.is_file():
                return self._send(404, b"no clip\n", "text/plain; charset=utf-8")
            return self._send(200, f.read_bytes(), "audio/wav", {"Cache-Control": "max-age=86400"})
        if path == "/api/snapshot":
            with COLLECTOR.lock:
                data = COLLECTOR.latest or {}
            return self._send(200, json.dumps(data).encode("utf-8"), "application/json")
        if path == "/api/stream":
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Connection", "keep-alive")
            self.send_header("X-Accel-Buffering", "no")
            self.end_headers()
            last_seq = -1
            try:
                while True:
                    with COLLECTOR.cond:
                        if COLLECTOR.seq == last_seq:
                            COLLECTOR.cond.wait(timeout=5.0)
                        if COLLECTOR.seq == last_seq:
                            self.wfile.write(b": keepalive\n\n")
                            self.wfile.flush()
                            continue
                        last_seq = COLLECTOR.seq
                        blob = json.dumps(COLLECTOR.latest)
                    self.wfile.write(f"data: {blob}\n\n".encode("utf-8"))
                    self.wfile.flush()
            except (BrokenPipeError, ConnectionResetError, OSError):
                return
        self._send(404, b"not found\n", "text/plain; charset=utf-8")


class ThreadedHTTPServer(socketserver.ThreadingMixIn, http.server.HTTPServer):
    daemon_threads = True
    allow_reuse_address = True


def main() -> None:
    t = threading.Thread(target=COLLECTOR.run, daemon=True)
    t.start()
    srv = ThreadedHTTPServer((HOST, PORT), Handler)
    print(f"telemetry listening on http://{HOST}:{PORT} (turns: {TURN_LOG})", flush=True)
    srv.serve_forever()


if __name__ == "__main__":
    main()
