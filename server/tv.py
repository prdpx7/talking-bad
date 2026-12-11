"""Runs adb shell commands on the TV. The TV's address comes from the request that reached the server."""

import logging
import re
import subprocess
import threading

log = logging.getLogger("tv")
_lock = threading.Lock()


def _adb(*args: str, timeout: float = 6) -> subprocess.CompletedProcess:
    return subprocess.run(["adb", *args], capture_output=True, text=True, timeout=timeout)


def shell(host: str, command: str) -> str:
    serial = f"{host}:5555"
    with _lock:
        if _adb("-s", serial, "get-state").stdout.strip() != "device":
            out = _adb("connect", serial).stdout.strip()
            log.info("adb connect %s: %s", serial, out)
        r = _adb("-s", serial, "shell", command)
    if r.returncode != 0:
        raise RuntimeError(f"adb shell {command!r} failed: {r.stderr.strip() or r.stdout.strip()}")
    return r.stdout


def current_volume(host: str) -> int:
    out = shell(host, "cmd media_session volume --stream 3 --get")
    m = re.search(r"volume is (\d+)", out)
    if not m:
        raise RuntimeError(f"unexpected volume output: {out!r}")
    return int(m.group(1))
