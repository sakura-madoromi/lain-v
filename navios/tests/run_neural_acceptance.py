#!/usr/bin/env python3
"""NAVI OS Real Neural CUDA Backend Acceptance Suite (runs on GPU host `rin`).

Always passes --stop-on-mismatch (never silently masks neural errors).
Never modifies navios/build/navios_disk.img directly.
Saves raw logs and structured metrics cleanly separated from Reference metrics:
  navios/results/neural_acceptance_log.txt
  navios/results/neural_metrics.json
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
import socket
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
LAINV_CLI = REPO_ROOT / "target" / "release" / "lainv-cli"
KERNEL_ELF = REPO_ROOT / "navios" / "build" / "navi_kernel.elf"
DISK_IMG = REPO_ROOT / "navios" / "build" / "navios_disk.img"
RESULTS_DIR = REPO_ROOT / "navios" / "results"

W8A16_W4 = REPO_ROOT / "runs" / "exported_fast" / "lainv_w4_w8a16.bin"
W8A16_MDU = REPO_ROOT / "runs" / "exported_fast" / "lainv_mdu_w8a16.bin"
FP16_W4 = REPO_ROOT / "runs" / "exported_fast" / "lainv_w4_fp16.bin"
FP16_MDU = REPO_ROOT / "runs" / "exported_fast" / "lainv_mdu_fp16.bin"

SUMMARY_RE = re.compile(
    r"windows=(\d+)\s+\(cpu=(\d+)\s+mdu_ops=(\d+)\)\s+"
    r"cycles=(\d+)\s+ipc=([0-9.]+)\s+\|\s+"
    r"wall_s=([0-9.]+)\s+(?:\(([0-9.]+)\s+ms/win,\s+([0-9.]+)\s+win/s,\s+)?ips=([0-9.]+)\)?\s+\|\s+"
    r"halted=(true|false)\s+final_pc=(0x[0-9a-fA-F]+)\s+a0=(-?\d+)\s+"
    r"shadow_mismatches=(\d+)\s+idle_pauses=(\d+)\s+idle_ms=(\d+)"
    r"(?:\s+min_margin=([+-]?[0-9.]+))?"
    r"(?:\s+shutdown_code=(-?\d+))?"
)
HTTP_OK_RE = re.compile(r"^HTTP/1\.[01] 200 OK\r?$", re.MULTILINE)
FREE_RE = re.compile(r"app_slots_used=(\d+)\s+B")
SLOTS_RE = re.compile(r"Slots:\s*(\d+)/(\d+)\s+active")
NETSTAT_LISTEN_RE = re.compile(r"listeners=(\d+)")


def find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def parse_summary(text: str) -> dict[str, Any]:
    m = None
    for m in SUMMARY_RE.finditer(text):
        pass
    if not m:
        return {}
    out: dict[str, Any] = {
        "windows": int(m.group(1)),
        "cpu_windows": int(m.group(2)),
        "mdu_ops": int(m.group(3)),
        "cycles": int(m.group(4)),
        "ipc": float(m.group(5)),
        "wall_s": float(m.group(6)),
        "ips": float(m.group(9)),
        "halted": m.group(10) == "true",
        "final_pc": m.group(11),
        "a0": int(m.group(12)),
        "shadow_mismatches": int(m.group(13)),
        "idle_pauses": int(m.group(14)),
        "idle_ms": int(m.group(15)),
    }
    if m.group(7) is not None:
        out["ms_per_win"] = float(m.group(7))
    if m.group(8) is not None:
        out["win_per_s"] = float(m.group(8))
    if m.group(16) is not None:
        out["min_margin"] = float(m.group(16))
    if m.group(17) is not None:
        out["shutdown_code"] = int(m.group(17))
    return out


class InteractiveSession:
    def __init__(self, cmd: list[str], cwd: Path = REPO_ROOT) -> None:
        self.cmd = cmd
        self.proc = subprocess.Popen(
            cmd,
            cwd=str(cwd),
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            bufsize=0,
        )
        self._buf = bytearray()
        self._lock = threading.Lock()
        self._cond = threading.Condition(self._lock)
        self._eof = False
        self._reader = threading.Thread(target=self._read_loop, daemon=True)
        self._reader.start()

    def _read_loop(self) -> None:
        assert self.proc.stdout is not None
        try:
            while True:
                chunk = self.proc.stdout.read(256)
                if not chunk:
                    break
                with self._cond:
                    self._buf.extend(chunk)
                    self._cond.notify_all()
        finally:
            with self._cond:
                self._eof = True
                self._cond.notify_all()

    def output(self) -> str:
        with self._lock:
            return self._buf.decode("utf-8", errors="replace")

    def mark(self) -> int:
        with self._lock:
            return len(self._buf)

    def wait_for(self, needle: str, since: int = 0, timeout: float = 900.0) -> str:
        deadline = time.monotonic() + timeout
        needle_bytes = needle.encode("utf-8")
        with self._cond:
            while True:
                idx = self._buf.find(needle_bytes, since)
                if idx != -1:
                    return self._buf[since:].decode("utf-8", errors="replace")
                if self._eof:
                    raise TimeoutError(
                        f"Process exited before {needle!r}; tail={self._buf[max(since, len(self._buf)-600):].decode('utf-8', errors='replace')!r}"
                    )
                rem = deadline - time.monotonic()
                if rem <= 0:
                    raise TimeoutError(
                        f"Timed out waiting for {needle!r}; tail={self._buf[max(since, len(self._buf)-600):].decode('utf-8', errors='replace')!r}"
                    )
                self._cond.wait(timeout=rem)

    def send(self, text: str) -> int:
        assert self.proc.stdin is not None
        pos = self.mark()
        self.proc.stdin.write(text.encode("utf-8"))
        self.proc.stdin.flush()
        return pos

    def run_cmd(self, command: str, prompt: str = "navi:/$ ", timeout: float = 600.0) -> str:
        pos = self.send(command + "\n")
        return self.wait_for(prompt, since=pos, timeout=timeout)

    def shutdown(self, timeout: float = 300.0) -> tuple[int, str]:
        try:
            self.send("shutdown\n")
        except BrokenPipeError:
            pass
        assert self.proc.stdin is not None
        try:
            self.proc.stdin.close()
        except OSError:
            pass
        rc = self.proc.wait(timeout=timeout)
        self._reader.join(timeout=5.0)
        return rc, self.output()

    def terminate_if_alive(self) -> None:
        if self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=5.0)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                self.proc.wait(timeout=5.0)


def run_curl(url: str, timeout: float = 60.0) -> tuple[int, str, float]:
    t0 = time.monotonic()
    res = subprocess.run(
        ["curl", "--noproxy", "*", "-sS", "-i", "--max-time", str(timeout), url],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    elapsed_ms = (time.monotonic() - t0) * 1000.0
    combined = res.stdout + (("\n[stderr] " + res.stderr) if res.stderr else "")
    return res.returncode, combined, elapsed_ms


def backend_args(kind: str) -> list[str]:
    if kind == "w8a16":
        return [
            "--backend", "cuda-w8a16",
            "--cuda-w4", str(W8A16_W4),
            "--cuda-mdu", str(W8A16_MDU),
            "--stop-on-mismatch",
        ]
    if kind == "fp16":
        return [
            "--backend", "cuda-fp16",
            "--cuda-w4", str(FP16_W4),
            "--cuda-mdu", str(FP16_MDU),
            "--stop-on-mismatch",
        ]
    raise ValueError(kind)


def main() -> int:
    parser = argparse.ArgumentParser(description="NAVI OS Neural CUDA Acceptance Suite")
    parser.add_argument("--only", default="all", help="Comma-separated runs: D,FP16,A,B,C or all")
    parser.add_argument("--http-port", type=int, default=18088)
    args = parser.parse_args()

    selected = {"D", "FP16", "A", "B", "C"} if args.only == "all" else {x.strip().upper() for x in args.only.split(",")}
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    tmpdir = Path(tempfile.mkdtemp(prefix="navios_neural_accept_"))
    logs: list[str] = []
    runs: list[dict[str, Any]] = []

    def add_log(title: str, body: str) -> None:
        logs.append(f"\n{'=' * 72}\n{title}\n{'=' * 72}\n{body.rstrip()}\n")
        # Flush progressively so partial mismatch diagnostics are never lost.
        (RESULTS_DIR / "neural_acceptance_log.txt").write_text("".join(logs), encoding="utf-8")

    def record(run_id: str, backend: str, ok: bool, details: dict[str, Any]) -> None:
        tag = "PASS" if ok else "FAIL"
        print(f"[{tag}] {run_id} ({backend})", flush=True)
        if not ok:
            print(f"       details: {details}", flush=True)
        runs.append({"run": run_id, "backend": backend, "passed": ok, **details})
        (RESULTS_DIR / "neural_metrics.json").write_text(
            json.dumps({"timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "runs": runs}, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )

    persist_disk = tmpdir / "neural_persist.img"
    shutil.copy2(DISK_IMG, persist_disk)

    try:
        # Run D first (fast sanity check: existing OI ELF p7075_julian.elf on W8A16)
        if "D" in selected:
            oi_elf = REPO_ROOT / "examples" / "oi" / "build" / "rv32im" / "p7075_julian.elf"
            cmd = [str(LAINV_CLI), str(oi_elf), *backend_args("w8a16"), "--max-cycles", "0"]
            t0 = time.monotonic()
            res = subprocess.run(cmd, cwd=str(REPO_ROOT), capture_output=True, text=True, timeout=300)
            elapsed = time.monotonic() - t0
            out = res.stdout + res.stderr
            s = parse_summary(out)
            add_log("Neural Run D: OI p7075_julian.elf (cuda-w8a16 + MDU)", out)
            ok = (
                res.returncode == 0
                and "P7075_julian: 1/1/4713BC" in out
                and "23/12/2026" in out
                and s.get("shadow_mismatches", -1) == 0
            )
            record("D_oi_p7075_julian", "cuda-w8a16", ok, {"rc": res.returncode, "elapsed_s": round(elapsed, 2), "summary": s})

        # FP16 smoke test: boot + uname + neural + shutdown
        if "FP16" in selected:
            d_fp16 = tmpdir / "fp16_boot.img"
            shutil.copy2(DISK_IMG, d_fp16)
            cmd = [
                str(LAINV_CLI), str(KERNEL_ELF),
                *backend_args("fp16"),
                "--disk", str(d_fp16),
                "--uart-cmd", "uname\nneural\nshutdown\n",
                "--max-cycles", "0",
            ]
            t0 = time.monotonic()
            res = subprocess.run(cmd, cwd=str(REPO_ROOT), capture_output=True, text=True, timeout=1800)
            elapsed = time.monotonic() - t0
            out = res.stdout + res.stderr
            s = parse_summary(out)
            add_log("Neural FP16 Smoke: Boot + uname + neural + shutdown", out)
            ok = (
                res.returncode == 0
                and "NAVI OS 0.1.0" in out
                and "shadow_mismatches=0" in out
                and s.get("shadow_mismatches", -1) == 0
                and s.get("halted") is True
            )
            record("FP16_boot_smoke", "cuda-fp16", ok, {"rc": res.returncode, "elapsed_s": round(elapsed, 2), "summary": s})

        # Neural Run A: Boot + Diagnostics + FS Write + Independent ELFs + Shutdown
        if "A" in selected:
            cmds_a = (
                "uname\nneural\nipc\nmargin\nshadow\nfree\n"
                "echo neural-persist-ok > /persist.txt\n"
                "cat /persist.txt\n"
                "run /bin/hello.elf\n"
                "run /bin/calc.elf 6*7\n"
                "shutdown\n"
            )
            cmd = [
                str(LAINV_CLI), str(KERNEL_ELF),
                *backend_args("w8a16"),
                "--disk", str(persist_disk),
                "--uart-cmd", cmds_a,
                "--max-cycles", "0",
            ]
            t0 = time.monotonic()
            res = subprocess.run(cmd, cwd=str(REPO_ROOT), capture_output=True, text=True, timeout=2400)
            elapsed = time.monotonic() - t0
            out = res.stdout + res.stderr
            s = parse_summary(out)
            add_log("Neural Run A: Boot + Diag + FS Write + hello + calc 6*7 (cuda-w8a16)", out)
            ok = (
                res.returncode == 0
                and "NAVI OS 0.1.0" in out
                and "neural-persist-ok" in out
                and "Hello, Wired!" in out
                and "42" in out
                and s.get("shadow_mismatches", -1) == 0
                and s.get("halted") is True
            )
            record("A_boot_diag_fs_apps", "cuda-w8a16", ok, {"rc": res.returncode, "elapsed_s": round(elapsed, 2), "summary": s})

        # Neural Run B: Reboot Persistence Check
        if "B" in selected:
            cmd = [
                str(LAINV_CLI), str(KERNEL_ELF),
                *backend_args("w8a16"),
                "--disk", str(persist_disk),
                "--uart-cmd", "cat /persist.txt\nshutdown\n",
                "--max-cycles", "0",
            ]
            t0 = time.monotonic()
            res = subprocess.run(cmd, cwd=str(REPO_ROOT), capture_output=True, text=True, timeout=1800)
            elapsed = time.monotonic() - t0
            out = res.stdout + res.stderr
            s = parse_summary(out)
            add_log("Neural Run B: Reboot Persistence Check (cuda-w8a16)", out)
            ok = (
                res.returncode == 0
                and "neural-persist-ok" in out
                and s.get("shadow_mismatches", -1) == 0
                and s.get("halted") is True
            )
            record("B_reboot_persistence", "cuda-w8a16", ok, {"rc": res.returncode, "elapsed_s": round(elapsed, 2), "summary": s})

        # Neural Run C: Background httpd.elf & + Live curl + Live Edit + Second curl + kill + reclaim
        if "C" in selected:
            d_http = tmpdir / "neural_http.img"
            shutil.copy2(DISK_IMG, d_http)
            port = args.http_port
            cmd = [
                str(LAINV_CLI), str(KERNEL_ELF),
                *backend_args("w8a16"),
                "--disk", str(d_http),
                "--net-http", f"127.0.0.1:{port}",
                "--uart-stdin",
                "--max-cycles", "0",
            ]
            sess = InteractiveSession(cmd)
            extra: list[str] = []
            t0 = time.monotonic()
            try:
                sess.wait_for("navi:/$ ", timeout=1200.0)
                m = sess.send("run /bin/httpd.elf &\n")
                sess.wait_for("listening", since=m, timeout=900.0)
                ps_out = sess.run_cmd("ps", timeout=300.0)
                rc1, resp1, ms1 = run_curl(f"http://127.0.0.1:{port}/", timeout=300.0)
                extra.append(f"--- GET / ({ms1:.2f} ms, rc={rc1}) ---\n{resp1}")

                sess.run_cmd('echo "<h2>Neural Live Reload OK</h2>" > /www/index.html', timeout=300.0)
                rc2, resp2, ms2 = run_curl(f"http://127.0.0.1:{port}/", timeout=300.0)
                extra.append(f"--- GET / after live edit ({ms2:.2f} ms, rc={rc2}) ---\n{resp2}")

                sess.run_cmd("kill 1", timeout=300.0)
                ps_after = sess.run_cmd("ps", timeout=300.0)
                ns_after = sess.run_cmd("netstat", timeout=300.0)
                free_after = sess.run_cmd("free", timeout=300.0)
                rc_end, full_out = sess.shutdown(timeout=300.0)
                elapsed = time.monotonic() - t0
                s = parse_summary(full_out)
                add_log("Neural Run C: Background httpd.elf & + Live curl + Live Edit + Kill (cuda-w8a16)", full_out + "\n" + "\n".join(extra))
                m_fa = FREE_RE.search(free_after)
                m_sl = SLOTS_RE.search(free_after)
                m_ns = NETSTAT_LISTEN_RE.search(ns_after)
                ok = (
                    rc_end == 0
                    and "httpd.elf" in ps_out
                    and rc1 == 0
                    and bool(HTTP_OK_RE.search(resp1))
                    and "Present day. Present times" in resp1
                    and rc2 == 0
                    and bool(HTTP_OK_RE.search(resp2))
                    and "Neural Live Reload OK" in resp2
                    and "httpd.elf" not in ps_after
                    and (m_ns is not None and int(m_ns.group(1)) == 0)
                    and (m_fa is not None and int(m_fa.group(1)) == 0)
                    and (m_sl is not None and int(m_sl.group(1)) == 0)
                    and s.get("shadow_mismatches", -1) == 0
                )
                record(
                    "C_httpd_live_reload_kill",
                    "cuda-w8a16",
                    ok,
                    {
                        "rc": rc_end,
                        "elapsed_s": round(elapsed, 2),
                        "get_root_ms": round(ms1, 2),
                        "get_live_ms": round(ms2, 2),
                        "summary": s,
                    },
                )
            except Exception as exc:
                sess.terminate_if_alive()
                elapsed = time.monotonic() - t0
                out = sess.output()
                add_log("Neural Run C FAILED", out + "\n" + "\n".join(extra) + f"\nERROR: {exc}")
                record("C_httpd_live_reload_kill", "cuda-w8a16", False, {"elapsed_s": round(elapsed, 2), "error": str(exc), "summary": parse_summary(out)})
    finally:
        shutil.rmtree(tmpdir, ignore_errors=True)

    failed = sum(1 for r in runs if not r["passed"])
    print(f"\nNeural Summary: {len(runs) - failed}/{len(runs)} passed -> {RESULTS_DIR / 'neural_metrics.json'}")
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
