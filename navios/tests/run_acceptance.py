#!/usr/bin/env python3
"""NAVI OS 12-Scenario Automated Acceptance Suite (Reference Backend).

Never modifies navios/build/navios_disk.img; every test copies it to a fresh
temporary directory. Uses loopback (127.0.0.1) with --noproxy '*' for curl.

Outputs:
  navios/results/ref_acceptance_log.txt
  navios/results/ref_metrics.json
"""

from __future__ import annotations

import argparse
import json
import os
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
MKFS_BIN = REPO_ROOT / "navios" / "navifs-mkfs" / "target" / "release" / "navifs-mkfs"
RESULTS_DIR = REPO_ROOT / "navios" / "results"

SUMMARY_RE = re.compile(
    r"windows=(\d+)\s+\(cpu=(\d+)\s+mdu_ops=(\d+)\)\s+"
    r"cycles=(\d+)\s+ipc=([0-9.]+)\s+\|\s+"
    r"wall_s=([0-9.]+)\s+ips=([0-9.]+)\s+\|\s+"
    r"halted=(true|false)\s+final_pc=(0x[0-9a-fA-F]+)\s+a0=(-?\d+)\s+"
    r"shadow_mismatches=(\d+)\s+idle_pauses=(\d+)\s+idle_ms=(\d+)"
    r"(?:\s+min_margin=([+-]?[0-9.]+))?"
    r"(?:\s+shutdown_code=(-?\d+))?"
)

FREE_RE = re.compile(r"app_slots_used=(\d+)\s+B")
SLOTS_RE = re.compile(r"Slots:\s*(\d+)/(\d+)\s+active")
HTTP_OK_RE = re.compile(r"^HTTP/1\.[01] 200 OK\r?$", re.MULTILINE)
PS_PID_RE = re.compile(r"^\s*(\d+)\s+\d+\s+\S+\s+/bin/httpd\.elf\b|^\s*(\d+)\s+.*httpd\.elf", re.MULTILINE)
NETSTAT_LISTEN_RE = re.compile(r"listeners=(\d+)")
NETSTAT_CONNS_RE = re.compile(r"conns=(\d+)")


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
        "ips": float(m.group(7)),
        "halted": m.group(8) == "true",
        "final_pc": m.group(9),
        "a0": int(m.group(10)),
        "shadow_mismatches": int(m.group(11)),
        "idle_pauses": int(m.group(12)),
        "idle_ms": int(m.group(13)),
    }
    if m.group(14) is not None:
        out["min_margin"] = float(m.group(14))
    if m.group(15) is not None:
        out["shutdown_code"] = int(m.group(15))
    return out


class InteractiveSession:
    """Drives lainv-cli --uart-stdin interactively via pipes with non-blocking reads."""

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

    def wait_for(self, needle: str, since: int = 0, timeout: float = 30.0) -> str:
        deadline = time.monotonic() + timeout
        needle_bytes = needle.encode("utf-8")
        with self._cond:
            while True:
                idx = self._buf.find(needle_bytes, since)
                if idx != -1:
                    return self._buf[since:].decode("utf-8", errors="replace")
                if self._eof:
                    raise TimeoutError(
                        f"Process exited before seeing {needle!r}; tail={self._buf[max(since, len(self._buf)-400):].decode('utf-8', errors='replace')!r}"
                    )
                rem = deadline - time.monotonic()
                if rem <= 0:
                    raise TimeoutError(
                        f"Timed out waiting for {needle!r}; tail={self._buf[max(since, len(self._buf)-400):].decode('utf-8', errors='replace')!r}"
                    )
                self._cond.wait(timeout=rem)

    def send(self, text: str) -> int:
        assert self.proc.stdin is not None
        pos = self.mark()
        self.proc.stdin.write(text.encode("utf-8"))
        self.proc.stdin.flush()
        return pos

    def run_cmd(self, command: str, prompt: str = "navi:/$ ", timeout: float = 30.0) -> str:
        pos = self.send(command + "\n")
        return self.wait_for(prompt, since=pos, timeout=timeout)

    def shutdown(self, timeout: float = 20.0) -> tuple[int, str]:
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


def run_curl(url: str, timeout: float = 10.0) -> tuple[int, str, float]:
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


class AcceptanceRunner:
    def __init__(self, skip_regressions: bool = False) -> None:
        self.skip_regressions = skip_regressions
        self.logs: list[str] = []
        self.scenarios: list[dict[str, Any]] = []
        self.tmpdir = Path(tempfile.mkdtemp(prefix="navios_ref_accept_"))

    def log(self, header: str, body: str) -> None:
        self.logs.append(f"\n{'=' * 72}\n{header}\n{'=' * 72}\n{body.rstrip()}\n")

    def record(self, num: int, name: str, passed: bool, details: dict[str, Any]) -> None:
        status = "PASS" if passed else "FAIL"
        print(f"[{status}] Scenario {num:2d}: {name}", flush=True)
        if not passed:
            print(f"       details: {details}", flush=True)
        self.scenarios.append({"id": num, "name": name, "passed": passed, **details})

    def copy_disk(self, name: str) -> Path:
        dst = self.tmpdir / name
        shutil.copy2(DISK_IMG, dst)
        return dst

    def run_all(self) -> dict[str, Any]:
        t_start = time.monotonic()
        try:
            self._run_core_session_1_to_3()
            self._run_reboot_persistence_4()
            self._run_elf_apps_5()
            self._run_httpd_live_6_to_10()
            self._run_chat_and_checkpoint_extras()
            self._run_oi_11()
            self._run_regressions_12()
        finally:
            shutil.rmtree(self.tmpdir, ignore_errors=True)

        total_s = time.monotonic() - t_start
        passed_count = sum(1 for s in self.scenarios if s["passed"])
        metrics = {
            "backend": "ref",
            "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "total_scenarios": len(self.scenarios),
            "passed": passed_count,
            "failed": len(self.scenarios) - passed_count,
            "total_wall_s": round(total_s, 3),
            "artifacts": {
                "navi_kernel_elf_bytes": KERNEL_ELF.stat().st_size,
                "navios_disk_img_bytes": DISK_IMG.stat().st_size,
                "lainv_cli_bytes": LAINV_CLI.stat().st_size,
            },
            "scenarios": self.scenarios,
        }
        RESULTS_DIR.mkdir(parents=True, exist_ok=True)
        (RESULTS_DIR / "ref_acceptance_log.txt").write_text("".join(self.logs), encoding="utf-8")
        (RESULTS_DIR / "ref_metrics.json").write_text(
            json.dumps(metrics, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
        return metrics

    def _run_core_session_1_to_3(self) -> None:
        disk = self.copy_disk("core.img")
        self._persist_disk = disk
        cmd = [
            str(LAINV_CLI),
            str(KERNEL_ELF),
            "--backend", "ref",
            "--disk", str(disk),
            "--uart-stdin",
            "--max-cycles", "0",
        ]
        sess = InteractiveSession(cmd)
        try:
            boot_out = sess.wait_for("navi:/$ ", timeout=20.0)
            s1_ok = "navi:/$ " in boot_out and "NAVI" in boot_out
            self.record(1, "Boot NAVI OS into Shell", s1_ok, {"boot_chars": len(boot_out)})

            diag_cmds = ["uname", "free", "uptime", "neural", "ipc", "margin", "shadow", "bench 50"]
            diag_out = {}
            for c in diag_cmds:
                diag_out[c] = sess.run_cmd(c)
            s2_ok = (
                "NAVI OS 0.1.0" in diag_out["uname"]
                and "RAM:" in diag_out["free"]
                and "backend" in diag_out["neural"].lower()
                and "ipc" in diag_out["ipc"].lower()
                and "margin" in diag_out["margin"].lower()
                and "mismatch" in diag_out["shadow"].lower()
                and "50" in diag_out["bench 50"]
            )
            self.record(2, "Query system & neural diagnostics", s2_ok, {"commands": diag_cmds})

            fs_cmds = [
                "mkdir /work",
                "echo hello-wired > /work/note.txt",
                "echo line2 >> /work/note.txt",
                "cat /work/note.txt",
                "fsck",
            ]
            fs_out = {}
            for c in fs_cmds:
                fs_out[c] = sess.run_cmd(c)
            cat_text = fs_out["cat /work/note.txt"]
            s3_ok = (
                "hello-wired" in cat_text
                and "line2" in cat_text
                and "CLEAN" in fs_out["fsck"]
            )
            self.record(3, "Create directory, write/append file, cat, fsck", s3_ok, {"fsck_clean": "CLEAN" in fs_out["fsck"]})

            rc, full_out = sess.shutdown()
            summary = parse_summary(full_out)
            self.log("Scenarios 1-3: Boot, Diagnostics, FS Write + Shutdown", full_out)
            if rc != 0 or summary.get("shadow_mismatches", -1) != 0:
                self.scenarios[-1]["passed"] = False
                self.scenarios[-1]["shutdown_rc"] = rc
            self.scenarios[-1]["summary"] = summary
        except Exception as exc:
            sess.terminate_if_alive()
            self.log("Scenarios 1-3 FAILED", sess.output() + f"\nERROR: {exc}")
            self.record(1, "Boot/Diag/FS session", False, {"error": str(exc)})

    def _run_reboot_persistence_4(self) -> None:
        disk = self._persist_disk
        cmd = [
            str(LAINV_CLI),
            str(KERNEL_ELF),
            "--backend", "ref",
            "--disk", str(disk),
            "--uart-cmd", "cat /work/note.txt\nfsck\nshutdown\n",
            "--max-cycles", "0",
        ]
        res = subprocess.run(cmd, cwd=str(REPO_ROOT), capture_output=True, text=True, timeout=20)
        combined = res.stdout + res.stderr
        summary = parse_summary(combined)

        mkfs_cat = subprocess.run(
            [str(MKFS_BIN), "cat", str(disk), "/work/note.txt"],
            capture_output=True, text=True, timeout=10,
        )
        mkfs_fsck = subprocess.run(
            [str(MKFS_BIN), "fsck", str(disk)],
            capture_output=True, text=True, timeout=10,
        )
        self.log(
            "Scenario 4: Reboot Persistence",
            combined + f"\n--- navifs-mkfs cat ---\n{mkfs_cat.stdout}{mkfs_cat.stderr}"
            + f"\n--- navifs-mkfs fsck ---\n{mkfs_fsck.stdout}{mkfs_fsck.stderr}",
        )
        ok = (
            res.returncode == 0
            and "hello-wired" in combined
            and "line2" in combined
            and "CLEAN" in combined
            and mkfs_cat.returncode == 0
            and mkfs_cat.stdout.strip() == "hello-wired\nline2"
            and mkfs_fsck.returncode == 0
            and "CLEAN" in mkfs_fsck.stdout
            and summary.get("shadow_mismatches", -1) == 0
        )
        self.record(4, "Reboot persistence check (in-OS + navifs-mkfs)", ok, {"summary": summary, "mkfs_cat": mkfs_cat.stdout.strip()})

    def _run_elf_apps_5(self) -> None:
        disk = self.copy_disk("apps.img")
        cmds = (
            "run /bin/hello.elf\n"
            "run /bin/queens.elf 8\n"
            "run /bin/calc.elf 2+3*4\n"
            "run /bin/life.elf 2 blinker\n"
            "shutdown\n"
        )
        res = subprocess.run(
            [
                str(LAINV_CLI),
                str(KERNEL_ELF),
                "--backend", "ref",
                "--disk", str(disk),
                "--uart-cmd", cmds,
                "--max-cycles", "0",
            ],
            cwd=str(REPO_ROOT), capture_output=True, text=True, timeout=30,
        )
        combined = res.stdout + res.stderr
        summary = parse_summary(combined)
        self.log("Scenario 5: Independent PIE ELFs", combined)
        ok = (
            res.returncode == 0
            and "Hello, Wired!" in combined
            and "92" in combined
            and "14" in combined
            and ("blinker" in combined.lower() or "gen" in combined.lower())
            and summary.get("shadow_mismatches", -1) == 0
        )
        self.record(5, "Execute hello, queens 8, calc 2+3*4, life 2 blinker", ok, {"summary": summary})

    def _run_httpd_live_6_to_10(self) -> None:
        disk = self.copy_disk("httpd.img")
        port = find_free_port()
        cmd = [
            str(LAINV_CLI),
            str(KERNEL_ELF),
            "--backend", "ref",
            "--disk", str(disk),
            "--net-http", f"127.0.0.1:{port}",
            "--uart-stdin",
            "--max-cycles", "0",
        ]
        sess = InteractiveSession(cmd)
        extra_log: list[str] = []
        try:
            sess.wait_for("navi:/$ ", timeout=20.0)
            free_before = sess.run_cmd("free")

            # Scenario 6: background httpd.elf & + shell responsiveness
            mark_bg = sess.send("run /bin/httpd.elf &\n")
            sess.wait_for("listening", since=mark_bg, timeout=20.0)
            time.sleep(0.05)
            ps_out = sess.run_cmd("ps")
            ns_out = sess.run_cmd("netstat")
            alive_out = sess.run_cmd("echo alive")
            m_pid = PS_PID_RE.search(ps_out)
            httpd_pid = int(m_pid.group(1) or m_pid.group(2)) if m_pid else 1
            s6_ok = (
                "httpd.elf" in ps_out
                and "listeners=1" in ns_out
                and "alive" in alive_out
            )
            self.record(6, "Background launch httpd.elf & and Shell responsive", s6_ok, {"httpd_pid": httpd_pid, "port": port})

            # Scenario 7: curl GET /, /status, /about.html
            rc_root, resp_root, ms_root = run_curl(f"http://127.0.0.1:{port}/")
            rc_stat, resp_stat, ms_stat = run_curl(f"http://127.0.0.1:{port}/status")
            rc_about, resp_about, ms_about = run_curl(f"http://127.0.0.1:{port}/about.html")
            extra_log.append(f"--- GET / ({ms_root:.2f} ms, rc={rc_root}) ---\n{resp_root}")
            extra_log.append(f"--- GET /status ({ms_stat:.2f} ms, rc={rc_stat}) ---\n{resp_stat}")
            extra_log.append(f"--- GET /about.html ({ms_about:.2f} ms, rc={rc_about}) ---\n{resp_about}")
            s7_ok = (
                rc_root == 0
                and bool(HTTP_OK_RE.search(resp_root))
                and "Present day. Present times" in resp_root
                and "欢迎访问 Lain-V 微型 HTTP 服务器测试页" in resp_root
                and rc_stat == 0
                and bool(HTTP_OK_RE.search(resp_stat))
                and rc_about == 0
                and bool(HTTP_OK_RE.search(resp_about))
            )
            status_line = resp_root.splitlines()[0].strip() if resp_root else ""
            self.record(
                7,
                "Host curl GET /, /status, /about.html",
                s7_ok,
                {
                    "http_status": status_line,
                    "get_root_ms": round(ms_root, 2),
                    "get_status_ms": round(ms_stat, 2),
                    "get_about_ms": round(ms_about, 2),
                },
            )

            # Scenario 8: live edit /www/index.html while httpd.elf is still running
            sess.run_cmd('echo "<h2>Wired Updated Live</h2>" > /www/index.html')
            cat_updated = sess.run_cmd("cat /www/index.html")
            s8_ok = "Wired Updated Live" in cat_updated
            self.record(8, "Live edit /www/index.html with httpd.elf running", s8_ok, {})

            # Scenario 9: second curl verifies dynamic live reload
            rc_live, resp_live, ms_live = run_curl(f"http://127.0.0.1:{port}/")
            extra_log.append(f"--- GET / (after live edit, {ms_live:.2f} ms, rc={rc_live}) ---\n{resp_live}")
            s9_ok = rc_live == 0 and bool(HTTP_OK_RE.search(resp_live)) and "Wired Updated Live" in resp_live
            self.record(9, "Second curl reflects Wired Updated Live", s9_ok, {"get_live_ms": round(ms_live, 2)})

            # Scenario 10: kill httpd_pid, verify reclaim via ps, netstat, free
            kill_out = sess.run_cmd(f"kill {httpd_pid}")
            time.sleep(0.05)
            ps_after = sess.run_cmd("ps")
            ns_after = sess.run_cmd("netstat")
            free_after = sess.run_cmd("free")
            # Wait past TCP_TIME_WAIT_MS (500ms) to confirm TimeWait connections reap too.
            time.sleep(0.65)
            ns_reaped = sess.run_cmd("netstat")
            m_fa = FREE_RE.search(free_after)
            m_sl = SLOTS_RE.search(free_after)
            app_slots_used_after = int(m_fa.group(1)) if m_fa else -1
            active_slots_after = int(m_sl.group(1)) if m_sl else -1
            ram_reclaimed = app_slots_used_after == 0 and active_slots_after == 0
            m_ns = NETSTAT_LISTEN_RE.search(ns_after)
            listeners_after = int(m_ns.group(1)) if m_ns else -1
            m_cn = NETSTAT_CONNS_RE.search(ns_after)
            conns_immediately = int(m_cn.group(1)) if m_cn else -1
            m_cn2 = NETSTAT_CONNS_RE.search(ns_reaped)
            conns_after_tw = int(m_cn2.group(1)) if m_cn2 else -1
            s10_ok = (
                "httpd.elf" not in ps_after
                and listeners_after == 0
                and ram_reclaimed
            )
            rc, full_out = sess.shutdown()
            summary = parse_summary(full_out)
            self.log(
                "Scenarios 6-10: httpd.elf Background, Live curl, Live Edit, Kill & Reclaim",
                full_out + "\n" + "\n".join(extra_log),
            )
            self.record(
                10,
                "Kill httpd.elf and verify PID, RAM, listener reclaimed",
                s10_ok and rc == 0 and summary.get("shadow_mismatches", -1) == 0,
                {
                    "httpd_pid": httpd_pid,
                    "listeners_after": listeners_after,
                    "conns_immediately_time_wait": conns_immediately,
                    "conns_after_time_wait_ms": conns_after_tw,
                    "app_slots_used_after": app_slots_used_after,
                    "active_slots_after": active_slots_after,
                    "ram_reclaimed": ram_reclaimed,
                    "kill_out": kill_out.strip().splitlines()[:3],
                    "summary": summary,
                },
            )
        except Exception as exc:
            sess.terminate_if_alive()
            self.log("Scenarios 6-10 FAILED", sess.output() + "\n" + "\n".join(extra_log) + f"\nERROR: {exc}")
            self.record(6, "httpd.elf live acceptance", False, {"error": str(exc)})

    def _run_chat_and_checkpoint_extras(self) -> None:
        # chat.elf smoke test (bound to guest port 80 so --net-http forwards raw TCP)
        disk_chat = self.copy_disk("chat.img")
        chat_port = find_free_port()
        sess = InteractiveSession([
            str(LAINV_CLI), str(KERNEL_ELF),
            "--backend", "ref",
            "--disk", str(disk_chat),
            "--net-http", f"127.0.0.1:{chat_port}",
            "--uart-stdin",
            "--max-cycles", "0",
        ])
        chat_transcript = ""
        try:
            sess.wait_for("navi:/$ ", timeout=20.0)
            m = sess.send("run /bin/chat.elf 80 &\n")
            sess.wait_for("listening", since=m, timeout=20.0)
            time.sleep(0.05)

            # UserNetBridge --net-http buffers initial client bytes until \r\n\r\n or 200ms idle,
            # so send a batch request terminated by /quit to exercise greeting, echo, /status, /quit.
            with socket.create_connection(("127.0.0.1", chat_port), timeout=5.0) as s1:
                s1.settimeout(5.0)
                s1.sendall(b"hello-wired\n/status\n/quit\n\r\n\r\n")
                chunks: list[bytes] = []
                while True:
                    try:
                        data = s1.recv(2048)
                        if not data:
                            break
                        chunks.append(data)
                    except socket.timeout:
                        break
                reply = b"".join(chunks).decode("utf-8", errors="replace")
                chat_transcript = f"reply={reply!r}\n"
            sess.run_cmd("kill 1")
            rc, full_out = sess.shutdown()
            chat_ok = (
                rc == 0
                and "NAVI OS Chat" in reply
                and "hello-wired" in reply
                and "BYE" in reply
            )
            self.log("Extra: chat.elf smoke test via --net-http batch", full_out + "\n" + chat_transcript)
            self.record(101, "Extra: chat.elf listen + echo + /status + /quit + kill", chat_ok, {"summary": parse_summary(full_out)})
        except Exception as exc:
            sess.terminate_if_alive()
            self.log("Extra: chat.elf FAILED", sess.output() + f"\n{chat_transcript}\nERROR: {exc}")
            self.record(101, "Extra: chat.elf multi-client broadcast", False, {"error": str(exc)})

        # Checkpoint save/load + virtual clock round-trip
        disk_ckpt = self.copy_disk("ckpt.img")
        ckpt_path = self.tmpdir / "navios_mid.lvcp"
        save_res = subprocess.run(
            [
                str(LAINV_CLI), str(KERNEL_ELF),
                "--backend", "ref",
                "--disk", str(disk_ckpt),
                "--virtual-clock", "1000",
                "--uart-cmd", "uname\n",
                "--uart-keep-open",
                "--max-cycles", "80000",
                "--checkpoint-save", str(ckpt_path),
            ],
            cwd=str(REPO_ROOT), capture_output=True, text=True, timeout=20,
        )
        save_combined = save_res.stdout + save_res.stderr
        save_sum = parse_summary(save_combined)
        load_res = subprocess.run(
            [
                str(LAINV_CLI),
                "--backend", "ref",
                "--checkpoint-load", str(ckpt_path),
                "--uart-cmd", "uptime\nshutdown\n",
                "--max-cycles", "0",
            ],
            cwd=str(REPO_ROOT), capture_output=True, text=True, timeout=20,
        )
        load_combined = load_res.stdout + load_res.stderr
        load_sum = parse_summary(load_combined)
        self.log(
            "Extra: Virtual Clock + Checkpoint Save/Load",
            f"--- SAVE (rc={save_res.returncode}) ---\n{save_combined}\n--- LOAD (rc={load_res.returncode}) ---\n{load_combined}",
        )
        ckpt_ok = (
            ckpt_path.exists()
            and save_sum.get("halted") is False
            and load_res.returncode == 0
            and load_sum.get("halted") is True
            and load_sum.get("cycles", 0) > save_sum.get("cycles", 0)
            and load_sum.get("shadow_mismatches", -1) == 0
        )
        self.record(
            102,
            "Extra: --virtual-clock + --checkpoint-save/--checkpoint-load resume",
            ckpt_ok,
            {
                "checkpoint_bytes": ckpt_path.stat().st_size if ckpt_path.exists() else 0,
                "save_cycles": save_sum.get("cycles"),
                "load_cycles": load_sum.get("cycles"),
                "load_summary": load_sum,
            },
        )

    def _run_oi_11(self) -> None:
        oi_cases = [
            ("p7075_julian.elf", "P7075_julian: 1/1/4713BC 31/12/1BC 1/1/1 4/10/1582 15/10/1582 29/2/1600 1/3/1700 1/3/1900 29/2/2000 23/12/2026"),
            ("p1219_nqueens.elf", "total=92"),
        ]
        all_ok = True
        details: dict[str, Any] = {}
        logs_buf: list[str] = []
        for elf_name, expected in oi_cases:
            elf_path = REPO_ROOT / "examples" / "oi" / "build" / "rv32im" / elf_name
            res = subprocess.run(
                [str(LAINV_CLI), str(elf_path), "--backend", "ref", "--max-cycles", "0"],
                cwd=str(REPO_ROOT), capture_output=True, text=True, timeout=20,
            )
            combined = res.stdout + res.stderr
            s = parse_summary(combined)
            ok = res.returncode == 0 and expected in combined and s.get("shadow_mismatches", -1) == 0
            all_ok = all_ok and ok
            details[elf_name] = {"ok": ok, "summary": s}
            logs_buf.append(f"--- {elf_name} ---\n{combined}")
        self.log("Scenario 11: OI RV32IM Test Programs", "\n".join(logs_buf))
        self.record(11, "Existing OI ELFs (p7075_julian, p1219_nqueens)", all_ok, details)

    def _run_regressions_12(self) -> None:
        if self.skip_regressions:
            self.record(12, "Regression suite (skipped)", True, {"skipped": True})
            return

        logs_buf: list[str] = []
        cargo_res = subprocess.run(
            ["cargo", "test", "-p", "lainv-soc", "-p", "lainv-cli"],
            cwd=str(REPO_ROOT), capture_output=True, text=True, timeout=120,
        )
        cargo_out = cargo_res.stdout + cargo_res.stderr
        logs_buf.append(f"--- cargo test -p lainv-soc -p lainv-cli (rc={cargo_res.returncode}) ---\n{cargo_out}")

        # Optional check on lainv-cuda (Track 3 may be editing concurrently)
        cuda_cargo = subprocess.run(
            ["cargo", "test", "-p", "lainv-cuda"],
            cwd=str(REPO_ROOT), capture_output=True, text=True, timeout=120,
        )
        logs_buf.append(f"--- cargo test -p lainv-cuda (rc={cuda_cargo.returncode}) ---\n{cuda_cargo.stdout}{cuda_cargo.stderr}")

        env = os.environ.copy()
        env["PYTHONPATH"] = "python"
        pytest_res = subprocess.run(
            [str(REPO_ROOT / ".venv" / "bin" / "pytest"), "-v"],
            cwd=str(REPO_ROOT), env=env, capture_output=True, text=True, timeout=120,
        )
        pytest_out = pytest_res.stdout + pytest_res.stderr
        logs_buf.append(f"--- pytest -v (rc={pytest_res.returncode}) ---\n{pytest_out}")

        netd_res = subprocess.run(
            [str(LAINV_CLI), str(REPO_ROOT / "examples" / "net" / "build" / "lain_netd.elf"), "--net-selftest", "--max-cycles", "200000"],
            cwd=str(REPO_ROOT), capture_output=True, text=True, timeout=20,
        )
        netd_out = netd_res.stdout + netd_res.stderr
        logs_buf.append(f"--- lain_netd.elf --net-selftest (rc={netd_res.returncode}) ---\n{netd_out}")

        self.log("Scenario 12: Regression Verification", "\n".join(logs_buf))
        ok = (
            cargo_res.returncode == 0
            and pytest_res.returncode == 0
            and netd_res.returncode == 0
            and "Overall: PASS" in netd_out
        )
        self.record(
            12,
            "Regressions (cargo test soc/cli, pytest, lain_netd selftest)",
            ok,
            {
                "cargo_soc_cli_rc": cargo_res.returncode,
                "cargo_cuda_rc": cuda_cargo.returncode,
                "pytest_rc": pytest_res.returncode,
                "lain_netd_rc": netd_res.returncode,
                "lain_netd_summary": parse_summary(netd_out),
            },
        )


def main() -> int:
    parser = argparse.ArgumentParser(description="NAVI OS Reference Backend 12-scenario acceptance suite")
    parser.add_argument("--skip-regressions", action="store_true")
    args = parser.parse_args()

    runner = AcceptanceRunner(skip_regressions=args.skip_regressions)
    metrics = runner.run_all()
    print(
        f"\nSummary: {metrics['passed']}/{metrics['total_scenarios']} passed "
        f"in {metrics['total_wall_s']:.2f}s -> {RESULTS_DIR / 'ref_metrics.json'}"
    )
    return 0 if metrics["failed"] == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
