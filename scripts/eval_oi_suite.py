"""Differential verifier (x86-64 vs Rust RV32I SoC) and Neural Lain-V OI benchmark runner."""

from __future__ import annotations

import argparse
from pathlib import Path
import subprocess
import sys

import torch

from lainv.run_elf import load_core, run_elf_on_neural_core
from lainv.soc import RustSoc

OI_PROGS = [
    ("p18118_bomb", "P18118 [NOIP 2026 T4] 拆弹 / bomb"),
    ("p8819_galaxy", "P8819 [CSP-S 2022 T3] 星战 / galaxy"),
    ("p4779_dijkstra", "P4779 单源最短路 Dijkstra"),
    ("p7075_julian", "P7075 [CSP-S 2020 T1] 儒略日 / julian"),
    ("p1601_p3374_combo", "P1601 高精度 A+B + P3374 树状数组"),
    ("p1219_nqueens", "P1219 八皇后 (N=8)"),
]


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Verify & benchmark Luogu OI suite on x86-64 / Rust / Neural Core")
    parser.add_argument("--oi-dir", default="examples/oi/build")
    parser.add_argument("--ckpt", default=None, help="Optional trained Lain-V checkpoint (.pt) for neural eval")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--max-cycles", type=int, default=200_000)
    parser.add_argument("--no-cuda-graph", action="store_true")
    args = parser.parse_args(argv)

    oi_dir = Path(args.oi_dir)
    model = None
    device = torch.device(
        ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
    )
    if args.ckpt is not None:
        model = load_core(args.ckpt, device)

    print("| 题目 | RV32I 周期 | x86-64 == Rust SoC | Neural Core 状态 | 神经核实时 UART 输出 |")
    print("| :--- | :---: | :---: | :---: | :--- |")

    all_ok = True
    for prog, title in OI_PROGS:
        host_bin = oi_dir / "host" / prog
        elf_path = oi_dir / "rv32i" / f"{prog}.elf"
        if not host_bin.exists() or not elf_path.exists():
            raise FileNotFoundError(f"Missing {host_bin} or {elf_path}; run `bash examples/oi/build_oi.sh` first")

        # 1. Native x86-64 execution
        proc = subprocess.run([str(host_bin)], capture_output=True, text=True, check=False)
        host_out = proc.stdout
        host_rc = proc.returncode & 0xFF

        # 2. Rust RV32I reference SoC execution
        soc = RustSoc()
        soc.load_elf_file(elf_path)
        outcome, _ = soc.run_reference(max_cycles=args.max_cycles, record_trace=False)
        rv_out = outcome["uart_output"]
        rv_a0_rc = outcome["regs"][10] & 0xFF
        cycles = int(outcome["cycles"])

        parity = outcome["halted"] and (host_out == rv_out) and (host_rc == rv_a0_rc)
        if not parity:
            all_ok = False
            print(f"MISMATCH on {prog}: host={host_out!r} (rc={host_rc}) vs rv={rv_out!r} (rc={rv_a0_rc})", file=sys.stderr)

        neural_status = "—"
        uart_disp = rv_out.strip().replace("\n", " / ")
        if model is not None:
            rep = run_elf_on_neural_core(
                model,
                elf_path,
                device,
                max_cycles=args.max_cycles,
                shadow_check=True,
                stop_on_mismatch=True,
                use_cuda_graph=not args.no_cuda_graph,
            )
            n_ok = rep.halted and rep.shadow_mismatches == 0 and rep.runtime_error is None and rep.uart_output == host_out
            if not n_ok:
                all_ok = False
            neural_status = (
                f"**0 错通关** ({rep.elapsed_sec}s)"
                if n_ok
                else f"ERR@{rep.cycles} ({rep.elapsed_sec}s)"
            )
            uart_disp = rep.uart_output.strip().replace("\n", " / ")

        print(f"| {title} | `{cycles:,}` | {'PASS' if parity else 'FAIL'} | {neural_status} | `{uart_disp}` |")

    if not all_ok:
        sys.exit(1)


if __name__ == "__main__":
    main()
