"""Benchmark Luogu OI suite on Rust W=4 reference (IPC + W=1 parity) and Neural W=4 Core."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

import torch

from lainv.run_elf_w4 import load_w4_core, run_elf_on_w4_core
from lainv.soc import RustSoc
from lainv.soc_w4 import RustWindowSoc

OI_PROGS = [
    ("p18118_bomb", "P18118 [NOIP 2026 T4] 拆弹 / bomb"),
    ("p8819_galaxy", "P8819 [CSP-S 2022 T3] 星战 / galaxy"),
    ("p4779_dijkstra", "P4779 单源最短路 Dijkstra"),
    ("p7075_julian", "P7075 [CSP-S 2020 T1] 儒略日 / julian"),
    ("p1601_p3374_combo", "P1601 高精度 A+B + P3374 树状数组"),
    ("p1219_nqueens", "P1219 八皇后 (N=8)"),
]


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Verify W=4 vs W=1 parity & benchmark OI suite")
    parser.add_argument("--oi-dir", default="examples/oi/build/rv32i")
    parser.add_argument("--ckpt", default=None)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--max-windows", type=int, default=200_000)
    parser.add_argument("--no-cuda-graph", action="store_true")
    parser.add_argument("--no-ema", action="store_true")
    args = parser.parse_args(argv)

    oi_dir = Path(args.oi_dir)
    device = torch.device(
        ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
    )
    model = (
        load_w4_core(args.ckpt, device, use_ema=not args.no_ema)
        if args.ckpt is not None
        else None
    )

    print("| 题目 | 总指令数 | W=4 窗口数 | 实测 IPC | W=4 == W=1 | Neural W=4 状态 |")
    print("| :--- | :---: | :---: | :---: | :---: | :---: |")

    all_ok = True
    for prog, title in OI_PROGS:
        elf = oi_dir / f"{prog}.elf"
        s1 = RustSoc()
        s1.load_elf_file(elf)
        o1, _ = s1.run_reference(max_cycles=300_000, record_trace=False)

        s4 = RustWindowSoc()
        s4.load_elf_file(elf)
        o4, _ = s4.run_reference_window(max_windows=args.max_windows, record_trace=False)

        parity = (
            o4["halted"]
            and o4["retired_insts"] == o1["cycles"]
            and o4["final_pc"] == o1["final_pc"]
            and o4["regs"] == o1["regs"]
            and o4["uart_output"] == o1["uart_output"]
            and s4.read_ram(0, 65536) == s1.read_ram(0, 65536)
        )
        if not parity:
            all_ok = False

        neural_str = "—"
        if model is not None:
            rep = run_elf_on_w4_core(
                model,
                elf,
                device,
                max_windows=args.max_windows,
                shadow_check=True,
                stop_on_mismatch=True,
                use_cuda_graph=not args.no_cuda_graph,
            )
            n_ok = rep.halted and rep.shadow_mismatches == 0 and rep.runtime_error is None
            if not n_ok:
                all_ok = False
            detail = ""
            if not n_ok:
                if rep.runtime_error:
                    detail = f" [{rep.runtime_error}]"
                elif rep.first_mismatch and rep.first_mismatch.get("diffs"):
                    detail = f" [{rep.first_mismatch['diffs'][0]}]"
            neural_str = (
                f"**0 错通关** ({rep.elapsed_sec}s)"
                if n_ok
                else f"ERR@{rep.windows}w{detail} ({rep.elapsed_sec}s)"
            )

        print(
            f"| {title} | `{o4['retired_insts']:,}` | `{o4['windows']:,}` | "
            f"`{o4['ipc']:.2f}x` | {'PASS' if parity else 'FAIL'} | {neural_str} |"
        )

    if not all_ok:
        sys.exit(1)


if __name__ == "__main__":
    main()
