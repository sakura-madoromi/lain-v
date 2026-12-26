"""Run real RV32I ELFs on the Stage 2 (W = 4) Superscalar Neural Core via the Rust host loop."""

from __future__ import annotations

import argparse
from contextlib import nullcontext
import json
from pathlib import Path
import sys
import time

import torch

from lainv.model.core_w4 import LainVW4Config, LainVW4Core
from lainv.model.mdu_core import LainVMduCore, NeuralMduExecutor, load_mdu_core
from lainv.soc_w4 import RustWindowSoc, WindowElfReport


def load_w4_core(ckpt_path: str | Path, device: torch.device, *, use_ema: bool = True) -> LainVW4Core:
    try:
        ckpt = torch.load(ckpt_path, map_location=device, weights_only=True)
    except Exception:
        ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    cfg = LainVW4Config(**ckpt["model_config"])
    model = LainVW4Core(cfg).to(device)
    state = (
        ckpt["ema_state_dict"]
        if (use_ema and ckpt.get("ema_state_dict") is not None)
        else ckpt["model_state_dict"]
    )
    model.load_state_dict(state)
    model.eval()
    return model


def _pack_w4_pred(pred: dict[str, torch.Tensor]) -> torch.Tensor:
    # Flat 22-element int64 vector:
    # [0..4]: alu_out, [4..8]: mem_wdata, [8..12]: commit, [12..16]: rd_we, [16..20]: mem_op,
    # [20]: next_pc, [21]: halt
    return torch.cat(
        [
            pred["alu_out"][0],
            pred["mem_wdata"][0],
            pred["commit"][0].long(),
            pred["rd_we"][0].long(),
            pred["mem_op"][0],
            pred["next_pc"][0:1],
            pred["halt"][0:1].long(),
        ],
        dim=0,
    )


def _capture_w4_cuda_graph(
    model: LainVW4Core,
    inp_dev: torch.Tensor,
    device: torch.device,
    amp_dtype: torch.dtype | None,
) -> tuple[torch.cuda.CUDAGraph, torch.Tensor] | None:
    if device.type != "cuda":
        return None
    amp_ctx = (
        torch.amp.autocast("cuda", dtype=amp_dtype)
        if amp_dtype is not None
        else nullcontext()
    )
    try:
        with torch.cuda.device(device):
            s = torch.cuda.Stream(device=device)
            s.wait_stream(torch.cuda.current_stream(device=device))
            with torch.cuda.stream(s):
                for _ in range(3):
                    with amp_ctx:
                        out = model(
                            inp_dev[0:1],
                            inp_dev[1:5].unsqueeze(0),
                            inp_dev[5:9].unsqueeze(0),
                            inp_dev[9:13].unsqueeze(0),
                        )
                    _ = _pack_w4_pred(model.decode_predictions(out))
            torch.cuda.current_stream(device=device).wait_stream(s)

            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                with amp_ctx:
                    out = model(
                        inp_dev[0:1],
                        inp_dev[1:5].unsqueeze(0),
                        inp_dev[5:9].unsqueeze(0),
                        inp_dev[9:13].unsqueeze(0),
                    )
                out_packed = _pack_w4_pred(model.decode_predictions(out))
            torch.cuda.synchronize(device=device)
        return graph, out_packed
    except Exception as exc:
        print(
            f"[warn] CUDA/HIP Graph capture failed on {device}, falling back to eager execution: {exc}",
            file=sys.stderr,
        )
        return None


@torch.no_grad()
def run_elf_on_w4_core(
    model: LainVW4Core,
    elf_path: str | Path,
    device: torch.device,
    *,
    max_windows: int = 100_000,
    shadow_check: bool = True,
    stop_on_mismatch: bool = False,
    trace_out: str | Path | None = None,
    amp_dtype: torch.dtype | None = None,
    use_cuda_graph: bool = True,
    mdu_model: LainVMduCore | None = None,
) -> WindowElfReport:
    """Execute an RV32I or RV32IM ELF via Rust host loop + Neural W=4 Core (+ optional Neural MDU)."""
    t0 = time.perf_counter()
    soc = RustWindowSoc()
    soc.load_elf_file(elf_path)
    model.eval()

    mdu_executor = (
        NeuralMduExecutor(
            mdu_model, device, amp_dtype=amp_dtype, use_cuda_graph=use_cuda_graph
        )
        if mdu_model is not None
        else None
    )

    # Single 13-element flat host/device buffer: [pc_base, inst0..3, rs1_0..3, rs2_0..3]
    inp_cpu = torch.zeros((13,), dtype=torch.long)
    inp_dev = torch.zeros((13,), dtype=torch.long, device=device)
    amp_ctx = (
        torch.amp.autocast("cuda", dtype=amp_dtype)
        if (amp_dtype is not None and device.type == "cuda")
        else nullcontext()
    )
    captured = (
        _capture_w4_cuda_graph(model, inp_dev, device, amp_dtype)
        if (use_cuda_graph and device.type == "cuda")
        else None
    )

    def neural_backend(
        pc_base: int,
        insts: tuple[int, ...],
        rs1_vals: tuple[int, ...],
        rs2_vals: tuple[int, ...],
    ) -> tuple[list[int], list[int], list[bool], list[bool], list[int], int, bool]:
        inp_cpu[0] = pc_base
        inp_cpu[1] = insts[0]
        inp_cpu[2] = insts[1]
        inp_cpu[3] = insts[2]
        inp_cpu[4] = insts[3]
        inp_cpu[5] = rs1_vals[0]
        inp_cpu[6] = rs1_vals[1]
        inp_cpu[7] = rs1_vals[2]
        inp_cpu[8] = rs1_vals[3]
        inp_cpu[9] = rs2_vals[0]
        inp_cpu[10] = rs2_vals[1]
        inp_cpu[11] = rs2_vals[2]
        inp_cpu[12] = rs2_vals[3]
        inp_dev.copy_(inp_cpu)

        if captured is not None:
            graph, out_packed = captured
            with torch.cuda.device(device):
                graph.replay()
            vals = out_packed.tolist()
        else:
            with amp_ctx:
                out = model(
                    inp_dev[0:1],
                    inp_dev[1:5].unsqueeze(0),
                    inp_dev[5:9].unsqueeze(0),
                    inp_dev[9:13].unsqueeze(0),
                )
            vals = _pack_w4_pred(model.decode_predictions(out)).tolist()

        return (
            [int(vals[0]), int(vals[1]), int(vals[2]), int(vals[3])],
            [int(vals[4]), int(vals[5]), int(vals[6]), int(vals[7])],
            [bool(vals[8]), bool(vals[9]), bool(vals[10]), bool(vals[11])],
            [bool(vals[12]), bool(vals[13]), bool(vals[14]), bool(vals[15])],
            [int(vals[16]), int(vals[17]), int(vals[18]), int(vals[19])],
            int(vals[20]),
            bool(vals[21]),
        )

    outcome, trace = soc.run_window_with_backend(
        neural_backend,
        max_windows=max_windows,
        shadow_check=shadow_check,
        stop_on_mismatch=stop_on_mismatch,
        record_trace=(trace_out is not None),
        mdu_fn=mdu_executor,
    )

    if trace_out is not None:
        with Path(trace_out).open("w", encoding="utf-8") as f:
            for snap in trace:
                f.write(json.dumps(snap) + "\n")

    regs = outcome["regs"]
    a0 = regs[10] - (1 << 32) if regs[10] >= (1 << 31) else regs[10]
    return WindowElfReport(
        elf_path=str(elf_path),
        windows=int(outcome["windows"]),
        retired_insts=int(outcome["retired_insts"]),
        ipc=round(float(outcome["ipc"]), 3),
        halted=bool(outcome["halted"]),
        final_pc=int(outcome["final_pc"]),
        a0=int(a0),
        uart_output=str(outcome["uart_output"]),
        shadow_mismatches=int(outcome["shadow_mismatches"]),
        first_mismatch=outcome.get("first_mismatch"),
        runtime_error=outcome.get("runtime_error"),
        elapsed_sec=round(time.perf_counter() - t0, 3),
        cpu_windows=int(outcome.get("cpu_windows", outcome["windows"])),
        mdu_ops=int(outcome.get("mdu_ops", 0)),
    )


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Run a bare-metal RV32I/RV32IM ELF on W=4 Neural Lain-V Core (+ optional Neural MDU)")
    parser.add_argument("--ckpt", required=True)
    parser.add_argument("--mdu-ckpt", default=None, help="Optional trained Radix-4 Neural MDU checkpoint for RV32IM")
    parser.add_argument("--elf", required=True)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--max-windows", type=int, default=100_000)
    parser.add_argument("--no-shadow", action="store_true")
    parser.add_argument("--no-ema", action="store_true")
    parser.add_argument("--no-cuda-graph", action="store_true")
    parser.add_argument("--stop-on-mismatch", action="store_true")
    parser.add_argument("--trace-out", default=None)
    args = parser.parse_args(argv)

    device = torch.device(
        ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
    )
    model = load_w4_core(args.ckpt, device, use_ema=not args.no_ema)
    mdu_model = (
        load_mdu_core(args.mdu_ckpt, device, use_ema=not args.no_ema)
        if args.mdu_ckpt
        else None
    )
    rep = run_elf_on_w4_core(
        model,
        args.elf,
        device,
        max_windows=args.max_windows,
        shadow_check=not args.no_shadow,
        stop_on_mismatch=args.stop_on_mismatch,
        trace_out=args.trace_out,
        use_cuda_graph=not args.no_cuda_graph,
        mdu_model=mdu_model,
    )
    mdu_tag = f" (cpu={rep.cpu_windows}, mdu={rep.mdu_ops})" if rep.mdu_ops > 0 else ""
    print(
        f"[Lain-V W=4 Superscalar] elf={rep.elf_path} halted={rep.halted} "
        f"windows={rep.windows}{mdu_tag} retired={rep.retired_insts} ipc={rep.ipc:.2f} "
        f"a0={rep.a0} mismatches={rep.shadow_mismatches} ({rep.elapsed_sec}s)"
    )
    if rep.uart_output:
        print("--- UART OUTPUT ---")
        print(rep.uart_output, end="" if rep.uart_output.endswith("\n") else "\n")
    if rep.runtime_error is not None:
        print(f"Runtime error: {rep.runtime_error}", file=sys.stderr)
    if rep.first_mismatch is not None:
        print("First mismatch:", json.dumps(rep.first_mismatch, indent=2))
    if not rep.halted or rep.shadow_mismatches > 0 or rep.runtime_error is not None:
        sys.exit(1)


if __name__ == "__main__":
    main()
