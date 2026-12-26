"""Run real bare-metal RV32I ELF binaries on the Neural Lain-V Core with live UART & Shadow diff."""

from __future__ import annotations

import argparse
from contextlib import nullcontext
import json
from pathlib import Path
import sys
import time
from typing import Any

import torch

from lainv.model.core import LainVConfig, LainVCore
from lainv.soc import ElfRunReport, RustSoc, disassemble, step_rv32i_fast


def load_core(ckpt_path: str | Path, device: torch.device, *, use_ema: bool = True) -> LainVCore:
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=True)
    cfg = LainVConfig(**ckpt["model_config"])
    model = LainVCore(cfg).to(device)
    state = (
        ckpt["ema_state_dict"]
        if (use_ema and "ema_state_dict" in ckpt and ckpt["ema_state_dict"] is not None)
        else ckpt["model_state_dict"]
    )
    model.load_state_dict(state)
    model.eval()
    return model


def _compute_masked_bit_conf(
    bit_conf_32x4: torch.Tensor,
    *,
    rd_val_valid: bool,
    mem_addr_valid: bool,
    mem_wdata_valid: bool,
) -> tuple[float, dict[str, float | None]]:
    """Compute per-head & overall minimum bit confidence across semantically active 32-bit heads."""
    head_mins = bit_conf_32x4.amin(dim=0).tolist()  # [rd_val, next_pc, mem_addr, mem_wdata]
    per_head: dict[str, float | None] = {
        "rd_val": round(float(head_mins[0]), 5) if rd_val_valid else None,
        "next_pc": round(float(head_mins[1]), 5),
        "mem_addr": round(float(head_mins[2]), 5) if mem_addr_valid else None,
        "mem_wdata": round(float(head_mins[3]), 5) if mem_wdata_valid else None,
    }
    active = [v for v in per_head.values() if v is not None]
    return min(active), per_head


def _pack_pred_1d(pred: dict[str, torch.Tensor]) -> torch.Tensor:
    return torch.stack(
        [
            pred["rd_val"][0],
            pred["next_pc"][0],
            pred["mem_addr"][0],
            pred["mem_wdata"][0],
            pred["rd_idx"][0],
            pred["rd_we"][0].long(),
            pred["mem_op"][0],
            pred["branch_taken"][0].long(),
            pred["halt"][0].long(),
        ]
    )


def _capture_b1_cuda_graph(
    model: LainVCore,
    inp_dev: torch.Tensor,
    device: torch.device,
    amp_dtype: torch.dtype | None,
) -> tuple[torch.cuda.CUDAGraph, torch.Tensor] | None:
    """Capture B=1 single-cycle forward+decode into a static CUDA/HIP Graph for 5x-15x faster ELF execution."""
    if device.type != "cuda":
        return None
    amp_ctx = (
        torch.amp.autocast("cuda", dtype=amp_dtype)
        if amp_dtype is not None
        else nullcontext()
    )
    try:
        # Warmup on a non-default stream as required by CUDA/HIP Graph capture
        s = torch.cuda.Stream(device=device)
        s.wait_stream(torch.cuda.current_stream(device=device))
        with torch.cuda.stream(s):
            for _ in range(3):
                with amp_ctx:
                    out = model(inp_dev[0:1], inp_dev[1:2], inp_dev[2:3], inp_dev[3:4])
                _ = _pack_pred_1d(model.decode_predictions(out, compute_bit_conf=False))
        torch.cuda.current_stream(device=device).wait_stream(s)

        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            with amp_ctx:
                out = model(inp_dev[0:1], inp_dev[1:2], inp_dev[2:3], inp_dev[3:4])
            out_packed = _pack_pred_1d(model.decode_predictions(out, compute_bit_conf=False))
        torch.cuda.synchronize(device=device)
        return graph, out_packed
    except Exception:
        return None


@torch.no_grad()
def run_elf_on_neural_core(
    model: LainVCore,
    elf_path: str | Path,
    device: torch.device,
    *,
    max_cycles: int = 50_000,
    shadow_check: bool = True,
    stop_on_mismatch: bool = False,
    trace_out: str | Path | None = None,
    stream_uart: bool = False,
    amp_dtype: torch.dtype | None = None,
    use_cuda_graph: bool = True,
) -> ElfRunReport:
    t0 = time.perf_counter()
    soc = RustSoc()
    soc.load_elf_file(elf_path)
    model.eval()

    mismatches = 0
    first_mismatch: dict[str, Any] | None = None
    runtime_error: str | None = None
    trace_f = Path(trace_out).open("w", encoding="utf-8") if trace_out is not None else None

    # Pre-allocated host & device 4-element buffers -> 1 H2D + 1 D2H sync per cycle, zero per-cycle allocs
    inp_cpu = torch.empty((4,), dtype=torch.long)
    inp_dev = torch.zeros((4,), dtype=torch.long, device=device)
    amp_ctx = (
        torch.amp.autocast("cuda", dtype=amp_dtype)
        if (amp_dtype is not None and device.type == "cuda")
        else nullcontext()
    )
    captured = (
        _capture_b1_cuda_graph(model, inp_dev, device, amp_dtype)
        if (use_cuda_graph and trace_f is None and device.type == "cuda")
        else None
    )

    try:
        while not soc.halted and soc.cycles < max_cycles:
            try:
                inst, pc, rs1, rs2 = soc.fetch()
            except ValueError as exc:
                runtime_error = f"fetch failed at cycle {soc.cycles} (pc=0x{soc.pc:08x}): {exc}"
                mismatches += 1
                if first_mismatch is None:
                    first_mismatch = {"cycle": soc.cycles, "pc": f"0x{soc.pc:08x}", "error": runtime_error}
                if trace_f is not None:
                    trace_f.write(
                        json.dumps({"cycle": soc.cycles, "pc": soc.pc, "runtime_error": runtime_error})
                        + "\n"
                    )
                break

            inp_cpu[0] = inst
            inp_cpu[1] = pc
            inp_cpu[2] = rs1
            inp_cpu[3] = rs2
            inp_dev.copy_(inp_cpu)

            if captured is not None:
                graph, out_packed = captured
                graph.replay()
                packed = out_packed.tolist()
                pred = None
            else:
                with amp_ctx:
                    out = model(inp_dev[0:1], inp_dev[1:2], inp_dev[2:3], inp_dev[3:4])
                pred = model.decode_predictions(out, compute_bit_conf=(trace_f is not None))
                packed = _pack_pred_1d(pred).tolist()
            rd_val = int(packed[0])
            next_pc = int(packed[1])
            mem_addr = int(packed[2])
            mem_wdata = int(packed[3])
            rd_idx = int(packed[4])
            rd_we = bool(packed[5])
            mem_op = int(packed[6])
            branch_taken = bool(packed[7])
            halt = bool(packed[8])

            ref_op_kind: int | None = None
            ref_rd_val_valid: bool | None = None
            ref_mem_addr_valid: bool | None = None
            ref_mem_wdata_valid: bool | None = None
            mismatch_fields: list[str] = []

            if shadow_check:
                try:
                    (
                        r_op_kind,
                        r_rd_val,
                        r_next_pc,
                        r_mem_addr,
                        r_mem_wdata,
                        r_rd_idx,
                        r_rd_we,
                        r_mem_op,
                        r_branch,
                        r_halt,
                        r_rd_valid,
                        r_ma_valid,
                        r_mw_valid,
                    ) = step_rv32i_fast(inst, pc, rs1, rs2)
                except ValueError as exc:
                    runtime_error = (
                        f"illegal instruction at cycle {soc.cycles} (pc=0x{pc:08x}, inst=0x{inst:08x}): {exc}"
                    )
                    mismatches += 1
                    if first_mismatch is None:
                        first_mismatch = {
                            "cycle": soc.cycles,
                            "pc": f"0x{pc:08x}",
                            "inst": f"0x{inst:08x}",
                            "error": runtime_error,
                        }
                    if trace_f is not None:
                        trace_f.write(
                            json.dumps(
                                {
                                    "cycle": soc.cycles,
                                    "pc": pc,
                                    "inst": inst,
                                    "runtime_error": runtime_error,
                                }
                            )
                            + "\n"
                        )
                    break

                ref_op_kind = r_op_kind
                ref_rd_val_valid = r_rd_valid
                ref_mem_addr_valid = r_ma_valid
                ref_mem_wdata_valid = r_mw_valid

                if next_pc != r_next_pc:
                    mismatch_fields.append(f"next_pc: pred=0x{next_pc:08x} ref=0x{r_next_pc:08x}")
                if r_rd_valid and rd_val != r_rd_val:
                    mismatch_fields.append(f"rd_val: pred=0x{rd_val:08x} ref=0x{r_rd_val:08x}")
                if r_ma_valid and mem_addr != r_mem_addr:
                    mismatch_fields.append(f"mem_addr: pred=0x{mem_addr:08x} ref=0x{r_mem_addr:08x}")
                if r_mw_valid and mem_wdata != r_mem_wdata:
                    mismatch_fields.append(f"mem_wdata: pred=0x{mem_wdata:08x} ref=0x{r_mem_wdata:08x}")
                if rd_we != r_rd_we:
                    mismatch_fields.append(f"rd_we: pred={rd_we} ref={r_rd_we}")
                if r_rd_we and rd_idx != r_rd_idx:
                    mismatch_fields.append(f"rd_idx: pred={rd_idx} ref={r_rd_idx}")
                if mem_op != r_mem_op:
                    mismatch_fields.append(f"mem_op: pred={mem_op} ref={r_mem_op}")
                if branch_taken != r_branch:
                    mismatch_fields.append(f"branch: pred={branch_taken} ref={r_branch}")
                if halt != r_halt:
                    mismatch_fields.append(f"halt: pred={halt} ref={r_halt}")

                if mismatch_fields:
                    mismatches += 1
                    if first_mismatch is None:
                        first_mismatch = {
                            "cycle": soc.cycles,
                            "pc": f"0x{pc:08x}",
                            "inst": f"0x{inst:08x}",
                            "disasm": disassemble(inst, pc),
                            "rs1_val": f"0x{rs1:08x}",
                            "rs2_val": f"0x{rs2:08x}",
                            "diffs": mismatch_fields,
                        }
                    if stop_on_mismatch:
                        if trace_f is not None:
                            min_conf, per_head = _compute_masked_bit_conf(
                                pred["bit_conf"][0],
                                rd_val_valid=bool(r_rd_valid),
                                mem_addr_valid=bool(r_ma_valid),
                                mem_wdata_valid=bool(r_mw_valid),
                            )
                            trace_f.write(
                                json.dumps(
                                    {
                                        "cycle": soc.cycles,
                                        "pc": pc,
                                        "inst": inst,
                                        "op_kind": r_op_kind,
                                        "disasm": disassemble(inst, pc),
                                        "rs1_val": rs1,
                                        "rs2_val": rs2,
                                        "pred": {
                                            "rd_val": rd_val,
                                            "next_pc": next_pc,
                                            "mem_addr": mem_addr,
                                            "mem_wdata": mem_wdata,
                                            "rd_idx": rd_idx,
                                            "rd_we": rd_we,
                                            "mem_op": mem_op,
                                            "branch_taken": branch_taken,
                                            "halt": halt,
                                        },
                                        "shadow_diffs": mismatch_fields,
                                        "neural_min_bit_conf": min_conf,
                                        "neural_head_min_conf": per_head,
                                    }
                                )
                                + "\n"
                            )
                        break

            try:
                if trace_f is None:
                    uart_byte = soc.commit_fast(
                        inst=inst,
                        pc=pc,
                        rs1_val=rs1,
                        rs2_val=rs2,
                        rd_val=rd_val,
                        next_pc=next_pc,
                        mem_addr=mem_addr,
                        mem_wdata=mem_wdata,
                        rd_idx=rd_idx,
                        rd_we=rd_we,
                        mem_op=mem_op,
                        branch_taken=branch_taken,
                        halt=halt,
                    )
                    if stream_uart and uart_byte is not None:
                        print(chr(uart_byte), end="", flush=True)
                else:
                    snap = soc.commit(
                        inst=inst,
                        pc=pc,
                        rs1_val=rs1,
                        rs2_val=rs2,
                        rd_val=rd_val,
                        next_pc=next_pc,
                        mem_addr=mem_addr,
                        mem_wdata=mem_wdata,
                        rd_idx=rd_idx,
                        rd_we=rd_we,
                        mem_op=mem_op,
                        branch_taken=branch_taken,
                        halt=halt,
                        record_snapshot=True,
                        op_kind=ref_op_kind,
                        rd_val_valid=ref_rd_val_valid,
                        mem_addr_valid=ref_mem_addr_valid,
                        mem_wdata_valid=ref_mem_wdata_valid,
                    )
                    if snap is not None:
                        if stream_uart and snap.get("uart_char") is not None:
                            print(snap["uart_char"], end="", flush=True)
                        min_conf, per_head = _compute_masked_bit_conf(
                            pred["bit_conf"][0],
                            rd_val_valid=bool(snap["rd_val_valid"]),
                            mem_addr_valid=bool(snap["mem_addr_valid"]),
                            mem_wdata_valid=bool(snap["mem_wdata_valid"]),
                        )
                        snap["neural_min_bit_conf"] = min_conf
                        snap["neural_head_min_conf"] = per_head
                        if mismatch_fields:
                            snap["shadow_diffs"] = mismatch_fields
                        trace_f.write(json.dumps(snap) + "\n")
            except ValueError as exc:
                runtime_error = (
                    f"commit failed at cycle {soc.cycles} (pc=0x{pc:08x}, mem_op={mem_op}, "
                    f"mem_addr=0x{mem_addr:08x}): {exc}"
                )
                mismatches += 1
                if first_mismatch is None:
                    first_mismatch = {
                        "cycle": soc.cycles,
                        "pc": f"0x{pc:08x}",
                        "inst": f"0x{inst:08x}",
                        "error": runtime_error,
                    }
                if trace_f is not None:
                    trace_f.write(
                        json.dumps(
                            {
                                "cycle": soc.cycles,
                                "pc": pc,
                                "inst": inst,
                                "runtime_error": runtime_error,
                            }
                        )
                        + "\n"
                    )
                break
    finally:
        if trace_f is not None:
            trace_f.close()

    regs = soc.regs()
    a0 = regs[10] - (1 << 32) if regs[10] >= (1 << 31) else regs[10]
    return ElfRunReport(
        elf_path=str(elf_path),
        cycles=soc.cycles,
        halted=soc.halted,
        final_pc=soc.pc,
        a0=a0,
        uart_output=soc.uart_text(),
        shadow_mismatches=mismatches,
        first_mismatch=first_mismatch,
        elapsed_sec=round(time.perf_counter() - t0, 3),
        runtime_error=runtime_error,
    )


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Run a bare-metal RV32I ELF on Neural Lain-V Core")
    parser.add_argument("--ckpt", required=True, help="Path to trained Lain-V checkpoint (.pt)")
    parser.add_argument("--elf", required=True, help="Path to elf32-littleriscv binary")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--max-cycles", type=int, default=50_000)
    parser.add_argument("--no-shadow", action="store_true")
    parser.add_argument("--no-ema", action="store_true")
    parser.add_argument("--no-cuda-graph", action="store_true")
    parser.add_argument("--stop-on-mismatch", action="store_true")
    parser.add_argument("--trace-out", default=None)
    parser.add_argument("--stream-uart", action="store_true")
    args = parser.parse_args(argv)

    device = torch.device(
        ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
    )
    model = load_core(args.ckpt, device, use_ema=not args.no_ema)
    rep = run_elf_on_neural_core(
        model,
        args.elf,
        device,
        max_cycles=args.max_cycles,
        shadow_check=not args.no_shadow,
        stop_on_mismatch=args.stop_on_mismatch,
        trace_out=args.trace_out,
        stream_uart=args.stream_uart,
        use_cuda_graph=not args.no_cuda_graph,
    )
    print(
        f"\n[Lain-V Neural Core] elf={rep.elf_path} halted={rep.halted} cycles={rep.cycles} "
        f"a0={rep.a0} shadow_mismatches={rep.shadow_mismatches} ({rep.elapsed_sec}s)"
    )
    if not args.stream_uart and rep.uart_output:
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
