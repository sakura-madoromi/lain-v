"""Fast batched X-ray scanner for Lain-V Stage 2 (W = 4) Core across all 11 real RV32I ELFs."""

from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path
import time

import numpy as np
import torch

from lainv.model.core_w4 import LainVW4Config, LainVW4Core
from lainv.soc_w4 import RustWindowSoc, compute_w4_exact_match, numpy_w4_batch_to_torch

ALL_ELFS = [
    "examples/build/hello.elf",
    "examples/build/isa_torture.elf",
    "examples/build/quicksort.elf",
    "examples/build/sieve.elf",
    "examples/build/fib.elf",
    "examples/oi/build/rv32i/p8819_galaxy.elf",
    "examples/oi/build/rv32i/p4779_dijkstra.elf",
    "examples/oi/build/rv32i/p7075_julian.elf",
    "examples/oi/build/rv32i/p1601_p3374_combo.elf",
    "examples/oi/build/rv32i/p18118_bomb.elf",
    "examples/oi/build/rv32i/p1219_nqueens.elf",
]


def collect_elf_dataset(elf: str, max_windows: int = 100_000) -> tuple[dict[str, np.ndarray], list[list[str]]]:
    soc = RustWindowSoc()
    soc.load_elf_file(elf)
    _outcome, tr = soc.run_reference_window(max_windows=max_windows, record_trace=True)
    n = len(tr)
    pc_base = np.array([w["pc_base"] for w in tr], dtype=np.uint32)
    insts = np.array([w["insts"] for w in tr], dtype=np.uint32)
    rs1_vals = np.zeros((n, 4), dtype=np.uint32)
    rs2_vals = np.zeros((n, 4), dtype=np.uint32)
    prev_regs = [0] * 32
    for i, w in enumerate(tr):
        ins = w["insts"]
        for lane in range(4):
            r1 = (ins[lane] >> 15) & 31
            r2 = (ins[lane] >> 20) & 31
            rs1_vals[i, lane] = prev_regs[r1] if r1 else 0
            rs2_vals[i, lane] = prev_regs[r2] if r2 else 0
        prev_regs = w["regs_after"]
    arrs = {
        "pc_base": pc_base,
        "insts": insts,
        "rs1_vals": rs1_vals,
        "rs2_vals": rs2_vals,
        "alu_out": np.array([w["alu_out"] for w in tr], dtype=np.uint32),
        "mem_wdata": np.array([w["mem_wdata"] for w in tr], dtype=np.uint32),
        "commit": np.array([w["commit"] for w in tr], dtype=np.uint8),
        "rd_we": np.array([w["rd_we"] for w in tr], dtype=np.uint8),
        "mem_op": np.array([w["mem_op"] for w in tr], dtype=np.uint8),
        "next_pc": np.array([w["next_pc"] for w in tr], dtype=np.uint32),
        "halt": np.array([w["halt"] for w in tr], dtype=np.uint8),
        "alu_out_valid": np.array([w["alu_out_valid"] for w in tr], dtype=np.uint8),
        "mem_wdata_valid": np.array([w["mem_wdata_valid"] for w in tr], dtype=np.uint8),
    }
    disasms = [w["disasms"] for w in tr]
    return arrs, disasms


def main() -> None:
    parser = argparse.ArgumentParser(description="Batched X-ray of Lain-V W=4 checkpoint on real ELFs")
    parser.add_argument("--ckpt", required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--both", action="store_true", help="Test both ema_state_dict and model_state_dict")
    parser.add_argument("--no-ema", action="store_true")
    parser.add_argument("--max-pcs", type=int, default=15)
    parser.add_argument("--elfs", nargs="*", default=list(ALL_ELFS))
    args = parser.parse_args()

    device = torch.device(args.device)
    ckpt = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    cfg = LainVW4Config(**ckpt["model_config"])
    step = ckpt.get("step")

    t0 = time.perf_counter()
    datasets = {elf: collect_elf_dataset(elf) for elf in args.elfs}
    print(f"Prepared {len(args.elfs)} ELF oracle traces in {time.perf_counter() - t0:.1f}s", flush=True)

    if args.both:
        keys = [k for k in ("ema_state_dict", "model_state_dict") if ckpt.get(k) is not None]
    elif args.no_ema:
        keys = ["model_state_dict"]
    else:
        keys = ["ema_state_dict" if ckpt.get("ema_state_dict") is not None else "model_state_dict"]

    for key in keys:
        model = LainVW4Core(cfg).to(device)
        model.load_state_dict(ckpt[key])
        model.eval()
        print(f"\n=== BATCHED X-RAY: {args.ckpt} [{key}] step={step} ===", flush=True)
        passed_cnt = 0
        total_errs_all = 0
        total_wins_all = 0
        for elf in args.elfs:
            arrs, disasms = datasets[elf]
            n = len(arrs["pc_base"])
            total_wins_all += n
            fail_idxs: list[int] = []
            fail_fields: Counter[str] = Counter()
            fail_pcs: Counter[int] = Counter()
            first_fail_detail: dict[int, tuple[int, list[str], list[int], list[int], list[str]]] = {}
            min_m = 1e9
            with torch.no_grad():
                for s in range(0, n, args.batch_size):
                    e = min(s + args.batch_size, n)
                    b_np = {k: v[s:e] for k, v in arrs.items()}
                    b = numpy_w4_batch_to_torch(b_np, device)
                    out = model(b["pc_base"], b["insts"], b["rs1_vals"], b["rs2_vals"])
                    preds = model.decode_predictions(out)
                    em = compute_w4_exact_match(preds, b)
                    m = model.compute_min_signed_margin(out, b)
                    if m < min_m:
                        min_m = m
                    bad = (~em["all_ok"]).nonzero(as_tuple=True)[0].tolist()
                    for idx in bad:
                        gi = s + idx
                        fail_idxs.append(gi)
                        pc = int(arrs["pc_base"][gi])
                        fail_pcs[pc] += 1
                        diffs: list[str] = []
                        if not bool(em["pc_ok"][idx]):
                            fail_fields["next_pc"] += 1
                            p_pc = int(preds["next_pc"][idx])
                            r_pc = int(arrs["next_pc"][gi])
                            diffs.append(f"next_pc: pred={p_pc:#x} ref={r_pc:#x}")
                        if not bool(em["alu_ok"][idx]):
                            fail_fields["alu_out"] += 1
                            for w in range(4):
                                if arrs["alu_out_valid"][gi, w] and int(preds["alu_out"][idx, w]) != int(arrs["alu_out"][gi, w]):
                                    p_a = int(preds["alu_out"][idx, w])
                                    r_a = int(arrs["alu_out"][gi, w])
                                    diffs.append(f"L{w}.alu: pred={p_a:#x} ref={r_a:#x}")
                        if not bool(em["mw_ok"][idx]):
                            fail_fields["mem_wdata"] += 1
                            for w in range(4):
                                if arrs["mem_wdata_valid"][gi, w] and int(preds["mem_wdata"][idx, w]) != int(arrs["mem_wdata"][gi, w]):
                                    p_m = int(preds["mem_wdata"][idx, w])
                                    r_m = int(arrs["mem_wdata"][gi, w])
                                    diffs.append(f"L{w}.mw: pred={p_m:#x} ref={r_m:#x}")
                        if not bool(em["ctrl_ok"][idx]):
                            fail_fields["ctrl"] += 1
                            p_com = preds["commit"][idx].tolist()
                            r_com = arrs["commit"][gi].tolist()
                            p_h = int(preds["halt"][idx])
                            r_h = int(arrs["halt"][gi])
                            diffs.append(f"ctrl: com={p_com}/{r_com} halt={p_h}/{r_h}")
                        if pc not in first_fail_detail:
                            first_fail_detail[pc] = (
                                gi,
                                disasms[gi],
                                arrs["rs1_vals"][gi].tolist(),
                                arrs["rs2_vals"][gi].tolist(),
                                diffs,
                            )

            total_errs_all += len(fail_idxs)
            name = Path(elf).name
            if not fail_idxs:
                passed_cnt += 1
                status = f"PASS 0-ERR! ({n:5d}w)"
            else:
                status = f"ERR {len(fail_idxs):4d}/{n:5d} ({len(fail_pcs):2d} uniq PCs) fields={dict(fail_fields)}"
            print(f"  {name:24s} min_m={min_m:+6.2f} | {status}", flush=True)
            if fail_pcs and (key == keys[0]):
                for pc, cnt in fail_pcs.most_common(args.max_pcs):
                    gi, dis, r1, r2, diffs = first_fail_detail[pc]
                    print(f"      pc={pc:#06x} (x{cnt:3d}, first@{gi}) {dis} | rs1={r1} rs2={r2} | {diffs}", flush=True)
        print(
            f"  SUMMARY [{key}]: PASSED {passed_cnt}/{len(args.elfs)} ELFs | "
            f"total_errs={total_errs_all}/{total_wins_all} ({100.0*(1.0 - total_errs_all/max(1,total_wins_all)):.4f}%)",
            flush=True,
        )


if __name__ == "__main__":
    main()
