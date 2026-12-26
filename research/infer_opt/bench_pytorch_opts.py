"""Track 3 Part 1: Switchable PyTorch Optimization A/B Benchmarks vs Native CUDA (`lainv-cli`).

Compares all inference runners on real RV32I ELF workloads (`quicksort`, `p7075_julian`,
`p1219_nqueens`, `p18118_bomb`) while keeping frozen weights and original `core_w4.py` untouched:

  (A)  eager_fp32               : Original PyTorch eager FP32 baseline
  (B1) eager_fp16_amp           : PyTorch eager + AMP FP16 autocast (FP32 master weights)
  (B2) eager_fp16_pure          : PyTorch eager + model.half() pure FP16 weights/GEMMs
  (C1) cudagraph_fp32           : Full forward + decode captured in CUDA Graph (FP32)
  (C2) cudagraph_fp16_amp       : Full forward + decode captured in CUDA Graph (AMP FP16)
  (C3) cudagraph_fp16_pure      : Full forward + decode captured in CUDA Graph (pure FP16)
  (D1) cg_zerosync_fused_fp32   : CUDA Graph + pinned i32 H2D/D2H + Triton fused IO (FP32)
  (D2) cg_zerosync_fused_fp16a  : CUDA Graph + pinned i32 H2D/D2H + Triton fused IO (AMP FP16)
  (D3) cg_zerosync_fused_fp16p  : CUDA Graph + pinned i32 H2D/D2H + Triton fused IO (pure FP16)
  (E1) compile_ro_fp32          : torch.compile(mode="reduce-overhead") FP32
  (E2) compile_ro_fp16_amp      : torch.compile(mode="reduce-overhead") AMP FP16
  (F1) lainv_cli_fp16           : Existing Native CUDA persistent kernel FP16 (Shadow ON & OFF)
  (F2) lainv_cli_w8a16          : Existing Native CUDA persistent kernel W8A16 (Shadow ON & OFF)

Outputs: research/infer_opt/data/baseline_pytorch_ab.json
"""

from __future__ import annotations

import argparse
from contextlib import nullcontext
import copy
import json
from pathlib import Path
import re
import subprocess
import sys
import time
from typing import Any, Callable

import numpy as np
import torch
import torch.nn.functional as F

from lainv.model.core_w4 import (
    CTRL_PER_LANE,
    GLOBAL_CTRL_SLOTS,
    N_BIT_TOKENS,
    N_CTRL_TOKENS,
    N_PC_TOKENS,
    NUM_BITS,
    NUM_MEM_OPS,
    TOTAL_WORK_SLOTS,
    WINDOW_WIDTH,
    LainVW4Core,
    LainVW4Output,
)
from lainv.run_elf_w4 import _pack_w4_pred, load_w4_core
from lainv.soc_w4 import RustWindowSoc, generate_w4_batch, numpy_w4_batch_to_torch

try:
    import triton
    import triton.language as tl

    HAS_TRITON = True
except Exception:
    HAS_TRITON = False

DEFAULT_CKPT = "runs/rv32i_w4_d256_h8_l2_t12_brnofwd4k/soup_80_20_slim.pt"
DEFAULT_OUT = "research/infer_opt/data/baseline_pytorch_ab.json"
DEFAULT_LAINV_CLI = "target/release/lainv-cli"
DEFAULT_CUDA_FP16 = "runs/exported_fast/lainv_w4_fp16.bin"
DEFAULT_CUDA_W8A16 = "runs/exported_fast/lainv_w4_w8a16.bin"

DEFAULT_ELFS = [
    ("quicksort", "examples/build/quicksort.elf"),
    ("p7075_julian", "examples/oi/build/rv32i/p7075_julian.elf"),
    ("p1219_nqueens", "examples/oi/build/rv32i/p1219_nqueens.elf"),
    ("p18118_bomb", "examples/oi/build/rv32i/p18118_bomb.elf"),
]


if HAS_TRITON:

    @triton.jit
    def _pack_inputs_kernel(
        inp_ptr,          # int32[13]: [pc_base, inst0..3, rs1_0..3, rs2_0..3]
        bit_pos_idx_ptr,  # int32[128]
        bit_state_ptr,    # int32[128]
        pc_base_bits_ptr, # int32[32]
    ):
        idx = tl.arange(0, 128)
        lane = idx // 32
        bit = idx % 32

        pc_base = tl.load(inp_ptr).to(tl.uint32)
        inst_w = tl.load(inp_ptr + 1 + lane).to(tl.uint32)
        rs1_w = tl.load(inp_ptr + 5 + lane).to(tl.uint32)
        rs2_w = tl.load(inp_ptr + 9 + lane).to(tl.uint32)

        ub = bit.to(tl.uint32)
        inst_b = ((inst_w >> ub) & 1).to(tl.int32)
        tl.store(bit_pos_idx_ptr + idx, bit * 2 + inst_b)

        pc_lane = pc_base + (lane * 4).to(tl.uint32)
        pc_b = ((pc_lane >> ub) & 1).to(tl.int32)
        r1_b = ((rs1_w >> ub) & 1).to(tl.int32)
        r2_b = ((rs2_w >> ub) & 1).to(tl.int32)
        tl.store(bit_state_ptr + idx, pc_b | (r1_b << 1) | (r2_b << 2))

        mask_pc = lane == 0
        tl.store(pc_base_bits_ptr + bit, pc_b, mask=mask_pc)

    @triton.jit
    def _decode_outputs_kernel(
        bit_out_ptr,   # [128, 2] (alu_out, mem_wdata)
        commit_ptr,    # [4]
        rd_we_ptr,     # [4]
        mem_op_ptr,    # [4, 9]
        next_pc_ptr,   # [32]
        halt_ptr,      # [1]
        out_ptr,       # int32[10]: [alu0..3, mw0..3, next_pc, packed_ctrl]
    ):
        lane = tl.arange(0, 4)
        bit = tl.arange(0, 32)
        idx = lane[:, None] * 32 + bit[None, :]

        alu_logits = tl.load(bit_out_ptr + idx * 2).to(tl.float32)
        mw_logits = tl.load(bit_out_ptr + idx * 2 + 1).to(tl.float32)
        shift = (1 << bit).to(tl.uint32)[None, :]
        alu_u32 = tl.sum(tl.where(alu_logits > 0.0, shift, tl.zeros((4, 32), dtype=tl.uint32)), axis=1)
        mw_u32 = tl.sum(tl.where(mw_logits > 0.0, shift, tl.zeros((4, 32), dtype=tl.uint32)), axis=1)
        tl.store(out_ptr + lane, alu_u32.to(tl.int32))
        tl.store(out_ptr + 4 + lane, mw_u32.to(tl.int32))

        pc_logits = tl.load(next_pc_ptr + bit).to(tl.float32)
        pc_u32 = tl.sum(tl.where(pc_logits > 0.0, (1 << bit).to(tl.uint32), tl.zeros((32,), dtype=tl.uint32)), axis=0)
        tl.store(out_ptr + 8, pc_u32.to(tl.int32))

        com_l = tl.load(commit_ptr + lane).to(tl.float32)
        we_l = tl.load(rd_we_ptr + lane).to(tl.float32)
        com_mask = tl.sum(tl.where(com_l > 0.0, (1 << lane).to(tl.uint32), tl.zeros((4,), dtype=tl.uint32)), axis=0)
        we_mask = tl.sum(tl.where(we_l > 0.0, (1 << lane).to(tl.uint32), tl.zeros((4,), dtype=tl.uint32)), axis=0)
        halt_b = tl.where(tl.load(halt_ptr).to(tl.float32) > 0.0, 1, 0).to(tl.uint32)

        # Unrolled 4-lane argmax over 9 mem_op classes
        mop_bits = tl.zeros((), dtype=tl.uint32)
        c_offs = tl.arange(0, 16)
        c_valid = c_offs < 9
        for l_i in tl.static_range(0, 4):
            vals = tl.load(mem_op_ptr + l_i * 9 + c_offs, mask=c_valid, other=-1e30).to(tl.float32)
            arg = tl.argmax(vals, axis=0).to(tl.uint32)
            mop_bits = mop_bits | (arg << (12 + l_i * 4))

        ctrl_word = com_mask | (we_mask << 4) | (halt_b << 8) | mop_bits
        tl.store(out_ptr + 9, ctrl_word.to(tl.int32))


class FusedW4Forward(torch.nn.Module):
    """Zero-allocation, fused-IO inference wrapper over frozen `LainVW4Core` weights.

    Does NOT alter any learned parameter; precomputes constant positional/lane embeddings
    and uses Triton kernels for compact i32 input bit-packing and output bit-decoding.
    """

    def __init__(self, model: LainVW4Core, device: torch.device, dtype: torch.dtype) -> None:
        super().__init__()
        self.model = model
        self.device = device
        self.dtype = dtype
        self.d_model = model.config.d_model
        self.loops = model.config.num_loops

        # Allocate static fused-IO device tensors
        self.bit_pos_idx = torch.zeros((N_BIT_TOKENS,), dtype=torch.int32, device=device)
        self.bit_state = torch.zeros((N_BIT_TOKENS,), dtype=torch.int32, device=device)
        self.pc_base_bits = torch.zeros((NUM_BITS,), dtype=torch.int32, device=device)
        self.out_i32 = torch.zeros((10,), dtype=torch.int32, device=device)

        # Precompute constant embeddings (exact outputs of model submodules on static indices)
        with torch.no_grad():
            shifts = model._bit_shifts
            lanes = model._lane_ids
            # inst_pos and inst_lane concatenated tail [128, d_pos + d_lane]
            e_pos = (
                model.inst_pos_norm(model.inst_pos_emb(shifts))
                .view(1, NUM_BITS, -1)
                .expand(WINDOW_WIDTH, -1, -1)
            )
            e_lane = (
                model.inst_lane_norm(model.inst_lane_emb(lanes))
                .view(WINDOW_WIDTH, 1, -1)
                .expand(-1, NUM_BITS, -1)
            )
            self.register_buffer("inst_tail_const", torch.cat([e_pos, e_lane], dim=-1).reshape(N_BIT_TOKENS, -1).to(dtype).contiguous())
            # Full 64-entry normalized inst_bit_pos table (eliminates LayerNorm per window!)
            all_bp = torch.arange(NUM_BITS * 2, device=device, dtype=torch.long)
            self.register_buffer("inst_bitpos_table", model.inst_bit_pos_norm(model.inst_bit_pos_emb(all_bp)).to(dtype).contiguous())
            # Constant w_bits offset (work_bit_pos_emb + work_lane_emb)
            w_pl = (
                model.work_bit_pos_emb(shifts).view(1, NUM_BITS, -1)
                + model.work_lane_emb(lanes).view(WINDOW_WIDTH, 1, -1)
            ).reshape(N_BIT_TOKENS, self.d_model).to(dtype).contiguous()
            self.register_buffer("work_pos_lane_const", w_pl)
            self.register_buffer("pc_pos_const", model.pc_pos_emb(shifts).to(dtype).contiguous())
            self.register_buffer("ctrl_const", model.ctrl_lane_init.reshape(N_CTRL_TOKENS, self.d_model).to(dtype).contiguous())
            self.register_buffer("glob_const", model.global_ctrl_init.reshape(GLOBAL_CTRL_SLOTS, self.d_model).to(dtype).contiguous())
            self.register_buffer("loop_embs_const", model.loop_step_emb(model._loop_ids[: self.loops]).to(dtype).contiguous())
            self.register_buffer("bit_state_table", model.bit_state_emb.weight.to(dtype).contiguous())
            self.register_buffer("pc_bit_table", model.pc_bit_emb.weight.to(dtype).contiguous())

            # Static scratch buffer for inst_mem [1, 128, D]
            self.inst_mem_buf = torch.empty((1, N_BIT_TOKENS, self.d_model), dtype=dtype, device=device)

    def forward_from_i32(self, inp_i32: torch.Tensor) -> torch.Tensor:
        model = self.model
        _pack_inputs_kernel[(1,)](inp_i32, self.bit_pos_idx, self.bit_state, self.pc_base_bits, num_warps=4)

        e_bp = F.embedding(self.bit_pos_idx, self.inst_bitpos_table)
        inst_mem = torch.cat([e_bp, self.inst_tail_const], dim=-1).unsqueeze(0)

        ca_layer = model.sublayers[0].cross_attn
        assert ca_layer is not None
        precomputed_ca_kv = ca_layer.project_kv(inst_mem, inst_mem)

        w_bits = F.embedding(self.bit_state, self.bit_state_table) + self.work_pos_lane_const
        w_pc = F.embedding(self.pc_base_bits, self.pc_bit_table) + self.pc_pos_const
        w0 = torch.cat([w_bits, self.ctrl_const, w_pc, self.glob_const], dim=0).unsqueeze(0)
        w = w0
        w0_reinj = model.reinjection_proj(w0) * model.reinjection_gate.to(w0.dtype)

        for step_idx in range(self.loops):
            if step_idx > 0:
                w = w + w0_reinj
            w = w + self.loop_embs_const[step_idx].view(1, 1, -1)
            for sub_idx, sublayer in enumerate(model.sublayers):
                w, _, _ = sublayer(
                    w,
                    None,
                    precomputed_ca_kv=precomputed_ca_kv if sub_idx == 0 else None,
                    need_weights=False,
                )

        h = model.final_norm(w)
        bit_out = model.bit_head(h[0, :N_BIT_TOKENS, :])  # [128, 2]
        off_c = N_BIT_TOKENS
        c0 = h[0, off_c : off_c + N_CTRL_TOKENS, :].view(WINDOW_WIDTH, CTRL_PER_LANE, self.d_model)[:, 0, :]
        commit_logits = model.commit_head(c0).squeeze(-1)  # [4]
        rd_we_logits = model.rd_we_head(c0).squeeze(-1)  # [4]
        mem_op_logits = model.mem_op_head(c0)  # [4, 9]
        off_p = off_c + N_CTRL_TOKENS
        next_pc_logits = model.next_pc_head(h[0, off_p : off_p + N_PC_TOKENS, :]).squeeze(-1)  # [32]
        off_g = off_p + N_PC_TOKENS
        halt_logit = model.halt_head(h[0, off_g : off_g + 1, :]).squeeze(-1)  # [1]

        _decode_outputs_kernel[(1,)](
            bit_out, commit_logits, rd_we_logits, mem_op_logits, next_pc_logits, halt_logit, self.out_i32, num_warps=4
        )
        return self.out_i32


def _unpack_ctrl_and_i32(np_out_u32: np.ndarray) -> tuple[list[int], list[int], list[bool], list[bool], list[int], int, bool]:
    ctrl = int(np_out_u32[9])
    return (
        [int(np_out_u32[0]), int(np_out_u32[1]), int(np_out_u32[2]), int(np_out_u32[3])],
        [int(np_out_u32[4]), int(np_out_u32[5]), int(np_out_u32[6]), int(np_out_u32[7])],
        [bool((ctrl >> 0) & 1), bool((ctrl >> 1) & 1), bool((ctrl >> 2) & 1), bool((ctrl >> 3) & 1)],
        [bool((ctrl >> 4) & 1), bool((ctrl >> 5) & 1), bool((ctrl >> 6) & 1), bool((ctrl >> 7) & 1)],
        [(ctrl >> 12) & 0xF, (ctrl >> 16) & 0xF, (ctrl >> 20) & 0xF, (ctrl >> 24) & 0xF],
        int(np_out_u32[8]),
        bool((ctrl >> 8) & 1),
    )


def _unpack_i64_list(vals: list[int]) -> tuple[list[int], list[int], list[bool], list[bool], list[int], int, bool]:
    return (
        [int(vals[0]), int(vals[1]), int(vals[2]), int(vals[3])],
        [int(vals[4]), int(vals[5]), int(vals[6]), int(vals[7])],
        [bool(vals[8]), bool(vals[9]), bool(vals[10]), bool(vals[11])],
        [bool(vals[12]), bool(vals[13]), bool(vals[14]), bool(vals[15])],
        [int(vals[16]), int(vals[17]), int(vals[18]), int(vals[19])],
        int(vals[20]),
        bool(vals[21]),
    )


def load_elf_reference_windows(elf_path: str, max_windows: int = 200_000) -> dict[str, Any]:
    """Collect ground-truth window requests & targets once from fast Rust reference SoC."""
    soc = RustWindowSoc()
    soc.load_elf_file(elf_path)
    outcome, trace = soc.run_reference_window(max_windows=max_windows, record_trace=True)
    # Reconstruct pre-window rs1/rs2 by replaying registers from trace? Wait: WindowSnapshot has regs_after!
    # Start with regs = 0 for window 0, then trace[i-1]["regs_after"] for window i!
    n = len(trace)
    pc_base = np.zeros((n,), dtype=np.int64)
    insts = np.zeros((n, 4), dtype=np.int64)
    rs1_vals = np.zeros((n, 4), dtype=np.int64)
    rs2_vals = np.zeros((n, 4), dtype=np.int64)
    alu_out = np.zeros((n, 4), dtype=np.int64)
    mem_wdata = np.zeros((n, 4), dtype=np.int64)
    commit = np.zeros((n, 4), dtype=np.bool_)
    rd_we = np.zeros((n, 4), dtype=np.bool_)
    mem_op = np.zeros((n, 4), dtype=np.int64)
    next_pc = np.zeros((n,), dtype=np.int64)
    halt = np.zeros((n,), dtype=np.bool_)
    alu_out_valid = np.zeros((n, 4), dtype=np.bool_)
    mem_wdata_valid = np.zeros((n, 4), dtype=np.bool_)

    regs_prev = [0] * 32
    for i, snap in enumerate(trace):
        pc_base[i] = int(snap["pc_base"])
        ins = snap["insts"]
        insts[i] = ins
        for w in range(4):
            r1 = (int(ins[w]) >> 15) & 0x1F
            r2 = (int(ins[w]) >> 20) & 0x1F
            rs1_vals[i, w] = 0 if r1 == 0 else int(regs_prev[r1])
            rs2_vals[i, w] = 0 if r2 == 0 else int(regs_prev[r2])
        alu_out[i] = snap["alu_out"]
        mem_wdata[i] = snap["mem_wdata"]
        commit[i] = snap["commit"]
        rd_we[i] = snap["rd_we"]
        mem_op[i] = snap["mem_op"]
        next_pc[i] = int(snap["next_pc"])
        halt[i] = bool(snap["halt"])
        alu_out_valid[i] = snap["alu_out_valid"]
        mem_wdata_valid[i] = snap["mem_wdata_valid"]
        regs_prev = snap["regs_after"]

    return {
        "outcome": outcome,
        "arrays": {
            "pc_base": pc_base,
            "insts": insts,
            "rs1_vals": rs1_vals,
            "rs2_vals": rs2_vals,
            "alu_out": alu_out,
            "mem_wdata": mem_wdata,
            "commit": commit,
            "rd_we": rd_we,
            "mem_op": mem_op,
            "next_pc": next_pc,
            "halt": halt,
            "alu_out_valid": alu_out_valid,
            "mem_wdata_valid": mem_wdata_valid,
        },
    }


@torch.no_grad()
def compute_elf_min_margin(
    model: LainVW4Core,
    device: torch.device,
    ref_arrays: dict[str, np.ndarray],
    amp_dtype: torch.dtype | None,
    *,
    batch_size: int = 128,
    max_eval: int = 8192,
) -> dict[str, Any]:
    """Compute exact min signed margin & mismatch count on ELF trace windows (batched)."""
    n_total = len(ref_arrays["pc_base"])
    if n_total <= max_eval:
        idxs = np.arange(n_total)
        sampled = False
    else:
        # Deterministic uniform stride covering the whole ELF
        idxs = np.linspace(0, n_total - 1, max_eval, dtype=np.int64)
        sampled = True

    amp_ctx = torch.amp.autocast("cuda", dtype=amp_dtype) if amp_dtype is not None else nullcontext()
    min_margin = float("inf")
    worst_idx = -1
    mm_count = 0
    for s in range(0, len(idxs), batch_size):
        sl = idxs[s : s + batch_size]
        b = {k: torch.from_numpy(v[sl]).to(device) for k, v in ref_arrays.items()}
        with amp_ctx:
            out = model(b["pc_base"], b["insts"], b["rs1_vals"], b["rs2_vals"])
        margins = model.compute_per_sample_min_margin(out, b)
        bmin, bpos = margins.min(dim=0)
        bmin_f = float(bmin.item())
        if bmin_f < min_margin:
            min_margin = bmin_f
            worst_idx = int(sl[int(bpos.item())])
        mm_count += int((margins <= 0.0).sum().item())

    return {
        "min_margin": round(min_margin, 4),
        "margin_check_windows": int(len(idxs)),
        "margin_check_sampled": sampled,
        "margin_nonpos_count": mm_count,
        "worst_window_idx": worst_idx,
    }


def make_standard_runner(
    model: LainVW4Core,
    device: torch.device,
    *,
    amp_dtype: torch.dtype | None,
    use_cuda_graph: bool,
    compile_mode: str | None = None,
) -> tuple[Callable, dict[str, Any]]:
    meta: dict[str, Any] = {}
    inp_cpu = torch.zeros((13,), dtype=torch.long)
    inp_dev = torch.zeros((13,), dtype=torch.long, device=device)
    amp_ctx = torch.amp.autocast("cuda", dtype=amp_dtype) if amp_dtype is not None else nullcontext()

    def _run_fwd_packed(fn_model: Any, x: torch.Tensor) -> torch.Tensor:
        with amp_ctx:
            out = fn_model(x[0:1], x[1:5].unsqueeze(0), x[5:9].unsqueeze(0), x[9:13].unsqueeze(0))
        return _pack_w4_pred(model.decode_predictions(out))

    t_setup = time.perf_counter()
    if compile_mode is not None:
        # Compile forward + decode together as a pure function to avoid graph breaks inside LainVW4Output
        def _step_fn(x: torch.Tensor) -> torch.Tensor:
            with amp_ctx:
                out = model(x[0:1], x[1:5].unsqueeze(0), x[5:9].unsqueeze(0), x[9:13].unsqueeze(0))
            return _pack_w4_pred(model.decode_predictions(out))

        compiled_fn = torch.compile(_step_fn, mode=compile_mode)
        # Warmup compilation cleanly
        with torch.no_grad():
            for _ in range(5):
                if hasattr(torch, "compiler") and hasattr(torch.compiler, "cudagraph_mark_step_begin"):
                    torch.compiler.cudagraph_mark_step_begin()
                _ = compiled_fn(inp_dev)
            torch.cuda.synchronize(device)
        meta["compile_warmup_sec"] = round(time.perf_counter() - t_setup, 3)

        def backend(pc_base, insts, rs1_vals, rs2_vals):
            inp_cpu[0] = pc_base
            inp_cpu[1] = insts[0]; inp_cpu[2] = insts[1]; inp_cpu[3] = insts[2]; inp_cpu[4] = insts[3]
            inp_cpu[5] = rs1_vals[0]; inp_cpu[6] = rs1_vals[1]; inp_cpu[7] = rs1_vals[2]; inp_cpu[8] = rs1_vals[3]
            inp_cpu[9] = rs2_vals[0]; inp_cpu[10] = rs2_vals[1]; inp_cpu[11] = rs2_vals[2]; inp_cpu[12] = rs2_vals[3]
            inp_dev.copy_(inp_cpu)
            with torch.no_grad():
                if hasattr(torch, "compiler") and hasattr(torch.compiler, "cudagraph_mark_step_begin"):
                    torch.compiler.cudagraph_mark_step_begin()
                vals = compiled_fn(inp_dev).tolist()
            return _unpack_i64_list(vals)

        return backend, meta

    captured = None
    if use_cuda_graph:
        with torch.cuda.device(device), torch.no_grad():
            s = torch.cuda.Stream(device=device)
            s.wait_stream(torch.cuda.current_stream(device=device))
            with torch.cuda.stream(s):
                for _ in range(5):
                    _ = _run_fwd_packed(model, inp_dev)
            torch.cuda.current_stream(device=device).wait_stream(s)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                out_packed = _run_fwd_packed(model, inp_dev)
            torch.cuda.synchronize(device)
            captured = (graph, out_packed)
        meta["graph_capture_ms"] = round((time.perf_counter() - t_setup) * 1e3, 2)
    else:
        with torch.no_grad():
            for _ in range(5):
                _ = _run_fwd_packed(model, inp_dev)
            torch.cuda.synchronize(device)

    def backend(pc_base, insts, rs1_vals, rs2_vals):
        inp_cpu[0] = pc_base
        inp_cpu[1] = insts[0]; inp_cpu[2] = insts[1]; inp_cpu[3] = insts[2]; inp_cpu[4] = insts[3]
        inp_cpu[5] = rs1_vals[0]; inp_cpu[6] = rs1_vals[1]; inp_cpu[7] = rs1_vals[2]; inp_cpu[8] = rs1_vals[3]
        inp_cpu[9] = rs2_vals[0]; inp_cpu[10] = rs2_vals[1]; inp_cpu[11] = rs2_vals[2]; inp_cpu[12] = rs2_vals[3]
        inp_dev.copy_(inp_cpu)
        with torch.no_grad():
            if captured is not None:
                graph, out_packed = captured
                graph.replay()
                vals = out_packed.tolist()
            else:
                vals = _run_fwd_packed(model, inp_dev).tolist()
        return _unpack_i64_list(vals)

    return backend, meta


def make_zerosync_fused_runner(
    model: LainVW4Core,
    device: torch.device,
    *,
    amp_dtype: torch.dtype | None,
    weight_dtype: torch.dtype,
) -> tuple[Callable, dict[str, Any]]:
    if not HAS_TRITON:
        raise RuntimeError("Triton is not installed")
    meta: dict[str, Any] = {}
    t_setup = time.perf_counter()

    fused = FusedW4Forward(model, device, dtype=weight_dtype)
    inp_pin = torch.zeros((13,), dtype=torch.int32, pin_memory=True)
    inp_pin_u32 = inp_pin.numpy().view(np.uint32)
    inp_dev = torch.zeros((13,), dtype=torch.int32, device=device)

    out_pin = torch.zeros((10,), dtype=torch.int32, pin_memory=True)
    out_pin_u32 = out_pin.numpy().view(np.uint32)

    amp_ctx = torch.amp.autocast("cuda", dtype=amp_dtype) if amp_dtype is not None else nullcontext()
    stream = torch.cuda.Stream(device=device)

    with torch.cuda.device(device), torch.no_grad():
        stream.wait_stream(torch.cuda.current_stream(device=device))
        with torch.cuda.stream(stream):
            for _ in range(5):
                inp_dev.copy_(inp_pin, non_blocking=True)
                with amp_ctx:
                    out_dev = fused.forward_from_i32(inp_dev)
                out_pin.copy_(out_dev, non_blocking=True)
        stream.synchronize()

        # Capture entire compute + D2H copy into ONE CUDA Graph!
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            with amp_ctx:
                out_dev = fused.forward_from_i32(inp_dev)
            out_pin.copy_(out_dev, non_blocking=True)
        stream.synchronize()

    meta["setup_ms"] = round((time.perf_counter() - t_setup) * 1e3, 2)

    # Raw stream handle synchronization avoids PyTorch device-wide sync overhead
    def backend(pc_base, insts, rs1_vals, rs2_vals):
        inp_pin_u32[0] = pc_base
        inp_pin_u32[1] = insts[0]
        inp_pin_u32[2] = insts[1]
        inp_pin_u32[3] = insts[2]
        inp_pin_u32[4] = insts[3]
        inp_pin_u32[5] = rs1_vals[0]
        inp_pin_u32[6] = rs1_vals[1]
        inp_pin_u32[7] = rs1_vals[2]
        inp_pin_u32[8] = rs1_vals[3]
        inp_pin_u32[9] = rs2_vals[0]
        inp_pin_u32[10] = rs2_vals[1]
        inp_pin_u32[11] = rs2_vals[2]
        inp_pin_u32[12] = rs2_vals[3]
        with torch.cuda.stream(stream):
            inp_dev.copy_(inp_pin, non_blocking=True)
            graph.replay()
        stream.synchronize()
        return _unpack_ctrl_and_i32(out_pin_u32)

    return backend, meta


def measure_pure_fwd_latency(
    runner_fn: Callable,
    sample_req: tuple[int, tuple[int, ...], tuple[int, ...], tuple[int, ...]],
    iters: int = 100,
) -> float:
    for _ in range(20):
        _ = runner_fn(*sample_req)
    t0 = time.perf_counter()
    for _ in range(iters):
        _ = runner_fn(*sample_req)
    return (time.perf_counter() - t0) * 1e3 / iters


def run_elf_benchmark(
    backend_fn: Callable,
    elf_path: str,
    max_windows: int,
    *,
    shadow_check: bool = True,
) -> dict[str, Any]:
    soc = RustWindowSoc()
    soc.load_elf_file(elf_path)
    t0 = time.perf_counter()
    outcome, _ = soc.run_window_with_backend(
        backend_fn,
        max_windows=max_windows,
        shadow_check=shadow_check,
        stop_on_mismatch=False,
        record_trace=False,
    )
    elapsed = time.perf_counter() - t0
    wins = int(outcome["windows"])
    insts = int(outcome["retired_insts"])
    halted = bool(outcome["halted"])
    regs = outcome["regs"]
    a0 = regs[10] - (1 << 32) if regs[10] >= (1 << 31) else regs[10]
    return {
        "windows": wins,
        "retired_insts": insts,
        "ipc": round(float(outcome["ipc"]), 3),
        "halted": halted,
        "truncated": (max_windows > 0 and wins >= max_windows and not halted),
        "max_windows_cap": max_windows,
        "a0": int(a0),
        "shadow_mismatches": int(outcome["shadow_mismatches"]),
        "runtime_error": outcome.get("runtime_error"),
        "elapsed_sec": round(elapsed, 4),
        "ms_per_win": round((elapsed * 1e3) / max(wins, 1), 4),
        "win_per_s": round(wins / max(elapsed, 1e-9), 2),
        "inst_per_s": round(insts / max(elapsed, 1e-9), 2),
    }


def parse_lainv_cli_line(line: str) -> dict[str, Any]:
    m_win = re.search(r"windows=(\d+)", line)
    m_inst = re.search(r"(?:insts|cycles)=(\d+)", line)
    m_ipc = re.search(r"ipc=([0-9.]+)", line)
    m_time_old = re.search(r"time=([0-9.]+)s \(([0-9.]+) ms/win, ([0-9.]+) win/s, ([0-9.]+) inst/s\)", line)
    m_time_new = re.search(r"wall_s=([0-9.]+) \(([0-9.]+) ms/win, ([0-9.]+) win/s, ips=([0-9.]+)\)", line)
    m_init = re.search(r"init=([0-9.]+)ms", line)
    m_grid = re.search(r"grid=(\d+)", line)
    m_mm = re.search(r"(?:shadow_)?mismatches=(\d+)", line)
    m_halt = re.search(r"halted=(true|false)", line)
    m_a0 = re.search(r"a0=(-?\d+)", line)
    m_bid = re.search(r"backend_id=(\d+)", line)
    res: dict[str, Any] = {"raw_line": line.strip()}
    if m_win: res["windows"] = int(m_win.group(1))
    if m_inst: res["retired_insts"] = int(m_inst.group(1))
    if m_ipc: res["ipc"] = float(m_ipc.group(1))
    m_time = m_time_new or m_time_old
    if m_time:
        res["elapsed_sec"] = float(m_time.group(1))
        res["ms_per_win"] = float(m_time.group(2))
        res["win_per_s"] = float(m_time.group(3))
        res["inst_per_s"] = float(m_time.group(4))
    if m_init: res["init_ms"] = float(m_init.group(1))
    if m_grid: res["grid_blocks"] = int(m_grid.group(1))
    if m_mm: res["shadow_mismatches"] = int(m_mm.group(1))
    if m_halt: res["halted"] = m_halt.group(1) == "true"
    if m_a0: res["a0"] = int(m_a0.group(1))
    if m_bid: res["backend_id"] = int(m_bid.group(1))
    return res


def run_native_cuda_ab(
    cli_path: str,
    elfs: list[tuple[str, str]],
    fp16_bin: str,
    w8a16_bin: str,
) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for tag, wbin in [("F1_lainv_cli_fp16", fp16_bin), ("F2_lainv_cli_w8a16", w8a16_bin)]:
        if not (Path(cli_path).exists() and Path(wbin).exists()):
            out[tag] = {"error": f"missing {cli_path} or {wbin}"}
            continue
        elf_res: dict[str, Any] = {}
        for name, elf_path in elfs:
            pair = {}
            for sc_label, extra in [("shadow_on", []), ("shadow_off", ["--no-shadow"])]:
                cmd = [cli_path, elf_path, "--cuda-w4", wbin, "--quiet-uart", *extra]
                t0 = time.perf_counter()
                p = subprocess.run(cmd, capture_output=True, text=True)
                wall_s = time.perf_counter() - t0
                lines = [l for l in p.stdout.splitlines() if "[Lain-V Rust+CUDA" in l]
                if not lines:
                    pair[sc_label] = {"error": p.stderr.strip() or p.stdout.strip(), "returncode": p.returncode}
                    continue
                parsed = parse_lainv_cli_line(lines[0])
                parsed["subprocess_wall_sec"] = round(wall_s, 4)
                parsed["returncode"] = p.returncode
                pair[sc_label] = parsed
            if "ms_per_win" in pair.get("shadow_on", {}) and "ms_per_win" in pair.get("shadow_off", {}):
                on_us = pair["shadow_on"]["ms_per_win"] * 1000.0
                off_us = pair["shadow_off"]["ms_per_win"] * 1000.0
                pair["shadow_delta_us_per_win"] = round(on_us - off_us, 2)
                pair["shadow_pct_of_total"] = round(100.0 * (on_us - off_us) / max(on_us, 1e-9), 3)
            elf_res[name] = pair
            on = pair.get("shadow_on", {})
            off = pair.get("shadow_off", {})
            print(
                f"  [{tag}] {name:14s}: ON={on.get('ms_per_win')}ms ({on.get('inst_per_s')} inst/s, mm={on.get('shadow_mismatches')}) | "
                f"OFF={off.get('ms_per_win')}ms ({off.get('inst_per_s')} inst/s) | shadow={pair.get('shadow_delta_us_per_win')}us ({pair.get('shadow_pct_of_total')}%)"
            )
        out[tag] = elf_res
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt", default=DEFAULT_CKPT)
    parser.add_argument("--out", default=DEFAULT_OUT)
    parser.add_argument("--cli", default=DEFAULT_LAINV_CLI)
    parser.add_argument("--cuda-fp16", default=DEFAULT_CUDA_FP16)
    parser.add_argument("--cuda-w8a16", default=DEFAULT_CUDA_W8A16)
    parser.add_argument("--eager-cap", type=int, default=500, help="Max windows for slow eager modes on large ELFs (quicksort always runs full)")
    parser.add_argument("--graph-cap", type=int, default=2000, help="Max windows for PyTorch graph/compile modes on huge ELFs (200000=full; quicksort & p7075_julian always run full)")
    parser.add_argument("--skip-compile", action="store_true")
    parser.add_argument("--skip-native", action="store_true")
    parser.add_argument("--only-native", action="store_true")
    parser.add_argument("--only-elfs", default=None, help="Comma-separated ELF names to run (merges per-ELF into existing --out)")
    parser.add_argument("--only-modes", default=None, help="Comma-separated mode names to run (merges into existing --out if present)")
    parser.add_argument("--native-merge", action="store_true", help="Load existing --out JSON and merge/update native_cuda_modes")
    args = parser.parse_args()

    device = torch.device("cuda")
    out_path = Path(args.out)
    if (args.native_merge or args.only_modes or args.only_elfs) and out_path.exists():
        results = json.loads(out_path.read_text())
    else:
        results: dict[str, Any] = {
            "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "checkpoint": args.ckpt,
            "has_triton": HAS_TRITON,
            "torch_version": torch.__version__,
            "cuda_version": torch.version.cuda,
            "gpu_name": torch.cuda.get_device_name(device),
            "elfs": {},
            "pytorch_modes": {},
            "native_cuda_modes": {},
        }

    # 1. Native CUDA (lainv-cli FP16 & W8A16) across ALL 4 ELFs in FULL, Shadow ON & OFF
    if not args.skip_native:
        print("[ab] Running (F) Native CUDA lainv-cli FP16 & W8A16 (full ELFs, Shadow ON & OFF)...")
        results["native_cuda_modes"] = run_native_cuda_ab(
            args.cli, DEFAULT_ELFS, args.cuda_fp16, args.cuda_w8a16
        )

    if args.only_native:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(results, indent=2))
        print(f"[ab] Updated native_cuda_modes in {out_path}")
        return

    # 2. Load reference ELF traces once for exact min_margin computation
    print("[ab] Loading Rust reference traces for exact min_margin evaluation...")
    elf_refs: dict[str, dict[str, Any]] = {}
    for name, elf_path in DEFAULT_ELFS:
        ref = load_elf_reference_windows(elf_path)
        elf_refs[name] = ref
        oc = ref["outcome"]
        results["elfs"][name] = {
            "path": elf_path,
            "windows": int(oc["windows"]),
            "retired_insts": int(oc["retired_insts"]),
            "ipc": round(float(oc["ipc"]), 3),
            "ref_a0": int(oc["regs"][10] - (1 << 32) if oc["regs"][10] >= (1 << 31) else oc["regs"][10]),
        }
        print(f"  -> {name:14s}: windows={oc['windows']}, insts={oc['retired_insts']}, ipc={oc['ipc']:.2f}")

    # 3. Load frozen models: FP32 master & pure FP16 copy
    print(f"[ab] Loading frozen checkpoint {args.ckpt}...")
    model_fp32 = load_w4_core(args.ckpt, device, use_ema=True)
    model_fp16 = copy.deepcopy(model_fp32).half().eval()

    # Precompute exact min_margin per precision variant (FP32, AMP FP16, pure FP16)
    print("[ab] Computing exact min_margin per precision variant...")
    margins_by_prec: dict[str, dict[str, Any]] = {}
    for prec_name, mdl, amp_dt in [
        ("fp32", model_fp32, None),
        ("fp16_amp", model_fp32, torch.float16),
        ("fp16_pure", model_fp16, None),
    ]:
        m_map = {}
        for name, _ in DEFAULT_ELFS:
            m_map[name] = compute_elf_min_margin(mdl, device, elf_refs[name]["arrays"], amp_dt, max_eval=8192)
            print(
                f"  -> margin [{prec_name:9s}] {name:14s}: min={m_map[name]['min_margin']:+.4f} "
                f"(nonpos={m_map[name]['margin_nonpos_count']}/{m_map[name]['margin_check_windows']})"
            )
        margins_by_prec[prec_name] = m_map
    results["margins_by_precision"] = margins_by_prec

    # Quick sample req for steady-state micro-latency sanity check
    sample_req = (0, (0x00000013, 0x00000013, 0x00000013, 0x00000013), (0, 0, 0, 0), (0, 0, 0, 0))

    # Build switchable PyTorch modes
    mode_specs: list[tuple[str, str, Callable[[], tuple[Callable, dict[str, Any]]], bool]] = [
        (
            "A_eager_fp32",
            "fp32",
            lambda: make_standard_runner(model_fp32, device, amp_dtype=None, use_cuda_graph=False),
            True,
        ),
        (
            "B1_eager_fp16_amp",
            "fp16_amp",
            lambda: make_standard_runner(model_fp32, device, amp_dtype=torch.float16, use_cuda_graph=False),
            True,
        ),
        (
            "B2_eager_fp16_pure",
            "fp16_pure",
            lambda: make_standard_runner(model_fp16, device, amp_dtype=None, use_cuda_graph=False),
            True,
        ),
        (
            "C1_cudagraph_fp32",
            "fp32",
            lambda: make_standard_runner(model_fp32, device, amp_dtype=None, use_cuda_graph=True),
            False,
        ),
        (
            "C2_cudagraph_fp16_amp",
            "fp16_amp",
            lambda: make_standard_runner(model_fp32, device, amp_dtype=torch.float16, use_cuda_graph=True),
            False,
        ),
        (
            "C3_cudagraph_fp16_pure",
            "fp16_pure",
            lambda: make_standard_runner(model_fp16, device, amp_dtype=None, use_cuda_graph=True),
            False,
        ),
        (
            "D1_cg_zerosync_fused_fp32",
            "fp32",
            lambda: make_zerosync_fused_runner(model_fp32, device, amp_dtype=None, weight_dtype=torch.float32),
            False,
        ),
        (
            "D2_cg_zerosync_fused_fp16_amp",
            "fp16_amp",
            lambda: make_zerosync_fused_runner(model_fp32, device, amp_dtype=torch.float16, weight_dtype=torch.float32),
            False,
        ),
        (
            "D3_cg_zerosync_fused_fp16_pure",
            "fp16_pure",
            lambda: make_zerosync_fused_runner(model_fp16, device, amp_dtype=None, weight_dtype=torch.float16),
            False,
        ),
    ]
    if not args.skip_compile:
        mode_specs.extend(
            [
                (
                    "E1_compile_reduce_overhead_fp32",
                    "fp32",
                    lambda: make_standard_runner(
                        model_fp32, device, amp_dtype=None, use_cuda_graph=False, compile_mode="reduce-overhead"
                    ),
                    False,
                ),
                (
                    "E2_compile_reduce_overhead_fp16_amp",
                    "fp16_amp",
                    lambda: make_standard_runner(
                        model_fp32, device, amp_dtype=torch.float16, use_cuda_graph=False, compile_mode="reduce-overhead"
                    ),
                    False,
                ),
                (
                    "E3_compile_reduce_overhead_fp16_pure",
                    "fp16_pure",
                    lambda: make_standard_runner(
                        model_fp16, device, amp_dtype=None, use_cuda_graph=False, compile_mode="reduce-overhead"
                    ),
                    False,
                ),
            ]
        )

    only_set = {x.strip() for x in args.only_modes.split(",") if x.strip()} if args.only_modes else None
    only_elfs = {x.strip() for x in args.only_elfs.split(",") if x.strip()} if args.only_elfs else None
    for mode_name, prec_key, builder, is_eager in mode_specs:
        if only_set is not None and mode_name not in only_set:
            continue
        print(f"\n[ab] Testing {mode_name} ...")
        try:
            runner, setup_meta = builder()
            micro_ms = measure_pure_fwd_latency(runner, sample_req, iters=50 if is_eager else 200)
            print(f"  setup={setup_meta}, micro_ms_per_win={micro_ms:.3f}ms")
        except Exception as exc:
            print(f"  [FAILED setup] {exc}")
            results["pytorch_modes"][mode_name] = {"status": "failed", "error": repr(exc)}
            continue

        existing_mode = results["pytorch_modes"].get(mode_name, {})
        elf_results: dict[str, Any] = dict(existing_mode.get("elfs", {})) if only_elfs is not None else {}
        cap_default = args.eager_cap if is_eager else args.graph_cap
        for name, elf_path in DEFAULT_ELFS:
            if only_elfs is not None and name not in only_elfs:
                continue
            # Always run quicksort (866 windows) in full; also run p7075_julian (4484) in full for non-eager modes.
            # NOTE: RustWindowSoc.run_window_with_backend treats max_windows as a hard upper bound (0 runs 0 windows!).
            cap = 200_000 if (name == "quicksort" or (name == "p7075_julian" and not is_eager)) else cap_default
            try:
                res = run_elf_benchmark(runner, elf_path, max_windows=cap, shadow_check=True)
                res["min_margin_info"] = margins_by_prec[prec_key][name]
                elf_results[name] = res
                trunc_tag = " [CAP]" if res["truncated"] else ""
                print(
                    f"  {name:14s}: {res['ms_per_win']:.3f} ms/win | {res['win_per_s']:.1f} win/s | "
                    f"{res['inst_per_s']:.1f} inst/s | mm={res['shadow_mismatches']} | "
                    f"margin={res['min_margin_info']['min_margin']:+.3f}{trunc_tag}"
                )
            except Exception as exc:
                print(f"  {name:14s}: [ERROR] {exc}")
                elf_results[name] = {"status": "error", "error": repr(exc)}

        results["pytorch_modes"][mode_name] = {
            "status": "ok",
            "precision_key": prec_key,
            "setup": setup_meta,
            "micro_ms_per_win": round(micro_ms, 4),
            "elfs": elf_results,
        }
        # Clean up CUDA caches between compile modes to avoid memory pressure
        torch.cuda.synchronize(device)
        torch.cuda.empty_cache()

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(results, indent=2))
    print(f"\n[ab] Wrote {out_path}")


if __name__ == "__main__":
    main()
