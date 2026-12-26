"""Track 3 Part 1: Comprehensive B=1 Baseline Anatomy, Shadow Overhead, and Batch Scaling Profiler.

Profiles the frozen Lain-V W=4 PyTorch eager FP32 baseline (`LainVW4Core`) on CUDA:
  1. Exact kernel launch count per forward() and per full window step (H2D + fwd + decode + D2H).
  2. Wall-clock vs CUDA Event vs GPU active kernel union time (launch-bound fraction).
  3. GPU kernel time breakdown by functional category:
       - GEMM / Linear (non-FFN: CA Q/K/V/O, SA Q/K/V/O, reinjection, readout heads)
       - Attention (SDPA / QK / AV)
       - FFN (w12 Gate+Up, SiLU*mul, w3 Down)
       - RMSNorm / LayerNorm / RoPE / Elementwise (incl. residuals, loop_step, reinj add/mul)
       - Input prep & Output decode (embeddings, bit packing, decode_predictions, _pack_w4_pred)
  4. H2D and D2H transfer latency (pageable vs pinned, compact vs int64).
  5. Shadow verification overhead (Rust step_rv32i_window + diff vs neural forward)
     for BOTH PyTorch eager AND native CUDA (`lainv-cli` FP16 & W8A16).
  6. Batch size scaling (B = 1, 2, 4, 8, 16, 32) in FP32 and FP16 (eager & CUDA Graph)
     with latency/batch, per-VM win/s & inst/s, aggregate win/s, effective TFLOPS,
     bandwidth utilization, and GPU active duty cycle.

Outputs: research/infer_opt/data/baseline_anatomy.json
"""

from __future__ import annotations

import argparse
from contextlib import nullcontext
import json
from pathlib import Path
import re
import subprocess
import sys
import time
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from torch.profiler import ProfilerActivity, profile, record_function

from lainv.model.core_w4 import (
    CTRL_PER_LANE,
    GLOBAL_CTRL_SLOTS,
    N_BIT_TOKENS,
    N_CTRL_TOKENS,
    N_PC_TOKENS,
    NUM_BITS,
    TOTAL_WORK_SLOTS,
    WINDOW_WIDTH,
    LainVW4Core,
)
from lainv.run_elf_w4 import _pack_w4_pred, load_w4_core
from lainv.soc_w4 import RustWindowSoc, generate_w4_batch, numpy_w4_batch_to_torch

DEFAULT_CKPT = "runs/rv32i_w4_d256_h8_l2_t12_brnofwd4k/soup_80_20_slim.pt"
DEFAULT_ELF = "examples/build/quicksort.elf"
DEFAULT_OUT = "research/infer_opt/data/baseline_anatomy.json"
DEFAULT_CUDA_FP16 = "runs/exported_fast/lainv_w4_fp16.bin"
DEFAULT_CUDA_W8A16 = "runs/exported_fast/lainv_w4_w8a16.bin"
DEFAULT_LAINV_CLI = "target/release/lainv-cli"


def gpu_peak_specs(device: torch.device) -> dict[str, Any]:
    props = torch.cuda.get_device_properties(device)
    # RTX 2060 SUPER theoretical specs (sm_75, 256-bit GDDR6 @ 14 Gbps, 34 SMs)
    peak_mem_bw_gbs = 448.0
    # Compute boost clock from nvidia-smi if available
    sm_mhz = None
    mem_mhz = None
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=name,clocks.max.sm,clocks.max.mem,memory.total",
                "--format=csv,noheader,nounits",
            ],
            text=True,
        ).strip()
        parts = [p.strip() for p in out.split(",")]
        sm_mhz = float(parts[1])
        mem_mhz = float(parts[2])
    except Exception:
        pass
    # TU106 RTX 2060 SUPER: 2176 CUDA cores, 272 Turing Tensor Cores (1st/2nd gen FP16 HMMA)
    # Theoretical FP32: 2176 * 2 * 1.65 GHz = 7.18 TFLOPS (at boost); at max clock reported:
    eff_clock_ghz = (sm_mhz / 1000.0) if sm_mhz else 1.65
    # Using standard advertised boost 1.65 GHz for RTX 2060 SUPER reference plus actual max
    peak_fp32_tflops_boost = 7.18
    peak_fp16_tensor_tflops_boost = 57.4
    return {
        "device_name": props.name,
        "compute_capability": f"{props.major}.{props.minor}",
        "multi_processor_count": props.multi_processor_count,
        "total_memory_mib": round(props.total_memory / (1024 * 1024), 1),
        "l2_cache_bytes": getattr(props, "L2_cache_size", None),
        "max_sm_clock_mhz": sm_mhz,
        "max_mem_clock_mhz": mem_mhz,
        "peak_mem_bw_gbs": peak_mem_bw_gbs,
        "peak_fp32_tflops_ref": peak_fp32_tflops_boost,
        "peak_fp16_tensor_tflops_ref": peak_fp16_tensor_tflops_boost,
        "peak_fp32_tflops_at_max_clk": round(2176 * 2 * eff_clock_ghz / 1000.0, 2),
        "torch_version": torch.__version__,
        "cuda_version": torch.version.cuda,
    }


def compute_analytical_flops_and_bytes(model: LainVW4Core, dtype_bytes: int) -> dict[str, Any]:
    """Compute exact per-window FLOPs (2*M*N*K) and weight memory traffic for LainVW4Core."""
    cfg = model.config
    d = cfg.d_model
    h = cfg.n_heads
    dh = d // h
    d_ff = cfg.d_ff
    s_w = TOTAL_WORK_SLOTS  # 172
    s_i = N_BIT_TOKENS  # 128
    loops = cfg.num_loops  # 12

    # Hoisted GEMMs
    gemm_ca_kv = 2 * (2 * s_i * d * d)
    gemm_reinj = 2 * s_w * d * d

    # Per loop: Sublayer 0 (CA + SA + FFN) + Sublayer 1 (SA + FFN)
    gemm_ca_qo = 2 * (2 * s_w * d * d)
    attn_ca = 2 * (2 * h * s_w * s_i * dh)  # QK^T + AV
    gemm_sa_qkvo = 4 * (2 * s_w * d * d)
    attn_sa = 2 * (2 * h * s_w * s_w * dh)  # QK^T + AV
    ffn_w12 = 2 * s_w * d * (2 * d_ff)
    ffn_w3 = 2 * s_w * d_ff * d

    sub0_flops = gemm_ca_qo + attn_ca + gemm_sa_qkvo + attn_sa + ffn_w12 + ffn_w3
    sub1_flops = gemm_sa_qkvo + attn_sa + ffn_w12 + ffn_w3
    loop_flops = loops * (sub0_flops + sub1_flops)

    # Readout heads (including training-only fwd heads executed in forward())
    heads_flops = (
        2 * N_BIT_TOKENS * d * 2
        + 2 * WINDOW_WIDTH * d * (1 + 1 + 9 + WINDOW_WIDTH + WINDOW_WIDTH)
        + 2 * N_PC_TOKENS * d * 1
        + 2 * 1 * d * 1
    )

    total_flops_per_win = gemm_ca_kv + gemm_reinj + loop_flops + heads_flops

    # Weight traffic: unique params vs recurrently read per forward invocation
    unique_params = sum(p.numel() for p in model.parameters())
    # Recurrently accessed linear weights inside the T=12 loop (2 sublayers share same weights across T loops)
    sub0_w_elems = (
        2 * d * d  # CA Q, O
        + 4 * d * d  # SA Q, K, V, O
        + d * (2 * d_ff) + d_ff * d  # FFN w12, w3
    )
    sub1_w_elems = (
        4 * d * d  # SA Q, K, V, O
        + d * (2 * d_ff) + d_ff * d  # FFN w12, w3
    )
    hoisted_w_elems = 3 * d * d  # CA K, V + reinj
    heads_w_elems = d * (2 + 1 + 1 + 9 + WINDOW_WIDTH + WINDOW_WIDTH + 1 + 1)
    emb_w_elems = sum(
        m.weight.numel()
        for m in [
            model.inst_bit_pos_emb,
            model.inst_pos_emb,
            model.inst_lane_emb,
            model.bit_state_emb,
            model.work_bit_pos_emb,
            model.work_lane_emb,
            model.pc_bit_emb,
            model.pc_pos_emb,
            model.loop_step_emb,
        ]
    )
    recurrent_w_elems = hoisted_w_elems + loops * (sub0_w_elems + sub1_w_elems) + heads_w_elems + emb_w_elems
    # Unique resident working set (what must fit in L2/SRAM across loops)
    body_unique_w_elems = sub0_w_elems + sub1_w_elems

    return {
        "dtype_bytes": dtype_bytes,
        "total_flops_per_win": total_flops_per_win,
        "breakdown_flops_per_win": {
            "non_ffn_gemm": gemm_ca_kv + gemm_reinj + loops * (gemm_ca_qo + 2 * gemm_sa_qkvo) + heads_flops,
            "attention_qk_av": loops * (attn_ca + 2 * attn_sa),
            "ffn_gemm": loops * 2 * (ffn_w12 + ffn_w3),
        },
        "unique_params": unique_params,
        "unique_weight_bytes": unique_params * dtype_bytes,
        "recurrent_body_unique_bytes": body_unique_w_elems * dtype_bytes,
        "recurrent_total_weight_read_bytes": recurrent_w_elems * dtype_bytes,
        "arithmetic_intensity_unique_flops_per_byte": round(
            total_flops_per_win / (unique_params * dtype_bytes), 2
        ),
        "arithmetic_intensity_recurrent_flops_per_byte": round(
            total_flops_per_win / (recurrent_w_elems * dtype_bytes), 2
        ),
    }


def merge_intervals(intervals: list[tuple[float, float]]) -> float:
    """Return total duration of the union of [start, end] intervals (in us)."""
    if not intervals:
        return 0.0
    sorted_iv = sorted(intervals, key=lambda x: x[0])
    cur_s, cur_e = sorted_iv[0]
    total = 0.0
    for s, e in sorted_iv[1:]:
        if s <= cur_e:
            if e > cur_e:
                cur_e = e
        else:
            total += cur_e - cur_s
            cur_s, cur_e = s, e
    total += cur_e - cur_s
    return total


def classify_cuda_kernel(name: str) -> str:
    """Classify a raw CUDA kernel name into a kernel-type bucket."""
    nl = name.lower()
    if any(k in nl for k in ("fmha", "flash", "efficient_attention", "sdp", "attention", "cutlass_f", "mem_efficient")):
        return "attention_sdpa"
    if any(k in nl for k in ("gemm", "sgemm", "hgemm", "ampere", "turing", "mma", "cublas", "cutlass", "splitk", "nvjet", "wmma", "dot_")):
        return "gemm"
    if any(k in nl for k in ("layer_norm", "layernorm", "rms", "vectorized_layer_norm", "norm")):
        return "norm"
    if any(k in nl for k in ("softmax",)):
        return "softmax"
    if any(k in nl for k in ("indexselect", "embedding", "gather", "cat", "copy", "memcpy", "fill", "arange", "slice", "transpose", "permute", "contiguous")):
        return "memory_layout"
    if any(k in nl for k in ("silu", "mul", "add", "elementwise", "binary", "unary", "pow", "rsqrt", "exp", "clamp", "compare", "gt", "bitwise", "shift", "reduce", "sum", "argmax")):
        return "elementwise_reduce"
    return "other"


def extract_cuda_events_from_trace(trace_path: Path) -> list[dict[str, Any]]:
    data = json.loads(trace_path.read_text())
    events = data.get("traceEvents", [])
    kernels = []
    for ev in events:
        if ev.get("ph") != "X":
            continue
        cat = str(ev.get("cat", "")).lower()
        if cat in ("kernel", "gpu_memcpy", "gpu_memset"):
            ts = float(ev.get("ts", 0.0))
            dur = float(ev.get("dur", 0.0))
            kernels.append(
                {
                    "name": ev.get("name", ""),
                    "cat": cat,
                    "ts": ts,
                    "dur": dur,
                    "end": ts + dur,
                    "tid": ev.get("tid"),
                    "correlation": ev.get("args", {}).get("correlation"),
                    "external_id": ev.get("args", {}).get("External id"),
                }
            )
    kernels.sort(key=lambda x: x["ts"])
    return kernels


def extract_cpu_annotations_from_trace(trace_path: Path) -> list[dict[str, Any]]:
    data = json.loads(trace_path.read_text())
    events = data.get("traceEvents", [])
    # Map correlation / external_id from cuda_runtime launch events to GPU kernels
    annots = []
    for ev in events:
        if ev.get("ph") != "X":
            continue
        name = ev.get("name", "")
        if name.startswith("CAT::"):
            ts = float(ev.get("ts", 0.0))
            dur = float(ev.get("dur", 0.0))
            annots.append({"name": name[5:], "ts": ts, "end": ts + dur, "dur": dur})
    annots.sort(key=lambda x: x["ts"])
    return annots


def attribute_kernels_to_categories(trace_path: Path) -> dict[str, Any]:
    """Use Chrome trace CPU runtime launch correlation IDs to attribute every GPU kernel to its CAT:: scope."""
    data = json.loads(trace_path.read_text())
    events = data.get("traceEvents", [])

    # Collect CAT:: spans on CPU threads
    cat_spans: list[tuple[int, float, float, str]] = []  # (tid, ts, end, cat_name)
    launches: list[tuple[int, float, int]] = []  # (tid, ts, correlation)
    gpu_kernels: dict[int, dict[str, Any]] = {}
    gpu_memcpy: list[dict[str, Any]] = []

    for ev in events:
        if ev.get("ph") != "X":
            continue
        cat = str(ev.get("cat", "")).lower()
        name = str(ev.get("name", ""))
        ts = float(ev.get("ts", 0.0))
        dur = float(ev.get("dur", 0.0))
        tid = ev.get("tid")
        args = ev.get("args", {})
        if cat == "user_annotation" and name.startswith("CAT::"):
            cat_spans.append((tid, ts, ts + dur, name[5:]))
        elif cat == "cuda_runtime" and "correlation" in args:
            if "launch" in name.lower() or "memcpy" in name.lower() or "memset" in name.lower():
                launches.append((tid, ts, int(args["correlation"])))
        elif cat == "kernel":
            corr = args.get("correlation")
            if corr is not None:
                gpu_kernels[int(corr)] = {"name": name, "ts": ts, "dur": dur, "end": ts + dur}
        elif cat in ("gpu_memcpy", "gpu_memset"):
            gpu_memcpy.append({"name": name, "cat": cat, "ts": ts, "dur": dur, "end": ts + dur, "corr": args.get("correlation")})

    # For each launch, pick the innermost enclosing CAT:: span on the same tid
    cat_by_corr: dict[int, str] = {}
    for l_tid, l_ts, corr in launches:
        best_span = None
        best_len = float("inf")
        for s_tid, s_ts, s_end, s_name in cat_spans:
            if s_tid == l_tid and s_ts <= l_ts <= s_end:
                span_len = s_end - s_ts
                if span_len < best_len:
                    best_len = span_len
                    best_span = s_name
        if best_span is not None:
            cat_by_corr[corr] = best_span

    by_subcat: dict[str, dict[str, Any]] = {}
    unattributed = {"count": 0, "dur_us": 0.0, "names": {}}
    for corr, k in gpu_kernels.items():
        subcat = cat_by_corr.get(corr)
        if subcat is None:
            unattributed["count"] += 1
            unattributed["dur_us"] += k["dur"]
            unattributed["names"][k["name"]] = unattributed["names"].get(k["name"], 0) + 1
            continue
        entry = by_subcat.setdefault(subcat, {"count": 0, "dur_us": 0.0, "intervals": []})
        entry["count"] += 1
        entry["dur_us"] += k["dur"]
        entry["intervals"].append((k["ts"], k["end"]))

    for k, v in by_subcat.items():
        v["union_us"] = merge_intervals(v.pop("intervals"))

    return {
        "by_subcat": by_subcat,
        "unattributed": unattributed,
        "total_kernels": len(gpu_kernels),
        "total_memcpy": len(gpu_memcpy),
    }


def make_annotated_forward(
    model: LainVW4Core,
    pc_base: torch.Tensor,
    insts: torch.Tensor,
    rs1_vals: torch.Tensor,
    rs2_vals: torch.Tensor,
    *,
    include_decode: bool = True,
) -> torch.Tensor:
    """Identical computation to LainVW4Core.forward() + decode, wrapped in fine-grained CAT:: annotations."""
    bsz = pc_base.shape[0]
    shifts = model._bit_shifts
    lanes = model._lane_ids
    loops = model.config.num_loops

    with record_function("CAT::input_prep"):
        bits = ((insts.unsqueeze(-1) >> shifts) & 1).long()
        bit_pos_idx = shifts.view(1, 1, NUM_BITS) * 2 + bits
        e_bitpos = model.inst_bit_pos_norm(model.inst_bit_pos_emb(bit_pos_idx))
        e_pos = (
            model.inst_pos_norm(model.inst_pos_emb(shifts))
            .view(1, 1, NUM_BITS, -1)
            .expand(bsz, WINDOW_WIDTH, -1, -1)
        )
        e_lane = (
            model.inst_lane_norm(model.inst_lane_emb(lanes))
            .view(1, WINDOW_WIDTH, 1, -1)
            .expand(bsz, -1, NUM_BITS, -1)
        )
        inst_mem = torch.cat([e_bitpos, e_pos, e_lane], dim=-1).reshape(
            bsz, N_BIT_TOKENS, model.config.d_model
        )

    ca_layer = model.sublayers[0].cross_attn
    assert ca_layer is not None
    with record_function("CAT::gemm_linear"):
        k_ca = ca_layer.k_proj(inst_mem).view(bsz, N_BIT_TOKENS, ca_layer.n_heads, ca_layer.head_dim).transpose(1, 2)
        v_ca = ca_layer.v_proj(inst_mem).view(bsz, N_BIT_TOKENS, ca_layer.n_heads, ca_layer.head_dim).transpose(1, 2)
    with record_function("CAT::norm_rope_elem"):
        if ca_layer.k_norm is not None:
            k_ca = ca_layer.k_norm(k_ca)
    precomputed_ca_kv = (k_ca, v_ca)

    with record_function("CAT::input_prep"):
        pc_lanes = (pc_base.unsqueeze(-1) + model._lane_pc_offs.unsqueeze(0)) & 0xFFFFFFFF
        pc_bits = ((pc_lanes.unsqueeze(-1) >> shifts) & 1).long()
        r1_bits = ((rs1_vals.unsqueeze(-1) >> shifts) & 1).long()
        r2_bits = ((rs2_vals.unsqueeze(-1) >> shifts) & 1).long()
        bit_state = pc_bits | (r1_bits << 1) | (r2_bits << 2)
        w_bits = (
            model.bit_state_emb(bit_state)
            + model.work_bit_pos_emb(shifts).view(1, 1, NUM_BITS, -1)
            + model.work_lane_emb(lanes).view(1, WINDOW_WIDTH, 1, -1)
        ).reshape(bsz, N_BIT_TOKENS, model.config.d_model)
        w_ctrl = model.ctrl_lane_init.expand(bsz, -1, -1, -1).reshape(
            bsz, N_CTRL_TOKENS, model.config.d_model
        )
        pc_base_bits = (pc_base.unsqueeze(-1) >> shifts) & 1
        w_pc = model.pc_bit_emb(pc_base_bits) + model.pc_pos_emb(shifts).unsqueeze(0)
        w_glob = model.global_ctrl_init.expand(bsz, -1, -1)
        w0 = torch.cat([w_bits, w_ctrl, w_pc, w_glob], dim=1)
        w = w0
        loop_embs = model.loop_step_emb(model._loop_ids[:loops])

    with record_function("CAT::gemm_linear"):
        reinj_p = model.reinjection_proj(w0)
    with record_function("CAT::norm_rope_elem"):
        w0_reinj = reinj_p * model.reinjection_gate

    for step_idx in range(loops):
        with record_function("CAT::norm_rope_elem"):
            if step_idx > 0:
                w = w + w0_reinj
            w = w + loop_embs[step_idx].view(1, 1, -1)

        for sublayer in model.sublayers:
            if sublayer.cross_attn is not None and sublayer.norm_ca is not None:
                attn = sublayer.cross_attn
                with record_function("CAT::norm_rope_elem"):
                    h_ca = sublayer.norm_ca(w)
                with record_function("CAT::gemm_linear"):
                    q = attn.q_proj(h_ca).view(bsz, TOTAL_WORK_SLOTS, attn.n_heads, attn.head_dim).transpose(1, 2)
                with record_function("CAT::norm_rope_elem"):
                    if attn.q_norm is not None and attn.log_head_scale is not None:
                        q = attn.q_norm(q)
                        q = q * attn.log_head_scale.clamp(-2.0, 2.0794415416798357).exp().to(q.dtype)
                with record_function("CAT::attention"):
                    ctx = F.scaled_dot_product_attention(q, precomputed_ca_kv[0], precomputed_ca_kv[1], dropout_p=0.0, is_causal=False)
                    ctx_out = ctx.transpose(1, 2).contiguous().view(bsz, TOTAL_WORK_SLOTS, attn.d_model)
                with record_function("CAT::gemm_linear"):
                    ca_out = attn.out_proj(ctx_out)
                with record_function("CAT::norm_rope_elem"):
                    w = w + ca_out

            attn = sublayer.self_attn
            with record_function("CAT::norm_rope_elem"):
                h_sa = sublayer.norm_sa(w)
            with record_function("CAT::gemm_linear"):
                q = attn.q_proj(h_sa).view(bsz, TOTAL_WORK_SLOTS, attn.n_heads, attn.head_dim).transpose(1, 2)
                k = attn.k_proj(h_sa).view(bsz, TOTAL_WORK_SLOTS, attn.n_heads, attn.head_dim).transpose(1, 2)
                v = attn.v_proj(h_sa).view(bsz, TOTAL_WORK_SLOTS, attn.n_heads, attn.head_dim).transpose(1, 2)
            with record_function("CAT::norm_rope_elem"):
                if attn.q_norm is not None and attn.log_head_scale is not None:
                    q = attn.q_norm(q)
                    q = q * attn.log_head_scale.clamp(-2.0, 2.0794415416798357).exp().to(q.dtype)
                if attn.k_norm is not None:
                    k = attn.k_norm(k)
                if attn.rope_2d is not None:
                    q = attn.rope_2d(q)
                    k = attn.rope_2d(k)
            with record_function("CAT::attention"):
                ctx = F.scaled_dot_product_attention(q, k, v, dropout_p=0.0, is_causal=False)
                ctx_out = ctx.transpose(1, 2).contiguous().view(bsz, TOTAL_WORK_SLOTS, attn.d_model)
            with record_function("CAT::gemm_linear"):
                sa_out = attn.out_proj(ctx_out)
            with record_function("CAT::norm_rope_elem"):
                w = w + sa_out
                h_ffn = sublayer.norm_ffn(w)

            with record_function("CAT::ffn_w12"):
                x12 = sublayer.ffn.w12(h_ffn)
            with record_function("CAT::ffn_silu_mul"):
                x1, x2 = x12.chunk(2, dim=-1)
                h_mid = F.silu(x1) * x2
            with record_function("CAT::ffn_w3"):
                ffn_out = sublayer.ffn.w3(h_mid)
            with record_function("CAT::norm_rope_elem"):
                w = w + ffn_out

    with record_function("CAT::norm_rope_elem"):
        h = model.final_norm(w)
    with record_function("CAT::gemm_linear"):
        h_bits = h[:, :N_BIT_TOKENS, :].view(bsz, WINDOW_WIDTH, NUM_BITS, model.config.d_model)
        bit_out = model.bit_head(h_bits)
        off_c = N_BIT_TOKENS
        h_ctrl = h[:, off_c : off_c + N_CTRL_TOKENS, :].view(bsz, WINDOW_WIDTH, CTRL_PER_LANE, model.config.d_model)
        c0 = h_ctrl[:, :, 0, :]
        c1 = h_ctrl[:, :, 1, :]
        commit_logits = model.commit_head(c0).squeeze(-1)
        rd_we_logits = model.rd_we_head(c0).squeeze(-1)
        mem_op_logits = model.mem_op_head(c0)
        _ = model.fwd_rs1_head(c1)
        _ = model.fwd_rs2_head(c1)
        off_p = off_c + N_CTRL_TOKENS
        next_pc_logits = model.next_pc_head(h[:, off_p : off_p + N_PC_TOKENS, :]).squeeze(-1)
        off_g = off_p + N_PC_TOKENS
        halt_logit = model.halt_head(h[:, off_g, :]).squeeze(-1)

    if not include_decode:
        return bit_out

    with record_function("CAT::output_decode"):
        alu_out = ((bit_out[..., 0] > 0).long() << shifts).sum(dim=-1)
        mem_wdata = ((bit_out[..., 1] > 0).long() << shifts).sum(dim=-1)
        next_pc = ((next_pc_logits > 0).long() << shifts).sum(dim=-1)
        commit = commit_logits > 0
        rd_we = rd_we_logits > 0
        mem_op = mem_op_logits.argmax(dim=-1)
        halt = halt_logit > 0
        packed = torch.cat(
            [
                alu_out[0],
                mem_wdata[0],
                commit[0].long(),
                rd_we[0].long(),
                mem_op[0],
                next_pc[0:1],
                halt[0:1].long(),
            ],
            dim=0,
        )
    return packed


def profile_b1_anatomy(
    model: LainVW4Core,
    device: torch.device,
    sample_batch: dict[str, torch.Tensor],
    scratch_dir: Path,
) -> dict[str, Any]:
    scratch_dir.mkdir(parents=True, exist_ok=True)
    pc_b1 = sample_batch["pc_base"][0:1].contiguous()
    insts_b1 = sample_batch["insts"][0:1].contiguous()
    rs1_b1 = sample_batch["rs1_vals"][0:1].contiguous()
    rs2_b1 = sample_batch["rs2_vals"][0:1].contiguous()

    # Exact input tensor mimicking run_elf_w4.py
    inp_cpu_i64 = torch.zeros((13,), dtype=torch.long)
    inp_cpu_i64[0] = int(pc_b1[0].item())
    inp_cpu_i64[1:5] = insts_b1[0].cpu()
    inp_cpu_i64[5:9] = rs1_b1[0].cpu()
    inp_cpu_i64[9:13] = rs2_b1[0].cpu()
    inp_dev_i64 = inp_cpu_i64.to(device)

    # Warmup
    with torch.no_grad():
        for _ in range(30):
            out = model(pc_b1, insts_b1, rs1_b1, rs2_b1)
            _ = _pack_w4_pred(model.decode_predictions(out))
    torch.cuda.synchronize(device)

    # 1. Uninstrumented torch.profiler pass: forward() only (N=20 iters)
    n_prof = 20
    fwd_trace_path = scratch_dir / "trace_b1_fwd.json"
    with torch.no_grad():
        with profile(
            activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA],
            record_shapes=False,
        ) as prof:
            t0 = time.perf_counter()
            for _ in range(n_prof):
                _ = model(pc_b1, insts_b1, rs1_b1, rs2_b1)
            torch.cuda.synchronize(device)
            fwd_wall_us = (time.perf_counter() - t0) * 1e6 / n_prof
    prof.export_chrome_trace(str(fwd_trace_path))
    fwd_kernels = extract_cuda_events_from_trace(fwd_trace_path)
    fwd_only_k = [k for k in fwd_kernels if k["cat"] == "kernel"]
    fwd_sum_us = sum(k["dur"] for k in fwd_only_k) / n_prof
    fwd_union_us = merge_intervals([(k["ts"], k["end"]) for k in fwd_only_k]) / n_prof
    fwd_k_count = len(fwd_only_k) / n_prof

    # Kernel-type breakdown on uninstrumented forward()
    ktype_buckets: dict[str, dict[str, float]] = {}
    for k in fwd_only_k:
        bt = classify_cuda_kernel(k["name"])
        d = ktype_buckets.setdefault(bt, {"count": 0.0, "dur_us": 0.0})
        d["count"] += 1.0 / n_prof
        d["dur_us"] += k["dur"] / n_prof

    # 2. Uninstrumented full step (H2D + forward + decode + pack + D2H .tolist())
    full_trace_path = scratch_dir / "trace_b1_fullstep.json"
    with torch.no_grad():
        with profile(
            activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA],
            record_shapes=False,
        ) as prof_full:
            t0 = time.perf_counter()
            for _ in range(n_prof):
                inp_dev_i64.copy_(inp_cpu_i64)
                out = model(
                    inp_dev_i64[0:1],
                    inp_dev_i64[1:5].unsqueeze(0),
                    inp_dev_i64[5:9].unsqueeze(0),
                    inp_dev_i64[9:13].unsqueeze(0),
                )
                packed = _pack_w4_pred(model.decode_predictions(out))
                _ = packed.tolist()
            torch.cuda.synchronize(device)
            full_wall_us = (time.perf_counter() - t0) * 1e6 / n_prof
    prof_full.export_chrome_trace(str(full_trace_path))
    full_events = extract_cuda_events_from_trace(full_trace_path)
    full_k = [k for k in full_events if k["cat"] == "kernel"]
    full_memcpy = [k for k in full_events if k["cat"] == "gpu_memcpy"]
    full_sum_us = sum(k["dur"] for k in full_k) / n_prof
    full_union_us = merge_intervals([(k["ts"], k["end"]) for k in full_k]) / n_prof
    full_memcpy_us = sum(k["dur"] for k in full_memcpy) / n_prof
    h2d_events = [k for k in full_memcpy if "htod" in k["name"].lower() or "h2d" in k["name"].lower()]
    d2h_events = [k for k in full_memcpy if "dtoh" in k["name"].lower() or "d2h" in k["name"].lower()]

    # 3. Clean steady-state wall-clock & CUDA Event timing WITHOUT profiler overhead (200 iters)
    n_timing = 200
    ev_s = torch.cuda.Event(enable_timing=True)
    ev_e = torch.cuda.Event(enable_timing=True)
    with torch.no_grad():
        for _ in range(30):
            _ = model(pc_b1, insts_b1, rs1_b1, rs2_b1)
        torch.cuda.synchronize(device)
        t0 = time.perf_counter()
        ev_s.record()
        for _ in range(n_timing):
            _ = model(pc_b1, insts_b1, rs1_b1, rs2_b1)
        ev_e.record()
        torch.cuda.synchronize(device)
        clean_fwd_wall_us = (time.perf_counter() - t0) * 1e6 / n_timing
        clean_fwd_event_us = ev_s.elapsed_time(ev_e) * 1e3 / n_timing

        # Per-window synchronous step (like run_elf_w4.py)
        for _ in range(30):
            inp_dev_i64.copy_(inp_cpu_i64)
            out = model(
                inp_dev_i64[0:1],
                inp_dev_i64[1:5].unsqueeze(0),
                inp_dev_i64[5:9].unsqueeze(0),
                inp_dev_i64[9:13].unsqueeze(0),
            )
            _ = _pack_w4_pred(model.decode_predictions(out)).tolist()
        torch.cuda.synchronize(device)
        per_win_samples_us = []
        for _ in range(n_timing):
            ts = time.perf_counter()
            inp_dev_i64.copy_(inp_cpu_i64)
            out = model(
                inp_dev_i64[0:1],
                inp_dev_i64[1:5].unsqueeze(0),
                inp_dev_i64[5:9].unsqueeze(0),
                inp_dev_i64[9:13].unsqueeze(0),
            )
            _ = _pack_w4_pred(model.decode_predictions(out)).tolist()
            per_win_samples_us.append((time.perf_counter() - ts) * 1e6)
        clean_full_wall_us = float(np.median(per_win_samples_us))
        clean_full_mean_us = float(np.mean(per_win_samples_us))
        clean_full_p95_us = float(np.percentile(per_win_samples_us, 95))

        # Decode-only GPU kernel count & time
        out_sample = model(pc_b1, insts_b1, rs1_b1, rs2_b1)
        torch.cuda.synchronize(device)
        dec_trace_path = scratch_dir / "trace_b1_decode.json"
        with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof_dec:
            for _ in range(n_prof):
                _ = _pack_w4_pred(model.decode_predictions(out_sample))
            torch.cuda.synchronize(device)
        prof_dec.export_chrome_trace(str(dec_trace_path))
        dec_k = [k for k in extract_cuda_events_from_trace(dec_trace_path) if k["cat"] == "kernel"]
        decode_k_count = len(dec_k) / n_prof
        decode_gpu_us = sum(k["dur"] for k in dec_k) / n_prof

    # 4. Annotated category breakdown pass (N=10 iters, clean correlation mapping)
    n_ann = 10
    ann_trace_path = scratch_dir / "trace_b1_annotated.json"
    with torch.no_grad():
        for _ in range(5):
            _ = make_annotated_forward(model, pc_b1, insts_b1, rs1_b1, rs2_b1, include_decode=True)
        torch.cuda.synchronize(device)
        with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof_ann:
            for _ in range(n_ann):
                _ = make_annotated_forward(model, pc_b1, insts_b1, rs1_b1, rs2_b1, include_decode=True)
            torch.cuda.synchronize(device)
    prof_ann.export_chrome_trace(str(ann_trace_path))
    ann_res = attribute_kernels_to_categories(ann_trace_path)
    sub_norm = {}
    for k, v in ann_res["by_subcat"].items():
        sub_norm[k] = {
            "kernels_per_win": round(v["count"] / n_ann, 2),
            "gpu_sum_us_per_win": round(v["dur_us"] / n_ann, 2),
            "gpu_union_us_per_win": round(v["union_us"] / n_ann, 2),
        }

    # Combine FFN sub-buckets into headline 5 categories requested
    def _get(name: str, field: str) -> float:
        return float(sub_norm.get(name, {}).get(field, 0.0))

    ffn_sum = _get("ffn_w12", "gpu_sum_us_per_win") + _get("ffn_silu_mul", "gpu_sum_us_per_win") + _get("ffn_w3", "gpu_sum_us_per_win")
    ffn_cnt = _get("ffn_w12", "kernels_per_win") + _get("ffn_silu_mul", "kernels_per_win") + _get("ffn_w3", "kernels_per_win")
    io_sum = _get("input_prep", "gpu_sum_us_per_win") + _get("output_decode", "gpu_sum_us_per_win")
    io_cnt = _get("input_prep", "kernels_per_win") + _get("output_decode", "kernels_per_win")
    headline_cats = {
        "gemm_linear_non_ffn": {
            "kernels_per_win": _get("gemm_linear", "kernels_per_win"),
            "gpu_sum_us_per_win": round(_get("gemm_linear", "gpu_sum_us_per_win"), 2),
        },
        "attention_sdpa": {
            "kernels_per_win": _get("attention", "kernels_per_win"),
            "gpu_sum_us_per_win": round(_get("attention", "gpu_sum_us_per_win"), 2),
        },
        "ffn_total": {
            "kernels_per_win": round(ffn_cnt, 2),
            "gpu_sum_us_per_win": round(ffn_sum, 2),
            "sub": {
                "w12_gate_up": sub_norm.get("ffn_w12", {}),
                "silu_mul": sub_norm.get("ffn_silu_mul", {}),
                "w3_down": sub_norm.get("ffn_w3", {}),
            },
        },
        "norm_rope_elementwise": {
            "kernels_per_win": _get("norm_rope_elem", "kernels_per_win"),
            "gpu_sum_us_per_win": round(_get("norm_rope_elem", "gpu_sum_us_per_win"), 2),
        },
        "input_prep_and_output_decode": {
            "kernels_per_win": round(io_cnt, 2),
            "gpu_sum_us_per_win": round(io_sum, 2),
            "sub": {
                "input_prep": sub_norm.get("input_prep", {}),
                "output_decode": sub_norm.get("output_decode", {}),
            },
        },
    }
    total_cat_gpu_us = sum(v["gpu_sum_us_per_win"] for v in headline_cats.values())
    for v in headline_cats.values():
        v["pct_of_gpu_active"] = round(100.0 * v["gpu_sum_us_per_win"] / max(total_cat_gpu_us, 1e-9), 2)

    # 5. Isolated H2D / D2H micro-benchmarks (pageable vs pinned, i64 vs i32)
    n_xfer = 1000
    transfers = {}
    for label, dtype, n_in, n_out in [
        ("pageable_i64_run_elf_w4", torch.int64, 13, 22),
        ("pinned_i64", torch.int64, 13, 22),
        ("pinned_i32_compact", torch.int32, 13, 10),
    ]:
        is_pin = label.startswith("pinned")
        h_in = torch.zeros((n_in,), dtype=dtype, pin_memory=is_pin)
        d_in = torch.zeros((n_in,), dtype=dtype, device=device)
        d_out = torch.zeros((n_out,), dtype=dtype, device=device)
        h_out = torch.zeros((n_out,), dtype=dtype, pin_memory=is_pin)
        for _ in range(50):
            d_in.copy_(h_in, non_blocking=is_pin)
            h_out.copy_(d_out, non_blocking=is_pin)
        torch.cuda.synchronize(device)

        t0 = time.perf_counter()
        for _ in range(n_xfer):
            d_in.copy_(h_in, non_blocking=is_pin)
            torch.cuda.synchronize(device)
        h2d_us = (time.perf_counter() - t0) * 1e6 / n_xfer

        t0 = time.perf_counter()
        for _ in range(n_xfer):
            h_out.copy_(d_out, non_blocking=is_pin)
            torch.cuda.synchronize(device)
        d2h_us = (time.perf_counter() - t0) * 1e6 / n_xfer

        t0 = time.perf_counter()
        for _ in range(n_xfer):
            _ = d_out.tolist()
        tolist_us = (time.perf_counter() - t0) * 1e6 / n_xfer

        transfers[label] = {
            "h2d_bytes": n_in * (8 if dtype == torch.int64 else 4),
            "d2h_bytes": n_out * (8 if dtype == torch.int64 else 4),
            "h2d_sync_us": round(h2d_us, 2),
            "d2h_sync_us": round(d2h_us, 2),
            "d2h_tolist_us": round(tolist_us, 2),
        }

    # Quantify launch-bound fraction using clean wall-clock vs profiler GPU active time
    # Use clean_fwd_wall_us (no profiler overhead!) and fwd_union_us (pure GPU kernel duration)
    launch_overhead_fwd_us = max(clean_fwd_wall_us - fwd_union_us, 0.0)
    launch_bound_frac_fwd = launch_overhead_fwd_us / max(clean_fwd_wall_us, 1e-9)
    launch_overhead_full_us = max(clean_full_wall_us - full_union_us - full_memcpy_us, 0.0)
    launch_bound_frac_full = launch_overhead_full_us / max(clean_full_wall_us, 1e-9)

    return {
        "kernels_per_window": {
            "forward_only": round(fwd_k_count, 2),
            "decode_and_pack": round(decode_k_count, 2),
            "full_step_gpu_kernels": round(len(full_k) / n_prof, 2),
            "full_step_gpu_memcpy": round(len(full_memcpy) / n_prof, 2),
        },
        "timing_us_per_window": {
            "clean_fwd_wall_us": round(clean_fwd_wall_us, 2),
            "clean_fwd_cuda_event_us": round(clean_fwd_event_us, 2),
            "clean_full_step_median_us": round(clean_full_wall_us, 2),
            "clean_full_step_mean_us": round(clean_full_mean_us, 2),
            "clean_full_step_p95_us": round(clean_full_p95_us, 2),
            "profiler_fwd_wall_us": round(fwd_wall_us, 2),
            "profiler_fwd_gpu_kernel_sum_us": round(fwd_sum_us, 2),
            "profiler_fwd_gpu_kernel_union_us": round(fwd_union_us, 2),
            "profiler_decode_gpu_kernel_sum_us": round(decode_gpu_us, 2),
            "profiler_full_wall_us": round(full_wall_us, 2),
            "profiler_full_gpu_kernel_sum_us": round(full_sum_us, 2),
            "profiler_full_gpu_kernel_union_us": round(full_union_us, 2),
            "profiler_full_gpu_memcpy_sum_us": round(full_memcpy_us, 2),
            "profiler_h2d_dur_us": round(sum(k["dur"] for k in h2d_events) / n_prof, 2),
            "profiler_d2h_dur_us": round(sum(k["dur"] for k in d2h_events) / n_prof, 2),
            "launch_overhead_fwd_est_us": round(launch_overhead_fwd_us, 2),
            "launch_bound_pct_fwd": round(100.0 * launch_bound_frac_fwd, 2),
            "launch_overhead_full_est_us": round(launch_overhead_full_us, 2),
            "launch_bound_pct_full": round(100.0 * launch_bound_frac_full, 2),
        },
        "category_breakdown_annotated": headline_cats,
        "category_breakdown_unattributed": {
            "count_per_win": round(ann_res["unattributed"]["count"] / n_ann, 2),
            "dur_us_per_win": round(ann_res["unattributed"]["dur_us"] / n_ann, 2),
        },
        "kernel_type_breakdown_uninstrumented_fwd": {
            k: {
                "kernels_per_win": round(v["count"], 2),
                "gpu_sum_us_per_win": round(v["dur_us"], 2),
                "pct_of_gpu_sum": round(100.0 * v["dur_us"] / max(fwd_sum_us, 1e-9), 2),
            }
            for k, v in sorted(ktype_buckets.items(), key=lambda kv: -kv[1]["dur_us"])
        },
        "transfers_microbench": transfers,
        "top_15_kernels_by_time_fwd": _summarize_top_kernels(fwd_only_k, n_prof, 15),
    }


def _summarize_top_kernels(kernels: list[dict[str, Any]], n_iters: int, top_k: int) -> list[dict[str, Any]]:
    agg: dict[str, dict[str, float]] = {}
    total = sum(k["dur"] for k in kernels)
    for k in kernels:
        entry = agg.setdefault(k["name"], {"count": 0.0, "dur_us": 0.0})
        entry["count"] += 1.0 / n_iters
        entry["dur_us"] += k["dur"] / n_iters
    rows = [
        {
            "name": name[:120],
            "count_per_win": round(v["count"], 2),
            "gpu_us_per_win": round(v["dur_us"], 2),
            "pct": round(100.0 * v["dur_us"] * n_iters / max(total, 1e-9), 2),
        }
        for name, v in agg.items()
    ]
    rows.sort(key=lambda r: -r["gpu_us_per_win"])
    return rows[:top_k]


def benchmark_batch_scaling(
    model_fp32: LainVW4Core,
    device: torch.device,
    raw_batch: dict[str, np.ndarray],
    specs: dict[str, Any],
    batch_sizes: list[int],
    ipc_ref: float = 2.83,
) -> dict[str, Any]:
    flops_fp32 = compute_analytical_flops_and_bytes(model_fp32, dtype_bytes=4)
    flops_fp16 = compute_analytical_flops_and_bytes(model_fp32, dtype_bytes=2)

    results: dict[str, Any] = {
        "analytical_fp32": flops_fp32,
        "analytical_fp16": flops_fp16,
        "assumed_ipc_for_inst_s": ipc_ref,
        "modes": {},
    }

    configs = [
        ("eager_fp32", None, False, flops_fp32),
        ("eager_fp16_amp", torch.float16, False, flops_fp16),
        ("cudagraph_fp32", None, True, flops_fp32),
        ("cudagraph_fp16_amp", torch.float16, True, flops_fp16),
    ]

    for mode_name, amp_dtype, use_graph, fl in configs:
        rows = []
        amp_ctx = torch.amp.autocast("cuda", dtype=amp_dtype) if amp_dtype is not None else nullcontext()
        for bsz in batch_sizes:
            sub = {k: v[:bsz] for k, v in raw_batch.items()}
            t = numpy_w4_batch_to_torch(sub, device)
            pc_b, insts_b, rs1_b, rs2_b = t["pc_base"], t["insts"], t["rs1_vals"], t["rs2_vals"]

            n_warm = 20
            n_iter = 200 if bsz <= 8 else 100
            graph = None
            with torch.no_grad():
                if use_graph:
                    s = torch.cuda.Stream(device=device)
                    s.wait_stream(torch.cuda.current_stream(device=device))
                    with torch.cuda.stream(s):
                        for _ in range(3):
                            with amp_ctx:
                                _ = model_fp32(pc_b, insts_b, rs1_b, rs2_b)
                    torch.cuda.current_stream(device=device).wait_stream(s)
                    graph = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(graph):
                        with amp_ctx:
                            _out = model_fp32(pc_b, insts_b, rs1_b, rs2_b)
                    torch.cuda.synchronize(device)
                    for _ in range(n_warm):
                        graph.replay()
                    torch.cuda.synchronize(device)
                else:
                    for _ in range(n_warm):
                        with amp_ctx:
                            _ = model_fp32(pc_b, insts_b, rs1_b, rs2_b)
                    torch.cuda.synchronize(device)

                ev_s = torch.cuda.Event(enable_timing=True)
                ev_e = torch.cuda.Event(enable_timing=True)
                t0 = time.perf_counter()
                ev_s.record()
                for _ in range(n_iter):
                    if graph is not None:
                        graph.replay()
                    else:
                        with amp_ctx:
                            _ = model_fp32(pc_b, insts_b, rs1_b, rs2_b)
                ev_e.record()
                torch.cuda.synchronize(device)
                wall_ms = (time.perf_counter() - t0) * 1e3 / n_iter
                ev_ms = ev_s.elapsed_time(ev_e) / n_iter

            # Also quick profiler duty cycle for B=1 and B=32 (or every B, fast!)
            duty_pct = None
            if bsz in (1, 4, 16, 32):
                with torch.no_grad():
                    with profile(activities=[ProfilerActivity.CUDA]) as prof:
                        if graph is not None:
                            for _ in range(10):
                                graph.replay()
                        else:
                            for _ in range(10):
                                with amp_ctx:
                                    _ = model_fp32(pc_b, insts_b, rs1_b, rs2_b)
                        torch.cuda.synchronize(device)
                    k_sum_us = 0.0
                    for e in prof.key_averages():
                        # device_time_total in PyTorch 2.x (fallback cuda_time_total)
                        k_sum_us += float(getattr(e, "self_device_time_total", getattr(e, "self_cuda_time_total", 0.0)))
                    duty_pct = round(100.0 * (k_sum_us / 10.0) / max(ev_ms * 1000.0, 1e-9), 2)

            lat_s = ev_ms / 1e3
            agg_win_s = bsz / lat_s
            per_vm_win_s = 1.0 / lat_s
            per_vm_inst_s = per_vm_win_s * ipc_ref
            agg_inst_s = agg_win_s * ipc_ref
            eff_tflops = (fl["total_flops_per_win"] * bsz) / lat_s / 1e12
            # Lower-bound effective bandwidth using unique weights + rough upper using recurrent weight reads
            bw_unique_gbs = fl["unique_weight_bytes"] / lat_s / 1e9
            bw_recurrent_gbs = fl["recurrent_total_weight_read_bytes"] / lat_s / 1e9
            peak_bw = specs["peak_mem_bw_gbs"]

            rows.append(
                {
                    "batch_size": bsz,
                    "wall_ms_per_batch": round(wall_ms, 4),
                    "cuda_event_ms_per_batch": round(ev_ms, 4),
                    "per_vm_win_s": round(per_vm_win_s, 2),
                    "per_vm_inst_s": round(per_vm_inst_s, 2),
                    "agg_win_s": round(agg_win_s, 2),
                    "agg_inst_s": round(agg_inst_s, 2),
                    "eff_tflops": round(eff_tflops, 4),
                    "eff_bw_unique_weights_gbs": round(bw_unique_gbs, 2),
                    "eff_bw_unique_pct_of_peak": round(100.0 * bw_unique_gbs / peak_bw, 2),
                    "eff_bw_recurrent_reads_gbs": round(bw_recurrent_gbs, 2),
                    "eff_bw_recurrent_pct_of_peak": round(100.0 * bw_recurrent_gbs / peak_bw, 2),
                    "gpu_active_duty_pct": duty_pct,
                }
            )
            del graph
        results["modes"][mode_name] = rows
    return results


def parse_lainv_cli_line(line: str) -> dict[str, Any]:
    m_win = re.search(r"windows=(\d+)", line)
    m_inst = re.search(r"insts=(\d+)", line)
    m_ipc = re.search(r"ipc=([0-9.]+)", line)
    m_time = re.search(r"time=([0-9.]+)s \(([0-9.]+) ms/win, ([0-9.]+) win/s, ([0-9.]+) inst/s\)", line)
    m_init = re.search(r"init=([0-9.]+)ms", line)
    m_grid = re.search(r"grid=(\d+)", line)
    m_mm = re.search(r"mismatches=(\d+)", line)
    m_halt = re.search(r"halted=(true|false)", line)
    m_a0 = re.search(r"a0=(-?\d+)", line)
    res: dict[str, Any] = {"raw_line": line.strip()}
    if m_win:
        res["windows"] = int(m_win.group(1))
    if m_inst:
        res["retired_insts"] = int(m_inst.group(1))
    if m_ipc:
        res["ipc"] = float(m_ipc.group(1))
    if m_time:
        res["elapsed_sec"] = float(m_time.group(1))
        res["ms_per_win"] = float(m_time.group(2))
        res["win_per_s"] = float(m_time.group(3))
        res["inst_per_s"] = float(m_time.group(4))
    if m_init:
        res["init_ms"] = float(m_init.group(1))
    if m_grid:
        res["grid_blocks"] = int(m_grid.group(1))
    if m_mm:
        res["shadow_mismatches"] = int(m_mm.group(1))
    if m_halt:
        res["halted"] = m_halt.group(1) == "true"
    if m_a0:
        res["a0"] = int(m_a0.group(1))
    return res


def measure_shadow_overhead(
    model: LainVW4Core,
    device: torch.device,
    elf_path: str,
    cli_path: str,
    fp16_bin: str,
    w8a16_bin: str,
    *,
    pytorch_max_windows: int = 866,
) -> dict[str, Any]:
    """Measure exact Shadow verification overhead on BOTH PyTorch eager and native CUDA."""
    out: dict[str, Any] = {"elf": elf_path}

    # 1. Pure Rust SoC reference window loop (measures fetch + step_rv32i_window + commit lower bound)
    rust_soc_runs = []
    for _ in range(5):
        soc = RustWindowSoc()
        soc.load_elf_file(elf_path)
        t0 = time.perf_counter()
        outcome, _ = soc.run_reference_window(max_windows=200_000, record_trace=False)
        elapsed_us = (time.perf_counter() - t0) * 1e6
        rust_soc_runs.append(elapsed_us / max(outcome["windows"], 1))
    out["rust_reference_soc_us_per_win"] = {
        "windows": int(outcome["windows"]),
        "median_us_per_win": round(float(np.median(rust_soc_runs)), 3),
        "mean_us_per_win": round(float(np.mean(rust_soc_runs)), 3),
        "note": "Includes fetch_window + step_rv32i_window + commit_window (no diff_window_response)",
    }

    # 2. PyTorch Eager FP32: Shadow ON vs Shadow OFF on real ELF
    from lainv.run_elf_w4 import run_elf_on_w4_core

    pt_shadow = {}
    # Warmup small call
    _ = run_elf_on_w4_core(model, elf_path, device, max_windows=20, shadow_check=True, use_cuda_graph=False)
    for label, sc in [("shadow_on", True), ("shadow_off", False)]:
        times = []
        wins = 0
        mm = 0
        for _ in range(2):
            t0 = time.perf_counter()
            rep = run_elf_on_w4_core(
                model, elf_path, device, max_windows=pytorch_max_windows, shadow_check=sc, use_cuda_graph=False
            )
            dt = (time.perf_counter() - t0) * 1e6
            times.append(dt / max(rep.windows, 1))
            wins = rep.windows
            mm = rep.shadow_mismatches
        pt_shadow[label] = {
            "windows": wins,
            "mismatches": mm,
            "median_us_per_win": round(float(np.median(times)), 2),
            "runs_us_per_win": [round(x, 2) for x in times],
        }
    diff_pt_us = pt_shadow["shadow_on"]["median_us_per_win"] - pt_shadow["shadow_off"]["median_us_per_win"]
    pt_shadow["shadow_delta_us_per_win"] = round(diff_pt_us, 2)
    pt_shadow["shadow_pct_of_total"] = round(
        100.0 * diff_pt_us / max(pt_shadow["shadow_on"]["median_us_per_win"], 1e-9), 4
    )
    out["pytorch_eager_fp32"] = pt_shadow

    # 3. Native CUDA (lainv-cli FP16 and W8A16): Shadow ON vs Shadow OFF
    cuda_shadow = {}
    cli_elf = elf_path
    for tag, wbin in [("fp16", fp16_bin), ("w8a16", w8a16_bin)]:
        if not (Path(cli_path).exists() and Path(wbin).exists()):
            continue
        pair = {}
        for label, extra in [("shadow_on", []), ("shadow_off", ["--no-shadow"])]:
            # 1 warmup + 3 measured runs
            cmd = [cli_path, cli_elf, "--cuda-w4", wbin, "--quiet-uart", *extra]
            _ = subprocess.run(cmd, capture_output=True, text=True, check=True)
            runs = []
            for _ in range(3):
                p = subprocess.run(cmd, capture_output=True, text=True, check=True)
                line = [l for l in p.stdout.splitlines() if "[Lain-V Rust+CUDA" in l][0]
                parsed = parse_lainv_cli_line(line)
                runs.append(parsed)
            med_us = float(np.median([r["ms_per_win"] * 1000.0 for r in runs]))
            pair[label] = {
                "windows": runs[0].get("windows"),
                "mismatches": runs[0].get("shadow_mismatches"),
                "grid_blocks": runs[0].get("grid_blocks"),
                "median_us_per_win": round(med_us, 2),
                "runs_us_per_win": [round(r["ms_per_win"] * 1000.0, 2) for r in runs],
                "win_per_s": round(1e6 / med_us, 2),
            }
        delta_us = pair["shadow_on"]["median_us_per_win"] - pair["shadow_off"]["median_us_per_win"]
        pair["shadow_delta_us_per_win"] = round(delta_us, 2)
        pair["shadow_pct_of_total"] = round(100.0 * delta_us / max(pair["shadow_on"]["median_us_per_win"], 1e-9), 4)
        cuda_shadow[tag] = pair
    out["native_cuda_lainv_cli"] = cuda_shadow
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt", default=DEFAULT_CKPT)
    parser.add_argument("--elf", default=DEFAULT_ELF)
    parser.add_argument("--out", default=DEFAULT_OUT)
    parser.add_argument("--scratch", default="research/infer_opt/data/prof_traces")
    parser.add_argument("--cli", default=DEFAULT_LAINV_CLI)
    parser.add_argument("--cuda-fp16", default=DEFAULT_CUDA_FP16)
    parser.add_argument("--cuda-w8a16", default=DEFAULT_CUDA_W8A16)
    parser.add_argument("--batch-sizes", default="1,2,4,8,16,32")
    args = parser.parse_args()

    device = torch.device("cuda")
    print(f"[baseline] Loading model from {args.ckpt} onto {device}...")
    model = load_w4_core(args.ckpt, device, use_ema=True)
    specs = gpu_peak_specs(device)
    print(f"[baseline] GPU: {specs['device_name']} sm_{specs['compute_capability']} SMs={specs['multi_processor_count']} L2={specs['l2_cache_bytes']}B")

    raw_batch = generate_w4_batch(64, seed=4242, balanced_scenarios=True)
    t_batch = numpy_w4_batch_to_torch(raw_batch, device)

    print("[baseline] 1/3 Profiling B=1 eager FP32 anatomy...")
    anatomy = profile_b1_anatomy(model, device, t_batch, Path(args.scratch))
    print(
        f"  -> fwd kernels={anatomy['kernels_per_window']['forward_only']}, "
        f"clean_fwd={anatomy['timing_us_per_window']['clean_fwd_wall_us']:.1f} us, "
        f"gpu_union={anatomy['timing_us_per_window']['profiler_fwd_gpu_kernel_union_us']:.1f} us, "
        f"launch_bound={anatomy['timing_us_per_window']['launch_bound_pct_fwd']:.1f}%"
    )

    print("[baseline] 2/3 Benchmarking batch scaling...")
    batch_sizes = [int(x) for x in args.batch_sizes.split(",")]
    scaling = benchmark_batch_scaling(model, device, raw_batch, specs, batch_sizes)
    for m, rows in scaling["modes"].items():
        b1 = rows[0]
        bl = rows[-1]
        print(
            f"  -> {m}: B=1 {b1['cuda_event_ms_per_batch']:.3f}ms ({b1['agg_win_s']:.1f} w/s), "
            f"B={bl['batch_size']} {bl['cuda_event_ms_per_batch']:.3f}ms ({bl['agg_win_s']:.1f} w/s, {bl['eff_tflops']:.3f} TF/s)"
        )

    print("[baseline] 3/3 Measuring Shadow verification overhead...")
    shadow = measure_shadow_overhead(
        model,
        device,
        args.elf,
        args.cli,
        args.cuda_fp16,
        args.cuda_w8a16,
    )
    print(f"  -> Rust ref SoC: {shadow['rust_reference_soc_us_per_win']['median_us_per_win']:.3f} us/win")
    print(
        f"  -> PyTorch eager FP32: ON={shadow['pytorch_eager_fp32']['shadow_on']['median_us_per_win']:.1f} us, "
        f"OFF={shadow['pytorch_eager_fp32']['shadow_off']['median_us_per_win']:.1f} us, "
        f"delta={shadow['pytorch_eager_fp32']['shadow_delta_us_per_win']:.1f} us ({shadow['pytorch_eager_fp32']['shadow_pct_of_total']:.2f}%)"
    )
    for tag, pair in shadow.get("native_cuda_lainv_cli", {}).items():
        print(
            f"  -> native CUDA {tag}: ON={pair['shadow_on']['median_us_per_win']:.1f} us, "
            f"OFF={pair['shadow_off']['median_us_per_win']:.1f} us, "
            f"delta={pair['shadow_delta_us_per_win']:.1f} us ({pair['shadow_pct_of_total']:.2f}%)"
        )

    payload = {
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "checkpoint": args.ckpt,
        "model_config": model.config.__dict__,
        "gpu_specs": specs,
        "b1_eager_fp32_anatomy": anatomy,
        "batch_scaling": scaling,
        "shadow_overhead": shadow,
    }
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2))
    print(f"[baseline] Wrote {out_path}")


if __name__ == "__main__":
    main()
