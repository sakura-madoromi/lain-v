"""Persistent JSON-RPC + binary LVOP v1 probe worker for Lain-V Observatory.

Runs as a stdin/stdout subprocess worker spawned by Rust `ProbeBridge`, or imported
directly as `ObservatoryProbeEngine` from Python / pytest.

Wire Protocol:
  Request  (stdin) : 1 UTF-8 JSON line
                     {"id": 1, "method": "...", "params": {...}}\n
  Response (stdout): 1 UTF-8 JSON header line
                     {"id": 1, "ok": true, "binary_len": N, "result": {...}}\n
                     immediately followed by N raw binary bytes.
                     On error:
                     {"id": 1, "ok": false, "binary_len": 0, "error": "..."}\n

All startup logs and diagnostics go to stderr; stdout is strictly protocol-only.
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
import json
import math
from pathlib import Path
import struct
import sys
import time
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from lainv import _soc
from lainv.model.core_w4 import (
    CTRL_PER_LANE,
    GLOBAL_CTRL_SLOTS,
    LainVW4Core,
    LainVW4Output,
    N_BIT_TOKENS,
    N_CTRL_TOKENS,
    N_PC_TOKENS,
    TOTAL_WORK_SLOTS,
    WINDOW_WIDTH,
)
from lainv.model.rope_2d import MultiheadAttention2D

# Ensure research/mech_interp/common.py is importable when invoked from any cwd.
_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from research.mech_interp.common import (  # noqa: E402
    DEFAULT_CKPT,
    collect_calibration_head_means,
    load_frozen_w4,
    step_window_oracle,
)

MEM_OP_NAMES: tuple[str, ...] = (
    "None",
    "Lb",
    "Lh",
    "Lw",
    "Lbu",
    "Lhu",
    "Sb",
    "Sh",
    "Sw",
)
MEM_OP_TO_ID: dict[str, int] = {name: idx for idx, name in enumerate(MEM_OP_NAMES)}

LVOP_MAGIC = b"LVOP"
LVOP_VERSION = 1
MAX_ALLOWED_LOOPS = 32
DEFAULT_CALIB_N = 64
DEFAULT_CALIB_SEED = 20260099
DEFAULT_NOISE_SEED = 1337


def _resolve_device(device_str: str) -> torch.device:
    if device_str == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device_str == "cuda" and not torch.cuda.is_available():
        return torch.device("cpu")
    return torch.device(device_str)


def _mem_op_to_str(val: int | str) -> str:
    if isinstance(val, str):
        if val in MEM_OP_TO_ID:
            return val
        return "None"
    idx = int(val)
    if 0 <= idx < len(MEM_OP_NAMES):
        return MEM_OP_NAMES[idx]
    return "None"


def _mem_op_to_int(val: int | str) -> int:
    if isinstance(val, str):
        return MEM_OP_TO_ID.get(val, 0)
    return int(val)


def _disassemble_window(pc_base: int, insts: Sequence[int]) -> list[str]:
    out: list[str] = []
    for w in range(WINDOW_WIDTH):
        pc_w = (int(pc_base) + 4 * w) & 0xFFFFFFFF
        inst_w = int(insts[w]) & 0xFFFFFFFF
        try:
            out.append(str(_soc.disassemble_py(inst_w, pc_w)))
        except Exception:
            out.append(f"0x{inst_w:08x}")
    return out


def _shadow_window_response(req: dict[str, Any]) -> dict[str, Any]:
    pc_base = int(req["pc_base"]) & 0xFFFFFFFF
    insts = [int(x) & 0xFFFFFFFF for x in req["insts"]]
    rs1_vals = [int(x) & 0xFFFFFFFF for x in req["rs1_vals"]]
    rs2_vals = [int(x) & 0xFFFFFFFF for x in req["rs2_vals"]]
    (
        alu_out,
        mem_wdata,
        commit,
        rd_we,
        mem_op,
        win_next_pc,
        win_halt,
        alu_out_valid,
        mem_wdata_valid,
        op_kinds,
        fwd_rs1,
        fwd_rs2,
    ) = step_window_oracle(pc_base, insts, rs1_vals, rs2_vals)

    has_raw = [bool(fwd_rs1[w] != 0 or fwd_rs2[w] != 0) for w in range(WINDOW_WIDTH)]
    # Detect taken branch / jump squash matching Rust step_rv32i_window semantics.
    squashed = False
    for w in range(WINDOW_WIDTH):
        if commit[w] == 0:
            break
        # Check if lane w ended window due to branch/jump (not halt and not load)
        if w + 1 < WINDOW_WIDTH and commit[w + 1] == 0:
            is_load = 1 <= mem_op[w] <= 5
            if not win_halt and not is_load:
                squashed = True
            break

    return {
        "alu_out": [int(x) & 0xFFFFFFFF for x in alu_out],
        "mem_wdata": [int(x) & 0xFFFFFFFF for x in mem_wdata],
        "commit": [bool(x) for x in commit],
        "rd_we": [bool(x) for x in rd_we],
        "mem_op": [_mem_op_to_str(x) for x in mem_op],
        "next_pc": int(win_next_pc) & 0xFFFFFFFF,
        "halt": bool(win_halt),
        "alu_out_valid": [bool(x) for x in alu_out_valid],
        "mem_wdata_valid": [bool(x) for x in mem_wdata_valid],
        "op_kinds": [int(x) for x in op_kinds],
        "has_raw_hazard": has_raw,
        "fwd_rs1": [int(x) for x in fwd_rs1],
        "fwd_rs2": [int(x) for x in fwd_rs2],
        "squashed_by_branch": squashed,
    }


def _decode_window_response(
    alu_logits: torch.Tensor,  # [4, 32]
    mem_wdata_logits: torch.Tensor,  # [4, 32]
    commit_logits: torch.Tensor,  # [4]
    rd_we_logits: torch.Tensor,  # [4]
    mem_op_logits: torch.Tensor,  # [4, 9]
    next_pc_logits: torch.Tensor,  # [32]
    halt_logit: torch.Tensor,  # scalar
    fwd_rs1_logits: torch.Tensor,  # [4, 4]
    fwd_rs2_logits: torch.Tensor,  # [4, 4]
    shadow_resp: dict[str, Any] | None = None,
) -> dict[str, Any]:
    shifts = torch.arange(32, device=alu_logits.device, dtype=torch.int64)
    alu_u32 = ((alu_logits > 0).long() << shifts).sum(dim=-1).tolist()
    mw_u32 = ((mem_wdata_logits > 0).long() << shifts).sum(dim=-1).tolist()
    commit = (commit_logits > 0).tolist()
    rd_we = (rd_we_logits > 0).tolist()
    mem_op_ids = mem_op_logits.argmax(dim=-1).tolist()
    next_pc = int(((next_pc_logits > 0).long() << shifts).sum().item()) & 0xFFFFFFFF
    halt = bool((halt_logit > 0).item())
    fwd1 = fwd_rs1_logits.argmax(dim=-1).tolist()
    fwd2 = fwd_rs2_logits.argmax(dim=-1).tolist()

    alu_valid = list(shadow_resp["alu_out_valid"]) if shadow_resp is not None else [True] * WINDOW_WIDTH
    mw_valid = list(shadow_resp["mem_wdata_valid"]) if shadow_resp is not None else [False] * WINDOW_WIDTH
    op_kinds = list(shadow_resp["op_kinds"]) if shadow_resp is not None else [0] * WINDOW_WIDTH
    has_raw = [bool(fwd1[w] != 0 or fwd2[w] != 0) for w in range(WINDOW_WIDTH)]
    squashed = False
    for w in range(WINDOW_WIDTH):
        if not commit[w]:
            break
        if w + 1 < WINDOW_WIDTH and not commit[w + 1]:
            is_load = 1 <= int(mem_op_ids[w]) <= 5
            if not halt and not is_load:
                squashed = True
            break

    return {
        "alu_out": [int(x) & 0xFFFFFFFF for x in alu_u32],
        "mem_wdata": [int(x) & 0xFFFFFFFF for x in mw_u32],
        "commit": [bool(x) for x in commit],
        "rd_we": [bool(x) for x in rd_we],
        "mem_op": [_mem_op_to_str(x) for x in mem_op_ids],
        "next_pc": next_pc,
        "halt": halt,
        "alu_out_valid": alu_valid,
        "mem_wdata_valid": mw_valid,
        "op_kinds": op_kinds,
        "has_raw_hazard": has_raw,
        "fwd_rs1": [int(x) for x in fwd1],
        "fwd_rs2": [int(x) for x in fwd2],
        "squashed_by_branch": squashed,
    }


def _diff_responses(pred: dict[str, Any], ref: dict[str, Any]) -> list[str]:
    """Exact Python mirror of Rust `diff_window_response`."""
    diffs: list[str] = []
    if (int(pred["next_pc"]) & 0xFFFFFFFF) != (int(ref["next_pc"]) & 0xFFFFFFFF):
        diffs.append(
            f"next_pc: pred=0x{int(pred['next_pc']) & 0xFFFFFFFF:08x} ref=0x{int(ref['next_pc']) & 0xFFFFFFFF:08x}"
        )
    if bool(pred["halt"]) != bool(ref["halt"]):
        diffs.append(f"halt: pred={bool(pred['halt'])} ref={bool(ref['halt'])}")
    for w in range(WINDOW_WIDTH):
        if bool(pred["commit"][w]) != bool(ref["commit"][w]):
            diffs.append(f"lane[{w}].commit: pred={bool(pred['commit'][w])} ref={bool(ref['commit'][w])}")
        if bool(pred["rd_we"][w]) != bool(ref["rd_we"][w]):
            diffs.append(f"lane[{w}].rd_we: pred={bool(pred['rd_we'][w])} ref={bool(ref['rd_we'][w])}")
        if _mem_op_to_str(pred["mem_op"][w]) != _mem_op_to_str(ref["mem_op"][w]):
            diffs.append(
                f"lane[{w}].mem_op: pred={_mem_op_to_str(pred['mem_op'][w])} ref={_mem_op_to_str(ref['mem_op'][w])}"
            )
        if bool(ref.get("alu_out_valid", [True] * 4)[w]):
            pv = int(pred["alu_out"][w]) & 0xFFFFFFFF
            rv = int(ref["alu_out"][w]) & 0xFFFFFFFF
            if pv != rv:
                diffs.append(f"lane[{w}].alu_out: pred=0x{pv:08x} ref=0x{rv:08x}")
        if bool(ref.get("mem_wdata_valid", [False] * 4)[w]):
            pv = int(pred["mem_wdata"][w]) & 0xFFFFFFFF
            rv = int(ref["mem_wdata"][w]) & 0xFFFFFFFF
            if pv != rv:
                diffs.append(f"lane[{w}].mem_wdata: pred=0x{pv:08x} ref=0x{rv:08x}")
    return diffs


def _compute_min_margin(
    alu_logits: torch.Tensor,
    mem_wdata_logits: torch.Tensor,
    commit_logits: torch.Tensor,
    rd_we_logits: torch.Tensor,
    mem_op_logits: torch.Tensor,
    next_pc_logits: torch.Tensor,
    halt_logit: torch.Tensor,
    shadow_resp: dict[str, Any],
) -> float:
    dev = alu_logits.device
    shifts = torch.arange(32, device=dev, dtype=torch.int64)
    inf_val = 1e6

    def _bin_m(logits: torch.Tensor, target_bits: torch.Tensor) -> torch.Tensor:
        return logits.float() * (target_bits.float() * 2.0 - 1.0)

    alu_t = torch.tensor(shadow_resp["alu_out"], device=dev, dtype=torch.int64)
    alu_bits = (alu_t.unsqueeze(-1) >> shifts) & 1
    alu_valid = torch.tensor(shadow_resp["alu_out_valid"], device=dev, dtype=torch.bool).unsqueeze(-1)
    m_alu = torch.where(alu_valid, _bin_m(alu_logits, alu_bits), torch.tensor(inf_val, device=dev)).min().item()

    mw_t = torch.tensor(shadow_resp["mem_wdata"], device=dev, dtype=torch.int64)
    mw_bits = (mw_t.unsqueeze(-1) >> shifts) & 1
    mw_valid = torch.tensor(shadow_resp["mem_wdata_valid"], device=dev, dtype=torch.bool).unsqueeze(-1)
    m_mw = torch.where(mw_valid, _bin_m(mem_wdata_logits, mw_bits), torch.tensor(inf_val, device=dev)).min().item()

    pc_t = torch.tensor(int(shadow_resp["next_pc"]), device=dev, dtype=torch.int64)
    pc_bits = (pc_t >> shifts) & 1
    m_pc = _bin_m(next_pc_logits, pc_bits).min().item()

    com_t = torch.tensor(shadow_resp["commit"], device=dev, dtype=torch.float32)
    m_com = _bin_m(commit_logits, com_t).min().item()

    we_t = torch.tensor(shadow_resp["rd_we"], device=dev, dtype=torch.float32)
    m_we = _bin_m(rd_we_logits, we_t).min().item()

    halt_t = torch.tensor(1.0 if shadow_resp["halt"] else 0.0, device=dev, dtype=torch.float32)
    m_halt = float(_bin_m(halt_logit, halt_t).item())

    mop_logits = mem_op_logits.float()  # [4, 9]
    mop_tgt = torch.tensor([_mem_op_to_int(x) for x in shadow_resp["mem_op"]], device=dev, dtype=torch.int64)
    true_mop = mop_logits.gather(1, mop_tgt.unsqueeze(1)).squeeze(1)
    other_mop = mop_logits.masked_fill(F.one_hot(mop_tgt, 9).bool(), -1e9).amax(dim=1)
    m_mop = (true_mop - other_mop).min().item()

    return float(min(m_alu, m_mw, m_pc, m_com, m_we, m_halt, m_mop))


def _mha_forward_ext(
    mha: MultiheadAttention2D,
    query: torch.Tensor,
    key: torch.Tensor | None = None,
    value: torch.Tensor | None = None,
    *,
    precomputed_kv: tuple[torch.Tensor, torch.Tensor] | None = None,
    need_weights: bool = False,
    head_specs: list[dict[str, Any]] | None = None,
    calib_means: torch.Tensor | None = None,
    loop_idx: int = 0,
    clamped_loop_idx: int = 0,
    return_ctx: bool = False,
) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
    """Exact mirror of MultiheadAttention2D.forward with zero/mean/scale head interventions."""
    bsz, l_q, _ = query.shape
    q = mha.q_proj(query).view(bsz, l_q, mha.n_heads, mha.head_dim).transpose(1, 2)
    if mha.q_norm is not None and mha.log_head_scale is not None:
        q = mha.q_norm(q)
        head_mult = mha.log_head_scale.clamp(-2.0, math.log(8.0)).exp().to(q.dtype)
        q = q * head_mult
    if mha.rope_2d is not None:
        q = mha.rope_2d(q)

    if precomputed_kv is not None:
        k, v = precomputed_kv
    else:
        assert key is not None and value is not None
        k, v = mha.project_kv(key, value)

    if not need_weights:
        ctx = F.scaled_dot_product_attention(q, k, v, dropout_p=0.0, is_causal=False)
        weights = None
    else:
        scale = 1.0 / math.sqrt(mha.head_dim)
        scores = torch.matmul(q.float(), k.float().transpose(-2, -1)) * scale
        weights_t = torch.softmax(scores, dim=-1).to(v.dtype)
        ctx = torch.matmul(weights_t, v)
        weights = weights_t.float()

    raw_ctx = ctx if return_ctx else None

    if head_specs:
        ctx = ctx.clone()
        for spec in head_specs:
            h = int(spec["head"])
            mode = str(spec["mode"])
            if mode == "zero":
                ctx[:, h, :, :] = 0.0
            elif mode == "scale":
                sc = float(spec.get("scale", 0.0))
                ctx[:, h, :, :] = ctx[:, h, :, :] * sc
            elif mode == "mean":
                assert calib_means is not None
                mt = calib_means[clamped_loop_idx, h]  # [172, head_dim]
                ctx[:, h, :, :] = mt.to(device=ctx.device, dtype=ctx.dtype).unsqueeze(0)
            else:
                raise ValueError(f"Unsupported head ablation mode: {mode}")

    out = ctx.transpose(1, 2).contiguous().view(bsz, l_q, mha.d_model)
    return mha.out_proj(out), weights, raw_ctx


def _project_head_contribs(mha: MultiheadAttention2D, ctx: torch.Tensor) -> torch.Tensor:
    """Project pre-out_proj head context [B, H, L, head_dim] -> [B, H, L, d_model] (no bias)."""
    bsz, n_h, seq_l, h_dim = ctx.shape
    w = mha.out_proj.weight.view(mha.d_model, n_h, h_dim)  # [D, H, hd]
    return torch.einsum("bhld,ohd->bhlo", ctx.float(), w.float())


def pack_lvop_packet(header: dict[str, Any], arrays: list[tuple[str, np.ndarray]]) -> bytes:
    """Pack header dict + named NumPy arrays into canonical LVOP v1 binary ProbePacket."""
    buf_table: dict[str, dict[str, Any]] = {}
    chunks: list[bytes] = []
    offset = 0

    for name, arr in arrays:
        if arr.dtype == np.float32:
            le_arr = np.ascontiguousarray(arr, dtype="<f4")
            dtype_str = "f32"
        elif arr.dtype == np.uint16:
            le_arr = np.ascontiguousarray(arr, dtype="<u2")
            dtype_str = "u16"
        else:
            raise ValueError(f"Unsupported LVOP buffer dtype for {name}: {arr.dtype}")

        raw = le_arr.tobytes()
        # Pad offset to 4-byte alignment
        pad = (-offset) & 3
        if pad:
            chunks.append(b"\x00" * pad)
            offset += pad

        buf_table[name] = {
            "offset": offset,
            "length": len(raw),
            "dtype": dtype_str,
            "shape": [int(d) for d in le_arr.shape],
        }
        chunks.append(raw)
        offset += len(raw)

    full_header = dict(header)
    full_header["buffers"] = buf_table
    header_raw = json.dumps(full_header, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    h_pad = (-len(header_raw)) & 3
    if h_pad:
        header_raw += b" " * h_pad

    prefix = LVOP_MAGIC + struct.pack("<II", LVOP_VERSION, len(header_raw))
    return prefix + header_raw + b"".join(chunks)


def _extract_topk_edges_sa(
    sa_weights: list[torch.Tensor],  # 2*T tensors of [1, 8, 172, 172]
    top_k: int,
    threshold: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Vectorized Top-K per dst extraction for SA edges above threshold."""
    if not sa_weights or top_k <= 0:
        return np.zeros((0, 4), dtype="<u2"), np.zeros((0,), dtype="<f4")

    meta_parts: list[np.ndarray] = []
    weight_parts: list[np.ndarray] = []
    k = min(int(top_k), TOTAL_WORK_SLOTS)

    for step_idx, wt in enumerate(sa_weights):
        # wt: [1, 8, 172, 172] -> [8, 172, 172]
        w_mat = wt[0].float()
        vals, idxs = torch.topk(w_mat, k=k, dim=-1)  # [8, 172, k]
        mask = vals >= threshold
        if not bool(mask.any().item()):
            continue
        nz = mask.nonzero(as_tuple=False)  # [M, 3]: (head, dst, ki)
        h_ids = nz[:, 0]
        d_ids = nz[:, 1]
        k_ids = nz[:, 2]
        s_ids = idxs[h_ids, d_ids, k_ids]
        sel_w = vals[h_ids, d_ids, k_ids]

        step_col = torch.full_like(h_ids, step_idx)
        meta_t = torch.stack([step_col, h_ids, d_ids, s_ids], dim=-1).to(torch.int32).cpu().numpy().astype("<u2")
        meta_parts.append(meta_t)
        weight_parts.append(sel_w.cpu().numpy().astype("<f4"))

    if not meta_parts:
        return np.zeros((0, 4), dtype="<u2"), np.zeros((0,), dtype="<f4")
    return np.concatenate(meta_parts, axis=0), np.concatenate(weight_parts, axis=0)


def _extract_topk_edges_ca(
    ca_weights: list[torch.Tensor],  # T tensors of [1, 8, 172, 128]
    top_k: int,
    threshold: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Vectorized Top-K per dst extraction for CA edges above threshold."""
    if not ca_weights or top_k <= 0:
        return np.zeros((0, 4), dtype="<u2"), np.zeros((0,), dtype="<f4")

    meta_parts: list[np.ndarray] = []
    weight_parts: list[np.ndarray] = []
    k = min(int(top_k), N_BIT_TOKENS)

    for loop_idx, wt in enumerate(ca_weights):
        # wt: [1, 8, 172, 128] -> [8, 172, 128]
        w_mat = wt[0].float()
        vals, idxs = torch.topk(w_mat, k=k, dim=-1)  # [8, 172, k]
        mask = vals >= threshold
        if not bool(mask.any().item()):
            continue
        nz = mask.nonzero(as_tuple=False)
        h_ids = nz[:, 0]
        d_ids = nz[:, 1]
        k_ids = nz[:, 2]
        s_ids = idxs[h_ids, d_ids, k_ids]
        sel_w = vals[h_ids, d_ids, k_ids]

        loop_col = torch.full_like(h_ids, loop_idx)
        meta_t = torch.stack([loop_col, h_ids, d_ids, s_ids], dim=-1).to(torch.int32).cpu().numpy().astype("<u2")
        meta_parts.append(meta_t)
        weight_parts.append(sel_w.cpu().numpy().astype("<f4"))

    if not meta_parts:
        return np.zeros((0, 4), dtype="<u2"), np.zeros((0,), dtype="<f4")
    return np.concatenate(meta_parts, axis=0), np.concatenate(weight_parts, axis=0)


def _compute_bit_convergence(
    preds_h_4_32: np.ndarray,  # bool [H, 4, 32]
    targets_4_32: np.ndarray,  # bool [4, 32]
) -> tuple[list[list[int]], list[list[int]]]:
    """Return (first_correct[4][32], final_stable[4][32]) half-step indices (-1 if never/wrong)."""
    num_h = preds_h_4_32.shape[0]
    match = preds_h_4_32 == targets_4_32[None, :, :]  # [H, 4, 32]
    first_c: list[list[int]] = []
    final_s: list[list[int]] = []
    for w in range(WINDOW_WIDTH):
        fc_row: list[int] = []
        fs_row: list[int] = []
        for b in range(32):
            col = match[:, w, b]
            trues = np.flatnonzero(col)
            fc_row.append(int(trues[0]) if trues.size > 0 else -1)
            if not col[-1]:
                fs_row.append(-1)
            else:
                falses = np.flatnonzero(~col)
                fs_row.append(int(falses[-1] + 1) if falses.size > 0 else 0)
        first_c.append(fc_row)
        final_s.append(fs_row)
    return first_c, final_s


def _compute_1d_final_stable(match_h: np.ndarray) -> int:
    if not bool(match_h[-1]):
        return -1
    falses = np.flatnonzero(~match_h)
    return int(falses[-1] + 1) if falses.size > 0 else 0


class ObservatoryProbeEngine:
    """In-process frozen Lain-V W=4 neural probe engine."""

    def __init__(
        self,
        ckpt_path: str | Path = DEFAULT_CKPT,
        device: str = "auto",
        precision: str = "fp32",
        *,
        calib_n: int = DEFAULT_CALIB_N,
        calib_seed: int = DEFAULT_CALIB_SEED,
        preload_calib: bool = False,
    ) -> None:
        self.ckpt_path = self._resolve_ckpt(ckpt_path)
        self.device = _resolve_device(device)
        if precision not in ("fp32", "fp16"):
            raise ValueError(f"Unsupported precision: {precision}")
        self.default_precision = precision
        self.calib_n = int(calib_n)
        self.calib_seed = int(calib_seed)

        t0 = time.perf_counter()
        self.model: LainVW4Core
        self.meta: dict[str, Any]
        self.model, self.meta = load_frozen_w4(self.ckpt_path, self.device)
        self.load_elapsed_ms = (time.perf_counter() - t0) * 1000.0
        self._calib_means: dict[tuple[int, str], torch.Tensor] | None = None
        if preload_calib:
            self._ensure_calib_means()

    @staticmethod
    def _resolve_ckpt(ckpt_path: str | Path) -> Path:
        p = Path(ckpt_path)
        if p.is_file():
            return p.resolve()
        candidate = _REPO_ROOT / p
        if candidate.is_file():
            return candidate.resolve()
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")

    def _ensure_calib_means(self) -> dict[tuple[int, str], torch.Tensor]:
        if self._calib_means is None:
            self._calib_means = collect_calibration_head_means(
                self.model,
                self.device,
                n_samples=self.calib_n,
                seed=self.calib_seed,
                batch_size=min(64, self.calib_n),
            )
        return self._calib_means

    def _req_to_tensors(
        self, req: dict[str, Any]
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        pc_base = torch.tensor([int(req["pc_base"]) & 0xFFFFFFFF], dtype=torch.int64, device=self.device)
        insts = torch.tensor([[int(x) & 0xFFFFFFFF for x in req["insts"]]], dtype=torch.int64, device=self.device)
        rs1_vals = torch.tensor(
            [[int(x) & 0xFFFFFFFF for x in req["rs1_vals"]]], dtype=torch.int64, device=self.device
        )
        rs2_vals = torch.tensor(
            [[int(x) & 0xFFFFFFFF for x in req["rs2_vals"]]], dtype=torch.int64, device=self.device
        )
        return pc_base, insts, rs1_vals, rs2_vals

    def _build_initial_state(
        self,
        pc_base: torch.Tensor,
        insts: torch.Tensor,
        rs1_vals: torch.Tensor,
        rs2_vals: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
        model = self.model
        bsz = pc_base.shape[0]
        shifts = model._bit_shifts
        lanes = model._lane_ids

        inst_mem = model.encode_instructions(insts)
        ca_layer = model.sublayers[0].cross_attn
        assert ca_layer is not None
        precomputed_ca_kv = ca_layer.project_kv(inst_mem, inst_mem)

        pc_lanes = (pc_base.unsqueeze(-1) + model._lane_pc_offs.unsqueeze(0)) & 0xFFFFFFFF
        pc_bits = ((pc_lanes.unsqueeze(-1) >> shifts) & 1).long()
        r1_bits = ((rs1_vals.unsqueeze(-1) >> shifts) & 1).long()
        r2_bits = ((rs2_vals.unsqueeze(-1) >> shifts) & 1).long()
        bit_state = pc_bits | (r1_bits << 1) | (r2_bits << 2)

        w_bits = (
            model.bit_state_emb(bit_state)
            + model.work_bit_pos_emb(shifts).view(1, 1, 32, -1)
            + model.work_lane_emb(lanes).view(1, WINDOW_WIDTH, 1, -1)
        ).reshape(bsz, N_BIT_TOKENS, model.config.d_model)
        w_ctrl = model.ctrl_lane_init.expand(bsz, -1, -1, -1).reshape(
            bsz, N_CTRL_TOKENS, model.config.d_model
        )
        pc_base_bits = ((pc_base.unsqueeze(-1) >> shifts) & 1).long()
        w_pc = model.pc_bit_emb(pc_base_bits) + model.pc_pos_emb(shifts).unsqueeze(0)
        w_glob = model.global_ctrl_init.expand(bsz, -1, -1)

        w0 = torch.cat([w_bits, w_ctrl, w_pc, w_glob], dim=1)
        w0_reinj = model.reinjection_proj(w0) * model.reinjection_gate
        return w0, w0_reinj, precomputed_ca_kv

    def _effective_precision(self, precision: str | None) -> str:
        p = precision or self.default_precision
        if p == "fp16" and self.device.type != "cuda":
            return "fp32"
        return p

    def _run_forward(
        self,
        req: dict[str, Any],
        *,
        num_loops: int,
        precision: str,
        intervention: dict[str, Any] | None = None,
        collect_weights: bool = True,
        collect_states: bool = True,
        collect_dla_for: tuple[int, int] | None = None,
    ) -> dict[str, Any]:
        """Run exact LainVW4Core forward (clean or intervened) with clamped loop_step_emb for t >= T_trained."""
        model = self.model
        trained_loops = int(model.config.num_loops)
        loops = max(1, min(int(num_loops), MAX_ALLOWED_LOOPS))
        n_heads = int(model.config.n_heads)

        head_ablations = list(intervention.get("head_ablations") or []) if intervention else []
        slot_interventions = list(intervention.get("slot_interventions") or []) if intervention else []

        # Lazy-load calibration means if any head ablation uses mode="mean"
        calib_means: dict[tuple[int, str], torch.Tensor] | None = None
        if any(str(a.get("mode")) == "mean" for a in head_ablations):
            calib_means = self._ensure_calib_means()

        # Precompute donor states if any slot intervention uses mode="patch_from_donor"
        donor_states_by_iv: dict[int, list[torch.Tensor]] = {}
        for iv_idx, siv in enumerate(slot_interventions):
            if str(siv.get("mode")) == "patch_from_donor":
                d_req = siv.get("donor_request")
                if d_req is None:
                    raise ValueError("patch_from_donor requires donor_request")
                d_res = self._run_forward(
                    d_req,
                    num_loops=loops,
                    precision=precision,
                    intervention=None,
                    collect_weights=False,
                    collect_states=True,
                )
                donor_states_by_iv[iv_idx] = d_res["states"]

        # Normalize head ablation entries
        norm_head_ivs: dict[tuple[int, str], list[dict[str, Any]]] = {}
        for a in head_ablations:
            sub = int(a["sublayer"])
            kind = str(a["kind"]).lower()
            head = int(a["head"])
            mode = str(a["mode"]).lower()
            ls = int(a.get("loop_start", 0))
            le = int(a.get("loop_end", loops - 1))
            if kind == "ca" and sub != 0:
                continue
            norm_head_ivs.setdefault((sub, kind), []).append(
                {
                    "loop_start": ls,
                    "loop_end": le,
                    "head": head,
                    "mode": mode,
                    "scale": float(a.get("scale", 0.0)),
                }
            )

        # Normalize slot interventions
        norm_slot_ivs: list[dict[str, Any]] = []
        for iv_idx, siv in enumerate(slot_interventions):
            mode = str(siv["mode"]).lower()
            slots_raw = siv.get("slots")
            if slots_raw is None or (len(slots_raw) == 0 and mode == "noise"):
                slots = list(range(TOTAL_WORK_SLOTS))
            else:
                slots = [int(s) for s in slots_raw if 0 <= int(s) < TOTAL_WORK_SLOTS]
            if not slots:
                continue
            ls = int(siv.get("loop_start", 0))
            le = int(siv.get("loop_end", ls if mode in ("noise", "freeze") and "loop_end" not in siv else loops - 1))
            norm_slot_ivs.append(
                {
                    "idx": iv_idx,
                    "slots": slots,
                    "loop_start": ls,
                    "loop_end": le,
                    "mode": mode,
                    "scale": float(siv.get("scale", 1.0)),
                    "sigma": float(siv.get("sigma", 0.0)),
                    "seed": int(siv.get("seed", DEFAULT_NOISE_SEED)),
                    "frozen_snap": None,
                }
            )

        use_amp = precision == "fp16" and self.device.type == "cuda"
        pc_base, insts, rs1_vals, rs2_vals = self._req_to_tensors(req)

        with torch.no_grad():
            ctx_mgr = torch.amp.autocast("cuda", dtype=torch.float16) if use_amp else _NullContext()
            with ctx_mgr:
                w0, w0_reinj, precomputed_ca_kv = self._build_initial_state(
                    pc_base, insts, rs1_vals, rs2_vals
                )
                w = w0

                # Exact clamped loop indices: for t >= trained_loops (12), clamp to index 11
                clamped_ids = [min(t, trained_loops - 1) for t in range(loops)]
                loop_idx_tensor = torch.tensor(clamped_ids, dtype=torch.long, device=self.device)
                loop_embs = model.loop_step_emb(loop_idx_tensor)

                states: list[torch.Tensor] = [w] if collect_states else []
                sa_weights: list[torch.Tensor] = []
                ca_weights: list[torch.Tensor] = []

                # Optional DLA bookkeeping for a single target slot (lane, bit)
                dla_slot = None
                dla_items: list[dict[str, Any]] = []
                dla_embed_v: torch.Tensor | None = None
                dla_bias_v: torch.Tensor | None = None
                if collect_dla_for is not None:
                    d_lane, d_bit = collect_dla_for
                    dla_slot = d_lane * 32 + d_bit
                    dla_embed_v = w[0, dla_slot, :].float().clone()
                    dla_bias_v = torch.zeros(model.config.d_model, dtype=torch.float32, device=self.device)

                for step_idx in range(loops):
                    clamped_t = clamped_ids[step_idx]

                    if step_idx > 0:
                        w = w + w0_reinj
                        if dla_slot is not None:
                            dla_items.append(
                                {
                                    "loop": step_idx,
                                    "sublayer": -1,
                                    "kind": "reinj",
                                    "head": -1,
                                    "label": f"L{step_idx:02d}.reinj",
                                    "vec": w0_reinj[0, dla_slot, :].float().clone(),
                                }
                            )

                    le_vec = loop_embs[step_idx].view(1, 1, -1)
                    w = w + le_vec
                    if dla_slot is not None:
                        dla_items.append(
                            {
                                "loop": step_idx,
                                "sublayer": -1,
                                "kind": "loop_emb",
                                "head": -1,
                                "label": f"L{step_idx:02d}.loop_emb",
                                "vec": loop_embs[step_idx].float().clone(),
                            }
                        )

                    # Apply slot interventions at entry of loop step_idx
                    for siv in norm_slot_ivs:
                        if siv["loop_start"] <= step_idx <= siv["loop_end"]:
                            mode = siv["mode"]
                            s_idx = siv["slots"]
                            if mode == "freeze":
                                if siv["frozen_snap"] is None:
                                    siv["frozen_snap"] = w[:, s_idx, :].detach().clone()
                                else:
                                    w = w.clone()
                                    w[:, s_idx, :] = siv["frozen_snap"]
                            elif mode == "zero":
                                w = w.clone()
                                w[:, s_idx, :] = 0.0
                            elif mode == "scale":
                                w = w.clone()
                                w[:, s_idx, :] = w[:, s_idx, :] * siv["scale"]
                            elif mode == "noise":
                                if siv["sigma"] != 0.0:
                                    gen = torch.Generator(device="cpu").manual_seed(
                                        siv["seed"] + step_idx * 97
                                    )
                                    noise = torch.randn(
                                        (1, len(s_idx), model.config.d_model),
                                        generator=gen,
                                        dtype=torch.float32,
                                    ).to(device=w.device, dtype=w.dtype)
                                    w = w.clone()
                                    w[:, s_idx, :] = w[:, s_idx, :] + siv["sigma"] * noise
                            elif mode == "patch_from_donor":
                                d_states = donor_states_by_iv[siv["idx"]]
                                snap_idx = min(2 * step_idx, len(d_states) - 1)
                                w = w.clone()
                                w[:, s_idx, :] = d_states[snap_idx][:, s_idx, :].to(
                                    device=w.device, dtype=w.dtype
                                )

                    for sub_idx, sublayer in enumerate(model.sublayers):
                        # Cross-Attention (S0 only)
                        if sublayer.cross_attn is not None and sublayer.norm_ca is not None:
                            active_ca = [
                                a
                                for a in norm_head_ivs.get((sub_idx, "ca"), [])
                                if a["loop_start"] <= step_idx <= a["loop_end"]
                            ]
                            ca_out, ca_w, ca_ctx = _mha_forward_ext(
                                sublayer.cross_attn,
                                sublayer.norm_ca(w),
                                None,
                                None,
                                precomputed_kv=precomputed_ca_kv,
                                need_weights=collect_weights,
                                head_specs=active_ca or None,
                                calib_means=calib_means.get((sub_idx, "ca")) if calib_means else None,
                                loop_idx=step_idx,
                                clamped_loop_idx=clamped_t,
                                return_ctx=(dla_slot is not None),
                            )
                            w = w + ca_out
                            if collect_weights and ca_w is not None:
                                ca_weights.append(ca_w.detach())
                            if dla_slot is not None and ca_ctx is not None:
                                assert dla_bias_v is not None
                                eff_ctx = ca_ctx
                                if active_ca:
                                    eff_ctx = ca_ctx.clone()
                                    for spec in active_ca:
                                        hh = int(spec["head"])
                                        mm = str(spec["mode"])
                                        if mm == "zero":
                                            eff_ctx[:, hh, :, :] = 0.0
                                        elif mm == "scale":
                                            eff_ctx[:, hh, :, :] *= float(spec["scale"])
                                        elif mm == "mean" and calib_means is not None:
                                            eff_ctx[:, hh, :, :] = (
                                                calib_means[(sub_idx, "ca")][clamped_t, hh]
                                                .to(device=eff_ctx.device, dtype=eff_ctx.dtype)
                                                .unsqueeze(0)
                                            )
                                hc = _project_head_contribs(sublayer.cross_attn, eff_ctx)
                                for h_i in range(n_heads):
                                    dla_items.append(
                                        {
                                            "loop": step_idx,
                                            "sublayer": sub_idx,
                                            "kind": "ca",
                                            "head": h_i,
                                            "label": f"L{step_idx:02d}.S{sub_idx}.CA.H{h_i}",
                                            "vec": hc[0, h_i, dla_slot, :].clone(),
                                        }
                                    )
                                if sublayer.cross_attn.out_proj.bias is not None:
                                    dla_bias_v = dla_bias_v + sublayer.cross_attn.out_proj.bias.float()

                        # Self-Attention
                        active_sa = [
                            a
                            for a in norm_head_ivs.get((sub_idx, "sa"), [])
                            if a["loop_start"] <= step_idx <= a["loop_end"]
                        ]
                        h_sa = sublayer.norm_sa(w)
                        sa_out, sa_w, sa_ctx = _mha_forward_ext(
                            sublayer.self_attn,
                            h_sa,
                            h_sa,
                            h_sa,
                            need_weights=collect_weights,
                            head_specs=active_sa or None,
                            calib_means=calib_means.get((sub_idx, "sa")) if calib_means else None,
                            loop_idx=step_idx,
                            clamped_loop_idx=clamped_t,
                            return_ctx=(dla_slot is not None),
                        )
                        w = w + sa_out
                        if dla_slot is not None and sa_ctx is not None:
                            assert dla_bias_v is not None
                            eff_ctx = sa_ctx
                            if active_sa:
                                eff_ctx = sa_ctx.clone()
                                for spec in active_sa:
                                    hh = int(spec["head"])
                                    mm = str(spec["mode"])
                                    if mm == "zero":
                                        eff_ctx[:, hh, :, :] = 0.0
                                    elif mm == "scale":
                                        eff_ctx[:, hh, :, :] *= float(spec["scale"])
                                    elif mm == "mean" and calib_means is not None:
                                        eff_ctx[:, hh, :, :] = (
                                            calib_means[(sub_idx, "sa")][clamped_t, hh]
                                            .to(device=eff_ctx.device, dtype=eff_ctx.dtype)
                                            .unsqueeze(0)
                                        )
                            hc = _project_head_contribs(sublayer.self_attn, eff_ctx)
                            for h_i in range(n_heads):
                                dla_items.append(
                                    {
                                        "loop": step_idx,
                                        "sublayer": sub_idx,
                                        "kind": "sa",
                                        "head": h_i,
                                        "label": f"L{step_idx:02d}.S{sub_idx}.SA.H{h_i}",
                                        "vec": hc[0, h_i, dla_slot, :].clone(),
                                    }
                                )
                            if sublayer.self_attn.out_proj.bias is not None:
                                dla_bias_v = dla_bias_v + sublayer.self_attn.out_proj.bias.float()

                        # SwiGLU FFN
                        ffn_out = sublayer.ffn(sublayer.norm_ffn(w))
                        w = w + ffn_out
                        if dla_slot is not None:
                            dla_items.append(
                                {
                                    "loop": step_idx,
                                    "sublayer": sub_idx,
                                    "kind": "ffn",
                                    "head": -1,
                                    "label": f"L{step_idx:02d}.S{sub_idx}.FFN",
                                    "vec": ffn_out[0, dla_slot, :].float().clone(),
                                }
                            )

                        # Re-clamp frozen slots after each sublayer during active freeze range
                        for siv in norm_slot_ivs:
                            if siv["mode"] == "freeze" and siv["loop_start"] <= step_idx <= siv["loop_end"]:
                                if siv["frozen_snap"] is not None:
                                    w = w.clone()
                                    w[:, siv["slots"], :] = siv["frozen_snap"]

                        if collect_weights and sa_w is not None:
                            sa_weights.append(sa_w.detach())
                        if collect_states:
                            states.append(w)

                # Readout final state (and optionally all states)
                ro_final = model._readout(w)

        return {
            "loops": loops,
            "states": states,
            "sa_weights": sa_weights,
            "ca_weights": ca_weights,
            "ro_final": ro_final,
            "final_w": w,
            "dla_slot": dla_slot,
            "dla_embed_v": dla_embed_v,
            "dla_bias_v": dla_bias_v,
            "dla_items": dla_items,
        }

    # -----------------------------------------------------------------------
    # Public RPC methods
    # -----------------------------------------------------------------------

    def ping(self) -> dict[str, Any]:
        return {
            "device": str(self.device),
            "device_name": (
                torch.cuda.get_device_name(self.device) if self.device.type == "cuda" else "CPU"
            ),
            "precision": self.default_precision,
            "ckpt": str(self.ckpt_path),
            "ready": True,
            "num_params": int(self.meta["num_params"]),
            "d_model": int(self.meta["d_model"]),
            "n_heads": int(self.meta["n_heads"]),
            "num_loops": int(self.meta["num_loops"]),
            "load_elapsed_ms": round(self.load_elapsed_ms, 2),
        }

    def step_neural(self, params: dict[str, Any]) -> dict[str, Any]:
        req = params["request"]
        precision = self._effective_precision(params.get("precision"))
        shadow_resp = _shadow_window_response(req)

        if self.device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()

        pc_base, insts, rs1_vals, rs2_vals = self._req_to_tensors(req)
        with torch.no_grad():
            ctx_mgr = (
                torch.amp.autocast("cuda", dtype=torch.float16)
                if (precision == "fp16" and self.device.type == "cuda")
                else _NullContext()
            )
            with ctx_mgr:
                out: LainVW4Output = self.model(
                    pc_base, insts, rs1_vals, rs2_vals, return_states=False
                )

        if self.device.type == "cuda":
            torch.cuda.synchronize()
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        resp = _decode_window_response(
            out.alu_out_logits[0],
            out.mem_wdata_logits[0],
            out.commit_logits[0],
            out.rd_we_logits[0],
            out.mem_op_logits[0],
            out.next_pc_logits[0],
            out.halt_logit[0],
            out.fwd_rs1_logits[0],
            out.fwd_rs2_logits[0],
            shadow_resp=shadow_resp,
        )
        min_margin = _compute_min_margin(
            out.alu_out_logits[0],
            out.mem_wdata_logits[0],
            out.commit_logits[0],
            out.rd_we_logits[0],
            out.mem_op_logits[0],
            out.next_pc_logits[0],
            out.halt_logit[0],
            shadow_resp,
        )
        return {
            "response": resp,
            "min_margin": float(min_margin),
            "elapsed_ms": round(elapsed_ms, 3),
        }

    def _readout_all_states(self, states: list[torch.Tensor]) -> dict[str, torch.Tensor]:
        """Batch-apply final_norm + readout heads across all H = 2*T+1 working states."""
        stacked = torch.cat(states, dim=0)  # [H, 172, D]
        with torch.no_grad():
            ro = self.model._readout(stacked.float() if stacked.dtype == torch.float16 else stacked)
        return {
            "alu_logits": ro[0].float(),        # [H, 4, 32]
            "mem_wdata_logits": ro[1].float(),  # [H, 4, 32]
            "commit_logits": ro[2].float(),     # [H, 4]
            "rd_we_logits": ro[3].float(),      # [H, 4]
            "mem_op_logits": ro[4].float(),     # [H, 4, 9]
            "next_pc_logits": ro[5].float(),    # [H, 32]
            "halt_logits": ro[6].float(),       # [H]
            "fwd_rs1_logits": ro[7].float(),    # [H, 4, 4]
            "fwd_rs2_logits": ro[8].float(),    # [H, 4, 4]
        }

    def probe_window(self, params: dict[str, Any]) -> tuple[dict[str, Any], bytes]:
        window_idx = int(params.get("window_idx", 0))
        req = params["request"]
        fast_response = params.get("fast_response")
        precision = self._effective_precision(params.get("precision"))
        top_k_attn = int(params.get("top_k_attn", 6))
        attn_threshold = float(params.get("attn_threshold", 0.05))
        intervention = params.get("intervention")
        compare_with_clean = bool(params.get("compare_with_clean", True))

        trained_loops = int(self.model.config.num_loops)
        has_intervention = intervention is not None
        req_loops = (
            int(intervention.get("num_loops", trained_loops))
            if (has_intervention and intervention.get("num_loops") is not None)
            else trained_loops
        )
        eff_loops = max(1, min(req_loops, MAX_ALLOWED_LOOPS))
        has_structural_iv = bool(
            has_intervention
            and (
                len(intervention.get("head_ablations") or []) > 0
                or len(intervention.get("slot_interventions") or []) > 0
            )
        )

        if self.device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()

        shadow_resp = _shadow_window_response(req)
        disasms = _disassemble_window(req["pc_base"], req["insts"])

        # Primary run (intervened if intervention provided, else clean)
        main_run = self._run_forward(
            req,
            num_loops=eff_loops,
            precision=precision,
            intervention=intervention if has_intervention else None,
            collect_weights=True,
            collect_states=True,
        )
        main_states = main_run["states"]  # list of H tensors [1, 172, D]
        main_ro = self._readout_all_states(main_states)
        num_h = len(main_states)

        main_resp = _decode_window_response(
            main_ro["alu_logits"][-1],
            main_ro["mem_wdata_logits"][-1],
            main_ro["commit_logits"][-1],
            main_ro["rd_we_logits"][-1],
            main_ro["mem_op_logits"][-1],
            main_ro["next_pc_logits"][-1],
            main_ro["halt_logits"][-1],
            main_ro["fwd_rs1_logits"][-1],
            main_ro["fwd_rs2_logits"][-1],
            shadow_resp=shadow_resp,
        )

        # Clean baseline run when comparing an intervention
        clean_resp = main_resp
        intervened_resp: dict[str, Any] | None = None
        clean_ro: dict[str, torch.Tensor] | None = None
        clean_states_stacked: torch.Tensor | None = None
        diff_summary: dict[str, Any] | None = None

        if has_intervention:
            intervened_resp = main_resp
            if compare_with_clean:
                # If head/slot interventions exist, match loop count so diff isolates them cleanly.
                # If only num_loops differs, compare against the canonical trained_loops clean run.
                clean_loops = eff_loops if has_structural_iv else trained_loops
                clean_run = self._run_forward(
                    req,
                    num_loops=clean_loops,
                    precision=precision,
                    intervention=None,
                    collect_weights=False,
                    collect_states=True,
                )
                c_ro_raw = self._readout_all_states(clean_run["states"])
                clean_resp = _decode_window_response(
                    c_ro_raw["alu_logits"][-1],
                    c_ro_raw["mem_wdata_logits"][-1],
                    c_ro_raw["commit_logits"][-1],
                    c_ro_raw["rd_we_logits"][-1],
                    c_ro_raw["mem_op_logits"][-1],
                    c_ro_raw["next_pc_logits"][-1],
                    c_ro_raw["halt_logits"][-1],
                    c_ro_raw["fwd_rs1_logits"][-1],
                    c_ro_raw["fwd_rs2_logits"][-1],
                    shadow_resp=shadow_resp,
                )
                c_states = torch.cat(clean_run["states"], dim=0).float()  # [H_c, 172, D]
                h_c = c_states.shape[0]
                if h_c == num_h:
                    clean_ro = c_ro_raw
                    clean_states_stacked = c_states
                elif h_c < num_h:
                    pad_n = num_h - h_c
                    clean_states_stacked = torch.cat(
                        [c_states, c_states[-1:].expand(pad_n, -1, -1)], dim=0
                    )
                    clean_ro = {
                        k: torch.cat([v, v[-1:].expand(pad_n, *v.shape[1:])], dim=0)
                        for k, v in c_ro_raw.items()
                    }
                else:
                    clean_states_stacked = c_states[:num_h]
                    clean_ro = {k: v[:num_h] for k, v in c_ro_raw.items()}

        # Parity check (probe clean vs fast_response vs shadow_response)
        probe_vs_shadow = _diff_responses(clean_resp, shadow_resp)
        if fast_response is not None:
            probe_vs_fast = _diff_responses(clean_resp, fast_response)
            fast_vs_shadow = _diff_responses(fast_response, shadow_resp)
        else:
            probe_vs_fast = []
            fast_vs_shadow = []

        if probe_vs_shadow or fast_vs_shadow:
            parity_status = "SHADOW_MISMATCH"
        elif probe_vs_fast:
            parity_status = "PRECISION_DRIFT"
        else:
            parity_status = "PARITY_EXACT"

        # Stack working states: [H, 172, D]
        main_states_stacked = torch.cat(main_states, dim=0).float()
        resid_norm_t = main_states_stacked.norm(dim=-1)  # [H, 172]
        step_delta_t = torch.zeros_like(resid_norm_t)
        if num_h > 1:
            step_delta_t[1:] = (main_states_stacked[1:] - main_states_stacked[:-1]).norm(dim=-1)

        # Pull logits to numpy [H, ...]
        alu_np = main_ro["alu_logits"].cpu().numpy().astype("<f4")
        mw_np = main_ro["mem_wdata_logits"].cpu().numpy().astype("<f4")
        commit_np = main_ro["commit_logits"].cpu().numpy().astype("<f4")
        rd_we_np = main_ro["rd_we_logits"].cpu().numpy().astype("<f4")
        npc_np = main_ro["next_pc_logits"].cpu().numpy().astype("<f4")
        halt_np = main_ro["halt_logits"].cpu().numpy().astype("<f4")
        fwd1_np = main_ro["fwd_rs1_logits"].cpu().numpy().astype("<f4")
        fwd2_np = main_ro["fwd_rs2_logits"].cpu().numpy().astype("<f4")
        resid_norm_np = resid_norm_t.cpu().numpy().astype("<f4")
        step_delta_np = step_delta_t.cpu().numpy().astype("<f4")

        # Reference targets for confidence & convergence (shadow where valid, else final pred)
        ref_alu_bits = np.zeros((WINDOW_WIDTH, 32), dtype=bool)
        for w in range(WINDOW_WIDTH):
            val = int(shadow_resp["alu_out"][w]) if shadow_resp["alu_out_valid"][w] else int(clean_resp["alu_out"][w])
            for b in range(32):
                ref_alu_bits[w, b] = bool((val >> b) & 1)
        ref_npc_bits = np.array(
            [bool((int(shadow_resp["next_pc"]) >> b) & 1) for b in range(32)], dtype=bool
        )
        ref_commit = np.array([bool(x) for x in shadow_resp["commit"]], dtype=bool)
        ref_fwd1 = np.array([int(x) for x in shadow_resp["fwd_rs1"]], dtype=np.int64)
        ref_fwd2 = np.array([int(x) for x in shadow_resp["fwd_rs2"]], dtype=np.int64)
        ref_halt = bool(shadow_resp["halt"])

        # Convergence summary
        alu_preds_bool = alu_np > 0.0
        alu_first_c, alu_final_s = _compute_bit_convergence(alu_preds_bool, ref_alu_bits)
        lane_final_s = [
            -1 if any(x < 0 for x in alu_final_s[w]) else max(alu_final_s[w])
            for w in range(WINDOW_WIDTH)
        ]
        commit_final_s = [
            _compute_1d_final_stable((commit_np[:, w] > 0.0) == ref_commit[w])
            for w in range(WINDOW_WIDTH)
        ]
        npc_preds_bool = npc_np > 0.0
        npc_bit_stable = [
            _compute_1d_final_stable(npc_preds_bool[:, b] == ref_npc_bits[b]) for b in range(32)
        ]
        npc_final_s = -1 if any(x < 0 for x in npc_bit_stable) else max(npc_bit_stable)

        # slot_confidence: [H, 172] & slot_convergence: [172]
        slot_conf = np.zeros((num_h, TOTAL_WORK_SLOTS), dtype="<f4")
        slot_conv = np.full((TOTAL_WORK_SLOTS,), -1.0, dtype="<f4")

        alu_signs = np.where(ref_alu_bits, 1.0, -1.0).astype("<f4")  # [4, 32]
        slot_conf[:, :N_BIT_TOKENS] = (alu_np * alu_signs[None, :, :]).reshape(num_h, N_BIT_TOKENS)
        for w in range(WINDOW_WIDTH):
            for b in range(32):
                slot_conv[w * 32 + b] = float(alu_final_s[w][b])

        off_c = N_BIT_TOKENS
        for w in range(WINDOW_WIDTH):
            c0_idx = off_c + w * CTRL_PER_LANE
            c1_idx = c0_idx + 1
            slot_conf[:, c0_idx] = commit_np[:, w]  # raw logit per spec
            slot_conf[:, c1_idx] = fwd1_np[:, w, :].max(axis=-1)
            slot_conv[c0_idx] = float(commit_final_s[w])
            sb_match = (fwd1_np[:, w, :].argmax(axis=-1) == ref_fwd1[w]) & (
                fwd2_np[:, w, :].argmax(axis=-1) == ref_fwd2[w]
            )
            slot_conv[c1_idx] = float(_compute_1d_final_stable(sb_match))

        off_p = off_c + N_CTRL_TOKENS
        npc_signs = np.where(ref_npc_bits, 1.0, -1.0).astype("<f4")
        slot_conf[:, off_p : off_p + N_PC_TOKENS] = npc_np * npc_signs[None, :]
        for b in range(32):
            slot_conv[off_p + b] = float(npc_bit_stable[b])

        off_g = off_p + N_PC_TOKENS
        slot_conf[:, off_g] = halt_np  # raw logit per spec
        slot_conv[off_g] = float(_compute_1d_final_stable((halt_np > 0.0) == ref_halt))

        # slot_attribution: [172] fast gradient-free logit-direction delta (final - initial)
        slot_attr = np.zeros((TOTAL_WORK_SLOTS,), dtype="<f4")
        slot_attr[:N_BIT_TOKENS] = (alu_np[-1] - alu_np[0]).reshape(N_BIT_TOKENS)
        for w in range(WINDOW_WIDTH):
            c0_idx = off_c + w * CTRL_PER_LANE
            c1_idx = c0_idx + 1
            slot_attr[c0_idx] = commit_np[-1, w] - commit_np[0, w]
            p1 = int(fwd1_np[-1, w].argmax())
            slot_attr[c1_idx] = fwd1_np[-1, w, p1] - fwd1_np[0, w, p1]
        slot_attr[off_p : off_p + N_PC_TOKENS] = npc_np[-1] - npc_np[0]
        slot_attr[off_g] = halt_np[-1] - halt_np[0]
        # Global scratch slots G_1..G_3: residual drift magnitude
        for g in range(1, GLOBAL_CTRL_SLOTS):
            slot_attr[off_g + g] = float((main_states_stacked[-1, off_g + g] - main_states_stacked[0, off_g + g]).norm().item())

        # Attention edges extraction
        sa_meta, sa_w = _extract_topk_edges_sa(main_run["sa_weights"], top_k_attn, attn_threshold)
        ca_meta, ca_w = _extract_topk_edges_ca(main_run["ca_weights"], top_k_attn, attn_threshold)

        arrays: list[tuple[str, np.ndarray]] = [
            ("alu_logits", alu_np),
            ("mem_wdata_logits", mw_np),
            ("commit_logits", commit_np),
            ("rd_we_logits", rd_we_np),
            ("next_pc_logits", npc_np),
            ("halt_logits", halt_np),
            ("fwd_rs1_logits", fwd1_np),
            ("fwd_rs2_logits", fwd2_np),
            ("resid_norm", resid_norm_np),
            ("step_delta", step_delta_np),
            ("slot_confidence", slot_conf),
            ("slot_convergence", slot_conv),
            ("slot_attribution", slot_attr),
            ("sa_edges_meta", sa_meta),
            ("sa_edges_weight", sa_w),
            ("ca_edges_meta", ca_meta),
            ("ca_edges_weight", ca_w),
        ]

        if has_intervention and compare_with_clean and clean_ro is not None and clean_states_stacked is not None:
            clean_alu_np = clean_ro["alu_logits"].cpu().numpy().astype("<f4")
            clean_commit_np = clean_ro["commit_logits"].cpu().numpy().astype("<f4")
            diff_resid_np = (main_states_stacked - clean_states_stacked).norm(dim=-1).cpu().numpy().astype("<f4")
            diff_alu_np = (alu_np - clean_alu_np).astype("<f4")

            arrays.extend(
                [
                    ("clean_alu_logits", clean_alu_np),
                    ("clean_commit_logits", clean_commit_np),
                    ("diff_resid_norm", diff_resid_np),
                    ("diff_alu_logits", diff_alu_np),
                ]
            )

            # Compute diff_summary between clean_resp and intervened_resp
            assert intervened_resp is not None
            lanes_changed = []
            flipped_total = 0
            first_diff: dict[str, Any] | None = None
            for w in range(WINDOW_WIDTH):
                c_val = int(clean_resp["alu_out"][w]) & 0xFFFFFFFF
                i_val = int(intervened_resp["alu_out"][w]) & 0xFFFFFFFF
                xor_v = c_val ^ i_val
                lane_flipped = bin(xor_v).count("1")
                flipped_total += lane_flipped
                ctrl_changed = (
                    bool(clean_resp["commit"][w]) != bool(intervened_resp["commit"][w])
                    or bool(clean_resp["rd_we"][w]) != bool(intervened_resp["rd_we"][w])
                    or clean_resp["mem_op"][w] != intervened_resp["mem_op"][w]
                )
                lanes_changed.append(bool(xor_v != 0 or ctrl_changed))
                if first_diff is None and xor_v != 0:
                    for b in range(32):
                        if (xor_v >> b) & 1:
                            c_bits = clean_alu_np[:, w, b] > 0.0
                            i_bits = alu_np[:, w, b] > 0.0
                            diff_h = np.flatnonzero(c_bits != i_bits)
                            h_idx = int(diff_h[0]) if diff_h.size > 0 else (num_h - 1)
                            first_diff = {
                                "lane": w,
                                "bit": b,
                                "half_step": h_idx,
                                "clean_bit": int((c_val >> b) & 1),
                                "intervened_bit": int((i_val >> b) & 1),
                                "clean_margin": float(clean_alu_np[-1, w, b]),
                                "intervened_margin": float(alu_np[-1, w, b]),
                            }
                            break

            diff_summary = {
                "lanes_changed": lanes_changed,
                "first_diff": first_diff,
                "flipped_bits_total": int(flipped_total),
            }

        if self.device.type == "cuda":
            torch.cuda.synchronize()
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        header: dict[str, Any] = {
            "window_idx": window_idx,
            "request": {
                "pc_base": int(req["pc_base"]) & 0xFFFFFFFF,
                "insts": [int(x) & 0xFFFFFFFF for x in req["insts"]],
                "rs1_vals": [int(x) & 0xFFFFFFFF for x in req["rs1_vals"]],
                "rs2_vals": [int(x) & 0xFFFFFFFF for x in req["rs2_vals"]],
            },
            "disasms": disasms,
            "num_loops": eff_loops,
            "num_half_steps": num_h,
            "precision": precision,
            "device": str(self.device),
            "elapsed_ms": round(elapsed_ms, 3),
            "parity": {
                "status": parity_status,
                "probe_vs_fast_diffs": probe_vs_fast,
                "probe_vs_shadow_diffs": probe_vs_shadow,
                "fast_vs_shadow_diffs": fast_vs_shadow,
            },
            "clean_response": clean_resp,
            "shadow_response": shadow_resp,
            "intervened_response": intervened_resp,
            "convergence": {
                "alu_first_correct": alu_first_c,
                "alu_final_stable": alu_final_s,
                "lane_final_stable": lane_final_s,
                "commit_final_stable": commit_final_s,
                "next_pc_final_stable": npc_final_s,
            },
            "diff_summary": diff_summary,
        }

        packet = pack_lvop_packet(header, arrays)
        return (
            {
                "window_idx": window_idx,
                "num_loops": eff_loops,
                "num_half_steps": num_h,
                "sa_edge_count": int(sa_meta.shape[0]),
                "ca_edge_count": int(ca_meta.shape[0]),
                "parity_status": parity_status,
                "elapsed_ms": round(elapsed_ms, 3),
                "packet_bytes": len(packet),
            },
            packet,
        )

    def probe_dla(self, params: dict[str, Any]) -> dict[str, Any]:
        req = params["request"]
        lane = int(params["lane"])
        bit = int(params["bit"])
        intervention = params.get("intervention")
        precision = self._effective_precision(params.get("precision"))
        trained_loops = int(self.model.config.num_loops)
        loops = (
            max(1, min(int(intervention.get("num_loops", trained_loops)), MAX_ALLOWED_LOOPS))
            if (intervention and intervention.get("num_loops") is not None)
            else trained_loops
        )

        # Run in fp32 for exact linearized LayerNorm reconstruction (< 1e-4)
        res = self._run_forward(
            req,
            num_loops=loops,
            precision="fp32" if precision == "fp16" else precision,
            intervention=intervention,
            collect_weights=False,
            collect_states=False,
            collect_dla_for=(lane, bit),
        )
        slot = res["dla_slot"]
        assert slot is not None
        x_final = res["final_w"][0, slot, :].float()
        final_logit = float(res["ro_final"][0][0, lane, bit].float().item())

        ln = self.model.final_norm
        assert isinstance(ln, nn.LayerNorm)
        mean_x = x_final.mean()
        var_x = (x_final - mean_x).pow(2).mean()
        inv_std = torch.rsqrt(var_x + ln.eps)

        w_out = self.model.bit_head.weight[0].float()
        b_out = self.model.bit_head.bias[0].float()
        u_vec = w_out * ln.weight.float()
        bias_const = float((w_out * ln.bias.float()).sum().item() + b_out.item())

        def _dla_val(vec: torch.Tensor) -> float:
            centered = vec - vec.mean()
            return float((torch.dot(u_vec, centered) * inv_std).item())

        components: list[dict[str, Any]] = []
        by_loop_sum = [0.0 for _ in range(loops)]

        embed_val = _dla_val(res["dla_embed_v"])
        components.append(
            {
                "loop": -1,
                "sublayer": -1,
                "kind": "embed",
                "head": -1,
                "label": "w0.embed",
                "value": embed_val,
            }
        )

        for item in res["dla_items"]:
            val = _dla_val(item["vec"])
            lp = int(item["loop"])
            if 0 <= lp < loops:
                by_loop_sum[lp] += val
            components.append(
                {
                    "loop": lp,
                    "sublayer": int(item["sublayer"]),
                    "kind": str(item["kind"]),
                    "head": int(item["head"]),
                    "label": str(item["label"]),
                    "value": val,
                }
            )

        bias_val = bias_const + _dla_val(res["dla_bias_v"])
        components.append(
            {
                "loop": -1,
                "sublayer": -1,
                "kind": "bias",
                "head": -1,
                "label": "readout.bias",
                "value": bias_val,
            }
        )

        total_sum = sum(c["value"] for c in components)
        recon_err = abs(total_sum - final_logit)

        return {
            "lane": lane,
            "bit": bit,
            "final_logit": final_logit,
            "recon_err": recon_err,
            "components": components,
            "by_loop_sum": by_loop_sum,
        }

    def probe_attn_slice(self, params: dict[str, Any]) -> tuple[dict[str, Any], bytes]:
        req = params["request"]
        half_step = int(params["half_step"])
        kind = str(params["kind"]).lower()
        head = int(params["head"])
        intervention = params.get("intervention")
        precision = self._effective_precision(params.get("precision"))
        trained_loops = int(self.model.config.num_loops)
        loops = (
            max(1, min(int(intervention.get("num_loops", trained_loops)), MAX_ALLOWED_LOOPS))
            if (intervention and intervention.get("num_loops") is not None)
            else trained_loops
        )

        if kind not in ("sa", "ca"):
            raise ValueError(f"Invalid attention kind: {kind}")
        if not (0 <= head < int(self.model.config.n_heads)):
            raise ValueError(f"Head index out of range: {head}")

        res = self._run_forward(
            req,
            num_loops=loops,
            precision=precision,
            intervention=intervention,
            collect_weights=True,
            collect_states=False,
        )

        if kind == "sa":
            # Accept either 1-based half_step (1..2*T) or 0-based (0..2*T-1)
            idx = half_step - 1 if half_step >= 1 else 0
            idx = max(0, min(idx, len(res["sa_weights"]) - 1))
            mat = res["sa_weights"][idx][0, head].float().cpu().numpy().astype("<f4")  # [172, 172]
            shape = [TOTAL_WORK_SLOTS, TOTAL_WORK_SLOTS]
        else:
            # CA runs on S0 of each loop t in 0..T-1
            if half_step >= 1:
                loop_idx = (half_step - 1) // 2
            else:
                loop_idx = 0
            loop_idx = max(0, min(loop_idx, len(res["ca_weights"]) - 1))
            mat = res["ca_weights"][loop_idx][0, head].float().cpu().numpy().astype("<f4")  # [172, 128]
            shape = [TOTAL_WORK_SLOTS, N_BIT_TOKENS]

        raw = np.ascontiguousarray(mat, dtype="<f4").tobytes()
        return {"kind": kind, "head": head, "half_step": half_step, "shape": shape}, raw

    def dispatch(self, method: str, params: dict[str, Any] | None) -> tuple[dict[str, Any], bytes]:
        p = params or {}
        if method == "ping":
            return self.ping(), b""
        if method == "step_neural":
            return self.step_neural(p), b""
        if method == "probe_window":
            return self.probe_window(p)
        if method == "probe_dla":
            return self.probe_dla(p), b""
        if method == "probe_attn_slice":
            return self.probe_attn_slice(p)
        raise ValueError(f"Unknown RPC method: {method}")


class _NullContext:
    def __enter__(self) -> None:
        return None

    def __exit__(self, *args: Any) -> None:
        return None


def _write_response(
    out_buf: Any,
    req_id: Any,
    ok: bool,
    result: dict[str, Any] | None = None,
    binary: bytes = b"",
    error: str | None = None,
) -> None:
    payload: dict[str, Any] = {
        "id": req_id,
        "ok": ok,
        "binary_len": len(binary),
    }
    if ok:
        payload["result"] = result if result is not None else {}
    else:
        payload["error"] = error or "unknown error"
    line = (json.dumps(payload, separators=(",", ":"), ensure_ascii=False) + "\n").encode("utf-8")
    out_buf.write(line)
    if binary:
        out_buf.write(binary)
    out_buf.flush()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Lain-V Observatory Neural Probe Worker")
    parser.add_argument("--ckpt", default=DEFAULT_CKPT, help="Path to frozen W=4 checkpoint")
    parser.add_argument("--device", default="auto", choices=("auto", "cuda", "cpu"))
    parser.add_argument("--precision", default="fp32", choices=("fp32", "fp16"))
    parser.add_argument("--calib-n", type=int, default=DEFAULT_CALIB_N)
    parser.add_argument("--preload-calib", action="store_true")
    args = parser.parse_args(argv)

    engine = ObservatoryProbeEngine(
        ckpt_path=args.ckpt,
        device=args.device,
        precision=args.precision,
        calib_n=args.calib_n,
        preload_calib=args.preload_calib,
    )
    info = engine.ping()
    print(
        f"[observatory_probe] ready device={info['device']} ({info['device_name']}) "
        f"precision={info['precision']} params={info['num_params']} load_ms={info['load_elapsed_ms']}",
        file=sys.stderr,
        flush=True,
    )

    in_buf = sys.stdin.buffer
    out_buf = sys.stdout.buffer
    while True:
        raw_line = in_buf.readline()
        if not raw_line:
            break
        raw_line = raw_line.strip()
        if not raw_line:
            continue
        req_id: Any = None
        try:
            msg = json.loads(raw_line.decode("utf-8"))
            req_id = msg.get("id")
            method = str(msg.get("method", ""))
            params = msg.get("params") or {}
            result, binary = engine.dispatch(method, params)
            _write_response(out_buf, req_id, True, result=result, binary=binary)
        except Exception as exc:
            _write_response(out_buf, req_id, False, error=f"{type(exc).__name__}: {exc}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
