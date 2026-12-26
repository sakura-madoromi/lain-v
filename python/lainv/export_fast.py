"""Export frozen Lain-V W=4 CPU & Radix-4 MDU checkpoints to flat 64-byte-aligned .lainv binary packs.

Supports:
- `fp16`  : W16A16 (FP16 linear weights, FP32 norms/biases/scales)
- `w8a16` : Per-channel symmetric INT8 linear weights + FP16 row scales (2.31 MB total -> both fit in 4 MB L2!)
- Pre-baked instruction Cross-Attention KV lookup tables (`ca_k_table`, `ca_v_table`) and reinjection tables,
  eliminating instruction encoding, CA K/V projection, and reinjection GEMMs at runtime!
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import struct

import numpy as np
import torch

from lainv.model.mdu_core import LainVMduCore, load_mdu_core
from lainv.run_elf_w4 import load_w4_core
from lainv.model.core_w4 import LainVW4Core


def _quantize_linear_w8a16(w_f32: torch.Tensor) -> tuple[np.ndarray, np.ndarray]:
    """Row-wise symmetric INT8 quantization with exact FP32 per-row scales: w ≈ q.float() * scale[:, None]."""
    assert w_f32.ndim == 2
    max_abs = w_f32.abs().amax(dim=1).clamp_min(1e-8)
    scale = (max_abs / 127.0).to(torch.float32)
    q = torch.clamp(torch.round(w_f32 / scale.unsqueeze(1)), -127, 127).to(torch.int8)
    return q.cpu().numpy(), scale.cpu().numpy()


def _write_lainv_pack(
    out_path: Path,
    magic: bytes,
    quant_mode: str,
    config: dict[str, object],
    tensors: list[tuple[str, np.ndarray]],
) -> dict[str, object]:
    assert len(magic) == 8
    qcode = 0 if quant_mode == "fp16" else 1
    meta_entries: list[dict[str, object]] = []
    blobs: list[bytes] = []
    cur_off = 0
    for name, arr in tensors:
        arr_c = np.ascontiguousarray(arr)
        raw = arr_c.tobytes()
        dtype_str = {
            np.dtype("float32"): "f32",
            np.dtype("float16"): "f16",
            np.dtype("int8"): "i8",
        }[arr_c.dtype]
        meta_entries.append(
            {
                "name": name,
                "dtype": dtype_str,
                "shape": list(arr_c.shape),
                "offset": cur_off,
                "nbytes": len(raw),
            }
        )
        pad = (64 - (len(raw) % 64)) % 64
        blobs.append(raw + (b"\x00" * pad))
        cur_off += len(raw) + pad

    header_obj = {"config": config, "quant_mode": quant_mode, "tensors": meta_entries}
    header_json = json.dumps(header_obj, separators=(",", ":")).encode("utf-8")
    prefix = magic + struct.pack("<IIII", 1, qcode, len(meta_entries), len(header_json))
    header_pad = (64 - ((len(prefix) + len(header_json)) % 64)) % 64

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("wb") as f:
        f.write(prefix)
        f.write(header_json)
        f.write(b"\x00" * header_pad)
        for b in blobs:
            f.write(b)

    total_bytes = out_path.stat().st_size
    return {"path": str(out_path), "quant_mode": quant_mode, "tensors": len(meta_entries), "bytes": total_bytes}


def _add_linear(
    tensors: list[tuple[str, np.ndarray]],
    prefix: str,
    weight: torch.Tensor,
    bias: torch.Tensor | None,
    quant_mode: str,
) -> None:
    wf = weight.detach().float().cpu()
    if quant_mode == "w8a16":
        q, s = _quantize_linear_w8a16(wf)
        tensors.append((f"{prefix}_w", q))
        tensors.append((f"{prefix}_s", s))
    else:
        tensors.append((f"{prefix}_w", wf.to(torch.float16).numpy()))
    if bias is not None:
        tensors.append((f"{prefix}_b", bias.detach().float().cpu().numpy()))


@torch.no_grad()
def export_w4_cpu(ckpt_path: str | Path, out_path: str | Path, quant_mode: str = "fp16") -> dict[str, object]:
    model: LainVW4Core = load_w4_core(ckpt_path, torch.device("cpu"))
    cfg = model.config
    d = cfg.d_model
    n_heads = cfg.n_heads
    head_dim = d // n_heads
    tensors: list[tuple[str, np.ndarray]] = []

    # 1. Pre-bake Cross-Attention K & V lookup tables for all (lane 0..3, bit 0..31, val 0..1) -> [4, 32, 2, D]
    e_bitpos = model.inst_bit_pos_norm(model.inst_bit_pos_emb.weight)  # [64, d_bit]
    e_pos = model.inst_pos_norm(model.inst_pos_emb.weight)             # [32, d_pos]
    e_lane = model.inst_lane_norm(model.inst_lane_emb.weight)          # [4, d_lane]
    ca = model.sublayers[0].cross_attn
    assert ca is not None and ca.k_norm is not None

    ca_k_table = torch.empty((4, 32, 2, d), dtype=torch.float32)
    ca_v_table = torch.empty((4, 32, 2, d), dtype=torch.float32)
    for w in range(4):
        for p in range(32):
            for b in range(2):
                tok = torch.cat([e_bitpos[p * 2 + b], e_pos[p], e_lane[w]], dim=0).view(1, 1, d)
                k = ca.k_proj(tok).view(1, 1, n_heads, head_dim)
                k = ca.k_norm(k).view(d)
                v = ca.v_proj(tok).view(d)
                ca_k_table[w, p, b] = k
                ca_v_table[w, p, b] = v
    tensors.append(("ca_k_table", ca_k_table.to(torch.float16).numpy()))
    tensors.append(("ca_v_table", ca_v_table.to(torch.float16).numpy()))

    # 2. Pre-bake Working State embeddings + Linear Reinjection tables (eliminates reinjection GEMM!)
    w_bit_state = model.bit_state_emb.weight.detach().float()                         # [8, D]
    w_pos_lane = (
        model.work_bit_pos_emb.weight.detach().float().unsqueeze(0)
        + model.work_lane_emb.weight.detach().float().unsqueeze(1)
    )                                                                                 # [4, 32, D]
    w_ctrl_init = model.ctrl_lane_init.detach().float().view(8, d)                    # [8, D]
    w_pc_bit = model.pc_bit_emb.weight.detach().float()                               # [2, D]
    w_pc_pos = model.pc_pos_emb.weight.detach().float()                               # [32, D]
    w_glob_init = model.global_ctrl_init.detach().float().view(4, d)                  # [4, D]

    def _reinj(x: torch.Tensor) -> torch.Tensor:
        return model.reinjection_proj(x) * model.reinjection_gate.view(1, d)

    tensors.append(("w_bit_state", w_bit_state.to(torch.float16).numpy()))
    tensors.append(("w_pos_lane", w_pos_lane.to(torch.float16).numpy()))
    tensors.append(("w_ctrl_init", w_ctrl_init.to(torch.float16).numpy()))
    tensors.append(("w_pc_bit", w_pc_bit.to(torch.float16).numpy()))
    tensors.append(("w_pc_pos", w_pc_pos.to(torch.float16).numpy()))
    tensors.append(("w_glob_init", w_glob_init.to(torch.float16).numpy()))

    tensors.append(("reinj_bit_state", _reinj(w_bit_state).to(torch.float16).numpy()))
    tensors.append(("reinj_pos_lane", _reinj(w_pos_lane.view(-1, d)).view(4, 32, d).to(torch.float16).numpy()))
    tensors.append(("reinj_ctrl", _reinj(w_ctrl_init).to(torch.float16).numpy()))
    tensors.append(("reinj_pc_bit", _reinj(w_pc_bit).to(torch.float16).numpy()))
    tensors.append(("reinj_pc_pos", _reinj(w_pc_pos).to(torch.float16).numpy()))
    tensors.append(("reinj_glob", _reinj(w_glob_init).to(torch.float16).numpy()))

    tensors.append(("loop_step_emb", model.loop_step_emb.weight[: cfg.num_loops].detach().float().to(torch.float16).numpy()))
    tensors.append(("rope2d_cos", model.rope_2d._cos.view(172, head_dim // 2).float().numpy()))
    tensors.append(("rope2d_sin", model.rope_2d._sin.view(172, head_dim // 2).float().numpy()))

    # 3. Sub-layers (0: CA + SA + FFN, 1: SA + FFN)
    inv_sqrt_hd = 1.0 / math.sqrt(head_dim)
    for l_idx, sub in enumerate(model.sublayers):
        if sub.cross_attn is not None and sub.norm_ca is not None:
            tensors.append((f"sub{l_idx}.norm_ca_w", sub.norm_ca.weight.detach().float().numpy()))
            tensors.append((f"sub{l_idx}.norm_ca_b", sub.norm_ca.bias.detach().float().numpy()))
            _add_linear(tensors, f"sub{l_idx}.ca_q", sub.cross_attn.q_proj.weight, sub.cross_attn.q_proj.bias, quant_mode)
            assert sub.cross_attn.q_norm is not None and sub.cross_attn.log_head_scale is not None
            hm = sub.cross_attn.log_head_scale.detach().float().clamp(-2.0, math.log(8.0)).exp().view(n_heads, 1)
            q_scale = (sub.cross_attn.q_norm.weight.detach().float().view(1, head_dim) * hm * inv_sqrt_hd).numpy()
            tensors.append((f"sub{l_idx}.ca_q_scale", q_scale))
            _add_linear(tensors, f"sub{l_idx}.ca_o", sub.cross_attn.out_proj.weight, sub.cross_attn.out_proj.bias, quant_mode)

        tensors.append((f"sub{l_idx}.norm_sa_w", sub.norm_sa.weight.detach().float().numpy()))
        tensors.append((f"sub{l_idx}.norm_sa_b", sub.norm_sa.bias.detach().float().numpy()))
        qkv_w = torch.cat([sub.self_attn.q_proj.weight, sub.self_attn.k_proj.weight, sub.self_attn.v_proj.weight], dim=0)
        qkv_b = torch.cat([sub.self_attn.q_proj.bias, sub.self_attn.k_proj.bias, sub.self_attn.v_proj.bias], dim=0)
        _add_linear(tensors, f"sub{l_idx}.sa_qkv", qkv_w, qkv_b, quant_mode)
        assert sub.self_attn.q_norm is not None and sub.self_attn.k_norm is not None and sub.self_attn.log_head_scale is not None
        hm = sub.self_attn.log_head_scale.detach().float().clamp(-2.0, math.log(8.0)).exp().view(n_heads, 1)
        q_scale = (sub.self_attn.q_norm.weight.detach().float().view(1, head_dim) * hm * inv_sqrt_hd).numpy()
        tensors.append((f"sub{l_idx}.sa_q_scale", q_scale))
        tensors.append((f"sub{l_idx}.sa_k_norm_w", sub.self_attn.k_norm.weight.detach().float().numpy()))
        _add_linear(tensors, f"sub{l_idx}.sa_o", sub.self_attn.out_proj.weight, sub.self_attn.out_proj.bias, quant_mode)

        tensors.append((f"sub{l_idx}.norm_ffn_w", sub.norm_ffn.weight.detach().float().numpy()))
        tensors.append((f"sub{l_idx}.norm_ffn_b", sub.norm_ffn.bias.detach().float().numpy()))
        _add_linear(tensors, f"sub{l_idx}.w12", sub.ffn.w12.weight, sub.ffn.w12.bias, quant_mode)
        _add_linear(tensors, f"sub{l_idx}.w3", sub.ffn.w3.weight, sub.ffn.w3.bias, quant_mode)

    # 4. Final norm + hardware bus heads (always FP32, < 15 KB!)
    tensors.append(("final_norm_w", model.final_norm.weight.detach().float().numpy()))
    tensors.append(("final_norm_b", model.final_norm.bias.detach().float().numpy()))
    tensors.append(("bit_head_w", model.bit_head.weight.detach().float().numpy()))
    tensors.append(("bit_head_b", model.bit_head.bias.detach().float().numpy()))
    tensors.append(("commit_head_w", model.commit_head.weight.detach().float().view(d).numpy()))
    tensors.append(("commit_head_b", model.commit_head.bias.detach().float().view(1).numpy()))
    tensors.append(("rd_we_head_w", model.rd_we_head.weight.detach().float().view(d).numpy()))
    tensors.append(("rd_we_head_b", model.rd_we_head.bias.detach().float().view(1).numpy()))
    tensors.append(("mem_op_head_w", model.mem_op_head.weight.detach().float().numpy()))
    tensors.append(("mem_op_head_b", model.mem_op_head.bias.detach().float().numpy()))
    tensors.append(("next_pc_head_w", model.next_pc_head.weight.detach().float().view(d).numpy()))
    tensors.append(("next_pc_head_b", model.next_pc_head.bias.detach().float().view(1).numpy()))
    tensors.append(("halt_head_w", model.halt_head.weight.detach().float().view(d).numpy()))
    tensors.append(("halt_head_b", model.halt_head.bias.detach().float().view(1).numpy()))

    cfg_dict = {
        "d_model": d,
        "n_heads": n_heads,
        "head_dim": head_dim,
        "d_ff": cfg.d_ff,
        "body_layers": cfg.body_layers,
        "num_loops": cfg.num_loops,
    }
    return _write_lainv_pack(Path(out_path), b"LAINVW4\0", quant_mode, cfg_dict, tensors)


@torch.no_grad()
def export_mdu(ckpt_path: str | Path, out_path: str | Path, quant_mode: str = "fp16") -> dict[str, object]:
    model: LainVMduCore = load_mdu_core(ckpt_path, torch.device("cpu"))
    cfg = model.cfg
    d = cfg.d_model
    n_heads = cfg.n_heads
    head_dim = d // n_heads
    tensors: list[tuple[str, np.ndarray]] = []

    bit_pos_baked = model.bit_pos_norm(model.bit_pos_emb.weight).detach().float()
    tensors.append(("bit_triplet_emb", model.bit_triplet_emb.weight.detach().float().to(torch.float16).numpy()))
    tensors.append(("bit_pos_baked", bit_pos_baked.to(torch.float16).numpy()))
    tensors.append(("ctrl_slot_emb", model.ctrl_slot_emb.weight.detach().float().to(torch.float16).numpy()))
    tensors.append(("phase_emb", model.phase_emb.weight.detach().float().to(torch.float16).numpy()))
    tensors.append(("funct3_emb", model.funct3_emb.weight.detach().float().to(torch.float16).numpy()))
    tensors.append(("flags_emb", model.flags_emb.weight.detach().float().to(torch.float16).numpy()))
    tensors.append(("loop_emb", model.loop_emb.weight[: cfg.num_loops].detach().float().to(torch.float16).numpy()))

    rope = model.body[0].self_attn.rope
    assert rope is not None
    tensors.append(("rope_cos", rope._cos_34_32.view(34, head_dim // 2).float().numpy()))
    tensors.append(("rope_sin", rope._sin_34_32.view(34, head_dim // 2).float().numpy()))

    inv_sqrt_hd = 1.0 / math.sqrt(head_dim)
    for l_idx, layer in enumerate(model.body):
        tensors.append((f"body{l_idx}.norm1_w", layer.norm1.weight.detach().float().numpy()))
        qkv_w = torch.cat([layer.self_attn.q_proj.weight, layer.self_attn.k_proj.weight, layer.self_attn.v_proj.weight], dim=0)
        qkv_b = torch.cat([layer.self_attn.q_proj.bias, layer.self_attn.k_proj.bias, layer.self_attn.v_proj.bias], dim=0)
        _add_linear(tensors, f"body{l_idx}.qkv", qkv_w, qkv_b, quant_mode)
        assert layer.self_attn.q_norm is not None and layer.self_attn.k_norm is not None and layer.self_attn.log_head_scale is not None
        hm = layer.self_attn.log_head_scale.detach().float().clamp(-2.0, math.log(8.0)).exp().view(n_heads, 1)
        q_scale = (layer.self_attn.q_norm.weight.detach().float().view(1, head_dim) * hm * inv_sqrt_hd).numpy()
        tensors.append((f"body{l_idx}.q_scale", q_scale))
        tensors.append((f"body{l_idx}.k_norm_w", layer.self_attn.k_norm.weight.detach().float().numpy()))
        _add_linear(tensors, f"body{l_idx}.o", layer.self_attn.out_proj.weight, layer.self_attn.out_proj.bias, quant_mode)

        tensors.append((f"body{l_idx}.norm2_w", layer.norm2.weight.detach().float().numpy()))
        _add_linear(tensors, f"body{l_idx}.w12", layer.ffn.w12.weight, layer.ffn.w12.bias, quant_mode)
        _add_linear(tensors, f"body{l_idx}.w3", layer.ffn.w3.weight, layer.ffn.w3.bias, quant_mode)

    tensors.append(("final_norm_w", model.final_norm.weight.detach().float().numpy()))
    tensors.append(("head_hi_w", model.next_acc_hi_head.weight.detach().float().view(d).numpy()))
    tensors.append(("head_hi_b", model.next_acc_hi_head.bias.detach().float().view(1).numpy()))
    tensors.append(("head_lo_w", model.next_acc_lo_head.weight.detach().float().view(d).numpy()))
    tensors.append(("head_lo_b", model.next_acc_lo_head.bias.detach().float().view(1).numpy()))
    tensors.append(("head_b_w", model.next_operand_b_head.weight.detach().float().view(d).numpy()))
    tensors.append(("head_b_b", model.next_operand_b_head.bias.detach().float().view(1).numpy()))
    tensors.append(("head_fl_w", model.next_flags_head.weight.detach().float().numpy()))
    tensors.append(("head_fl_b", model.next_flags_head.bias.detach().float().numpy()))

    cfg_dict = {
        "d_model": d,
        "n_heads": n_heads,
        "head_dim": head_dim,
        "d_ff": cfg.d_ff,
        "body_layers": cfg.body_layers,
        "num_loops": cfg.num_loops,
    }
    return _write_lainv_pack(Path(out_path), b"LAINVMDU", quant_mode, cfg_dict, tensors)


def main() -> None:
    parser = argparse.ArgumentParser(description="Export Lain-V W=4 CPU and/or Radix-4 MDU to .lainv binary packs")
    parser.add_argument("--cpu-ckpt", default=None)
    parser.add_argument("--mdu-ckpt", default=None)
    parser.add_argument("--out-dir", default="runs/exported_fast")
    parser.add_argument("--quant", nargs="+", default=["fp16", "w8a16"], choices=["fp16", "w8a16"])
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    for q in args.quant:
        if args.cpu_ckpt:
            info = export_w4_cpu(args.cpu_ckpt, out_dir / f"lainv_w4_{q}.bin", quant_mode=q)
            print(f"Exported W4 CPU ({q}): {info['path']} ({info['bytes'] / 1e6:.2f} MB, {info['tensors']} tensors)")
        if args.mdu_ckpt:
            info = export_mdu(args.mdu_ckpt, out_dir / f"lainv_mdu_{q}.bin", quant_mode=q)
            print(f"Exported MDU    ({q}): {info['path']} ({info['bytes'] / 1e6:.2f} MB, {info['tensors']} tensors)")


if __name__ == "__main__":
    main()
