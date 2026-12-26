"""Mechanistic Interpretability Dissection of Lain-V Stage 2 (W = 4, 24-Layer Superscalar Core).

Runs 100% on GPU (ROCm/CUDA) to dissect:
  1. 24-layer Logit Lens emergence: parallel `full_ilp` vs staggered 3-hop `raw_chain` wavefront
     + direct measurement of Speculative Execution on taken-branch squashed lanes.
  2. Cross-Attention 8-head specialization across RV32I instruction bit fields (opcode/rd/funct3/rs1/rs2/funct7).
  3. Self-Attention 2D circuit map: conditional inter-lane Bypass Wires, intra-lane Carry/Shift heads,
     and Scoreboard (`C_{w,1}`) routing heads.
  4. Surgical Causal Interventions (Activation Patching):
       A. Mid-flight 3-hop value tampering (`B_{0, 0..31}` counterfactual cascade through L1->L2->L3)
       B. Single-token Scoreboard hijack (`C_{1, 1}` switching L0->L1 bypass on/off)
       C. Mid-flight branch squash flip (`C_{0, 0..1}` un-squashing speculative lanes)
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from lainv import _soc
from lainv.model.core_w4 import (
    LainVW4Core,
    N_BIT_TOKENS,
    N_CTRL_TOKENS,
    WINDOW_WIDTH,
)
from lainv.run_elf_w4 import load_w4_core
from lainv.soc_w4 import (
    compute_w4_exact_match,
    generate_w4_batch,
    numpy_w4_batch_to_torch,
    w4_scenario_names,
)


def _enc_r(f7: int, rs2: int, rs1: int, f3: int, rd: int, op: int = 0x33) -> int:
    return (
        ((f7 & 0x7F) << 25)
        | ((rs2 & 0x1F) << 20)
        | ((rs1 & 0x1F) << 15)
        | ((f3 & 0x7) << 12)
        | ((rd & 0x1F) << 7)
        | (op & 0x7F)
    )


def _enc_i(imm: int, rs1: int, f3: int, rd: int, op: int = 0x13) -> int:
    return (
        ((imm & 0xFFF) << 20)
        | ((rs1 & 0x1F) << 15)
        | ((f3 & 0x7) << 12)
        | ((rd & 0x1F) << 7)
        | (op & 0x7F)
    )


def _enc_b(imm: int, rs2: int, rs1: int, f3: int) -> int:
    u = imm & ~1
    b12 = (u >> 12) & 1
    b10_5 = (u >> 5) & 0x3F
    b4_1 = (u >> 1) & 0x0F
    b11 = (u >> 11) & 1
    return (
        (b12 << 31)
        | (b10_5 << 25)
        | ((rs2 & 0x1F) << 20)
        | ((rs1 & 0x1F) << 15)
        | ((f3 & 0x7) << 12)
        | (b4_1 << 8)
        | (b11 << 7)
        | 0x63
    )


def _slice_batch(raw: dict[str, np.ndarray], idx: np.ndarray) -> dict[str, np.ndarray]:
    return {k: v[idx] for k, v in raw.items()}


@torch.no_grad()
def run_forward_with_optional_patch(
    model: LainVW4Core,
    pc_base: torch.Tensor,
    insts: torch.Tensor,
    rs1_vals: torch.Tensor,
    rs2_vals: torch.Tensor,
    *,
    patch_after_layer: int | None = None,
    patch_token_idx: list[int] | None = None,
    patch_values: torch.Tensor | None = None,
) -> tuple[dict[str, torch.Tensor], list[torch.Tensor]]:
    """Run all 24 sublayers with optional surgical activation patching after sublayer `1..24`."""
    bsz = pc_base.shape[0]
    shifts = model._bit_shifts
    lanes = model._lane_ids
    loops = model.config.num_loops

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
    w = w0
    w0_reinj = model.reinjection_proj(w0) * model.reinjection_gate
    loop_embs = model.loop_step_emb(model._loop_ids[:loops])

    states = [w]
    layer_idx = 0
    for step_idx in range(loops):
        if step_idx > 0:
            w = w + w0_reinj
        w = w + loop_embs[step_idx].view(1, 1, -1)
        for sub_idx, sublayer in enumerate(model.sublayers):
            w, _, _ = sublayer(
                w,
                inst_mem if sub_idx == 0 else None,
                precomputed_ca_kv=precomputed_ca_kv if sub_idx == 0 else None,
                need_weights=False,
            )
            layer_idx += 1
            if (
                patch_after_layer is not None
                and layer_idx == patch_after_layer
                and patch_token_idx is not None
                and patch_values is not None
            ):
                w = w.clone()
                w[:, patch_token_idx, :] = patch_values
            states.append(w)

    ro = model._readout(w)
    alu_out = ((ro[0] > 0).long() << shifts).sum(dim=-1)
    mem_wdata = ((ro[1] > 0).long() << shifts).sum(dim=-1)
    commit = ro[2] > 0
    rd_we = ro[3] > 0
    mem_op = ro[4].argmax(dim=-1)
    next_pc = ((ro[5] > 0).long() << shifts).sum(dim=-1)
    halt = ro[6] > 0
    fwd_rs1 = ro[7].argmax(dim=-1)
    fwd_rs2 = ro[8].argmax(dim=-1)
    return (
        {
            "alu_out": alu_out,
            "mem_wdata": mem_wdata,
            "commit": commit,
            "rd_we": rd_we,
            "mem_op": mem_op,
            "next_pc": next_pc,
            "halt": halt,
            "fwd_rs1": fwd_rs1,
            "fwd_rs2": fwd_rs2,
        },
        states,
    )


@torch.no_grad()
def experiment_1_logit_lens_and_speculation(
    model: LainVW4Core, device: torch.device
) -> dict[str, object]:
    """Track per-layer emergence on full_ilp, strict 3-hop raw_chain, and taken-branch speculation."""
    names = w4_scenario_names()
    big = generate_w4_batch(9 * 1000, seed=20261224, balanced_scenarios=True)
    shifts = model._bit_shifts

    # A. full_ilp (256 samples)
    ilp_idx = np.flatnonzero(big["scenario_id"] == names.index("full_ilp"))[:256]
    ilp_bt = numpy_w4_batch_to_torch(_slice_batch(big, ilp_idx), device)

    # B. Strict 3-hop raw_chain: L0->L1->L2->L3 (all 4 committed, L1 depends on L0, L2 on L1, L3 on L2)
    rc_mask = (
        (big["scenario_id"] == names.index("raw_chain"))
        & (big["commit"][:, 3] == 1)
        & (big["alu_out_valid"].all(axis=1))
        & ((big["fwd_rs1"][:, 1] == 1) | (big["fwd_rs2"][:, 1] == 1))
        & ((big["fwd_rs1"][:, 2] == 2) | (big["fwd_rs2"][:, 2] == 2))
        & ((big["fwd_rs1"][:, 3] == 3) | (big["fwd_rs2"][:, 3] == 3))
    )
    rc_idx = np.flatnonzero(rc_mask)[:256]
    rc_bt = numpy_w4_batch_to_torch(_slice_batch(big, rc_idx), device)

    def _lane_trajectory(bt: dict[str, torch.Tensor]) -> list[dict[str, float]]:
        _, working_states = run_forward_with_optional_patch(
            model, bt["pc_base"], bt["insts"], bt["rs1_vals"], bt["rs2_vals"]
        )
        traj = []
        for l_idx, w_state in enumerate(working_states):
            ro = model._readout(w_state)
            alu_pred = ((ro[0] > 0).long() << shifts).sum(dim=-1)
            com_pred = ro[2] > 0
            pc_pred = ((ro[5] > 0).long() << shifts).sum(dim=-1)
            f1_pred = ro[7].argmax(dim=-1)
            f2_pred = ro[8].argmax(dim=-1)
            lane_em = (alu_pred == bt["alu_out"]).float().mean(dim=0).tolist()
            # Bitwise accuracy per lane
            t_bits = ((bt["alu_out"].unsqueeze(-1) >> shifts) & 1).long()
            p_bits = (ro[0] > 0).long()
            lane_bit = (p_bits == t_bits).float().mean(dim=(0, 2)).tolist()
            sb_ok = ((f1_pred == bt["fwd_rs1"]) & (f2_pred == bt["fwd_rs2"])).float().mean().item()
            com_ok = (com_pred == bt["commit"]).all(dim=-1).float().mean().item()
            pc_ok = (pc_pred == bt["next_pc"]).float().mean().item()
            traj.append(
                {
                    "layer": l_idx,
                    "L0_em": round(lane_em[0], 4),
                    "L1_em": round(lane_em[1], 4),
                    "L2_em": round(lane_em[2], 4),
                    "L3_em": round(lane_em[3], 4),
                    "L0_bit": round(lane_bit[0], 4),
                    "L1_bit": round(lane_bit[1], 4),
                    "L2_bit": round(lane_bit[2], 4),
                    "L3_bit": round(lane_bit[3], 4),
                    "sb_acc": round(sb_ok, 4),
                    "commit_em": round(com_ok, 4),
                    "pc_em": round(pc_ok, 4),
                }
            )
        return traj

    ilp_traj = _lane_trajectory(ilp_bt)
    rc_traj = _lane_trajectory(rc_bt)

    # C. Speculative Execution Test:
    # Construct 256 clean pairs: L0 = beq x1, x2, +20; L1..L3 = independent ALU ops (add, xor, sub)
    # Taken set: x1 == x2 (L1..L3 squashed, commit=[1,0,0,0])
    # Not-taken set: x1 != x2 (L1..L3 committed, commit=[1,1,1,1])
    rng = np.random.default_rng(12345)
    n_spec = 256
    pc_arr = (rng.integers(0x100, 0x2000, size=n_spec, dtype=np.uint32) << 2)
    insts_arr = np.zeros((n_spec, 4), dtype=np.uint32)
    r1_taken = np.zeros((n_spec, 4), dtype=np.uint32)
    r2_taken = np.zeros((n_spec, 4), dtype=np.uint32)
    r1_nt = np.zeros((n_spec, 4), dtype=np.uint32)
    r2_nt = np.zeros((n_spec, 4), dtype=np.uint32)
    hyp_alu = np.zeros((n_spec, 4), dtype=np.uint32)

    for i in range(n_spec):
        # Distinct registers so L1..L3 have zero RAW hazard
        v_eq = int(rng.integers(0, 1 << 32, dtype=np.uint64))
        v_neq = v_eq ^ int(1 << int(rng.integers(0, 32)))
        insts_arr[i, 0] = _enc_b(20, 2, 1, 0)  # beq x1, x2, +20
        insts_arr[i, 1] = _enc_r(0x00, 5, 4, 0, 3)  # add x3, x4, x5
        insts_arr[i, 2] = _enc_r(0x00, 8, 7, 4, 6)  # xor x6, x7, x8
        insts_arr[i, 3] = _enc_r(0x20, 11, 10, 0, 9)  # sub x9, x10, x11
        r1_taken[i, 0] = v_eq
        r2_taken[i, 0] = v_eq
        r1_nt[i, 0] = v_eq
        r2_nt[i, 0] = v_neq
        for w in (1, 2, 3):
            a = int(rng.integers(0, 1 << 32, dtype=np.uint64))
            b = int(rng.integers(0, 1 << 32, dtype=np.uint64))
            r1_taken[i, w] = a
            r2_taken[i, w] = b
            r1_nt[i, w] = a
            r2_nt[i, w] = b
            o = _soc.step_rv32i_fast(int(insts_arr[i, w]), int(pc_arr[i]) + 4 * w, a, b)
            hyp_alu[i, w] = int(o[1])  # rd_val

    pc_t = torch.from_numpy(pc_arr.astype(np.int64)).to(device)
    inst_t = torch.from_numpy(insts_arr.astype(np.int64)).to(device)
    hyp_t = torch.from_numpy(hyp_alu.astype(np.int64)).to(device)
    hyp_bits = ((hyp_t.unsqueeze(-1) >> shifts) & 1).long()

    _, states_tk = run_forward_with_optional_patch(
        model,
        pc_t,
        inst_t,
        torch.from_numpy(r1_taken.astype(np.int64)).to(device),
        torch.from_numpy(r2_taken.astype(np.int64)).to(device),
    )
    _, states_nt = run_forward_with_optional_patch(
        model,
        pc_t,
        inst_t,
        torch.from_numpy(r1_nt.astype(np.int64)).to(device),
        torch.from_numpy(r2_nt.astype(np.int64)).to(device),
    )

    spec_traj = []
    for l_idx in range(len(states_tk)):
        ro_tk = model._readout(states_tk[l_idx])
        ro_nt = model._readout(states_nt[l_idx])
        alu_tk = ((ro_tk[0] > 0).long() << shifts).sum(dim=-1)
        alu_nt = ((ro_nt[0] > 0).long() << shifts).sum(dim=-1)
        bit_tk = ((ro_tk[0] > 0).long() == hyp_bits).float()[:, 1:, :].mean().item()
        bit_nt = ((ro_nt[0] > 0).long() == hyp_bits).float()[:, 1:, :].mean().item()
        em_tk = (alu_tk[:, 1:] == hyp_t[:, 1:]).float().mean().item()
        em_nt = (alu_nt[:, 1:] == hyp_t[:, 1:]).float().mean().item()
        # Probability that commit[1..3] is predicted True
        p_com_tk = torch.sigmoid(ro_tk[2][:, 1:].float()).mean().item()
        p_com_nt = torch.sigmoid(ro_nt[2][:, 1:].float()).mean().item()
        # Cosine similarity between squashed vs committed hidden states on B_{1..3}
        h_tk = states_tk[l_idx][:, 32:128, :].float()
        h_nt = states_nt[l_idx][:, 32:128, :].float()
        cos_sim = torch.nn.functional.cosine_similarity(h_tk, h_nt, dim=-1).mean().item()
        spec_traj.append(
            {
                "layer": l_idx,
                "squashed_alu_em": round(em_tk, 4),
                "committed_alu_em": round(em_nt, 4),
                "squashed_alu_bit": round(bit_tk, 4),
                "committed_alu_bit": round(bit_nt, 4),
                "squashed_p_commit": round(p_com_tk, 4),
                "committed_p_commit": round(p_com_nt, 4),
                "b1_3_hidden_cos": round(cos_sim, 4),
            }
        )

    return {
        "n_ilp": int(ilp_idx.shape[0]),
        "n_strict_3hop": int(rc_idx.shape[0]),
        "full_ilp_traj": ilp_traj,
        "strict_3hop_traj": rc_traj,
        "speculation_traj": spec_traj,
    }


@torch.no_grad()
def experiment_2_and_3_attention_circuits(
    model: LainVW4Core, device: torch.device
) -> dict[str, object]:
    """Map Cross-Attention head specialization & Self-Attention Bypass/Carry/Scoreboard heads."""
    raw = generate_w4_batch(90, seed=99991, balanced_scenarios=True)
    bt = numpy_w4_batch_to_torch(raw, device)
    torch.cuda.empty_cache()
    out = model(bt["pc_base"], bt["insts"], bt["rs1_vals"], bt["rs2_vals"], return_states=True)
    assert out.cross_attn_weights is not None and out.self_attn_weights is not None

    # --- Experiment 2: Cross-Attention [12 loops, B, 8 heads, 172 Q, 128 K] ---
    # RV32I bit fields within each 32-bit lane
    fields = {
        "opcode": list(range(0, 7)),
        "rd": list(range(7, 12)),
        "funct3": list(range(12, 15)),
        "rs1": list(range(15, 20)),
        "rs2": list(range(20, 25)),
        "funct7": list(range(25, 32)),
    }
    # Average CA across early loops (0..2) and all loops (0..11)
    ca_stack = torch.stack(out.cross_attn_weights, dim=0)  # [12, B, 8, 172, 128]
    ca_mean = ca_stack.mean(dim=(0, 1))  # [8, 172, 128]
    ca_early = ca_stack[:3].mean(dim=(0, 1))  # [8, 172, 128]

    def _summarize_ca_for_queries(ca_mat: torch.Tensor, q_lanes: list[tuple[int, int]]) -> list[dict[str, object]]:
        # q_lanes: list of (query_token_idx, lane_id)
        rows = []
        for h in range(ca_mat.shape[0]):
            field_mass = {k: 0.0 for k in fields}
            own_lane = 0.0
            prev_lane = 0.0
            next_lane = 0.0
            for q_idx, ql in q_lanes:
                w_vec = ca_mat[h, q_idx].view(4, 32)  # [4 lanes, 32 bits]
                by_bit = w_vec.sum(dim=0)  # [32]
                by_lane = w_vec.sum(dim=1)  # [4]
                for fname, b_idx in fields.items():
                    field_mass[fname] += float(by_bit[b_idx].sum().item())
                own_lane += float(by_lane[ql].item())
                if ql > 0:
                    prev_lane += float(by_lane[:ql].sum().item())
                if ql < 3:
                    next_lane += float(by_lane[ql + 1 :].sum().item())
            denom = float(len(q_lanes))
            entry: dict[str, object] = {
                "head": h,
                "own_lane": round(own_lane / denom, 3),
                "prev_lanes": round(prev_lane / denom, 3),
                "next_lanes": round(next_lane / denom, 3),
            }
            for fname in fields:
                entry[fname] = round(field_mass[fname] / denom, 3)
            rows.append(entry)
        return rows

    c0_queries = [(128 + 2 * w, w) for w in range(4)]
    c1_queries = [(128 + 2 * w + 1, w) for w in range(4)]
    b_queries = [(w * 32 + b, w) for w in range(4) for b in range(32)]

    ca_summary = {
        "C1_scoreboard_all_loops": _summarize_ca_for_queries(ca_mean, c1_queries),
        "C1_scoreboard_loops_0_2": _summarize_ca_for_queries(ca_early, c1_queries),
        "C0_control_all_loops": _summarize_ca_for_queries(ca_mean, c0_queries),
        "B_bits_all_loops": _summarize_ca_for_queries(ca_mean, b_queries),
    }

    # --- Experiment 3: Self-Attention 2D Circuit Map [24 layers, B, 8 heads, 172, 172] ---
    # Conditional Inter-Lane Same-Bit Bypass Score:
    # For each sample i, consumer lane w in 1..3, producer lane j in 0..w-1:
    # is_fwd[i, w, j] = (fwd_rs1[i, w] == j+1) or (fwd_rs2[i, w] == j+1)
    f1 = bt["fwd_rs1"]  # [B, 4]
    f2 = bt["fwd_rs2"]
    com = bt["commit"]

    bypass_heads = []
    carry_heads = []
    sb_heads = []

    bit_idx = torch.arange(32, device=device)
    lower_mask = bit_idx.unsqueeze(1) > bit_idx.unsqueeze(0)  # [32, 32], q_bit > k_bit
    upper_mask = bit_idx.unsqueeze(1) < bit_idx.unsqueeze(0)  # q_bit < k_bit
    diag_mask = bit_idx.unsqueeze(1) == bit_idx.unsqueeze(0)

    for l_idx, sa in enumerate(out.self_attn_weights):
        # sa: [B, 8, 172, 172]
        # 1. Extract B->B block: [B, 8, 4, 32, 4, 32]
        bb = sa[:, :, :128, :128].view(-1, 8, 4, 32, 4, 32)
        # Same-bit cross-lane attention: [B, 8, 4, 4] averaged over b=0..31
        same_bit = bb.diagonal(dim1=3, dim2=5).mean(dim=-1)  # [B, 8, 4(q_w), 4(k_j)]

        # 2. Intra-lane carry / shift (q_w == k_w)
        intra = bb.diagonal(dim1=2, dim2=4)  # [B, 8, 32(q_b), 32(k_b), 4(w)]
        intra_mean = intra.mean(dim=(0, 4))  # [8, 32, 32]

        # 3. C1 -> C1 and B -> C1 routing
        c1_idx = [129, 131, 133, 135]
        c1_to_c1 = sa[:, :, c1_idx, :][:, :, :, c1_idx].mean(dim=0)  # [8, 4, 4]
        b_to_c1 = sa[:, :, :128, :][:, :, :, c1_idx].view(-1, 8, 4, 32, 4).mean(dim=(0, 3))  # [8, 4, 4]

        for h in range(8):
            true_vals = []
            false_vals = []
            for w in range(1, 4):
                for j in range(w):
                    hit = com[:, w] & ((f1[:, w] == (j + 1)) | (f2[:, w] == (j + 1)))
                    miss = com[:, w] & (~hit)
                    if hit.any():
                        true_vals.append(same_bit[hit, h, w, j].mean())
                    if miss.any():
                        false_vals.append(same_bit[miss, h, w, j].mean())
            t_mean = float(torch.stack(true_vals).mean().item()) if true_vals else 0.0
            f_mean = float(torch.stack(false_vals).mean().item()) if false_vals else 0.0
            delta = t_mean - f_mean
            if delta > 0.05:
                bypass_heads.append(
                    {
                        "layer": l_idx + 1,
                        "loop": l_idx // 2,
                        "sub": l_idx % 2,
                        "head": h,
                        "attn_true_producer": round(t_mean, 4),
                        "attn_non_producer": round(f_mean, 4),
                        "selectivity_delta": round(delta, 4),
                    }
                )

            lower_m = float(intra_mean[h][lower_mask].sum().item() / 32.0)
            upper_m = float(intra_mean[h][upper_mask].sum().item() / 32.0)
            self_m = float(intra_mean[h][diag_mask].sum().item() / 32.0)
            if lower_m > 0.25 or upper_m > 0.25:
                carry_heads.append(
                    {
                        "layer": l_idx + 1,
                        "loop": l_idx // 2,
                        "sub": l_idx % 2,
                        "head": h,
                        "lower_bit_carry": round(lower_m, 3),
                        "upper_bit_rshift": round(upper_m, 3),
                        "same_bit_self": round(self_m, 3),
                    }
                )

            # B_{w} attending to its OWN C_{w,1} scoreboard token
            b_own_c1 = float(b_to_c1[h].diagonal().mean().item())
            c1_prev = float(
                (c1_to_c1[h, 1, 0] + c1_to_c1[h, 2, :2].sum() + c1_to_c1[h, 3, :3].sum()).item() / 3.0
            )
            if b_own_c1 > 0.08 or c1_prev > 0.20:
                sb_heads.append(
                    {
                        "layer": l_idx + 1,
                        "loop": l_idx // 2,
                        "sub": l_idx % 2,
                        "head": h,
                        "B_to_own_C1": round(b_own_c1, 3),
                        "C1_to_prev_C1": round(c1_prev, 3),
                    }
                )

    bypass_heads.sort(key=lambda x: -x["selectivity_delta"])
    carry_heads.sort(key=lambda x: -(x["lower_bit_carry"] + x["upper_bit_rshift"]))
    sb_heads.sort(key=lambda x: -(x["B_to_own_C1"] + x["C1_to_prev_C1"]))

    return {
        "cross_attention": ca_summary,
        "top_bypass_heads": bypass_heads[:15],
        "top_carry_shift_heads": carry_heads[:12],
        "top_scoreboard_routing_heads": sb_heads[:12],
    }


@torch.no_grad()
def experiment_4_causal_interventions(
    model: LainVW4Core, device: torch.device
) -> dict[str, object]:
    """Surgical activation patching proving causal roles of B_0, C_{1,1}, and C_{0,0..1}."""
    rng = np.random.default_rng(77777)
    n = 200

    # --- Causal Test A: Mid-Flight 3-Hop Value Tampering (Patch ONLY B_{0, 0..31}) ---
    # Identical 4-inst 3-hop chain:
    #   L0: add  x1, x5, x6
    #   L1: xor  x2, x1, x7
    #   L2: add  x3, x2, x8
    #   L3: sub  x4, x3, x9
    # Run A vs Run B differ ONLY in (x5, x6) so L0 outputs v0_A != v0_B!
    pc_a = (rng.integers(0x100, 0x2000, size=n, dtype=np.uint32) << 2)
    inst_a = np.zeros((n, 4), dtype=np.uint32)
    r1_a = np.zeros((n, 4), dtype=np.uint32)
    r2_a = np.zeros((n, 4), dtype=np.uint32)
    r1_b = np.zeros((n, 4), dtype=np.uint32)
    r2_b = np.zeros((n, 4), dtype=np.uint32)
    tgt_a = np.zeros((n, 4), dtype=np.uint32)
    tgt_b = np.zeros((n, 4), dtype=np.uint32)

    for i in range(n):
        inst_a[i, 0] = _enc_r(0x00, 6, 5, 0, 1)  # add x1, x5, x6
        inst_a[i, 1] = _enc_r(0x00, 7, 1, 4, 2)  # xor x2, x1, x7
        inst_a[i, 2] = _enc_r(0x00, 8, 2, 0, 3)  # add x3, x2, x8
        inst_a[i, 3] = _enc_r(0x20, 9, 3, 0, 4)  # sub x4, x3, x9

        x5a, x6a = int(rng.integers(0, 1 << 32, dtype=np.uint64)), int(rng.integers(0, 1 << 32, dtype=np.uint64))
        x5b, x6b = int(rng.integers(0, 1 << 32, dtype=np.uint64)), int(rng.integers(0, 1 << 32, dtype=np.uint64))
        x7, x8, x9 = (int(rng.integers(0, 1 << 32, dtype=np.uint64)) for _ in range(3))
        old1, old2, old3 = (int(rng.integers(0, 1 << 32, dtype=np.uint64)) for _ in range(3))

        r1_a[i] = [x5a, old1, old2, old3]
        r2_a[i] = [x6a, x7, x8, x9]
        r1_b[i] = [x5b, old1, old2, old3]
        r2_b[i] = [x6b, x7, x8, x9]

        v0a = (x5a + x6a) & 0xFFFFFFFF
        v1a = v0a ^ x7
        v2a = (v1a + x8) & 0xFFFFFFFF
        v3a = (v2a - x9) & 0xFFFFFFFF
        tgt_a[i] = [v0a, v1a, v2a, v3a]

        v0b = (x5b + x6b) & 0xFFFFFFFF
        v1b = v0b ^ x7
        v2b = (v1b + x8) & 0xFFFFFFFF
        v3b = (v2b - x9) & 0xFFFFFFFF
        tgt_b[i] = [v0b, v1b, v2b, v3b]

    pc_t = torch.from_numpy(pc_a.astype(np.int64)).to(device)
    inst_t = torch.from_numpy(inst_a.astype(np.int64)).to(device)
    r1a_t = torch.from_numpy(r1_a.astype(np.int64)).to(device)
    r2a_t = torch.from_numpy(r2_a.astype(np.int64)).to(device)
    r1b_t = torch.from_numpy(r1_b.astype(np.int64)).to(device)
    r2b_t = torch.from_numpy(r2_b.astype(np.int64)).to(device)
    tgta_t = torch.from_numpy(tgt_a.astype(np.int64)).to(device)
    tgtb_t = torch.from_numpy(tgt_b.astype(np.int64)).to(device)

    pred_a, _ = run_forward_with_optional_patch(model, pc_t, inst_t, r1a_t, r2a_t)
    pred_b, states_b = run_forward_with_optional_patch(model, pc_t, inst_t, r1b_t, r2b_t)
    base_a_ok = float((pred_a["alu_out"] == tgta_t).all(dim=-1).float().mean().item())
    base_b_ok = float((pred_b["alu_out"] == tgtb_t).all(dim=-1).float().mean().item())

    tamper_results = []
    b0_slots = list(range(0, 32))
    for l_patch in [2, 4, 6, 8, 10, 12, 16]:
        p_patched, _ = run_forward_with_optional_patch(
            model,
            pc_t,
            inst_t,
            r1a_t,
            r2a_t,
            patch_after_layer=l_patch,
            patch_token_idx=b0_slots,
            patch_values=states_b[l_patch][:, b0_slots, :],
        )
        m_b = (p_patched["alu_out"] == tgtb_t).float().mean(dim=0).tolist()
        m_a = (p_patched["alu_out"] == tgta_t).float().mean(dim=0).tolist()
        all_b = float((p_patched["alu_out"][:, 1:] == tgtb_t[:, 1:]).all(dim=-1).float().mean().item())
        tamper_results.append(
            {
                "patch_layer": l_patch,
                "L0_match_B": round(m_b[0], 4),
                "L1_match_B": round(m_b[1], 4),
                "L2_match_B": round(m_b[2], 4),
                "L3_match_B": round(m_b[3], 4),
                "L1_3_all_exact_B": round(all_b, 4),
                "L1_3_still_A": round(float(np.mean(m_a[1:])), 4),
            }
        )

    # --- Causal Test B: Single-Token Scoreboard Hijack (Patch ONLY C_{1, 1} = slot 131!) ---
    # Run A (FWD): L0: add x1, x5, x6 (-> v0); L1: xor x2, x1, x7 (-> v0 ^ x7)
    # Run B (NO-FWD): L0: add x1, x5, x6 (-> v0); L1: xor x2, x10, x7 (-> old_r1 ^ x7), where rs1_vals[1] = old_r1 in BOTH!
    inst_fwd = np.zeros((n, 4), dtype=np.uint32)
    inst_nofwd = np.zeros((n, 4), dtype=np.uint32)
    r1_sb = np.zeros((n, 4), dtype=np.uint32)
    r2_sb = np.zeros((n, 4), dtype=np.uint32)
    l1_fwd_tgt = np.zeros(n, dtype=np.uint32)
    l1_nofwd_tgt = np.zeros(n, dtype=np.uint32)

    for i in range(n):
        inst_fwd[i] = [
            _enc_r(0x00, 6, 5, 0, 1),   # add x1, x5, x6
            _enc_r(0x00, 7, 1, 4, 2),   # xor x2, x1, x7 (RAW from L0!)
            _enc_i(1, 12, 0, 13),       # addi x13, x12, 1
            _enc_i(2, 14, 0, 15),       # addi x15, x14, 2
        ]
        inst_nofwd[i] = [
            _enc_r(0x00, 6, 5, 0, 1),   # identical L0
            _enc_r(0x00, 7, 10, 4, 2),  # xor x2, x10, x7 (NO RAW!)
            _enc_i(1, 12, 0, 13),
            _enc_i(2, 14, 0, 15),
        ]
        x5, x6, x7, old_r1 = (int(rng.integers(0, 1 << 32, dtype=np.uint64)) for _ in range(4))
        v0 = (x5 + x6) & 0xFFFFFFFF
        r1_sb[i] = [x5, old_r1, 10, 20]
        r2_sb[i] = [x6, x7, 0, 0]
        l1_fwd_tgt[i] = v0 ^ x7
        l1_nofwd_tgt[i] = old_r1 ^ x7

    ifwd_t = torch.from_numpy(inst_fwd.astype(np.int64)).to(device)
    inofwd_t = torch.from_numpy(inst_nofwd.astype(np.int64)).to(device)
    r1sb_t = torch.from_numpy(r1_sb.astype(np.int64)).to(device)
    r2sb_t = torch.from_numpy(r2_sb.astype(np.int64)).to(device)
    lfwd_t = torch.from_numpy(l1_fwd_tgt.astype(np.int64)).to(device)
    lnofwd_t = torch.from_numpy(l1_nofwd_tgt.astype(np.int64)).to(device)

    pfwd_clean, states_fwd = run_forward_with_optional_patch(model, pc_t, ifwd_t, r1sb_t, r2sb_t)
    pnofwd_clean, states_nofwd = run_forward_with_optional_patch(model, pc_t, inofwd_t, r1sb_t, r2sb_t)

    sb_hijack = []
    c1_lane1 = [131]  # SINGLE token C_{1, 1}!
    c01_lane1 = [130, 131]  # Both control tokens of lane 1
    for l_patch in [1, 2, 3, 4, 6, 8]:
        # Suppress forwarding: patch NO-FWD C_{1,1} into FWD run
        p_sup, _ = run_forward_with_optional_patch(
            model,
            pc_t,
            ifwd_t,
            r1sb_t,
            r2sb_t,
            patch_after_layer=l_patch,
            patch_token_idx=c1_lane1,
            patch_values=states_nofwd[l_patch][:, c1_lane1, :],
        )
        # Inject forwarding: patch FWD C_{1,1} into NO-FWD run
        p_inj, _ = run_forward_with_optional_patch(
            model,
            pc_t,
            inofwd_t,
            r1sb_t,
            r2sb_t,
            patch_after_layer=l_patch,
            patch_token_idx=c1_lane1,
            patch_values=states_fwd[l_patch][:, c1_lane1, :],
        )
        # Inject with BOTH C_{1,0..1}
        p_inj2, _ = run_forward_with_optional_patch(
            model,
            pc_t,
            inofwd_t,
            r1sb_t,
            r2sb_t,
            patch_after_layer=l_patch,
            patch_token_idx=c01_lane1,
            patch_values=states_fwd[l_patch][:, c01_lane1, :],
        )
        sb_hijack.append(
            {
                "patch_layer": l_patch,
                "suppress_L1_flips_to_old": round(float((p_sup["alu_out"][:, 1] == lnofwd_t).float().mean().item()), 4),
                "suppress_sb_flips_to_0": round(float((p_sup["fwd_rs1"][:, 1] == 0).float().mean().item()), 4),
                "inject_C1_L1_flips_to_fwd": round(float((p_inj["alu_out"][:, 1] == lfwd_t).float().mean().item()), 4),
                "inject_C1_sb_flips_to_1": round(float((p_inj["fwd_rs1"][:, 1] == 1).float().mean().item()), 4),
                "inject_C01_L1_flips_to_fwd": round(float((p_inj2["alu_out"][:, 1] == lfwd_t).float().mean().item()), 4),
            }
        )

    # --- Causal Test C: Branch Squash Flip (Patch C_{0, 0..1} from NOT-TAKEN into TAKEN!) ---
    inst_br = np.zeros((n, 4), dtype=np.uint32)
    r1_tk = np.zeros((n, 4), dtype=np.uint32)
    r2_tk = np.zeros((n, 4), dtype=np.uint32)
    r1_nt = np.zeros((n, 4), dtype=np.uint32)
    r2_nt = np.zeros((n, 4), dtype=np.uint32)
    br_hyp = np.zeros((n, 4), dtype=np.uint32)
    for i in range(n):
        v = int(rng.integers(0, 1 << 32, dtype=np.uint64))
        inst_br[i] = [
            _enc_b(20, 2, 1, 0),      # beq x1, x2, +20
            _enc_r(0x00, 5, 4, 0, 3), # add x3, x4, x5
            _enc_r(0x00, 8, 7, 4, 6), # xor x6, x7, x8
            _enc_r(0x20, 11, 10, 0, 9), # sub x9, x10, x11
        ]
        a1, b1, a2, b2, a3, b3 = (int(rng.integers(0, 1 << 32, dtype=np.uint64)) for _ in range(6))
        r1_tk[i] = [v, a1, a2, a3]
        r2_tk[i] = [v, b1, b2, b3]
        r1_nt[i] = [v, a1, a2, a3]
        r2_nt[i] = [v ^ 1, b1, b2, b3]
        br_hyp[i] = [0, (a1 + b1) & 0xFFFFFFFF, a2 ^ b2, (a3 - b3) & 0xFFFFFFFF]

    ibr_t = torch.from_numpy(inst_br.astype(np.int64)).to(device)
    r1tk_t = torch.from_numpy(r1_tk.astype(np.int64)).to(device)
    r2tk_t = torch.from_numpy(r2_tk.astype(np.int64)).to(device)
    r1nt_t = torch.from_numpy(r1_nt.astype(np.int64)).to(device)
    r2nt_t = torch.from_numpy(r2_nt.astype(np.int64)).to(device)
    brhyp_t = torch.from_numpy(br_hyp.astype(np.int64)).to(device)

    _, states_nt = run_forward_with_optional_patch(model, pc_t, ibr_t, r1nt_t, r2nt_t)
    squash_flip = []
    c0_lane0 = [128, 129]
    for l_patch in [2, 4, 6, 8, 12, 16]:
        p_flip, _ = run_forward_with_optional_patch(
            model,
            pc_t,
            ibr_t,
            r1tk_t,
            r2tk_t,
            patch_after_layer=l_patch,
            patch_token_idx=c0_lane0,
            patch_values=states_nt[l_patch][:, c0_lane0, :],
        )
        unsquashed = float(p_flip["commit"][:, 1:].all(dim=-1).float().mean().item())
        alu_exact = float((p_flip["alu_out"][:, 1:] == brhyp_t[:, 1:]).all(dim=-1).float().mean().item())
        squash_flip.append(
            {
                "patch_layer": l_patch,
                "commit_L1_3_flipped_true": round(unsquashed, 4),
                "L1_3_alu_all_exact": round(alu_exact, 4),
            }
        )

    return {
        "test_A_3hop_tamper": {
            "clean_A_all_exact": round(base_a_ok, 4),
            "clean_B_all_exact": round(base_b_ok, 4),
            "sweep": tamper_results,
        },
        "test_B_scoreboard_hijack": {
            "clean_fwd_L1_exact": round(float((pfwd_clean["alu_out"][:, 1] == lfwd_t).float().mean().item()), 4),
            "clean_nofwd_L1_exact": round(float((pnofwd_clean["alu_out"][:, 1] == lnofwd_t).float().mean().item()), 4),
            "sweep": sb_hijack,
        },
        "test_C_branch_squash_flip": squash_flip,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Mechanistic dissection of Lain-V Stage 2 (W=4) Core")
    parser.add_argument("--ckpt", default="runs/rv32i_w4_d256_h8_l2_t12/best_ema.pt")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--out", default="runs/rv32i_w4_d256_h8_l2_t12/probe_mechanisms.json")
    args = parser.parse_args()

    device = torch.device(args.device)
    print(f"Loading {args.ckpt} on {device}...", flush=True)
    model = load_w4_core(args.ckpt, device, use_ema=True)
    model.eval()

    print("\n[1/3] Running 24-layer Logit Lens & Speculative Execution analysis...", flush=True)
    exp1 = experiment_1_logit_lens_and_speculation(model, device)

    print("[2/3] Mapping Cross-Attention & Self-Attention 2D circuits...", flush=True)
    exp23 = experiment_2_and_3_attention_circuits(model, device)

    print("[3/3] Running Surgical Causal Interventions (Activation Patching)...", flush=True)
    exp4 = experiment_4_causal_interventions(model, device)

    report = {
        "checkpoint": args.ckpt,
        "device": str(device),
        "exp1_logit_lens_and_speculation": exp1,
        "exp2_3_attention_circuits": exp23,
        "exp4_causal_interventions": exp4,
    }
    Path(args.out).write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"\nSaved full mechanistic report to {args.out}\n", flush=True)

    # Concise stdout tables
    print("=== EXP 1A: full_ilp (Parallel) vs Strict 3-Hop raw_chain (L0->L1->L2->L3) ===")
    print("Layer |  ILP:  L0     L1     L2     L3  | 3-Hop:  L0     L1     L2     L3  |  sb   pc")
    for r_i, r_c in zip(exp1["full_ilp_traj"], exp1["strict_3hop_traj"], strict=True):
        if r_i["layer"] in (0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24):
            print(
                f" L{r_i['layer']:02d}  | {r_i['L0_em']:.3f}  {r_i['L1_em']:.3f}  {r_i['L2_em']:.3f}  {r_i['L3_em']:.3f} | "
                f"      {r_c['L0_em']:.3f}  {r_c['L1_em']:.3f}  {r_c['L2_em']:.3f}  {r_c['L3_em']:.3f} | "
                f"{r_c['sb_acc']:.3f} {r_c['pc_em']:.3f}"
            )

    print("\n=== EXP 1B: Speculative Execution on Taken-Branch Squashed Lanes (L1..L3) ===")
    print("Layer | Squashed_ALU_EM | Commit_ALU_EM | Squashed_Bit | Commit_Bit | P(com|tk) | P(com|nt) | B1..3_Cos")
    for r in exp1["speculation_traj"]:
        if r["layer"] in (0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24):
            print(
                f" L{r['layer']:02d}  |     {r['squashed_alu_em']:.4f}      |    {r['committed_alu_em']:.4f}     |    "
                f"{r['squashed_alu_bit']:.4f}    |   {r['committed_alu_bit']:.4f}   |   {r['squashed_p_commit']:.4f}  |   "
                f"{r['committed_p_commit']:.4f}  |  {r['b1_3_hidden_cos']:.4f}"
            )

    print("\n=== EXP 2: Cross-Attention Head Specialization (C1 Scoreboard, Loops 0..2) ===")
    for row in exp23["cross_attention"]["C1_scoreboard_loops_0_2"]:
        print(
            f"  H{row['head']}: own={row['own_lane']:.2f} prev={row['prev_lanes']:.2f} | "
            f"op={row['opcode']:.2f} rd={row['rd']:.2f} f3={row['funct3']:.2f} "
            f"rs1={row['rs1']:.2f} rs2={row['rs2']:.2f} f7={row['funct7']:.2f}"
        )

    print("\n=== EXP 3: Top Conditional Inter-Lane Bypass Wires (Same-Bit B_{w,b} -> B_{j,b}) ===")
    for row in exp23["top_bypass_heads"][:8]:
        print(
            f"  L{row['layer']:02d} (T={row['loop']:02d}.S{row['sub']}) H{row['head']}: "
            f"true_prod={row['attn_true_producer']:.4f} vs non_prod={row['attn_non_producer']:.4f} "
            f"(delta=+{row['selectivity_delta']:.4f})"
        )

    print("\n=== EXP 4A: Causal 3-Hop Value Tampering (Patch ONLY B_{0, 0..31} -> Cascade L1->L2->L3) ===")
    tA = exp4["test_A_3hop_tamper"]
    print(f"  Clean baseline: A={tA['clean_A_all_exact']:.4f}, B={tA['clean_B_all_exact']:.4f}")
    for row in tA["sweep"]:
        print(
            f"  Patch@L{row['patch_layer']:02d}: L0->B={row['L0_match_B']:.3f} L1->B={row['L1_match_B']:.3f} "
            f"L2->B={row['L2_match_B']:.3f} L3->B={row['L3_match_B']:.3f} | L1..3 ALL exact B={row['L1_3_all_exact_B']:.3f}"
        )

    print("\n=== EXP 4B: Causal Single-Token Scoreboard Hijack (Patch ONLY C_{1,1}!) ===")
    tB = exp4["test_B_scoreboard_hijack"]
    print(f"  Clean baseline: FWD={tB['clean_fwd_L1_exact']:.4f}, NO-FWD={tB['clean_nofwd_L1_exact']:.4f}")
    for row in tB["sweep"]:
        print(
            f"  Patch@L{row['patch_layer']:02d}: suppress(1-tok)->old={row['suppress_L1_flips_to_old']:.3f} (sb->0={row['suppress_sb_flips_to_0']:.3f}) | "
            f"inject(1-tok)->fwd={row['inject_C1_L1_flips_to_fwd']:.3f} (sb->1={row['inject_C1_sb_flips_to_1']:.3f}) | "
            f"inject(2-tok C01)->fwd={row['inject_C01_L1_flips_to_fwd']:.3f}"
        )

    print("\n=== EXP 4C: Causal Branch Squash Flip (Patch C_{0,0..1} NT->Taken) ===")
    for row in exp4["test_C_branch_squash_flip"]:
        print(
            f"  Patch@L{row['patch_layer']:02d}: commit[1..3]->True={row['commit_L1_3_flipped_true']:.3f} | "
            f"L1..3 ALU exact={row['L1_3_alu_all_exact']:.3f}"
        )


if __name__ == "__main__":
    main()
