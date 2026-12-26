#!/usr/bin/env python3
"""Generate 10 publication-grade SVG & PDF vector figures for Lain-V Mech Interp.

Reads strictly from research/mech_interp/data/*.json (zero hardcoded data points
where raw arrays exist). Uses clean English labels with Liberation Sans / DejaVu
Sans to guarantee zero CJK tofu boxes in any SVG/PDF renderer.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import TwoSlopeNorm
from matplotlib.patches import Patch

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
FIG_DIR = ROOT / "figures"

# Colorblind-safe technical palette
C_BLUE = "#2563EB"
C_NAVY = "#1E3A8A"
C_TEAL = "#0D9488"
C_AMBER = "#D97706"
C_RED = "#DC2626"
C_PURPLE = "#7C3AED"
C_SLATE = "#475569"
C_GRAY = "#94A3B8"
C_LIGHT = "#E2E8F0"
C_BG_SHADE = "#F1F5F9"
C_GREEN = "#059669"


def load_json(name: str) -> Any:
    path = DATA_DIR / name
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def setup_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Liberation Sans", "DejaVu Sans"],
            "font.size": 8.5,
            "axes.titlesize": 9.8,
            "axes.titleweight": "bold",
            "axes.labelsize": 8.6,
            "axes.labelcolor": "#1E293B",
            "axes.edgecolor": "#CBD5E1",
            "axes.linewidth": 0.8,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "xtick.color": "#334155",
            "ytick.color": "#334155",
            "xtick.labelsize": 7.7,
            "ytick.labelsize": 7.7,
            "legend.frameon": True,
            "legend.facecolor": "#FFFFFF",
            "legend.edgecolor": "#E2E8F0",
            "legend.fontsize": 7.3,
            "grid.color": "#E2E8F0",
            "grid.linewidth": 0.65,
            "grid.linestyle": "-",
            "figure.facecolor": "#FFFFFF",
            "axes.facecolor": "#FFFFFF",
            "svg.fonttype": "none",
            "pdf.fonttype": 42,
        }
    )


def panel_label(ax: plt.Axes, text: str, x: float = -0.10, y: float = 1.07) -> None:
    ax.text(
        x,
        y,
        text,
        transform=ax.transAxes,
        fontsize=10.5,
        fontweight="bold",
        color="#0F172A",
        va="bottom",
        ha="left",
    )


def save_fig(fig: plt.Figure, stem: str) -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    for ext in ("svg", "pdf"):
        out = FIG_DIR / f"{stem}.{ext}"
        fig.savefig(out, format=ext, bbox_inches="tight", pad_inches=0.14)
    plt.close(fig)
    print(f"saved {stem}.svg / .pdf")


# ---------------------------------------------------------------------------
# Figure 1: Exp 1 DAGs + Exp 2 Depth + Exp 3/5A Lane Wave & OoO
# ---------------------------------------------------------------------------
def make_fig1() -> None:
    e1 = load_json("part1_exp1_dag.json")
    rc = load_json("part1_exp1_reg_control.json")
    e2 = load_json("part1_exp2_depth_convergence.json")
    e3 = load_json("part1_exp3_early_completion.json")
    p5 = load_json("part5_cpu_microarch.json")

    fig = plt.figure(figsize=(14.0, 9.2))
    gs = gridspec.GridSpec(
        2,
        2,
        figure=fig,
        width_ratios=[1.18, 1.0],
        height_ratios=[1.05, 0.95],
        hspace=0.34,
        wspace=0.28,
    )

    # (a) Exp 1: All 28 DAGs exact accuracy (mixed_alu & add_only + reg control)
    ax = fig.add_subplot(gs[:, 0])
    dags_mix = e1["suites"]["mixed_alu"]["dags"]
    dags_add = {d["name"]: d for d in e1["suites"]["add_only"]["dags"]}
    dags_sorted = sorted(
        dags_mix,
        key=lambda d: (d["window_exact"]["rate"], dags_add[d["name"]]["window_exact"]["rate"]),
    )
    names = [d["name"] for d in dags_sorted]
    y = np.arange(len(names))
    mix_vals = [d["window_exact"]["rate"] for d in dags_sorted]
    add_vals = [dags_add[n]["window_exact"]["rate"] for n in names]

    h = 0.36
    ax.barh(y + h / 2, mix_vals, height=h, color=C_BLUE, alpha=0.9, label="mixed_alu (N=512)")
    ax.barh(y - h / 2, add_vals, height=h, color=C_TEAL, alpha=0.82, label="add_only (N=512)")

    sep_x, sep_y, rand_x, rand_y = [], [], [], []
    for i, nm in enumerate(names):
        if nm in rc["results"]:
            sep_x.append(rc["results"][nm]["max_sep"]["win_exact"]["rate"])
            sep_y.append(i)
            rand_x.append(rc["results"][nm]["random_distinct"]["win_exact"]["rate"])
            rand_y.append(i)
    ax.scatter(
        sep_x, sep_y, marker="D", s=22, color=C_AMBER, edgecolor="#78350F", linewidths=0.4,
        zorder=5, label="max_sep regs (N=256)"
    )
    ax.scatter(
        rand_x, rand_y, marker="o", s=18, facecolor="white", edgecolor=C_RED, linewidths=1.0,
        zorder=6, label="random_distinct (N=256)"
    )

    ax.set_yticks(y)
    ax.set_yticklabels(names, fontsize=7.0)
    ax.set_xlim(-0.02, 1.06)
    ax.set_ylim(-0.7, len(names) - 0.3)
    ax.set_xlabel("Window exact-match accuracy")
    ax.set_title("Exp 1: 28 Canonical 4-Lane RAW DAGs & Register Controls")
    ax.grid(axis="x", zorder=0)
    ax.axvline(1.0, color="#CBD5E1", lw=0.8, ls="--")
    # Callout for D1_0to3 register-ID sensitivity
    idx_0to3 = names.index("D1_0to3")
    ax.annotate(
        "rs2 ID sensitivity\n(max_sep = 1.000)",
        xy=(1.0, idx_0to3),
        xytext=(0.56, idx_0to3 - 1.55),
        fontsize=6.9,
        color="#92400E",
        bbox=dict(boxstyle="round,pad=0.22", fc="#FFFBEB", ec="#F59E0B", lw=0.7),
        arrowprops=dict(arrowstyle="->", color="#B45309", lw=0.8),
    )
    ax.legend(loc="lower right", ncol=1, fontsize=7.0)
    panel_label(ax, "(a)", x=-0.30, y=1.02)

    # (b) Exp 2: Depth vs convergence (pure 3-hop vs lane-3 confound control)
    ax_b = fig.add_subplot(gs[0, 1])
    for suite_key, color, lbl, mkr in [
        ("mixed_alu", C_BLUE, "mixed_alu", "o"),
        ("add_only", C_TEAL, "add_only", "s"),
        ("xor_only", C_AMBER, "xor_only", "^"),
    ]:
        s = e2["suites"][suite_key]
        c_p = s["correlation_pure_3hop_full_loop_gt"]
        c_l3 = s["correlation_lane3_only_full_loop_gt"]
        xs = np.array([0, 1, 2, 3], dtype=float)
        ax_b.plot(
            xs,
            c_p["linear_intercept"] + c_p["linear_slope"] * xs,
            color=color,
            lw=2.0,
            label=f"0->1->2->3 {lbl} (r={c_p['pearson_r']:.3f}, m={c_p['linear_slope']:.2f})",
        )
        ax_b.plot(
            xs,
            c_l3["linear_intercept"] + c_l3["linear_slope"] * xs,
            color=color,
            lw=1.3,
            ls="--",
            alpha=0.82,
            label=f"Lane-3 ctrl {lbl} (m={c_l3['linear_slope']:.2f})",
        )
        # Overlay exact per-lane mean from pure 3-hop topology if available
        pt = s["per_topology"]
        t3 = pt.get("D3_chain_0123") if isinstance(pt, dict) else next((x for x in pt if x.get("name") == "D3_chain_0123"), None)
        if t3 and "per_lane" in t3:
            ys = [pl["t_conv_gt"]["mean"] if isinstance(pl.get("t_conv_gt"), dict) else pl.get("mean_t_conv_gt") for pl in t3["per_lane"]]
            if all(v is not None for v in ys):
                ax_b.scatter(xs, ys, color=color, marker=mkr, s=30, zorder=5)

    ax_b.set_xticks([0, 1, 2, 3])
    ax_b.set_xticklabels(["d=0\n(L0)", "d=1\n(L1)", "d=2\n(L2)", "d=3\n(L3)"])
    ax_b.set_ylabel("Mean convergence loop (t_conv)")
    ax_b.set_ylim(2.5, 12.6)
    ax_b.set_title("Exp 2: RAW Depth vs Loop Convergence (Confound Split)")
    ax_b.grid(True, zorder=0)
    ax_b.legend(loc="upper left", fontsize=6.35, ncol=1)
    ax_b.text(
        0.98, 0.06,
        "~1.0 loop/hop: intrinsic lane wave\n~0.7-1.0 loop/hop: causal RAW delay",
        transform=ax_b.transAxes, ha="right", va="bottom", fontsize=6.9, color="#334155",
        bbox=dict(boxstyle="round,pad=0.25", fc=C_BG_SHADE, ec="#CBD5E1", lw=0.6),
    )
    panel_label(ax_b, "(b)", x=-0.12, y=1.04)

    # (c) Bottom-right split into two clean panels: (c) lane wave + freeze, (d) OoO completion
    gs_br = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=gs[1, 1], wspace=0.33)
    ax_c = fig.add_subplot(gs_br[0, 0])
    lanes = np.arange(4)
    par5a = p5["test_5a_superscalar_ooo"]["parallel_issue_5aa"]
    wave_series = [
        ("Exp3 mixed d=0", [pl["t_conv_gt"]["mean"] for pl in e3["suites"]["mixed_alu"]["observation"]["all_indep"]["per_lane"]], C_SLATE, "-"),
        ("5A xor d=0", [pl["t_conv_gt"]["all_stats"]["mean"] for pl in par5a["xor"]["per_lane"]], C_BLUE, "-"),
        ("5A add_rand", [pl["t_conv_gt"]["all_stats"]["mean"] for pl in par5a["add_rand"]["per_lane"]], C_TEAL, "-"),
        ("5A add_c24", [pl["t_conv_gt"]["all_stats"]["mean"] for pl in par5a["add_carry24"]["per_lane"]], C_RED, "-"),
        ("5A rot_ctrl", [x["mean"] for x in par5a["lane_rotated_control"]["per_lane_t_conv_mean"]], C_AMBER, "--"),
    ]
    for lbl, vals, col, ls in wave_series:
        ax_c.plot(lanes, vals, ls=ls, marker="o", ms=4.0, lw=1.6, color=col, label=lbl)

    # Annotate causal freeze xor@t=4
    fr_xor_t4 = p5["test_5a_superscalar_ooo"]["parallel_issue_causal_freeze"]["xor"]["by_loop_and_lane"]["4"]
    fr_txt = "Freeze t=4 (xor):\n" + " ".join([f"L{i}:{fr_xor_t4[f'L{i}']['lane_alu_ok']['rate']:.2f}" for i in range(4)])
    ax_c.text(
        0.04, 0.96, fr_txt, transform=ax_c.transAxes, ha="left", va="top", fontsize=6.05,
        color="#1E3A8A", bbox=dict(boxstyle="round,pad=0.2", fc="#EFF6FF", ec="#93C5FD", lw=0.6),
    )
    ax_c.set_xticks(lanes)
    ax_c.set_xticklabels([f"L{i}" for i in lanes])
    ax_c.set_ylim(2.3, 10.6)
    ax_c.set_ylabel("Mean t_conv (loops)")
    ax_c.set_title("Exp 3 & 5A: Intrinsic d=0 Wave", fontsize=9.0)
    ax_c.grid(True)
    ax_c.legend(loc="lower right", fontsize=5.85)
    panel_label(ax_c, "(c)", x=-0.22, y=1.05)

    # (d) Directional OoO completion (5A(b))
    ax_d = fig.add_subplot(gs_br[0, 1])
    ooo = p5["test_5a_superscalar_ooo"]["ooo_completion_5ab"]
    w = 0.26
    l0_x = [pl["t_conv_gt"]["all_stats"]["mean"] for pl in ooo["l0_xor_chain123"]["per_lane"]]
    l3_x = [pl["t_conv_gt"]["all_stats"]["mean"] for pl in ooo["chain012_l3_xor"]["per_lane"]]
    l3_a = [pl["t_conv_gt"]["all_stats"]["mean"] for pl in ooo["chain012_l3_add"]["per_lane"]]
    ax_d.bar(lanes - w, l0_x, width=w, color=C_BLUE, label="L0 indep + chain123")
    ax_d.bar(lanes, l3_x, width=w, color=C_AMBER, label="chain012 + L3 xor")
    ax_d.bar(lanes + w, l3_a, width=w, color=C_RED, alpha=0.85, label="chain012 + L3 add")
    # Highlight independent lanes with star markers
    ax_d.scatter([0 - w, 3, 3 + w], [l0_x[0] + 0.35, l3_x[3] + 0.35, l3_a[3] + 0.35],
                 marker="*", s=38, color="#0F172A", zorder=6, label="indep. lane")
    ax_d.set_xticks(lanes)
    ax_d.set_xticklabels([f"L{i}" for i in lanes])
    ax_d.set_ylim(0, 12.6)
    ax_d.set_ylabel("Mean t_conv (loops)")
    ax_d.set_title("5A(b): Directional OoO", fontsize=9.0)
    ax_d.grid(axis="y")
    p_l0 = ooo["l0_xor_chain123"]["ooo_stats"]["P_t_indep_lt_both"]["rate"]
    p_l3x = ooo["chain012_l3_xor"]["ooo_stats"]["P_t_indep_lt_both"]["rate"]
    p_l3a = ooo["chain012_l3_add"]["ooo_stats"]["P_t_indep_lt_both"]["rate"]
    note_lines = [
        f"L0<both: {p_l0:.3f}",
        f"L3x<both: {p_l3x:.3f}",
        f"L3a<both: {p_l3a:.3f}",
    ]
    ax_d.text(0.04, 0.96, "\n".join(note_lines), transform=ax_d.transAxes,
              ha="left", va="top", fontsize=6.0, color="#0F172A",
              bbox=dict(boxstyle="round,pad=0.2", fc=C_BG_SHADE, ec="#CBD5E1", lw=0.6))
    ax_d.legend(loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=2, fontsize=5.65)
    panel_label(ax_d, "(d)", x=-0.22, y=1.05)

    fig.suptitle("Superscalar RAW DAG Bottlenecks, Depth Scaling & Intrinsic Lane Wave", fontsize=12.0, fontweight="bold", y=0.985)
    save_fig(fig, "fig1_dag_depth_wave")


# ---------------------------------------------------------------------------
# Figure 2: Exp 4 Shared Heads + Exp 5 Spatio-Temporal 24x12 Heatmap
# ---------------------------------------------------------------------------
def make_fig2() -> None:
    e4 = load_json("part1_exp4_shared_heads.json")
    e5 = load_json("part1_exp5_timeshared_192.json")

    fig = plt.figure(figsize=(14.2, 6.9))
    gs = gridspec.GridSpec(
        2, 2, figure=fig, width_ratios=[1.02, 1.18], height_ratios=[0.30, 1.0],
        wspace=0.26, hspace=0.14
    )

    # (a) Exp 4: 24 shared heads ranking (mean vs zero ablation + raw_2_3hop marker)
    ax_a = fig.add_subplot(gs[:, 0])
    ranking = list(reversed(e4["ranking_by_mean_ablation"]))
    labels = [r["label"] for r in ranking]
    mean_drops = [r["mean_mean_drop_acc"] for r in ranking]
    zero_drops = [r["zero_mean_drop_acc"] for r in ranking]
    y = np.arange(len(labels))
    colors = [C_AMBER if ".CA." in lbl else (C_RED if lbl == "S1.SA.H6" else (C_TEAL if lbl == "S0.SA.H2" else C_BLUE)) for lbl in labels]

    ax_a.barh(y, mean_drops, height=0.66, color=colors, alpha=0.88, label="Mean ablation (avg 10 tasks)")
    ax_a.scatter(zero_drops, y, marker="x", s=26, color="#0F172A", linewidths=1.0, zorder=5, label="Zero ablation (avg 10 tasks)")
    ax_a.axvline(0.0, color="#334155", lw=0.8)

    # Callout S1.SA.H6 negative interference (-16.4% on raw_2_3hop)
    h6_raw = e4["heads"]["S1.SA.H6"]["modes"]["mean"]["tasks"]["raw_2_3hop"]["drop_acc"]["mean_diff"]
    ax_a.annotate(
        f"S1.SA.H6: raw_2_3hop\n{h6_raw:+.3f} (improves!)",
        xy=(mean_drops[0], 0),
        xytext=(0.14, 1.5),
        fontsize=6.9,
        color="#991B1B",
        bbox=dict(boxstyle="round,pad=0.22", fc="#FEF2F2", ec="#FCA5A5", lw=0.7),
        arrowprops=dict(arrowstyle="->", color=C_RED, lw=0.8),
    )
    idx_h2 = labels.index("S0.SA.H2")
    ax_a.annotate(
        "Pure RAW specialist\n(0.000 on indep/carry)",
        xy=(mean_drops[idx_h2], idx_h2),
        xytext=(0.45, idx_h2 - 0.8),
        fontsize=6.7,
        color="#115E59",
        bbox=dict(boxstyle="round,pad=0.2", fc="#F0FDFA", ec="#5EEAD4", lw=0.7),
        arrowprops=dict(arrowstyle="->", color=C_TEAL, lw=0.8),
    )
    ax_a.set_yticks(y)
    ax_a.set_yticklabels(labels, fontsize=7.2)
    ax_a.set_xlim(-0.08, 1.02)
    ax_a.set_xlabel("Mean exact-match accuracy drop (higher = more critical)")
    ax_a.set_title("Exp 4: Shared Head Ablation Ranking (16 SA + 8 CA, N=512)")
    ax_a.grid(axis="x", zorder=0)
    legend_handles = [
        Patch(fc=C_AMBER, label="CA head (S0 only)"),
        Patch(fc=C_BLUE, label="SA head"),
        Patch(fc=C_TEAL, label="S0.SA.H2 (RAW)"),
        Patch(fc=C_RED, label="S1.SA.H6 (interference)"),
        plt.Line2D([0], [0], marker="x", color="#0F172A", lw=0, ms=5, label="Zero ablation"),
    ]
    ax_a.legend(handles=legend_handles, loc="lower right", fontsize=6.8)
    panel_label(ax_a, "(a)", x=-0.19, y=1.02)

    # (b) top marginal curve: CA front-loaded at t=0 vs SA mid-loop peak
    ax_top = fig.add_subplot(gs[0, 1])
    loops = np.arange(12)
    ph = e5["phase_aggregate_mean_drop_acc"]
    ax_top.plot(loops, ph["ca_by_loop_mean"], marker="s", ms=3.8, lw=1.8, color=C_AMBER, label="CA mean drop (8 heads)")
    ax_top.plot(loops, ph["sa_by_loop_mean"], marker="o", ms=3.8, lw=1.8, color=C_BLUE, label="SA mean drop (16 heads)")
    ax_top.set_xlim(-0.5, 11.5)
    ax_top.set_xticks(loops)
    ax_top.set_xticklabels([])
    ax_top.set_ylabel("Mean drop")
    ax_top.set_title("Exp 5: Time-Shared 288 Head-Positions (Mean Ablation, N=320)")
    ax_top.grid(True, zorder=0)
    ax_top.legend(loc="upper right", fontsize=7.0)
    panel_label(ax_top, "(b)", x=-0.14, y=1.10)

    # (b) main heatmap 24 x 12
    ax_hm = fig.add_subplot(gs[1, 1])
    row_labels = e5["heatmap_row_order"]["ca"] + e5["heatmap_row_order"]["sa"]
    hm_raw = e5["heatmaps"]["mean_drop_acc"]
    if isinstance(hm_raw, dict):
        mat_ca = np.array(hm_raw["ca"], dtype=float)
        mat_sa = np.array(hm_raw["sa"], dtype=float)
        mat = np.vstack([mat_ca, mat_sa])
    else:
        mat = np.array(hm_raw, dtype=float)

    vmax = max(0.52, float(np.nanmax(mat)))
    norm = TwoSlopeNorm(vmin=-0.03, vcenter=0.0, vmax=vmax)
    im = ax_hm.imshow(mat, aspect="auto", cmap="RdYlBu_r", norm=norm, interpolation="nearest")
    ax_hm.axhline(7.5, color="#0F172A", lw=1.4, ls="--")
    ax_hm.set_xticks(loops)
    ax_hm.set_xticklabels([f"t={i}" for i in loops], fontsize=7.2)
    ax_hm.set_yticks(np.arange(len(row_labels)))
    ax_hm.set_yticklabels(row_labels, fontsize=6.7)
    ax_hm.set_xlabel("Loop iteration (0..11)")
    cbar = fig.colorbar(im, ax=ax_hm, fraction=0.035, pad=0.025)
    cbar.set_label("Composite accuracy drop", fontsize=7.8)
    cbar.ax.tick_params(labelsize=7.0)

    # Annotate top hotspots inside heatmap
    for r in range(mat.shape[0]):
        for c in range(mat.shape[1]):
            val = mat[r, c]
            if val >= 0.12:
                txt_col = "white" if val >= 0.30 else "#0F172A"
                ax_hm.text(c, r, f"{val:.2f}", ha="center", va="center", fontsize=5.3, color=txt_col, fontweight="bold")
    ax_hm.text(11.38, 3.5, "CA\n(S0)", ha="right", va="center", fontsize=6.8, color="#475569", fontweight="bold")
    ax_hm.text(11.38, 15.5, "SA\n(S0/S1)", ha="right", va="center", fontsize=6.8, color="#475569", fontweight="bold")

    fig.suptitle("Attention Head Specialization: Shared Roles & Spatio-Temporal Phase Dynamics", fontsize=11.8, fontweight="bold", y=0.98)
    save_fig(fig, "fig2_head_ablation_heatmap")


# ---------------------------------------------------------------------------
# Figure 3: S0.SA.H2 Double Dissociation, QK Hamming, OV Swap, Path Patching
# ---------------------------------------------------------------------------
def make_fig3() -> None:
    e6 = load_json("part1_exp6_s0h2.json")
    e7 = load_json("part2_exp7_qk_hamming.json")
    e8 = load_json("part2_exp8_ov_circuit.json")
    p4e = load_json("part4_eap_circuit.json")

    fig, axes = plt.subplots(2, 2, figsize=(13.8, 8.6))
    plt.subplots_adjust(wspace=0.30, hspace=0.34)

    # (a) Exp 6 Double dissociation: S0.SA.H2 vs S0.SA.H7
    ax = axes[0, 0]
    def extract_e6(head_lbl: str) -> list[float]:
        m = e6["heads"][head_lbl]["modes"]["mean"]
        raw_vals = [v["consumer_drop_acc"]["mean_diff"] for v in m["raw_by_hop_and_port"].values()]
        ind_vals = [v["drop_acc"]["mean_diff"] if "drop_acc" in v else v["consumer_drop_acc"]["mean_diff"] for v in m["indep_ops"].values()]
        mem = m["memory"]
        br = m["branches"]
        def drop_of_mem(k: str, field: str) -> float:
            d = mem[k].get("drop", {})
            return float(d.get(field, d.get("all_ok", 0.0)))
        def drop_of_br(k: str) -> float:
            item = br[k]
            if "drop_acc" in item and isinstance(item["drop_acc"], dict):
                return float(item["drop_acc"]["mean_diff"])
            if "cond_drop_acc" in item and isinstance(item["cond_drop_acc"], dict):
                return float(item["cond_drop_acc"]["mean_diff"])
            if "drop" in item and isinstance(item["drop"], dict):
                return float(next((item["drop"][fk] for fk in ("cond_acc", "br_acc", "all_ok", "taken_acc") if fk in item["drop"]), 0.0))
            return 0.0
        ld_raw = drop_of_mem("load_base_raw", "addr_acc")
        st_addr = drop_of_mem("store_addr_raw", "addr_acc")
        st_data = drop_of_mem("store_data_raw", "store_data_acc")
        ld_ind = drop_of_mem("load_base_indep", "addr_acc")
        br_nonraw = float(np.mean([drop_of_br("taken"), drop_of_br("not_taken")]))
        br_raw = float(np.mean([drop_of_br("raw_taken"), drop_of_br("raw_not_taken")]))
        return [float(np.mean(raw_vals)), ld_raw, st_addr, st_data, br_raw, float(np.mean(ind_vals)), br_nonraw, ld_ind]

    cats = [
        "RAW\n(12 pairs)", "LD base\nRAW", "ST addr\nRAW", "ST data\nRAW",
        "BR cond\nRAW", "Indep\n(all_ok+PC)", "BR\nnon-RAW", "LD base\nindep"
    ]
    h2_vals = extract_e6("S0.SA.H2")
    h7_vals = extract_e6("S0.SA.H7")
    x = np.arange(len(cats))
    w = 0.36
    b1 = ax.bar(x - w / 2, h2_vals, width=w, color=C_TEAL, label="S0.SA.H2 (RAW specialist)")
    b2 = ax.bar(x + w / 2, h7_vals, width=w, color=C_PURPLE, label="S0.SA.H7 (next_pc; all_ok drop)")
    for bars in (b1, b2):
        for bar in bars:
            hv = bar.get_height()
            if hv > 0.02:
                ax.text(bar.get_x() + bar.get_width() / 2, hv + 0.02, f"{hv:.2f}", ha="center", va="bottom", fontsize=5.8)
    ax.set_xticks(x)
    ax.set_xticklabels(cats, fontsize=6.7)
    ax.set_ylim(-0.04, 1.15)
    ax.set_ylabel("Accuracy drop (mean ablation)")
    ax.set_title("Exp 6: S0.SA.H2 vs S0.SA.H7 Double Dissociation")
    ax.grid(axis="y")
    ax.legend(loc="upper right", fontsize=7.0)
    panel_label(ax, "(a)", x=-0.12, y=1.04)

    # (b) Exp 7 QK Hamming step filter
    ax = axes[0, 1]
    hs = np.arange(6)
    s0h2_e7 = next(r for r in e7["all_sa_B_same_bit"] if r["label"] == "S0.H2")
    s1h1_e7 = next(r for r in e7["all_sa_C1_to_C1"] if r["label"] == "S1.H1")
    cah2_e7 = next(r for r in e7["all_ca_C1_to_prod_rd"] if r["label"] == "CA.H2")
    def unpack_H(arr):
        if isinstance(arr, dict):
            return [arr[str(i)]["mean"] if isinstance(arr[str(i)], dict) else arr[str(i)] for i in range(6)]
        return [x["mean"] if isinstance(x, dict) else x for x in arr]
    s0h2_l = unpack_H(s0h2_e7["peak_logit_by_H"])
    s1h1_l = unpack_H(s1h1_e7["peak_logit_by_H"])
    cah2_l = unpack_H(cah2_e7["peak_logit_by_H"])
    ax.plot(hs, s0h2_l, marker="o", ms=5, lw=2.2, color=C_TEAL,
            label=f"S0.H2 B->B t={s0h2_e7['peak_loop']} (gap={s0h2_e7['gap_H0_minus_H1_peak_logit']:+.2f})")
    ax.plot(hs, s1h1_l, marker="s", ms=4.5, lw=1.9, color=C_RED,
            label=f"S1.H1 C1->C1 t={s1h1_e7['peak_loop']} (gap={s1h1_e7['gap_H0_minus_H1_peak_logit']:+.2f})")
    ax.plot(hs, cah2_l, marker="^", ms=4.5, lw=1.8, color=C_AMBER, ls="--",
            label=f"CA.H2 C1->rd t={cah2_e7['peak_loop']} (gap={cah2_e7['gap_H0_minus_H1_peak_logit']:+.2f})")
    # Also draw S0.H2 attn fraction on secondary axis
    ax2 = ax.twinx()
    s0h2_a = unpack_H(s0h2_e7["peak_attn_by_H"])
    ax2.plot(hs, s0h2_a, marker="D", ms=3.8, lw=1.3, ls=":", color=C_NAVY, label="S0.H2 attn weight (right)")
    ax2.set_ylabel("S0.H2 attention probability", color=C_NAVY, fontsize=8.0)
    ax2.tick_params(axis="y", labelcolor=C_NAVY, labelsize=7.3)
    ax2.set_ylim(-0.02, 0.92)
    ax2.spines["top"].set_visible(False)

    ax.set_xticks(hs)
    ax.set_xticklabels([f"H={i}" for i in hs])
    ax.set_xlabel("Register-index Hamming distance H(rs1, rd)")
    ax.set_ylabel("Mean pre-softmax QK logit")
    ax.set_title("Exp 7: QK Hamming Step-Function Filter")
    ax.grid(True)
    lines1, labels1 = ax.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax.legend(lines1 + lines2, labels1 + labels2, loc="center right", fontsize=6.5)
    panel_label(ax, "(b)", x=-0.12, y=1.04)

    # (c) Exp 8: OV causal value swap + S0.H2 loop sweep
    ax = axes[1, 0]
    sel = e8["selected_head_analyses"]
    sa_sel = [s for s in sel if s["kind"] == "SA"]
    h_names = [s["label"] for s in sa_sel]
    swap_vals = []
    for s in sa_sel:
        ov = s["causal_ov_value_swap"]
        val = 0.0
        for row in ov:
            if row.get("mode") == "v_src_B0" and len(row.get("loops", [])) > 1:
                cand = row["L1_exact_B"]["p"] if isinstance(row.get("L1_exact_B"), dict) else float(row.get("L1_exact_B", 0.0))
                val = max(val, float(cand))
        swap_vals.append(val)
    xh = np.arange(len(h_names))
    bar_cols = [C_TEAL if n == "S0.H2" else C_SLATE for n in h_names]
    bars = ax.bar(xh, swap_vals, width=0.58, color=bar_cols, alpha=0.9)
    for bar, v in zip(bars, swap_vals):
        ax.text(bar.get_x() + bar.get_width() / 2, v + 0.025, f"{v:.3f}", ha="center", va="bottom", fontsize=6.8, fontweight="bold")
    ax.set_xticks(xh)
    ax.set_xticklabels(h_names, fontsize=7.6)
    ax.set_ylim(0, 1.16)
    ax.set_ylabel("Causal OV V-swap exact-flip rate")
    ax.set_title("Exp 8: Causal OV Value-Transfer Swap (Q/K Fixed, N=400)")
    ax.grid(axis="y")
    # Inset: S0.H2 Logit-Lens across loops t=0..11
    ins = ax.inset_axes([0.42, 0.43, 0.54, 0.48])
    sw = e8["s0h2_loop_sweep"]
    tl = [x["loop"] for x in sw]
    un_acc = [x["logit_lens_vs_src_alu"]["unnorm_acc"] for x in sw]
    mg_acc = [x["logit_lens_vs_src_alu"]["marginal_ln_delta_acc"] for x in sw]
    ins.plot(tl, un_acc, lw=1.6, marker="o", ms=3, color=C_BLUE, label="Unnorm LL")
    ins.plot(tl, mg_acc, lw=1.4, marker="s", ms=2.7, ls="--", color=C_AMBER, label="LN marg.")
    ins.set_title("S0.H2 SRC-ALU readout", fontsize=6.6, pad=2)
    ins.set_xticks([0, 3, 6, 9, 11])
    ins.set_ylim(0.45, 1.05)
    ins.tick_params(labelsize=6.0)
    ins.grid(True, lw=0.4)
    ins.legend(loc="lower right", fontsize=5.6)
    panel_label(ax, "(c)", x=-0.12, y=1.04)

    # (d) Part 4 Path Patching route decomposition
    ax = axes[1, 1]
    pp_h2 = p4e["path_patching_raw_S0_H2"]["all_loops_patched_lane1_slots"]
    pp_h0 = p4e["path_patching_raw_S0_H0_control"]["all_loops_patched_lane1_slots"]
    routes = [
        ("Total S0.SA.H2", pp_h2["total_h2"], C_TEAL),
        ("H2 -> S0+S1 FFN (no dir)", pp_h2["h2_to_ffn_only_no_direct"], C_NAVY),
        ("H2 -> later SA (no dir)", pp_h2["h2_to_later_sa_only_no_direct"], C_PURPLE),
        ("H2 -> S0.FFN only (free)", pp_h2["h2_to_ffn_then_all_downstream"], C_BLUE),
        ("H2 -> direct residual", pp_h2["h2_to_direct_residual_only"], C_AMBER),
        ("H2 -> later CA (no dir)", pp_h2["h2_to_later_ca_only_no_direct"], C_GRAY),
        ("Control: S0.SA.H0", pp_h0["total_h2"] if "total_h2" in pp_h0 else next(iter(pp_h0.values())), C_RED),
    ]
    r_labels = [r[0] for r in reversed(routes)]
    r_means = [r[1]["norm_effect_frac"]["mean"] for r in reversed(routes)]
    r_lo = [r[1]["norm_effect_frac"]["mean"] - r[1]["norm_effect_frac"]["ci95"][0] for r in reversed(routes)]
    r_hi = [r[1]["norm_effect_frac"]["ci95"][1] - r[1]["norm_effect_frac"]["mean"] for r in reversed(routes)]
    r_flips = [r[1]["flipped_bit_rate"]["mean"] for r in reversed(routes)]
    r_cols = [r[2] for r in reversed(routes)]
    yr = np.arange(len(r_labels))
    ax.barh(yr, r_means, xerr=[r_lo, r_hi], height=0.60, color=r_cols, alpha=0.88, capsize=2.5, error_kw=dict(lw=1.0))
    for yi, m, fl in zip(yr, r_means, r_flips):
        ax.text(max(m, 0.0) + 0.025, yi, f"{m:+.3f}  (flip={fl:.2f})", va="center", ha="left", fontsize=6.5, color="#0F172A")
    ax.axvline(0.0, color="#334155", lw=0.8)
    ax.set_yticks(yr)
    ax.set_yticklabels(r_labels, fontsize=7.3)
    ax.set_xlim(-0.08, 1.38)
    ax.set_xlabel("Normalized causal effect fraction (N=128 pairs)")
    ax.set_title("Part 4: Path Patching from S0.SA.H2 (All-Loop Route Split)")
    ax.grid(axis="x")
    panel_label(ax, "(d)", x=-0.12, y=1.04)

    fig.suptitle("Anatomy of the Pure RAW-Forwarding Head S0.SA.H2", fontsize=12.0, fontweight="bold", y=0.965)
    save_fig(fig, "fig3_s0h2_double_dissociation")


# ---------------------------------------------------------------------------
# Figure 4: Exp 9 Carry Prefix Adder + Part 4 Boundless DAS
# ---------------------------------------------------------------------------
def make_fig4() -> None:
    e9 = load_json("part2_exp9_carry_depth.json")
    das = load_json("part4_das_subspace.json")

    fig, axes = plt.subplots(2, 2, figsize=(13.6, 8.2))
    plt.subplots_adjust(wspace=0.28, hspace=0.35)

    # (a) Exp 9: ADD / SUB / XOR t_conv vs carry chain length L
    ax = axes[0, 0]
    Ls = np.array(e9["chain_lengths"], dtype=float)
    for key, col, mkr, lbl in [
        ("add_carry_suite", C_BLUE, "o", "ADD"),
        ("sub_borrow_control", C_TEAL, "s", "SUB (borrow)"),
        ("xor_zero_carry_control", C_GRAY, "^", "XOR (0-carry ctrl)"),
    ]:
        ys = [r["t_conv_half_loop"]["mean"] if isinstance(r["t_conv_half_loop"], dict) else r["t_conv_half_loop"] for r in e9[key]]
        ax.plot(Ls, ys, marker=mkr, ms=4.5, lw=1.9, color=col, label=lbl)

    fits = e9["add_depth_model_fits"]["t_conv_half_loop"]["fits"]
    lgrid = np.linspace(0, 31, 150)
    f_log = fits["log2_plus1"]
    f_lin = fits["linear"]
    ax.plot(lgrid, f_log["a"] + f_log["b"] * np.log2(lgrid + 1.0), ls="--", lw=1.4, color=C_NAVY,
            label=f"log2(L+1) R2={f_log['r2']:.3f}")
    ax.plot(lgrid, f_lin["a"] + f_lin["b"] * lgrid, ls=":", lw=1.4, color=C_RED,
            label=f"linear R2={f_lin['r2']:.3f}")
    ax.set_xlabel("Carry/borrow chain length L (bits)")
    ax.set_ylabel("Mean convergence loop (half-loop readout)")
    ax.set_title("Exp 9: Carry-Chain Length vs Compute Depth (N=320/L)")
    ax.set_ylim(2.7, 5.7)
    ax.grid(True)
    ax.legend(loc="upper left", fontsize=6.7)
    panel_label(ax, "(a)", x=-0.12, y=1.04)

    # (b) Exp 9: Per-bit wavefront ADD_L31
    ax = axes[0, 1]
    wf = e9["per_bit_wavefronts"]["ADD_L31"]
    bits = np.array([b["bit_k"] for b in wf["per_bit"]], dtype=float)
    tc = np.array([b["t_conv_half_loop"]["mean"] for b in wf["per_bit"]], dtype=float)
    lo = np.array([b["t_conv_half_loop"]["lo"] for b in wf["per_bit"]], dtype=float)
    hi = np.array([b["t_conv_half_loop"]["hi"] for b in wf["per_bit"]], dtype=float)
    ax.fill_between(bits, lo, hi, color=C_BLUE, alpha=0.18)
    ax.plot(bits, tc, marker="o", ms=3.4, lw=1.7, color=C_BLUE, label="Observed ADD L=31 (95% CI)")
    wf_fits = wf["wavefront_fits"]
    bgrid = np.linspace(0, 31, 150)
    for fk, col, ls, lbl in [
        ("log2_plus1", C_TEAL, "--", "O(log L) prefix-tree"),
        ("linear", C_RED, ":", "O(L) ripple-carry"),
    ]:
        if fk in wf_fits:
            fd = wf_fits[fk]
            if fk == "log2_plus1":
                yfit = fd["a"] + fd["b"] * np.log2(bgrid + 1.0)
            else:
                yfit = fd["a"] + fd["b"] * bgrid
            ax.plot(bgrid, yfit, color=col, ls=ls, lw=1.6, label=f"{lbl} (R2={fd['r2']:.3f})")
    ax.set_xlabel("Bit position k (0 = LSB, 31 = MSB)")
    ax.set_ylabel("Mean convergence loop (t_conv)")
    ax.set_title("Exp 9: ADD L=31 Per-Bit Wavefront (Prefix Tree vs Ripple)")
    ax.set_xlim(-0.5, 31.5)
    ax.grid(True)
    ax.legend(loc="lower right", fontsize=6.9)
    panel_label(ax, "(b)", x=-0.12, y=1.04)

    # (c) Part 4 Boundless DAS: C_16 at B_{0,16}
    ax = axes[1, 0]
    c16 = das["carry_c16_site_b0_16"]
    c15 = das["carry_c16_site_b0_15_control"]
    by_t: dict[int, list] = {}
    for row in c16:
        by_t.setdefault(row["t_loop"], []).append(row)
    for t_val, col, mkr in [(4, C_GRAY, "^"), (6, C_AMBER, "s"), (8, C_BLUE, "o")]:
        rows = sorted(by_t[t_val], key=lambda r: r["d_sub"])
        ds = [r["d_sub"] for r in rows]
        iia = [r["das_bit_iia"]["mean"] for r in rows]
        yerr_lo = [r["das_bit_iia"]["mean"] - r["das_bit_iia"]["ci95"][0] for r in rows]
        yerr_hi = [r["das_bit_iia"]["ci95"][1] - r["das_bit_iia"]["mean"] for r in rows]
        ax.errorbar(ds, iia, yerr=[yerr_lo, yerr_hi], marker=mkr, ms=4.8, lw=1.9, color=col, capsize=2.5, label=f"B_{{0,16}}, t={t_val}")
    # Random ortho baseline at t=8
    rows8 = sorted(by_t[8], key=lambda r: r["d_sub"])
    ax.plot([r["d_sub"] for r in rows8], [r["random_ortho_bit_iia_mean"] for r in rows8],
            ls=":", lw=1.3, color="#64748B", label="Random O(256) ctrl (t=8)")
    # B_{0,15} control d=4
    c15_s = sorted(c15, key=lambda r: r["t_loop"])
    ax.scatter([r["d_sub"] + 0.35 for r in c15_s], [r["das_bit_iia"]["mean"] for r in c15_s],
               marker="X", s=38, color=C_RED, zorder=6, label="B_{0,15} ctrl (d=4, t=4/6/8)")
    ax.set_xscale("log", base=2)
    ax.set_xticks([1, 2, 4, 8, 16])
    ax.set_xticklabels(["1", "2", "4", "8", "16"])
    ax.set_ylim(-0.04, 1.09)
    ax.set_xlabel("Intervention subspace dimension d")
    ax.set_ylabel("Carry bit IIA (test N=512)")
    ax.set_title("Part 4 Boundless DAS: Exact 1-D Carry Subspace C_16")
    ax.grid(True)
    ax.legend(loc="center right", fontsize=6.5)
    panel_label(ax, "(c)", x=-0.12, y=1.04)

    # (d) Part 4 Boundless DAS: Dual-RAW {0,1}->2 subspace collision & asymmetry
    ax = axes[1, 1]
    dual = das["dual_raw_collision_lane2"]
    # Pick d_sub = 8 (or largest available) across t=4,6,8
    avail_ds = sorted({r["d_sub"] for r in dual})
    d_pick = 8 if 8 in avail_ds else avail_ds[-1]
    d_rows = sorted([r for r in dual if r["d_sub"] == d_pick], key=lambda r: r["t_loop"])
    ts = [r["t_loop"] for r in d_rows]
    u0 = [r["U0_lane0_val"]["das_bit_iia"]["mean"] for r in d_rows]
    u1 = [r["U1_lane1_val"]["das_bit_iia"]["mean"] for r in d_rows]
    u0_e = [[r["U0_lane0_val"]["das_bit_iia"]["mean"] - r["U0_lane0_val"]["das_bit_iia"]["ci95"][0] for r in d_rows],
            [r["U0_lane0_val"]["das_bit_iia"]["ci95"][1] - r["U0_lane0_val"]["das_bit_iia"]["mean"] for r in d_rows]]
    u1_e = [[r["U1_lane1_val"]["das_bit_iia"]["mean"] - r["U1_lane1_val"]["das_bit_iia"]["ci95"][0] for r in d_rows],
            [r["U1_lane1_val"]["das_bit_iia"]["ci95"][1] - r["U1_lane1_val"]["das_bit_iia"]["mean"] for r in d_rows]]
    cos_vals = []
    for r in d_rows:
        go = r.get("grassmann_overlap", {})
        cv = go.get("mean_cos", go.get("mean_abs_cos", go.get("overlap_mean_cos", 0.0)))
        if cv == 0.0 and isinstance(go, dict):
            for gk, gv in go.items():
                if "cos" in gk and "rand" not in gk and isinstance(gv, (int, float)):
                    cv = float(gv)
                    break
        cos_vals.append(float(cv))
    xd = np.arange(len(ts))
    w = 0.34
    ax.bar(xd - w / 2, u0, yerr=u0_e, width=w, color=C_RED, alpha=0.84, capsize=2.5, label=f"U_0 (lane 0, d={d_pick})")
    ax.bar(xd + w / 2, u1, yerr=u1_e, width=w, color=C_TEAL, alpha=0.90, capsize=2.5, label=f"U_1 (lane 1, d={d_pick})")
    ax.axhline(0.5, color="#64748B", ls="--", lw=0.9, label="Chance (0.50)")
    for i, (v0, v1) in enumerate(zip(u0, u1)):
        ax.text(i - w / 2, v0 + 0.025, f"{v0:.3f}", ha="center", va="bottom", fontsize=6.4)
        ax.text(i + w / 2, v1 + 0.025, f"{v1:.3f}", ha="center", va="bottom", fontsize=6.4)
    if any(c > 0 for c in cos_vals):
        ax2 = ax.twinx()
        ax2.plot(xd, cos_vals, marker="D", ms=5, lw=1.7, ls="-.", color=C_PURPLE, label="cos(U_0, U_1) (right)")
        ax2.set_ylabel("Subspace mean cosine", color=C_PURPLE, fontsize=8.0)
        ax2.tick_params(axis="y", labelcolor=C_PURPLE, labelsize=7.3)
        ax2.set_ylim(0, 1.0)
        ax2.spines["top"].set_visible(False)
        l1, lb1 = ax.get_legend_handles_labels()
        l2, lb2 = ax2.get_legend_handles_labels()
        ax.legend(l1 + l2, lb1 + lb2, loc="upper left", fontsize=6.4)
    else:
        ax.legend(loc="upper left", fontsize=6.7)
    ax.set_xticks(xd)
    ax.set_xticklabels([f"t={t}" for t in ts])
    ax.set_ylim(0, 1.16)
    ax.set_ylabel("Bit IIA (test N=512)")
    ax.set_title(f"Part 4 DAS: Dual-RAW {{0,1}}->2 Collision (d={d_pick})")
    ax.grid(axis="y")
    panel_label(ax, "(d)", x=-0.12, y=1.04)

    fig.suptitle("Logarithmic Prefix Adder, Carry Subspace & Dual-RAW Collision Geometry", fontsize=12.0, fontweight="bold", y=0.965)
    save_fig(fig, "fig4_carry_adder_and_das")


# ---------------------------------------------------------------------------
# Figure 5: Exp 10 FFN Selectivity & Cluster Ablation + Exp 12 4-Control Patching
# ---------------------------------------------------------------------------
def make_fig5() -> None:
    e10 = load_json("part2_exp10_ffn_gate.json")
    e12 = load_json("part2_exp12_patching_controls.json")

    fig = plt.figure(figsize=(14.2, 8.6))
    gs = gridspec.GridSpec(2, 4, figure=fig, height_ratios=[0.95, 1.0], wspace=0.30, hspace=0.40)

    # (a) Exp 10: Held-out causal cluster ablation (K=32 and K=64)
    ax_a = fig.add_subplot(gs[0, :2])
    clusters = e10["causal_cluster_ablation"]
    fams = [c["family"] for c in clusters]
    k32 = [next(x for x in c["k_sweep"] if x["K"] == 32) for c in clusters]
    k64 = [next(x for x in c["k_sweep"] if x["K"] == 64) for c in clusters]
    xf = np.arange(len(fams))
    w = 0.21
    ax_a.bar(xf - 1.5 * w, [x["top_target_drop"] for x in k32], width=w, color=C_BLUE, label="Target drop (K=32)")
    ax_a.bar(xf - 0.5 * w, [x["top_target_drop"] for x in k64], width=w, color=C_NAVY, label="Target drop (K=64)")
    ax_a.bar(xf + 0.5 * w, [x["top_collateral_drop"] for x in k64], width=w, color=C_AMBER, label="Collateral drop (K=64)")
    ax_a.bar(xf + 1.5 * w, [x.get("rand_target_drop_mean", 0.0) for x in k64], width=w, color=C_GRAY, label="Random ctrl (K=64)")
    for i, (x32, x64) in enumerate(zip(k32, k64)):
        if x32["top_target_drop"] > 0.05:
            ax_a.text(i - 1.5 * w, x32["top_target_drop"] + 0.02, f"{x32['top_target_drop']:.2f}", ha="center", va="bottom", fontsize=6.0)
        if x64["top_target_drop"] > 0.05:
            ax_a.text(i - 0.5 * w, x64["top_target_drop"] + 0.02, f"{x64['top_target_drop']:.2f}", ha="center", va="bottom", fontsize=6.0)
    ax_a.set_xticks(xf)
    ax_a.set_xticklabels(fams, fontsize=7.8)
    ax_a.set_ylim(-0.02, 1.02)
    ax_a.set_ylabel("Held-out exact-match drop")
    ax_a.set_title("Exp 10: Held-Out FFN SwiGLU Cluster Ablation (d_ff=688)")
    ax_a.grid(axis="y")
    ax_a.legend(loc="upper right", fontsize=6.9, ncol=2)
    panel_label(ax_a, "(a)", x=-0.08, y=1.05)

    # (b) Exp 10: Selective neurons (unsigned AUROC > 0.95) across loops
    ax_b = fig.add_subplot(gs[0, 2:])
    for site_key, col_s0, col_s1, prefix in [
        ("B0_mean_selectivity", C_BLUE, C_TEAL, "B0_mean"),
        ("C0_ctrl_selectivity", C_AMBER, C_RED, "C0_ctrl"),
    ]:
        rows = e10[site_key]["per_sublayer_loop"]
        s0 = sorted([r for r in rows if r["sublayer"] == 0], key=lambda r: r["loop"])
        s1 = sorted([r for r in rows if r["sublayer"] == 1], key=lambda r: r["loop"])
        ax_b.plot([r["loop"] for r in s0], [r["n_neurons_auroc_gt_95"] for r in s0],
                  marker="o", ms=3.5, lw=1.6, ls="--", color=col_s0, label=f"{prefix} S0")
        ax_b.plot([r["loop"] for r in s1], [r["n_neurons_auroc_gt_95"] for r in s1],
                  marker="s", ms=3.5, lw=1.8, color=col_s1, label=f"{prefix} S1")
    ax_b.set_xticks(np.arange(12))
    ax_b.set_xticklabels([f"t={i}" for i in range(12)], fontsize=7.0)
    ax_b.set_ylabel("Neurons w/ AUROC > 0.95 (of 688)")
    ax_b.set_title("Exp 10: Instruction-Selective SwiGLU Neurons by Loop")
    ax_b.grid(True)
    ax_b.legend(loc="upper right", fontsize=6.9, ncol=2)
    panel_label(ax_b, "(b)", x=-0.08, y=1.05)

    # (c)-(f) Exp 12: 4-control activation patching across 4 key tasks
    task_specs = [
        ("raw_1hop_patch_src_B0", "RAW 1-hop src B0", "(c)"),
        ("raw_3hop_cascade_patch_src_B0", "RAW 3-hop src B0", "(d)"),
        ("carry24_patch_full_B0", "Carry-24 full B0", "(e)"),
        ("scoreboard_C1_suppress_fwd", "Scoreboard C1", "(f)"),
    ]
    tmap = {t["task"]: t for t in e12["tasks"]}
    for idx, (tkey, title, plbl) in enumerate(task_specs):
        ax = fig.add_subplot(gs[1, idx])
        t = tmap[tkey]
        layers = [r["patch_layer"] for r in t["sweep"]]
        tgt = [r["conditions"]["target"]["target_flip_rate"]["p"] for r in t["sweep"]]
        rp = [r["conditions"]["random_position"]["target_flip_rate"]["p"] for r in t["sweep"]]
        rs = [r["conditions"]["random_sample"]["target_flip_rate"]["p"] for r in t["sweep"]]
        # Pick same_value preservation key
        sv_key = next((k for k in t["sweep"][0]["conditions"] if k.startswith("same_value")), None)
        if sv_key:
            sv = [r["conditions"][sv_key]["base_preservation_rate"]["p"] for r in t["sweep"]]
        else:
            sv = None
        ax.plot(layers, tgt, marker="o", ms=4, lw=2.0, color=C_BLUE, label="Target flip")
        ax.plot(layers, rp, marker="s", ms=3.5, lw=1.4, ls="--", color=C_AMBER, label="Rand-pos flip")
        ax.plot(layers, rs, marker="^", ms=3.5, lw=1.4, ls=":", color=C_RED, label="Rand-sample flip")
        if sv is not None:
            ax.plot(layers, sv, marker="D", ms=3.3, lw=1.6, color=C_GREEN, label="Same-val preserve")
        ax.set_ylim(-0.05, 1.09)
        ax.set_xlabel("Patch half-step (L)")
        if idx == 0:
            ax.set_ylabel("Rate (N=320 pairs)")
        ax.set_title(title, fontsize=9.0)
        ax.grid(True)
        if idx == 0:
            ax.legend(loc="center left", fontsize=6.1, bbox_to_anchor=(0.0, 0.34))
        panel_label(ax, plbl, x=-0.16, y=1.05)

    fig.suptitle("FFN SwiGLU Selectivity & 4-Control Causal Activation Patching", fontsize=12.0, fontweight="bold", y=0.97)
    save_fig(fig, "fig5_ffn_and_patching_controls")


# ---------------------------------------------------------------------------
# Figure 6: Exp 11 T=1..32 + Part 4 Jacobian Spectrum + Test 5K Denoising
# ---------------------------------------------------------------------------
def make_fig6() -> None:
    e11 = load_json("part2_exp11_recurrent_t32.json")
    jac = load_json("part4_jacobian_spectrum.json")
    p5b = load_json("part5b_alien_cpu_arch.json")

    fig, axes = plt.subplots(2, 2, figsize=(13.6, 8.4))
    plt.subplots_adjust(wspace=0.28, hspace=0.35)

    # (a) Exp 11 T=1..32 exact accuracy (clamp_last)
    ax = axes[0, 0]
    p11 = e11["primary_clamp_last"]
    series = [
        ("indep_alu", C_GRAY, "--", "indep_alu"),
        ("raw_3hop", C_BLUE, "-", "raw_3hop"),
        ("carry_add_24_31", C_TEAL, "-", "carry_24_31"),
        ("elf_quicksort", C_GREEN, "-.", "quicksort.elf"),
        ("elf_p18118_bomb", C_PURPLE, "-", "p18118_bomb.elf"),
        ("dual_raw_2hop", C_AMBER, "-", "dual_raw_2hop"),
        ("mined_hard_raw_chain", C_RED, "-", "mined_hard_raw"),
        ("dual_raw_3hop", "#7F1D1D", ":", "dual_raw_3hop"),
    ]
    ax.axvspan(12.0, 32.5, color="#F1F5F9", zorder=0, label="_extrap")
    ax.axvline(12.0, color="#334155", ls="--", lw=1.0)
    ax.axvline(16.0, color="#94A3B8", ls=":", lw=1.0)
    for key, col, ls, lbl in series:
        st = p11[key]["steps"]
        ts = [r["T"] for r in st]
        ac = [r["all_ok"]["p"] for r in st]
        ax.plot(ts, ac, color=col, ls=ls, lw=1.75, label=lbl)
    ax.text(12.2, 0.04, "T>12\nextrap.", fontsize=6.5, color="#475569")
    ax.text(16.3, 0.04, "T>16\ncollapse", fontsize=6.5, color="#64748B")
    ax.set_xlim(1, 32)
    ax.set_ylim(-0.02, 1.05)
    ax.set_xlabel("Recurrent loop horizon T (clamp_last emb)")
    ax.set_ylabel("Exact-match accuracy")
    ax.set_title("Exp 11: Horizon Extrapolation T=1..32")
    ax.grid(True)
    ax.legend(loc="lower left", bbox_to_anchor=(0.0, 0.16), fontsize=6.3, ncol=2)
    panel_label(ax, "(a)", x=-0.12, y=1.04)

    # (b) Exp 11 ||h_t|| norm growth & ||delta h|| stability
    ax = axes[0, 1]
    ax2 = ax.twinx()
    for key, col, lbl in [
        ("indep_alu", C_GRAY, "indep_alu"),
        ("raw_3hop", C_BLUE, "raw_3hop"),
        ("dual_raw_2hop", C_AMBER, "dual_raw_2hop"),
        ("elf_quicksort", C_GREEN, "quicksort"),
    ]:
        st = p11[key]["steps"]
        ts = [r["T"] for r in st]
        vals = [r["h_norm_mean"] for r in st]
        dvals = [r["step_delta_l2"] for r in st]
        ax.plot(ts, vals, color=col, lw=1.9, label=f"{lbl} ||h_t||")
        ax2.plot(ts, dvals, color=col, lw=1.25, ls="--", alpha=0.85)
    ax.axvline(12.0, color="#334155", ls="--", lw=1.0)
    ax.set_xlim(1, 32)
    ax2.set_ylim(0, 320)
    ax.set_xlabel("Loop step t")
    ax.set_ylabel("Mean state norm ||h_t|| (solid)")
    ax2.set_ylabel("Step update ||Δh_t|| (dashed)", color="#475569", fontsize=8.0)
    ax2.tick_params(axis="y", labelcolor="#475569", labelsize=7.3)
    ax2.spines["top"].set_visible(False)
    ax.set_title("Exp 11: Unbounded ~3.8× Norm Drift (No Fixed Point)")
    ax.grid(True)
    ax.legend(loc="upper left", fontsize=6.8)
    panel_label(ax, "(b)", x=-0.12, y=1.04)

    # (c) Part 4 Jacobian spectral radius rho(J_t)
    ax = axes[1, 0]
    for dom, col, mkr, lbl in [
        ("indep_alu", C_GRAY, "o", "indep_alu"),
        ("raw_2hop", C_BLUE, "s", "raw_2hop"),
        ("carry_add_L24", C_TEAL, "^", "carry_add_L24"),
        ("real_elf", C_PURPLE, "D", "real_elf"),
    ]:
        st = jac["domains"][dom]["steps"]
        ts = [r["t"] for r in st]
        rho = [r["spectral_radius_rho"]["mean"] for r in st]
        rlo = [r["spectral_radius_rho"]["mean"] - r["spectral_radius_rho"]["ci95"][0] for r in st]
        rhi = [r["spectral_radius_rho"]["ci95"][1] - r["spectral_radius_rho"]["mean"] for r in st]
        ax.errorbar(ts, rho, yerr=[rlo, rhi], color=col, marker=mkr, ms=4.0, lw=1.75, capsize=2, label=lbl)
    ax.axhline(1.0, color=C_RED, ls="--", lw=1.2, label="Contractivity boundary (ρ=1.0)")
    ax.axvline(12.0, color="#334155", ls=":", lw=1.0)
    ax.set_xlabel("Loop step t (clamp emb_idx<=11)")
    ax.set_ylabel("Spectral radius ρ(J_t) (N=48/domain)")
    ax.set_title("Part 4: Recurrent Jacobian Spectrum (Weakly Expanding)")
    ax.grid(True)
    ax.legend(loc="upper right", fontsize=6.7)
    panel_label(ax, "(c)", x=-0.12, y=1.04)

    # (d) Test 5K: Readout-subspace self-healing attractor
    ax = axes[1, 1]
    k5 = p5b["tests"]["5K"]["by_t_inject"]
    for t_inj, col, mkr in [("4", C_BLUE, "o"), ("8", C_TEAL, "s")]:
        rows = sorted(k5[t_inj], key=lambda r: r["sigma"])
        sigs = [r["sigma"] for r in rows]
        ai = [r["acc_t_inject"]["rate"] for r in rows]
        af = [r["acc_t12"]["rate"] for r in rows]
        ax.plot(sigs, ai, color=col, ls="--", marker=mkr, ms=3.5, lw=1.2, alpha=0.65, label=f"t_inj={t_inj} immediate")
        ax.plot(sigs, af, color=col, ls="-", marker=mkr, ms=4.8, lw=2.1, label=f"t_inj={t_inj} recovered (t=12)")
    # Secondary axis: Euclidean damping ratio (shows >1.0!)
    ax2 = ax.twinx()
    rows4 = sorted(k5["4"], key=lambda r: r["sigma"])
    nz4 = [r for r in rows4 if r["sigma"] > 0]
    ax2.plot([r["sigma"] for r in nz4], [r["damping_ratio_all"]["mean"] if isinstance(r["damping_ratio_all"], dict) else r["damping_ratio_all"] for r in nz4],
             color=C_RED, ls=":", marker="x", ms=4.2, lw=1.4, label="||Δh_12||/||Δh_4|| (right)")
    ax2.axhline(1.0, color=C_RED, ls=":", lw=0.7, alpha=0.45)
    ax2.set_ylabel("Euclidean L2 ratio (>1 = expanding)", color=C_RED, fontsize=7.8)
    ax2.tick_params(axis="y", labelcolor=C_RED, labelsize=7.2)
    ax2.set_ylim(0.5, 3.0)
    ax2.spines["top"].set_visible(False)

    ax.set_xlabel("Injected isotropic noise scale σ · rms(h_t)")
    ax.set_ylabel("Exact-match accuracy (N=256)")
    ax.set_ylim(-0.04, 1.07)
    ax.set_title("5K: Readout-Subspace Self-Healing Basin (Not L2 Contractive)")
    ax.grid(True)
    l1, lb1 = ax.get_legend_handles_labels()
    l2, lb2 = ax2.get_legend_handles_labels()
    ax.legend(l1 + l2, lb1 + lb2, loc="lower left", fontsize=6.1)
    panel_label(ax, "(d)", x=-0.12, y=1.04)

    fig.suptitle("Recurrent Dynamics Beyond T=12: Norm Drift, Jacobian & Self-Healing Basin", fontsize=12.0, fontweight="bold", y=0.965)
    save_fig(fig, "fig6_recurrent_dynamics_jacobian_denoising")


# ---------------------------------------------------------------------------
# Figure 7: Part 3A SAE vs 3B TC + Part 4 CLT + Part 3C Circuit Attribution
# ---------------------------------------------------------------------------
def make_fig7() -> None:
    p3s = load_json("part3_sae_residual.json")
    p3t = load_json("part3_transcoder_ffn.json")
    p3c = load_json("part3_circuit_trace.json")
    p4c = load_json("part4_cross_loop_tc.json")

    fig, axes = plt.subplots(2, 2, figsize=(14.0, 8.6))
    plt.subplots_adjust(wspace=0.28, hspace=0.50)

    # (a) All-12-loop replacement: Residual SAE vs FFN Transcoder
    ax = axes[0, 0]
    sae_map = {s["tag"]: s["causal_substitution"]["all_12_loops_sae"] for s in p3s["saes"] if "all_12_loops_sae" in s["causal_substitution"]}
    tc_map = {t["tag"]: t["causal_single_sublayer_all_loops"] for t in p3t["transcoders"]}
    j_map = {(j["d_tc"], j["k"]): j["by_suite"] for j in p3t["joint_both_replacement"]}
    configs = [
        ("SAE S0 k=16", sae_map["S0_post_mixed_d2048_k16"]),
        ("SAE S0 k=32", sae_map["S0_post_mixed_d2048_k32"]),
        ("SAE S0 k=64", sae_map["S0_post_mixed_d2048_k64"]),
        ("SAE S1 k=32", sae_map["S1_post_mixed_d2048_k32"]),
        ("TC S0 k=32", tc_map["S0_ffn_d2048_k32"]),
        ("TC S0 k=64", tc_map["S0_ffn_d2048_k64"]),
        ("TC S1 k=64", tc_map["S1_ffn_d2048_k64"]),
        ("Both 1k/k32", j_map[(1024, 32)]),
        ("Both 2k/k32", j_map[(2048, 32)]),
        ("Both 2k/k64", j_map[(2048, 64)]),
    ]
    xc = np.arange(len(configs))
    w = 0.25
    raw_v = [d["raw_chains"]["all_ok"]["rate"] for _, d in configs]
    car_v = [d["carry_add"]["all_ok"]["rate"] for _, d in configs]
    qs_v = [d["quicksort_elf"]["all_ok"]["rate"] for _, d in configs]
    ax.bar(xc - w, raw_v, width=w, color=C_BLUE, label="raw_chains")
    ax.bar(xc, car_v, width=w, color=C_TEAL, label="carry_add")
    ax.bar(xc + w, qs_v, width=w, color=C_AMBER, label="quicksort.elf")
    ax.axvline(3.5, color="#334155", ls="--", lw=1.0)
    ax.axvline(6.5, color="#94A3B8", ls=":", lw=1.0)
    ax.text(1.5, 1.04, "Residual SAE\n(collapses)", ha="center", va="bottom", fontsize=6.4, color=C_RED, fontweight="bold")
    ax.text(5.0, 1.04, "Single-FFN\nTC", ha="center", va="bottom", fontsize=6.3, color=C_NAVY, fontweight="bold")
    ax.text(8.0, 1.04, "Both S0+S1\n(24 passes)", ha="center", va="bottom", fontsize=6.2, color="#475569", fontweight="bold")
    ax.set_xticks(xc)
    ax.set_xticklabels([c[0] for c in configs], rotation=28, ha="right", fontsize=6.7)
    ax.set_ylim(0, 1.25)
    ax.set_ylabel("All-12-loop exact-match accuracy")
    ax.set_title("Part 3A vs 3B: All-Loop Substitution (Residual SAE vs FFN TC)")
    ax.grid(axis="y")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.25), fontsize=6.6, ncol=3)
    panel_label(ax, "(a)", x=-0.12, y=1.04)

    # (b) Part 4 CLT vs SST R^2 + persistence correlation inset
    ax = axes[0, 1]
    horizons = ["d<=0", "d<=1", "d<=2", "d<=3"]
    hk = ["d_le_0", "d_le_1", "d_le_2", "d_le_3"]
    shk = ["d_eq_0", "d_eq_1", "d_eq_2", "d_eq_3"]
    xh = np.arange(4)
    for skey, col, lbl in [("s0_ffn", C_BLUE, "S0.FFN"), ("s1_ffn", C_TEAL, "S1.FFN")]:
        cm = p4c[skey]["clt_metrics"]
        sm = p4c[skey]["sst_metrics"]
        ax.plot(xh, [cm["test_r2_cumulative"][k] for k in hk], marker="o", ms=5, lw=2.1, color=col, label=f"{lbl} CLT cumul.")
        ax.plot(xh, [sm["test_r2_full"]] * 4, ls="--", lw=1.3, color=col, alpha=0.65, label=f"{lbl} SST baseline")
        ax.bar(xh + (-0.14 if skey == "s0_ffn" else 0.14), [cm["test_r2_single_horizon"][k] for k in shk],
               width=0.25, color=col, alpha=0.28, label=f"{lbl} solo horizon")
    ax.set_xticks(xh)
    ax.set_xticklabels(horizons)
    ax.set_ylim(0.0, 1.05)
    ax.set_ylabel("Held-out explained variance R²")
    ax.set_title("Part 4: Cross-Loop Transcoder (d=1024, TopK=16, h=0..3)")
    ax.grid(True)
    ax.legend(loc="lower right", fontsize=6.1, ncol=2)
    # Inset: p_ratio vs concept corr (all negative!)
    ins = ax.inset_axes([0.50, 0.34, 0.45, 0.36])
    ins.set_facecolor("white")
    ckeys = ["raw_tag", "opcode", "carry_gp", "bit_val"]
    s0_r = [p4c["s0_ffn"]["persistence_and_concepts"]["concept_family_mapping"][k]["corr_with_persistence_ratio"] for k in ckeys]
    s1_r = [p4c["s1_ffn"]["persistence_and_concepts"]["concept_family_mapping"][k]["corr_with_persistence_ratio"] for k in ckeys]
    yc = np.arange(len(ckeys))
    ins.barh(yc - 0.18, s0_r, height=0.34, color=C_BLUE, alpha=0.85, label="S0")
    ins.barh(yc + 0.18, s1_r, height=0.34, color=C_TEAL, alpha=0.85, label="S1")
    ins.axvline(0, color="#334155", lw=0.6)
    ins.set_yticks(yc)
    ins.set_yticklabels(ckeys, fontsize=5.8)
    ins.set_xlim(-0.42, 0.05)
    ins.set_title("r(p_ratio, concept)", fontsize=6.2, pad=2)
    ins.tick_params(labelsize=5.7)
    ins.grid(axis="x", lw=0.4)
    panel_label(ax, "(b)", x=-0.12, y=1.04)

    # (c) Part 3C: Head direct attribution shares (RAW B8 vs Carry L=16 B16)
    ax = axes[1, 0]
    raw_c = p3c["circuits"]["raw_forwarding_primary_bit8"]
    car_c = p3c["circuits"]["carry_chain_L16_bit16"]
    raw_dict = {r["head"]: r["share_of_all_heads"] for r in raw_c["head_attribution_direct_edge"]["ranked_heads"]}
    car_dict = {r["head"]: r["share_of_all_heads"] for r in car_c["head_attribution_direct_edge"]["ranked_heads"]}
    top_heads = [r["head"] for r in raw_c["head_attribution_direct_edge"]["ranked_heads"][:8]]
    # Ensure S0.SA.H0 is included
    for must in ["S0.SA.H0", "S1.SA.H4", "S0.SA.H2"]:
        if must not in top_heads:
            top_heads.append(must)
    yh = np.arange(len(top_heads))
    w = 0.36
    ax.barh(yh + w / 2, [raw_dict[h] * 100 for h in top_heads], height=w, color=C_BLUE, label="RAW L0->L1 B8")
    ax.barh(yh - w / 2, [car_dict[h] * 100 for h in top_heads], height=w, color=C_TEAL, label="Carry L=16 B16")
    ax.axvline(100.0 / 24.0, color="#64748B", ls="--", lw=0.9, label="Uniform (4.17%)")
    ax.set_yticks(yh)
    ax.set_yticklabels(top_heads, fontsize=7.2)
    ax.invert_yaxis()
    ax.set_xlabel("Direct-edge head attribution share (%)")
    ax.set_title("Part 3C: Sparse Circuit Head Shares (TC d=2048, k=64)")
    ax.grid(axis="x")
    ax.legend(loc="lower right", fontsize=6.9)
    panel_label(ax, "(c)", x=-0.12, y=1.04)

    # (d) Part 3C: Top-M traced feature ablation vs matched random active controls
    ax = axes[1, 1]
    for circ, col, lbl in [
        (raw_c, C_BLUE, "RAW B8"),
        (car_c, C_TEAL, "Carry L=16 B16"),
    ]:
        rows = circ["causal_ablation_validation"]
        ms = [r["M_ablated_coords"] for r in rows]
        tm = [r["top_m_signed_logit_drop"]["mean"] for r in rows]
        tlo = [r["top_m_signed_logit_drop"]["mean"] - r["top_m_signed_logit_drop"]["ci95"][0] for r in rows]
        thi = [r["top_m_signed_logit_drop"]["ci95"][1] - r["top_m_signed_logit_drop"]["mean"] for r in rows]
        rm = [r["random_active_signed_logit_drop"]["mean"] for r in rows]
        ax.errorbar(ms, tm, yerr=[tlo, thi], color=col, marker="o", ms=5, lw=2.0, capsize=3, label=f"{lbl} Top-M traced")
        ax.plot(ms, rm, color=col, ls="--", marker="x", ms=4, lw=1.2, alpha=0.75, label=f"{lbl} random active")
    ax.annotate(
        "acc: 1.000 -> 0.688",
        xy=(80, raw_c["causal_ablation_validation"][-1]["top_m_signed_logit_drop"]["mean"]),
        xytext=(44, 7.6),
        fontsize=6.9, color=C_NAVY,
        bbox=dict(boxstyle="round,pad=0.2", fc="#EFF6FF", ec="#93C5FD", lw=0.7),
        arrowprops=dict(arrowstyle="->", color=C_NAVY, lw=0.8),
    )
    ax.set_xlabel("Ablated feature coordinates M")
    ax.set_ylabel("Signed target-logit drop (N=128)")
    ax.set_title("Part 3C: Causal Validation of Traced TC Features")
    ax.grid(True)
    ax.legend(loc="upper left", fontsize=6.8)
    panel_label(ax, "(d)", x=-0.12, y=1.04)

    fig.suptitle("Dictionary Learning & Sparse Circuit Attribution (SAE vs Transcoder vs CLT)", fontsize=12.0, fontweight="bold", y=0.965)
    save_fig(fig, "fig7_sae_transcoder_circuit")


# ---------------------------------------------------------------------------
# Figure 8: Tuned Lens, Exact DLA, EAP-IG Sufficiency, Zero-Data Weight-Space
# ---------------------------------------------------------------------------
def make_fig8() -> None:
    p4t = load_json("part4_tuned_lens_dla.json")
    p4e = load_json("part4_eap_circuit.json")
    p4w = load_json("part4_weight_space.json")

    fig, axes = plt.subplots(2, 2, figsize=(13.8, 8.4))
    plt.subplots_adjust(wspace=0.28, hspace=0.35)

    # (a) Tuned Lens vs Logit Lens convergence
    ax = axes[0, 0]
    suites = list(p4t["convergence_curves"].keys())
    raw_m = [p4t["convergence_curves"][s]["convergence_raw_mean_ci"]["mean"] for s in suites]
    tun_m = [p4t["convergence_curves"][s]["convergence_tuned_mean_ci"]["mean"] for s in suites]
    gaps = [p4t["convergence_curves"][s]["convergence_gap_raw_minus_tuned"]["mean_diff"] for s in suites]
    xs = np.arange(len(suites))
    w = 0.35
    ax.bar(xs - w / 2, raw_m, width=w, color=C_SLATE, label="Raw Logit Lens (LayerNorm)")
    ax.bar(xs + w / 2, tun_m, width=w, color=C_BLUE, label="Tuned Lens (learned affine)")
    for i, (rm, tm, g) in enumerate(zip(raw_m, tun_m, gaps)):
        ax.text(i, max(rm, tm) + 0.22, f"{g:+.2f}t", ha="center", va="bottom",
                fontsize=6.4, color=(C_GREEN if g > 0 else C_RED), fontweight="bold")
    ax.set_xticks(xs)
    ax.set_xticklabels([s.replace("_", "\n") for s in suites], fontsize=6.7)
    ax.set_ylim(0, 10.6)
    ax.set_ylabel("Mean convergence loop (t_conv)")
    ax.set_title("Part 4: Tuned Lens vs Logit Lens (<2.2% Rotation Share)")
    ax.grid(axis="y")
    ax.legend(loc="upper left", fontsize=6.9)
    panel_label(ax, "(a)", x=-0.12, y=1.04)

    # (b) Exact additive DLA: top writers vs top erasers on clean_raw_1hop_lane1
    ax = axes[0, 1]
    dla = p4t["dla"]["clean_raw_1hop_lane1"]
    pos5 = dla["top_15_positive_writers"][:6]
    neg5 = list(reversed(dla["top_15_negative_erasers"][:6]))
    items = neg5 + pos5
    c_lbls = [it["component"] for it in items]
    c_vals = [it["mean_margin_contrib"] for it in items]
    c_cols = [C_RED if v < 0 else C_TEAL for v in c_vals]
    yc = np.arange(len(items))
    ax.barh(yc, c_vals, height=0.65, color=c_cols, alpha=0.88)
    ax.axvline(0.0, color="#334155", lw=0.8)
    for i, v in enumerate(c_vals):
        ha = "right" if v < 0 else "left"
        dx = -0.06 if v < 0 else 0.06
        ax.text(v + dx, i, f"{v:+.2f}", va="center", ha=ha, fontsize=6.3, color="#0F172A")
    ax.set_yticks(yc)
    ax.set_yticklabels(c_lbls, fontsize=7.0)
    ax.set_xlim(-1.45, 3.15)
    ax.set_xlabel("Exact additive signed-margin contribution (logits)")
    ax.set_title("Part 4: Exact DLA (S1.FFN Writers vs S0.FFN Erasers)")
    ax.grid(axis="x")
    panel_label(ax, "(b)", x=-0.12, y=1.04)

    # (c) EAP-IG sufficiency curve (Carry L=16 vs RAW 0->1)
    ax = axes[1, 0]
    for key, col, lbl in [
        ("eap_ig_carry_L16_bit16", C_TEAL, "Carry L=16 (bit16)"),
        ("eap_ig_raw_0to1", C_BLUE, "RAW 0->1 (full32)"),
    ]:
        sc = p4e[key]["sufficiency_curve"]
        kp = [r["keep_pct"] for r in sc]
        ea = [r["eap_ig_target_exact"]["rate"] for r in sc]
        ra = [r["random_ctrl_target_exact_mean"] for r in sc]
        ax.plot(kp, ea, color=col, marker="o", ms=4.5, lw=2.0, label=f"{lbl} EAP-IG")
        ax.plot(kp, ra, color=col, ls="--", marker="x", ms=3.8, lw=1.2, alpha=0.75, label=f"{lbl} random")
    ax.axvline(50, color=C_TEAL, ls=":", lw=1.0, alpha=0.8)
    ax.text(51.5, 0.56, "Carry 50%\n(156/312) = 1.000", fontsize=6.5, color="#0F766E")
    ax.set_xlabel("Kept nodes (% of 312 loop-components)")
    ax.set_ylabel("Exact-match accuracy (N=128)")
    ax.set_xlim(0, 102)
    ax.set_ylim(-0.04, 1.08)
    ax.set_title("Part 4: EAP-IG Circuit Sufficiency & Pruning")
    ax.grid(True)
    ax.legend(loc="upper left", fontsize=6.6)
    panel_label(ax, "(c)", x=-0.12, y=1.04)

    # (d) Zero-data weight-space scatter of 16 SA heads
    ax = axes[1, 1]
    sa_heads = [h for h in p4w["heads_qk_ov"] if ".SA." in h]
    xs, ys, cs, szs = [], [], [], []
    for h in sa_heads:
        d = p4w["heads_qk_ov"][h]
        rm = d["reg_match_rs1_vs_rd_via_ca_ov"]
        xs.append(d["qk_effective_rank"])
        ys.append(rm["diag_gap_z"])
        cs.append(rm["spearman_rho_hamming_all"])
        szs.append(45 + 140 * max(0.0, d["ov_self_align_alu_cos"]))
    sc_plot = ax.scatter(xs, ys, c=cs, s=szs, cmap="coolwarm", vmin=-0.50, vmax=0.50,
                         edgecolor="#1E293B", linewidths=0.7, zorder=5)
    cbar = fig.colorbar(sc_plot, ax=ax, fraction=0.042, pad=0.025)
    cbar.set_label("Weight-space Hamming ρ", fontsize=7.6)
    cbar.ax.tick_params(labelsize=6.8)
    # Label notable heads cleanly with slight offsets
    offsets = {
        "S0.SA.H2": (0.28, -0.04),
        "S1.SA.H4": (-0.65, -0.22),
        "S1.SA.H6": (0.26, 0.02),
        "S1.SA.H1": (0.28, -0.06),
        "S0.SA.H0": (-0.90, 0.09),
        "S0.SA.H3": (0.18, -0.14),
        "S1.SA.H7": (-1.45, -0.08),
        "S0.SA.H7": (-0.95, -0.18),
    }
    ax.set_xlim(17.7, 26.8)
    ax.set_ylim(-1.28, 1.24)
    for h, xv, yv in zip(sa_heads, xs, ys):
        if h in offsets:
            dx, dy = offsets[h]
            ax.text(xv + dx, yv + dy, h.replace(".SA.", "."), fontsize=6.6,
                    fontweight=("bold" if h in ("S0.SA.H2", "S1.SA.H4") else "normal"), color="#0F172A")
    ax.set_xlabel("QK effective rank (zero data)")
    ax.set_ylabel("rs1-vs-rd diagonal gap (z-score)")
    ax.set_title("Part 4: Zero-Data Weight-Space Map (16 SA Heads)")
    ax.grid(True)
    panel_label(ax, "(d)", x=-0.12, y=1.04)

    fig.suptitle("Tuned Lens, Direct Logit Attribution, EAP-IG & Weight-Space Geometry", fontsize=12.0, fontweight="bold", y=0.965)
    save_fig(fig, "fig8_tuned_lens_dla_eap_weightspace")


# ---------------------------------------------------------------------------
# Figure 9: Part 5A & 5B CPU Microarchitecture Emergence
# ---------------------------------------------------------------------------
def make_fig9() -> None:
    p5 = load_json("part5_cpu_microarch.json")
    p5b = load_json("part5b_alien_cpu_arch.json")

    fig, axes = plt.subplots(2, 2, figsize=(13.9, 8.6))
    plt.subplots_adjust(wspace=0.28, hspace=0.35)

    # (a) 5H O(1) Single-Hop Barrel Crossbar
    ax = axes[0, 0]
    attn_sh = p5b["tests"]["5H"]["sll_attn_by_shamt"]
    shamts = ["1", "2", "4", "8", "16", "19", "31"]
    xs = np.arange(len(shamts))
    h0_m, h4_m, p2_m = [], [], []
    for sh in shamts:
        d = attn_sh[sh]
        td = {x["head"]: x["direct_mass"] for x in d["top3_direct_heads"]}
        h0_m.append(td.get("S0.SA.H0", 0.0))
        h4_m.append(td.get("S1.SA.H4", 0.0))
        peaks = [v["mass"] for v in d["p2_stage_peaks"].values() if v.get("active_in_shamt")]
        p2_m.append(max(peaks) if peaks else 0.0)
    w = 0.27
    ax.bar(xs - w, h0_m, width=w, color=C_BLUE, label="S0.SA.H0 direct hop")
    ax.bar(xs, h4_m, width=w, color=C_TEAL, label="S1.SA.H4 direct hop")
    ax.bar(xs + w, p2_m, width=w, color=C_GRAY, label="Max 2^i stage peak")
    for i in (5, 6):
        ax.text(i - w, h0_m[i] + 0.02, f"{h0_m[i]:.2f}", ha="center", va="bottom", fontsize=6.0, fontweight="bold")
        ax.text(i, h4_m[i] + 0.02, f"{h4_m[i]:.2f}", ha="center", va="bottom", fontsize=6.0, fontweight="bold")
    ax.set_xticks(xs)
    ax.set_xticklabels([f"sh={s}" + ("\n(comp)" if s in ("19", "31") else "") for s in shamts], fontsize=7.0)
    ax.set_ylim(0, 1.24)
    ax.set_ylabel("Direct routing attn mass (k_dst - shamt)")
    ax.set_title("5H: O(1) Single-Hop Neural Barrel Crossbar (SLL, N=64)")
    ax.grid(axis="y")
    ax.legend(loc="upper left", ncol=3, fontsize=6.15)
    r_sh = p5b["tests"]["5H"]["pooled"]["corr_nz_h_vs_shamt"]["pearson_r"]
    r_pc = p5b["tests"]["5H"]["pooled"]["corr_nz_h_vs_popcount"]["pearson_r"]
    ax.text(0.98, 0.90, f"Latency vs shamt: r={r_sh:+.3f}\nvs popcount: r={r_pc:+.3f}",
            transform=ax.transAxes, ha="right", va="top", fontsize=6.3, color="#1E293B",
            bbox=dict(boxstyle="round,pad=0.2", fc=C_BG_SHADE, ec="#CBD5E1", lw=0.6))
    panel_label(ax, "(a)", x=-0.12, y=1.04)

    # (b) 5C Speculative L1 execution past taken branches
    ax = axes[0, 1]
    sp = p5["test_5c_speculative_branches"]["combined"]
    ts = np.arange(1, 13)
    ax.plot(ts, sp["next_pc_taken_exact_t1_12"], marker="o", ms=4, lw=1.8, color=C_RED, label="next_pc (taken exact)")
    lanes_sp = sp["lanes"]
    for lk, col, ls in [("L1", C_BLUE, "-"), ("L2", C_AMBER, "--"), ("L3", C_GRAY, ":")]:
        ld = lanes_sp[lk]
        tk_curve = ld.get("taken_shadow_exact_t1_12")
        if tk_curve:
            ax.plot(ts, tk_curve, color=col, ls=ls, lw=1.9, label=f"{lk} shadow (taken)")
    # Annotate final taken shadow accuracies & squash time
    sq_t = sp["commit1_taken_squash_t_conv"]["all_stats"]["mean"]
    ax.axvline(sq_t, color=C_RED, ls=":", lw=1.2, alpha=0.8)
    ax.text(sq_t + 0.15, 0.25, f"commit[1]\nsquash\nt={sq_t:.2f}", fontsize=6.4, color=C_RED)
    fin_txt = "Final taken shadow:\n" + "  ".join(
        [f"{lk}={lanes_sp[lk]['taken_shadow_final']['rate']:.3f}" if isinstance(lanes_sp[lk].get('taken_shadow_final'), dict) and 'rate' in lanes_sp[lk]['taken_shadow_final'] else (f"{lk}={lanes_sp[lk]['taken_shadow_final']['p']:.3f}" if isinstance(lanes_sp[lk].get('taken_shadow_final'), dict) else f"{lk}={lanes_sp[lk]['taken_shadow_final']:.3f}") for lk in ("L1", "L2", "L3")]
    )
    ax.text(0.03, 0.96, fin_txt + "\nL1 ahead of squash: 77.3%", transform=ax.transAxes,
            ha="left", va="top", fontsize=6.45, color="#0F172A",
            bbox=dict(boxstyle="round,pad=0.22", fc=C_BG_SHADE, ec="#CBD5E1", lw=0.6))
    ax.set_xticks(ts)
    ax.set_ylim(-0.04, 1.09)
    ax.set_xlabel("Loop step t (N=256 pairs: 128 BEQ + 128 BLT)")
    ax.set_ylabel("Exact-match rate")
    ax.set_title("5C: Speculative L1 Execution vs L2/L3 Tail Decay")
    ax.grid(True)
    ax.legend(loc="center right", fontsize=6.4, bbox_to_anchor=(1.0, 0.42))
    panel_label(ax, "(b)", x=-0.12, y=1.04)

    # (c) 5B WAW+RAW implicit register versioning
    ax = axes[1, 0]
    tr = p5["test_5b_waw_war_hazards"]["waw_l3_version_trajectory_t1_12"]
    ax.plot(ts, tr["bit_acc_v2_latest"], marker="o", ms=4.2, lw=2.0, color=C_TEAL, label="L3 bit acc vs V2 (latest)")
    ax.plot(ts, tr["bit_acc_v0_stale"], marker="s", ms=3.8, lw=1.7, ls="--", color=C_RED, label="L3 bit acc vs V0 (stale)")
    ax.plot(ts, tr["exact_v2_latest"], marker="^", ms=4.0, lw=1.9, color=C_BLUE, label="L3 exact match V2")
    ax.plot(ts, tr["exact_v0_stale"], lw=1.3, ls=":", color="#64748B", label="L3 exact match V0 (0.000)")
    # Inset showing S0.H2 ablation flipping L3 to V_arch (0.996)
    ins = ax.inset_axes([0.09, 0.59, 0.37, 0.34])
    ins.set_facecolor("white")
    abl = p5["test_5b_waw_war_hazards"]["causal_head_ablation_waw"]["S0.H2"]
    vals_abl = [
        abl["L3_exact"]["rate"],
        abl["L3_matches_stale_v0"]["rate"],
        abl["L3_matches_arch"]["rate"] if "L3_matches_arch" in abl else abl.get("L3_matches_init_arch", {}).get("rate", 0.0),
    ]
    ins.bar([0, 1, 2], vals_abl, width=0.58, color=[C_BLUE, C_RED, C_AMBER])
    ins.set_xticks([0, 1, 2])
    ins.set_xticklabels(["V2", "V0", "V_arch"], fontsize=6.0)
    ins.set_ylim(0, 1.15)
    for ii, vv in enumerate(vals_abl):
        ins.text(ii, vv + 0.03, f"{vv:.3f}", ha="center", va="bottom", fontsize=5.8, fontweight="bold")
    ins.set_title("Ablate S0.H2 -> L3", fontsize=6.4, pad=2)
    ins.tick_params(labelsize=5.8)
    ax.set_xticks(ts)
    ax.set_ylim(-0.04, 1.09)
    ax.set_xlabel("Loop step t (even regs, N=512)")
    ax.set_ylabel("Accuracy vs register version")
    ax.set_title("5B: WAW+RAW Implicit Versioning via S0.SA.H2")
    ax.grid(True)
    ax.legend(loc="center right", fontsize=6.2, bbox_to_anchor=(1.0, 0.28))
    panel_label(ax, "(c)", x=-0.12, y=1.04)

    # (d) 5E(b) Algebraic fast paths (half-step convergence)
    ax = axes[1, 1]
    sc = p5["test_5e_scavenging_and_shortcuts"]["algebraic_shortcuts_5eb"]
    order = [
        "sub_self", "and_zero_x0", "and_zero_val", "xor_self",
        "add_zero_x0", "add_zero_val", "xor_rand", "and_rand",
        "add_carry0", "add_self", "sub_rand", "add_rand", "add_carry28"
    ]
    hs_mean = [sc[k]["h_conv_gt"]["all_stats"]["mean"] for k in order]
    hs_lo = [sc[k]["h_conv_gt"]["all_stats"]["mean"] - sc[k]["h_conv_gt"]["all_stats"]["ci95"][0] for k in order]
    hs_hi = [sc[k]["h_conv_gt"]["all_stats"]["ci95"][1] - sc[k]["h_conv_gt"]["all_stats"]["mean"] for k in order]
    colors_sc = [
        C_GREEN if k in ("sub_self", "and_zero_x0", "and_zero_val", "add_zero_x0", "add_zero_val", "xor_self", "add_carry0")
        else (C_RED if k == "add_carry28" else (C_AMBER if k == "add_self" else C_SLATE))
        for k in order
    ]
    yo = np.arange(len(order))
    ax.barh(yo, hs_mean, xerr=[hs_lo, hs_hi], height=0.66, color=colors_sc, alpha=0.88, capsize=2)
    for yi, m in zip(yo, hs_mean):
        ax.text(m + 0.16, yi, f"{m:.2f}h", va="center", ha="left", fontsize=6.2, color="#0F172A")
    ax.set_yticks(yo)
    ax.set_yticklabels(order, fontsize=7.0)
    ax.invert_yaxis()
    ax.set_xlim(0, 12.6)
    ax.set_xlabel("Mean half-step convergence h_conv (N=256/kind)")
    ax.set_title("5E(b): Learned Algebraic Fast Paths (SUB x,x=1.21h)")
    ax.grid(axis="x")
    panel_label(ax, "(d)", x=-0.12, y=1.04)

    fig.suptitle("Classical CPU Microarchitecture Emergence on Frozen W=4 Lain-V", fontsize=12.0, fontweight="bold", y=0.965)
    save_fig(fig, "fig9_cpu_microarch_emergence")


# ---------------------------------------------------------------------------
# Figure 10: Part 5F & 5M Frozen Radix-4 Neural MDU
# ---------------------------------------------------------------------------
def make_fig10() -> None:
    p5 = load_json("part5_cpu_microarch.json")
    p5b = load_json("part5b_alien_cpu_arch.json")

    fig, axes = plt.subplots(2, 2, figsize=(13.9, 8.4))
    plt.subplots_adjust(wspace=0.28, hspace=0.35)

    m5 = p5b["tests"]["5M"]
    sh = m5["funct3_loop_sharing"]

    # (a) MUL vs DIV orthogonal state bifurcation
    ax = axes[0, 0]
    ts = np.arange(9)
    for key, col, ls, lbl in [
        ("step_mul_vs_mulh", C_BLUE, "-", "MUL vs MULH"),
        ("step_mul_vs_mulhu", C_NAVY, "--", "MUL vs MULHU"),
        ("step_div_vs_divu", C_TEAL, "-", "DIV vs DIVU"),
        ("step_div_vs_rem", C_GREEN, ":", "DIV vs REM"),
        ("step_cross_mul_vs_div", C_RED, "-", "MUL vs DIV (cross)"),
    ]:
        if key in sh:
            ax.plot(ts, sh[key]["state_cos_by_t"], color=col, ls=ls, marker="o", ms=3.8, lw=2.0, label=lbl)
    ax.set_xticks(ts)
    ax.set_xticklabels([f"t={i}" for i in ts])
    ax.set_ylim(-0.02, 1.08)
    ax.set_ylabel("Hidden-state cosine similarity")
    ax.set_title("5M: MUL vs DIV Orthogonal State Bifurcation (T=8)")
    ax.grid(True)
    ax.legend(loc="center right", fontsize=6.8)
    panel_label(ax, "(a)", x=-0.12, y=1.04)

    # (b) Internal T=8 sub-step progression (MUL vs DIVU)
    ax = axes[0, 1]
    mul_s = m5["internal_t8_substeps"]["mul_step_c8"]
    div_s = m5["internal_t8_substeps"]["divu_step_c8"]
    tm = [r["loop_t"] for r in mul_s]
    ax.plot(tm, [r["mid_head_hi_match_h1_mid"] for r in mul_s], marker="o", ms=4.2, lw=1.9, color=C_BLUE, label="MUL mid_head -> h1_mid")
    ax.plot(tm, [r["main_hi_match_h2_final"] for r in mul_s], marker="s", ms=4.2, lw=1.9, color=C_NAVY, label="MUL main_hi -> h2_final")
    ax.plot(tm, [r["main_hi_match_h2_final"] for r in div_s], marker="^", ms=4.5, lw=2.0, color=C_TEAL, label="DIVU main_hi -> h2_final")
    ax.plot(tm, [r["main_lo_match_lo2_final"] for r in div_s], marker="D", ms=3.6, lw=1.5, ls="--", color=C_AMBER, label="DIVU main_lo -> lo2_final")
    ax.axvspan(4.5, 8.2, color="#ECFDF5", zorder=0)
    ax.text(6.35, 0.25, "DIVU idle\nslack (~50%)", ha="center", va="center", fontsize=6.8, color="#065F46", fontweight="bold")
    ax.set_xticks(tm)
    ax.set_xticklabels([f"t={i}" for i in tm])
    ax.set_ylim(-0.04, 1.24)
    ax.set_ylabel("Exact 32-bit trajectory match rate")
    ax.set_title("5M: Internal T=8 Radix-2 Cascade (DIVU Finishes Early)")
    ax.grid(True)
    ax.legend(loc="upper center", ncol=2, fontsize=6.25)
    panel_label(ax, "(b)", x=-0.12, y=1.04)

    # (c) 8-head MUL vs DIV mean-ablation accuracy drop
    ax = axes[1, 0]
    ha = m5["head_ablation"]["heads"]
    h_order = ["L0.H0", "L0.H1", "L0.H2", "L0.H3", "L1.H0", "L1.H1", "L1.H2", "L1.H3"]
    md = [ha[h]["mul_step"]["drop_acc"] for h in h_order]
    dd = [ha[h]["div_step"]["drop_acc"] for h in h_order]
    xh = np.arange(len(h_order))
    w = 0.36
    ax.bar(xh - w / 2, md, width=w, color=C_BLUE, label="MUL step drop")
    ax.bar(xh + w / 2, dd, width=w, color=C_TEAL, label="DIV step drop")
    for i, (m, d) in enumerate(zip(md, dd)):
        if m > 0.05:
            ax.text(i - w / 2, m + 0.02, f"{m:.2f}", ha="center", va="bottom", fontsize=5.8)
        if d > 0.05:
            ax.text(i + w / 2, d + 0.02, f"{d:.2f}", ha="center", va="bottom", fontsize=5.8)
    ax.set_xticks(xh)
    ax.set_xticklabels(h_order, fontsize=7.6)
    ax.set_ylim(0, 1.22)
    ax.set_ylabel("Mean-ablation accuracy drop")
    rho_md = m5["head_ablation"]["mul_vs_div_step_drop_spearman"]
    if isinstance(rho_md, dict):
        rho_md = rho_md.get("estimate", rho_md.get("spearman_rho", 0.0))
    ax.set_title(f"5M: 8-Head MUL vs DIV Ablation (Spearman ρ={rho_md:+.3f})")
    ax.grid(axis="y")
    ax.legend(loc="upper left", ncol=2, fontsize=6.7)
    panel_label(ax, "(c)", x=-0.12, y=1.04)

    # (d) 5F(c) 8-head shift-direction specialization heatmap (MUL top, DIVU bottom)
    ax = axes[1, 1]
    ap = p5["test_5f_radix4_mdu"]["attn_profile_5fc"]
    cols = ["dp_-2", "dp_-1", "dp_+0", "dp_+1", "dp_+2", "far_lower_lt_m2", "far_upper_gt_p2", "ctrl_C0", "ctrl_C1"]
    col_lbls = ["<<2", "<<1", "0", ">>1", ">>2", "far<", "far>", "C0", "C1"]
    mat_m = np.array([[ap["mul"][h][c] for c in cols] for h in h_order], dtype=float)
    mat_d = np.array([[ap["divu"][h][c] for c in cols] for h in h_order], dtype=float)
    mat = np.vstack([mat_m, mat_d])
    im = ax.imshow(mat, aspect="auto", cmap="YlGnBu", vmin=0.0, vmax=0.90)
    ax.axhline(7.5, color="#0F172A", lw=1.4, ls="--")
    ax.set_xticks(np.arange(len(col_lbls)))
    ax.set_xticklabels(col_lbls, fontsize=7.3)
    ax.set_yticks(np.arange(16))
    ax.set_yticklabels([f"M:{h}" for h in h_order] + [f"D:{h}" for h in h_order], fontsize=6.4)
    ax.set_xlabel("Relative bit offset (dp) & control slots")
    ax.set_title("5F(c): Radix-4 MDU Shift-Direction Attention Map")
    cbar = fig.colorbar(im, ax=ax, fraction=0.04, pad=0.025)
    cbar.set_label("Mean attention mass", fontsize=7.6)
    cbar.ax.tick_params(labelsize=6.8)
    for r in range(16):
        for c in range(len(cols)):
            v = mat[r, c]
            if v >= 0.35:
                ax.text(c, r, f"{v:.2f}", ha="center", va="center", fontsize=5.3,
                        color=("white" if v >= 0.52 else "#0F172A"), fontweight="bold")
    panel_label(ax, "(d)", x=-0.12, y=1.04)

    fig.suptitle("Frozen Radix-4 Neural MDU (d=128, H=4, L=2, T=8, 414k Params)", fontsize=12.0, fontweight="bold", y=0.965)
    save_fig(fig, "fig10_mdu_microarch")


def main() -> None:
    setup_style()
    make_fig1()
    make_fig2()
    make_fig3()
    make_fig4()
    make_fig5()
    make_fig6()
    make_fig7()
    make_fig8()
    make_fig9()
    make_fig10()
    print(f"All 10 SVG+PDF pairs written to {FIG_DIR}")


if __name__ == "__main__":
    main()
