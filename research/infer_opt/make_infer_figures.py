#!/usr/bin/env python3
"""Generate publication-grade vector figures (SVG & PDF) for Lain-V Track 3.

Reads the verified raw JSON files under ``research/infer_opt/data/`` and writes
four figure pairs into ``research/infer_opt/figures/``:

  - fig1_baseline_anatomy.{svg,pdf}
  - fig2_batch_scaling.{svg,pdf}
  - fig3_optimization_ladder.{svg,pdf}
  - fig4_cuda_ablation_multism.{svg,pdf}

Run with any Python environment containing ``matplotlib`` and ``numpy``:
    python research/infer_opt/make_infer_figures.py
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import FixedLocator, FuncFormatter

REPO_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = REPO_ROOT / "research" / "infer_opt" / "data"
OUT_DIR = Path(__file__).resolve().parent / "figures"

# Colorblind-safe, restrained scientific palette (neutral slate + steel/teal/amber/crimson)
C_INK = "#1E293B"
C_SUB = "#475569"
C_MUTED = "#94A3B8"
C_GRID = "#E2E8F0"
C_BG = "#FFFFFF"
C_PANEL = "#F8FAFC"

C_BLUE = "#2563EB"
C_BLUE_DARK = "#1D4ED8"
C_NAVY = "#0F3D6E"
C_TEAL = "#0D9488"
C_TEAL_DARK = "#0F766E"
C_SLATE = "#64748B"
C_SLATE_LIGHT = "#CBD5E1"
C_AMBER = "#D97706"
C_AMBER_LIGHT = "#F59E0B"
C_CORAL = "#EA580C"
C_CRIMSON = "#DC2626"
C_CRIMSON_SOFT = "#F87171"
C_PURPLE = "#6D28D9"


def configure_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Liberation Sans", "DejaVu Sans", "Arial"],
            "font.size": 9.0,
            "axes.titlesize": 10.5,
            "axes.titleweight": "bold",
            "axes.titlecolor": C_INK,
            "axes.labelsize": 9.0,
            "axes.labelcolor": C_INK,
            "axes.edgecolor": "#CBD5E1",
            "axes.linewidth": 0.8,
            "axes.facecolor": C_BG,
            "figure.facecolor": C_BG,
            "xtick.color": C_SUB,
            "ytick.color": C_INK,
            "xtick.labelsize": 8.2,
            "ytick.labelsize": 8.2,
            "legend.frameon": True,
            "legend.facecolor": "#FFFFFF",
            "legend.edgecolor": "#E2E8F0",
            "legend.framealpha": 0.96,
            "legend.fontsize": 7.9,
            "svg.fonttype": "none",
            "pdf.fonttype": 42,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "savefig.dpi": 200,
        }
    )


def load_json(name: str) -> dict[str, Any]:
    return json.loads((DATA_DIR / name).read_text(encoding="utf-8"))


def save_pair(fig: plt.Figure, stem: str) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for ext in ("svg", "pdf"):
        out = OUT_DIR / f"{stem}.{ext}"
        fig.savefig(out, format=ext, bbox_inches="tight", pad_inches=0.14)
    plt.close(fig)


def make_fig1(anat: dict[str, Any], cuda_res: dict[str, Any]) -> None:
    """Single-VM B=1 PyTorch Eager FP32 anatomy + GPU active category breakdown."""
    t = anat["b1_eager_fp32_anatomy"]["timing_us_per_window"]
    k = anat["b1_eager_fp32_anatomy"]["kernels_per_window"]
    cats = anat["b1_eager_fp32_anatomy"]["category_breakdown_annotated"]
    sh_rust = anat["shadow_overhead"]["rust_reference_soc_us_per_win"]["median_us_per_win"]

    # Pick exact native v2 single W8A16 quicksort reference for scale comparison
    v2_qs = next(
        r
        for r in cuda_res["rows"]
        if r["suite"] == "single" and r["quant"] == "W8A16" and r["elf"] == "quicksort"
    )
    v2_ms = v2_qs["ms_per_win"]

    fig, (ax1, ax2) = plt.subplots(
        1,
        2,
        figsize=(12.2, 4.7),
        gridspec_kw={"width_ratios": [1.0, 1.28], "wspace": 0.42},
    )

    # --- Panel (a): Wall-time launch-bound vs GPU active ---
    full_wall_ms = t["clean_full_step_median_us"] / 1000.0
    full_gpu_ms = (t["profiler_full_gpu_kernel_union_us"] + t["profiler_full_gpu_memcpy_sum_us"]) / 1000.0
    full_idle_ms = full_wall_ms - full_gpu_ms
    full_idle_pct = t["launch_bound_pct_full"]

    fwd_wall_ms = t["clean_fwd_wall_us"] / 1000.0
    fwd_gpu_ms = t["profiler_fwd_gpu_kernel_union_us"] / 1000.0
    fwd_idle_ms = fwd_wall_ms - fwd_gpu_ms
    fwd_idle_pct = t["launch_bound_pct_fwd"]

    y_pos = np.array([2.0, 1.0, 0.0])
    labels_a = [
        "Eager FP32\nFull Step\n(1,427 kernels)",
        "Eager FP32\nforward() Only\n(1,407 kernels)",
        "Native v2 W8A16\nSingle Kernel\n(1 coop. launch)",
    ]
    h = 0.56

    ax1.barh(y_pos[0], full_gpu_ms, height=h, color=C_BLUE, label="GPU active (kernels + memcpy)")
    ax1.barh(y_pos[0], full_idle_ms, left=full_gpu_ms, height=h, color="#CBD5E1", hatch="///", edgecolor="#64748B", linewidth=0.5, label="Host launch-bound idle")
    ax1.barh(y_pos[1], fwd_gpu_ms, height=h, color=C_BLUE)
    ax1.barh(y_pos[1], fwd_idle_ms, left=fwd_gpu_ms, height=h, color="#CBD5E1", hatch="///", edgecolor="#64748B", linewidth=0.5)
    ax1.barh(y_pos[2], v2_ms, height=h, color=C_TEAL, label="Optimized CUDA v2 (ref.)")

    # Segment labels inside / beside bars
    ax1.text(full_gpu_ms / 2, y_pos[0], f"{full_gpu_ms:.2f} ms\n{100 - full_idle_pct:.1f}%", ha="center", va="center", color="white", fontsize=7.8, fontweight="bold")
    ax1.text(full_gpu_ms + full_idle_ms / 2, y_pos[0], f"{full_idle_ms:.2f} ms idle\n({full_idle_pct:.1f}%)", ha="center", va="center", color=C_INK, fontsize=7.8, fontweight="bold")
    ax1.text(full_wall_ms + 0.35, y_pos[0], f"{full_wall_ms:.2f}", va="center", fontsize=7.9, color=C_SUB, fontweight="bold")

    ax1.text(fwd_gpu_ms / 2, y_pos[1], f"{fwd_gpu_ms:.2f} ms\n{100 - fwd_idle_pct:.1f}%", ha="center", va="center", color="white", fontsize=7.8, fontweight="bold")
    ax1.text(fwd_gpu_ms + fwd_idle_ms / 2, y_pos[1], f"{fwd_idle_ms:.2f} ms idle\n({fwd_idle_pct:.1f}%)", ha="center", va="center", color=C_INK, fontsize=7.8, fontweight="bold")
    ax1.text(fwd_wall_ms + 0.35, y_pos[1], f"{fwd_wall_ms:.2f}", va="center", fontsize=7.9, color=C_SUB, fontweight="bold")

    ax1.text(
        v2_ms + 0.45,
        y_pos[2] + 0.16,
        f"{v2_ms:.2f} ms/win  ({full_wall_ms / v2_ms:.1f}x vs 25.3 ms step)",
        va="center",
        color=C_TEAL_DARK,
        fontsize=7.8,
        fontweight="bold",
    )

    ax1.set_yticks(y_pos)
    ax1.set_yticklabels(labels_a, fontsize=8.0)
    ax1.set_xlim(0, 29.8)
    ax1.set_ylim(-0.68, 2.65)
    ax1.set_xlabel("Latency per Window (ms, lower is better)")
    ax1.set_title("(a) Host Launch-Bound Breakdown (B = 1)", loc="left", pad=10)
    ax1.grid(axis="x", color=C_GRID, linestyle="-", linewidth=0.7)
    ax1.set_axisbelow(True)
    ax1.legend(loc="lower right", bbox_to_anchor=(1.0, 0.0), fontsize=7.2)

    # Compact footnote badge inside panel (a) for microbench IO + Shadow
    note_a = (
        f"p95 step: {t['clean_full_step_p95_us']/1000:.2f} ms  |  "
        f"Sync H2D/D2H RTT: ~14–19 us (fixed)  |  "
        f"Rust shadow ref: {sh_rust:.3f} us/win (<0.01%)"
    )
    ax1.text(
        0.0,
        -0.21,
        note_a,
        transform=ax1.transAxes,
        fontsize=6.9,
        color=C_SUB,
    )

    # --- Panel (b): Active GPU kernel time breakdown (7.78 ms = 100%) ---
    norm_c = cats["norm_rope_elementwise"]
    ffn_c = cats["ffn_total"]
    gemm_c = cats["gemm_linear_non_ffn"]
    attn_c = cats["attention_sdpa"]
    io_c = cats["input_prep_and_output_decode"]

    cat_names = [
        "Norm / RoPE /\nElementwise",
        "FFN\n(w12 + SiLU*mul + w3)",
        "GEMM / Linear\n(non-FFN)",
        "Attention\n(SDPA FMHA)",
        "Input Prep &\nOutput Decode",
        "Shadow Verify\n(Rust ref. core)",
    ]
    y2 = np.arange(len(cat_names))[::-1]
    h2 = 0.58

    # Row 0: Norm / RoPE / Elemwise
    ax2.barh(y2[0], norm_c["gpu_sum_us_per_win"], height=h2, color=C_AMBER)
    # Row 1: FFN stacked (w12, silu_mul, w3)
    w12 = ffn_c["sub"]["w12_gate_up"]["gpu_sum_us_per_win"]
    silu = ffn_c["sub"]["silu_mul"]["gpu_sum_us_per_win"]
    w3 = ffn_c["sub"]["w3_down"]["gpu_sum_us_per_win"]
    ax2.barh(y2[1], w12, height=h2, color=C_BLUE_DARK)
    ax2.barh(y2[1], silu, left=w12, height=h2, color="#60A5FA")
    ax2.barh(y2[1], w3, left=w12 + silu, height=h2, color=C_NAVY)
    ax2.text(w12 / 2, y2[1], "w12", ha="center", va="center", color="white", fontsize=6.8, fontweight="bold")
    ax2.text(w12 + silu / 2, y2[1], "act", ha="center", va="center", color=C_INK, fontsize=6.2, fontweight="bold")
    ax2.text(w12 + silu + w3 / 2, y2[1], "w3", ha="center", va="center", color="white", fontsize=6.8, fontweight="bold")
    # Row 2: non-FFN GEMM
    ax2.barh(y2[2], gemm_c["gpu_sum_us_per_win"], height=h2, color=C_BLUE)
    # Row 3: Attention
    ax2.barh(y2[3], attn_c["gpu_sum_us_per_win"], height=h2, color=C_TEAL)
    # Row 4: Input prep + Output decode
    prep = io_c["sub"]["input_prep"]["gpu_sum_us_per_win"]
    dec = io_c["sub"]["output_decode"]["gpu_sum_us_per_win"]
    ax2.barh(y2[4], prep, height=h2, color=C_SLATE)
    ax2.barh(y2[4], dec, left=prep, height=h2, color=C_SLATE_LIGHT)
    # Row 5: Shadow reference (<0.01%)
    ax2.barh(y2[5], max(sh_rust, 14.0), height=h2 * 0.6, color=C_CRIMSON, alpha=0.0)
    ax2.plot([6.0], [y2[5]], marker="|", markersize=12, markeredgewidth=2.0, color=C_TEAL_DARK)

    # Labels with us, %, and launch count
    entries = [
        (y2[0], norm_c["gpu_sum_us_per_win"], f"{norm_c['gpu_sum_us_per_win']:,.1f} us ({norm_c['pct_of_gpu_active']:.1f}%)  ·  1,003 kernels (70.3%)"),
        (y2[1], ffn_c["gpu_sum_us_per_win"], f"{ffn_c['gpu_sum_us_per_win']:,.1f} us ({ffn_c['pct_of_gpu_active']:.1f}%)  ·  120 kernels (8.4%)"),
        (y2[2], gemm_c["gpu_sum_us_per_win"], f"{gemm_c['gpu_sum_us_per_win']:,.1f} us ({gemm_c['pct_of_gpu_active']:.1f}%)  ·  141 kernels (9.9%)"),
        (y2[3], attn_c["gpu_sum_us_per_win"], f"{attn_c['gpu_sum_us_per_win']:,.1f} us ({attn_c['pct_of_gpu_active']:.1f}%)  ·  108 kernels (7.6%)"),
        (y2[4], io_c["gpu_sum_us_per_win"], f"{io_c['gpu_sum_us_per_win']:,.1f} us ({io_c['pct_of_gpu_active']:.1f}%)  ·  55 kernels (3.8%)"),
        (y2[5], 12.0, f"{sh_rust:.3f} us (<0.01%)  ·  native W8A16 delta +0.05–0.28 us/win"),
    ]
    for yp, xval, txt in entries:
        ax2.text(xval + 50, yp, txt, va="center", ha="left", fontsize=7.6, color=C_INK)

    ax2.set_yticks(y2)
    ax2.set_yticklabels(cat_names, fontsize=8.0)
    ax2.set_xlim(0, 4450)
    ax2.set_ylim(-0.6, 5.65)
    ax2.set_xlabel("GPU Active Kernel Time per Window (us, sum = 7,783 us)")
    ax2.set_title("(b) Active GPU Time & Launch Fragmentation", loc="left", pad=10)
    ax2.grid(axis="x", color=C_GRID, linestyle="-", linewidth=0.7)
    ax2.set_axisbelow(True)
    ax2.xaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{int(x):,}"))
    ax2.text(
        0.0,
        -0.21,
        "100% attributed (0 unattributed kernels)  |  FFN sub: w12=1,065 us, silu_mul=225 us, w3=712 us",
        transform=ax2.transAxes,
        fontsize=6.9,
        color=C_SUB,
    )

    fig.suptitle(
        "Lain-V Baseline Bottleneck Anatomy — RTX 2060 SUPER (sm_75, 34 SMs, 4 MiB L2)",
        fontsize=12.0,
        fontweight="bold",
        color=C_INK,
        y=1.01,
    )
    save_pair(fig, "fig1_baseline_anatomy")


def make_fig2(anat: dict[str, Any]) -> None:
    """Batch scaling B=1..32 across Eager/CUDA Graph FP32 & FP16 AMP."""
    bs_info = anat["batch_scaling"]
    modes = bs_info["modes"]
    flops_per_win = bs_info["analytical_fp16"]["total_flops_per_win"]  # 8.1215 GFLOPs
    peak_tc_tf = anat["gpu_specs"]["peak_fp16_tensor_tflops_ref"]  # 57.4 TFLOPS
    batches = [1, 2, 4, 8, 16, 32]
    x = np.arange(len(batches))

    series = [
        ("eager_fp32", "Eager FP32", C_SLATE, "--", "s", 1.7),
        ("eager_fp16_amp", "Eager FP16 AMP", C_CRIMSON, "--", "^", 1.7),
        ("cudagraph_fp32", "CUDA Graph FP32", C_BLUE, "-", "o", 2.1),
        ("cudagraph_fp16_amp", "CUDA Graph FP16 AMP", C_TEAL, "-", "D", 2.2),
    ]

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(11.8, 4.6), gridspec_kw={"wspace": 0.30}
    )

    # --- Panel (a): Batch latency ---
    for key, label, col, ls, mk, lw in series:
        rows = modes[key]
        ys = [r["wall_ms_per_batch"] for r in rows]
        ax1.plot(x, ys, color=col, linestyle=ls, marker=mk, markersize=5.8, linewidth=lw, label=label)

    # Annotate key points (avoid overlap)
    cg16 = modes["cudagraph_fp16_amp"]
    eg16 = modes["eager_fp16_amp"]
    eg32 = modes["eager_fp32"]
    ax1.annotate(
        f"B=1: {cg16[0]['wall_ms_per_batch']:.2f} ms",
        xy=(0, cg16[0]["wall_ms_per_batch"]),
        xytext=(0.18, 1.3),
        fontsize=7.3,
        color=C_TEAL_DARK,
        fontweight="bold",
        arrowprops=dict(arrowstyle="->", color=C_TEAL_DARK, lw=0.8),
    )
    ax1.annotate(
        f"AMP slower\n({eg16[0]['wall_ms_per_batch']:.1f} vs {eg32[0]['wall_ms_per_batch']:.1f})",
        xy=(0, eg16[0]["wall_ms_per_batch"]),
        xytext=(0.35, 45.5),
        fontsize=7.1,
        color=C_CRIMSON,
        arrowprops=dict(arrowstyle="->", color=C_CRIMSON, lw=0.8),
    )
    ax1.text(5.11, eg32[-1]["wall_ms_per_batch"], f"{eg32[-1]['wall_ms_per_batch']:.1f}", va="center", ha="left", fontsize=7.2, color=C_SLATE, fontweight="bold")
    ax1.text(5.11, cg16[-1]["wall_ms_per_batch"], f"{cg16[-1]['wall_ms_per_batch']:.1f}", va="center", ha="left", fontsize=7.2, color=C_TEAL_DARK, fontweight="bold")

    ax1.set_xticks(x)
    ax1.set_xticklabels([str(b) for b in batches])
    ax1.set_xlim(-0.25, 5.64)
    ax1.set_ylim(0, 96)
    ax1.set_xlabel("Batch Size B (concurrent VMs)")
    ax1.set_ylabel("Wall Latency per Batch (ms)")
    ax1.set_title("(a) Batch Latency Scaling (B = 1 to 32)", loc="left", pad=10)
    ax1.grid(axis="y", color=C_GRID, linewidth=0.7)
    ax1.set_axisbelow(True)
    ax1.legend(loc="upper left", fontsize=7.7)

    # --- Panel (b): Aggregate win/s + exact proportional TFLOPS axis ---
    for key, label, col, ls, mk, lw in series:
        rows = modes[key]
        ys = [r["agg_win_s"] for r in rows]
        ax2.plot(x, ys, color=col, linestyle=ls, marker=mk, markersize=5.8, linewidth=lw, label=label)

    # Saturation band & annotation at B=8
    ax2.axvline(3, color=C_AMBER, linestyle=":", linewidth=1.2, alpha=0.85)
    sat_w = cg16[3]["agg_win_s"]
    sat_tf = cg16[3]["eff_tflops"]
    ax2.annotate(
        f"Saturation at B = 8\n{sat_w:.0f} win/s · {sat_tf:.2f} TFLOPS\n({sat_tf / peak_tc_tf * 100:.1f}% of 57.4 TF Tensor Core peak)",
        xy=(3, sat_w),
        xytext=(0.12, 650),
        fontsize=7.0,
        color=C_INK,
        bbox=dict(boxstyle="round,pad=0.32", facecolor="#FFFBEB", edgecolor="#FCD34D", lw=0.8),
        arrowprops=dict(arrowstyle="->", color=C_AMBER, lw=0.9, connectionstyle="arc3,rad=-0.12"),
    )

    # End labels
    ax2.text(5.10, modes["eager_fp16_amp"][-1]["agg_win_s"] + 16, f"{modes['eager_fp16_amp'][-1]['agg_win_s']:.0f}", va="center", fontsize=7.2, color=C_CRIMSON, fontweight="bold")
    ax2.text(5.10, cg16[-1]["agg_win_s"] - 14, f"{cg16[-1]['agg_win_s']:.0f}", va="center", fontsize=7.2, color=C_TEAL_DARK, fontweight="bold")
    ax2.text(5.10, modes["eager_fp32"][-1]["agg_win_s"] + 14, f"{modes['eager_fp32'][-1]['agg_win_s']:.0f}", va="center", fontsize=7.2, color=C_SLATE, fontweight="bold")
    ax2.text(5.10, modes["cudagraph_fp32"][-1]["agg_win_s"] - 16, f"{modes['cudagraph_fp32'][-1]['agg_win_s']:.0f}", va="center", fontsize=7.2, color=C_BLUE, fontweight="bold")

    ax2.set_xticks(x)
    ax2.set_xticklabels([str(b) for b in batches])
    ax2.set_xlim(-0.25, 5.56)
    ax2.set_ylim(0, 765)
    ax2.set_xlabel("Batch Size B (concurrent VMs)")
    ax2.set_ylabel("Aggregate Throughput (windows / s)")
    ax2.set_title("(b) Throughput & Effective TFLOPS (8.12 GFLOPs/win)", loc="left", pad=10)
    ax2.grid(axis="y", color=C_GRID, linewidth=0.7)
    ax2.set_axisbelow(True)

    # Exact secondary y-axis: TFLOPS = win/s * 8.121539072e-3
    factor = flops_per_win / 1e12
    ax2r = ax2.twinx()
    ax2r.spines["top"].set_visible(False)
    ax2r.spines["right"].set_color("#CBD5E1")
    ax2r.spines["right"].set_linewidth(0.8)
    ax2r.set_ylim(0, 765 * factor)
    ax2r.set_ylabel("Effective TFLOPS", color=C_SUB, fontsize=8.8)
    ax2r.tick_params(axis="y", labelsize=8.0, colors=C_SUB)
    ax2r.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:.1f}"))

    fig.text(
        0.5,
        -0.04,
        "Model weights: FP32 = 7.85 MB (exceeds 4 MiB L2) vs FP16 = 3.93 MB (fits in L2; recurrent body 3.42 MB).  "
        "All CUDA Graph points run ~100% GPU active duty; effective unique-weight BW <= 1.2 GB/s.",
        ha="center",
        fontsize=7.3,
        color=C_SUB,
    )
    fig.suptitle(
        "Batch Size Scaling & Roofline Saturation — PyTorch Eager vs CUDA Graph",
        fontsize=12.0,
        fontweight="bold",
        color=C_INK,
        y=1.01,
    )
    save_pair(fig, "fig2_batch_scaling")


def make_fig3(pt_ab: dict[str, Any], cuda_res: dict[str, Any]) -> None:
    """End-to-end B=1 optimization ladder on quicksort.elf (866w, full run, 0 mismatches)."""
    pm = pt_ab["pytorch_modes"]
    nm = pt_ab["native_cuda_modes"]

    def get_cuda(suite: str, quant: str, burst_k: int | None = None, sh: bool = True) -> dict[str, Any]:
        return next(
            r
            for r in cuda_res["rows"]
            if r["elf"] == "quicksort"
            and r["suite"] == suite
            and r["quant"] == quant
            and r["shadow_check"] == sh
            and (burst_k is None or r["burst_k"] == burst_k)
        )

    base_ms = pm["A_eager_fp32"]["elfs"]["quicksort"]["ms_per_win"]

    # Ordered from slowest (top) to fastest (bottom)
    entries: list[tuple[str, float, float, str]] = [
        ("Eager FP16 AMP", pm["B1_eager_fp16_amp"]["elfs"]["quicksort"]["ms_per_win"], pm["B1_eager_fp16_amp"]["elfs"]["quicksort"]["inst_per_s"], "regress"),
        ("Eager FP16 Pure", pm["B2_eager_fp16_pure"]["elfs"]["quicksort"]["ms_per_win"], pm["B2_eager_fp16_pure"]["elfs"]["quicksort"]["inst_per_s"], "regress"),
        ("Eager FP32 (baseline)", base_ms, pm["A_eager_fp32"]["elfs"]["quicksort"]["inst_per_s"], "baseline"),
        ("CUDA Graph FP32", pm["C1_cudagraph_fp32"]["elfs"]["quicksort"]["ms_per_win"], pm["C1_cudagraph_fp32"]["elfs"]["quicksort"]["inst_per_s"], "cg"),
        ("CG + ZeroSync + FusedIO FP32", pm["D1_cg_zerosync_fused_fp32"]["elfs"]["quicksort"]["ms_per_win"], pm["D1_cg_zerosync_fused_fp32"]["elfs"]["quicksort"]["inst_per_s"], "cg"),
        ("CUDA Graph FP16 Pure", pm["C3_cudagraph_fp16_pure"]["elfs"]["quicksort"]["ms_per_win"], pm["C3_cudagraph_fp16_pure"]["elfs"]["quicksort"]["inst_per_s"], "cg"),
        ("CG + ZeroSync + FusedIO FP16 Pure", pm["D3_cg_zerosync_fused_fp16_pure"]["elfs"]["quicksort"]["ms_per_win"], pm["D3_cg_zerosync_fused_fp16_pure"]["elfs"]["quicksort"]["inst_per_s"], "cg"),
        ("torch.compile(RO) FP32", pm["E1_compile_reduce_overhead_fp32"]["elfs"]["quicksort"]["ms_per_win"], pm["E1_compile_reduce_overhead_fp32"]["elfs"]["quicksort"]["inst_per_s"], "compile"),
        ("torch.compile(RO) FP16 AMP", pm["E2_compile_reduce_overhead_fp16_amp"]["elfs"]["quicksort"]["ms_per_win"], pm["E2_compile_reduce_overhead_fp16_amp"]["elfs"]["quicksort"]["inst_per_s"], "compile"),
        ("torch.compile(RO) FP16 Pure", pm["E3_compile_reduce_overhead_fp16_pure"]["elfs"]["quicksort"]["ms_per_win"], pm["E3_compile_reduce_overhead_fp16_pure"]["elfs"]["quicksort"]["inst_per_s"], "compile"),
        ("Orig CUDA FP16 (lainv-cli, G=102)", nm["F1_lainv_cli_fp16"]["quicksort"]["shadow_on"]["ms_per_win"], nm["F1_lainv_cli_fp16"]["quicksort"]["shadow_on"]["inst_per_s"], "cuda_orig"),
        ("Orig CUDA W8A16 (lainv-cli, G=136)", nm["F2_lainv_cli_w8a16"]["quicksort"]["shadow_on"]["ms_per_win"], nm["F2_lainv_cli_w8a16"]["quicksort"]["shadow_on"]["inst_per_s"], "cuda_orig"),
        ("v2 Burst K=256 FP16 (93 launches)", get_cuda("burst", "Fp16", 256)["ms_per_win"], get_cuda("burst", "Fp16", 256)["inst_per_s"], "cuda_burst"),
        ("v2 Burst K=256 W8A16 (93 launches)", get_cuda("burst", "W8A16", 256)["ms_per_win"], get_cuda("burst", "W8A16", 256)["inst_per_s"], "cuda_burst"),
        ("v2 Single FP16 (WindowBackend)", get_cuda("single", "Fp16")["ms_per_win"], get_cuda("single", "Fp16")["inst_per_s"], "cuda_best"),
        ("v2 Single W8A16 (WindowBackend)", get_cuda("single", "W8A16")["ms_per_win"], get_cuda("single", "W8A16")["inst_per_s"], "cuda_best"),
    ]

    palette = {
        "regress": C_CRIMSON_SOFT,
        "baseline": C_SLATE,
        "cg": "#60A5FA",
        "compile": C_BLUE,
        "cuda_orig": C_AMBER,
        "cuda_burst": C_TEAL,
        "cuda_best": C_TEAL_DARK,
    }

    n = len(entries)
    y = np.arange(n)[::-1]
    labels = [e[0] for e in entries]
    ms_vals = [e[1] for e in entries]
    ips_vals = [e[2] for e in entries]
    colors = [palette[e[3]] for e in entries]

    fig, (ax1, ax2) = plt.subplots(
        1,
        2,
        figsize=(12.2, 6.45),
        sharey=True,
        gridspec_kw={"width_ratios": [1.06, 1.0], "wspace": 0.08},
    )

    # Subtle group separators between Eager / CG / Compile / Native CUDA
    for sep_idx in (2.5, 6.5, 9.5):
        sep_y = (n - 1) - sep_idx
        for ax in (ax1, ax2):
            ax.axhline(sep_y, color="#CBD5E1", linestyle="--", linewidth=0.8, zorder=0)

    ax1.barh(y, ms_vals, height=0.66, color=colors, edgecolor="none")
    ax1.set_xscale("log")
    ax1.set_xlim(1.0, 56.0)
    ax1.xaxis.set_major_locator(FixedLocator([1, 2, 5, 10, 20, 25]))
    ax1.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{int(v)}"))
    ax1.set_xticks([1, 2, 5, 10, 20, 25])
    ax1.xaxis.set_minor_locator(FixedLocator([]))
    ax1.grid(axis="x", color=C_GRID, linewidth=0.7)
    ax1.set_axisbelow(True)
    ax1.set_xlabel("Latency per Window (ms, log scale — lower is better)")
    ax1.set_title("(a) Window Latency & Speedup vs Eager FP32", loc="left", pad=10)

    for yi, ms, cat in zip(y, ms_vals, [e[3] for e in entries]):
        sp = base_ms / ms
        txt_col = C_CRIMSON if cat == "regress" else (C_TEAL_DARK if cat == "cuda_best" else C_INK)
        ax1.text(ms * 1.04, yi, f"{ms:.2f} ms  ({sp:.2f}x)", va="center", ha="left", fontsize=7.5, color=txt_col, fontweight="bold" if cat in ("cuda_best", "compile", "regress") and ms in (min(ms_vals), max(ms_vals), 2.7483) else "normal")

    ax2.barh(y, ips_vals, height=0.66, color=colors, edgecolor="none")
    ax2.set_xlim(0, 2380)
    ax2.grid(axis="x", color=C_GRID, linewidth=0.7)
    ax2.set_axisbelow(True)
    ax2.set_xlabel("Effective Instruction Rate (retired inst/s — higher is better)")
    ax2.set_title("(b) End-to-End Throughput (IPC = 2.83, 0 mismatches)", loc="left", pad=10)
    ax2.tick_params(axis="y", left=False)

    for yi, ips, cat in zip(y, ips_vals, [e[3] for e in entries]):
        txt_col = C_CRIMSON if cat == "regress" else (C_TEAL_DARK if cat == "cuda_best" else C_INK)
        fw = "bold" if cat == "cuda_best" else "normal"
        ax2.text(ips + 28, yi, f"{ips:,.0f} IPS", va="center", ha="left", fontsize=7.5, color=txt_col, fontweight=fw)

    ax1.set_yticks(y)
    ax1.set_yticklabels(labels, fontsize=8.0)
    ax1.set_ylim(-0.7, n - 0.3)

    # Legend strip at top
    legend_handles = [
        mpatches.Patch(color=C_CRIMSON_SOFT, label="Eager FP16 (slower)"),
        mpatches.Patch(color=C_SLATE, label="Eager FP32 baseline"),
        mpatches.Patch(color="#60A5FA", label="CUDA Graph / ZeroSync+IO"),
        mpatches.Patch(color=C_BLUE, label="torch.compile(reduce-overhead)"),
        mpatches.Patch(color=C_AMBER, label="Orig CUDA (cpu_w4.cu)"),
        mpatches.Patch(color=C_TEAL, label="v2 Burst K=256 (GPU-resident)"),
        mpatches.Patch(color=C_TEAL_DARK, label="v2 Single (WindowBackend)"),
    ]
    fig.legend(
        handles=legend_handles,
        loc="upper center",
        bbox_to_anchor=(0.485, 0.945),
        ncol=4,
        fontsize=7.6,
        frameon=True,
    )

    fig.text(
        0.485,
        -0.015,
        "All 16 runs execute full quicksort.elf (866 windows, 2,450 retired insts, halted=true, a0=105, shadow_mismatches=0, Shadow ON).  "
        "On isa_torture.elf (IPC=3.30), v2 Single W8A16 reaches 2,249 IPS at the same 1.465 ms/win.  "
        "Orig CUDA in the same bench_infer_opt harness: 1.97 ms (FP16) / 1.87 ms (W8A16).",
        ha="center",
        fontsize=7.1,
        color=C_SUB,
    )
    fig.suptitle(
        "End-to-End B = 1 Optimization Ladder — quicksort.elf (Full Run, RTX 2060 SUPER)",
        fontsize=12.0,
        fontweight="bold",
        color=C_INK,
        y=0.99,
        x=0.485,
    )
    fig.subplots_adjust(top=0.84, bottom=0.09)
    save_pair(fig, "fig3_optimization_ladder")


def make_fig4(abl: dict[str, Any], cuda_res: dict[str, Any]) -> None:
    """Two-panel figure: (a) Multi-SM cooperative grid sweep, (b) Ablation delta us/win."""
    # --- Extract multi-SM sweep (deduplicate G=136 by mean) ---
    gs: dict[str, dict[int, list[float]]] = {"Fp16": {}, "W8A16": {}}
    for r in cuda_res["rows"]:
        if r["suite"] == "grid_sweep":
            gs[r["quant"]].setdefault(r["grid_blocks"], []).append(r["ms_per_win"])

    g_vals = sorted(gs["Fp16"].keys())
    fp16_ms = [float(np.mean(gs["Fp16"][g])) for g in g_vals]
    w8_ms = [float(np.mean(gs["W8A16"][g])) for g in g_vals]
    fp16_sp = [fp16_ms[0] / m for m in fp16_ms]
    w8_sp = [w8_ms[0] / m for m in w8_ms]

    # --- Extract ablation single-factor + recommended combo deltas vs v2 baseline ---
    def get_abl(quant: str, label: str) -> dict[str, Any] | None:
        for r in abl["rows"]:
            if r["suite"] == "burst" and r["quant"] == quant and r["config_label"] == label:
                return r
        return None

    base_fp16 = get_abl("Fp16", "baseline")["ms_per_win"] * 1000.0
    base_w8 = get_abl("W8A16", "baseline")["ms_per_win"] * 1000.0

    combo_fp16_lbl = "w3bk32+dblbuf+qf16+fbar+sk2+lb4+fsilu+qkv136+ldm"
    combo_w8_lbl = "i8+" + combo_fp16_lbl

    # (display name, json label, tag)
    abl_items: list[tuple[str, str, str | None, str]] = [
        ("fln+flnca (fused all LN)", "fln+flnca", "fln+flnca", "DROP"),
        ("fln (fused LN_SA/FFN)", "fln", "fln", "DROP"),
        ("bm16bn32 (16x32 tile)", "bm16bn32", "bm16bn32", "DROP"),
        ("bm32bn16 (32x16 tile)", "bm32bn16", "bm32bn16", "DROP"),
        ("lb5 (G=170, 96 regs)", "lb5", "lb5", "DROP"),
        ("sk3 (Split-K=3)", "sk3", "sk3", "DROP"),
        ("dblbuf (single-flag)*", "dblbuf", "dblbuf", "KEEP*"),
        ("lb4 (G=136, 0B spill)", "lb4", "lb4", "KEEP"),
        ("fsilu (rcp.approx.ftz)", "fsilu", "fsilu", "KEEP"),
        ("fbar (128B padded bar)", "fbar", "fbar", "KEEP"),
        ("qf16 (fused Q-norm+FP16)", "qf16", "qf16", "KEEP"),
        ("qkv136 (balanced QKV)", "qkv136", "qkv136", "KEEP"),
        ("i8 (PRMT magic-bias)", "", "i8", "KEEP"),
        ("ldm (ldmatrix.trans V)", "ldm", "ldm", "KEEP"),
        ("w3bk32 (W3 BK=32 uint4)", "w3bk32", "w3bk32", "KEEP"),
        ("sk2 (Split-K=2)", "sk2", "sk2", "KEEP"),
        ("Recommended Combo", combo_fp16_lbl, combo_w8_lbl, "WIN"),
    ]

    fig, (ax1, ax2) = plt.subplots(
        1,
        2,
        figsize=(12.9, 5.6),
        gridspec_kw={"width_ratios": [0.94, 1.36], "wspace": 0.48},
    )

    # --- Panel (a): Multi-SM cooperative grid scaling ---
    gx = np.arange(len(g_vals))
    ax1.plot(gx, w8_sp, color=C_TEAL_DARK, marker="D", markersize=6.0, linewidth=2.2, label="W8A16 (G=1: 60.44 ms → G=136: 1.53 ms)")
    ax1.plot(gx, fp16_sp, color=C_BLUE, marker="o", markersize=5.8, linewidth=2.0, linestyle="-", label="FP16 (G=1: 55.59 ms → G=136: 1.59 ms)")
    # Ideal linear curve up to G=34 (1 blk/SM)
    ideal_idx = [i for i, g in enumerate(g_vals) if g <= 34]
    ax1.plot(
        [gx[i] for i in ideal_idx],
        [g_vals[i] for i in ideal_idx],
        color=C_MUTED,
        linestyle="--",
        linewidth=1.1,
        label="Ideal linear (up to 34 SMs)",
    )
    sm_idx = g_vals.index(34)
    ax1.axvline(sm_idx, color=C_AMBER, linestyle=":", linewidth=1.2)
    ax1.text(sm_idx + 0.12, 2.2, "34 SMs\n(1 blk/SM)", fontsize=7.0, color=C_AMBER, va="bottom")

    # Key annotations cleanly separated from both curves and legend
    ax1.annotate(
        f"39.6x ({w8_ms[-1]:.2f} ms)",
        xy=(gx[-1], w8_sp[-1]),
        xytext=(gx[-1] - 0.85, 43.6),
        ha="center",
        fontsize=7.3,
        fontweight="bold",
        color=C_TEAL_DARK,
        arrowprops=dict(arrowstyle="->", color=C_TEAL_DARK, lw=0.8),
    )
    ax1.annotate(
        f"35.0x ({fp16_ms[-1]:.2f} ms)",
        xy=(gx[-1], fp16_sp[-1]),
        xytext=(gx[-1] - 2.05, 25.0),
        fontsize=7.3,
        fontweight="bold",
        color=C_BLUE,
        arrowprops=dict(arrowstyle="->", color=C_BLUE, lw=0.8),
    )
    ax1.text(gx[4] - 0.16, w8_sp[4] + 1.4, f"{w8_sp[4]:.1f}x", ha="right", fontsize=6.9, color=C_TEAL_DARK)
    ax1.text(gx[5] - 0.08, w8_sp[5] + 1.5, f"{w8_sp[5]:.1f}x", ha="center", fontsize=6.9, color=C_TEAL_DARK)
    ax1.text(gx[6], w8_sp[6] + 1.5, f"{w8_sp[6]:.1f}x", ha="center", fontsize=6.9, color=C_TEAL_DARK)

    ax1.set_xticks(gx)
    ax1.set_xticklabels([f"{g}\n({g/34:.0f}x)" if g >= 34 else str(g) for g in g_vals], fontsize=7.6)
    ax1.set_xlabel("Cooperative Grid Blocks G  (blocks/SM for G ≥ 34)")
    ax1.set_ylabel("Speedup vs G = 1 (higher is better)")
    ax1.set_ylim(0, 49.5)
    ax1.set_xlim(-0.3, len(g_vals) - 0.35)
    ax1.set_title("(a) Multi-SM Persistent Grid Scaling (quicksort, K=64)", loc="left", pad=10)
    ax1.grid(axis="y", color=C_GRID, linewidth=0.7)
    ax1.set_axisbelow(True)
    ax1.legend(loc="upper left", fontsize=7.0)

    # --- Panel (b): Per-optimization A/B delta (us/win vs v2 baseline) ---
    n_it = len(abl_items)
    y_b = np.arange(n_it)[::-1]
    bh = 0.36

    ax2.axvline(0, color=C_INK, linewidth=0.9, zorder=2)
    # Separator above Recommended Combo
    ax2.axhline(0.5, color="#94A3B8", linestyle="--", linewidth=0.9, zorder=1)
    # Separator between DROP and KEEP sections (below sk3 = index 5 -> y = n_it - 1 - 5.5)
    drop_sep_y = (n_it - 1) - 5.5
    ax2.axhline(drop_sep_y, color="#CBD5E1", linestyle=":", linewidth=0.9, zorder=1)

    for idx, (disp, lbl_f, lbl_w, tag) in enumerate(abl_items):
        yi = y_b[idx]
        d_f = (get_abl("Fp16", lbl_f)["ms_per_win"] * 1000.0 - base_fp16) if lbl_f else None
        d_w = (get_abl("W8A16", lbl_w)["ms_per_win"] * 1000.0 - base_w8) if lbl_w else None

        if d_f is not None and d_w is not None:
            cf = C_CRIMSON_SOFT if (tag == "DROP" and d_f > 0) or (d_f > 30) else C_BLUE
            cw = C_CRIMSON if (tag == "DROP" and d_w > 0) or (d_w > 30) else C_TEAL_DARK
            if tag == "WIN":
                cf, cw = C_BLUE, C_TEAL_DARK
            ax2.barh(yi + bh / 2, d_f, height=bh, color=cf, alpha=0.94, zorder=3)
            ax2.barh(yi - bh / 2, d_w, height=bh, color=cw, alpha=0.94, zorder=3)
            # Numeric labels: inside wide positive bars to avoid colliding with DROP lane
            if abs(d_f) >= 45 or tag in ("WIN", "KEEP*"):
                if d_f >= 300:
                    ax2.text(d_f - 10, yi + bh / 2, f"{d_f:+.0f}", va="center", ha="right", fontsize=6.4, color="white", fontweight="bold", zorder=4)
                else:
                    xpos = d_f + (8 if d_f >= 0 else -8)
                    ha = "left" if d_f >= 0 else "right"
                    ax2.text(xpos, yi + bh / 2, f"{d_f:+.0f}", va="center", ha=ha, fontsize=6.4, color=C_SUB)
            if abs(d_w) >= 45 or tag in ("WIN", "KEEP*"):
                if d_w >= 300:
                    ax2.text(d_w - 10, yi - bh / 2, f"{d_w:+.0f}", va="center", ha="right", fontsize=6.4, color="white", fontweight="bold", zorder=4)
                else:
                    xpos = d_w + (8 if d_w >= 0 else -8)
                    ha = "left" if d_w >= 0 else "right"
                    ax2.text(xpos, yi - bh / 2, f"{d_w:+.0f}", va="center", ha=ha, fontsize=6.4, color=C_INK, fontweight="bold" if tag == "WIN" else "normal")
        elif d_w is not None:
            ax2.barh(yi, d_w, height=bh, color=C_TEAL_DARK, alpha=0.94, zorder=3)
            ax2.text(d_w - 8, yi, f"{d_w:+.0f}", va="center", ha="right", fontsize=6.4, color=C_INK)

        # Dedicated right-margin KEEP/DROP tag lane
        tcol = C_CRIMSON if tag == "DROP" else (C_TEAL_DARK if tag in ("KEEP", "WIN") else C_AMBER)
        ax2.text(552, yi, tag, va="center", ha="right", fontsize=6.8, fontweight="bold", color=tcol)

    ax2.set_yticks(y_b)
    ax2.set_yticklabels([x[0] for x in abl_items], fontsize=7.6)
    ax2.set_xlim(-445, 566)
    ax2.set_ylim(-0.68, n_it - 0.3)
    ax2.set_xticks([-400, -200, 0, 200, 400])
    ax2.set_xlabel("Delta vs v2 Baseline (us/win; negative = faster)")
    ax2.set_title("(b) Single-Factor & Combo Ablation (quicksort, K=64, 0 mis)", loc="left", pad=10)
    ax2.grid(axis="x", color=C_GRID, linewidth=0.7)
    ax2.set_axisbelow(True)

    # Custom legend tucked strictly inside empty upper-left region (x < 0)
    lh = [
        mpatches.Patch(color=C_BLUE, label="FP16 (faster)"),
        mpatches.Patch(color=C_TEAL_DARK, label="W8A16 (faster)"),
        mpatches.Patch(color=C_CRIMSON_SOFT, label="FP16 (regressed)"),
        mpatches.Patch(color=C_CRIMSON, label="W8A16 (regressed)"),
    ]
    ax2.legend(handles=lh, loc="upper left", fontsize=6.45, ncol=2, columnspacing=0.8, handlelength=1.2, borderpad=0.35)

    fig.text(
        0.5,
        -0.025,
        f"v2 baseline (K=64, G=136): FP16 = {base_fp16:,.1f} us/win, W8A16 = {base_w8:,.1f} us/win.  "
        "*dblbuf alone forced G=102 on FP16 (+55 us), but with w3bk32+lb4 (G=136) saves -12.1 us (FP16) / -41.9 us (W8A16).  "
        "All 81/81 ablation & 18/18 sweep runs: shadow_mismatches=0.",
        ha="center",
        fontsize=7.0,
        color=C_SUB,
    )
    fig.suptitle(
        "Native CUDA v2 Scaling & Micro-Architecture Ablation — RTX 2060 SUPER (sm_75)",
        fontsize=12.0,
        fontweight="bold",
        color=C_INK,
        y=1.00,
    )
    save_pair(fig, "fig4_cuda_ablation_multism")


def main() -> None:
    configure_style()
    anat = load_json("baseline_anatomy.json")
    pt_ab = load_json("baseline_pytorch_ab.json")
    abl = load_json("cuda_ab_ablate.json")
    cuda_res = load_json("cuda_ab_results.json")

    make_fig1(anat, cuda_res)
    make_fig2(anat)
    make_fig3(pt_ab, cuda_res)
    make_fig4(abl, cuda_res)

    for stem in (
        "fig1_baseline_anatomy",
        "fig2_batch_scaling",
        "fig3_optimization_ladder",
        "fig4_cuda_ablation_multism",
    ):
        for ext in ("svg", "pdf"):
            p = OUT_DIR / f"{stem}.{ext}"
            print(f"{p.relative_to(REPO_ROOT)}: {p.stat().st_size:,} bytes")


if __name__ == "__main__":
    main()
