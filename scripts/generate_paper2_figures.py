"""Generate high-resolution vector figures (PDF + PNG) for Paper 2.

Reads:
  - ``results/paper2_breakthrough_results.json`` (untouched Breakthrough 1 & 2 results)
  - ``results/paper2_program_and_s20_results.json`` (S_20 T=16,384 stress test, multi-register
    program execution, S_20 drift sweep, and live homotopy trajectory telemetry)

Writes into ``paper2/figures/`` (and optionally ``results/figures_paper2/``):
  1. ``fig1_factorial_scaling_s20.{pdf,png}``
  2. ``fig2_unified_homotopy_ablation.{pdf,png}``
  3. ``fig3_program_state_execution.{pdf,png}``
  4. ``fig4_drift_and_homotopy_trajectory.{pdf,png}``

ZERO ``.clamp()`` / ``.clip()`` anywhere. Headless matplotlib (Agg backend).
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO = Path(__file__).resolve().parents[1]

# Colorblind-safe Okabe-Ito inspired palette consistent with Paper 1
C_BLUE = "#0B5FFF"
C_TEAL = "#009E73"
C_ORANGE = "#D55E00"
C_GOLD = "#E69F00"
C_SKY = "#56B4E9"
C_PURPLE = "#6A3D9A"
C_PINK = "#CC79A7"
C_DARK = "#222222"
C_GRAY = "#7F7F7F"


def _configure_style() -> None:
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 9.5,
        "axes.titlesize": 10.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 9.5,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.28,
        "grid.linestyle": "--",
        "legend.frameon": True,
        "legend.framealpha": 0.94,
        "legend.edgecolor": "#CCCCCC",
        "figure.dpi": 150,
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
    })


def _save_fig(fig: plt.Figure, out_dir: Path, stem: str) -> list[str]:
    written = []
    for ext in ("pdf", "png"):
        p = out_dir / f"{stem}.{ext}"
        fig.savefig(p)
        written.append(str(p))
    plt.close(fig)
    return written


def plot_fig1_factorial_scaling_s20(b12: dict, ext: dict, out_dir: Path) -> list[str]:
    """Fig 1: (a) Breaking n! memory ceiling (S_5..S_20), (b) Exact accuracy at T=4,096 & T=16,384."""
    mem = b12["audits"]["memory_scaling"]
    b1_sum = b12["summary"]["breakthrough1_factored_sn"]
    s20_ext = ext["summary"]["s20_ultralong_stress"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.6, 4.4))

    # Panel (a): Monolithic O(K n! (n-1)^2) vs Factored O(K n^2) readout parameters
    ns = [5, 8, 10, 20]
    x_pos = np.arange(len(ns))
    mono_params = [float(mem[f"S_{n}"]["monolithic_readout_params_sci"]) for n in ns]
    fact_readout = [float(mem[f"S_{n}"]["factored_readout_params"]) for n in ns]
    fact_total = [float(mem[f"S_{n}"]["factored_total_params"]) for n in ns]
    ratios = [float(mem[f"S_{n}"]["readout_compression_ratio_sci"]) for n in ns]

    ax1.plot(x_pos, mono_params, color=C_ORANGE, marker="s", linewidth=2.3, markersize=7,
             label=r"Monolithic $O(K n! (n-1)^2)$ Born Bank")
    ax1.plot(x_pos, fact_total, color=C_SKY, marker="^", linestyle="--", linewidth=1.9, markersize=6.5,
             label=r"Factored Slot Holonomy (Total Params)")
    ax1.plot(x_pos, fact_readout, color=C_BLUE, marker="o", linewidth=2.4, markersize=7,
             label=r"Factored Slot Probes $O(K n^2)$ Readout")
    ax1.fill_between(x_pos, fact_readout, mono_params, color=C_ORANGE, alpha=0.08)

    for xi, mp, fr, rat in zip(x_pos, mono_params, fact_readout, ratios):
        mid_y = math.sqrt(mp * fr)
        exp_val = int(math.floor(math.log10(rat)))
        mant = rat / (10.0 ** exp_val)
        lbl = f"{rat:.0f}x" if exp_val < 3 else rf"${mant:.1f}\times 10^{{{exp_val}}}\times$"
        ax1.annotate(
            lbl, xy=(xi, mid_y), ha="center", va="center", fontsize=8.0, fontweight="bold",
            color="#9A3400",
            bbox=dict(boxstyle="round,pad=0.2", facecolor="white", edgecolor="#F2C6A0", alpha=0.92),
        )

    ax1.set_yscale("log")
    ax1.set_ylim(50, 5e23)
    ax1.set_xticks(x_pos)
    ax1.set_xticklabels([
        "$S_5$\n(120)", "$S_8$\n($4.0\\times 10^4$)",
        "$S_{10}$\n($3.6\\times 10^6$)", "$S_{20}$\n($2.4\\times 10^{18}$)",
    ], fontsize=8.8)
    ax1.set_ylabel("Parameter Count (log scale)")
    ax1.set_xlabel("Symmetric Group $S_n$ (State Space Size $n!$)")
    ax1.set_title("(a) Breaking the $n!$ Readout Ceiling")
    ax1.legend(loc="upper left", fontsize=8.0)

    # Panel (b): Exact full-permutation accuracy across S_5..S_20 (T=4,096) & S_20 (T=16,384, 32 traj)
    cats = [
        "$S_5$\n($T{=}4{,}096$)",
        "$S_8$\n($T{=}4{,}096$)",
        "$S_{10}$\n($T{=}4{,}096$)",
        "$S_{20}$\n($T{=}4{,}096$)",
        "$S_{20}$ Stress\n($T{=}16{,}384$, 32x)",
    ]
    cx = np.arange(len(cats))
    fsh_vals = [
        b1_sum["S_5"]["factored_slot_holonomy"]["T4096"]["exact_acc"]["mean"],
        b1_sum["S_8"]["factored_slot_holonomy"]["T4096"]["exact_acc"]["mean"],
        b1_sum["S_10"]["factored_slot_holonomy"]["T4096"]["exact_acc"]["mean"],
        b1_sum["S_20"]["factored_slot_holonomy"]["T4096"]["exact_acc"]["mean"],
        s20_ext["exact_acc"]["mean"],
    ]
    dp4_vals = [
        np.nan,
        np.nan,
        b1_sum["S_10"]["deltaproduct_nh4"]["T4096"]["exact_acc"]["mean"],
        b1_sum["S_20"]["deltaproduct_nh4"]["T4096"]["exact_acc"]["mean"],
        np.nan,
    ]
    gdn_vals = [
        np.nan,
        np.nan,
        b1_sum["S_10"]["gated_deltanet"]["T4096"]["exact_acc"]["mean"],
        b1_sum["S_20"]["gated_deltanet"]["T4096"]["exact_acc"]["mean"],
        np.nan,
    ]

    w = 0.26
    # Center single-bar categories cleanly; group 3-bar categories (S_10, S_20) symmetrically
    fsh_x = np.array([0.0, 1.0, 2.0 - w, 3.0 - w, 4.0])
    bars_fsh = ax2.bar(fsh_x, fsh_vals, width=w, color=C_BLUE, edgecolor=C_DARK, linewidth=0.7,
                       label="FactoredSlotHolonomy (Ours)")
    dp_idx = [i for i, v in enumerate(dp4_vals) if not np.isnan(v)]
    bars_dp = ax2.bar(cx[dp_idx], [dp4_vals[i] for i in dp_idx], width=w, color=C_GOLD,
                      edgecolor=C_DARK, linewidth=0.7, label=r"DeltaProduct ($n_h=4$, matched)")
    gdn_idx = [i for i, v in enumerate(gdn_vals) if not np.isnan(v)]
    bars_gdn = ax2.bar(cx[gdn_idx] + w, [gdn_vals[i] for i in gdn_idx], width=w, color=C_ORANGE,
                       edgecolor=C_DARK, linewidth=0.7, label="Gated DeltaNet (matched)")

    for b in bars_fsh:
        h = b.get_height()
        ax2.text(b.get_x() + b.get_width() / 2.0, h + 1.8, f"{h:.1f}%",
                 ha="center", va="bottom", fontsize=7.8, fontweight="bold", color=C_BLUE)
    for b in bars_dp:
        h = b.get_height()
        ax2.text(b.get_x() + b.get_width() / 2.0, h + 1.8, f"{h:.2f}%",
                 ha="center", va="bottom", fontsize=7.3, fontweight="bold", color="#8A5A00")
    for b in bars_gdn:
        h = b.get_height()
        ax2.text(b.get_x() + b.get_width() / 2.0, h + 7.2, f"{h:.2f}%",
                 ha="center", va="bottom", fontsize=7.3, fontweight="bold", color="#9A3400")

    ax2.annotate(
        "1.57M steps\n(3 seeds, 0 errors!)",
        xy=(3.85, 84.0), xytext=(2.42, 48.0), ha="center",
        fontsize=7.6, color="#003599", fontweight="bold",
        arrowprops=dict(arrowstyle="->", color=C_BLUE, lw=1.2, connectionstyle="arc3,rad=0.14"),
        bbox=dict(boxstyle="round,pad=0.24", facecolor="#EEF4FF", edgecolor=C_BLUE, alpha=0.95),
    )

    ax2.set_xticks(cx)
    ax2.set_xticklabels(cats, fontsize=8.3)
    ax2.set_ylim(0.0, 128.0)
    ax2.set_yticks([0, 20, 40, 60, 80, 100])
    ax2.set_ylabel("Exact Full-Permutation Accuracy (%)")
    ax2.set_title("(b) Zero-Shot Long-Horizon Exact Extrapolation")
    ax2.legend(loc="upper center", ncol=2, fontsize=7.5, framealpha=0.96)

    fig.tight_layout()
    return _save_fig(fig, out_dir, "fig1_factorial_scaling_s20")


def plot_fig2_unified_homotopy_ablation(b12: dict, out_dir: Path) -> list[str]:
    """Fig 2: Unifying sparse m=8 & Coxeter S_5 (L=16) + Z_2 parity-twist diagnostic."""
    b2 = b12["summary"]["breakthrough2_unification"]
    p1 = b12["summary"]["paper1_main_reference"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.6, 4.4), sharey=True)

    # Panel (a): Sparse m=8 (T64_m8, T4096_m8, T4096_all)
    sp = b2["s5_sparse_m8"]
    models_a = [
        ("Paper-1\nCPQCH-MGH", p1["s5_sparse_m8_T64_m8"]["cpqch_mgh"]["mean"],
         p1["s5_sparse_m8_T64_m8"]["cpqch_mgh"]["std"], np.nan, 0.0, np.nan, 0.0),
        ("UnifiedCPQCH\n(no homotopy)", sp["ablation_cpqch_no_homotopy"]["T64_m8"]["s5_acc"]["mean"],
         sp["ablation_cpqch_no_homotopy"]["T64_m8"]["s5_acc"]["std"],
         sp["ablation_cpqch_no_homotopy"]["T4096_m8"]["s5_acc"]["mean"],
         sp["ablation_cpqch_no_homotopy"]["T4096_m8"]["s5_acc"]["std"],
         sp["ablation_cpqch_no_homotopy"]["T4096_all"]["s5_acc"]["mean"],
         sp["ablation_cpqch_no_homotopy"]["T4096_all"]["s5_acc"]["std"]),
        ("UnifiedSpinor\nSO(5)", sp["unified_spinor_so5"]["T64_m8"]["s5_acc"]["mean"],
         sp["unified_spinor_so5"]["T64_m8"]["s5_acc"]["std"],
         sp["unified_spinor_so5"]["T4096_m8"]["s5_acc"]["mean"],
         sp["unified_spinor_so5"]["T4096_m8"]["s5_acc"]["std"],
         sp["unified_spinor_so5"]["T4096_all"]["s5_acc"]["mean"],
         sp["unified_spinor_so5"]["T4096_all"]["s5_acc"]["std"]),
        ("UnifiedCPQCH\n(Homotopy, Ours)", sp["unified_cpqch_homotopy"]["T64_m8"]["s5_acc"]["mean"],
         sp["unified_cpqch_homotopy"]["T64_m8"]["s5_acc"]["std"],
         sp["unified_cpqch_homotopy"]["T4096_m8"]["s5_acc"]["mean"],
         sp["unified_cpqch_homotopy"]["T4096_m8"]["s5_acc"]["std"],
         sp["unified_cpqch_homotopy"]["T4096_all"]["s5_acc"]["mean"],
         sp["unified_cpqch_homotopy"]["T4096_all"]["s5_acc"]["std"]),
    ]
    x_a = np.arange(len(models_a))
    w = 0.25
    m1 = [row[1] for row in models_a]
    e1 = [row[2] for row in models_a]
    m2 = [row[3] for row in models_a]
    e2 = [row[4] for row in models_a]
    m3 = [row[5] for row in models_a]
    e3 = [row[6] for row in models_a]

    def _bounded_err(means, stds):
        lo = [0.0 if np.isnan(m) else min(s, m) for m, s in zip(means, stds)]
        hi = [0.0 if np.isnan(m) else min(s, max(0.0, 100.0 - m)) for m, s in zip(means, stds)]
        return [lo, hi]

    b_t64 = ax1.bar(x_a - w, m1, yerr=_bounded_err(m1, e1), width=w, color=C_SKY,
                    edgecolor=C_DARK, linewidth=0.7, capsize=3.2, label="T=64 (stride m=8)")
    idx_4k = [i for i, v in enumerate(m2) if not np.isnan(v)]
    b_4km = ax1.bar(x_a[idx_4k], [m2[i] for i in idx_4k],
                    yerr=_bounded_err([m2[i] for i in idx_4k], [e2[i] for i in idx_4k]),
                    width=w, color=C_TEAL, edgecolor=C_DARK, linewidth=0.7, capsize=3.2,
                    label="T=4,096 (stride m=8)")
    b_4ka = ax1.bar(x_a[idx_4k] + w, [m3[i] for i in idx_4k],
                    yerr=_bounded_err([m3[i] for i in idx_4k], [e3[i] for i in idx_4k]),
                    width=w, color=C_BLUE, edgecolor=C_DARK, linewidth=0.7, capsize=3.2,
                    label="T=4,096 (ALL steps, incl. odd)")

    # Crisp non-overlapping value annotations
    ax1.text(x_a[0] - w, m1[0] + min(e1[0], 100.0 - m1[0]) + 2.2, f"{m1[0]:.1f}%",
             ha="center", va="bottom", fontsize=7.6, fontweight="bold")
    # No-homotopy ablation (idx 1)
    ax1.text(x_a[1], m2[1] + 2.2, f"{m1[1]:.1f}% / {m2[1]:.1f}% / {m3[1]:.1f}%",
             ha="center", va="bottom", fontsize=7.1, fontweight="bold", color="#333333")
    # UnifiedSpinorSO5 (idx 2): 100% on stride-8, 66.7% on all
    ax1.text(x_a[2] - 0.5 * w, 102.0, "100.0%", ha="center", va="bottom",
             fontsize=7.6, fontweight="bold", color="#00664B")
    ax1.text(x_a[2] + w, m3[2] + min(e3[2], 100.0 - m3[2]) + 2.0, f"{m3[2]:.1f}%",
             ha="center", va="bottom", fontsize=7.6, fontweight="bold", color="#003599")
    # UnifiedCPQCH (idx 3): 100.0% across all 3 splits
    ax1.text(x_a[3], 102.2, "100.0% (all 3)", ha="center", va="bottom",
             fontsize=7.8, fontweight="bold", color="#003599")

    # Z_2 Parity-Twist callout on UnifiedSpinorSO5 T4096_all
    ax1.annotate(
        r"$\mathbb{Z}_2$ Parity-Twist in $\mathrm{SO}(5)$:" + "\n" + r"$(-I_4 \oplus +1)$ leaves even" + "\nstrides fixed (2/3 seeds = 50%)",
        xy=(2 + w, 66.0), xytext=(0.42, 46.0),
        fontsize=7.5, color="#7A1A00",
        arrowprops=dict(arrowstyle="->", color=C_ORANGE, lw=1.2, connectionstyle="arc3,rad=0.14"),
        bbox=dict(boxstyle="round,pad=0.25", facecolor="#FFF5EE", edgecolor=C_ORANGE, alpha=0.95),
    )

    ax1.set_xticks(x_a)
    ax1.set_xticklabels([r[0] for r in models_a], fontsize=8.3)
    ax1.set_ylim(0.0, 118.0)
    ax1.set_ylabel(r"$S_5$ State-Tracking Accuracy (%)")
    ax1.set_title(r"(a) Sparse Stride-$m=8$ Supervision ($S_5$)")
    ax1.legend(loc="upper left", fontsize=7.6)

    # Panel (b): Coxeter S_5 (L=16) across T64, T4096, and Braid Relator
    cx = b2["coxeter_s5_L16"]
    models_b = [
        ("Paper-1\nSpinor-SO(5)", p1["coxeter_s5_L16_T64"]["spinor_so5"]["mean"],
         p1["coxeter_s5_L16_T64"]["spinor_so5"]["std"], np.nan, np.nan),
        ("Paper-1\nCPQCH-MGH", p1["coxeter_s5_L16_T64"]["cpqch_mgh"]["mean"],
         p1["coxeter_s5_L16_T64"]["cpqch_mgh"]["std"], np.nan, np.nan),
        ("UnifiedSpinor\nSO(5) (Ours)", cx["unified_spinor_so5"]["T64"]["s5_acc"]["mean"],
         cx["unified_spinor_so5"]["T64"]["s5_acc"]["std"],
         cx["unified_spinor_so5"]["T4096"]["s5_acc"]["mean"],
         cx["unified_spinor_so5"]["braid_relator"]["s5_acc"]["mean"]),
        ("UnifiedCPQCH\n(Homotopy, Ours)", cx["unified_cpqch_homotopy"]["T64"]["s5_acc"]["mean"],
         cx["unified_cpqch_homotopy"]["T64"]["s5_acc"]["std"],
         cx["unified_cpqch_homotopy"]["T4096"]["s5_acc"]["mean"],
         cx["unified_cpqch_homotopy"]["braid_relator"]["s5_acc"]["mean"]),
    ]
    x_b = np.arange(len(models_b))
    bm1 = [r[1] for r in models_b]
    be1 = [r[2] for r in models_b]
    bm2 = [r[3] for r in models_b]
    bm3 = [r[4] for r in models_b]

    bb1 = ax2.bar(x_b - w, bm1, yerr=_bounded_err(bm1, be1), width=w, color=C_SKY,
                  edgecolor=C_DARK, linewidth=0.7, capsize=3.2, label="T=64")
    idx_u = [i for i, v in enumerate(bm2) if not np.isnan(v)]
    bb2 = ax2.bar(x_b[idx_u], [bm2[i] for i in idx_u], width=w, color=C_TEAL,
                  edgecolor=C_DARK, linewidth=0.7, label="T=4,096")
    bb3 = ax2.bar(x_b[idx_u] + w, [bm3[i] for i in idx_u], width=w, color=C_PURPLE,
                  edgecolor=C_DARK, linewidth=0.7, label=r"Braid Relators $(s_i s_{i+1})^3=e$")

    for i in (0, 1):
        hi = min(be1[i], max(0.0, 100.0 - bm1[i]))
        ax2.text(x_b[i] - w, bm1[i] + hi + 2.0, f"{bm1[i]:.1f}%",
                 ha="center", va="bottom", fontsize=7.8, fontweight="bold")
    for orig_i in idx_u:
        ax2.text(x_b[orig_i], 102.2, "100.0% (all 3)",
                 ha="center", va="bottom", fontsize=7.8, fontweight="bold", color="#005B42" if orig_i == 2 else "#003599")

    ax2.annotate(
        "Cured Paper-1 Coxeter\nco-adaptation: 42.6% -> 100.0%",
        xy=(2.0 - w, 96.5), xytext=(0.12, 74.0),
        fontsize=7.6, color="#005B42", fontweight="bold",
        arrowprops=dict(arrowstyle="->", color=C_TEAL, lw=1.2, connectionstyle="arc3,rad=-0.12"),
        bbox=dict(boxstyle="round,pad=0.25", facecolor="#ECFAF5", edgecolor=C_TEAL, alpha=0.95),
    )

    ax2.set_xticks(x_b)
    ax2.set_xticklabels([r[0] for r in models_b], fontsize=8.3)
    ax2.set_title(r"(b) High-Diameter Coxeter $S_5$ ($L_{\mathrm{train}}=16$)")
    ax2.legend(loc="lower right", fontsize=7.7)

    fig.tight_layout()
    return _save_fig(fig, out_dir, "fig2_unified_homotopy_ablation")


def plot_fig3_program_state_execution(ext: dict, out_dir: Path) -> list[str]:
    """Fig 3: Multi-Variable Register Program Execution (n=12 & n=20, T=4,096 scoped & persistent)."""
    ps = ext["summary"]["program_state_execution"]
    models = [
        ("factored_srpha", "FactoredSRPHA\n(Ours)", C_BLUE),
        ("factored_slot_holonomy_ablation", "FactoredSlot\n(no reset abl.)", C_SKY),
        ("deltaproduct_nh4", "DeltaProduct\n($n_h=4$)", C_GOLD),
        ("gated_deltanet", "Gated\nDeltaNet", C_ORANGE),
        ("causal_transformer", "Causal\nTransformer", C_DARK),
    ]

    fig, axes = plt.subplots(2, 2, figsize=(12.8, 7.4), sharey=True)
    panels = [
        (axes[0, 0], "n12", "exact_acc", r"(a) $n=12$ Registers ($4.79\times 10^8$ states) — Exact Full-State Acc"),
        (axes[0, 1], "n20", "exact_acc", r"(b) $n=20$ Registers ($2.43\times 10^{18}$ states) — Exact Full-State Acc"),
        (axes[1, 0], "n12", "slot_acc", r"(c) $n=12$ Registers — Per-Register Pointer Acc"),
        (axes[1, 1], "n20", "slot_acc", r"(d) $n=20$ Registers — Per-Register Pointer Acc"),
    ]
    w = 0.34
    x = np.arange(len(models))

    for idx_p, (ax, nkey, metric, title) in enumerate(panels):
        nd = ps[nkey]
        sc_m, sc_s, pe_m, pe_s = [], [], [], []
        for mkey, _, _ in models:
            md = nd[mkey]
            sc_m.append(float(md["T4096_scoped"][metric]["mean"]))
            sc_s.append(float(md["T4096_scoped"][metric]["std"]))
            pe_m.append(float(md["T4096_persistent"][metric]["mean"]))
            pe_s.append(float(md["T4096_persistent"][metric]["std"]))

        def _err(ms, ss):
            return [[min(s, m) for m, s in zip(ms, ss)], [min(s, max(0.0, 100.0 - m)) for m, s in zip(ms, ss)]]

        b_sc = ax.bar(x - w / 2.0, sc_m, yerr=_err(sc_m, sc_s), width=w, color=C_BLUE,
                      edgecolor=C_DARK, linewidth=0.7, capsize=3.0,
                      label="T=4,096 Scoped (with RESET_SCOPE)")
        b_pe = ax.bar(x + w / 2.0, pe_m, yerr=_err(pe_m, pe_s), width=w, color=C_TEAL,
                      edgecolor=C_DARK, linewidth=0.7, capsize=3.0, hatch="//",
                      label="T=4,096 Persistent (0 resets)")

        for side_dx, (bars, ms, ss) in ((-0.04, (b_sc, sc_m, sc_s)), (0.04, (b_pe, pe_m, pe_s))):
            for bar, m, s in zip(bars, ms, ss):
                hi = min(s, max(0.0, 100.0 - m))
                fmt = f"{m:.1f}%" if m >= 1.0 or m == 0.0 else f"{m:.2f}%"
                ax.text(bar.get_x() + bar.get_width() / 2.0 + side_dx, m + hi + 1.8, fmt,
                        ha="center", va="bottom", fontsize=6.9, fontweight="bold")

        ax.set_xticks(x)
        ax.set_xticklabels([m[1] for m in models], fontsize=8.4)
        ax.set_ylim(0.0, 116.0)
        ax.set_title(title)
        if idx_p in (0, 2):
            ax.set_ylabel("Accuracy (%)")

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 1.02), ncol=2, fontsize=9.0)
    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.96])
    return _save_fig(fig, out_dir, "fig3_program_state_execution")


def plot_fig4_drift_and_homotopy_trajectory(ext: dict, out_dir: Path) -> list[str]:
    """Fig 4: (a) S_20 FP32 unitarity drift across T=64..16,384; (b) Live CE-gated homotopy gamma_k(t) -> 1.0."""
    dc = ext["summary"]["s20_ultralong_stress"]["drift_curve"]
    hom = ext["summary"]["homotopy_trajectory_telemetry"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.6, 4.4))

    # Panel (a): S_20 unitarity drift vs horizon T (log-log)
    def _extract_dc(mode_key: str):
        pts = sorted(
            [(int(tk[1:]), d["mean_drift"], d["std_drift"], d["max_drift"]) for tk, d in dc[mode_key].items()],
            key=lambda z: z[0],
        )
        return (
            np.array([p[0] for p in pts], dtype=float),
            np.array([p[1] for p in pts], dtype=float),
            np.array([p[2] for p in pts], dtype=float),
            np.array([p[3] for p in pts], dtype=float),
        )

    ts_r, mn_r, sd_r, mx_r = _extract_dc("retracted")
    ts_u, mn_u, sd_u, mx_u = _extract_dc("unretracted")

    ax1.plot(ts_u, mn_u, color=C_ORANGE, marker="s", linestyle="--", linewidth=2.2, markersize=6.5,
             label="Unretracted FP32 Padé [3/3] ($S_{20}$)")
    ax1.fill_between(ts_u, np.maximum(1e-7, mn_u - sd_u), mn_u + sd_u, color=C_ORANGE, alpha=0.15)
    ax1.plot(ts_r, mn_r, color=C_BLUE, marker="o", linestyle="-", linewidth=2.4, markersize=6.5,
             label="Halley–Polar Retracted ($C=128$, $S_{20}$)")
    ax1.fill_between(ts_r, np.maximum(1e-7, mn_r - sd_r), mn_r + sd_r, color=C_BLUE, alpha=0.15)

    ax1.axhline(1e-4, color="#AA0000", linestyle=":", linewidth=1.3, label=r"$10^{-4}$ Unitarity Gate")
    ratio_16k = float(mn_u[-1] / max(1e-12, mn_r[-1]))
    ax1.annotate(
        f"{ratio_16k:.0f}x drift suppression\nat T=16,384",
        xy=(ts_r[-1], mn_r[-1] * 1.15), xytext=(4500, 1.55e-4), ha="center",
        fontsize=7.9, fontweight="bold", color="#003599",
        arrowprops=dict(arrowstyle="->", color=C_BLUE, lw=1.2, connectionstyle="arc3,rad=-0.16"),
        bbox=dict(boxstyle="round,pad=0.25", facecolor="#EEF4FF", edgecolor=C_BLUE, alpha=0.95),
    )

    ax1.set_xscale("log")
    ax1.set_yscale("log")
    ax1.set_xticks(ts_r)
    ax1.set_xticklabels([f"{int(t) // 1000}k" if t >= 1000 else str(int(t)) for t in ts_r], fontsize=8.4)
    ax1.set_xlabel(r"Evaluation Horizon $T$ on $S_{20}$ (log scale)")
    ax1.set_ylabel(r"Max Unitarity Drift $\|P^\dagger P - I_{20}\|_F$")
    ax1.set_title(r"(a) $S_{20}$ Unitarity Drift ($T=64 \to 16{,}384$, 3 Seeds)")
    ax1.legend(loc="upper left", fontsize=7.9)

    # Panel (b): Live Homotopy schedule gamma_k(t) -> 1.0 & CE collapse on S_5 sparse m=8
    c_hom = hom["unified_cpqch_homotopy"]["curve"]
    c_noh = hom["ablation_cpqch_no_homotopy"]["curve"]

    st_h = np.array([p["step"] for p in c_hom], dtype=float)
    gm_h = np.array([p["gamma_max_mean"] for p in c_hom], dtype=float)
    gs_h = np.array([p["gamma_max_std"] for p in c_hom], dtype=float)
    ce_h = np.array([p["ce_mean"] for p in c_hom], dtype=float)
    ces_h = np.array([p["ce_std"] for p in c_hom], dtype=float)

    st_n = np.array([p["step"] for p in c_noh], dtype=float)
    ce_n = np.array([p["ce_mean"] for p in c_noh], dtype=float)
    ces_n = np.array([p["ce_std"] for p in c_noh], dtype=float)

    l1, = ax2.plot(st_h, ce_h, color=C_BLUE, linewidth=2.3, label=r"Homotopy: $\mathcal{L}_{\mathrm{CE}}$")
    ax2.fill_between(st_h, np.maximum(0.0, ce_h - ces_h), ce_h + ces_h, color=C_BLUE, alpha=0.14)
    l2, = ax2.plot(st_n, ce_n, color=C_ORANGE, linestyle="--", linewidth=2.2,
                   label=r"No-Homotopy: $\mathcal{L}_{\mathrm{CE}}$")
    ax2.fill_between(st_n, np.maximum(0.0, ce_n - ces_n), ce_n + ces_n, color=C_ORANGE, alpha=0.14)

    ax2.set_xlabel(r"Training Step $t$ ($S_5$ Sparse Stride $m=8$)")
    ax2.set_ylabel(r"Joint Cross-Entropy $\mathcal{L}_{\mathrm{CE}}$ (nats)", color=C_DARK)
    ax2.set_ylim(-0.2, 5.4)

    ax2_r = ax2.twinx()
    ax2_r.spines["top"].set_visible(False)
    l3, = ax2_r.plot(st_h, gm_h, color=C_TEAL, linestyle="-.", linewidth=2.3,
                     label=r"$\max_k \gamma_k(t) \to 1.0$")
    ax2_r.fill_between(st_h, np.maximum(0.0, gm_h - gs_h), np.minimum(1.02, gm_h + gs_h),
                       color=C_TEAL, alpha=0.14)
    ax2_r.axhline(1.0, color=C_TEAL, linestyle=":", linewidth=1.1, alpha=0.7)
    ax2_r.set_ylabel(r"Homotopy Weight $\gamma_k(t) = e^{-1.5\,\mathrm{CE}_k^{\mathrm{ema}}}$", color="#00664B")
    ax2_r.tick_params(axis="y", labelcolor="#00664B")
    ax2_r.set_ylim(-0.04, 1.12)

    lines = [l1, l2, l3]
    ax2.legend(lines, [l.get_label() for l in lines], loc="center right",
               bbox_to_anchor=(0.99, 0.44), fontsize=7.6)
    ax2.set_title(r"(b) CE-Gated Linear-to-Born Homotopy ($S_5$ Sparse $m=8$)")

    fig.tight_layout()
    return _save_fig(fig, out_dir, "fig4_drift_and_homotopy_trajectory")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Generate Paper-2 high-res PDF/PNG figures.")
    ap.add_argument("--breakthroughs", default=str(REPO / "results" / "paper2_breakthrough_results.json"))
    ap.add_argument("--extended", default=str(REPO / "results" / "paper2_program_and_s20_results.json"))
    ap.add_argument("--out-dir", default=str(REPO / "paper2" / "figures"))
    args = ap.parse_args(argv)

    b12 = json.loads(Path(args.breakthroughs).read_text(encoding="utf-8"))
    ext = json.loads(Path(args.extended).read_text(encoding="utf-8"))

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    _configure_style()

    written: list[str] = []
    written.extend(plot_fig1_factorial_scaling_s20(b12, ext, out_dir))
    written.extend(plot_fig2_unified_homotopy_ablation(b12, out_dir))
    written.extend(plot_fig3_program_state_execution(ext, out_dir))
    written.extend(plot_fig4_drift_and_homotopy_trajectory(ext, out_dir))

    print(f"[generate_paper2_figures] Wrote {len(written)} files to {out_dir}:", flush=True)
    for w in written:
        print(f"  - {w}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
