"""Generate publication-quality NeurIPS/ICML figures (PDF + PNG) and Markdown/LaTeX tables.

Reads ``results/literature_benchmark_results.json`` (and optionally ``results/kill_test_v5_results.json``)
and writes into ``results/figures/``:
  1. ``fig1_length_extrapolation.{pdf,png}`` — A_5, S_5, S_6 log-T length-extrapolation curves (mean +/- std)
  2. ``fig2_coxeter_poincare_obstruction.{pdf,png}`` — Coxeter S_5 length sweep vs exact Poincare theory
  3. ``fig3_component_ablations.{pdf,png}`` — S_5 & S_6 systematic component ablation bars + drift
  4. ``fig4_formal_languages.{pdf,png}`` — Parity, Mod-5, & Dyck-2 OOD depth-5 sanity comparison
  5. ``tables_paper.md`` & ``tables_paper.tex`` — ready-to-paste Markdown & LaTeX booktabs tables

Zero ``.clamp()`` / ``.clip()`` anywhere. Headless matplotlib (Agg backend).
"""

from __future__ import annotations

import argparse
import json
import math
import shutil
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO = Path(__file__).resolve().parents[1]

MODEL_META = {
    "cpqch_mgh":          ("CPQCH-MGH (Ours)",       "#0B5FFF", "o",  "-",  2.4, 9),
    "spinor_so5":         ("Spinor-SO(5) (Ours)",    "#009E73", "s",  "-",  2.1, 8),
    "lyap_scan":          ("Lyap-Scan (Ours)",       "#6A3D9A", "D",  "-",  2.1, 8),
    "deltaproduct_nh8":   ("DeltaProduct (n_h=8)",   "#D55E00", "^",  "--", 1.7, 6),
    "deltaproduct_nh4":   ("DeltaProduct (n_h=4)",   "#E69F00", "v",  "--", 1.7, 6),
    "deltaproduct_nh2":   ("DeltaProduct (n_h=2)",   "#CC79A7", "<",  "-.", 1.5, 5),
    "deltaproduct_nh1":   ("DeltaProduct (n_h=1)",   "#8C564B", ">",  ":",  1.5, 5),
    "gated_deltanet":     ("Gated DeltaNet",         "#56B4E9", "P",  "-.", 1.5, 5),
    "mamba_diag_ssm":     ("Mamba Diag SSM",         "#7F7F7F", "X",  ":",  1.5, 5),
    "causal_transformer": ("Causal Transformer",     "#222222", "d",  ":",  1.5, 5),
}

ABLATION_LABELS = {
    "full_cpqch_mgh":     "Full CPQCH-MGH",
    "minus_diverse_init": "− diverse_init",
    "minus_per_head_CE":  "− per_head_CE",
    "minus_L_MGH":        "− L_MGH",
    "minus_Halley_polar": "− Halley_polar\n(no retraction)",
}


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
        "legend.framealpha": 0.92,
        "legend.edgecolor": "#CCCCCC",
        "figure.dpi": 150,
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
    })


def _horizon_int(hz: str) -> int:
    return int(hz[1:]) if hz.startswith("T") and hz[1:].isdigit() else 0


def _fmt_ms(stats: dict | None, latex: bool = False) -> str:
    if not stats or stats.get("mean") is None:
        return "—"
    m = float(stats["mean"])
    s = float(stats.get("std", 0.0))
    n = int(stats.get("n", 1))
    if n <= 1:
        return f"{m:.1f}"
    return f"${m:.1f} \\pm {s:.1f}$" if latex else f"{m:.1f} ± {s:.1f}"


def _fmt_params(p: int | None) -> str:
    if p is None:
        return "—"
    if p >= 1000:
        return f"{p / 1000.0:.1f}K"
    return str(p)


def _save_fig(fig: plt.Figure, out_dir: Path, stem: str) -> list[str]:
    paths = []
    for ext in ("pdf", "png"):
        p = out_dir / f"{stem}.{ext}"
        fig.savefig(p)
        paths.append(str(p))
    plt.close(fig)
    return paths


def plot_fig1_length_extrapolation(data: dict, out_dir: Path) -> list[str]:
    """3-panel log-T length extrapolation figure for A_5, S_5 (+ 0-ULP int64), and S_6."""
    summary = data.get("summary", {})
    panels = [
        ("a5_extrapolation", None, r"$A_5$ (60 states, Simple Non-Solvable)", 100.0 / 60.0),
        ("s5_extrapolation", "s5_crystal_int64", r"$S_5$ (120 states, Canonical Benchmark)", 100.0 / 60.0),
        ("s6_scaling", "s6_crystal_int64", r"$S_6$ (720 states, Rank-5 Scaling)", 100.0 / 360.0),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.1), sharey=True)
    handles_map: dict[str, object] = {}

    for ax, (sec_key, crys_key, title, chance_pct) in zip(axes, panels):
        sec = summary.get(sec_key, {})
        all_hz = sorted(
            {hz for mdict in sec.values() for hz in mdict.keys() if hz.startswith("T") and hz[1:].isdigit()},
            key=_horizon_int,
        )
        if not all_hz:
            ax.set_title(title)
            ax.text(0.5, 0.5, "No data", ha="center", va="center", transform=ax.transAxes)
            continue
        xs_all = [_horizon_int(h) for h in all_hz]
        for mname, (label, color, marker, ls, lw, zorder) in MODEL_META.items():
            if mname not in sec:
                continue
            mdict = sec[mname]
            xs, ys, es = [], [], []
            for hz in all_hz:
                st = (mdict.get(hz) or {}).get("acc")
                if st and st.get("mean") is not None:
                    xs.append(_horizon_int(hz))
                    ys.append(float(st["mean"]))
                    es.append(float(st.get("std", 0.0)))
            if not xs:
                continue
            xs_a, ys_a, es_a = np.array(xs, dtype=float), np.array(ys, dtype=float), np.array(es, dtype=float)
            line, = ax.plot(xs_a, ys_a, label=label, color=color, marker=marker,
                            linestyle=ls, linewidth=lw, markersize=5.5, zorder=zorder)
            if float(np.max(es_a)) > 0.0:
                lo = np.maximum(0.0, ys_a - es_a)
                hi = np.minimum(102.0, ys_a + es_a)
                ax.fill_between(xs_a, lo, hi, color=color, alpha=0.14, zorder=zorder - 1)
            handles_map.setdefault(label, line)

        # Plot crystallized 0-ULP int64 marker if available
        if crys_key and summary.get(crys_key, {}).get("cpqch_mgh"):
            c_dict = summary[crys_key]["cpqch_mgh"]
            for hz, st in sorted(c_dict.items(), key=lambda kv: _horizon_int(kv[0])):
                if st and st.get("mean") is not None:
                    tx = _horizon_int(hz)
                    ty = float(st["mean"])
                    sc = ax.scatter([tx], [ty], marker="*", s=135, color="#0B5FFF", edgecolors="#002266",
                                    linewidths=0.8, zorder=12, label="CPQCH-MGH (0-ULP int64)")
                    handles_map.setdefault("CPQCH-MGH (0-ULP int64)", sc)
                    if tx not in xs_all:
                        xs_all.append(tx)

        ax.axhline(chance_pct, color="#AA0000", linestyle=":", linewidth=1.1, alpha=0.75, zorder=2)
        ax.text(max(xs_all), chance_pct + 4.5, f"Abelian ceiling ({chance_pct:.2f}%)",
                ha="right", fontsize=7.8, color="#880000", alpha=0.90,
                bbox=dict(boxstyle="round,pad=0.18", facecolor="white", edgecolor="none", alpha=0.78))
        ax.set_xscale("log")
        xs_ticks = sorted(set(xs_all))
        ax.set_xticks(xs_ticks)
        ax.set_xticklabels([f"{t // 1000}k" if t >= 1000 else str(t) for t in xs_ticks], fontsize=8.5)
        ax.set_ylim(-3.0, 106.0)
        ax.set_xlabel("Evaluation Horizon $T$ (log scale)")
        ax.set_title(title)

    axes[0].set_ylabel("State-Tracking Accuracy (%)")
    fig.legend(
        list(handles_map.values()), list(handles_map.keys()),
        loc="upper center", bbox_to_anchor=(0.5, 1.13), ncol=4, fontsize=8.5,
    )
    fig.tight_layout()
    return _save_fig(fig, out_dir, "fig1_length_extrapolation")


def plot_fig2_coxeter_poincare(data: dict, out_dir: Path) -> list[str]:
    """Coxeter S_5 length sweep vs exact theoretical Poincare polynomial curve."""
    theory = data.get("coxeter_poincare_theory", {})
    summary = data.get("summary", {}).get("coxeter_sweep", {})

    fig, ax = plt.subplots(figsize=(6.8, 4.2))
    full_curve = theory.get("full_curve", [])
    if full_curve:
        ls_th = [pt["L"] for pt in full_curve]
        cov_th = [pt["coverage_pct"] for pt in full_curve]
        t64_th = [pt.get("exact_T64_in_ball_pct") for pt in full_curve]
        ax.plot(ls_th, cov_th, color="#111111", linestyle="-", linewidth=1.9,
                label=r"Exact Poincaré Ball $|B_L|/120$ (stationary ceiling)", zorder=4)
        if all(v is not None for v in t64_th):
            ax.plot(ls_th, t64_th, color="#666666", linestyle="--", linewidth=1.3,
                    label=r"Exact $T=64$ Markov In-Ball Mass", zorder=3)

    ax.axvline(6.0, color="#7A1FA2", linestyle=":", linewidth=1.4, alpha=0.85)
    ax.annotate(
        r"Braid relator $(s_i s_{i+1})^3 = e$" + "\nfirst observable ($L=6$)",
        xy=(6.0, 56.0), xytext=(1.1, 78.0),
        fontsize=8.0, color="#5A1580",
        arrowprops=dict(arrowstyle="->", color="#7A1FA2", lw=1.1, connectionstyle="arc3,rad=0.12"),
        bbox=dict(boxstyle="round,pad=0.25", facecolor="white", edgecolor="#D8B4E2", alpha=0.92),
        zorder=8,
    )

    # Plot empirical curves
    plot_specs = [
        ("cpqch_mgh", "T64",  "CPQCH-MGH (Ours, T=64)",         "#0B5FFF", "o", "-",  2.3),
        ("cpqch_mgh", "T512", "CPQCH-MGH (Ours, T=512)",        "#009E73", "s", "-.", 1.9),
        ("deltaproduct_nh4", "T64",  "DeltaProduct n_h=4 (T=64)",  "#E69F00", "^", "--", 1.9),
        ("deltaproduct_nh4", "T512", "DeltaProduct n_h=4 (T=512)", "#D55E00", "v", ":",  1.8),
    ]
    for mname, hz, lbl, col, mk, ls, lw in plot_specs:
        mdict = summary.get(mname, {})
        pts = []
        for k, v in mdict.items():
            st = v.get(hz)
            if st and st.get("mean") is not None:
                pts.append((int(v["L"]), float(st["mean"]), float(st.get("std", 0.0))))
        if not pts:
            continue
        pts.sort(key=lambda t: t[0])
        xs = np.array([p[0] for p in pts], dtype=float)
        ys = np.array([p[1] for p in pts], dtype=float)
        es = np.array([p[2] for p in pts], dtype=float)
        ax.errorbar(xs, ys, yerr=es, label=lbl, color=col, marker=mk, linestyle=ls,
                    linewidth=lw, markersize=6.0, capsize=3.5, zorder=7)

    # Annotate key exact Poincare fractions cleanly away from empirical markers
    by_L = theory.get("by_L", {})
    for L_str, dx, dy in [("4", -0.35, -10.0), ("6", 0.30, -9.5), ("8", 0.25, -8.5), ("12", -0.65, 3.0)]:
        if L_str in by_L:
            info = by_L[L_str]
            ax.annotate(f"{info['ball_size']}/120",
                        xy=(info["L"], info["coverage_pct"]),
                        xytext=(info["L"] + dx, info["coverage_pct"] + dy),
                        fontsize=7.8, color="#222222", fontweight="bold")

    ax.set_xlabel(r"Coxeter Training Length $L_{\mathrm{train}}$")
    ax.set_ylabel(r"$S_5$ State-Tracking Accuracy (%)")
    ax.set_title(r"Coxeter $S_5$ Length-Sweep vs. Exact Poincaré Polynomial Obstruction")
    ax.set_xlim(0.5, 16.8)
    ax.set_ylim(-3.0, 110.0)
    ax.legend(loc="center right", bbox_to_anchor=(0.99, 0.38), fontsize=7.9)
    fig.tight_layout()
    return _save_fig(fig, out_dir, "fig2_coxeter_poincare_obstruction")


def plot_fig3_ablations(data: dict, out_dir: Path, coxeter_ablation: dict | None = None) -> list[str]:
    """Systematic component ablation bar chart on S_5, S_6, and optional Coxeter L=16 / S_6 long."""
    ab_sum = data.get("summary", {}).get("ablations", {})
    panels: list[tuple[dict, str]] = [
        (ab_sum.get("s5", {}), r"$S_5$ Component Ablation"),
        (ab_sum.get("s6", {}), r"$S_6$ Component Ablation"),
    ]
    if coxeter_ablation and isinstance(coxeter_ablation.get("summary"), dict):
        csum = coxeter_ablation["summary"]
        if csum.get("coxeter_s5_L16"):
            panels.append((csum["coxeter_s5_L16"], r"Coxeter $S_5$ ($L=16$) Ablation"))
        if csum.get("s6_long"):
            panels.append((csum["s6_long"], r"$S_6$ Long-Horizon Ablation"))

    n_panels = len(panels)
    if n_panels <= 2:
        fig, axes_arr = plt.subplots(1, n_panels, figsize=(11.2, 4.2), sharey=True)
        axes = list(np.atleast_1d(axes_arr))
    elif n_panels == 3:
        fig, axes_arr = plt.subplots(1, 3, figsize=(15.0, 4.2), sharey=True)
        axes = list(np.atleast_1d(axes_arr))
    else:
        fig, axes_arr = plt.subplots(2, 2, figsize=(11.8, 7.6), sharey=True)
        axes = list(axes_arr.ravel())

    order = ["full_cpqch_mgh", "minus_diverse_init", "minus_per_head_CE", "minus_L_MGH", "minus_Halley_polar"]
    colors = ["#0B5FFF", "#56B4E9", "#009E73", "#E69F00", "#D55E00"]

    for idx_p, (ax, (tdict, title_pref)) in enumerate(zip(axes, panels)):
        all_hz = sorted(
            {hz for vd in tdict.values() for hz in vd.keys() if hz.startswith("T") and hz[1:].isdigit()},
            key=_horizon_int,
        )
        hz_long = all_hz[-1] if all_hz else None
        if not hz_long:
            ax.set_title(title_pref)
            ax.text(0.5, 0.5, "No data", ha="center", va="center", transform=ax.transAxes)
            continue
        labels, means, stds, bar_cols, drifts = [], [], [], [], []
        for var, col in zip(order, colors):
            if var not in tdict:
                continue
            st = (tdict[var].get(hz_long) or {}).get("acc")
            if not st or st.get("mean") is None:
                continue
            labels.append(ABLATION_LABELS.get(var, var))
            means.append(float(st["mean"]))
            stds.append(float(st.get("std", 0.0)))
            bar_cols.append(col)
            drifts.append(tdict[var].get("max_unitary_drift_long"))

        x = np.arange(len(labels))
        lo_err = [min(s, m) for m, s in zip(means, stds)]
        hi_err = [min(s, max(0.0, 100.0 - m)) for m, s in zip(means, stds)]
        bars = ax.bar(x, means, yerr=[lo_err, hi_err], color=bar_cols, alpha=0.90, capsize=4.0,
                      edgecolor="#222222", linewidth=0.7, width=0.62)
        for bar, m, hi, dr in zip(bars, means, hi_err, drifts):
            dr_txt = f"\ndrift {dr:.1e}" if (dr is not None and math.isfinite(dr)) else ""
            y_txt = min(102.0, m + hi + 1.8)
            ax.text(bar.get_x() + bar.get_width() / 2.0, y_txt, f"{m:.1f}%{dr_txt}",
                    ha="center", va="bottom", fontsize=7.6, fontweight="bold")

        ax.set_xticks(x)
        ax.set_xticklabels(labels, fontsize=8.3)
        ax.set_ylim(0.0, 118.0)
        ax.set_title(f"{title_pref} ({hz_long})")
        if n_panels == 4 and idx_p in (0, 2):
            ax.set_ylabel("Long-Horizon Accuracy (%)")

    if n_panels <= 3:
        axes[0].set_ylabel("Long-Horizon Accuracy (%)")
    fig.tight_layout()
    return _save_fig(fig, out_dir, "fig3_component_ablations")


def plot_fig4_formal_languages(data: dict, out_dir: Path) -> list[str]:
    """Formal Language Sanity Suite: Parity (T512), Mod-5 (T512), Dyck-2 (OOD d=5)."""
    fl = data.get("summary", {}).get("formal_languages", {})
    panels = [
        ("parity", "T512", "T64", r"Parity ($\mathbb{Z}_2$, $T=16 \to 512$)"),
        ("mod5",   "T512", "T64", r"Mod-5 ($\mathbb{Z}_5$, $T=16 \to 512$)"),
        ("dyck2",  "ood_d5", "id_d4", r"Dyck-2 (OOD Depth-5)"),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.0), sharey=True)
    for ax, (tkey, split_pref, split_fb, title) in zip(axes, panels):
        tdict = fl.get(tkey, {})
        names, means, stds, cols = [], [], [], []
        for mname, (lbl, col, *_) in MODEL_META.items():
            if mname not in tdict:
                continue
            md = tdict[mname]
            st = md.get(split_pref) or md.get(split_fb)
            if not st or st.get("mean") is None:
                continue
            names.append(lbl.replace(" (Ours)", "*"))
            means.append(float(st["mean"]))
            stds.append(float(st.get("std", 0.0)))
            cols.append(col)
        if not names:
            ax.set_title(title)
            continue
        x = np.arange(len(names))
        ax.bar(x, means, yerr=stds, color=cols, alpha=0.90, capsize=3.0, edgecolor="#222222", linewidth=0.6)
        ax.set_xticks(x)
        ax.set_xticklabels(names, rotation=38, ha="right", fontsize=7.6)
        ax.set_ylim(0.0, 108.0)
        ax.set_title(title)
    axes[0].set_ylabel("Accuracy (%)")
    fig.tight_layout()
    return _save_fig(fig, out_dir, "fig4_formal_languages")


def write_tables(data: dict, kill_test: dict | None, out_dir: Path,
                 coxeter_ablation: dict | None = None) -> list[str]:
    """Generate publication-ready Markdown and LaTeX (booktabs) tables."""
    summary = data.get("summary", {})
    md_lines: list[str] = [
        "# Track E Literature Benchmark & Ablation Summary Tables",
        "",
        f"- Mode: `{data.get('meta', {}).get('mode')}` | Device: `{data.get('meta', {}).get('device')}` "
        f"| GPU: `{data.get('meta', {}).get('gpu')}` | Elapsed: `{data.get('elapsed_sec')}s`",
        "",
    ]
    tex_lines: list[str] = [
        "% Auto-generated by scripts/generate_paper_figures.py",
        "% Requires \\usepackage{booktabs}",
        "",
    ]

    # Table 1: Canonical Group Extrapolation (A_5, S_5, S_6)
    s5_hzs = sorted(
        {h for d in summary.get("s5_extrapolation", {}).values() for h in d if h.startswith("T") and h[1:].isdigit()},
        key=_horizon_int,
    )
    a5_hzs = sorted(
        {h for d in summary.get("a5_extrapolation", {}).values() for h in d if h.startswith("T") and h[1:].isdigit()},
        key=_horizon_int,
    )
    s6_hzs = sorted(
        {h for d in summary.get("s6_scaling", {}).values() for h in d if h.startswith("T") and h[1:].isdigit()},
        key=_horizon_int,
    )
    a5_long = a5_hzs[-1] if a5_hzs else "T16384"
    s5_long = s5_hzs[-1] if s5_hzs else "T16384"
    s6_long = s6_hzs[-1] if s6_hzs else "T4096"

    md_lines += [
        "## Table 1: Canonical Non-Solvable State-Tracking Extrapolation ($A_5, S_5, S_6$)",
        "",
        f"| Model | $A_5$ Params | $A_5$ ({a5_long}) | $S_5$ Params | $S_5$ ({s5_long}) | $S_6$ Params | $S_6$ ({s6_long}) |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    tex_lines += [
        "\\begin{table}[t]",
        "\\centering",
        "\\caption{Canonical non-solvable group state-tracking extrapolation (mean $\\pm$ std across seeds).}",
        "\\label{tab:lit_groups}",
        "\\begin{tabular}{lrrrrrr}",
        "\\toprule",
        f"Model & $A_5$ Params & $A_5$ ({a5_long}) & $S_5$ Params & $S_5$ ({s5_long}) & $S_6$ Params & $S_6$ ({s6_long}) \\\\",
        "\\midrule",
    ]
    for mname in MODEL_META:
        if mname == "lyap_scan":
            continue
        lbl = MODEL_META[mname][0]
        a5_d = summary.get("a5_extrapolation", {}).get(mname, {})
        s5_d = summary.get("s5_extrapolation", {}).get(mname, {})
        s6_d = summary.get("s6_scaling", {}).get(mname, {})
        if not (a5_d or s5_d or s6_d):
            continue
        a5_v_md = _fmt_ms((a5_d.get(a5_long) or {}).get("acc"), False)
        s5_v_md = _fmt_ms((s5_d.get(s5_long) or {}).get("acc"), False)
        s6_v_md = _fmt_ms((s6_d.get(s6_long) or {}).get("acc"), False)
        a5_v_tx = _fmt_ms((a5_d.get(a5_long) or {}).get("acc"), True)
        s5_v_tx = _fmt_ms((s5_d.get(s5_long) or {}).get("acc"), True)
        s6_v_tx = _fmt_ms((s6_d.get(s6_long) or {}).get("acc"), True)
        md_lines.append(
            f"| {lbl} | {_fmt_params(a5_d.get('params'))} | {a5_v_md} | "
            f"{_fmt_params(s5_d.get('params'))} | {s5_v_md} | {_fmt_params(s6_d.get('params'))} | {s6_v_md} |"
        )
        tex_lbl = lbl.replace("_", "\\_")
        tex_lines.append(
            f"{tex_lbl} & {_fmt_params(a5_d.get('params'))} & {a5_v_tx} & "
            f"{_fmt_params(s5_d.get('params'))} & {s5_v_tx} & {_fmt_params(s6_d.get('params'))} & {s6_v_tx} \\\\"
        )
    # Append 0-ULP int64 crystal row if present
    c_s5 = summary.get("s5_crystal_int64", {}).get("cpqch_mgh", {})
    c_s6 = summary.get("s6_crystal_int64", {}).get("cpqch_mgh", {})
    if c_s5 or c_s6:
        c5_k = next(iter(c_s5.keys()), None)
        c6_k = next(iter(c_s6.keys()), None)
        c5_str = f"{_fmt_ms(c_s5.get(c5_k), False)} ({c5_k})" if c5_k else "—"
        c6_str = f"{_fmt_ms(c_s6.get(c6_k), False)} ({c6_k})" if c6_k else "—"
        md_lines.append(f"| CPQCH-MGH (0-ULP int64 crystal) | — | — | — | {c5_str} | — | {c6_str} |")
        c5_tx = f"{_fmt_ms(c_s5.get(c5_k), True)} ({c5_k})" if c5_k else "---"
        c6_tx = f"{_fmt_ms(c_s6.get(c6_k), True)} ({c6_k})" if c6_k else "---"
        tex_lines.append(f"CPQCH-MGH (0-ULP int64) & --- & --- & --- & {c5_tx} & --- & {c6_tx} \\\\")
    tex_lines += ["\\bottomrule", "\\end{tabular}", "\\end{table}", ""]

    # Table 2: Coxeter S_5 Length-Sweep vs Exact Poincare Theory
    cox = summary.get("coxeter_sweep", {})
    by_L = data.get("coxeter_poincare_theory", {}).get("by_L", {})
    md_lines += [
        "",
        "## Table 2: Coxeter $S_5$ Length-Sweep vs. Exact Poincaré Coverage",
        "",
        "| $L_{\\mathrm{train}}$ | Exact $|B_L|/120$ | Exact $T=64$ In-Ball | CPQCH-MGH ($T=64$) | CPQCH-MGH ($T=512$) | DeltaProduct $n_h=4$ ($T=64$) |",
        "|---:|---:|---:|---:|---:|---:|",
    ]
    tex_lines += [
        "\\begin{table}[t]",
        "\\centering",
        "\\caption{Coxeter $S_5$ length-sweep accuracy vs. exact Poincaré polynomial ball coverage.}",
        "\\label{tab:coxeter_poincare}",
        "\\begin{tabular}{rrrrrr}",
        "\\toprule",
        "$L_{\\mathrm{train}}$ & $|B_L|/120$ & $T=64$ In-Ball & CPQCH-MGH ($T=64$) & CPQCH-MGH ($T=512$) & DeltaProduct $n_h=4$ ($T=64$) \\\\",
        "\\midrule",
    ]
    for L_str in sorted(by_L.keys(), key=int):
        info = by_L[L_str]
        lk = f"L{L_str}"
        cpq_l = cox.get("cpqch_mgh", {}).get(lk, {})
        dp4_l = cox.get("deltaproduct_nh4", {}).get(lk, {})
        md_lines.append(
            f"| {L_str} | {info['ball_size']}/120 ({info['coverage_pct']:.2f}%) | {info.get('exact_T64_in_ball_pct', 0):.2f}% | "
            f"{_fmt_ms(cpq_l.get('T64'), False)} | {_fmt_ms(cpq_l.get('T512'), False)} | {_fmt_ms(dp4_l.get('T64'), False)} |"
        )
        tex_lines.append(
            f"{L_str} & {info['ball_size']}/120 ({info['coverage_pct']:.2f}\\%) & {info.get('exact_T64_in_ball_pct', 0):.2f}\\% & "
            f"{_fmt_ms(cpq_l.get('T64'), True)} & {_fmt_ms(cpq_l.get('T512'), True)} & {_fmt_ms(dp4_l.get('T64'), True)} \\\\"
        )
    tex_lines += ["\\bottomrule", "\\end{tabular}", "\\end{table}", ""]

    # Table 3: Systematic Component Ablation on S_5, S_6, and optional Coxeter L=16 / S_6 long
    ab = summary.get("ablations", {})
    csum = (coxeter_ablation or {}).get("summary") or {}
    cox_ab = csum.get("coxeter_s5_L16") or {}
    s6l_ab = csum.get("s6_long") or {}
    cox_hzs = sorted(
        {h for d in cox_ab.values() for h in d if h.startswith("T") and h[1:].isdigit()},
        key=_horizon_int,
    )
    s6l_hzs = sorted(
        {h for d in s6l_ab.values() for h in d if h.startswith("T") and h[1:].isdigit()},
        key=_horizon_int,
    )
    cox_long = cox_hzs[-1] if cox_hzs else "T4096"
    s6l_long = s6l_hzs[-1] if s6l_hzs else "T16384"

    md_lines += [
        "",
        "## Table 3: Systematic Component Ablation ($S_5$ & $S_6$)",
        "",
        f"| Variant | $S_5$ ({s5_long}) | $S_5$ Max Drift | $S_6$ ({s6_long}) | $S_6$ Max Drift |",
        "|---|---:|---:|---:|---:|",
    ]
    tex_lines += [
        "\\begin{table}[t]",
        "\\centering",
        "\\caption{Component ablation of CPQCH-MGH on $S_5$ and $S_6$ (mean $\\pm$ std across 3 seeds).}",
        "\\label{tab:ablations}",
        "\\begin{tabular}{lrrrr}",
        "\\toprule",
        f"Variant & $S_5$ ({s5_long}) & $S_5$ Drift & $S_6$ ({s6_long}) & $S_6$ Drift \\\\",
        "\\midrule",
    ]
    for var, lbl in ABLATION_LABELS.items():
        s5v = ab.get("s5", {}).get(var, {})
        s6v = ab.get("s6", {}).get(var, {})
        if not (s5v or s6v):
            continue
        dr5 = s5v.get("max_unitary_drift_long")
        dr6 = s6v.get("max_unitary_drift_long")
        dr5_s = f"{dr5:.2e}" if (dr5 is not None and math.isfinite(dr5)) else "—"
        dr6_s = f"{dr6:.2e}" if (dr6 is not None and math.isfinite(dr6)) else "—"
        clean_lbl = lbl.replace("\n", " ")
        md_lines.append(
            f"| {clean_lbl} | {_fmt_ms((s5v.get(s5_long) or {}).get('acc'), False)} | {dr5_s} | "
            f"{_fmt_ms((s6v.get(s6_long) or {}).get('acc'), False)} | {dr6_s} |"
        )
        tx_lbl = clean_lbl.replace("_", "\\_").replace("−", "$-$")
        tex_lines.append(
            f"{tx_lbl} & {_fmt_ms((s5v.get(s5_long) or {}).get('acc'), True)} & {dr5_s} & "
            f"{_fmt_ms((s6v.get(s6_long) or {}).get('acc'), True)} & {dr6_s} \\\\"
        )
    tex_lines += ["\\bottomrule", "\\end{tabular}", "\\end{table}", ""]

    if cox_ab or s6l_ab:
        md_lines += [
            "",
            f"### Table 3b: Extended Coxeter $S_5$ ($L=16$) & Long-$S_6$ ({s6l_long}) Component Ablation",
            "",
            f"| Variant | Coxeter $S_5$ ({cox_long}) | Coxeter Drift | $S_6$ ({s6l_long}) | $S_6$ Long Drift |",
            "|---|---:|---:|---:|---:|",
        ]
        tex_lines += [
            "\\begin{table}[t]",
            "\\centering",
            f"\\caption{{Extended component ablation on Coxeter $S_5$ ($L=16$, {cox_long}) and long-horizon $S_6$ ({s6l_long}).}}",
            "\\label{tab:ablations_coxeter}",
            "\\begin{tabular}{lrrrr}",
            "\\toprule",
            f"Variant & Coxeter $S_5$ ({cox_long}) & Coxeter Drift & $S_6$ ({s6l_long}) & $S_6$ Drift \\\\",
            "\\midrule",
        ]
        for var, lbl in ABLATION_LABELS.items():
            cv = cox_ab.get(var, {})
            sv = s6l_ab.get(var, {})
            if not (cv or sv):
                continue
            drc = cv.get("max_unitary_drift_long")
            drs = sv.get("max_unitary_drift_long")
            drc_s = f"{drc:.2e}" if (drc is not None and math.isfinite(drc)) else "—"
            drs_s = f"{drs:.2e}" if (drs is not None and math.isfinite(drs)) else "—"
            clean_lbl = lbl.replace("\n", " ")
            md_lines.append(
                f"| {clean_lbl} | {_fmt_ms((cv.get(cox_long) or {}).get('acc'), False)} | {drc_s} | "
                f"{_fmt_ms((sv.get(s6l_long) or {}).get('acc'), False)} | {drs_s} |"
            )
            tx_lbl = clean_lbl.replace("_", "\\_").replace("−", "$-$")
            tex_lines.append(
                f"{tx_lbl} & {_fmt_ms((cv.get(cox_long) or {}).get('acc'), True)} & {drc_s} & "
                f"{_fmt_ms((sv.get(s6l_long) or {}).get('acc'), True)} & {drs_s} \\\\"
            )
        tex_lines += ["\\bottomrule", "\\end{tabular}", "\\end{table}", ""]

    # Table 4: Formal Language Sanity Suite
    fl = summary.get("formal_languages", {})
    md_lines += [
        "",
        "## Table 4: Formal Language Sanity Suite (`Parity`, `Mod-5`, `Dyck-2`)",
        "",
        "| Model | Parity ($T=512$) | Mod-5 ($T=512$) | Dyck-2 (OOD d=5) |",
        "|---|---:|---:|---:|",
    ]
    tex_lines += [
        "\\begin{table}[t]",
        "\\centering",
        "\\caption{Formal language sanity suite: Parity ($T=16\\to 512$), Mod-5 ($T=16\\to 512$), and Dyck-2 OOD depth-5.}",
        "\\label{tab:formal_languages}",
        "\\begin{tabular}{lrrr}",
        "\\toprule",
        "Model & Parity ($T=512$) & Mod-5 ($T=512$) & Dyck-2 (OOD $d=5$) \\\\",
        "\\midrule",
    ]
    for mname, (lbl, *_) in MODEL_META.items():
        p_d = fl.get("parity", {}).get(mname, {})
        m_d = fl.get("mod5", {}).get(mname, {})
        d_d = fl.get("dyck2", {}).get(mname, {})
        if not (p_d or m_d or d_d):
            continue
        p_st = p_d.get("T512") or p_d.get("T64")
        m_st = m_d.get("T512") or m_d.get("T64")
        d_st = d_d.get("ood_d5") or d_d.get("id_d4")
        md_lines.append(f"| {lbl} | {_fmt_ms(p_st, False)} | {_fmt_ms(m_st, False)} | {_fmt_ms(d_st, False)} |")
        tx_lbl = lbl.replace("_", "\\_")
        tex_lines.append(
            f"{tx_lbl} & {_fmt_ms(p_st, True)} & {_fmt_ms(m_st, True)} & {_fmt_ms(d_st, True)} \\\\"
        )
    tex_lines += ["\\bottomrule", "\\end{tabular}", "\\end{table}", ""]

    # Optional Appendix from kill_test_v5_results.json if present
    if kill_test and isinstance(kill_test.get("summary"), dict):
        ks = kill_test["summary"]
        llm = (ks.get("sr_pha_and_na_ratti") or {}).get("frozen_llm_na_ratti") or {}
        if llm:
            llm_backend = llm.get("backend") or llm.get("model_name") or "unknown"
            md_lines += [
                "",
                "## Appendix: Retained Track E v5 Frozen-LLM & Sparse $m=8$ Gates",
                "",
                f"- v5 Verdict: `{kill_test.get('verdict', {}).get('verdict')}`",
                f"- Frozen LLM (`{llm_backend}`): horizons = `{llm.get('horizons')}`",
                f"- Learned-Holonomy `NA-RATTI` Surgery: `{llm.get('na_ratti_prose_surgery')}`",
                f"- Neutral-Prose Trigger Mass: `{(llm.get('neutral_prose_trigger_audit') or {}).get('max_neutral_trigger_mass')}`",
            ]

    md_path = out_dir / "tables_paper.md"
    tex_path = out_dir / "tables_paper.tex"
    md_path.write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    tex_path.write_text("\n".join(tex_lines) + "\n", encoding="utf-8")
    return [str(md_path), str(tex_path)]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Generate Track E paper figures and LaTeX/Markdown tables.")
    ap.add_argument("--input", default=str(REPO / "results" / "literature_benchmark_results.json"))
    ap.add_argument("--kill-test", default=str(REPO / "results" / "kill_test_v5_results.json"))
    ap.add_argument("--coxeter-ablation", default=None,
                    help="Optional path to coxeter_ablation_results.json (auto-loaded for non-smoke runs if present).")
    ap.add_argument("--out-dir", default=str(REPO / "results" / "figures"))
    ap.add_argument("--paper-fig-dir", default=None,
                    help="Optional directory to sync fig1..4.{pdf,png} into (auto-syncs paper/figures/ for default non-smoke runs).")
    args = ap.parse_args(argv)

    in_path = Path(args.input)
    if not in_path.exists():
        raise FileNotFoundError(f"Benchmark JSON not found: {in_path}")
    data = json.loads(in_path.read_text(encoding="utf-8"))
    is_smoke = (data.get("meta") or {}).get("mode") == "smoke"

    kt_path = Path(args.kill_test)
    kill_test = json.loads(kt_path.read_text(encoding="utf-8")) if kt_path.exists() else None

    coxeter_ablation = None
    if args.coxeter_ablation is not None:
        ca_path = Path(args.coxeter_ablation)
        if ca_path.exists():
            coxeter_ablation = json.loads(ca_path.read_text(encoding="utf-8"))
    elif not is_smoke:
        default_ca = REPO / "results" / "coxeter_ablation_results.json"
        if default_ca.exists():
            coxeter_ablation = json.loads(default_ca.read_text(encoding="utf-8"))

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    _configure_style()

    written: list[str] = []
    written.extend(plot_fig1_length_extrapolation(data, out_dir))
    written.extend(plot_fig2_coxeter_poincare(data, out_dir))
    written.extend(plot_fig3_ablations(data, out_dir, coxeter_ablation=coxeter_ablation))
    written.extend(plot_fig4_formal_languages(data, out_dir))
    written.extend(write_tables(data, kill_test, out_dir, coxeter_ablation=coxeter_ablation))

    # Automatically sync fig1..4.{pdf,png} into paper/figures/ for real (non-smoke) runs
    sync_target: Path | None = None
    if args.paper_fig_dir is not None:
        sync_target = Path(args.paper_fig_dir)
    elif (not is_smoke) and out_dir.resolve() == (REPO / "results" / "figures").resolve():
        sync_target = REPO / "paper" / "figures"

    if sync_target is not None:
        sync_target.mkdir(parents=True, exist_ok=True)
        for src_str in written:
            src = Path(src_str)
            if src.name.startswith("fig") and src.suffix in (".pdf", ".png"):
                dst = sync_target / src.name
                if src.resolve() != dst.resolve():
                    shutil.copy2(src, dst)
        print(f"[generate_paper_figures] Synced figures to {sync_target}", flush=True)

    print(f"[generate_paper_figures] Wrote {len(written)} files to {out_dir}:", flush=True)
    for w in written:
        print(f"  - {w}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
