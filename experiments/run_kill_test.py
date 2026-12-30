"""v5 Kill-Test: CPQCH-MGH x NA-RATTI (Projective Born-Fidelity Holonomy, 0-ULP Cayley Scan, S_6, & Frozen-LLM SR-PHA).

    CUDA_VISIBLE_DEVICES="" python experiments/run_kill_test.py --mode smoke --device cpu
    python experiments/run_kill_test.py --mode l4 --device cuda --out results/kill_test_v5_results.json

PRESERVES v1 ``results/kill_test_results.json``, v2 ``results/kill_test_v2_results.json``,
v3 ``results/kill_test_v3_results.json``, and v4 ``results/kill_test_v4_results.json`` untouched;
writes v5 outputs to ``results/kill_test_v5_results.json`` (or ``results/kill_test_smoke.json`` in smoke mode).

Strict Decisive Falsification Gates (ALL 6 required for ``verdict == "PASS"``; NEVER PASS if
``time_capped``, ``not complete``, or any audit/gate is skipped or incomplete):
  0. Audits (required, NOT capability gates): device-independent theorem audits, including the
     exact-generator ``NA-RATTI`` ``T=10,000`` algebraic excision identity audit
     (``audits.na_ratti_exact_generator_10k`` -- nothing learned, so never counted in Gate 5).
  1. S_5 512x & 3,125x Extrapolation: ``cpqch_mgh`` hits ``T=16,384 >= 99.5%`` CONTINUOUS FP32 with
     ``max_unitary_drift < 1e-4`` (Halley-Polar) AND, reported separately, crystallized ``int64``
     ``T=100,000 >= 99.9%`` (``0-ULP``). Both sub-gates are required; neither substitutes for the other.
  2. S_6 Scaling (720 states, b=5): ``cpqch_mgh`` hits CONTINUOUS ``T=4,096 >= 98.0%`` (drift ``< 1e-4``)
     while Cartan-Dieudonne rank-deficient ``deltaproduct_nh4`` stays ``< 30.0%``. All S_6 models get the
     identical step budget ``cfg["s6_steps"]``. The crystallized ``int64`` S_6 accuracy is reported
     separately and NEVER substitutes for the continuous number.
  3. Sparse m=8 & Phase Diagram: Critical ``spinor_so5_crit`` / ``cpqch_mgh_crit`` hits ``>= 98.0%``
     at stride ``m=8`` while Abelian/barren baselines stay ``<= 5.0%``, confirming both ``1/60``
     Abelian-parity saddle and ``1/120`` Haar barren plateau (plus fixed S2b ``m=8``).
  4. Coxeter Braid Relator (L=4 vs L=16): ``cpqch_mgh`` or ``spinor_so5`` hits ``L=16 -> T=64 >= 98.0%``
     vs ``L=4 <= 50.0%`` (matching the exact ``49/120 = 40.83%`` Poincare polynomial obstruction at ``L=4``,
     ``gap >= +50 pp``).
  5. Learned SR-PHA + NA-RATTI + Frozen-LLM Transfer (Audit Fix W3): learned ``SR-PHA`` KV tracker
     ``T=16,384 >= 98.0%`` AND frozen ``Qwen/Qwen2.5-0.5B`` learned clause sidecar on realistic prose
     horizons ``T = 16..256`` (``T64 >= 90%``, learned-holonomy ``NA-RATTI`` premise surgery ``>= 90%``
     vs Abelian ``<= 25%``) AND ``neutral_prose_trigger_audit.max_neutral_trigger_mass == 0.0``
     (the actual Sparsemax gate never leaves the exact-identity slot on held-out neutral prose; the
     sidecar is read-only, so no perplexity number is claimed).
  6. Retained Zero-Clamp Sanity: ``lyap_scan`` retains ``ripple_carry`` (``ood_16digit >= 95%``) and
     ``dyck2`` (``ood_d5 >= 95%``) with unclamped ``T=1024`` state norm ``< 10.0``.
"""

from __future__ import annotations

import argparse
import json
import math
import platform
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from lyapunov_ssm import (  # noqa: E402
    CPQCHSpinorSSM, CayleyUMPS, LyapunovNonAbelianScanLayer, SRPHASeqModel, SpinorSO5HolonomySSM,
    SpinorU4HolonomySSM, adjoint_conjugate, blelloch_affine_scan, blelloch_cayley_int64_scan,
    blelloch_unitary_scan, build_model, build_s5_v2_model, certificate_gap, chunked_unitary_scan,
    diag_affine_scan, eval_s5_splits, evaluate, gen_coxeter_braid_test, gen_s5_v2, gen_s6,
    gen_sr_pha_kv_stream, halley_polar, long_inputs, lyapunov_audit, lyapunov_project, make_task,
    n_params, pade_det_anomaly_audit, run_frozen_llm_sr_pha_benchmark, run_na_ratti_discrete_10k_benchmark,
    s5_generators, s6_generators, sequential_affine_scan, sequential_unitary_scan, state_norm_audit,
    svd_project, train_neural, train_s5_online, unitary_drift, unitary_pole_audit,
)
from lyapunov_ssm.tasks import gen_dyck_deep_stress  # noqa: E402

MODES = {
    "smoke": dict(
        seeds=[0],
        compact=True,
        T_train=16,
        eval_horizons={"T16": (16, 16), "T64": (8, 64)},
        T_int64=256,
        s5_steps=3,
        s5_bs=32,
        s6_T_train=16,
        s6_eval_horizons={"T16": (8, 16), "T64": (4, 64)},
        s6_steps=3,
        s6_bs=32,
        phase_strides=[1, 4, 8],
        phase_mbetas=[1e-4, 2.0, 400.0],
        phase_steps=2,
        phase_crit_steps=2,
        sparse_steps=3,
        coxeter_steps=3,
        coxeter_L_short=4,
        coxeter_L_long=12,
        coxeter_eval_T=32,
        coxeter_eval_n=8,
        sr_pha_seeds=[0],
        sr_pha_steps=3,
        sr_pha_eval_horizons={"T64": (4, 64)},
        na_ratti_T=512,
        na_ratti_batch=8,
        llm_horizons=(16, 32),
        llm_train_stories=12,
        llm_eval_stories=4,
        llm_train_steps=15,
        llm_mock=True,
        sanity_seeds=[0],
        sanity_n_train=32,
        sanity_n_eval=8,
        sanity_steps=2,
        sanity_bs=16,
        sanity_d_ref=32,
        sanity_layers=1,
        audit_T_unitary=512,
        audit_n=1,
        budget_min=2.0,
    ),
    "l4": dict(
        seeds=[0, 1, 2],
        compact=False,
        T_train=32,
        eval_horizons={"T32": (64, 32), "T1024": (16, 1024), "T4096": (12, 4096), "T16384": (6, 16384)},
        T_int64=100_000,
        s5_steps=1100,
        s5_bs=128,
        s6_T_train=48,
        s6_eval_horizons={"T48": (64, 48), "T1024": (12, 1024), "T4096": (6, 4096)},
        s6_steps=1200,
        s6_bs=128,
        phase_strides=[1, 4, 8],
        phase_mbetas=[1e-4, 2.0, 400.0],
        phase_steps=500,
        phase_crit_steps=1100,
        sparse_steps=1400,
        coxeter_steps=900,
        coxeter_L_short=4,
        coxeter_L_long=16,
        coxeter_eval_T=64,
        coxeter_eval_n=64,
        sr_pha_seeds=[0, 1],
        sr_pha_steps=500,
        sr_pha_eval_horizons={"T1024": (8, 1024), "T4096": (4, 4096), "T16384": (2, 16384)},
        na_ratti_T=10_000,
        na_ratti_batch=32,
        llm_horizons=(16, 32, 64, 128, 256),
        llm_train_stories=48,
        llm_eval_stories=16,
        llm_train_steps=280,
        llm_mock=False,
        sanity_seeds=[0, 1],
        sanity_n_train=8000,
        sanity_n_eval=500,
        sanity_steps=1000,
        sanity_bs=128,
        sanity_d_ref=64,
        sanity_layers=2,
        audit_T_unitary=16384,
        audit_n=8,
        budget_min=28.0,
    ),
}

S5_EXTRAP_MODELS = [
    "cpqch_mgh",
    "spinor_so5",
    "spinor_u4",
    "deltaproduct_nh4",
    "transformer",
    "gru",
]

S6_SCALING_MODELS = [
    "cpqch_mgh",
    "deltaproduct_nh4",
    "abelian_o1_ssm",
]

SPARSE_M8_MODELS = [
    ("spinor_so5_crit", "spinor_so5", None, True),
    ("cpqch_mgh_crit", "cpqch_mgh", None, True),
    ("sub_critical_cayley", "cayley_umps", 1e-4 / 8.0, False),
    ("haar_barren_cayley", "cayley_umps", 50.0, False),
    ("abelian_o1_ssm", "abelian_o1_ssm", None, True),
    ("diag_ssm", "diag_ssm", None, True),
]


def _lr_wd_for(mname: str, stride: int = 1) -> tuple[float, float]:
    if mname == "cpqch_mgh":
        return (2.5e-2 if stride >= 8 else 3.5e-2), 0.0
    if mname == "spinor_so5":
        return (1.6e-2 if stride >= 8 else 2.2e-2), 0.0
    if mname in ("cayley_umps", "spinor_u4", "naive_real_cayley"):
        return 1.6e-2, 0.0
    if mname == "abelian_o1_ssm":
        return 3.0e-2, 0.0
    return 2.5e-3, 0.01


def theorem_audits(audit_T_unitary: int = 4096, na_ratti_T: int = 2048, na_ratti_batch: int = 16,
                   eval_chunk_size: int = 128) -> dict:
    """Device-independent CPU mathematical audits for v3 CPQCH-MGH, Halley-Polar, SR-PHA, & Lyapunov.

    Includes the exact-generator ``NA-RATTI`` algebraic excision identity audit (nothing learned).
    """
    torch.manual_seed(0)
    out: dict = {}

    # 1. Exact O(log T) Blelloch scan equivalence (affine + unitary + chunked + 0-ULP int64 Cayley)
    with torch.no_grad():
        lay = LyapunovNonAbelianScanLayer(16, n_heads=2, r=6)
        A, b, *_ = lay.transitions(torch.randn(3, 37, 16))
        Am, bm = 0.4 * torch.randn(2, 37, 3, 5, 5), torch.randn(2, 37, 3, 5, 4)
        a, bd = torch.rand(2, 37, 7), torch.randn(2, 37, 7)
        aff_err = max(
            float((blelloch_affine_scan(A, b) - sequential_affine_scan(A, b)).abs().max()),
            float((blelloch_affine_scan(Am, bm) - sequential_affine_scan(Am, bm)).abs().max()),
            float((diag_affine_scan(a, bd) - sequential_affine_scan(torch.diag_embed(a), bd)).abs().max()),
        )
        m_u4 = CPQCHSpinorSSM(vocab=6, n_out=120, n_heads=2, b=4)
        m_u8 = CayleyUMPS(vocab=6, n_out=120, n_heads=2, chi=8)
        x37 = torch.randint(0, 6, (2, 37))
        U4, U8 = m_u4.transition_matrices(x37), m_u8.transition_matrices(x37)
        u4_err = float((blelloch_unitary_scan(U4) - sequential_unitary_scan(U4)).abs().max())
        u8_err = float((blelloch_unitary_scan(U8) - sequential_unitary_scan(U8)).abs().max())
        chk_err = float((chunked_unitary_scan(U4, chunk_size=11, retract=False) - blelloch_unitary_scan(U4)).abs().max())
        # int64 Cayley scan exactness vs sequential S_5 table
        from lyapunov_ssm.tasks import perm_table
        tab5 = torch.from_numpy(perm_table(5))
        g5 = torch.from_numpy(s5_generators("trans_5cyc"))
        ptab = tab5[g5]  # [6, 120]
        xs, ys, _ = gen_s5_v2(4, 37, 19)
        i64_states = blelloch_cayley_int64_scan(ptab[xs], chunk_size=11)
        i64_match = bool((i64_states == ys).all())
        max_scan_err = max(aff_err, u4_err, u8_err, chk_err)
    out["scan_equivalence"] = {
        "affine_err": aff_err, "unitary_u4_err": u4_err, "unitary_u8_err": u8_err,
        "chunked_err": chk_err, "int64_cayley_exact": i64_match,
        "max_abs_err": max_scan_err, "pass": (max_scan_err < 1e-5) and i64_match,
    }

    # 2. Unitary pole-free eigenvalue -1 audit
    out["unitary_pole_free_minus_1"] = unitary_pole_audit()

    # 3. Higher-Casimir Pade/Cayley Determinant Anomaly (cm2-1 Thm 1B)
    out["higher_casimir_pade_det_anomaly"] = pade_det_anomaly_audit()

    # 4. Born-Fidelity PU(4) exact gauge invariance: |B(e^{i phi} P) - B(P)| < 1e-6
    with torch.no_grad():
        cpq = CPQCHSpinorSSM(vocab=6, n_out=120, n_heads=2, b=4)
        U_sample = cpq.transition_matrices(torch.randint(0, 6, (2, 16)))
        P_sample = blelloch_unitary_scan(U_sample)
        phi = torch.rand(2, 16, 2, 1, 1) * (2.0 * math.pi)
        P_rot = torch.complex(torch.cos(phi), torch.sin(phi)) * P_sample
        born_gap = float((cpq.born_logits(P_rot) - cpq.born_logits(P_sample)).abs().max())
        # SR-PHA Adjoint conjugation PU(4) invariance: |Ad_{e^{i phi} P}(X) - Ad_P(X)| < 1e-6
        X_mat = torch.view_as_complex(torch.randn(2, 16, 2, 4, 4, 2))
        X_herm = 0.5 * (X_mat + X_mat.mH)
        adj_gap = float((adjoint_conjugate(P_rot, X_herm) - adjoint_conjugate(P_sample, X_herm)).abs().max())
    out["pu4_gauge_invariance"] = {
        "born_max_abs_diff": born_gap,
        "sr_pha_adjoint_max_abs_diff": adj_gap,
        "pass": (born_gap < 1e-5) and (adj_gap < 1e-5),
    }

    # 5. Ultra-long zero-clamp Cubic Halley-Polar unitary drift audit (< 1e-4 at T = audit_T_unitary!)
    with torch.no_grad():
        x_u = torch.randint(0, 6, (2, audit_T_unitary))
        n_cpq = state_norm_audit(CPQCHSpinorSSM(6, 120, n_heads=2, b=4, eval_chunk_size=eval_chunk_size),
                                 x_u, "cpu", bs=2)
        n_so5 = state_norm_audit(SpinorSO5HolonomySSM(6, 120, n_heads=2, b=5, eval_chunk_size=eval_chunk_size),
                                 x_u, "cpu", bs=2)
        ok_u = (n_cpq["finite"] and n_so5["finite"]
                and n_cpq["max_unitary_drift"] < 1e-4 and n_so5["max_unitary_drift"] < 1e-4)
    out["halley_polar_long_drift"] = {
        "T": audit_T_unitary, "eval_chunk_size": eval_chunk_size, "cpqch_mgh": n_cpq, "spinor_so5": n_so5,
        "pass": ok_u,
    }

    # 6. Retained v1 Lyapunov SPD metric & projection theorems
    with torch.no_grad():
        per_r = {}
        for r in (4, 6, 8):
            per_r[f"r{r}"] = lyapunov_audit(LyapunovNonAbelianScanLayer(32, n_heads=4, r=r), 3.0 * torch.randn(4, 64, 32))
        ok_lyap = all(v["max_eig_ATPA_minus_P"] <= 1e-5 and v["max_P_ball_gain"] <= 1 + 1e-6 for v in per_r.values())
        out["lyapunov_theorem"] = {
            "per_r": per_r,
            "any_spectral_norm_gt_1": any(v["max_spectral_norm_A"] > 1 for v in per_r.values()),
            "pass": ok_lyap,
        }
        model_v1 = build_model("lyap_scan", 10, 10, seed=0)
        x_dyck = torch.cat([gen_dyck_deep_stress(2, 1024, 7), torch.randint(0, 10, (2, 1024))])
        nrm = state_norm_audit(model_v1, x_dyck, "cpu", bs=2)
        out["T1024_zero_clamp_norm"] = {
            **nrm, "pass": nrm["finite"] and nrm["max_norm"] < 10 and nrm["max_norm"] <= nrm["certified_bound"] + 1e-4,
        }
        r = 6
        S = torch.diag(torch.ones(r - 1), -1).double()
        Tb = torch.eye(r).double() + 0.6 * torch.randn(r, r).double()
        ops = torch.stack([Tb @ S @ torch.linalg.inv(Tb), Tb @ S.T @ torch.linalg.inv(Tb),
                           1.3 * torch.linalg.qr(torch.randn(r, r).double())[0]])
        Al, P = lyapunov_project(ops)
        As = svd_project(ops)
        out["lyapunov_projection"] = {
            "input_max_spectral_norm": float(torch.linalg.matrix_norm(ops, 2).max()),
            "certificate_gap": certificate_gap(Al, P),
            "svd1_max_norm": float(torch.linalg.matrix_norm(As, 2).max()),
            "pass": certificate_gap(Al, P) <= 1e-5,
        }

    # 7. Exact-generator NA-RATTI algebraic excision identity (T = na_ratti_T, 80% filler). This uses the
    #    canonical S_5 -> O(4) generators (NOTHING is learned) -> theorem audit, NOT a capability gate.
    out["na_ratti_exact_generator_10k"] = run_na_ratti_discrete_10k_benchmark(
        seed=2026, n_batch=na_ratti_batch, T=na_ratti_T, j_excise=min(419, na_ratti_T - 2), device="cpu",
    )
    out["all_pass"] = all(v["pass"] for v in out.values() if isinstance(v, dict))
    return out


def _agg_stats(vals: list[float]) -> dict[str, float | int]:
    return {"mean": round(float(np.mean(vals)), 2), "std": round(float(np.std(vals)), 2), "n": len(vals)}


def summarize_v3(res: dict) -> dict:
    """Aggregate per-suite v3 results into clean model-level means/stds/max-drifts."""
    summary: dict = {}

    # Suite 1: S_5 512x + 3,125x (T=100,000 0-ULP) Extrapolation
    ext: dict = {}
    crys_i64: dict = {}
    for r in res.get("s5_extrapolation", []):
        if "error" in r:
            continue
        m = r["model"]
        for hz, metrics in r.get("eval", {}).items():
            ext.setdefault(m, {}).setdefault(hz, {}).setdefault("s5_acc", []).append(metrics["s5_acc"])
            ext[m][hz].setdefault("parity_acc", []).append(metrics["parity_acc"])
            if metrics.get("max_unitary_drift") is not None:
                ext[m][hz].setdefault("max_unitary_drift", []).append(metrics["max_unitary_drift"])
            if metrics.get("max_state_norm") is not None:
                ext[m][hz].setdefault("max_state_norm", []).append(metrics["max_state_norm"])
            ext[m][hz].setdefault("finite", []).append(bool(metrics.get("finite", True)))
        if r.get("eval_crystal_int64"):
            for hz, metrics in r["eval_crystal_int64"].items():
                crys_i64.setdefault(m, {}).setdefault(hz, []).append(metrics["s5_acc"])
    summary["s5_extrapolation"] = {
        m: {
            hz: {
                "s5_acc": _agg_stats(d["s5_acc"]),
                "parity_acc": _agg_stats(d["parity_acc"]),
                "max_unitary_drift": max(d["max_unitary_drift"]) if d.get("max_unitary_drift") else None,
                "max_state_norm": max(d["max_state_norm"]) if d.get("max_state_norm") else None,
                "all_finite": all(d["finite"]),
            }
            for hz, d in hzs.items()
        }
        for m, hzs in ext.items()
    }
    summary["s5_crystal_int64"] = {
        m: {hz: _agg_stats(vals) for hz, vals in hzs.items()}
        for m, hzs in crys_i64.items()
    }

    # Suite 2: S_6 (720 states, b=5) Scaling
    s6_agg: dict = {}
    s6_crys: dict = {}
    for r in res.get("s6_scaling", []):
        if "error" in r:
            continue
        m = r["model"]
        for hz, metrics in r.get("eval", {}).items():
            s6_agg.setdefault(m, {}).setdefault(hz, {}).setdefault("acc", []).append(metrics["acc"])
            s6_agg[m][hz].setdefault("parity_acc", []).append(metrics["parity_acc"])
            if metrics.get("max_unitary_drift") is not None:
                s6_agg[m][hz].setdefault("max_unitary_drift", []).append(metrics["max_unitary_drift"])
            s6_agg[m][hz].setdefault("finite", []).append(bool(metrics.get("finite", True)))
        if r.get("eval_crystal_int64"):
            for hz, metrics in r["eval_crystal_int64"].items():
                s6_crys.setdefault(m, {}).setdefault(hz, []).append(metrics["acc"])
    summary["s6_scaling"] = {
        m: {
            hz: {
                "acc": _agg_stats(d["acc"]),
                "parity_acc": _agg_stats(d["parity_acc"]),
                "max_unitary_drift": max(d["max_unitary_drift"]) if d.get("max_unitary_drift") else None,
                "all_finite": all(d["finite"]),
            }
            for hz, d in hzs.items()
        }
        for m, hzs in s6_agg.items()
    }
    summary["s6_crystal_int64"] = {
        m: {hz: _agg_stats(vals) for hz, vals in hzs.items()}
        for m, hzs in s6_crys.items()
    }

    # Suite 3a: Sparse m=8
    sp: dict = {}
    for r in res.get("s5_sparse_m8", []):
        if "error" in r:
            continue
        m = r["label"]
        ev = r.get("eval", {}).get("T64_m8", {})
        if not ev:
            continue
        sp.setdefault(m, {}).setdefault("s5_acc", []).append(ev["s5_acc"])
        sp[m].setdefault("parity_acc", []).append(ev["parity_acc"])
    summary["s5_sparse_m8"] = {
        m: {"s5_acc": _agg_stats(d["s5_acc"]), "parity_acc": _agg_stats(d["parity_acc"])}
        for m, d in sp.items()
    }

    # Suite 3b: Phase-diagram grid summary
    pd_cells = [r for r in res.get("s5_phase_diagram", []) if "error" not in r and "eval" in r]
    summary["s5_phase_diagram"] = {"n_cells": len(pd_cells), "by_stride": {}}
    for r in pd_cells:
        ms = f"m{r['stride']}"
        ev = r["eval"].get("T64", {})
        summary["s5_phase_diagram"]["by_stride"].setdefault(ms, []).append({
            "m_beta": r["m_beta"], "beta": r["beta"], "model": r.get("model"),
            "s5_acc": ev.get("s5_acc"), "parity_acc": ev.get("parity_acc"),
        })

    # Suite 3c: Coxeter L_train=4 vs L_train=16 ablation
    cox: dict = {}
    for r in res.get("coxeter_ablation", []):
        if "error" in r:
            continue
        key = f"{r['model']}_L{r['L_train']}"
        for hz, ev in r.get("eval", {}).items():
            cox.setdefault(key, {}).setdefault(hz, []).append(ev["s5_acc"])
    summary["coxeter_ablation"] = {
        k: {hz: _agg_stats(vals) for hz, vals in hzs.items()}
        for k, hzs in cox.items()
    }

    # Suite 4: SR-PHA + NA-RATTI + Frozen-LLM Transfer
    sr_agg: dict = {}
    for r in res.get("sr_pha_kv", []):
        if "error" in r:
            continue
        for hz, val in r.get("eval", {}).items():
            sr_agg.setdefault(hz, []).append(val["acc"])
    summary["sr_pha_and_na_ratti"] = {
        "sr_pha_kv": {hz: _agg_stats(vals) for hz, vals in sr_agg.items()},
        "frozen_llm_na_ratti": res.get("frozen_llm_na_ratti"),
    }

    # Suite 5: Retained carry & Dyck-d5 sanity checks
    san: dict = {}
    for r in res.get("sanity_carry_dyck", []):
        if "error" in r:
            continue
        t = r["task"]
        for split, v in r.get("acc", {}).items():
            san.setdefault(t, {}).setdefault(split, []).append(v)
        for k, nv in (r.get("norm_T1024") or {}).items():
            if nv is not None:
                cur = san.setdefault("norm_T1024_max", {})
                cur[k] = max(cur.get(k, 0.0), nv["max_norm"] if nv["finite"] else float("inf"))
    summary["sanity_carry_dyck"] = {
        k: (v if k == "norm_T1024_max" else {s: _agg_stats(vals) for s, vals in v.items()})
        for k, v in san.items()
    }
    return summary


def verdict_v3(summary: dict, audits_pass: bool, complete: bool, time_capped: bool,
               any_errors: bool = False) -> dict:
    """Strict falsification verdict for v3. NEVER returns PASS if incomplete, time_capped, or any gate fails."""
    # Gate 1: S_5 T=16,384 >= 99.5% continuous (drift < 1e-4) AND T=100,000 == 100.0% 0-ULP int64
    ext = summary.get("s5_extrapolation", {})
    i64_s5 = summary.get("s5_crystal_int64", {})
    cpq = ext.get("cpqch_mgh", {})
    t16k = cpq.get("T16384", {})
    a16k = (t16k.get("s5_acc") or {}).get("mean")
    dr16k = t16k.get("max_unitary_drift")
    fin16k = bool(t16k.get("all_finite", False))
    a100k = (i64_s5.get("cpqch_mgh", {}).get("T100000") or {}).get("mean")
    gate1_cont = bool(a16k is not None and dr16k is not None and fin16k and a16k >= 99.5 and dr16k < 1e-4)
    gate1_i64 = bool(a100k is not None and a100k >= 99.9)
    gate1 = gate1_cont and gate1_i64

    # Gate 2: S_6 (720 states, b=5) T=4,096 >= 98.0% (drift < 1e-4) vs DeltaProduct(n_h=4) < 30%
    s6 = summary.get("s6_scaling", {})
    s6_crys = summary.get("s6_crystal_int64", {})
    s6_cpq = s6.get("cpqch_mgh", {}).get("T4096", {})
    s6_acc_cont = (s6_cpq.get("acc") or {}).get("mean")
    s6_acc_i64 = (s6_crys.get("cpqch_mgh", {}).get("T4096") or {}).get("mean")
    s6_dr = s6_cpq.get("max_unitary_drift")
    s6_fin = bool(s6_cpq.get("all_finite", False))
    s6_dp4 = (s6.get("deltaproduct_nh4", {}).get("T4096", {}).get("acc") or {}).get("mean")
    # Continuous FP32 accuracy ONLY -- the crystallized int64 number is reported separately, never substituted.
    gate2_cont = bool(s6_acc_cont is not None and s6_acc_cont >= 98.0 and s6_dr is not None and s6_dr < 1e-4
                      and s6_fin)
    gate2_i64_info = bool(s6_acc_i64 is not None and s6_acc_i64 >= 98.0)
    gate2 = gate2_cont and (s6_dp4 is not None and s6_dp4 < 30.0)

    # Gate 3: Sparse m=8 >= 98.0% vs Abelian/barren <= 5.0% + 1/60 saddle & 1/120 Haar plateau
    sp = summary.get("s5_sparse_m8", {})
    crit_so5 = (sp.get("spinor_so5_crit", {}).get("s5_acc") or {}).get("mean")
    crit_cpq = (sp.get("cpqch_mgh_crit", {}).get("s5_acc") or {}).get("mean")
    crit_best = max([v for v in (crit_so5, crit_cpq) if v is not None], default=None)
    sub_acc = (sp.get("sub_critical_cayley", {}).get("s5_acc") or {}).get("mean")
    sub_par = (sp.get("sub_critical_cayley", {}).get("parity_acc") or {}).get("mean")
    haar_acc = (sp.get("haar_barren_cayley", {}).get("s5_acc") or {}).get("mean")
    diag_acc = (sp.get("diag_ssm", {}).get("s5_acc") or {}).get("mean")
    ab_acc = (sp.get("abelian_o1_ssm", {}).get("s5_acc") or {}).get("mean")
    ab_par = (sp.get("abelian_o1_ssm", {}).get("parity_acc") or {}).get("mean")
    abelian_barren_vals = [v for v in (sub_acc, haar_acc, diag_acc) if v is not None]

    pd_by = summary.get("s5_phase_diagram", {}).get("by_stride", {})
    all_cells = [c for cells in pd_by.values() for c in cells]
    saddle_hits = [c for c in all_cells
                   if c["m_beta"] <= 1e-2 and c.get("parity_acc") is not None and c.get("s5_acc") is not None
                   and c["parity_acc"] >= 90.0 and c["s5_acc"] <= 3.0]
    if ab_par is not None and ab_acc is not None and ab_par >= 90.0 and ab_acc <= 3.0:
        saddle_hits.append({"source": "abelian_o1_ssm", "s5_acc": ab_acc, "parity_acc": ab_par})
    haar_hits = [c for c in all_cells
                 if c["m_beta"] >= 100.0 and c.get("s5_acc") is not None and c["s5_acc"] <= 2.0]
    if haar_acc is not None and haar_acc <= 2.0:
        haar_hits.append({"source": "haar_barren_cayley_m8", "s5_acc": haar_acc})
    gate3 = (
        crit_best is not None and crit_best >= 98.0
        and len(abelian_barren_vals) == 3 and all(v <= 5.0 for v in abelian_barren_vals)
        and len(saddle_hits) >= 1 and len(haar_hits) >= 1
    )

    # Gate 4: Coxeter L=16 -> T=64 >= 98.0% vs L=4 <= 50.0% (49/120 = 40.83% Poincare obstruction, gap >= +50 pp)
    cox = summary.get("coxeter_ablation", {})
    cox_pairs = []
    for base_m in ("cpqch_mgh", "spinor_so5"):
        s_short, s_long = None, None
        for k, hzs in cox.items():
            if k.startswith(f"{base_m}_L"):
                Lval = int(k.split("_L")[-1])
                v_acc = (hzs.get("T64") or {}).get("mean")
                if Lval <= 4:
                    s_short = v_acc
                elif Lval >= 6:
                    s_long = v_acc
        if s_short is not None and s_long is not None:
            cox_pairs.append({"model": base_m, "L_short": s_short, "L_long": s_long, "gap_pp": round(s_long - s_short, 2)})
    gate4 = any(p["L_long"] >= 98.0 and p["L_short"] <= 50.0 and p["gap_pp"] >= 50.0 for p in cox_pairs)

    # Gate 5: LEARNED SR-PHA + learned frozen-LLM clause sidecar (+ NA-RATTI surgery on learned holonomy)
    # + neutral-prose zero-trigger audit. The exact-generator NA-RATTI 10k identity lives under audits.
    sr_sec = summary.get("sr_pha_and_na_ratti", {})
    sr_16k = (sr_sec.get("sr_pha_kv", {}).get("T16384") or {}).get("mean")
    llm_sec = (sr_sec.get("frozen_llm_na_ratti") or {})
    llm_t64 = (llm_sec.get("horizons", {}).get("T64") or {}).get("state_acc")
    llm_surg = (llm_sec.get("na_ratti_prose_surgery") or {}).get("na_ratti_acc")
    llm_ab = (llm_sec.get("na_ratti_prose_surgery") or {}).get("abelian_ratti_acc")
    llm_trig = (llm_sec.get("neutral_prose_trigger_audit") or {}).get("max_neutral_trigger_mass")
    gate5 = (
        sr_16k is not None and sr_16k >= 98.0
        and llm_t64 is not None and llm_t64 >= 90.0
        and llm_surg is not None and llm_surg >= 90.0
        and (llm_ab is None or llm_ab <= 25.0)
        and llm_trig is not None and llm_trig == 0.0
    )

    # Gate 6: Retained Carry & Dyck-2 zero-clamp sanity
    san = summary.get("sanity_carry_dyck", {})
    rc16 = (san.get("ripple_carry", {}).get("ood_16digit") or {}).get("mean")
    d5 = (san.get("dyck2", {}).get("ood_d5") or {}).get("mean")
    norms = san.get("norm_T1024_max", {})
    nmax = max([norms.get(k, float("inf")) for k in ("add_long", "dyck_long", "dyck_deep")]) if norms else float("inf")
    gate6 = (rc16 is not None and rc16 >= 95.0 and d5 is not None and d5 >= 95.0 and nmax < 10.0)

    gates = {
        "gate_1_s5_extrap_16k_and_100k_0ulp": gate1,
        "gate_2_s6_scaling_4096": gate2,
        "gate_3_sparse_m8_and_phase": gate3,
        "gate_4_coxeter_L16": gate4,
        "gate_5_learned_sr_pha_llm_na_ratti_and_neutral_zero_trigger": gate5,
        "gate_6_sanity_carry_dyck": gate6,
    }
    all_gates_ok = bool(audits_pass and (not any_errors) and all(gates.values()))
    provisional = "PASS" if all_gates_ok else "KILL"
    final_verdict = "INCOMPLETE" if (time_capped or not complete) else provisional
    return {
        "verdict": final_verdict,
        "provisional": provisional,
        "complete": bool(complete),
        "time_capped": bool(time_capped),
        "audits_pass": bool(audits_pass),
        "any_errors": bool(any_errors),
        "gates": gates,
        "details": {
            "s5_cpqch": {"T16384_cont": a16k, "T16384_drift": dr16k, "T100000_i64": a100k,
                         "continuous_subgate": gate1_cont, "int64_crystal_subgate": gate1_i64},
            "s6_cpqch": {"T4096_cont": s6_acc_cont, "T4096_i64": s6_acc_i64, "drift": s6_dr, "dp4": s6_dp4,
                         "continuous_subgate": gate2_cont,
                         "int64_crystal_T4096_ge_98_informational_only": gate2_i64_info},
            "sparse_m8": {"crit_so5": crit_so5, "crit_cpq": crit_cpq, "sub_acc": sub_acc,
                          "haar_acc": haar_acc, "diag_acc": diag_acc},
            "coxeter_pairs": cox_pairs,
            "sr_pha_na_ratti": {"sr_pha_16k": sr_16k, "llm_T64": llm_t64, "llm_surg": llm_surg,
                                "llm_abelian_surg": llm_ab, "max_neutral_trigger_mass": llm_trig},
            "sanity": {"ripple_ood16": rc16, "dyck2_ood_d5": d5, "max_norm_T1024": nmax},
        },
    }


def _train_eval_sr_pha_kv(seed: int, steps: int, eval_horizons: dict[str, tuple[int, int]],
                          device: str, deadline: float | None = None) -> dict:
    """Train SRPHASeqModel on L=48 5-box KV + filler + RESET and evaluate zero-shot up to T=16,384."""
    t0 = time.time()
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed + 4040)
    model = SRPHASeqModel(n_boxes=5, n_vals=16, b=4, eval_chunk_size=512).to(device)
    model.init_structural_prior()
    opt = torch.optim.AdamW(model.parameters(), lr=0.03)
    losses = []
    time_capped = False
    for st in range(1, steps + 1):
        if deadline is not None and time.time() >= deadline:
            time_capped = True
            break
        xb, yb, qm, _ = gen_sr_pha_kv_stream(32, 48, rng, filler_prob=0.60, reset_prob=0.02)
        xb, yb, qm = xb.to(device), yb.to(device), qm.to(device)
        lg = model(xb)
        loss = F.cross_entropy(lg[qm], yb[qm])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        opt.step()
        losses.append(float(loss.detach()))
        if st >= max(10, int(0.5 * steps)) and len(losses) >= 20 and (sum(losses[-20:]) / 20.0) < 0.02:
            break

    ev_out = {}
    if not time_capped:
        model.eval()
        with torch.no_grad():
            for hz, (n_ev, T_ev) in eval_horizons.items():
                xe, ye, qme, _ = gen_sr_pha_kv_stream(n_ev, T_ev, seed=7700 + T_ev, filler_prob=0.80, reset_prob=0.002)
                n_ok, n_tot = 0, 0
                for i in range(0, n_ev, 2):
                    lg = model(xe[i:i + 2].to(device)).cpu()
                    m = qme[i:i + 2]
                    n_ok += int((lg[m].argmax(-1) == ye[i:i + 2][m]).sum())
                    n_tot += int(m.sum())
                ev_out[hz] = {"acc": round(100.0 * n_ok / max(1, n_tot), 2), "n_queries": n_tot}
    return {
        "seed": seed,
        "params": n_params(model),
        "steps_run": len(losses),
        "final_loss": round(losses[-1], 5) if losses else float("nan"),
        "time_capped": time_capped,
        "eval": ev_out,
        "sec": round(time.time() - t0, 2),
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="v3 CPQCH-MGH x NA-RATTI Kill-Test Runner")
    ap.add_argument("--mode", choices=list(MODES), default="smoke")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--seeds", default=None)
    ap.add_argument("--steps", type=int, default=None)
    ap.add_argument("--budget-min", type=float, default=None)
    ap.add_argument("--llm-model", default="Qwen/Qwen2.5-0.5B")
    ap.add_argument("--mock-llm", action="store_true")
    ap.add_argument("--out", default=None)
    args = ap.parse_args(argv)

    cfg = dict(MODES[args.mode])
    if args.seeds:
        cfg["seeds"] = [int(s) for s in args.seeds.split(",")]
    if args.steps is not None:
        cfg["s5_steps"] = args.steps
        cfg["s6_steps"] = args.steps
        cfg["sparse_steps"] = args.steps
        cfg["coxeter_steps"] = args.steps
        cfg["phase_steps"] = max(2, args.steps // 2)
        cfg["phase_crit_steps"] = args.steps
    if args.budget_min is not None:
        cfg["budget_min"] = min(float(args.budget_min), 33.0) if args.mode == "l4" else float(args.budget_min)
    if args.mock_llm:
        cfg["llm_mock"] = True

    device = ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
    if device == "cpu":
        torch.set_num_threads(min(4, torch.get_num_threads()))

    default_name = "kill_test_smoke.json" if args.mode == "smoke" else "kill_test_v5_results.json"
    out_path = Path(args.out or (REPO / "results" / default_name))
    out_path.parent.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    deadline = t0 + 60.0 * float(cfg["budget_min"])
    time_capped = False

    def check_budget() -> bool:
        nonlocal time_capped
        if time_capped or time.time() >= deadline:
            time_capped = True
            return True
        return False

    res: dict = {
        "meta": {
            "version": "v5",
            "title": "CPQCH-MGH x NA-RATTI: Projective Born-Fidelity Holonomy, 0-ULP Cayley Scans, S_6 Scaling, & Frozen-LLM Premise Surgery",
            "utc": datetime.now(timezone.utc).isoformat(),
            "mode": args.mode,
            "device": device,
            "torch": torch.__version__,
            "python": platform.python_version(),
            "gpu": torch.cuda.get_device_name(0) if device == "cuda" else None,
        },
        "config": cfg,
        "s5_extrapolation": [],
        "s6_scaling": [],
        "s5_sparse_m8": [],
        "s5_phase_diagram": [],
        "coxeter_ablation": [],
        "sr_pha_kv": [],
        "frozen_llm_na_ratti": None,
        "sanity_carry_dyck": [],
    }

    def flush() -> None:
        res["elapsed_sec"] = round(time.time() - t0, 2)
        tmp = out_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(res, indent=1, default=str), encoding="utf-8")
        tmp.replace(out_path)

    # Suite 0: Mathematical & Theorem Audits
    res["audits"] = theorem_audits(audit_T_unitary=cfg["audit_T_unitary"], na_ratti_T=cfg["na_ratti_T"],
                                   na_ratti_batch=cfg["na_ratti_batch"])
    print(f"[audits] all_pass={res['audits']['all_pass']} ({time.time() - t0:.1f}s)", flush=True)
    flush()

    V_s5 = len(s5_generators("trans_5cyc"))
    V_cox = len(s5_generators("coxeter"))
    V_s6 = len(s6_generators("trans_6cyc"))

    # Suite 1: S_5 512x (T=16,384) & 3,125x (T=100,000 0-ULP) Extrapolation
    extrap_evals = {
        hz: gen_s5_v2(n_ev, T_ev, seed=9000 + T_ev, kind="trans_5cyc", stride=1)
        for hz, (n_ev, T_ev) in cfg["eval_horizons"].items()
    }
    eval_100k = {f"T{cfg['T_int64']}": gen_s5_v2(1, cfg["T_int64"], seed=99999, kind="trans_5cyc", stride=1)}
    xc_s5, yc_s5, _ = gen_s5_v2(128, 32, seed=7007, kind="trans_5cyc", stride=1)

    for seed in cfg["seeds"]:
        if check_budget():
            break
        for mname in S5_EXTRAP_MODELS:
            if check_budget():
                break
            rec: dict = {"model": mname, "seed": seed, "T_train": cfg["T_train"]}
            t1 = time.time()
            try:
                model = build_s5_v2_model(mname, V_s5, n_out=120, seed=seed, stride=1,
                                          compact=cfg["compact"]).to(device)
                rec["params"] = n_params(model)
                lr, wd = _lr_wd_for(mname, stride=1)
                tr = train_s5_online(model, "trans_5cyc", cfg["T_train"], stride=1, steps=cfg["s5_steps"],
                                     bs=cfg["s5_bs"], lr=lr, device=device, seed=seed, weight_decay=wd,
                                     deadline=deadline, group="s5")
                rec["train"] = tr
                if tr["time_capped"]:
                    time_capped = True
                    break
                # Continuous FP32 evaluation (ZERO snapping!)
                rec["eval"] = eval_s5_splits(model, extrap_evals, device, group="s5")
                # Zero-oracle Quotient-BFS Spinor Crystallization + 0-ULP int64 Cayley scan (T=100,000!)
                if isinstance(model, CPQCHSpinorSSM):
                    cinfo = model.crystallize(xc_s5, yc_s5, tau_fid=0.80, max_states=256)
                    rec["crystal"] = cinfo
                    if cinfo.get("crystallized"):
                        rec["eval_crystal_fp32"] = eval_s5_splits(
                            model, {k: v for k, v in extrap_evals.items() if k in ("T16384", "T64")},
                            device, group="s5", use_int64=False,
                        )
                        rec["eval_crystal_int64"] = eval_s5_splits(
                            model, eval_100k, device, group="s5", use_int64=True,
                        )
                del model
                if device == "cuda":
                    torch.cuda.empty_cache()
            except Exception as e:
                rec["error"] = f"{type(e).__name__}: {e}"
            rec["sec"] = round(time.time() - t1, 2)
            res["s5_extrapolation"].append(rec)
            ev_brief = {k: v["s5_acc"] for k, v in rec.get("eval", {}).items()}
            i64_brief = {k: v["s5_acc"] for k, v in rec.get("eval_crystal_int64", {}).items()}
            print(f"[{time.time() - t0:7.1f}s] [S1 S5   ] seed={seed} {mname:16s} cont={ev_brief} i64={i64_brief or None}", flush=True)
            flush()
        if time_capped:
            break

    # Suite 2: S_6 (720 states, b=5) Scaling Head-to-Head vs DeltaProduct(n_h=4)
    s6_evals = {
        hz: gen_s6(n_ev, T_ev, seed=9600 + T_ev, kind="trans_6cyc", stride=1)
        for hz, (n_ev, T_ev) in cfg["s6_eval_horizons"].items()
    }
    xc_s6, yc_s6, _ = gen_s6(256, 48, seed=7606, kind="trans_6cyc", stride=1)

    for seed in cfg["seeds"]:
        if check_budget():
            break
        for mname in S6_SCALING_MODELS:
            if check_budget():
                break
            rec = {"model": mname, "seed": seed, "T_train": cfg["s6_T_train"], "group": "s6"}
            t1 = time.time()
            try:
                model = build_s5_v2_model(mname, V_s6, n_out=720, seed=seed, stride=1,
                                          compact=cfg["compact"]).to(device)
                rec["params"] = n_params(model)
                lr, wd = _lr_wd_for(mname, stride=1)
                s6_st = int(cfg["s6_steps"])  # IDENTICAL step budget for every S_6 model
                rec["step_budget"] = s6_st
                tr = train_s5_online(model, "trans_6cyc", cfg["s6_T_train"], stride=1, steps=s6_st,
                                     bs=cfg["s6_bs"], lr=lr, device=device, seed=seed + 600, weight_decay=wd,
                                     deadline=deadline, group="s6")
                rec["train"] = tr
                if tr["time_capped"]:
                    time_capped = True
                    break
                rec["eval"] = eval_s5_splits(model, s6_evals, device, group="s6")
                if isinstance(model, CPQCHSpinorSSM):
                    cinfo = model.crystallize(xc_s6, yc_s6, tau_fid=0.82, max_states=1024)
                    rec["crystal"] = cinfo
                    if cinfo.get("crystallized"):
                        hz_long = "T4096" if "T4096" in s6_evals else "T64"
                        rec["eval_crystal_int64"] = eval_s5_splits(
                            model, {hz_long: s6_evals[hz_long]}, device, group="s6", use_int64=True,
                        )
                del model
                if device == "cuda":
                    torch.cuda.empty_cache()
            except Exception as e:
                rec["error"] = f"{type(e).__name__}: {e}"
            rec["sec"] = round(time.time() - t1, 2)
            res["s6_scaling"].append(rec)
            ev_b = {k: v["acc"] for k, v in rec.get("eval", {}).items()}
            print(f"[{time.time() - t0:7.1f}s] [S2 S6   ] seed={seed} {mname:16s} {ev_b or rec.get('error')}", flush=True)
            flush()
        if time_capped:
            break

    # Suite 3a: Sparse m=8 Falsification Head-to-Head
    T_sp_eval = 32 if cfg["compact"] else 64
    n_sp_eval = 16 if cfg["compact"] else 128
    skip_sp = 8 if cfg["compact"] else 15
    sp_evals = {"T64_m8": gen_s5_v2(n_sp_eval, T_sp_eval, seed=8080, kind="trans_5cyc", stride=8, skip_prefix=skip_sp)}
    for seed in cfg["seeds"]:
        if check_budget():
            break
        for label, mname, beta_val, learn_b in SPARSE_M8_MODELS:
            if check_budget():
                break
            rec = {"label": label, "model": mname, "seed": seed, "stride": 8, "beta": beta_val, "learn_beta": learn_b}
            t1 = time.time()
            try:
                model = build_s5_v2_model(mname, V_s5, n_out=120, seed=seed, stride=8, beta=beta_val,
                                          learn_beta=learn_b, compact=cfg["compact"]).to(device)
                rec["params"] = n_params(model)
                lr, wd = _lr_wd_for(mname, stride=8)
                tr = train_s5_online(model, "trans_5cyc", 16, stride=8, steps=cfg["sparse_steps"],
                                     bs=cfg["s5_bs"], lr=lr, device=device, seed=seed + 300, weight_decay=wd,
                                     deadline=deadline, group="s5")
                rec["train"] = tr
                if tr["time_capped"]:
                    time_capped = True
                    break
                rec["eval"] = eval_s5_splits(model, sp_evals, device, group="s5")
                del model
                if device == "cuda":
                    torch.cuda.empty_cache()
            except Exception as e:
                rec["error"] = f"{type(e).__name__}: {e}"
            rec["sec"] = round(time.time() - t1, 2)
            res["s5_sparse_m8"].append(rec)
            ev_s = rec.get("eval", {}).get("T64_m8", rec.get("error"))
            print(f"[{time.time() - t0:7.1f}s] [S3a m=8 ] seed={seed} {label:20s} {ev_s}", flush=True)
            flush()
        if time_capped:
            break

    # Suite 3b: Phase-Diagram Sweep (S2b FIXED: learn_beta=True & sufficient steps on critical ridge!)
    for m_stride in cfg["phase_strides"]:
        if check_budget():
            break
        ev_pd = {
            "T64": gen_s5_v2(n_sp_eval, T_sp_eval, seed=7000 + m_stride, kind="trans_5cyc",
                             stride=m_stride, skip_prefix=skip_sp)
        }
        for m_beta in cfg["phase_mbetas"]:
            if check_budget():
                break
            beta_val = float(m_beta) / float(m_stride)
            is_crit = (0.5 <= m_beta <= 10.0)
            mname_pd = "spinor_so5" if is_crit else "cayley_umps"
            learn_b_pd = True if is_crit else False
            steps_pd = cfg["phase_crit_steps"] if is_crit else cfg["phase_steps"]
            rec = {"stride": m_stride, "m_beta": m_beta, "beta": beta_val, "model": mname_pd, "learn_beta": learn_b_pd}
            t1 = time.time()
            try:
                model = build_s5_v2_model(mname_pd, V_s5, n_out=120, seed=0, stride=m_stride,
                                          beta=beta_val, learn_beta=learn_b_pd, compact=cfg["compact"],
                                          use_rms=not is_crit).to(device)
                lr_pd = 1.6e-2 if is_crit else 2.0e-2
                tr = train_s5_online(model, "trans_5cyc", 16, stride=m_stride, steps=steps_pd,
                                     bs=cfg["s5_bs"], lr=lr_pd, device=device, seed=500 + m_stride,
                                     weight_decay=0.0, deadline=deadline, group="s5")
                rec["train"] = tr
                if tr["time_capped"]:
                    time_capped = True
                    break
                rec["eval"] = eval_s5_splits(model, ev_pd, device, group="s5")
                del model
                if device == "cuda":
                    torch.cuda.empty_cache()
            except Exception as e:
                rec["error"] = f"{type(e).__name__}: {e}"
            rec["sec"] = round(time.time() - t1, 2)
            res["s5_phase_diagram"].append(rec)
            ev_p = rec.get("eval", {}).get("T64", rec.get("error"))
            print(f"[{time.time() - t0:7.1f}s] [S3b phas] m={m_stride} m*b={m_beta:<6} {mname_pd:11s} {ev_p}", flush=True)
            flush()
        if time_capped:
            break

    # Suite 3c: Coxeter Relator Identifiability Ablation (L_train = 4 vs L_train = 16)
    cox_evals = {
        "T64": gen_s5_v2(cfg["coxeter_eval_n"], cfg["coxeter_eval_T"], seed=6060, kind="coxeter", stride=1,
                         skip_prefix=(8 if cfg["compact"] else 16)),
        "braid_relator": gen_coxeter_braid_test(cfg["coxeter_eval_n"], seed=6061),
    }
    for seed in cfg["seeds"]:
        if check_budget():
            break
        for mname in ("cpqch_mgh", "spinor_so5"):
            if check_budget():
                break
            for L_tr in (cfg["coxeter_L_short"], cfg["coxeter_L_long"]):
                if check_budget():
                    break
                rec = {"model": mname, "seed": seed, "L_train": L_tr}
                t1 = time.time()
                try:
                    model = build_s5_v2_model(mname, V_cox, n_out=120, seed=seed, stride=1,
                                              compact=cfg["compact"]).to(device)
                    lr, wd = _lr_wd_for(mname, stride=1)
                    bs_cox = cfg["s5_bs"] * max(1, cfg["coxeter_L_long"] // L_tr)
                    tr = train_s5_online(model, "coxeter", L_tr, stride=1, steps=cfg["coxeter_steps"],
                                         bs=bs_cox, lr=lr, device=device, seed=seed + 700 + L_tr,
                                         weight_decay=wd, deadline=deadline, group="s5")
                    rec["train"] = tr
                    if tr["time_capped"]:
                        time_capped = True
                        break
                    rec["eval"] = eval_s5_splits(model, cox_evals, device, group="s5")
                    del model
                    if device == "cuda":
                        torch.cuda.empty_cache()
                except Exception as e:
                    rec["error"] = f"{type(e).__name__}: {e}"
                rec["sec"] = round(time.time() - t1, 2)
                res["coxeter_ablation"].append(rec)
                ev_c = {k: v["s5_acc"] for k, v in rec.get("eval", {}).items()}
                print(f"[{time.time() - t0:7.1f}s] [S3c coxt] seed={seed} {mname:12s} L={L_tr:<2d} {ev_c or rec.get('error')}", flush=True)
                flush()
            if time_capped:
                break
        if time_capped:
            break

    # Suite 4: Learned SR-PHA (16k KV+RESET) + Frozen-LLM learned sidecar Transfer (W3)
    # (the exact-generator NA-RATTI 10k identity is an algebraic audit and runs in Suite 0)
    for seed in cfg["sr_pha_seeds"]:
        if check_budget():
            break
        rec = _train_eval_sr_pha_kv(seed, cfg["sr_pha_steps"], cfg["sr_pha_eval_horizons"], device, deadline)
        if rec.get("time_capped"):
            time_capped = True
            break
        res["sr_pha_kv"].append(rec)
        print(f"[{time.time() - t0:7.1f}s] [S4a SRPH] seed={seed} {rec['eval']}", flush=True)
        flush()

    if not check_budget():
        try:
            res["frozen_llm_na_ratti"] = run_frozen_llm_sr_pha_benchmark(
                model_name=(None if cfg["llm_mock"] else args.llm_model),
                horizons=cfg["llm_horizons"],
                n_train_stories=cfg["llm_train_stories"],
                n_eval_stories=cfg["llm_eval_stories"],
                train_steps=cfg["llm_train_steps"],
                device=device,
                seed=0,
                use_mock=cfg["llm_mock"],
            )
            print(f"[{time.time() - t0:7.1f}s] [S4c LLM ] backend={res['frozen_llm_na_ratti']['backend']} "
                  f"surg={res['frozen_llm_na_ratti']['na_ratti_prose_surgery']} "
                  f"neutral_trigger_mass="
                  f"{res['frozen_llm_na_ratti']['neutral_prose_trigger_audit']['max_neutral_trigger_mass']}",
                  flush=True)
        except Exception as e:
            res["frozen_llm_na_ratti"] = {"error": f"{type(e).__name__}: {e}"}
            print(f"[{time.time() - t0:7.1f}s] [S4c LLM ] ERROR: {e}", flush=True)
        flush()

    # Suite 5: Retained v1 Carry & Dyck-d5 Zero-Clamp Sanity Checks
    longs = long_inputs(cfg["audit_n"], seed=4242)
    san_streams = {"ripple_carry": ["add_long"], "dyck2": ["dyck_long", "dyck_deep"]}
    for seed in cfg["sanity_seeds"]:
        if check_budget():
            break
        for tname in ("ripple_carry", "dyck2"):
            if check_budget():
                break
            rec = {"model": "lyap_scan", "task": tname, "seed": seed}
            t1 = time.time()
            try:
                task = make_task(tname, seed, cfg["sanity_n_train"], cfg["sanity_n_eval"])
                model = build_model("lyap_scan", task.vocab, task.n_out, seed,
                                    d_ref=cfg["sanity_d_ref"], n_layers=cfg["sanity_layers"]).to(device)
                rec["params"] = n_params(model)
                tr = train_neural(model, task, cfg["sanity_steps"], cfg["sanity_bs"], 2.5e-3, device, seed,
                                  deadline=deadline)
                rec["train"] = tr
                if tr["time_capped"]:
                    time_capped = True
                    break
                rec["acc"] = evaluate(model, task, device)
                rec["norm_T1024"] = {k: state_norm_audit(model, longs[k], device) for k in san_streams[tname]}
                del model
                if device == "cuda":
                    torch.cuda.empty_cache()
            except Exception as e:
                rec["error"] = f"{type(e).__name__}: {e}"
            rec["sec"] = round(time.time() - t1, 2)
            res["sanity_carry_dyck"].append(rec)
            print(f"[{time.time() - t0:7.1f}s] [S5 sanit] seed={seed} {tname:12s} {rec.get('acc', rec.get('error'))}", flush=True)
            flush()
        if time_capped:
            break

    all_recs = (res["s5_extrapolation"] + res["s6_scaling"] + res["s5_sparse_m8"]
                + res["s5_phase_diagram"] + res["coxeter_ablation"] + res["sr_pha_kv"]
                + res["sanity_carry_dyck"])
    errors = [r for r in all_recs if "error" in r]
    if isinstance(res.get("frozen_llm_na_ratti"), dict) and "error" in res["frozen_llm_na_ratti"]:
        errors.append(res["frozen_llm_na_ratti"])

    complete = (not time_capped) and (args.mode != "smoke") and (len(cfg["seeds"]) >= 3)
    res["summary"] = summarize_v3(res)
    res["verdict"] = verdict_v3(res["summary"], bool(res["audits"]["all_pass"]), complete=complete,
                                time_capped=time_capped, any_errors=bool(errors))
    flush()
    print(f"[verdict] {res['verdict']['verdict']} (provisional={res['verdict']['provisional']}, "
          f"time_capped={time_capped}) elapsed={time.time() - t0:.1f}s -> {out_path}", flush=True)

    if args.mode == "smoke":
        n_exp = (len(cfg["seeds"]) * len(S5_EXTRAP_MODELS)
                 + len(cfg["seeds"]) * len(S6_SCALING_MODELS)
                 + len(cfg["seeds"]) * len(SPARSE_M8_MODELS)
                 + len(cfg["phase_strides"]) * len(cfg["phase_mbetas"])
                 + len(cfg["seeds"]) * 2 * 2
                 + len(cfg["sr_pha_seeds"])
                 + len(cfg["sanity_seeds"]) * 2)
        ok = (res["audits"]["all_pass"] and (not errors) and (not time_capped)
              and (len(all_recs) == n_exp)
              and (res["audits"].get("na_ratti_exact_generator_10k") is not None)
              and (res["frozen_llm_na_ratti"] is not None))
        print(f"[smoke] {'OK' if ok else 'FAIL'} audits={res['audits']['all_pass']} runs={len(all_recs)}/{n_exp} "
              f"errors={len(errors)}", flush=True)
        return 0 if ok else 1
    return 0 if (res["audits"]["all_pass"] and not errors) else 1


if __name__ == "__main__":
    sys.exit(main())
