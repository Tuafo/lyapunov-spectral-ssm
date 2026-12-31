"""Paper-2 Breakthrough Benchmarks on Local RTX 3060 (CUDA) & CPU Smoke Mode.

    CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 python -u experiments/run_paper2_breakthroughs.py --mode smoke --device cpu
    python -u experiments/run_paper2_breakthroughs.py --mode rtx3060 --device cuda --out results/paper2_breakthrough_results.json

ZERO ``.clamp()`` / ``.clip()`` anywhere. Benchmarks both Paper-2 breakthroughs end-to-end:
  1. **Breakthrough 1 — Breaking the ``n!`` Readout Ceiling (Factored Equivariant Object-Slot Probes):**
     - ``FactoredSlotHolonomySSM`` across ``S_5`` (120), ``S_8`` (40,320), ``S_10`` (3.63M), and
       ``S_20`` (2.43 x 10^18 states!!), trained on ``T_train in {16, 24, 32, 48}`` and extrapolated
       zero-shot to ``T = 4,096`` (tracking per-slot accuracy, full-vector exact match, bijection
       rate, and unclamped Halley-Polar FP32 unitary drift).
     - Matched-parameter ``DeltaProduct (n_h=4)`` and ``Gated DeltaNet`` baselines on ``S_10`` and
       ``S_20`` at equal step budget and strictly ``>=`` parameter counts.
  2. **Breakthrough 2 — Unifying ``CPQCH-MGH`` & ``Spinor-SO(5)`` Across Sparse ``m=8`` AND Coxeter ``S_5 (L=16)``:**
     - ``UnifiedCPQCHSSM`` (CE-gated Linear-to-Born Homotopy + multi-scale spectral-diverse init),
     - ``UnifiedSpinorSO5SSM`` (centerless real ``SO(5)`` + ``diverse_init`` + ``per_head_CE`` +
       per-head CE-gated Frobenius loop closure + repulsion),
     - ``UnifiedCPQCHSSM (no homotopy)`` diagnostic ablation on sparse ``m=8`` reproducing the
       quadratic Born saddle.
     Evaluated across 3 seeds on BOTH ``S_5 sparse m=8`` (``T64_m8``, ``T4096_m8``, ``T4096_all``)
     AND ``Coxeter S_5 (L=16)`` (``T64``, ``T512``, ``T4096``, ``braid_relator``).

Writes atomically after every completed seed/model to ``results/paper2_breakthrough_results.json``.
"""

from __future__ import annotations

import argparse
import json
import math
import platform
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from lyapunov_ssm.baselines import n_params  # noqa: E402
from lyapunov_ssm.paper2 import (  # noqa: E402
    FactoredSlotHolonomySSM, UnifiedCPQCHSSM, UnifiedSpinorSO5SSM, build_factored_baseline,
    eval_factored_sn, factored_memory_comparison, gen_sn_factored, slot_factored_mgh_loss, sn_generators,
    train_factored_sn, train_unified_s5,
)
from lyapunov_ssm.scan import blelloch_unitary_scan  # noqa: E402
from lyapunov_ssm.tasks import gen_coxeter_braid_test, gen_s5_v2, s5_generators  # noqa: E402
from lyapunov_ssm.train import eval_s5_splits  # noqa: E402
from lyapunov_ssm.unitary_scan import unitary_drift  # noqa: E402


MODES = {
    "smoke": dict(
        seeds=[0],
        compact=True,
        sn_specs=[
            dict(n=5, T_train=8, steps=3, bs=16, eval_horizons={"T8": (4, 8), "T32": (2, 32)}, baselines=[]),
            dict(n=8, T_train=8, steps=3, bs=16, eval_horizons={"T8": (4, 8), "T32": (2, 32)}, baselines=[]),
            dict(n=10, T_train=8, steps=3, bs=16, eval_horizons={"T8": (4, 8), "T32": (2, 32)},
                 baselines=["deltaproduct_nh4", "gated_deltanet"]),
            dict(n=20, T_train=8, steps=2, bs=8, eval_horizons={"T8": (2, 8), "T32": (2, 32)},
                 baselines=["deltaproduct_nh4", "gated_deltanet"]),
        ],
        sparse_m8_steps=3,
        sparse_m8_bs=16,
        sparse_m8_eval={"T32_m8": (4, 32, 8), "T64_all": (2, 64, 1)},
        coxeter_steps=3,
        coxeter_bs=16,
        coxeter_eval={"T32": (4, 32), "T64": (2, 64)},
        audit_T_s20=64,
        max_minutes=3.0,
    ),
    "rtx3060": dict(
        seeds=[0, 1, 2],
        compact=False,
        sn_specs=[
            dict(n=5, T_train=16, steps=280, bs=64,
                 eval_horizons={"T16": (32, 16), "T512": (8, 512), "T4096": (4, 4096)},
                 baselines=[]),
            dict(n=8, T_train=24, steps=360, bs=64,
                 eval_horizons={"T24": (32, 24), "T512": (8, 512), "T4096": (4, 4096)},
                 baselines=[]),
            dict(n=10, T_train=32, steps=400, bs=64,
                 eval_horizons={"T32": (32, 32), "T512": (8, 512), "T4096": (4, 4096)},
                 baselines=["deltaproduct_nh4", "gated_deltanet"]),
            dict(n=20, T_train=48, steps=500, bs=48,
                 eval_horizons={"T48": (24, 48), "T512": (6, 512), "T4096": (4, 4096)},
                 baselines=["deltaproduct_nh4", "gated_deltanet"]),
        ],
        sparse_m8_steps=1100,
        sparse_m8_bs=128,
        sparse_m8_eval={"T64_m8": (64, 64, 8), "T4096_m8": (4, 4096, 8), "T4096_all": (4, 4096, 1)},
        coxeter_steps=850,
        coxeter_bs=96,
        coxeter_eval={"T64": (64, 64), "T512": (16, 512), "T4096": (4, 4096)},
        audit_T_s20=4096,
        max_minutes=60.0,
    ),
}


def _git_head() -> str | None:
    try:
        out = subprocess.check_output(
            ["git", "-C", str(REPO), "rev-parse", "--short", "HEAD"],
            stderr=subprocess.DEVNULL, text=True,
        ).strip()
        return out or None
    except Exception:
        return None


def _agg(vals: list[float]) -> dict[str, float | int]:
    return {"mean": round(float(np.mean(vals)), 2), "std": round(float(np.std(vals)), 2), "n": len(vals)}


@torch.no_grad()
def paper2_theorem_audits(audit_T_s20: int = 4096) -> dict:
    """Device-independent mathematical audits for Breakthrough 1 & Breakthrough 2."""
    torch.manual_seed(2026)
    out: dict = {}

    # 1. Exact Wreath-Product U(1) wr S_n gauge invariance & unistochastic doubly-stochastic audit
    wreath_errs: dict[str, float] = {}
    unistoch_errs: dict[str, float] = {}
    adj_equiv_errs: dict[str, float] = {}
    for n in (5, 10, 20):
        m = FactoredSlotHolonomySSM(n_slots=n, vocab=n + 1, n_heads=2, eval_chunk_size=128)
        m.eval()
        x = torch.randint(0, n + 1, (2, 12))
        P = blelloch_unitary_scan(m.vocab_transitions()[x])
        B_fr = m.probe_frame()  # [K, n, n]
        W = m.slot_transport(P)
        lg_base, pk_base = m.slot_logits_from_W(W)

        # Random left & right diagonal torus gauge transformations D_L, D_R in U(1)^n (per step & head!)
        ph_L = torch.rand(2, 12, 2, n) * (2.0 * math.pi)
        ph_R = torch.rand(2, 12, 2, n) * (2.0 * math.pi)
        D_L = torch.diag_embed(torch.complex(torch.cos(ph_L), torch.sin(ph_L)))
        D_R = torch.diag_embed(torch.complex(torch.cos(ph_R), torch.sin(ph_R)))
        P_gauged = (B_fr @ D_L @ B_fr.mH) @ P @ (B_fr @ D_R @ B_fr.mH)
        lg_gauged, _ = m.slot_logits_from_W(m.slot_transport(P_gauged))
        wreath_errs[f"S_{n}"] = float((lg_gauged - lg_base).abs().max())

        # Unistochastic row & column sums == 1.0 identically
        mag2 = W.real.pow(2) + W.imag.pow(2)
        row_err = float((mag2.sum(dim=-1) - 1.0).abs().max())
        col_err = float((mag2.sum(dim=-2) - 1.0).abs().max())
        unistoch_errs[f"S_{n}"] = max(row_err, col_err)

        # Exact equivalence with explicit Hermitian adjoint transport Tr(Q_j^H P Q_i P^H)
        if n <= 10:
            tau = float(torch.nn.functional.softplus(m.raw_tau) + 1.0)
            p_fast = pk_base / tau
            p_explicit = m.adjoint_slot_probabilities_explicit(P)
            adj_equiv_errs[f"S_{n}"] = float((p_fast - p_explicit).abs().max())

    out["wreath_product_gauge_invariance"] = {
        "max_abs_diff": wreath_errs,
        "unistochastic_sum_err": unistoch_errs,
        "explicit_adjoint_equiv_err": adj_equiv_errs,
        "pass": (
            max(wreath_errs.values()) < 1e-4
            and max(unistoch_errs.values()) < 1e-5
            and max(adj_equiv_errs.values()) < 1e-5
        ),
    }

    # 2. Exact analytical readout compression table (S_5 .. S_20)
    out["memory_scaling"] = {f"S_{n}": factored_memory_comparison(n, K=4) for n in (5, 8, 10, 20)}

    # 3. Unclamped Halley-Polar S_20 drift audit at T = audit_T_s20
    m20 = FactoredSlotHolonomySSM(n_slots=20, vocab=21, n_heads=2, eval_chunk_size=128)
    m20.eval()
    m20.track_audit = True
    m20.reset_audit()
    x20 = torch.randint(0, 21, (1, audit_T_s20))
    _ = m20(x20)
    dr20 = float(m20.max_unitary_drift)
    nrm20 = float(m20.max_state_norm)
    out["s20_halley_polar_drift"] = {
        "T": int(audit_T_s20),
        "max_unitary_drift": dr20,
        "max_state_norm": nrm20,
        "pass": math.isfinite(dr20) and dr20 < 1e-4 and math.isfinite(nrm20),
    }

    # 4. Breakthrough 2 PU(4) eval invariance (incl. -I_4 Z_2 twist) & SO(5) det == +1 audit
    u_cpq = UnifiedCPQCHSSM(vocab=6, n_out=120, n_heads=4, b=4)
    u_cpq.eval()
    x5 = torch.randint(0, 6, (2, 16))
    P5 = blelloch_unitary_scan(u_cpq.vocab_transitions()[x5])
    phi = torch.rand(2, 16, 4, 1, 1) * (2.0 * math.pi)
    P5_rot = torch.complex(torch.cos(phi), torch.sin(phi)) * P5
    lg1, _ = u_cpq.logits_from_P(P5)
    lg2, _ = u_cpq.logits_from_P(P5_rot)
    lg_neg, _ = u_cpq.logits_from_P(-P5)
    pu4_diff = float((lg1 - lg2).abs().max())
    z2_diff = float((lg1 - lg_neg).abs().max())

    u_so5 = UnifiedSpinorSO5SSM(vocab=6, n_out=120, n_heads=4, b=5)
    Q5 = u_so5.vocab_transitions()
    det_err = float((torch.linalg.det(Q5) - 1.0).abs().max())
    so5_dr = unitary_drift(Q5.unsqueeze(0))
    out["unified_eval_invariance_and_so5"] = {
        "unified_cpqch_eval_gamma_min": float(u_cpq.homotopy_gamma().min()),
        "unified_cpqch_pu4_max_abs_diff": pu4_diff,
        "unified_cpqch_z2_minus_I_diff": z2_diff,
        "unified_so5_det_minus_1_err": det_err,
        "unified_so5_unitary_drift": so5_dr,
        "pass": (pu4_diff < 1e-4 and z2_diff < 1e-4 and det_err < 1e-5 and so5_dr < 1e-5),
    }
    out["all_pass"] = all(v["pass"] for k, v in out.items() if isinstance(v, dict) and "pass" in v)
    return out


def summarize_paper2(res: dict) -> dict:
    """Aggregate Breakthrough 1 (S_5..S_20) and Breakthrough 2 (sparse m=8 + Coxeter L=16) results."""
    summary: dict = {}

    # Breakthrough 1 aggregation: group -> model -> horizon -> stats
    b1: dict = {}
    for r in res.get("breakthrough1_factored_sn", []):
        if "error" in r:
            continue
        gkey = f"S_{r['n']}"
        m = r["model"]
        entry = b1.setdefault(gkey, {}).setdefault(m, {"params": r.get("params"), "horizons": {}})
        for hz, ev in (r.get("eval") or {}).items():
            hd = entry["horizons"].setdefault(
                hz, {"slot_acc": [], "exact_acc": [], "bijection_rate": [], "drift": [], "finite": []},
            )
            hd["slot_acc"].append(float(ev["slot_acc"]))
            hd["exact_acc"].append(float(ev["exact_acc"]))
            hd["bijection_rate"].append(float(ev["bijection_rate"]))
            if ev.get("max_unitary_drift") is not None:
                hd["drift"].append(float(ev["max_unitary_drift"]))
            hd["finite"].append(bool(ev.get("finite", True)))

    summary["breakthrough1_factored_sn"] = {
        gkey: {
            m: {
                "params": entry["params"],
                **{
                    hz: {
                        "slot_acc": _agg(hd["slot_acc"]),
                        "exact_acc": _agg(hd["exact_acc"]),
                        "bijection_rate": _agg(hd["bijection_rate"]),
                        "max_unitary_drift": max(hd["drift"]) if hd["drift"] else None,
                        "all_finite": all(hd["finite"]),
                    }
                    for hz, hd in entry["horizons"].items()
                },
            }
            for m, entry in models.items()
        }
        for gkey, models in b1.items()
    }

    # Breakthrough 2 aggregation: regime -> model -> horizon -> stats
    b2: dict = {}
    for r in res.get("breakthrough2_unification", []):
        if "error" in r:
            continue
        reg = r["regime"]
        m = r["model"]
        entry = b2.setdefault(reg, {}).setdefault(m, {"params": r.get("params"), "horizons": {}})
        for hz, ev in (r.get("eval") or {}).items():
            hd = entry["horizons"].setdefault(hz, {"s5_acc": [], "parity_acc": [], "drift": [], "finite": []})
            hd["s5_acc"].append(float(ev["s5_acc"]))
            hd["parity_acc"].append(float(ev["parity_acc"]))
            if ev.get("max_unitary_drift") is not None:
                hd["drift"].append(float(ev["max_unitary_drift"]))
            hd["finite"].append(bool(ev.get("finite", True)))

    summary["breakthrough2_unification"] = {
        reg: {
            m: {
                "params": entry["params"],
                **{
                    hz: {
                        "s5_acc": _agg(hd["s5_acc"]),
                        "parity_acc": _agg(hd["parity_acc"]),
                        "max_unitary_drift": max(hd["drift"]) if hd["drift"] else None,
                        "all_finite": all(hd["finite"]),
                    }
                    for hz, hd in entry["horizons"].items()
                },
            }
            for m, entry in models.items()
        }
        for reg, models in b2.items()
    }

    # Paper-1 reference baseline numbers (from frozen main e6c2a1f results/kill_test_v5_results.json)
    summary["paper1_main_reference"] = {
        "commit": "e6c2a1f",
        "s5_sparse_m8_T64_m8": {
            "cpqch_mgh": {"mean": 36.2, "std": 45.13, "n": 3},
            "spinor_so5": {"mean": 100.0, "std": 0.0, "n": 3},
        },
        "coxeter_s5_L16_T64": {
            "cpqch_mgh": {"mean": 100.0, "std": 0.0, "n": 3},
            "spinor_so5": {"mean": 42.58, "std": 11.87, "n": 3},
        },
    }
    return summary


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Paper-2 Breakthroughs Benchmark Runner")
    ap.add_argument("--mode", choices=list(MODES), default="smoke")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--seeds", default=None)
    ap.add_argument("--max-minutes", type=float, default=None)
    ap.add_argument("--out", default=None)
    args = ap.parse_args(argv)

    cfg = json.loads(json.dumps(MODES[args.mode]))
    if args.seeds:
        cfg["seeds"] = [int(s) for s in args.seeds.split(",")]
    if args.max_minutes is not None:
        cfg["max_minutes"] = float(args.max_minutes)

    device = ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
    if device == "cpu":
        torch.set_num_threads(min(4, torch.get_num_threads()))

    default_name = "paper2_breakthrough_smoke.json" if args.mode == "smoke" else "paper2_breakthrough_results.json"
    out_path = Path(args.out or (REPO / "results" / default_name))
    out_path.parent.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    deadline = t0 + 60.0 * float(cfg["max_minutes"])
    time_capped = False

    def check_budget() -> bool:
        nonlocal time_capped
        if time_capped or time.time() >= deadline:
            time_capped = True
            return True
        return False

    res: dict = {
        "meta": {
            "version": "paper2_v1",
            "title": "Paper-2 Breakthroughs: Factored Equivariant Object-Slot Probes (S_5..S_20) & Unified Holonomy Scans",
            "utc": datetime.now(timezone.utc).isoformat(),
            "mode": args.mode,
            "device": device,
            "torch": torch.__version__,
            "python": platform.python_version(),
            "gpu": torch.cuda.get_device_name(0) if device == "cuda" else None,
            "git_commit": _git_head(),
        },
        "config": cfg,
        "audits": None,
        "breakthrough1_factored_sn": [],
        "breakthrough2_unification": [],
    }

    def flush() -> None:
        res["elapsed_sec"] = round(time.time() - t0, 2)
        res["summary"] = summarize_paper2(res)
        tmp = out_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(res, indent=1, default=str), encoding="utf-8")
        tmp.replace(out_path)

    # Suite 0: Mathematical & Theorem Audits
    res["audits"] = paper2_theorem_audits(audit_T_s20=int(cfg["audit_T_s20"]))
    print(f"[{time.time() - t0:6.1f}s] [audits] all_pass={res['audits']['all_pass']}", flush=True)
    flush()

    compact = bool(cfg["compact"])

    # ============================================================================================
    # Suite 1 (Breakthrough 1): S_5, S_8, S_10, S_20 Factored Slot Probes vs Matched Baselines
    # ============================================================================================
    for spec in cfg["sn_specs"]:
        if check_budget():
            break
        n = int(spec["n"])
        T_tr = int(spec["T_train"])
        steps = int(spec["steps"])
        bs = int(spec["bs"])
        V = len(sn_generators(n, "trans_ncyc"))
        K_heads = 2 if compact else 4
        eval_splits = {
            hz: gen_sn_factored(n, n_ev, T_ev, seed=9100 + 37 * n + T_ev, kind="trans_ncyc", stride=1)
            for hz, (n_ev, T_ev) in spec["eval_horizons"].items()
        }

        # Determine FactoredSlotHolonomySSM param count as baseline floor
        ref_params = n_params(FactoredSlotHolonomySSM(n_slots=n, vocab=V, n_heads=K_heads))
        models_to_run = ["factored_slot_holonomy"] + list(spec["baselines"])

        for mname in models_to_run:
            for seed in cfg["seeds"]:
                if check_budget():
                    break
                rec: dict = {
                    "n": n,
                    "n_states_sci": f"{float(math.factorial(n)):.3e}",
                    "model": mname,
                    "seed": int(seed),
                    "T_train": T_tr,
                    "step_budget": steps,
                }
                t1 = time.time()
                try:
                    if mname == "factored_slot_holonomy":
                        torch.manual_seed(seed)
                        model: torch.nn.Module = FactoredSlotHolonomySSM(
                            n_slots=n, vocab=V, n_heads=K_heads, beta_init=0.40,
                            tau_init=16.0, eval_chunk_size=128,
                        ).to(device)
                        rec["params"] = n_params(model)
                        rec["arch_meta"] = {"n_heads": K_heads, "b_dim": n, "readout": "factored_slot_born"}
                        tr = train_factored_sn(
                            model, n, T_tr, steps=steps, bs=bs, lr=0.04, device=device, seed=seed,
                            weight_decay=0.0, mgh_weight=8.0, stab_weight=0.5, mono_weight=0.5,
                            deadline=deadline,
                        )
                    else:
                        n_layers = 1 if compact else 2
                        min_d = 16 if compact else 32
                        model, meta = build_factored_baseline(
                            mname, n_slots=n, vocab=V, target_params=ref_params,
                            seed=seed, n_layers=n_layers, min_d=min_d,
                        )
                        model = model.to(device)
                        rec["params"] = meta["params"]
                        rec["arch_meta"] = meta
                        tr = train_factored_sn(
                            model, n, T_tr, steps=steps, bs=bs, lr=2.5e-3, device=device, seed=seed,
                            weight_decay=0.01, mgh_weight=0.0, deadline=deadline,
                        )
                    rec["train"] = tr
                    if tr["time_capped"]:
                        time_capped = True
                        break
                    rec["eval"] = eval_factored_sn(model, eval_splits, n_slots=n, device=device, bs=16, long_bs=2)
                    del model
                    if device == "cuda":
                        torch.cuda.empty_cache()
                except Exception as e:
                    rec["error"] = f"{type(e).__name__}: {e}"
                rec["sec"] = round(time.time() - t1, 2)
                res["breakthrough1_factored_sn"].append(rec)
                ev_str = {k: f"{v['slot_acc']}/{v['exact_acc']}" for k, v in (rec.get("eval") or {}).items()}
                dr_last = (
                    list(rec["eval"].values())[-1].get("max_unitary_drift")
                    if rec.get("eval") else None
                )
                print(
                    f"[{time.time() - t0:6.1f}s] [B1 S_{n:2d}] seed={seed} {mname:22s} "
                    f"params={rec.get('params')} slot/exact={ev_str} drift={dr_last}",
                    flush=True,
                )
                flush()

    # ============================================================================================
    # Suite 2 (Breakthrough 2): Unified Sparse m=8 + Coxeter S_5 (L=16 -> T=4,096) across 3 seeds
    # ============================================================================================
    V_s5 = len(s5_generators("trans_5cyc"))
    V_cox = len(s5_generators("coxeter"))
    K_u = 2 if compact else 8

    sparse_evals = {
        hz: gen_s5_v2(n_ev, T_ev, seed=9800 + T_ev + 13 * st_ev, kind="trans_5cyc", stride=st_ev)
        for hz, (n_ev, T_ev, st_ev) in cfg["sparse_m8_eval"].items()
    }
    cox_evals = {
        hz: gen_s5_v2(n_ev, T_ev, seed=9400 + T_ev, kind="coxeter", stride=1)
        for hz, (n_ev, T_ev) in cfg["coxeter_eval"].items()
    }
    cox_evals["braid_relator"] = gen_coxeter_braid_test(32 if not compact else 8, seed=9499)

    b2_jobs = [
        # (regime, model_name, vocab, steps, bs, gen_fn, eval_splits)
        (
            "s5_sparse_m8", "unified_cpqch_homotopy", V_s5, int(cfg["sparse_m8_steps"]), int(cfg["sparse_m8_bs"]),
            lambda bs, rng: gen_s5_v2(bs, 32, rng, kind="trans_5cyc", stride=8),
            sparse_evals,
        ),
        (
            "coxeter_s5_L16", "unified_cpqch_homotopy", V_cox, int(cfg["coxeter_steps"]), int(cfg["coxeter_bs"]),
            lambda bs, rng: gen_s5_v2(bs, 16, rng, kind="coxeter", stride=1),
            cox_evals,
        ),
        (
            "s5_sparse_m8", "unified_spinor_so5", V_s5, int(cfg["sparse_m8_steps"]), int(cfg["sparse_m8_bs"]),
            lambda bs, rng: gen_s5_v2(bs, 32, rng, kind="trans_5cyc", stride=8),
            sparse_evals,
        ),
        (
            "coxeter_s5_L16", "unified_spinor_so5", V_cox, int(cfg["coxeter_steps"]), int(cfg["coxeter_bs"]),
            lambda bs, rng: gen_s5_v2(bs, 16, rng, kind="coxeter", stride=1),
            cox_evals,
        ),
        # Diagnostic ablation: disable Linear-to-Born homotopy on sparse m=8 to confirm Born saddle!
        (
            "s5_sparse_m8", "ablation_cpqch_no_homotopy", V_s5, int(cfg["sparse_m8_steps"]), int(cfg["sparse_m8_bs"]),
            lambda bs, rng: gen_s5_v2(bs, 32, rng, kind="trans_5cyc", stride=8),
            sparse_evals,
        ),
    ]

    for regime, mname, vocab, steps, bs, gfn, ev_splits in b2_jobs:
        for seed in cfg["seeds"]:
            if check_budget():
                break
            rec = {
                "regime": regime,
                "model": mname,
                "seed": int(seed),
                "step_budget": steps,
            }
            t1 = time.time()
            try:
                torch.manual_seed(seed)
                if mname == "unified_cpqch_homotopy":
                    model = UnifiedCPQCHSSM(
                        vocab=vocab, n_out=120, n_heads=K_u, b=4,
                        beta_low=0.25, beta_high=1.2, hom_alpha=1.5, use_homotopy=True, eval_chunk_size=128,
                    ).to(device)
                    lr = 3.0e-2
                elif mname == "ablation_cpqch_no_homotopy":
                    model = UnifiedCPQCHSSM(
                        vocab=vocab, n_out=120, n_heads=K_u, b=4,
                        beta_low=0.25, beta_high=1.2, hom_alpha=1.5, use_homotopy=False, eval_chunk_size=128,
                    ).to(device)
                    lr = 3.0e-2
                else:
                    model = UnifiedSpinorSO5SSM(
                        vocab=vocab, n_out=120, n_heads=K_u, b=5,
                        beta_low=0.25, beta_high=1.0, eval_chunk_size=128,
                    ).to(device)
                    lr = 3.2e-2
                rec["params"] = n_params(model)
                tr = train_unified_s5(
                    model, gfn, steps=steps, bs=bs, lr=lr, device=device, seed=seed,
                    mgh_weight=12.0, deadline=deadline,
                )
                rec["train"] = tr
                if tr["time_capped"]:
                    time_capped = True
                    break
                rec["eval"] = eval_s5_splits(model, ev_splits, device=device, group="s5")
                del model
                if device == "cuda":
                    torch.cuda.empty_cache()
            except Exception as e:
                rec["error"] = f"{type(e).__name__}: {e}"
            rec["sec"] = round(time.time() - t1, 2)
            res["breakthrough2_unification"].append(rec)
            ev_s = {k: v["s5_acc"] for k, v in (rec.get("eval") or {}).items()}
            print(
                f"[{time.time() - t0:6.1f}s] [B2 {regime:14s}] seed={seed} {mname:26s} {ev_s}",
                flush=True,
            )
            flush()

    all_recs = res["breakthrough1_factored_sn"] + res["breakthrough2_unification"]
    any_errors = any("error" in r for r in all_recs)
    res["complete"] = bool((not time_capped) and (not any_errors) and res["audits"]["all_pass"])
    res["time_capped"] = bool(time_capped)
    res["any_errors"] = bool(any_errors)
    flush()
    print(
        f"[DONE] complete={res['complete']} time_capped={time_capped} any_errors={any_errors} "
        f"elapsed={res['elapsed_sec']}s -> {out_path}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
