"""Paper-2 Extended Live RTX 3060 Benchmark: Ultra-Long S_20 (T=16,384 x 32 traj),
Multi-Variable Register Program-State Execution (n=12, 20), & Homotopy Trajectory Telemetry.

    CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 python -u experiments/run_program_state_benchmark.py --mode smoke --device cpu
    python -u experiments/run_program_state_benchmark.py --mode rtx3060 --device cuda --out results/paper2_program_and_s20_results.json

ZERO ``.clamp()`` / ``.clip()`` anywhere. Preserves ``results/paper2_breakthrough_results.json`` untouched
and writes atomically after every completed seed/model to ``results/paper2_program_and_s20_results.json``.

Suites:
  0. Mathematical audits for ``FactoredSRPHA`` (wreath-product gauge invariance, exact identity reset
     under arbitrary random probe frames ``B_k in U(n)``, chunked vs full scan equivalence, exact binary
     Sparsemax gate endpoints ``{0.0, 1.0}``, and Causal Transformer factored baseline parity).
  1. Ultra-Long ``S_20`` Stress Test (3 seeds x 32 trajectories x ``T=16,384`` = ``524,288`` step
     predictions/seed, ``1,572,864`` total step predictions) + controlled retracted vs unretracted
     Halley-Polar FP32 drift sweep across ``T in {64, 256, 1024, 4096, 8192, 16384}``.
  2. Real Algorithmic Multi-Variable Pointer & Register Program-State Execution (``n=12`` and ``n=20``
     named registers executing ``SWAP``, ``ROTATE_WINDOW``, 4x ``NOOP`` filler, and irreversible
     ``RESET_SCOPE`` opcodes at ``T_train=48 -> T_eval=4,096`` across 3 seeds), comparing strictly
     unclamped ``FactoredSRPHA`` (+ pure-unitary ``FactoredSlotHolonomySSM`` reset-ablation) against
     parameter-matched ``DeltaProduct (n_h=4)``, ``Gated DeltaNet``, and ``Causal Transformer``.
  3. Live CE-Gated Homotopy Trajectory Telemetry (``gamma_k(t) -> 1.0`` vs ``use_homotopy=False``) on
     ``S_5 sparse m=8`` across 3 seeds (logging every 25 steps for exact convergence curves).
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
    FactoredSRPHA, FactoredSlotHolonomySSM, UnifiedCPQCHSSM, build_factored_baseline,
    eval_factored_program, gen_program_state, gen_sn_factored, program_state_opcodes, sn_generators,
    train_factored_program, train_factored_sn, train_unified_s5,
)
from lyapunov_ssm.scan import blelloch_unitary_scan  # noqa: E402
from lyapunov_ssm.tasks import gen_s5_v2, s5_generators  # noqa: E402
from lyapunov_ssm.train import eval_s5_splits  # noqa: E402


MODES = {
    "smoke": dict(
        seeds=[0],
        compact=True,
        s20_steps=3,
        s20_bs=8,
        s20_T_train=8,
        s20_stress_traj=2,
        s20_stress_T=32,
        s20_drift_horizons=[16, 32],
        s20_drift_traj=1,
        prog_specs=[
            dict(
                n=6, T_train=12, steps=3, bs=8, p_reset_train=0.08, p_noop=0.30,
                eval_horizons={
                    "T12_id": (4, 12, 0.08),
                    "T32_scoped": (2, 32, 0.05),
                    "T32_persistent": (2, 32, 0.0),
                },
            ),
        ],
        homotopy_steps=4,
        homotopy_bs=16,
        homotopy_log_every=2,
        homotopy_eval={"T32_m8": (4, 32, 8), "T64_all": (2, 64, 1)},
        max_minutes=3.0,
    ),
    "rtx3060": dict(
        seeds=[0, 1, 2],
        compact=False,
        s20_steps=500,
        s20_bs=48,
        s20_T_train=48,
        s20_stress_traj=32,
        s20_stress_T=16384,
        s20_drift_horizons=[64, 256, 1024, 4096, 8192, 16384],
        s20_drift_traj=4,
        prog_specs=[
            dict(
                n=12, T_train=48, steps=600, bs=48, p_reset_train=0.04, p_noop=0.30,
                eval_horizons={
                    "T48_id": (24, 48, 0.04),
                    "T512_scoped": (8, 512, 0.01),
                    "T4096_scoped": (8, 4096, 0.005),
                    "T4096_persistent": (8, 4096, 0.0),
                },
            ),
            dict(
                n=20, T_train=48, steps=700, bs=48, p_reset_train=0.04, p_noop=0.30,
                eval_horizons={
                    "T48_id": (24, 48, 0.04),
                    "T512_scoped": (8, 512, 0.01),
                    "T4096_scoped": (8, 4096, 0.005),
                    "T4096_persistent": (8, 4096, 0.0),
                },
            ),
        ],
        homotopy_steps=1100,
        homotopy_bs=128,
        homotopy_log_every=25,
        homotopy_eval={"T64_m8": (64, 64, 8), "T4096_m8": (4, 4096, 8), "T4096_all": (4, 4096, 1)},
        max_minutes=75.0,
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
def program_and_s20_audits() -> dict:
    """Device-independent mathematical audits for FactoredSRPHA & factored baselines."""
    torch.manual_seed(20261)
    out: dict = {}

    wreath_errs: dict[str, float] = {}
    reset_id_errs: dict[str, float] = {}
    chunk_equiv_errs: dict[str, float] = {}
    for n in (12, 20):
        spec = program_state_opcodes(n)
        V, rst_id = spec["vocab"], spec["reset_id"]
        m = FactoredSRPHA(n_slots=n, vocab=V, n_heads=2, eval_chunk_size=16)
        # Set binary gates explicitly on a copy to audit exact mathematical identities
        m.raw_r.fill_(-2.0)
        m.raw_r[rst_id].fill_(2.0)
        m.eval()

        # 1. Exact binary Sparsemax gate endpoints {0.0, 1.0}
        r_voc = m.vocab_reset_gates()
        assert float(r_voc[rst_id].min()) == 1.0
        non_mask = torch.ones(V, dtype=torch.bool)
        non_mask[rst_id] = False
        assert float(r_voc[non_mask].max()) == 0.0

        # 2. Exact identity reset under arbitrary random orthonormal probe frame B_k in U(n):
        #    When token is RESET_SCOPE, P_t == I_n => W_t = B_k^H I_n B_k == I_n => |W_t|^2 == I_n
        x_mix = torch.randint(0, V, (2, 24))
        x_mix[:, 11] = rst_id
        x_mix[:, 19] = rst_id
        lg_full = m(x_mix)  # chunked eval (eval_chunk_size=16)
        m.eval_chunk_size = 128
        lg_unchunked = m(x_mix)
        chunk_equiv_errs[f"n{n}"] = float((lg_full - lg_unchunked).abs().max())

        tau = float(torch.nn.functional.softplus(m.raw_tau) + 1.0)
        p_at_rst = lg_unchunked[:, [11, 19]] / tau  # [2, 2, n, n]
        eye_n = torch.eye(n).view(1, 1, n, n).expand_as(p_at_rst)
        reset_id_errs[f"n{n}"] = float((p_at_rst - eye_n).abs().max())

        # 3. Exact wreath-product U(1) wr S_n gauge invariance on non-reset holonomy segments
        x_nr = torch.randint(0, V - 1, (2, 10))
        P = blelloch_unitary_scan(m.vocab_transitions()[x_nr])
        B_fr = m.probe_frame()
        ph_L = torch.rand(2, 10, 2, n) * (2.0 * math.pi)
        ph_R = torch.rand(2, 10, 2, n) * (2.0 * math.pi)
        D_L = torch.diag_embed(torch.complex(torch.cos(ph_L), torch.sin(ph_L)))
        D_R = torch.diag_embed(torch.complex(torch.cos(ph_R), torch.sin(ph_R)))
        P_gauged = (B_fr @ D_L @ B_fr.mH) @ P @ (B_fr @ D_R @ B_fr.mH)
        lg_a, _ = m.slot_logits_from_W(m.slot_transport(P))
        lg_b, _ = m.slot_logits_from_W(m.slot_transport(P_gauged))
        wreath_errs[f"n{n}"] = float((lg_a - lg_b).abs().max())

    # 4. Causal Transformer factored baseline parity check
    ct_m, ct_meta = build_factored_baseline("causal_transformer", n_slots=12, vocab=22, target_params=25000, seed=0)
    ct_out = ct_m(torch.randint(0, 22, (2, 16)))
    ct_ok = ct_out.shape == (2, 16, 12, 12) and bool(torch.isfinite(ct_out).all()) and ct_meta["params"] >= 25000

    out["factored_srpha_invariance_and_reset"] = {
        "wreath_gauge_max_abs_diff": wreath_errs,
        "identity_reset_max_abs_err": reset_id_errs,
        "chunked_vs_full_max_abs_diff": chunk_equiv_errs,
        "causal_transformer_audit_pass": bool(ct_ok),
        "pass": (
            max(wreath_errs.values()) < 1e-4
            and max(reset_id_errs.values()) < 1e-5
            and max(chunk_equiv_errs.values()) < 1e-4
            and ct_ok
        ),
    }
    out["all_pass"] = bool(out["factored_srpha_invariance_and_reset"]["pass"])
    return out


@torch.no_grad()
def _eval_s20_drift_curve(
    model: FactoredSlotHolonomySSM,
    horizons: list[int],
    n_traj: int,
    device: str,
    seed_offset: int,
) -> dict[str, dict[str, dict]]:
    """Measure controlled retracted (Halley-Polar C=128) vs unretracted FP32 drift across T=64..16,384."""
    model.eval()
    curves: dict[str, dict[str, dict]] = {"retracted": {}, "unretracted": {}}
    orig_retract = model.retract
    for T_ev in horizons:
        x_ev, y_ev, m_ev = gen_sn_factored(20, n_traj, T_ev, seed=seed_offset + T_ev, kind="trans_ncyc", stride=1)
        splits = {f"T{T_ev}": (x_ev, y_ev, m_ev)}
        for mode_key, flag in (("retracted", True), ("unretracted", False)):
            model.retract = flag
            ev = eval_factored_program(model, splits, n_slots=20, device=device, bs=4, long_bs=2)[f"T{T_ev}"]
            curves[mode_key][f"T{T_ev}"] = {
                "T": int(T_ev),
                "exact_acc": ev["exact_acc"],
                "slot_acc": ev["slot_acc"],
                "max_unitary_drift": ev["max_unitary_drift"],
                "max_state_norm": ev["max_state_norm"],
                "finite": ev["finite"],
            }
    model.retract = orig_retract
    return curves


def summarize_results(res: dict) -> dict:
    summary: dict = {}

    # 1. S_20 Ultra-Long Stress Test summary
    s20_recs = [r for r in res.get("s20_ultralong_stress", []) if "error" not in r]
    if s20_recs:
        stress_key = f"T{res['config']['s20_stress_T']}_{res['config']['s20_stress_traj']}traj"
        s_slot, s_exact, s_final, s_bij, s_dr, s_steps = [], [], [], [], [], 0
        drift_agg: dict[str, dict[str, list[float]]] = {"retracted": {}, "unretracted": {}}
        drift_acc_agg: dict[str, dict[str, list[float]]] = {"retracted": {}, "unretracted": {}}
        for r in s20_recs:
            ev = (r.get("stress_eval") or {}).get(stress_key)
            if ev:
                s_slot.append(float(ev["slot_acc"]))
                s_exact.append(float(ev["exact_acc"]))
                s_final.append(float(ev["final_exact_acc"]))
                s_bij.append(float(ev["bijection_rate"]))
                if ev.get("max_unitary_drift") is not None:
                    s_dr.append(float(ev["max_unitary_drift"]))
                s_steps += int(ev.get("n_step_predictions", 0))
            dc = r.get("drift_curve") or {}
            for mk in ("retracted", "unretracted"):
                for tk, dv in (dc.get(mk) or {}).items():
                    if dv.get("max_unitary_drift") is not None:
                        drift_agg[mk].setdefault(tk, []).append(float(dv["max_unitary_drift"]))
                    drift_acc_agg[mk].setdefault(tk, []).append(float(dv["exact_acc"]))
        summary["s20_ultralong_stress"] = {
            "stress_key": stress_key,
            "params": s20_recs[0].get("params"),
            "n_seeds": len(s20_recs),
            "n_trajectories_per_seed": int(res["config"]["s20_stress_traj"]),
            "T": int(res["config"]["s20_stress_T"]),
            "step_predictions_per_seed": int(res["config"]["s20_stress_traj"]) * int(res["config"]["s20_stress_T"]),
            "total_step_predictions_all_seeds": int(s_steps),
            "total_slot_predictions_all_seeds": int(s_steps * 20),
            "slot_acc": _agg(s_slot) if s_slot else None,
            "exact_acc": _agg(s_exact) if s_exact else None,
            "final_exact_acc": _agg(s_final) if s_final else None,
            "bijection_rate": _agg(s_bij) if s_bij else None,
            "max_unitary_drift": max(s_dr) if s_dr else None,
            "mean_unitary_drift": float(np.mean(s_dr)) if s_dr else None,
            "drift_curve": {
                mk: {
                    tk: {
                        "mean_drift": float(np.mean(vals)),
                        "max_drift": float(np.max(vals)),
                        "std_drift": float(np.std(vals)),
                        "exact_acc": _agg(drift_acc_agg[mk][tk]),
                        "n": len(vals),
                    }
                    for tk, vals in dmap.items()
                }
                for mk, dmap in drift_agg.items()
            },
        }

    # 2. Multi-Register Program-State Execution summary
    prog_agg: dict = {}
    for r in res.get("program_state_execution", []):
        if "error" in r:
            continue
        nkey = f"n{r['n']}"
        m = r["model"]
        entry = prog_agg.setdefault(nkey, {}).setdefault(
            m, {"params": r.get("params"), "vocab": r.get("vocab"), "horizons": {}, "reset_audits": []},
        )
        rga = (r.get("train") or {}).get("reset_gate_audit")
        if rga:
            entry["reset_audits"].append(rga)
        for hz, ev in (r.get("eval") or {}).items():
            hd = entry["horizons"].setdefault(
                hz,
                {
                    "slot_acc": [], "exact_acc": [], "final_exact_acc": [],
                    "pointer_query_acc": [], "bijection_rate": [], "drift": [], "finite": [],
                },
            )
            hd["slot_acc"].append(float(ev["slot_acc"]))
            hd["exact_acc"].append(float(ev["exact_acc"]))
            hd["final_exact_acc"].append(float(ev["final_exact_acc"]))
            hd["pointer_query_acc"].append(float(ev["pointer_query_acc"]))
            hd["bijection_rate"].append(float(ev["bijection_rate"]))
            if ev.get("max_unitary_drift") is not None:
                hd["drift"].append(float(ev["max_unitary_drift"]))
            hd["finite"].append(bool(ev.get("finite", True)))

    summary["program_state_execution"] = {
        nkey: {
            m: {
                "params": entry["params"],
                "vocab": entry["vocab"],
                "reset_gate_summary": (
                    {
                        "reset_token_min": min(a["reset_token_min"] for a in entry["reset_audits"]),
                        "non_reset_max": max(a["non_reset_max"] for a in entry["reset_audits"]),
                        "exact_binary_heads_total": sum(a["exact_binary_heads"] for a in entry["reset_audits"]),
                        "total_heads": sum(a["n_heads"] for a in entry["reset_audits"]),
                    }
                    if entry["reset_audits"] else None
                ),
                **{
                    hz: {
                        "slot_acc": _agg(hd["slot_acc"]),
                        "exact_acc": _agg(hd["exact_acc"]),
                        "final_exact_acc": _agg(hd["final_exact_acc"]),
                        "pointer_query_acc": _agg(hd["pointer_query_acc"]),
                        "bijection_rate": _agg(hd["bijection_rate"]),
                        "max_unitary_drift": max(hd["drift"]) if hd["drift"] else None,
                        "all_finite": all(hd["finite"]),
                    }
                    for hz, hd in entry["horizons"].items()
                },
            }
            for m, entry in models.items()
        }
        for nkey, models in prog_agg.items()
    }

    # 3. Homotopy Trajectory Telemetry summary
    hom_recs = [r for r in res.get("homotopy_trajectory_telemetry", []) if "error" not in r]
    if hom_recs:
        hom_by_m: dict = {}
        for r in hom_recs:
            m = r["model"]
            entry = hom_by_m.setdefault(m, {"params": r.get("params"), "evals": {}, "trajs": []})
            traj = (r.get("train") or {}).get("trajectory")
            if traj:
                entry["trajs"].append(traj)
            for hz, ev in (r.get("eval") or {}).items():
                entry["evals"].setdefault(hz, []).append(float(ev["s5_acc"]))
        hom_sum: dict = {}
        for m, entry in hom_by_m.items():
            # Aggregate mean/std gamma_max, gamma_mean, ce over shared steps
            step_buckets: dict[int, dict[str, list[float]]] = {}
            for tr in entry["trajs"]:
                for pt in tr:
                    st = int(pt["step"])
                    bkt = step_buckets.setdefault(st, {"ce": [], "ce_k_min": [], "gamma_max": [], "gamma_mean": []})
                    bkt["ce"].append(float(pt["ce"]))
                    bkt["ce_k_min"].append(float(pt["ce_k_min"]))
                    if "gamma_max" in pt:
                        bkt["gamma_max"].append(float(pt["gamma_max"]))
                        bkt["gamma_mean"].append(float(pt["gamma_mean"]))
            agg_curve = []
            for st in sorted(step_buckets.keys()):
                bkt = step_buckets[st]
                agg_curve.append({
                    "step": st,
                    "ce_mean": round(float(np.mean(bkt["ce"])), 5),
                    "ce_std": round(float(np.std(bkt["ce"])), 5),
                    "ce_k_min_mean": round(float(np.mean(bkt["ce_k_min"])), 5),
                    "gamma_max_mean": round(float(np.mean(bkt["gamma_max"])), 5) if bkt["gamma_max"] else None,
                    "gamma_max_std": round(float(np.std(bkt["gamma_max"])), 5) if bkt["gamma_max"] else None,
                    "gamma_mean_mean": round(float(np.mean(bkt["gamma_mean"])), 5) if bkt["gamma_mean"] else None,
                })
            hom_sum[m] = {
                "params": entry["params"],
                "eval": {hz: _agg(vs) for hz, vs in entry["evals"].items()},
                "curve": agg_curve,
            }
        summary["homotopy_trajectory_telemetry"] = hom_sum

    return summary


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Paper-2 Ultra-Long S_20, Program-State Execution, & Homotopy Telemetry")
    ap.add_argument("--mode", choices=list(MODES), default="smoke")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--seeds", default=None)
    ap.add_argument("--max-minutes", type=float, default=None)
    ap.add_argument("--out", default=None)
    ap.add_argument("--resume", action="store_true", help="Resume from existing --out JSON, skipping error-free records.")
    args = ap.parse_args(argv)

    cfg = json.loads(json.dumps(MODES[args.mode]))
    if args.seeds:
        cfg["seeds"] = [int(s) for s in args.seeds.split(",")]
    if args.max_minutes is not None:
        cfg["max_minutes"] = float(args.max_minutes)

    device = ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
    if device == "cpu":
        torch.set_num_threads(min(4, torch.get_num_threads()))

    default_name = "paper2_program_and_s20_smoke.json" if args.mode == "smoke" else "paper2_program_and_s20_results.json"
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
            "version": "paper2_ext_v1",
            "title": "Paper-2 Extended Verification: S_20 T=16,384 (32 traj), Multi-Register Program Execution, & Homotopy Telemetry",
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
        "s20_ultralong_stress": [],
        "program_state_execution": [],
        "homotopy_trajectory_telemetry": [],
    }
    if args.resume and out_path.exists():
        prev = json.loads(out_path.read_text(encoding="utf-8"))
        res["s20_ultralong_stress"] = [r for r in prev.get("s20_ultralong_stress", []) if "error" not in r]
        res["program_state_execution"] = [r for r in prev.get("program_state_execution", []) if "error" not in r]
        res["homotopy_trajectory_telemetry"] = [r for r in prev.get("homotopy_trajectory_telemetry", []) if "error" not in r]
        print(
            f"[resume] Loaded {len(res['s20_ultralong_stress'])} S_20, "
            f"{len(res['program_state_execution'])} prog, "
            f"{len(res['homotopy_trajectory_telemetry'])} homotopy records from {out_path}",
            flush=True,
        )

    done_s20 = {int(r["seed"]) for r in res["s20_ultralong_stress"]}
    done_prog = {(int(r["n"]), str(r["model"]), int(r["seed"])) for r in res["program_state_execution"]}
    done_hom = {(str(r["model"]), int(r["seed"])) for r in res["homotopy_trajectory_telemetry"]}

    def flush() -> None:
        res["elapsed_sec"] = round(time.time() - t0, 2)
        res["summary"] = summarize_results(res)
        tmp = out_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(res, indent=1, default=str), encoding="utf-8")
        tmp.replace(out_path)

    # Suite 0: Audits
    res["audits"] = program_and_s20_audits()
    print(f"[{time.time() - t0:6.1f}s] [audits] all_pass={res['audits']['all_pass']}", flush=True)
    flush()

    compact = bool(cfg["compact"])

    # ============================================================================================
    # Suite 1: Ultra-Long S_20 Stress Test (32 traj x T=16,384 = 524,288 steps/seed) + Drift Curve
    # ============================================================================================
    V_s20 = len(sn_generators(20, "trans_ncyc"))
    K_s20 = 2 if compact else 4
    stress_T = int(cfg["s20_stress_T"])
    stress_traj = int(cfg["s20_stress_traj"])
    stress_key = f"T{stress_T}_{stress_traj}traj"
    s20_stress_split = {
        stress_key: gen_sn_factored(20, stress_traj, stress_T, seed=29100 + stress_T, kind="trans_ncyc", stride=1),
    }

    for seed in cfg["seeds"]:
        if int(seed) in done_s20:
            continue
        if check_budget():
            break
        rec: dict = {
            "n": 20,
            "n_states_sci": f"{float(math.factorial(20)):.3e}",
            "model": "factored_slot_holonomy",
            "seed": int(seed),
            "T_train": int(cfg["s20_T_train"]),
            "step_budget": int(cfg["s20_steps"]),
        }
        t1 = time.time()
        try:
            torch.manual_seed(seed)
            model = FactoredSlotHolonomySSM(
                n_slots=20, vocab=V_s20, n_heads=K_s20, beta_init=0.40,
                tau_init=16.0, eval_chunk_size=128, retract=True,
            ).to(device)
            rec["params"] = n_params(model)
            tr = train_factored_sn(
                model, 20, int(cfg["s20_T_train"]), steps=int(cfg["s20_steps"]),
                bs=int(cfg["s20_bs"]), lr=0.04, device=device, seed=seed,
                weight_decay=0.0, mgh_weight=8.0, stab_weight=0.5, mono_weight=0.5,
                deadline=deadline,
            )
            rec["train"] = tr
            if tr["time_capped"]:
                time_capped = True
                break
            rec["stress_eval"] = eval_factored_program(
                model, s20_stress_split, n_slots=20, device=device, bs=8, long_bs=4, query_seed=29200 + seed,
            )
            rec["drift_curve"] = _eval_s20_drift_curve(
                model,
                horizons=[int(h) for h in cfg["s20_drift_horizons"]],
                n_traj=int(cfg["s20_drift_traj"]),
                device=device,
                seed_offset=29500 + 100 * seed,
            )
            del model
            if device == "cuda":
                torch.cuda.empty_cache()
        except Exception as e:
            rec["error"] = f"{type(e).__name__}: {e}"
        rec["sec"] = round(time.time() - t1, 2)
        res["s20_ultralong_stress"].append(rec)
        se = (rec.get("stress_eval") or {}).get(stress_key, {})
        print(
            f"[{time.time() - t0:6.1f}s] [S_20 {stress_key}] seed={seed} "
            f"exact={se.get('exact_acc')}% slot={se.get('slot_acc')}% drift={se.get('max_unitary_drift')} "
            f"({rec['sec']}s)",
            flush=True,
        )
        flush()

    # ============================================================================================
    # Suite 2: Multi-Variable Pointer & Register Program-State Execution (n=12, n=20, 3 seeds)
    # ============================================================================================
    for spec in cfg["prog_specs"]:
        if check_budget():
            break
        n = int(spec["n"])
        T_tr = int(spec["T_train"])
        steps = int(spec["steps"])
        bs = int(spec["bs"])
        p_rst_tr = float(spec["p_reset_train"])
        p_noop = float(spec["p_noop"])
        op_spec = program_state_opcodes(n)
        V = int(op_spec["vocab"])
        K_p = 2 if compact else 4

        eval_splits = {
            hz: gen_program_state(
                n, n_ev, T_ev, seed=31000 + 101 * n + T_ev + int(round(1000 * p_r)),
                p_reset=p_r, p_noop=p_noop,
            )
            for hz, (n_ev, T_ev, p_r) in spec["eval_horizons"].items()
        }
        ref_params = n_params(FactoredSRPHA(n_slots=n, vocab=V, n_heads=K_p))
        models_to_run = [
            "factored_srpha",
            "factored_slot_holonomy_ablation",
            "deltaproduct_nh4",
            "gated_deltanet",
            "causal_transformer",
        ]

        for mname in models_to_run:
            for seed in cfg["seeds"]:
                if (n, mname, int(seed)) in done_prog:
                    continue
                if check_budget():
                    break
                rec = {
                    "n": n,
                    "vocab": V,
                    "n_states_sci": f"{float(math.factorial(n)):.3e}",
                    "model": mname,
                    "seed": int(seed),
                    "T_train": T_tr,
                    "step_budget": steps,
                }
                t1 = time.time()
                try:
                    if mname == "factored_srpha":
                        torch.manual_seed(seed)
                        model_p: torch.nn.Module = FactoredSRPHA(
                            n_slots=n, vocab=V, n_heads=K_p, beta_init=0.40,
                            tau_init=16.0, reset_init=-0.95, eval_chunk_size=128, retract=True,
                        ).to(device)
                        rec["params"] = n_params(model_p)
                        rec["arch_meta"] = {"n_heads": K_p, "b_dim": n, "reset_gate": "sparsemax_binary"}
                        tr = train_factored_program(
                            model_p, n, T_tr, steps=steps, bs=bs, lr=0.04, device=device, seed=seed,
                            p_reset=p_rst_tr, p_noop=p_noop, weight_decay=0.0,
                            mgh_weight=8.0, stab_weight=0.5, mono_weight=0.5, deadline=deadline,
                        )
                    elif mname == "factored_slot_holonomy_ablation":
                        torch.manual_seed(seed)
                        model_p = FactoredSlotHolonomySSM(
                            n_slots=n, vocab=V, n_heads=K_p, beta_init=0.40,
                            tau_init=16.0, eval_chunk_size=128, retract=True,
                        ).to(device)
                        rec["params"] = n_params(model_p)
                        rec["arch_meta"] = {"n_heads": K_p, "b_dim": n, "reset_gate": "none_unitary_ablation"}
                        tr = train_factored_program(
                            model_p, n, T_tr, steps=steps, bs=bs, lr=0.04, device=device, seed=seed,
                            p_reset=p_rst_tr, p_noop=p_noop, weight_decay=0.0,
                            mgh_weight=8.0, stab_weight=0.5, mono_weight=0.5, deadline=deadline,
                        )
                    else:
                        n_layers = 1 if compact else 2
                        min_d = 16 if compact else 32
                        model_p, meta = build_factored_baseline(
                            mname, n_slots=n, vocab=V, target_params=ref_params,
                            seed=seed, n_layers=n_layers, min_d=min_d,
                        )
                        model_p = model_p.to(device)
                        rec["params"] = meta["params"]
                        rec["arch_meta"] = meta
                        tr = train_factored_program(
                            model_p, n, T_tr, steps=steps, bs=bs, lr=2.5e-3, device=device, seed=seed,
                            p_reset=p_rst_tr, p_noop=p_noop, weight_decay=0.01,
                            mgh_weight=0.0, deadline=deadline,
                        )
                    rec["train"] = tr
                    if tr["time_capped"]:
                        time_capped = True
                        break
                    eval_long_bs = 2 if mname == "causal_transformer" else 4
                    rec["eval"] = eval_factored_program(
                        model_p, eval_splits, n_slots=n, device=device, bs=16, long_bs=eval_long_bs,
                        query_seed=32000 + 17 * n + seed,
                    )
                    del model_p
                    if device == "cuda":
                        torch.cuda.empty_cache()
                except Exception as e:
                    rec["error"] = f"{type(e).__name__}: {e}"
                rec["sec"] = round(time.time() - t1, 2)
                res["program_state_execution"].append(rec)
                ev_str = {k: f"{v['slot_acc']}/{v['exact_acc']}" for k, v in (rec.get("eval") or {}).items()}
                rga = (rec.get("train") or {}).get("reset_gate_audit")
                rga_s = f" bin_heads={rga['exact_binary_heads']}/{rga['n_heads']}" if rga else ""
                print(
                    f"[{time.time() - t0:6.1f}s] [PROG n={n:2d}] seed={seed} {mname:31s} "
                    f"params={rec.get('params')} slot/exact={ev_str}{rga_s}",
                    flush=True,
                )
                flush()

    # ============================================================================================
    # Suite 3: Live CE-Gated Homotopy Trajectory Telemetry on S_5 sparse m=8 (3 seeds)
    # ============================================================================================
    V_s5 = len(s5_generators("trans_5cyc"))
    K_u = 2 if compact else 8
    hom_evals = {
        hz: gen_s5_v2(n_ev, T_ev, seed=9800 + T_ev + 13 * st_ev, kind="trans_5cyc", stride=st_ev)
        for hz, (n_ev, T_ev, st_ev) in cfg["homotopy_eval"].items()
    }
    for mname, use_hom in (("unified_cpqch_homotopy", True), ("ablation_cpqch_no_homotopy", False)):
        for seed in cfg["seeds"]:
            if (mname, int(seed)) in done_hom:
                continue
            if check_budget():
                break
            rec = {
                "regime": "s5_sparse_m8",
                "model": mname,
                "seed": int(seed),
                "step_budget": int(cfg["homotopy_steps"]),
            }
            t1 = time.time()
            try:
                torch.manual_seed(seed)
                u_mod = UnifiedCPQCHSSM(
                    vocab=V_s5, n_out=120, n_heads=K_u, b=4,
                    beta_low=0.25, beta_high=1.2, hom_alpha=1.5, use_homotopy=use_hom, eval_chunk_size=128,
                ).to(device)
                rec["params"] = n_params(u_mod)
                tr = train_unified_s5(
                    u_mod,
                    lambda bs_i, rng_i: gen_s5_v2(bs_i, 32, rng_i, kind="trans_5cyc", stride=8),
                    steps=int(cfg["homotopy_steps"]),
                    bs=int(cfg["homotopy_bs"]),
                    lr=3.0e-2,
                    device=device,
                    seed=seed,
                    mgh_weight=12.0,
                    deadline=deadline,
                    log_every=int(cfg["homotopy_log_every"]),
                )
                rec["train"] = tr
                if tr["time_capped"]:
                    time_capped = True
                    break
                rec["eval"] = eval_s5_splits(u_mod, hom_evals, device=device, group="s5")
                del u_mod
                if device == "cuda":
                    torch.cuda.empty_cache()
            except Exception as e:
                rec["error"] = f"{type(e).__name__}: {e}"
            rec["sec"] = round(time.time() - t1, 2)
            res["homotopy_trajectory_telemetry"].append(rec)
            ev_s = {k: v["s5_acc"] for k, v in (rec.get("eval") or {}).items()}
            print(
                f"[{time.time() - t0:6.1f}s] [HOMOTOPY] seed={seed} {mname:26s} "
                f"g_max={rec.get('train', {}).get('final_gamma_max')} {ev_s}",
                flush=True,
            )
            flush()

    all_recs = (
        res["s20_ultralong_stress"]
        + res["program_state_execution"]
        + res["homotopy_trajectory_telemetry"]
    )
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
