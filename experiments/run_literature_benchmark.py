"""Publication-Ready Literature Benchmark & Systematic Ablation Suite for Track E (CPQCH-MGH).

    CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 python -u experiments/run_literature_benchmark.py --mode smoke --device cpu
    python -u experiments/run_literature_benchmark.py --mode l4 --device cuda --max-minutes 35

PRESERVES ``experiments/run_kill_test.py`` and ALL ``results/kill_test_*results.json`` untouched!
Writes outputs atomically after every section/record to ``results/literature_benchmark_results.json``
(or ``results/literature_benchmark_smoke.json`` in smoke mode).

Sections (100% FAIR equal step budget, batch size, AdamW + cosine LR schedule, logged exact params):
  1. Canonical Group A_5 (60 states, simple non-solvable): T_train=16 -> T_eval={64, 512, 4096, 16384}
  2. Canonical Group S_5 (120 states): T_train=16 -> T_eval={64, 512, 4096, 16384} (+ T=100,000 int64 crystal)
  3. Canonical Group S_6 (720 states): T_train=24 -> T_eval={64, 512, 4096} (+ int64 crystal)
  4. Coxeter S_5 Length-Sweep Curve: L in {4, 6, 8, 12, 16} vs exact theoretical Poincare coverage
     (|B_L|/120 = 49/120, 91/120, 115/120, 120/120, 120/120 + exact T=64 in-ball Markov ceiling)
  5. Formal Language Sanity Suite: Parity (T=16->512), Mod-5 Arithmetic (T=16->512), Dyck-2 OOD depth-5
  6. Systematic Component Ablation on S_5 & S_6 (3 seeds, strictly single-factor): full cpqch_mgh vs
     -diverse_init vs -per_head_CE vs -L_MGH vs -Halley_polar (no retraction, keeping Pade33 + L_MGH)

Zero ``.clamp()`` / ``.clip()`` anywhere.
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

from lyapunov_ssm.literature import (  # noqa: E402
    ABLATION_VARIANTS, LITERATURE_BASELINES, a5_generators, build_literature_model, eval_literature_splits,
    gen_a5, gen_mod5, gen_parity, literature_lr_wd, s5_coxeter_poincare_coverage, s5_coxeter_poincare_polynomial,
    train_literature_online,
)
from lyapunov_ssm.tasks import (  # noqa: E402
    gen_s5_v2, gen_s6, make_task, s5_generators, s5_parity_table, s6_generators, s6_parity_table,
)
from lyapunov_ssm.train import evaluate, train_neural  # noqa: E402
from lyapunov_ssm.unitary_scan import CPQCHSpinorSSM  # noqa: E402


MODES = {
    "smoke": dict(
        seeds=[0],
        ablation_seeds=[0],
        dyck_seeds=[0],
        compact=True,
        a5_T_train=12,
        a5_eval_horizons={"T32": (4, 32), "T64": (2, 64)},
        a5_steps=2,
        a5_bs=16,
        s5_T_train=12,
        s5_eval_horizons={"T32": (4, 32), "T64": (2, 64)},
        s5_T_int64=128,
        s5_steps=2,
        s5_bs=16,
        s6_T_train=12,
        s6_eval_horizons={"T32": (4, 32), "T64": (2, 64)},
        s6_steps=2,
        s6_bs=16,
        coxeter_Ls=[4, 6, 8, 12, 16],
        coxeter_eval_horizons={"T32": (4, 32), "T64": (2, 64)},
        coxeter_steps=2,
        coxeter_bs=16,
        formal_T_train=12,
        formal_eval_horizons={"T32": (4, 32), "T64": (2, 64)},
        parity_steps=2,
        mod5_steps=2,
        formal_bs=16,
        dyck_n_train=32,
        dyck_n_eval=8,
        dyck_steps=2,
        dyck_bs=16,
        ablation_s5_steps=2,
        ablation_s6_steps=2,
        max_minutes=3.0,
    ),
    "l4": dict(
        seeds=[0, 1, 2],
        ablation_seeds=[0, 1, 2],
        dyck_seeds=[0, 1, 2],
        compact=False,
        a5_T_train=16,
        a5_eval_horizons={"T64": (64, 64), "T512": (16, 512), "T4096": (4, 4096), "T16384": (2, 16384)},
        a5_steps=350,
        a5_bs=128,
        s5_T_train=16,
        s5_eval_horizons={"T64": (64, 64), "T512": (16, 512), "T4096": (4, 4096), "T16384": (2, 16384)},
        s5_T_int64=100_000,
        s5_steps=550,
        s5_bs=128,
        s6_T_train=24,
        s6_eval_horizons={"T64": (32, 64), "T512": (8, 512), "T4096": (2, 4096)},
        s6_steps=650,
        s6_bs=96,
        coxeter_Ls=[4, 6, 8, 12, 16],
        coxeter_eval_horizons={"T64": (64, 64), "T512": (16, 512)},
        coxeter_steps=400,
        coxeter_bs=96,
        formal_T_train=16,
        formal_eval_horizons={"T64": (64, 64), "T512": (16, 512)},
        parity_steps=200,
        mod5_steps=250,
        formal_bs=128,
        dyck_n_train=4096,
        dyck_n_eval=256,
        dyck_steps=450,
        dyck_bs=128,
        ablation_s5_steps=550,
        ablation_s6_steps=650,
        max_minutes=35.0,
    ),
}

COXETER_MODELS = ("cpqch_mgh", "deltaproduct_nh4")
DYCK_MODELS = (
    "lyap_scan",
    "deltaproduct_nh1",
    "deltaproduct_nh2",
    "deltaproduct_nh4",
    "deltaproduct_nh8",
    "gated_deltanet",
    "mamba_diag_ssm",
    "causal_transformer",
)


def _git_head() -> str | None:
    try:
        out = subprocess.check_output(["git", "-C", str(REPO), "rev-parse", "--short", "HEAD"],
                                      stderr=subprocess.DEVNULL, text=True).strip()
        return out or None
    except Exception:
        return None


def _agg(vals: list[float]) -> dict[str, float | int]:
    return {"mean": round(float(np.mean(vals)), 2), "std": round(float(np.std(vals)), 2), "n": len(vals)}


def _horizon_key_int(hz: str) -> int:
    return int(hz[1:]) if hz.startswith("T") and hz[1:].isdigit() else 0


def _collect_param_budgets(compact: bool) -> dict:
    """Log exact matched parameter counts for every model across every benchmark task upfront."""
    specs = [
        ("a5", len(a5_generators()), 60, LITERATURE_BASELINES),
        ("s5", len(s5_generators("trans_5cyc")), 120, LITERATURE_BASELINES),
        ("s6", len(s6_generators("trans_6cyc")), 720, LITERATURE_BASELINES),
        ("coxeter", len(s5_generators("coxeter")), 120, COXETER_MODELS),
        ("parity", 2, 2, LITERATURE_BASELINES),
        ("mod5", 5, 5, LITERATURE_BASELINES),
        ("dyck2", 10, 10, DYCK_MODELS),
    ]
    out: dict = {}
    for task_key, vocab, n_out, models in specs:
        out[task_key] = {}
        for mn in models:
            _, meta = build_literature_model(mn, vocab, n_out, seed=0, compact=compact, task_hint=task_key)
            out[task_key][mn] = meta
    return out


def summarize_literature(res: dict) -> dict:
    """Aggregate per-seed records into clean mean +/- std summary dicts for tables & figures."""
    summary: dict = {}

    def _agg_group_section(records: list[dict], key_field: str = "model") -> tuple[dict, dict]:
        acc_map: dict = {}
        crys_map: dict = {}
        for r in records:
            if "error" in r:
                continue
            m = r[key_field]
            entry = acc_map.setdefault(m, {"params": r.get("params"), "horizons": {}})
            for hz, ev in r.get("eval", {}).items():
                hd = entry["horizons"].setdefault(hz, {"acc": [], "parity_acc": [], "drift": [], "finite": []})
                hd["acc"].append(float(ev["acc"]))
                if ev.get("parity_acc") is not None:
                    hd["parity_acc"].append(float(ev["parity_acc"]))
                if ev.get("max_unitary_drift") is not None:
                    hd["drift"].append(float(ev["max_unitary_drift"]))
                hd["finite"].append(bool(ev.get("finite", True)))
            for hz, ev in (r.get("eval_crystal_int64") or {}).items():
                crys_map.setdefault(m, {}).setdefault(hz, []).append(float(ev["acc"]))

        out_main: dict = {}
        for m, entry in acc_map.items():
            mrow: dict = {"params": entry["params"]}
            hz_sorted = sorted(entry["horizons"].keys(), key=_horizon_key_int)
            for hz in hz_sorted:
                hd = entry["horizons"][hz]
                hrec: dict = {
                    "acc": _agg(hd["acc"]),
                    "max_unitary_drift": max(hd["drift"]) if hd["drift"] else None,
                    "all_finite": all(hd["finite"]),
                }
                if hd["parity_acc"]:
                    hrec["parity_acc"] = _agg(hd["parity_acc"])
                mrow[hz] = hrec
            if hz_sorted:
                long_dr = mrow[hz_sorted[-1]].get("max_unitary_drift")
                mrow["max_unitary_drift_long"] = long_dr
            out_main[m] = mrow

        out_crys = {m: {hz: _agg(vals) for hz, vals in hzs.items()} for m, hzs in crys_map.items()}
        return out_main, out_crys

    summary["a5_extrapolation"], _ = _agg_group_section(res.get("a5_extrapolation", []))
    summary["s5_extrapolation"], summary["s5_crystal_int64"] = _agg_group_section(res.get("s5_extrapolation", []))
    summary["s6_scaling"], summary["s6_crystal_int64"] = _agg_group_section(res.get("s6_scaling", []))

    # Coxeter S_5 Length-Sweep
    cox_raw: dict = {}
    for r in res.get("coxeter_sweep", []):
        if "error" in r:
            continue
        m = r["model"]
        L = int(r["L_train"])
        lk = f"L{L}"
        cell = cox_raw.setdefault(m, {}).setdefault(lk, {"L": L, "poincare": r.get("poincare", {}), "hz": {}})
        for hz, ev in r.get("eval", {}).items():
            cell["hz"].setdefault(hz, []).append(float(ev["acc"]))
    summary["coxeter_sweep"] = {
        m: {
            lk: {
                "L": cell["L"],
                "poincare_pct": cell["poincare"].get("coverage_pct"),
                "poincare_t64_pct": cell["poincare"].get("exact_T64_in_ball_pct"),
                **{hz: _agg(vals) for hz, vals in cell["hz"].items()},
            }
            for lk, cell in sorted(lmap.items(), key=lambda kv: kv[1]["L"])
        }
        for m, lmap in cox_raw.items()
    }

    # Formal Language Sanity Suite
    fl_sum: dict = {}
    for tkey in ("parity", "mod5", "dyck2"):
        tmap: dict = {}
        for r in (res.get("formal_languages") or {}).get(tkey, []):
            if "error" in r:
                continue
            m = r["model"]
            entry = tmap.setdefault(m, {"params": r.get("params"), "splits": {}})
            for sk, ev in r.get("eval", {}).items():
                val = float(ev["acc"]) if isinstance(ev, dict) else float(ev)
                entry["splits"].setdefault(sk, []).append(val)
        fl_sum[tkey] = {
            m: {"params": e["params"], **{sk: _agg(vs) for sk, vs in e["splits"].items()}}
            for m, e in tmap.items()
        }
    summary["formal_languages"] = fl_sum

    # Systematic Component Ablations
    ab_s5, _ = _agg_group_section((res.get("ablations") or {}).get("s5", []), key_field="variant")
    ab_s6, _ = _agg_group_section((res.get("ablations") or {}).get("s6", []), key_field="variant")
    summary["ablations"] = {"s5": ab_s5, "s6": ab_s6}
    return summary


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Track E Literature Benchmark & Systematic Ablation Runner")
    ap.add_argument("--mode", choices=list(MODES), default="smoke")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--seeds", default=None)
    ap.add_argument("--ablation-seeds", default=None)
    ap.add_argument("--steps", type=int, default=None)
    ap.add_argument("--max-minutes", type=float, default=None)
    ap.add_argument("--out", default=None)
    args = ap.parse_args(argv)

    cfg = dict(MODES[args.mode])
    if args.seeds:
        cfg["seeds"] = [int(s) for s in args.seeds.split(",")]
        cfg["dyck_seeds"] = cfg["seeds"][: min(3, len(cfg["seeds"]))]
    if args.ablation_seeds:
        cfg["ablation_seeds"] = [int(s) for s in args.ablation_seeds.split(",")]
    if args.steps is not None:
        for k in ("a5_steps", "s5_steps", "s6_steps", "coxeter_steps", "parity_steps", "mod5_steps",
                  "dyck_steps", "ablation_s5_steps", "ablation_s6_steps"):
            cfg[k] = int(args.steps)
    if args.max_minutes is not None:
        cfg["max_minutes"] = float(args.max_minutes)

    device = ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
    if device == "cpu":
        torch.set_num_threads(min(4, torch.get_num_threads()))

    default_name = "literature_benchmark_smoke.json" if args.mode == "smoke" else "literature_benchmark_results.json"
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

    poincare_theory = {
        "polynomial": list(s5_coxeter_poincare_polynomial()),
        "by_L": {str(L): s5_coxeter_poincare_coverage(L, eval_T=64) for L in cfg["coxeter_Ls"]},
        "full_curve": [s5_coxeter_poincare_coverage(L, eval_T=64) for L in range(1, 17)],
    }

    res: dict = {
        "meta": {
            "version": "lit_v1",
            "title": "CPQCH-MGH Literature State-Tracking Benchmark & Systematic Component Ablation Suite",
            "utc": datetime.now(timezone.utc).isoformat(),
            "mode": args.mode,
            "device": device,
            "torch": torch.__version__,
            "python": platform.python_version(),
            "gpu": torch.cuda.get_device_name(0) if device == "cuda" else None,
            "git_commit": _git_head(),
        },
        "config": cfg,
        "param_budgets": _collect_param_budgets(compact=bool(cfg["compact"])),
        "coxeter_poincare_theory": poincare_theory,
        "a5_extrapolation": [],
        "s5_extrapolation": [],
        "s6_scaling": [],
        "coxeter_sweep": [],
        "formal_languages": {"parity": [], "mod5": [], "dyck2": []},
        "ablations": {"s5": [], "s6": []},
    }

    def flush() -> None:
        res["elapsed_sec"] = round(time.time() - t0, 2)
        res["summary"] = summarize_literature(res)
        tmp = out_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(res, indent=1, default=str), encoding="utf-8")
        tmp.replace(out_path)

    flush()
    V_a5 = len(a5_generators())
    V_s5 = len(s5_generators("trans_5cyc"))
    V_s6 = len(s6_generators("trans_6cyc"))
    V_cox = len(s5_generators("coxeter"))
    s5_par = s5_parity_table()
    s6_par = s6_parity_table()

    # ------------------------------------------------------------------ Section 1: A_5 (60 states)
    a5_evals = {
        hz: gen_a5(n_ev, T_ev, seed=8100 + T_ev)
        for hz, (n_ev, T_ev) in cfg["a5_eval_horizons"].items()
    }
    for seed in cfg["seeds"]:
        if check_budget():
            break
        for mname in LITERATURE_BASELINES:
            if check_budget():
                break
            rec: dict = {"model": mname, "seed": seed, "T_train": cfg["a5_T_train"], "step_budget": cfg["a5_steps"]}
            t1 = time.time()
            try:
                model, meta = build_literature_model(mname, V_a5, 60, seed=seed, compact=cfg["compact"], task_hint="a5")
                model = model.to(device)
                rec.update({"params": meta["params"], "arch_meta": meta})
                lr, wd = literature_lr_wd(mname)
                tr = train_literature_online(
                    model, lambda bs, rng: gen_a5(bs, cfg["a5_T_train"], rng),
                    steps=cfg["a5_steps"], bs=cfg["a5_bs"], lr=lr, device=device, seed=seed,
                    weight_decay=wd, deadline=deadline,
                )
                rec["train"] = tr
                if tr["time_capped"]:
                    time_capped = True
                    break
                rec["eval"] = eval_literature_splits(model, a5_evals, device)
                del model
                if device == "cuda":
                    torch.cuda.empty_cache()
            except Exception as e:
                rec["error"] = f"{type(e).__name__}: {e}"
            rec["sec"] = round(time.time() - t1, 2)
            res["a5_extrapolation"].append(rec)
            ev_s = {k: v["acc"] for k, v in rec.get("eval", {}).items()}
            print(f"[{time.time() - t0:7.1f}s] [S1 A5  ] seed={seed} {mname:18s} p={rec.get('params')} {ev_s}", flush=True)
        flush()

    # ------------------------------------------------------------------ Section 2: S_5 (120 states) + T=100k int64
    s5_evals = {
        hz: gen_s5_v2(n_ev, T_ev, seed=9000 + T_ev, kind="trans_5cyc", stride=1)
        for hz, (n_ev, T_ev) in cfg["s5_eval_horizons"].items()
    }
    s5_eval_100k = {f"T{cfg['s5_T_int64']}": gen_s5_v2(1, cfg["s5_T_int64"], seed=99999, kind="trans_5cyc", stride=1)}
    xc_s5, yc_s5, _ = gen_s5_v2(128, 32, seed=7007, kind="trans_5cyc", stride=1)
    s5_full_cache: dict[int, dict] = {}

    for seed in cfg["seeds"]:
        if check_budget():
            break
        for mname in LITERATURE_BASELINES:
            if check_budget():
                break
            rec = {"model": mname, "seed": seed, "T_train": cfg["s5_T_train"], "step_budget": cfg["s5_steps"]}
            t1 = time.time()
            try:
                model, meta = build_literature_model(mname, V_s5, 120, seed=seed, compact=cfg["compact"], task_hint="s5")
                model = model.to(device)
                rec.update({"params": meta["params"], "arch_meta": meta})
                lr, wd = literature_lr_wd(mname)
                tr = train_literature_online(
                    model, lambda bs, rng: gen_s5_v2(bs, cfg["s5_T_train"], rng, kind="trans_5cyc"),
                    steps=cfg["s5_steps"], bs=cfg["s5_bs"], lr=lr, device=device, seed=seed,
                    weight_decay=wd, deadline=deadline,
                )
                rec["train"] = tr
                if tr["time_capped"]:
                    time_capped = True
                    break
                rec["eval"] = eval_literature_splits(model, s5_evals, device, parity_table=s5_par)
                if isinstance(model, CPQCHSpinorSSM):
                    cinfo = model.crystallize(xc_s5, yc_s5, tau_fid=0.80, max_states=256)
                    rec["crystal"] = cinfo
                    if cinfo.get("crystallized"):
                        rec["eval_crystal_int64"] = eval_literature_splits(
                            model, s5_eval_100k, device, parity_table=s5_par, use_int64=True,
                        )
                del model
                if device == "cuda":
                    torch.cuda.empty_cache()
            except Exception as e:
                rec["error"] = f"{type(e).__name__}: {e}"
            rec["sec"] = round(time.time() - t1, 2)
            res["s5_extrapolation"].append(rec)
            if mname == "cpqch_mgh" and "error" not in rec and cfg["ablation_s5_steps"] == cfg["s5_steps"]:
                s5_full_cache[seed] = rec
            ev_s = {k: v["acc"] for k, v in rec.get("eval", {}).items()}
            i64_s = {k: v["acc"] for k, v in rec.get("eval_crystal_int64", {}).items()}
            print(f"[{time.time() - t0:7.1f}s] [S2 S5  ] seed={seed} {mname:18s} p={rec.get('params')} {ev_s} i64={i64_s or None}", flush=True)
        flush()

    # ------------------------------------------------------------------ Section 3: S_6 (720 states) + int64
    s6_evals = {
        hz: gen_s6(n_ev, T_ev, seed=9600 + T_ev, kind="trans_6cyc", stride=1)
        for hz, (n_ev, T_ev) in cfg["s6_eval_horizons"].items()
    }
    s6_long_hz = sorted(s6_evals.keys(), key=_horizon_key_int)[-1]
    xc_s6, yc_s6, _ = gen_s6(256, 48, seed=7606, kind="trans_6cyc", stride=1)
    s6_full_cache: dict[int, dict] = {}

    for seed in cfg["seeds"]:
        if check_budget():
            break
        for mname in LITERATURE_BASELINES:
            if check_budget():
                break
            rec = {"model": mname, "seed": seed, "T_train": cfg["s6_T_train"], "step_budget": cfg["s6_steps"]}
            t1 = time.time()
            try:
                model, meta = build_literature_model(mname, V_s6, 720, seed=seed, compact=cfg["compact"], task_hint="s6")
                model = model.to(device)
                rec.update({"params": meta["params"], "arch_meta": meta})
                lr, wd = literature_lr_wd(mname)
                tr = train_literature_online(
                    model, lambda bs, rng: gen_s6(bs, cfg["s6_T_train"], rng, kind="trans_6cyc"),
                    steps=cfg["s6_steps"], bs=cfg["s6_bs"], lr=lr, device=device, seed=seed,
                    weight_decay=wd, deadline=deadline,
                )
                rec["train"] = tr
                if tr["time_capped"]:
                    time_capped = True
                    break
                rec["eval"] = eval_literature_splits(model, s6_evals, device, parity_table=s6_par)
                if isinstance(model, CPQCHSpinorSSM):
                    cinfo = model.crystallize(xc_s6, yc_s6, tau_fid=0.80, max_states=1024)
                    rec["crystal"] = cinfo
                    if cinfo.get("crystallized"):
                        rec["eval_crystal_int64"] = eval_literature_splits(
                            model, {s6_long_hz: s6_evals[s6_long_hz]}, device, parity_table=s6_par, use_int64=True,
                        )
                del model
                if device == "cuda":
                    torch.cuda.empty_cache()
            except Exception as e:
                rec["error"] = f"{type(e).__name__}: {e}"
            rec["sec"] = round(time.time() - t1, 2)
            res["s6_scaling"].append(rec)
            if mname == "cpqch_mgh" and "error" not in rec and cfg["ablation_s6_steps"] == cfg["s6_steps"]:
                s6_full_cache[seed] = rec
            ev_s = {k: v["acc"] for k, v in rec.get("eval", {}).items()}
            i64_s = {k: v["acc"] for k, v in rec.get("eval_crystal_int64", {}).items()}
            print(f"[{time.time() - t0:7.1f}s] [S3 S6  ] seed={seed} {mname:18s} p={rec.get('params')} {ev_s} i64={i64_s or None}", flush=True)
        flush()

    # ------------------------------------------------------------------ Section 4: Coxeter S_5 Length-Sweep
    cox_evals = {
        hz: gen_s5_v2(n_ev, T_ev, seed=9400 + T_ev, kind="coxeter", stride=1)
        for hz, (n_ev, T_ev) in cfg["coxeter_eval_horizons"].items()
    }
    for seed in cfg["seeds"]:
        if check_budget():
            break
        for L_tr in cfg["coxeter_Ls"]:
            if check_budget():
                break
            poinc = poincare_theory["by_L"][str(L_tr)]
            for mname in COXETER_MODELS:
                if check_budget():
                    break
                rec = {
                    "model": mname, "L_train": int(L_tr), "seed": seed,
                    "step_budget": cfg["coxeter_steps"], "poincare": poinc,
                }
                t1 = time.time()
                try:
                    model, meta = build_literature_model(mname, V_cox, 120, seed=seed, compact=cfg["compact"], task_hint="coxeter")
                    model = model.to(device)
                    rec.update({"params": meta["params"], "arch_meta": meta})
                    lr, wd = literature_lr_wd(mname)
                    tr = train_literature_online(
                        model, lambda bs, rng, Lcur=L_tr: gen_s5_v2(bs, Lcur, rng, kind="coxeter"),
                        steps=cfg["coxeter_steps"], bs=cfg["coxeter_bs"], lr=lr, device=device, seed=seed + 31 * L_tr,
                        weight_decay=wd, deadline=deadline,
                    )
                    rec["train"] = tr
                    if tr["time_capped"]:
                        time_capped = True
                        break
                    rec["eval"] = eval_literature_splits(model, cox_evals, device, parity_table=s5_par)
                    del model
                    if device == "cuda":
                        torch.cuda.empty_cache()
                except Exception as e:
                    rec["error"] = f"{type(e).__name__}: {e}"
                rec["sec"] = round(time.time() - t1, 2)
                res["coxeter_sweep"].append(rec)
                ev_s = {k: v["acc"] for k, v in rec.get("eval", {}).items()}
                print(f"[{time.time() - t0:7.1f}s] [S4 Cox ] seed={seed} L={L_tr:2d} (|B|={poinc['ball_size']}/120) {mname:16s} {ev_s}", flush=True)
        flush()

    # ------------------------------------------------------------------ Section 5: Formal Language Sanity Suite
    for tkey, vocab, n_out, gen_fn, n_steps in [
        ("parity", 2, 2, gen_parity, cfg["parity_steps"]),
        ("mod5",   5, 5, gen_mod5,   cfg["mod5_steps"]),
    ]:
        ev_splits = {
            hz: gen_fn(n_ev, T_ev, seed=8500 + T_ev + (100 if tkey == "mod5" else 0))
            for hz, (n_ev, T_ev) in cfg["formal_eval_horizons"].items()
        }
        for seed in cfg["seeds"]:
            if check_budget():
                break
            for mname in LITERATURE_BASELINES:
                if check_budget():
                    break
                rec = {"model": mname, "task": tkey, "seed": seed, "step_budget": n_steps}
                t1 = time.time()
                try:
                    model, meta = build_literature_model(mname, vocab, n_out, seed=seed, compact=cfg["compact"], task_hint=tkey)
                    model = model.to(device)
                    rec.update({"params": meta["params"], "arch_meta": meta})
                    lr, wd = literature_lr_wd(mname)
                    tr = train_literature_online(
                        model, lambda bs, rng, f=gen_fn: f(bs, cfg["formal_T_train"], rng),
                        steps=n_steps, bs=cfg["formal_bs"], lr=lr, device=device, seed=seed,
                        weight_decay=wd, deadline=deadline,
                    )
                    rec["train"] = tr
                    if tr["time_capped"]:
                        time_capped = True
                        break
                    rec["eval"] = eval_literature_splits(model, ev_splits, device)
                    del model
                    if device == "cuda":
                        torch.cuda.empty_cache()
                except Exception as e:
                    rec["error"] = f"{type(e).__name__}: {e}"
                rec["sec"] = round(time.time() - t1, 2)
                res["formal_languages"][tkey].append(rec)
            flush()
        print(f"[{time.time() - t0:7.1f}s] [S5 {tkey:6s}] completed ({len(res['formal_languages'][tkey])} runs)", flush=True)

    # Dyck-2 OOD depth-5
    for seed in cfg["dyck_seeds"]:
        if check_budget():
            break
        dyck_task = make_task("dyck2", seed=seed, n_train=cfg["dyck_n_train"], n_eval=cfg["dyck_n_eval"])
        for mname in DYCK_MODELS:
            if check_budget():
                break
            rec = {"model": mname, "task": "dyck2", "seed": seed, "step_budget": cfg["dyck_steps"]}
            t1 = time.time()
            try:
                model, meta = build_literature_model(mname, dyck_task.vocab, dyck_task.n_out, seed=seed,
                                                     compact=cfg["compact"], task_hint="dyck2")
                model = model.to(device)
                rec.update({"params": meta["params"], "arch_meta": meta})
                lr, _ = literature_lr_wd(mname)
                tr = train_neural(model, dyck_task, steps=cfg["dyck_steps"], bs=cfg["dyck_bs"],
                                  lr=lr, device=device, seed=seed, deadline=deadline)
                rec["train"] = tr
                if tr["time_capped"]:
                    time_capped = True
                    break
                ev_raw = evaluate(model, dyck_task, device)
                rec["eval"] = {k: {"acc": v} for k, v in ev_raw.items()}
                del model
                if device == "cuda":
                    torch.cuda.empty_cache()
            except Exception as e:
                rec["error"] = f"{type(e).__name__}: {e}"
            rec["sec"] = round(time.time() - t1, 2)
            res["formal_languages"]["dyck2"].append(rec)
            ev_s = {k: v["acc"] for k, v in rec.get("eval", {}).items()}
            print(f"[{time.time() - t0:7.1f}s] [S5 Dyck2] seed={seed} {mname:18s} {ev_s}", flush=True)
        flush()

    # ------------------------------------------------------------------ Section 6: Component Ablations (S_5 & S_6)
    ablation_specs = [
        ("s5", V_s5, 120, cfg["s5_T_train"], cfg["ablation_s5_steps"], cfg["s5_bs"],
         lambda bs, rng: gen_s5_v2(bs, cfg["s5_T_train"], rng, kind="trans_5cyc"), s5_evals, s5_par, s5_full_cache),
        ("s6", V_s6, 720, cfg["s6_T_train"], cfg["ablation_s6_steps"], cfg["s6_bs"],
         lambda bs, rng: gen_s6(bs, cfg["s6_T_train"], rng, kind="trans_6cyc"), s6_evals, s6_par, s6_full_cache),
    ]
    for task_key, vocab, n_out, L_tr, n_steps, bs, gfn, ev_splits, par_tab, full_cache in ablation_specs:
        for seed in cfg["ablation_seeds"]:
            if check_budget():
                break
            for variant in ABLATION_VARIANTS:
                if check_budget():
                    break
                if variant == "full_cpqch_mgh" and seed in full_cache:
                    cached = full_cache[seed]
                    rec = {
                        "variant": variant, "task": task_key, "seed": seed,
                        "params": cached.get("params"), "arch_meta": cached.get("arch_meta"),
                        "step_budget": cached.get("step_budget"),
                        "train": cached.get("train"), "eval": cached.get("eval"),
                        "sec": 0.0, "reused_from_main": True,
                    }
                    res["ablations"][task_key].append(rec)
                    continue
                rec = {"variant": variant, "task": task_key, "seed": seed, "step_budget": n_steps}
                t1 = time.time()
                try:
                    model, meta = build_literature_model(variant, vocab, n_out, seed=seed,
                                                         compact=cfg["compact"], task_hint=task_key)
                    model = model.to(device)
                    rec.update({"params": meta["params"], "arch_meta": meta})
                    lr, wd = literature_lr_wd(variant)
                    per_head = (variant != "minus_per_head_CE")
                    mgh_w = 0.0 if variant == "minus_L_MGH" else 12.0
                    tr = train_literature_online(
                        model, gfn, steps=n_steps, bs=bs, lr=lr, device=device, seed=seed,
                        weight_decay=wd, deadline=deadline, mgh_weight=mgh_w, per_head_ce=per_head,
                    )
                    rec["train"] = tr
                    if tr["time_capped"]:
                        time_capped = True
                        break
                    rec["eval"] = eval_literature_splits(model, ev_splits, device, parity_table=par_tab)
                    del model
                    if device == "cuda":
                        torch.cuda.empty_cache()
                except Exception as e:
                    rec["error"] = f"{type(e).__name__}: {e}"
                rec["sec"] = round(time.time() - t1, 2)
                res["ablations"][task_key].append(rec)
                ev_s = {k: v["acc"] for k, v in rec.get("eval", {}).items()}
                print(f"[{time.time() - t0:7.1f}s] [S6 Abl {task_key}] seed={seed} {variant:18s} {ev_s}", flush=True)
            flush()

    all_recs = (
        res["a5_extrapolation"] + res["s5_extrapolation"] + res["s6_scaling"] + res["coxeter_sweep"]
        + res["formal_languages"]["parity"] + res["formal_languages"]["mod5"] + res["formal_languages"]["dyck2"]
        + res["ablations"]["s5"] + res["ablations"]["s6"]
    )
    any_errors = any("error" in r for r in all_recs)
    res["complete"] = bool((not time_capped) and (not any_errors))
    res["time_capped"] = bool(time_capped)
    res["any_errors"] = bool(any_errors)
    flush()
    print(f"[DONE] complete={res['complete']} time_capped={time_capped} any_errors={any_errors} "
          f"elapsed={res['elapsed_sec']}s -> {out_path}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
