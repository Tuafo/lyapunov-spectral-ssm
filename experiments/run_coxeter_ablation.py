"""Extended Single-Factor Component Ablation on Harder Regimes: Coxeter S_5 (L=16) & Long-Horizon S_6.

    CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 python -u experiments/run_coxeter_ablation.py --mode smoke --device cpu
    python -u experiments/run_coxeter_ablation.py --mode l4 --device cuda

Why this runner exists:
  In ``results/literature_benchmark_results.json`` Table 3, ``-Halley_polar`` already showed a 154x (S_5) /
  43x (S_6) FP32 drift blowup and ``-per_head_CE`` left final MGH loop-closure loss >100x higher, while
  ``-diverse_init``, ``-per_head_CE``, and ``-L_MGH`` still reached 100.0% accuracy on well-conditioned
  6-generator S_5/S_6 Cayley graphs at 550/650 steps.

This strictly additive, fast (~4-5 min on L4 / <= 10 min on RTX 3060) 3-seed single-factor ablation tests
all 5 variants (``full_cpqch_mgh``, ``minus_diverse_init``, ``minus_per_head_CE``, ``minus_L_MGH``,
``minus_Halley_polar``) on two sharper stress regimes:
  1. **Coxeter S_5 (L_train=16, 4 adjacent transpositions, diameter 10, braid relator length 6):**
     evaluated at ``T in {64, 512, 4096}`` plus zero-oracle crystallization diagnostics (closed-head count).
  2. **S_6 Long Horizon (720 states, rank-5 6-cycles, T_train=24):**
     evaluated out to ``T in {64, 512, 4096, 16384}`` plus zero-oracle crystallization diagnostics.

Writes atomically after every seed to ``results/coxeter_ablation_results.json`` (or
``results/coxeter_ablation_smoke.json`` in smoke mode). ZERO ``.clamp()`` / ``.clip()`` anywhere.
"""

from __future__ import annotations

import argparse
import json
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
    ABLATION_VARIANTS, build_literature_model, eval_literature_splits, literature_lr_wd,
    train_literature_online,
)
from lyapunov_ssm.tasks import (  # noqa: E402
    gen_s5_v2, gen_s6, s5_generators, s5_parity_table, s6_generators, s6_parity_table,
)
from lyapunov_ssm.unitary_scan import CPQCHSpinorSSM  # noqa: E402


MODES = {
    "smoke": dict(
        seeds=[0],
        compact=True,
        coxeter_L=16,
        coxeter_steps=2,
        coxeter_bs=16,
        coxeter_eval_horizons={"T32": (4, 32), "T64": (2, 64)},
        s6_T_train=16,
        s6_steps=2,
        s6_bs=16,
        s6_eval_horizons={"T32": (4, 32), "T64": (2, 64)},
        max_minutes=2.0,
    ),
    "l4": dict(
        seeds=[0, 1, 2],
        compact=False,
        coxeter_L=16,
        coxeter_steps=350,
        coxeter_bs=96,
        coxeter_eval_horizons={"T64": (64, 64), "T512": (16, 512), "T4096": (4, 4096)},
        s6_T_train=24,
        s6_steps=400,
        s6_bs=96,
        s6_eval_horizons={"T64": (32, 64), "T512": (8, 512), "T4096": (2, 4096), "T16384": (2, 16384)},
        max_minutes=15.0,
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


def _agg_raw(vals: list[float], digits: int = 6) -> dict[str, float | int]:
    return {"mean": round(float(np.mean(vals)), digits), "std": round(float(np.std(vals)), digits), "n": len(vals)}


def _horizon_key_int(hz: str) -> int:
    return int(hz[1:]) if hz.startswith("T") and hz[1:].isdigit() else 0


def summarize_coxeter_ablation(res: dict) -> dict:
    """Aggregate per-seed Coxeter S_5 (L=16) and long-horizon S_6 ablation records."""
    out: dict = {}
    for sec_key in ("coxeter_s5_L16", "s6_long"):
        records = res.get(sec_key, [])
        vmap: dict = {}
        for r in records:
            if "error" in r:
                continue
            var = r["variant"]
            entry = vmap.setdefault(var, {
                "params": r.get("params"),
                "horizons": {},
                "final_mgh": [],
                "final_ce": [],
                "crystallized": [],
                "closed_heads": [],
            })
            tr = r.get("train") or {}
            if tr.get("final_mgh") is not None:
                entry["final_mgh"].append(float(tr["final_mgh"]))
            if tr.get("final_ce") is not None:
                entry["final_ce"].append(float(tr["final_ce"]))
            cinfo = r.get("crystal") or {}
            if "crystallized" in cinfo:
                entry["crystallized"].append(100.0 if cinfo["crystallized"] else 0.0)
                entry["closed_heads"].append(float(len(cinfo.get("closed_heads") or [])))
            for hz, ev in (r.get("eval") or {}).items():
                hd = entry["horizons"].setdefault(hz, {"acc": [], "parity_acc": [], "drift": [], "finite": []})
                hd["acc"].append(float(ev["acc"]))
                if ev.get("parity_acc") is not None:
                    hd["parity_acc"].append(float(ev["parity_acc"]))
                if ev.get("max_unitary_drift") is not None:
                    hd["drift"].append(float(ev["max_unitary_drift"]))
                hd["finite"].append(bool(ev.get("finite", True)))

        sec_out: dict = {}
        for var, entry in vmap.items():
            row: dict = {"params": entry["params"]}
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
                row[hz] = hrec
            if hz_sorted:
                row["max_unitary_drift_long"] = row[hz_sorted[-1]].get("max_unitary_drift")
            if entry["final_mgh"]:
                row["final_mgh"] = _agg_raw(entry["final_mgh"], digits=6)
            if entry["final_ce"]:
                row["final_ce"] = _agg_raw(entry["final_ce"], digits=6)
            if entry["crystallized"]:
                row["crystallized_pct"] = _agg(entry["crystallized"])
                row["closed_heads"] = _agg(entry["closed_heads"])
            sec_out[var] = row
        out[sec_key] = sec_out
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Track E Extended Coxeter S_5 (L=16) & Long-S_6 Component Ablation")
    ap.add_argument("--mode", choices=list(MODES), default="smoke")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--seeds", default=None)
    ap.add_argument("--coxeter-steps", type=int, default=None)
    ap.add_argument("--s6-steps", type=int, default=None)
    ap.add_argument("--max-minutes", type=float, default=None)
    ap.add_argument("--out", default=None)
    args = ap.parse_args(argv)

    cfg = dict(MODES[args.mode])
    if args.seeds:
        cfg["seeds"] = [int(s) for s in args.seeds.split(",")]
    if args.coxeter_steps is not None:
        cfg["coxeter_steps"] = int(args.coxeter_steps)
    if args.s6_steps is not None:
        cfg["s6_steps"] = int(args.s6_steps)
    if args.max_minutes is not None:
        cfg["max_minutes"] = float(args.max_minutes)

    device = ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
    if device == "cpu":
        torch.set_num_threads(min(4, torch.get_num_threads()))

    default_name = "coxeter_ablation_smoke.json" if args.mode == "smoke" else "coxeter_ablation_results.json"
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
            "version": "coxeter_ablation_v1",
            "title": "CPQCH-MGH Extended Single-Factor Ablation: Coxeter S_5 (L=16) & Long-Horizon S_6",
            "utc": datetime.now(timezone.utc).isoformat(),
            "mode": args.mode,
            "device": device,
            "torch": torch.__version__,
            "python": platform.python_version(),
            "gpu": torch.cuda.get_device_name(0) if device == "cuda" else None,
            "git_commit": _git_head(),
        },
        "config": cfg,
        "coxeter_s5_L16": [],
        "s6_long": [],
    }

    def flush() -> None:
        res["elapsed_sec"] = round(time.time() - t0, 2)
        res["summary"] = summarize_coxeter_ablation(res)
        tmp = out_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(res, indent=1, default=str), encoding="utf-8")
        tmp.replace(out_path)

    flush()

    V_cox = len(s5_generators("coxeter"))
    V_s6 = len(s6_generators("trans_6cyc"))
    s5_par = s5_parity_table()
    s6_par = s6_parity_table()

    cox_evals = {
        hz: gen_s5_v2(n_ev, T_ev, seed=9400 + T_ev, kind="coxeter", stride=1)
        for hz, (n_ev, T_ev) in cfg["coxeter_eval_horizons"].items()
    }
    xc_cox, yc_cox, _ = gen_s5_v2(128, 32, seed=7404, kind="coxeter", stride=1)

    s6_evals = {
        hz: gen_s6(n_ev, T_ev, seed=9600 + T_ev, kind="trans_6cyc", stride=1)
        for hz, (n_ev, T_ev) in cfg["s6_eval_horizons"].items()
    }
    xc_s6, yc_s6, _ = gen_s6(256, 48, seed=7606, kind="trans_6cyc", stride=1)

    specs = [
        (
            "coxeter_s5_L16", "coxeter", V_cox, 120, cfg["coxeter_L"], cfg["coxeter_steps"], cfg["coxeter_bs"],
            lambda bs, rng: gen_s5_v2(bs, cfg["coxeter_L"], rng, kind="coxeter"),
            cox_evals, s5_par, xc_cox, yc_cox, 256,
        ),
        (
            "s6_long", "s6", V_s6, 720, cfg["s6_T_train"], cfg["s6_steps"], cfg["s6_bs"],
            lambda bs, rng: gen_s6(bs, cfg["s6_T_train"], rng, kind="trans_6cyc"),
            s6_evals, s6_par, xc_s6, yc_s6, 1024,
        ),
    ]

    for sec_key, task_hint, vocab, n_out, L_tr, n_steps, bs, gfn, ev_splits, par_tab, xcal, ycal, max_st in specs:
        for seed in cfg["seeds"]:
            if check_budget():
                break
            for variant in ABLATION_VARIANTS:
                if check_budget():
                    break
                rec: dict = {
                    "section": sec_key,
                    "variant": variant,
                    "seed": int(seed),
                    "T_train": int(L_tr),
                    "step_budget": int(n_steps),
                }
                t1 = time.time()
                try:
                    model, meta = build_literature_model(
                        variant, vocab, n_out, seed=seed, compact=bool(cfg["compact"]), task_hint=task_hint,
                    )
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
                    if isinstance(model, CPQCHSpinorSSM):
                        cinfo = model.crystallize(xcal, ycal, tau_fid=0.80, max_states=max_st)
                        rec["crystal"] = cinfo
                    del model
                    if device == "cuda":
                        torch.cuda.empty_cache()
                except Exception as e:
                    rec["error"] = f"{type(e).__name__}: {e}"
                rec["sec"] = round(time.time() - t1, 2)
                res[sec_key].append(rec)
                ev_s = {k: v["acc"] for k, v in rec.get("eval", {}).items()}
                dr_last = (list(rec.get("eval", {}).values())[-1].get("max_unitary_drift")
                           if rec.get("eval") else None)
                c_ok = (rec.get("crystal") or {}).get("crystallized")
                n_cl = len((rec.get("crystal") or {}).get("closed_heads") or [])
                print(
                    f"[{time.time() - t0:6.1f}s] [{sec_key:14s}] seed={seed} {variant:18s} "
                    f"{ev_s} drift={dr_last} crys={c_ok}({n_cl})",
                    flush=True,
                )
            flush()

    all_recs = res["coxeter_s5_L16"] + res["s6_long"]
    any_errors = any("error" in r for r in all_recs)
    res["complete"] = bool((not time_capped) and (not any_errors))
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
