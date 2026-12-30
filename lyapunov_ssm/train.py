"""Training, evaluation, S_5 parity/extrapolation metrics, and unclamped norm/unitarity audits."""

from __future__ import annotations

import math
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .lyapunov_cell import HankelLyapunovCell, LyapunovNonAbelianScanLayer
from .tasks import Split, Task, gen_s5_v2, gen_s6, s5_parity_table, s6_parity_table
from .unitary_scan import (CPQCHSpinorSSM, CayleyUMPS, NaiveRealCayleySSM, SpinorSO5HolonomySSM,
                           SpinorU4HolonomySSM, projective_mgh_loss, so_loop_loss)


def logits_of(model, x: torch.Tensor) -> torch.Tensor:
    return model(x) if isinstance(model, nn.Module) else model.predict(x)


def metric(kind: str, logits: torch.Tensor, y: torch.Tensor, mask: torch.Tensor) -> float:
    if kind == "close":  # kill_test_1 protocol: ')' (1) vs ']' (3) at closing-bracket queries
        lm, ym = logits[mask], y[mask]
        pred = torch.where(lm[:, 1] >= lm[:, 3], torch.ones_like(ym), torch.full_like(ym, 3))
        return round(100.0 * float((pred == ym).float().mean()), 2)
    ok = (logits.argmax(-1) == y) | ~mask
    if kind == "exact":
        return round(100.0 * float(ok.all(dim=1).float().mean()), 2)
    return round(100.0 * float(ok[mask].float().mean()), 2)


def s5_metrics(logits: torch.Tensor, y: torch.Tensor, mask: torch.Tensor) -> dict[str, float]:
    """Compute exact 120-way S_5 accuracy (%) and Z_2 sign-bit parity accuracy (%) on masked positions."""
    par = s5_parity_table().to(y.device)
    pred = logits[mask].argmax(dim=-1)
    yt = y[mask]
    s5_acc = round(100.0 * float((pred == yt).float().mean()), 2)
    parity_acc = round(100.0 * float((par[pred] == par[yt]).float().mean()), 2)
    return {"s5_acc": s5_acc, "parity_acc": parity_acc}


@torch.no_grad()
def evaluate(model, task: Task, device: str, bs: int = 256) -> dict[str, float]:
    if isinstance(model, nn.Module):
        model.eval()
    out = {}
    for split, (x, y, m) in task.evals.items():
        lg = torch.cat([logits_of(model, x[i:i + bs].to(device)).float().cpu() for i in range(0, len(x), bs)])
        out[split] = metric(task.metric, lg, y, m)
    return out


def _enable_audit(model: nn.Module, on: bool) -> list[nn.Module]:
    tracked: list[nn.Module] = []
    for mod in model.modules():
        if hasattr(mod, "track_audit"):
            mod.track_audit = on
            if on and hasattr(mod, "reset_audit"):
                mod.reset_audit()
            tracked.append(mod)
        elif isinstance(mod, LyapunovNonAbelianScanLayer):
            mod.track_norm = on
            if on:
                mod.max_state_norm = 0.0
            tracked.append(mod)
    return tracked


@torch.no_grad()
def eval_s5_splits(model: nn.Module, eval_splits: dict[str, Split], device: str,
                   bs: int = 32, long_bs: int = 2, group: str = "s5",
                   use_int64: bool = False) -> dict[str, dict[str, float | bool | None]]:
    """Evaluate S_5 (120-way) or S_6 (720-way) acc, Z_2 parity acc, unitary drift, and unclamped norm."""
    model.eval()
    par = s6_parity_table() if group == "s6" else s5_parity_table()
    out: dict[str, dict[str, float | bool | None]] = {}
    for name, (x, y, m) in eval_splits.items():
        T = x.shape[1]
        cur_bs = 1 if (T >= 8192 and "AttentionMixer" in repr(model)) else (1 if T >= 50000 else (long_bs if T >= 1024 else bs))
        tracked = _enable_audit(model, True)
        n_total, n_acc_ok, n_par_ok = 0, 0, 0
        for i in range(0, len(x), cur_bs):
            xb = x[i:i + cur_bs].to(device)
            yb = y[i:i + cur_bs]
            mb = m[i:i + cur_bs]
            if use_int64 and isinstance(model, CPQCHSpinorSSM) and model.perm_tab_i64 is not None:
                pred = model.forward_int64(xb).cpu()[mb]
            else:
                lg = model(xb).float().cpu()
                pred = lg[mb].argmax(dim=-1)
            yt = yb[mb]
            n_total += int(yt.numel())
            n_acc_ok += int((pred == yt).sum())
            n_par_ok += int((par[pred] == par[yt]).sum())
        _enable_audit(model, False)
        if use_int64 and isinstance(model, CPQCHSpinorSSM) and model.perm_tab_i64 is not None:
            max_drift = 0.0
            max_norm = None
        else:
            drifts = [float(getattr(mod, "max_unitary_drift")) for mod in tracked if hasattr(mod, "max_unitary_drift")]
            norms = [float(getattr(mod, "max_state_norm")) for mod in tracked if hasattr(mod, "max_state_norm")]
            max_drift = max(drifts) if drifts else None
            max_norm = max(norms) if norms else None
        acc_val = round(100.0 * n_acc_ok / max(1, n_total), 2)
        par_val = round(100.0 * n_par_ok / max(1, n_total), 2)
        out[name] = {
            "s5_acc": acc_val,
            "acc": acc_val,
            "parity_acc": par_val,
            "max_unitary_drift": max_drift,
            "max_state_norm": max_norm,
            "finite": (max_norm is None or math.isfinite(max_norm)) and (max_drift is None or math.isfinite(max_drift)),
        }
    return out


def is_unitary_model(model: nn.Module) -> bool:
    return isinstance(model, (CayleyUMPS, SpinorU4HolonomySSM, NaiveRealCayleySSM, CPQCHSpinorSSM, SpinorSO5HolonomySSM))


def train_s5_online(model: nn.Module, kind: str, L_train: int, stride: int, steps: int, bs: int,
                    lr: float, device: str, seed: int, weight_decay: float = 0.0,
                    deadline: float | None = None, early_stop_loss: float = 1e-4,
                    group: str = "s5", mgh_weight: float = 12.0) -> dict:
    """Streaming online-batch training on S_5 or S_6 with optional CE-gated Projective Loop Closure ``L_MGH``."""
    rng = np.random.default_rng(seed + 104729)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay, betas=(0.9, 0.999))
    plateau = int(0.6 * steps)
    decay_len = max(1, steps - plateau)
    min_ratio = 0.003 if isinstance(model, (CPQCHSpinorSSM, SpinorSO5HolonomySSM)) else 0.05

    def lr_fn(s: int) -> float:
        if s < plateau:
            return 1.0
        p = min(1.0, (s - plateau) / decay_len)
        return min_ratio + (1.0 - min_ratio) * 0.5 * (1.0 + math.cos(math.pi * p))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_fn)
    model.train()
    losses: list[float] = []
    ce_losses: list[float] = []
    mgh_losses: list[float] = []
    bad, stopped_early, time_capped = 0, False, False
    t0 = time.time()
    min_stop_step = int(0.45 * steps) if isinstance(model, (CPQCHSpinorSSM, SpinorSO5HolonomySSM)) else int(0.30 * steps)
    gen_fn = gen_s6 if group == "s6" else gen_s5_v2

    for step in range(1, steps + 1):
        if deadline is not None and time.time() >= deadline:
            time_capped = True
            break
        xb, yb, mb = gen_fn(bs, L_train, rng, kind=kind, stride=stride)
        xb, yb, mb = xb.to(device), yb.to(device), mb.to(device)

        if isinstance(model, CPQCHSpinorSSM) and mgh_weight > 0.0:
            joint_logits, per_k_logits, P = model.forward_train_heads(xb)
            ym = yb[mb]
            pkm = per_k_logits[mb]  # [N, K, C]
            ce = F.cross_entropy(joint_logits[mb], ym)
            ce_k = torch.stack([F.cross_entropy(pkm[:, k], ym) for k in range(model.K)])
            mgh = projective_mgh_loss(P, yb, mb, ce, per_head_ce=ce_k, gate_alpha=4.0)
            loss = ce + ce_k.mean() + mgh_weight * mgh
        elif isinstance(model, SpinorSO5HolonomySSM) and mgh_weight > 0.0:
            logits, P = model.forward_with_states(xb)
            ce = F.cross_entropy(logits[mb], yb[mb])
            mgh = so_loop_loss(P, yb, mb, ce, gate_alpha=4.0)
            loss = ce + mgh_weight * mgh
        else:
            ce = F.cross_entropy(model(xb)[mb], yb[mb])
            mgh = ce.new_zeros(())
            loss = ce

        opt.zero_grad(set_to_none=True)
        if not torch.isfinite(loss):
            bad += 1
            continue
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        opt.step()
        sched.step()
        losses.append(float(loss.detach()))
        ce_losses.append(float(ce.detach()))
        mgh_losses.append(float(mgh.detach()))
        if step >= min_stop_step and len(losses) >= 40 and (sum(losses[-40:]) / 40.0) < early_stop_loss:
            stopped_early = True
            break
    tail = losses[-max(1, len(losses) // 10):] or [float("nan")]
    ce_tail = ce_losses[-max(1, len(ce_losses) // 10):] or [float("nan")]
    mgh_tail = mgh_losses[-max(1, len(mgh_losses) // 10):] or [float("nan")]
    return {
        "final_loss": round(sum(tail) / len(tail), 6),
        "final_ce": round(sum(ce_tail) / len(ce_tail), 6),
        "final_mgh": round(sum(mgh_tail) / len(mgh_tail), 6),
        "steps_run": len(losses),
        "nonfinite_steps": bad,
        "stopped_early": stopped_early,
        "time_capped": time_capped,
        "train_sec": round(time.time() - t0, 2),
    }


def train_neural(model: nn.Module, task: Task, steps: int, bs: int, lr: float, device: str, seed: int,
                 deadline: float | None = None) -> dict:
    x, y, m = task.train
    g = torch.Generator().manual_seed(seed)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01, betas=(0.9, 0.98))
    warm = max(1, steps // 10)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / warm) * 0.5 * (1.0 + math.cos(math.pi * min(s, steps) / steps)))
    model.train()
    losses, bad, time_capped, t0 = [], 0, False, time.time()
    for _ in range(steps):
        if deadline is not None and time.time() >= deadline:
            time_capped = True
            break
        idx = torch.randint(0, len(x), (bs,), generator=g)
        xb, yb, mb = x[idx].to(device), y[idx].to(device), m[idx].to(device)
        loss = F.cross_entropy(model(xb)[mb], yb[mb])
        opt.zero_grad(set_to_none=True)
        if not torch.isfinite(loss):
            bad += 1
            continue
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        losses.append(float(loss.detach()))
    tail = losses[-max(1, len(losses) // 10):] or [float("nan")]
    return {
        "final_loss": round(sum(tail) / len(tail), 4),
        "nonfinite_steps": bad,
        "time_capped": time_capped,
        "train_sec": round(time.time() - t0, 2),
    }


@torch.no_grad()
def state_norm_audit(model, x_long: torch.Tensor, device: str, bs: int = 8) -> dict | None:
    """Max ||h_t||_2 (and unitary drift for unitary scans) over long streams with NO clamping anywhere."""
    if isinstance(model, HankelLyapunovCell):
        mx = 0.0
        for i in range(0, len(x_long), bs):
            nrm = torch.nan_to_num(model.states(x_long[i:i + bs].to(device)).norm(dim=-1), nan=float("inf"))
            mx = max(mx, float(nrm.max()))
        return {"max_norm": mx, "finite": math.isfinite(mx)}
    if is_unitary_model(model):
        model.eval()
        model.track_audit = True
        model.reset_audit()
        for i in range(0, len(x_long), bs):
            model(x_long[i:i + bs].to(device))
        mx, dr = model.max_state_norm, model.max_unitary_drift
        model.track_audit = False
        return {"max_norm": mx, "max_unitary_drift": dr, "finite": math.isfinite(mx) and math.isfinite(dr)}
    layers = [mod for mod in model.modules() if isinstance(mod, LyapunovNonAbelianScanLayer)]
    if not layers:
        return None
    model.eval()
    for lay in layers:
        lay.track_norm, lay.max_state_norm = True, 0.0
    for i in range(0, len(x_long), bs):
        model(x_long[i:i + bs].to(device))
    mx = max(lay.max_state_norm for lay in layers)
    for lay in layers:
        lay.track_norm = False
    return {"max_norm": mx, "finite": math.isfinite(mx), "certified_bound": max(lay.certified_bound() for lay in layers)}
