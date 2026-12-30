"""Matched-parameter baselines & v2 S_5 model registry (zero ``.clamp()`` anywhere).

v1 Backbones (shared embedding -> L x [pre-norm mixer, pre-norm SwiGLU]):
- ``lyap_scan`` / ``lyap_scan_euclid``, ``transformer`` (Pre-Norm RoPE), ``gru``, ``diag_ssm`` (Mamba-style
  selective diagonal SSM), ``gated_deltanet`` (n_h=1), ``deltaproduct`` (n_h=3), ``deltaproduct_nh2`` (n_h=2),
  ``deltaproduct_nh4`` (n_h=4; arXiv:2502.10297).

v2 Unitary Holonomy Models (exact O(log T) prefix scan, zero ``.clamp()``):
- ``cayley_umps``: Critical-Coupled Cayley-uMPS (c-res-5)
- ``spinor_u4``: Connected U(4)^K Pade [3/3] Spinor-Holonomy Scan (c-math-8)
- ``naive_real_cayley``: Real-Cayley SO(4)^K control baseline (c-math-8 obstruction)
"""

from __future__ import annotations

import functools
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from .lyapunov_cell import HankelLyapunovCell, LyapunovNonAbelianScanLayer
from .scan import blelloch_affine_scan, diag_affine_scan
from .unitary_scan import (AbelianNegDiagSSM, CPQCHSpinorSSM, CayleyUMPS, NaiveRealCayleySSM,
                           SpinorSO5HolonomySSM, SpinorU4HolonomySSM, critical_beta)


class SwiGLU(nn.Module):
    def __init__(self, d: int, mult: int = 2):
        super().__init__()
        self.w12 = nn.Linear(d, 2 * mult * d, bias=False)
        self.w3 = nn.Linear(mult * d, d, bias=False)

    def forward(self, x):
        a, g = self.w12(x).chunk(2, -1)
        return self.w3(F.silu(g) * a)


def rope(x: torch.Tensor) -> torch.Tensor:  # [B, H, T, hd]
    T, hd = x.shape[-2], x.shape[-1]
    inv = 1.0 / (10000 ** (torch.arange(0, hd, 2, device=x.device, dtype=torch.float32) / hd))
    ang = torch.arange(T, device=x.device, dtype=torch.float32)[:, None] * inv[None]
    cos, sin = ang.cos().to(x.dtype), ang.sin().to(x.dtype)
    x1, x2 = x[..., 0::2], x[..., 1::2]
    return torch.stack([x1 * cos - x2 * sin, x1 * sin + x2 * cos], -1).flatten(-2)


class AttentionMixer(nn.Module):
    def __init__(self, d: int, heads: int = 4):
        super().__init__()
        self.h = heads
        self.qkv, self.o = nn.Linear(d, 3 * d, bias=False), nn.Linear(d, d, bias=False)

    def forward(self, x):
        B, T, D = x.shape
        q, k, v = self.qkv(x).view(B, T, 3, self.h, D // self.h).permute(2, 0, 3, 1, 4)
        q, k = rope(q), rope(k)
        # On CUDA at ultra-long eval (T >= 4096), run SDPA in bf16 so Flash/MemEfficient O(T) kernel triggers.
        if not self.training and T >= 4096 and x.is_cuda:
            y = F.scaled_dot_product_attention(q.bfloat16(), k.bfloat16(), v.bfloat16(), is_causal=True).to(x.dtype)
        else:
            y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        return self.o(y.transpose(1, 2).reshape(B, T, D))


class GRUMixer(nn.Module):
    def __init__(self, d: int):
        super().__init__()
        self.gru = nn.GRU(d, d, batch_first=True)
        self.track_audit = False
        self.max_state_norm = 0.0

    def reset_audit(self) -> None:
        self.max_state_norm = 0.0

    def forward(self, x):
        out = self.gru(x)[0]
        if self.track_audit:
            nrm = torch.nan_to_num(out.detach().norm(dim=-1), nan=float("inf"))
            self.max_state_norm = max(self.max_state_norm, float(nrm.max()))
        return out


class DiagSSMMixer(nn.Module):
    """Mamba-style selective diagonal SSM: ``h_t = exp(dt_t A) h_{t-1} + dt_t B_t x_t``, ``y = C_t h + D x``."""

    def __init__(self, d: int, n_state: int = 8, expand: int = 2):
        super().__init__()
        di = expand * d
        self.inp, self.dt, self.bc = nn.Linear(d, 2 * di), nn.Linear(d, di), nn.Linear(d, 2 * n_state)
        self.A_log = nn.Parameter(torch.log(torch.arange(1, n_state + 1).float()).repeat(di, 1))
        self.D, self.out = nn.Parameter(torch.ones(di)), nn.Linear(di, d)
        with torch.no_grad():
            dt0 = torch.exp(torch.empty(di).uniform_(math.log(1e-3), math.log(1e-1)))
            self.dt.bias.copy_(dt0 + torch.log(-torch.expm1(-dt0)))  # inverse softplus
        self.track_audit = False
        self.max_state_norm = 0.0

    def reset_audit(self) -> None:
        self.max_state_norm = 0.0

    def forward(self, u):
        x, z = self.inp(u).chunk(2, -1)
        dt = F.softplus(self.dt(u))
        Bm, Cm = self.bc(u).chunk(2, -1)
        a = torch.exp(-dt.unsqueeze(-1) * torch.exp(self.A_log))
        h = diag_affine_scan(a, (dt * x).unsqueeze(-1) * Bm.unsqueeze(-2))
        if self.track_audit:
            nrm = torch.nan_to_num(h.detach().flatten(2).norm(dim=-1), nan=float("inf"))
            self.max_state_norm = max(self.max_state_norm, float(nrm.max()))
        return self.out(((h * Cm.unsqueeze(-2)).sum(-1) + self.D * x) * F.silu(z))


class DeltaMixer(nn.Module):
    """Gated DeltaNet (``n_h = 1``) / Gated DeltaProduct (``n_h > 1``), exact parallel scan.

    Per token: ``S <- alpha S``, then for j = 1..n_h: ``S <- S (I - beta_j k_j k_j^T) + beta_j v_j k_j^T``.
    Supports exact chunked state propagation during long evaluation (``T > 1024``) to stay < 1 GB VRAM.
    """

    def __init__(self, d: int, heads: int = 4, n_h: int = 1, eval_chunk_size: int = 1024):
        super().__init__()
        self.H, self.nh, self.dk = heads, n_h, d // heads
        self.eval_chunk_size = eval_chunk_size
        self.q, self.k, self.v = nn.Linear(d, d, bias=False), nn.Linear(d, n_h * d, bias=False), nn.Linear(d, n_h * d, bias=False)
        self.beta, self.gate = nn.Linear(d, n_h * heads), nn.Linear(d, heads)
        self.norm, self.o = nn.RMSNorm(self.dk), nn.Linear(d, d, bias=False)
        with torch.no_grad():
            self.gate.bias.fill_(3.0)
        self.track_audit = False
        self.max_state_norm = 0.0

    def reset_audit(self) -> None:
        self.max_state_norm = 0.0

    def _chunk_step(self, uc: torch.Tensor, h0: torch.Tensor | None):
        B, T, _ = uc.shape
        H, nh, dk = self.H, self.nh, self.dk
        q = F.normalize(self.q(uc).view(B, T, H, dk), dim=-1)
        k = F.normalize(self.k(uc).view(B, T, nh, H, dk), dim=-1)
        v = self.v(uc).view(B, T, nh, H, dk)
        beta = 2.0 * torch.sigmoid(self.beta(uc).view(B, T, nh, H, 1, 1))
        eye = torch.eye(dk, dtype=uc.dtype, device=uc.device)
        A = torch.sigmoid(self.gate(uc))[..., None, None] * eye
        bS = torch.zeros(B, T, H, dk, dk, dtype=uc.dtype, device=uc.device)
        for j in range(nh):
            kj = k[:, :, j]  # [B, T, H, dk]
            bkj = beta[:, :, j] * kj.unsqueeze(-1)  # [B, T, H, dk, 1]
            kTA = torch.einsum("bthd,bthdm->bthm", kj, A).unsqueeze(-2)
            A = A - bkj * kTA
            kTb = torch.einsum("bthd,bthdm->bthm", kj, bS)
            bS = bS + bkj * (v[:, :, j] - kTb).unsqueeze(-2)
        S = blelloch_affine_scan(A, bS, h0=h0)  # [B, T, H, dk, dv]
        if self.track_audit:
            nrm = torch.nan_to_num(S.detach().flatten(2).norm(dim=-1), nan=float("inf"))
            self.max_state_norm = max(self.max_state_norm, float(nrm.max()))
        o = torch.einsum("bthkv,bthk->bthv", S, q)
        return self.o(self.norm(o).reshape(B, T, -1)), S[:, -1]

    def forward(self, u):
        T = u.shape[1]
        if not self.training and T > self.eval_chunk_size:
            outs, h = [], None
            for start in range(0, T, self.eval_chunk_size):
                oc, h = self._chunk_step(u[:, start:start + self.eval_chunk_size], h)
                outs.append(oc)
            return torch.cat(outs, dim=1)
        out, _ = self._chunk_step(u, None)
        return out


MIXERS = {
    "lyap_scan": lambda d: LyapunovNonAbelianScanLayer(d, n_heads=8, r=8),
    "lyap_scan_euclid": lambda d: LyapunovNonAbelianScanLayer(d, n_heads=8, r=8, learn_metric=False),
    "transformer": lambda d: AttentionMixer(d, heads=4),
    "gru": GRUMixer,
    "diag_ssm": DiagSSMMixer,
    "gated_deltanet": lambda d: DeltaMixer(d, heads=4, n_h=1),
    "deltaproduct": lambda d: DeltaMixer(d, heads=4, n_h=3),
    "deltaproduct_nh2": lambda d: DeltaMixer(d, heads=max(4, d // 8), n_h=2),
    "deltaproduct_nh4": lambda d: DeltaMixer(d, heads=max(4, d // 8), n_h=4),
    "gated_deltanet_s5": lambda d: DeltaMixer(d, heads=max(4, d // 8), n_h=1),
}
ZERO_BPTT = {"hankel_lyap": "lyap", "kt1_svd1": "svd1", "kt1_eig1": "eig1"}


class Block(nn.Module):
    def __init__(self, d: int, mixer: nn.Module):
        super().__init__()
        self.n1, self.mix, self.n2, self.mlp = nn.RMSNorm(d), mixer, nn.RMSNorm(d), SwiGLU(d)

    def forward(self, x):
        x = x + self.mix(self.n1(x))
        return x + self.mlp(self.n2(x))


class SeqModel(nn.Module):
    def __init__(self, name: str, vocab: int, n_out: int, d: int, n_layers: int = 2):
        super().__init__()
        self.emb = nn.Embedding(vocab, d)
        self.blocks = nn.ModuleList(Block(d, MIXERS[name](d)) for _ in range(n_layers))
        self.norm, self.head = nn.RMSNorm(d), nn.Linear(d, n_out)

    def forward(self, x):
        h = self.emb(x)
        for blk in self.blocks:
            h = blk(h)
        return self.head(self.norm(h))


def n_params(m: nn.Module) -> int:
    return sum(p.numel() for p in m.parameters())


@functools.lru_cache(maxsize=None)
def matched_width(name: str, vocab: int, n_out: int, d_ref: int = 64, n_layers: int = 2) -> int:
    """Width whose parameter count best matches the Lyapunov reference model (d_ref)."""
    if name.startswith("lyap_scan"):
        return d_ref
    target = n_params(SeqModel("lyap_scan", vocab, n_out, d_ref, n_layers))
    best, best_gap = d_ref, float("inf")
    for d in range(16, 1025, 8):
        cnt = n_params(SeqModel(name, vocab, n_out, d, n_layers))
        if abs(cnt - target) < best_gap:
            best, best_gap = d, abs(cnt - target)
        elif cnt > target:
            break
    return best


def build_model(name: str, vocab: int, n_out: int, seed: int = 0, d_ref: int = 64, n_layers: int = 2) -> SeqModel:
    d = matched_width(name, vocab, n_out, d_ref, n_layers)
    torch.manual_seed(seed)
    return SeqModel(name, vocab, n_out, d, n_layers)


def build_s5_v2_model(name: str, vocab: int, n_out: int = 120, seed: int = 0, stride: int = 1,
                      beta: float | None = None, learn_beta: bool = True,
                      compact: bool = False, b_dim: int | None = None,
                      use_rms: bool | None = None) -> nn.Module:
    """Build v2/v3 group unitary models (S_5 & S_6) and fair parameter-matched baselines.

    ``compact=True`` builds lightweight CPU-smoke models; ``compact=False`` builds full L4 models.
    """
    torch.manual_seed(seed)
    if name == "cpqch_mgh":
        b = (5 if n_out > 120 else 4) if b_dim is None else int(b_dim)
        K = 2 if compact else (4 if b >= 5 else 8)
        rms_flag = (beta is not None and not learn_beta) if use_rms is None else bool(use_rms)
        if beta is None:
            b_val = 0.45 if stride >= 8 else (1.0 if b >= 5 else 1.2)
        else:
            b_val = float(beta)
        tau0 = 16.0 if b >= 5 else 12.0
        return CPQCHSpinorSSM(
            vocab, n_out=n_out, n_heads=K, b=b, beta_init=b_val, learn_beta=learn_beta,
            use_rms=rms_flag, pade_sq=1, tau_init=tau0, eval_chunk_size=128,
            diverse_init=(not rms_flag),
        )
    if name == "spinor_so5":
        b = (6 if n_out > 120 else 5) if b_dim is None else int(b_dim)
        K = 2 if compact else (8 if stride >= 8 else 6)
        rms_flag = (beta is not None and not learn_beta) if use_rms is None else bool(use_rms)
        if beta is None:
            b_val = critical_beta(stride, c0=2.0) if stride > 1 else 1.0
        else:
            b_val = float(beta)
        return SpinorSO5HolonomySSM(
            vocab, n_out=n_out, n_heads=K, b=b, beta_init=b_val, learn_beta=learn_beta,
            use_rms=rms_flag, pade_sq=1, eval_chunk_size=128,
            diverse_init=((not rms_flag) and stride <= 1),
        )
    if name == "cayley_umps":
        K = 2 if compact else 4
        chi = 4 if compact else 8
        b_val = critical_beta(stride, c0=2.0) if beta is None else float(beta)
        return CayleyUMPS(vocab, n_out=n_out, n_heads=K, chi=chi, beta=b_val, learn_beta=learn_beta)
    if name == "spinor_u4":
        K = 4 if compact else 10
        b_val = (0.36 if stride <= 1 else critical_beta(stride, c0=2.0)) if beta is None else float(beta)
        return SpinorU4HolonomySSM(vocab, n_out=n_out, n_heads=K, beta_init=b_val, pade_sq=1)
    if name == "naive_real_cayley":
        K = 4 if compact else 12
        return NaiveRealCayleySSM(vocab, n_out=n_out, n_heads=K, b=4, init_std=0.25)
    if name == "abelian_o1_ssm":
        return AbelianNegDiagSSM(vocab, n_out=n_out, d=(16 if compact else 32))
    # Fair parameter-matched neural baselines (~65K params on S_5, ~115K on S_6; hd % 8 == 0 for Flash SDPA)
    n_layers = 1 if compact else 2
    if n_out > 120:
        target = n_params(CPQCHSpinorSSM(vocab, n_out=n_out, n_heads=(2 if compact else 4), b=5))
    else:
        target = n_params(CayleyUMPS(vocab, n_out=n_out, n_heads=(2 if compact else 4), chi=(4 if compact else 8)))
    mixer_key = "gated_deltanet_s5" if name == "gated_deltanet" else name
    best_d, best_gap = (32 if compact else 64), float("inf")
    for d in range(16, 257, 8):
        if mixer_key == "transformer" and d % 32 != 0:
            continue  # heads=4 -> hd = d//4 must be multiple of 8 for Flash/MemEfficient SDPA at T=16,384
        if mixer_key in ("gated_deltanet_s5", "deltaproduct_nh2", "deltaproduct_nh4") and d % 8 != 0:
            continue
        cnt = n_params(SeqModel(mixer_key, vocab, n_out, d, n_layers))
        if abs(cnt - target) < best_gap:
            best_d, best_gap = d, abs(cnt - target)
        elif cnt > target:
            break
    torch.manual_seed(seed)
    return SeqModel(mixer_key, vocab, n_out, best_d, n_layers)


def build_zero_bptt(name: str, vocab: int, n_out: int, seed: int, device: str, **kw) -> HankelLyapunovCell:
    return HankelLyapunovCell(vocab, n_out, stab=ZERO_BPTT[name], seed=seed, device=device, **kw)
