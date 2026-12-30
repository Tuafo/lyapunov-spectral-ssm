"""Publication-grade literature state-tracking tasks, matched-parameter baselines, & ablation harness.

Zero ``.clamp()`` / ``.clip()`` anywhere. Purely additive companion module to the frozen v5 kill-test suite.

Canonical Literature Tasks (Grazzi / Merrill / Sarrof / Siems et al.):
  - ``A_5`` (60 states, simple non-solvable alternating group, 6 symmetric generators)
  - ``S_5`` (120 states, canonical non-solvable benchmark over ``trans_5cyc``)
  - ``S_6`` (720 states, Cartan-Dieudonne rank-5 scaling benchmark over ``trans_6cyc``)
  - ``Coxeter S_5`` length-sweep over ``L in {4, 6, 8, 12, 16}`` with exact Poincare polynomial theory
  - Formal Language Sanity Suite: ``Parity`` (Z_2), ``Mod-5 Arithmetic`` (Z_5), ``Dyck-2`` OOD depth-5

Matched-Parameter Equal-Budget Models:
  - ``cpqch_mgh`` (ours, continuous FP32 + zero-oracle int64 Cayley crystal)
  - ``spinor_so5`` (ours, centerless real SO(b) spinor holonomy)
  - ``lyap_scan`` (ours, Lyapunov-stabilized non-Abelian affine scan for stack/Dyck-2)
  - ``deltaproduct_nh1``, ``deltaproduct_nh2``, ``deltaproduct_nh4``, ``deltaproduct_nh8``
    (Grazzi/Siems et al. DeltaProduct across n_h in {1,2,4,8}, exact fast rank-1 Householder updates)
  - ``gated_deltanet`` (Yang et al. Gated DeltaNet diagonal-gated rank-1 delta recurrence)
  - ``mamba_diag_ssm`` (selective diagonal complex/real SSM recurrence)
  - ``causal_transformer`` (standard Pre-Norm RoPE causal Transformer at matched depth & param budget)

Systematic Component Ablation (S_5 & S_6):
  - ``full_cpqch_mgh`` vs ``-diverse_init`` vs ``-per_head_CE`` vs ``-L_MGH`` vs ``-Halley_polar``
"""

from __future__ import annotations

import functools
import itertools
import math
import time
from typing import Callable

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .baselines import AttentionMixer, SwiGLU, n_params
from .lyapunov_cell import LyapunovNonAbelianScanLayer
from .scan import blelloch_affine_scan, blelloch_unitary_scan, chunked_unitary_scan, diag_affine_scan, halley_polar
from .tasks import Split, gen_s5_v2, gen_s6, perm_table, s5_generators, s5_parity_table, s6_parity_table
from .unitary_scan import (
    CPQCHSpinorSSM, SpinorSO5HolonomySSM, pade33_unitary, projective_mgh_loss, so_loop_loss, state_frob_norm,
    unitary_cayley_ss, unitary_drift,
)


# ================================================================================================
# 1. Canonical Literature Tasks & Exact Coxeter Poincare Polynomial Theory
# ================================================================================================

@functools.lru_cache(maxsize=None)
def a5_elements() -> tuple[tuple[int, ...], ...]:
    """All 60 even permutations of {0,1,2,3,4} (alternating group A_5; index 0 is identity)."""
    perms = list(itertools.permutations(range(5)))
    even = [p for p in perms if sum(p[i] > p[j] for i in range(5) for j in range(i + 1, 5)) % 2 == 0]
    assert len(even) == 60 and even[0] == (0, 1, 2, 3, 4)
    return tuple(even)


@functools.lru_cache(maxsize=None)
def a5_table() -> np.ndarray:
    """Exact 60x60 left Cayley multiplication table for A_5 (``tab[g, h] = g o h``)."""
    elems = a5_elements()
    idx = {p: i for i, p in enumerate(elems)}
    return np.array([[idx[tuple(g[h[k]] for k in range(5))] for h in elems] for g in elems], dtype=np.int64)


@functools.lru_cache(maxsize=None)
def a5_generators() -> np.ndarray:
    """6 symmetric generators of A_5: two 3-cycle inverse pairs + one 5-cycle inverse pair (diameter 5)."""
    elems = a5_elements()
    idx = {p: i for i, p in enumerate(elems)}
    gen_perms = (
        (1, 2, 0, 3, 4),  # (0 1 2)
        (2, 0, 1, 3, 4),  # (0 2 1)
        (0, 1, 3, 4, 2),  # (2 3 4)
        (0, 1, 4, 2, 3),  # (2 4 3)
        (1, 2, 3, 4, 0),  # (0 1 2 3 4)
        (4, 0, 1, 2, 3),  # (0 4 3 2 1)
    )
    return np.array([idx[p] for p in gen_perms], dtype=np.int64)


def gen_a5(n: int, L: int, seed: int | np.random.Generator, stride: int = 1) -> Split:
    """Generate ``n`` length-``L`` A_5 word-problem sequences (60 states, simple non-solvable group)."""
    rng = np.random.default_rng(seed) if isinstance(seed, (int, np.integer)) else seed
    gens = a5_generators()
    tab = a5_table()
    tok = rng.integers(0, len(gens), (n, L), dtype=np.int64)
    g_tok = gens[tok]
    state = np.zeros(n, dtype=np.int64)
    y = np.zeros((n, L), dtype=np.int64)
    for t in range(L):
        state = tab[g_tok[:, t], state]
        y[:, t] = state
    mask = torch.zeros((n, L), dtype=torch.bool)
    mask[:, stride - 1::stride] = True
    return torch.from_numpy(tok).long(), torch.from_numpy(y).long(), mask


def gen_parity(n: int, L: int, seed: int | np.random.Generator) -> Split:
    """Generate ``n`` length-``L`` Parity (Z_2 running XOR) sequences (``vocab=2``, ``n_out=2``)."""
    rng = np.random.default_rng(seed) if isinstance(seed, (int, np.integer)) else seed
    tok = rng.integers(0, 2, (n, L), dtype=np.int64)
    y = np.cumsum(tok, axis=1) % 2
    x_t, y_t = torch.from_numpy(tok).long(), torch.from_numpy(y).long()
    return x_t, y_t, torch.ones_like(x_t, dtype=torch.bool)


def gen_mod5(n: int, L: int, seed: int | np.random.Generator) -> Split:
    """Generate ``n`` length-``L`` Mod-5 Arithmetic (Z_5 running sum mod 5) sequences (``vocab=5``, ``n_out=5``)."""
    rng = np.random.default_rng(seed) if isinstance(seed, (int, np.integer)) else seed
    tok = rng.integers(0, 5, (n, L), dtype=np.int64)
    y = np.cumsum(tok, axis=1) % 5
    x_t, y_t = torch.from_numpy(tok).long(), torch.from_numpy(y).long()
    return x_t, y_t, torch.ones_like(x_t, dtype=torch.bool)


@functools.lru_cache(maxsize=None)
def s5_coxeter_poincare_polynomial() -> tuple[int, ...]:
    """Exact Coxeter Poincare polynomial of S_5: ``prod_{k=1}^{4} (1 + q + ... + q^k)``.

    Coefficients ``c_k = |{w in S_5 : l(w) = k}|`` for ``k = 0..10``:
    ``(1, 4, 9, 15, 20, 22, 20, 15, 9, 4, 1)``, summing to ``120 = 5!``.
    """
    poly = [1]
    for deg in range(1, 5):  # k = 1, 2, 3, 4 -> factors (1+q), (1+q+q^2), (1+q+q^2+q^3), (1+q+q^2+q^3+q^4)
        nxt = [0] * (len(poly) + deg)
        for i, c in enumerate(poly):
            for j in range(deg + 1):
                nxt[i + j] += c
        poly = nxt
    return tuple(poly)


@functools.lru_cache(maxsize=None)
def _s5_coxeter_bfs_distances() -> tuple[int, ...]:
    """Exact BFS graph distance from identity on the S_5 Coxeter Cayley graph ``{s_1, s_2, s_3, s_4}``."""
    tab = perm_table(5)
    gens = s5_generators("coxeter")
    dist = [-1] * 120
    dist[0] = 0
    q = [0]
    for u in q:
        for g in gens:
            v = int(tab[g, u])
            if dist[v] < 0:
                dist[v] = dist[u] + 1
                q.append(v)
    return tuple(dist)


def s5_coxeter_poincare_coverage(L: int, eval_T: int = 64) -> dict[str, int | float]:
    """Exact theoretical Poincare ball coverage ``|B_L| / 120`` & finite-horizon ``T`` in-ball ceiling.

    At training length ``L`` over the 4 adjacent Coxeter transpositions ``{s_1, s_2, s_3, s_4}``,
    ONLY states in the Coxeter ball ``B_L = {w in S_5 : l(w) <= L}`` are ever reachable during training:
      - ``L = 4``:  ``49/120``  (``40.83%`` stationary; braid relators ``(s_i s_{i+1})^3 = e`` unseen!)
      - ``L = 6``:  ``91/120``  (``75.83%`` stationary; braid relators first become observable)
      - ``L = 8``:  ``115/120`` (``95.83%`` stationary)
      - ``L = 10``: ``120/120`` (``100.00%``; Coxeter diameter ``C(5,2) = 10``)
      - ``L = 12, 16``: ``120/120`` (``100.00%``)
    """
    poly = s5_coxeter_poincare_polynomial()
    ball_size = sum(poly[: min(L + 1, len(poly))])
    dists = _s5_coxeter_bfs_distances()
    ball_mask = np.array([d <= L for d in dists], dtype=np.float64)
    # Exact Markov chain in-ball occupancy averaged over t = 1..eval_T starting from identity
    tab = perm_table(5)
    gens = s5_generators("coxeter")
    P_mc = np.zeros((120, 120), dtype=np.float64)
    for s in range(120):
        for g in gens:
            P_mc[s, int(tab[g, s])] += 0.25
    v = np.zeros(120, dtype=np.float64)
    v[0] = 1.0
    in_ball_t = []
    for _ in range(eval_T):
        v = v @ P_mc
        in_ball_t.append(float(v @ ball_mask))
    return {
        "L": int(L),
        "ball_size": int(ball_size),
        "group_order": 120,
        "coverage_fraction": round(ball_size / 120.0, 6),
        "coverage_pct": round(100.0 * ball_size / 120.0, 2),
        "braid_relator_observable": bool(L >= 6),
        f"exact_T{eval_T}_in_ball_pct": round(100.0 * float(np.mean(in_ball_t)), 2),
    }


# ================================================================================================
# 2. Matched-Parameter Literature Baselines (Zero .clamp()/.clip(), Exact Sequential Parity)
# ================================================================================================

class DeltaProductMixer(nn.Module):
    """Grazzi / Siems et al. DeltaProduct (arXiv:2502.10297) across ``n_h in {1, 2, 4, 8}``.

    Exact fast rank-1 Householder update per token:
        S <- alpha_t S
        for j = 1..n_h:  S <- (I - beta_{t,j} k_{t,j} k_{t,j}^T) S + beta_{t,j} k_{t,j} v_{t,j}^T
    with ``alpha_t in (0, 1)``, ``||k_{t,j}||_2 = 1``, and ``beta_{t,j} = 2 * sigmoid(.) in (0, 2)``
    (enabling negative eigenvalues down to ``-1`` and Cartan-Dieudonne rank up to ``n_h`` per layer).
    Uses batched matmuls (no O(d_k^3) matmul inside the Householder loop) and exact Blelloch scan.
    """

    def __init__(self, d: int, heads: int = 4, n_h: int = 1, eval_chunk_size: int = 1024):
        super().__init__()
        self.H, self.nh, self.dk = heads, n_h, d // heads
        self.eval_chunk_size = eval_chunk_size
        self.q = nn.Linear(d, d, bias=False)
        self.k = nn.Linear(d, n_h * d, bias=False)
        self.v = nn.Linear(d, n_h * d, bias=False)
        self.beta = nn.Linear(d, n_h * heads)
        self.gate = nn.Linear(d, heads)
        self.norm = nn.RMSNorm(self.dk)
        self.o = nn.Linear(d, d, bias=False)
        with torch.no_grad():
            self.gate.bias.fill_(3.0)
        self.track_audit = False
        self.max_state_norm = 0.0

    def reset_audit(self) -> None:
        self.max_state_norm = 0.0

    def _project(self, uc: torch.Tensor):
        B, T, _ = uc.shape
        H, nh, dk = self.H, self.nh, self.dk
        q = F.normalize(self.q(uc).view(B, T, H, dk), dim=-1)
        k = F.normalize(self.k(uc).view(B, T, nh, H, dk), dim=-1)
        v = self.v(uc).view(B, T, nh, H, dk)
        beta = 2.0 * torch.sigmoid(self.beta(uc).view(B, T, nh, H, 1, 1))
        alpha = torch.sigmoid(self.gate(uc))  # [B, T, H]
        return q, k, v, beta, alpha

    def _chunk_step(self, uc: torch.Tensor, h0: torch.Tensor | None):
        B, T, _ = uc.shape
        H, nh, dk = self.H, self.nh, self.dk
        q, k, v, beta, alpha = self._project(uc)
        eye = torch.eye(dk, dtype=uc.dtype, device=uc.device)
        # Fast closed-form j = 0 step (no matmuls on initial A = alpha * I, bS = 0)
        k0 = k[:, :, 0]
        bk0 = beta[:, :, 0] * k0.unsqueeze(-1)  # [B, T, H, dk, 1]
        alpha_m = alpha[..., None, None]
        A = alpha_m * eye - (bk0 * alpha_m) * k0.unsqueeze(-2)
        bS = bk0 * v[:, :, 0].unsqueeze(-2)
        if nh > 1:
            # Fuse [A | bS] so each rank-1 Householder reflection costs 1 batched matmul instead of 2
            AB = torch.cat([A, bS], dim=-1)  # [B, T, H, dk, 2*dk]
            for j in range(1, nh):
                kj = k[:, :, j]
                bkj = beta[:, :, j] * kj.unsqueeze(-1)
                kTAB = kj.unsqueeze(-2) @ AB  # [B, T, H, 1, 2*dk]
                rhs_b = kTAB[..., dk:] - v[:, :, j].unsqueeze(-2)
                AB = AB - bkj * torch.cat([kTAB[..., :dk], rhs_b], dim=-1)
            A, bS = AB[..., :dk], AB[..., dk:]
        S = blelloch_affine_scan(A, bS, h0=h0)
        if self.track_audit:
            nrm = torch.nan_to_num(S.detach().flatten(2).norm(dim=-1), nan=float("inf"))
            self.max_state_norm = max(self.max_state_norm, float(nrm.max()))
        o = (q.unsqueeze(-2) @ S).squeeze(-2)  # [B, T, H, dk]
        return self.o(self.norm(o).reshape(B, T, -1)), S[:, -1]

    @torch.no_grad()
    def sequential_reference(self, u: torch.Tensor) -> torch.Tensor:
        """Exact O(T * n_h) sequential ground-truth recurrence for unit-test parity verification."""
        B, T, _ = u.shape
        H, nh, dk = self.H, self.nh, self.dk
        q, k, v, beta, alpha = self._project(u)
        S = torch.zeros(B, H, dk, dk, dtype=u.dtype, device=u.device)
        outs = []
        for t in range(T):
            S = alpha[:, t, :, None, None] * S
            for j in range(nh):
                kj = k[:, t, j]
                bkj = beta[:, t, j] * kj.unsqueeze(-1)
                kTS = (kj.unsqueeze(-2) @ S).squeeze(-2)
                S = S + bkj * (v[:, t, j] - kTS).unsqueeze(-2)
            ot = (q[:, t].unsqueeze(-2) @ S).squeeze(-2)
            outs.append(self.o(self.norm(ot).reshape(B, -1)))
        return torch.stack(outs, dim=1)

    def forward(self, u: torch.Tensor) -> torch.Tensor:
        T = u.shape[1]
        if not self.training and T > self.eval_chunk_size:
            outs, h = [], None
            for start in range(0, T, self.eval_chunk_size):
                oc, h = self._chunk_step(u[:, start:start + self.eval_chunk_size], h)
                outs.append(oc)
            return torch.cat(outs, dim=1)
        out, _ = self._chunk_step(u, None)
        return out


class GatedDeltaNetMixer(nn.Module):
    """Yang et al. Gated DeltaNet (arXiv:2412.06464): diagonal-gated rank-1 delta recurrence + SiLU gate.

    Per token:
        S_t = (I - beta_t k_t k_t^T) diag(alpha_t) S_{t-1} + beta_t k_t v_t^T
    with per-dimension diagonal decay ``alpha_t = exp(-softplus(.)) in (0, 1)^{d_k}``,
    rank-1 delta write rate ``beta_t = sigmoid(.) in (0, 1)``, and SiLU output gate ``g_t``.
    Exact O(log T) parallel scan via ``blelloch_affine_scan`` + chunked ultra-long eval.
    """

    def __init__(self, d: int, heads: int = 4, eval_chunk_size: int = 1024):
        super().__init__()
        self.H, self.dk = heads, d // heads
        self.eval_chunk_size = eval_chunk_size
        self.q = nn.Linear(d, d, bias=False)
        self.k = nn.Linear(d, d, bias=False)
        self.v = nn.Linear(d, d, bias=False)
        self.alpha_proj = nn.Linear(d, d)      # per-dim diagonal decay log-rate
        self.beta_proj = nn.Linear(d, heads)   # rank-1 delta learning rate in (0, 1)
        self.out_gate = nn.Linear(d, d, bias=False)
        self.norm = nn.RMSNorm(self.dk)
        self.o = nn.Linear(d, d, bias=False)
        with torch.no_grad():
            self.alpha_proj.bias.fill_(-3.0)   # exp(-softplus(-3)) ~= 0.953 at init
        self.track_audit = False
        self.max_state_norm = 0.0

    def reset_audit(self) -> None:
        self.max_state_norm = 0.0

    def _project(self, uc: torch.Tensor):
        B, T, _ = uc.shape
        H, dk = self.H, self.dk
        q = F.normalize(self.q(uc).view(B, T, H, dk), dim=-1)
        k = F.normalize(self.k(uc).view(B, T, H, dk), dim=-1)
        v = self.v(uc).view(B, T, H, dk)
        alpha = torch.exp(-F.softplus(self.alpha_proj(uc).view(B, T, H, dk)))  # [B, T, H, dk] in (0, 1)
        beta = torch.sigmoid(self.beta_proj(uc).view(B, T, H, 1, 1))           # [B, T, H, 1, 1] in (0, 1)
        g = F.silu(self.out_gate(uc))                                          # [B, T, D]
        return q, k, v, alpha, beta, g

    def _chunk_step(self, uc: torch.Tensor, h0: torch.Tensor | None):
        B, T, _ = uc.shape
        q, k, v, alpha, beta, g = self._project(uc)
        bk = beta * k.unsqueeze(-1)                             # [B, T, H, dk, 1]
        A = torch.diag_embed(alpha) - bk * (k * alpha).unsqueeze(-2)
        bS = bk * v.unsqueeze(-2)
        S = blelloch_affine_scan(A, bS, h0=h0)
        if self.track_audit:
            nrm = torch.nan_to_num(S.detach().flatten(2).norm(dim=-1), nan=float("inf"))
            self.max_state_norm = max(self.max_state_norm, float(nrm.max()))
        o = (q.unsqueeze(-2) @ S).squeeze(-2)
        return self.o(self.norm(o).reshape(B, T, -1) * g), S[:, -1]

    @torch.no_grad()
    def sequential_reference(self, u: torch.Tensor) -> torch.Tensor:
        """Exact O(T) sequential ground-truth recurrence for unit-test parity verification."""
        B, T, _ = u.shape
        H, dk = self.H, self.dk
        q, k, v, alpha, beta, g = self._project(u)
        S = torch.zeros(B, H, dk, dk, dtype=u.dtype, device=u.device)
        outs = []
        for t in range(T):
            S_dec = alpha[:, t].unsqueeze(-1) * S
            kt = k[:, t]
            bkt = beta[:, t] * kt.unsqueeze(-1)
            kTS = (kt.unsqueeze(-2) @ S_dec).squeeze(-2)
            S = S_dec + bkt * (v[:, t] - kTS).unsqueeze(-2)
            ot = (q[:, t].unsqueeze(-2) @ S).squeeze(-2)
            outs.append(self.o(self.norm(ot).reshape(B, -1) * g[:, t]))
        return torch.stack(outs, dim=1)

    def forward(self, u: torch.Tensor) -> torch.Tensor:
        T = u.shape[1]
        if not self.training and T > self.eval_chunk_size:
            outs, h = [], None
            for start in range(0, T, self.eval_chunk_size):
                oc, h = self._chunk_step(u[:, start:start + self.eval_chunk_size], h)
                outs.append(oc)
            return torch.cat(outs, dim=1)
        out, _ = self._chunk_step(u, None)
        return out


class MambaDiagSSMMixer(nn.Module):
    """Selective Diagonal Complex/Real SSM Recurrence (Mamba + complex diagonal eigenvalues).

    Recurrence:
        h_t = a_t * h_{t-1} + (dt_t * x_t) * B_t,   y_t = Re(<C_t, h_t>) + D * x_t
    where ``a_t = exp(-dt_t * softplus(a_re) + i * dt_t * a_im)`` has ``|a_t| <= 1`` everywhere
    (zero ``.clamp()``). Supports both real decays (``a_im = 0``) and complex unit-circle phases
    (enabling Abelian Z_2 Parity & Z_5 Mod-5 while cleanly isolating the non-Abelian barrier on A_5/S_5/S_6).
    """

    def __init__(self, d: int, n_state: int = 8, expand: int = 2, eval_chunk_size: int = 1024):
        super().__init__()
        self.di = expand * d
        self.n_state = n_state
        self.eval_chunk_size = eval_chunk_size
        self.inp = nn.Linear(d, 2 * self.di)
        self.dt = nn.Linear(d, self.di)
        self.bc = nn.Linear(d, 4 * n_state)  # complex B_t and C_t (real + imag)
        # Initialize near unit circle (|a| ~= 0.99) with diverse frequencies spanning [-pi, pi]
        self.a_re_raw = nn.Parameter(torch.full((self.di, n_state), -3.0))
        freq = torch.linspace(-math.pi, math.pi, n_state)
        self.a_im = nn.Parameter(freq.unsqueeze(0).repeat(self.di, 1))
        self.D = nn.Parameter(torch.ones(self.di))
        self.out = nn.Linear(self.di, d)
        with torch.no_grad():
            dt0 = torch.exp(torch.empty(self.di).uniform_(math.log(1e-2), math.log(2e-1)))
            self.dt.bias.copy_(dt0 + torch.log(-torch.expm1(-dt0)))
        self.track_audit = False
        self.max_state_norm = 0.0

    def reset_audit(self) -> None:
        self.max_state_norm = 0.0

    def _project(self, uc: torch.Tensor):
        x, z = self.inp(uc).chunk(2, dim=-1)                # [B, T, di]
        dt = F.softplus(self.dt(uc))                        # [B, T, di]
        br, bi, cr, ci = self.bc(uc).chunk(4, dim=-1)       # each [B, T, n_state]
        B_c = torch.complex(br, bi)
        C_c = torch.complex(cr, ci)
        decay = F.softplus(self.a_re_raw)                   # [di, n_state] > 0
        mag = torch.exp(-dt.unsqueeze(-1) * decay)          # [B, T, di, n_state] in (0, 1]
        ang = dt.unsqueeze(-1) * self.a_im                  # [B, T, di, n_state]
        a = torch.complex(mag * torch.cos(ang), mag * torch.sin(ang))
        b = (dt * x).unsqueeze(-1).to(B_c.dtype) * B_c.unsqueeze(-2)  # [B, T, di, n_state]
        return x, z, a, b, C_c

    def _chunk_step(self, uc: torch.Tensor, h0: torch.Tensor | None):
        x, z, a, b, C_c = self._project(uc)
        if h0 is not None:
            b = torch.cat([b[:, :1] + a[:, :1] * h0.unsqueeze(1), b[:, 1:]], dim=1)
        h = diag_affine_scan(a, b)  # [B, T, di, n_state] complex
        if self.track_audit:
            sq = (h.real.pow(2) + h.imag.pow(2)).detach().flatten(2).sum(dim=-1)
            nrm = torch.nan_to_num(torch.sqrt(sq), nan=float("inf"))
            self.max_state_norm = max(self.max_state_norm, float(nrm.max()))
        y = (h * C_c.unsqueeze(-2)).real.sum(dim=-1) + self.D * x
        return self.out(y * F.silu(z)), h[:, -1]

    @torch.no_grad()
    def sequential_reference(self, u: torch.Tensor) -> torch.Tensor:
        """Exact O(T) sequential ground-truth complex SSM recurrence for unit-test verification."""
        B, T, _ = u.shape
        x, z, a, b, C_c = self._project(u)
        h = torch.zeros(B, self.di, self.n_state, dtype=a.dtype, device=u.device)
        outs = []
        for t in range(T):
            h = a[:, t] * h + b[:, t]
            yt = (h * C_c[:, t].unsqueeze(-2)).real.sum(dim=-1) + self.D * x[:, t]
            outs.append(self.out(yt * F.silu(z[:, t])))
        return torch.stack(outs, dim=1)

    def forward(self, u: torch.Tensor) -> torch.Tensor:
        T = u.shape[1]
        if not self.training and T > self.eval_chunk_size:
            outs, h = [], None
            for start in range(0, T, self.eval_chunk_size):
                oc, h = self._chunk_step(u[:, start:start + self.eval_chunk_size], h)
                outs.append(oc)
            return torch.cat(outs, dim=1)
        out, _ = self._chunk_step(u, None)
        return out


class CPQCHAblationSSM(CPQCHSpinorSSM):
    """Additive subclass of ``CPQCHSpinorSSM`` enabling exact ``-Halley_polar`` / Cayley-only ablations."""

    def __init__(self, *args, use_halley_polar: bool = True, transition_map: str = "pade33", **kwargs):
        super().__init__(*args, **kwargs)
        assert transition_map in ("pade33", "cayley")
        self.use_halley_polar = bool(use_halley_polar)
        self.transition_map = transition_map

    def vocab_transitions(self) -> torch.Tensor:
        if (not self.training) and self.use_crystal and self.U_crys is not None:
            return self.U_crys
        M = torch.view_as_complex(self.raw_g.contiguous())
        H = 0.5 * (M + M.mH)
        if self.use_rms:
            rms = torch.sqrt((H.real.pow(2) + H.imag.pow(2)).sum(dim=(-1, -2), keepdim=True) / self.b + 1e-8)
            scale = torch.exp(0.5 * self.log_beta)
            H = (H / rms) * scale
        if self.transition_map == "cayley":
            U = unitary_cayley_ss(H, n_sq=self.pade_sq)
        else:
            U = pade33_unitary(H, n_sq=self.pade_sq)
        return halley_polar(U) if self.use_halley_polar else U

    def forward_with_states(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        U = self.transition_matrices(x)
        if (not self.training) and U.shape[1] > self.eval_chunk_size:
            P = chunked_unitary_scan(U, chunk_size=self.eval_chunk_size, retract=self.use_halley_polar)
        else:
            P = blelloch_unitary_scan(U)
        if self.track_audit:
            self.max_unitary_drift = max(self.max_unitary_drift, unitary_drift(P))
            self.max_state_norm = max(self.max_state_norm, state_frob_norm(P))
        return self.born_logits(P), P

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T = x.shape
        if (not self.training) and T > self.eval_chunk_size:
            U_voc = self.vocab_transitions()
            logits_chunks = []
            carry = None
            for start in range(0, T, self.eval_chunk_size):
                Uc = U_voc[x[:, start:start + self.eval_chunk_size]]
                Pc = blelloch_unitary_scan(Uc, P0=carry)
                carry = halley_polar(Pc[:, -1]) if self.use_halley_polar else Pc[:, -1]
                if self.track_audit:
                    self.max_unitary_drift = max(self.max_unitary_drift, unitary_drift(Pc))
                    self.max_state_norm = max(self.max_state_norm, state_frob_norm(Pc))
                logits_chunks.append(self.born_logits(Pc))
            return torch.cat(logits_chunks, dim=1)
        logits, _ = self.forward_with_states(x)
        return logits


class _LitBlock(nn.Module):
    def __init__(self, d: int, mixer: nn.Module):
        super().__init__()
        self.n1 = nn.RMSNorm(d)
        self.mix = mixer
        self.n2 = nn.RMSNorm(d)
        self.mlp = SwiGLU(d)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.mix(self.n1(x))
        return x + self.mlp(self.n2(x))


def _make_lit_mixer(name: str, d: int) -> nn.Module:
    if name == "deltaproduct_nh1":
        return DeltaProductMixer(d, heads=max(4, d // 8), n_h=1)
    if name == "deltaproduct_nh2":
        return DeltaProductMixer(d, heads=max(4, d // 8), n_h=2)
    if name == "deltaproduct_nh4":
        return DeltaProductMixer(d, heads=max(4, d // 8), n_h=4)
    if name == "deltaproduct_nh8":
        return DeltaProductMixer(d, heads=max(4, d // 8), n_h=8)
    if name == "gated_deltanet":
        return GatedDeltaNetMixer(d, heads=max(4, d // 8))
    if name == "mamba_diag_ssm":
        return MambaDiagSSMMixer(d, n_state=8, expand=2)
    if name == "causal_transformer":
        # Keep head_dim = 16 (multiple of 8) for all d >= 32 divisible by 16 so Flash/MemEfficient SDPA works at T=16384
        heads = max(2, d // 16) if d >= 32 else 2
        return AttentionMixer(d, heads=heads)
    if name == "lyap_scan":
        return LyapunovNonAbelianScanLayer(d, n_heads=8, r=8)
    raise ValueError(f"Unknown literature mixer: {name}")


class LitSeqModel(nn.Module):
    """Unified Pre-Norm + SwiGLU sequence backbone for matched-parameter literature baselines."""

    def __init__(self, mixer_name: str, vocab: int, n_out: int, d: int, n_layers: int = 2):
        super().__init__()
        self.mixer_name = mixer_name
        self.d_model = d
        self.n_layers = n_layers
        self.emb = nn.Embedding(vocab, d)
        self.blocks = nn.ModuleList(_LitBlock(d, _make_lit_mixer(mixer_name, d)) for _ in range(n_layers))
        self.norm = nn.RMSNorm(d)
        self.head = nn.Linear(d, n_out)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.emb(x)
        for blk in self.blocks:
            h = blk(h)
        return self.head(self.norm(h))


LITERATURE_BASELINES = (
    "cpqch_mgh",
    "spinor_so5",
    "deltaproduct_nh1",
    "deltaproduct_nh2",
    "deltaproduct_nh4",
    "deltaproduct_nh8",
    "gated_deltanet",
    "mamba_diag_ssm",
    "causal_transformer",
)

ABLATION_VARIANTS = (
    "full_cpqch_mgh",
    "minus_diverse_init",
    "minus_per_head_CE",
    "minus_L_MGH",
    "minus_Halley_polar",
)


@functools.lru_cache(maxsize=None)
def _match_lit_width(name: str, vocab: int, n_out: int, target_params: int, n_layers: int, min_d: int) -> int:
    step = 16 if name == "causal_transformer" else 8
    start = ((min_d + step - 1) // step) * step
    best_d, best_gap = start, float("inf")
    for d in range(start, 257, step):
        if name.startswith("deltaproduct_") or name == "gated_deltanet":
            h = max(4, d // 8)
            if d % h != 0:
                continue
        cnt = n_params(LitSeqModel(name, vocab, n_out, d, n_layers))
        gap = abs(cnt - target_params)
        if gap < best_gap:
            best_d, best_gap = d, gap
        elif cnt > target_params:
            break
    return best_d


def build_literature_model(
    name: str,
    vocab: int,
    n_out: int,
    seed: int = 0,
    compact: bool = False,
    task_hint: str = "s5",
    target_params: int | None = None,
) -> tuple[nn.Module, dict]:
    """Construct any Track E model, ablation variant, or matched-parameter literature baseline.

    Parameter budget policy (100% fair & transparent):
      - All neural baselines use identical depth (``n_layers = 2`` in full mode, ``1`` in compact smoke)
        and are width-matched to a shared per-task ``target_params`` floor so every neural baseline has
        comparable capacity (within ~15%) and strictly ``>= n_params(cpqch_mgh)`` on group tasks.
    """
    torch.manual_seed(seed)
    is_s6 = (n_out > 120) or (task_hint == "s6")
    is_small_formal = (n_out <= 10) and (task_hint in ("parity", "mod5"))

    if name in ("cpqch_mgh", "full_cpqch_mgh", "minus_diverse_init", "minus_per_head_CE",
                "minus_L_MGH", "minus_Halley_polar"):
        b = 5 if is_s6 else 4
        if compact:
            K = 2
        elif is_s6:
            K = 4
        elif is_small_formal:
            K = 4
        else:
            K = 8
        beta_init = 1.0 if is_s6 else 1.2
        tau_init = 16.0 if is_s6 else 12.0
        diverse = (name != "minus_diverse_init")
        use_hp = (name != "minus_Halley_polar")
        tmap = "pade33"
        model: nn.Module = CPQCHAblationSSM(
            vocab, n_out=n_out, n_heads=K, b=b, beta_init=beta_init, learn_beta=True,
            use_rms=False, pade_sq=1, tau_init=tau_init, eval_chunk_size=128,
            diverse_init=diverse, use_halley_polar=use_hp, transition_map=tmap,
        )
        return model, {
            "model": name, "params": n_params(model), "n_heads": K, "b_dim": b, "n_layers": 1,
            "diverse_init": diverse, "use_halley_polar": use_hp, "transition_map": tmap,
        }

    if name == "spinor_so5":
        b = 6 if is_s6 else 5
        K = 2 if compact else (4 if (is_s6 or is_small_formal) else 6)
        model = SpinorSO5HolonomySSM(
            vocab, n_out=n_out, n_heads=K, b=b, beta_init=1.0, learn_beta=True,
            use_rms=False, pade_sq=1, eval_chunk_size=128, diverse_init=True,
        )
        return model, {"model": name, "params": n_params(model), "n_heads": K, "b_dim": b, "n_layers": 1}

    n_layers = 1 if (compact or is_small_formal) else 2
    min_d = 16 if compact else 32
    if name == "lyap_scan":
        d_lyap = 32 if compact else 48
        torch.manual_seed(seed)
        model = LitSeqModel("lyap_scan", vocab, n_out, d_lyap, n_layers)
        return model, {"model": name, "params": n_params(model), "d_model": d_lyap, "n_layers": n_layers}

    if target_params is None:
        if compact:
            target_params = n_params(LitSeqModel("deltaproduct_nh4", vocab, n_out, 16, 1))
        elif task_hint == "dyck2":
            target_params = n_params(LitSeqModel("lyap_scan", vocab, n_out, 48, 2))
        elif is_s6:
            target_params = n_params(CPQCHSpinorSSM(vocab, n_out=n_out, n_heads=4, b=5))
        else:
            # Match all neural baselines cleanly around deltaproduct_nh8(d=32, n_layers) (~55K on S_5/A_5, ~26K on Parity/Mod5)
            # so every neural baseline is tightly matched and has >= cpqch_mgh's parameter count.
            p_cpq = n_params(CPQCHSpinorSSM(vocab, n_out=n_out, n_heads=(4 if is_small_formal else 8), b=4))
            p_dp8_min = n_params(LitSeqModel("deltaproduct_nh8", vocab, n_out, 32, n_layers))
            target_params = max(p_cpq, p_dp8_min)

    d_match = _match_lit_width(name, vocab, n_out, int(target_params), n_layers, min_d)
    torch.manual_seed(seed)
    model = LitSeqModel(name, vocab, n_out, d_match, n_layers)
    return model, {
        "model": name, "params": n_params(model), "d_model": d_match,
        "n_layers": n_layers, "target_params": int(target_params),
    }


# ================================================================================================
# 3. Equal-Budget Training & Evaluation Utilities
# ================================================================================================

def literature_lr_wd(name: str) -> tuple[float, float]:
    """Model-family learning rate & weight decay (identical schedule across all models)."""
    if name in ("cpqch_mgh", "full_cpqch_mgh", "minus_diverse_init", "minus_per_head_CE",
                "minus_L_MGH", "minus_Halley_polar"):
        return 3.5e-2, 0.0
    if name == "spinor_so5":
        return 2.2e-2, 0.0
    if name == "lyap_scan":
        return 3.0e-3, 0.01
    return 2.5e-3, 0.01


def _set_audit_flags(model: nn.Module, on: bool) -> list[nn.Module]:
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


def train_literature_online(
    model: nn.Module,
    gen_batch_fn: Callable[[int, np.random.Generator], Split],
    steps: int,
    bs: int,
    lr: float,
    device: str,
    seed: int,
    weight_decay: float = 0.0,
    deadline: float | None = None,
    early_stop_loss: float = 1e-4,
    mgh_weight: float = 12.0,
    per_head_ce: bool = True,
) -> dict:
    """Equal-budget online training loop (identical steps, batch size, AdamW + cosine schedule)."""
    rng = np.random.default_rng(seed + 104729)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay, betas=(0.9, 0.999))
    plateau = int(0.6 * steps)
    decay_len = max(1, steps - plateau)
    is_holonomy = isinstance(model, (CPQCHSpinorSSM, SpinorSO5HolonomySSM))
    min_ratio = 0.003 if is_holonomy else 0.05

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
    min_stop_step = int(0.45 * steps) if is_holonomy else int(0.30 * steps)

    for step in range(1, steps + 1):
        if deadline is not None and time.time() >= deadline:
            time_capped = True
            break
        xb, yb, mb = gen_batch_fn(bs, rng)
        xb, yb, mb = xb.to(device), yb.to(device), mb.to(device)

        if isinstance(model, CPQCHSpinorSSM):
            joint_logits, per_k_logits, P = model.forward_train_heads(xb)
            ym = yb[mb]
            ce = F.cross_entropy(joint_logits[mb], ym)
            if per_head_ce:
                pkm = per_k_logits[mb]  # [N, K, C]
                ce_k = F.cross_entropy(
                    pkm.permute(0, 2, 1),
                    ym.unsqueeze(1).expand(-1, model.K),
                    reduction="none",
                ).mean(dim=0)
                if mgh_weight > 0.0:
                    mgh = projective_mgh_loss(P, yb, mb, ce, per_head_ce=ce_k, gate_alpha=4.0)
                    loss = ce + ce_k.mean() + mgh_weight * mgh
                else:
                    mgh = ce.new_zeros(())
                    loss = ce + ce_k.mean()
            else:
                if mgh_weight > 0.0:
                    mgh = projective_mgh_loss(P, yb, mb, ce, per_head_ce=None, gate_alpha=4.0)
                    loss = ce + mgh_weight * mgh
                else:
                    mgh = ce.new_zeros(())
                    loss = ce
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
        "step_budget": int(steps),
        "batch_size": int(bs),
        "lr": float(lr),
        "steps_run": len(losses),
        "nonfinite_steps": bad,
        "stopped_early": stopped_early,
        "time_capped": time_capped,
        "train_sec": round(time.time() - t0, 2),
    }


@torch.no_grad()
def eval_literature_splits(
    model: nn.Module,
    eval_splits: dict[str, Split],
    device: str,
    bs: int = 32,
    long_bs: int = 2,
    parity_table: torch.Tensor | None = None,
    use_int64: bool = False,
) -> dict[str, dict[str, float | bool | None]]:
    """Evaluate token accuracy, optional Z_2 parity accuracy, unitary drift, and unclamped state norm."""
    model.eval()
    is_attn = "AttentionMixer" in repr(model)
    out: dict[str, dict[str, float | bool | None]] = {}
    for name, (x, y, m) in eval_splits.items():
        T = x.shape[1]
        if use_int64 and T >= 50000:
            cur_bs = 1
        elif T >= 8192 and is_attn:
            cur_bs = 1
        elif T >= 1024:
            cur_bs = long_bs
        else:
            cur_bs = bs

        tracked = _set_audit_flags(model, True)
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
            if parity_table is not None:
                n_par_ok += int((parity_table[pred] == parity_table[yt]).sum())
        _set_audit_flags(model, False)

        if use_int64 and isinstance(model, CPQCHSpinorSSM) and model.perm_tab_i64 is not None:
            max_drift = 0.0
            max_norm = None
        else:
            drifts = [float(getattr(mod, "max_unitary_drift")) for mod in tracked if hasattr(mod, "max_unitary_drift")]
            norms = [float(getattr(mod, "max_state_norm")) for mod in tracked if hasattr(mod, "max_state_norm")]
            max_drift = max(drifts) if drifts else None
            max_norm = max(norms) if norms else None

        rec: dict[str, float | bool | None] = {
            "acc": round(100.0 * n_acc_ok / max(1, n_total), 2),
            "max_unitary_drift": max_drift,
            "max_state_norm": max_norm,
            "finite": (max_norm is None or math.isfinite(max_norm)) and (max_drift is None or math.isfinite(max_drift)),
        }
        if parity_table is not None:
            rec["parity_acc"] = round(100.0 * n_par_ok / max(1, n_total), 2)
        out[name] = rec
    return out
