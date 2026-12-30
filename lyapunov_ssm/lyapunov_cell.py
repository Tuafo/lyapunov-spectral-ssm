"""Lyapunov-stabilized non-abelian spectral scan cells -- ZERO clamping of recurrent hidden states.

Ball-invariance theorem (per head).  Let ``P = C^T C`` be SPD and ``z = C h`` the whitened state.  With
    z_t = M_t z_{t-1} + v_t,   ||M_t||_2 = s_t <= 1,   ||v_t||_2 <= 1 - s_t,   ||z_0|| < 1
we get ``||z_t|| <= s_t ||z_{t-1}|| + (1 - s_t) <= 1`` for ALL t and ALL inputs.  Hence
``h_t^T P h_t <= 1`` and ``||h_t||_2 <= lambda_min(P)^{-1/2}`` forever, while the transition actually used
by the scan, ``A_t = C^{-1} M_t C``, obeys ``A_t^T P A_t = C^T M_t^T M_t C <= P`` even though
``||A_t||_2`` may exceed 1 (non-normal shift / stack operators).  No ``clamp`` is ever needed.
"""

from __future__ import annotations

import copy
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from .scan import blelloch_affine_scan


def skew_basis(r: int) -> torch.Tensor:
    iu = torch.triu_indices(r, r, 1)
    E = torch.zeros(iu.shape[1], r, r)
    E[torch.arange(iu.shape[1]), iu[0], iu[1]] = 1.0
    return E - E.transpose(-1, -2)


def cayley(S: torch.Tensor) -> torch.Tensor:
    """Cayley map of skew-symmetric S: ``(I - S)(I + S)^{-1}`` in SO(r) (the factors commute)."""
    eye = torch.eye(S.shape[-1], dtype=S.dtype, device=S.device)
    return torch.linalg.solve(eye + S, eye - S)


class LyapunovNonAbelianScanLayer(nn.Module):
    """H independent r x r non-abelian blocks: ``A(u) = P^{-1/2} Q(u) Sigma(u) R(u)^T P^{1/2}``.

    ``P^{1/2}`` is the Cholesky factor ``C`` (``P = C^T C``); Q, R come from Cayley transforms and
    ``Sigma = diag(cos theta)`` so ``|sigma| in [0, 1]`` (signs are a diagonal reflection, i.e. Q in O(r)).
    With P = I and |sigma| = 1 this is exact orthogonal-group tracking (S_5 embeds in O(5)).
    """

    def __init__(self, d_model: int, n_heads: int = 8, r: int = 8, eps: float = 0.1, learn_metric: bool = True):
        super().__init__()
        self.H, self.r, self.eps, self.ns = n_heads, r, eps, r * (r - 1) // 2
        self.proj = nn.Linear(d_model, n_heads * (2 * self.ns + 2 * r))
        self.register_buffer("E", skew_basis(r))
        L0 = torch.eye(r).repeat(n_heads, 1, 1)
        if learn_metric:
            L0 = L0 + 0.25 * torch.tril(torch.randn(n_heads, r, r), -1)
        self.L_P = nn.Parameter(L0, requires_grad=learn_metric)
        self.h0 = nn.Parameter(0.1 * torch.randn(n_heads, r))
        self.norm_g = nn.Parameter(torch.ones(r))
        self.out = nn.Linear(n_heads * r, d_model)
        with torch.no_grad():  # theta bias -> sigma = cos(theta) in ~[0.27, 0.88] at init
            self.proj.bias.view(n_heads, -1)[:, 2 * self.ns: 2 * self.ns + r].uniform_(0.5, 1.3)
        self.track_norm, self.max_state_norm = False, 0.0

    def metric(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        eye = torch.eye(self.r, dtype=self.L_P.dtype, device=self.L_P.device)
        L = torch.tril(self.L_P)
        P = L @ L.mT + self.eps * eye
        C = torch.linalg.cholesky(P).mT  # upper triangular, P = C^T C
        Cinv = torch.linalg.solve_triangular(C, eye.expand_as(C), upper=True)
        return P, C, Cinv

    def transitions(self, u: torch.Tensor):
        B, T, _ = u.shape
        pq, pr, th, w = self.proj(u).view(B, T, self.H, -1).split([self.ns, self.ns, self.r, self.r], -1)
        Q = cayley(torch.einsum("bthp,pij->bthij", pq, self.E))
        R = cayley(torch.einsum("bthp,pij->bthij", pr, self.E))
        sig = torch.cos(th)
        s = sig.abs().amax(-1, keepdim=True)  # = ||M||_2 exactly
        M = (Q * sig.unsqueeze(-2)) @ R.mT
        v = (1.0 - s) * w * torch.rsqrt(1.0 + (w * w).sum(-1, keepdim=True))  # ||v|| < 1 - s
        P, C, Cinv = self.metric()
        A = Cinv @ M @ C
        b = (Cinv @ v.unsqueeze(-1)).squeeze(-1)
        return A, b, P, C, Cinv

    def initial_state(self, Cinv: torch.Tensor) -> torch.Tensor:
        z0 = self.h0 * torch.rsqrt(1.0 + (self.h0 * self.h0).sum(-1, keepdim=True))  # ||z0|| < 1
        return (Cinv @ z0.unsqueeze(-1)).squeeze(-1)

    def forward(self, u: torch.Tensor) -> torch.Tensor:
        A, b, _, _, Cinv = self.transitions(u)
        h = blelloch_affine_scan(A, b, self.initial_state(Cinv).expand(u.shape[0], -1, -1))  # [B,T,H,r]
        if self.track_norm:
            nrm = torch.nan_to_num(h.detach().flatten(2).norm(dim=-1), nan=float("inf"))
            self.max_state_norm = max(self.max_state_norm, float(nrm.max()))
        return self.out(F.rms_norm(h, (self.r,), self.norm_g, 1e-6).flatten(2))

    @torch.no_grad()
    def certified_bound(self) -> float:
        """Theorem bound on the full [H*r] state: sqrt(sum_h 1/lambda_min(P_h)) <= sqrt(H/eps)."""
        P = self.metric()[0].double()
        return float(torch.sqrt((1.0 / torch.linalg.eigvalsh(P)[:, 0]).sum()))


@torch.no_grad()
def lyapunov_audit(layer: LyapunovNonAbelianScanLayer, u: torch.Tensor) -> dict[str, float]:
    """fp64 check of ``A^T P A <= P`` (max eigenvalue gap), ``max ||A||_2`` and P-ball invariance."""
    lay = copy.deepcopy(layer).double()
    A, b, P, C, Cinv = lay.transitions(u.double())
    G = A.mT @ P @ A - P
    gap = torch.linalg.eigvalsh(0.5 * (G + G.mT))[..., -1].max()
    ball = torch.linalg.matrix_norm(C @ A @ Cinv, ord=2) + (C @ b.unsqueeze(-1)).squeeze(-1).norm(dim=-1)
    return {"max_eig_ATPA_minus_P": float(gap), "max_spectral_norm_A": float(torch.linalg.matrix_norm(A, ord=2).max()),
            "max_P_ball_gain": float(ball.max()), "certified_state_bound": layer.certified_bound()}


# ----------------------------------------------------------------------------------------------
# Closed-form discrete-Lyapunov projection for zero-BPTT operator sets {A_u}
# ----------------------------------------------------------------------------------------------


def eig_project(A: torch.Tensor, rho_max: float = 1.0) -> torch.Tensor:
    """kill_test_1 ``eig1``: eigenvalue-only projection |lambda| <= rho_max (NO metric, NO norm bound)."""
    out = []
    for a in A.double():
        lam, V = torch.linalg.eig(a)
        if float(lam.abs().max()) <= rho_max:
            out.append(a)
            continue
        lam2 = torch.where(lam.abs() > rho_max, lam * (rho_max / lam.abs()), lam)
        try:
            a2 = (V @ torch.diag(lam2) @ torch.linalg.inv(V)).real
            out.append(a2 if bool(torch.isfinite(a2).all()) else a * (rho_max / float(lam.abs().max())))
        except RuntimeError:
            out.append(a * (rho_max / float(lam.abs().max())))
    return torch.stack(out).to(A.dtype)


def svd_project(A: torch.Tensor, s_max: float = 1.0) -> torch.Tensor:
    """kill_test_1 ``svd1``: Euclidean singular-value projection ||A||_2 <= s_max (P = I)."""
    U, S, Vh = torch.linalg.svd(A.double())
    return ((U * torch.minimum(S, S.new_tensor(s_max)).unsqueeze(-2)) @ Vh).to(A.dtype)


def lyapunov_project(A: torch.Tensor, margin: float = 0.01, rounds: int = 3) -> tuple[torch.Tensor, torch.Tensor]:
    """Find a SHARED metric P > 0 and minimally modified A_u with ``A_u^T P A_u <= (1-margin)^2 P``.

    Each round: (i) closed-form discrete Lyapunov (Stein) solve ``P = I + alpha sum_u A_u^T P A_u`` via its
    r^2 x r^2 Kronecker system (alpha keeps the operator spectral radius < 1, so P = sum_k (alpha K)^k I >= I);
    (ii) P-metric singular-value projection ``A_u <- C^{-1} U min(S, 1-margin) V^T C`` with ``C A_u C^{-1} =
    U S V^T``.  Operators already P-contractive (e.g. similarity-transformed shift/stack blocks) are untouched,
    and the final certificate holds exactly w.r.t. the returned P.
    """
    A = A.double()
    V, r, _ = A.shape
    tgt = 1.0 - margin
    rho = torch.linalg.eigvals(A).abs().amax(-1)
    A = A * torch.where(rho > tgt, tgt / rho, torch.ones_like(rho))[:, None, None]
    eye, eye2 = torch.eye(r, dtype=A.dtype, device=A.device), torch.eye(r * r, dtype=A.dtype, device=A.device)
    P = eye
    for _ in range(rounds):
        K = torch.einsum("vji,vlk->ikjl", A, A).reshape(r * r, r * r)  # vec(sum A^T P A) = K vec(P)
        alpha = min(1.0, tgt / max(float(torch.linalg.eigvals(K).abs().max()), 1e-12))
        P = torch.linalg.solve(eye2 - alpha * K, eye.reshape(-1)).reshape(r, r)
        P = 0.5 * (P + P.T)
        C = torch.linalg.cholesky(P).T
        Cinv = torch.linalg.solve_triangular(C, eye, upper=True)
        U, S, Vh = torch.linalg.svd(C @ A @ Cinv)
        A = Cinv @ (U * torch.minimum(S, S.new_tensor(tgt)).unsqueeze(-2)) @ Vh @ C
    return A, P


def certificate_gap(A: torch.Tensor, P: torch.Tensor) -> float:
    G = A.double().mT @ P.double() @ A.double() - P.double()
    return float(torch.linalg.eigvalsh(0.5 * (G + G.mT))[..., -1].max())


# ----------------------------------------------------------------------------------------------
# Zero-BPTT Hankel-CCA cell (rescued forward-backward bilinear_fb, no .clamp(-20, 20))
# ----------------------------------------------------------------------------------------------


def _shift(x: torch.Tensor, k: int) -> torch.Tensor:
    """k > 0: delay (x_{t-k}); k < 0: advance (x_{t+|k|}); zero padded along dim 1."""
    if k == 0:
        return x
    z = torch.zeros_like(x)
    if k > 0:
        z[:, k:] = x[:, :-k]
    else:
        z[:, :k] = x[:, -k:]
    return z


def _cca(Cxx, Cyy, Cxy, k: int, reg: float):
    def isqrt(Cm):
        Cm = Cm + (reg * Cm.diagonal().mean() + 1e-10) * torch.eye(Cm.shape[0], dtype=Cm.dtype, device=Cm.device)
        e, Vm = torch.linalg.eigh(Cm)
        return (Vm * torch.maximum(e, e.new_tensor(1e-12)).rsqrt()) @ Vm.T

    Wx, Wy = isqrt(Cxx), isqrt(Cyy)
    U, S, Vh = torch.linalg.svd(Wx @ Cxy @ Wy)
    return Wx @ U[:, :k], Wy @ Vh[:k].T, S[:k]


def _moments(fx, fy, n: int, bs: int):
    acc = None
    cnt = 0
    for i in range(0, n, bs):
        X, Y = fx(i, i + bs), fy(i, i + bs)
        terms = [X.sum(0), Y.sum(0), X.T @ X, Y.T @ Y, X.T @ Y]
        acc = [t.double() for t in terms] if acc is None else [a + t.double() for a, t in zip(acc, terms)]
        cnt += X.shape[0]
    mx, my, Sxx, Syy, Sxy = (a / cnt for a in acc)
    return mx, my, Sxx - torch.outer(mx, mx), Syy - torch.outer(my, my), Sxy - torch.outer(mx, my)


def _apply(f, n: int, bs: int, W: torch.Tensor, mu: torch.Tensor) -> torch.Tensor:
    return torch.cat([((f(i, i + bs).double() - mu) @ W).float() for i in range(0, n, bs)], 0)


def _kron(H: torch.Tensor, ids: torch.Tensor, V: int) -> torch.Tensor:
    """Bilinear features ``[h, 1] (x) onehot(u)`` laid out per symbol: ``[rows, V*(r+1)]``."""
    Z = torch.cat([H, torch.ones_like(H[..., :1])], -1).reshape(-1, H.shape[-1] + 1)
    out = Z.new_zeros(Z.shape[0], V, Z.shape[1])
    out[torch.arange(Z.shape[0], device=Z.device), ids.reshape(-1)] = Z
    return out.reshape(Z.shape[0], -1)


class HankelLyapunovCell:
    """Zero-BPTT forward-backward bilinear Hankel-CCA cell ``h_t = A_{u_t} h_{t-1} + b_{u_t}``.

    ``stab``: ``"lyap"`` (shared-metric Lyapunov projection, ours), ``"svd1"`` / ``"eig1"`` (kill_test_1
    controls).  Hidden states are never clamped; readout = per-symbol ridge on ``[h_{t-1}, 1]``.
    """

    def __init__(self, vocab: int, n_out: int, r: int = 8, past_window: int = 6, future_window: int = 8,
                 n_rff: int = 512, max_cca_dim: int = 384, gamma: float = 0.6, rounds: int = 2, stab: str = "lyap",
                 margin: float = 0.01, reg: float = 3e-3, seed: int = 0, device: str = "cpu", chunk: int = 128):
        assert stab in ("lyap", "svd1", "eig1")
        self.V, self.Vo, self.r, self.pw, self.fw = vocab, n_out, r, past_window, future_window
        self.max_cca_dim, self.seed = max_cca_dim, seed
        self.stab, self.margin, self.reg, self.rounds, self.dev, self.chunk = stab, margin, reg, rounds, device, chunk
        g = torch.Generator().manual_seed(seed)
        self.W_rff = (gamma * torch.randn(past_window * vocab, n_rff, generator=g)).to(device)
        self.c_rff = (2 * math.pi * torch.rand(n_rff, generator=g)).to(device)
        self._proj_cache: dict[tuple[int, int], torch.Tensor] = {}
        self.P: torch.Tensor | None = None
        self.meta: dict = {}

    def _sketch(self, Z: torch.Tensor, tag: int) -> torch.Tensor:
        """Exact pass-through when dim <= max_cca_dim; deterministic JL projection for huge V (e.g. S_5)."""
        d = Z.shape[-1]
        if d <= self.max_cca_dim:
            return Z
        key = (tag, d)
        if key not in self._proj_cache:
            g = torch.Generator().manual_seed(self.seed + 1009 * tag + d)
            self._proj_cache[key] = (torch.randn(d, self.max_cca_dim, generator=g) / math.sqrt(self.max_cca_dim)).to(self.dev)
        return Z @ self._proj_cache[key]

    def _past(self, x):
        oh = F.one_hot(x, self.V).float()
        p = torch.cat([_shift(oh, k) * (0.9 ** k) for k in range(self.pw)], -1)
        return (torch.cos(p @ self.W_rff + self.c_rff) * math.sqrt(2.0 / self.W_rff.shape[1])).flatten(0, 1)

    def _future(self, y):
        oh = F.one_hot(y, self.Vo).float()
        return self._sketch(torch.cat([_shift(oh, -k) * (0.92 ** k) for k in range(self.fw)], -1).flatten(0, 1), 1)

    def _stabilize(self, A, store: bool):
        if self.stab == "eig1":
            return eig_project(A).float()
        if self.stab == "svd1":
            return svd_project(A).float()
        A2, P = lyapunov_project(A, self.margin)
        if store:
            self.P = P
        return A2.float()

    def _fit_affine(self, Hs, ids, V, store=False):
        N, T, r = Hs.shape
        Z = torch.cat([_shift(Hs, 1), torch.ones_like(Hs[..., :1])], -1).reshape(-1, r + 1).double()
        Y, ids = Hs.reshape(-1, r).double(), ids.reshape(-1)
        G = Z.new_zeros(V, r + 1, r + 1).index_add_(0, ids, Z[:, :, None] * Z[:, None, :])
        Bm = Z.new_zeros(V, r + 1, r).index_add_(0, ids, Z[:, :, None] * Y[:, None, :])
        lam = self.reg * G.diagonal(dim1=1, dim2=2).mean() + 1e-8
        W = torch.linalg.solve(G + lam * torch.eye(r + 1, dtype=G.dtype, device=G.device), Bm)
        return self._stabilize(W[:, :r].mT.contiguous(), store), W[:, r].float().contiguous()

    def _rollout(self, A, b, ids):
        return torch.cat([blelloch_affine_scan(A[ids[i:i + 512]], b[ids[i:i + 512]])
                          for i in range(0, ids.shape[0], 512)], 0)

    @torch.no_grad()
    def fit(self, x: torch.Tensor, y: torch.Tensor, mask: torch.Tensor) -> dict:
        x, y, mask = x.to(self.dev), y.to(self.dev), mask.to(self.dev)
        N, T = x.shape
        V, Vo, r, bs = self.V, self.Vo, self.r, self.chunk
        fP, fF = (lambda i, j: self._past(x[i:j])), (lambda i, j: self._future(y[i:j]))
        mp, mf, Cpp, Cff, Cpf = _moments(fP, fF, N, bs)
        Wp, _, corr0 = _cca(Cpp, Cff, Cpf, r, self.reg)  # Hankel (past-window vs future-window) CCA
        Hh = _apply(fP, N, bs, Wp, mp).view(N, T, r)
        mf2, _, Cff2, Chh, Cfh = _moments(fF, lambda i, j: Hh[i:j].flatten(0, 1), N, bs)
        Wq = _cca(Cff2, Chh, Cfh, r, self.reg)[0]
        Qh = _apply(fF, N, bs, Wq, mf2).view(N, T, r)
        Af, bf = self._fit_affine(Hh, x, V, store=True)
        Ab, bb = self._fit_affine(Qh.flip(1), y.flip(1), Vo)
        corrs = [corr0[:4].tolist()]
        for _ in range(self.rounds):  # forward-backward bilinear bootstrapping
            Hprev = _shift(self._rollout(Af, bf, x), 1)
            Qnext = _shift(self._rollout(Ab, bb, y.flip(1)).flip(1), -1)
            fS = lambda i, j: self._sketch(_kron(Hprev[i:j], x[i:j], V), 2)  # noqa: E731
            fB = lambda i, j: self._sketch(_kron(Qnext[i:j], y[i:j], Vo), 3)  # noqa: E731
            ms, _, Css, Cbb, Csb = _moments(fS, fB, N, bs)
            Ws, _, c = _cca(Css, Cbb, Csb, r, self.reg)
            Hn = _apply(fS, N, bs, Ws, ms).view(N, T, r)
            mb, _, Cbb2, Chh2, Cbh = _moments(fB, lambda i, j: Hn[i:j].flatten(0, 1), N, bs)
            Qn = _apply(fB, N, bs, _cca(Cbb2, Chh2, Cbh, r, self.reg)[0], mb).view(N, T, r)
            Af, bf = self._fit_affine(Hn, x, V, store=True)
            Ab, bb = self._fit_affine(Qn.flip(1), y.flip(1), Vo)
            corrs.append(c[:4].tolist())
        self.A, self.b = Af, bf
        Z = torch.cat([_shift(self._rollout(Af, bf, x), 1), torch.ones_like(Hh[..., :1])], -1)
        m = mask.reshape(-1)
        Z, ids, yy = Z.reshape(-1, r + 1)[m].double(), x.reshape(-1)[m], y.reshape(-1)[m]
        G = Z.new_zeros(V, r + 1, r + 1).index_add_(0, ids, Z[:, :, None] * Z[:, None, :])
        Bm = Z.new_zeros(V * Vo, r + 1).index_add_(0, ids * Vo + yy, Z).view(V, Vo, r + 1).mT
        lam = 1e-3 * G.diagonal(dim1=1, dim2=2).mean() + 1e-8
        self.W_out = torch.linalg.solve(G + lam * torch.eye(r + 1, dtype=G.dtype, device=G.device), Bm).float()
        self.meta = {"cca_corrs": corrs, "max_spectral_norm_A": float(torch.linalg.matrix_norm(Af.double(), 2).max()),
                     "max_abs_eig_A": float(torch.linalg.eigvals(Af.double()).abs().max())}
        if self.stab == "lyap" and self.P is not None:
            self.meta["lyap_certificate_gap"] = certificate_gap(Af, self.P)
        return self.meta

    @torch.no_grad()
    def states(self, x: torch.Tensor) -> torch.Tensor:
        return self._rollout(self.A, self.b, x.to(self.dev))

    @torch.no_grad()
    def predict(self, x: torch.Tensor) -> torch.Tensor:
        x = x.to(self.dev)
        Z = torch.cat([_shift(self.states(x), 1), torch.ones_like(x[..., None], dtype=torch.float32)], -1)
        return torch.einsum("ntj,ntjc->ntc", Z, self.W_out[x])
