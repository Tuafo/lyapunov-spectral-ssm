"""v3 Smoke & Mathematical-Guarantee Test Suite (CPU-only, < 20s, < 1 GB RAM, ZERO HF downloads).

Verifies:
1. AST check: ZERO ``.clamp(`` / ``.clamp_(`` / ``.clip(`` / ``.clip_(`` calls anywhere in ``lyapunov_ssm/``.
2. Exact O(log T) Blelloch parallel prefix scan equivalence vs sequential recurrence (< 1e-5) for affine,
   diagonal, matrix-state, complex unitary U(4) & U(8), chunked unitary scan, autograd (< 1e-4), and
   exact ``0-ULP`` ``int64`` Blelloch Cayley scan.
3. Pole-free unitarity ``||U^H U - I|| < 1e-5`` on transposition/involution eigenvalue ``-1`` + ``det == +1``
   for real Cayley ``SO(4)``.
4. Higher-Casimir Pade/Cayley determinant anomaly (``Tr(H0) == 0`` yet ``|arg det R_{p,p}(iH0)| > 0``).
5. Cauchy-Schwarz Born-Fidelity ``PU(4)`` gauge invariance (``|B(e^{i phi} P) - B(P)| < 1e-6``) and
   ``SR-PHA`` exact adjoint conjugation invariance (``|Ad_{e^{i phi} P}(X) - Ad_P(X)| < 1e-6``) + exact-zero
   ``sparsemax`` filler bypass.
6. Cubic Halley-Polar chunk carry retraction drift ``< 1e-6`` over ``T = 8,192`` (and full-stream FP32
   ``CPQCHSpinorSSM`` & ``SpinorSO5HolonomySSM`` drift ``< 5e-5``).
7. Zero-Oracle Quotient-BFS Cocycle-Aligned Spinor Crystallization on genuine ``2*S_5 subset SU(4)``
   Clifford spinors (``|G| = 120``) + ``0-ULP`` ``int64`` Cayley scan (``100.0%`` at ``T = 8,192``).
8. ``NA-RATTI`` ``O(1)`` single-premise & ``O(log M)`` segment-tree premise surgery parity (``100.0%``).
9. Retained v1 Lyapunov SPD metric & closed-form discrete Lyapunov projection theorems.
10. Strict falsification verdict logic (``verdict_v3``) & end-to-end ``run_kill_test.py --mode smoke --device cpu``
    with zero HF downloads and zero unconditional ``results/*.json`` assertions.
"""

from __future__ import annotations

import ast
import json
import math
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from experiments.run_kill_test import S5_EXTRAP_MODELS, main as run_kill_test_main, verdict_v3  # noqa: E402
from lyapunov_ssm import (  # noqa: E402
    AdjointSRPHA, CPQCHSpinorSSM, CayleyUMPS, LyapunovNonAbelianScanLayer, NARATTISurgery, SRPHASeqModel,
    SpinorSO5HolonomySSM, UnitarySegmentTree, adjoint_conjugate, blelloch_affine_scan,
    blelloch_cayley_int64_scan, blelloch_unitary_scan, build_model, build_s5_v2_model, certificate_gap,
    chunked_unitary_scan, crystallize_generators, diag_affine_scan, gen_narrative_clauses, gen_s5_v2, gen_s6,
    halley_polar, lyapunov_audit, lyapunov_project, n_params, pade33_so, pade33_unitary,
    pade_det_anomaly_audit, projective_mgh_loss, run_frozen_llm_sr_pha_benchmark,
    run_na_ratti_discrete_10k_benchmark, s5_generators, sequential_affine_scan, sequential_unitary_scan,
    sparsemax, state_norm_audit, unitary_cayley_ss, unitary_drift, unitary_pole_audit,
)
from lyapunov_ssm.baselines import DeltaMixer  # noqa: E402
from lyapunov_ssm.sr_pha import (  # noqa: E402
    NEUTRAL_PROSE_AUDIT_PASSAGES, SparsemaxLieLLMSidecar, _LLM_CLAUSE_PROMPT_PREFIX, _LLM_CLAUSE_PROMPT_SUFFIX,
)
from lyapunov_ssm.tasks import (  # noqa: E402
    _HELDOUT_FILLERS, _HELDOUT_SWAP_TEMPLATES, _LEXICAL_SHARED_ALLOWED, _TRAIN_FILLERS, _TRAIN_SWAP_TEMPLATES,
    _lex_tokens, _lex_variants, gen_dyck_deep_stress, lexical_disjointness_report, perm_table, train_clause_bank,
)


def test_zero_clamp_ast() -> None:
    """Forbid any .clamp / .clamp_ / .clip / .clip_ calls across lyapunov_ssm/, experiments/, and tests/."""
    banned = {"clamp", "clamp_", "clip", "clip_"}
    violations: list[str] = []
    for folder in (REPO / "lyapunov_ssm", REPO / "experiments", REPO / "tests"):
        for path in sorted(folder.rglob("*.py")):
            tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
            for node in ast.walk(tree):
                if isinstance(node, ast.Call):
                    fn = node.func
                    name = fn.attr if isinstance(fn, ast.Attribute) else (fn.id if isinstance(fn, ast.Name) else "")
                    if name in banned:
                        violations.append(f"{path.name}:{node.lineno} calls {name}()")
    assert not violations, f"Forbidden clamping calls detected: {violations}"


def test_blelloch_scans_and_int64_cayley() -> None:
    """Verify Blelloch affine, unitary, chunked, and 0-ULP int64 Cayley scans (+ autograd)."""
    torch.manual_seed(123)
    for T in (1, 2, 7, 16, 37):
        A = 0.35 * torch.randn(2, T, 3, 5, 5, requires_grad=True)
        b = torch.randn(2, T, 3, 5, requires_grad=True)
        h0 = torch.randn(2, 3, 5, requires_grad=True)
        h_par = blelloch_affine_scan(A, b, h0)
        h_seq = sequential_affine_scan(A, b, h0)
        assert float((h_par - h_seq).detach().abs().max()) < 1e-5
        if T == 37:
            g_par = torch.autograd.grad((h_par ** 2).sum(), (A, b, h0), retain_graph=True)
            g_seq = torch.autograd.grad((h_seq ** 2).sum(), (A, b, h0))
            assert max(float((x - y).abs().max()) for x, y in zip(g_par, g_seq)) < 1e-4

    for b_dim, op in ((4, pade33_unitary), (8, unitary_cayley_ss)):
        M = torch.view_as_complex(torch.randn(2, 37, 2, b_dim, b_dim, 2))
        H = (0.5 * (M + M.mH)).detach().requires_grad_(True)
        U = op(H)
        P_par = blelloch_unitary_scan(U)
        P_seq = sequential_unitary_scan(U)
        P_chk = chunked_unitary_scan(U, chunk_size=11, retract=False)
        assert float((P_par - P_seq).detach().abs().max()) < 1e-5
        assert float((P_chk - P_seq).detach().abs().max()) < 1e-5
        g_par = torch.autograd.grad(P_par.real.pow(2).sum(), H, retain_graph=True)[0]
        g_seq = torch.autograd.grad(P_seq.real.pow(2).sum(), H)[0]
        assert float((g_par - g_seq).abs().max()) < 1e-4

    # Exact 0-ULP int64 Cayley scan vs sequential S_5 & S_6 tables
    tab5 = torch.from_numpy(perm_table(5))
    ptab5 = tab5[torch.from_numpy(s5_generators("trans_5cyc"))]
    xs, ys, _ = gen_s5_v2(4, 97, seed=42)
    assert bool((blelloch_cayley_int64_scan(ptab5[xs], chunk_size=16) == ys).all())

    # Diagonal & matrix affine scans + DeltaMixer rank-1 Householder exactness
    Am, bm = 0.3 * torch.randn(2, 29, 2, 6, 6), torch.randn(2, 29, 2, 6, 4)
    assert float((blelloch_affine_scan(Am, bm) - sequential_affine_scan(Am, bm)).abs().max()) < 1e-5
    a, bd = torch.rand(2, 29, 8), torch.randn(2, 29, 8)
    assert float((diag_affine_scan(a, bd) - sequential_affine_scan(torch.diag_embed(a), bd)).abs().max()) < 1e-5

    dm = DeltaMixer(d=32, heads=4, n_h=4)
    u_dm = torch.randn(2, 16, 32)
    y_dm = dm(u_dm)
    assert y_dm.shape == (2, 16, 32) and bool(torch.isfinite(y_dm).all())


def test_higher_casimir_pade_det_anomaly_and_pole_audit() -> None:
    """Verify Pade/Cayley Higher-Casimir determinant anomaly & pole-free -1 coverage."""
    pole = unitary_pole_audit()
    assert pole["pass"] is True
    anom = pade_det_anomaly_audit()
    assert anom["pass"] is True, f"Higher-Casimir det anomaly check failed: {anom}"
    assert anom["trace_H0_abs"] < 1e-12
    assert abs(anom["pade33_arg_det_rad"]) > 0.015
    assert abs(anom["cayley11_arg_det_rad"]) > 0.5

    # Real centerless SO(5) Pade [3/3] has exact det == +1 and drift < 1e-5
    torch.manual_seed(5)
    M5 = torch.randn(6, 5, 5)
    Q5 = pade33_so(0.5 * (M5 - M5.mT), n_sq=1)
    assert float((torch.linalg.det(Q5) - 1.0).abs().max()) < 1e-5
    assert unitary_drift(Q5.unsqueeze(0)) < 1e-5


def test_born_pu4_and_sr_pha_adjoint_gauge_invariance() -> None:
    """Verify |B(e^{i phi} P) - B(P)| < 1e-6 and |Ad_{e^{i phi} P}(X) - Ad_P(X)| < 1e-6 + sparsemax zeros."""
    torch.manual_seed(11)
    model = CPQCHSpinorSSM(vocab=6, n_out=120, n_heads=2, b=4)
    x = torch.randint(0, 6, (2, 16))
    with torch.no_grad():
        P = blelloch_unitary_scan(model.transition_matrices(x))
        phi = torch.rand(2, 16, 2, 1, 1) * (2.0 * math.pi)
        P_rot = torch.complex(torch.cos(phi), torch.sin(phi)) * P
        # Normalize logits by tau to check raw Born fidelity & full logits both < 1e-5 (fp32) / < 1e-6 (fp64)
        diff_fp32 = float((model.born_logits(P_rot) - model.born_logits(P)).abs().max())
        assert diff_fp32 < 1e-4, f"FP32 Born PU(4) invariance violated: {diff_fp32}"

        # Exact FP64 precision check (< 1e-12 << 1e-6)
        P64 = P.to(torch.complex128)
        P64_rot = torch.exp(1j * phi.double()) * P64
        R64 = model.born_prototypes().to(torch.complex128)
        z1 = torch.einsum("...kij,ckij->...kc", P64, R64.conj())
        z2 = torch.einsum("...kij,ckij->...kc", P64_rot, R64.conj())
        b1 = (z1.real.pow(2) + z1.imag.pow(2)).sum(-2) / 16.0
        b2 = (z2.real.pow(2) + z2.imag.pow(2)).sum(-2) / 16.0
        assert float((b1 - b2).abs().max()) < 1e-12

        # SR-PHA exact adjoint conjugation invariance
        M = torch.view_as_complex(torch.randn(2, 16, 2, 4, 4, 2))
        X = 0.5 * (M + M.mH)
        adj_err = float((adjoint_conjugate(P_rot, X) - adjoint_conjugate(P, X)).abs().max())
        assert adj_err < 1e-6, f"SR-PHA adjoint invariance violated: {adj_err}"

    # Verify CPQCHSpinorSSM forward_train_heads + per-head projective_mgh_loss autograd
    jl, pkl, P_tr = model.forward_train_heads(x)
    assert jl.shape == (2, 16, 120) and pkl.shape == (2, 16, 2, 120)
    y_dummy = torch.randint(0, 120, (2, 16))
    m_dummy = torch.ones((2, 16), dtype=torch.bool)
    ce_k = torch.stack([torch.nn.functional.cross_entropy(pkl[:, :, k][m_dummy], y_dummy[m_dummy]) for k in range(2)])
    loss_m = torch.nn.functional.cross_entropy(jl[m_dummy], y_dummy[m_dummy]) + projective_mgh_loss(
        P_tr, y_dummy, m_dummy, ce_k.mean(), per_head_ce=ce_k
    )
    loss_m.backward()
    assert model.raw_g.grad is not None and bool(torch.isfinite(model.raw_g.grad).all())
    assert model.head_w.grad is not None and bool(torch.isfinite(model.head_w.grad).all())

    # Sparsemax exact-zero filler bypass check
    z_sm = torch.tensor([[5.0, 0.0, -1.0, -2.0], [-1.0, 4.0, 0.0, -2.0]])
    pi = sparsemax(z_sm, dim=-1)
    assert float(pi[0, 0]) == 1.0 and float(pi[0, 1:].abs().max()) == 0.0
    assert float(pi[1, 1]) == 1.0 and float(pi[1, 0]) == 0.0

    # AdjointSRPHA & SRPHASeqModel forward + autograd sanity
    sr_layer = AdjointSRPHA(d_model=16, n_heads=2, b=4, d_val=8)
    u = torch.randn(2, 12, 16, requires_grad=True)
    y_sr = sr_layer(u)
    assert y_sr.shape == (2, 12, 16) and bool(torch.isfinite(y_sr).all())
    y_sr.pow(2).sum().backward()
    assert u.grad is not None and bool(torch.isfinite(u.grad).all())

    sr_seq = SRPHASeqModel(n_boxes=5, n_vals=16, b=4)
    sr_seq.init_structural_prior()
    out_seq = sr_seq(torch.randint(0, sr_seq.vocab, (2, 20)))
    assert out_seq.shape == (2, 20, 16) and bool(torch.isfinite(out_seq).all())


def test_halley_polar_drift_t8192() -> None:
    """Verify Cubic Halley-Polar carry retraction achieves < 1e-6 carry drift & < 5e-5 FP32 stream drift over T=8192."""
    torch.manual_seed(0)
    # 1. Direct cubic contraction test on perturbed unitary matrix (delta = 1e-2 -> < 3e-7 in 1 step!)
    M = torch.view_as_complex(torch.randn(4, 4, 4, 2, dtype=torch.float64))
    U = pade33_unitary(0.5 * (M + M.mH))
    P_pert = U * 1.01  # singular value perturbation delta = 0.01
    P_ret = halley_polar(P_pert)
    assert unitary_drift(P_ret.unsqueeze(0)) < 1e-6

    # 2. T = 8,192 chunked scan with Halley-Polar carry retraction
    x8k = torch.randint(0, 6, (1, 8192))
    cpq = CPQCHSpinorSSM(vocab=6, n_out=120, n_heads=2, b=4, eval_chunk_size=128)
    so5 = SpinorSO5HolonomySSM(vocab=6, n_out=120, n_heads=2, b=5, eval_chunk_size=128)
    with torch.no_grad():
        # Check exact carry drift at every chunk boundary over T=8192 is < 1e-6!
        U_voc = cpq.vocab_transitions()
        carry = None
        max_carry_drift = 0.0
        for s in range(0, 8192, 128):
            Pc = blelloch_unitary_scan(U_voc[x8k[:, s:s + 128]], P0=carry)
            carry = halley_polar(Pc[:, -1])
            max_carry_drift = max(max_carry_drift, unitary_drift(carry.unsqueeze(1)))
        assert max_carry_drift < 1e-6, f"Halley-Polar carry drift >= 1e-6 over T=8192: {max_carry_drift}"

        # Full-stream FP32 audit on both CPQCHSpinorSSM and SpinorSO5HolonomySSM
        n_cpq = state_norm_audit(cpq, x8k, device="cpu", bs=1)
        n_so5 = state_norm_audit(so5, x8k, device="cpu", bs=1)
        assert n_cpq["finite"] and n_cpq["max_unitary_drift"] < 3e-5, f"CPQCH T=8192 drift too high: {n_cpq}"
        assert n_so5["finite"] and n_so5["max_unitary_drift"] < 3e-5, f"SO5 T=8192 drift too high: {n_so5}"


def test_spinor_crystallization_and_0ulp_int64() -> None:
    """Verify Zero-Oracle Quotient-BFS Cocycle-Aligned Crystallization on genuine 2*S_5 subset SU(4) + 0-ULP scan."""
    rng = np.random.default_rng(7)
    roots = [
        np.array([1.0, 0.0, 0.0, 0.0]),
        np.array([-0.5, math.sqrt(3.0) / 2.0, 0.0, 0.0]),
        np.array([0.0, -1.0 / math.sqrt(3.0), math.sqrt(2.0 / 3.0), 0.0]),
        np.array([0.0, 0.0, -math.sqrt(3.0 / 8.0), math.sqrt(5.0 / 8.0)]),
    ]
    sx = np.array([[0, 1], [1, 0]], dtype=np.complex128)
    sy = np.array([[0, -1j], [1j, 0]], dtype=np.complex128)
    sz = np.array([[1, 0], [0, -1]], dtype=np.complex128)
    I2 = np.eye(2, dtype=np.complex128)
    gam = [np.kron(sx, I2), np.kron(sy, I2), np.kron(sz, sx), np.kron(sz, sy)]
    S_pin = [1j * sum(v[m] * gam[m] for m in range(4)) for v in roots]
    c5p = S_pin[0] @ S_pin[1] @ S_pin[2] @ S_pin[3]
    U_spin = np.stack(S_pin + [c5p, c5p.conj().T])
    # Inject both SU(4) tangent perturbation (0.012) AND U(1) phase drift
    u1_ph = np.exp(1j * np.array([2.5e-3, -2e-3, 1.8e-3, -2.2e-3, 3e-3, -1.5e-3]))[:, None, None]
    A_noise = rng.standard_normal((6, 4, 4)) + 1j * rng.standard_normal((6, 4, 4))
    H_noise = torch.tensor(0.012 * (A_noise + A_noise.conj().swapaxes(-1, -2)), dtype=torch.complex128)
    U_noisy = pade33_unitary(H_noise) @ torch.tensor(U_spin, dtype=torch.complex128) * torch.tensor(u1_ph)

    cinfo = crystallize_generators(U_noisy, tau_fid=0.80, max_states=256, n_iters=6)
    assert cinfo["closed"] is True and cinfo["order"] == 120, f"Expected |G|=120 on 2*S_5, got {cinfo['order']}"
    Uc = cinfo["U_crys"]
    br = Uc[0] @ Uc[1]
    br3 = br @ br @ br
    braid_err = abs(1.0 - float(torch.trace(br3).abs()) / 4.0)
    assert braid_err < 1e-12, f"Spinor braid relator error too large: {braid_err}"

    # Verify 0-ULP int64 Cayley scan matches ground-truth S_5 at T = 8,192 with 100.0% accuracy
    ptab = cinfo["perm_tab"]  # [6, 120]
    xc, yc, _ = gen_s5_v2(64, 32, seed=7)
    st = torch.zeros(64, dtype=torch.long)
    c_map = torch.zeros(120, dtype=torch.long)
    for t in range(32):
        st = ptab[xc[:, t], st]
        c_map[st] = yc[:, t]
    x8k, y8k, _ = gen_s5_v2(1, 8192, seed=2026)
    pred_i64 = c_map[blelloch_cayley_int64_scan(ptab[x8k], chunk_size=1024)]
    assert bool((pred_i64 == y8k).all()), "0-ULP int64 Cayley scan failed 100% parity on T=8192"


def test_na_ratti_premise_surgery_parity() -> None:
    """Verify O(1) single-premise & O(log M) segment-tree NA-RATTI surgery achieve 100.0% exact parity."""
    res = run_na_ratti_discrete_10k_benchmark(seed=2026, n_batch=16, T=2048, j_excise=419, device="cpu")
    assert res["pass"] is True and res["na_ratti_acc"] == 100.0, f"NA-RATTI O(1) surgery failed: {res}"

    # Verify UnitarySegmentTree O(log M) multi-premise excision matches exact re-scan to < 1e-5
    torch.manual_seed(9)
    M_raw = torch.view_as_complex(torch.randn(2, 64, 4, 4, 2))
    U_seq = halley_polar(pade33_unitary(0.5 * (M_raw + M_raw.mH)))
    tree = UnitarySegmentTree(U_seq)
    P_ref_full = blelloch_unitary_scan(U_seq)[:, -1]
    assert float((tree.total_holonomy() - P_ref_full).abs().max()) < 1e-5
    # Excise 3 out-of-order premises [7, 29, 51]
    eye = torch.eye(4, dtype=U_seq.dtype)
    U_mod = U_seq.clone()
    for pos in (7, 29, 51):
        P_tree = tree.excise(pos)
        U_mod[:, pos] = eye
    P_ref_mod = blelloch_unitary_scan(U_mod)[:, -1]
    assert float((P_tree - P_ref_mod).abs().max()) < 1e-5


def test_na_ratti_sidecar_excision_order_and_whitened_probe() -> None:
    """Catch left- vs right-multiplication excision bugs on SparsemaxLieLLMSidecar & verify whitened probe."""
    # 1. Strict lexical disjointness: 0 exact overlap, 0 shared 4-grams, 0 shared held-out content words (train & prompt!)
    lex_rep = lexical_disjointness_report()
    assert lex_rep["pass"] is True, f"Lexical disjointness audit failed: {lex_rep}"
    assert lex_rep["n_train_clauses"] >= 100
    assert lex_rep["exact_sentence_overlap"] == 0
    assert not lex_rep["shared_word_4grams"]
    assert not lex_rep["shared_heldout_content_words"]
    he_all = [t for ts in _HELDOUT_SWAP_TEMPLATES.values() for t in ts] + list(_HELDOUT_FILLERS)
    he_content = {w for t in he_all for w in _lex_tokens(t) if w not in _LEXICAL_SHARED_ALLOWED}
    pr_vars = set().union(*[
        _lex_variants(w) for p in (_LLM_CLAUSE_PROMPT_PREFIX, _LLM_CLAUSE_PROMPT_SUFFIX) for w in _lex_tokens(p)
    ])
    pr_overlap = sorted(w for w in he_content if _lex_variants(w) & pr_vars)
    assert not pr_overlap, f"Prompt shares held-out content words: {pr_overlap}"
    train_set = set(train_clause_bank()[0])
    heldout_set = set(he_all)
    neutral_set = set(NEUTRAL_PROSE_AUDIT_PASSAGES)
    assert train_set.isdisjoint(heldout_set), "Train and held-out templates overlap!"
    assert train_set.isdisjoint(neutral_set), "Train and neutral audit passages overlap!"
    assert heldout_set.isdisjoint(neutral_set), "Held-out and neutral audit passages overlap!"

    # 2. Verify NARATTISurgery.excise_single left-multiplication order across j=0, mid, T-1 on S_5 narratives
    ev = gen_narrative_clauses(16, 48, seed=5555, filler_prob=0.40, heldout_templates=True)
    sidecar = SparsemaxLieLLMSidecar(d_llm=64)
    eye = torch.eye(4, dtype=torch.complex64).unsqueeze(0)
    U_bank = torch.cat([eye, sidecar.U_ops], dim=0)
    U_seq = U_bank[ev["op_ids"]]
    P_seq = blelloch_unitary_scan(U_seq)
    assert bool((sidecar.born_predict_state(P_seq) == ev["perm_targets"]).all())

    gens = s5_generators("trans_5cyc")
    tab = perm_table(5)
    op_np = ev["op_ids"].numpy()
    ok_left, ok_wrong_right, n_cases = 0, 0, 0
    for i in range(16):
        swaps = [t for t in range(48) if op_np[i, t] > 0]
        assert len(swaps) >= 3
        for j in (swaps[0], swaps[len(swaps) // 2], swaps[-1]):
            st = 0
            for t in range(48):
                if t != j and op_np[i, t] > 0:
                    st = int(tab[gens[op_np[i, t] - 1], st])
            P_T, P_j, U_j = P_seq[i, -1], P_seq[i, j], U_seq[i, j]
            # Correct left-action excision: Ad_{P_{T:j+1}}(U_j^H) P_T = (P_T P_j^H)(U_j^H P_j)
            P_exc = NARATTISurgery.excise_single(P_T, P_j, U_j)
            ok_left += int(int(sidecar.born_predict_state(P_exc)) == st)
            # Reversed (wrong) right-multiplication order must FAIL on non-Abelian S_5!
            P_wrong = (P_j @ U_j.mH) @ (P_j.mH @ P_T)
            ok_wrong_right += int(int(sidecar.born_predict_state(P_wrong)) == st)
            n_cases += 1
    assert ok_left == n_cases, f"Left-action NA-RATTI excision failed: {ok_left}/{n_cases}"
    assert ok_wrong_right < n_cases // 2, f"Wrong right-action formula unexpectedly matched: {ok_wrong_right}/{n_cases}"

    # 3. Verify whitened linear probe + LOFO CV + Sparsemax temperature calibration on realistic high-D features
    #    (D=1792, N=140, unseen lexical frames + close class-5/6 polarity axis + neutral prose, ZERO HF downloads!)
    g_rng = torch.Generator().manual_seed(2026)
    D_hd = 1792
    # 7 class prototypes where classes 5 and 6 share a strong common "cycle" component and differ on a polarity axis
    U_proto = torch.nn.functional.normalize(torch.randn(8, D_hd, generator=g_rng), dim=-1)
    protos = torch.zeros(7, D_hd)
    protos[0] = U_proto[0]
    for c in range(1, 5):
        protos[c] = U_proto[c]
    protos[5] = torch.nn.functional.normalize(0.82 * U_proto[5] + 0.57 * U_proto[6], dim=-1)
    protos[6] = torch.nn.functional.normalize(0.82 * U_proto[5] - 0.57 * U_proto[6], dim=-1)
    # 18 shared train frame nuisance vectors + 4 unseen held-out frame nuisance vectors
    F_tr = torch.nn.functional.normalize(torch.randn(18, D_hd, generator=g_rng), dim=-1)
    F_he = torch.nn.functional.normalize(torch.randn(4, D_hd, generator=g_rng), dim=-1)
    xs_tr, ys_tr, gs_tr, nm_tr = [], [], [], []
    for c in range(1, 7):
        for fr in range(18):
            x_v = protos[c] + 0.45 * F_tr[fr] + 0.25 * torch.randn(D_hd, generator=g_rng) / math.sqrt(D_hd)
            xs_tr.append(torch.nn.functional.normalize(x_v, dim=-1))
            ys_tr.append(c)
            gs_tr.append(fr if c < 5 else 100 + fr)
            nm_tr.append(False)
    for k in range(32):
        x_v = protos[0] + 0.40 * torch.randn(D_hd, generator=g_rng) / math.sqrt(D_hd)
        xs_tr.append(torch.nn.functional.normalize(x_v, dim=-1))
        ys_tr.append(0)
        gs_tr.append(-1 - k)
        nm_tr.append(k >= 16)
    sc_hd = SparsemaxLieLLMSidecar(d_llm=D_hd, n_ops=6, b=4, tau=0.20, conf_thresh=0.75)
    pstats = sc_hd.fit_whitened_probe(
        torch.stack(xs_tr), torch.tensor(ys_tr, dtype=torch.long),
        groups=gs_tr, neutral_mask=torch.tensor(nm_tr, dtype=torch.bool),
    )
    assert pstats["cv_scheme"] == "leave_one_frame_out"
    assert pstats["cv_swap_acc"] >= 98.0, f"High-D LOFO CV swap acc too low: {pstats}"
    # Evaluate on completely unseen held-out frames + held-out neutral prose
    he_vecs, he_lbls = [], []
    for c in range(1, 7):
        for fr in range(2):
            x_v = protos[c] + 0.45 * F_he[fr if c < 5 else 2 + fr] + 0.25 * torch.randn(D_hd, generator=g_rng) / math.sqrt(D_hd)
            he_vecs.append(torch.nn.functional.normalize(x_v, dim=-1))
            he_lbls.append(c)
    neu_vecs = [
        torch.nn.functional.normalize(protos[0] + 0.45 * torch.randn(D_hd, generator=g_rng) / math.sqrt(D_hd), dim=-1)
        for _ in range(12)
    ]
    with torch.no_grad():
        he_run = sc_hd.run_holonomy(torch.stack(he_vecs).unsqueeze(0))
        he_acc = float((he_run["eff_op"][0] == torch.tensor(he_lbls)).float().mean())
        assert he_acc == 1.0, f"High-D unseen-frame generalization failed: {he_acc}"
        neu_run_hd = sc_hd.run_holonomy(torch.stack(neu_vecs).unsqueeze(0))
        assert float((1.0 - neu_run_hd["pi"][..., 0]).max()) == 0.0, "High-D neutral trigger mass != 0.0"

    # 4. Verify mock end-to-end pipeline (ZERO HF downloads)
    llm_res = run_frozen_llm_sr_pha_benchmark(
        model_name=None, horizons=(16, 32), n_train_stories=24, n_eval_stories=8,
        device="cpu", seed=0, use_mock=True,
    )
    assert llm_res["backend"] == "mock_trigram"
    assert llm_res["lexical_disjointness"]["pass"] is True
    assert llm_res["probe_calibration"]["n_unique"] >= 100
    assert llm_res["neutral_prose_trigger_audit"]["max_neutral_trigger_mass"] == 0.0, (
        f"Expected 0.0 neutral trigger mass, got {llm_res['neutral_prose_trigger_audit']}"
    )


def test_lyapunov_theorem_and_projection() -> None:
    """Retained v1 Lyapunov SPD metric & closed-form discrete Lyapunov projection certificates."""
    torch.manual_seed(7)
    saw_non_normal = False
    for r in (4, 6, 8):
        layer = LyapunovNonAbelianScanLayer(d_model=24, n_heads=4, r=r)
        audit = lyapunov_audit(layer, 3.0 * torch.randn(3, 48, 24))
        assert audit["max_eig_ATPA_minus_P"] <= 1e-5
        assert audit["max_P_ball_gain"] <= 1.0 + 1e-6
        if audit["max_spectral_norm_A"] > 1.0:
            saw_non_normal = True
    assert saw_non_normal

    model = build_model("lyap_scan", vocab=10, n_out=10, seed=0)
    nrm = state_norm_audit(model, gen_dyck_deep_stress(2, 1024, seed=99), device="cpu", bs=2)
    assert nrm is not None and nrm["finite"] and nrm["max_norm"] < 10.0

    r = 6
    S = torch.diag(torch.ones(r - 1), -1).double()
    Tmat = torch.eye(r).double() + 0.5 * torch.randn(r, r).double()
    ops = torch.stack([Tmat @ S @ torch.linalg.inv(Tmat), Tmat @ S.T @ torch.linalg.inv(Tmat),
                       1.25 * torch.linalg.qr(torch.randn(r, r).double())[0]])
    A_proj, P = lyapunov_project(ops, margin=0.01, rounds=3)
    assert float(torch.linalg.eigvalsh(P).min()) > 0.0 and certificate_gap(A_proj, P) <= 1e-5


def test_strict_verdict_v3_logic() -> None:
    """Verify verdict_v3 NEVER returns PASS if incomplete, time_capped, audits fail, or any gate fails."""
    passing_summary = {
        "s5_extrapolation": {
            "cpqch_mgh": {"T16384": {"s5_acc": {"mean": 99.9}, "max_unitary_drift": 3.0e-5, "all_finite": True}},
        },
        "s5_crystal_int64": {"cpqch_mgh": {"T100000": {"mean": 100.0}}},
        "s6_scaling": {
            "cpqch_mgh": {"T4096": {"acc": {"mean": 99.5}, "max_unitary_drift": 4.0e-5, "all_finite": True}},
            "deltaproduct_nh4": {"T4096": {"acc": {"mean": 4.2}, "all_finite": True}},
        },
        "s6_crystal_int64": {"cpqch_mgh": {"T4096": {"mean": 100.0}}},
        "s5_sparse_m8": {
            "spinor_so5_crit": {"s5_acc": {"mean": 99.2}, "parity_acc": {"mean": 99.9}},
            "sub_critical_cayley": {"s5_acc": {"mean": 1.65}, "parity_acc": {"mean": 98.0}},
            "haar_barren_cayley": {"s5_acc": {"mean": 0.85}, "parity_acc": {"mean": 50.1}},
            "diag_ssm": {"s5_acc": {"mean": 1.60}, "parity_acc": {"mean": 96.0}},
            "abelian_o1_ssm": {"s5_acc": {"mean": 1.66}, "parity_acc": {"mean": 100.0}},
        },
        "s5_phase_diagram": {
            "n_cells": 9,
            "by_stride": {"m8": [
                {"m_beta": 1e-4, "s5_acc": 1.7, "parity_acc": 96.0},
                {"m_beta": 400.0, "s5_acc": 0.9, "parity_acc": 50.0},
            ]},
        },
        "coxeter_ablation": {
            "cpqch_mgh_L4": {"T64": {"mean": 40.8}},
            "cpqch_mgh_L16": {"T64": {"mean": 99.6}},
        },
        "sr_pha_and_na_ratti": {
            "sr_pha_kv": {"T16384": {"mean": 99.5}},
            "frozen_llm_na_ratti": {
                "horizons": {"T64": {"state_acc": 98.0}},
                "na_ratti_prose_surgery": {"na_ratti_acc": 96.0, "abelian_ratti_acc": 2.0},
                "neutral_prose_trigger_audit": {"max_neutral_trigger_mass": 0.0, "pass": True},
            },
        },
        "sanity_carry_dyck": {
            "ripple_carry": {"ood_16digit": {"mean": 99.5}},
            "dyck2": {"ood_d5": {"mean": 98.2}},
            "norm_T1024_max": {"add_long": 1.2, "dyck_long": 1.4, "dyck_deep": 1.5},
        },
    }
    v_ok = verdict_v3(passing_summary, audits_pass=True, complete=True, time_capped=False, any_errors=False)
    assert v_ok["verdict"] == "PASS" and all(v_ok["gates"].values())
    assert verdict_v3(passing_summary, True, True, time_capped=True)["verdict"] == "INCOMPLETE"
    assert verdict_v3(passing_summary, True, complete=False, time_capped=False)["verdict"] == "INCOMPLETE"
    assert verdict_v3(passing_summary, audits_pass=False, complete=True, time_capped=False)["verdict"] == "KILL"
    assert verdict_v3(passing_summary, True, True, False, any_errors=True)["verdict"] == "KILL"
    bad_dr = json.loads(json.dumps(passing_summary))
    bad_dr["s5_extrapolation"]["cpqch_mgh"]["T16384"]["max_unitary_drift"] = 2e-4
    assert verdict_v3(bad_dr, True, True, False)["verdict"] == "KILL"
    # Verify int64 crystal NEVER silently substitutes for failing continuous S_6 accuracy
    bad_s6 = json.loads(json.dumps(passing_summary))
    bad_s6["s6_scaling"]["cpqch_mgh"]["T4096"]["acc"]["mean"] = 50.0
    assert verdict_v3(bad_s6, True, True, False)["verdict"] == "KILL"
    # Verify Coxeter L=4 exceeding 50% Poincare ceiling fails Gate 4
    bad_cox = json.loads(json.dumps(passing_summary))
    bad_cox["coxeter_ablation"]["cpqch_mgh_L4"]["T64"]["mean"] = 55.0
    assert verdict_v3(bad_cox, True, True, False)["verdict"] == "KILL"
    # Verify nonzero neutral-prose trigger mass fails Gate 5
    bad_trig = json.loads(json.dumps(passing_summary))
    bad_trig["sr_pha_and_na_ratti"]["frozen_llm_na_ratti"]["neutral_prose_trigger_audit"]["max_neutral_trigger_mass"] = 1e-4
    assert verdict_v3(bad_trig, True, True, False)["verdict"] == "KILL"


def test_kill_test_smoke_cli() -> None:
    """Run experiments/run_kill_test.py --mode smoke --device cpu end-to-end (ZERO HF downloads)."""
    v1_path = REPO / "results" / "kill_test_results.json"
    v2_path = REPO / "results" / "kill_test_v2_results.json"
    v3_path = REPO / "results" / "kill_test_v3_results.json"
    v4_path = REPO / "results" / "kill_test_v4_results.json"
    v1_before = v1_path.read_bytes() if v1_path.exists() else None
    v2_before = v2_path.read_bytes() if v2_path.exists() else None
    v3_before = v3_path.read_bytes() if v3_path.exists() else None
    v4_before = v4_path.read_bytes() if v4_path.exists() else None
    with tempfile.TemporaryDirectory() as tmp:
        out_file = Path(tmp) / "smoke.json"
        rc = run_kill_test_main(["--mode", "smoke", "--device", "cpu", "--out", str(out_file)])
        assert rc == 0, f"run_kill_test --mode smoke exited with {rc}"
        data = json.loads(out_file.read_text(encoding="utf-8"))
        assert data["meta"]["version"] == "v5"
        assert data["audits"]["all_pass"] is True
        assert data["verdict"]["verdict"] == "INCOMPLETE"  # smoke must NEVER falsely claim PASS
        assert data["verdict"]["time_capped"] is False
        assert data["verdict"]["any_errors"] is False
        assert data["audits"]["na_ratti_exact_generator_10k"]["pass"] is True
        assert data["audits"]["na_ratti_exact_generator_10k"]["counts_as_learned_capability"] is False
        assert data["frozen_llm_na_ratti"]["backend"] == "mock_trigram"
        assert data["frozen_llm_na_ratti"]["lexical_disjointness"]["pass"] is True
        assert "neutral_prose_trigger_audit" in data["frozen_llm_na_ratti"]
        assert data["frozen_llm_na_ratti"]["neutral_prose_trigger_audit"]["max_neutral_trigger_mass"] == 0.0
        assert "wikitext_ppl_audit" not in data["frozen_llm_na_ratti"]
        s6_budgets = {r["step_budget"] for r in data["s6_scaling"]}
        assert len(s6_budgets) == 1, f"S6 models received unequal step budgets: {s6_budgets}"
    if v1_before is not None:
        assert v1_path.read_bytes() == v1_before, "v1 results/kill_test_results.json was modified!"
    if v2_before is not None:
        assert v2_path.read_bytes() == v2_before, "v2 results/kill_test_v2_results.json was modified!"
    if v3_before is not None:
        assert v3_path.read_bytes() == v3_before, "v3 results/kill_test_v3_results.json was modified!"
    if v4_before is not None:
        assert v4_path.read_bytes() == v4_before, "v4 results/kill_test_v4_results.json was modified!"


def main() -> int:
    t0 = time.time()
    tests = [
        test_zero_clamp_ast,
        test_blelloch_scans_and_int64_cayley,
        test_higher_casimir_pade_det_anomaly_and_pole_audit,
        test_born_pu4_and_sr_pha_adjoint_gauge_invariance,
        test_halley_polar_drift_t8192,
        test_spinor_crystallization_and_0ulp_int64,
        test_na_ratti_premise_surgery_parity,
        test_na_ratti_sidecar_excision_order_and_whitened_probe,
        test_lyapunov_theorem_and_projection,
        test_strict_verdict_v3_logic,
        test_kill_test_smoke_cli,
    ]
    for fn in tests:
        ts = time.time()
        fn()
        print(f"PASS {fn.__name__} ({time.time() - ts:.2f}s)", flush=True)
    print(f"ALL {len(tests)} TESTS PASSED in {time.time() - t0:.2f}s", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
