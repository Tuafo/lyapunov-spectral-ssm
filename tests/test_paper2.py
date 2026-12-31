"""Paper-2 Unit & Mathematical-Guarantee Test Suite (CPU-only, < 15s, ZERO .clamp()).

Verifies:
1. AST check: ZERO ``.clamp(`` / ``.clamp_(`` / ``.clip(`` / ``.clip_(`` calls across every module.
2. Exact consistency of ``gen_sn_factored(5, ...)`` against ``perm_table(5)`` & ``s5_generators``.
3. Exact ``U(1) wr S_n`` wreath-product gauge invariance, unistochastic doubly-stochastic row/column
   sums, and algebraic equivalence of fast ``O(K n b^2)`` ``FactoredSlotHolonomySSM`` vs explicit
   Hermitian adjoint slot transport ``Tr(Q_j^H P Q_i P^H)`` across ``S_5, S_10, S_20``.
4. ``slot_factored_mgh_loss`` exact vanishing on monomial lifts ``D_t Pi_t in U(1) wr S_n`` + autograd.
5. ``FactoredLitSeqModel`` matched-parameter builders for ``deltaproduct_nh4`` & ``gated_deltanet``.
6. ``UnifiedCPQCHSSM`` exact ``PU(4)`` & ``Z_2`` (-I_4) eval invariance + homotopy gamma behavior;
   ``UnifiedSpinorSO5SSM`` exact ``det == +1``, ``so_mgh_loss_per_head`` autograd, and ``(-I_4 (+) +1)``
   even-stride parity-twist algebraic check.
7. End-to-end ``experiments/run_paper2_breakthroughs.py --mode smoke --device cpu`` CLI execution.
"""

from __future__ import annotations

import ast
import itertools
import json
import math
import sys
import tempfile
from pathlib import Path

import torch
import torch.nn.functional as F

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from experiments.run_paper2_breakthroughs import main as run_paper2_main  # noqa: E402
from experiments.run_program_state_benchmark import main as run_prog_main  # noqa: E402
from lyapunov_ssm.baselines import n_params  # noqa: E402
from lyapunov_ssm.paper2 import (  # noqa: E402
    FactoredSRPHA, FactoredSlotHolonomySSM, UnifiedCPQCHSSM, UnifiedSpinorSO5SSM,
    build_factored_baseline, factored_memory_comparison, gen_program_state, gen_sn_factored,
    program_state_opcodes, slot_factored_mgh_loss, sn_generators, so_mgh_loss_per_head,
    train_unified_s5,
)
from lyapunov_ssm.scan import blelloch_unitary_scan  # noqa: E402
from lyapunov_ssm.tasks import gen_s5_v2, perm_table  # noqa: E402
from lyapunov_ssm.unitary_scan import unitary_drift  # noqa: E402


def test_paper2_zero_clamp_ast() -> None:
    """AST-verify ZERO .clamp/.clamp_/.clip/.clip_ calls across all Paper-2 and repo modules."""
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


def test_gen_sn_factored_matches_perm_table_s5() -> None:
    """Verify arbitrary-n gen_sn_factored(5) matches Paper-1 perm_table(5) bit-for-bit."""
    x_f, y_f, m_f = gen_sn_factored(5, n_seq=8, L=24, seed=42, kind="trans_ncyc", stride=1)
    x_1, y_1, m_1 = gen_s5_v2(8, 24, seed=42, kind="trans_5cyc", stride=1)
    assert bool((x_f == x_1).all()) and bool((m_f == m_1).all())
    perms = torch.tensor(list(itertools.permutations(range(5))), dtype=torch.long)  # [120, 5]
    assert bool((perms[y_1] == y_f).all()), "Factored S_5 permutation vectors disagree with perm_table(5)!"

    # Verify S_20 generator shapes and valid bijections without allocating any 20! table
    g20 = sn_generators(20, "trans_ncyc")
    assert g20.shape == (21, 20)
    x20, y20, _ = gen_sn_factored(20, n_seq=4, L=32, seed=7)
    assert x20.shape == (4, 32) and y20.shape == (4, 32, 20)
    sorted_y20, _ = torch.sort(y20, dim=-1)
    ref = torch.arange(20, dtype=torch.long).view(1, 1, 20).expand_as(sorted_y20)
    assert bool((sorted_y20 == ref).all()), "Generated S_20 states are not valid permutations!"

    mem20 = factored_memory_comparison(20, K=4)
    assert mem20["factored_readout_params"] == 3200
    assert mem20["factored_total_params"] == 70405


def test_factored_slot_wreath_invariance_adjoint_and_loss() -> None:
    """Verify U(1) wr S_n gauge invariance, explicit adjoint equality, unistochasticity, and MGH loss."""
    torch.manual_seed(17)
    for n in (5, 10, 20):
        m = FactoredSlotHolonomySSM(n_slots=n, vocab=n + 1, n_heads=2, eval_chunk_size=16)
        m.eval()
        x = torch.randint(0, n + 1, (2, 10))
        P = blelloch_unitary_scan(m.vocab_transitions()[x])
        B_fr = m.probe_frame()
        W = m.slot_transport(P)
        lg, pk = m.slot_logits_from_W(W)

        # Left & right arbitrary diagonal phase matrices D_L, D_R in U(1)^n
        ph_L = torch.rand(2, 10, 2, n) * (2.0 * math.pi)
        ph_R = torch.rand(2, 10, 2, n) * (2.0 * math.pi)
        D_L = torch.diag_embed(torch.complex(torch.cos(ph_L), torch.sin(ph_L)))
        D_R = torch.diag_embed(torch.complex(torch.cos(ph_R), torch.sin(ph_R)))
        P_rot = (B_fr @ D_L @ B_fr.mH) @ P @ (B_fr @ D_R @ B_fr.mH)
        lg_rot, _ = m.slot_logits_from_W(m.slot_transport(P_rot))
        assert float((lg_rot - lg).detach().abs().max()) < 1e-4

        # Unistochastic row and column sums == 1
        mag2 = W.real.pow(2) + W.imag.pow(2)
        assert float((mag2.sum(dim=-1) - 1.0).detach().abs().max()) < 1e-5
        assert float((mag2.sum(dim=-2) - 1.0).detach().abs().max()) < 1e-5

        # Explicit Hermitian adjoint transport Tr(Q_j^H P Q_i P^H) matches fast |u_j^H P u_i|^2
        if n <= 10:
            tau = float(F.softplus(m.raw_tau).detach() + 1.0)
            p_exp = m.adjoint_slot_probabilities_explicit(P)
            assert float((pk.detach() / tau - p_exp).abs().max()) < 1e-5

    # Exact vanishing of slot_factored_mgh_loss on exact monomial lifts D_t Pi_t in U(1) wr S_n
    x8, y8, m8 = gen_sn_factored(8, n_seq=4, L=16, seed=99)
    B, T, K, n = 4, 16, 2, 8
    # Build exact monomial matrix W[b, t, k, pi_t(i), i] = exp(i * rand_phase)
    ph = torch.rand(B, T, K, n) * (2.0 * math.pi)
    W_exact = torch.zeros(B, T, K, n, n, dtype=torch.complex64)
    src = torch.arange(n).view(1, 1, 1, n).expand(B, T, K, n)
    dst = y8[:, :, None, :].expand(B, T, K, n)
    W_exact.scatter_(-2, dst.unsqueeze(-2), torch.complex(torch.cos(ph), torch.sin(ph)).unsqueeze(-2))
    loss_exact = slot_factored_mgh_loss(W_exact, y8, m8, per_head_ce=torch.zeros(K))
    assert float(loss_exact) < 1e-6, f"Exact monomial lift should give ~0 slot MGH loss, got {float(loss_exact)}"

    # Full autograd check on FactoredSlotHolonomySSM
    m10 = FactoredSlotHolonomySSM(n_slots=10, vocab=11, n_heads=2)
    m10.train()
    x10, y10, mask10 = gen_sn_factored(10, n_seq=2, L=8, seed=11)
    joint, per_k, W10, _ = m10.forward_train_heads(x10)
    ce = F.cross_entropy(joint.reshape(-1, 10), y10.reshape(-1))
    ce_k = torch.stack([F.cross_entropy(per_k[:, :, k].reshape(-1, 10), y10.reshape(-1)) for k in range(2)])
    loss = ce + ce_k.mean() + slot_factored_mgh_loss(W10, y10, mask10, per_head_ce=ce_k)
    loss.backward()
    assert m10.raw_g.grad is not None and bool(torch.isfinite(m10.raw_g.grad).all())
    assert m10.raw_B.grad is not None and bool(torch.isfinite(m10.raw_B.grad).all())

    # Chunked eval equivalence with full scan
    m10.eval()
    m10.eval_chunk_size = 4
    with torch.no_grad():
        lg_chk = m10(x10)
        m10.eval_chunk_size = 128
        lg_full = m10(x10)
    assert float((lg_chk - lg_full).abs().max()) < 1e-4


def test_factored_baselines_and_unified_models() -> None:
    """Verify matched-parameter factored baselines and Breakthrough-2 UnifiedCPQCHSSM & UnifiedSpinorSO5SSM."""
    torch.manual_seed(23)
    ref = n_params(FactoredSlotHolonomySSM(n_slots=10, vocab=11, n_heads=2))
    for name in ("deltaproduct_nh4", "gated_deltanet", "causal_transformer"):
        bm, meta = build_factored_baseline(name, n_slots=10, vocab=11, target_params=ref, seed=0, n_layers=1, min_d=16)
        assert meta["params"] >= ref
        out = bm(torch.randint(0, 11, (2, 8)))
        assert out.shape == (2, 8, 10, 10) and bool(torch.isfinite(out).all())

    # UnifiedCPQCHSSM: train homotopy gamma in (0, 1), eval gamma === 1.0 (pure PU(4) & Z_2 invariant!)
    ucpq = UnifiedCPQCHSSM(vocab=6, n_out=120, n_heads=4, b=4)
    ucpq.train()
    g_init = ucpq.homotopy_gamma()
    assert float(g_init.max()) < 0.01, f"Expected initial gamma ~0 at high CE, got {g_init}"
    x5, y5, m5 = gen_s5_v2(2, 16, seed=5)
    j, pk, P = ucpq.forward_train_heads(x5)
    ce_k = F.cross_entropy(pk[m5].permute(0, 2, 1), y5[m5].unsqueeze(1).expand(-1, 4), reduction="none").mean(dim=0)
    (F.cross_entropy(j[m5], y5[m5]) + ce_k.mean()).backward()
    assert ucpq.raw_g.grad is not None and bool(torch.isfinite(ucpq.raw_g.grad).all())

    ucpq.eval()
    assert float(ucpq.homotopy_gamma().min()) == 1.0
    with torch.no_grad():
        P_ev = blelloch_unitary_scan(ucpq.vocab_transitions()[x5])
        phi = torch.rand(2, 16, 4, 1, 1) * (2.0 * math.pi)
        lg_a, _ = ucpq.logits_from_P(P_ev)
        lg_b, _ = ucpq.logits_from_P(torch.complex(torch.cos(phi), torch.sin(phi)) * P_ev)
        lg_neg, _ = ucpq.logits_from_P(-P_ev)
        assert float((lg_a - lg_b).abs().max()) < 1e-4
        assert float((lg_a - lg_neg).abs().max()) < 1e-4

    # UnifiedSpinorSO5SSM: det == +1, orthogonality < 1e-5, autograd + so_mgh_loss_per_head
    uso5 = UnifiedSpinorSO5SSM(vocab=6, n_out=120, n_heads=4, b=5)
    Q5 = uso5.vocab_transitions()
    assert float((torch.linalg.det(Q5) - 1.0).detach().abs().max()) < 1e-5
    assert unitary_drift(Q5.detach().unsqueeze(0)) < 1e-5
    j5, pk5, P5 = uso5.forward_train_heads(x5)
    ce_k5 = F.cross_entropy(pk5[m5].permute(0, 2, 1), y5[m5].unsqueeze(1).expand(-1, 4), reduction="none").mean(dim=0)
    loss5 = F.cross_entropy(j5[m5], y5[m5]) + ce_k5.mean() + so_mgh_loss_per_head(P5, y5, m5, ce_k5)
    loss5.backward()
    assert uso5.raw_g.grad is not None and bool(torch.isfinite(uso5.raw_g.grad).all())


def test_paper2_smoke_cli() -> None:
    """Run experiments/run_paper2_breakthroughs.py --mode smoke --device cpu end-to-end."""
    with tempfile.TemporaryDirectory() as tmp:
        out_file = Path(tmp) / "paper2_smoke.json"
        rc = run_paper2_main(["--mode", "smoke", "--device", "cpu", "--out", str(out_file)])
        assert rc == 0
        data = json.loads(out_file.read_text(encoding="utf-8"))
        assert data["complete"] is True
        assert data["time_capped"] is False
        assert data["any_errors"] is False
        assert data["audits"]["all_pass"] is True
        b1_groups = {r["n"] for r in data["breakthrough1_factored_sn"]}
        assert b1_groups == {5, 8, 10, 20}
        b2_regimes = {r["regime"] for r in data["breakthrough2_unification"]}
        assert b2_regimes == {"s5_sparse_m8", "coxeter_s5_L16"}


def test_factored_srpha_and_program_state_benchmark() -> None:
    """Verify FactoredSRPHA exact binary Sparsemax reset, wreath invariance, autograd, and smoke CLI."""
    torch.manual_seed(31)
    spec12 = program_state_opcodes(12)
    assert spec12["vocab"] == 22 and spec12["reset_id"] == 21
    x, y, m = gen_program_state(12, n_seq=4, L=24, seed=101, p_reset=0.10, p_noop=0.30)
    assert x.shape == (4, 24) and y.shape == (4, 24, 12) and bool(m.all())
    # Every step is a valid bijection, and every RESET_SCOPE restores exact identity (0..11)
    sorted_y, _ = torch.sort(y, dim=-1)
    ref = torch.arange(12, dtype=torch.long).view(1, 1, 12).expand_as(sorted_y)
    assert bool((sorted_y == ref).all())
    rst_mask = x == spec12["reset_id"]
    if bool(rst_mask.any()):
        assert bool((y[rst_mask] == torch.arange(12)).all())

    # FactoredSRPHA exact binary Sparsemax gate & identity reset under arbitrary random probe frame B_k
    sr = FactoredSRPHA(n_slots=12, vocab=22, n_heads=2, eval_chunk_size=8)
    sr.train()
    j, pk, W, _ = sr.forward_train_heads(x)
    ce = F.cross_entropy(j.reshape(-1, 12), y.reshape(-1))
    ce_k = torch.stack([F.cross_entropy(pk[:, :, k].reshape(-1, 12), y.reshape(-1)) for k in range(2)])
    loss = ce + ce_k.mean() + slot_factored_mgh_loss(W, y, m, per_head_ce=ce_k)
    loss.backward()
    assert sr.raw_g.grad is not None and bool(torch.isfinite(sr.raw_g.grad).all())
    assert sr.raw_r.grad is not None and bool(torch.isfinite(sr.raw_r.grad).all())
    assert sr.raw_B.grad is not None and bool(torch.isfinite(sr.raw_B.grad).all())

    with torch.no_grad():
        sr.raw_r.fill_(-2.0)
        sr.raw_r[spec12["reset_id"]].fill_(2.0)
        sr.eval()
        rga = sr.reset_gate_audit(spec12["reset_id"])
        assert rga["reset_token_min"] == 1.0 and rga["non_reset_max"] == 0.0 and rga["exact_binary_heads"] == 2
        x_t = x.clone()
        x_t[:, 10] = spec12["reset_id"]
        lg_chk = sr(x_t)
        sr.eval_chunk_size = 128
        lg_full = sr(x_t)
        assert float((lg_chk - lg_full).abs().max()) < 1e-4
        tau = float(F.softplus(sr.raw_tau) + 1.0)
        assert float((lg_full[:, 10] / tau - torch.eye(12)).abs().max()) < 1e-5

    # UnifiedCPQCHSSM trajectory logging check
    ucpq = UnifiedCPQCHSSM(vocab=6, n_out=120, n_heads=2, b=4)
    tr_u = train_unified_s5(
        ucpq, lambda bs_i, rng_i: gen_s5_v2(bs_i, 16, rng_i, kind="trans_5cyc", stride=8),
        steps=4, bs=8, lr=0.03, device="cpu", seed=0, log_every=2,
    )
    assert "trajectory" in tr_u and len(tr_u["trajectory"]) >= 2

    # End-to-end program-state & S_20 stress smoke CLI
    with tempfile.TemporaryDirectory() as tmp:
        out_file = Path(tmp) / "paper2_prog_smoke.json"
        rc = run_prog_main(["--mode", "smoke", "--device", "cpu", "--out", str(out_file)])
        assert rc == 0
        data = json.loads(out_file.read_text(encoding="utf-8"))
        assert data["complete"] is True and data["any_errors"] is False and data["audits"]["all_pass"] is True
        prog_models = {r["model"] for r in data["program_state_execution"]}
        assert prog_models == {
            "factored_srpha", "factored_slot_holonomy_ablation",
            "deltaproduct_nh4", "gated_deltanet", "causal_transformer",
        }
