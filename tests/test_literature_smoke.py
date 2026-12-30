"""Literature Benchmark & Ablation Smoke Suite (CPU-only, < 30s, < 1 GB RAM, ZERO HF downloads).

Verifies:
1. AST zero-clamp check: ZERO ``.clamp(`` / ``.clamp_(`` / ``.clip(`` / ``.clip_(`` calls across ALL
   ``.py`` files in ``lyapunov_ssm/``, ``experiments/``, ``scripts/``, and ``tests/``.
2. Exact A_5 group table & generators (order 60, diameter 5), Parity, Mod-5, and exact Coxeter S_5
   Poincare polynomial values (49/120 at L=4, 91/120 at L=6, 115/120 at L=8, 120/120 at L>=10).
3. Exact parallel/chunked vs sequential recurrence parity (< 1e-4) + autograd for all new baselines:
   ``deltaproduct_nh{1,2,4,8}``, ``gated_deltanet``, ``mamba_diag_ssm``, plus exact causal masking
   for ``causal_transformer`` and ``CPQCHAblationSSM`` flags.
4. Matched parameter budgets across canonical tasks (A_5, S_5, S_6, Dyck-2).
5. End-to-end ``experiments/run_literature_benchmark.py --mode smoke --device cpu`` +
   ``scripts/generate_paper_figures.py`` (PDF + PNG + Markdown + LaTeX tables) without touching
   ``experiments/run_kill_test.py`` or any ``results/kill_test_*results.json``.
"""

from __future__ import annotations

import ast
import json
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from experiments.run_literature_benchmark import (  # noqa: E402
    COXETER_MODELS, DYCK_MODELS, main as run_lit_main,
)
from lyapunov_ssm.literature import (  # noqa: E402
    ABLATION_VARIANTS, CPQCHAblationSSM, DeltaProductMixer, GatedDeltaNetMixer, LITERATURE_BASELINES,
    LitSeqModel, MambaDiagSSMMixer, a5_generators, a5_table, build_literature_model, gen_a5, gen_mod5,
    gen_parity, s5_coxeter_poincare_coverage, s5_coxeter_poincare_polynomial,
)
from lyapunov_ssm.tasks import perm_table, s5_generators  # noqa: E402
from scripts.generate_paper_figures import main as gen_figs_main  # noqa: E402


def test_zero_clamp_ast_all_dirs() -> None:
    """Forbid any .clamp / .clamp_ / .clip / .clip_ calls across lyapunov_ssm/, experiments/, scripts/, tests/."""
    banned = {"clamp", "clamp_", "clip", "clip_"}
    violations: list[str] = []
    for folder in (REPO / "lyapunov_ssm", REPO / "experiments", REPO / "scripts", REPO / "tests"):
        for path in sorted(folder.rglob("*.py")):
            tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
            for node in ast.walk(tree):
                if isinstance(node, ast.Call):
                    fn = node.func
                    name = fn.attr if isinstance(fn, ast.Attribute) else (fn.id if isinstance(fn, ast.Name) else "")
                    if name in banned:
                        violations.append(f"{path.relative_to(REPO)}:{node.lineno} calls {name}()")
    assert not violations, f"Forbidden clamping/clipping calls detected: {violations}"


def test_canonical_tasks_and_coxeter_poincare() -> None:
    """Verify A_5 group axioms, Parity/Mod-5 generators, and exact Coxeter S_5 Poincare polynomial."""
    # A_5 table axioms: order 60, identity 0, associative, generators reach all 60 states with diameter 5
    tab = a5_table()
    assert tab.shape == (60, 60)
    assert np.array_equal(tab[0], np.arange(60)) and np.array_equal(tab[:, 0], np.arange(60))
    rng = np.random.default_rng(0)
    for _ in range(50):
        a, b, c = rng.integers(0, 60, 3)
        assert tab[tab[a, b], c] == tab[a, tab[b, c]]

    gens = a5_generators()
    assert len(gens) == 6
    dist = {0: 0}
    q = [0]
    for u in q:
        for g in gens:
            v = int(tab[g, u])
            if v not in dist:
                dist[v] = dist[u] + 1
                q.append(v)
    assert len(dist) == 60 and max(dist.values()) == 5

    xa, ya, ma = gen_a5(8, 24, seed=42)
    assert xa.shape == (8, 24) and ya.shape == (8, 24) and bool(ma.all())
    assert int(ya.min()) >= 0 and int(ya.max()) < 60

    # Parity & Mod-5 exactness
    xp, yp, mp = gen_parity(8, 32, seed=1)
    assert xp.shape == (8, 32) and bool((yp == (xp.cumsum(dim=1) % 2)).all()) and bool(mp.all())
    xm, ym, mm = gen_mod5(8, 32, seed=2)
    assert xm.shape == (8, 32) and bool((ym == (xm.cumsum(dim=1) % 5)).all()) and bool(mm.all())

    # Exact Coxeter S_5 Poincare polynomial cross-checked against BFS on Coxeter Cayley graph
    poly = s5_coxeter_poincare_polynomial()
    assert poly == (1, 4, 9, 15, 20, 22, 20, 15, 9, 4, 1)
    assert sum(poly) == 120

    tab5 = perm_table(5)
    cox = s5_generators("coxeter")
    cdist = {0: 0}
    cq = [0]
    for u in cq:
        for g in cox:
            v = int(tab5[g, u])
            if v not in cdist:
                cdist[v] = cdist[u] + 1
                cq.append(v)
    assert len(cdist) == 120 and max(cdist.values()) == 10

    expected_balls = {4: 49, 6: 91, 8: 115, 10: 120, 12: 120, 16: 120}
    for L, exp_n in expected_balls.items():
        cov = s5_coxeter_poincare_coverage(L, eval_T=64)
        bfs_n = sum(1 for d in cdist.values() if d <= L)
        assert cov["ball_size"] == exp_n == bfs_n, f"Poincare mismatch at L={L}: {cov} vs BFS {bfs_n}"
        assert cov["braid_relator_observable"] is (L >= 6)
        assert abs(cov["coverage_pct"] - round(100.0 * exp_n / 120.0, 2)) < 1e-9


def test_new_baselines_exact_parity_and_autograd() -> None:
    """Verify parallel/chunked vs sequential equivalence (< 1e-4) and finite autograd for all new baselines."""
    torch.manual_seed(7)
    u = torch.randn(2, 23, 32)

    # 1. DeltaProduct across n_h in {1, 2, 4, 8} (both full parallel & chunked eval vs sequential reference)
    for nh in (1, 2, 4, 8):
        m = DeltaProductMixer(32, heads=4, n_h=nh, eval_chunk_size=7)
        m.eval()
        y_chk = m(u)
        y_seq = m.sequential_reference(u)
        err_chk = float((y_chk - y_seq).detach().abs().max())
        assert err_chk < 1e-4, f"DeltaProduct n_h={nh} chunked vs seq error: {err_chk}"

        m.train()
        u_g = u.clone().requires_grad_(True)
        y_tr = m(u_g)
        err_tr = float((y_tr.detach() - y_seq).abs().max())
        assert err_tr < 1e-4, f"DeltaProduct n_h={nh} parallel vs seq error: {err_tr}"
        y_tr.pow(2).sum().backward()
        assert u_g.grad is not None and bool(torch.isfinite(u_g.grad).all())

    # 2. Gated DeltaNet (Yang et al. diagonal-gated rank-1 delta recurrence)
    gdn = GatedDeltaNetMixer(32, heads=4, eval_chunk_size=7)
    gdn.eval()
    y_gdn_chk = gdn(u)
    y_gdn_seq = gdn.sequential_reference(u)
    assert float((y_gdn_chk - y_gdn_seq).detach().abs().max()) < 1e-4
    gdn.train()
    u_g = u.clone().requires_grad_(True)
    y_gdn_tr = gdn(u_g)
    assert float((y_gdn_tr.detach() - y_gdn_seq).abs().max()) < 1e-4
    y_gdn_tr.pow(2).sum().backward()
    assert u_g.grad is not None and bool(torch.isfinite(u_g.grad).all())

    # 3. Mamba Selective Diagonal Complex/Real SSM
    ssm = MambaDiagSSMMixer(32, n_state=8, expand=2, eval_chunk_size=7)
    ssm.eval()
    y_ssm_chk = ssm(u)
    y_ssm_seq = ssm.sequential_reference(u)
    assert float((y_ssm_chk - y_ssm_seq).detach().abs().max()) < 1e-4
    ssm.train()
    u_g = u.clone().requires_grad_(True)
    y_ssm_tr = ssm(u_g)
    assert float((y_ssm_tr.detach() - y_ssm_seq).abs().max()) < 1e-4
    y_ssm_tr.pow(2).sum().backward()
    assert u_g.grad is not None and bool(torch.isfinite(u_g.grad).all())

    # 4. Causal Transformer exact causality + autograd
    tf = LitSeqModel("causal_transformer", vocab=6, n_out=12, d=32, n_layers=2).eval()
    x1 = torch.randint(0, 6, (2, 16))
    x2 = x1.clone()
    x2[:, 9:] = (x2[:, 9:] + 1) % 6
    with torch.no_grad():
        o1, o2 = tf(x1), tf(x2)
        assert float((o1[:, :9] - o2[:, :9]).abs().max()) < 1e-5, "Causal Transformer leaked future tokens!"
    tf.train()
    tf(x1).pow(2).sum().backward()
    assert all(p.grad is not None and bool(torch.isfinite(p.grad).all()) for p in tf.parameters())

    # 5. CPQCHAblationSSM & strictly single-factor ablation isolation (E1 guarantee)
    ab_hp = CPQCHAblationSSM(6, 120, n_heads=2, b=4, use_halley_polar=True, transition_map="pade33")
    ab_no = CPQCHAblationSSM(6, 120, n_heads=2, b=4, use_halley_polar=False, transition_map="pade33")
    for mod in (ab_hp, ab_no):
        jl, pkl, P = mod.forward_train_heads(x1)
        assert jl.shape == (2, 16, 120) and pkl.shape == (2, 16, 2, 120)
        jl.pow(2).sum().backward()
        assert mod.raw_g.grad is not None and bool(torch.isfinite(mod.raw_g.grad).all())

    _, full_meta = build_literature_model("full_cpqch_mgh", 6, 120, seed=0, compact=True, task_hint="s5")
    _, hp_meta = build_literature_model("minus_Halley_polar", 6, 120, seed=0, compact=True, task_hint="s5")
    _, div_meta = build_literature_model("minus_diverse_init", 6, 120, seed=0, compact=True, task_hint="s5")
    assert hp_meta["use_halley_polar"] is False and hp_meta["transition_map"] == "pade33" and hp_meta["diverse_init"] is True
    assert div_meta["diverse_init"] is False and div_meta["use_halley_polar"] is True and div_meta["transition_map"] == "pade33"
    assert full_meta["diverse_init"] is True and full_meta["use_halley_polar"] is True and full_meta["transition_map"] == "pade33"


def test_matched_parameter_budgets() -> None:
    """Verify matched depth & tight parameter budgets across all baselines on A_5, S_5, S_6, & Dyck-2."""
    neural_baselines = [m for m in LITERATURE_BASELINES if m not in ("cpqch_mgh", "spinor_so5")]
    for task, vocab, n_out in [("a5", 6, 60), ("s5", 6, 120), ("s6", 7, 720)]:
        _, cpq_meta = build_literature_model("cpqch_mgh", vocab, n_out, seed=0, compact=False, task_hint=task)
        b_counts = []
        for mn in neural_baselines:
            _, meta = build_literature_model(mn, vocab, n_out, seed=0, compact=False, task_hint=task)
            assert meta["n_layers"] == 2, f"{mn} depth mismatch on {task}: {meta}"
            target = meta["target_params"]
            rel_gap = abs(meta["params"] - target) / float(target)
            assert rel_gap <= 0.20, f"{mn} on {task} deviated {rel_gap:.2%} from target {target}: {meta}"
            b_counts.append(meta["params"])
        # Ensure our model never enjoys a large parameter advantage over baselines
        assert cpq_meta["params"] <= 1.15 * min(b_counts), (
            f"cpqch_mgh ({cpq_meta['params']}) significantly larger than baselines ({min(b_counts)}) on {task}"
        )

    # Dyck-2 matched to lyap_scan
    _, lyap_meta = build_literature_model("lyap_scan", 10, 10, seed=0, compact=False, task_hint="dyck2")
    for mn in DYCK_MODELS:
        _, meta = build_literature_model(mn, 10, 10, seed=0, compact=False, task_hint="dyck2")
        assert meta["n_layers"] == 2
        rel_gap = abs(meta["params"] - lyap_meta["params"]) / float(lyap_meta["params"])
        assert rel_gap <= 0.20, f"Dyck-2 {mn} param mismatch vs lyap_scan: {meta} vs {lyap_meta}"


def test_literature_smoke_cli_and_paper_figures() -> None:
    """Run literature benchmark --mode smoke --device cpu + generate_paper_figures.py end-to-end."""
    # Snapshot protected files to guarantee zero modification
    protected = [
        REPO / "experiments" / "run_kill_test.py",
        REPO / "results" / "kill_test_results.json",
        REPO / "results" / "kill_test_v2_results.json",
        REPO / "results" / "kill_test_v3_results.json",
        REPO / "results" / "kill_test_v4_results.json",
        REPO / "results" / "kill_test_v5_results.json",
    ]
    before = {p: p.read_bytes() for p in protected if p.exists()}

    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        out_json = tmp_path / "lit_smoke.json"
        fig_dir = tmp_path / "figures"

        rc = run_lit_main(["--mode", "smoke", "--device", "cpu", "--out", str(out_json)])
        assert rc == 0, f"run_literature_benchmark --mode smoke exited with {rc}"
        data = json.loads(out_json.read_text(encoding="utf-8"))

        assert data["meta"]["version"] == "lit_v1"
        assert data["complete"] is True
        assert data["time_capped"] is False
        assert data["any_errors"] is False

        # Verify every required section, baseline, Coxeter length, and ablation variant ran with equal budgets
        for sec_key in ("a5_extrapolation", "s5_extrapolation", "s6_scaling"):
            recs = data[sec_key]
            models_seen = {r["model"] for r in recs}
            assert models_seen == set(LITERATURE_BASELINES), f"{sec_key} missing models: {models_seen}"
            budgets = {r["step_budget"] for r in recs}
            assert len(budgets) == 1, f"{sec_key} unequal step budgets: {budgets}"
            assert all(isinstance(r.get("params"), int) and r["params"] > 0 for r in recs)

        cox_recs = data["coxeter_sweep"]
        assert {r["L_train"] for r in cox_recs} == {4, 6, 8, 12, 16}
        assert {r["model"] for r in cox_recs} == set(COXETER_MODELS)
        assert data["coxeter_poincare_theory"]["by_L"]["4"]["ball_size"] == 49
        assert data["coxeter_poincare_theory"]["by_L"]["6"]["ball_size"] == 91
        assert data["coxeter_poincare_theory"]["by_L"]["8"]["ball_size"] == 115
        assert data["coxeter_poincare_theory"]["by_L"]["12"]["ball_size"] == 120
        assert data["coxeter_poincare_theory"]["by_L"]["16"]["ball_size"] == 120

        fl = data["formal_languages"]
        assert {r["model"] for r in fl["parity"]} == set(LITERATURE_BASELINES)
        assert {r["model"] for r in fl["mod5"]} == set(LITERATURE_BASELINES)
        assert {r["model"] for r in fl["dyck2"]} == set(DYCK_MODELS)

        for ab_task in ("s5", "s6"):
            ab_recs = data["ablations"][ab_task]
            assert {r["variant"] for r in ab_recs} == set(ABLATION_VARIANTS)

        # Generate all publication figures & tables from smoke output
        rc_fig = gen_figs_main(["--input", str(out_json), "--out-dir", str(fig_dir)])
        assert rc_fig == 0, f"generate_paper_figures exited with {rc_fig}"
        expected_outputs = [
            "fig1_length_extrapolation.pdf", "fig1_length_extrapolation.png",
            "fig2_coxeter_poincare_obstruction.pdf", "fig2_coxeter_poincare_obstruction.png",
            "fig3_component_ablations.pdf", "fig3_component_ablations.png",
            "fig4_formal_languages.pdf", "fig4_formal_languages.png",
            "tables_paper.md", "tables_paper.tex",
        ]
        for fname in expected_outputs:
            fp = fig_dir / fname
            assert fp.exists() and fp.stat().st_size > 200, f"Missing or empty figure/table output: {fp}"
        md_text = (fig_dir / "tables_paper.md").read_text(encoding="utf-8")
        tex_text = (fig_dir / "tables_paper.tex").read_text(encoding="utf-8")
        assert "CPQCH-MGH (Ours)" in md_text and "\\toprule" in tex_text
        assert "\\label{tab:formal_languages}" in tex_text

    for p, raw in before.items():
        assert p.read_bytes() == raw, f"Protected file was modified: {p}"


def main() -> int:
    t0 = time.time()
    tests = [
        test_zero_clamp_ast_all_dirs,
        test_canonical_tasks_and_coxeter_poincare,
        test_new_baselines_exact_parity_and_autograd,
        test_matched_parameter_budgets,
        test_literature_smoke_cli_and_paper_figures,
    ]
    for fn in tests:
        ts = time.time()
        fn()
        print(f"PASS {fn.__name__} ({time.time() - ts:.2f}s)", flush=True)
    print(f"ALL {len(tests)} LITERATURE SMOKE TESTS PASSED in {time.time() - t0:.2f}s", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
