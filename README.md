# lyapunov-spectral-ssm

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25805881.svg)](https://doi.org/10.5281/zenodo.25805881) [![License: Apache-2.0](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)

Gauge-free projective holonomy scans (`CPQCH-MGH`), centerless real spinor scans (`Spinor-SO(5)`), exact $O(1)$ non-Abelian premise surgery (`NA-RATTI`), semigroup-reset adjoint memory (`Adjoint SR-PHA`), and unclamped Lyapunov-stabilized scans (`Lyap-Scan`) for $\mathsf{NC}^1$-complete state tracking.

> **Why another state-space scan?** Constant-depth Transformers and diagonal SSMs lie inside $\mathsf{TC}^0$ and fail to extrapolate on non-solvable group word problems ($`A_5, S_5, S_6`$), while even naive complex unitary scans plateau at `43.6%` at $T=16{,}384$ because central $U(1)$ phases wind around $S^1$ and FP32 rounding drifts off the unitary manifold. `lyapunov-spectral-ssm` resolves both obstructions step by step—with **zero** `.clamp()` or `.clip()` calls anywhere in the codebase.

See the [Zenodo Preprint (v1.0.0)](https://doi.org/10.5281/zenodo.25805881) (Concept DOI: [`10.5281/zenodo.25805880`](https://doi.org/10.5281/zenodo.25805880)), [`PAPER.md`](PAPER.md) (readable Markdown mirror), and [`paper/main.tex`](paper/main.tex) (full LaTeX manuscript with proofs) for the complete mathematical formulation, theorems, and ablation analysis.

---

## Scope, Guarantees, and Honest Caveats

* **Zero hidden-state clamping anywhere:** Every module across `lyapunov_ssm/`, `experiments/`, `scripts/`, and `tests/` is AST-verified by `scripts/verify_paper_numbers.py` and `tests/` to contain `0` calls to `.clamp()`, `.clamp_()`, `.clip()`, or `.clip_()`. Stability comes strictly from geometry: pole-free diagonal Padé $[3/3]$ unitary maps, cubic Halley–Polar chunk retractions, and SPD Lyapunov metric invariance ($`h_t^\top P h_t \le 1`$).
* **Invertible groups vs. non-group stacks:** Pure unitary holonomy scans track invertible group actions ($`A_5, S_5, S_6`$, Parity, Mod-5) at `100.0 ± 0.0%` across $1024\times$ length extrapolation. Irreversible resets and context-free stacks require `AdjointSRPHA` (exact-zero ReLU semigroup resets) or `Lyap-Scan` (`97.4 ± 0.4%` on Dyck-2 OOD depth-5, beating `Causal Transformer` `94.0%`, `Mamba Diag SSM` `96.2%`, and `Gated DeltaNet` `97.1%`, while trailing `DeltaProduct n_h=4` `98.5 ± 0.3%` by `1.1 pp`).
* **Complementary optimization geometry (`CPQCH-MGH` vs. `Spinor-SO(5)`):** Under sparse stride-$m=8$ supervision (`results/kill_test_v5_results.json`), centerless `Spinor-SO(5)` achieves `100.0 ± 0.0%` while `CPQCH-MGH` exhibits a quadratic Born saddle (`36.2 ± 45.1%`). Conversely, on Coxeter $S_5$ ($L=16$) in the same suite, `CPQCH-MGH` achieves `100.0 ± 0.0%` while `Spinor-SO(5)` reaches `42.6 ± 11.9%`. Both architectures are included side by side.
* **Prototype-bank scaling vs. factored equivariant probes:** Explicit $|G|$-class Born prototypes and `0-ULP` `int64` Cayley compilation scale linearly in $|G|$ (`120` for $S_5$, `720` for $S_6$). Large permutation groups require factored equivariant readouts such as `SR-PHA`'s $`O(n_{\mathrm{boxes}} b^2)`$ adjoint box probes rather than enumerating all group elements.
* **Scope of the frozen-LLM study:** `SparsemaxLieLLMSidecar` is a strictly read-only probe over frozen `Qwen/Qwen2.5-0.5B` layers 23–24, evaluated on controlled, strictly lexically disjoint 5-entity swap templates (`T = 16..256`), 16 prose premise-surgery stories (`T = 64`), and 12 held-out neutral prose passages (`0.0` max trigger mass). End-to-end joint pretraining inside billion-parameter LLMs remains future work.
* **Programmatic number provenance:** Every manuscript table is reconciled programmatically (`441` exact checks) against committed JSON logs [`results/literature_benchmark_results.json`](results/literature_benchmark_results.json) (`git_commit: 83e5982`, RTX 3060, 3 seeds), [`results/coxeter_ablation_results.json`](results/coxeter_ablation_results.json) (`git_commit: 560a315`, RTX 3060, 3 seeds), and [`results/kill_test_v5_results.json`](results/kill_test_v5_results.json) (NVIDIA L4, 6/6 gates passing) via `scripts/verify_paper_numbers.py`.

---

## Architecture Pipeline

```text
Input Stream x_1, ..., x_T (Discrete Group Tokens / KV+RESET / Frozen-LLM Clause Embeddings)
   │
   ▼
[Step 1] Pole-Free Unitary Transitions (lyapunov_ssm/unitary_scan.py)
   ├─ Hermitian H_{v,k} -> Diagonal Padé [3/3] U_{v,k} in U(b) (covers eigenvalue -1 at finite norm)
   └─ Companion: Centerless Real SO(5) via squared real Padé [3/3] (Z(SO(5)) = {I_5})
   │
   ▼
[Step 2] O(log T) Associative Holonomy Scan + Cubic Halley-Polar Retraction (lyapunov_ssm/scan.py)
   ├─ Chunked Blelloch prefix product P_{t,k} = U_k(x_t) P_{t-1,k}
   └─ Pole-free H_polar(P) = P(I + 3 P^H P)^{-1}(3I + P^H P) on chunk carries (FP32 drift < 1e-4)
   │
   ▼
[Step 3] PU(b) Born-Fidelity Readout & CE-Gated Loop Closure L_MGH (lyapunov_ssm/unitary_scan.py)
   ├─ O(K C b^2) channel (tau / b^2)|Tr(Rhat_{c,k}^H P_k)|^2 (exact U(1) & +-I_b cocycle invariance)
   └─ Stop-gradient exp(-4 sg(L_CE)) loop closure + per-head CE + diverse spectral-rank init
   │
   ▼
[Step 4] Zero-Oracle Crystallization & 0-ULP int64 Blelloch Cayley Scan
   └─ Quotient-BFS + cocycle-aligned Peter-Weyl averaging -> exact bijection table mu (0.00 drift at T=100K)
   │
   ▼
[Step 5] Exact O(1) Premise Surgery (NA-RATTI), Resets (SR-PHA), & Stacks (lyapunov_ssm/sr_pha.py, lyapunov_cell.py)
   ├─ Left-action excision Ad_{P_{T:j+1}}(U_j^H) P_T & O(log M) UnitarySegmentTree
   ├─ Read-only Sparsemax-Lie LLM Sidecar (exact-zero filler bypass U_t = I_4)
   └─ AdjointSRPHA (semigroup resets) & LyapunovNonAbelianScanLayer (h_t^T P h_t <= 1)
```

---

## Installation

Requires Python `>= 3.10`, NumPy, and PyTorch `>= 2.2`. Optional extras install Hugging Face Transformers (`[llm]`), Matplotlib (`[plots]`), and pytest (`[dev]`).

```bash
git clone https://github.com/Tuafo/lyapunov-spectral-ssm.git
cd lyapunov-spectral-ssm
pip install -e .
```

Run the CPU-safe verification suite (zero Hugging Face downloads) and manuscript number verifier:

```bash
python -m pytest -q
python scripts/verify_paper_numbers.py
```

---

## Quickstart

### 1. Gauge-Free Projective Holonomy Scan (`CPQCHSpinorSSM`) & `0-ULP` Crystallization

```python
import torch
import torch.nn.functional as F
from lyapunov_ssm import CPQCHSpinorSSM, projective_mgh_loss

# Example: S_5 word problem (vocab=6 generators, n_out=120 group states)
model = CPQCHSpinorSSM(vocab=6, n_out=120, n_heads=8, b=4, eval_chunk_size=128)
x = torch.randint(0, 6, (32, 16))              # [B, T]
y = torch.randint(0, 120, (32, 16))            # [B, T] target group states
mask = torch.ones_like(y, dtype=torch.bool)

logits, states = model.forward_with_states(x)
ce_joint = F.cross_entropy(logits[mask], y[mask])
per_head_logits = model.per_head_born_logits(states)  # [B, T, K, C]
ce_heads = torch.stack([F.cross_entropy(per_head_logits[:, :, k][mask], y[mask]) for k in range(model.K)])
loss = ce_joint + ce_heads.mean() + 12.0 * projective_mgh_loss(states, y, mask, ce_joint, per_head_ce=ce_heads)

# After training: zero-oracle Quotient-BFS crystallization -> exact 0-ULP int64 scan
info = model.crystallize(x_cal=x, y_cal=y)
if info["crystallized"]:
    pred_ids = model.forward_int64(torch.randint(0, 6, (2, 100_000)))
```

### 2. Exact $O(1)$ Non-Abelian Premise Surgery (`NARATTISurgery` & `UnitarySegmentTree`)

```python
import torch
from lyapunov_ssm import NARATTISurgery, UnitarySegmentTree, blelloch_unitary_scan, pade33_unitary

# Random unitary sequence U_seq: [T, 4, 4]
M = torch.randn(64, 4, 4, dtype=torch.complex64)
U_seq = pade33_unitary(0.5 * (M + M.mH), n_sq=1)

# O(1) excision of premise j without re-scanning steps j+1..T-1
P_all = blelloch_unitary_scan(U_seq.unsqueeze(0)).squeeze(0)   # [T, 4, 4]
j = 17
P_excised = NARATTISurgery.excise_single(P_all[-1], P_all[j], U_seq[j])

# O(log T) dynamic out-of-order multi-premise edits
tree = UnitarySegmentTree(U_seq)
P_after_edit = tree.excise(j)
assert torch.allclose(P_excised, P_after_edit, atol=1e-5)
```

---

## Verified Benchmark Summary

All numbers below are programmatically verified against the committed JSON logs in [`results/`](results/) by [`scripts/verify_paper_numbers.py`](scripts/verify_paper_numbers.py).

### 1. Canonical Non-Solvable State-Tracking Extrapolation (`3` Seeds, Equal Budgets)

Source: [`results/literature_benchmark_results.json`](results/literature_benchmark_results.json) (`git_commit: 83e5982`, RTX 3060).

| Model | $A_5$ Params | $A_5$ ($T=16{,}384$) | $S_5$ Params | $S_5$ ($T=16{,}384$) | $S_6$ Params | $S_6$ ($T=4{,}096$) |
|---|---:|---:|---:|---:|---:|---:|
| **CPQCH-MGH (Ours)** | 16.9K | **100.0 ± 0.0** | 32.3K | **100.0 ± 0.0** | 145.4K | **100.0 ± 0.0** |
| **Spinor-SO(5) (Ours)** | 10.0K | **100.0 ± 0.0** | 19.0K | **100.0 ± 0.0** | 105.4K | **100.0 ± 0.0** |
| DeltaProduct ($n_h=8$) | 53.9K | 2.1 ± 0.1 | 55.9K | 1.2 ± 0.3 | 151.8K | 2.6 ± 2.7 |
| DeltaProduct ($n_h=4$) | 56.2K | 2.1 ± 0.1 | 58.6K | 1.4 ± 0.4 | 146.1K | 0.7 ± 0.1 |
| DeltaProduct ($n_h=2$) | 60.5K | 1.7 ± 0.1 | 63.5K | 0.9 ± 0.0 | 149.0K | 0.4 ± 0.0 |
| DeltaProduct ($n_h=1$) | 50.7K | 1.7 ± 0.0 | 53.7K | 0.9 ± 0.1 | 131.6K | 0.4 ± 0.1 |
| Gated DeltaNet | 59.5K | 1.7 ± 0.0 | 62.4K | 0.9 ± 0.0 | 147.1K | 0.1 ± 0.0 |
| Mamba Diag SSM | 53.6K | 1.6 ± 0.1 | 56.1K | 0.9 ± 0.1 | 137.8K | 0.3 ± 0.0 |
| Causal Transformer | 49.5K | 1.7 ± 0.0 | 52.5K | 0.9 ± 0.0 | 129.5K | 0.2 ± 0.0 |
| CPQCH-MGH (`0-ULP int64`) | — | — | — | **100.0 ± 0.0** ($T=100\text{K}$) | — | **100.0 ± 0.0** ($T=4{,}096$) |

### 2. Extended Hard-Regime Single-Factor Ablations (`3` Seeds)

Source: [`results/coxeter_ablation_results.json`](results/coxeter_ablation_results.json) (`git_commit: 560a315`, RTX 3060, `666.05 s`).

| Variant | Coxeter $S_5$ ($T=4{,}096$) | Coxeter Drift | Coxeter $\mathcal{L}_{\mathrm{MGH}}$ | $S_6$ ($T=16{,}384$) | $S_6$ Drift | $S_6$ $\mathcal{L}_{\mathrm{MGH}}$ |
|---|---:|---:|---:|---:|---:|---:|
| **Full CPQCH-MGH** | **100.0 ± 0.0** | `2.74e-05` | `0.0050` | **100.0 ± 0.0** | `2.22e-05` | `0.0010` |
| − `diverse_init` | 100.0 ± 0.0 | `2.98e-05` | `0.0064` | **66.7 ± 47.0** | `2.01e-05` | `0.0040` |
| − `per_head_CE` | 100.0 ± 0.0 | `2.67e-05` | **`0.1790`** | 100.0 ± 0.0 | `2.70e-05` | **`0.2955`** |
| − `L_MGH` | **66.7 ± 33.3** | `3.28e-05` | — | **70.5 ± 23.0** | `3.31e-05` | — |
| − `Halley_polar` | 100.0 ± 0.0 | **`1.55e-03`** | `0.0050` | 100.0 ± 0.0 | **`6.06e-03`** | `0.0010` |

### 3. Coxeter $S_5$ Poincaré Sweep, Formal Languages, & Frozen-LLM Premise Surgery

* **Coxeter $S_5$ Poincaré ball sweep:** `CPQCH-MGH` saturates the exact combinatorial ceiling $|B_L|/120$ across $`L_{\mathrm{train}} \in \{4,6,8,12,16\}`$ (`51.8%` vs `52.76%` at $L=4$, `81.4%` vs `82.62%` at $L=6$, `97.7%` vs `97.22%` at $L=8$, and `100.0 ± 0.0%` at $L \ge 12$, holding `100.0%` at $T=512$ while `DeltaProduct n_h=4` drops to `21.1 ± 0.8%`).
* **Formal languages (`3` seeds):** `CPQCH-MGH` and `Spinor-SO(5)` reach `100.0 ± 0.0%` on Parity (`T=512`) and Mod-5 (`T=512`) where all matched baselines score `≤ 58.9%` / `≤ 38.5%`; `Lyap-Scan` achieves `97.4 ± 0.4%` on Dyck-2 OOD depth-5.
* **Gauge control, `SR-PHA`, & frozen `Qwen/Qwen2.5-0.5B` (`results/kill_test_v5_results.json`, NVIDIA L4):** Linear-readout `Spinor-U(4)` collapses to `43.6 ± 0.6%` at $T=16{,}384$ (`5.30e-03` drift) while `CPQCH-MGH` holds `100.0 ± 0.0%` (`2.89e-05` drift). `SRPHASeqModel` holds `100.0 ± 0.0%` on 5-box KV + 80% filler + `RESET` at $T=16{,}384$. Over frozen `Qwen/Qwen2.5-0.5B` hidden states, the read-only `Sparsemax-Lie` sidecar achieves `100.0%` state & clause accuracy across `T = 16..256` on lexically disjoint narratives, `100.0%` out-of-order `NA-RATTI` premise surgery (`16/16` stories vs. `0.0%` Abelian), and exact `0.0` trigger mass across `12` held-out neutral prose passages.

---

## Reproducing Benchmarks

```bash
# 1. Canonical A_5, S_5, S_6, Coxeter sweep, Parity/Mod-5/Dyck-2, & standard ablations
python experiments/run_literature_benchmark.py --mode l4 --device cuda

# 2. Extended hard-regime single-factor ablations (Coxeter S_5 L=16 & long-horizon S_6 T=16,384)
python experiments/run_coxeter_ablation.py --mode l4 --device cuda

# 3. Gauge-invariance controls, sparse m=8, SR-PHA KV+RESET, & frozen Qwen2.5-0.5B NA-RATTI
python experiments/run_kill_test.py --mode l4 --device cuda --out results/kill_test_v5_results.json

# 4. Regenerate publication figures and verify all 441 manuscript numbers & AST zero-clamp
python scripts/generate_paper_figures.py
python scripts/verify_paper_numbers.py
```

For quick CPU-only smoke checks (`< 30 s`, zero Hugging Face downloads), pass `--mode smoke --device cpu`.

---

## Repository Layout

```text
lyapunov-spectral-ssm/
├── lyapunov_ssm/
│   ├── scan.py              # O(log T) Blelloch affine, unitary, Halley-Polar chunked, & 0-ULP int64 Cayley scans
│   ├── unitary_scan.py      # CPQCHSpinorSSM, SpinorSO5HolonomySSM, Padé [3/3], projective_mgh_loss, crystallize_generators
│   ├── sr_pha.py            # AdjointSRPHA, SRPHASeqModel, NARATTISurgery, UnitarySegmentTree, SparsemaxLieLLMSidecar
│   ├── lyapunov_cell.py     # Unclamped LyapunovNonAbelianScanLayer & SPD metric certificates
│   ├── literature.py        # A_5/S_5/S_6/Coxeter/Parity/Mod-5/Dyck-2 tasks, DeltaProduct, Gated DeltaNet, Mamba Diag, RoPE Transformer
│   ├── baselines.py         # Shared Pre-Norm + SwiGLU sequence model wrappers and parameter accounting
│   ├── tasks.py             # S_5/S_6 generators, Coxeter braids, SR-PHA KV+RESET, & lexically disjoint narrative templates
│   └── train.py             # Training loops, evaluation splits, and drift/norm audits
├── experiments/             # Reproducible benchmark runners (literature, extended Coxeter ablation, gauge/LLM suite)
├── scripts/                 # Figure generator & 441-check programmatic manuscript verifier
├── tests/                   # CPU-only unit, AST zero-clamp, scan parity, and smoke test suites
├── paper/                   # Full LaTeX manuscript (main.tex, references.bib, vector figures/)
├── results/                 # Committed GPU benchmark JSON logs
├── PAPER.md                 # Readable Markdown mirror of the manuscript
└── LICENSE                  # Apache License 2.0
```

---

## Citation

If you build on this work, please cite the Zenodo preprint:

> Goulart, T. M. R. (2026). Gauge-Free Projective Holonomy Scans for Non-Solvable State Tracking and Exact Premise Surgery (Version 1.0.0). Zenodo. https://doi.org/10.5281/zenodo.25805881

* **Version DOI (v1.0.0):** [`10.5281/zenodo.25805881`](https://doi.org/10.5281/zenodo.25805881)
* **Concept DOI (all versions):** [`10.5281/zenodo.25805880`](https://doi.org/10.5281/zenodo.25805880)

```bibtex
@misc{goulart2026cpqch,
  title     = {Gauge-Free Projective Holonomy Scans for Non-Solvable State Tracking and Exact Premise Surgery},
  author    = {Goulart, Thiago Maceno Rocha},
  year      = {2026},
  month     = dec,
  publisher = {Zenodo},
  version   = {1.0.0},
  doi       = {10.5281/zenodo.25805881},
  url       = {https://doi.org/10.5281/zenodo.25805881}
}
```

---

## License

Apache License 2.0 — see [LICENSE](LICENSE). Copyright 2026 Thiago Maceno Rocha Goulart.
