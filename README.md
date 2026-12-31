# lyapunov-spectral-ssm

[![Paper 1 DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25805881.svg)](https://doi.org/10.5281/zenodo.25805881) [![Paper 2 DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25838101.svg)](https://doi.org/10.5281/zenodo.25838101) [![License: Apache-2.0](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)

Strictly unclamped geometric state-space scans for $\mathsf{NC}^1$-complete combinatorial state tracking, uniting two standalone companion research manuscripts in one shared library:

1. **Paper 1 (v1.0.0) — Gauge-Free Projective Holonomy Scans & Exact Premise Surgery:** `CPQCH-MGH`, centerless real `Spinor-SO(5)`, exact $O(1)$ non-Abelian premise surgery (`NA-RATTI`), semigroup-reset adjoint memory (`Adjoint SR-PHA`), and unclamped Lyapunov-stabilized scans (`Lyap-Scan`) achieving `100.0 ± 0.0%` zero-shot extrapolation up to $S_6$ ($720$ states, $T=16{,}384$) and `0-ULP` `int64` execution at $T=100\text{K}$.
2. **Paper 2 (v1.0.0) — Factorial-Scale Slot Holonomy, Multi-Register Program Execution, & Unified Homotopy:** `FactoredSlotHolonomySSM` ($O(Kn^2)$ learned orthonormal object-slot probes with full wreath-product $`U(1) \wr S_n`$ gauge invariance, `2.20e18x` compression at $S_{20}$ = $2.43 \times 10^{18}$ states, `100.0 ± 0.0%` across `32` trajectories × $T=16{,}384$), `FactoredSRPHA` (exact binary `sparsemax` semigroup resets on $`n \in \{12, 20\}`$ multi-register pointer programs at $T=4{,}096$), and `UnifiedCPQCHSSM` (per-head CE-gated Linear-to-Born homotopy unifying sparse $m=8$ and Coxeter $S_5$ at `100.0 ± 0.0%` while annihilating the $\mathbb{Z}_2$ parity-twist obstruction in $SO(5)$).

> **Why another state-space scan?** Constant-depth Transformers and diagonal SSMs lie inside $\mathsf{TC}^0$ and fail to extrapolate on non-solvable group word problems ($`A_5, S_5, S_6, \dots, S_{20}`$), while even naive complex unitary scans plateau at `43.6%` at $T=16{,}384$ because central $U(1)$ phases wind around $S^1$ and FP32 rounding drifts off the unitary manifold. `lyapunov-spectral-ssm` resolves these obstructions step by step—from $720$ states to $2.43 \times 10^{18}$ states and imperative register programs—with **zero** `.clamp()` or `.clip()` calls anywhere in the codebase.

See the [Zenodo Preprint for Paper 1 (v1.0.0)](https://doi.org/10.5281/zenodo.25805881) (Concept DOI: [`10.5281/zenodo.25805880`](https://doi.org/10.5281/zenodo.25805880)) and the [Zenodo Preprint for Paper 2 (v1.0.0)](https://doi.org/10.5281/zenodo.25838101) (Concept DOI: [`10.5281/zenodo.25838100`](https://doi.org/10.5281/zenodo.25838100); [`paper2/main.pdf`](paper2/main.pdf), [`PAPER2.md`](PAPER2.md), [`paper2/main.tex`](paper2/main.tex)) for the complete mathematical formulations, proofs, and ablation analyses.

---

## Standalone Preprints

| Preprint | Zenodo DOI | Manuscript | Readable Mirror | LaTeX / BibTeX | Automated Verification |
|---|---|---|---|---|---|
| **Preprint 1:** *Gauge-Free Projective Holonomy Scans for Non-Solvable State Tracking and Exact Premise Surgery* | [v1.0.0 (`10.5281/zenodo.25805881`)](https://doi.org/10.5281/zenodo.25805881) · [Concept](https://doi.org/10.5281/zenodo.25805880) | [`paper/main.pdf`](paper/main.pdf) | [`PAPER.md`](PAPER.md) | [`main.tex`](paper/main.tex) · [`references.bib`](paper/references.bib) | `441/441` JSON checks (`verify_paper_numbers.py`) |
| **Preprint 2:** *Breaking the Factorial Readout Barrier and Unifying Projective Holonomy Scans for Combinatorial State Tracking* | [v1.0.0 (`10.5281/zenodo.25838101`)](https://doi.org/10.5281/zenodo.25838101) · [Concept](https://doi.org/10.5281/zenodo.25838100) | [`paper2/main.pdf`](paper2/main.pdf) | [`PAPER2.md`](PAPER2.md) | [`main.tex`](paper2/main.tex) · [`references.bib`](paper2/references.bib) | `436/436` JSON checks (`verify_paper2_numbers.py`) |

---

## Scope, Guarantees, and Honest Caveats

* **Zero hidden-state clamping anywhere:** Every module across `lyapunov_ssm/`, `experiments/`, `scripts/`, and `tests/` is AST-verified by `scripts/verify_paper_numbers.py`, `scripts/verify_paper2_numbers.py`, and `tests/` to contain `0` calls to `.clamp()`, `.clamp_()`, `.clip()`, or `.clip_()`. Stability comes strictly from geometry: pole-free diagonal Padé $[3/3]$ unitary maps, cubic Halley–Polar chunk retractions, exact Martins–Astudillo `sparsemax` endpoints, and SPD Lyapunov metric invariance ($`h_t^\top P h_t \le 1`$).
* **Invertible groups vs. non-group stacks & scope resets:** Pure unitary holonomy scans track invertible group actions ($`A_5, S_5, S_6, S_8, S_{10}, S_{20}`$, Parity, Mod-5) at `100.0 ± 0.0%` across $1024\times$ length extrapolation. Irreversible resets and context-free stacks require `AdjointSRPHA` / `FactoredSRPHA` (exact-zero/one semigroup resets) or `Lyap-Scan` (`97.4 ± 0.4%` on Dyck-2 OOD depth-5, beating `Causal Transformer` `94.0%`, `Mamba Diag SSM` `96.2%`, and `Gated DeltaNet` `97.1%`, while trailing `DeltaProduct n_h=4` `98.5 ± 0.3%` by `1.1 pp`).
* **From complementary optimization geometry (Paper 1) to a single unified scan (Paper 2):** In Paper 1 (`results/kill_test_v5_results.json`), centerless `Spinor-SO(5)` achieved `100.0 ± 0.0%` under sparse stride-$m=8$ supervision where `CPQCH-MGH` hit a quadratic Born saddle (`36.2 ± 45.1%`), whereas on Coxeter $S_5$ ($L=16$) `CPQCH-MGH` achieved `100.0 ± 0.0%` while `Spinor-SO(5)` reached `42.6 ± 11.9%`. Paper 2 resolves this split with `UnifiedCPQCHSSM` (multi-scale spectral-diverse init + per-head CE-gated Linear-to-Born homotopy, `100.0 ± 0.0%` on both sparse $m=8$ all-steps and Coxeter $S_5$) and proves why `UnifiedSpinorSO5SSM` drops to `66.7 ± 23.6%` on unsupervised odd steps via the $\mathbb{Z}_2$ parity-twist symmetry $`J = (-I_4) \oplus (+1) \in SO(5)`$.
* **Prototype-bank scaling vs. factored equivariant probes:** Explicit $|G|$-class Born prototypes and `0-ULP` `int64` Cayley compilation scale linearly in $|G|$ (`120` for $S_5$, `720` for $S_6$, requiring `2.81e13 GB` FP32 at $S_{20}$). Paper 2 breaks this $O(n!)$ barrier via `FactoredSlotHolonomySSM` and `FactoredSRPHA` ($O(Kn^2)$ learned orthonormal slot probes, `70.4K` total params at $S_{20}$, `2.20e18x` compression). Dense $n \times n$ unitary transitions still scale as $O(Kn^3)$ per token, motivating structured Butterfly/block-sparse transitions for $n \ge 256$; non-bijective register overwrites ($`r_i \leftarrow r_j`$) remain beyond pure permutation + global-reset semigroups.
* **Scope of the frozen-LLM study:** `SparsemaxLieLLMSidecar` is a strictly read-only probe over frozen `Qwen/Qwen2.5-0.5B` layers 23–24, evaluated on controlled, strictly lexically disjoint 5-entity swap templates (`T = 16..256`), 16 prose premise-surgery stories (`T = 64`), and 12 held-out neutral prose passages (`0.0` max trigger mass). End-to-end joint pretraining inside billion-parameter LLMs remains future work.
* **Programmatic number provenance:** Every table across both manuscripts is reconciled programmatically against committed JSON logs—`441/441` exact checks in [`scripts/verify_paper_numbers.py`](scripts/verify_paper_numbers.py) covering [`results/literature_benchmark_results.json`](results/literature_benchmark_results.json), [`results/coxeter_ablation_results.json`](results/coxeter_ablation_results.json), and [`results/kill_test_v5_results.json`](results/kill_test_v5_results.json); and `436/436` exact checks in [`scripts/verify_paper2_numbers.py`](scripts/verify_paper2_numbers.py) covering [`results/paper2_breakthrough_results.json`](results/paper2_breakthrough_results.json) and [`results/paper2_program_and_s20_results.json`](results/paper2_program_and_s20_results.json).

---

## Architecture Pipeline

### Paper 1 — Projective Holonomy Scans, Crystallization, Premise Surgery, & Stacks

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

### Paper 2 — Factorial-Scale Object-Slot Probes, Semigroup Register Execution, & Unified Homotopy (`lyapunov_ssm/paper2.py`)

```text
Discrete Token Stream x_1, ..., x_T (S_5..S_20 / Multi-Register Bytecode / Sparse m=8 & Coxeter S_5)
   │
   ▼
[Stage 1] Pole-Free Unitary Transitions & Optional Binary Sparsemax Reset Gate
   └─ U_{v,k} = H_polar(Pade33(H_{v,k})) in U(b);  r_{v,k} = sparsemax([0, z_{v,k}])_1 in {0} U (0,1) U {1}
   │
   ▼
[Stage 2] O(log T) Associative Holonomy Scan + Cubic Halley-Polar Chunk Carry (C = 128)
   └─ Unitary P_{t,k} = U_{t,k} P_{t-1,k}  or  Semigroup P_{t,k} = (1 - r_{t,k}) U_{t,k} P_{t-1,k} + r_{t,k} I_b
   │
   ├──► [Stage 3A] FactoredSlotHolonomySSM & FactoredSRPHA (O(K n^2) Readout, 2.20e18x Compression at S_20)
   │      ├─ Learned orthonormal frame B_k in U(n) -> W_{t,k} = B_k^H P_{t,k} B_k, M_{t,k}(i->j) = |(W_{t,k})_{j,i}|^2
   │      └─ Full U(1) wr S_n wreath-product gauge invariance + O(1/n)-collision stabilizer L_MGH + basis-free RESET
   │
   └──► [Stage 3B] UnifiedCPQCHSSM (CE-Gated Linear-to-Born Homotopy)
          └─ Multi-scale spectral-diverse init + gamma_k(t) = exp(-1.5 sg(CE_k^ema)) -> 1.0 (pure PU(4) eval)
```

---

## Installation & Verification

Requires Python `>= 3.10`, NumPy, and PyTorch `>= 2.2`. Optional extras install Hugging Face Transformers (`[llm]`), Matplotlib (`[plots]`), and pytest (`[dev]`).

```bash
git clone https://github.com/Tuafo/lyapunov-spectral-ssm.git
cd lyapunov-spectral-ssm
pip install -e .
```

Run the CPU-safe verification suite (`22` tests, zero Hugging Face downloads) and both manuscript number verifiers (`441/441` + `436/436` checks + AST zero-clamp):

```bash
python -m pytest -q
python scripts/verify_paper_numbers.py
python scripts/verify_paper2_numbers.py
```

---

## Quickstart

### 1. Gauge-Free Projective Holonomy Scan (`CPQCHSpinorSSM`) & `0-ULP` Crystallization (Paper 1)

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

### 2. Exact $O(1)$ Non-Abelian Premise Surgery (`NARATTISurgery` & `UnitarySegmentTree`, Paper 1)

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

### 3. Factorial-Scale $S_{20}$ Slot Holonomy, Multi-Register `FactoredSRPHA`, & `UnifiedCPQCHSSM` (Paper 2)

```python
import torch
from lyapunov_ssm import FactoredSlotHolonomySSM, UnifiedCPQCHSSM, slot_factored_mgh_loss
from lyapunov_ssm.paper2 import FactoredSRPHA

# S_20 (2.43e18 states!) in only 70.4K parameters with O(K n^2) orthonormal slot probes
s20_model = FactoredSlotHolonomySSM(n_slots=20, vocab=21, n_heads=4, eval_chunk_size=128)
x = torch.randint(0, 21, (4, 64))
logits, per_k, W_states, _ = s20_model.forward_train_heads(x)  # logits: [B, T, 20, 20], W_states: [B, T, K, 20, 20]

# Imperative 20-register pointer programs with learned exact binary {0,1} sparsemax RESET_SCOPE
prog_model = FactoredSRPHA(n_slots=20, vocab=30, n_heads=4, eval_chunk_size=128)
prog_logits = prog_model(torch.randint(0, 30, (2, 64)))

# Unified PU(4) scan with CE-gated Linear-to-Born homotopy (sparse m=8 + Coxeter S_5)
unified = UnifiedCPQCHSSM(vocab=6, n_out=120, n_heads=8, b=4, hom_alpha=1.5)
u_logits, u_per_k, _ = unified.forward_train_heads(torch.randint(0, 6, (4, 32)))
```

---

## Verified Benchmark Summary

All numbers below are programmatically verified against the committed JSON logs in [`results/`](results/) by [`scripts/verify_paper_numbers.py`](scripts/verify_paper_numbers.py) (`441/441` checks) and [`scripts/verify_paper2_numbers.py`](scripts/verify_paper2_numbers.py) (`436/436` checks).

### Paper 1 — Canonical Non-Solvable Extrapolation, Hard Ablations, & Frozen-LLM Surgery

#### 1. Canonical Non-Solvable State-Tracking Extrapolation (`3` Seeds, Equal Budgets)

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

#### 2. Extended Hard-Regime Single-Factor Ablations (`3` Seeds)

Source: [`results/coxeter_ablation_results.json`](results/coxeter_ablation_results.json) (`git_commit: 560a315`, RTX 3060, `666.05 s`).

| Variant | Coxeter $S_5$ ($T=4{,}096$) | Coxeter Drift | Coxeter $\mathcal{L}_{\mathrm{MGH}}$ | $S_6$ ($T=16{,}384$) | $S_6$ Drift | $S_6$ $\mathcal{L}_{\mathrm{MGH}}$ |
|---|---:|---:|---:|---:|---:|---:|
| **Full CPQCH-MGH** | **100.0 ± 0.0** | `2.74e-05` | `0.0050` | **100.0 ± 0.0** | `2.22e-05` | `0.0010` |
| − `diverse_init` | 100.0 ± 0.0 | `2.98e-05` | `0.0064` | **66.7 ± 47.0** | `2.01e-05` | `0.0040` |
| − `per_head_CE` | 100.0 ± 0.0 | `2.67e-05` | **`0.1790`** | 100.0 ± 0.0 | `2.70e-05` | **`0.2955`** |
| − `L_MGH` | **66.7 ± 33.3** | `3.28e-05` | — | **70.5 ± 23.0** | `3.31e-05` | — |
| − `Halley_polar` | 100.0 ± 0.0 | **`1.55e-03`** | `0.0050` | 100.0 ± 0.0 | **`6.06e-03`** | `0.0010` |

#### 3. Coxeter $S_5$ Poincaré Sweep, Formal Languages, & Frozen-LLM Premise Surgery

* **Coxeter $S_5$ Poincaré ball sweep:** `CPQCH-MGH` saturates the exact combinatorial ceiling $|B_L|/120$ across $`L_{\mathrm{train}} \in \{4,6,8,12,16\}`$ (`51.8%` vs `52.76%` at $L=4$, `81.4%` vs `82.62%` at $L=6$, `97.7%` vs `97.22%` at $L=8$, and `100.0 ± 0.0%` at $L \ge 12$, holding `100.0%` at $T=512$ while `DeltaProduct n_h=4` drops to `21.1 ± 0.8%`).
* **Formal languages (`3` seeds):** `CPQCH-MGH` and `Spinor-SO(5)` reach `100.0 ± 0.0%` on Parity (`T=512`) and Mod-5 (`T=512`) where all matched baselines score `≤ 58.9%` / `≤ 38.5%`; `Lyap-Scan` achieves `97.4 ± 0.4%` on Dyck-2 OOD depth-5.
* **Gauge control, `SR-PHA`, & frozen `Qwen/Qwen2.5-0.5B` (`results/kill_test_v5_results.json`, NVIDIA L4):** Linear-readout `Spinor-U(4)` collapses to `43.6 ± 0.6%` at $T=16{,}384$ (`5.30e-03` drift) while `CPQCH-MGH` holds `100.0 ± 0.0%` (`2.89e-05` drift). `SRPHASeqModel` holds `100.0 ± 0.0%` on 5-box KV + 80% filler + `RESET` at $T=16{,}384$. Over frozen `Qwen/Qwen2.5-0.5B` hidden states, the read-only `Sparsemax-Lie` sidecar achieves `100.0%` state & clause accuracy across `T = 16..256` on lexically disjoint narratives, `100.0%` out-of-order `NA-RATTI` premise surgery (`16/16` stories vs. `0.0%` Abelian), and exact `0.0` trigger mass across `12` held-out neutral prose passages.

---

### Paper 2 — Factorial Scaling to $S_{20}$, Multi-Register Programs, & Unified Homotopy (`3` Seeds)

Sources: [`results/paper2_breakthrough_results.json`](results/paper2_breakthrough_results.json) & [`results/paper2_program_and_s20_results.json`](results/paper2_program_and_s20_results.json) (RTX 3060, `436/436` checks PASS).

#### 4. Scaling Non-Abelian Extrapolation to $S_{20}$ ($2.43 \times 10^{18}$ States, `2.20e18x` Readout Compression)

| Group | Model | Params | ID Exact (%) | Long Slot (%) | Long Exact (%) | Bijection (%) | Max Drift |
|---|---|---:|---:|---:|---:|---:|---:|
| $S_5$ ($120$) | **FactoredSlotHolonomy (Ours)** | 1.4K | 100.0 ± 0.0 | 100.0 ± 0.0 | **100.0 ± 0.0** | 100.0 ± 0.0 | `2.61e-05` |
| $S_8$ ($40\text{K}$) | **FactoredSlotHolonomy (Ours)** | 5.1K | 100.0 ± 0.0 | 100.0 ± 0.0 | **100.0 ± 0.0** | 100.0 ± 0.0 | `2.46e-05` |
| $S_{10}$ ($3.63\text{M}$) | **FactoredSlotHolonomy (Ours)** | 9.6K | 100.0 ± 0.0 | 100.0 ± 0.0 | **100.0 ± 0.0** | 100.0 ± 0.0 | `2.32e-05` |
| $S_{10}$ ($3.63\text{M}$) | DeltaProduct ($n_h=4$) / Gated DeltaNet | 37.9K / 28.7K | 6.6 / 4.5 | 10.0 / 10.0 | 0.05 / 0.04 | 0.21 / 0.20 | — |
| $S_{20}$ ($T=4{,}096$) | **FactoredSlotHolonomy (Ours)** | 70.4K | 100.0 ± 0.0 | 100.0 ± 0.0 | **100.0 ± 0.0** | 100.0 ± 0.0 | `3.21e-05` |
| $S_{20}$ ($T=4{,}096$) | DeltaProduct ($n_h=4$) / Gated DeltaNet | 70.7K / 76.8K | 2.1 / 2.2 | 5.9 / 5.8 | 0.02 / 0.02 | 1.4 / 2.8 | — |
| $S_{20}$ ($32 \times T=16{,}384$) | **FactoredSlotHolonomy (Ours)** | 70.4K | — | 100.0 ± 0.0 | **100.0 ± 0.0** | 100.0 ± 0.0 | `3.46e-05` |

#### 5. Multi-Variable Register Pointer Programs ($`n \in \{12, 20\}`$, $`T_{\mathrm{train}}=48 \to T_{\mathrm{eval}}=4{,}096`$)

| Regs | Model | Params | ID Exact (%) | Scoped Exact (%) | Scoped Final (%) | Persist. Exact (%) | Exact Binary Heads |
|---|---|---:|---:|---:|---:|---:|---:|
| $n=12$ | **FactoredSRPHA (Ours)** | 26.6K | **100.0 ± 0.0** | **100.0 ± 0.0** | **100.0 ± 0.0** | **100.0 ± 0.0** | `12/12` |
| $n=12$ | FactoredSlot (no reset) | 26.5K | 43.4 ± 0.2 | 4.2 ± 0.1 | 0.0 ± 0.0 | 4.8 ± 0.2 | — |
| $n=12$ | DeltaProduct / Gated DeltaNet / Transformer | 39.7K / 30.5K / 54.4K | 21.8 / 18.8 / 21.7 | 1.9 / 1.7 / 0.70 | 0.0 / 0.0 / 0.0 | 0.06 / 0.05 / 0.05 | — |
| $n=20$ | **FactoredSRPHA (Ours)** | 99.3K | **100.0 ± 0.0** | **100.0 ± 0.0** | **100.0 ± 0.0** | **100.0 ± 0.0** | `12/12` |
| $n=20$ | FactoredSlot (no reset) | 99.2K | 43.5 ± 0.0 | 2.9 ± 0.1 | 0.0 ± 0.0 | 3.0 ± 0.1 | — |
| $n=20$ | DeltaProduct / Gated DeltaNet / Transformer | 129.1K / 101.0K / 110.2K | 17.4 / 13.1 / 12.7 | 1.9 / 1.5 / 0.70 | 4.2 / 0.0 / 0.0 | 0.05 / 0.03 / 0.03 | — |

#### 6. Unifying Sparse $m=8$ Supervision & High-Diameter Coxeter $S_5$ ($L=16$)

| Regime | Model | Params | `T64` (%) | `T4096_m8` / `T4096` (%) | `T4096_all` / `Braid` (%) | Max Drift |
|---|---|---:|---:|---:|---:|---:|
| Sparse $m=8$ | **UnifiedCPQCH (Homotopy, Ours)** | 32.3K | **100.0 ± 0.0** | **100.0 ± 0.0** | **100.0 ± 0.0** | `2.81e-05` |
| Sparse $m=8$ | UnifiedSpinorSO5 (Ours) | 25.2K | 100.0 ± 0.0 | 100.0 ± 0.0 | 66.7 ± 23.6 | `2.38e-05` |
| Sparse $m=8$ | UnifiedCPQCH (no homotopy abl.) | 32.3K | 1.7 ± 1.1 | 0.8 ± 0.1 | 0.8 ± 0.0 | `3.08e-05` |
| Coxeter $L=16$ | **UnifiedCPQCH (Homotopy, Ours)** | 31.8K | **100.0 ± 0.0** | **100.0 ± 0.0** | **100.0 ± 0.0** | `3.42e-05` |
| Coxeter $L=16$ | **UnifiedSpinorSO5 (Ours)** | 24.8K | 100.0 ± 0.0 | 100.0 ± 0.0 | 100.0 ± 0.0 | `3.26e-05` |

---

## Reproducing Benchmarks

```bash
# --- Paper 1 (v1.0.0) ---
# 1. Canonical A_5, S_5, S_6, Coxeter sweep, Parity/Mod-5/Dyck-2, & standard ablations
python experiments/run_literature_benchmark.py --mode l4 --device cuda

# 2. Extended hard-regime single-factor ablations (Coxeter S_5 L=16 & long-horizon S_6 T=16,384)
python experiments/run_coxeter_ablation.py --mode l4 --device cuda

# 3. Gauge-invariance controls, sparse m=8, SR-PHA KV+RESET, & frozen Qwen2.5-0.5B NA-RATTI
python experiments/run_kill_test.py --mode l4 --device cuda --out results/kill_test_v5_results.json

# 4. Regenerate Paper 1 figures and verify all 441 manuscript numbers & AST zero-clamp
python scripts/generate_paper_figures.py
python scripts/verify_paper_numbers.py

# --- Paper 2 (Factorial Scaling, Multi-Register Programs, & Unified Homotopy) ---
# 5. FactoredSlotHolonomySSM (S_5..S_20, T=4,096) & UnifiedCPQCH / UnifiedSpinorSO5 (sparse m=8 + Coxeter S_5)
python experiments/run_paper2_breakthroughs.py --mode rtx3060 --device cuda --out results/paper2_breakthrough_results.json

# 6. Ultra-long S_20 (32 x T=16,384), FactoredSRPHA register programs (n=12, 20), & homotopy telemetry
python experiments/run_program_state_benchmark.py --mode rtx3060 --device cuda --out results/paper2_program_and_s20_results.json

# 7. Regenerate Paper 2 figures and verify all 436 manuscript numbers & AST zero-clamp
python scripts/generate_paper2_figures.py
python scripts/verify_paper2_numbers.py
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
│   ├── paper2.py            # Paper 2: FactoredSlotHolonomySSM, FactoredSRPHA, UnifiedCPQCHSSM, UnifiedSpinorSO5SSM
│   ├── literature.py        # A_5/S_5/S_6/Coxeter/Parity/Mod-5/Dyck-2 tasks, DeltaProduct, Gated DeltaNet, Mamba Diag, RoPE Transformer
│   ├── baselines.py         # Shared Pre-Norm + SwiGLU sequence model wrappers and parameter accounting
│   ├── tasks.py             # S_5/S_6 generators, Coxeter braids, SR-PHA KV+RESET, & lexically disjoint narrative templates
│   └── train.py             # Training loops, evaluation splits, and drift/norm audits
├── experiments/             # Reproducible benchmark runners (Paper 1 & Paper 2 suites)
├── scripts/                 # Publication figure generators & automated manuscript verifiers (441 + 436 checks)
├── tests/                   # 22 CPU-only unit, AST zero-clamp, scan parity, Paper 1 & Paper 2 smoke tests
├── paper/                   # Paper 1 (v1.0.0): main.tex, main.pdf, references.bib, vector figures/
├── paper2/                  # Paper 2 (v1.0.0): main.tex, main.pdf, main.bbl, references.bib, arXiv tarball, vector figures/
├── results/                 # Committed GPU benchmark JSON logs (Paper 1 & Paper 2)
├── PAPER.md                 # Readable Markdown mirror of Paper 1
├── PAPER2.md                # Readable Markdown mirror of Paper 2
└── LICENSE                  # Apache License 2.0
```

---

## Citation

If you build on either preprint or this repository, please cite the relevant manuscript.

### Paper 1 — Gauge-Free Projective Holonomy Scans (Zenodo Preprint v1.0.0)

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

### Paper 2 — Factorial-Scale Slot Holonomy & Unified Projective Scans (Zenodo Preprint v1.0.0)

> Goulart, T. M. R. (2026). Breaking the Factorial Readout Barrier and Unifying Projective Holonomy Scans for Combinatorial State Tracking (Version 1.0.0). Zenodo. https://doi.org/10.5281/zenodo.25838101

* **Version DOI (v1.0.0):** [`10.5281/zenodo.25838101`](https://doi.org/10.5281/zenodo.25838101)
* **Concept DOI (all versions):** [`10.5281/zenodo.25838100`](https://doi.org/10.5281/zenodo.25838100)

```bibtex
@misc{goulart2026factoredholonomy,
  title     = {Breaking the Factorial Readout Barrier and Unifying Projective Holonomy Scans for Combinatorial State Tracking},
  author    = {Goulart, Thiago Maceno Rocha},
  year      = {2026},
  month     = dec,
  publisher = {Zenodo},
  version   = {1.0.0},
  doi       = {10.5281/zenodo.25838101},
  url       = {https://doi.org/10.5281/zenodo.25838101}
}
```

---

## License

Apache License 2.0 — see [LICENSE](LICENSE). Copyright 2026 Thiago Maceno Rocha Goulart.
