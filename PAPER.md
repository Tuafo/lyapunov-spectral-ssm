# Gauge-Free Projective Holonomy Scans for Non-Solvable State Tracking and Exact Premise Surgery

**Thiago Maceno Rocha Goulart** · [GitHub](https://github.com/Tuafo/lyapunov-spectral-ssm) · ORCID [0009-0003-1050-2012](https://orcid.org/0009-0003-1050-2012) · December 2026  
**Zenodo Preprint (v1.0.0):** [https://doi.org/10.5281/zenodo.25805881](https://doi.org/10.5281/zenodo.25805881) · **Concept DOI (all versions):** [`10.5281/zenodo.25805880`](https://doi.org/10.5281/zenodo.25805880)

> **Readable Markdown Mirror of [`paper/main.tex`](paper/main.tex)** (Bibliography: [`paper/references.bib`](paper/references.bib)). Every reported number is programmatically verified against [`results/literature_benchmark_results.json`](results/literature_benchmark_results.json), [`results/coxeter_ablation_results.json`](results/coxeter_ablation_results.json), and [`results/kill_test_v5_results.json`](results/kill_test_v5_results.json) by [`scripts/verify_paper_numbers.py`](scripts/verify_paper_numbers.py).

---

## Abstract

Linear-time sequence models—including diagonal State-Space Models (SSMs) and Transformers—are provably confined to the constant-depth circuit class $\mathsf{TC}^0$, preventing exact tracking of $\mathsf{NC}^1$-complete non-solvable group word problems such as $A_5$, $S_5$, and $S_6$. Recent negative-eigenvalue and multi-Householder delta-rule recurrences (`DeltaProduct`) extend finite-horizon expressivity, yet still collapse toward the Abelian chance ceiling at ultra-long horizons ($T \gg T_{\mathrm{train}}$) due to dissipative spectral decay and finite Cartan–Dieudonné reflection rank. We build a gauge-free projective holonomy architecture step by step, resolving the algebraic, numerical, and geometric obstructions to exact non-Abelian state tracking without a single hidden-state clamp anywhere in the codebase.

First, we diagnose why naive complex unitary holonomy scans still plateau far below $100\%$: the $U(1)$ determinant obstruction ($`\mathrm{Hom}_{\mathrm{inj}}(S_5, SU(4)) = \varnothing`$) coupled with a Higher-Casimir Padé/Cayley determinant anomaly rotates central phases around $S^1 = Z(U(b))$, while secular $O(T\varepsilon_{\mathrm{fp32}})$ rounding pushes products off the unitary manifold. We introduce **CPQCH-MGH**, a parallel $O(\log T)$-depth projective holonomy scan combining: (i) pole-free diagonal Padé $[3/3]$ unitary transitions covering eigenvalue $-1$ at finite norm; (ii) an $O(KCb^2)$ Cauchy–Schwarz Born-Fidelity readout channel with exact $PU(b)$ gauge invariance; (iii) unconditionally pole-free cubic Halley–Polar chunk-carry retraction; (iv) cross-entropy-gated projective loop closure ($\mathcal{L}_{\mathrm{MGH}}$) with per-head auxiliary supervision; and (v) zero-oracle quotient-BFS cocycle-aligned spinor crystallization into a `0-ULP` `int64` Blelloch Cayley scan.

Across matched-parameter, equal-budget benchmarks, **CPQCH-MGH** and its centerless real companion **Spinor-SO(5)** achieve **$100.0 \pm 0.0\%$** zero-shot extrapolation on $A_5$ ($T=16{,}384$, $16.9\text{K}$ params), $S_5$ ($T=16{,}384$, $32.3\text{K}$ params; $100.0\%$ `0-ULP` `int64` at $T=100{,}000$), and $S_6$ ($T=4{,}096$, $145.4\text{K}$ params), whereas all matched baselines (`DeltaProduct` $`n_h \in \{1,2,4,8\}`$, `Gated DeltaNet`, `Mamba Diag SSM`, `Causal Transformer`) fall to $\le 2.6\%$. Single-factor ablations on Coxeter $S_5$ ($L=16$, $T=4{,}096$) and long-horizon $S_6$ ($T=16{,}384$) confirm that every component is individually necessary: removing $\mathcal{L}_{\mathrm{MGH}}$ collapses accuracy to $66.7\%$ / $70.5\%$, removing `diverse_init` collapses $S_6$ to $66.7\%$, removing `per_head_CE` inflates loop-closure residual $\mathcal{L}_{\mathrm{MGH}}$ by $35.7\times$ / $292.3\times$, and removing Halley–Polar blows up unitarity drift by $56.7\times$ / $273\times$. On Coxeter $S_5$ length sweeps ($`L_{\mathrm{train}} \in \{4,6,8,12,16\}`$), **CPQCH-MGH** tracks the exact theoretical Poincaré polynomial ball ceiling $|B_L|/120$ to within one percentage point while `DeltaProduct` ($n_h=4$) collapses to $21.1\%$ at $T=512$. Finally, we derive exact $O(1)$ non-Abelian left-action premise excision (**NA-RATTI**) and demonstrate a read-only `Sparsemax-Lie` holonomy sidecar over frozen `Qwen/Qwen2.5-0.5B` hidden states achieving $100.0\%$ state tracking across $`T \in \{16,\dots,256\}`$ on lexically disjoint narratives, $100.0\%$ out-of-order premise surgery (vs. $0.0\%$ Abelian baseline), and exact $0.0$ trigger mass across held-out neutral prose.

---

## 1. Introduction: Why Do Parallel Sequence Models Lose Track of State?

Imagine five numbered boxes sitting on a table and a long stream of swap or cycle instructions. A ten-line loop tracks the exact permutation effortlessly across sixteen thousand steps, yet constant-depth Transformers (Vaswani et al., 2017; Merrill & Sabharwal, 2023; Liu et al., 2023) and selective diagonal SSMs (Gu et al., 2022; Gu & Dao, 2024; Dao & Gu, 2024; Merrill et al., 2024; Sarrof et al., 2024) fail once sequences outgrow training length. By the Krohn–Rhodes prime decomposition theorem (Krohn & Rhodes, 1965) and Barrington's theorem (Barrington, 1989), non-solvable group word problems ($A_5$, $S_5$, $S_6$) are complete for $\mathsf{NC}^1$, whereas constant-depth log-precision Transformers and diagonal SSMs lie inside $\mathsf{TC}^0$.

Negative-eigenvalue recurrences (Grazzi et al., 2025) unlock Abelian $\mathbb{Z}_2$ parity, and products of $n_h$ rank-1 Householder transitions (`DeltaProduct`, Siems et al., 2025; building on `DeltaNet`, Yang et al., 2024, and `Gated DeltaNet`, Yang et al., 2025) raise single-layer reflection rank via the Cartan–Dieudonné theorem (Artin, 1957). Yet two failure modes persist at long horizons ($`T \in \{4{,}096, 16{,}384\}`$):
1. **Dissipative decay and manifold departure:** Mixing scalar decay with non-unitary rank-1 writes causes hidden states to contract or drift off the group orbit.
2. **Hidden gauge obstructions in unitary scans:** Naive complex unitary holonomy scans (`Spinor-U(4)`) still collapse from $100.0\%$ at $T=32$ to $43.6\%$ at $T=16{,}384$ on $S_5$ because central $U(1)$ phases wind around $S^1 = Z(U(b))$ while FP32 rounding accumulates $O(T\varepsilon_{\mathrm{fp32}})$ normal-bundle drift.

---

## 2. Building Gauge-Free Projective Holonomy Scans Step by Step

We maintain $K$ parallel matrix states $`P_{t,k} = U_k(x_t) P_{t-1,k} \in U(b)`$ ($`P_{0,k} = I_b`$) evaluated in $O(T)$ work and $O(\log T)$ parallel depth via a functional Blelloch prefix scan (Blelloch, 1990), with **zero** `.clamp()` / `.clip()` calls anywhere in the library:

```text
Input Stream x_1, ..., x_T (Discrete Group Tokens / KV+RESET / Frozen-LLM Clause Embeddings)
   │
   ▼
Step 1: Pole-Free Unitary Transitions — Diagonal Padé [3/3] (or centerless real SO(5))
   │    H_{v,k} in u(b) -> U_{v,k} = [R_{3,3}(i 2^{-n_sq} H_{v,k})]^{2^{n_sq}} in U(b)
   ▼
Step 2: O(log T) Associative Holonomy Scan + Cubic Halley-Polar Chunk Retraction (C = 128)
   │    P_{t,k} = U_k(x_t) P_{t-1,k}, H_polar(P) = P(I + 3 P^H P)^{-1}(3I + P^H P)
   ▼
Step 3: Gauge-Free PU(b) Born-Fidelity Readout & CE-Gated Loop Closure (L_MGH)
   │    O(K C b^2) channel (tau / b^2)|Tr(Rhat_{c,k}^H P_k)|^2 kills U(1) phase & +-I_b cocycles
   ▼
Step 4: Zero-Oracle Quotient-BFS Cocycle-Aligned Crystallization -> 0-ULP int64 Cayley Scan
   │    Discovers exact |G| bijection table mu -> 0.00e+00 drift at T = 100,000
   ▼
Step 5: Exact O(1) Non-Abelian Premise Surgery (NA-RATTI), Resets (SR-PHA), & Stacks (Lyap-Scan)
        Ad_{P_{T:j+1}}(U_j^H) P_T, O(log M) UnitarySegmentTree, & Sparsemax-Lie LLM Sidecar
```

### Step 1: Pole-Free Diagonal Padé $[3/3]$ Unitary Transitions (Proposition 1)
*Why naive maps break:* Single-step real Cayley $(I-A)(I+A)^{-1}$ is trapped in $SO(b)$ ($\det = +1$, missing every odd permutation) and has a pole at eigenvalue $-1$ (every swap/transposition!). Meanwhile, `eigh` breaks autograd at repeated eigenvalues.  
*Fix & guarantee:* For any Hermitian $H = H^\dagger \in \mathfrak{u}(b)$ and $`X = i\,2^{-n_{\mathrm{sq}}} H`$, $`R_{3,3}(X) = D(X)^{-1} N(X)`$ satisfies $|D(i\lambda)|^2 = 1 + \frac{\lambda^2}{20} + \frac{\lambda^4}{600} + \frac{\lambda^6}{14400} \ge 1$ (unconditionally pole-free), exact unitarity $`R_{3,3}(iH)^\dagger R_{3,3}(iH) = I_b`$, and exact eigenvalue $-1$ coverage at finite norm ($\lambda = \sqrt{10}$ for $n_{\mathrm{sq}}=0$, or $\lambda = 2t \approx 3.142018 \approx \pi$ for $n_{\mathrm{sq}}=1$ where $t^3 - 12t^2 - 60t + 120 = 0$) with smooth autograd derivatives even across degenerate spectra.

### Step 2: Eliminating the $U(1)$ Phase Obstruction via Born-Fidelity Readout (Theorem 1)
*Why complex unitary scans still plateau:* Because $`\mathrm{Hom}_{\mathrm{inj}}(S_5, SU(4)) = \varnothing`$ (any $SU(4)$ lift passes through the Schur double cover $2\cdot S_5$ carrying $\pm I_4$ cocycles) and even traceless $H_0 \in \mathfrak{su}(b)$ leaks determinant phase $`\arg\det R_{p,p}(iH_0) = \sum_{m \ge p} c_{2m+1}\mathrm{Tr}(H_0^{2m+1}) \neq 0`$ (verified on traceless $H_0$: $|\mathrm{Tr}(H_0)| = 0.0$, yet $`\arg\det R_{3,3}(iH_0) = -0.02064\text{ rad}`$ and $`\arg\det R_{1,1}(-iH_0) = 0.89659\text{ rad}`$), global phase $e^{i\phi}$ winds around $S^1 = Z(U(b))$ and flips linear readouts.  
*Two cures:*
1. **CPQCH-MGH ($PU(b)$ Born-Fidelity Channel):** $`\ell_c(P) = \sum_{k=1}^K w_k \frac{\tau}{b^2}|\mathrm{Tr}(\widehat{R}_{c,k}^\dagger P_k)|^2`$ ($\tau = \mathrm{softplus}(\tilde{\tau}) + 1$) is identically invariant under $`P_k \mapsto e^{i\phi_k} P_k`$ and $\pm I_b$ spinor cocycles, sharply bounded in $[0, 1]$ by Cauchy–Schwarz, and runs in $O(KCb^2)$ instead of $O(KCb^4)$ Veronese lifts.
2. **Spinor-SO(5) (Centerless Real Companion):** Embeds $S_n \hookrightarrow SO(n)$ via $\rho_{\mathrm{std}} \oplus \mathrm{sgn}$ using squared real Padé $[3/3]$. For odd $b=5$, $`Z(SO(5)) = \{I_5\}`$ is strictly trivial, eliminating continuous phase winding algebraically in real arithmetic.

### Step 3 & Step 4: Cubic Halley–Polar Retraction (Theorem 2), $\mathcal{L}_{\mathrm{MGH}}$, and `0-ULP` Crystallization
*Why FP32 scans drift and cross-entropy diffuses:* Multiplying $16{,}384$ FP32 matrices accumulates $O(T\varepsilon_{\mathrm{fp32}})$ normal-bundle drift, while cross-entropy saturates once short-horizon margins separate, leaving tiny relator curvature that random-walks as $\sqrt{T}$.  
*Fix & guarantee:*
- **Halley–Polar:** One step of $`\mathcal{H}_{\mathrm{polar}}(P) = P(I_b + 3P^\dagger P)^{-1}(3I_b + P^\dagger P)`$ (Higham, 2008; Nakatsukasa et al., 2010) is unconditionally pole-free ($`I_b + 3P^\dagger P \succeq I_b`$) and maps every singular value $`\sigma_i = 1 + \delta_i`$ cubically to $`\delta_i' = \frac{\delta_i^3}{4 + 6\delta_i + 3\delta_i^2}`$ ($< 2.6\times 10^{-7}$ for $`|\delta_i| \le 10^{-2}`$), cutting FP32 drift by $43\times$–$273\times$.
- **CE-Gated Loop Closure ($\mathcal{L}_{\mathrm{MGH}}$):** Minimizing $`\mathcal{L}_{\mathrm{CE}} + \frac{1}{K}\sum_k \mathcal{L}_{\mathrm{CE}}^{(k)} + 12\,\mathcal{L}_{\mathrm{MGH}}`$ with gate $`\exp(-4\,\mathrm{sg}(\mathcal{L}_{\mathrm{CE}}^{(k)}))`$ waits for class separation before crushing relator curvature without any group oracle; `diverse_init` covers both reflection and higher-rank spinor basins.
- **Zero-Oracle `0-ULP` Crystallization:** Quotient-BFS in $PU(b)$ ($\tau_{\mathrm{fid}}=0.80$) + cocycle-aligned Peter–Weyl averaging discovers exact $|G|=120$ ($S_5$) and $|G|=720$ ($S_6$) and compiles into `blelloch_cayley_int64_scan` with exact `0.00e+00` (`0-ULP`) drift at $T=100{,}000$.

### Diagnostic: Coxeter Poincaré Ball Coverage Ceiling (Proposition 2)
On the $4$-generator Coxeter presentation of $S_5$, $`W_{S_5}(q) = \prod_{k=1}^4 (1+\dots+q^k)`$ gives exact ball sizes $|B_4|=49$ ($40.83\%$), $|B_6|=91$ ($75.83\%$), $|B_8|=115$ ($95.83\%$), and $|B_L|=120$ ($100.00\%$) iff $L \ge 10$, with exact $T=64$ Markov in-ball ceilings $52.76\%, 82.62\%, 97.22\%, 100.00\%$. Shortest braid relators $`(s_i s_{i+1})^3 = e`$ have length $6$, so no architecture can extrapolate from $L_{\mathrm{train}} < 6$ without unseen-class extrapolation.

### Step 5: Exact $O(1)$ Non-Abelian Premise Surgery (`NA-RATTI`, Theorem 3), Resets, LLM Sidecar, and Unclamped Stacks
*Why deleting an old step breaks commutative trackers:* Step $j$ sits between prefix $P_{j-1}$ and suffix $P_{T:j+1}$; in a non-Abelian group, $`U_j^\dagger`$ must be parallel-transported across the suffix by conjugation.  
*Guarantee:* For left-action holonomy $`P_T = U_T\cdots U_1`$ and prefix $`P_j = U_j\cdots U_1`$, excising step $j$ obeys $`P_T^{\mathrm{exc}(j)} = (P_T P_j^\dagger)(U_j^\dagger P_j) = \mathrm{Ad}_{P_{T:j+1}}(U_j^\dagger) P_T`$ in $O(1)$ matmuls ($O(k\log M)$ for $k$ dynamic edits via `UnitarySegmentTree`), whereas Abelian `RATTI` is capped at $1/|A_5| = 1.67\%$. For irreversible scope resets, **Adjoint SR-PHA** pairs exact-zero ReLU resets with $PU(b)$-invariant adjoint frame transport. Over frozen `Qwen/Qwen2.5-0.5B` layers 23–24, `SparsemaxLieLLMSidecar` uses Martins–Astudillo `sparsemax` (Martins & Astudillo, 2016) for exact-zero filler bypass ($`U_t = I_4`$). For non-group stacks (Dyck-2), **Lyap-Scan** certifies $`h_t^\top P h_t \le 1`$ under a learned SPD metric $P = C^\top C$ with zero clamping.

### Component-to-Code Mapping

| Conceptual Step | Module & Symbol | Exact Invariant / Property | Complexity |
|---|---|---|---|
| Padé $[3/3]$ unitary map | `unitary_scan.py`: `pade33_unitary`, `pade33_so` | $\sigma_{\min}(D) \ge 1$, covers $-1$, $U \in U(b)/SO(b)$ | $O(b^3)$ / token |
| Chunked Halley–Polar scan | `scan.py`: `chunked_unitary_scan`, `halley_polar` | Cubic $\delta' = \delta^3/(4+6\delta+3\delta^2)$, drift $<10^{-4}$ | $O(Tb^3)$, depth $O(\log C)$ |
| $PU(b)$ Born-Fidelity & $\mathcal{L}_{\mathrm{MGH}}$ | `unitary_scan.py`: `CPQCHSpinorSSM`, `projective_mgh_loss` | $\ell(e^{i\phi}P)=\ell(P)$, $\pm I_b$ invariant | $O(KCb^2)$ readout |
| Centerless real companion | `unitary_scan.py`: `SpinorSO5HolonomySSM` | $`Z(SO(5))=\{I_5\}`$, linear readout | $O(Tb^3)$, $`b \in \{5,6\}`$ |
| Crystallization & `0-ULP` scan | `unitary_scan.py`/`scan.py`: `crystallize_generators`, `blelloch_cayley_int64_scan` | Exact Cayley bijection, `0.00` drift | $O(T\vert G\vert )$, depth $O(\log C)$ |
| `NA-RATTI` & LLM sidecar | `sr_pha.py`: `NARATTISurgery`, `UnitarySegmentTree`, `SparsemaxLieLLMSidecar` | Exact excision, `0.0` neutral trigger mass | $O(1)$ / $O(\log M)$ edits |
| Semigroup resets & stacks | `sr_pha.py`/`lyapunov_cell.py`: `AdjointSRPHA`, `LyapunovNonAbelianScanLayer` | Adjoint $PU(b)$ KV; $`h_t^\top P h_t \le 1`$ | $O(\log T)$ parallel scan |

---

## 3. Experimental Results

All canonical state-tracking benchmarks (`results/literature_benchmark_results.json`, `git_commit: 83e5982`, NVIDIA GeForce RTX 3060) run across $3$ seeds with matched depth, width-matched parameter budgets, and identical AdamW + plateau-cosine schedules. Extended hard-regime ablations (`results/coxeter_ablation_results.json`, `git_commit: 560a315`, NVIDIA RTX 3060, `666.05s`) run across $3$ seeds. Gauge-invariance controls, sparse $m=8$ supervision, `SR-PHA` KV+RESET, and frozen-LLM `NA-RATTI` verification (`results/kill_test_v5_results.json`, NVIDIA L4) pass $6/6$ gates and all mathematical audits (`verdict = PASS`).

### 3.1 Canonical Non-Solvable State-Tracking Extrapolation ($`A_5, S_5, S_6`$)

![Length extrapolation on A5, S5, and S6](paper/figures/fig1_length_extrapolation.png)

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
| CPQCH-MGH (0-ULP int64) | — | — | — | **100.0 ± 0.0** ($T=100\text{K}$) | — | **100.0 ± 0.0** ($T=4{,}096$) |

Continuous FP32 **CPQCH-MGH** max unitarity drift is `3.16e-05` ($A_5$), `2.47e-05` ($S_5$), and `3.26e-05` ($S_6$). Zero-oracle crystallization discovers exact $|G|=120$ on $3/3$ $S_5$ seeds and $|G|=720$ on $3/3$ $S_6$ seeds. *Takeaway:* Removing dissipation, central phase drift, and secular rounding turns $1024\times$ length extrapolation on $\mathsf{NC}^1$-complete groups into a flat $100.0\%$ plateau using fewer parameters than every baseline.

### 3.2 Coxeter $S_5$ Length-Sweep vs. Exact Poincaré Obstruction

![Coxeter S5 length sweep vs Poincare theory](paper/figures/fig2_coxeter_poincare_obstruction.png)

| $L_{\mathrm{train}}$ | Exact $\vert B_L\vert /120$ | $T=64$ In-Ball | CPQCH-MGH ($T=64$) | CPQCH-MGH ($T=512$) | DeltaProduct $n_h=4$ ($T=64$) | DeltaProduct $n_h=4$ ($T=512$) |
|---:|---:|---:|---:|---:|---:|---:|
| 4 | 49/120 (40.83%) | 52.76% | 51.8 ± 0.0 | 44.9 ± 0.0 | 11.2 ± 0.6 | 2.2 ± 0.1 |
| 6 | 91/120 (75.83%) | 82.62% | 81.4 ± 0.0 | 78.2 ± 0.0 | 24.3 ± 0.7 | 4.0 ± 0.1 |
| 8 | 115/120 (95.83%) | 97.22% | 97.7 ± 0.0 | 96.1 ± 0.0 | 41.3 ± 0.7 | 6.4 ± 0.5 |
| 12 | 120/120 (100.00%) | 100.00% | 100.0 ± 0.0 | 100.0 ± 0.0 | 86.9 ± 4.6 | 14.2 ± 1.0 |
| 16 | 120/120 (100.00%) | 100.00% | 100.0 ± 0.0 | 100.0 ± 0.0 | 97.4 ± 1.9 | 21.1 ± 0.8 |

*Takeaway:* **CPQCH-MGH** is information-limited rather than architecture-limited, tracking the exact combinatorial ceiling $|B_L|/120$ to within one percentage point and jumping to $100.0\%$ once $L_{\mathrm{train}} \ge 10$.

### 3.3 Systematic Component Ablation ($S_5$ & $S_6$)

![Component ablations on S5 and S6](paper/figures/fig3_component_ablations.png)

| Variant | $S_5$ ($T=16{,}384$) | $S_5$ Max Drift | $S_6$ ($T=4{,}096$) | $S_6$ Max Drift |
|---|---:|---:|---:|---:|
| Full CPQCH-MGH | 100.0 ± 0.0 | 2.47e-05 | 100.0 ± 0.0 | 3.26e-05 |
| − diverse_init | 100.0 ± 0.0 | 2.89e-05 | 100.0 ± 0.0 | 2.10e-05 |
| − per_head_CE | 100.0 ± 0.0 | 3.08e-05 | 100.0 ± 0.0 | 2.34e-05 |
| − L_MGH | 100.0 ± 0.0 | 2.33e-05 | 100.0 ± 0.0 | 1.69e-05 |
| − Halley_polar (no retraction) | 100.0 ± 0.0 | **3.81e-03** | 100.0 ± 0.0 | **1.39e-03** |

Removing `Halley_polar` blows up FP32 drift by **154×** on $S_5$ and **43×** on $S_6$, while removing `per_head_CE` leaves final loop-closure loss $\mathcal{L}_{\mathrm{MGH}}$ $>100\times$ larger. Extending the exact same 3-seed single-factor ablation (`results/coxeter_ablation_results.json`, `666.05s`) to harder Coxeter $S_5$ ($L=16$, $T=4{,}096$) and long-horizon $S_6$ ($T=16{,}384$) cleanly separates all four components:

#### Table 3b: Extended Coxeter $S_5$ ($L=16$) & Long-$S_6$ ($T=16{,}384$) Single-Factor Ablation

| Variant | Coxeter $S_5$ ($T=4{,}096$) | Coxeter Drift | Coxeter $\mathcal{L}_{\mathrm{MGH}}$ | $S_6$ ($T=16{,}384$) | $S_6$ Drift | $S_6$ $\mathcal{L}_{\mathrm{MGH}}$ |
|---|---:|---:|---:|---:|---:|---:|
| Full CPQCH-MGH | **100.0 ± 0.0** | 2.74e-05 | 0.0050 | **100.0 ± 0.0** | 2.22e-05 | 0.0010 |
| − diverse_init | 100.0 ± 0.0 | 2.98e-05 | 0.0064 | **66.7 ± 47.0** | 2.01e-05 | 0.0040 |
| − per_head_CE | 100.0 ± 0.0 | 2.67e-05 | **0.1790** | 100.0 ± 0.0 | 2.70e-05 | **0.2955** |
| − L_MGH | **66.7 ± 33.3** | 3.28e-05 | — | **70.5 ± 23.0** | 3.31e-05 | — |
| − Halley_polar (no retraction) | 100.0 ± 0.0 | **1.55e-03** | 0.0050 | 100.0 ± 0.0 | **6.06e-03** | 0.0010 |

- **`− L_MGH`:** collapses on every seed at the longest horizons (`66.7 ± 33.3%` on Coxeter $S_5$ $T=4{,}096$ despite `100.0%` at $T=64$; `70.5 ± 23.0%` on $S_6$ $T=16{,}384$ despite `100.0%` through $T=4{,}096$).
- **`− diverse_init`:** collapses $S_6$ ($T=16{,}384$) to `66.7 ± 47.0%` (seed 1 fails `36.1% -> 0.2%`, crystallization drops `100.0% -> 66.7%`, closed heads `2.67 -> 1.00`).
- **`− per_head_CE`:** inflates final $\mathcal{L}_{\mathrm{MGH}}$ by **35.7×** (Coxeter) and **292.3×** ($S_6$), cutting closed heads (`2.33 -> 1.67` and `2.67 -> 1.67`).
- **`− Halley_polar`:** blows up FP32 drift by **56.7×** (Coxeter `1.55e-03`) and **273×** ($S_6$ `6.06e-03`).

### 3.4 Formal Language Sanity Suite (Parity, Mod-5, Dyck-2)

![Formal language sanity suite](paper/figures/fig4_formal_languages.png)

| Model | Parity ($T=512$) | Mod-5 ($T=512$) | Dyck-2 (OOD $d=5$) |
|---|---:|---:|---:|
| **CPQCH-MGH (Ours)** | **100.0 ± 0.0** | **100.0 ± 0.0** | — |
| **Spinor-SO(5) (Ours)** | **100.0 ± 0.0** | **100.0 ± 0.0** | — |
| **Lyap-Scan (Ours)** | — | — | 97.4 ± 0.4 |
| DeltaProduct ($n_h=8$) | 53.8 ± 1.6 | 31.7 ± 1.3 | 98.0 ± 0.2 |
| DeltaProduct ($n_h=4$) | 54.6 ± 0.2 | 38.5 ± 4.2 | **98.5 ± 0.3** |
| DeltaProduct ($n_h=2$) | 58.5 ± 1.1 | 29.1 ± 9.5 | 98.3 ± 0.7 |
| DeltaProduct ($n_h=1$) | 58.9 ± 5.2 | 21.2 ± 0.4 | 97.7 ± 0.8 |
| Gated DeltaNet | 50.9 ± 0.8 | 20.1 ± 0.2 | 97.1 ± 0.5 |
| Mamba Diag SSM | 53.4 ± 2.0 | 21.4 ± 0.1 | 96.2 ± 0.6 |
| Causal Transformer | 51.2 ± 0.1 | 20.8 ± 0.6 | 94.0 ± 0.5 |

### 3.5 Gauge-Invariance Controls, Sparse Supervision, Semigroup Resets, and Frozen-LLM Premise Surgery

| Verification Suite | Model / Condition | Primary Metric | Secondary / Audit |
|---|---|---|---|
| Gauge Obstruction Control ($S_5$) | `Spinor-U(4)` (linear readout) | 43.6 ± 0.6% ($T=16\text{K}$) | Parity 72.7%, drift `5.30e-03` |
| Gauge Obstruction Control ($S_5$) | **CPQCH-MGH** ($PU(4)$ Born) | **100.0 ± 0.0%** ($T=16\text{K}$) | Parity 100.0%, drift `2.89e-05` |
| Sparse Supervision ($S_5$, $m=8$) | **Spinor-SO(5)** (critical $\beta$) | **100.0 ± 0.0%** | Parity 100.0 ± 0.0% |
| Sparse Supervision ($S_5$, $m=8$) | **CPQCH-MGH** (critical $\beta$) | 36.2 ± 45.1% | Parity 72.6 ± 20.9% |
| Sparse Supervision ($S_5$, $m=8$) | Sub-critical Cayley | 1.1 ± 0.1% | Parity 70.8 ± 21.2% |
| Sparse Supervision ($S_5$, $m=8$) | Haar Barren Cayley | 0.8 ± 0.3% | Parity 51.3 ± 3.1% |
| Sparse Supervision ($S_5$, $m=8$) | Abelian $O(1)$ SSM | 1.7 ± 0.3% | Parity 100.0 ± 0.0% |
| `SR-PHA` KV + 80% Filler + `RESET` | `SRPHASeqModel` (2 seeds) | **100.0 ± 0.0%** ($T=16\text{K}$) | 100.0% ($T=1\text{K}, 4\text{K}$) |
| Frozen `Qwen/Qwen2.5-0.5B` Sidecar | Held-out Narratives ($T=16\text{--}256$) | **100.0%** state & clause | 100.0% exact-zero filler |
| Frozen `Qwen/Qwen2.5-0.5B` Sidecar | Learned `NA-RATTI` Surgery ($T=64$) | **100.0%** (16/16 cases) | Abelian `RATTI`: 0.0% |
| Frozen `Qwen/Qwen2.5-0.5B` Sidecar | Neutral Prose Trigger (12 passages) | **0.0** max trigger mass | 0/12 triggered, 0.0 $\Delta P$ |
| Algebraic Audit (exact gens, $T=10\text{K}$) | `NA-RATTI` $O(1)$ ($j=419, n=32$) | 100.0% (`0.1033 ms`) | Drift `3.47e-06` (Abelian 0.0%) |

---

## 4. Limitations & Scope

1. **Invertible Groups vs. Non-Group Semigroups/Stacks:** Pure unitary scans track invertible group actions; irreversible resets and stacks require `AdjointSRPHA` or `Lyap-Scan` (`97.4 ± 0.4%` vs. `DeltaProduct n_h=4` `98.5 ± 0.3%` on Dyck-2 OOD $d=5$).
2. **Complementary Optimization Geometry:** Under sparse $m=8$ supervision (`kill_test_v5_results.json`), `Spinor-SO(5)` hits `100.0 ± 0.0%` while `CPQCH-MGH` exhibits a quadratic Born saddle (`36.2 ± 45.1%`); conversely on Coxeter $S_5$ ($L=16$) in the same suite, `CPQCH-MGH` hits `100.0 ± 0.0%` while `Spinor-SO(5)` hits `42.6 ± 11.9%`.
3. **Scaling Prototype Banks:** Explicit $|G|$-class Born prototypes and `int64` Cayley compilation scale linearly in $|G|$ ($120$ for $S_5$, $720$ for $S_6$); astronomical groups require factored equivariant readouts such as `SR-PHA`'s $`O(n_{\mathrm{boxes}} b^2)`$ box probes.
4. **Scope of Frozen-LLM Evaluation:** The `Qwen/Qwen2.5-0.5B` sidecar is read-only and tested on controlled, strictly lexically disjoint 5-entity swap templates and 12 held-out neutral passages; end-to-end joint pretraining in billion-parameter LLMs remains future work.
5. **Multi-Head Redundancy Under `-per_head_CE`:** Extended Coxeter $S_5$ ($L=16$) and $S_6$ ($T=16{,}384$) ablations cleanly separate all four components (`-L_MGH` `66.7%`/`70.5%`, `-diverse_init` `66.7%` on $S_6$, `-Halley_polar` `56.7×`/`273×` drift), while `-per_head_CE` retains `100.0%` ensemble accuracy via surviving heads despite `35.7×`/`292.3×` worse $\mathcal{L}_{\mathrm{MGH}}$ and fewer crystallized heads (`1.67` vs. `2.33–2.67`).
