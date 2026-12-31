# Breaking the Factorial Readout Barrier and Unifying Projective Holonomy Scans for Combinatorial State Tracking

**Thiago Maceno Rocha Goulart** · [GitHub](https://github.com/Tuafo/lyapunov-spectral-ssm) · ORCID [0009-0003-1050-2012](https://orcid.org/0009-0003-1050-2012) · December 2026  
**Zenodo Preprint (v1.0.0):** [https://doi.org/10.5281/zenodo.25838101](https://doi.org/10.5281/zenodo.25838101) · **Concept DOI (all versions):** [`10.5281/zenodo.25838100`](https://doi.org/10.5281/zenodo.25838100)  
**Companion Paper 1 (Zenodo v1.0.0):** [https://doi.org/10.5281/zenodo.25805881](https://doi.org/10.5281/zenodo.25805881)

> **Readable Markdown Mirror of [`paper2/main.tex`](paper2/main.tex)** (Bibliography: [`paper2/references.bib`](paper2/references.bib)). Every reported number is programmatically verified against [`results/paper2_breakthrough_results.json`](results/paper2_breakthrough_results.json) and [`results/paper2_program_and_s20_results.json`](results/paper2_program_and_s20_results.json) by [`scripts/verify_paper2_numbers.py`](scripts/verify_paper2_numbers.py). Strictly zero `.clamp()` / `.clip()` calls across all Python modules.

---

## Abstract

Gauge-free projective holonomy scans (**CPQCH-MGH** and its centerless real companion **Spinor-SO(5)**; Goulart, 2026, Zenodo `10.5281/zenodo.25805881`) achieved $100.0\%$ zero-shot length extrapolation on $\mathsf{NC}^1$-complete non-solvable group word problems up to $S_6$ ($720$ states) without hidden-state clamping. Yet two fundamental barriers blocked scaling and deployment: (i) monolithic Born-Fidelity class prototype banks scale as $O(K n! (n-1)^2)$—requiring $2.81 \times 10^{13}\text{ GB}$ of FP32 memory at $S_{20}$ ($2.43 \times 10^{18}$ states)—while global state-collision loop closure goes silent at $1/n!$ collision frequency; and (ii) **CPQCH-MGH** and **Spinor-SO(5)** exhibited complementary failures across sparse stride-$m=8$ supervision ($36.2\%$ vs. $100.0\%$) and high-diameter Coxeter $S_5$ ($100.0\%$ vs. $42.6\%$).

We resolve both barriers step by step inside a strictly unclamped parallel-scan framework. First, we replace $O(n!)$ prototype banks with $n$ learned orthonormal object-slot probes (**FactoredSlotHolonomySSM**) whose exact Hermitian adjoint transport yields unistochastic Born transition matrices in $O(Kn^2)$ readout memory ($2.20 \times 10^{18}\times$ compression at $S_{20}$), strictly invariant under the full wreath-product gauge group $U(1) \wr S_n$, paired with $O(1/n)$-collision slot-factored projective loop closure and an exact binary `sparsemax` semigroup reset extension (**FactoredSRPHA**) for realistic multi-variable register execution. Second, we introduce **UnifiedCPQCHSSM**, combining multi-scale spectral-diverse initialization with per-head cross-entropy-gated Linear-to-Born homotopy continuation ($\gamma_k(t) \to 1$) that breaks the quadratic Born saddle during sparse training while preserving exact $PU(4)$ invariance at inference, and prove a $\mathbb{Z}_2$ even-stride parity-twist obstruction in $SO(5)$ that explains why projective unitary geometry dominates centerless real scans on unsupervised odd steps.

Across 3-seed local CUDA benchmarks, **FactoredSlotHolonomySSM** achieves $100.0 \pm 0.0\%$ exact full-permutation accuracy across $`S_5, S_8, S_{10}`$, and $S_{20}$ ($70.4\text{K}$ params) at $T=4{,}096$ and holds **$100.0 \pm 0.0\%$** on an ultra-long $S_{20}$ stress test of $32$ trajectories × $T=16{,}384$ ($1{,}572{,}864$ step predictions across $3$ seeds, max drift `3.46e-05`), while matched `DeltaProduct` ($n_h=4$) and `Gated DeltaNet` collapse to $0.02\%$. On realistic $`n \in \{12, 20\}`$ multi-register pointer programs executing `SWAP`, `ROTATE_WINDOW`, 4×`NOOP`, and irreversible `RESET_SCOPE` ($`T_{\mathrm{train}}=48 \to T_{\mathrm{eval}}=4{,}096`$), **FactoredSRPHA** discovers exact binary $`\{0, 1\}`$ reset gates (`12/12` heads on both $n=12$ and $n=20$) with zero token-role oracle and achieves **$100.0 \pm 0.0\%$** exact full-register-file accuracy across scoped and persistent $4{,}096$-step programs, whereas matched `DeltaProduct` ($\le 1.9\%$ / $0.06\%$), `Gated DeltaNet` ($\le 1.7\%$ / $0.05\%$), and `Causal Transformer` ($\le 0.70\%$ / $0.05\%$) collapse. Finally, a single **UnifiedCPQCHSSM** achieves $100.0 \pm 0.0\%$ simultaneously on sparse $m=8$ (including all unsupervised odd steps at $T=4{,}096$, vs. $66.7 \pm 23.6\%$ for **UnifiedSpinorSO5SSM** and $0.8\%$ without homotopy) and Coxeter $S_5$ ($L=16$, $T=4{,}096$ and braid relators).

---

## 1. Introduction: From 720 States to $2.43 \times 10^{18}$ States

Non-solvable finite group word problems ($A_5$ and $S_n$ for $n \ge 5$) are $\mathsf{NC}^1$-complete by Krohn–Rhodes and Barrington's theorems, placing them outside the $\mathsf{TC}^0$ ceiling of constant-depth Transformers and diagonal State-Space Models. Even multi-Householder delta-rule recurrences (`DeltaProduct`, `Gated DeltaNet`) decay toward chance at ultra-long horizons due to dissipative decay and finite Cartan–Dieudonné reflection rank.

Paper 1 (Goulart, 2026; Zenodo [`10.5281/zenodo.25805881`](https://doi.org/10.5281/zenodo.25805881)) solved exact non-solvable tracking up to $S_6$ ($720$ states) via gauge-free projective holonomy scans (**CPQCH-MGH** and **Spinor-SO(5)**), yet left open three structural challenges:
1. **The $O(n!)$ Readout & Loop-Closure Wall:** Monolithic class prototypes require $2.81 \times 10^{13}\text{ GB}$ FP32 memory at $S_{20}$, and global state collisions occur at probability $1/20! \approx 4.1 \times 10^{-19}$.
2. **The Sparse-vs.-Coxeter Split:** Paper 1's **CPQCH-MGH** stalled at $36.2 \pm 45.1\%$ on sparse $m=8$ supervision while **Spinor-SO(5)** stalled at $42.6 \pm 11.9\%$ on Coxeter $S_5$ ($L=16$).
3. **Realistic Imperative Program Execution:** Real multi-register bytecode mixes invertible swaps/rotations with multiple `NOOP` control-flow opcodes and irreversible `RESET_SCOPE` frame resets—with no token-role oracle.

---

## 2. Architecture and Theoretical Guarantees

```text
Discrete Token Stream x_1, ..., x_T (S_5..S_20 / Multi-Register Bytecode / Sparse m=8 & Coxeter S_5)
   │
   ▼
Stage 1: Pole-Free Unitary Transitions & Optional Binary Sparsemax Reset Gate
   │    U_{v,k} = H_polar(Pade33(H_{v,k})) in U(b);  r_{v,k} = sparsemax([0, z_{v,k}])_1 in {0} U (0,1) U {1}
   ▼
Stage 2: O(log T) Associative Holonomy Scan + Cubic Halley-Polar Chunk Carry (C = 128)
   │    Unitary P_{t,k} = U_{t,k} P_{t-1,k}  or  Semigroup P_{t,k} = (1 - r_{t,k}) U_{t,k} P_{t-1,k} + r_{t,k} I_b
   ▼
Stage 3A (Combinatorial Scaling): Factored Object-Slot Probes (O(K n^2) Readout)
   │    Learned orthonormal frame B_k in U(n) -> W_{t,k} = B_k^H P_{t,k} B_k,  M_{t,k}(i -> j) = |(W_{t,k})_{j,i}|^2
   │    Full U(1) wr S_n gauge invariance + unistochastic Birkhoff geometry + O(1/n) stabilizer L_MGH
   ▼
Stage 3B (Unified Group Scans): CE-Gated Linear-to-Born Homotopy (UnifiedCPQCHSSM)
        Multi-scale init + gamma_k(t) = exp(-1.5 * sg(CE_k^ema)) -> 1.0 (pure PU(4) at eval, kills Z_2 twists)
```

### 2.1 Wreath-Product $U(1) \wr S_n$ Born Gauge Invariance & Exact Adjoint Equivalence (Theorem 1)
Each head $k$ learns an unconstrained unitary probe frame $`B_k = [u_{k,0},\dots,u_{k,n-1}] \in U(n)`$ via pole-free Padé $[3/3]$ + Halley–Polar retraction (zero basis oracle). Transporting rank-1 Hermitian slot projectors $`Q_{k,i} = u_{k,i} u_{k,i}^\dagger`$ yields $`W_{t,k} = B_k^\dagger P_{t,k} B_k`$ and Born probabilities $`M_{t,k}(i \to j) = |(W_{t,k})_{j,i}|^2`$:
- **Exact Adjoint Equivalence:** $`\mathrm{Tr}(Q_{k,j}^\dagger P_{t,k} Q_{k,i} P_{t,k}^\dagger) = |(W_{t,k})_{j,i}|^2`$ identically, cutting readout complexity from $O(K n!(n-1)^2)$ to $O(Kn^2)$ ($2.20 \times 10^{18}\times$ compression at $S_{20}$).
- **Full Wreath-Product Gauge Invariance:** For arbitrary per-step left/right diagonal phase tori $`D_L, D_R \in U(1)^n`$, $`P_{t,k} \mapsto (B_k D_L B_k^\dagger) P_{t,k} (B_k D_R B_k^\dagger)`$ leaves all slot probabilities strictly unchanged—strictly generalizing $PU(n)$ to $`U(1) \wr S_n = U(1)^n \rtimes S_n`$.
- **Unistochastic Birkhoff Polytope & Monomial Extremality:** Every $M_{t,k}$ is doubly stochastic ($`\sum_j M_{t,k}(i\to j) = \sum_i M_{t,k}(i\to j) = 1`$), and the purity residual $`1 - \sum_j M_{t,k}(i\to j)^2`$ vanishes iff $`W_{t,k} \in U(1) \wr S_n`$ is an exact monomial permutation matrix.

### 2.2 Slot-Factored Projective Loop Closure at $O(1/n)$ Collision Rate (Proposition 1)
Sorting $N$ batch timesteps independently per slot $i$ in $O(n N \log N)$ time guarantees at least $N - n$ single-slot stabilizer collisions $`\pi_a(i) = \pi_b(i)`$ per slot on every minibatch (probability $1/n$ vs. $1/n!$). Combining CE-gated target-slot Born closure, single-slot stabilizer loop closure $`1 - |w_{a,k,i}^\dagger w_{b,k,i}|^2`$, and monomial purity closure vanishes iff every head realizes the exact monomial representation of $\pi_t$.

### 2.3 Exact Binary Sparsemax Semigroup Resets (`FactoredSRPHA`, Proposition 2)
For realistic register programs containing irreversible `RESET_SCOPE` instructions, replacing sigmoid with 2-class Martins–Astudillo `sparsemax` gives $`r(z) = 0`$ for $z \le -1$, $`r(z) = (1+z)/2`$ for $`z \in (-1, 1)`$, and $`r(z) = 1`$ for $z \ge 1$ with zero clamping. Initialized at $z = -0.95$ ($r = 0.025$, zero token-role oracle), gradient descent latches `RESET_SCOPE` to exact $1.0$ and all other opcodes to exact $0.0$. At every `RESET_SCOPE`, $`P_{t,k} = I_n`$ automatically yields $`W_{t,k} = B_k^\dagger I_n B_k = I_n`$ for *any* learned orthonormal frame $B_k \in U(n)$, restoring canonical bindings with zero basis oracle while keeping every state on $U(n)$ for Halley–Polar chunk retraction.

### 2.4 CE-Gated Linear-to-Born Homotopy (`UnifiedCPQCHSSM`) & $\mathbb{Z}_2$ Parity-Twist Obstruction (Theorems 2 & 3)
At high-entropy initialization ($z_{c,k} \approx 0$), pure Born fidelity has zero Wirtinger gradient, trapping sparse-$m=8$ training. Blending $`(1-\gamma_k)\frac{\mathrm{Re}\, z_{c,k}}{b} + \gamma_k \frac{|z_{c,k}|^2}{b^2}`$ via per-head $`\gamma_k = \exp(-1.5\,\mathrm{sg}(\mathrm{CE}_k^{\mathrm{ema}}))`$ provides a strictly non-vanishing gradient at step 1 and anneals smoothly toward $1.0$ (enforced strictly $\gamma_k \equiv 1$ at eval for exact $PU(4)$ invariance). Meanwhile, upgrading centerless real $SO(5)$ cures Paper 1's Coxeter failure ($42.6\% \to 100.0\%$) yet uncovers the $\mathbb{Z}_2$ even-stride parity twist $`J = (-I_4) \oplus (+1) \in SO(5)`$: twisting $\tilde{\rho}(g) = J\rho(g)$ leaves every even step identical ($`\tilde{P}_{2k} = P_{2k}`$) while negating odd steps ($`\tilde{P}_{2k+1} = J P_{2k+1}`$), capping twisted seeds at exact $50.0\%$ on all steps—whereas $PU(4)$ Born fidelity annihilates $`-I_4 = e^{i\pi} I_4`$ algebraically ($100.0\%$ across all steps).

---

## 3. Experimental Results

All live CUDA runs execute on a single NVIDIA GeForce RTX 3060 (12 GB, PyTorch 2.12.1+cu132, 3 seeds `{0, 1, 2}`) and are programmatically audited against `results/paper2_breakthrough_results.json` and `results/paper2_program_and_s20_results.json`.

### 3.1 Analytical Readout Memory Compression ($`S_5 \to S_{20}`$)

| Group | States ($n!$) | Mono. Readout | Mono. FP32 (GB) | Fact. Readout | Fact. Total | Compression |
|---|---:|---:|---:|---:|---:|---:|
| $S_5$ | 1.200e+02 | 1.536e+04 | 6.144e-05 | 200 | 1,405 | 7.680e+01 |
| $S_8$ | 4.032e+04 | 1.581e+07 | 6.322e-02 | 512 | 5,125 | 3.087e+04 |
| $S_{10}$ | 3.629e+06 | 2.351e+09 | 9.406e+00 | 800 | 9,605 | 2.939e+06 |
| $S_{20}$ | 2.433e+18 | 7.026e+21 | 2.810e+13 | 3,200 | 70,405 | 2.196e+18 |

### 3.2 Scaling Non-Abelian Extrapolation to $S_{20}$ ($T=4{,}096$ & $T=16{,}384$ Stress Test)

![Factorial scaling and S20 extrapolation](paper2/figures/fig1_factorial_scaling_s20.png)

| Group | Model | Params | ID Exact (%) | Long Slot (%) | Long Exact (%) | Bijection (%) | Max Drift |
|---|---|---:|---:|---:|---:|---:|---:|
| $S_5$ | **FactoredSlotHolonomy** | 1.4K | 100.0 ± 0.0 | 100.0 ± 0.0 | **100.0 ± 0.0** | 100.0 ± 0.0 | 2.61e-05 |
| $S_8$ | **FactoredSlotHolonomy** | 5.1K | 100.0 ± 0.0 | 100.0 ± 0.0 | **100.0 ± 0.0** | 100.0 ± 0.0 | 2.46e-05 |
| $S_{10}$ | **FactoredSlotHolonomy** | 9.6K | 100.0 ± 0.0 | 100.0 ± 0.0 | **100.0 ± 0.0** | 100.0 ± 0.0 | 2.32e-05 |
| $S_{10}$ | DeltaProduct ($n_h=4$) | 37.9K | 6.6 ± 0.4 | 10.0 ± 0.1 | 0.05 ± 0.00 | 0.21 ± 0.11 | — |
| $S_{10}$ | Gated DeltaNet | 28.7K | 4.5 ± 0.2 | 10.0 ± 0.2 | 0.04 ± 0.00 | 0.20 ± 0.09 | — |
| $S_{20}$ | **FactoredSlotHolonomy** | 70.4K | 100.0 ± 0.0 | 100.0 ± 0.0 | **100.0 ± 0.0** | 100.0 ± 0.0 | 3.21e-05 |
| $S_{20}$ | DeltaProduct ($n_h=4$) | 70.7K | 2.1 ± 0.3 | 5.9 ± 0.0 | 0.02 ± 0.00 | 1.4 ± 1.1 | — |
| $S_{20}$ | Gated DeltaNet | 76.8K | 2.2 ± 0.1 | 5.8 ± 0.2 | 0.02 ± 0.00 | 2.8 ± 2.1 | — |
| $S_{20}$ ($T=16\text{K}$, 32×) | **FactoredSlotHolonomy** | 70.4K | — | 100.0 ± 0.0 | **100.0 ± 0.0** | 100.0 ± 0.0 | 3.46e-05 |

### 3.3 Multi-Variable Register and Pointer Program-State Execution ($n=12, 20$)

![Multi-variable register program execution](paper2/figures/fig3_program_state_execution.png)

| Regs | Model | Params | ID Exact | Scoped Slot | Scoped Exact | Scoped Final | Persist. Exact | Max Drift |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| $n=12$ | **FactoredSRPHA (Ours)** | 26.6K | 100.0 ± 0.0 | 100.0 ± 0.0 | **100.0 ± 0.0** | **100.0 ± 0.0** | **100.0 ± 0.0** | 2.25e-05 |
| $n=12$ | FactoredSlot (no reset) | 26.5K | 43.4 ± 0.2 | 12.8 ± 0.2 | 4.2 ± 0.1 | 0.0 ± 0.0 | 4.8 ± 0.2 | 2.27e-05 |
| $n=12$ | DeltaProduct ($n_h=4$) | 39.7K | 21.8 ± 0.5 | 14.9 ± 0.1 | 1.9 ± 0.0 | 0.0 ± 0.0 | 0.06 ± 0.00 | — |
| $n=12$ | Gated DeltaNet | 30.5K | 18.8 ± 0.2 | 14.6 ± 0.2 | 1.7 ± 0.0 | 0.0 ± 0.0 | 0.05 ± 0.00 | — |
| $n=12$ | Causal Transformer | 54.4K | 21.7 ± 0.2 | 11.5 ± 0.2 | 0.70 ± 0.04 | 0.0 ± 0.0 | 0.05 ± 0.00 | — |
| $n=20$ | **FactoredSRPHA (Ours)** | 99.3K | 100.0 ± 0.0 | 100.0 ± 0.0 | **100.0 ± 0.0** | **100.0 ± 0.0** | **100.0 ± 0.0** | 3.08e-05 |
| $n=20$ | FactoredSlot (no reset) | 99.2K | 43.5 ± 0.0 | 9.0 ± 0.2 | 2.9 ± 0.1 | 0.0 ± 0.0 | 3.0 ± 0.1 | 3.57e-05 |
| $n=20$ | DeltaProduct ($n_h=4$) | 129.1K | 17.4 ± 0.4 | 16.5 ± 0.1 | 1.9 ± 0.0 | 4.2 ± 5.9 | 0.05 ± 0.00 | — |
| $n=20$ | Gated DeltaNet | 101.0K | 13.1 ± 0.5 | 16.2 ± 0.0 | 1.5 ± 0.0 | 0.0 ± 0.0 | 0.03 ± 0.00 | — |
| $n=20$ | Causal Transformer | 110.2K | 12.7 ± 0.4 | 9.4 ± 0.1 | 0.70 ± 0.07 | 0.0 ± 0.0 | 0.03 ± 0.00 | — |

### 3.4 Unifying Sparse $m=8$ Supervision and Coxeter $S_5$ ($L=16$)

![Unified homotopy and parity-twist ablation](paper2/figures/fig2_unified_homotopy_ablation.png)

| Regime | Model | Params | T64 (%) | T4096_m8 / T4096 (%) | T4096_all / Braid (%) | Max Drift |
|---|---|---:|---:|---:|---:|---:|
| Sparse $m=8$ | Paper-1 CPQCH-MGH | — | 36.2 ± 45.1 | — | — | — |
| Sparse $m=8$ | Paper-1 Spinor-SO(5) | — | 100.0 ± 0.0 | — | — | — |
| Sparse $m=8$ | UnifiedCPQCH (no homotopy abl.) | 32.3K | 1.7 ± 1.1 | 0.8 ± 0.1 | 0.8 ± 0.0 | 3.08e-05 |
| Sparse $m=8$ | UnifiedSpinorSO5 (Ours) | 25.2K | 100.0 ± 0.0 | 100.0 ± 0.0 | 66.7 ± 23.6 | 2.38e-05 |
| Sparse $m=8$ | **UnifiedCPQCH (Homotopy, Ours)** | 32.3K | **100.0 ± 0.0** | **100.0 ± 0.0** | **100.0 ± 0.0** | 2.81e-05 |
| Coxeter $L=16$ | Paper-1 Spinor-SO(5) | — | 42.6 ± 11.9 | — | — | — |
| Coxeter $L=16$ | Paper-1 CPQCH-MGH | — | 100.0 ± 0.0 | — | — | — |
| Coxeter $L=16$ | **UnifiedSpinorSO5 (Ours)** | 24.8K | 100.0 ± 0.0 | 100.0 ± 0.0 | 100.0 ± 0.0 | 3.26e-05 |
| Coxeter $L=16$ | **UnifiedCPQCH (Homotopy, Ours)** | 31.8K | **100.0 ± 0.0** | **100.0 ± 0.0** | **100.0 ± 0.0** | 3.42e-05 |

### 3.5 Controlled $S_{20}$ FP32 Unitarity Drift Sweep ($T=64 \dots 16{,}384$) & Homotopy Dynamics

![Drift sweep and homotopy trajectory](paper2/figures/fig4_drift_and_homotopy_trajectory.png)

| Horizon $T$ | Retracted Mean Drift | Retracted Max Drift | Unretracted Mean Drift | Unretracted Max Drift | Retracted Exact Acc (%) |
|---:|---:|---:|---:|---:|---:|
| 64 | 1.66e-05 | 1.77e-05 | 1.92e-05 | 1.92e-05 | 100.0 ± 0.0 |
| 256 | 2.66e-05 | 2.83e-05 | 4.42e-05 | 4.82e-05 | 100.0 ± 0.0 |
| 1,024 | 2.87e-05 | 3.09e-05 | 1.24e-04 | 1.49e-04 | 100.0 ± 0.0 |
| 4,096 | 2.92e-05 | 3.05e-05 | 4.26e-04 | 5.39e-04 | 100.0 ± 0.0 |
| 8,192 | 2.95e-05 | 3.10e-05 | 8.24e-04 | 1.08e-03 | 100.0 ± 0.0 |
| 16,384 | 2.95e-05 | 3.12e-05 | 1.65e-03 | 2.11e-03 | 100.0 ± 0.0 |

### 3.6 Mathematical Guarantee Audits

| Theorem / Property Audited | Model / Scope | Measured Residual |
|---|---|---:|
| $U(1) \wr S_n$ gauge invariance (Thm. 1(b)) | `FactoredSlotHolonomySSM` ($S_{20}$) | 1.43e-05 |
| Unistochastic row/col sum error (Thm. 1(c)) | `FactoredSlotHolonomySSM` ($S_{20}$) | 1.19e-06 |
| Explicit adjoint transport match (Thm. 1(a)) | `FactoredSlotHolonomySSM` ($S_{10}$) | 3.58e-07 |
| Eval $PU(4)$ gauge invariance & $\mathbb{Z}_2$ $-I_4$ diff | `UnifiedCPQCHSSM` ($\gamma_{\min}=1.0$) | 5.96e-07 / 0.0 |
| Special orthogonality $\vert\det Q - 1\vert$ | `UnifiedSpinorSO5SSM` ($S_5$) | 5.96e-07 |
| `FactoredSRPHA` $U(1) \wr S_n$ invariance ($n=20$) | `FactoredSRPHA` (non-reset segment) | 6.68e-06 |
| `FactoredSRPHA` basis-free identity reset error ($n=20$) | `FactoredSRPHA` (random $B_k$) | 3.58e-07 |
| `FactoredSRPHA` chunked vs. full scan diff ($n=20$) | `FactoredSRPHA` (mixed resets) | 1.91e-06 |

---

## 4. Limitations and Scope

1. **Per-Token Matrix-Multiply Scaling:** Factored slot probes eliminate $O(n!)$ readout memory ($70.4\text{K}$ params at $S_{20}$), while dense $n \times n$ unitary transitions scale as $O(Kn^3)$; scaling to $n \ge 256$ registers motivates structured Butterfly/block-sparse unitary transitions.
2. **Bijective Operations vs. General Overwrites:** `FactoredSRPHA` solves exact bijective register mutations plus global scope resets; arbitrary non-bijective overwrites ($`r_i \leftarrow r_j`$) require pairing factored holonomy with associative KV memories.
3. **Factored `0-ULP` Compilation:** Extracting each generator's $n$-element permutation directly from $`M_{v,k}(i \to j) = |(B_k^\dagger U_{v,k} B_k)_{j,i}|^2`$ offers an $O(Vn)$ route to exact integer compilation at $S_{20}$ without enumerating $20!$ states.
4. **LLM Integration:** Integrating `FactoredSRPHA` layers inside pretrained language models for open-domain code execution remains future work.
