# quat-qft-sim — Quaternion-matrix QFT: correspondence, folding and classical emergence

**四元数矩阵量子场论：对应、折叠与经典涌现**（单机确定性浮点仿真，无外部噪声）

📄 **Report (Chinese):** [`report/report.pdf`](report/report.pdf) · **Phase-II Monograph:** [`report/phase2_report.pdf`](report/phase2_report.pdf) · **Interactive 3D Topological Explorer:** [`results/topo3d_viewer.html`](results/topo3d_viewer.html) · TeX sources in [`report/`](report/)

This repository contains the code, raw data, figures and report for a reproducible numerical
study of one idea: *rewrite standard quantum field theory in quaternion-matrix form
(`M_n(H)`), combine it with Clifford geometric algebra and category-theoretic structure, and ask
whether "symmetry folding" or a "self cross-product" can tame the exponential cost of quantum
simulation while letting classical particle physics emerge.*

Everything runs on one workstation (one consumer GPU) in deterministic fp64/fp32 floating
point. **No external noise is injected.** Pseudo-random numbers are used only for Monte Carlo
sampling and random-gate choice, always with fixed seeds. Every claim is checked against an
independent reference path: complex matrices, closed-form solutions, series expansions,
published tables, or a second code that shares nothing with the quaternion one.

> Companion project: [quat-qec-sim](https://github.com/makai891124-prog/quat-qec-sim) — the
> quaternion state-vector engine (`qsv.py`, `quat_prims.py`) reused here comes from it.

## Follow-up: Fröberg, certified folding and time reuse

📄 **New report (Chinese):** [`report/froberg.pdf`](report/froberg.pdf) ·
[TeX](report/froberg.tex) · [raw data](results/froberg.json) ·
[Lean proofs and audit instructions](formal/README.md)

This extension studies the [four-variable Fröberg formalization](https://github.com/Vlado-V/froberg-four-variables)
at commit `255230722f3e8cb60f96525d80324a3a09ad1d80`. It does **not** infer a universal
polynomial-time QFT algorithm from a Hilbert-series theorem. Four commuting polynomial
variables are not the four noncommuting quaternion basis elements.

- Four exact rational Macaulay-rank examples agree with the positive-prefix formula;
  a repeated-generator control fails the generic prediction.
- Eight independent, locally kernel-checked Lean lemmas certify **conditional**
  composition, powers, symmetry transport, compatible segment boundaries and quotient
  descent. **Separately, the pinned upstream Fröberg Solution was rebuilt successfully
  (3892 jobs)**; actual axiom queries of its main theorem and two corollaries returned
  only `propext`, `Classical.choice`, and `Quot.sound`. See the explicit
  [audit record and limits](formal/upstream_verification.txt).
- Real-valued periodic reuse in a Dicke sector agrees with the quaternion gate engine
  to `7.24e-14` at six spins / 32 periods. Free-fermion covariance reuse agrees with
  independent full-spin evolution to `3.15e-13` in the small checks.
- Repeating a compact period `10^6` times needs 26 matrix products; `10^12` needs 52.
  **Precision is not free:** the latter's fp64 orthogonality residual reaches `6.17e-3`.
  We report the failure rather than renormalizing it away.
- Negative controls cover unstable quotient relations, nonunitary nilpotent
  multiplication, local symmetry breaking, incompatible equal-dimensional segment
  spaces, omitted moving-frame transfers (50% infidelity even with physical H=0),
  and a quartic term leaving the Gaussian closure.

这是“计数 → 闭合 → 分段兼容 → 精度”的可核验通路，不是把任意量子场论或量子优势
实验去量子化。新报告包含跨领域原始文献、版本差异、形式化边界与未解决问题。
原 Q1–Q6 数据及原报告保持不变。

```text
python exp_froberg.py
python make_froberg_figs.py
python -m unittest discover -s tests -v
```

These new experiments are CPU-only and use the existing dependencies. Then, in
`formal`, run `lean -DwarningAsError=true Fold.lean` (Lean 4.36.0); in `report`, run
`tectonic -X compile froberg.tex`.

## Phase-II: Formal Verification, 3D/4D Topological Obstructions, Roofline CUDA & 127-Qubit Utility Dynamics

📄 **Phase-II standalone report (Chinese):** [`report/phase2_report.pdf`](report/phase2_report.pdf) ·
[Unified report §12](report/sec12_phase2.tex) ·
[Interactive 3D HTML viewer](results/topo3d_viewer.html) ·
[Lean 4 quaternion physics proofs](formal/QuatPhysics.lean)

Phase-II resolves the open problems from Volume I, hardens edge cases, formalizes the core
algebraic/topological identities in Lean 4, builds a 3D/4D spatial topological obstruction suite,
and scales local verification to hardware-roofline `n = 30` exact state vectors and `n = 127`
Heavy-Hex Pauli backpropagation:

1. **Lean 4.36.0 Formal Verification (`formal/QuatPhysics.lean`, 0 `sorry`, 0 `native_decide`)**:
   16 kernel-checked theorems in pure Lean core (`import Init`), proving Euler's four-square norm
   multiplicativity, Hamilton associativity, Lie–Poisson `[B, s] = 2(B × s)`, Hopf fibration
   `S^3 -> S^2` norm and right-`U(1)_k` gauge invariance, `(M_2(H), H)` bimodule commutativity,
   all 15 Dirac `Cl(1, 3)` / `I_5^2 = -I` relations, and the **Chiral Weyl `SU(2)_L` Obstruction
   Theorem** (`chirality(X · j) = -chirality(X) · j`: right multiplication by `j, k` swaps chiral
   sectors, requiring spinor column doubling for electroweak `SU(2)_L`).
2. **Q2 FHK Table 8 Resolution & Gauge-Covariant Quaternion APE Smearing (`exp_q2_supplement.py`)**:
   Asymmetric finite-temperature `N_τ × L_s³` (`L_s` up to 24) GPU heatbath+OR shows `N_τ = 3`
   plaquettes converge back toward the zero-`T` value `0.56121` as `L_s -> 24` (`0.56204(25)`),
   consistent with a continuous 3D-Ising deconfinement transition (`Δ<P> ∝ N_τ^-4`). Gauge-covariant
   Quaternion APE smearing (`q / |q|` radial `S^3` projection) suppresses UV Coulomb contamination
   to extract asymptotic string tension `√σ a` matching FHK Table 3, while hybrid Creutz+KP sampling
   eliminates pure KP's `O(a^{3/2})` strong-coupling stall (`>350×` speedup at `β = 0.10`).
3. **Q7: 3D/4D Quaternion Spatial Operators & Topological Obstructions (`exp_q7_topo3d.py`)**:
   - **7A (`π_1(SO(3)) = Z_2` Dirac Belt)**: Concentric 3D shell relaxation locks `2π` and `6π`
     rotations at the `2π² ≈ 19.74` topological barrier while `4π` and `8π` untwist smoothly over
     `S^3` to `E -> 0`.
   - **7B (3D Stereographic Hopf Fibration)**: Pairwise Gauss linking integral of distinct Bloch
     phase fibers gives `|Link| = 1.0000` (`err <= 8.3e-5` vs `0.0` unlinked control) and FHS
     lattice Berry Chern number `c_1 = +1.000000`.
   - **7C (3D Biaxial Nematic `Q_8` Vortex Braiding)**: Reconstructs spinor frames purely from a
     single-valued smooth 3D tensor field `Q(x)` around two disclination rings; orthogonal `π`-rings
     yield Pochhammer commutator holonomy `q_w = -1.000000` (Poénaru–Toulouse topological rung
     obstruction) vs `+1.000000` for coaxial abelian rings.
   - **7D (4D BPST Instanton & Chiral Zero Mode)**: Luscher/Laursen gauge-patched quaternion
     instantons (`Q_top = ±0.858`, pure-gauge control `-3.2e-34`) exhibit exact integer
     Atiyah–Singer spectral index jumps `Δn_- = ∓1` in the `6^4` (`10,368 × 10,368`) Hermitian
     Wilson–Dirac operator `H_W(m_0)`.
4. **Q4 Roofline CUDA Kernel (`qcuda/`) & SIMD `FastTableau` (`exp_q4_accel.py`)**:
   In-place register butterfly `quat_2q_cz_fused` achieves **`28×` speedup** (`521.5 GB/s` = `77.6%`
   of RTX 4070 Ti SUPER's `672 GB/s` peak DRAM bandwidth), pushing single-GPU exact state-vector
   simulation to **`n = 28, 29` (`fp64`, 8 GiB)** and **`n = 30` (`fp32`, `2^30 > 10^9` states,
   8 GiB)**, certified by `n = 28` mirror-circuit inversion (`1 - p(0^28) = 1.55e-15`) and 2D `4×7`
   Porter–Thomas convergence (`2.0011`). Word-packed `uint64` `FastTableau` computes the exact
   `n = 4096` (`0.19 s`) and `n = 8192` (`0.91 s` rank) half-chain stabilizer entropies.
5. **Q8 & Q9: 127-Qubit Heavy-Hex Pauli Propagation & Theoretical Extensions (`exp_q8_utility.py`, `exp_q9_extensions.py`)**:
   - **127-Qubit IBM Eagle Heavy-Hex (`144` edges, girth `12`)**: 256-bit symplectic
     `QuatPauliProp` certified to `5.44e-15` against `QuatSV(20)` and to `1.55e-13` against
     `FastTableau(127)` on 60-layer scrambling Clifford circuits, mapping the 30-layer non-Clifford
     Kicked-Ising phase diagram with explicit Parseval `kept_L2` and `discarded_L2` budgets.
   - **4th-Order Yoshida Lie–Poisson + Quaternionic dTWA**: Cuts `Δt = 0.01` splitting error by
     `3,925×` and reduces post-quench `m_z` and connected `C_zz` errors by `2.7×–5.3×` across
     coordinations `z ∈ {2, 4, 6, 8, 15}`.
   - **`O(n^3)` Schur–Weyl Open Lindblad Solver**: Certified to `4.4e-16` vs exact `4^6` density
     matrix under `J^2`-breaking local dissipation, scaling `n = 48` (`4^48 ≈ 7.9e28 -> 20,825`)
     to `0.83 s`.
   - **Finite Quaternion Subgroup `TC^0 -> NC^1` Transition**: Proves and demonstrates via GPU
     `parallel_quat_scan` that solvable subgroups up to single-qubit Clifford `2O` collapse at
     derived depth `<= 4`, whereas perfect `2I ≅ SL(2, 5)` evaluates 32-input Barrington Boolean
     AND trees cleanly.

---

## Key results / 主要结论

| | Question | Result |
|---|---|---|
| **Q1** | Can QFT objects be written in `M_n(H)`? | Yes, term by term: 15 Clifford algebras, Dirac/Weyl/Maxwell, Lorentz group, lattice Wilson–Dirac, Higgs doublet — residuals ≤ 3.6e-14, all negative controls fail as expected. It is a **faithful encoding**, natural only for pseudoreal representations (SU(2), half-integer spin, T² = −1). QCD colour is complex; many-body tensor products need one shared global complex structure *J*. |
| **Q2** | Does it work for a non-trivial interacting QFT? | 4-D SU(2) Yang–Mills with unit-quaternion links (Kennedy–Pendleton heat bath + overrelaxation, GPU). Plaquette within 0.33 % of strong coupling, ≤ 0.05 % of weak coupling (β ≥ 3.5), ≤ 0.06 % of Fingberg–Heller–Karsch (FHK) Table 8 for β ≥ 2.37; 12⁴/16⁴, hot start and fp32 agree. **Open problem:** three FHK points (β_c for N_τ = 4, 3, 2) lie 0.13 %, 1.3 %, 2.0 % above our zero-T values; an independent complex-matrix Metropolis code reproduces our numbers. The deviation tracks N_τ and is partly explained by finite-temperature lattices (N_τ = 4 matches FHK at +1σ), N_τ = 3 remains unexplained. Reported transparently, no data adjusted. |
| **Q3** | Geometric algebra as a solver | Transverse-field Ising chain via `Cl(2N)` Majorana covariance up to N = 2048 (Hilbert dimension 2²⁰⁴⁸) in 11 s; central charge c = 0.50001, consistent with quaternion state-vector Lanczos (N ≤ 20) and the exact solution. |
| **Q4** | Does "symmetry folding" control exponential growth? | Different restricted structures work: Gaussian covariance and stabilizer tableaux (n = 4096), or dynamics inside a permutation-symmetric sector. Small DLA alone is not a universal simulation criterion; initialization and the chosen observables matter. Adding nearest-neighbour ZZ terms to the tested Gaussian generator set gives DLA dimension 510 at n = 5; the tested quaternion-symmetric set gives 528 vs 1023 — **about a factor of 2 in dimension, still exponential**. The sampled Clifford+T Pauli expansion grows as 2^{αt}, α ≈ 0.45–0.48, not a lower bound on every simulator. Exact random circuits to n = 26 reproduce Page entropy and Porter–Thomas. Volume-law entanglement alone is *not* the hardness criterion. |
| **Q5** | Does a "self cross-product" suppress long-range entanglement? | `ṡ = bs − sb = 2 b × s` is exactly the zero-entanglement mean-field flow. Error ∝ n^−1.03 for all-to-all models (5.6e-5 at n = 4096), but it fails at t ≈ 1 for 1-D chaotic chains. MPS truncation of random circuits follows F ≈ f_χ^{N_gate}. Folded models run 10⁵ steps with no energy drift. Suppressing entanglement costs fidelity to the true dynamics — what survives is precisely the classical limit. |
| **Q6** | Does classical particle physics emerge? | Yes, as a limit, in a fully closed system: Ehrenfest time (∝ ln j chaotic, ∝ j^0.52 regular, up to j = 2048); self-environment decoherence and a quantum-Darwinism plateau I = ln 2; Zitterbewegung of `M_2(H)` Dirac wave packets vanishing as 1/m². |

**Bottom line.** The tested quaternion-matrix dictionaries are faithful encodings, not a new
theory or a proof of equivalence for every QFT. **There is no single tensor-to-direct-sum
functor established here.** Gaussian and stabilizer simulation use compact update rules;
Dicke simulation restricts to an invariant symmetric sector; mean field is generally an
approximation. Each method requires appropriate initial states, dynamics and efficiently
readable observables. These are examples, not an exhaustive classification of efficient
simulation. The random circuits studied here do not preserve those exact restrictions;
their full-state simulation costs ∝ 2ⁿ. This is compatible with quantum-advantage experiments,
not a lower bound against all classical algorithms.

**结论（中文）**：已检验的四元数字典是忠实编码，不是新理论，也没有证明所有 QFT 的普遍等价。本报告**没有建立把张量积统一变成直和的函子**。Gaussian/稳定子使用紧凑更新，Dicke 使用不变对称扇区，平均场通常是近似；必须分别说明初态、门集与读出条件。这些是已验证实例，不是高效模拟方法的穷尽分类。“自交叉乘积”平均场压住纠缠的代价是偏离真实动力学。所测随机线路的完整态矢法仍有指数代价，与量子优越性实验相容，但不构成所有经典算法的下界。FHK 表 8 三点偏差仍作为开放问题保留。

### Correction: Dicke composition / 更正：Dicke 复合规则

For `K_n = Sym^n(C²)`, combining two separately symmetric blocks gives `K_n ⊗ K_m`,
of dimension `(n+1)(m+1)`. Clebsch–Gordan decomposition gives
`K_n ⊗ K_m ≅ K_(n+m) ⊕ K_(n+m-2) ⊕ ... ⊕ K_|n-m|`.
The globally symmetric sector `K_(n+m)` has dimension `n+m+1`, **not**
`dim(K_n ⊕ K_m) = n+m+2`. Selecting the highest-spin sector is a projection, not an
invertible tensor-to-direct-sum rule. For two spins it discards the singlet, and `|01⟩`
has projection probability 1/2. A local Z on `|D₂¹⟩` leaves the symmetric sector completely.

归一化 Dicke 分块嵌入的系数为
`sqrt(C(n,a) C(m,b) / C(n+m,a+b))`。它满足 `V†V = I`，但 `VV†` 只是投影。
Q5/Q6 的集体动力学保持全对称扇区，且初态位于其中，所以原有降维实验仍有效；
任意初态或局部门不满足这一保证。原版 §10、摘要与 README 的“统一指数函子”
结论已撤回。更正不改变 Q2–Q6 原始数据。

Reproduce the new checks with `python exp_q1_dict.py` (section `K_dicke_composition` in
`results/q1_dict.json`) or the tests below. They compare the split isometry with an independent
computational-basis construction, check lost sectors, and verify collective-Hamiltonian
evolution inside the symmetric subspace.

---

## Repository layout / 文件

| File | Purpose |
|---|---|
| `qsv.py` | Quaternion state-vector engine: n qubits stored as a real tensor `(2,)^n × 2`, one shared complex structure *J*; single-qubit gates are unit quaternions. Taken from quat-qec-sim (only a `cuda_sync` helper added). fp64/fp32, CPU or CUDA. |
| `quat_prims.py` | Quaternion multiply / exp / associative scan (torch), used for Q2 link products. |
| `qmat.py` | `M_n(H)` matrices: left/right regular representations, products, conjugate transpose, complex adjoint χ, `Cl(p,q)` generator search and relation residuals. |
| `exp_q1_dict.py` | Q1: Clifford periodic table, Dirac/Maxwell/Wilson–Dirac/Lorentz, Spin(4)/Higgs, Frobenius–Schur indicators, random-matrix threefold way, realification, ZX calculus, Dicke composition/projection checks. |
| `exp_q2_lgt.py` | Q2: 4-D SU(2) lattice gauge theory, unit-quaternion links. Options: `--shard k/K`, `--merge`, `--quick` (20+40 sweeps smoke test, a few minutes). **Requires CUDA.** |
| `exp_q2_indep.py` | Q2 independent cross-check: numpy complex 2×2 matrices, CPU Metropolis, no shared code. Options: `--L`, `--Nt`, `--betas`, `--therm`, `--meas`. |
| `exp_q3_ising.py` | Q3: transverse-field Ising — quaternion Lanczos and `Cl(2N)` Majorana covariance. |
| `exp_q4_fold.py` | Q4: matchgate/Gaussian, DLA closure, stabilizer tableau, Clifford+T Pauli paths, random circuits. |
| `exp_q4f_depth.py` | Q4 supplement: collision probability vs depth → Porter–Thomas. |
| `exp_q5_trunc.py` | Q5: self cross-product (mean field), all-to-all Dicke, MPS truncation, long-run stability. Option `--sections ABCD`. |
| `exp_q6_emerge.py` | Q6: kicked top Ehrenfest time, closed-system decoherence & quantum Darwinism, `M_2(H)` Dirac packets. |
| `make_figs.py` | Builds all figures from `results/*.json` into `results/fig/` and `report/fig/`. |
| `tests/test_qft.py` | 13 regression tests, including Dicke composition, information loss and invariant-sector evolution. |
| `qcuda/` | Fused in-place CUDA C++ extension (`quat_1q`, `quat_cphase`, `quat_2q_cz_fused`) reaching `77.6%` peak GPU DRAM bandwidth. |
| `fast_tableau.py` | Column-packed `uint64` SIMD CHP stabilizer tableau + packed GF(2) rank & destabilizer Pauli expectation up to `n = 8192`. |
| `quat_pauli_prop.py` | 256-bit symplectic Quaternion-Rotor Sparse Pauli Backpropagation engine (`n <= 128`) with exact Parseval truncation accounting. |
| `exp_q2_supplement.py` | Q2 supplement: asymmetric `N_τ × L_s³` FHK scan, Quaternion APE smearing string tension, hybrid Creutz+KP hardening. |
| `exp_q4_accel.py` | Q4 roofline benchmark (`28×` speedup), exact `n = 28..30` state-vector RCS + mirror check, `n = 8192` stabilizer entropy. |
| `exp_q7_topo3d.py` | Q7 3D/4D topological obstruction suite + standalone interactive 3D viewer `results/topo3d_viewer.html`. |
| `exp_q8_utility.py` | Q8 127-qubit Heavy-Hex Kicked-Ising & 60-layer Clifford multi-anchor verification. |
| `exp_q9_extensions.py` | Q9 Yoshida-4 Lie–Poisson, Quaternionic dTWA, `O(n^3)` Schur–Weyl open Lindblad, `2O` vs `2I` Barrington scan. |
| `make_phase2_figs.py` | Generates Phase-II publication PDF figures (`fig_q2_supp.pdf`, `fig_q4_accel.pdf`, `fig_q7_topo3d.pdf`, `fig_q8_q9.pdf`). |
| `formal/QuatPhysics.lean` | 16 pure-Lean-4.36.0 formal theorems (Euler 4-square, Hopf `U(1)`, Dirac `M_2(H)`, chiral Weyl obstruction, `Q_8`). |
| `tests/test_phase2.py` | 13 Phase-II verification and static Lean audit tests (full suite: 33 tests across `tests/`). |
| `results/` | All JSON data and logs used by the report (Q2 has per-shard logs `q2_log_s0..s3.txt`). |
| `report/` | LaTeX sources, figures and the compiled `report.pdf`. |

## Reproduce / 复现

Requirements: Python ≥ 3.10, `pip install -r requirements.txt`. A CUDA GPU is required for
`exp_q2_lgt.py`. Q3–Q6 use the quaternion engine `qsv.py`, which runs on CUDA when available
and otherwise on CPU (slower); Q1 and `exp_q2_indep.py` are CPU-only.

| Command | Time on the reference machine (RTX 4070 Ti SUPER) |
|---|---|
| `python -m unittest discover -s tests -v` | ~25 s (33 tests across Q1–Q9, Fröberg, CUDA, 3D topology & Lean static audit) |
| `python exp_q1_dict.py` | 38 s (includes signed sourced Maxwell & chiral Weyl `SU(2)_L` checks) |
| `python exp_q2_supplement.py` | ~380 s GPU (`N_τ × 24³` FHK scan + Quaternion APE string tension) |
| `python exp_q4_accel.py` | 96 s GPU (`n = 28..30` exact RCS + `n = 8192` `FastTableau`) |
| `python exp_q7_topo3d.py` | 77 s GPU (writes `results/q7_topo3d.json` + `results/topo3d_viewer.html`) |
| `python exp_q8_utility.py` | 32 s (`n = 127` Heavy-Hex Kicked-Ising + multi-anchor checks) |
| `python exp_q9_extensions.py` | 80 s GPU (Yoshida-4, Quaternionic dTWA, `n = 48` Schur–Weyl, `2I/2O` scan) |
| `python make_phase2_figs.py` | ~4 s |
| `cd formal && lean -DwarningAsError=true QuatPhysics.lean` | ~18 s |
| `cd report && tectonic -X compile phase2_report.tex` | ~15 s |
| `python exp_q2_lgt.py` | 8201 s GPU in total; or run `--shard 0/4` … `--shard 3/4` in parallel (~50 min wall) and then `--merge` |
| `python exp_q2_indep.py ...` (5 commands listed in its docstring) | 603 s CPU in total |
| `python exp_q3_ising.py` | 60 s |
| `python exp_q4_fold.py` | 612 s |
| `python exp_q4f_depth.py` | 26 s |
| `python exp_q5_trunc.py` | 2235 s (`--sections B` alone: 370 s) |
| `python exp_q6_emerge.py` | 172 s |
| `python make_figs.py` | ~5 s |
| `cd report && tectonic -X compile report.tex` | ~40 s |

All randomness comes from fixed seeds (`numpy.random.default_rng`, and `torch.Generator` for
Q2), written in each script's `main()`. Re-running a script overwrites its file in `results/`.
The report is typeset with XeLaTeX/xeCJK using the Windows fonts Microsoft YaHei and Segoe UI;
on other systems replace them in `report/report.tex` (lines 6–9), e.g. with Noto Sans CJK SC.

## What this is *not* / 适用边界

- Not a claim of a new physical theory or of beating quantum hardware: the quaternion form is an
  encoding, and the study finds no fold beyond the known efficiently-simulable classes.
- No noise models, no fitting to experimental device data: comparisons with published quantum
  experiments are made at the level of complexity classes and statistics (Page entropy,
  Porter–Thomas), as discussed in the report.
- Private local prototypes used during exploration are **not** included; only public components
  are referenced (see report §2).

## License / 许可

- Code: [MIT](LICENSE)
- Report and figures: [CC BY 4.0](LICENSE-REPORT.md)

Please cite via [`CITATION.cff`](CITATION.cff).
