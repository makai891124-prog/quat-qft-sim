# quat-qft-sim — Quaternion-matrix QFT: correspondence, folding and classical emergence

**四元数矩阵量子场论：对应、折叠与经典涌现**（单机确定性浮点仿真，无外部噪声）

📄 **Report (Chinese, 30 pages):** [`report/report.pdf`](report/report.pdf) · TeX sources in [`report/`](report/)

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

---

## Key results / 主要结论

| | Question | Result |
|---|---|---|
| **Q1** | Can QFT objects be written in `M_n(H)`? | Yes, term by term: 15 Clifford algebras, Dirac/Weyl/Maxwell, Lorentz group, lattice Wilson–Dirac, Higgs doublet — residuals ≤ 3.6e-14, all negative controls fail as expected. It is a **faithful encoding**, natural only for pseudoreal representations (SU(2), half-integer spin, T² = −1). QCD colour is complex; many-body tensor products need one shared global complex structure *J*. |
| **Q2** | Does it work for a non-trivial interacting QFT? | 4-D SU(2) Yang–Mills with unit-quaternion links (Kennedy–Pendleton heat bath + overrelaxation, GPU). Plaquette within 0.33 % of strong coupling, ≤ 0.05 % of weak coupling (β ≥ 3.5), ≤ 0.06 % of Fingberg–Heller–Karsch (FHK) Table 8 for β ≥ 2.37; 12⁴/16⁴, hot start and fp32 agree. **Open problem:** three FHK points (β_c for N_τ = 4, 3, 2) lie 0.13 %, 1.3 %, 2.0 % above our zero-T values; an independent complex-matrix Metropolis code reproduces our numbers. The deviation tracks N_τ and is partly explained by finite-temperature lattices (N_τ = 4 matches FHK at +1σ), N_τ = 3 remains unexplained. Reported transparently, no data adjusted. |
| **Q3** | Geometric algebra as a solver | Transverse-field Ising chain via `Cl(2N)` Majorana covariance up to N = 2048 (Hilbert dimension 2²⁰⁴⁸) in 11 s; central charge c = 0.50001, consistent with quaternion state-vector Lanczos (N ≤ 20) and the exact solution. |
| **Q4** | Does "symmetry folding" control exponential growth? | Only for classes whose dynamical Lie algebra (DLA) is small: Gaussian/matchgate (`so(2n)`, run to n = 4096), stabilizer (n = 4096), permutation-symmetric, product states. One quartic Majorana term → DLA jumps to 510; quaternion (time-reversal) symmetry only reduces to `sp(2^{n-1})` (528 vs 1023) — **a factor of 2**. Clifford+T cost ∝ 2^{αt}, α ≈ 0.45–0.48. Exact random circuits to n = 26 reproduce Page entropy and Porter–Thomas. Volume-law entanglement by itself is *not* the hardness criterion. |
| **Q5** | Does a "self cross-product" suppress long-range entanglement? | `ṡ = bs − sb = 2 b × s` is exactly the zero-entanglement mean-field flow. Error ∝ n^−1.03 for all-to-all models (5.6e-5 at n = 4096), but it fails at t ≈ 1 for 1-D chaotic chains. MPS truncation of random circuits follows F ≈ f_χ^{N_gate}. Folded models run 10⁵ steps with no energy drift. Suppressing entanglement costs fidelity to the true dynamics — what survives is precisely the classical limit. |
| **Q6** | Does classical particle physics emerge? | Yes, as a limit, in a fully closed system: Ehrenfest time (∝ ln j chaotic, ∝ j^0.52 regular, up to j = 2048); self-environment decoherence and a quantum-Darwinism plateau I = ln 2; Zitterbewegung of `M_2(H)` Dirac wave packets vanishing as 1/m². |

**Bottom line.** The quaternion-matrix QFT is a faithful rewrite of standard QFT, not a new
theory. In category-theoretic terms every working "fold" is a functor that turns ⊗ into ⊕,
and such functors exist only for Gaussian (grade-2 Clifford), stabilizer, permutation-symmetric
and product-state classes; quaternion structure alone contributes a constant factor. The local
results are **consistent** with the quantum-advantage experiments of IBM, Google, USTC and
others: their random circuits lie outside every known fold, and exact simulation of them costs
∝ 2ⁿ here too.

**结论（中文）**：四元数矩阵 QFT 是标准 QFT 的忠实重写，而非新理论。所有有效的“折叠”都是把 ⊗ 变成 ⊕ 的函子，只存在于 Gaussian、稳定子、置换对称、乘积态几类；四元数结构本身只贡献常数因子 2。“自交叉乘积”就是零纠缠平均场，它压住纠缠的代价是偏离真实动力学，保留下来的恰好是经典极限。本机结果与 IBM、Google、USTC 等量子优越性实验相容。FHK 表 8 三点偏差作为开放问题如实列出。

---

## Repository layout / 文件

| File | Purpose |
|---|---|
| `qsv.py` | Quaternion state-vector engine: n qubits stored as a real tensor `(2,)^n × 2`, one shared complex structure *J*; single-qubit gates are unit quaternions. Taken from quat-qec-sim (only a `cuda_sync` helper added). fp64/fp32, CPU or CUDA. |
| `quat_prims.py` | Quaternion multiply / exp / associative scan (torch), used for Q2 link products. |
| `qmat.py` | `M_n(H)` matrices: left/right regular representations, products, conjugate transpose, complex adjoint χ, `Cl(p,q)` generator search and relation residuals. |
| `exp_q1_dict.py` | Q1: Clifford periodic table, Dirac/Maxwell/Wilson–Dirac/Lorentz, Spin(4)/Higgs, Frobenius–Schur indicators, random-matrix threefold way, categorical functors, ZX calculus. |
| `exp_q2_lgt.py` | Q2: 4-D SU(2) lattice gauge theory, unit-quaternion links. Options: `--shard k/K`, `--merge`, `--quick` (20+40 sweeps smoke test, a few minutes). **Requires CUDA.** |
| `exp_q2_indep.py` | Q2 independent cross-check: numpy complex 2×2 matrices, CPU Metropolis, no shared code. Options: `--L`, `--Nt`, `--betas`, `--therm`, `--meas`. |
| `exp_q3_ising.py` | Q3: transverse-field Ising — quaternion Lanczos and `Cl(2N)` Majorana covariance. |
| `exp_q4_fold.py` | Q4: matchgate/Gaussian, DLA closure, stabilizer tableau, Clifford+T Pauli paths, random circuits. |
| `exp_q4f_depth.py` | Q4 supplement: collision probability vs depth → Porter–Thomas. |
| `exp_q5_trunc.py` | Q5: self cross-product (mean field), all-to-all Dicke, MPS truncation, long-run stability. Option `--sections ABCD`. |
| `exp_q6_emerge.py` | Q6: kicked top Ehrenfest time, closed-system decoherence & quantum Darwinism, `M_2(H)` Dirac packets. |
| `make_figs.py` | Builds all figures from `results/*.json` into `results/fig/` and `report/fig/`. |
| `tests/test_qft.py` | 10 fast regression tests. |
| `results/` | All JSON data and logs used by the report (Q2 has per-shard logs `q2_log_s0..s3.txt`). |
| `report/` | LaTeX sources, figures and the compiled `report.pdf`. |

## Reproduce / 复现

Requirements: Python ≥ 3.10, `pip install -r requirements.txt`. A CUDA GPU is required for
`exp_q2_lgt.py`. Q3–Q6 use the quaternion engine `qsv.py`, which runs on CUDA when available
and otherwise on CPU (slower); Q1 and `exp_q2_indep.py` are CPU-only.

| Command | Time on the reference machine (RTX 4070 Ti SUPER) |
|---|---|
| `python -m unittest discover -s tests -v` | 21 s |
| `python exp_q1_dict.py` | 23 s |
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
