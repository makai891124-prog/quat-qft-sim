# Conditional folding certificates

These proofs are independent of the Fröberg formalization and Mathlib.
They do **not** prove a universal polynomial-time QFT simulator.

## Local kernel check

Install the official Lean toolchain specified in `lean-toolchain`, then:

```text
cd formal
lean -DwarningAsError=true Fold.lean
lean -DwarningAsError=true QuatPhysics.lean
lean -DwarningAsError=true QAgentVerify.lean
lean -DwarningAsError=true QuatSO4v2Unconditional.lean
```

`QuatSO4v2Unconditional.lean` (Phase VI) unconditionally proves 24 core theorems in pure Lean 4.36.0 core (`import Init`, zero Mathlib, zero `sorry`, zero custom `axiom`, zero `native_decide`) covering:
1. Rational Cayley/stereographic $S^3$ parametrization (`cayleyS3_den_pos`, `cayleyS3_exact_unit_norm`);
2. $\mathrm{Spin}(4) = S^3 \times S^3 \to \mathrm{SO}(4)$ exact scaled isometry & homomorphism;
3. Arbitrary-length chunked parallel associative prefix-scan equivalence to sequential scan (`segReduce_append`, `segReduce_apply_eq_seqRun`, `twoChunkParallelScan_eq_seqScan`);
4. Continuous-time ZOH Lyapunov contraction, stationary variance conservation, and Gated-DeltaNet-2 decoupled write-gate energy bound (`zoh_step_lyapunov_contraction`, `zoh_stationary_variance_preserved`, `decoupled_write_gate_energy_bound`);
5. Unconditional 3D Cauchy–Schwarz, single-step & arbitrary-horizon inductive CPTP Bloch-ball invariance (`||r_t|| <= 1`), zero scalar leak, and Sylvester density-matrix positivity & unit trace (`bloch_ball_implies_density_matrix_psd`, `cptpFold_bloch_invariant_inductive`);
6. Arbitrary-dimension arbitrary-depth `Cl(2d)` Matchgate brick-wall `SO(d)` isometry (`matchgateNet_arbitrary_dim_depth_isometry`) and **zero-axiom exact Matchgate inference folding** (`matchgate_inference_folding_exact`);
7. Exact Cayley/Muon orthogonal retraction (`cayley_so2_exact_orthogonal_and_det_one`) and fused `qcuda` v2 analytical reverse-mode adjoint identities (`qcuda_v2_adjoint_and_gradients`);
8. Subspace-orthogonal zero-interference theorem (`orthogonal_subspace_zero_interference`) and multi-stage verifier-gated `Q-EvoEngine v2` unconditional zero-violation & bounded-drift certificates (`qevoRun_unconditional_invariants`, `qevoMultiStage_zero_violations_all_stages`).
Checked verbatim axiom output is recorded in [quatso4_v2_unconditional_verification.txt](quatso4_v2_unconditional_verification.txt).

`Fold.lean` proves composition, iteration, uniqueness under an injective embedding,
symmetry transport, compatible moving frames, quotient descent, and stability under
composition/iteration. Each theorem ends with an actual `#print axioms` command.
The checked output is in [verification.txt](verification.txt). Six declarations use
no axioms; uniqueness and quotient descent use only Lean's standard `Quot.sound`.
There are no custom axioms or proof placeholders.

`QuatPhysics.lean` formalizes 16 concrete quaternion-matrix algebraic and topological
theorems underlying Q1, Q5, Q7, and Q9 purely in Lean 4 core (`import Init`, zero Mathlib):
Euler's four-square norm multiplicativity, Hamilton associativity, Lie–Poisson cross-product
bracket `[B, s] = 2(B × s)`, `SO(3)` unit-rotor norm conservation, Hopf fibration `S^3 -> S^2`
norm and right-`U(1)_k` gauge invariance, `(M_2(H), H)` bimodule commutativity, all 15 Dirac
`Cl(1, 3)` anticommutator / `I_5^2 = -I` relations, chirality involution `Gamma_5^2 = id`,
the **Chiral Weyl `SU(2)_L` Obstruction Theorem** (`chirality (X · j) = -(chirality X) · j`),
non-abelian `Q_8` disclination braiding `[i, j] = -1 != +1` and class-2 nilpotency collapse,
and Dicke tensor-product leakage `symDim n * symDim m - symDim (n + m) = n * m >= 1`.
Checked axiom output is recorded in [quat_physics_verification.txt](quat_physics_verification.txt).

The proofs work with exact functions. They do not certify the Python implementation,
matrix exponentials, floating-point accuracy, bit complexity, or construction of
small invariant spaces. `UV = VB` and relation stability are explicit hypotheses,
not claims that a general algorithm can discover them.

## Separate upstream audit

Reference: [Vlado-V/froberg-four-variables](https://github.com/Vlado-V/froberg-four-variables),
commit `255230722f3e8cb60f96525d80324a3a09ad1d80`.
Its **different** required toolchain is Lean `v4.35.0-rc3`, with Mathlib
`8accc04827c389e678c3ef83e623b402e7480394`.

`UpstreamAudit.lean` must be run **from the upstream project**, after successfully
building its pinned `Solution` target:

```text
lake exe cache get
lake build Solution
lake env lean <absolute-path-to-this-project's-formal/UpstreamAudit.lean>
```

That file is an audit entry point, not another standalone proof that the local
`lean Fold.lean` command verifies. Do not report the upstream theorem as checked
merely because `Fold.lean` succeeds.

The exact upstream main theorem statement text in `Challenge.lean` and
`Solution.lean` was compared locally (503 characters, identical). The intentional
`sorry` in `Challenge.lean` is not a dependency of the solution. The 318 library
source files and solution entry points were scanned for `sorry`, `axiom`,
`native_decide`, `unsafe`, `implemented_by`, and `admit`; the sole hit in that scope
was ordinary prose containing “admit”. A source scan is **not** a kernel audit.
The Linux/Bubblewrap Comparator workflow was not run on this Windows host.

The report's [audit section](../report/froberg_audit.tex) records the actual local
upstream build outcome. **The pinned upstream Solution build succeeded locally
(3892 jobs)**, followed by actual axiom queries of the main theorem and both
corollaries; all three use only `propext`, `Classical.choice`, and `Quot.sound`.
See [upstream_verification.txt](upstream_verification.txt). The upstream worktree
remained clean. Mathlib came from its official pinned cache; the whole library
was not independently rebuilt from source.

The initial Elan TLS download failure was resolved using the official release
archive with normal certificate validation and the official SHA-256. For an
unpacked toolchain, put its `bin` directory first on `PATH` for all three commands.
No default/global toolchain was changed.

Upstream metadata labels its review “self-assessed”.
The pinned repository refers to Hexagon v2; the website now lists a v3 manuscript.
No blanket claim of paper–formalization equivalence across these versions is made.

Our code/proofs are MIT licensed. The upstream Lean library is Apache-2.0 and is
not vendored here.
