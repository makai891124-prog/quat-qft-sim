# Conditional folding certificates

These proofs are independent of the Fröberg formalization and Mathlib.
They do **not** prove a universal polynomial-time QFT simulator.

## Local kernel check

Install the official Lean toolchain specified in `lean-toolchain`, then:

```text
cd formal
lean -DwarningAsError=true Fold.lean
```

`Fold.lean` proves composition, iteration, uniqueness under an injective embedding,
symmetry transport, compatible moving frames, quotient descent, and stability under
composition/iteration. Each theorem ends with an actual `#print axioms` command.
The checked output is in [verification.txt](verification.txt). Six declarations use
no axioms; uniqueness and quotient descent use only Lean's standard `Quot.sound`.
There are no custom axioms or proof placeholders.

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
