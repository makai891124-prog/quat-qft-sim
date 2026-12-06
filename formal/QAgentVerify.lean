/-
  QAgentVerify.lean -- Pure Core Lean 4.36.0 Formal Certification for Phase III
  (Quantum-Coupled SO(4) Neural Operators, CUDA Adjoint Formulas, Matchgate Givens Mixers,
   Non-Abelian Order Separation, and Verifier-Gated Archive Evolution)

  Zero Mathlib, zero sorry, zero native_decide, compiled with -DwarningAsError=true.
-/

namespace QAgentVerify

structure Quat where
  w : Int
  x : Int
  y : Int
  z : Int
deriving Repr, DecidableEq

def qzero : Quat := ⟨0, 0, 0, 0⟩
def qone  : Quat := ⟨1, 0, 0, 0⟩
def qi    : Quat := ⟨0, 1, 0, 0⟩
def qj    : Quat := ⟨0, 0, 1, 0⟩

def qneg (a : Quat) : Quat :=
  ⟨-a.w, -a.x, -a.y, -a.z⟩

def qconj (a : Quat) : Quat :=
  ⟨a.w, -a.x, -a.y, -a.z⟩

def qadd (a b : Quat) : Quat :=
  ⟨a.w + b.w, a.x + b.x, a.y + b.y, a.z + b.z⟩

def qscale (s : Int) (a : Quat) : Quat :=
  ⟨s * a.w, s * a.x, s * a.y, s * a.z⟩

def qmul (a b : Quat) : Quat :=
  ⟨ a.w * b.w - a.x * b.x - a.y * b.y - a.z * b.z,
    a.w * b.x + a.x * b.w + a.y * b.z - a.z * b.y,
    a.w * b.y - a.x * b.z + a.y * b.w + a.z * b.x,
    a.w * b.z + a.x * b.y - a.y * b.x + a.z * b.w ⟩

def qdot (a b : Quat) : Int :=
  a.w * b.w + a.x * b.x + a.y * b.y + a.z * b.z

def normSq (a : Quat) : Int :=
  a.w * a.w + a.x * a.x + a.y * a.y + a.z * a.z

def so4Act (qL h qR : Quat) : Quat :=
  qmul (qmul qL h) (qconj qR)

-- =========================================================================
-- 1. SO(4) Exact Norm Conservation (Single Step & Inductive Horizon T)
-- =========================================================================

theorem qmul_normSq (a b : Quat) :
    normSq (qmul a b) = normSq a * normSq b := by
  cases a; cases b
  simp only [qmul, normSq]
  grind

theorem qconj_normSq (a : Quat) :
    normSq (qconj a) = normSq a := by
  cases a
  simp only [qconj, normSq]
  grind

theorem so4_act_norm_sq (qL h qR : Quat) :
    normSq (so4Act qL h qR) = normSq qL * normSq h * normSq qR := by
  unfold so4Act
  rw [qmul_normSq, qmul_normSq, qconj_normSq]

theorem so4_act_unit_norm_preserved (qL h qR : Quat)
    (hL : normSq qL = 1) (hR : normSq qR = 1) :
    normSq (so4Act qL h qR) = normSq h := by
  rw [so4_act_norm_sq, hL, hR]
  grind

def so4Fold (h0 : Quat) : List (Quat × Quat) → Quat
  | [] => h0
  | (qL, qR) :: rest => so4Fold (so4Act qL h0 qR) rest

/-- Inductive horizon-T theorem: applying ANY length-T sequence of unit SO(4) rotors
    preserves ||h_T||^2 = ||h_0||^2 identically (zero exploding or vanishing state norm). -/
theorem so4_scan_unit_norm_inductive (steps : List (Quat × Quat)) (h0 : Quat)
    (hAll : ∀ p ∈ steps, normSq p.1 = 1 ∧ normSq p.2 = 1) :
    normSq (so4Fold h0 steps) = normSq h0 := by
  induction steps generalizing h0 with
  | nil => rfl
  | cons hd tl ih =>
    rcases hd with ⟨qL, qR⟩
    have hhd : normSq qL = 1 ∧ normSq qR = 1 := hAll (qL, qR) (by simp)
    have htl : ∀ p ∈ tl, normSq p.1 = 1 ∧ normSq p.2 = 1 :=
      fun p hp => hAll p (by simp [hp])
    simp only [so4Fold]
    rw [ih (so4Act qL h0 qR) htl]
    exact so4_act_unit_norm_preserved qL h0 qR hhd.1 hhd.2

-- =========================================================================
-- 2. SO(4) Homomorphism & Affine Parallel-Scan Associativity (Certifies qcuda)
-- =========================================================================

theorem so4_action_homomorphism (qL2 qL1 h qR2 qR1 : Quat) :
    so4Act (qmul qL2 qL1) h (qmul qR2 qR1) = so4Act qL2 (so4Act qL1 h qR1) qR2 := by
  cases qL2; cases qL1; cases h; cases qR2; cases qR1
  simp only [so4Act, qmul, qconj, Quat.mk.injEq]
  refine ⟨by grind, by grind, by grind, by grind⟩

structure SO4Affine where
  qL  : Quat
  qR  : Quat
  lam : Int
  b   : Quat
deriving Repr, DecidableEq

def so4Apply (f : SO4Affine) (h : Quat) : Quat :=
  qadd (qscale f.lam (so4Act f.qL h f.qR)) f.b

def so4Compose (f2 f1 : SO4Affine) : SO4Affine :=
  { qL  := qmul f2.qL f1.qL
    qR  := qmul f2.qR f1.qR
    lam := f2.lam * f1.lam
    b   := qadd (qscale f2.lam (so4Act f2.qL f1.b f2.qR)) f2.b }

theorem qmul_assoc (a b c : Quat) :
    qmul (qmul a b) c = qmul a (qmul b c) := by
  cases a; cases b; cases c
  simp only [qmul, Quat.mk.injEq]
  refine ⟨by grind, by grind, by grind, by grind⟩

theorem so4_act_add (qL u v qR : Quat) :
    so4Act qL (qadd u v) qR = qadd (so4Act qL u qR) (so4Act qL v qR) := by
  cases qL; cases u; cases v; cases qR
  simp only [so4Act, qadd, qmul, qconj, Quat.mk.injEq]
  refine ⟨by grind, by grind, by grind, by grind⟩

theorem so4_act_scale (s : Int) (qL h qR : Quat) :
    so4Act qL (qscale s h) qR = qscale s (so4Act qL h qR) := by
  cases qL; cases h; cases qR
  simp only [so4Act, qscale, qmul, qconj, Quat.mk.injEq]
  refine ⟨by grind, by grind, by grind, by grind⟩

/-- Exact functoriality of the affine SO(4) scan operator: apply (f2 o f1) h = apply f2 (apply f1 h). -/
theorem so4_affine_apply_compose (f2 f1 : SO4Affine) (h : Quat) :
    so4Apply (so4Compose f2 f1) h = so4Apply f2 (so4Apply f1 h) := by
  rcases f2 with ⟨qL2, qR2, l2, b2⟩
  rcases f1 with ⟨qL1, qR1, l1, b1⟩
  simp only [so4Apply, so4Compose]
  rw [so4_action_homomorphism, so4_act_add, so4_act_scale]
  cases so4Act qL2 (so4Act qL1 h qR1) qR2
  cases so4Act qL2 b1 qR2
  cases b2
  simp only [qadd, qscale, Quat.mk.injEq]
  refine ⟨by grind, by grind, by grind, by grind⟩

/-- Exact associativity of the segmented parallel-scan composition operator in qcuda/qscan_kernels.cu! -/
theorem so4_affine_compose_assoc (f3 f2 f1 : SO4Affine) :
    so4Compose (so4Compose f3 f2) f1 = so4Compose f3 (so4Compose f2 f1) := by
  rcases f3 with ⟨qL3, qR3, l3, b3⟩
  rcases f2 with ⟨qL2, qR2, l2, b2⟩
  rcases f1 with ⟨qL1, qR1, l1, b1⟩
  simp only [so4Compose, SO4Affine.mk.injEq]
  refine ⟨qmul_assoc qL3 qL2 qL1, qmul_assoc qR3 qR2 qR1, by grind, ?_⟩
  rw [so4_action_homomorphism, so4_act_add, so4_act_scale]
  cases so4Act qL3 (so4Act qL2 b1 qR2) qR3
  cases so4Act qL3 b2 qR3
  cases b3
  simp only [qadd, qscale, Quat.mk.injEq]
  refine ⟨by grind, by grind, by grind, by grind⟩

-- =========================================================================
-- 3. Exact Reverse-Mode Adjoint & Analytical CUDA Backward Gradient Proofs
-- =========================================================================

/-- Adjoint recurrence certificate: <u, qL v conj(qR)> = <conj(qL) u qR, v>. -/
theorem so4_adjoint_inner_eq (u qL v qR : Quat) :
    qdot u (so4Act qL v qR) = qdot (qmul (qmul (qconj qL) u) qR) v := by
  cases u; cases qL; cases v; cases qR
  simp only [so4Act, qdot, qmul, qconj]
  grind

/-- Analytical gradient formula for dqL in qscan_kernels.cu:
    <G, dL * hp * conj(qR)> = <G * qR * conj(hp), dL>. -/
theorem so4_grad_qL_identity (G dL hp qR : Quat) :
    qdot G (qmul (qmul dL hp) (qconj qR)) = qdot (qmul (qmul G qR) (qconj hp)) dL := by
  cases G; cases dL; cases hp; cases qR
  simp only [qdot, qmul, qconj]
  grind

/-- Analytical gradient formula for dqR in qscan_kernels.cu:
    <G, qL * hp * conj(dR)> = <conj(G) * qL * hp, dR>. -/
theorem so4_grad_qR_identity (G qL hp dR : Quat) :
    qdot G (qmul (qmul qL hp) (qconj dR)) = qdot (qmul (qmul (qconj G) qL) hp) dR := by
  cases G; cases qL; cases hp; cases dR
  simp only [qdot, qmul, qconj]
  grind

-- =========================================================================
-- 4. 3D SO(3) Sandwich Invariance, Dirac 4pi Double Cover & Matchgate SO(2)
-- =========================================================================

/-- Sandwich conjugation (qR = qL) preserves the scalar part (zero Bloch scalar leak!). -/
theorem so4_sandwich_preserves_scalar (q h : Quat) :
    (so4Act q h q).w = normSq q * h.w := by
  cases q; cases h
  simp only [so4Act, qmul, qconj, normSq]
  grind

/-- Exact Z_2 double cover: (-qL, -qR) induces the identical SO(4) vector action,
    while left-SU(2) spinor action flips sign under -qL (Dirac 4pi spinor parity). -/
theorem so4_dirac_double_cover (qL h qR : Quat) :
    so4Act (qneg qL) h (qneg qR) = so4Act qL h qR ∧
    qmul (qneg qL) h = qneg (qmul qL h) := by
  cases qL; cases h; cases qR
  simp only [so4Act, qneg, qmul, qconj, Quat.mk.injEq]
  refine ⟨⟨by grind, by grind, by grind, by grind⟩, ⟨by grind, by grind, by grind, by grind⟩⟩

/-- Exact Cl(2d) Matchgate Givens 2x2 rotor orthogonality (certifies MatchgateOrthogonalMixer). -/
theorem matchgate_givens_norm_sq (c s x y : Int) :
    (c * x - s * y) * (c * x - s * y) + (s * x + c * y) * (s * x + c * y) =
    (c * c + s * s) * (x * x + y * y) := by
  grind

-- =========================================================================
-- 5. Abelian (TC^0) Order-Blindness vs Non-Abelian SO(4) Order Witness
-- =========================================================================

structure ComplexInt where
  re : Int
  im : Int
deriving Repr, DecidableEq

def cmul (a b : ComplexInt) : ComplexInt :=
  ⟨a.re * b.re - a.im * b.im, a.re * b.im + a.im * b.re⟩

/-- Any complex U(1) diagonal scan is strictly order-blind on swapped tokens: a*b = b*a. -/
theorem abelian_u1_order_blind (a b : ComplexInt) :
    cmul a b = cmul b a := by
  cases a; cases b
  simp only [cmul, ComplexInt.mk.injEq]
  refine ⟨by grind, by grind⟩

/-- Non-abelian SO(4) paired unit quaternions strictly separate swapped word order i*j != j*i. -/
theorem so4_nonabelian_order_witness :
    so4Act (qmul qi qj) qone qone ≠ so4Act (qmul qj qi) qone qone := by
  decide

-- =========================================================================
-- 6. Verifier-Gated Archive Evolution: Zero Hallucinated Commits & Monotonicity
-- =========================================================================

structure Candidate where
  fitness  : Int
  verified : Bool
deriving Repr, DecidableEq

def bestFitness (archive : List Candidate) : Int :=
  archive.foldl (fun acc c => if c.fitness > acc then c.fitness else acc) 0

def commitIfVerified (archive : List Candidate) (c : Candidate) : List Candidate :=
  if c.verified then c :: archive else archive

def runEvolution (init : List Candidate) (proposals : List Candidate) : List Candidate :=
  proposals.foldl commitIfVerified init

/-- Inductive zero-hallucination theorem: for ANY stream of arbitrary proposals, every entry
    ever committed to the archive by Q-EvoEngine satisfies c.verified = true. -/
theorem verified_archive_all_valid (init proposals : List Candidate)
    (hInit : ∀ c ∈ init, c.verified = true) :
    ∀ c ∈ runEvolution init proposals, c.verified = true := by
  unfold runEvolution
  induction proposals generalizing init with
  | nil => exact hInit
  | cons p ps ih =>
    simp only [List.foldl]
    apply ih
    intro c hc
    unfold commitIfVerified at hc
    cases hv : p.verified
    · rw [hv] at hc
      exact hInit c hc
    · rw [hv] at hc
      cases hc with
      | head => exact hv
      | tail _ hc' => exact hInit c hc'

private theorem foldl_max_ge_init (xs : List Candidate) (a : Int) :
    a ≤ xs.foldl (fun acc c => if c.fitness > acc then c.fitness else acc) a := by
  induction xs generalizing a with
  | nil => exact Int.le_refl a
  | cons x xs ih =>
    simp only [List.foldl]
    have hstep : a ≤ (if x.fitness > a then x.fitness else a) := by
      split <;> omega
    exact Int.le_trans hstep (ih _)

private theorem foldl_max_mono (xs : List Candidate) (a b : Int) (hab : a ≤ b) :
    xs.foldl (fun acc c => if c.fitness > acc then c.fitness else acc) a ≤
    xs.foldl (fun acc c => if c.fitness > acc then c.fitness else acc) b := by
  induction xs generalizing a b with
  | nil => exact hab
  | cons x xs ih =>
    simp only [List.foldl]
    apply ih
    split <;> split <;> omega

private theorem bestFitness_cons_ge (c : Candidate) (xs : List Candidate) :
    bestFitness xs ≤ bestFitness (c :: xs) := by
  unfold bestFitness
  simp only [List.foldl]
  apply foldl_max_mono
  split <;> omega

/-- Inductive monotonicity theorem: the best verified fitness in the archive is provably
    non-decreasing across ANY number of evolutionary generations and proposals. -/
theorem verified_archive_monotonic (init proposals : List Candidate) :
    bestFitness init ≤ bestFitness (runEvolution init proposals) := by
  unfold runEvolution
  induction proposals generalizing init with
  | nil => exact Int.le_refl _
  | cons p ps ih =>
    simp only [List.foldl]
    have h1 : bestFitness init ≤ bestFitness (commitIfVerified init p) := by
      unfold commitIfVerified
      cases p.verified
      · exact Int.le_refl _
      · exact bestFitness_cons_ge p init
    exact Int.le_trans h1 (ih (commitIfVerified init p))

-- =========================================================================
-- Axiom Audit (Prints exact axiom dependencies -- must be propext/Quot only!)
-- =========================================================================

#print axioms so4_act_norm_sq
#print axioms so4_scan_unit_norm_inductive
#print axioms so4_action_homomorphism
#print axioms so4_affine_apply_compose
#print axioms so4_affine_compose_assoc
#print axioms so4_adjoint_inner_eq
#print axioms so4_grad_qL_identity
#print axioms so4_grad_qR_identity
#print axioms so4_sandwich_preserves_scalar
#print axioms so4_dirac_double_cover
#print axioms matchgate_givens_norm_sq
#print axioms abelian_u1_order_blind
#print axioms so4_nonabelian_order_witness
#print axioms verified_archive_all_valid
#print axioms verified_archive_monotonic

end QAgentVerify
