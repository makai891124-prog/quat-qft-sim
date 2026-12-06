import Init

/- Conditional algebraic certificates, independent of the Froberg conjecture.
   No claim about analytic exponentials, construction cost, or floating-point error. -/
namespace CertifiedFold

def Intertwines {X Y : Type} (V : Y → X) (A : X → X) (B : Y → Y) : Prop :=
  ∀ y, A (V y) = V (B y)

def iterate {X : Type} (f : X → X) : Nat → X → X
  | 0, x => x
  | n + 1, x => f (iterate f n x)

theorem composition {X Y : Type} {V : Y → X} {A C : X → X} {B D : Y → Y}
    (hA : Intertwines V A B) (hC : Intertwines V C D) :
    Intertwines V (fun x => C (A x)) (fun y => D (B y)) := by
  intro y
  change C (A (V y)) = V (D (B y))
  rw [hA y, hC (B y)]

theorem powers {X Y : Type} {V : Y → X} {A : X → X} {B : Y → Y}
    (h : Intertwines V A B) (n : Nat) :
    Intertwines V (iterate A n) (iterate B n) := by
  intro y
  induction n with
  | zero => rfl
  | succ n ih =>
    simp only [iterate]
    rw [ih, h]

theorem unique_reduction {X Y : Type} {V : Y → X} {A : X → X} {B D : Y → Y}
    (injective : ∀ a b, V a = V b → a = b)
    (hB : Intertwines V A B) (hD : Intertwines V A D) : B = D := by
  funext y
  exact injective (B y) (D y) ((hB y).symm.trans (hD y))

theorem symmetry_transport {X Y : Type} {V : Y → X} {A : X → X} {B : Y → Y}
    (S T : X → X) (leftInverse : ∀ x, T (S x) = x)
    (h : Intertwines V A B) :
    Intertwines (fun y => S (V y)) (fun x => S (A (T x))) B := by
  intro y
  change S (A (T (S (V y)))) = S (V (B y))
  rw [leftInverse, h]

def steps {X : Type} (A : Nat → X → X) : Nat → X → X
  | 0, x => x
  | n + 1, x => A n (steps A n x)

/- Moving frames require a bridge at every boundary, not equal dimensions alone. -/
theorem compatible_segments {X Y : Type}
    (V : Nat → Y → X) (A : Nat → X → X) (B : Nat → Y → Y)
    (bridge : ∀ j y, A j (V j y) = V (j + 1) (B j y)) :
    ∀ n y, steps A n (V 0 y) = V n (steps B n y) := by
  intro n y
  induction n with
  | zero => rfl
  | succ n ih =>
    simp only [steps]
    rw [ih, bridge]

def descends {X : Type} (s : Setoid X) (A : X → X) : Prop :=
  ∀ x y, s.r x y → s.r (A x) (A y)

def quotientStep {X : Type} (s : Setoid X) (A : X → X) (h : descends s A) :
    Quotient s → Quotient s :=
  Quotient.lift (fun x => Quotient.mk s (A x))
    (fun x y hxy => Quotient.sound (h x y hxy))

theorem quotient_step_commutes {X : Type} (s : Setoid X) (A : X → X)
    (h : descends s A) (x : X) :
    quotientStep s A h (Quotient.mk s x) = Quotient.mk s (A x) := rfl

theorem stable_composition {X : Type} (s : Setoid X) {A B : X → X}
    (hA : descends s A) (hB : descends s B) :
    descends s (fun x => B (A x)) := by
  intro x y h
  exact hB (A x) (A y) (hA x y h)

theorem stable_powers {X : Type} (s : Setoid X) {A : X → X}
    (hA : descends s A) (n : Nat) : descends s (iterate A n) := by
  intro x y h
  induction n with
  | zero => exact h
  | succ n ih => exact hA _ _ ih

#print axioms composition
#print axioms powers
#print axioms unique_reduction
#print axioms symmetry_transport
#print axioms compatible_segments
#print axioms quotient_step_commutes
#print axioms stable_composition
#print axioms stable_powers

end CertifiedFold
