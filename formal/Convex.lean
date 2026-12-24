import Shape

/-!
A two-segment lower bound for every discrete convex cell cost with F(0)=0.
At sizes one, two and three the bound is exact. The scalars form any
linearly ordered additive group with integer scaling. No analytic library
or floating-point approximation is involved.
-/

namespace ProbeFork

open Lean.Grind Std
open AddCommMonoid AddCommGroup NatModule OrderedAdd

variable {A : Type} [IntModule A]

def cost (F : Nat → A) : List Nat → A
  | [] => 0
  | n :: ns => F n + cost F ns

theorem cost_append (F : Nat → A) (xs ys : List Nat) :
    cost F (xs ++ ys) = cost F xs + cost F ys := by
  induction xs with
  | nil => rw [List.nil_append, cost, zero_add]
  | cons x xs ih => rw [List.cons_append, cost, cost, ih, add_assoc]

theorem cost_perm (F : Nat → A) {xs ys : List Nat} (hp : xs.Perm ys) :
    cost F xs = cost F ys := by
  induction hp with
  | nil => rfl
  | cons _ _ ih => rw [cost, cost, ih]
  | swap x y zs => simp only [cost, add_left_comm]
  | trans _ _ h₁ h₂ => exact h₁.trans h₂

theorem cost_copies (F : Nat → A) (xs : List Nat) (d : Nat) :
    cost F (copies xs d) = (2^d : Nat) • cost F xs := by
  induction d with
  | zero => rw [copies, Nat.pow_zero, one_nsmul]
  | succ d ih => rw [copies, cost_append, ih, Nat.pow_succ, Nat.mul_two, add_nsmul]

def slope (F : Nat → A) : A := F 2 - F 1
def bend (F : Nat → A) : A := F 3 - F 2 - slope F
private def intercept (F : Nat → A) : A := F 1 - slope F

private def line (F : Nat → A) (n : Nat) : A :=
  intercept F + n • slope F + (n - 2) • bend F

variable [LE A] [LT A] [IsLinearOrder A] [LawfulOrderLT A] [OrderedAdd A]

def Convex (F : Nat → A) : Prop :=
  F 0 = 0 ∧ ∀ i j : Nat, i ≤ j → F (i+1) - F i ≤ F (j+1) - F j

omit [LE A] [LT A] [IsLinearOrder A] [LawfulOrderLT A] [OrderedAdd A] in
private theorem line_exact (F : Nat → A) {n : Nat} (hn : n = 1 ∨ n = 2 ∨ n = 3) :
    line F n = F n := by
  have twice (a : A) : (2 : Nat) • a = a + a := by
    rw [show (2 : Nat) = 1+1 by rfl, add_nsmul, one_nsmul]
  have thrice (a : A) : (3 : Nat) • a = (a+a)+a := by
    rw [show (3 : Nat) = 2+1 by rfl, add_nsmul, twice, one_nsmul]
  rcases hn with rfl | rfl | rfl <;>
    simp [line, intercept, bend, slope, zero_nsmul, one_nsmul, twice, thrice] <;> grind

private theorem signs {F : Nat → A} (hf : Convex F) :
    intercept F ≤ 0 ∧ 0 ≤ bend F := by
  have h₀ := hf.1
  have h₁ := hf.2 0 1 (by decide)
  have h₂ := hf.2 1 2 (by decide)
  unfold intercept bend slope
  grind

private theorem line_lower {F : Nat → A} (hf : Convex F) (n : Nat) : line F n ≤ F n := by
  match n with
  | 0 =>
    simp only [line, Nat.zero_sub, zero_nsmul, add_zero, hf.1]
    exact (signs hf).1
  | 1 =>
    rw [line_exact F (.inl rfl)]
    exact le_refl _
  | m+2 =>
    induction m with
    | zero =>
      rw [line_exact F (.inr (.inl rfl))]
      exact le_refl _
    | succ m ih =>
      have hd : line F (m+2+1) = line F (m+2) + (F 3 - F 2) := by
        unfold line
        rw [show m+2+1-2 = m+2-2+1 by omega,
          add_one_nsmul (m+2), add_one_nsmul (m+2-2)]
        unfold bend
        grind
      have hm := hf.2 2 (m+2) (by omega)
      rw [hd]
      grind

omit [LE A] [LT A] [IsLinearOrder A] [LawfulOrderLT A] [OrderedAdd A] in
private theorem line_cost (F : Nat → A) (xs : List Nat) :
    cost (line F) xs =
      xs.length • intercept F + xs.sum • slope F + excess 2 xs • bend F := by
  induction xs with
  | nil => simp [cost, excess, zero_nsmul, zero_add]
  | cons n ns ih =>
    have e : excess 2 (n :: ns) = (n - 2) + excess 2 ns := by
      simp [excess]
    rw [cost, ih, List.length_cons, List.sum_cons, e]
    simp only [line, add_nsmul, one_nsmul]
    grind

private theorem traced {F : Nat → A} (hf : Convex F) (xs : List Nat) :
    cost (line F) xs ≤ cost F xs := by
  induction xs with
  | nil => exact le_refl _
  | cons n ns ih => exact add_le_add (line_lower hf n) ih

/-- All discrete convex sums are minimized by any feasible reference profile
    with the stated envelope comparison against every feasible profile. -/
theorem Envelope.convex {p xs : List Nat} (h : Envelope p xs)
    {F : Nat → A} (hf : Convex F) : cost F p ≤ cost F xs := by
  have exactCost (ys : List Nat) (hy : ∀ n ∈ ys, n = 1 ∨ n = 2 ∨ n = 3) :
      cost F ys = cost (line F) ys := by
    induction ys with
    | nil => rfl
    | cons n ns ih =>
      rw [cost, cost, line_exact F (hy n List.mem_cons_self)]
      exact congrArg (F n + ·) (ih (fun z hz => hy z (List.mem_cons_of_mem n hz)))
  rw [exactCost p h.small]
  apply le_trans _ (traced hf xs)
  rw [line_cost, line_cost, h.mass]
  have hc : p.length • intercept F ≤ xs.length • intercept F := by
    obtain ⟨m, hm⟩ := Nat.exists_eq_add_of_le h.cells
    rw [hm, add_nsmul]
    have hn := nsmul_le_nsmul (k := m) (signs hf).1
    rw [nsmul_zero] at hn
    grind
  exact add_le_add (add_le_left hc _)
    (nsmul_le_nsmul_of_le_of_le_of_nonneg h.tail (le_refl _) (signs hf).2)

end ProbeFork
