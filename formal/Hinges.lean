import Balanced

/-!
A finite form of convex order. For equal total mass, domination at every
integer threshold implies domination for every discrete convex cell cost.
The shift peels off the first linear segment and lowers each size by one.
-/

namespace ProbeFork

open Lean.Grind Std
open AddCommMonoid AddCommGroup NatModule OrderedAdd

variable {A : Type} [IntModule A]

private def shrink (xs : List Nat) := xs.map (· - 1)
private def shift (F : Nat → A) (n : Nat) : A := F (n+1) - (n+1) • F 1

private theorem shrink_excess (z : Nat) (xs : List Nat) :
    excess z (shrink xs) = excess (z+1) xs := by
  simp [shrink, excess, Function.comp_def, Nat.sub_sub, Nat.add_comm]

private theorem shift_difference (F : Nat → A) (n : Nat) :
    shift F (n+1) - shift F n = F (n+2) - F (n+1) - F 1 := by
  unfold shift
  rw [add_one_nsmul (n+1)]
  grind

variable [LE A] [LT A] [IsLinearOrder A] [LawfulOrderLT A] [OrderedAdd A]
  {F : Nat → A}

private theorem shift_convex (hf : Convex F) : Convex (shift F) := by
  constructor
  · unfold shift
    rw [Nat.zero_add, one_nsmul, sub_self]
  · intro i j h
    rw [shift_difference, shift_difference]
    have := hf.2 (i+1) (j+1) (Nat.succ_le_succ h)
    grind

private theorem shift_nonneg (hf : Convex F) : 0 ≤ shift F 1 := by
  have h := shift_difference F 0
  have hz := (shift_convex hf).1
  have hm := hf.2 0 1 (by decide)
  have := hf.1
  grind

private theorem cost_shift (hf : Convex F) (xs : List Nat) :
    cost F xs = xs.sum • F 1 + cost (shift F) (shrink xs) := by
  induction xs with
  | nil => simp [cost, shrink, zero_nsmul, zero_add]
  | cons n ns ih =>
    have one : F n = n • F 1 + shift F (n-1) := by
      cases n with
      | zero => simp [hf.1, (shift_convex hf).1, zero_nsmul, zero_add]
      | succ n =>
        rw [Nat.add_sub_cancel, shift]
        grind
    have he : shrink (n :: ns) = (n-1) :: shrink ns := rfl
    rw [cost, he, cost, List.sum_cons, add_nsmul, ih]
    grind

omit [LT A] [IsLinearOrder A] [LawfulOrderLT A] [OrderedAdd A] in
private theorem cost_zero (hf : Convex F) {xs : List Nat} (hx : ∀ n ∈ xs, n ≤ 0) :
    cost F xs = 0 := by
  induction xs with
  | nil => rfl
  | cons n ns ih =>
    have hn := Nat.eq_zero_of_le_zero (hx n List.mem_cons_self)
    rw [cost, hn, hf.1, zero_add]
    exact ih (fun i hi => hx i (List.mem_cons_of_mem _ hi))

private theorem shrink_bound {xs : List Nat} {b : Nat} (hx : ∀ n ∈ xs, n ≤ b+1) :
    ∀ n ∈ shrink xs, n ≤ b := by
  intro n hn
  obtain ⟨i,hi,rfl⟩ := List.mem_map.mp hn
  have := hx i hi
  omega

private theorem hinges_aux (b : Nat) (hf : Convex F) {xs ys : List Nat}
    (hx : ∀ n ∈ xs, n ≤ b) (hy : ∀ n ∈ ys, n ≤ b)
    (hs : xs.sum = ys.sum ∨ 0 ≤ F 1)
    (h : ∀ z, excess z xs ≤ excess z ys) : cost F xs ≤ cost F ys := by
  induction b generalizing F xs ys with
  | zero =>
    rw [cost_zero hf hx, cost_zero hf hy]
    exact le_refl _
  | succ b ih =>
    rw [cost_shift hf xs, cost_shift hf ys]
    apply add_le_add
    · rcases hs with he | h₁
      · rw [he]
        exact le_refl _
      · have hl : xs.sum ≤ ys.sum := by simpa [excess] using h 0
        exact nsmul_le_nsmul_of_le_of_le_of_nonneg hl (le_refl _) h₁
    · apply ih (shift_convex hf) (shrink_bound hx) (shrink_bound hy) (.inr (shift_nonneg hf))
      intro z
      rw [shrink_excess, shrink_excess]
      exact h _

theorem cost_of_hinges (hf : Convex F) {xs ys : List Nat} (hs : xs.sum = ys.sum)
    (h : ∀ z, excess z xs ≤ excess z ys) : cost F xs ≤ cost F ys := by
  have member (us : List Nat) : ∀ n ∈ us, n ≤ us.sum := by
    induction us with
    | nil => intro n hn; cases hn
    | cons x us ih =>
      intro n hn
      rw [List.sum_cons]
      rcases List.mem_cons.mp hn with rfl | hm
      · omega
      · have := ih n hm
        omega
  exact hinges_aux ys.sum hf (hs ▸ member xs) (member ys) (.inl hs) h

end ProbeFork
