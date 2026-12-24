import BoundGap

/-!
Weight the successes of a reference tree more heavily than its other rows.
If the unweighted optimum attains the ratio two then the most that B can
earn is forced by the resulting lower and upper bounds.
-/

namespace ProbeFork.NamedBound

open Rows Lean.Grind Std
open AddCommMonoid NatModule OrderedAdd

variable {Q R M : Type} [NatModule M] {T U : Table Q R} {rs : List R}
  {e : Q} {old : List Q} {b t : Nat} {tree : Tree Q}
  {lo hi : M} {w : R → M}

private theorem masked (rs : List R) (p : R → Bool) (v : M) :
    mass rs (fun x => if p x then v else 0) =
    mass rs (fun x => if p x then (1 : Nat) else 0) • v := by
  induction rs with
  | nil =>
    change 0 = (0 : Nat) • v
    rw [zero_nsmul]
  | cons x xs ih =>
    rw [mass_cons, mass_cons, ih, add_nsmul]
    split
    · rw [one_nsmul]
    · rw [zero_nsmul]

private theorem win_mass (T : Table Q R) (rs : List R) (tree : Tree Q) (v : M) :
    mass rs (fun x => if hit T rs x tree then v else 0) = score T rs tree • v := by
  rw [← unit_earned]
  exact masked _ _ _

private theorem price_total (hw : ∀ x ∈ rs, w x = if hit T rs x tree then hi else lo) :
    mass rs w = score T rs tree • hi + (rs.length - score T rs tree) • lo := by
  let miss (x : R) := !(hit T rs x tree)
  let count := mass rs (fun x => if miss x then (1 : Nat) else 0)
  have sum : count + score T rs tree = rs.length := by
    unfold count
    rw [← unit_earned, earned, ← mass_add]
    calc
      _ = mass rs (fun _ => (1 : Nat)) := by
        apply mass_congr
        intro x _
        unfold miss
        cases hit T rs x tree <;> rfl
      _ = rs.length := by rw [mass_const]; exact Nat.mul_one _
  calc
    mass rs w = mass rs (fun x => if hit T rs x tree then hi else 0) +
        mass rs (fun x => if miss x then lo else 0) := by
      rw [← mass_add]
      apply mass_congr
      intro x hx
      rw [hw x hx]
      unfold miss
      cases hit T rs x tree <;> simp [zero_add, add_zero]
    _ = score T rs tree • hi + (rs.length - score T rs tree) • lo := by
      rw [win_mass, masked, show rs.length - score T rs tree = count by omega]

variable [DecidableEq Q] [LE M] [IsLinearOrder M] [OrderedAdd M]

theorem weight_plan (nd : rs.Nodup) (same : Shared T U old) (names : Named T U rs (e :: old))
    (a : Optimum T rs (e :: old) b (2*t)) (c : Optimum U rs (e :: old) b t)
    (fit : Fits (e :: old) b tree) (top : score T rs tree = 2*t)
    (nn : 0 ≤ lo) (order : lo ≤ hi)
    (hw : ∀ x ∈ rs, w x = if hit T rs x tree then hi else lo) :
    mass rs w = (2*t) • hi + (rs.length - 2*t) • lo ∧
    WeightedOptimum T rs w (e :: old) b ((2*t) • hi) ∧
    WeightedOptimum U rs w (e :: old) b (t • hi) := by
  have priced : ∀ x ∈ rs, 0 ≤ w x ∧ w x ≤ hi := by
    intro x hx
    rw [hw x hx]
    split
    · exact ⟨le_trans nn order, le_refl _⟩
    · exact ⟨nn,order⟩
  have cap (V : Table Q R) (u : Tree Q) :
      earned V rs w u ≤ score V rs u • hi := by
    rw [← win_mass]
    apply mass_mono
    intro x hx
    split
    · exact (priced x hx).2
    · exact le_refl _
  have ha : WeightedOptimum T rs w (e :: old) b ((2*t) • hi) := by
    constructor
    · exact fun u hu => le_trans (cap T u)
        (nsmul_le_nsmul_of_le_of_le_of_nonneg (a.1 u hu) (le_refl _) (le_trans nn order))
    · refine ⟨tree, fit, ?_⟩
      calc
        earned T rs w tree = mass rs (fun x => if hit T rs x tree then hi else 0) := by
          apply mass_congr
          intro x hx
          rw [hw x hx]
          split <;> rfl
        _ = (2*t) • hi := by rw [win_mass, top]
  obtain ⟨v,hv⟩ := weighted_attained U rs w (e :: old) b
  obtain ⟨u,hu,eq⟩ := hv.2
  have upper : v ≤ t • hi := eq ▸ le_trans (cap U u)
    (nsmul_le_nsmul_of_le_of_le_of_nonneg (c.1 u hu) (le_refl _) (le_trans nn order))
  have lower := (weighted_replacements nd names (outside_single same) (d := 1) (Nat.le_refl _)
    (fun x hx => (priced x hx).1) ha hv).1
  change (2*t) • hi ≤ (2 : Nat) • v at lower
  rw [Nat.two_mul, add_nsmul, show (2 : Nat) = 1+1 by rfl, add_nsmul, one_nsmul] at lower
  have value := le_antisymm upper ((add_le_left_iff (t • hi)).mpr
    (le_trans lower (add_le_right v upper)))
  have total := price_total hw
  rw [top] at total
  exact ⟨total,ha,value ▸ hv⟩

end ProbeFork.NamedBound
