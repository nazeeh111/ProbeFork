import LeafRule

/-!
A correctness test can ask for the sign on any legal cell.
The four boundary cells are the unique minimal complete set of such tests.
When M = 1, they reduce to two distinct cells.
-/

namespace ProbeFork.Leaf

/-- A set of probes, indexed by worlds and names. Only legal cells are tested. -/
def Sufficient (M : Int) (P : Int → Int → Prop) : Prop :=
  ∀ u : Rule, (∀ s n : Int, 1 ≤ n → n ≤ s → s ≤ M*n → P s n →
    (0 < u.logit s (s-n) ↔ n = 1)) → u.Correct M

/-- An isolated error at (s,n) forces that test to be present. -/
private theorem must {M : Int} {P : Int → Int → Prop} (h : Sufficient M P)
    (s n : Int) (hn : 1 ≤ n) (lo : n ≤ s) (hi : s ≤ M*n) (u : Rule)
    (mistake : ∀ x y : Int, 1 ≤ y → y ≤ x → x ≤ M*y →
      ((0 < u.logit x (x-y) ↔ y = 1) ↔ ¬(x = s ∧ y = n))) : P s n := by
  apply Classical.byContradiction
  intro no
  have ok := h u (fun x y hy l hxy test =>
    (mistake x y hy l hxy).mpr (by rintro ⟨rfl,rfl⟩; exact no test))
  exact (mistake s n hn lo hi).mp (ok s n hn lo hi) ⟨rfl, rfl⟩

private theorem grouped (u : Rule) (s n : Int) :
    u.logit s (s-n) = u.a + u.c*n + u.slope*(s-n) := by
  rw [Rule.logit, Rule.slope, Int.add_mul, Int.mul_sub u.c]
  omega

private theorem range_of_mul {k n : Int} (hk : 0 ≤ k) :
    (n = 1 → k*n = k) ∧ (n = 2 → k*n = 2*k) ∧ (3 ≤ n → 3*k ≤ k*n) := by
  refine ⟨fun e => by rw [e, Int.mul_one], fun e => by rw [e, Int.mul_comm k], ?_⟩
  intro h
  rw [Int.mul_comm 3]
  exact Int.mul_le_mul_of_nonneg_left h hk

private theorem required {M : Int} (hM : 1 ≤ M)
    {P : Int → Int → Prop} (h : Sufficient M P) :
    P 1 1 ∧ P M 1 ∧ P 2 2 ∧ P (2*M) 2 := by
  let k := M-1
  have hk : 0 ≤ k := by unfold k; omega
  have km : k = M-1 := rfl
  have bound (s n : Int) (hi : s ≤ M*n) : s-n ≤ k*n := by
    rw [km, Int.sub_mul, Int.one_mul]
    omega
  refine ⟨?_, ?_, ?_, ?_⟩
  · apply must h 1 1 (by decide) (by decide) (by omega) ⟨4*k,2*k+1,-(4*k)⟩
    intro x y _ l hi
    have ran := range_of_mul (n:=y) hk
    have top := bound x y hi
    rw [grouped, show Rule.slope ⟨4*k,2*k+1,-(4*k)⟩ = 2 by
      simp only [Rule.slope]; omega]
    simp only [Int.neg_mul, Int.mul_assoc]
    omega
  · apply must h M 1 (by decide) hM (by omega) ⟨4*k,k-1,-(2*k)⟩
    intro x y _ l hi
    have ran := range_of_mul (n:=y) hk
    have top := bound x y hi
    rw [grouped, show Rule.slope ⟨4*k,k-1,-(2*k)⟩ = -2 by
      simp only [Rule.slope]; omega]
    simp only [Int.neg_mul, Int.mul_assoc]
    omega
  · apply must h 2 2 (by decide) (by decide) (by omega) ⟨4*k+3,k,-(2*k+1)⟩
    intro x y _ l hi
    have ran := range_of_mul (n:=y) hk
    have top := bound x y hi
    rw [grouped, show Rule.slope ⟨4*k+3,k,-(2*k+1)⟩ = -1 by
      simp only [Rule.slope]; omega]
    simp only [Int.neg_mul, Int.add_mul, Int.mul_assoc, Int.one_mul]
    omega
  · apply must h (2*M) 2 (by decide) (by omega) (by omega) ⟨2*k+3,k+1,-(2*k+1)⟩
    intro x y _ l hi
    have ran := range_of_mul (n:=y) hk
    have top := bound x y hi
    rw [grouped, show Rule.slope ⟨2*k+3,k+1,-(2*k+1)⟩ = 1 by
      simp only [Rule.slope]; omega]
    simp only [Int.neg_mul, Int.add_mul, Int.mul_assoc, Int.one_mul]
    omega

theorem sufficient_iff {M : Int} (hM : 1 ≤ M) (P : Int → Int → Prop) :
    Sufficient M P ↔ P 1 1 ∧ P M 1 ∧ P 2 2 ∧ P (2*M) 2 := by
  refine ⟨required hM, ?_⟩
  rintro ⟨p1,pM,p2,p2M⟩ u pass
  apply (four_exact u hM).mpr
  have a := (pass 1 1 (by decide) (by decide) (by omega) p1).mpr rfl
  have b := (pass M 1 (by decide) hM (by omega) pM).mpr rfl
  have c := pass 2 2 (by decide) (by decide) (by omega) p2
  have d := pass (2*M) 2 (by decide) (by omega) (by omega) p2M
  change 0 < u.logit 1 0 at a
  change 0 < u.logit 2 0 ↔ (2 : Int) = 1 at c
  unfold Rule.Four
  omega

end ProbeFork.Leaf
