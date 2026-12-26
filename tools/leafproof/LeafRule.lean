import Init

/-!
The integer numerator of the thresholded logit is a + 2*b*r + c*s.
A nonempty cell with s worlds on n names has r = s - n repeated names.
Each name occurs at most M times. No statistical assumptions are needed.
-/

namespace ProbeFork.Leaf

structure Rule where
  a : Int
  b : Int
  c : Int

def Rule.logit (u : Rule) (s r : Int) := u.a + 2*u.b*r + u.c*s

def Rule.Correct (u : Rule) (M : Int) : Prop :=
  ∀ s n : Int, 1 ≤ n → n ≤ s → s ≤ M*n → (0 < u.logit s (s-n) ↔ n = 1)

def Rule.Four (u : Rule) (M : Int) : Prop :=
  0 < u.logit 1 0 ∧ 0 < u.logit M (M-1) ∧
  u.logit 2 0 ≤ 0 ∧ u.logit (2*M) (2*M-2) ≤ 0

def Rule.slope (u : Rule) := 2*u.b + u.c
private def atCap (u : Rule) (M : Int) := u.slope*M - 2*u.b

private theorem linear (u : Rule) (s n : Int) :
    u.logit s (s-n) = u.a + u.slope*s - 2*u.b*n := by
  unfold Rule.logit Rule.slope
  rw [Int.mul_sub, Int.add_mul]
  omega

/-- A single name contributes a value between its one-copy and M-copy values. -/
private theorem endpoint (u : Rule) (M n : Int) :
    u.logit (M*n) (M*n-n) = u.a + atCap u M * n := by
  rw [linear, ← Int.mul_assoc]
  unfold atCap
  rw [Int.sub_mul]
  omega

private theorem four_ends (u : Rule) (M : Int) :
    u.Four M ↔
    0 < u.a + u.c ∧ 0 < u.a + atCap u M ∧
    u.a + 2*u.c ≤ 0 ∧ u.a + 2*atCap u M ≤ 0 := by
  have end1 := endpoint u M 1
  have end2 := endpoint u M 2
  rw [Int.mul_one, Int.mul_one] at end1
  rw [Int.mul_comm M 2, Int.mul_comm _ 2] at end2
  have start1 : u.logit 1 0 = u.a + u.c := by simp [Rule.logit]
  have start2 : u.logit 2 0 = u.a + 2*u.c := by
    simp [Rule.logit, Int.mul_comm u.c 2]
  rw [Rule.Four, end1, end2, start1, start2]

private theorem two_enough {a w n : Int}
    (one : 0 < a+w) (two : a+2*w ≤ 0) (many : 2 ≤ n) : a+w*n ≤ 0 := by
  have h := Int.mul_le_mul_of_nonpos_left (show w ≤ 0 by omega) many
  rw [Int.mul_comm w 2] at h
  omega

theorem four_exact (u : Rule) {M : Int} (hM : 1 ≤ M) : u.Correct M ↔ u.Four M := by
  constructor
  · intro ok
    have one := (ok 1 1 (by decide) (by decide) (by rw [Int.mul_one]; exact hM)).mpr rfl
    have top := (ok M 1 (by decide) hM (by rw [Int.mul_one]; exact Int.le_refl _)).mpr rfl
    have two := ok 2 2 (by decide) (by decide) (by omega)
    have upper := ok (2*M) 2 (by decide) (by omega) (by rw [Int.mul_comm M 2]; exact Int.le_refl _)
    unfold Rule.Four
    change 0 < u.logit 1 0 at one
    change 0 < u.logit 2 0 ↔ (2 : Int) = 1 at two
    omega
  · intro pass s n hn lo hi
    obtain ⟨start1, end1, start2, end2⟩ := (four_ends u M).mp pass
    rw [linear]
    have first : u.slope*n - 2*u.b*n = u.c*n := by
      rw [Rule.slope, Int.add_mul]
      omega
    have last : u.slope*(M*n) - 2*u.b*n = atCap u M * n := by
      rw [← Int.mul_assoc, atCap, Int.sub_mul]
    have bounds :
        (u.c*n ≤ u.slope*s - 2*u.b*n ∧ u.slope*s - 2*u.b*n ≤ atCap u M * n) ∨
        (atCap u M * n ≤ u.slope*s - 2*u.b*n ∧ u.slope*s - 2*u.b*n ≤ u.c*n) := by
      rcases Int.le_total 0 u.slope with h | h
      · have x := Int.mul_le_mul_of_nonneg_left lo h
        have y := Int.mul_le_mul_of_nonneg_left hi h
        left
        omega
      · have x := Int.mul_le_mul_of_nonpos_left h lo
        have y := Int.mul_le_mul_of_nonpos_left h hi
        right
        omega
    by_cases one : n = 1
    · subst n
      simp only [Int.mul_one] at bounds ⊢
      exact iff_true_intro (by omega)
    · have xs := two_enough start1 start2 (show 2 ≤ n by omega)
      have ys := two_enough end1 end2 (show 2 ≤ n by omega)
      omega


/-- None means every positive cap works. A zero limit rejects even M = 1. -/
def Rule.limit (u : Rule) : Option Int :=
  if 0 < u.a + u.c ∧ u.a + 2*u.c ≤ 0 then
    if 0 < u.slope then some ((4*u.b-u.a) / (2*u.slope))
    else if u.slope < 0 then some ((u.a-2*u.b-1) / (-u.slope))
    else none
  else some 0

theorem limit_exact (u : Rule) {M : Int} (hM : 1 ≤ M) :
    u.Correct M ↔ (match u.limit with | none => True | some k => M ≤ k) := by
  rw [four_exact u hM, four_ends]
  unfold Rule.limit
  by_cases ok : 0 < u.a + u.c ∧ u.a + 2*u.c ≤ 0
  · rw [ite_eq_left ok]
    have base : u.slope - 2*u.b = u.c := by rw [Rule.slope]; omega
    unfold atCap
    by_cases hd : 0 < u.slope
    · rw [ite_eq_left hd]
      change _ ↔ M ≤ (4*u.b-u.a) / (2*u.slope)
      rw [Int.le_ediv_iff_mul_le (by omega), Int.mul_comm M, Int.mul_assoc 2]
      have h := Int.mul_le_mul_of_nonneg_left hM (Int.le_of_lt hd)
      rw [Int.mul_one] at h
      omega
    · rw [ite_eq_right hd]
      by_cases neg : u.slope < 0
      · rw [ite_eq_left neg]
        change _ ↔ M ≤ (u.a-2*u.b-1)/(-u.slope)
        rw [Int.le_ediv_iff_mul_le (by omega), Int.mul_comm M, Int.neg_mul]
        have h := Int.mul_le_mul_of_nonpos_left (Int.le_of_lt neg) hM
        rw [Int.mul_one] at h
        omega
      · rw [ite_eq_right neg]
        have d : u.slope = 0 := by omega
        rw [d, Int.zero_mul]
        exact iff_true_intro (by omega)
  · rw [ite_eq_right ok]
    change _ ↔ M ≤ 0
    omega

theorem unbounded (u : Rule) :
    (∀ M : Int, 1 ≤ M → u.Correct M) ↔
      (0 < u.a + u.c ∧ u.a + 2*u.c ≤ 0 ∧ 2*u.b + u.c = 0) := by
  constructor
  · intro all
    have eq : u.limit = none := by
      cases h : u.limit with
      | none => rfl
      | some k =>
        let n := max k 0 + 1
        have hn : 1 ≤ n := by unfold n; omega
        have bound := (limit_exact u hn).mp (all n hn)
        rw [h] at bound
        change n ≤ k at bound
        unfold n at bound
        omega
    unfold Rule.limit at eq
    split at eq
    · split at eq
      · contradiction
      · split at eq
        · contradiction
        · change _ ∧ _ ∧ u.slope = 0
          omega
    · contradiction
  · rintro ⟨one,two,d⟩ M hM
    have ok : u.limit = none := by simp [Rule.limit, Rule.slope, one, two, d]
    rw [limit_exact u hM, ok]
    trivial

end ProbeFork.Leaf
