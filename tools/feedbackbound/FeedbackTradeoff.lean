import FeedbackValue

/-!
Separate the gains from learning which tests split a cell and learning
the exact counts. With labeled laws matched through order k, only the
last purchase at budget k+1 can exploit either disclosure.
-/

namespace ProbeFork.Feedback

variable {Q R : Type} {T U : Table Q R} {xs ys : List R} {menu : List Q}

private theorem small_score {x y z w : Nat} (size : x+y = z+w) (small : x+y ≤ 3)
    (agree : (0 < x ∧ 0 < y) ↔ (0 < z ∧ 0 < w)) :
    (if x = 1 then 1 else 0) + (if y = 1 then 1 else 0) =
    (if z = 1 then 1 else 0) + (if w = 1 then 1 else 0) := by
  split <;> split <;> split <;> split <;> omega

variable [DecidableEq Q]

/-- Two equally small cells with the same mask score every final
query identically. This includes stops and constant measurements. -/
theorem small_agree (same : SameMask T U xs ys menu) (size : xs.length = ys.length)
    (small : xs.length ≤ 3) {t : Tree Q} (fit : Fits menu 1 t) :
    score T xs t = score U ys t := by
  cases fit with
  | stop => simp [score,singleton,size]
  | @ask _ _ q l r hq left right =>
    cases left
    cases right
    have a := length_split T xs q
    have b := length_split U ys q
    simp only [score,singleton]
    exact small_score (by omega) (by omega) (same q hq)

/-- With at most three names a split mask is as useful on the last
purchase as knowing the setting itself. -/
theorem small_mask (T U : Table Q R) (menu : List Q)
    (size : xs.length = ys.length) (small : xs.length ≤ 3) :
    value .mask T U xs ys menu 1 = value .known T U xs ys menu 1 := by
  rw [value_known]
  by_cases h : Blind .mask T U xs ys menu
  · apply Nat.le_antisymm (le_informed _ _ _ _ _ _ _)
    obtain ⟨t,ht,et⟩ := bellman_attained T xs menu 1
    obtain ⟨u,hu,eu⟩ := bellman_attained U ys menu 1
    have l := (common .mask T U xs ys ht).le_value
    have r := (common .mask T U xs ys hu).le_value
    rw [← small_agree h size small ht] at l
    rw [small_agree h size small hu] at r
    omega
  · exact value_reveal h _

/-- With four or more names a final binary test can earn at most one.
The unconditional bound is two. -/
theorem last_capacity (T : Table Q R) (xs : List R) (menu : List Q) :
    bellman T xs menu 1 ≤ 2 ∧ (4 ≤ xs.length → bellman T xs menu 1 ≤ 1) := by
  obtain ⟨t,ht,top⟩ := bellman_attained T xs menu 1
  rw [← top]
  cases ht with
  | stop => simp only [score,singleton]; split <;> omega
  | @ask _ _ q l r hq left right =>
    cases left
    cases right
    have := length_split T xs q
    simp only [score,singleton]
    split <;> split <;> omega

/-- The price of the two kinds of extra information in one final cell.
The second inequality charges the gain to a single available prefix. -/
theorem last_tradeoff (T U : Table Q R) (menu : List Q) (size : xs.length = ys.length) :
    let r := value .raw T U xs ys menu 1
    let m := value .mask T U xs ys menu 1
    let c := value .counts T U xs ys menu 1
    4*c ≤ r + 3*m + xs.length ∧ 2*c ≤ r + m + 2 := by
  have ord := ordered T U xs ys menu 1
  obtain ⟨t,ht,et⟩ := bellman_attained T xs menu 1
  obtain ⟨u,hu,eu⟩ := bellman_attained U ys menu 1
  have l := (raw_exact T U xs ys menu 1).1 t ht
  have r := (raw_exact T U xs ys menu 1).1 u hu
  have capT := last_capacity T xs menu
  have capU := last_capacity U ys menu
  have totalT := bellman_le_rows T xs menu 1
  have totalU := bellman_le_rows U ys menu 1
  rw [value_known] at ord
  by_cases small : xs.length ≤ 3
  · have exactMask := small_mask T U menu size small
    rw [value_known] at exactMask
    omega
  · omega

/-- Two sharp inequalities at the first unmatched deadline. No
single-column, named-diagnosis or full-word hypothesis is used. -/
theorem tradeoff {k : Nat} (matchLaw : ∀ j ≤ k, SameCounts T U xs ys menu j) :
    let r := value .raw T U xs ys menu (k+1)
    let m := value .mask T U xs ys menu (k+1)
    let c := value .counts T U xs ys menu (k+1)
    4*c ≤ r + 3*m + xs.length ∧ 2*c ≤ r + m + 2*2^k := by
  induction k generalizing xs ys menu with
  | zero => exact last_tradeoff _ _ _ (matchLaw 0 (Nat.le_refl _) [] trivial rfl)
  | succ k ih =>
    have blind : Blind .counts T U xs ys menu :=
      fun q hq i => matchLaw 1 (by omega) [(q,i)] ⟨hq,trivial⟩ rfl
    dsimp only
    rw [value_blind blind]
    rcases best_cases (singleton xs + singleton ys) (opening .counts T U xs ys menu (k+1))
      menu with stopped | ⟨q,hq,top⟩
    · rw [stopped]
      have raw := (raw_exact T U xs ys menu (k+1+1)).1 .stop .stop
      have ord := (ordered T U xs ys menu (k+1+1)).1
      rw [score,score] at raw
      omega
    · have side (i : Bool) := ih (xs := keep T xs q i) (ys := keep U ys q i)
        (menu := menu.erase q) (fun j hj => (matchLaw (j+1) (Nat.succ_le_succ hj)).after hq i)
      have lo := side false
      have hi := side true
      have raw := opening_le .raw T U xs ys (k+1) hq
      have mask := opening_le .mask T U xs ys (k+1) hq
      have total := length_split T xs q
      rw [top,Nat.pow_succ]
      unfold opening at raw mask ⊢
      omega

/-- Marginal success from exact counts beyond a split mask. -/
theorem counts_over_mask {k : Nat} (matchLaw : ∀ j ≤ k, SameCounts T U xs ys menu j) :
    let gain := value .counts T U xs ys menu (k+1) - value .mask T U xs ys menu (k+1)
    4*gain ≤ xs.length ∧ gain ≤ 2^k := by
  have ord := ordered T U xs ys menu (k+1)
  have bounds := tradeoff matchLaw
  omega

end ProbeFork.Feedback
