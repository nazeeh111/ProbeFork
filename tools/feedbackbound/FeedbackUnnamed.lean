import FeedbackBound

/-!
Without agreement of named certificates, each moved name can lose a
success at its old leaf and destroy another success at its new leaf.
The factor two is attained even under complete profile matching.
-/

namespace ProbeFork.Feedback

open Rows

variable {Q R : Type} {T U : Table Q R} {xs ys rs : List R}
  {old menu : List Q} {e : Q}

/-- Removing one row changes the score of a fixed tree by at most one.
The two inequalities avoid signed subtraction for arbitrary sublists. -/
theorem score_sublist (T : Table Q R) (sub : xs.Sublist ys) (t : Tree Q) :
    score T xs t + xs.length ≤ score T ys t + ys.length ∧
    score T ys t + xs.length ≤ score T xs t + ys.length := by
  induction t generalizing xs ys with
  | stop =>
    have := sub.length_le
    simp only [score,singleton]
    split <;> split <;> omega
  | ask q l r il ir =>
    have side (i : Bool) : (keep T xs q i).Sublist (keep T ys q i) :=
      sub.filter _
    have lo := il (side false)
    have hi := ir (side true)
    rw [score,score,length_split T xs q,length_split T ys q]
    omega

private theorem partition (rs : List R) (bad : R → Bool) :
    (rs.filter (fun x => !bad x)).length + (rs.filter bad).length = rs.length := by
  induction rs with
  | nil => rfl
  | cons x xs ih =>
    cases hx : bad x <;> simp [hx] <;> omega

variable [DecidableEq Q] {b : Nat} {t : Tree Q}

theorem same_score (ht : Fits menu b t) (same : ∀ x ∈ rs, ∀ q ∈ menu, T q x = U q x) :
    score T rs t = score U rs t := by
  induction ht generalizing rs with
  | stop => rfl
  | @ask menu b q l r hq _ _ il ir =>
    have kept (i : Bool) : keep T rs q i = keep U rs q i := by
      apply List.filter_congr
      intro x hx
      rw [same x hx q hq]
    have inside (i : Bool) : ∀ x ∈ keep T rs q i, ∀ p ∈ menu.erase q, T p x = U p x :=
      fun x hx p hp => same x (List.mem_filter.mp hx).1 p (List.mem_of_mem_erase hp)
    rw [score,score,← kept,← kept,il (inside false),ir (inside true)]

/-- Compare the two trees on the common restriction after deleting
exceptional names. No named certificate agreement is assumed. -/
theorem move_bound (bad : R → Bool)
    (ok : ∀ x ∈ rs, bad x = false → ∀ q ∈ menu, T q x = U q x)
    (ht : Fits menu b t) :
    score T rs t ≤ score U rs t + 2 * (rs.filter bad).length := by
  let kept := rs.filter (fun x => !bad x)
  have sub : kept.Sublist rs := List.filter_sublist
  have eq : score T kept t = score U kept t := by
    apply same_score ht
    intro x hx
    obtain ⟨mem,h⟩ := List.mem_filter.mp hx
    exact ok x mem (by simpa using h)
  have size : kept.length + (rs.filter bad).length = rs.length := partition rs bad
  have l := score_sublist T sub t
  have r := score_sublist U sub t
  omega

/-- Sharp replacement for the single-column inequality if the named
match is dropped, still including the gap between separate optima. -/
theorem without_names (T U : Table Q R) (rs : List R) (e : Q)
    (shared : Shared T U old) (b : Nat) :
    let qs := e :: old
    let a := bellman T rs qs b
    let c := bellman U rs qs b
    value .known T U rs rs qs b + max (a-c) (c-a) ≤
      value .raw T U rs rs qs b + 2 * changes T U rs e := by
  apply price_of_replay
  · exact fun _ => move_bound (color T U e) (fun _ _ => same_ordinary shared)
  · exact fun _ => move_bound (color T U e)
      (fun _ _ hx q hq => (same_ordinary shared hx q hq).symm)

end ProbeFork.Feedback
