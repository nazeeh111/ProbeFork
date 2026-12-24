import FeedbackValue
import BoundMass

/-!
Bound the pooled value of observing the setting by replaying each
arm-optimal tree unchanged in the raw experiment. The loss pays only
for exceptional rows. The absolute gap of the separate optima consumes
part of this same allowance.
-/

namespace ProbeFork.Feedback

open Rows NamedBound

variable {Q R : Type} {T U : Table Q R} {rs : List R} {menu old : List Q}
  {e : Q} {x : R}

/-- Number of names whose reading changes at e. -/
def changes (T U : Table Q R) (rs : List R) (e : Q) : Nat :=
  (rs.filter (color T U e)).length

private theorem count_mass (rs : List R) (f : R → Bool) :
    (rs.filter f).length = mass rs (fun x => if f x then 1 else 0) := by
  induction rs with
  | nil => rfl
  | cons x xs ih =>
    cases eq : f x <;> simp [mass_cons,eq,ih,Nat.add_comm]

private theorem replay_id (t : Tree Q) : replay (fun _ => false) t = t := by
  induction t with
  | stop => rfl
  | ask q l r il ir => simp [replay,il,ir]

variable [DecidableEq Q] {b : Nat} {t : Tree Q}

/-- At an unchanged name, a fixed legal tree transfers the certificate.
Once its own readings match, the path may still be in any test order. -/
theorem same_success (nd : rs.Nodup) (names : Named T U rs menu) (hx : x ∈ rs)
    (same : ∀ q ∈ menu, T q x = U q x) (ht : Fits menu b t)
    (won : hit T rs x t = true) : hit U rs x t = true := by
  have explains : Explains T U menu x (fun _ => false) := by
    intro q hq
    simp [color,same q hq]
  simpa only [replay_id] using transferable names nd hx ht explains won

/-- Exceptions may differ at more than one coordinate. Each exceptional
name contributes at most one lost success under a common tree. -/
theorem replay_bound (nd : rs.Nodup) (names : Named T U rs menu)
    (bad : R → Bool) (ok : ∀ x ∈ rs, bad x = false → ∀ q ∈ menu, T q x = U q x)
    (ht : Fits menu b t) :
    score T rs t ≤ score U rs t + (rs.filter bad).length := by
  rw [← unit_earned,← unit_earned,count_mass,earned,earned,← mass_add]
  apply mass_mono
  intro x hx
  cases changed : bad x with
  | false =>
    by_cases won : hit T rs x t = true
    · simp [won,same_success nd names hx (ok x hx changed) ht won]
    · simp [won]
  | true =>
    cases hit T rs x t <;> simp

/-- A bound independent of any agreement between tables. -/
theorem raw_ge_arm (T U : Table Q R) (rs : List R) (menu : List Q) (b : Nat) :
    max (bellman T rs menu b) (bellman U rs menu b) ≤ value .raw T U rs rs menu b := by
  obtain ⟨t,ht,et⟩ := bellman_attained T rs menu b
  obtain ⟨u,hu,eu⟩ := bellman_attained U rs menu b
  have left := (raw_exact T U rs rs menu b).1 t ht
  have right := (raw_exact T U rs rs menu b).1 u hu
  omega

/-- Compare the two replays separately before taking a maximum. -/
theorem price_of_replay {loss : Nat}
    (forward : ∀ t, Fits menu b t → score T rs t ≤ score U rs t + loss)
    (back : ∀ t, Fits menu b t → score U rs t ≤ score T rs t + loss) :
    let a := bellman T rs menu b
    let c := bellman U rs menu b
    value .known T U rs rs menu b + max (a-c) (c-a) ≤
      value .raw T U rs rs menu b + loss := by
  obtain ⟨t,ht,et⟩ := bellman_attained T rs menu b
  obtain ⟨u,hu,eu⟩ := bellman_attained U rs menu b
  have left := (raw_exact T U rs rs menu b).1 t ht
  have right := (raw_exact T U rs rs menu b).1 u hu
  have transferLeft := forward t ht
  have transferRight := back u hu
  rw [value_known]
  omega

/-- The exceptional names may be the union of many changed columns. -/
theorem coupling (nd : rs.Nodup) (names : Named T U rs menu)
    (bad : R → Bool) (ok : ∀ x ∈ rs, bad x = false → ∀ q ∈ menu, T q x = U q x)
    (b : Nat) :
    let a := bellman T rs menu b
    let c := bellman U rs menu b
    value .known T U rs rs menu b + max (a-c) (c-a) ≤
      value .raw T U rs rs menu b + (rs.filter bad).length :=
  price_of_replay (fun _ => replay_bound nd names bad ok)
    (fun _ => replay_bound nd names.symm bad (fun x hx hz q hq => (ok x hx hz q hq).symm))

omit [DecidableEq Q] in
theorem same_ordinary (shared : Shared T U old) (hx : color T U e x = false) :
    ∀ q ∈ e :: old, T q x = U q x := by
  intro q hq
  rcases List.mem_cons.mp hq with rfl | ho
  · unfold color at hx
    revert hx
    cases T q x <;> cases U q x <;> decide
  · exact congrFun (shared q ho) x

/-- The setting and the optimal arm-specific count gap share one budget F.
This holds at every horizon, with no matching of counts or profiles. -/
theorem one_column (nd : rs.Nodup) (shared : Shared T U old)
    (names : Named T U rs (e :: old)) (b : Nat) :
    let qs := e :: old
    let a := bellman T rs qs b
    let c := bellman U rs qs b
    value .known T U rs rs qs b + max (a-c) (c-a) ≤
      value .raw T U rs rs qs b + changes T U rs e :=
  coupling nd names (color T U e) (fun _ _ => same_ordinary shared) b

/-- Counts are pooled over the 2N arm-name pairs. -/
theorem gain_bound (nd : rs.Nodup) (shared : Shared T U old)
    (names : Named T U rs (e :: old)) (b : Nat) :
    let qs := e :: old
    let raw := value .raw T U rs rs qs b
    let forecast := value .counts T U rs rs qs b
    let known := value .known T U rs rs qs b
    raw ≤ forecast ∧ forecast ≤ known ∧
      known - raw ≤ changes T U rs e ∧ changes T U rs e ≤ rs.length := by
  have order := sandwich T U rs rs (e :: old) b
  have cap := one_column nd shared names b
  exact ⟨order.1,order.2,by omega,List.filter_sublist.length_le⟩

/-- Even for full disclosure, gaining half the pooled population forces
a global flip, perfect certification on each arm, and raw count N. -/
theorem half_rigidity (nd : rs.Nodup) (shared : Shared T U old)
    (names : Named T U rs (e :: old)) (b : Nat)
    (half : value .raw T U rs rs (e :: old) b + rs.length ≤
      value .known T U rs rs (e :: old) b) :
    (∀ x ∈ rs, U e x = !(T e x)) ∧
      bellman T rs (e :: old) b = rs.length ∧ bellman U rs (e :: old) b = rs.length ∧
      value .raw T U rs rs (e :: old) b = rs.length := by
  have cap := gain_bound nd shared names b
  have all : changes T U rs e = rs.length := by omega
  have eq : rs.filter (color T U e) = rs := List.filter_sublist.eq_of_length all
  refine ⟨?_,?_⟩
  · intro x hx
    have flip := (List.mem_filter.mp (show x ∈ rs.filter (color T U e) by rw [eq]; exact hx)).2
    unfold color at flip
    revert flip
    cases T e x <;> cases U e x <;> decide
  · have lower := raw_ge_arm T U rs (e :: old) b
    have l := bellman_le_rows T rs (e :: old) b
    have r := bellman_le_rows U rs (e :: old) b
    rw [value_known] at half
    omega

/-- Before the first unmatched order even knowing the arm cannot help. -/
theorem no_early_gain (same : ∀ j ≤ b, SameCounts T U rs rs menu j) :
    value .raw T U rs rs menu b = value .known T U rs rs menu b := by
  obtain ⟨t,ht,et⟩ := bellman_attained T rs menu b
  obtain ⟨u,hu,eu⟩ := bellman_attained U rs menu b
  have left := (raw_exact T U rs rs menu b).1 t ht
  have right := (raw_exact T U rs rs menu b).1 u hu
  rw [← score_eq_of_counts same ht] at left
  rw [score_eq_of_counts same hu] at right
  rw [value_known]
  exact Nat.le_antisymm (le_informed _ _ _ _ _ _ _) (by omega)

end ProbeFork.Feedback
