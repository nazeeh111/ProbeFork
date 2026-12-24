import BoundGap
import Gap

/-!
One purchase beyond the matching order, losing a unit in a prefix cell
leaves at least three rows uncertified there, even on the better menu.
-/

namespace ProbeFork.NamedBound

open Rows

variable {Q R S : Type} [DecidableEq Q]
  {T : Table Q R} {U : Table Q S} {rs : List R} {us : List S}
  {menu : List Q} {k : Nat}

/-- No width restriction. On three rows there is a singleton split, and
on two rows a split fully resolves the cell, provided the menu separates. -/
private theorem last_lower (hr : Resolves T rs menu) :
    min rs.length (4 - rs.length) ≤ bellman T rs menu 1 := by
  rw [bellman_succ]
  by_cases hn : 2 ≤ rs.length
  · obtain ⟨q, hq, hl, hu⟩ := hr.splitter hn
    have := length_split T rs q
    apply Nat.le_trans _ (le_best hq _ _)
    rw [forced, bellman, bellman, singleton, singleton]
    split <;> split <;> omega
  · apply Nat.le_trans _ (base_le_best _ _ _)
    rw [singleton]
    split <;> omega

private theorem last_comparison (he : rs.length = us.length) (hu : Resolves U us menu) :
    4 * bellman T rs menu 1 ≤ 3 * bellman U us menu 1 + rs.length := by
  have lower := last_lower hu
  rw [← he] at lower
  rw [bellman_succ T]
  rcases best_cases (singleton rs) (forced T rs menu 0) menu with top | ⟨q, _, top⟩
  · rw [top, singleton]
    split <;> omega
  · have := length_split T rs q
    rw [top, forced, bellman, bellman, singleton, singleton]
    split <;> split <;> omega

/-- Only the comparison menu has to resolve its own rows. The row types can
differ. This inequality uses no named match and permits any number of changes. -/
theorem prefix_comparison (hu : Resolves U us menu)
    (hc : ∀ j ≤ k, SameCounts T U rs us menu j) :
    4 * bellman T rs menu (k+1) ≤ 3 * bellman U us menu (k+1) + rs.length := by
  induction k generalizing rs us menu with
  | zero => exact last_comparison (hc 0 (Nat.le_refl _) [] trivial rfl) hu
  | succ k ih =>
    have he : rs.length = us.length := hc 0 (Nat.zero_le _) [] trivial rfl
    rw [bellman_succ T, bellman_succ U]
    rcases best_cases (singleton rs) (forced T rs menu (k+1)) menu with top | ⟨q, hq, top⟩
    · have lower := base_le_best (singleton us) (forced U us menu (k+1)) menu
      have same : singleton rs = singleton us := by rw [singleton, singleton, he]
      have small : singleton rs ≤ rs.length := by rw [singleton]; split <;> omega
      rw [top]
      omega
    · have child (i : Bool) := ih (hu.after hq i)
        (fun j hj => (hc (j+1) (Nat.succ_le_succ hj)).after hq i)
      have c₀ := child false
      have c₁ := child true
      have size := length_split T rs q
      have alt := le_best hq (singleton us) (forced U us menu (k+1))
      rw [top, forced]
      rw [forced] at alt
      omega

private theorem combine {n a c m : Nat} (pos : 1 ≤ m)
    (compare : 4*a ≤ 3*c + n) (named : a ≤ m*c) :
    (4*m-3)*(a-c) ≤ (m-1)*n := by
  by_cases le : a ≤ c
  · rw [Nat.sub_eq_zero_of_le le, Nat.mul_zero]
    exact Nat.zero_le _
  have bound : a + 3*(a-c) ≤ n := by omega
  have h := Nat.mul_le_mul_left (m-1) bound
  rw [Nat.mul_add] at h
  have k : m*(a-c) ≤ (m-1)*a := by
    rw [Nat.mul_sub, Nat.sub_mul, Nat.one_mul]
    omega
  have coeff : 4*m-3 = m + (m-1)*3 := by omega
  rw [coeff, Nat.add_mul, Nat.mul_assoc (m-1)]
  omega

variable {V : Table Q R} {changed : List Q} {d : Nat}

/-- If every fixed batch isolates the same names, the normalized gap at this
horizon is at most (2^d−1)/(4·2^d−3). This is an upper bound only. -/
theorem short_replacements (nd : rs.Nodup) (hn : Named T V rs menu)
    (he : OutsideEqual T V rs menu changed) (bound : changed.length ≤ d)
    (ht : Resolves T rs menu) (hv : Resolves V rs menu)
    (hc : ∀ j ≤ k, SameCounts T V rs rs menu j) :
    let a := bellman T rs menu (k+1)
    let c := bellman V rs menu (k+1)
    (4*2^d-3) * max (a-c) (c-a) ≤ (2^d-1) * rs.length := by
  have h := replacements nd hn he bound (k+1)
  have h' : ∀ j ≤ k, SameCounts V T rs rs menu j :=
    fun j hj p hp len => (hc j hj p hp len).symm
  dsimp only
  have pos : 1 ≤ 2^d := Nat.two_pow_pos d
  let a := bellman T rs menu (k+1)
  let c := bellman V rs menu (k+1)
  rcases Nat.le_total (a-c) (c-a) with hi | hi
  · rw [Nat.max_eq_right hi]
    exact combine pos (prefix_comparison ht h') h.2.1
  · rw [Nat.max_eq_left hi]
    exact combine pos (prefix_comparison hv hc) h.1

/-- The single-column specialization at the exact k+1 horizon. -/
theorem short_one {e : Q} {old : List Q} (nd : rs.Nodup)
    (hn : Named T V rs (e :: old)) (hs : Shared T V old)
    (ht : Resolves T rs (e :: old)) (hv : Resolves V rs (e :: old))
    (h : Matched T V rs (e :: old) k) :
    let a := bellman T rs (e :: old) (k+1)
    let c := bellman V rs (e :: old) (k+1)
    5 * max (a-c) (c-a) ≤ rs.length := by
  have short := short_replacements nd hn (outside_single hs) (d := 1) (Nat.le_refl _) ht hv
    (fun j hj => h.counts hj)
  simpa using short

end ProbeFork.NamedBound
