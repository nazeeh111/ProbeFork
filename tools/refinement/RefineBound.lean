import RefineEstimate

/-!
At the root the complemented comparison value equals the original one.
The same conclusion holds for a prescribed first test. All auxiliary
geometric and transcript conditions follow from the original hypotheses.
-/

namespace ProbeFork.Refinement

open Rows Deadline

variable {Q R : Type} [DecidableEq Q] {T U : Table Q R} {rs : List R}
  {old : List Q} {e q : Q} {k : Nat}

theorem prepare (nd : rs.Nodup) (hd : (e :: old).Nodup)
    (hs : Shared T U old) (ft : Full T rs (e :: old)) (fu : Full U rs (e :: old))
    (hn : Named T U rs (e :: old)) (hc : ∀ j ≤ k, SameCounts T U rs rs (e :: old) j) :
    Geometry T U rs old e ∧
      Ready T U (flipped U e true) (color T U e) rs rs rs (e :: old) k := by
  have oldDistinct := (List.nodup_cons.mp hd).2
  exact ⟨⟨hs,ft,fu,hn.mixed oldDistinct hs ft fu⟩,
    ⟨linked_of_named nd oldDistinct hs ft fu hn,hc,fu.resolves nd⟩⟩

private theorem nonloss {a b n K : Nat} (le : a ≤ b) : 8*a ≤ 8*b + n + K :=
  Nat.le_trans (Nat.mul_le_mul_left 8 le)
    (Nat.le_trans (Nat.le_add_right _ _) (Nat.le_add_right _ _))

theorem directional (nd : rs.Nodup) (hd : (e :: old).Nodup)
    (hs : Shared T U old) (ft : Full T rs (e :: old)) (fu : Full U rs (e :: old))
    (hn : Named T U rs (e :: old)) (hc : ∀ j ≤ k, SameCounts T U rs rs (e :: old) j) :
    8 * bellman T rs (e :: old) (k+1) ≤
      8 * bellman U rs (e :: old) (k+1) + rs.length + 2^k := by
  by_cases loss : bellman U rs (e :: old) (k+1) < bellman T rs (e :: old) (k+1)
  · obtain ⟨g,h⟩ := prepare nd hd hs ft fu hn hc
    have est := (Trace.root T U old e nd).estimate g h (h.witness loss)
    unfold Estimate at est
    rw [(values_flipped U e true rs (e :: old) (k+1)).1] at est
    omega
  · exact nonloss (Nat.le_of_not_gt loss)

private theorem absolute {a b n K : Nat}
    (left : 8*a ≤ 8*b + n + K) (right : 8*b ≤ 8*a + n + K) :
    8 * max (a-b) (b-a) ≤ n + K := by omega

/-- The finite refinement at the first unmatched order.
It applies also to equal optima, at every width. -/
theorem finite_refinement (nd : rs.Nodup) (hd : (e :: old).Nodup)
    (hs : Shared T U old) (ft : Full T rs (e :: old)) (fu : Full U rs (e :: old))
    (hn : Named T U rs (e :: old)) (hc : ∀ j ≤ k, SameCounts T U rs rs (e :: old) j) :
    let a := bellman T rs (e :: old) (k+1)
    let b := bellman U rs (e :: old) (k+1)
    let g := max (a-b) (b-a)
    8*g ≤ rs.length + 2^k := by
  have rev : ∀ j ≤ k, SameCounts U T rs rs (e :: old) j :=
    fun j hj path hp len => (hc j hj path hp len).symm
  exact absolute (directional nd hd hs ft fu hn hc)
    (directional nd hd (SharedSymm hs) fu ft hn.symm rev)

/-- If the slack over six times the gap is small, the counts must be
close to K/2 and 3K respectively. These are purely finite inequalities. -/
theorem squeeze (nd : rs.Nodup) (hd : (e :: old).Nodup)
    (hs : Shared T U old) (ft : Full T rs (e :: old)) (fu : Full U rs (e :: old))
    (hn : Named T U rs (e :: old)) (hc : ∀ j ≤ k, SameCounts T U rs rs (e :: old) j) :
    let a := bellman T rs (e :: old) (k+1)
    let b := bellman U rs (e :: old) (k+1)
    let g := max (a-b) (b-a)
    let d := rs.length - 6*g
    0 < g → 0 < d ∧ 2*g ≤ 2^k + d ∧ 2^k < 2*g + d ∧
      rs.length ≤ 3 * 2^k + 4*d ∧ 3 * 2^k < rs.length + 2*d := by
  intro a b g d pos
  have extra : 8*g ≤ rs.length + 2^k := finite_refinement nd hd hs ft fu hn hc
  have base : 2^k + 4*g < rs.length ∧ 3*g < 2 * 2^k ∧ 6*g < rs.length :=
    first_deadline nd hd hs ft fu hn hc pos
  unfold d
  omega

private theorem prescribed_direction (hk : 0 < k) (nd : rs.Nodup) (hd : (e :: old).Nodup)
    (hs : Shared T U old) (ft : Full T rs (e :: old)) (fu : Full U rs (e :: old))
    (hn : Named T U rs (e :: old)) (hc : ∀ j ≤ k, SameCounts T U rs rs (e :: old) j)
    (hq : q ∈ e :: old) :
    8 * forced T rs (e :: old) k q ≤
      8 * forced U rs (e :: old) k q + rs.length + 2^k := by
  cases k with
  | zero => cases hk
  | succ k =>
    by_cases loss : forced U rs (e :: old) (k+1) q < forced T rs (e :: old) (k+1) q
    · obtain ⟨g,h⟩ := prepare nd hd hs ft fu hn hc
      have est := (Trace.root T U old e nd).prescribed g h hq loss
      have flip := (values_flipped U e true rs (e :: old) (k+1+1)).2 (by omega) q hq
      change forced (flipped U e true) rs (e :: old) (k+1) q =
        forced U rs (e :: old) (k+1) q at flip
      rw [flip] at est
      omega
    · exact nonloss (Nat.le_of_not_gt loss)

/-- Both policies start with q. The remaining budget k is positive. -/
theorem forced_refinement (hk : 0 < k) (nd : rs.Nodup) (hd : (e :: old).Nodup)
    (hs : Shared T U old) (ft : Full T rs (e :: old)) (fu : Full U rs (e :: old))
    (hn : Named T U rs (e :: old)) (hc : ∀ j ≤ k, SameCounts T U rs rs (e :: old) j)
    (hq : q ∈ e :: old) :
    let a := forced T rs (e :: old) k q
    let b := forced U rs (e :: old) k q
    let g := max (a-b) (b-a)
    8*g ≤ rs.length + 2^k := by
  have rev : ∀ j ≤ k, SameCounts U T rs rs (e :: old) j :=
    fun j hj path hp len => (hc j hj path hp len).symm
  exact absolute (prescribed_direction hk nd hd hs ft fu hn hc hq)
    (prescribed_direction hk nd hd (SharedSymm hs) fu ft hn.symm rev hq)

end ProbeFork.Refinement
