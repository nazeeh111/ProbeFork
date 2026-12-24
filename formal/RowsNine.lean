import RowsTwin

/-!
A lower bound on a change in inclusion price. Only one-way transfer of
the target's affordable fixed certificates and agreement of labeled
counts through the budget are required. The two sets of row names, and
the number of changed tests, are unrestricted.
-/

namespace ProbeFork.Rows

variable {Q R S : Type} [DecidableEq Q] {T : Table Q R} {U : Table Q S}
  {rs : List R} {us : List S} {x : R} {y : S} {menu : List Q} {n b : Nat}

theorem transfer_inclusion (ft : Resolves T rs menu) (fu : Resolves U us menu)
    (nd : rs.Nodup) (nu : us.Nodup) (hd : menu.Nodup)
    (hx : x ∈ rs) (hy : y ∈ us) (cover : Covers T U rs us menu b x y)
    (counts : EqualCounts T U rs us menu b)
    (small : rs.length ≤ 8 ∨ menu.length ≤ 4 ∨ b ≤ 2)
    (h : Feasible T rs menu b x true n) :
    Feasible U us menu b y true n := by
  induction b generalizing rs us menu n with
  | zero =>
    rw [Feasible.zero_iff,singleton,counts.size] at h
    exact Feasible.zero_iff.mpr h
  | succ b ih =>
    rcases h.cases with ⟨he,hl⟩ | ⟨q,hq,k,child,hl⟩
    · rw [singleton,counts.size] at hl
      rw [counts.size] at he
      exact .stop he hl
    have htf := ft.after hq (T q x)
    have huf := fu.after hq (U q y)
    have hnd : (keep T rs q (T q x)).Nodup := List.filter_sublist.nodup nd
    have hnu : (keep U us q (U q y)).Nodup := List.filter_sublist.nodup nu
    have hc := cover.after hq
    have ht := own T q hx
    have hu := own U q hy
    have hdim := (List.perm_cons_erase hq).length_eq
    rw [List.length_cons] at hdim
    by_cases same : T q x = U q y
    · have count' := counts.after hq (T q x)
      have other := (counts.after hq (!T q x)).value
      rw [← same] at huf hnu hc hu
      have size : (keep T rs q (T q x)).length ≤ rs.length := List.length_filter_le _ _
      have target := ih htf huf hnd hnu (hd.erase q) ht hu hc count' (by omega) child
      rw [same] at target
      refine .ask hq target ?_
      rw [← same,← other]
      exact hl
    · have flip : (!T q x) = U q y := by
        revert same
        cases T q x <;> cases U q y <;> decide
      have fl' : (!U q y) = T q x := by rw [← flip];simp
      have size := split_size T rs q (T q x)
      have side := (counts.after hq (!T q x)).size
      have same_size : (keep T rs q (!T q x)).length = (keep U us q (U q y)).length :=
        side.trans (by rw [flip])
      have can : Affordable T (keep T rs q (T q x)) (menu.erase q) b x :=
        feasible_tests child hnd ht
      have free := diverged_free htf huf hnd hnu (hd.erase q) ht hu hc can (by omega)
      refine .ask hq free ?_
      rw [fl',← (counts.after hq (T q x)).value,← flip,← (counts.after hq (!T q x)).value]
      rw [Nat.add_comm]
      exact Nat.le_trans hl (Nat.add_le_add_right child.upper _)

theorem inclusion_threshold (ft : Resolves T rs menu) (fu : Resolves U us menu)
    (nd : rs.Nodup) (nu : us.Nodup) (hd : menu.Nodup)
    (hx : x ∈ rs) (hy : y ∈ us) (cover : Covers T U rs us menu b x y)
    (counts : EqualCounts T U rs us menu b)
    (cheap : Within T rs menu b x true n) (costly : ¬ Within U us menu b y true n) :
    9 ≤ rs.length ∧ 5 ≤ menu.length ∧ 3 ≤ b := by
  have large : ¬ (rs.length ≤ 8 ∨ menu.length ≤ 4 ∨ b ≤ 2) := by
    intro small
    apply costly
    unfold Within
    rw [← counts.value]
    exact transfer_inclusion ft fu nd nu hd hx hy cover counts small cheap
  omega

theorem named_inclusion_threshold {V : Table Q R}
    (ft : Full T rs menu) (fv : Full V rs menu) (nd : rs.Nodup) (hd : menu.Nodup)
    (hx : x ∈ rs) (hn : Named T V rs menu)
    (counts : ∀ j ≤ b, SameCounts T V rs rs menu j)
    (different : ¬ (Within T rs menu b x true n ↔ Within V rs menu b x true n)) :
    9 ≤ rs.length ∧ 5 ≤ menu.length ∧ 3 ≤ b := by
  by_cases left : Within T rs menu b x true n
  · exact inclusion_threshold (ft.resolves nd) (fv.resolves nd) nd nd hd hx hx
      (hn.covers hx b) counts left fun right => different (iff_of_true left right)
  · have right : Within V rs menu b x true n :=
      Classical.byContradiction fun h => different (iff_of_false left h)
    exact inclusion_threshold (fv.resolves nd) (ft.resolves nd) nd nd hd hx hx
      (hn.symm.covers hx b) (EqualCounts.symm counts) right left

end ProbeFork.Rows
