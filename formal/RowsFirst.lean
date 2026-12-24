import RowsSkip

/-!
The miss-price threshold under one-way certificate inclusion. To transfer
a *miss* from T to U it suffices that any fixed success in U implies
success in T. At two or more purchases no such condition is needed for the
small-population and small-width obstruction.
-/

namespace ProbeFork.Rows

variable {Q R S : Type} [DecidableEq Q] {T : Table Q R} {U : Table Q S}
  {rs : List R} {us : List S} {x : R} {y : S} {menu : List Q}
  {n b : Nat} {t : Tree Q}

theorem short_fixed (h : Fits menu b t) (low : b ≤ 1) :
    ∃ qs, qs ⊆ menu ∧ qs.length ≤ b ∧ t = batchTree qs := by
  cases h with
  | stop => exact ⟨[],List.nil_subset _,Nat.zero_le _,rfl⟩
  | @ask _ d q l r hq hl hr =>
    have eq : d = 0 := by omega
    subst d
    cases hl
    cases hr
    exact ⟨[q],fun _ hm => (List.mem_singleton.mp hm).symm ▸ hq,Nat.le_refl _,rfl⟩

theorem short_miss (nd : rs.Nodup) (nu : us.Nodup) (hx : x ∈ rs) (hy : y ∈ us)
    (counts : EqualCounts T U rs us menu b) (cover : Covers U T us rs menu b y x)
    (low : b ≤ 1) (h : Feasible T rs menu b x false n) :
    Feasible U us menu b y false n := by
  obtain ⟨u,hu,hm,hl⟩ := h
  refine ⟨u,hu,?_,by rw [← score_eq_of_counts counts hu];exact hl⟩
  obtain ⟨qs,sub,len,rfl⟩ := short_fixed hu low
  cases he : hit U us y (batchTree qs)
  · rfl
  · have hi := cover qs sub len ((hit_fixed U nu hy qs).mp he)
    have hv := (hit_fixed T nd hx qs).mpr hi
    rw [hm] at hv
    cases hv

theorem miss_threshold (fu : Resolves U us menu)
    (nd : rs.Nodup) (nu : us.Nodup) (hx : x ∈ rs) (hy : y ∈ us)
    (cover : Covers U T us rs menu b y x)
    (counts : EqualCounts T U rs us menu b)
    (cheap : Within T rs menu b x false n) (costly : ¬ Within U us menu b y false n) :
    5 ≤ rs.length ∧ 3 ≤ menu.length ∧ 2 ≤ b := by
  have hb : 2 ≤ b := by
    apply Nat.le_of_not_gt
    intro low
    apply costly
    unfold Within
    rw [← counts.value]
    exact short_miss nd nu hx hy counts cover (by omega) cheap
  have size := counts.size
  have top := counts.value
  have large : 2 ≤ rs.length := by
    have loss := Feasible.missed cheap hx
    omega
  have no : ¬ (rs.length ≤ 4 ∨ menu.length ≤ 2) := by
    intro small
    apply costly
    by_cases all : bellman T rs menu b = rs.length
    · have price := full_miss hx large all
      have price' := full_miss hy (by omega) (show bellman U us menu b = us.length by omega)
      exact (price' n).mpr ((price n).mp cheap)
    · exact (small_miss fu hy hb (by omega) (by omega)).mono (Nat.zero_le _)
  omega

theorem named_miss_threshold {V : Table Q R}
    (ft : Full T rs menu) (fv : Full V rs menu) (nd : rs.Nodup)
    (hx : x ∈ rs) (hn : Named T V rs menu)
    (counts : ∀ j ≤ b, SameCounts T V rs rs menu j)
    (different : ¬ (Within T rs menu b x false n ↔ Within V rs menu b x false n)) :
    5 ≤ rs.length ∧ 3 ≤ menu.length ∧ 2 ≤ b := by
  by_cases left : Within T rs menu b x false n
  · exact miss_threshold (fv.resolves nd) nd nd hx hx
      (hn.symm.covers hx b) counts left fun right => different (iff_of_true left right)
  · have right : Within V rs menu b x false n :=
      Classical.byContradiction fun h => different (iff_of_false left h)
    exact miss_threshold (ft.resolves nd) nd nd hx hx
      (hn.covers hx b) (EqualCounts.symm counts) right left

end ProbeFork.Rows
