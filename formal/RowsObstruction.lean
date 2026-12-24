import RowsBalance

/-!
A second isolating choice in the other branch would already score two.
This excludes small cells and forces enough doubletons outside each
marked cell. The two colors are counted independently.
-/

namespace ProbeFork.Rows.Two

variable {Q R : Type} {T U : Table Q R} {rs : List R} {e q r : Q}
  {old qs : List Q} {i j c d : Bool} {x y : R}

private theorem mixed_subset (hm : MixedCriterion T U rs old e)
    (sub : qs ⊆ old) (hx : x ∈ rs) (hy : y ∈ rs) (agree : Agree T qs x y)
    (ne : color T U e x ≠ color T U e y) :
    ∃ z ∈ rs, Agree T qs x z ∧ color T U e z = color T U e x ∧ Doubled T rs old z := by
  classical
  let s := old.filter (fun q => decide (q ∈ qs))
  have chosen : s.Sublist old := List.filter_sublist
  have a : qs ⊆ s := fun _ h => List.mem_filter.mpr ⟨sub h,decide_eq_true h⟩
  have b : s ⊆ qs := fun _ h => of_decide_eq_true (List.mem_filter.mp h).2
  obtain ⟨z,hz,hxz,ce,dt⟩ := hm s chosen x hx y hy (agree.mono b) ne
  exact ⟨z,hz,hxz.mono a,ce,dt⟩

private theorem mixed_single (hm : MixedCriterion T U rs old e)
    (hq : q ∈ old) (hr : r ∈ old)
    (hx : x ∈ group T U (keep T rs q i) e c) (one : Isolates T rs old x)
    (unique : ∀ z ∈ group T U (keep T rs q i) e c, T r z = T r x → z = x) :
    Isolates T (keep T rs q i) [r] x := by
  intro z hz agree
  obtain ⟨hx',col⟩ := group_mem.mp hx
  by_cases same : color T U e z = c
  · exact unique z (group_mem.mpr ⟨hz,same⟩) (agree r List.mem_cons_self).symm
  obtain ⟨x0,xb⟩ := List.mem_filter.mp hx'
  obtain ⟨z0,zb⟩ := List.mem_filter.mp hz
  have qbit := (beq_iff_eq.mp xb).trans (beq_iff_eq.mp zb).symm
  have agree' := agree_cons.mpr ⟨qbit,agree⟩
  obtain ⟨w,hw,hw',ce,dt⟩ := mixed_subset hm (qs := [q,r]) (by simp [List.cons_subset,hq,hr])
    x0 z0 agree' (fun eq => same (eq.symm.trans col))
  have inGroup : w ∈ group T U (keep T rs q i) e c :=
    group_mem.mpr ⟨List.mem_filter.mpr ⟨hw,beq_iff_eq.mpr
      ((hw' q List.mem_cons_self).symm.trans (beq_iff_eq.mp xb))⟩,ce.trans col⟩
  have eq := unique w inGroup (hw' r (by simp)).symm
  exact False.elim (one.not_doubled (eq ▸ dt))

theorem at_least_two {z w : R} (hz : z ∈ rs) (hw : w ∈ rs) (ne : w ≠ z) :
    2 ≤ rs.length := by
  have nd : [z,w].Nodup := by simp [Ne.symm ne]
  apply nd.length_le_of_subset
  intro v hv
  rcases List.mem_cons.mp hv with rfl | h
  · exact hz
  · rw [List.mem_singleton.mp h]
    exact hw

/-- With at most three members of this color, its singleton can be
separated from its doubleton by one ordinary test. The mixed-cell
criterion prevents any other color from joining that singleton. -/
theorem isolate_small_group (hm : MixedCriterion T U rs old e)
    (hs : Shared T U old) (ft : Full T rs (e :: old)) (fu : Full U rs (e :: old))
    (hq : q ∈ old) (hx : x ∈ group T U (keep T rs q i) e c)
    (one : Isolates T rs old x) (hy : y ∈ keep T rs q i) (diff : color T U e y ≠ c)
    (small : (group T U (keep T rs q i) e c).length ≤ 3) :
    ∃ r ∈ old, r ≠ q ∧ Isolates T (keep T rs q i) [r] x := by
  obtain ⟨hx',col⟩ := group_mem.mp hx
  obtain ⟨x0,xb⟩ := List.mem_filter.mp hx'
  obtain ⟨y0,yb⟩ := List.mem_filter.mp hy
  have qbit := (beq_iff_eq.mp xb).trans (beq_iff_eq.mp yb).symm
  have agree : Agree T [q] x y := agree_cons.mpr ⟨qbit,by simp [Agree]⟩
  obtain ⟨z,hz,hz',ce,dt⟩ := mixed_subset hm (qs := [q]) (by simp [hq])
    x0 y0 agree (fun eq => diff (eq.symm.trans col))
  let G := group T U (keep T rs q i) e c
  have zq := hz' q List.mem_cons_self
  have zG : z ∈ G := group_mem.mpr ⟨List.mem_filter.mpr
    ⟨hz,beq_iff_eq.mpr (zq.symm.trans (beq_iff_eq.mp xb))⟩,ce.trans col⟩
  have sep : ∃ r ∈ old, T r x ≠ T r z := by
    apply Classical.byContradiction
    intro no
    have ha : Agree T old x z := fun u hu => Classical.byContradiction fun h => no ⟨u,hu,h⟩
    exact one.not_doubled ((one z hz ha) ▸ dt)
  obtain ⟨r,hr,sep⟩ := sep
  obtain ⟨w,hw,ne,az⟩ := dt
  have wG := (split_twin hs ft fu hq zG hw ne az).1
  have flip : T r z = !T r x := by
    revert sep
    cases T r x <;> cases T r z <;> decide
  have right : 2 ≤ (keep T G r (!T r x)).length :=
    at_least_two (List.mem_filter.mpr ⟨zG,beq_iff_eq.mpr flip⟩)
      (List.mem_filter.mpr ⟨wG,beq_iff_eq.mpr ((az r hr).symm.trans flip)⟩) ne
  have total := split_size T G r (T r x)
  have xG : x ∈ G := hx
  have left := List.length_pos_of_mem (own T r xG)
  change G.length ≤ 3 at small
  have eq := singleton_eq (own T r xG) (by omega)
  refine ⟨r,hr,fun h => sep (h.symm ▸ zq),mixed_single hm hq hr hx one ?_⟩
  intro u hu bit
  have test : u ∈ keep T G r (T r x) := List.mem_filter.mpr ⟨hu,beq_iff_eq.mpr bit⟩
  rw [eq] at test
  exact List.mem_singleton.mp test

variable [DecidableEq Q]

theorem visible_score (hq : q ∈ old) (hv : Visible T rs q) : 1 ≤ bellman T rs old 1 := by
  obtain ⟨k,hk⟩ := hv
  apply Nat.le_trans _ (forced_upper T rs 0 hq)
  rw [forced_order _ _ _ _ _ k,bellman,singleton,hk]
  exact Nat.le_add_right _ _

theorem Mark.no_second (a : Mark T U rs old e q i c) (fresh : e ∉ old)
    (low : bellman T rs (e :: old) 2 ≤ 1)
    (hr : r ∈ old) (different : r ≠ q) : ¬ Visible T (keep T rs q (!i)) r := by
  intro good
  have hq : q ∈ e :: old := List.mem_cons_of_mem _ a.member
  have first : e ∈ (e :: old).erase q :=
    (List.mem_erase_of_ne (fun eq : e = q => fresh (eq.symm ▸ a.member))).mpr List.mem_cons_self
  have next : r ∈ (e :: old).erase q :=
    (List.mem_erase_of_ne different).mpr (List.mem_cons_of_mem _ hr)
  have left := visible_score first a.visible
  have right := visible_score next good
  have le : forced T rs (e :: old) 1 q ≤ bellman T rs (e :: old) 2 :=
    forced_upper T rs 1 hq
  rw [forced_order _ _ _ _ _ i] at le
  omega

theorem Mark.size (a : Mark T U rs old e q i c) (b : Mark T U rs old e r j d)
    (diff : c ≠ d) (hs : Shared T U old) (hp : Pairs T U rs old e) (fresh : e ∉ old)
    (low : bellman T rs (e :: old) 2 ≤ 1) : 3 ≤ (keep T rs q i).length := by
  have ne : (keep T rs q i).length ≠ 1 := by
    intro one
    apply b.no_second fresh low a.member (a.differs b diff hs hp)
    refine ⟨i,?_⟩
    rw [keep_comm]
    have same : keep T (keep T rs q i) r (!j) = keep T rs q i := by
      apply List.filter_eq_self.mpr
      exact fun _ hx => beq_iff_eq.mpr (b.excludes a (Ne.symm diff) hx)
    rw [same,one]
  have total := length_split T (keep T rs q i) e
  have skew := a.skew
  unfold Unequal at skew
  obtain ⟨u,hu⟩ := a.visible
  cases u <;> omega

theorem Mark.outside_size (a : Mark T U rs old e q i c) (b : Mark T U rs old e r j d)
    (diff : c ≠ d) (nd : rs.Nodup) (probes : (e :: old).Nodup) (hs : Shared T U old)
    (hp : Pairs T U rs old e) (ft : Full T rs (e :: old)) (fu : Full U rs (e :: old))
    (hm : MixedCriterion T U rs old e) (low : bellman T rs (e :: old) 2 ≤ 1) :
    4 ≤ (group T U (keep T rs q (!i)) e c).length := by
  obtain ⟨x,hx,one⟩ := a.outside nd hs ft fu (both_orientations a b diff hs hp)
  obtain ⟨y,hy⟩ := List.exists_mem_of_length_pos b.nonempty
  have inOther : y ∈ keep T rs q (!i) :=
    List.mem_filter.mpr ⟨(List.mem_filter.mp hy).1,beq_iff_eq.mpr (a.excludes b diff hy)⟩
  have ne := fun h : color T U e y = c => diff (h.symm.trans (b.mono y hy))
  apply Nat.le_of_not_gt
  intro small
  obtain ⟨s,hs',neq,hi⟩ :=
    isolate_small_group hm hs ft fu a.member hx one inOther ne (by omega)
  apply a.no_second (List.nodup_cons.mp probes).1 low hs' neq
  have mem := (group_mem.mp hx).1
  have hnd : (keep T rs q (!i)).Nodup := List.filter_sublist.nodup nd
  exact ⟨T s x,(single_empty (List.filter_sublist.nodup hnd) (own T s mem)).mp
    (isolate_after.mp hi)⟩

end ProbeFork.Rows.Two
