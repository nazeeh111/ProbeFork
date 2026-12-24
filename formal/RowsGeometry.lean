import Rows

/-!
An interval in the ordinary cube is obtained by keeping every bit on which
the endpoints agree. No assumption of a complete cube of occupied words is
needed. A closest opposite pair maximizes agreement inside its cell.
-/

namespace ProbeFork.Rows

variable {Q R : Type} {T U : Table Q R} {rs : List R} {e : Q} {old qs : List Q}
  {x y z : R}

theorem interval_length (nd : old.Nodup) (hz : Agree T (common T old x y) x z)
    (h : ¬ Agree T old y z) :
    (common T old x y).length < (common T old x z).length := by
  have ex : ∃ q ∈ old, T q y ≠ T q z := by
    apply Classical.byContradiction
    exact fun h' => h fun q hq => Classical.byContradiction fun hh => h' ⟨q,hq,hh⟩
  obtain ⟨q,hq,hne⟩ := ex
  have notin : q ∉ common T old x y := fun ha =>
    hne (((mem_common.mp ha).2).symm.trans (hz q ha))
  have yes : q ∈ common T old x z := by
    have hxy : T q x ≠ T q y := fun he => notin (mem_common.mpr ⟨hq,he⟩)
    refine mem_common.mpr ⟨hq,?_⟩
    revert hne hxy
    cases T q x <;> cases T q y <;> cases T q z <;> decide
  have n : (q :: common T old x y).Nodup :=
    List.nodup_cons.mpr ⟨notin,(common_sub _ _ _ _).nodup nd⟩
  apply n.length_le_of_subset
  intro j hj
  rcases List.mem_cons.mp hj with rfl | hj
  · exact yes
  · exact mem_common.mpr ⟨(mem_common.mp hj).1,hz j hj⟩

private theorem one_isolated (f : Full T rs (e :: old)) (hy : y ∈ rs)
    (h : Isolates T rs old x) (hxy : Agree T qs x y) (hne : T e x ≠ T e y)
    (ends : ∀ z ∈ rs, Agree T qs x z → Agree T old x z ∨ Agree T old y z) :
    Isolates T rs (e :: qs) y := by
  intro z hz hg
  obtain ⟨he,ha⟩ := agree_cons.mp hg
  rcases ends z hz (hxy.trans ha) with hxz | hyz
  · have hz' := h z hz hxz
    exact False.elim (hne (hz' ▸ he.symm))
  · exact f y hy z hz (agree_cons.mpr ⟨he,hyz⟩)

/-- If there are just the two old words inside a mixed cell then a single
endpoint would change the status of a particular row at the opposite end. -/
theorem doubled_of_two (hs : Shared T U old)
    (f : Full T rs (e :: old)) (g : Full U rs (e :: old))
    (hn : Named T U rs (e :: old)) (sub : qs.Sublist old)
    (hx : x ∈ rs) (hy : y ∈ rs) (ha : Agree T qs x y)
    (hc : color T U e x ≠ color T U e y)
    (ends : ∀ z ∈ rs, Agree T qs x z → Agree T old x z ∨ Agree T old y z) :
    Doubled T rs old x := by
  rcases isolates_or_doubled T rs old x with one | two
  · have ne : x ≠ y := fun h => hc (h ▸ rfl)
    have names := hn (e :: qs) (.cons_cons _ sub) y hy
    have hs' := shared_sub hs sub
    rcases opposite_iff.mp hc with ⟨ht,hu⟩ | ⟨ht,hu⟩
    · have one' : Isolates U rs old x :=
        fun z hz h => one z hz (h.other (SharedSymm hs))
      have ends' : ∀ z ∈ rs, Agree U qs x z → Agree U old x z ∨ Agree U old y z := by
        intro z hz h
        exact (ends z hz (h.other (SharedSymm hs'))).imp
          (fun a => a.other hs) (fun a => a.other hs)
      have yes := one_isolated g hy one' (ha.other hs') hu ends'
      exact False.elim (ne (names.mpr yes x hx (agree_cons.mpr ⟨ht.symm,ha.symm⟩)))
    · have yes := one_isolated f hy one ha ht ends
      exact False.elim (ne (names.mp yes x hx (agree_cons.mpr
        ⟨hu.symm,(ha.other hs').symm⟩)))
  · exact two

theorem Named.mixed (hn : Named T U rs (e :: old))
    (nd : old.Nodup) (hs : Shared T U old)
    (f : Full T rs (e :: old)) (g : Full U rs (e :: old)) :
    MixedCriterion T U rs old e := by
  intro qs sub x hx y hy hxy hc
  let pair (p : R × R) : Prop :=
    p.1 ∈ rs ∧ p.2 ∈ rs ∧ Agree T qs x p.1 ∧ Agree T qs x p.2 ∧
    color T U e p.1 = color T U e x ∧ color T U e p.2 ≠ color T U e x
  have init : ∃ p, pair p := ⟨(x,y),hx,hy,.refl _ _ _,hxy,rfl,Ne.symm hc⟩
  obtain ⟨⟨u,v⟩,⟨hu,hv,hxu,hxv,huc,hvc⟩,hmax⟩ :=
    maximal (v := fun p : R × R => (common T old p.1 p.2).length) old.length
      init fun _ _ => (common_sub _ _ _ _).length_le
  have huv := hxu.symm.trans hxv
  refine ⟨u,hu,hxu,huc,doubled_of_two hs f g hn (common_sub _ _ _ _) hu hv
    (agree_common _ _ _ _) (fun he => hvc (he.symm.trans huc)) ?_⟩
  intro z hz huz
  have hxz := hxu.trans (huz.mono (huv.sub_common sub.subset))
  by_cases hz' : color T U e z = color T U e x
  · left
    have hm := hmax (z,v) ⟨hz,hv,hxz,hxv,hz',hvc⟩
    change (common T old z v).length ≤ (common T old u v).length at hm
    rw [common_symm T old z v, common_symm T old u v] at hm
    have hvz := (agree_common T old u v).symm.trans huz
    rw [common_symm T old u v] at hvz
    exact Classical.byContradiction fun he =>
      Nat.not_lt_of_ge hm (interval_length nd hvz he)
  · right
    have hm := hmax (u,z) ⟨hu,hz,hxu,hxz,huc,hz'⟩
    exact Classical.byContradiction fun he =>
      Nat.not_lt_of_ge hm (interval_length nd huz he)

theorem MixedCriterion.symm (hm : MixedCriterion T U rs old e) (hs : Shared T U old) :
    MixedCriterion U T rs old e := by
  intro qs sub x hx y hy ha hc
  rw [color_symm U T, color_symm U T] at hc
  have ho := shared_sub hs sub
  obtain ⟨z,hz,hxz,hc',w,hw,hne,hzw⟩ :=
    hm qs sub x hx y hy (ha.other (SharedSymm ho)) hc
  rw [color_symm T U, color_symm T U] at hc'
  exact ⟨z,hz,hxz.other ho,hc',w,hw,hne,hzw.other hs⟩

private theorem preserve (hm : MixedCriterion T U rs old e) (hs : Shared T U old)
    (f : Full T rs (e :: old)) (g : Full U rs (e :: old))
    (sub : qs.Sublist old) (hx : x ∈ rs) (h : Isolates T rs (e :: qs) x) :
    Isolates U rs (e :: qs) x := by
  intro y hy ha
  obtain ⟨hu,ha'⟩ := agree_cons.mp ha
  have ht := ha'.other (SharedSymm (shared_sub hs sub))
  by_cases he : T e x = T e y
  · exact h y hy (agree_cons.mpr ⟨he,ht⟩)
  have hc : color T U e x ≠ color T U e y := opposite_iff.mpr (.inr ⟨he,hu⟩)
  obtain ⟨z,hz,hyz,hc',w,hw,hne,hzw⟩ := hm qs sub y hy x hx ht.symm (Ne.symm hc)
  have hxz := ht.trans hyz
  have hz' : x ≠ z := fun eq => hc ((congrArg (color T U e) eq).trans hc')
  have hw' : x ≠ w := fun eq => hc (((congrArg (color T U e) eq).trans
    (equal_color hs f g hw hz hzw.symm)).trans hc')
  have h1 : T e x ≠ T e z := fun eq =>
    hz' (h z hz (agree_cons.mpr ⟨eq,hxz⟩)).symm
  have h2 : T e x ≠ T e w := fun eq =>
    hw' (h w hw (agree_cons.mpr ⟨eq,hxz.trans (hzw.mono sub.subset)⟩)).symm
  have h3 := f.split hz hw hne hzw
  exfalso
  revert h1 h2 h3
  cases T e x <;> cases T e z <;> cases T e w <;> decide

theorem MixedCriterion.named (hm : MixedCriterion T U rs old e) (hs : Shared T U old)
    (f : Full T rs (e :: old)) (g : Full U rs (e :: old)) :
    Named T U rs (e :: old) := by
  intro qs sub x hx
  rcases List.sublist_cons_iff.mp sub with tail | ⟨us,rfl,tail⟩
  · have h := shared_sub hs tail
    exact ⟨fun ih y hy ha => ih y hy (ha.other (SharedSymm h)),
      fun ih y hy ha => ih y hy (ha.other h)⟩
  · exact ⟨preserve hm hs f g tail hx,preserve (hm.symm hs) (SharedSymm hs) g f tail hx⟩

theorem named_iff_mixed (nd : old.Nodup) (hs : Shared T U old)
    (f : Full T rs (e :: old)) (g : Full U rs (e :: old)) :
    Named T U rs (e :: old) ↔ MixedCriterion T U rs old e :=
  ⟨fun h => h.mixed nd hs f g,fun h => h.named hs f g⟩

/-- Against any occupied word of the opposite color, an old singleton is
at distance at least two. -/
theorem one_gap (hm : MixedCriterion T U rs old e) (nd : old.Nodup)
    (hs : Shared T U old) (f : Full T rs (e :: old)) (g : Full U rs (e :: old))
    (hx : x ∈ rs) (hy : y ∈ rs) (one : Isolates T rs old x)
    (hc : color T U e x ≠ color T U e y) :
    (common T old x y).length + 2 ≤ old.length := by
  obtain ⟨z,hz,hxz,he,hz'⟩ := hm _ (common_sub _ _ _ _) x hx y hy (agree_common _ _ _ _) hc
  have no : ¬ Agree T old x z := fun ha => one.not_doubled ((one z hz ha) ▸ hz')
  have hyz := (agree_common T old x y).symm.trans hxz
  rw [common_symm T old x y] at hyz ⊢
  have lt := interval_length nd hyz no
  have lt' : (common T old y z).length < old.length :=
    common_lt fun ha => hc (he.symm.trans (equal_color hs f g hz hy ha.symm))
  omega

/-- Against another singleton the distance is at least three. -/
theorem two_gap (hm : MixedCriterion T U rs old e) (nd : old.Nodup)
    (hs : Shared T U old) (f : Full T rs (e :: old)) (g : Full U rs (e :: old))
    (hx : x ∈ rs) (hy : y ∈ rs) (sx : Isolates T rs old x) (sy : Isolates T rs old y)
    (hc : color T U e x ≠ color T U e y) :
    (common T old x y).length + 3 ≤ old.length := by
  obtain ⟨z,hz,hyz,he,hz'⟩ := hm _ (common_sub _ _ _ _) y hy x hx
    (agree_common T old x y).symm (Ne.symm hc)
  have no : ¬ Agree T old y z := fun ha => sy.not_doubled ((sy z hz ha) ▸ hz')
  have lt := interval_length nd ((agree_common T old x y).trans hyz) no
  have lt' := one_gap hm nd hs f g hx hz sx (fun h => hc (h.trans he))
  omega

end ProbeFork.Rows
