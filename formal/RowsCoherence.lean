import RowsOrientation

/-!
Two monochromatic cells of opposite colors are disjoint. Matching the
splits on their joint refinement makes their orientations incompatible
unless at least one cell's split is balanced. This is the role of the
three-test profile in the two-purchase result.
-/

namespace ProbeFork.Rows.Two

variable {Q R : Type} {T U : Table Q R} {rs : List R}
  {old : List Q} {q r e : Q} {i j c d : Bool}

private theorem opposite_cells (a : Mono T U (keep T rs q i) e c)
    (b : Mono T U (keep T rs r j) e d) (ne : c ≠ d) :
    keep T (keep T rs q (!i)) r j = keep T rs r j := by
  rw [keep_comm]
  apply List.filter_eq_self.mpr
  intro x hx
  have diff : T q x ≠ i := by
    intro eq
    have member : x ∈ keep T rs q i :=
      List.mem_filter.mpr ⟨(List.mem_filter.mp hx).1,beq_iff_eq.mpr eq⟩
    exact ne ((a x member).symm.trans (b x hx))
  revert diff
  cases T q x <;> cases i <;> decide

theorem same_orientation (hs : Shared T U old) (profiles : Triples T U rs old e)
    (hq : q ∈ old) (hr : r ∈ old)
    (a : Mono T U (keep T rs q i) e c) (ua : Unequal T (keep T rs q i) e)
    (b : Mono T U (keep T rs r j) e d) (ub : Unequal T (keep T rs r j) e) : c = d := by
  have eq := hs q hq
  have total := lock eq profiles.single (profiles.pair q hq) a ua
  have rest := total.rest eq a.aligned
  apply Classical.byContradiction
  intro ne
  by_cases same : q = r
  · subst r
    by_cases bits : j = i
    · subst j
      exact ne (ua.unique a.aligned b.aligned)
    · have opp : j = !i := by revert bits;cases i <;> cases j <;> decide
      subst j
      exact ne (ub.unique rest b.aligned)
  have total' := lock (hs r hr) profiles.single (profiles.pair r hr) b ub
  have balanced : (keep T rs e false).length = (keep T rs e true).length :=
    Classical.byContradiction fun hn => ne (Unequal.unique hn total total')
  have residual : Unequal T (keep T rs q (!i)) e := by
    intro eq'
    rw [split_count T rs q e i false,split_count T rs q e i true,eq'] at balanced
    exact ua (Nat.add_right_cancel balanced)
  have inside := opposite_cells a b ne
  have inner := strip_cell eq (profiles.pair q hq) a.aligned.perm
  have refined := strip_cell eq (profiles.triple q hq r hr same) (mono_perm_tail a (hs r hr))
  have rest' : Aligned T U (keep T rs q (!i)) e d :=
    lock (hs r hr) inner refined (i := j) (by rw [inside];exact b) (by rw [inside];exact ub)
  exact ne (residual.unique rest rest')

/-- A global answer exchange works simultaneously for every imbalanced
monochromatic cell. -/
theorem coherent (hs : Shared T U old) (profiles : Triples T U rs old e) :
    ∃ c, Aligned T U rs e c ∧
      ∀ q ∈ old, ∀ i d, Mono T U (keep T rs q i) e d → Unequal T (keep T rs q i) e → c = d := by
  by_cases active : ∃ q ∈ old, ∃ i c,
      Mono T U (keep T rs q i) e c ∧ Unequal T (keep T rs q i) e
  · obtain ⟨q,hq,i,c,mono,skew⟩ := active
    exact ⟨c,lock (hs q hq) profiles.single (profiles.pair q hq) mono skew,
      fun _ hr _ _ a b => same_orientation hs profiles hq hr mono skew a b⟩
  · obtain ⟨c,hc⟩ := oriented profiles.single
    exact ⟨c,hc,fun q hq i d a b => False.elim (active ⟨q,hq,i,d,a,b⟩)⟩

def Visible (T : Table Q R) (rs : List R) (e : Q) : Prop :=
  ∃ i, (keep T rs e i).length = 1

def Flags (T U : Table Q R) (rs : List R) (menu : List Q) : Prop :=
  ∀ x ∈ rs, Covers T U rs rs menu 2 x x ∧ Covers U T rs rs menu 2 x x

theorem Flags.symm (h : Flags T U rs old) : Flags U T rs old :=
  fun x hx => (h x hx).symm

theorem flags_of_named (h : Named T U rs old) : Flags T U rs old :=
  fun _ hx => ⟨h.covers hx 2,h.symm.covers hx 2⟩

theorem monochrome (hs : Shared T U old)
    (h : Flags T U rs (e :: old)) (hq : q ∈ old) (visible : Visible T (keep T rs q i) e) :
    ∃ c, Mono T U (keep T rs q i) e c := by
  obtain ⟨j,one⟩ := visible
  obtain ⟨x,hx⟩ := List.exists_mem_of_length_pos (Nat.lt_of_lt_of_eq (by decide : 0 < 1) one.symm)
  obtain ⟨hxq,hxj⟩ := List.mem_filter.mp hx
  obtain ⟨hm,hxi⟩ := List.mem_filter.mp hxq
  have first := beq_iff_eq.mp hxi
  have second := beq_iff_eq.mp hxj
  have only : Isolates T rs [q,e] x := by
    intro y hy ha
    have hy' : y ∈ keep T (keep T rs q i) e j :=
      List.mem_filter.mpr ⟨List.mem_filter.mpr ⟨hy,beq_iff_eq.mpr
        ((ha q List.mem_cons_self).symm.trans first)⟩,
          beq_iff_eq.mpr ((ha e (by simp)).symm.trans second)⟩
    rw [singleton_eq hx one] at hy'
    exact List.mem_singleton.mp hy'
  have other := (h x hm).1 [q,e] (by simp [List.cons_subset,hq]) (Nat.le_refl _) only
  refine ⟨color T U e x,?_⟩
  intro y hy
  obtain ⟨hy',hyi⟩ := List.mem_filter.mp hy
  have eq := first.trans (beq_iff_eq.mp hyi).symm
  by_cases same : y = x
  · rw [same]
  have neT : T e x ≠ T e y := by
    intro he
    exact same (only y hy' (agree_cons.mpr ⟨eq,agree_cons.mpr ⟨he,by simp [Agree]⟩⟩))
  have neU : U e x ≠ U e y := by
    intro he
    rw [hs q hq] at eq
    exact same (other y hy' (agree_cons.mpr ⟨eq,agree_cons.mpr ⟨he,by simp [Agree]⟩⟩))
  unfold color
  revert neT neU
  cases T e x <;> cases T e y <;> cases U e x <;> cases U e y <;> decide

theorem single_gain (hs : Shared T U old) (hd : Flags T U rs (e :: old))
    (hq : q ∈ old) (coherent : ∀ d, Mono T U (keep T rs q i) e d →
      Unequal T (keep T rs q i) e → c = d) (j : Bool) :
    singleton (keep T (keep T rs q i) e j) =
    singleton (keep U (keep U rs q i) e (j ^^ c)) := by
  have same : keep U rs q i = keep T rs q i := by simp only [keep,hs q hq]
  rw [same]
  by_cases mono : ∃ d, Mono T U (keep T rs q i) e d
  · obtain ⟨d,h⟩ := mono
    have aligned := h.aligned
    unfold singleton
    by_cases un : Unequal T (keep T rs q i) e
    · rw [coherent d h un,aligned j]
    have eq : (keep T (keep T rs q i) e false).length = (keep T (keep T rs q i) e true).length :=
      Classical.byContradiction un
    apply congrArg (fun length : Nat => if length = 1 then 1 else 0)
    have left := aligned false
    have right := aligned true
    cases d <;> cases c <;> cases j <;>
      simp only [Bool.false_xor,Bool.true_xor,Bool.not_false,Bool.not_true] at left right ⊢ <;>
      omega
  · have absent : ¬ Visible T (keep T rs q i) e :=
      fun vis => mono (monochrome hs hd hq vis)
    have absent' : ¬ Visible U (keep T rs q i) e := by
      intro vis
      rw [← same] at vis
      obtain ⟨d,h⟩ := monochrome (SharedSymm hs) hd.symm hq vis
      rw [same] at h
      exact mono ⟨d,fun z hz => (color_symm T U e z).trans (h z hz)⟩
    have no : (keep T (keep T rs q i) e j).length ≠ 1 := fun he => absent ⟨j,he⟩
    have no' : (keep U (keep T rs q i) e (j ^^ c)).length ≠ 1 := fun he => absent' ⟨_,he⟩
    simp [singleton,no,no']

end ProbeFork.Rows.Two
