import RowsFreeCounts
import Projection

/-!
Orienting the two answers of the changed test. A matched unordered split
may agree either directly or after exchanging zero and one. An unequal
child split has a unique orientation. If both children and their union
match, this orientation must also work for the union.
-/

namespace ProbeFork.Rows.Two

variable {Q R : Type} {T U : Table Q R} {rs : List R} {old menu tests : List Q}
  {q e : Q} {i c d : Bool}

def Aligned (T U : Table Q R) (rs : List R) (e : Q) (c : Bool) : Prop :=
  ∀ j, (keep T rs e j).length = (keep U rs e (j ^^ c)).length

def Unequal (T : Table Q R) (rs : List R) (e : Q) : Prop :=
  (keep T rs e false).length ≠ (keep T rs e true).length

def Mono (T U : Table Q R) (rs : List R) (e : Q) (c : Bool) : Prop :=
  ∀ x ∈ rs, color T U e x = c

theorem Mono.sub {us : List R} (h : Mono T U rs e c) (sub : us ⊆ rs) :
    Mono T U us e c := fun _ hx => h _ (sub hx)

theorem Mono.aligned (h : Mono T U rs e c) : Aligned T U rs e c := by
  intro j
  apply congrArg List.length
  apply List.filter_congr
  intro z hz
  have he := h z hz
  unfold color at he
  rw [← he]
  cases T e z <;> cases U e z <;> cases j <;> rfl

theorem Aligned.perm (h : Aligned T U rs e c) :
    (law T rs [e]).Perm (law U rs [e]) := by
  have a := h false
  have b := h true
  simp only [law,List.singleton_append]
  rw [a,b]
  cases c
  · exact .refl _
  · exact List.Perm.swap _ _ []

theorem oriented (h : (law T rs [e]).Perm (law U rs [e])) :
    ∃ c, Aligned T U rs e c := by
  simp only [law,List.singleton_append] at h
  have hm : (keep T rs e false).length ∈ [(keep U rs e false).length,
      (keep U rs e true).length] := h.subset List.mem_cons_self
  have h1 := length_split T rs e
  have h2 := length_split U rs e
  rcases List.mem_cons.mp hm with ha | hb
  · refine ⟨false,?_⟩
    intro j
    cases j
    · exact ha
    · change (keep T rs e true).length = (keep U rs e true).length
      omega
  · have ha := List.mem_singleton.mp hb
    refine ⟨true,?_⟩
    intro j
    cases j
    · exact ha
    · change (keep T rs e true).length = (keep U rs e false).length
      omega

theorem Unequal.unique (h : Unequal T rs e) (a : Aligned T U rs e c)
    (b : Aligned T U rs e d) : c = d := by
  cases c <;> cases d
  · rfl
  · exact False.elim (h ((a false).trans (b true).symm))
  · exact False.elim (h ((a false).trans (b true).symm))
  · rfl

theorem mono_perm_tail (h : Mono T U rs e c) (eq : T q = U q) :
    (law T rs [q,e]).Perm (law U rs [q,e]) := by
  have child (i : Bool) : (law T (keep T rs q i) [e]).Perm (law U (keep U rs q i) [e]) := by
    have same : keep U rs q i = keep T rs q i := by simp only [keep,eq]
    rw [same]
    exact (Mono.sub h List.filter_sublist.subset).aligned.perm
  rw [law,law]
  exact (child false).append (child true)

theorem strip_cell (eq : T q = U q)
    (whole : (law T rs (q :: tests)).Perm (law U rs (q :: tests)))
    (part : (law T (keep T rs q i) tests).Perm (law U (keep T rs q i) tests)) :
    (law T (keep T rs q (!i)) tests).Perm (law U (keep T rs q (!i)) tests) := by
  have same (j : Bool) : keep U rs q j = keep T rs q j := by simp only [keep,eq]
  rw [law,law,same,same] at whole
  cases i
  · exact (List.perm_append_left_iff _).mp ((part.symm.append_right _).trans whole)
  · exact (List.perm_append_right_iff _).mp ((part.symm.append_left _).trans whole)

theorem split_count (T : Table Q R) (rs : List R) (q e : Q) (i j : Bool) :
    (keep T rs e j).length = (keep T (keep T rs q i) e j).length +
      (keep T (keep T rs q (!i)) e j).length := by
  rw [keep_comm T rs q e i j,keep_comm T rs q e (!i) j]
  exact split_size T _ q i

theorem Aligned.rest (h : Aligned T U rs e c) (eq : T q = U q)
    (part : Aligned T U (keep T rs q i) e c) :
    Aligned T U (keep T rs q (!i)) e c := by
  intro j
  have same (k : Bool) : keep U rs q k = keep T rs q k := by simp only [keep,eq]
  have all := h j
  rw [split_count T rs q e i,split_count U rs q e i,same,same,part j] at all
  exact Nat.add_left_cancel all

theorem Aligned.merge (a : Aligned T U (keep T rs q i) e c)
    (b : Aligned T U (keep T rs q (!i)) e c) (eq : T q = U q) :
    Aligned T U rs e c := by
  intro j
  have same (k : Bool) : keep U rs q k = keep T rs q k := by simp only [keep,eq]
  rw [split_count T rs q e i,split_count U rs q e i,same,same,a j,b j]

theorem lock (eq : T q = U q)
    (total : (law T rs [e]).Perm (law U rs [e]))
    (both : (law T rs [q,e]).Perm (law U rs [q,e]))
    (mono : Mono T U (keep T rs q i) e c) (dif : Unequal T (keep T rs q i) e) :
    Aligned T U rs e c := by
  obtain ⟨a,ha⟩ := oriented total
  obtain ⟨b,hb⟩ := oriented (strip_cell eq both mono.aligned.perm)
  by_cases ac : a = c
  · exact ac ▸ ha
  by_cases bc : b = c
  · exact mono.aligned.merge (bc ▸ hb) eq
  have ab : a = b := by
    revert ac bc
    cases a <;> cases b <;> cases c <;> decide
  subst b
  have other := ha.rest eq hb
  rw [Bool.not_not] at other
  exact False.elim (ac (dif.unique other mono.aligned))

/-- Only unordered profiles of the indicated designs are used. -/
structure Triples (T U : Table Q R) (rs : List R) (old : List Q) (e : Q) : Prop where
  single : (law T rs [e]).Perm (law U rs [e])
  pair : ∀ q ∈ old, (law T rs [q,e]).Perm (law U rs [q,e])
  triple : ∀ q ∈ old, ∀ r ∈ old, q ≠ r →
    (law T rs [q,r,e]).Perm (law U rs [q,r,e])

theorem triples_of_match {k : Nat} (hm : Matched T U rs (e :: old) k)
    (hd : (e :: old).Nodup) : Triples T U rs old e := by
  have profile (qs : List Q) (nd : qs.Nodup) (sub : qs ⊆ e :: old) :
      (law T rs qs).Perm (law U rs qs) := by
    classical
    let s := (e :: old).filter (fun q => decide (q ∈ qs))
    have hs : s.Sublist (e :: old) := List.filter_sublist
    have p : qs.Perm s := by
      apply (List.perm_ext_iff_of_nodup nd (hs.nodup hd)).mpr
      intro q
      exact ⟨fun hq => List.mem_filter.mpr ⟨sub hq,decide_eq_true hq⟩,
        fun hq => of_decide_eq_true (List.mem_filter.mp hq).2⟩
    exact (law_perm T rs p).trans ((hm s hs).1.trans (law_perm U rs p).symm)
  have ne (q : Q) (hq : q ∈ old) : q ≠ e :=
    fun eq => (List.nodup_cons.mp hd).1 (eq ▸ hq)
  refine ⟨profile _ (by simp) (by simp),?_,?_⟩
  · intro q hq
    apply profile _ (by simp [ne q hq])
    simp [List.cons_subset,hq]
  · intro q hq r hr sep
    apply profile _ (by simp [ne q hq,ne r hr,sep])
    simp [List.cons_subset,hq,hr]

end ProbeFork.Rows.Two
