import FlagProfiles

/-!
Align the two supports by a regular test j. On the alternating face use
the endpoint with j=0 as the name of an edge, and report its supported
endpoint. On the common face keep the full word as its own name.
-/

namespace ProbeFork.Robust

variable {Q : Type} [DecidableEq Q] {xs : List Q} {S T : Support Q}
  {f j : Q} {k : Nat} {b : Bool} {x y : Word Q}

open scoped Classical

def Origin (S : Support Q) (f : Q) (b : Bool) (j : Q) (x : Word Q) :=
  (x f = b ∧ x j = false) ∨ (x f ≠ b ∧ S x)

noncomputable def origins (xs : List Q) (S : Support Q) (f : Q) (b : Bool) (j : Q) :=
  (cube xs).filter fun x => decide (Origin S f b j x)

noncomputable def emit (S : Support Q) (j : Q) (x : Word Q) := if S x then x else turn x j

noncomputable def instrument (S : Support Q) (j : Q) : Table Q (Word Q) :=
  fun i x => emit S j x i

theorem regular_shared (S T : Support Q) (j i : Q) (hi : i ≠ j) :
    instrument S j i = instrument T j i := by
  funext x
  unfold instrument emit
  split <;> split <;> simp [hi]

theorem Single.same_rows (s : Single S T f b) (xs : List Q) (j : Q) :
    origins xs S f b j = origins xs T f b j := by
  apply List.filter_congr
  intro x _
  apply Bool.eq_iff_iff.mpr
  by_cases h : x f = b
  · simp [Origin,h]
  · simp [Origin,h,s.common x h]

theorem Face.selected (a : Face S f b) (hj : j ≠ f) (ho : Origin S f b j y) :
    S (emit S j y) := by
  unfold emit
  split
  · assumption
  · rename_i hn
    rcases ho with ⟨h,_⟩ | ⟨_,hy⟩
    · exact (a y h _ hj).mpr hn
    · exact False.elim (hn hy)

theorem Face.preimage (a : Face S f b) (hj : j ≠ f) (hx : S x) :
    ∃ y, (Origin S f b j y ∧ emit S j y = x) ∧
      ∀ z, Origin S f b j z → emit S j z = x → z = y := by
  have cases' : ∀ z, emit S j z = x → z = x ∨ z = turn x j := by
    intro z he
    unfold emit at he
    split at he
    · exact .inl he
    · exact .inr (by rw [← he,turn_twice])
  have he : turn x j f = x f := turn_else _ (Ne.symm hj)
  by_cases hf : x f = b
  · have no : ¬ S (turn x j) := fun h => (a x hf j hj).mp h hx
    cases hit : x j with
    | false =>
      refine ⟨x,⟨.inl ⟨hf,hit⟩,ite_eq_left hx⟩,?_⟩
      intro z ho hz
      rcases cases' z hz with h | h
      · exact h
      · subst z; simp [Origin,he,hf,hit] at ho
    | true =>
      refine ⟨turn x j,⟨.inl ⟨he.trans hf,by simp [hit]⟩,by simp [emit,no]⟩,?_⟩
      intro z ho hz
      rcases cases' z hz with h | h
      · subst z; simp [Origin,hf,hit] at ho
      · exact h
  · refine ⟨x,⟨.inr ⟨hf,hx⟩,ite_eq_left hx⟩,?_⟩
    intro z ho hz
    rcases cases' z hz with h | h
    · exact h
    · subst z
      have hs : S (turn x j) := (ho.resolve_left (fun h => hf (he.symm.trans h.1))).2
      exact (ite_eq_left hs).symm.trans hz

theorem origin_cell (c : Coordinates xs) (S : Support Q) (f j : Q) (b : Bool) (x : Word Q) :
    cell (instrument S j) (origins xs S f b j) xs x =
    size xs (fun y => Origin S f b j y ∧ emit S j y = x) := by
  unfold cell origins size countWhere
  rw [List.filter_filter]
  apply congrArg List.length
  apply List.filter_congr
  intro y _
  have he : (∀ i ∈ xs, instrument S j i y = x i) ↔ emit S j y = x :=
    ⟨fun h => funext fun i => h i (c.all i),fun e i _ => congrFun e i⟩
  apply Bool.eq_iff_iff.mpr
  simp [he,and_comm]

theorem Face.instrument (a : Face S f b) (c : Coordinates xs) (hj : j ≠ f) :
    Represents (Robust.instrument S j) (origins xs S f b j) xs S := by
  intro x
  rw [origin_cell c]
  by_cases hx : S x
  · obtain ⟨y,⟨ho,he⟩,uniq⟩ := a.preimage hj hx
    rw [indicator,ite_eq_left hx]
    exact count_exact_one (cube_nodup c.unique) (c.mem y)
      (fun z => ⟨fun h => uniq z h.1 h.2,fun e => e ▸ And.intro ho he⟩)
  · rw [indicator,ite_eq_right hx]
    apply count_empty
    rintro y ⟨ho,he⟩
    exact hx (he ▸ a.selected hj ho)

/-- All noiseless assumptions in the same format as the original
    benchmark, with one distinguished regular test. -/
structure Aligned (xs : List Q) (k : Nat) (j : Q) (S T : Support Q)
    (rows : List (Word Q)) : Prop where
  left : Represents (instrument S j) rows xs S
  right : Represents (instrument T j) rows xs T
  same : Matched (instrument S j) (instrument T j) rows xs k
  shared : ∀ i, i ≠ j → instrument S j i = instrument T j i
  oldLeft : 2 ∈ profile (instrument S j) rows (xs.erase j)
  oldRight : 2 ∈ profile (instrument T j) rows (xs.erase j)
  distinctLeft : profile (instrument S j) rows xs = List.replicate rows.length 1
  distinctRight : profile (instrument T j) rows xs = List.replicate rows.length 1

theorem Single.aligned (s : Single S T f b) (c : Coordinates xs)
    (hj : j ≠ f) (eq : twins xs S f b = twins xs T f b) (hk : xs.length = k+2)
    (tie : Tie S j) : Aligned xs k j S T (origins xs S f b j) := by
  have a := s.face.instrument c hj
  have v := s.symm.face.instrument c hj
  rw [← s.same_rows xs j] at v
  have other : Tie T j := by
    obtain ⟨x,hx⟩ := tie
    exact ⟨x,(edge_two T x j).mp ((s.regular_counts hj x).symm.trans ((edge_two _ _ _).mpr hx))⟩
  exact ⟨a,v,s.matched c a v eq hk,regular_shared S T j,
    (a.tie c _).mpr tie,(v.tie c _).mpr other,a.full c,v.full c⟩

end ProbeFork.Robust
