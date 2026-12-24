import RowsLift

/-!
A pair with exactly one exceptional fixed-set profile. Every parity
extension moves this exception up one order. Including both new shares
doubles each multiplicity in the original histogram.
-/

namespace ProbeFork.Rows.Defect

variable {Q R : Type} {T U : Table Q R} {rs : List R} {old bad : List Q}
  {e : Q} {k n a b f : Nat}

def ExceptOne (T U : Table Q R) (rs : List R) (old : List Q)
    (e : Q) (bad : List Q) (k : Nat) : Prop :=
  ∀ qs, qs.Sublist (e :: old) →
    ((law T rs qs).Perm (law U rs qs) ↔ qs ≠ e :: bad) ∧
    (qs.length ≤ k → law T rs qs = law U rs qs)

private theorem doubled_iff (xs ys : List Nat) :
    (xs ++ xs).Perm (ys ++ ys) ↔ xs.Perm ys := by
  constructor
  · intro h
    apply List.perm_iff_count.mpr
    intro z
    have eq := h.count_eq z
    rw [List.count_append,List.count_append] at eq
    omega
  · exact fun h => h.append h

private theorem both_iff (e : Q) (us bad : List Q) :
    some e :: none :: us.map some ≠ some e :: more bad ↔ e :: us ≠ e :: bad := by
  simp only [more,ne_eq,List.cons.injEq,true_and,
    List.map_inj_right (show ∀ x y : Q, some x = some y → x = y from
      fun _ _ h => Option.some.inj h)]

variable [DecidableEq Q]

theorem ExceptOne.step (h : ExceptOne T U rs old e bad k)
    (hs : Shared T U old) (he : e ∉ old) :
    ExceptOne (lift T e) (lift U e) (expand rs) (more old) (some e) (more bad) (k+1) := by
  intro qs hq
  obtain ⟨us,hu,shape⟩ := subset_shape hq
  have fresh : e ∉ us := fun hm => he (hu.subset hm)
  rcases shape with rfl | ⟨m,rfl⟩ | rfl
  · rw [law_none T rs fresh,law_none U rs fresh,hs.law_eq rs hu]
    have ne : us.map some ≠ some e :: more bad := by
      intro eq
      have hm : some e ∈ us.map some := by rw [eq];exact List.mem_cons_self
      exact fresh (by simpa using hm)
    exact ⟨iff_of_true (.refl _) ne,fun _ => rfl⟩
  · rw [law_one T rs fresh,law_one U rs fresh,hs.law_eq rs hu]
    have ne : share e m :: us.map some ≠ some e :: more bad := by
      intro eq
      have hm : none ∈ share e m :: us.map some := by
        rw [eq]
        exact List.mem_cons_of_mem _ List.mem_cons_self
      cases m
      · cases eq
      · simp [share] at hm
    exact ⟨iff_of_true (.refl _) ne,fun _ => rfl⟩
  · obtain ⟨hp,hc⟩ := h (e :: us) (.cons_cons _ hu)
    have left := both_perm T rs fresh
    have right := both_perm U rs fresh
    constructor
    · rw [both_iff]
      constructor
      · exact fun good => hp.mp ((doubled_iff _ _).mp
          (left.symm.trans (good.trans right)))
      · exact fun ne => left.trans (((doubled_iff _ _).mpr (hp.mpr ne)).trans right.symm)
    · intro le
      simp only [List.length_cons,List.length_map] at le
      have eq := hc (Nat.le_of_succ_le_succ le)
      rw [law_both T rs fresh,law_both U rs fresh,eq]
      rw [law,law] at eq
      obtain ⟨h0,h1⟩ := List.append_inj eq (by rw [law_length,law_length])
      rw [h0,h1]

structure PartialMatch (T U : Table Q R) (rs : List R) (old : List Q)
    (e : Q) (bad : List Q) (k n a b f : Nat) : Prop where
  probes : (e :: old).Nodup
  distinct : rs.Nodup
  width : (e :: old).length = k+5
  count : rs.length = n
  shared : Shared T U old
  collision : 2 ∈ law T rs old
  leftFull : Full T rs (e :: old)
  rightFull : Full U rs (e :: old)
  named : Named T U rs (e :: old)
  subset : bad.Sublist old
  order : (e :: bad).length = k+2
  profiles : ExceptOne T U rs old e bad k
  left : Optimum T rs (e :: old) (k+1) a
  right : Optimum U rs (e :: old) (k+1) b
  fixedLeft : FixedOptimum T rs (e :: old) (k+1) f
  fixedRight : FixedOptimum U rs (e :: old) (k+1) f

theorem PartialMatch.step (h : PartialMatch T U rs old e bad k n a b f) :
    PartialMatch (lift T e) (lift U e) (expand rs) (more old) (some e)
      (more bad) (k+1) (2*n) (2*a) (2*b) (2*f) := by
  have he := (List.nodup_cons.mp h.probes).1
  have hw : law (lift T e) (expand rs) (more old) =
      law T rs old ++ law T rs old := law_one T rs he false
  have col : 2 ∈ law (lift T e) (expand rs) (more old) := by
    rw [hw]
    exact List.mem_append.mpr (.inl h.collision)
  have width : (some e :: more old).length = k+1+5 := by
    have len := h.width
    simp only [more,List.length_cons,List.length_map] at len ⊢
    omega
  have order : (some e :: more bad).length = k+1+2 := by
    have len := h.order
    simp only [more,List.length_cons,List.length_map] at len ⊢
    omega
  exact ⟨new_menu h.probes,expand_nodup h.distinct,width,by rw [expand_length,h.count],
    h.shared.more e,col,h.leftFull.step he,h.rightFull.step he,h.named.step he,
    .cons_cons none (h.subset.map some),order,h.profiles.step h.shared he,h.left.step he,
    h.right.step he,h.fixedLeft.step he,h.fixedRight.step he⟩

def missing (p : Pair) (bad : List p.Query) : (d : Nat) → List (p.stage d).Query
  | 0 => bad
  | d+1 => more (missing p bad d)

abbrev Holds (p : Pair) (bad : List p.Query) (k n a b f : Nat) : Prop :=
  letI := p.eqQuery
  PartialMatch p.left p.right p.rows p.old p.special bad k n a b f

theorem lift_all {p : Pair} {bad : List p.Query} (h : Holds p bad k n a b f) (d : Nat) :
    Holds (p.stage d) (missing p bad d) (k+d) (2^d*n) (2^d*a) (2^d*b) (2^d*f) := by
  induction d with
  | zero => simpa [Pair.stage,missing] using h
  | succ d ih =>
    letI := (p.stage d).eqQuery
    rw [Nat.pow_succ,Nat.mul_comm (2^d) 2]
    simp only [Nat.mul_assoc,Nat.add_succ]
    exact PartialMatch.step ih

end ProbeFork.Rows.Defect
