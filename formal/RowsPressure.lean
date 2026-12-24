import RowsTwo

/-!
What a two-purchase value gap forces when only one- and two-test
profiles are supplied. There must be two eligible ordinary cells with
unequal, oppositely oriented splits on the distinguished test.
-/

namespace ProbeFork.Rows.Two

variable {Q R : Type} {T U : Table Q R} {rs : List R} {e q r : Q}
  {old : List Q} {i j c d : Bool}

structure Pairs (T U : Table Q R) (rs : List R) (old : List Q) (e : Q) : Prop where
  single : (law T rs [e]).Perm (law U rs [e])
  pair : ∀ q ∈ old, (law T rs [q,e]).Perm (law U rs [q,e])

theorem Pairs.symm (p : Pairs T U rs old e) : Pairs U T rs old e :=
  ⟨p.single.symm,fun _ hq => (p.pair _ hq).symm⟩

structure Mark (T U : Table Q R) (rs : List R) (old : List Q)
    (e q : Q) (i c : Bool) : Prop where
  member : q ∈ old
  mono : Mono T U (keep T rs q i) e c
  skew : Unequal T (keep T rs q i) e
  visible : Visible T (keep T rs q i) e

theorem Mark.parent (h : Mark T U rs old e q i c)
    (hs : Shared T U old) (hp : Pairs T U rs old e) : Aligned T U rs e c :=
  lock (hs q h.member) hp.single (hp.pair q h.member) h.mono h.skew

theorem Mark.nonempty (h : Mark T U rs old e q i c) :
    0 < (keep T rs q i).length := by
  obtain ⟨k,hk⟩ := h.visible
  have := split_size T (keep T rs q i) e k
  omega

theorem Mark.excludes (a : Mark T U rs old e q i c) (b : Mark T U rs old e r j d)
    (diff : c ≠ d) {x : R} (hx : x ∈ keep T rs r j) : T q x = !i := by
  have ne : T q x ≠ i := by
    intro eq
    have hx' : x ∈ keep T rs q i := List.mem_filter.mpr
      ⟨(List.mem_filter.mp hx).1,beq_iff_eq.mpr eq⟩
    exact diff ((a.mono _ hx').symm.trans (b.mono _ hx))
  revert ne
  cases T q x <;> cases i <;> decide

theorem Mark.differs (a : Mark T U rs old e q i c) (b : Mark T U rs old e r j d)
    (diff : c ≠ d) (hs : Shared T U old) (hp : Pairs T U rs old e) : q ≠ r := by
  intro h
  subst r
  by_cases same : j = i
  · subst j
    exact diff (a.skew.unique a.mono.aligned b.mono.aligned)
  · have other : j = !i := by revert same;cases j <;> cases i <;> decide
    subst j
    have rest := (a.parent hs hp).rest (hs q a.member) a.mono.aligned
    exact diff (b.skew.unique rest b.mono.aligned)

theorem both_orientations (a : Mark T U rs old e q i c) (b : Mark T U rs old e r j d)
    (diff : c ≠ d) (hs : Shared T U old) (hp : Pairs T U rs old e) :
    ∀ k, Aligned T U rs e k := by
  intro k
  have cases' : k = c ∨ k = d := by
    revert diff
    cases k <;> cases c <;> cases d <;> decide
  rcases cases' with rfl | rfl
  · exact a.parent hs hp
  · exact b.parent hs hp

private theorem witness (hs : Shared T U old) (hf : Flags T U rs (e :: old))
    (hq : q ∈ old)
    (bad : singleton (keep T (keep T rs q i) e j) ≠
      singleton (keep U (keep U rs q i) e (j ^^ c))) :
    ∃ d, Mark T U rs old e q i d ∧ c ≠ d := by
  have same : keep U rs q i = keep T rs q i := by simp only [keep,hs q hq]
  have visible : Visible T (keep T rs q i) e := by
    apply Classical.byContradiction
    intro no
    have notU : (keep U (keep U rs q i) e (j ^^ c)).length ≠ 1 := by
      intro one
      obtain ⟨k,h⟩ := monochrome (SharedSymm hs) hf.symm hq ⟨_,one⟩
      have eq := h.aligned (j ^^ c)
      rw [same] at eq one
      exact no ⟨_,eq.symm.trans one⟩
    have notT : (keep T (keep T rs q i) e j).length ≠ 1 := fun he => no ⟨j,he⟩
    exact bad (by simp [singleton,notT,notU])
  apply Classical.byContradiction
  intro no
  apply bad
  apply single_gain hs hf hq _ j
  exact fun d mono skew => Classical.byContradiction fun ne =>
    no ⟨d,⟨hq,mono,skew,visible⟩,ne⟩

variable [DecidableEq Q]

private theorem obstruction (hs : Shared T U old) (hf : Flags T U rs (e :: old))
    (aligned : Aligned T U rs e c)
    (diff : forced T rs (e :: old) 1 e ≠ forced U rs (e :: old) 1 e) :
    ∃ q i d, Mark T U rs old e q i d ∧ c ≠ d := by
  apply Classical.byContradiction
  intro no
  have gain (i : Bool) (q : Q) (hq : q ∈ old) (j : Bool) :
      singleton (keep T (keep T rs q j) e i) =
        singleton (keep U (keep U rs q j) e (i ^^ c)) := by
    apply Classical.byContradiction
    intro bad
    obtain ⟨d,mark,ne⟩ := witness hs hf hq bad
    exact no ⟨q,j,d,mark,ne⟩
  have child (i : Bool) : bellman T (keep T rs e i) old 1 =
      bellman U (keep U rs e (i ^^ c)) old 1 := by
    rw [bellman_succ,bellman_succ]
    apply best_congr (by rw [singleton,singleton,aligned i])
    intro q hq
    rw [forced,forced,bellman,bellman,bellman,bellman,
      keep_comm T rs e q i false,keep_comm T rs e q i true,
      keep_comm U rs e q _ false,keep_comm U rs e q _ true,gain i q hq,gain i q hq]
  apply diff
  rw [forced,forced,List.erase_cons_head,child false,child true]
  cases c <;> simp [Nat.add_comm]

theorem opposite_marks (hs : Shared T U old) (hf : Flags T U rs (e :: old))
    (hp : Pairs T U rs old e)
    (diff : forced T rs (e :: old) 1 e ≠ forced U rs (e :: old) 1 e) :
    ∃ q i c r j d, Mark T U rs old e q i c ∧ Mark T U rs old e r j d ∧ c ≠ d := by
  obtain ⟨p,h⟩ := oriented hp.single
  obtain ⟨q,i,c,a,_⟩ := obstruction hs hf h diff
  obtain ⟨r,j,d,b,ne⟩ := obstruction hs hf (a.parent hs hp) diff
  exact ⟨q,i,c,r,j,d,a,b,ne⟩

theorem forced_gap (nd : rs.Nodup) (hs : Shared T U old) (hf : Flags T U rs (e :: old))
    (gap : bellman T rs (e :: old) 2 < bellman U rs (e :: old) 2) :
    bellman T rs (e :: old) 2 < forced U rs (e :: old) 1 e := by
  rw [bellman_succ,bellman_succ] at gap
  rcases best_cases (singleton rs) (forced U rs (e :: old) 1) (e :: old) with he | ⟨q,hq,he⟩
  · rw [he] at gap
    exact False.elim (Nat.not_lt_of_ge (base_le_best _ _ _) gap)
  rw [he] at gap
  rcases List.mem_cons.mp hq with rfl | ho
  · exact gap
  rw [← ordinary_value nd hf hq (hs q ho)] at gap
  exact False.elim (Nat.not_lt_of_ge (le_best hq _ _) gap)

theorem low_value (ft : Resolves T rs (e :: old))
    (aligned : ∀ c, Aligned T U rs e c)
    (gap : bellman T rs (e :: old) 2 < forced U rs (e :: old) 1 e) :
    bellman T rs (e :: old) 2 ≤ 1 := by
  have same (j : Bool) : (keep T rs e j).length = (keep U rs e j).length :=
    by simpa using aligned false j
  have eq : (keep T rs e false).length = (keep T rs e true).length :=
    (aligned true false).trans (same true).symm
  by_cases few : (keep T rs e false).length ≤ 2
  · have full (i : Bool) := ft.after (q := e) List.mem_cons_self i
    rw [forced] at gap
    have left := bellman_le_rows U (keep U rs e false) ((e :: old).erase e) 1
    have right := bellman_le_rows U (keep U rs e true) ((e :: old).erase e) 1
    have le : forced T rs (e :: old) 1 e ≤ bellman T rs (e :: old) 2 :=
      forced_upper T rs 1 List.mem_cons_self
    rw [forced,solves_small (full false) few,solves_small (full true) (by omega),
      same false,same true] at le
    omega
  · have upper (i : Bool) : bellman U (keep U rs e i) ((e :: old).erase e) 1 < 2 := by
      exact (capacity _ _ _ 1).2 (by rw [← same];cases i <;> omega)
    rw [forced] at gap
    have a := upper false
    have b := upper true
    omega

end ProbeFork.Rows.Two
