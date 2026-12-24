import Rows

/-!
A single parity extension. A fixed design with no shares cannot resolve
either copy of any case. A design with one or two shares has an exact
case-by-case correspondence with a design on the seed.
-/

namespace ProbeFork.Rows

variable {Q R : Type} {T U : Table Q R} {rs : List R} {e : Q} {old qs : List Q}
  {x y : R} {i j : Bool} {k n a b f : Nat}

theorem mem_expand : (x,i) ∈ expand rs ↔ x ∈ rs := by
  induction rs with
  | nil => simp [expand]
  | cons r rs ih =>
    rw [expand,List.mem_cons,List.mem_cons,ih,List.mem_cons]
    cases i <;> simp

theorem expand_nodup (h : rs.Nodup) : (expand rs).Nodup := by
  induction rs with
  | nil => exact .nil
  | cons r rs ih =>
    obtain ⟨hr,hd⟩ := List.nodup_cons.mp h
    rw [expand, List.nodup_cons, List.nodup_cons]
    exact ⟨by simp [mem_expand,hr],fun h' => hr (mem_expand.mp h'),ih hd⟩

theorem new_menu (h : (e :: old).Nodup) : (some e :: more old).Nodup := by
  obtain ⟨he,ho⟩ := List.nodup_cons.mp h
  have hm : (old.map some).Nodup := by
    clear h he
    induction old with
    | nil => exact .nil
    | cons q qs ih =>
      obtain ⟨hq,ht⟩ := List.nodup_cons.mp ho
      rw [List.map_cons,List.nodup_cons]
      exact ⟨by simpa using hq,ih ht⟩
  simp [more,he,hm]

variable [DecidableEq Q]

theorem ordinary_agree (h : e ∉ qs) :
    Agree (lift T e) (qs.map some) (x,i) (y,j) ↔ Agree T qs x y := by
  constructor
  · intro ha q hq
    have ne : q ≠ e := fun he => h (he ▸ hq)
    have hh := ha (some q) (List.mem_map.mpr ⟨q,hq,rfl⟩)
    simpa [lift,ne] using hh
  · intro ha q hq
    obtain ⟨u,hu,rfl⟩ := List.mem_map.mp hq
    have ne : u ≠ e := fun he => h (he ▸ hu)
    simpa [lift,ne] using ha u hu

theorem zero_shares (T : Table Q R) (h : e ∉ qs) (hx : x ∈ rs) (i : Bool) :
    ¬ Isolates (lift T e) (expand rs) (qs.map some) (x,i) := by
  intro hi
  have he := hi (x,!i) (mem_expand.mpr hx) ((ordinary_agree h).mpr (.refl _ _ _))
  cases i <;> cases he

theorem one_share (m : Bool) (h : e ∉ qs) :
    Isolates (lift T e) (expand rs) (share e m :: qs.map some) (x,i) ↔
    Isolates T rs qs x := by
  constructor
  · intro hi y hy ha
    have hw : ∃ j, lift T e (share e m) (x,i) = lift T e (share e m) (y,j) := by
      cases m
      · exact ⟨i,rfl⟩
      · exact ⟨T e y ^^ (T e x ^^ i),by simp [lift,share]⟩
    obtain ⟨j,hj⟩ := hw
    have he := hi (y,j) (mem_expand.mpr hy) (agree_cons.mpr ⟨hj,(ordinary_agree h).mpr ha⟩)
    exact (Prod.mk.inj he).1
  · rintro hi ⟨y,j⟩ hy ha
    obtain ⟨hs,ho⟩ := agree_cons.mp ha
    have he := hi y (mem_expand.mp hy) ((ordinary_agree h).mp ho)
    subst y
    cases m <;> simp [lift,share] at hs <;> rw [hs]

theorem both_shares (h : e ∉ qs) :
    Isolates (lift T e) (expand rs) (some e :: none :: qs.map some) (x,i) ↔
    Isolates T rs (e :: qs) x := by
  constructor
  · intro hi y hy ha
    obtain ⟨hs,ho⟩ := agree_cons.mp ha
    have he := hi (y,i) (mem_expand.mpr hy) (agree_cons.mpr
      ⟨by simp [lift,hs],agree_cons.mpr ⟨rfl,(ordinary_agree h).mpr ho⟩⟩)
    exact (Prod.mk.inj he).1
  · rintro hi ⟨y,j⟩ hy ha
    rw [agree_cons,agree_cons] at ha
    obtain ⟨hs,he,ho⟩ := ha
    change i = j at he
    subst j
    have eq := hi y (mem_expand.mp hy) (agree_cons.mpr
      ⟨by simpa [lift] using hs,(ordinary_agree h).mp ho⟩)
    rw [eq]

theorem Full.step (h : Full T rs (e :: old)) (he : e ∉ old) :
    Full (lift T e) (expand rs) (some e :: more old) := by
  rintro ⟨x,i⟩ hx
  exact (both_shares he).mpr (h x (mem_expand.mp hx))

theorem Named.step (h : Named T U rs (e :: old)) (he : e ∉ old) :
    Named (lift T e) (lift U e) (expand rs) (some e :: more old) := by
  rintro qs hq ⟨x,i⟩ hx
  have hm := mem_expand.mp hx
  obtain ⟨us,hu,shape⟩ := subset_shape hq
  have fresh : e ∉ us := fun h' => he (hu.subset h')
  rcases shape with rfl | ⟨m,rfl⟩ | rfl
  · exact iff_of_false (zero_shares T fresh hm i) (zero_shares U fresh hm i)
  · rw [one_share m fresh,one_share m fresh]
    exact h us (.cons _ hu) x hm
  · rw [both_shares fresh,both_shares fresh]
    exact h _ (.cons_cons _ hu) x hm

def Reachable (T : Table Q R) (rs : List R) (menu : List Q) (b : Nat) (x : R) : Prop :=
  ∃ qs, qs.Sublist menu ∧ qs.length ≤ b ∧ Isolates T rs qs x

theorem reachable_step (he : e ∉ old) (hx : x ∈ rs) :
    Reachable (lift T e) (expand rs) (some e :: more old) (b+1) (x,i) ↔
      Reachable T rs (e :: old) b x := by
  constructor
  · rintro ⟨qs,hq,hl,hi⟩
    obtain ⟨us,hu,shape⟩ := subset_shape hq
    have fresh : e ∉ us := fun h => he (hu.subset h)
    rcases shape with rfl | ⟨m,rfl⟩ | rfl
    · exact False.elim (zero_shares T fresh hx i hi)
    · rw [List.length_cons,List.length_map] at hl
      exact ⟨us,.cons _ hu,Nat.le_of_succ_le_succ hl,(one_share m fresh).mp hi⟩
    · rw [List.length_cons,List.length_cons,List.length_map] at hl
      exact ⟨_,.cons_cons _ hu,Nat.le_of_succ_le_succ hl,(both_shares fresh).mp hi⟩
  · rintro ⟨qs,hq,hl,hi⟩
    rcases List.sublist_cons_iff.mp hq with hu | ⟨us,rfl,hu⟩
    · have fresh : e ∉ qs := fun h => he (hu.subset h)
      refine ⟨none :: qs.map some,.cons _ (.cons_cons _ (hu.map some)),?_,
        (one_share false fresh).mpr hi⟩
      rw [List.length_cons,List.length_map]
      exact Nat.succ_le_succ hl
    · have fresh : e ∉ us := fun h => he (hu.subset h)
      refine ⟨some e :: none :: us.map some,.cons_cons _ (.cons_cons _ (hu.map some)),?_,
        (both_shares fresh).mpr hi⟩
      rw [List.length_cons,List.length_cons,List.length_map]
      exact Nat.succ_le_succ hl

/-- The width-k+4 counterpart of ProbeFork.Properties. Includes the identities
of the fixed successes on every batch. -/
structure Witness (T U : Table Q R) (rs : List R) (old : List Q) (e : Q)
    (k n a b f : Nat) : Prop where
  probes : (e :: old).Nodup
  distinct : rs.Nodup
  width : (e :: old).length = k + 4
  count : rs.length = n
  shared : Shared T U old
  collision : 2 ∈ law T rs old
  leftFull : Full T rs (e :: old)
  rightFull : Full U rs (e :: old)
  matched : Matched T U rs (e :: old) k
  named : Named T U rs (e :: old)
  left : Optimum T rs (e :: old) (k+1) a
  right : Optimum U rs (e :: old) (k+1) b
  fixedLeft : FixedOptimum T rs (e :: old) (k+1) f
  fixedRight : FixedOptimum U rs (e :: old) (k+1) f

theorem Witness.step (h : Witness T U rs old e k n a b f) :
    Witness (lift T e) (lift U e) (expand rs) (more old) (some e)
      (k+1) (2*n) (2*a) (2*b) (2*f) := by
  have he := (List.nodup_cons.mp h.probes).1
  have col : 2 ∈ law (lift T e) (expand rs) (more old) := by
    have hw : law (lift T e) (expand rs) (more old) =
      law T rs old ++ law T rs old := law_one T rs he false
    rw [hw]
    exact List.mem_append.mpr (.inl h.collision)
  have size : (some e :: more old).length = k+1+4 := by
    have hw := h.width
    simp only [more,List.length_cons,List.length_map] at hw ⊢
    omega
  exact ⟨new_menu h.probes,expand_nodup h.distinct,size,by rw [expand_length,h.count],
    h.shared.more e,col,h.leftFull.step he,h.rightFull.step he,h.matched.step h.shared he,
    h.named.step he,h.left.step he,h.right.step he,h.fixedLeft.step he,h.fixedRight.step he⟩

abbrev Meets (p : Pair) (k n a b f : Nat) : Prop :=
  letI := p.eqQuery
  Witness p.left p.right p.rows p.old p.special k n a b f

theorem iterate {p : Pair} (h : Meets p k n a b f) (d : Nat) :
    Meets (p.stage d) (k+d) (2^d*n) (2^d*a) (2^d*b) (2^d*f) := by
  induction d with
  | zero => simpa [Pair.stage] using h
  | succ d ih =>
    letI := (p.stage d).eqQuery
    rw [Pair.stage,Nat.pow_succ,Nat.mul_comm (2^d) 2]
    simp only [Nat.mul_assoc, Nat.add_succ]
    exact Witness.step ih

end ProbeFork.Rows
