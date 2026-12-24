import ErrorCount

/-!
Robust certificates for the same Tree and Fits as in Decision. The
observation z is a complete assignment of potentially noisy answers.
Only its values on the realized trace are used. A certificate allows one
discrepancy on that trace, independent of the distribution of errors.
-/

namespace ProbeFork.Robust

variable {Q : Type} {xs : List Q} {t : Tree Q} {x y z w : Word Q} {S : Support Q}
  {i j : Q} {b : Nat}

def trace (z : Word Q) : Tree Q → List Q
  | .stop => []
  | .ask a l r => a :: (if z a then trace z r else trace z l)

def Near (qs : List Q) (z y : Word Q) : Prop :=
  ∃ i, ∀ j ∈ qs, j ≠ i → z j = y j

def Issued (S : Support Q) (t : Tree Q) (z x : Word Q) : Prop :=
  S x ∧ Near (trace z t) z x ∧ ∀ y, S y → Near (trace z t) z y → y = x

/-- Radius one on all coordinates except i. -/
def Halo (i : Q) (z y : Word Q) : Prop :=
  ∃ j, ∀ k, k ≠ i → k ≠ j → z k = y k

def Project (S : Support Q) (i : Q) (z x : Word Q) : Prop :=
  S x ∧ Halo i z x ∧ ∀ y, S y → Halo i z y → y = x

def Agrees (i : Q) (z x : Word Q) : Prop := ∀ j, j ≠ i → z j = x j

theorem Agrees.symm (h : Agrees i z x) : Agrees i x z := fun j hj => (h j hj).symm

theorem Agrees.trans (h : Agrees i z x) (g : Agrees i x y) : Agrees i z y :=
  fun j hj => (h j hj).trans (g j hj)

theorem Agrees.halo (h : Agrees i z x) : Halo i z x := ⟨i,fun j hj _ => h j hj⟩

theorem Agrees.move (h : Agrees i z x) (g : Halo i x y) : Halo i z y := by
  obtain ⟨j,hj⟩ := g
  exact ⟨j,fun k hi hk => (h k hi).trans (hj k hi hk)⟩

theorem agrees_self (z : Word Q) (i : Q) : Agrees i z z := fun _ _ => rfl

theorem Project.move (p : Project S i z x) (h : Agrees i w z) : Project S i w x :=
  ⟨p.1,h.move p.2.1,fun y hy hu => p.2.2 y hy (h.symm.move hu)⟩

theorem Project.eq (p : Project S i z x) (hy : S y) (h : Halo i z y) : y = x :=
  p.2.2 y hy h

theorem Project.rules_out (p : Project S i z x) {a b : Word Q}
    (ha : S a) (hb : S b) (h : Halo i z a) (g : Halo i z b) (ne : a ≠ b) : False :=
  ne ((p.eq ha h).trans (p.eq hb g).symm)

theorem trace_batch (z : Word Q) (xs : List Q) : trace z (batchTree xs) = xs := by
  induction xs with
  | nil => rfl
  | cons a xs ih => simp [batchTree,trace,ih]

theorem trace_same (t : Tree Q) (h : ∀ i ∈ trace z t, w i = z i) :
    trace w t = trace z t := by
  induction t with
  | stop => rfl
  | ask a l r hl hr =>
    have he := h a List.mem_cons_self
    rw [trace,trace,he]
    simp only [trace] at h
    split <;> simp_all

theorem Issued.project (h : Issued S t z x) (hi : i ∉ trace z t) (ok : Halo i z x) :
    Project S i z x := by
  refine ⟨h.1,ok,?_⟩
  rintro y hy ⟨a,ha⟩
  exact h.2.2 y hy ⟨a,fun j hj => ha j (fun he => hi (he ▸ hj))⟩

variable [DecidableEq Q]

/-- For an early stop, complete the unmeasured bits by their true values.
    The completion leaves the path unchanged and preserves uniqueness. -/
theorem Issued.extend (h : Issued S t z x) (hi : i ∉ trace z t) :
    ∃ w, Project S i w x := by
  let w : Word Q := fun j => if j ∈ trace z t then z j else x j
  obtain ⟨hx,⟨a,ha⟩,hu⟩ := h
  refine ⟨w,hx,⟨a,?_⟩,?_⟩
  · intro j _ hj
    by_cases hm : j ∈ trace z t
    · simpa [w,hm] using ha j hm hj
    · simp [w,hm]
  · rintro y hy ⟨k,hk⟩
    apply hu y hy
    refine ⟨k,?_⟩
    intro j hj hn
    have he := hk j (fun e => hi (e ▸ hj)) hn
    simpa [w,hj] using he

theorem agrees_turn (x : Word Q) (i : Q) : Agrees i x (turn x i) :=
  fun _ h => (turn_else _ h).symm

theorem Agrees.neighbor (h : Agrees i z x) (j : Q) : Halo i z (turn x j) :=
  ⟨j,fun k ki kj => (h k ki).trans (turn_else _ kj).symm⟩

theorem Agrees.choice (h : Agrees i z x) : x = z ∨ x = turn z i := one_place i h

theorem Halo.cases (h : Halo i z x) :
    x = z ∨ x = turn z i ∨ ∃ j, x = turn z j ∨ x = turn (turn z i) j := by
  obtain ⟨j,hj⟩ := h
  rcases two_places _ _ hj with e | e | e | e
  · exact .inl e
  · exact .inr (.inl e)
  · exact .inr (.inr ⟨j,.inl e⟩)
  · exact .inr (.inr ⟨j,.inr e⟩)

omit [DecidableEq Q] in
theorem Project.issued (p : Project S i z x)
    (hc : ∀ j, j ∈ trace z t ↔ j ≠ i) : Issued S t z x := by
  obtain ⟨hx,⟨a,ha⟩,hu⟩ := p
  refine ⟨hx,⟨a,fun j hj => ha j ((hc j).mp hj)⟩,?_⟩
  rintro y hy ⟨k,hk⟩
  exact hu y hy ⟨k,fun j hj => hk j ((hc j).mpr hj)⟩

theorem trace_length (h : Fits xs b t) (z : Word Q) : (trace z t).length ≤ b := by
  induction h with
  | stop => exact Nat.zero_le _
  | ask _ _ _ ihl ihr =>
    rw [trace,List.length_cons]
    split
    · exact Nat.succ_le_succ ihr
    · exact Nat.succ_le_succ ihl

theorem omitted (c : Coordinates xs) (h : Fits xs b t) (hb : b < xs.length)
    (z : Word Q) : ∃ i, i ∉ trace z t := by
  apply Classical.byContradiction
  intro hn
  have he : xs ⊆ trace z t := fun i _ =>
    Classical.byContradiction fun hi => hn ⟨i,hi⟩
  exact Nat.not_le_of_gt hb (Nat.le_trans (c.unique.length_le_of_subset he) (trace_length h z))

theorem trace_turn (hi : i ∉ trace z t) : trace (turn z i) t = trace z t :=
  trace_same _ fun _ hj => turn_else _ (fun he => hi (he ▸ hj))

end ProbeFork.Robust
