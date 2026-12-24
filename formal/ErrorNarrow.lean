import ErrorMatch

/-!
At width at most k+1 a one-error gap cannot occur. At the upper endpoint
the supports are equal or related by complementing one input bit.
Swapping the corresponding branches preserves every clean and erroneous
success, for every budget.
-/

namespace ProbeFork.Robust

variable {Q R : Type} [DecidableEq Q] {xs : List Q} {T U : Table Q R}
  {rows : List R} {S V : Support Q} {i : Q} {x z : Word Q} {t : Tree Q} {k b : Nat}

def Related (S V : Support Q) (i : Q) := ∀ x, S x ↔ V (turn x i)

theorem all_edges (c : Coordinates xs) (e : ∀ i, SameOld S V i) :
    S = V ∨ ∀ i, Related S V i := by
  by_cases same : ∃ a, delta S V a = 0
  · obtain ⟨a,ha⟩ := same
    left
    funext x
    apply propext
    symm
    apply delta_zero.mp
    apply walk (p := fun w => delta S V w = 0) xs (fun j _ => c.all j) ha
    intro w j _ hw
    rw [(e j).edge,hw]
    rfl
  · right
    intro i x
    have hn : delta S V x ≠ 0 := fun h => same ⟨x,h⟩
    have ht : delta S V (turn x i) ≠ 0 := fun h => same ⟨_,h⟩
    rw [delta_ne ht,delta_opposite hn ((e i).edge x)]
    exact ⟨fun h hh => hh h,Classical.byContradiction⟩

theorem narrow_forms (c : Coordinates xs) (hk : xs.length ≤ k+1)
    (view : Matched T U rows xs k) (a : Represents T rows xs S) (v : Represents U rows xs V) :
    S = V ∨ ∃ i, Related S V i := by
  by_cases hl : xs.length ≤ k
  · left
    have eq := (view xs (.refl _)).2 hl
    funext x
    apply propext
    symm
    apply delta_zero.mp
    unfold delta
    rw [← a x,← v x,cells_eq c.unique eq x]
    omega
  · have both : ∀ i, SameOld S V i := by
      intro i x
      have eq := (view (xs.erase i) List.erase_sublist).2 (by
        rw [List.length_erase_of_mem (c.all i)]
        omega)
      rw [← a.edge c,← v.edge c]
      exact cells_eq (c.unique.erase i) eq x
    rcases all_edges c both with e | h
    · exact .inl e
    · cases xs with
      | nil => simp at hl
      | cons i _ => exact .inr ⟨i,h i⟩

def reflect (i : Q) : Tree Q → Tree Q
  | .stop => .stop
  | .ask j l r =>
    if j = i then .ask j (reflect i r) (reflect i l)
    else .ask j (reflect i l) (reflect i r)

theorem reflect_fits (i : Q) (h : Fits xs b t) : Fits xs b (reflect i t) := by
  induction h with
  | stop => exact .stop
  | ask h _ _ hl hr =>
    rw [reflect]
    split
    · exact .ask h hr hl
    · exact .ask h hl hr

theorem reflect_trace (i : Q) (z : Word Q) (t : Tree Q) :
    trace (turn z i) (reflect i t) = trace z t := by
  induction t with
  | stop => rfl
  | ask j l r hl hr =>
    by_cases e : j = i
    · subst j
      cases hz : z i <;> simp [reflect,trace,hz,hl,hr]
    · simp [reflect,trace,e,hl,hr]

theorem near_reflect (i : Q) (xs : List Q) (z x : Word Q) :
    Near xs (turn z i) (turn x i) ↔ Near xs z x := by
  have he : ∀ j, turn z i j = turn x i j ↔ z j = x j := by
    intro j
    by_cases h : j = i
    · subst j; simp
    · simp [h]
  unfold Near
  simp only [he]

theorem Related.symm (h : Related S V i) : Related V S i := by
  intro x
  simpa only [turn_twice] using (h (turn x i)).symm

theorem Related.issued (h : Related S V i) (t : Tree Q) (z x : Word Q) :
    Issued S t z x ↔ Issued V (reflect i t) (turn z i) (turn x i) := by
  unfold Issued
  rw [reflect_trace,near_reflect,h x]
  constructor
  · rintro ⟨hs,hz,hu⟩
    refine ⟨hs,hz,?_⟩
    intro y hy hn
    apply turn_cancel i
    rw [turn_twice]
    apply hu _ ((h.symm y).mp hy)
    have hh := (near_reflect i _ (turn z i) y).mpr hn
    rwa [turn_twice] at hh
  · rintro ⟨hs,hz,hu⟩
    exact ⟨hs,hz,fun y hy hn =>
      turn_cancel i (hu _ ((h y).mp hy) ((near_reflect i _ _ _).mpr hn))⟩

theorem Related.clean (h : Related S V i) (c : Coordinates xs) (t : Tree Q) :
    Robust.clean xs S t = Robust.clean xs V (reflect i t) := by
  symm
  exact size_toggle c i (fun x => (h.issued t x x).symm)

private theorem sum_perm {α : Type} {l r : List α} (h : l.Perm r) (w : α → Nat) :
    (l.map w).sum = (r.map w).sum := by
  induction h with
  | nil => rfl
  | cons a _ ih => simp [ih]
  | swap a b _ => simp [Nat.add_left_comm]
  | trans _ _ hl hr => exact hl.trans hr

theorem Related.faults (h : Related S V i) (c : Coordinates xs) (t : Tree Q) :
    Robust.faults xs S t = Robust.faults xs V (reflect i t) := by
  unfold Robust.faults
  rw [← sum_perm (perm_turn (c.all i))
    (fun x => countWhere xs (fun j => Issued V (reflect i t) (turn x j) x)),List.map_map]
  apply congrArg List.sum
  apply List.map_congr_left
  intro x _
  apply count_congr
  intro j
  rw [turn_comm x i j]
  exact h.issued t _ _

def Equivalent (xs : List Q) (S V : Support Q) (b : Nat) : Prop :=
  ∀ t, Fits xs b t → ∃ u, Fits xs b u ∧ clean xs S t = clean xs V u ∧ faults xs S t = faults xs V u

theorem Related.equivalent (h : Related S V i) (c : Coordinates xs) (b : Nat) :
    Equivalent xs S V b := fun t ht =>
  ⟨_,reflect_fits i ht,h.clean c t,h.faults c t⟩

theorem narrow_equal (c : Coordinates xs) (hk : xs.length ≤ k+1)
    (view : Matched T U rows xs k) (a : Represents T rows xs S) (v : Represents U rows xs V)
    (b : Nat) : Equivalent xs S V b ∧ Equivalent xs V S b := by
  rcases narrow_forms c hk view a v with eq | ⟨i,h⟩
  · subst V
    have he : Equivalent xs S S b := fun t ht => ⟨t,ht,rfl,rfl⟩
    exact ⟨he,he⟩
  · exact ⟨h.equivalent c b,h.symm.equivalent c b⟩

end ProbeFork.Robust
