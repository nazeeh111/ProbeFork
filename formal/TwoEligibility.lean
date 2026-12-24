import TwoFlags

/-!
When all regular bits are observed, one of the two flag omissions must
work. Interchanging both flag values maps eligible words bijectively onto
the other arm, interchanging which flag can be omitted.
-/

namespace ProbeFork.Robust

variable {Q : Type} [DecidableEq Q] {xs : List Q} {S T : Support Q}
  {f g i j : Q} {d : Bool} {x y z : Word Q} {t : Tree Q} {k : Nat}

def Viable (S : Support Q) (f g : Q) (d : Bool) (x : Word Q) :=
  Occupied S f g d x ∧ (Project S f x x ∨ Project S g x x)

theorem Double.swap (s : Double S T f g d) : Double S T g f d :=
  ⟨s.panel.swap,fun _ h => s.switch _ h.swap,fun _ h => s.common _ (fun e => h e.swap)⟩

theorem Double.transfer (s : Double S T f g d) (hx : Occupied S f g d x) :
    Occupied T f g d (across f g x) := by
  have hg := (diagonal_across s.panel.ne _ _).mpr hx.1
  exact ⟨hg,(s.switch _ hg).mpr fun h => (s.panel.cross _ hx.1).mp h hx.2⟩

theorem halo_exchange (ne : f ≠ g) (hx : Diagonal f g d x) (hy : ¬ Diagonal f g d y)
    (h : Halo g (across f g x) y) : Halo f x y := by
  have hd := (diagonal_across ne _ _).mpr hx
  have he : turn (across f g x) g = turn x f := turn_twice _ _
  rcases h.cases with e | e | ⟨i,e | e⟩
  · exact False.elim (hy (e ▸ hd))
  · rw [e,he]; exact (agrees_turn x f).halo
  · subst y
    by_cases hf : i = f
    · subst i
      rw [across_swap,across,turn_twice]
      exact (agrees_self _ _).neighbor _
    by_cases hg : i = g
    · subst i; rw [he]; exact (agrees_turn x f).halo
    exact False.elim (hy ((diagonal_regular (i := i) ⟨hf,hg⟩ _ _).mpr hd))
  · rw [e,he]
    exact (agrees_turn x f).neighbor i

theorem Double.exchange (s : Double S T f g d) (hx : Occupied S f g d x)
    (h : Project S f x x) :
    Project T g (across f g x) (across f g x) := by
  have ht := s.transfer hx
  refine ⟨ht.2,(agrees_self _ _).halo,?_⟩
  intro y hy hp
  by_cases hd : Diagonal f g d y
  · exact s.symm.panel.swap.isolated ⟨ht.1.swap,ht.2⟩ ⟨hd.swap,hy⟩ hp
  · have he := h.eq ((s.common _ hd).mp hy) (halo_exchange s.panel.ne hx.1 hd hp)
    exact False.elim (hd (he ▸ hx.1))

theorem Double.viable (s : Double S T f g d) (h : Viable S f g d x) :
    Viable T f g d (across f g x) := by
  refine ⟨s.transfer h.1,?_⟩
  rcases h.2 with hp | hp
  · exact .inr (s.exchange h.1 hp)
  · left
    rw [across_swap]
    exact s.swap.exchange ⟨h.1.1.swap,h.1.2⟩ hp

theorem Double.same_size (s : Double S T f g d) (c : Coordinates xs) :
    size xs (Viable S f g d) = size xs (Viable T f g d) := by
  rw [size_turn c g (Viable S f g d)]
  apply size_toggle c f
  intro x
  change Viable S f g d (across f g x) ↔ _
  constructor
  · intro h; simpa only [across_twice] using s.viable h
  · exact s.symm.viable

theorem Panel.available (a : Panel S f g d) (c : Coordinates xs) (hl : 4 ≤ xs.length)
    (p : Project S i z x) : Viable S f g d x ∧ Agrees i z x := by
  by_cases hf : i = f
  · subst i
    obtain ⟨hx,he⟩ := a.flag c hl p
    exact ⟨⟨hx,.inl (p.move he.symm)⟩,he⟩
  by_cases hg : i = g
  · subst i
    obtain ⟨hx,he⟩ := a.swap.flag c hl p
    exact ⟨⟨⟨hx.1.swap,hx.2⟩,.inr (p.move he.symm)⟩,he⟩
  exact False.elim (a.no_regular c hl ⟨hf,hg⟩ p)

theorem Panel.necessary (a : Panel S f g d) (c : Coordinates xs) (hl : 4 ≤ xs.length)
    (ht : Fits xs k t) (hk : k < xs.length) (p : Issued S t z x) : Viable S f g d x := by
  obtain ⟨i,hi⟩ := omitted c ht hk z
  obtain ⟨w,hw⟩ := p.extend hi
  exact (a.available c hl hw).1

/-- A successful erroneous word omitted exactly the flipped coordinate.
    Hence the path is the same as on the clean truth. -/
theorem Panel.error_location (a : Panel S f g d) (c : Coordinates xs) (hl : 4 ≤ xs.length)
    (ht : Fits xs k t) (hk : k < xs.length) (p : Issued S t (turn x i) x) :
    ∀ j, j ∉ trace x t → i = j := by
  have aux : ∀ j, j ∉ trace (turn x i) t → i = j := by
    intro j hj
    have h := (a.available c hl (p.project hj (turned_halo _ _ _))).2
    apply Classical.byContradiction
    intro he
    have := h i he
    simp at this
  obtain ⟨u,hu⟩ := omitted c ht hk (turn x i)
  have hi : i ∉ trace (turn x i) t := (aux u hu) ▸ hu
  have eq := trace_turn hi
  rw [turn_twice] at eq
  rw [eq]
  exact aux

theorem Panel.ceiling (a : Panel S f g d) (c : Coordinates xs) (hl : 4 ≤ xs.length)
    (ht : Fits xs k t) (hk : k < xs.length) : Ceiling S (Viable S f g d) t := by
  refine ⟨fun _ h => a.necessary c hl ht hk h,fun _ _ h => a.necessary c hl ht hk h,?_⟩
  intro x i j hi hj
  obtain ⟨u,hu⟩ := omitted c ht hk x
  exact (a.error_location c hl ht hk hi u hu).trans (a.error_location c hl ht hk hj u hu).symm

end ProbeFork.Robust
