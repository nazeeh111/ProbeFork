import SupportDifference

/-!
Exhaust the possibilities at one common word. With one exceptional
neighbor the nonzero face is a checkerboard. With two, the nonzero
diagonal alternates in every regular coordinate and between its flags.
The changed measurement cannot be one of the flags.
-/

namespace ProbeFork.Robust

variable {Q : Type} [DecidableEq Q] {xs : List Q} {S T : Support Q}
  {f g i j : Q} {a x : Word Q}

theorem SameSquares.single (h : SameSquares S T) (c : Coordinates xs)
    (ha : delta S T a = 0) (hf : delta S T (turn a f) ≠ 0)
    (only : ∀ i, i ≠ f → delta S T (turn a i) = 0) : Single S T f (!a f) := by
  have alt := fun i hi => h.alternate c ha (only i hi)
  have nonzero : ∀ x : Word Q, x f = (!a f) → delta S T x ≠ 0 := by
    intro x hx
    apply walk (p := fun w => delta S T w ≠ 0) xs (fun i _ => c.all i) hf
    intro w i hi hw
    have ne : i ≠ f := by
      intro e; subst i; exact hi ((turn_at a f).trans hx.symm)
    rw [alt _ ne]
    omega
  constructor
  · exact fun x hx i hi => delta_opposite (nonzero x hx) (alt i hi x)
  · exact fun x hx => delta_ne (nonzero x hx)
  · intro x hx
    apply delta_zero.mp
    apply walk (p := fun w => delta S T w = 0) xs (fun i _ => c.all i) ha
    intro w i hi hw
    have ne : i ≠ f := by
      intro e; subst i; exact hx (opposite_bit hi).symm
    rw [alt _ ne,hw]
    rfl

theorem four_faces (c : Coordinates xs) (ne : f ≠ g) {p : Word Q → Prop}
    (ha : p a) (hf : p (turn a f)) (hg : p (turn a g)) (hab : p (across f g a))
    (step : ∀ w i, Regular f g i → p w → p (turn w i)) (x : Word Q) : p x := by
  have hw : ∃ y, p y ∧ y f = x f ∧ y g = x g := by
    by_cases he : a f = x f
    · by_cases hh : a g = x g
      · exact ⟨a,ha,he,hh⟩
      · exact ⟨turn a g,hg,(turn_else _ ne).trans he,(turn_at _ _).trans (opposite_bit hh)⟩
    · by_cases hh : a g = x g
      · exact ⟨turn a f,hf,(turn_at _ _).trans (opposite_bit he),(turn_else _ (Ne.symm ne)).trans hh⟩
      · exact ⟨across f g a,hab,(turn_else _ ne).trans ((turn_at _ _).trans (opposite_bit he)),
          (turn_at _ _).trans (by rw [turn_else _ (Ne.symm ne)]; exact opposite_bit hh)⟩
  obtain ⟨y,hy,yf,yg⟩ := hw
  exact walk xs (fun i _ => c.all i) hy
    (fun w i hi => step w i ⟨fun e => hi (e ▸ yf),fun e => hi (e ▸ yg)⟩)

theorem across_comm (f g : Q) (x : Word Q) (i : Q) :
    across f g (turn x i) = turn (across f g x) i := by
  unfold across
  rw [turn_comm x i f,turn_comm (turn x f) i g]

theorem SameSquares.double (h : SameSquares S T) (c : Coordinates xs)
    (ha : delta S T a = 0) (hf : delta S T (turn a f) ≠ 0)
    (hg : delta S T (turn a g) ≠ 0) (ne : f ≠ g) :
    Double S T f g (!(a f ^^ a g)) := by
  let d := !(a f ^^ a g)
  have alt : ∀ i, Regular f g i → ∀ w, delta S T (turn w i) = -delta S T w :=
    fun _ hi => h.alternate c ha (h.at_most_two ha hf hg ne hi)
  obtain ⟨ho,hz⟩ := h.opposites ha hf hg ne
  have hd : ¬ Diagonal f g d a := by simp [Diagonal,d]
  have region : ∀ x, (delta S T x ≠ 0 ↔ Diagonal f g d x) ∧
      delta S T (across f g x) = -delta S T x := by
    refine four_faces (a := a) c ne ?_ ?_ ?_ ?_ ?_
    · exact ⟨by simp [ha,hd],by rw [ha,across,hz]; rfl⟩
    · refine ⟨iff_of_true hf ((diagonal_turn ne _ _).mpr hd),?_⟩
      rw [across,turn_twice,ho]
    · refine ⟨iff_of_true hg ((diagonal_turn' ne _ _).mpr hd),?_⟩
      rw [across_swap,across,turn_twice,ho]
      omega
    · rw [diagonal_across ne,across_twice,across]
      simp [hz,hd,ha]
    · intro w i hi hw
      rw [diagonal_regular hi,across_comm,alt i hi,alt i hi,hw.2]
      exact ⟨Iff.trans (by omega : -delta S T w ≠ 0 ↔ delta S T w ≠ 0) hw.1,rfl⟩
  constructor
  · refine ⟨ne,?_,?_⟩
    · exact fun x hx i hi => delta_opposite ((region x).1.mpr hx) (alt i hi x)
    · exact fun x hx => delta_opposite ((region x).1.mpr hx) (region x).2
  · exact fun x hx => delta_ne ((region x).1.mpr hx)
  · intro x hx
    exact delta_zero.mp (Classical.byContradiction (fun hn => hx ((region x).1.mp hn)))

/-- All non-identical pairs have a single-flag or a two-flag normal form.
    This reduction uses labeled counts and a strict refinement. No profile
    equality is needed here. -/
theorem flag_forms (c : Coordinates xs) (h : SameSquares S T)
    (old : SameOld S T j) (tie : Tie S j) :
    S = T ∨ (∃ f b, f ≠ j ∧ Single S T f b) ∨
    (∃ f g d, f ≠ j ∧ g ≠ j ∧ Double S T f g d) := by
  obtain ⟨a,ha⟩ := old.anchor tie
  have not_old : ∀ i, delta S T (turn a i) ≠ 0 → i ≠ j := by
    intro i hi eq
    subst i; apply hi; rw [old.edge,ha]; rfl
  by_cases one : ∃ i, delta S T (turn a i) ≠ 0
  · obtain ⟨f,hf⟩ := one
    by_cases two : ∃ g, g ≠ f ∧ delta S T (turn a g) ≠ 0
    · obtain ⟨g,ne,hg⟩ := two
      exact .inr (.inr ⟨f,g,_,not_old _ hf,not_old _ hg,h.double c ha hf hg (Ne.symm ne)⟩)
    · have only : ∀ i, i ≠ f → delta S T (turn a i) = 0 :=
        fun i hi => Classical.byContradiction (fun hn => two ⟨i,hi,hn⟩)
      exact .inr (.inl ⟨f,_,not_old _ hf,h.single c ha hf only⟩)
  · exact .inl (h.identical c ha fun i => Classical.byContradiction (fun hn => one ⟨i,hn⟩))

end ProbeFork.Robust
