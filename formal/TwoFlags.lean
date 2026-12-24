import FlagPolicy

/-!
The second normal form. On one diagonal of the two flags, membership
alternates when a regular bit changes or both flags change. Off-diagonal
rows are arbitrary. The parameter d absorbs any polarity convention.
-/

namespace ProbeFork.Robust

variable {Q : Type} [DecidableEq Q] {xs : List Q} {S T : Support Q}
  {f g i j : Q} {d : Bool} {x z : Word Q}

def Regular (f g i : Q) := i ≠ f ∧ i ≠ g
def Diagonal (f g : Q) (d : Bool) (x : Word Q) := (x f ^^ x g) = d

def across (f g : Q) (x : Word Q) : Word Q := turn (turn x f) g

structure Panel (S : Support Q) (f g : Q) (d : Bool) : Prop where
  ne : f ≠ g
  edge : ∀ x, Diagonal f g d x → ∀ i, Regular f g i → (S (turn x i) ↔ ¬ S x)
  cross : ∀ x, Diagonal f g d x → (S (across f g x) ↔ ¬ S x)

structure Double (S T : Support Q) (f g : Q) (d : Bool) : Prop where
  panel : Panel S f g d
  switch : ∀ x, Diagonal f g d x → (T x ↔ ¬ S x)
  common : ∀ x, ¬ Diagonal f g d x → (T x ↔ S x)

omit [DecidableEq Q] in
theorem Diagonal.swap (h : Diagonal f g d x) : Diagonal g f d x := by
  unfold Diagonal at *
  rw [Bool.xor_comm]
  exact h

theorem across_swap (f g : Q) (x : Word Q) : across f g x = across g f x :=
  turn_comm _ _ _

@[simp] theorem across_twice (f g : Q) (x : Word Q) :
    across f g (across f g x) = x := by
  rw [across_swap f g x]
  simp [across]

theorem diagonal_turn (ne : f ≠ g) (x : Word Q) (d : Bool) :
    Diagonal f g d (turn x f) ↔ ¬ Diagonal f g d x := by
  unfold Diagonal
  rw [turn_at,turn_else _ (Ne.symm ne)]
  cases x f <;> cases x g <;> cases d <;> decide

theorem diagonal_turn' (ne : f ≠ g) (x : Word Q) (d : Bool) :
    Diagonal f g d (turn x g) ↔ ¬ Diagonal f g d x := by
  unfold Diagonal
  rw [turn_at,turn_else _ ne]
  cases x f <;> cases x g <;> cases d <;> decide

theorem diagonal_across (ne : f ≠ g) (x : Word Q) (d : Bool) :
    Diagonal f g d (across f g x) ↔ Diagonal f g d x := by
  rw [across,diagonal_turn' ne,diagonal_turn ne]
  exact ⟨Classical.byContradiction,fun h hn => hn h⟩

theorem diagonal_regular (hi : Regular f g i) (x : Word Q) (d : Bool) :
    Diagonal f g d (turn x i) ↔ Diagonal f g d x := by
  unfold Diagonal
  rw [turn_else _ (Ne.symm hi.1),turn_else _ (Ne.symm hi.2)]

theorem Panel.swap (a : Panel S f g d) : Panel S g f d := by
  refine ⟨Ne.symm a.ne,fun x hx i hi => a.edge x hx.swap i ⟨hi.2,hi.1⟩,?_⟩
  intro x hx
  rw [across_swap]
  exact a.cross x hx.swap

theorem Double.symm (s : Double S T f g d) : Double T S f g d := by
  constructor
  · refine ⟨s.panel.ne,?_,?_⟩
    · intro x hx i hi
      rw [s.switch _ ((diagonal_regular hi _ _).mpr hx),s.switch _ hx,s.panel.edge _ hx i hi]
    · intro x hx
      rw [s.switch _ ((diagonal_across s.panel.ne _ _).mpr hx),s.switch _ hx,s.panel.cross _ hx]
  · intro x hx
    rw [s.switch _ hx]
    exact ⟨fun h hn => hn h,Classical.byContradiction⟩
  · exact fun _ h => (s.common _ h).symm

def Occupied (S : Support Q) (f g : Q) (d : Bool) (x : Word Q) :=
  Diagonal f g d x ∧ S x

theorem Panel.complete (a : Panel S f g d) (hz : Diagonal f g d z) (hi : Regular f g i) :
    ∃ x, Occupied S f g d x ∧ Agrees i z x := by
  by_cases hs : S z
  · exact ⟨z,⟨hz,hs⟩,agrees_self _ _⟩
  · exact ⟨turn z i,⟨(diagonal_regular hi z d).mpr hz,(a.edge z hz i hi).mpr hs⟩,
      agrees_turn _ _⟩

theorem Panel.no_regular (a : Panel S f g d) (c : Coordinates xs) (hl : 4 ≤ xs.length)
    (hi : Regular f g i) (p : Project S i z x) : False := by
  by_cases hz : Diagonal f g d z
  · obtain ⟨u,hu,ha⟩ := a.complete hz hi
    obtain ⟨j,h,hj,hh,hn⟩ := c.pair_away f g hl a.ne
    have hj' : ∃ w, Regular f g w ∧ i ≠ w := by
      by_cases he : i = j
      · exact ⟨h,hh,he ▸ hn⟩
      · exact ⟨j,hj,he⟩
    obtain ⟨w,hw,ne⟩ := hj'
    have ht := (a.edge u hu.1 i hi).mp
    have hg := (diagonal_regular hi _ _).mpr hu.1
    have hs := (a.edge _ hg w hw).mpr (fun he => ht he hu.2)
    exact p.rules_out hs hu.2 ((ha.trans (agrees_turn u i)).neighbor w) ha.halo
      (turn_two_ne _ ne)
  · obtain ⟨u,hu,ha⟩ := a.complete ((diagonal_turn a.ne z d).mpr hz) hi
    obtain ⟨v,hv,hb⟩ := a.complete ((diagonal_turn' a.ne z d).mpr hz) hi
    have hm : Halo i z u :=
      ⟨f,fun j ji jf => (turn_else _ jf).symm.trans (ha j ji)⟩
    have hn : Halo i z v :=
      ⟨g,fun j ji jg => (turn_else _ jg).symm.trans (hb j ji)⟩
    apply p.rules_out hu.2 hv.2 hm hn
    intro he
    have eq := (ha f (Ne.symm hi.1)).trans ((congrFun he f).trans (hb f (Ne.symm hi.1)).symm)
    simp [a.ne] at eq

theorem Panel.flag (a : Panel S f g d) (c : Coordinates xs) (hl : 4 ≤ xs.length)
    (p : Project S f z x) : Occupied S f g d x ∧ Agrees f z x := by
  have hh : ∃ u, Diagonal f g d u ∧ Agrees f z u := by
    by_cases h : Diagonal f g d z
    · exact ⟨z,h,agrees_self _ _⟩
    · exact ⟨turn z f,(diagonal_turn a.ne _ _).mpr h,agrees_turn _ _⟩
  obtain ⟨u,hu,ha⟩ := hh
  have hs : S u := by
    apply Classical.byContradiction
    intro hn
    obtain ⟨i,j,hi,hj,ne⟩ := c.pair_away f g hl a.ne
    exact p.rules_out ((a.edge _ hu i hi).mpr hn) ((a.edge _ hu j hj).mpr hn)
      (ha.neighbor i) (ha.neighbor j) (fun h => ne ((turn_inj u).mp h))
  obtain rfl := p.eq hs ha.halo
  exact ⟨⟨hu,hs⟩,ha⟩

/-- At a diagonal truth, only off-diagonal words can block an omitted flag. -/
theorem Panel.isolated (a : Panel S f g d) (hx : Occupied S f g d x)
    {y : Word Q} (hy : Occupied S f g d y) (h : Halo f x y) : y = x := by
  rcases h.cases with e | e | ⟨i,e | e⟩
  · exact e
  · subst y
    exact False.elim ((diagonal_turn a.ne _ _).mp hy.1 hx.1)
  · subst y
    by_cases he : i = f
    · subst i; exact False.elim ((diagonal_turn a.ne _ _).mp hy.1 hx.1)
    by_cases hg : i = g
    · subst i; exact False.elim ((diagonal_turn' a.ne _ _).mp hy.1 hx.1)
    exact False.elim ((a.edge _ hx.1 i ⟨he,hg⟩).mp hy.2 hx.2)
  · subst y
    by_cases he : i = f
    · subst i; exact turn_twice _ _
    by_cases hg : i = g
    · subst i; exact False.elim ((a.cross _ hx.1).mp hy.2 hx.2)
    have hh := (diagonal_regular (i := i) (f := f) (g := g) ⟨he,hg⟩ _ _).mp hy.1
    exact False.elim ((diagonal_turn a.ne _ _).mp hh hx.1)

end ProbeFork.Robust
