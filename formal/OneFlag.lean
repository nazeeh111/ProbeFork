import ErrorScore

/-!
One exceptional coordinate f. At f=b, membership alternates across every
regular edge. The other face is arbitrary. The optimal tree buys every
regular bit. Even when a measured flag is wrong, any successful true word
would also have succeeded with this fixed purchase.
-/

namespace ProbeFork.Robust

variable {Q : Type} [DecidableEq Q] {xs : List Q} {S T : Support Q} {t : Tree Q}
  {f i j : Q} {b : Bool} {x z : Word Q} {k : Nat}

def Face (S : Support Q) (f : Q) (b : Bool) : Prop :=
  ∀ x, x f = b → ∀ i, i ≠ f → (S (turn x i) ↔ ¬ S x)

structure Single (S T : Support Q) (f : Q) (b : Bool) : Prop where
  face : Face S f b
  switch : ∀ x, x f = b → (T x ↔ ¬ S x)
  common : ∀ x, x f ≠ b → (T x ↔ S x)

def Active (S : Support Q) (f : Q) (b : Bool) (x : Word Q) := x f = b ∧ S x

def Clear (S : Support Q) (f : Q) (x : Word Q) :=
  ¬ S (turn x f) ∧ ∀ i, i ≠ f → ¬ S (turn (turn x f) i)

def Good (S : Support Q) (f : Q) (b : Bool) (x : Word Q) :=
  Active S f b x ∧ Clear S f x

theorem Single.symm (s : Single S T f b) : Single T S f b := by
  constructor
  · intro x hx i hi
    have ht : turn x i f = b := (turn_else _ (Ne.symm hi)).trans hx
    rw [s.switch _ ht,s.switch _ hx,s.face _ hx i hi]
  · intro x hx
    rw [s.switch _ hx]
    exact ⟨fun h hn => hn h,Classical.byContradiction⟩
  · exact fun x hx => (s.common x hx).symm

theorem Face.second (a : Face S f b) (hx : x f = b) (hi : i ≠ f) (hj : j ≠ f) :
    S (turn (turn x i) j) ↔ S x := by
  have ht : turn x i f = b := (turn_else _ (Ne.symm hi)).trans hx
  rw [a _ ht j hj,a _ hx i hi]
  exact ⟨Classical.byContradiction,fun h hn => hn h⟩

theorem Face.completion (a : Face S f b) (hz : z f = b) (hi : i ≠ f) :
    ∃ x, Active S f b x ∧ Agrees i z x := by
  by_cases hs : S z
  · exact ⟨z,⟨hz,hs⟩,agrees_self _ _⟩
  · exact ⟨turn z i,⟨(turn_else _ (Ne.symm hi)).trans hz,(a _ hz i hi).mpr hs⟩,
      agrees_turn _ _⟩

theorem Coordinates.another (c : Coordinates xs) (hl : 3 ≤ xs.length) (f i : Q) :
    ∃ j, j ≠ f ∧ j ≠ i := by
  obtain ⟨j,k,hj,hk,hne⟩ := c.two_away f hl
  by_cases he : j = i
  · exact ⟨k,hk,he ▸ Ne.symm hne⟩
  · exact ⟨j,hj,he⟩

omit [DecidableEq Q] in
theorem opposite_bit {u v : Bool} (h : u ≠ v) : (!u) = v := by
  cases u <;> cases v <;> simp_all

theorem face_choice (z : Word Q) (f : Q) (b : Bool) :
    ∃ u, u f = b ∧ Agrees f z u := by
  by_cases h : z f = b
  · exact ⟨z,h,agrees_self _ _⟩
  · exact ⟨turn z f,(turn_at z f).trans (opposite_bit h),agrees_turn _ _⟩

theorem Active.not_twin (hx : Active S f b x) : turn x f f ≠ b := by
  simp [hx.1]

theorem Active.not_neighbor (hx : Active S f b x) (hi : i ≠ f) :
    turn (turn x f) i f ≠ b := by
  rw [turn_else _ (Ne.symm hi)]
  exact hx.not_twin

theorem Project.clear (p : Project S i z x) (h : Agrees i z (turn x f)) :
    Clear S f x := by
  refine ⟨fun hy => turn_ne x f (p.eq hy h.halo),?_⟩
  exact fun j hj hy => turn_two_ne x (Ne.symm hj) (p.eq hy (h.neighbor j))

/-- A record omitting the flag can have only one active explanation if
    its regular coordinates are all correct. -/
theorem Face.regular (a : Face S f b) (c : Coordinates xs) (hl : 3 ≤ xs.length)
    (p : Project S f z x) : Good S f b x ∧ Agrees f z x := by
  obtain ⟨u,hu,ha⟩ := face_choice z f b
  have hs : S u := by
    apply Classical.byContradiction
    intro hn
    obtain ⟨i,j,hi,hj,hne⟩ := c.two_away f hl
    exact p.rules_out ((a _ hu i hi).mpr hn) ((a _ hu j hj).mpr hn)
      (ha.neighbor i) (ha.neighbor j) (fun he => hne (turn_inj u |>.mp he))
  obtain rfl := p.eq hs ha.halo
  exact ⟨⟨⟨hu,hs⟩,p.clear (ha.trans (agrees_turn _ _))⟩,ha⟩

theorem Face.flag_wrong (a : Face S f b) (c : Coordinates xs) (hl : 3 ≤ xs.length)
    (hi : i ≠ f) (p : Project S i z x) : z f ≠ b := by
  intro hz
  obtain ⟨u,hu,ha⟩ := a.completion hz hi
  obtain ⟨j,hj,hne⟩ := c.another hl f i
  have hs := (a.second hu.1 hi hj).mpr hu.2
  have hp := ha.trans (agrees_turn u i)
  exact p.rules_out hs hu.2 (hp.neighbor j) ha.halo (turn_two_ne u (Ne.symm hne))

theorem Face.flag_read (a : Face S f b) (c : Coordinates xs) (hl : 3 ≤ xs.length)
    (hi : i ≠ f) (p : Project S i z x) : Good S f b x ∧ z f ≠ b := by
  have hn := a.flag_wrong c hl hi p
  have he : turn z f f = b := (turn_at _ _).trans (opposite_bit hn)
  obtain ⟨u,hu,ha⟩ := a.completion he hi
  have hm : Halo i z u := by
    refine ⟨f,fun k ki kf => (turn_else _ kf).symm.trans (ha k ki)⟩
  obtain rfl := p.eq hu.2 hm
  have hg : Agrees i z (turn u f) := by
    intro k hk
    have hh := ha k hk
    by_cases he : k = f
    · subst k; rw [turn_at] at hh; rw [turn_at,← hh,Bool.not_not]
    · rw [turn_else _ he] at hh
      rw [turn_else _ he,hh]
  exact ⟨⟨hu,p.clear hg⟩,hn⟩

theorem Face.project_good (a : Face S f b) (c : Coordinates xs) (hl : 3 ≤ xs.length)
    (p : Project S i z x) : Good S f b x := by
  by_cases h : i = f
  · subst i; exact (a.regular c hl p).1
  · exact (a.flag_read c hl h p).1

theorem Face.flip_good (a : Face S f b) (c : Coordinates xs) (hl : 3 ≤ xs.length)
    (p : Project S i (turn x j) x) : Good S f b x ∧ j = f := by
  refine ⟨a.project_good c hl p,?_⟩
  by_cases he : i = f
  · subst i
    have ha := (a.regular c hl p).2
    by_cases hj : j = f
    · exact hj
    · have := ha j hj
      simp at this
  · obtain ⟨hg,hn⟩ := a.flag_read c hl he p
    by_cases hj : j = f
    · exact hj
    · exact False.elim (hn ((turn_else _ (Ne.symm hj)).trans hg.1.1))

theorem Face.eligible (a : Face S f b) (hx : Good S f b x) :
    Project S f x x := by
  refine ⟨hx.1.2,(agrees_self _ _).halo,?_⟩
  intro y hy hp
  rcases hp.cases with e | e | ⟨j,e | e⟩
  · exact e
  · exact False.elim (hx.2.1 (e ▸ hy))
  · subst y
    by_cases he : j = f
    · subst j; exact False.elim (hx.2.1 hy)
    · exact False.elim ((a _ hx.1.1 j he).mp hy hx.1.2)
  · subst y
    by_cases he : j = f
    · subst j; exact turn_twice _ _
    · exact False.elim (hx.2.2 j he hy)

end ProbeFork.Robust
