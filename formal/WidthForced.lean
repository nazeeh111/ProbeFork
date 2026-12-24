import Width

/-!
The fixed-width necessity argument also preserves each legal forced
first-action optimum, although the optimal final choices can differ.
-/

namespace ProbeFork

open Lean.Grind Std

variable {Q R S : Type} [DecidableEq Q] {T : Table Q R} {U : Table Q S}
  {rows : List R} {other : List S} {menu : List Q} {q : Q} {n k : Nat}
  {A : Type} [IntModule A] [LE A] [LT A] [IsLinearOrder A]
    [LawfulOrderLT A] [OrderedAdd A] {F : Nat → A}

def ForcedMinimum (T : Table Q R) (rows : List R) (menu : List Q)
    (k : Nat) (q : Q) (C : List Nat → A) (v : A) : Prop :=
  (∀ t, Fits menu (k+1) t → root t = some q → v ≤ C (leaves T rows t)) ∧
  (∃ t, Fits menu (k+1) t ∧ root t = some q ∧ C (leaves T rows t) = v)

theorem width_forced (hf : Convex F) (hflat : FlatInterior F (2^n))
    (hk : 0 < k) (hm : menu.length = k+n+1)
    (hr : Resolves T rows menu) (hu : Resolves U other menu)
    (hc : SameCounts T U rows other menu k)
    {x y : A} (hx : ForcedMinimum T rows menu k q (cost F) x)
    (hy : ForcedMinimum U other menu k q (cost F) y) : x = y := by
  obtain ⟨t,ht,rt,et⟩ := hx.2
  obtain ⟨u,hv,ru,eu⟩ := hy.2
  obtain ⟨v,hv',rv,iv⟩ := width_transfer hf hflat hm hr hu hc ht
  obtain ⟨w,hw,rw',iw⟩ := width_transfer hf hflat hm hu hr hc.symm hv
  rw [et] at iv
  rw [eu] at iw
  exact le_antisymm (le_trans (hx.1 _ hw ((rw' hk).symm.trans ru)) iw)
    (le_trans (hy.1 _ hv' ((rv hk).symm.trans rt)) iv)

end ProbeFork
