import Width
import PackedOptima

/-!
Exact width for a gap. Write k=d+2. The first positive second difference
at r≥2 determines the least width k+1+ceil(log₂(r+2)).
-/

namespace ProbeFork

open Lean.Grind Std

variable {A : Type} [IntModule A] [LE A] [LT A] [IsLinearOrder A]
  [LawfulOrderLT A] [OrderedAdd A] {F : Nat → A}

def BendAt (F : Nat → A) (r : Nat) : Prop := F r - F (r-1) < F (r+1) - F r

def GapAtWidth (F : Nat → A) (k width : Nat) : Prop :=
  ∃ (p : Pair) (n : Nat) (x y : A),
    Tagged.Valid p k n width ∧ x < y ∧ p.Minima (k+1) (cost F) x y

private theorem width_witness (hf : Convex F) (d b m : Nat) (h : m+4 ≤ 4*2^b)
    (hs : F (m+2) - F (m+1) < F (m+3) - F (m+2)) :
    GapAtWidth F (d+2) (d+5+b) := by
  let j : Packed.Slot := ⟨m%4,by omega⟩
  let w := m/4
  have he : j.val + 4*w = m := Nat.mod_add_div m 4
  have hr : Packed.Room j b w := by
    unfold Packed.Room Packed.center
    omega
  have hm := hr.minima d hf
  rw [he] at hm
  exact ⟨_,_,_,_,hr.valid d,Tagged.strict m d hs,hm⟩

theorem width_characterization (hf : Convex F) (d width : Nat) :
    GapAtWidth F (d+2) width ↔
    ∃ r, 2 ≤ r ∧ r+2 ≤ 2^(width-(d+2)-1) ∧ BendAt F r := by
  constructor
  · rintro ⟨p,_,x,y,h,hxy,hm⟩
    letI := p.eqQuery
    have he := curvature_required hf rfl (resolves_of_profile h.leftDistinct)
      (resolves_of_profile h.rightDistinct) (h.matched.counts (Nat.le_refl _))
      hm.1 hm.2.1 (show x ≠ y from by grind)
    rw [h.size] at he
    exact he
  · rintro ⟨r,hr,hl,hs⟩
    have hh : d+5 ≤ width := by
      by_cases small : width-(d+2)-1 ≤ 1
      · have := Nat.pow_le_pow_right (n := 2) (by decide) small
        omega
      · omega
    let b := width-(d+5)
    let m := r-2
    have he : width-(d+2)-1 = 2+b := by unfold b; omega
    rw [he,Nat.pow_add,show 2^2 = 4 from rfl] at hl
    rw [show width = d+5+b by unfold b; omega]
    apply width_witness hf d b m (by unfold m; omega)
    rw [show m+2=r by unfold m; omega,show m+1=r-1 by unfold m; omega,
      show m+3=r+1 by unfold m; omega]
    exact hs

/-- The bit-length convention avoids real logarithms. width_spec says this
    tag width is the least integer j satisfying r+1 < 2^j. -/
theorem minimum_convex_width (hf : Convex F) (d width r : Nat)
    (hr : 2 ≤ r) (hs : BendAt F r) (first : ∀ j, 2 ≤ j → BendAt F j → r ≤ j) :
    GapAtWidth F (d+2) width ↔ (d+2)+1+Tagged.width (r+1) ≤ width := by
  rw [width_characterization hf]
  obtain ⟨cap,minimal⟩ := Tagged.width_spec (r+1)
  constructor
  · rintro ⟨j,hj,hcap,hb⟩
    have := first j hj hb
    have hw := minimal (width-(d+2)-1) (by omega)
    have hpos : 0 < Tagged.width (r+1) := by
      by_cases hz : Tagged.width (r+1) = 0
      · rw [hz,Nat.pow_zero] at cap
        omega
      · omega
    omega
  · intro h
    have hp := Nat.pow_le_pow_right (n := 2) (by decide)
      (by omega : Tagged.width (r+1) ≤ width-(d+2)-1)
    exact ⟨r,hr,by omega,hs⟩

end ProbeFork
