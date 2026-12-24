import BoundScalar
import BoundLabels

/-!
All copies of seed names 10 and 22 get the high weight. The formula
holds for any common pair of ordered nonnegative weights. Labeled counts
and profile matching are the original unweighted conditions.
-/

namespace ProbeFork.NamedBound.Minimum

open Rows Lean.Grind Std

def weight {M : Type} (d : Nat) (lo hi : M) (x : (seed.stage d).Row) : M :=
  if marked (original seed d x) then hi else lo

theorem weight_of_copy {M : Type} (d : Nat) (lo hi : M) (x : Nat) (z : Fin d → Bool) :
    weight d lo hi (copy seed d x z) = if x = 10 ∨ x = 22 then hi else lo := by
  have eq : (original seed d (copy seed d x z) : Nat) = x := original_copy seed d x z
  rw [weight, eq, marked]
  simp

/-- With high weight w and unit low weight, normalized success rates
differ by w / (2w + 28). This is the exact additive formulation. -/
theorem named_weights {M : Type} [NatModule M] [LE M] [IsLinearOrder M] [OrderedAdd M]
    (d : Nat) {lo hi : M} (nn : 0 ≤ lo) (order : lo ≤ hi) :
    let p := seed.stage d
    letI := p.eqQuery
    let qs := p.special :: p.old
    let t := 2^d
    let w := weight d lo hi
    mass p.rows w = (2*t) • hi + (28*t) • lo ∧
      WeightedOptimum p.left p.rows w qs (d+2+1) ((2*t) • hi) ∧
      WeightedOptimum p.right p.rows w qs (d+2+1) (t • hi) := by
  letI := (seed.stage d).eqQuery
  have h := all_orders d
  obtain ⟨tree,fit,top⟩ := h.left.2
  have hw (x) (hx : x ∈ (seed.stage d).rows) :
      weight d lo hi x = if hit (seed.stage d).left (seed.stage d).rows x tree then hi else lo := by
    rw [exact_hits fit top x hx]
    rfl
  have result := weight_plan h.distinct h.shared h.named h.left h.right fit top nn order hw
  rw [h.count, show 2^d*30 - 2*2^d = 28*2^d by omega] at result
  exact result

/-- The strictly positive choice 14 on the selected names and 1 elsewhere. -/
theorem quarter (d : Nat) :
    let p := seed.stage d
    letI := p.eqQuery
    let qs := p.special :: p.old
    let t := 2^d
    ∃ w : p.Row → Nat, (∀ x, 1 ≤ w x) ∧ mass p.rows w = 56*t ∧
      WeightedOptimum p.left p.rows w qs (d+2+1) (28*t) ∧
      WeightedOptimum p.right p.rows w qs (d+2+1) (14*t) ∧
      4 * (28*t - 14*t) = mass p.rows w ∧ mass p.rows w < 5 * (28*t - 14*t) := by
  letI := (seed.stage d).eqQuery
  obtain ⟨total,ha,hc⟩ := named_weights d (lo := (1 : Nat)) (hi := 14) (by decide) (by decide)
  let w := weight d (1 : Nat) 14
  change mass (seed.stage d).rows w = (2*2^d)*14 + (28*2^d)*1 at total
  have pos := Nat.two_pow_pos d
  have nn (x) : 1 ≤ w x := by unfold w weight; split <;> decide
  refine ⟨w,nn,by omega,?_,?_,by omega,by omega⟩
  · rw [show 28*2^d = (2*2^d)*14 by omega]
    exact ha
  · rw [Nat.mul_comm 14 (2^d)]
    exact hc

end ProbeFork.NamedBound.Minimum
