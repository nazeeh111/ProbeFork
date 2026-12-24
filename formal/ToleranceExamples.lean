import MaskFamily

/-!
The public four- and five-purchase examples in probefork/tolerance.py.
The numbers 129, 9, ... are masks on prefixes, with the first bit least
significant. This checks the claimed coverage of these particular pairs.
-/

namespace ProbeFork.Robust.Examples

open Mask

variable {Q : Type} [DecidableEq Q]

def code (x : Word Q) : List Q → Nat
  | [] => 0
  | i :: is => (if x i then 1 else 0) + 2 * code x is

def masks (rs : List Q) (even odd : Nat) : Masks Q :=
  fun p x => (if p then odd else even).testBit (code x rs)

def rs4 : List (Fin 5) := [0,1,2]
def rs5 : List (Fin 6) := [0,1,2,3]

theorem coords4 : Coordinates (3::4::rs4) := by
  constructor <;> decide +kernel

theorem coords5 : Coordinates (4::5::rs5) := by
  constructor <;> decide +kernel

private theorem instance_of_masks {rs : List Q} {f j : Q} {M : Masks Q} {n a b : Nat}
    (c : Coordinates (f::j::rs)) (hl : 1 ≤ rs.length)
    (h : number rs (M false) = number rs (M true) ∧
      (∃ x ∈ cube rs, M false x = true ∧ M true x = true) ∧
      2^rs.length + 2 * number rs (M false) = n ∧
      number rs (clear rs M false) = a ∧ number rs (clear rs M true) = b) :
    Witness rs M f j n a b := by
  obtain ⟨he,ho,rfl,rfl,rfl⟩ := h
  exact witness c hl he ho

/-- Four purchases, the stronger example with O={0001,1101}. -/
theorem four : Witness rs4 (masks rs4 129 9) 3 4 12 2 0 ∧
    NoRecord rs4 (masks rs4 129 9) 3 4 := by
  exact ⟨instance_of_masks coords4 (by decide) (by decide +kernel),
    no_record coords4 (by decide) (by decide +kernel)⟩

/-- Five purchases and two nonzero optima. -/
theorem five : Witness rs5 (masks rs5 6160 22) 4 5 22 5 1 := by
  exact instance_of_masks coords5 (by decide) (by decide +kernel)

/-- Five purchases and no possible success in the right arm. -/
theorem five_zero : Witness rs5 (masks rs5 1680 23) 4 5 24 4 0 ∧
    NoRecord rs5 (masks rs5 1680 23) 4 5 := by
  exact ⟨instance_of_masks coords5 (by decide) (by decide +kernel),
    no_record coords5 (by decide) (by decide +kernel)⟩

/-- The special four-bit variant of the family generator. -/
theorem four_family : Witness rs4 (masks rs4 129 17) 3 4 12 1 0 ∧
    NoRecord rs4 (masks rs4 129 17) 3 4 := by
  exact ⟨instance_of_masks coords4 (by decide) (by decide +kernel),
    no_record coords4 (by decide) (by decide +kernel)⟩

/-- The five-bit variant has two singleton majority blocks. -/
theorem five_family : Witness rs5 (masks rs5 40965 4369) 4 5 24 3 0 ∧
    NoRecord rs5 (masks rs5 40965 4369) 4 5 := by
  exact ⟨instance_of_masks coords5 (by decide) (by decide +kernel),
    no_record coords5 (by decide) (by decide +kernel)⟩

end ProbeFork.Robust.Examples
