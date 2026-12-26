import BatchSeeds

/-!
Three settings on sixteen names. Here bit i of a mask records whether
word i occurs. The five tests read u, v, q, s, t from low to high bit.
The first three form the only affordable batch whose full law can change.
-/

namespace ProbeFork.Batch.Scalar
open ProbeFork

def masks : List Nat := [0x96969e07,0x96699e07,0x69699e07]
def support (m : Nat) := (List.range 32).filter (m.testBit ·)
def readBit : Table Nat Nat := fun j w => w.testBit j
def five : List Nat := [0,1,2,3,4]
def primary : List Nat := [0,1,2]
def value (m : Nat) := bellman readBit (support m) five 3

/-- Even the four-test projections omitting one primary are public. -/
def publicSets := (subsets five).filter fun p =>
  !p.contains 0 || !p.contains 1 || !p.contains 2

set_option maxHeartbeats 2000000 in
/-- The projected law here includes zero counts. -/
theorem fixed :
    publicSets.length = 28 ∧
    (∀ p ∈ batches five 3, p = primary ∨ p ∈ publicSets) ∧
    ∀ m ∈ masks,
      (support m).length = 16 ∧
      (profile readBit (support m) five).length = 16 ∧
      (support m).map (· / 2) = (support 0x96969e07).map (· / 2) ∧
      batchScore readBit (support m) primary = 2 ∧
      ∀ p ∈ publicSets, law readBit (support m) p = law readBit (support 0x96969e07) p := by
  decide +kernel

/-- Lexicographic order on (u,v,q), so the third bit varies fastest. -/
theorem primary_laws :
    masks.map (fun m => law readBit (support m) primary) =
      [[1,3,4,0,4,0,1,3], [2,2,3,1,3,1,2,2], [3,1,2,2,2,2,3,1]] := by
  decide +kernel

set_option maxHeartbeats 2000000 in
theorem openings :
    masks.map (fun m => Seeds.roots readBit (support m) five 2) =
      [[4,4,4,2,2], [3,3,2,2,2], [2,2,2,2,2]] := by
  decide +kernel

set_option maxHeartbeats 2000000 in
theorem optima : masks.map value = [4,3,2] := by
  decide +kernel

/-- For any proposed binary answer, two settings receive the same bit
even though their optimal numbers of isolated names are different. -/
theorem collision {f : Nat → Nat} {a b c : Nat}
    (h : masks.map f = [a,b,c]) (hab : a ≠ b) (hac : a ≠ c) (hbc : b ≠ c)
    (send : Nat → Bool) :
    ∃ m ∈ masks, ∃ n ∈ masks, send m = send n ∧ f m ≠ f n := by
  have pigeon : ∀ x y z : Bool, x = y ∨ x = z ∨ y = z := by decide +kernel
  simp only [masks, List.map_cons, List.map_nil, List.cons.injEq] at h
  obtain ⟨ha, hb, hc, _⟩ := h
  rcases pigeon (send 0x96969e07) (send 0x96699e07) (send 0x69699e07) with ab | ac | bc
  · exact ⟨_, by decide, _, by decide, ab, by rw [ha, hb]; exact hab⟩
  · exact ⟨_, by decide, _, by decide, ac, by rw [ha, hc]; exact hac⟩
  · exact ⟨_, by decide, _, by decide, bc, by rw [hb, hc]; exact hbc⟩

theorem no_scalar_bit (send : Nat → Bool) :
    ∃ m ∈ masks, ∃ n ∈ masks, send m = send n ∧ value m ≠ value n :=
  collision optima (by decide) (by decide) (by decide) send

end ProbeFork.Batch.Scalar
