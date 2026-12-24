import BoundMinimum
import RowsFamily

/-!
The finite mask calculation identifies the two successful names of any
optimal tree on the minimum-width seed. The reader for an individual row
is the same one used throughout the main development.
-/

namespace ProbeFork.NamedBound.Minimum

open Rows Rows.Family

def marked (x : Nat) : Bool := decide (x = 10 ∨ x = 22)

set_option maxHeartbeats 4000000 in
theorem seed_mask :
    ∀ item ∈ outcomes left population menu 3, 2 ≤ item.2 →
      ∀ x ∈ population, item.1.testBit x = marked x := by
  decide +kernel

theorem seed_choice {x : Nat} {want : Bool} (hx : x ∈ population)
    (h : Within left population menu 3 x want 0) : want = marked x := by
  have base : Witness left right population old 5 2 30 2 1 1 := thirty
  have count : bellman left population menu 3 = 2 := base.left.value
  rw [Within, count, Nat.sub_zero, feasible_mask hx] at h
  obtain ⟨item,mem,hit,top⟩ := h
  exact hit.symm.trans (seed_mask item mem top x hx)

end ProbeFork.NamedBound.Minimum
