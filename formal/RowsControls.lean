import RowsSeed
import RowsFlags
import RowsSwap
import RowsNine
import RowsFirst
import RowsBound

/-!
Boundary cases and neighboring false statements. The edited sensor shifts
a named success only on a batch too large to buy at the advertised budget.
-/

namespace ProbeFork.Rows.Controls

def edited : Input := {twentyTwo with right := 3843417}

theorem labeled_triple :
    law (twentyTwo.read true) (List.range 22) [5,0,1] ≠
    law (twentyTwo.read false) (List.range 22) [5,0,1] := by
  decide +kernel

theorem incomplete_check :
    law (twentyTwo.read false) (List.range 22) six = law (edited.read false) (List.range 22) six ∧
    (∀ qs ∈ batches six 3,
      (flags (twentyTwo.read false) (List.range 22) qs).Perm
        (flags (edited.read false) (List.range 22) qs)) ∧
    ¬ Named (twentyTwo.read false) (edited.read false) (List.range 22) six := by
  refine ⟨by decide +kernel,by decide +kernel,?_⟩
  intro h
  have sub : [5,0,1,3].Sublist six := mem_subsets.mp (by decide +kernel)
  have change := h [5,0,1,3] sub 12 (by decide)
  have change' : 12 ∈ flags (twentyTwo.read false) (List.range 22) [5,0,1,3] ↔
      12 ∈ flags (edited.read false) (List.range 22) [5,0,1,3] := by
    rw [flags_mem List.nodup_range,flags_mem List.nodup_range,change]
  exact (by decide +kernel : ¬
    (12 ∈ flags (twentyTwo.read false) (List.range 22) [5,0,1,3] ↔
     12 ∈ flags (edited.read false) (List.range 22) [5,0,1,3])) change'

/-- A single seed row is impossible to miss. The two lifted copies can
both be missed by stopping, so the price theorem needs its size hypothesis. -/
def single : Table Nat Nat := fun _ _ => false

theorem singleton_control :
    (¬ Within single [0] [0] 0 0 false 2) ∧
    Within (lift single 0) (expand [0]) (some 0 :: more []) 1 (0,false) false 2 := by
  constructor
  · intro h
    have le := Feasible.missed h (by decide)
    simp at le
  · unfold Within
    exact Feasible.stop rfl (by decide +kernel)

open Swap

theorem sharp_inclusion :
    (Within (nine.read false) nine.rows nine.menu 3 0 true 0 ∧
      ¬ Within (nine.read true) nine.rows nine.menu 3 0 true 0) ∧
    nine.rows.length = 9 ∧ nine.menu.length = 5 ∧ nine.budget = 3 := by
  have h := nine_exchange
  refine ⟨⟨(h.solveB 0).mpr ⟨0,rfl,Nat.le_refl _⟩,?_⟩,rfl,rfl,rfl⟩
  intro yes
  obtain ⟨j,hj,le⟩ := (h.solveA 0).mp yes
  have := Option.some.inj hj
  omega

theorem sharp_miss :
    (Within (five.read false) five.rows five.menu 2 0 false 0 ∧
      ¬ Within (five.read true) five.rows five.menu 2 0 false 0) ∧
    five.rows.length = 5 ∧ five.menu.length = 3 ∧ five.budget = 2 := by
  have h := five_exchange
  refine ⟨⟨(h.missB 0).mpr ⟨0,rfl,Nat.le_refl _⟩,?_⟩,rfl,rfl,rfl⟩
  intro yes
  obtain ⟨j,hj,le⟩ := (h.missA 0).mp yes
  have := Option.some.inj hj
  omega

end ProbeFork.Rows.Controls
