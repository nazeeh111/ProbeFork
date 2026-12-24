import TaggedData

/-!
Facts about the two small tables used in the variable-cell construction.
Pair each original count with the count supplied by one new block. The
paired multiset is checked before specializing the number of tags.
-/

namespace ProbeFork.Tagged

open Probe

def tally (arm : Bool) (qs : List Probe) :=
  (law (information arm) rows16 qs).zip (law block rows8 qs)

theorem paired_counts : ∀ qs ∈ subsets menu, (tally true qs).Perm (tally false qs) := by
  decide +kernel

theorem complete_block : ∀ n ∈ law block rows8 menu, n ≤ 1 := by decide +kernel

theorem complete_seed (arm : Bool) : ∀ n ∈ law (information arm) rows16 menu, n ≤ 1 := by
  cases arm <;> decide +kernel

theorem seed_doubleton : 2 ∈ law (information true) rows16 ordinary := by decide +kernel

theorem tree_profiles :
    leaves (information true) rows16 infoTree = List.replicate 8 2 ∧
    leaves block rows8 infoTree = List.replicate 8 1 :=
  ⟨rfl,rfl⟩

theorem batch_profiles :
    law (information false) rows16 [e,a,b] = [2,2,1,3,1,3,2,2] ∧
    law block rows8 [e,a,b] = List.replicate 8 1 :=
  ⟨rfl,rfl⟩

abbrev Path := List (Probe × Bool)

def counts (p : Path) : Nat × Nat :=
  ((alive (information false) rows16 p).length, (alive block rows8 p).length)

def partner (q : Probe) := if q = a then e else a

theorem any_probe (q : Probe) : q ∈ menu := by cases q <;> decide

theorem first_counts :
    ∀ q ∈ menu, q ∉ [a,e] → counts [(q,true)] ∈ [(10,4),(6,2)] := by
  decide +kernel

theorem child_counts :
    ∀ q ∈ [a,e], ∀ i : Bool,
      counts [(q,i)] = (8,4) ∧ ∀ x ∈ menu, x ≠ partner q →
        counts [(q,i),(x,true)] ∈ [(0,0),(8,4),(5,2),(3,1)] := by
  decide +kernel

theorem crossed_counts :
    ∀ q ∈ [a,e], ∀ i : Bool,
      counts [(q,i),(partner q,!i)] = (4,2) ∧ ∀ x ∈ menu,
        counts [(q,i),(partner q,!i),(x,true)] ∈ [(0,0),(4,2),(3,1),(1,0),(3,2)] := by
  decide +kernel

end ProbeFork.Tagged
