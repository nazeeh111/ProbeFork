import Policy

/-!
Two additional pairs specified directly by column masks. The information
example has a simultaneous change in certification and uncertainty costs.
The fourteen-row pair has equal optima and disjoint optimal certification roots.
-/

namespace ProbeFork

open Probe Tree

def information (armA : Bool) : Table Probe Nat :=
  masks 52506 65068 61488 65472 (if armA then 43673 else 43670)

def penalty (armA : Bool) : Table Probe Nat :=
  masks 10920 13516 14576 16128 (if armA then 9754 else 9766)

def rows14 := List.range 14

theorem additional_shared (q : Probe) (hq : q ∈ ordinary) :
    information true q = information false q ∧ penalty true q = penalty false q := by
  cases q <;> first | exact ⟨rfl,rfl⟩ | cases (by decide : e ∉ ordinary) hq

theorem information_changed :
    rows16.filter (fun i => information true e i != information false e i) = [0,1,2,3] ∧
    [0,1,2,3].map (information true e) = [true,false,false,true] ∧
    [0,1,2,3].map (information false e) = [false,true,true,false] := by
  decide +kernel

theorem information_matched : Matched (information true) (information false) rows16 menu 2 := by
  apply matched_by_enumeration
  decide +kernel

theorem penalty_matched : Matched (penalty true) (penalty false) rows14 menu 2 := by
  apply matched_by_enumeration
  decide +kernel

theorem information_upgrade (arm : Bool) :
    (profile (information arm) rows16 ordinary).Perm (List.replicate 8 1 ++ [2,2,2,2]) ∧
    profile (information arm) rows16 menu = List.replicate 16 1 := by
  cases arm <;> decide +kernel

theorem penalty_upgrade (arm : Bool) :
    (profile (penalty arm) rows14 ordinary).Perm (List.replicate 12 1 ++ [2]) ∧
    profile (penalty arm) rows14 menu = List.replicate 14 1 := by
  cases arm <;> decide +kernel

theorem information_laws :
    ∀ qs ∈ subsets menu, (a ∉ qs ∨ b ∉ qs ∨ e ∉ qs) →
      law (information true) rows16 qs = law (information false) rows16 qs := by
  decide +kernel

theorem information_profiles (arm : Bool) :
    (profile (information arm) rows16 [a,b,e]).Perm [1,1,2,2,2,2,3,3] ∧
    (profile (information arm) rows16 [a,b,c,e]).Perm (List.replicate 8 1 ++ [2,2,2,2]) ∧
    (profile (information arm) rows16 [a,b,d,e]).Perm (List.replicate 8 1 ++ [2,2,2,2]) := by
  cases arm <;> decide +kernel

/-- Rows are the answers 00,01,10,11 to (a,e). Each entry counts ones at b,c,d. -/
def cellReadings (T : Table Probe Nat) : List (List Nat) :=
  [false,true].flatMap fun i => [false,true].map fun j =>
    let xs := keep T (keep T rows16 a i) e j
    [b,c,d].map fun q => (keep T xs q true).length

theorem information_splits :
    cellReadings (information true) = [[3,2,2],[2,1,3],[2,1,3],[3,2,2]] ∧
    cellReadings (information false) = [[2,2,2],[3,1,3],[3,1,3],[2,2,2]] := by
  decide +kernel

theorem information_balance (arm : Bool) :
    let T := information arm
    [a,b,c,d,e].map (fun q => law T rows16 [q]) =
      [[8,8],[6,10],[10,6],[6,10],[8,8]] ∧
    law T rows16 [a,e] = [4,4,4,4] ∧
    ∀ q ∈ [a,e], ∀ r ∈ [b,c,d], 4 ∉ law T rows16 [q,r] := by
  cases arm <;> decide +kernel

/-- Last-purchase certification values, ordered first by the probe pair,
    then by the two-bit word in the specified probe order. -/
def finalTable (T : Table Probe Nat) : List (List Nat) :=
  [(a,b),(a,c),(a,d),(a,e),(b,c),(b,d),(b,e),(c,d),(c,e),(d,e)].map fun (x,y) =>
    [false,true].flatMap fun i => [false,true].map fun j =>
      bellman T (keep T (keep T rows16 x i) y j) ((menu.erase x).erase y) 1

theorem information_final_table (arm : Bool) :
    finalTable (information arm) =
      [[1,0,1,1],[0,1,0,1],[1,0,1,1],if arm then [1,1,1,1] else [0,1,1,0],
       [0,1,0,1],[1,1,1,0],[1,1,0,1],[0,0,2,0],[0,0,1,1],[1,1,0,1]] := by
  cases arm <;> decide +kernel

private theorem verify_values {T : Table Probe Nat} {rows : List Nat}
    {adaptive nonadaptive va vb vc vd ve : Nat}
    (ha : bellman T rows menu 3 = adaptive)
    (hf : fixed T rows menu 3 = nonadaptive)
    (hq : ∀ q, forced T rows menu 2 q = select va vb vc vd ve q) :
    Guarantees T rows adaptive nonadaptive va vb vc vd ve := by
  subst adaptive nonadaptive
  refine ⟨bellman_exact _ _ _ _, fixed_exact _ _ _ _, ?_⟩
  intro q
  rw [← hq q]
  exact forced_exact _ _ _ (by cases q <;> decide)

theorem information_a : Guarantees (information true) rows16 4 3 4 3 2 3 4 :=
  verify_values rfl rfl (by intro q; cases q <;> rfl)

theorem information_b : Guarantees (information false) rows16 3 3 3 3 2 3 3 :=
  verify_values rfl rfl (by intro q; cases q <;> rfl)

theorem penalty_a : Guarantees (penalty true) rows14 5 3 5 4 4 4 3 :=
  verify_values rfl rfl (by intro q; cases q <;> rfl)

theorem penalty_b : Guarantees (penalty false) rows14 5 3 3 4 4 4 5 :=
  verify_values rfl rfl (by intro q; cases q <;> rfl)

def certTree := three a e e b c c b
def infoTree := three a e e c b b c
def penaltyTree := three b a c c c a e

theorem information_witnesses :
    Fits menu 3 certTree ∧ Fits menu 3 infoTree ∧
    score (information true) rows16 certTree = 4 ∧
    score (information true) rows16 infoTree = 0 ∧
    batchScore (information true) rows16 [a,b,d] = 3 ∧
    batchScore (information false) rows16 [a,b,d] = 3 := by
  refine ⟨?_, ?_, rfl, rfl, rfl, rfl⟩ <;>
    repeat' first | apply Fits.ask | exact Fits.stop | decide

theorem penalty_witness :
    Fits menu 3 penaltyTree ∧ score (penalty true) rows14 penaltyTree = 4 ∧
    score (penalty false) rows14 penaltyTree = 4 := by
  refine ⟨?_, rfl, rfl⟩
  repeat' first | apply Fits.ask | exact Fits.stop | decide

def informationPair : Pair := ⟨Probe, Nat, inferInstance, information true, information false,
  rows16, ordinary, e⟩

def penaltyPair : Pair := ⟨Probe, Nat, inferInstance, penalty true, penalty false,
  rows14, ordinary, e⟩

theorem information_hierarchy (d : Nat) :
    (informationPair.stage d).Meets (d+2) (2^d*16) (2^d*4) (2^d*3) (2^d*3) := by
  rw [Nat.add_comm d 2]
  apply Pair.iterate
  change Properties (information true) (information false) rows16 ordinary e 2 16 4 3 3
  exact ⟨by decide, rfl, rfl, fun q h => (additional_shared q h).1, by decide +kernel,
    (information_upgrade true).2, (information_upgrade false).2, information_matched,
    information_a.1, information_b.1, information_a.2.1, information_b.2.1⟩

theorem penalty_hierarchy (d : Nat) :
    (penaltyPair.stage d).Meets (d+2) (2^d*14) (2^d*5) (2^d*5) (2^d*3) := by
  rw [Nat.add_comm d 2]
  apply Pair.iterate
  change Properties (penalty true) (penalty false) rows14 ordinary e 2 14 5 5 3
  exact ⟨by decide, rfl, rfl, fun q h => (additional_shared q h).2, by decide +kernel,
    (penalty_upgrade true).2, (penalty_upgrade false).2, penalty_matched,
    penalty_a.1, penalty_b.1, penalty_a.2.1, penalty_b.2.1⟩

end ProbeFork
