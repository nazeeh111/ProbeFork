import BatchPlanning

/-!
Finite gates and masks used in the lower examples. In each column the
bit at position i is the predicted reading of name i. All six-test data
use the same name order as the independent fixed-batch checks.
-/

namespace ProbeFork.Batch.Seeds
open ProbeFork

def sensor (cs : List Nat) : Table Nat Nat :=
  fun j i => (cs[j]?.getD 0).testBit i

def six : List Nat := [0,1,2,3,4,5]
def rows24 := List.range 24
def rows26 := List.range 26

def four (e : Nat) := sensor [5941930,11324620,e,13631743,2093296,987135]
def alternatives := [13212057,13212054,13198950,13002342]
def two (e : Nat) := sensor [63758310,66264696,41685888,58727424,67100672,e]
def replacements := [23771477,43427509]

def roots (T : Table Nat Nat) (rs menu : List Nat) (b : Nat) : List Nat :=
  menu.map (forced T rs menu b)

set_option maxHeartbeats 2000000 in
theorem four_roots :
    alternatives.map (fun e => roots (four e) rows24 six 2) =
      [[4,4,3,2,2,2],[2,2,2,2,2,2],[2,2,3,2,2,2],[4,4,2,2,2,2]] := by
  decide +kernel

set_option maxHeartbeats 2000000 in
theorem two_roots :
    replacements.map (fun e => roots (two e) rows26 six 2) =
      [[2,2,2,2,2,2],[2,2,2,2,3,3]] := by
  decide +kernel

set_option maxHeartbeats 2000000 in
theorem four_optima :
    alternatives.map (fun e => bellman (four e) rows24 six 3) = [4,2,3,4] := by
  decide +kernel

set_option maxHeartbeats 2000000 in
theorem two_optima :
    replacements.map (fun e => bellman (two e) rows26 six 3) = [2,3] := by
  decide +kernel

def proper (qs : List Nat) := (subsets six).filter (fun p => p.length ≤ 3 && p != qs)

set_option maxHeartbeats 2000000 in
theorem four_fixed :
    ∀ e ∈ alternatives,
      (profile (four e) rows24 six).length = 24 ∧
      batchScore (four e) rows24 [0,1,2] = 2 ∧
      ∀ p ∈ proper [0,1,2], law (four e) rows24 p = law (four 13212057) rows24 p := by
  decide +kernel

def marginals (e j : Nat) : List Nat :=
  [false,true].map fun b => batchScore (two e) (keep (two e) rows26 j b) ([3,4,5].erase j)

set_option maxHeartbeats 2000000 in
theorem two_fixed :
    ∀ e ∈ replacements,
      (profile (two e) rows26 six).length = 26 ∧
      (∀ j ∈ [3,4,5], marginals e j = marginals 23771477 j) ∧
      ∀ p ∈ proper [3,4,5], law (two e) rows26 p = law (two 23771477) rows26 p := by
  decide +kernel

end ProbeFork.Batch.Seeds
