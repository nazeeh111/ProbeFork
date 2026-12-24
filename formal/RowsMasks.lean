import RowsFamily
import RowsSeed
import RowsStages

/-!
The 22-row pair. Counts and masks are given explicitly so an auditor can
compare the reachable sets independently. Every pair below is checked by
kernel reduction of the enumeration proved complete in RowsFamily.
-/

namespace ProbeFork.Rows.NamedMasks
open Family

def armsA : List Item :=
  [(0,0),(32,1),(1048576,1),(4,1),(36,2),(8192,1),(8,1),
   (40,2),(1048584,2),(12,2),(44,3),(8200,2),(266240,2),(266272,3),
   (1314816,3),(266244,3),(266276,4),(274432,3),(262144,1),(262176,2),(1310720,2),
   (262148,2),(262180,3),(270336,2),(4096,1),(4128,2),(1052672,2),(4100,2),
   (4132,3),(12288,2),(2097152,1),(2097184,2),(3145728,2),(2097156,2),(1048608,2),
   (3145760,3),(1048616,3),(2097188,3),(1,1),(2097153,2),(9,2),(1048577,2),
   (3145729,3),(1048585,3),(5,2),(2097157,3),(13,3),(1048580,2),(3145732,3),
   (1048588,3),(1060864,3),(1056768,2),(262145,2)]

def armsB : List Item :=
  [(0,0),(1048576,1),(8,1),(4096,1),(32,1),(1048608,2),(40,2),
   (4128,2),(4,1),(1048580,2),(12,2),(4100,2),(36,2),(1048612,3),
   (44,3),(4132,3),(270336,2),(1318912,3),(270344,3),(274432,3),(262144,1),
   (1310720,2),(262152,2),(266240,2),(8192,1),(1056768,2),(8200,2),(12288,2),
   (2097152,1),(3145728,2),(1048584,2),(2097184,2),(3145760,3),(1048616,3),(2097156,2),
   (2097188,3),(1,1),(2097153,2),(9,2),(1048577,2),(3145729,3),(1048585,3),
   (5,2),(2097157,3),(13,3),(3145732,3),(1048588,3),(1060864,3),(1052672,2),
   (262145,2)]

theorem certified_A :
    outcomes (twentyTwo.read true) (List.range 22) six 3 = armsA := by
  decide +kernel

theorem certified_B :
    outcomes (twentyTwo.read false) (List.range 22) six 3 = armsB := by
  decide +kernel

def bestMasks (ps : List Item) (top : Nat) : List Nat :=
  (ps.filter fun p => p.2 == top).map Prod.fst

theorem masks_counts :
    armsA.length = 53 ∧ (armsA.map Prod.fst).Nodup ∧
    armsB.length = 50 ∧ (armsB.map Prod.fst).Nodup ∧
    bestMasks armsA 4 = [266276] ∧ (bestMasks armsB 3).length = 16 ∧
    (bestMasks armsB 3).Nodup := by
  decide +kernel

def mandatory : List Nat := [2,5,12,18]
def costly : List Nat := [0,3,13,20,21]

/-- The mandatory and costly lists refer to A. Their union is the set
of optional cases in B. Other rows cannot be certified in three tests. -/
def cost (a : Bool) (x : Nat) (want : Bool) : Option Nat :=
  if want then
    if x ∈ mandatory then some 0
    else if x ∈ costly then some (if a then 1 else 0)
    else none
  else some (if a && decide (x ∈ mandatory) then 1 else 0)

private theorem audit :
    ∀ x ∈ List.range 22, ∀ want : Bool,
      accepts armsA 4 x want (cost true x want) = true ∧
      accepts armsB 3 x want (cost false x want) = true := by
  decide +kernel

theorem row_prices (a : Bool) (x : Nat) (hx : x ∈ List.range 22) (want : Bool) :
    Price (twentyTwo.read a) (List.range 22) six 3 x want (cost a x want) := by
  have h : Witness (twentyTwo.read true) (twentyTwo.read false)
      (List.range 22) oldSix 5 2 22 4 3 3 := named22
  apply priced hx
  cases a
  · have right : bellman (twentyTwo.read false) (List.range 22) six 3 = 3 := h.right.value
    rw [certified_B,right]
    exact (audit x hx want).2
  · have left : bellman (twentyTwo.read true) (List.range 22) six 3 = 4 := h.left.value
    rw [certified_A,left]
    exact (audit x hx want).1

theorem copied_prices (a : Bool) (x : Nat) (hx : x ∈ List.range 22) (want : Bool)
    (d : Nat) (z : Fin d → Bool) :
    AtPrice (twentyTwo.pair.stage d) a (3+d) (copy twentyTwo.pair d x z)
      want (cost a x want) := by
  apply (price_stage (p := twentyTwo.pair) (by change 5 ∉ oldSix; decide) (by decide) hx z).mpr
  cases a <;> exact row_prices _ x hx want

end ProbeFork.Rows.NamedMasks
