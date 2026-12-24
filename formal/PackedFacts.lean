import PackedData

/-!
Facts about the four initial designs. For each subset we retain the number
of words in one full tag in addition to the count in the selected initial
slices. An arbitrary number of full tags can then be added at once.
-/

namespace ProbeFork.Packed

open Probe
open Tagged (Path partner ideal mixed)

def joint (j : Slot) (z o arm : Bool) (qs : List Probe) :=
  (law (seed j arm) (selected j z o) qs).zip (law grid cube qs)

theorem paired : ∀ (j : Slot) (z o : Bool), ∀ qs ∈ subsets menu,
    (joint j z o true qs).Perm (joint j z o false qs) := by
  decide +kernel

theorem labeled : ∀ (j : Slot), ∀ qs ∈ subsets menu, qs.length ≤ 2 →
    law (seed j true) (sites j) qs = law (seed j false) (sites j) qs := by
  decide +kernel

theorem labeled_marker : ∀ (j : Slot) (i t : Bool),
    ((keep (seed j true) (sites j) e i).filter fun r => (marker j).testBit r == t).length =
    ((keep (seed j false) (sites j) e i).filter fun r => (marker j).testBit r == t).length := by
  decide +kernel

theorem complete : ∀ (j : Slot) (z o arm : Bool), (z && o) = false →
    ∀ n ∈ law (seed j arm) (selected j z o) menu, n ≤ 1 := by
  decide +kernel

theorem core_pair : ∀ j : Slot, 2 ∈ law (seed j true) (selected j true false) ordinary := by
  decide +kernel

theorem full_separates : ∀ n ∈ law grid cube menu, n ≤ 1 := by decide +kernel

theorem design_a : ∀ j : Slot,
    leaves (seed j true) (sites j) infoTree = ideal j.val := by decide +kernel

theorem design_b : ∀ j : Slot,
    (law (seed j false) (sites j) [e,a,b]).Perm (mixed j.val) := by decide +kernel

theorem full_equal :
    leaves grid cube infoTree = List.replicate 8 4 ∧
    law grid cube [e,a,b] = List.replicate 8 4 := ⟨rfl,rfl⟩

def coreLive (j : Slot) (p : Path) := alive (seed j false) (sites j) p
def fullLive (p : Path) := alive grid cube p
def marked (j : Slot) (p : Path) :=
  ((coreLive j p).filter fun i => (marker j).testBit i == true).length

/-- At a balanced prefix, f times the center is the desired count on
    either side of the next split. Tag imbalances are measured in units f. -/
abbrev Stage (j : Slot) (p : Path) (f : Nat) : Prop :=
  (coreLive j p).length = 2*f * center j ∧ (fullLive p).length = 8*f ∧
  (marked j p + f = f * center j ∨ marked j p + 2*f = f * center j ∨
    f * center j + f = marked j p)

/-- The initial imbalance persists after adding any number of full tags. -/
abbrev Off (j : Slot) (p : Path) (x : Probe) (f needed : Nat) : Prop :=
  let a := (coreLive j (p ++ [(x,true)])).length
  let b := (fullLive (p ++ [(x,true)])).length
  (a + needed ≤ f * center j ∧ b ≤ 4*f) ∨ (f * center j + needed ≤ a ∧ 4*f ≤ b)

theorem initial : ∀ j : Slot, Stage j [] 4 ∧
    ∀ x ∈ menu, x ∉ [a,e] → Off j [] x 4 2 := by
  decide +kernel

theorem single : ∀ (j : Slot), ∀ q ∈ [a,e], ∀ i : Bool, Stage j [(q,i)] 2 ∧
    ∀ x ∈ menu, x ≠ partner q → Off j [(q,i)] x 2 1 := by
  decide +kernel

theorem crossed : ∀ (j : Slot), ∀ q ∈ [a,e], ∀ i : Bool,
    Stage j [(q,i),(partner q,!i)] 1 ∧
    ∀ x ∈ menu, Off j [(q,i),(partner q,!i)] x 1 1 := by
  decide +kernel

end ProbeFork.Packed
