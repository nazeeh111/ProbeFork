import RowsFlags
import RowsVerify

/-!
Equal joint laws and equal isolation flags can hide different prices.
Here the two labellings exchange the last readings of cases zero and one.
The demonstrations use the unrestricted table API. The stricter training
generator excludes changes that only reorder a complete response support.
-/

namespace ProbeFork.Rows.Swap

structure Data where
  size : Nat
  old : List Nat
  a : Nat
  b : Nat
  budget : Nat

def five : Data := ⟨5,[28,16],26,25,2⟩
def nine : Data := ⟨9,[332,432,192,256],42,41,3⟩
def eleven : Data := ⟨11,[1996,368,1408,1536],170,169,3⟩

def Data.special (p : Data) := p.old.length
def Data.rows (p : Data) := List.range p.size
def Data.menu (p : Data) := p.special :: List.range p.special
def Data.read (p : Data) (arm : Bool) : Table Nat Nat :=
  fun q x =>
    let ending := if arm then p.a else p.b
    (if q = p.special then ending else p.old[q]?.getD 0).testBit x

structure Exchange (p : Data) (value fixed : Nat)
    (aSolve aMiss bSolve bMiss : Nat) : Prop where
  shared : Shared (p.read true) (p.read false) (List.range p.special)
  leftFull : Full (p.read true) p.rows p.menu
  rightFull : Full (p.read false) p.rows p.menu
  laws : Matched (p.read true) (p.read false) p.rows p.menu p.menu.length
  names : Named (p.read true) (p.read false) p.rows p.menu
  topA : Optimum (p.read true) p.rows p.menu p.budget value
  topB : Optimum (p.read false) p.rows p.menu p.budget value
  fixedA : FixedOptimum (p.read true) p.rows p.menu p.budget fixed
  fixedB : FixedOptimum (p.read false) p.rows p.menu p.budget fixed
  solveA : Price (p.read true) p.rows p.menu p.budget 0 true (some aSolve)
  missA : Price (p.read true) p.rows p.menu p.budget 0 false (some aMiss)
  solveB : Price (p.read false) p.rows p.menu p.budget 0 true (some bSolve)
  missB : Price (p.read false) p.rows p.menu p.budget 0 false (some bMiss)

private theorem check (p : Data) {value f asol amiss bsol bmiss : Nat}
    (full : (flags (p.read true) p.rows p.menu).Perm p.rows)
    (laws : Matched (p.read true) (p.read false) p.rows p.menu p.menu.length)
    (hn : ∀ qs ∈ subsets p.menu,
      (flags (p.read true) p.rows qs).Perm (flags (p.read false) p.rows qs))
    (topA : bellman (p.read true) p.rows p.menu p.budget = value)
    (topB : bellman (p.read false) p.rows p.menu p.budget = value)
    (fixedA : fixed (p.read true) p.rows p.menu p.budget = f)
    (fixedB : fixed (p.read false) p.rows p.menu p.budget = f)
    (aa : checkPrice (p.read true) p.rows p.menu p.budget 0 true (some asol) = true)
    (ab : checkPrice (p.read true) p.rows p.menu p.budget 0 false (some amiss) = true)
    (ba : checkPrice (p.read false) p.rows p.menu p.budget 0 true (some bsol) = true)
    (bb : checkPrice (p.read false) p.rows p.menu p.budget 0 false (some bmiss) = true) :
    Exchange p value f asol amiss bsol bmiss := by
  have shared : Shared (p.read true) (p.read false) (List.range p.special) := by
    intro q hq
    have ne := Nat.ne_of_lt (List.mem_range.mp hq)
    funext x
    simp [Data.read,ne]
  have nd : p.rows.Nodup := List.nodup_range
  have h := names_by_flags nd hn
  have ht := full_by_flags nd full
  have hu : Full (p.read false) p.rows p.menu :=
    fun x hx => (h _ (.refl _) x hx).mp (ht x hx)
  exact ⟨shared,ht,hu,laws,h,topA ▸ bellman_exact _ _ _ _,topB ▸ bellman_exact _ _ _ _,
    fixedA ▸ fixed_exact _ _ _ _,fixedB ▸ fixed_exact _ _ _ _,checkPrice_sound aa,
    checkPrice_sound ab,checkPrice_sound ba,checkPrice_sound bb⟩

theorem five_exchange : Exchange five 3 3 0 2 0 0 := by
  apply check
  all_goals first | apply matched_by_enumeration; decide +kernel | decide +kernel

theorem nine_exchange : Exchange nine 6 5 1 0 0 2 := by
  apply check
  all_goals first | apply matched_by_enumeration; decide +kernel | decide +kernel

theorem eleven_exchange : Exchange eleven 7 4 1 0 0 0 := by
  apply check
  all_goals first | apply matched_by_enumeration; decide +kernel | decide +kernel

theorem nine_forced :
    (List.range 5).map (forced (nine.read true) nine.rows nine.menu 2) = [5,5,4,3,6] ∧
    (List.range 5).map (forced (nine.read false) nine.rows nine.menu 2) = [5,5,4,3,6] := by
  decide +kernel

end ProbeFork.Rows.Swap
