import RowsFlags

/-!
Three finite examples from the named-row search. Bits of each integer
are read from the low end. The distinguished test is indexed 5.
-/

namespace ProbeFork.Rows

structure Input where
  count : Nat
  ordinary : List Nat
  left : Nat
  right : Nat

def Input.read (w : Input) (side : Bool) : Table Nat Nat :=
  fun q x => (if q = 5 then (if side then w.left else w.right) else w.ordinary[q]?.getD 0).testBit x

def oldSix : List Nat := [0,1,2,3,4]
def six := 5 :: oldSix

def Input.pair (w : Input) : Pair :=
  ⟨Nat,Nat,inferInstance,w.read true,w.read false,List.range w.count,oldSix,5⟩

theorem Input.shared (w : Input) : Shared (w.read true) (w.read false) oldSix := by
  intro q hq
  have ne : q ≠ 5 := fun he => (by decide : 5 ∉ oldSix) (he ▸ hq)
  funext x
  simp [Input.read,ne]

def eighteen : Input := ⟨18,[156646,230392,260992,261376,261632],86869,176309⟩
def twentyTwo : Input := ⟨22,[3095754,3395340,3944448,4178160,4194048],3844774,3839321⟩
def twentySix : Input := ⟨26,[46349514,49492172,50577408,66846960,67108608],44739238,43685209⟩

private theorem checked (w : Input) {a b f : Nat}
    (collision : 2 ∈ law (w.read true) (List.range w.count) oldSix)
    (full : (flags (w.read true) (List.range w.count) six).Perm (List.range w.count))
    (laws : Matched (w.read true) (w.read false) (List.range w.count) six 2)
    (names : ∀ qs ∈ subsets six, (flags (w.read true) (List.range w.count) qs).Perm
      (flags (w.read false) (List.range w.count) qs))
    (ha : bellman (w.read true) (List.range w.count) six 3 = a)
    (hb : bellman (w.read false) (List.range w.count) six 3 = b)
    (hf : fixed (w.read true) (List.range w.count) six 3 = f)
    (hg : fixed (w.read false) (List.range w.count) six 3 = f) :
    Meets w.pair 2 w.count a b f := by
  have ht : Full (w.read true) (List.range w.count) six :=
    full_by_flags List.nodup_range full
  have hn := names_by_flags List.nodup_range names
  have hu : Full (w.read false) (List.range w.count) six :=
    fun x hx => (hn six (.refl _) x hx).mp (ht x hx)
  change Witness (w.read true) (w.read false) (List.range w.count) oldSix 5 2 w.count a b f
  exact ⟨by decide,List.nodup_range,rfl,List.length_range,w.shared,collision,ht,hu,laws,hn,
    ha ▸ bellman_exact _ _ _ _,hb ▸ bellman_exact _ _ _ _,
    hf ▸ fixed_exact _ _ _ _,hg ▸ fixed_exact _ _ _ _⟩

set_option maxHeartbeats 4000000 in
theorem named22 : Meets twentyTwo.pair 2 22 4 3 3 := by
  apply checked twentyTwo
  all_goals first | apply matched_by_enumeration; decide +kernel | decide +kernel

/-- All orders. Rates in the adaptive columns are 4/22 and 3/22. -/
theorem named_hierarchy (d : Nat) :
    Meets (twentyTwo.pair.stage d) (d+2) (2^d*22) (2^d*4) (2^d*3) (2^d*3) := by
  rw [Nat.add_comm d 2]
  exact iterate named22 d

set_option maxHeartbeats 4000000 in
theorem named18 : Meets eighteen.pair 2 18 4 4 4 := by
  apply checked eighteen
  all_goals first | apply matched_by_enumeration; decide +kernel | decide +kernel

set_option maxHeartbeats 4000000 in
theorem named26 : Meets twentySix.pair 2 26 4 4 2 := by
  apply checked twentySix
  all_goals first | apply matched_by_enumeration; decide +kernel | decide +kernel

def openings (w : Input) (s : Bool) : List Nat :=
  (List.range 6).map (forced (w.read s) (List.range w.count) six 2)

theorem opening_values :
    openings eighteen true = [4,4,4,4,4,4] ∧ openings eighteen false = [4,4,4,4,4,3] ∧
    openings twentyTwo true = [3,3,3,3,3,4] ∧ openings twentyTwo false = [3,3,3,3,3,3] ∧
    openings twentySix true = [3,4,2,3,2,3] ∧ openings twentySix false = [4,3,2,3,2,3] := by
  decide +kernel

end ProbeFork.Rows
