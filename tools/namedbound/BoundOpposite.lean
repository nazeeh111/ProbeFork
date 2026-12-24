import RowsFlags

/-!
A finite pair with different adaptive values and different unique optimal
first purchases. The replacement has index 6, after the six shared tests.
No minimality or generalization in the matching order is asserted here.
-/

namespace ProbeFork.NamedBound.Opposite

open Rows

def old : List Nat := [0,1,2,3,4,5]
def menu := 6 :: old
def population := List.range 38

def table (last : Nat) : Table Nat Nat := fun q r =>
  (if q = 6 then last else
    ([168435331992,273906925566,154721139936,274745671424,
      240520249344,274875809792][q]?).getD 0).testBit r

def left := table 97263135316
def right := table 178833218220

/-- Values in printed order. The forced purchase leaves two more tests. -/
def roots (T : Table Nat Nat) : List Nat := (List.range 7).map (forced T population menu 2)

def Winner (T : Table Nat Nat) (top index : Nat) : Prop :=
  Optimum T population menu 3 top ∧
    ∀ q ∈ menu, forced T population menu 2 q = top ↔ q = index

def Confirmed : Prop :=
  population.Nodup ∧ menu.Nodup ∧ Shared left right old ∧
  2 ∈ law left population old ∧
  Full left population menu ∧ Full right population menu ∧
  Named left right population menu ∧ Matched left right population menu 2 ∧
  roots left = [2,2,2,2,3,2,2] ∧ roots right = [2,2,2,2,3,2,4] ∧
  Winner left 3 4 ∧ Winner right 4 6 ∧
  FixedOptimum left population menu 3 1 ∧ FixedOptimum right population menu 3 1

private theorem from_roots {T : Table Nat Nat} {scores : List Nat} {top index : Nat}
    (vec : roots T = scores) (best : index ∈ menu)
    (valid : ∀ i ∈ menu, scores[i]?.getD 0 ≤ top ∧ (scores[i]?.getD 0 = top ↔ i = index)) :
    Winner T top index := by
  have data (i : Nat) (hi : i ∈ menu) :
      forced T population menu 2 i ≤ top ∧ (forced T population menu 2 i = top ↔ i = index) := by
    have lt : i < 7 := (by decide : ∀ j ∈ menu, j < 7) i hi
    have info := valid i hi
    rw [← vec, roots, List.getElem?_map, List.getElem?_range lt] at info
    exact info
  have val : bellman T population menu 3 = top := by
    apply Nat.le_antisymm
    · rw [bellman_succ T population menu 2]
      rcases best_cases (singleton population) (forced T population menu 2) menu with stop |
        ⟨q,hq,eq⟩
      · rw [stop]; exact Nat.zero_le _
      · rw [eq]; exact (data q hq).1
    · have low := forced_upper T population 2 best
      rwa [(data index best).2.mpr rfl] at low
  exact ⟨(congrArg (Optimum T population menu 3) val).mp (bellman_exact _ _ _ _),
    fun q hq => (data q hq).2⟩

private theorem from_checks (collision : 2 ∈ law left population old)
    (full : (flags left population menu).Perm population)
    (same : ∀ qs ∈ subsets menu,
      (flags left population qs).Perm (flags right population qs))
    (matching : Matched left right population menu 2)
    (l : roots left = [2,2,2,2,3,2,2]) (r : roots right = [2,2,2,2,3,2,4])
    (f : fixed left population menu 3 = 1) (g : fixed right population menu 3 = 1) :
    Confirmed := by
  have shared : Shared left right old := by
    intro q hq
    have ne : q ≠ 6 := fun he => (by decide : 6 ∉ old) (he ▸ hq)
    funext x
    simp [left,right,table,ne]
  have names := names_by_flags List.nodup_range same
  have ft := full_by_flags List.nodup_range full
  have fu : Full right population menu :=
    fun x hx => (names menu (.refl _) x hx).mp (ft x hx)
  exact ⟨List.nodup_range, by decide, shared, collision, ft, fu, names, matching, l, r,
    from_roots l (by decide) (by decide +kernel), from_roots r (by decide) (by decide +kernel),
    (congrArg (FixedOptimum left population menu 3) f).mp (fixed_exact _ _ _ _),
    (congrArg (FixedOptimum right population menu 3) g).mp (fixed_exact _ _ _ _)⟩

set_option maxHeartbeats 12000000 in
theorem thirty_eight : Confirmed := by
  apply from_checks
  all_goals first | apply matched_by_enumeration; decide +kernel | decide +kernel

end ProbeFork.NamedBound.Opposite
