import DeadlineBound
import RowsFlags

/-!
Three checks distinguish the assumptions and the strength of the bound.
The first twelve-row pair is a parity lift of the six-row named example
from formal/RowsRaw.lean. The second exchanges four readings of one test.
-/

namespace ProbeFork.Deadline.Controls

open Rows

def old : List Nat := [0,1,2,3]
def menu := 4 :: old
def rows := List.range 12

def table (last : Nat) : Table Nat Nat := fun q r =>
  (if q = 4 then last else ([3,63,3072,2730][q]?).getD 0).testBit r

def a := table 2458
def b := table 2469

set_option maxHeartbeats 2000000 in
/-- All single-test labeled laws agree, every fixed diagnosis agrees
and both full menus separate all rows. Without the second-order match, the gap
at three purchases is exactly one sixth. -/
theorem missing_counts :
    rows.Nodup ∧ menu.Nodup ∧ Shared a b old ∧
    Full a rows menu ∧ Full b rows menu ∧ Named a b rows menu ∧
    (∀ q ∈ menu, law a rows [q] = law b rows [q]) ∧
    ¬ SameCounts a b rows rows menu 2 ∧
    bellman a rows menu 3 = 6 ∧ bellman b rows menu 3 = 4 ∧
    6 * (bellman a rows menu 3 - bellman b rows menu 3) = rows.length := by
  have shared : Shared a b old := by
    intro q hq
    have ne : q ≠ 4 := fun he => (by decide : 4 ∉ old) (he ▸ hq)
    funext r
    simp [a,b,table,ne]
  have names : Named a b rows menu := names_by_flags List.nodup_range (by decide +kernel)
  have left : Full a rows menu := full_by_flags List.nodup_range (by decide +kernel)
  have right : Full b rows menu :=
    fun x hx => (names menu (.refl _) x hx).mp (left x hx)
  have different : ¬ SameCounts a b rows rows menu 2 := by
    intro h
    have eq := h [(4,false),(3,false)] ⟨by decide,by decide,trivial⟩ rfl
    have ne : (alive a rows [(4,false),(3,false)]).length ≠
        (alive b rows [(4,false),(3,false)]).length := by decide +kernel
    exact ne eq
  have x : bellman a rows menu 3 = 6 := by decide +kernel
  have y : bellman b rows menu 3 = 4 := by decide +kernel
  exact ⟨List.nodup_range, by decide, shared, left, right, names, by decide +kernel,
    different, x, y, by rw [x,y]; rfl⟩

def exchanged (last : Nat) : Table Nat Nat := fun q r =>
  (if q = 4 then last else ([2730,3244,3888,4032][q]?).getD 0).testBit r

private theorem up_to_two {T U : Table Nat Nat}
    (laws : ∀ q ∈ menu, ∀ i : Bool,
      (keep T rows q i).length = (keep U rows q i).length ∧
      ∀ r ∈ menu, ∀ j : Bool,
        (keep T (keep T rows q i) r j).length = (keep U (keep U rows q i) r j).length) :
    ∀ n ≤ 2, SameCounts T U rows rows menu n := by
  intro n le path ok len
  cases path with
  | nil => rfl
  | cons first rest =>
    obtain ⟨q,i⟩ := first
    have firstLaw := laws q ok.1 i
    cases rest with
    | nil => exact firstLaw.1
    | cons second tail =>
      obtain ⟨r,j⟩ := second
      have empty : tail = [] := List.eq_nil_of_length_eq_zero (by
        simp only [List.length_cons] at len
        omega)
      subst tail
      exact firstLaw.2 r (List.mem_of_mem_erase ok.2.1) j

set_option maxHeartbeats 2000000 in
/-- With every labeled count through order two, dropping agreement on
the isolated rows again permits exactly one sixth. On tests 4 and 0,
row zero is isolated only in the first arm. -/
theorem missing_names :
    rows.Nodup ∧ menu.Nodup ∧ Shared (exchanged 9) (exchanged 6) old ∧
    Full (exchanged 9) rows menu ∧ Full (exchanged 6) rows menu ∧
    (∀ n ≤ 2, SameCounts (exchanged 9) (exchanged 6) rows rows menu n) ∧
    ¬ Named (exchanged 9) (exchanged 6) rows menu ∧
    ¬ (law (exchanged 9) rows [4,0,1]).Perm (law (exchanged 6) rows [4,0,1]) ∧
    bellman (exchanged 9) rows menu 3 = 6 ∧ bellman (exchanged 6) rows menu 3 = 4 ∧
    6 * (bellman (exchanged 9) rows menu 3 - bellman (exchanged 6) rows menu 3) =
      rows.length := by
  have shared : Shared (exchanged 9) (exchanged 6) old := by
    intro q hq
    have ne : q ≠ 4 := fun he => (by decide : 4 ∉ old) (he ▸ hq)
    funext r
    simp [exchanged,ne]
  have changed : ¬ Named (exchanged 9) (exchanged 6) rows menu := by
    intro names
    have hit : 0 ∈ flags (exchanged 9) rows [4,0] := by decide +kernel
    have miss : 0 ∉ flags (exchanged 6) rows [4,0] := by decide +kernel
    obtain ⟨hx,iso⟩ := (flags_mem List.nodup_range).mp hit
    exact miss ((flags_mem List.nodup_range).mpr ⟨hx,(names [4,0] (by decide) 0 hx).mp iso⟩)
  have x : bellman (exchanged 9) rows menu 3 = 6 := by decide +kernel
  have y : bellman (exchanged 6) rows menu 3 = 4 := by decide +kernel
  exact ⟨List.nodup_range, by decide, shared, full_by_flags List.nodup_range (by decide +kernel),
    full_by_flags List.nodup_range (by decide +kernel), up_to_two (by decide +kernel),
    changed, by decide +kernel, x, y, by rw [x,y]; rfl⟩

/-- Arithmetically the strict inequalities alone allow K=8, N=32,
g=5. The binary correction rules it out. This is a numerical test of
the formulas, with no claim of a table realizing those three numbers. -/
theorem digit_test :
    8 + 4*5 < 32 ∧ 3*5 < 2*8 ∧ 6*5 < 32 ∧ ones (8-5) = 2 ∧
    ¬ (3*5 + ones (8-5) ≤ 2*8) := by
  decide +kernel

end ProbeFork.Deadline.Controls
