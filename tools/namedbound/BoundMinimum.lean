import RowsFlags
import RowsBound

/-!
A factor of two at the minimum width k+4. The seed has 30 rows.
The named parity lift doubles every count and adds one purchase.
-/

namespace ProbeFork.NamedBound.Minimum

open Rows

def old : List Nat := [0, 1, 2, 3, 4]
def menu := 5 :: old
def population := List.range 30

/-- Column masks, with the bit for row zero at the low end. -/
def table (last : Nat) : Table Nat Nat := fun q r =>
  (if q = 5 then last else
    ([638186392, 946740766, 1066377184, 1072700416, 1073733632][q]?).getD 0).testBit r

def left := table 357390677
def right := table 725796557
def seed : Pair := ⟨Nat, Nat, inferInstance, left, right, population, old, 5⟩

private theorem same : Shared left right old := by
  intro q hq
  have ne : q ≠ 5 := fun he => (by decide : 5 ∉ old) (he ▸ hq)
  funext x
  simp [left, right, table, ne]

private theorem from_counts (full : Full left population menu)
    (names : Named left right population menu)
    (matching : Matched left right population menu 2)
    (a : bellman left population menu 3 = 2) (b : bellman right population menu 3 = 1)
    (u : fixed left population menu 3 = 1) (v : fixed right population menu 3 = 1) :
    Rows.Meets seed 2 30 2 1 1 := by
  have other : Full right population menu :=
    fun x hx => (names menu (.refl _) x hx).mp (full x hx)
  change Witness left right population old 5 2 30 2 1 1
  exact ⟨by decide, List.nodup_range, rfl, List.length_range, same,
    by decide +kernel, full, other, matching, names,
    (congrArg (Optimum left population menu 3) a).mp (bellman_exact _ _ _ _),
    (congrArg (Optimum right population menu 3) b).mp (bellman_exact _ _ _ _),
    (congrArg (FixedOptimum left population menu 3) u).mp (fixed_exact _ _ _ _),
    (congrArg (FixedOptimum right population menu 3) v).mp (fixed_exact _ _ _ _)⟩

set_option maxHeartbeats 6000000 in
theorem thirty : Rows.Meets seed 2 30 2 1 1 := by
  apply from_counts
  · exact full_by_flags List.nodup_range (by decide +kernel)
  · exact names_by_flags List.nodup_range (by decide +kernel)
  · apply matched_by_enumeration
    decide +kernel
  all_goals decide +kernel

/-- Column order 0 through 5. Two purchases remain after the forced opening. -/
theorem openings :
    (List.range 6).map (forced left population menu 2) = [1,1,1,2,1,2] ∧
    (List.range 6).map (forced right population menu 2) = [1,1,1,1,1,1] := by
  decide +kernel

theorem all_orders (d : Nat) :
    Rows.Meets (seed.stage d) (d+2) (2^d*30) (2*2^d) (2^d) (2^d) := by
  simpa only [Nat.add_comm 2 d, Nat.mul_comm (2^d) 2, Nat.mul_one] using Rows.iterate thirty d

/-- No one-column pair meeting the named and labeled conditions and
exhibiting a value gap can use fewer tests or fewer purchases. -/
theorem minimum_width {Q R : Type} [DecidableEq Q] {T U : Table Q R}
    {rs : List R} {e : Q} {qs : List Q} {b d : Nat}
    (nd : rs.Nodup) (probes : (e :: qs).Nodup)
    (hs : Shared T U qs) (ft : Full T rs (e :: qs)) (fu : Full U rs (e :: qs))
    (hn : Named T U rs (e :: qs)) (hc : ∀ j ≤ d+2, SameCounts T U rs rs (e :: qs) j)
    (gap : bellman T rs (e :: qs) b ≠ bellman U rs (e :: qs) b) :
    let p := seed.stage d
    (p.special :: p.old).length ≤ (e :: qs).length ∧ d+2+1 ≤ b := by
  letI := (seed.stage d).eqQuery
  have bound := named_threshold nd probes hs ft fu hn hc (b := b) (fun eq => gap eq.1)
  dsimp only
  rw [(all_orders d).width]
  exact bound

end ProbeFork.NamedBound.Minimum
