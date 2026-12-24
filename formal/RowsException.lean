import RowsSeed
import RowsDefect
import RowsSharp

/-!
A witness at the exact two-purchase threshold. Only the profile on
{0,1,5} differs, yet the fixed isolating sets of every named row agree
on every subset. The labeled pair on {0,5} also differs.
-/

namespace ProbeFork.Rows.Defect

def exceptional : Input := ⟨16,[194,49664,62412,3888,65280],43690,43605⟩
def firstTwo : List Nat := [0,1]

private theorem measured (p : Input)
    (collision : 2 ∈ law (p.read true) (List.range p.count) oldSix)
    (full : (flags (p.read true) (List.range p.count) six).Perm (List.range p.count))
    (names : ∀ qs ∈ subsets six, (flags (p.read true) (List.range p.count) qs).Perm
      (flags (p.read false) (List.range p.count) qs))
    (profiles : ∀ qs ∈ subsets six,
      ((law (p.read true) (List.range p.count) qs).Perm (law (p.read false) (List.range p.count) qs)
        ↔ qs ≠ 5 :: firstTwo) ∧ (qs.length ≤ 1 →
        law (p.read true) (List.range p.count) qs = law (p.read false) (List.range p.count) qs))
    (va : bellman (p.read true) (List.range p.count) six 2 = 1)
    (vb : bellman (p.read false) (List.range p.count) six 2 = 2)
    (fa : fixed (p.read true) (List.range p.count) six 2 = 1)
    (fb : fixed (p.read false) (List.range p.count) six 2 = 1) :
    Holds p.pair firstTwo 1 p.count 1 2 1 := by
  have ft := full_by_flags List.nodup_range full
  have hn := names_by_flags List.nodup_range names
  have fu : Full (p.read false) (List.range p.count) six :=
    fun x hx => (hn six (.refl _) x hx).mp (ft x hx)
  change PartialMatch (p.read true) (p.read false) (List.range p.count)
    oldSix 5 firstTwo 1 p.count 1 2 1
  refine ⟨by decide,List.nodup_range,rfl,List.length_range,p.shared,collision,ft,fu,hn,
    mem_subsets.mp (by decide),rfl,fun _ h => profiles _ (mem_subsets.mpr h),?_,?_,?_,?_⟩
  · exact (congrArg (Optimum (p.read true) (List.range p.count) six 2) va).mp
      (bellman_exact _ _ _ _)
  · exact (congrArg (Optimum (p.read false) (List.range p.count) six 2) vb).mp
      (bellman_exact _ _ _ _)
  · exact (congrArg (FixedOptimum (p.read true) (List.range p.count) six 2) fa).mp
      (fixed_exact _ _ _ _)
  · exact (congrArg (FixedOptimum (p.read false) (List.range p.count) six 2) fb).mp
      (fixed_exact _ _ _ _)

set_option maxHeartbeats 4000000 in
theorem exact_pair : Holds exceptional.pair firstTwo 1 16 1 2 1 := by
  apply measured exceptional
  all_goals decide +kernel

theorem pair_profiles :
    Two.Pairs (exceptional.read true) (exceptional.read false) (List.range 16) oldSix 5 :=
  ⟨by decide +kernel,by decide +kernel⟩

theorem exceptional_split :
    (profile (exceptional.read true) (List.range 16) [5,0,1]).Perm [1,1,2,2,4,6] ∧
    (profile (exceptional.read false) (List.range 16) [5,0,1]).Perm [1,1,2,2,5,5] ∧
    (∀ qs ∈ batches six 2, law (exceptional.read true) (List.range 16) qs =
      law (exceptional.read false) (List.range 16) qs ↔ qs ≠ [5,0]) := by
  decide +kernel

theorem exceptional_openings :
    (List.range 6).map (forced (exceptional.read true) (List.range 16) six 1) =
      [1,1,1,1,0,1] ∧
    (List.range 6).map (forced (exceptional.read false) (List.range 16) six 1) =
      [1,1,1,1,0,2] := by
  decide +kernel

theorem exceptional_prices :
    ∀ x ∈ [1,9],
      Price (exceptional.read true) (List.range 16) six 2 x true (some 0) ∧
      Price (exceptional.read false) (List.range 16) six 2 x true (some 1) := by
  have h : ∀ x ∈ [1,9],
      checkPrice (exceptional.read true) (List.range 16) six 2 x true (some 0) = true ∧
      checkPrice (exceptional.read false) (List.range 16) six 2 x true (some 1) = true := by
    decide +kernel
  exact fun x hx => ⟨checkPrice_sound (h x hx).1,checkPrice_sound (h x hx).2⟩

/-- At every order k = d+1 there is just one unmatched profile, of
order k+2. All affordable profiles therefore match. The fixed success
rate is 1/16 in both arms and the adaptive rates are 1/16 and 2/16. -/
theorem single_exception (d : Nat) :
    Holds (exceptional.pair.stage d) (missing exceptional.pair firstTwo d)
      (d+1) (2^d*16) (2^d*1) (2^d*2) (2^d*1) := by
  rw [Nat.add_comm d 1]
  exact lift_all exact_pair d

end ProbeFork.Rows.Defect
