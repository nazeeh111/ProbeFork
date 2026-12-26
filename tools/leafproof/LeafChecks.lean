import LeafPlanning
import LeafProbes

open ProbeFork ProbeFork.Leaf

-- The rule 3,1,-2 has numerator 3-2*n and works at every cap.
example (M : Int) (h : 1 ≤ M) : Rule.Correct ⟨3,1,-2⟩ M :=
  (unbounded _).mpr (by decide) M h

-- A rising slope gives a finite cap, inclusive at a nonpositive tie.
example : Rule.limit ⟨4,2,-3⟩ = some 2 := by decide
example : Rule.logit ⟨4,2,-3⟩ 4 2 = 0 := by decide
example : Rule.logit ⟨4,2,-3⟩ 6 4 = 2 := by decide

-- A falling slope gives a finite cap, with zero rejected at the next cap.
example : Rule.limit ⟨5,1,-3⟩ = some 2 := by decide
example : Rule.logit ⟨5,1,-3⟩ 3 2 = 0 := by decide

#print axioms ProbeFork.Leaf.four_exact
#print axioms ProbeFork.Leaf.sufficient_iff
#print axioms ProbeFork.Leaf.limit_exact
#print axioms ProbeFork.Leaf.unbounded
#print axioms ProbeFork.Leaf.cell_bounds
#print axioms ProbeFork.Leaf.one_name
#print axioms ProbeFork.Leaf.classify
#print axioms ProbeFork.Leaf.same_scores
#print axioms ProbeFork.Leaf.transfer
