import ErrorLimit
import ErrorWeights

/-!
Check the one-error theorems from an importing module. All probabilities
are represented by counts or weights. The final precision statement
takes a covering theorem as an explicit hypothesis.
-/

open ProbeFork ProbeFork.Robust ProbeFork.Robust.Mask

example (k : Nat) (hk : 3 ≤ k) :
    ∃ n g, Greatest k 1 0 n g ∧ 0 < n ∧ (k+1+3)*g ≤ k*n := by
  obtain ⟨n,g,h⟩ := greatest_clean k hk
  exact ⟨n,g,h,h.1.row_count.1,h.1.bound (by omega)⟩

example (k n g : Nat) (hk : 3 ≤ k) (h : Greatest k 1 0 n g)
    (e d : Nat) (he : e ≤ d) (hd : 0 < d) :
    Greatest k ((k+2)*(d-e)) e n (((k+2)*d-(k+1)*e)*g) :=
  (h.attenuation (by omega) e d he hd).2.2

-- With a 10% chance of error, no error has weight 45 and each flip
-- has weight one. Arm A of the stronger four-bit pair earns 92/600.
example : Maximum (3::4::Examples.rs4) 4
    (weighted (3::4::Examples.rs4)
      (arm Examples.rs4 (Examples.masks Examples.rs4 129 9) 3 4 false) 45 1) 92 :=
  Examples.four.1.2.1.weights 45 1

example : Realized 4 1 0 22 4 := by
  obtain ⟨⟨rows,hn,a⟩,left,right⟩ := Examples.five
  let M := Examples.masks Examples.rs5 6160 22
  let u : Setting := ⟨Fin 6,inferInstance,4::5::Examples.rs5,5,
    arm Examples.rs5 M 4 5 false,arm Examples.rs5 M 4 5 true⟩
  have v : u.Valid 4 22 :=
    ⟨Examples.coords5,rfl,by decide,_,rows,_,_,hn,a.left,a.right,a.same,
      a.shared,a.oldLeft,a.oldRight⟩
  exact ⟨u,5,1,v,⟨left.weights 1 0,right.weights 1 0⟩,rfl⟩

-- This scale does not require enumerating the words.
theorem example_thirty_two : Separation 31 2281701376 1812201472 := by
  obtain ⟨N,s,w,eq⟩ := separation_family 31 5 2 (by decide) (by decide) (by decide)
  have he : 16*N = 66*67108864 ∧ 32*s = 31*(2147483648-N) := eq
  have hs : s = 1812201472 := by omega
  rw [hs] at w
  exact w

example (k n g : Nat) (large : 2^26 ≤ k+1) (h : Greatest k 1 0 n g) :
    4*n ≤ (k+1+3)*(n-g) ∧ (k+1)*(n-g) ≤ 10*n := h.reciprocal large

example (covers : EfficientCovering) (r : Nat) (hr : 0 < r) :
    ∃ k₀, ∀ k, k₀ ≤ k →
      (∃ n g, Greatest k 1 0 n g) ∧
      ∀ n g, Greatest k 1 0 n g →
        4*r*n ≤ r*(k+1)*(n-g) + n ∧ r*(k+1)*(n-g) ≤ (4*r+1)*n :=
  leading_constant covers r hr

#print axioms Issued.extend
#print axioms Face.necessary
#print axioms Face.batch
#print axioms Face.coverage
#print axioms Face.no_record
#print axioms Single.no_flag
#print axioms Single.equal_exposed
#print axioms Single.exposure_bound
#print axioms edge_bound
#print axioms Single.bound
#print axioms Panel.no_regular
#print axioms Panel.error_location
#print axioms Double.viable
#print axioms Double.equal_optima
#print axioms flag_forms
#print axioms matched_marginals
#print axioms matched_clean_bound
#print axioms attenuation
#print axioms narrow_equal
#print axioms Single.aligned
#print axioms Mask.witness
#print axioms Mask.lower
#print axioms Examples.four
#print axioms Examples.five
#print axioms Examples.five_zero
#print axioms Examples.four_family
#print axioms Examples.five_family
#print axioms enough_labels
#print axioms Covers.dominates
#print axioms majority_fringe
#print axioms Majority.intersection
#print axioms Majority.neighborhood
#print axioms explicit_family
#print axioms family_exists
#print axioms one_error_width
#print axioms example_thirty_two
#print axioms greatest_clean
#print axioms greatest_weighted
#print axioms Greatest.attenuation
#print axioms Greatest.weights
#print axioms multiplier
#print axioms middle_bound
#print axioms Greatest.reciprocal
#print axioms Greatest.dyadic
#print axioms pattern_counts
#print axioms Classes.choose
#print axioms covering_transfer
#print axioms sharp_transfer
#print axioms conditional_separation
#print axioms leading_constant
