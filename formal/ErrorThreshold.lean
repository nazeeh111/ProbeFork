import ErrorFamily
import ErrorNarrow
import ToleranceExamples

/-!
A positive gap at every order k≥3, at exactly k+2 tests. Together with
narrow_equal this gives the sharp width for a one-error difference.
-/

namespace ProbeFork.Robust

open Mask

/-- A pair on k+2 measurements with one changed bit, every noiseless
    matching condition, and no right-hand certificate on any record. -/
def Separation (k n s : Nat) : Prop :=
  ∃ (f j : Fin (k+2)) (rs : List (Fin (k+2))) (M : Masks (Fin (k+2))),
    Coordinates (f::j::rs) ∧ rs.length = k ∧ Witness rs M f j n s 0 ∧ NoRecord rs M f j

theorem separation_family (k d h : Nat) (len : 1 ≤ k) (room : 2^d ≤ k+1)
    (space : d*(2*h+1)+d ≤ k) :
    ∃ N s, Separation k (2^k + 2*2^(k-d)) s ∧ Formula k d h N s := by
  obtain ⟨f,j,rs,M,N,s,c,e,v,r,t⟩ := family_exists k d h len room space
  exact ⟨N,s,⟨f,j,rs,M,c,e,v,r⟩,t⟩

theorem one_error_width (k : Nat) (hk : 3 ≤ k) :
    ∃ n s, Separation k n s ∧ 0 < n ∧ 0 < s ∧ n ≤ 8*s := by
  by_cases h : k = 3
  · subst k
    exact ⟨12,2,⟨3,4,Examples.rs4,_,Examples.coords4,rfl,Examples.four.1,Examples.four.2⟩,
      by decide,by decide,by decide⟩
  obtain ⟨N,s,sep,eq⟩ := separation_family k 2 0 (by omega) (by omega) (by omega)
  have hp : 2^k = 4 * 2^(k-2) := by
    rw [show 4 = 2^2 by decide,← Nat.pow_add,show 2+(k-2) = k by omega]
  have pos : 0 < 2^k := Nat.pow_pos (by decide)
  simp only [Formula,binomial] at eq
  exact ⟨_,_,sep,by omega,by omega,by omega⟩

end ProbeFork.Robust
