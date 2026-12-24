import GreatestGap
import CoverInput

/-!
Global consequences of the finite bounds. Write q=k+1 and G_q=g/n.
The all-length reciprocal rate and the sharp dyadic estimates are
unconditional. The leading constant at every length assumes the
external efficient covering statement from CoverInput.
-/

namespace ProbeFork.Robust

variable {k n g r d : Nat}

theorem Greatest.lower_scaled (best : Greatest k 1 0 n g) (hk : 2 ≤ k)
    (hr : r ≤ k+1) : 4*r*n ≤ r*(k+1)*(n-g) + 12*n := by
  have upper := best.lower_loss hk
  apply Nat.le_of_mul_le_mul_left _ (show 0 < k+1+3 by omega)
  calc
    _ = (r*(k+1))*(4*n) + r*(12*n) := by grind
    _ ≤ r*(k+1)*((k+1+3)*(n-g)) + (k+1+3)*(12*n) :=
      Nat.add_le_add (Nat.mul_le_mul_left _ upper) (Nat.mul_le_mul_right _ (by omega))
    _ = _ := by grind

/-- For every q≥2^26, 4/(q+3) ≤ 1−G_q ≤ 10/q. -/
theorem Greatest.reciprocal (best : Greatest k 1 0 n g) (hl : 2^26 ≤ k+1) :
    4*n ≤ (k+1+3)*(n-g) ∧ (k+1)*(n-g) ≤ 10*n := by
  obtain ⟨m,s,sep,pos,h⟩ := all_length_separation k hl
  exact ⟨best.lower_loss (by omega),best.loss (sep.realized pos) h⟩

/-- For q=2^d, d≥26, the upper estimate for q·(1−G_q) improves to
    4+1/d. Its lower estimate here is 4−12/d. -/
theorem Greatest.dyadic (best : Greatest k 1 0 n g) (hd : 26 ≤ d) (hq : k+1 = 2^d) :
    4*d*n ≤ d*(k+1)*(n-g) + 12*n ∧ d*(k+1)*(n-g) ≤ (4*d+1)*n := by
  obtain ⟨m,s,sep,pos,h⟩ := scaled_separation k d hd (Nat.le_of_eq hq.symm)
  have le : d < 2^d := Nat.lt_pow_self (by decide)
  rw [← hq] at h
  exact ⟨best.lower_scaled (by omega) (by omega),best.loss (sep.realized pos) h⟩

/-- A finite implication from an efficient cover at this length. -/
theorem Greatest.from_cover (best : Greatest k 1 0 n g) (hr : 0 < r)
    (hd : 32 ≤ (k+1).log2) (hp : r ≤ (k+1).log2) (cover : NearCover k r) :
    r*(k+1)*(n-g) ≤ (4*r+8)*n := by
  obtain ⟨m,s,sep,pos,h⟩ := conditional_separation cover hr hd hp
  exact best.loss (sep.realized pos) h

/-- The hypothesis EfficientCovering is not proved here. Given it, every
    positive integer precision r eventually gives |q·(1−G_q)−4| ≤ 1/r.
    Both inequalities are multiplied through by r·n. -/
theorem leading_constant (covers : EfficientCovering) (r : Nat) (hr : 0 < r) :
    ∃ k₀, ∀ k, k₀ ≤ k →
      (∃ n g, Greatest k 1 0 n g) ∧
      ∀ n g, Greatest k 1 0 n g →
        4*r*n ≤ r*(k+1)*(n-g) + n ∧ r*(k+1)*(n-g) ≤ (4*r+1)*n := by
  have pos : 0 < 12*r := by omega
  obtain ⟨K,cover⟩ := covers (12*r) pos
  refine ⟨max K (2^(32+12*r)),?_⟩
  intro k hk
  have hb : 2^(32+12*r) ≤ k := Nat.le_trans (Nat.le_max_right _ _) hk
  have hd : 32+12*r ≤ (k+1).log2 :=
    (Nat.le_log2 (Nat.succ_ne_zero k)).mpr (by omega)
  have big : 32+12*r < 2^(32+12*r) := Nat.lt_pow_self (by decide)
  refine ⟨greatest_clean k (by omega),?_⟩
  intro n g best
  have a := best.lower_scaled (r := 12*r) (by omega) (by omega)
  have b := best.from_cover pos (by omega) (by omega)
    (cover k (Nat.le_trans (Nat.le_max_left _ _) hk))
  have scale : 12*r*(k+1)*(n-g) = 12*(r*(k+1)*(n-g)) := by grind
  rw [scale,show 4*(12*r)*n = 12*(4*r*n) by grind] at a
  rw [scale,show (4*(12*r)+8)*n = 12*(4*r*n)+8*n by grind] at b
  rw [Nat.add_mul,Nat.one_mul]
  omega

end ProbeFork.Robust
