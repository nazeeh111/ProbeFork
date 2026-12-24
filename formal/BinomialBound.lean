import LabelChoice

/-!
An elementary square bound for the fraction of a majority block lying
on its outside boundary. All expressions have integer denominators
cleared. No asymptotic estimate or library for real analysis is used.
-/

namespace ProbeFork.Robust

theorem binomial_step (n k : Nat) :
    (k+1)*binomial (n+1) (k+1) = (n+1)*binomial n k := by
  induction n generalizing k with
  | zero => cases k <;> rfl
  | succ n ih =>
    cases k with
    | zero => rw [binomial_one,binomial_zero,Nat.one_mul,Nat.mul_one]
    | succ k =>
      change (k+2)*binomial (n+2) (k+2) = (n+2)*binomial (n+1) (k+1)
      calc
        _ = (k+2)*binomial (n+1) (k+2) +
            (k+1)*binomial (n+1) (k+1) + binomial (n+1) (k+1) := by
              rw [binomial]; grind
        _ = (n+1)*binomial n (k+1) + (n+1)*binomial n k + binomial (n+1) (k+1) := by
              rw [ih (k+1),ih k]
        _ = _ := by
              rw [← Nat.mul_add,show binomial n (k+1) + binomial n k =
                binomial (n+1) (k+1) from rfl]
              grind

def middle (h : Nat) := binomial (2*h+1) (h+1)
def halfBlock (h : Nat) := 2^(2*h)

theorem middle_step (h : Nat) : (h+2) * middle (h+1) = (2*h+3)*2*middle h := by
  have one := binomial_step (2*h+1) h
  have two : binomial (2*h+1+1) (h+1) = 2 * binomial (2*h+1) h := by
    have he : (h+1) * binomial (2*h+1+1) (h+1) =
        (h+1) * (2*binomial (2*h+1) h) := by rw [one]; grind
    exact Nat.eq_of_mul_eq_mul_left (Nat.succ_pos _) he
  have same := two
  rw [binomial] at same
  have eq : binomial (2*h+1+1) (h+1) = 2 * middle h := by
    unfold middle
    omega
  unfold middle
  rw [show 2*(h+1) = 2*h+1+1 by omega,binomial_step,eq]
  unfold middle
  rw [Nat.mul_assoc]

theorem middle_bound (h : Nat) : (h+2) * middle h ^ 2 ≤ 2 * halfBlock h ^ 2 := by
  induction h with
  | zero => decide
  | succ h ih =>
    have ha : (2*h+3)^2*(h+3) ≤ 4*(h+2)^3 := by
      have he : (2*h+3)^2*(h+3) + 3*h + 5 = 4*(h+2)^3 := by grind
      omega
    have hb : halfBlock (h+1) = 4 * halfBlock h := by
      unfold halfBlock
      rw [show 2*(h+1) = 2+2*h by omega,Nat.pow_add]
    apply Nat.le_of_mul_le_mul_left _ (show 0 < (h+2)^2 from Nat.pow_pos (by omega))
    calc
      _ = (h+3) * ((h+2)*middle (h+1))^2 := by grind
      _ = ((2*h+3)^2*(h+3)) * (4 * middle h ^ 2) := by rw [middle_step]; grind
      _ ≤ (4*(h+2)^3) * (4 * middle h ^ 2) := Nat.mul_le_mul_right _ ha
      _ = (16*(h+2)^2)*((h+2) * middle h ^ 2) := by grind
      _ ≤ (16*(h+2)^2)*(2 * halfBlock h ^ 2) := Nat.mul_le_mul_left _ ih
      _ = _ := by rw [hb]; grind

theorem middle_small {u h : Nat} (hsize : 2*u^2 ≤ h+2) : u * middle h ≤ halfBlock h := by
  apply (Nat.pow_le_pow_iff_left (n := 2) (by decide)).mp
  apply Nat.le_of_mul_le_mul_left _ (show 0 < 2 by decide)
  rw [show 2*(u*middle h)^2 = 2*u^2*middle h^2 by grind]
  exact Nat.le_trans (Nat.mul_le_mul_right _ hsize) (middle_bound h)

end ProbeFork.Robust
