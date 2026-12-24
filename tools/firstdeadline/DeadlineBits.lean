import Init

/-!
Count the ones in a binary representation. Each offshoot of a full tree
contains a power of two prefixes. The number of offshoots is at least
the number of ones in their combined size.
-/

namespace ProbeFork.Deadline

def ones (n : Nat) : Nat :=
  if n = 0 then 0 else n % 2 + ones (n / 2)
termination_by n
decreasing_by omega

@[simp] theorem ones_zero : ones 0 = 0 := by
  rw [ones, ite_eq_left rfl]

theorem ones_step (n : Nat) : ones n = n % 2 + ones (n / 2) := by
  by_cases zero : n = 0
  · subst n; simp
  · rw [ones, ite_eq_right zero]

theorem ones_power (k : Nat) : ones (2^k) = 1 := by
  induction k with
  | zero => decide +kernel
  | succ k ih =>
    rw [Nat.pow_succ, ones_step, show 2^k * 2 / 2 = 2^k by omega, ih]
    omega

theorem ones_pos {n : Nat} (h : 0 < n) : 0 < ones n := by
  induction n using Nat.strongRecOn with
  | ind n ih =>
    rw [ones_step]
    by_cases small : n = 1
    · omega
    have := ih (n/2) (by omega) (by omega)
    omega

theorem ones_succ (n : Nat) : ones (n+1) ≤ ones n + 1 := by
  induction n using Nat.strongRecOn with
  | ind n ih =>
    by_cases zero : n = 0
    · subst n; decide +kernel
    have carry := ih (n/2) (by omega)
    rw [ones_step (n+1), ones_step n]
    by_cases even : n % 2 = 0
    · rw [show (n+1)/2 = n/2 by omega]
      omega
    · rw [show (n+1)/2 = n/2+1 by omega]
      omega

theorem ones_le (n : Nat) : ones n ≤ n := by
  induction n with
  | zero => simp
  | succ n ih => exact Nat.le_trans (ones_succ n) (Nat.succ_le_succ ih)

theorem ones_add (n m : Nat) : ones (n+m) ≤ ones n + ones m := by
  induction n using Nat.strongRecOn generalizing m with
  | ind n ih =>
    by_cases zero : n = 0
    · subst n; simp
    have half := ih (n/2) (by omega) (m/2)
    rw [ones_step (n+m), ones_step n, ones_step m]
    by_cases low : n % 2 + m % 2 < 2
    · rw [show (n+m)/2 = n/2 + m/2 by omega]
      omega
    · rw [show (n+m)/2 = n/2 + m/2 + 1 by omega]
      have := ones_succ (n/2 + m/2)
      omega

end ProbeFork.Deadline
