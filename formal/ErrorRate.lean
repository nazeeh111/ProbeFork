import ErrorThreshold
import BinomialBound

/-!
Quantitative finite bounds. The choice h=2d^4 makes the relative
boundary contribution at most 1/d. It fits once d≥26. This is a
convenient sufficient threshold.
-/

namespace ProbeFork.Robust

variable {k d h N s u : Nat}

theorem Formula.boundary (f : Formula k d h N s) (small : 2*(u*d)^2 ≤ h+2) :
    u*N ≤ (u+1)*2^(k-d) := by
  have he : halfBlock h*N = (halfBlock h + d*middle h)*2^(k-d) := f.1
  have hh := middle_small small
  have hp : 0 < halfBlock h := Nat.pow_pos (by decide)
  apply Nat.le_of_mul_le_mul_left _ hp
  calc
    _ = u*(halfBlock h*N) := Nat.mul_left_comm _ _ _
    _ = (u*halfBlock h + u*d*middle h)*2^(k-d) := by rw [he]; grind
    _ ≤ (u*halfBlock h + halfBlock h)*2^(k-d) :=
      Nat.mul_le_mul_right _ (Nat.add_le_add_left hh _)
    _ = _ := by grind

private theorem uncovered {D t : Nat} (score : D*s = (D-1)*(D*t-N))
    (edge : u*N ≤ (u+1)*t) :
    u*D*(D*t+2*t-s) ≤ (4*u+1)*(D*t) := by
  have he : D*(D*t+2*t-s) ≤ 3*(D*t)+D*N := by
    rw [Nat.sub_mul,Nat.one_mul,Nat.mul_sub] at score
    rw [Nat.mul_sub,Nat.mul_add,Nat.mul_left_comm D 2]
    omega
  calc
    _ = u*(D*(D*t+2*t-s)) := Nat.mul_assoc _ _ _
    _ ≤ u*(3*(D*t)+D*N) := Nat.mul_le_mul_left _ he
    _ = 3*u*(D*t)+D*(u*N) := by grind
    _ ≤ 3*u*(D*t)+D*((u+1)*t) := Nat.add_le_add_left (Nat.mul_le_mul_left _ edge) _
    _ = _ := by grind

theorem Formula.gap (f : Formula k d h N s) (hd : d ≤ k)
    (small : 2*(u*d)^2 ≤ h+2) :
    u*2^d*(2^k+2*2^(k-d)-s) ≤ (4*u+1)*2^k := by
  have he : 2^k = 2^d * 2^(k-d) := by rw [← Nat.pow_add,Nat.add_sub_of_le hd]
  have hs := f.2
  rw [he] at hs ⊢
  exact uncovered hs (f.boundary small)

theorem fifth_growth (d : Nat) (hd : 8 ≤ d) : (d+1)^5 ≤ 2*d^5 := by
  have he := Nat.pow_le_pow_left (show 8*(d+1) ≤ 9*d by omega) 5
  rw [Nat.mul_pow,Nat.mul_pow] at he
  apply Nat.le_of_mul_le_mul_left _ (show 0 < 8^5 by decide)
  rw [← Nat.mul_assoc]
  exact Nat.le_trans he (Nat.mul_le_mul_right _ (by decide))

theorem block_space (d : Nat) (hd : 26 ≤ d) :
    d*(2*(2*(d*d)^2)+1) + d + 1 ≤ 2^d := by
  rw [show d*(2*(2*(d*d)^2)+1) + d + 1 = 4*d^5 + 2*d + 1 by grind]
  obtain ⟨m,rfl⟩ : ∃ m, d = m + 26 := ⟨d-26,by omega⟩
  induction m with
  | zero => decide
  | succ m ih =>
    rw [show m.succ+26 = (m+26)+1 by omega,Nat.pow_succ 2]
    have := fifth_growth (m+26) (by omega)
    omega

/-- For q=k+1 and 2^d ≤ q, d≥26, there is a witness with
    2^d(1−coverage) ≤ 4+1/d. On powers of two this has leading
    constant four. -/
theorem scaled_separation (k d : Nat) (hd : 26 ≤ d) (room : 2^d ≤ k+1) :
    ∃ n s, Separation k n s ∧ 0 < n ∧ d*2^d*(n-s) ≤ (4*d+1)*n := by
  have space : d*(2*(2*(d*d)^2)+1) + d ≤ k := by
    have := block_space d hd
    omega
  obtain ⟨N,s,sep,f⟩ := separation_family k d (2*(d*d)^2) (by omega) room space
  have gap := f.gap (u := d) (by omega) (by omega)
  have hp : 0 < 2^k := Nat.pow_pos (by decide)
  exact ⟨_,_,sep,by omega,Nat.le_trans gap (Nat.mul_le_mul_left _ (Nat.le_add_right _ _))⟩

/-- Uniform all-length consequence from the same elementary family.
    The factor two here comes from rounding down to a power of two. -/
theorem all_length_separation (k : Nat) (hl : 2^26 ≤ k+1) :
    ∃ n s, Separation k n s ∧ 0 < n ∧ (k+1)*(n-s) ≤ 10*n := by
  let d := (k+1).log2
  have hd : 26 ≤ d := (Nat.le_log2 (Nat.succ_ne_zero k)).mpr hl
  have le : 2^d ≤ k+1 := Nat.log2_self_le (Nat.succ_ne_zero k)
  have gt : k+1 < 2^(d+1) := Nat.lt_log2_self
  rw [Nat.pow_succ] at gt
  obtain ⟨n,s,sep,pos,h⟩ := scaled_separation k d hd le
  refine ⟨n,s,sep,pos,?_⟩
  apply Nat.le_of_mul_le_mul_left _ (show 0 < d by omega)
  calc
    _ ≤ d*((2^d*2)*(n-s)) := Nat.mul_le_mul_left _ (Nat.mul_le_mul_right _ (by omega))
    _ = 2*(d*2^d*(n-s)) := by grind
    _ ≤ 2*((4*d+1)*n) := Nat.mul_le_mul_left 2 h
    _ ≤ d*(10*n) := by
      rw [← Nat.mul_assoc,← Nat.mul_assoc]
      exact Nat.mul_le_mul_right _ (by omega)

end ProbeFork.Robust
