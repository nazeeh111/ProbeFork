import OptimalGap

/-!
Optimize across all admissible pairs, allowing their populations to
vary. Every positive denominator n is at most the number of words in
the full cube. A common multiple converts comparison to integer order.
-/

namespace ProbeFork.Robust

private theorem multiple (bound : Nat) :
    ∃ D : Nat, 0 < D ∧ ∀ n, 0 < n → n ≤ bound → ∃ m, D = n*m := by
  induction bound with
  | zero => exact ⟨1,by decide,fun _ _ _ => by omega⟩
  | succ b ih =>
    obtain ⟨D,pos,h⟩ := ih
    refine ⟨(b+1)*D,Nat.mul_pos (Nat.succ_pos b) pos,?_⟩
    intro n hn hb
    by_cases he : n = b+1
    · subst n; exact ⟨D,rfl⟩
    obtain ⟨m,hm⟩ := h n hn (by omega)
    exact ⟨(b+1)*m,by rw [hm,Nat.mul_left_comm]⟩

private theorem largest (P : Nat → Prop) (nonempty : ∃ z, P z)
    (D : Nat) (h : ∀ z, P z → z ≤ D) : ∃ z, P z ∧ ∀ y, P y → y ≤ z := by
  induction D with
  | zero =>
    obtain ⟨z,hz⟩ := nonempty
    exact ⟨z,hz,fun y hy => Nat.le_trans (h y hy) (Nat.zero_le _)⟩
  | succ D ih =>
    by_cases e : P (D+1)
    · exact ⟨_,e,h⟩
    · apply ih
      intro z hz
      have ne : z ≠ D+1 := fun he => e (he ▸ hz)
      have := h z hz
      omega

theorem greatest_clean (k : Nat) (hk : 3 ≤ k) :
    ∃ n g, Greatest k 1 0 n g := by
  obtain ⟨D,pos,div⟩ := multiple (2^(k+2))
  let values := fun z : Nat => ∃ n g, Realized k 1 0 n g ∧ n*z = D*g
  have repr : ∀ n g, Realized k 1 0 n g → ∃ z, n*z = D*g := by
    intro n g hr
    obtain ⟨m,hm⟩ := div n hr.row_count.1 hr.row_count.2
    exact ⟨m*g,by rw [hm,Nat.mul_assoc]⟩
  have hp : ∃ z, values z := by
    obtain ⟨n,g,sep,hn,_,_⟩ := one_error_width k hk
    have r := sep.realized hn
    obtain ⟨z,hz⟩ := repr n g r
    exact ⟨z,n,g,r,hz⟩
  have hb : ∀ z, values z → z ≤ D := by
    rintro z ⟨n,g,r,e⟩
    apply Nat.le_of_mul_le_mul_left _ r.row_count.1
    rw [e,Nat.mul_comm n]
    exact Nat.mul_le_mul_left _ (r.le (by omega))
  obtain ⟨z,⟨n,g,r,eq⟩,best⟩ := largest values hp D hb
  refine ⟨n,g,r,?_⟩
  intro m h w
  obtain ⟨y,hy⟩ := repr m h w
  have he := best y ⟨m,h,w,hy⟩
  apply Nat.le_of_mul_le_mul_left _ pos
  rw [Nat.mul_left_comm D n,Nat.mul_left_comm D m,← hy,← eq,Nat.mul_left_comm m n]
  exact Nat.mul_le_mul_left n (Nat.mul_le_mul_left m he)

theorem greatest_weighted (k : Nat) (hk : 3 ≤ k) (p r : Nat) :
    ∃ n g, Greatest k 1 0 n g ∧ Greatest k p r n ((p+r)*g) := by
  obtain ⟨n,g,h⟩ := greatest_clean k hk
  exact ⟨n,g,h,h.scale (by omega) p r⟩

variable {k n g m s u v : Nat}

/-- An inequality for the fraction of rows not covered transfers from
    any witness to the global optimum, even at a different denominator. -/
theorem Greatest.loss (best : Greatest k 1 0 n g)
    (w : Realized k 1 0 m s) (h : u*(m-s) ≤ v*m) : u*(n-g) ≤ v*n := by
  have le := best.2 _ _ w
  have ht : m*(n-g) ≤ n*(m-s) := by
    rw [Nat.mul_sub,Nat.mul_sub,Nat.mul_comm m n]
    omega
  apply Nat.le_of_mul_le_mul_left _ w.row_count.1
  calc
    _ = u*(m*(n-g)) := Nat.mul_left_comm _ _ _
    _ ≤ u*(n*(m-s)) := Nat.mul_le_mul_left _ ht
    _ = n*(u*(m-s)) := Nat.mul_left_comm _ _ _
    _ ≤ n*(v*m) := Nat.mul_le_mul_left _ h
    _ = _ := by grind

theorem Greatest.lower_loss (best : Greatest k 1 0 n g) (hk : 2 ≤ k) :
    4*n ≤ (k+1+3)*(n-g) := by
  have upper := best.1.bound hk
  rw [show k+1+3 = k+4 from rfl] at upper ⊢
  rw [Nat.mul_sub,Nat.add_mul]
  omega

end ProbeFork.Robust
