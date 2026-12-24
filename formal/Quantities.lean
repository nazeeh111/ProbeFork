import BestProfiles

/-!
Closed forms for all cell sizes r=m+2 and orders k=d+2. Every minimum
includes a bound over all feasible plans and a witness attaining the bound.
-/

namespace ProbeFork.Tagged

private theorem pow_four (x : Nat) : x^4 = (x*x)*(x*x) := by
  rw [show (4 : Nat) = 2+2 by rfl,Nat.pow_add,Nat.pow_two]

private theorem pow_eight (x : Nat) : x^8 = (x*x)*(x*x)*((x*x)*(x*x)) := by
  rw [show (8 : Nat) = 4+4 by rfl,Nat.pow_add,pow_four]

private theorem ideal_product (m : Nat) :
    entropyProduct (ideal m) = ((m+2)^(m+2))^8 := by
  change entropyProduct [m+2,m+2,m+2,m+2,m+2,m+2,m+2,m+2] = _
  simp only [entropyProduct, List.map_cons, List.map_nil, List.prod_cons, List.prod_nil,
    Nat.mul_one, pow_eight]
  ac_rfl

private theorem mixed_product (m : Nat) :
    entropyProduct (mixed m) =
      (m+1)^((m+1)*2) * (m+2)^((m+2)*4) * (m+3)^((m+3)*2) := by
  rw [Nat.pow_mul,Nat.pow_mul,Nat.pow_mul,Nat.pow_two,pow_four,Nat.pow_two]
  simp only [entropyProduct, mixed, List.map_cons, List.map_nil, List.prod_cons,
    List.prod_nil, Nat.mul_one]
  ac_rfl

theorem products (m d : Nat) :
    ((family m).stage d).Minima (d+3) entropyProduct
      ((m+2)^(2^(d+3)*(m+2)))
      (((m+1)^((m+1)*2) * (m+2)^((m+2)*4) * (m+3)^((m+3)*2))^(2^d)) := by
  have h := exact_products m d
  rw [ideal_product,mixed_product,← Nat.pow_mul,← Nat.pow_mul] at h
  rw [show 2^(d+3)*(m+2) = (m+2)*(8*2^d) by
    rw [Nat.pow_add,show 2^3 = 8 by rfl]; ac_rfl]
  exact h

theorem squares (m d : Nat) :
    ((family m).stage d).Minima (d+3) squareSum
      (2^(d+3)*(m+2)^2) (2^(d+3)*(m+2)^2 + 4*2^d) := by
  have ha : squareSum (ideal m) = 8*(m+2)^2 := by
    change squareSum [m+2,m+2,m+2,m+2,m+2,m+2,m+2,m+2] = _
    simp only [squareSum, List.map_cons, List.map_nil, List.sum_cons, List.sum_nil, Nat.pow_two]
    grind
  have hb : squareSum (mixed m) = 8*(m+2)^2 + 4 := by
    simp only [squareSum, mixed, List.map_cons, List.map_nil, List.sum_cons, List.sum_nil,
      Nat.pow_two]
    grind
  have h := exact_squares m d
  rw [ha,hb,Nat.mul_add (2^d) (8 * (m+2)^2),← Nat.mul_assoc, Nat.mul_comm (2^d) 4] at h
  rw [Nat.pow_add 2 d 3]
  exact h

theorem misses (m d : Nat) :
    ((family m).stage d).Minima (d+3) (excess (m+2)) 0 (2^(d+1)) := by
  have h₀ : excess (m+2) (ideal m) = 0 := by
    change excess _ [m+2,m+2,m+2,m+2,m+2,m+2,m+2,m+2] = _
    simp [excess]
  have h₁ : excess (m+2) (mixed m) = 2 := by
    simp only [excess,mixed,List.map_cons,List.map_nil,List.sum_cons,List.sum_nil]
    omega
  have h := exact_misses m d (m+2)
  rw [h₀,h₁,Nat.mul_zero,← Nat.pow_succ] at h
  exact h

theorem single_misses (m d : Nat) :
    ((family m).stage d).Minima (d+3) (excess 1)
      (2^(d+3)*(m+1)) (2^(d+3)*(m+1)) := by
  have h₀ : excess 1 (ideal m) = 8*(m+1) := by
    change excess _ [m+2,m+2,m+2,m+2,m+2,m+2,m+2,m+2] = _
    simp only [excess,List.map_cons,List.map_nil,List.sum_cons,List.sum_nil]
    omega
  have h₁ : excess 1 (mixed m) = 8*(m+1) := by
    simp only [excess,mixed,List.map_cons,List.map_nil,List.sum_cons,List.sum_nil]
    omega
  have h := exact_misses m d 1
  rw [h₀,h₁,← Nat.mul_assoc] at h
  rw [Nat.pow_add 2 d 3]
  exact h

end ProbeFork.Tagged
