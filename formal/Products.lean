import Shape

/-!
Integer forms of the two uncertainty objectives. The base-two logarithm of
the product is total posterior entropy in row units. The sum of squares is
the total posterior set size. Both include zero cells harmlessly.
-/

namespace ProbeFork

def entropyProduct (xs : List Nat) : Nat := (xs.map fun s => s^s).prod
def squareSum (xs : List Nat) : Nat := (xs.map fun s => s*s).sum

theorem perm_product {xs ys : List Nat} (h : xs.Perm ys) :
    entropyProduct xs = entropyProduct ys := by
  unfold entropyProduct
  induction h with
  | nil => rfl
  | cons x _ ih => rw [List.map_cons, List.map_cons, List.prod_cons, List.prod_cons, ih]
  | swap x y zs => simp [Nat.mul_left_comm]
  | trans _ _ h₁ h₂ => exact h₁.trans h₂

theorem perm_squares {xs ys : List Nat} (h : xs.Perm ys) :
    squareSum xs = squareSum ys :=
  perm_mass (h.map _)

theorem product_copies (xs : List Nat) (d : Nat) :
    entropyProduct (copies xs d) = (entropyProduct xs)^(2^d) := by
  unfold entropyProduct
  induction d with
  | zero => rw [copies, Nat.pow_zero, Nat.pow_one]
  | succ d ih =>
    rw [copies, List.map_append, List.prod_append, ih, Nat.pow_succ 2, Nat.mul_two, Nat.pow_add]

theorem squares_copies (xs : List Nat) (d : Nat) :
    squareSum (copies xs d) = 2^d * squareSum xs := by
  unfold squareSum
  induction d with
  | zero => rw [copies, Nat.pow_zero, Nat.one_mul]
  | succ d ih =>
    rw [copies, List.map_append, List.sum_append, ih, Nat.pow_succ, Nat.mul_two, Nat.add_mul]

/-! ## A supporting inequality for s² -/

private theorem square_cell (s : Nat) : 3*s + 2*(s-2) ≤ s*s + 2 := by
  match s with
  | 0 | 1 | 2 => decide
  | n+3 =>
    rw [Nat.add_mul n 3, Nat.mul_add n n 3]
    have := Nat.zero_le (n*n)
    omega

private theorem squares_lower (xs : List Nat) :
    3 * xs.sum + 2 * excess 2 xs ≤ squareSum xs + 2 * xs.length := by
  induction xs with
  | nil => decide
  | cons n ns ih =>
    have := square_cell n
    simp only [squareSum, excess, List.map_cons, List.sum_cons, List.length_cons] at ih ⊢
    omega

private theorem squares_exact {xs : List Nat}
    (h : ∀ n ∈ xs, n = 1 ∨ n = 2 ∨ n = 3) :
    3 * xs.sum + 2 * excess 2 xs = squareSum xs + 2 * xs.length := by
  induction xs with
  | nil => decide
  | cons n ns ih =>
    have he := ih (fun j hj => h j (List.mem_cons_of_mem _ hj))
    simp only [squareSum, excess, List.map_cons, List.sum_cons, List.length_cons] at he ⊢
    rcases h n List.mem_cons_self with rfl | rfl | rfl <;> omega

theorem Envelope.squares {p xs : List Nat} (h : Envelope p xs) :
    squareSum p ≤ squareSum xs := by
  have he := squares_exact h.small
  have hl := squares_lower xs
  have := h.mass
  have := h.cells
  have := h.tail
  omega

/-! ## A multiplicative supporting inequality for s^s -/

private theorem ratio (s : Nat) (hs : 2 ≤ s) :
    27 * s^s ≤ 4 * (s+1)^(s+1) := by
  by_cases h : s < 6
  · have hc : s = 2 ∨ s = 3 ∨ s = 4 ∨ s = 5 := by omega
    rcases hc with rfl | rfl | rfl | rfl <;> decide
  calc
    _ ≤ (4 * (s+1)) * (s+1)^s := Nat.mul_le_mul (by omega) (Nat.pow_le_pow_left (by omega) _)
    _ = _ := by rw [Nat.pow_succ (s+1)]; ac_rfl

private theorem product_cell (s : Nat) :
    4^s * 27^(s-2) ≤ s^s * (4 * 16^(s-2)) := by
  match s with
  | 0 | 1 => decide
  | m+2 =>
    induction m with
    | zero => decide
    | succ m ih =>
      let n := m+2
      change 4^(n+1) * 27^(n+1-2) ≤ (n+1)^(n+1) * (4 * 16^(n+1-2))
      rw [Nat.pow_succ 4 n, show n+1-2 = n-2+1 by omega,
        Nat.pow_succ 27 (n-2), Nat.pow_succ 16 (n-2)]
      calc
        _ = (4^n * 27^(n-2)) * (4*27) := by ac_rfl
        _ ≤ (n^n * (4 * 16^(n-2))) * (4*27) := Nat.mul_le_mul_right _ ih
        _ = (4 * 16^(n-2)) * (4 * (27 * n^n)) := by ac_rfl
        _ ≤ (4 * 16^(n-2)) * (4 * (4 * (n+1)^(n+1))) :=
          Nat.mul_le_mul_left _ (Nat.mul_le_mul_left _ (ratio n (by omega)))
        _ = _ := by rw [show 16 = 4*4 from rfl]; ac_rfl

private def lhs (xs : List Nat) : Nat := 4^xs.sum * 27^(excess 2 xs)
private def rhs (xs : List Nat) : Nat :=
  entropyProduct xs * (4^xs.length * 16^(excess 2 xs))

private theorem lhs_cons (n : Nat) (xs : List Nat) :
    lhs (n :: xs) = (4^n * 27^(n-2)) * lhs xs := by
  simp only [lhs, excess, List.map_cons, List.sum_cons, Nat.pow_add]
  ac_rfl

private theorem rhs_cons (n : Nat) (xs : List Nat) :
    rhs (n :: xs) = (n^n * (4 * 16^(n-2))) * rhs xs := by
  simp only [rhs, entropyProduct, excess, List.map_cons, List.sum_cons, List.prod_cons,
    List.length_cons, Nat.pow_succ 4 xs.length, Nat.pow_add]
  ac_rfl

private theorem product_lower (xs : List Nat) : lhs xs ≤ rhs xs := by
  induction xs with
  | nil => decide
  | cons n ns ih =>
    rw [lhs_cons, rhs_cons]
    exact Nat.mul_le_mul (product_cell n) ih

private theorem product_exact {xs : List Nat}
    (h : ∀ n ∈ xs, n = 1 ∨ n = 2 ∨ n = 3) : lhs xs = rhs xs := by
  induction xs with
  | nil => rfl
  | cons n ns ih =>
    rw [lhs_cons, rhs_cons, ih (fun j hj => h j (List.mem_cons_of_mem _ hj))]
    rcases h n List.mem_cons_self with rfl | rfl | rfl <;> rfl

theorem Envelope.product {p xs : List Nat} (h : Envelope p xs) :
    entropyProduct p ≤ entropyProduct xs := by
  obtain ⟨r,hr⟩ := Nat.exists_eq_add_of_le h.tail
  have pos : 0 < 4^p.length * 16^(excess 2 xs) :=
    Nat.mul_pos (Nat.pow_pos (by decide)) (Nat.pow_pos (by decide))
  apply Nat.le_of_mul_le_mul_right _ pos
  calc
    _ = rhs p * 16^r := by rw [rhs, hr, Nat.pow_add]; ac_rfl
    _ = lhs p * 16^r := by rw [product_exact h.small]
    _ ≤ lhs p * 27^r := Nat.mul_le_mul_left _ (Nat.pow_le_pow_left (by decide) _)
    _ = lhs xs := by rw [lhs, lhs, h.mass, hr, Nat.pow_add, Nat.mul_assoc]
    _ ≤ rhs xs := product_lower xs
    _ ≤ _ := Nat.mul_le_mul_left _ (Nat.mul_le_mul_right _
      (Nat.pow_le_pow_right (by decide) h.cells))

end ProbeFork
