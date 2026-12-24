import Products

/-!
Convex order for the exact product ∏ s^s, with no real logarithms.
Each increase in an integer threshold multiplies the comparison by
a power of a ratio at least one. Cross multiplication keeps every
intermediate quantity integral.
-/

namespace ProbeFork

private def weight (n : Nat) := n^n
private def upper (n : Nat) := weight n * weight (n+2)
private def lower (n : Nat) := weight (n+1) * weight (n+1)

private theorem weight_pos (n : Nat) : 0 < weight n := by
  cases n with
  | zero => decide
  | succ n => exact Nat.pow_pos (Nat.zero_lt_succ _)

/-- A bound on the difference of consecutive powers. -/
private theorem power_step {a b : Nat} (h : a = b+1) (m : Nat) :
    a^(m+1) ≤ b^(m+1) + (m+1)*a^m := by
  induction m with
  | zero => simp [h]
  | succ m ih =>
    calc
      _ = a^(m+1)*b + a^(m+1) := by rw [Nat.pow_succ a (m+1), h, Nat.mul_add, Nat.mul_one]
      _ ≤ (b^(m+1) + (m+1)*a^m)*b + a^(m+1) :=
        Nat.add_le_add (Nat.mul_le_mul_right _ ih) (Nat.le_refl _)
      _ = b^(m+2) + (m+1)*(a^m*b) + a^(m+1) := by
        rw [Nat.add_mul, Nat.mul_assoc (m+1), Nat.pow_succ b (m+1)]
      _ ≤ b^(m+2) + (m+1)*(a^m*a) + a^(m+1) := by
        have hba : b ≤ a := by omega
        exact Nat.add_le_add (Nat.add_le_add (Nat.le_refl _)
          (Nat.mul_le_mul_left _ (Nat.mul_le_mul_left _ hba))) (Nat.le_refl _)
      _ = _ := by rw [← Nat.pow_succ, Nat.succ_mul (m+1), Nat.add_assoc]

/-- Strict log-convexity at every positive integer. -/
private theorem log_convex (n : Nat) : lower n < upper n := by
  by_cases hn : n = 0
  · subst n
    decide
  let a := (n+1)*(n+1)
  let b := n*(n+2)
  have he : a = b+1 := by unfold a b; grind
  have h := Nat.mul_le_mul_left (n+1) (power_step he n)
  have hh : (n+1)*((n+1)*a^n) = a^(n+1) := by
    rw [← Nat.mul_assoc, Nat.pow_succ, Nat.mul_comm (a^n)]
  rw [Nat.mul_add (n+1) (b^(n+1)), hh, Nat.succ_mul n (a^(n+1))] at h
  have h' : n*a^(n+1) ≤ (n+1)*b^(n+1) := by omega
  have pos : 0 < b := Nat.mul_pos (by omega) (by omega)
  have hlt : n*a^(n+1) < (n+2)*b^(n+1) :=
    Nat.lt_of_le_of_lt h' (Nat.mul_lt_mul_of_pos_right (Nat.lt_succ_self _) (Nat.pow_pos pos))
  have ha : a^(n+1) = lower n := Nat.mul_pow _ _ _
  have hb : (n+2)*b^(n+1) = n*upper n := by
    unfold b upper weight
    rw [Nat.mul_pow,Nat.pow_succ n n,Nat.pow_succ (n+2) (n+1)]
    ac_rfl
  rw [ha,hb] at hlt
  exact Nat.lt_of_mul_lt_mul_left hlt

private def bundle (f : Nat → Nat) (xs : List Nat) : Nat → Nat
  | 0 => 1
  | k+1 => bundle f xs k * f k ^ excess (k+1) xs

private theorem excess_single (z s : Nat) : excess z [s] = s-z := by simp [excess]

/-- After k factors the product ratio is exact up to size k and
    continues at the next ratio above k. -/
private theorem at_cell (s k : Nat) :
    bundle upper [s] k * weight k ^ (s-k) =
    bundle lower [s] k * weight (min k s) * weight (k+1) ^ (s-k) := by
  induction k with
  | zero => simp [bundle,weight]
  | succ k ih =>
    rw [bundle,bundle,excess_single]
    by_cases hs : s ≤ k
    · have hs' : s ≤ k+1 := by omega
      rw [Nat.min_eq_right hs,Nat.sub_eq_zero_of_le hs] at ih
      rw [Nat.min_eq_right hs',Nat.sub_eq_zero_of_le hs']
      simpa using ih
    obtain ⟨n,hn⟩ := Nat.exists_eq_add_of_le (show k+1 ≤ s by omega)
    rw [Nat.min_eq_left (by omega : k ≤ s), show s-k = n+1 by omega,
      Nat.pow_succ (weight k) n, Nat.pow_succ (weight (k+1)) n] at ih
    have step : bundle upper [s] k * weight k ^ n =
        bundle lower [s] k * (weight (k+1)^n * weight (k+1)) := by
      apply Nat.eq_of_mul_eq_mul_left (weight_pos k)
      calc
        _ = bundle upper [s] k * (weight k ^ n * weight k) := by ac_rfl
        _ = _ := ih.trans (by ac_rfl)
    rw [Nat.min_eq_left (by omega : k+1 ≤ s), show s-(k+1) = n by omega, upper, lower,
      Nat.mul_pow, Nat.mul_pow]
    calc
      _ = (bundle upper [s] k * weight k ^ n) * (weight (k+2) ^ n * weight (k+1) ^ n) := by
        ac_rfl
      _ = _ := by rw [step]; ac_rfl

private theorem bundle_cons (f : Nat → Nat) (k n : Nat) (xs : List Nat) :
    bundle f (n :: xs) k = bundle f [n] k * bundle f xs k := by
  induction k with
  | zero => rfl
  | succ k ih =>
    have he : excess (k+1) (n :: xs) = excess (k+1) [n] + excess (k+1) xs :=
      excess_append _ [n] xs
    rw [bundle,bundle,bundle,ih,he,Nat.pow_add]
    ac_rfl

private theorem bundle_exact {xs : List Nat} {k : Nat} (h : ∀ n ∈ xs, n ≤ k) :
    bundle upper xs k = bundle lower xs k * entropyProduct xs := by
  induction xs with
  | nil =>
    clear h
    induction k with
    | zero => rfl
    | succ k ih =>
      have he : excess (k+1) [] = 0 := rfl
      rw [bundle,bundle,he,Nat.pow_zero,Nat.pow_zero,Nat.mul_one,Nat.mul_one,ih]
  | cons n ns ih =>
    have hn := h n List.mem_cons_self
    have he := at_cell n k
    rw [Nat.min_eq_right hn,Nat.sub_eq_zero_of_le hn,Nat.pow_zero,Nat.pow_zero,
      Nat.mul_one,Nat.mul_one] at he
    have hp : entropyProduct (n :: ns) = weight n * entropyProduct ns := by
      rw [entropyProduct, List.map_cons, List.prod_cons]
      rfl
    rw [bundle_cons upper k n ns,bundle_cons lower k n ns,he,ih (fun j hj => h j (List.mem_cons_of_mem _ hj)),hp]
    ac_rfl

private theorem bundle_pos (xs : List Nat) (k : Nat) : 0 < bundle lower xs k := by
  induction k with
  | zero => exact Nat.zero_lt_succ _
  | succ k ih =>
    exact Nat.mul_pos ih (Nat.pow_pos (Nat.mul_pos (weight_pos _) (weight_pos _)))

private theorem compare_bundle {xs ys : List Nat} (he : ∀ z, excess z xs ≤ excess z ys)
    (k : Nat) :
    bundle upper xs k * bundle lower ys k ≤ bundle upper ys k * bundle lower xs k := by
  induction k with
  | zero => exact Nat.le_refl _
  | succ k ih =>
    obtain ⟨d,hd⟩ := Nat.exists_eq_add_of_le (he (k+1))
    rw [bundle,bundle,bundle,bundle,hd,Nat.pow_add,Nat.pow_add]
    let common := upper k ^ excess (k+1) xs * lower k ^ excess (k+1) xs
    calc
      _ = (bundle upper xs k * bundle lower ys k) * common * lower k ^ d := by
        unfold common
        ac_rfl
      _ ≤ (bundle upper ys k * bundle lower xs k) * common * upper k ^ d :=
        Nat.mul_le_mul (Nat.mul_le_mul_right _ ih)
          (Nat.pow_le_pow_left (Nat.le_of_lt (log_convex k)) _)
      _ = _ := by unfold common; ac_rfl

private theorem member_le {xs : List Nat} {n : Nat} (h : n ∈ xs) : n ≤ xs.sum := by
  induction xs with
  | nil => cases h
  | cons x xs ih =>
    rw [List.sum_cons]
    rcases List.mem_cons.mp h with rfl | hs
    · omega
    · have := ih hs
      omega

/-- Exact integer entropy comparison at arbitrary sizes and widths. -/
theorem product_of_hinges {xs ys : List Nat} (he : ∀ z, excess z xs ≤ excess z ys) :
    entropyProduct xs ≤ entropyProduct ys := by
  let k := xs.sum + ys.sum
  have hx : ∀ n ∈ xs, n ≤ k := fun _ h => Nat.le_trans (member_le h) (Nat.le_add_right _ _)
  have hy : ∀ n ∈ ys, n ≤ k := fun _ h => Nat.le_trans (member_le h) (Nat.le_add_left _ _)
  have hc := compare_bundle he k
  rw [bundle_exact hx, bundle_exact hy] at hc
  apply Nat.le_of_mul_le_mul_left _ (Nat.mul_pos (bundle_pos xs k) (bundle_pos ys k))
  calc
    _ = bundle lower xs k * entropyProduct xs * bundle lower ys k := by ac_rfl
    _ ≤ _ := hc
    _ = _ := by ac_rfl

end ProbeFork
