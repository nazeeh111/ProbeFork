import RowBound
import Quantities

/-!
The transfer used in the row lower bound also compares the two integer
uncertainty scores directly. This avoids any appeal to real logarithms.
-/

namespace ProbeFork

open Lean.Grind Std

private def hinge (z n : Nat) : Int := ↑(n-z)

private theorem hinge_convex (z : Nat) : Convex (hinge z) := by
  constructor
  · simp [hinge]
  · intro i j hij
    unfold hinge
    omega

private theorem hinge_cost (xs : List Nat) (z : Nat) :
    cost (hinge z) xs = (excess z xs : Int) := by
  induction xs with
  | nil => rfl
  | cons n ns ih => rw [cost, ih]; simp [hinge,excess]

variable {Q R S : Type} {T : Table Q R} {U : Table Q S}
  {rows : List R} {other : List S} {t u : Tree Q} {menu : List Q} {k : Nat}

theorem Improves.product (h : Improves T U rows other t u) :
    entropyProduct (leaves U other u) ≤ entropyProduct (leaves T rows t) := by
  apply product_of_hinges
  intro z
  have he := h.convex (hinge_convex z)
  rw [hinge_cost,hinge_cost] at he
  omega

private theorem product_pos (xs : List Nat) : 0 < entropyProduct xs := by
  unfold entropyProduct
  induction xs with
  | nil => exact Nat.zero_lt_succ _
  | cons n ns ih =>
    rw [List.map_cons,List.prod_cons]
    apply Nat.mul_pos _ ih
    cases n with
    | zero => decide
    | succ n => exact Nat.pow_pos (Nat.zero_lt_succ _)

variable [DecidableEq Q]

private theorem product_full (h : Resolves T rows menu) :
    entropyProduct (law T rows menu) = 1 := by
  induction menu generalizing rows with
  | nil =>
    have h₁ : rows.length ≤ 1 := h [] trivial rfl
    have hc : rows.length = 0 ∨ rows.length = 1 := by omega
    rcases hc with he | he <;> rw [law,he] <;> rfl
  | cons q qs ih =>
    have hc (i : Bool) := h.after (q := q) List.mem_cons_self i
    simp only [List.erase_cons_head] at hc
    rw [law]
    have hp (x y : List Nat) :
        entropyProduct (x ++ y) = entropyProduct x * entropyProduct y := by
      simp only [entropyProduct,List.map_append,List.prod_append]
    rw [hp,ih (hc false),ih (hc true)]

theorem product_row_bound (hk : 2 ≤ k) (hn : rows.length = other.length)
    (hr : Resolves T rows menu) (hu : Resolves U other menu)
    (hc : SameCounts T U rows other menu k) (hp : ProfilesAt T U rows other menu (k+1))
    {x y : Nat} (hx : AdaptiveMinimum T rows menu (k+1) entropyProduct x)
    (hy : AdaptiveMinimum U other menu (k+1) entropyProduct y)
    (hgap : x ≠ y) : rows.length % 2 = 0 ∧ 2^k + 6 ≤ rows.length := by
  by_cases h : rows.length % 2 = 0 ∧ 2^k + 6 ≤ rows.length
  · exact h
  obtain ⟨t,ht,et⟩ := hx.2
  obtain ⟨u,hv,eu⟩ := hy.2
  by_cases hm : k ≤ menu.length
  · obtain ⟨v,hv',_,iv⟩ := small_rows_transfer hk hm hu hc hp.with_zeros h ht
    obtain ⟨w,hw,_,iw⟩ := small_rows_transfer hk hm hr hc.symm hp.with_zeros.symm (hn ▸ h) hv
    have ha := Nat.le_trans (hy.1 v hv') iv.product
    have hb := Nat.le_trans (hx.1 w hw) iw.product
    rw [et] at ha
    rw [eu] at hb
    exact False.elim (hgap (Nat.le_antisymm hb ha))
  · have ht' := fits_batchTree (List.Sublist.refl menu) (by omega : menu.length ≤ k+1)
    have ha := hx.1 _ ht'
    have hb := hy.1 _ ht'
    rw [leaves_batch, product_full hr] at ha
    rw [leaves_batch, product_full hu] at hb
    have h0 := product_pos (leaves T rows t)
    have h1 := product_pos (leaves U other u)
    omega

private theorem square_minimum {x : Nat} {b : Nat}
    (h : AdaptiveMinimum T rows menu b squareSum x) :
    AdaptiveMinimum T rows menu b (cost Tagged.square) (x : Int) := by
  obtain ⟨t,ht,he⟩ := h.2
  refine ⟨?_,t,ht,by rw [Tagged.square_cost,he]⟩
  intro u hu
  rw [Tagged.square_cost]
  have := h.1 u hu
  omega

theorem square_row_bound (hk : 2 ≤ k) (hn : rows.length = other.length)
    (hr : Resolves T rows menu) (hu : Resolves U other menu)
    (hc : SameCounts T U rows other menu k) (hp : ProfilesAt T U rows other menu (k+1))
    {x y : Nat} (hx : AdaptiveMinimum T rows menu (k+1) squareSum x)
    (hy : AdaptiveMinimum U other menu (k+1) squareSum y)
    (hgap : x ≠ y) : rows.length % 2 = 0 ∧ 2^k + 6 ≤ rows.length :=
  convex_row_bound Tagged.convex_square hk hn hr hu hc hp
    (square_minimum hx) (square_minimum hy) (by omega)

end ProbeFork
