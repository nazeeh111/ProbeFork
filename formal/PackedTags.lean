import PackedData

/-!
Check that the auxiliary words occupy distinct binary tags. The occupancy
list includes tags for whichever of the two initial slices are present.
-/

namespace ProbeFork.Packed

open Tagged (readBit)

def occupied (b : Nat) (z o : Bool) (xs : List Nat) :=
  (if z then [0] else []) ++ (if o then [2^b-1] else []) ++ xs

variable {j : Slot} {b w : Nat}

theorem Room.bounds (h : Room j b w) :
    1 ≤ start j b w ∧ start j b w + w ≤ 2^b ∧
      (j.val ≠ 0 → start j b w + w ≤ 2^b-1 ∧ 2 ≤ 2^b) := by
  unfold Room center at h
  unfold start
  split <;> omega

theorem Room.occupied_distinct (h : Room j b w) :
    (occupied b true (high j) (codes j b w)).Nodup ∧
    ∀ x ∈ occupied b true (high j) (codes j b w), x < 2^b := by
  obtain ⟨h₁,h₂,h₃⟩ := h.bounds
  have nd : (codes j b w).Nodup := List.nodup_range'
  have mem (x : Nat) (hx : x ∈ codes j b w) : start j b w ≤ x ∧ x < start j b w + w :=
    List.mem_range'_1.mp hx
  have nz : 0 ∉ codes j b w := fun hx => by have := mem 0 hx; omega
  have pos := Nat.two_pow_pos b
  by_cases hj : j.val = 0
  · simp only [occupied, high, hj, ne_eq, not_true_eq_false, decide_false, ite_true,
      Bool.false_eq_true, ite_false, List.append_nil, List.singleton_append]
    refine ⟨List.nodup_cons.mpr ⟨nz,nd⟩, ?_⟩
    intro x hx
    rcases List.mem_cons.mp hx with rfl | hx'
    · exact pos
    · have := mem x hx'
      omega
  · obtain ⟨hmax,hpow⟩ := h₃ hj
    have nt : 2^b-1 ∉ codes j b w := fun hx => by have := mem _ hx; omega
    have hh : high j = true := decide_eq_true hj
    rw [hh]
    change (0 :: (2^b-1) :: codes j b w).Nodup ∧ ∀ x ∈ 0 :: (2^b-1) :: codes j b w, x < 2^b
    constructor
    · simp [nz,nt,nd,show 0 ≠ 2^b-1 by omega]
    · intro x hx
      simp only [List.mem_cons] at hx
      rcases hx with rfl | rfl | hx'
      · exact pos
      · omega
      · have := mem x hx'
        omega

theorem occupied_keep (b : Nat) (z o : Bool) (xs : List Nat) {i : Nat}
    (hi : i < b) (bit : Bool) :
    keep readBit (occupied b z o xs) i bit =
    occupied b (z && !bit) (o && bit) (keep readBit xs i bit) := by
  cases z <;> cases o <;> cases bit <;>
    simp [occupied,keep,readBit,Nat.testBit_two_pow_sub_one,hi]

private theorem separated {X Y : Type} (T : Table X Y) (xs : List Y) (qs : List X)
    (nd : xs.Nodup)
    (inj : ∀ x ∈ xs, ∀ y ∈ xs, (∀ q ∈ qs, T q x = T q y) → x = y) :
    ∀ n ∈ law T xs qs, n ≤ 1 := by
  induction qs generalizing xs with
  | nil =>
    intro n hn
    have he : n = xs.length := List.mem_singleton.mp hn
    subst n
    cases xs with
    | nil => exact Nat.zero_le _
    | cons x xs =>
      cases xs with
      | nil => exact Nat.le_refl _
      | cons y ys =>
        have h := inj x List.mem_cons_self y (List.mem_cons_of_mem _ List.mem_cons_self)
          (by simp)
        subst y
        exact False.elim ((List.nodup_cons.mp nd).1 List.mem_cons_self)
  | cons q qs ih =>
    have child (i : Bool) : ∀ n ∈ law T (keep T xs q i) qs, n ≤ 1 := by
      apply ih _ (List.filter_sublist.nodup nd)
      intro x hx y hy he
      obtain ⟨hx',hxq⟩ := List.mem_filter.mp hx
      obtain ⟨hy',hyq⟩ := List.mem_filter.mp hy
      apply inj _ hx' _ hy'
      intro r hr
      rcases List.mem_cons.mp hr with rfl | hm
      · exact (beq_iff_eq.mp hxq).trans (beq_iff_eq.mp hyq).symm
      · exact he r hm
    intro n hn
    rw [law,List.mem_append] at hn
    exact hn.elim (child false n) (child true n)

theorem Room.separated (h : Room j b w) :
    ∀ n ∈ law readBit (occupied b true (high j) (codes j b w)) (List.range b), n ≤ 1 := by
  obtain ⟨nd,hm⟩ := h.occupied_distinct
  apply Packed.separated _ _ _ nd
  intro x hx y hy he
  apply Nat.eq_of_testBit_eq
  intro i
  by_cases hi : i < b
  · exact he i (List.mem_range.mpr hi)
  have hp : 2^b ≤ 2^i := Nat.pow_le_pow_right (by decide) (by omega)
  rw [Nat.testBit_lt_two_pow (Nat.lt_of_lt_of_le (hm x hx) hp),
      Nat.testBit_lt_two_pow (Nat.lt_of_lt_of_le (hm y hy) hp)]

end ProbeFork.Packed
