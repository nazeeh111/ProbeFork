import Minimum

/-!
Column tags for the variable-size construction. Tags are the integers
0 through m. The original rows carry zero. Exactly the significant bit
positions of m are needed, and no position is one on more than half the tags.
-/

namespace ProbeFork.Tagged

def width (m : Nat) := if m = 0 then 0 else m.log2 + 1
def digits (m : Nat) := List.range (width m)
def tags (m : Nat) := List.range' 1 m
def readBit : Table Nat Nat := fun i n => n.testBit i

theorem width_spec (m : Nat) : m < 2^width m ∧ ∀ w : Nat, m < 2^w → width m ≤ w := by
  by_cases h : m = 0
  · subst m
    simp [width]
  · rw [width, ite_eq_right h]
    exact ⟨Nat.lt_log2_self, fun _ hw => (Nat.log2_lt h).mpr hw⟩

theorem all_codes (m : Nat) : 0 :: tags m = List.range (m+1) := by
  rw [List.range_eq_range']
  rfl

theorem tag_length (m : Nat) : (tags m).length = m := List.length_range'

theorem map_distinct {X Y : Type} {xs : List X} (f : X → Y) (h : xs.Nodup)
    (inj : ∀ x ∈ xs, ∀ y ∈ xs, f x = f y → x = y) : (xs.map f).Nodup := by
  induction xs with
  | nil => exact .nil
  | cons x xs ih =>
    obtain ⟨hx,hn⟩ := List.nodup_cons.mp h
    rw [List.map_cons, List.nodup_cons]
    constructor
    · intro hm
      obtain ⟨y,hy,he⟩ := List.mem_map.mp hm
      exact hx (inj _ (List.mem_cons_of_mem _ hy) _ List.mem_cons_self he ▸ hy)
    · exact ih hn (fun _ ha _ hb => inj _ (List.mem_cons_of_mem _ ha) _ (List.mem_cons_of_mem _ hb))

private theorem minus_bit {n i : Nat} (h : n.testBit i = true) :
    2^i ≤ n ∧ (n - 2^i).testBit i = false := by
  have hn : 2^i ≤ n := by
    by_cases hl : n < 2^i
    · rw [Nat.testBit_lt_two_pow hl] at h
      contradiction
    · omega
  have he := Nat.testBit_two_pow_add_eq (n-2^i) i
  rw [Nat.add_sub_of_le hn, h] at he
  exact ⟨hn, by simpa using he.symm⟩

/-- Inject positive tags into negative ones by clearing bit i. -/
theorem tag_balance (m i : Nat) :
    2 * (keep readBit (tags m) i true).length ≤ m+1 := by
  let pos := keep readBit (List.range (m+1)) i true
  let neg := keep readBit (List.range (m+1)) i false
  have bits (x : Nat) (hx : x ∈ pos) : x < m+1 ∧ x.testBit i = true := by
    simpa [pos,keep,readBit] using hx
  have nd : pos.Nodup := List.filter_sublist.nodup List.nodup_range
  have hm : (pos.map (· - 2^i)).Nodup := by
    apply map_distinct _ nd
    intro x hx y hy e
    have hx' := (minus_bit (bits x hx).2).1
    have hy' := (minus_bit (bits y hy).2).1
    omega
  have sub : pos.map (· - 2^i) ⊆ neg := by
    intro y hy
    obtain ⟨x,hx,rfl⟩ := List.mem_map.mp hy
    obtain ⟨hl,hb⟩ := bits x hx
    have hv := (minus_bit hb).2
    simp [neg, keep, readBit, hv, Nat.lt_of_le_of_lt (Nat.sub_le x (2^i)) hl]
  have le := hm.length_le_of_subset sub
  rw [List.length_map] at le
  have split : m+1 = neg.length + pos.length := by
    simpa only [List.length_range] using length_split readBit (List.range (m+1)) i
  have eq : pos = keep readBit (tags m) i true := by
    simp [pos, ← all_codes, keep, readBit]
  rw [← eq]
  omega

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

theorem codes_separate (m : Nat) : ∀ n ∈ law readBit (0 :: tags m) (digits m), n ≤ 1 := by
  rw [all_codes]
  apply separated _ _ _ List.nodup_range
  intro x hx y hy he
  apply Nat.eq_of_testBit_eq
  intro i
  by_cases hi : i < width m
  · exact he i (List.mem_range.mpr hi)
  have hm := Nat.lt_of_lt_of_le (width_spec m).1 (Nat.pow_le_pow_right (by decide) (by omega : width m ≤ i))
  have hx' := List.mem_range.mp hx
  have hy' := List.mem_range.mp hy
  rw [Nat.testBit_lt_two_pow (by omega : x < 2^i), Nat.testBit_lt_two_pow (by omega : y < 2^i)]

end ProbeFork.Tagged
