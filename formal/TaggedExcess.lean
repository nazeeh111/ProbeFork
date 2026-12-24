import Tiles
import Routes

/-!
The bad arm of the tagged example. Any first probe other than a or e
creates an excess of at least two on one side. After either balanced
first probe each subtree contributes at least one unit of excess.
-/

namespace ProbeFork

variable {Q R : Type} [DecidableEq Q]

/-- A subtree with b remaining probes has at most 2^b leaves. -/
theorem excess_capacity (T : Table Q R) (rows : List R) (z : Nat)
    {qs : List Q} {b : Nat} {t : Tree Q} (h : Fits qs b t) :
    rows.length ≤ excess z (leaves T rows t) + 2^b * z := by
  induction h generalizing rows with
  | @stop qs b =>
    simp only [leaves, excess, List.map_cons, List.map_nil, List.sum_cons, List.sum_nil]
    have hs := Nat.mul_le_mul_right z (show 1 ≤ 2^b from Nat.two_pow_pos b)
    omega
  | @ask qs b q l r _ _ _ hl hr =>
    have h₀ := hl (keep T rows q false)
    have h₁ := hr (keep T rows q true)
    rw [length_split T rows q, leaves, excess_append, Nat.pow_succ, Nat.mul_two, Nat.add_mul]
    omega

namespace Tagged

open Probe Test

def state (m : Nat) (p : Path) :=
  layers (alive (information false) rows16 p) (alive block rows8 p) (tags m)

theorem state_size (m : Nat) (p : Path) :
    (state m p).length = (counts p).1 + m * (counts p).2 := by
  rw [state,layers_length,tag_length]
  rfl

theorem state_plain (m : Nat) (p : Path) (q : Probe) (i : Bool) :
    keep (read false) (state m p) (plain q) i = state m (p ++ [(q,i)]) := by
  rw [state,state,keep_plain,alive_snoc,alive_snoc]

theorem state_digit (m : Nat) (p : Path) (j : Nat) :
    (keep (read false) (state m p) (digit j) true).length =
      (keep readBit (tags m) j true).length * (counts p).2 := by
  rw [state,keep_digit,layers_length]
  simp [counts]

private theorem large_child {qs : List Test} {b z n : Nat} {l r : Tree Test}
    {q : Test} {xs : List Entry} (hl : Fits (qs.erase q) b l) (hr : Fits (qs.erase q) b r)
    (h : 2^b*z+n ≤ (keep (read false) xs q false).length ∨
      2^b*z+n ≤ (keep (read false) xs q true).length) :
    n ≤ excess z (leaves (read false) xs (.ask q l r)) := by
  have h₀ := excess_capacity (read false) (keep (read false) xs q false) z hl
  have h₁ := excess_capacity (read false) (keep (read false) xs q true) z hr
  rw [leaves, excess_append]
  omega

/-- The two plain answers disagree. Their cell has 2r rows. No single
    remaining probe balances it. -/
private theorem crossed (m : Nat) (p : Path)
    (hs : counts p = (4,2)) (hc : ∀ x ∈ menu,
      counts (p ++ [(x,true)]) ∈ [(0,0),(4,2),(3,1),(1,0),(3,2)])
    {qs : List Test} {t : Tree Test} (ht : Fits qs 1 t) :
    1 ≤ excess (m+2) (leaves (read false) (state m p) t) := by
  have total := state_size m p
  rw [hs] at total
  change (state m p).length = 4 + m*2 at total
  cases ht with
  | stop =>
    simp [leaves, excess]
    omega
  | @ask _ _ q l r _ hl hr =>
    apply large_child (qs := qs) hl hr
    have sides := length_split (read false) (state m p) q
    rw [Nat.pow_zero, Nat.one_mul]
    cases q with
    | digit j =>
      have e := state_digit m p j
      have h := tag_balance m j
      rw [hs] at e
      simp only at e
      omega
    | plain x =>
      have h := hc x (any_probe x)
      rw [state_plain _ _ x true, state_size _ (p ++ [(x,true)])] at sides ⊢
      simp only [List.mem_cons, List.not_mem_nil, or_false] at h
      rcases h with h | h | h | h | h <;> rw [h] at sides ⊢ <;> simp only at sides ⊢ <;> omega

private theorem balanced_child (m : Nat) (x : Probe) (hx : x ∈ [a,e]) (i : Bool)
    {qs : List Test} {t : Tree Test} (ht : Fits qs 2 t) :
    1 ≤ excess (m+2) (leaves (read false) (state m [(x,i)]) t) := by
  obtain ⟨hs,hc⟩ := child_counts x hx i
  have total := state_size m [(x,i)]
  rw [hs] at total
  change (state m [(x,i)]).length = 8 + m*4 at total
  cases ht with
  | stop =>
    simp [leaves, excess]
    omega
  | @ask _ _ q l r _ hl hr =>
    have sides := length_split (read false) (state m [(x,i)]) q
    cases q with
    | digit j =>
      apply large_child (qs := qs) hl hr
      have e := state_digit m [(x,i)] j
      have h := tag_balance m j
      rw [hs] at e
      simp only at e
      rw [Nat.pow_one]
      omega
    | plain y =>
      by_cases he : y = partner x
      · subst y
        obtain ⟨hs',hc'⟩ := crossed_counts x hx i
        rw [leaves, excess_append, state_plain, state_plain]
        cases i
        · have h := crossed m [(x,false),(partner x,true)] hs' hc' hr
          exact Nat.le_trans h (Nat.le_add_left _ _)
        · have h := crossed m [(x,true),(partner x,false)] hs' hc' hl
          exact Nat.le_trans h (Nat.le_add_right _ _)
      · apply large_child (qs := qs) hl hr
        have h := hc y (any_probe y) he
        rw [Nat.pow_one]
        rw [state_plain _ _ y true, state_size _ ([(x,i)] ++ [(y,true)]), List.singleton_append] at sides ⊢
        simp only [List.mem_cons, List.not_mem_nil, or_false] at h
        rcases h with h | h | h | h <;> rw [h] at sides ⊢ <;> simp only at sides ⊢ <;> omega

/-- All adaptive trees, including those stopping at unequal depths. -/
theorem excess_b (m : Nat) {qs : List Test} {t : Tree Test} (ht : Fits qs 3 t) :
    2 ≤ excess (m+2) (leaves (read false) (allRows m) t) := by
  change 2 ≤ excess (m+2) (leaves (read false) (state m []) t)
  have total : (state m []).length = 8*(m+2) := count m
  cases ht with
  | stop =>
    simp [leaves, excess]
    omega
  | @ask _ _ q l r _ hl hr =>
    have sides := length_split (read false) (state m []) q
    cases q with
    | digit j =>
      apply large_child (qs := qs) hl hr
      have h := tag_balance m j
      have he := state_digit m [] j
      change (keep (read false) (state m []) (digit j) true).length =
        (keep readBit (tags m) j true).length * 8 at he
      rw [show 2^2 = 4 by rfl]
      omega
    | plain x =>
      by_cases hx : x ∈ [a,e]
      · rw [leaves, excess_append, state_plain, state_plain]
        exact Nat.add_le_add (balanced_child m x hx false hl) (balanced_child m x hx true hr)
      · apply large_child (qs := qs) hl hr
        have h := first_counts x (any_probe x) hx
        rw [show 2^2 = 4 by rfl]
        rw [state_plain _ _ x true, state_size _ ([] ++ [(x,true)])] at sides ⊢
        simp only [List.mem_cons, List.not_mem_nil, or_false] at h
        rcases h with h | h <;> rw [List.nil_append,h] at sides ⊢ <;> simp only at sides ⊢ <;> omega

end Tagged
end ProbeFork
