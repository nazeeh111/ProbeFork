import Minimum

/-!
At the first possible menu size, k+3, bound the size of the gap.
Exactly three probes remain at a depth-k prefix leaf. Only cells of
size four or five can change the optimal final-purchase score.
-/

namespace ProbeFork

variable {Q R S : Type} [DecidableEq Q] {T : Table Q R} {U : Table Q S}
  {rows : List R} {other : List S} {menu : List Q} {k : Nat}

theorem Resolves.capacity (h : Resolves T rows menu) :
    rows.length ≤ 2 ^ menu.length := by
  induction menu generalizing rows with
  | nil => exact h [] trivial rfl
  | cons q qs ih =>
    have child (i : Bool) := h.after (q := q) List.mem_cons_self i
    simp only [List.erase_cons_head] at child
    rw [length_split T rows q, List.length_cons, Nat.pow_succ, Nat.mul_two]
    exact Nat.add_le_add (ih (child false)) (ih (child true))

theorem Resolves.splitter (h : Resolves T rows menu) (hn : 2 ≤ rows.length) :
    ∃ q ∈ menu, 0 < (keep T rows q false).length ∧ 0 < (keep T rows q true).length := by
  induction menu with
  | nil =>
    have : rows.length ≤ 1 := h [] trivial rfl
    omega
  | cons q qs ih =>
    by_cases hs : 0 < (keep T rows q false).length ∧ 0 < (keep T rows q true).length
    · exact ⟨q, List.mem_cons_self, hs⟩
    have he := length_split T rows q
    obtain ⟨i, hi⟩ : ∃ i, (keep T rows q i).length = rows.length := by
      by_cases hz : (keep T rows q false).length = 0
      · exact ⟨true, by omega⟩
      · exact ⟨false, by omega⟩
    have same : keep T rows q i = rows := List.filter_sublist.eq_of_length hi
    have hr := h.after (q := q) List.mem_cons_self i
    rw [List.erase_cons_head, same] at hr
    obtain ⟨r, hm, hl⟩ := ih hr
    exact ⟨r, List.mem_cons_of_mem _ hm, hl⟩

/-- The only extra freedom beyond the two-probe formula is a possible
    single point on a cell of size four or five. -/
theorem three_left (hm : menu.length = 3) (hr : Resolves T rows menu) :
    min rows.length (4 - rows.length) ≤ bellman T rows menu 1 ∧
    bellman T rows menu 1 ≤ min rows.length (4 - rows.length) +
      (if rows.length = 4 ∨ rows.length = 5 then 1 else 0) := by
  rw [bellman_succ]
  constructor
  · by_cases hn : 2 ≤ rows.length
    · obtain ⟨q, hq, hl, hu⟩ := hr.splitter hn
      have := length_split T rows q
      apply Nat.le_trans _ (le_best hq _ _)
      rw [forced, bellman, bellman, singleton, singleton]
      split <;> split <;> omega
    · apply Nat.le_trans _ (base_le_best _ _ _)
      rw [singleton]
      split <;> omega
  · rcases best_cases (singleton rows) (forced T rows menu 0) menu with he | ⟨q,hq,he⟩
    · rw [he, singleton]
      split <;> omega
    have hl : (menu.erase q).length = 2 :=
      Nat.succ.inj ((List.perm_cons_erase hq).length_eq.symm.trans hm)
    have small (i : Bool) : (keep T rows q i).length ≤ 4 := by
      have hc := (hr.after hq i).capacity
      rw [hl] at hc
      exact hc
    have h0 := small false
    have h1 := small true
    have := length_split T rows q
    rw [he, forced, bellman, bellman, singleton, singleton]
    split <;> split <;> split <;> omega

private theorem directional (hm : menu.length = k + 3)
    (hr : Resolves T rows menu) (hu : Resolves U other menu)
    (hc : SameCounts T U rows other menu k) :
    rows.length = other.length ∧
    bellman T rows menu (k+1) ≤ bellman U other menu (k+1) + 2^k ∧
    4 * bellman T rows menu (k+1) ≤ 4 * bellman U other menu (k+1) + rows.length := by
  induction k generalizing menu rows other with
  | zero =>
    have he : rows.length = other.length := hc [] trivial rfl
    have ht := (three_left hm hr).2
    have hv := (three_left hm hu).1
    rw [← he] at hv
    refine ⟨he, ?_⟩
    simp only [Nat.zero_add, Nat.pow_zero]
    split at ht <;> omega
  | succ k ih =>
    have child (q : Q) (hq : q ∈ menu) (i : Bool) :=
      ih (Nat.succ.inj ((List.perm_cons_erase hq).length_eq.symm.trans hm))
        (hr.after hq i) (hu.after hq i) (hc.after hq i)
    have he : rows.length = other.length := by
      obtain ⟨q, hq⟩ : ∃ q, q ∈ menu := by
        cases menu with
        | nil => simp at hm
        | cons q _ => exact ⟨q, List.mem_cons_self⟩
      rw [length_split T rows q, length_split U other q,
        (child q hq false).1, (child q hq true).1]
    refine ⟨he, ?_⟩
    simp only [bellman_succ T rows menu, bellman_succ U other menu]
    rcases best_cases (singleton rows) (forced T rows menu (k+1)) menu with he' | ⟨q,hq,he'⟩
    · have ht : singleton rows = singleton other := by rw [singleton, singleton, he]
      have := base_le_best (singleton other) (forced U other menu (k+1)) menu
      rw [he', ht]
      have hp := Nat.two_pow_pos k
      omega
    have hb := le_best hq (singleton other) (forced U other menu (k+1))
    have hl := child q hq false
    have hh := child q hq true
    have hn := length_split T rows q
    rw [he', Nat.pow_succ]
    rw [forced] at hb
    rw [forced]
    omega

/-- Absolute value written as the maximum of the two natural differences. -/
theorem gap_bound (hm : menu.length = k + 3)
    (hr : Resolves T rows menu) (hu : Resolves U other menu)
    (hc : SameCounts T U rows other menu k) :
    let a := bellman T rows menu (k+1)
    let b := bellman U other menu (k+1)
    max (a - b) (b - a) ≤ min (2^k) (rows.length / 4) := by
  have hl := directional hm hr hu hc
  have hh := directional hm hu hr (fun path hp hn => (hc path hp hn).symm)
  dsimp only
  omega

end ProbeFork
