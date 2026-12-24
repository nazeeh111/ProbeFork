import Init

/-!
Binary measurements, fixed designs and adaptive trees.
All scores count singleton leaves. A row has weight one.
-/

namespace ProbeFork

variable {Q R : Type}

/-- The bit read by a query on a row. -/
abbrev Table (Q R : Type) := Q → R → Bool

def keep (T : Table Q R) (rows : List R) (q : Q) (bit : Bool) : List R :=
  rows.filter fun r => T q r == bit

def singleton (rows : List R) : Nat :=
  if rows.length = 1 then 1 else 0

/-- Maximum over a finite list with a fallback, also available on nonempty lists. -/
def best (base : Nat) (f : Q → Nat) : List Q → Nat
  | [] => base
  | q :: qs => max (f q) (best base f qs)

theorem base_le_best (base : Nat) (f : Q → Nat) (qs : List Q) :
    base ≤ best base f qs := by
  induction qs with
  | nil => exact Nat.le_refl _
  | cons q qs ih => exact Nat.le_trans ih (Nat.le_max_right _ _)

theorem le_best {q : Q} {qs : List Q} (h : q ∈ qs) (base : Nat) (f : Q → Nat) :
    f q ≤ best base f qs := by
  induction qs with
  | nil => cases h
  | cons x xs ih =>
    rcases List.mem_cons.mp h with rfl | h'
    · exact Nat.le_max_left _ _
    · exact Nat.le_trans (ih h') (Nat.le_max_right _ _)

theorem best_cases (base : Nat) (f : Q → Nat) (qs : List Q) :
    best base f qs = base ∨ ∃ q ∈ qs, best base f qs = f q := by
  induction qs with
  | nil => exact .inl rfl
  | cons q qs ih =>
    rw [best]
    rcases Nat.le_total (f q) (best base f qs) with h | h
    · rw [Nat.max_eq_right h]
      rcases ih with hb | ⟨r, hr, he⟩
      · exact .inl hb
      · exact .inr ⟨r, List.mem_cons_of_mem q hr, he⟩
    · exact .inr ⟨q, List.mem_cons_self, Nat.max_eq_left h⟩

/-! ## Fixed designs -/

/-- Counts in lexicographic order of the bit words, including impossible words. -/
def law (T : Table Q R) (rows : List R) : List Q → List Nat
  | [] => [rows.length]
  | q :: qs => law T (keep T rows q false) qs ++ law T (keep T rows q true) qs

def profile (T : Table Q R) (rows : List R) (qs : List Q) : List Nat :=
  (law T rows qs).filter (· != 0)

def batchScore (T : Table Q R) (rows : List R) (qs : List Q) : Nat :=
  (law T rows qs).count 1

/-- If the menu is distinct, a sublist is exactly a subset in menu order. -/
def subsets : List Q → List (List Q)
  | [] => [[]]
  | q :: qs =>
    let tail := subsets qs
    tail ++ tail.map (q :: ·)

theorem mem_subsets {qs menu : List Q} : qs ∈ subsets menu ↔ qs.Sublist menu := by
  constructor
  · induction menu generalizing qs with
    | nil =>
      intro h
      have : qs = [] := List.mem_singleton.mp h
      subst qs
      exact .slnil
    | cons q menu ih =>
      intro h
      rw [subsets, List.mem_append, List.mem_map] at h
      rcases h with h | ⟨tail, ht, rfl⟩
      · exact .cons q (ih h)
      · exact .cons_cons q (ih ht)
  · intro h
    induction h with
    | slnil => exact List.mem_singleton.mpr rfl
    | cons q _ ih => exact List.mem_append.mpr (.inl ih)
    | cons_cons q _ ih => exact List.mem_append.mpr (.inr (List.mem_map.mpr ⟨_, ih, rfl⟩))

def batches (menu : List Q) (budget : Nat) : List (List Q) :=
  (subsets menu).filter fun qs => decide (qs.length ≤ budget)

theorem mem_batches {qs menu : List Q} {budget : Nat} :
    qs ∈ batches menu budget ↔ qs.Sublist menu ∧ qs.length ≤ budget := by
  simp only [batches, List.mem_filter, mem_subsets, decide_eq_true_eq]

def fixed (T : Table Q R) (rows : List R) (menu : List Q) (budget : Nat) : Nat :=
  best 0 (batchScore T rows) (batches menu budget)

def FixedOptimum (T : Table Q R) (rows : List R) (menu : List Q) (budget n : Nat) : Prop :=
  (∀ qs, qs.Sublist menu → qs.length ≤ budget → batchScore T rows qs ≤ n) ∧
  (∃ qs, qs.Sublist menu ∧ qs.length ≤ budget ∧ batchScore T rows qs = n)

theorem fixed_exact (T : Table Q R) (rows : List R) (menu : List Q) (budget : Nat) :
    FixedOptimum T rows menu budget (fixed T rows menu budget) := by
  have bound : ∀ qs : List Q, qs.Sublist menu → qs.length ≤ budget →
      batchScore T rows qs ≤ fixed T rows menu budget :=
    fun _ hq hl => le_best (mem_batches.mpr ⟨hq, hl⟩) _ _
  refine ⟨bound, ?_⟩
  rcases best_cases 0 (batchScore T rows) (batches menu budget) with h | ⟨qs, hm, he⟩
  · have hs := List.nil_sublist menu
    have hl : ([] : List Q).length ≤ budget := Nat.zero_le _
    exact ⟨[], hs, hl, Nat.le_antisymm (bound [] hs hl) (Nat.le_trans (Nat.le_of_eq h) (Nat.zero_le _))⟩
  · exact ⟨qs, (mem_batches.mp hm).1, (mem_batches.mp hm).2, he.symm⟩

/-! ## Adaptive designs -/

inductive Tree (Q : Type) where
  | stop
  | ask (q : Q) (zero one : Tree Q)

open Tree

def score (T : Table Q R) (rows : List R) : Tree Q → Nat
  | stop => singleton rows
  | ask q l r => score T (keep T rows q false) l + score T (keep T rows q true) r

def batchTree : List Q → Tree Q
  | [] => stop
  | q :: qs => ask q (batchTree qs) (batchTree qs)

theorem score_batchTree (T : Table Q R) (rows : List R) (qs : List Q) :
    score T rows (batchTree qs) = batchScore T rows qs := by
  induction qs generalizing rows with
  | nil => simp [batchTree, score, singleton, batchScore, law, List.count_cons]
  | cons q qs ih =>
    rw [batchTree, score, ih, ih, batchScore, batchScore, batchScore, law, List.count_append]

variable [DecidableEq Q]

/-- Early stopping is always legal. Each child loses the query bought by its parent. -/
inductive Fits : List Q → Nat → Tree Q → Prop where
  | stop {menu b} : Fits menu b .stop
  | ask {menu b q l r} (hq : q ∈ menu)
      (hl : Fits (menu.erase q) b l) (hr : Fits (menu.erase q) b r) :
      Fits menu (b + 1) (.ask q l r)

theorem fits_batchTree {menu qs : List Q} {b : Nat} (hs : qs.Sublist menu)
    (hl : qs.length ≤ b) : Fits menu b (batchTree qs) := by
  induction qs generalizing menu b with
  | nil => exact .stop
  | cons q qs ih =>
    cases b with
    | zero => cases hl
    | succ b =>
      have ht := hs.erase q
      rw [List.erase_cons_head] at ht
      have child := ih ht (Nat.le_of_succ_le_succ hl)
      exact .ask (hs.subset List.mem_cons_self) child child

def bellman (T : Table Q R) (rows : List R) (menu : List Q) : Nat → Nat
  | 0 => singleton rows
  | b + 1 => best (singleton rows) (fun q =>
      bellman T (keep T rows q false) (menu.erase q) b +
      bellman T (keep T rows q true) (menu.erase q) b) menu

/-- The budget b here counts probes *after* the forced first one. -/
def forced (T : Table Q R) (rows : List R) (menu : List Q) (b : Nat) (q : Q) : Nat :=
  bellman T (keep T rows q false) (menu.erase q) b +
  bellman T (keep T rows q true) (menu.erase q) b

theorem bellman_succ (T : Table Q R) (rows : List R) (menu : List Q) (b : Nat) :
    bellman T rows menu (b + 1) =
      best (singleton rows) (forced T rows menu b) menu := by
  rw [bellman]
  rfl

theorem score_le (T : Table Q R) (rows : List R) {menu : List Q} {b : Nat} {t : Tree Q}
    (ht : Fits menu b t) : score T rows t ≤ bellman T rows menu b := by
  induction ht generalizing rows with
  | @stop menu b =>
    cases b with
    | zero => exact Nat.le_refl _
    | succ b => rw [bellman_succ]; exact base_le_best _ _ _
  | @ask menu b q l r hq _ _ ihl ihr =>
    rw [score, bellman_succ]
    exact Nat.le_trans (Nat.add_le_add (ihl _) (ihr _))
      (le_best hq _ (forced T rows menu b))

theorem fixed_le_bellman (T : Table Q R) (rows : List R) (menu : List Q) (b : Nat) :
    fixed T rows menu b ≤ bellman T rows menu b := by
  obtain ⟨qs, hs, hl, hw⟩ := (fixed_exact T rows menu b).2
  rw [← hw, ← score_batchTree]
  exact score_le T rows (fits_batchTree hs hl)

theorem bellman_attained (T : Table Q R) (rows : List R) (menu : List Q) (b : Nat) :
    ∃ t, Fits menu b t ∧ score T rows t = bellman T rows menu b := by
  induction b generalizing rows menu with
  | zero => exact ⟨stop, .stop, rfl⟩
  | succ b ih =>
    rw [bellman_succ]
    rcases best_cases (singleton rows) (forced T rows menu b) menu with h | ⟨q, hq, h⟩
    · exact ⟨stop, .stop, h.symm⟩
    · obtain ⟨l, hl, el⟩ := ih (keep T rows q false) (menu.erase q)
      obtain ⟨r, hr, er⟩ := ih (keep T rows q true) (menu.erase q)
      exact ⟨ask q l r, .ask hq hl hr, by rw [score, el, er, h, forced]⟩

def Optimum (T : Table Q R) (rows : List R) (menu : List Q) (budget n : Nat) : Prop :=
  (∀ t, Fits menu budget t → score T rows t ≤ n) ∧
  (∃ t, Fits menu budget t ∧ score T rows t = n)

theorem bellman_exact (T : Table Q R) (rows : List R) (menu : List Q) (b : Nat) :
    Optimum T rows menu b (bellman T rows menu b) :=
  ⟨fun _ ht => score_le T rows ht, bellman_attained T rows menu b⟩

def ForcedOptimum (T : Table Q R) (rows : List R) (menu : List Q) (b : Nat) (q : Q)
    (n : Nat) : Prop :=
  (∀ l r, Fits menu (b + 1) (ask q l r) → score T rows (ask q l r) ≤ n) ∧
  (∃ l r, Fits menu (b + 1) (ask q l r) ∧ score T rows (ask q l r) = n)

theorem forced_exact (T : Table Q R) (rows : List R) {menu : List Q} (b : Nat)
    {q : Q} (hq : q ∈ menu) :
    ForcedOptimum T rows menu b q (forced T rows menu b q) := by
  constructor
  · intro l r ht
    cases ht with
    | ask _ hl hr => exact Nat.add_le_add (score_le T _ hl) (score_le T _ hr)
  · obtain ⟨l, hl, el⟩ := bellman_attained T (keep T rows q false) (menu.erase q) b
    obtain ⟨r, hr, er⟩ := bellman_attained T (keep T rows q true) (menu.erase q) b
    exact ⟨l, r, .ask hq hl hr, by rw [score, el, er, forced]⟩

end ProbeFork
