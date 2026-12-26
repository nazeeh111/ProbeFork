import BatchCapacity

/-!
Three core labels and one extra label realize all four singleton
patterns at cap four. This pinpoints exactly when the per-cell cap
alone changes the local coding threshold.
-/

namespace ProbeFork.Batch
open Bits

variable {n k : Nat} {D : Family n} {s : Bits n}

def smallIndex : Setting → Nat
  | (true,true) => 0
  | (false,false) => 1
  | (false,true) => 2
  | (true,false) => 3

def compact (s : Bits n) (p : Setting) : Counts n := fun x =>
  (if char s x = 1 then 0 else 1) +
  (if phase x = 1 then smallIndex p else 3 - smallIndex p)

theorem small_bound (p : Setting) : smallIndex p ≤ 3 := by
  rcases p with ⟨a,b⟩
  cases a <;> cases b <;> decide

theorem compact_bound (s : Bits n) (p : Setting) : Bounded 4 (compact s p) := by
  intro x
  have := small_bound p
  unfold compact
  split <;> split <;> omega

theorem compact_win (s : Bits n) (p : Setting) : win (compact s p) = win (four s p) := by
  funext x
  rcases p with ⟨a,b⟩
  unfold win four compact
  rcases phase_sign x with h|h <;> rcases char_sign s x with k|k <;>
    cases a <;> cases b <;> rw [h,k] <;> decide

theorem compact_counts (s : Bits n) (p q : Setting) (x : Bits n) :
    mass (compact s p) x - mass (compact s q) x =
      ((smallIndex p : Int) - smallIndex q) * phase x := by
  have := small_bound p
  have := small_bound q
  rcases phase_sign x with h|h <;>
    simp [mass,compact,h] <;> omega

theorem compact_compatible (a : ¬Provided D s) (b : ¬Provided D (flip s)) (p q : Setting) :
    Compatible D (compact s p) (compact s q) := by
  constructor
  · intro m hm y
    have e := project_congr m y (compact_counts s p q)
    rw [project_sub,project_mul,vanish_face hm y,Int.mul_zero] at e
    omega
  · intro m hm y
    rw [compact_win,compact_win]
    exact (four_compatible a b p q).reports m hm y

theorem compact_distinct (a : ¬Provided D s) (b : ¬Provided D (flip s))
    (nonempty : ∃ m, D m) {p q : Setting}
    (same : SameYield (compact s p) (compact s q)) : p = q := by
  apply four_distinct a b nonempty
  intro m hm y
  rw [← compact_win,← compact_win]
  exact same m hm y

theorem capped_alphabet {A : Type} (a : ¬Provided D s) (b : ¬Provided D (flip s))
    (nonempty : ∃ m, D m) (cap : 4 ≤ k) (code : Restricted D k A) :
    ∃ f : Setting → A, ∀ p q, f p = f q → p = q := by
  have hb (p) := (compact_bound s p).mono cap
  obtain ⟨send,h⟩ := code (compact s (false,false)) (hb _)
  refine ⟨fun p => send (compact s p),?_⟩
  intro p q e
  exact compact_distinct a b nonempty <|
    h _ _ (hb p) (hb q) (compact_compatible a b _ _) (compact_compatible a b _ _) e

theorem capped_one_iff (k : Nat) (nonempty : ∃ m, D m) :
    Restricted D k Bool ↔ k ≤ 3 ∨ Cover D := by
  constructor
  · intro code
    by_cases small : k ≤ 3
    · exact .inl small
    refine .inr ?_
    intro m
    apply Classical.byContradiction
    intro miss
    obtain ⟨f,hf⟩ := capped_alphabet (s := m) (fun h => miss (Or.inl h))
      (fun h => miss (Or.inr h)) nonempty (by omega) code
    exact no_injection f hf
  · rintro (small|cover)
    · exact capped_one small nonempty
    · exact (one_suffices cover).restrict k

theorem capped_two (k : Nat) (nonempty : ∃ m, D m) : Restricted D k (Bool × Bool) :=
  (two_suffice nonempty).restrict k

theorem capped_order_iff (k r : Nat) (hi : r ≤ n) :
    Restricted (n := n) (fun m => weight m = r) k Bool ↔ k ≤ 3 ∨ n / 2 ≤ r := by
  rw [capped_one_iff _ (uniform_nonempty hi), ← one_iff (uniform_nonempty hi), half_iff r hi]

end ProbeFork.Batch
