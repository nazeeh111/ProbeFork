import BatchLocal

/-!
A missed complementary pair leaves four possible singleton patterns,
with four different vectors of last-action yields. The response counts
below use the four shifts of the width-(n+3) construction.
-/

namespace ProbeFork.Batch
open Bits

abbrev Setting := Bool × Bool

def shiftIndex : Setting → Nat
  | (true,true) => 0
  | (false,false) => 1
  | (false,true) => 4
  | (true,false) => 5

def sign (b : Bool) : Int := if b then -1 else 1

variable {n : Nat} {D : Family n} {s : Bits n}

def four (s : Bits n) (p : Setting) : Counts n := fun x =>
  (if char s x = 1 then 0 else 1) +
  (if phase x = 1 then shiftIndex p else 5 - shiftIndex p)

theorem shift_le (p : Setting) : shiftIndex p ≤ 5 := by
  rcases p with ⟨a,b⟩
  cases a <;> cases b <;> decide

theorem four_bound (s x : Bits n) (p : Setting) : four s p x ≤ 6 := by
  have := shift_le p
  unfold four
  split <;> split <;> omega

theorem four_counts (s : Bits n) (p q : Setting) (x : Bits n) :
    mass (four s p) x - mass (four s q) x =
      ((shiftIndex p : Int) - shiftIndex q) * phase x := by
  have := shift_le p
  have := shift_le q
  rcases phase_sign x with h|h <;>
    simp [mass,four,h] <;> omega

theorem four_expansion (s : Bits n) (p : Setting) (x : Bits n) :
    4 * win (four s p) x =
      1 + sign p.1 * char s x + sign p.2 * char (flip s) x +
        (sign p.1 * sign p.2) * phase x := by
  rcases p with ⟨a,b⟩
  unfold win four
  rw [← product_char s]
  rcases char_sign s x with h|h <;> rcases char_sign (flip s) x with k|k <;>
    cases a <;> cases b <;> rw [h,k] <;> decide

theorem four_faces (s : Bits n) (p q : Setting) : Faces (four s p) (four s q) := by
  intro m hm y
  have e := project_congr m y (four_counts s p q)
  rw [project_sub,project_mul,vanish_face hm y,Int.mul_zero] at e
  omega

/-- Uniformity on every requested mask requires just one missing
coordinate in each of the two groups. -/
theorem four_uniform {m : Bits n} (a : ¬sub s m) (b : ¬sub (flip s) m)
    (p : Setting) (y : Bits n) :
    4 * project m y (win (four s p)) = project m y (fun _ => 1) := by
  have e := project_congr m y (four_expansion s p)
  have miss : ¬sub (uniform true n) m := fun h => a (sub_all h)
  rw [project_mul,project_add,project_add,project_add,
    project_mul,project_mul,project_mul,
    vanish_char a y,vanish_char b y,vanish_phase miss y] at e
  simpa using e

theorem four_compatible (a : ¬Provided D s) (b : ¬Provided D (flip s)) (p q : Setting) :
    Compatible D (four s p) (four s q) := by
  refine ⟨four_faces _ _ _, ?_⟩
  intro m hm y
  have l : ¬sub s m := fun h => a ⟨m,hm,h⟩
  have r : ¬sub (flip s) m := fun h => b ⟨m,hm,h⟩
  have := four_uniform l r p y
  have := four_uniform l r q y
  omega

theorem four_present (a : ¬Provided D s) (b : ¬Provided D (flip s))
    (nonempty : ∃ m, D m) (p : Setting) : ∃ x, four s p x = 1 := by
  apply winner_present
  obtain ⟨m,hm⟩ := nonempty
  have l : ¬sub s m := fun h => a ⟨m,hm,h⟩
  have r : ¬sub (flip s) m := fun h => b ⟨m,hm,h⟩
  have e := four_uniform l r p (uniform false n)
  have z := project_constant m (uniform false n)
  intro h
  have hw := (sum_zero_iff (win_nonneg _)).mp h
  rw [funext hw, project_zero] at e
  omega

theorem four_targets (s : Bits n) (p : Setting) (x : Bits n) :
    four s p x = 1 ↔ char s x = sign p.1 ∧ char (flip s) x = sign p.2 := by
  rcases p with ⟨a,b⟩
  unfold four
  rw [← product_char s]
  rcases char_sign s x with h|h <;> rcases char_sign (flip s) x with k|k <;>
    cases a <;> cases b <;> rw [h,k] <;> decide

private theorem sign_injective {b c : Bool} (h : sign b = sign c) : b = c := by
  cases b <;> cases c <;> first | rfl | contradiction

theorem exclusive {p q : Setting} {x : Bits n}
    (hp : four s p x = 1) (hq : four s q x = 1) : p = q := by
  obtain ⟨a,b⟩ := (four_targets s p x).mp hp
  obtain ⟨c,d⟩ := (four_targets s q x).mp hq
  exact Prod.ext (sign_injective (a.symm.trans c)) (sign_injective (b.symm.trans d))

/-- If the last yields agree, the indicator difference alternates across
every edge. Equality in just one cell then forces identity everywhere. -/
theorem same_from_cell {u v : Counts n} (y : SameYield u v)
    {x : Bits n} (same : win u x = win v x) : win u = win v := by
  let hist (w : Counts n) : Counts n := fun z => if w z = 1 then 1 else 0
  have eq (w : Counts n) : mass (hist w) = win w := by
    funext z
    simp only [hist,mass,win]
    split <;> rfl
  have f : Faces (hist u) (hist v) := by
    intro m hm t
    rw [eq,eq,y m hm]
  rw [← eq,← eq] at same ⊢
  have e := f.shift x
  unfold mass at same
  have : offset (hist u) = offset (hist v) := by
    rcases phase_sign x with h|h <;> simp only [h,Int.neg_mul,Int.one_mul] at e <;> omega
  rw [f.ext this]

/-- Each of the four settings requires a separate symbol to specify
every final yield, even with both kinds of statistics held fixed. -/
theorem four_distinct (a : ¬Provided D s) (b : ¬Provided D (flip s))
    (nonempty : ∃ m, D m) {p q : Setting} (same : SameYield (four s p) (four s q)) :
    p = q := by
  let r : Setting := (!p.1, !q.2)
  obtain ⟨z,hz⟩ := four_present a b nonempty r
  have missp : four s p z ≠ 1 := by
    intro h
    have e : p.1 = !p.1 := congrArg Prod.fst (exclusive h hz)
    cases e' : p.1 <;> simp [e'] at e
  have missq : four s q z ≠ 1 := by
    intro h
    have e : q.2 = !q.2 := congrArg Prod.snd (exclusive h hz)
    cases e' : q.2 <;> simp [e'] at e
  have both := same_from_cell same (x := z) (by simp [win,missp,missq])
  obtain ⟨x,hp⟩ := four_present a b nonempty p
  have e := congrFun both x
  simp [win,hp] at e
  exact exclusive hp e

theorem required_alphabet {A : Type} (a : ¬Provided D s) (b : ¬Provided D (flip s))
    (nonempty : ∃ m, D m) (code : Sufficient D A) :
    ∃ f : Setting → A, ∀ p q, f p = f q → p = q := by
  let anchor := four s (false,false)
  obtain ⟨send,hs⟩ := code anchor
  refine ⟨fun p => send (four s p), ?_⟩
  intro p q e
  apply four_distinct a b nonempty
  exact hs (four s p) (four s q) (four_compatible a b _ _) (four_compatible a b _ _) e

theorem no_injection (f : Setting → Bool) (hf : ∀ p q, f p = f q → p = q) : False := by
  have h₁ : f (false,false) ≠ f (true,false) := fun e => by
    have := hf _ _ e
    contradiction
  have h₂ : f (false,false) ≠ f (false,true) := fun e => by
    have := hf _ _ e
    contradiction
  have h₃ : f (true,false) ≠ f (false,true) := fun e => by
    have := hf _ _ e
    contradiction
  cases e₁ : f (false,false) <;> cases e₂ : f (true,false) <;>
    cases e₃ : f (false,true) <;> simp [e₁,e₂,e₃] at *

theorem no_one {s : Bits n} (a : ¬Provided D s) (b : ¬Provided D (flip s))
    (nonempty : ∃ m, D m) : ¬Sufficient D Bool := by
  intro code
  obtain ⟨f,hf⟩ := required_alphabet a b nonempty code
  exact no_injection f hf

theorem no_three_symbols {s : Bits n} (a : ¬Provided D s) (b : ¬Provided D (flip s))
    (nonempty : ∃ m, D m) : ¬Sufficient D (Fin 3) := by
  intro code
  obtain ⟨f,hf⟩ := required_alphabet a b nonempty code
  have pigeon : ∀ x y z w : Fin 3, x = y ∨ x = z ∨ x = w ∨ y = z ∨ y = w ∨ z = w := by
    decide +kernel
  have c := pigeon (f (false,false)) (f (true,false)) (f (false,true)) (f (true,true))
  rcases c with e|e|e|e|e|e <;> have := hf _ _ e <;> contradiction

/-- The sharp one-bit condition for arbitrary families. -/
theorem one_iff (nonempty : ∃ m, D m) : Sufficient D Bool ↔ Cover D := by
  constructor
  · intro code m
    apply Classical.byContradiction
    intro miss
    exact no_one (s := m) (fun h => miss (Or.inl h)) (fun h => miss (Or.inr h)) nonempty code
  · exact one_suffices

theorem supplied_iff {r : Nat} (hi : r ≤ n) (s : Bits n) :
    Provided (fun m => weight m = r) s ↔ weight s ≤ r := by
  constructor
  · rintro ⟨t,h,st⟩
    have := sub_weight st
    omega
  · exact fun lo => extend_mask s r lo hi

theorem weight_empty (n : Nat) : weight (uniform false n) = 0 := by
  induction n <;> simp [uniform,weight, *]

theorem uniform_nonempty {r : Nat} (hi : r ≤ n) : ∃ m : Bits n, weight m = r := by
  obtain ⟨t,e,_⟩ := extend_mask (uniform false n) r (by simp [weight_empty]) hi
  exact ⟨t,e⟩

/-- At the indicated uniform order, no smaller positive alphabet suffices
in general than two bits below half the batch. -/
theorem half_iff (r : Nat) (hi : r ≤ n) :
    Sufficient (n := n) (fun m => weight m = r) Bool ↔ n / 2 ≤ r := by
  rw [one_iff (uniform_nonempty hi)]
  constructor
  · intro cover
    obtain ⟨s,e⟩ := uniform_nonempty (show n/2 ≤ n by omega)
    have f := weight_flip s
    rcases cover s with h | h <;> rw [supplied_iff hi] at h <;> omega
  · exact fun lo => half_cover r lo hi

theorem no_bits_iff (r : Nat) (hi : r < n) :
    Sufficient (n := n) (fun m => weight m = r) Unit ↔ r+1 = n := by
  rw [zero_iff]
  constructor
  · intro all
    obtain ⟨s,e⟩ := uniform_nonempty (show n-1 ≤ n by omega)
    have h := (supplied_iff (Nat.le_of_lt hi) s).mp (all s (by unfold Face; omega))
    omega
  · intro r_eq m hm
    exact (supplied_iff (Nat.le_of_lt hi) m).mpr (by unfold Face at hm; omega)

end ProbeFork.Batch
