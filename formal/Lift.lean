import Minimum
import Seeds

/-!
One parity extension. Replace a distinguished probe s by the two shares
(s XOR z, z), where z is an independent fair bit. Iterating this step
implements the masked probe plus one ordinary bit for each extension.
-/

namespace ProbeFork

variable {Q P R S : Type}

def expand : List R → List (R × Bool)
  | [] => []
  | r :: rows => (r,false) :: (r,true) :: expand rows

theorem expand_length (rows : List R) : (expand rows).length = 2 * rows.length := by
  induction rows with
  | nil => rfl
  | cons r rows ih => rw [expand, List.length_cons, List.length_cons, ih,
      List.length_cons, Nat.mul_succ]

theorem expanded_singleton (rows : List R) : singleton (expand rows) = 0 := by
  rw [singleton, expand_length, ite_eq_right]
  omega

/-- Ordinary probes retain their names under some. The new coordinate is none. -/
def more (old : List Q) := none :: old.map some

def share (s : Q) (masked : Bool) : Option Q := if masked then some s else none

variable [DecidableEq Q]

def lift (T : Table Q R) (s : Q) : Table (Option Q) (R × Bool)
  | none, (_, z) => z
  | some q, (r, z) => if q = s then T q r ^^ z else T q r

def sectionRow (T : Table Q R) (s : Q) (masked bit : Bool) (r : R) : R × Bool :=
  (r, if masked then T s r ^^ bit else bit)

theorem keep_old (T : Table Q R) (rows : List R) {s q : Q} (hq : q ≠ s) (i : Bool) :
    keep (lift T s) (expand rows) (some q) i = expand (keep T rows q i) := by
  unfold keep
  induction rows with
  | nil => rfl
  | cons r rows ih => cases h : T q r <;> cases i <;> simp [expand, lift, hq, h] at ih ⊢ <;> exact ih

theorem keep_share (T : Table Q R) (rows : List R) (s : Q) (masked i : Bool) :
    keep (lift T s) (expand rows) (share s masked) i =
    rows.map (sectionRow T s masked i) := by
  unfold keep
  induction rows with
  | nil => rfl
  | cons r rows ih =>
    cases masked <;> cases i <;> cases h : T s r <;>
      simp [expand, share, lift, h, sectionRow] at ih ⊢ <;> exact ih

/-! ## Relabeling an experiment

A row-by-row copy, an injective query renaming and a fixed flip of each
query's bit have no effect on optimal certification. Flipping at a node
just exchanges its two children.
-/

omit [DecidableEq Q] in
theorem best_map (base : Nat) (f : Q → P) (g : P → Nat) (menu : List Q) :
    best base g (menu.map f) = best base (fun q => g (f q)) menu := by
  induction menu with
  | nil => rfl
  | cons q qs ih => rw [List.map_cons, best, best, ih]

variable [DecidableEq P]

theorem map_erase (f : Q → P) (hf : Function.Injective f) (qs : List Q) (q : Q) :
    (qs.map f).erase (f q) = (qs.erase q).map f := by
  induction qs with
  | nil => rfl
  | cons x xs ih =>
    by_cases h : x = q
    · subst x
      simp
    · have h' : f x ≠ f q := fun e => h (hf e)
      simp [h, h', ih]

omit [DecidableEq Q] [DecidableEq P] in
theorem keep_map (T : Table Q R) (U : Table P S) (f : Q → P) (g : R → S) (flip : Q → Bool)
    (h : ∀ q r, U (f q) (g r) = (T q r ^^ flip q)) (rows : List R) (q : Q) (i : Bool) :
    keep U (rows.map g) (f q) i = (keep T rows q (i ^^ flip q)).map g := by
  simp only [keep, List.filter_map, Function.comp_def, h]
  cases i <;> cases flip q <;> simp

theorem bellman_map (T : Table Q R) (U : Table P S) (f : Q → P) (g : R → S)
    (flip : Q → Bool) (hf : Function.Injective f)
    (h : ∀ q r, U (f q) (g r) = (T q r ^^ flip q))
    (rows : List R) (menu : List Q) (b : Nat) :
    bellman U (rows.map g) (menu.map f) b = bellman T rows menu b := by
  induction b generalizing rows menu with
  | zero => simp [bellman, singleton]
  | succ b ih =>
    rw [bellman_succ, bellman_succ, best_map]
    apply best_congr (by simp [singleton])
    intro q _
    rw [forced, forced, keep_map T U f g flip h, keep_map T U f g flip h,
      map_erase f hf, ih, ih]
    cases flip q <;> simp [Nat.add_comm]

/-- After one share the remaining share is a copy of the original distinguished
    probe, possibly with its labels flipped. -/
def relabel (s : Q) (masked : Bool) (q : Q) : Option Q :=
  if q = s then share s (!masked) else some q

theorem relabel_injective (s : Q) (masked : Bool) :
    Function.Injective (relabel s masked) := by
  intro q r h
  by_cases hq : q = s <;> by_cases hr : r = s <;> cases masked <;>
    simp_all [relabel, share]

-- Keep the same decidable equality instance used by the generic Bellman recursion
-- when specializing the query type to Option Q.
abbrev dropQuery (qs : List Q) (q : Q) := qs.erase q

private theorem drop_head (q : Q) (qs : List Q) :
    dropQuery (q :: qs) q = qs := List.erase_cons_head _ _

private theorem drop_next {q r : Q} (h : q ≠ r) (qs : List Q) :
    dropQuery (q :: qs) r = q :: dropQuery qs r :=
  List.erase_cons_tail (by simpa using h)

theorem drop_old (old : List Q) {s q : Q} (hne : q ≠ s) :
    dropQuery (some s :: more old) (some q) = some s :: more (old.erase q) := by
  unfold more
  rw [drop_next (by simpa using Ne.symm hne), drop_next (by simp)]
  exact congrArg (fun us => some s :: none :: us) (map_erase some
    (by intro a b h; exact Option.some.inj h) old q)

theorem relabel_old (old : List Q) (s : Q) (hs : s ∉ old) (masked : Bool) :
    old.map (relabel s masked) = old.map some := by
  apply List.map_congr_left
  intro q hq
  exact ite_eq_right (by intro h; exact hs (h ▸ hq))

theorem relabel_menu (old : List Q) (s : Q) (hs : s ∉ old) (masked : Bool) :
    dropQuery (some s :: more old) (share s masked) =
      (s :: old).map (relabel s masked) := by
  rw [List.map_cons, relabel_old old s hs]
  cases masked
  · change dropQuery (some s :: none :: old.map some) none = _
    rw [drop_next (by simp), drop_head]
    simp [relabel, share]
  · change dropQuery (some s :: none :: old.map some) (some s) = _
    rw [drop_head]
    simp [relabel, share]

def phase (s : Q) (i : Bool) (q : Q) : Bool :=
  if q = s then i else false

theorem section_read (T : Table Q R) (s : Q) (masked i : Bool) (q : Q) (r : R) :
    lift T s (relabel s masked q) (sectionRow T s masked i r) = (T q r ^^ phase s i q) := by
  by_cases h : q = s
  · subst q
    cases masked <;> cases i <;> cases he : T s r <;>
      simp [lift, sectionRow, relabel, share, phase, he]
  · simp [lift, sectionRow, relabel, phase, h]

theorem share_forced (T : Table Q R) (rows : List R) (old : List Q) (s : Q)
    (hs : s ∉ old) (b : Nat) (masked : Bool) :
    forced (lift T s) (expand rows) (some s :: more old) b (share s masked) =
      2 * bellman T rows (s :: old) b := by
  have copy (i : Bool) :
      bellman (lift T s) (keep (lift T s) (expand rows) (share s masked) i)
        (dropQuery (some s :: more old) (share s masked)) b = bellman T rows (s :: old) b := by
    rw [keep_share, relabel_menu old s hs]
    exact bellman_map T _ _ _ (phase s i) (relabel_injective _ _)
      (section_read T s masked i) _ _ _
  rw [forced, copy, copy, Nat.two_mul]

/-- Every adaptive strategy, including arbitrary interleavings of ordinary probes
    with the two shares, is covered by the Bellman recurrence. Buying either share
    first achieves the lower bound. For any ordinary first probe the induction
    hypothesis on the two children supplies the upper bound. -/
theorem bellman_lift (T : Table Q R) (rows : List R) (old : List Q) (s : Q)
    (hs : s ∉ old) (b : Nat) :
    bellman (lift T s) (expand rows) (some s :: more old) (b+1) =
      2 * bellman T rows (s :: old) b := by
  suffices bound : ∀ b : Nat, ∀ rows : List R, ∀ old : List Q, s ∉ old →
      bellman (lift T s) (expand rows) (some s :: more old) (b+1) ≤
        2 * bellman T rows (s :: old) b by
    apply Nat.le_antisymm (bound b rows old hs)
    rw [← share_forced T rows old s hs b true, bellman_succ]
    exact le_best List.mem_cons_self _ _
  intro budget
  induction budget using Nat.strongRecOn with
  | ind budget ih =>
    intro rs qs he
    rw [bellman_succ]
    rcases best_cases (singleton (expand rs))
      (forced (lift T s) (expand rs) (some s :: more qs) budget) (some s :: more qs) with
      h | ⟨q, hq, h⟩
    · rw [h, expanded_singleton]
      exact Nat.zero_le _
    rw [h]
    simp only [more, List.mem_cons, List.mem_map] at hq
    rcases hq with rfl | rfl | ⟨x, hx, rfl⟩
    · exact Nat.le_of_eq (share_forced T rs qs s he _ true)
    · exact Nat.le_of_eq (share_forced T rs qs s he _ false)
    have hne : x ≠ s := fun e => he (e ▸ hx)
    have hx' := drop_old qs hne
    unfold dropQuery at hx'
    rw [forced, hx', keep_old T rs hne, keep_old T rs hne]
    cases budget with
    | zero => simp [bellman, expanded_singleton]
    | succ b =>
      have hse : s ∉ qs.erase x := fun h => he (List.mem_of_mem_erase h)
      have child := ih b (Nat.lt_succ_self b)
      apply Nat.le_trans (Nat.add_le_add (child _ _ hse) (child _ _ hse))
      rw [← Nat.mul_add]
      apply Nat.mul_le_mul_left
      have ht : x ∈ s :: qs := List.mem_cons_of_mem _ hx
      rw [bellman_succ]
      apply Nat.le_trans _ (le_best ht _ _)
      simp [forced, Ne.symm hne]

theorem forced_old (T : Table Q R) (rows : List R) (old : List Q) {s q : Q}
    (hs : s ∉ old) (hne : q ≠ s) (b : Nat) :
    forced (lift T s) (expand rows) (some s :: more old) (b+1) (some q) =
      2 * forced T rows (s :: old) b q := by
  have hd := drop_old old hne
  unfold dropQuery at hd
  have hs' : s ∉ old.erase q := fun h => hs (List.mem_of_mem_erase h)
  rw [forced, hd, keep_old T rows hne, keep_old T rows hne, bellman_lift T _ _ s hs',
    bellman_lift T _ _ s hs', ← Nat.mul_add]
  simp [forced, Ne.symm hne]

end ProbeFork
