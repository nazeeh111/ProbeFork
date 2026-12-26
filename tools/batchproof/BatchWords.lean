import Std

/-!
Binary readings and their margins. The same type indexes subsets by their
indicator words. All sums are integers, including signed intermediate ones.
-/

namespace ProbeFork.Batch

/-- Exactly `n` binary entries, in the same order throughout. -/
inductive Bits : Nat → Type where
  | nil : Bits 0
  | cons (b : Bool) (xs : Bits n) : Bits (n+1)

open Bits

abbrev Signal (n : Nat) := Bits n → Int
abbrev Family (n : Nat) := Bits n → Prop

def uniform (b : Bool) : (n : Nat) → Bits n
  | 0 => nil
  | n+1 => cons b (uniform b n)

def flip : {n : Nat} → Bits n → Bits n
  | 0, nil => nil
  | _+1, cons b xs => cons (!b) (flip xs)

def weight : {n : Nat} → Bits n → Nat
  | 0, nil => 0
  | _+1, cons false xs => weight xs
  | _+1, cons true xs => weight xs + 1

/-- Every bit selected by `s` also occurs in `t`. -/
def sub : {n : Nat} → Bits n → Bits n → Prop
  | 0, nil, nil => True
  | _+1, cons false s, cons _ t => sub s t
  | _+1, cons true s, cons b t => b = true ∧ sub s t

def phase : {n : Nat} → Bits n → Int
  | 0, nil => 1
  | _+1, cons false xs => phase xs
  | _+1, cons true xs => -phase xs

/-- Sum over the cube. -/
def total : {n : Nat} → Signal n → Int
  | 0, f => f nil
  | _+1, f => total (fun x => f (cons false x)) + total (fun x => f (cons true x))

/-- Project `f` onto exactly the selected indices and look up the cell
for the supplied answers. Entries at unselected positions are ignored. -/
def project : {n : Nat} → Bits n → Bits n → Signal n → Int
  | 0, nil, nil, f => f nil
  | _+1, cons true m, cons b y, f => project m y (fun x => f (cons b x))
  | _+1, cons false m, cons _ y, f =>
    project m y (fun x => f (cons false x) + f (cons true x))

def Vanish {n : Nat} (m : Bits n) (f : Signal n) : Prop := ∀ y, project m y f = 0

/-- Subsets obtainable by summing out positions from a reported set. -/
def Provided {n : Nat} (D : Family n) (m : Bits n) : Prop :=
  ∃ t, D t ∧ sub m t

/-- Every complementary pair contains at least one available margin. -/
def Cover {n : Nat} (D : Family n) : Prop :=
  ∀ m, Provided D m ∨ Provided D (flip m)

variable {n : Nat}

theorem weight_le (m : Bits n) : weight m ≤ n := by
  induction m with
  | nil => exact Nat.le_refl 0
  | cons b m ih => cases b <;> simp [weight] <;> omega

theorem weight_flip (m : Bits n) : weight m + weight (flip m) = n := by
  induction m with
  | nil => rfl
  | cons b m ih => cases b <;> simp [flip, weight] <;> omega

theorem sub_self (m : Bits n) : sub m m := by
  induction m with
  | nil => trivial
  | cons b m ih => cases b <;> simp [sub, ih]

theorem extend_mask (m : Bits n) (r : Nat) (lo : weight m ≤ r) (hi : r ≤ n) :
    ∃ t, weight t = r ∧ sub m t := by
  induction m generalizing r with
  | nil => exact ⟨nil, by simp [weight]; omega, by trivial⟩
  | @cons n b m ih =>
    cases b with
    | true =>
      simp [weight] at lo
      obtain ⟨t, ht, he⟩ := ih (r-1) (by omega) (by omega)
      exact ⟨cons true t, by simp [weight, ht]; omega, by simp [sub, he]⟩
    | false =>
      simp [weight] at lo
      by_cases p : r ≤ n
      · obtain ⟨t, ht, he⟩ := ih r lo p
        exact ⟨cons false t, ht, he⟩
      · obtain ⟨t, ht, he⟩ := ih (r-1) (by have := weight_le m; omega) (by omega)
        exact ⟨cons true t, by simp [weight, ht]; omega, he⟩

theorem half_cover (r : Nat) (lo : n / 2 ≤ r) (hi : r ≤ n) :
    Cover (n := n) (fun m => weight m = r) := by
  intro m
  by_cases p : weight m ≤ r
  · exact Or.inl (extend_mask m r p hi)
  · have := weight_flip m
    exact Or.inr (extend_mask (flip m) r (by omega) hi)

theorem phase_sign (x : Bits n) : phase x = 1 ∨ phase x = -1 := by
  induction x with
  | nil => exact .inl rfl
  | cons b x ih => cases b <;> simp [phase] <;> omega

theorem project_full (x : Bits n) (f : Signal n) :
    project (uniform true n) x f = f x := by
  induction x with
  | nil => rfl
  | cons b x ih => exact ih _

theorem project_add (m x : Bits n) (f g : Signal n) :
    project m x (fun y => f y + g y) = project m x f + project m x g := by
  induction m with
  | nil => cases x; rfl
  | cons b m ih =>
    cases x with
    | cons a x =>
      cases b with
      | true => exact ih x _ _
      | false =>
        rw [project, project, project, ← ih]
        congr 1
        funext y
        omega

theorem project_sub (m x : Bits n) (f g : Signal n) :
    project m x (fun y => f y - g y) = project m x f - project m x g := by
  induction m with
  | nil => cases x; rfl
  | cons b m ih =>
    cases x with
    | cons a x =>
      cases b with
      | true => exact ih x _ _
      | false =>
        rw [project, project, project, ← ih]
        congr 1
        funext y
        omega

theorem project_none (x : Bits n) (f : Signal n) :
    project (uniform false n) x f = total f := by
  induction x with
  | nil => rfl
  | cons b x ih => rw [uniform,project,project_add,total,ih,ih]

theorem vanish_add {m : Bits n} {f g : Signal n} (hf : Vanish m f) (hg : Vanish m g) :
    Vanish m (fun x => f x + g x) := by
  intro y
  rw [project_add, hf, hg, Int.add_zero]

theorem vanish_slice {m : Bits n} {f : Signal (n+1)}
    (hf : Vanish (cons true m) f) (b : Bool) :
    Vanish m (fun x => f (cons b x)) := by
  intro y
  exact hf (cons b y)

theorem vanish_sum {m : Bits n} {f : Signal (n+1)}
    (hf : Vanish (cons false m) f) :
    Vanish m (fun x => f (cons false x) + f (cons true x)) := by
  intro y
  exact hf (cons false y)

theorem vanish_of_sub {m t : Bits n} {f : Signal n}
    (ht : Vanish t f) (hm : sub m t) : Vanish m f := by
  induction m with
  | nil => cases t; exact ht
  | cons b m ih =>
    cases t with
    | cons c t =>
      cases b <;> cases c
      · have h := ih (vanish_sum ht) hm
        intro y
        cases y
        exact h _
      · have h := vanish_add (ih (vanish_slice ht false) hm) (ih (vanish_slice ht true) hm)
        intro y
        cases y
        exact h _
      · simp [sub] at hm
      · intro y
        cases y with
        | cons a y =>
          exact ih (vanish_slice ht a) hm.2 y

theorem total_add (f g : Signal n) :
    total (fun y => f y + g y) = total f + total g := by
  rw [← project_none (uniform false n), project_add, project_none, project_none]

theorem total_sub (f g : Signal n) :
    total (fun y => f y - g y) = total f - total g := by
  rw [← project_none (uniform false n), project_sub, project_none, project_none]

theorem total_nonneg {f : Signal n} (hf : ∀ x, 0 ≤ f x) : 0 ≤ total f := by
  induction n with
  | zero => exact hf nil
  | succ n ih =>
    exact Int.add_nonneg (ih (fun x => hf (cons false x))) (ih (fun x => hf (cons true x)))

theorem sum_zero_iff {f : Signal n} (hf : ∀ x, 0 ≤ f x) :
    total f = 0 ↔ ∀ x, f x = 0 := by
  induction n with
  | zero =>
    constructor
    · intro h x
      cases x
      exact h
    · exact fun h => h nil
  | succ n ih =>
    rw [total]
    have ha := fun x => hf (cons false x)
    have hb := fun x => hf (cons true x)
    constructor
    · intro h x
      have := total_nonneg ha
      have := total_nonneg hb
      cases x with
      | cons b x =>
        cases b
        · exact (ih ha).mp (by omega) x
        · exact (ih hb).mp (by omega) x
    · intro h
      rw [(ih ha).mpr (fun x => h _), (ih hb).mpr (fun x => h _), Int.add_zero]

end ProbeFork.Batch
