import DeadlineWitness

/-!
Start at the sibling of a subtree with a differing word. The changed rows
must cover the possible prefixes one per slot. When an unchanged row is
present the inequality is strict. Each unit by which the changed count falls
short of twice the slot count is recovered by the complemented menu.
-/

namespace ProbeFork.Deadline

open Rows

/-- h is the number of one-purchase prefixes, f and u are the changed and
unchanged counts, c is the complemented menu's optimal score. -/
structure Charge (h f u c : Nat) : Prop where
  covered : h ≤ f
  strict : 0 < u → h < f
  recovered : 2*h ≤ c + f

theorem Charge.add {h₀ h₁ f₀ f₁ u₀ u₁ c₀ c₁ c : Nat}
    (l : Charge h₀ f₀ u₀ c₀) (r : Charge h₁ f₁ u₁ c₁) (top : c₀ + c₁ ≤ c) :
    Charge (h₀+h₁) (f₀+f₁) (u₀+u₁) c := by
  obtain ⟨_,_,_⟩ := l
  obtain ⟨_,_,_⟩ := r
  constructor <;> omega

variable {Q R : Type} {f : R → Bool} {xs ys zs : List R}

/-- A differing one-test split with just one changed row has no unchanged
rows. On the surplus side, U has no changed row. On the deficit side, T
has none. Either side containing an unchanged row would violate mixedness. -/
private theorem single_pair {x₀ x₁ y₀ y₁ z₀ z₁ : List R}
    (l : Cell f x₀ y₀ z₀) (r : Cell f x₁ y₁ z₁)
    (size : x₀.length + x₁.length = y₀.length + y₁.length)
    (diff : x₀.length ≠ y₀.length ∨ x₁.length ≠ y₁.length) :
    1 ≤ tally f x₀ true + tally f x₁ true ∧
    (tally f x₀ true + tally f x₁ true = 1 → tally f x₀ false + tally f x₁ false = 0) := by
  have lx := tally_total f x₀
  have ly := tally_total f y₀
  have rx := tally_total f x₁
  have ry := tally_total f y₁
  have sl := l.fixed
  have sr := r.fixed
  have ml := l.mixed
  have mr := r.mixed
  omega

variable [DecidableEq Q] {T U V : Table Q R} {menu : List Q} {q : Q} {k : Nat}

private theorem last_charge (h : Ready T U V f xs ys zs menu 0) (hq : q ∈ menu)
    (i : Bool) (ne : (keep T xs q i).length ≠ (keep U ys q i).length) :
    Charge 1 (tally f xs true) (tally f xs false) (bellman V zs menu 1) := by
  have size := h.sizes
  rw [length_split T xs q, length_split U ys q] at size
  have info := single_pair (h.linked.after hq false).here (h.linked.after hq true).here
    size (by cases i; exact .inl ne; exact .inr ne)
  rw [← tally_split T q f xs true, ← tally_split T q f xs false] at info
  refine ⟨info.1, by omega, ?_⟩
  by_cases many : 2 ≤ tally f xs true
  · omega
  have := tally_total f xs
  have one := h.linked.here.reversed (by omega) info.1
  have win : singleton zs ≤ bellman V zs menu 1 := score_le V zs (t := .stop) .stop
  rw [singleton, ite_eq_left one] at win
  omega

/-- An unequal word fixes a continuation. After either answer to its first
test the remaining word again differs in count. Recursion charges each
branch separately, with a legal common first choice for V. -/
theorem charge (h : Ready T U V f xs ys zs menu k)
    (w : Discrepancy T U xs ys menu (k+1)) :
    Charge (2^k) (tally f xs true) (tally f xs false) (bellman V zs menu (k+1)) := by
  induction k generalizing xs ys zs menu with
  | zero =>
    obtain ⟨path,hp,len,ne⟩ := w
    cases path with
    | nil => cases len
    | cons a tail =>
      obtain ⟨q,i⟩ := a
      have empty : tail = [] := List.eq_nil_of_length_eq_zero (Nat.succ.inj len)
      subst tail
      exact last_charge h hp.1 i ne
  | succ k ih =>
    obtain ⟨path,hp,len,ne⟩ := w
    cases path with
    | nil => cases len
    | cons a tail =>
      obtain ⟨q,i⟩ := a
      have hq : q ∈ menu := hp.1
      have diff : Discrepancy T U (keep T xs q i) (keep U ys q i) (menu.erase q) (k+1) :=
        ⟨tail,hp.2,Nat.succ.inj len,ne⟩
      have each (j : Bool) := ih (h.after hq j)
        (diff.sibling (h.counts (k+1) (Nat.le_refl _)) j)
      rw [Nat.pow_succ,Nat.mul_two,tally_split T q f xs true,tally_split T q f xs false]
      exact (each false).add (each true) (forced_upper V zs (k+1) hq)

end ProbeFork.Deadline
