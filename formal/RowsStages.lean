import RowsVerify
import RowsReach

/-!
The copy of row x selected by d auxiliary answers z. Answers are indexed
in the order in which bits are introduced. The query ordering is the
one used throughout ProbeFork.Pair.stage.
-/

namespace ProbeFork.Rows

def copy (p : Pair) : (d : Nat) → p.Row → (Fin d → Bool) → (p.stage d).Row
  | 0, x, _ => x
  | d+1, x, z => (copy p d x (fun j => z j.castSucc), z (Fin.last d))

def arm (p : Pair) (a : Bool) : Table p.Query p.Row := if a then p.left else p.right

abbrev AtPrice (p : Pair) (a : Bool) (b : Nat) (x : p.Row) (want : Bool)
    (c : Option Nat) : Prop :=
  letI := p.eqQuery
  Price (arm p a) p.rows (p.special :: p.old) b x want c

abbrev AtDepth (p : Pair) (a : Bool) (b : Nat) (x : p.Row) : Prop :=
  Reachable (arm p a) p.rows (p.special :: p.old) b x

variable {p : Pair} {x : p.Row} {b d : Nat} {a want : Bool} {c : Option Nat}

theorem fresh_stage (he : p.special ∉ p.old) (d : Nat) :
    (p.stage d).special ∉ (p.stage d).old := by
  induction d with
  | zero => exact he
  | succ d ih =>
    change some (p.stage d).special ∉ more (p.stage d).old
    simpa [more] using ih

theorem size_stage (hr : 2 ≤ p.rows.length) (d : Nat) :
    2 ≤ (p.stage d).rows.length := by
  induction d with
  | zero => exact hr
  | succ d ih =>
    change 2 ≤ (expand (p.stage d).rows).length
    rw [expand_length]
    omega

theorem copy_mem (hx : x ∈ p.rows) (z : Fin d → Bool) :
    copy p d x z ∈ (p.stage d).rows := by
  induction d with
  | zero => exact hx
  | succ d ih => exact mem_expand.mpr (ih (fun j => z j.castSucc))

theorem price_stage (he : p.special ∉ p.old) (hr : 2 ≤ p.rows.length)
    (hx : x ∈ p.rows) (z : Fin d → Bool) :
    AtPrice (p.stage d) a (b+d) (copy p d x z) want c ↔ AtPrice p a b x want c := by
  induction d with
  | zero => rfl
  | succ d ih =>
    rw [← ih (fun j => z j.castSucc)]
    letI := (p.stage d).eqQuery
    have h (cap : Nat) := price_lift (T := arm (p.stage d) a) (want := want)
      (n := cap) (b := b+d) (i := z (Fin.last d)) (fresh_stage he d)
      (copy_mem hx (fun j : Fin d => z j.castSucc)) (size_stage hr d)
    have transfer : ∀ (A B : Nat → Prop), (∀ n, A n ↔ B n) →
        ((∀ n, A n ↔ ∃ i, c = some i ∧ i ≤ n) ↔
        (∀ n, B n ↔ ∃ i, c = some i ∧ i ≤ n)) := by
      intro A B ha
      exact ⟨fun p n => (ha n).symm.trans (p n),fun p n => (ha n).trans (p n)⟩
    cases a <;> exact transfer _ _ h

theorem depth_stage (he : p.special ∉ p.old) (hx : x ∈ p.rows) (z : Fin d → Bool) :
    AtDepth (p.stage d) a (b+d) (copy p d x z) ↔ AtDepth p a b x := by
  induction d with
  | zero => rfl
  | succ d ih =>
    rw [← ih (fun j => z j.castSucc)]
    letI := (p.stage d).eqQuery
    have h := reachable_step (T := arm (p.stage d) a) (b := b+d)
      (i := z (Fin.last d)) (fresh_stage he d)
      (copy_mem hx (fun j : Fin d => z j.castSucc))
    cases a <;> exact h

theorem depth_floor (he : p.special ∉ p.old) (hx : x ∈ p.rows)
    (z : Fin d → Bool) (h : AtDepth (p.stage d) a b (copy p d x z)) : d ≤ b := by
  induction d generalizing b with
  | zero => exact Nat.zero_le _
  | succ d ih =>
    letI := (p.stage d).eqQuery
    have hx' := copy_mem hx (fun j : Fin d => z j.castSucc)
    cases b with
    | zero =>
      obtain ⟨qs,_,len,hi⟩ := h
      have empty := List.eq_nil_of_length_eq_zero (Nat.eq_zero_of_le_zero len)
      subst qs
      have no := zero_shares (arm (p.stage d) a) (e := (p.stage d).special)
        (qs := []) (by simp) hx' (z (Fin.last d))
      cases a <;> exact False.elim (no hi)
    | succ b =>
      have h' := reachable_step (T := arm (p.stage d) a) (b := b)
        (i := z (Fin.last d)) (fresh_stage he d) hx'
      apply Nat.succ_le_succ
      apply ih (fun j => z j.castSucc)
      cases a <;> exact h'.mp h

/-- The first attainable budget increases by precisely d. -/
theorem least_depth_stage (he : p.special ∉ p.old) (hx : x ∈ p.rows)
    (z : Fin d → Bool) (yes : AtDepth p a b x)
    (no : ∀ n, AtDepth p a n x → b ≤ n) :
    AtDepth (p.stage d) a (b+d) (copy p d x z) ∧
      ∀ n, AtDepth (p.stage d) a n (copy p d x z) → b+d ≤ n := by
  refine ⟨(depth_stage he hx z).mpr yes,?_⟩
  intro n hn
  have lower := depth_floor he hx z hn
  have h' : AtDepth (p.stage d) a (n-d+d) (copy p d x z) := by
    rw [Nat.sub_add_cancel lower]
    exact hn
  have := no _ ((depth_stage he hx z).mp h')
  omega

end ProbeFork.Rows
