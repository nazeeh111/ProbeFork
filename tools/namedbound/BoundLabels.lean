import BoundSeedNames
import BoundReplay
import RowsStages

/-!
Optimal A policies certify exactly the copies of names 10 and 22 at
every lift. For either specified name, a B policy can certify all copies
of that name together. Distinct choices of the name may need different trees.
-/

namespace ProbeFork.NamedBound.Minimum

open Rows

/-- Remove the added bits in reverse order. -/
def original (p : Pair) : (d : Nat) → (p.stage d).Row → p.Row
  | 0, x => x
  | d+1, x => original p d x.1

theorem original_copy (p : Pair) (d : Nat) (x : p.Row) (z : Fin d → Bool) :
    original p d (copy p d x z) = x := by
  induction d with
  | zero => rfl
  | succ d ih =>
    exact ih (fun j => z j.castSucc)

/-- The flag recording whether the special reading changed is unchanged
by adding a common parity bit. -/
theorem original_color (p : Pair) (d : Nat) (x : (p.stage d).Row) :
    color (p.stage d).left (p.stage d).right (p.stage d).special x =
      color p.left p.right p.special (original p d x) := by
  induction d with
  | zero => rfl
  | succ d ih =>
    letI := (p.stage d).eqQuery
    change (p.stage d).Row × Bool at x
    obtain ⟨v,i⟩ := x
    change color (lift (p.stage d).left (p.stage d).special)
      (lift (p.stage d).right (p.stage d).special) (some (p.stage d).special) (v,i) =
        color p.left p.right p.special (original p d v)
    rw [← ih v]
    cases i <;> simp [color,lift]

private def Required (p : Pair) (b : Nat) (label : p.Row → Bool) : Prop :=
  letI := p.eqQuery
  ∀ x ∈ p.rows, ∀ want, Within p.left p.rows (p.special :: p.old) b x want 0 →
    want = label x

private theorem required (d : Nat) :
    Required (seed.stage d) (d+2+1) (fun x => marked (original seed d x)) := by
  induction d with
  | zero =>
    change ∀ x ∈ population, ∀ want, Within left population menu 3 x want 0 → want = marked x
    exact fun _ hx _ hw => seed_choice hx hw
  | succ d ih =>
    let p := seed.stage d
    letI := p.eqQuery
    have h := all_orders d
    have fresh : p.special ∉ p.old := (List.nodup_cons.mp h.probes).1
    have size : 2 ≤ p.rows.length := by
      rw [h.count]
      have := Nat.two_pow_pos d
      omega
    change ∀ x ∈ expand p.rows, ∀ want,
      Within (lift p.left p.special) (expand p.rows) (some p.special :: more p.old)
        (d+2+1+1) x want 0 → want = marked (original seed d x.1)
    rintro ⟨x,i⟩ hx want choice
    have originalRow := mem_expand.mp hx
    have back := (price_lift (T := p.left) (b := d+2+1) (want := want) (n := 0)
      (i := i) fresh originalRow size).mp choice
    exact ih x originalRow want back

/-- Every optimal success set on A is the same. This also specifies
successes when the added bits are interleaved with ordinary purchases. -/
theorem exact_hits {d : Nat} {tree : Tree (seed.stage d).Query}
    (fit : let p := seed.stage d
           letI := p.eqQuery
           Fits (p.special :: p.old) (d+2+1) tree)
    (top : score (seed.stage d).left (seed.stage d).rows tree = 2*2^d)
    (x : (seed.stage d).Row) (hx : x ∈ (seed.stage d).rows) :
    hit (seed.stage d).left (seed.stage d).rows x tree = marked (original seed d x) := by
  letI := (seed.stage d).eqQuery
  refine required d x hx _ ⟨tree,fit,rfl,?_⟩
  rw [(all_orders d).left.value, top, Nat.sub_zero]
  exact Nat.le_refl _

/-- An entire group of copies can be recovered with one correction. -/
theorem right_copies (d x : Nat) (hx : x = 10 ∨ x = 22) :
    let p := seed.stage d
    letI := p.eqQuery
    ∃ tree, Fits (p.special :: p.old) (d+2+1) tree ∧
      ∀ y ∈ p.rows, original seed d y = x → hit p.right p.rows y tree = true := by
  let p := seed.stage d
  letI := p.eqQuery
  let correction (q : p.Query) := if q = p.special then color left right 5 x else false
  have h := all_orders d
  obtain ⟨tree,fit,top⟩ := h.left.2
  refine ⟨replay correction tree, fits_replay correction fit, ?_⟩
  intro y hy origin
  apply transferable h.named h.distinct hy fit
  · intro q hq
    by_cases eq : q = p.special
    · subst q
      rw [original_color seed d y, origin]
      simp [correction]
      rfl
    · have shared := h.shared q ((List.mem_cons.mp hq).resolve_left eq)
      simp [correction,eq,color,shared]
  · rw [exact_hits fit top y hy, origin, marked]
    exact decide_eq_true hx

end ProbeFork.NamedBound.Minimum
