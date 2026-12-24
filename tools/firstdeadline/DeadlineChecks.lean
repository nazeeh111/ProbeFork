import DeadlineControl
import BoundMinimum

/-!
The acceptance examples use the raw hypotheses and also apply the
strict bounds to a fully matched family with exact optimal counts.
-/

open ProbeFork ProbeFork.Rows ProbeFork.Deadline

example {Q R : Type} [DecidableEq Q] {T U : Table Q R} {rs : List R}
    {e : Q} {old : List Q} {k : Nat}
    (rows : rs.Nodup) (tests : (e :: old).Nodup)
    (shared : ∀ q ∈ old, T q = U q)
    (left : ∀ x ∈ rs, Isolates T rs (e :: old) x)
    (right : ∀ x ∈ rs, Isolates U rs (e :: old) x)
    (names : ∀ qs, qs.Sublist (e :: old) →
      ∀ x ∈ rs, Isolates T rs qs x ↔ Isolates U rs qs x)
    (laws : ∀ j ≤ k, SameCounts T U rs rs (e :: old) j) :
    let a := bellman T rs (e :: old) (k+1)
    let b := bellman U rs (e :: old) (k+1)
    let g := max (a-b) (b-a)
    0 < g → 2^k + 4*g < rs.length ∧ 3*g < 2 * 2^k ∧ 6*g < rs.length :=
  first_deadline rows tests shared left right names laws

namespace ProbeFork.Deadline.Controls

open NamedBound.Minimum

/-- A positive gap at every matched order. The hypotheses are obtained
from the explicit tables, including the nontrivial named property. -/
theorem positive (d : Nat) :
    let p := seed.stage d
    letI := p.eqQuery
    let qs := p.special :: p.old
    let a := bellman p.left p.rows qs (d+2+1)
    let b := bellman p.right p.rows qs (d+2+1)
    let g := max (a-b) (b-a)
    g = 2^d ∧ 0 < g ∧ 2^(d+2) + 4*g < p.rows.length ∧
      3*g + ones (2^(d+2)-g) ≤ 2 * 2^(d+2) ∧ 6*g + ones (2^(d+2)-g) ≤ p.rows.length := by
  letI := (seed.stage d).eqQuery
  have h := all_orders d
  have check := first_deadline_binary (k := d+2) h.distinct h.probes h.shared
    h.leftFull h.rightFull h.named (fun _ le => h.matched.counts le)
  dsimp only at check ⊢
  have ha := h.left.value
  have hb := h.right.value
  have pos := Nat.two_pow_pos d
  exact ⟨by omega, by omega, check (by omega)⟩

/-- Opening first with column 3 gives another positive instance of
the finite bound. Read the forced values from the checked root vectors. -/
theorem prescribed :
    let x := forced left population NamedBound.Minimum.menu 2 3
    let y := forced right population NamedBound.Minimum.menu 2 3
    let g := max (x-y) (y-x)
    x = 2 ∧ y = 1 ∧ 0 < g ∧ 2^2 + 4*g < population.length ∧
      3*g + ones (2^2-g) ≤ 2 * 2^2 ∧ 6*g + ones (2^2-g) ≤ population.length := by
  have h : Witness left right population NamedBound.Minimum.old 5 2 30 2 1 1 := thirty
  have hx : forced left population NamedBound.Minimum.menu 2 3 = 2 := by
    apply Option.some.inj
    exact congrArg (fun v : List Nat => v[3]?) openings.1
  have hy : forced right population NamedBound.Minimum.menu 2 3 = 1 := by
    apply Option.some.inj
    exact congrArg (fun v : List Nat => v[3]?) openings.2
  have check := forced_first_deadline (k := 2) (q := 3) (by decide) h.distinct h.probes
    h.shared h.leftFull h.rightFull h.named (fun _ le => h.matched.counts le) (by decide)
  intro x y g
  have pos : 0 < g := by unfold g x y; rw [hx,hy]; decide
  exact ⟨hx,hy,pos,check pos⟩

end ProbeFork.Deadline.Controls

#print axioms ProbeFork.Deadline.linked_of_named
#print axioms ProbeFork.Deadline.Linked.comparison
#print axioms ProbeFork.Deadline.Ready.witness
#print axioms ProbeFork.Deadline.sign_flip
#print axioms ProbeFork.Deadline.Discrepancy.sibling
#print axioms ProbeFork.Deadline.charge
#print axioms ProbeFork.Deadline.ones_power
#print axioms ProbeFork.Deadline.ones_add
#print axioms ProbeFork.Deadline.Certificate.sibling
#print axioms ProbeFork.Deadline.Certificate.bounds
#print axioms ProbeFork.Deadline.Ready.last
#print axioms ProbeFork.Deadline.Ready.offshoot
#print axioms ProbeFork.Deadline.Ready.record
#print axioms ProbeFork.Deadline.directional
#print axioms ProbeFork.Deadline.first_deadline_binary
#print axioms ProbeFork.Deadline.first_deadline
#print axioms ProbeFork.Deadline.Ready.prescribed
#print axioms ProbeFork.Deadline.forced_first_deadline
#print axioms ProbeFork.Deadline.Controls.missing_counts
#print axioms ProbeFork.Deadline.Controls.missing_names
#print axioms ProbeFork.Deadline.Controls.digit_test
#print axioms ProbeFork.Deadline.Controls.positive
#print axioms ProbeFork.Deadline.Controls.prescribed
