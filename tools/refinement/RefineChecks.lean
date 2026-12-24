import RefineBound
import BoundMinimum

/-!
Apply the theorem to the original predicates, a family with nonzero
gaps, and a common prescribed opening. The independent negative table
keeps all the hypotheses except agreement on the named successes.
-/

namespace ProbeFork.Refinement.Controls

open Rows Deadline

/-- Unpack every assumption. The conclusion uses truncated subtraction,
which is equivalent to the addition-only form for natural counts. -/
theorem contract {Q R : Type} [DecidableEq Q] {T U : Table Q R} {rs : List R}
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
    8*g - 2^k ≤ rs.length := by
  intro a b g
  have main : 8*g ≤ rs.length + 2^k :=
    finite_refinement rows tests shared left right names laws
  omega

section Family

open NamedBound.Minimum

/-- Both orientations of a positive gap at every lifted order. -/
theorem lifted (d : Nat) :
    let p := seed.stage d
    letI := p.eqQuery
    let tests := p.special :: p.old
    let a := bellman p.left p.rows tests (d+2+1)
    let b := bellman p.right p.rows tests (d+2+1)
    let g := max (a-b) (b-a)
    g = 2^d ∧ 0 < g ∧ 8*g ≤ p.rows.length + 2^(d+2) ∧
      8 * max (b-a) (a-b) ≤ p.rows.length + 2^(d+2) := by
  letI := (seed.stage d).eqQuery
  have h := all_orders d
  have forward := finite_refinement (k := d+2) h.distinct h.probes
    h.shared h.leftFull h.rightFull h.named (fun _ le => h.matched.counts le)
  have reverse := finite_refinement (k := d+2) h.distinct h.probes
    (SharedSymm h.shared) h.rightFull h.leftFull h.named.symm
    (fun _ le path hp len => (h.matched.counts le path hp len).symm)
  dsimp only at forward reverse ⊢
  have leftValue := h.left.value
  have rightValue := h.right.value
  have positive := Nat.two_pow_pos d
  exact ⟨by omega, by omega, forward, reverse⟩

/-- Column 3 first, with two remaining purchases on the original seed. -/
theorem prescribed :
    let x := forced left population NamedBound.Minimum.menu 2 3
    let y := forced right population NamedBound.Minimum.menu 2 3
    x = 2 ∧ y = 1 ∧ 8 * max (x-y) (y-x) ≤ population.length + 2^2 := by
  have h : Witness left right population NamedBound.Minimum.old 5 2 30 2 1 1 := thirty
  refine ⟨?_,?_,forced_refinement (k := 2) (q := 3) (by decide) h.distinct h.probes
    h.shared h.leftFull h.rightFull h.named (fun _ le => h.matched.counts le) (by decide)⟩
  · apply Option.some.inj
    exact congrArg (fun v : List Nat => v[3]?) openings.1
  · apply Option.some.inj
    exact congrArg (fun v : List Nat => v[3]?) openings.2

end Family

/-- This is a test of integer constraints, without claiming realizability.
The earlier binary bounds permit K=16, N=62, g=10. -/
theorem arithmetic :
    16 + 4*10 < 62 ∧ ones (16-10) = 2 ∧ 3*10 + ones (16-10) ≤ 2*16 ∧
      6*10 + ones (16-10) ≤ 62 ∧ ¬ (8*10 ≤ 62+16) := by
  decide +kernel

def names := List.range 16
def ordinary := [0,1,2,3]
def tests := 4 :: ordinary

def table (mask : Nat) : Table Nat Nat :=
  fun q x => if q = 4 then mask.testBit x else x.testBit q

def a := table 7905
def b := table 27030

set_option maxHeartbeats 2000000 in
/-- Four ordinary bits identify the rows. Both tables match through order
two, but only A isolates row zero with the three tests 4, 2 and 3. -/
theorem missing_names :
    names.Nodup ∧ tests.Nodup ∧ Shared a b ordinary ∧
    Full a names tests ∧ Full b names tests ∧
    (∀ j ≤ 2, SameCounts a b names names tests j) ∧ ¬ Named a b names tests ∧
    bellman a names tests 3 = 4 ∧ bellman b names tests 3 = 0 ∧
    names.length + 2^2 < 8 * (bellman a names tests 3 - bellman b names tests 3) := by
  have common : Shared a b ordinary := by
    intro q hq
    have ne : q ≠ 4 := fun he => (by decide : 4 ∉ ordinary) (he ▸ hq)
    funext x
    simp [a,b,table,ne]
  have singles : ∀ q ∈ tests, ∀ i : Bool,
      (keep a names q i).length = (keep b names q i).length := by
    decide +kernel
  have pairs : ∀ q ∈ tests, ∀ r ∈ tests, ∀ i j : Bool,
      (keep a (keep a names q i) r j).length = (keep b (keep b names q i) r j).length := by
    decide +kernel
  have counts : ∀ j ≤ 2, SameCounts a b names names tests j := by
    intro j hj path hp len
    match path with
    | [] => rfl
    | [(q,i)] => exact singles q hp.1 i
    | [(q,i),(r,u)] => exact pairs q hp.1 r (List.mem_of_mem_erase hp.2.1) i u
    | _ :: _ :: _ :: _ => simp only [List.length_cons] at len; omega
  have unlike : ¬ Named a b names tests := by
    intro hn
    have yes : 0 ∈ flags a names [4,2,3] := by decide +kernel
    have no : 0 ∉ flags b names [4,2,3] := by decide +kernel
    obtain ⟨hx,hit⟩ := (flags_mem List.nodup_range).mp yes
    exact no ((flags_mem List.nodup_range).mpr ⟨hx,(hn [4,2,3] (by decide) 0 hx).mp hit⟩)
  have x : bellman a names tests 3 = 4 := by decide +kernel
  have y : bellman b names tests 3 = 0 := by decide +kernel
  exact ⟨List.nodup_range, by decide, common,
    full_by_flags List.nodup_range (by decide +kernel),
    full_by_flags List.nodup_range (by decide +kernel),
    counts, unlike, x, y, by rw [x,y]; decide +kernel⟩

end ProbeFork.Refinement.Controls

#print axioms ProbeFork.Refinement.Trace.root
#print axioms ProbeFork.Refinement.Trace.after
#print axioms ProbeFork.Refinement.Trace.surplus
#print axioms ProbeFork.Refinement.Trace.between
#print axioms ProbeFork.Refinement.Trace.isolating_test
#print axioms ProbeFork.Refinement.Trace.recover
#print axioms ProbeFork.Refinement.Trace.last
#print axioms ProbeFork.Refinement.Trace.charge
#print axioms ProbeFork.Refinement.last_loss
#print axioms ProbeFork.Refinement.Trace.offshoot
#print axioms ProbeFork.Refinement.branches
#print axioms ProbeFork.Refinement.Trace.estimate
#print axioms ProbeFork.Refinement.Trace.prescribed
#print axioms ProbeFork.Refinement.prepare
#print axioms ProbeFork.Refinement.directional
#print axioms ProbeFork.Refinement.finite_refinement
#print axioms ProbeFork.Refinement.squeeze
#print axioms ProbeFork.Refinement.forced_refinement
#print axioms ProbeFork.Refinement.Controls.contract
#print axioms ProbeFork.Refinement.Controls.lifted
#print axioms ProbeFork.Refinement.Controls.prescribed
#print axioms ProbeFork.Refinement.Controls.arithmetic
#print axioms ProbeFork.Refinement.Controls.missing_names
