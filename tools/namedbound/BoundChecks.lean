import BoundHorizon
import BoundMinimumPrior
import BoundPrior
import BoundOpposite

/-!
The acceptance checks spell out the paper hypotheses and target
inequalities at the public interface. The finite controls use kernel reduction.
-/

open ProbeFork ProbeFork.Rows ProbeFork.NamedBound

section Contracts

variable {Q R : Type} [DecidableEq Q] {T U : Table Q R} {rs : List R}
  {menu changed old : List Q} {e : Q} {b d k : Nat}

example (hr : rs.Nodup)
    (named : ∀ qs, qs.Sublist menu → ∀ x ∈ rs, Isolates T rs qs x ↔ Isolates U rs qs x)
    (same : ∀ q ∈ menu, q ∉ changed → ∀ x ∈ rs, T q x = U q x)
    (card : changed.length ≤ d) :
    let a := bellman T rs menu b
    let c := bellman U rs menu b
    a ≤ 2^d * c ∧ c ≤ 2^d * a ∧ 2^d * max (a-c) (c-a) ≤ (2^d-1)*rs.length :=
  replacements hr named same card b

example (hr : rs.Nodup) (names : Named T U rs (e :: old)) (same : Shared T U old) :
    let a := bellman T rs (e :: old) b
    let c := bellman U rs (e :: old) b
    2 * max (a-c) (c-a) ≤ rs.length :=
  (one_replacement hr names same b).2.2

example (hr : rs.Nodup) (names : Named T U rs menu)
    (same : OutsideEqual T U rs menu changed) (card : changed.length ≤ d)
    (ht : Resolves T rs menu) (hu : Resolves U rs menu)
    (laws : ∀ j ≤ k, SameCounts T U rs rs menu j) :
    let a := bellman T rs menu (k+1)
    let c := bellman U rs menu (k+1)
    (4*2^d-3) * max (a-c) (c-a) ≤ (2^d-1) * rs.length :=
  short_replacements hr names same card ht hu laws

example (hr : rs.Nodup) (names : Named T U rs (e :: old)) (same : Shared T U old)
    (ht : Resolves T rs (e :: old)) (hu : Resolves U rs (e :: old))
    (matching : Matched T U rs (e :: old) k) :
    let a := bellman T rs (e :: old) (k+1)
    let c := bellman U rs (e :: old) (k+1)
    5 * max (a-c) (c-a) ≤ rs.length :=
  short_one hr names same ht hu matching

open Lean.Grind Std in
example {M : Type} [NatModule M] [LE M] [IsLinearOrder M] [OrderedAdd M]
    (hr : rs.Nodup) (names : Named T U rs menu)
    (same : OutsideEqual T U rs menu changed) (card : changed.length ≤ d)
    (w : R → M) (hw : ∀ x ∈ rs, 0 ≤ w x) :
    ∃ a c, WeightedOptimum T rs w menu b a ∧ WeightedOptimum U rs w menu b c ∧
      a ≤ (2^d : Nat) • c ∧ c ≤ (2^d : Nat) • a ∧
      ∃ f, let m := coveredMass T U rs w menu f
           (∀ g, coveredMass T U rs w menu g ≤ m) ∧ mass rs w ≤ (2^d : Nat) • m ∧
           a + m ≤ c + mass rs w ∧ c + m ≤ a + mass rs w := by
  obtain ⟨a,ha⟩ := weighted_attained T rs w menu b
  obtain ⟨c,hc⟩ := weighted_attained U rs w menu b
  exact ⟨a,c,ha,hc,weighted_replacements hr names same card hw ha hc⟩

/-- The multiplicative control has all the matching properties at every order. -/
example (d : Nat) :
    let p := Ratio.seed.stage d
    letI := p.eqQuery
    let qs := p.special :: p.old
    p.rows.Nodup ∧ p.rows.length = 2^d*40 ∧ qs.Nodup ∧ qs.length = d+2+5 ∧
    Shared p.left p.right p.old ∧ 2 ∈ law p.left p.rows p.old ∧
    Full p.left p.rows qs ∧ Full p.right p.rows qs ∧
    Matched p.left p.right p.rows qs (d+2) ∧ Named p.left p.right p.rows qs ∧
    Optimum p.left p.rows qs (d+2+1) (2*2^d) ∧ Optimum p.right p.rows qs (d+2+1) (2^d) ∧
    FixedOptimum p.left p.rows qs (d+2+1) (2^d) ∧ FixedOptimum p.right p.rows qs (d+2+1) (2^d) := by
  obtain ⟨nd,nr,width,count,rest⟩ := Ratio.all_orders d
  exact ⟨nr,count,nd,width,rest⟩

/-- At width k+4 the adaptive ratio and both fixed optima agree with the
explicit 30-row seed at every parity lift. -/
example (d : Nat) :
    let p := Minimum.seed.stage d
    letI := p.eqQuery
    let qs := p.special :: p.old
    p.rows.Nodup ∧ p.rows.length = 2^d*30 ∧ qs.Nodup ∧ qs.length = d+2+4 ∧
    Shared p.left p.right p.old ∧ 2 ∈ law p.left p.rows p.old ∧
    Full p.left p.rows qs ∧ Full p.right p.rows qs ∧
    Matched p.left p.right p.rows qs (d+2) ∧ Named p.left p.right p.rows qs ∧
    Optimum p.left p.rows qs (d+2+1) (2*2^d) ∧ Optimum p.right p.rows qs (d+2+1) (2^d) ∧
    FixedOptimum p.left p.rows qs (d+2+1) (2^d) ∧ FixedOptimum p.right p.rows qs (d+2+1) (2^d) := by
  letI := (Minimum.seed.stage d).eqQuery
  have h := Minimum.all_orders d
  exact ⟨h.distinct,h.count,h.probes,h.width,h.shared,h.collision,h.leftFull,h.rightFull,
    h.matched,h.named,h.left,h.right,h.fixedLeft,h.fixedRight⟩

/-- Specify the high-weight names, down to the seed indices, and the
actual score formula on those same rows at every lift. -/
example (d : Nat) :
    let p := Minimum.seed.stage d
    letI := p.eqQuery
    let qs := p.special :: p.old
    let t := 2^d
    let w := Minimum.weight d (1 : Nat) 14
    (∀ x : Nat, ∀ z : Fin d → Bool, w (copy Minimum.seed d x z) =
      if x = 10 ∨ x = 22 then 14 else 1) ∧
    mass p.rows w = (2*t)*14 + (28*t)*1 ∧
    WeightedOptimum p.left p.rows w qs (d+2+1) ((2*t)*14) ∧
    WeightedOptimum p.right p.rows w qs (d+2+1) (t*14) :=
  ⟨Minimum.weight_of_copy d 1 14,
    Minimum.named_weights d (lo := (1 : Nat)) (hi := 14) (by decide) (by decide)⟩

/-- A finite value difference together with opposite unique optimal
openings. No bound on the smallest such population is assumed. -/
example :
    let x := Opposite.left
    let y := Opposite.right
    let rs := List.range 38
    let qs := Opposite.menu
    Shared x y Opposite.old ∧ 2 ∈ law x rs Opposite.old ∧
    Full x rs qs ∧ Full y rs qs ∧ Named x y rs qs ∧ Matched x y rs qs 2 ∧
    Opposite.roots x = [2,2,2,2,3,2,2] ∧ Opposite.roots y = [2,2,2,2,3,2,4] ∧
    bellman x rs qs 3 = 3 ∧ bellman y rs qs 3 = 4 ∧
    (∀ q ∈ qs, forced x rs qs 2 q = 3 ↔ q = 4) ∧
    (∀ q ∈ qs, forced y rs qs 2 q = 4 ↔ q = 6) ∧
    FixedOptimum x rs qs 3 1 ∧ FixedOptimum y rs qs 3 1 := by
  obtain ⟨_,_,shared,col,ht,hu,hn,hm,vx,vy,ax,ay,fx,fy⟩ := Opposite.thirty_eight
  exact ⟨shared,col,ht,hu,hn,hm,vx,vy,ax.1.value,ay.1.value,ax.2,ay.2,fx,fy⟩

end Contracts

namespace ProbeFork.NamedBound.Controls

def ten (last : Nat) : Table Nat Nat := fun q r =>
  (if q = 4 then last else ([7, 56, 196, 800][q]?).getD 0).testBit r

def queries : List Nat := [4, 0, 1, 2, 3]

set_option maxHeartbeats 1200000 in
/-- Sharp multiplicative loss with just the named and one-change hypotheses.
These arms differ in their labeled first-order law at the final detector. -/
theorem two_to_one :
    Shared (ten 654) (ten 585) [0, 1, 2, 3] ∧
    Named (ten 654) (ten 585) (List.range 10) queries ∧
    Resolves (ten 654) (List.range 10) queries ∧
    Resolves (ten 585) (List.range 10) queries ∧
    law (ten 654) (List.range 10) [4] ≠ law (ten 585) (List.range 10) [4] ∧
    bellman (ten 654) (List.range 10) queries 2 = 2 ∧
    bellman (ten 585) (List.range 10) queries 2 = 1 := by
  refine ⟨?_, names_by_flags List.nodup_range ?_, resolves_of_profile ?_,
    resolves_of_profile ?_, ?_, ?_, ?_⟩
  · intro q hq
    have h : q ≠ 4 := by intro eq; subst q; simp at hq
    funext x
    simp [ten, h]
  all_goals decide +kernel

def biased (x : Nat) : Rat := if x = 0 then 3/4 else if x = 3 then 1/4 else 0

/-- The most likely correction has mass 3/4. A zero-weight row is still a
possible obstruction to singleton verification, even for a point mass. -/
theorem prior_control :
    mass (List.range 10) biased = 1 ∧
    coveredMass (ten 654) (ten 585) (List.range 10) biased queries (fun q => q == 4) = 3/4 ∧
    coveredMass (ten 654) (ten 585) (List.range 10) biased queries (fun _ => false) = 1/4 ∧
    earned (ten 654) (List.range 10) (fun x => if x = 0 then 1 else 0) .stop = 0 := by
  decide +kernel

def four (last : Nat) : Table Nat Nat := fun q r =>
  (if q = 2 then last else ([3, 5][q]?).getD 0).testBit r

/-- Changing just one column and preserving distinct complete words do
not imply the ratio bound. A singleton on the changed column can disappear. -/
theorem without_names :
    Shared (four 1) (four 6) [0, 1] ∧
    Resolves (four 1) (List.range 4) [2, 0, 1] ∧
    Resolves (four 6) (List.range 4) [2, 0, 1] ∧
    ¬ Named (four 1) (four 6) (List.range 4) [2, 0, 1] ∧
    bellman (four 1) (List.range 4) [2, 0, 1] 1 = 1 ∧
    bellman (four 6) (List.range 4) [2, 0, 1] 1 = 0 := by
  have hs : Shared (four 1) (four 6) [0, 1] := by
    intro q hq
    have h : q ≠ 2 := by intro eq; subst q; simp at hq
    funext x
    simp [four, h]
  have ha : bellman (four 1) (List.range 4) [2, 0, 1] 1 = 1 := by decide +kernel
  have hb : bellman (four 6) (List.range 4) [2, 0, 1] 1 = 0 := by decide +kernel
  refine ⟨hs, resolves_of_profile ?_, resolves_of_profile ?_, ?_, ha, hb⟩
  · decide +kernel
  · decide +kernel
  · intro names
    have hitA : 0 ∈ flags (four 1) (List.range 4) [2] := by decide +kernel
    have missB : 0 ∉ flags (four 6) (List.range 4) [2] := by decide +kernel
    obtain ⟨hx, hi⟩ := (flags_mem List.nodup_range).mp hitA
    exact missB ((flags_mem List.nodup_range).mpr ⟨hx, (names [2] (by decide) 0 hx).mp hi⟩)

end ProbeFork.NamedBound.Controls

#print axioms ProbeFork.NamedBound.transferable
#print axioms ProbeFork.NamedBound.unit_earned
#print axioms ProbeFork.NamedBound.weighted_attained
#print axioms ProbeFork.NamedBound.support_bound
#print axioms ProbeFork.NamedBound.additive_bound
#print axioms ProbeFork.NamedBound.largest_correction
#print axioms ProbeFork.NamedBound.weighted_gap
#print axioms ProbeFork.NamedBound.weighted_replacements
#print axioms ProbeFork.NamedBound.replacements
#print axioms ProbeFork.NamedBound.one_replacement
#print axioms ProbeFork.NamedBound.prefix_comparison
#print axioms ProbeFork.NamedBound.short_replacements
#print axioms ProbeFork.NamedBound.short_one
#print axioms ProbeFork.NamedBound.weight_plan
#print axioms ProbeFork.NamedBound.reweight
#print axioms ProbeFork.NamedBound.Minimum.thirty
#print axioms ProbeFork.NamedBound.Minimum.openings
#print axioms ProbeFork.NamedBound.Minimum.all_orders
#print axioms ProbeFork.NamedBound.Minimum.minimum_width
#print axioms ProbeFork.NamedBound.Minimum.seed_mask
#print axioms ProbeFork.NamedBound.Minimum.seed_choice
#print axioms ProbeFork.NamedBound.Minimum.original_copy
#print axioms ProbeFork.NamedBound.Minimum.original_color
#print axioms ProbeFork.NamedBound.Minimum.exact_hits
#print axioms ProbeFork.NamedBound.Minimum.right_copies
#print axioms ProbeFork.NamedBound.Minimum.weight_of_copy
#print axioms ProbeFork.NamedBound.Minimum.named_weights
#print axioms ProbeFork.NamedBound.Minimum.quarter
#print axioms ProbeFork.NamedBound.Opposite.thirty_eight
#print axioms ProbeFork.NamedBound.Ratio.forty
#print axioms ProbeFork.NamedBound.Ratio.all_orders
#print axioms ProbeFork.NamedBound.Ratio.prior_of_ratio
#print axioms ProbeFork.NamedBound.Ratio.quarter
#print axioms ProbeFork.NamedBound.Controls.two_to_one
#print axioms ProbeFork.NamedBound.Controls.prior_control
#print axioms ProbeFork.NamedBound.Controls.without_names
