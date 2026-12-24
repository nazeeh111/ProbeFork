import Affine
import Penalty
import RowCosts

/-!
Independent type checks for the information, penalty and row-bound theorems.
The finite values use the public probe order a,b,c,d,e.
-/

open ProbeFork Probe

example (q : Probe) :
    ForcedOptimum (information true) rows16 menu 2 q (select 4 3 2 3 4 q) ∧
    ForcedOptimum (information false) rows16 menu 2 q (select 3 3 2 3 3 q) ∧
    ForcedOptimum (penalty true) rows14 menu 2 q (select 5 4 4 4 3 q) ∧
    ForcedOptimum (penalty false) rows14 menu 2 q (select 3 4 4 4 5 q) :=
  ⟨information_a.2.2 q, information_b.2.2 q, penalty_a.2.2 q, penalty_b.2.2 q⟩

example (d : Nat) :
    let p := informationPair.stage d
    letI := p.eqQuery
    let qs := p.special :: p.old
    Optimum p.left p.rows qs (d+3) (2^d*4) ∧
    Optimum p.right p.rows qs (d+3) (2^d*3) ∧
    FixedOptimum p.left p.rows qs (d+3) (2^d*3) ∧
    FixedOptimum p.right p.rows qs (d+3) (2^d*3) ∧
    p.Minima (d+3) entropyProduct (65536^(2^d)) (186624^(2^d)) ∧
    p.Minima (d+3) squareSum (2^d*32) (2^d*36) := by
  letI := (informationPair.stage d).eqQuery
  have h := information_hierarchy d
  exact ⟨h.left,h.right,h.fixedLeft,h.fixedRight,information_product d,information_squares d⟩

example (d : Nat) :
    let p := penaltyPair.stage d
    letI := p.eqQuery
    let qs := p.special :: p.old
    ∀ (policy : Rule p.Query) (x y : Tree p.Query),
      Fits qs (d+3) x → Fits qs (d+3) y →
      Follows policy p.left p.rows qs (penaltyPair.original d) [] d x →
      Follows policy p.right p.rows qs (penaltyPair.original d) [] d y →
      score p.left p.rows x + score p.right p.rows y + 2^d*2 ≤ 2^d*5 + 2^d*5 := by
  dsimp only
  intro rule x y hx hy hl hr
  have := penalty_policy d rule x y hx hy hl hr
  omega

example {Q R : Type} [DecidableEq Q] {T U : Table Q R} {rows : List R}
    {qs : List Q} {k : Nat} (hk : 2 ≤ k)
    (ht : Resolves T rows qs) (hu : Resolves U rows qs)
    (h : Matched T U rows qs k)
    (gap : bellman T rows qs (k+1) ≠ bellman U rows qs (k+1)) :
    rows.length % 2 = 0 ∧ 2^k + 6 ≤ rows.length :=
  row_bound hk rfl ht hu (h.counts (Nat.le_refl _)) (fun _ hs _ => h.profiles hs) (.inl gap)

example (m d : Nat) :
    let p := (Tagged.family m).stage d
    Tagged.Valid p (d+2) (2^(d+3)*(m+2)) (d+5+Tagged.width m) ∧
    p.Minima (d+3) (excess (m+2)) 0 (2^(d+1)) ∧
    p.Minima (d+3) squareSum (2^(d+3)*(m+2)^2) (2^(d+3)*(m+2)^2 + 4*2^d) :=
  ⟨Tagged.valid m d,Tagged.misses m d,Tagged.squares m d⟩

#print axioms information_changed
#print axioms information_laws
#print axioms information_profiles
#print axioms information_splits
#print axioms information_balance
#print axioms information_final_table
#print axioms information_witnesses
#print axioms information_hierarchy
#print axioms information_shapes
#print axioms information_convex
#print axioms information_strict
#print axioms information_product
#print axioms information_squares
#print axioms information_ratio
#print axioms simulate_extension
#print axioms AdaptiveMinimum.extend
#print axioms FixedMinimum.extend
#print axioms penalty_hierarchy
#print axioms penalty_policy
#print axioms penalty_regret
#print axioms penalty_sharp
#print axioms suffix_two
#print axioms suffix_three
#print axioms no_balanced_coordinate
#print axioms Resolves.balanced_three
#print axioms convex_limits
#print axioms convex_gap_iff
#print axioms row_bound
#print axioms convex_row_bound
#print axioms product_row_bound
#print axioms square_row_bound
#print axioms Tagged.width_spec
#print axioms Tagged.valid
#print axioms Tagged.minima
#print axioms Tagged.difference
#print axioms Tagged.products
#print axioms Tagged.squares
#print axioms Tagged.misses
#print axioms Tagged.single_misses
#print axioms affine_determines
#print axioms convex_characterization
