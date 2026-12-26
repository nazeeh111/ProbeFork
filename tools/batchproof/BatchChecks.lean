import BatchObstruction

/-!
Acceptance contracts. A mask family can differ from one batch to
another. For a fixed budget `n`, the input width is `n+k`.
-/

namespace ProbeFork.Batch.Accept

/-- Complete information thresholds for the local goal of recovering
all face yields, with an arbitrary family of reported margins. -/
theorem local_contract {n : Nat} (D : Family n) (present : ∃ m, D m) :
    Sufficient D (Bool × Bool) ∧
    (Sufficient D Bool ↔ ∀ m, Provided D m ∨ Provided D (flip m)) ∧
    (Sufficient D Unit ↔ ∀ m, weight m + 1 = n → Provided D m) :=
  ⟨two_suffice present, one_iff present, zero_iff D⟩

/-- For every fixed order the threshold is floor(n/2). -/
theorem order_contract (n r : Nat) (hr : r < n) :
    let D : Family n := fun m => weight m = r
    Sufficient D (Bool × Bool) ∧
    (Sufficient D Bool ↔ n / 2 ≤ r) ∧
    (Sufficient D Unit ↔ r+1 = n) :=
  ⟨two_suffice (uniform_nonempty (Nat.le_of_lt hr)),
   half_iff r (Nat.le_of_lt hr), no_bits_iff r hr⟩

/-- Three names per cell is the last cap at which one bit always suffices. -/
theorem cap_contract (n k : Nat) (D : Family n) (present : ∃ m, D m) :
    Restricted D k (Bool × Bool) ∧
    (Restricted D k Bool ↔ k ≤ 3 ∨ Cover D) ∧
    (Restricted D k Unit ↔ k ≤ 1 ∨ ∀ m, Face m → Provided D m) :=
  ⟨capped_two k present, capped_one_iff k present, capped_zero_iff D k⟩

/-- With k extra tests a complete word can occur at most once. -/
theorem width_contract (n k : Nat) (D : Family n) (present : ∃ m, D m) :
    Deploy D k (Bool × Bool) ∧
    (Deploy D k Bool ↔ k ≤ 1 ∨ Cover D) ∧
    (Deploy D k Unit ↔ k = 0 ∨ ∀ m, Face m → Provided D m) :=
  ⟨deploy_two present k, deploy_one_iff k present, deploy_zero_iff k D⟩

/-- A missing complementary pair forces four distinct messages in
the local problem, with just two auxiliary readings. -/
theorem four_symbols {n : Nat} (D : Family n) (s : Bits n)
    (present : ∃ m, D m) (miss : ¬ Provided D s ∧ ¬ Provided D (flip s))
    {A : Type} (enough : Deploy D 2 A) : ∃ f : Bool × Bool → A, ∀ p q, f p = f q → p = q :=
  deploy_lower (Nat.le_refl 2) present miss.1 miss.2 enough

/-- Force every first choice and compare all score-cost pairs,
even among trees subject to a common structural constraint. -/
theorem planning_contract {Q R S : Type} [DecidableEq Q]
    {T : Table Q R} {U : Table Q S} {r : List R} {s : List S}
    {menu : List Q} {n : Nat} (ok : n+1 ≤ menu.length)
    {D : Schedule Q (n+1) → Family (n+1)}
    {anchor : Schedule Q (n+1) → Counts (n+1)}
    (a : Matches D anchor T r menu) (b : Matches D anchor U s menu)
    (cover : ∀ d, legal menu d → Cover (D d))
    (msg : ∀ d, legal menu d →
      one (anchor d) (histogram T r d) = one (anchor d) (histogram U s d)) :
    bellman T r menu (n+1) = bellman U s menu (n+1) ∧
    (∀ q ∈ menu, forced T r menu n q = forced U s menu n q) ∧
    (∀ P v c, feasible T r menu (n+1) P v c ↔ feasible U s menu (n+1) P v c) := by
  have e := using_one cover a b msg
  exact ⟨e.optimum ok, fun _ h => e.openings ok h, feasible_iff e ok⟩

/-- With any number of extra parity shares, two spare tests suffice to
make a single bit inadequate even for the scalar optimum. All the other
batches are disclosed up to and including both auxiliary readings. -/
theorem scalar_contract (extra : List Bool) {D : Family (3 + extra.length)}
    (present : ∃ m, D m) (a : ¬Provided D (Scalar.groupMask extra))
    (b : ¬Provided D (flip (Scalar.groupMask extra))) :
    let w := Scalar.stage extra
    let scale := 2^extra.length
    w.menu.Nodup ∧ w.menu.length = 3 + extra.length + 2 ∧
    (∀ m ∈ Scalar.masks, (w.rows m).length = scale*16 ∧
      (∀ label x, w.cell m label x ≤ 1) ∧ table (w.panel m) = w.count m) ∧
    (∀ m ∈ Scalar.masks, ∀ p ∈ Scalar.masks, Agrees D (w.panel m) (w.panel p)) ∧
    Scalar.masks.map w.optimum = [scale*4, scale*3, scale*2] ∧
    ∀ send, Scalar.Clash w D send := by
  have f := Scalar.stage_facts extra
  exact ⟨f.distinct,(Scalar.stage extra).width,
    fun m hm => ⟨f.names m hm,f.unique m hm,f.unlabelled hm⟩,
    fun _ hm _ hp => f.agree a b hm hp,f.values,Scalar.obstruction extra present a b⟩

end ProbeFork.Batch.Accept

#print axioms ProbeFork.Batch.Accept.local_contract
#print axioms ProbeFork.Batch.Accept.order_contract
#print axioms ProbeFork.Batch.Accept.cap_contract
#print axioms ProbeFork.Batch.Accept.width_contract
#print axioms ProbeFork.Batch.Accept.four_symbols
#print axioms ProbeFork.Batch.Accept.planning_contract
#print axioms ProbeFork.Batch.Accept.scalar_contract
#print axioms ProbeFork.Batch.half_cover
#print axioms ProbeFork.Batch.vanish_of_sub
#print axioms ProbeFork.Batch.orthogonal
#print axioms ProbeFork.Batch.Faces.shift
#print axioms ProbeFork.Batch.Faces.ext
#print axioms ProbeFork.Batch.near_endpoint
#print axioms ProbeFork.Batch.five_shifts
#print axioms ProbeFork.Batch.disjoint
#print axioms ProbeFork.Batch.two_bits
#print axioms ProbeFork.Batch.separated
#print axioms ProbeFork.Batch.endpoints_empty
#print axioms ProbeFork.Batch.at_most_two
#print axioms ProbeFork.Batch.one_bit
#print axioms ProbeFork.Batch.zero_bits
#print axioms ProbeFork.Batch.pair_counts
#print axioms ProbeFork.Batch.pair_wins
#print axioms ProbeFork.Batch.pair_compatible
#print axioms ProbeFork.Batch.pair_yields
#print axioms ProbeFork.Batch.no_zero
#print axioms ProbeFork.Batch.four_expansion
#print axioms ProbeFork.Batch.four_faces
#print axioms ProbeFork.Batch.four_uniform
#print axioms ProbeFork.Batch.four_compatible
#print axioms ProbeFork.Batch.four_present
#print axioms ProbeFork.Batch.four_distinct
#print axioms ProbeFork.Batch.no_three_symbols
#print axioms ProbeFork.Batch.power_mod_three
#print axioms ProbeFork.Batch.three_empty
#print axioms ProbeFork.Batch.at_most_two_capped
#print axioms ProbeFork.Batch.capped_alphabet
#print axioms ProbeFork.Batch.capped_order_iff
#print axioms ProbeFork.Batch.common_names
#print axioms ProbeFork.Batch.panel_bound
#print axioms ProbeFork.Batch.twins_table
#print axioms ProbeFork.Batch.twins_other
#print axioms ProbeFork.Batch.rivals_table
#print axioms ProbeFork.Batch.rivals_other
#print axioms ProbeFork.Batch.deploy_lower
#print axioms ProbeFork.Batch.deploy_order_iff
#print axioms ProbeFork.Batch.every_tree
#print axioms ProbeFork.Batch.feasible_iff
#print axioms ProbeFork.Batch.Equivalent.optimum
#print axioms ProbeFork.Batch.Equivalent.openings
#print axioms ProbeFork.Batch.using_one
#print axioms ProbeFork.Batch.using_two
#print axioms ProbeFork.Batch.using_zero
#print axioms ProbeFork.Batch.Seeds.four_roots
#print axioms ProbeFork.Batch.Seeds.two_roots
#print axioms ProbeFork.Batch.Seeds.four_optima
#print axioms ProbeFork.Batch.Seeds.two_optima
#print axioms ProbeFork.Batch.Seeds.four_fixed
#print axioms ProbeFork.Batch.Seeds.two_fixed
#print axioms ProbeFork.Batch.Scalar.fixed
#print axioms ProbeFork.Batch.Scalar.primary_laws
#print axioms ProbeFork.Batch.Scalar.openings
#print axioms ProbeFork.Batch.Scalar.optima
#print axioms ProbeFork.Batch.Scalar.no_scalar_bit
#print axioms ProbeFork.Batch.Scalar.split_value
#print axioms ProbeFork.Batch.Scalar.split_histogram
#print axioms ProbeFork.Batch.Scalar.collapse_char
#print axioms ProbeFork.Batch.Scalar.Instrument.width
#print axioms ProbeFork.Batch.Scalar.Instrument.cell_split
#print axioms ProbeFork.Batch.Scalar.seed_cells
#print axioms ProbeFork.Batch.Scalar.seed_targets
#print axioms ProbeFork.Batch.Scalar.stage_facts
#print axioms ProbeFork.Batch.Scalar.group_sizes
#print axioms ProbeFork.Batch.Scalar.Facts.realized
#print axioms ProbeFork.Batch.Scalar.Facts.unlabelled
#print axioms ProbeFork.Batch.Scalar.Facts.all_others
#print axioms ProbeFork.Batch.Scalar.Facts.agree
#print axioms ProbeFork.Batch.Scalar.Facts.different
#print axioms ProbeFork.Batch.Scalar.obstruction
#print axioms ProbeFork.Batch.Scalar.uniform_obstruction
