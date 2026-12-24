import RowsControls
import RowsChoices
import RowsRoute
import RowsOpening
import RowsRaw
import RowsException

/-!
Acceptance checks against the statements at the package boundary.
-/

open ProbeFork ProbeFork.Rows

example {Q R : Type} [DecidableEq Q] {T U : Table Q R}
    {rs : List R} {old : List Q} {e : Q} {k b : Nat}
    (nd : rs.Nodup) (hd : (e :: old).Nodup) (hs : Shared T U old)
    (ft : Full T rs (e :: old)) (fu : Full U rs (e :: old))
    (named : ∀ qs, qs.Sublist (e :: old) → ∀ x ∈ rs,
      Isolates T rs qs x ↔ Isolates U rs qs x)
    (laws : ∀ j ≤ k, SameCounts T U rs rs (e :: old) j)
    (different : bellman T rs (e :: old) b ≠ bellman U rs (e :: old) b) :
    k+4 ≤ (e :: old).length ∧ k+1 ≤ b :=
  named_threshold nd hd hs ft fu named laws fun h => different h.1

example (d : Nat) :
    Rows.Meets (twentyTwo.pair.stage d) (d+2) (2^d*22) (2^d*4) (2^d*3) (2^d*3) :=
  named_hierarchy d

example {Q R : Type} [DecidableEq Q] {T : Table Q R} {rs : List R}
    {old : List Q} {e : Q} {b cap : Nat} {x : R} {i want : Bool}
    (he : e ∉ old) (hx : x ∈ rs) (size : 2 ≤ rs.length) :
    Within (lift T e) (expand rs) (some e :: more old) (b+1) (x,i) want cap ↔
    Within T rs (e :: old) b x want cap :=
  price_lift he hx size

example {Q R S : Type} [DecidableEq Q] {T : Table Q R} {U : Table Q S}
    {rs : List R} {us : List S} {menu : List Q} {b n : Nat} {x : R} {y : S}
    (ft : Full T rs menu) (fu : Full U us menu)
    (nd : rs.Nodup) (nu : us.Nodup) (hd : menu.Nodup)
    (hx : x ∈ rs) (hy : y ∈ us)
    (transfer : ∀ qs : List Q, qs ⊆ menu → qs.length ≤ b →
      Isolates T rs qs x → Isolates U us qs y)
    (laws : ∀ j ≤ b, SameCounts T U rs us menu j)
    (cheap : Within T rs menu b x true n) (costly : ¬ Within U us menu b y true n) :
    9 ≤ rs.length ∧ 5 ≤ menu.length ∧ 3 ≤ b :=
  inclusion_threshold (ft.resolves nd) (fu.resolves nu) nd nu hd hx hy transfer laws cheap costly

example {Q R : Type} [DecidableEq Q] {T U : Table Q R}
    {rs : List R} {menu : List Q} {b n : Nat} {x : R}
    (ft : Full T rs menu) (fu : Full U rs menu)
    (nd : rs.Nodup) (hx : x ∈ rs) (names : Named T U rs menu)
    (laws : ∀ j ≤ b, SameCounts T U rs rs menu j)
    (diff : ¬ (Within T rs menu b x false n ↔ Within U rs menu b x false n)) :
    5 ≤ rs.length ∧ 3 ≤ menu.length ∧ 2 ≤ b :=
  named_miss_threshold ft fu nd hx names laws diff

example {Q R : Type} [DecidableEq Q] {T U : Table Q R}
    {rs : List R} {old : List Q} {e : Q}
    (nd : rs.Nodup) (hs : Shared T U old) (h : Two.Flags T U rs (e :: old))
    (profiles : Two.Triples T U rs old e) :
    bellman T rs (e :: old) 2 = bellman U rs (e :: old) 2 :=
  Two.value nd hs h profiles

example {Q R : Type} [DecidableEq Q] {T U : Table Q R}
    {rs : List R} {old : List Q} {e : Q}
    (nd : rs.Nodup) (hd : (e :: old).Nodup) (hs : Shared T U old)
    (ft : Full T rs (e :: old)) (fu : Full U rs (e :: old))
    (named : Named T U rs (e :: old)) (profiles : Two.Pairs T U rs old e)
    (gap : bellman T rs (e :: old) 2 ≠ bellman U rs (e :: old) 2) :
    16 ≤ rs.length ∧ 6 ≤ (e :: old).length :=
  Two.two_purchase_threshold nd hd hs ft fu named profiles gap

example (d : Nat) :
    Defect.Holds (Defect.exceptional.pair.stage d)
      (Defect.missing Defect.exceptional.pair Defect.firstTwo d)
      (d+1) (2^d*16) (2^d*1) (2^d*2) (2^d*1) :=
  Defect.single_exception d

#print axioms named_iff_mixed
#print axioms one_gap
#print axioms two_gap
#print axioms exposed
#print axioms named_threshold
#print axioms Named.step
#print axioms named_hierarchy
#print axioms named18
#print axioms named26
#print axioms opening_values
#print axioms flags_mem
#print axioms Named.attainable
#print axioms prune
#print axioms shortest_path
#print axioms Price.shortest
#print axioms miss_two
#print axioms constrained_lift
#print axioms price_lift
#print axioms price_stage
#print axioms least_depth_stage
#print axioms checkPrice_sound
#print axioms peel_free
#print axioms five_free
#print axioms three_free
#print axioms inclusion_threshold
#print axioms named_inclusion_threshold
#print axioms miss_threshold
#print axioms named_miss_threshold
#print axioms Swap.five_exchange
#print axioms Swap.nine_exchange
#print axioms Swap.eleven_exchange
#print axioms Swap.nine_forced
#print axioms Controls.sharp_inclusion
#print axioms Controls.sharp_miss
#print axioms Controls.labeled_triple
#print axioms Controls.incomplete_check
#print axioms Controls.singleton_control
#print axioms Family.complete
#print axioms Family.feasible_mask
#print axioms NamedMasks.masks_counts
#print axioms NamedMasks.copied_prices
#print axioms NamedMasks.unique_A
#print axioms NamedMasks.all_choices
#print axioms NamedMasks.choices_distinct
#print axioms Opening.hierarchy
#print axioms Opening.policy_limit
#print axioms Opening.twentySix_sharp
#print axioms Opening.common22_optimal
#print axioms Opening.mixture_bound
#print axioms named_population
#print axioms mixed_mass
#print axioms pairwise_inclusion_threshold
#print axioms named_miss_unlabeled
#print axioms Raw.raw_threshold
#print axioms Raw.raw_count
#print axioms Raw.raw_inclusion
#print axioms Two.coherent
#print axioms Two.aligned_gains
#print axioms Two.opening_values
#print axioms Two.value
#print axioms Two.inclusion
#print axioms Two.Mark.mass
#print axioms Two.two_purchase_threshold
#print axioms Defect.ExceptOne.step
#print axioms Defect.pair_profiles
#print axioms Defect.exceptional_split
#print axioms Defect.exceptional_openings
#print axioms Defect.exceptional_prices
#print axioms Defect.single_exception
