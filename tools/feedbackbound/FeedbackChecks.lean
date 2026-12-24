import FeedbackSharp
import FeedbackTradeoff
import FeedbackClasses

/-!
Restate the hidden-arm claim using one common raw policy and the
original fixed-design isolation predicates. Exercise the joint bound
and the two sharp endpoints at their exact budgets.
-/

namespace ProbeFork.Feedback.Controls

open Rows

/-- Full disclosure is an upper bound even for two unrestricted
legal policies. The common-policy maximum is attained. -/
theorem contract {Q R : Type} [DecidableEq Q] {T U : Table Q R} {rs : List R}
    {e : Q} {old : List Q} (b : Nat) (rows : rs.Nodup)
    (shared : ∀ q ∈ old, T q = U q)
    (named : ∀ qs, qs.Sublist (e :: old) →
      ∀ x ∈ rs, Isolates T rs qs x ↔ Isolates U rs qs x) :
    let menu := e :: old
    let raw := value .raw T U rs rs menu b
    let known := bellman T rs menu b + bellman U rs menu b
    let f := (rs.filter (fun x => T e x ^^ U e x)).length
    (∀ t, Fits menu b t → score T rs t + score U rs t ≤ raw) ∧
    (∃ t, Fits menu b t ∧ score T rs t + score U rs t = raw) ∧
    (∀ t u, Fits menu b t → Fits menu b u → score T rs t + score U rs u ≤ known) ∧
    raw ≤ value .counts T U rs rs menu b ∧
    value .counts T U rs rs menu b ≤ known ∧ known ≤ raw + f := by
  obtain ⟨upper,witness⟩ := raw_exact T U rs rs (e :: old) b
  obtain ⟨lower,counts,gain,_⟩ := gain_bound rows shared named b
  rw [value_known] at counts gain
  exact ⟨upper,witness,fun _ _ ht hu => Nat.add_le_add (score_le _ _ ht) (score_le _ _ hu),
    lower,counts,Nat.sub_le_iff_le_add'.mp gain⟩

/-- The two inequalities written in terms of the successive gains.
Equal labeled counts are required only up to the prefix length. -/
theorem deadline {Q R : Type} [DecidableEq Q] {T U : Table Q R} {rs : List R}
    {menu : List Q} {k : Nat} (laws : ∀ j ≤ k, SameCounts T U rs rs menu j) :
    let r := value .raw T U rs rs menu (k+1)
    let m := value .mask T U rs rs menu (k+1)
    let c := value .counts T U rs rs menu (k+1)
    (m-r) + 4*(c-m) ≤ rs.length ∧ (m-r) + 2*(c-m) ≤ 2*2^k := by
  have := tradeoff laws
  have order := ordered T U rs rs menu (k+1)
  omega

def Tight (p : Pair) (k : Nat) : Prop :=
  letI := p.eqQuery
  let qs := p.special :: p.old
  let r := value .raw p.left p.right p.rows p.rows qs (k+1)
  let m := value .mask p.left p.right p.rows p.rows qs (k+1)
  let c := value .counts p.left p.right p.rows p.rows qs (k+1)
  (m-r) + 4*(c-m) = p.rows.length ∧ (m-r) + 2*(c-m) = 2*2^k

/-- Both tradeoffs are tight, even with one replacement, named
diagnoses, full profiles and exact agreement up to order k. -/
theorem endpoints (d : Nat) :
    Tight ((Examples.route 3).stage d) (d+1) ∧ Tight (Examples.balance.stage d) (d+1) := by
  letI := ((Examples.route 3).stage d).eqQuery
  letI := (Examples.balance.stage d).eqQuery
  have route := (Examples.sharp d).1
  have balance := (Examples.mask_gap d).1
  dsimp only [Tight]
  constructor
  · rw [route.mask,route.raw,route.counts,route.size,Nat.pow_succ _ (d+1)]
    omega
  · rw [balance.mask,balance.raw,balance.counts,balance.size,Nat.pow_succ]
    omega

/-- A direct failure of named agreement at a two-test batch. Only the
unchanged name 0 in arm A loses its certificate here. -/
theorem lost_certificate :
    0 ∈ flags (Examples.table 12 [2,8]) (List.range 4) [0,1] ∧
    0 ∉ flags (Examples.table 6 [2,8]) (List.range 4) [0,1] ∧
    Examples.table 12 [2,8] 0 0 = Examples.table 6 [2,8] 0 0 := by
  decide +kernel

/-- The two independently materialized routing and balance controls at
k=3 have 16 and 32 names. Include all four views. -/
theorem order_three :
    AtOrder ((Examples.route 3).stage 2) 3 2 16 16 16 32 32 32 ∧
    AtOrder ((Examples.route 6).stage 2) 3 2 16 8 16 32 32 32 ∧
    AtOrder (Examples.balance.stage 2) 3 3 32 32 8 8 16 16 :=
  ⟨(Examples.sharp 2).1,(Examples.sharp_without_names 2).1,(Examples.mask_gap 2).1⟩

/-- Repeated words are allowed and their whole class is credited. Both
gains obey the weighted bounds even when the cap holds on only one arm. -/
theorem class_deadline {Q R : Type} [DecidableEq Q] {T U : Table Q R} {rs : List R}
    {menu : List Q} {k W : Nat}
    (cap : Classes.Capped T rs menu W ∨ Classes.Capped U rs menu W)
    (laws : ∀ j ≤ k, SameCounts T U rs rs menu j) :
    ∃ r m c, Classes.Optimal .raw T U rs rs menu (k+1) r ∧
      Classes.Optimal .mask T U rs rs menu (k+1) m ∧
      Classes.Optimal .counts T U rs rs menu (k+1) c ∧
      r ≤ m ∧ m ≤ c ∧
      W*(m-r) + (W+3)*(c-m) ≤ W*rs.length ∧ (m-r)+2*(c-m) ≤ 2*W*2^k ∧
      (∃ z ≤ 2^k, c-m ≤ W*z ∧ (c-r)+3*z ≤ rs.length ∧ (c-r)+W*z ≤ 2*W*2^k) := by
  obtain ⟨r,hR⟩ := Classes.exists_optimal .raw T U rs rs menu (k+1)
  obtain ⟨m,hM⟩ := Classes.exists_optimal .mask T U rs rs menu (k+1)
  obtain ⟨c,hC⟩ := Classes.exists_optimal .counts T U rs rs menu (k+1)
  have rm : r ≤ m := by
    obtain ⟨t,u,legal,eq⟩ := hR.2
    obtain ⟨fit,rfl⟩ := raw_iff.mp legal
    exact eq ▸ hM.1 _ _ (common _ _ _ _ _ fit)
  have mc : m ≤ c := by
    obtain ⟨t,u,legal,eq⟩ := hM.2
    exact eq ▸ hC.1 t u legal.of_mask
  refine ⟨r,m,c,hR,hM,hC,rm,mc,?_⟩
  obtain ⟨z,hz,charge⟩ := Classes.charged cap laws hR hM hC
  have le := Classes.weighted cap laws hR hM hC
  refine ⟨?_,by omega,z,hz,by omega⟩
  have a := Nat.mul_le_mul_left W rm
  have b := Nat.mul_le_mul_left W mc
  simp only [Nat.add_mul,Nat.mul_sub] at le ⊢
  omega

/-- The integer restriction can exclude gains allowed by the two
linear bounds. Both examples have k=0 and use X=M−R and Y=C−M. -/
theorem rounding :
    let linear := fun W N X Y : Nat => W*X + (W+3)*Y ≤ W*N ∧ X+2*Y ≤ 2*W
    let discrete := fun W N X Y : Nat =>
      ∃ z : Nat, Y ≤ W*z ∧ X+Y+3*z ≤ N ∧ X+Y+W*z ≤ 2*W
    linear 2 4 1 1 ∧ ¬ discrete 2 4 1 1 ∧
    linear 3 8 4 1 ∧ ¬ discrete 3 8 4 1 := by
  dsimp only
  omega

end ProbeFork.Feedback.Controls

#print axioms ProbeFork.Feedback.Allowed.fits
#print axioms ProbeFork.Feedback.raw_iff
#print axioms ProbeFork.Feedback.Allowed.of_mask
#print axioms ProbeFork.Feedback.value_known
#print axioms ProbeFork.Feedback.attained
#print axioms ProbeFork.Feedback.le_informed
#print axioms ProbeFork.Feedback.opening_le
#print axioms ProbeFork.Feedback.Allowed.le_value
#print axioms ProbeFork.Feedback.active
#print axioms ProbeFork.Feedback.raw_exact
#print axioms ProbeFork.Feedback.ordered
#print axioms ProbeFork.Feedback.same_success
#print axioms ProbeFork.Feedback.replay_bound
#print axioms ProbeFork.Feedback.raw_ge_arm
#print axioms ProbeFork.Feedback.price_of_replay
#print axioms ProbeFork.Feedback.coupling
#print axioms ProbeFork.Feedback.one_column
#print axioms ProbeFork.Feedback.gain_bound
#print axioms ProbeFork.Feedback.half_rigidity
#print axioms ProbeFork.Feedback.no_early_gain
#print axioms ProbeFork.Feedback.score_sublist
#print axioms ProbeFork.Feedback.same_score
#print axioms ProbeFork.Feedback.move_bound
#print axioms ProbeFork.Feedback.without_names
#print axioms ProbeFork.Feedback.small_agree
#print axioms ProbeFork.Feedback.small_mask
#print axioms ProbeFork.Feedback.last_capacity
#print axioms ProbeFork.Feedback.last_tradeoff
#print axioms ProbeFork.Feedback.tradeoff
#print axioms ProbeFork.Feedback.counts_over_mask
#print axioms ProbeFork.Feedback.blind_map
#print axioms ProbeFork.Feedback.value_map
#print axioms ProbeFork.Feedback.Blind.lifted
#print axioms ProbeFork.Feedback.opening_share
#print axioms ProbeFork.Feedback.value_lift
#print axioms ProbeFork.Feedback.changes_lift
#print axioms ProbeFork.Feedback.Family.step
#print axioms ProbeFork.Feedback.Family.first_unmatched
#print axioms ProbeFork.Feedback.iterate
#print axioms ProbeFork.Feedback.iterate_names
#print axioms ProbeFork.Feedback.Examples.routing_seed
#print axioms ProbeFork.Feedback.Examples.unnamed_seed
#print axioms ProbeFork.Feedback.Examples.balance_seed
#print axioms ProbeFork.Feedback.Examples.sharp
#print axioms ProbeFork.Feedback.Examples.sharp_without_names
#print axioms ProbeFork.Feedback.Examples.mask_gap
#print axioms ProbeFork.Feedback.Controls.contract
#print axioms ProbeFork.Feedback.Controls.deadline
#print axioms ProbeFork.Feedback.Controls.endpoints
#print axioms ProbeFork.Feedback.Controls.lost_certificate
#print axioms ProbeFork.Feedback.Controls.order_three
#print axioms ProbeFork.Feedback.Classes.Capped.after
#print axioms ProbeFork.Feedback.Classes.Pure.sublist
#print axioms ProbeFork.Feedback.Classes.final_constant
#print axioms ProbeFork.Feedback.Classes.final_mono
#print axioms ProbeFork.Feedback.Classes.final_gap
#print axioms ProbeFork.Feedback.Classes.final_bound
#print axioms ProbeFork.Feedback.Classes.earn_le
#print axioms ProbeFork.Feedback.Classes.last
#print axioms ProbeFork.Feedback.Classes.compare_right
#print axioms ProbeFork.Feedback.Classes.reverse
#print axioms ProbeFork.Feedback.Classes.compare
#print axioms ProbeFork.Feedback.Classes.exists_optimal
#print axioms ProbeFork.Feedback.Classes.charged
#print axioms ProbeFork.Feedback.Classes.weighted
#print axioms ProbeFork.Feedback.Controls.class_deadline
#print axioms ProbeFork.Feedback.Controls.rounding
