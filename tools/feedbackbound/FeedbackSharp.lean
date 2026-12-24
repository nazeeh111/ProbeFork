import FeedbackFamily
import FeedbackUnnamed

/-!
Three first-unmatched-deadline examples. The seed order is one. Its
distinguished column is the first mask, with row zero in the low bit.
Each parity extension adds one context bit and one allowed purchase.
-/

namespace ProbeFork.Feedback.Examples

open Rows

def table (detector : Nat) (ordinary : List Nat) : Table Nat Nat := fun q r =>
  (if q = 0 then detector else (ordinary[q-1]?).getD 0).testBit r

private theorem shared {a b : Nat} {masks menu : List Nat} (h : 0 ∉ menu) :
    Shared (table a masks) (table b masks) menu := by
  intro q hq
  have ne : q ≠ 0 := fun eq => h (eq ▸ hq)
  funext r
  simp [table,ne]

/-- Rows are (p,u) in lexicographic order. Test 1 gives (1-p)u,
test 2 gives pu, and test 0 displays p or its complement. -/
def route (right : Nat) : Pair :=
  ⟨Nat,Nat,inferInstance,table 12 [2,8],table right [2,8],List.range 4,[1,2],0⟩

/-- Complement all four displayed detector bits. -/
theorem routing_seed : AtOrder (route 3) 1 2 4 4 4 8 8 8 ∧ ByName (route 3) := by
  constructor
  · change Family (table 12 [2,8]) (table 3 [2,8]) (List.range 4) [1,2] 0 1 2 4 4 4 8 8 8
    refine ⟨by decide,List.nodup_range,rfl,List.length_range,by decide +kernel,
      shared (by decide),full_by_flags List.nodup_range (by decide +kernel),
      full_by_flags List.nodup_range (by decide +kernel),?_,?_,?_,?_,?_⟩
    · apply matched_by_enumeration
      decide +kernel
    all_goals decide +kernel
  · change Named (table 12 [2,8]) (table 3 [2,8]) (List.range 4) [0,1,2]
    exact names_by_flags List.nodup_range (by decide +kernel)

/-- Keep the detector bits on the ordinary doubleton and complement
only the two ordinary singletons. This swaps two names on arm B. -/
theorem unnamed_seed : AtOrder (route 6) 1 2 4 2 4 8 8 8 := by
  change Family (table 12 [2,8]) (table 6 [2,8]) (List.range 4) [1,2] 0 1 2 4 2 4 8 8 8
  refine ⟨by decide,List.nodup_range,rfl,List.length_range,by decide +kernel,
    shared (by decide),full_by_flags List.nodup_range (by decide +kernel),
    full_by_flags List.nodup_range (by decide +kernel),?_,?_,?_,?_,?_⟩
  · apply matched_by_enumeration
    decide +kernel
  all_goals decide +kernel

/-- Both payload tests split after the detector. Only one isolates a
name. The split mask cannot tell the controller which one does. -/
def balance : Pair :=
  ⟨Nat,Nat,inferInstance,table 240 [97,22,170],table 15 [97,22,170],List.range 8,[1,2,3],0⟩

theorem balance_seed : AtOrder balance 1 3 8 8 2 2 4 4 ∧ ByName balance := by
  constructor
  · change Family (table 240 [97,22,170]) (table 15 [97,22,170]) (List.range 8)
      [1,2,3] 0 1 3 8 8 2 2 4 4
    refine ⟨by decide,List.nodup_range,rfl,List.length_range,by decide +kernel,
      shared (by decide),full_by_flags List.nodup_range (by decide +kernel),
      full_by_flags List.nodup_range (by decide +kernel),?_,?_,?_,?_,?_⟩
    · apply matched_by_enumeration
      decide +kernel
    all_goals decide +kernel
  · change Named (table 240 [97,22,170]) (table 15 [97,22,170]) (List.range 8) [0,1,2,3]
    exact names_by_flags List.nodup_range (by decide +kernel)

/-- With names matched, raw earns N while masks and forecasts both
earn 2N. All 2^(d+2) names change. Here k=d+1 and width is k+2. -/
theorem sharp (d : Nat) :
    let p := (route 3).stage d
    letI := p.eqQuery
    let qs := p.special :: p.old
    let n := 2^(d+2)
    AtOrder p (d+1) 2 n n n (2*n) (2*n) (2*n) ∧ ByName p ∧
      ¬ Matched p.left p.right p.rows qs (d+2) ∧
      value .counts p.left p.right p.rows p.rows qs (d+2) -
        value .raw p.left p.right p.rows p.rows qs (d+2) = changes p.left p.right p.rows p.special := by
  letI := ((route 3).stage d).eqQuery
  have h := iterate routing_seed.1 d
  have positive := Nat.two_pow_pos d
  have eq : 2^(d+2) = 2^d*4 := Nat.pow_add _ _ _
  have double : 2 * 2^(d+2) = 2^d*8 := by omega
  refine ⟨?_,iterate_names routing_seed.1 routing_seed.2 d,h.first_unmatched (by omega),?_⟩
  · rw [double,eq]
    exact h
  · rw [h.counts,h.raw,h.changed]
    omega

/-- Without matching names, the profile and order constraints can all
hold at gain 2F, strictly larger than F, at this same width and budget. -/
theorem sharp_without_names (d : Nat) :
    let p := (route 6).stage d
    letI := p.eqQuery
    let qs := p.special :: p.old
    let gain := value .counts p.left p.right p.rows p.rows qs (d+2) -
        value .raw p.left p.right p.rows p.rows qs (d+2)
    let f := changes p.left p.right p.rows p.special
    AtOrder p (d+1) 2 (2^d*4) (2^d*2) (2^d*4) (2^d*8) (2^d*8) (2^d*8) ∧
      ¬ ByName p ∧ ¬ Matched p.left p.right p.rows qs (d+2) ∧ gain = 2*f ∧ f < gain := by
  letI := ((route 6).stage d).eqQuery
  have h := iterate unnamed_seed d
  have positive := Nat.two_pow_pos d
  refine ⟨h,?_,h.first_unmatched (by omega),?_⟩
  · intro names
    have bound := (gain_bound h.rows h.shared names (d+2)).2.2.1
    rw [h.raw,h.known,h.changed] at bound
    omega
  · rw [h.counts,h.raw,h.changed]
    omega

/-- A split mask can be strictly weaker than a forecast at every order.
The two counts are N/4 and N/2, with N=8*2^d names per arm. -/
theorem mask_gap (d : Nat) :
    let p := balance.stage d
    letI := p.eqQuery
    let qs := p.special :: p.old
    AtOrder p (d+1) 3 (2^d*8) (2^d*8) (2^d*2) (2^d*2) (2^d*4) (2^d*4) ∧
      ByName p ∧ ¬ Matched p.left p.right p.rows qs (d+2) ∧
      value .mask p.left p.right p.rows p.rows qs (d+2) <
        value .counts p.left p.right p.rows p.rows qs (d+2) := by
  letI := (balance.stage d).eqQuery
  have h := iterate balance_seed.1 d
  have positive := Nat.two_pow_pos d
  refine ⟨h,iterate_names balance_seed.1 balance_seed.2 d,h.first_unmatched (by omega),?_⟩
  rw [h.mask,h.counts]
  omega

end ProbeFork.Feedback.Examples
