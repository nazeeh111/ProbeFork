import Policy
import Gap

/-!
Acceptance from a separate module. Spell out central consequences at their
intended types and print the transitive axiom dependencies of the proofs.
-/

open ProbeFork Probe

example (qs : List Probe) (hs : qs.Sublist [e, a, b, c, d]) :
    (profile (switch true) rows16 qs).Perm (profile (switch false) rows16 qs) ∧
    (qs.length ≤ 2 → law (switch true) rows16 qs = law (switch false) rows16 qs) :=
  ⟨switch_matched.profiles hs, (switch_matched qs hs).2⟩

example (qs : List Probe) (hs : qs.Sublist [e, a, b, c, d]) :
    (profile (spectrum true) rows10 qs).Perm (profile (spectrum false) rows10 qs) ∧
    (qs.length ≤ 2 → law (spectrum true) rows10 qs = law (spectrum false) rows10 qs) :=
  ⟨spectrum_matched.profiles hs, (spectrum_matched qs hs).2⟩

example (q : Probe) :
    ForcedOptimum (switch true) rows16 menu 2 q (select 4 4 4 5 3 q) ∧
    ForcedOptimum (switch false) rows16 menu 2 q (select 3 4 4 3 3 q) ∧
    ForcedOptimum (spectrum true) rows10 menu 2 q (select 6 6 5 6 7 q) ∧
    ForcedOptimum (spectrum false) rows10 menu 2 q (select 6 6 5 6 6 q) :=
  ⟨switch_plus.2.2 q, switch_minus.2.2 q, spectrum_plus.2.2 q, spectrum_minus.2.2 q⟩

example (d : Nat) :
    let p := switchPair.stage d
    letI := p.eqQuery
    let probes := p.special :: p.old
    (∀ t, Fits probes (d+2) t → score p.left p.rows t = score p.right p.rows t) ∧
    Optimum p.left p.rows probes (d+3) (2^d*5) ∧
    Optimum p.right p.rows probes (d+3) (2^d*4) ∧
    FixedOptimum p.left p.rows probes (d+3) (2^d*3) ∧
    FixedOptimum p.right p.rows probes (d+3) (2^d*3) := by
  letI := (switchPair.stage d).eqQuery
  have h := switch_hierarchy d
  exact ⟨fun _ ht => h.matched.common_score ht, h.left, h.right, h.fixedLeft, h.fixedRight⟩

example (d : Nat) :
    let p := spectrumPair.stage d
    letI := p.eqQuery
    let probes := p.special :: p.old
    (∀ t, Fits probes (d+2) t → score p.left p.rows t = score p.right p.rows t) ∧
    Optimum p.left p.rows probes (d+3) (2^d*7) ∧
    Optimum p.right p.rows probes (d+3) (2^d*6) ∧
    FixedOptimum p.left p.rows probes (d+3) (2^d*6) ∧
    FixedOptimum p.right p.rows probes (d+3) (2^d*6) := by
  letI := (spectrumPair.stage d).eqQuery
  have h := spectrum_hierarchy d
  exact ⟨fun _ ht => h.matched.common_score ht, h.left, h.right, h.fixedLeft, h.fixedRight⟩

example (d : Nat) :
    let p := switchPair.stage d
    letI := p.eqQuery
    let probes := p.special :: p.old
    ∀ t u, Fits probes (d+3) t → Fits probes (d+3) u →
      CommonUntilPaid (switchPair.original d) d t u →
      score p.left p.rows t + score p.right p.rows u ≤ 2^d*8 := by
  letI := (switchPair.stage d).eqQuery
  exact fun _ _ ht hu hc => (switch_restriction d).score_bound ht hu hc

/-- The finite information restriction matters. The summaries for a hypothetical
    branch b=0 are already different on the two remaining probes d and e. -/
theorem hypothetical_branch :
    (profile (switch true) (keep (switch true) rows16 b false) [d,e]).Perm [1,2,3] ∧
    (profile (switch false) (keep (switch false) rows16 b false) [d,e]).Perm [1,1,2,2] := by
  decide +kernel

example :
    law (switch true) rows16 [e] = [10,6] ∧ law (switch false) rows16 [e] = [10,6] ∧
    law (spectrum true) rows10 [e] = [6,4] ∧ law (spectrum false) rows10 [e] = [6,4] := by
  decide +kernel

example :
    let t := Tree.ask d (.ask e .stop .stop) (.ask b .stop .stop)
    complete (switch true) rows16 menu 3 t = 5 ∧
    complete (switch false) rows16 menu 3 t = 3 := by
  decide +kernel

#print axioms hypothetical_branch
#print axioms bellman_exact
#print axioms forced_exact
#print axioms fixed_exact
#print axioms fixed_le_bellman
#print axioms score_batchTree
#print axioms subset_count
#print axioms unequal_triples
#print axioms switch_mixture
#print axioms switch_witness_b
#print axioms switch_witness_d
#print axioms spectrum_witness
#print axioms minimum_menu
#print axioms complete_exact
#print axioms same_completion
#print axioms gap_bound
#print axioms resolves_of_profile
#print axioms Matched.common_score
#print axioms switch_hierarchy
#print axioms spectrum_hierarchy
#print axioms switch_regret
#print axioms switch_sharp
#print axioms spectrum_common
#print axioms switch_policy
#print axioms Pair.Attains.implements
