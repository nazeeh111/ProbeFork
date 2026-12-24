import Evidence

/-!
The two fourteen-row menus both have value 5 and fixed value 3. A common
first paid choice loses at least two rows in total. The same tree attains
four in each arm, so both the mean and worst-arm losses equal 1/14.
All count statements scale by 2^d. No search over other pairs is assumed.
-/

namespace ProbeFork

theorem penalty_restriction (d : Nat) :
    let p := penaltyPair.stage d
    letI := p.eqQuery
    BeforePaid p.left p.right p.rows p.rows (p.special :: p.old) (penaltyPair.original d) d := by
  induction d with
  | zero =>
    change BeforePaid (penalty true) (penalty false) rows14 rows14 menu ordinary 0
    rw [BeforePaid]
    refine ⟨penalty_matched, ?_⟩
    intro q hq
    obtain ⟨l,r,hl,el⟩ := (forced_exact (penalty true) rows14 2 hq).2
    obtain ⟨l',r',hr,er⟩ := (forced_exact (penalty false) rows14 2 hq).2
    rw [← el, ← er]
    apply Nat.le_trans (Nat.add_le_add ((penalty_a.2.2 q).1 l r hl)
      ((penalty_b.2.2 q).1 l' r' hr))
    cases q <;> decide
  | succ d ih =>
    letI := (penaltyPair.stage d).eqQuery
    have h := penalty_hierarchy d
    have hl := h.size
    rw [List.length_cons] at hl
    exact BeforePaid.step ih (List.nodup_cons.mp h.probes).1
      (penaltyPair.original_sublist d) (by rw [Pair.original_length]; change _ = 4 + d; omega)
      h.shared

theorem penalty_policy (d : Nat) :
    let p := penaltyPair.stage d
    letI := p.eqQuery
    let probes := p.special :: p.old
    let initial := penaltyPair.original d
    ∀ (policy : Rule p.Query) (left right : Tree p.Query),
      Fits probes (d+3) left → Fits probes (d+3) right →
      Follows policy p.left p.rows probes initial [] d left →
      Follows policy p.right p.rows probes initial [] d right →
      score p.left p.rows left + score p.right p.rows right ≤ 2^d*8 := by
  letI := (penaltyPair.stage d).eqQuery
  have h := penalty_restriction d
  exact fun _ _ _ ht hu ha hb => h.score_bound ht hu (h.common ht hu ha hb)

theorem penalty_sharp (d : Nat) : penaltyPair.Attains d (2^d*4) (2^d*4) := by
  have hs (j : Nat) : (penaltyPair.stage j).special ∉ (penaltyPair.stage j).old := by
    letI := (penaltyPair.stage j).eqQuery
    exact (List.nodup_cons.mp (penalty_hierarchy j).probes).1
  have ht : penaltyPair.Attains 0 4 4 :=
    ⟨penaltyTree, penalty_witness.1, .paid (.inr rfl), penalty_witness.2⟩
  exact ht.iterate hs d

theorem penalty_regret (d : Nat) :
    let p := penaltyPair.stage d
    letI := p.eqQuery
    let probes := p.special :: p.old
    ∀ plans : List (Tree p.Query × Tree p.Query),
      (∀ z ∈ plans, Fits probes (d+3) z.1 ∧ Fits probes (d+3) z.2 ∧
        CommonUntilPaid (penaltyPair.original d) d z.1 z.2) →
      (plans.map fun z => score p.left p.rows z.1 + score p.right p.rows z.2).sum +
        (2^d*2) * plans.length ≤ (2^d*5 + 2^d*5) * plans.length := by
  letI := (penaltyPair.stage d).eqQuery
  dsimp only
  intro plans h
  induction plans with
  | nil => simp
  | cons z zs ih =>
    obtain ⟨ht,hu,hc⟩ := h z List.mem_cons_self
    have hz := (penalty_restriction d).score_bound ht hu hc
    have hzs := ih (fun z' hm => h z' (List.mem_cons_of_mem _ hm))
    rw [List.map_cons, List.sum_cons, List.length_cons, Nat.mul_succ (2^d*2) zs.length,
      Nat.mul_succ (2^d*5 + 2^d*5) zs.length]
    omega

end ProbeFork
