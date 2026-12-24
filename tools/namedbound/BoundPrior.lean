import BoundScalar
import BoundRatio

/-!
For any pair attaining the factor of two, give extra weight to every row
certified by an optimal left-hand tree. Replay forces the weighted ratio
to remain exactly two. This can change the normalized difference.
-/

namespace ProbeFork.NamedBound

/-- On every optimal left success use weight m+1, elsewhere use weight 1.
The weight vector is common to both menus and is strictly positive. -/
theorem reweight {Q R : Type} [DecidableEq Q] {T U : Table Q R}
    {rs : List R} {e : Q} {old : List Q} {b t : Nat}
    (nd : rs.Nodup) (same : Shared T U old) (names : Rows.Named T U rs (e :: old))
    (a : Optimum T rs (e :: old) b (2*t)) (c : Optimum U rs (e :: old) b t) (m : Nat) :
    ∃ w : R → Nat, (∀ x, 1 ≤ w x) ∧ mass rs w = rs.length + m*(2*t) ∧
      WeightedOptimum T rs w (e :: old) b (2*(m+1)*t) ∧
      WeightedOptimum U rs w (e :: old) b ((m+1)*t) := by
  obtain ⟨tree,fit,top⟩ := a.2
  let w (x : R) := if Rows.hit T rs x tree then m+1 else 1
  have prices := weight_plan nd same names a c fit top (lo := (1 : Nat)) (hi := m+1)
    (Nat.zero_le _) (by omega) (w := w) (fun _ _ => rfl)
  obtain ⟨total,ha,hc⟩ := prices
  change mass rs w = (2*t)*(m+1) + (rs.length-2*t)*1 at total
  have bound : 2*t ≤ rs.length := top ▸ score_le_rows T rs tree
  rw [Nat.mul_add, Nat.mul_one, Nat.mul_one, Nat.mul_comm (2*t) m] at total
  have nn (x : R) : 1 ≤ w x := by unfold w; split <;> omega
  refine ⟨w,nn,by omega,?_,?_⟩
  · rw [Nat.mul_right_comm 2 (m+1) t]
    exact ha
  · rw [Nat.mul_comm (m+1) t]
    exact hc

namespace Ratio

/-- The 40-row family yields a one-quarter gap under a positive common prior. -/
theorem prior_of_ratio {p : Pair} {k t : Nat} (h : Achieves p k (t*40) t) :
    letI := p.eqQuery
    let menu := p.special :: p.old
    ∃ w : p.Row → Nat, (∀ x, 1 ≤ w x) ∧ mass p.rows w = 76*t ∧
      WeightedOptimum p.left p.rows w menu (k+1) (38*t) ∧
      WeightedOptimum p.right p.rows w menu (k+1) (19*t) := by
  letI := p.eqQuery
  obtain ⟨_,nd,_,count,same,_,_,_,_,names,a,c,_,_⟩ := h
  obtain ⟨w,hw,hm,ha,hc⟩ := reweight nd same names a c 18
  exact ⟨w,hw,by omega,ha,hc⟩

/-- For every matching order in this family, the unweighted count and profile
hypotheses hold. A common positive prior gives a rate gap strictly above one fifth. -/
theorem quarter (d : Nat) :
    let p := seed.stage d
    letI := p.eqQuery
    let qs := p.special :: p.old
    let t := 2^d
    ∃ w : p.Row → Nat, (∀ x, 1 ≤ w x) ∧ mass p.rows w = 76*t ∧
      WeightedOptimum p.left p.rows w qs (d+2+1) (38*t) ∧
      WeightedOptimum p.right p.rows w qs (d+2+1) (19*t) ∧
      mass p.rows w < 5 * (38*t - 19*t) := by
  obtain ⟨w,hw,hm,ha,hb⟩ := prior_of_ratio (all_orders d)
  refine ⟨w, hw, hm, ha, hb, ?_⟩
  rw [hm]
  have := Nat.two_pow_pos d
  omega

end Ratio

end ProbeFork.NamedBound
