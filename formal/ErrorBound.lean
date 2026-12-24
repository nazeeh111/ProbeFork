import FlagForms

/-!
The finite one-error bound at width q+1. Maximizing clean successes
also controls the optimum for uniformly placed flips. Scores are counts,
so the statements avoid rounding and divisions by probabilities.
-/

namespace ProbeFork.Robust

variable {Q : Type} [DecidableEq Q] {xs : List Q} {S T : Support Q}
  {j : Q} {q s t u v : Nat}

theorem maximum_exists (xs : List Q) (q : Nat) (value : Tree Q → Nat)
    (bound : Nat) (h : ∀ t, Fits xs q t → value t ≤ bound) :
    ∃ n, Maximum xs q value n := by
  induction bound with
  | zero => exact ⟨0,h,.stop,.stop,Nat.eq_zero_of_le_zero (h _ .stop)⟩
  | succ n ih =>
    by_cases e : ∃ t, Fits xs q t ∧ value t = n+1
    · exact ⟨n+1,h,e⟩
    apply ih
    intro t ht
    have hn : value t ≠ n+1 := fun he => e ⟨t,ht,he⟩
    have := h t ht
    omega

theorem clean_exists (xs : List Q) (S : Support Q) (q : Nat) :
    ∃ n, Maximum xs q (clean xs S) n :=
  maximum_exists xs q _ (cube xs).length (fun _ _ => count_bound _ _)

theorem weighted_exists (xs : List Q) (S : Support Q) (q p r : Nat) :
    ∃ n, Maximum xs q (weighted xs S p r) n := by
  refine maximum_exists xs q _ (p*(cube xs).length + r*((cube xs).length*xs.length)) ?_
  intro t _
  apply Nat.add_le_add (Nat.mul_le_mul_left p (count_bound _ _))
  apply Nat.mul_le_mul_left
  unfold faults
  induction cube xs with
  | nil => simp
  | cons x l ih =>
    rw [List.map_cons,List.sum_cons,List.length_cons,Nat.succ_mul,Nat.add_comm _ xs.length]
    exact Nat.add_le_add (count_bound _ _) ih

theorem Marginals.dichotomy (m : Marginals xs S T j) (c : Coordinates xs)
    (hl : 4 ≤ xs.length) (hq : xs.length = q+1) :
    S = T ∨ ∃ a b, Exact xs S q a ∧ Exact xs T q b ∧
      (q+3)*distance a b ≤ (q-1)*size xs S := by
  rcases flag_forms c m.squares m.old m.tie with eq | ⟨f,b,_,h⟩ | ⟨f,g,d,_,_,h⟩
  · exact .inl eq
  · have hs : 3 ≤ xs.length := by omega
    exact .inr ⟨_,_,h.face.exact c hs hq,h.symm.face.exact c hs hq,
      h.bound c hs hq (m.twins_eq c f b)⟩
  · obtain ⟨n,ha,hb⟩ := h.equal_optima c hl hq
    exact .inr ⟨n,n,ha,hb,by simp [distance]⟩

/-- Divide the two optimal counts by the common number of rows.
    The resulting absolute gap is at most (q−1)/(q+3). -/
theorem clean_bound (m : Marginals xs S T j) (c : Coordinates xs)
    (hl : 4 ≤ xs.length) (hq : xs.length = q+1)
    (ha : Maximum xs q (clean xs S) s) (hb : Maximum xs q (clean xs T) t) :
    (q+3)*distance s t ≤ (q-1)*size xs S := by
  rcases m.dichotomy c hl hq with eq | ⟨a,b,h,g,hbnd⟩
  · subst T; rw [ha.unique hb]; simp [distance]
  · rw [ha.unique h.clean_max,hb.unique g.clean_max]
    exact hbnd

theorem weighted_gap (m : Marginals xs S T j) (c : Coordinates xs)
    (hl : 4 ≤ xs.length) (hq : xs.length = q+1) (p r : Nat)
    (ha : Maximum xs q (clean xs S) s) (hb : Maximum xs q (clean xs T) t)
    (hc : Maximum xs q (weighted xs S p r) u) (hd : Maximum xs q (weighted xs T p r) v) :
    distance u v = (p+r)*distance s t := by
  rcases m.dichotomy c hl hq with eq | ⟨a,b,h,g,_⟩
  · subst T; rw [ha.unique hb,hc.unique hd]; simp [distance]
  · rw [ha.unique h.clean_max,hb.unique g.clean_max,hc.unique (h.weights p r),
      hd.unique (g.weights p r),distance_scale]

/-- With error probability e/d, a clean record has weight (q+1)(d−e)
    and each individual flip has weight e. The total weight is (q+1)d.
    The optimal difference thus scales by 1−(e/d)q/(q+1). -/
theorem attenuation (m : Marginals xs S T j) (c : Coordinates xs)
    (hl : 4 ≤ xs.length) (hq : xs.length = q+1) (e d : Nat) (hed : e ≤ d) (hd : 0 < d)
    (ha : Maximum xs q (clean xs S) s) (hb : Maximum xs q (clean xs T) t)
    (hu : Maximum xs q (weighted xs S ((q+1)*(d-e)) e) u)
    (hv : Maximum xs q (weighted xs T ((q+1)*(d-e)) e) v) :
    0 < (q+1)*d ∧ (q+1)*(d-e) + (q+1)*e = (q+1)*d ∧
    distance u v = ((q+1)*d - q*e) * distance s t := by
  have he : (q+1)*(d-e) + (q+1)*e = (q+1)*d := by
    rw [← Nat.mul_add,Nat.sub_add_cancel hed]
  refine ⟨Nat.mul_pos (Nat.succ_pos q) hd,he,?_⟩
  rw [weighted_gap m c hl hq _ _ ha hb hu hv]
  rw [Nat.succ_mul q e] at he
  rw [show (q+1)*(d-e) + e = (q+1)*d - q*e by omega]

end ProbeFork.Robust
