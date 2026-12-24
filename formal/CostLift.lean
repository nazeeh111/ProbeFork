import Hinges
import Projection

/-!
For an arbitrary binary table, replacing one probe by a pair of parity
shares doubles every optimal additive convex cost at budget one higher.
This comparison separately covers adaptive and fixed plans.
-/

namespace ProbeFork

open Lean.Grind Std
open AddCommMonoid OrderedAdd NatModule

variable {Q R : Type} {A : Type} [IntModule A] [LE A] [LT A]
  [IsLinearOrder A] [LawfulOrderLT A] [OrderedAdd A]
  {F : Nat → A} {T : Table Q R} {rows : List R} {old : List Q}
  {s : Q} {b : Nat} {v : A}

/-- With neither new share selected, dropping the final ordinary probe
    compares each pair of doubled sizes with two equal sizes. -/
private theorem double_last (hf : Convex F) (T : Table Q R) (rows : List R)
    (qs : List Q) (q : Q) :
    cost F (law T rows qs) + cost F (law T rows qs) ≤
      cost F ((law T rows (qs ++ [q])).map (2 * ·)) := by
  induction qs generalizing rows with
  | nil =>
    simp only [List.nil_append, law, List.singleton_append, List.map_cons, List.map_nil, cost, add_zero]
    have := length_split T rows q
    exact balanced_minimum hf (a := rows.length) (b := rows.length)
      (x := 2*(keep T rows q false).length) (y := 2*(keep T rows q true).length)
      (by unfold Balanced; omega) (by omega)
  | cons x qs ih =>
    have hl := ih (keep T rows x false)
    have hr := ih (keep T rows x true)
    rw [List.cons_append, law, law, List.map_append, cost_append, cost_append]
    grind

variable [DecidableEq Q]

theorem AdaptiveMinimum.extend (h : AdaptiveMinimum T rows (s :: old) b (cost F) v)
    (hf : Convex F) (hs : s ∉ old) :
    AdaptiveMinimum (lift T s) (expand rows) (some s :: more old) (b+1) (cost F) (v+v) := by
  constructor
  · intro t ht
    obtain ⟨l,r,hl,hr,he⟩ := simulate_extension T rows hs ht
    apply le_trans (add_le_add (h.1 _ hl) (h.1 _ hr))
    rw [← cost_append]
    apply cost_of_hinges hf
    · rw [List.sum_append, leaves_mass, leaves_mass, leaves_mass, expand_length, Nat.two_mul]
    · intro z
      rw [excess_append]
      exact he z
  · obtain ⟨t,ht,hw⟩ := h.2
    refine ⟨prependBit s t, prepend_fits ht hs, ?_⟩
    rw [cost_perm F (leaves_prepend T rows s t), cost_append, hw]

theorem FixedMinimum.extend (h : FixedMinimum T rows (s :: old) b (cost F) v)
    (hf : Convex F) (hs : s ∉ old) :
    FixedMinimum (lift T s) (expand rows) (some s :: more old) (b+1) (cost F) (v+v) := by
  constructor
  · intro qs hq hl
    obtain ⟨us,hu,shape⟩ := subset_shape hq
    have hsu : s ∉ us := fun hm => hs (hu.subset hm)
    rcases shape with rfl | ⟨m,rfl⟩ | rfl
    · rw [law_none T rows hsu]
      cases us with
      | nil =>
        have hv := h.1 [] (List.nil_sublist _) (Nat.zero_le _)
        have hb := balanced_minimum hf (a := rows.length) (b := rows.length)
          (x := 0) (y := 2 * rows.length) (by unfold Balanced; omega) (by omega)
        simp only [law, List.map_nil, List.map_cons, cost, hf.1, add_zero, zero_add] at hv hb ⊢
        exact le_trans (add_le_add hv hv) hb
      | cons x us =>
        have hp : (x :: us).Perm (us ++ [x]) :=
          List.perm_append_comm (l₁ := [x]) (l₂ := us)
        rw [cost_perm F ((law_perm T rows hp).map (2 * ·))]
        rw [List.length_map,List.length_cons] at hl
        have hv := h.1 us (.cons s (List.sublist_of_cons_sublist hu))
          (Nat.le_of_succ_le_succ hl)
        exact le_trans (add_le_add hv hv) (double_last hf T rows us x)
    · rw [law_one T rows hsu, cost_append]
      rw [List.length_cons, List.length_map] at hl
      have hv := h.1 _ (.cons s hu) (Nat.le_of_succ_le_succ hl)
      exact add_le_add hv hv
    · rw [cost_perm F (both_perm T rows hsu),cost_append]
      rw [List.length_cons, List.length_cons, List.length_map] at hl
      have hv := h.1 _ (.cons_cons s hu) (Nat.le_of_succ_le_succ hl)
      exact add_le_add hv hv
  · obtain ⟨qs,hq,hl,hw⟩ := h.2
    rcases List.sublist_cons_iff.mp hq with hu | ⟨us,rfl,hu⟩
    · have hsu : s ∉ qs := fun hm => hs (hu.subset hm)
      refine ⟨none :: qs.map some, .cons _ (.cons_cons _ (hu.map some)), ?_, ?_⟩
      · rw [List.length_cons, List.length_map]
        exact Nat.succ_le_succ hl
      · have he : law (lift T s) (expand rows) (none :: qs.map some) =
            law T rows qs ++ law T rows qs := law_one T rows hsu false
        rw [he, cost_append, hw]
    · have hsu : s ∉ us := fun hm => hs (hu.subset hm)
      refine ⟨some s :: none :: us.map some, .cons_cons _ (.cons_cons _ (hu.map some)), ?_, ?_⟩
      · rw [List.length_cons, List.length_cons, List.length_map]
        exact Nat.succ_le_succ hl
      · rw [cost_perm F (both_perm T rows hsu),cost_append,hw]

theorem Pair.stage_fresh {p : Pair} (hs : p.special ∉ p.old) (d : Nat) :
    (p.stage d).special ∉ (p.stage d).old := by
  induction d with
  | zero => exact hs
  | succ d ih =>
    change some (p.stage d).special ∉ more (p.stage d).old
    simpa [more] using ih

theorem Pair.Minima.iterate {p : Pair} {x y : A} (h : p.Minima b (cost F) x y)
    (hf : Convex F) (hs : p.special ∉ p.old) (d : Nat) :
    (p.stage d).Minima (b+d) (cost F) ((2^d : Nat) • x) ((2^d : Nat) • y) := by
  induction d with
  | zero => simpa only [stage, Nat.pow_zero, one_nsmul, Nat.add_zero] using h
  | succ d ih =>
    letI := (p.stage d).eqQuery
    have he := Pair.stage_fresh hs d
    rw [Nat.pow_succ, Nat.mul_two, add_nsmul, add_nsmul]
    exact ⟨ih.1.extend hf he, ih.2.1.extend hf he, ih.2.2.1.extend hf he,
      ih.2.2.2.extend hf he⟩

end ProbeFork
