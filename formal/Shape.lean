import Leaves

/-!
A certificate lists a feasible reference profile, and compares it with
the profile of every feasible design. A fixed design can inherit a lower
bound from the adaptive class when it attains the same minimum.
-/

namespace ProbeFork

variable {Q R : Type} [DecidableEq Q]

structure AdaptiveShape (T : Table Q R) (rows : List R) (menu : List Q)
    (b : Nat) (p : List Nat) : Prop where
  full : p.length = 2^b
  lower : ∀ t, Fits menu b t → Envelope p (leaves T rows t)
  witness : ∃ t, Fits menu b t ∧ (leaves T rows t).Perm p

structure FixedShape (T : Table Q R) (rows : List R) (menu : List Q)
    (b : Nat) (p : List Nat) : Prop where
  lower : ∀ qs : List Q, qs.Sublist menu → qs.length ≤ b → Envelope p (law T rows qs)
  witness : ∃ qs : List Q, qs.Sublist menu ∧ qs.length ≤ b ∧ (law T rows qs).Perm p

variable {T U : Table Q R} {rows : List R} {menu old : List Q} {s : Q}
  {b k : Nat} {p : List Nat}

theorem adaptive_shape {t : Tree Q} (ht : Fits menu b t) (hw : (leaves T rows t).Perm p)
    (hsm : ∀ n ∈ p, n = 1 ∨ n = 2 ∨ n = 3) (hl : p.length = 2^b)
    (he : excess 2 p ≤ minExcess T rows menu b) :
    AdaptiveShape T rows menu b p := by
  refine ⟨hl, ?_, t, ht, hw⟩
  intro u hu
  refine ⟨hsm, ?_, hl.symm ▸ leaves_count T rows hu,
    Nat.le_trans he (minExcess_lower T rows hu)⟩
  rw [← perm_mass hw, leaves_mass, leaves_mass]

theorem AdaptiveShape.step (h : AdaptiveShape T rows (s :: old) b p) (hs : s ∉ old) :
    AdaptiveShape (lift T s) (expand rows) (some s :: more old) (b+1) (p ++ p) := by
  have full : (p ++ p).length = 2^(b+1) := by
    rw [List.length_append, h.full, Nat.pow_succ, Nat.mul_two]
  obtain ⟨t,ht,hw⟩ := h.witness
  refine ⟨full, ?_, prependBit s t, prepend_fits ht hs,
    (leaves_prepend T rows s t).trans (hw.append hw)⟩
  intro u hu
  obtain ⟨l,r,hl,hr,he⟩ := simulate_extension T rows hs hu
  have h₀ := h.lower l hl
  have h₁ := h.lower r hr
  refine ⟨?_, ?_, full.symm ▸ leaves_count _ _ hu, ?_⟩
  · intro n hn
    exact h₀.small n ((List.mem_append.mp hn).elim id id)
  · rw [List.sum_append, h₀.mass, leaves_mass, leaves_mass, expand_length, Nat.two_mul]
  · rw [excess_append]
    exact Nat.le_trans (Nat.add_le_add h₀.tail h₁.tail) (he 2)

theorem AdaptiveShape.fixed (h : AdaptiveShape T rows menu b p)
    (hw : ∃ qs : List Q, qs.Sublist menu ∧ qs.length ≤ b ∧ (law T rows qs).Perm p) :
    FixedShape T rows menu b p := by
  refine ⟨?_, hw⟩
  intro qs hs hl
  rw [← leaves_batch]
  exact h.lower _ (fits_batchTree hs hl)

theorem FixedShape.step (h : FixedShape T rows (s :: old) b p)
    (ha : AdaptiveShape T rows (s :: old) b p) (hs : s ∉ old) :
    FixedShape (lift T s) (expand rows) (some s :: more old) (b+1) (p ++ p) := by
  apply (ha.step hs).fixed
  obtain ⟨qs,hq,hl,hw⟩ := h.witness
  rcases List.sublist_cons_iff.mp hq with hu | ⟨us,rfl,hu⟩
  · have hsu : s ∉ qs := fun hm => hs (hu.subset hm)
    refine ⟨none :: qs.map some, .cons _ (.cons_cons _ (hu.map some)), ?_, ?_⟩
    · rw [List.length_cons, List.length_map]
      exact Nat.succ_le_succ hl
    · have he : law (lift T s) (expand rows) (none :: qs.map some) =
          law T rows qs ++ law T rows qs := law_one T rows hsu false
      rw [he]
      exact hw.append hw
  · have hsu : s ∉ us := fun hm => hs (hu.subset hm)
    refine ⟨some s :: none :: us.map some, .cons_cons _ (.cons_cons _ (hu.map some)), ?_, ?_⟩
    · rw [List.length_cons, List.length_cons, List.length_map]
      exact Nat.succ_le_succ hl
    · exact (both_perm T rows hsu).trans (hw.append hw)

omit [DecidableEq Q] in
theorem FixedShape.transfer (h : FixedShape U rows menu b p)
    (hm : Matched T U rows menu k) : FixedShape T rows menu b p := by
  obtain ⟨qs,hq,hl,hw⟩ := h.witness
  exact ⟨fun us hu hd => (h.lower us hu hd).permute (hm us hu).1.symm,
    qs, hq, hl, (hm qs hq).1.trans hw⟩

def copies (xs : List Nat) : Nat → List Nat
  | 0 => xs
  | j+1 => copies xs j ++ copies xs j

end ProbeFork
