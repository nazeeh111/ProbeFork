import Lift

/-!
A fixed design uses neither, one or both of the new shares. In these
three cases its labeled counts respectively double, repeat in two copies,
or repeat with the last copy's two halves exchanged.
-/

namespace ProbeFork

variable {Q R : Type}

theorem law_length (T : Table Q R) (rows : List R) (qs : List Q) :
    (law T rows qs).length = 2 ^ qs.length := by
  induction qs generalizing rows with
  | nil => rfl
  | cons q qs ih =>
    rw [law, List.length_append, ih, ih, List.length_cons, Nat.pow_succ, Nat.mul_two]

def Shared (T U : Table Q R) (old : List Q) : Prop :=
  ∀ q ∈ old, T q = U q

theorem Shared.law_eq {T U : Table Q R} {old : List Q} (h : Shared T U old)
    (rows : List R) {qs : List Q} (hs : qs.Sublist old) :
    law T rows qs = law U rows qs := by
  induction qs generalizing rows with
  | nil => rfl
  | cons q qs ih =>
    have he := h q (hs.subset List.mem_cons_self)
    have ht := List.sublist_of_cons_sublist hs
    rw [law, law, ih _ ht, ih _ ht]
    simp only [keep, he]

variable [DecidableEq Q]

theorem Shared.more {T U : Table Q R} {old : List Q} (h : Shared T U old) (s : Q) :
    Shared (lift T s) (lift U s) (ProbeFork.more old) := by
  intro q hq
  simp only [ProbeFork.more, List.mem_cons, List.mem_map] at hq
  rcases hq with rfl | ⟨r, hr, rfl⟩
  · rfl
  · funext p
    rw [lift, lift, h r hr]

theorem law_none (T : Table Q R) (rows : List R) {s : Q} {qs : List Q} (hs : s ∉ qs) :
    law (lift T s) (expand rows) (qs.map some) = (law T rows qs).map (2 * ·) := by
  induction qs generalizing rows with
  | nil => simp [law, expand_length]
  | cons q qs ih =>
    have hq : q ≠ s := fun h => hs (List.mem_cons.mpr (.inl h.symm))
    have ht : s ∉ qs := fun h => hs (List.mem_cons_of_mem q h)
    rw [List.map_cons, law, keep_old T rows hq, keep_old T rows hq,
      ih _ ht, ih _ ht, law, List.map_append]

private theorem law_section (T : Table Q R) (rows : List R) {s : Q} {qs : List Q}
    (hs : s ∉ qs) (masked i : Bool) :
    law (lift T s) (rows.map (sectionRow T s masked i)) (qs.map some) =
      law T rows qs := by
  induction qs generalizing rows with
  | nil => simp [law]
  | cons q qs ih =>
    have hq : q ≠ s := fun h => hs (List.mem_cons.mpr (.inl h.symm))
    have ht : s ∉ qs := fun h => hs (List.mem_cons_of_mem q h)
    have hk (j : Bool) :
        keep (lift T s) (rows.map (sectionRow T s masked i)) (some q) j =
        (keep T rows q j).map (sectionRow T s masked i) := by
      simp [keep, List.filter_map, Function.comp_def, lift, sectionRow, hq]
    rw [List.map_cons, law, hk, hk, ih _ ht, ih _ ht, law]

theorem law_one (T : Table Q R) (rows : List R) {s : Q} {qs : List Q}
    (hs : s ∉ qs) (masked : Bool) :
    law (lift T s) (expand rows) (share s masked :: qs.map some) =
      law T rows qs ++ law T rows qs := by
  rw [law, keep_share, keep_share, law_section T _ hs, law_section T _ hs]

theorem law_both (T : Table Q R) (rows : List R) {s : Q} {qs : List Q} (hs : s ∉ qs) :
    law (lift T s) (expand rows) (some s :: none :: qs.map some) =
      law T rows (s :: qs) ++
        (law T (keep T rows s true) qs ++ law T (keep T rows s false) qs) := by
  have mask (i : Bool) : keep (lift T s) (expand rows) (some s) i =
      rows.map (sectionRow T s true i) := keep_share T rows s true i
  have second (i j : Bool) :
      keep (lift T s) (rows.map (sectionRow T s true i)) none j =
      (keep T rows s (j ^^ i)).map (sectionRow T s true i) := by
    cases i <;> cases j <;> simp [keep, List.filter_map, Function.comp_def, lift, sectionRow]
  simp only [law, mask, second, law_section T _ hs]
  rfl

theorem both_perm (T : Table Q R) (rows : List R) {s : Q} {qs : List Q} (hs : s ∉ qs) :
    (law (lift T s) (expand rows) (some s :: none :: qs.map some)).Perm
      (law T rows (s :: qs) ++ law T rows (s :: qs)) := by
  rw [law_both T rows hs]
  exact List.Perm.append_left _ List.perm_append_comm

omit [DecidableEq Q] in
theorem subset_shape {old : List Q} {s : Q} {qs : List (Option Q)}
    (h : qs.Sublist (some s :: more old)) :
    ∃ us : List Q, us.Sublist old ∧
      (qs = us.map some ∨ (∃ m, qs = share s m :: us.map some) ∨
        qs = some s :: none :: us.map some) := by
  unfold more at h
  rcases List.sublist_cons_iff.mp h with hf | ⟨_, rfl, hf⟩ <;>
    rcases List.sublist_cons_iff.mp hf with ht | ⟨_, rfl, ht⟩ <;>
    obtain ⟨us, hu, rfl⟩ := List.sublist_map_iff.mp ht
  · exact ⟨us, hu, .inl rfl⟩
  · exact ⟨us, hu, .inr (.inl ⟨false, rfl⟩)⟩
  · exact ⟨us, hu, .inr (.inl ⟨true, rfl⟩)⟩
  · exact ⟨us, hu, .inr (.inr rfl)⟩

variable {T U : Table Q R} {rows : List R} {s : Q} {old : List Q} {b n k : Nat}

theorem Matched.step (h : Matched T U rows (s :: old) k) (he : Shared T U old)
    (hs : s ∉ old) :
    Matched (lift T s) (lift U s) (expand rows) (some s :: more old) (k+1) := by
  intro qs hq
  obtain ⟨us, hu, shape⟩ := subset_shape hq
  have hsu : s ∉ us := fun hm => hs (hu.subset hm)
  rcases shape with rfl | ⟨m, rfl⟩ | rfl
  · rw [law_none T rows hsu, law_none U rows hsu, he.law_eq rows hu]
    exact ⟨.refl _, fun _ => rfl⟩
  · rw [law_one T rows hsu, law_one U rows hsu, he.law_eq rows hu]
    exact ⟨.refl _, fun _ => rfl⟩
  · obtain ⟨hp, hc⟩ := h (s :: us) (.cons_cons s hu)
    refine ⟨(both_perm T rows hsu).trans ((hp.append hp).trans
      (both_perm U rows hsu).symm), ?_⟩
    intro hl
    simp only [List.length_cons, List.length_map] at hl
    have ha := hc (Nat.le_of_succ_le_succ hl)
    rw [law_both T rows hsu, law_both U rows hsu, ha]
    rw [law, law] at ha
    obtain ⟨h0,h1⟩ := List.append_inj ha (by rw [law_length, law_length])
    rw [h0,h1]

theorem score_none (T : Table Q R) (rows : List R) {qs : List Q} (hs : s ∉ qs) :
    batchScore (lift T s) (expand rows) (qs.map some) = 0 := by
  rw [batchScore, law_none T rows hs, List.count_eq_zero]
  intro h
  obtain ⟨_, _, h⟩ := List.mem_map.mp h
  omega

theorem score_one (T : Table Q R) (rows : List R) {qs : List Q} (hs : s ∉ qs) (m : Bool) :
    batchScore (lift T s) (expand rows) (share s m :: qs.map some) =
      2 * batchScore T rows qs := by
  rw [batchScore, law_one T rows hs, List.count_append, Nat.two_mul, batchScore]

theorem score_both (T : Table Q R) (rows : List R) {qs : List Q} (hs : s ∉ qs) :
    batchScore (lift T s) (expand rows) (some s :: none :: qs.map some) =
      2 * batchScore T rows (s :: qs) := by
  rw [batchScore, (both_perm T rows hs).count_eq, List.count_append, Nat.two_mul, batchScore]

theorem FixedOptimum.step (h : FixedOptimum T rows (s :: old) b n) (hs : s ∉ old) :
    FixedOptimum (lift T s) (expand rows) (some s :: more old) (b+1) (2*n) := by
  constructor
  · intro qs hq hl
    obtain ⟨us, hu, shape⟩ := subset_shape hq
    have hsu : s ∉ us := fun hm => hs (hu.subset hm)
    rcases shape with rfl | ⟨m, rfl⟩ | rfl
    · rw [score_none T rows hsu]
      exact Nat.zero_le _
    · rw [score_one T rows hsu]
      rw [List.length_cons, List.length_map] at hl
      exact Nat.mul_le_mul_left _ (h.1 us (.cons s hu) (Nat.le_of_succ_le_succ hl))
    · rw [score_both T rows hsu]
      rw [List.length_cons, List.length_cons, List.length_map] at hl
      exact Nat.mul_le_mul_left _ (h.1 _ (.cons_cons s hu) (Nat.le_of_succ_le_succ hl))
  · obtain ⟨qs,hq,hl,hw⟩ := h.2
    rcases List.sublist_cons_iff.mp hq with hu | ⟨us,rfl,hu⟩
    · have hsu : s ∉ qs := fun hm => hs (hu.subset hm)
      refine ⟨none :: qs.map some, .cons _ (.cons_cons _ (hu.map some)), ?_, ?_⟩
      · rw [List.length_cons, List.length_map]
        exact Nat.succ_le_succ hl
      · exact (score_one T rows hsu false).trans (congrArg (2 * ·) hw)
    · have hsu : s ∉ us := fun hm => hs (hu.subset hm)
      refine ⟨some s :: none :: us.map some, .cons_cons _ (.cons_cons _ (hu.map some)), ?_, ?_⟩
      · rw [List.length_cons, List.length_cons, List.length_map]
        exact Nat.succ_le_succ hl
      · exact (score_both T rows hsu).trans (congrArg (2 * ·) hw)

end ProbeFork
