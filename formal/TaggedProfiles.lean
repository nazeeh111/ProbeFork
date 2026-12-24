import Tiles

/-!
Every selected set of tag bits partitions the tags. An outcome group has
identical rows in the arms unless tag zero belongs to it. In that group
each cell count is an original count plus the number of other tags times
the one-block count. The paired-count permutation works for every multiplier.
-/

namespace ProbeFork.Tagged

open Test Probe

private def core (enabled : Bool) := if enabled then rows16 else []

private theorem empty_law (qs : List Probe) :
    law (information true) [] qs = law (information false) [] qs := by
  induction qs with
  | nil => rfl
  | cons q qs ih => simp [law, keep, ih]

private theorem by_tags (enabled : Bool) (zs is : List Nat) {qs : List Probe}
    (hs : qs.Sublist menu) :
    (law (read true) (layers (core enabled) rows8 zs) (is.map digit ++ qs.map plain)).Perm
    (law (read false) (layers (core enabled) rows8 zs) (is.map digit ++ qs.map plain)) := by
  induction is generalizing enabled zs with
  | nil =>
    rw [List.map_nil, List.nil_append, law_plain, law_plain]
    cases enabled with
    | false =>
      rw [show core false = [] from rfl, empty_law]
    | true =>
      exact (paired_counts qs (mem_subsets.mpr hs)).map (fun z => z.1 + zs.length*z.2)
  | cons j is ih =>
    simp only [List.map_cons,List.cons_append,law,keep_digit,Bool.false_eq_true,ite_false,ite_true]
    exact (ih enabled _).append (ih false _)

private theorem e_digit (zs : List Nat) (j : Nat) :
    law (read true) (layers rows16 rows8 zs) [plain e,digit j] =
    law (read false) (layers rows16 rows8 zs) [plain e,digit j] := by
  have he (i : Bool) : (keep (information true) rows16 e i).length =
      (keep (information false) rows16 e i).length := by cases i <;> rfl
  simp only [law,keep_plain,keep_digit,Bool.false_eq_true,ite_false,ite_true,layers_length,he]

theorem matched (m : Nat) :
    Matched (read true) (read false) (allRows m) (tests m) 2 := by
  intro qs hq
  unfold tests at hq
  rcases List.sublist_cons_iff.mp hq with h | ⟨_,rfl,h⟩
  · have hl := (shared m).law_eq (allRows m) h
    rw [hl]
    exact ⟨.refl _,fun _ => rfl⟩
  unfold old at h
  obtain ⟨x,y,rfl,hx,hy⟩ := List.sublist_append_iff.mp h
  obtain ⟨is,_,rfl⟩ := List.sublist_map_iff.mp hx
  obtain ⟨us,hu,rfl⟩ := List.sublist_map_iff.mp hy
  have hs : (e :: us).Sublist menu := .cons_cons _ hu
  have ord : (plain e :: (is.map digit ++ us.map plain)).Perm
      (is.map digit ++ (e :: us).map plain) := List.perm_middle.symm
  constructor
  · exact (law_perm _ _ ord).trans
      ((by_tags true (tags m) is hs).trans (law_perm _ _ ord).symm)
  intro hl
  simp only [List.length_cons,List.length_append,List.length_map] at hl
  cases is with
  | nil =>
    change law (read true) (layers rows16 rows8 (tags m)) ((e :: us).map plain) =
      law (read false) (layers rows16 rows8 (tags m)) ((e :: us).map plain)
    rw [law_plain,law_plain,(information_matched _ hs).2 (by rw [List.length_cons]; omega)]
  | cons j js =>
    rw [List.length_cons] at hl
    have hj : js = [] := List.eq_nil_of_length_eq_zero (by omega)
    have hu' : us = [] := List.eq_nil_of_length_eq_zero (by omega)
    subst js us
    exact e_digit _ _

/-! All tags distinguish the blocks. Within a block the five plain probes
    distinguish its rows. The zero-tag path keeps the original old collision. -/

private def occupied (enabled : Bool) (zs : List Nat) := if enabled then 0 :: zs else zs

private theorem occupied_keep (enabled : Bool) (zs : List Nat) (j : Nat) (i : Bool) :
    keep readBit (occupied enabled zs) j i =
    occupied (enabled && !i) (keep readBit zs j i) := by
  cases enabled <;> cases i <;> simp [occupied, keep, readBit]

private theorem combine_zero (x y : List Nat) (h : x.length = y.length) :
    combine 0 x y = x := by
  unfold combine
  induction x generalizing y with
  | nil => simp
  | cons a xs ih =>
    cases y with
    | nil => cases h
    | cons b ys =>
      simp only [List.zip_cons_cons, List.map_cons, Nat.zero_mul, Nat.add_zero] at ih ⊢
      rw [ih ys (Nat.succ.inj h)]

private theorem core_only (arm : Bool) (qs : List Probe) :
    law (read arm) (layers rows16 rows8 []) (qs.map plain) = law (information arm) rows16 qs := by
  rw [law_plain]
  exact combine_zero _ _ (by rw [law_length, law_length])

private theorem separated (arm enabled : Bool) (zs is : List Nat)
    (h : ∀ n ∈ law readBit (occupied enabled zs) is, n ≤ 1) :
    ∀ n ∈ law (read arm) (layers (core enabled) rows8 zs)
      (is.map digit ++ menu.map plain), n ≤ 1 := by
  induction is generalizing enabled zs with
  | nil =>
    have hl : (occupied enabled zs).length ≤ 1 := h _ List.mem_cons_self
    rw [List.map_nil,List.nil_append]
    cases enabled with
    | true =>
      change (0 :: zs).length ≤ 1 at hl
      rw [List.length_cons] at hl
      have hz : zs = [] := List.eq_nil_of_length_eq_zero (by omega)
      rw [hz, show core true = rows16 from rfl, core_only]
      exact complete_seed arm
    | false =>
      change zs.length ≤ 1 at hl
      rw [law_plain, show core false = [] from rfl]
      intro n hn
      obtain ⟨⟨x,y⟩,hxy,rfl⟩ := List.mem_map.mp hn
      obtain ⟨hx,hy⟩ := List.of_mem_zip hxy
      have hx' : x = 0 := by
        cases arm <;> revert hx <;> intro hx <;> simp [law,menu,ordinary,keep] at hx <;> exact hx
      have hy' := complete_block y hy
      change x + zs.length * y ≤ 1
      rw [hx', Nat.zero_add]
      exact Nat.mul_le_mul hl hy'
  | cons j js ih =>
    have hh (i : Bool) :
        ∀ n ∈ law readBit (occupied (enabled && !i) (keep readBit zs j i)) js, n ≤ 1 := by
      rw [← occupied_keep]
      intro n hn
      apply h
      rw [law,List.mem_append]
      cases i
      · exact .inl hn
      · exact .inr hn
    intro n hn
    simp only [List.map_cons, List.cons_append, law, keep_digit, Bool.false_eq_true,
      ite_false, ite_true, List.mem_append] at hn
    have h0 := ih _ _ (hh false)
    have h1 := ih _ _ (hh true)
    simp only [Bool.not_false, Bool.and_true, Bool.not_true, Bool.and_false] at h0 h1
    exact hn.elim (h0 n) (h1 n)

private theorem collision_zero (zs is : List Nat)
    (h : ∀ n ∈ law readBit (0 :: zs) is, n ≤ 1) :
    2 ∈ law (read true) (layers rows16 rows8 zs) (is.map digit ++ ordinary.map plain) := by
  induction is generalizing zs with
  | nil =>
    have hl : (0 :: zs).length ≤ 1 := h _ List.mem_cons_self
    rw [List.length_cons] at hl
    have hz : zs = [] := List.eq_nil_of_length_eq_zero (by omega)
    rw [hz, List.map_nil, List.nil_append, core_only]
    exact seed_doubleton
  | cons j js ih =>
    rw [List.map_cons, List.cons_append, law, List.mem_append, keep_digit]
    apply Or.inl
    apply ih
    intro n hn
    apply h
    rw [law, List.mem_append, show keep readBit (0 :: zs) j false =
      0 :: keep readBit zs j false from occupied_keep true zs j false]
    exact .inl hn

theorem collision (m : Nat) : 2 ∈ law (read true) (allRows m) (old m) :=
  collision_zero _ _ (codes_separate m)

private theorem unit_profile (xs : List Nat) (h : ∀ n ∈ xs, n ≤ 1) :
    xs.filter (· != 0) = List.replicate xs.sum 1 := by
  induction xs with
  | nil => rfl
  | cons x xs ih =>
    have hx := h x List.mem_cons_self
    have hh := ih (fun y hy => h y (List.mem_cons_of_mem _ hy))
    have : x = 0 ∨ x = 1 := by omega
    rcases this with rfl | rfl
    · simp [hh]
    · simp [hh,Nat.add_comm 1,List.replicate_succ]

theorem singletons (m : Nat) (arm : Bool) :
    profile (read arm) (allRows m) (tests m) = List.replicate (allRows m).length 1 := by
  have hp : (tests m).Perm ((digits m).map digit ++ menu.map plain) := List.perm_middle.symm
  have he := law_perm (read arm) (allRows m) hp
  have h := separated arm true (tags m) (digits m) (codes_separate m)
  unfold profile
  rw [unit_profile _ (fun n hn => h n (he.mem_iff.mp hn)),law_mass]

end ProbeFork.Tagged
