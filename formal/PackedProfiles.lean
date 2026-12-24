import PackedTags
import PackedFacts

/-!
Condition first on the selected tag bits. A tag pattern keeps a subset
of the two initial slices and some number of complete tags. The paired
histogram equality holds independently of that number.
-/

namespace ProbeFork.Packed

open Probe
open Tagged (Test layers combine readBit)
open Tagged.Test

private theorem by_tags (j : Slot) (z o : Bool) (zs is : List Nat) {qs : List Probe}
    (hs : qs.Sublist menu) :
    (law (table j true) (layers (selected j z o) cube zs)
      (is.map digit ++ qs.map plain)).Perm
    (law (table j false) (layers (selected j z o) cube zs)
      (is.map digit ++ qs.map plain)) := by
  induction is generalizing z o zs with
  | nil =>
    rw [List.map_nil, List.nil_append, law_plain, law_plain]
    exact (paired j z o qs (mem_subsets.mpr hs)).map (fun v => v.1 + zs.length*v.2)
  | cons x is ih =>
    rw [List.map_cons, List.cons_append, law, law,
      keep_selected, keep_selected, keep_selected, keep_selected]
    exact (ih _ _ _).append (ih _ _ _)

private theorem special_digit (j : Slot) (zs : List Nat) (t : Nat) :
    law (table j true) (layers (sites j) cube zs) [plain e,digit t] =
    law (table j false) (layers (sites j) cube zs) [plain e,digit t] := by
  simp only [law,keep_plain,keep_digit,Tagged.layers_length,labeled_marker]

theorem matched (j : Slot) (b w : Nat) :
    Matched (table j true) (table j false) (rows j b w) (tests b) 2 := by
  intro qs hq
  unfold tests at hq
  rcases List.sublist_cons_iff.mp hq with h | ⟨_,rfl,h⟩
  · have hl := (shared j b).law_eq (rows j b w) h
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
  · have hh := by_tags j true (high j) (codes j b w) is hs
    rw [select_all] at hh
    exact (law_perm _ _ ord).trans (hh.trans (law_perm _ _ ord).symm)
  intro hl
  simp only [List.length_cons,List.length_append,List.length_map] at hl
  cases is with
  | nil =>
    change law (table j true) (layers (sites j) cube (codes j b w)) ((e :: us).map plain) =
      law (table j false) (layers (sites j) cube (codes j b w)) ((e :: us).map plain)
    rw [law_plain,law_plain,labeled j _ (mem_subsets.mpr hs) (by rw [List.length_cons]; omega)]
  | cons t ts =>
    rw [List.length_cons] at hl
    have ht : ts = [] := List.eq_nil_of_length_eq_zero (by omega)
    have hu' : us = [] := List.eq_nil_of_length_eq_zero (by omega)
    subst ts us
    exact special_digit _ _ _

private theorem core_only (j : Slot) (z o arm : Bool) (qs : List Probe) :
    law (table j arm) (layers (selected j z o) cube []) (qs.map plain) =
    law (seed j arm) (selected j z o) qs := by
  have hz (x y : List Nat) (h : x.length = y.length) : combine 0 x y = x := by
    unfold combine
    induction x generalizing y with
    | nil => simp
    | cons a xs ih =>
      cases y with
      | nil => cases h
      | cons b ys =>
        simp only [List.zip_cons_cons,List.map_cons,Nat.zero_mul,Nat.add_zero] at ih ⊢
        rw [ih ys (Nat.succ.inj h)]
  rw [law_plain]
  exact hz _ _ (by rw [law_length,law_length])

private theorem tiny (j : Slot) (arm : Bool) (b : Nat) (z o : Bool) (zs : List Nat)
    (h : (occupied b z o zs).length ≤ 1) :
    ∀ n ∈ law (table j arm) (layers (selected j z o) cube zs)
      (menu.map plain), n ≤ 1 := by
  by_cases empty : zs = []
  · subst zs
    have hzo : (z && o) = false := by cases z <;> cases o <;> simp [occupied] at h ⊢
    rw [core_only]
    exact complete j z o arm hzo
  have hz : z = false ∧ o = false := by
    cases zs with
    | nil => contradiction
    | cons x xs => cases z <;> cases o <;> simp [occupied] at h ⊢
  obtain ⟨rfl,rfl⟩ := hz
  simp [occupied] at h
  have hs : selected j false false = [] := by
    unfold selected
    simp only [ite_self]
    induction sites j with
    | nil => rfl
    | cons x xs ih => simp [ih]
  rw [law_plain,hs]
  intro n hn
  obtain ⟨⟨x,y⟩,hxy,rfl⟩ := List.mem_map.mp hn
  obtain ⟨hx,hy⟩ := List.of_mem_zip hxy
  have hx' : x = 0 := by simpa [law,menu,ordinary,keep] using hx
  change x + zs.length * y ≤ 1
  rw [hx',Nat.zero_add]
  exact Nat.mul_le_mul h (full_separates y hy)

private theorem separate (j : Slot) (arm : Bool) (b : Nat) (z o : Bool) (zs is : List Nat)
    (hi : is.Sublist (List.range b))
    (h : ∀ n ∈ law readBit (occupied b z o zs) is, n ≤ 1) :
    ∀ n ∈ law (table j arm) (layers (selected j z o) cube zs)
      (is.map digit ++ menu.map plain), n ≤ 1 := by
  induction is generalizing z o zs with
  | nil => exact tiny j arm b z o zs (h _ List.mem_cons_self)
  | cons i is ih =>
    have hb := List.mem_range.mp (hi.subset List.mem_cons_self)
    have ht := List.sublist_of_cons_sublist hi
    have child (v : Bool) :
        ∀ n ∈ law readBit (occupied b (z && !v) (o && v) (keep readBit zs i v)) is,
          n ≤ 1 := by
      rw [← occupied_keep b z o zs hb]
      intro n hn
      apply h
      rw [law,List.mem_append]
      cases v
      · exact .inl hn
      · exact .inr hn
    intro n hn
    rw [List.map_cons,List.cons_append,law,keep_selected,keep_selected,List.mem_append] at hn
    exact hn.elim (ih _ _ _ ht (child false) n) (ih _ _ _ ht (child true) n)

private theorem old_pair (j : Slot) (b : Nat) (o : Bool) (zs is : List Nat)
    (hi : is.Sublist (List.range b))
    (h : ∀ n ∈ law readBit (occupied b true o zs) is, n ≤ 1) :
    2 ∈ law (table j true) (layers (selected j true o) cube zs)
      (is.map digit ++ ordinary.map plain) := by
  induction is generalizing o zs with
  | nil =>
    have hl : (occupied b true o zs).length ≤ 1 := h _ List.mem_cons_self
    have he : o = false ∧ zs = [] := by cases o <;> simp [occupied] at hl ⊢ <;> omega
    obtain ⟨rfl,rfl⟩ := he
    rw [List.map_nil,List.nil_append,core_only]
    exact core_pair j
  | cons i is ih =>
    have hb := List.mem_range.mp (hi.subset List.mem_cons_self)
    rw [List.map_cons,List.cons_append,law,List.mem_append,keep_selected]
    apply Or.inl
    have hc (n : Nat) (hn : n ∈ law readBit
        (occupied b (true && !false) (o && false) (keep readBit zs i false)) is) : n ≤ 1 := by
      rw [← occupied_keep b true o zs hb] at hn
      apply h
      rw [law,List.mem_append]
      exact .inl hn
    exact ih _ _ (List.sublist_of_cons_sublist hi) hc

private theorem ones (xs : List Nat) (h : ∀ n ∈ xs, n ≤ 1) :
    xs.filter (· != 0) = List.replicate xs.sum 1 := by
  induction xs with
  | nil => rfl
  | cons x xs ih =>
    have hx := h x List.mem_cons_self
    have ht := ih (fun y hy => h y (List.mem_cons_of_mem _ hy))
    have : x = 0 ∨ x = 1 := by omega
    rcases this with rfl | rfl
    · simp [ht]
    · simp [ht,Nat.add_comm 1,List.replicate_succ]

variable {j : Slot} {b w : Nat}

theorem Room.singletons (h : Room j b w) (arm : Bool) :
    profile (table j arm) (rows j b w) (tests b) = List.replicate (rows j b w).length 1 := by
  have ho : (tests b).Perm ((List.range b).map digit ++ menu.map plain) := List.perm_middle.symm
  have he := law_perm (table j arm) (rows j b w) ho
  have hv := separate j arm b true (high j) (codes j b w) _ (List.Sublist.refl _) h.separated
  rw [select_all] at hv
  unfold profile
  rw [ones _ (fun n hn => hv n (he.mem_iff.mp hn)),law_mass]

theorem Room.collision (h : Room j b w) :
    2 ∈ law (table j true) (rows j b w) (old b) := by
  have he := old_pair j b (high j) (codes j b w) _ (List.Sublist.refl _) h.separated
  rw [select_all] at he
  exact he

theorem Room.valid (h : Room j b w) (d : Nat) :
    Tagged.Valid ((family j b w).stage d) (d+2)
      (2^(d+3)*(center j+4*w)) (d+5+b) := by
  have hh : Tagged.Valid (family j b w) 2 (8*(center j+4*w)) (b+5) :=
    ⟨unique b, size b, count j b w, shared j b, h.collision,
      h.singletons true, h.singletons false, matched j b w⟩
  rw [Nat.add_comm d 2, show d+5+b = b+5+d by omega,Nat.pow_add,Nat.mul_assoc]
  exact hh.iterate d

end ProbeFork.Packed
