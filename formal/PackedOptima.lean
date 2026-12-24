import PackedProfiles
import PackedExcess
import BestProfiles

/-!
The tree for arm A and the batch for arm B have centers r=2+j+4w.
An extra full tag contributes four rows to every leaf of either witness.
-/

namespace ProbeFork.Packed

open Tagged (Test Entry layers combine ideal mixed BestProfiles plan fixedPlan)
open Tagged.Test Probe

private theorem add_four (w : Nat) (xs : List Nat) :
    combine w xs (List.replicate xs.length 4) = xs.map (· + w*4) := by
  unfold combine
  induction xs with
  | nil => rfl
  | cons n ns ih =>
    rw [List.length_cons,List.replicate_succ,List.zip_cons_cons,List.map_cons,List.map_cons,ih]

private theorem plan_cells (j : Slot) (b w : Nat) :
    leaves (table j true) (rows j b w) plan = ideal (j.val+4*w) := by
  rw [Tagged.plan,rows,leaves_plain,design_a,full_equal.1,code_length]
  rw [show 8 = (ideal j.val).length from rfl, add_four]
  unfold ideal
  rw [List.map_replicate,show j.val+2+w*4 = j.val+4*w+2 by omega]

private theorem fixed_cells (j : Slot) (b w : Nat) :
    (law (table j false) (rows j b w) fixedPlan).Perm (mixed (j.val+4*w)) := by
  change (law _ (layers (sites j) cube (codes j b w)) ([e,a,Probe.b].map plain)).Perm _
  rw [law_plain,full_equal.2,code_length]
  have len : (law (seed j false) (sites j) [e,a,Probe.b]).length = 8 := by
    rw [law_length]
    rfl
  rw [← len,add_four]
  have he (k : Nat) : j.val+k+w*4 = j.val+4*w+k := by omega
  have hp := (design_b j).map (· + w*4)
  simpa only [mixed, List.map_cons, List.map_nil,he] using hp

private theorem plan_fits (b : Nat) : Fits (tests b) 3 plan := by
  have ht := information_witnesses.2.1.recode_plan plain (fun _ => false)
    (by intro x y h; exact Test.plain.inj h)
  exact ht.weaken_menu (.cons_cons _ (List.sublist_append_right _ _))

private theorem seed_shapes (j : Slot) (b w : Nat) :
    BestProfiles (table j true) (table j false) (rows j b w) (old b) (plain e) 3
      (ideal (j.val+4*w)) (mixed (j.val+4*w)) := by
  have hs : [plain a,plain Probe.b].Sublist (old b) :=
    ((show [a,Probe.b].Sublist ordinary by decide).map plain).trans (List.sublist_append_right _ _)
  have hr : j.val+4*w+2 = center j+4*w := by unfold center; omega
  refine ⟨?_,?_,⟨plan,plan_fits b,by rw [plan_cells]⟩,
    [plain a,plain Probe.b],hs,Nat.le_refl 3,fixed_cells j b w⟩
  · intro t ht
    apply band_hinges (r := j.val+4*w+2)
    · intro n hn
      have hz : n = j.val+4*w+2 := List.eq_of_mem_replicate hn
      omega
    · rw [Tagged.ideal_mass,leaves_mass,count,hr]
    · exact leaves_count _ _ ht
    · have hz (m : Nat) : excess (m+2) (ideal m) = 0 := by
        change excess _ [m+2,m+2,m+2,m+2,m+2,m+2,m+2,m+2] = _
        simp [excess]
      rw [hz]
      exact Nat.zero_le _
  · intro t ht
    apply band_hinges (r := j.val+4*w+2)
    · intro n hn
      simp [mixed] at hn
      omega
    · rw [Tagged.mixed_mass,leaves_mass,count,hr]
    · exact leaves_count _ _ ht
    · have hz (m : Nat) : excess (m+2) (mixed m) = 2 := by
        simp only [excess,mixed,List.map_cons,List.map_nil,List.sum_cons,List.sum_nil]
        omega
      have hb := excess_b j (codes j b w) ht
      rw [code_length] at hb
      rw [hz,hr]
      exact hb

theorem optimal_profiles (j : Slot) (b w d : Nat) :
    let p := (family j b w).stage d
    letI := p.eqQuery
    BestProfiles p.left p.right p.rows p.old p.special (d+3)
      (copies (ideal (j.val+4*w)) d) (copies (mixed (j.val+4*w)) d) := by
  induction d with
  | zero => exact seed_shapes j b w
  | succ d ih =>
    letI := ((family j b w).stage d).eqQuery
    exact BestProfiles.step ih (Pair.stage_fresh (p := family j b w) (fresh b) d)

variable {j : Slot} {b w : Nat}

theorem Room.objectives (hr : Room j b w) (d : Nat) {A : Type} [LE A]
    (C : List Nat → A) (perm : ∀ {x y}, List.Perm x y → C x = C y)
    (mono : ∀ {x y : List Nat}, x.sum = y.sum →
      (∀ z, excess z x ≤ excess z y) → C x ≤ C y) :
    ((family j b w).stage d).Minima (d+3) C
      (C (copies (ideal (j.val+4*w)) d)) (C (copies (mixed (j.val+4*w)) d)) := by
  letI := ((family j b w).stage d).eqQuery
  have h := optimal_profiles j b w d
  have hm := (hr.valid d).matched
  obtain ⟨t,ht,he⟩ := h.adaptive
  obtain ⟨us,hu,hl,hw⟩ := h.batch
  have sub := hu.cons_cons ((family j b w).stage d).special
  have ma := (perm_mass he).symm.trans (leaves_mass _ _ _)
  have mb := (perm_mass hw).symm.trans (law_mass _ _ _)
  refine ⟨⟨?_,t,ht,perm he⟩,⟨?_,batchTree _,fits_batchTree sub hl,?_⟩,
    ⟨?_,_,sub,hl,perm (((hm _ sub).1).trans hw)⟩,⟨?_,_,sub,hl,perm hw⟩⟩
  · intro t' ht'
    exact mono (ma.trans (leaves_mass _ _ _).symm) (h.left _ ht')
  · intro t' ht'
    exact mono (mb.trans (leaves_mass _ _ _).symm) (h.right _ ht')
  · rw [leaves_batch,perm hw]
  · intro qs hs hb
    rw [perm (hm qs hs).1,← leaves_batch]
    exact mono (mb.trans (leaves_mass _ _ _).symm) (h.right _ (fits_batchTree hs hb))
  · intro qs hs hb
    rw [← leaves_batch]
    exact mono (mb.trans (leaves_mass _ _ _).symm) (h.right _ (fits_batchTree hs hb))

open Lean.Grind Std

theorem Room.minima (hr : Room j b w) (d : Nat) {A : Type}
    [IntModule A] [LE A] [LT A] [IsLinearOrder A] [LawfulOrderLT A] [OrderedAdd A]
    {F : Nat → A} (hf : Convex F) :
    ((family j b w).stage d).Minima (d+3) (cost F)
      ((2^d : Nat) • cost F (ideal (j.val+4*w))) ((2^d : Nat) • cost F (mixed (j.val+4*w))) := by
  rw [← cost_copies,← cost_copies]
  exact hr.objectives d (cost F) (cost_perm F) (cost_of_hinges hf)

theorem Room.products (hr : Room j b w) (d : Nat) :
    ((family j b w).stage d).Minima (d+3) entropyProduct
      ((entropyProduct (ideal (j.val+4*w)))^(2^d))
      ((entropyProduct (mixed (j.val+4*w)))^(2^d)) := by
  rw [← product_copies,← product_copies]
  exact hr.objectives d _ perm_product (fun _ he => product_of_hinges he)

theorem Room.misses (hr : Room j b w) (d : Nat) :
    ((family j b w).stage d).Minima (d+3) (excess (j.val+4*w+2)) 0 (2^(d+1)) := by
  have h := hr.objectives d (excess (j.val+4*w+2))
    (fun hp => perm_excess hp _) (fun _ he => he _)
  have he (m n : Nat) : excess (m+2) (copies (ideal m) n) = 0 ∧
      excess (m+2) (copies (mixed m) n) = 2^(n+1) := by
    induction n with
    | zero =>
      rw [copies,copies]
      change excess _ [m+2,m+2,m+2,m+2,m+2,m+2,m+2,m+2] = 0 ∧ _
      simp only [excess,mixed,List.map_cons,List.map_nil,List.sum_cons,List.sum_nil]
      omega
    | succ n ih =>
      rw [copies,copies,excess_append,excess_append,ih.1,ih.2,Nat.pow_succ 2 (n+1)]
      omega
  rw [(he _ _).1,(he _ _).2] at h
  exact h

end ProbeFork.Packed
