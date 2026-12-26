import BatchPanels

/-!
Sharp width of the local last-action problem. The controller may even
know all other projections that omit a primary test. These extra data
do not improve the worst-case guarantee.
-/

namespace ProbeFork.Batch
open Bits

variable {n k l : Nat} {D : Family n} {s : Bits n} {A : Type}

structure Agrees (D : Family n) (u v : Panel k n) : Prop where
  batch : Compatible D (table u) (table v)
  other : AllOthers u v

def Deploy (D : Family n) (k : Nat) (Message : Type) : Prop :=
  ∀ u : Panel k n, ∃ send : Panel k n → Message,
    ∀ v w, Agrees D u v → Agrees D u w →
      send v = send w → SameYield (table v) (table w)

theorem deploy_of_cap (h : Restricted D (2^k) A) : Deploy D k A := by
  intro u
  obtain ⟨send,test⟩ := h (table u) (panel_bound u)
  exact ⟨fun v => send (table v), fun v w hv hw =>
    test _ _ (panel_bound v) (panel_bound w) hv.batch hw.batch⟩

/-- Adding an auxiliary bit fixed at zero embeds a smaller apparatus. -/
def pad (u : Panel k n) : Panel (k+1) n
  | cons false l => u l
  | cons true _ => fun _ => false

theorem pad_table (u : Panel k n) : table (pad u) = table u := by
  funext x
  have z : total (n := k) (fun _ => 0) = 0 :=
    (sum_zero_iff (fun _ => Int.le_refl _)).mpr (fun _ => rfl)
  simp only [table,total,entry,pad,Bool.false_eq_true,↓reduceIte,z,Int.add_zero]

theorem Agrees.padBoth {u v : Panel k n} (h : Agrees D u v) :
    Agrees D (pad u) (pad v) := by
  constructor
  · rw [pad_table,pad_table]
    exact h.batch
  · intro m hm y l
    cases l with
    | cons bit l =>
      cases bit
      · exact h.other m hm y l
      · rfl

theorem Deploy.shrink (h : Deploy D (k+1) A) : Deploy D k A := by
  intro u
  obtain ⟨send,test⟩ := h (pad u)
  refine ⟨fun v => send (pad v), ?_⟩
  intro v w hv hw e
  have r := test _ _ hv.padBoth hw.padBoth e
  rwa [pad_table,pad_table] at r

theorem Deploy.mono (h : Deploy D k A) (le : l ≤ k) : Deploy D l A := by
  induction le with
  | refl => exact h
  | step _ ih => exact ih h.shrink

theorem deploy_two (nonempty : ∃ m, D m) (k : Nat) : Deploy D k (Bool × Bool) :=
  deploy_of_cap (capped_two _ nonempty)

theorem deploy_zero_iff (k : Nat) (D : Family n) :
    Deploy D k Unit ↔ k = 0 ∨ (∀ m, Face m → Provided D m) := by
  constructor
  · intro ok
    by_cases h : k = 0
    · exact .inl h
    refine .inr ?_
    intro m hm
    apply Classical.byContradiction
    intro missing
    have small := ok.mono (show 1 ≤ k by omega)
    obtain ⟨send,t⟩ := small (twins m false)
    have r (b : Bool) : Agrees D (twins m false) (twins m b) := by
      refine ⟨?_,twins_other _ _ _⟩
      rw [twins_table,twins_table]
      cases b
      · exact self_compatible _ _
      · exact pair_compatible m missing
    have h := t _ _ (r false) (r true) (Subsingleton.elim _ _)
    rw [twins_table,twins_table] at h
    exact pair_yields hm h
  · rintro (rfl|all)
    · exact deploy_of_cap (unit_zero (by decide) _)
    · exact deploy_of_cap ((zero_suffices all).restrict _)

theorem deploy_lower (large : 2 ≤ k) (nonempty : ∃ m, D m)
    (miss : ¬Provided D s) (other : ¬Provided D (flip s))
    (code : Deploy D k A) : ∃ f : Setting → A, ∀ p q, f p = f q → p = q := by
  obtain ⟨send,test⟩ := code.mono large (rivals s (false,false))
  have agrees (p q) : Agrees D (rivals s p) (rivals s q) := by
    refine ⟨?_,rivals_other _ _ _⟩
    rw [rivals_table,rivals_table]
    exact compact_compatible miss other _ _
  refine ⟨fun p => send (rivals s p),?_⟩
  intro p q e
  have h := test _ _ (agrees _ p) (agrees _ q) e
  rw [rivals_table,rivals_table] at h
  exact compact_distinct miss other nonempty h

theorem deploy_one_iff (k : Nat) (nonempty : ∃ m, D m) :
    Deploy D k Bool ↔ k ≤ 1 ∨ Cover D := by
  constructor
  · intro ok
    by_cases small : k ≤ 1
    · exact .inl small
    refine .inr ?_
    intro s
    apply Classical.byContradiction
    intro h
    obtain ⟨f,hf⟩ := deploy_lower (s := s) (by omega) nonempty
      (fun p => h (.inl p)) (fun p => h (.inr p)) ok
    exact no_injection f hf
  · rintro (small|cover)
    · have cap : 2^k ≤ (3 : Nat) := by
        have : k = 0 ∨ k = 1 := by omega
        rcases this with rfl|rfl <;> decide
      exact deploy_of_cap (capped_one cap nonempty)
    · exact deploy_of_cap ((one_suffices cover).restrict _)

theorem deploy_order_iff (k r : Nat) (hi : r ≤ n) :
    Deploy (n := n) (fun m => weight m = r) k Bool ↔ k ≤ 1 ∨ n/2 ≤ r := by
  rw [deploy_one_iff _ (uniform_nonempty hi), ← one_iff (uniform_nonempty hi),half_iff r hi]

end ProbeFork.Batch
