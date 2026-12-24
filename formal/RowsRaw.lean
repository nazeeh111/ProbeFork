import RowsFreeCounts
import RowsSwap

/-!
Boundary examples with no labeled-law requirement. A changed marginal
can alter count or inclusion price at a smaller population. These two
examples are outside the order-two benchmark.
-/

namespace ProbeFork.Rows.Raw

open Swap

def tiny : Data := ⟨6,[1,7,32],20,19,2⟩
def priority : Data := ⟨7,[1,7,32,96],20,19,2⟩

structure Case (p : Data) (a b : Nat) : Prop where
  shared : Shared (p.read true) (p.read false) (List.range p.special)
  leftFull : Full (p.read true) p.rows p.menu
  rightFull : Full (p.read false) p.rows p.menu
  named : Named (p.read true) (p.read false) p.rows p.menu
  differing : law (p.read true) p.rows [p.special] ≠ law (p.read false) p.rows [p.special]
  left : Optimum (p.read true) p.rows p.menu p.budget a
  right : Optimum (p.read false) p.rows p.menu p.budget b

private theorem checked {p : Data} {a b : Nat}
    (full : (flags (p.read true) p.rows p.menu).Perm p.rows)
    (all : ∀ qs ∈ subsets p.menu,
      (flags (p.read true) p.rows qs).Perm (flags (p.read false) p.rows qs))
    (differ : law (p.read true) p.rows [p.special] ≠ law (p.read false) p.rows [p.special])
    (left : bellman (p.read true) p.rows p.menu p.budget = a)
    (right : bellman (p.read false) p.rows p.menu p.budget = b) : Case p a b := by
  have nd : p.rows.Nodup := List.nodup_range
  have ht := full_by_flags nd full
  have hn := names_by_flags nd all
  have hu : Full (p.read false) p.rows p.menu :=
    fun x hx => (hn _ (.refl _) x hx).mp (ht x hx)
  refine ⟨?_,ht,hu,hn,differ,left ▸ bellman_exact _ _ _ _,right ▸ bellman_exact _ _ _ _⟩
  intro q hq
  have ne := Nat.ne_of_lt (List.mem_range.mp hq)
  funext x
  simp [Data.read,ne]

theorem raw_count : Case tiny 3 2 := by
  apply checked
  all_goals decide +kernel

theorem raw_inclusion :
    Case priority 3 3 ∧
    Price (priority.read true) priority.rows priority.menu 2 2 true (some 0) ∧
    Price (priority.read false) priority.rows priority.menu 2 2 true (some 1) := by
  refine ⟨?_,checkPrice_sound ?_,checkPrice_sound ?_⟩
  · apply checked
    all_goals decide +kernel
  · decide +kernel
  · decide +kernel

/-- The six-row example attains every lower bound when no labeled law
is given. The smallest number of purchases is two because a single
purchase is a fixed design. -/
theorem raw_threshold {Q R : Type} [DecidableEq Q] {T U : Table Q R} {rs : List R}
    {e : Q} {old : List Q} {b : Nat} (nd : rs.Nodup) (hd : (e :: old).Nodup)
    (hs : Shared T U old) (ft : Full T rs (e :: old)) (fu : Full U rs (e :: old))
    (hn : Named T U rs (e :: old))
    (gap : bellman T rs (e :: old) b ≠ bellman U rs (e :: old) b) :
    6 ≤ rs.length ∧ 4 ≤ (e :: old).length ∧ 2 ≤ b := by
  have change : ¬ SameValues T U rs (e :: old) b := fun he => gap he.1
  have law0 : ∀ j ≤ 0, SameCounts T U rs rs (e :: old) j := by
    intro j hj path _ hp
    rw [List.eq_nil_of_length_eq_zero (Nat.eq_zero_of_le_zero
      (Nat.le_trans (Nat.le_of_eq hp) hj))]
    rfl
  have rows := named_population nd hd hs ft fu hn law0 change
  have width := (named_threshold nd hd hs ft fu hn law0 change).1
  refine ⟨rows,width,?_⟩
  apply Nat.le_of_not_gt
  intro low
  obtain ⟨t,ht,et⟩ := bellman_attained T rs (e :: old) b
  obtain ⟨u,hu,eu⟩ := bellman_attained U rs (e :: old) b
  apply gap
  apply Nat.le_antisymm
  · rw [← et,(hn.short_plan nd (by omega) ht).1]
    exact score_le _ _ ht
  · rw [← eu,(hn.symm.short_plan nd (by omega) hu).1]
    exact score_le _ _ hu

end ProbeFork.Rows.Raw
