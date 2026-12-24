import RowsFlags

/-!
A sharp *ratio* with the paper's full matching assumptions. For every
k ≥ 2, at exactly k+1 purchases, one table certifies twice as many rows
as the other. The normalized difference in this family is only 1/40.
-/

namespace ProbeFork.NamedBound.Ratio

open Rows

/-- A one-column pair with all the prescribed matches, strict refinement,
adaptive counts 2t and t, and fixed counts t and t. -/
def Achieves (p : Pair) (k n t : Nat) : Prop :=
  letI := p.eqQuery
  let menu := p.special :: p.old
  menu.Nodup ∧ p.rows.Nodup ∧ menu.length = k+5 ∧ p.rows.length = n ∧
  Shared p.left p.right p.old ∧ 2 ∈ law p.left p.rows p.old ∧
  Full p.left p.rows menu ∧ Full p.right p.rows menu ∧
  Matched p.left p.right p.rows menu k ∧ Named p.left p.right p.rows menu ∧
  Optimum p.left p.rows menu (k+1) (2*t) ∧ Optimum p.right p.rows menu (k+1) t ∧
  FixedOptimum p.left p.rows menu (k+1) t ∧ FixedOptimum p.right p.rows menu (k+1) t

theorem Achieves.step {p : Pair} {k n t : Nat} (h : Achieves p k n t) :
    Achieves p.extend (k+1) (2*n) (2*t) := by
  letI := p.eqQuery
  obtain ⟨nd, nr, width, count, shared, collision, ft, fu, matched, names, a, b, u, v⟩ := h
  have fresh := (List.nodup_cons.mp nd).1
  refine ⟨new_menu nd, expand_nodup nr, ?_, ?_, shared.more p.special, ?_,
    ft.step fresh, fu.step fresh, matched.step shared fresh, names.step fresh,
    a.step fresh, b.step fresh, u.step fresh, v.step fresh⟩
  · change (some p.special :: more p.old).length = k+1+5
    simp only [more, List.length_cons, List.length_map] at width ⊢
    omega
  · change (expand p.rows).length = 2*n
    rw [expand_length, count]
  · have law' : law (lift p.left p.special) (expand p.rows) (more p.old) =
        law p.left p.rows p.old ++ law p.left p.rows p.old := law_one p.left p.rows fresh false
    change 2 ∈ law (lift p.left p.special) (expand p.rows) (more p.old)
    rw [law']
    exact List.mem_append.mpr (.inl collision)

def old : List Nat := [0, 1, 2, 3, 4, 5]
def menu := 6 :: old
def population := List.range 40

/-- Column masks, with the bit for row zero at the low end. -/
def table (last : Nat) : Table Nat Nat := fun q r =>
  (if q = 6 then last else
    ([67696066594, 1031798784136, 1099259904240, 261174277068,
      889272978636, 1030807941324][q]?).getD 0).testBit r

def left := table 733007751766
def right := table 727353501029
def seed : Pair := ⟨Nat, Nat, inferInstance, left, right, population, old, 6⟩

private theorem same : Shared left right old := by
  intro q hq
  have ne : q ≠ 6 := fun he => (by decide : 6 ∉ old) (he ▸ hq)
  funext x
  simp [left, right, table, ne]

set_option maxRecDepth 4096 in
private theorem from_counts (full : Full left population menu)
    (names : Named left right population menu)
    (matching : Matched left right population menu 2)
    (a : bellman left population menu 3 = 2) (b : bellman right population menu 3 = 1)
    (u : fixed left population menu 3 = 1) (v : fixed right population menu 3 = 1) :
    Achieves seed 2 40 1 := by
  have other : Full right population menu :=
    fun x hx => (names menu (.refl _) x hx).mp (full x hx)
  exact ⟨(by decide : menu.Nodup), List.nodup_range, rfl, List.length_range, same,
    (by decide +kernel : 2 ∈ law left population old),
    full, other, matching, names,
    (congrArg (Optimum left population menu 3) a).mp (bellman_exact _ _ _ _),
    (congrArg (Optimum right population menu 3) b).mp (bellman_exact _ _ _ _),
    (congrArg (FixedOptimum left population menu 3) u).mp (fixed_exact _ _ _ _),
    (congrArg (FixedOptimum right population menu 3) v).mp (fixed_exact _ _ _ _)⟩


set_option maxHeartbeats 12000000 in
theorem forty : Achieves seed 2 40 1 := by
  apply from_counts
  · exact full_by_flags List.nodup_range (by decide +kernel)
  · exact names_by_flags List.nodup_range (by decide +kernel)
  · apply matched_by_enumeration
    decide +kernel
  all_goals decide +kernel

/-- At order d+2 the counts are 2·2^d and 2^d, on 40·2^d rows. -/
theorem all_orders (d : Nat) :
    Achieves (seed.stage d) (d+2) (2^d*40) (2^d) := by
  induction d with
  | zero => exact forty
  | succ d ih =>
    rw [Pair.stage, Nat.pow_succ, Nat.mul_comm (2^d) 2, Nat.mul_assoc]
    exact ih.step

end ProbeFork.NamedBound.Ratio
