import BoundReplay

/-!
The singleton predicate ignores weights. The score sums the weights of
certified rows, with all rows retained as evidence, including weight zero.
The ordered additive structure comes from Init and permits nonrational weights.
-/

namespace ProbeFork.NamedBound

open Tree Rows Lean.Grind Std
open AddCommMonoid NatModule OrderedAdd

variable {A B Q R M : Type} [NatModule M]

def mass (xs : List A) (w : A → M) : M := (xs.map w).sum

theorem mass_cons (x : A) (xs : List A) (w : A → M) :
    mass (x :: xs) w = w x + mass xs w := by
  rw [mass, mass, List.map_cons, List.sum_cons]

theorem mass_const (xs : List A) (n : M) :
    mass xs (fun _ => n) = xs.length • n := by
  induction xs with
  | nil => rw [List.length_nil, zero_nsmul]; rfl
  | cons x xs ih => rw [mass_cons, ih, List.length_cons, add_one_nsmul, add_comm]

theorem mass_add (xs : List A) (w v : A → M) :
    mass xs (fun x => w x + v x) = mass xs w + mass xs v := by
  induction xs with
  | nil => rw [show mass [] w = 0 by rfl, zero_add]; rfl
  | cons x xs ih =>
    rw [mass_cons, ih, mass_cons, mass_cons, add_assoc, add_left_comm (v x), ← add_assoc]

theorem mass_interchange (xs : List A) (ys : List B) (f : A → B → M) :
    mass xs (fun x => mass ys (f x)) = mass ys (fun y => mass xs (fun x => f x y)) := by
  induction xs with
  | nil =>
    change 0 = mass ys (fun _ => (0 : M))
    rw [mass_const, nsmul_zero]
  | cons x xs ih => simp only [mass_cons, ih, mass_add]

theorem mass_congr (xs : List A) {w v : A → M} (h : ∀ x ∈ xs, w x = v x) :
    mass xs w = mass xs v := by
  unfold mass
  rw [List.map_congr_left h]

def earned (T : Table Q R) (rs : List R) (w : R → M) (t : Tree Q) : M :=
  mass rs (fun x => if hit T rs x t then w x else 0)

section Order
variable [LE M] [IsLinearOrder M] [OrderedAdd M]

theorem mass_mono (xs : List A) {w v : A → M} (h : ∀ x ∈ xs, w x ≤ v x) :
    mass xs w ≤ mass xs v := by
  induction xs with
  | nil => exact le_refl _
  | cons x xs ih =>
    rw [mass_cons, mass_cons]
    exact add_le_add (h x List.mem_cons_self) (ih (fun y hy => h y (List.mem_cons_of_mem x hy)))

theorem mass_nonneg {xs : List A} {w : A → M} (h : ∀ x ∈ xs, 0 ≤ w x) :
    0 ≤ mass xs w := by
  have hl := mass_mono xs (w := fun _ => 0) h
  rwa [mass_const, nsmul_zero] at hl

theorem le_mass {w : A → M} {xs : List A} {x : A} (h : ∀ y ∈ xs, 0 ≤ w y)
    (hx : x ∈ xs) : w x ≤ mass xs w := by
  induction xs with
  | nil => cases hx
  | cons y ys ih =>
    have tail : ∀ z ∈ ys, 0 ≤ w z := fun z hz => h z (List.mem_cons_of_mem _ hz)
    rw [mass_cons]
    rcases List.mem_cons.mp hx with rfl | hx
    · simpa only [add_zero] using add_le_right (w x) (mass_nonneg tail)
    · simpa only [zero_add] using add_le_add (h y List.mem_cons_self) (ih tail hx)

theorem earned_le (T : Table Q R) {rs : List R} {w : R → M} (t : Tree Q)
    (hw : ∀ x ∈ rs, 0 ≤ w x) : earned T rs w t ≤ mass rs w := by
  apply mass_mono
  intro x hx
  split
  · exact le_refl _
  · exact hw x hx

end Order

omit [NatModule M] in
/-- A finite list containing all possible scores suffices even when the
choices are functions on an infinite type. -/
private theorem finite_best [LE M] [IsLinearOrder M] {P : A → Prop} (hp : ∃ x, P x)
    (v : A → M) (ys : List M) : ∃ x, P x ∧ ∀ z, P z → v z ∈ ys → v z ≤ v x := by
  induction ys with
  | nil =>
    obtain ⟨x,hx⟩ := hp
    exact ⟨x,hx,by simp⟩
  | cons y ys ih =>
    obtain ⟨x,hx,top⟩ := ih
    by_cases win : ∃ z, P z ∧ v z = y ∧ v x ≤ v z
    · obtain ⟨z,hz,eq,le⟩ := win
      refine ⟨z,hz,?_⟩
      intro u hu h
      rcases List.mem_cons.mp h with e | m
      · rw [e,eq]; exact le_refl _
      · exact le_trans (top u hu m) le
    · refine ⟨x,hx,?_⟩
      intro u hu h
      rcases List.mem_cons.mp h with e | m
      · exact le_total.resolve_right (fun le => win ⟨u,hu,e,le⟩)
      · exact top u hu m

/-- Every scoring rule that awards a subset of the rows has finite range. -/
theorem indicator_best [LE M] [IsLinearOrder M] {P : A → Prop} (hp : ∃ a, P a)
    (rs : List R) (w : R → M) (p : A → R → Bool) :
    ∃ a, P a ∧ ∀ b, P b →
      mass rs (fun x => if p b x then w x else 0) ≤ mass rs (fun x => if p a x then w x else 0) := by
  obtain ⟨a,ha,top⟩ := finite_best hp (fun b => mass rs (fun x => if p b x then w x else 0))
    ((subsets rs).map (fun ys => mass ys w))
  refine ⟨a,ha,fun b hb => top b hb ?_⟩
  refine List.mem_map.mpr ⟨rs.filter (p b),mem_subsets.mpr List.filter_sublist,?_⟩
  clear top
  induction rs with
  | nil => rfl
  | cons x xs ih =>
    cases h : p b x <;> simp [h, mass_cons, ih, zero_add]

/-- The maximum certified weight over the project's legal trees. -/
def WeightedOptimum [DecidableEq Q] [LE M] (T : Table Q R) (rs : List R) (w : R → M) (menu : List Q)
    (b : Nat) (a : M) : Prop :=
  (∀ t, Fits menu b t → earned T rs w t ≤ a) ∧
  (∃ t, Fits menu b t ∧ earned T rs w t = a)

theorem weighted_attained [DecidableEq Q] [LE M] [IsLinearOrder M] (T : Table Q R) (rs : List R)
    (w : R → M) (menu : List Q) (b : Nat) : ∃ a, WeightedOptimum T rs w menu b a := by
  obtain ⟨t,ht,top⟩ := indicator_best (P := Fits menu b) ⟨stop,.stop⟩ rs w
    (fun u x => hit T rs x u)
  exact ⟨_,top,t,ht,rfl⟩

section Unit

private theorem mass_split (T : Table Q R) (rs : List R) (q : Q) (w : R → Nat) :
    mass rs w = mass (keep T rs q false) w + mass (keep T rs q true) w := by
  induction rs with
  | nil => rfl
  | cons x xs ih =>
    unfold keep at *
    cases h : T q x <;> simp [h, mass_cons] at ih ⊢ <;> omega

/-- At unit weights, row-by-row accounting gives the package's original score. -/
theorem unit_earned (T : Table Q R) (rs : List R) (t : Tree Q) :
    earned T rs (fun _ => (1 : Nat)) t = score T rs t := by
  induction t generalizing rs with
  | stop =>
    simp only [earned, hit, score, singleton, beq_iff_eq, mass_const]
    change rs.length * (if rs.length = 1 then 1 else 0) = _
    split <;> simp_all
  | ask q l r il ir =>
    rw [score, ← il, ← ir]
    unfold earned
    rw [mass_split T rs q]
    congr 1
    · apply mass_congr
      intro x hx
      have he : T q x = false := beq_iff_eq.mp (List.mem_filter.mp hx).2
      simp [hit, he]
    · apply mass_congr
      intro x hx
      have he : T q x = true := beq_iff_eq.mp (List.mem_filter.mp hx).2
      simp [hit, he]

theorem weighted_unit [DecidableEq Q] (T : Table Q R) (rs : List R) (menu : List Q) (b : Nat) :
    WeightedOptimum T rs (fun _ => 1) menu b (bellman T rs menu b) := by
  simpa only [WeightedOptimum, Optimum, unit_earned] using bellman_exact T rs menu b

end Unit

end ProbeFork.NamedBound
