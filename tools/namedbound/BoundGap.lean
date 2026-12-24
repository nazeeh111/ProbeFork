import BoundMass

/-!
A finite list of candidate corrections covers all rows. Each row certified in
A is certified by at least one associated B tree. This also yields a support
bound and a bound in terms of the mass of any one correction.
-/

namespace ProbeFork.NamedBound

open Rows Lean.Grind Std
open AddCommMonoid NatModule OrderedAdd

variable {Q R : Type} {T U : Table Q R} {rs : List R} {menu changed : List Q}
  {b d : Nat} {fs : List (Q → Bool)}

/-- The two menus may differ on these coordinates. Only entries on the
named rows in the public menu matter. -/
def OutsideEqual (T U : Table Q R) (rs : List R) (menu changed : List Q) : Prop :=
  ∀ q ∈ menu, q ∉ changed → ∀ x ∈ rs, T q x = U q x

theorem outside_single {e : Q} {old : List Q} (hs : Shared T U old) :
    OutsideEqual T U rs (e :: old) [e] := by
  intro q hq ne x _
  rcases List.mem_cons.mp hq with rfl | h
  · exact False.elim (ne List.mem_cons_self)
  · exact congrFun (hs q h) x

def Covers (T U : Table Q R) (rs : List R) (menu : List Q) (fs : List (Q → Bool)) : Prop :=
  ∀ x ∈ rs, ∃ f ∈ fs, Explains T U menu x f

theorem Covers.symm (h : Covers T U rs menu fs) : Covers U T rs menu fs := by
  intro x hx
  obtain ⟨f, hf, he⟩ := h x hx
  exact ⟨f, hf, he.symm⟩

variable [DecidableEq Q]

def extend (q : Q) (y : Bool) (f : Q → Bool) (u : Q) : Bool :=
  if u = q then y else f u

/-- All correction words on a specified list of measurements. -/
def settings : List Q → List (Q → Bool)
  | [] => [fun _ => false]
  | q :: qs =>
    (settings qs).map (extend q false) ++ (settings qs).map (extend q true)

theorem settings_size (qs : List Q) : (settings qs).length = 2^qs.length := by
  induction qs with
  | nil => rfl
  | cons q qs ih =>
    rw [settings, List.length_append, List.length_map, List.length_map, ih, List.length_cons,
      Nat.pow_succ, Nat.mul_two]

theorem extendible (qs : List Q) (g : Q → Bool) :
    ∃ f ∈ settings qs, ∀ u, f u = if u ∈ qs then g u else false := by
  induction qs with
  | nil => exact ⟨_, List.mem_cons_self, by simp⟩
  | cons q qs ih =>
    obtain ⟨f, hf, he⟩ := ih
    refine ⟨extend q (g q) f, ?_, ?_⟩
    · rw [settings, List.mem_append]
      cases g q
      · exact .inl (List.mem_map.mpr ⟨f, hf, rfl⟩)
      · exact .inr (List.mem_map.mpr ⟨f, hf, rfl⟩)
    · intro u
      by_cases hu : u = q
      · subst u; simp [extend]
      · simp [extend, hu, he]

theorem settings_cover (h : OutsideEqual T U rs menu changed) :
    Covers T U rs menu (settings changed) := by
  intro x hx
  obtain ⟨f, hf, he⟩ := extendible changed (fun q => color T U q x)
  refine ⟨f, hf, ?_⟩
  intro q hq
  rw [he]
  split
  · rfl
  · next no => simp [color, h q hq no x hx]

section Prior
variable {M : Type} [NatModule M] {w : R → M} {a c : M}

def agrees (T U : Table Q R) (menu : List Q) (f : Q → Bool) (x : R) : Bool :=
  menu.all (fun q => f q == color T U q x)

omit [DecidableEq Q] in
theorem agrees_iff {x : R} {f : Q → Bool} :
    agrees T U menu f x = true ↔ Explains T U menu x f := by
  simp [agrees, Explains]

/-- Weight of all rows having this correction, including any misses. -/
def coveredMass (T U : Table Q R) (rs : List R) (w : R → M) (menu : List Q)
    (f : Q → Bool) : M :=
  mass rs (fun x => if agrees T U menu f x then w x else 0)

omit [DecidableEq Q] in
theorem covered_symm (T U : Table Q R) (rs : List R) (w : R → M) (menu : List Q)
    (f : Q → Bool) :
    coveredMass T U rs w menu f = coveredMass U T rs w menu f := by
  unfold coveredMass agrees
  simp only [color_symm T U]

variable [LE M] [IsLinearOrder M] [OrderedAdd M]

omit [DecidableEq Q] in
private theorem selected_nonneg (hw : ∀ x ∈ rs, 0 ≤ w x) (p : R → Bool) :
    0 ≤ mass rs (fun x => if p x then w x else 0) := by
  apply mass_nonneg
  intro x hx
  split
  · exact hw x hx
  · exact le_refl _

omit [DecidableEq Q] in
/-- Charge each selected row to at least one of the corrections that explains it. -/
private theorem cover_sum (h : Covers T U rs menu fs) (hw : ∀ x ∈ rs, 0 ≤ w x)
    (p : R → Bool) (g : (Q → Bool) → R → Bool)
    (ok : ∀ x ∈ rs, ∀ f, Explains T U menu x f → p x = true → g f x = true) :
    mass rs (fun x => if p x then w x else 0) ≤
    mass fs (fun f => mass rs (fun x => if g f x then w x else 0)) := by
  rw [mass_interchange]
  apply mass_mono
  intro x hx
  have nn : ∀ f ∈ fs, 0 ≤ (if g f x then w x else 0) := by
    intro f _
    split
    · exact hw x hx
    · exact le_refl _
  split
  · next hp =>
    obtain ⟨f, hf, he⟩ := h x hx
    have best := le_mass (w := fun i => if g i x then w x else 0) nn hf
    rwa [ite_eq_left (ok x hx f he hp)] at best
  · exact mass_nonneg nn

theorem support_bound (nd : rs.Nodup) (hn : Named T U rs menu)
    (h : Covers T U rs menu fs) (hw : ∀ x ∈ rs, 0 ≤ w x)
    (ha : WeightedOptimum T rs w menu b a) (hc : WeightedOptimum U rs w menu b c) :
    a ≤ fs.length • c := by
  obtain ⟨t, ht, top⟩ := ha.2
  rw [← top, ← mass_const]
  apply le_trans (cover_sum h hw (fun x => hit T rs x t) (fun f x => hit U rs x (replay f t))
    (fun _ hx _ he => transferable hn nd hx ht he))
  exact mass_mono _ (fun f _ => hc.1 _ (fits_replay f ht))

theorem additive_bound (nd : rs.Nodup) (hn : Named T U rs menu)
    (hw : ∀ x ∈ rs, 0 ≤ w x)
    (ha : WeightedOptimum T rs w menu b a) (hc : WeightedOptimum U rs w menu b c)
    (f : Q → Bool) :
    a + coveredMass T U rs w menu f ≤ c + mass rs w := by
  obtain ⟨t, ht, top⟩ := ha.2
  apply le_trans _ (add_le_left (hc.1 _ (fits_replay f ht)) (mass rs w))
  rw [← top, earned, coveredMass, earned, ← mass_add, ← mass_add]
  apply mass_mono
  intro x hx
  have nn : 0 ≤ (if hit U rs x (replay f t) then w x else 0) := by
    split
    · exact hw x hx
    · exact le_refl _
  by_cases hA : hit T rs x t = true
  · by_cases he : agrees T U menu f x = true
    · have hB := transferable hn nd hx ht (agrees_iff.mp he) hA
      simp [he, hA, hB]
    · rw [ite_eq_left hA, ite_eq_right he, add_zero]
      simpa only [zero_add] using add_le_left nn (w x)
  · rw [ite_eq_right hA]
    apply add_le_add nn
    split
    · exact le_refl _
    · exact hw x hx

omit [DecidableEq Q] in
/-- A globally most likely correction exists and has at least average mass.
This allows repeated corrections and covers smaller than the full binary cube. -/
theorem largest_correction (h : Covers T U rs menu fs) (bound : fs.length ≤ d)
    (hw : ∀ x ∈ rs, 0 ≤ w x) :
    ∃ f, (∀ g, coveredMass T U rs w menu g ≤ coveredMass T U rs w menu f) ∧
      mass rs w ≤ d • coveredMass T U rs w menu f := by
  obtain ⟨f,_,top⟩ := indicator_best (P := fun _ => True) ⟨fun _ => false,trivial⟩
    rs w (agrees T U menu)
  let m := coveredMass T U rs w menu f
  refine ⟨f, fun g => top g trivial, ?_⟩
  have sum := cover_sum h hw (fun _ => true) (agrees T U menu)
    (fun _ _ _ he _ => agrees_iff.mpr he)
  calc
    mass rs w ≤ mass fs (coveredMass T U rs w menu) := sum
    _ ≤ mass fs (fun _ => m) := mass_mono _ (fun g _ => top g trivial)
    _ = fs.length • m := mass_const _ _
    _ ≤ d • m := nsmul_le_nsmul_of_le_of_le_of_nonneg bound (le_refl _)
      (selected_nonneg hw (agrees T U menu f))

private theorem optimum_nonneg (hw : ∀ x ∈ rs, 0 ≤ w x)
    (ha : WeightedOptimum T rs w menu b a) : 0 ≤ a := by
  obtain ⟨t,_,ht⟩ := ha.2
  rw [← ht]
  exact selected_nonneg hw _

/-- Both bounds for an arbitrary common prior. Additive comparisons
avoid division, subtraction and any rationality restriction. -/
theorem weighted_gap (nd : rs.Nodup) (hn : Named T U rs menu)
    (h : Covers T U rs menu fs) (bound : fs.length ≤ d)
    (hw : ∀ x ∈ rs, 0 ≤ w x)
    (ha : WeightedOptimum T rs w menu b a) (hc : WeightedOptimum U rs w menu b c) :
    a ≤ d • c ∧ c ≤ d • a ∧
    ∃ f, let m := coveredMass T U rs w menu f
         (∀ g, coveredMass T U rs w menu g ≤ m) ∧ mass rs w ≤ d • m ∧
         a + m ≤ c + mass rs w ∧ c + m ≤ a + mass rs w := by
  obtain ⟨f,top,avg⟩ := largest_correction h bound hw
  refine ⟨le_trans (support_bound nd hn h hw ha hc)
    (nsmul_le_nsmul_of_le_of_le_of_nonneg bound (le_refl _) (optimum_nonneg hw hc)),
    le_trans (support_bound nd hn.symm h.symm hw hc ha)
    (nsmul_le_nsmul_of_le_of_le_of_nonneg bound (le_refl _) (optimum_nonneg hw ha)),
    f,top,avg,additive_bound nd hn hw ha hc f,?_⟩
  rw [covered_symm]
  exact additive_bound nd hn.symm hw hc ha f

theorem weighted_replacements (nd : rs.Nodup) (hn : Named T U rs menu)
    (he : OutsideEqual T U rs menu changed) (bound : changed.length ≤ d)
    (hw : ∀ x ∈ rs, 0 ≤ w x)
    (ha : WeightedOptimum T rs w menu b a) (hc : WeightedOptimum U rs w menu b c) :
    a ≤ (2^d : Nat) • c ∧ c ≤ (2^d : Nat) • a ∧
    ∃ f, let m := coveredMass T U rs w menu f
         (∀ g, coveredMass T U rs w menu g ≤ m) ∧ mass rs w ≤ (2^d : Nat) • m ∧
         a + m ≤ c + mass rs w ∧ c + m ≤ a + mass rs w := by
  apply weighted_gap nd hn (settings_cover he) _ hw ha hc
  rw [settings_size]
  exact Nat.pow_le_pow_right (by decide) bound

end Prior

private theorem difference {a c m n : Nat} (le : a ≤ n) (h : a ≤ m*c) :
    m*(a-c) ≤ (m-1)*n := by
  apply Nat.le_trans _ (Nat.mul_le_mul_left (m-1) le)
  rw [Nat.mul_sub, Nat.sub_mul, Nat.one_mul]
  omega

/-- General d-column bound for the same Bellman optima as the rest of the project. -/
theorem replacements (nd : rs.Nodup) (hn : Named T U rs menu)
    (he : OutsideEqual T U rs menu changed) (bound : changed.length ≤ d) (b : Nat) :
    let a := bellman T rs menu b
    let c := bellman U rs menu b
    a ≤ 2^d*c ∧ c ≤ 2^d*a ∧
    2^d * max (a-c) (c-a) ≤ (2^d-1) * rs.length := by
  have h := weighted_replacements nd hn he bound (fun _ _ => Nat.zero_le _)
    (weighted_unit T rs menu b) (weighted_unit U rs menu b)
  refine ⟨h.1, h.2.1, ?_⟩
  let a := bellman T rs menu b
  let c := bellman U rs menu b
  rcases Nat.le_total (a-c) (c-a) with hi | hi
  · rw [Nat.max_eq_right hi]
    exact difference (bellman_le_rows U rs menu b) h.2.1
  · rw [Nat.max_eq_left hi]
    exact difference (bellman_le_rows T rs menu b) h.1

theorem one_replacement {e : Q} {old : List Q} (nd : rs.Nodup)
    (hn : Named T U rs (e :: old)) (hs : Shared T U old) (b : Nat) :
    let a := bellman T rs (e :: old) b
    let c := bellman U rs (e :: old) b
    a ≤ 2*c ∧ c ≤ 2*a ∧ 2 * max (a-c) (c-a) ≤ rs.length := by
  have h := replacements nd hn (outside_single hs) (d := 1) (Nat.le_refl _) b
  simpa using h

end ProbeFork.NamedBound
