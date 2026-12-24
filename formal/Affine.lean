import TaggedFamily

/-!
Characterization over all finite menu widths. The optimal additive convex
cost is determined at budget k+1 precisely for costs affine on the positive
integers. Zero is treated separately because empty leaves cost zero.
-/

namespace ProbeFork

open Lean.Grind Std
open AddCommMonoid OrderedAdd NatModule

variable {A : Type} [IntModule A] {F : Nat → A}

/-- Constant first differences starting at the step from size one to two. -/
def AffinePositive (F : Nat → A) : Prop :=
  ∀ n : Nat, F (n+2) - F (n+1) = F 2 - F 1

theorem AffinePositive.values (ha : AffinePositive F) (n : Nat) :
    F (n+1) = F 1 + n • slope F := by
  induction n with
  | zero => rw [Nat.zero_add,zero_nsmul,add_zero]
  | succ n ih =>
    have hm : F (n+2) - F (n+1) = slope F := ha n
    rw [add_one_nsmul]
    grind

variable [LE A] [LT A] [IsLinearOrder A] [LawfulOrderLT A] [OrderedAdd A]

private def offset (F : Nat → A) := F 1 - slope F

omit [LT A] [IsLinearOrder A] [LawfulOrderLT A] [OrderedAdd A] in
private theorem affine_cell (hf : Convex F) (ha : AffinePositive F) (n : Nat) :
    F n = n • slope F + (if n=0 then 0 else offset F) := by
  cases n with
  | zero => rw [hf.1, zero_nsmul, zero_add, ite_eq_left rfl]
  | succ n =>
    rw [ha.values,add_one_nsmul,ite_eq_right (Nat.succ_ne_zero _)]
    unfold offset
    grind

private theorem affine_split (hf : Convex F) (ha : AffinePositive F)
    {a b x y : Nat} (hu : 0 < a) (hv : 0 < b) (hs : a+b=x+y) :
    F a + F b ≤ F x + F y := by
  have hc : offset F ≤ 0 := by
    have := hf.2 0 1 (by decide)
    have hz := hf.1
    unfold offset slope
    grind
  have hm : a • slope F + b • slope F = x • slope F + y • slope F := by
    rw [← add_nsmul, ← add_nsmul, hs]
  rw [affine_cell hf ha a, affine_cell hf ha b, affine_cell hf ha x, affine_cell hf ha y,
    ite_eq_right (Nat.ne_of_gt hu), ite_eq_right (Nat.ne_of_gt hv)]
  split <;> split <;> grind

variable {Q R S : Type} [DecidableEq Q] {T : Table Q R} {U : Table Q S}
  {rows : List R} {other : List S} {menu : List Q} {k : Nat}

/-- Any nontrivial final split is optimal for such a cost. -/
private theorem affine_route (hf : Convex F) (ha : AffinePositive F)
    (hm : k ≤ menu.length) (hu : Resolves U other menu)
    (hc : SameCounts T U rows other menu k)
    {t : Tree Q} (ht : Fits menu (k+1) t) :
    ∃ u, Fits menu (k+1) u ∧ (0 < k → root t = root u) ∧
      cost F (leaves U other u) ≤ cost F (leaves T rows t) := by
  induction k generalizing menu rows other t with
  | zero =>
    have hn : rows.length = other.length := hc [] trivial rfl
    cases ht with
    | stop => exact ⟨.stop,.stop,fun _ => rfl, by rw [leaves, leaves, hn]; exact le_refl _⟩
    | @ask _ _ q _ _ hq hl hr =>
      cases hl
      cases hr
      by_cases h : 2 ≤ other.length
      · obtain ⟨x,hx,hl,hr⟩ := hu.splitter h
        refine ⟨.ask x .stop .stop,.ask hx .stop .stop,by omega,?_⟩
        simp only [leaves,List.singleton_append,cost,add_zero]
        exact affine_split hf ha hl hr (by rw [← length_split, ← length_split, hn])
      · refine ⟨.ask q .stop .stop,.ask hq .stop .stop,fun _ => rfl,?_⟩
        simp only [leaves,List.singleton_append,cost,add_zero]
        have hs := length_split U other q
        apply balanced_minimum hf
        · unfold Balanced
          omega
        · rw [← length_split, ← length_split, hn]
  | succ k ih =>
    cases ht with
    | stop =>
      have hn := hc.total hm
      exact ⟨.stop,.stop,fun _ => rfl, by rw [leaves,leaves,hn]; exact le_refl _⟩
    | @ask _ _ q _ _ hq hl hr =>
      have he := (List.perm_cons_erase hq).length_eq
      rw [List.length_cons] at he
      have hm' : k ≤ (menu.erase q).length := by omega
      obtain ⟨l',hl',_,vl⟩ := ih hm' (hu.after hq false) (hc.after hq false) hl
      obtain ⟨r',hr',_,vr⟩ := ih hm' (hu.after hq true) (hc.after hq true) hr
      refine ⟨.ask q l' r',.ask hq hl' hr',fun _ => rfl,?_⟩
      rw [leaves, leaves, cost_append,cost_append]
      exact add_le_add vl vr

theorem affine_determines (hf : Convex F) (ha : AffinePositive F)
    (hn : rows.length = other.length) (hr : Resolves T rows menu) (hu : Resolves U other menu)
    (hc : SameCounts T U rows other menu k)
    {x y : A} (hx : AdaptiveMinimum T rows menu (k+1) (cost F) x)
    (hy : AdaptiveMinimum U other menu (k+1) (cost F) y) : x = y := by
  by_cases eq : x = y
  · exact eq
  have hm : k ≤ menu.length :=
    Nat.le_trans (by omega : k ≤ k+3) (convex_limits hf hr hu hn hc hx hy eq).1
  obtain ⟨t,ht,et⟩ := hx.2
  obtain ⟨u,hv,eu⟩ := hy.2
  obtain ⟨v,hv',_,iv⟩ := affine_route hf ha hm hu hc ht
  obtain ⟨w,hw,_,iw⟩ := affine_route hf ha hm hr hc.symm hv
  rw [et] at iv
  rw [eu] at iw
  exact le_antisymm (le_trans (hx.1 _ hw) iw) (le_trans (hy.1 _ hv') iv)

/-- A gap witness has one changed probe, an unresolved old pair and
    complete refinement, with equality of all fixed profiles and all
    labeled laws through order k. Its fixed cost equals B's adaptive cost. -/
def GapAtSomeWidth (F : Nat → A) (k : Nat) : Prop :=
  ∃ (p : Pair) (n w : Nat) (x y : A),
    Tagged.Valid p k n w ∧ x < y ∧ p.Minima (k+1) (cost F) x y

theorem convex_characterization (hf : Convex F) (d : Nat) :
    GapAtSomeWidth F (d+2) ↔ ¬ AffinePositive F := by
  constructor
  · rintro ⟨p,_,_,x,y,h,hxy,hm⟩ ha
    letI := p.eqQuery
    have eq := affine_determines hf ha rfl (resolves_of_profile h.leftDistinct)
      (resolves_of_profile h.rightDistinct) (h.matched.counts (Nat.le_refl _)) hm.1 hm.2.1
    exact (show x ≠ y from by grind) eq
  intro hn
  have pos : ∃ m : Nat, F (m+2) - F (m+1) < F (m+3) - F (m+2) := by
    apply Classical.byContradiction
    intro h
    apply hn
    intro n
    induction n with
    | zero => rfl
    | succ n ih =>
      have hs := hf.2 (n+1) (n+2) (by omega)
      have hne : ¬ F (n+2) - F (n+1) < F (n+3) - F (n+2) :=
        fun hv => h ⟨n,hv⟩
      grind
  obtain ⟨m,hs⟩ := pos
  exact ⟨_,_,_,_,_,Tagged.valid m d, Tagged.strict m d hs, Tagged.minima m d hf⟩

end ProbeFork
