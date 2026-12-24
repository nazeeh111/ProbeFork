import CostBounds
import Gap

/-!
Necessity of the fixed-width curvature criterion. The argument uses only
complete separation and the labeled counts at order k. In particular,
the two tables need not differ in a single column, and no agreement of
unlabeled profiles is required.
-/

namespace ProbeFork

variable {Q R S : Type} [DecidableEq Q] {T : Table Q R} {U : Table Q S}
  {rows : List R} {other : List S} {menu : List Q} {q : Q} {n k : Nat}

theorem Resolves.side_capacity (h : Resolves T rows menu) (hq : q ∈ menu) (i : Bool) :
    (keep T rows q i).length ≤ 2^(menu.length-1) := by
  have hl := (List.perm_cons_erase hq).length_eq
  rw [List.length_cons] at hl
  rw [hl,Nat.add_sub_cancel]
  exact (h.after hq i).capacity

/-- A coordinate splitting two missing words. If either half of the cube is
    full, descend into the other half and lift its split. This proof counts
    vacancies without constructing an explicit complement of the table. -/
theorem Resolves.split_missing (h : Resolves T rows menu)
    (hv : rows.length + 2 ≤ 2^menu.length) :
    ∃ x ∈ menu, (keep T rows x false).length < 2^(menu.length-1) ∧
      (keep T rows x true).length < 2^(menu.length-1) := by
  induction menu generalizing rows with
  | nil =>
    have : rows.length+2 ≤ 1 := hv
    omega
  | cons x xs ih =>
    have child (i : Bool) := h.after (q := x) List.mem_cons_self i
    simp only [List.erase_cons_head] at child
    rw [List.length_cons,Nat.pow_succ] at hv
    rw [List.length_cons,Nat.add_sub_cancel]
    have hs := length_split T rows x
    by_cases both : (keep T rows x false).length < 2^xs.length ∧
        (keep T rows x true).length < 2^xs.length
    · exact ⟨x,List.mem_cons_self,both⟩
    obtain ⟨i,hi⟩ : ∃ i, (keep T rows x i).length + 2 ≤ 2^xs.length := by
      by_cases h₀ : (keep T rows x false).length < 2^xs.length
      · exact ⟨false, by omega⟩
      · exact ⟨true, by omega⟩
    obtain ⟨y,hy,hy₀,hy₁⟩ := ih (child i) hi
    have cap : 2^xs.length = 2^(xs.length-1) * 2 := by
      have hl := (List.perm_cons_erase hy).length_eq
      rw [hl,List.length_cons,Nat.add_sub_cancel,Nat.pow_succ]
    have combine (j : Bool) (hj : (keep T (keep T rows x i) y j).length < 2^(xs.length-1)) :
        (keep T rows y j).length < 2^xs.length := by
      have hb := length_split T (keep T rows y j) x
      rw [keep_comm T rows y x j false, keep_comm T rows y x j true] at hb
      have lo := (child false).side_capacity hy j
      have hi' := (child true).side_capacity hy j
      cases i <;> omega
    exact ⟨y,List.mem_cons_of_mem x hy,combine false hy₀,combine true hy₁⟩

/-- Away from the two endpoints, a split can leave both children nonempty
    and nonfull. For small cells split survivors, for large cells split holes. -/
theorem Resolves.interior (h : Resolves T rows menu) (hm : menu.length = n+1)
    (lo : 2 ≤ rows.length) (hi : rows.length+2 ≤ 2^menu.length) :
    ∃ x ∈ menu, (0 < (keep T rows x false).length ∧ (keep T rows x false).length < 2^n) ∧
      (0 < (keep T rows x true).length ∧ (keep T rows x true).length < 2^n) := by
  by_cases small : rows.length ≤ 2^n
  · obtain ⟨x,hx,h₀,h₁⟩ := h.splitter lo
    have := length_split T rows x
    exact ⟨x,hx,by omega⟩
  · obtain ⟨x,hx,h₀,h₁⟩ := h.split_missing hi
    rw [hm,Nat.add_sub_cancel] at h₀ h₁
    have := length_split T rows x
    exact ⟨x,hx,by omega⟩

open Lean.Grind Std
open AddCommMonoid OrderedAdd NatModule

variable {A : Type} [IntModule A]

/-- Vanishing second differences at the indices 2 through L-2. -/
def FlatInterior (F : Nat → A) (L : Nat) : Prop :=
  ∀ r, 2 ≤ r → r+2 ≤ L → F (r+1) - F r = F r - F (r-1)

private def supportingLine (F : Nat → A) (j : Nat) : A :=
  j • (F 2 - F 1) + (F 1 - (F 2 - F 1))

private theorem supporting_succ (F : Nat → A) (j : Nat) :
    supportingLine F (j+1) = supportingLine F j + (F 2 - F 1) := by
  unfold supportingLine
  rw [add_one_nsmul]
  grind

private theorem FlatInterior.slope {F : Nat → A} {L : Nat} (h : FlatInterior F L)
    (j : Nat) (hj : j+3 ≤ L) : F (j+2) - F (j+1) = F 2 - F 1 := by
  induction j with
  | zero => rfl
  | succ j ih =>
    have he := h (j+2) (by omega) (by omega)
    rw [show j+2-1 = j+1 by omega] at he
    exact he.trans (ih (by omega))

private theorem FlatInterior.on_line {F : Nat → A} {L : Nat} (h : FlatInterior F L)
    (j : Nat) (hp : 0 < j) (hl : j < L) : F j = supportingLine F j := by
  cases j with
  | zero => cases hp
  | succ j =>
    induction j with
    | zero =>
      unfold supportingLine
      rw [one_nsmul]
      grind
    | succ j ih =>
      have h₁ := ih (by omega) (by omega)
      have h₂ := h.slope j (by omega)
      rw [supporting_succ F (j+1)]
      grind

variable [LE A] [LT A] [IsLinearOrder A] [LawfulOrderLT A] [OrderedAdd A] {F : Nat → A}

private theorem supporting_below (hf : Convex F) (j : Nat) : supportingLine F j ≤ F j := by
  cases j with
  | zero =>
    rw [supportingLine,zero_nsmul,zero_add]
    have := hf.2 0 1 (by decide)
    have hz := hf.1
    grind
  | succ j =>
    induction j with
    | zero =>
      unfold supportingLine
      rw [one_nsmul]
      grind
    | succ j ih =>
      rw [supporting_succ F (j+1)]
      have := hf.2 1 (j+1) (by omega)
      grind

private theorem interior_min (hf : Convex F) {L : Nat} (h : FlatInterior F L)
    {a b x y : Nat} (ha : 0 < a ∧ a < L) (hb : 0 < b ∧ b < L)
    (hs : a+b=x+y) : F a + F b ≤ F x + F y := by
  rw [h.on_line a ha.1 ha.2,h.on_line b hb.1 hb.2]
  apply le_trans _ (OrderedAdd.add_le_add (supporting_below hf x) (supporting_below hf y))
  have hm : a • (F 2-F 1) + b • (F 2-F 1) = x • (F 2-F 1) + y • (F 2-F 1) := by
    rw [← add_nsmul, ← add_nsmul, hs]
  unfold supportingLine
  grind

private theorem final_coordinate (hf : Convex F) (hflat : FlatInterior F (2^n))
    (hm : menu.length = n+1) (hn : rows.length = other.length)
    (ht : Resolves T rows menu) (hu : Resolves U other menu) (hq : q ∈ menu) :
    ∃ p ∈ menu,
      F (keep U other p false).length + F (keep U other p true).length ≤
      F (keep T rows q false).length + F (keep T rows q true).length := by
  by_cases mid : 2 ≤ other.length ∧ other.length+2 ≤ 2^menu.length
  · obtain ⟨p,hp,ha,hb⟩ := hu.interior hm mid.1 mid.2
    exact ⟨p,hp,interior_min hf hflat ha hb (by rw [← length_split,← length_split,hn])⟩
  refine ⟨q,hq,?_⟩
  have tx := ht.side_capacity hq false
  have ty := ht.side_capacity hq true
  have ux := hu.side_capacity hq false
  have uy := hu.side_capacity hq true
  rw [hm,Nat.add_sub_cancel] at tx ty ux uy
  rw [hm,Nat.pow_succ] at mid
  have hl := length_split T rows q
  have hr := length_split U other q
  have fixed :
      ((keep U other q false).length = (keep T rows q false).length ∧
        (keep U other q true).length = (keep T rows q true).length) ∨
      ((keep U other q false).length = (keep T rows q true).length ∧
        (keep U other q true).length = (keep T rows q false).length) := by omega
  rcases fixed with ⟨h₀,h₁⟩ | ⟨h₀,h₁⟩
  · rw [h₀,h₁]; exact le_refl _
  · rw [h₀,h₁,add_comm]; exact le_refl _

/-- Match the entire prefix through k purchases, reoptimizing only the
    last coordinate. A positive k therefore preserves a forced first action. -/
theorem width_transfer (hf : Convex F) (hflat : FlatInterior F (2^n))
    (hm : menu.length = k+n+1)
    (hr : Resolves T rows menu) (hu : Resolves U other menu)
    (hc : SameCounts T U rows other menu k) {t : Tree Q} (ht : Fits menu (k+1) t) :
    ∃ u, Fits menu (k+1) u ∧ (0 < k → root t = root u) ∧
      cost F (leaves U other u) ≤ cost F (leaves T rows t) := by
  induction k generalizing menu rows other t with
  | zero =>
    have hn : rows.length = other.length := hc [] trivial rfl
    cases ht with
    | stop => exact ⟨.stop,.stop,fun _ => rfl,by rw [leaves,leaves,hn]; exact le_refl _⟩
    | @ask _ _ x _ _ hx hl hr' =>
      cases hl
      cases hr'
      obtain ⟨p,hp,he⟩ := final_coordinate hf hflat (by omega) hn hr hu hx
      refine ⟨.ask p .stop .stop,.ask hp .stop .stop,by omega,?_⟩
      simpa only [leaves,List.singleton_append,cost,add_zero] using he
  | succ k ih =>
    cases ht with
    | stop =>
      have hn := hc.total (by omega)
      exact ⟨.stop,.stop,fun _ => rfl,by rw [leaves,leaves,hn]; exact le_refl _⟩
    | @ask _ _ x _ _ hx hl hr' =>
      have he := (List.perm_cons_erase hx).length_eq
      rw [List.length_cons] at he
      have hm' : (menu.erase x).length = k+n+1 := by omega
      obtain ⟨l',fl,_,vl⟩ := ih hm' (hr.after hx false) (hu.after hx false) (hc.after hx false) hl
      obtain ⟨r',fr,_,vr⟩ := ih hm' (hr.after hx true) (hu.after hx true) (hc.after hx true) hr'
      refine ⟨.ask x l' r',.ask hx fl fr,fun _ => rfl,?_⟩
      rw [leaves, leaves, cost_append, cost_append]
      exact OrderedAdd.add_le_add vl vr

theorem width_determines (hf : Convex F) (hflat : FlatInterior F (2^n))
    (hm : menu.length = k+n+1)
    (hr : Resolves T rows menu) (hu : Resolves U other menu)
    (hc : SameCounts T U rows other menu k)
    {x y : A} (hx : AdaptiveMinimum T rows menu (k+1) (cost F) x)
    (hy : AdaptiveMinimum U other menu (k+1) (cost F) y) : x = y := by
  obtain ⟨t,ht,et⟩ := hx.2
  obtain ⟨u,hv,eu⟩ := hy.2
  obtain ⟨v,hv',_,iv⟩ := width_transfer hf hflat hm hr hu hc ht
  obtain ⟨w,hw,_,iw⟩ := width_transfer hf hflat hm hu hr hc.symm hv
  rw [et] at iv
  rw [eu] at iw
  exact le_antisymm (le_trans (hx.1 _ hw) iw) (le_trans (hy.1 _ hv') iv)

/-- A gap requires a positive second difference at an interior index.
    This statement includes the small widths whose interior is empty. -/
theorem curvature_required (hf : Convex F) (hn : rows.length = other.length)
    (hr : Resolves T rows menu) (hu : Resolves U other menu)
    (hc : SameCounts T U rows other menu k)
    {x y : A} (hx : AdaptiveMinimum T rows menu (k+1) (cost F) x)
    (hy : AdaptiveMinimum U other menu (k+1) (cost F) y) (gap : x ≠ y) :
    ∃ r, 2 ≤ r ∧ r+2 ≤ 2^(menu.length-k-1) ∧ F r - F (r-1) < F (r+1) - F r := by
  have hsize := (convex_limits hf hr hu hn hc hx hy gap).1
  apply Classical.byContradiction
  intro h
  apply gap
  have flat : FlatInterior F (2^(menu.length-k-1)) := by
    intro r lo hi
    have hne : ¬ F r - F (r-1) < F (r+1) - F r := fun hs => h ⟨r,lo,hi,hs⟩
    have hc' := hf.2 (r-1) r (by omega)
    rw [show r-1+1 = r by omega] at hc'
    grind
  exact width_determines hf flat (by omega) hr hu hc hx hy

end ProbeFork
