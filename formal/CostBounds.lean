import Balanced

/-!
A minimum-width result for every discrete convex cell cost. At width
k+3 the existence of a gap is equivalent to positive second difference
at size two. At every smaller width no such gap is possible.
-/

namespace ProbeFork

open Lean.Grind Std
open NatModule AddCommMonoid OrderedAdd

variable {Q R S : Type} [DecidableEq Q] {T : Table Q R} {U : Table Q S}
  {rows : List R} {other : List S} {menu : List Q} {k : Nat}

theorem SameCounts.total (hc : SameCounts T U rows other menu k)
    (hm : k ≤ menu.length) : rows.length = other.length := by
  induction k generalizing rows other menu with
  | zero => exact hc [] trivial rfl
  | succ k ih =>
    cases menu with
    | nil => cases hm
    | cons q qs =>
      have ch (i : Bool) := hc.after (q := q) List.mem_cons_self i
      simp only [List.erase_cons_head] at ch
      have hl := Nat.le_of_succ_le_succ hm
      rw [length_split T rows q, length_split U other q, ih (ch false) hl, ih (ch true) hl]

theorem SameCounts.symm (hc : SameCounts T U rows other menu k) :
    SameCounts U T other rows menu k := fun p h l => (hc p h l).symm

variable {A : Type} [IntModule A] [LE A] [LT A] [IsLinearOrder A]
    [LawfulOrderLT A] [OrderedAdd A] {F : Nat → A}

/-- If the menu is affordable, resolving every row minimizes the convex cost. -/
private theorem atomic_lower (hf : Convex F) (n : Nat) : n • F 1 ≤ F n := by
  induction n with
  | zero =>
    rw [zero_nsmul, hf.1]
    exact le_refl _
  | succ n ih =>
    have h := hf.2 0 n (Nat.zero_le _)
    have := hf.1
    rw [add_one_nsmul]
    grind

private theorem count_lower (hf : Convex F) (xs : List Nat) :
    xs.sum • F 1 ≤ cost F xs := by
  induction xs with
  | nil =>
    rw [List.sum_nil, zero_nsmul, cost]
    exact le_refl _
  | cons n ns ih =>
    rw [List.sum_cons, add_nsmul, cost]
    exact add_le_add (atomic_lower hf n) ih

omit [LT A] [IsLinearOrder A] [LawfulOrderLT A] [OrderedAdd A] in
private theorem full_cost (hf : Convex F) (hr : Resolves T rows menu) :
    cost F (law T rows menu) = rows.length • F 1 := by
  induction menu generalizing rows with
  | nil =>
    have h : rows.length ≤ 1 := hr [] trivial rfl
    rw [law, cost, cost, add_zero]
    have : rows.length = 0 ∨ rows.length = 1 := by omega
    rcases this with h0 | h1
    · rw [h0, zero_nsmul, hf.1]
    · rw [h1, one_nsmul]
  | cons q qs ih =>
    have ch (i : Bool) := hr.after (q := q) List.mem_cons_self i
    simp only [List.erase_cons_head] at ch
    rw [law, cost_append, ih (ch false), ih (ch true), ← add_nsmul, ← length_split]

/-- Reproduce any source tree up to the final choice, then choose a
    best-balanced coordinate independently in each destination cell. -/
private theorem reroute_narrow (hf : Convex F)
    (hm : menu.length = k+2 ∨ menu.length = k+3)
    (hflat : menu.length = k+3 → F 2 - F 1 = F 3 - F 2)
    (hu : Resolves U other menu) (hc : SameCounts T U rows other menu k)
    {t : Tree Q} (ht : Fits menu (k+1) t) :
    ∃ u, Fits menu (k+1) u ∧ cost F (leaves U other u) ≤ cost F (leaves T rows t) := by
  induction k generalizing menu rows other t with
  | zero =>
    have hn : rows.length = other.length := hc [] trivial rfl
    cases ht with
    | stop => exact ⟨.stop,.stop,by rw [leaves, leaves, hn]; exact le_refl _⟩
    | @ask _ _ q _ _ _ hl hr =>
      cases hl
      cases hr
      obtain ⟨x,hx,hb⟩ := hu.final_split hm
      refine ⟨.ask x .stop .stop, .ask hx .stop .stop, ?_⟩
      simp only [leaves, List.singleton_append, cost, add_zero]
      exact final_minimum hf hb (by rw [← length_split, ← length_split, hn]) hflat
  | succ k ih =>
    cases ht with
    | stop =>
      have hn := hc.total (by omega)
      exact ⟨.stop,.stop,by rw [leaves, leaves, hn]; exact le_refl _⟩
    | @ask _ _ q _ _ hq hl hr =>
      have he := (List.perm_cons_erase hq).length_eq
      rw [List.length_cons] at he
      have hm' : (menu.erase q).length = k+2 ∨ (menu.erase q).length = k+3 := by omega
      have flat' : (menu.erase q).length = k+3 → F 2 - F 1 = F 3 - F 2 :=
        fun _ => hflat (by omega)
      obtain ⟨l',hl',vl⟩ := ih hm' flat' (hu.after hq false) (hc.after hq false) hl
      obtain ⟨r',hr',vr⟩ := ih hm' flat' (hu.after hq true) (hc.after hq true) hr
      refine ⟨.ask q l' r', .ask hq hl' hr', ?_⟩
      rw [leaves,leaves,cost_append,cost_append]
      exact add_le_add vl vr

private theorem reroute (hf : Convex F) (hm : menu.length ≤ k+3)
    (hflat : menu.length = k+3 → F 2 - F 1 = F 3 - F 2)
    (hn : rows.length = other.length) (hu : Resolves U other menu)
    (hc : SameCounts T U rows other menu k) {t : Tree Q} (ht : Fits menu (k+1) t) :
    ∃ u, Fits menu (k+1) u ∧ cost F (leaves U other u) ≤ cost F (leaves T rows t) := by
  by_cases h : menu.length ≤ k+1
  · refine ⟨batchTree menu, fits_batchTree (List.Sublist.refl _) h, ?_⟩
    rw [leaves_batch, full_cost hf hu, ← hn, ← leaves_mass T rows t]
    exact count_lower hf _
  exact reroute_narrow hf (by omega) hflat hu hc ht

theorem convex_limits (hf : Convex F) (hr : Resolves T rows menu) (hu : Resolves U other menu)
    (hn : rows.length = other.length) (hc : SameCounts T U rows other menu k)
    {x y : A} (hx : AdaptiveMinimum T rows menu (k+1) (cost F) x)
    (hy : AdaptiveMinimum U other menu (k+1) (cost F) y)
    (hgap : x ≠ y) :
    k+3 ≤ menu.length ∧ (menu.length = k+3 → F 2 - F 1 < F 3 - F 2) := by
  have impossible (hm : menu.length ≤ k+3)
      (hflat : menu.length = k+3 → F 2 - F 1 = F 3 - F 2) : False := by
    obtain ⟨t,ht,et⟩ := hx.2
    obtain ⟨u,hu',eu⟩ := hy.2
    obtain ⟨v,hv,ev⟩ := reroute hf hm hflat hn hu hc ht
    obtain ⟨w,hw,ew⟩ := reroute hf hm hflat hn.symm hr hc.symm hu'
    rw [et] at ev
    rw [eu] at ew
    exact hgap (le_antisymm (le_trans (hx.1 w hw) ew) (le_trans (hy.1 v hv) ev))
  constructor
  · by_cases h : menu.length < k+3
    · exact False.elim (impossible (by omega) (fun _ => by omega))
    · omega
  · intro hm
    have hne : F 2 - F 1 ≠ F 3 - F 2 := fun h => impossible (by omega) (fun _ => h)
    have hle := hf.2 1 2 (by decide)
    grind

/-- A witness includes the common old measurements, an unresolved old pair,
    matching profiles, complete separation and a fixed optimum attained by
    the second arm even under adaptive choice. -/
def ConvexGap (F : Nat → A) (k : Nat) : Prop :=
  ∃ p : Pair,
    letI := p.eqQuery
    let qs := p.special :: p.old
    qs.Nodup ∧ qs.length = k+3 ∧ Shared p.left p.right p.old ∧
    2 ∈ law p.left p.rows p.old ∧ Resolves p.left p.rows qs ∧ Resolves p.right p.rows qs ∧
    Matched p.left p.right p.rows qs k ∧
    ∃ x y, x < y ∧ p.Minima (k+1) (cost F) x y

theorem convex_gap_iff (d : Nat) (hf : Convex F) :
    ConvexGap F (d+2) ↔ F 2 - F 1 < F 3 - F 2 := by
  constructor
  · rintro ⟨p,h⟩
    letI := p.eqQuery
    obtain ⟨_,hm,_,_,hr,hu,hc,x,y,hxy,hmin⟩ := h
    exact (convex_limits hf hr hu rfl (hc.counts (Nat.le_refl _))
      hmin.1 hmin.2.1 (by grind)).2 hm
  · intro hs
    letI := (informationPair.stage d).eqQuery
    have h := information_hierarchy d
    exact ⟨informationPair.stage d, h.probes, h.size, h.shared, h.collision,
      resolves_of_profile h.leftDistinct, resolves_of_profile h.rightDistinct,
      h.matched, _, _, information_strict d hs, information_convex d hf⟩

end ProbeFork
