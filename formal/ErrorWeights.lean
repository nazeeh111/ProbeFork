import GreatestGap

/-!
Exact scaling also holds for nonnegative weights in an arbitrary
linearly ordered additive group, with no rationality assumption. Let
p be the clean weight and r the weight per possible error location.
-/

namespace ProbeFork.Robust

open Lean.Grind Std
open AddCommMonoid AddCommGroup NatModule OrderedAdd

variable {Q : Type} [DecidableEq Q] {xs : List Q} {S : Support Q}
  {b n g k : Nat} {t : Tree Q}

private def trees (xs : List Q) : Nat → List (Tree Q)
  | 0 => [.stop]
  | b+1 => .stop :: xs.flatMap fun i =>
    let rest := trees (xs.erase i) b
    rest.flatMap fun l => rest.map (fun r => .ask i l r)

private theorem mem_trees (h : Fits xs b t) : t ∈ trees xs b := by
  induction h with
  | @stop _ b => cases b <;> exact List.mem_cons_self
  | @ask _ _ i l r hi _ _ hl hr =>
    exact List.mem_cons_of_mem _ (List.mem_flatMap.mpr ⟨i,hi,List.mem_flatMap.mpr
      ⟨l,hl,List.mem_map.mpr ⟨r,hr,rfl⟩⟩⟩)

variable {A : Type} [IntModule A] [LE A] [LT A] [IsLinearOrder A] [LawfulOrderLT A]
  [OrderedAdd A] {p r x y : A}

noncomputable def payment (xs : List Q) (S : Support Q) (p r : A) (t : Tree Q) : A :=
  clean xs S t • p + faults xs S t • r

def Award (xs : List Q) (S : Support Q) (b : Nat) (p r x : A) : Prop :=
  (∀ t, Fits xs b t → payment xs S p r t ≤ x) ∧
  ∃ t, Fits xs b t ∧ payment xs S p r t = x

omit [LT A] [LawfulOrderLT A] [OrderedAdd A] in
theorem award_exists (xs : List Q) (S : Support Q) (b : Nat) (p r : A) :
    ∃ x, Award xs S b p r x := by
  let v := payment xs S p r
  have aux : ∀ l : List (Tree Q), ∃ t, Fits xs b t ∧ ∀ u ∈ l, Fits xs b u → v u ≤ v t := by
    intro l
    induction l with
    | nil => exact ⟨.stop,.stop,by simp⟩
    | cons w ws ih =>
      obtain ⟨t,ht,h⟩ := ih
      by_cases ok : Fits xs b w
      · rcases le_total (a := v t) (b := v w) with he | he
        · refine ⟨w,ok,?_⟩
          intro u hu gu
          rcases List.mem_cons.mp hu with rfl | hm
          · exact le_refl _
          · exact le_trans (h _ hm gu) he
        · refine ⟨t,ht,?_⟩
          intro u hu gu
          rcases List.mem_cons.mp hu with rfl | hm
          · exact he
          · exact h _ hm gu
      · refine ⟨t,ht,?_⟩
        intro u hu gu
        exact h _ ((List.mem_cons.mp hu).resolve_left (fun e => ok (e ▸ gu))) gu
  obtain ⟨t,ht,h⟩ := aux (trees xs b)
  exact ⟨v t,fun _ hu => h _ (mem_trees hu) hu,t,ht,rfl⟩

omit [LT A] [LawfulOrderLT A] [OrderedAdd A] in
theorem Award.unique (a : Award xs S b p r x) (c : Award xs S b p r y) : x = y := by
  obtain ⟨t,ht,he⟩ := a.2
  obtain ⟨u,hu,hf⟩ := c.2
  exact le_antisymm (he ▸ c.1 t ht) (hf ▸ a.1 u hu)

omit [LT A] [LawfulOrderLT A] in
theorem Exact.payment (h : Exact xs S b n) (hp : 0 ≤ p) (hr : 0 ≤ r) :
    Award xs S b p r (n • (p+r)) := by
  obtain ⟨t,ht,he,hf⟩ := h.2
  rw [nsmul_add]
  refine ⟨?_,t,ht,by rw [Robust.payment,he,hf]⟩
  intro u hu
  obtain ⟨a,c⟩ := h.1 u hu
  exact add_le_add (nsmul_le_nsmul_of_le_of_le_of_nonneg a (le_refl _) hp)
    (nsmul_le_nsmul_of_le_of_le_of_nonneg c (le_refl _) hr)

def Awards (u : Setting) (k : Nat) (p r x y : A) : Prop :=
  letI := u.eqQuery
  Award u.menu u.left (k+1) p r x ∧ Award u.menu u.right (k+1) p r y

omit [LT A] [LawfulOrderLT A] in
theorem Setting.Valid.paid {u : Setting} {a c : Nat} (v : u.Valid k n) (hk : 2 ≤ k)
    (hp : 0 ≤ p) (hr : 0 ≤ r) (s : u.Scores k 1 0 a c) (w : Awards u k p r x y) :
    x = y + distance a c • (p+r) ∨ y = x + distance a c • (p+r) := by
  letI := u.eqQuery
  have len := v.2.1
  obtain ⟨ha,hc⟩ := s.clean
  obtain ⟨wx,wy⟩ := w
  rcases v.data.1.dichotomy v.1 (by omega) len with eq | ⟨i,j,hi,hj,_⟩
  · rw [eq] at ha wx
    left
    rw [ha.unique hc,wx.unique wy]
    simp [distance,zero_nsmul,add_zero]
  · rw [ha.unique hi.clean_max,hc.unique hj.clean_max,
      wx.unique (hi.payment hp hr),wy.unique (hj.payment hp hr)]
    rcases Nat.le_total i j with h | h
    · right
      rw [← add_nsmul,show i+distance i j = j by unfold distance; omega]
    · left
      rw [← add_nsmul,show j+distance i j = i by unfold distance; omega]

/-- The optimal weighted gap is exactly g·(p+r)/n. The first component
    attains it, and the second bounds both orientations for every pair. -/
theorem Greatest.weights (best : Greatest k 1 0 n g) (hk : 2 ≤ k)
    (hp : 0 ≤ p) (hr : 0 ≤ r) :
    (∃ u x y, Setting.Valid u k n ∧ Awards u k p r x y ∧
      (x = y + g • (p+r) ∨ y = x + g • (p+r))) ∧
    ∀ u m x y, Setting.Valid u k m → Awards u k p r x y →
      n • x ≤ n • y + m • g • (p+r) ∧ n • y ≤ n • x + m • g • (p+r) := by
  constructor
  · obtain ⟨u,a,c,v,s,eq⟩ := best.1
    letI := u.eqQuery
    obtain ⟨x,hx⟩ := award_exists u.menu u.left (k+1) p r
    obtain ⟨y,hy⟩ := award_exists u.menu u.right (k+1) p r
    rw [eq]
    exact ⟨u,x,y,v,⟨hx,hy⟩,v.paid hk hp hr s ⟨hx,hy⟩⟩
  · intro u m x y v w
    obtain ⟨a,c,s⟩ := u.scores_exist k 1 0
    have he := best.2 m (distance a c) ⟨u,a,c,v,s,rfl⟩
    have nn : 0 ≤ p+r := by grind
    have hb := nsmul_le_nsmul_of_le_of_le_of_nonneg he (le_refl _) nn
    rw [mul_nsmul,mul_nsmul] at hb
    have hn : 0 ≤ n • distance a c • (p+r) := nsmul_nonneg (nsmul_nonneg nn)
    rcases v.paid hk hp hr s w with e | e
    · rw [e,nsmul_add]; grind
    · rw [e,nsmul_add]; grind

omit [LE A] [LT A] [IsLinearOrder A] [LawfulOrderLT A] [OrderedAdd A] in
/-- If the total weight is unit mass, the multiplier p+r equals that
    unit minus q copies of r, with q=k+1. -/
theorem multiplier (p r : A) (k : Nat) :
    (p+r) + (k+1) • r = p + (k+2) • r := by
  rw [add_one_nsmul (k+1)]
  grind

end ProbeFork.Robust
