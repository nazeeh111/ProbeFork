import Projection
import Gap

/-!
Below the row bound, one may reproduce any tree up to its final
purchase. On a cell of size at least four every candidate split is
unchanged up to order. At smaller sizes any nontrivial split is balanced.
The resulting tree is at least as good for certification and for every
convex additive cost simultaneously.
-/

namespace ProbeFork

open Lean.Grind Std

variable {Q R S : Type} [DecidableEq Q] {T : Table Q R} {U : Table Q S}
  {rows : List R} {other : List S} {menu : List Q} {k : Nat}

def remaining (menu : List Q) : List (Q × Bool) → List Q
  | [] => menu
  | (x,_) :: ps => remaining (menu.erase x) ps

theorem remaining_snoc (menu : List Q) (p : List (Q × Bool)) (q : Q) (i : Bool) :
    remaining menu (p ++ [(q,i)]) = (remaining menu p).erase q := by
  induction p generalizing menu with
  | nil => rfl
  | cons z zs ih => exact ih (menu.erase z.1)

omit [DecidableEq Q] in
theorem alive_snoc (T : Table Q R) (rows : List R) (p : List (Q × Bool)) (q : Q) (i : Bool) :
    alive T rows (p ++ [(q,i)]) = keep T (alive T rows p) q i := by
  induction p generalizing rows with
  | nil => rfl
  | cons z zs ih => exact ih (keep T rows z.1 z.2)

theorem allowed_snoc {p : List (Q × Bool)} (ha : allowed menu p) {q : Q}
    (hq : q ∈ remaining menu p) (i : Bool) : allowed menu (p ++ [(q,i)]) := by
  induction p generalizing menu with
  | nil => exact ⟨hq,trivial⟩
  | cons z zs ih => exact ⟨ha.1,ih ha.2 hq⟩

theorem Resolves.at_history (h : Resolves T rows menu)
    {p : List (Q × Bool)} (ha : allowed menu p) :
    Resolves T (alive T rows p) (remaining menu p) := by
  induction p generalizing rows menu with
  | nil => exact h
  | cons z zs ih => exact ih (h.after ha.1 z.2) ha.2

theorem SameCounts.at_history (h : SameCounts T U rows other menu k)
    (hm : k ≤ menu.length) {p : List (Q × Bool)} (ha : allowed menu p) (hl : p.length ≤ k) :
    (alive T rows p).length = (alive U other p).length := by
  induction p generalizing rows other menu k with
  | nil => exact h.total hm
  | cons z zs ih =>
    cases k with
    | zero => cases hl
    | succ k =>
      have he := (List.perm_cons_erase ha.1).length_eq
      rw [List.length_cons] at he
      exact ih (h.after ha.1 z.2) (by omega) ha.2 (Nat.le_of_succ_le_succ hl)

private def Preferred (a b x y : Nat) : Prop :=
  a+b = x+y ∧ (a=x ∨ a=y ∨ (a+b ≤ 3 ∧ Balanced x y))

private theorem Preferred.score {a b x y : Nat} (h : Preferred a b x y) :
    (if a = 1 then 1 else 0) + (if b = 1 then 1 else 0) ≤
      (if x = 1 then 1 else 0) + (if y = 1 then 1 else 0) := by
  unfold Preferred Balanced at h
  split <;> split <;> split <;> split <;> omega

private theorem Preferred.cost {a b x y : Nat} (h : Preferred a b x y)
    {A : Type} [IntModule A] [LE A] [LT A] [IsLinearOrder A]
    [LawfulOrderLT A] [OrderedAdd A] {F : Nat → A} (hf : Convex F) :
    F x + F y ≤ F a + F b := by
  rcases h with ⟨he, ha | ha | ⟨_,hb⟩⟩
  · rw [ha, show b=y by omega]
    exact le_refl _
  · rw [ha, show b=x by omega, AddCommMonoid.add_comm (F x)]
    exact le_refl _
  · exact balanced_minimum hf hb he.symm

private theorem choose_final (hk : 2 ≤ k)
    (hu : Resolves U other menu) (hc : SameCounts T U rows other menu k)
    (hp : NextProfiles T U rows other menu k)
    (few : ¬ (rows.length % 2 = 0 ∧ 2^k + 6 ≤ rows.length))
    {p : List (Q × Bool)} (ha : allowed menu p) (hl : p.length = k)
    {q : Q} (hq : q ∈ remaining menu p) :
    ∃ r ∈ remaining menu p,
      Preferred (keep T (alive T rows p) q false).length (keep T (alive T rows p) q true).length
        (keep U (alive U other p) r false).length (keep U (alive U other p) r true).length := by
  have he := hc p ha hl
  have ht := length_split T (alive T rows p) q
  by_cases hs : 4 ≤ (alive T rows p).length
  · have hv := Trade.stable_split hk hc hp few hl (allowed_snoc ha hq false) hs
    have hm := hv.mem_iff.mp (List.mem_cons_self (a := (keep T (alive T rows p) q false).length))
    simp only [Trade.finalCell, Trade.right, List.mem_cons, List.not_mem_nil, or_false] at hm
    have := length_split U (alive U other p) q
    exact ⟨q,hq,by omega,hm.imp_right Or.inl⟩
  have hs' : (alive U other p).length ≤ 3 := by omega
  obtain ⟨r,hr,hb⟩ : ∃ r ∈ remaining menu p, Balanced
      (keep U (alive U other p) r false).length (keep U (alive U other p) r true).length := by
    by_cases h₂ : 2 ≤ (alive U other p).length
    · obtain ⟨r,hr,hr₀,hr₁⟩ := (hu.at_history ha).splitter h₂
      have := length_split U (alive U other p) r
      exact ⟨r, hr, by unfold Balanced; omega⟩
    · have := length_split U (alive U other p) q
      exact ⟨q, hq, by unfold Balanced; omega⟩
  have := length_split U (alive U other p) r
  exact ⟨r,hr,by omega,.inr (.inr ⟨by omega,hb⟩)⟩

structure Improves (T : Table Q R) (U : Table Q S) (rows : List R) (other : List S)
    (t u : Tree Q) : Prop where
  certification : score T rows t ≤ score U other u
  convex : ∀ {A : Type} [IntModule A] [LE A] [LT A] [IsLinearOrder A]
    [LawfulOrderLT A] [OrderedAdd A] {F : Nat → A}, Convex F →
    cost F (leaves U other u) ≤ cost F (leaves T rows t)

omit [DecidableEq Q] in
private theorem stop_improves (h : rows.length = other.length) :
    Improves T U rows other .stop .stop := by
  constructor
  · rw [score, score, singleton, singleton, h]
    exact Nat.le_refl _
  · intro A _ _ _ _ _ _ F _
    rw [leaves, leaves, h]
    exact le_refl _

private theorem reroute_rows (hk : 2 ≤ k) (hm : k ≤ menu.length)
    (hu : Resolves U other menu) (hc : SameCounts T U rows other menu k)
    (hp : NextProfiles T U rows other menu k)
    (few : ¬ (rows.length % 2 = 0 ∧ 2^k + 6 ≤ rows.length))
    (n : Nat) (p : List (Q × Bool)) (ha : allowed menu p) (hl : p.length + n = k)
    {t : Tree Q} (ht : Fits (remaining menu p) (n+1) t) :
    ∃ u, Fits (remaining menu p) (n+1) u ∧ (0 < n → root t = root u) ∧
      Improves T U (alive T rows p) (alive U other p) t u := by
  induction n generalizing p t with
  | zero =>
    cases ht with
    | stop => exact ⟨.stop,.stop,fun _ => rfl,stop_improves (hc p ha hl)⟩
    | @ask _ _ q _ _ hq hl' hr' =>
      cases hl'
      cases hr'
      obtain ⟨r,hr,he⟩ := choose_final hk hu hc hp few ha hl hq
      refine ⟨.ask r .stop .stop,.ask hr .stop .stop,by omega,he.score,?_⟩
      intro A _ _ _ _ _ _ F hf
      simp only [leaves, List.singleton_append, cost, AddCommMonoid.add_zero]
      exact he.cost hf
  | succ n ih =>
    cases ht with
    | stop =>
      have hn := hc.at_history hm ha (by omega)
      exact ⟨.stop,.stop,fun _ => rfl,stop_improves hn⟩
    | @ask _ _ q _ _ hq hl' hr' =>
      have len (i : Bool) : (p ++ [(q,i)]).length + n = k := by
        simp only [List.length_append, List.length_cons, List.length_nil]
        omega
      rw [← remaining_snoc menu p q false] at hl'
      rw [← remaining_snoc menu p q true] at hr'
      obtain ⟨l',fl,_,bl⟩ := ih _ (allowed_snoc ha hq false) (len false) hl'
      obtain ⟨r',fr,_,br⟩ := ih _ (allowed_snoc ha hq true) (len true) hr'
      rw [remaining_snoc] at fl fr
      rw [alive_snoc,alive_snoc] at bl br
      refine ⟨.ask q l' r',.ask hq fl fr,fun _ => rfl,?_,?_⟩
      · exact Nat.add_le_add bl.certification br.certification
      · intro A _ _ _ _ _ _ F hf
        rw [leaves, leaves, cost_append, cost_append]
        exact OrderedAdd.add_le_add (bl.convex hf) (br.convex hf)

/-- The first choice is preserved. The simulation only needs the target
    arm to separate every row using its complete set of responses. -/
theorem small_rows_transfer (hk : 2 ≤ k) (hm : k ≤ menu.length)
    (hu : Resolves U other menu) (hc : SameCounts T U rows other menu k)
    (hp : NextProfiles T U rows other menu k)
    (few : ¬ (rows.length % 2 = 0 ∧ 2^k + 6 ≤ rows.length))
    {t : Tree Q} (ht : Fits menu (k+1) t) :
    ∃ u, Fits menu (k+1) u ∧ root t = root u ∧ Improves T U rows other t u := by
  obtain ⟨u,h,he,hi⟩ := reroute_rows hk hm hu hc hp few k [] trivial (by simp) ht
  exact ⟨u,h,he (by omega),hi⟩

end ProbeFork
