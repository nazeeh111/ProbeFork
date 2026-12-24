import RowsTransport

/-!
A kernel-reducible checker for prices in arbitrary finite menus. We
evaluate a constrained search only on the target side of each branch.
The other side can attain the unrestricted optimum independently.
-/

namespace ProbeFork.Rows

variable {Q R : Type} [DecidableEq Q] {T : Table Q R} {rs : List R} {menu : List Q}
  {x : R} {want : Bool} {b n k : Nat}

theorem Within.mono (h : Within T rs menu b x want n) (le : n ≤ k) :
    Within T rs menu b x want k :=
  Feasible.lower h (by omega)

/-- Exact price in counts, with none denoting an infeasible request. -/
def Price (T : Table Q R) (rs : List R) (menu : List Q) (b : Nat)
    (x : R) (want : Bool) (cost : Option Nat) : Prop :=
  ∀ cap, Within T rs menu b x want cap ↔ ∃ c, cost = some c ∧ c ≤ cap

theorem Price.lifted {e : Q} {old : List Q} {c : Option Nat}
    (h : Price T rs (e :: old) b x want c)
    (he : e ∉ old) (hx : x ∈ rs) (hr : 2 ≤ rs.length) (i : Bool) :
    Price (lift T e) (expand rs) (some e :: more old) (b+1) (x,i) want c :=
  fun cap => (price_lift he hx hr).trans (h cap)

theorem Price.unique {a c : Option Nat} (ha : Price T rs menu b x want a)
    (hc : Price T rs menu b x want c) : a = c := by
  have h (cap : Nat) := (ha cap).symm.trans (hc cap)
  cases a with
  | none =>
    cases c with
    | none => rfl
    | some k => have := h k; simp at this
  | some k =>
    cases c with
    | none => have := h k; simp at this
    | some j =>
      have hj := h j
      have hk := h k
      simp at hj hk
      exact congrArg some (Nat.le_antisymm hj hk)

def now (rs : List R) (want : Bool) (n : Nat) : Bool :=
  ((rs.length == 1) == want) && decide (n ≤ singleton rs)

theorem now_iff :
    now rs want n = true ↔ (rs.length == 1) = want ∧ n ≤ singleton rs := by
  simp [now]

def search (T : Table Q R) (x : R) (want : Bool) (rs : List R) (menu : List Q) (n : Nat) :
    Nat → Bool
  | 0 => now rs want n
  | d+1 => now rs want n || menu.any (fun q =>
      let i := T q x
      let m := menu.erase q
      let side := bellman T (keep T rs q (!i)) m d
      search T x want (keep T rs q i) m (n-side) d)

theorem search_correct (T : Table Q R) (x : R) (want : Bool)
    (rs : List R) (menu : List Q) (n b : Nat) :
    search T x want rs menu n b = true ↔ Feasible T rs menu b x want n := by
  induction b generalizing rs menu n with
  | zero => rw [search,now_iff,Feasible.zero_iff]
  | succ b ih =>
    rw [search,Bool.or_eq_true,now_iff,List.any_eq_true,Feasible.succ_iff]
    constructor
    · rintro (h | ⟨q,hq,h⟩)
      · exact .inl h
      · exact .inr ⟨q,hq,_,(ih _ _ _).mp h,Nat.sub_le_iff_le_add.mp (Nat.le_refl _)⟩
    · rintro (h | ⟨q,hq,k,h,le⟩)
      · exact .inl h
      · exact .inr ⟨q,hq,(ih _ _ _).mpr (h.lower (Nat.sub_le_iff_le_add.mpr le))⟩

def checkPrice (T : Table Q R) (rs : List R) (menu : List Q) (b : Nat)
    (x : R) (want : Bool) (cost : Option Nat) : Bool :=
  let top := bellman T rs menu b
  match cost with
  | none => !search T x want rs menu 0 b
  | some 0 => search T x want rs menu top b
  | some (j+1) => search T x want rs menu (top-(j+1)) b &&
      !search T x want rs menu (top-j) b

theorem checkPrice_sound {cost : Option Nat}
    (h : checkPrice T rs menu b x want cost = true) :
    Price T rs menu b x want cost := by
  intro cap
  cases cost with
  | none =>
    simp only [checkPrice,Bool.not_eq_true'] at h
    simp only [reduceCtorEq,false_and,exists_false,iff_false]
    intro hw
    have he := (search_correct T x want rs menu 0 b).mpr (Feasible.lower hw (Nat.zero_le _))
    rw [h] at he
    cases he
  | some j =>
    have eq : (∃ c, some j = some c ∧ c ≤ cap) ↔ j ≤ cap := by
      constructor
      · rintro ⟨c,hc,le⟩
        rw [Option.some.inj hc]
        exact le
      · exact fun le => ⟨j,rfl,le⟩
    rw [eq]
    cases j with
    | zero =>
      have hw : Within T rs menu b x want 0 :=
        (search_correct T x want rs menu _ b).mp h
      exact iff_of_true (hw.mono (Nat.zero_le _)) (Nat.zero_le _)
    | succ j =>
      simp only [checkPrice,Bool.and_eq_true,Bool.not_eq_true'] at h
      have hw : Within T rs menu b x want (j+1) :=
        (search_correct T x want rs menu _ b).mp h.1
      refine ⟨?_,fun le => hw.mono le⟩
      intro hcap
      apply Nat.lt_of_not_ge
      intro hj
      have no := h.2
      have yes := (search_correct T x want rs menu _ b).mpr (hcap.mono hj)
      rw [no] at yes
      cases yes

end ProbeFork.Rows
