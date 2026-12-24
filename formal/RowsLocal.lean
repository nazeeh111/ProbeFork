import Gap
import RowsReach
import RowsShares
import RowsCounts

/-!
Small-cell bounds for case inclusion. A case is free to include if at
least one count-maximizing tree certifies it. A two-case loss on any
miss implies free inclusion whenever the optimum solves everyone.
-/

namespace ProbeFork.Rows

variable {Q R : Type} [DecidableEq Q] {T : Table Q R} {rs : List R} {x : R}
  {menu : List Q} {b : Nat} {q : Q}

abbrev Free (T : Table Q R) (rs : List R) (menu : List Q) (b : Nat) (x : R) : Prop :=
  Feasible T rs menu b x true (bellman T rs menu b)

/-- Bridge from pointwise injectivity to uniqueness on every full transcript. -/
theorem Full.resolves (h : Full T rs menu) (nd : rs.Nodup) : Resolves T rs menu := by
  intro p hp hl
  obtain ⟨ps,perm,sub⟩ := order_word hp
  have he : ps.map Prod.fst = menu := sub.eq_of_length (by
    rw [List.length_map,← perm.length_eq,hl])
  rw [alive_perm T rs perm]
  by_cases pos : 0 < (alive T rs ps).length
  · obtain ⟨u,hu⟩ := List.exists_mem_of_length_pos pos
    have all : alive T rs ps ⊆ [u] := by
      intro v hv
      apply List.mem_singleton.mpr
      apply h u (survives.mp hu).1 v (survives.mp hv).1
      intro r hr
      rw [← he] at hr
      obtain ⟨w,hw,rfl⟩ := List.mem_map.mp hr
      exact ((survives.mp hu).2 w hw).trans ((survives.mp hv).2 w hw).symm
    exact ((live_sub T rs ps).nodup nd).length_le_of_subset all
  · omega

theorem forced_complete (hx : x ∈ rs) (h : bellman T rs menu b = rs.length) :
    Free T rs menu b x := by
  obtain ⟨t,ht,he⟩ := bellman_attained T rs menu b
  refine ⟨t,ht,?_,Nat.le_of_eq he.symm⟩
  cases hm : hit T rs x t
  · have := missed_mass T hx t hm
    omega
  · rfl

theorem solves_small (h : Resolves T rs menu) (size : rs.length ≤ b+1) :
    bellman T rs menu b = rs.length := by
  apply Nat.le_antisymm (bellman_le_rows _ _ _ _)
  induction b generalizing menu rs with
  | zero =>
    rw [bellman,singleton]
    split <;> omega
  | succ b ih =>
    by_cases few : rs.length ≤ 1
    · rw [bellman_succ]
      apply Nat.le_trans _ (base_le_best _ _ _)
      rw [singleton]
      split <;> omega
    obtain ⟨q,hq,hl,hr⟩ := h.splitter (by omega)
    have sum := length_split T rs q
    have left := ih (h.after hq false) (by omega)
    have right := ih (h.after hq true) (by omega)
    apply Nat.le_trans _ (forced_upper T rs b hq)
    rw [forced]
    omega

theorem power_bound {t : Tree Q} (fit : Fits menu b t) (T : Table Q R) (rs : List R) :
    score T rs t ≤ 2^b ∧ (2^b < rs.length → score T rs t < 2^b) := by
  induction fit generalizing rs with
  | @stop _ b =>
    have pos : 0 < 2^b := Nat.pow_pos (by decide)
    rw [score,singleton]
    split <;> omega
  | @ask menu b q l r _ _ _ il ir =>
    obtain ⟨a,ha⟩ := il (keep T rs q false)
    obtain ⟨c,hc⟩ := ir (keep T rs q true)
    rw [score,Nat.pow_succ,Nat.mul_two]
    have := length_split T rs q
    omega

theorem capacity (T : Table Q R) (rs : List R) (menu : List Q) (b : Nat) :
    bellman T rs menu b ≤ 2^b ∧
    (2^b < rs.length → bellman T rs menu b < 2^b) := by
  obtain ⟨t,ht,he⟩ := bellman_attained T rs menu b
  rw [← he]
  exact power_bound ht T rs

omit [DecidableEq Q] in
theorem split_three (h : rs.length = 3) (T : Table Q R) (q : Q) (i : Bool)
    (hi : 0 < (keep T rs q i).length) (hj : 0 < (keep T rs q (!i)).length) :
    1 ≤ singleton (keep T rs q i) + singleton (keep T rs q (!i)) := by
  have := split_size T rs q i
  unfold singleton
  split <;> split <;> omega

theorem three_one (h : Resolves T rs menu) (size : rs.length = 3) :
    bellman T rs menu 1 = 1 := by
  have upper := (capacity T rs menu 1).2 (by omega)
  obtain ⟨q,hq,hl,hr⟩ := h.splitter (by omega)
  have lower : 1 ≤ singleton (keep T rs q false) + singleton (keep T rs q true) :=
    split_three size T q false hl hr
  have h' := forced_upper T rs 0 hq
  rw [forced,bellman,bellman] at h'
  exact Nat.le_antisymm (Nat.le_of_lt_succ upper) (Nat.le_trans lower h')

theorem two_steps_small (h : Resolves T rs menu) (size : rs.length ≤ 3) :
    bellman T rs menu 1 = if rs.length = 3 then 1 else rs.length := by
  split
  · exact three_one h (by assumption)
  · exact solves_small h (by omega)

theorem singleton_free (T : Table Q R) (hx : x ∈ rs) (one : rs.length = 1)
    (menu : List Q) (b : Nat) : Free T rs menu b x := by
  rw [singleton_eq hx one]
  exact .singleton_true T x menu b

/-- An optimal first action followed by a free inclusion in the target
child also includes the target for free in the parent. -/
theorem free_opening (hq : q ∈ menu)
    (best : bellman T rs menu (b+1) ≤ forced T rs menu b q)
    (child : Free T (keep T rs q (T q x)) (menu.erase q) b x) :
    Free T rs menu (b+1) x := by
  rw [forced_order _ _ _ _ _ (T q x)] at best
  exact .ask hq child best

end ProbeFork.Rows
