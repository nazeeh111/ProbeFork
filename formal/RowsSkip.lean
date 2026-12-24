import RowsTwin
import RowsVerify

/-!
The first miss-price change also has a small-population obstruction.
With four or fewer rows and at least two purchases, a full optimum costs
two to spoil. In the only remaining case a miss is free.
-/

namespace ProbeFork.Rows

variable {Q R : Type} {T : Table Q R} {rs us : List R} {x : R}
  {menu : List Q} {b : Nat}

theorem live_monotone (T : Table Q R) (sub : us.Sublist rs) (p : List (Q × Bool)) :
    (alive T us p).Sublist (alive T rs p) := by
  induction p generalizing rs us with
  | nil => exact sub
  | cons a p ih =>
    rcases a with ⟨q,i⟩
    exact ih (sub.filter _)

variable [DecidableEq Q]

/-- A test that separates two rivals of x. -/
theorem rivals (h : Resolves T rs menu) (hx : x ∈ rs) (size : 3 ≤ rs.length) :
    ∃ q ∈ menu, 2 ≤ (keep T rs q (T q x)).length ∧ 1 ≤ (keep T rs q (!T q x)).length := by
  classical
  have p := List.perm_cons_erase hx
  have smaller : Resolves T (rs.erase x) menu :=
    fun w hw hl => Nat.le_trans (live_monotone T List.erase_sublist w).length_le (h w hw hl)
  obtain ⟨q,hq,hl,hr⟩ := smaller.splitter (by rw [List.length_erase_of_mem hx];omega)
  obtain ⟨a,c⟩ := keep_perm T p q
  refine ⟨q,hq,?_⟩
  rw [a.length_eq,c.length_eq,List.length_cons]
  cases T q x <;> simp only [Bool.not_true,Bool.not_false] <;> omega

theorem singleton_value (T : Table Q R) (size : rs.length = 1)
    (menu : List Q) (b : Nat) :
    bellman T rs menu b = 1 := by
  apply Nat.le_antisymm (Nat.le_trans (bellman_le_rows _ _ _ _) (Nat.le_of_eq size))
  obtain ⟨x,hx⟩ := List.exists_mem_of_length_pos (by omega : 0 < rs.length)
  have hl : Feasible T rs menu b x true 1 := .stop (by simp [size]) (by simp [singleton,size])
  exact hl.upper

theorem miss_three (h : Resolves T rs menu) (hx : x ∈ rs) (size : rs.length = 3)
    (b : Nat) : Feasible T rs menu (b+1) x false 1 := by
  obtain ⟨q,hq,here,there⟩ := rivals h hx (by omega)
  have total := split_size T rs q (T q x)
  have miss : Feasible T (keep T rs q (T q x)) (menu.erase q) b x false 0 :=
    .stop (by simpa using (show (keep T rs q (T q x)).length ≠ 1 by omega)) (Nat.zero_le _)
  refine .ask hq miss ?_
  rw [singleton_value (rs := keep T rs q (!T q x)) T (by omega)]
  exact Nat.le_refl _

theorem miss_four (h : Resolves T rs menu) (hx : x ∈ rs) (size : rs.length = 4)
    (notAll : bellman T rs menu (b+1+1) ≠ rs.length) :
    Feasible T rs menu (b+1+1) x false (bellman T rs menu (b+1+1)) := by
  have upper (q : Q) (hq : q ∈ menu) : forced T rs menu (b+1) q ≤ 2 := by
    have total := length_split T rs q
    have le := forced_upper T rs (b+1) hq
    have lim := bellman_le_rows T rs menu (b+1+1)
    by_cases balance : (keep T rs q false).length = 2
    · have hl := h.after hq false
      have hr := h.after hq true
      rw [forced,solves_small hl (by omega),solves_small hr (by omega)] at le
      omega
    have depth : b = 0 := by
      apply Classical.byContradiction
      exact fun ne => notAll (solves_small h (by omega))
    subst b
    rw [forced]
    have left := bellman_le_rows T (keep T rs q false) (menu.erase q) (0+1)
    have right := bellman_le_rows T (keep T rs q true) (menu.erase q) (0+1)
    have cl := (capacity T (keep T rs q false) (menu.erase q) (0+1)).2
    have cr := (capacity T (keep T rs q true) (menu.erase q) (0+1)).2
    omega
  have top : bellman T rs menu (b+1+1) ≤ 2 := by
    rw [bellman_succ]
    rcases best_cases (singleton rs) (forced T rs menu (b+1)) menu with he | ⟨q,hq,he⟩
    · rw [he,singleton];split <;> omega
    · rw [he];exact upper q hq
  obtain ⟨q,hq,here,there⟩ := rivals h hx (by omega)
  have total := split_size T rs q (T q x)
  have more : (keep T rs q (T q x)).length = 3 := by
    have le := upper q hq
    apply Classical.byContradiction
    intro ne
    rw [forced_order _ _ _ _ _ (T q x),solves_small (h.after hq _) (by omega),
      solves_small (h.after hq _) (by omega)] at le
    omega
  refine .ask hq (miss_three (h.after hq _) (own T q hx) more b) ?_
  rw [singleton_value (rs := keep T rs q (!T q x)) T (by omega)]
  exact top

theorem full_miss (hx : x ∈ rs) (large : 2 ≤ rs.length)
    (all : bellman T rs menu b = rs.length) :
    Price T rs menu b x false (some 2) := by
  intro cap
  constructor
  · intro h
    have le := Feasible.missed h hx
    exact ⟨2,rfl,by omega⟩
  · rintro ⟨j,hj,le⟩
    have eq := Option.some.inj hj
    subst j
    exact (miss_two T hx large menu b).mono le

theorem small_miss (h : Resolves T rs menu) (hx : x ∈ rs)
    (hb : 2 ≤ b) (small : rs.length ≤ 4 ∨ menu.length ≤ 2)
    (notAll : bellman T rs menu b ≠ rs.length) :
    Within T rs menu b x false 0 := by
  have no : ¬ menu.length ≤ b := fun he => notAll (bellman_full h he)
  have few : ¬ rs.length ≤ b+1 := fun he => notAll (solves_small h he)
  have two : b = 0+1+1 := by omega
  subst b
  exact miss_four h hx (by omega) notAll

end ProbeFork.Rows
