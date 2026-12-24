import RowsLocal

/-!
An affordable isolating design for a case need not be an optimal choice
of experiment. A one-test design is an exception. The isolating test
can be used on any branch still containing more than one case.
-/

namespace ProbeFork.Rows

variable {Q R : Type} {T : Table Q R} {rs : List R} {x : R}
  {menu qs : List Q} {b : Nat} {q : Q}

def Peels (T : Table Q R) (rs : List R) (menu : List Q) (x : R) : Prop :=
  ∃ q ∈ menu, (keep T rs q (T q x)).length = 1

theorem Affordable.single (h : Affordable T rs menu 0 x) (nd : rs.Nodup)
    (hx : x ∈ rs) : rs.length = 1 := by
  obtain ⟨qs,_,len,hi⟩ := h
  rw [List.eq_nil_of_length_eq_zero (Nat.eq_zero_of_le_zero len)] at hi
  exact (single_empty nd hx).mp hi

theorem Affordable.one (h : Affordable T rs menu 1 x) (nd : rs.Nodup)
    (hx : x ∈ rs) : rs.length = 1 ∨ Peels T rs menu x := by
  obtain ⟨qs,sub,len,hi⟩ := h
  match qs with
  | [] => exact .inl ((single_empty nd hx).mp hi)
  | [q] =>
    have hd : (keep T rs q (T q x)).Nodup := List.filter_sublist.nodup nd
    exact .inr ⟨q,sub List.mem_cons_self,
      (single_empty hd (own T q hx)).mp (isolate_after.mp hi)⟩
  | _ :: _ :: _ => simp at len

variable [DecidableEq Q]

theorem peeling_small (h : Resolves T rs menu) (x : R) (size : rs.length = 2) :
    Peels T rs menu x := by
  obtain ⟨q,hq,hl,hr⟩ := h.splitter (by omega)
  have := length_split T rs q
  refine ⟨q,hq,?_⟩
  cases T q x <;> omega

theorem OneStep.child {p : Q} (hp : p ∈ menu) (hpq : p ≠ q)
    (single : (keep T rs p (T p x)).length = 1) (hx : x ∈ rs) :
    Peels T (keep T rs q (T q x)) (menu.erase q) x := by
  refine ⟨p,(List.mem_erase_of_ne hpq).mpr hp,?_⟩
  apply Nat.le_antisymm
  · rw [keep_comm]
    exact Nat.le_trans (List.length_filter_le _ _) (Nat.le_of_eq single)
  · exact List.length_pos_of_mem (own T p (own T q hx))

theorem peel_free (h : Resolves T rs menu) (hx : x ∈ rs)
    (one : Peels T rs menu x) (pos : 0 < b) :
    Free T rs menu b x := by
  induction b generalizing rs menu with
  | zero => omega
  | succ b ih =>
    by_cases small : rs.length ≤ b + 1 + 1
    · exact forced_complete hx (solves_small h small)
    obtain ⟨p,hp,single⟩ := one
    by_cases hb : b = 0
    · subst b
      have top := (capacity T rs menu 1).2 (by omega)
      have child := own T p hx
      have score : Feasible T (keep T rs p (T p x)) (menu.erase p) 0 x true 1 := by
        rw [singleton_eq child single]
        exact .stop rfl (Nat.le_refl _)
      exact .ask hp score (Nat.le_trans (Nat.le_of_lt_succ top) (Nat.le_add_right 1 _))
    rcases best_cases (singleton rs) (forced T rs menu b) menu with he | ⟨q,hq,he⟩
    · rw [← bellman_succ] at he
      have zero : singleton rs = 0 := by
        unfold singleton
        split <;> omega
      have goal : Feasible T (keep T rs p (T p x)) (menu.erase p) b x true 1 :=
        .stop (by simp [single]) (by simp [singleton,single])
      exact .ask hp goal (by omega)
    · rw [← bellman_succ] at he
      apply free_opening hq (Nat.le_of_eq he)
      by_cases neq : p = q
      · subst q
        exact singleton_free T (own T p hx) single _ _
      · exact ih (h.after hq _) (own T q hx) (OneStep.child hp neq single hx) (by omega)

theorem one_free (h : Resolves T rs menu) (nd : rs.Nodup) (hx : x ∈ rs)
    (can : Affordable T rs menu b x) (small : b ≤ 1) :
    Free T rs menu b x := by
  cases b with
  | zero => exact singleton_free T hx (can.single nd hx) _ _
  | succ b =>
    rcases ((can.mono small).one nd hx) with single | peel
    · exact singleton_free T hx single _ _
    · exact peel_free h hx peel (Nat.succ_pos _)

end ProbeFork.Rows
