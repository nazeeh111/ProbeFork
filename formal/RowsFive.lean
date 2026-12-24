import RowsPeel

/-!
At most five rows or three tests. If an isolating design has fewer
purchases than rivals, one of its tests must remove at least two
rivals. Start there and keep the remaining tests for the target.
-/

namespace ProbeFork.Rows

variable {Q R : Type} {T : Table Q R} {rs : List R} {x : R}
  {menu qs : List Q} {b : Nat} {q : Q}

theorem remove_one (nd : rs.Nodup) (hx : x ∈ rs) (hi : Isolates T rs qs x)
    (little : ∀ q ∈ qs, (keep T rs q (!T q x)).length ≤ 1) :
    rs.length ≤ qs.length + 1 := by
  induction qs generalizing rs with
  | nil => exact Nat.le_of_eq ((single_empty nd hx).mp hi)
  | cons q qs ih =>
    have next (u : Q) (hu : u ∈ qs) :
        (keep T (keep T rs q (T q x)) u (!T u x)).length ≤ 1 := by
      rw [keep_comm]
      exact Nat.le_trans (List.length_filter_le _ _) (little u (List.mem_cons_of_mem _ hu))
    have side : (keep T rs q (T q x)).length ≤ qs.length + 1 :=
      ih (List.filter_sublist.nodup nd) (own T q hx) (isolate_after.mp hi) next
    have rem := little q List.mem_cons_self
    rw [List.length_cons,split_size T rs q (T q x)]
    omega

variable [DecidableEq Q]

theorem design_step (sub : qs.Sublist menu) (len : qs.length ≤ b+1)
    (hi : Isolates T rs qs x) (hq : q ∈ qs) :
    Affordable T (keep T rs q (T q x)) (menu.erase q) b x := by
  refine ⟨qs.erase q,(sub.erase q).subset,?_,?_⟩
  · have l := (List.perm_cons_erase hq).length_eq
    rw [List.length_cons] at l
    omega
  · exact isolate_after.mp (isolate_subset hi (List.perm_cons_erase hq).subset)

theorem large_query (nd : rs.Nodup) (hd : menu.Nodup) (hx : x ∈ rs)
    (can : Affordable T rs menu (b+1) x) (size : b+1+1 < rs.length) :
    ∃ q ∈ menu, 2 ≤ (keep T rs q (!T q x)).length ∧
      Affordable T (keep T rs q (T q x)) (menu.erase q) b x := by
  obtain ⟨qs,sub,len,hi⟩ := can.reachable hd
  apply Classical.byContradiction
  intro no
  have little (q : Q) (hq : q ∈ qs) : (keep T rs q (!T q x)).length ≤ 1 := by
    apply Nat.le_of_not_gt
    exact fun le => no ⟨q,sub.subset hq,le,design_step sub len hi hq⟩
  have := remove_one nd hx hi little
  omega

theorem five_free (h : Resolves T rs menu) (nd : rs.Nodup) (hd : menu.Nodup)
    (hx : x ∈ rs) (can : Affordable T rs menu b x) (small : rs.length ≤ 5) :
    Free T rs menu b x := by
  by_cases low : b ≤ 1
  · exact one_free h nd hx can low
  by_cases enough : rs.length ≤ b+1
  · exact forced_complete hx (solves_small h enough)
  by_cases peel : Peels T rs menu x
  · exact peel_free h hx peel (by omega)
  cases b with
  | zero => omega
  | succ b =>
    obtain ⟨q,hq,other,child⟩ := large_query nd hd hx can (Nat.lt_of_not_ge enough)
    have size := split_size T rs q (T q x)
    have hm := own T q hx
    have missed : (keep T rs q (T q x)).length ≠ 1 := fun he => peel ⟨q,hq,he⟩
    have pos := List.length_pos_of_mem hm
    have left := h.after hq (T q x)
    have right := h.after hq (!T q x)
    by_cases last : b = 1
    · subst b
      apply free_opening hq _ (one_free left (List.filter_sublist.nodup nd) hm child (by decide))
      rw [forced_order _ _ _ _ _ (T q x),two_steps_small left (by omega),
        two_steps_small right (by omega)]
      have cap := (capacity T rs menu (1+1)).2
      have total := bellman_le_rows T rs menu (1+1)
      split <;> split <;> omega
    · apply forced_complete hx
      apply Nat.le_antisymm (bellman_le_rows _ _ _ _)
      apply Nat.le_trans _ (forced_upper T rs b hq)
      rw [forced_order _ _ _ _ _ (T q x),solves_small left (by omega),
        solves_small right (by omega)]
      exact Nat.le_of_eq size

theorem cube_forced (h : Resolves T rs menu) (size : 6 ≤ rs.length)
    (three : menu.length = 3) (hq : q ∈ menu) :
    forced T rs menu 1 q = 8 - rs.length := by
  have hl : (menu.erase q).length = 2 :=
    Nat.succ.inj ((List.perm_cons_erase hq).length_eq.symm.trans three)
  have child (i : Bool) := h.after hq i
  have cap (i : Bool) : (keep T rs q i).length ≤ 4 := by
    have hc := (child i).capacity
    rw [hl] at hc
    exact hc
  have last (i : Bool) :
      bellman T (keep T rs q i) (menu.erase q) 1 =
        min (keep T rs q i).length (4 - (keep T rs q i).length) := by
    have ch := child i
    generalize menu.erase q = m at hl ch ⊢
    match m with
    | [a,c] => exact last_purchase ch
    | [] | [_] | _ :: _ :: _ :: _ => simp at hl
  rw [forced,last,last]
  have := length_split T rs q
  have a := cap false
  have c := cap true
  omega

theorem three_free (h : Resolves T rs menu) (nd : rs.Nodup) (hd : menu.Nodup)
    (hx : x ∈ rs) (can : Affordable T rs menu b x) (small : menu.length ≤ 3) :
    Free T rs menu b x := by
  by_cases tiny : rs.length ≤ 5
  · exact five_free h nd hd hx can tiny
  by_cases low : b ≤ 1
  · exact one_free h nd hx can low
  by_cases all : menu.length ≤ b
  · exact forced_complete hx (bellman_full h all)
  have three : menu.length = 3 := by omega
  have two : b = 2 := by omega
  subst b
  obtain ⟨q,hq,_,child⟩ := large_query nd hd hx can (by omega)
  apply free_opening hq _ (one_free (h.after hq _) (List.filter_sublist.nodup nd)
    (own T q hx) child (by decide))
  rw [cube_forced h (by omega) three hq,bellman_succ]
  rcases best_cases (singleton rs) (forced T rs menu 1) menu with hs | ⟨u,hu,hu'⟩
  · rw [hs,singleton]
    split <;> omega
  · rw [hu',cube_forced h (by omega) three hu]
    exact Nat.le_refl _

end ProbeFork.Rows
