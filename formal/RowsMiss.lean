import RowsPrice

/-!
A single protected miss costs at most two cases. This is independent of
the parity construction. The bound includes degenerate menus, repeated
rows and uninformative queries, with a population of at least two.
-/

namespace ProbeFork.Rows

variable {Q R : Type} {T : Table Q R} {rs us : List R} {x : R} {menu : List Q}
  {b : Nat}

theorem split_perm (T : Table Q R) (rs : List R) (q : Q) (i : Bool) :
    rs.Perm (keep T rs q i ++ keep T rs q (!i)) := by
  have eq : (fun z => !(T q z == i)) = (fun z => T q z == !i) := by
    funext z
    cases T q z <;> cases i <;> rfl
  have p := (List.filter_append_perm (fun z => T q z == i) rs).symm
  rw [eq] at p
  exact p

theorem split_size (T : Table Q R) (rs : List R) (q : Q) (i : Bool) :
    rs.length = (keep T rs q i).length + (keep T rs q (!i)).length := by
  rw [(split_perm T rs q i).length_eq,List.length_append]

theorem keep_perm (T : Table Q R) (p : rs.Perm (x :: us)) (q : Q) :
    (keep T rs q (T q x)).Perm (x :: keep T us q (T q x)) ∧
    (keep T rs q (!T q x)).Perm (keep T us q (!T q x)) := by
  constructor
  · have h : (keep T rs q (T q x)).Perm (keep T (x :: us) q (T q x)) := p.filter _
    simpa [keep] using h
  · have h : (keep T rs q (!T q x)).Perm (keep T (x :: us) q (!T q x)) := p.filter _
    simpa [keep] using h

variable [DecidableEq Q]

private theorem stop_miss (T : Table Q R) (x : R) (menu : List Q) (b : Nat)
    (h : 2 ≤ rs.length) : Feasible T rs menu b x false 0 := by
  have hne : rs.length ≠ 1 := by omega
  exact Feasible.stop (by simpa using hne) (Nat.zero_le _)

/-- Adding one target to a nonempty list, we can insist on missing it
at the cost of at most one success among the original cases. -/
theorem added_miss (T : Table Q R) (p : rs.Perm (x :: us)) (pos : 0 < us.length)
    (menu : List Q) (b : Nat) :
    Feasible T rs menu b x false (bellman T us menu b - 1) := by
  induction b generalizing rs us menu with
  | zero =>
    have len := p.length_eq
    rw [List.length_cons] at len
    have h : singleton us ≤ 1 := by unfold singleton;split <;> omega
    rw [bellman,Nat.sub_eq_zero_of_le h]
    exact stop_miss T x menu 0 (by omega)
  | succ b ih =>
    rw [bellman_succ]
    rcases best_cases (singleton us) (forced T us menu b) menu with hs | ⟨q,hq,he⟩
    · have len := p.length_eq
      rw [List.length_cons] at len
      have h : singleton us ≤ 1 := by unfold singleton;split <;> omega
      rw [hs,Nat.sub_eq_zero_of_le h]
      exact stop_miss T x menu (b+1) (by omega)
    rw [he,forced_order _ _ _ _ _ (T q x)]
    obtain ⟨ownp,other⟩ := keep_perm T p q
    by_cases hz : (keep T us q (T q x)).length = 0
    · have empty := Nat.eq_zero_of_le_zero (Nat.le_trans
        (bellman_le_rows T (keep T us q (T q x)) (menu.erase q) b) (Nat.le_of_eq hz))
      have size := split_size T us q (T q x)
      have length : (keep T us q (!T q x)).length = us.length := by omega
      have same : keep T us q (!T q x) = us := List.filter_sublist.eq_of_length length
      rw [empty,same,Nat.zero_add]
      exact (ih p pos (menu.erase q)).extra List.erase_sublist
    · have child := ih ownp (Nat.pos_of_ne_zero hz) (menu.erase q)
      refine .ask hq child ?_
      rw [bellman_perm T other]
      omega

theorem miss_two (T : Table Q R) (hx : x ∈ rs) (size : 2 ≤ rs.length)
    (menu : List Q) (b : Nat) :
    Within T rs menu b x false 2 := by
  unfold Within
  induction b generalizing rs menu with
  | zero =>
    have he : singleton rs ≤ 2 := by unfold singleton;split <;> omega
    rw [bellman,Nat.sub_eq_zero_of_le he]
    exact stop_miss T x menu 0 size
  | succ b ih =>
    rw [bellman_succ]
    rcases best_cases (singleton rs) (forced T rs menu b) menu with hs | ⟨q,hq,he⟩
    · have h : singleton rs ≤ 2 := by unfold singleton;split <;> omega
      rw [hs,Nat.sub_eq_zero_of_le h]
      exact stop_miss T x menu (b+1) size
    rw [he,forced_order _ _ _ _ _ (T q x)]
    have hm := own T q hx
    by_cases small : (keep T rs q (T q x)).length = 1
    · have p := split_perm T rs q (T q x)
      rw [singleton_eq hm small,List.singleton_append] at p
      have hlen := split_size T rs q (T q x)
      have hpos : 0 < (keep T rs q (!T q x)).length := by omega
      have hle := bellman_le_rows T (keep T rs q (T q x)) (menu.erase q) b
      refine ((added_miss T p hpos (menu.erase q) b).extra List.erase_sublist).lower ?_
      omega
    · have hpos := List.length_pos_of_mem hm
      exact .ask hq (ih hm (by omega) (menu.erase q)) (by omega)

end ProbeFork.Rows
