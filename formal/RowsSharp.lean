import RowsObstruction

/-!
At two purchases a gap with matched pair profiles and all named flags
requires at least sixteen cases and six tests. Each color needs eight
cases. Two singletons with opposite colors lie outside both marked
cells, so they agree on two ordinary coordinates and disagree on at
least three others.
-/

namespace ProbeFork.Rows.Two

variable {Q R : Type} [DecidableEq Q] {T U : Table Q R} {rs : List R}
  {old : List Q} {e q r : Q} {i j c d : Bool}

theorem Mark.mass (a : Mark T U rs old e q i c) (b : Mark T U rs old e r j d)
    (diff : c ≠ d) (nd : rs.Nodup) (probes : (e :: old).Nodup) (hs : Shared T U old)
    (hp : Pairs T U rs old e) (ft : Full T rs (e :: old)) (fu : Full U rs (e :: old))
    (hm : MixedCriterion T U rs old e) (low : bellman T rs (e :: old) 2 ≤ 1) :
    8 ≤ (group T U rs e c).length := by
  have inside := a.size b diff hs hp (List.nodup_cons.mp probes).1 low
  have outside := a.outside_size b diff nd probes hs hp ft fu hm low
  rw [group_keep] at outside
  have total := split_size T (group T U rs e c) q i
  rw [group_inside a] at total
  have even := length_split T (group T U rs e c) e
  have balance : (keep T (group T U rs e c) e false).length =
      (keep T (group T U rs e c) e true).length :=
    group_balanced (both_orientations a b diff hs hp) c false
  omega

omit [DecidableEq Q] in
private theorem outside_both (a : Mark T U rs old e q i c) (b : Mark T U rs old e r j d)
    (diff : c ≠ d) (nd : rs.Nodup) (hs : Shared T U old) (hp : Pairs T U rs old e)
    (ft : Full T rs (e :: old)) (fu : Full U rs (e :: old)) :
    ∃ x ∈ rs, Isolates T rs old x ∧ color T U e x = c ∧ T q x = !i ∧ T r x = !j := by
  obtain ⟨x,hx,one⟩ := a.outside nd hs ft fu (both_orientations a b diff hs hp)
  obtain ⟨mh,col⟩ := group_mem.mp hx
  obtain ⟨hm,hq⟩ := List.mem_filter.mp mh
  refine ⟨x,hm,one,col,beq_iff_eq.mp hq,?_⟩
  have ne : T r x ≠ j := by
    intro eq
    have fact := b.mono x (List.mem_filter.mpr ⟨hm,beq_iff_eq.mpr eq⟩)
    exact diff (col.symm.trans fact)
  revert ne
  cases T r x <;> cases j <;> decide

omit [DecidableEq Q] in
theorem Mark.width (a : Mark T U rs old e q i c) (b : Mark T U rs old e r j d)
    (diff : c ≠ d) (nd : rs.Nodup) (probes : (e :: old).Nodup) (hs : Shared T U old)
    (hp : Pairs T U rs old e) (ft : Full T rs (e :: old)) (fu : Full U rs (e :: old))
    (hm : MixedCriterion T U rs old e) : 6 ≤ (e :: old).length := by
  obtain ⟨x,hx,sx,cx,xq,xr⟩ := outside_both a b diff nd hs hp ft fu
  obtain ⟨y,hy,sy,cy,yr,yq⟩ := outside_both b a (Ne.symm diff) nd hs hp ft fu
  have ne : color T U e x ≠ color T U e y := by rw [cx,cy];exact diff
  have gap := two_gap hm (List.nodup_cons.mp probes).2 hs ft fu hx hy sx sy ne
  have one : q ∈ common T old x y := mem_common.mpr ⟨a.member,xq.trans yq.symm⟩
  have two : r ∈ common T old x y := mem_common.mpr ⟨b.member,xr.trans yr.symm⟩
  have lower := at_least_two two one (a.differs b diff hs hp)
  rw [List.length_cons]
  omega

private theorem directional (nd : rs.Nodup) (hd : (e :: old).Nodup)
    (hs : Shared T U old) (ft : Full T rs (e :: old)) (fu : Full U rs (e :: old))
    (hn : Named T U rs (e :: old)) (hp : Pairs T U rs old e)
    (gap : bellman T rs (e :: old) 2 < bellman U rs (e :: old) 2) :
    16 ≤ rs.length ∧ 6 ≤ (e :: old).length := by
  have hf := flags_of_named hn
  have force := forced_gap nd hs hf gap
  have le : forced T rs (e :: old) 1 e ≤ bellman T rs (e :: old) 2 :=
    forced_upper T rs 1 List.mem_cons_self
  have diff := Nat.ne_of_lt (Nat.lt_of_le_of_lt le force)
  obtain ⟨q,i,c,r,j,d,a,b,ne⟩ := opposite_marks hs hf hp diff
  have low := low_value (ft.resolves nd) (both_orientations a b ne hs hp) force
  have mixed := hn.mixed (List.nodup_cons.mp hd).2 hs ft fu
  have ac := a.mass b ne nd hd hs hp ft fu mixed low
  have bd := b.mass a (Ne.symm ne) nd hd hs hp ft fu mixed low
  refine ⟨?_,a.width b ne nd hd hs hp ft fu mixed⟩
  rw [group_total T U rs e]
  cases c <;> cases d <;> first | exact False.elim (ne rfl) | omega

theorem two_purchase_threshold (nd : rs.Nodup) (hd : (e :: old).Nodup)
    (hs : Shared T U old) (ft : Full T rs (e :: old)) (fu : Full U rs (e :: old))
    (hn : Named T U rs (e :: old)) (hp : Pairs T U rs old e)
    (gap : bellman T rs (e :: old) 2 ≠ bellman U rs (e :: old) 2) :
    16 ≤ rs.length ∧ 6 ≤ (e :: old).length := by
  rcases Nat.lt_or_gt_of_ne gap with lt | gt
  · exact directional nd hd hs ft fu hn hp lt
  · exact directional nd hd (SharedSymm hs) fu ft hn.symm hp.symm gt

end ProbeFork.Rows.Two
