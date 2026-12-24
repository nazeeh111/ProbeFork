import RefineTrace

/-!
One unmatched purchase yields a changed ordinary singleton. If at most
two changed rows remain, the complemented policy can always earn at least
one success. Induction then gives 3h ≤ 2c + f for the entire subtree.
-/

namespace ProbeFork.Refinement

open Rows Deadline

variable {Q R : Type} {T U V : Table Q R} {rs xs ys zs : List R}
  {old menu : List Q} {e q : Q} {x y z : R} {f : R → Bool} {k : Nat}

private theorem just_one (nd : xs.Nodup) (hx : x ∈ xs)
    (no : ∀ y ∈ xs, y ≠ x → False) : xs.length = 1 := by
  have sub : xs ⊆ [x] := fun y hy =>
    List.mem_singleton.mpr (Classical.byContradiction (no y hy))
  exact Nat.le_antisymm (nd.length_le_of_subset sub) (List.length_pos_of_mem hx)

private theorem only_other (small : tally f xs true ≤ 2)
    (hx : x ∈ xs) (cx : f x = true)
    (hy : y ∈ xs) (cy : f y = true) (ny : y ≠ x)
    (hz : z ∈ xs) (cz : f z = true) (nz : z ≠ x) : y = z := by
  apply Classical.byContradiction
  intro ne
  have nd : [x,y,z].Nodup := by simp [Ne.symm ny,Ne.symm nz,ne]
  have sub : [x,y,z] ⊆ xs.filter (fun u => f u == true) := by
    intro u hu
    rcases List.mem_cons.mp hu with rfl | hu
    · exact List.mem_filter.mpr ⟨hx, beq_iff_eq.mpr cx⟩
    rcases List.mem_cons.mp hu with rfl | hu
    · exact List.mem_filter.mpr ⟨hy, beq_iff_eq.mpr cy⟩
    · rw [List.mem_singleton.mp hu]
      exact List.mem_filter.mpr ⟨hz, beq_iff_eq.mpr cz⟩
  have three : 3 ≤ tally f xs true := nd.length_le_of_subset sub
  omega

/-- There is at most one other changed row z. Every rival must agree with z
on any bit separating x from z, by the interval property. -/
theorem Trace.isolating_test (h : Trace T U rs old e xs ys menu)
    (g : Geometry T U rs old e) (small : tally (color T U e) xs true ≤ 2)
    (hx : x ∈ xs) (one : Isolates T rs old x) (cx : color T U e x = true) :
    xs.length = 1 ∨ ∃ q ∈ menu, (keep T xs q (T q x)).length = 1 := by
  by_cases rival : ∃ y ∈ xs, y ≠ x
  · obtain ⟨y,hy,ne⟩ := rival
    obtain ⟨z,hz,nz,cz,_⟩ := h.between g hx one cx hy ne
    have split : ∃ q ∈ old, T q x ≠ T q z := by
      apply Classical.byContradiction
      intro no
      exact nz (one z (h.rows hz) fun q hq => Classical.byContradiction fun diff =>
        no ⟨q,hq,diff⟩)
    obtain ⟨q,hq,diff⟩ := split
    refine .inr ⟨q,h.available x hx z hz q hq diff,
      just_one (List.filter_sublist.nodup h.distinct) (own T q hx) ?_⟩
    intro w hw nw
    obtain ⟨hm,bit⟩ := List.mem_filter.mp hw
    obtain ⟨u,hu,nu,cu,au⟩ := h.between g hx one cx hm nw
    have eq := only_other small hx cx hu cu nu hz cz nz
    rw [eq] at au
    exact diff (au q (mem_common.mpr ⟨hq,(beq_iff_eq.mp bit).symm⟩))
  · exact .inl (just_one h.distinct hx fun y hy ne => rival ⟨y,hy,ne⟩)

variable [DecidableEq Q]

/-- Transfer the singleton to the reversed menu. Either stop now or
use the one test that certifies the chosen changed row. -/
theorem Trace.recover (h : Trace T U rs old e xs ys menu)
    (g : Geometry T U rs old e)
    (link : Linked T U V (color T U e) xs ys zs menu)
    (small : tally (color T U e) xs true ≤ 2)
    (hx : x ∈ xs) (one : Isolates T rs old x) (cx : color T U e x = true) :
    1 ≤ bellman V zs menu 1 := by
  rcases h.isolating_test g small hx one cx with stop | ⟨q,hq,unique⟩
  · have unit := link.here.reversed stop (tally_pos.mpr ⟨x,hx,cx⟩)
    have score : singleton zs ≤ bellman V zs menu 1 := score_le V zs (t := .stop) .stop
    rw [singleton,ite_eq_left unit] at score
    exact score
  · have unit := (link.after hq (T q x)).here.reversed unique
      (tally_pos.mpr ⟨x,own T q hx,cx⟩)
    have score := forced_upper V zs 0 hq
    rw [forced_order _ _ _ _ _ (T q x), bellman, singleton, ite_eq_left unit] at score
    exact Nat.le_trans (Nat.le_add_right _ _) score

omit [DecidableEq Q] in
/-- Either answer may have the surplus. Parent sizes agree. -/
private theorem surplus_bit (size : xs.length = ys.length) (i : Bool)
    (diff : (keep T xs q i).length ≠ (keep U ys q i).length) :
    ∃ j, (keep U ys q j).length < (keep T xs q j).length := by
  have atT := split_size T xs q i
  have atU := split_size U ys q i
  by_cases more : (keep U ys q i).length < (keep T xs q i).length
  · exact ⟨i,more⟩
  · exact ⟨!i,by omega⟩

/-- The one-purchase base case. The discrepant test need not be
the one used to identify the changed row in the reversed policy. -/
theorem Trace.last (h : Trace T U rs old e xs ys menu) (g : Geometry T U rs old e)
    (ready : Ready T U V (color T U e) xs ys zs menu 0)
    (w : Discrepancy T U xs ys menu 1) :
    3 ≤ 2 * bellman V zs menu 1 + tally (color T U e) xs true := by
  by_cases small : tally (color T U e) xs true ≤ 2
  · obtain ⟨path,hp,len,ne⟩ := w
    cases path with
    | nil => cases len
    | cons a tail =>
      obtain ⟨q,i⟩ := a
      have empty : tail = [] := List.eq_nil_of_length_eq_zero (Nat.succ.inj len)
      subst tail
      have hq : q ∈ menu := hp.1
      obtain ⟨j,more⟩ := surplus_bit (T := T) (U := U) (q := q) ready.sizes i ne
      obtain ⟨x,live,one,cx⟩ := (h.after hq j).surplus g more
      have hx : x ∈ xs := (List.mem_filter.mp live).1
      have count : 0 < tally (color T U e) xs true := tally_pos.mpr ⟨x,hx,cx⟩
      have score := h.recover g ready.linked small hx one cx
      omega
  · omega

/-- A discrepancy propagates down both children, including the child
opposite the given word. The reversed menu is free to optimize at the end. -/
theorem Trace.charge (h : Trace T U rs old e xs ys menu) (g : Geometry T U rs old e)
    (ready : Ready T U V (color T U e) xs ys zs menu k)
    (w : Discrepancy T U xs ys menu (k+1)) :
    3 * 2^k ≤ 2 * bellman V zs menu (k+1) + tally (color T U e) xs true := by
  induction k generalizing xs ys zs menu with
  | zero => exact h.last g ready w
  | succ k ih =>
    obtain ⟨path,hp,len,ne⟩ := w
    cases path with
    | nil => cases len
    | cons a tail =>
      obtain ⟨q,i⟩ := a
      have hq : q ∈ menu := hp.1
      have d : Discrepancy T U (keep T xs q i) (keep U ys q i) (menu.erase q) (k+1) :=
        ⟨tail,hp.2,Nat.succ.inj len,ne⟩
      have each (j : Bool) := ih (h.after hq j) (ready.after hq j)
        (d.sibling (ready.counts (k+1) (Nat.le_refl _)) j)
      have left := each false
      have right := each true
      have top := forced_upper V zs (k+1) hq
      rw [forced] at top
      rw [Nat.pow_succ, tally_split T q (color T U e) xs true]
      omega

end ProbeFork.Refinement
