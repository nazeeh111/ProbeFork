import RowsShares

/-!
A sharp one-step comparison for *each* constrained count. An ordinary
first purchase can put the seed target alone in its child. A hit then costs
nothing. For a miss there are two lost copies, which suffice to pay for
a single missed seed case by the bound in RowsMiss.
-/

namespace ProbeFork.Rows

variable {Q R : Type} [DecidableEq Q] {T : Table Q R} {rs : List R}
  {e q : Q} {x : R} {old : List Q} {i want : Bool} {k n b : Nat}

private theorem ordinary_base (he : e ∉ old) (hr : 2 ≤ rs.length)
    (hq : q ∈ old)
    (h : Feasible (lift T e)
      (keep (lift T e) (expand rs) (some q) (lift T e (some q) (x,i)))
      (dropQuery (some e :: more old) (some q)) 0 (x,i) want k)
    (hl : n ≤ k + bellman (lift T e)
      (keep (lift T e) (expand rs) (some q) (!lift T e (some q) (x,i)))
      (dropQuery (some e :: more old) (some q)) 0) :
    Feasible T rs (e :: old) 0 x want (n - bellman T rs (e :: old) 0) := by
  have ne : q ≠ e := fun eq => he (eq ▸ hq)
  rw [keep_old T rs ne,Feasible.zero_iff,expanded_singleton] at h
  rw [keep_old T rs ne,bellman,expanded_singleton] at hl
  have hw : want = false := by
    have h' := h.1
    rw [expand_length] at h'
    have hne : 2 * (keep T rs q (lift T e (some q) (x,i))).length ≠ 1 := by omega
    exact h'.symm.trans (by simpa using hne)
  have hne : rs.length ≠ 1 := by omega
  subst want
  refine .stop (by simpa using hne) ?_
  have := h.2
  omega

private theorem seed_child (he : e ∉ old) (hx : x ∈ rs)
    (h : Feasible (lift T e) (expand rs) (some e :: more old) (b+1) (x,i) want k)
    (ih : 2 ≤ rs.length → Feasible T rs (e :: old) b x want (k - bellman T rs (e :: old) b)) :
    Feasible T rs (e :: old) b x want (k - bellman T rs (e :: old) b) ∨
      (want = false ∧ k + 2 ≤ 2 * bellman T rs (e :: old) b) := by
  by_cases one : rs.length = 1
  · have h' := singleton_eq hx one
    subst rs
    have pos : 1 ≤ bellman T [x] (e :: old) b :=
      Feasible.upper (Feasible.stop (by rfl) (Nat.le_refl 1) :
        Feasible T [x] (e :: old) b x true 1)
    cases want
    · right
      have loss := h.missed (mem_expand.mpr hx)
      rw [expand_length,List.length_singleton] at loss
      exact ⟨rfl,by omega⟩
    · left
      have le := h.upper
      rw [bellman_lift T _ old e he] at le
      exact (Feasible.singleton_true T x (e :: old) b).lower (by omega)
  · have := List.length_pos_of_mem hx
    exact .inl (ih (by omega))

theorem Feasible.seed (h :
    Feasible (lift T e) (expand rs) (some e :: more old) (b+1) (x,i) want n)
    (he : e ∉ old) (hx : x ∈ rs) (hr : 2 ≤ rs.length) :
    Feasible T rs (e :: old) b x want (n - bellman T rs (e :: old) b) := by
  induction b using Nat.strongRecOn generalizing rs old n with
  | ind b ih =>
    rcases h.cases with ⟨hs,hl⟩ | ⟨u,hu,k,hchild,hl⟩
    · rw [expanded_singleton] at hl
      have ne : rs.length ≠ 1 := by omega
      have ne' : (expand rs).length ≠ 1 := by rw [expand_length];omega
      have hw : want = false := hs.symm.trans (by simpa using ne')
      exact .stop (by simpa [hw] using ne) (by omega)
    simp only [more,List.mem_cons,List.mem_map] at hu
    rcases hu with rfl | rfl | ⟨q,hq,rfl⟩
    · exact after_share he true hchild hl
    · exact after_share he false hchild hl
    cases b with
    | zero => exact ordinary_base he hr hq hchild hl
    | succ d =>
      have ne : q ≠ e := fun eq => he (eq ▸ hq)
      have fresh : e ∉ old.erase q := fun hm => he (List.mem_of_mem_erase hm)
      have drop := drop_old old ne
      unfold dropQuery at drop
      have eq : lift T e (some q) (x,i) = T q x := by simp [lift,ne]
      rw [eq,keep_old T rs ne,drop] at hchild
      rw [eq,keep_old T rs ne,drop,bellman_lift T _ _ e fresh] at hl
      have member : q ∈ e :: old := List.mem_cons_of_mem _ hq
      have remove : (e :: old).erase q = e :: old.erase q :=
        List.erase_cons_tail (by simpa using Ne.symm ne)
      have top := forced_upper T rs d member
      rw [forced_order _ _ _ _ _ (T q x),remove] at top
      have child := seed_child fresh (own T q hx) hchild
        (fun hsize => ih d (Nat.lt_succ_self d) hchild fresh (own T q hx) hsize)
      rcases child with goal | ⟨hw,hlose⟩
      · rw [← remove] at goal
        refine .ask member goal ?_
        rw [remove]
        omega
      · subst want
        have miss := miss_two T hx hr (e :: old) (d+1)
        unfold Within at miss
        exact miss.lower (by omega)

/-- Count preservation includes feasibility at zero. A legal constrained
seed plan attaining n corresponds to a lifted plan attaining at least n
plus one unconstrained seed optimum, and conversely. -/
theorem constrained_lift (he : e ∉ old) (hx : x ∈ rs) (hr : 2 ≤ rs.length) :
    Feasible (lift T e) (expand rs) (some e :: more old) (b+1) (x,i) want
      (n + bellman T rs (e :: old) b) ↔
    Feasible T rs (e :: old) b x want n := by
  constructor
  · intro h
    simpa using h.seed he hx hr
  · exact fun h => h.lifted he i

/-- Price as a cut in the natural numbers. This formulation includes the
case in which the constraint has infinite price. -/
theorem price_lift (he : e ∉ old) (hx : x ∈ rs) (hr : 2 ≤ rs.length) :
    Within (lift T e) (expand rs) (some e :: more old) (b+1) (x,i) want n ↔
    Within T rs (e :: old) b x want n := by
  unfold Within
  rw [bellman_lift T rs old e he b]
  constructor
  · exact fun h => (h.seed he hx hr).lower (by omega)
  · exact fun h => (h.lifted he i).lower (by omega)

end ProbeFork.Rows
