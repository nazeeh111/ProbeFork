import RowsMiss

/-!
Translation after the first share. Buying either share fixes a section
isomorphic to the seed, with a possible flip of the distinguished bit.
-/

namespace ProbeFork.Rows

variable {Q R : Type} {T : Table Q R} {rs : List R}
  {x : R} {old : List Q} {b n : Nat} {want : Bool} {e : Q} {i : Bool}

theorem missed_mass (T : Table Q R) (hx : x ∈ rs) (t : Tree Q)
    (hm : hit T rs x t = false) :
    score T rs t + 2 ≤ rs.length := by
  induction t generalizing rs with
  | stop =>
    have hpos := List.length_pos_of_mem hx
    have hne : rs.length ≠ 1 := by simpa [hit] using hm
    simp only [score,singleton,hne,ite_false]
    omega
  | ask q l r il ir =>
    rw [hit] at hm
    rw [score,length_split T rs q]
    have hx' := own T q hx
    cases ht : T q x <;> rw [ht] at hx' hm
    · have := il hx' hm
      have := score_le_rows T (keep T rs q true) r
      omega
    · have := ir hx' hm
      have := score_le_rows T (keep T rs q false) l
      omega

variable [DecidableEq Q]

theorem Feasible.missed (h : Feasible T rs old b x false n) (hx : x ∈ rs) :
    n + 2 ≤ rs.length := by
  obtain ⟨u,_,he,hl⟩ := h
  have := missed_mass T hx u he
  omega

theorem Feasible.singleton_true (T : Table Q R) (x : R) (menu : List Q) (b : Nat) :
    Feasible T [x] menu b x true (bellman T [x] menu b) := by
  obtain ⟨t,ht,he⟩ := bellman_attained T [x] menu b
  exact ⟨t,ht,hit_singleton T x t,Nat.le_of_eq he.symm⟩

theorem section_back (T : Table Q R) (e : Q) (m : Bool) (x : R) (i : Bool) :
    sectionRow T e m (lift T e (share e m) (x,i)) x = (x,i) := by
  cases m <;> cases i <;> cases h : T e x <;> simp [sectionRow,share,lift,h]

theorem share_request (he : e ∉ old) (m : Bool) :
    Feasible (lift T e)
      (keep (lift T e) (expand rs) (share e m) (lift T e (share e m) (x,i)))
      (dropQuery (some e :: more old) (share e m)) b (x,i) want n ↔
    Feasible T rs (e :: old) b x want n := by
  let j := lift T e (share e m) (x,i)
  rw [keep_share,relabel_menu old e he]
  have h := feasible_map T (lift T e) (relabel e m) (sectionRow T e m j)
    (phase e j) (relabel_injective _ _) (section_read T e m j) rs (e :: old) b x want n
  unfold j at h
  rw [section_back] at h
  exact h

theorem share_value (T : Table Q R) (rs : List R) (he : e ∉ old)
    (b : Nat) (m j : Bool) :
    bellman (lift T e) (keep (lift T e) (expand rs) (share e m) j)
      (dropQuery (some e :: more old) (share e m)) b =
    bellman T rs (e :: old) b := by
  rw [keep_share,relabel_menu old e he]
  exact bellman_map T _ _ _ (phase e j) (relabel_injective _ _)
    (section_read T e m j) _ _ _

theorem Feasible.lifted (h : Feasible T rs (e :: old) b x want n)
    (he : e ∉ old) (i : Bool) :
    Feasible (lift T e) (expand rs) (some e :: more old) (b+1) (x,i) want
      (n + bellman T rs (e :: old) b) := by
  have hq : share e false ∈ some e :: more old := List.mem_cons_of_mem _ List.mem_cons_self
  refine Feasible.ask hq ((share_request (i := i) he false).mpr h) ?_
  have h' := share_value T rs he b false (!(lift T e (share e false) (x,i)))
  unfold dropQuery at h'
  rw [h']
  exact Nat.le_refl _

theorem after_share (he : e ∉ old) (m : Bool) {k : Nat}
    (h : Feasible (lift T e)
      (keep (lift T e) (expand rs) (share e m) (lift T e (share e m) (x,i)))
      (dropQuery (some e :: more old) (share e m)) b (x,i) want k)
    (hl : n ≤ k + bellman (lift T e)
      (keep (lift T e) (expand rs) (share e m) (!lift T e (share e m) (x,i)))
      (dropQuery (some e :: more old) (share e m)) b) :
    Feasible T rs (e :: old) b x want (n - bellman T rs (e :: old) b) := by
  rw [share_value T rs he] at hl
  exact ((share_request he m).mp h).lower (by omega)

end ProbeFork.Rows
