import RowsPrice

/-!
For a *particular* row, adaptive attainability of a success is equivalent
to a fixed isolating set of at most the same size. This does not imply
that a common design reaches all individually attainable rows.
-/

namespace ProbeFork.Rows

variable {Q R : Type} {T U : Table Q R} {rs : List R} {x : R}
  {menu qs : List Q} {q : Q} {b : Nat}

theorem isolate_after :
    Isolates T rs (q :: qs) x ↔ Isolates T (keep T rs q (T q x)) qs x := by
  constructor
  · intro h y hy ha
    obtain ⟨hm,he⟩ := List.mem_filter.mp hy
    exact h y hm (agree_cons.mpr ⟨(beq_iff_eq.mp he).symm,ha⟩)
  · intro h y hy ha
    obtain ⟨he,ht⟩ := agree_cons.mp ha
    exact h y (List.mem_filter.mpr ⟨hy,beq_iff_eq.mpr he.symm⟩) ht

theorem single_empty (nd : rs.Nodup) (hx : x ∈ rs) :
    Isolates T rs [] x ↔ rs.length = 1 := by
  constructor
  · intro h
    have sub : rs ⊆ [x] := by
      intro y hy
      exact List.mem_singleton.mpr (h y hy (fun q hq => False.elim (by cases hq)))
    exact Nat.le_antisymm (nd.length_le_of_subset sub) (List.length_pos_of_mem hx)
  · intro h
    rw [singleton_eq hx h]
    exact fun _ hm _ => List.mem_singleton.mp hm

theorem hit_fixed (T : Table Q R) (nd : rs.Nodup) (hx : x ∈ rs) (qs : List Q) :
    hit T rs x (batchTree qs) = true ↔ Isolates T rs qs x := by
  induction qs generalizing rs with
  | nil => rw [batchTree,hit,beq_iff_eq,single_empty nd hx]
  | cons q qs ih =>
    rw [batchTree,hit,isolate_after]
    have child := ih (List.filter_sublist.nodup nd) (own T q hx)
    split <;> exact child

theorem Reachable.mono (h : Reachable T rs menu b x) {k : Nat} (hl : b ≤ k) :
    Reachable T rs menu k x := by
  obtain ⟨us,hu,hs,hi⟩ := h
  exact ⟨us,hu,Nat.le_trans hs hl,hi⟩

theorem Named.reachable (h : Named T U rs menu) (hx : x ∈ rs) :
    Reachable T rs menu b x ↔ Reachable U rs menu b x := by
  constructor
  · rintro ⟨us,hu,hl,hi⟩
    exact ⟨us,hu,hl,(h us hu x hx).mp hi⟩
  · rintro ⟨us,hu,hl,hi⟩
    exact ⟨us,hu,hl,(h us hu x hx).mpr hi⟩

def Affordable (T : Table Q R) (rs : List R) (menu : List Q) (b : Nat) (x : R) : Prop :=
  ∃ qs, qs ⊆ menu ∧ qs.length ≤ b ∧ Isolates T rs qs x

theorem isolate_subset (hi : Isolates T rs qs x) {us : List Q} (sub : qs ⊆ us) :
    Isolates T rs us x :=
  fun y hy ha => hi y hy (ha.mono sub)

theorem Affordable.mono (h : Affordable T rs menu b x) {d : Nat} (le : b ≤ d) :
    Affordable T rs menu d x := by
  obtain ⟨us,sub,len,hi⟩ := h
  exact ⟨us,sub,Nat.le_trans len le,hi⟩

theorem Affordable.reachable (h : Affordable T rs menu b x) (nd : menu.Nodup) :
    Reachable T rs menu b x := by
  classical
  obtain ⟨us,sub,len,hi⟩ := h
  let ordered := menu.filter (fun q => decide (q ∈ us))
  have sub' : ordered.Sublist menu := List.filter_sublist
  have use : ordered ⊆ us := fun _ hq => of_decide_eq_true (List.mem_filter.mp hq).2
  exact ⟨ordered,sub',Nat.le_trans ((sub'.nodup nd).length_le_of_subset use) len,
    isolate_subset hi (fun _ hq => List.mem_filter.mpr ⟨sub hq,decide_eq_true hq⟩)⟩

variable [DecidableEq Q]

theorem feasible_tests {n : Nat} (h : Feasible T rs menu b x true n)
    (nd : rs.Nodup) (hx : x ∈ rs) :
    Affordable T rs menu b x := by
  induction b generalizing menu rs n with
  | zero =>
    obtain ⟨hm,_⟩ := Feasible.zero_iff.mp h
    exact ⟨[],List.nil_subset _,Nat.zero_le _,(single_empty nd hx).mpr (beq_iff_eq.mp hm)⟩
  | succ b ih =>
    rcases h.cases with ⟨hm,_⟩ | ⟨q,hq,k,hc,_⟩
    · exact ⟨[],List.nil_subset _,Nat.zero_le _,(single_empty nd hx).mpr (beq_iff_eq.mp hm)⟩
    · obtain ⟨qs,sub,len,hi⟩ := ih hc (List.filter_sublist.nodup nd) (own T q hx)
      refine ⟨q :: qs,?_,Nat.succ_le_succ len,isolate_after.mpr hi⟩
      intro r hr
      rcases List.mem_cons.mp hr with rfl | hr
      · exact hq
      · exact List.mem_of_mem_erase (sub hr)

theorem feasible_iff_reachable (nd : rs.Nodup) (hd : menu.Nodup) (hx : x ∈ rs) :
    Feasible T rs menu b x true 0 ↔ Reachable T rs menu b x := by
  constructor
  · exact fun h => (feasible_tests h nd hx).reachable hd
  · rintro ⟨qs,sub,len,hi⟩
    exact ⟨batchTree qs,fits_batchTree sub len,(hit_fixed T nd hx qs).mpr hi,Nat.zero_le _⟩

theorem Named.attainable (h : Named T U rs menu)
    (nd : rs.Nodup) (hd : menu.Nodup) (hx : x ∈ rs) :
    Feasible T rs menu b x true 0 ↔ Feasible U rs menu b x true 0 := by
  rw [feasible_iff_reachable nd hd hx,feasible_iff_reachable nd hd hx]
  exact h.reachable hx

end ProbeFork.Rows
