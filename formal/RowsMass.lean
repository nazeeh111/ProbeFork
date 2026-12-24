import RowsBound

/-!
Counting an ordinary mixed cell. If a changed singleton is present and k
more orders of count agreement are available, the cell has at least 2^k
changed singletons. Choose a separating coordinate between two such
points and recurse on both sides. No moment or profile equality is used.
-/

namespace ProbeFork.Rows

variable {Q R : Type} {T U : Table Q R} {rs : List R} {x y : R} {e : Q}
  {old qs : List Q} {k b : Nat}

def Changed (T U : Table Q R) (rs : List R) (old : List Q) (e : Q) (x : R) : Prop :=
  x ∈ rs ∧ Isolates T rs old x ∧ T e x ≠ U e x

def TwoColors (T U : Table Q R) (rs : List R) (old : List Q) (e : Q) : Prop :=
  (∃ x, Changed T U rs old e x) ∧ (∃ y ∈ rs, Isolates T rs old y ∧ T e y = U e y)

theorem TwoColors.of_gap [DecidableEq Q] (nd : rs.Nodup) (fresh : e ∉ old)
    (hs : Shared T U old) (ft : Full T rs (e :: old)) (fu : Full U rs (e :: old))
    (gap : ¬ SameValues T U rs (e :: old) b) : TwoColors T U rs old e := by
  constructor
  · apply Classical.byContradiction
    intro no
    apply gap
    apply values_single_color nd fresh hs ft fu false
    intro x hx one
    have eq : T e x = U e x := Classical.byContradiction fun h => no ⟨x,hx,one,h⟩
    simp [color,eq]
  · apply Classical.byContradiction
    intro no
    apply gap
    apply values_single_color nd fresh hs ft fu true
    intro x hx one
    have ne : T e x ≠ U e x := fun h => no ⟨x,hx,one,h⟩
    unfold color
    revert ne
    cases T e x <;> cases U e x <;> decide

private theorem color_flip (h : Changed T U rs old e x) : color T U e x = true := by
  have ne := h.2.2
  unfold color
  revert ne
  cases T e x <;> cases U e x <;> decide

private theorem double_block (hx : x ∈ rs) (hx' : Doubled T rs old x)
    (hs : Shared T U old) (ft : Full T rs (e :: old)) (fu : Full U rs (e :: old)) :
    ∃ a : List R, a.Nodup ∧ a.length = 2 ∧ a ⊆ rs ∧
      ∀ z ∈ a, Doubled T rs old z ∧ color T U e z = color T U e x := by
  obtain ⟨y,hy,ne,ha⟩ := hx'
  refine ⟨[x,y],by simp [Ne.symm ne],rfl,?_,?_⟩
  · intro z hz
    rcases List.mem_cons.mp hz with rfl | h
    · exact hx
    · rw [List.mem_singleton.mp h]
      exact hy
  · intro z hz
    rcases List.mem_cons.mp hz with rfl | h
    · exact ⟨⟨y,hy,ne,ha⟩,rfl⟩
    · rw [List.mem_singleton.mp h]
      exact ⟨⟨x,hx,Ne.symm ne,ha.symm⟩,(equal_color hs ft fu hx hy ha).symm⟩

private theorem four_doubles (hx : x ∈ rs) (hy : y ∈ rs)
    (hc : color T U e x ≠ color T U e y)
    (hs : Shared T U old) (ft : Full T rs (e :: old)) (fu : Full U rs (e :: old))
    (hm : MixedCriterion T U rs old e) :
    ∃ a : List R, a.Nodup ∧ a.length = 4 ∧ a ⊆ rs ∧ ∀ z ∈ a, Doubled T rs old z := by
  have empty (w z : R) : Agree T [] w z := by simp [Agree]
  obtain ⟨u,hu,_,cu,du⟩ := hm [] (List.nil_sublist _) x hx y hy (empty _ _) hc
  obtain ⟨v,hv,_,cv,dv⟩ := hm [] (List.nil_sublist _) y hy x hx (empty _ _) (Ne.symm hc)
  obtain ⟨a,da,la,sa,pa⟩ := double_block hu du hs ft fu
  obtain ⟨c,dc,lc,sc,pc⟩ := double_block hv dv hs ft fu
  refine ⟨a ++ c,List.nodup_append.mpr ⟨da,dc,?_⟩,by rw [List.length_append,la,lc],?_,?_⟩
  · intro i hi j hj he
    subst j
    exact hc (((pa i hi).2.trans cu).symm.trans ((pc i hj).2.trans cv))
  · intro z hz
    exact (List.mem_append.mp hz).elim (fun h => sa h) fun h => sc h
  · intro z hz
    exact (List.mem_append.mp hz).elim (fun h => (pa z h).1) fun h => (pc z h).1

variable [DecidableEq Q]

private theorem neighbor (nd : rs.Nodup) (probes : (e :: old).Nodup)
    (hs : Shared T U old) (ft : Full T rs (e :: old)) (fu : Full U rs (e :: old))
    (hc : ∀ j ≤ k, SameCounts T U rs rs (e :: old) j)
    (hx : Changed T U rs old e x) (sub : qs ⊆ old) (short : qs.length < k) :
    ∃ z, Changed T U rs old e z ∧ Agree T qs x z ∧ z ≠ x := by
  let chosen := old.filter (fun q => decide (q ∈ qs))
  have sc : chosen.Sublist old := List.filter_sublist
  have fwd : qs ⊆ chosen := fun _ hq => List.mem_filter.mpr ⟨sub hq,decide_eq_true hq⟩
  have rev : chosen ⊆ qs := fun _ hq => of_decide_eq_true (List.mem_filter.mp hq).2
  have small := (sc.nodup (List.nodup_cons.mp probes).2).length_le_of_subset rev
  have path := allowed_readings T x ((List.Sublist.cons_cons e sc).nodup probes)
    (List.Sublist.cons_cons e sc).subset
  have eq := hc (chosen.length+1) (by omega) _ path (by simp [readings])
  apply Classical.byContradiction
  intro no
  have unique (z : R) (hz : z ∈ rs) (one : Isolates T rs old z)
      (change : T e z ≠ U e z) (ha : Agree T chosen x z) : z = x :=
    Classical.byContradiction fun ne => no ⟨z,⟨hz,one,change⟩,ha.mono fwd,ne⟩
  exact Nat.ne_of_lt (exposed nd sc hs ft fu hx.1 hx.2.1 hx.2.2 unique) eq.symm

theorem many_changed (nd : rs.Nodup) (probes : (e :: old).Nodup)
    (hs : Shared T U old) (ft : Full T rs (e :: old)) (fu : Full U rs (e :: old))
    (hc : ∀ j ≤ k, SameCounts T U rs rs (e :: old) j)
    (hx : Changed T U rs old e x) (sub : qs ⊆ old) (d : Nat) (space : qs.length + d ≤ k) :
    ∃ l : List R, l.Nodup ∧ l.length = 2^d ∧
      ∀ z ∈ l, Changed T U rs old e z ∧ Agree T qs x z := by
  induction d generalizing x qs with
  | zero =>
    refine ⟨[x],by simp,rfl,?_⟩
    intro z hz
    rw [List.mem_singleton.mp hz]
    exact ⟨hx,.refl _ _ _⟩
  | succ d ih =>
    obtain ⟨y,hy,ha,ne⟩ := neighbor nd probes hs ft fu hc hx sub (by omega)
    have different : ∃ q ∈ old, T q x ≠ T q y := by
      apply Classical.byContradiction
      intro no
      exact ne (hx.2.1 y hy.1 fun q hq => Classical.byContradiction fun h => no ⟨q,hq,h⟩)
    obtain ⟨q,hq,sep⟩ := different
    have sub' : q :: qs ⊆ old := by
      intro r hr
      exact (List.mem_cons.mp hr).elim (fun eq => eq.symm ▸ hq) fun h => sub h
    have len : (q :: qs).length + d ≤ k := by rw [List.length_cons];omega
    obtain ⟨l,dl,ll,pl⟩ := ih hx sub' len
    obtain ⟨r,dr,lr,pr⟩ := ih hy sub' len
    refine ⟨l ++ r,List.nodup_append.mpr ⟨dl,dr,?_⟩,?_,?_⟩
    · intro i hi j hj he
      subst j
      exact sep (((pl i hi).2 q List.mem_cons_self).trans ((pr i hj).2 q List.mem_cons_self).symm)
    · rw [List.length_append,ll,lr,Nat.pow_succ,Nat.mul_two]
    · intro z hz
      rcases List.mem_append.mp hz with hl | hr
      · exact ⟨(pl z hl).1,(agree_cons.mp (pl z hl).2).2⟩
      · exact ⟨(pr z hr).1,ha.trans (agree_cons.mp (pr z hr).2).2⟩

theorem mixed_mass (nd : rs.Nodup) (probes : (e :: old).Nodup)
    (hs : Shared T U old) (ft : Full T rs (e :: old)) (fu : Full U rs (e :: old))
    (hn : Named T U rs (e :: old)) (hc : ∀ j ≤ k, SameCounts T U rs rs (e :: old) j)
    (both : TwoColors T U rs old e) : 2^k + 5 ≤ rs.length := by
  obtain ⟨⟨x,hx⟩,y,hy,one,same⟩ := both
  have cy : color T U e y = false := by simp [color,same]
  have cn : color T U e x ≠ color T U e y := by rw [color_flip hx,cy];decide
  obtain ⟨a,da,la,sa,pa⟩ := four_doubles hx.1 hy cn hs ft fu
    (hn.mixed (List.nodup_cons.mp probes).2 hs ft fu)
  obtain ⟨l,dl,ll,pl⟩ := many_changed nd probes hs ft fu hc hx (List.nil_subset _) k
    (by simp)
  have dy : y ∉ l := fun h => (pl y h).1.2.2 same
  have single (z : R) (hz : z ∈ y :: l) : z ∈ rs ∧ Isolates T rs old z := by
    rcases List.mem_cons.mp hz with rfl | hm
    · exact ⟨hy,one⟩
    · exact ⟨(pl z hm).1.1,(pl z hm).1.2.1⟩
  have unique : ((y :: l) ++ a).Nodup := by
    refine List.nodup_append.mpr ⟨List.nodup_cons.mpr ⟨dy,dl⟩,da,?_⟩
    intro i hi j hj he
    subst j
    exact (single i hi).2.not_doubled (pa i hj)
  have sub : (y :: l) ++ a ⊆ rs := by
    intro z hz
    exact (List.mem_append.mp hz).elim (fun hm => (single z hm).1) fun hm => sa hm
  have size := unique.length_le_of_subset sub
  rw [List.length_append,List.length_cons,ll,la] at size
  exact size

theorem named_population (nd : rs.Nodup) (probes : (e :: old).Nodup)
    (hs : Shared T U old) (ft : Full T rs (e :: old)) (fu : Full U rs (e :: old))
    (hn : Named T U rs (e :: old)) (hc : ∀ j ≤ k, SameCounts T U rs rs (e :: old) j)
    (gap : ¬ SameValues T U rs (e :: old) b) : 2^k + 5 ≤ rs.length :=
  mixed_mass nd probes hs ft fu hn hc
    (TwoColors.of_gap nd (List.nodup_cons.mp probes).1 hs ft fu gap)

end ProbeFork.Rows
