import RowsPressure

/-!
Balance by color and extraction of an ordinary singleton. A surplus of
one answer within an ordinary cell cannot come from doubletons, because
their two entries carry opposite answers and have the same color.
-/

namespace ProbeFork.Rows.Two

variable {Q R : Type} {T U : Table Q R} {rs : List R} {e q r : Q}
  {old : List Q} {i j c d : Bool} {x y : R}

def group (T U : Table Q R) (rs : List R) (e : Q) (c : Bool) : List R :=
  rs.filter fun z => color T U e z == c

theorem group_mem :
    x ∈ group T U rs e c ↔ x ∈ rs ∧ color T U e x = c := by
  simp [group]

theorem grouped (T U : Table Q R) (rs : List R) (e : Q) (c : Bool) :
    Mono T U (group T U rs e c) e c :=
  fun _ h => (group_mem.mp h).2

theorem group_total (T U : Table Q R) (rs : List R) (e : Q) :
    rs.length = (group T U rs e false).length + (group T U rs e true).length := by
  let table : Table Q R := fun _ z => color T U e z
  exact length_split table rs e

theorem group_keep (T U V : Table Q R) (rs : List R) (e q : Q) (c j : Bool) :
    group T U (keep V rs q j) e c = keep V (group T U rs e c) q j := by
  simp only [group,keep,List.filter_filter,Bool.and_comm]

theorem group_balanced (a : ∀ k, Aligned T U rs e k) (c j : Bool) :
    (keep T (group T U rs e c) e j).length = (keep T (group T U rs e c) e (!j)).length := by
  have split (V : Table Q R) (k : Bool) := group_total T U (keep V rs e k) e
  simp only [group_keep] at split
  have g (c k : Bool) := (grouped T U rs e c).aligned k
  have a0 := a false false
  have a1 := a true false
  have e0 := split T false
  have e1 := split U false
  have e2 := split U true
  have f0 := g false false
  have f1 := g false true
  have t0 := g true false
  have t1 := g true true
  simp only [Bool.false_xor,Bool.true_xor,Bool.not_false,Bool.not_true] at a0 a1 f0 f1 t0 t1
  cases c <;> cases j <;> simp only [Bool.not_false,Bool.not_true] <;> omega

theorem split_twin (hs : Shared T U old)
    (ft : Full T rs (e :: old)) (fu : Full U rs (e :: old))
    (hq : q ∈ old) (hx : x ∈ group T U (keep T rs q i) e c)
    (hy : y ∈ rs) (ne : y ≠ x) (ha : Agree T old x y) :
    y ∈ group T U (keep T rs q i) e c ∧ T e y = !T e x := by
  obtain ⟨hm,col⟩ := group_mem.mp hx
  obtain ⟨hx',bit⟩ := List.mem_filter.mp hm
  have he := equal_color hs ft fu hx' hy ha
  have ny := ft.split hx' hy ne ha
  refine ⟨group_mem.mpr ⟨List.mem_filter.mpr ⟨hy,?_⟩,he.symm.trans col⟩,?_⟩
  · rw [← ha q hq]
    exact bit
  · revert ny
    cases T e x <;> cases T e y <;> decide

theorem group_single (nd : rs.Nodup) (hs : Shared T U old)
    (ft : Full T rs (e :: old)) (fu : Full U rs (e :: old))
    (hq : q ∈ old)
    (larger : (keep T (group T U (keep T rs q i) e c) e (!j)).length <
      (keep T (group T U (keep T rs q i) e c) e j).length) :
    ∃ z ∈ group T U (keep T rs q i) e c, Isolates T rs old z := by
  let part := group T U (keep T rs q i) e c
  have nd' : part.Nodup := List.filter_sublist.nodup (List.filter_sublist.nodup nd)
  have inTable (z : R) (hz : z ∈ part) : z ∈ rs :=
    (List.mem_filter.mp (group_mem.mp hz).1).1
  apply Classical.byContradiction
  intro absent
  apply Nat.not_le_of_gt larger
  apply matching_length (M := Agree T old)
    (show (keep T part e j).Nodup from List.filter_sublist.nodup nd')
  · intro z hz
    obtain ⟨hm,bit⟩ := List.mem_filter.mp hz
    rcases isolates_or_doubled T rs old z with one | ⟨w,hw,ne,ha⟩
    · exact False.elim (absent ⟨z,hm,one⟩)
    obtain ⟨hw',b⟩ := split_twin hs ft fu hq hm hw ne ha
    rw [beq_iff_eq.mp bit] at b
    exact ⟨w,List.mem_filter.mpr ⟨hw',beq_iff_eq.mpr b⟩,ha⟩
  · intro z hz w hw u hzu hwu
    obtain ⟨hz',bz⟩ := List.mem_filter.mp hz
    obtain ⟨hw',bw⟩ := List.mem_filter.mp hw
    exact (ft z (inTable z hz') w (inTable w hw') (agree_cons.mpr
      ⟨(beq_iff_eq.mp bz).trans (beq_iff_eq.mp bw).symm,hzu.trans hwu.symm⟩)).symm

theorem group_inside (a : Mark T U rs old e q i c) :
    keep T (group T U rs e c) q i = keep T rs q i := by
  rw [← group_keep,group]
  apply List.filter_eq_self.mpr
  exact fun z hz => beq_iff_eq.mpr (a.mono _ hz)

theorem Mark.outside (a : Mark T U rs old e q i c)
    (nd : rs.Nodup) (hs : Shared T U old)
    (ft : Full T rs (e :: old)) (fu : Full U rs (e :: old))
    (all : ∀ k, Aligned T U rs e k) :
    ∃ z ∈ group T U (keep T rs q (!i)) e c, Isolates T rs old z := by
  have split (k : Bool) :
      (keep T (group T U rs e c) e k).length =
      (keep T (keep T rs q i) e k).length +
      (keep T (group T U (keep T rs q (!i)) e c) e k).length := by
    rw [group_keep,split_count T (group T U rs e c) q e i,group_inside a]
  have balance := group_balanced all c false
  change (keep T (group T U rs e c) e false).length =
    (keep T (group T U rs e c) e true).length at balance
  rw [split false,split true] at balance
  have ne := a.skew
  unfold Unequal at ne
  rcases Nat.lt_or_gt_of_ne ne with less | more
  · apply group_single nd hs ft fu a.member (j := false)
    simp only [Bool.not_false]
    omega
  · apply group_single nd hs ft fu a.member (j := true)
    simp only [Bool.not_true]
    omega

end ProbeFork.Rows.Two
