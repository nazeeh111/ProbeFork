import FeedbackValue

/-!
Whole-class certification. A leaf scores every name if all remaining
complete words agree, and no name otherwise. The class-size restriction
is needed in just one of the two settings.
-/

namespace ProbeFork.Feedback.Classes

open Tree

variable {Q R : Type} {T U : Table Q R} {xs ys : List R} {full menu : List Q}
  {q r : Q} {i j : Bool} {W : Nat}

/-- Every test in the entire instrument is constant on these names. -/
def Pure (T : Table Q R) (xs : List R) (full : List Q) : Prop :=
  ∀ q ∈ full, ¬ Splits T xs q

instance (T : Table Q R) (xs : List R) (full : List Q) :
    Decidable (Pure T xs full) := by
  unfold Pure
  infer_instance

/-- Every sublist of names with one common complete word has at most W names. -/
def Capped (T : Table Q R) (xs : List R) (full : List Q) (W : Nat) : Prop :=
  ∀ ys, ys.Sublist xs → Pure T ys full → ys.length ≤ W

theorem Capped.after (cap : Capped T xs full W) (q : Q) (i : Bool) :
    Capped T (keep T xs q i) full W :=
  fun ys h => cap ys (h.trans List.filter_sublist)

theorem Pure.sublist (h : Pure T xs full) (sub : ys.Sublist xs) : Pure T ys full := by
  intro p hp split
  apply h p hp
  have side (b : Bool) : (keep T ys p b).length ≤ (keep T xs p b).length :=
    (sub.filter _).length_le
  exact ⟨Nat.lt_of_lt_of_le split.1 (side false),Nat.lt_of_lt_of_le split.2 (side true)⟩

private theorem impure_size (h : ¬ Pure T xs full) : 2 ≤ xs.length := by
  apply Classical.byContradiction
  intro small
  apply h
  intro q _ split
  have := length_split T xs q
  unfold Splits at split
  omega

def credit (T : Table Q R) (full : List Q) (xs : List R) : Nat :=
  if Pure T xs full then xs.length else 0

theorem credit_le (T : Table Q R) (full : List Q) (xs : List R) :
    credit T full xs ≤ xs.length := by
  unfold credit
  split <;> omega

/-- Total credit for the two terminal children of an actual purchase. -/
def final (T : Table Q R) (full : List Q) (xs : List R) (q : Q) : Nat :=
  credit T full (keep T xs q false) + credit T full (keep T xs q true)

private theorem final_eq (T : Table Q R) (full : List Q) (xs : List R) (q : Q) (i : Bool) :
    final T full xs q =
      credit T full (keep T xs q i) + credit T full (keep T xs q (!i)) := by
  cases i <;> simp [final,Nat.add_comm]

private theorem sides (T : Table Q R) (xs : List R) (q : Q) (i : Bool) :
    xs.length = (keep T xs q i).length + (keep T xs q (!i)).length := by
  cases i <;> simp only [Bool.not_true,Bool.not_false,Nat.add_comm]
    <;> exact (length_split T xs q).trans (by omega)

private theorem both (h : Splits T xs q) (i : Bool) : 0 < (keep T xs q i).length := by
  cases i
  · exact h.1
  · exact h.2

private theorem subkeep (T : Table Q R) (xs : List R) (q : Q) (i : Bool) :
    (keep T xs q i).Sublist xs := List.filter_sublist

private theorem constant (flat : ¬ Splits T xs q) : ∃ i : Bool,
    keep T xs q i = xs ∧ (keep T xs q (!i)).length = 0 := by
  have size := length_split T xs q
  unfold Splits at flat
  by_cases h : (keep T xs q true).length = 0
  · exact ⟨false,(subkeep T xs q false).eq_of_length (by omega),h⟩
  exact ⟨true,(subkeep T xs q true).eq_of_length (by omega),show (keep T xs q false).length = 0 by omega⟩

theorem final_constant (flat : ¬ Splits T xs q) :
    final T full xs q = credit T full xs := by
  obtain ⟨b,kept,zero⟩ := constant flat
  rw [final_eq T full xs q b,kept]
  have := credit_le T full (keep T xs q (!b))
  omega

theorem final_mono (T : Table Q R) (full : List Q) (xs : List R) (q : Q) :
    credit T full xs ≤ final T full xs q := by
  by_cases h : Pure T xs full
  · have pure (i : Bool) : Pure T (keep T xs q i) full :=
      h.sublist List.filter_sublist
    simp only [final,credit,ite_eq_left h,ite_eq_left (pure _),length_split T xs q,Nat.le_refl]
  · simp [credit, h]

private theorem transfer (h : Pure T (keep T xs q i) full) (hr : r ∈ full) :
    ∃ j : Bool, (keep T xs q i).Sublist (keep T xs r j) ∧
      keep T (keep T xs q (!i)) r (!j) = keep T xs r (!j) := by
  obtain ⟨b,kept,empty⟩ := constant (h r hr)
  have low := keep_comm T xs q r i b
  have high := keep_comm T xs q r i (!b)
  rw [kept] at low
  rw [high] at empty
  refine ⟨b,low.symm ▸ (show (keep T (keep T xs r b) q i).Sublist
      (keep T xs r b) from List.filter_sublist),?_⟩
  rw [keep_comm]
  have := sides T (keep T xs r (!b)) q i
  exact (subkeep T (keep T xs r (!b)) q (!i)).eq_of_length (by omega)


/-- Suppose q scores more than splitter r and P is a pure q-child.
P is contained in one side X of r. The opposite side S of r is
contained in the other q-child D. Then X is impure, D contains
at least one point in X as well as all of S, and D is impure. -/
private theorem margins (cap : Capped T xs full W) (hr : r ∈ full)
    (split : Splits T xs r) (profit : final T full xs r < final T full xs q)
    (pure : Pure T (keep T xs q i) full) :
    final T full xs q ≤ W ∧ final T full xs q + 3 ≤ xs.length + final T full xs r := by
  obtain ⟨b,sub,opp⟩ := transfer pure hr
  have side := both split (!b)
  have nt := sides T xs r b
  have np := sides T xs q i
  have sSub : (keep T xs r (!b)).Sublist (keep T xs q (!i)) :=
    opp ▸ subkeep T (keep T xs q (!i)) r (!b)
  have impureX : ¬ Pure T (keep T xs r b) full := by
    intro px
    rw [final_eq T full xs r b, final_eq T full xs q i] at profit
    have under := sub.length_le
    by_cases d : Pure T (keep T xs q (!i)) full
    · have ps := d.sublist sSub
      simp only [credit,ite_eq_left pure,ite_eq_left px,ite_eq_left d,ite_eq_left ps] at profit
      omega
    · simp only [credit,ite_eq_left pure,ite_eq_left px,ite_eq_right d] at profit
      omega
  have longer : (keep T xs q i).length < (keep T xs r b).length := by
    have ne : (keep T xs q i).length ≠ (keep T xs r b).length :=
      fun h => impureX ((sub.eq_of_length h) ▸ pure)
    have := sub.length_le
    omega
  have impureD : ¬ Pure T (keep T xs q (!i)) full := by
    intro d
    apply d r hr
    have total := sides T (keep T xs q (!i)) r b
    rw [opp] at total
    have hit : 0 < (keep T (keep T xs q (!i)) r b).length := by omega
    rw [← opp] at side
    cases b
    · exact ⟨hit,side⟩
    · exact ⟨side,hit⟩
  have extra : 2 ≤ (keep T xs r (!b)).length + final T full xs r := by
    by_cases ps : Pure T (keep T xs r (!b)) full
    · rw [final_eq T full xs r b]
      simp only [credit,ite_eq_left ps]
      omega
    · exact Nat.le_trans (impure_size ps) (Nat.le_add_right _ _)
  have capped := cap _ (subkeep T xs q i) pure
  rw [final_eq T full xs q i]
  simp only [credit,ite_eq_left pure,ite_eq_right impureD]
  omega

/-- A profitable switch between two informative tests earns at most
one class. At least three additional names or credits are present. -/
theorem final_gap (cap : Capped T xs full W) (hr : r ∈ full)
    (split : Splits T xs r) (profit : final T full xs r < final T full xs q) :
    final T full xs q ≤ W ∧ final T full xs q + 3 ≤ xs.length + final T full xs r := by
  by_cases left : Pure T (keep T xs q false) full
  · exact margins cap hr split profit left
  by_cases right : Pure T (keep T xs q true) full
  · exact margins cap hr split profit right
  simp [final,credit,left,right] at profit

/-- W times the cell size controls the loss from using any splitter. -/
theorem final_bound (cap : Capped T xs full W) (hr : r ∈ full)
    (split : Splits T xs r) (q : Q) :
    (W+3)*final T full xs q ≤ (W+3)*final T full xs r + W*xs.length := by
  by_cases profit : final T full xs r < final T full xs q
  · obtain ⟨small,three⟩ := final_gap cap hr split profit
    have scaled := Nat.mul_le_mul_left W three
    simp only [Nat.add_mul,Nat.mul_add,Nat.mul_succ] at scaled ⊢
    omega
  exact Nat.le_trans (Nat.mul_le_mul_left _ (Nat.le_of_not_gt profit)) (Nat.le_add_right _ _)

end ProbeFork.Feedback.Classes
