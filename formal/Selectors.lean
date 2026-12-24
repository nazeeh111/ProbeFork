import Neighborhood

/-!
Select one tail assignment per base assignment. A bit's label is its
contribution to the parity sums in the tail. An assignment is at closed
distance one from a selected prefix whenever every required nonzero
pattern occurs either as a unit or as a label on the base.
-/

namespace ProbeFork.Robust

abbrev Labels (Q : Type) := Q → Word Q
def zeroWord {Q : Type} : Word Q := fun _ => false

variable {Q : Type} [DecidableEq Q] {base tail : List Q} {M : Labels Q}
  {x y : Word Q} {i : Q} {P : Support Q}

def labelSum (M : Labels Q) (base : List Q) (x : Word Q) : Word Q :=
  fun j => parity (fun i => x i && M i j) base

def Selected (M : Labels Q) (base tail : List Q) (x : Word Q) :=
  ∀ j ∈ tail, x j = labelSum M base x j

def Covers (M : Labels Q) (base tail : List Q) :=
  ∀ y ∈ cube tail, y = zeroWord ∨ (∃ i ∈ tail, y = turn zeroWord i) ∨ ∃ i ∈ base, M i = y

omit [DecidableEq Q] in
theorem label_sum_local (M : Labels Q) (h : ∀ i ∈ base, x i = y i) :
    labelSum M base x = labelSum M base y := by
  induction base with
  | nil => rfl
  | cons i is ih =>
    have ht := ih (fun j hj => h j (List.mem_cons_of_mem i hj))
    funext j
    change ((x i && M i j) ^^ labelSum M is x j) = ((y i && M i j) ^^ labelSum M is y j)
    rw [ht,h i List.mem_cons_self]

omit [DecidableEq Q] in
theorem select_zero (M : Labels Q) (base tail : List Q) :
    Selected M base tail zeroWord := by
  intro j _
  induction base with
  | nil => rfl
  | cons i is ih =>
    change false = ((false && M i j) ^^ labelSum M is zeroWord j)
    rw [← ih]
    rfl

theorem label_turn (M : Labels Q) (hn : base.Nodup) (hi : i ∈ base)
    (x : Word Q) (j : Q) :
    labelSum M base (turn x i) j = (labelSum M base x j ^^ M i j) := by
  let y : Word Q := fun k => x k && M k j
  have e : (fun k => turn x i k && M k j) = if M i j then turn y i else y := by
    funext k
    by_cases he : k = i
    · subst k; cases h : M i j <;> simp [y,h]
    · cases M i j <;> simp [y,he,turn]
  unfold labelSum
  rw [e]
  cases h : M i j
  · simp [y]
  · rw [ite_eq_left rfl,parity_step hi hn]
    simp [y]

theorem selected_plus (hn : (base++tail).Nodup) (hx : x ∈ cube base) (hy : y ∈ cube tail)
    (M : Labels Q) :
    Selected M base tail (plus x y) ↔ y = trim tail (labelSum M base x) := by
  have ha := label_sum_local M (base := base) (fun _ hi => plus_left hn hy x hi)
  constructor
  · intro h
    funext j
    by_cases hj : j ∈ tail
    · have he := h j hj
      rw [plus_right hn hx y hj,ha] at he
      simpa [trim,hj] using he
    · simp [trim,hj,cube_zero hy hj]
  · intro h j hj
    rw [plus_right hn hx y hj,ha,h]
    simp [trim,hj]

theorem selected_intersection (hn : (base++tail).Nodup) (h : Local base P)
    (M : Labels Q) : size (base++tail) (fun x => P x ∧ Selected M base tail x) =
      size base P := by
  have hs : ∀ x ∈ cube base,
      size tail (fun y => P (plus x y) ∧ Selected M base tail (plus x y)) =
      indicator P x * 1 := by
    intro x hx
    let z := trim tail (labelSum M base x)
    have he : size tail (fun y => P (plus x y) ∧ Selected M base tail (plus x y)) =
        size tail (fun y => P x ∧ y = z) := by
      apply restrict_count
      intro y hy
      rw [h _ _ (fun _ hi => plus_left hn hy x hi),selected_plus hn hx hy]
    rw [he,Nat.mul_one]
    by_cases hp : P x
    · rw [indicator,ite_eq_left hp]
      exact count_exact_one (cube_nodup (List.nodup_append.mp hn).2.1)
        (trim_mem _ _) (fun _ => and_iff_right hp)
    · rw [indicator,ite_eq_right hp]
      exact count_empty _ (fun _ hh => hp hh.1)
  simpa only [Nat.mul_one] using fibers (P := fun x => P x ∧ Selected M base tail x) hs

theorem selected_count (hn : (base++tail).Nodup) (M : Labels Q) :
    size (base++tail) (Selected M base tail) = 2^base.length := by
  have ht : Local base (fun _ => True) := fun _ _ _ => Iff.rfl
  simpa only [true_and,size_full] using selected_intersection hn ht M

theorem Covers.dominates (h : Covers M base tail) (hn : (base++tail).Nodup)
    (x : Word Q) : Closed (base++tail) (Selected M base tail) x := by
  let r : Word Q := fun j => x j ^^ labelSum M base x j
  have eq : ∀ j ∈ tail, trim tail r j = (x j ^^ labelSum M base x j) :=
    fun _ hj => by simp [trim,hj,r]
  rcases h _ (trim_mem tail r) with zero | ⟨i,hi,unit⟩ | ⟨i,hi,tag⟩
  · left
    intro j hj
    have he := (eq j hj).symm.trans (congrFun zero j)
    unfold zeroWord at he
    cases e : x j <;> cases t : labelSum M base x j <;> simp_all
  · right
    refine ⟨i,List.mem_append.mpr (.inr hi),?_⟩
    intro j hj
    have he := (eq j hj).symm.trans (congrFun unit j)
    have hs : labelSum M base (turn x i) = labelSum M base x :=
      label_sum_local _ (fun k hk => turn_else _ ((List.nodup_append.mp hn).2.2 k hk i hi))
    rw [hs]
    by_cases e : j = i
    · subst j; simp [zeroWord] at he; rw [turn_at]
      cases a : x i <;> cases b : labelSum M base x i <;> simp_all
    · rw [turn_else _ e]
      simp [zeroWord,e] at he
      cases a : x j <;> cases b : labelSum M base x j <;> simp_all
  · right
    refine ⟨i,List.mem_append.mpr (.inl hi),?_⟩
    intro j hj
    have he := (congrFun tag j).trans (eq j hj)
    have ne : j ≠ i := Ne.symm ((List.nodup_append.mp hn).2.2 _ hi _ hj)
    rw [turn_else _ ne,label_turn M (List.nodup_append.mp hn).1 hi,he]
    cases x j <;> cases labelSum M base x j <;> decide

end ProbeFork.Robust
