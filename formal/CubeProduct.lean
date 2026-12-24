import PrefixCube

/-!
Factor counts on disjoint blocks of coordinates. A fiber is the set
of completions of an assignment to the first block.
-/

namespace ProbeFork.Robust

variable {Q : Type} [DecidableEq Q] {l r : List Q} {P R : Support Q} {x y : Word Q}
  {i : Q}

def plus (x y : Word Q) : Word Q := fun i => x i ^^ y i

def Local (l : List Q) (P : Support Q) :=
  ∀ x y, (∀ i ∈ l, x i = y i) → (P x ↔ P y)

omit [DecidableEq Q] in
theorem Local.weaken (h : Local l P) (sub : l ⊆ r) : Local r P :=
  fun x y e => h x y (fun _ hi => e _ (sub hi))

theorem Local.skip (h : Local l P) (hi : i ∉ l) (x : Word Q) : P (turn x i) ↔ P x :=
  h _ _ (fun _ hj => turn_else _ (fun e => hi (e ▸ hj)))

theorem plus_turn (x y : Word Q) (i : Q) : plus (turn x i) y = turn (plus x y) i := by
  funext j
  by_cases he : j = i
  · subst j
    simp only [plus,turn_at]
    cases x i <;> cases y i <;> decide
  · simp [plus,turn,he]

theorem plus_left (hn : (l++r).Nodup) (hy : y ∈ cube r)
    (x : Word Q) (hi : i ∈ l) : plus x y i = x i := by
  have ne : i ∉ r := fun h => (List.nodup_append.mp hn).2.2 _ hi _ h rfl
  simp [plus,cube_zero hy ne]

theorem plus_right (hn : (l++r).Nodup) (hx : x ∈ cube l)
    (y : Word Q) (hi : i ∈ r) : plus x y i = y i := by
  have ne : i ∉ l := fun h => (List.nodup_append.mp hn).2.2 _ h _ hi rfl
  simp [plus,cube_zero hx ne]

theorem sum_fibers (l r : List Q) (P : Support Q) :
    size (l++r) P = ((cube l).map (fun x => size r (fun y => P (plus x y)))).sum := by
  induction l generalizing P with
  | nil =>
    have h : ∀ y : Word Q, plus (fun _ => false) y = y := by
      intro y; funext j; simp [plus]
    simp [cube,h]
  | cons i is ih =>
    rw [List.cons_append,size,cube,count_append,count_map]
    change size (is++r) P + size (is++r) (fun x => P (turn x i)) = _
    rw [ih,ih,cube,List.map_append,List.sum_append,List.map_map]
    simp only [Function.comp_def,plus_turn]

theorem fibers {c : Nat}
    (h : ∀ x ∈ cube l, size r (fun y => P (plus x y)) = indicator R x * c) :
    size (l++r) P = size l R * c := by
  rw [sum_fibers,List.map_congr_left h]
  unfold size
  rw [← indicator_mass]
  induction cube l with
  | nil => simp
  | cons x xs ih => rw [List.map_cons,List.map_cons,List.sum_cons,List.sum_cons,ih,Nat.add_mul]

theorem independent (hn : (l++r).Nodup) (p : Local l P) (q : Local r R) :
    size (l++r) (fun x => P x ∧ R x) = size l P * size r R := by
  apply fibers
  intro x hx
  by_cases he : P x
  · rw [indicator,ite_eq_left he,Nat.one_mul]
    apply restrict_count
    intro y hy
    rw [p _ x (fun _ hi => plus_left hn hy x hi),
      q _ y (fun _ hi => plus_right hn hx y hi),and_iff_right he]
  · rw [indicator,ite_eq_right he,Nat.zero_mul]
    have hz : size r (fun _ => False) = 0 := count_empty _ (fun _ => id)
    rw [← hz]
    apply restrict_count
    intro y hy
    rw [p _ x (fun _ hi => plus_left hn hy x hi)]
    simp [he]

theorem size_full (l : List Q) : size l (fun _ => True) = 2^l.length := by
  rw [size,count_all _ (fun _ => trivial),cube_length]

theorem Local.extend (p : Local l P) (hn : (l++r).Nodup) :
    size (l++r) P = size l P * 2^r.length := by
  have h : Local r (fun _ => True) := fun _ _ _ => Iff.rfl
  simpa only [and_true,size_full] using independent hn p h

theorem count_le_on {α : Type} (l : List α) {p r : α → Prop}
    (h : ∀ x ∈ l, p x → r x) : countWhere l p ≤ countWhere l r := by
  induction l with
  | nil => exact Nat.le_refl _
  | cons x xs ih =>
    rw [count_cons,count_cons]
    apply Nat.add_le_add _ (ih (fun y hy => h y (List.mem_cons_of_mem x hy)))
    by_cases hp : p x
    · simp [hp,h x List.mem_cons_self hp]
    · simp [hp]

end ProbeFork.Robust
