import Decision

/-!
A cube is indexed by a list containing each query exactly once. Complete
words are functions on these indices. A support is a predicate on complete
words, so every word has multiplicity zero or one.
-/

namespace ProbeFork.Robust

abbrev Word (Q : Type) := Q → Bool
abbrev Support (Q : Type) := Word Q → Prop

variable {Q : Type} [DecidableEq Q] {i j : Q} {xs : List Q}

structure Coordinates (xs : List Q) : Prop where
  unique : xs.Nodup
  all : ∀ i, i ∈ xs

def turn (x : Word Q) (i : Q) : Word Q := fun j => if j = i then !x j else x j

@[simp] theorem turn_at (x : Word Q) (i : Q) : turn x i i = !x i := by simp [turn]

@[simp] theorem turn_else (x : Word Q) (h : j ≠ i) : turn x i j = x j := by
  simp [turn,h]

@[simp] theorem turn_twice (x : Word Q) (i : Q) : turn (turn x i) i = x := by
  funext j
  by_cases h : j = i <;> simp [turn,h]

@[simp] theorem turn_ne (x : Word Q) (i : Q) : turn x i ≠ x := by
  intro h
  have he := congrFun h i
  simp at he

theorem turn_comm (x : Word Q) (i j : Q) :
    turn (turn x i) j = turn (turn x j) i := by
  funext k
  unfold turn
  split <;> split <;> simp_all

@[simp] theorem turn_inj (x : Word Q) : turn x i = turn x j ↔ i = j := by
  constructor
  · intro he
    by_cases h : i = j
    · exact h
    · have hh := congrFun he i
      simp [h] at hh
  · rintro rfl
    rfl

theorem turn_two_ne (x : Word Q) (h : i ≠ j) : turn (turn x i) j ≠ x := by
  intro he
  have hh := congrFun he i
  simp [h] at hh

theorem turn_cancel {x y : Word Q} (i : Q) (h : turn x i = turn y i) : x = y := by
  simpa using congrArg (turn · i) h

theorem one_place {x y : Word Q} (i : Q) (h : ∀ j, j ≠ i → x j = y j) :
    y = x ∨ y = turn x i := by
  by_cases he : x i = y i
  · left
    funext j
    by_cases hj : j = i
    · exact hj ▸ he.symm
    · exact (h j hj).symm
  · right
    funext j
    by_cases hj : j = i
    · subst j
      simp only [turn_at]
      cases hx : x i <;> cases hy : y i <;> simp_all
    · exact (h j hj).symm.trans (turn_else _ hj).symm

theorem two_places {x y : Word Q} (i j : Q)
    (h : ∀ k, k ≠ i → k ≠ j → x k = y k) :
    y = x ∨ y = turn x i ∨ y = turn x j ∨ y = turn (turn x i) j := by
  by_cases he : x i = y i
  · have hh : ∀ k, k ≠ j → x k = y k := by
      intro k hk
      by_cases hi : k = i
      · exact hi ▸ he
      · exact h k hi hk
    rcases one_place j hh with e | e
    · exact .inl e
    · exact .inr (.inr (.inl e))
  · have hh : ∀ k, k ≠ j → turn x i k = y k := by
      intro k hk
      by_cases hi : k = i
      · subst k
        simp only [turn_at]
        cases hx : x i <;> cases hy : y i <;> simp_all
      · exact (turn_else _ hi).trans (h k hi hk)
    rcases one_place j hh with e | e
    · exact .inr (.inl e)
    · exact .inr (.inr (.inr e))

omit [DecidableEq Q] in
theorem two_entries {l : List Q} (h : l.Nodup) (hl : 2 ≤ l.length) :
    ∃ i ∈ l, ∃ j ∈ l, i ≠ j := by
  match l with
  | [] | [_] => simp at hl
  | i :: j :: _ =>
    exact ⟨i, List.mem_cons_self, j, List.mem_cons_of_mem _ List.mem_cons_self,
      fun e => (List.nodup_cons.mp h).1 (List.mem_cons.mpr (.inl e))⟩

theorem Coordinates.two_away (c : Coordinates xs) (f : Q) (h : 3 ≤ xs.length) :
    ∃ i j, i ≠ f ∧ j ≠ f ∧ i ≠ j := by
  have le : 2 ≤ (xs.erase f).length := by rw [List.length_erase_of_mem (c.all f)]; omega
  obtain ⟨i,hi,j,hj,hn⟩ := two_entries (c.unique.erase f) le
  exact ⟨i,j,(c.unique.mem_erase_iff.mp hi).1,(c.unique.mem_erase_iff.mp hj).1,hn⟩

theorem Coordinates.pair_away (c : Coordinates xs) (f g : Q) (h : 4 ≤ xs.length)
    (ne : f ≠ g) :
    ∃ i j, (i ≠ f ∧ i ≠ g) ∧ (j ≠ f ∧ j ≠ g) ∧ i ≠ j := by
  have hg : g ∈ xs.erase f := c.unique.mem_erase_iff.mpr ⟨Ne.symm ne,c.all _⟩
  have le : 2 ≤ ((xs.erase f).erase g).length := by
    rw [List.length_erase_of_mem hg,List.length_erase_of_mem (c.all f)]
    omega
  obtain ⟨i,hi,j,hj,hn⟩ := two_entries ((c.unique.erase f).erase g) le
  have aux : ∀ a ∈ (xs.erase f).erase g, a ≠ f ∧ a ≠ g := by
    intro a ha
    obtain ⟨ag,af⟩ := (c.unique.erase f).mem_erase_iff.mp ha
    exact ⟨(c.unique.mem_erase_iff.mp af).1,ag⟩
  exact ⟨i,j,aux i hi,aux j hj,hn⟩

def cube : List Q → List (Word Q)
  | [] => [fun _ => false]
  | i :: is => cube is ++ (cube is).map (turn · i)

@[simp] theorem cube_length (xs : List Q) : (cube xs).length = 2^xs.length := by
  induction xs with
  | nil => rfl
  | cons i is ih => simp [cube,ih,Nat.pow_succ,Nat.mul_two]

theorem cube_zero {x : Word Q} (hx : x ∈ cube xs) (hi : i ∉ xs) : x i = false := by
  induction xs generalizing x with
  | nil =>
    obtain rfl := List.mem_singleton.mp hx
    rfl
  | cons j js ih =>
    have he : i ≠ j := fun e => hi (List.mem_cons.mpr (.inl e))
    have hn : i ∉ js := fun h => hi (List.mem_cons_of_mem j h)
    rcases List.mem_append.mp hx with h | h
    · exact ih h hn
    · obtain ⟨y,hy,rfl⟩ := List.mem_map.mp h
      exact (turn_else _ he).trans (ih hy hn)

theorem cube_nodup (h : xs.Nodup) : (cube xs).Nodup := by
  induction xs with
  | nil => simp [cube]
  | cons j js ih =>
    obtain ⟨hj,hn⟩ := List.nodup_cons.mp h
    have map_ne : ∀ l : List (Word Q), l.Nodup → (l.map (turn · j)).Nodup := by
      intro l hl
      induction l with
      | nil => simp
      | cons x l aux =>
        obtain ⟨hx,h⟩ := List.nodup_cons.mp hl
        refine List.nodup_cons.mpr ⟨?_,aux h⟩
        intro hh
        obtain ⟨y,hy,he⟩ := List.mem_map.mp hh
        exact hx ((turn_cancel j he) ▸ hy)
    refine List.nodup_append.mpr ⟨ih hn,map_ne _ (ih hn),?_⟩
    intro x hx y hy he
    obtain ⟨w,hw,rfl⟩ := List.mem_map.mp hy
    have he' := congrFun he j
    simp [cube_zero hx hj,cube_zero hw hj] at he'

theorem mem_cube {x : Word Q} (h : ∀ i, i ∉ xs → x i = false) : x ∈ cube xs := by
  induction xs generalizing x with
  | nil =>
    apply List.mem_singleton.mpr
    exact funext fun i => h i (by simp)
  | cons j js ih =>
    by_cases hx : x j = false
    · apply List.mem_append.mpr
      left
      apply ih
      intro i hi
      by_cases he : i = j
      · exact he ▸ hx
      · exact h i (by simp [he,hi])
    · apply List.mem_append.mpr
      right
      apply List.mem_map.mpr
      refine ⟨turn x j,ih ?_,turn_twice _ _⟩
      intro i hi
      by_cases he : i = j
      · subst i; simp_all
      · exact (turn_else _ he).trans (h i (by simp [he,hi]))

theorem Coordinates.mem (c : Coordinates xs) (x : Word Q) : x ∈ cube xs :=
  mem_cube fun i hi => False.elim (hi (c.all i))

theorem perm_turn (h : i ∈ xs) : ((cube xs).map (turn · i)).Perm (cube xs) := by
  induction xs with
  | nil => cases h
  | cons j js ih =>
    rw [cube,List.map_append,List.map_map]
    by_cases he : i = j
    · subst i
      simp only [Function.comp_def,turn_twice,List.map_id_fun']
      exact List.perm_append_comm
    · have hh := ih ((List.mem_cons.mp h).resolve_left he)
      apply hh.append
      rw [show (fun x : Word Q => turn x i) ∘ (fun x => turn x j) =
          (fun x : Word Q => turn x j) ∘ (fun x => turn x i) from
          funext (fun x => turn_comm x j i),← List.map_map]
      exact hh.map _

end ProbeFork.Robust
