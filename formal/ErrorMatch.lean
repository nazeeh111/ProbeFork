import ErrorCells
import ErrorBound

/-!
Pass from the original same-view hypothesis on tables to the signed
square, old-edge and doubleton data for the one-error argument.
-/

namespace ProbeFork.Robust

variable {Q R : Type} [DecidableEq Q] {xs ys : List Q} {T U : Table Q R}
  {rows other : List R} {S V : Support Q} {i j : Q} {k : Nat}

def Represents (T : Table Q R) (rows : List R) (xs : List Q) (S : Support Q) : Prop :=
  ∀ x, cell T rows xs x = indicator S x

theorem represents_support (c : Coordinates xs)
    (h : profile T rows xs = List.replicate rows.length 1) :
    Represents T rows xs (support T rows xs) := by
  intro x
  have hm : cell T rows xs x ∈ law T rows xs := by
    rw [law_cells T rows c.unique]
    exact List.mem_map.mpr ⟨x,c.mem x,rfl⟩
  by_cases he : cell T rows xs x = 0
  · simp [indicator,support,he]
  have hp : cell T rows xs x ∈ profile T rows xs :=
    List.mem_filter.mpr ⟨hm,by simpa using he⟩
  rw [h,List.mem_replicate] at hp
  simp [indicator,support,hp.2]

omit [DecidableEq Q] in
theorem indicator_mass (S : Support Q) (l : List (Word Q)) :
    (l.map (indicator S)).sum = countWhere l S := by
  induction l with
  | nil => rfl
  | cons x xs ih => rw [List.map_cons,List.sum_cons,count_cons,ih]; rfl

theorem Represents.size_eq (h : Represents T rows xs S) (c : Coordinates xs) :
    size xs S = rows.length := by
  have he := law_mass T rows xs
  rw [law_cells _ _ c.unique,show cell T rows xs = indicator S from funext h,
    indicator_mass] at he
  exact he

theorem Represents.edge (h : Represents T rows xs S) (c : Coordinates xs)
    (x : Word Q) (i : Q) : cell T rows (xs.erase i) x = edgeCount S x i := by
  rw [cell_split T rows c.unique (c.all i),h x,h (turn x i)]
  rfl

theorem Represents.square (h : Represents T rows xs S) (c : Coordinates xs)
    (x : Word Q) (ne : i ≠ j) :
    cell T rows ((xs.erase i).erase j) x = squareCount S x i j := by
  have hj := c.unique.mem_erase_iff.mpr ⟨Ne.symm ne,c.all j⟩
  rw [cell_split _ _ (c.unique.erase i) hj,h.edge c,h.edge c]
  rfl

theorem edge_two (S : Support Q) (x : Word Q) (i : Q) :
    edgeCount S x i = 2 ↔ S x ∧ S (turn x i) := by
  by_cases h : S x <;> by_cases h' : S (turn x i) <;> simp [edgeCount,indicator,h,h']

theorem Represents.doubletons (h : Represents T rows xs S) (c : Coordinates xs) (i : Q) :
    (law T rows (xs.erase i)).count 2 = twins xs S i false := by
  rw [law_cells _ _ (c.unique.erase i),count_map_eq,c.twin_count]
  apply count_congr
  exact fun x => by rw [h.edge c,edge_two]

theorem Represents.tie (h : Represents T rows xs S) (c : Coordinates xs) (j : Q) :
    2 ∈ profile T rows (xs.erase j) ↔ Tie S j := by
  rw [profile,List.mem_filter,law_cells _ _ (c.unique.erase j),List.mem_map]
  constructor
  · rintro ⟨⟨x,_,he⟩,_⟩
    rw [h.edge c,edge_two] at he
    exact ⟨x,he⟩
  · rintro ⟨x,hx,hy⟩
    have he : cell T rows (xs.erase j) x = 2 := by
      rw [h.edge c,edge_two]
      exact ⟨hx,hy⟩
    refine ⟨?_,by decide⟩
    by_cases hj : x j = false
    · refine ⟨x,mem_cube ?_,he⟩
      intro i hi
      by_cases e : i = j
      · exact e ▸ hj
      exact False.elim (hi (c.unique.mem_erase_iff.mpr ⟨e,c.all i⟩))
    · refine ⟨turn x j,mem_cube ?_,?_⟩
      · intro i hi
        by_cases e : i = j
        · subst i; simp_all
        exact False.elim (hi (c.unique.mem_erase_iff.mpr ⟨e,c.all i⟩))
      · rw [h.edge c,edge_two,turn_twice]
        exact ⟨hy,hx⟩

theorem view_marginals (c : Coordinates xs) (hk : xs.length = k+2)
    (view : SameView T U rows other xs k)
    (left : Represents T rows xs S) (right : Represents U other xs V)
    (old : law T rows (xs.erase j) = law U other (xs.erase j))
    (tie : 2 ∈ profile T rows (xs.erase j)) : Marginals xs S V j := by
  constructor
  · intro x i l ne
    have hl := c.unique.mem_erase_iff.mpr ⟨Ne.symm ne,c.all l⟩
    have hs : ((xs.erase i).erase l).Sublist xs := List.erase_sublist.trans List.erase_sublist
    have low := (view _ hs).2 (by
      rw [List.length_erase_of_mem hl,List.length_erase_of_mem (c.all i)]
      omega)
    rw [← left.square c _ ne,← right.square c _ ne]
    exact cells_eq ((c.unique.erase i).erase l) low x
  · intro x
    rw [← left.edge c,← right.edge c]
    exact cells_eq (c.unique.erase j) old x
  · exact (left.tie c j).mp tie
  · intro f
    rw [← left.doubletons c,← right.doubletons c]
    exact (view _ List.erase_sublist).1.count_eq _

theorem matched_marginals (c : Coordinates xs) (hk : xs.length = k+2)
    (view : Matched T U rows xs k)
    (left : profile T rows xs = List.replicate rows.length 1)
    (right : profile U rows xs = List.replicate rows.length 1)
    (old : ∀ i, i ≠ j → T i = U i) (tie : 2 ∈ profile T rows (xs.erase j)) :
    Marginals xs (support T rows xs) (support U rows xs) j := by
  apply view_marginals c hk view (represents_support c left) (represents_support c right) _ tie
  rw [law_cells _ _ (c.unique.erase _),law_cells _ _ (c.unique.erase _)]
  apply List.map_congr_left
  intro x _
  apply count_congr
  intro r
  constructor
  · intro h i hi
    rw [← old i (c.unique.mem_erase_iff.mp hi).1]
    exact h i hi
  · intro h i hi
    rw [old i (c.unique.mem_erase_iff.mp hi).1]
    exact h i hi

theorem matched_clean_bound (c : Coordinates xs) (hk : xs.length = k+2) (hl : 2 ≤ k)
    (view : Matched T U rows xs k)
    (left : profile T rows xs = List.replicate rows.length 1)
    (right : profile U rows xs = List.replicate rows.length 1)
    (old : ∀ i, i ≠ j → T i = U i) (tie : 2 ∈ profile T rows (xs.erase j))
    {a b : Nat}
    (ha : Maximum xs (k+1) (clean xs (support T rows xs)) a)
    (hb : Maximum xs (k+1) (clean xs (support U rows xs)) b) :
    (k+1+3)*distance a b ≤ k*rows.length := by
  have m := matched_marginals c hk view left right old tie
  have h := clean_bound m c (by omega) hk ha hb
  rw [(represents_support c left).size_eq c] at h
  exact h

end ProbeFork.Robust
