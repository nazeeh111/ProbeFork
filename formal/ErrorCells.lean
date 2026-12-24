import SupportDifference
import Projection

/-!
Word counts for ordinary tables. The law from Decision lists the count
of each word of the projected cube. Its doubletons on all but one
coordinate count the edges with both vertices in the full support.
-/

namespace ProbeFork.Robust

variable {Q R : Type} {xs ys : List Q} {T U : Table Q R} {rows other : List R}
  {i j : Q} {x y : Word Q}

open scoped Classical

noncomputable def cell (T : Table Q R) (rows : List R) (xs : List Q) (x : Word Q) :=
  countWhere rows fun r => ∀ i ∈ xs, T i r = x i

def support (T : Table Q R) (rows : List R) (xs : List Q) (x : Word Q) :=
  cell T rows xs x = 1

theorem cell_congr (T : Table Q R) (rows : List R) (h : ∀ i ∈ xs, x i = y i) :
    cell T rows xs x = cell T rows xs y :=
  count_congr _ (fun _ => ⟨fun a i hi => (a i hi).trans (h i hi),
    fun a i hi => (a i hi).trans (h i hi).symm⟩)

theorem cell_cons (T : Table Q R) (rows : List R) (xs : List Q) (i : Q) (x : Word Q) :
    cell T rows (i::xs) x = cell T (keep T rows i (x i)) xs x := by
  induction rows with
  | nil => rfl
  | cons r rs ih =>
    have eq : (∀ j ∈ i :: xs, T j r = x j) ↔ T i r = x i ∧ ∀ j ∈ xs, T j r = x j := by
      simp
    unfold cell keep at *
    rw [count_cons,eq,List.filter_cons,ih]
    by_cases h : T i r = x i
    · simp [h,count_cons]
    · simp [h]

variable [DecidableEq Q]

theorem cell_split (T : Table Q R) (rows : List R) (hn : xs.Nodup) (hi : i ∈ xs)
    (x : Word Q) :
    cell T rows (xs.erase i) x = cell T rows xs x + cell T rows xs (turn x i) := by
  apply count_parts
  · intro r
    constructor
    · intro hr
      by_cases he : T i r = x i
      · left
        intro j hj
        by_cases h : j = i
        · exact h ▸ he
        · exact hr _ (hn.mem_erase_iff.mpr ⟨h,hj⟩)
      · right
        intro j hj
        by_cases h : j = i
        · subst j
          rw [turn_at]
          exact (opposite_bit (Ne.symm he)).symm
        · exact (hr _ (hn.mem_erase_iff.mpr ⟨h,hj⟩)).trans (turn_else _ h).symm
    · rintro (hr | hr) j hj
      · exact hr _ (hn.mem_erase_iff.mp hj).2
      · exact (hr _ (hn.mem_erase_iff.mp hj).2).trans (turn_else _ (hn.mem_erase_iff.mp hj).1)
  · intro r h g
    have he := (h i hi).symm.trans (g i hi)
    simp at he

theorem law_cells (T : Table Q R) (rows : List R) (hn : xs.Nodup) :
    law T rows xs = (cube xs).map (cell T rows xs) := by
  induction xs generalizing rows with
  | nil =>
    simp only [law,cube,List.map_cons,List.map_nil]
    exact congrArg (fun n => [n]) (count_all rows (fun _ _ h => False.elim (List.not_mem_nil h))).symm
  | cons i is ih =>
    obtain ⟨hi,h⟩ := List.nodup_cons.mp hn
    rw [law,cube,List.map_append,List.map_map,ih _ h,ih _ h]
    congr 1
    · apply List.map_congr_left
      intro x hx
      rw [cell_cons,cube_zero hx hi]
    · apply List.map_congr_left
      intro x hx
      simp only [Function.comp_apply,cell_cons,turn_at,cube_zero hx hi,Bool.not_false]
      exact cell_congr _ _ (fun j hj => (turn_else _ (fun he : j = i => hi (he ▸ hj))).symm)

omit [DecidableEq Q] in
theorem cells_eq (hn : xs.Nodup) (he : law T rows xs = law U other xs) (x : Word Q) :
    cell T rows xs x = cell U other xs x := by
  induction xs generalizing rows other with
  | nil =>
    have h : rows.length = other.length := by simpa [law] using he
    unfold cell
    rw [count_all rows (by simp),count_all other (by simp),h]
  | cons i is ih =>
    rw [law,law] at he
    obtain ⟨h0,h1⟩ := List.append_inj he (by rw [law_length,law_length])
    rw [cell_cons,cell_cons]
    cases x i
    · exact ih (List.nodup_cons.mp hn).2 h0
    · exact ih (List.nodup_cons.mp hn).2 h1

theorem cube_perm (h : xs.Perm ys) : (cube xs).Perm (cube ys) := by
  induction h with
  | nil => exact .refl _
  | cons i _ ih => exact ih.append (ih.map (turn · i))
  | trans _ _ ih₁ ih₂ => exact ih₁.trans ih₂
  | swap x y zs =>
    simp only [cube,List.map_append,List.map_map,Function.comp_def]
    rw [show (fun w : Word Q => turn (turn w x) y) =
        (fun w : Word Q => turn (turn w y) x) from funext fun w => turn_comm w x y]
    have shuffle : ∀ a b c d : List (Word Q),
        ((a ++ b) ++ (c ++ d)).Perm ((a ++ c) ++ (b ++ d)) := by
      intro a b c d
      rw [List.append_assoc a b,List.append_assoc a c,← List.append_assoc b c,
        ← List.append_assoc c b]
      exact (List.perm_append_comm.append_right d).append_left a
    exact shuffle _ _ _ _

theorem Coordinates.twin_count (c : Coordinates xs) (S : Support Q) (i : Q) :
    twins xs S i false = countWhere (cube (xs.erase i)) (fun x => S x ∧ S (turn x i)) := by
  have hp := cube_perm (List.perm_cons_erase (c.all i))
  rw [twins,size,count_perm hp,cube]
  unfold countWhere
  rw [List.filter_append]
  have h0 := c.unique.not_mem_erase (a := i)
  have he : ((cube (xs.erase i)).map (turn · i)).filter (fun x => decide (Twin S i false x)) = [] := by
    apply List.filter_eq_nil_iff.mpr
    intro x hx
    obtain ⟨y,hy,rfl⟩ := List.mem_map.mp hx
    simp [Twin,Active,cube_zero hy h0]
  rw [he,List.append_nil]
  apply congrArg List.length
  apply List.filter_congr
  intro x hx
  simp [Twin,Active,cube_zero hx h0]

theorem count_map_eq {α : Type} (l : List α) (f : α → Nat) (k : Nat) :
    (l.map f).count k = countWhere l (fun x => f x = k) := by
  induction l with
  | nil => rfl
  | cons x xs ih =>
    rw [List.map_cons,List.count_cons,count_cons,ih]
    by_cases h : f x = k <;> simp [h,Nat.add_comm]

end ProbeFork.Robust
