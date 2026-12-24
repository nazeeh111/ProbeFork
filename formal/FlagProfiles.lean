import ErrorMatch

/-!
Converse for constructing examples. Opposite alternating faces with the
same common rows and equally many doubletons imply every required
noiseless batch equality.
-/

namespace ProbeFork.Robust

variable {Q R : Type} [DecidableEq Q] {xs ys : List Q} {T U : Table Q R}
  {rows other : List R} {S V : Support Q} {i f j : Q} {k : Nat} {b : Bool}

omit [DecidableEq Q] in
theorem bit_count (S : Support Q) (x : Word Q) : indicator S x ≤ 1 := by
  unfold indicator
  split <;> decide

private theorem shape_counts (l : List Nat) (h : ∀ i ∈ l, i ≤ 2) :
    l.length = l.count 0 + l.count 1 + l.count 2 ∧ l.sum = l.count 1 + 2*l.count 2 := by
  induction l with
  | nil => decide
  | cons i is ih =>
    obtain ⟨ha,hb⟩ := ih (fun j hj => h _ (List.mem_cons_of_mem i hj))
    have hi := h i List.mem_cons_self
    have he : i = 0 ∨ i = 1 ∨ i = 2 := by omega
    rcases he with e | e | e <;> subst i <;> simp <;> omega

private theorem shape_perm {l r : List Nat}
    (hl : ∀ i ∈ l, i ≤ 2) (hr : ∀ i ∈ r, i ≤ 2)
    (len : l.length = r.length) (sum : l.sum = r.sum) (doubles : l.count 2 = r.count 2) :
    l.Perm r := by
  obtain ⟨la,lb⟩ := shape_counts _ hl
  obtain ⟨ra,rb⟩ := shape_counts _ hr
  apply List.perm_iff_count.mpr
  intro k
  by_cases h : k ≤ 2
  · have he : k = 0 ∨ k = 1 ∨ k = 2 := by omega
    rcases he with e | e | e <;> subst k <;> omega
  · rw [List.count_eq_zero_of_not_mem (fun he => h (hl k he)),
      List.count_eq_zero_of_not_mem (fun he => h (hr k he))]

theorem Represents.full_bound (h : Represents T rows xs S) (c : Coordinates xs) :
    ∀ i ∈ law T rows xs, i ≤ 1 := by
  rw [law_cells _ _ c.unique]
  intro i hi
  obtain ⟨x,_,rfl⟩ := List.mem_map.mp hi
  rw [h x]
  exact bit_count S x

theorem Represents.full (h : Represents T rows xs S) (c : Coordinates xs) :
    profile T rows xs = List.replicate rows.length 1 := by
  have aux : ∀ l : List Nat, (∀ i ∈ l, i ≤ 1) →
      l.filter (· != 0) = List.replicate l.sum 1 := by
    intro l hl
    induction l with
    | nil => rfl
    | cons i is ih =>
      have hi := hl i List.mem_cons_self
      have ht := ih (fun j hj => hl j (List.mem_cons_of_mem i hj))
      have he : i = 0 ∨ i = 1 := by omega
      rcases he with rfl | rfl <;> simp [ht,Nat.add_comm,List.replicate_succ]
  rw [profile,aux _ (h.full_bound c),law_mass]

theorem full_profiles (c : Coordinates xs) (a : Represents T rows xs S)
    (b : Represents U rows xs V) : (law T rows xs).Perm (law U rows xs) := by
  have ha := a.full_bound c
  have hb := b.full_bound c
  apply shape_perm (fun i hi => Nat.le_trans (ha i hi) (by decide))
    (fun i hi => Nat.le_trans (hb i hi) (by decide))
  · rw [law_length,law_length]
  · rw [law_mass,law_mass]
  · rw [List.count_eq_zero_of_not_mem (fun hi => (by decide : ¬2 ≤ 1) (ha 2 hi)),
      List.count_eq_zero_of_not_mem (fun hi => (by decide : ¬2 ≤ 1) (hb 2 hi))]

theorem Represents.edge_bound (h : Represents T rows xs S) (c : Coordinates xs) (f : Q) :
    ∀ i ∈ law T rows (xs.erase f), i ≤ 2 := by
  rw [law_cells _ _ (c.unique.erase f)]
  intro i hi
  obtain ⟨x,_,rfl⟩ := List.mem_map.mp hi
  rw [h.edge c]
  exact Nat.add_le_add (bit_count _ _) (bit_count _ _)

theorem edge_profiles (c : Coordinates xs) (a : Represents T rows xs S)
    (v : Represents U rows xs V) (eq : twins xs S f b = twins xs V f b) :
    (law T rows (xs.erase f)).Perm (law U rows (xs.erase f)) := by
  apply shape_perm (a.edge_bound c f) (v.edge_bound c f)
  · rw [law_length,law_length]
  · rw [law_mass,law_mass]
  · rw [a.doubletons c,v.doubletons c]
    cases b
    · exact eq
    · rw [twin_orientation c S f false,twin_orientation c V f false]
      exact eq

theorem Single.regular_counts (s : Single S V f b) (hi : i ≠ f) : SameOld S V i := by
  intro x
  unfold edgeCount
  have he : turn x i f = x f := turn_else _ (Ne.symm hi)
  by_cases h : x f = b
  · have hh := he.trans h
    unfold indicator
    rw [s.switch x h,s.switch _ hh,s.face _ h i hi]
    by_cases hr : S x <;> simp [hr]
  · have hh : turn x i f ≠ b := fun e => h (he.symm.trans e)
    unfold indicator
    rw [s.common x h,s.common _ hh]

theorem restrict_cells (hn : xs.Nodup) (sub : ys.Sublist xs)
    (h : ∀ x, cell T rows xs x = cell U other xs x) :
    ∀ x, cell T rows ys x = cell U other ys x := by
  generalize he : xs.length = n
  induction n generalizing xs with
  | zero =>
    have eq := sub.eq_of_length (by have := sub.length_le; omega)
    exact eq ▸ h
  | succ n ih =>
    by_cases all : xs ⊆ ys
    · have eq := sub.eq_of_length (Nat.le_antisymm sub.length_le (hn.length_le_of_subset all))
      exact eq ▸ h
    have missing : ∃ i ∈ xs, i ∉ ys := by
      apply Classical.byContradiction
      intro e
      exact all (fun i hi => Classical.byContradiction fun h => e ⟨i,hi,h⟩)
    obtain ⟨i,hi,no⟩ := missing
    have hs := sub.erase i
    rw [List.erase_of_not_mem no] at hs
    apply ih (hn.erase i) hs
    · intro x
      rw [cell_split T rows hn hi,cell_split U other hn hi,h x,h (turn x i)]
    · rw [List.length_erase_of_mem hi,he]; rfl

/-- Every indexed subset has the same profile, including the full menu.
    Every subset missing a regular test agrees with labels. -/
theorem Single.matched (s : Single S V f b) (c : Coordinates xs)
    (a : Represents T rows xs S) (v : Represents U rows xs V)
    (eq : twins xs S f b = twins xs V f b) (hk : xs.length = k+2) :
    Matched T U rows xs k := by
  intro ys hs
  have hn := hs.nodup c.unique
  by_cases h : ∃ i, i ≠ f ∧ i ∉ ys
  · obtain ⟨i,hi,hm⟩ := h
    have sub := hs.erase i
    rw [List.erase_of_not_mem hm] at sub
    have he : ∀ x, cell T rows (xs.erase i) x = cell U rows (xs.erase i) x := by
      intro x
      rw [a.edge c,v.edge c,s.regular_counts hi]
    have hl : law T rows ys = law U rows ys := by
      rw [law_cells _ _ hn,law_cells _ _ hn]
      exact congrArg (List.map · (cube ys)) (funext (restrict_cells (c.unique.erase i) sub he))
    exact ⟨hl ▸ List.Perm.refl _,fun _ => hl⟩
  · have all : ∀ i, i ≠ f → i ∈ ys :=
      fun i hi => Classical.byContradiction fun m => h ⟨i,hi,m⟩
    by_cases hf : f ∈ ys
    · have sub : xs ⊆ ys := by
        intro i _
        by_cases e : i = f
        · exact e ▸ hf
        · exact all _ e
      have he := hs.eq_of_length (Nat.le_antisymm hs.length_le (c.unique.length_le_of_subset sub))
      subst ys
      exact ⟨full_profiles c a v,by intro; omega⟩
    · have sub := hs.erase f
      rw [List.erase_of_not_mem hf] at sub
      have inc : xs.erase f ⊆ ys := fun i hi => all _ (c.unique.mem_erase_iff.mp hi).1
      have he := sub.eq_of_length (Nat.le_antisymm sub.length_le
        ((c.unique.erase f).length_le_of_subset inc))
      subst ys
      refine ⟨edge_profiles c a v eq,?_⟩
      rw [List.length_erase_of_mem (c.all f)]
      intro
      omega

end ProbeFork.Robust
