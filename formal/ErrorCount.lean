import ErrorCube

/-!
Cardinality and counting inequalities for predicates on finite lists.
The decidable filter lemma also allows evaluation on concrete examples.
-/

namespace ProbeFork.Robust

variable {α β : Type}

open scoped Classical

noncomputable def countWhere (l : List α) (p : α → Prop) : Nat :=
  (l.filter (fun a => decide (p a))).length

variable {l : List α} {p r : α → Prop}

@[simp] theorem count_nil (p : α → Prop) : countWhere [] p = 0 := rfl

theorem count_cons (a : α) (l : List α) (p : α → Prop) :
    countWhere (a :: l) p = (if p a then 1 else 0) + countWhere l p := by
  by_cases h : p a <;> simp [countWhere,h,Nat.add_comm]

theorem count_filter (l : List α) (p : α → Prop) [DecidablePred p] :
    countWhere l p = (l.filter (fun a => decide (p a))).length := by
  unfold countWhere
  congr 2
  funext a
  apply Bool.eq_iff_iff.mpr
  simp

theorem count_congr (l : List α) (h : ∀ a, p a ↔ r a) :
    countWhere l p = countWhere l r := by
  rw [show p = r from funext fun a => propext (h a)]

theorem count_le (l : List α) (h : ∀ a, p a → r a) :
    countWhere l p ≤ countWhere l r := by
  induction l with
  | nil => exact Nat.le_refl _
  | cons a l ih =>
    rw [count_cons,count_cons]
    apply Nat.add_le_add _ ih
    by_cases hp : p a
    · simp [hp,h a hp]
    · simp [hp]

theorem count_empty (l : List α) (hp : ∀ a, ¬p a) : countWhere l p = 0 := by
  simp [countWhere,hp]

theorem count_all (l : List α) (hp : ∀ a, p a) : countWhere l p = l.length := by
  simp [countWhere,hp]

theorem count_bound (l : List α) (p : α → Prop) : countWhere l p ≤ l.length :=
  List.length_filter_le _ _

theorem count_perm {u : List α} (h : l.Perm u) (p : α → Prop) :
    countWhere l p = countWhere u p := (h.filter _).length_eq

theorem count_map (l : List α) (f : α → β) (p : β → Prop) :
    countWhere (l.map f) p = countWhere l (fun a => p (f a)) := by
  induction l with
  | nil => rfl
  | cons a l ih => rw [List.map_cons,count_cons,count_cons,ih]

theorem count_split (l : List α) (p r : α → Prop) :
    countWhere l p = countWhere l (fun a => p a ∧ r a) +
      countWhere l (fun a => p a ∧ ¬r a) := by
  induction l with
  | nil => rfl
  | cons a l ih =>
    rw [count_cons,count_cons,count_cons,ih]
    by_cases hp : p a <;> by_cases hr : r a <;> simp only [hp,hr,not_true,not_false_eq_true,
      true_and,false_and,ite_true,ite_false] <;> omega

theorem count_parts {s : α → Prop} (l : List α) (h : ∀ a, p a ↔ r a ∨ s a)
    (hn : ∀ a, r a → ¬s a) :
    countWhere l p = countWhere l r + countWhere l s := by
  rw [count_split l p r]
  congr 1
  · exact count_congr l fun a => ⟨And.right,fun ha => ⟨(h a).mpr (.inl ha),ha⟩⟩
  · apply count_congr
    intro a
    exact ⟨fun he => ((h a).mp he.1).resolve_left he.2,
      fun hs => ⟨(h a).mpr (.inr hs),fun hr => hn a hr hs⟩⟩

theorem count_cover (l : List α) (bs : List β) (q : β → α → Prop) (c : Nat)
    (bound : ∀ b ∈ bs, countWhere l (q b) ≤ c)
    (cover : ∀ a, p a → ∃ b ∈ bs, q b a) : countWhere l p ≤ bs.length * c := by
  induction bs generalizing p with
  | nil =>
    have hn : ∀ a, ¬p a := by simpa using cover
    simp [count_empty l hn]
  | cons b bs ih =>
    rw [count_split l p (q b),List.length_cons,Nat.succ_mul,Nat.add_comm _ c]
    apply Nat.add_le_add
    · exact Nat.le_trans (count_le l (fun _ h => h.2)) (bound b List.mem_cons_self)
    · refine ih (fun j hj => bound j (List.mem_cons_of_mem b hj)) ?_
      intro a ha
      obtain ⟨j,hj,hq⟩ := cover a ha.1
      exact ⟨j,(List.mem_cons.mp hj).resolve_left (fun he => ha.2 (he ▸ hq)),hq⟩

theorem count_single (h : l.Nodup) (hp : ∀ a b, p a → p b → a = b) :
    countWhere l p ≤ 1 := by
  induction l with
  | nil => simp
  | cons a l ih =>
    obtain ⟨hn,hl⟩ := List.nodup_cons.mp h
    rw [count_cons]
    by_cases ha : p a
    · have he : l.filter (fun x => decide (p x)) = [] := by
        apply List.filter_eq_nil_iff.mpr
        intro x hx hy
        exact hn ((hp x a (of_decide_eq_true hy) ha) ▸ hx)
      simp [countWhere,ha,he]
    · simpa [ha] using ih hl

theorem count_exact_one (h : l.Nodup) {a : α} (ha : a ∈ l)
    (hp : ∀ b, p b ↔ b = a) : countWhere l p = 1 := by
  have ub := count_single (p := p) h (fun x y hx hy => ((hp x).mp hx).trans ((hp y).mp hy).symm)
  have hn : a ∈ l.filter (fun x => decide (p x)) :=
    List.mem_filter.mpr ⟨ha,decide_eq_true ((hp a).mpr rfl)⟩
  have hb : 0 < countWhere l p := List.length_pos_of_mem hn
  omega

variable {Q : Type} [DecidableEq Q] {xs : List Q}

noncomputable abbrev size (xs : List Q) (S : Support Q) := countWhere (cube xs) S

theorem size_turn (c : Coordinates xs) (i : Q) (p : Support Q) :
    size xs p = size xs (fun x => p (turn x i)) :=
  (count_perm (perm_turn (c.all i)) p).symm.trans (count_map _ _ _)

theorem size_toggle (c : Coordinates xs) (i : Q) {p r : Support Q}
    (h : ∀ x, p (turn x i) ↔ r x) : size xs p = size xs r :=
  (size_turn c i p).trans (count_congr _ h)

end ProbeFork.Robust
