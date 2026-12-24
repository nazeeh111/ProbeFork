import Neighborhood

/-!
A greedy union of classes, followed by trimming, realizes any requested
cardinality. Keep a designated word so that the new mask intersects
the first one. No isoperimetric extremality is assumed.
-/

namespace ProbeFork.Robust

variable {Q : Type} [DecidableEq Q] {l : List Q} {P R : Support Q} {a : Word Q}
  {t m A H : Nat}

open scoped Classical

theorem count_member {α : Type} {xs : List α} {p : α → Prop}
    (h : 0 < countWhere xs p) : ∃ x ∈ xs, p x := by
  induction xs with
  | nil => simp at h
  | cons x xs ih =>
    rw [count_cons] at h
    by_cases he : p x
    · exact ⟨x,List.mem_cons_self,he⟩
    · obtain ⟨y,hy,hq⟩ := ih (by simpa [he] using h)
      exact ⟨y,List.mem_cons_of_mem _ hy,hq⟩

theorem count_positive {α : Type} {xs : List α} {p : α → Prop} {x : α}
    (hx : x ∈ xs) (hp : p x) : 0 < countWhere xs p :=
  List.length_pos_of_mem (List.mem_filter.mpr ⟨hx,decide_eq_true hp⟩)

theorem thin (hn : l.Nodup) (ha : a ∈ cube l) (hp : P a)
    (ht : 0 < t) (he : t ≤ size l P) :
    ∃ R : Support Q, R a ∧ size l R = t ∧ ∀ x, R x → P x := by
  have len : ∃ n, size l P = t+n := ⟨size l P-t,by omega⟩
  obtain ⟨n,h⟩ := len
  clear he
  induction n generalizing P with
  | zero => exact ⟨P,hp,h,fun _ hx => hx⟩
  | succ n ih =>
    have nd := cube_nodup hn
    have card : size l (fun y => P y ∧ y = a) = 1 :=
      count_exact_one nd ha (fun _ => ⟨And.right,fun e => ⟨e ▸ hp,e⟩⟩)
    have split := count_split (cube l) P (· = a)
    have extra : 0 < size l (fun y => P y ∧ ¬ y = a) := by
      unfold size at *
      omega
    obtain ⟨z,hz,hp',ne⟩ := count_member extra
    have card' : size l (fun y => P y ∧ y = z) = 1 :=
      count_exact_one nd hz (fun _ => ⟨And.right,fun e => ⟨e ▸ hp',e⟩⟩)
    have split' := count_split (cube l) P (· = z)
    have sub : size l (fun y => P y ∧ ¬ y = z) = t+n := by
      unfold size at *
      omega
    obtain ⟨R,hR,hc,hsub⟩ := ih ⟨hp,Ne.symm ne⟩ sub
    exact ⟨R,hR,hc,fun y hy => (hsub y hy).1⟩

theorem closed_le (l : List Q) (h : ∀ y, P y → R y) :
    size l (Closed l P) ≤ size l (Closed l R) := by
  apply count_le
  rintro x (hx | ⟨i,hi,he⟩)
  · exact .inl (h x hx)
  · exact .inr ⟨i,hi,h _ he⟩

theorem closed_union (l : List Q) (P R : Support Q) :
    size l (Closed l (fun y => P y ∨ R y)) ≤
      size l (Closed l P) + size l (Closed l R) := by
  rw [size,count_split _ _ (Closed l P)]
  apply Nat.add_le_add (count_le _ (fun _ h => h.2))
  apply count_le
  rintro x ⟨(hp | hr) | ⟨i,hi,hp | hr⟩,h⟩
  · exact False.elim (h (.inl hp))
  · exact .inl hr
  · exact False.elim (h (.inr ⟨i,hi,hp⟩))
  · exact .inr ⟨i,hi,hr⟩

structure Classes (l : List Q) (C : Word Q → Support Q) (m A H : Nat) : Prop where
  self : ∀ x, C x x
  symm : ∀ {x y}, C x y → C y x
  trans : ∀ {x y z}, C x y → C y z → C x z
  mass : ∀ x, size l (C x) = m
  edge : ∀ x, A*size l (Closed l (C x)) ≤ H*m

variable {C : Word Q → Support Q}

private theorem Classes.grow (c : Classes l C m A H) (a : Word Q)
    (ht : t ≤ 2^l.length) (n : Nat) :
    ∃ P : Support Q, P a ∧ (∀ x y, P x → C x y → P y) ∧
      min n t ≤ size l P ∧ size l P ≤ t+m ∧ A*size l (Closed l P) ≤ H*size l P := by
  induction n with
  | zero =>
    refine ⟨C a,c.self a,fun _ _ hx h => c.trans hx h,?_,?_,?_⟩
    · simp
    · rw [c.mass]; omega
    · rw [c.mass]; exact c.edge a
  | succ n ih =>
    obtain ⟨P,hp,stable,lo,hi,edge⟩ := ih
    by_cases enough : t ≤ size l P
    · exact ⟨P,hp,stable,by omega,hi,edge⟩
    have complement : 0 < size l (fun y => ¬P y) := by
      have he : size l (fun _ => True) = size l P + size l (fun y => ¬P y) :=
        count_parts _ (fun _ => ⟨fun _ => Classical.em _,fun _ => trivial⟩)
          (fun _ h n => n h)
      rw [size_full] at he
      omega
    obtain ⟨y,hy,ny⟩ := count_member complement
    have disjoint : ∀ x, P x → ¬ C y x := fun x hx he => ny (stable x y hx (c.symm he))
    have total : size l (fun x => P x ∨ C y x) = size l P + m := by
      rw [← c.mass y]
      exact count_parts _ (fun _ => Iff.rfl) disjoint
    have pos : 0 < m := (c.mass y) ▸ (show 0 < size l (C y) from count_positive hy (c.self y))
    refine ⟨fun x => P x ∨ C y x,.inl hp,?_,by omega,by omega,?_⟩
    · rintro x z (he | he) h
      · exact .inl (stable x z he h)
      · exact .inr (c.trans he h)
    · rw [total,Nat.mul_add]
      apply Nat.le_trans (Nat.mul_le_mul_left A (closed_union l P (C y)))
      rw [Nat.mul_add]
      exact Nat.add_le_add edge (c.edge y)

theorem Classes.choose (c : Classes l C m A H) (hn : l.Nodup) (ha : a ∈ cube l)
    (ht : 0 < t) (le : t ≤ 2^l.length) :
    ∃ P : Support Q, P a ∧ size l P = t ∧ A*size l (Closed l P) ≤ H*(t+m) := by
  obtain ⟨R,hr,_,lo,hi,edge⟩ := c.grow a le t
  rw [Nat.min_self] at lo
  obtain ⟨P,hp,card,sub⟩ := thin hn ha hr ht lo
  exact ⟨P,hp,card,Nat.le_trans (Nat.mul_le_mul_left A (closed_le l sub))
    (Nat.le_trans edge (Nat.mul_le_mul_left H hi))⟩

end ProbeFork.Robust
