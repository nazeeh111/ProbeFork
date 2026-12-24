import CubeProduct

/-!
Closed one-step neighborhoods on the prefix cube. For two independent
conditions, a failed first condition uses the only available bit change.
That gives a disjoint decomposition and a product rule for the boundary.
-/

namespace ProbeFork.Robust

variable {Q : Type} [DecidableEq Q] {l r : List Q} {P R : Support Q} {x : Word Q}

def Closed (l : List Q) (P : Support Q) (x : Word Q) := P x ∨ ∃ i ∈ l, P (turn x i)
def Fringe (l : List Q) (P : Support Q) (x : Word Q) := Closed l P x ∧ ¬ P x

theorem Local.closed (h : Local l P) : Local l (Closed l P) := by
  intro x y e
  have he : ∀ i, P (turn x i) ↔ P (turn y i) := by
    intro i
    apply h
    intro j hj
    unfold turn
    rw [e _ hj]
  unfold Closed
  simp only [h _ _ e,he]

theorem Local.fringe (h : Local l P) : Local l (Fringe l P) :=
  fun x y e => and_congr (h.closed x y e) (not_congr (h x y e))

theorem Local.extend_closed (h : Local l P) (r : List Q) (x : Word Q) :
    Closed (l++r) P x ↔ Closed l P x := by
  constructor
  · rintro (hp | ⟨i,_,hp⟩)
    · exact .inl hp
    · by_cases he : i ∈ l
      · exact .inr ⟨i,he,hp⟩
      · exact .inl ((h.skip he x).mp hp)
  · rintro (hp | ⟨i,hi,hp⟩)
    · exact .inl hp
    · exact .inr ⟨i,List.mem_append.mpr (.inl hi),hp⟩

theorem closed_parts (hn : (l++r).Nodup) (p : Local l P) (q : Local r R) (x : Word Q) :
    Closed (l++r) (fun y => P y ∧ R y) x ↔
      (P x ∧ Closed r R x) ∨ (Fringe l P x ∧ R x) := by
  have hl : ∀ i ∈ l, i ∉ r := fun i hi h => (List.nodup_append.mp hn).2.2 i hi i h rfl
  have hr : ∀ i ∈ r, i ∉ l := fun i hi h => (List.nodup_append.mp hn).2.2 i h i hi rfl
  constructor
  · rintro (⟨hp,hq⟩ | ⟨i,hi,hp,hq⟩)
    · exact .inl ⟨hp,.inl hq⟩
    · rcases List.mem_append.mp hi with h | h
      · have hm := (q.skip (hl i h) x).mp hq
        by_cases he : P x
        · exact .inl ⟨he,.inl hm⟩
        · exact .inr ⟨⟨.inr ⟨i,h,hp⟩,he⟩,hm⟩
      · exact .inl ⟨(p.skip (hr i h) x).mp hp,.inr ⟨i,h,hq⟩⟩
  · rintro (⟨hp,hq | ⟨i,h,hq⟩⟩ | ⟨⟨hp | ⟨i,h,hp⟩,_⟩,hq⟩)
    · exact .inl ⟨hp,hq⟩
    · exact .inr ⟨i,List.mem_append.mpr (.inr h),(p.skip (hr i h) x).mpr hp,hq⟩
    · exact .inl ⟨hp,hq⟩
    · exact .inr ⟨i,List.mem_append.mpr (.inl h),hp,(q.skip (hl i h) x).mpr hq⟩

theorem closed_product (hn : (l++r).Nodup) (p : Local l P) (q : Local r R) :
    size (l++r) (Closed (l++r) (fun x => P x ∧ R x)) =
      size l P * size r (Closed r R) + size l (Fringe l P) * size r R := by
  rw [← independent hn p q.closed,← independent hn p.fringe q]
  exact count_parts _ (closed_parts hn p q) (fun _ h n => n.1.2 h.1)

theorem closed_size (l : List Q) (P : Support Q) :
    size l (Closed l P) = size l P + size l (Fringe l P) := by
  apply count_parts
  · intro x
    by_cases h : P x
    · exact iff_of_true (.inl h) (.inl h)
    · simp [Fringe,h]
  · exact fun _ h n => n.2 h

end ProbeFork.Robust
