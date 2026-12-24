import OneFlag

/-!
The eligible set is exact, including for errors at a uniformly chosen
coordinate. Domination implies absence of any certifiable record, not
only absence of clean successes.
-/

namespace ProbeFork.Robust

variable {Q : Type} [DecidableEq Q] {xs : List Q} {S T : Support Q} {t : Tree Q}
  {f i j : Q} {b : Bool} {x z : Word Q} {k : Nat}

theorem turned_halo (x : Word Q) (i j : Q) : Halo i (turn x j) x :=
  ⟨j,fun _ _ h => turn_else _ h⟩

theorem Face.necessary (a : Face S f b) (c : Coordinates xs) (hl : 3 ≤ xs.length)
    (ht : Fits xs k t) (hk : k < xs.length) (p : Issued S t z x) :
    Good S f b x := by
  obtain ⟨i,hi⟩ := omitted c ht hk z
  obtain ⟨w,hw⟩ := p.extend hi
  exact a.project_good c hl hw

theorem Face.error_location (a : Face S f b) (c : Coordinates xs) (hl : 3 ≤ xs.length)
    (ht : Fits xs k t) (hk : k < xs.length) (p : Issued S t (turn x i) x) : i = f := by
  obtain ⟨j,hj⟩ := omitted c ht hk (turn x i)
  exact (a.flip_good c hl (p.project hj (turned_halo _ _ _))).2

theorem Coordinates.regular_trace (c : Coordinates xs) (z : Word Q) (f i : Q) :
    i ∈ trace z (batchTree (xs.erase f)) ↔ i ≠ f := by
  rw [trace_batch,c.unique.mem_erase_iff,and_iff_left (c.all _)]

theorem Face.batch (a : Face S f b) (c : Coordinates xs) :
    Reaches S (Good S f b) (batchTree (xs.erase f)) := by
  intro x hx
  have p := a.eligible hx
  exact ⟨p.issued (c.regular_trace _ _),f,
    (p.move (agrees_turn x f).symm).issued (c.regular_trace _ _)⟩

theorem Face.exact (a : Face S f b) (c : Coordinates xs) (hl : 3 ≤ xs.length)
    (hk : xs.length = k+1) : Exact xs S k (size xs (Good S f b)) := by
  apply exact_of_witness c
  · intro t ht
    have hb : k < xs.length := by omega
    refine ⟨fun _ h => a.necessary c hl ht hb h,fun _ _ h => a.necessary c hl ht hb h,?_⟩
    intro x i j hi hj
    exact (a.error_location c hl ht hb hi).trans (a.error_location c hl ht hb hj).symm
  · have hw : (xs.erase f).length ≤ k := by
      rw [List.length_erase_of_mem (c.all f)]
      omega
    exact ⟨_,fits_batchTree List.erase_sublist hw,a.batch c⟩

/-- Each active word has a regular neighbor in the opposite flag face. -/
def Dominates (S : Support Q) (f : Q) (b : Bool) : Prop :=
  ∀ x, Active S f b x → ∃ i, i ≠ f ∧ S (turn (turn x f) i)

theorem Dominates.none (d : Dominates S f b) (x : Word Q) : ¬ Good S f b x := by
  intro h
  obtain ⟨i,hi,hs⟩ := d x h.1
  exact h.2.2 i hi hs

theorem Face.no_record (a : Face S f b) (d : Dominates S f b)
    (c : Coordinates xs) (hl : 3 ≤ xs.length) (ht : Fits xs k t) (hk : k < xs.length)
    (z x : Word Q) : ¬ Issued S t z x :=
  fun p => d.none x (a.necessary c hl ht hk p)

/-- If the other face is dominated, even this arm cannot use the flag
    in any successful record. -/
theorem Single.no_flag (s : Single S T f b) (d : Dominates T f b)
    (c : Coordinates xs) (hl : 3 ≤ xs.length) (ht : Fits xs k t) (hk : k < xs.length)
    (p : Issued S t z x) : f ∉ trace z t := by
  intro hf
  obtain ⟨i,hi⟩ := omitted c ht hk z
  have hn : i ≠ f := fun e => hi (e ▸ hf)
  obtain ⟨w,hw⟩ := p.extend hi
  have wrong := s.face.flag_wrong c hl hn hw
  have he : turn w f f = b := (turn_at _ _).trans (opposite_bit wrong)
  obtain ⟨u,hu,ha⟩ := s.symm.face.completion he hn
  obtain ⟨j,hj,hy⟩ := d u hu
  have hs := (s.common _ (hu.not_neighbor hj)).mp hy
  have hm : Agrees i w (turn u f) := by
    intro l lo
    have hh := ha l lo
    by_cases he : l = f
    · subst l; rw [turn_at] at hh; rw [turn_at,← hh,Bool.not_not]
    · rw [turn_else _ he] at hh
      rw [turn_else _ he,hh]
  have eq := hw.eq hs (hm.neighbor j)
  exact hu.not_neighbor hj ((congrFun eq f).trans (s.face.project_good c hl hw).1.1)

end ProbeFork.Robust
