import SingleBound
import TwoPlans

/-!
Normal form without Fourier coefficients. A labeled count fixing every
coordinate but two is a sum over a square. Its vanishing signed difference
forces an alternating edge at one vertex to alternate throughout the cube.
-/

namespace ProbeFork.Robust

variable {Q : Type} [DecidableEq Q] {xs : List Q} {S T : Support Q}
  {f g i j : Q} {a x y : Word Q}

open scoped Classical

noncomputable def indicator (S : Support Q) (x : Word Q) : Nat := if S x then 1 else 0

noncomputable def delta (S T : Support Q) (x : Word Q) : Int :=
  ↑(indicator S x) - ↑(indicator T x)

noncomputable def edgeCount (S : Support Q) (x : Word Q) (i : Q) :=
  indicator S x + indicator S (turn x i)

noncomputable def squareCount (S : Support Q) (x : Word Q) (i j : Q) :=
  edgeCount S x i + edgeCount S (turn x j) i

def SameSquares (S T : Support Q) : Prop :=
  ∀ x i j, i ≠ j → squareCount S x i j = squareCount T x i j

def SameOld (S T : Support Q) (j : Q) : Prop :=
  ∀ x, edgeCount S x j = edgeCount T x j

def Tie (S : Support Q) (j : Q) := ∃ x, S x ∧ S (turn x j)

/-- Exactly the parts of the noiseless matching assumptions used below.
    The old projection fixes all but the changed bit j. The doubleton
    counts pick out the zero end of each edge with two supported words. -/
structure Marginals (xs : List Q) (S T : Support Q) (j : Q) : Prop where
  squares : SameSquares S T
  old : SameOld S T j
  tie : Tie S j
  doubles : ∀ f, twins xs S f false = twins xs T f false

theorem Marginals.twins_eq (m : Marginals xs S T j) (c : Coordinates xs) (f : Q) (b : Bool) :
    twins xs S f b = twins xs T f b := by
  cases b with
  | false => exact m.doubles f
  | true =>
    rw [twin_orientation c S f true,twin_orientation c T f true]
    exact m.doubles f

omit [DecidableEq Q] in
theorem delta_range (S T : Support Q) (x : Word Q) : -1 ≤ delta S T x ∧ delta S T x ≤ 1 := by
  unfold delta indicator
  split <;> split <;> decide

omit [DecidableEq Q] in
theorem delta_zero : delta S T x = 0 ↔ (T x ↔ S x) := by
  by_cases hs : S x <;> by_cases ht : T x <;> simp [delta,indicator,hs,ht]

omit [DecidableEq Q] in
theorem delta_ne (h : delta S T x ≠ 0) : T x ↔ ¬S x := by
  by_cases hs : S x <;> by_cases ht : T x <;> simp [delta,indicator,hs,ht] at *

omit [DecidableEq Q] in
theorem delta_positive (h : delta S T x ≠ 0) : S x ↔ 0 < delta S T x := by
  by_cases hs : S x <;> by_cases ht : T x <;> simp [delta,indicator,hs,ht] at *

omit [DecidableEq Q] in
theorem delta_opposite (h : delta S T x ≠ 0) (e : delta S T y = -delta S T x) :
    S y ↔ ¬ S x := by
  rw [delta_positive (S := S) (T := T) (x := y) (by omega),delta_positive h]
  omega

theorem SameOld.edge (h : SameOld S T j) (x : Word Q) :
    delta S T (turn x j) = -delta S T x := by
  have hh := h x
  unfold edgeCount at hh
  unfold delta
  omega

theorem SameOld.anchor (h : SameOld S T j) (tie : Tie S j) : ∃ a, delta S T a = 0 := by
  obtain ⟨x,hx,hy⟩ := tie
  have he := h x
  refine ⟨x,?_⟩
  by_cases ht : T x
  · exact delta_zero.mpr ⟨fun _ => hx,fun _ => ht⟩
  · by_cases hu : T (turn x j) <;> simp [edgeCount,indicator,hx,hy,ht,hu] at he

theorem SameSquares.zero (h : SameSquares S T) (x : Word Q) (ne : i ≠ j) :
    delta S T x + delta S T (turn x i) +
    delta S T (turn x j) + delta S T (turn (turn x j) i) = 0 := by
  have he := h x i j ne
  unfold squareCount edgeCount at he
  unfold delta
  omega

/-- A property propagates between two words if it propagates along
    each direction where those words differ. -/
theorem walk {p : Word Q → Prop} (xs : List Q)
    (sub : ∀ i, a i ≠ x i → i ∈ xs) (ha : p a)
    (step : ∀ w i, a i ≠ x i → p w → p (turn w i)) : p x := by
  induction xs generalizing a with
  | nil =>
    have he : a = x := funext fun i => Classical.byContradiction
      (fun hn => List.not_mem_nil (sub i hn))
    exact he ▸ ha
  | cons i is ih =>
    by_cases hi : a i = x i
    · apply ih _ ha step
      intro j hj
      exact (List.mem_cons.mp (sub j hj)).resolve_left (fun h => hj (h ▸ hi))
    · have he : ∀ j, turn a i j ≠ x j → j ≠ i ∧ a j ≠ x j := by
        intro j hj
        by_cases h : j = i
        · subst j
          exact False.elim (hj ((turn_at a i).trans (opposite_bit hi)))
        · exact ⟨h,fun e => hj ((turn_else _ h).trans e)⟩
      apply ih _ (step _ _ hi ha)
      · exact fun w j hj => step w j (he j hj).2
      · intro j hj
        exact (List.mem_cons.mp (sub _ (he j hj).2)).resolve_left (he j hj).1

theorem SameSquares.alternate (h : SameSquares S T) (c : Coordinates xs)
    (ha : delta S T a = 0) (hi : delta S T (turn a i) = 0) (x : Word Q) :
    delta S T (turn x i) = -delta S T x := by
  apply walk (p := fun w => delta S T (turn w i) = -delta S T w) (a := a)
    xs (fun j _ => c.all j) (by simp [ha,hi])
  intro w j _ hw
  by_cases hn : i = j
  · subst j; rw [turn_twice,hw]; omega
  · have := h.zero w hn
    omega

theorem SameSquares.identical (h : SameSquares S T) (c : Coordinates xs)
    (ha : delta S T a = 0) (hs : ∀ i, delta S T (turn a i) = 0) : S = T := by
  funext x
  apply propext
  symm
  apply delta_zero.mp
  apply walk (p := fun w => delta S T w = 0) xs (fun i _ => c.all i) ha
  intro w i _ hw
  rw [h.alternate c ha (hs i),hw]
  rfl

/-- At a zero of the signed difference, nonzero neighbors in different
    directions have opposite signs. In particular there are at most two. -/
theorem SameSquares.opposites (h : SameSquares S T) (ha : delta S T a = 0)
    (hi : delta S T (turn a i) ≠ 0) (hj : delta S T (turn a j) ≠ 0) (hn : i ≠ j) :
    delta S T (turn a j) = -delta S T (turn a i) ∧ delta S T (turn (turn a i) j) = 0 := by
  have he := h.zero a (Ne.symm hn)
  have := delta_range S T (turn (turn a i) j)
  have := delta_range S T (turn a i)
  have := delta_range S T (turn a j)
  omega

theorem SameSquares.at_most_two (h : SameSquares S T) (ha : delta S T a = 0)
    (hf : delta S T (turn a f) ≠ 0) (hg : delta S T (turn a g) ≠ 0) (ne : f ≠ g)
    (hi : Regular f g i) : delta S T (turn a i) = 0 := by
  apply Classical.byContradiction
  intro hn
  have := h.opposites ha hf hg ne
  have := h.opposites ha hn hf hi.1
  have := h.opposites ha hn hg hi.2
  omega

end ProbeFork.Robust
