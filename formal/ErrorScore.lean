import ErrorTree

/-!
Separate the clean observations and the equally weighted single-flip
observations. Achieving both upper bounds with one tree is stronger than
optimality for a specified error rate.
-/

namespace ProbeFork.Robust

variable {Q : Type} [DecidableEq Q] {xs : List Q} {S E : Support Q} {t : Tree Q}
  {k n : Nat}

/-- At most one flip position can succeed for each eligible true word. -/
structure Ceiling (S E : Support Q) (t : Tree Q) : Prop where
  clean : ∀ x, Issued S t x x → E x
  flipped : ∀ x i, Issued S t (turn x i) x → E x
  unique : ∀ x i j, Issued S t (turn x i) x → Issued S t (turn x j) x → i = j

def Reaches (S E : Support Q) (t : Tree Q) : Prop :=
  ∀ x, E x → Issued S t x x ∧ ∃ i, Issued S t (turn x i) x

noncomputable def clean (xs : List Q) (S : Support Q) (t : Tree Q) :=
  size xs (fun x => Issued S t x x)

noncomputable def faults (xs : List Q) (S : Support Q) (t : Tree Q) :=
  ((cube xs).map fun x => countWhere xs (fun i => Issued S t (turn x i) x)).sum

def Exact (xs : List Q) (S : Support Q) (k n : Nat) : Prop :=
  (∀ t, Fits xs k t → clean xs S t ≤ n ∧ faults xs S t ≤ n) ∧
  (∃ t, Fits xs k t ∧ clean xs S t = n ∧ faults xs S t = n)

open scoped Classical

private theorem bounds (h : Ceiling S E t) (c : Coordinates xs) :
    clean xs S t ≤ size xs E ∧ faults xs S t ≤ size xs E := by
  refine ⟨count_le _ h.clean,?_⟩
  unfold faults size
  induction cube xs with
  | nil => exact Nat.le_refl _
  | cons x l ih =>
    rw [List.map_cons,List.sum_cons,count_cons]
    apply Nat.add_le_add _ ih
    by_cases he : E x
    · rw [ite_eq_left he]
      exact count_single c.unique (h.unique x)
    · rw [ite_eq_right he]
      exact Nat.le_of_eq (count_empty _ fun i hi => he (h.flipped x i hi))

private theorem attained (h : Ceiling S E t) (c : Coordinates xs) (r : Reaches S E t) :
    clean xs S t = size xs E ∧ faults xs S t = size xs E := by
  refine ⟨count_congr _ (fun x => ⟨h.clean x,fun hx => (r x hx).1⟩),?_⟩
  unfold faults size
  induction cube xs with
  | nil => rfl
  | cons x l ih =>
    rw [List.map_cons,List.sum_cons,count_cons,ih]
    apply congrArg (· + _)
    by_cases he : E x
    · rw [ite_eq_left he]
      obtain ⟨i,hi⟩ := (r x he).2
      exact count_exact_one c.unique (c.all i)
        (fun j => ⟨fun hj => h.unique x j i hj hi,fun e => e ▸ hi⟩)
    · rw [ite_eq_right he]
      exact count_empty _ fun i hi => he (h.flipped x i hi)

theorem exact_of_witness (c : Coordinates xs)
    (h : ∀ t, Fits xs k t → Ceiling S E t) (w : ∃ t, Fits xs k t ∧ Reaches S E t) :
    Exact xs S k (size xs E) := by
  obtain ⟨t,ht,hr⟩ := w
  exact ⟨fun u hu => bounds (h u hu) c, t,ht,attained (h t ht) c hr⟩

/-- p is the weight of a clean observation. r is the weight of each
    of the individual possible error locations. -/
noncomputable def weighted (xs : List Q) (S : Support Q) (p r : Nat) (t : Tree Q) :=
  p * clean xs S t + r * faults xs S t

def Maximum (xs : List Q) (k : Nat) (value : Tree Q → Nat) (n : Nat) : Prop :=
  (∀ t, Fits xs k t → value t ≤ n) ∧ ∃ t, Fits xs k t ∧ value t = n

theorem Maximum.unique {v : Tree Q → Nat} {m : Nat} (h : Maximum xs k v n)
    (g : Maximum xs k v m) : n = m := by
  obtain ⟨t,ht,et⟩ := h.2
  obtain ⟨u,hu,eu⟩ := g.2
  exact Nat.le_antisymm (et ▸ g.1 t ht) (eu ▸ h.1 u hu)

theorem Exact.clean_max (h : Exact xs S k n) : Maximum xs k (clean xs S) n := by
  obtain ⟨t,ht,et,_⟩ := h.2
  exact ⟨fun u hu => (h.1 u hu).1,t,ht,et⟩

theorem Exact.weights (h : Exact xs S k n) (p r : Nat) :
    Maximum xs k (weighted xs S p r) ((p+r)*n) := by
  rw [Nat.add_mul]
  obtain ⟨t,ht,et,ft⟩ := h.2
  refine ⟨?_,t,ht,by rw [weighted,et,ft]⟩
  intro u hu
  obtain ⟨a,b⟩ := h.1 u hu
  exact Nat.add_le_add (Nat.mul_le_mul_left p a) (Nat.mul_le_mul_left r b)

end ProbeFork.Robust
