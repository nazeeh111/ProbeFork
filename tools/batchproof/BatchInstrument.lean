import BatchParity

/-!
A concrete instrument with n primary tests and two auxiliary tests for the
label. All modes share the observation map. The support selects which
response words occur. A split keeps both labels and replaces one primary
test by two parity shares.
-/

namespace ProbeFork.Batch.Scalar
open Bits

def tag (i j : Bool) : Bits 2 := cons i (cons j nil)

structure Instrument (n : Nat) where
  Query : Type
  Row : Type
  equality : DecidableEq Query
  T : Table Query Row
  rows : Nat → List Row
  tests : Schedule Query n
  source : Bool → Query
  lo : Query
  hi : Query

variable {n : Nat}

namespace Instrument

def menu (w : Instrument n) := axes w.tests ++ [w.lo,w.hi]

theorem width (w : Instrument n) : w.menu.length = n + 2 := by
  simp [menu,axes_length]

def count (w : Instrument n) (m : Nat) : Counts n := histogram w.T (w.rows m) w.tests

def optimum (w : Instrument n) (m : Nat) :=
  letI := w.equality
  bellman w.T (w.rows m) w.menu n

/-- Joint count after revealing both auxiliary tests. -/
def cell (w : Instrument n) (m : Nat) : Bits 2 → Counts n
  | cons i (cons j nil) =>
    histogram w.T (keep w.T (keep w.T (w.rows m) w.lo i) w.hi j) w.tests

def panel (w : Instrument n) (m : Nat) : Panel 2 n :=
  fun l x => decide (w.cell m l x = 1)

/-- The source of each split belongs to the specified group. -/
def grouped (w : Instrument n) (s : Bits n) :=
  letI := w.equality
  ∀ a, group (w.source a) w.tests s = some a

def split (w : Instrument n) (a : Bool) : Instrument (n+1) :=
  letI := w.equality
  ⟨Option w.Query, w.Row × Bool, inferInstance, lift w.T (w.source a),
    fun m => expand (w.rows m), .buy none (promote w.tests),
    fun b => some (w.source b), some w.lo, some w.hi⟩

theorem menu_split (w : Instrument n) (a : Bool) :
    (w.split a).menu = more w.menu := by
  simp [menu,split,axes,axes_promote,more]
  rfl

theorem grouped_split {w : Instrument n} {s : Bits n} (g : w.grouped s) (a : Bool) :
    (w.split a).grouped (cons a s) := by
  letI := w.equality
  intro b
  exact group_promote (g b)

theorem optimum_split {w : Instrument n} {s : Bits n} (nd : w.menu.Nodup)
    (g : w.grouped s) (a : Bool) (m : Nat) :
    (w.split a).optimum m = 2 * w.optimum m := by
  letI := w.equality
  have h : w.source a ∈ w.menu :=
    List.mem_append.mpr (.inl (group_mem (g a)))
  unfold optimum
  rw [menu_split]
  exact split_value w.T (w.rows m) n nd h

def previous (w : Instrument n) (a z : Bool) (x : Bits n) :=
  letI := w.equality
  collapse (w.source a) z w.tests x

theorem count_split (w : Instrument n) (a : Bool) (m : Nat) (z : Bool) (x : Bits n) :
    (w.split a).count m (cons z x) = w.count m (w.previous a z x) := by
  letI := w.equality
  exact split_histogram w.T (w.rows m) (w.source a) w.tests z x

theorem cell_split {w : Instrument n} {s : Bits n} (nd : w.menu.Nodup)
    (g : w.grouped s) (a : Bool) (m : Nat) (l : Bits 2) (z : Bool) (x : Bits n) :
    (w.split a).cell m l (cons z x) = w.cell m l (w.previous a z x) := by
  letI := w.equality
  have d := (List.nodup_append.mp nd).2.2 (w.source a) (group_mem (g a))
  have h0 : w.lo ≠ w.source a := Ne.symm (d _ (by simp))
  have h1 : w.hi ≠ w.source a := Ne.symm (d _ (by simp))
  cases l with
  | cons i l =>
    cases l with
    | cons j l =>
      cases l
      simp only [cell,split]
      rw [keep_old w.T _ h0,keep_old w.T _ h1]
      exact split_histogram _ _ _ _ _ _

theorem previous_phase {w : Instrument n} {s : Bits n} (nd : w.menu.Nodup)
    (g : w.grouped s) (a z : Bool) (x : Bits n) :
    Batch.phase (w.previous a z x) = Batch.phase (cons z x) := by
  letI := w.equality
  exact collapse_phase (List.nodup_append.mp nd).1 (g a) z x

theorem previous_win {w : Instrument n} {s : Bits n} (nd : w.menu.Nodup)
    (g : w.grouped s) (a z : Bool) (x : Bits n) (p : Setting) :
    win (four s p) (w.previous a z x) = win (four (cons a s) p) (cons z x) := by
  letI := w.equality
  have ds := (List.nodup_append.mp nd).1
  simp only [win,four_targets,previous,collapse_char ds (g a),
    collapse_char ds (group_flip (g a)),flip]

/-- Count unlabelled names by partitioning them by both label bits. -/
theorem counts_sum (w : Instrument n) (m : Nat) (x : Bits n) :
    w.count m x = (w.cell m (tag false false) x + w.cell m (tag false true) x) +
      (w.cell m (tag true false) x + w.cell m (tag true true) x) := by
  unfold count
  rw [histogram_split w.T _ _ w.lo, histogram_split w.T _ _ w.hi,
    histogram_split w.T (keep w.T (w.rows m) w.lo true) _ w.hi]
  rfl

end Instrument
end ProbeFork.Batch.Scalar
