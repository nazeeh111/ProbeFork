import RowsReach

/-!
A controller following an A tree on B may reverse chosen branches for
planning. Actual B outcomes always determine which rows can be certified.
-/

namespace ProbeFork.NamedBound

open Tree Rows

variable {Q R : Type} {T U : Table Q R} {rs : List R} {x : R}

def tests (T : Table Q R) (x : R) : Tree Q → List Q
  | stop => []
  | ask q l r => q :: if T q x then tests T x r else tests T x l

/-- A successful row is exactly one isolated by the tests on its own path. -/
theorem hit_tests (T : Table Q R) (nd : rs.Nodup) (hx : x ∈ rs) (t : Tree Q) :
    hit T rs x t = true ↔ Isolates T rs (tests T x t) x := by
  induction t generalizing rs with
  | stop => rw [hit, tests, beq_iff_eq, single_empty nd hx]
  | ask q l r il ir =>
    have hl := il (List.filter_sublist.nodup nd) (own T q hx)
    have hr := ir (List.filter_sublist.nodup nd) (own T q hx)
    rw [hit, tests, isolate_after]
    split <;> assumption

def replay (f : Q → Bool) : Tree Q → Tree Q
  | stop => stop
  | ask q l r =>
    if f q then ask q (replay f r) (replay f l)
    else ask q (replay f l) (replay f r)

/-- A correction that explains a particular row. -/
def Explains (T U : Table Q R) (menu : List Q) (x : R) (f : Q → Bool) : Prop :=
  ∀ q ∈ menu, f q = color T U q x

theorem Explains.symm {menu : List Q} {f : Q → Bool} (h : Explains T U menu x f) :
    Explains U T menu x f :=
  fun q hq => (h q hq).trans (color_symm T U q x)

variable [DecidableEq Q] {menu : List Q} {f : Q → Bool} {b : Nat} {t : Tree Q}

/-- Neither budget nor query availability depends on answers. -/
theorem fits_replay (f : Q → Bool) (ht : Fits menu b t) : Fits menu b (replay f t) := by
  induction ht with
  | stop => exact .stop
  | ask hq _ _ il ir =>
    rw [replay]
    split
    · exact .ask hq ir il
    · exact .ask hq il ir

theorem tests_subset (T : Table Q R) (x : R) (ht : Fits menu b t) :
    tests T x t ⊆ menu := by
  induction ht with
  | stop => exact List.nil_subset _
  | ask hq _ _ il ir =>
    intro a ha
    rw [tests, List.mem_cons] at ha
    rcases ha with rfl | h
    · exact hq
    split at h
    · exact List.mem_of_mem_erase (ir h)
    · exact List.mem_of_mem_erase (il h)

/-- A covered row follows the same sequence of measurements in both trees. -/
theorem replay_path (ht : Fits menu b t) (h : Explains T U menu x f) :
    tests U x (replay f t) = tests T x t := by
  induction ht with
  | stop => rfl
  | @ask menu b q l r hq _ _ il ir =>
    have sub : Explains T U (menu.erase q) x f :=
      fun a ha => h a (List.mem_of_mem_erase ha)
    rw [tests, replay, h q hq, color]
    cases a : T q x <;> cases c : U q x <;> simp [tests, c, il sub, ir sub]

/-- Named agreements are indexed by menu order. Querying out of order
does not change the isolation predicate. -/
theorem subset_transfer (hn : Named T U rs menu) (hx : x ∈ rs)
    {qs : List Q} (sub : qs ⊆ menu) (h : Isolates T rs qs x) :
    Isolates U rs qs x := by
  let ordered := menu.filter (fun q => decide (q ∈ qs))
  have included : qs ⊆ ordered := fun q hq => List.mem_filter.mpr ⟨sub hq, decide_eq_true hq⟩
  have only : ordered ⊆ qs := fun q hq => of_decide_eq_true (List.mem_filter.mp hq).2
  have same := hn ordered List.filter_sublist x hx
  exact isolate_subset (same.mp (isolate_subset h included)) only

/-- Simulate one tree using only real measurements on the second menu. -/
theorem transferable (hn : Named T U rs menu) (nd : rs.Nodup)
    (hx : x ∈ rs) (ht : Fits menu b t) (h : Explains T U menu x f)
    (success : hit T rs x t = true) : hit U rs x (replay f t) = true := by
  rw [hit_tests U nd hx, replay_path ht h]
  exact subset_transfer hn hx (tests_subset T x ht) ((hit_tests T nd hx t).mp success)

end ProbeFork.NamedBound
