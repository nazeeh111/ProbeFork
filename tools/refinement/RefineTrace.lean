import DeadlineWitness
import RowsBound

/-!
Track two cells reached by a common labeled transcript. The ordinary
coordinates on which two surviving rows disagree are still available.
An interval between two survivors stays inside their cell when the
replacement answer agrees as well.
-/

namespace ProbeFork.Refinement

open Rows Deadline

variable {Q R : Type} {T U : Table Q R} {rs xs ys : List R}
  {old menu : List Q} {e q : Q} {x y : R}

/-- Global hypotheses needed for the changed singleton argument. -/
structure Geometry (T U : Table Q R) (rs : List R) (old : List Q) (e : Q) : Prop where
  shared : Shared T U old
  left : Full T rs (e :: old)
  right : Full U rs (e :: old)
  mixed : MixedCriterion T U rs old e

/-- A local invariant, initialized and propagated below. -/
structure Trace (T U : Table Q R) (rs : List R) (old : List Q) (e : Q)
    (xs ys : List R) (menu : List Q) : Prop where
  tests : menu ⊆ e :: old
  rows : xs ⊆ rs
  distinct : xs.Nodup
  available : ∀ x ∈ xs, ∀ y ∈ xs, ∀ q ∈ old, T q x ≠ T q y → q ∈ menu
  interval : ∀ x ∈ xs, ∀ y ∈ xs, ∀ z ∈ rs,
    T e z = T e x → Agree T (common T old x y) x z → z ∈ xs
  copy : ∀ x ∈ xs, ∀ y ∈ rs, Corresponds T U (e :: old) x y → y ∈ ys

theorem Trace.root (T U : Table Q R) (old : List Q) (e : Q) (nd : rs.Nodup) :
    Trace T U rs old e rs rs (e :: old) :=
  ⟨fun _ h => h, fun _ h => h, nd, fun _ _ _ _ _ h _ => List.mem_cons_of_mem _ h,
   fun _ _ _ _ _ h _ _ => h, fun _ _ _ h _ => h⟩

theorem Trace.after [DecidableEq Q] (h : Trace T U rs old e xs ys menu)
    (hq : q ∈ menu) (i : Bool) :
    Trace T U rs old e (keep T xs q i) (keep U ys q i) (menu.erase q) := by
  refine ⟨fun _ hr => h.tests (List.mem_of_mem_erase hr),
    fun _ hx => h.rows (List.mem_filter.mp hx).1, List.filter_sublist.nodup h.distinct,
    ?_, ?_, ?_⟩
  · intro x hx y hy r hr ne
    obtain ⟨ax,bx⟩ := List.mem_filter.mp hx
    obtain ⟨ay,by'⟩ := List.mem_filter.mp hy
    have other : r ≠ q := by
      intro eq
      subst r
      exact ne ((beq_iff_eq.mp bx).trans (beq_iff_eq.mp by').symm)
    exact (List.mem_erase_of_ne other).mpr (h.available x ax y ay r hr ne)
  · intro x hx y hy z hz bit agree
    obtain ⟨ax,bx⟩ := List.mem_filter.mp hx
    obtain ⟨ay,by'⟩ := List.mem_filter.mp hy
    refine List.mem_filter.mpr ⟨h.interval x ax y ay z hz bit agree, beq_iff_eq.mpr ?_⟩
    apply Eq.trans _ (beq_iff_eq.mp bx)
    rcases List.mem_cons.mp (h.tests hq) with rfl | ho
    · exact bit
    · exact (agree q (mem_common.mpr
        ⟨ho, (beq_iff_eq.mp bx).trans (beq_iff_eq.mp by').symm⟩)).symm
  · intro x hx y hy ha
    obtain ⟨ax,bx⟩ := List.mem_filter.mp hx
    exact List.mem_filter.mpr ⟨h.copy x ax y hy ha,
      beq_iff_eq.mpr ((ha q (h.tests hq)).symm.trans (beq_iff_eq.mp bx))⟩

/-- A surplus cannot consist solely of unchanged rows and doubletons.
Each of those would have a complete-word counterpart in the other cell. -/
theorem Trace.surplus (h : Trace T U rs old e xs ys menu) (g : Geometry T U rs old e)
    (more : ys.length < xs.length) :
    ∃ x ∈ xs, Isolates T rs old x ∧ color T U e x = true := by
  apply Classical.byContradiction
  intro no
  apply Nat.not_le_of_gt more
  apply matching_length (M := Corresponds T U (e :: old)) h.distinct
  · intro x hx
    have same (one : Isolates T rs old x) : T e x = U e x := by
      apply Classical.byContradiction
      intro diff
      apply no
      refine ⟨x,hx,one,?_⟩
      unfold color
      revert diff
      cases T e x <;> cases U e x <;> decide
    obtain ⟨y,hy,matchWord⟩ := transfer g.shared g.right (h.rows hx) same
    exact ⟨y,h.copy x hx y hy matchWord,matchWord⟩
  · intro x hx y hy z ax ay
    exact ax.unique g.left (h.rows hx) (h.rows hy) ay

/-- From an ordinary singleton x and any other survivor y, find a different
changed survivor agreeing with x on the ordinary bits shared with y.
For an unchanged y the mixed criterion supplies a changed doubleton.
Selecting the member matching x on e works even if e is already known. -/
theorem Trace.between (h : Trace T U rs old e xs ys menu) (g : Geometry T U rs old e)
    (hx : x ∈ xs) (one : Isolates T rs old x) (cx : color T U e x = true)
    (hy : y ∈ xs) (ne : y ≠ x) :
    ∃ z ∈ xs, z ≠ x ∧ color T U e z = true ∧ Agree T (common T old x y) x z := by
  by_cases cy : color T U e y = true
  · exact ⟨y,hy,ne,cy,agree_common _ _ _ _⟩
  have diff : color T U e x ≠ color T U e y := fun eq => cy (eq.symm.trans cx)
  obtain ⟨z,hz,az,cz,w,hw,wz,zw⟩ :=
    g.mixed _ (common_sub _ _ _ _) x (h.rows hx) y (h.rows hy)
      (agree_common _ _ _ _) diff
  have nz : z ≠ x := by
    intro eq
    subst z
    exact one.not_doubled ⟨w,hw,wz,zw⟩
  by_cases bit : T e z = T e x
  · exact ⟨z,h.interval x hx y hy z hz bit az,nz,cz.trans cx,az⟩
  have opposite := g.left.split hz hw wz zw
  have other : T e w = T e x := by
    revert bit opposite
    cases T e z <;> cases T e x <;> cases T e w <;> decide
  have aw := az.trans (zw.mono (common_sub _ _ _ _).subset)
  have nw : w ≠ x := by
    intro eq
    subst w
    exact one.not_doubled ⟨z,hz,nz,zw.symm⟩
  have same := equal_color g.shared g.left g.right hz hw zw
  exact ⟨w,h.interval x hx y hy w hw other aw,nw,same.symm.trans (cz.trans cx),aw⟩

end ProbeFork.Refinement
