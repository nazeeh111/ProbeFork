import RowsFive

/-!
Two cases, possibly in different tables. Only the affordable fixed
certificates of the first are required to work for the second.
The tables can differ at arbitrarily many columns.
-/

namespace ProbeFork.Rows

variable {Q R S : Type} {T : Table Q R} {U : Table Q S} {rs : List R} {us : List S}
  {x : R} {y : S} {menu : List Q} {b : Nat} {q : Q}

def Covers (T : Table Q R) (U : Table Q S) (rs : List R) (us : List S)
    (menu : List Q) (b : Nat) (x : R) (y : S) : Prop :=
  ∀ qs, qs ⊆ menu → qs.length ≤ b → Isolates T rs qs x → Isolates U us qs y

theorem Covers.can {d : Nat} (h : Covers T U rs us menu b x y)
    (le : d ≤ b) (a : Affordable T rs menu d x) : Affordable U us menu d y := by
  obtain ⟨qs,sub,len,hi⟩ := a
  exact ⟨qs,sub,len,h qs sub (Nat.le_trans len le) hi⟩

theorem Named.covers {V : Table Q R} (hn : Named T V rs menu)
    (hx : x ∈ rs) (b : Nat) : Covers T V rs rs menu b x x := by
  classical
  intro qs sub _ hi
  let chosen := menu.filter (fun q => decide (q ∈ qs))
  have sub' : chosen.Sublist menu := List.filter_sublist
  have all : qs ⊆ chosen :=
    fun q hq => List.mem_filter.mpr ⟨sub hq,decide_eq_true hq⟩
  have some : chosen ⊆ qs := fun _ hq => of_decide_eq_true (List.mem_filter.mp hq).2
  exact isolate_subset ((hn chosen sub' x hx).mp (isolate_subset hi all)) some

variable [DecidableEq Q]

theorem Covers.after (h : Covers T U rs us menu (b+1) x y) (hq : q ∈ menu) :
    Covers T U (keep T rs q (T q x)) (keep U us q (U q y)) (menu.erase q) b x y := by
  intro qs sub len hi
  apply isolate_after.mp
  apply h (q :: qs) _ (Nat.succ_le_succ len) (isolate_after.mpr hi)
  intro r hr
  rcases List.mem_cons.mp hr with rfl | hr
  · exact hq
  · exact List.mem_of_mem_erase (sub hr)

def EqualCounts (T : Table Q R) (U : Table Q S) (rs : List R) (us : List S)
    (menu : List Q) (b : Nat) : Prop :=
  ∀ j ≤ b, SameCounts T U rs us menu j

theorem EqualCounts.symm (h : EqualCounts T U rs us menu b) :
    EqualCounts U T us rs menu b :=
  fun j hj p hp hl => (h j hj p hp hl).symm

theorem EqualCounts.after (h : EqualCounts T U rs us menu (b+1))
    (hq : q ∈ menu) (i : Bool) :
    EqualCounts T U (keep T rs q i) (keep U us q i) (menu.erase q) b :=
  fun _ hj => (h _ (Nat.succ_le_succ hj)).after hq i

theorem EqualCounts.size (h : EqualCounts T U rs us menu b) : rs.length = us.length :=
  h 0 (Nat.zero_le _) [] trivial rfl

theorem EqualCounts.value (h : EqualCounts T U rs us menu b) :
    bellman T rs menu b = bellman U us menu b := score_transport h

theorem cheap_side (ft : Resolves T rs menu) (nd : rs.Nodup) (hx : x ∈ rs)
    (size : rs.length ≤ 2) : Affordable T rs menu 1 x := by
  by_cases small : rs.length = 1
  · exact ⟨[],List.nil_subset _,Nat.zero_le _,(single_empty nd hx).mpr small⟩
  have pos := List.length_pos_of_mem hx
  obtain ⟨q,hq,he⟩ := peeling_small ft x (by omega)
  refine ⟨[q],?_,Nat.le_refl _,isolate_after.mpr ?_⟩
  · intro r hr
    rw [List.mem_singleton.mp hr]
    exact hq
  · exact (single_empty (List.filter_sublist.nodup nd) (own T q hx)).mpr he

/-- A divergent pair of cells must exceed at least one of these limits
before an inclusion can be feasible on one side yet costly on the other. -/
theorem diverged_free (ft : Resolves T rs menu) (fu : Resolves U us menu)
    (nd : rs.Nodup) (nu : us.Nodup) (hd : menu.Nodup)
    (hx : x ∈ rs) (hy : y ∈ us) (cover : Covers T U rs us menu b x y)
    (can : Affordable T rs menu b x)
    (small : rs.length + us.length ≤ 8 ∨ menu.length ≤ 3 ∨ b ≤ 1) :
    Free U us menu b y := by
  have a := cover.can (Nat.le_refl _) can
  by_cases low : b ≤ 1
  · exact one_free fu nu hy a low
  by_cases short : menu.length ≤ 3
  · exact three_free fu nu hd hy a short
  by_cases few : us.length ≤ 5
  · exact five_free fu nu hd hy a few
  have first := cover.can (d := 1) (by omega) (cheap_side ft nd hx (by omega))
  rcases first.one nu hy with eq | peel
  · exact singleton_free U hy eq _ _
  · exact peel_free fu hy peel (by omega)

end ProbeFork.Rows
