import RowsReach

/-!
An efficient certificate for the identities of the rows isolated by
each fixed design. The list is in answer order and must be compared as a
multiset, since only the row names are supplied.
-/

namespace ProbeFork.Rows

variable {Q R : Type} {T U : Table Q R} {rs : List R} {x : R}
  {menu qs : List Q}

def flags (T : Table Q R) (rs : List R) : List Q → List R
  | [] => if rs.length = 1 then rs else []
  | q :: qs => flags T (keep T rs q false) qs ++ flags T (keep T rs q true) qs

theorem flags_length (T : Table Q R) (rs : List R) (qs : List Q) :
    (flags T rs qs).length = batchScore T rs qs := by
  induction qs generalizing rs with
  | nil =>
    rw [flags,batchScore,law]
    by_cases h : rs.length = 1
    · simp [h]
    · simp [h]
  | cons q qs ih =>
    rw [flags,List.length_append,ih,ih,batchScore,batchScore,batchScore,law,List.count_append]

theorem flags_mem (nd : rs.Nodup) :
    x ∈ flags T rs qs ↔ x ∈ rs ∧ Isolates T rs qs x := by
  induction qs generalizing rs with
  | nil =>
    rw [flags]
    by_cases h : x ∈ rs
    · rw [single_empty nd h]
      split <;> simp_all
    · split <;> simp [h]
  | cons q qs ih =>
    have side (i : Bool) : (keep T rs q i).Nodup := List.filter_sublist.nodup nd
    rw [flags,List.mem_append,ih (side false),ih (side true),isolate_after]
    have origin (i : Bool) : x ∈ keep T rs q i ↔ x ∈ rs ∧ T q x = i := by simp [keep]
    rw [origin,origin]
    cases T q x <;> simp

theorem names_by_flags (nd : rs.Nodup)
    (h : ∀ qs ∈ subsets menu, (flags T rs qs).Perm (flags U rs qs)) :
    Named T U rs menu := by
  intro qs sub x hx
  have eq : x ∈ flags T rs qs ↔ x ∈ flags U rs qs :=
    (h qs (mem_subsets.mpr sub)).mem_iff
  simpa only [flags_mem nd,hx,true_and] using eq

theorem full_by_flags (nd : rs.Nodup) (h : (flags T rs menu).Perm rs) :
    Full T rs menu :=
  fun _ hx => ((flags_mem nd).mp (h.symm.subset hx)).2

end ProbeFork.Rows
