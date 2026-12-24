import TaggedOptima

/-!
Matching and strict refinement for arbitrary target size and order.
Here m = r-2, d = k-2. The required number of tag bits is the least
w for which m < 2^w, as shown by width_spec.
-/

namespace ProbeFork.Tagged

variable {Q R : Type} {T U : Table Q R} {rows : List R} {qs : List Q} {s : Q}
  {k n w : Nat}

/-- The hypotheses of the comparison, independent of its objective. -/
structure Design (T U : Table Q R) (rows : List R) (qs : List Q) (s : Q)
    (k n w : Nat) : Prop where
  probes : (s :: qs).Nodup
  size : (s :: qs).length = w
  count : rows.length = n
  shared : Shared T U qs
  collision : 2 ∈ law T rows qs
  leftDistinct : profile T rows (s :: qs) = List.replicate rows.length 1
  rightDistinct : profile U rows (s :: qs) = List.replicate rows.length 1
  matched : Matched T U rows (s :: qs) k

def Valid (p : Pair) (k n w : Nat) : Prop :=
  Design p.left p.right p.rows p.old p.special k n w

variable [DecidableEq Q]

private theorem singleton_copy (hs : s ∉ qs)
    (h : profile T rows (s :: qs) = List.replicate rows.length 1) :
    profile (lift T s) (expand rows) (some s :: more qs) =
      List.replicate (expand rows).length 1 := by
  have hp := (both_perm T rows hs).filter (· != 0)
  unfold profile at *
  rw [List.filter_append, h, List.replicate_append_replicate] at hp
  rw [expand_length, Nat.two_mul]
  exact List.perm_replicate.mp hp

theorem Design.step (h : Design T U rows qs s k n w) :
    Design (lift T s) (lift U s) (expand rows) (more qs) (some s)
      (k+1) (2*n) (w+1) := by
  obtain ⟨hs,hn⟩ := List.nodup_cons.mp h.probes
  have hd : (qs.map some).Nodup := map_distinct _ hn (fun _ _ _ _ e => Option.some.inj e)
  refine ⟨?_,?_,by rw [expand_length,h.count], h.shared.more s, ?_,
    singleton_copy hs h.leftDistinct, singleton_copy hs h.rightDistinct,
    h.matched.step h.shared hs⟩
  · simp [more, hs, hd]
  · rw [← h.size]
    simp [more]
  · have hw : law (lift T s) (expand rows) (more qs) =
        law T rows qs ++ law T rows qs := law_one T rows hs false
    rw [hw]
    exact List.mem_append.mpr (.inl h.collision)

theorem Valid.iterate {p : Pair} (h : Valid p k n w) (d : Nat) :
    Valid (p.stage d) (k+d) (2^d*n) (w+d) := by
  induction d with
  | zero => simpa only [Pair.stage, Nat.add_zero, Nat.pow_zero, Nat.one_mul] using h
  | succ d ih =>
    letI := (p.stage d).eqQuery
    rw [Nat.pow_succ, Nat.mul_comm (2^d) 2, Nat.mul_assoc]
    exact Design.step ih

theorem valid (m d : Nat) :
    Valid ((family m).stage d) (d+2) (2^(d+3)*(m+2)) (d+5+width m) := by
  have h : Valid (family m) 2 (8*(m+2)) (5 + width m) :=
    ⟨unique m,test_count m,count m,shared m,collision m,
      singletons m true,singletons m false,matched m⟩
  rw [Nat.add_comm d 2, show d+5+width m = 5+width m+d by omega,
    Nat.pow_add, Nat.mul_assoc]
  exact h.iterate d

end ProbeFork.Tagged
