import MaskDesign

/-!
Exact coverage and an all-orders lower bound from arbitrary prefix masks.
A covering first mask rules out every one-error certificate in B. A
small neighborhood of the second mask gives many successes in A.
-/

namespace ProbeFork.Robust.Mask

variable {Q : Type} [DecidableEq Q] {rs : List Q} {f j : Q} {M : Masks Q}
  {t a b n : Nat}

def Witness (rs : List Q) (M : Masks Q) (f j : Q) (n a b : Nat) : Prop :=
  let S := arm rs M f j false
  let T := arm rs M f j true
  let xs := f::j::rs
  (∃ rows, rows.length = n ∧ Aligned xs rs.length j S T rows) ∧
  Exact xs S (rs.length+1) a ∧ Exact xs T (rs.length+1) b

def NoRecord (rs : List Q) (M : Masks Q) (f j : Q) : Prop :=
  ∀ tree, Fits (f::j::rs) (rs.length+1) tree → ∀ z x, ¬ Issued (arm rs M f j true) tree z x

theorem witness (c : Coordinates (f::j::rs)) (hl : 1 ≤ rs.length)
    (same : number rs (M false) = number rs (M true))
    (overlap : ∃ x ∈ cube rs, M false x = true ∧ M true x = true) :
    Witness rs M f j (2^rs.length + 2 * number rs (M false))
      (number rs (clear rs M false)) (number rs (clear rs M true)) := by
  have s := single c M false
  have eq := (twin_number c M false).trans (same.trans (twin_number c M true).symm)
  have pair := s.aligned c (flag_info c).1 eq (k := rs.length) rfl (tie c M false overlap)
  have len : 3 ≤ (f::j::rs).length := by simp only [List.length_cons]; omega
  have num := s.rows c len (q := rs.length+1) rfl eq
  rw [pair.left.size_eq c,twin_number c] at num
  have val : ∀ p, Exact (f::j::rs) (arm rs M f j p) (rs.length+1)
      (number rs (clear rs M p)) := by
    intro p
    rw [← good_number c M p]
    exact (single c M p).face.exact c len rfl
  exact ⟨⟨_,num,pair⟩,val false,val true⟩

theorem no_record (c : Coordinates (f::j::rs)) (hl : 1 ≤ rs.length)
    (cover : ∀ x ∈ cube rs, near rs (M false) x = true) : NoRecord rs M f j := by
  intro t ht z x
  have len : 3 ≤ (f::j::rs).length := by simp only [List.length_cons]; omega
  exact (single c M true).face.no_record (dominance c M true cover)
    c len ht (Nat.lt_succ_self _) z x

theorem cover_zero (cover : ∀ x ∈ cube rs, near rs (M false) x = true) :
    number rs (clear rs M true) = 0 := by
  have he : (cube rs).filter (clear rs M true) = [] := by
    apply List.filter_eq_nil_iff.mpr
    intro x hx
    simp [clear,cover x hx]
  rw [number,he]
  rfl

/-- Inclusion-exclusion keeps track of the exact intersection between
    the selected parity class and the opposite class's neighborhood. -/
theorem inclusion (rs : List Q) (M : Masks Q) (p : Bool) :
    number rs (clear rs M p) + number rs (M p) + number rs (near rs (M (!p))) =
      2^rs.length + number rs (fun x => M p x && near rs (M (!p)) x) := by
  rw [← cube_length rs]
  unfold number
  induction cube rs with
  | nil => rfl
  | cons x xs ih =>
    rw [List.filter_cons,List.filter_cons,List.filter_cons,List.filter_cons,List.length_cons]
    cases hm : M p x <;> cases hn : near rs (M (!p)) x <;>
      simp only [clear,hm,hn,Bool.not_true,Bool.not_false,Bool.false_and,
        Bool.true_and,Bool.false_eq_true,ite_false,ite_true,List.length_cons] <;> omega

theorem lower (c : Coordinates (f::j::rs)) (hl : 1 ≤ rs.length)
    (left : number rs (M false) = t) (right : number rs (M true) = t)
    (overlap : ∃ x ∈ cube rs, M false x = true ∧ M true x = true)
    (cover : ∀ x ∈ cube rs, near rs (M false) x = true)
    (bound : number rs (near rs (M true)) ≤ n) :
    ∃ a, Witness rs M f j (2^rs.length + 2*t) a 0 ∧ NoRecord rs M f j ∧
      2^rs.length ≤ a+t+n := by
  have w := witness c hl (left.trans right.symm) overlap
  rw [left,cover_zero cover] at w
  refine ⟨_,w,no_record c hl cover,?_⟩
  have h := inclusion rs M false
  rw [left,Bool.not_false] at h
  omega

/-- The exact success formula if the neighborhood meets each color
    in the same proportion. For d label bits the multiplier is 2^d. -/
theorem proportional (rs : List Q) (M : Masks Q) (m : Nat)
    (density : m * number rs (M false) = 2^rs.length)
    (uniform : m * number rs (fun x => M false x && near rs (M true) x) =
      number rs (near rs (M true))) :
    m * number rs (clear rs M false) =
      (m-1) * (2^rs.length - number rs (near rs (M true))) := by
  have pos : 0 < m := by
    have he : 0 < 2^rs.length := Nat.pow_pos (by decide)
    by_cases h : m = 0
    · rw [h,Nat.zero_mul] at density
      omega
    · omega
  have h := congrArg (m * ·) (inclusion rs M false)
  simp only [Bool.not_false,Nat.mul_add,density,uniform] at h
  rw [Nat.mul_sub,Nat.sub_mul,Nat.sub_mul,Nat.one_mul,Nat.one_mul]
  have h1 : 2^rs.length ≤ m * 2^rs.length := by
    simpa using Nat.mul_le_mul_right (2^rs.length) pos
  have h2 : number rs (near rs (M true)) ≤ m * number rs (near rs (M true)) := by
    simpa using Nat.mul_le_mul_right (number rs (near rs (M true))) pos
  omega

end ProbeFork.Robust.Mask
