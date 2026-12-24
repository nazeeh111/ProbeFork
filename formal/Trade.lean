import Products

/-!
An arithmetic lemma for the k+1 bit projections. Pair the outcomes differing
in the final bit. All pairs have the same absolute count change d. Inside
each pair orient the coordinate that gains d in arm A first. The counts
then have the form (u+d,v) versus (u,v+d).

Matching second moments forces the two totals of u and v to coincide.
If u > v, the count u+d must occur elsewhere in arm B, accounting for
at least u more common rows. The symmetric case is identical.
-/

namespace ProbeFork.Trade

structure Cell where
  a0 : Nat
  a1 : Nat
  b0 : Nat
  b1 : Nat

def left (x : Cell) := [x.a0,x.a1]
def right (x : Cell) := [x.b0,x.b1]
def u (x : Cell) := if x.b0 ≤ x.a0 then x.b0 else x.b1
def v (x : Cell) := if x.b0 ≤ x.a0 then x.a1 else x.a0
def common (x : Cell) := u x + v x
def distance (i j : Nat) := (i-j) + (j-i)

def Change (x : Cell) (d : Nat) : Prop :=
  x.a0 + x.a1 = x.b0 + x.b1 ∧ distance x.a0 x.b0 = d

variable {x : Cell} {d : Nat} {xs : List Cell}

theorem orient (h : Change x d) :
    (left x).Perm [u x + d, v x] ∧ (right x).Perm [u x, v x + d] := by
  unfold Change distance at h
  by_cases he : x.b0 ≤ x.a0
  · have ha : x.b0 + d = x.a0 := by omega
    have hb : x.a1 + d = x.b1 := by omega
    simp only [left, right, u, v, he, ite_true, ha, hb]
    exact ⟨.refl _, .refl _⟩
  · have ha : x.b1 + d = x.a1 := by omega
    have hb : x.a0 + d = x.b0 := by omega
    simp only [left, right, u, v, he, ite_false, ha, hb]
    exact ⟨.swap _ _ _, .swap _ _ _⟩

theorem cell_mass (h : Change x d) : (left x).sum = d + common x := by
  rw [perm_mass (orient h).1]
  simp only [common, List.sum_cons, List.sum_nil]
  omega

private theorem moment (h : Change x d) :
    squareSum (left x) + 2*d * v x = squareSum (right x) + 2*d * u x := by
  rw [perm_squares (orient h).1, perm_squares (orient h).2]
  simp only [squareSum, List.map_cons, List.map_nil, List.sum_cons, List.sum_nil,
    Nat.add_zero, Nat.add_mul, Nat.mul_add, Nat.two_mul]
  ac_rfl

private theorem squares_append (a b : List Nat) :
    squareSum (a ++ b) = squareSum a + squareSum b := by
  simp only [squareSum, List.map_append, List.sum_append]

private theorem sum_moment (h : ∀ y ∈ xs, Change y d) :
    squareSum (xs.flatMap left) + 2*d * (xs.map v).sum =
    squareSum (xs.flatMap right) + 2*d * (xs.map u).sum := by
  induction xs with
  | nil => rfl
  | cons y ys ih =>
    have he := moment (h y List.mem_cons_self)
    have ht := ih (fun z hz => h z (List.mem_cons_of_mem _ hz))
    simp only [List.flatMap_cons, squares_append, List.map_cons, List.sum_cons, Nat.mul_add]
    omega

private theorem common_total (hd : 0 < d) (h : ∀ y ∈ xs, Change y d)
    (hp : (xs.flatMap left).Perm (xs.flatMap right)) :
    (xs.map common).sum = 2 * (xs.map u).sum := by
  have he := sum_moment h
  rw [perm_squares hp] at he
  have hv : (xs.map v).sum = (xs.map u).sum :=
    Nat.eq_of_mul_eq_mul_left (Nat.mul_pos (by decide) hd) (Nat.add_left_cancel he)
  have add (ys : List Cell) : (ys.map common).sum = (ys.map u).sum + (ys.map v).sum := by
    induction ys with
    | nil => rfl
    | cons y ys ih =>
      simp only [List.map_cons, List.sum_cons, ih, common]
      omega
  rw [add, hv, Nat.two_mul]

private theorem mass (h : ∀ y ∈ xs, Change y d) :
    (xs.flatMap left).sum = d * xs.length + (xs.map common).sum := by
  induction xs with
  | nil => simp
  | cons y ys ih =>
    have ht := ih (fun z hz => h z (List.mem_cons_of_mem _ hz))
    rw [List.flatMap_cons, List.sum_append, cell_mass (h y List.mem_cons_self), ht,
      List.length_cons, Nat.mul_succ, List.map_cons, List.sum_cons]
    omega

private theorem single_le (hx : x ∈ xs) : common x ≤ (xs.map common).sum := by
  induction xs with
  | nil => cases hx
  | cons z zs ih =>
    rw [List.map_cons, List.sum_cons]
    rcases List.mem_cons.mp hx with rfl | ht
    · omega
    · have := ih ht
      omega

private theorem two_le {y : Cell} (hx : x ∈ xs) (hy : y ∈ xs) (hne : x ≠ y) :
    common x + common y ≤ (xs.map common).sum := by
  induction xs with
  | nil => cases hx
  | cons z zs ih =>
    rw [List.map_cons, List.sum_cons]
    rcases List.mem_cons.mp hx with hzx | hx'
    · subst z
      exact Nat.add_le_add_left (single_le ((List.mem_cons.mp hy).resolve_left (Ne.symm hne))) _
    rcases List.mem_cons.mp hy with hzy | hy'
    · subst z
      have := single_le hx'
      omega
    · have := ih hx' hy'
      omega

private theorem second_cell (hd : 0 < d) (h : ∀ y ∈ xs, Change y d)
    (hp : (xs.flatMap left).Perm (xs.flatMap right)) (hx : x ∈ xs) (hne : u x ≠ v x) :
    ∃ y ∈ xs, x ≠ y ∧ max (u x) (v x) ≤ common y := by
  obtain ⟨hl,hr⟩ := orient (h x hx)
  by_cases hu : v x < u x
  · have hm : u x + d ∈ xs.flatMap left :=
      List.mem_flatMap.mpr ⟨x,hx,hl.mem_iff.mpr List.mem_cons_self⟩
    obtain ⟨y,hy,hm'⟩ := List.mem_flatMap.mp (hp.mem_iff.mp hm)
    have hmem := (orient (h y hy)).2.mem_iff.mp hm'
    simp only [List.mem_cons, List.not_mem_nil, or_false] at hmem
    refine ⟨y,hy,?_,?_⟩
    · intro he
      subst y
      omega
    · unfold common
      omega
  · have hm : v x + d ∈ xs.flatMap right :=
      List.mem_flatMap.mpr ⟨x,hx,hr.mem_iff.mpr (List.mem_cons_of_mem _ List.mem_cons_self)⟩
    obtain ⟨y,hy,hm'⟩ := List.mem_flatMap.mp (hp.mem_iff.mpr hm)
    have hmem := (orient (h y hy)).1.mem_iff.mp hm'
    simp only [List.mem_cons, List.not_mem_nil, or_false] at hmem
    refine ⟨y,hy,?_,?_⟩
    · intro he
      subst y
      omega
    · unfold common
      omega

/-- Any genuinely different split at a parent of size at least four
    forces both the parity and the row lower bound. -/
theorem obstruction {k : Nat} (hk : 2 ≤ k) (hl : xs.length = 2^k)
    (hd : 0 < d) (h : ∀ y ∈ xs, Change y d)
    (hp : (xs.flatMap left).Perm (xs.flatMap right)) (hx : x ∈ xs)
    (hs : 4 ≤ (left x).sum) (hne : u x ≠ v x) :
    (xs.flatMap left).sum % 2 = 0 ∧ 2^k + 6 ≤ (xs.flatMap left).sum := by
  obtain ⟨y,hy,hdiff,hother⟩ := second_cell hd h hp hx hne
  have htwo := two_le hx hy hdiff
  have he := common_total hd h hp
  rw [cell_mass (h x hx)] at hs
  rw [mass h, hl]
  constructor
  · rw [he, show k = (k-1)+1 by omega, Nat.pow_succ, ← Nat.mul_assoc]
    omega
  · have ha : 1 ≤ max (u x) (v x) := by omega
    have hx' : common x = u x + v x := rfl
    by_cases hs1 : d = 1
    · rw [hs1, Nat.one_mul]
      omega
    · have hk4 : 4 ≤ 2^k := Nat.pow_le_pow_right (n := 2) (by decide) hk
      have hmul : 2 * 2^k ≤ d * 2^k := Nat.mul_le_mul_right _ (by omega)
      omega

theorem stable {k : Nat} (hk : 2 ≤ k) (hl : xs.length = 2^k)
    (h : ∀ y ∈ xs, Change y d) (hp : (xs.flatMap left).Perm (xs.flatMap right))
    (hx : x ∈ xs) (hs : 4 ≤ (left x).sum)
    (few : ¬ ((xs.flatMap left).sum % 2 = 0 ∧ 2^k + 6 ≤ (xs.flatMap left).sum)) :
    (left x).Perm (right x) := by
  obtain ⟨ha,hb⟩ := orient (h x hx)
  apply ha.trans
  apply List.Perm.trans _ hb.symm
  by_cases hd : d = 0
  · rw [hd]
    exact .refl _
  have he : u x = v x := by
    by_cases hv : u x = v x
    · exact hv
    · exact False.elim (few (obstruction hk hl (by omega) h hp hx hs hv))
  rw [he]
  exact .swap _ _ _

end ProbeFork.Trade
