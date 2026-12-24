import TaggedFamily
import LogProduct

/-!
The same profiles minimize every integer hinge cost at once. This also
gives exact entropy products and squared-size sums for arbitrary m and d.
-/

namespace ProbeFork.Tagged

variable {Q R : Type} [DecidableEq Q] {T U : Table Q R} {rows : List R}
  {old : List Q} {s : Q} {b : Nat} {p q : List Nat}

/-- Both adaptive lower bounds, a realizing tree for A, and a realizing
    batch for B. The batch contains the distinguished probe. -/
structure BestProfiles (T U : Table Q R) (rows : List R) (old : List Q) (s : Q)
    (b : Nat) (p q : List Nat) : Prop where
  left : ∀ t, Fits (s :: old) b t → ∀ z, excess z p ≤ excess z (leaves T rows t)
  right : ∀ t, Fits (s :: old) b t → ∀ z, excess z q ≤ excess z (leaves U rows t)
  adaptive : ∃ t, Fits (s :: old) b t ∧ (leaves T rows t).Perm p
  batch : ∃ us : List Q, us.Sublist old ∧ (s :: us).length ≤ b ∧ (law U rows (s :: us)).Perm q

private theorem hinge_step (hs : s ∉ old)
    (h : ∀ t, Fits (s :: old) b t → ∀ z, excess z p ≤ excess z (leaves T rows t)) :
    ∀ t, Fits (some s :: more old) (b+1) t →
      ∀ z, excess z (p ++ p) ≤ excess z (leaves (lift T s) (expand rows) t) := by
  intro t ht z
  obtain ⟨l,r,hl,hr,he⟩ := simulate_extension T rows hs ht
  rw [excess_append]
  exact Nat.le_trans (Nat.add_le_add (h l hl z) (h r hr z)) (he z)

theorem BestProfiles.step (h : BestProfiles T U rows old s b p q) (hs : s ∉ old) :
    BestProfiles (lift T s) (lift U s) (expand rows) (more old) (some s)
      (b+1) (p ++ p) (q ++ q) := by
  obtain ⟨t,ht,he⟩ := h.adaptive
  obtain ⟨us,hu,hl,hw⟩ := h.batch
  refine ⟨hinge_step hs h.left,hinge_step hs h.right,
    ⟨prependBit s t,prepend_fits ht hs,(leaves_prepend T rows s t).trans (he.append he)⟩,
    none :: us.map some,.cons_cons none (hu.map some),?_,?_⟩
  · rw [List.length_cons,List.length_cons,List.length_map]
    exact Nat.succ_le_succ hl
  · exact (both_perm U rows (fun hm => hs (hu.subset hm))).trans (hw.append hw)

theorem optimal_profiles (m d : Nat) :
    let p := (family m).stage d
    letI := p.eqQuery
    BestProfiles p.left p.right p.rows p.old p.special (d+3)
      (copies (ideal m) d) (copies (mixed m) d) := by
  induction d with
  | zero =>
    change BestProfiles (read true) (read false) (allRows m) (old m)
      (Test.plain Probe.e) 3 (ideal m) (mixed m)
    have sub : [Test.plain Probe.a,Test.plain Probe.b].Sublist (old m) :=
      ((show [Probe.a,Probe.b].Sublist ordinary by decide).map Test.plain).trans
        (List.sublist_append_right _ _)
    exact ⟨fun _ ht => hinge_a m ht,fun _ ht => hinge_b m ht,
      ⟨plan,plan_fits m, by rw [plan_cells]⟩,
      _,sub,Nat.le_refl 3, by change (law _ _ fixedPlan).Perm _; rw [fixed_cells]⟩
  | succ d ih =>
    letI := ((family m).stage d).eqQuery
    exact BestProfiles.step ih (Pair.stage_fresh (p := family m) (fresh m) d)

private theorem exact_profiles (m d : Nat) (C : List Nat → Nat)
    (perm : ∀ {x y}, List.Perm x y → C x = C y)
    (mono : ∀ {x y : List Nat}, x.sum = y.sum →
      (∀ z, excess z x ≤ excess z y) → C x ≤ C y) :
    ((family m).stage d).Minima (d+3) C
      (C (copies (ideal m) d)) (C (copies (mixed m) d)) := by
  letI := ((family m).stage d).eqQuery
  have h := optimal_profiles m d
  have hm := (valid m d).matched
  obtain ⟨t,ht,he⟩ := h.adaptive
  obtain ⟨us,hu,hl,hw⟩ := h.batch
  have sub := hu.cons_cons ((family m).stage d).special
  have ma := (perm_mass he).symm.trans (leaves_mass _ _ _)
  have mb := (perm_mass hw).symm.trans (law_mass _ _ _)
  refine ⟨⟨?_,t,ht,perm he⟩,⟨?_,batchTree _,fits_batchTree sub hl,?_⟩,
    ⟨?_,_,sub,hl,perm (((hm _ sub).1).trans hw)⟩,⟨?_,_,sub,hl,perm hw⟩⟩
  · intro t' ht'
    exact mono (ma.trans (leaves_mass _ _ _).symm) (h.left _ ht')
  · intro t' ht'
    exact mono (mb.trans (leaves_mass _ _ _).symm) (h.right _ ht')
  · rw [leaves_batch,perm hw]
  · intro qs hs hb
    rw [perm (hm qs hs).1,← leaves_batch]
    exact mono (mb.trans (leaves_mass _ _ _).symm) (h.right _ (fits_batchTree hs hb))
  · intro qs hs hb
    rw [← leaves_batch]
    exact mono (mb.trans (leaves_mass _ _ _).symm) (h.right _ (fits_batchTree hs hb))

theorem exact_products (m d : Nat) :
    ((family m).stage d).Minima (d+3) entropyProduct
      ((entropyProduct (ideal m))^(2^d)) ((entropyProduct (mixed m))^(2^d)) := by
  rw [← product_copies,← product_copies]
  exact exact_profiles m d _ perm_product (fun _ he => product_of_hinges he)

def square (n : Nat) : Int := ↑(n*n)

theorem convex_square : Convex square := by
  constructor
  · rfl
  · intro i j h
    simp only [square, Nat.add_mul, Nat.mul_add, Nat.mul_one, Nat.one_mul]
    omega

theorem square_cost (xs : List Nat) : cost square xs = (squareSum xs : Int) := by
  induction xs with
  | nil => rfl
  | cons n ns ih =>
    rw [cost,ih]
    simp [square, squareSum]

theorem exact_squares (m d : Nat) :
    ((family m).stage d).Minima (d+3) squareSum
      (2^d * squareSum (ideal m)) (2^d * squareSum (mixed m)) := by
  rw [← squares_copies,← squares_copies]
  apply exact_profiles m d _ perm_squares
  intro x y hx he
  have hh := cost_of_hinges convex_square hx he
  rw [square_cost,square_cost] at hh
  omega

private theorem excess_copies (z : Nat) (xs : List Nat) (d : Nat) :
    excess z (copies xs d) = 2^d * excess z xs := by
  induction d with
  | zero => rw [copies,Nat.pow_zero,Nat.one_mul]
  | succ d ih => rw [copies,excess_append,ih,Nat.pow_succ,Nat.mul_two,Nat.add_mul]

theorem exact_misses (m d z : Nat) :
    ((family m).stage d).Minima (d+3) (excess z)
      (2^d * excess z (ideal m)) (2^d * excess z (mixed m)) := by
  rw [← excess_copies,← excess_copies]
  exact exact_profiles m d _ (fun h => perm_excess h z) (fun _ he => he z)

end ProbeFork.Tagged
