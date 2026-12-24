import TaggedExcess
import TaggedProfiles

/-!
The tagged seed attains the hinge lower bounds at all thresholds. Hence
one feasible plan minimizes every discrete convex cell cost in each arm.
-/

namespace ProbeFork

variable {Q : Type} [DecidableEq Q]

theorem Fits.weaken_menu {qs menu : List Q} {b : Nat} {t : Tree Q}
    (ht : Fits qs b t) (hs : qs.Sublist menu) : Fits menu b t := by
  induction ht generalizing menu with
  | stop => exact .stop
  | @ask _ _ q _ _ hq _ _ ihl ihr =>
    exact .ask (hs.subset hq) (ihl (hs.erase q)) (ihr (hs.erase q))

private theorem hinge_size (z : Nat) (xs : List Nat) :
    xs.sum ≤ excess z xs + xs.length*z := by
  induction xs with
  | nil => simp
  | cons x xs ih =>
    have he : excess z (x :: xs) = x-z + excess z xs := by simp [excess]
    rw [List.sum_cons, he, List.length_cons, Nat.succ_mul]
    omega

private theorem hinge_exact (z : Nat) {xs : List Nat} (h : ∀ n ∈ xs, z ≤ n) :
    xs.sum = excess z xs + xs.length*z := by
  induction xs with
  | nil => simp [excess]
  | cons x xs ih =>
    have hx := h x List.mem_cons_self
    have ht := ih (fun n hn => h n (List.mem_cons_of_mem _ hn))
    have he : excess z (x :: xs) = x-z + excess z xs := by simp [excess]
    rw [List.sum_cons, he, List.length_cons, Nat.succ_mul]
    omega

private theorem hinge_zero (z : Nat) {xs : List Nat} (h : ∀ n ∈ xs, n ≤ z) :
    excess z xs = 0 := by
  induction xs with
  | nil => rfl
  | cons x xs ih =>
    have hx := h x List.mem_cons_self
    have ht := ih (fun n hn => h n (List.mem_cons_of_mem _ hn))
    have he : excess z (x :: xs) = x-z + excess z xs := by simp [excess]
    rw [he,ht]
    omega

/-- For a target supported on r-1, r and r+1, only the hinge at r needs
    a problem-specific lower bound. -/
theorem band_hinges {p xs : List Nat} {r : Nat}
    (hs : ∀ n ∈ p, r-1 ≤ n ∧ n ≤ r+1) (hm : p.sum = xs.sum)
    (hl : xs.length ≤ p.length) (he : excess r p ≤ excess r xs) :
    ∀ z, excess z p ≤ excess z xs := by
  intro z
  rcases Nat.lt_trichotomy z r with hz | rfl | hz
  · have ha := hinge_exact z (xs := p) (fun n hn => by have := hs n hn; omega)
    have hb := hinge_size z xs
    have hc := Nat.mul_le_mul_right z hl
    omega
  · exact he
  · rw [hinge_zero z (xs := p) (fun n hn => by have := hs n hn; omega)]
    exact Nat.zero_le _

namespace Tagged

open Test Probe

def ideal (m : Nat) := List.replicate 8 (m+2)
def mixed (m : Nat) := [m+2,m+2,m+1,m+3,m+1,m+3,m+2,m+2]

def plan := recode plain (fun _ => false) infoTree
def fixedPlan := [plain e,plain a,plain b]

theorem plan_fits (m : Nat) : Fits (tests m) 3 plan := by
  have ht := information_witnesses.2.1.recode_plan plain (fun _ => false)
    (by intro x y h; exact Test.plain.inj h)
  exact ht.weaken_menu (.cons_cons _ (List.sublist_append_right _ _))

theorem fixed_fits (m : Nat) : fixedPlan.Sublist (tests m) := by
  have hp : [a,b].Sublist ordinary := by decide
  exact .cons_cons _ ((hp.map plain).trans (List.sublist_append_right _ _))

theorem plan_cells (m : Nat) : leaves (read true) (allRows m) plan = ideal m := by
  rw [plan, allRows, leaves_plain, tree_profiles.1, tree_profiles.2, tag_length]
  change List.replicate 8 (2 + m*1) = _
  rw [Nat.mul_one, Nat.add_comm 2]
  rfl

theorem fixed_cells (m : Nat) : law (read false) (allRows m) fixedPlan = mixed m := by
  change law (read false) (layers rows16 rows8 (tags m)) ([e,a,b].map plain) = _
  rw [law_plain, batch_profiles.1, batch_profiles.2, tag_length]
  simp [combine,List.replicate_succ,mixed,Nat.add_comm]

theorem ideal_mass (m : Nat) : (ideal m).sum = 8*(m+2) := by
  rw [← plan_cells,leaves_mass,count]

theorem mixed_mass (m : Nat) : (mixed m).sum = 8*(m+2) := by
  rw [← fixed_cells,law_mass,count]

theorem hinge_a (m : Nat) {t : Tree Test} (ht : Fits (tests m) 3 t) :
    ∀ z, excess z (ideal m) ≤ excess z (leaves (read true) (allRows m) t) := by
  have ha (n : Nat) (hn : n ∈ ideal m) : n = m+2 := List.eq_of_mem_replicate hn
  apply band_hinges (r := m+2)
  · intro n hn
    have := ha n hn
    omega
  · rw [ideal_mass,leaves_mass,count]
  · exact leaves_count _ _ ht
  · rw [hinge_zero _ (xs := ideal m) (fun n hn => Nat.le_of_eq (ha n hn))]
    exact Nat.zero_le _

theorem hinge_b (m : Nat) {t : Tree Test} (ht : Fits (tests m) 3 t) :
    ∀ z, excess z (mixed m) ≤ excess z (leaves (read false) (allRows m) t) := by
  apply band_hinges (r := m+2)
  · intro n hn
    simp [mixed] at hn
    omega
  · rw [mixed_mass,leaves_mass,count]
  · exact leaves_count _ _ ht
  · have he : excess (m+2) (mixed m) = 2 := by
      simp only [excess, mixed, List.map_cons, List.map_nil, List.sum_cons, List.sum_nil]
      omega
    rw [he]
    exact excess_b m ht

open Lean.Grind Std
open AddCommMonoid OrderedAdd NatModule

variable {A : Type} [IntModule A] [LE A] [LT A] [IsLinearOrder A]
    [LawfulOrderLT A] [OrderedAdd A] {F : Nat → A}

theorem seed_minima (m : Nat) (hf : Convex F) :
    (family m).Minima 3 (cost F) (cost F (ideal m)) (cost F (mixed m)) := by
  have aMin : AdaptiveMinimum (read true) (allRows m) (tests m) 3
      (cost F) (cost F (ideal m)) := by
    refine ⟨?_,plan,plan_fits m,by rw [plan_cells]⟩
    intro t ht
    exact cost_of_hinges hf (by rw [ideal_mass,leaves_mass,count]) (hinge_a m ht)
  have bMin : AdaptiveMinimum (read false) (allRows m) (tests m) 3
      (cost F) (cost F (mixed m)) := by
    refine ⟨?_,batchTree fixedPlan,fits_batchTree (fixed_fits m) (Nat.le_refl 3),?_⟩
    · intro t ht
      exact cost_of_hinges hf (by rw [mixed_mass,leaves_mass,count]) (hinge_b m ht)
    · rw [leaves_batch,fixed_cells]
  have bf : FixedMinimum (read false) (allRows m) (tests m) 3 (cost F) (cost F (mixed m)) := by
    refine ⟨?_,fixedPlan,fixed_fits m,Nat.le_refl 3,by rw [fixed_cells]⟩
    intro qs hs hl
    rw [← leaves_batch]
    exact bMin.1 _ (fits_batchTree hs hl)
  refine ⟨aMin,bMin,?_,bf⟩
  change FixedMinimum (read true) (allRows m) (tests m) 3 (cost F) (cost F (mixed m))
  refine ⟨?_,fixedPlan,fixed_fits m,Nat.le_refl 3,?_⟩
  · intro qs hs hl
    rw [cost_perm F ((matched m) qs hs).1]
    exact bf.1 qs hs hl
  · rw [cost_perm F ((matched m) _ (fixed_fits m)).1,fixed_cells]

theorem minima (m d : Nat) (hf : Convex F) :
    ((family m).stage d).Minima (d+3) (cost F)
      ((2^d : Nat) • cost F (ideal m)) ((2^d : Nat) • cost F (mixed m)) := by
  rw [Nat.add_comm d 3]
  exact (seed_minima m hf).iterate hf (fresh m) d

omit [LE A] [LT A] [IsLinearOrder A] [LawfulOrderLT A] [OrderedAdd A] in
/-- At r=m+2 the seed difference is twice the second difference at r. -/
theorem difference (m : Nat) (F : Nat → A) :
    cost F (mixed m) - cost F (ideal m) =
      (2 : Nat) • ((F (m+3) - F (m+2)) - (F (m+2) - F (m+1))) := by
  have twice (a : A) : (2 : Nat) • a = a + a := by
    rw [show (2 : Nat) = 1+1 by rfl,add_nsmul,one_nsmul]
  change cost F (mixed m) - cost F [m+2,m+2,m+2,m+2,m+2,m+2,m+2,m+2] = _
  simp only [twice, mixed, cost]
  grind

theorem strict (m d : Nat) (hs : F (m+2) - F (m+1) < F (m+3) - F (m+2)) :
    (2^d : Nat) • cost F (ideal m) < (2^d : Nat) • cost F (mixed m) := by
  have he : cost F (ideal m) < cost F (mixed m) := by
    have hd := difference m F
    have twice (a : A) : (2 : Nat) • a = a + a := by
      rw [show (2 : Nat) = 1+1 by rfl,add_nsmul,one_nsmul]
    rw [twice] at hd
    grind
  exact (nsmul_lt_nsmul_iff _ he).mpr (Nat.two_pow_pos d)

end Tagged
end ProbeFork
