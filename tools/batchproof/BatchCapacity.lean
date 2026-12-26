import BatchFour

/-!
A per-cell cap sharpens the coding result. Three or fewer names per
pattern rule out three distinct completions even without any winner
breakdown beyond the total. The obstruction is divisibility by three.
-/

namespace ProbeFork.Batch
open Bits

variable {n : Nat} {D : Family n} {a b c : Counts n} {k : Nat}

def Bounded (k : Nat) (t : Counts n) : Prop := ∀ x, t x ≤ k

/-- All count tables, including the reference table, respect the cap. -/
def Restricted (D : Family n) (k : Nat) (Message : Type) : Prop :=
  ∀ anchor : Counts n, Bounded k anchor → ∃ send : Counts n → Message,
    ∀ a b, Bounded k a → Bounded k b → Compatible D anchor a → Compatible D anchor b →
      send a = send b → SameYield a b

theorem Sufficient.restrict {A : Type} (ok : Sufficient D A) (k : Nat) :
    Restricted D k A := by
  intro anchor _
  obtain ⟨send,h⟩ := ok anchor
  exact ⟨send, fun a b _ _ => h a b⟩

theorem Bounded.mono {l : Nat} (h : Bounded k a) (le : k ≤ l) : Bounded l a :=
  fun x => Nat.le_trans (h x) le

theorem Bounded.unit (h : Bounded 1 a) : win a = mass a := by
  funext x
  have := h x
  unfold win mass
  split <;> omega

theorem unit_zero (small : k ≤ 1) (D : Family n) : Restricted D k Unit := by
  intro _
  intro _
  refine ⟨fun _ => (), ?_⟩
  intro b c hb hc ab ac _ m hm y
  rw [(hb.mono small).unit, (hc.mono small).unit]
  exact ab.facesBetween ac m hm y

theorem cube_units (n : Nat) :
    total (n := n) (fun _ => 1) = (2 : Int)^n := by
  induction n with
  | zero => rfl
  | succ n ih =>
    rw [total,ih,Int.pow_succ]
    omega

theorem power_mod_three (n : Nat) : (2 : Int)^n % 3 ≠ 0 := by
  induction n with
  | zero => decide
  | succ n ih =>
    rw [Int.pow_succ]
    omega

/-- Two ordered completions with offsets separated by at least three
force every endpoint entry to be either zero or three. -/
private theorem far_empty (ac : Faces a c) (ha : Bounded 3 a) (hc : Bounded 3 c)
    (gap : offset a + 3 ≤ offset c) : ∀ x, win a x = 0 := by
  intro x
  have := ha x
  have := hc x
  have e := ac.shift x
  rcases phase_sign x with h|h <;> simp only [h,Int.neg_mul,Int.one_mul] at e <;>
    unfold win <;> split <;> omega

private theorem three_tiles (ab : Faces a b) (bc : Faces b c)
    (ha : Bounded 3 a) (hc : Bounded 3 c)
    (lo : offset a + 1 = offset b) (hi : offset b + 1 = offset c) :
    (fun x => win a x + win b x + win c x) = (fun _ => (1 : Int)) := by
  funext x
  have := ha x
  have := hc x
  have e := ab.shift x
  have f := bc.shift x
  rcases phase_sign x with h|h <;> simp only [h,Int.neg_mul,Int.one_mul] at e f <;>
    unfold win <;> split <;> split <;> split <;> omega

theorem three_empty (ab : Faces a b) (bc : Faces b c)
    (ha : Bounded 3 a) (hc : Bounded 3 c)
    (left : total (win a) = total (win b)) (right : total (win b) = total (win c))
    (lo : offset a < offset b) (hi : offset b < offset c) :
    total (win b) = 0 := by
  by_cases gap : offset a + 3 ≤ offset c
  · rw [← left]
    exact (sum_zero_iff (win_nonneg a)).mpr (far_empty (ab.trans bc) ha hc gap)
  · have e := congrArg total (three_tiles ab bc ha hc (by omega) (by omega))
    rw [total_add,total_add,cube_units] at e
    have := power_mod_three n
    omega

/-- No three distinct positive-winner count tables at cap three. -/
theorem at_most_two_capped (ha : Bounded 3 a) (hb : Bounded 3 b) (hc : Bounded 3 c)
    (ab : Faces a b) (bc : Faces b c) (left : total (win a) = total (win b))
    (right : total (win b) = total (win c)) (pos : total (win b) ≠ 0) :
    a = b ∨ a = c ∨ b = c := by
  have ac := ab.trans bc
  have edge := left.trans right
  by_cases eq : offset a = offset b
  · exact .inl (ab.ext eq)
  by_cases eq' : offset a = offset c
  · exact .inr (.inl (ac.ext eq'))
  by_cases eq'' : offset b = offset c
  · exact .inr (.inr (bc.ext eq''))
  have order :
      (offset a < offset b ∧ offset b < offset c) ∨
      (offset a < offset c ∧ offset c < offset b) ∨
      (offset b < offset a ∧ offset a < offset c) ∨
      (offset b < offset c ∧ offset c < offset a) ∨
      (offset c < offset a ∧ offset a < offset b) ∨
      (offset c < offset b ∧ offset b < offset a) := by omega
  rcases order with ⟨p,q⟩|⟨p,q⟩|⟨p,q⟩|⟨p,q⟩|⟨p,q⟩|⟨p,q⟩
  · have := three_empty ab bc ha hc left right p q
    omega
  · have := three_empty ac bc.symm ha hb edge right.symm p q
    omega
  · have := three_empty ab.symm ac hb hc left.symm edge p q
    omega
  · have := three_empty bc ac.symm hb ha right edge.symm p q
    omega
  · have := three_empty ac.symm ab hc hb edge.symm left p q
    omega
  · have := three_empty bc.symm ab.symm hc ha right.symm left.symm p q
    omega

theorem capped_one (small : k ≤ 3) (nonempty : ∃ m, D m) : Restricted D k Bool := by
  intro anchor h
  refine ⟨one anchor, ?_⟩
  intro b c hb hc ab ac answer
  apply same_yield_of_pattern
  have count := (ab.reportsBetween ac).totals nonempty
  by_cases z : total (win b) = 0
  · have l := (sum_zero_iff (win_nonneg b)).mp z
    have r := (sum_zero_iff (win_nonneg c)).mp (count ▸ z)
    exact funext fun x => (l x).trans (r x).symm
  simp [one] at answer
  rcases at_most_two_capped (h.mono small) (hb.mono small) (hc.mono small)
    ab.counts (ab.facesBetween ac) (ab.reports.totals nonempty) count z with e|e|e
  · exact congrArg win (e.symm.trans (ac.counts.ext (answer.mp (congrArg offset e))))
  · exact congrArg win ((ab.counts.ext (answer.mpr (congrArg offset e))).symm.trans e)
  · exact congrArg win e

theorem capped_zero_iff (D : Family n) (k : Nat) :
    Restricted D k Unit ↔ k ≤ 1 ∨ (∀ m, Face m → Provided D m) := by
  constructor
  · intro ok
    by_cases small : k ≤ 1
    · exact .inl small
    refine .inr ?_
    intro m hm
    apply Classical.byContradiction
    intro missing
    have hb (bit) : Bounded k (pair m bit) :=
      fun x => Nat.le_trans (pair_bound m x bit) (by omega)
    obtain ⟨send,f⟩ := ok (pair m false) (hb false)
    exact pair_yields hm (f _ _ (hb false) (hb true) (self_compatible _ _)
      (pair_compatible m missing) (Subsingleton.elim _ _))
  · rintro (small|all)
    · exact unit_zero small D
    · exact (zero_suffices all).restrict k

end ProbeFork.Batch
