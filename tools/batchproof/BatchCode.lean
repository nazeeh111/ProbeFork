import BatchContrast

/-!
Concrete messages. Compare tables only after identifying the common
histograms on all faces and the indicated margins of the singleton sets.
-/

namespace ProbeFork.Batch
open Bits

variable {n : Nat} {D : Family n} {a b c : Counts n}

/-- Enumerate the words, with short-circuiting at the first witness. -/
def existsBit : {k : Nat} → (Bits k → Bool) → Bool
  | 0, p => p nil
  | _+1, p => existsBit (fun x => p (cons false x)) || existsBit (fun x => p (cons true x))

theorem existsBit_spec (p : Bits n → Bool) :
    existsBit p = true ↔ ∃ x, p x = true := by
  induction n with
  | zero =>
    constructor
    · exact fun h => ⟨nil,h⟩
    · rintro ⟨x,h⟩
      cases x
      exact h
  | succ n ih =>
    rw [existsBit,Bool.or_eq_true,ih,ih]
    constructor
    · rintro (⟨x,h⟩|⟨x,h⟩)
      · exact ⟨cons false x,h⟩
      · exact ⟨cons true x,h⟩
    · rintro ⟨x,h⟩
      cases x with
      | cons b x =>
        cases b
        · exact Or.inl ⟨x,h⟩
        · exact Or.inr ⟨x,h⟩

theorem sub_empty (m : Bits n) : sub (uniform false n) m := by
  induction m with
  | nil => trivial
  | cons b m ih => exact ih

theorem Reports.totals (r : Reports D a b) (nonempty : ∃ t, D t) :
    total (win a) = total (win b) := by
  obtain ⟨t,ht⟩ := nonempty
  have e := r.extended (uniform false n) ⟨t,ht,sub_empty t⟩ (uniform false n)
  rwa [project_none,project_none] at e

theorem Cover.nonempty (cover : Cover D) : ∃ t, D t := by
  rcases cover (uniform false n) with ⟨t,h,_⟩ | ⟨t,h,_⟩ <;> exact ⟨t,h⟩

/-- The offset is within one unit of every lower or every upper
competitor, according to the phase of any one winning cell. -/
theorem near_endpoint (ab : Faces a b) {x : Bits n} (hx : a x = 1) :
    (phase x = 1 → offset a ≤ offset b + 1) ∧
    (phase x = -1 → offset b ≤ offset a + 1) := by
  have e := ab.shift x
  constructor <;> intro h <;> simp only [h,Int.neg_mul,Int.one_mul] at e <;> omega

/-- A displaced table cannot have a singleton in the same cell. -/
theorem disjoint (ab : Faces a b) (d : offset a ≠ offset b)
    (x : Bits n) (ha : win a x = 1) : win b x = 0 := by
  have e := ab.shift x
  rcases phase_sign x with h | h <;> simp only [h, Int.neg_mul, Int.one_mul] at e <;>
    simp [win] at ha ⊢ <;> omega

/-- Among five distinct ordered completions the middle one has no winner. -/
theorem five_shifts {d e : Counts n} (ac : Faces a c) (ce : Faces c e)
    (ab : offset a < offset b) (bc : offset b < offset c)
    (cd : offset c < offset d) (de : offset d < offset e) :
    ∀ x, win c x = 0 := by
  intro x
  by_cases hc : c x = 1
  · rcases phase_sign x with h | h
    · have := (near_endpoint ac.symm hc).1 h
      omega
    · have := (near_endpoint ce hc).2 h
      omega
  · simp [win,hc]

/-- Which end of the feasible interval and which parity of the offset.
The first bit defaults to false for a table with no winners. -/
def evenWinner (t : Counts n) : Bool :=
  existsBit (fun x => decide (phase x = 1 ∧ t x = 1))

def two (t : Counts n) : Bool × Bool :=
  (evenWinner t, decide (offset t % 2 = 1))

theorem evenWinner_iff (t : Counts n) :
    evenWinner t = true ↔ ∃ x, phase x = 1 ∧ t x = 1 := by
  simp only [evenWinner, existsBit_spec, decide_eq_true_eq]

theorem winner_present (t : Counts n) (positive : total (win t) ≠ 0) : ∃ x, t x = 1 := by
  cases h : existsBit (fun x => decide (t x = 1)) with
  | true => simpa using (existsBit_spec _).mp h
  | false =>
    apply False.elim
    apply positive
    apply (sum_zero_iff (win_nonneg t)).mpr
    intro x
    simp [win]
    intro hc
    have bad := (existsBit_spec (n := n) (fun y => decide (t y = 1))).mpr
      ⟨x, by simp [hc]⟩
    simp [h] at bad

private theorem parity_near (ab : Faces a b)
    (wb : total (win b) ≠ 0)
    (same : evenWinner a = evenWinner b) :
    offset a ≤ offset b + 1 := by
  cases h : evenWinner a
  · obtain ⟨x,hx⟩ := winner_present b wb
    rcases phase_sign x with p | p
    · have := (evenWinner_iff b).mpr ⟨x,p,hx⟩
      simp_all
    · exact (near_endpoint ab.symm hx).2 p
  · obtain ⟨x,hp,hx⟩ := (evenWinner_iff a).mp h
    exact (near_endpoint ab hx).1 hp

/-- Two bits recover every singleton indicator, with no winner margin
required beyond the total number of singleton words. -/
theorem two_bits (ab : Faces a b) (sameCount : total (win a) = total (win b))
    (sameCode : two a = two b) : win a = win b := by
  by_cases h : total (win a) = 0
  · have l := (sum_zero_iff (win_nonneg a)).mp h
    have r := (sum_zero_iff (win_nonneg b)).mp (sameCount ▸ h)
    exact funext fun x => (l x).trans (r x).symm
  · have hb : total (win b) ≠ 0 := by omega
    have p : evenWinner a = evenWinner b := congrArg Prod.fst sameCode
    have q := parity_near ab hb p
    have s := parity_near ab.symm h p.symm
    have t := congrArg Prod.snd sameCode
    simp [two] at t
    exact congrArg win (ab.ext (by omega))

/-- Equal reports are compared against a common representative.
The one-bit message is the offset-equality test. -/
def one (anchor t : Counts n) : Bool := decide (offset anchor = offset t)

private theorem all_empty {u v w : Counts n} (cover : Cover D)
    (uv : Faces u v) (vw : Faces v w) (huv : Reports D u v) (hvw : Reports D v w)
    (p : offset u < offset v) (q : offset v < offset w) :
    total (win v) = 0 := by
  have h := (endpoints_empty cover uv vw huv hvw p q).1
  rw [← huv.totals cover.nonempty]
  exact (sum_zero_iff (win_nonneg u)).mpr h

/-- When at least one winner is present, the reports and faces allow
at most two distinct count tables. -/
theorem at_most_two (cover : Cover D) (ab : Faces a b) (bc : Faces b c)
    (left : Reports D a b) (right : Reports D b c)
    (pos : total (win b) ≠ 0) : a = b ∨ a = c ∨ b = c := by
  have ac := ab.trans bc
  have edge := left.trans right
  have la := left.totals cover.nonempty
  have rc := right.totals cover.nonempty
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
  · have := all_empty cover ab bc left right p q
    omega
  · have := all_empty cover ac bc.symm edge right.symm p q
    omega
  · have := all_empty cover ab.symm ac left.symm edge p q
    omega
  · have := all_empty cover bc ac.symm right edge.symm p q
    omega
  · have := all_empty cover ac.symm ab edge.symm left p q
    omega
  · have := all_empty cover bc.symm ab.symm right.symm left.symm p q
    omega

/-- The anchor can be any completion of the reports. The special
case with no winners imposes no bound on the number of count tables. -/
theorem one_bit (cover : Cover D) (ab : Faces a b) (ac : Faces a c)
    (left : Reports D a b) (right : Reports D a c)
    (answer : one a b = one a c) : win b = win c := by
  have count := (left.symm.trans right).totals cover.nonempty
  by_cases z : total (win b) = 0
  · have l := (sum_zero_iff (win_nonneg b)).mp z
    have r := (sum_zero_iff (win_nonneg c)).mp (count ▸ z)
    exact funext fun x => (l x).trans (r x).symm
  · simp [one] at answer
    rcases at_most_two cover ab (ab.symm.trans ac) left (left.symm.trans right) z with
      h|h|h
    · exact congrArg win (h.symm.trans (ac.ext (answer.mp (congrArg offset h))))
    · exact congrArg win ((ab.ext (answer.mpr (congrArg offset h))).symm.trans h)
    · exact congrArg win h

theorem half_bit (r : Nat) (lo : n / 2 ≤ r) (hi : r ≤ n)
    (ab : Faces a b) (ac : Faces a c)
    (left : Reports (fun m => weight m = r) a b)
    (right : Reports (fun m => weight m = r) a c)
    (answer : one a b = one a c) : win b = win c :=
  one_bit (half_cover r lo hi) ab ac left right answer

/-- The task is to plan the last purchase. There is no need to
determine which terminal answer itself is a singleton. -/
def SameYield (u v : Counts n) : Prop := Reports Face u v

theorem zero_bits (faces : ∀ m : Bits n, Face m → Provided D m)
    (rep : Reports D a b) : SameYield a b :=
  fun m hm y => rep.extended m (faces m hm) y

theorem same_yield_of_pattern (h : win a = win b) : SameYield a b := by
  intro m _ y
  rw [h]

end ProbeFork.Batch
