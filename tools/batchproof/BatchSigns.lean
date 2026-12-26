import BatchCode

/-!
Cancellation of a character on every proper projection. These identities
will construct four count tables with a common report when the cover
condition fails.
-/

namespace ProbeFork.Batch
open Bits

variable {n : Nat}

theorem project_constant (m y : Bits n) : 0 < project m y (fun _ => 1) := by
  induction m with
  | nil => cases y; exact Int.zero_lt_one
  | cons bit m ih =>
    cases y with
    | cons b y =>
      cases bit
      · rw [project,project_add]
        exact Int.add_pos (ih y) (ih y)
      · exact ih y

theorem project_zero (m y : Bits n) : project m y (fun _ => 0) = 0 := by
  induction m with
  | nil => cases y; rfl
  | cons bit m ih =>
    cases y with
    | cons b y => cases bit <;> simp [project,ih]

theorem project_mul (m y : Bits n) (k : Int) (f : Signal n) :
    project m y (fun x => k*f x) = k * project m y f := by
  induction m with
  | nil => cases y; rfl
  | cons bit m ih =>
    cases y with
    | cons b y =>
      cases bit
      · rw [project,project_add,ih,ih,project,project_add,Int.mul_add]
      · exact ih y _

theorem project_congr (m y : Bits n) {f g : Signal n} (e : ∀ x, f x = g x) :
    project m y f = project m y g := by rw [funext e]

/-- Character selected by `s`. -/
def char : {k : Nat} → Bits k → Signal k
  | 0, nil, nil => 1
  | _+1, cons false s, cons _ x => char s x
  | _+1, cons true s, cons false x => char s x
  | _+1, cons true s, cons true x => -char s x

theorem char_sign (s x : Bits n) : char s x = 1 ∨ char s x = -1 := by
  induction s with
  | nil => cases x; exact .inl rfl
  | cons a s ih =>
    cases x with
    | cons b x =>
      have := ih x
      cases a <;> cases b <;> simp only [char] <;> omega

theorem char_origin (s : Bits n) : char s (uniform false n) = 1 := by
  induction s with
  | nil => rfl
  | cons a s ih => cases a <;> simp [uniform,char,ih]

theorem char_full (x : Bits n) : char (uniform true n) x = phase x := by
  induction x with
  | nil => rfl
  | cons b x ih => cases b <;> simp [uniform,phase,char,ih]

theorem product_char (s x : Bits n) : char s x * char (flip s) x = phase x := by
  induction s with
  | nil => cases x; rfl
  | cons a s ih =>
    cases x with
    | cons b x =>
      cases a <;> cases b <;>
        simp [flip,char,phase,Int.neg_mul,Int.mul_neg,ih]

/-- Summing an unobserved sign gives zero. -/
theorem vanish_char {s m : Bits n} (miss : ¬sub s m) : Vanish m (char s) := by
  intro y
  induction s with
  | nil => cases m; exact absurd (by trivial) miss
  | cons c s ih =>
    cases y with
    | cons b y =>
      cases m with
      | cons a m =>
        cases c <;> cases a
        · have h := ih miss y
          simp only [project,char,project_add,h,Int.add_zero]
        · have h := ih miss y
          exact h
        · rw [project]
          have z : (fun x => char (cons true s) (cons false x) +
              char (cons true s) (cons true x)) = (fun _ => (0 : Int)) := by
            funext x
            simp only [char]
            omega
          rw [z,project_zero]
        · have h := ih (show ¬sub s m from fun hs => miss ⟨rfl,hs⟩) y
          cases b
          · exact h
          · change project m y (fun x => -char s x) = 0
            simpa [h] using project_mul m y (-1) (char s)

theorem sub_weight {s m : Bits n} (h : sub s m) : weight s ≤ weight m := by
  induction s with
  | nil => cases m; exact Nat.le_refl _
  | cons b s ih =>
    cases m with
    | cons c m =>
      cases b <;> cases c
      · exact ih h
      · exact Nat.le.step (ih h)
      · simp [sub] at h
      · exact Nat.succ_le_succ (ih h.2)

theorem sub_all {s m : Bits n} (h : sub (uniform true n) m) : sub s m := by
  induction s with
  | nil => cases m; trivial
  | cons bit s ih =>
    cases m with
    | cons b m =>
      simp only [uniform,sub] at h
      cases bit
      · exact ih h.2
      · exact ⟨h.1,ih h.2⟩

theorem vanish_phase {m : Bits n} (h : ¬sub (uniform true n) m) :
    Vanish m phase := by
  rw [← show char (uniform true n) = phase from funext char_full]
  exact vanish_char h

theorem vanish_face {m : Bits n} (h : Face m) :
    Vanish m phase := by
  apply vanish_phase
  intro hs
  have e := sub_weight hs
  rw [weight_full] at e
  unfold Face at h
  omega

theorem projected_char (m : Bits n) :
    project m (uniform false n) (char m) = project m (uniform false n) (fun _ => 1) := by
  induction m with
  | nil => rfl
  | cons bit m ih =>
    cases bit
    · rw [uniform,project,project,project_add,project_add]
      exact congrArg (fun z : Int => z+z) ih
    · exact ih

end ProbeFork.Batch
