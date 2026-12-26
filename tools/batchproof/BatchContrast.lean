import BatchWords

/-!
A complementary-margin identity on the binary cube. Splitting one
coordinate turns the signed inner product into a difference of two
smaller ones. No basis expansion or real arithmetic is required.
-/

namespace ProbeFork.Batch
open Bits

variable {n : Nat}

/-- A signed inner product, with alternating signs across every edge. -/
def contrast (f g : Signal n) : Int :=
  total (fun x => phase x * (f x * g x))

/-- Each pair of complementary masks may use a different side. -/
theorem orthogonal (f g : Signal n)
    (cover : ∀ m, Vanish m f ∨ Vanish (flip m) g) : contrast f g = 0 := by
  induction n with
  | zero =>
    change 1 * (f nil * g nil) = 0
    rcases cover nil with h | h
    · have e : f nil = 0 := h nil
      simp [e]
    · have e : g nil = 0 := h nil
      simp [e]
  | succ n ih =>
    have l := ih (fun x => f (cons false x) + f (cons true x))
      (fun x => g (cons false x)) (by
        intro m
        rcases cover (cons false m) with h | h
        · exact .inl (vanish_sum h)
        · exact .inr (vanish_slice h false))
    have r := ih (fun x => f (cons true x))
      (fun x => g (cons false x) + g (cons true x)) (by
        intro m
        rcases cover (cons true m) with h | h
        · exact .inl (vanish_slice h true)
        · exact .inr (vanish_sum h))
    calc
      contrast f g =
          contrast (fun x => f (cons false x) + f (cons true x)) (fun x => g (cons false x))
          - contrast (fun x => f (cons true x)) (fun x => g (cons false x) + g (cons true x))
          := by
        unfold contrast
        rw [total, ← total_add, ← total_sub]
        congr 1
        funext x
        simp only [phase, Int.neg_mul, Int.add_mul, Int.mul_add]
        omega
      _ = 0 := by rw [l, r]; rfl

/-- A histogram on `n` binary readings. The counts can be zero. -/
abbrev Counts (n : Nat) := Bits n → Nat

def mass (a : Counts n) : Signal n := fun x => (a x : Int)
def win (a : Counts n) : Signal n := fun x => if a x = 1 then 1 else 0
def offset (a : Counts n) : Nat := a (uniform false n)
def Face {n : Nat} (m : Bits n) := weight m + 1 = n

/-- All labeled count margins one position below the full batch. -/
def Faces (a b : Counts n) : Prop :=
  ∀ m, Face m → ∀ y, project m y (mass a) = project m y (mass b)

/-- The supplied fixed-batch winner reports. -/
def Reports (D : Family n) (a b : Counts n) : Prop :=
  ∀ m, D m → ∀ y, project m y (win a) = project m y (win b)

theorem Faces.symm {a b : Counts n} (h : Faces a b) : Faces b a :=
  fun m hm y => (h m hm y).symm

theorem Faces.trans {a b c : Counts n} (p : Faces a b) (q : Faces b c) : Faces a c :=
  fun m hm y => (p m hm y).trans (q m hm y)

theorem Reports.symm {D : Family n} {a b : Counts n} (h : Reports D a b) : Reports D b a :=
  fun m hm y => (h m hm y).symm

theorem Reports.trans {D : Family n} {a b c : Counts n}
    (p : Reports D a b) (q : Reports D b c) : Reports D a c :=
  fun m hm y => (p m hm y).trans (q m hm y)

theorem Reports.extended {D : Family n} {a b : Counts n}
    (p : Reports D a b) : Reports (Provided D) a b := by
  intro m h y
  obtain ⟨t,ht,hm⟩ := h
  have hz : Vanish t (fun x => win a x - win b x) := by
    intro z
    rw [project_sub, p t ht, Int.sub_self]
  have he := vanish_of_sub hz hm y
  rw [project_sub] at he
  omega

theorem Reports.zero {D : Family n} {a b : Counts n}
    (p : Reports D a b) {m : Bits n} (h : Provided D m) :
    Vanish m (fun x => win a x - win b x) := by
  intro y
  rw [project_sub, p.extended m h, Int.sub_self]

theorem weight_full (n : Nat) : weight (uniform true n) = n := by
  induction n <;> simp [uniform, weight, *]

/-- The missing leading bit supplies its full edge sums. -/
theorem Faces.edge {a b : Counts (n+1)} (h : Faces a b) (x : Bits n) :
    (a (cons false x) : Int) + a (cons true x)
    = (b (cons false x) : Int) + b (cons true x) := by
  have e := h (cons false (uniform true n)) (by simp [Face, weight, weight_full])
    (cons false x)
  rw [project, project, project_full, project_full] at e
  exact e

theorem Faces.slice {a b : Counts (n+1)} (h : Faces a b) (bit : Bool) :
    Faces (fun x => a (cons bit x)) (fun x => b (cons bit x)) := by
  intro m hm y
  exact h (cons true m) (by simpa [Face, weight] using hm) (cons bit y)

/-- All freedom left by the count margins is one integral displacement
at the all-zero word. It propagates with alternating signs. -/
theorem Faces.shift {a b : Counts n} (h : Faces a b) (x : Bits n) :
    (a x : Int) - b x = phase x * ((offset a : Int) - offset b) := by
  induction x with
  | nil => simp [phase,offset,uniform]
  | cons bit x ih =>
    have l := ih (h.slice false)
    simp only [offset] at l
    cases bit
    · exact l
    · have e := h.edge x
      simp only [phase, Int.neg_mul, offset, uniform]
      omega

theorem Faces.ext {a b : Counts n} (h : Faces a b) (e : offset a = offset b) :
    a = b := by
  funext x
  have q := h.shift x
  simp [e] at q
  omega

theorem win_nonneg (a : Counts n) (x : Bits n) : 0 ≤ win a x := by
  unfold win
  split <;> decide

/-- Under the three ordered completions, each low-end winner must have
positive phase, each high-end winner negative phase. The middle completion
shares no winner with either. -/
theorem separated {a b c : Counts n} (ab : Faces a b) (bc : Faces b c)
    (lo : offset a < offset b) (hi : offset b < offset c) (x : Bits n) :
    phase x * ((win a x - win c x) * (win a x - win b x)) = win a x ∧
    phase x * ((win a x - win c x) * (win c x - win b x)) = win c x := by
  have ex := ab.shift x
  have ey := bc.shift x
  rcases phase_sign x with h | h <;>
    simp only [h, Int.one_mul, Int.neg_mul] at ex ey ⊢ <;>
    unfold win <;> split <;> split <;> split <;> first | omega | decide

/-- Three ordered shifts can share a complement-covering report only
when both endpoints have no winners. -/
theorem endpoints_empty {a b c : Counts n} {D : Family n}
    (cover : Cover D) (ab : Faces a b) (bc : Faces b c)
    (left : Reports D a b) (right : Reports D b c)
    (lo : offset a < offset b) (hi : offset b < offset c) :
    (∀ x, win a x = 0) ∧ (∀ x, win c x = 0) := by
  have e := left.trans right
  have l := orthogonal (fun x => win a x - win c x) (fun x => win a x - win b x)
    (fun m => (cover m).imp e.zero left.zero)
  have r := orthogonal (fun x => win a x - win c x) (fun x => win c x - win b x)
    (fun m => (cover m).imp e.zero right.symm.zero)
  unfold contrast at l r
  rw [show (fun x => phase x * ((win a x - win c x) * (win a x - win b x))) = win a
      from funext (fun x => (separated ab bc lo hi x).1)] at l
  rw [show (fun x => phase x * ((win a x - win c x) * (win c x - win b x))) = win c
      from funext (fun x => (separated ab bc lo hi x).2)] at r
  exact ⟨(sum_zero_iff (win_nonneg a)).mp l, (sum_zero_iff (win_nonneg c)).mp r⟩

end ProbeFork.Batch
