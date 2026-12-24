import Minimum

/-!
The controller knows both public tables. A raw policy is one test tree.
A forecast policy may first disagree between arms when their displays
differ. After that event its memory distinguishes the arms permanently.
Each score uses the trusted reader of the actual arm at the stop.
-/

namespace ProbeFork.Feedback

open Tree

inductive View where
  | raw
  | mask
  | counts
  | known

variable {Q R : Type}

/-- A mask reports just whether a test can split its current cell. -/
abbrev Splits (T : Table Q R) (xs : List R) (q : Q) : Prop :=
  0 < (keep T xs q false).length ∧ 0 < (keep T xs q true).length

def SameMask (T U : Table Q R) (xs ys : List R) (menu : List Q) : Prop :=
  ∀ q ∈ menu, Splits T xs q ↔ Splits U ys q

/-- Equality of the two answer counts for every unused test. -/
def SameForecast (T U : Table Q R) (xs ys : List R) (menu : List Q) : Prop :=
  ∀ q ∈ menu, ∀ i : Bool, (keep T xs q i).length = (keep U ys q i).length

/-- The current display, by itself, cannot distinguish the settings. -/
def Blind (v : View) (T U : Table Q R) (xs ys : List R) (menu : List Q) : Prop :=
  match v with
  | .raw => True
  | .mask => SameMask T U xs ys menu
  | .counts => SameForecast T U xs ys menu
  | .known => False

instance (v : View) (T U : Table Q R) (xs ys : List R) (menu : List Q) :
    Decidable (Blind v T U xs ys menu) := by
  cases v <;> simp only [Blind, SameMask, SameForecast] <;> infer_instance

variable [DecidableEq Q]

/-- Two legal trees run on their own arms. When no preceding display
has distinguished the arms, they must still choose a common action,
unless this very display distinguishes them. -/
inductive Allowed (v : View) (T U : Table Q R) :
    List R → List R → List Q → Nat → Tree Q → Tree Q → Prop where
  | stop {xs ys qs b} : Allowed v T U xs ys qs b stop stop
  | ask {xs ys qs b q l₀ l₁ r₀ r₁} (hq : q ∈ qs)
      (zero : Allowed v T U (keep T xs q false) (keep U ys q false) (qs.erase q) b l₀ r₀)
      (one : Allowed v T U (keep T xs q true) (keep U ys q true) (qs.erase q) b l₁ r₁) :
      Allowed v T U xs ys qs (b+1) (ask q l₀ l₁) (ask q r₀ r₁)
  | reveal {xs ys qs b t u} (seen : ¬ Blind v T U xs ys qs)
      (left : Fits qs b t) (right : Fits qs b u) :
      Allowed v T U xs ys qs b t u

variable {v : View} {T U : Table Q R} {xs ys : List R} {menu : List Q}
  {b : Nat} {t u : Tree Q}

theorem Allowed.fits (h : Allowed v T U xs ys menu b t u) :
    Fits menu b t ∧ Fits menu b u := by
  induction h with
  | stop => exact ⟨.stop,.stop⟩
  | ask hq _ _ il ir => exact ⟨.ask hq il.1 ir.1,.ask hq il.2 ir.2⟩
  | reveal _ left right => exact ⟨left,right⟩

theorem common (v : View) (T U : Table Q R) (xs ys : List R)
    (ht : Fits menu b t) : Allowed v T U xs ys menu b t t := by
  induction ht generalizing xs ys with
  | stop => exact .stop
  | ask hq _ _ il ir => exact .ask hq (il _ _) (ir _ _)

theorem raw_iff : Allowed .raw T U xs ys menu b t u ↔ Fits menu b t ∧ u = t := by
  constructor
  · intro h
    refine ⟨h.fits.1,?_⟩
    induction h with
    | stop => rfl
    | ask _ _ _ il ir => rw [il,ir]
    | reveal seen _ _ => exact False.elim (seen trivial)
  · rintro ⟨ht,rfl⟩
    exact common _ _ _ _ _ ht

theorem Allowed.of_mask (h : Allowed .mask T U xs ys menu b t u) :
    Allowed .counts T U xs ys menu b t u := by
  induction h with
  | stop => exact .stop
  | ask hq _ _ il ir => exact .ask hq il ir
  | reveal seen left right =>
    refine .reveal (fun equal => seen ?_) left right
    intro q hq
    unfold Splits
    rw [equal q hq false,equal q hq true]

/-- The recursion counts successes over both arms without normalization. -/
def value (v : View) (T U : Table Q R) (xs ys : List R) (menu : List Q) : Nat → Nat
  | 0 => singleton xs + singleton ys
  | b+1 =>
    if Blind v T U xs ys menu then
      best (singleton xs + singleton ys) (fun q =>
        value v T U (keep T xs q false) (keep U ys q false) (menu.erase q) b +
        value v T U (keep T xs q true) (keep U ys q true) (menu.erase q) b) menu
    else bellman T xs menu (b+1) + bellman U ys menu (b+1)

/-- Remaining budget b after the common opening q. -/
def opening (v : View) (T U : Table Q R) (xs ys : List R) (menu : List Q)
    (b : Nat) (q : Q) : Nat :=
  value v T U (keep T xs q false) (keep U ys q false) (menu.erase q) b +
  value v T U (keep T xs q true) (keep U ys q true) (menu.erase q) b

theorem value_blind (h : Blind v T U xs ys menu) (b : Nat) :
    value v T U xs ys menu (b+1) =
      best (singleton xs + singleton ys) (opening v T U xs ys menu b) menu := by
  rw [value, ite_eq_left h]
  rfl

theorem value_reveal (h : ¬ Blind v T U xs ys menu) (b : Nat) :
    value v T U xs ys menu b = bellman T xs menu b + bellman U ys menu b := by
  cases b with
  | zero => rfl
  | succ b => rw [value, ite_eq_right h]

theorem value_known (T U : Table Q R) (xs ys : List R) (menu : List Q) (b : Nat) :
    value .known T U xs ys menu b = bellman T xs menu b + bellman U ys menu b :=
  value_reveal (v := .known) (fun h => h) b

theorem attained (v : View) (T U : Table Q R) (xs ys : List R) (menu : List Q) (b : Nat) :
    ∃ t u, Allowed v T U xs ys menu b t u ∧
      score T xs t + score U ys u = value v T U xs ys menu b := by
  induction b generalizing xs ys menu with
  | zero => exact ⟨stop,stop,.stop,rfl⟩
  | succ b ih =>
    by_cases h : Blind v T U xs ys menu
    · rw [value_blind h]
      rcases best_cases (singleton xs + singleton ys) (opening v T U xs ys menu b) menu with
        stopHere | ⟨q,hq,top⟩
      · exact ⟨stop,stop,.stop,stopHere.symm⟩
      obtain ⟨l₀,r₀,h₀,e₀⟩ := ih (keep T xs q false) (keep U ys q false) (menu.erase q)
      obtain ⟨l₁,r₁,h₁,e₁⟩ := ih (keep T xs q true) (keep U ys q true) (menu.erase q)
      refine ⟨_,_,.ask hq h₀ h₁,?_⟩
      rw [score, score, top, opening]
      omega
    · obtain ⟨t,ht,et⟩ := bellman_attained T xs menu (b+1)
      obtain ⟨u,hu,eu⟩ := bellman_attained U ys menu (b+1)
      exact ⟨t,u,.reveal h ht hu,by rw [et,eu,value_reveal h]⟩

theorem le_informed (v : View) (T U : Table Q R) (xs ys : List R) (menu : List Q) (b : Nat) :
    value v T U xs ys menu b ≤ bellman T xs menu b + bellman U ys menu b := by
  obtain ⟨_,_,h,top⟩ := attained v T U xs ys menu b
  rw [← top]
  exact Nat.add_le_add (score_le _ _ h.fits.1) (score_le _ _ h.fits.2)

theorem opening_le (v : View) (T U : Table Q R) (xs ys : List R)
    (b : Nat) {q : Q} (hq : q ∈ menu) :
    opening v T U xs ys menu b q ≤ value v T U xs ys menu (b+1) := by
  by_cases h : Blind v T U xs ys menu
  · rw [value_blind h]
    exact le_best hq _ _
  rw [value_reveal h, bellman_succ, bellman_succ]
  apply Nat.le_trans _ (Nat.add_le_add (le_best hq _ _) (le_best hq _ _))
  have side (i : Bool) :=
    le_informed v T U (keep T xs q i) (keep U ys q i) (menu.erase q) b
  have lo := side false
  have hi := side true
  unfold opening forced
  omega

theorem Allowed.le_value (h : Allowed v T U xs ys menu b t u) :
    score T xs t + score U ys u ≤ value v T U xs ys menu b := by
  induction h with
  | @stop xs ys qs b =>
    cases b with
    | zero => exact Nat.le_refl _
    | succ b =>
      by_cases seen : Blind v T U xs ys qs
      · rw [value_blind seen]
        exact base_le_best _ _ _
      rw [value_reveal seen]
      exact Nat.add_le_add (score_le _ _ .stop) (score_le _ _ .stop)
  | ask hq _ _ il ir =>
    rw [score,score]
    apply Nat.le_trans _ (opening_le _ _ _ _ _ _ hq)
    unfold opening
    omega
  | reveal seen left right =>
    rw [value_reveal seen]
    exact Nat.add_le_add (score_le _ _ left) (score_le _ _ right)

/-- If a disclosure would help, both arms must still have survivors. -/
theorem active (h : value v T U xs ys menu b ≠ bellman T xs menu b + bellman U ys menu b) :
    Blind v T U xs ys menu ∧ 0 < xs.length ∧ 0 < ys.length := by
  have le := le_informed v T U xs ys menu b
  obtain ⟨t,ht,et⟩ := bellman_attained T xs menu b
  obtain ⟨u,hu,eu⟩ := bellman_attained U ys menu b
  have left := (common v T U xs ys ht).le_value
  have right := (common v T U xs ys hu).le_value
  have sizeT := bellman_le_rows T xs menu b
  have sizeU := bellman_le_rows U ys menu b
  refine ⟨?_,by omega,by omega⟩
  by_cases seen : Blind v T U xs ys menu
  · exact seen
  · exact False.elim (h (value_reveal seen b))

/-- In particular the raw optimum uses a single adaptive policy with stops. -/
theorem raw_exact (T U : Table Q R) (xs ys : List R) (menu : List Q) (b : Nat) :
    let n := value .raw T U xs ys menu b
    (∀ t, Fits menu b t → score T xs t + score U ys t ≤ n) ∧
    (∃ t, Fits menu b t ∧ score T xs t + score U ys t = n) := by
  obtain ⟨t,u,h,top⟩ := attained .raw T U xs ys menu b
  obtain ⟨ht,eq⟩ := raw_iff.mp h
  subst u
  exact ⟨fun _ fit => (common _ _ _ _ _ fit).le_value, t, ht, top⟩

theorem sandwich (T U : Table Q R) (xs ys : List R) (menu : List Q) (b : Nat) :
    value .raw T U xs ys menu b ≤ value .counts T U xs ys menu b ∧
    value .counts T U xs ys menu b ≤ value .known T U xs ys menu b := by
  obtain ⟨t,ht,eq⟩ := (raw_exact T U xs ys menu b).2
  rw [← eq,value_known]
  exact ⟨(common _ _ _ _ _ ht).le_value, le_informed _ _ _ _ _ _ _⟩

theorem ordered (T U : Table Q R) (xs ys : List R) (menu : List Q) (b : Nat) :
    value .raw T U xs ys menu b ≤ value .mask T U xs ys menu b ∧
    value .mask T U xs ys menu b ≤ value .counts T U xs ys menu b ∧
    value .counts T U xs ys menu b ≤ value .known T U xs ys menu b := by
  obtain ⟨t,ht,eq⟩ := (raw_exact T U xs ys menu b).2
  obtain ⟨_,_,legal,top⟩ := attained .mask T U xs ys menu b
  exact ⟨eq ▸ (common .mask T U xs ys ht).le_value, top ▸ legal.of_mask.le_value,
    (sandwich T U xs ys menu b).2⟩

end ProbeFork.Feedback
