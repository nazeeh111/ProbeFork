import BatchSigns

/-!
The local coding problem. For one batch, the controller knows the count
margins on its faces and some winner margins. It must recover the number
of winners in each face cell. Two bits always suffice. A missing winner
face can force at least one bit even if every other face is supplied.
-/

namespace ProbeFork.Batch
open Bits

variable {n : Nat} {D : Family n} {a b : Counts n}

structure Compatible (D : Family n) (a b : Counts n) : Prop where
  counts : Faces a b
  reports : Reports D a b

theorem self_compatible (D : Family n) (t : Counts n) : Compatible D t t :=
  ⟨fun _ _ _ => rfl, fun _ _ _ => rfl⟩

theorem Compatible.reportsBetween {c : Counts n} (ab : Compatible D a b)
    (ac : Compatible D a c) : Reports D b c :=
  ab.reports.symm.trans ac.reports

theorem Compatible.facesBetween {c : Counts n} (ab : Compatible D a b)
    (ac : Compatible D a c) : Faces b c :=
  ab.counts.symm.trans ac.counts

/-- Send one symbol from `Message`. The code is allowed to depend on the
common reports, here presented by an arbitrary compatible completion.
Equal symbols must force equal yields on all candidate final choices. -/
def Sufficient (D : Family n) (Message : Type) : Prop :=
  ∀ anchor : Counts n, ∃ send : Counts n → Message,
    ∀ a b, Compatible D anchor a → Compatible D anchor b →
      send a = send b → SameYield a b

theorem two_suffice (nonempty : ∃ m, D m) : Sufficient D (Bool × Bool) := by
  intro _
  refine ⟨two,?_⟩
  intro a b ca cb answer
  exact same_yield_of_pattern <| two_bits (ca.facesBetween cb)
    ((ca.reportsBetween cb).totals nonempty) answer

theorem one_suffices (cover : Cover D) : Sufficient D Bool := by
  intro anchor
  refine ⟨one anchor,?_⟩
  intro a b ca cb answer
  exact same_yield_of_pattern <|
    one_bit cover ca.counts cb.counts ca.reports cb.reports answer

theorem half_suffices (r : Nat) (lo : n / 2 ≤ r) (hi : r ≤ n) :
    Sufficient (n := n) (fun m => weight m = r) Bool :=
  one_suffices (half_cover r lo hi)

theorem zero_suffices (all : ∀ m, Face m → Provided D m) : Sufficient D Unit := by
  intro _
  refine ⟨fun _ => (), ?_⟩
  intro a b ca cb _
  exact zero_bits all (ca.reportsBetween cb)

/-- A displacement at most two on every cell suffices to represent
two competing last-action reports. -/
def pair (s : Bits n) (b : Bool) : Counts n := fun x =>
  if char s x = 1 then
    if b then (1 + phase x).toNat else 1
  else
    if b then 1 else (1 - phase x).toNat

theorem pair_bound (s x : Bits n) (b : Bool) : pair s b x ≤ 2 := by
  unfold pair
  rcases phase_sign x with h|h <;> split <;> cases b <;> simp [h]

theorem pair_counts (s x : Bits n) :
    mass (pair s true) x - mass (pair s false) x = phase x := by
  unfold mass pair
  rcases phase_sign x with h|h <;> split <;> simp [h]

theorem pair_wins (s x : Bits n) :
    win (pair s false) x - win (pair s true) x = char s x := by
  rcases phase_sign x with h|h <;> rcases char_sign s x with e|e <;>
    simp [win, pair, h, e]

theorem pair_compatible (s : Bits n) (missing : ¬ Provided D s) :
    Compatible D (pair s false) (pair s true) := by
  constructor
  · intro m hm y
    have e := project_congr m y (pair_counts s)
    rw [project_sub,vanish_face hm y] at e
    omega
  · intro m hm y
    have e := project_congr m y (pair_wins s)
    have absent : ¬ sub s m := fun h => missing ⟨m,hm,h⟩
    rw [project_sub,vanish_char absent y] at e
    omega

theorem pair_yields {s : Bits n} (face : Face s) :
    ¬ SameYield (pair s false) (pair s true) := by
  intro same
  have e := project_congr s (uniform false n) (pair_wins s)
  rw [project_sub, same s face, projected_char] at e
  have := project_constant s (uniform false n)
  omega

theorem no_zero {s : Bits n} (face : Face s) (missing : ¬ Provided D s) :
    ¬ Sufficient D Unit := by
  intro code
  obtain ⟨send,h⟩ := code (pair s false)
  exact pair_yields face <|
    h _ _ (self_compatible _ _) (pair_compatible s missing) (Subsingleton.elim _ _)

theorem zero_iff (D : Family n) : Sufficient D Unit ↔ ∀ m, Face m → Provided D m := by
  constructor
  · intro ok m hm
    exact Classical.byContradiction fun h => no_zero hm h ok
  · exact zero_suffices

end ProbeFork.Batch
