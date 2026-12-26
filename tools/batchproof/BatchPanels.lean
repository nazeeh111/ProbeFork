import BatchSharp

/-!
Realization as a set of distinct complete response words. A word has
`n` primary positions and `k` auxiliary positions. In lower examples, even
fixing every auxiliary bit and every proper subset of the primary bits
leaves identical reading counts. Hence no other n-test batch can help.
-/

namespace ProbeFork.Batch
open Bits

variable {n k : Nat} {D : Family n} {s : Bits n}

abbrev Panel (k n : Nat) := Bits k → Bits n → Bool

def entry (u : Panel k n) (tag : Bits k) : Signal n :=
  fun x => if u tag x then 1 else 0

def table (u : Panel k n) : Counts n :=
  fun x => (total (fun tag => entry u tag x)).toNat

def AllOthers (u v : Panel k n) : Prop :=
  ∀ m, ¬sub (uniform true n) m → ∀ y label,
    project m y (entry u label) = project m y (entry v label)

theorem panel_bound (u : Panel k n) : Bounded (2^k) (table u) := by
  intro x
  have le (k : Nat) (u : Panel k n) :
      total (fun tag => entry u tag x) ≤ (2 : Int)^k := by
    induction k with
    | zero =>
      change entry u nil x ≤ 1
      unfold entry
      split <;> decide
    | succ k ih =>
      have l := ih (fun tag => u (cons false tag))
      have r := ih (fun tag => u (cons true tag))
      rw [total,Int.pow_succ]
      simp only [entry] at l r ⊢
      omega
  have p := le k u
  have q : ((2^k : Nat) : Int) = (2 : Int)^k := by simp
  rw [← q] at p
  have : 0 ≤ total (fun tag => entry u tag x) := by
    apply total_nonneg
    intro tag
    unfold entry
    split <;> decide
  unfold table
  omega

theorem panel_mass (u : Panel k n) (x : Bits n) :
    mass (table u) x = total (fun tag => entry u tag x) := by
  unfold mass table
  exact Int.toNat_of_nonneg <| total_nonneg (by
    intro tag
    unfold entry
    split <;> decide)

/-- Matching at all other projections determines the two counts obtained
by omitting the leading primary detector while retaining all other bits. -/
theorem common_names {u v : Panel k (n+1)} (h : AllOthers u v)
    (label : Bits k) (y : Bits n) :
    ∃ reverse : Bool, ∀ b, u label (cons b y) = v label (cons (b ^^ reverse) y) := by
  have miss : ¬sub (uniform true (n+1)) (cons false (uniform true n)) := by
    simp [uniform,sub]
  have e := h _ miss (cons false y) label
  rw [project,project,project_full,project_full] at e
  unfold entry at e
  by_cases z : u label (cons false y) = v label (cons false y)
  · refine ⟨false, ?_⟩
    intro b
    cases b
    · exact z
    · simp only [Bool.xor_false]
      rw [z] at e
      cases p : u label (cons true y) <;> cases q : v label (cons true y) <;>
        simp [p,q] at e ⊢ <;> omega
  · refine ⟨true, ?_⟩
    intro b
    cases l : u label (cons false y) <;> cases r : v label (cons false y) <;>
      cases p : u label (cons true y) <;> cases q : v label (cons true y) <;>
      cases b <;> simp [l,r,p,q] at e z ⊢ <;> omega

/-- An orientation of the parity half assigned to one auxiliary label. -/
def side (even : Bool) (x : Bits n) :=
  decide (phase x = (if even then 1 else -1))

def flag (b : Bool) : Int := if b then 1 else 0

theorem side_equation (a b : Bool) (x : Bits n) :
    flag (side a x) - flag (side b x) = (flag a - flag b) * phase x := by
  unfold side
  rcases phase_sign x with h|h <;> cases a <;> cases b <;> rw [h] <;> decide

theorem side_other {m : Bits n} (miss : ¬sub (uniform true n) m)
    (y : Bits n) (a b : Bool) :
    project m y (fun x => flag (side a x)) = project m y (fun x => flag (side b x)) := by
  have e := project_congr m y (side_equation (n := n) a b)
  rw [project_sub,project_mul,vanish_phase miss y,Int.mul_zero] at e
  omega

/-- One extra bit. The first of the two labels is common to both settings. -/
def twins (s : Bits n) (b : Bool) : Panel 1 n
  | cons false nil, x => decide (char (flip s) x = 1)
  | cons true nil, x => side b x

theorem twins_table (s : Bits n) (b : Bool) : table (twins s b) = pair s b := by
  funext x
  simp only [table,total,entry,twins,side,pair]
  rw [← product_char s]
  rcases char_sign s x with h|h <;> rcases char_sign (flip s) x with l|l <;>
    cases b <;> rw [h,l] <;> decide

theorem twins_other (s : Bits n) (a b : Bool) : AllOthers (twins s a) (twins s b) := by
  intro m miss y tag
  cases tag with
  | cons t xs =>
    cases xs
    cases t
    · rfl
    · exact side_other miss y a b

/-- Two auxiliary bits. Three labels index parity halves.
The fourth serves the same additional rows at every setting. -/
def rivals (s : Bits n) (p : Setting) : Panel 2 n
  | cons false (cons false nil), x => side (decide (0 < smallIndex p)) x
  | cons false (cons true nil), x => side (decide (1 < smallIndex p)) x
  | cons true (cons false nil), x => side (decide (2 < smallIndex p)) x
  | cons true (cons true nil), x => decide (char s x ≠ 1)

theorem rivals_table (s : Bits n) (p : Setting) : table (rivals s p) = compact s p := by
  funext x
  simp only [table,total,entry,rivals,side,compact]
  rcases p with ⟨a,b⟩
  rcases char_sign s x with h|h <;> rcases phase_sign x with l|l <;>
    cases a <;> cases b <;> rw [h,l] <;> decide

theorem rivals_other (s : Bits n) (p q : Setting) :
    AllOthers (rivals s p) (rivals s q) := by
  intro m miss y tag
  cases tag with
  | cons t ts =>
    cases ts with
    | cons u us =>
      cases us
      cases t <;> cases u
      · exact side_other miss y (decide (0 < smallIndex p)) (decide (0 < smallIndex q))
      · exact side_other miss y (decide (1 < smallIndex p)) (decide (1 < smallIndex q))
      · exact side_other miss y (decide (2 < smallIndex p)) (decide (2 < smallIndex q))
      · rfl

end ProbeFork.Batch
