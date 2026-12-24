import Hierarchy

/-!
Fixed-test isolation of a *named* row. Agreements name sets of coordinates,
not bit strings. The ordinary menu leaves cells of size at most two because
either complete menu identifies every row.
-/

namespace ProbeFork.Rows

variable {Q R : Type} {T U : Table Q R} {rs : List R} {e : Q} {old qs : List Q}
  {x y z : R}

def Agree (T : Table Q R) (qs : List Q) (x y : R) : Prop :=
  ∀ q ∈ qs, T q x = T q y

def Isolates (T : Table Q R) (rs : List R) (qs : List Q) (x : R) : Prop :=
  ∀ y ∈ rs, Agree T qs x y → y = x

def Full (T : Table Q R) (rs : List R) (qs : List Q) : Prop :=
  ∀ x ∈ rs, Isolates T rs qs x

def Named (T U : Table Q R) (rs : List R) (menu : List Q) : Prop :=
  ∀ qs, qs.Sublist menu → ∀ x ∈ rs, Isolates T rs qs x ↔ Isolates U rs qs x

def color (T U : Table Q R) (e : Q) (x : R) : Bool :=
  T e x ^^ U e x

def Doubled (T : Table Q R) (rs : List R) (old : List Q) (x : R) : Prop :=
  ∃ y ∈ rs, y ≠ x ∧ Agree T old x y

/-- The directed pair is intentional. Reversing it gives the second color. -/
def MixedCriterion (T U : Table Q R) (rs : List R) (old : List Q) (e : Q) : Prop :=
  ∀ qs, qs.Sublist old → ∀ x ∈ rs, ∀ y ∈ rs,
    Agree T qs x y → color T U e x ≠ color T U e y →
    ∃ z ∈ rs, Agree T qs x z ∧ color T U e z = color T U e x ∧ Doubled T rs old z

theorem Agree.refl (T : Table Q R) (qs : List Q) (x : R) : Agree T qs x x :=
  fun _ _ => rfl

theorem Agree.symm (h : Agree T qs x y) : Agree T qs y x :=
  fun q hq => (h q hq).symm

theorem Agree.trans (h : Agree T qs x y) (g : Agree T qs y z) : Agree T qs x z :=
  fun q hq => (h q hq).trans (g q hq)

theorem Agree.mono (h : Agree T old x y) (hs : qs ⊆ old) : Agree T qs x y :=
  fun q hq => h q (hs hq)

theorem Agree.other (h : Agree T qs x y) (hs : Shared T U qs) : Agree U qs x y := by
  intro q hq
  rw [← hs q hq]
  exact h q hq

theorem agree_cons : Agree T (e :: qs) x y ↔ T e x = T e y ∧ Agree T qs x y := by
  simp [Agree]

theorem SharedSymm (h : Shared T U old) : Shared U T old :=
  fun q hq => (h q hq).symm

theorem shared_sub (h : Shared T U old) (hs : qs.Sublist old) : Shared T U qs :=
  fun q hq => h q (hs.subset hq)

theorem Named.symm (h : Named T U rs qs) : Named U T rs qs :=
  fun s hs x hx => (h s hs x hx).symm

theorem Isolates.not_doubled (h : Isolates T rs qs x) : ¬ Doubled T rs qs x := by
  rintro ⟨y,hy,hne,ha⟩
  exact hne (h y hy ha)

theorem isolates_or_doubled (T : Table Q R) (rs : List R) (qs : List Q) (x : R) :
    Isolates T rs qs x ∨ Doubled T rs qs x := by
  apply Classical.or_iff_not_imp_left.mpr
  intro h
  apply Classical.byContradiction
  exact fun hn => h fun y hy ha => Classical.byContradiction fun ne => hn ⟨y, hy, ne, ha⟩

theorem Full.split (f : Full T rs (e :: old)) (hx : x ∈ rs) (hy : y ∈ rs)
    (hne : y ≠ x) (ha : Agree T old x y) : T e x ≠ T e y :=
  fun hc => hne (f x hx y hy (agree_cons.mpr ⟨hc, ha⟩))

theorem color_symm (T U : Table Q R) (e : Q) (x : R) :
    color T U e x = color U T e x := Bool.xor_comm _ _

theorem equal_color (hs : Shared T U old) (f : Full T rs (e :: old))
    (g : Full U rs (e :: old)) (hx : x ∈ rs) (hy : y ∈ rs) (ha : Agree T old x y) :
    color T U e x = color T U e y := by
  by_cases h : y = x
  · rw [h]
  have ht := f.split hx hy h ha
  have hu := g.split hx hy h (ha.other hs)
  unfold color
  revert ht hu
  cases T e x <;> cases T e y <;> cases U e x <;> cases U e y <;> decide

theorem opposite_iff {a b c d : Bool} :
    (a ^^ c) ≠ (b ^^ d) ↔ (a = b ∧ c ≠ d) ∨ (a ≠ b ∧ c = d) := by
  cases a <;> cases b <;> cases c <;> cases d <;> decide

/-- The ordinary coordinates where the two endpoints coincide. -/
def common (T : Table Q R) (old : List Q) (x y : R) : List Q :=
  old.filter (fun q => T q x == T q y)

theorem common_sub (T : Table Q R) (old : List Q) (x y : R) :
    (common T old x y).Sublist old := List.filter_sublist

theorem mem_common {q : Q} :
    q ∈ common T old x y ↔ q ∈ old ∧ T q x = T q y := by
  simp [common]

theorem agree_common (T : Table Q R) (old : List Q) (x y : R) :
    Agree T (common T old x y) x y :=
  fun _ hq => (mem_common.mp hq).2

theorem common_symm (T : Table Q R) (old : List Q) (x y : R) :
    common T old x y = common T old y x := by
  apply List.filter_congr
  intro q _
  cases T q x <;> cases T q y <;> rfl

theorem Agree.sub_common (h : Agree T qs x y) (hs : qs ⊆ old) : qs ⊆ common T old x y :=
  fun q hq => mem_common.mpr ⟨hs hq, h q hq⟩

theorem common_lt (h : ¬ Agree T old x y) : (common T old x y).length < old.length := by
  have sub := common_sub T old x y
  apply Nat.lt_of_le_of_ne sub.length_le
  intro hl
  apply h
  rw [← sub.eq_of_length hl]
  exact agree_common T old x y

/-- Maximization over an inhabited predicate with a natural-number upper bound. -/
theorem maximal {A : Type} {P : A → Prop} {v : A → Nat} (n : Nat)
    (hp : ∃ a, P a) (hn : ∀ a, P a → v a ≤ n) :
    ∃ a, P a ∧ ∀ b, P b → v b ≤ v a := by
  induction n with
  | zero =>
    obtain ⟨a,ha⟩ := hp
    exact ⟨a,ha,fun b hb => Nat.le_trans (hn b hb) (Nat.zero_le _)⟩
  | succ n ih =>
    by_cases h : ∃ a, P a ∧ v a = n+1
    · obtain ⟨a,ha,he⟩ := h
      exact ⟨a,ha,fun b hb => Nat.le_trans (hn b hb) (Nat.le_of_eq he.symm)⟩
    · apply ih
      intro a ha
      have hne : v a ≠ n+1 := fun e => h ⟨a,ha,e⟩
      have := hn a ha
      omega

end ProbeFork.Rows
