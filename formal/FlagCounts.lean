import FlagPolicy

/-!
Counts on the single-flag normal form. Twin counts come from the
doubletons of the profile omitting the flag. For a fixed regular direction
i, the two numbers of exposed endpoints agree after subtracting edges
between twins.
-/

namespace ProbeFork.Robust

variable {Q : Type} [DecidableEq Q] {xs : List Q} {S T : Support Q}
  {f i : Q} {b : Bool} {k : Nat}

def Twin (S : Support Q) (f : Q) (b : Bool) (x : Word Q) :=
  Active S f b x ∧ S (turn x f)

def Exposed (S : Support Q) (f : Q) (b : Bool) (i : Q) (x : Word Q) :=
  Active S f b x ∧ ¬ S (turn x f) ∧ S (turn (turn x f) i)

def Blocked (S : Support Q) (f : Q) (b : Bool) (x : Word Q) :=
  ∃ i, i ≠ f ∧ Exposed S f b i x

def Joined (S : Support Q) (f : Q) (b : Bool) (i : Q) (x : Word Q) :=
  Twin S f b x ∧ S (turn (turn x f) i)

noncomputable abbrev twins (xs : List Q) (S : Support Q) (f : Q) (b : Bool) :=
  size xs (Twin S f b)

noncomputable abbrev blocked (xs : List Q) (S : Support Q) (f : Q) (b : Bool) :=
  size xs (Blocked S f b)

noncomputable abbrev eligible (xs : List Q) (S : Support Q) (f : Q) (b : Bool) :=
  size xs (Good S f b)

theorem twin_orientation (c : Coordinates xs) (S : Support Q) (f : Q) (b : Bool) :
    twins xs S f b = twins xs S f (!b) := by
  apply size_toggle c f
  intro x
  unfold Twin Active
  rw [turn_at,turn_twice]
  cases x f <;> cases b <;> simp [and_comm]

theorem face_size (c : Coordinates xs) (hk : xs.length = k+1) (f : Q) (b : Bool) :
    size xs (fun x => x f = b) = 2^k := by
  have he : size xs (fun x => x f = b) = size xs (fun x => x f ≠ b) := by
    apply size_toggle c f
    intro x
    rw [turn_at]
    cases x f <;> cases b <;> decide
  have ht : size xs (fun _ => True) = size xs (fun x => x f = b) +
      size xs (fun x => x f ≠ b) := by
    apply count_parts
    · exact fun x => ⟨fun _ => Classical.em _,fun _ => trivial⟩
    · exact fun _ h hn => hn h
  have h := count_all (cube xs) (p := fun _ => True) (fun _ => trivial)
  rw [cube_length,hk,Nat.pow_succ,Nat.mul_two] at h
  rw [← he] at ht
  unfold size at *
  omega

theorem Face.active_size (a : Face S f b) (c : Coordinates xs) (hl : 3 ≤ xs.length)
    (hk : xs.length = k+1) : size xs (Active S f b) = 2^(k-1) := by
  obtain ⟨i,_,hi,_,_⟩ := c.two_away f hl
  have he : size xs (Active S f b) = size xs (fun x => x f = b ∧ ¬S x) := by
    apply size_toggle c i
    intro x
    unfold Active
    rw [turn_else _ (Ne.symm hi)]
    by_cases hx : x f = b
    · rw [a x hx i hi]
    · simp [hx]
  have ht := count_split (cube xs) (fun x => x f = b) S
  have hp := face_size c hk f b
  have hn : 2^k = 2^(k-1) + 2^(k-1) := by
    have := Nat.pow_succ 2 (k-1)
    rw [show (k-1).succ = k by omega,Nat.mul_two] at this
    exact this
  unfold size Active at *
  omega

theorem Single.support_size (s : Single S T f b) (c : Coordinates xs) :
    size xs S = size xs (Active S f b) + (twins xs S f b + twins xs T f b) := by
  have he : size xs (fun x => x f ≠ b ∧ S x) =
      size xs (fun x => x f = b ∧ S (turn x f)) := by
    apply size_toggle c f
    intro x
    rw [turn_at]
    cases x f <;> cases b <;> simp
  have hh : size xs (fun x => x f = b ∧ S (turn x f)) =
      twins xs S f b + twins xs T f b := by
    apply count_parts
    · intro x
      by_cases hx : x f = b
      · have hn : turn x f f ≠ b := by simp [hx]
        unfold Twin Active
        rw [s.switch x hx,s.common _ hn]
        by_cases h : S x <;> simp [hx,h]
      · simp [Twin,Active,hx]
    · exact fun x hx hy => (s.switch _ hx.1.1).mp hy.1.2 hx.1.2
  rw [← hh,← he]
  apply count_parts
  · intro x
    by_cases h : x f = b <;> simp [Active,h]
  · exact fun _ h n => n.1 h.1

/-- The count R−t−y, written without truncated subtraction. -/
theorem partition_single (xs : List Q) (S : Support Q) (f : Q) (b : Bool) :
    size xs (Active S f b) = twins xs S f b +
      (eligible xs S f b + blocked xs S f b) := by
  let rest : Support Q := fun x => Active S f b x ∧ ¬ S (turn x f)
  have hp : size xs rest = eligible xs S f b + blocked xs S f b := by
    apply count_parts
    · intro x
      constructor
      · rintro ⟨ha,hn⟩
        by_cases h : ∃ i, i ≠ f ∧ S (turn (turn x f) i)
        · obtain ⟨i,hi,hs⟩ := h
          exact .inr ⟨i,hi,ha,hn,hs⟩
        · exact .inl ⟨ha,hn,fun i hi hs => h ⟨i,hi,hs⟩⟩
      · rintro (⟨ha,hn,_⟩ | ⟨_,_,ha,hn,_⟩) <;> exact ⟨ha,hn⟩
    · rintro x hx ⟨i,hi,_,_,hn⟩
      exact hx.2.2 i hi hn
  rw [← hp]
  exact count_split _ _ _

theorem Single.other_active (s : Single S T f b) (hi : i ≠ f) (x : Word Q) :
    Active T f b (turn x i) ↔ Active S f b x := by
  unfold Active
  rw [turn_else _ (Ne.symm hi)]
  by_cases hx : x f = b
  · have hh : turn x i f = b := (turn_else _ (Ne.symm hi)).trans hx
    rw [s.switch _ hh,s.face _ hx i hi]
    simp
  · simp [hx]

theorem Single.other_twin (s : Single S T f b) (hi : i ≠ f) (x : Word Q) :
    Twin T f b (turn x i) ↔ Active S f b x ∧ S (turn (turn x f) i) := by
  unfold Twin
  rw [s.other_active hi,turn_comm x i f]
  by_cases ha : Active S f b x
  · rw [s.common _ (ha.not_neighbor hi)]
  · simp [ha]

theorem Single.joined (s : Single S T f b) (c : Coordinates xs) (hi : i ≠ f) :
    size xs (Joined T f b i) = size xs (Joined S f b i) := by
  apply size_toggle c i
  intro x
  unfold Joined
  rw [s.other_twin hi,turn_comm x i f,turn_twice]
  unfold Twin
  by_cases ha : Active S f b x
  · rw [s.common _ ha.not_twin]
    simp [ha,and_comm]
  · simp [ha]

theorem Single.edges (s : Single S T f b) (c : Coordinates xs) (hi : i ≠ f) :
    twins xs T f b = size xs (Joined S f b i) + size xs (Exposed S f b i) := by
  rw [twins,size_turn c i (Twin T f b)]
  apply count_parts
  · intro x
    rw [s.other_twin hi]
    by_cases ha : S (turn x f) <;> simp [Joined,Twin,Exposed,ha]
  · exact fun _ h n => n.2.1 h.1.2

theorem Single.equal_exposed (s : Single S T f b) (c : Coordinates xs) (hi : i ≠ f)
    (e : twins xs S f b = twins xs T f b) :
    size xs (Exposed S f b i) = size xs (Exposed T f b i) := by
  have ht := s.symm.edges c hi
  rw [s.joined c hi] at ht
  have hs := s.edges c hi
  omega

theorem Single.exposure_bound (s : Single S T f b) (c : Coordinates xs)
    (e : twins xs S f b = twins xs T f b) (hk : xs.length = k+1) :
    blocked xs T f b ≤ k * blocked xs S f b ∧ blocked xs T f b ≤ k * twins xs S f b := by
  have len : (xs.erase f).length = k := by rw [List.length_erase_of_mem (c.all f)]; omega
  have aux : ∀ n, (∀ i, i ≠ f → size xs (Exposed T f b i) ≤ n) →
      blocked xs T f b ≤ k * n := by
    intro n h
    rw [← len]
    apply count_cover (q := Exposed T f b)
    · exact fun i hi => h i (c.unique.mem_erase_iff.mp hi).1
    · rintro x ⟨i,hi,hx⟩
      exact ⟨i,c.unique.mem_erase_iff.mpr ⟨hi,c.all i⟩,hx⟩
  constructor
  · apply aux
    intro i hi
    rw [← s.equal_exposed c hi e]
    exact count_le _ (fun _ h => ⟨i,hi,h⟩)
  · apply aux
    intro i hi
    rw [s.symm.edges c hi]
    exact Nat.le_add_left _ _

end ProbeFork.Robust
