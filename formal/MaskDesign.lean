import PrefixCube

/-!
An arbitrary pair of prefix masks specifies the common face. Each mask
uses the final regular bit to select a parity. On prefixes, the open
neighborhood of the opposite parity becomes a closed neighborhood.
-/

namespace ProbeFork.Robust

abbrev Masks (Q : Type) := Bool → Word Q → Bool

variable {Q : Type} [DecidableEq Q] {rs : List Q} {f i j : Q} {x : Word Q}
  {p : Bool} {M : Masks Q}

namespace Mask

def arm (rs : List Q) (M : Masks Q) (f j : Q) (p : Bool) (x : Word Q) : Prop :=
  if x f then M (parity x (j::rs)) (trim rs x) = true else parity x (j::rs) = p

def near (rs : List Q) (B : Word Q → Bool) (x : Word Q) : Bool :=
  B x || rs.any (fun i => B (turn x i))

def clear (rs : List Q) (M : Masks Q) (p : Bool) (x : Word Q) : Bool :=
  !M p x && !near rs (M (!p)) x

def number (rs : List Q) (B : Word Q → Bool) : Nat := ((cube rs).filter B).length

theorem number_eq (rs : List Q) (B : Word Q → Bool) :
    number rs B = size rs (fun x => B x = true) := by
  rw [size,count_filter]
  simp [number]

omit [DecidableEq Q] in
theorem regular (c : Coordinates (f::j::rs)) (i : Q) :
    i ≠ f ↔ i ∈ j::rs := by
  have hf := (List.nodup_cons.mp c.unique).1
  exact ⟨fun h => (List.mem_cons.mp (c.all i)).resolve_left h,
    fun h e => hf (e ▸ h)⟩

theorem single (c : Coordinates (f::j::rs)) (M : Masks Q) (p : Bool) :
    Single (arm rs M f j p) (arm rs M f j (!p)) f false := by
  obtain ⟨_,hn⟩ := List.nodup_cons.mp c.unique
  constructor
  · intro x h i hi
    have he := parity_step ((regular c i).mp hi) hn x
    have hx : turn x i f = false := (turn_else _ (Ne.symm hi)).trans h
    simp only [arm,h,hx,he,Bool.false_eq_true,ite_false]
    cases parity x (j::rs) <;> cases p <;> decide
  · intro x h
    simp only [arm,h,Bool.false_eq_true,ite_false]
    cases parity x (j::rs) <;> cases p <;> decide
  · intro x h
    have he : x f = true := (opposite_bit (Ne.symm h)).symm
    simp [arm,he]

theorem common (c : Coordinates (f::j::rs)) (M : Masks Q) (p : Bool)
    (h : x f = false) :
    arm rs M f j p (turn x f) ↔ M (parity x (j::rs)) (trim rs x) = true := by
  have hf := (List.nodup_cons.mp c.unique).1
  simp [arm,h,parity_skip hf,trim_skip (flag_info c).2.1]

theorem neighbor (c : Coordinates (f::j::rs)) (M : Masks Q) (p : Bool)
    (h : x f = false) (hi : i ≠ f) :
    arm rs M f j p (turn (turn x f) i) ↔
      M (!parity x (j::rs)) (trim rs (turn x i)) = true := by
  have hx : turn x i f = false := (turn_else _ (Ne.symm hi)).trans h
  rw [turn_comm x f i,common c _ _ hx,
    parity_step ((regular c _).mp hi) (List.nodup_cons.mp c.unique).2 x]

theorem near_iff (c : Coordinates (f::j::rs)) (M : Masks Q) (p : Bool)
    (h : x f = false) : near rs (M (!parity x (j::rs))) (trim rs x) = true ↔
      ∃ i, i ≠ f ∧ arm rs M f j p (turn (turn x f) i) := by
  obtain ⟨hj,_,hn,_⟩ := flag_info c
  rw [near,Bool.or_eq_true,List.any_eq_true]
  constructor
  · rintro (he | ⟨i,hi,he⟩)
    · refine ⟨j,hj,(neighbor c M p h hj).mpr ?_⟩
      rwa [trim_skip hn]
    · have hx := (regular c i).mpr (List.mem_cons_of_mem j hi)
      refine ⟨i,hx,(neighbor c M p h hx).mpr ?_⟩
      rwa [trim_step hi]
  · rintro ⟨i,hi,he⟩
    rw [neighbor c M p h hi] at he
    rcases List.mem_cons.mp ((regular c i).mp hi) with rfl | hm
    · left; rwa [trim_skip hn] at he
    · right
      rw [trim_step hm] at he
      exact ⟨_,hm,he⟩

theorem twin_number (c : Coordinates (f::j::rs)) (M : Masks Q) (p : Bool) :
    twins (f::j::rs) (arm rs M f j p) f false = number rs (M p) := by
  rw [number_eq,← prefix_count c p]
  apply count_congr
  intro x
  unfold Twin Active
  by_cases hx : x f = false
  · rw [common c M p hx]
    by_cases hp : parity x (j::rs) = p <;> simp [arm,hx,hp]
  · simp [hx]

theorem good_iff (c : Coordinates (f::j::rs)) (M : Masks Q) (p : Bool) (x : Word Q) :
    Good (arm rs M f j p) f false x ↔
      x f = false ∧ parity x (j::rs) = p ∧ clear rs M p (trim rs x) = true := by
  by_cases hx : x f = false
  · have he : (∀ i, i ≠ f → ¬arm rs M f j p (turn (turn x f) i)) ↔
        ¬near rs (M (!parity x (j::rs))) (trim rs x) = true := by
      rw [near_iff c M p hx]
      exact ⟨fun h ⟨i,hi,hs⟩ => h i hi hs,fun h i hi hs => h ⟨i,hi,hs⟩⟩
    unfold Good Active Clear
    rw [common c M p hx,he]
    by_cases hp : parity x (j::rs) = p <;> simp [arm,hx,hp,clear]
  · simp [Good,Active,hx]

theorem good_number (c : Coordinates (f::j::rs)) (M : Masks Q) (p : Bool) :
    eligible (f::j::rs) (arm rs M f j p) f false = number rs (clear rs M p) := by
  rw [number_eq,← prefix_count c p]
  exact count_congr _ (good_iff c M p)

theorem dominance (c : Coordinates (f::j::rs)) (M : Masks Q) (p : Bool)
    (h : ∀ x ∈ cube rs, near rs (M (!p)) x = true) :
    Dominates (arm rs M f j p) f false := by
  rintro x ⟨hx,ha⟩
  have he : parity x (j::rs) = p := by simpa [arm,hx] using ha
  rw [← near_iff c _ _ hx,he]
  exact h _ (trim_mem _ _)

theorem tie (c : Coordinates (f::j::rs)) (M : Masks Q) (p : Bool)
    (h : ∃ x ∈ cube rs, M false x = true ∧ M true x = true) :
    Tie (arm rs M f j p) j := by
  obtain ⟨x,hx,he,ho⟩ := h
  obtain ⟨hj,hf,hn,_⟩ := flag_info c
  have eh := cube_zero hx hf
  refine ⟨turn x f,?_⟩
  rw [common c M p eh,neighbor c M p eh hj,trim_skip hn,trim_eq hx]
  cases parity x (j::rs) <;> exact ⟨by assumption,by assumption⟩

end Mask
end ProbeFork.Robust
