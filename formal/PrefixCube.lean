import FlagAlignment

/-!
A prefix retains the regular bits other than the changed test j. The
flag f and j are placed first in the menu to simplify cube enumeration.
Deleting them recovers a cube with one representative per parity class
and prefix.
-/

namespace ProbeFork.Robust

variable {Q : Type} [DecidableEq Q] {rs : List Q} {f i j : Q} {x y : Word Q}

def parity (x : Word Q) : List Q → Bool
  | [] => false
  | i :: is => x i ^^ parity x is

def trim (rs : List Q) (x : Word Q) : Word Q := fun i => if i ∈ rs then x i else false

theorem trim_mem (rs : List Q) (x : Word Q) : trim rs x ∈ cube rs :=
  mem_cube fun _ h => by simp [trim,h]

theorem trim_eq (h : x ∈ cube rs) : trim rs x = x := by
  funext i
  by_cases hi : i ∈ rs
  · simp [trim,hi]
  · simp [trim,hi,cube_zero h hi]

theorem trim_skip (h : i ∉ rs) (x : Word Q) : trim rs (turn x i) = trim rs x := by
  funext j
  by_cases hj : j ∈ rs
  · have ne : j ≠ i := fun e => h (e ▸ hj)
    simp [trim,hj,ne]
  · simp [trim,hj]

theorem trim_step (h : i ∈ rs) (x : Word Q) :
    trim rs (turn x i) = turn (trim rs x) i := by
  funext j
  by_cases he : j = i
  · subst j; simp [trim,h]
  · simp [trim,he,turn]

theorem parity_skip (h : i ∉ rs) (x : Word Q) :
    parity (turn x i) rs = parity x rs := by
  induction rs with
  | nil => rfl
  | cons j js ih =>
    have he : j ≠ i := fun e => h (List.mem_cons.mpr (.inl e.symm))
    have ht : i ∉ js := fun hi => h (List.mem_cons_of_mem _ hi)
    rw [parity,parity,turn_else _ he,ih ht]

theorem parity_step (h : i ∈ rs) (hn : rs.Nodup) (x : Word Q) :
    parity (turn x i) rs = !parity x rs := by
  induction rs with
  | nil => cases h
  | cons j js ih =>
    obtain ⟨hj,hn⟩ := List.nodup_cons.mp hn
    rw [parity,parity]
    by_cases e : j = i
    · subst j
      rw [turn_at,parity_skip hj]
      cases x i <;> cases parity x js <;> decide
    · rw [turn_else _ e,ih ((List.mem_cons.mp h).resolve_left (Ne.symm e)) hn,Bool.xor_not]

theorem restrict_count {α : Type} {l : List α} {p q : α → Prop}
    (h : ∀ x ∈ l, p x ↔ q x) : countWhere l p = countWhere l q := by
  unfold countWhere
  congr 1
  apply List.filter_congr
  intro a ha
  apply Bool.eq_iff_iff.mpr
  simp [h a ha]

theorem count_append {α : Type} (l r : List α) (p : α → Prop) :
    countWhere (l ++ r) p = countWhere l p + countWhere r p := by
  unfold countWhere
  rw [List.filter_append,List.length_append]

theorem count_zero_face (hn : f ∉ rs) (p : Support Q) :
    size (f :: rs) (fun x => x f = false ∧ p x) = size rs p := by
  rw [size,cube,count_append,count_map]
  have ha : countWhere (cube rs) (fun x => x f = false ∧ p x) = size rs p :=
    restrict_count (fun x hx => by simp [cube_zero hx hn])
  have hb : countWhere (cube rs) (fun x => turn x f f = false ∧ p (turn x f)) = 0 := by
    rw [restrict_count (q := fun _ => False) (fun x hx => by simp [cube_zero hx hn])]
    exact count_empty _ (fun _ => id)
  rw [ha,hb,Nat.add_zero]

theorem prefix_count (c : Coordinates (f::j::rs)) (b : Bool) (p : Support Q) :
    size (f::j::rs) (fun x => x f = false ∧ parity x (j::rs) = b ∧ p (trim rs x)) =
      size rs p := by
  obtain ⟨hf,hn⟩ := List.nodup_cons.mp c.unique
  have hj := (List.nodup_cons.mp hn).1
  rw [count_zero_face hf,size,cube,count_append,count_map]
  let hit : Support Q := fun x => parity x (j::rs) = b
  have ha : countWhere (cube rs) (fun x => parity x (j::rs) = b ∧ p (trim rs x)) =
      countWhere (cube rs) (fun x => p x ∧ hit x) := by
    apply restrict_count
    intro x hx
    rw [trim_eq hx]
    exact and_comm
  have hb : countWhere (cube rs)
      (fun x => parity (turn x j) (j::rs) = b ∧ p (trim rs (turn x j))) =
      countWhere (cube rs) (fun x => p x ∧ ¬ hit x) := by
    apply restrict_count
    intro x hx
    rw [trim_skip hj,trim_eq hx,parity_step List.mem_cons_self hn]
    unfold hit
    cases parity x (j::rs) <;> cases b <;> simp
  rw [ha,hb]
  exact (count_split _ _ _).symm

omit [DecidableEq Q] in
theorem flag_info (c : Coordinates (f::j::rs)) : j ≠ f ∧ f ∉ rs ∧ j ∉ rs ∧ rs.Nodup := by
  obtain ⟨hf,hn⟩ := List.nodup_cons.mp c.unique
  obtain ⟨hj,hr⟩ := List.nodup_cons.mp hn
  exact ⟨fun e => hf (List.mem_cons.mpr (.inl e.symm)),fun h => hf (List.mem_cons_of_mem j h),
    hj,hr⟩

end ProbeFork.Robust
