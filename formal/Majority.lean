import Neighborhood

/-!
Single block of odd size 2h+1. Exactly half the assignments have at
most h ones. The outside boundary consists of exactly the assignments
with h+1 ones. Pascal's recurrence counts the latter without division.
-/

namespace ProbeFork.Robust

variable {Q : Type} [DecidableEq Q] {l r : List Q} {i : Q} {h : Nat} {x y : Word Q}

def weight (l : List Q) (x : Word Q) := (l.filter x).length
def Light (l : List Q) (h : Nat) (x : Word Q) := weight l x ≤ h

def binomial : Nat → Nat → Nat
  | 0, 0 => 1
  | 0, _+1 => 0
  | n+1, 0 => binomial n 0
  | n+1, k+1 => binomial n (k+1) + binomial n k

omit [DecidableEq Q] in
theorem weight_cons (i : Q) (l : List Q) (x : Word Q) :
    weight (i::l) x = weight l x + (if x i then 1 else 0) := by
  cases e : x i <;> simp [weight,e]

omit [DecidableEq Q] in
theorem light_local (l : List Q) (h : Nat) : Local l (Light l h) := by
  intro x y e
  unfold Light weight
  rw [List.filter_congr e]

theorem weight_skip (hi : i ∉ l) (x : Word Q) : weight l (turn x i) = weight l x := by
  unfold weight
  rw [List.filter_congr (p := turn x i) (q := x)
    (fun j hj => turn_else _ (fun e : j = i => hi (e ▸ hj)))]

theorem weight_turn (hn : l.Nodup) (hi : i ∈ l) (x : Word Q) :
    if x i then weight l (turn x i) + 1 = weight l x
    else weight l (turn x i) = weight l x + 1 := by
  induction l with
  | nil => cases hi
  | cons j js ih =>
    obtain ⟨hj,hn⟩ := List.nodup_cons.mp hn
    by_cases he : j = i
    · subst j
      rw [weight_cons,weight_cons,turn_at,weight_skip hj]
      cases x i <;> simp
    · have h := ih hn ((List.mem_cons.mp hi).resolve_left (Ne.symm he))
      rw [weight_cons,weight_cons,turn_else _ he]
      cases hx : x i <;> rw [hx] at h <;> simp only [Bool.false_eq_true,ite_false,ite_true]
        at h ⊢ <;> omega

theorem weight_level (hn : l.Nodup) (k : Nat) :
    size l (fun x => weight l x = k) = binomial l.length k := by
  induction l generalizing k with
  | nil =>
    cases k <;> simp [size,cube,count_cons,weight,binomial]
  | cons i is ih =>
    obtain ⟨hi,hn⟩ := List.nodup_cons.mp hn
    rw [size,cube,count_append,count_map,List.length_cons]
    have ha : countWhere (cube is) (fun x => weight (i::is) x = k) =
        size is (fun x => weight is x = k) := by
      apply restrict_count
      intro x hx
      simp [weight_cons,cube_zero hx hi]
    have hb : countWhere (cube is) (fun x => weight (i::is) (turn x i) = k) =
        size is (fun x => weight is x + 1 = k) := by
      apply restrict_count
      intro x hx
      simp [weight_cons,cube_zero hx hi,weight_skip hi]
    rw [ha,hb,ih hn]
    cases k with
    | zero =>
      have e : size is (fun x => weight is x + 1 = 0) = 0 := count_empty _ (by simp)
      rw [e,Nat.add_zero,binomial]
    | succ k =>
      simp only [Nat.succ.injEq]
      rw [ih hn,binomial]

def invert : List Q → Word Q → Word Q
  | [], x => x
  | i::is, x => turn (invert is x) i

theorem invert_skip (hi : i ∉ l) (x : Word Q) : invert l x i = x i := by
  induction l with
  | nil => rfl
  | cons j js ih =>
    have ne : i ≠ j := fun h => hi (List.mem_cons.mpr (.inl h))
    exact (turn_else _ ne).trans (ih (fun h => hi (List.mem_cons_of_mem j h)))

theorem invert_perm (hr : r ⊆ l) : ((cube l).map (invert r)).Perm (cube l) := by
  induction r with
  | nil => simp [invert]
  | cons i is ih =>
    have hh := ih (fun _ h => hr (List.mem_cons_of_mem _ h))
    have he : invert (i::is) = (turn · i) ∘ invert is := rfl
    rw [he,← List.map_map]
    exact (hh.map _).trans (perm_turn (hr List.mem_cons_self))

theorem invert_weight (hn : l.Nodup) (x : Word Q) :
    weight l (invert l x) + weight l x = l.length := by
  induction l with
  | nil => rfl
  | cons i is ih =>
    obtain ⟨hi,hn⟩ := List.nodup_cons.mp hn
    rw [weight_cons,weight_cons,invert,turn_at,weight_skip hi,invert_skip hi,List.length_cons]
    have hh := ih hn
    cases x i <;> simp only [Bool.not_true,Bool.not_false,Bool.false_eq_true,ite_false,ite_true]
      <;> omega

theorem majority_size (hn : l.Nodup) (hl : l.length = 2*h+1) :
    size l (Light l h) = 2^(2*h) := by
  have p := invert_perm (l := l) (r := l) (fun _ hi => hi)
  have he : size l (Light l h) = size l (fun x => ¬Light l h x) := by
    rw [size,← count_perm p,count_map]
    apply count_congr
    intro x
    have ht := invert_weight hn x
    unfold Light
    omega
  have hs : size l (fun _ => True) = size l (Light l h) + size l (fun x => ¬Light l h x) :=
    count_parts _ (fun _ => ⟨fun _ => Classical.em _,fun _ => trivial⟩) (fun _ a n => n a)
  rw [size_full,hl,Nat.pow_succ,Nat.mul_two,← he] at hs
  omega

theorem fringe_level (hn : l.Nodup) (x : Word Q) (h : Nat) :
    Fringe l (Light l h) x ↔ weight l x = h+1 := by
  constructor
  · rintro ⟨hx | ⟨i,hi,he⟩,hnx⟩
    · exact False.elim (hnx hx)
    · have ht := weight_turn hn hi x
      unfold Light at *
      split at ht <;> omega
  · intro hx
    have pos : ∃ i ∈ l, x i = true := by
      apply Classical.byContradiction
      intro he
      have hz : l.filter x = [] :=
        List.filter_eq_nil_iff.mpr (fun i hi h => he ⟨i,hi,h⟩)
      simp [weight,hz] at hx
    obtain ⟨i,hi,he⟩ := pos
    have ht := weight_turn hn hi x
    rw [ite_eq_left he] at ht
    exact ⟨.inr ⟨i,hi,by unfold Light; omega⟩,by unfold Light; omega⟩

theorem majority_fringe (hn : l.Nodup) (h : Nat) :
    size l (Fringe l (Light l h)) = binomial l.length (h+1) :=
  (count_congr _ (fun x => fringe_level hn x h)).trans (weight_level hn _)

end ProbeFork.Robust
