import Blocks

/-!
The signs of the block majorities partition the prefix cube into
classes. All classes have the same size and the same neighborhood size.
An anchor word specifies a class, so no ordering of the classes is needed.
-/

namespace ProbeFork.Robust

variable {Q : Type} [DecidableEq Q] {bs : List (List Q)} {l slack : List Q}
  {x y z : Word Q} {h : Nat}

def Side (l : List Q) (h : Nat) (x y : Word Q) := Light l h x ↔ Light l h y

def Pattern : List (List Q) → Nat → Word Q → Support Q
  | [], _, _, _ => True
  | b::rest, h, x, y => Side b h x y ∧ Pattern rest h x y

omit [DecidableEq Q] in
theorem pattern_self (bs : List (List Q)) (h : Nat) (x : Word Q) : Pattern bs h x x := by
  induction bs with
  | nil => trivial
  | cons _ _ ih => exact ⟨Iff.rfl,ih⟩

omit [DecidableEq Q] in
theorem Pattern.symm (hxy : Pattern bs h x y) : Pattern bs h y x := by
  induction bs with
  | nil => trivial
  | cons _ _ ih => exact ⟨Iff.symm hxy.1,ih hxy.2⟩

omit [DecidableEq Q] in
theorem Pattern.trans (hxy : Pattern bs h x y) (hyz : Pattern bs h y z) : Pattern bs h x z := by
  induction bs with
  | nil => trivial
  | cons _ _ ih => exact ⟨Iff.trans hxy.1 hyz.1,ih hxy.2 hyz.2⟩

omit [DecidableEq Q] in
theorem side_local (l : List Q) (h : Nat) (x : Word Q) : Local l (Side l h x) := by
  intro y z e
  unfold Side
  rw [light_local l h _ _ e]

omit [DecidableEq Q] in
theorem pattern_local (bs : List (List Q)) (slack : List Q) (h : Nat) (x : Word Q) :
    Local (area bs slack) (Pattern bs h x) := by
  induction bs with
  | nil => exact fun _ _ _ => Iff.rfl
  | cons l ls ih =>
    rw [area_cons]
    intro y z e
    have hl := side_local l h x y z (fun _ he => e _ (List.mem_append.mpr (.inl he)))
    have hr := ih y z (fun _ he => e _ (List.mem_append.mpr (.inr he)))
    exact and_congr hl hr

theorem invert_turn (l : List Q) (y : Word Q) (i : Q) :
    turn (invert l y) i = invert l (turn y i) := by
  induction l with
  | nil => rfl
  | cons j js ih => rw [invert,invert,turn_comm _ j i,ih]

theorem side_counts (hn : l.Nodup) (hl : l.length = 2*h+1) (x : Word Q) :
    size l (Side l h x) = 2^(2*h) ∧
    size l (Fringe l (Side l h x)) = binomial (2*h+1) (h+1) := by
  have hp := majority_size hn hl
  have hq := majority_fringe hn h
  rw [hl] at hq
  by_cases hx : Light l h x
  · have he : Side l h x = Light l h :=
      by funext y; simp [Side,hx]
    rw [he]
    exact ⟨hp,hq⟩
  · have he : ∀ y, Side l h x (invert l y) ↔ Light l h y := by
      intro y
      have wt := invert_weight hn y
      unfold Side
      simp [hx]
      unfold Light
      omega
    have hv := invert_perm (l := l) (r := l) (fun _ hi => hi)
    constructor
    · rw [← hp,size,← count_perm hv,count_map]
      exact count_congr _ he
    · rw [← hq,size,← count_perm hv,count_map]
      apply count_congr
      intro y
      simp only [Fringe,Closed,invert_turn,he]

theorem pattern_counts (hn : (area bs slack).Nodup) (hl : Blocks bs h) (x : Word Q) :
    let S := Pattern bs h x
    let l := area bs slack
    size l S * 2^bs.length = 2^l.length ∧
    2^(2*h) * size l (Closed l S) =
      (2^(2*h) + bs.length * binomial (2*h+1) (h+1)) * size l S := by
  dsimp only
  induction bs with
  | nil =>
    have eq : Closed slack (Pattern ([] : List (List Q)) h x) = Pattern [] h x :=
      funext fun _ => propext ⟨fun _ => trivial,fun e => .inl e⟩
    change size slack (Pattern [] h x) * 2^0 = _ ∧
      2^(2*h) * size slack (Closed slack (Pattern [] h x)) =
      (2^(2*h) + 0 * _) * size slack (Pattern [] h x)
    rw [eq,Nat.zero_mul,Nat.add_zero,Nat.pow_zero,Nat.mul_one]
    exact ⟨size_full _,rfl⟩
  | cons l ls ih =>
    rw [area_cons] at hn ⊢
    obtain ⟨ha,hb,_⟩ := List.nodup_append.mp hn
    have len := hl _ List.mem_cons_self
    obtain ⟨mass,edge⟩ := ih hb (fun b hm => hl b (List.mem_cons_of_mem _ hm))
    obtain ⟨m,e⟩ := side_counts ha len x
    have hp := side_local l h x
    have hq := pattern_local ls slack h x
    rw [show Pattern (l::ls) h x = (fun y => Side l h x y ∧ Pattern ls h x y) from rfl,
      closed_product hn hp hq,independent hn hp hq,m,e,List.length_cons]
    constructor
    · rw [Nat.pow_succ,List.length_append,Nat.pow_add,len,Nat.pow_succ,← mass]
      simp only [Nat.mul_assoc,Nat.mul_comm,Nat.mul_left_comm]
    · rw [Nat.mul_add,edge]
      have aux : ∀ a b n m : Nat,
          a * ((a+n*b)*m) + a*(b*m) = (a+(n+1)*b)*(a*m) := by
        intro a b n m
        rw [Nat.succ_mul,← Nat.add_assoc,Nat.add_mul (a+n*b) b (a*m),
          Nat.mul_left_comm a (a+n*b),Nat.mul_left_comm a b]
      exact aux _ _ _ _

end ProbeFork.Robust
