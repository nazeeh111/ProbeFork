import Majority

/-!
Exact size of a product of majority constraints and its closed
neighborhood. Blocks all have size 2h+1. The slack list is unrestricted.
-/

namespace ProbeFork.Robust

variable {Q : Type} [DecidableEq Q] {bs : List (List Q)} {slack : List Q} {h : Nat}

def area (bs : List (List Q)) (slack : List Q) := bs.flatten ++ slack

def Group : List (List Q) → Nat → Support Q
  | [], _, _ => True
  | l :: ls, h, x => Light l h x ∧ Group ls h x

def Blocks (bs : List (List Q)) (h : Nat) := ∀ l ∈ bs, l.length = 2*h+1

omit [DecidableEq Q] in
theorem area_cons (l : List Q) (bs : List (List Q)) (slack : List Q) :
    area (l::bs) slack = l ++ area bs slack := by simp [area]

omit [DecidableEq Q] in
theorem group_local (bs : List (List Q)) (slack : List Q) (h : Nat) :
    Local (area bs slack) (Group bs h) := by
  induction bs with
  | nil => exact fun _ _ _ => Iff.rfl
  | cons l ls ih =>
    rw [area_cons]
    intro x y e
    have hl := light_local l h x y (fun _ he => e _ (List.mem_append.mpr (.inl he)))
    have hr := ih x y (fun _ he => e _ (List.mem_append.mpr (.inr he)))
    exact and_congr hl hr

omit [DecidableEq Q] in
theorem group_zero (bs : List (List Q)) (h : Nat) : Group bs h (fun _ => false) := by
  induction bs with
  | nil => trivial
  | cons l ls ih =>
    have hz : l.filter (fun _ => false) = [] := List.filter_eq_nil_iff.mpr (by simp)
    exact ⟨by simp [Light,weight,hz],ih⟩

theorem group_size (hn : (area bs slack).Nodup) (hl : Blocks bs h) :
    size (area bs slack) (Group bs h) * 2^bs.length = 2^(area bs slack).length := by
  induction bs with
  | nil =>
    change size slack (fun _ => True) * 2^0 = _
    rw [size_full,Nat.pow_zero,Nat.mul_one]; rfl
  | cons l ls ih =>
    rw [area_cons] at hn ⊢
    obtain ⟨ha,hb,_⟩ := List.nodup_append.mp hn
    have len := hl _ List.mem_cons_self
    have tail := ih hb (fun b hm => hl b (List.mem_cons_of_mem _ hm))
    change size (l ++ area ls slack) (fun x => Light l h x ∧ Group ls h x) * _ = _
    rw [independent hn (light_local l h) (group_local ls slack h),majority_size ha len,
      List.length_cons,Nat.pow_succ,List.length_append,Nat.pow_add,len,Nat.pow_succ,← tail]
    simp only [Nat.mul_assoc,Nat.mul_comm,Nat.mul_left_comm]

theorem group_neighbors (hn : (area bs slack).Nodup) (hl : Blocks bs h) :
    2^(2*h) * size (area bs slack) (Closed (area bs slack) (Group bs h)) =
      (2^(2*h) + bs.length * binomial (2*h+1) (h+1)) * size (area bs slack) (Group bs h) := by
  induction bs with
  | nil =>
    have eq : Closed slack (Group ([] : List (List Q)) h) = Group [] h :=
      funext fun _ => propext ⟨fun _ => trivial,fun e => .inl e⟩
    change 2^(2*h) * size slack (Closed slack (Group [] h)) =
      (2^(2*h) + 0 * _) * size slack (Group [] h)
    rw [eq,Nat.zero_mul,Nat.add_zero]
  | cons l ls ih =>
    rw [area_cons] at hn ⊢
    obtain ⟨ha,hb,_⟩ := List.nodup_append.mp hn
    have len := hl _ List.mem_cons_self
    have tail := ih hb (fun b hm => hl b (List.mem_cons_of_mem _ hm))
    have hq := group_local ls slack h
    rw [show Group (l::ls) h = (fun x => Light l h x ∧ Group ls h x) from rfl,
      closed_product hn (light_local l h) hq,independent hn (light_local l h) hq,
      majority_size ha len,majority_fringe ha,len,List.length_cons,Nat.mul_add,tail]
    have aux : ∀ a b n m : Nat,
        a * ((a+n*b)*m) + a*(b*m) = (a+(n+1)*b)*(a*m) := by
      intro a b n m
      rw [Nat.succ_mul,← Nat.add_assoc,Nat.add_mul (a+n*b) b (a*m),
        Nat.mul_left_comm a (a+n*b),Nat.mul_left_comm a b]
    exact aux _ _ _ _

end ProbeFork.Robust
