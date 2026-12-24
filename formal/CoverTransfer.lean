import ClassSelection
import MajorityClasses
import ErrorRate

/-!
Transfer a small dominating set of the k-cube to a one-error separation.
Here the covering set is an input. Use as many majority classes as
needed, trimming the final union while retaining one designated word.
-/

namespace ProbeFork.Robust

variable {Q : Type} [DecidableEq Q] {rs : List Q} {bs : List (List Q)} {slack : List Q}
  {f j : Q} {h b t : Nat} {x : Word Q} {E : Support Q}

theorem pattern_classes (hn : (area bs slack).Nodup) (hl : Blocks bs h) :
    Classes (area bs slack) (Pattern bs h) (2^((area bs slack).length-bs.length))
      (halfBlock h) (halfBlock h + bs.length*middle h) := by
  have len : bs.length ≤ (area bs slack).length := by
    clear hn
    induction bs with
    | nil => exact Nat.zero_le _
    | cons l ls ih =>
      have tail := ih (fun b hm => hl b (List.mem_cons_of_mem l hm))
      have len := hl l List.mem_cons_self
      rw [area_cons,List.length_append,List.length_cons]
      omega
  have mass : ∀ x, size (area bs slack) (Pattern bs h x) =
      2^((area bs slack).length-bs.length) := by
    intro x
    have he := (pattern_counts hn hl x).1
    apply Nat.eq_of_mul_eq_mul_left (show 0 < 2^bs.length from Nat.pow_pos (by decide))
    rw [Nat.mul_comm _ (size _ _),he,← Nat.pow_add,Nat.add_sub_of_le len]
  refine ⟨pattern_self _ _,Pattern.symm,Pattern.trans,mass,?_⟩
  intro x
  rw [← mass x]
  exact Nat.le_of_eq (pattern_counts hn hl x).2

theorem choose_neighbors (hn : rs.Nodup) (space : b*(2*h+1) ≤ rs.length)
    (hx : x ∈ cube rs) (ht : 0 < t) (le : t ≤ 2^rs.length) :
    ∃ O : Support Q, O x ∧ size rs O = t ∧
      halfBlock h * size rs (Closed rs O) ≤
        (halfBlock h + b*middle h)*(t + 2^(rs.length-b)) := by
  obtain ⟨bs,slack,he,hb,hl⟩ := make_blocks rs b h space
  subst rs
  rw [← hb]
  exact (pattern_classes hn hl).choose hn hx ht le

def DominatingSet (rs : List Q) (E : Support Q) (t : Nat) : Prop :=
  size rs E = t ∧ ∀ x ∈ cube rs, Closed rs E x

open Mask
open scoped Classical

theorem covering_transfer (c : Coordinates (f::j::rs)) (len : 1 ≤ rs.length)
    (space : b*(2*h+1) ≤ rs.length) (cover : DominatingSet rs E t) (pos : 0 < t) :
    ∃ (M : Masks Q) (s n : Nat),
      Witness rs M f j (2^rs.length + 2*t) s 0 ∧ NoRecord rs M f j ∧
      2^rs.length ≤ s+t+n ∧ halfBlock h*n ≤
        (halfBlock h + b*middle h)*(t + 2^(rs.length-b)) := by
  have le : t ≤ 2^rs.length := by
    rw [← cover.1,← cube_length rs]
    exact count_bound _ _
  have hp : 0 < size rs E := cover.1 ▸ pos
  obtain ⟨x,hx,he⟩ := count_member hp
  obtain ⟨O,ho,eq,bound⟩ := choose_neighbors (flag_info c).2.2.2 space hx pos le
  let masks : Masks Q := fun p y => if p then decide (O y) else decide (E y)
  have left : number rs (masks false) = t := by
    rw [number_eq]
    simpa only [masks,Bool.false_eq_true,ite_false,decide_eq_true_eq] using cover.1
  have right : number rs (masks true) = t := by
    rw [number_eq]
    simpa only [masks,ite_true,decide_eq_true_eq] using eq
  have common : ∃ y ∈ cube rs, masks false y = true ∧ masks true y = true :=
    ⟨x,hx,decide_eq_true he,decide_eq_true ho⟩
  have dominates : ∀ y ∈ cube rs, near rs (masks false) y = true := by
    intro y hy
    simp only [near,masks,Bool.false_eq_true,ite_false,Bool.or_eq_true,
      List.any_eq_true,decide_eq_true_eq]
    exact cover.2 y hy
  have card : number rs (near rs (masks true)) ≤ size rs (Closed rs O) := by
    rw [number_eq]
    apply Nat.le_of_eq
    apply count_congr
    intro y
    simp only [near,masks,ite_true,Bool.or_eq_true,List.any_eq_true,decide_eq_true_eq,Closed]
  obtain ⟨s,v,r,hg⟩ := lower c len left right common dominates card
  exact ⟨masks,s,_,v,r,hg,bound⟩

end ProbeFork.Robust
