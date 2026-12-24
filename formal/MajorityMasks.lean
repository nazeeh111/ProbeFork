import LabelChoice
import Blocks
import MaskFamily

/-!
Assemble the even and odd masks. The first is a graph over the base
coordinates. The second and its neighborhood ignore the tail. This
gives the exact intersection in the coverage formula.
-/

namespace ProbeFork.Robust

variable {Q : Type} [DecidableEq Q] {bs : List (List Q)} {slack tail : List Q}
  {h : Nat} {M : Labels Q}

open scoped Classical

noncomputable def majorityMasks (M : Labels Q) (bs : List (List Q))
    (slack tail : List Q) (h : Nat) : Masks Q :=
  fun p x => if p then decide (Group bs h x)
    else decide (Selected M (area bs slack) tail x)

namespace Majority

open Mask

theorem even_size (hn : (area bs slack ++ tail).Nodup) (M : Labels Q) (h : Nat) :
    number (area bs slack ++ tail) (majorityMasks M bs slack tail h false)
      = 2^(area bs slack).length := by
  rw [number_eq]
  simp only [majorityMasks,Bool.false_eq_true,ite_false,decide_eq_true_eq]
  exact selected_count hn M

theorem odd_size (hn : (area bs slack ++ tail).Nodup) (hl : Blocks bs h) (ht : tail.length = bs.length)
    (M : Labels Q) :
    number (area bs slack ++ tail) (majorityMasks M bs slack tail h true)
      = 2^(area bs slack).length := by
  rw [number_eq]
  simp only [majorityMasks,ite_true,decide_eq_true_eq]
  rw [(group_local bs slack h).extend hn,ht,group_size (List.nodup_append.mp hn).1 hl]

theorem shared_zero (M : Labels Q) (bs : List (List Q)) (slack tail : List Q) (h : Nat) :
    ∃ x ∈ cube (area bs slack ++ tail),
      majorityMasks M bs slack tail h false x = true ∧ majorityMasks M bs slack tail h true x = true := by
  refine ⟨zeroWord,mem_cube (fun _ _ => rfl),?_⟩
  exact ⟨decide_eq_true (select_zero M _ _),decide_eq_true (group_zero bs h)⟩

theorem covering (hn : (area bs slack ++ tail).Nodup) (hm : Covers M (area bs slack) tail) (h : Nat) :
    ∀ x ∈ cube (area bs slack ++ tail),
      near (area bs slack ++ tail) (majorityMasks M bs slack tail h false) x = true := by
  intro x _
  simp only [near,majorityMasks,Bool.false_eq_true,ite_false,Bool.or_eq_true,
    List.any_eq_true,decide_eq_true_eq]
  exact hm.dominates hn x

theorem closed_iff (M : Labels Q) (bs : List (List Q)) (slack tail : List Q)
    (h : Nat) (x : Word Q) :
    near (area bs slack ++ tail) (majorityMasks M bs slack tail h true) x = true ↔
      Closed (area bs slack) (Group bs h) x := by
  simp only [near,majorityMasks,ite_true,Bool.or_eq_true,List.any_eq_true,decide_eq_true_eq]
  exact (group_local bs slack h).extend_closed tail x

theorem closed_count (hn : (area bs slack ++ tail).Nodup) (M : Labels Q) (h : Nat) :
    let rs := area bs slack ++ tail
    number rs (near rs (majorityMasks M bs slack tail h true)) =
      size (area bs slack) (Closed (area bs slack) (Group bs h)) * 2^tail.length := by
  dsimp only
  rw [number_eq,← (group_local bs slack h).closed.extend hn]
  exact count_congr _ (closed_iff M bs slack tail h)

theorem intersection (hn : (area bs slack ++ tail).Nodup) (M : Labels Q) (h : Nat) :
    let rs := area bs slack ++ tail
    let masks := majorityMasks M bs slack tail h
    2^tail.length * number rs (fun x => masks false x && near rs (masks true) x) =
      number rs (near rs (masks true)) := by
  dsimp only
  rw [closed_count hn,number_eq,Nat.mul_comm]
  apply congrArg (· * _)
  rw [← selected_intersection hn (group_local bs slack h).closed M]
  apply count_congr
  intro x
  rw [Bool.and_eq_true,closed_iff]
  simp [majorityMasks,and_comm]

theorem neighborhood (hn : (area bs slack ++ tail).Nodup) (hl : Blocks bs h) (ht : tail.length = bs.length)
    (M : Labels Q) :
    let rs := area bs slack ++ tail
    2^(2*h) * number rs (near rs (majorityMasks M bs slack tail h true)) =
      (2^(2*h) + bs.length * binomial (2*h+1) (h+1)) * 2^(area bs slack).length := by
  dsimp only
  have hb := (List.nodup_append.mp hn).1
  rw [closed_count hn,ht,← Nat.mul_assoc,group_neighbors hb hl,Nat.mul_assoc,
    group_size hb hl]

theorem successes (hn : (area bs slack ++ tail).Nodup) (M : Labels Q) (h : Nat) :
    let rs := area bs slack ++ tail
    let masks := majorityMasks M bs slack tail h
    2^tail.length * number rs (clear rs masks false) =
      (2^tail.length - 1) * (2^rs.length - number rs (near rs (masks true))) := by
  dsimp only
  apply proportional _ _ _ _ (intersection hn M h)
  rw [even_size hn,List.length_append,Nat.pow_add,Nat.mul_comm]

end Majority
end ProbeFork.Robust
