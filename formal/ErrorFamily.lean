import MajorityMasks

/-!
The explicit finite family for q=k+1 purchases with k prefix bits.
Use d blocks, each of odd length 2h+1. The parameters only need
2^d ≤ q and d(2h+1) ≤ k−d. The formula is written after clearing
denominators, with the neighborhood and clean counts as integers.
-/

namespace ProbeFork.Robust

variable {Q : Type} [DecidableEq Q] {f j : Q} {rs : List Q} {d h : Nat}

omit [DecidableEq Q] in
theorem make_blocks (rs : List Q) (d h : Nat) (space : d*(2*h+1) ≤ rs.length) :
    ∃ bs slack, area bs slack = rs ∧ bs.length = d ∧ Blocks bs h := by
  induction d generalizing rs with
  | zero => exact ⟨[],rs,rfl,rfl,by simp [Blocks]⟩
  | succ d ih =>
    let t := 2*h+1
    rw [Nat.succ_mul] at space
    have hl : (rs.take t).length = 2*h+1 := by
      rw [List.length_take,Nat.min_eq_left (by unfold t; omega)]
    have hr : d*(2*h+1) ≤ (rs.drop t).length := by
      rw [List.length_drop]
      unfold t
      omega
    obtain ⟨bs,slack,he,hn,hb⟩ := ih _ hr
    refine ⟨rs.take t :: bs,slack,?_,by rw [List.length_cons,hn],?_⟩
    · rw [area_cons,he,List.take_append_drop]
    · intro l hm
      rcases List.mem_cons.mp hm with rfl | hh
      · exact hl
      · exact hb l hh

omit [DecidableEq Q] in
theorem make_layout (rs : List Q) (d h : Nat) (space : d*(2*h+1)+d ≤ rs.length) :
    ∃ bs slack tail, area bs slack ++ tail = rs ∧ bs.length = d ∧
      tail.length = d ∧ Blocks bs h := by
  let n := rs.length-d
  have len : (rs.take n).length = rs.length-d := by
    rw [List.length_take,Nat.min_eq_left (by unfold n; omega)]
  obtain ⟨bs,slack,he,hn,hb⟩ := make_blocks (rs.take n) d h (by omega)
  refine ⟨bs,slack,rs.drop n,?_,hn,?_,hb⟩
  · rw [he,List.take_append_drop]
  · rw [List.length_drop]; unfold n; omega

/-- N is the size of the opposite-parity neighborhood, s the number of
    clean successes. The equations also apply at block length one. -/
def Formula (k d h N s : Nat) : Prop :=
  2^(2*h)*N = (2^(2*h) + d*binomial (2*h+1) (h+1)) * 2^(k-d) ∧
  2^d*s = (2^d-1)*(2^k-N)

open Mask

theorem explicit_family (c : Coordinates (f::j::rs)) (len : 1 ≤ rs.length)
    (room : 2^d ≤ rs.length+1) (space : d*(2*h+1)+d ≤ rs.length) :
    ∃ M : Masks Q, ∃ N s,
      Witness rs M f j (2^rs.length + 2 * 2^(rs.length-d)) s 0 ∧
      NoRecord rs M f j ∧ N = number rs (near rs (M true)) ∧
      Formula rs.length d h N s := by
  obtain ⟨bs,slack,tail,he,hb,ht,hl⟩ := make_layout rs d h space
  subst rs
  have hn := (flag_info c).2.2.2
  have le : 2^tail.length ≤ (area bs slack ++ tail).length+1 := by rw [ht]; exact room
  obtain ⟨A,ha⟩ := enough_labels hn le
  let M := majorityMasks A bs slack tail h
  have even := Majority.even_size hn A h
  have odd := Majority.odd_size hn hl (ht.trans hb.symm) A
  have cover := Majority.covering hn ha h
  have facts := witness c len (even.trans odd.symm) (Majority.shared_zero _ _ _ _ _)
  have left : (area bs slack ++ tail).length - d = (area bs slack).length := by
    rw [List.length_append,ht]
    omega
  rw [even,cover_zero cover] at facts
  let u := area bs slack ++ tail
  refine ⟨M,number u (near u (M true)),number u (clear u M false),?_,
    no_record c len cover,rfl,?_⟩
  · rw [left]; exact facts
  · have ns := Majority.neighborhood hn hl (ht.trans hb.symm) A
    have cs := Majority.successes hn A h
    dsimp only at ns cs
    rw [hb] at ns
    rw [ht] at cs
    rw [Formula,left]
    exact ⟨ns,cs⟩

/-- Concrete finite coordinate type for every admissible choice of
    parameters. The slot order is irrelevant to the legal trees. -/
theorem family_exists (k d h : Nat) (len : 1 ≤ k) (room : 2^d ≤ k+1)
    (space : d*(2*h+1)+d ≤ k) :
    ∃ (f j : Fin (k+2)) (rs : List (Fin (k+2))) (M : Masks (Fin (k+2))) (N s : Nat),
      Coordinates (f::j::rs) ∧ rs.length = k ∧ Witness rs M f j (2^k + 2*2^(k-d)) s 0 ∧
      NoRecord rs M f j ∧ Formula k d h N s := by
  let xs := List.finRange (k+2)
  have co : Coordinates xs := ⟨List.nodup_finRange _,List.mem_finRange⟩
  have he : xs.length = k+2 := List.length_finRange
  match xs with
  | [] | [_] => simp at he
  | f::j::rs =>
    have hr : rs.length = k := by simp only [List.length_cons] at he; omega
    obtain ⟨M,N,s,hw,hn,_,hf⟩ :=
      explicit_family (d := d) (h := h) co (by omega) (by omega) (by omega)
    rw [hr] at hw hf
    exact ⟨f,j,rs,M,N,s,co,hr,hw,hn,hf⟩

end ProbeFork.Robust
