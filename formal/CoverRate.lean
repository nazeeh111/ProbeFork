import CoverTransfer

/-!
Quantitative transfer of a radius-one covering estimate. For precision
parameter r≥1, a cover with q·t ≤ (1+1/r)·R gives an admissible pair
with q·(1−gap) ≤ 4+8/r once floor(log₂ q) ≥ max(32,r). The existence
of such covers for all sufficiently large lengths is external.
-/

namespace ProbeFork.Robust

private theorem room_many (d : Nat) (hd : 32 ≤ d) : 108*d^5 + 3*d + 1 ≤ 2^d := by
  obtain ⟨m,rfl⟩ : ∃ m, d = m + 32 := ⟨d-32,by omega⟩
  induction m with
  | zero => decide
  | succ m ih =>
    rw [show m.succ+32 = (m+32)+1 by omega,Nat.pow_succ 2]
    have := fifth_growth (m+32) (by omega)
    omega

theorem block_capacity (d r : Nat) (hd : 32 ≤ d) (hr : r ≤ d) :
    let b := 2*(d+1)
    let h := 2*(r*b)^2
    b*(2*h+1)+1 ≤ 2^d := by
  let b := 2*(d+1)
  have hb : b ≤ 3*d := by unfold b; omega
  have he : 4*r^2*b^3 ≤ 4*d^2*(3*d)^3 :=
    Nat.mul_le_mul (Nat.mul_le_mul_left 4 (Nat.pow_le_pow_left hr 2)) (Nat.pow_le_pow_left hb 3)
  rw [show 4*d^2*(3*d)^3 = 108*d^5 by grind] at he
  change b*(2*(2*(r*b)^2)+1)+1 ≤ _
  rw [show b*(2*(2*(r*b)^2)+1)+1 = 4*r^2*b^3 + b + 1 by grind]
  have := room_many d hd
  omega

private theorem transfer_algebra {R t r q u n s : Nat}
    (hr : 0 < r) (cover : r*q*t ≤ (r+1)*R) (small : r*q*u ≤ R)
    (left : R ≤ s+t+n) (right : r*n ≤ (r+1)*(t+u)) :
    r*q*(R+2*t-s) ≤ (4*r+8)*(R+2*t) := by
  have h : r*(R+2*t-s) ≤ (4*r+1)*t + (r+1)*u := by
    calc
      _ ≤ r*(3*t+n) := Nat.mul_le_mul_left _ (by omega)
      _ = r*(3*t) + r*n := Nat.mul_add _ _ _
      _ ≤ r*(3*t) + (r+1)*(t+u) := Nat.add_le_add_left right _
      _ = _ := by grind
  apply Nat.le_of_mul_le_mul_left _ hr
  calc
    _ = (r*q)*(r*(R+2*t-s)) := Nat.mul_left_comm _ _ _
    _ ≤ (r*q)*((4*r+1)*t+(r+1)*u) := Nat.mul_le_mul_left _ h
    _ = (4*r+1)*(r*q*t)+(r+1)*(r*q*u) := by grind
    _ ≤ (4*r+1)*((r+1)*R)+(r+1)*R :=
      Nat.add_le_add (Nat.mul_le_mul_left _ cover) (Nat.mul_le_mul_left _ small)
    _ = (4*r^2+6*r+2)*R := by grind
    _ ≤ (r*(4*r+8))*R := Nat.mul_le_mul_right _ (by
      rw [show r*(4*r+8) = 4*r^2+8*r by grind]
      omega)
    _ ≤ (r*(4*r+8))*(R+2*t) := Nat.mul_le_mul_left _ (Nat.le_add_right _ _)
    _ = _ := Nat.mul_assoc _ _ _

private theorem rescale_edge {t n u b h r : Nat} (hs : 2*(r*b)^2 ≤ h+2)
    (hn : halfBlock h*n ≤ (halfBlock h + b*middle h)*(t+u)) :
    r*n ≤ (r+1)*(t+u) := by
  have hp : 0 < halfBlock h := Nat.pow_pos (by decide)
  have hh := middle_small hs
  apply Nat.le_of_mul_le_mul_left _ hp
  calc
    _ = r*(halfBlock h*n) := Nat.mul_left_comm _ _ _
    _ ≤ r*((halfBlock h + b*middle h)*(t+u)) := Nat.mul_le_mul_left _ hn
    _ = (r*halfBlock h + r*b*middle h)*(t+u) := by grind
    _ ≤ (r*halfBlock h + halfBlock h)*(t+u) :=
      Nat.mul_le_mul_right _ (Nat.add_le_add_left hh _)
    _ = _ := by grind

variable {Q : Type} [DecidableEq Q] {rs : List Q} {f j : Q}
  {r t : Nat} {E : Support Q}

open Mask

theorem sharp_transfer (c : Coordinates (f::j::rs)) (hr : 0 < r)
    (hd : 32 ≤ (rs.length+1).log2) (precision : r ≤ (rs.length+1).log2)
    (cover : DominatingSet rs E t) (pos : 0 < t)
    (small : r*(rs.length+1)*t ≤ (r+1)*2^rs.length) :
    ∃ M s, Witness rs M f j (2^rs.length+2*t) s 0 ∧ NoRecord rs M f j ∧
      r*(rs.length+1)*(2^rs.length+2*t-s) ≤ (4*r+8)*(2^rs.length+2*t) := by
  let d := (rs.length+1).log2
  let b := 2*(d+1)
  let h := 2*(r*b)^2
  have le : 2^d ≤ rs.length+1 := Nat.log2_self_le (Nat.succ_ne_zero _)
  have gt : rs.length+1 < 2^(d+1) := Nat.lt_log2_self
  have space : b*(2*h+1) ≤ rs.length := by
    have bound : b*(2*h+1)+1 ≤ 2^d := block_capacity _ _ hd precision
    omega
  have fits : b ≤ rs.length := by
    have hi : b*1 ≤ b*(2*h+1) := Nat.mul_le_mul_left _ (by omega)
    rw [Nat.mul_one] at hi
    omega
  have tiny : r*(rs.length+1)*2^(rs.length-b) ≤ 2^rs.length := by
    have ha : r ≤ 2^(d+1) := by
      have ht : d+1 < 2^(d+1) := Nat.lt_pow_self (by decide)
      omega
    have he : r*(rs.length+1) ≤ 2^b := by
      rw [show b = d+1+(d+1) by unfold b; omega,Nat.pow_add]
      exact Nat.mul_le_mul ha (Nat.le_of_lt gt)
    have hm := Nat.mul_le_mul_right (2^(rs.length-b)) he
    rwa [← Nat.pow_add,Nat.add_sub_of_le fits] at hm
  have len : 1 ≤ rs.length := by unfold b at fits; omega
  obtain ⟨M,s,n,w,z,a,g⟩ := covering_transfer c len space cover pos
  exact ⟨M,s,w,z,transfer_algebra hr small tiny a (rescale_edge (by unfold h; omega) g)⟩

end ProbeFork.Robust
