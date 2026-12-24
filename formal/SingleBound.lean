import FlagCounts

/-!
With q regular coordinates there are R=2^(q−1) active rows in either
arm. If the common face contains t of each parity, the upper bound for
the difference of the two clean scores divided by R+2t is (q−1)/(q+3).
All inequalities are over integers.
-/

namespace ProbeFork.Robust

theorem edge_bound {q R t y z : Nat} (hq : 0 < q)
    (hy : z ≤ q*y) (ht : z ≤ q*t) (hr : z+t ≤ R) :
    (q+3)*(z-y) ≤ (q-1)*(R+2*t) := by
  have hcap : (q+3)*z ≤ q*(R+2*t) := by
    have h := Nat.mul_le_mul_left q hr
    rw [Nat.mul_add] at h
    rw [Nat.add_mul,Nat.mul_add,Nat.mul_left_comm q 2 t]
    omega
  have hsub : q*(z-y) ≤ (q-1)*z := by
    have he : (q-1)*z + z = q*z := by
      rw [← Nat.succ_mul,show (q-1).succ = q by omega]
    rw [Nat.mul_sub]
    omega
  apply Nat.le_of_mul_le_mul_left _ hq
  rw [Nat.mul_left_comm q (q+3),Nat.mul_left_comm q (q-1)]
  apply Nat.le_trans (Nat.mul_le_mul_left (q+3) hsub)
  rw [Nat.mul_left_comm (q+3) (q-1)]
  exact Nat.mul_le_mul_left _ hcap

def distance (a b : Nat) := a-b + (b-a)

theorem distance_symm (a b : Nat) : distance a b = distance b a := Nat.add_comm _ _

theorem distance_scale (a b k : Nat) : distance (k*a) (k*b) = k * distance a b := by
  unfold distance
  rw [Nat.mul_add,Nat.mul_sub,Nat.mul_sub]

variable {Q : Type} [DecidableEq Q] {xs : List Q} {S T : Support Q} {f : Q} {b : Bool}
  {q : Nat}

theorem Face.coverage (a : Face S f b) (c : Coordinates xs) (hl : 3 ≤ xs.length)
    (hq : xs.length = q+1) :
    Exact xs S q (2^(q-1) - twins xs S f b - blocked xs S f b) := by
  have hp := partition_single xs S f b
  rw [a.active_size c hl hq] at hp
  rw [show 2^(q-1) - twins xs S f b - blocked xs S f b = Robust.eligible xs S f b by omega]
  exact a.exact c hl hq

theorem Single.rows (s : Single S T f b) (c : Coordinates xs)
    (hl : 3 ≤ xs.length) (hq : xs.length = q+1)
    (e : twins xs S f b = twins xs T f b) :
    size xs S = 2^(q-1) + 2 * twins xs S f b := by
  rw [s.support_size c,s.face.active_size c hl hq,← e,Nat.two_mul]

theorem Single.loss (s : Single S T f b) (c : Coordinates xs)
    (hl : 3 ≤ xs.length) (hq : xs.length = q+1)
    (e : twins xs S f b = twins xs T f b) :
    (q+3)*(eligible xs S f b - eligible xs T f b) ≤ (q-1)*size xs S := by
  have ha := partition_single xs S f b
  have hb := partition_single xs T f b
  rw [s.face.active_size c hl hq] at ha
  rw [s.symm.face.active_size c hl hq,← e] at hb
  have hd : eligible xs S f b - eligible xs T f b =
      blocked xs T f b - blocked xs S f b := by omega
  rw [hd,s.rows c hl hq e]
  obtain ⟨hy,ht⟩ := s.exposure_bound c e hq
  exact edge_bound (by omega) hy ht (by omega)

theorem Single.bound (s : Single S T f b) (c : Coordinates xs)
    (hl : 3 ≤ xs.length) (hq : xs.length = q+1)
    (e : twins xs S f b = twins xs T f b) :
    (q+3)*distance (eligible xs S f b) (eligible xs T f b) ≤ (q-1)*size xs S := by
  have ha := s.loss c hl hq e
  have hb := s.symm.loss c hl hq e.symm
  have he : size xs T = size xs S := by
    rw [s.rows c hl hq e,s.symm.rows c hl hq e.symm,e]
  rw [he] at hb
  unfold distance
  rcases Nat.le_total (eligible xs S f b) (eligible xs T f b) with h | h
  · rw [Nat.sub_eq_zero_of_le h,Nat.zero_add]
    exact hb
  · rw [Nat.sub_eq_zero_of_le h,Nat.add_zero]
    exact ha

end ProbeFork.Robust
