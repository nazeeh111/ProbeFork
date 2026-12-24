import DeadlineLedger

/-!
The induction follows an optimal first test in the reference table.
A child with a positive gap carries a differing word to its sibling.
If that sibling has no gap, charge the whole subtree at once. This
avoids padding policies or assuming a fixed order of the later tests.
-/

namespace ProbeFork.Deadline

open Rows

variable {Q R : Type} [DecidableEq Q] {T U V : Table Q R} {rs xs ys zs : List R}
  {old menu : List Q} {e : Q} {f : R → Bool} {k : Nat}

abbrev Recorded (T U V : Table Q R) (xs ys zs : List R) (menu : List Q) (k : Nat) : Prop :=
  Certificate xs.length (2^k) (bellman T xs menu (k+1))
    (bellman U ys menu (k+1)) (bellman V zs menu (k+1))

/-- At a loss with one purchase left the scores are exactly one and zero. -/
theorem Ready.last (h : Ready T U V f xs ys zs menu 0)
    (better : bellman U ys menu 1 < bellman T xs menu 1) :
    Recorded T U V xs ys zs menu 0 := by
  have cmp := h.linked.comparison 1
  have size := h.sizes
  have cap := (capacity T xs menu 1).2
  have n : 4 ≤ xs.length := by
    by_cases small : ys.length ≤ 3
    · have lo := two_steps_small h.resolves small
      have hi := bellman_le_rows T xs menu 1
      split at lo <;> omega
    · omega
  have val := cap (by omega)
  change Certificate xs.length 1 (bellman T xs menu 1)
    (bellman U ys menu 1) (bellman V zs menu 1)
  exact Certificate.loss n (by omega) (by omega) (by omega)

/-- A whole offshoot can be charged even if it has a different optimal
first action in each menu. Saturating every leaf forces full resolution. -/
theorem Ready.offshoot (h : Ready T U V f xs ys zs menu k)
    (le : bellman T xs menu (k+1) ≤ bellman U ys menu (k+1))
    (w : Discrepancy T U xs ys menu (k+1)) :
    Recorded T U V xs ys zs menu k := by
  have cap := capacity T xs menu (k+1)
  rw [Nat.pow_succ, Nat.mul_comm] at cap
  have n := bellman_le_rows T xs menu (k+1)
  have total := (tally_total f xs).trans (Nat.add_comm _ _)
  exact Certificate.sibling total le (h.linked.comparison (k+1)).2
    cap.1 (by omega) (charge h w) (ones_power k)

/-- With a given first test, a positive child supplies a discrepancy
for its sibling. The comparison optima may be unrestricted or forced. -/
private theorem descend {q : Q} {b c : Nat}
    (h : Ready T U V f xs ys zs menu (k+1)) (hq : q ∈ menu)
    (bestB : forced U ys menu (k+1) q ≤ b) (bestC : forced V zs menu (k+1) q ≤ c)
    (better : b < forced T xs menu (k+1) q)
    (positive : ∀ i, bellman U (keep U ys q i) (menu.erase q) (k+1) <
      bellman T (keep T xs q i) (menu.erase q) (k+1) →
      Recorded T U V (keep T xs q i) (keep U ys q i) (keep V zs q i) (menu.erase q) k) :
    Certificate xs.length (2^(k+1)) (forced T xs menu (k+1) q) b c := by
  rw [forced] at better bestB bestC
  have child (i : Bool) :
      Recorded T U V (keep T xs q i) (keep U ys q i) (keep V zs q i) (menu.erase q) k := by
    by_cases win : bellman U (keep U ys q i) (menu.erase q) (k+1) <
        bellman T (keep T xs q i) (menu.erase q) (k+1)
    · exact positive i win
    · have other : bellman U (keep U ys q (!i)) (menu.erase q) (k+1) <
          bellman T (keep T xs q (!i)) (menu.erase q) (k+1) := by
        cases i <;> simp only [Bool.not_false, Bool.not_true] <;> omega
      have diff := (h.after hq (!i)).witness other
      exact (h.after hq i).offshoot (Nat.le_of_not_gt win)
        (diff.sibling (h.counts _ (Nat.le_refl _)) i)
  rw [forced, length_split T xs q, Nat.pow_succ, Nat.mul_two]
  exact Certificate.join (child false) (child true) bestB bestC

/-- The sibling inequality propagates up every adaptive choice. -/
theorem Ready.record (h : Ready T U V f xs ys zs menu k)
    (better : bellman U ys menu (k+1) < bellman T xs menu (k+1)) :
    Recorded T U V xs ys zs menu k := by
  induction k generalizing xs ys zs menu with
  | zero => exact h.last better
  | succ k ih =>
    rw [bellman_succ T] at better
    rcases best_cases (singleton xs) (forced T xs menu (k+1)) menu with stop | ⟨q,hq,top⟩
    · have le : singleton ys ≤ bellman U ys menu (k+1+1) :=
        score_le U ys (t := .stop) .stop
      have equal : singleton xs = singleton ys := by rw [singleton, singleton, h.sizes]
      omega
    · rw [top] at better
      unfold Recorded
      rw [bellman_succ T, top]
      exact descend h hq (forced_upper U ys (k+1) hq) (forced_upper V zs (k+1) hq)
        better (fun i => ih (h.after hq i))

theorem directional (nd : rs.Nodup) (hd : old.Nodup)
    (hs : Shared T U old) (ft : Full T rs (e :: old)) (fu : Full U rs (e :: old))
    (hn : Named T U rs (e :: old)) (hc : ∀ j ≤ k, SameCounts T U rs rs (e :: old) j)
    (lt : bellman U rs (e :: old) (k+1) < bellman T rs (e :: old) (k+1)) :
    let g := bellman T rs (e :: old) (k+1) - bellman U rs (e :: old) (k+1)
    2^k + 4*g < rs.length ∧ 3*g + ones (2^k-g) ≤ 2 * 2^k ∧
      6*g + ones (2^k-g) ≤ rs.length := by
  have h : Ready T U (flipped U e true) (color T U e) rs rs rs (e :: old) k :=
    ⟨linked_of_named nd hd hs ft fu hn,hc,fu.resolves nd⟩
  have cert := h.record lt
  unfold Recorded at cert
  rw [(values_flipped U e true rs (e :: old) (k+1)).1] at cert
  exact cert.bounds (by omega) (by omega)

/-- The finite bounds keep the number of ones in the binary expansion of
2^k−g. Only labeled count equality through k is used. -/
theorem first_deadline_binary (nd : rs.Nodup) (hd : (e :: old).Nodup)
    (hs : Shared T U old) (ft : Full T rs (e :: old)) (fu : Full U rs (e :: old))
    (hn : Named T U rs (e :: old)) (hc : ∀ j ≤ k, SameCounts T U rs rs (e :: old) j) :
    let a := bellman T rs (e :: old) (k+1)
    let b := bellman U rs (e :: old) (k+1)
    let g := max (a-b) (b-a)
    0 < g → 2^k + 4*g < rs.length ∧ 3*g + ones (2^k-g) ≤ 2 * 2^k ∧
      6*g + ones (2^k-g) ≤ rs.length := by
  intro a b g pos
  have distinct := (List.nodup_cons.mp hd).2
  by_cases lt : b < a
  · have eq : g = a-b := by unfold g; omega
    rw [eq]
    exact directional nd distinct hs ft fu hn hc lt
  · unfold g at pos
    have eq : g = b-a := by unfold g; omega
    have rev : ∀ j ≤ k, SameCounts U T rs rs (e :: old) j :=
      fun j hj p hp len => (hc j hj p hp len).symm
    have gt : a < b := by omega
    rw [eq]
    exact directional nd distinct (SharedSymm hs) fu ft hn.symm rev gt

/-- The first possible deadline for a named one-replacement gap.
Only labeled count equality through k is used, at arbitrary width. -/
theorem first_deadline (nd : rs.Nodup) (hd : (e :: old).Nodup)
    (hs : Shared T U old) (ft : Full T rs (e :: old)) (fu : Full U rs (e :: old))
    (hn : Named T U rs (e :: old)) (hc : ∀ j ≤ k, SameCounts T U rs rs (e :: old) j) :
    let a := bellman T rs (e :: old) (k+1)
    let b := bellman U rs (e :: old) (k+1)
    let g := max (a-b) (b-a)
    0 < g → 2^k + 4*g < rs.length ∧ 3*g < 2 * 2^k ∧ 6*g < rs.length := by
  intro a b g pos
  have fine : 2^k + 4*g < rs.length ∧ 3*g + ones (2^k-g) ≤ 2 * 2^k ∧
      6*g + ones (2^k-g) ≤ rs.length :=
    first_deadline_binary nd hd hs ft fu hn hc pos
  have bit : 0 < ones (2^k-g) := ones_pos (by omega)
  omega

section Prescribed

variable {q : Q}

/-- Once the first purchase is specified, a positive gap must occur
in at least one child. That child supplies a word for the other. -/
theorem Ready.prescribed (h : Ready T U V f xs ys zs menu (k+1)) (hq : q ∈ menu)
    (better : forced U ys menu (k+1) q < forced T xs menu (k+1) q) :
    Certificate xs.length (2^(k+1)) (forced T xs menu (k+1) q)
      (forced U ys menu (k+1) q) (forced V zs menu (k+1) q) := by
  exact descend h hq (Nat.le_refl _) (Nat.le_refl _) better
    (fun i => (h.after hq i).record)

private theorem prescribed_direction (nd : rs.Nodup) (hd : old.Nodup)
    (hs : Shared T U old) (ft : Full T rs (e :: old)) (fu : Full U rs (e :: old))
    (hn : Named T U rs (e :: old)) (hc : ∀ j ≤ k+1, SameCounts T U rs rs (e :: old) j)
    (hq : q ∈ e :: old)
    (lt : forced U rs (e :: old) (k+1) q < forced T rs (e :: old) (k+1) q) :
    let g := forced T rs (e :: old) (k+1) q - forced U rs (e :: old) (k+1) q
    2^(k+1) + 4*g < rs.length ∧ 3*g + ones (2^(k+1)-g) ≤ 2 * 2^(k+1) ∧
      6*g + ones (2^(k+1)-g) ≤ rs.length := by
  have h : Ready T U (flipped U e true) (color T U e) rs rs rs (e :: old) (k+1) :=
    ⟨linked_of_named nd hd hs ft fu hn,hc,fu.resolves nd⟩
  have cert := h.prescribed hq lt
  have flip := (values_flipped U e true rs (e :: old) (k+1+1)).2 (by omega) q hq
  change forced (flipped U e true) rs (e :: old) (k+1) q =
    forced U rs (e :: old) (k+1) q at flip
  rw [flip] at cert
  exact cert.bounds (by omega) (by omega)

/-- The parameter k counts the purchases remaining after the common
opening q. The total hard budget is k+1. -/
theorem forced_first_deadline (hk : 0 < k) (nd : rs.Nodup) (hd : (e :: old).Nodup)
    (hs : Shared T U old) (ft : Full T rs (e :: old)) (fu : Full U rs (e :: old))
    (hn : Named T U rs (e :: old)) (hc : ∀ j ≤ k, SameCounts T U rs rs (e :: old) j)
    (hq : q ∈ e :: old) :
    let a := forced T rs (e :: old) k q
    let b := forced U rs (e :: old) k q
    let g := max (a-b) (b-a)
    0 < g → 2^k + 4*g < rs.length ∧ 3*g + ones (2^k-g) ≤ 2 * 2^k ∧
      6*g + ones (2^k-g) ≤ rs.length := by
  cases k with
  | zero => cases hk
  | succ k =>
    intro a b g pos
    have distinct := (List.nodup_cons.mp hd).2
    by_cases lt : b < a
    · have eq : g = a-b := by unfold g; omega
      rw [eq]
      exact prescribed_direction nd distinct hs ft fu hn hc hq lt
    · unfold g at pos
      have eq : g = b-a := by unfold g; omega
      have rev : ∀ j ≤ k+1, SameCounts U T rs rs (e :: old) j :=
        fun j hj p hp len => (hc j hj p hp len).symm
      have gt : a < b := by omega
      rw [eq]
      exact prescribed_direction nd distinct (SharedSymm hs) fu ft hn.symm rev hq gt

end Prescribed

end ProbeFork.Deadline
