import DeadlineState

/-!
A positive value gap with one purchase beyond the matched order witnesses
a differing labeled word. Removing any first entry preserves the sum of
the two counts, so changing its answer reverses the discrepancy.
-/

namespace ProbeFork.Deadline

open Rows

variable {Q R : Type} [DecidableEq Q] {T U V : Table Q R} {xs ys zs : List R}
  {menu : List Q} {q : Q} {p : List (Q × Bool)} {f : R → Bool} {k : Nat}

structure Ready (T U V : Table Q R) (f : R → Bool)
    (xs ys zs : List R) (menu : List Q) (k : Nat) : Prop where
  linked : Linked T U V f xs ys zs menu
  counts : ∀ j ≤ k, SameCounts T U xs ys menu j
  resolves : Resolves U ys menu

theorem Ready.sizes (h : Ready T U V f xs ys zs menu k) :
    xs.length = ys.length :=
  h.counts 0 (Nat.zero_le _) [] trivial rfl

theorem Ready.after (h : Ready T U V f xs ys zs menu (k+1))
    (hq : q ∈ menu) (i : Bool) :
    Ready T U V f (keep T xs q i) (keep U ys q i) (keep V zs q i) (menu.erase q) k :=
  ⟨h.linked.after hq i,
    fun j hj => (h.counts (j+1) (Nat.succ_le_succ hj)).after hq i,
    h.resolves.after hq i⟩

/-- One replay preserves all unchanged successes, the other all changed
successes. The optima after a common transcript can differ between runs. -/
theorem Linked.comparison (h : Linked T U V f xs ys zs menu) (b : Nat) :
    bellman T xs menu b ≤ bellman U ys menu b + bellman V zs menu b ∧
    bellman T xs menu b ≤ bellman V zs menu b + tally f xs false := by
  induction b generalizing xs ys zs menu with
  | zero => exact h.here.pays
  | succ b ih =>
    rw [bellman_succ T]
    rcases best_cases (singleton xs) (forced T xs menu b) menu with stop | ⟨q,hq,top⟩
    · have u : singleton ys ≤ bellman U ys menu (b+1) :=
        score_le U ys (t := .stop) .stop
      have v : singleton zs ≤ bellman V zs menu (b+1) :=
        score_le V zs (t := .stop) .stop
      have pay := h.here.pays
      omega
    · have l := ih (h.after hq false)
      have r := ih (h.after hq true)
      have u := forced_upper U ys b hq
      have v := forced_upper V zs b hq
      have total := tally_split T q f xs false
      rw [top, forced]
      rw [forced] at u v
      omega

def Discrepancy (T U : Table Q R) (xs ys : List R) (menu : List Q) (d : Nat) : Prop :=
  ∃ p, allowed menu p ∧ p.length = d ∧
    (alive T xs p).length ≠ (alive U ys p).length

theorem Ready.witness (h : Ready T U V f xs ys zs menu k)
    (better : bellman U ys menu (k+1) < bellman T xs menu (k+1)) :
    Discrepancy T U xs ys menu (k+1) := by
  apply Classical.byContradiction
  intro no
  have same : ∀ j ≤ k+1, SameCounts T U xs ys menu j := by
    intro j hj
    by_cases low : j ≤ k
    · exact h.counts j low
    · intro path ok len
      exact Classical.byContradiction fun ne => no ⟨path, ok, by omega, ne⟩
  obtain ⟨t,fit,scoreA⟩ := bellman_attained T xs menu (k+1)
  have scoreB := score_le U ys fit
  have eq := score_eq_of_counts same fit
  omega

private theorem allowed_larger {small : List Q} (sub : small.Sublist menu)
    (hp : allowed small p) : allowed menu p := by
  induction p generalizing small menu with
  | nil => trivial
  | cons a tail ih =>
    obtain ⟨x,b⟩ := a
    exact ⟨sub.subset hp.1, ih (sub.erase x) hp.2⟩

omit [DecidableEq Q] in
private theorem past_keep (T : Table Q R) (xs : List R) (q : Q) (i : Bool)
    (p : List (Q × Bool)) :
    alive T (keep T xs q i) p = keep T (alive T xs p) q i := by
  induction p generalizing xs with
  | nil => rfl
  | cons a tail ih =>
    obtain ⟨x,b⟩ := a
    rw [alive, alive, keep_comm T xs q x i b, ih]

/-- The discrepancy is signed. A fixed suffix need not be a strategy
that the given tree would select after taking the opposite branch. -/
theorem sign_flip (hc : SameCounts T U xs ys menu k)
    (hp : allowed (menu.erase q) p) (len : p.length = k) (i : Bool) :
    ((alive T (keep T xs q i) p).length : Int) - (alive U (keep U ys q i) p).length =
    -(((alive T (keep T xs q (!i)) p).length : Int) -
      (alive U (keep U ys q (!i)) p).length) := by
  have eq := hc p (allowed_larger List.erase_sublist hp) len
  rw [past_keep, past_keep, past_keep, past_keep]
  have countA := split_size T (alive T xs p) q i
  have countB := split_size U (alive U ys p) q i
  omega

theorem other_word (hc : SameCounts T U xs ys menu k)
    (hp : allowed (menu.erase q) p) (len : p.length = k) {i : Bool}
    (diff : (alive T (keep T xs q i) p).length ≠ (alive U (keep U ys q i) p).length)
    (j : Bool) :
    (alive T (keep T xs q j) p).length ≠ (alive U (keep U ys q j) p).length := by
  by_cases eq : j = i
  · exact eq ▸ diff
  · have neq : j = !i := by cases j <;> cases i <;> simp_all
    rw [neq]
    have := sign_flip hc hp len i
    omega

theorem Discrepancy.sibling (hc : SameCounts T U xs ys menu k) {i : Bool}
    (h : Discrepancy T U (keep T xs q i) (keep U ys q i) (menu.erase q) k)
    (j : Bool) :
    Discrepancy T U (keep T xs q j) (keep U ys q j) (menu.erase q) k := by
  obtain ⟨path,hp,len,diff⟩ := h
  exact ⟨path,hp,len,other_word hc hp len diff j⟩

end ProbeFork.Deadline
