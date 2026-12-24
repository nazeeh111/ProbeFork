import RefineCharge
import DeadlineBound

/-!
An additive integer estimate avoids choosing a global partition of the
optimal tree. The comparison policies in U and in the complemented menu V
are allowed to have different continuation values after each prefix.
-/

namespace ProbeFork.Refinement

open Rows Deadline

variable {Q R : Type} [DecidableEq Q] {T U V : Table Q R} {rs xs ys zs : List R}
  {old menu : List Q} {e q : Q} {f : R → Bool} {k : Nat}

/-- The coefficients 5 and 3 add to 8 when the U and V optima coincide. -/
abbrev Estimate (T U V : Table Q R) (xs ys zs : List R) (menu : List Q) (k : Nat) :=
  8 * bellman T xs menu (k+1) ≤
    5 * bellman U ys menu (k+1) + 3 * bellman V zs menu (k+1) + xs.length + 2^k

/-- A loss at the final purchase uses four rows and one prefix. The
complemented policy recovers the reference success. -/
theorem last_loss (h : Ready T U V f xs ys zs menu 0)
    (loss : bellman U ys menu 1 < bellman T xs menu 1) :
    Estimate T U V xs ys zs menu 0 := by
  obtain ⟨l,m,p,u,a⟩ := h.last loss
  have slots : l + m = 1 := a.slots
  have direct : bellman T xs menu 1 ≤ bellman U ys menu 1 + l := a.direct
  have population := a.population
  have large : 4 ≤ xs.length := by omega
  have cap : bellman T xs menu 1 < 2 := (capacity T xs menu 1).2 (by omega)
  have replay := (h.linked.comparison 1).1
  change 8 * bellman T xs menu 1 ≤
    5 * bellman U ys menu 1 + 3 * bellman V zs menu 1 + xs.length + 1
  omega

/-- On an offshoot write a,b,c for the three optima, f,u for changed
and unchanged populations, and h for the number of final slots. Capacity
and the new charge give 2a ≤ 2c + f + h. Replay gives a ≤ c + u.
Add five copies of a ≤ b. -/
theorem Trace.offshoot (t : Trace T U rs old e xs ys menu) (g : Geometry T U rs old e)
    (h : Ready T U V (color T U e) xs ys zs menu k)
    (w : Discrepancy T U xs ys menu (k+1))
    (le : bellman T xs menu (k+1) ≤ bellman U ys menu (k+1)) :
    Estimate T U V xs ys zs menu k := by
  have charge := t.charge g h w
  have replay := (h.linked.comparison (k+1)).2
  have size := tally_total (color T U e) xs
  have cap := (capacity T xs menu (k+1)).1
  rw [Nat.pow_succ] at cap
  unfold Estimate
  omega

/-- At least one child has a strict gap. Its witness also gives a
discrepancy for the other child, by the matched counts one level up. -/
theorem branches (h : Ready T U V f xs ys zs menu (k+1)) (hq : q ∈ menu)
    (loss : forced U ys menu (k+1) q < forced T xs menu (k+1) q) (i : Bool) :
    Discrepancy T U (keep T xs q i) (keep U ys q i) (menu.erase q) (k+1) := by
  rw [forced,forced] at loss
  by_cases left : bellman U (keep U ys q false) (menu.erase q) (k+1) <
      bellman T (keep T xs q false) (menu.erase q) (k+1)
  · exact ((h.after hq false).witness left).sibling (h.counts _ (Nat.le_refl _)) i
  · have right : bellman U (keep U ys q true) (menu.erase q) (k+1) <
        bellman T (keep T xs q true) (menu.erase q) (k+1) := by omega
    exact ((h.after hq true).witness right).sibling (h.counts _ (Nat.le_refl _)) i

private theorem join (q : Q) (sub : ∀ i, Estimate T U V
    (keep T xs q i) (keep U ys q i) (keep V zs q i) (menu.erase q) k) :
    8 * forced T xs menu (k+1) q ≤
      5 * forced U ys menu (k+1) q + 3 * forced V zs menu (k+1) q + xs.length + 2^(k+1) := by
  have left := sub false
  have right := sub true
  unfold Estimate at left right
  rw [forced,forced,forced,length_split T xs q,Nat.pow_succ]
  omega

/-- Follow an optimal T purchase whenever T still has an advantage.
The children may use distinct continuations on each menu. -/
theorem Trace.estimate (t : Trace T U rs old e xs ys menu) (g : Geometry T U rs old e)
    (h : Ready T U V (color T U e) xs ys zs menu k)
    (w : Discrepancy T U xs ys menu (k+1)) :
    Estimate T U V xs ys zs menu k := by
  induction k generalizing xs ys zs menu with
  | zero =>
    by_cases loss : bellman U ys menu 1 < bellman T xs menu 1
    · exact last_loss h loss
    · exact t.offshoot g h w (Nat.le_of_not_gt loss)
  | succ k ih =>
    by_cases loss : bellman U ys menu (k+1+1) < bellman T xs menu (k+1+1)
    · rw [bellman_succ T] at loss
      rcases best_cases (singleton xs) (forced T xs menu (k+1)) menu with stop | ⟨q,hq,top⟩
      · have base : singleton ys ≤ bellman U ys menu (k+1+1) :=
          score_le U ys (t := .stop) .stop
        have same : singleton xs = singleton ys := by rw [singleton,singleton,h.sizes]
        omega
      · rw [top] at loss
        have u := forced_upper U ys (k+1) hq
        have v := forced_upper V zs (k+1) hq
        have diff := branches h hq (Nat.lt_of_le_of_lt u loss)
        have sum := join q fun i => ih (t.after hq i) (h.after hq i) (diff i)
        unfold Estimate
        rw [bellman_succ T,top]
        omega
    · exact t.offshoot g h w (Nat.le_of_not_gt loss)

/-- A prescribed first purchase has the same estimate, provided the
remaining budget is positive. -/
theorem Trace.prescribed (t : Trace T U rs old e xs ys menu) (g : Geometry T U rs old e)
    (h : Ready T U V (color T U e) xs ys zs menu (k+1)) (hq : q ∈ menu)
    (loss : forced U ys menu (k+1) q < forced T xs menu (k+1) q) :
    8 * forced T xs menu (k+1) q ≤
      5 * forced U ys menu (k+1) q + 3 * forced V zs menu (k+1) q + xs.length + 2^(k+1) :=
  join q fun i => (t.after hq i).estimate g (h.after hq i) (branches h hq loss i)

end ProbeFork.Refinement
