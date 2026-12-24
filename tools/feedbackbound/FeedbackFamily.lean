import FeedbackBound
import FeedbackLift
import RowsFlags

/-!
Exact two-arm scores for a seed and all its parity extensions.
The witness tracks the complete list of hypotheses used in the examples.
-/

namespace ProbeFork.Feedback

open Rows

variable {Q R : Type} [DecidableEq Q] {T U : Table Q R} {rs : List R}
  {old : List Q} {e : Q} {k w n f r m c a : Nat}

theorem changes_lift (T U : Table Q R) (rs : List R) (e : Q) :
    changes (lift T e) (lift U e) (expand rs) (some e) = 2 * changes T U rs e := by
  have bit (x : R) (i : Bool) :
      color (lift T e) (lift U e) (some e) (x,i) = color T U e x := by
    cases i <;> simp [color,lift]
  unfold changes
  induction rs with
  | nil => rfl
  | cons x xs ih =>
    cases h : color T U e x <;> simp [expand,bit,h,ih] <;> omega

/-- Width k+w, population n, f changes. The last four parameters are
the pooled counts for raw, mask, forecast and full disclosure. -/
structure Family (T U : Table Q R) (rs : List R) (old : List Q) (e : Q)
    (k w n f r m c a : Nat) : Prop where
  tests : (e :: old).Nodup
  rows : rs.Nodup
  width : (e :: old).length = k+w
  size : rs.length = n
  changed : changes T U rs e = f
  shared : Shared T U old
  left : Full T rs (e :: old)
  right : Full U rs (e :: old)
  matched : Matched T U rs (e :: old) k
  raw : value .raw T U rs rs (e :: old) (k+1) = r
  mask : value .mask T U rs rs (e :: old) (k+1) = m
  counts : value .counts T U rs rs (e :: old) (k+1) = c
  known : value .known T U rs rs (e :: old) (k+1) = a

theorem Family.step (h : Family T U rs old e k w n f r m c a) :
    Family (lift T e) (lift U e) (expand rs) (more old) (some e)
      (k+1) w (2*n) (2*f) (2*r) (2*m) (2*c) (2*a) := by
  have fresh := (List.nodup_cons.mp h.tests).1
  have width : (some e :: more old).length = k+1+w := by
    have := h.width
    simp only [more,List.length_cons,List.length_map] at *
    omega
  exact ⟨new_menu h.tests,expand_nodup h.rows,width,by rw [expand_length,h.size],
    by rw [changes_lift,h.changed],h.shared.more e,h.left.step fresh,h.right.step fresh,
    h.matched.step h.shared fresh,
    by rw [value_lift _ _ _ _ _ fresh,h.raw],
    by rw [value_lift _ _ _ _ _ fresh,h.mask],
    by rw [value_lift _ _ _ _ _ fresh,h.counts],
    by rw [value_lift _ _ _ _ _ fresh,h.known]⟩

theorem Family.first_unmatched (h : Family T U rs old e k w n f r m c a)
    (gap : r < a) : ¬ Matched T U rs (e :: old) (k+1) := by
  intro next
  have eq := no_early_gain (b := k+1) (T := T) (U := U) (menu := e :: old) (rs := rs)
    (fun _ le => next.counts le)
  rw [h.raw,h.known] at eq
  exact Nat.ne_of_lt gap eq

abbrev AtOrder (p : Pair) (k w n f r m c a : Nat) : Prop :=
  letI := p.eqQuery
  Family p.left p.right p.rows p.old p.special k w n f r m c a

abbrev ByName (p : Pair) : Prop :=
  Named p.left p.right p.rows (p.special :: p.old)

theorem iterate {p : Pair} (h : AtOrder p 1 w n f r m c a) (d : Nat) :
    AtOrder (p.stage d) (d+1) w (2^d*n) (2^d*f) (2^d*r) (2^d*m) (2^d*c) (2^d*a) := by
  induction d with
  | zero => simpa only [Pair.stage,Nat.pow_zero,Nat.one_mul] using h
  | succ d ih =>
    letI := (p.stage d).eqQuery
    rw [Pair.stage,Nat.pow_succ,Nat.mul_comm (2^d) 2]
    simp only [Nat.mul_assoc]
    exact Family.step ih

theorem iterate_names {p : Pair} (h : AtOrder p 1 w n f r m c a)
    (names : ByName p) (d : Nat) : ByName (p.stage d) := by
  induction d with
  | zero => exact names
  | succ d ih =>
    letI := (p.stage d).eqQuery
    exact Named.step ih (List.nodup_cons.mp (iterate h d).tests).1

end ProbeFork.Feedback
