import WidthCriterion

/-!
A list of q guesses can miss max(n-q,0) rows in a cell of size n.
This discrete convex cost has just one positive second difference.
-/

namespace ProbeFork

def missed (q n : Nat) : Int := ↑(n-q)

theorem missed_convex (q : Nat) : Convex (missed q) := by
  constructor
  · simp [missed]
  · intro i j hij
    unfold missed
    omega

theorem miss_bend (q r : Nat) : BendAt (missed q) r ↔ r = q := by
  unfold BendAt missed
  omega

theorem list_width (d width q : Nat) (hq : 2 ≤ q) :
    GapAtWidth (missed q) (d+2) width ↔ (d+2)+1+Tagged.width (q+1) ≤ width := by
  exact minimum_convex_width (missed_convex q) d width q hq
    ((miss_bend q q).mpr rfl) (fun j _ hb => Nat.le_of_eq ((miss_bend q j).mp hb).symm)

theorem no_single_guess_gap (d width : Nat) : ¬ GapAtWidth (missed 1) (d+2) width := by
  intro h
  obtain ⟨r,hr,_,hb⟩ := (width_characterization (missed_convex 1) d width).mp h
  have := (miss_bend 1 r).mp hb
  omega

theorem square_width (d width : Nat) :
    GapAtWidth Tagged.square (d+2) width ↔ d+5 ≤ width := by
  have h := minimum_convex_width Tagged.convex_square d width 2 (by decide)
    (by unfold BendAt; decide +kernel) (fun _ hj _ => hj)
  rw [show Tagged.width (2+1) = 2 from rfl] at h
  exact h

end ProbeFork
