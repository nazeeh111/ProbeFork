import ListWidth
import WidthForced

/-!
Check the width characterization and neighboring cases in an importing module.
-/

open ProbeFork

example {Q R S A : Type} [DecidableEq Q] [Lean.Grind.IntModule A] [LE A] [LT A]
    [Std.IsLinearOrder A] [Std.LawfulOrderLT A] [Lean.Grind.OrderedAdd A]
    {F : Nat → A} {T : Table Q R} {U : Table Q S} {xs : List R} {ys : List S}
    {qs : List Q} {k n : Nat} (hm : qs.length = k+n+1)
    (hf : Convex F) (flat : ∀ r, 2 ≤ r → r+2 ≤ 2^n → F (r+1)-F r = F r-F (r-1))
    (ht : Resolves T xs qs) (hu : Resolves U ys qs) (hc : SameCounts T U xs ys qs k)
    {a b : A} (ha : AdaptiveMinimum T xs qs (k+1) (cost F) a)
    (hb : AdaptiveMinimum U ys qs (k+1) (cost F) b) : a = b :=
  width_determines hf flat hm ht hu hc ha hb

example : GapAtWidth (missed 2) 2 5 := (list_width 0 5 2 (by decide)).mpr (by decide)
example : ¬ GapAtWidth (missed 3) 2 5 :=
  fun h => (by decide : ¬ (0+2)+1+Tagged.width (3+1) ≤ 5)
    ((list_width 0 5 3 (by decide)).mp h)
example : GapAtWidth (missed 6) 2 6 := (list_width 0 6 6 (by decide)).mpr (by decide)
example : GapAtWidth (missed 7) 2 7 := (list_width 0 7 7 (by decide)).mpr (by decide)

#print axioms Resolves.split_missing
#print axioms Resolves.interior
#print axioms width_transfer
#print axioms width_determines
#print axioms width_forced
#print axioms curvature_required
#print axioms Packed.Room.valid
#print axioms Packed.Room.minima
#print axioms Packed.Room.products
#print axioms Packed.Room.misses
#print axioms width_characterization
#print axioms minimum_convex_width
#print axioms list_width
#print axioms no_single_guess_gap
#print axioms square_width
