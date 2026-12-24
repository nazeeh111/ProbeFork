import RowsPrune
import RowsVerify

/-!
Shortest path formula for marginal prices. A path follows the named row
and uses only splitting tests. Every chosen edge charges the exact gap
between the optimal count and the best count after forcing that split.
A final non-singleton leaf costs the remaining optimal count.
-/

namespace ProbeFork.Rows

variable {Q R : Type} [DecidableEq Q]

def edge (T : Table Q R) (rs : List R) (menu : List Q) (b : Nat) (q : Q) : Nat :=
  bellman T rs menu (b+1) - forced T rs menu b q

inductive Route (T : Table Q R) (x : R) (want : Bool) :
    List R → List Q → Nat → List Q → Nat → Prop where
  | endAt {rs : List R} {menu : List Q} {b : Nat} (terminal : (rs.length == 1) = want) :
      Route T x want rs menu b [] (bellman T rs menu b - singleton rs)
  | step {rs : List R} {menu : List Q} {b : Nat} {q : Q} {tail : List Q} {cost : Nat}
      (hq : q ∈ menu)
      (left : 0 < (keep T rs q false).length) (right : 0 < (keep T rs q true).length)
      (child : Route T x want (keep T rs q (T q x)) (menu.erase q) b tail cost) :
      Route T x want rs menu (b+1) (q :: tail) (edge T rs menu b q + cost)

variable {T : Table Q R} {rs : List R} {menu path : List Q} {b n : Nat}
  {x : R} {want : Bool} {t : Tree Q}

theorem Route.cost_le (h : Route T x want rs menu b path n) :
    n ≤ bellman T rs menu b := by
  induction h with
  | endAt => exact Nat.sub_le _ _
  | @step rs m d q tail c hq _ _ _ ih =>
    unfold edge
    have hle := forced_upper T rs d hq
    rw [forced_order _ _ _ _ _ (T q x)] at hle ⊢
    omega

theorem Route.attained (h : Route T x want rs menu b path n) :
    Within T rs menu b x want n := by
  unfold Within
  induction h with
  | endAt terminal => exact .stop terminal (by omega)
  | @step rs m d q tail c hq _ _ _ ih =>
    refine .ask hq ih ?_
    unfold edge
    rw [forced_order _ _ _ _ _ (T q x)]
    omega

theorem route_of_tree (ht : Fits menu b t) (split : Informative T rs t)
    (flag : hit T rs x t = want) :
    ∃ path n, Route T x want rs menu b path n ∧ score T rs t + n ≤ bellman T rs menu b := by
  induction ht generalizing rs with
  | @stop m d =>
    have h := score_le T rs (menu := m) (b := d) (t := .stop) Fits.stop
    refine ⟨_,_,.endAt flag,?_⟩
    rw [score] at h ⊢
    omega
  | @ask m d q l r hq fitl fitr il ir =>
    cases split with
    | ask left right hl hr =>
      have le := forced_upper T rs d hq
      rw [forced] at le
      rw [hit] at flag
      cases hv : T q x <;> rw [hv] at flag
      · obtain ⟨tail,c,ok,loss⟩ := il hl flag
        have other := score_le T (keep T rs q true) fitr
        refine ⟨q :: tail,edge T rs m d q + c,.step hq left right ?_,?_⟩
        · rw [hv]
          exact ok
        · rw [score,edge,forced]
          omega
      · obtain ⟨tail,c,ok,loss⟩ := ir hr flag
        have other := score_le T (keep T rs q false) fitl
        refine ⟨q :: tail,edge T rs m d q + c,.step hq left right ?_,?_⟩
        · rw [hv]
          exact ok
        · rw [score,edge,forced]
          omega

/-- The sublevel sets of path cost agree with the full constrained
planning problem, including the empty set for an impossible request. -/
theorem shortest_path (hx : x ∈ rs) :
    Within T rs menu b x want n ↔
      ∃ path c, Route T x want rs menu b path c ∧ c ≤ n := by
  constructor
  · rintro ⟨u,fit,flag,le⟩
    obtain ⟨v,hv,good,sc,flags⟩ := prune T rs fit
    obtain ⟨path,c,route,loss⟩ := route_of_tree hv good ((flags x hx).trans flag)
    exact ⟨path,c,route,by omega⟩
  · rintro ⟨path,c,route,le⟩
    exact route.attained.mono le

theorem Price.shortest (h : Price T rs menu b x want (some n)) (hx : x ∈ rs) :
    (∃ path, Route T x want rs menu b path n) ∧
    ∀ path c, Route T x want rs menu b path c → n ≤ c := by
  have lower (path : List Q) (c : Nat) (r : Route T x want rs menu b path c) : n ≤ c := by
    obtain ⟨j,hj,le⟩ := (h c).mp r.attained
    rw [Option.some.inj hj]
    exact le
  refine ⟨?_,lower⟩
  obtain ⟨path,c,r,le⟩ :=
    (shortest_path hx).mp ((h n).mpr ⟨n,rfl,Nat.le_refl _⟩)
  exact ⟨path,(Nat.le_antisymm le (lower path c r)) ▸ r⟩

end ProbeFork.Rows
