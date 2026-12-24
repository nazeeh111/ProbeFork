import Evidence
import Convex
import Products

/-!
Simultaneous certification, entropy and posterior set-size gaps. The
certification proof is information_hierarchy in Evidence. The other two
criteria use the same pair, but optimize over trees independently.
-/

namespace ProbeFork

open Probe

def pairsOnly := [2,2,2,2,2,2,2,2]
def singlesAndTriples := [1,1,2,2,2,2,3,3]

theorem info_seed_a : AdaptiveShape (information true) rows16 menu 3 pairsOnly := by
  apply adaptive_shape (t := infoTree) information_witnesses.2.1
  · decide +kernel
  · decide +kernel
  · rfl
  · exact Nat.zero_le _

theorem info_seed_b :
    AdaptiveShape (information false) rows16 menu 3 singlesAndTriples ∧
    FixedShape (information false) rows16 menu 3 singlesAndTriples := by
  have hs : [e,a,b].Sublist menu := by decide
  have hl : [e,a,b].length ≤ 3 := by decide
  have hp : (law (information false) rows16 [e,a,b]).Perm singlesAndTriples := by
    decide +kernel
  have h : AdaptiveShape (information false) rows16 menu 3 singlesAndTriples := by
    apply adaptive_shape (fits_batchTree hs hl)
    · rw [leaves_batch]
      exact hp
    · decide +kernel
    · rfl
    · decide +kernel
  exact ⟨h,h.fixed ⟨[e,a,b],hs,hl,hp⟩⟩

private theorem lifted_shapes (d : Nat) :
    let p := informationPair.stage d
    letI := p.eqQuery
    let qs := p.special :: p.old
    AdaptiveShape p.left p.rows qs (d+3) (copies pairsOnly d) ∧
    AdaptiveShape p.right p.rows qs (d+3) (copies singlesAndTriples d) ∧
    FixedShape p.right p.rows qs (d+3) (copies singlesAndTriples d) := by
  induction d with
  | zero => exact ⟨info_seed_a,info_seed_b⟩
  | succ d ih =>
    letI := (informationPair.stage d).eqQuery
    have hs := (List.nodup_cons.mp (information_hierarchy d).probes).1
    obtain ⟨l,r,f⟩ := ih
    exact ⟨l.step hs, r.step hs, f.step r hs⟩

theorem information_shapes (d : Nat) :
    let p := informationPair.stage d
    letI := p.eqQuery
    let qs := p.special :: p.old
    AdaptiveShape p.left p.rows qs (d+3) (copies pairsOnly d) ∧
    AdaptiveShape p.right p.rows qs (d+3) (copies singlesAndTriples d) ∧
    FixedShape p.left p.rows qs (d+3) (copies singlesAndTriples d) ∧
    FixedShape p.right p.rows qs (d+3) (copies singlesAndTriples d) := by
  letI := (informationPair.stage d).eqQuery
  obtain ⟨l,r,f⟩ := lifted_shapes d
  exact ⟨l,r,f.transfer (information_hierarchy d).matched,f⟩

variable {Q R A : Type} [LE A]

def AdaptiveMinimum [DecidableEq Q] (T : Table Q R) (rows : List R) (menu : List Q)
    (b : Nat) (C : List Nat → A) (v : A) : Prop :=
  (∀ t, Fits menu b t → v ≤ C (leaves T rows t)) ∧
  (∃ t, Fits menu b t ∧ C (leaves T rows t) = v)

def FixedMinimum (T : Table Q R) (rows : List R) (menu : List Q)
    (b : Nat) (C : List Nat → A) (v : A) : Prop :=
  (∀ qs : List Q, qs.Sublist menu → qs.length ≤ b → v ≤ C (law T rows qs)) ∧
  (∃ qs : List Q, qs.Sublist menu ∧ qs.length ≤ b ∧ C (law T rows qs) = v)

/-- The two fixed optima coincide with the right arm's adaptive optimum. -/
def Pair.Minima (p : Pair) (b : Nat) (C : List Nat → A) (x y : A) : Prop :=
  letI := p.eqQuery
  let qs := p.special :: p.old
  AdaptiveMinimum p.left p.rows qs b C x ∧ AdaptiveMinimum p.right p.rows qs b C y ∧
  FixedMinimum p.left p.rows qs b C y ∧ FixedMinimum p.right p.rows qs b C y

theorem information_minima (d : Nat) (C : List Nat → A)
    (dom : ∀ {p q : List Nat}, Envelope p q → C p ≤ C q)
    (perm : ∀ {p q : List Nat}, p.Perm q → C p = C q) :
    (informationPair.stage d).Minima (d+3) C
      (C (copies pairsOnly d)) (C (copies singlesAndTriples d)) := by
  letI := (informationPair.stage d).eqQuery
  obtain ⟨l,r,f,g⟩ := information_shapes d
  obtain ⟨t,ht,et⟩ := l.witness
  obtain ⟨u,hu,eu⟩ := r.witness
  obtain ⟨x,hx,bx,ex⟩ := f.witness
  obtain ⟨y,hy,by',ey⟩ := g.witness
  exact ⟨⟨fun _ h => dom (l.lower _ h), t, ht, perm et⟩,
    ⟨fun _ h => dom (r.lower _ h), u, hu, perm eu⟩,
    ⟨fun _ h b => dom (f.lower _ h b), x, hx, bx, perm ex⟩,
    ⟨fun _ h b => dom (g.lower _ h b), y, hy, by', perm ey⟩⟩

theorem information_product (d : Nat) :
    (informationPair.stage d).Minima (d+3) entropyProduct (65536^(2^d)) (186624^(2^d)) := by
  have h := information_minima d entropyProduct Envelope.product perm_product
  rw [product_copies, product_copies] at h
  exact h

theorem information_squares (d : Nat) :
    (informationPair.stage d).Minima (d+3) squareSum (2^d*32) (2^d*36) := by
  have h := information_minima d squareSum Envelope.squares perm_squares
  rw [squares_copies, squares_copies] at h
  exact h

/-- Exact ratio of the products. Taking base-two logarithms and dividing by
    16 times 2^d gives the information gap log₂(27/16)/8. -/
theorem information_ratio (d : Nat) :
    186624^(2^d) * 16^(2 * 2^d) = 65536^(2^d) * 27^(2 * 2^d) := by
  rw [Nat.pow_mul, Nat.pow_mul, ← Nat.mul_pow, ← Nat.mul_pow]

open Lean.Grind Std

variable [IntModule A] [LT A] [IsLinearOrder A] [LawfulOrderLT A] [OrderedAdd A]

theorem information_convex (d : Nat) {F : Nat → A} (hf : Convex F) :
    (informationPair.stage d).Minima (d+3) (cost F)
      ((2^d : Nat) • cost F pairsOnly) ((2^d : Nat) • cost F singlesAndTriples) := by
  have h := information_minima d (cost F) (fun e => e.convex hf) (cost_perm F)
  rw [cost_copies, cost_copies] at h
  exact h

/-- Strict convexity at size two alone suffices for strict separation. -/
theorem information_strict (d : Nat) {F : Nat → A} (hf : F 2 - F 1 < F 3 - F 2) :
    (2^d : Nat) • cost F pairsOnly < (2^d : Nat) • cost F singlesAndTriples := by
  have hs : cost F pairsOnly < cost F singlesAndTriples := by
    simp only [pairsOnly, singlesAndTriples, cost]
    grind
  exact (OrderedAdd.nsmul_lt_nsmul_iff _ hs).mpr (Nat.two_pow_pos _)

end ProbeFork
