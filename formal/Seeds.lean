import Decision

/-!
The two finite pairs from probefork/hierarchy.py. These inputs are column masks.
Bit i is the answer on row i. The seventh, control column is outside both pairs.
-/

namespace ProbeFork

variable {Q R : Type}

/-- Equality of indexed multisets at every order, and word-by-word equality through k.
The permutations include zero counts, a slightly stronger presentation of the check. -/
def SameView (T U : Table Q R) (rows other : List R) (menu : List Q) (k : Nat) : Prop :=
  ∀ qs : List Q, qs.Sublist menu →
    (law T rows qs).Perm (law U other qs) ∧ (qs.length ≤ k → law T rows qs = law U other qs)

/-- Both arms start from the same rows. After conditioning, survivor lists can differ. -/
def Matched (T U : Table Q R) (rows : List R) (menu : List Q) (k : Nat) : Prop :=
  SameView T U rows rows menu k

theorem Matched.profiles {T U : Table Q R} {rows : List R} {menu qs : List Q} {k : Nat}
    (h : Matched T U rows menu k) (hs : qs.Sublist menu) :
    (profile T rows qs).Perm (profile U rows qs) :=
  (h qs hs).1.filter _

theorem matched_by_enumeration {T U : Table Q R} {rows : List R} {menu : List Q} {k : Nat}
    (h : ∀ qs ∈ subsets menu,
      (law T rows qs).Perm (law U rows qs) ∧ (qs.length ≤ k → law T rows qs = law U rows qs)) :
    Matched T U rows menu k :=
  fun qs hs => h qs (mem_subsets.mpr hs)

inductive Probe where
  | a | b | c | d | e
  deriving DecidableEq

open Probe Tree

def ordinary := [a, b, c, d]
/-- The distinguished probe is first in the indexing used for sublists.
The vector arguments below retain the printed order a,b,c,d,e. -/
def menu := e :: ordinary

def select (va vb vc vd ve : Nat) : Probe → Nat
  | a => va
  | b => vb
  | c => vc
  | d => vd
  | e => ve

def masks (ma mb mc md me : Nat) : Table Probe Nat :=
  fun q i => (select ma mb mc md me q).testBit i

def switch (plus : Bool) := masks 28426 46940 65200 634 (if plus then 7305 else 57478)
def spectrum (plus : Bool) := masks 346 57 981 666 (if plus then 195 else 780)

def rows16 := List.range 16
def rows10 := List.range 10

theorem subset_count : (subsets menu).length = 32 ∧ (subsets menu).Nodup := by
  decide +kernel

theorem ordinary_same (q : Probe) (hq : q ∈ ordinary) :
    switch true q = switch false q ∧ spectrum true q = spectrum false q := by
  cases q <;> first | exact ⟨rfl, rfl⟩ | cases (by decide : e ∉ ordinary) hq

theorem switch_matched : Matched (switch true) (switch false) rows16 menu 2 := by
  apply matched_by_enumeration
  decide +kernel

theorem spectrum_matched : Matched (spectrum true) (spectrum false) rows10 menu 2 := by
  apply matched_by_enumeration
  decide +kernel

/-- Labeled matching really ends at order two, even though all profiles agree. -/
theorem unequal_triples :
    law (switch true) rows16 [a,b,e] ≠ law (switch false) rows16 [a,b,e] ∧
    law (spectrum true) rows10 [a,b,e] ≠ law (spectrum false) rows10 [a,b,e] := by
  decide +kernel

theorem switch_upgrade (plus : Bool) :
    (profile (switch plus) rows16 ordinary).Perm (List.replicate 10 1 ++ [2,2,2]) ∧
    profile (switch plus) rows16 menu = List.replicate 16 1 := by
  cases plus <;> decide +kernel

theorem spectrum_upgrade (plus : Bool) :
    (profile (spectrum plus) rows10 ordinary).Perm (List.replicate 6 1 ++ [2,2]) ∧
    profile (spectrum plus) rows10 menu = List.replicate 10 1 := by
  cases plus <;> decide +kernel

/-- Each reported value comes with a universal upper bound and a legal attaining plan. -/
def Guarantees (T : Table Probe Nat) (rows : List Nat)
    (adaptive nonadaptive va vb vc vd ve : Nat) : Prop :=
  Optimum T rows menu 3 adaptive ∧
  FixedOptimum T rows menu 3 nonadaptive ∧
  ∀ q, ForcedOptimum T rows menu 2 q (select va vb vc vd ve q)

private theorem guarantees {T : Table Probe Nat} {rows : List Nat}
    {adaptive nonadaptive va vb vc vd ve : Nat}
    (ha : bellman T rows menu 3 = adaptive)
    (hf : fixed T rows menu 3 = nonadaptive)
    (hq : ∀ q, forced T rows menu 2 q = select va vb vc vd ve q) :
    Guarantees T rows adaptive nonadaptive va vb vc vd ve := by
  subst adaptive nonadaptive
  refine ⟨bellman_exact _ _ _ _, fixed_exact _ _ _ _, ?_⟩
  intro q
  rw [← hq q]
  exact forced_exact _ _ _ (by cases q <;> decide)

theorem switch_plus : Guarantees (switch true) rows16 5 3 4 4 4 5 3 :=
  guarantees rfl rfl (by intro q; cases q <;> rfl)

theorem switch_minus : Guarantees (switch false) rows16 4 3 3 4 4 3 3 :=
  guarantees rfl rfl (by intro q; cases q <;> rfl)

theorem spectrum_plus : Guarantees (spectrum true) rows10 7 6 6 6 5 6 7 :=
  guarantees rfl rfl (by intro q; cases q <;> rfl)

theorem spectrum_minus : Guarantees (spectrum false) rows10 6 6 6 6 5 6 6 :=
  guarantees rfl rfl (by intro q; cases q <;> rfl)

/-! ## A common first action and explicit trees -/

def root : Tree Q → Option Q
  | stop => none
  | ask q _ _ => some q

/-- Even if the two continuations can differ after buying the same first probe,
    the sum of the two counts is at most eight. This includes common stopping. -/
theorem switch_common_bound (t u : Tree Probe) (ht : Fits menu 3 t) (hu : Fits menu 3 u)
    (h : root t = root u) :
    score (switch true) rows16 t + score (switch false) rows16 u ≤ 8 := by
  cases t <;> cases u <;> simp only [root, Option.some.injEq, reduceCtorEq] at h
  · decide +kernel
  · rename_i q l r q' l' r'
    subst q'
    apply Nat.le_trans (Nat.add_le_add ((switch_plus.2.2 q).1 l r ht)
      ((switch_minus.2.2 q).1 l' r' hu))
    cases q <;> decide

/-- A finite coin space can repeat any paired plans with arbitrary multiplicities. -/
theorem switch_mixture (plans : List (Tree Probe × Tree Probe))
    (h : ∀ p ∈ plans, Fits menu 3 p.1 ∧ Fits menu 3 p.2 ∧ root p.1 = root p.2) :
    (plans.map fun p => score (switch true) rows16 p.1 +
      score (switch false) rows16 p.2).sum + plans.length ≤ (5 + 4) * plans.length := by
  induction plans with
  | nil => decide
  | cons p ps ih =>
    obtain ⟨ht, hu, hr⟩ := h p List.mem_cons_self
    have hp := switch_common_bound _ _ ht hu hr
    have hps := ih (fun p' hp' => h p' (List.mem_cons_of_mem _ hp'))
    rw [List.map_cons, List.sum_cons, List.length_cons, Nat.mul_succ]
    omega

/-- Breadth-first order. The zero branch comes first. -/
def three (q q0 q1 q00 q01 q10 q11 : Probe) : Tree Probe :=
  ask q (ask q0 (ask q00 stop stop) (ask q01 stop stop))
    (ask q1 (ask q10 stop stop) (ask q11 stop stop))

def treeB := three b c a a d e e
def treeD := three d e b b c a e
def treeE := three e c a a b d c

theorem switch_witness_b :
    Fits menu 3 treeB ∧ score (switch true) rows16 treeB = 4 ∧
      score (switch false) rows16 treeB = 4 := by
  refine ⟨?_, rfl, rfl⟩
  repeat' first | apply Fits.ask | exact Fits.stop | decide

theorem switch_witness_d :
    Fits menu 3 treeD ∧ score (switch true) rows16 treeD = 5 ∧
      score (switch false) rows16 treeD = 3 := by
  refine ⟨?_, rfl, rfl⟩
  repeat' first | apply Fits.ask | exact Fits.stop | decide

theorem spectrum_witness :
    Fits menu 3 treeE ∧ score (spectrum true) rows10 treeE = 7 ∧
      score (spectrum false) rows10 treeE = 6 := by
  refine ⟨?_, rfl, rfl⟩
  repeat' first | apply Fits.ask | exact Fits.stop | decide

end ProbeFork
