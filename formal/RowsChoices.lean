import RowsMasks
import RowsBranches

/-!
Multiplicity of optimal sets. At every stage A has just one successful
set. In B, independent choice of any of the 16 seed sets on each of the
2^d auxiliary assignments gives pairwise distinct optimal success sets.
The construction need not exhaust the optimal sets in B.
-/

namespace ProbeFork.Rows.NamedMasks
open Family

abbrev p := twentyTwo.pair

abbrev SetChoice (d : Nat) := (Fin d → Bool) → Fin 16

def indexed (j : Fin 16) : Nat :=
  ((bestMasks armsB 3)[j.val]?).getD 0

theorem indexed_members : ∀ j : Fin 16, (indexed j,3) ∈ armsB := by
  decide +kernel

theorem indexed_distinct : ∀ j k : Fin 16, j = k ∨
    ∃ x ∈ List.range 22, (indexed j).testBit x ≠ (indexed k).testBit x := by
  decide +kernel

theorem base_choice (j : Fin 16) :
    ∃ t, Chosen p false 3 0 (fun _ x => (indexed j).testBit x) t := by
  have mem : (indexed j,3) ∈ outcomes (twentyTwo.read false) (List.range 22) six 3 := by
    rw [certified_B]
    exact indexed_members j
  obtain ⟨t,fit,res⟩ := Family.complete.mp mem
  have h : Witness (twentyTwo.read true) (twentyTwo.read false) (List.range 22) oldSix 5
      2 22 4 3 3 := named22
  have best : bellman (twentyTwo.read false) (List.range 22) six 3 = 3 := h.right.value
  refine ⟨t,fit,?_,?_⟩
  · change score (twentyTwo.read false) (List.range 22) t =
      bellman (twentyTwo.read false) (List.range 22) six 3
    rw [best,← result_score,res]
  · intro x hx _
    change Nat at x
    change x ∈ List.range 22 at hx
    change hit (twentyTwo.read false) (List.range 22) x t = (indexed j).testBit x
    rw [← result_hit _ hx,res]

def selected {d : Nat} (which : SetChoice d) (t : Tree (p.stage d).Query) : Prop :=
  Chosen p false 3 d (fun z x => (indexed (which z)).testBit x) t

theorem all_choices {d : Nat} (which : SetChoice d) :
    ∃ t, selected which t :=
  every_branch (p := p) (a := false) (b := 3) (by change 5 ∉ oldSix; decide) d
    (fun z x => (indexed (which z)).testBit x) (fun z => base_choice (which z))

theorem choices_distinct {d : Nat} {left right : SetChoice d}
    {t u : Tree (p.stage d).Query} (ht : selected left t) (hu : selected right u)
    (same : ∀ w ∈ (p.stage d).rows,
      hit (p.stage d).right (p.stage d).rows w t =
        hit (p.stage d).right (p.stage d).rows w u) : left = right := by
  funext z
  rcases indexed_distinct (left z) (right z) with eq | ⟨x,hx,hne⟩
  · exact eq
  · have h := same _ (copy_mem (p := p) hx z)
    exact False.elim (hne (((ht.2.2 x hx z).symm.trans h).trans (hu.2.2 x hx z)))

def OptimalA (d : Nat) (t : Tree (p.stage d).Query) : Prop :=
  let s := p.stage d
  letI := s.eqQuery
  Fits (s.special :: s.old) (3+d) t ∧
    score s.left s.rows t = bellman s.left s.rows (s.special :: s.old) (3+d)

theorem mandatory_exact {d : Nat} {t : Tree (p.stage d).Query} (h : OptimalA d t)
    (x : Nat) (hx : x ∈ List.range 22) (z : Fin d → Bool) :
    hit (p.stage d).left (p.stage d).rows (copy p d x z) t = decide (x ∈ mandatory) := by
  letI := (p.stage d).eqQuery
  let read := hit (p.stage d).left (p.stage d).rows (copy p d x z) t
  have price := copied_prices true x hx read d z
  have free : Within (p.stage d).left (p.stage d).rows
      ((p.stage d).special :: (p.stage d).old) (3+d) (copy p d x z) read 0 :=
    ⟨t,h.1,rfl,Nat.le_of_eq h.2.symm⟩
  obtain ⟨j,eq,le⟩ := (price 0).mp free
  have zero := Nat.eq_zero_of_le_zero le
  subst j
  change read = _
  cases hr : read
  · rw [hr] at eq
    by_cases he : x ∈ mandatory <;> simp [cost,he] at eq ⊢
  · rw [hr] at eq
    by_cases he : x ∈ mandatory <;> by_cases hc : x ∈ costly <;> simp [cost,he,hc] at eq ⊢

theorem unique_A {d : Nat} {t u : Tree (p.stage d).Query}
    (ht : OptimalA d t) (hu : OptimalA d u) (w : (p.stage d).Row) (hw : w ∈ (p.stage d).rows) :
    hit (p.stage d).left (p.stage d).rows w t =
    hit (p.stage d).left (p.stage d).rows w u := by
  obtain ⟨x,hx,z,rfl⟩ := copy_surjective p d w hw
  exact (mandatory_exact ht x hx z).trans (mandatory_exact hu x hx z).symm

end ProbeFork.Rows.NamedMasks
