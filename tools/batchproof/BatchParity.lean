import BatchScalar
import Lift

/-!
A parity split in the order used for fixed-batch statistics. The first
test of the new schedule reads the fresh bit. The old readings follow,
with one of them masked. The associated old word is obtained by XORing
the two shares, even when that test was last in the original schedule.
-/

namespace ProbeFork.Batch.Scalar
open Bits

variable {Q R : Type} {n : Nat}

def axes : {k : Nat} → Schedule Q k → List Q
  | 0, .done => []
  | _+1, .buy q d => q :: axes d

theorem axes_length (d : Schedule Q n) : (axes d).length = n := by
  induction d <;> simp [axes, *]

def promote : {k : Nat} → Schedule Q k → Schedule (Option Q) k
  | 0, .done => .done
  | _+1, .buy q d => .buy (some q) (promote d)

theorem axes_promote (d : Schedule Q n) : axes (promote d) = (axes d).map some := by
  induction d <;> simp [axes,promote, *]

theorem fresh_axes {qs : List Q} (h : qs.Nodup) : (more qs).Nodup := by
  suffices hs : (qs.map some).Nodup by simp [more,hs]
  induction qs with
  | nil => exact .nil
  | cons q qs ih =>
    obtain ⟨absent,distinct⟩ := List.nodup_cons.mp h
    rw [List.map_cons,List.nodup_cons]
    exact ⟨by simpa using absent, ih distinct⟩

theorem histogram_split (T : Table Q R) (rows : List R) (d : Schedule Q n)
    (q : Q) (x : Bits n) :
    histogram T rows d x = histogram T (keep T rows q false) d x
      + histogram T (keep T rows q true) d x := by
  induction d generalizing rows with
  | done => cases x; exact length_split T rows q
  | buy r rest ih =>
    cases x with
    | cons b x =>
      rw [histogram,histogram,histogram,keep_comm T rows q,keep_comm T rows q]
      exact ih _ _

variable [DecidableEq Q]

theorem fits_perm {a b : List Q} {t : Tree Q} (ht : Fits a n t) (p : a.Perm b) :
    Fits b n t := by
  induction ht generalizing b with
  | stop => exact .stop
  | ask hq _ _ l r => exact .ask (p.mem_iff.mp hq) (l (p.erase _)) (r (p.erase _))

theorem bellman_reorder (T : Table Q R) (rows : List R) (b : Nat)
    {a c : List Q} (p : a.Perm c) :
    bellman T rows a b = bellman T rows c b := by
  apply Nat.le_antisymm
  · obtain ⟨t,ht,e⟩ := bellman_attained T rows a b
    rw [← e]
    exact score_le T rows (fits_perm ht p)
  · obtain ⟨t,ht,e⟩ := bellman_attained T rows c b
    rw [← e]
    exact score_le T rows (fits_perm ht p.symm)

/-- The parity extension doubles the optimal count regardless of the
position of the split query. This uses the project's adaptive upper bound. -/
theorem split_value (T : Table Q R) (rows : List R) (b : Nat)
    {menu : List Q} {s : Q} (nd : menu.Nodup) (mem : s ∈ menu) :
    bellman (lift T s) (expand rows) (more menu) (b+1) = 2 * bellman T rows menu b := by
  have p := List.perm_cons_erase mem
  have q : (more menu).Perm (some s :: more (menu.erase s)) :=
    (List.Perm.cons none (p.map some)).trans (List.Perm.swap _ _ _)
  rw [bellman_reorder _ _ _ q, bellman_reorder T rows b p,
    bellman_lift T rows _ s nd.not_mem_erase]

/-- Membership of a probe in a two-group partition. -/
def group (s : Q) : {k : Nat} → Schedule Q k → Bits k → Option Bool
  | 0, .done, nil => none
  | _+1, .buy q d, cons a m => if q = s then some a else group s d m

variable {d : Schedule Q n} {s : Q} {m : Bits n} {a : Bool}

theorem group_mem (h : group s d m = some a) : s ∈ axes d := by
  induction d with
  | done => cases m; cases h
  | buy q d ih =>
    cases m with
    | cons c m =>
      by_cases e : q = s
      · exact List.mem_cons.mpr (.inl e.symm)
      · exact List.mem_cons_of_mem _ (ih (by simpa [group,e] using h))

theorem group_promote (h : group s d m = some a) :
    group (some s) (promote d) m = some a := by
  induction d with
  | done => cases m; cases h
  | buy q d ih =>
    cases m with
    | cons c m =>
      by_cases e : q = s
      · simpa [group,promote,e] using h
      · simp only [group,e,↓reduceIte] at h
        simpa [group,promote,e] using ih h

theorem group_flip (h : group s d m = some a) :
    group s d (flip m) = some (!a) := by
  induction d with
  | done => cases m; cases h
  | buy q d ih =>
    cases m with
    | cons c m =>
      by_cases e : q = s
      · simp [group,e] at h
        simp [flip,group,e,h]
      · simp only [group,e,↓reduceIte] at h
        simpa [flip,group,e] using ih h

/-- Collapse the share z and the masked coordinate into one old word. -/
def collapse (s : Q) (z : Bool) : {k : Nat} → Schedule Q k → Bits k → Bits k
  | 0, .done, nil => nil
  | _+1, .buy q d, cons b x =>
    cons (b ^^ ProbeFork.phase s z q) (collapse s z d x)

theorem collapse_away (absent : s ∉ axes d) (z : Bool) (x : Bits n) :
    collapse s z d x = x := by
  induction d with
  | done => cases x; rfl
  | buy q d ih =>
    cases x
    simp [axes] at absent
    simp [collapse,ProbeFork.phase,Ne.symm absent.1,ih absent.2]

theorem collapse_char (nd : (axes d).Nodup) (h : group s d m = some a)
    (z : Bool) (x : Bits n) :
    char m (collapse s z d x) = char (cons a m) (cons z x) := by
  induction d with
  | done => cases m; cases h
  | buy q rest ih =>
    obtain ⟨absent,distinct⟩ := List.nodup_cons.mp nd
    cases m with
    | cons c m =>
      cases x with
      | cons b x =>
        by_cases e : q = s
        · subst q
          simp [group] at h
          subst c
          cases b <;> cases a <;> cases z <;>
            simp [collapse,ProbeFork.phase,collapse_away absent,char]
        · simp only [group,e,↓reduceIte] at h
          have step := ih distinct h x
          cases c <;> cases b <;> cases a <;> cases z <;>
            simp [collapse,ProbeFork.phase,e,char] at step ⊢ <;> simp [step]

theorem collapse_phase (nd : (axes d).Nodup) (h : group s d m = some a)
    (z : Bool) (x : Bits n) :
    Batch.phase (collapse s z d x) = Batch.phase (cons z x) := by
  rw [← product_char m, ← product_char (cons a m), collapse_char nd h,
    collapse_char nd (group_flip h), flip]

theorem split_histogram (T : Table Q R) (rows : List R) (s : Q)
    (d : Schedule Q n) (z : Bool) (x : Bits n) :
    histogram (lift T s) (expand rows) (.buy none (promote d)) (cons z x) =
      histogram T rows d (collapse s z d x) := by
  rw [histogram,show (none : Option Q) = share s false from rfl,keep_share]
  have read (q : Q) (r : R) :
      lift T s (some q) (sectionRow T s false z r) = (T q r ^^ ProbeFork.phase s z q) := by
    by_cases e : q = s <;> simp [lift,sectionRow,ProbeFork.phase,e]
  induction d generalizing rows with
  | done => cases x; simp [histogram,collapse,promote]
  | buy q d ih =>
    cases x with
    | cons b x =>
      rw [promote,histogram,collapse,histogram,
          keep_map T _ some _ (ProbeFork.phase s z) read]
      exact ih _ _

end ProbeFork.Batch.Scalar
