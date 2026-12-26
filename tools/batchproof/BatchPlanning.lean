import BatchWidth
import Decision

/-!
The bridge to ProbeFork's decision trees. Reindex the per-batch summaries
in trajectory order. If the resulting count faces and final yields match
for every affordable full-length schedule, every legal adaptive tree has
the same score and expenditure, including trees with early stops.
-/

namespace ProbeFork.Batch
open Bits

inductive Schedule (Q : Type) : Nat → Type where
  | done : Schedule Q 0
  | buy (q : Q) (rest : Schedule Q n) : Schedule Q (n+1)

variable {Q R S : Type} {n : Nat}

def histogram (T : Table Q R) (rs : List R) : {b : Nat} → Schedule Q b → Counts b
  | 0, .done, nil => rs.length
  | _+1, .buy q rest, cons b x => histogram T (keep T rs q b) rest x

def purchases (T : Table Q R) (rs : List R) : Tree Q → Nat
  | .stop => 0
  | .ask q l r => rs.length + purchases T (keep T rs q false) l
                          + purchases T (keep T rs q true) r

private theorem split_length (T : Table Q R) (rs : List R) (q : Q) :
    rs.length = (keep T rs q false).length + (keep T rs q true).length := by
  induction rs with
  | nil => rfl
  | cons a rs ih =>
    unfold keep at ih ⊢
    cases h : T q a <;> simp [h] at ih ⊢ <;> omega

theorem budget_mass (T : Table Q R) (rs : List R) (d : Schedule Q n) :
    total (mass (histogram T rs d)) = (rs.length : Int) := by
  induction d generalizing rs with
  | done => rfl
  | buy q rest ih =>
    rw [total,split_length T rs q,Int.natCast_add,← ih,← ih]
    rfl

theorem Faces.same_sum {a b : Counts (n+1)} (h : Faces a b) :
    total (mass a) = total (mass b) := by
  let m := cons false (uniform true n)
  have hm : Face m := by simp [Face,m,weight,weight_full]
  have hv : Vanish m (fun x => mass a x - mass b x) := by
    intro y
    rw [project_sub,h _ hm,Int.sub_self]
  have low := vanish_of_sub hv (sub_empty m) (uniform false _)
  rw [project_none,total_sub] at low
  omega

variable [DecidableEq Q]

def legal (menu : List Q) : {b : Nat} → Schedule Q b → Prop
  | 0, .done => True
  | _+1, .buy q rest => q ∈ menu ∧ legal (menu.erase q) rest

theorem extend_schedule (menu : List Q) (n : Nat) (ok : n ≤ menu.length) :
    ∃ d : Schedule Q n, legal menu d := by
  induction n generalizing menu with
  | zero => exact ⟨.done,by trivial⟩
  | succ n ih =>
    cases menu with
    | nil => cases ok
    | cons q qs =>
      obtain ⟨rest,hr⟩ := ih qs (Nat.le_of_succ_le_succ ok)
      exact ⟨.buy q rest,List.mem_cons_self,by simpa using hr⟩

/-- This predicate retains only count margins, plus the yield of
the final test under each possible sequence of its predecessors. -/
def Equivalent (T : Table Q R) (U : Table Q S) (rs : List R) (ss : List S)
    (menu : List Q) (b : Nat) : Prop :=
  ∀ d : Schedule Q b, legal menu d →
    Faces (histogram T rs d) (histogram U ss d) ∧
    SameYield (histogram T rs d) (histogram U ss d)

variable {T : Table Q R} {U : Table Q S} {rs : List R} {ss : List S}
  {menu : List Q} {q : Q}

theorem Equivalent.length (same : Equivalent T U rs ss menu (n+1)) (ok : n+1 ≤ menu.length) :
    rs.length = ss.length := by
  obtain ⟨d,hd⟩ := extend_schedule menu (n+1) ok
  have eq := (same d hd).1.same_sum
  rw [budget_mass,budget_mass] at eq
  omega

theorem Equivalent.after (same : Equivalent T U rs ss menu (n+1))
    (hq : q ∈ menu) (b : Bool) :
    Equivalent T U (keep T rs q b) (keep U ss q b) (menu.erase q) n := by
  intro d hd
  obtain ⟨hf,hy⟩ := same (.buy q d) ⟨hq,hd⟩
  refine ⟨hf.slice b,?_⟩
  intro m hm y
  exact hy (cons true m) (by simpa [Face,weight] using hm) (cons b y)

theorem Equivalent.last (same : Equivalent T U rs ss menu 1) (hq : q ∈ menu) :
    singleton (keep T rs q false) + singleton (keep T rs q true) =
    singleton (keep U ss q false) + singleton (keep U ss q true) := by
  have h := (same (.buy q .done) ⟨hq,by trivial⟩).2 (cons false nil)
    (by rfl) (cons false nil)
  simp only [project,win,histogram] at h
  unfold singleton
  split <;> split <;> split <;> split <;> simp_all

theorem every_tree (same : Equivalent T U rs ss menu (n+1))
    (enough : n+1 ≤ menu.length) {t : Tree Q} (fit : Fits menu (n+1) t) :
    score T rs t = score U ss t ∧ purchases T rs t = purchases U ss t := by
  induction n generalizing menu rs ss t with
  | zero =>
    have len := same.length enough
    cases fit with
    | stop => simp [score,purchases,singleton,len]
    | ask hq l r =>
      cases l
      cases r
      exact ⟨same.last hq,by simp [purchases,len]⟩
  | succ n ih =>
    have len := same.length enough
    cases fit with
    | stop => simp [score,purchases,singleton,len]
    | @ask _ _ q l r hq hl hr =>
      have ll := (List.perm_cons_erase hq).length_eq
      rw [List.length_cons] at ll
      have le : n+1 ≤ (menu.erase q).length := by omega
      obtain ⟨ls,lc⟩ := ih (same.after hq false) le hl
      obtain ⟨rs',rc⟩ := ih (same.after hq true) le hr
      exact ⟨by rw [score,score,ls,rs'], by rw [purchases,purchases,len,lc,rc]⟩

/-- A value-cost pair is feasible if an actual decision tree attains it.
The predicate `P` can impose any further condition on the tree, for
example opening with a particular test. -/
def feasible (T : Table Q R) (rs : List R) (menu : List Q) (b : Nat)
    (P : Tree Q → Prop) (v c : Nat) : Prop :=
  ∃ t, Fits menu b t ∧ P t ∧ score T rs t = v ∧ purchases T rs t = c

theorem feasible_iff (same : Equivalent T U rs ss menu (n+1)) (ok : n+1 ≤ menu.length)
    (P : Tree Q → Prop) (v c : Nat) :
    feasible T rs menu (n+1) P v c ↔ feasible U ss menu (n+1) P v c := by
  constructor
  · rintro ⟨t,ht,hp,hv,hc⟩
    obtain ⟨a,b⟩ := every_tree same ok ht
    exact ⟨t,ht,hp,a.symm.trans hv,b.symm.trans hc⟩
  · rintro ⟨t,ht,hp,hv,hc⟩
    obtain ⟨a,b⟩ := every_tree same ok ht
    exact ⟨t,ht,hp,a.trans hv,b.trans hc⟩

theorem Equivalent.optimum (same : Equivalent T U rs ss menu (n+1))
    (ok : n+1 ≤ menu.length) :
    bellman T rs menu (n+1) = bellman U ss menu (n+1) := by
  apply Nat.le_antisymm
  · obtain ⟨t,ht,e⟩ := bellman_attained T rs menu (n+1)
    rw [← e, (every_tree same ok ht).1]
    exact score_le U ss ht
  · obtain ⟨t,ht,e⟩ := bellman_attained U ss menu (n+1)
    rw [← e, ← (every_tree same ok ht).1]
    exact score_le T rs ht

theorem Equivalent.openings (same : Equivalent T U rs ss menu (n+1))
    (ok : n+1 ≤ menu.length) (hq : q ∈ menu) :
    forced T rs menu n q = forced U ss menu n q := by
  apply Nat.le_antisymm
  · obtain ⟨l,r,fit,e⟩ := (forced_exact T rs n hq).2
    rw [← e, (every_tree same ok fit).1]
    exact (forced_exact U ss n hq).1 l r fit
  · obtain ⟨l,r,fit,e⟩ := (forced_exact U ss n hq).2
    rw [← e, ← (every_tree same ok fit).1]
    exact (forced_exact T rs n hq).1 l r fit

/-- Supply the shared summaries in the requested order. The anchor
is common and may be any compatible completion of the summary. -/
def Matches (D : Schedule Q n → Family n) (anchor : Schedule Q n → Counts n)
    (T : Table Q R) (rs : List R) (menu : List Q) : Prop :=
  ∀ d, legal menu d → Compatible (D d) (anchor d) (histogram T rs d)

theorem using_one {D : Schedule Q n → Family n} {anchor : Schedule Q n → Counts n}
    (cover : ∀ d, legal menu d → Cover (D d))
    (a : Matches D anchor T rs menu) (b : Matches D anchor U ss menu)
    (same : ∀ d, legal menu d →
      one (anchor d) (histogram T rs d) = one (anchor d) (histogram U ss d)) :
    Equivalent T U rs ss menu n := by
  intro d hd
  have ca := a d hd
  have cb := b d hd
  exact ⟨ca.facesBetween cb, same_yield_of_pattern (one_bit (cover d hd)
    ca.counts cb.counts ca.reports cb.reports (same d hd))⟩

theorem using_two
    (same : ∀ d : Schedule Q n, legal menu d →
      let t := histogram T rs d
      let u := histogram U ss d
      Faces t u ∧ total (win t) = total (win u) ∧ two t = two u) :
    Equivalent T U rs ss menu n := by
  intro d hd
  obtain ⟨h,p,q⟩ := same d hd
  exact ⟨h,same_yield_of_pattern (two_bits h p q)⟩

theorem using_zero {D : Schedule Q n → Family n}
    (all : ∀ d, legal menu d → ∀ m, Face m → Provided (D d) m)
    (same : ∀ d, legal menu d → Compatible (D d) (histogram T rs d) (histogram U ss d)) :
    Equivalent T U rs ss menu n := by
  intro d hd
  obtain ⟨h,r⟩ := same d hd
  exact ⟨h,zero_bits (all d hd) r⟩

end ProbeFork.Batch
