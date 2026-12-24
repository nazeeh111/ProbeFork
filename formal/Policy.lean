import Sharp

/-!
A deterministic policy receives a function of the current survivor set,
along with all its previous observations. The observations for an unvisited
branch are unavailable. After the first paid choice we impose no constraint
on the policy other than the budget and legal probes.
-/

namespace ProbeFork

variable {Q R : Type}

/-- Indexed by subsets in menu order. The histogram includes zero cells,
    whose number also follows from the subset size and the nonzero cells. -/
structure Summary (Q : Type) where
  available : List Q
  labeled : List Q → List Nat
  histogram : List Q → Nat → Nat

abbrev Memory (Q : Type) := List (Summary Q × Q × Bool)
abbrev Rule (Q : Type) := Memory Q → Summary Q → Option Q

variable [DecidableEq Q]

def observe (T : Table Q R) (rows : List R) (qs : List Q) (k : Nat) : Summary Q :=
  ⟨qs,
    fun us => if us.Sublist qs ∧ us.length ≤ k then law T rows us else [],
    fun us n => if us.Sublist qs then (law T rows us).count n else 0⟩

variable {T U : Table Q R} {xs ys : List R} {menu base : List Q} {d k : Nat}

theorem SameView.observation_eq (h : SameView T U xs ys menu k) :
    observe T xs menu k = observe U ys menu k := by
  unfold observe
  congr 1
  · funext us
    split
    · rename_i hu
      exact (h us hu.1).2 hu.2
    · rfl
  · funext us n
    split
    · rename_i hu
      exact (h us hu).1.count_eq n
    · rfl

/-- At a history of j share purchases, this grants even the current labeled
    laws through order k-j. The rule can retain its complete memory. -/
def Follows (rule : Rule Q) (T : Table Q R) (rows : List R) (menu base : List Q)
    (memory : Memory Q) : Nat → Tree Q → Prop
  | 0, t => root t = rule memory (observe T rows menu 2)
  | n+1, t =>
    let view := observe T rows menu (n+3)
    root t = rule memory view ∧
    match t with
    | .stop => True
    | .ask q l r => q ∉ base →
      Follows rule T (keep T rows q false) (menu.erase q) base ((view,q,false)::memory) n l ∧
      Follows rule T (keep T rows q true) (menu.erase q) base ((view,q,true)::memory) n r

variable {rule : Rule Q} {memory : Memory Q} {t u : Tree Q}

theorem Follows.choice (h : Follows rule T xs menu base memory d t) :
    root t = rule memory (observe T xs menu (d+2)) := by
  cases d with
  | zero => exact h
  | succ d => exact h.1

theorem BeforePaid.common (h : BeforePaid T U xs ys menu base d)
    (ht : Fits menu (d+3) t) (hu : Fits menu (d+3) u)
    (ha : Follows rule T xs menu base memory d t)
    (hb : Follows rule U ys menu base memory d u) :
    CommonUntilPaid base d t u := by
  induction d using Nat.strongRecOn generalizing xs ys menu memory t u with
  | ind d ih =>
    have hv := h.view.observation_eq
    have he : root t = root u := by rw [ha.choice, hb.choice, hv]
    cases t <;> cases u <;> simp only [root, Option.some.injEq, reduceCtorEq] at he
    · exact .stop
    · rename_i q l r q' l' r'
      subst q'
      cases d with
      | zero => exact .paid (.inr rfl)
      | succ d =>
        by_cases hq : q ∈ base
        · exact .paid (.inl hq)
        cases ht with
        | ask hm hl hr =>
          cases hu with
          | ask _ hl' hr' =>
            rw [BeforePaid] at h
            rw [Follows] at ha hb
            rw [hv] at ha
            obtain ⟨al,ar⟩ := ha.2 hq
            obtain ⟨bl,br⟩ := hb.2 hq
            exact .free hq
              (ih d (Nat.lt_succ_self d) (h.2.2 q hm hq false) hl hl' al bl)
              (ih d (Nat.lt_succ_self d) (h.2.2 q hm hq true) hr hr' ar br)

/-- One common rule can use all permitted observations right up to its first
    paid choice. Even unrestricted continuations cannot beat this sum. -/
theorem switch_policy (d : Nat) :
    let p := switchPair.stage d
    letI := p.eqQuery
    let probes := p.special :: p.old
    let initial := switchPair.original d
    ∀ (policy : Rule p.Query) (left right : Tree p.Query),
      Fits probes (d+3) left → Fits probes (d+3) right →
      Follows policy p.left p.rows probes initial [] d left →
      Follows policy p.right p.rows probes initial [] d right →
      score p.left p.rows left + score p.right p.rows right ≤ 2^d*8 := by
  letI := (switchPair.stage d).eqQuery
  have h := switch_restriction d
  exact fun _ _ _ ht hu ha hb => h.score_bound ht hu (h.common ht hu ha hb)

/-- A transcript alone implements any fixed common tree. The most recent
    observation is stored at the head of the memory. -/
def subtree (t : Tree Q) : Memory Q → Tree Q
  | [] => t
  | (_,_,i) :: prior =>
    match subtree t prior with
    | .stop => .stop
    | .ask _ l r => if i then r else l

def treeRule (t : Tree Q) : Rule Q := fun history _ => root (subtree t history)

theorem follows_tree (t : Tree Q) (T : Table Q R) (xs : List R) (menu base : List Q)
    (memory : Memory Q) (d : Nat) :
    Follows (treeRule t) T xs menu base memory d (subtree t memory) := by
  induction d generalizing xs menu memory with
  | zero => rfl
  | succ d ih =>
    rw [Follows.eq_def]
    refine ⟨rfl, ?_⟩
    cases h : subtree t memory with
    | stop => exact trivial
    | ask q l r =>
      intro _
      have child (i : Bool) := ih (keep T xs q i) (menu.erase q)
        ((observe T xs menu (d+3), q, i) :: memory)
      simp only [subtree, h] at child
      exact ⟨child false, child true⟩

theorem Pair.Attains.implements {w : Pair} {a b : Nat} (h : w.Attains d a b) :
    let p := w.stage d
    letI := p.eqQuery
    let probes := p.special :: p.old
    ∃ (policy : Rule p.Query) (plan : Tree p.Query), Fits probes (d+3) plan ∧
      Follows policy p.left p.rows probes (w.original d) [] d plan ∧
      Follows policy p.right p.rows probes (w.original d) [] d plan ∧
      score p.left p.rows plan = a ∧ score p.right p.rows plan = b := by
  letI := (w.stage d).eqQuery
  obtain ⟨t,ht,_,hl,hr⟩ := h
  exact ⟨treeRule t, t, ht, follows_tree t _ _ _ _ [] d, follows_tree t _ _ _ _ [] d, hl, hr⟩

end ProbeFork
