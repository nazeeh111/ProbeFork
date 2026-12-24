import Decision

/-!
The general lower bound in docs/minimum.md. Input data are counts of the
cylinders of exactly k distinct probes. Menus list each probe once. No
agreement of higher-order profiles or shared ordinary probes is assumed.
-/

namespace ProbeFork

variable {Q R S : Type}

theorem length_split (T : Table Q R) (rows : List R) (q : Q) :
    rows.length = (keep T rows q false).length + (keep T rows q true).length := by
  induction rows with
  | nil => rfl
  | cons r rows ih =>
    unfold keep at *
    cases h : T q r <;> simp [h] at ih ⊢ <;> omega

theorem keep_comm (T : Table Q R) (rows : List R) (q r : Q) (i j : Bool) :
    keep T (keep T rows q i) r j = keep T (keep T rows r j) q i := by
  simp only [keep, List.filter_filter, Bool.and_comm]

theorem score_le_rows (T : Table Q R) (rows : List R) (t : Tree Q) :
    score T rows t ≤ rows.length := by
  induction t generalizing rows with
  | stop =>
    rw [score, singleton]
    split <;> omega
  | ask q l r hl hr =>
    exact Nat.le_trans (Nat.add_le_add (hl _) (hr _)) (Nat.le_of_eq (length_split T rows q).symm)

/-- Remaining rows at a specified word, including the case of zero survivors. -/
def alive (T : Table Q R) (rows : List R) : List (Q × Bool) → List R
  | [] => rows
  | (q,i) :: path => alive T (keep T rows q i) path

variable [DecidableEq Q]

def allowed (menu : List Q) : List (Q × Bool) → Prop
  | [] => True
  | (q,_) :: path => q ∈ menu ∧ allowed (menu.erase q) path

/-- Every complete word occurs at most once. -/
def Resolves (T : Table Q R) (rows : List R) (menu : List Q) : Prop :=
  ∀ path, allowed menu path → path.length = menu.length → (alive T rows path).length ≤ 1

/-- Agreement on the count at every labeled word of length k. -/
def SameCounts (T : Table Q R) (U : Table Q S) (rows : List R) (other : List S)
    (menu : List Q) (k : Nat) : Prop :=
  ∀ path, allowed menu path → path.length = k →
    (alive T rows path).length = (alive U other path).length

variable {T : Table Q R} {U : Table Q S} {rows : List R} {other : List S}
  {menu : List Q} {q : Q} {k : Nat}

theorem Resolves.after (h : Resolves T rows menu) (hq : q ∈ menu) (i : Bool) :
    Resolves T (keep T rows q i) (menu.erase q) := by
  intro path hp hl
  apply h ((q,i) :: path) ⟨hq, hp⟩
  exact (congrArg Nat.succ hl).trans (List.perm_cons_erase hq).length_eq.symm

theorem SameCounts.after (h : SameCounts T U rows other menu (k+1))
    (hq : q ∈ menu) (i : Bool) :
    SameCounts T U (keep T rows q i) (keep U other q i) (menu.erase q) k := by
  intro path hp hl
  exact h ((q,i) :: path) ⟨hq, hp⟩ (congrArg Nat.succ hl)

theorem bellman_le_rows (T : Table Q R) (rows : List R) (menu : List Q) (b : Nat) :
    bellman T rows menu b ≤ rows.length := by
  obtain ⟨t, _, ht⟩ := bellman_attained T rows menu b
  rw [← ht]
  exact score_le_rows _ _ _

theorem bellman_full (hr : Resolves T rows menu) (hb : menu.length ≤ k) :
    bellman T rows menu k = rows.length := by
  apply Nat.le_antisymm (bellman_le_rows _ _ _ _)
  induction menu generalizing rows k with
  | nil =>
    have hs : rows.length ≤ 1 := hr [] trivial rfl
    have he : singleton rows = rows.length := by
      rw [singleton]
      split <;> omega
    cases k with
    | zero => exact (Nat.le_of_eq he.symm)
    | succ k => rw [bellman_succ]; exact Nat.le_trans (Nat.le_of_eq he.symm) (base_le_best _ _ _)
  | cons q qs ih =>
    cases k with
    | zero => cases hb
    | succ k =>
      have hq : q ∈ q :: qs := List.mem_cons_self
      have child (i : Bool) := hr.after hq i
      simp only [List.erase_cons_head] at child
      rw [bellman_succ]
      apply Nat.le_trans _ (le_best hq _ _)
      rw [forced, List.erase_cons_head, length_split T rows q]
      exact Nat.add_le_add (ih (child false) (Nat.le_of_succ_le_succ hb))
        (ih (child true) (Nat.le_of_succ_le_succ hb))

/-! ## One purchase and two remaining tests -/

private def win (n : Nat) : Nat := if n = 1 then 1 else 0

private def finalChoice (x y z w : Nat) : Nat :=
  max (win (x+y) + win (z+w))
    (max (win (x+z) + win (y+w)) (win (x+y+(z+w))))

/-- The four suffix multiplicities are bits. Check the 16 possibilities, including
    the empty cell. Only their sum survives the maximization over the last test. -/
private theorem final_identity (x y z w : Nat) (hx : x ≤ 1) (hy : y ≤ 1)
    (hz : z ≤ 1) (hw : w ≤ 1) :
    finalChoice x y z w = min (x+y+(z+w)) (4 - (x+y+(z+w))) := by
  have all : ∀ a b c d : Fin 2,
      finalChoice a.val b.val c.val d.val =
      min (a.val+b.val+(c.val+d.val)) (4 - (a.val+b.val+(c.val+d.val))) := by
    decide +kernel
  exact all ⟨x, Nat.lt_succ_of_le hx⟩ ⟨y, Nat.lt_succ_of_le hy⟩
    ⟨z, Nat.lt_succ_of_le hz⟩ ⟨w, Nat.lt_succ_of_le hw⟩

theorem last_purchase {r : Q} (hr : Resolves T rows [q,r]) :
    bellman T rows [q,r] 1 = min rows.length (4 - rows.length) := by
  let cell (i j : Bool) := (keep T (keep T rows q i) r j).length
  have small (i j : Bool) : cell i j ≤ 1 := by
    apply hr [(q,i), (r,j)] _ rfl
    simp [allowed]
  have hq (i : Bool) : (keep T rows q i).length = cell i false + cell i true :=
    length_split T (keep T rows q i) r
  have hr' (j : Bool) : (keep T rows r j).length = cell false j + cell true j := by
    unfold cell
    rw [keep_comm T rows q r false j, keep_comm T rows q r true j]
    exact length_split T _ q
  rw [bellman_succ, best, best, best, forced, forced]
  simp only [bellman, singleton, length_split T rows q, hq, hr']
  exact final_identity _ _ _ _ (small false false) (small false true)
    (small true false) (small true true)

/-! ## The bound at every order -/

omit [DecidableEq Q] in
theorem best_congr {base otherBase : Nat} {f g : Q → Nat}
    (hb : base = otherBase) (h : ∀ q ∈ menu, f q = g q) :
    best base f menu = best otherBase g menu := by
  induction menu with
  | nil => exact hb
  | cons q qs ih =>
    rw [best, best, h q List.mem_cons_self, ih (fun r hr => h r (List.mem_cons_of_mem q hr))]

private theorem erase_length (hq : q ∈ menu) (hm : menu.length = k + 1) :
    (menu.erase q).length = k :=
  Nat.succ.inj ((List.perm_cons_erase hq).length_eq.symm.trans hm)

/-- Exactly k labeled probes suffice. The induction also reconstructs the parent
    cell size, needed for the option to stop before the budget runs out. -/
theorem two_missing (hm : menu.length = k + 2)
    (hr : Resolves T rows menu) (hu : Resolves U other menu)
    (hc : SameCounts T U rows other menu k) :
    rows.length = other.length ∧
    bellman T rows menu (k+1) = bellman U other menu (k+1) := by
  induction k generalizing menu rows other with
  | zero =>
    have he : rows.length = other.length := hc [] trivial rfl
    refine ⟨he, ?_⟩
    obtain ⟨q, r, rfl⟩ : ∃ q r, menu = [q,r] := by
      match menu with
      | [q,r] => exact ⟨q,r,rfl⟩
      | [] | [_] | _ :: _ :: _ :: _ => simp at hm
    rw [last_purchase hr, last_purchase hu, he]
  | succ k ih =>
    have child (q : Q) (hq : q ∈ menu) (i : Bool) :=
      ih (erase_length hq hm) (hr.after hq i) (hu.after hq i) (hc.after hq i)
    have he : rows.length = other.length := by
      obtain ⟨q, hq⟩ : ∃ q, q ∈ menu := by
        cases menu with
        | nil => simp at hm
        | cons q _ => exact ⟨q, List.mem_cons_self⟩
      rw [length_split T rows q, length_split U other q,
        (child q hq false).1, (child q hq true).1]
    refine ⟨he, ?_⟩
    rw [bellman_succ, bellman_succ]
    apply best_congr (by rw [singleton, singleton, he])
    intro q hq
    rw [forced, forced, (child q hq false).2, (child q hq true).2]

/-- A gap at budget k+1 forces at least k+3 probes. -/
theorem minimum_menu (hr : Resolves T rows menu) (hu : Resolves U other menu)
    (hn : rows.length = other.length) (hc : SameCounts T U rows other menu k)
    (hgap : bellman T rows menu (k+1) ≠ bellman U other menu (k+1)) :
    k + 3 ≤ menu.length := by
  by_cases hf : menu.length ≤ k+1
  · exact False.elim (hgap ((bellman_full hr hf).trans (hn.trans (bellman_full hu hf).symm)))
  by_cases hm : menu.length = k + 2
  · exact False.elim (hgap (two_missing hm hr hu hc).2)
  omega

/-- At an open leaf of the prefix, reoptimize all remaining purchases. -/
def complete (T : Table Q R) (rows : List R) (menu : List Q) : Nat → Tree Q → Nat
  | b, .stop => bellman T rows menu b
  | 0, .ask _ _ _ => singleton rows
  | b+1, .ask q l r =>
    complete T (keep T rows q false) (menu.erase q) b l +
    complete T (keep T rows q true) (menu.erase q) b r

/-- A completion may graft any tree onto each open leaf, preserving the prefix. -/
inductive Extends : Tree Q → Tree Q → Prop where
  | leaf {u} : Extends .stop u
  | node {x l r l' r'} (hl : Extends l l') (hr : Extends r r') :
      Extends (.ask x l r) (.ask x l' r')

theorem Fits.more_budget {t : Tree Q} (ht : Fits menu k t) : Fits menu (k+1) t := by
  induction ht with
  | stop => exact .stop
  | ask hq _ _ ihl ihr => exact .ask hq ihl ihr

theorem complete_exact {t : Tree Q} (ht : Fits menu k t) :
    (∀ u, Fits menu k u → Extends t u → score T rows u ≤ complete T rows menu k t) ∧
    (∃ u, Fits menu k u ∧ Extends t u ∧ score T rows u = complete T rows menu k t) := by
  induction ht generalizing rows with
  | @stop menu b =>
    obtain ⟨u, hu, he⟩ := bellman_attained T rows menu b
    simp only [complete]
    exact ⟨fun _ h _ => score_le T rows h, u, hu, .leaf, he⟩
  | @ask menu b x l r hx _ _ ihl ihr =>
    obtain ⟨bl, l', hl, el, vl⟩ := ihl (rows := keep T rows x false)
    obtain ⟨br, r', hr, er, vr⟩ := ihr (rows := keep T rows x true)
    refine ⟨?_, .ask x l' r', .ask hx hl hr, .node el er, ?_⟩
    · intro u hu he
      cases he with
      | node h₀ h₁ =>
        cases hu with
        | ask _ hleft hright => exact Nat.add_le_add (bl _ hleft h₀) (br _ hright h₁)
    · rw [score, complete, vl, vr]

theorem same_completion (hm : menu.length = k + 2)
    (hr : Resolves T rows menu) (hu : Resolves U other menu)
    (hc : SameCounts T U rows other menu k) {t : Tree Q} (ht : Fits menu k t) :
    complete T rows menu (k+1) t = complete U other menu (k+1) t := by
  induction ht generalizing rows other with
  | stop => exact (two_missing hm hr hu hc).2
  | ask hq _ _ ihl ihr =>
    rw [complete, complete,
      ihl (erase_length hq hm) (hr.after hq false) (hu.after hq false) (hc.after hq false),
      ihr (erase_length hq hm) (hr.after hq true) (hu.after hq true) (hc.after hq true)]

end ProbeFork
