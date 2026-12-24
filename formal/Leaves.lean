import Policy

/-!
Leaf-size vectors and the effect of one parity extension.
The hinge at threshold z charges max(size - z, 0) at a leaf. The two
simulated trees in simulate_extension work for every threshold at once.
-/

namespace ProbeFork

variable {Q P R S : Type}

def leaves (T : Table Q R) (rows : List R) : Tree Q → List Nat
  | .stop => [rows.length]
  | .ask q l r => leaves T (keep T rows q false) l ++ leaves T (keep T rows q true) r

theorem leaves_mass (T : Table Q R) (rows : List R) (t : Tree Q) :
    (leaves T rows t).sum = rows.length := by
  induction t generalizing rows with
  | stop => simp [leaves]
  | ask q l r ihl ihr =>
    rw [leaves, List.sum_append, ihl, ihr, ← length_split]

theorem leaves_batch (T : Table Q R) (rows : List R) (qs : List Q) :
    leaves T rows (batchTree qs) = law T rows qs := by
  induction qs generalizing rows with
  | nil => rfl
  | cons q qs ih => rw [batchTree, leaves, ih, ih, law]

def excess (z : Nat) (xs : List Nat) : Nat := (xs.map (· - z)).sum

theorem excess_append (z : Nat) (xs ys : List Nat) :
    excess z (xs ++ ys) = excess z xs + excess z ys := by
  rw [excess, List.map_append, List.sum_append]
  rfl

theorem perm_mass {xs ys : List Nat} (h : xs.Perm ys) : xs.sum = ys.sum := by
  induction h with
  | nil => rfl
  | cons x _ ih => rw [List.sum_cons, List.sum_cons, ih]
  | swap x y zs => simp [Nat.add_left_comm]
  | trans _ _ ih₁ ih₂ => exact ih₁.trans ih₂

theorem perm_excess {xs ys : List Nat} (h : xs.Perm ys) (z : Nat) :
    excess z xs = excess z ys :=
  perm_mass (h.map _)

/-- Exact match in mass, with lower bounds on the number of leaves saved
    and mass above size two. The reference sizes lie on two adjacent
    segments of the discrete convex envelope. -/
structure Envelope (target actual : List Nat) : Prop where
  small : ∀ n ∈ target, n = 1 ∨ n = 2 ∨ n = 3
  mass : target.sum = actual.sum
  cells : actual.length ≤ target.length
  tail : excess 2 target ≤ excess 2 actual

theorem Envelope.permute {p x y : List Nat} (h : Envelope p x) (hp : x.Perm y) :
    Envelope p y :=
  ⟨h.small, h.mass.trans (perm_mass hp), hp.length_eq ▸ h.cells, perm_excess hp 2 ▸ h.tail⟩

theorem leaves_recode (T : Table Q R) (V : Table P S) (f : Q → P) (g : R → S)
    (flip : Q → Bool) (hv : ∀ q r, V (f q) (g r) = (T q r ^^ flip q))
    (rows : List R) (t : Tree Q) :
    (leaves V (rows.map g) (recode f flip t)).Perm (leaves T rows t) := by
  induction t generalizing rows with
  | stop => simp [recode, leaves]
  | ask q l r ihl ihr =>
    rw [recode]
    split <;> rename_i h <;>
      rw [leaves, leaves, keep_map T V f g flip hv, keep_map T V f g flip hv]
    · rw [h]
      exact ((ihr _).append (ihl _)).trans List.perm_append_comm
    · rw [Bool.eq_false_iff.mpr h]
      exact (ihl _).append (ihr _)

variable [DecidableEq Q] [DecidableEq P]

theorem leaves_count (T : Table Q R) (rows : List R) {menu : List Q} {b : Nat}
    {t : Tree Q} (ht : Fits menu b t) : (leaves T rows t).length ≤ 2^b := by
  induction ht generalizing rows with
  | stop => exact Nat.two_pow_pos _
  | ask _ _ _ ihl ihr =>
    rw [leaves, List.length_append, Nat.pow_succ, Nat.mul_two]
    exact Nat.add_le_add (ihl _) (ihr _)

/-- Every tree on the renamed menu is the recoding of some original tree. -/
private theorem recover {menu : List Q} {b : Nat} (f : Q → P) (flip : Q → Bool)
    (hf : Function.Injective f) {t : Tree P} (ht : Fits (menu.map f) b t) :
    ∃ u, Fits menu b u ∧ recode f flip u = t := by
  induction t generalizing menu b with
  | stop => exact ⟨.stop, .stop, rfl⟩
  | ask q l r ihl ihr =>
    cases ht with
    | ask hq hl hr =>
      obtain ⟨x,hx,rfl⟩ := List.mem_map.mp hq
      rw [map_erase f hf] at hl hr
      obtain ⟨u,hu,eu⟩ := ihl hl
      obtain ⟨v,hv,ev⟩ := ihr hr
      cases h : flip x
      · exact ⟨.ask x u v, .ask hx hu hv, by simp [recode, h, eu, ev]⟩
      · exact ⟨.ask x v u, .ask hx hv hu, by simp [recode, h, eu, ev]⟩

theorem leaves_prepend (T : Table Q R) (rows : List R) (s : Q) (t : Tree Q) :
    (leaves (lift T s) (expand rows) (prependBit s t)).Perm
      (leaves T rows t ++ leaves T rows t) := by
  have child (i : Bool) :
      (leaves (lift T s) (keep (lift T s) (expand rows) none i)
        (recode (relabel s false) (phase s i) t)).Perm (leaves T rows t) := by
    have hk := keep_share T rows s false i
    change keep _ _ none i = _ at hk
    rw [hk]
    exact leaves_recode T _ _ _ _ (section_read T s false i) _ _
  rw [prependBit, leaves]
  exact (child false).append (child true)

private theorem recover_share (T : Table Q R) (rows : List R) {old : List Q}
    {s : Q} {b : Nat} (hs : s ∉ old) (masked bit : Bool) {t : Tree (Option Q)}
    (ht : Fits (dropQuery (some s :: more old) (share s masked)) b t) :
    ∃ u, Fits (s :: old) b u ∧
      (leaves (lift T s) (keep (lift T s) (expand rows) (share s masked) bit) t).Perm
        (leaves T rows u) := by
  rw [relabel_menu old s hs] at ht
  obtain ⟨u,hu,rfl⟩ := recover _ (phase s bit) (relabel_injective _ _) ht
  refine ⟨u,hu,?_⟩
  rw [keep_share]
  exact leaves_recode T _ _ _ _ (section_read T s masked bit) _ _

/-- A strategy on a parity extension can be compared with two legal seed
    strategies, each with one fewer purchase. A share first exposes two copies
    of the original problem. An ordinary purchase commutes with expansion.
    If that purchase exhausts the budget, use the midpoint inequality. -/
theorem simulate_extension (T : Table Q R) (rows : List R) {old : List Q}
    {s : Q} {b : Nat} (hs : s ∉ old) {t : Tree (Option Q)}
    (ht : Fits (some s :: more old) (b+1) t) :
    ∃ u v, Fits (s :: old) b u ∧ Fits (s :: old) b v ∧ ∀ z,
      excess z (leaves T rows u) + excess z (leaves T rows v) ≤
        excess z (leaves (lift T s) (expand rows) t) := by
  induction t generalizing rows old b with
  | stop =>
    refine ⟨.stop, .stop, .stop, .stop, ?_⟩
    intro z
    simp [leaves, excess, expand_length]
    omega
  | ask q l r ihl ihr =>
    cases ht with
    | ask hq hl hr =>
      have first (m : Bool) (he : q = share s m) :
          ∃ u v, Fits (s :: old) b u ∧ Fits (s :: old) b v ∧ ∀ z,
            excess z (leaves T rows u) + excess z (leaves T rows v) ≤
              excess z (leaves (lift T s) (expand rows) (.ask q l r)) := by
        subst q
        obtain ⟨u,hu,eu⟩ := recover_share T rows hs m false hl
        obtain ⟨v,hv,ev⟩ := recover_share T rows hs m true hr
        refine ⟨u,v,hu,hv,?_⟩
        intro z
        rw [leaves, excess_append, perm_excess eu, perm_excess ev]
        exact Nat.le_refl _
      simp only [more, List.mem_cons, List.mem_map] at hq
      rcases hq with rfl | rfl | ⟨x,hx,rfl⟩
      · exact first true rfl
      · exact first false rfl
      have hn : x ≠ s := fun h => hs (h ▸ hx)
      have hd := drop_old old hn
      unfold dropQuery at hd
      rw [hd] at hl hr
      cases b with
      | zero =>
        cases hl
        cases hr
        refine ⟨.stop, .stop, .stop, .stop, ?_⟩
        intro z
        rw [leaves, leaves, keep_old T rows hn, keep_old T rows hn]
        simp [leaves, excess, expand_length]
        have := length_split T rows x
        omega
      | succ b =>
        have hs' : s ∉ old.erase x := fun h => hs (List.mem_of_mem_erase h)
        obtain ⟨u,v,hu,hv,el⟩ := ihl (keep T rows x false) hs' hl
        obtain ⟨p,q,hp,hq,er⟩ := ihr (keep T rows x true) hs' hr
        have he : (s :: old).erase x = s :: old.erase x :=
          List.erase_cons_tail (by simpa using Ne.symm hn)
        have hm : x ∈ s :: old := List.mem_cons_of_mem _ hx
        rw [← he] at hu hv hp hq
        refine ⟨.ask x u p, .ask x v q, .ask hm hu hp, .ask hm hv hq, ?_⟩
        intro z
        rw [leaves, leaves, leaves, keep_old T rows hn, keep_old T rows hn,
          excess_append, excess_append, excess_append]
        have eh := Nat.add_le_add (el z) (er z)
        omega

/-! ## A small minimization used only on the seed -/

def least (base : Nat) (f : Q → Nat) : List Q → Nat
  | [] => base
  | x :: xs => min (f x) (least base f xs)

omit [DecidableEq Q] in
private theorem least_base (base : Nat) (f : Q → Nat) (xs : List Q) :
    least base f xs ≤ base := by
  induction xs with
  | nil => exact Nat.le_refl _
  | cons x xs ih => exact Nat.le_trans (Nat.min_le_right _ _) ih

omit [DecidableEq Q] in
private theorem least_mem {x : Q} {xs : List Q} (hx : x ∈ xs) (base : Nat) (f : Q → Nat) :
    least base f xs ≤ f x := by
  induction xs with
  | nil => cases hx
  | cons y ys ih =>
    rcases List.mem_cons.mp hx with rfl | hy
    · exact Nat.min_le_left _ _
    · exact Nat.le_trans (Nat.min_le_right _ _) (ih hy)

def minExcess (T : Table Q R) (rows : List R) (menu : List Q) : Nat → Nat
  | 0 => rows.length - 2
  | b+1 => least (rows.length - 2) (fun q =>
      minExcess T (keep T rows q false) (menu.erase q) b +
      minExcess T (keep T rows q true) (menu.erase q) b) menu

theorem minExcess_lower (T : Table Q R) (rows : List R) {menu : List Q}
    {b : Nat} {t : Tree Q} (ht : Fits menu b t) :
    minExcess T rows menu b ≤ excess 2 (leaves T rows t) := by
  induction ht generalizing rows with
  | @stop menu b =>
    simp only [leaves, excess, List.map_cons, List.map_nil, List.sum_cons,
      List.sum_nil, Nat.add_zero]
    cases b with
    | zero => exact Nat.le_refl _
    | succ b => rw [minExcess]; exact least_base _ _ _
  | ask hq _ _ ihl ihr =>
    rw [minExcess, leaves, excess_append]
    exact Nat.le_trans (least_mem hq _ _) (Nat.add_le_add (ihl _) (ihr _))

end ProbeFork
