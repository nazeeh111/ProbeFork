import Rows

/-!
Counts as a bridge to adaptive trees. Alignment of complete words can
permute rows and flip each answer globally. It preserves unrestricted and
prescribed-first-action values. No fixed-profile hypothesis is used.
-/

namespace ProbeFork.Rows

variable {Q R : Type} {T U : Table Q R} {rs us : List R} {menu : List Q}
  {x y : R} {p : List (Q × Bool)} {b : Nat}

theorem matching_length {M : R → R → Prop}
    (nd : rs.Nodup) (pick : ∀ x ∈ rs, ∃ y ∈ us, M x y)
    (unique : ∀ x ∈ rs, ∀ y ∈ rs, ∀ z, M x z → M y z → x = y) :
    rs.length ≤ us.length := by
  classical
  induction rs generalizing us with
  | nil => exact Nat.zero_le _
  | cons x rs ih =>
    obtain ⟨hx,ht⟩ := List.nodup_cons.mp nd
    obtain ⟨y,hy,he⟩ := pick x List.mem_cons_self
    have pick' : ∀ z ∈ rs, ∃ w ∈ us.erase y, M z w := by
      intro z hz
      obtain ⟨w,hw,hh⟩ := pick z (List.mem_cons_of_mem x hz)
      have ne : w ≠ y := by
        intro eq
        subst w
        have equal := unique z (List.mem_cons_of_mem _ hz) x List.mem_cons_self y hh he
        exact hx (equal ▸ hz)
      exact ⟨w,(List.mem_erase_of_ne ne).mpr hw,hh⟩
    have len := ih ht pick' (fun u hu v hv =>
      unique u (List.mem_cons_of_mem _ hu) v (List.mem_cons_of_mem _ hv))
    have hlen := (List.perm_cons_erase hy).length_eq
    rw [List.length_cons] at hlen ⊢
    omega

theorem survives :
    x ∈ alive T rs p ↔ x ∈ rs ∧ ∀ a ∈ p, T a.1 x = a.2 := by
  induction p generalizing rs with
  | nil => simp [alive]
  | cons a p ih =>
    rcases a with ⟨q,i⟩
    simp [alive,ih,keep,and_assoc]

theorem live_sub (T : Table Q R) (rs : List R) (p : List (Q × Bool)) :
    (alive T rs p).Sublist rs := by
  induction p generalizing rs with
  | nil => exact .refl _
  | cons a p ih =>
    rcases a with ⟨q,i⟩
    exact (ih (keep T rs q i)).trans List.filter_sublist

def Corresponds (T U : Table Q R) (menu : List Q) (x y : R) : Prop :=
  ∀ q ∈ menu, T q x = U q y

def Aligns (T U : Table Q R) (rs : List R) (menu : List Q) : Prop :=
  ∀ x ∈ rs, ∃ y ∈ rs, Corresponds T U menu x y

theorem Corresponds.unique {z : R} (f : Full T rs menu) (hx : x ∈ rs) (hy : y ∈ rs)
    (a : Corresponds T U menu x z) (c : Corresponds T U menu y z) : x = y :=
  (f x hx y hy fun q hq => (a q hq).trans (c q hq).symm).symm

theorem Corresponds.survives (a : Corresponds T U menu x y)
    (hy : y ∈ rs) (hp : ∀ w ∈ p, w.1 ∈ menu) (hx : x ∈ alive T rs p) :
    y ∈ alive U rs p := by
  refine Rows.survives.mpr ⟨hy,fun w hw => ?_⟩
  rw [← a w.1 (hp w hw)]
  exact (Rows.survives.mp hx).2 w hw

variable [DecidableEq Q]

theorem path_in_menu (h : allowed menu p) : ∀ w ∈ p, w.1 ∈ menu := by
  induction p generalizing menu with
  | nil => simp
  | cons a p ih =>
    rcases a with ⟨q,i⟩
    intro w hw
    rcases List.mem_cons.mp hw with rfl | hw'
    · exact h.1
    · exact List.mem_of_mem_erase (ih h.2 w hw')

theorem Aligns.length (h : Aligns T U rs menu) (f : Full T rs menu)
    (nd : rs.Nodup) (hp : allowed menu p) :
    (alive T rs p).length ≤ (alive U rs p).length := by
  apply matching_length (M := Corresponds T U menu) ((live_sub _ _ _).nodup nd)
  · intro x hx
    obtain ⟨y,hy,ha⟩ := h x (survives.mp hx).1
    exact ⟨y,ha.survives hy (path_in_menu hp) hx,ha⟩
  · intro x hx y hy z ha hb
    exact ha.unique f (survives.mp hx).1 (survives.mp hy).1 hb

/-- The budget is total purchases, including a forced opening, when present. -/
def SameValues (T U : Table Q R) (rs : List R) (menu : List Q) (b : Nat) : Prop :=
  bellman T rs menu b = bellman U rs menu b ∧
  (0 < b → ∀ q ∈ menu, forced T rs menu (b-1) q = forced U rs menu (b-1) q)

theorem SameValues.trans {V : Table Q R} (h : SameValues T U rs menu b)
    (j : SameValues U V rs menu b) : SameValues T V rs menu b :=
  ⟨h.1.trans j.1,fun hb q hq => (h.2 hb q hq).trans (j.2 hb q hq)⟩

theorem score_transport {S : Type} {V : Table Q S} {ys : List S}
    (h : ∀ n ≤ b, SameCounts T V rs ys menu n) :
    bellman T rs menu b = bellman V ys menu b := by
  obtain ⟨t,ht,et⟩ := bellman_attained T rs menu b
  obtain ⟨u,hu,eu⟩ := bellman_attained V ys menu b
  apply Nat.le_antisymm
  · rw [← et,score_eq_of_counts h ht]
    exact score_le _ _ ht
  · rw [← eu,← score_eq_of_counts h hu]
    exact score_le _ _ hu

theorem values_by_counts (h : ∀ n ≤ b, SameCounts T U rs rs menu n) :
    SameValues T U rs menu b := by
  refine ⟨score_transport h,?_⟩
  intro hb q hq
  have side (i : Bool) : bellman T (keep T rs q i) (menu.erase q) (b-1) =
      bellman U (keep U rs q i) (menu.erase q) (b-1) :=
    score_transport fun n hn => (h (n+1) (by omega)).after hq i
  rw [forced,forced,side,side]

theorem values_by_alignment (nd : rs.Nodup)
    (ft : Full T rs menu) (fu : Full U rs menu)
    (h : Aligns T U rs menu) (j : Aligns U T rs menu) (b : Nat) :
    SameValues T U rs menu b :=
  values_by_counts fun _ _ _ hp _ =>
    Nat.le_antisymm (h.length ft nd hp) (j.length fu nd hp)

def flipped (U : Table Q R) (e : Q) (c : Bool) : Table Q R :=
  fun q x => U q x ^^ phase e c q

theorem Full.flipped {e : Q} {c : Bool} (f : Full U rs menu) :
    Full (Rows.flipped U e c) rs menu := by
  intro x hx y hy ha
  exact f x hx y hy fun q hq => Bool.xor_left_inj.mp (ha q hq)

theorem values_flipped (U : Table Q R) (e : Q) (c : Bool)
    (rs : List R) (menu : List Q) (b : Nat) :
    SameValues (flipped U e c) U rs menu b := by
  have same (rows : List R) (qs : List Q) (h : Nat) :
      bellman (flipped U e c) rows qs h = bellman U rows qs h := by
    simpa using bellman_map U (flipped U e c) id id (phase e c) (fun _ _ h => h)
      (fun _ _ => rfl) rows qs h
  refine ⟨same _ _ _,?_⟩
  intro _ q _
  have side (i : Bool) :
      keep (flipped U e c) rs q i = keep U rs q (i ^^ phase e c q) := by
    simpa using keep_map U (flipped U e c) id id (phase e c) (fun _ _ => rfl) rs q i
  rw [forced,forced,same,same,side,side]
  cases phase e c q <;> simp [Nat.add_comm]

end ProbeFork.Rows
