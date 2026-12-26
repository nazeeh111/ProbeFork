import Decision
import LeafRule

/-!
Each world is a pair consisting of one name and one of M possible settings.
World lists have no duplicate pairs. The experiment can distinguish settings,
but an identification needs only one surviving name.
-/

namespace ProbeFork.Leaf

abbrev Worlds (N : Type) (M : Nat) := List (N × Fin M)

variable {N Q : Type} [DecidableEq N] {M : Nat}

/-- Keep one occurrence of each specimen name. -/
def names : Worlds N M → List N
  | [] => []
  | (x, _) :: rest =>
    let seen := names rest
    if x ∈ seen then seen else x :: seen

theorem names_support (ws : Worlds N M) :
    (names ws).Nodup ∧ (∀ x, x ∈ names ws ↔ x ∈ ws.map Prod.fst) := by
  induction ws with
  | nil => simp [names]
  | cons w ws ih =>
    rcases w with ⟨a, k⟩
    obtain ⟨distinct, mem⟩ := ih
    by_cases ha : a ∈ names ws
    · simp only [names, ite_eq_left ha, List.map_cons, List.mem_cons]
      refine ⟨distinct, fun x => ?_⟩
      rw [← mem]
      exact ⟨Or.inr, fun h => h.elim (fun e => e.symm ▸ ha) id⟩
    · simp only [names, ite_eq_right ha, List.nodup_cons, List.map_cons, List.mem_cons]
      exact ⟨⟨ha, distinct⟩, fun x => or_congr Iff.rfl (mem x)⟩

private def universeFor (M : Nat) (xs : List N) : Worlds N M :=
  xs.flatMap fun x => (List.finRange M).map (x, ·)

omit [DecidableEq N] in
private theorem size (M : Nat) (xs : List N) :
    (universeFor M xs).length = M * xs.length := by
  induction xs with
  | nil => simp [universeFor]
  | cons x xs ih =>
    unfold universeFor at *
    rw [List.flatMap_cons, List.length_append, List.length_map, List.length_finRange,
        ih, List.length_cons, Nat.mul_succ, Nat.add_comm]

theorem cell_bounds {ws : Worlds N M} (distinct : ws.Nodup) (live : ws ≠ []) :
    1 ≤ (names ws).length ∧ (names ws).length ≤ ws.length ∧
      ws.length ≤ M * (names ws).length := by
  obtain ⟨nd, mem⟩ := names_support ws
  have contains : ∀ w ∈ ws, w.1 ∈ names ws :=
    fun w hw => (mem w.1).mpr (List.mem_map.mpr ⟨w, hw, rfl⟩)
  constructor
  · obtain ⟨w, hw⟩ := List.exists_mem_of_ne_nil ws live
    exact List.length_pos_of_mem (contains w hw)
  constructor
  · rw [← List.length_map (f := Prod.fst) (as := ws)]
    exact nd.length_le_of_subset (fun {x} => (mem x).mp)
  · rw [← size]
    apply distinct.length_le_of_subset
    intro w hw
    exact List.mem_flatMap.mpr ⟨w.1, contains w hw,
      List.mem_map.mpr ⟨w.2, List.mem_finRange _, rfl⟩⟩

def predicted (u : Rule) (ws : Worlds N M) : Bool :=
  let s : Int := ws.length
  decide (0 < u.logit s (s - (names ws).length))

def sameName (ws : Worlds N M) : Bool := decide ((names ws).length = 1)

theorem one_name (ws : Worlds N M) :
    sameName ws = true ↔ ∃ x, x ∈ ws.map Prod.fst ∧ ∀ w ∈ ws, w.1 = x := by
  obtain ⟨nd, mem⟩ := names_support ws
  rw [sameName, decide_eq_true_eq]
  constructor
  · intro h
    obtain ⟨x, hx⟩ := List.length_eq_one_iff.mp h
    refine ⟨x, (mem x).mp (by simp [hx]), ?_⟩
    intro w hw
    have h := (mem w.1).mpr (List.mem_map.mpr ⟨w, hw, rfl⟩)
    simpa [hx] using h
  · rintro ⟨x, hx, only⟩
    have pos := List.length_pos_of_mem ((mem x).mpr hx)
    have sub : names ws ⊆ [x] := by
      intro y hy
      obtain ⟨w, hw, rfl⟩ := List.mem_map.mp ((mem y).mp hy)
      exact List.mem_singleton.mpr (only w hw)
    exact Nat.le_antisymm (nd.length_le_of_subset sub) pos

theorem classify {u : Rule} (hM : 1 ≤ M) (pass : u.Four M)
    {ws : Worlds N M} (distinct : ws.Nodup) (live : ws ≠ []) :
    predicted u ws = sameName ws := by
  obtain ⟨hn, lo, hi⟩ := cell_bounds distinct live
  have upper := Int.ofNat_le.mpr hi
  rw [Int.natCast_mul] at upper
  have correct := (four_exact u (M:=M) (by omega)).mpr pass
  have ok := correct _ _ (by omega) (Int.ofNat_le.mpr lo) upper
  simp only [predicted, sameName]
  apply decide_eq_decide.mpr
  omega

/-- Count all successful worlds and all purchases, including unsuccessful paths. -/
def evaluate (T : Table Q (N × Fin M)) (f : Worlds N M → Bool) (ws : Worlds N M) :
    Tree Q → Nat × Nat
  | .stop => (if f ws then ws.length else 0, 0)
  | .ask q l r =>
    let x := evaluate T f (keep T ws q false) l
    let y := evaluate T f (keep T ws q true) r
    (x.1 + y.1, ws.length + x.2 + y.2)

theorem same_scores {u : Rule} (hM : 1 ≤ M) (pass : u.Four M)
    (T : Table Q (N × Fin M)) {ws : Worlds N M} (distinct : ws.Nodup) (t : Tree Q) :
    evaluate T (predicted u) ws t = evaluate T sameName ws t := by
  induction t generalizing ws with
  | stop =>
    by_cases empty : ws = []
    · simp [empty, evaluate]
    · rw [evaluate, evaluate, classify hM pass distinct empty]
  | ask q l r il ir =>
    have sub (b : Bool) : (keep T ws q b).Nodup := List.filter_sublist.nodup distinct
    rw [evaluate, evaluate, il (sub false), ir (sub true)]

def noWorse (x y : Nat × Nat) : Prop :=
  y.1 < x.1 ∨ (x.1 = y.1 ∧ x.2 ≤ y.2)

/-- A policy may be subject to extra restrictions, such as forcing its first test. -/
def optimal [DecidableEq Q] (T : Table Q (N × Fin M)) (ws : Worlds N M)
    (menu : List Q) (budget : Nat) (P : Tree Q → Prop) (f : Worlds N M → Bool)
    (t : Tree Q) : Prop :=
  Fits menu budget t ∧ P t ∧
    ∀ v, Fits menu budget v → P v → noWorse (evaluate T f ws t) (evaluate T f ws v)

theorem transfer [DecidableEq Q] {u : Rule} (hM : 1 ≤ M) (pass : u.Four M)
    (T : Table Q (N × Fin M)) {ws : Worlds N M} (distinct : ws.Nodup)
    (menu : List Q) (budget : Nat) (P : Tree Q → Prop) (t : Tree Q) :
    optimal T ws menu budget P (predicted u) t ↔ optimal T ws menu budget P sameName t := by
  simp only [optimal, same_scores hM pass T distinct]

end ProbeFork.Leaf
