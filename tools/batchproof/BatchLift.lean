import BatchInstrument

/-!
Simultaneous induction for the narrow scalar obstruction. The contrast
on each labelled slice is a multiple of full parity. Singleton words
on the unlabelled primary batch have fixed parity on each group.
-/

namespace ProbeFork.Batch.Scalar
open Bits

def triple (u v q : Bool) : Bits 3 := cons u (cons v (cons q nil))

def seed : Instrument 3 :=
  ⟨Nat,Nat,inferInstance,readBit,support,.buy 0 (.buy 1 (.buy 2 .done)),
   fun a => if a then 1 else 2, 3,4⟩

def groupMask : (extra : List Bool) → Bits (3 + extra.length)
  | [] => triple true true false
  | a :: rest => cons a (groupMask rest)

def stage : (extra : List Bool) → Instrument (3 + extra.length)
  | [] => seed
  | a :: rest => (stage rest).split a

/-- Parities of the two groups on winning words for this setting. -/
def target (m : Nat) : Setting := (decide (m = 0x96699e07), decide (m ≠ 0x96969e07))

/-- Signed change from the first setting at a single primary word. -/
def delta (m : Nat) (l : Bits 2) : Int :=
  mass (seed.cell m l) (uniform false 3) - mass (seed.cell 0x96969e07 l) (uniform false 3)

variable {n k : Nat} {s : Bits n} {w : Instrument n}

/-- The scale k is the number of extensions of each seed word. -/
structure Facts (w : Instrument n) (s : Bits n) (k : Nat) : Prop where
  distinct : w.menu.Nodup
  groups : w.grouped s
  names : ∀ m ∈ masks, (w.rows m).length = k * 16
  unique : ∀ m ∈ masks, ∀ l x, w.cell m l x ≤ 1
  contrast : ∀ m ∈ masks, ∀ l x, mass (w.cell m l) x - mass (w.cell 0x96969e07 l) x
    = delta m l * Batch.phase x
  singleton : ∀ m ∈ masks, win (w.count m) = win (four s (target m))
  values : masks.map w.optimum = [k*4,k*3,k*2]

set_option maxHeartbeats 2000000 in
theorem seed_cells :
    ∀ m ∈ masks, ∀ i j u v q : Bool,
      let l := tag i j
      let x := triple u v q
      seed.cell m l x ≤ 1 ∧
      mass (seed.cell m l) x - mass (seed.cell 0x96969e07 l) x =
        delta m l * Batch.phase x := by
  decide +kernel

theorem seed_targets :
    ∀ m ∈ masks, ∀ u v q : Bool,
      let x := triple u v q
      win (seed.count m) x = win (four (groupMask []) (target m)) x := by
  decide +kernel

private theorem triples (x : Bits 3) : ∃ u v q, x = triple u v q := by
  cases x with
  | cons u x =>
    cases x with
    | cons v x =>
      cases x with
      | cons q x => cases x; exact ⟨u,v,q,rfl⟩

private theorem tags (l : Bits 2) : ∃ i j, l = tag i j := by
  cases l with
  | cons i l =>
    cases l with
    | cons j l => cases l; exact ⟨i,j,rfl⟩

theorem seed_facts : Facts seed (groupMask []) 1 := by
  constructor
  · exact (by decide : five.Nodup)
  · intro a
    cases a <;> rfl
  · intro m hm
    exact (fixed.2.2 m hm).1
  · intro m hm l x
    obtain ⟨i,j,rfl⟩ := tags l
    obtain ⟨u,v,q,rfl⟩ := triples x
    exact (seed_cells m hm i j u v q).1
  · intro m hm l x
    obtain ⟨i,j,rfl⟩ := tags l
    obtain ⟨u,v,q,rfl⟩ := triples x
    exact (seed_cells m hm i j u v q).2
  · intro m hm
    funext x
    obtain ⟨u,v,q,rfl⟩ := triples x
    exact seed_targets m hm u v q
  · exact optima

theorem Facts.split (f : Facts w s k) (a : Bool) :
    Facts (w.split a) (cons a s) (2*k) := by
  constructor
  · rw [Instrument.menu_split]
    exact fresh_axes f.distinct
  · exact Instrument.grouped_split f.groups a
  · intro m hm
    change (expand (w.rows m)).length = _
    rw [expand_length,f.names m hm,Nat.mul_assoc]
  · intro m hm l x
    cases x with
    | cons z x =>
      rw [Instrument.cell_split f.distinct f.groups]
      exact f.unique m hm _ _
  · intro m hm l x
    cases x with
    | cons z x =>
      have h := f.contrast m hm l (w.previous a z x)
      rw [Instrument.previous_phase f.distinct f.groups] at h
      simp only [mass,Instrument.cell_split f.distinct f.groups]
      exact h
  · intro m hm
    funext x
    cases x with
    | cons z x =>
      have h := congrFun (f.singleton m hm) (w.previous a z x)
      rw [Instrument.previous_win f.distinct f.groups] at h
      simp only [win,Instrument.count_split]
      exact h
  · have e : (w.split a).optimum = (fun x => 2*x) ∘ w.optimum :=
      funext (Instrument.optimum_split f.distinct f.groups a)
    rw [e,← List.map_map,f.values]
    simp [Nat.mul_assoc]

theorem stage_facts (extra : List Bool) :
    Facts (stage extra) (groupMask extra) (2^extra.length) := by
  induction extra with
  | nil => exact seed_facts
  | cons a rest ih =>
    have scale : 2^(a :: rest).length = 2 * 2^rest.length := by
      rw [List.length_cons,Nat.pow_succ,Nat.mul_comm]
    rw [scale]
    exact ih.split a

/-- The construction covers all split sizes, where true selects the
group initially containing u and v, and false the group containing q. -/
theorem group_sizes (a b : Nat) :
    let extra := List.replicate a true ++ List.replicate b false
    weight (groupMask extra) = a + 2 ∧ weight (flip (groupMask extra)) = b + 1 := by
  have base : weight (groupMask (List.replicate b false)) = 2 := by
    induction b with
    | zero => rfl
    | succ b ih => rw [List.replicate_succ,groupMask,weight]; exact ih
  have first : weight (groupMask (List.replicate a true ++ List.replicate b false)) = a + 2 := by
    induction a with
    | zero => exact base
    | succ a ih => rw [List.replicate_succ,List.cons_append,groupMask,weight,ih]
  refine ⟨first,?_⟩
  have h := weight_flip (groupMask (List.replicate a true ++ List.replicate b false))
  have length : (List.replicate a true ++ List.replicate b false).length = a + b := by simp
  omega

end ProbeFork.Batch.Scalar
