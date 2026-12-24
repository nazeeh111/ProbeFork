import Paths

/-!
Iteration at arbitrary order, starting from either checked seed.
The order is d+2, with d fresh bits, d+5 probes and budget d+3.
-/

namespace ProbeFork

variable {Q R : Type} [DecidableEq Q] {T U : Table Q R}
  {rows : List R} {old : List Q} {s : Q} {k n a b f : Nat}

theorem Optimum.value {menu : List Q} (h : Optimum T rows menu b n) :
    bellman T rows menu b = n := by
  obtain ⟨t, ht, et⟩ := bellman_attained T rows menu b
  obtain ⟨u, hu, eu⟩ := h.2
  exact Nat.le_antisymm (et ▸ h.1 t ht) (eu ▸ score_le T rows hu)

theorem Optimum.step (h : Optimum T rows (s :: old) b n) (hs : s ∉ old) :
    Optimum (lift T s) (expand rows) (some s :: more old) (b+1) (2*n) := by
  rw [← h.value, ← bellman_lift T rows old s hs b]
  exact bellman_exact _ _ _ _

private theorem singleton_step (hs : s ∉ old)
    (h : profile T rows (s :: old) = List.replicate rows.length 1) :
    profile (lift T s) (expand rows) (some s :: more old) =
      List.replicate (expand rows).length 1 := by
  have hp := (both_perm T rows hs).filter (· != 0)
  unfold profile at *
  rw [List.filter_append, h, List.replicate_append_replicate] at hp
  rw [expand_length, Nat.two_mul]
  exact List.perm_replicate.mp hp

omit [DecidableEq Q] in
private theorem nodup_more (h : (s :: old).Nodup) : (some s :: more old).Nodup := by
  have ho := (List.nodup_cons.mp h).2
  have hm : (old.map some).Nodup := by
    clear h
    induction old with
    | nil => exact .nil
    | cons q qs ih =>
      obtain ⟨hq, ht⟩ := List.nodup_cons.mp ho
      rw [List.map_cons, List.nodup_cons]
      exact ⟨by simpa using hq, ih ht⟩
  have hs := (List.nodup_cons.mp h).1
  simp [more, hs, hm]

/-- Verified properties of a pair. The old menu has an unresolved pair.
The new probe makes every response unique in either arm. -/
structure Properties (T U : Table Q R) (rows : List R) (old : List Q) (s : Q)
    (k n a b f : Nat) : Prop where
  probes : (s :: old).Nodup
  size : (s :: old).length = k + 3
  count : rows.length = n
  shared : Shared T U old
  collision : 2 ∈ law T rows old
  leftDistinct : profile T rows (s :: old) = List.replicate rows.length 1
  rightDistinct : profile U rows (s :: old) = List.replicate rows.length 1
  matched : Matched T U rows (s :: old) k
  left : Optimum T rows (s :: old) (k+1) a
  right : Optimum U rows (s :: old) (k+1) b
  fixedLeft : FixedOptimum T rows (s :: old) (k+1) f
  fixedRight : FixedOptimum U rows (s :: old) (k+1) f

theorem Properties.step (h : Properties T U rows old s k n a b f) :
    Properties (lift T s) (lift U s) (expand rows) (more old) (some s)
      (k+1) (2*n) (2*a) (2*b) (2*f) := by
  have hs := (List.nodup_cons.mp h.probes).1
  have hw : law (lift T s) (expand rows) (more old) =
      law T rows old ++ law T rows old := law_one T rows hs false
  have hm : 2 ∈ law (lift T s) (expand rows) (more old) := by
    rw [hw]
    exact List.mem_append.mpr (.inl h.collision)
  have hl : (some s :: more old).length = k + 1 + 3 := by
    have he := h.size
    simp only [more, List.length_cons, List.length_map] at *
    omega
  exact ⟨nodup_more h.probes, hl, by rw [expand_length, h.count],
    h.shared.more s, hm, singleton_step hs h.leftDistinct, singleton_step hs h.rightDistinct,
    h.matched.step h.shared hs, h.left.step hs, h.right.step hs, h.fixedLeft.step hs,
    h.fixedRight.step hs⟩

/-- The types of probes and rows both change with each extension. -/
structure Pair where
  Query : Type
  Row : Type
  eqQuery : DecidableEq Query
  left : Table Query Row
  right : Table Query Row
  rows : List Row
  old : List Query
  special : Query

abbrev Pair.Meets (p : Pair) (k n a b f : Nat) : Prop :=
  letI := p.eqQuery
  Properties p.left p.right p.rows p.old p.special k n a b f

def Pair.extend (p : Pair) : Pair :=
  letI := p.eqQuery
  ⟨Option p.Query, p.Row × Bool, inferInstance, lift p.left p.special, lift p.right p.special,
    expand p.rows, more p.old, some p.special⟩

def Pair.stage (p : Pair) : Nat → Pair
  | 0 => p
  | d+1 => (p.stage d).extend

theorem Pair.iterate {p : Pair} (h : p.Meets k n a b f) (d : Nat) :
    (p.stage d).Meets (k+d) (2^d*n) (2^d*a) (2^d*b) (2^d*f) := by
  induction d with
  | zero => simpa [stage] using h
  | succ d ih =>
    letI := (p.stage d).eqQuery
    rw [stage, Nat.pow_succ, Nat.mul_comm (2^d) 2]
    simp only [Nat.mul_assoc, Nat.add_succ]
    exact Properties.step ih

def switchPair : Pair := ⟨Probe, Nat, inferInstance, switch true, switch false,
  rows16, ordinary, .e⟩

def spectrumPair : Pair := ⟨Probe, Nat, inferInstance, spectrum true, spectrum false,
  rows10, ordinary, .e⟩

theorem switch_hierarchy (d : Nat) :
    (switchPair.stage d).Meets (d+2) (2^d*16) (2^d*5) (2^d*4) (2^d*3) := by
  rw [Nat.add_comm d 2]
  apply Pair.iterate
  change Properties (switch true) (switch false) rows16 ordinary Probe.e 2 16 5 4 3
  exact ⟨by decide, rfl, rfl, fun q h => (ordinary_same q h).1, by decide +kernel,
    (switch_upgrade true).2, (switch_upgrade false).2, switch_matched,
    switch_plus.1, switch_minus.1, switch_plus.2.1, switch_minus.2.1⟩

theorem spectrum_hierarchy (d : Nat) :
    (spectrumPair.stage d).Meets (d+2) (2^d*10) (2^d*7) (2^d*6) (2^d*6) := by
  rw [Nat.add_comm d 2]
  apply Pair.iterate
  change Properties (spectrum true) (spectrum false) rows10 ordinary Probe.e 2 10 7 6 6
  exact ⟨by decide, rfl, rfl, fun q h => (ordinary_same q h).2, by decide +kernel,
    (spectrum_upgrade true).2, (spectrum_upgrade false).2, spectrum_matched,
    spectrum_plus.1, spectrum_minus.1, spectrum_plus.2.1, spectrum_minus.2.1⟩

end ProbeFork
