import Restriction

/-!
Common plans attaining the sharp bound. Buy the new independent bit first,
then run the earlier plan with the appropriate bit labels.
-/

namespace ProbeFork

variable {Q P R S : Type}

def recode (f : Q → P) (flip : Q → Bool) : Tree Q → Tree P
  | .stop => .stop
  | .ask q l r =>
    if flip q then .ask (f q) (recode f flip r) (recode f flip l)
    else .ask (f q) (recode f flip l) (recode f flip r)

theorem score_recode (T : Table Q R) (V : Table P S) (f : Q → P) (g : R → S)
    (flip : Q → Bool) (hv : ∀ q r, V (f q) (g r) = (T q r ^^ flip q))
    (rows : List R) (t : Tree Q) :
    score V (rows.map g) (recode f flip t) = score T rows t := by
  induction t generalizing rows with
  | stop => simp [recode, score, singleton]
  | ask q l r ihl ihr =>
    rw [recode]
    split <;> rename_i h <;>
      rw [score, score, keep_map T V f g flip hv, keep_map T V f g flip hv]
    · rw [ihr, ihl, h]
      exact Nat.add_comm _ _
    · rw [ihl, ihr, Bool.eq_false_iff.mpr h]
      rfl

theorem CommonUntilPaid.recode_plan {base : List Q} {d : Nat} {t u : Tree Q}
    (h : CommonUntilPaid base d t u) (f : Q → P) (flip : Q → Bool) (hf : Function.Injective f) :
    CommonUntilPaid (base.map f) d (recode f flip t) (recode f flip u) := by
  induction h with
  | stop => exact .stop
  | @paid n q l r l' r' hp =>
    have he : f q ∈ base.map f ∨ n = 0 :=
      hp.imp_left (fun hq => List.mem_map.mpr ⟨q,hq,rfl⟩)
    rw [recode, recode]
    split <;> exact .paid he
  | @free n q l r l' r' hq _ _ ihl ihr =>
    have hn : f q ∉ base.map f := by
      intro hm
      obtain ⟨p, hp, he⟩ := List.mem_map.mp hm
      exact hq (hf he ▸ hp)
    rw [recode, recode]
    split
    · exact .free hn ihr ihl
    · exact .free hn ihl ihr

variable [DecidableEq Q] [DecidableEq P]

theorem Fits.recode_plan {qs : List Q} {d : Nat} {t : Tree Q} (h : Fits qs d t)
    (f : Q → P) (flip : Q → Bool) (hf : Function.Injective f) :
    Fits (qs.map f) d (recode f flip t) := by
  induction h with
  | stop => exact .stop
  | @ask menu b q l r hq _ _ ihl ihr =>
    have hm : f q ∈ menu.map f := List.mem_map.mpr ⟨q,hq,rfl⟩
    rw [recode]
    rw [← map_erase f hf] at ihl ihr
    split
    · exact .ask hm ihr ihl
    · exact .ask hm ihl ihr

def prependBit (s : Q) (t : Tree Q) : Tree (Option Q) :=
  .ask none (recode (relabel s false) (phase s false) t)
    (recode (relabel s false) (phase s true) t)

theorem prepend_score (T : Table Q R) (rows : List R) (s : Q) (t : Tree Q) :
    score (lift T s) (expand rows) (prependBit s t) = 2 * score T rows t := by
  have child (i : Bool) :
      score (lift T s) (keep (lift T s) (expand rows) none i)
        (recode (relabel s false) (phase s i) t) = score T rows t := by
    have hk := keep_share T rows s false i
    change keep _ _ none i = _ at hk
    rw [hk]
    exact score_recode T _ _ _ _ (section_read T s false i) _ _
  rw [prependBit, score, child, child, Nat.two_mul]

theorem prepend_fits {qs : List Q} {s : Q} {d : Nat} {t : Tree Q}
    (h : Fits (s :: qs) d t) (hs : s ∉ qs) :
    Fits (some s :: more qs) (d+1) (prependBit s t) := by
  have child (i : Bool) :
      Fits (dropQuery (some s :: more qs) (share s false)) d
        (recode (relabel s false) (phase s i) t) := by
    rw [relabel_menu qs s hs]
    exact h.recode_plan _ _ (relabel_injective _ _)
  exact .ask (List.mem_cons_of_mem _ List.mem_cons_self) (child false) (child true)

theorem prepend_common {base : List Q} {s : Q} {d : Nat} {t : Tree Q}
    (h : CommonUntilPaid base d t t) (hs : s ∉ base) :
    CommonUntilPaid (base.map some) (d+1) (prependBit s t) (prependBit s t) := by
  have child (i : Bool) := h.recode_plan _ (phase s i) (relabel_injective s false)
  simp only [relabel_old base s hs] at child
  exact .free (by simp) (child false) (child true)

/-- A single feasible tree with specified counts in both arms. -/
def Pair.Attains (w : Pair) (d a b : Nat) : Prop :=
  let p := w.stage d
  letI := p.eqQuery
  ∃ t, Fits (p.special :: p.old) (d+3) t ∧ CommonUntilPaid (w.original d) d t t ∧
    score p.left p.rows t = a ∧ score p.right p.rows t = b

theorem Pair.Attains.iterate {w : Pair} {a b : Nat} (h : w.Attains 0 a b)
    (hs : ∀ d, (w.stage d).special ∉ (w.stage d).old) (d : Nat) :
    w.Attains d (2^d*a) (2^d*b) := by
  induction d with
  | zero => simpa using h
  | succ d ih =>
    letI := (w.stage d).eqQuery
    obtain ⟨t, hf, hc, hl, hr⟩ := ih
    have hb : (w.stage d).special ∉ w.original d :=
      fun hm => hs d ((w.original_sublist d).subset hm)
    rw [Nat.pow_succ, Nat.mul_comm (2^d) 2, Nat.mul_assoc, Nat.mul_assoc]
    exact ⟨prependBit (w.stage d).special t, prepend_fits hf (hs d), prepend_common hc hb,
      (prepend_score _ _ _ _).trans (congrArg (2 * ·) hl),
      (prepend_score _ _ _ _).trans (congrArg (2 * ·) hr)⟩

/-- The average loss bound is attained without any arm reveal. Equal mixing
    of the two witnesses equalizes the losses on the individual arms. -/
theorem switch_sharp (d : Nat) :
    switchPair.Attains d (2^d*4) (2^d*4) ∧ switchPair.Attains d (2^d*5) (2^d*3) := by
  have hs (j : Nat) : (switchPair.stage j).special ∉ (switchPair.stage j).old := by
    letI := (switchPair.stage j).eqQuery
    exact (List.nodup_cons.mp (switch_hierarchy j).probes).1
  have hb : switchPair.Attains 0 4 4 :=
    ⟨treeB, switch_witness_b.1, .paid (.inr rfl), switch_witness_b.2⟩
  have hd : switchPair.Attains 0 5 3 :=
    ⟨treeD, switch_witness_d.1, .paid (.inr rfl), switch_witness_d.2⟩
  exact ⟨hb.iterate hs d, hd.iterate hs d⟩

theorem spectrum_common (d : Nat) : spectrumPair.Attains d (2^d*7) (2^d*6) := by
  have hs (j : Nat) : (spectrumPair.stage j).special ∉ (spectrumPair.stage j).old := by
    letI := (spectrumPair.stage j).eqQuery
    exact (List.nodup_cons.mp (spectrum_hierarchy j).probes).1
  have he : spectrumPair.Attains 0 7 6 :=
    ⟨treeE, spectrum_witness.1, .paid (.inr rfl), spectrum_witness.2⟩
  exact he.iterate hs d

/-- A finite coin space represented as a list of paired plans. Relative to the
    two individual optima, each pair loses at least 2^d rows in total. -/
theorem switch_regret (d : Nat) :
    let p := switchPair.stage d
    letI := p.eqQuery
    let probes := p.special :: p.old
    ∀ plans : List (Tree p.Query × Tree p.Query),
      (∀ z ∈ plans, Fits probes (d+3) z.1 ∧ Fits probes (d+3) z.2 ∧
        CommonUntilPaid (switchPair.original d) d z.1 z.2) →
      (plans.map fun z => score p.left p.rows z.1 + score p.right p.rows z.2).sum +
        2^d * plans.length ≤ (2^d*5 + 2^d*4) * plans.length := by
  letI := (switchPair.stage d).eqQuery
  dsimp only
  intro plans h
  induction plans with
  | nil => simp
  | cons z zs ih =>
    obtain ⟨ht,hu,hc⟩ := h z List.mem_cons_self
    have hz := (switch_restriction d).score_bound ht hu hc
    have hzs := ih (fun z' hm => h z' (List.mem_cons_of_mem _ hm))
    rw [List.map_cons, List.sum_cons, List.length_cons, Nat.mul_succ, Nat.mul_succ]
    omega

end ProbeFork
