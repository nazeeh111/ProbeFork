import PackedFacts

/-!
Each full tag adds four rows to the center, and adds half its rows to
the positive side of each unmeasured plain probe. A digit probe adds
either zero or the entire tag. The initial digit imbalance cannot be
canceled by any integer number of complete tags.
-/

namespace ProbeFork.Packed

open Probe
open Tagged (Test Entry Path layers readBit partner any_probe)
open Tagged.Test

def current (j : Slot) (zs : List Nat) (p : Path) :=
  layers (coreLive j p) (fullLive p) zs

theorem after_plain (j : Slot) (zs : List Nat) (p : Path) (q : Probe) (i : Bool) :
    keep (table j false) (current j zs p) (plain q) i = current j zs (p ++ [(q,i)]) := by
  rw [current,keep_plain,current]
  simp only [coreLive,fullLive,alive_snoc]

variable {j : Slot} {zs : List Nat} {p : Path} {f needed : Nat} {qs : List Test}

private theorem total (h : Stage j p f) (zs : List Nat) :
    (current j zs p).length = 2*f * (center j + 4*zs.length) := by
  rw [current,Tagged.layers_length,h.1,h.2.1,Nat.mul_add]
  congr 1
  rw [show 8 = 2*4 by rfl]
  ac_rfl

private theorem heavy (h : Stage j p f) (level : f = 1 ∨ f = 2 ∨ f = 4)
    (hn : needed ≤ f) (zs : List Nat) (q : Test)
    (ho : ∀ x, q = plain x → Off j p x f needed) :
    f * (center j + 4*zs.length) + needed ≤
      (keep (table j false) (current j zs p) q false).length ∨
    f * (center j + 4*zs.length) + needed ≤
      (keep (table j false) (current j zs p) q true).length := by
  have hs := length_split (table j false) (current j zs p) q
  rw [total h] at hs
  cases q with
  | plain x =>
    have he : (keep (table j false) (current j zs p) (plain x) true).length =
        (coreLive j (p ++ [(x,true)])).length +
        zs.length * (fullLive (p ++ [(x,true)])).length := by
      rw [after_plain,current,Tagged.layers_length]
    rcases ho x rfl with ⟨ha,hb⟩ | ⟨ha,hb⟩ <;>
      have hm := Nat.mul_le_mul_left zs.length hb <;>
      rcases level with rfl | rfl | rfl <;> omega
  | digit t =>
    have he : (keep (table j false) (current j zs p) (digit t) true).length =
        marked j p + (keep readBit zs t true).length * (8*f) := by
      rw [current,keep_digit,Tagged.layers_length,h.2.1]
      rfl
    have diff := h.2.2
    rcases level with rfl | rfl | rfl <;> omega

private theorem skew {depth : Nat} {l r : Tree Test} {q : Test}
    (h : Stage j p f) (level : f = 1 ∨ f = 2 ∨ f = 4) (hd : 2^depth = f)
    (hn : needed ≤ f) (ho : ∀ x, q = plain x → Off j p x f needed)
    (hl : Fits qs depth l) (hr : Fits qs depth r) :
    needed ≤ excess (center j + 4*zs.length)
      (leaves (table j false) (current j zs p) (.ask q l r)) := by
  let size := center j + 4*zs.length
  have h₀ := excess_capacity (table j false)
    (keep (table j false) (current j zs p) q false) size hl
  have h₁ := excess_capacity (table j false)
    (keep (table j false) (current j zs p) q true) size hr
  rw [hd] at h₀ h₁
  dsimp only [size] at h₀ h₁
  have hh := heavy h level hn zs q ho
  rw [leaves,excess_append]
  omega

private theorem last_step {t : Tree Test} (hs : Stage j p 1)
    (ho : ∀ x ∈ menu, Off j p x 1 1) (ht : Fits qs 1 t) :
    1 ≤ excess (center j + 4*zs.length) (leaves (table j false) (current j zs p) t) := by
  cases ht with
  | stop =>
    rw [leaves,total hs]
    simp [excess,center]
    omega
  | @ask _ _ q _ _ _ hl hr =>
    apply skew hs (.inl rfl) rfl (Nat.le_refl _) _ hl hr
    intro x _
    exact ho x (any_probe x)

private theorem second_step {t : Tree Test} (x : Probe) (hx : x ∈ [a,e])
    (i : Bool) (ht : Fits qs 2 t) :
    1 ≤ excess (center j + 4*zs.length)
      (leaves (table j false) (current j zs [(x,i)]) t) := by
  obtain ⟨hs,ho⟩ := single j x hx i
  cases ht with
  | stop =>
    rw [leaves,total hs]
    simp [excess,center]
    omega
  | @ask _ _ q _ _ _ hl hr =>
    by_cases he : q = plain (partner x)
    · subst q
      obtain ⟨hc,hh⟩ := crossed j x hx i
      rw [leaves,excess_append,after_plain,after_plain]
      cases i
      · exact Nat.le_trans (last_step (zs := zs) hc hh hr) (Nat.le_add_left _ _)
      · exact Nat.le_trans (last_step (zs := zs) hc hh hl) (Nat.le_add_right _ _)
    · apply skew hs (.inr (.inl rfl)) rfl (by decide) _ hl hr
      intro y hy
      exact ho y (any_probe y) (fun eq => he (by rw [hy,eq]))

/-- The obstruction holds for any list of full tags. -/
theorem excess_b {t : Tree Test} (j : Slot) (zs : List Nat) (ht : Fits qs 3 t) :
    2 ≤ excess (center j + 4*zs.length)
      (leaves (table j false) (layers (sites j) cube zs) t) := by
  change 2 ≤ excess _ (leaves (table j false) (current j zs []) t)
  obtain ⟨hs,ho⟩ := initial j
  cases ht with
  | stop =>
    rw [leaves,total hs]
    simp [excess,center]
    omega
  | @ask _ _ q _ _ _ hl hr =>
    by_cases he : ∃ x ∈ [a,e], q = plain x
    · obtain ⟨x,hx,rfl⟩ := he
      rw [leaves,excess_append,after_plain,after_plain]
      exact Nat.add_le_add (second_step x hx false hl) (second_step x hx true hr)
    · apply skew hs (.inr (.inr rfl)) rfl (by decide) _ hl hr
      intro x hx
      exact ho x (any_probe x) (fun hm => he ⟨x,hm,hx⟩)

end ProbeFork.Packed
