import TaggedFamily

/-!
Four finite initial tables for the width construction. The slot j
corresponds to center j+2. A marker bit labels the all-ones tag.
The five case uses the complement of the three case within two tags.
Any other occupied tag contains every one of the 32 plain words.
-/

namespace ProbeFork.Packed

open Probe
open Tagged (Test Entry extras layers combine combine_append readBit map_distinct)
open Tagged.Test Tagged.Entry

abbrev Slot := Fin 4

def center (j : Slot) := j.val + 2
def high (j : Slot) := decide (j.val ≠ 0)
def marker (j : Slot) : Nat :=
  match j.val with
  | 0 => 0
  | 1 => 2441874
  | 2 => 3272000262
  | _ => 1045378807398

def seed (j : Slot) (arm : Bool) : Table Probe Nat :=
  match j.val with
  | 0 => masks 65280 63736 50400 62166 (if arm then 44181 else 42396)
  | 1 => masks 16773120 16650208 12685056 16280796 (if arm then 9930969 else 9804024)
  | 2 => masks 4294901760 4286644096 4033935456 4234736760 (if arm then 2866062933 else 2857739988)
  | _ => masks 1099510579200 1097365190656 1084446672888 835262924676
      (if arm then 731517758802 else 733664191827)

def sites (j : Slot) := List.range (8 * center j)
def grid := masks 2863311530 3435973836 4042322160 4278255360 4294901760
def cube := List.range 32

def table (j : Slot) (arm : Bool) : Table Test Entry
  | plain q, original i => seed j arm q i
  | plain q, extra _ i => grid q i
  | digit _, original i => (marker j).testBit i
  | digit t, extra tag _ => tag.testBit t

def selected (j : Slot) (z o : Bool) :=
  (sites j).filter fun i => if (marker j).testBit i then o else z

def start (j : Slot) (b w : Nat) := if j.val = 3 then 2^b-1-w else 1
def codes (j : Slot) (b w : Nat) := List.range' (start j b w) w
def rows (j : Slot) (b w : Nat) := layers (sites j) cube (codes j b w)
def old (b : Nat) := (List.range b).map digit ++ ordinary.map plain
def tests (b : Nat) := plain e :: old b
def family (j : Slot) (b w : Nat) : Pair :=
  ⟨Test, Entry, inferInstance, table j true, table j false, rows j b w, old b, plain e⟩

def Room (j : Slot) (b w : Nat) : Prop := center j + 4*w + 2 ≤ 4*2^b

theorem code_length (j : Slot) (b w : Nat) : (codes j b w).length = w := List.length_range'

theorem count (j : Slot) (b w : Nat) : (rows j b w).length = 8*(center j+4*w) := by
  rw [rows, Tagged.layers_length, code_length, sites, cube, List.length_range, List.length_range]
  omega

theorem size (b : Nat) : (tests b).length = b+5 := by
  rw [tests,List.length_cons,old,List.length_append,List.length_map,List.length_map,List.length_range]
  rfl

theorem fresh (b : Nat) : plain e ∉ old b := by
  intro h
  rcases List.mem_append.mp h with ht | hp
  · obtain ⟨_,_,he⟩ := List.mem_map.mp ht
    cases he
  · obtain ⟨q,hq,he⟩ := List.mem_map.mp hp
    cases he
    exact (by decide : e ∉ ordinary) hq

theorem unique (b : Nat) : (tests b).Nodup := by
  refine List.nodup_cons.mpr ⟨fresh b, List.nodup_append.mpr ⟨?_, by decide, ?_⟩⟩
  · exact map_distinct _ List.nodup_range (fun _ _ _ _ h => Test.digit.inj h)
  · intro q hq r hr
    obtain ⟨_,_,rfl⟩ := List.mem_map.mp hq
    obtain ⟨_,_,rfl⟩ := List.mem_map.mp hr
    intro h
    cases h

theorem shared (j : Slot) (b : Nat) : Shared (table j true) (table j false) (old b) := by
  intro q hq
  rcases List.mem_append.mp hq with ht | hp
  · obtain ⟨_,_,rfl⟩ := List.mem_map.mp ht
    funext row
    cases row <;> rfl
  · obtain ⟨q,hq',rfl⟩ := List.mem_map.mp hp
    funext row
    cases row with
    | original i =>
      change seed j true q i = seed j false q i
      have hj : j = 0 ∨ j = 1 ∨ j = 2 ∨ j = 3 :=
        (by decide : ∀ x : Slot, x = 0 ∨ x = 1 ∨ x = 2 ∨ x = 3) j
      rcases hj with rfl | rfl | rfl | rfl <;> cases q <;>
        first | rfl | cases (by decide : e ∉ ordinary) hq'
    | extra _ _ => rfl

theorem keep_plain (g : Slot) (arm : Bool) (xs us zs : List Nat) (q : Probe) (i : Bool) :
    keep (table g arm) (layers xs us zs) (plain q) i =
      layers (keep (seed g arm) xs q i) (keep grid us q i) zs := by
  have he : keep (table g arm) (extras us zs) (plain q) i = extras (keep grid us q i) zs := by
    induction zs with
    | nil => rfl
    | cons z zs ih =>
      unfold keep at ih ⊢
      rw [extras, List.filter_append, ih, extras, List.filter_map]
      rfl
  unfold keep at he ⊢
  rw [layers, List.filter_append, he, layers, List.filter_map]
  rfl

theorem keep_digit (g : Slot) (arm : Bool) (xs us zs : List Nat) (j : Nat) (i : Bool) :
    keep (table g arm) (layers xs us zs) (digit j) i =
      layers (xs.filter fun n => (marker g).testBit n == i) us (keep readBit zs j i) := by
  have constant (ys : List Nat) (b : Bool) :
      ys.filter (fun _ => b) = if b then ys else [] := by
    cases b <;> induction ys <;> simp_all
  have he : keep (table g arm) (extras us zs) (digit j) i = extras us (keep readBit zs j i) := by
    unfold keep
    induction zs with
    | nil => rfl
    | cons z zs ih =>
      cases i <;> cases hz : z.testBit j <;>
        simp [extras, List.filter_map, Function.comp_def, table, readBit, hz, constant] at ih ⊢ <;> rw [ih]
  unfold keep at he ⊢
  rw [layers,List.filter_append,he,layers]
  rw [List.filter_map]
  rfl

theorem law_plain (g : Slot) (arm : Bool) (xs us zs : List Nat) (qs : List Probe) :
    law (table g arm) (layers xs us zs) (qs.map plain) =
    combine zs.length (law (seed g arm) xs qs) (law grid us qs) := by
  induction qs generalizing xs us with
  | nil => rw [List.map_nil, law, Tagged.layers_length]; rfl
  | cons q qs ih =>
    rw [List.map_cons, law, keep_plain, keep_plain, ih, ih, law, law,
      combine_append zs.length _ _ (by rw [law_length,law_length])]

theorem leaves_plain (g : Slot) (arm : Bool) (xs us zs : List Nat) (t : Tree Probe) :
    leaves (table g arm) (layers xs us zs) (recode plain (fun _ => false) t) =
      combine zs.length (leaves (seed g arm) xs t) (leaves grid us t) := by
  have size (t : Tree Probe) (xs us : List Nat) :
      (leaves (seed g arm) xs t).length = (leaves grid us t).length := by
    induction t generalizing xs us with
    | stop => rfl
    | ask q l r ihl ihr =>
      rw [leaves, leaves, List.length_append, List.length_append, ihl _ (keep grid us q false),
        ihr _ (keep grid us q true)]
  induction t generalizing xs us with
  | stop => rw [recode, leaves, Tagged.layers_length]; rfl
  | ask q l r ihl ihr =>
    simp only [recode, Bool.false_eq_true, ite_false]
    rw [leaves, keep_plain, keep_plain, ihl, ihr, leaves, leaves, combine_append _ _ _ (size l _ _)]

theorem select_all (j : Slot) : selected j true (high j) = sites j := by
  exact (by decide +kernel : ∀ i : Slot, selected i true (high i) = sites i) j

theorem keep_selected (j : Slot) (z o : Bool) (zs : List Nat) (arm : Bool) (t : Nat) (i : Bool) :
    keep (table j arm) (layers (selected j z o) cube zs) (digit t) i =
    layers (selected j (z && !i) (o && i)) cube (keep readBit zs t i) := by
  rw [keep_digit, selected, List.filter_filter]
  have eq : (fun n => ((marker j).testBit n == i) &&
      (if (marker j).testBit n then o else z)) =
      (fun n => if (marker j).testBit n then o && i else z && !i) := by
    funext n
    cases i <;> cases (marker j).testBit n <;> simp
  rw [eq]
  rfl

end ProbeFork.Packed
