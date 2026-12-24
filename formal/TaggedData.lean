import Digits
import CostLift

/-!
The sixteen-row information pair receives tag zero. Append m common
eight-row blocks with tags 1 through m. Then r = m+2 is the ideal size
of each of eight terminal cells. The additional probes read the tag bits.
-/

namespace ProbeFork.Tagged

open Probe

inductive Test where
  | plain (q : Probe)
  | digit (j : Nat)
  deriving DecidableEq

inductive Entry where
  | original (i : Nat)
  | extra (tag i : Nat)

open Test Entry

/-- The column masks of 00000, 01100, 00011, 01011, 10010, 11010, 11001, 10101. -/
def block := masks 240 106 130 60 204
def rows8 := List.range 8

def read (arm : Bool) : Table Test Entry
  | plain q, original i => information arm q i
  | plain q, extra _ i => block q i
  | digit _, original _ => false
  | digit j, extra tag _ => tag.testBit j

def extras (us : List Nat) : List Nat → List Entry
  | [] => []
  | z :: zs => us.map (extra z) ++ extras us zs

def layers (xs us zs : List Nat) := xs.map original ++ extras us zs
def allRows (m : Nat) := layers rows16 rows8 (tags m)
def old (m : Nat) := (digits m).map digit ++ ordinary.map plain
def tests (m : Nat) := plain e :: old m

def family (m : Nat) : Pair :=
  ⟨Test, Entry, inferInstance, read true, read false, allRows m, old m, plain e⟩

theorem layers_length (xs us zs : List Nat) :
    (layers xs us zs).length = xs.length + zs.length * us.length := by
  have he : (extras us zs).length = zs.length * us.length := by
    induction zs with
    | nil => simp [extras]
    | cons z zs ih =>
      rw [extras, List.length_append, List.length_map, ih, List.length_cons, Nat.succ_mul,
        Nat.add_comm us.length]
  rw [layers, List.length_append, List.length_map, he]

theorem count (m : Nat) : (allRows m).length = 8*(m+2) := by
  rw [allRows, layers_length, tag_length]
  change 16 + m * 8 = 8*(m+2)
  omega

theorem test_count (m : Nat) : (tests m).length = 5 + width m := by
  rw [tests, List.length_cons, old, List.length_append, List.length_map, List.length_map,
    digits,List.length_range]
  change width m + 4 + 1 = 5 + width m
  omega

theorem fresh (m : Nat) : plain e ∉ old m := by
  intro h
  rcases List.mem_append.mp h with ht | hp
  · obtain ⟨_,_,he⟩ := List.mem_map.mp ht
    cases he
  · obtain ⟨q,hq,he⟩ := List.mem_map.mp hp
    cases he
    exact (by decide : e ∉ ordinary) hq

theorem unique (m : Nat) : (tests m).Nodup := by
  refine List.nodup_cons.mpr ⟨fresh m, List.nodup_append.mpr ⟨?_, by decide, ?_⟩⟩
  · exact map_distinct _ List.nodup_range (fun _ _ _ _ h => Test.digit.inj h)
  · intro q hq r hr
    obtain ⟨_,_,rfl⟩ := List.mem_map.mp hq
    obtain ⟨_,_,rfl⟩ := List.mem_map.mp hr
    intro h
    cases h

theorem shared (m : Nat) : Shared (read true) (read false) (old m) := by
  intro q hq
  rcases List.mem_append.mp hq with ht | hp
  · obtain ⟨_,_,rfl⟩ := List.mem_map.mp ht
    funext row
    cases row <;> rfl
  · obtain ⟨q,hq',rfl⟩ := List.mem_map.mp hp
    funext row
    cases row with
    | original i => exact congrFun (additional_shared q hq').1 i
    | extra _ _ => rfl

theorem keep_plain (arm : Bool) (xs us zs : List Nat) (q : Probe) (i : Bool) :
    keep (read arm) (layers xs us zs) (plain q) i =
      layers (keep (information arm) xs q i) (keep block us q i) zs := by
  have he : keep (read arm) (extras us zs) (plain q) i = extras (keep block us q i) zs := by
    induction zs with
    | nil => rfl
    | cons z zs ih =>
      unfold keep at ih ⊢
      rw [extras, List.filter_append, ih, extras, List.filter_map]
      rfl
  unfold keep at he ⊢
  rw [layers, List.filter_append, he, layers, List.filter_map]
  rfl

theorem keep_digit (arm : Bool) (xs us zs : List Nat) (j : Nat) (i : Bool) :
    keep (read arm) (layers xs us zs) (digit j) i =
      layers (if i then [] else xs) us (keep readBit zs j i) := by
  have constant (ys : List Nat) (b : Bool) :
      ys.filter (fun _ => b) = if b then ys else [] := by
    cases b <;> induction ys <;> simp_all
  have he : keep (read arm) (extras us zs) (digit j) i = extras us (keep readBit zs j i) := by
    unfold keep
    induction zs with
    | nil => rfl
    | cons z zs ih =>
      cases i <;> cases hz : z.testBit j <;>
        simp [extras, List.filter_map, Function.comp_def, read, readBit, hz, constant] at ih ⊢ <;> rw [ih]
  unfold keep at he ⊢
  rw [layers,List.filter_append,he,layers]
  cases i <;> simp [List.filter_map, Function.comp_def, read, constant]

/-- The common eight-row blocks have identical remaining plain readings,
    so only the number of surviving tags enters the formula. -/
def combine (m : Nat) (a b : List Nat) : List Nat :=
  (a.zip b).map fun z => z.1 + m*z.2

theorem combine_append (m : Nat) {x y : List Nat} (p q : List Nat)
    (h : x.length = y.length) :
    combine m (x ++ p) (y ++ q) = combine m x y ++ combine m p q := by
  simp only [combine, List.zip_append h, List.map_append]

theorem law_plain (arm : Bool) (xs us zs : List Nat) (qs : List Probe) :
    law (read arm) (layers xs us zs) (qs.map plain) =
    combine zs.length (law (information arm) xs qs) (law block us qs) := by
  induction qs generalizing xs us with
  | nil => rw [List.map_nil, law, layers_length]; rfl
  | cons q qs ih =>
    rw [List.map_cons, law, keep_plain, keep_plain, ih, ih, law, law,
      combine_append zs.length _ _ (by rw [law_length,law_length])]

theorem leaves_plain (arm : Bool) (xs us zs : List Nat) (t : Tree Probe) :
    leaves (read arm) (layers xs us zs) (recode plain (fun _ => false) t) =
      combine zs.length (leaves (information arm) xs t) (leaves block us t) := by
  have size (t : Tree Probe) (xs us : List Nat) :
      (leaves (information arm) xs t).length = (leaves block us t).length := by
    induction t generalizing xs us with
    | stop => rfl
    | ask q l r ihl ihr =>
      rw [leaves, leaves, List.length_append, List.length_append, ihl _ (keep block us q false),
        ihr _ (keep block us q true)]
  induction t generalizing xs us with
  | stop => rw [recode, leaves, layers_length]; rfl
  | ask q l r ihl ihr =>
    simp only [recode, Bool.false_eq_true, ite_false]
    rw [leaves, keep_plain, keep_plain, ihl, ihr, leaves, leaves, combine_append _ _ _ (size l _ _)]

end ProbeFork.Tagged
