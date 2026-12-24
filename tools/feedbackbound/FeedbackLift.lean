import FeedbackValue
import Lift

/-!
Replace a test e by two shares, reading z and e XOR z. Paying for
one share gives back the old two-arm experiment up to a public flip.
The upper bound treats every interleaving of shares and ordinary tests.
-/

namespace ProbeFork.Feedback

variable {Q R P S : Type}

section Map
variable (v : View) (T U : Table Q R) (A B : Table P S) (f : Q → P)
  (g h : R → S) (flip : Q → Bool)
  (left : ∀ q r, A (f q) (g r) = (T q r ^^ flip q))
  (right : ∀ q r, B (f q) (h r) = (U q r ^^ flip q))

include left right in
theorem blind_map (xs ys : List R) (menu : List Q) :
    Blind v A B (xs.map g) (ys.map h) (menu.map f) ↔ Blind v T U xs ys menu := by
  cases v with
  | raw | known => rfl
  | mask =>
    change SameMask A B (xs.map g) (ys.map h) (menu.map f) ↔ SameMask T U xs ys menu
    have side (q : Q) :
        (Splits A (xs.map g) (f q) ↔ Splits B (ys.map h) (f q)) ↔
        (Splits T xs q ↔ Splits U ys q) := by
      simp only [Splits,keep_map T A f g flip left,keep_map U B f h flip right,List.length_map]
      cases flip q <;> simp [and_comm]
    constructor
    · intro agree q hq
      exact (side q).mp (agree _ (List.mem_map.mpr ⟨q,hq,rfl⟩))
    · intro agree p hp
      obtain ⟨q,hq,rfl⟩ := List.mem_map.mp hp
      exact (side q).mpr (agree q hq)
  | counts =>
    change SameForecast A B (xs.map g) (ys.map h) (menu.map f) ↔ SameForecast T U xs ys menu
    have side (q : Q) (i : Bool) :
        (keep A (xs.map g) (f q) i).length = (keep B (ys.map h) (f q) i).length ↔
        (keep T xs q (i ^^ flip q)).length = (keep U ys q (i ^^ flip q)).length := by
      rw [keep_map T A f g flip left, keep_map U B f h flip right, List.length_map,
        List.length_map]
    constructor
    · intro agree q hq i
      have eq := (side q _).mp (agree (f q) (List.mem_map.mpr ⟨q,hq,rfl⟩) (i ^^ flip q))
      simpa using eq
    · intro agree p hp i
      obtain ⟨q,hq,rfl⟩ := List.mem_map.mp hp
      exact (side q i).mpr (agree q hq _)

include left right in
/-- The test renaming and answer flips must be common. The two lists
of possible rows can use different row maps. -/
theorem value_map [DecidableEq Q] [DecidableEq P] (hf : Function.Injective f)
    (xs ys : List R) (menu : List Q) (b : Nat) :
    value v A B (xs.map g) (ys.map h) (menu.map f) b = value v T U xs ys menu b := by
  induction b generalizing xs ys menu with
  | zero => simp [value,singleton]
  | succ b ih =>
    have same := blind_map v T U A B f g h flip left right xs ys menu
    by_cases seen : Blind v T U xs ys menu
    · rw [value_blind (same.mpr seen),value_blind seen,best_map]
      apply best_congr (by simp [singleton])
      intro q _
      simp only [opening,keep_map T A f g flip left,keep_map U B f h flip right,
        map_erase f hf,ih]
      cases flip q <;> simp [Nat.add_comm]
    · rw [value_reveal (mt same.mp seen),value_reveal seen,
        bellman_map T A f g flip hf left,bellman_map U B f h flip hf right]

end Map

variable [DecidableEq Q] {v : View} {T U : Table Q R} {xs ys : List R}
  {e : Q} {old : List Q}

/-- When both settings are still possible, a split in the lifted
display implies one in the original display. The converse can fail. -/
theorem Blind.lifted (h : Blind v T U xs ys (e :: old)) (he : e ∉ old)
    (hx : 0 < xs.length) (hy : 0 < ys.length) :
    Blind v (lift T e) (lift U e) (expand xs) (expand ys) (some e :: more old) := by
  cases v with
  | raw => trivial
  | known => exact False.elim h
  | mask =>
    change SameMask T U xs ys (e :: old) at h
    have balanced (m : Bool) :
        Splits (lift T e) (expand xs) (share e m) ↔
        Splits (lift U e) (expand ys) (share e m) := by
      simp [Splits,keep_share,hx,hy]
    intro q hq
    simp only [more,List.mem_cons,List.mem_map] at hq
    rcases hq with rfl | rfl | ⟨q,hq,rfl⟩
    · exact balanced true
    · exact balanced false
    have ne : q ≠ e := fun eq => he (eq ▸ hq)
    simpa [Splits,keep_old T xs ne,keep_old U ys ne,expand_length] using
      h q (List.mem_cons_of_mem _ hq)
  | counts =>
    change SameForecast T U xs ys (e :: old) at h
    have size : xs.length = ys.length := by
      rw [length_split T xs e, length_split U ys e, h e List.mem_cons_self false,
        h e List.mem_cons_self true]
    have balanced (m i : Bool) :
        (keep (lift T e) (expand xs) (share e m) i).length =
        (keep (lift U e) (expand ys) (share e m) i).length := by
      rw [keep_share,keep_share,List.length_map,List.length_map,size]
    intro q hq i
    simp only [more,List.mem_cons,List.mem_map] at hq
    rcases hq with rfl | rfl | ⟨q,hq,rfl⟩
    · exact balanced true i
    · exact balanced false i
    have ne : q ≠ e := fun eq => he (eq ▸ hq)
    rw [keep_old T xs ne,keep_old U ys ne,expand_length,expand_length,
      h q (List.mem_cons_of_mem _ hq) i]

theorem opening_share (v : View) (T U : Table Q R) (xs ys : List R)
    (he : e ∉ old) (b : Nat) (m : Bool) :
    opening v (lift T e) (lift U e) (expand xs) (expand ys)
      (some e :: more old) b (share e m) = 2 * value v T U xs ys (e :: old) b := by
  have side (i : Bool) :
      value v (lift T e) (lift U e)
        (keep (lift T e) (expand xs) (share e m) i)
        (keep (lift U e) (expand ys) (share e m) i)
        (dropQuery (some e :: more old) (share e m)) b = value v T U xs ys (e :: old) b := by
    rw [keep_share,keep_share,relabel_menu old e he]
    exact value_map v T U _ _ _ _ _ (phase e i)
      (section_read T e m i) (section_read U e m i) (relabel_injective _ _) _ _ _ _
  rw [opening,side,side,Nat.two_mul]

/-- One extra measurement doubles the pooled optimum in every view.
The starting survivor lists need not match. -/
theorem value_lift (v : View) (T U : Table Q R) (xs ys : List R)
    (he : e ∉ old) (b : Nat) :
    value v (lift T e) (lift U e) (expand xs) (expand ys) (some e :: more old) (b+1) =
      2 * value v T U xs ys (e :: old) b := by
  apply Nat.le_antisymm
  case h₂ =>
    rw [← opening_share v T U xs ys he b true]
    exact opening_le _ _ _ _ _ _ List.mem_cons_self
  induction b using Nat.strongRecOn generalizing xs ys old with
  | ind budget ih =>
    by_cases gap : value v T U xs ys (e :: old) budget ≠
        bellman T xs (e :: old) budget + bellman U ys (e :: old) budget
    · obtain ⟨blind,hx,hy⟩ := active gap
      rw [value_blind (blind.lifted he hx hy)]
      rcases best_cases (singleton (expand xs) + singleton (expand ys))
        (opening v (lift T e) (lift U e) (expand xs) (expand ys)
          (some e :: more old) budget) (some e :: more old) with stop | ⟨q,hq,top⟩
      · rw [stop,expanded_singleton,expanded_singleton]
        exact Nat.zero_le _
      rw [top]
      simp only [more,List.mem_cons,List.mem_map] at hq
      rcases hq with rfl | rfl | ⟨q,hq,rfl⟩
      · exact Nat.le_of_eq (opening_share v T U xs ys he _ true)
      · exact Nat.le_of_eq (opening_share v T U xs ys he _ false)
      have ne : q ≠ e := fun eq => he (eq ▸ hq)
      have erase := drop_old old ne
      unfold dropQuery at erase
      simp only [opening,erase,keep_old T xs ne,keep_old U ys ne]
      cases budget with
      | zero => simp [value,expanded_singleton]
      | succ b =>
        have he' : e ∉ old.erase q := fun h => he (List.mem_of_mem_erase h)
        have child := ih b (Nat.lt_succ_self b) (old := old.erase q)
        apply Nat.le_trans (Nat.add_le_add (child _ _ he') (child _ _ he'))
        rw [← Nat.mul_add]
        apply Nat.mul_le_mul_left
        have bought := opening_le v T U xs ys b (List.mem_cons_of_mem e hq)
        simpa [opening,Ne.symm ne] using bought
    · apply Nat.le_trans (le_informed _ _ _ _ _ _ _)
      rw [bellman_lift T xs old e he,bellman_lift U ys old e he,
        Classical.byContradiction gap,Nat.mul_add]
      exact Nat.le_refl _

end ProbeFork.Feedback
