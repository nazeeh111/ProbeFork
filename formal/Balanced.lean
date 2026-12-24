import Information

/-!
Optimal balancing with one purchase left. The two- and three-bit tests
below check all possible subsets of distinct suffixes, including the empty
subset. The proof then applies the check at an arbitrary transcript.
-/

namespace ProbeFork

abbrev Balanced (x y : Nat) := x ≤ y+1 ∧ y ≤ x+1

abbrev FinalSplit (width x y : Nat) :=
  Balanced x y ∨ width = 3 ∧ ((x = 1 ∧ y = 3) ∨ (x = 3 ∧ y = 1))

theorem suffix_two :
    ∀ a b c d : Fin 2,
      Balanced (a.val+b.val) (c.val+d.val) ∨
      Balanced (a.val+c.val) (b.val+d.val) := by
  decide +kernel

/-- The eight variables are the multiplicities at 000,001,...,111.
    The exceptional alternative necessarily has total mass four. -/
theorem suffix_three :
    ∀ a b c d e f g h : Fin 2,
      FinalSplit 3 (a.val+b.val+(c.val+d.val)) (e.val+f.val+(g.val+h.val)) ∨
      FinalSplit 3 (a.val+b.val+(e.val+f.val)) (c.val+d.val+(g.val+h.val)) ∨
      FinalSplit 3 (a.val+c.val+(e.val+g.val)) (b.val+d.val+(f.val+h.val)) := by
  decide +kernel

/-- A radius-one Hamming ball exhibits the obstruction at size four. -/
theorem no_balanced_coordinate :
    let T := masks 2 4 8 0 0
    let rows := [0,1,2,3]
    let qs := [Probe.a,Probe.b,Probe.c]
    profile T rows qs = [1,1,1,1] ∧
      ∀ q ∈ qs, law T rows [q] = [3,1] ∧
        ¬ Balanced (keep T rows q false).length (keep T rows q true).length := by
  decide +kernel

variable {Q R S : Type} [DecidableEq Q] {T : Table Q R} {U : Table Q S}
  {rows : List R} {other : List S} {menu : List Q} {k : Nat}

private theorem split_two (x y : Q) (hr : Resolves T rows [x,y]) :
    ∃ q ∈ [x,y], FinalSplit 2 (keep T rows q false).length (keep T rows q true).length := by
  have small (i j : Bool) : (keep T (keep T rows x i) y j).length ≤ 1 := by
    apply hr [(x,i),(y,j)] _ rfl
    simp [allowed]
  let c (i j : Bool) : Fin 2 := ⟨_, Nat.lt_succ_of_le (small i j)⟩
  have hx (i : Bool) : (keep T rows x i).length = (c i false).val + (c i true).val :=
    length_split T _ y
  have hy (j : Bool) : (keep T rows y j).length = (c false j).val + (c true j).val := by
    rw [length_split T _ x, keep_comm T rows y x j false, keep_comm T rows y x j true]
  rcases suffix_two (c false false) (c false true) (c true false) (c true true) with h | h
  · exact ⟨x, by simp, .inl (by rw [hx,hx]; exact h)⟩
  · exact ⟨y, by simp, .inl (by rw [hy,hy]; exact h)⟩

private theorem split_three (x y z : Q) (hr : Resolves T rows [x,y,z]) :
    ∃ q ∈ [x,y,z], FinalSplit 3 (keep T rows q false).length (keep T rows q true).length := by
  have small (i j k : Bool) :
      (keep T (keep T (keep T rows x i) y j) z k).length ≤ 1 := by
    apply hr [(x,i),(y,j),(z,k)] _ rfl
    simp [allowed]
  let c (i j k : Bool) : Fin 2 := ⟨_, Nat.lt_succ_of_le (small i j k)⟩
  have hxy (i j : Bool) : (keep T (keep T rows x i) y j).length =
      (c i j false).val + (c i j true).val := length_split T _ z
  have hx (i : Bool) : (keep T rows x i).length =
      (c i false false).val + (c i false true).val +
      ((c i true false).val + (c i true true).val) := by
    rw [length_split T _ y,hxy,hxy]
  have hy (j : Bool) : (keep T rows y j).length =
      (c false j false).val + (c false j true).val +
      ((c true j false).val + (c true j true).val) := by
    rw [length_split T _ x, keep_comm T rows y x j false, keep_comm T rows y x j true,
      hxy,hxy]
  have hxz (i k : Bool) : (keep T (keep T rows x i) z k).length =
      (c i false k).val + (c i true k).val := by
    rw [length_split T _ y, keep_comm T _ z y k false, keep_comm T _ z y k true]
  have hz (k : Bool) : (keep T rows z k).length =
      (c false false k).val + (c false true k).val +
      ((c true false k).val + (c true true k).val) := by
    rw [length_split T _ x, keep_comm T rows z x k false, keep_comm T rows z x k true,
      hxz,hxz]
  rcases suffix_three (c false false false) (c false false true) (c false true false)
    (c false true true) (c true false false) (c true false true) (c true true false)
    (c true true true) with h | h | h
  · exact ⟨x, by simp, by rw [hx,hx]; exact h⟩
  · exact ⟨y, by simp, by rw [hy,hy]; exact h⟩
  · exact ⟨z, by simp, by rw [hz,hz]; exact h⟩

theorem Resolves.final_split (hr : Resolves T rows menu)
    (hm : menu.length = 2 ∨ menu.length = 3) :
    ∃ q ∈ menu, FinalSplit menu.length
      (keep T rows q false).length (keep T rows q true).length := by
  match menu with
  | [x,y] => exact split_two x y hr
  | [x,y,z] => exact split_three x y z hr
  | [] | [_] | _ :: _ :: _ :: _ :: _ => simp at hm

theorem Resolves.balanced_three (hr : Resolves T rows menu) (hm : menu.length = 3)
    (hs : rows.length ≠ 4) :
    ∃ q ∈ menu, Balanced (keep T rows q false).length (keep T rows q true).length := by
  obtain ⟨q,hq,h⟩ := hr.final_split (.inr hm)
  have := length_split T rows q
  exact ⟨q,hq,by unfold FinalSplit at h; omega⟩

open Lean.Grind Std
variable {A : Type} [IntModule A] [LE A] [LT A] [IsLinearOrder A]
    [LawfulOrderLT A] [OrderedAdd A] {F : Nat → A}

private theorem spread (hf : Convex F) (x y n : Nat) (h : x+n ≤ y) :
    F (x+n) + F y ≤ F x + F (y+n) := by
  induction n generalizing x with
  | zero => exact le_refl _
  | succ n ih =>
    have hs := ih (x+1) (by omega)
    have hc := hf.2 x (y+n) (by omega)
    rw [show x+(n+1) = x+1+n by omega]
    grind

private theorem sorted_minimum (hf : Convex F) {a b x y : Nat}
    (ha : a ≤ b) (hb : b ≤ a+1) (hx : x ≤ y) (hs : a+b = x+y) :
    F a + F b ≤ F x + F y := by
  have : x ≤ a := by omega
  obtain ⟨n,hn⟩ := Nat.exists_eq_add_of_le this
  rw [hn, show y = b+n by omega]
  exact spread hf _ _ _ (by omega)

theorem balanced_minimum (hf : Convex F) {a b x y : Nat}
    (ha : Balanced a b) (hs : a+b = x+y) :
    F a + F b ≤ F x + F y := by
  rcases Nat.le_total a b with hab | hab <;> rcases Nat.le_total x y with hxy | hxy
  · exact sorted_minimum hf hab ha.2 hxy hs
  · rw [AddCommMonoid.add_comm (F x)]
    exact sorted_minimum hf hab ha.2 hxy (by omega)
  · rw [AddCommMonoid.add_comm (F a)]
    exact sorted_minimum hf hab ha.1 hxy (by omega)
  · rw [AddCommMonoid.add_comm (F a), AddCommMonoid.add_comm (F x)]
    exact sorted_minimum hf hab ha.1 hxy (by omega)

theorem final_minimum (hf : Convex F) {a b x y w : Nat}
    (ha : FinalSplit w a b) (hs : a+b = x+y)
    (flat : w = 3 → F 2 - F 1 = F 3 - F 2) : F a + F b ≤ F x + F y := by
  rcases ha with h | ⟨hw,h⟩
  · exact balanced_minimum hf h hs
  have he := flat hw
  have hm := balanced_minimum hf (a := 2) (b := 2) (x := x) (y := y)
    (by decide) (by omega)
  rcases h with ⟨rfl,rfl⟩ | ⟨rfl,rfl⟩ <;> grind

end ProbeFork
