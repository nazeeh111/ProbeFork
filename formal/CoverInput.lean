import CoverRate

/-!
The external asymptotic input is isolated as a proposition on ordinary
binary k-cubes. This file proves only implications from that proposition.
-/

namespace ProbeFork.Robust

/-- A dominating set of relative excess at most 1/r over the elementary
    volume bound 2^k/(k+1). The set may contain any vertex. -/
def NearCover (k r : Nat) : Prop :=
  ∃ E : Support (Fin k), (∀ x, E x ∨ ∃ i, E (turn x i)) ∧
    r*(k+1)*size (List.finRange k) E ≤ (r+1)*2^k

/-- Explicit hypothesis for the all-length leading constant only. -/
def EfficientCovering : Prop :=
  ∀ r : Nat, 0 < r → ∃ k₀, ∀ k, k₀ ≤ k → NearCover k r

namespace Embed

variable {k : Nat}

def up (i : Fin k) : Fin (k+2) := ⟨i.val,by omega⟩
def flag (k : Nat) : Fin (k+2) := ⟨k,by omega⟩
def changed (k : Nat) : Fin (k+2) := ⟨k+1,by omega⟩
def axes (k : Nat) := (List.finRange k).map up

theorem up_inj {i j : Fin k} (he : up i = up j) : i = j :=
  Fin.ext (congrArg (@Fin.val (k+2)) he)

theorem up_nodup {l : List (Fin k)} (hn : l.Nodup) : (l.map up).Nodup := by
  induction l with
  | nil => exact .nil
  | cons i is ih =>
    obtain ⟨hi,hn⟩ := List.nodup_cons.mp hn
    refine List.nodup_cons.mpr ⟨?_,ih hn⟩
    intro h
    obtain ⟨j,hj,eq⟩ := List.mem_map.mp h
    exact hi ((up_inj eq) ▸ hj)

theorem axes_length (k : Nat) : (axes k).length = k := by
  rw [axes,List.length_map,List.length_finRange]

theorem axes_lt {i : Fin (k+2)} (hi : i ∈ axes k) : i.val < k := by
  obtain ⟨j,_,rfl⟩ := List.mem_map.mp hi
  exact j.isLt

theorem coordinates (k : Nat) : Coordinates (flag k :: changed k :: axes k) := by
  constructor
  · refine List.nodup_cons.mpr ⟨?_,List.nodup_cons.mpr ⟨?_,up_nodup (List.nodup_finRange _)⟩⟩
    · intro h
      rcases List.mem_cons.mp h with e | e
      · have he : k = k+1 := congrArg Fin.val e
        omega
      · exact Nat.lt_irrefl k (axes_lt e)
    · intro h
      have he : k+1 < k := axes_lt h
      omega
  · intro i
    by_cases hi : i.val < k
    · refine List.mem_cons_of_mem _ (List.mem_cons_of_mem _ (List.mem_map.mpr ?_))
      exact ⟨⟨i.val,hi⟩,List.mem_finRange _,rfl⟩
    by_cases he : i.val = k
    · exact List.mem_cons.mpr (.inl (Fin.ext he))
    · exact List.mem_cons_of_mem _ (List.mem_cons.mpr
        (.inl (Fin.ext (show i.val = k+1 by omega))))

def pull (x : Word (Fin (k+2))) : Word (Fin k) := fun i => x (up i)

theorem pull_turn (x : Word (Fin (k+2))) (i : Fin k) :
    pull (turn x (up i)) = turn (pull x) i := by
  funext j
  by_cases e : j = i
  · subst j; simp [pull]
  · have ne : up j ≠ up i := fun h => e (up_inj h)
    simp [pull,turn,e,ne]

theorem pull_cube (l : List (Fin k)) : (cube (l.map up)).map pull = cube l := by
  induction l with
  | nil => rfl
  | cons i is ih =>
    rw [List.map_cons,cube,List.map_append,cube,← ih]
    simp only [List.map_map,Function.comp_def,pull_turn]

theorem extend_cover (E : Support (Fin k)) (h : ∀ x, E x ∨ ∃ i, E (turn x i)) :
    DominatingSet (axes k) (fun x => E (pull x)) (size (List.finRange k) E) := by
  constructor
  · rw [size,size,← count_map _ pull E,axes,pull_cube]
  · intro x _
    rcases h (pull x) with he | ⟨i,hi⟩
    · exact .inl he
    · exact .inr ⟨up i,List.mem_map.mpr ⟨i,List.mem_finRange _,rfl⟩,by simpa only [pull_turn] using hi⟩

end Embed

open Embed

theorem conditional_separation {k r : Nat} (h : NearCover k r) (hr : 0 < r)
    (hd : 32 ≤ (k+1).log2) (hp : r ≤ (k+1).log2) :
    ∃ n s, Separation k n s ∧ 0 < n ∧ r*(k+1)*(n-s) ≤ (4*r+8)*n := by
  obtain ⟨E,cover,small⟩ := h
  have c : Coordinates (List.finRange k) := ⟨List.nodup_finRange _,List.mem_finRange⟩
  have pos : 0 < size (List.finRange k) E := by
    rcases cover zeroWord with e | ⟨i,e⟩ <;> exact count_positive (c.mem _) e
  obtain ⟨M,s,w,nr,bnd⟩ := sharp_transfer (coordinates k) hr
    (by rw [axes_length]; exact hd) (by rw [axes_length]; exact hp)
    (extend_cover E cover) pos (by rw [axes_length]; exact small)
  rw [axes_length] at w bnd
  have hp' : 0 < 2^k := Nat.pow_pos (by decide)
  exact ⟨2^k+2*size (List.finRange k) E,s,⟨_,_,_,M,coordinates k,axes_length k,w,nr⟩,
    by omega,bnd⟩

end ProbeFork.Robust
