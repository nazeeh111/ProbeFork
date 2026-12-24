import Selectors
import Majority

/-!
Supply the required labels. Unit words are already represented by the
tail bits, and the zero word needs no bit change. Assign every remaining
word to a different base position.
-/

namespace ProbeFork.Robust

variable {Q : Type} [DecidableEq Q] {base tail : List Q} {x : Word Q}

theorem binomial_zero (n : Nat) : binomial n 0 = 1 := by
  induction n with
  | zero => rfl
  | succ n ih => rw [binomial,ih]

theorem binomial_one (n : Nat) : binomial n 1 = n := by
  induction n with
  | zero => rfl
  | succ n ih => rw [binomial,ih,binomial_zero]

theorem weight_zero (hx : x ∈ cube tail) (h : weight tail x = 0) : x = zeroWord := by
  have he : tail.filter x = [] := by
    unfold weight at h
    exact List.length_eq_zero_iff.mp h
  funext i
  by_cases hi : i ∈ tail
  · have ht := List.filter_eq_nil_iff.mp he i hi
    exact (opposite_bit (Ne.symm ht)).symm
  · exact cube_zero hx hi

theorem weight_one (hn : tail.Nodup) (hx : x ∈ cube tail) (h : weight tail x = 1) :
    ∃ i ∈ tail, x = turn zeroWord i := by
  have hp : ∃ i ∈ tail, x i = true := by
    apply Classical.byContradiction
    intro he
    have hz : tail.filter x = [] :=
      List.filter_eq_nil_iff.mpr (fun i hi h => he ⟨i,hi,h⟩)
    simp [weight,hz] at h
  obtain ⟨i,hi,he⟩ := hp
  have hm := weight_turn hn hi x
  rw [ite_eq_left he] at hm
  have ht : turn x i ∈ cube tail :=
    (perm_turn hi).subset (List.mem_map.mpr ⟨x,hx,rfl⟩)
  have hz := weight_zero ht (by omega)
  exact ⟨i,hi,by rw [← hz,turn_twice]⟩

private theorem assign_labels (hn : base.Nodup) (values : List (Word Q))
    (hl : values.length ≤ base.length) :
    ∃ M : Labels Q, ∀ y ∈ values, ∃ i ∈ base, M i = y := by
  induction base generalizing values with
  | nil =>
    have he : values = [] := List.length_eq_zero_iff.mp (Nat.eq_zero_of_le_zero hl)
    exact ⟨fun _ => zeroWord,by simp [he]⟩
  | cons i is ih =>
    cases values with
    | nil => exact ⟨fun _ => zeroWord,by simp⟩
    | cons x xs =>
      obtain ⟨hi,hn⟩ := List.nodup_cons.mp hn
      obtain ⟨M,hM⟩ := ih hn xs (Nat.le_of_succ_le_succ hl)
      refine ⟨fun j => if j = i then x else M j,?_⟩
      intro y hy
      rcases List.mem_cons.mp hy with rfl | hh
      · exact ⟨i,List.mem_cons_self,by simp⟩
      · obtain ⟨j,hj,e⟩ := hM _ hh
        have ne : j ≠ i := fun he => hi (he ▸ hj)
        exact ⟨j,List.mem_cons_of_mem _ hj,by simp [ne,e]⟩

theorem enough_labels (hn : (base++tail).Nodup)
    (h : 2^tail.length ≤ (base++tail).length + 1) : ∃ M, Covers M base tail := by
  obtain ⟨hb,ht,_⟩ := List.nodup_append.mp hn
  let rest := (cube tail).filter (fun y => decide (2 ≤ weight tail y))
  have len : rest.length + (1 + tail.length) = 2^tail.length := by
    have hp : size tail (fun _ => True) = size tail (fun y => 2 ≤ weight tail y) +
        size tail (fun y => weight tail y < 2) := by
      apply count_parts
      · exact fun _ => iff_of_true trivial (by omega)
      · exact fun _ => by omega
    have hq : size tail (fun y => weight tail y < 2) =
        size tail (fun y => weight tail y = 0) + size tail (fun y => weight tail y = 1) := by
      apply count_parts
      · exact fun _ => by omega
      · exact fun _ => by omega
    have hr : size tail (fun y => 2 ≤ weight tail y) = rest.length := count_filter _ _
    rw [size_full,hq,weight_level ht,weight_level ht,binomial_zero,binomial_one,hr] at hp
    exact hp.symm
  rw [List.length_append] at h
  obtain ⟨M,hm⟩ := assign_labels hb rest (by omega)
  refine ⟨M,?_⟩
  intro y hy
  by_cases h0 : weight tail y = 0
  · exact .inl (weight_zero hy h0)
  by_cases h1 : weight tail y = 1
  · exact .inr (.inl (weight_one ht hy h1))
  · exact .inr (.inr (hm y (List.mem_filter.mpr ⟨hy,decide_eq_true (by omega)⟩)))

end ProbeFork.Robust
