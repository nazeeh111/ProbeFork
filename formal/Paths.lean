import Static

/-!
Translate from one canonical ordering of each fixed subset to every
legal transcript. Neither count agreement nor success depends on the
ordering convention used for the list of probes.
-/

namespace ProbeFork

variable {Q R S : Type}

theorem alive_perm (T : Table Q R) (rows : List R) {xs ys : List (Q × Bool)}
    (p : xs.Perm ys) : alive T rows xs = alive T rows ys := by
  induction p generalizing rows with
  | nil => rfl
  | cons x _ ih => exact ih (keep T rows x.1 x.2)
  | swap x y ps =>
    rw [alive, alive, alive, alive, keep_comm]
  | trans _ _ h₁ h₂ => exact (h₁ _).trans (h₂ _)

theorem alive_mem (T : Table Q R) (rows : List R) (path : List (Q × Bool)) :
    (alive T rows path).length ∈ law T rows (path.map Prod.fst) := by
  induction path generalizing rows with
  | nil => exact List.mem_cons_self
  | cons p ps ih =>
    rw [List.map_cons, law]
    rcases p with ⟨q, _ | _⟩
    · exact List.mem_append.mpr (.inl (ih _))
    · exact List.mem_append.mpr (.inr (ih _))

private theorem word_eq {T : Table Q R} {U : Table Q S} {rows : List R} {other : List S}
    (path : List (Q × Bool))
    (h : law T rows (path.map Prod.fst) = law U other (path.map Prod.fst)) :
    (alive T rows path).length = (alive U other path).length := by
  induction path generalizing rows other with
  | nil => simpa [law, alive] using h
  | cons p ps ih =>
    rw [List.map_cons, law, law] at h
    obtain ⟨h0,h1⟩ := List.append_inj h (by rw [law_length, law_length])
    rcases p with ⟨q, _ | _⟩
    · exact ih h0
    · exact ih h1

variable [DecidableEq Q]

private theorem insert_word {p : Q × Bool} {menu : List Q} {path : List (Q × Bool)}
    (hp : p.1 ∈ menu) (h : (path.map Prod.fst).Sublist (menu.erase p.1)) :
    ∃ word, (p :: path).Perm word ∧ (word.map Prod.fst).Sublist menu := by
  induction menu generalizing path with
  | nil => cases hp
  | cons q qs ih =>
    by_cases he : q = p.1
    · subst q
      rw [List.erase_cons_head] at h
      exact ⟨p :: path, .refl _, .cons_cons _ h⟩
    have hq := (List.mem_cons.mp hp).resolve_left (Ne.symm he)
    rw [List.erase_cons_tail (by simpa using he)] at h
    rcases List.sublist_cons_iff.mp h with hh | ⟨tail, heq, ht⟩
    · obtain ⟨word, hw, hs⟩ := ih hq hh
      exact ⟨word, hw, .cons q hs⟩
    · cases path with
      | nil => cases heq
      | cons r rs =>
        rw [List.map_cons] at heq
        obtain ⟨hr, rfl⟩ := List.cons.inj heq
        obtain ⟨word, hw, hs⟩ := ih hq ht
        subst q
        exact ⟨r :: word, (List.Perm.swap r p rs).trans (hw.cons r), .cons_cons _ hs⟩

theorem order_word {menu : List Q} {path : List (Q × Bool)} (h : allowed menu path) :
    ∃ word, path.Perm word ∧ (word.map Prod.fst).Sublist menu := by
  induction path generalizing menu with
  | nil => exact ⟨[], .nil, List.nil_sublist _⟩
  | cons p ps ih =>
    obtain ⟨word, hw, hs⟩ := ih h.2
    obtain ⟨word', hw', hs'⟩ := insert_word (p := p) h.1 hs
    exact ⟨word', (hw.cons p).trans hw', hs'⟩

variable {T : Table Q R} {U : Table Q S} {rows : List R} {other : List S} {menu : List Q}
  {k b : Nat}

theorem resolves_of_profile (h : profile T rows menu = List.replicate rows.length 1) :
    Resolves T rows menu := by
  intro path hp hl
  obtain ⟨word, hw, hs⟩ := order_word hp
  have he : word.map Prod.fst = menu := hs.eq_of_length (by
    rw [List.length_map, ← hw.length_eq, hl])
  rw [alive_perm T rows hw]
  have hm := alive_mem T rows word
  rw [he] at hm
  by_cases hz : (alive T rows word).length = 0
  · exact Nat.le_trans (Nat.le_of_eq hz) (Nat.zero_le _)
  have hf : (alive T rows word).length ∈ profile T rows menu :=
    List.mem_filter.mpr ⟨hm, by simpa using hz⟩
  rw [h, List.mem_replicate] at hf
  exact Nat.le_of_eq hf.2

theorem Matched.counts {V : Table Q R}
    (h : Matched T V rows menu k) (hb : b ≤ k) : SameCounts T V rows rows menu b := by
  intro path hp hl
  obtain ⟨word, hw, hs⟩ := order_word hp
  rw [alive_perm T rows hw, alive_perm V rows hw]
  apply word_eq
  apply (h _ hs).2
  rw [List.length_map, ← hw.length_eq, hl]
  exact hb

theorem score_eq_of_counts (hc : ∀ n ≤ b, SameCounts T U rows other menu n)
    {t : Tree Q} (ht : Fits menu b t) : score T rows t = score U other t := by
  induction ht generalizing rows other with
  | stop =>
    have he : rows.length = other.length := hc 0 (Nat.zero_le _) [] trivial rfl
    rw [score, score, singleton, singleton, he]
  | ask hq _ _ ihl ihr =>
    rw [score, score,
      ihl (fun n hn => (hc (n+1) (Nat.succ_le_succ hn)).after hq false),
      ihr (fun n hn => (hc (n+1) (Nat.succ_le_succ hn)).after hq true)]

theorem Matched.common_score {V : Table Q R} (h : Matched T V rows menu k)
    {t : Tree Q} (ht : Fits menu k t) : score T rows t = score V rows t :=
  score_eq_of_counts (fun _ hn => h.counts hn) ht

end ProbeFork
