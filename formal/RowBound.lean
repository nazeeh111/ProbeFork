import Routes

/-!
Uniform row lower bounds for arbitrary menu widths. The only matching
hypotheses are the labeled counts at order k and the nonempty-cell size
multisets at order k+1. No search or symmetry reduction is used.
-/

namespace ProbeFork

private theorem padded (xs : List Nat) :
    ∃ n, xs.Perm (xs.filter (· != 0) ++ List.replicate n 0) := by
  induction xs with
  | nil => exact ⟨0, .refl _⟩
  | cons x xs ih =>
    obtain ⟨n,h⟩ := ih
    by_cases hx : x = 0
    · subst x
      refine ⟨n+1, ?_⟩
      rw [List.replicate_succ, List.filter_cons_of_neg (by decide)]
      exact List.perm_cons_append_cons _ h
    · refine ⟨n, ?_⟩
      rw [List.filter_cons_of_pos (by simpa using hx)]
      exact h.cons _

variable {Q R S : Type} {T : Table Q R} {U : Table Q S}
  {rows : List R} {other : List S} {menu : List Q} {k : Nat}

def ProfilesAt (T : Table Q R) (U : Table Q S) (rows : List R) (other : List S)
    (menu : List Q) (j : Nat) : Prop :=
  ∀ qs : List Q, qs.Sublist menu → qs.length = j →
    (profile T rows qs).Perm (profile U other qs)

theorem ProfilesAt.with_zeros (h : ProfilesAt T U rows other menu (k+1)) :
    NextProfiles T U rows other menu k := by
  intro qs hs hl
  have hp := h qs hs hl
  obtain ⟨n,hn⟩ := padded (law T rows qs)
  obtain ⟨m,hm⟩ := padded (law U other qs)
  have en := hn.length_eq
  have em := hm.length_eq
  rw [law_length, List.length_append, List.length_replicate] at en em
  have ef := hp.length_eq
  unfold profile at ef
  have he : n = m := by omega
  subst m
  exact hn.trans ((hp.append_right _).trans hm.symm)

theorem NextProfiles.symm (h : NextProfiles T U rows other menu k) :
    NextProfiles U T other rows menu k := fun _ hs hl => (h _ hs hl).symm

variable [DecidableEq Q]

theorem forced_full (hr : Resolves T rows menu) (hm : menu.length ≤ k+1)
    {q : Q} (hq : q ∈ menu) : forced T rows menu k q = rows.length := by
  have hl := (List.perm_cons_erase hq).length_eq
  rw [List.length_cons] at hl
  have he : (menu.erase q).length ≤ k := by omega
  rw [forced, bellman_full (hr.after hq false) he, bellman_full (hr.after hq true) he,
    ← length_split]

private theorem transfer_values (hk : 2 ≤ k) (hm : k ≤ menu.length)
    (hu : Resolves U other menu) (hc : SameCounts T U rows other menu k)
    (hp : NextProfiles T U rows other menu k)
    (few : ¬ (rows.length % 2 = 0 ∧ 2^k + 6 ≤ rows.length)) :
    bellman T rows menu (k+1) ≤ bellman U other menu (k+1) ∧
    ∀ q ∈ menu, forced T rows menu k q ≤ forced U other menu k q := by
  constructor
  · obtain ⟨t,ht,he⟩ := bellman_attained T rows menu (k+1)
    obtain ⟨u,hv,_,hi⟩ := small_rows_transfer hk hm hu hc hp few ht
    rw [← he]
    exact Nat.le_trans hi.certification (score_le U other hv)
  · intro q hq
    obtain ⟨l,r,ht,he⟩ := (forced_exact T rows k hq).2
    obtain ⟨u,hv,hr,hi⟩ := small_rows_transfer hk hm hu hc hp few ht
    rw [← he]
    apply Nat.le_trans hi.certification
    cases u with
    | stop => cases hr
    | ask p x y =>
      have : q = p := Option.some.inj hr
      subst p
      exact (forced_exact U other k hq).1 x y hv

/-- Different adaptive optima or even a single different forced-root value
    require an even number of rows, at least 2^k + 6. -/
theorem row_bound (hk : 2 ≤ k) (hn : rows.length = other.length)
    (hr : Resolves T rows menu) (hu : Resolves U other menu)
    (hc : SameCounts T U rows other menu k) (hp : ProfilesAt T U rows other menu (k+1))
    (gap : bellman T rows menu (k+1) ≠ bellman U other menu (k+1) ∨
      ∃ q ∈ menu, forced T rows menu k q ≠ forced U other menu k q) :
    rows.length % 2 = 0 ∧ 2^k + 6 ≤ rows.length := by
  by_cases h : rows.length % 2 = 0 ∧ 2^k + 6 ≤ rows.length
  · exact h
  apply False.elim
  by_cases hm : k ≤ menu.length
  · have h₀ := transfer_values hk hm hu hc hp.with_zeros h
    have h₁ := transfer_values hk hm hr hc.symm hp.with_zeros.symm (hn ▸ h)
    rcases gap with hg | ⟨q,hq,hg⟩
    · exact hg (Nat.le_antisymm h₀.1 h₁.1)
    · exact hg (Nat.le_antisymm (h₀.2 q hq) (h₁.2 q hq))
  · have hall : menu.length ≤ k+1 := by omega
    rcases gap with hg | ⟨q,hq,hg⟩
    · exact hg (by rw [bellman_full hr hall, bellman_full hu hall, hn])
    · exact hg (by rw [forced_full hr hall hq, forced_full hu hall hq, hn])

open Lean.Grind Std

theorem convex_row_bound {A : Type} [IntModule A] [LE A] [LT A] [IsLinearOrder A]
    [LawfulOrderLT A] [OrderedAdd A] {F : Nat → A} (hf : Convex F)
    (hk : 2 ≤ k) (hn : rows.length = other.length)
    (hr : Resolves T rows menu) (hu : Resolves U other menu)
    (hc : SameCounts T U rows other menu k) (hp : ProfilesAt T U rows other menu (k+1))
    {x y : A} (hx : AdaptiveMinimum T rows menu (k+1) (cost F) x)
    (hy : AdaptiveMinimum U other menu (k+1) (cost F) y)
    (hgap : x ≠ y) : rows.length % 2 = 0 ∧ 2^k + 6 ≤ rows.length := by
  by_cases h : rows.length % 2 = 0 ∧ 2^k + 6 ≤ rows.length
  · exact h
  have hm : k ≤ menu.length :=
    Nat.le_trans (by omega : k ≤ k+3) (convex_limits hf hr hu hn hc hx hy hgap).1
  obtain ⟨t,ht,et⟩ := hx.2
  obtain ⟨u,hv,eu⟩ := hy.2
  obtain ⟨v,hv',_,iv⟩ := small_rows_transfer hk hm hu hc hp.with_zeros h ht
  obtain ⟨w,hw,_,iw⟩ := small_rows_transfer hk hm hr hc.symm hp.with_zeros.symm (hn ▸ h) hv
  have ha := le_trans (hy.1 v hv') (iv.convex hf)
  have hb := le_trans (hx.1 w hw) (iw.convex hf)
  rw [et] at ha
  rw [eu] at hb
  exact False.elim (hgap (le_antisymm hb ha))

end ProbeFork
