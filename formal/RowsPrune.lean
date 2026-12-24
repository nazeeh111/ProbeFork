import RowsPrice

/-!
Remove purchases which cannot split the current live set. The score and
the decision on every named case remain unchanged.
-/

namespace ProbeFork.Rows

open Tree

variable {Q R : Type} {T : Table Q R} {rs : List R} {menu : List Q}
  {b : Nat} {t : Tree Q}

inductive Informative (T : Table Q R) : List R → Tree Q → Prop where
  | stop {rs : List R} : Informative T rs .stop
  | ask {rs : List R} {q : Q} {l r : Tree Q}
      (left : 0 < (keep T rs q false).length) (right : 0 < (keep T rs q true).length)
      (hl : Informative T (keep T rs q false) l)
      (hr : Informative T (keep T rs q true) r) : Informative T rs (.ask q l r)

theorem unasked {q : Q} {i : Bool} (h : (keep T rs q i).length = 0) :
    keep T rs q (!i) = rs ∧ ∀ x ∈ rs, T q x = !i := by
  have size := length_split T rs q
  have eq : (keep T rs q (!i)).length = rs.length := by
    cases i <;> simp only [Bool.not_false,Bool.not_true] <;> omega
  have kept : keep T rs q (!i) = rs := List.filter_sublist.eq_of_length eq
  refine ⟨kept,?_⟩
  intro x hx
  have hx' : x ∈ keep T rs q (!i) := by rw [kept];exact hx
  exact beq_iff_eq.mp (List.mem_filter.mp hx').2

variable [DecidableEq Q]

theorem prune (T : Table Q R) (rs : List R) (fit : Fits menu b t) :
    ∃ u, Fits menu b u ∧ Informative T rs u ∧ score T rs u = score T rs t ∧
      ∀ x ∈ rs, hit T rs x u = hit T rs x t := by
  induction fit generalizing rs with
  | stop => exact ⟨stop,.stop,.stop,rfl,fun _ _ => rfl⟩
  | @ask menu b q l r hq _ _ il ir =>
    by_cases left : (keep T rs q false).length = 0
    · obtain ⟨u,hu,good,sc,hits⟩ := ir rs
      obtain ⟨kept,all⟩ := unasked left
      change keep T rs q true = rs at kept
      refine ⟨u,fits_extra hu List.erase_sublist,good,?_,?_⟩
      · have zero := Nat.eq_zero_of_le_zero (Nat.le_trans (score_le_rows T _ l)
          (Nat.le_of_eq left))
        rw [score,zero,Nat.zero_add,kept,sc]
      · intro x hx
        have bit : T q x = true := all x hx
        rw [hit,bit,kept]
        exact hits x hx
    by_cases right : (keep T rs q true).length = 0
    · obtain ⟨u,hu,good,sc,hits⟩ := il rs
      obtain ⟨kept,all⟩ := unasked right
      change keep T rs q false = rs at kept
      refine ⟨u,fits_extra hu List.erase_sublist,good,?_,?_⟩
      · have zero := Nat.eq_zero_of_le_zero (Nat.le_trans (score_le_rows T _ r)
          (Nat.le_of_eq right))
        rw [score,zero,Nat.add_zero,kept,sc]
      · intro x hx
        have bit : T q x = false := all x hx
        rw [hit,bit,kept]
        exact hits x hx
    obtain ⟨u,hu,gu,su,eu⟩ := il (keep T rs q false)
    obtain ⟨v,hv,gv,sv,ev⟩ := ir (keep T rs q true)
    refine ⟨ask q u v,.ask hq hu hv,.ask (Nat.pos_of_ne_zero left) (Nat.pos_of_ne_zero right)
      gu gv,by rw [score,score,su,sv],?_⟩
    intro x hx
    have h := own T q hx
    rw [hit,hit]
    cases bit : T q x <;> rw [bit] at h
    · exact eu x h
    · exact ev x h

end ProbeFork.Rows
