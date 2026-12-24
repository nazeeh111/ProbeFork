import RowsCoherence

/-!
At depth two, matching the identities of fixed successes through pairs
and unordered profiles through triples is enough. Under a one-column
replacement, even the value of every prescribed first test and every
inclusion price is then fixed. No labeled-count hypothesis is necessary.
-/

namespace ProbeFork.Rows.Two

variable {Q R : Type} [DecidableEq Q] {T U : Table Q R} {rs : List R}
  {old menu : List Q} {q e : Q} {x : R} {n : Nat}

theorem aligned_gains (hs : Shared T U old) (hd : Flags T U rs (e :: old))
    (profiles : Triples T U rs old e) :
    ∃ c, Aligned T U rs e c ∧ ∀ i q, q ∈ old →
      forced T (keep T rs e i) old 0 q = forced U (keep U rs e (i ^^ c)) old 0 q := by
  obtain ⟨c,hc,h⟩ := coherent hs profiles
  refine ⟨c,hc,?_⟩
  intro i r hr
  rw [forced,forced,bellman,bellman,bellman,bellman,
    keep_comm T rs e r i false,keep_comm T rs e r i true,
    keep_comm U rs e r _ false,keep_comm U rs e r _ true,
    single_gain hs hd hr (h r hr false),single_gain hs hd hr (h r hr true)]

theorem special_value (hs : Shared T U old) (hd : Flags T U rs (e :: old))
    (profiles : Triples T U rs old e) :
    forced T rs (e :: old) 1 e = forced U rs (e :: old) 1 e := by
  obtain ⟨c,hc,gains⟩ := aligned_gains hs hd profiles
  have child (i : Bool) : bellman T (keep T rs e i) old 1 =
      bellman U (keep U rs e (i ^^ c)) old 1 := by
    rw [bellman_succ,bellman_succ]
    exact best_congr (by rw [singleton,singleton,hc i]) (gains i)
  rw [forced,forced,List.erase_cons_head,child false,child true]
  cases c <;> simp [Nat.add_comm]

theorem ordinary_value (nd : rs.Nodup) (hd : Flags T U rs menu)
    (hq : q ∈ menu) (same : T q = U q) :
    forced T rs menu 1 q = forced U rs menu 1 q := by
  have branch (i : Bool) : bellman T (keep T rs q i) (menu.erase q) 1 =
      bellman U (keep U rs q i) (menu.erase q) 1 := by
    have equal : keep U rs q i = keep T rs q i := by simp only [keep,same]
    rw [equal]
    have unique : (keep T rs q i).Nodup := List.filter_sublist.nodup nd
    have transfer (t : Tree Q) (fit : Fits (menu.erase q) 1 t) :
        score T (keep T rs q i) t = score U (keep T rs q i) t := by
      obtain ⟨qs,sub,len,rfl⟩ := short_fixed fit (Nat.le_refl 1)
      have named : Named T U (keep T rs q i) qs := by
        intro us hu z hz
        obtain ⟨hm,hbit⟩ := List.mem_filter.mp hz
        obtain ⟨f,g⟩ := hd z hm
        have a := f.after hq
        have b := g.after hq
        have ht := beq_iff_eq.mp hbit
        have he : U q z = i := by rw [← same];exact ht
        rw [ht,he,equal] at a b
        have hs : us ⊆ menu.erase q := fun _ hm => sub (hu.subset hm)
        have hl := Nat.le_trans hu.length_le len
        exact ⟨a us hs hl,b us hs hl⟩
      rw [score_batchTree,score_batchTree,← flags_length,← flags_length]
      exact (named.batches unique (.refl _)).length_eq
    obtain ⟨t,ht,et⟩ := bellman_attained T (keep T rs q i) (menu.erase q) 1
    obtain ⟨u,hu,eu⟩ := bellman_attained U (keep T rs q i) (menu.erase q) 1
    apply Nat.le_antisymm
    · rw [← et,transfer _ ht]
      exact score_le _ _ ht
    · rw [← eu,← transfer _ hu]
      exact score_le _ _ hu
  rw [forced,forced,branch,branch]

theorem opening_values (nd : rs.Nodup) (hs : Shared T U old)
    (hd : Flags T U rs (e :: old)) (profiles : Triples T U rs old e) :
    ∀ q ∈ e :: old, forced T rs (e :: old) 1 q = forced U rs (e :: old) 1 q := by
  intro q hq
  rcases List.mem_cons.mp hq with rfl | hm
  · exact special_value hs hd profiles
  · exact ordinary_value nd hd hq (hs q hm)

theorem value (nd : rs.Nodup) (hs : Shared T U old)
    (hd : Flags T U rs (e :: old)) (profiles : Triples T U rs old e) :
    bellman T rs (e :: old) 2 = bellman U rs (e :: old) 2 := by
  rw [bellman_succ,bellman_succ]
  exact best_congr rfl (opening_values nd hs hd profiles)

/-- Any reachable success after a prescribed opening is attained by an
optimal second action on its side. The other child is independent. -/
theorem request_at_two (nd : rs.Nodup) (hx : x ∈ rs) (fu : Resolves U rs menu)
    (h : Covers T U rs rs menu 2 x x)
    (values : ∀ q ∈ menu, forced T rs menu 1 q = forced U rs menu 1 q)
    (can : Feasible T rs menu 2 x true n) : Feasible U rs menu 2 x true n := by
  rcases can.cases with ⟨he,hl⟩ | ⟨q,hq,k,child,hl⟩
  · exact .stop he hl
  have hs : (keep T rs q (T q x)).Nodup := List.filter_sublist.nodup nd
  have hu : (keep U rs q (U q x)).Nodup := List.filter_sublist.nodup nd
  have a := (h.after hq).can (Nat.le_refl 1) (feasible_tests child hs (own T q hx))
  have best := one_free (fu.after hq _) hu (own U q hx) a (Nat.le_refl _)
  refine .ask hq best ?_
  rw [← forced_order,← values q hq,forced_order _ _ _ _ _ (T q x)]
  exact Nat.le_trans hl (Nat.add_le_add_right child.upper _)

theorem inclusion (nd : rs.Nodup) (hs : Shared T U old)
    (ft : Full T rs (e :: old)) (fu : Full U rs (e :: old)) (hx : x ∈ rs)
    (hd : Flags T U rs (e :: old)) (profiles : Triples T U rs old e) :
    Within T rs (e :: old) 2 x true n ↔ Within U rs (e :: old) 2 x true n := by
  have all := opening_values nd hs hd profiles
  unfold Within
  rw [value nd hs hd profiles]
  exact ⟨request_at_two nd hx (fu.resolves nd) (hd x hx).1 all,
    request_at_two nd hx (ft.resolves nd) (hd x hx).2 (fun q hq => (all q hq).symm)⟩

end ProbeFork.Rows.Two
