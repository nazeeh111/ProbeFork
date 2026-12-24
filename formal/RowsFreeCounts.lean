import RowsNormalize
import RowsFlags

/-!
The miss-price obstruction in a single-replacement pair does not need
any labeled laws. The identities of fixed successes suffice. At budget
zero or one every tree is a fixed batch. For larger budgets we use a
dichotomy between full alignment and a mixed pair of singletons.
-/

namespace ProbeFork.Rows

variable {Q R : Type} {T U : Table Q R} {rs : List R}
  {old menu qs : List Q} {e : Q} {x : R} {b n : Nat} {want : Bool}

theorem flags_unique (T : Table Q R) (nd : rs.Nodup) (qs : List Q) :
    (flags T rs qs).Nodup := by
  induction qs generalizing rs with
  | nil =>
    rw [flags]
    split
    · exact nd
    · exact .nil
  | cons q qs ih =>
    have side (i : Bool) : (keep T rs q i).Nodup := List.filter_sublist.nodup nd
    rw [flags]
    refine List.nodup_append.mpr ⟨ih (side false),ih (side true),?_⟩
    intro u hu v hv eq
    subst v
    have h₀ := List.mem_filter.mp ((flags_mem (side false)).mp hu).1
    have h₁ := List.mem_filter.mp ((flags_mem (side true)).mp hv).1
    exact Bool.false_ne_true ((beq_iff_eq.mp h₀.2).symm.trans (beq_iff_eq.mp h₁.2))

theorem Named.batches (hn : Named T U rs menu) (nd : rs.Nodup) (sub : qs.Sublist menu) :
    (flags T rs qs).Perm (flags U rs qs) := by
  apply (List.perm_ext_iff_of_nodup (flags_unique _ nd _) (flags_unique _ nd _)).mpr
  intro z
  rw [flags_mem nd,flags_mem nd]
  exact ⟨fun h => ⟨h.1,(hn _ sub _ h.1).mp h.2⟩,
    fun h => ⟨h.1,(hn _ sub _ h.1).mpr h.2⟩⟩

variable [DecidableEq Q]

theorem Named.short_plan (hn : Named T U rs menu) (nd : rs.Nodup)
    (low : b ≤ 1) {t : Tree Q} (ht : Fits menu b t) :
    score T rs t = score U rs t ∧ ∀ x ∈ rs, hit T rs x t = hit U rs x t := by
  have shape : ∃ qs, qs.Sublist menu ∧ t = batchTree qs := by
    cases ht with
    | stop => exact ⟨[],List.nil_sublist _,rfl⟩
    | @ask _ d q l r hq hl hr =>
      have zero : d = 0 := by omega
      subst d
      cases hl
      cases hr
      exact ⟨[q],List.singleton_sublist.mpr hq,rfl⟩
  obtain ⟨qs,sub,rfl⟩ := shape
  constructor
  · rw [score_batchTree,score_batchTree,← flags_length,← flags_length]
    exact (hn.batches nd sub).length_eq
  · intro z hz
    apply Bool.eq_iff_iff.mpr
    rw [hit_fixed T nd hz,hit_fixed U nd hz]
    exact hn qs sub z hz

theorem Named.short_transfer (hn : Named T U rs menu) (nd : rs.Nodup) (hx : x ∈ rs)
    (low : b ≤ 1) (h : Within T rs menu b x want n) : Within U rs menu b x want n := by
  obtain ⟨t,ht,flag,le⟩ := h
  obtain ⟨u,hu,eu⟩ := bellman_attained U rs menu b
  have best := score_le T rs hu
  rw [(hn.short_plan nd low hu).1,eu] at best
  obtain ⟨sc,hits⟩ := hn.short_plan nd low ht
  exact ⟨t,ht,(hits _ hx).symm.trans flag,by omega⟩

theorem named_miss_unlabeled (nd : rs.Nodup) (hd : (e :: old).Nodup)
    (hs : Shared T U old) (ft : Full T rs (e :: old)) (fu : Full U rs (e :: old))
    (hx : x ∈ rs) (hn : Named T U rs (e :: old))
    (different : ¬ (Within T rs (e :: old) b x false n ↔ Within U rs (e :: old) b x false n)) :
    5 ≤ rs.length ∧ 3 ≤ (e :: old).length ∧ 2 ≤ b := by
  have hb : 2 ≤ b := by
    apply Nat.le_of_not_gt
    intro low
    exact different ⟨hn.short_transfer nd hx (by omega),hn.symm.short_transfer nd hx (by omega)⟩
  by_cases both : TwoColors T U rs old e
  · have hc : ∀ j ≤ 0, SameCounts T U rs rs (e :: old) j := by
      intro j hj p _ hp
      have emp := List.eq_nil_of_length_eq_zero (Nat.eq_zero_of_le_zero (Nat.le_trans
        (Nat.le_of_eq hp) hj))
      rw [emp]
      rfl
    have mass := mixed_mass nd hd hs ft fu hn hc both
    obtain ⟨change,y,hy,one,same⟩ := both
    have wide := width_of_two_colors nd hd hs ft fu hn hc change hy one same
    exact ⟨by omega,by omega,hb⟩
  · obtain ⟨c,laws,names⟩ := normalize nd (List.nodup_cons.mp hd).1 hs ft fu hn both b
    apply named_miss_threshold ft fu.flipped nd hx names laws (b := b) (n := n)
    rw [flip_price]
    exact different

end ProbeFork.Rows
