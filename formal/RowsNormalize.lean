import RowsMass
import RowsNine
import RowsFirst

/-!
When the ordinary singletons have just one color, complementing one
distinguished column gives complete labeled-law equality. A global flip
changes no named isolation certificate or constrained feasibility count.
-/

namespace ProbeFork.Rows

variable {Q R : Type} [DecidableEq Q] {T U : Table Q R} {rs : List R}
  {x : R} {e : Q} {old menu : List Q} {b n : Nat} {c want : Bool}

theorem flip_agree {y : R} :
    Agree (flipped U e c) menu x y ↔ Agree U menu x y := by
  constructor
  · intro h q hq
    exact Bool.xor_left_inj.mp (h q hq)
  · intro h q hq
    simp [flipped,h q hq]

theorem flip_named (U : Table Q R) (e : Q) (c : Bool) (rs : List R) (menu : List Q) :
    Named U (flipped U e c) rs menu :=
  fun _ _ _ _ =>
    ⟨fun hi _ hy ha => hi _ hy (flip_agree.mp ha),
      fun hi _ hy ha => hi _ hy (flip_agree.mpr ha)⟩

theorem flip_price :
    Within (flipped U e c) rs menu b x want n ↔ Within U rs menu b x want n := by
  unfold Within
  rw [(values_flipped U e c rs menu b).1]
  simpa using feasible_map U (flipped U e c) id id (phase e c) (fun _ _ h => h)
    (fun _ _ => rfl) rs menu b x want (bellman U rs menu b - n)

theorem normalize (nd : rs.Nodup) (fresh : e ∉ old)
    (hs : Shared T U old) (ft : Full T rs (e :: old)) (fu : Full U rs (e :: old))
    (hn : Named T U rs (e :: old)) (no : ¬ TwoColors T U rs old e) (b : Nat) :
    ∃ c, EqualCounts T (flipped U e c) rs rs (e :: old) b ∧
      Named T (flipped U e c) rs (e :: old) := by
  have mono : ∃ c, ∀ x ∈ rs, Isolates T rs old x → T e x = flipped U e c e x := by
    by_cases change : ∃ x, Changed T U rs old e x
    · refine ⟨true,?_⟩
      intro x hx hi
      have ne : T e x ≠ U e x := fun eq => no ⟨change,x,hx,hi,eq⟩
      simp [flipped,phase]
      revert ne
      cases T e x <;> cases U e x <;> decide
    · refine ⟨false,?_⟩
      intro x hx hi
      have eq : T e x = U e x := Classical.byContradiction fun ne => change ⟨x,hx,hi,ne⟩
      simp [flipped,phase,eq]
  obtain ⟨c,all⟩ := mono
  have shared : Shared T (flipped U e c) old := by
    intro q hq
    have ne : q ≠ e := fun he => fresh (he ▸ hq)
    funext x
    simp [flipped,phase,ne,hs q hq]
  have f : Full (flipped U e c) rs (e :: old) := fu.flipped
  have same : Aligns T (flipped U e c) rs (e :: old) :=
    fun x hx => transfer shared f hx (all x hx)
  have back : Aligns (flipped U e c) T rs (e :: old) :=
    fun x hx => transfer (SharedSymm shared) ft hx fun hi =>
      (all x hx (isolate_shared (SharedSymm shared) hi)).symm
  refine ⟨c,?_,?_⟩
  · exact fun _ _ _ hp _ => Nat.le_antisymm (same.length ft nd hp) (back.length f nd hp)
  · intro qs sub z hz
    exact (hn qs sub z hz).trans (flip_named U e c rs _ qs sub z hz)

/-- In the single-replacement problem, order two is sufficient at every
budget for the nine-row, five-test, three-purchase obstruction. -/
theorem pairwise_inclusion_threshold (nd : rs.Nodup) (hd : (e :: old).Nodup)
    (hs : Shared T U old) (ft : Full T rs (e :: old)) (fu : Full U rs (e :: old))
    (hx : x ∈ rs) (hn : Named T U rs (e :: old))
    (hc : ∀ j ≤ 2, SameCounts T U rs rs (e :: old) j)
    (different : ¬ (Within T rs (e :: old) b x true n ↔ Within U rs (e :: old) b x true n)) :
    9 ≤ rs.length ∧ 5 ≤ (e :: old).length ∧ 3 ≤ b := by
  by_cases short : b ≤ 2
  · exact named_inclusion_threshold ft fu nd hd hx hn
      (fun j hj => hc j (Nat.le_trans hj short)) different
  by_cases both : TwoColors T U rs old e
  · have mass := mixed_mass nd hd hs ft fu hn hc both
    obtain ⟨change,y,hy,one,same⟩ := both
    have wide := width_of_two_colors nd hd hs ft fu hn hc change hy one same
    exact ⟨mass,by omega,by omega⟩
  · obtain ⟨c,laws,names⟩ := normalize nd (List.nodup_cons.mp hd).1 hs ft fu hn both b
    apply named_inclusion_threshold ft fu.flipped nd hd hx names laws (b := b) (n := n)
    rw [flip_price]
    exact different

end ProbeFork.Rows
