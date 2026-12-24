import RowsGeometry
import RowsCounts

/-!
A discrepancy requires both colors of ordinary singleton and therefore
a pair at distance at least three. Fixing every ordinary bit where a
closest such pair agrees exposes a labeled count discrepancy after the
distinguished query. No assumption on higher-order profiles is needed.
-/

namespace ProbeFork.Rows

variable {Q R : Type} {T U : Table Q R} {rs : List R} {old qs : List Q}
  {x y : R} {e : Q} {b k : Nat}

/-- Within a doubleton we can always choose an ordinary twin that matches
the distinguished test. Within a singleton we require the same label. -/
theorem transfer (hs : Shared T U old) (f : Full U rs (e :: old)) (hx : x ∈ rs)
    (one : Isolates T rs old x → T e x = U e x) :
    ∃ y ∈ rs, Corresponds T U (e :: old) x y := by
  by_cases he : T e x = U e x
  · refine ⟨x,hx,?_⟩
    intro q hq
    rcases List.mem_cons.mp hq with rfl | hm
    · exact he
    · rw [hs q hm]
  rcases isolates_or_doubled T rs old x with ho | ⟨y,hy,hne,ha⟩
  · exact False.elim (he (one ho))
  refine ⟨y,hy,?_⟩
  intro q hq
  rcases List.mem_cons.mp hq with rfl | hm
  · have hu := f.split hx hy hne (ha.other hs)
    revert he hu
    cases T q x <;> cases U q x <;> cases U q y <;> decide
  · rw [← hs q hm]
    exact ha q hm

theorem isolate_shared (hs : Shared T U old) (hi : Isolates T rs old x) :
    Isolates U rs old x :=
  fun y hy ha => hi y hy (ha.other (SharedSymm hs))

variable [DecidableEq Q]

theorem values_single_color (nd : rs.Nodup) (fresh : e ∉ old)
    (hs : Shared T U old) (ft : Full T rs (e :: old)) (fu : Full U rs (e :: old))
    (c : Bool) (mono : ∀ x ∈ rs, Isolates T rs old x → color T U e x = c)
    (b : Nat) : SameValues T U rs (e :: old) b := by
  have shared : Shared T (flipped U e c) old := by
    intro q hq
    have hne : q ≠ e := fun he => fresh (he ▸ hq)
    funext x
    simp [flipped,phase,hne,hs q hq]
  have eq (x : R) (hx : x ∈ rs) (one : Isolates T rs old x) :
      T e x = flipped U e c e x := by
    rw [← mono x hx one]
    simp [flipped,phase,color]
    cases T e x <;> cases U e x <;> rfl
  have f' : Full (flipped U e c) rs (e :: old) := fu.flipped
  refine SameValues.trans (values_by_alignment nd ft f' ?_ ?_ b)
    (values_flipped U e c rs (e :: old) b)
  · exact fun x hx => transfer shared f' hx (eq x hx)
  · exact fun x hx => transfer (SharedSymm shared) ft hx fun hi =>
      (eq x hx (isolate_shared (SharedSymm shared) hi)).symm

def readings (T : Table Q R) (qs : List Q) (x : R) : List (Q × Bool) :=
  qs.map (fun q => (q,T q x))

theorem allowed_readings (T : Table Q R) (x : R)
    (nd : qs.Nodup) (h : qs ⊆ old) : allowed old (readings T qs x) := by
  induction qs generalizing old with
  | nil => trivial
  | cons q qs ih =>
    obtain ⟨hq,ht⟩ := List.nodup_cons.mp nd
    refine ⟨h List.mem_cons_self,ih ht ?_⟩
    intro u hu
    exact (List.mem_erase_of_ne (fun eq : u = q => hq (eq ▸ hu))).mpr
      (h (List.mem_cons_of_mem _ hu))

omit [DecidableEq Q] in
theorem survives_readings :
    y ∈ alive U rs (readings T qs x) ↔ y ∈ rs ∧ Corresponds T U qs x y := by
  constructor
  · intro h
    obtain ⟨hy,ha⟩ := survives.mp h
    exact ⟨hy,fun q hq => (ha (q,T q x) (List.mem_map.mpr ⟨q,hq,rfl⟩)).symm⟩
  · rintro ⟨hy,ha⟩
    refine survives.mpr ⟨hy,?_⟩
    intro w hw
    obtain ⟨q,hq,rfl⟩ := List.mem_map.mp hw
    exact (ha q hq).symm

omit [DecidableEq Q] in
/-- One changed singleton and no other changed singleton in a cell entail
a strict inequality of the corresponding labeled counts. -/
theorem exposed (nd : rs.Nodup) (sub : qs.Sublist old)
    (hs : Shared T U old) (ft : Full T rs (e :: old)) (fu : Full U rs (e :: old))
    (hx : x ∈ rs) (single : Isolates T rs old x) (changed : T e x ≠ U e x)
    (unique : ∀ z ∈ rs, Isolates T rs old z → T e z ≠ U e z → Agree T qs x z → z = x) :
    (alive U rs (readings T (e :: qs) x)).length <
      (alive T rs (readings T (e :: qs) x)).length := by
  classical
  let p := readings T (e :: qs) x
  let left := alive T rs p
  let right := alive U rs p
  have here : x ∈ left := survives_readings.mpr ⟨hx,fun _ _ => rfl⟩
  have inj : right.length ≤ (left.erase x).length := by
    refine matching_length (M := Corresponds U T (e :: old))
      ((live_sub _ _ _).nodup nd) ?_ ?_
    · intro z hz
      obtain ⟨hzm,hzu⟩ := survives_readings.mp hz
      have az : Agree T qs x z := by
        intro q hq
        rw [hzu q (List.mem_cons_of_mem _ hq),hs q (sub.subset hq)]
      have same : Isolates U rs old z → U e z = T e z := by
        intro h
        apply Classical.byContradiction
        intro hne
        have hz' := unique z hzm (isolate_shared (SharedSymm hs) h) (Ne.symm hne) az
        have he := hzu e List.mem_cons_self
        rw [hz'] at he
        exact changed he
      obtain ⟨w,hw,ha⟩ := transfer (SharedSymm hs) ft hzm same
      have hw' : w ∈ left := survives_readings.mpr ⟨hw,fun q hq =>
        (hzu q hq).trans (ha q ((List.Sublist.cons_cons e sub).subset hq))⟩
      have ne : w ≠ x := by
        intro he
        subst w
        have az' : Agree T old x z := by
          intro q hq
          rw [hs q hq]
          have eq := ha q (List.mem_cons_of_mem _ hq)
          rw [hs q hq] at eq
          exact eq.symm
        have he := hzu e List.mem_cons_self
        rw [single z hzm az'] at he
        exact changed he
      exact ⟨w,(List.mem_erase_of_ne ne).mpr hw',ha⟩
    · intro u hu v hv z ha hb
      exact ha.unique fu (survives.mp hu).1 (survives.mp hv).1 hb
  have len := (List.perm_cons_erase here).length_eq
  rw [List.length_cons] at len
  change right.length < left.length
  omega

/-- Distinct colors among the old singletons force at least k+4 tests
as soon as the two tables have the same named fixed successes. -/
theorem width_of_two_colors (nd : rs.Nodup) (probes : (e :: old).Nodup)
    (hs : Shared T U old) (ft : Full T rs (e :: old)) (fu : Full U rs (e :: old))
    (hn : Named T U rs (e :: old)) (hc : ∀ j ≤ k, SameCounts T U rs rs (e :: old) j)
    (changing : ∃ x ∈ rs, Isolates T rs old x ∧ T e x ≠ U e x)
    (hy : y ∈ rs) (one : Isolates T rs old y) (same : T e y = U e y) :
    k+4 ≤ (e :: old).length := by
  have no := (List.nodup_cons.mp probes).2
  obtain ⟨x,⟨hx,si,ch⟩,best⟩ :=
    maximal (v := fun z => (common T old y z).length) old.length
      changing fun _ _ => (common_sub _ _ _ _).length_le
  have color' : color T U e y ≠ color T U e x := by
    unfold color
    rw [same]
    revert ch
    cases T e x <;> cases U e x <;> cases U e y <;> decide
  have gap := two_gap (hn.mixed no hs ft fu) no hs ft fu hy hx one si color'
  have sub := common_sub T old y x
  have unique : ∀ z ∈ rs, Isolates T rs old z → T e z ≠ U e z →
      Agree T (common T old y x) x z → z = x := by
    intro z hz sz cz haz
    have hz' := (agree_common T old y x).trans haz
    have le := best z ⟨hz,sz,cz⟩
    apply si z hz
    exact Classical.byContradiction fun he => Nat.not_lt_of_ge le (interval_length no hz' he)
  have lt := exposed nd sub hs ft fu hx si ch unique
  have allowed' := allowed_readings T x ((List.Sublist.cons_cons e sub).nodup probes)
    (List.Sublist.cons_cons e sub).subset
  have order : k < (common T old y x).length + 1 := by
    apply Nat.lt_of_not_ge
    intro le
    have eq := hc _ le _ allowed' (by simp [readings])
    exact Nat.ne_of_lt lt eq.symm
  rw [List.length_cons]
  omega

theorem named_threshold (nd : rs.Nodup) (probes : (e :: old).Nodup)
    (hs : Shared T U old) (ft : Full T rs (e :: old)) (fu : Full U rs (e :: old))
    (hn : Named T U rs (e :: old)) (hc : ∀ j ≤ k, SameCounts T U rs rs (e :: old) j)
    (gap : ¬ SameValues T U rs (e :: old) b) :
    k + 4 ≤ (e :: old).length ∧ k + 1 ≤ b := by
  have changing : ∃ x ∈ rs, Isolates T rs old x ∧ T e x ≠ U e x := by
    apply Classical.byContradiction
    intro n
    apply gap
    apply values_single_color nd (List.nodup_cons.mp probes).1 hs ft fu false
    intro x hx one
    have he : T e x = U e x := Classical.byContradiction fun ne => n ⟨x,hx,one,ne⟩
    simp [color,he]
  have fixed : ∃ y ∈ rs, Isolates T rs old y ∧ T e y = U e y := by
    apply Classical.byContradiction
    intro n
    apply gap
    apply values_single_color nd (List.nodup_cons.mp probes).1 hs ft fu true
    intro y hy one
    have he : T e y ≠ U e y := fun eq => n ⟨y,hy,one,eq⟩
    unfold color
    revert he
    cases T e y <;> cases U e y <;> decide
  obtain ⟨y,hy,one,same⟩ := fixed
  refine ⟨width_of_two_colors nd probes hs ft fu hn hc changing hy one same,?_⟩
  apply Nat.lt_of_not_ge
  exact fun le => gap (values_by_counts fun j hj => hc j (Nat.le_trans hj le))

end ProbeFork.Rows
