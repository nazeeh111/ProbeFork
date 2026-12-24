import RowsLocal
import RowsGeometry

/-!
Compare three runs of the same transcript. T is the reference menu, U the
new menu and V a copy of U with the replacement bit complemented. A changed
row agrees with V everywhere and an unchanged one agrees with U everywhere.
-/

namespace ProbeFork.Deadline

open Rows

variable {Q R : Type} {T U V : Table Q R} {rs xs ys zs : List R}
  {old menu : List Q} {e q : Q} {p : List (Q × Bool)} {f : R → Bool}
  {x : R} {i : Bool}

def tally (f : R → Bool) (xs : List R) (i : Bool) : Nat :=
  (xs.filter (fun x => f x == i)).length

theorem tally_pos : 0 < tally f xs i ↔ ∃ x ∈ xs, f x = i := by
  constructor
  · intro h
    obtain ⟨x,hx⟩ := List.exists_mem_of_length_pos h
    exact ⟨x,(List.mem_filter.mp hx).1,beq_iff_eq.mp (List.mem_filter.mp hx).2⟩
  · rintro ⟨x,hx,hi⟩
    exact List.length_pos_of_mem (List.mem_filter.mpr ⟨hx,beq_iff_eq.mpr hi⟩)

theorem tally_total (f : R → Bool) (xs : List R) :
    xs.length = tally f xs false + tally f xs true :=
  length_split (fun (_ : Unit) => f) xs ()

theorem tally_split (T : Table Q R) (q : Q) (f : R → Bool) (xs : List R) (i : Bool) :
    tally f xs i = tally f (keep T xs q false) i + tally f (keep T xs q true) i := by
  simpa only [tally, keep, List.filter_filter, Bool.and_comm]
    using length_split T (xs.filter (fun x => f x == i)) q

/-- The three survivor lists at a common labeled transcript. -/
structure Cell (f : R → Bool) (xs ys zs : List R) : Prop where
  fixed : tally f xs false = tally f ys false
  mixed : 0 < tally f xs false → (0 < tally f xs true ↔ 0 < tally f ys true)
  direct : xs.length = 1 → 0 < tally f xs false → ys.length = 1
  reversed : xs.length = 1 → 0 < tally f xs true → zs.length = 1

theorem Cell.pays (h : Cell f xs ys zs) :
    singleton xs ≤ singleton ys + singleton zs ∧
    singleton xs ≤ singleton zs + tally f xs false := by
  by_cases he : xs.length = 1
  · have := tally_total f xs
    by_cases hi : 0 < tally f xs false
    · have hd := h.direct he hi
      rw [singleton, singleton, ite_eq_left he, ite_eq_left hd]
      omega
    · have hr := h.reversed he (by omega)
      have win : singleton zs = 1 := by simp [singleton,hr]
      rw [win, singleton, ite_eq_left he]
      omega
  · rw [singleton, ite_eq_right he]
    omega

private theorem fixed_reads (hs : Shared T U old) (h : color T U e x = false) :
    Corresponds T U (e :: old) x x := by
  intro q hq
  rcases List.mem_cons.mp hq with rfl | ho
  · unfold color at h
    revert h
    cases T q x <;> cases U q x <;> decide
  · exact congrFun (hs q ho) x

private theorem third_bit {a b c : Bool} (h : a ≠ b) (k : a ≠ c) : b = c := by
  revert h k
  cases a <;> cases b <;> cases c <;> decide

variable [DecidableEq Q]

def Linked (T U V : Table Q R) (f : R → Bool)
    (xs ys zs : List R) (menu : List Q) : Prop :=
  ∀ path, allowed menu path →
    Cell f (alive T xs path) (alive U ys path) (alive V zs path)

theorem Linked.here (h : Linked T U V f xs ys zs menu) : Cell f xs ys zs :=
  h [] trivial

theorem Linked.after (h : Linked T U V f xs ys zs menu) (hq : q ∈ menu) (i : Bool) :
    Linked T U V f (keep T xs q i) (keep U ys q i) (keep V zs q i) (menu.erase q) :=
  fun path hp => h ((q,i) :: path) ⟨hq,hp⟩

private theorem changed_reads (hs : Shared T U old) (h : color T U e x = true) :
    Corresponds T (flipped U e true) (e :: old) x x := by
  intro q hq
  by_cases he : q = e
  · subst q
    simp only [flipped, phase, ite_true]
    unfold color at h
    revert h
    cases T e x <;> cases U e x <;> decide
  · have ho := (List.mem_cons.mp hq).resolve_left he
    simp [flipped, phase, he, hs q ho]

private theorem fixed_count (nd : rs.Nodup) (hs : Shared T U old)
    (hp : allowed (e :: old) p) :
    tally (color T U e) (alive T rs p) false ≤ tally (color T U e) (alive U rs p) false := by
  apply (List.filter_sublist.nodup ((live_sub _ _ _).nodup nd)).length_le_of_subset
  intro x hx
  obtain ⟨ha,hf⟩ := List.mem_filter.mp hx
  have same := fixed_reads hs (beq_iff_eq.mp hf)
  exact List.mem_filter.mpr ⟨same.survives (survives.mp ha).1 (path_in_menu hp) ha,hf⟩

/-- If U loses a changed row from a mixed transcript, at least one changed
row remains there. The doubleton supplied by the mixed-cell criterion has
both answers to the replacement, regardless of whether it has been read. -/
private theorem mixed_survival (hs : Shared T U old)
    (ft : Full T rs (e :: old)) (fu : Full U rs (e :: old))
    (mix : MixedCriterion T U rs old e) (hp : allowed (e :: old) p)
    (fixed : 0 < tally (color T U e) (alive T rs p) false)
    (moved : 0 < tally (color T U e) (alive T rs p) true) :
    0 < tally (color T U e) (alive U rs p) true := by
  obtain ⟨x,hx,cx⟩ := tally_pos.mp moved
  obtain ⟨y,hy,cy⟩ := tally_pos.mp fixed
  obtain ⟨ax,bx⟩ := survives.mp hx
  obtain ⟨ay,by'⟩ := survives.mp hy
  obtain ⟨z,hz,xz,cz,w,hw,ne,zw⟩ :=
    mix (common T old x y) (common_sub _ _ _ _) x ax y ay (agree_common _ _ _ _)
      (by rw [cx,cy]; decide)
  have pick : ∃ u ∈ rs, Agree T (common T old x y) x u ∧
      color T U e u = true ∧ U e u = T e x := by
    by_cases eq : U e z = T e x
    · exact ⟨z,hz,xz,cz.trans cx,eq⟩
    · have cw := equal_color hs ft fu hz hw zw
      have diff := fu.split hz hw ne (zw.other hs)
      exact ⟨w,hw,xz.trans (zw.mono (common_sub _ _ _ _).subset),
        cw.symm.trans (cz.trans cx),third_bit diff eq⟩
  obtain ⟨u,hu,xu,cu,read⟩ := pick
  refine tally_pos.mpr ⟨u,survives.mpr ⟨hu,?_⟩,cu⟩
  intro a ha
  by_cases he : a.1 = e
  · rw [he, read, ← he]
    exact bx a ha
  · have ho := (List.mem_cons.mp (path_in_menu hp a ha)).resolve_left he
    have incl := mem_common.mpr ⟨ho, (bx a ha).trans (by' a ha).symm⟩
    rw [← hs _ ho, ← xu _ incl]
    exact bx a ha

omit [DecidableEq Q] in
private theorem unique_path (nd : rs.Nodup) (hx : x ∈ alive T rs p) :
    (alive T rs p).length = 1 ↔ Isolates T rs (p.map Prod.fst) x := by
  constructor
  · intro one y hy ha
    have hold : y ∈ alive T rs p := by
      refine survives.mpr ⟨hy,?_⟩
      intro a hm
      rw [← ha a.1 (List.mem_map.mpr ⟨a,hm,rfl⟩)]
      exact (survives.mp hx).2 a hm
    rw [singleton_eq hx one] at hold
    exact List.mem_singleton.mp hold
  · intro iso
    have sub : alive T rs p ⊆ [x] := by
      intro y hy
      refine List.mem_singleton.mpr (iso y (survives.mp hy).1 ?_)
      intro q hq
      obtain ⟨a,ha,rfl⟩ := List.mem_map.mp hq
      exact ((survives.mp hx).2 a ha).trans ((survives.mp hy).2 a ha).symm
    exact Nat.le_antisymm (((live_sub _ _ _).nodup nd).length_le_of_subset sub)
      (List.length_pos_of_mem hx)

private theorem singleton_transfer (nd : rs.Nodup) (hp : allowed menu p)
    (names : Named T U rs menu) (hx : x ∈ alive T rs p) (hu : x ∈ alive U rs p)
    (one : (alive T rs p).length = 1) : (alive U rs p).length = 1 := by
  obtain ⟨path,perm,sub⟩ := order_word hp
  have origin := (survives.mp hx).1
  rw [alive_perm _ _ perm] at hx hu one ⊢
  exact (unique_path nd hu).mpr ((names _ sub _ origin).mp ((unique_path nd hx).mp one))

private theorem named_flip (hn : Named T U rs menu) (e : Q) :
    Named T (flipped U e true) rs menu := by
  intro qs sub x hx
  rw [hn qs sub x hx]
  constructor
  · exact fun h y hy ha => h y hy (fun q hq => Bool.xor_left_inj.mp (ha q hq))
  · exact fun h y hy ha => h y hy (fun q hq => Bool.xor_left_inj.mpr (ha q hq))

/-- Establish all transcript invariants directly from the named match,
separation, and one-replacement hypotheses. -/
theorem linked_of_named (nd : rs.Nodup) (hd : old.Nodup)
    (hs : Shared T U old) (ft : Full T rs (e :: old)) (fu : Full U rs (e :: old))
    (hn : Named T U rs (e :: old)) :
    Linked T U (flipped U e true) (color T U e) rs rs rs (e :: old) := by
  intro p hp
  have mix := hn.mixed hd hs ft fu
  have flip : color U T e = color T U e := funext (color_symm U T e)
  have le := fixed_count nd (SharedSymm hs) hp
  rw [flip] at le
  have fixed := Nat.le_antisymm (fixed_count nd hs hp) le
  refine ⟨fixed,?_,?_,?_⟩
  · intro pos
    refine ⟨mixed_survival hs ft fu mix hp pos,?_⟩
    have rev := mixed_survival (SharedSymm hs) fu ft (mix.symm hs) hp
    rw [flip] at rev
    exact rev (fixed ▸ pos)
  · intro one pos
    obtain ⟨x,hx,read⟩ := tally_pos.mp pos
    exact singleton_transfer nd hp hn hx
      ((fixed_reads hs read).survives (survives.mp hx).1 (path_in_menu hp) hx) one
  · intro one pos
    obtain ⟨x,hx,read⟩ := tally_pos.mp pos
    exact singleton_transfer nd hp (named_flip hn e) hx
      ((changed_reads hs read).survives (survives.mp hx).1 (path_in_menu hp) hx) one

end ProbeFork.Deadline
