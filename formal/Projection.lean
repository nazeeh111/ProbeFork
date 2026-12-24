import Trade
import CostBounds

/-!
Connect an arbitrary ordered depth-k history with the indexed profile
on its k+1 probes. Flipping a prefix bit reverses the signed difference
at the final bit. The absolute change is therefore uniform on the cube.
-/

namespace ProbeFork

variable {Q R S : Type} {T : Table Q R} {U : Table Q S}
  {rows : List R} {other : List S} {menu : List Q} {k : Nat}

theorem law_mass (T : Table Q R) (rows : List R) (qs : List Q) :
    (law T rows qs).sum = rows.length := by
  rw [← leaves_batch, leaves_mass]

private theorem shuffle (a b c d : List Nat) :
    ((a ++ b) ++ (c ++ d)).Perm ((a ++ c) ++ (b ++ d)) := by
  rw [List.append_assoc a b, List.append_assoc a c, ← List.append_assoc b c,
    ← List.append_assoc c b]
  exact (List.perm_append_comm.append_right d).append_left a

theorem law_perm (T : Table Q R) (rows : List R) {p q : List Q} (h : p.Perm q) :
    (law T rows p).Perm (law T rows q) := by
  induction h generalizing rows with
  | nil => exact .refl _
  | cons x _ ih =>
    rw [law, law]
    exact (ih _).append (ih _)
  | swap x y qs =>
    simp only [law]
    rw [keep_comm T rows y x false false, keep_comm T rows y x false true,
      keep_comm T rows y x true false, keep_comm T rows y x true true]
    exact shuffle _ _ _ _
  | trans _ _ hl hr => exact (hl _).trans (hr _)

/-- Only the indexed multisets at order k+1 are required. -/
def NextProfiles (T : Table Q R) (U : Table Q S) (rows : List R) (other : List S)
    (menu : List Q) (k : Nat) : Prop :=
  ∀ qs : List Q, qs.Sublist menu → qs.length = k+1 →
    (law T rows qs).Perm (law U other qs)

theorem SameView.next {V : Table Q R} {ys : List R} (h : SameView T V rows ys menu k) :
    NextProfiles T V rows ys menu k := fun qs hq _ => (h qs hq).1

variable [DecidableEq Q]

theorem NextProfiles.at_path (h : NextProfiles T U rows other menu k)
    {p : List (Q × Bool)} (hp : allowed menu p) (hl : p.length = k+1) :
    (law T rows (p.map Prod.fst)).Perm (law U other (p.map Prod.fst)) := by
  obtain ⟨qs,hq,hs⟩ := order_word hp
  have hh := h _ hs (by rw [List.length_map, ← hq.length_eq, hl])
  exact (law_perm T rows (hq.map Prod.fst)).trans
    (hh.trans (law_perm U other (hq.map Prod.fst)).symm)

theorem allowed_weaken {small : List Q} {p : List (Q × Bool)}
    (h : small.Sublist menu) (hp : allowed small p) : allowed menu p := by
  induction p generalizing menu small with
  | nil => exact trivial
  | cons z zs ih => exact ⟨h.subset hp.1, ih (h.erase _) hp.2⟩

namespace Trade

def finalCell (T : Table Q R) (U : Table Q S) (rows : List R) (other : List S) (q : Q) : Cell :=
  ⟨(keep T rows q false).length, (keep T rows q true).length,
   (keep U other q false).length, (keep U other q true).length⟩

def cells (T : Table Q R) (U : Table Q S) (rows : List R) (other : List S)
    (q : Q) : List Q → List Cell
  | [] => [finalCell T U rows other q]
  | x :: qs =>
    cells T U (keep T rows x false) (keep U other x false) q qs ++
    cells T U (keep T rows x true) (keep U other x true) q qs

omit [DecidableEq Q] in
theorem cells_spec (T : Table Q R) (U : Table Q S) (rows : List R) (other : List S)
    (q : Q) (qs : List Q) :
    let xs := cells T U rows other q qs
    xs.length = 2^qs.length ∧ xs.flatMap left = law T rows (qs ++ [q]) ∧
    xs.flatMap right = law U other (qs ++ [q]) := by
  induction qs generalizing rows other with
  | nil => exact ⟨rfl,rfl,rfl⟩
  | cons x qs ih =>
    obtain ⟨l₀,h₀,h₀'⟩ := ih (keep T rows x false) (keep U other x false)
    obtain ⟨l₁,h₁,h₁'⟩ := ih (keep T rows x true) (keep U other x true)
    simp only [cells, List.length_append, List.length_cons, l₀, l₁, Nat.pow_succ,
      Nat.mul_two, List.flatMap_append, h₀, h₀', h₁, h₁', List.cons_append, law,
      and_self]

omit [DecidableEq Q] in
theorem cell_mem (T : Table Q R) (U : Table Q S) (rows : List R) (other : List S)
    (q : Q) (p : List (Q × Bool)) :
    finalCell T U (alive T rows p) (alive U other p) q ∈
      cells T U rows other q (p.map Prod.fst) := by
  induction p generalizing rows other with
  | nil => exact List.mem_cons_self
  | cons z zs ih =>
    rw [List.map_cons, cells]
    rcases z with ⟨x, _ | _⟩
    · exact List.mem_append.mpr (.inl (ih _ _))
    · exact List.mem_append.mpr (.inr (ih _ _))

private def zeros (qs : List Q) := qs.map fun q => (q,false)

private theorem allowed_zeros {p : List (Q × Bool)} (h : allowed menu p) :
    allowed menu (zeros (p.map Prod.fst)) := by
  induction p generalizing menu with
  | nil => exact trivial
  | cons z zs ih => exact ⟨h.1, ih h.2⟩

omit [DecidableEq Q] in
private theorem alive_keep (T : Table Q R) (rows : List R) (x : Q) (i : Bool)
    (p : List (Q × Bool)) :
    alive T (keep T rows x i) p = keep T (alive T rows p) x i := by
  induction p generalizing rows with
  | nil => rfl
  | cons z zs ih =>
    rw [alive, alive, keep_comm T rows x z.1 i z.2, ih]

omit [DecidableEq Q] in
private theorem total_after (T : Table Q R) (rows : List R) (x : Q) (p : List (Q × Bool)) :
    (alive T rows p).length =
      (alive T (keep T rows x false) p).length + (alive T (keep T rows x true) p).length := by
  rw [alive_keep, alive_keep, ← length_split]

/-- One may use the all-zero word to measure the absolute change anywhere
    in a projection. Dropping the first coordinate gives agreement of the
    sums across that coordinate, hence equality of the two magnitudes. -/
private theorem uniform_change (q : Q) (qs : List Q)
    (hc : SameCounts T U rows other menu qs.length)
    (hp : allowed menu (zeros (qs ++ [q]))) :
    ∀ y ∈ cells T U rows other q qs, Change y
      (distance (alive T rows (zeros (qs ++ [q]))).length
        (alive U other (zeros (qs ++ [q]))).length) := by
  induction qs generalizing rows other menu with
  | nil =>
    intro y hy
    have he : rows.length = other.length := hc [] trivial rfl
    rw [length_split T rows q, length_split U other q] at he
    have hy' : y = finalCell T U rows other q := List.mem_singleton.mp hy
    subst y
    exact ⟨he,rfl⟩
  | cons x qs ih =>
    let p := zeros (qs ++ [q])
    have hx : x ∈ menu := hp.1
    have hh : allowed (menu.erase x) p := hp.2
    have he := hc p (allowed_weaken List.erase_sublist hh) (by simp [p, zeros])
    rw [total_after T rows x p, total_after U other x p] at he
    have hd : distance (alive T (keep T rows x false) p).length
        (alive U (keep U other x false) p).length =
        distance (alive T (keep T rows x true) p).length
          (alive U (keep U other x true) p).length := by
      unfold distance
      omega
    intro y hy
    change Change y (distance (alive T (keep T rows x false) p).length
      (alive U (keep U other x false) p).length)
    rw [cells] at hy
    rcases List.mem_append.mp hy with hl | hr
    · exact ih (hc.after hx false) hh y hl
    · rw [hd]
      exact ih (hc.after hx true) hh y hr

theorem stable_split (hk : 2 ≤ k) (hc : SameCounts T U rows other menu k)
    (hp : NextProfiles T U rows other menu k)
    (few : ¬ (rows.length % 2 = 0 ∧ 2^k + 6 ≤ rows.length))
    {p : List (Q × Bool)} {q : Q} (hl : p.length = k)
    (ha : allowed menu (p ++ [(q,false)])) (hm : 4 ≤ (alive T rows p).length) :
    (left (finalCell T U (alive T rows p) (alive U other p) q)).Perm
      (right (finalCell T U (alive T rows p) (alive U other p) q)) := by
  have hh := hp.at_path ha (by simp [hl])
  have hz := allowed_zeros ha
  simp only [List.map_append, List.map_cons, List.map_nil] at hh hz
  have hs : (p.map Prod.fst).length = k := by rw [List.length_map, hl]
  have hf := uniform_change q (p.map Prod.fst) (hs.symm ▸ hc) hz
  obtain ⟨hn,hlaw,hrlaw⟩ := cells_spec T U rows other q (p.map Prod.fst)
  refine stable hk (hn.trans (congrArg (2 ^ ·) hs)) hf ?_ (cell_mem T U rows other q p) ?_ ?_
  · rw [hlaw,hrlaw]
    exact hh
  · simpa [finalCell, left, length_split T (alive T rows p) q] using hm
  · rw [hlaw,law_mass]
    exact few

end Trade
end ProbeFork
