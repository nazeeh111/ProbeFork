import Restriction

/-!
Combined count limits before the first paid choice. The observation
matching proof in Restriction is independent of this numerical improvement
from 8 to 7. Here the limit can be any integer at least 2. The seed
has three purchases and an arbitrary number of ordinary tests.
-/

namespace ProbeFork.Rows.Opening

variable {Q P R S : Type} [DecidableEq Q] [DecidableEq P]
  {T U : Table Q R} {V W : Table P S} {rs us : List R}
  {menu old base : List Q} {e : Q} {d c : Nat}

def Limit (T U : Table Q R) (rs us : List R) (menu base : List Q) (c : Nat) : Nat → Prop
  | 0 => ∀ q ∈ menu, forced T rs menu 2 q + forced U us menu 2 q ≤ c
  | d+1 =>
    (∀ q ∈ menu, q ∈ base →
      forced T rs menu (d+3) q + forced U us menu (d+3) q ≤ 2^(d+1)*c) ∧
    ∀ q ∈ menu, q ∉ base → ∀ i,
      Limit T U (keep T rs q i) (keep U us q i) (menu.erase q) base c d

theorem Limit.at_question (h : Limit T U rs us menu base c d) {q : Q}
    (hq : q ∈ menu) (hp : q ∈ base ∨ d = 0) :
    forced T rs menu (d+2) q + forced U us menu (d+2) q ≤ 2^d*c := by
  cases d with
  | zero => simpa using (show ∀ q ∈ menu, forced T rs menu 2 q + forced U us menu 2 q ≤ c
      from h) q hq
  | succ d => rw [Limit] at h; exact h.1 _ hq (hp.resolve_right (Nat.succ_ne_zero _))

private theorem mapped (T : Table Q R) (V : Table P S) (f : Q → P) (g : R → S)
    (flip : Q → Bool) (hf : Function.Injective f)
    (h : ∀ q r, V (f q) (g r) = (T q r ^^ flip q)) (rs : List R)
    (menu : List Q) (b : Nat) (q : Q) :
    forced V (rs.map g) (menu.map f) b (f q) = forced T rs menu b q := by
  rw [forced,forced,keep_map T V f g flip h,keep_map T V f g flip h,map_erase f hf,
    bellman_map T V f g flip hf h,bellman_map T V f g flip hf h]
  cases flip q <;> simp [Nat.add_comm]

theorem Limit.rename (h : Limit T U rs us menu base c d)
    (f : Q → P) (g g' : R → S) (flip : Q → Bool) (hf : Function.Injective f)
    (ht : ∀ q r, V (f q) (g r) = (T q r ^^ flip q))
    (hu : ∀ q r, W (f q) (g' r) = (U q r ^^ flip q)) :
    Limit V W (rs.map g) (us.map g') (menu.map f) (base.map f) c d := by
  induction d generalizing rs us menu with
  | zero =>
    rw [Limit] at h ⊢
    intro q hq
    obtain ⟨q,member,rfl⟩ := List.mem_map.mp hq
    rw [mapped T V f g flip hf ht,mapped U W f g' flip hf hu]
    exact h q member
  | succ d ih =>
    rw [Limit] at h ⊢
    constructor
    · intro q hq hb
      obtain ⟨q,member,rfl⟩ := List.mem_map.mp hq
      obtain ⟨r,hr,eq⟩ := List.mem_map.mp hb
      rw [mapped T V f g flip hf ht,mapped U W f g' flip hf hu]
      exact h.1 q member (hf eq ▸ hr)
    · intro q hq hn i
      obtain ⟨q,member,rfl⟩ := List.mem_map.mp hq
      rw [keep_map T V f g flip ht,keep_map U W f g' flip hu,map_erase f hf]
      exact ih (h.2 q member (fun hm => hn (List.mem_map.mpr ⟨q,hm,rfl⟩)) _)

theorem Limit.sectionLimit (h : Limit T U rs rs (e :: old) base c d)
    (fresh : e ∉ old) (sub : base.Sublist old) (m i : Bool) :
    Limit (lift T e) (lift U e)
      (keep (lift T e) (expand rs) (share e m) i)
      (keep (lift U e) (expand rs) (share e m) i)
      (dropQuery (some e :: more old) (share e m)) (base.map some) c d := by
  have ne : e ∉ base := fun hm => fresh (sub.subset hm)
  rw [keep_share,keep_share,relabel_menu old e fresh,← relabel_old base e ne m]
  exact h.rename (relabel e m) _ _ (phase e i) (relabel_injective _ _)
    (section_read T e m i) (section_read U e m i)

theorem Limit.extend (h : Limit T U rs rs (e :: old) base c d)
    (fresh : e ∉ old) (sub : base.Sublist old) (size : old.length = base.length+d)
    (common : Shared T U old) :
    Limit (lift T e) (lift U e) (expand rs) (expand rs)
      (some e :: more old) (base.map some) c (d+1) := by
  induction d using Nat.strongRecOn generalizing rs old with
  | ind d ih =>
    rw [Limit]
    constructor
    · intro q _ hq
      obtain ⟨q,member,rfl⟩ := List.mem_map.mp hq
      have hr := sub.subset member
      have ne : q ≠ e := fun eq => fresh (eq ▸ hr)
      have bound := h.at_question (List.mem_cons_of_mem e hr) (.inl member)
      rw [forced_old T rs old fresh ne (d+2),forced_old U rs old fresh ne (d+2),
        Nat.pow_succ,Nat.mul_comm (2^d) 2,Nat.mul_assoc]
      omega
    · intro q hq hn i
      simp only [more,List.mem_cons,List.mem_map] at hq
      rcases hq with rfl | rfl | ⟨r,hr,rfl⟩
      · exact h.sectionLimit fresh sub true i
      · exact h.sectionLimit fresh sub false i
      have notBase : r ∉ base := fun hm => hn (List.mem_map.mpr ⟨r,hm,rfl⟩)
      cases d with
      | zero => exact False.elim (notBase (sub.eq_of_length size.symm ▸ hr))
      | succ d =>
        have ne : r ≠ e := fun eq => fresh (eq ▸ hr)
        have same : keep U rs r i = keep T rs r i := by simp only [keep,common r hr]
        have drop := drop_old old ne
        unfold dropQuery at drop
        rw [keep_old T rs ne,keep_old U rs ne,same,drop]
        rw [Limit] at h
        have child := h.2 r (List.mem_cons_of_mem _ hr) notBase i
        rw [List.erase_cons_tail (by simpa using Ne.symm ne),same] at child
        have sub' := sub.erase r
        rw [List.erase_of_not_mem notBase] at sub'
        have len := (List.perm_cons_erase hr).length_eq
        rw [List.length_cons] at len
        exact ih d (Nat.lt_succ_self d) child (fun m => fresh (List.mem_of_mem_erase m))
          sub' (by omega) (fun q hq => common q (List.mem_of_mem_erase hq))

theorem Limit.bound (h : Limit T U rs us menu base c d) (hc : 2 ≤ c)
    {t u : Tree Q} (ht : Fits menu (d+3) t) (hu : Fits menu (d+3) u)
    (same : CommonUntilPaid base d t u) :
    score T rs t + score U us u ≤ 2^d*c := by
  induction same generalizing rs us menu with
  | @stop d =>
    have le : 1*c ≤ 2^d*c := Nat.mul_le_mul_right c (Nat.two_pow_pos d)
    rw [Nat.one_mul] at le
    rw [score,score,singleton,singleton]
    split <;> split <;> omega
  | @paid d q l r l' r' hp =>
    have hq : q ∈ menu := by cases ht;assumption
    exact Nat.le_trans (Nat.add_le_add ((forced_exact T rs (d+2) hq).1 _ _ ht)
      ((forced_exact U us (d+2) hq).1 _ _ hu)) (h.at_question hq hp)
  | @free d q l r l' r' hn _ _ il ir =>
    cases ht with
    | ask hq hl hr =>
      cases hu with
      | ask _ hl' hr' =>
        rw [Limit] at h
        have a := il (h.2 q hq hn false) hl hl'
        have b := ir (h.2 q hq hn true) hr hr'
        rw [score,score,Nat.pow_succ,Nat.mul_comm (2^d) 2,Nat.mul_assoc]
        omega

end ProbeFork.Rows.Opening
