import Hierarchy

/-!
Restricted first choices. The original four probes are distinguished from
the shares. Up to d shares can be purchased before choosing an
original probe or buying the final share. This first paid action is made
in common, but its two continuations may depend on the full arm.
-/

namespace ProbeFork

variable {Q P R S : Type} {T U : Table Q R} {T' U' : Table P S}
  {xs ys : List R} {menu base : List Q} {d k : Nat}

/-! A common query renaming and bit flips preserve all the available summaries.
    The embeddings of surviving rows can differ between arms. -/

private theorem law_copy (T : Table Q R) (V : Table P S) (f : Q → P) (g : R → S)
    (flip : Q → Bool) (ht : ∀ q r, V (f q) (g r) = (T q r ^^ flip q))
    (rows : List R) (qs : List Q) :
    (law V (rows.map g) (qs.map f)).Perm (law T rows qs) := by
  induction qs generalizing rows with
  | nil => simp [law]
  | cons q qs ih =>
    rw [List.map_cons, law, law, keep_map T V f g flip ht, keep_map T V f g flip ht]
    cases flip q
    · exact (ih _).append (ih _)
    · exact ((ih _).append (ih _)).trans List.perm_append_comm

theorem SameView.copy (hv : SameView T U xs ys menu k) (f : Q → P)
    (g g' : R → S) (flip : Q → Bool)
    (ht : ∀ q r, T' (f q) (g r) = (T q r ^^ flip q))
    (hu : ∀ q r, U' (f q) (g' r) = (U q r ^^ flip q)) :
    SameView T' U' (xs.map g) (ys.map g') (menu.map f) k := by
  intro qs hs
  obtain ⟨us, hh, rfl⟩ := List.sublist_map_iff.mp hs
  obtain ⟨hp, he⟩ := hv us hh
  refine ⟨(law_copy _ _ _ _ _ ht xs us).trans
    (hp.trans (law_copy _ _ _ _ _ hu ys us).symm), ?_⟩
  intro hl
  rw [List.length_map] at hl
  have ha := he hl
  clear hv hh hp he hl hs
  induction us generalizing xs ys with
  | nil => simpa [law] using ha
  | cons q us ih =>
    rw [law, law] at ha
    obtain ⟨h0,h1⟩ := List.append_inj ha (by rw [law_length, law_length])
    rw [List.map_cons, law, law, keep_map T T' f g flip ht, keep_map T T' f g flip ht,
      keep_map U U' f g' flip hu, keep_map U U' f g' flip hu]
    cases flip q
    · exact congr (congrArg List.append (ih h0)) (ih h1)
    · exact congr (congrArg List.append (ih h1)) (ih h0)

variable [DecidableEq Q] [DecidableEq P]

private theorem forced_copy (T : Table Q R) (V : Table P S) (f : Q → P) (g : R → S)
    (flip : Q → Bool) (hf : Function.Injective f)
    (ht : ∀ q r, V (f q) (g r) = (T q r ^^ flip q))
    (rows : List R) (qs : List Q) (b : Nat) (q : Q) :
    forced V (rows.map g) (qs.map f) b (f q) = forced T rows qs b q := by
  rw [forced, forced, keep_map T V f g flip ht, keep_map T V f g flip ht,
    map_erase f hf, bellman_map T V f g flip hf ht, bellman_map T V f g flip hf ht]
  cases flip q <;> simp [Nat.add_comm]

/-- A recursive certificate at every share-only history. The available summaries
    match through order d+2. Each ordinary first choice has a joint upper bound,
    and buying another free share preserves the certificate at both outcomes.
    With no free shares left, every probe is a paid first choice. -/
def BeforePaid (T U : Table Q R) (xs ys : List R) (menu base : List Q) : Nat → Prop
  | 0 => SameView T U xs ys menu 2 ∧
    ∀ q ∈ menu, forced T xs menu 2 q + forced U ys menu 2 q ≤ 8
  | n+1 => SameView T U xs ys menu (n+3) ∧
    (∀ q ∈ menu, q ∈ base →
      forced T xs menu (n+3) q + forced U ys menu (n+3) q ≤ 2^(n+1)*8) ∧
    ∀ q ∈ menu, q ∉ base → ∀ i,
      BeforePaid T U (keep T xs q i) (keep U ys q i) (menu.erase q) base n

theorem BeforePaid.view (h : BeforePaid T U xs ys menu base d) :
    SameView T U xs ys menu (d+2) := by
  cases d <;> rw [BeforePaid] at h <;> exact h.1

theorem BeforePaid.bound (h : BeforePaid T U xs ys menu base d)
    {q : Q} (hq : q ∈ menu) (hp : q ∈ base ∨ d = 0) :
    forced T xs menu (d+2) q + forced U ys menu (d+2) q ≤ 2^d*8 := by
  cases d with
  | zero => rw [BeforePaid] at h; exact h.2 q hq
  | succ d =>
    rw [BeforePaid] at h
    exact h.2.1 q hq (hp.resolve_right (Nat.succ_ne_zero _))

theorem BeforePaid.copy (h : BeforePaid T U xs ys menu base d)
    (f : Q → P) (g g' : R → S) (flip : Q → Bool) (hf : Function.Injective f)
    (ht : ∀ q r, T' (f q) (g r) = (T q r ^^ flip q))
    (hu : ∀ q r, U' (f q) (g' r) = (U q r ^^ flip q)) :
    BeforePaid T' U' (xs.map g) (ys.map g') (menu.map f) (base.map f) d := by
  induction d generalizing xs ys menu with
  | zero =>
    rw [BeforePaid] at h ⊢
    refine ⟨h.1.copy f g g' flip ht hu, ?_⟩
    intro q hq
    obtain ⟨q,hmem,rfl⟩ := List.mem_map.mp hq
    rw [forced_copy T T' f g flip hf ht, forced_copy U U' f g' flip hf hu]
    exact h.2 q hmem
  | succ d ih =>
    rw [BeforePaid] at h ⊢
    refine ⟨h.1.copy f g g' flip ht hu, ?_, ?_⟩
    · intro q hq hp
      obtain ⟨q,hmem,rfl⟩ := List.mem_map.mp hq
      obtain ⟨r,hr,he⟩ := List.mem_map.mp hp
      rw [forced_copy T T' f g flip hf ht, forced_copy U U' f g' flip hf hu]
      exact h.2.1 q hmem (hf he ▸ hr)
    · intro q hq hp i
      obtain ⟨q,hmem,rfl⟩ := List.mem_map.mp hq
      have hn : q ∉ base := fun hm => hp (List.mem_map.mpr ⟨q,hm,rfl⟩)
      rw [keep_map T T' f g flip ht, keep_map U U' f g' flip hu, map_erase f hf]
      exact ih (h.2.2 q hmem hn _)

variable {old : List Q} {s : Q}

/-- Conditioning on either of the last two new probes recovers the previous
    experiment up to relabeling, with a known bit flip in the special column. -/
private theorem BeforePaid.share (h : BeforePaid T U xs xs (s :: old) base d)
    (hs : s ∉ old) (hp : base.Sublist old) (masked i : Bool) :
    BeforePaid (lift T s) (lift U s)
      (keep (lift T s) (expand xs) (ProbeFork.share s masked) i)
      (keep (lift U s) (expand xs) (ProbeFork.share s masked) i)
      (dropQuery (some s :: more old) (ProbeFork.share s masked)) (base.map some) d := by
  have hb : s ∉ base := fun hm => hs (hp.subset hm)
  rw [keep_share, keep_share, relabel_menu old s hs, ← relabel_old base s hb masked]
  exact h.copy (relabel s masked) _ _ (phase s i) (relabel_injective _ _)
    (section_read T s masked i) (section_read U s masked i)

/-- A previously introduced share can also be bought first. Conditioning on it
    commutes with the newest parity extension. This is the inductive case below. -/
theorem BeforePaid.step (h : BeforePaid T U xs xs (s :: old) base d)
    (hs : s ∉ old) (hp : base.Sublist old) (hl : old.length = base.length + d)
    (he : Shared T U old) :
    BeforePaid (lift T s) (lift U s) (expand xs) (expand xs)
      (some s :: more old) (base.map some) (d+1) := by
  induction d using Nat.strongRecOn generalizing xs old with
  | ind d ih =>
    have hv : Matched T U xs (s :: old) (d+2) := h.view
    rw [BeforePaid]
    refine ⟨hv.step he hs, ?_, ?_⟩
    · intro q _ hq
      obtain ⟨q,hmem,rfl⟩ := List.mem_map.mp hq
      have hr := hp.subset hmem
      have hn : q ≠ s := fun e => hs (e ▸ hr)
      have bound := h.bound (List.mem_cons_of_mem s hr) (.inl hmem)
      rw [forced_old T xs old hs hn (d+2), forced_old U xs old hs hn (d+2), Nat.pow_succ]
      omega
    intro q hq hn i
    simp only [more, List.mem_cons, List.mem_map] at hq
    rcases hq with rfl | rfl | ⟨r,hr,rfl⟩
    · exact h.share hs hp true i
    · exact h.share hs hp false i
    have hrn : r ∉ base := fun hm => hn (List.mem_map.mpr ⟨r,hm,rfl⟩)
    cases d with
    | zero =>
      have eq := hp.eq_of_length hl.symm
      exact False.elim (hrn (eq.symm ▸ hr))
    | succ d =>
      have hrne : r ≠ s := fun e => hs (e ▸ hr)
      have hk : keep U xs r i = keep T xs r i := by simp only [keep, he r hr]
      have hd := drop_old old hrne
      unfold dropQuery at hd
      rw [keep_old T xs hrne, keep_old U xs hrne, hk, hd]
      rw [BeforePaid] at h
      have child := h.2.2 r (List.mem_cons_of_mem _ hr) hrn i
      rw [List.erase_cons_tail (by simpa using Ne.symm hrne), hk] at child
      have hp' := hp.erase r
      rw [List.erase_of_not_mem hrn] at hp'
      have hl' := (List.perm_cons_erase hr).length_eq
      rw [List.length_cons] at hl'
      exact ih d (Nat.lt_succ_self d) child (fun m => hs (List.mem_of_mem_erase m))
        hp' (by omega) (fun q hq => he q (List.mem_of_mem_erase hq))

/-- Agreement is required up to and including the first paid action. In particular
    any continuation, even one that knows the arm, is allowed after that choice. -/
inductive CommonUntilPaid (base : List Q) : Nat → Tree Q → Tree Q → Prop where
  | stop {n} : CommonUntilPaid base n .stop .stop
  | paid {n q l r l' r'} (hp : q ∈ base ∨ n = 0) :
      CommonUntilPaid base n (.ask q l r) (.ask q l' r')
  | free {n q l r l' r'} (hq : q ∉ base)
      (hl : CommonUntilPaid base n l l') (hr : CommonUntilPaid base n r r') :
      CommonUntilPaid base (n+1) (.ask q l r) (.ask q l' r')

theorem BeforePaid.score_bound (h : BeforePaid T U xs ys menu base d)
    {t u : Tree Q} (ht : Fits menu (d+3) t) (hu : Fits menu (d+3) u)
    (hc : CommonUntilPaid base d t u) :
    score T xs t + score U ys u ≤ 2^d*8 := by
  induction hc generalizing xs ys menu with
  | @stop d =>
    have := Nat.two_pow_pos d
    rw [score, score, singleton, singleton]
    split <;> split <;> omega
  | @paid d q l r l' r' hp =>
    have hq : q ∈ menu := by cases ht; assumption
    apply Nat.le_trans _ (h.bound hq hp)
    exact Nat.add_le_add ((forced_exact T xs (d+2) hq).1 _ _ ht)
      ((forced_exact U ys (d+2) hq).1 _ _ hu)
  | @free d q l r l' r' hn _ _ ihl ihr =>
    cases ht with
    | ask hq hl hr =>
      cases hu with
      | ask _ hl' hr' =>
        rw [BeforePaid] at h
        have bl := ihl (h.2.2 q hq hn false) hl hl'
        have br := ihr (h.2.2 q hq hn true) hr hr'
        rw [score, score, Nat.pow_succ]
        omega

/-- The original ordinary probes are the only non-share probes. -/
def Pair.original (p : Pair) : (j : Nat) → List (p.stage j).Query
  | 0 => p.old
  | d+1 => (p.original d).map some

theorem Pair.original_sublist (p : Pair) (d : Nat) :
    (p.original d).Sublist (p.stage d).old := by
  induction d with
  | zero => exact List.Sublist.refl _
  | succ d ih => exact .cons none (ih.map some)

theorem Pair.original_length (p : Pair) (d : Nat) :
    (p.original d).length = p.old.length := by
  induction d with
  | zero => rfl
  | succ d ih =>
    change ((p.original d).map some).length = p.old.length
    rw [List.length_map, ih]

theorem switch_restriction (d : Nat) :
    let p := switchPair.stage d
    letI := p.eqQuery
    BeforePaid p.left p.right p.rows p.rows (p.special :: p.old) (switchPair.original d) d := by
  induction d with
  | zero =>
    change BeforePaid (switch true) (switch false) rows16 rows16 menu ordinary 0
    rw [BeforePaid]
    refine ⟨switch_matched, ?_⟩
    intro q hq
    obtain ⟨l,r,hl,el⟩ := (forced_exact (switch true) rows16 2 hq).2
    obtain ⟨l',r',hr,er⟩ := (forced_exact (switch false) rows16 2 hq).2
    rw [← el, ← er]
    exact switch_common_bound _ _ hl hr rfl
  | succ d ih =>
    letI := (switchPair.stage d).eqQuery
    have h := switch_hierarchy d
    have hl := h.size
    rw [List.length_cons] at hl
    exact BeforePaid.step ih (List.nodup_cons.mp h.probes).1
      (switchPair.original_sublist d) (by rw [Pair.original_length]; change _ = 4 + d; omega)
      h.shared

end ProbeFork
