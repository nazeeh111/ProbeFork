import RowsVerify

/-!
All attainable combinations of cases. The two entries of a record are a
bit mask of row names and the corresponding certification count. The
mask is indexed by row number. Stopping, repeated outcomes, and empty
branches are handled by exactly the same semantics as ProbeFork.score.
-/

namespace ProbeFork.Rows.Family

open Tree

variable {Q : Type} {T : Table Q Nat} {rs : List Nat} {x b n : Nat} {menu : List Q}
  {t : Tree Q} {want : Bool}

abbrev Item := Nat × Nat

def leaf : List Nat → Item
  | [i] => (2^i,1)
  | _ => (0,0)

def join (a c : Item) : Item := (a.1 ||| c.1,a.2+c.2)

def result (T : Table Q Nat) (rs : List Nat) : Tree Q → Item
  | stop => leaf rs
  | ask q l r => join (result T (keep T rs q false) l) (result T (keep T rs q true) r)

theorem result_score (T : Table Q Nat) (rs : List Nat) (t : Tree Q) :
    (result T rs t).2 = score T rs t := by
  induction t generalizing rs with
  | stop =>
    match rs with
    | [] | [_] | _ :: _ :: _ => rfl
  | ask q l r ihl ihr => simp only [result,join,score,ihl,ihr]

theorem result_bit (T : Table Q Nat) (rs : List Nat) (t : Tree Q) (x : Nat) :
    (result T rs t).1.testBit x = true ↔ x ∈ rs ∧ hit T rs x t = true := by
  induction t generalizing rs with
  | stop =>
    match rs with
    | [] | [_] | _ :: _ :: _ => simp [result,leaf,Nat.testBit_two_pow,hit,eq_comm]
  | ask q l r ihl ihr =>
    have here (i : Bool) : x ∈ keep T rs q i ↔ x ∈ rs ∧ T q x = i := by simp [keep]
    rw [result,join,Nat.testBit_or,Bool.or_eq_true,ihl,ihr,here,here,hit]
    cases T q x <;> simp

theorem result_hit (T : Table Q Nat) (hx : x ∈ rs) (t : Tree Q) :
    (result T rs t).1.testBit x = hit T rs x t := by
  apply Bool.eq_iff_iff.mpr
  rw [result_bit]
  simp [hx]

variable [DecidableEq Q]

def outcomes (T : Table Q Nat) (rs : List Nat) (menu : List Q) : Nat → List Item
  | 0 => [leaf rs]
  | d+1 =>
    let trees := menu.flatMap fun q =>
      let m := menu.erase q
      let l := outcomes T (keep T rs q false) m d
      let r := outcomes T (keep T rs q true) m d
      l.flatMap fun a => r.map fun c => join a c
    (leaf rs :: trees).eraseDups

theorem complete {p : Item} :
    p ∈ outcomes T rs menu b ↔ ∃ t, Fits menu b t ∧ result T rs t = p := by
  induction b generalizing rs menu p with
  | zero =>
    rw [outcomes,List.mem_singleton]
    constructor
    · intro h
      exact ⟨stop,.stop,h.symm⟩
    · rintro ⟨t,ht,he⟩
      cases ht
      exact he.symm
  | succ d ih =>
    simp only [outcomes,List.mem_eraseDups,List.mem_cons,List.mem_flatMap,List.mem_map]
    constructor
    · rintro (he | ⟨q,hq,a,ha,c,hc,he⟩)
      · exact ⟨stop,.stop,he.symm⟩
      · obtain ⟨l,hl,el⟩ := ih.mp ha
        obtain ⟨r,hr,er⟩ := ih.mp hc
        exact ⟨ask q l r,.ask hq hl hr,by rw [result,el,er,he]⟩
    · rintro ⟨t,ht,he⟩
      cases ht with
      | stop => exact .inl he.symm
      | @ask _ _ q l r hq hl hr =>
        exact .inr ⟨q,hq,_,ih.mpr ⟨l,hl,rfl⟩,_,ih.mpr ⟨r,hr,rfl⟩,he⟩

theorem feasible_mask (hx : x ∈ rs) :
    Feasible T rs menu b x want n ↔
      ∃ p ∈ outcomes T rs menu b, p.1.testBit x = want ∧ n ≤ p.2 := by
  constructor
  · rintro ⟨t,ht,he,hl⟩
    exact ⟨_,complete.mpr ⟨t,ht,rfl⟩,(result_hit T hx t).trans he,
      by rw [result_score];exact hl⟩
  · rintro ⟨p,hp,he,hl⟩
    obtain ⟨t,ht,rfl⟩ := complete.mp hp
    exact ⟨t,ht,(result_hit T hx t).symm.trans he,by rw [← result_score];exact hl⟩

def accepts (ps : List Item) (top x : Nat) (want : Bool) : Option Nat → Bool
  | none => ps.all fun p => p.1.testBit x != want
  | some c =>
    (ps.any fun p => p.1.testBit x == want && decide (top ≤ p.2 + c)) &&
    (ps.all fun p => p.1.testBit x != want || decide (p.2 + c ≤ top))

theorem priced {c : Option Nat} (hx : x ∈ rs)
    (h : accepts (outcomes T rs menu b) (bellman T rs menu b) x want c = true) :
    Price T rs menu b x want c := by
  intro cap
  rw [Within,feasible_mask hx]
  cases c with
  | none =>
    simp only [accepts,List.all_eq_true,bne_iff_ne] at h
    constructor
    · rintro ⟨p,hp,he,_⟩
      exact False.elim (h p hp he)
    · rintro ⟨j,hj,_⟩
      cases hj
  | some c =>
    simp only [accepts,Bool.and_eq_true,List.any_eq_true,List.all_eq_true,
      Bool.or_eq_true,bne_iff_ne,beq_iff_eq,decide_eq_true_eq] at h
    obtain ⟨⟨p,hp,he,hi⟩,bounds⟩ := h
    constructor
    · rintro ⟨u,hu,eq,le⟩
      have := (bounds u hu).resolve_left (fun hne => hne eq)
      exact ⟨c,rfl,by omega⟩
    · rintro ⟨j,hj,le⟩
      have := Option.some.inj hj
      exact ⟨p,hp,he,by omega⟩

end ProbeFork.Rows.Family
