import RowsStages
import Sharp

/-!
Auxiliary-first plans need not make the same choice on every branch.
At each added bit, the zero and one plans may be chosen independently.
-/

namespace ProbeFork.Rows

variable {Q R P S : Type}

theorem hit_recode (T : Table Q R) (U : Table P S) (f : Q → P) (g : R → S)
    (flip : Q → Bool) (h : ∀ q r, U (f q) (g r) = (T q r ^^ flip q))
    (rs : List R) (x : R) (t : Tree Q) :
    hit U (rs.map g) (g x) (recode f flip t) = hit T rs x t := by
  induction t generalizing rs with
  | stop => simp [recode,hit]
  | ask q l r il ir =>
    have side : keep U (rs.map g) (f q) (U (f q) (g x)) = (keep T rs q (T q x)).map g := by
      rw [keep_map T U f g flip h,h]
      simp
    rw [recode]
    split <;> rename_i hv <;> rw [hit,hit,side,h,il,ir]
    · rw [hv]
      cases T q x <;> rfl
    · rw [Bool.eq_false_iff.mpr hv]
      cases T q x <;> rfl

def extendBit {d : Nat} (z : Fin d → Bool) (i : Bool) : Fin (d+1) → Bool :=
  fun k => Fin.lastCases (motive := fun _ => Bool) i z k

theorem extend_restrict {d : Nat} (z : Fin (d+1) → Bool) :
    extendBit (fun j => z j.castSucc) (z (Fin.last d)) = z := by
  funext k
  induction k using Fin.lastCases <;> simp [extendBit]

theorem copy_surjective (p : Pair) (d : Nat) (w : (p.stage d).Row)
    (hw : w ∈ (p.stage d).rows) :
    ∃ x ∈ p.rows, ∃ z : Fin d → Bool, copy p d x z = w := by
  induction d with
  | zero => exact ⟨w,hw,fun _ => false,rfl⟩
  | succ d ih =>
    change (p.stage d).Row × Bool at w
    rcases w with ⟨u,i⟩
    obtain ⟨x,hx,z,rfl⟩ := ih u (mem_expand.mp hw)
    refine ⟨x,hx,extendBit z i,?_⟩
    simp [copy,extendBit]
    rfl

variable [DecidableEq Q]

def branches (e : Q) (t : Bool → Tree Q) : Tree (Option Q) :=
  .ask none (recode (relabel e false) (phase e false) (t false))
    (recode (relabel e false) (phase e true) (t true))

theorem branches_fits {e : Q} {old : List Q} {b : Nat} (he : e ∉ old) {t : Bool → Tree Q}
    (fit : ∀ i, Fits (e :: old) b (t i)) :
    Fits (some e :: more old) (b+1) (branches e t) := by
  have side (i : Bool) :
      Fits (dropQuery (some e :: more old) (share e false)) b
        (recode (relabel e false) (phase e i) (t i)) := by
    rw [relabel_menu old e he]
    exact (fit i).recode_plan _ _ (relabel_injective _ _)
  exact .ask (List.mem_cons_of_mem _ List.mem_cons_self) (side false) (side true)

theorem branches_score (T : Table Q R) (rs : List R) (e : Q) (t : Bool → Tree Q) :
    score (lift T e) (expand rs) (branches e t) = score T rs (t false) + score T rs (t true) := by
  have side (i : Bool) :
      score (lift T e) (keep (lift T e) (expand rs) none i)
        (recode (relabel e false) (phase e i) (t i)) = score T rs (t i) := by
    have hk := keep_share T rs e false i
    change keep _ _ none i = _ at hk
    rw [hk]
    exact score_recode T _ _ _ _ (section_read T e false i) _ _
  rw [branches,score,side,side]

theorem branches_hit (T : Table Q R) (rs : List R) (e : Q) (t : Bool → Tree Q)
    (x : R) (i : Bool) :
    hit (lift T e) (expand rs) (x,i) (branches e t) = hit T rs x (t i) := by
  have side := hit_recode T (lift T e) (relabel e false) (sectionRow T e false i)
    (phase e i) (section_read T e false i) rs x (t i)
  have hk := keep_share T rs e false i
  change keep _ _ none i = _ at hk
  rw [← hk] at side
  rw [branches,hit]
  change (if i then hit _ (keep _ _ none i) _ _ else hit _ (keep _ _ none i) _ _) = _
  cases i <;> exact side

def Chosen (p : Pair) (a : Bool) (b d : Nat) (label : (Fin d → Bool) → p.Row → Bool)
    (t : Tree (p.stage d).Query) : Prop :=
  let w := p.stage d
  letI := w.eqQuery
  Fits (w.special :: w.old) (b+d) t ∧
    score (arm w a) w.rows t = bellman (arm w a) w.rows (w.special :: w.old) (b+d) ∧
    ∀ x ∈ p.rows, ∀ z, hit (arm w a) w.rows (copy p d x z) t = label z x

theorem every_branch {p : Pair} {a : Bool} {b : Nat} (he : p.special ∉ p.old)
    (d : Nat) (label : (Fin d → Bool) → p.Row → Bool)
    (base : ∀ z, ∃ t, Chosen p a b 0 (fun _ => label z) t) :
    ∃ t, Chosen p a b d label t := by
  induction d with
  | zero =>
    let z : Fin 0 → Bool := fun _ => false
    obtain ⟨t,fit,top,cases'⟩ := base z
    refine ⟨t,fit,top,?_⟩
    intro x hx u
    have eq : u = z := by funext j;exact Fin.elim0 j
    rw [eq]
    exact cases' x hx z
  | succ d ih =>
    letI := (p.stage d).eqQuery
    have both (i : Bool) := ih (fun z => label (extendBit z i)) (fun z => base (extendBit z i))
    let plan := fun i => Classical.choose (both i)
    have hplan := fun i => Classical.choose_spec (both i)
    change ∀ i, Chosen p a b d (fun z => label (extendBit z i)) (plan i) at hplan
    have fit := branches_fits (fresh_stage he d) (t := plan) (fun i => (hplan i).1)
    refine ⟨branches (p.stage d).special plan,fit,?_,?_⟩
    · have sum := branches_score (arm (p.stage d) a) (p.stage d).rows (p.stage d).special plan
      rw [(hplan false).2.1,(hplan true).2.1,← Nat.two_mul,
        ← bellman_lift _ _ _ _ (fresh_stage he d)] at sum
      cases a <;> exact sum
    · intro x hx z
      let u : Fin d → Bool := fun j => z j.castSucc
      have heq := (branches_hit (arm (p.stage d) a) (p.stage d).rows
        (p.stage d).special plan (copy p d x u) (z (Fin.last d))).trans
        ((hplan _).2.2 x hx u)
      unfold u at heq
      have result := heq.trans (congrArg (fun zz => label zz x) (extend_restrict z))
      cases a <;> exact result

end ProbeFork.Rows
