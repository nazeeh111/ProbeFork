import RowsLift

/-!
Row-specific constrained certification. A target is evaluated along its own
path. A required hit means that its final leaf is a singleton. A required
miss means that it is not. At either terminal type all other leaves retain
their usual scores under ProbeFork.score.
-/

namespace ProbeFork.Rows

open Tree
variable {Q R P S : Type} {T : Table Q R} {rs us : List R}
  {x : R} {m menu : List Q} {t : Tree Q} {n k b : Nat} {want : Bool} {q : Q}

def hit (T : Table Q R) (rs : List R) (x : R) : Tree Q → Bool
  | stop => rs.length == 1
  | ask q l r =>
      if T q x then hit T (keep T rs q (T q x)) x r
      else hit T (keep T rs q (T q x)) x l

theorem hit_singleton (T : Table Q R) (x : R) (t : Tree Q) :
    hit T [x] x t = true := by
  induction t with
  | stop => rfl
  | ask q l r ihl ihr =>
    have he : keep T [x] q (T q x) = [x] := by simp [keep]
    rw [hit,he]
    cases T q x <;> assumption

theorem own (T : Table Q R) (q : Q) (hx : x ∈ rs) : x ∈ keep T rs q (T q x) :=
  List.mem_filter.mpr ⟨hx,by simp⟩

theorem singleton_eq (hx : x ∈ rs) (hl : rs.length = 1) : rs = [x] := by
  match rs with
  | [] => simp at hl
  | [y] => rw [List.mem_singleton.mp hx]
  | _ :: _ :: _ => simp at hl

theorem score_perm (T : Table Q R) (p : rs.Perm us) (t : Tree Q) :
    score T rs t = score T us t := by
  induction t generalizing rs us with
  | stop => simp [score,singleton,p.length_eq]
  | ask q l r ihl ihr =>
    rw [score,score]
    have h (i : Bool) : (keep T rs q i).Perm (keep T us q i) := p.filter _
    rw [ihl (h false),ihr (h true)]

variable [DecidableEq Q]

/-- The count is a lower bound. No value satisfies an infeasible request,
even at count zero. -/
def Feasible (T : Table Q R) (rs : List R) (menu : List Q)
    (b : Nat) (x : R) (want : Bool) (n : Nat) : Prop :=
  ∃ t, Fits menu b t ∧ hit T rs x t = want ∧ n ≤ score T rs t

/-- An upper limit on the extra missed cases imposed by the constraint. -/
def Within (T : Table Q R) (rs : List R) (menu : List Q)
    (b : Nat) (x : R) (want : Bool) (loss : Nat) : Prop :=
  Feasible T rs menu b x want (bellman T rs menu b - loss)

theorem Feasible.lower (h : Feasible T rs menu b x want n) (hl : k ≤ n) :
    Feasible T rs menu b x want k := by
  obtain ⟨u,hu,he,hs⟩ := h
  exact ⟨u,hu,he,Nat.le_trans hl hs⟩

theorem Feasible.upper (h : Feasible T rs menu b x want n) : n ≤ bellman T rs menu b := by
  obtain ⟨u,hu,_,hs⟩ := h
  exact Nat.le_trans hs (score_le T rs hu)

theorem fits_extra (ht : Fits m b t) (hs : m.Sublist menu) :
    Fits menu (b+1) t := by
  induction ht generalizing menu with
  | stop => exact .stop
  | ask _ _ _ ihl ihr =>
    exact .ask (hs.subset (by assumption)) (ihl (hs.erase _)) (ihr (hs.erase _))

theorem Feasible.extra (h : Feasible T rs m b x want n) (hs : m.Sublist menu) :
    Feasible T rs menu (b+1) x want n := by
  obtain ⟨u,hu,he,hl⟩ := h
  exact ⟨u,fits_extra hu hs,he,hl⟩

theorem Feasible.stop (h : (rs.length == 1) = want) (hl : n ≤ singleton rs) :
    Feasible T rs menu b x want n := ⟨.stop,.stop,h,hl⟩

theorem Feasible.zero_iff :
    Feasible T rs menu 0 x want n ↔ (rs.length == 1) = want ∧ n ≤ singleton rs := by
  constructor
  · rintro ⟨u,hu,he,hl⟩
    cases hu
    exact ⟨he,hl⟩
  · exact fun h => .stop h.1 h.2

theorem Feasible.ask (hq : q ∈ menu)
    (h : Feasible T (keep T rs q (T q x)) (menu.erase q) b x want k)
    (hl : n ≤ k + bellman T (keep T rs q (!T q x)) (menu.erase q) b) :
    Feasible T rs menu (b+1) x want n := by
  obtain ⟨u,hu,he,hs⟩ := h
  obtain ⟨v,hv,ev⟩ := bellman_attained T (keep T rs q (!T q x)) (menu.erase q) b
  rw [← ev] at hl
  cases hq' : T q x
  · rw [hq'] at he hs hl
    refine ⟨.ask q u v,.ask hq hu hv,by rw [hit,hq'];exact he,?_⟩
    rw [score]
    exact Nat.le_trans hl (Nat.add_le_add_right hs _)
  · rw [hq'] at he hs hl
    refine ⟨.ask q v u,.ask hq hv hu,by rw [hit,hq'];exact he,?_⟩
    rw [score,Nat.add_comm]
    exact Nat.le_trans hl (Nat.add_le_add_right hs _)

theorem Feasible.cases (h : Feasible T rs menu (b+1) x want n) :
    ((rs.length == 1) = want ∧ n ≤ singleton rs) ∨
      ∃ q ∈ menu, ∃ k,
        Feasible T (keep T rs q (T q x)) (menu.erase q) b x want k ∧
        n ≤ k + bellman T (keep T rs q (!T q x)) (menu.erase q) b := by
  obtain ⟨u,hu,he,hl⟩ := h
  cases hu with
  | stop => exact .inl ⟨he,hl⟩
  | @ask _ _ q l r hq h1 h2 =>
    rw [score] at hl
    rw [hit] at he
    right
    refine ⟨q,hq,?_⟩
    cases hq' : T q x
    · rw [hq'] at he
      exact ⟨_,⟨l,h1,he,Nat.le_refl _⟩,Nat.le_trans hl
        (Nat.add_le_add_left (score_le T _ h2) _)⟩
    · rw [hq'] at he
      rw [Nat.add_comm] at hl
      exact ⟨_,⟨r,h2,he,Nat.le_refl _⟩,Nat.le_trans hl
        (Nat.add_le_add_left (score_le T _ h1) _)⟩

theorem Feasible.succ_iff :
    Feasible T rs menu (b+1) x want n ↔
    ((rs.length == 1) = want ∧ n ≤ singleton rs) ∨
      ∃ q ∈ menu, ∃ k,
        Feasible T (keep T rs q (T q x)) (menu.erase q) b x want k ∧
        n ≤ k + bellman T (keep T rs q (!T q x)) (menu.erase q) b := by
  refine ⟨Feasible.cases,?_⟩
  rintro (⟨h,hl⟩ | ⟨q,hq,k,h,hl⟩)
  · exact .stop h hl
  · exact .ask hq h hl

theorem forced_order (T : Table Q R) (rs : List R) (menu : List Q) (b : Nat) (q : Q)
    (i : Bool) :
    forced T rs menu b q =
      bellman T (keep T rs q i) (menu.erase q) b +
      bellman T (keep T rs q (!i)) (menu.erase q) b := by
  cases i <;> simp [forced,Nat.add_comm]

theorem forced_upper (T : Table Q R) (rs : List R) (b : Nat) (hq : q ∈ menu) :
    forced T rs menu b q ≤ bellman T rs menu (b+1) := by
  rw [bellman_succ]
  exact le_best hq _ _

theorem bellman_perm (T : Table Q R) (p : rs.Perm us) (menu : List Q) (b : Nat) :
    bellman T rs menu b = bellman T us menu b := by
  obtain ⟨u,hu,eu⟩ := bellman_attained T rs menu b
  obtain ⟨v,hv,ev⟩ := bellman_attained T us menu b
  apply Nat.le_antisymm
  · rw [← eu,score_perm T p]
    exact score_le _ _ hu
  · rw [← ev,← score_perm T p]
    exact score_le _ _ hv

variable [DecidableEq P]

/-- Relabeling of questions and answers preserves feasibility in both
directions, under an arbitrary row-by-row copy of the table. -/
theorem feasible_map (T : Table Q R) (U : Table P S) (f : Q → P) (g : R → S)
    (flip : Q → Bool) (hf : Function.Injective f)
    (h : ∀ q r, U (f q) (g r) = (T q r ^^ flip q))
    (rs : List R) (menu : List Q) (b : Nat) (x : R) (want : Bool) (n : Nat) :
    Feasible U (rs.map g) (menu.map f) b (g x) want n ↔
      Feasible T rs menu b x want n := by
  induction b generalizing rs menu n with
  | zero => simp [Feasible.zero_iff,singleton]
  | succ b ih =>
    rw [Feasible.succ_iff,Feasible.succ_iff]
    have left (q : Q) :
        keep U (rs.map g) (f q) (U (f q) (g x)) = (keep T rs q (T q x)).map g := by
      rw [keep_map T U f g flip h,h]
      simp
    have right (q : Q) :
        keep U (rs.map g) (f q) (!U (f q) (g x)) = (keep T rs q (!T q x)).map g := by
      rw [keep_map T U f g flip h,h]
      cases T q x <;> cases flip q <;> rfl
    rw [List.length_map]
    have same : singleton (rs.map g) = singleton rs := by simp [singleton]
    rw [same]
    constructor
    · rintro (hs | ⟨u,hu,k,ha,hl⟩)
      · exact .inl hs
      · obtain ⟨q,hq,rfl⟩ := List.mem_map.mp hu
        rw [left,map_erase f hf,ih] at ha
        rw [right,map_erase f hf,bellman_map T U f g flip hf h] at hl
        exact .inr ⟨q,hq,k,ha,hl⟩
    · rintro (hs | ⟨q,hq,k,ha,hl⟩)
      · exact .inl hs
      · refine .inr ⟨f q,List.mem_map.mpr ⟨q,hq,rfl⟩,k,?_,?_⟩
        · rw [left,map_erase f hf,ih]
          exact ha
        · rw [right,map_erase f hf,bellman_map T U f g flip hf h]
          exact hl

end ProbeFork.Rows
