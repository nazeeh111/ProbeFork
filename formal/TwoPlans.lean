import TwoEligibility

/-!
An attaining adaptive tree. Buy all regular coordinates and then select
one of the two flags using only the regular observations.
-/

namespace ProbeFork.Robust

variable {Q : Type} [DecidableEq Q] {xs ys : List Q} {S T : Support Q}
  {f g i : Q} {d : Bool} {x y z : Word Q} {k : Nat} {t : Tree Q}

def pin (x : Word Q) (i : Q) (b : Bool) : Word Q := fun j => if j = i then b else x j

def listen : List Q → (Word Q → Q) → Tree Q
  | [], pick => .ask (pick (fun _ => false)) .stop .stop
  | i :: is, pick => .ask i (listen is (fun x => pick (pin x i false)))
      (listen is (fun x => pick (pin x i true)))

def Depends (xs : List Q) (pick : Word Q → Q) :=
  ∀ x y, (∀ i ∈ xs, x i = y i) → pick x = pick y

theorem listen_trace (z : Word Q) (xs : List Q) (pick : Word Q → Q) (h : Depends xs pick) :
    trace z (listen xs pick) = xs ++ [pick z] := by
  induction xs generalizing pick with
  | nil =>
    have he := h (fun _ => false) z (by simp)
    simp [listen,trace,he]
  | cons i is ih =>
    have dep : ∀ b, Depends is (fun x => pick (pin x i b)) := by
      intro b x y hh
      apply h
      intro j hj
      by_cases he : j = i
      · simp [pin,he]
      · simp [pin,he,hh j ((List.mem_cons.mp hj).resolve_left he)]
    have eq : pin z i (z i) = z := by
      funext j
      by_cases he : j = i <;> simp [pin,he]
    rw [listen,trace]
    cases he : z i <;> rw [he] at eq <;> simp [ih _ (dep false),ih _ (dep true),eq]

theorem listen_fits (h : xs.Nodup) (hy : ys.Nodup) (sub : xs ⊆ ys)
    (pick : Word Q → Q) (hp : ∀ x, pick x ∈ ys ∧ pick x ∉ xs) :
    Fits ys (xs.length+1) (listen xs pick) := by
  induction xs generalizing ys pick with
  | nil => exact .ask (hp _).1 .stop .stop
  | cons i is ih =>
    have hi : i ∈ ys := sub List.mem_cons_self
    obtain ⟨hn,he⟩ := List.nodup_cons.mp h
    have hs : is ⊆ ys.erase i := by
      intro j hj
      exact hy.mem_erase_iff.mpr ⟨fun e => hn (e ▸ hj),sub (List.mem_cons_of_mem _ hj)⟩
    have aux : ∀ b, Fits (ys.erase i) (is.length+1)
        (listen is (fun x => pick (pin x i b))) := by
      intro b
      apply ih he (hy.erase i) hs
      intro x
      obtain ⟨ha,hb⟩ := hp (pin x i b)
      exact ⟨hy.mem_erase_iff.mpr ⟨fun e => hb (List.mem_cons.mpr (.inl e)),ha⟩,
        fun h => hb (List.mem_cons_of_mem i h)⟩
    exact .ask hi (aux false) (aux true)

def regulars (xs : List Q) (f g : Q) := (xs.erase f).erase g

theorem Coordinates.regulars_mem (c : Coordinates xs) (f g i : Q) :
    i ∈ regulars xs f g ↔ Regular f g i := by
  rw [regulars,(c.unique.erase f).mem_erase_iff,c.unique.mem_erase_iff,and_iff_left (c.all _)]
  exact and_comm

theorem Coordinates.regulars_length (c : Coordinates xs) (ne : f ≠ g) (hk : xs.length = k+1)
    (hl : 4 ≤ xs.length) : (regulars xs f g).length+1 = k := by
  have hg := c.unique.mem_erase_iff.mpr ⟨Ne.symm ne,c.all g⟩
  rw [regulars,List.length_erase_of_mem hg,List.length_erase_of_mem (c.all f)]
  omega

def OmitFirst (S : Support Q) (f g : Q) (d : Bool) (z : Word Q) :=
  ∃ x, Occupied S f g d x ∧ Project S f x x ∧ ∀ i, Regular f g i → x i = z i

open scoped Classical

noncomputable def pick (S : Support Q) (f g : Q) (d : Bool) (z : Word Q) :=
  if OmitFirst S f g d z then g else f

theorem depends_pick (c : Coordinates xs) (S : Support Q) (f g : Q) (d : Bool) :
    Depends (regulars xs f g) (pick S f g d) := by
  intro x y h
  have he : OmitFirst S f g d x ↔ OmitFirst S f g d y := by
    constructor
    · rintro ⟨w,hw,hp,hm⟩
      exact ⟨w,hw,hp,fun i hi => (hm i hi).trans (h i ((c.regulars_mem f g i).mpr hi))⟩
    · rintro ⟨w,hw,hp,hm⟩
      exact ⟨w,hw,hp,fun i hi => (hm i hi).trans (h i ((c.regulars_mem f g i).mpr hi)).symm⟩
  simp only [pick,he]

theorem Panel.picked (a : Panel S f g d) (hx : Viable S f g d x) :
    (pick S f g d x = g ∧ Project S f x x) ∨
    (pick S f g d x = f ∧ Project S g x x) := by
  by_cases h : OmitFirst S f g d x
  · left
    refine ⟨ite_eq_left h,?_⟩
    obtain ⟨y,hy,hp,he⟩ := h
    have eq := a.isolated hx.1 hy ⟨g,fun i hi hj => (he i ⟨hi,hj⟩).symm⟩
    exact eq ▸ hp
  · right
    exact ⟨ite_eq_right h,hx.2.resolve_left (fun hp => h ⟨x,hx.1,hp,fun _ _ => rfl⟩)⟩

noncomputable def plan (xs : List Q) (S : Support Q) (f g : Q) (d : Bool) :=
  listen (regulars xs f g) (pick S f g d)

theorem Panel.plan_fits (a : Panel S f g d) (c : Coordinates xs)
    (hl : 4 ≤ xs.length) (hk : xs.length = k+1) : Fits xs k (plan xs S f g d) := by
  rw [← c.regulars_length a.ne hk hl]
  apply listen_fits ((c.unique.erase _).erase _) c.unique (fun i _ => c.all i)
  intro x
  refine ⟨c.all _,?_⟩
  change pick S f g d x ∉ regulars xs f g
  rw [c.regulars_mem]
  unfold pick Regular
  split <;> simp

theorem Project.both (p : Project S i x x) (h : ∀ j, j ∈ trace x t ↔ j ≠ i) :
    Issued S t x x ∧ ∃ j, Issued S t (turn x j) x := by
  have hi : i ∉ trace x t := fun he => (h i).mp he rfl
  refine ⟨p.issued h,i,(p.move (agrees_turn x i).symm).issued ?_⟩
  rw [trace_turn hi]
  exact h

theorem Panel.plan_reaches (a : Panel S f g d) (c : Coordinates xs) :
    Reaches S (Viable S f g d) (plan xs S f g d) := by
  intro x hx
  have ht := listen_trace x _ _ (depends_pick c S f g d)
  rcases a.picked hx with ⟨he,hp⟩ | ⟨he,hp⟩
  · apply hp.both
    intro i
    rw [plan,ht,he,List.mem_append,c.regulars_mem,List.mem_singleton]
    by_cases h : i = g
    · subst i; simp [Ne.symm a.ne]
    · simp [Regular,h]
  · apply hp.both
    intro i
    rw [plan,ht,he,List.mem_append,c.regulars_mem,List.mem_singleton]
    by_cases h : i = f
    · subst i; simp [a.ne]
    · simp [Regular,h]

theorem Panel.exact (a : Panel S f g d) (c : Coordinates xs)
    (hl : 4 ≤ xs.length) (hk : xs.length = k+1) : Exact xs S k (size xs (Viable S f g d)) :=
  exact_of_witness c (fun _ ht => a.ceiling c hl ht (by omega))
    ⟨_,a.plan_fits c hl hk,a.plan_reaches c⟩

theorem Double.equal_optima (s : Double S T f g d) (c : Coordinates xs)
    (hl : 4 ≤ xs.length) (hk : xs.length = k+1) :
    ∃ n, Exact xs S k n ∧ Exact xs T k n := by
  refine ⟨_,s.panel.exact c hl hk,?_⟩
  rw [s.same_size c]
  exact s.symm.panel.exact c hl hk

end ProbeFork.Robust
