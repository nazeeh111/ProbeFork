import BatchLift

/-!
Only the primary batch can differ. The two label tests may be revealed
together with any proper subset of the primary tests. On the primary
batch itself, any reported set missing one bit from each group has an
identical winner histogram at all three settings.
-/

namespace ProbeFork.Batch.Scalar
open Bits

variable {n k : Nat} {s : Bits n} {w : Instrument n} {D : Family n}

theorem Facts.realized (f : Facts w s k) {m : Nat} (hm : m ∈ masks) (l : Bits 2) :
    entry (w.panel m) l = mass (w.cell m l) := by
  funext x
  have h := f.unique m hm l x
  simp only [entry,Instrument.panel,decide_eq_true_eq,mass]
  split <;> omega

private theorem sum_labels (u : Panel 2 n) :
    mass (table u) = fun x =>
      (entry u (tag false false) x + entry u (tag false true) x) +
      (entry u (tag true false) x + entry u (tag true true) x) := by
  funext x
  rw [panel_mass]
  rfl

theorem Facts.unlabelled (f : Facts w s k) {m : Nat} (hm : m ∈ masks) :
    table (w.panel m) = w.count m := by
  funext x
  have e := congrFun (sum_labels (w.panel m)) x
  simp only [f.realized hm,mass] at e
  rw [w.counts_sum m x]
  omega

/-- Every other batch agrees even if both label tests are bought. -/
theorem Facts.all_others (f : Facts w s k) {m p : Nat} (hm : m ∈ masks) (hp : p ∈ masks) :
    AllOthers (w.panel m) (w.panel p) := by
  intro a miss y l
  have same (r) (hr : r ∈ masks) :
      project a y (mass (w.cell r l)) = project a y (mass (w.cell 0x96969e07 l)) := by
    have e := project_congr a y (f.contrast r hr l)
    rw [project_sub,project_mul,vanish_phase miss y,Int.mul_zero] at e
    omega
  rw [f.realized hm,f.realized hp,same m hm,same p hp]

theorem faces_of_others {u v : Panel 2 n} (h : AllOthers u v) :
    Faces (table u) (table v) := by
  intro a ha y
  have missing : ¬sub (uniform true n) a := by
    intro p
    have := sub_weight p
    rw [weight_full] at this
    unfold Face at ha
    omega
  rw [sum_labels,sum_labels]
  simp only [project_add,h a missing y]

theorem Facts.agree (f : Facts w s k) (left : ¬Provided D s) (right : ¬Provided D (flip s))
    {m p : Nat} (hm : m ∈ masks) (hp : p ∈ masks) :
    Agrees D (w.panel m) (w.panel p) := by
  have other := f.all_others hm hp
  refine ⟨⟨faces_of_others other,?_⟩,other⟩
  intro a ha y
  rw [f.unlabelled hm,f.unlabelled hp,f.singleton m hm,f.singleton p hp]
  exact (four_compatible left right _ _).reports a ha y

theorem Facts.different (f : Facts w s k) (left : ¬Provided D s)
    (right : ¬Provided D (flip s)) (present : ∃ m, D m)
    {m p : Nat} (hm : m ∈ masks) (hp : p ∈ masks) (ne : m ≠ p) :
    w.panel m ≠ w.panel p := by
  intro e
  have winners : win (four s (target m)) = win (four s (target p)) := by
    rw [← f.singleton m hm,← f.singleton p hp,← f.unlabelled hm,← f.unlabelled hp,e]
  have inj : ∀ i ∈ masks, ∀ j ∈ masks, target i = target j → i = j := by decide +kernel
  exact ne (inj _ hm _ hp (four_distinct left right present (by
    intro a _ y
    rw [winners])))

/-- The sender may know the entire setting. The common reports and the
sent bit still identify neither of the two different scalar counts. -/
def Clash (w : Instrument n) (D : Family n) (send : Nat → Bool) : Prop :=
  ∃ m ∈ masks, ∃ p ∈ masks,
    Agrees D (w.panel m) (w.panel p) ∧ w.panel m ≠ w.panel p ∧
    send m = send p ∧ w.optimum m ≠ w.optimum p

theorem obstruction (extra : List Bool) {D : Family (3 + extra.length)}
    (present : ∃ m, D m) (left : ¬Provided D (groupMask extra))
    (right : ¬Provided D (flip (groupMask extra))) (send : Nat → Bool) :
    Clash (stage extra) D send := by
  have f := stage_facts extra
  have pos := Nat.two_pow_pos extra.length
  obtain ⟨m,hm,p,hp,eq,ne⟩ :=
    collision f.values (by omega) (by omega) (by omega) send
  exact ⟨m,hm,p,hp,f.agree left right hm hp,
    f.different left right present hm hp (fun h => ne (congrArg _ h)),eq,ne⟩

/-- In the low-resolution regime a suitable split exists for every
budget h ≥ 3. The witness has exactly two auxiliary tests. -/
theorem uniform_obstruction (h r : Nat) (budget : 3 ≤ h) (small : r < h/2) :
    ∃ extra : List Bool, 3 + extra.length = h ∧
      ∀ send : Nat → Bool, Clash (stage extra) (fun a => weight a = r) send := by
  let a := h - h/2 - 2
  let b := h/2 - 1
  let extra := List.replicate a true ++ List.replicate b false
  have e : 3 + extra.length = h := by simp [extra,a,b]; omega
  refine ⟨extra,e,?_⟩
  have l : weight (groupMask extra) = a + 2 := (group_sizes a b).1
  have t : weight (flip (groupMask extra)) = b + 1 := (group_sizes a b).2
  intro send
  apply obstruction
  · exact uniform_nonempty (by omega)
  · rintro ⟨m,hm,hs⟩
    have := sub_weight hs
    change weight m = r at hm
    unfold a at l
    omega
  · rintro ⟨m,hm,hs⟩
    have := sub_weight hs
    change weight m = r at hm
    unfold b at t
    omega

end ProbeFork.Batch.Scalar
