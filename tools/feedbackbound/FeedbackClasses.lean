import FeedbackClassCell

/-!
Control the gain from full answer counts beyond the informative mask.
For each legal count policy, produce raw and mask policies witnessing
the weighted inequality, including early stops.
-/

namespace ProbeFork.Feedback.Classes

open Tree

variable {Q R : Type} {T U : Table Q R} {xs ys : List R} {full menu : List Q}
  {t u : Tree Q} {q : Q} {W k b : Nat}

/-- Full-word class credit at the leaves of an adaptive tree. -/
def earn (T : Table Q R) (full : List Q) (xs : List R) : Tree Q → Nat
  | .stop => credit T full xs
  | .ask q l r => earn T full (keep T xs q false) l + earn T full (keep T xs q true) r

theorem earn_le (T : Table Q R) (full : List Q) (xs : List R) (t : Tree Q) :
    earn T full xs t ≤ xs.length := by
  induction t generalizing xs with
  | stop => exact credit_le _ _ _
  | ask q _ _ left right =>
    rw [earn,length_split T xs q]
    exact Nat.add_le_add (left _) (right _)

def pooled (T U : Table Q R) (full : List Q) (xs ys : List R) (t u : Tree Q) : Nat :=
  earn T full xs t + earn U full ys u

variable [DecidableEq Q]

/-- Existence of implementable comparison policies at the same budget. -/
def Compare (T U : Table Q R) (full : List Q) (xs ys : List R) (menu : List Q)
    (b W : Nat) (t u : Tree Q) : Prop :=
  ∃ g l r z, Fits menu b g ∧ Allowed .mask T U xs ys menu b l r ∧
    2*z ≤ 2^b ∧
    pooled T U full xs ys t u ≤ pooled T U full xs ys l r + W*z ∧
    pooled T U full xs ys t u + 3*z ≤ pooled T U full xs ys g g + xs.length ∧
    pooled T U full xs ys t u + W*z ≤ pooled T U full xs ys g g + W*2^b

private theorem stop_le (T : Table Q R) (full : List Q) (xs : List R)
    (fit : Fits menu 1 u) : credit T full xs ≤ earn T full xs u := by
  cases fit with
  | stop => exact Nat.le_refl _
  | @ask _ _ q _ _ _ hl hr =>
    cases hl
    cases hr
    exact final_mono T full xs q

omit [DecidableEq Q] in
private theorem single (cap : Capped U ys full W) : credit U full ys ≤ W := by
  unfold credit
  split
  · exact cap _ (List.Sublist.refl _) (by assumption)
  · exact Nat.zero_le _

private theorem last_cap (cap : Capped U ys full W) (fit : Fits menu 1 u) :
    earn U full ys u ≤ W*2 := by
  cases fit with
  | stop =>
    have h := single cap
    rw [earn]
    omega
  | @ask _ _ r _ _ _ hl hr =>
    cases hl
    cases hr
    have lo := single (cap.after r false)
    have hi := single (cap.after r true)
    simp only [earn]
    omega

private theorem replay (cap : Capped U ys full W) (hq : q ∈ full)
    (split : Splits U ys q) (fit : Fits menu 1 u) :
    ∃ z ≤ 1, earn U full ys u ≤ final U full ys q + W*z ∧
      earn U full ys u + 3*z ≤ final U full ys q + ys.length ∧
      earn U full ys u + W*z ≤ final U full ys q + W*2 := by
  cases fit with
  | stop =>
    have le := final_mono U full ys q
    refine ⟨0,by decide,?_⟩
    rw [earn,Nat.mul_zero]
    omega
  | @ask _ _ r _ _ _ hl hr =>
    cases hl
    cases hr
    by_cases profit : final U full ys q < final U full ys r
    · have bounds := final_gap cap hq split profit
      refine ⟨1,by decide,?_⟩
      simp only [final,earn,Nat.mul_one] at bounds ⊢
      omega
    · refine ⟨0,by decide,?_⟩
      simp only [final,earn,Nat.mul_zero] at profit ⊢
      omega

/-- If the less constrained arm stops, or makes a useless final
purchase, the other arm's plan can be used on both. -/
private theorem copy_other (fit : Fits menu 1 u)
    (flat : earn T full xs t = credit T full xs) :
    Compare T U full xs ys menu 1 W t u := by
  refine ⟨u,u,u,0,fit,common .mask _ _ _ _ fit,?_⟩
  have le : pooled T U full xs ys t u ≤ pooled T U full xs ys u u :=
    Nat.add_le_add (flat ▸ stop_le T full xs fit) (Nat.le_refl _)
  rw [Nat.mul_zero W]
  omega

/-- The multiplicity restriction applies to U alone. If the masks are
equal, copy T's splitter and bound the loss on U. If the masks differ,
the mask policy may use both informed choices. -/
theorem last (cap : Capped U ys full W) (size : xs.length = ys.length)
    (sub : menu.Sublist full) (ht : Fits menu 1 t) (hu : Fits menu 1 u) :
    Compare T U full xs ys menu 1 W t u := by
  by_cases same : Blind .mask T U xs ys menu
  · cases ht with
    | stop => exact copy_other hu rfl
    | @ask _ _ q _ _ hq hl hr =>
      cases hl
      cases hr
      by_cases split : Splits T xs q
      · have fit : Fits menu 1 (.ask q .stop .stop) := .ask hq .stop .stop
        obtain ⟨z,small,loss⟩ := replay cap (sub.subset hq) ((same q hq).mp split) hu
        refine ⟨_,_,_,z,fit,common .mask _ _ _ _ fit,?_⟩
        simp only [final,pooled,earn,Nat.pow_one] at loss ⊢
        omega
      · exact copy_other hu (final_constant split)
  · refine ⟨t,t,u,0,ht,.reveal same ht hu,?_⟩
    have bound := earn_le U full ys u
    have small := last_cap cap hu
    simp only [pooled,Nat.pow_one,Nat.mul_zero]
    omega

private theorem fork {l r l' r' : Tree Q} (hq : q ∈ menu)
    (lo : Compare T U full (keep T xs q false) (keep U ys q false) (menu.erase q) b W l l')
    (hi : Compare T U full (keep T xs q true) (keep U ys q true) (menu.erase q) b W r r') :
    Compare T U full xs ys menu (b+1) W (.ask q l r) (.ask q l' r') := by
  obtain ⟨g,a,c,z,fg,ha,vl⟩ := lo
  obtain ⟨h,d,e,y,fh,hd,vr⟩ := hi
  refine ⟨_,_,_,z+y,.ask hq fg fh,.ask hq ha hd,?_⟩
  rw [length_split T xs q,Nat.pow_succ,← Nat.mul_assoc W (2^b) 2]
  simp only [pooled,earn,Nat.mul_add] at vl vr ⊢
  omega

/-- No split display or forecast can distinguish the arms before the
last decision. Induct along the common policy until that point. -/
theorem compare_right (cap : Capped U ys full W) (sub : menu.Sublist full)
    (laws : ∀ j ≤ k, SameCounts T U xs ys menu j)
    (policy : Allowed .counts T U xs ys menu (k+1) t u) :
    Compare T U full xs ys menu (k+1) W t u := by
  induction k generalizing xs ys menu t u with
  | zero =>
    exact last cap (laws 0 (Nat.zero_le _) [] trivial rfl) sub policy.fits.1 policy.fits.2
  | succ k ih =>
    cases policy with
    | stop =>
      refine ⟨_,_,_,0,.stop,.stop,?_⟩
      simp only [Nat.mul_zero,Nat.add_zero]
      exact ⟨Nat.zero_le _,Nat.le_refl _,Nat.le_add_right _ _,Nat.le_add_right _ _⟩
    | @ask _ _ _ _ q _ _ _ _ hq low high =>
      apply fork hq
      · exact ih (cap.after q false) (List.erase_sublist.trans sub)
          (fun j hj => (laws (j+1) (Nat.succ_le_succ hj)).after hq false) low
      · exact ih (cap.after q true) (List.erase_sublist.trans sub)
          (fun j hj => (laws (j+1) (Nat.succ_le_succ hj)).after hq true) high
    | reveal seen _ _ =>
      exact False.elim (seen (fun q hq i => laws 1 (by omega) [(q,i)] ⟨hq,trivial⟩ rfl))

omit [DecidableEq Q] in
private theorem reverse_blind {v : View} (h : Blind v T U xs ys menu) :
    Blind v U T ys xs menu := by
  cases v with
  | raw => trivial
  | known => exact h
  | mask => exact fun q hq => (h q hq).symm
  | counts => exact fun q hq i => (h q hq i).symm

theorem reverse {v : View} (h : Allowed v T U xs ys menu b t u) :
    Allowed v U T ys xs menu b u t := by
  induction h with
  | stop => exact .stop
  | ask hq _ _ lo hi => exact .ask hq lo hi
  | reveal seen left right => exact .reveal (mt reverse_blind seen) right left

private theorem swap (size : xs.length = ys.length) (rev : Compare U T full ys xs menu b W u t) :
    Compare T U full xs ys menu b W t u := by
  obtain ⟨g,l,r,z,hg,h,e⟩ := rev
  refine ⟨g,r,l,z,hg,reverse h,?_⟩
  unfold pooled at e ⊢
  rw [size, Nat.add_comm (earn T full xs t), Nat.add_comm (earn T full xs g),
      Nat.add_comm (earn T full xs r)]
  exact e

/-- It suffices to bound the class sizes on either one setting. -/
theorem compare (cap : Capped T xs menu W ∨ Capped U ys menu W)
    (laws : ∀ j ≤ k, SameCounts T U xs ys menu j)
    (policy : Allowed .counts T U xs ys menu (k+1) t u) :
    Compare T U menu xs ys menu (k+1) W t u := by
  rcases cap with left | right
  · exact swap (laws 0 (Nat.zero_le _) [] trivial rfl)
      (compare_right left (List.Sublist.refl _) (fun j hj p h l => (laws j hj p h l).symm)
        (reverse policy))
  · exact compare_right right (List.Sublist.refl _) laws policy

def Optimal (v : View) (T U : Table Q R) (xs ys : List R) (menu : List Q) (b n : Nat) : Prop :=
  (∀ t u, Allowed v T U xs ys menu b t u → pooled T U menu xs ys t u ≤ n) ∧
  (∃ t u, Allowed v T U xs ys menu b t u ∧ pooled T U menu xs ys t u = n)

private theorem bounded (P : Nat → Prop) (witness : ∃ n, P n) (bound : Nat)
    (upper : ∀ n, P n → n ≤ bound) : ∃ n, P n ∧ ∀ m, P m → m ≤ n := by
  induction bound with
  | zero =>
    obtain ⟨n,hn⟩ := witness
    exact ⟨n,hn,fun m hm => by have := upper m hm; omega⟩
  | succ m ih =>
    by_cases top : P (m+1)
    · exact ⟨_,top,upper⟩
    apply ih
    intro n hn
    have ne : n ≠ m+1 := fun h => top (h ▸ hn)
    have := upper n hn
    omega

theorem exists_optimal (v : View) (T U : Table Q R) (xs ys : List R) (menu : List Q)
    (b : Nat) : ∃ n, Optimal v T U xs ys menu b n := by
  let P := fun n => ∃ t u, Allowed v T U xs ys menu b t u ∧ pooled T U menu xs ys t u = n
  have witness : ∃ n, P n := ⟨_,_,_,.stop,rfl⟩
  have upper : ∀ n, P n → n ≤ xs.length + ys.length := by
    rintro n ⟨t,u,_,eq⟩
    rw [← eq]
    exact Nat.add_le_add (earn_le _ _ _ _) (earn_le _ _ _ _)
  obtain ⟨n,hn,best⟩ := bounded P witness _ upper
  exact ⟨n,(fun t u h => best _ ⟨t,u,h,rfl⟩),hn⟩

/-- Integer refinement. A charged prefix can lose at most W and leaves
at least three further names or credits. Its binary capacity also falls
by W relative to an uncharged prefix. -/
theorem charged {r m c : Nat} (cap : Capped T xs menu W ∨ Capped U ys menu W)
    (laws : ∀ j ≤ k, SameCounts T U xs ys menu j)
    (raw : Optimal .raw T U xs ys menu (k+1) r)
    (mask : Optimal .mask T U xs ys menu (k+1) m)
    (counts : Optimal .counts T U xs ys menu (k+1) c) :
    ∃ z ≤ 2^k, c ≤ m+W*z ∧ c+3*z ≤ r+xs.length ∧ c+W*z ≤ r+2*W*2^k := by
  obtain ⟨t,u,hp,hc⟩ := counts.2
  obtain ⟨g,l,d,z,fit,allow,bound⟩ := compare cap laws hp
  have first := raw.1 g g (common _ _ _ _ _ fit)
  have second := mask.1 l d allow
  have power : W*2^(k+1) = 2*W*2^k := by
    rw [Nat.pow_succ,← Nat.mul_assoc, Nat.mul_comm _ 2, Nat.mul_assoc]
  rw [hc,power,Nat.pow_succ] at bound
  exact ⟨z,by omega⟩

/-- At the first unmatched deadline a full-class score obeys the
weighted inequalities, even without shared ordinary tests, names, or
full profiles. W bounds the smaller of the two maximum class sizes. -/
theorem weighted {r m c : Nat} (cap : Capped T xs menu W ∨ Capped U ys menu W)
    (laws : ∀ j ≤ k, SameCounts T U xs ys menu j)
    (raw : Optimal .raw T U xs ys menu (k+1) r)
    (mask : Optimal .mask T U xs ys menu (k+1) m)
    (counts : Optimal .counts T U xs ys menu (k+1) c) :
    (W+3)*c ≤ W*r + 3*m + W*xs.length ∧ 2*c ≤ r+m+2*W*2^k := by
  obtain ⟨z,_,gain,size,total⟩ := charged cap laws raw mask counts
  have scaled := Nat.mul_le_mul_left W size
  rw [Nat.mul_add,Nat.mul_add,Nat.mul_left_comm W 3] at scaled
  rw [Nat.add_mul W 3]
  omega

end ProbeFork.Feedback.Classes
