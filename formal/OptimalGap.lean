import ErrorThreshold

/-!
Global clean and weighted gaps. A setting fixes the menu and both
supports. Admissibility requires a realization by matched tables, with
the same rows and just one changed coordinate. A pair of integers n,g
represents the gap g/n for clean counts. For weighted scores additionally
divide by the combined observation weight p+(k+2)r.
-/

namespace ProbeFork.Robust

variable {Q R : Type} [DecidableEq Q] {xs : List Q} {T : Table Q R} {rows : List R}
  {S : Support Q} {k n g p r : Nat}

omit [DecidableEq Q] in
theorem Represents.support_eq (h : Represents T rows xs S) : support T rows xs = S := by
  funext x
  apply propext
  rw [support,h x,indicator]
  by_cases e : S x <;> simp [e]

structure Setting where
  Query : Type
  eqQuery : DecidableEq Query
  menu : List Query
  changed : Query
  left : Support Query
  right : Support Query

namespace Setting

def Valid (u : Setting) (k n : Nat) : Prop :=
  letI := u.eqQuery
  Coordinates u.menu ∧ u.menu.length = k+2 ∧ 0 < n ∧
  ∃ (R : Type) (rows : List R) (T U : Table u.Query R),
    rows.length = n ∧ Represents T rows u.menu u.left ∧ Represents U rows u.menu u.right ∧
    Matched T U rows u.menu k ∧ (∀ i, i ≠ u.changed → T i = U i) ∧
    2 ∈ profile T rows (u.menu.erase u.changed) ∧ 2 ∈ profile U rows (u.menu.erase u.changed)

def Scores (u : Setting) (k p r a b : Nat) : Prop :=
  letI := u.eqQuery
  Maximum u.menu (k+1) (weighted u.menu u.left p r) a ∧
  Maximum u.menu (k+1) (weighted u.menu u.right p r) b

variable {u : Setting} {a b : Nat}

theorem Valid.data (h : u.Valid k n) :
    letI := u.eqQuery
    Marginals u.menu u.left u.right u.changed ∧ size u.menu u.left = n := by
  letI := u.eqQuery
  obtain ⟨c,len,_,R,rows,T,U,eq,hl,hr,v,old,tie,_⟩ := h
  have m := matched_marginals c len v (hl.full c) (hr.full c) old tie
  rw [hl.support_eq,hr.support_eq] at m
  exact ⟨m,(hl.size_eq c).trans eq⟩

theorem Valid.row_count (h : u.Valid k n) : n ≤ 2^(k+2) := by
  letI := u.eqQuery
  rw [← h.data.2,← h.2.1,← cube_length u.menu]
  exact count_bound _ _

theorem scores_exist (u : Setting) (k p r : Nat) : ∃ a b, u.Scores k p r a b := by
  letI := u.eqQuery
  obtain ⟨x,hx⟩ := weighted_exists u.menu u.left (k+1) p r
  obtain ⟨y,hy⟩ := weighted_exists u.menu u.right (k+1) p r
  exact ⟨x,y,hx,hy⟩

theorem weighted_clean (xs : List Q) (S : Support Q) : weighted xs S 1 0 = clean xs S := by
  funext t
  simp [weighted]

theorem Scores.clean (h : u.Scores k 1 0 a b) :
    letI := u.eqQuery
    Maximum u.menu (k+1) (Robust.clean u.menu u.left) a ∧
    Maximum u.menu (k+1) (Robust.clean u.menu u.right) b := by
  letI := u.eqQuery
  unfold Scores at h
  rw [weighted_clean,weighted_clean] at h
  exact h

theorem Valid.gap (h : u.Valid k n) (hk : 2 ≤ k) (cl : u.Scores k 1 0 a b) :
    (k+1+3)*distance a b ≤ k*n := by
  letI := u.eqQuery
  have len := h.2.1
  obtain ⟨m,sz⟩ := h.data
  have he := clean_bound m h.1 (by omega) len cl.clean.1 cl.clean.2
  rw [sz] at he
  exact he

theorem Valid.scale (h : u.Valid k n) (hk : 2 ≤ k) (cl : u.Scores k 1 0 a b)
    {x y : Nat} (w : u.Scores k p r x y) : distance x y = (p+r)*distance a b := by
  letI := u.eqQuery
  have len := h.2.1
  exact weighted_gap h.data.1 h.1 (by omega) len p r cl.clean.1 cl.clean.2 w.1 w.2

end Setting

def Realized (k p r n g : Nat) : Prop :=
  ∃ (u : Setting) (a b : Nat), u.Valid k n ∧ u.Scores k p r a b ∧ g = distance a b

def Greatest (k p r n g : Nat) : Prop :=
  Realized k p r n g ∧ ∀ m h, Realized k p r m h → n*h ≤ m*g

theorem Realized.row_count (h : Realized k p r n g) : 0 < n ∧ n ≤ 2^(k+2) := by
  obtain ⟨u,_,_,v,_,_⟩ := h
  exact ⟨v.2.2.1,v.row_count⟩

theorem Realized.bound (h : Realized k 1 0 n g) (hk : 2 ≤ k) : (k+1+3)*g ≤ k*n := by
  obtain ⟨u,a,b,v,s,rfl⟩ := h
  exact v.gap hk s

theorem Realized.le (h : Realized k 1 0 n g) (hk : 2 ≤ k) : g ≤ n := by
  apply Nat.le_of_mul_le_mul_left _ (show 0 < k+1+3 by omega)
  exact Nat.le_trans (h.bound hk) (Nat.mul_le_mul_right _ (by omega))

theorem Realized.scale (h : Realized k 1 0 n g) (hk : 2 ≤ k) (p r : Nat) :
    Realized k p r n ((p+r)*g) := by
  obtain ⟨u,a,b,v,s,rfl⟩ := h
  obtain ⟨x,y,w⟩ := u.scores_exist k p r
  exact ⟨u,x,y,v,w,(v.scale hk s w).symm⟩

theorem Realized.unscale (h : Realized k p r n g) (hk : 2 ≤ k) :
    ∃ s, Realized k 1 0 n s ∧ g = (p+r)*s := by
  obtain ⟨u,x,y,v,w,rfl⟩ := h
  obtain ⟨a,b,s⟩ := u.scores_exist k 1 0
  exact ⟨_,⟨u,a,b,v,s,rfl⟩,v.scale hk s w⟩

theorem Greatest.scale (h : Greatest k 1 0 n g) (hk : 2 ≤ k) (p r : Nat) :
    Greatest k p r n ((p+r)*g) := by
  refine ⟨h.1.scale hk p r,?_⟩
  intro m a ha
  obtain ⟨s,hs,rfl⟩ := ha.unscale hk
  rw [Nat.mul_left_comm n,Nat.mul_left_comm m]
  exact Nat.mul_le_mul_left _ (h.2 _ _ hs)

theorem Greatest.attenuation (h : Greatest k 1 0 n g) (hk : 2 ≤ k)
    (e d : Nat) (he : e ≤ d) (hd : 0 < d) :
    0 < (k+2)*d ∧ (k+2)*(d-e)+(k+2)*e = (k+2)*d ∧
    Greatest k ((k+2)*(d-e)) e n (((k+2)*d-(k+1)*e)*g) := by
  have heq : (k+2)*(d-e)+(k+2)*e = (k+2)*d := by rw [← Nat.mul_add,Nat.sub_add_cancel he]
  refine ⟨Nat.mul_pos (by omega) hd,heq,?_⟩
  rw [Nat.succ_mul (k+1) e] at heq
  rw [show (k+2)*d-(k+1)*e = (k+2)*(d-e)+e by omega]
  exact h.scale hk _ _

theorem Separation.realized (h : Separation k n g) (hn : 0 < n) : Realized k 1 0 n g := by
  obtain ⟨f,j,rs,M,c,len,⟨⟨rows,num,a⟩,l,r⟩,_⟩ := h
  let u : Setting := ⟨Fin (k+2),inferInstance,f::j::rs,j,
    Mask.arm rs M f j false,Mask.arm rs M f j true⟩
  have v : u.Valid k n := by
    rw [len] at a
    exact ⟨c,by simp [u,len],hn,Word (Fin (k+2)),rows,_,_,num,a.left,a.right,a.same,
      a.shared,a.oldLeft,a.oldRight⟩
  rw [len] at l r
  refine ⟨u,g,0,v,?_,by simp [distance]⟩
  have hl := l.weights 1 0
  have hr := r.weights 1 0
  simp only [Nat.add_zero,Nat.one_mul] at hl hr
  exact ⟨hl,hr⟩

end ProbeFork.Robust
