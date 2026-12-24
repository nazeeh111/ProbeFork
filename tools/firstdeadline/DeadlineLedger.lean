import DeadlineCharge
import DeadlineBits

/-!
Keep the following counts for a subtree.

* n is the reference population, K the number of possible prefixes.
* a, b, c are the T, U and complemented U optima on the three survivor lists.
* l losing prefixes each use at least four rows. The remaining h prefixes
  have f changed and u unchanged rows.

The two comparison optima enter the induction only through lower bounds.
-/

namespace ProbeFork.Deadline

structure Account (n K a b c l h f u : Nat) : Prop where
  slots : l + h = K
  population : 4*l + f + u ≤ n
  direct : a ≤ b + l
  reversed : a ≤ c + u
  covered : h ≤ f
  extra : 0 < u → h < f
  leaves : a + ones h ≤ c + 2*h
  changed : a + ones h ≤ c + f

def Certificate (n K a b c : Nat) : Prop :=
  ∃ l h f u, Account n K a b c l h f u

variable {n K a b c : Nat}

theorem Certificate.loss (size : 4 ≤ n) (one : a = 1) (zero : b = 0) (pay : 1 ≤ c) :
    Certificate n 1 a b c := by
  refine ⟨1,0,0,0,?_⟩
  have := ones_zero
  constructor <;> omega

/-- Each complete offshoot contributes at least one unit of slack in both
comparisons. If a leaf is lost, use the charge. If all leaves succeed,
then all rows are certified, so u < f and replay suffices. -/
theorem Certificate.sibling {f u : Nat}
    (mass : n = f+u) (noLoss : a ≤ b) (replay : a ≤ c+u)
    (room : a ≤ 2*K) (all : a = 2*K → n = 2*K)
    (paid : Charge K f u c) (power : ones K = 1) :
    Certificate n K a b c := by
  obtain ⟨covered,strict,recovered⟩ := paid
  have nonempty := ones_le K
  have slack : a + 1 ≤ c + 2*K ∧ a + 1 ≤ c + f := by
    by_cases sat : a = 2*K
    · have := all sat
      omega
    · omega
  refine ⟨0,K,f,u,?_⟩
  constructor <;> omega

theorem Certificate.join {n₀ n₁ K₀ K₁ a₀ a₁ b₀ b₁ c₀ c₁ : Nat}
    (l : Certificate n₀ K₀ a₀ b₀ c₀) (r : Certificate n₁ K₁ a₁ b₁ c₁)
    (topB : b₀ + b₁ ≤ b) (topC : c₀ + c₁ ≤ c) :
    Certificate (n₀+n₁) (K₀+K₁) (a₀+a₁) b c := by
  obtain ⟨l₀,h₀,f₀,u₀,⟨_,_,_,_,_,_,_,_⟩⟩ := l
  obtain ⟨l₁,h₁,f₁,u₁,⟨_,_,_,_,_,_,_,_⟩⟩ := r
  have := ones_add h₀ h₁
  refine ⟨l₀+l₁,h₀+h₁,f₀+f₁,u₀+u₁,?_⟩
  constructor <;> omega

/-- At the root the two comparison values coincide. A positive gap implies
u ≥ g and f > h. Converting the binary digit count from h = K-l to K-g
costs at most l-g, already covered by the l losing prefixes. -/
theorem Certificate.bounds {g : Nat} (proof : Certificate n K a b b)
    (pos : 0 < g) (gap : a = b+g) :
    K + 4*g < n ∧ 3*g + ones (K-g) ≤ 2*K ∧ 6*g + ones (K-g) ≤ n := by
  obtain ⟨l,h,f,u,⟨slots,size,direct,rev,_,extra,leaves,changed⟩⟩ := proof
  have more := extra (by omega)
  have bits := ones_add h (l-g)
  have cost := ones_le (l-g)
  rw [show K-g = h+(l-g) by omega]
  omega

end ProbeFork.Deadline
