import Policy
import RowsSeed
import RowsStages
import RowsLimit

/-!
The pair with 26 seed rows separates the best openings even if the
selector receives the named success sets of every fixed design at the
root. Later observations use Policy.Follows. They do not include the
identities of current survivors or the branch's named success sets.
-/

namespace ProbeFork.Rows.Opening

open Tree

def advice {Q R : Type} (T : Table Q R) (rs : List R) (menu : List Q) :
    List Q → R → Prop :=
  fun qs x => qs.Sublist menu ∧ x ∈ rs ∧ Isolates T rs qs x

theorem same_advice {Q R : Type} {T U : Table Q R} {rs : List R} {menu : List Q}
    (hn : Named T U rs menu) : advice T rs menu = advice U rs menu := by
  funext qs x
  apply propext
  exact ⟨fun h => ⟨h.1,h.2.1,(hn qs h.1 x h.2.1).mp h.2.2⟩,
    fun h => ⟨h.1,h.2.1,(hn qs h.1 x h.2.1).mpr h.2.2⟩⟩

abbrev seed := twentySix.pair

theorem hierarchy (d : Nat) :
    Meets (seed.stage d) (d+2) (2^d*26) (2^d*4) (2^d*4) (2^d*2) := by
  rw [Nat.add_comm d 2]
  exact iterate named26 d

theorem restrictions (d : Nat) :
    let p := seed.stage d
    letI := p.eqQuery
    let menu := p.special :: p.old
    BeforePaid p.left p.right p.rows p.rows menu (seed.original d) d ∧
    Limit p.left p.right p.rows p.rows menu (seed.original d) 7 d := by
  induction d with
  | zero =>
    have seedMatch : Matched (twentySix.read true) (twentySix.read false)
        (List.range 26) six 2 := (show Witness (twentySix.read true) (twentySix.read false)
        (List.range 26) oldSix 5 2 26 4 4 2 from named26).matched
    have cap : ∀ q ∈ six,
        forced (twentySix.read true) (List.range 26) six 2 q +
        forced (twentySix.read false) (List.range 26) six 2 q ≤ 7 := by
      decide +kernel
    exact ⟨⟨seedMatch,fun q hq => Nat.le_trans (cap q hq) (by decide)⟩,cap⟩
  | succ d ih =>
    letI := (seed.stage d).eqQuery
    have w := hierarchy d
    have fresh := (List.nodup_cons.mp w.probes).1
    have sub := seed.original_sublist d
    have size : (seed.stage d).old.length = (seed.original d).length+d := by
      have dim := w.width
      rw [List.length_cons] at dim
      rw [Pair.original_length]
      change _ = 5+d
      omega
    exact ⟨BeforePaid.step ih.1 fresh sub size w.shared,
      Limit.extend ih.2 fresh sub size w.shared⟩

/-- The policy can be chosen as a function of the entire root advice.
The order of answer labels seen after each free share decreases by one. -/
theorem policy_limit (d : Nat) :
    let p := seed.stage d
    letI := p.eqQuery
    let m := p.special :: p.old
    ∀ (selector : (List p.Query → p.Row → Prop) → Rule p.Query)
      (t u : Tree p.Query),
      Fits m (d+3) t → Fits m (d+3) u →
      Follows (selector (advice p.left p.rows m)) p.left p.rows m (seed.original d) [] d t →
      Follows (selector (advice p.right p.rows m)) p.right p.rows m (seed.original d) [] d u →
      score p.left p.rows t + score p.right p.rows u ≤ 2^d*7 := by
  letI := (seed.stage d).eqQuery
  dsimp only
  intro selector t u ht hu a b
  rw [same_advice (hierarchy d).named] at a
  obtain ⟨views,cap⟩ := restrictions d
  exact cap.bound (by decide) ht hu (views.common ht hu a b)

def low (j : Nat) : Tree Nat := .ask j .stop .stop
def open0 : Tree Nat := .ask 0 (.ask 3 (low 1) (low 2)) (.ask 5 (low 2) (low 1))
def open1 : Tree Nat := .ask 1 (.ask 5 (low 0) (low 2)) (.ask 3 (low 0) (low 2))
def common22 : Tree Nat := .ask 5 (.ask 2 .stop (low 3)) (.ask 1 (low 0) (low 4))

theorem twentySix_sharp (d : Nat) :
    seed.Attains d (2^d*3) (2^d*4) ∧ seed.Attains d (2^d*4) (2^d*3) := by
  have h0 : Fits six 3 open0 := by
    repeat' first | apply Fits.ask | exact Fits.stop | decide
  have h1 : Fits six 3 open1 := by
    repeat' first | apply Fits.ask | exact Fits.stop | decide
  have yes : seed.Attains 0 3 4 := ⟨open0,h0,.paid (.inr rfl),rfl,rfl⟩
  have no : seed.Attains 0 4 3 := ⟨open1,h1,.paid (.inr rfl),rfl,rfl⟩
  have fresh := fresh_stage (p := seed) (by change 5 ∉ oldSix; decide)
  exact ⟨yes.iterate fresh d,no.iterate fresh d⟩

theorem common22_optimal (d : Nat) :
    twentyTwo.pair.Attains d (2^d*4) (2^d*3) := by
  have fit : Fits six 3 common22 := by
    repeat' first | apply Fits.ask | exact Fits.stop | decide
  have seed : twentyTwo.pair.Attains 0 4 3 := ⟨common22,fit,.paid (.inr rfl),rfl,rfl⟩
  exact seed.iterate (fresh_stage (by change 5 ∉ oldSix; decide)) d

/-- Uniform finite mixtures may repeat plans. The separate optima total
eight units of 2^d, and a common opening costs at least one such unit. -/
theorem mixture_bound (d : Nat) :
    let p := seed.stage d
    letI := p.eqQuery
    let m := p.special :: p.old
    ∀ plans : List (Tree p.Query × Tree p.Query),
      (∀ z ∈ plans, Fits m (d+3) z.1 ∧ Fits m (d+3) z.2 ∧
        CommonUntilPaid (seed.original d) d z.1 z.2) →
      (plans.map fun z => score p.left p.rows z.1 + score p.right p.rows z.2).sum +
        2^d * plans.length ≤ (2^d*4 + 2^d*4) * plans.length := by
  letI := (seed.stage d).eqQuery
  dsimp only
  intro plans h
  induction plans with
  | nil => simp
  | cons z zs ih =>
    obtain ⟨ht,hu,hc⟩ := h z List.mem_cons_self
    have hz := (restrictions d).2.bound (by decide) ht hu hc
    have hzs := ih (fun z' hm => h z' (List.mem_cons_of_mem _ hm))
    rw [List.map_cons,List.sum_cons,List.length_cons,Nat.mul_succ (2^d) zs.length,
      Nat.mul_succ (2^d*4 + 2^d*4) zs.length]
    omega

end ProbeFork.Rows.Opening
