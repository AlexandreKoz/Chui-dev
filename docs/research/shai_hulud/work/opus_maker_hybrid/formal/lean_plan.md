# Lean 4 formalization plan — NOT COMPILED

**Status: no machine-checked proof exists.** No Lean toolchain is installed here; the smallest official one
(`lean-4.x-linux.tar.zst`) is a 265 MB download, and Mathlib's cache is several GB more. The mission forbids large
dependency downloads without the owner's authorization, so nothing was installed. The code below has never been
seen by a compiler; treat every line as a statement of intent.

## Chosen theorems

**T1 (ownership invariance).** For a finite label type, weights m, any observable g into an additive commutative group,
and R ⊆ A: the weighted sum over sheet-owned plus released labels does not change when R moves from one owner to
the other. This is Theorem 1(i) of `research/maker_hybrid_math.md`; mass, momentum, kinetic energy and the deposit on
each grid node are the instances g = 1, p, |p|²/2, W_j(x).

*Human proof.* Σ_{A\R} + Σ_{D∪R} = Σ_{A\R} + Σ_D + Σ_R (R ∩ D = ∅ since D ∩ A = ∅) = Σ_A + Σ_D. ∎

**T2 (event-defect recurrence).** Let e, s, ω, L ≥ 0 be real sequences with e(n+1) ≤ (1 + L n)(e n + ω n) + s n. Then
e(N) ≤ Σ over n<N of (Π_{n<m<N}(1+L m)) ((1+L n) ω n + s n) + (Π_{m<N}(1+L m)) e 0.

*Human proof.* Induction on N. N = 0: equality. Step: insert the hypothesis for e(N) in e(N+1) ≤ (1+L N)(e N + ω N) + s N; the
factor 1+L N ≥ 0 multiplies every product, extending its range from m<N to m<N+1; the new terms are the summand n = N,
whose product is empty. ∎  (ω n = 0 for same-lattice release; the 2x2 version (★) follows with the norm |x| + |p| and
L = max(τ, κ(Λ+M)) + τκ(Λ+M).)

## Draft (uncompiled)

```lean
import Mathlib.Algebra.BigOperators.Group.Finset.Basic
import Mathlib.Algebra.BigOperators.Ring.Finset
import Mathlib.Tactic

open Finset

theorem ownership_invariance {ι M : Type*} [DecidableEq ι] [AddCommMonoid M]
    (A D R : Finset ι) (hR : R ⊆ A) (hAD : Disjoint A D) (f : ι → M) :
    (∑ s ∈ A \ R, f s) + ∑ s ∈ D ∪ R, f s = (∑ s ∈ A, f s) + ∑ s ∈ D, f s := by
  have h : Disjoint D R := (hAD.mono_left hR).symm
  rw [sum_union h, ← sum_sdiff hR]
  abel

theorem event_recurrence (e s w L : ℕ → ℝ) (hL : ∀ n, 0 ≤ L n)
    (h : ∀ n, e (n + 1) ≤ (1 + L n) * (e n + w n) + s n) (N : ℕ) :
    e N ≤ (∏ m ∈ range N, (1 + L m)) * e 0
      + ∑ n ∈ range N, (∏ m ∈ Ico (n + 1) N, (1 + L m)) * ((1 + L n) * w n + s n) := by
  induction N with
  | zero => simp
  | succ N ih =>
    -- e (N+1) ≤ (1 + L N) * (e N + w N) + s N, insert ih, use mul_le_mul_of_nonneg_left,
    -- prod_range_succ, sum_range_succ, prod_Ico_succ_top, Ico_self, prod_empty, then ring_nf / linarith
    sorry_free_proof_to_be_written
```

(The last line is deliberately not Lean: the step has been proved by hand above, not in Lean.)

## Steps for whoever has a toolchain

1. `elan toolchain install leanprover/lean4:v4.15.0`; `lake new maker_formal math`; `lake exe cache get`.
2. Put T1 and T2 in `MakerFormal/Basic.lean`; `lake build`; `#print axioms ownership_invariance` must list only
   `propext, Classical.choice, Quot.sound`.
3. Then, in order of value: Lemma 3a (convex combination bound), Jensen step (1) of Lemma 3b on a finite grid, the symbol
   inequality 4 sin²(x/2) ≤ x². All are finite-dimensional. The weak-Vlasov statement is out of reach of a short project.

## What a certificate would not cover

Floating-point round-off, the correspondence between the Python/Numba kernels and T, 𝒢, a (only tested), the continuum PDE, the
effect of the policy, any performance number, and any claim of novelty.
