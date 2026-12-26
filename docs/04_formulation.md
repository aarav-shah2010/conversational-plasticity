# Mathematical formulation

## Setting
A frozen slow network θ reads one utterance u_t at a time; context is cleared after each. It emits unit vectors: a write key k_t, a value v_t, and for a question a query key q.
Features φ: S^{47} → R^D are random Fourier features with φ(k)·φ(k') ≈ κ(k,k') = exp(-β(1 - k·k')). D (capacity) is chosen at deployment, independent of training.
Persistent state is fixed-size: W ∈ R^{dv×D} (beliefs), P ∈ R^{D×D} (posterior covariance), A ∈ R^{S×D} (authors), and per-speaker counts (a_s, b_s).

## Objective for θ (meta-training)
min_θ E_session Σ_j CE( f_θ(q_j, m_j, c_j), y_j ) + CE_context + 0.3·InfoNCE(q, k)
with the closed-form read  m = κ(q,K)(K_KK + R)^{-1} V,  c = κ(q,K)(K_KK + R)^{-1} κ(K,q).
R_ii = r = 0.05, or 10^4 for a statement that was later corrected, which removes it from the posterior mean. Gradients flow through the solve.

## Write (deployment, no gradients)
Uncertainty  S = φᵀPφ ∈ (0,1];  innovation  e = v - Wφ;  gain  g = Pφ/(S + r).
    W ← W + e gᵀ,   P ← P - g (Pφ)ᵀ.
This equals batch ridge regression over all writes (tested in tests/test_core.py). It is standard RLS; **not claimed as new**.

S and |e|² separate three situations that surprise alone merges:
    S large              → nothing known here          → write
    S small, |e|² small  → already known               → confirm
    S small, |e|² large  → contradicts a held belief   → adjudicate

## Provenance and adjudication (candidate contribution)
A is written with the same gain and one-hot speaker targets, so b = norm(Aφ)₊ reads out *who* a belief came from.
Let ρ_s = a_s/(a_s+b_s) be the estimated chance that speaker s is wrong, ρ_b = Σ_s b_s ρ_s, h a change hazard. For claimant a in a conflict:
    π(a wrong) ∝ ρ_a(1-ρ_b);  π(b wrong) ∝ ρ_b(1-ρ_a);  π(changed) ∝ h(1-ρ_a)(1-ρ_b);  π(both wrong) ∝ ρ_a ρ_b.
Accept if π(b wrong) + π(changed) + ½π(both) > ½. The same π are soft counts that update (a_s, b_s) for **both** parties, i.e. one online EM step of a Dawid-Skene-type model
with a change hazard. A speaker revising their own statement is always accepted.

## Key-local re-opening
RLS is nearly rigid once S ≪ r. On acceptance, with u = Pφ/S (so uᵀφ = 1):  P ← P + (1 - S) u uᵀ,
which restores φᵀPφ = 1 and moves variance only along the contradicted key.

## Cost and identifiability
Write O(D²), read O(D·dv), storage D² + D(dv + S) numbers regardless of stream length. Dense P is the scaling bottleneck.
Trust is identifiable only if speakers overlap on keys; and only up to a label flip, broken by the prior ρ₀ = 0.25 (speakers are assumed mostly right).
Coordinated liars who form a majority *per key* are therefore not detectable by this or any overlap-based method.
