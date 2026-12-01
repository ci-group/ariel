# Pre-registered predictions — weight-space structure of the PPO actors

Written 2026-11-24, **before** computing any of the quantities below.
Data: 175 actors of the directed 200M capacity sweep (n ∈ {1,2,4,6,8} leg pairs,
A = 3n+2 actuators, linear + width {16,64,256} × depth {1,3}, 5 seeds), 34 param
snapshots each (snapshot 0 = init), on-policy probe states per n.

**Already seen (from weight_stats.py / cross_seed_similarity.py):** distance-from-init
curves, path straightness (0.18–0.34), consecutive-increment cosine, effective and
stable rank of final W, final ESD α (mean ≈ 2–3), per-layer width exponents of the
relative change (input −0.23, hidden +0.17, output ≈ 0), all cross-seed similarity
numbers. Predictions that depend on those are marked **[post-hoc]**; everything else is
blind: trajectory PCA, ΔW rank structure, per-entry displacement, α init→final,
spectral spikes, feature rank / dormancy over training.

---

## H1 — Training is mostly diffusion, with a weak drift
*Antognini & Sohl-Dickstein 2018: PCA of a high-dimensional random walk puts
6/(π²k²) of the variance in PC k (PC1 ≈ 61 %), with cosine-shaped projections, and
neural-network training trajectories look strikingly similar.*

Null models, computed per run: (i) iid isotropic random walk; (ii) a random walk with
the run's own observed step norms but independent directions.

- **P1a** Every run's trajectory PC1 exceeds the step-matched null (ii) — there is drift.
- **P1b** But trajectories are far from ballistic: PC1 ∈ [0.60, 0.85] for ≥ 90 % of runs.
- **P1c** Late-training growth exponent γ (‖θ_t−θ_0‖ ∝ t^γ, second half of training)
  lies in [0.2, 0.6] — sub-ballistic (γ = 1) and around diffusive (γ = 0.5). **[post-hoc]**
- **P1d** Increment cosines at lag ≥ 2 are small and positive (0 < mean < 0.2): a weak,
  persistent drift direction under the noise.

## H2 — The learned change ΔW = W_T − W_0 is low-rank, and its rank is set by the task, not the width
*Li et al. 2018 (intrinsic dimension); Gur-Ari et al. 2018 (gradient descent happens in a tiny
subspace); Aghajanyan et al. 2021 and Hu et al. 2022 (low-rank adaptation).
Mechanism: per-sample gradients of a layer are rank-1 outer products, and the
back-propagated error lives in the image of the 2A-dimensional output.*

Significant directions k_sig = number of singular values of ΔW above the largest
singular value of entry-shuffled ΔW (same entries, structure destroyed).

- **P2a** k_sig / min(fan_in, fan_out) < 0.25 for input and hidden layers with width ≥ 64.
- **P2b** In hidden→hidden layers (depth 3), k_sig grows with A (log-log slope 0.5–1.2)
  and is roughly width-independent (|slope| < 0.3).
- **P2c** k_sig ≤ 2A (the policy-output dimension) in ≥ 80 % of hidden layers.

## H3 — Adam moves every entry by about the same amount
*Kingma & Ba 2015; Balles & Hennig 2018 (Adam ≈ sign descent with variance adaptation);
Yang & Hu 2021 (Tensor Programs IV / μP: under standard parametrisation + Adam the
per-entry update scale is width-independent while LeCun init entries scale ∝ fan_in^−½).*

Model M_adam: RMS entry displacement δ = ‖ΔW‖_F/√(#entries) is one global constant, so
relative change ‖ΔW‖/‖W_0‖ ∝ √fan_in → width exponents β_in = 0, β_hidden = β_out = +0.5.
Competing model M_rel: every layer changes by the same *fraction* (β = 0 everywhere).
Alternative M_snr: per-entry gradient signal-to-noise falls as fan_in grows, so δ ∝ fan_in^−κ.

- **P3a** M_adam explains log relative change better than M_rel (higher R²).
- **P3b** δ is *not* constant: it falls with fan_in (κ > 0), because wider layers spread the
  same gradient signal over more entries and Adam's noisy, sign-like steps partly cancel.
  The hidden-layer exponent +0.17 already measured implies κ ≈ 0.3. **[post-hoc]**

## H4 — Heavy-tailed self-regularisation
*Martin & Mahoney 2021: training moves the singular-value spectrum away from the
Marchenko–Pastur bulk of a random matrix: spikes separate, the tail becomes heavy, and the
power-law exponent α falls (well-trained layers 2 ≲ α ≲ 6). Martin, Peng & Mahoney 2021:
lower α ↔ better models.*

- **P4a** α_final < α_init for ≥ 90 % of layers with min dim ≥ 64.
- **P4b** Every trained layer has ≥ 1 spike above its entry-shuffled bulk; init layers have ~0.
- **P4c** Spikes in W_T track the signal in ΔW: Spearman(spikes(W_T), k_sig(ΔW)) > 0.5.
- **P4d** Within a cell (seed-to-seed), α does **not** predict score (|ρ| < 0.2) —
  contrary to the cross-model claim. **[post-hoc: final α within-cell ρ was −0.09]**

## H5 — PPO actor representations lose rank during training
*Kumar et al. 2021 (implicit under-parameterisation, srank), Lyle et al. 2022 (capacity loss),
Sokar et al. 2023 (dormant neurons), Moalla et al. 2024 (representation collapse in PPO
actors, linked to trust-region failure).*

Last hidden layer on on-policy probe states: srank_δ=0.01 / width; τ-dormant units (τ = 0.1).

- **P5a** srank/width at the end is lower than early in training (snapshot 1) in ≥ 80 % of runs.
- **P5b** With swish (non-zero gradient everywhere) dormant units stay rare: < 5 % at the end
  in ≥ 90 % of runs.
- **P5c** Within a cell, final srank is positively related to score (ρ > 0, p < 0.05).

## H6 — Convergent learning, permutation symmetry **[post-hoc, re-scored against the init baseline]**
*Li et al. 2016 (convergent learning), Kornblith et al. 2019 (CKA: wider nets and earlier
layers more similar), Entezari et al. 2022 / Ainsworth et al. 2023 (after permutation
alignment, wider nets fall into one basin).*

- **P6a** Training raises cross-seed CKA *above the init baseline* more for wider nets.
- **P6b** Permutation alignment removes more of the seed-to-seed weight distance (relative to
  init) for wider nets.
- **P6c** The first hidden layer is more similar across seeds than the last.
