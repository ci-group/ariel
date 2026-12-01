# What does PPO write into its actor's weights?

Hypothesis tests on the weight space of 175 PPO actors from the directed 200M capacity sweep (insect_n with n ∈ {1, 2, 4, 6, 8} leg pairs, A = 3n+2 actuators; linear and width {16, 64, 256} × depth {1, 3} actors; 5 seeds per cell; 34 parameter snapshots per run).

The predictions were written **before** the quantities were computed ([predictions.md](predictions.md)); predictions informed by earlier exploratory analyses are marked there as post-hoc. Each prediction is scored mechanically in [scorecard.md](scorecard.md), and all numbers are in [stats.txt](stats.txt). Code: [weight_hypotheses.py](../weight_hypotheses.py), on top of [weight_stats.py](../weight_stats.py), [collect_probe_states.py](../collect_probe_states.py) and [cross_seed_similarity.py](../cross_seed_similarity.py).

**9 of 19 predictions passed.** The failures were the most informative part. Together they point to one picture, stated in the summary below.

---

## Summary: each trained layer is a small signal on top of a large random walk

For every layer, the learned change splits into two parts:

$$W_T \;=\; W_0 \;+\; \underbrace{S}_{\text{low-rank signal}} \;+\; \underbrace{N}_{\text{diffusion bulk}}$$

- **S, the signal:** 1–5 directions per layer, about 23 % of ‖ΔW‖² on average. It produces the spikes in the singular-value spectrum, and its size depends on width, not on the task's action dimension.
- **N, the diffusion bulk:** about 77 % of ‖ΔW‖². It has the spectrum of an entry-shuffled matrix (random-matrix-like), it differs from seed to seed, and it makes up most of the distance the weights travel.

This decomposition was not pre-registered; it was formulated after seeing the H1–H4 results and checked post hoc (section H7). It explains, in one go:

- why the training trajectory looks like a random walk with a weak drift (H1);
- why ΔW is low-rank, yet its 90 %-energy rank is close to that of a shuffled matrix (H2);
- why heavy tails and spikes appear, and why the spikes match the update's signal directions (H4);
- why wider actors become *less* similar across seeds after training (H6);
- why weight-level metrics don't predict a seed's score but function-level agreement does. Weight-level metrics are dominated by N; the policy lives in S.

This fits the observation by Ilyas et al. (2020) that PPO's gradient estimates are only weakly correlated with the true gradient: most of each step is noise.

---

## H1: The trajectory is a random walk with a weak drift

![H1](h1_trajectory.png)

**Hypothesis.** Antognini & Sohl-Dickstein (2018) show that PCA of an isotropic random walk puts 6/(π²k²) of the variance in PC k (PC1 ≈ 61 %), with projections shaped like cos(kπt/T). They also note that neural-network training trajectories look very similar. I compared each run against two nulls: the iid random walk, and a walk with the run's own step sizes but independent directions.

**Result.**
- **The PCA spectrum is almost exactly the random-walk one** (panel a). PC1–4 explain 0.68 / 0.15 / 0.06 / 0.03, against 0.61 / 0.15 / 0.07 / 0.04 for the iid walk.
- **The projections are cosines:** correlation 0.97 for PC1 and 0.87 for PC2.
- **There is a drift on top.** PC1 is above the step-matched null in all 150 MLP runs (panel b; Wilcoxon p ≈ 1e-29). Path straightness is 1.34× the null.
- **The 7 runs below the null are all linear policies.** Their γ is 0.09 and their lag ≥ 2 autocorrelation is about 0. They make a short initial move and then mostly wander.
- **The drift is weak and short-lived** (panel c). Successive increments are correlated at lag 1 (cos ≈ 0.3 for w16, about 0.01 for w256 d3), but the correlation falls to about 0.02 by lag 2.
- **Growth is sub-diffusive overall** (panel d): ‖θ_t − θ_0‖ ∝ t^γ with median γ = 0.30. w256 d3 comes closest to pure diffusion (γ = 0.46) and has almost uncorrelated increments.
- **Interpretation:** the large displacement of w256 d3 found earlier (1.5–1.6× its initial norm) is mostly diffusion, not learning.

**Scorecard.**
- **P1a FAIL:** only because of the linear runs.
- **P1b FAIL:** 157/175 runs in range, one short of the 90 % threshold.
- **P1c FAIL:** γ is lower than predicted for small and linear nets.
- **P1d PASS:** weak positive autocorrelation at lag ≥ 2.

## H2: ΔW is low-rank, and its rank follows width, not the task

![H2](h2_update_rank.png)

**Hypothesis.** Low intrinsic dimension (Li et al. 2018), gradient descent confined to a tiny subspace (Gur-Ari et al. 2018) and low-rank adaptation (Aghajanyan et al. 2021; Hu et al. 2022) all predict a low-rank update. Since gradients are back-propagated through a 2A-dimensional output, I predicted the rank would grow with A and stay roughly constant across widths.

**Result.**
- **Very few significant directions.** k_sig counts singular values of ΔW above the largest singular value of entry-shuffled ΔW. It is tiny: median k_sig/min dim = 0.037, so a w256 hidden layer has about 4 of 256 directions.
- **The rank does not grow with the task.** Slope on A is +0.01 ± 0.16, so an n=8 actor (26 joints) learns as many directions as an n=1 actor (5 joints).
- **The rank grows with width instead** (slope +0.33 ± 0.09).
- **Part of that width trend may be detection power.** In larger matrices, weaker spikes clear the random bulk (the BBP transition; Benaych-Georges & Nadakuditi 2011), so this slope is an upper bound on any real width effect.
- **Panel a shows the signal-plus-bulk structure directly:** a few singular values stand above the shuffled spectrum, and the rest follows it closely.

**Scorecard.**
- **P2a PASS:** low rank.
- **P2b FAIL:** the rank follows width, not A.
- **P2c PASS:** k_sig ≤ 2A, but trivially, since k_sig is so small.

## H3: Every layer moves by about the same fraction of its initial norm, not the same amount per weight

![H3](h3_displacement.png)

**Hypothesis.** Adam normalises each parameter's step (Kingma & Ba 2015). Under standard parametrisation, the per-entry update scale is then independent of width, while LeCun-initialised entries scale as fan_in^−½ (Yang & Hu 2021). If every entry moved by one global δ, relative change would grow as √fan_in. That model, M_adam, predicts that wide hidden and output layers move much more, relative to their init, than input layers.

**Result.**
- **M_adam fails badly:** R² = −3.2 on log relative change (panel a). It does worse than predicting a constant.
- **The per-entry displacement shrinks with fan-in** (panel c): δ ∝ fan_in^−0.41±0.02, almost the fan_in^−0.5 scale of the initialisation itself.
- **As a result, relative change is nearly flat:** about 1.2–1.4× the initial norm in every layer role and at every width.
- **Interpretation:** this matches the variance-adaptation reading of Adam (Balles & Hennig 2018). The step shrinks when an entry's gradient signal-to-noise ratio is low, and wider layers spread the same signal over more entries.
- **What remains of M_adam** is the earlier finding that wide hidden layers move slightly more (β = +0.17).

**Scorecard.**
- **P3a FAIL:** M_adam has negative R².
- **P3b PASS:** κ = 0.41 > 0 (post-hoc).

## H4: Training produces heavy tails and spikes, but they don't rank seeds

![H4](h4_spectra.png)

**Hypothesis.** Martin & Mahoney (2021) describe heavy-tailed self-regularisation. Training moves the singular-value spectrum (ESD) of a layer away from the Marchenko–Pastur bulk of a random matrix: spikes separate and the power-law exponent α falls into roughly 2–6. Martin, Peng & Mahoney (2021) further report that lower α goes with better models.

**Result.**
- **α falls in every eligible layer:** all 140 layers with min dim ≥ 64, from 6.7 at init to 2.6 after training (panel a).
- **Most trained layers have spikes:** 91 % have at least one singular value above the shuffled bulk. At init the mean count is 0.2.
- **The spikes are the learned signal:** their count tracks k_sig(ΔW) with ρ = 0.84 (panel b). These layers fit the "bulk + spikes" picture: S produces the spikes, while N widens the bulk without structure.
- **α does not rank seeds.** Within a cell, α is unrelated to score (ρ = −0.09, p = 0.52). The cross-model link between α and quality does not hold between seeds of the same architecture.
- **Caveat:** α fits on 64–256-dimensional matrices are noisy (power-law fit following Clauset et al. 2009).

**Scorecard.**
- **P4a PASS.**
- **P4b FAIL:** 91 % of trained layers have spikes, not all; the misses are mostly tiny w16 and output layers.
- **P4c PASS.**
- **P4d PASS.**

## H5: No collapse of the actor's representation; dimensionality dips early and recovers

![H5](h5_features.png)

**Hypothesis.** Several papers report shrinking representations in deep RL:
- implicit under-parameterisation and falling feature rank (srank; Kumar et al. 2021);
- capacity loss (Lyle et al. 2022);
- dormant neurons (Sokar et al. 2023);
- representation collapse in PPO actors specifically (Moalla et al. 2024).

I measured the last hidden layer on on-policy states: srank (δ = 0.01) divided by width, and the fraction of τ-dormant units (τ = 0.1).

**Result.**
- **The rank comes back.** srank/width goes 0.97 at init → 0.94 at the first snapshot → 0.97 at the end. Only 10 % of runs end below their early value.
- **Narrow deep nets compress early.** w16 d3 and w64 d3 dip within the first ~20M steps, and up to 22 % of w16 d3's units go briefly dormant. They recover by about 50M steps.
- **Dormant units are rare at the end:** 0.1 % on average.
- **Final srank does not predict score within a cell** (ρ = +0.03).
- **Interpretation:** in this setup there is a transient early compression followed by re-expansion, not progressive collapse. Moalla et al. see collapse over much longer training and with more optimisation epochs per batch. Ours has 4 epochs, an entropy bonus, observation normalisation and swish activations.
- **Caveat:** the probe states were collected by the final policies. Early snapshots are probed on states they wouldn't visit themselves.

**Scorecard.**
- **P5a FAIL:** no rank decrease.
- **P5b PASS:** dormant units stay rare.
- **P5c FAIL:** no link between srank and score.

## H6: Wider actors converge less across seeds, the opposite of the supervised-learning findings

![H6](h6_convergence.png)

**Hypothesis.** Seeds of the same network should learn similar representations (Li et al. 2016). In supervised learning, wider networks are more similar by CKA (Kornblith et al. 2019) and, after permutation alignment, fall into one basin (Entezari et al. 2022; Ainsworth et al. 2023). I re-scored the cross-seed results against the init baseline: random wide networks already have high CKA with each other.

**Result.**
- **Training's added similarity shrinks with width.** The gain in last-layer CKA over init is +0.32 at w16, +0.20 at w64 and −0.04 at w256. Trained w256 actors are *less* alike than at initialisation.
- **The same holds for permutation alignment.** How much alignment reduces the seed-to-seed weight distance, beyond what it already did at init, falls with width (−0.019 per doubling, p ≈ 6e-7).
- **First layers are more similar than last layers,** as predicted (P6c PASS). But the init baseline shows the same ordering, and the gain over init is equal for h1 and h3 (+0.21 each). The layer ordering is inherited, not learned.
- **Interpretation through S + N:** the seed-specific diffusion N grows with the number of entries, while the shared signal S does not grow with the task. Wide PPO actors therefore end up more idiosyncratic.
- **Why this need not contradict the supervised results:** those studies use much less noisy SGD. PPO's gradient noise is large (Ilyas et al. 2020).

**Scorecard.**
- **P6a FAIL:** the CKA gain falls with width.
- **P6b FAIL:** the alignment benefit falls with width.
- **P6c PASS:** first layer more similar than last, though the ordering is inherited from init.

## H7 (post-hoc): How much of ΔW is signal?

Energy fraction of ΔW in its k_sig significant directions:

| layer role | w16 | w64 | w256 |
|---|---|---|---|
| input | 0.32 | 0.34 | 0.38 |
| hidden → hidden | 0.16 | 0.16 | 0.20 |
| output | 0.14 | 0.15 | 0.19 |

- **69 % of all layers carry less than 30 % signal energy.**
- **The input layer carries the most structure.** That fits the earlier finding that the actor relies heavily on a few observation groups: joint positions and the target.

## Patterns across seeds: what varies together within an architecture

![patterns](patterns.png)

I de-meaned every metric within its (n, width, depth) cell, so only seed-to-seed variation remains. Three nearly independent groups of metrics emerge:

| group | metrics | ρ within group | ρ with other groups |
|---|---|---|---|
| **drift** | PC1, PC1 − null, increment autocorrelation, straightness | 0.4–0.7 | below 0.3 |
| **magnitude** | relative change, δ | 0.81 | below 0.3 |
| **signal rank** | k_sig, signal energy | 0.83 | below 0.3 |

So how much a seed drifts, how far it moves and how many directions it learns are separate dimensions of variation between seeds. Seeds that move further end up with *lower* effective rank (ρ = −0.44 with δ). Their extra movement concentrates in a few directions.

**Only one metric predicts score after Holm correction:** the late growth exponent γ (ρ = −0.28, Holm p = 0.03). Seeds whose weights are still spreading outward in the second half of training score worse. Total movement leans the other way (ρ = +0.21, uncorrected p = 0.02). Good seeds move early and then settle; weak seeds keep wandering.

Together with the cross-seed result, this gives a consistent rule. Metrics dominated by N (norms, ranks, α) say almost nothing about a seed's quality. Dynamical metrics (γ) and function-level agreement with cell-mates (ρ = +0.40) do.

---

## What this predicts next (falsifiable)

1. **Removing N should not hurt the policy.** Replace each layer by W_0 + its top-k_sig SVD of ΔW and evaluate. If the score holds, the bulk is functionally inert.
2. **Averaging late snapshots should help.** Averaging snapshots over the second half (SWA; Izmailov et al. 2018) cancels diffusion. It should raise cross-seed CKA, and may raise score most for the high-γ seeds.
3. **Less noise should make wide actors converge.** A larger batch or smaller learning rate should shrink N, raise signal energy, and reverse the H6 width trend.

## Caveats

- **Pre-registration was partial.** H3b, P1c, P4d and H6 were informed by earlier exploratory results, and the S + N synthesis is post-hoc.
- **Single-layer metrics are noisy on small matrices.** α and k_sig on 16–64-dimensional matrices are noisy, and k_sig's detection power grows with matrix size.
- **The probe states come from the final policies,** pooled over all architectures at each n.
- **Snapshots are 6.9M environment steps apart,** about 4,500 Adam steps. "Increment" statements refer to that scale.
- **Each cell has 5 seeds.** Within-cell tests pool 150–175 seeds and use within-cell permutation nulls.

## References

- Aghajanyan, A., Zettlemoyer, L., & Gupta, S. (2021). Intrinsic dimensionality explains the effectiveness of language model fine-tuning. *ACL*.
- Ainsworth, S. K., Hayase, J., & Srinivasa, S. (2023). Git Re-Basin: Merging models modulo permutation symmetries. *ICLR*.
- Antognini, J., & Sohl-Dickstein, J. (2018). PCA of high dimensional random walks with comparison to neural network training. *NeurIPS*.
- Balles, L., & Hennig, P. (2018). Dissecting Adam: The sign, magnitude and variance of stochastic gradients. *ICML*.
- Benaych-Georges, F., & Nadakuditi, R. R. (2011). The eigenvalues and eigenvectors of finite, low rank perturbations of large random matrices. *Advances in Mathematics*, 227(1).
- Clauset, A., Shalizi, C. R., & Newman, M. E. J. (2009). Power-law distributions in empirical data. *SIAM Review*, 51(4).
- Entezari, R., Sedghi, H., Saukh, O., & Neyshabur, B. (2022). The role of permutation invariance in linear mode connectivity of neural networks. *ICLR*.
- Gur-Ari, G., Roberts, D. A., & Dyer, E. (2018). Gradient descent happens in a tiny subspace. *arXiv:1812.04754*.
- Hu, E. J., et al. (2022). LoRA: Low-rank adaptation of large language models. *ICLR*.
- Ilyas, A., Engstrom, L., Santurkar, S., Tsipras, D., Janoos, F., Rudolph, L., & Madry, A. (2020). A closer look at deep policy gradients. *ICLR*.
- Izmailov, P., Podoprikhin, D., Garipov, T., Vetrov, D., & Wilson, A. G. (2018). Averaging weights leads to wider optima and better generalization. *UAI*.
- Kingma, D. P., & Ba, J. (2015). Adam: A method for stochastic optimization. *ICLR*.
- Kornblith, S., Norouzi, M., Lee, H., & Hinton, G. (2019). Similarity of neural network representations revisited. *ICML*.
- Kumar, A., Agarwal, R., Ghosh, D., & Levine, S. (2021). Implicit under-parameterization inhibits data-efficient deep reinforcement learning. *ICLR*.
- Li, C., Farkhoor, H., Liu, R., & Yosinski, J. (2018). Measuring the intrinsic dimension of objective landscapes. *ICLR*.
- Li, Y., Yosinski, J., Clune, J., Lipson, H., & Hopcroft, J. (2016). Convergent learning: Do different neural networks learn the same representations? *ICLR*.
- Lyle, C., Rowland, M., & Dabney, W. (2022). Understanding and preventing capacity loss in reinforcement learning. *ICLR*.
- Martin, C. H., & Mahoney, M. W. (2021). Implicit self-regularization in deep neural networks: Evidence from random matrix theory and implications for learning. *JMLR*, 22.
- Martin, C. H., Peng, T. S., & Mahoney, M. W. (2021). Predicting trends in the quality of state-of-the-art neural networks without access to training or testing data. *Nature Communications*, 12.
- Moalla, S., Miele, A., Pyatko, D., Pascanu, R., & Gulcehre, C. (2024). No representation, no trust: Connecting representation, collapse, and trust issues in PPO. *NeurIPS*.
- Roy, O., & Vetterli, M. (2007). The effective rank: A measure of effective dimensionality. *EUSIPCO*.
- Schulman, J., Wolski, F., Dhariwal, P., Radford, A., & Klimov, O. (2017). Proximal policy optimization algorithms. *arXiv:1707.06347*.
- Sokar, G., Agarwal, R., Castro, P. S., & Evci, U. (2023). The dormant neuron phenomenon in deep reinforcement learning. *ICML*.
- Yang, G., & Hu, E. J. (2021). Tensor Programs IV: Feature learning in infinite-width neural networks. *ICML*.
