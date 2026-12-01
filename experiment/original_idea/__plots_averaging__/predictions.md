# Pre-registered predictions — snapshot (tail) averaging

Written 2026-11-24, before any averaged policy was evaluated.

**Motivation:** [../__plots_hypotheses__/REPORT.md](../__plots_hypotheses__/REPORT.md). Each actor's weight
change is ≈ 23 % low-rank signal + ≈ 77 % seed-specific diffusion bulk, and late weight growth (γ)
predicts a worse seed within a cell. Averaging the iterates of one run (Polyak–Ruppert; SWA,
Izmailov et al. 2018) should cancel the diffusion while keeping the signal.

**Method:** for every run, average the actor parameters over the snapshots in the last 25 % of
training (avg25, 9 snapshots, ≈ 170–227M steps; the same window the sweep scores) and over the last
50 % (avg50, 17 snapshots). Before averaging, each snapshot's first layer is re-expressed exactly
in the final snapshot's observation normaliser; the averaged actor uses that normaliser.
Each policy is evaluated on the same reset and noise keys as the final snapshot (paired, common
random numbers), with stochastic actions (the sweep's metric) and deterministic actions (tanh of
the mean). Metric: targets reached per episode.

- **A1** avg25 ≥ final on average: paired mean Δ > 0 over all runs (stochastic eval), p < 0.05.
- **A2** The gain is largest for linear actors: mean Δ for linear exceeds the mean Δ for the MLPs.
- **A3** Within a cell, seeds with higher late weight growth γ gain more: ρ(γ, Δ) > 0.
- **A4** avg50 gains less than avg25 on average: averaging further back mixes in an older policy
  along the drift direction, since PC1 of the trajectory exceeds the random-walk null.
- **A5** Mechanism check: averaging raises the signal share of ΔW. The energy fraction in the
  significant directions (vs entry-shuffled null) is higher for W_avg25 − W_0 than for W_T − W_0
  in ≥ 80 % of layers.
- **A6** Averaging raises function-level agreement between seeds of a cell (action r on probe
  states), because seed-specific noise is removed.
