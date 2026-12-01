# Snapshot averaging: does averaging a run's last snapshots improve the PPO actor?

Follow-up to [../__plots_hypotheses__/REPORT.md](../__plots_hypotheses__/REPORT.md). That analysis found that about 77 % of each layer's weight change is a seed-specific random-walk bulk. If so, averaging iterates (Polyak–Ruppert; SWA, Izmailov et al. 2018) should cancel the bulk and improve the policy for free.

**Setup.**
- **Runs:** all 175 runs.
- **Averaged actors:** the mean of the actor's parameters over the last 25 % of training (9 snapshots) and over the last 50 % (17 snapshots).
- **Normaliser:** each snapshot is first re-expressed exactly in the final normaliser's coordinates (checked: outputs match to 1e-15).
- **Paired evaluation:** each averaged actor is compared with the final snapshot on the same 512 episodes (same resets and noise), with both stochastic and deterministic actions.
- **Sanity check:** the evaluated final-snapshot scores match the training scores (ρ = 0.995).

Predictions were written before evaluation ([predictions.md](predictions.md)); they're scored in [scorecard.md](scorecard.md), with numbers in [stats.txt](stats.txt). Code: [eval_snapshot_averaging.py](../eval_snapshot_averaging.py), [analyse_snapshot_averaging.py](../analyse_snapshot_averaging.py), [snapshot_avg.py](../snapshot_avg.py).

## Result: no free improvement

![delta](delta_by_arch.png)

| prediction | verdict | numbers |
|---|---|---|
| A1: averaging the last 25 % helps | **FAIL** | Δ = −0.018 targets/ep (p = 0.01); better in 47 % of runs |
| A2: linear actors gain most | **PASS, but only on paper** | −0.018 vs −0.018, p = 0.47: no effect |
| A3: seeds with high late weight growth γ gain most | **FAIL, reversed** | within-cell ρ = −0.33, p < 0.001 |
| A4: averaging the last 50 % is worse than the last 25 % | **PASS** | −0.199 vs −0.018 (p ≈ 5e-30) |
| A5: averaging raises the signal share of ΔW | **FAIL** | higher in 63 % of layers; 0.221 → 0.231 |
| A6: averaging raises cross-seed action agreement | **PASS** | 0.354 → 0.365; higher in 83 % of cells (p ≈ 2e-5) |

- **Wide-deep actors are the exception.** Averaging the last 25 % helps w256 d3 (+0.058 targets/ep, better in 80 % of runs; stochastic eval) and is neutral for w64 d3 and w256 d1.
- **Narrow one-layer actors are hurt most:** w16 d1 loses 0.10 targets/ep.
- **Averaging further back always costs more:** the last-50 % average loses up to 11 %.
- **Deterministic evaluation is slightly worse across the board** (avg25: −0.048).

## Why: lag versus denoising

![control](delta_vs_gamma.png)

An average of recent snapshots behaves like an *earlier* policy. Most runs were still improving at 200M (17 of 35 cells were flagged as still improving), so averaging pays a lag cost. I estimated that cost from each run's own learning-curve trend. This control was added after the evaluation, so it is exploratory.

- **Expected lag cost:** −0.093 targets/ep for the 25 % window.
- **Measured change:** −0.018.
- **Difference, i.e. the denoising benefit:** +0.075 targets/ep (p ≈ 5e-23), positive in 79 % of runs.
- **The benefit grows with width and depth:**

| architecture | linear | w16 d1 | w16 d3 | w64 d1 | w64 d3 | w256 d1 | w256 d3 |
|---|---|---|---|---|---|---|---|
| Δ − lag | +0.05 | +0.02 | +0.07 | +0.06 | +0.09 | +0.08 | **+0.16** |

This ordering is what the weight-space analysis predicts. w256 d3 was the most diffusion-like actor (γ = 0.46, almost uncorrelated updates), and it gets the largest benefit. So **averaging does denoise, but the lag cost of still-improving runs outweighs it**, except where the run is closest to converged and most diffusive.

**Late weight growth predicts a larger loss from averaging (A3, reversed).** This is not because those seeds are still improving: γ is unrelated to the lag cost (ρ = −0.10). A likely reading is that seeds whose weights keep spreading late have larger recent movements, so their tail average lands further from any one snapshot. Averaging across a curved path then leaves the good region. This is a hypothesis, not a tested result.

## The noise is frozen in, not current jitter

![mechanism](mechanism.png)

Averaging barely changes the signal share of ΔW (A5, panel a). The averaging window covers the last ~57M steps, while the random-walk bulk built up over the whole run from initialisation. Averaging can only cancel the noise added *inside* the window, which is a small part of it. It cannot undo diffusion that is already frozen into the weights.

Averaging does make seeds slightly more alike in their actions (A6, panel b), consistent with removing some seed-specific noise.

## What this means for the algorithm

1. **Post-hoc tail averaging isn't worth adding as-is.** It is about neutral on average and only helps the widest, deepest actors (≈ +1 %).
2. **The bulk has to be prevented during training, not removed afterwards.** That moves the earlier recommendations up the list: learning-rate decay, a width-aware learning rate (μP; Yang & Hu 2021) and larger minibatches.
3. **Learning-rate decay addresses both problems.** It lets runs converge, which removes the lag cost, and it shrinks late diffusion. It should also make any final averaging more useful.
4. **If averaging is used, it must be short-horizon:** an EMA over at most the last ~10 % of training. Longer windows always lose (A4).

## Caveats

- **Exploratory lag estimate:** the lag cost comes from a linear fit to training evaluations over the window. It is a model estimate, noisier than the paired evaluation.
- **Fixed windows:** only two windows (25 % and 50 %) and uniform averaging were tested. Shorter windows and EMA weights were not.
- **No retraining:** averaging was applied after the fact. An EMA kept *during* training (with learning-rate decay) could behave differently.

## Reference
Izmailov, P., Podoprikhin, D., Garipov, T., Vetrov, D., & Wilson, A. G. (2018). Averaging weights leads to wider optima and better generalization. *UAI*.
