# Scorecard — snapshot averaging

Predictions: [predictions.md](predictions.md). Numbers: [stats.txt](stats.txt).

| ID | prediction | observed | verdict |
|---|---|---|---|
| A1 | avg25 ≥ final on average (paired mean Δ > 0, p < 0.05, stochastic eval) | mean Δ = -0.018 targets/ep (p=1.4e-02); better in 47% of runs; cell means > 0 in 43% of 35 cells (Wilcoxon p=1.0e-01) | **FAIL** |
| A2 | gain largest for linear actors (mean Δ linear > mean Δ MLP) | linear -0.018 vs MLP -0.018 (Mann–Whitney p=4.7e-01); passes on the letter only, difference not significant: treat as no effect | **PASS** |
| A3 | within cell, higher late weight growth γ → larger gain (ρ > 0) | ρ = -0.33, p_perm = 0.000 (175 seeds) | **FAIL** |
| A4 | avg50 gains less than avg25 (mean Δ50 < mean Δ25) | Δ50 -0.199 vs Δ25 -0.018 (paired Wilcoxon p=4.8e-30) | **PASS** |
| A5 | signal share of ΔW higher after averaging in ≥ 80 % of layers | 63 % of 475 layers; mean 0.221 → 0.231; k_sig 1.97 → 2.09 | **FAIL** |
| A6 | averaging raises cross-seed action agreement (cell means) | 0.354 → 0.365; higher in 83% of 35 cells (Wilcoxon p=1.6e-05) | **PASS** |

3/6 predictions passed.
