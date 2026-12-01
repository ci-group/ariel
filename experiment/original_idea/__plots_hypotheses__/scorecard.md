# Scorecard — pre-registered predictions vs data

Predictions: [predictions.md](predictions.md). Numbers: [stats.txt](stats.txt).

| ID | prediction | observed | verdict |
|---|---|---|---|
| P1a | PC1 > step-matched random-walk null in every run | 168/175 runs; PC1 0.682 vs null 0.578 (Wilcoxon p=1.2e-29) | **FAIL** |
| P1b | PC1 ∈ [0.60, 0.85] in ≥ 90 % of runs | 90 % (PC1 median 0.694, range 0.500–0.773) | **FAIL** |
| P1c | late growth exponent γ ∈ [0.2, 0.6] in ≥ 90 % of runs | 85 % (γ median 0.30, IQR 0.24–0.36) | **FAIL** |
| P1d | mean increment cosine at lag ≥ 2 in (0, 0.2) | mean +0.019 (runs > 0: 90 %) | **PASS** |
| P2a | k_sig/min dim < 0.25 (input & hidden layers, width ≥ 64), ≥ 90 % of layers | 100 % of 200 (median ratio 0.037) | **PASS** |
| P2b | hidden layers: log-log slope of k_sig on A ∈ [0.5, 1.2], on width \|·\| < 0.3 | slope A +0.01 ± 0.16, slope width +0.33 ± 0.09 | **FAIL** |
| P2c | k_sig ≤ 2A in ≥ 80 % of hidden layers | 100 % of 150 | **PASS** |
| P3a | M_adam (one global δ) explains log rel. change better than M_rel (R² > 0) | R² M_adam = -3.19, M_rel = 0 by construction, M_snr = 0.15 | **FAIL** |
| P3b | δ ∝ fan_in^−κ with κ > 0 (≈ 0.3) | κ = 0.41 ± 0.02 | **PASS** |
| P4a | α_final < α_init in ≥ 90 % of layers with min dim ≥ 64 | 100 % of 140 (α init 6.68 → final 2.60) | **PASS** |
| P4b | ≥ 1 spike above shuffled bulk in every trained layer; init layers ~0 | trained ≥1: 91 % (mean 2.4); init mean 0.22 | **FAIL** |
| P4c | Spearman(spikes(W_T), k_sig(ΔW)) > 0.5 | ρ = +0.84 over 475 layers | **PASS** |
| P4d | within cell, α does not predict score (\|ρ\| < 0.2) | ρ = -0.09, p_perm = 0.520 (70 seeds) | **PASS** |
| P5a | srank/width final < snapshot 1 in ≥ 80 % of runs | 10 % of 150 (init 0.966 → early 0.936 → final 0.968) | **FAIL** |
| P5b | dormant (τ=0.1) < 5 % at the end in ≥ 90 % of runs | 100 % (mean 0.1 %, max 4.3 %) | **PASS** |
| P5c | within cell, final srank ↔ score ρ > 0, p < 0.05 | ρ = +0.03, p_perm = 0.771 (150 seeds) | **FAIL** |
| P6a | CKA gain over init grows with width | per width doubling -0.090 ± 0.017 (p=1.1e-10) | **FAIL** |
| P6b | alignment benefit (beyond init) grows with width | per width doubling -0.019 ± 0.006 (p=5.8e-07) | **FAIL** |
| P6c | first hidden layer more similar than last (depth-3 cells) | 100 % of 15 cells (but init: 100 %; gain over init h1 +0.206, h3 +0.205) | **PASS** |

9/19 predictions passed.
