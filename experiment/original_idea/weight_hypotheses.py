"""Hypothesis tests on the weight-space structure of the PPO actors.

The hypotheses and their quantitative predictions were written down *before* these
quantities were computed: __plots_hypotheses__/predictions.md. This script computes
the quantities, scores every prediction (PASS / FAIL) into scorecard.md, writes all
numbers to stats.txt and draws one figure per hypothesis plus a pattern map.

  H1  trajectory PCA vs random-walk nulls (Antognini & Sohl-Dickstein 2018)
  H2  rank of the learned change ΔW = W_T − W_0 vs an entry-shuffled null
  H3  per-entry displacement under Adam: one constant (M_adam) vs fan-in dependent (M_snr)
  H4  heavy-tailed self-regularisation: α init→final, spikes above the shuffled bulk
  H5  last-hidden-layer srank and dormant units over training (on-policy probe states)
  H6  cross-seed convergence re-scored against the init baseline (uses
      __plots_cross_seed__/pairs.csv)
  +   pattern map: within-cell (seed-to-seed) Spearman correlations between all
      per-run weight-space metrics and score

Inputs: the run set of weight_stats.py (its cache supplies scores), param snapshots,
__plots_cross_seed__/states_n{n}.npz (collect_probe_states.py) and pairs.csv
(cross_seed_similarity.py). Per-run results are cached in __plots_hypotheses__/_cache.pkl.

Usage:
    experiment/mujoco_playground/.venv/bin/python experiment/original_idea/weight_hypotheses.py
"""

import os

os.environ.setdefault("JAX_PLATFORMS", "cpu")

import argparse
import pickle
import warnings
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from brax.io import model
from matplotlib.colors import LinearSegmentedColormap
from scipy import stats

from cross_seed_similarity import ols, within_cell_test
from plot_grid_200M import arch_name
from weight_stats import (CONST_STD, INK, INK2, MUTED, SEQ, SOURCES, SURF, WIDTH_COLOR, arch_order,
                          arch_style, collect, holm, layers_of, legend_handles, powerlaw_alpha, swish)

warnings.filterwarnings("ignore", "Mean of empty slice")
HERE = Path(__file__).resolve().parent
N_SHUFFLE = 5
N_STATES = 2048
SRANK_DELTA = 0.01
DORMANT_TAU = 0.1
ROLE_STYLE = {"in": dict(color="#eda100", marker="o"), "hidden": dict(color="#e87ba4", marker="s"),
              "out": dict(color="#6250d6", marker="^"), "in->out": dict(color="#898781", marker="D")}
DIV = LinearSegmentedColormap.from_list("div", ["#184f95", "#86b6ef", "#f0efec", "#f09a99", "#b52f2f"])


# ---------------------------------------------------------------- helpers
def svals(M):
    return np.linalg.svd(M, compute_uv=False)


def shuffled_top(M, rng):
    """Largest singular value over N_SHUFFLE entry-shuffled copies of M."""
    return max(svals(rng.permutation(M.ravel()).reshape(M.shape))[0] for _ in range(N_SHUFFLE))


def r90(s):
    e = np.cumsum(s ** 2) / np.sum(s ** 2)
    return int(np.searchsorted(e, 0.9) + 1)


def pca_ev(G):
    """Explained-variance ratios and eigenvectors of a (T x T) Gram matrix after centering."""
    T = len(G)
    H = np.eye(T) - 1.0 / T
    ev, U = np.linalg.eigh(H @ G @ H)
    ev, U = np.clip(ev[::-1], 0, None), U[:, ::-1]
    return ev / ev.sum(), U


def rw_null_ev(dn):
    """PCA spectrum of a random walk with step norms dn and independent (orthogonal) directions."""
    T = len(dn) + 1
    Y = np.tril(np.ones((T, T - 1)), -1) * dn[None, :]
    return pca_ev(Y @ Y.T)[0]


def srank(h, delta=SRANK_DELTA):
    s = svals(h)
    c = np.cumsum(s) / s.sum()
    return int(np.searchsorted(c, 1 - delta) + 1)


def sig_energy(l):
    """Fraction of ||ΔW||_F^2 in the k_sig directions above the shuffled null."""
    sv = l["sv_dw"]
    return float((sv[: l["ksig"]] ** 2).sum() / (sv ** 2).sum())


def role_of(i, L):
    return "in->out" if L == 1 else ("in" if i == 0 else ("out" if i == L - 1 else "hidden"))


def flat(layers):
    return np.concatenate([np.concatenate([W.ravel(), b]) for W, b in layers])


# ---------------------------------------------------------------- per-run analysis
def analyse_run(path, n_snap, states, seed):
    rng = np.random.default_rng(seed)
    snaps = model.load_params(str(path / "params_snapshots.pkl"))
    if n_snap is not None:
        snaps = snaps[:n_snap]
    steps = np.array([s for s, _ in snaps], float)
    seq = [layers_of(p[1]) for _, p in snaps]
    T, L = len(seq), len(seq[0])
    A = seq[-1][-1][0].shape[1] // 2

    # H1: trajectory PCA
    th = np.stack([flat(ls) for ls in seq])
    X = th - th.mean(0)
    ev, U = pca_ev(X @ X.T)
    D = np.diff(th, axis=0)
    dn = np.linalg.norm(D, axis=1)
    C = (D @ D.T) / np.outer(dn, dn)
    cos_lag = np.array([np.diag(C, k).mean() for k in range(1, T - 1)])
    tt = np.arange(T) / (T - 1)
    cos_fit = [abs(np.corrcoef(U[:, k], np.cos((k + 1) * np.pi * tt))[0, 1]) for k in range(3)]
    rel = np.linalg.norm(th - th[0], axis=1) / np.linalg.norm(th[0])
    half = np.arange(T) >= T // 2
    gamma = np.polyfit(np.log(steps[half]), np.log(rel[half]), 1)[0]
    straight = np.linalg.norm(th[-1] - th[0]) / dn.sum()
    straight_null = np.sqrt((dn ** 2).sum()) / dn.sum()

    # H2-H4: per layer
    layers = []
    for i in range(L):
        W0, WT = seq[0][i][0], seq[-1][i][0]
        dW = WT - W0
        s_dw = svals(dW)
        path_len = sum(np.linalg.norm(seq[t + 1][i][0] - seq[t][i][0]) for t in range(T - 1))
        null_dw = svals(rng.permutation(dW.ravel()).reshape(dW.shape))
        layers.append({
            "layer": i, "role": role_of(i, L), "fan_in": W0.shape[0], "fan_out": W0.shape[1],
            "mindim": min(W0.shape),
            "ksig": int((s_dw > shuffled_top(dW, rng)).sum()),
            "r90": r90(s_dw), "r90_null": r90(null_dw),
            "sv_dw": s_dw / s_dw[0], "sv_dw_null": null_dw / s_dw[0],
            "delta": float(np.linalg.norm(dW) / np.sqrt(dW.size)),
            "w0_rms": float(np.linalg.norm(W0) / np.sqrt(W0.size)),
            "rel": float(np.linalg.norm(dW) / np.linalg.norm(W0)),
            "straight": float(np.linalg.norm(dW) / path_len),
            "spikes_T": int((svals(WT) > shuffled_top(WT, rng)).sum()),
            "spikes_0": int((svals(W0) > shuffled_top(W0, rng)).sum()),
            "alpha_T": powerlaw_alpha(WT), "alpha_0": powerlaw_alpha(W0),
        })

    # H5: last-hidden features over training on probe states
    feat = None
    if L > 1:
        sr, dm = [], []
        for t, (_, p) in enumerate(snaps):
            mean = np.asarray(p[0].mean["state"], np.float64)
            std = np.asarray(p[0].std["state"], np.float64)
            u = (states - mean) / std
            u[:, std <= CONST_STD] = 0.0
            h = u
            for W, b in seq[t][:-1]:
                h = swish(h @ W + b)
            sr.append(srank(h) / h.shape[1])
            a = np.abs(h).mean(0)
            dm.append(float((a / a.mean() <= DORMANT_TAU).mean()))
        feat = {"srank": np.array(sr), "dormant": np.array(dm)}

    return {"A": A, "steps": steps, "ev": ev[:8], "ev_null": rw_null_ev(dn)[:8], "cos_lag": cos_lag,
            "cos_fit": cos_fit, "gamma": float(gamma), "straight": float(straight),
            "straight_null": float(straight_null), "layers": layers, "feat": feat}


def load_all(cache_path, recompute):
    runs = collect(HERE / "__plots_weights__" / "_cache.pkl", recompute=False)
    cache = {} if recompute or not cache_path.exists() else pickle.loads(cache_path.read_bytes())
    paths = {sub.name: (sub, ns) for d, ns in SOURCES for sub in d.iterdir()}
    states = {}
    for i, r in enumerate(runs):
        if r["dir"] not in cache:
            if r["n"] not in states:
                z = np.load(HERE / "__plots_cross_seed__" / f"states_n{r['n']}.npz")
                pick = np.random.default_rng(r["n"]).choice(len(z["states"]), N_STATES, replace=False)
                states[r["n"]] = z["states"][pick].astype(np.float64)
            print(f"  [{i + 1}/{len(runs)}] {r['dir']}", flush=True)
            sub, ns = paths[r["dir"]]
            cache[r["dir"]] = analyse_run(sub, ns, states[r["n"]], seed=i)
            if (i + 1) % 25 == 0:
                cache_path.write_bytes(pickle.dumps(cache))
        r["h"] = cache[r["dir"]]
    cache_path.write_bytes(pickle.dumps(cache))
    return runs


# ---------------------------------------------------------------- tests
def frac(x):
    x = np.asarray(x, bool)
    return float(x.mean()), int(x.sum()), len(x)


def verdict(ok):
    return "PASS" if ok else "FAIL"


def run_tests(runs, out):
    S, card = [], []

    def add(pid, pred, observed, ok):
        card.append((pid, pred, observed, verdict(ok)))
        S.append(f"{pid}: {verdict(ok)} — {observed}")

    nl = [r for r in runs if r["d"] > 0]
    lay = [(r, l) for r in runs for l in r["h"]["layers"]]

    # ---- H1
    S.append("== H1 trajectory: diffusion vs drift")
    pc1 = np.array([r["h"]["ev"][0] for r in runs])
    pc1n = np.array([r["h"]["ev_null"][0] for r in runs])
    gam = np.array([r["h"]["gamma"] for r in runs])
    cl2 = np.array([r["h"]["cos_lag"][1:].mean() for r in runs])
    f, k, m = frac(pc1 > pc1n)
    add("P1a", "PC1 > step-matched random-walk null in every run",
        f"{k}/{m} runs; PC1 {np.mean(pc1):.3f} vs null {np.mean(pc1n):.3f} (Wilcoxon p={stats.wilcoxon(pc1, pc1n).pvalue:.1e})", k == m)
    f, k, m = frac((pc1 >= 0.60) & (pc1 <= 0.85))
    add("P1b", "PC1 ∈ [0.60, 0.85] in ≥ 90 % of runs",
        f"{100 * f:.0f} % (PC1 median {np.median(pc1):.3f}, range {pc1.min():.3f}–{pc1.max():.3f})", f >= 0.9)
    f, k, m = frac((gam >= 0.2) & (gam <= 0.6))
    add("P1c", "late growth exponent γ ∈ [0.2, 0.6] in ≥ 90 % of runs",
        f"{100 * f:.0f} % (γ median {np.median(gam):.2f}, IQR {np.percentile(gam, 25):.2f}–{np.percentile(gam, 75):.2f})", f >= 0.9)
    add("P1d", "mean increment cosine at lag ≥ 2 in (0, 0.2)",
        f"mean {cl2.mean():+.3f} (runs > 0: {100 * np.mean(cl2 > 0):.0f} %)", 0 < cl2.mean() < 0.2)
    ev = np.array([r["h"]["ev"][:4] for r in runs]).mean(0)
    evn = np.array([r["h"]["ev_null"][:4] for r in runs]).mean(0)
    iid = 6 / (np.pi ** 2 * np.arange(1, 5) ** 2)
    S.append(f"  PC1-4 observed {np.round(ev, 3)}  step-matched null {np.round(evn, 3)}  iid null {np.round(iid, 3)}")
    cf = np.array([r["h"]["cos_fit"] for r in runs])
    S.append(f"  |r| of PC1-3 projection with cos(kπt/T): {np.round(cf.mean(0), 3)}")
    st = np.array([r["h"]["straight"] / r["h"]["straight_null"] for r in runs])
    S.append(f"  straightness / step-matched random-walk straightness: median {np.median(st):.2f} (1 = pure diffusion)")
    for a in sorted({(r["w"], r["d"]) for r in runs}, key=arch_order):
        rs = [r for r in runs if (r["w"], r["d"]) == a]
        S.append(f"  {arch_name(*a):>9}: PC1 {np.mean([r['h']['ev'][0] for r in rs]):.3f}  "
                 f"null {np.mean([r['h']['ev_null'][0] for r in rs]):.3f}  γ {np.mean([r['h']['gamma'] for r in rs]):.2f}  "
                 f"cos(lag≥2) {np.mean([r['h']['cos_lag'][1:].mean() for r in rs]):+.3f}")
    S.append("")

    # ---- H2
    S.append("== H2 rank of ΔW")
    sel = [(r, l) for r, l in lay if l["role"] in ("in", "hidden") and r["w"] >= 64 and r["d"] > 0]
    fr = np.array([l["ksig"] / l["mindim"] for _, l in sel])
    f, k, m = frac(fr < 0.25)
    add("P2a", "k_sig/min dim < 0.25 (input & hidden layers, width ≥ 64), ≥ 90 % of layers",
        f"{100 * f:.0f} % of {m} (median ratio {np.median(fr):.3f})", f >= 0.9)
    hid = [(r, l) for r, l in lay if l["role"] == "hidden"]
    y = np.log(np.maximum([l["ksig"] for _, l in hid], 1))
    res = ols([np.log([r["h"]["A"] for r, _ in hid]), np.log([r["w"] for r, _ in hid])], y, ["logA", "logw"])
    bA, bw = res["logA"], res["logw"]
    add("P2b", "hidden layers: log-log slope of k_sig on A ∈ [0.5, 1.2], on width |·| < 0.3",
        f"slope A {bA[0]:+.2f} ± {bA[1]:.2f}, slope width {bw[0]:+.2f} ± {bw[1]:.2f}",
        0.5 <= bA[0] <= 1.2 and abs(bw[0]) < 0.3)
    f, k, m = frac([l["ksig"] <= 2 * r["h"]["A"] for r, l in hid])
    add("P2c", "k_sig ≤ 2A in ≥ 80 % of hidden layers", f"{100 * f:.0f} % of {m}", f >= 0.8)
    for role in ("in", "hidden", "out", "in->out"):
        for w in (16, 64, 256):
            ls = [(r, l) for r, l in lay if l["role"] == role and r["w"] == w]
            if ls:
                S.append(f"  {role:>7} w{w:<4} k_sig {np.mean([l['ksig'] for _, l in ls]):6.1f}  "
                         f"k_sig/min dim {np.mean([l['ksig'] / l['mindim'] for _, l in ls]):.3f}  "
                         f"r90 {np.mean([l['r90'] for _, l in ls]):6.1f} vs shuffled {np.mean([l['r90_null'] for _, l in ls]):6.1f}")
    for role in ("in", "out"):
        ls = [(r, l) for r, l in lay if l["role"] == role]
        res = ols([np.log([r["h"]["A"] for r, _ in ls]), np.log([r["w"] for r, _ in ls])],
                  np.log(np.maximum([l["ksig"] for _, l in ls], 1)), ["logA", "logw"])
        S.append(f"  {role} layers: slope A {res['logA'][0]:+.2f} ± {res['logA'][1]:.2f}, "
                 f"slope width {res['logw'][0]:+.2f} ± {res['logw'][1]:.2f}")
    S.append("")

    S.append("== H7 (exploratory, post-hoc) signal + diffusion model of ΔW")
    S.append("  energy fraction of ΔW in its k_sig significant directions, Σ_{i≤k_sig} σ_i² / Σ σ_i²")
    for role in ("in", "hidden", "out", "in->out"):
        for w in (16, 64, 256):
            ls = [l for r, l in lay if l["role"] == role and r["w"] == w]
            if ls:
                e = np.array([sig_energy(l) for l in ls])
                S.append(f"  {role:>7} w{w:<4} signal energy {e.mean():.3f} (median {np.median(e):.3f})")
    e_all = np.array([sig_energy(l) for _, l in lay])
    S.append(f"  all layers: mean {e_all.mean():.3f}; layers with < 30 % signal energy: {100 * np.mean(e_all < 0.3):.0f} %")
    S.append("")

    # ---- H3
    S.append("== H3 per-entry displacement under Adam")
    lr = np.log([l["rel"] for _, l in lay])
    ld = np.log([l["delta"] for _, l in lay])
    lw0 = np.log([l["w0_rms"] for _, l in lay])
    lfi = np.log([l["fan_in"] for _, l in lay])

    def r2(pred):
        return 1 - ((lr - pred) ** 2).sum() / ((lr - lr.mean()) ** 2).sum()

    pred_adam = ld.mean() - lw0
    kappa_fit = np.polyfit(lfi, ld, 1)
    pred_snr = np.polyval(kappa_fit, lfi) - lw0
    r2a, r2s = r2(pred_adam), r2(pred_snr)
    add("P3a", "M_adam (one global δ) explains log rel. change better than M_rel (R² > 0)",
        f"R² M_adam = {r2a:.2f}, M_rel = 0 by construction, M_snr = {r2s:.2f}", r2a > 0)
    res = ols([lfi], ld, ["lfi"])
    add("P3b", "δ ∝ fan_in^−κ with κ > 0 (≈ 0.3)",
        f"κ = {-res['lfi'][0]:.2f} ± {res['lfi'][1]:.2f}", -res["lfi"][0] - res["lfi"][1] > 0)
    roles = [l["role"] for _, l in lay]
    Xr = [lfi] + [np.array([ro == q for ro in roles], float) for q in ("hidden", "out", "in->out")] \
        + [np.log([r["h"]["A"] for r, _ in lay]), np.array([r["d"] == 3 for r, _ in lay], float)]
    res = ols(Xr, ld, ["log fan_in", "hidden", "out", "in->out", "log A", "depth3"])
    S.append("  full model log δ ~ " + "  ".join(f"{k} {v[0]:+.2f}±{v[1]:.2f}" for k, v in res.items()))
    for role in ("in", "hidden", "out", "in->out"):
        ls = [l for _, l in lay if l["role"] == role]
        S.append(f"  {role:>7}: δ geo-mean {np.exp(np.mean(np.log([l['delta'] for l in ls]))):.4f}  "
                 f"layer straightness {np.mean([l['straight'] for l in ls]):.3f}  rel {np.mean([l['rel'] for l in ls]):.2f}")
    S.append("")

    # ---- H4
    S.append("== H4 heavy-tailed self-regularisation")
    el = [l for _, l in lay if l["mindim"] >= 64 and np.isfinite(l["alpha_T"]) and np.isfinite(l["alpha_0"])]
    f, k, m = frac([l["alpha_T"] < l["alpha_0"] for l in el])
    add("P4a", "α_final < α_init in ≥ 90 % of layers with min dim ≥ 64",
        f"{100 * f:.0f} % of {m} (α init {np.mean([l['alpha_0'] for l in el]):.2f} → final {np.mean([l['alpha_T'] for l in el]):.2f})", f >= 0.9)
    sT = np.array([l["spikes_T"] for _, l in lay])
    s0 = np.array([l["spikes_0"] for _, l in lay])
    add("P4b", "≥ 1 spike above shuffled bulk in every trained layer; init layers ~0",
        f"trained ≥1: {100 * np.mean(sT >= 1):.0f} % (mean {sT.mean():.1f}); init mean {s0.mean():.2f}",
        np.mean(sT >= 1) >= 0.99 and s0.mean() < 0.5)
    rho = stats.spearmanr(sT, [l["ksig"] for _, l in lay])[0]
    add("P4c", "Spearman(spikes(W_T), k_sig(ΔW)) > 0.5", f"ρ = {rho:+.2f} over {len(sT)} layers", rho > 0.5)
    cons = {}
    for r in runs:
        a = [l["alpha_T"] for l in r["h"]["layers"] if l["mindim"] >= 64 and np.isfinite(l["alpha_T"])]
        if a:
            cons[(r["n"], r["w"], r["d"], r["seed"])] = (float(np.mean(a)), r["score"])
    rho, p, m, _, _ = within_cell_test(cons, n_perm=5000)
    add("P4d", "within cell, α does not predict score (|ρ| < 0.2)", f"ρ = {rho:+.2f}, p_perm = {p:.3f} ({m} seeds)", abs(rho) < 0.2)
    S.append("")

    # ---- H5
    S.append("== H5 actor representation rank over training (last hidden layer)")
    sr1 = np.array([r["h"]["feat"]["srank"][1] for r in nl])
    srT = np.array([r["h"]["feat"]["srank"][-1] for r in nl])
    sr0 = np.array([r["h"]["feat"]["srank"][0] for r in nl])
    dmT = np.array([r["h"]["feat"]["dormant"][-1] for r in nl])
    f, k, m = frac(srT < sr1)
    add("P5a", "srank/width final < snapshot 1 in ≥ 80 % of runs",
        f"{100 * f:.0f} % of {m} (init {sr0.mean():.3f} → early {sr1.mean():.3f} → final {srT.mean():.3f})", f >= 0.8)
    f, k, m = frac(dmT < 0.05)
    add("P5b", "dormant (τ=0.1) < 5 % at the end in ≥ 90 % of runs",
        f"{100 * f:.0f} % (mean {100 * dmT.mean():.1f} %, max {100 * dmT.max():.1f} %)", f >= 0.9)
    cons = {(r["n"], r["w"], r["d"], r["seed"]): (r["h"]["feat"]["srank"][-1], r["score"]) for r in nl}
    rho, p, m, _, _ = within_cell_test(cons, n_perm=5000)
    add("P5c", "within cell, final srank ↔ score ρ > 0, p < 0.05", f"ρ = {rho:+.2f}, p_perm = {p:.3f} ({m} seeds)", rho > 0 and p < 0.05)
    for a in sorted({(r["w"], r["d"]) for r in nl}, key=arch_order):
        rs = [r for r in nl if (r["w"], r["d"]) == a]
        S.append(f"  {arch_name(*a):>9}: srank/w init {np.mean([r['h']['feat']['srank'][0] for r in rs]):.3f} "
                 f"early {np.mean([r['h']['feat']['srank'][1] for r in rs]):.3f} final {np.mean([r['h']['feat']['srank'][-1] for r in rs]):.3f}"
                 f"   dormant final {100 * np.mean([r['h']['feat']['dormant'][-1] for r in rs]):.1f} %")
    S.append("")

    # ---- H6
    S.append("== H6 cross-seed convergence vs init baseline (cell means of seed pairs)")
    P = np.genfromtxt(HERE / "__plots_cross_seed__" / "pairs.csv", delimiter=",", names=True)
    cells = sorted({(int(p["n"]), int(p["w"]), int(p["d"])) for p in P if p["d"] > 0})

    def cm(key):
        return np.array([np.nanmean(P[key][(P["n"] == n) & (P["w"] == w) & (P["d"] == d)]) for n, w, d in cells])

    gain = cm("cka_last_final") - cm("cka_last_init")
    align = (cm("wdist_raw_final") - cm("wdist_aligned_final")) - (cm("wdist_raw_init") - cm("wdist_aligned_init"))
    X = [np.log2([c[1] for c in cells]), np.array([c[2] == 3 for c in cells], float)] + \
        [np.array([c[0] == n for c in cells], float) for n in sorted({c[0] for c in cells})[1:]]
    names = ["log2w", "d3"] + [f"n{n}" for n in sorted({c[0] for c in cells})[1:]]
    rg, ra = ols(X, gain, names)["log2w"], ols(X, align, names)["log2w"]
    add("P6a", "CKA gain over init grows with width", f"per width doubling {rg[0]:+.3f} ± {rg[1]:.3f} (p={rg[2]:.1e})", rg[0] > 0 and rg[2] < 0.05)
    add("P6b", "alignment benefit (beyond init) grows with width", f"per width doubling {ra[0]:+.3f} ± {ra[1]:.3f} (p={ra[2]:.1e})", ra[0] > 0 and ra[2] < 0.05)
    d3 = [i for i, c in enumerate(cells) if c[2] == 3]
    h1f, h3f = cm("cka_h1_final")[d3], cm("cka_h3_final")[d3]
    h1i, h3i = cm("cka_h1_init")[d3], cm("cka_h3_init")[d3]
    f = float(np.mean(h1f > h3f))
    add("P6c", "first hidden layer more similar than last (depth-3 cells)",
        f"{100 * f:.0f} % of {len(d3)} cells (but init: {100 * np.mean(h1i > h3i):.0f} %; "
        f"gain over init h1 {np.mean(h1f - h1i):+.3f}, h3 {np.mean(h3f - h3i):+.3f})", f >= 0.8)
    S.append(f"  CKA(last) gain over init per cell: mean {gain.mean():+.3f}; by width: " +
             "  ".join(f"w{w} {gain[[c[1] == w for c in cells]].mean():+.3f}" for w in (16, 64, 256)))
    S.append("")

    (out / "stats.txt").write_text("\n".join(S) + "\n")
    print("\n".join(S))
    md = ["# Scorecard — pre-registered predictions vs data", "",
          "Predictions: [predictions.md](predictions.md). Numbers: [stats.txt](stats.txt).", "",
          "| ID | prediction | observed | verdict |", "|---|---|---|---|"]
    md += [f"| {a} | {b.replace('|', '\\|')} | {c.replace('|', '\\|')} | **{d}** |" for a, b, c, d in card]
    npass = sum(c[3] == "PASS" for c in card)
    md += ["", f"{npass}/{len(card)} predictions passed."]
    (out / "scorecard.md").write_text("\n".join(md) + "\n")
    return {"pred_adam": pred_adam, "pred_snr": pred_snr, "lr": lr, "roles": roles, "r2": (r2a, r2s),
            "kappa": -kappa_fit[0], "gain": gain, "align": align, "cells": cells}


# ---------------------------------------------------------------- pattern map
PATTERN = (("score", None), ("PC1", lambda r: r["h"]["ev"][0]),
           ("PC1 − null", lambda r: r["h"]["ev"][0] - r["h"]["ev_null"][0]),
           ("γ (growth)", lambda r: r["h"]["gamma"]),
           ("drift (cos lag≥2)", lambda r: r["h"]["cos_lag"][1:].mean()),
           ("straightness / null", lambda r: r["h"]["straight"] / r["h"]["straight_null"]),
           ("rel. change", lambda r: r["net"]["rel_change"]),
           ("δ (geo-mean)", lambda r: float(np.exp(np.mean(np.log([l["delta"] for l in r["h"]["layers"]]))))),
           ("k_sig/min dim", lambda r: float(np.mean([l["ksig"] / l["mindim"] for l in r["h"]["layers"]]))),
           ("signal energy ΔW", lambda r: float(np.mean([sig_energy(l) for l in r["h"]["layers"]]))),
           ("spikes W_T", lambda r: float(np.mean([l["spikes_T"] for l in r["h"]["layers"]]))),
           ("eff. rank W_T", lambda r: r["net"]["eff_rank_mean"]),
           ("feature srank", lambda r: r["h"]["feat"]["srank"][-1]),
           ("srank drop", lambda r: r["h"]["feat"]["srank"][-1] - r["h"]["feat"]["srank"][1]),
           ("action std", lambda r: r["net"]["action_std"]),
           ("std state-dep.", lambda r: r["net"]["action_std_cv"]))


def pattern_map(runs, out):
    nl = [r for r in runs if r["d"] > 0]
    M = np.array([[r["score"] if f is None else f(r) for _, f in PATTERN] for r in nl], float)
    keys = [(r["n"], r["w"], r["d"]) for r in nl]
    for k in set(keys):
        idx = [i for i, kk in enumerate(keys) if kk == k]
        M[idx] -= M[idx].mean(0)
    R = stats.spearmanr(M)[0]
    names = [p for p, _ in PATTERN]
    lines = ["within-cell metric ↔ score (non-linear runs; permutation p, Holm over metrics)"]
    ps, rows = [], []
    for j, (nm, f) in enumerate(PATTERN[1:], start=1):
        cons = {(r["n"], r["w"], r["d"], r["seed"]): (f(r), r["score"]) for r in nl}
        rho, p, m, _, _ = within_cell_test(cons, n_perm=5000)
        ps.append(p); rows.append((nm, rho, p))
    for (nm, rho, p), ph in zip(rows, holm(ps)):
        lines.append(f"  {nm:<20} ρ = {rho:+.2f}  p_perm = {p:.3f}  p_holm = {ph:.3f}")
    with open(out / "stats.txt", "a") as fh:
        fh.write("== pattern map\n" + "\n".join(lines) + "\n")
    print("\n".join(lines))

    fig, ax = plt.subplots(figsize=(8.6, 7.4))
    im = ax.imshow(R, cmap=DIV, vmin=-1, vmax=1)
    for i in range(len(names)):
        for j in range(len(names)):
            if i != j:
                ax.text(j, i, f"{R[i, j]:+.2f}".replace("+0.", ".").replace("-0.", "−."), ha="center",
                        va="center", fontsize=6.3, color=SURF if abs(R[i, j]) > 0.6 else INK)
    ax.set_xticks(range(len(names))); ax.set_xticklabels(names, rotation=60, ha="right")
    ax.set_yticks(range(len(names))); ax.set_yticklabels(names)
    ax.grid(False)
    fig.colorbar(im, ax=ax, shrink=0.75, label="Spearman ρ (seed-to-seed, within cell)")
    ax.set_title("Which weight-space properties vary together across seeds?\n"
                 "(150 non-linear runs, every metric de-meaned per (n, width, depth) cell)", fontsize=10)
    fig.savefig(out / "patterns.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------- figures
def fig_h1(runs, out):
    archs = sorted({(r["w"], r["d"]) for r in runs}, key=arch_order)
    fig, axes = plt.subplots(1, 4, figsize=(17, 3.9))
    ax = axes[0]
    k = np.arange(1, 7)
    for a in archs:
        ev = np.array([r["h"]["ev"][:6] for r in runs if (r["w"], r["d"]) == a]).mean(0)
        ax.plot(k, ev, **arch_style(*a))
    evn = np.array([r["h"]["ev_null"][:6] for r in runs]).mean(0)
    ax.plot(k, 6 / (np.pi ** 2 * k ** 2), color=INK, ls="--", lw=1.0, label="iid random walk")
    ax.plot(k, evn, color=INK, ls=":", lw=1.0, label="step-matched random walk")
    ax.set_yscale("log"); ax.set_xlabel("principal component"); ax.set_ylabel("explained variance ratio")
    ax.set_title("(a) trajectory PCA spectrum"); ax.legend(fontsize=7, loc="lower left")
    ax = axes[1]
    for a in archs:
        rs = [r for r in runs if (r["w"], r["d"]) == a]
        st = arch_style(*a)
        ax.scatter([r["h"]["ev_null"][0] for r in rs], [r["h"]["ev"][0] for r in rs], s=13, color=st["color"],
                   marker=st["marker"], edgecolor=SURF, linewidth=0.5)
    lo, hi = 0.5, 0.8
    ax.plot([lo, hi], [lo, hi], color=MUTED, lw=0.8)
    ax.text(0.79, 0.51, "diagonal = no drift", fontsize=7, color=INK2, ha="right")
    ax.set_xlim(lo, hi); ax.set_ylim(lo, hi)
    ax.set_xlabel("PC1, step-matched random walk"); ax.set_ylabel("PC1, observed")
    ax.set_title("(b) above the diagonal = drift beyond diffusion")
    ax = axes[2]
    for a in archs:
        c = np.array([r["h"]["cos_lag"] for r in runs if (r["w"], r["d"]) == a]).mean(0)
        st = arch_style(*a)
        ax.plot(np.arange(1, len(c) + 1), c, color=st["color"], ls=st["ls"])
    ax.axhline(0, color=INK, lw=0.6, alpha=0.5)
    ax.set_xlabel("lag (snapshots, 6.9M steps each)"); ax.set_ylabel("cos(Δθ_t, Δθ_t+lag)")
    ax.set_title("(c) increment autocorrelation")
    ax = axes[3]
    ns = sorted({r["n"] for r in runs})
    for a in archs:
        st = arch_style(*a)
        m = [np.mean([r["h"]["gamma"] for r in runs if r["n"] == n and (r["w"], r["d"]) == a]) for n in ns]
        ax.plot(ns, m, **st)
    ax.axhspan(0.2, 0.6, color=MUTED, alpha=0.12, lw=0)
    ax.axhline(0.5, color=INK, ls="--", lw=0.8)
    ax.text(ns[-1], 0.51, "diffusion γ=½", fontsize=7, ha="right", va="bottom", color=INK2)
    ax.set_xticks(ns); ax.set_xlabel("n (leg pairs)"); ax.set_ylabel("γ  (‖θ_t−θ_0‖ ∝ t^γ, 2nd half)")
    ax.set_title("(d) growth exponent (band = predicted)")
    fig.legend(handles=legend_handles(archs), loc="lower center", ncol=len(archs), bbox_to_anchor=(0.5, -0.06))
    fig.suptitle("H1 — Is PPO training a random walk in weight space? (Antognini & Sohl-Dickstein 2018 null)")
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    fig.savefig(out / "h1_trajectory.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def fig_h2(runs, out):
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.0))
    ax = axes[0]
    for (w, d), ls in (((256, 3), "-"), ((64, 3), "--")):
        r = next(r for r in runs if (r["n"], r["w"], r["d"], r["seed"]) == (4, w, d, 0))
        l = next(l for l in r["h"]["layers"] if l["role"] == "hidden")
        x = np.arange(1, len(l["sv_dw"]) + 1)
        ax.plot(x, l["sv_dw"], color=WIDTH_COLOR[w], ls=ls, label=f"ΔW, w{w} d{d} (k_sig={l['ksig']})")
        ax.plot(x, l["sv_dw_null"], color=WIDTH_COLOR[w], ls=":", lw=1.0, label=f"entry-shuffled ΔW, w{w}")
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel("singular value index"); ax.set_ylabel("σ_i / σ_1(ΔW)")
    ax.set_title("(a) first hidden→hidden ΔW, n=4, seed 0"); ax.legend(fontsize=7)
    ax = axes[1]
    hid = [(r, l) for r in runs for l in r["h"]["layers"] if l["role"] == "hidden"]
    for w in (16, 64, 256):
        pts = [(r["h"]["A"], l["ksig"]) for r, l in hid if r["w"] == w]
        A, K = np.array(pts).T
        jit = np.exp(np.random.default_rng(w).normal(0, 0.03, len(A)))
        ax.scatter(A * jit, np.maximum(K, 0.8), s=13, color=WIDTH_COLOR[w], edgecolor=SURF, lw=0.5, label=f"w{w}")
        uA = np.unique(A)
        ax.plot(uA, [np.mean(K[A == a]) for a in uA], color=WIDTH_COLOR[w], lw=1.2)
    Ag = np.array([5, 26])
    ax.plot(Ag, 2 * Ag, color=INK, ls="--", lw=0.9, label="k = 2A (output dim)")
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xticks([5, 8, 14, 20, 26]); ax.set_xticklabels(["5", "8", "14", "20", "26"]); ax.minorticks_off()
    ax.set_xlabel("A (actuated joints)"); ax.set_ylabel("k_sig(ΔW)")
    ax.set_title("(b) hidden→hidden layers (depth 3)"); ax.legend(fontsize=7)
    ax = axes[2]
    for role in ("in", "hidden", "out", "in->out"):
        ls_ = [(r, l) for r in runs for l in r["h"]["layers"] if l["role"] == role]
        st = ROLE_STYLE[role]
        for w in (16, 64, 256):
            v = [(r["h"]["A"], l["ksig"] / l["mindim"]) for r, l in ls_ if r["w"] == w]
            if not v:
                continue
            A, K = np.array(v).T
            uA = np.unique(A)
            ax.plot(uA, [K[A == a].mean() for a in uA], color=st["color"], marker=st["marker"],
                    ls={16: ":", 64: "--", 256: "-"}[w] if role != "in->out" else "-", lw=1.2)
    hs = [plt.Line2D([], [], color=ROLE_STYLE[q]["color"], marker=ROLE_STYLE[q]["marker"], label=q)
          for q in ROLE_STYLE] + [plt.Line2D([], [], color=MUTED, ls=s, label=f"w{w}")
                                  for w, s in ((16, ":"), (64, "--"), (256, "-"))]
    ax.legend(handles=hs, fontsize=7, ncol=2)
    ax.set_xlabel("A (actuated joints)"); ax.set_ylabel("k_sig / min(fan_in, fan_out)")
    ax.set_title("(c) fraction of directions learned, by layer role")
    fig.suptitle("H2 — The learned change ΔW is low-rank; does its rank follow the task (A) or the width?")
    fig.tight_layout()
    fig.savefig(out / "h2_update_rank.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def fig_h3(runs, res, out):
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
    lr, roles = res["lr"], res["roles"]
    for ax, key, title, r2 in ((axes[0], "pred_adam", "M_adam: one global δ", res["r2"][0]),
                               (axes[1], "pred_snr", f"M_snr: δ ∝ fan_in^−{res['kappa']:.2f}", res["r2"][1])):
        for role, st in ROLE_STYLE.items():
            m = np.array([q == role for q in roles])
            ax.scatter(np.exp(res[key][m]), np.exp(lr[m]), s=9, color=st["color"], marker=st["marker"],
                       edgecolor=SURF, lw=0.4, alpha=0.85, label=role)
        lo, hi = np.exp(min(lr.min(), res[key].min())) * 0.9, np.exp(max(lr.max(), res[key].max())) * 1.1
        ax.plot([lo, hi], [lo, hi], color=MUTED, lw=0.8)
        ax.set_xscale("log"); ax.set_yscale("log")
        ax.set_xlabel("predicted ‖ΔW‖/‖W_0‖"); ax.set_ylabel("observed ‖ΔW‖/‖W_0‖")
        ax.set_title(f"({'a' if key == 'pred_adam' else 'b'}) {title}   R² = {r2:.2f}")
        ax.legend(fontsize=7, loc="upper left")
    ax = axes[2]
    for role, st in ROLE_STYLE.items():
        ls_ = [(r, l) for r in runs for l in r["h"]["layers"] if l["role"] == role]
        ax.scatter([l["fan_in"] for _, l in ls_], [l["delta"] for _, l in ls_], s=9, color=st["color"],
                   marker=st["marker"], edgecolor=SURF, lw=0.4, alpha=0.85, label=role)
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel("fan_in"); ax.set_ylabel("RMS entry displacement δ")
    ax.set_title("(c) per-entry displacement vs fan-in"); ax.legend(fontsize=7)
    fig.suptitle("H3 — How far does Adam move each weight? Predicted vs observed relative change, every layer of every actor")
    fig.tight_layout()
    fig.savefig(out / "h3_displacement.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def fig_h4(runs, out):
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2))
    lay = [l for r in runs for l in r["h"]["layers"]]
    ax = axes[0]
    for role, st in ROLE_STYLE.items():
        el = [l for l in lay if l["role"] == role and np.isfinite(l["alpha_T"]) and np.isfinite(l["alpha_0"])]
        if el:
            ax.scatter([l["alpha_0"] for l in el], [l["alpha_T"] for l in el], s=12, color=st["color"],
                       marker=st["marker"], edgecolor=SURF, lw=0.4, label=role)
    lim = (1.5, max(max(l["alpha_0"] for l in lay if np.isfinite(l["alpha_0"])), 6) + 0.5)
    ax.plot(lim, lim, color=MUTED, lw=0.8); ax.set_xlim(lim); ax.set_ylim(lim)
    ax.axhspan(2, 6, color=MUTED, alpha=0.1, lw=0)
    ax.set_xlabel("α at init"); ax.set_ylabel("α after training")
    ax.set_title("(a) ESD power-law exponent (min dim ≥ 64)"); ax.legend(fontsize=7)
    ax = axes[1]
    rng = np.random.default_rng(1)
    for role, st in ROLE_STYLE.items():
        el = [l for l in lay if l["role"] == role]
        ax.scatter(np.array([l["ksig"] for l in el]) + rng.uniform(-0.3, 0.3, len(el)),
                   np.array([l["spikes_T"] for l in el]) + rng.uniform(-0.3, 0.3, len(el)), s=9,
                   color=st["color"], marker=st["marker"], edgecolor=SURF, lw=0.4, alpha=0.8, label=role)
    ax.set_xscale("symlog", linthresh=1); ax.set_yscale("symlog", linthresh=1)
    ax.set_xlabel("k_sig(ΔW)  (signal directions in the update)")
    ax.set_ylabel("spikes of W_T above shuffled bulk")
    ax.set_title("(b) spectral spikes vs update rank"); ax.legend(fontsize=7)
    fig.suptitle("H4 — Heavy-tailed self-regularisation (Martin & Mahoney 2021)")
    fig.tight_layout()
    fig.savefig(out / "h4_spectra.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def fig_h5(runs, out):
    nl = [r for r in runs if r["d"] > 0]
    ns = sorted({r["n"] for r in nl})
    archs = sorted({(r["w"], r["d"]) for r in nl}, key=arch_order)
    fig, axes = plt.subplots(2, len(ns), figsize=(3.4 * len(ns), 6.2), sharex=True, sharey="row")
    for j, n in enumerate(ns):
        for a in archs:
            rs = [r for r in nl if r["n"] == n and (r["w"], r["d"]) == a]
            x = rs[0]["h"]["steps"] / 1e6
            st = arch_style(*a)
            for i, key in enumerate(("srank", "dormant")):
                Y = np.array([r["h"]["feat"][key] for r in rs])
                axes[i, j].plot(x, Y.mean(0), color=st["color"], ls=st["ls"])
        axes[0, j].set_title(f"n={n}")
        axes[1, j].set_xlabel("env steps (M)")
    axes[0, 0].set_ylabel(f"srank_δ={SRANK_DELTA} / width")
    axes[1, 0].set_ylabel(f"dormant units (τ={DORMANT_TAU})")
    fig.legend(handles=legend_handles(archs), loc="lower center", ncol=len(archs), bbox_to_anchor=(0.5, -0.03))
    fig.suptitle("H5 — Last-hidden-layer feature rank and dormant units over training (on-policy probe states)")
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(out / "h5_features.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def fig_h6(res, out):
    cells = res["cells"]
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.8))
    for ax, key, lab in ((axes[0], "gain", "CKA(last hidden) final − init"),
                         (axes[1], "align", "alignment benefit beyond init")):
        v = res[key]
        for d, mk in ((1, "o"), (3, "s")):
            for w in (16, 64, 256):
                idx = [i for i, c in enumerate(cells) if c[1] == w and c[2] == d]
                ax.scatter(np.full(len(idx), w) * (0.93 if d == 1 else 1.07), v[idx], s=16,
                           color=WIDTH_COLOR[w], marker=mk, edgecolor=SURF, lw=0.5)
            ws = [16, 64, 256]
            ax.plot(np.array(ws) * (0.93 if d == 1 else 1.07),
                    [v[[i for i, c in enumerate(cells) if c[1] == w and c[2] == d]].mean() for w in ws],
                    color=INK2, ls="-" if d == 1 else "--", lw=1.1, label=f"depth {d}")
        ax.axhline(0, color=INK, lw=0.6, alpha=0.5)
        ax.set_xscale("log"); ax.set_xticks([16, 64, 256]); ax.set_xticklabels(["16", "64", "256"]); ax.minorticks_off()
        ax.set_xlabel("width"); ax.set_ylabel(lab); ax.legend(fontsize=7)
    axes[0].set_title("(a) representational convergence"); axes[1].set_title("(b) permutation alignment")
    fig.suptitle("H6 — Do wider actors converge more across seeds, once the init baseline is removed?")
    fig.tight_layout()
    fig.savefig(out / "h6_convergence.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=Path, default=HERE / "__plots_hypotheses__")
    ap.add_argument("--recompute", action="store_true")
    args = ap.parse_args()
    args.out_dir.mkdir(exist_ok=True)
    runs = load_all(args.out_dir / "_cache.pkl", args.recompute)
    print(f"{len(runs)} runs")
    res = run_tests(runs, args.out_dir)
    pattern_map(runs, args.out_dir)
    fig_h1(runs, args.out_dir)
    fig_h2(runs, args.out_dir)
    fig_h3(runs, res, args.out_dir)
    fig_h4(runs, args.out_dir)
    fig_h5(runs, args.out_dir)
    fig_h6(res, args.out_dir)
    print(f"wrote {args.out_dir}")


if __name__ == "__main__":
    main()
