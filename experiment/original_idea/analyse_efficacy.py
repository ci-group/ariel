"""Decomposition of efficacy or efficiency by (n, architecture) for the 200M directed grid
(TODO section 3).

--outcome efficacy (default): final targets/episode, mean of evals in the last 25%
    of the budget (same score as plot_grid_200M.py).
--outcome efficiency: -log10(env steps until the 3-eval moving average first
    reaches 90% of the run's own final score), the conv90 definition of
    plot_efficiency.py / analyse_5d.py. Higher = more efficient; +0.1 = 21% fewer
    steps. Runs whose final is < 0.1 (never learned) get the full budget.
    Runs still improving at the end have an underestimated final, so their
    convergence time is too early (the count is reported). Runs come from directed_capacity_sweep_200M
plus the 300M linear / w256 d3 runs truncated to 34 evals (identical eval grid).

Main analysis uses the BALANCED block: n in {1,2,4,6,8} x 7 architectures x
seeds 0-4. There, type I/II/III sums of squares coincide, so the shares are
order-free. n = 3, 5, 7 (1-2 seeds so far) are used only for the hold-out test.

  A. Two-way ANOVA with replication: SS shares, F, p, partial eta^2, omega^2;
     95% bootstrap CIs (resample seeds within each cell); ICC of seeds within
     a cell; Brown-Forsythe test for equal seed noise across cells; shares
     without the noisiest cell and without the linear policy.
  B. The n x arch interaction split into orthogonal architecture contrasts
     (linear vs MLP, width, depth, width x depth, rest), each further split
     into a straight-line trend in n and the remainder; residual heat map.
  C. Smooth model (width, depth, linear flag, n, n^2, interactions) vs the
     one-mean-per-cell ceiling; hold-out prediction of n = 3, 5, 7.
  D. Robustness: shares at 25/50/100/200M budgets, with reward instead of
     targets, and with a last-10% window.
  E. Power: SD of the interaction share for k seeds per cell (parametric sim).

Outputs in --out-dir (default __plots_<outcome>__/): <outcome>_decomposition.txt,
fig_shares.png, fig_interaction.png, fig_shares_by_budget.png

Usage:
    experiment/mujoco_playground/.venv/bin/python experiment/original_idea/analyse_efficacy.py
"""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy import stats

from plot_efficiency import CONV_FRAC, first_crossing
from plot_grid_200M import DATA, N_EVALS, arch_name, truncate
from plot_sweep_stats import load_runs

HERE = Path(__file__).resolve().parent
ARCHS = [(16, 0), (16, 1), (16, 3), (64, 1), (64, 3), (256, 1), (256, 3)]
ANAMES = [arch_name(*a) for a in ARCHS]
NS_BAL = [1, 2, 4, 6, 8]
SEEDS_BAL = [0, 1, 2, 3, 4]
FACTORS = ["n", "arch", "n×arch", "seed noise"]
RNG = np.random.default_rng(0)
OUTCOME = "efficacy"
UNIT = {"efficacy": "targets/ep",
        "efficiency": "−log10 steps to 90% of final"}


# --------------------------------------------------------------------------- #
# data
# --------------------------------------------------------------------------- #
def load_all():
    runs = {}
    for r in load_runs(DATA / "directed_capacity_sweep_200M"):
        runs.setdefault((r["n"], r["w"], r["d"], r["seed"]), r)
    for r in load_runs(DATA / "directed_capacity_sweep_linear300M"):
        runs.setdefault((r["n"], r["w"], r["d"], r["seed"]), truncate(r, N_EVALS))
    return runs


def score(run, budget=None, key="targets_reached", win=0.25, outcome=None, thr=None):
    """Efficacy (final score) or efficiency (-log10 steps to convergence) of one run,
    optionally as if training had stopped at `budget` steps. `thr` switches the
    efficiency target from 90%-of-own-final to an absolute level."""
    x, y = run["steps"], run[key]
    if budget is not None:
        m = x <= budget * 1.0001
        x, y = x[m], y[m]
    final = float(y[x >= (1 - win) * x[-1]].mean())
    if (outcome or OUTCOME) == "efficacy":
        return final
    target = thr if thr is not None else CONV_FRAC * final
    t = first_crossing(x, y, target) if (thr is not None or final >= 0.1) else np.nan
    return -np.log10(x[-1] if np.isnan(t) else max(t, x[1]))


def still_improving(run, win=0.25):
    from plot_grid_200M import TOL_ABS, TOL_REL, run_score
    final, gain = run_score(run)
    return gain > max(TOL_REL * final, TOL_ABS)


def cube(runs, **kw):
    """Y[n, arch, seed] on the balanced block."""
    Y = np.full((len(NS_BAL), len(ARCHS), len(SEEDS_BAL)), np.nan)
    for i, n in enumerate(NS_BAL):
        for j, (w, d) in enumerate(ARCHS):
            for k, s in enumerate(SEEDS_BAL):
                r = runs.get((n, w, d, s))
                if r is not None:
                    Y[i, j, k] = score(r, **kw)
    missing = np.argwhere(np.isnan(Y))
    if len(missing):
        raise SystemExit("balanced block incomplete: " + ", ".join(
            f"n{NS_BAL[i]} {ANAMES[j]} s{SEEDS_BAL[k]}" for i, j, k in missing))
    return Y


# --------------------------------------------------------------------------- #
# A. balanced two-way ANOVA
# --------------------------------------------------------------------------- #
def anova(Y):
    a, b, k = Y.shape
    g = Y.mean()
    cm = Y.mean(2)
    rm, am = cm.mean(1), cm.mean(0)
    ss = {
        "n": b * k * np.sum((rm - g) ** 2),
        "arch": a * k * np.sum((am - g) ** 2),
        "n×arch": k * np.sum((cm - rm[:, None] - am[None, :] + g) ** 2),
        "seed noise": np.sum((Y - cm[:, :, None]) ** 2),
    }
    df = {"n": a - 1, "arch": b - 1, "n×arch": (a - 1) * (b - 1), "seed noise": a * b * (k - 1)}
    sst = np.sum((Y - g) ** 2)
    mse = ss["seed noise"] / df["seed noise"]
    out = {}
    for f in FACTORS:
        row = {"ss": ss[f], "df": df[f], "share": ss[f] / sst}
        if f != "seed noise":
            ms = ss[f] / df[f]
            row |= {"F": ms / mse, "p": stats.f.sf(ms / mse, df[f], df["seed noise"]),
                    "eta_p": ss[f] / (ss[f] + ss["seed noise"]),
                    "omega": (ss[f] - df[f] * mse) / (sst + mse)}
        out[f] = row
    msb = k * np.sum((cm - g) ** 2) / (a * b - 1)
    out["icc"] = (msb - mse) / (msb + (k - 1) * mse)
    return out


def bootstrap_shares(Y, reps=2000):
    """Residual bootstrap: cell means + resampled within-cell residuals, inflated by
    sqrt(k/(k-1)) so resampling doesn't shrink the seed spread (plain resampling of
    5 seeds underestimates within-cell variance by (k-1)/k)."""
    a, b, k = Y.shape
    cm = Y.mean(2, keepdims=True)
    E = (Y - cm) * np.sqrt(k / (k - 1))
    S = np.empty((reps, len(FACTORS)))
    for r in range(reps):
        idx = RNG.integers(0, k, size=(a, b, k))
        Yb = cm + np.take_along_axis(E, idx, axis=2)
        res = anova(Yb)
        S[r] = [res[f]["share"] for f in FACTORS]
    return np.percentile(S, [2.5, 97.5], axis=0)


# --------------------------------------------------------------------------- #
# B. interaction contrasts
# --------------------------------------------------------------------------- #
def arch_contrasts():
    is_lin = np.array([d == 0 for _, d in ARCHS], float)
    mlp = 1 - is_lin
    lw = np.array([np.log2(w) for w, _ in ARCHS])
    dd = np.array([d for _, d in ARCHS], float)
    lw_c = np.where(mlp > 0, lw - lw[mlp > 0].mean(), 0.0)
    d_c = np.where(mlp > 0, dd - dd[mlp > 0].mean(), 0.0)
    raw = {"linear vs MLP": is_lin, "width": lw_c, "depth": d_c, "width×depth": lw_c * d_c}
    basis, out = [np.ones(len(ARCHS)) / np.sqrt(len(ARCHS))], {}
    for name, v in raw.items():
        v = v - sum((v @ u) * u for u in basis)
        v = v / np.linalg.norm(v)
        basis.append(v)
        out[name] = v
    return out


def interaction_split(Y):
    a, b, k = Y.shape
    cm = Y.mean(2)
    R = cm - cm.mean(1, keepdims=True) - cm.mean(0, keepdims=True) + cm.mean()
    total = k * np.sum(R ** 2)
    nvec = np.array(NS_BAL, float)
    nvec = (nvec - nvec.mean()) / np.linalg.norm(nvec - nvec.mean())
    rows, used = [], 0.0
    for name, c in arch_contrasts().items():
        u = R @ c                       # one value per n
        ss = k * np.sum(u ** 2)
        ss_lin = k * (u @ nvec) ** 2
        rows.append((name, ss, ss_lin, ss - ss_lin))
        used += ss
    rows.append(("rest (2 df)", total - used, np.nan, np.nan))
    return R, total, rows


# --------------------------------------------------------------------------- #
# C. smooth model + hold-out
# --------------------------------------------------------------------------- #
def features(n, w, d):
    n, w, d = map(np.asarray, (n, w, d))
    lin = (d == 0).astype(float)
    lw = np.where(d > 0, np.log2(w), 0.0)
    dd = np.where(d > 0, d, 0.0).astype(float)
    n = n.astype(float)
    cols = [np.ones_like(n), lin, lw, dd, lw * dd, n, n ** 2, lin * n, lw * n, dd * n]
    return np.column_stack(cols)


def fit_predict(Xtr, ytr, Xte):
    beta, *_ = np.linalg.lstsq(Xtr, ytr, rcond=None)
    return Xte @ beta, Xtr @ beta


# --------------------------------------------------------------------------- #
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--outcome", choices=list(UNIT), default="efficacy")
    ap.add_argument("--out-dir", type=Path, default=None)
    ap.add_argument("--boot", type=int, default=2000)
    args = ap.parse_args()
    global OUTCOME
    OUTCOME = args.outcome
    args.out_dir = args.out_dir or HERE / f"__plots_{OUTCOME}__"
    args.out_dir.mkdir(exist_ok=True)

    runs = load_all()
    Y = cube(runs)
    L = []
    p = L.append
    a, b, k = Y.shape
    desc = {"efficacy": "efficacy = targets/ep, mean of last 25% of the run",
            "efficiency": f"efficiency = −log10(steps until 3-eval avg reaches {CONV_FRAC:.0%} of own final); "
                          "+0.1 = 21% fewer steps"}[OUTCOME]
    p(f"balanced block: n {NS_BAL} × {b} archs × seeds {SEEDS_BAL} = {Y.size} runs; {desc}")
    if OUTCOME == "efficiency":
        imp = np.array([[[still_improving(runs[(n, w, d, s)]) for s in SEEDS_BAL] for (w, d) in ARCHS]
                        for n in NS_BAL])
        p(f"   still improving at the end (convergence time too early): {imp.sum()}/{imp.size} runs; "
          "per arch: " + ", ".join(f"{ANAMES[j]} {imp[:, j].sum()}" for j in range(len(ARCHS))))
        p(f"   per n: " + ", ".join(f"n{n} {imp[i].sum()}" for i, n in enumerate(NS_BAL)))
        sd_eff = Y.std()
        p(f"   overall SD {sd_eff:.3f} (×{10 ** sd_eff:.2f} in steps); cell means range "
          f"{(10 ** -Y.mean(2)).min() / 1e6:.0f}M – {(10 ** -Y.mean(2)).max() / 1e6:.0f}M steps (geometric)")
    p("")

    # ---- A ----
    res = anova(Y)
    ci = bootstrap_shares(Y, args.boot)
    p("A. Two-way ANOVA (balanced, so shares do not depend on term order)")
    p(f"   {'source':>11} {'df':>4} {'share':>7} {'95% CI (bootstrap)':>19} {'F':>8} {'p':>9} {'partial η²':>11} {'ω²':>6}")
    for i, f in enumerate(FACTORS):
        r = res[f]
        extra = (f"{r['F']:8.1f} {r['p']:9.1e} {r['eta_p']:11.2f} {r['omega']:6.2f}" if f != "seed noise" else "")
        p(f"   {f:>11} {r['df']:4d} {r['share']:7.1%}   [{ci[0, i]:5.1%}, {ci[1, i]:5.1%}] {extra}")
    p(f"   ICC (agreement of two seeds in the same cell) = {res['icc']:.2f}")

    cell_sd = Y.std(2, ddof=1)
    bf = stats.levene(*[Y[i, j] for i in range(a) for j in range(b)], center="median")
    p(f"   equal seed noise across cells? Brown-Forsythe W={bf.statistic:.2f}, p={bf.pvalue:.2g}")
    order = np.dstack(np.unravel_index(np.argsort(-cell_sd, axis=None), cell_sd.shape))[0]
    p("   noisiest cells (seed SD): " + ", ".join(
        f"n{NS_BAL[i]} {ANAMES[j]} {cell_sd[i, j]:.2f}" for i, j in order[:4])
      + f"   median cell SD {np.median(cell_sd):.2f}")
    worst = tuple(order[0])
    Yd = Y.copy()
    Yd[worst] = Y[worst].mean()           # replace the noisiest cell by its mean -> no seed noise there
    rd = anova(Yd)
    p(f"   without seed noise in n{NS_BAL[worst[0]]} {ANAMES[worst[1]]}: "
      + ", ".join(f"{f} {rd[f]['share']:.1%}" for f in FACTORS))
    rm = anova(Y[:, 1:, :])
    p("   MLP architectures only (no linear): "
      + ", ".join(f"{f} {rm[f]['share']:.1%}" for f in FACTORS))
    p("")

    # ---- B ----
    R, ss_int, rows = interaction_split(Y)
    p(f"B. Interaction (n×arch, {res['n×arch']['share']:.1%} of total) split into architecture contrasts")
    p(f"   {'contrast × n':>16} {'% of interaction':>17} {'straight-line in n':>19} {'curved in n':>12}")
    for name, ss, sl, sc in rows:
        tail = f"{sl / ss_int:19.0%} {sc / ss_int:12.0%}" if not np.isnan(sl) else ""
        p(f"   {name:>16} {ss / ss_int:17.0%} {tail}")
    big = np.dstack(np.unravel_index(np.argsort(-np.abs(R), axis=None), R.shape))[0][:5]
    p(f"   largest cell deviations from additive ({UNIT[OUTCOME]}): " + ", ".join(
        f"n{NS_BAL[i]} {ANAMES[j]} {R[i, j]:+.2f}" for i, j in big))
    p("")

    # ---- C ----
    allkeys = sorted(runs)
    n_, w_, d_, s_ = map(np.array, zip(*allkeys))
    y_ = np.array([score(runs[key]) for key in allkeys])
    bal = np.isin(n_, NS_BAL) & np.isin(s_, SEEDS_BAL)
    X = features(n_, w_, d_)
    _, yhat = fit_predict(X[bal], y_[bal], X[bal])
    r2_smooth = 1 - np.sum((y_[bal] - yhat) ** 2) / np.sum((y_[bal] - y_[bal].mean()) ** 2)
    r2_cell = 1 - res["seed noise"]["share"]
    p("C. Smooth model vs one-mean-per-cell (balanced block)")
    p(f"   smooth (linear flag, log2 width, depth, width×depth, n, n², flag×n, width×n, depth×n; 10 params): "
      f"R² = {r2_smooth:.2f}")
    p(f"   cell means (35 params, the ceiling):                                                  R² = {r2_cell:.2f}")
    p(f"   -> smooth model captures {r2_smooth / r2_cell:.0%} of the explainable variance")

    hold = np.isin(n_, [3, 5, 7])
    if hold.any():
        pred, _ = fit_predict(X[bal], y_[bal], X[hold])
        # per-arch straight line in n, fit on balanced n (more flexible in arch, rigid in n)
        p("   hold-out: fit on n ∈ {1,2,4,6,8}, predict n ∈ {3,5,7} (cell means; seeds available)")
        p(f"   {'cell':>14} {'seeds':>5} {'observed':>9} {'smooth':>7} {'per-arch line':>14} {'interp.':>8}")
        errs = {"smooth": [], "line": [], "interp": []}
        pooled_sd = np.sqrt(res["seed noise"]["ss"] / res["seed noise"]["df"])
        for n in (3, 5, 7):
            for j, (w, d) in enumerate(ARCHS):
                m = hold & (n_ == n) & (w_ == w) & (d_ == d)
                if not m.any():
                    continue
                obs = y_[m].mean()
                sm = pred[(n_[hold] == n) & (w_[hold] == w) & (d_[hold] == d)].mean()
                cmj = Y[:, j, :].mean(1)
                line = np.polyval(np.polyfit(NS_BAL, cmj, 1), n)
                interp = np.interp(n, NS_BAL, cmj)
                for key_, v in (("smooth", sm), ("line", line), ("interp", interp)):
                    errs[key_].append((obs - v, m.sum()))
                p(f"   {f'n{n} ' + ANAMES[j]:>14} {m.sum():5d} {obs:9.2f} {sm:7.2f} {line:14.2f} {interp:8.2f}")
        for key_, e in errs.items():
            e_ = np.array([x for x, _ in e])
            noise = np.sqrt(np.mean([pooled_sd ** 2 / c for _, c in e]))
            p(f"   RMSE {key_:>7}: {np.sqrt(np.mean(e_ ** 2)):.2f}   mean error {e_.mean():+.2f}   "
              f"(seed noise alone would give ≈ {noise:.2f})")
    p("")

    # ---- D ----
    p("D. Robustness of the shares")
    budgets = [25e6, 50e6, 100e6, None]   # None = full run (34 evals, ~227M), as in section A
    if OUTCOME == "efficiency":
        # 25M = 4 evals: nearly every run "converges" at the same eval, variance ~0, shares meaningless
        budgets = budgets[1:]
        p("   (25M skipped for efficiency: only 4 evals, so convergence times are all the same eval)")
    by_budget = []
    for B in budgets:
        rB = anova(cube(runs, budget=B))
        by_budget.append([rB[f]["share"] for f in FACTORS])
        p(f"   budget {'full' if B is None else f'{B / 1e6:.0f}M':>5}:  " + ", ".join(f"{f} {rB[f]['share']:5.1%}" for f in FACTORS)
          + f"   ICC {rB['icc']:.2f}")
    variants = [("reward instead of targets", {"key": "reward"}), ("last-10% window", {"win": 0.10})]
    if OUTCOME == "efficiency":
        variants += [("85% of final", {"_frac": 0.85}), ("95% of final", {"_frac": 0.95}),
                     ("absolute: 2 targets/ep", {"thr": 2.0})]
    for label, kw in variants:
        if "_frac" in kw:
            old, frac = CONV_FRAC, kw.pop("_frac")
            globals()["CONV_FRAC"] = frac
            rr = anova(cube(runs, **kw))
            globals()["CONV_FRAC"] = old
            p(f"   {label:>26}:  " + ", ".join(f"{f} {rr[f]['share']:5.1%}" for f in FACTORS))
            continue
        rr = anova(cube(runs, **kw))
        p(f"   {label:>26}:  " + ", ".join(f"{f} {rr[f]['share']:5.1%}" for f in FACTORS))
    p("")

    # ---- E ----
    p("E. Power: precision of the interaction share vs seeds per cell (parametric simulation from the")
    p("   observed cell means and pooled seed SD; 1000 sims each). Only the width is meaningful: the")
    p("   observed cell means already contain seed noise, so the simulated share's centre is biased up.")
    cm = Y.mean(2)
    sd = np.sqrt(res["seed noise"]["ss"] / res["seed noise"]["df"])
    for kk in (2, 3, 5, 8, 10, 15):
        sh = [anova(cm[:, :, None] + RNG.normal(0, sd, size=(a, b, kk)))["n×arch"]["share"] for _ in range(1000)]
        lo, hi = np.percentile(sh, [2.5, 97.5])
        p(f"   {kk:2d} seeds per cell: interaction share known to ± {(hi - lo) / 2:.1%} (95%)")

    text = "\n".join(L)
    (args.out_dir / f"{OUTCOME}_decomposition.txt").write_text(text + "\n")
    print(text)

    plot_shares(res, ci, rd, rm, args.out_dir / "fig_shares.png")
    plot_interaction(R, args.out_dir / "fig_interaction.png")
    plot_budget([b or 227e6 for b in budgets], np.array(by_budget), args.out_dir / "fig_shares_by_budget.png")
    print(f"\nwrote {args.out_dir}")


# --------------------------------------------------------------------------- #
# figures
# --------------------------------------------------------------------------- #
COL = {"n": "#3a7ca5", "arch": "#d1495b", "n×arch": "#edae49", "seed noise": "#9aa0a6"}


def _clean(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)


def plot_shares(res, ci, rd, rm, path):
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8), gridspec_kw={"width_ratios": [1, 1.3]})
    ax = axes[0]
    x = np.arange(len(FACTORS))
    v = [res[f]["share"] for f in FACTORS]
    ax.bar(x, v, width=0.6, color=[COL[f] for f in FACTORS], edgecolor="white", linewidth=2)
    ax.errorbar(x, v, yerr=[np.array(v) - ci[0], ci[1] - np.array(v)], fmt="none", ecolor="0.2", capsize=4, lw=1.5)
    for xi, vi in zip(x, v):
        ax.text(xi, vi / 2, f"{vi:.0%}", ha="center", va="center", fontsize=9, color="white")
    ax.set_xticks(x, FACTORS)
    ax.set_ylabel(f"share of {OUTCOME} variance")
    ax.set_ylim(0, 0.8)
    ax.set_title("Balanced block (175 runs) · bars = 95% bootstrap CI", fontsize=9)
    ax.grid(axis="y", alpha=0.25)
    _clean(ax)

    ax = axes[1]
    variants = [("all 7 archs", res), ("noisiest cell\nwithout seed noise", rd), ("MLPs only\n(no linear)", rm)]
    left = np.zeros(len(variants))
    for f in FACTORS:
        vals = np.array([r[f]["share"] for _, r in variants])
        ax.barh(range(len(variants)), vals, left=left, color=COL[f], edgecolor="white", linewidth=2, label=f)
        for i, (vv, ll) in enumerate(zip(vals, left)):
            if vv > 0.06:
                ax.text(ll + vv / 2, i, f"{vv:.0%}", ha="center", va="center", fontsize=8, color="white")
        left += vals
    ax.set_yticks(range(len(variants)), [n for n, _ in variants], fontsize=8)
    ax.invert_yaxis()
    ax.set_xlim(0, 1)
    ax.set_xlabel(f"share of {OUTCOME} variance")
    ax.legend(ncol=4, fontsize=8, frameon=False, loc="lower center", bbox_to_anchor=(0.5, 1.0))
    _clean(ax)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_interaction(R, path):
    fig, ax = plt.subplots(figsize=(7.5, 3.8))
    lim = np.abs(R).max()
    im = ax.imshow(R.T, cmap="RdBu", vmin=-lim, vmax=lim, aspect="auto")
    ax.set_xticks(range(len(NS_BAL)), [f"n={n}" for n in NS_BAL])
    ax.set_yticks(range(len(ANAMES)), ANAMES)
    for i in range(R.shape[0]):
        for j in range(R.shape[1]):
            ax.text(i, j, f"{R[i, j]:+.2f}", ha="center", va="center", fontsize=8,
                    color="white" if abs(R[i, j]) > 0.6 * lim else "0.15")
    fig.colorbar(im, ax=ax, label=f"{UNIT[OUTCOME]} above (+) or below (−)\nthe additive n + arch prediction")
    ax.set_title("Interaction: cell mean − n effect − arch effect + grand mean (5 seeds per cell)", fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_budget(budgets, S, path):
    fig, ax = plt.subplots(figsize=(6.5, 3.8))
    xb = np.array(budgets) / 1e6
    for i, f in enumerate(FACTORS):
        ax.plot(xb, S[:, i], marker="o", lw=2, ms=7, color=COL[f])
        ax.annotate(f, (xb[-1], S[-1, i]), xytext=(8, 0), textcoords="offset points", va="center",
                    fontsize=8, color="0.25")
    ax.set_xscale("log")
    ax.set_xticks(xb, [f"{x:.0f}M" for x in xb[:-1]] + [f"full\n({xb[-1]:.0f}M)"])
    ax.minorticks_off()
    ax.set_xlim(xb[0] * 0.85, xb[-1] * 1.6)
    ax.set_ylim(0, None)
    ax.set_xlabel(f"training budget at which {OUTCOME} is scored")
    ax.set_ylabel(f"share of {OUTCOME} variance")
    ax.set_title("How the decomposition changes during training (balanced block)", fontsize=9)
    ax.grid(alpha=0.25)
    _clean(ax)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()
