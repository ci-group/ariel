"""Joint analysis of (efficiency, efficacy, width, depth, n) for the 200M directed grid.

One row per run, read from efficiency.csv (written by plot_efficiency.py):
  efficacy   = final targets/episode (mean of last 25% of 200M)
  efficiency = -log10(env steps to convergence). Two definitions (--efficiency):
               conv90 (default): first step where the 3-eval moving average reaches
                 90% of the run's OWN final score (from convergence.csv). Independent
                 of the absolute level reached; runs still improving at 200M have
                 an underestimated final, so their convergence time is too early.
               thr2: first step the moving average reaches 2.0 targets/ep (absolute).
               Runs that never get there are set to the 200M budget (counted below).
  width      = log2(policy width)      (meaningless for linear; MLP-only models)
  depth      = hidden layers, 0 = linear
  n          = insect_n body size (leg pairs - 1)

Analyses
  1. Spearman correlations between all five, all runs and MLP-only.
  2. Linear models with pairwise interactions (MLP runs, standardised predictors)
     for efficacy and for efficiency.
  3. Variance decomposition: how much of each outcome n, architecture, their
     interaction and seed noise account for (nested least-squares R^2).
  4. Efficiency <-> efficacy coupling: between cells (architecture × n means)
     vs within cells (seed-to-seed residuals).
  5. PCA of the standardised 5-D vectors.
  6. Pareto front in (efficiency, efficacy) per n.

Outputs in --out-dir: analysis_5d.txt, fig_5d_by_n.png, fig_5d_corr.png, fig_5d_effects.png
(with --efficiency thr2 the names get a _thr2 suffix)

Usage:
    experiment/mujoco_playground/.venv/bin/python experiment/original_idea/analyse_5d.py \
        --csv __plots_directed_200M_n357_partial__/efficiency.csv
"""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

HERE = Path(__file__).resolve().parent
BUDGET = 227e6          # last eval step of a "200M" run (34 evals)
ARCHS = [(16, 0), (16, 1), (16, 3), (64, 1), (64, 3), (256, 1), (256, 3)]
VARS = ["efficacy", "efficiency", "width", "depth", "n"]
LABEL = {"efficacy": "efficacy\n(final targets/ep)", "efficiency": None,
         "width": "width\n(log2)", "depth": "depth", "n": "n\n(body size)"}
EFF = {  # short label, long description of the steps measure
    "conv90": ("−log10 steps to 90% of final", "env steps to reach 90% of own final"),
    "thr2": ("−log10 steps to 2", "env steps to reach 2 targets/ep"),
}
MODE = "conv90"


def arch_name(w, d):
    return "linear" if d == 0 else f"w{w} d{d}"


def load(csv, mode):
    df = pd.read_csv(csv)
    if mode == "conv90":
        conv = pd.read_csv(csv.parent / "convergence.csv")[
            ["n", "width", "depth", "seed", "steps_to_90pct", "still_improving"]]
        df = df.merge(conv, on=["n", "width", "depth", "seed"], how="left", validate="one_to_one")
        col = "steps_to_90pct"
    else:
        df["still_improving"] = 0
        col = "steps_to_thr"
    df["censored"] = df[col].isna()
    steps = df[col].fillna(BUDGET)
    df["steps_M"] = steps / 1e6
    df["efficiency"] = -np.log10(steps)
    df["efficacy"] = df["final"]
    df["width"] = np.log2(df["width"]).where(df["depth"] > 0, np.nan)
    df["w_raw"] = 2 ** df["width"].fillna(4)
    df["arch"] = [arch_name(int(w), int(d)) for w, d in zip(df["w_raw"], df["depth"])]
    return df


def ols(X, y, names):
    X = np.column_stack([np.ones(len(y)), X])
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    resid = y - X @ beta
    dof = len(y) - X.shape[1]
    s2 = resid @ resid / dof
    se = np.sqrt(np.diag(s2 * np.linalg.inv(X.T @ X)))
    t = beta / se
    p = 2 * stats.t.sf(np.abs(t), dof)
    r2 = 1 - resid @ resid / np.sum((y - y.mean()) ** 2)
    return pd.DataFrame({"beta": beta, "se": se, "t": t, "p": p}, index=["const"] + names), r2


def r2_of(design, y):
    X = np.column_stack([np.ones(len(y))] + design) if design else np.ones((len(y), 1))
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    r = y - X @ beta
    return 1 - r @ r / np.sum((y - y.mean()) ** 2)


def dummies(s):
    return [(s == v).astype(float).values for v in sorted(s.unique())[1:]]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", type=Path, default=HERE / "__plots_directed_200M__" / "efficiency.csv")
    ap.add_argument("--out-dir", type=Path, default=None)
    ap.add_argument("--efficiency", choices=list(EFF), default="conv90")
    args = ap.parse_args()
    global MODE
    MODE = args.efficiency
    LABEL["efficiency"] = "efficiency\n(" + EFF[MODE][0] + ")"
    sfx = "" if MODE == "conv90" else f"_{MODE}"
    if not args.csv.is_absolute():
        args.csv = HERE / args.csv
    out = args.out_dir or args.csv.parent
    df = load(args.csv, MODE)
    mlp = df[df["depth"] > 0].copy()
    L = []
    p = L.append

    seeds = df.groupby("n")["seed"].nunique()
    p(f"runs: {len(df)}  (MLP {len(mlp)}, linear {len(df) - len(mlp)})   seeds per n: "
      + ", ".join(f"n{k}:{v}" for k, v in seeds.items()))
    p(f"efficiency = -log10({EFF[MODE][1]})")
    cens = df[df["censored"]]
    p(f"no convergence time (efficiency set to budget): {len(cens)} -> "
      + (", ".join(f"n{r.n} {r.arch} s{r.seed}" for r in cens.itertuples()) or "none"))
    imp = df[df["still_improving"] == 1]
    if MODE == "conv90":
        p(f"still improving at 200M (90%-of-final reached too early, i.e. efficiency overstated): "
          f"{len(imp)}/{len(df)} runs; by arch: "
          + ", ".join(f"{a} {k}" for a, k in imp.groupby("arch").size().items()))
    p("")

    # ---- 1. correlations ----
    p("1. Spearman rank correlations (runs)")
    for name, d in (("all runs (width undefined for linear -> MLP-only for width)", df), ("MLP runs only", mlp)):
        c = d[VARS].corr(method="spearman")
        p(f"   {name}")
        p("   " + " " * 11 + "".join(f"{v:>11}" for v in VARS))
        for v in VARS:
            p(f"   {v:>11}" + "".join(f"{c.loc[v, u]:11.2f}" for u in VARS))
    p("")

    # ---- 2. linear models, MLP runs ----
    z = lambda s: (s - s.mean()) / s.std()
    Zn, Zw, Zd = z(mlp["n"]), z(mlp["width"]), z(mlp["depth"])
    X = np.column_stack([Zn, Zw, Zd, Zn * Zw, Zn * Zd, Zw * Zd])
    names = ["n", "width", "depth", "n×width", "n×depth", "width×depth"]
    p("2. Linear models on MLP runs, standardised predictors (beta = change in outcome per 1 SD)")
    p("   SDs: n=%.2f, log2 width=%.2f, depth=%.2f" % (mlp["n"].std(), mlp["width"].std(), mlp["depth"].std()))
    coefs = {}
    for y in ("efficacy", "efficiency"):
        tab, r2 = ols(X, mlp[y].values, names)
        coefs[y] = tab
        p(f"   {y}  (R² = {r2:.2f})")
        for k, r in tab.iterrows():
            star = "***" if r.p < 1e-3 else "**" if r.p < 1e-2 else "*" if r.p < 0.05 else ""
            p(f"     {k:>12} {r.beta:+.3f} ± {1.96 * r.se:.3f}   p={r.p:.2g} {star}")
    p("")

    # ---- linear-vs-MLP: separate, since width is undefined at depth 0 ----
    p(f"   linear policy vs mean of all MLPs, per n (efficacy / median {EFF[MODE][1]}, M)")
    for n, g in df.groupby("n"):
        lin, m = g[g.depth == 0], g[g.depth > 0]
        p(f"     n={n}: linear {lin.efficacy.mean():.2f} / {lin.steps_M.median():5.0f}M   "
          f"MLP {m.efficacy.mean():.2f} / {m.steps_M.median():5.0f}M   gap {m.efficacy.mean() - lin.efficacy.mean():+.2f}")
    p("")

    # ---- 3. variance decomposition ----
    p("3. Variance decomposition (all runs; nested R², categorical factors; remainder = seed noise)")
    for y in ("efficacy", "efficiency"):
        v = df[y].values
        r_n = r2_of(dummies(df["n"]), v)
        r_na = r2_of(dummies(df["n"]) + dummies(df["arch"]), v)
        r_a = r2_of(dummies(df["arch"]), v)
        cell = df["n"].astype(str) + "|" + df["arch"]
        r_full = r2_of(dummies(cell), v)
        p(f"   {y:>10}: n alone {r_n:.0%}, arch alone {r_a:.0%}, n + arch {r_na:.0%}, "
          f"+ n×arch interaction {r_full - r_na:.0%}  -> cells explain {r_full:.0%}, seed noise {1 - r_full:.0%}")
    p("")

    # ---- 4. efficiency <-> efficacy coupling ----
    p("4. Efficiency <-> efficacy coupling")
    cells = df.groupby(["n", "arch"])[["efficacy", "efficiency"]].mean()
    rb, pb = stats.spearmanr(cells["efficacy"], cells["efficiency"])
    res = df[["efficacy", "efficiency"]] - df.groupby(["n", "arch"])[["efficacy", "efficiency"]].transform("mean")
    multi = df.groupby(["n", "arch"])["seed"].transform("count") > 1
    rw, pw = stats.spearmanr(res.loc[multi, "efficacy"], res.loc[multi, "efficiency"])
    p(f"   between cells (n × arch means, {len(cells)} cells): Spearman {rb:+.2f}  p={pb:.2g}")
    p(f"   within cells (seed residuals, {multi.sum()} runs):    Spearman {rw:+.2f}  p={pw:.2g}")
    for n, g in df.groupby("n"):
        r, pv = stats.spearmanr(g["efficacy"], g["efficiency"])
        p(f"     n={n}: across runs Spearman {r:+.2f} (p={pv:.2g}, {len(g)} runs)")
    p("")

    # ---- 5. PCA ----
    p("5. PCA of standardised (efficacy, efficiency, width, depth, n), MLP runs")
    Z = mlp[VARS].apply(z).values
    evals, evecs = np.linalg.eigh(np.cov(Z.T))
    order = np.argsort(evals)[::-1]
    evals, evecs = evals[order], evecs[:, order]
    for i in range(3):
        load_ = " ".join(f"{v}={evecs[j, i]:+.2f}" for j, v in enumerate(VARS))
        p(f"   PC{i + 1} {evals[i] / evals.sum():4.0%}  {load_}")
    p("")

    # ---- 6. Pareto ----
    p("6. Pareto front in (efficiency, efficacy) per n, on cell means (arch not dominated on both)")
    for n, g in cells.reset_index().groupby("n"):
        front = [r.arch for r in g.itertuples()
                 if not any((o.efficacy >= r.efficacy) and (o.efficiency >= r.efficiency)
                            and (o.efficacy > r.efficacy or o.efficiency > r.efficiency) for o in g.itertuples())]
        best_e = g.loc[g.efficacy.idxmax(), "arch"]
        best_f = g.loc[g.efficiency.idxmax(), "arch"]
        p(f"   n={n}: front = {', '.join(front):<28} best efficacy {best_e}, fastest {best_f}")

    text = "\n".join(L)
    (out / f"analysis_5d{sfx}.txt").write_text(text + "\n")
    print(text)

    plot_by_n(df, out / f"fig_5d_by_n{sfx}.png")
    plot_corr(df, mlp, out / f"fig_5d_corr{sfx}.png")
    plot_effects(coefs, out / f"fig_5d_effects{sfx}.png")
    print(f"\nwrote analysis_5d{sfx}.txt and figures to {out}")


def colours():
    cmap = plt.get_cmap("viridis")
    return {arch_name(*a): ("k" if a[1] == 0 else cmap((i - 1) / (len(ARCHS) - 2) * 0.9)) for i, a in enumerate(ARCHS)}


def plot_by_n(df, path):
    """Two panels, one measure each (no dual axis): efficacy and steps-to-2 against n, one line per arch."""
    col = colours()
    cell = df.groupby(["arch", "n"]).agg(eff=("efficacy", "mean"), eff_se=("efficacy", "sem"),
                                         st=("steps_M", "median")).reset_index()
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    for a in col:
        g = cell[cell.arch == a].sort_values("n")
        if g.empty:
            continue
        ls = "--" if a == "linear" else "-"
        mk = "s" if a == "linear" else ("o" if a.endswith("d1") else "^")
        axes[0].errorbar(g.n, g.eff, yerr=g.eff_se.fillna(0), color=col[a], ls=ls, marker=mk, lw=2, ms=6, capsize=2, label=a)
        axes[1].plot(g.n, g.st, color=col[a], ls=ls, marker=mk, lw=2, ms=6, label=a)
    # end-of-line labels, nudged apart so close lines don't overlap
    last = cell[cell.n == cell.n.max()].sort_values("eff")
    ys, prev = [], -np.inf
    for v in last.eff:
        prev = max(v, prev + 0.13); ys.append(prev)
    for (a, v), yl in zip(zip(last.arch, last.eff), ys):
        axes[0].annotate(a, (cell.n.max(), v), xytext=(cell.n.max() + 0.25, yl), fontsize=7, va="center",
                         color="0.25", arrowprops=dict(arrowstyle="-", color="0.7", lw=0.6))
    axes[0].set_ylabel("efficacy: final targets / episode")
    axes[1].set_ylabel(f"efficiency: {EFF[MODE][1]}\n(M, median; lower = more efficient)")
    axes[1].set_yscale("log")
    ticks = [t for t in (10, 20, 30, 50, 100, 200) if cell.st.min() * 0.8 <= t <= cell.st.max() * 1.25]
    axes[1].set_yticks(ticks, [str(t) for t in ticks])
    axes[1].minorticks_off()
    ns = sorted(df.n.unique())
    seeds = df.groupby("n")["seed"].nunique()
    for ax in axes:
        ax.set_xlabel("n (body size; legs = 2(n+1))")
        ax.set_xticks(ns, [f"{n}\n({seeds[n]}s)" for n in ns], fontsize=8)
        ax.grid(alpha=0.25, lw=0.6)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    axes[0].set_xlim(min(ns) - 0.3, max(ns) + 1.4)
    axes[1].legend(fontsize=7, frameon=False, ncol=2)
    fig.suptitle("Efficacy and efficiency vs body size, per architecture · error bars = ±1 SE over seeds "
                 "· (Ns) = seeds at that n", fontsize=9)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_corr(df, mlp, path):
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.4))
    for ax, (title, d) in zip(axes, (("all runs", df), ("MLP runs only", mlp))):
        c = d[VARS].corr(method="spearman").values
        im = ax.imshow(c, cmap="RdBu_r", vmin=-1, vmax=1)
        ax.set_xticks(range(5), [LABEL[v] for v in VARS], fontsize=7, rotation=40, ha="right")
        ax.set_yticks(range(5), [LABEL[v] for v in VARS], fontsize=7)
        for i in range(5):
            for j in range(5):
                ax.text(j, i, f"{c[i, j]:+.2f}", ha="center", va="center", fontsize=8,
                        color="white" if abs(c[i, j]) > 0.6 else "0.15")
        ax.set_title(f"Spearman ρ, {title} ({len(d)})", fontsize=9)
    fig.colorbar(im, ax=axes, shrink=0.8, label="Spearman ρ")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_effects(coefs, path):
    """Standardised effects with 95% CI, one panel per outcome (different units -> separate axes)."""
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), sharey=True)
    for ax, (y, tab) in zip(axes, coefs.items()):
        t = tab.drop("const")
        ypos = np.arange(len(t))[::-1]
        ax.axvline(0, color="0.5", lw=0.8)
        ax.errorbar(t.beta, ypos, xerr=1.96 * t.se, fmt="o", color="#2a6f97", ms=7, capsize=3, lw=2)
        ax.set_yticks(ypos, t.index)
        ax.set_title(f"{y}: change per +1 SD of predictor (95% CI)", fontsize=9)
        ax.grid(axis="x", alpha=0.25)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    axes[0].set_xlabel("Δ targets / episode")
    axes[1].set_xlabel(f"Δ {EFF[MODE][0]}   (+0.1 ≈ 21% fewer steps)")
    fig.suptitle("MLP runs: main effects and pairwise interactions", fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()
