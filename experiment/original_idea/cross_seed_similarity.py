"""Cross-seed similarity of the PPO actors in the directed 200M capacity sweep.

Question: do different seeds of the same (n, width, depth) cell converge to the
same solution — same actions, same hidden representations, same weights up to
permutation — and does that change with width, depth and morphology?

Inputs
  * on-policy raw "state" observations from collect_probe_states.py (GPU): for each
    n, states visited by all 35 runs of that n (7 archs x 5 seeds), 128 per run,
    so every comparison at n uses the same, balanced reference set.
  * actor params at the 200M eval point (snapshot 34; snapshot 0 = initialisation),
    same run set and score as plot_grid_200M.py / weight_stats.py.
Every actor sees the same raw states through *its own* observation normaliser, so
all comparisons are function-level.

Per seed pair within a cell (10 pairs for 5 seeds), at the final params and — as
the chance baseline — at the two seeds' initial params (same states, same
normalisers):
  act_corr       mean over action dims of Pearson r between deterministic actions
                 tanh(mu_a), tanh(mu_b) across states
  act_absdiff    mean |tanh(mu_a) - tanh(mu_b)|  (actions are in [-1, 1])
  cka_<layer>    linear CKA between post-activation hidden layers at the same depth
                 (h1, h2, h3) and between the pre-tanh means (mu)
  match_<layer>  mean Pearson r of hidden units after optimal one-to-one matching
                 (Hungarian on the unit-unit correlation matrix)
  wdist_raw      ||theta_a - theta_b|| / rms(||theta_a||, ||theta_b||); 2-norm
                 of the whole actor after re-expressing the first layer in a common
                 normaliser per n (mean of all runs' normalisers; constant inputs
                 dropped). Two independent random vectors give sqrt(2) ~ 1.41.
  wdist_aligned  the same after permuting b's hidden units onto a's using the
                 activation matching above (linear nets have nothing to permute).

Statistics (stats.txt): per-cell tables (final and init), final-vs-init Wilcoxon
over cells, architecture effects on cell means (OLS: log2 width + depth + n fixed
effects), seed consensus vs score within cell (permutation test, seeds' scores
shuffled within cells), cell-level agreement vs score mean / spread, and the
within- vs between-architecture action agreement per n.

Outputs in __plots_cross_seed__/:
    pairs.csv, seeds.csv, arch_agreement.csv, stats.txt,
    similarity_by_n.png, cka_by_layer.png, arch_agreement.png, consensus_vs_score.png

Usage (after collect_probe_states.py):
    experiment/mujoco_playground/.venv/bin/python experiment/original_idea/cross_seed_similarity.py
"""

import argparse
import itertools
import warnings
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from brax.io import model
from scipy import stats
from scipy.optimize import linear_sum_assignment

from plot_grid_200M import arch_name
from weight_stats import (CONST_STD, INK, LINEAR_COLOR, SEQ, SOURCES, SURF, arch_order, arch_style,
                          collect, holm, layers_of, legend_handles, swish)

warnings.filterwarnings("ignore", "Mean of empty slice")  # linear cells have no hidden layers
HERE = Path(__file__).resolve().parent
PER_RUN = 128
PAIR_METRICS = ("act_corr", "act_absdiff", "cka_mu", "cka_last", "match_last", "wdist_raw", "wdist_aligned")


# ---------------------------------------------------------------- similarity measures
def cka(X, Y):
    X = X - X.mean(0)
    Y = Y - Y.mean(0)
    den = np.linalg.norm(X.T @ X) * np.linalg.norm(Y.T @ Y)
    return float(np.linalg.norm(X.T @ Y) ** 2 / den) if den > 0 else np.nan


def corr_matrix(X, Y):
    X = X - X.mean(0)
    Y = Y - Y.mean(0)
    sx, sy = np.linalg.norm(X, axis=0), np.linalg.norm(Y, axis=0)
    C = (X.T @ Y) / np.maximum(np.outer(sx, sy), 1e-12)
    C[sx < 1e-8, :] = 0.0
    C[:, sy < 1e-8] = 0.0
    return C


def match_units(Ha, Hb):
    """Optimal one-to-one unit matching; returns (mean matched r, perm with b[perm] ~ a)."""
    C = corr_matrix(Ha, Hb)
    rows, cols = linear_sum_assignment(-C)
    perm = np.empty(Ha.shape[1], int)
    perm[rows] = cols
    return float(C[rows, cols].mean()), perm


def act_corr(Aa, Ab):
    r = [np.corrcoef(Aa[:, j], Ab[:, j])[0, 1] for j in range(Aa.shape[1])
         if Aa[:, j].std() > 1e-8 and Ab[:, j].std() > 1e-8]
    return float(np.mean(r)) if r else np.nan


# ---------------------------------------------------------------- per-run state
class Actor:
    """Actor params at one snapshot + its normaliser, evaluated on raw states."""

    def __init__(self, layers, mean, std):
        self.layers, self.mean, self.std = layers, mean, std

    def forward(self, S, const):
        u = (S - self.mean) / self.std
        u[:, const] = 0.0
        hs = []
        h = u
        for W, b in self.layers[:-1]:
            h = swish(h @ W + b)
            hs.append(h)
        out = h @ self.layers[-1][0] + self.layers[-1][1]
        A = out.shape[1] // 2
        return hs, out[:, :A]

    def common_layers(self, m_c, s_c, const):
        """First layer re-expressed for inputs normalised by (m_c, s_c); constant inputs dropped."""
        W, b = self.layers[0]
        W1 = W * (s_c / self.std)[:, None]
        b1 = b + (((m_c - self.mean) / self.std)[~const]) @ W[~const]
        return [(W1[~const], b1)] + list(self.layers[1:])


def flat(layers):
    return np.concatenate([np.concatenate([W.ravel(), b]) for W, b in layers])


def permute(layers, perms):
    out, prev = [], None
    for i, (W, b) in enumerate(layers):
        if prev is not None:
            W = W[prev]
        if i < len(layers) - 1:
            W, b = W[:, perms[i]], b[perms[i]]
            prev = perms[i]
        out.append((W, b))
    return out


def wdist(la, lb):
    a, b = flat(la), flat(lb)
    return float(np.linalg.norm(a - b) / np.sqrt(0.5 * (a @ a + b @ b)))


def pair_metrics(xa, xb, la_c, lb_c):
    """xa/xb: (hidden acts, mu) for the two actors; la_c/lb_c: common-normaliser layers."""
    (ha, mua), (hb, mub) = xa, xb
    m = {"act_corr": act_corr(np.tanh(mua), np.tanh(mub)),
         "act_absdiff": float(np.abs(np.tanh(mua) - np.tanh(mub)).mean()),
         "cka_mu": cka(mua, mub)}
    perms = []
    for k, (Ha, Hb) in enumerate(zip(ha, hb)):
        m[f"cka_h{k + 1}"] = cka(Ha, Hb)
        r, p = match_units(Ha, Hb)
        m[f"match_h{k + 1}"] = r
        perms.append(p)
    m["cka_last"] = m[f"cka_h{len(ha)}"] if ha else np.nan
    m["match_last"] = m[f"match_h{len(ha)}"] if ha else np.nan
    m["wdist_raw"] = wdist(la_c, lb_c)
    m["wdist_aligned"] = wdist(la_c, permute(lb_c, perms)) if ha else m["wdist_raw"]
    return m


# ---------------------------------------------------------------- driver
def load_actors(runs):
    paths = {}
    for data_dir, n_snap in SOURCES:
        for sub in data_dir.iterdir():
            paths[sub.name] = (sub, n_snap)
    for r in runs:
        sub, n_snap = paths[r["dir"]]
        snaps = model.load_params(str(sub / "params_snapshots.pkl"))
        if n_snap is not None:
            snaps = snaps[:n_snap]
        norm = snaps[-1][1][0]
        mean = np.asarray(norm.mean["state"], np.float64)
        std = np.asarray(norm.std["state"], np.float64)
        r["final"] = Actor(layers_of(snaps[-1][1][1]), mean, std)
        r["init"] = Actor(layers_of(snaps[0][1][1]), mean, std)


def analyse_n(n, runs, states_path, rng):
    z = np.load(states_path)
    dirs = list(z["dirs"])
    by_dir = {r["dir"]: r for r in runs}
    assert set(dirs) == set(by_dir), f"n={n}: state file runs differ from score runs"
    pick = np.concatenate([rng.choice(np.flatnonzero(z["run"] == i), PER_RUN, replace=False)
                           for i in range(len(dirs))])
    S = z["states"][pick].astype(np.float64)
    m_c = np.mean([r["final"].mean for r in runs], axis=0)
    s_c = np.mean([r["final"].std for r in runs], axis=0)
    const = s_c <= CONST_STD
    fwd = {(r["dir"], which): r[which].forward(S, const) for r in runs for which in ("final", "init")}
    com = {(r["dir"], which): r[which].common_layers(m_c, s_c, const)
           for r in runs for which in ("final", "init")}

    pairs = []
    cells = defaultdict(list)
    for r in runs:
        cells[(r["w"], r["d"])].append(r)
    for (w, d), rs in cells.items():
        for a, b in itertools.combinations(sorted(rs, key=lambda r: r["seed"]), 2):
            row = {"n": n, "w": w, "d": d, "seed_a": a["seed"], "seed_b": b["seed"],
                   "score_a": a["score"], "score_b": b["score"]}
            for which in ("final", "init"):
                pm = pair_metrics(fwd[(a["dir"], which)], fwd[(b["dir"], which)],
                                  com[(a["dir"], which)], com[(b["dir"], which)])
                row.update({f"{k}_{which}": v for k, v in pm.items()})
            pairs.append(row)

    # action agreement between every pair of runs at this n (final params)
    order = sorted(runs, key=lambda r: (arch_order((r["w"], r["d"])), r["seed"]))
    acts = [np.tanh(fwd[(r["dir"], "final")][1]) for r in order]
    R = np.full((len(order), len(order)), np.nan)
    for i, j in itertools.combinations(range(len(order)), 2):
        R[i, j] = R[j, i] = act_corr(acts[i], acts[j])
    labels = [(r["w"], r["d"]) for r in order]
    return pairs, R, labels


def cell_table(pairs, key, ns, archs, lines, title, fmt="{:5.2f}"):
    lines.append(title)
    lines.append(f"{'arch':>9} " + " ".join(f"{'n=' + str(n):>17}" for n in ns))
    for a in archs:
        row = []
        for n in ns:
            ps = [p for p in pairs if p["n"] == n and (p["w"], p["d"]) == a]
            f = np.array([p[f"{key}_final"] for p in ps], float)
            i = np.array([p[f"{key}_init"] for p in ps], float)
            row.append(f"{fmt.format(np.nanmean(f))} ({fmt.format(np.nanmean(i))})"
                       if ps and np.isfinite(f).any() else "")
        lines.append(f"{arch_name(*a):>9} " + " ".join(f"{c:>17}" for c in row))
    lines.append("")


def ols(X, y, names):
    X = np.column_stack([np.ones(len(y))] + X)
    coef, *_ = np.linalg.lstsq(X, y, rcond=None)
    res = y - X @ coef
    dof = len(y) - X.shape[1]
    cov = res @ res / dof * np.linalg.inv(X.T @ X)
    se = np.sqrt(np.diag(cov))
    tq = stats.t.ppf(0.975, dof)
    return {nm: (coef[k + 1], tq * se[k + 1], 2 * stats.t.sf(abs(coef[k + 1] / se[k + 1]), dof))
            for k, nm in enumerate(names)}


def seed_consensus(pairs, key):
    """Per seed: mean similarity to the other seeds of its cell."""
    acc = defaultdict(list)
    score = {}
    for p in pairs:
        for s, sc in ((p["seed_a"], p["score_a"]), (p["seed_b"], p["score_b"])):
            acc[(p["n"], p["w"], p["d"], s)].append(p[f"{key}_final"])
            score[(p["n"], p["w"], p["d"], s)] = sc
    return {k: (float(np.mean(v)), score[k]) for k, v in acc.items()}


def within_cell_test(cons, n_perm=20000, seed=0):
    cells = defaultdict(list)
    for (n, w, d, s), (c, sc) in cons.items():
        if np.isfinite(c):
            cells[(n, w, d)].append((c, sc))
    C = [np.array(v) for v in cells.values() if len(v) > 2]
    x = np.concatenate([v[:, 0] - v[:, 0].mean() for v in C])
    ys = [v[:, 1] - v[:, 1].mean() for v in C]
    rho = stats.spearmanr(x, np.concatenate(ys))[0]
    rng = np.random.default_rng(seed)
    null = np.array([stats.spearmanr(x, np.concatenate([rng.permutation(y) for y in ys]))[0]
                     for _ in range(n_perm)])
    return float(rho), float((np.abs(null) >= abs(rho)).mean()), len(x), x, np.concatenate(ys)


def write_stats(pairs, R_all, out):
    ns = sorted({p["n"] for p in pairs})
    archs = sorted({(p["w"], p["d"]) for p in pairs}, key=arch_order)
    L = [f"cross-seed similarity — {len(pairs)} seed pairs in {len({(p['n'], p['w'], p['d']) for p in pairs})} cells, "
         f"{PER_RUN} on-policy states per run pooled per n; tables: final (init baseline), mean over pairs", ""]
    cell_table(pairs, "act_corr", ns, archs, L, "action agreement r(tanh μ_a, tanh μ_b)")
    cell_table(pairs, "act_absdiff", ns, archs, L, "mean |Δ action| (actions in [−1, 1])")
    cell_table(pairs, "cka_mu", ns, archs, L, "linear CKA of pre-tanh action means μ")
    cell_table(pairs, "cka_last", ns, archs, L, "linear CKA of last hidden layer")
    cell_table(pairs, "match_last", ns, archs, L, "mean matched-unit r, last hidden layer (Hungarian)")
    cell_table(pairs, "wdist_raw", ns, archs, L, "relative weight distance, unaligned (√2 = unrelated)")
    cell_table(pairs, "wdist_aligned", ns, archs, L, "relative weight distance, permutation-aligned")

    cellm = defaultdict(dict)
    for (n, w, d) in {(p["n"], p["w"], p["d"]) for p in pairs}:
        ps = [p for p in pairs if (p["n"], p["w"], p["d"]) == (n, w, d)]
        for k in PAIR_METRICS:
            for which in ("final", "init"):
                cellm[(n, w, d)][f"{k}_{which}"] = float(np.nanmean([p[f"{k}_{which}"] for p in ps]))
        sc = sorted({(p["seed_a"], p["score_a"]) for p in ps} | {(p["seed_b"], p["score_b"]) for p in ps})
        cellm[(n, w, d)]["score_mean"] = float(np.mean([s for _, s in sc]))
        cellm[(n, w, d)]["score_sd"] = float(np.std([s for _, s in sc], ddof=1))

    L.append("final vs init (Wilcoxon signed-rank over cell means)")
    for k in PAIR_METRICS:
        v = np.array([(c[f"{k}_final"], c[f"{k}_init"]) for c in cellm.values()])
        v = v[np.isfinite(v).all(1)]
        p = stats.wilcoxon(v[:, 0], v[:, 1]).pvalue
        L.append(f"  {k:<14} final {v[:, 0].mean():6.3f}  init {v[:, 1].mean():6.3f}  "
                 f"final>init in {np.mean(v[:, 0] > v[:, 1]):4.0%} of {len(v)} cells  p={p:.1e}")
    L.append("")

    L.append("architecture effects on cell-mean similarity (non-linear cells, OLS with n fixed effects)")
    L.append("  coefficients: per doubling of width, and depth 3 vs depth 1; 95% CI")
    keys = [k for k in cellm if k[2] > 0]
    for k in PAIR_METRICS:
        y = np.array([cellm[c][f"{k}_final"] for c in keys])
        X = [np.log2([c[1] for c in keys]), np.array([c[2] == 3 for c in keys], float)]
        X += [np.array([c[0] == n for c in keys], float) for n in ns[1:]]
        res = ols(X, y, ["log2w", "d3"] + [f"n{n}" for n in ns[1:]])
        L.append(f"  {k:<14} width ×2: {res['log2w'][0]:+.3f} ± {res['log2w'][1]:.3f} (p={res['log2w'][2]:.1e})"
                 f"   depth 3: {res['d3'][0]:+.3f} ± {res['d3'][1]:.3f} (p={res['d3'][2]:.1e})"
                 + (f"   n={ns[-1]} vs n={ns[0]}: {res[f'n{ns[-1]}'][0]:+.3f}" if len(ns) > 1 else ""))
    L.append("")

    L.append("seed consensus vs score within cell: a seed's mean similarity to its cell-mates vs its")
    L.append("score, both de-meaned per cell; Spearman ρ, p from 20000 within-cell score shuffles")
    tests = {}
    for k in ("act_corr", "cka_mu", "cka_last", "wdist_aligned"):
        rho, p, m, x, y = within_cell_test(seed_consensus(pairs, k))
        tests[k] = (rho, p, m, x, y)
    ph = holm([t[1] for t in tests.values()])
    for (k, (rho, p, m, _, _)), h in zip(tests.items(), ph):
        L.append(f"  {k:<14} ρ = {rho:+.2f}  p_perm = {p:.3f}  p_holm = {h:.3f}  ({m} seeds)")
    L.append("")

    L.append("cell level (35 cells; confounded with architecture): Spearman ρ")
    for k in ("act_corr", "cka_mu", "wdist_aligned"):
        x = np.array([c[f"{k}_final"] for c in cellm.values()])
        for tgt in ("score_mean", "score_sd"):
            y = np.array([c[tgt] for c in cellm.values()])
            r, p = stats.spearmanr(x, y)
            L.append(f"  {k:<14} vs {tgt:<10} ρ = {r:+.2f}  p = {p:.1e}")
    L.append("")

    L.append("action agreement within vs between architectures (final params, all run pairs at n)")
    for n, (R, labels) in R_all.items():
        same = np.array([[a == b for b in labels] for a in labels])
        off = ~np.eye(len(labels), dtype=bool)
        L.append(f"  n={n}: same arch {np.nanmean(R[same & off]):.3f}   different arch {np.nanmean(R[~same]):.3f}"
                 f"   (MW p={stats.mannwhitneyu(R[same & off], R[~same]).pvalue:.1e}; pairs not independent)")
    L.append("")
    (out / "stats.txt").write_text("\n".join(L) + "\n")
    print("\n".join(L))
    return tests


# ---------------------------------------------------------------- plots
def plot_by_n(pairs, path):
    ns = sorted({p["n"] for p in pairs})
    archs = sorted({(p["w"], p["d"]) for p in pairs}, key=arch_order)
    panels = (("act_corr", "action agreement r"), ("cka_mu", "CKA of action means μ"),
              ("cka_last", "CKA, last hidden layer"), ("match_last", "matched-unit r, last hidden"),
              ("wdist_aligned", "weight distance, aligned"))
    fig, axes = plt.subplots(1, len(panels), figsize=(3.5 * len(panels), 3.4), squeeze=False)
    axes = axes[0]
    for ax, (k, lab) in zip(axes, panels):
        for a in archs:
            st = arch_style(*a)
            for which, ls, lw, alpha in (("final", st["ls"], 1.6, 1.0), ("init", ":", 0.9, 0.55)):
                xs, ms = [], []
                for n in ns:
                    v = [p[f"{k}_{which}"] for p in pairs if p["n"] == n and (p["w"], p["d"]) == a]
                    if v and np.isfinite(v).all():
                        xs.append(n); ms.append(np.mean(v))
                if xs:
                    ax.plot(xs, ms, color=st["color"], ls=ls, lw=lw, alpha=alpha,
                            marker=st["marker"] if which == "final" else None)
        if k.startswith("wdist"):
            ax.axhline(np.sqrt(2), color=INK, lw=0.6, alpha=0.4)
        ax.set_title(lab); ax.set_xlabel("n (leg pairs)"); ax.set_xticks(ns)
    hs = legend_handles(archs) + [plt.Line2D([], [], color=LINEAR_COLOR, ls=":", lw=0.9, label="same arch at init")]
    fig.legend(handles=hs, loc="lower center", ncol=len(hs), bbox_to_anchor=(0.5, -0.05))
    fig.suptitle("How similar are different seeds of the same architecture? (mean over the 10 seed pairs per cell)")
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_by_layer(pairs, path):
    ns = sorted({p["n"] for p in pairs})
    archs = sorted({(p["w"], p["d"]) for p in pairs}, key=arch_order)
    xlab = ["h1", "h2", "h3", "μ"]
    fig, axes = plt.subplots(1, len(ns), figsize=(3.2 * len(ns), 3.3), sharey=True, squeeze=False)
    axes = axes[0]
    for ax, n in zip(axes, ns):
        for a in archs:
            w, d = a
            keys = [f"cka_h{i + 1}" for i in range(d)] + ["cka_mu"]
            xs = [i for i in range(d)] + [3]
            st = arch_style(*a)
            for which, ls, lw, alpha in (("final", st["ls"], 1.6, 1.0), ("init", ":", 0.9, 0.55)):
                ps = [p for p in pairs if p["n"] == n and (p["w"], p["d"]) == a]
                ys = [np.mean([p[f"{k}_{which}"] for p in ps]) for k in keys]
                ax.plot(xs, ys, color=st["color"], ls=ls, lw=lw, alpha=alpha,
                        marker=st["marker"] if which == "final" else None)
        ax.set_xticks(range(4)); ax.set_xticklabels(xlab)
        ax.set_title(f"n={n}"); ax.set_xlabel("layer")
    axes[0].set_ylabel("linear CKA between seeds")
    hs = legend_handles(archs) + [plt.Line2D([], [], color=LINEAR_COLOR, ls=":", lw=0.9, label="same arch at init")]
    fig.legend(handles=hs, loc="lower center", ncol=len(hs), bbox_to_anchor=(0.5, -0.06))
    fig.suptitle("Representational similarity between seeds, layer by layer")
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_arch_agreement(R_all, path, csv_path):
    ns = sorted(R_all)
    archs = sorted(set(R_all[ns[0]][1]), key=arch_order)
    mats = {}
    with open(csv_path, "w") as f:
        f.write("n,arch_a,arch_b,mean_act_corr\n")
        for n in ns:
            R, labels = R_all[n]
            lab = np.array([archs.index(l) for l in labels])
            M = np.zeros((len(archs), len(archs)))
            for i in range(len(archs)):
                for j in range(len(archs)):
                    blk = R[np.ix_(lab == i, lab == j)]
                    M[i, j] = np.nanmean(blk[~np.eye(*blk.shape, dtype=bool)] if i == j else blk)
                    f.write(f"{n},{arch_name(*archs[i])},{arch_name(*archs[j])},{M[i, j]:.4f}\n")
            mats[n] = M
    lo = min(m.min() for m in mats.values())
    fig, axes = plt.subplots(1, len(ns), figsize=(3.3 * len(ns), 3.6), sharey=True, squeeze=False)
    axes = axes[0]
    for ax, n in zip(axes, ns):
        M = mats[n]
        im = ax.imshow(M, cmap=SEQ, vmin=lo, vmax=1.0)
        for i in range(len(archs)):
            for j in range(len(archs)):
                ax.text(j, i, f"{M[i, j]:.2f}", ha="center", va="center", fontsize=6,
                        color=SURF if M[i, j] > lo + 0.55 * (1 - lo) else INK,
                        fontweight="bold" if i == j else "normal")
        names = [arch_name(*a) for a in archs]
        ax.set_xticks(range(len(archs))); ax.set_xticklabels(names, rotation=60, ha="right")
        ax.set_yticks(range(len(archs))); ax.set_yticklabels(names)
        ax.set_title(f"n={n}"); ax.grid(False)
    fig.colorbar(im, ax=axes, shrink=0.8, label="action agreement r")
    fig.suptitle("Do different architectures learn the same policy? (diagonal = across seeds of one architecture)")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_consensus(pairs, tests, path):
    archs = sorted({(p["w"], p["d"]) for p in pairs}, key=arch_order)
    keys = ("act_corr", "cka_mu", "cka_last")
    fig, axes = plt.subplots(1, len(keys), figsize=(3.8 * len(keys), 3.5), sharey=True, squeeze=False)
    axes = axes[0]
    for ax, k in zip(axes, keys):
        cons = seed_consensus(pairs, k)
        cells = defaultdict(list)
        for (n, w, d, s), v in cons.items():
            cells[(n, w, d)].append(v)
        for (n, w, d), v in cells.items():
            v = np.array(v)
            if not np.isfinite(v).all():
                continue
            st = arch_style(w, d)
            ax.scatter(v[:, 0] - v[:, 0].mean(), v[:, 1] - v[:, 1].mean(), s=13, color=st["color"],
                       marker=st["marker"], edgecolor=SURF, linewidth=0.5, alpha=0.85)
        rho, p = tests[k][0], tests[k][1]
        ax.set_title(f"{k}: ρ = {rho:+.2f}, p_perm = {p:.3f}", fontsize=9)
        ax.set_xlabel("similarity to cell-mates (de-meaned)")
        ax.axhline(0, color=INK, lw=0.5, alpha=0.4); ax.axvline(0, color=INK, lw=0.5, alpha=0.4)
    axes[0].set_ylabel("score − cell mean (targets/ep)")
    fig.legend(handles=legend_handles(archs), loc="lower center", ncol=len(archs), bbox_to_anchor=(0.5, -0.06))
    fig.suptitle("Do seeds that agree with their cell-mates score better? (one point per seed, within-cell)")
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=Path, default=HERE / "__plots_cross_seed__")
    args = ap.parse_args()
    runs = collect(HERE / "__plots_weights__" / "_cache.pkl", recompute=False)
    print("loading actor snapshots ...", flush=True)
    load_actors(runs)
    rng = np.random.default_rng(0)
    pairs, R_all = [], {}
    for n in sorted({r["n"] for r in runs}):
        sp = args.out_dir / f"states_n{n}.npz"
        if not sp.exists():
            print(f"n={n}: {sp.name} missing — run collect_probe_states.py first; skipping")
            continue
        print(f"n={n}: comparing ...", flush=True)
        p, R, labels = analyse_n(n, [r for r in runs if r["n"] == n], sp, rng)
        pairs += p
        R_all[n] = (R, labels)

    cols = sorted({k for p in pairs for k in p}, key=lambda k: (k not in ("n", "w", "d", "seed_a", "seed_b",
                                                                         "score_a", "score_b"), k))
    with open(args.out_dir / "pairs.csv", "w") as f:
        f.write(",".join(cols) + "\n")
        for p in pairs:
            f.write(",".join(f"{p.get(c, np.nan):.5g}" if isinstance(p.get(c, np.nan), float)
                             else str(p.get(c)) for c in cols) + "\n")
    with open(args.out_dir / "seeds.csv", "w") as f:
        keys = ("act_corr", "cka_mu", "cka_last", "wdist_aligned")
        cons = {k: seed_consensus(pairs, k) for k in keys}
        f.write("n,width,depth,seed,score," + ",".join(f"consensus_{k}" for k in keys) + "\n")
        for key in sorted(cons[keys[0]]):
            f.write(",".join(map(str, key)) + f",{cons[keys[0]][key][1]:.4f},"
                    + ",".join(f"{cons[k][key][0]:.5g}" for k in keys) + "\n")

    tests = write_stats(pairs, R_all, args.out_dir)
    plot_by_n(pairs, args.out_dir / "similarity_by_n.png")
    plot_by_layer(pairs, args.out_dir / "cka_by_layer.png")
    plot_arch_agreement(R_all, args.out_dir / "arch_agreement.png", args.out_dir / "arch_agreement.csv")
    plot_consensus(pairs, tests, args.out_dir / "consensus_vs_score.png")
    print(f"wrote {args.out_dir}")


if __name__ == "__main__":
    main()
