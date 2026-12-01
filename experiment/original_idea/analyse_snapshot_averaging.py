"""Analyse the tail-averaging test (eval_snapshot_averaging.py) against its predictions.

Predictions: __plots_averaging__/predictions.md. Scores A1-A6 into scorecard.md, writes
stats.txt and three figures:
    delta_by_arch.png      paired score change (avg − final) per architecture, both eval modes
    delta_vs_gamma.png     (a) within-cell γ vs gain; (b) gain vs lag cost from the learning-curve trend
    mechanism.png          signal share of ΔW and cross-seed action agreement, final vs avg25

Usage (CPU):
    experiment/mujoco_playground/.venv/bin/python experiment/original_idea/analyse_snapshot_averaging.py
"""

import os

os.environ.setdefault("JAX_PLATFORMS", "cpu")

import argparse
import itertools
import json
import pickle
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from brax.io import model
from scipy import stats

from cross_seed_similarity import Actor, act_corr, within_cell_test
from plot_grid_200M import arch_name
from snapshot_avg import CONST_STD, norm_stats, window_policy
from weight_hypotheses import shuffled_top, svals
from weight_stats import (INK, INK2, MUTED, SOURCES, SURF, arch_order, arch_style, collect, layers_of,
                          legend_handles)

HERE = Path(__file__).resolve().parent
MODES = (("stoch", "stochastic actions (sweep metric)"), ("det", "deterministic actions"))


def signal_energy(dW, rng):
    s = svals(dW)
    k = int((s > shuffled_top(dW, rng)).sum())
    return float((s[:k] ** 2).sum() / (s ** 2).sum()), k


def mechanism(runs, rng):
    """A5 per-layer signal energy (final vs avg25) and per-run actor objects for A6."""
    paths = {sub.name: (sub, ns) for d, ns in SOURCES for sub in d.iterdir()}
    energy = []
    actors = {}
    for i, r in enumerate(runs):
        sub, ns = paths[r["dir"]]
        snaps = model.load_params(str(sub / "params_snapshots.pkl"))
        if ns is not None:
            snaps = snaps[:ns]
        W0 = layers_of(snaps[0][1][1])
        mean, std = norm_stats(snaps[-1][1][0])
        acts = {}
        for v in ("final", "avg25"):
            _, pol, _ = window_policy(snaps, v)
            L = layers_of(pol)
            acts[v] = Actor(L, mean, std)
            if v == "final":
                LT = L
            else:
                for li, ((Wt, _), (Wa, _), (Wz, _)) in enumerate(zip(LT, L, W0)):
                    eT, kT = signal_energy(Wt - Wz, rng)
                    eA, kA = signal_energy(Wa - Wz, rng)
                    energy.append({"run": r["dir"], "w": r["w"], "d": r["d"], "layer": li,
                                   "e_final": eT, "e_avg": eA, "k_final": kT, "k_avg": kA})
        actors[r["dir"]] = acts
        if (i + 1) % 25 == 0:
            print(f"  mechanism {i + 1}/{len(runs)}", flush=True)
    return energy, actors


def agreement(runs, actors):
    """A6: mean action r between seed pairs of a cell, final vs avg25, on probe states."""
    rows = []
    for n in sorted({r["n"] for r in runs}):
        z = np.load(HERE / "__plots_cross_seed__" / f"states_n{n}.npz")
        S = z["states"][np.random.default_rng(n).choice(len(z["states"]), 4096, replace=False)].astype(np.float64)
        rn = [r for r in runs if r["n"] == n]
        const = np.mean([actors[r["dir"]]["final"].std for r in rn], axis=0) <= CONST_STD
        out = {(r["dir"], v): np.tanh(actors[r["dir"]][v].forward(S, const)[1]) for r in rn for v in ("final", "avg25")}
        cells = defaultdict(list)
        for r in rn:
            cells[(r["w"], r["d"])].append(r)
        for (w, d), rs in cells.items():
            vals = {v: np.mean([act_corr(out[(a["dir"], v)], out[(b["dir"], v)])
                                for a, b in itertools.combinations(rs, 2)]) for v in ("final", "avg25")}
            rows.append({"n": n, "w": w, "d": d, **vals})
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=Path, default=HERE / "__plots_averaging__")
    args = ap.parse_args()
    out = args.out_dir
    res = json.loads((out / "results.json").read_text())
    runs = [r for r in collect(HERE / "__plots_weights__" / "_cache.pkl", recompute=False) if r["dir"] in res]
    hyp = pickle.loads((HERE / "__plots_hypotheses__" / "_cache.pkl").read_bytes())
    for r in runs:
        e = res[r["dir"]]
        for mode, _ in MODES:
            for v in ("final", "avg25", "avg50"):
                r[f"{v}_{mode}"] = float(np.mean(e[f"{v}_{mode}"]))
            for v in ("avg25", "avg50"):
                diff = np.array(e[f"{v}_{mode}"]) - np.array(e[f"final_{mode}"])
                r[f"d{v[3:]}_{mode}"] = float(diff.mean())
                r[f"d{v[3:]}_{mode}_se"] = float(diff.std(ddof=1) / np.sqrt(len(diff)))
        r["gamma"] = hyp[r["dir"]]["gamma"]
    print(f"{len(runs)} runs evaluated")

    L, card = [], []

    def add(pid, pred, obs, ok):
        card.append((pid, pred, obs, "PASS" if ok else "FAIL"))
        L.append(f"{pid}: {'PASS' if ok else 'FAIL'} — {obs}")

    fin = np.array([r["final_stoch"] for r in runs])
    sc = np.array([r["score"] for r in runs])
    L.append(f"sanity: eval score of final snapshot vs training score: Spearman ρ = {stats.spearmanr(fin, sc)[0]:.3f}, "
             f"mean {fin.mean():.2f} vs {sc.mean():.2f}")
    L.append("")
    L.append("paired change in targets/episode (averaged − final), mean ± 95% CI over runs")
    archs = sorted({(r["w"], r["d"]) for r in runs}, key=arch_order)
    for mode, label in MODES:
        L.append(f"  {label}")
        for a in archs:
            rs = [r for r in runs if (r["w"], r["d"]) == a]
            for k in ("d25", "d50"):
                v = np.array([r[f"{k}_{mode}"] for r in rs])
                ci = stats.t.ppf(0.975, len(v) - 1) * v.std(ddof=1) / np.sqrt(len(v))
                L.append(f"    {arch_name(*a):>9} {k}: {v.mean():+.3f} ± {ci:.3f}   "
                         f"(better in {np.mean(v > 0):4.0%}, rel {100 * v.mean() / np.mean([r[f'final_{mode}'] for r in rs]):+.1f} %)")
        for k in ("d25", "d50"):
            v = np.array([r[f"{k}_{mode}"] for r in runs])
            L.append(f"    {'ALL':>9} {k}: {v.mean():+.3f}  t-test p={stats.ttest_1samp(v, 0).pvalue:.1e}  "
                     f"Wilcoxon p={stats.wilcoxon(v).pvalue:.1e}  better in {np.mean(v > 0):.0%}")
    L.append("")

    d25 = np.array([r["d25_stoch"] for r in runs])
    d50 = np.array([r["d50_stoch"] for r in runs])
    cellmean = defaultdict(list)
    for r in runs:
        cellmean[(r["n"], r["w"], r["d"])].append(r["d25_stoch"])
    cm = np.array([np.mean(v) for v in cellmean.values()])
    p = stats.ttest_1samp(d25, 0).pvalue
    add("A1", "avg25 ≥ final on average (paired mean Δ > 0, p < 0.05, stochastic eval)",
        f"mean Δ = {d25.mean():+.3f} targets/ep (p={p:.1e}); better in {np.mean(d25 > 0):.0%} of runs; "
        f"cell means > 0 in {np.mean(cm > 0):.0%} of {len(cm)} cells (Wilcoxon p={stats.wilcoxon(cm).pvalue:.1e})",
        d25.mean() > 0 and p < 0.05)
    lin = np.array([r["d25_stoch"] for r in runs if r["d"] == 0])
    mlp = np.array([r["d25_stoch"] for r in runs if r["d"] > 0])
    p2 = stats.mannwhitneyu(lin, mlp).pvalue
    add("A2", "gain largest for linear actors (mean Δ linear > mean Δ MLP)",
        f"linear {lin.mean():+.3f} vs MLP {mlp.mean():+.3f} (Mann–Whitney p={p2:.1e})"
        + ("; passes on the letter only, difference not significant: treat as no effect" if p2 >= 0.05 else ""),
        lin.mean() > mlp.mean())
    cons = {(r["n"], r["w"], r["d"], r["seed"]): (r["gamma"], r["d25_stoch"]) for r in runs}
    rho, pg, m, gx, gy = within_cell_test(cons, n_perm=10000)
    add("A3", "within cell, higher late weight growth γ → larger gain (ρ > 0)",
        f"ρ = {rho:+.2f}, p_perm = {pg:.3f} ({m} seeds)", rho > 0)
    add("A4", "avg50 gains less than avg25 (mean Δ50 < mean Δ25)",
        f"Δ50 {d50.mean():+.3f} vs Δ25 {d25.mean():+.3f} (paired Wilcoxon p={stats.wilcoxon(d50, d25).pvalue:.1e})",
        d50.mean() < d25.mean())

    # exploratory control: how much of Δ is just "lag"? If the score is still trending in the
    # window, any average behaves like an earlier policy. Expected lag cost from the run's own
    # learning-curve trend: slope × (mean window time − final time), fitted on the window.
    L.append("")
    L.append("exploratory control (not pre-registered): Δ vs the lag cost implied by the learning-curve trend")
    for k, frac in (("25", 0.75), ("50", 0.5)):
        for r in runs:
            x, y = r["steps"], r["targets_reached"]
            m = x >= frac * x[-1]
            r[f"lag{k}"] = float(np.polyfit(x[m], y[m], 1)[0] * (x[m].mean() - x[-1]))
        dv = np.array([r[f"d{k}_stoch"] for r in runs])
        lg = np.array([r[f"lag{k}"] for r in runs])
        ex = dv - lg
        L.append(f"  avg{k}: mean Δ {dv.mean():+.3f}, mean lag cost {lg.mean():+.3f}, Δ − lag {ex.mean():+.3f} "
                 f"(t-test p={stats.ttest_1samp(ex, 0).pvalue:.1e}; > 0 in {np.mean(ex > 0):.0%}); "
                 f"Spearman(Δ, lag) = {stats.spearmanr(dv, lg)[0]:+.2f}")
        for a in archs:
            e = np.array([r[f"d{k}_stoch"] - r[f"lag{k}"] for r in runs if (r["w"], r["d"]) == a])
            L.append(f"      {arch_name(*a):>9}: Δ − lag {e.mean():+.3f} ± {stats.t.ppf(0.975, len(e) - 1) * e.std(ddof=1) / np.sqrt(len(e)):.3f}")
    rg, pgg = stats.spearmanr([r["gamma"] for r in runs], [r["lag25"] for r in runs])
    L.append(f"  does late weight growth γ mean 'still improving'? Spearman(γ, lag25) = {rg:+.2f} (p={pgg:.1e}; "
             f"more negative lag = steeper late improvement)")

    print("computing mechanism checks (A5, A6) ...", flush=True)
    energy, actors = mechanism(runs, np.random.default_rng(0))
    eF = np.array([e["e_final"] for e in energy])
    eA = np.array([e["e_avg"] for e in energy])
    f = float(np.mean(eA > eF))
    add("A5", "signal share of ΔW higher after averaging in ≥ 80 % of layers",
        f"{100 * f:.0f} % of {len(eF)} layers; mean {eF.mean():.3f} → {eA.mean():.3f}; "
        f"k_sig {np.mean([e['k_final'] for e in energy]):.2f} → {np.mean([e['k_avg'] for e in energy]):.2f}", f >= 0.8)
    agr = agreement(runs, actors)
    aF = np.array([a["final"] for a in agr])
    aA = np.array([a["avg25"] for a in agr])
    add("A6", "averaging raises cross-seed action agreement (cell means)",
        f"{aF.mean():.3f} → {aA.mean():.3f}; higher in {np.mean(aA > aF):.0%} of {len(aF)} cells "
        f"(Wilcoxon p={stats.wilcoxon(aA, aF).pvalue:.1e})", aA.mean() > aF.mean())
    L.append("")
    L.append("signal energy of ΔW by architecture (final → avg25)")
    for a in archs:
        es = [e for e in energy if (e["w"], e["d"]) == a]
        L.append(f"  {arch_name(*a):>9}: {np.mean([e['e_final'] for e in es]):.3f} → {np.mean([e['e_avg'] for e in es]):.3f}")

    (out / "stats.txt").write_text("\n".join(L) + "\n")
    print("\n".join(L))
    md = ["# Scorecard — snapshot averaging", "", "Predictions: [predictions.md](predictions.md). Numbers: [stats.txt](stats.txt).", "",
          "| ID | prediction | observed | verdict |", "|---|---|---|---|"]
    md += [f"| {a} | {b} | {c} | **{d}** |" for a, b, c, d in card]
    md += ["", f"{sum(c[3] == 'PASS' for c in card)}/{len(card)} predictions passed."]
    (out / "scorecard.md").write_text("\n".join(md) + "\n")

    # ---- figures
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2), sharey=True)
    rng = np.random.default_rng(0)
    for ax, (mode, label) in zip(axes, MODES):
        for i, a in enumerate(archs):
            rs = [r for r in runs if (r["w"], r["d"]) == a]
            st = arch_style(*a)
            for off, k, filled in ((-0.17, "d25", True), (0.17, "d50", False)):
                v = np.array([r[f"{k}_{mode}"] for r in rs])
                x = i + off + rng.uniform(-0.06, 0.06, len(v))
                ax.scatter(x, v, s=10, marker=st["marker"], color=st["color"] if filled else SURF,
                           edgecolor=st["color"], linewidth=0.7, alpha=0.75, zorder=2)
                ci = stats.t.ppf(0.975, len(v) - 1) * v.std(ddof=1) / np.sqrt(len(v))
                ax.errorbar(i + off, v.mean(), yerr=ci, color=INK, capsize=3, marker="_", ms=12, lw=1.2, zorder=3)
        ax.axhline(0, color=INK, lw=0.7, alpha=0.6)
        ax.set_xticks(range(len(archs))); ax.set_xticklabels([arch_name(*a) for a in archs], rotation=30)
        ax.set_title(label)
    axes[0].set_ylabel("Δ targets / episode  (averaged − final)")
    hs = [plt.Line2D([], [], color=MUTED, marker="o", ls="", label="avg over last 25 % (filled)"),
          plt.Line2D([], [], color=MUTED, marker="o", ls="", markerfacecolor=SURF, label="avg over last 50 % (hollow)"),
          plt.Line2D([], [], color=INK, marker="_", ms=12, label="mean ± 95 % CI")]
    fig.legend(handles=hs, loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.06))
    fig.suptitle("Does averaging the last snapshots of a run improve the policy? (paired, same episodes; one point per run)")
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    fig.savefig(out / "delta_by_arch.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    fig, axes2 = plt.subplots(1, 2, figsize=(10.4, 4.2))
    ax = axes2[1]
    for a in archs:
        rs = [r for r in runs if (r["w"], r["d"]) == a]
        st = arch_style(*a)
        ax.scatter([r["lag25"] for r in rs], [r["d25_stoch"] for r in rs], s=12, color=st["color"],
                   marker=st["marker"], edgecolor=SURF, lw=0.5, alpha=0.85)
    lo = min(min(r["lag25"] for r in runs), min(r["d25_stoch"] for r in runs)) - 0.05
    hi = max(max(r["lag25"] for r in runs), max(r["d25_stoch"] for r in runs)) + 0.05
    ax.plot([lo, hi], [lo, hi], color=MUTED, lw=0.8)
    ax.axhline(0, color=INK, lw=0.5, alpha=0.4)
    ax.set_xlabel("lag cost expected from the learning-curve trend")
    ax.set_ylabel("Δ avg25 − final (measured)")
    ax.set_title("(b) above the diagonal = averaging beats pure lag", fontsize=10)
    ax.legend(handles=legend_handles(archs), fontsize=6.5, loc="upper left")
    ax = axes2[0]
    ax.scatter(gx, gy, s=12, color=INK2, alpha=0.7, edgecolor=SURF, lw=0.5)
    ax.axhline(0, color=INK, lw=0.5, alpha=0.4); ax.axvline(0, color=INK, lw=0.5, alpha=0.4)
    ax.set_xlabel("late weight growth γ (de-meaned within cell)")
    ax.set_ylabel("Δ avg25 − final (de-meaned within cell)")
    ax.set_title(f"(a) A3: ρ = {rho:+.2f}, p_perm = {pg:.3f}", fontsize=10)
    fig.tight_layout()
    fig.savefig(out / "delta_vs_gamma.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2))
    ax = axes[0]
    for a in archs:
        es = [e for e in energy if (e["w"], e["d"]) == a]
        st = arch_style(*a)
        ax.scatter([e["e_final"] for e in es], [e["e_avg"] for e in es], s=9, color=st["color"], marker=st["marker"],
                   edgecolor=SURF, lw=0.4, alpha=0.8)
    ax.plot([0, 1], [0, 1], color=MUTED, lw=0.8); ax.set_xlim(0, 1); ax.set_ylim(0, 1)
    ax.set_xlabel("signal energy of ΔW, final"); ax.set_ylabel("signal energy of ΔW, avg25")
    ax.set_title("(a) A5: does averaging remove the diffusion bulk?")
    ax = axes[1]
    for a in archs:
        rows = [x for x in agr if (x["w"], x["d"]) == a]
        st = arch_style(*a)
        ax.scatter([x["final"] for x in rows], [x["avg25"] for x in rows], s=22, color=st["color"],
                   marker=st["marker"], edgecolor=SURF, lw=0.5)
    lo = min(aF.min(), aA.min()) - 0.03
    ax.plot([lo, 1], [lo, 1], color=MUTED, lw=0.8); ax.set_xlim(lo, max(aF.max(), aA.max()) + 0.05)
    ax.set_ylim(lo, max(aF.max(), aA.max()) + 0.05)
    ax.set_xlabel("cross-seed action agreement, final"); ax.set_ylabel("… avg25")
    ax.set_title("(b) A6: do seeds agree more after averaging?")
    fig.legend(handles=legend_handles(archs), loc="lower center", ncol=len(archs), bbox_to_anchor=(0.5, -0.06))
    fig.suptitle("Mechanism checks (above the diagonal = prediction holds)")
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    fig.savefig(out / "mechanism.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
