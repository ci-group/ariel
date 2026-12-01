"""Weight-space statistics of the PPO actors in the directed 200M capacity sweep.

Runs (same set and same score as plot_grid_200M.py):
  * __data__/directed_capacity_sweep_200M        w16/w64 x d1/d3 + w256 d1 (+ extra seeds)
  * __data__/directed_capacity_sweep_linear300M  linear (w16 d0) and w256 d3, truncated
    to the first 34 snapshots (= the 200M eval grid)
Only the actor (policy MLP, obs key "state") is analysed. Every run stores 34
param snapshots (step 0 = initialisation ... last eval), so "init" is exact.

Three analyses
  1. Spectral / norm stats of the final weights, per layer: Frobenius & spectral
     norm, stable rank ||W||_F^2/||W||_2^2, effective rank exp(H(s/sum s)) (both as
     a fraction of min(fan_in, fan_out)), and a power-law exponent alpha of the
     eigenvalue spectrum of W^T W (Clauset-style MLE + KS xmin; only for layers with
     min dim >= 64, still small-sample, treat as exploratory).
  2. Training dynamics from the snapshots: relative distance from init
     ||theta_t - theta_0|| / ||theta_0|| (whole actor and per layer), effective rank
     over training, path straightness ||theta_T - theta_0|| / sum_t ||theta_t+1 - theta_t||
     and cosine between consecutive snapshot-to-snapshot displacements.
     "Lazy" scaling: OLS slope beta of log(rel. distance) on log(width).
  3. Input usage / unit regime / policy head, using probe inputs x ~ N(0, I) in
     *normalised* observation space (the normaliser makes each input ~unit
     variance on-policy, but correlations and non-Gaussianity are ignored, so these
     are probe-distribution statistics, not on-policy ones). Constant inputs
     (normaliser std <= 1e-4, e.g. "visible" at FOV 360) are probed at 0 and
     excluded from shares.
       - input share per obs group: sum over group of mean_x ||d mu / d x_i||^2,
         normalised over groups (mu = pre-tanh action mean); first-layer row norms
         give the same for a weights-only view.
       - hidden units always-off (P(z>0) < 1%) / always-on (P(z>0) > 99%).
       - action std softplus(.)+1e-3 (pre-tanh), its state dependence (CV over x),
         and tanh saturation P(|mu| > 2).

Statistics (stats.txt): per-cell tables, the lazy-scaling slopes with 95% CIs,
init -> final Wilcoxon tests on effective rank, and metric <-> score Spearman
correlations both across runs (confounded by architecture) and within cell
(metric and score de-meaned per (n, width, depth) cell, i.e. seed-to-seed
variation only), Holm-corrected over metrics.

Outputs in __plots_weights__/:
    runs.csv, layers.csv, input_usage.csv, stats.txt,
    dynamics_rel_dist.png, dynamics_eff_rank.png, lazy_scaling.png,
    spectra_final.png, input_usage.png, policy_head.png, metric_vs_score.png
Per-run results are cached in __plots_weights__/_cache.pkl (--recompute to redo).

Usage:
    experiment/mujoco_playground/.venv/bin/python experiment/original_idea/weight_stats.py
"""

import os

os.environ.setdefault("JAX_PLATFORMS", "cpu")  # only needed to unpickle; keep off the GPU

import argparse
import json
import pickle
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from brax.io import model
from matplotlib.colors import LinearSegmentedColormap
from scipy import stats

from plot_grid_200M import DATA, N_EVALS, arch_name, run_score
from plot_sweep import RUN_RE

HERE = Path(__file__).resolve().parent
N_PROBE = 1024
CONST_STD = 1e-4
ALPHA_MIN_DIM = 64
SOURCES = (
    (DATA / "directed_capacity_sweep_200M", None),
    (DATA / "directed_capacity_sweep_linear300M", N_EVALS),
)
GROUPS = ("height", "gravity", "joint_pos", "joint_vel", "lin_vel", "ang_vel",
          "last_act", "phase", "target", "visible")

# ---- style (dataviz reference palette; width = hue, depth = line style) ----
INK, INK2, MUTED, GRID, SURF = "#0b0b0b", "#52514e", "#898781", "#e4e3df", "#fcfcfb"
WIDTH_COLOR = {16: "#2a78d6", 64: "#eb6834", 256: "#1baf7a"}
LINEAR_COLOR = "#898781"
SEQ = LinearSegmentedColormap.from_list(
    "blue", ["#cde2fb", "#86b6ef", "#3987e5", "#256abf", "#184f95", "#0d366b"])
plt.rcParams.update({
    "figure.facecolor": SURF, "axes.facecolor": SURF, "savefig.facecolor": SURF,
    "axes.edgecolor": MUTED, "axes.labelcolor": INK2, "xtick.color": MUTED,
    "ytick.color": MUTED, "text.color": INK, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.6, "axes.spines.top": False, "axes.spines.right": False,
    "lines.linewidth": 1.6, "lines.markersize": 5, "legend.frameon": False,
    "font.size": 9, "axes.titlesize": 10,
})


def arch_style(w, d):
    if d == 0:
        return dict(color=LINEAR_COLOR, ls=":", marker="D")
    return dict(color=WIDTH_COLOR[w], ls="-" if d == 1 else "--", marker="o" if d == 1 else "s")


def arch_order(a):
    w, d = a
    return (d > 0, w, d)


# ---------------------------------------------------------------- linear algebra
def svals(W):
    return np.linalg.svd(W, compute_uv=False)


def eff_rank(s):
    p = s / s.sum()
    p = p[p > 0]
    return float(np.exp(-(p * np.log(p)).sum()))


def powerlaw_alpha(W, k_min=10):
    """Clauset MLE of the ESD tail exponent; xmin chosen by minimum KS distance."""
    ev = np.sort(svals(W) ** 2)
    if min(W.shape) < ALPHA_MIN_DIM:
        return np.nan
    best_ks, best_a = np.inf, np.nan
    for k in range(k_min, len(ev) + 1):
        tail = ev[-k:]
        xmin = tail[0]
        logs = np.log(tail / xmin).sum()
        if logs <= 0:
            continue
        a = 1.0 + k / logs
        emp = np.arange(1, k + 1) / k
        model_cdf = 1.0 - (tail / xmin) ** (1.0 - a)
        ks = np.abs(emp - model_cdf).max()
        if ks < best_ks:
            best_ks, best_a = ks, a
    return float(best_a)


def swish(z):
    return z / (1.0 + np.exp(-z))


def dswish(z):
    s = 1.0 / (1.0 + np.exp(-z))
    return s * (1.0 + z * (1.0 - s))


def softplus(x):
    return np.logaddexp(0.0, x)


def layers_of(policy):
    p = policy["params"]
    keys = sorted(p, key=lambda k: int(k.split("_")[1]))
    return [(np.asarray(p[k]["kernel"], np.float64), np.asarray(p[k]["bias"], np.float64)) for k in keys]


def flat(layers):
    return np.concatenate([np.concatenate([W.ravel(), b]) for W, b in layers])


def group_slices(A):
    sizes = (1, 3, A, A, 3, 3, A, 2, 3, 1)       # A = number of actuated joints
    edges = np.cumsum((0,) + sizes)
    return {g: slice(edges[i], edges[i + 1]) for i, g in enumerate(GROUPS)}


def layer_role(i, L):
    if L == 1:
        return "in->out"
    return "in" if i == 0 else ("out" if i == L - 1 else "hidden")


# ---------------------------------------------------------------- per-run analysis
def analyze_run(path, n, n_snap):
    snaps = model.load_params(str(path / "params_snapshots.pkl"))
    if n_snap is not None:
        snaps = snaps[:n_snap]
    steps = np.array([s for s, _ in snaps], float)
    seq = [layers_of(p[1]) for _, p in snaps]
    L0, LT = seq[0], seq[-1]
    L = len(LT)
    norm_std = np.asarray(snaps[-1][1][0].std["state"], np.float64)
    in_dim = LT[0][0].shape[0]
    A = LT[-1][0].shape[1] // 2
    assert in_dim == 16 + 3 * A, (path, in_dim, A)

    # 1. spectral stats per layer (final and init)
    layers = []
    for i, ((W, _), (W0, _)) in enumerate(zip(LT, L0)):
        s, s0 = svals(W), svals(W0)
        m = min(W.shape)
        layers.append({
            "layer": i, "role": layer_role(i, L), "shape": f"{W.shape[0]}x{W.shape[1]}",
            "fro": float(np.linalg.norm(W)), "spec": float(s[0]),
            "stable_rank": float((s ** 2).sum() / s[0] ** 2 / m),
            "eff_rank": eff_rank(s) / m,
            "fro_init": float(np.linalg.norm(W0)), "spec_init": float(s0[0]),
            "stable_rank_init": float((s0 ** 2).sum() / s0[0] ** 2 / m),
            "eff_rank_init": eff_rank(s0) / m,
            "alpha": powerlaw_alpha(W), "alpha_init": powerlaw_alpha(W0),
            "rel_change": float(np.linalg.norm(W - W0) / np.linalg.norm(W0)),
        })

    # 2. dynamics
    th = np.stack([flat(ls) for ls in seq])
    rel_dist = np.linalg.norm(th - th[0], axis=1) / np.linalg.norm(th[0])
    layer_rel = np.array([[np.linalg.norm(ls[i][0] - L0[i][0]) / np.linalg.norm(L0[i][0])
                           for i in range(L)] for ls in seq])          # (T, L)
    eff_t = np.array([np.mean([eff_rank(svals(W)) / min(W.shape) for W, _ in ls]) for ls in seq])
    dth = np.diff(th, axis=0)
    dn = np.linalg.norm(dth, axis=1)
    cos = (dth[1:] * dth[:-1]).sum(1) / (dn[1:] * dn[:-1])
    straight = float(np.linalg.norm(th[-1] - th[0]) / dn.sum())

    # 3. probe-input function statistics
    const = norm_std <= CONST_STD
    rng = np.random.default_rng(0)
    X = rng.standard_normal((N_PROBE, in_dim))
    X[:, const] = 0.0
    h, zs = X, []
    for W, b in LT[:-1]:
        z = h @ W + b
        zs.append(z)
        h = swish(z)
    out = h @ LT[-1][0] + LT[-1][1]
    mu, act_std = out[:, :A], softplus(out[:, A:]) + 1e-3
    G = np.broadcast_to(LT[-1][0][None, :, :A], (N_PROBE,) + LT[-1][0][:, :A].shape)
    for (W, _), z in zip(reversed(LT[:-1]), reversed(zs)):
        G = np.einsum("io,boa->bia", W, dswish(z)[:, :, None] * G)
    sens = (G ** 2).mean(axis=(0, 2))                    # (in_dim,) mean_x,a (dmu_a/dx_i)^2
    row = (LT[0][0] ** 2).sum(1)                         # first-layer row norms^2
    sens[const], row[const] = 0.0, 0.0
    gs = group_slices(A)
    share = {g: float(sens[sl].sum() / sens.sum()) for g, sl in gs.items()}
    share_w = {g: float(row[sl].sum() / row.sum()) for g, sl in gs.items()}
    live = {g: int((~const[sl]).sum()) for g, sl in gs.items()}
    off = [float(((z > 0).mean(0) < 0.01).mean()) for z in zs]
    on = [float(((z > 0).mean(0) > 0.99).mean()) for z in zs]

    net = {
        "rel_change": float(rel_dist[-1]),
        "straightness": straight,
        "cos_consec": float(np.nanmean(cos)),
        "eff_rank_mean": float(np.mean([l["eff_rank"] for l in layers])),
        "eff_rank_delta": float(np.mean([l["eff_rank"] - l["eff_rank_init"] for l in layers])),
        "stable_rank_mean": float(np.mean([l["stable_rank"] for l in layers])),
        "log_lip_mean_head": float(sum(np.log(svals(W)[0]) for W, _ in LT[:-1])
                                   + np.log(svals(LT[-1][0][:, :A])[0])),
        "alpha_mean": float(np.nanmean([l["alpha"] for l in layers]))
        if any(np.isfinite(l["alpha"]) for l in layers) else np.nan,
        "units_off": float(np.mean(off)) if off else np.nan,
        "units_on": float(np.mean(on)) if on else np.nan,
        "action_std": float(act_std.mean()),
        "action_std_cv": float((act_std.std(0) / act_std.mean(0)).mean()),
        "tanh_sat": float((np.abs(mu) > 2.0).mean()),
        "share_target": share["target"], "share_phase": share["phase"],
        "n_const_inputs": int(const.sum()),
    }
    return {"A": A, "layers": layers, "net": net, "steps": steps, "rel_dist": rel_dist,
            "layer_rel": layer_rel, "eff_t": eff_t, "share": share, "share_w": share_w,
            "live": live}


def collect(cache_path, recompute):
    cache = {} if recompute or not cache_path.exists() else pickle.loads(cache_path.read_bytes())
    runs = []
    for data_dir, n_snap in SOURCES:
        for sub in sorted(data_dir.iterdir()):
            m = RUN_RE.match(sub.name)
            hist = sub / "training_history.json"
            if m is None or not hist.exists() or not (sub / "params_snapshots.pkl").exists():
                continue
            n, w, d, s = (int(x) for x in m.groups())
            h = json.loads(hist.read_text())
            r = {"n": n, "w": w, "d": d, "seed": s, "dir": sub.name,
                 "steps": np.asarray(h["steps"][:N_EVALS], float),
                 "targets_reached": np.asarray(h["targets_reached"][:N_EVALS], float)}
            if len(r["steps"]) != N_EVALS:
                continue
            r["score"] = run_score(r)[0]
            key = str(sub)
            if key not in cache:
                print(f"  analysing {sub.name}", flush=True)
                cache[key] = analyze_run(sub, n, n_snap)
            r.update(cache[key])
            runs.append(r)
    cache_path.write_bytes(pickle.dumps(cache))
    return runs


# ---------------------------------------------------------------- statistics
NET_METRICS = ("rel_change", "straightness", "cos_consec", "eff_rank_mean", "eff_rank_delta",
               "stable_rank_mean", "log_lip_mean_head", "alpha_mean", "units_off", "units_on",
               "action_std", "action_std_cv", "tanh_sat", "share_target", "share_phase")


def holm(ps):
    ps = np.asarray(ps, float)
    out = np.full_like(ps, np.nan)
    ok = np.isfinite(ps)
    idx = np.argsort(np.where(ok, ps, np.inf))
    m, running = ok.sum(), 0.0
    for rank, i in enumerate(idx[:m]):
        running = max(running, min(1.0, (m - rank) * ps[i]))
        out[i] = running
    return out


def ols_slope(x, y, fixed=None):
    """OLS slope of y on x (+ optional categorical fixed effects); returns (beta, ci95, p)."""
    cols = [x]
    if fixed is not None:
        for lev in sorted(set(fixed))[1:]:
            cols.append((np.asarray(fixed) == lev).astype(float))
    X = np.column_stack([np.ones_like(x)] + cols)
    coef, *_ = np.linalg.lstsq(X, y, rcond=None)
    res = y - X @ coef
    dof = len(y) - X.shape[1]
    s2 = res @ res / dof
    se = np.sqrt(s2 * np.linalg.inv(X.T @ X)[1, 1])
    t = coef[1] / se
    return float(coef[1]), float(stats.t.ppf(0.975, dof) * se), float(2 * stats.t.sf(abs(t), dof))


def cell_groups(runs):
    g = defaultdict(list)
    for r in runs:
        g[(r["n"], r["w"], r["d"])].append(r)
    return g


def write_stats(runs, out):
    ns = sorted({r["n"] for r in runs})
    archs = sorted({(r["w"], r["d"]) for r in runs}, key=arch_order)
    cells = cell_groups(runs)
    lines = [f"actor weight-space statistics — {len(runs)} runs, {len(cells)} cells "
             f"(n x arch), score = targets/episode, mean of last 25% of evals", ""]

    def cell_table(title, metric, fmt="{:6.3f}"):
        lines.append(title)
        lines.append(f"{'arch':>9} " + " ".join(f"{'n=' + str(n):>15}" for n in ns))
        for a in archs:
            row = []
            for n in ns:
                v = np.array([r["net"][metric] for r in cells.get((n, *a), [])], float)
                row.append(f"{fmt.format(np.nanmean(v))} ±{fmt.replace('+', '').format(np.nanstd(v, ddof=1)).strip():<6}"
                           if len(v) else " " * 15)
            lines.append(f"{arch_name(*a):>9} " + " ".join(f"{c:>15}" for c in row))
        lines.append("")

    for r in runs:
        r["net"]["score_"] = r["score"]
    cell_table("score (targets/episode), mean ± sd over seeds", "score_", "{:5.2f}")
    cell_table("relative distance from init ||θ_T−θ_0||/||θ_0|| (whole actor)", "rel_change")
    cell_table("path straightness ||θ_T−θ_0|| / Σ||Δθ_t||", "straightness")
    cell_table("effective rank / min(dim), mean over layers (final)", "eff_rank_mean")
    cell_table("Δ effective-rank ratio (final − init), mean over layers", "eff_rank_delta", "{:+6.3f}")
    cell_table("log Lipschitz upper bound of mean head (Σ log ||W_l||_2)", "log_lip_mean_head", "{:6.2f}")
    cell_table("ESD power-law α, mean over layers with min dim ≥ 64 (exploratory)", "alpha_mean", "{:6.2f}")
    cell_table("hidden units always-off  (P(z>0) < 1% on probe inputs)", "units_off")
    cell_table("hidden units always-on   (P(z>0) > 99% on probe inputs)", "units_on")
    cell_table("action std (pre-tanh), mean over probe inputs", "action_std")
    cell_table("tanh saturation P(|μ|>2) on probe inputs", "tanh_sat")
    cell_table("input share: target (cos, sin, dist) of ||∂μ/∂x||²", "share_target")
    cell_table("input share: phase (sin, cos) of ||∂μ/∂x||²", "share_phase")

    # init -> final effective rank, by layer role
    lines.append("effective-rank ratio init → final by layer role (Wilcoxon signed-rank over runs)")
    by_role = defaultdict(list)
    for r in runs:
        if r["d"] == 0:
            continue
        for l in r["layers"]:
            by_role[(l["role"], r["w"])].append((l["eff_rank_init"], l["eff_rank"]))
    for (role, w), v in sorted(by_role.items(), key=lambda kv: (["in", "hidden", "out"].index(kv[0][0]), kv[0][1])):
        a = np.array(v)
        p = stats.wilcoxon(a[:, 1], a[:, 0]).pvalue
        lines.append(f"  {role:>6} w{w:<4} init {a[:, 0].mean():.3f} → final {a[:, 1].mean():.3f}  "
                     f"Δ {np.mean(a[:, 1] - a[:, 0]):+.3f}  down in {np.mean(a[:, 1] < a[:, 0]):4.0%} of {len(a)}  p={p:.1e}")
    lines.append("")

    # lazy scaling
    lines.append("lazy scaling: log(rel. distance from init) = β·log(width) + …  (95% CI)")
    lines.append("  β = 0: every width moves its weights by the same fraction; β < 0: wider")
    lines.append("  nets stay relatively closer to init (lazier). Under Adam the per-parameter step")
    lines.append("  size is scale-free, so the SGD/NTK value β = −0.5 is not the expected baseline.")
    for d in (1, 3):
        for n in ns:
            rs = [r for r in runs if r["d"] == d and r["n"] == n]
            x = np.log([r["w"] for r in rs])
            y = np.log([r["net"]["rel_change"] for r in rs])
            b, ci, p = ols_slope(x, y)
            lines.append(f"  d{d} n={n}:  β = {b:+.3f} ± {ci:.3f}  (p={p:.1e}, {len(rs)} runs)")
        rs = [r for r in runs if r["d"] == d]
        b, ci, p = ols_slope(np.log([r["w"] for r in rs]), np.log([r["net"]["rel_change"] for r in rs]),
                             fixed=[r["n"] for r in rs])
        lines.append(f"  d{d} pooled (n fixed effects):  β = {b:+.3f} ± {ci:.3f}  (p={p:.1e})")
        for role in ("in", "hidden", "out"):
            xs, ys, fx = [], [], []
            for r in rs:
                for l in r["layers"]:
                    if l["role"] == role:
                        xs.append(np.log(r["w"])); ys.append(np.log(l["rel_change"])); fx.append(r["n"])
            if xs:
                b, ci, p = ols_slope(np.array(xs), np.array(ys), fixed=fx)
                lines.append(f"      {role:>6} layers:  β = {b:+.3f} ± {ci:.3f}  (p={p:.1e})")
    lines.append("")

    # metric <-> score
    lines.append("metric ↔ score, Spearman ρ")
    lines.append("  across runs: all runs pooled — dominated by architecture/morphology differences")
    lines.append("  within cell: metric and score de-meaned per (n, w, d) cell, so only seed-to-seed")
    lines.append("               variation inside an architecture is used (Holm-corrected over metrics)")
    rows, p_within = [], []
    for met in NET_METRICS:
        v = np.array([r["net"][met] for r in runs], float)
        sc = np.array([r["score"] for r in runs])
        ok = np.isfinite(v)
        rho_a, p_a = stats.spearmanr(v[ok], sc[ok])
        rv, rs_ = [], []
        for key, rr in cells.items():
            vv = np.array([r["net"][met] for r in rr], float)
            ss = np.array([r["score"] for r in rr])
            if np.isfinite(vv).all() and len(rr) > 1:
                rv.extend(vv - vv.mean()); rs_.extend(ss - ss.mean())
        rho_w, p_w = stats.spearmanr(rv, rs_) if len(rv) > 3 else (np.nan, np.nan)
        rows.append((met, rho_a, p_a, rho_w, p_w, len(rv)))
        p_within.append(p_w)
    p_holm = holm(p_within)
    lines.append(f"  {'metric':<18} {'ρ across':>9} {'p':>8}   {'ρ within':>9} {'p':>8} {'p_holm':>8}  runs")
    for (met, ra, pa, rw, pw, k), ph in zip(rows, p_holm):
        lines.append(f"  {met:<18} {ra:+9.2f} {pa:8.1e}   {rw:+9.2f} {pw:8.1e} {ph:8.1e}  {k}")
    lines.append("")
    (out / "stats.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    return rows


def write_csvs(runs, out):
    with open(out / "runs.csv", "w") as f:
        f.write("n,width,depth,seed,dir,score," + ",".join(NET_METRICS) + ",n_const_inputs\n")
        for r in runs:
            f.write(f"{r['n']},{r['w']},{r['d']},{r['seed']},{r['dir']},{r['score']:.4f},"
                    + ",".join(f"{r['net'][m]:.5g}" for m in NET_METRICS)
                    + f",{r['net']['n_const_inputs']}\n")
    keys = ("fro", "spec", "stable_rank", "eff_rank", "alpha", "fro_init", "spec_init",
            "stable_rank_init", "eff_rank_init", "alpha_init", "rel_change")
    with open(out / "layers.csv", "w") as f:
        f.write("n,width,depth,seed,layer,role,shape," + ",".join(keys) + "\n")
        for r in runs:
            for l in r["layers"]:
                f.write(f"{r['n']},{r['w']},{r['d']},{r['seed']},{l['layer']},{l['role']},{l['shape']},"
                        + ",".join(f"{l[k]:.5g}" for k in keys) + "\n")
    with open(out / "input_usage.csv", "w") as f:
        f.write("n,width,depth,seed,group,live_dims,share_jacobian,share_first_layer\n")
        for r in runs:
            for g in GROUPS:
                f.write(f"{r['n']},{r['w']},{r['d']},{r['seed']},{g},{r['live'][g]},"
                        f"{r['share'][g]:.5f},{r['share_w'][g]:.5f}\n")


# ---------------------------------------------------------------- plots
def log_ticks(ax, ticks=(0.1, 0.2, 0.3, 0.5, 0.7, 1.0, 1.5, 2.0, 3.0)):
    ax.yaxis.set_major_locator(plt.FixedLocator(ticks))
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:g}"))
    ax.yaxis.set_minor_locator(plt.NullLocator())


def legend_handles(archs):
    return [plt.Line2D([], [], label=arch_name(*a), **arch_style(*a)) for a in archs]


def plot_dynamics(runs, key, ylabel, title, path, logy=False):
    ns = sorted({r["n"] for r in runs})
    archs = sorted({(r["w"], r["d"]) for r in runs}, key=arch_order)
    fig, axes = plt.subplots(1, len(ns), figsize=(3.4 * len(ns), 3.3), sharey=True)
    for ax, n in zip(axes, ns):
        for a in archs:
            rs = [r for r in runs if r["n"] == n and (r["w"], r["d"]) == a]
            if not rs:
                continue
            Y = np.stack([r[key] for r in rs])
            x = rs[0]["steps"] / 1e6
            st = arch_style(*a)
            if logy:
                Y = Y[:, 1:]; x = x[1:]
            ax.plot(x, Y.mean(0), color=st["color"], ls=st["ls"])
            ax.fill_between(x, Y.min(0), Y.max(0), color=st["color"], alpha=0.12, lw=0)
        ax.set_title(f"n={n}")
        ax.set_xlabel("env steps (M)")
        if logy:
            ax.set_yscale("log")
            log_ticks(ax)
    axes[0].set_ylabel(ylabel)
    fig.legend(handles=legend_handles(archs), loc="lower center", ncol=len(archs), bbox_to_anchor=(0.5, -0.04))
    fig.suptitle(title + "  (line: mean over seeds, band: min–max)")
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_lazy(runs, path):
    ns = sorted({r["n"] for r in runs})
    fig, axes = plt.subplots(1, len(ns), figsize=(3.2 * len(ns), 3.2), sharey=True)
    for ax, n in zip(axes, ns):
        for d, ls, mk in ((1, "-", "o"), (3, "--", "s")):
            rs = [r for r in runs if r["n"] == n and r["d"] == d]
            ws = np.array([r["w"] for r in rs]); ys = np.array([r["net"]["rel_change"] for r in rs])
            for w in sorted(set(ws)):
                ax.scatter(ws[ws == w] * (0.94 if d == 1 else 1.06), ys[ws == w], s=14,
                           color=WIDTH_COLOR[w], marker=mk, edgecolor=SURF, linewidth=0.6, zorder=3)
            b, _, _ = ols_slope(np.log(ws), np.log(ys))
            uw = np.array(sorted(set(ws)))
            means = np.array([np.exp(np.log(ys[ws == w]).mean()) for w in uw])
            ax.plot(uw, means, color=INK2, ls=ls, lw=1.2, label=f"depth {d}: β={b:+.2f}")
        lin = [r["net"]["rel_change"] for r in runs if r["n"] == n and r["d"] == 0]
        if lin:
            ax.axhline(np.mean(lin), color=LINEAR_COLOR, ls=":", lw=1.2, label="linear (mean)")
        ax.set_xscale("log"); ax.set_yscale("log")
        ax.set_xticks([16, 64, 256]); ax.set_xticklabels(["16", "64", "256"]); ax.minorticks_off()
        log_ticks(ax)
        ax.set_title(f"n={n}"); ax.set_xlabel("width")
        ax.legend(fontsize=7, loc="lower left")
    axes[0].set_ylabel("||θ_T−θ_0|| / ||θ_0||  (actor)")
    fig.suptitle("How far training moves the actor from its initialisation vs width (log–log, β = slope)")
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_spectra(runs, path):
    ns = sorted({r["n"] for r in runs})
    archs = sorted({(r["w"], r["d"]) for r in runs if r["d"] > 0}, key=arch_order)
    metrics = (("eff_rank", "effective rank / min dim"), ("stable_rank", "stable rank / min dim"),
               ("spec", "spectral norm ||W||₂"), ("rel_change", "||W_T−W_0|| / ||W_0||"))
    roles = ("in", "hidden", "out")
    fig, axes = plt.subplots(len(metrics), len(roles), figsize=(11, 10), sharex=True)
    for i, (mk, lab) in enumerate(metrics):
        for j, role in enumerate(roles):
            ax = axes[i, j]
            for a in archs:
                st = arch_style(*a)
                xs, ms, ins = [], [], []
                for n in ns:
                    v = [np.mean([l[mk] for l in r["layers"] if l["role"] == role])
                         for r in runs if r["n"] == n and (r["w"], r["d"]) == a
                         and any(l["role"] == role for l in r["layers"])]
                    v0 = [np.mean([l[mk + "_init"] for l in r["layers"] if l["role"] == role])
                          for r in runs if r["n"] == n and (r["w"], r["d"]) == a
                          and any(l["role"] == role for l in r["layers"])] if mk != "rel_change" else []
                    if v:
                        xs.append(n); ms.append(np.mean(v)); ins.append(np.mean(v0) if v0 else np.nan)
                if xs:
                    ax.plot(xs, ms, **st)
                    if mk != "rel_change":
                        ax.plot(xs, ins, color=st["color"], ls=":", lw=0.9, alpha=0.6)
            if i == 0:
                ax.set_title(f"{role} layer(s)")
            if j == 0:
                ax.set_ylabel(lab)
            if i == len(metrics) - 1:
                ax.set_xlabel("n (leg pairs)"); ax.set_xticks(ns)
    hs = legend_handles(archs) + [plt.Line2D([], [], color=MUTED, ls=":", lw=0.9, label="same arch at init")]
    fig.legend(handles=hs, loc="lower center", ncol=len(hs), bbox_to_anchor=(0.5, -0.02))
    fig.suptitle("Final actor weight spectra per layer role (mean over seeds; hidden = mean over hidden→hidden layers)")
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_inputs(runs, path):
    ns = sorted({r["n"] for r in runs})
    archs = sorted({(r["w"], r["d"]) for r in runs}, key=arch_order)
    groups = [g for g in GROUPS if any(r["live"][g] for r in runs)]
    fig, axes = plt.subplots(1, len(ns), figsize=(3.6 * len(ns), 3.6), sharey=True)
    vmax = 0.0
    mats = {}
    for n in ns:
        M = np.full((len(archs), len(groups)), np.nan)
        for i, a in enumerate(archs):
            rs = [r for r in runs if r["n"] == n and (r["w"], r["d"]) == a]
            if rs:
                M[i] = [np.mean([r["share"][g] for r in rs]) for g in groups]
        mats[n] = M
        vmax = max(vmax, np.nanmax(M))
    for ax, n in zip(axes, ns):
        M = mats[n]
        im = ax.imshow(M, cmap=SEQ, vmin=0, vmax=vmax, aspect="auto")
        for i in range(M.shape[0]):
            for j in range(M.shape[1]):
                if np.isfinite(M[i, j]):
                    ax.text(j, i, f"{100 * M[i, j]:.0f}", ha="center", va="center", fontsize=6.5,
                            color=SURF if M[i, j] > 0.55 * vmax else INK)
        ax.set_xticks(range(len(groups))); ax.set_xticklabels(groups, rotation=60, ha="right")
        ax.set_yticks(range(len(archs))); ax.set_yticklabels([arch_name(*a) for a in archs])
        ax.set_title(f"n={n}  ({next(r['A'] for r in runs if r['n'] == n)} joints)")
        ax.grid(False)
    fig.colorbar(im, ax=axes, shrink=0.8, label="share of ||∂μ/∂x||² (%)",
                 format=lambda v, _: f"{100 * v:.0f}")
    fig.suptitle("Which observation groups drive the action mean (probe inputs, mean over seeds, % per row)")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_policy_head(runs, path):
    ns = sorted({r["n"] for r in runs})
    archs = sorted({(r["w"], r["d"]) for r in runs}, key=arch_order)
    panels = (("action_std", "action std (pre-tanh)"), ("action_std_cv", "state dependence of std (CV)"),
              ("tanh_sat", "tanh saturation P(|μ|>2)"))
    fig, axes = plt.subplots(1, len(panels), figsize=(3.6 * len(panels), 3.3))
    for ax, (k, lab) in zip(axes, panels):
        for a in archs:
            xs, ms, sd = [], [], []
            for n in ns:
                v = np.array([r["net"][k] for r in runs if r["n"] == n and (r["w"], r["d"]) == a], float)
                if len(v) and np.isfinite(v).all():
                    xs.append(n); ms.append(v.mean()); sd.append(v.std(ddof=1))
            if xs:
                st = arch_style(*a)
                ax.errorbar(xs, ms, yerr=sd, capsize=2, elinewidth=0.8, **st)
        ax.set_title(lab); ax.set_xlabel("n (leg pairs)"); ax.set_xticks(ns)
    fig.legend(handles=legend_handles(archs), loc="lower center", ncol=len(archs), bbox_to_anchor=(0.5, -0.05))
    fig.suptitle("Policy output on probe inputs (mean ± sd over seeds)")
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_metric_vs_score(runs, rows, path):
    show = ("rel_change", "straightness", "eff_rank_mean", "log_lip_mean_head", "action_std", "share_target")
    info = {m: (ra, rw) for m, ra, _, rw, _, _ in rows}
    archs = sorted({(r["w"], r["d"]) for r in runs}, key=arch_order)
    fig, axes = plt.subplots(1, len(show), figsize=(3.3 * len(show), 3.3), sharey=True)
    for ax, m in zip(axes, show):
        for a in archs:
            rs = [r for r in runs if (r["w"], r["d"]) == a]
            st = arch_style(*a)
            ax.scatter([r["net"][m] for r in rs], [r["score"] for r in rs], s=12, color=st["color"],
                       marker=st["marker"], edgecolor=SURF, linewidth=0.5, alpha=0.85)
        ra, rw = info[m]
        ax.set_title(f"{m}\nρ across {ra:+.2f} · within cell {rw:+.2f}", fontsize=8.5)
        if m in ("rel_change", "action_std"):
            ax.set_xscale("log")
    axes[0].set_ylabel("targets / episode")
    fig.legend(handles=legend_handles(archs), loc="lower center", ncol=len(archs), bbox_to_anchor=(0.5, -0.06))
    fig.suptitle("Weight-space metrics vs final score (one point per run; all n pooled)")
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=Path, default=HERE / "__plots_weights__")
    ap.add_argument("--recompute", action="store_true", help="ignore the per-run cache")
    args = ap.parse_args()
    args.out_dir.mkdir(exist_ok=True)

    runs = collect(args.out_dir / "_cache.pkl", args.recompute)
    print(f"{len(runs)} runs loaded")
    write_csvs(runs, args.out_dir)
    rows = write_stats(runs, args.out_dir)
    plot_dynamics(runs, "rel_dist", "||θ_t−θ_0|| / ||θ_0||", "Actor distance from initialisation",
                  args.out_dir / "dynamics_rel_dist.png", logy=True)
    plot_dynamics(runs, "eff_t", "effective rank / min dim (mean over layers)",
                  "Actor effective rank during training", args.out_dir / "dynamics_eff_rank.png")
    plot_lazy(runs, args.out_dir / "lazy_scaling.png")
    plot_spectra(runs, args.out_dir / "spectra_final.png")
    plot_inputs(runs, args.out_dir / "input_usage.png")
    plot_policy_head(runs, args.out_dir / "policy_head.png")
    plot_metric_vs_score(runs, rows, args.out_dir / "metric_vs_score.png")
    print(f"wrote {args.out_dir}")


if __name__ == "__main__":
    main()
