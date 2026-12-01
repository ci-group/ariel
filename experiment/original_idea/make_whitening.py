"""Build a fixed ZCA whitening transform of the actor's "state" observation.

Hypothesis: linear PPO actors converge slowly because the observation is badly
conditioned. Brax's normaliser only standardises each dimension, and Adam only
rescales each weight, so correlated / near-redundant inputs stay correlated;
for a linear model the curvature is exactly the input covariance. After
per-dim standardisation the condition number of the visited states is ~70
(n=1) up to ~3000 (n=8).

Transform (regularised ZCA, in standardised units):
    z = (s - mean) / std
    W = U diag(1 / sqrt(lam + eps)) U^T diag(1 / std)        s -> W (s - mean)
eps (default 0.01) caps how much near-empty directions are amplified, so the
whitened covariance has eigenvalues lam / (lam + eps) in (0, 1].

States come from collect_probe_states.py (__plots_cross_seed__/states_n{n}.npz:
on-policy states of all 35 runs at that n at 200M, raw obs). Constant dims
(e.g. 'visible' with fov 360) get std 1 and stay constant.

Output: __data__/whitening/whiten_n{n}.npz with mean, W, and diagnostics.
Use:    directed_locomotion_ppo_jax.py --obs-whiten __data__/whitening/whiten_n4.npz

    experiment/mujoco_playground/.venv/bin/python experiment/original_idea/make_whitening.py
"""

import argparse
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
DATA = HERE.parent / "__data__"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-list", type=int, nargs="+", default=[1, 2, 4, 6, 8])
    ap.add_argument("--eps", type=float, default=0.01)
    ap.add_argument("--states-dir", type=Path, default=HERE / "__plots_cross_seed__")
    ap.add_argument("--out-dir", type=Path, default=DATA / "whitening")
    a = ap.parse_args()
    a.out_dir.mkdir(parents=True, exist_ok=True)

    for n in a.n_list:
        X = np.load(a.states_dir / f"states_n{n}.npz", allow_pickle=True)["states"].astype(np.float64)
        mean = X.mean(0)
        std = X.std(0)
        std[std < 1e-6] = 1.0
        Z = (X - mean) / std
        lam, U = np.linalg.eigh(np.cov(Z.T))
        lam = np.clip(lam, 0.0, None)
        W = (U / np.sqrt(lam + a.eps)) @ U.T @ np.diag(1.0 / std)

        Y = (X - mean) @ W.T
        live = lam > 1e-9
        ev_after = np.linalg.eigvalsh(np.cov(Y.T))
        ev_after = ev_after[ev_after > 1e-9]
        cond_before = lam[live].max() / lam[live].min()
        cond_after = ev_after.max() / ev_after.min()
        np.savez(a.out_dir / f"whiten_n{n}.npz", mean=mean.astype(np.float32),
                 W=W.astype(np.float32), eps=a.eps, n_states=len(X),
                 cond_before=cond_before, cond_after=cond_after)
        print(f"n={n}: {len(X)} states, dim {X.shape[1]}, cond (standardised) {cond_before:8.1f}"
              f" -> whitened {cond_after:6.1f}, max |whitened| {np.abs(Y).max():.1f},"
              f" frac clipped at 10: {np.mean(np.abs(Y) > 10):.2e}")


if __name__ == "__main__":
    main()
