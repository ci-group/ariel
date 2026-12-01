"""Collect on-policy observation states for the cross-seed similarity analysis (GPU).

For every run of the directed 200M sweep (same run set as weight_stats.py), roll
out its actor *as of the 200M eval point* (last of the first 34 param snapshots,
so the 300M linear / w256 d3 runs are taken at 200M too) with stochastic actions,
as in brax's eval, and record raw (un-normalised) "state" observations of alive
robots. A random subset of --keep states per run is stored.

All runs of one morphology n share one env config, so the states of all 35 runs
at that n form a common reference set: cross_seed_similarity.py feeds the same
raw states to every actor (each through its own normaliser) and compares the
resulting activations / actions.

Outputs: __plots_cross_seed__/states_n{n}.npz with
    states (N, obs) float32, run (N,) index into dirs, dirs (R,), reached (R,)
reached = mean targets/episode of the collection rollouts (sanity check vs score).

Usage:
    experiment/mujoco_playground/.venv/bin/python experiment/original_idea/collect_probe_states.py
"""

import json
import time
from pathlib import Path

from distill_linear import Harness, make_env  # sets XLA/MuJoCo env vars, registers the env

import jax
import numpy as np

from brax.io import model
from brax.training.acme import running_statistics
from brax.training.agents.ppo import networks as ppo_networks

from plot_sweep import RUN_RE

HERE = Path(__file__).resolve().parent
DATA = HERE.parent / "__data__"
N_EVALS = 34
SOURCES = ((DATA / "directed_capacity_sweep_200M", None),
           (DATA / "directed_capacity_sweep_linear300M", N_EVALS))


def list_runs():
    runs = []
    for data_dir, n_snap in SOURCES:
        for sub in sorted(data_dir.iterdir()):
            m = RUN_RE.match(sub.name)
            if m is None or not (sub / "training_history.json").exists() \
                    or not (sub / "params_snapshots.pkl").exists():
                continue
            n, w, d, s = (int(x) for x in m.groups())
            runs.append({"n": n, "w": w, "d": d, "seed": s, "path": sub, "n_snap": n_snap})
    return runs


def make_policy(run_dir, env, params):
    nf = json.loads((run_dir / "ppo_config.json").read_text())["network_factory"]
    net = ppo_networks.make_ppo_networks(
        env.observation_size, env.action_size,
        preprocess_observations_fn=running_statistics.normalize,
        policy_hidden_layer_sizes=tuple(nf["policy_hidden_layer_sizes"]),
        value_hidden_layer_sizes=tuple(nf["value_hidden_layer_sizes"]),
        policy_obs_key=nf["policy_obs_key"],
        value_obs_key=nf["value_obs_key"],
    )
    pol = jax.jit(ppo_networks.make_inference_fn(net)(params, deterministic=False))
    return lambda obs, key: pol(obs, key)[0]


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=Path, default=HERE / "__plots_cross_seed__")
    ap.add_argument("--n-envs", type=int, default=64)
    ap.add_argument("--keep", type=int, default=512, help="states stored per run")
    ap.add_argument("--n-list", type=int, nargs="+", default=None)
    args = ap.parse_args()
    args.out_dir.mkdir(exist_ok=True)
    t0 = time.time()
    runs = list_runs()
    for n in sorted({r["n"] for r in runs}):
        if args.n_list and n not in args.n_list:
            continue
        out = args.out_dir / f"states_n{n}.npz"
        if out.exists():
            print(f"n={n}: {out.name} exists, skipping", flush=True)
            continue
        rs = [r for r in runs if r["n"] == n]
        env = make_env(rs[0]["path"], args.n_envs)
        harness = Harness(env, args.n_envs, int(env._config.episode_length))
        rng = np.random.default_rng(n)
        S, idx, reached = [], [], []
        for i, r in enumerate(rs):
            snaps = model.load_params(str(r["path"] / "params_snapshots.pkl"))
            params = snaps[: r["n_snap"]][-1][1] if r["n_snap"] else snaps[-1][1]
            pol = make_policy(r["path"], env, params)
            got, X, _ = harness.run(pol, seed=20_000 + i, labeler=lambda obs, key: obs["state"][:, :1])
            keep = rng.choice(len(X), size=min(args.keep, len(X)), replace=False)
            S.append(X[keep].astype(np.float32))
            idx.append(np.full(len(keep), i))
            reached.append(float(got.mean()))
            print(f"[{time.time() - t0:6.0f}s] n={n} {r['path'].name}: {len(X)} alive states, "
                  f"targets/ep={got.mean():.2f}", flush=True)
        np.savez_compressed(out, states=np.concatenate(S), run=np.concatenate(idx),
                            dirs=np.array([r["path"].name for r in rs]), reached=np.array(reached))
        print(f"n={n}: wrote {out}", flush=True)


if __name__ == "__main__":
    main()
