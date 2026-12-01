"""Evaluate tail-averaged PPO actors against their final snapshot (GPU).

For every run of the directed 200M sweep (run set of weight_stats.py), three actors
(snapshot_avg.WINDOWS): the final snapshot at the 200M point, the average over the last 25 %
of training (avg25) and over the last 50 % (avg50). Each is evaluated with stochastic actions
(the sweep's metric) and deterministic actions (tanh of the mean) on the *same* reset and
noise keys (paired comparison). Metric: targets reached per episode, counted until the robot
falls (distill_linear.Harness).

Predictions: __plots_averaging__/predictions.md. Results are appended per run to
__plots_averaging__/results.json (resumable); analyse with analyse_snapshot_averaging.py.

Usage:
    experiment/mujoco_playground/.venv/bin/python experiment/original_idea/eval_snapshot_averaging.py
    ... --n-list 1 --limit 3     # smoke test
"""

import argparse
import json
import time
from pathlib import Path

from distill_linear import Harness, make_env  # sets XLA/MuJoCo env vars, registers the env

import jax
import numpy as np

from brax.io import model
from brax.training.acme import running_statistics
from brax.training.agents.ppo import networks as ppo_networks

from collect_probe_states import list_runs
from snapshot_avg import WINDOWS, window_policy

HERE = Path(__file__).resolve().parent


def make_policy_fns(run_dir, env):
    nf = json.loads((run_dir / "ppo_config.json").read_text())["network_factory"]
    net = ppo_networks.make_ppo_networks(
        env.observation_size, env.action_size,
        preprocess_observations_fn=running_statistics.normalize,
        policy_hidden_layer_sizes=tuple(nf["policy_hidden_layer_sizes"]),
        value_hidden_layer_sizes=tuple(nf["value_hidden_layer_sizes"]),
        policy_obs_key=nf["policy_obs_key"],
        value_obs_key=nf["value_obs_key"],
    )
    inf = ppo_networks.make_inference_fn(net)
    fns = {}
    for det in (False, True):
        fns[det] = jax.jit(lambda params, obs, key, det=det: inf(params, deterministic=det)(obs, key)[0])
    return fns


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=Path, default=HERE / "__plots_averaging__")
    ap.add_argument("--n-envs", type=int, default=512, help="episodes per evaluation")
    ap.add_argument("--n-list", type=int, nargs="+", default=None)
    ap.add_argument("--limit", type=int, default=None, help="max runs per n (smoke test)")
    args = ap.parse_args()
    args.out_dir.mkdir(exist_ok=True)
    res_path = args.out_dir / "results.json"
    results = json.loads(res_path.read_text()) if res_path.exists() else {}
    t0 = time.time()
    runs = list_runs()
    for n in sorted({r["n"] for r in runs}):
        if args.n_list and n not in args.n_list:
            continue
        rs = [r for r in runs if r["n"] == n and r["path"].name not in results][: args.limit]
        if not rs:
            continue
        env = make_env(rs[0]["path"], args.n_envs)
        harness = Harness(env, args.n_envs, int(env._config.episode_length))
        fn_cache = {}
        for r in rs:
            arch = (r["w"], r["d"])
            if arch not in fn_cache:
                fn_cache[arch] = make_policy_fns(r["path"], env)
            fns = fn_cache[arch]
            snaps = model.load_params(str(r["path"] / "params_snapshots.pkl"))
            if r["n_snap"]:
                snaps = snaps[: r["n_snap"]]
            key_seed = 30_000 + 100 * n + 10 * r["seed"] + (r["w"] % 7) + 3 * r["d"]
            out = {"n": n, "w": r["w"], "d": r["d"], "seed": r["seed"]}
            for variant in WINDOWS:
                norm, pol, k = window_policy(snaps, variant)
                params = jax.device_put((norm, pol))
                out[f"{variant}_n_snap"] = k
                for det, mode in ((False, "stoch"), (True, "det")):
                    f = fns[det]
                    reached = harness.run(lambda obs, key: f(params, obs, key), seed=key_seed)
                    out[f"{variant}_{mode}"] = [float(x) for x in reached]
            results[r["path"].name] = out
            res_path.write_text(json.dumps(results))
            print(f"[{time.time() - t0:6.0f}s] n={n} {r['path'].name}: " + "  ".join(
                f"{v}={np.mean(out[f'{v}_stoch']):.2f}/{np.mean(out[f'{v}_det']):.2f}" for v in WINDOWS)
                + "  (stoch/det)", flush=True)


if __name__ == "__main__":
    main()
