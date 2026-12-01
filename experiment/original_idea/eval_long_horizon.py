"""Long-horizon learning curves of the directed-sweep policies, without retraining (GPU).

Policies were trained on 10 s episodes (500 steps); the training curves (training_history.json)
score each eval checkpoint on 10 s episodes. This script re-scores every saved checkpoint
(params_snapshots.pkl, one per training eval: 34 snapshots, 0-227M steps) on longer episodes
(default 30 s = 1500 steps), so efficiency/efficacy can be computed on long-horizon curves.

The policy has no clock input (only a periodic 1 Hz sin/cos phase) and every new target is
1-2.5 m away, so seconds 10-30 are in-distribution states. The raw env doesn't use
episode_length; the rollout length is set here.

Fixed courses (FixedCourseEnv): every checkpoint of every run (all n, architectures, seeds)
walks the SAME --n-envs courses of COURSE_LEN absolute waypoints, from the same initial
joint noise and with the same action-noise keys, so differences between policies are not
confounded by which targets happened to be drawn. (In the training env the target rng
advances every step, so even on one seed a faster policy gets different targets.)

Per run:
  * every snapshot: --n-envs parallel episodes with stochastic actions (the sweep's training
    metric), targets counted until the robot falls, split into 10 s windows;
  * the final snapshot also with deterministic actions (tanh of the mean), same keys.
The 300M linear runs are cut to the grid's 34 evals like everywhere else.

Outputs
  1. <DATA>/directed_capacity_sweep_200M_long<S>s/<run folder>/training_history.json, in the
     training format so the plot scripts read it (plot_efficiency.py --source long30s):
        steps            snapshot steps (= training eval steps)
        targets_reached  targets per 10 s over the whole episode (total / (S/10)): same
                         units as the training curves
        targets_first10  targets in the first 10 s (= the training metric, re-measured)
        targets_steady   targets per 10 s after the first 10 s (start-up excluded)
        fell             fraction of episodes ending in a fall
        reward           NaN (not recorded)
  2. <out-dir>/results.json: final-snapshot summary per run, stochastic and deterministic:
        {"windows": [targets per 10 s window], "total", "fell", "fall_t" [s]}

Runs go in seed-major order (seed 0 of every cell, then seed 1, ...) so stopping early leaves
balanced cells. Resumable: runs with a finished training_history.json are skipped.

Usage:
    experiment/mujoco_playground/.venv/bin/python experiment/original_idea/eval_long_horizon.py
    ... --n-list 1 --limit 2 --data-out /tmp/x   # smoke test
    ... --seconds 60
"""

import argparse
import json
import time
from pathlib import Path

from distill_linear import dl  # sets XLA/MuJoCo env vars, registers the env

import jax
import jax.numpy as jp
import numpy as np
from brax.io import model
from ml_collections import config_dict

from collect_probe_states import DATA, list_runs
from eval_snapshot_averaging import make_policy_fns
from snapshot_avg import window_policy

HERE = Path(__file__).resolve().parent
DT = 0.02  # s per env step (500 steps = 10 s)
WINDOW_S = 10.0
COURSE_SEED = 2026   # one fixed set of courses for every policy
COURSE_LEN = 64      # targets per course; the best policies reach ~8 per 10 s
EPISODE_SEED = 7     # reset (initial joint noise) + action-noise keys, same for every policy


class FixedCourseEnv(dl.DirectedLocomotionInsect):
    """Directed locomotion with a fixed course instead of randomly resampled targets.

    In the training env the target rng advances every step and a new target is drawn around
    the robot when it reaches the old one, so two policies on the same seed see different
    targets. Here each episode carries a course: absolute waypoints, waypoint k+1 at a
    fixed offset from waypoint k (same distribution as training: uniform direction,
    target_dist_min..max). The target is overwritten after every env step with
    course[number reached so far], so every policy walks exactly the same targets.
    (The training env's own first-step target can't be reached: it is >= 1 m away.)
    """

    def _with_target(self, state, target):
        info = dict(state.info)
        info["target"] = target
        data = self._write_target_marker(state.data, target)
        _, _, dist = self._head_bearing(data, target)
        info["prev_dist"] = dist
        return state.replace(data=data, info=info, obs=self._get_obs(data, info))

    def reset_course(self, rng, offsets):
        state = self.reset(rng)
        start = state.data.xpos[self._torso_body_id, :2]
        info = dict(state.info)
        info["course"] = start + jp.cumsum(offsets, axis=0)
        info["course_idx"] = jp.zeros((), jp.int32)
        state = state.replace(info=info)
        return self._with_target(state, info["course"][0])

    def step(self, state, action):
        state = super().step(state, action)
        info = dict(state.info)
        idx = jp.minimum(info["course_idx"] + (state.metrics["reached"] > 0),
                         info["course"].shape[0] - 1)
        info["course_idx"] = idx
        return self._with_target(state.replace(info=info), info["course"][idx])


def make_course_env(run_dir, n_worlds):
    cfg = config_dict.ConfigDict(json.loads((run_dir / "env_config.json").read_text()))
    cfg.naconmax = n_worlds * dl.NACONMAX_PER_ENV
    cfg.naccdmax = n_worlds * dl.NACCDMAX_PER_ENV
    return FixedCourseEnv(cfg)


N_COURSES_MAX = 4096


def course_offsets(n_envs, dmin, dmax):
    """(n_envs, COURSE_LEN, 2) target-to-target offsets: the first n_envs courses of one
    fixed master set, so course i is the same whatever n_envs is."""
    assert n_envs <= N_COURSES_MAX
    rng = np.random.default_rng(COURSE_SEED)
    ang = rng.uniform(-np.pi, np.pi, (N_COURSES_MAX, COURSE_LEN))[:n_envs]
    dist = rng.uniform(dmin, dmax, (N_COURSES_MAX, COURSE_LEN))[:n_envs]
    return np.stack([dist * np.cos(ang), dist * np.sin(ang)], -1).astype(np.float32)


class LongHarness:
    """Vmapped raw-env rollouts on device (lax.scan, no per-step host sync); targets reached
    per step, counted until the robot falls. One compile per policy function; params are an
    argument, so evaluating another checkpoint of the same architecture doesn't recompile."""

    def __init__(self, env, n_envs: int, n_steps: int):
        self.env, self.n, self.T = env, n_envs, n_steps
        c = env._config
        self.offsets = jp.asarray(course_offsets(n_envs, c.target_dist_min, c.target_dist_max))
        self._compiled = {}

    def _make(self, policy):
        reset, step = jax.vmap(self.env.reset_course), jax.vmap(self.env.step)
        n, T, offsets = self.n, self.T, self.offsets

        def rollout(params, key):
            key, rk = jax.random.split(key)
            state = reset(jax.random.split(rk, n), offsets)

            def body(carry, t):
                state, alive, fall, key = carry
                key, k1 = jax.random.split(key)
                state = step(state, policy(params, state.obs, k1))
                reached = state.metrics["reached"] * alive
                done = (state.done > 0) & alive
                fall = jp.where(done, t, fall)
                return (state, alive & ~done, fall, key), reached

            init = (state, jp.ones(n, bool), jp.full(n, -1), key)
            (_, _, fall, _), reached = jax.lax.scan(body, init, jp.arange(T))
            return reached, fall

        return jax.jit(rollout)

    def run(self, policy, params, seed: int = EPISODE_SEED):
        """Returns reached (T, n) per-step target counts and fall_step (n,), -1 = never fell."""
        if policy not in self._compiled:
            self._compiled[policy] = self._make(policy)
        reached, fall = self._compiled[policy](params, jax.random.PRNGKey(seed))
        return np.asarray(reached, np.float32), np.asarray(fall)


def summarise(reached, fall, n_steps):
    w = int(round(WINDOW_S / DT))
    per_ep = [reached[i:i + w].sum(0) for i in range(0, n_steps, w)]
    fell = fall >= 0
    return {
        "windows": [float(x.mean()) for x in per_ep],
        "total": float(reached.sum(0).mean()),
        "fell": float(fell.mean()),
        "fall_t": float((fall[fell] + 1).mean() * DT) if fell.any() else None,
    }


def dedupe(runs):
    """One run per (n, w, d, seed): the first folder, as analyse_efficacy.load_all does."""
    seen, out = set(), []
    for r in runs:
        k = (r["n"], r["w"], r["d"], r["seed"])
        if k not in seen:
            seen.add(k)
            out.append(r)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seconds", type=float, default=30.0)
    ap.add_argument("--n-envs", type=int, default=512, help="episodes per evaluation")
    ap.add_argument("--out-dir", type=Path, default=None,
                    help="summary dir, default: __plots_long_horizon_<seconds>s__")
    ap.add_argument("--data-out", type=Path, default=None,
                    help="curve dir, default: __data__/directed_capacity_sweep_200M_long<seconds>s")
    ap.add_argument("--n-list", type=int, nargs="+", default=None)
    ap.add_argument("--seeds", type=int, nargs="+", default=None)
    ap.add_argument("--limit", type=int, default=None, help="max runs in total (smoke test)")
    args = ap.parse_args()

    S = int(args.seconds)
    n_steps = int(round(args.seconds / DT))
    n_win = n_steps / round(WINDOW_S / DT)
    out_dir = args.out_dir or HERE / f"__plots_long_horizon_{S}s__"
    data_out = args.data_out or DATA / f"directed_capacity_sweep_200M_long{S}s"
    out_dir.mkdir(exist_ok=True)
    data_out.mkdir(parents=True, exist_ok=True)
    res_path = out_dir / "results.json"
    results = json.loads(res_path.read_text()) if res_path.exists() else {}

    runs = [r for r in dedupe(list_runs())
            if (not args.n_list or r["n"] in args.n_list)
            and (args.seeds is None or r["seed"] in args.seeds)
            and not (data_out / r["path"].name / "training_history.json").exists()]
    runs.sort(key=lambda r: (r["seed"], r["n"], r["w"], r["d"]))  # seed-major
    runs = runs[: args.limit]
    print(f"{len(runs)} runs to evaluate, {n_steps} steps x {args.n_envs} episodes per checkpoint",
          flush=True)

    t0 = time.time()
    env_cache, fn_cache = {}, {}
    for i, r in enumerate(runs):
        n = r["n"]
        if n not in env_cache:  # one env per n; drop the others (MuJoCo-Warp memory)
            env_cache.clear(); fn_cache.clear()
            env = make_course_env(r["path"], args.n_envs)
            env_cache[n] = (env, LongHarness(env, args.n_envs, n_steps))
        env, harness = env_cache[n]
        arch = (r["w"], r["d"])
        if arch not in fn_cache:
            fn_cache[arch] = make_policy_fns(r["path"], env)
        fns = fn_cache[arch]
        snaps = model.load_params(str(r["path"] / "params_snapshots.pkl"))
        if r["n_snap"]:
            snaps = snaps[: r["n_snap"]]

        curve = {"steps": [], "targets_reached": [], "targets_first10": [],
                 "targets_steady": [], "fell": []}
        for k in range(len(snaps)):
            norm, pol, _ = window_policy(snaps[: k + 1], "final")
            params = jax.device_put((norm, pol))
            reached, fall = harness.run(fns[False], params)
            s = summarise(reached, fall, n_steps)
            curve["steps"].append(int(snaps[k][0]))
            curve["targets_reached"].append(s["total"] / n_win)
            curve["targets_first10"].append(s["windows"][0])
            curve["targets_steady"].append(float(np.mean(s["windows"][1:])) if n_win > 1 else np.nan)
            curve["fell"].append(s["fell"])
        out = {"n": n, "w": r["w"], "d": r["d"], "seed": r["seed"],
               "step": curve["steps"][-1], "seconds": args.seconds, "n_envs": args.n_envs,
               "stoch": s}
        reached, fall = harness.run(fns[True], params)
        out["det"] = summarise(reached, fall, n_steps)

        run_out = data_out / r["path"].name
        run_out.mkdir(exist_ok=True)
        curve["reward"] = [float("nan")] * len(curve["steps"])
        (run_out / "training_history.json").write_text(json.dumps(curve))
        results[r["path"].name] = out
        res_path.write_text(json.dumps(results))
        el = time.time() - t0
        print(f"[{el:6.0f}s] {i + 1}/{len(runs)} n={n} w{r['w']} d{r['d']} s{r['seed']}: "
              f"final stoch {' / '.join(f'{x:.2f}' for x in out['stoch']['windows'])} "
              f"det {' / '.join(f'{x:.2f}' for x in out['det']['windows'])} "
              f"fell {out['stoch']['fell']:.2f}  (eta {el / (i + 1) * (len(runs) - i - 1) / 3600:.1f} h)",
              flush=True)


if __name__ == "__main__":
    main()
