"""Render long-horizon rollout videos of trained directed-sweep policies (GPU).

Companion to eval_long_horizon.py (which only records numbers). Policies were trained on
10 s episodes; the rollout.mp4 saved next to each run is 10 s long. This script renders a
longer episode (default 30 s) of the same policy on a fixed course (--course, shared by every
video, from eval_long_horizon.py's FixedCourseEnv), the way the training script does
(deterministic actions, "track" camera, 640x480, every 2nd step -> 25 fps), plus a
trajectory plot with the 10 s windows marked.

Policy: the last snapshot within the 200M grid budget (the 300M linear runs are cut back
like everywhere else), same as eval_long_horizon.py. The episode stops early if the robot
falls.

Outputs: <out-dir>/videos/<run folder>.mp4 and <run folder>_traj.png. Existing videos
are skipped (resumable).

Usage:
    experiment/mujoco_playground/.venv/bin/python experiment/original_idea/render_long_horizon.py
        # default: seed 0 of every (n, architecture) cell
    ... --n-list 1 8 --archs 16x0 256x3 --seeds 0 1
    ... --seconds 60 --episode-seed 3
"""

import argparse
import json
import time
from pathlib import Path

from distill_linear import dl  # sets XLA/MuJoCo env vars, registers the env

import jax
import jax.numpy as jp
import matplotlib.pyplot as plt
import mediapy as media
import mujoco
import numpy as np
from brax.io import model
from matplotlib.patches import Circle

from collect_probe_states import list_runs
from eval_long_horizon import DT, WINDOW_S, course_offsets, dedupe, make_course_env
from eval_snapshot_averaging import make_policy_fns
from snapshot_avg import window_policy

HERE = Path(__file__).resolve().parent
RENDER_EVERY = 2


def rollout(env, policy, params, n_steps, seed, course):
    head_local = np.array(dl.HEAD_AXES[env._config.head_axis])
    step, reset = jax.jit(env.step), jax.jit(env.reset_course)
    c = env._config
    offsets = jp.asarray(course_offsets(course + 1, c.target_dist_min, c.target_dist_max)[course])
    key = jax.random.PRNGKey(seed)
    key, rk = jax.random.split(key)
    state = reset(rk, offsets)
    states, rec, reached_t = [state], [], []

    def record(s):
        rot = np.asarray(s.data.xmat[env.torso_body_id])
        rec.append((np.asarray(s.data.xpos[env.torso_body_id])[:2], (rot @ head_local)[:2],
                    np.asarray(s.info["target"])))

    record(state)
    for t in range(n_steps):
        key, k = jax.random.split(key)
        state = step(state, policy(params, state.obs, k))
        states.append(state)
        record(state)
        if float(state.metrics["reached"]):
            reached_t.append(t)
        if bool(state.done):
            break
    return states, rec, np.array(reached_t, int), bool(state.done)


def plot_traj(rec, reached_t, fell, n_steps, title, reach_radius, path):
    xy = np.array([r[0] for r in rec])
    heads = np.array([r[1] for r in rec])
    targets = np.array([r[2] for r in rec])
    w = int(round(WINDOW_S / DT))
    fig, ax = plt.subplots(figsize=(6, 6))
    colors = plt.cm.viridis(np.linspace(0.15, 0.85, int(np.ceil(n_steps / w))))
    for i, c in enumerate(colors):
        seg = xy[i * w: (i + 1) * w + 1]
        if len(seg) > 1:
            k = int(((reached_t >= i * w) & (reached_t < (i + 1) * w)).sum())
            ax.plot(seg[:, 0], seg[:, 1], color=c, lw=2,
                    label=f"{i * WINDOW_S:.0f}-{(i + 1) * WINDOW_S:.0f} s: {k} targets")
    every = max(1, len(xy) // 40)
    ax.quiver(xy[::every, 0], xy[::every, 1], heads[::every, 0], heads[::every, 1],
              color="tab:orange", scale=15, width=0.004)
    for i, t in enumerate(np.unique(targets.round(4), axis=0)):
        ax.add_patch(Circle(t, reach_radius, color="r", alpha=0.2))
        ax.plot(t[0], t[1], "rx", ms=8, label="target" if i == 0 else None)
    ax.plot(*xy[0], "go", ms=9, label="start")
    ax.plot(*xy[-1], "k*", ms=13, label="fell" if fell else "end")
    ax.set_title(title, fontsize=10)
    ax.set_xlabel("x (m)")
    ax.set_ylabel("y (m)")
    ax.set_aspect("equal", adjustable="datalim")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=7, loc="best")
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seconds", type=float, default=30.0)
    ap.add_argument("--out-dir", type=Path, default=None,
                    help="default: __plots_long_horizon_<seconds>s__")
    ap.add_argument("--n-list", type=int, nargs="+", default=None)
    ap.add_argument("--archs", nargs="+", default=None, help="WIDTHxDEPTH, e.g. 16x0 256x3")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0])
    ap.add_argument("--episode-seed", type=int, default=0, help="reset/noise key of the episode")
    ap.add_argument("--course", type=int, default=0,
                    help="which fixed course (eval_long_horizon.py's courses); same for every video")
    ap.add_argument("--stochastic", action="store_true",
                    help="sample actions (training metric) instead of tanh(mean)")
    args = ap.parse_args()

    n_steps = int(round(args.seconds / DT))
    vid_dir = (args.out_dir or HERE / f"__plots_long_horizon_{int(args.seconds)}s__") / "videos"
    vid_dir.mkdir(parents=True, exist_ok=True)
    archs = {tuple(int(x) for x in a.split("x")) for a in args.archs} if args.archs else None

    runs = [r for r in dedupe(list_runs())
            if (not args.n_list or r["n"] in args.n_list)
            and (archs is None or (r["w"], r["d"]) in archs)
            and r["seed"] in args.seeds
            and not (vid_dir / f"{r['path'].name}.mp4").exists()]
    print(f"{len(runs)} videos to render", flush=True)

    t0 = time.time()
    for n in sorted({r["n"] for r in runs}):
        rs = [r for r in runs if r["n"] == n]
        env = make_course_env(rs[0]["path"], 1)
        reach_radius = float(env._config.target_reach_radius)
        fn_cache = {}
        for r in sorted(rs, key=lambda r: (r["w"], r["d"], r["seed"])):
            arch = (r["w"], r["d"])
            if arch not in fn_cache:
                fn_cache[arch] = make_policy_fns(r["path"], env)
            policy = fn_cache[arch][not args.stochastic]
            snaps = model.load_params(str(r["path"] / "params_snapshots.pkl"))
            if r["n_snap"]:
                snaps = snaps[: r["n_snap"]]
            norm, pol, _ = window_policy(snaps, "final")
            params = jax.device_put((norm, pol))

            states, rec, reached_t, fell = rollout(env, policy, params, n_steps, args.episode_seed, args.course)
            name = r["path"].name
            label = "linear" if r["d"] == 0 else f"w{r['w']} d{r['d']}"
            title = (f"n={n} {label} seed {r['seed']} @ {snaps[-1][0] / 1e6:.0f}M — "
                     f"{len(reached_t)} targets in {len(states) * DT:.0f} s"
                     + (" (fell)" if fell else ""))
            plot_traj(rec, reached_t, fell, n_steps, title, reach_radius,
                      vid_dir / f"{name}_traj.png")

            opt = mujoco.MjvOption()
            opt.flags[mujoco.mjtVisFlag.mjVIS_TRANSPARENT] = False
            frames = env.render(states[::RENDER_EVERY], camera="track", scene_option=opt,
                                height=480, width=640)
            media.write_video(str(vid_dir / f"{name}.mp4"), frames,
                              fps=1.0 / env.dt / RENDER_EVERY)
            (vid_dir / f"{name}.json").write_text(json.dumps(
                {"targets": len(reached_t), "reached_steps": reached_t.tolist(),
                 "fell": fell, "seconds": len(states) * DT}))
            print(f"[{time.time() - t0:6.0f}s] {title}", flush=True)


if __name__ == "__main__":
    main()
